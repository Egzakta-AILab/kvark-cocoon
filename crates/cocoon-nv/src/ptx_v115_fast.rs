//! Hand-crafted strictly-ASCII PTX 8.1 (`sm_89`+: Ada, Hopper H100/H200, Blackwell)
//! V11.5+V11.6 High-Throughput Prefill + Decode Utility Kernels (100% 0-ULP BI64):
//!  1. `q4_conv1d_silu_par_f32`               - 2D parallel 4-tap causal conv1d+SiLU (0-ULP!)
//!  2. `q4_conv1d_update_state_f32`           - Race-free conv_state[0..2] tail update
//!  3. `q4_hc_combine_norm_v4_quant_f32`      - Single-pass v4.f32 HC combine+norm + fused FP8 quant
//!  4. `q4_bf16_gemm_n4_f32`                  - 1-pass X read BF16 GEMM for N<=4
//!  5. `q4_embed_gather_bf16_to_hc_f32`       - Direct VRAM BF16 embed gather -> HC d_h (0-ULP!)
//!  6. `q4_ple_gather_fp8_vram_f32`           - Direct VRAM FP8 PLE gather via row_ids + LUT (0-ULP!)
//!  7. `q4_hc_combine_norm_quant_inj_f32`     - 512-thr HC combine+norm+FP8quant+hc.inject(2*sig)!
//!  8. `q4_hc_sk_reduce_post_quant_f32`       - Zero-SMEM warp-v4 SK-reduce + silu*inv_hc + FP8 quant!
//!  9. `q4_shared_sk_reduce_swiglu_quant_f32` - Zero-SMEM warp-v4 SK-reduce(G+U) + SwiGLU + FP8 quant!
//! 10. `q4_wgmma_sk_reduce_sigmoid_accum_f32` - SK-reduce + sigmoid(scalar) * x + out (shared_down!)
//! 11. `q4_swiglu_quant_f32_to_fp8_b128`      - Zero-SMEM fused SwiGLU(G,U) + per-128 FP8 quant!
//! 12. `q4_rmsnorm_gated_sigmoid_quant_f32`   - Zero-SMEM warp-v4 RMSNorm+sigmoid(z) + per-128 FP8 quant!

pub const COCOON_NV_V115_FAST_PTX: &str = r#"
.version 8.1
.target sm_89
.address_size 64

.extern .shared .align 16 .b8 s_dyn[];

// ============================================================================
// 1. q4_conv1d_silu_par_f32
//    2D-Parallel 4-tap causal conv1d + SiLU (0-ULP bit-exact with serial conv1d!).
//    Grid: (ceil(C/128), ceil(M/32), 1), Block: (128, 1, 1).
// ============================================================================
.visible .entry q4_conv1d_silu_par_f32(
    .param .u64 p_in,
    .param .u64 p_state,
    .param .u64 p_w_bf16,
    .param .u64 p_out,
    .param .u32 p_M,
    .param .u32 p_C
)
{
    .reg .pred %p<4>;
    .reg .u32  %r<16>;
    .reg .u64  %rd<14>;
    .reg .f32  %f<16>;

    ld.param.u64 %rd0, [p_in];
    ld.param.u64 %rd1, [p_state];
    ld.param.u64 %rd2, [p_w_bf16];
    ld.param.u64 %rd3, [p_out];
    ld.param.u32 %r0,  [p_M];
    ld.param.u32 %r1,  [p_C];

    mov.u32 %r2, %ctaid.x; shl.b32 %r2, %r2, 7; mov.u32 %r3, %tid.x; add.u32 %r2, %r2, %r3;
    setp.ge.u32 %p0, %r2, %r1;
    @%p0 bra L_CVP_EXIT;

    mov.u32 %r8, %ctaid.y; shl.b32 %r8, %r8, 5;
    setp.ge.u32 %p0, %r8, %r0;
    @%p0 bra L_CVP_EXIT;
    add.u32 %r9, %r8, 32; min.u32 %r9, %r9, %r0;

    cvt.u64.u32 %rd4, %r2;
    shl.b64 %rd5, %rd4, 3; add.u64 %rd5, %rd2, %rd5;
    ld.global.nc.v2.u32 {%r4, %r5}, [%rd5];
    shl.b32 %r6, %r4, 16;           mov.b32 %f0, %r6;
    and.b32 %r6, %r4, 0xFFFF0000;   mov.b32 %f1, %r6;
    shl.b32 %r6, %r5, 16;           mov.b32 %f2, %r6;
    and.b32 %r6, %r5, 0xFFFF0000;   mov.b32 %f3, %r6;

    cvt.u64.u32 %rd6, %r1; shl.b64 %rd6, %rd6, 2;
    shl.b64 %rd7, %rd4, 2;

    setp.eq.u32 %p1, %r8, 0;
    @!%p1 bra L_CVP_HALO;
    add.u64 %rd8, %rd1, %rd7;
    ld.global.nc.f32 %f4, [%rd8]; add.u64 %rd8, %rd8, %rd6;
    ld.global.nc.f32 %f5, [%rd8]; add.u64 %rd8, %rd8, %rd6;
    ld.global.nc.f32 %f6, [%rd8];
    bra L_CVP_RUN;

L_CVP_HALO:
    sub.u32 %r10, %r8, 3;
    mul.wide.u32 %rd8, %r10, %r1; shl.b64 %rd8, %rd8, 2; add.u64 %rd8, %rd0, %rd8; add.u64 %rd8, %rd8, %rd7;
    ld.global.nc.f32 %f4, [%rd8]; add.u64 %rd8, %rd8, %rd6;
    ld.global.nc.f32 %f5, [%rd8]; add.u64 %rd8, %rd8, %rd6;
    ld.global.nc.f32 %f6, [%rd8];

L_CVP_RUN:
    mul.wide.u32 %rd10, %r8, %r1; shl.b64 %rd10, %rd10, 2; add.u64 %rd10, %rd10, %rd7;
    add.u64 %rd11, %rd0, %rd10;
    add.u64 %rd12, %rd3, %rd10;
    mov.u32 %r7, %r8;
L_CVP_LOOP:
    setp.ge.u32 %p2, %r7, %r9;
    @%p2 bra L_CVP_EXIT;
    ld.global.nc.f32 %f7, [%rd11];
    mul.f32 %f8, %f4, %f0;
    fma.rn.f32 %f8, %f5, %f1, %f8;
    fma.rn.f32 %f8, %f6, %f2, %f8;
    fma.rn.f32 %f8, %f7, %f3, %f8;
    mul.f32 %f9, %f8, 0fBFB8AA3B;
    ex2.approx.f32 %f10, %f9;
    add.f32 %f10, %f10, 1.0;
    rcp.approx.f32 %f11, %f10;
    mul.f32 %f8, %f8, %f11;
    st.global.f32 [%rd12], %f8;
    mov.f32 %f4, %f5;
    mov.f32 %f5, %f6;
    mov.f32 %f6, %f7;
    add.u64 %rd11, %rd11, %rd6;
    add.u64 %rd12, %rd12, %rd6;
    add.u32 %r7, %r7, 1;
    bra L_CVP_LOOP;

L_CVP_EXIT:
    ret;
}

// ============================================================================
// 2. q4_conv1d_update_state_f32
//    Grid: (ceil(C/128), 1, 1), Block: (128, 1, 1).
// ============================================================================
.visible .entry q4_conv1d_update_state_f32(
    .param .u64 p_in,
    .param .u64 p_state,
    .param .u32 p_M,
    .param .u32 p_C
)
{
    .reg .pred %p0;
    .reg .u32  %r<6>;
    .reg .u64  %rd<8>;
    .reg .f32  %f<4>;

    ld.param.u64 %rd0, [p_in];
    ld.param.u64 %rd1, [p_state];
    ld.param.u32 %r0,  [p_M];
    ld.param.u32 %r1,  [p_C];

    mov.u32 %r2, %ctaid.x; shl.b32 %r2, %r2, 7; mov.u32 %r3, %tid.x; add.u32 %r2, %r2, %r3;
    setp.ge.u32 %p0, %r2, %r1;
    @%p0 bra L_CVU_EXIT;

    cvt.u64.u32 %rd2, %r1; shl.b64 %rd2, %rd2, 2;
    cvt.u64.u32 %rd3, %r2; shl.b64 %rd3, %rd3, 2;
    sub.u32 %r4, %r0, 3;
    mul.wide.u32 %rd4, %r4, %r1; shl.b64 %rd4, %rd4, 2; add.u64 %rd4, %rd0, %rd4; add.u64 %rd4, %rd4, %rd3;
    add.u64 %rd5, %rd1, %rd3;

    ld.global.nc.f32 %f0, [%rd4]; add.u64 %rd4, %rd4, %rd2;
    ld.global.nc.f32 %f1, [%rd4]; add.u64 %rd4, %rd4, %rd2;
    ld.global.nc.f32 %f2, [%rd4];
    st.global.f32 [%rd5], %f0; add.u64 %rd5, %rd5, %rd2;
    st.global.f32 [%rd5], %f1; add.u64 %rd5, %rd5, %rd2;
    st.global.f32 [%rd5], %f2;
L_CVU_EXIT:
    ret;
}

// ============================================================================
// 3. q4_hc_combine_norm_v4_quant_f32
//    Grid: (hc_count, M, 1), Block: (128, 1, 1).
// ============================================================================
.visible .entry q4_hc_combine_norm_v4_quant_f32(
    .param .u64 p_h,
    .param .u64 p_blk,
    .param .u64 p_inj,
    .param .u64 p_w_bf16,
    .param .u64 p_xn,
    .param .u64 p_xq,
    .param .u64 p_xs,
    .param .u32 p_hc_count,
    .param .f32 p_eps,
    .param .u32 p_do_combine,
    .param .u32 p_has_inj
)
{
    .shared .align 4 .f32 s_warp[4];
    .reg .pred %p<6>;
    .reg .b16  %he<2>;
    .reg .b32  %pk<2>;
    .reg .u32  %r<16>;
    .reg .u64  %rd<20>;
    .reg .f32  %fh<16>, %fb<4>, %f<14>;

    ld.param.u64 %rd0, [p_h];
    ld.param.u64 %rd1, [p_blk];
    ld.param.u64 %rd2, [p_inj];
    ld.param.u64 %rd3, [p_w_bf16];
    ld.param.u64 %rd4, [p_xn];
    ld.param.u64 %rd15, [p_xq];
    ld.param.u64 %rd16, [p_xs];
    ld.param.u32 %r1,  [p_hc_count];
    ld.param.f32 %f9,  [p_eps];
    ld.param.u32 %r2,  [p_do_combine];
    ld.param.u32 %r3,  [p_has_inj];

    mov.u32 %r4, %ctaid.x;
    mov.u32 %r5, %ctaid.y;
    mov.u32 %r6, %tid.x;
    shr.u32 %r7, %r6, 5;
    and.b32 %r8, %r6, 31;

    mad.lo.u32 %r9, %r5, %r1, %r4;
    shl.b32 %r10, %r6, 2;
    cvt.u64.u32 %rd5, %r9; shl.b64 %rd5, %rd5, 11;
    cvt.u64.u32 %rd6, %r10; add.u64 %rd17, %rd5, %rd6;
    shl.b64 %rd7, %rd17, 2;
    add.u64 %rd8,  %rd0, %rd7;
    add.u64 %rd9,  %rd4, %rd7;

    cvt.u64.u32 %rd10, %r5; shl.b64 %rd10, %rd10, 11; add.u64 %rd10, %rd10, %rd6;
    shl.b64 %rd10, %rd10, 2; add.u64 %rd10, %rd1, %rd10;

    cvt.u64.u32 %rd11, %r4; shl.b64 %rd11, %rd11, 11; add.u64 %rd11, %rd11, %rd6;
    shl.b64 %rd11, %rd11, 1; add.u64 %rd11, %rd3, %rd11;

    mov.f32 %f8, 1.0;
    setp.ne.u32 %p0, %r2, 0;
    setp.ne.u32 %p1, %r3, 0;
    // @PDL_WAIT
    @!%p0 bra L_HCV4_NOINJ;
    @!%p1 bra L_HCV4_NOINJ;
    cvt.u64.u32 %rd12, %r9; shl.b64 %rd12, %rd12, 2; add.u64 %rd12, %rd2, %rd12;
    ld.global.f32 %f8, [%rd12];
L_HCV4_NOINJ:

    ld.global.v4.f32 {%fh0,  %fh1,  %fh2,  %fh3},  [%rd8 +    0];
    ld.global.v4.f32 {%fh4,  %fh5,  %fh6,  %fh7},  [%rd8 + 2048];
    ld.global.v4.f32 {%fh8,  %fh9,  %fh10, %fh11}, [%rd8 + 4096];
    ld.global.v4.f32 {%fh12, %fh13, %fh14, %fh15}, [%rd8 + 6144];

    @!%p0 bra L_HCV4_SQ;
    ld.global.v4.f32 {%fb0, %fb1, %fb2, %fb3}, [%rd10 +    0];
    fma.rn.f32 %fh0,  %f8, %fb0, %fh0;  fma.rn.f32 %fh1,  %f8, %fb1, %fh1;
    fma.rn.f32 %fh2,  %f8, %fb2, %fh2;  fma.rn.f32 %fh3,  %f8, %fb3, %fh3;
    st.global.v4.f32 [%rd8 +    0], {%fh0,  %fh1,  %fh2,  %fh3};

    ld.global.v4.f32 {%fb0, %fb1, %fb2, %fb3}, [%rd10 + 2048];
    fma.rn.f32 %fh4,  %f8, %fb0, %fh4;  fma.rn.f32 %fh5,  %f8, %fb1, %fh5;
    fma.rn.f32 %fh6,  %f8, %fb2, %fh6;  fma.rn.f32 %fh7,  %f8, %fb3, %fh7;
    st.global.v4.f32 [%rd8 + 2048], {%fh4,  %fh5,  %fh6,  %fh7};

    ld.global.v4.f32 {%fb0, %fb1, %fb2, %fb3}, [%rd10 + 4096];
    fma.rn.f32 %fh8,  %f8, %fb0, %fh8;  fma.rn.f32 %fh9,  %f8, %fb1, %fh9;
    fma.rn.f32 %fh10, %f8, %fb2, %fh10; fma.rn.f32 %fh11, %f8, %fb3, %fh11;
    st.global.v4.f32 [%rd8 + 4096], {%fh8,  %fh9,  %fh10, %fh11};

    ld.global.v4.f32 {%fb0, %fb1, %fb2, %fb3}, [%rd10 + 6144];
    fma.rn.f32 %fh12, %f8, %fb0, %fh12; fma.rn.f32 %fh13, %f8, %fb1, %fh13;
    fma.rn.f32 %fh14, %f8, %fb2, %fh14; fma.rn.f32 %fh15, %f8, %fb3, %fh15;
    st.global.v4.f32 [%rd8 + 6144], {%fh12, %fh13, %fh14, %fh15};

L_HCV4_SQ:
    mul.f32 %f0, %fh0, %fh0;
    fma.rn.f32 %f0, %fh1,  %fh1,  %f0; fma.rn.f32 %f0, %fh2,  %fh2,  %f0; fma.rn.f32 %f0, %fh3,  %fh3,  %f0;
    fma.rn.f32 %f0, %fh4,  %fh4,  %f0; fma.rn.f32 %f0, %fh5,  %fh5,  %f0; fma.rn.f32 %f0, %fh6,  %fh6,  %f0; fma.rn.f32 %f0, %fh7,  %fh7,  %f0;
    fma.rn.f32 %f0, %fh8,  %fh8,  %f0; fma.rn.f32 %f0, %fh9,  %fh9,  %f0; fma.rn.f32 %f0, %fh10, %fh10, %f0; fma.rn.f32 %f0, %fh11, %fh11, %f0;
    fma.rn.f32 %f0, %fh12, %fh12, %f0; fma.rn.f32 %f0, %fh13, %fh13, %f0; fma.rn.f32 %f0, %fh14, %fh14, %f0; fma.rn.f32 %f0, %fh15, %fh15, %f0;

    shfl.sync.bfly.b32 %f2, %f0, 16, 0x1f, 0xffffffff; add.f32 %f0, %f0, %f2;
    shfl.sync.bfly.b32 %f2, %f0,  8, 0x1f, 0xffffffff; add.f32 %f0, %f0, %f2;
    shfl.sync.bfly.b32 %f2, %f0,  4, 0x1f, 0xffffffff; add.f32 %f0, %f0, %f2;
    shfl.sync.bfly.b32 %f2, %f0,  2, 0x1f, 0xffffffff; add.f32 %f0, %f0, %f2;
    shfl.sync.bfly.b32 %f2, %f0,  1, 0x1f, 0xffffffff; add.f32 %f0, %f0, %f2;
    setp.eq.u32 %p2, %r8, 0;
    mov.u64 %rd13, s_warp; cvt.u64.u32 %rd14, %r7; shl.b64 %rd14, %rd14, 2; add.u64 %rd13, %rd13, %rd14;
    @%p2 st.shared.f32 [%rd13], %f0;
    bar.sync 0;
    ld.shared.f32 %f3, [s_warp];     ld.shared.f32 %f4, [s_warp + 4];
    ld.shared.f32 %f5, [s_warp + 8]; ld.shared.f32 %f6, [s_warp + 12];
    add.f32 %f3, %f3, %f4; add.f32 %f5, %f5, %f6; add.f32 %f3, %f3, %f5;
    mul.f32 %f3, %f3, 0f3A000000;
    add.f32 %f3, %f3, %f9;
    rsqrt.approx.f32 %f7, %f3;

    ld.global.nc.v2.u32 {%r11, %r12}, [%rd11 +    0];
    shl.b32 %r13, %r11, 16; mov.b32 %fb0, %r13; add.f32 %fb0, %fb0, 1.0; mul.f32 %fh0, %fh0, %f7; mul.f32 %fh0, %fh0, %fb0;
    and.b32 %r13, %r11, 0xFFFF0000; mov.b32 %fb1, %r13; add.f32 %fb1, %fb1, 1.0; mul.f32 %fh1, %fh1, %f7; mul.f32 %fh1, %fh1, %fb1;
    shl.b32 %r13, %r12, 16; mov.b32 %fb2, %r13; add.f32 %fb2, %fb2, 1.0; mul.f32 %fh2, %fh2, %f7; mul.f32 %fh2, %fh2, %fb2;
    and.b32 %r13, %r12, 0xFFFF0000; mov.b32 %fb3, %r13; add.f32 %fb3, %fb3, 1.0; mul.f32 %fh3, %fh3, %f7; mul.f32 %fh3, %fh3, %fb3;
    st.global.v4.f32 [%rd9 +    0], {%fh0, %fh1, %fh2, %fh3};

    ld.global.nc.v2.u32 {%r11, %r12}, [%rd11 + 1024];
    shl.b32 %r13, %r11, 16; mov.b32 %fb0, %r13; add.f32 %fb0, %fb0, 1.0; mul.f32 %fh4, %fh4, %f7; mul.f32 %fh4, %fh4, %fb0;
    and.b32 %r13, %r11, 0xFFFF0000; mov.b32 %fb1, %r13; add.f32 %fb1, %fb1, 1.0; mul.f32 %fh5, %fh5, %f7; mul.f32 %fh5, %fh5, %fb1;
    shl.b32 %r13, %r12, 16; mov.b32 %fb2, %r13; add.f32 %fb2, %fb2, 1.0; mul.f32 %fh6, %fh6, %f7; mul.f32 %fh6, %fh6, %fb2;
    and.b32 %r13, %r12, 0xFFFF0000; mov.b32 %fb3, %r13; add.f32 %fb3, %fb3, 1.0; mul.f32 %fh7, %fh7, %f7; mul.f32 %fh7, %fh7, %fb3;
    st.global.v4.f32 [%rd9 + 2048], {%fh4, %fh5, %fh6, %fh7};

    ld.global.nc.v2.u32 {%r11, %r12}, [%rd11 + 2048];
    shl.b32 %r13, %r11, 16; mov.b32 %fb0, %r13; add.f32 %fb0, %fb0, 1.0; mul.f32 %fh8,  %fh8,  %f7; mul.f32 %fh8,  %fh8,  %fb0;
    and.b32 %r13, %r11, 0xFFFF0000; mov.b32 %fb1, %r13; add.f32 %fb1, %fb1, 1.0; mul.f32 %fh9,  %fh9,  %f7; mul.f32 %fh9,  %fh9,  %fb1;
    shl.b32 %r13, %r12, 16; mov.b32 %fb2, %r13; add.f32 %fb2, %fb2, 1.0; mul.f32 %fh10, %fh10, %f7; mul.f32 %fh10, %fh10, %fb2;
    and.b32 %r13, %r12, 0xFFFF0000; mov.b32 %fb3, %r13; add.f32 %fb3, %fb3, 1.0; mul.f32 %fh11, %fh11, %f7; mul.f32 %fh11, %fh11, %fb3;
    st.global.v4.f32 [%rd9 + 4096], {%fh8, %fh9, %fh10, %fh11};

    ld.global.nc.v2.u32 {%r11, %r12}, [%rd11 + 3072];
    shl.b32 %r13, %r11, 16; mov.b32 %fb0, %r13; add.f32 %fb0, %fb0, 1.0; mul.f32 %fh12, %fh12, %f7; mul.f32 %fh12, %fh12, %fb0;
    and.b32 %r13, %r11, 0xFFFF0000; mov.b32 %fb1, %r13; add.f32 %fb1, %fb1, 1.0; mul.f32 %fh13, %fh13, %f7; mul.f32 %fh13, %fh13, %fb1;
    shl.b32 %r13, %r12, 16; mov.b32 %fb2, %r13; add.f32 %fb2, %fb2, 1.0; mul.f32 %fh14, %fh14, %f7; mul.f32 %fh14, %fh14, %fb2;
    and.b32 %r13, %r12, 0xFFFF0000; mov.b32 %fb3, %r13; add.f32 %fb3, %fb3, 1.0; mul.f32 %fh15, %fh15, %f7; mul.f32 %fh15, %fh15, %fb3;
    st.global.v4.f32 [%rd9 + 6144], {%fh12, %fh13, %fh14, %fh15};

    setp.eq.u64 %p3, %rd15, 0;
    // @PDL_LAUNCH
    @%p3 bra L_HCV4_EXIT;
    add.u64 %rd18, %rd15, %rd17;
    shl.b32 %r14, %r9, 4; add.u32 %r14, %r14, %r7;
    cvt.u64.u32 %rd19, %r14; shl.b64 %rd19, %rd19, 2; add.u64 %rd19, %rd16, %rd19;

    abs.f32 %f0, %fh0; abs.f32 %f1, %fh1; max.f32 %f0, %f0, %f1;
    abs.f32 %f1, %fh2; abs.f32 %f2, %fh3; max.f32 %f1, %f1, %f2;
    max.f32 %f0, %f0, %f1;
    shfl.sync.bfly.b32 %f1, %f0, 16, 0x1f, 0xffffffff; max.f32 %f0, %f0, %f1;
    shfl.sync.bfly.b32 %f1, %f0,  8, 0x1f, 0xffffffff; max.f32 %f0, %f0, %f1;
    shfl.sync.bfly.b32 %f1, %f0,  4, 0x1f, 0xffffffff; max.f32 %f0, %f0, %f1;
    shfl.sync.bfly.b32 %f1, %f0,  2, 0x1f, 0xffffffff; max.f32 %f0, %f0, %f1;
    shfl.sync.bfly.b32 %f1, %f0,  1, 0x1f, 0xffffffff; max.f32 %f0, %f0, %f1;
    mul.f32 %f1, %f0, 0f3B124925;
    setp.gt.f32 %p4, %f0, 0f00000000;
    div.rn.f32 %f2, 0f43E00000, %f0;
    selp.f32 %f2, %f2, 0.0, %p4;
    mul.f32 %fh0, %fh0, %f2; mul.f32 %fh1, %fh1, %f2;
    mul.f32 %fh2, %fh2, %f2; mul.f32 %fh3, %fh3, %f2;
    cvt.rn.satfinite.e4m3x2.f32 %he0, %fh1, %fh0;
    cvt.rn.satfinite.e4m3x2.f32 %he1, %fh3, %fh2;
    mov.b32 %pk0, {%he0, %he1};
    st.global.b32 [%rd18 +    0], %pk0;
    @%p2 st.global.f32 [%rd19 +  0], %f1;

    abs.f32 %f0, %fh4; abs.f32 %f1, %fh5; max.f32 %f0, %f0, %f1;
    abs.f32 %f1, %fh6; abs.f32 %f2, %fh7; max.f32 %f1, %f1, %f2;
    max.f32 %f0, %f0, %f1;
    shfl.sync.bfly.b32 %f1, %f0, 16, 0x1f, 0xffffffff; max.f32 %f0, %f0, %f1;
    shfl.sync.bfly.b32 %f1, %f0,  8, 0x1f, 0xffffffff; max.f32 %f0, %f0, %f1;
    shfl.sync.bfly.b32 %f1, %f0,  4, 0x1f, 0xffffffff; max.f32 %f0, %f0, %f1;
    shfl.sync.bfly.b32 %f1, %f0,  2, 0x1f, 0xffffffff; max.f32 %f0, %f0, %f1;
    shfl.sync.bfly.b32 %f1, %f0,  1, 0x1f, 0xffffffff; max.f32 %f0, %f0, %f1;
    mul.f32 %f1, %f0, 0f3B124925;
    setp.gt.f32 %p4, %f0, 0f00000000;
    div.rn.f32 %f2, 0f43E00000, %f0;
    selp.f32 %f2, %f2, 0.0, %p4;
    mul.f32 %fh4, %fh4, %f2; mul.f32 %fh5, %fh5, %f2;
    mul.f32 %fh6, %fh6, %f2; mul.f32 %fh7, %fh7, %f2;
    cvt.rn.satfinite.e4m3x2.f32 %he0, %fh5, %fh4;
    cvt.rn.satfinite.e4m3x2.f32 %he1, %fh7, %fh6;
    mov.b32 %pk0, {%he0, %he1};
    st.global.b32 [%rd18 +  512], %pk0;
    @%p2 st.global.f32 [%rd19 + 16], %f1;

    abs.f32 %f0, %fh8; abs.f32 %f1, %fh9; max.f32 %f0, %f0, %f1;
    abs.f32 %f1, %fh10; abs.f32 %f2, %fh11; max.f32 %f1, %f1, %f2;
    max.f32 %f0, %f0, %f1;
    shfl.sync.bfly.b32 %f1, %f0, 16, 0x1f, 0xffffffff; max.f32 %f0, %f0, %f1;
    shfl.sync.bfly.b32 %f1, %f0,  8, 0x1f, 0xffffffff; max.f32 %f0, %f0, %f1;
    shfl.sync.bfly.b32 %f1, %f0,  4, 0x1f, 0xffffffff; max.f32 %f0, %f0, %f1;
    shfl.sync.bfly.b32 %f1, %f0,  2, 0x1f, 0xffffffff; max.f32 %f0, %f0, %f1;
    shfl.sync.bfly.b32 %f1, %f0,  1, 0x1f, 0xffffffff; max.f32 %f0, %f0, %f1;
    mul.f32 %f1, %f0, 0f3B124925;
    setp.gt.f32 %p4, %f0, 0f00000000;
    div.rn.f32 %f2, 0f43E00000, %f0;
    selp.f32 %f2, %f2, 0.0, %p4;
    mul.f32 %fh8, %fh8, %f2; mul.f32 %fh9, %fh9, %f2;
    mul.f32 %fh10, %fh10, %f2; mul.f32 %fh11, %fh11, %f2;
    cvt.rn.satfinite.e4m3x2.f32 %he0, %fh9, %fh8;
    cvt.rn.satfinite.e4m3x2.f32 %he1, %fh11, %fh10;
    mov.b32 %pk0, {%he0, %he1};
    st.global.b32 [%rd18 + 1024], %pk0;
    @%p2 st.global.f32 [%rd19 + 32], %f1;

    abs.f32 %f0, %fh12; abs.f32 %f1, %fh13; max.f32 %f0, %f0, %f1;
    abs.f32 %f1, %fh14; abs.f32 %f2, %fh15; max.f32 %f1, %f1, %f2;
    max.f32 %f0, %f0, %f1;
    shfl.sync.bfly.b32 %f1, %f0, 16, 0x1f, 0xffffffff; max.f32 %f0, %f0, %f1;
    shfl.sync.bfly.b32 %f1, %f0,  8, 0x1f, 0xffffffff; max.f32 %f0, %f0, %f1;
    shfl.sync.bfly.b32 %f1, %f0,  4, 0x1f, 0xffffffff; max.f32 %f0, %f0, %f1;
    shfl.sync.bfly.b32 %f1, %f0,  2, 0x1f, 0xffffffff; max.f32 %f0, %f0, %f1;
    shfl.sync.bfly.b32 %f1, %f0,  1, 0x1f, 0xffffffff; max.f32 %f0, %f0, %f1;
    mul.f32 %f1, %f0, 0f3B124925;
    setp.gt.f32 %p4, %f0, 0f00000000;
    div.rn.f32 %f2, 0f43E00000, %f0;
    selp.f32 %f2, %f2, 0.0, %p4;
    mul.f32 %fh12, %fh12, %f2; mul.f32 %fh13, %fh13, %f2;
    mul.f32 %fh14, %fh14, %f2; mul.f32 %fh15, %fh15, %f2;
    cvt.rn.satfinite.e4m3x2.f32 %he0, %fh13, %fh12;
    cvt.rn.satfinite.e4m3x2.f32 %he1, %fh15, %fh14;
    mov.b32 %pk0, {%he0, %he1};
    st.global.b32 [%rd18 + 1536], %pk0;
    @%p2 st.global.f32 [%rd19 + 48], %f1;

L_HCV4_EXIT:
    ret;
}

// ============================================================================
// 4. q4_bf16_gemm_n4_f32
//    Grid: (M, 1, 1), Block: (128, 1, 1).
// ============================================================================
.visible .entry q4_bf16_gemm_n4_f32(
    .param .u64 p_x,
    .param .u64 p_w_bf16,
    .param .u64 p_out,
    .param .u32 p_M,
    .param .u32 p_K
)
{
    .shared .align 16 .f32 s_warp[16];
    .reg .pred %p<4>;
    .reg .u32  %r<26>;
    .reg .u64  %rd<14>;
    .reg .f32  %fa<4>, %fx<8>, %fw<8>, %ft;

    ld.param.u64 %rd0, [p_x];
    ld.param.u64 %rd1, [p_w_bf16];
    ld.param.u64 %rd2, [p_out];
    ld.param.u32 %r10, [p_M];
    ld.param.u32 %r12, [p_K];

    mov.u32 %r0, %tid.x;
    shr.u32 %r1, %r0, 5;
    and.b32 %r2, %r0, 31;
    mov.u32 %r4, %ctaid.x;

    mul.wide.u32 %rd5, %r4, %r12; shl.b64 %rd5, %rd5, 2; add.u64 %rd5, %rd0, %rd5;
    cvt.u64.u32 %rd10, %r12; shl.b64 %rd10, %rd10, 1;
    add.u64 %rd11, %rd1,  %rd10;
    add.u64 %rd12, %rd11, %rd10;
    add.u64 %rd13, %rd12, %rd10;

    mov.f32 %fa0, 0.0; mov.f32 %fa1, 0.0; mov.f32 %fa2, 0.0; mov.f32 %fa3, 0.0;
    shl.b32 %r5, %r0, 3;
    // @PDL_WAIT
L_BN4_LOOP:
    setp.ge.u32 %p0, %r5, %r12;
    @%p0 bra L_BN4_RED;

    cvt.u64.u32 %rd6, %r5;
    shl.b64 %rd8, %rd6, 2; add.u64 %rd8, %rd5, %rd8;
    ld.global.v4.f32 {%fx0, %fx1, %fx2, %fx3}, [%rd8 +  0];
    ld.global.v4.f32 {%fx4, %fx5, %fx6, %fx7}, [%rd8 + 16];

    shl.b64 %rd7, %rd6, 1;
    add.u64 %rd9, %rd1, %rd7;
    ld.global.nc.v4.u32 {%r20, %r21, %r22, %r23}, [%rd9];
    shl.b32 %r24, %r20, 16; mov.b32 %fw0, %r24; and.b32 %r24, %r20, 0xFFFF0000; mov.b32 %fw1, %r24;
    shl.b32 %r24, %r21, 16; mov.b32 %fw2, %r24; and.b32 %r24, %r21, 0xFFFF0000; mov.b32 %fw3, %r24;
    shl.b32 %r24, %r22, 16; mov.b32 %fw4, %r24; and.b32 %r24, %r22, 0xFFFF0000; mov.b32 %fw5, %r24;
    shl.b32 %r24, %r23, 16; mov.b32 %fw6, %r24; and.b32 %r24, %r23, 0xFFFF0000; mov.b32 %fw7, %r24;
    fma.rn.f32 %fa0, %fw0, %fx0, %fa0; fma.rn.f32 %fa0, %fw1, %fx1, %fa0;
    fma.rn.f32 %fa0, %fw2, %fx2, %fa0; fma.rn.f32 %fa0, %fw3, %fx3, %fa0;
    fma.rn.f32 %fa0, %fw4, %fx4, %fa0; fma.rn.f32 %fa0, %fw5, %fx5, %fa0;
    fma.rn.f32 %fa0, %fw6, %fx6, %fa0; fma.rn.f32 %fa0, %fw7, %fx7, %fa0;

    add.u64 %rd9, %rd11, %rd7;
    ld.global.nc.v4.u32 {%r20, %r21, %r22, %r23}, [%rd9];
    shl.b32 %r24, %r20, 16; mov.b32 %fw0, %r24; and.b32 %r24, %r20, 0xFFFF0000; mov.b32 %fw1, %r24;
    shl.b32 %r24, %r21, 16; mov.b32 %fw2, %r24; and.b32 %r24, %r21, 0xFFFF0000; mov.b32 %fw3, %r24;
    shl.b32 %r24, %r22, 16; mov.b32 %fw4, %r24; and.b32 %r24, %r22, 0xFFFF0000; mov.b32 %fw5, %r24;
    shl.b32 %r24, %r23, 16; mov.b32 %fw6, %r24; and.b32 %r24, %r23, 0xFFFF0000; mov.b32 %fw7, %r24;
    fma.rn.f32 %fa1, %fw0, %fx0, %fa1; fma.rn.f32 %fa1, %fw1, %fx1, %fa1;
    fma.rn.f32 %fa1, %fw2, %fx2, %fa1; fma.rn.f32 %fa1, %fw3, %fx3, %fa1;
    fma.rn.f32 %fa1, %fw4, %fx4, %fa1; fma.rn.f32 %fa1, %fw5, %fx5, %fa1;
    fma.rn.f32 %fa1, %fw6, %fx6, %fa1; fma.rn.f32 %fa1, %fw7, %fx7, %fa1;

    add.u64 %rd9, %rd12, %rd7;
    ld.global.nc.v4.u32 {%r20, %r21, %r22, %r23}, [%rd9];
    shl.b32 %r24, %r20, 16; mov.b32 %fw0, %r24; and.b32 %r24, %r20, 0xFFFF0000; mov.b32 %fw1, %r24;
    shl.b32 %r24, %r21, 16; mov.b32 %fw2, %r24; and.b32 %r24, %r21, 0xFFFF0000; mov.b32 %fw3, %r24;
    shl.b32 %r24, %r22, 16; mov.b32 %fw4, %r24; and.b32 %r24, %r22, 0xFFFF0000; mov.b32 %fw5, %r24;
    shl.b32 %r24, %r23, 16; mov.b32 %fw6, %r24; and.b32 %r24, %r23, 0xFFFF0000; mov.b32 %fw7, %r24;
    fma.rn.f32 %fa2, %fw0, %fx0, %fa2; fma.rn.f32 %fa2, %fw1, %fx1, %fa2;
    fma.rn.f32 %fa2, %fw2, %fx2, %fa2; fma.rn.f32 %fa2, %fw3, %fx3, %fa2;
    fma.rn.f32 %fa2, %fw4, %fx4, %fa2; fma.rn.f32 %fa2, %fw5, %fx5, %fa2;
    fma.rn.f32 %fa2, %fw6, %fx6, %fa2; fma.rn.f32 %fa2, %fw7, %fx7, %fa2;

    add.u64 %rd9, %rd13, %rd7;
    ld.global.nc.v4.u32 {%r20, %r21, %r22, %r23}, [%rd9];
    shl.b32 %r24, %r20, 16; mov.b32 %fw0, %r24; and.b32 %r24, %r20, 0xFFFF0000; mov.b32 %fw1, %r24;
    shl.b32 %r24, %r21, 16; mov.b32 %fw2, %r24; and.b32 %r24, %r21, 0xFFFF0000; mov.b32 %fw3, %r24;
    shl.b32 %r24, %r22, 16; mov.b32 %fw4, %r24; and.b32 %r24, %r22, 0xFFFF0000; mov.b32 %fw5, %r24;
    shl.b32 %r24, %r23, 16; mov.b32 %fw6, %r24; and.b32 %r24, %r23, 0xFFFF0000; mov.b32 %fw7, %r24;
    fma.rn.f32 %fa3, %fw0, %fx0, %fa3; fma.rn.f32 %fa3, %fw1, %fx1, %fa3;
    fma.rn.f32 %fa3, %fw2, %fx2, %fa3; fma.rn.f32 %fa3, %fw3, %fx3, %fa3;
    fma.rn.f32 %fa3, %fw4, %fx4, %fa3; fma.rn.f32 %fa3, %fw5, %fx5, %fa3;
    fma.rn.f32 %fa3, %fw6, %fx6, %fa3; fma.rn.f32 %fa3, %fw7, %fx7, %fa3;

    add.u32 %r5, %r5, 1024;
    bra L_BN4_LOOP;

L_BN4_RED:
    shfl.sync.bfly.b32 %ft, %fa0, 16, 0x1f, 0xffffffff; add.f32 %fa0, %fa0, %ft;
    shfl.sync.bfly.b32 %ft, %fa0,  8, 0x1f, 0xffffffff; add.f32 %fa0, %fa0, %ft;
    shfl.sync.bfly.b32 %ft, %fa0,  4, 0x1f, 0xffffffff; add.f32 %fa0, %fa0, %ft;
    shfl.sync.bfly.b32 %ft, %fa0,  2, 0x1f, 0xffffffff; add.f32 %fa0, %fa0, %ft;
    shfl.sync.bfly.b32 %ft, %fa0,  1, 0x1f, 0xffffffff; add.f32 %fa0, %fa0, %ft;

    shfl.sync.bfly.b32 %ft, %fa1, 16, 0x1f, 0xffffffff; add.f32 %fa1, %fa1, %ft;
    shfl.sync.bfly.b32 %ft, %fa1,  8, 0x1f, 0xffffffff; add.f32 %fa1, %fa1, %ft;
    shfl.sync.bfly.b32 %ft, %fa1,  4, 0x1f, 0xffffffff; add.f32 %fa1, %fa1, %ft;
    shfl.sync.bfly.b32 %ft, %fa1,  2, 0x1f, 0xffffffff; add.f32 %fa1, %fa1, %ft;
    shfl.sync.bfly.b32 %ft, %fa1,  1, 0x1f, 0xffffffff; add.f32 %fa1, %fa1, %ft;

    shfl.sync.bfly.b32 %ft, %fa2, 16, 0x1f, 0xffffffff; add.f32 %fa2, %fa2, %ft;
    shfl.sync.bfly.b32 %ft, %fa2,  8, 0x1f, 0xffffffff; add.f32 %fa2, %fa2, %ft;
    shfl.sync.bfly.b32 %ft, %fa2,  4, 0x1f, 0xffffffff; add.f32 %fa2, %fa2, %ft;
    shfl.sync.bfly.b32 %ft, %fa2,  2, 0x1f, 0xffffffff; add.f32 %fa2, %fa2, %ft;
    shfl.sync.bfly.b32 %ft, %fa2,  1, 0x1f, 0xffffffff; add.f32 %fa2, %fa2, %ft;

    shfl.sync.bfly.b32 %ft, %fa3, 16, 0x1f, 0xffffffff; add.f32 %fa3, %fa3, %ft;
    shfl.sync.bfly.b32 %ft, %fa3,  8, 0x1f, 0xffffffff; add.f32 %fa3, %fa3, %ft;
    shfl.sync.bfly.b32 %ft, %fa3,  4, 0x1f, 0xffffffff; add.f32 %fa3, %fa3, %ft;
    shfl.sync.bfly.b32 %ft, %fa3,  2, 0x1f, 0xffffffff; add.f32 %fa3, %fa3, %ft;
    shfl.sync.bfly.b32 %ft, %fa3,  1, 0x1f, 0xffffffff; add.f32 %fa3, %fa3, %ft;

    setp.eq.u32 %p1, %r2, 0;
    mov.u64 %rd6, s_warp; cvt.u64.u32 %rd7, %r1; shl.b64 %rd7, %rd7, 4; add.u64 %rd6, %rd6, %rd7;
    @%p1 st.shared.v4.f32 [%rd6], {%fa0, %fa1, %fa2, %fa3};
    bar.sync 0;
    // @PDL_LAUNCH

    setp.lt.u32 %p2, %r0, 4;
    @!%p2 bra L_BN4_EXIT;
    mov.u64 %rd6, s_warp; cvt.u64.u32 %rd7, %r0; shl.b64 %rd7, %rd7, 2; add.u64 %rd6, %rd6, %rd7;
    ld.shared.f32 %fa0, [%rd6 +  0];
    ld.shared.f32 %fa1, [%rd6 + 16];
    ld.shared.f32 %fa2, [%rd6 + 32];
    ld.shared.f32 %fa3, [%rd6 + 48];
    add.f32 %fa0, %fa0, %fa1; add.f32 %fa2, %fa2, %fa3; add.f32 %fa0, %fa0, %fa2;
    shl.b32 %r6, %r4, 2; add.u32 %r6, %r6, %r0;
    cvt.u64.u32 %rd8, %r6; shl.b64 %rd8, %rd8, 2; add.u64 %rd8, %rd2, %rd8;
    st.global.f32 [%rd8], %fa0;

L_BN4_EXIT:
    ret;
}

// ============================================================================
// 5. q4_embed_gather_bf16_to_hc_f32
//    Direct VRAM BF16 embedding gather + replicate across hc_count streams -> d_h!
//    Grid: (ceil(H/128), M, 1), Block: (128, 1, 1). 0-ULP bit-exact!
// ============================================================================
.visible .entry q4_embed_gather_bf16_to_hc_f32(
    .param .u64 p_embed_bf16,
    .param .u64 p_tok_ids,
    .param .u64 p_h,
    .param .u32 p_H,
    .param .u32 p_hc,
    .param .u32 p_vocab
)
{
    .reg .pred %p<3>;
    .reg .u32  %r<12>;
    .reg .u64  %rd<10>;
    .reg .f32  %f0;

    ld.param.u64 %rd0, [p_embed_bf16];
    ld.param.u64 %rd1, [p_tok_ids];
    ld.param.u64 %rd2, [p_h];
    ld.param.u32 %r0,  [p_H];
    ld.param.u32 %r1,  [p_hc];
    ld.param.u32 %r2,  [p_vocab];

    mov.u32 %r3, %ctaid.x; shl.b32 %r3, %r3, 7; mov.u32 %r4, %tid.x; add.u32 %r3, %r3, %r4;
    setp.ge.u32 %p0, %r3, %r0;
    @%p0 bra L_EG_EXIT;
    mov.u32 %r5, %ctaid.y;                             // tok idx

    cvt.u64.u32 %rd3, %r5; shl.b64 %rd3, %rd3, 2; add.u64 %rd3, %rd1, %rd3;
    ld.global.nc.u32 %r6, [%rd3];
    sub.u32 %r7, %r2, 1; min.u32 %r6, %r6, %r7;

    mul.wide.u32 %rd4, %r6, %r0; cvt.u64.u32 %rd5, %r3; add.u64 %rd4, %rd4, %rd5;
    shl.b64 %rd4, %rd4, 1; add.u64 %rd4, %rd0, %rd4;
    ld.global.nc.u16 %r8, [%rd4];
    shl.b32 %r8, %r8, 16; mov.b32 %f0, %r8;

    mul.lo.u32 %r9, %r5, %r1;
    mul.wide.u32 %rd6, %r9, %r0; add.u64 %rd6, %rd6, %rd5; shl.b64 %rd6, %rd6, 2;
    add.u64 %rd6, %rd2, %rd6;
    cvt.u64.u32 %rd7, %r0; shl.b64 %rd7, %rd7, 2;      // H * 4
    mov.u32 %r10, 0;
L_EG_C:
    setp.ge.u32 %p1, %r10, %r1;
    @%p1 bra L_EG_EXIT;
    st.global.f32 [%rd6], %f0;
    add.u64 %rd6, %rd6, %rd7;
    add.u32 %r10, %r10, 1;
    bra L_EG_C;

L_EG_EXIT:
    ret;
}

// ============================================================================
// 6. q4_ple_gather_fp8_vram_f32
//    Direct VRAM FP8 PLE gather via precomputed row_ids[M * 16] + e4m3_lut[256]!
//    Grid: (16, M, 1), Block: (128, 1, 1). 100% coalesced 128B reads! 0-ULP!
// ============================================================================
.visible .entry q4_ple_gather_fp8_vram_f32(
    .param .u64 p_ple_vram,
    .param .u64 p_row_ids,
    .param .u64 p_e4m3_lut,
    .param .u64 p_out,
    .param .f32 p_weight_scale
)
{
    .reg .u32 %r<8>;
    .reg .u64 %rd<10>;
    .reg .f32 %f<3>;

    ld.param.u64 %rd0, [p_ple_vram];
    ld.param.u64 %rd1, [p_row_ids];
    ld.param.u64 %rd2, [p_e4m3_lut];
    ld.param.u64 %rd3, [p_out];
    ld.param.f32 %f1,  [p_weight_scale];

    mov.u32 %r0, %ctaid.x;                             // head 0..15
    mov.u32 %r1, %ctaid.y;                             // tok 0..M-1
    mov.u32 %r2, %tid.x;                               // j 0..127

    shl.b32 %r3, %r1, 4; add.u32 %r3, %r3, %r0;        // tok * 16 + head
    cvt.u64.u32 %rd4, %r3; shl.b64 %rd4, %rd4, 2; add.u64 %rd4, %rd1, %rd4;
    ld.global.nc.u32 %r4, [%rd4];                      // global_row

    cvt.u64.u32 %rd5, %r4; shl.b64 %rd5, %rd5, 7;      // global_row * 128
    cvt.u64.u32 %rd6, %r2; add.u64 %rd5, %rd5, %rd6; add.u64 %rd5, %rd0, %rd5;
    ld.global.nc.u8 %r5, [%rd5];

    cvt.u64.u32 %rd7, %r5; shl.b64 %rd7, %rd7, 2; add.u64 %rd7, %rd2, %rd7;
    ld.global.nc.f32 %f0, [%rd7];
    mul.f32 %f0, %f0, %f1;

    shl.b32 %r6, %r3, 7; add.u32 %r6, %r6, %r2;        // tok * 2048 + head * 128 + j
    cvt.u64.u32 %rd8, %r6; shl.b64 %rd8, %rd8, 2; add.u64 %rd8, %rd3, %rd8;
    st.global.f32 [%rd8], %f0;
    ret;
}

// ============================================================================
// 7. q4_hc_combine_norm_quant_inj_f32
//    512-thread single-pass HC combine + RMSNorm + fused FP8 quant + fused hc.inject!
//    Grid: (M, 1, 1), Block: (512, 1, 1).
// ============================================================================
.visible .entry q4_hc_combine_norm_quant_inj_f32(
    .param .u64 p_h,
    .param .u64 p_blk,
    .param .u64 p_inj_in,
    .param .u64 p_w_norm,
    .param .u64 p_xn,
    .param .u64 p_xq,
    .param .u64 p_xs,
    .param .u64 p_w_inj,
    .param .u64 p_out_inj,
    .param .f32 p_eps,
    .param .f32 p_inv_hc,
    .param .u32 p_do_combine,
    .param .u32 p_has_inj
)
{
    .shared .align 16 .f32 s_warp[16];
    .shared .align 16 .f32 s_inj[64];
    .reg .pred %p<8>;
    .reg .b16  %he<2>;
    .reg .b32  %pk<2>;
    .reg .u32  %r<24>;
    .reg .u64  %rd<24>, %rd_wi<4>;
    .reg .f32  %fh<16>, %fb<4>, %fi<4>, %f<14>;

    ld.param.u64 %rd0,  [p_h];
    ld.param.u64 %rd1,  [p_blk];
    ld.param.u64 %rd2,  [p_inj_in];
    ld.param.u64 %rd3,  [p_w_norm];
    ld.param.u64 %rd4,  [p_xn];
    ld.param.u64 %rd15, [p_xq];
    ld.param.u64 %rd16, [p_xs];
    ld.param.u64 %rd20, [p_w_inj];
    ld.param.u64 %rd21, [p_out_inj];
    ld.param.f32 %f9,   [p_eps];
    ld.param.f32 %f10,  [p_inv_hc];
    ld.param.u32 %r2,   [p_do_combine];
    ld.param.u32 %r3,   [p_has_inj];

    mov.u32 %r5,  %ctaid.x;
    mov.u32 %r0,  %tid.x;
    shr.u32 %r4,  %r0, 7;
    and.b32 %r6,  %r0, 127;
    shr.u32 %r7,  %r6, 5;
    and.b32 %r8,  %r0, 31;
    shr.u32 %r15, %r0, 5;

    shl.b32 %r9, %r5, 2; add.u32 %r9, %r9, %r4;
    shl.b32 %r10, %r6, 2;
    cvt.u64.u32 %rd5, %r9; shl.b64 %rd5, %rd5, 11;
    cvt.u64.u32 %rd6, %r10; add.u64 %rd17, %rd5, %rd6;
    shl.b64 %rd7, %rd17, 2;
    add.u64 %rd8,  %rd0, %rd7;
    add.u64 %rd9,  %rd4, %rd7;

    cvt.u64.u32 %rd10, %r5; shl.b64 %rd10, %rd10, 11; add.u64 %rd10, %rd10, %rd6;
    shl.b64 %rd10, %rd10, 2; add.u64 %rd10, %rd1, %rd10;

    cvt.u64.u32 %rd11, %r4; shl.b64 %rd11, %rd11, 11; add.u64 %rd11, %rd11, %rd6;
    shl.b64 %rd11, %rd11, 1; add.u64 %rd11, %rd3, %rd11;

    mov.f32 %f8, 1.0;
    setp.ne.u32 %p0, %r2, 0;
    setp.ne.u32 %p1, %r3, 0;
    // @PDL_WAIT
    @!%p0 bra L_HCF_NOINJ;
    @!%p1 bra L_HCF_NOINJ;
    cvt.u64.u32 %rd12, %r9; shl.b64 %rd12, %rd12, 2; add.u64 %rd12, %rd2, %rd12;
    ld.global.f32 %f8, [%rd12];
L_HCF_NOINJ:

    ld.global.v4.f32 {%fh0,  %fh1,  %fh2,  %fh3},  [%rd8 +    0];
    ld.global.v4.f32 {%fh4,  %fh5,  %fh6,  %fh7},  [%rd8 + 2048];
    ld.global.v4.f32 {%fh8,  %fh9,  %fh10, %fh11}, [%rd8 + 4096];
    ld.global.v4.f32 {%fh12, %fh13, %fh14, %fh15}, [%rd8 + 6144];

    @!%p0 bra L_HCF_SQ;
    ld.global.v4.f32 {%fb0, %fb1, %fb2, %fb3}, [%rd10 +    0];
    fma.rn.f32 %fh0,  %f8, %fb0, %fh0;  fma.rn.f32 %fh1,  %f8, %fb1, %fh1;
    fma.rn.f32 %fh2,  %f8, %fb2, %fh2;  fma.rn.f32 %fh3,  %f8, %fb3, %fh3;
    st.global.v4.f32 [%rd8 +    0], {%fh0,  %fh1,  %fh2,  %fh3};

    ld.global.v4.f32 {%fb0, %fb1, %fb2, %fb3}, [%rd10 + 2048];
    fma.rn.f32 %fh4,  %f8, %fb0, %fh4;  fma.rn.f32 %fh5,  %f8, %fb1, %fh5;
    fma.rn.f32 %fh6,  %f8, %fb2, %fh6;  fma.rn.f32 %fh7,  %f8, %fb3, %fh7;
    st.global.v4.f32 [%rd8 + 2048], {%fh4,  %fh5,  %fh6,  %fh7};

    ld.global.v4.f32 {%fb0, %fb1, %fb2, %fb3}, [%rd10 + 4096];
    fma.rn.f32 %fh8,  %f8, %fb0, %fh8;  fma.rn.f32 %fh9,  %f8, %fb1, %fh9;
    fma.rn.f32 %fh10, %f8, %fb2, %fh10; fma.rn.f32 %fh11, %f8, %fb3, %fh11;
    st.global.v4.f32 [%rd8 + 4096], {%fh8,  %fh9,  %fh10, %fh11};

    ld.global.v4.f32 {%fb0, %fb1, %fb2, %fb3}, [%rd10 + 6144];
    fma.rn.f32 %fh12, %f8, %fb0, %fh12; fma.rn.f32 %fh13, %f8, %fb1, %fh13;
    fma.rn.f32 %fh14, %f8, %fb2, %fh14; fma.rn.f32 %fh15, %f8, %fb3, %fh15;
    st.global.v4.f32 [%rd8 + 6144], {%fh12, %fh13, %fh14, %fh15};

L_HCF_SQ:
    mul.f32 %f0, %fh0, %fh0;
    fma.rn.f32 %f0, %fh1,  %fh1,  %f0; fma.rn.f32 %f0, %fh2,  %fh2,  %f0; fma.rn.f32 %f0, %fh3,  %fh3,  %f0;
    fma.rn.f32 %f0, %fh4,  %fh4,  %f0; fma.rn.f32 %f0, %fh5,  %fh5,  %f0; fma.rn.f32 %f0, %fh6,  %fh6,  %f0; fma.rn.f32 %f0, %fh7,  %fh7,  %f0;
    fma.rn.f32 %f0, %fh8,  %fh8,  %f0; fma.rn.f32 %f0, %fh9,  %fh9,  %f0; fma.rn.f32 %f0, %fh10, %fh10, %f0; fma.rn.f32 %f0, %fh11, %fh11, %f0;
    fma.rn.f32 %f0, %fh12, %fh12, %f0; fma.rn.f32 %f0, %fh13, %fh13, %f0; fma.rn.f32 %f0, %fh14, %fh14, %f0; fma.rn.f32 %f0, %fh15, %fh15, %f0;

    shfl.sync.bfly.b32 %f2, %f0, 16, 0x1f, 0xffffffff; add.f32 %f0, %f0, %f2;
    shfl.sync.bfly.b32 %f2, %f0,  8, 0x1f, 0xffffffff; add.f32 %f0, %f0, %f2;
    shfl.sync.bfly.b32 %f2, %f0,  4, 0x1f, 0xffffffff; add.f32 %f0, %f0, %f2;
    shfl.sync.bfly.b32 %f2, %f0,  2, 0x1f, 0xffffffff; add.f32 %f0, %f0, %f2;
    shfl.sync.bfly.b32 %f2, %f0,  1, 0x1f, 0xffffffff; add.f32 %f0, %f0, %f2;
    setp.eq.u32 %p2, %r8, 0;
    mov.u64 %rd13, s_warp; cvt.u64.u32 %rd14, %r15; shl.b64 %rd14, %rd14, 2; add.u64 %rd13, %rd13, %rd14;
    @%p2 st.shared.f32 [%rd13], %f0;
    bar.sync 0;

    shl.b32 %r16, %r4, 4; cvt.u64.u32 %rd14, %r16; mov.u64 %rd13, s_warp; add.u64 %rd13, %rd13, %rd14;
    ld.shared.f32 %f3, [%rd13 +  0]; ld.shared.f32 %f4, [%rd13 +  4];
    ld.shared.f32 %f5, [%rd13 +  8]; ld.shared.f32 %f6, [%rd13 + 12];
    add.f32 %f3, %f3, %f4; add.f32 %f5, %f5, %f6; add.f32 %f3, %f3, %f5;
    mul.f32 %f3, %f3, 0f3A000000;
    add.f32 %f3, %f3, %f9;
    rsqrt.approx.f32 %f7, %f3;

    ld.global.v2.u32 {%r11, %r12}, [%rd11 +    0];
    shl.b32 %r13, %r11, 16; mov.b32 %fb0, %r13; add.f32 %fb0, %fb0, 1.0; mul.f32 %fh0, %fh0, %f7; mul.f32 %fh0, %fh0, %fb0;
    and.b32 %r13, %r11, 0xFFFF0000; mov.b32 %fb1, %r13; add.f32 %fb1, %fb1, 1.0; mul.f32 %fh1, %fh1, %f7; mul.f32 %fh1, %fh1, %fb1;
    shl.b32 %r13, %r12, 16; mov.b32 %fb2, %r13; add.f32 %fb2, %fb2, 1.0; mul.f32 %fh2, %fh2, %f7; mul.f32 %fh2, %fh2, %fb2;
    and.b32 %r13, %r12, 0xFFFF0000; mov.b32 %fb3, %r13; add.f32 %fb3, %fb3, 1.0; mul.f32 %fh3, %fh3, %f7; mul.f32 %fh3, %fh3, %fb3;
    st.global.v4.f32 [%rd9 +    0], {%fh0, %fh1, %fh2, %fh3};

    ld.global.v2.u32 {%r11, %r12}, [%rd11 + 1024];
    shl.b32 %r13, %r11, 16; mov.b32 %fb0, %r13; add.f32 %fb0, %fb0, 1.0; mul.f32 %fh4, %fh4, %f7; mul.f32 %fh4, %fh4, %fb0;
    and.b32 %r13, %r11, 0xFFFF0000; mov.b32 %fb1, %r13; add.f32 %fb1, %fb1, 1.0; mul.f32 %fh5, %fh5, %f7; mul.f32 %fh5, %fh5, %fb1;
    shl.b32 %r13, %r12, 16; mov.b32 %fb2, %r13; add.f32 %fb2, %fb2, 1.0; mul.f32 %fh6, %fh6, %f7; mul.f32 %fh6, %fh6, %fb2;
    and.b32 %r13, %r12, 0xFFFF0000; mov.b32 %fb3, %r13; add.f32 %fb3, %fb3, 1.0; mul.f32 %fh7, %fh7, %f7; mul.f32 %fh7, %fh7, %fb3;
    st.global.v4.f32 [%rd9 + 2048], {%fh4, %fh5, %fh6, %fh7};

    ld.global.v2.u32 {%r11, %r12}, [%rd11 + 2048];
    shl.b32 %r13, %r11, 16; mov.b32 %fb0, %r13; add.f32 %fb0, %fb0, 1.0; mul.f32 %fh8,  %fh8,  %f7; mul.f32 %fh8,  %fh8,  %fb0;
    and.b32 %r13, %r11, 0xFFFF0000; mov.b32 %fb1, %r13; add.f32 %fb1, %fb1, 1.0; mul.f32 %fh9,  %fh9,  %f7; mul.f32 %fh9,  %fh9,  %fb1;
    shl.b32 %r13, %r12, 16; mov.b32 %fb2, %r13; add.f32 %fb2, %fb2, 1.0; mul.f32 %fh10, %fh10, %f7; mul.f32 %fh10, %fh10, %fb2;
    and.b32 %r13, %r12, 0xFFFF0000; mov.b32 %fb3, %r13; add.f32 %fb3, %fb3, 1.0; mul.f32 %fh11, %fh11, %f7; mul.f32 %fh11, %fh11, %fb3;
    st.global.v4.f32 [%rd9 + 4096], {%fh8, %fh9, %fh10, %fh11};

    ld.global.v2.u32 {%r11, %r12}, [%rd11 + 3072];
    shl.b32 %r13, %r11, 16; mov.b32 %fb0, %r13; add.f32 %fb0, %fb0, 1.0; mul.f32 %fh12, %fh12, %f7; mul.f32 %fh12, %fh12, %fb0;
    and.b32 %r13, %r11, 0xFFFF0000; mov.b32 %fb1, %r13; add.f32 %fb1, %fb1, 1.0; mul.f32 %fh13, %fh13, %f7; mul.f32 %fh13, %fh13, %fb1;
    shl.b32 %r13, %r12, 16; mov.b32 %fb2, %r13; add.f32 %fb2, %fb2, 1.0; mul.f32 %fh14, %fh14, %f7; mul.f32 %fh14, %fh14, %fb2;
    and.b32 %r13, %r12, 0xFFFF0000; mov.b32 %fb3, %r13; add.f32 %fb3, %fb3, 1.0; mul.f32 %fh15, %fh15, %f7; mul.f32 %fh15, %fh15, %fb3;
    st.global.v4.f32 [%rd9 + 6144], {%fh12, %fh13, %fh14, %fh15};

    setp.eq.u64 %p5, %rd20, 0;
    @%p5 bra L_HCF_QUANT;
    cvt.u64.u32 %rd22, %r4; shl.b64 %rd22, %rd22, 11; add.u64 %rd22, %rd22, %rd6; shl.b64 %rd22, %rd22, 1;
    add.u64 %rd_wi0, %rd20, %rd22;
    add.u64 %rd_wi1, %rd_wi0, 16384;
    add.u64 %rd_wi2, %rd_wi1, 16384;
    add.u64 %rd_wi3, %rd_wi2, 16384;
    mov.f32 %fi0, 0.0; mov.f32 %fi1, 0.0; mov.f32 %fi2, 0.0; mov.f32 %fi3, 0.0;
    ld.global.v2.u32 {%r18, %r19}, [%rd_wi0 +    0];
    shl.b32 %r20, %r18, 16; mov.b32 %fb0, %r20; fma.rn.f32 %fi0, %fb0, %fh0, %fi0;
    and.b32 %r20, %r18, 0xFFFF0000; mov.b32 %fb1, %r20; fma.rn.f32 %fi0, %fb1, %fh1, %fi0;
    shl.b32 %r20, %r19, 16; mov.b32 %fb2, %r20; fma.rn.f32 %fi0, %fb2, %fh2, %fi0;
    and.b32 %r20, %r19, 0xFFFF0000; mov.b32 %fb3, %r20; fma.rn.f32 %fi0, %fb3, %fh3, %fi0;
    ld.global.v2.u32 {%r18, %r19}, [%rd_wi1 +    0];
    shl.b32 %r20, %r18, 16; mov.b32 %fb0, %r20; fma.rn.f32 %fi1, %fb0, %fh0, %fi1;
    and.b32 %r20, %r18, 0xFFFF0000; mov.b32 %fb1, %r20; fma.rn.f32 %fi1, %fb1, %fh1, %fi1;
    shl.b32 %r20, %r19, 16; mov.b32 %fb2, %r20; fma.rn.f32 %fi1, %fb2, %fh2, %fi1;
    and.b32 %r20, %r19, 0xFFFF0000; mov.b32 %fb3, %r20; fma.rn.f32 %fi1, %fb3, %fh3, %fi1;
    ld.global.v2.u32 {%r18, %r19}, [%rd_wi2 +    0];
    shl.b32 %r20, %r18, 16; mov.b32 %fb0, %r20; fma.rn.f32 %fi2, %fb0, %fh0, %fi2;
    and.b32 %r20, %r18, 0xFFFF0000; mov.b32 %fb1, %r20; fma.rn.f32 %fi2, %fb1, %fh1, %fi2;
    shl.b32 %r20, %r19, 16; mov.b32 %fb2, %r20; fma.rn.f32 %fi2, %fb2, %fh2, %fi2;
    and.b32 %r20, %r19, 0xFFFF0000; mov.b32 %fb3, %r20; fma.rn.f32 %fi2, %fb3, %fh3, %fi2;
    ld.global.v2.u32 {%r18, %r19}, [%rd_wi3 +    0];
    shl.b32 %r20, %r18, 16; mov.b32 %fb0, %r20; fma.rn.f32 %fi3, %fb0, %fh0, %fi3;
    and.b32 %r20, %r18, 0xFFFF0000; mov.b32 %fb1, %r20; fma.rn.f32 %fi3, %fb1, %fh1, %fi3;
    shl.b32 %r20, %r19, 16; mov.b32 %fb2, %r20; fma.rn.f32 %fi3, %fb2, %fh2, %fi3;
    and.b32 %r20, %r19, 0xFFFF0000; mov.b32 %fb3, %r20; fma.rn.f32 %fi3, %fb3, %fh3, %fi3;
    ld.global.v2.u32 {%r18, %r19}, [%rd_wi0 + 1024];
    shl.b32 %r20, %r18, 16; mov.b32 %fb0, %r20; fma.rn.f32 %fi0, %fb0, %fh4, %fi0;
    and.b32 %r20, %r18, 0xFFFF0000; mov.b32 %fb1, %r20; fma.rn.f32 %fi0, %fb1, %fh5, %fi0;
    shl.b32 %r20, %r19, 16; mov.b32 %fb2, %r20; fma.rn.f32 %fi0, %fb2, %fh6, %fi0;
    and.b32 %r20, %r19, 0xFFFF0000; mov.b32 %fb3, %r20; fma.rn.f32 %fi0, %fb3, %fh7, %fi0;
    ld.global.v2.u32 {%r18, %r19}, [%rd_wi1 + 1024];
    shl.b32 %r20, %r18, 16; mov.b32 %fb0, %r20; fma.rn.f32 %fi1, %fb0, %fh4, %fi1;
    and.b32 %r20, %r18, 0xFFFF0000; mov.b32 %fb1, %r20; fma.rn.f32 %fi1, %fb1, %fh5, %fi1;
    shl.b32 %r20, %r19, 16; mov.b32 %fb2, %r20; fma.rn.f32 %fi1, %fb2, %fh6, %fi1;
    and.b32 %r20, %r19, 0xFFFF0000; mov.b32 %fb3, %r20; fma.rn.f32 %fi1, %fb3, %fh7, %fi1;
    ld.global.v2.u32 {%r18, %r19}, [%rd_wi2 + 1024];
    shl.b32 %r20, %r18, 16; mov.b32 %fb0, %r20; fma.rn.f32 %fi2, %fb0, %fh4, %fi2;
    and.b32 %r20, %r18, 0xFFFF0000; mov.b32 %fb1, %r20; fma.rn.f32 %fi2, %fb1, %fh5, %fi2;
    shl.b32 %r20, %r19, 16; mov.b32 %fb2, %r20; fma.rn.f32 %fi2, %fb2, %fh6, %fi2;
    and.b32 %r20, %r19, 0xFFFF0000; mov.b32 %fb3, %r20; fma.rn.f32 %fi2, %fb3, %fh7, %fi2;
    ld.global.v2.u32 {%r18, %r19}, [%rd_wi3 + 1024];
    shl.b32 %r20, %r18, 16; mov.b32 %fb0, %r20; fma.rn.f32 %fi3, %fb0, %fh4, %fi3;
    and.b32 %r20, %r18, 0xFFFF0000; mov.b32 %fb1, %r20; fma.rn.f32 %fi3, %fb1, %fh5, %fi3;
    shl.b32 %r20, %r19, 16; mov.b32 %fb2, %r20; fma.rn.f32 %fi3, %fb2, %fh6, %fi3;
    and.b32 %r20, %r19, 0xFFFF0000; mov.b32 %fb3, %r20; fma.rn.f32 %fi3, %fb3, %fh7, %fi3;
    ld.global.v2.u32 {%r18, %r19}, [%rd_wi0 + 2048];
    shl.b32 %r20, %r18, 16; mov.b32 %fb0, %r20; fma.rn.f32 %fi0, %fb0, %fh8, %fi0;
    and.b32 %r20, %r18, 0xFFFF0000; mov.b32 %fb1, %r20; fma.rn.f32 %fi0, %fb1, %fh9, %fi0;
    shl.b32 %r20, %r19, 16; mov.b32 %fb2, %r20; fma.rn.f32 %fi0, %fb2, %fh10, %fi0;
    and.b32 %r20, %r19, 0xFFFF0000; mov.b32 %fb3, %r20; fma.rn.f32 %fi0, %fb3, %fh11, %fi0;
    ld.global.v2.u32 {%r18, %r19}, [%rd_wi1 + 2048];
    shl.b32 %r20, %r18, 16; mov.b32 %fb0, %r20; fma.rn.f32 %fi1, %fb0, %fh8, %fi1;
    and.b32 %r20, %r18, 0xFFFF0000; mov.b32 %fb1, %r20; fma.rn.f32 %fi1, %fb1, %fh9, %fi1;
    shl.b32 %r20, %r19, 16; mov.b32 %fb2, %r20; fma.rn.f32 %fi1, %fb2, %fh10, %fi1;
    and.b32 %r20, %r19, 0xFFFF0000; mov.b32 %fb3, %r20; fma.rn.f32 %fi1, %fb3, %fh11, %fi1;
    ld.global.v2.u32 {%r18, %r19}, [%rd_wi2 + 2048];
    shl.b32 %r20, %r18, 16; mov.b32 %fb0, %r20; fma.rn.f32 %fi2, %fb0, %fh8, %fi2;
    and.b32 %r20, %r18, 0xFFFF0000; mov.b32 %fb1, %r20; fma.rn.f32 %fi2, %fb1, %fh9, %fi2;
    shl.b32 %r20, %r19, 16; mov.b32 %fb2, %r20; fma.rn.f32 %fi2, %fb2, %fh10, %fi2;
    and.b32 %r20, %r19, 0xFFFF0000; mov.b32 %fb3, %r20; fma.rn.f32 %fi2, %fb3, %fh11, %fi2;
    ld.global.v2.u32 {%r18, %r19}, [%rd_wi3 + 2048];
    shl.b32 %r20, %r18, 16; mov.b32 %fb0, %r20; fma.rn.f32 %fi3, %fb0, %fh8, %fi3;
    and.b32 %r20, %r18, 0xFFFF0000; mov.b32 %fb1, %r20; fma.rn.f32 %fi3, %fb1, %fh9, %fi3;
    shl.b32 %r20, %r19, 16; mov.b32 %fb2, %r20; fma.rn.f32 %fi3, %fb2, %fh10, %fi3;
    and.b32 %r20, %r19, 0xFFFF0000; mov.b32 %fb3, %r20; fma.rn.f32 %fi3, %fb3, %fh11, %fi3;
    ld.global.v2.u32 {%r18, %r19}, [%rd_wi0 + 3072];
    shl.b32 %r20, %r18, 16; mov.b32 %fb0, %r20; fma.rn.f32 %fi0, %fb0, %fh12, %fi0;
    and.b32 %r20, %r18, 0xFFFF0000; mov.b32 %fb1, %r20; fma.rn.f32 %fi0, %fb1, %fh13, %fi0;
    shl.b32 %r20, %r19, 16; mov.b32 %fb2, %r20; fma.rn.f32 %fi0, %fb2, %fh14, %fi0;
    and.b32 %r20, %r19, 0xFFFF0000; mov.b32 %fb3, %r20; fma.rn.f32 %fi0, %fb3, %fh15, %fi0;
    ld.global.v2.u32 {%r18, %r19}, [%rd_wi1 + 3072];
    shl.b32 %r20, %r18, 16; mov.b32 %fb0, %r20; fma.rn.f32 %fi1, %fb0, %fh12, %fi1;
    and.b32 %r20, %r18, 0xFFFF0000; mov.b32 %fb1, %r20; fma.rn.f32 %fi1, %fb1, %fh13, %fi1;
    shl.b32 %r20, %r19, 16; mov.b32 %fb2, %r20; fma.rn.f32 %fi1, %fb2, %fh14, %fi1;
    and.b32 %r20, %r19, 0xFFFF0000; mov.b32 %fb3, %r20; fma.rn.f32 %fi1, %fb3, %fh15, %fi1;
    ld.global.v2.u32 {%r18, %r19}, [%rd_wi2 + 3072];
    shl.b32 %r20, %r18, 16; mov.b32 %fb0, %r20; fma.rn.f32 %fi2, %fb0, %fh12, %fi2;
    and.b32 %r20, %r18, 0xFFFF0000; mov.b32 %fb1, %r20; fma.rn.f32 %fi2, %fb1, %fh13, %fi2;
    shl.b32 %r20, %r19, 16; mov.b32 %fb2, %r20; fma.rn.f32 %fi2, %fb2, %fh14, %fi2;
    and.b32 %r20, %r19, 0xFFFF0000; mov.b32 %fb3, %r20; fma.rn.f32 %fi2, %fb3, %fh15, %fi2;
    ld.global.v2.u32 {%r18, %r19}, [%rd_wi3 + 3072];
    shl.b32 %r20, %r18, 16; mov.b32 %fb0, %r20; fma.rn.f32 %fi3, %fb0, %fh12, %fi3;
    and.b32 %r20, %r18, 0xFFFF0000; mov.b32 %fb1, %r20; fma.rn.f32 %fi3, %fb1, %fh13, %fi3;
    shl.b32 %r20, %r19, 16; mov.b32 %fb2, %r20; fma.rn.f32 %fi3, %fb2, %fh14, %fi3;
    and.b32 %r20, %r19, 0xFFFF0000; mov.b32 %fb3, %r20; fma.rn.f32 %fi3, %fb3, %fh15, %fi3;

    shfl.sync.bfly.b32 %f0, %fi0, 16, 0x1f, 0xffffffff; add.f32 %fi0, %fi0, %f0;
    shfl.sync.bfly.b32 %f0, %fi0,  8, 0x1f, 0xffffffff; add.f32 %fi0, %fi0, %f0;
    shfl.sync.bfly.b32 %f0, %fi0,  4, 0x1f, 0xffffffff; add.f32 %fi0, %fi0, %f0;
    shfl.sync.bfly.b32 %f0, %fi0,  2, 0x1f, 0xffffffff; add.f32 %fi0, %fi0, %f0;
    shfl.sync.bfly.b32 %f0, %fi0,  1, 0x1f, 0xffffffff; add.f32 %fi0, %fi0, %f0;

    shfl.sync.bfly.b32 %f0, %fi1, 16, 0x1f, 0xffffffff; add.f32 %fi1, %fi1, %f0;
    shfl.sync.bfly.b32 %f0, %fi1,  8, 0x1f, 0xffffffff; add.f32 %fi1, %fi1, %f0;
    shfl.sync.bfly.b32 %f0, %fi1,  4, 0x1f, 0xffffffff; add.f32 %fi1, %fi1, %f0;
    shfl.sync.bfly.b32 %f0, %fi1,  2, 0x1f, 0xffffffff; add.f32 %fi1, %fi1, %f0;
    shfl.sync.bfly.b32 %f0, %fi1,  1, 0x1f, 0xffffffff; add.f32 %fi1, %fi1, %f0;

    shfl.sync.bfly.b32 %f0, %fi2, 16, 0x1f, 0xffffffff; add.f32 %fi2, %fi2, %f0;
    shfl.sync.bfly.b32 %f0, %fi2,  8, 0x1f, 0xffffffff; add.f32 %fi2, %fi2, %f0;
    shfl.sync.bfly.b32 %f0, %fi2,  4, 0x1f, 0xffffffff; add.f32 %fi2, %fi2, %f0;
    shfl.sync.bfly.b32 %f0, %fi2,  2, 0x1f, 0xffffffff; add.f32 %fi2, %fi2, %f0;
    shfl.sync.bfly.b32 %f0, %fi2,  1, 0x1f, 0xffffffff; add.f32 %fi2, %fi2, %f0;

    shfl.sync.bfly.b32 %f0, %fi3, 16, 0x1f, 0xffffffff; add.f32 %fi3, %fi3, %f0;
    shfl.sync.bfly.b32 %f0, %fi3,  8, 0x1f, 0xffffffff; add.f32 %fi3, %fi3, %f0;
    shfl.sync.bfly.b32 %f0, %fi3,  4, 0x1f, 0xffffffff; add.f32 %fi3, %fi3, %f0;
    shfl.sync.bfly.b32 %f0, %fi3,  2, 0x1f, 0xffffffff; add.f32 %fi3, %fi3, %f0;
    shfl.sync.bfly.b32 %f0, %fi3,  1, 0x1f, 0xffffffff; add.f32 %fi3, %fi3, %f0;

    mov.u64 %rd22, s_inj; cvt.u64.u32 %rd23, %r15; shl.b64 %rd23, %rd23, 4; add.u64 %rd22, %rd22, %rd23;
    @%p2 st.shared.v4.f32 [%rd22], {%fi0, %fi1, %fi2, %fi3};
    bar.sync 0;

    setp.lt.u32 %p6, %r0, 4;
    @!%p6 bra L_HCF_QUANT;
    mov.u64 %rd22, s_inj; cvt.u64.u32 %rd23, %r0; shl.b64 %rd23, %rd23, 2; add.u64 %rd22, %rd22, %rd23;
    ld.shared.f32 %f0, [%rd22 +   0]; ld.shared.f32 %f1, [%rd22 +  16]; add.f32 %f0, %f0, %f1;
    ld.shared.f32 %f1, [%rd22 +  32]; ld.shared.f32 %f2, [%rd22 +  48]; add.f32 %f1, %f1, %f2; add.f32 %f0, %f0, %f1;
    ld.shared.f32 %f1, [%rd22 +  64]; ld.shared.f32 %f2, [%rd22 +  80]; add.f32 %f1, %f1, %f2; add.f32 %f0, %f0, %f1;
    ld.shared.f32 %f1, [%rd22 +  96]; ld.shared.f32 %f2, [%rd22 + 112]; add.f32 %f1, %f1, %f2; add.f32 %f0, %f0, %f1;
    ld.shared.f32 %f1, [%rd22 + 128]; ld.shared.f32 %f2, [%rd22 + 144]; add.f32 %f1, %f1, %f2; add.f32 %f0, %f0, %f1;
    ld.shared.f32 %f1, [%rd22 + 160]; ld.shared.f32 %f2, [%rd22 + 176]; add.f32 %f1, %f1, %f2; add.f32 %f0, %f0, %f1;
    ld.shared.f32 %f1, [%rd22 + 192]; ld.shared.f32 %f2, [%rd22 + 208]; add.f32 %f1, %f1, %f2; add.f32 %f0, %f0, %f1;
    ld.shared.f32 %f1, [%rd22 + 224]; ld.shared.f32 %f2, [%rd22 + 240]; add.f32 %f1, %f1, %f2; add.f32 %f0, %f0, %f1;
    mul.f32 %f0, %f0, %f10;
    mul.f32 %f1, %f0, 0fBFB8AA3B; ex2.approx.f32 %f1, %f1; add.f32 %f1, %f1, 1.0; rcp.approx.f32 %f1, %f1;
    add.f32 %f1, %f1, %f1;
    shl.b32 %r21, %r5, 2; add.u32 %r21, %r21, %r0;
    cvt.u64.u32 %rd22, %r21; shl.b64 %rd22, %rd22, 2; add.u64 %rd22, %rd21, %rd22;
    st.global.f32 [%rd22], %f1;

L_HCF_QUANT:
    // @PDL_LAUNCH
    setp.eq.u64 %p3, %rd15, 0;
    @%p3 bra L_HCF_EXIT;
    add.u64 %rd18, %rd15, %rd17;
    shl.b32 %r14, %r9, 4; add.u32 %r14, %r14, %r7;
    cvt.u64.u32 %rd19, %r14; shl.b64 %rd19, %rd19, 2; add.u64 %rd19, %rd16, %rd19;
    abs.f32 %f0, %fh0; abs.f32 %f1, %fh1; max.f32 %f0, %f0, %f1;
    abs.f32 %f1, %fh2; abs.f32 %f2, %fh3; max.f32 %f1, %f1, %f2;
    max.f32 %f0, %f0, %f1;
    shfl.sync.bfly.b32 %f1, %f0, 16, 0x1f, 0xffffffff; max.f32 %f0, %f0, %f1;
    shfl.sync.bfly.b32 %f1, %f0,  8, 0x1f, 0xffffffff; max.f32 %f0, %f0, %f1;
    shfl.sync.bfly.b32 %f1, %f0,  4, 0x1f, 0xffffffff; max.f32 %f0, %f0, %f1;
    shfl.sync.bfly.b32 %f1, %f0,  2, 0x1f, 0xffffffff; max.f32 %f0, %f0, %f1;
    shfl.sync.bfly.b32 %f1, %f0,  1, 0x1f, 0xffffffff; max.f32 %f0, %f0, %f1;
    mul.f32 %f1, %f0, 0f3B124925;
    setp.gt.f32 %p4, %f0, 0f00000000;
    div.rn.f32 %f2, 0f43E00000, %f0;
    selp.f32 %f2, %f2, 0.0, %p4;
    mul.f32 %fh0, %fh0, %f2; mul.f32 %fh1, %fh1, %f2;
    mul.f32 %fh2, %fh2, %f2; mul.f32 %fh3, %fh3, %f2;
    cvt.rn.satfinite.e4m3x2.f32 %he0, %fh1, %fh0;
    cvt.rn.satfinite.e4m3x2.f32 %he1, %fh3, %fh2;
    mov.b32 %pk0, {%he0, %he1};
    st.global.b32 [%rd18 +    0], %pk0;
    @%p2 st.global.f32 [%rd19 +  0], %f1;
    abs.f32 %f0, %fh4; abs.f32 %f1, %fh5; max.f32 %f0, %f0, %f1;
    abs.f32 %f1, %fh6; abs.f32 %f2, %fh7; max.f32 %f1, %f1, %f2;
    max.f32 %f0, %f0, %f1;
    shfl.sync.bfly.b32 %f1, %f0, 16, 0x1f, 0xffffffff; max.f32 %f0, %f0, %f1;
    shfl.sync.bfly.b32 %f1, %f0,  8, 0x1f, 0xffffffff; max.f32 %f0, %f0, %f1;
    shfl.sync.bfly.b32 %f1, %f0,  4, 0x1f, 0xffffffff; max.f32 %f0, %f0, %f1;
    shfl.sync.bfly.b32 %f1, %f0,  2, 0x1f, 0xffffffff; max.f32 %f0, %f0, %f1;
    shfl.sync.bfly.b32 %f1, %f0,  1, 0x1f, 0xffffffff; max.f32 %f0, %f0, %f1;
    mul.f32 %f1, %f0, 0f3B124925;
    setp.gt.f32 %p4, %f0, 0f00000000;
    div.rn.f32 %f2, 0f43E00000, %f0;
    selp.f32 %f2, %f2, 0.0, %p4;
    mul.f32 %fh4, %fh4, %f2; mul.f32 %fh5, %fh5, %f2;
    mul.f32 %fh6, %fh6, %f2; mul.f32 %fh7, %fh7, %f2;
    cvt.rn.satfinite.e4m3x2.f32 %he0, %fh5, %fh4;
    cvt.rn.satfinite.e4m3x2.f32 %he1, %fh7, %fh6;
    mov.b32 %pk0, {%he0, %he1};
    st.global.b32 [%rd18 +  512], %pk0;
    @%p2 st.global.f32 [%rd19 + 16], %f1;
    abs.f32 %f0, %fh8; abs.f32 %f1, %fh9; max.f32 %f0, %f0, %f1;
    abs.f32 %f1, %fh10; abs.f32 %f2, %fh11; max.f32 %f1, %f1, %f2;
    max.f32 %f0, %f0, %f1;
    shfl.sync.bfly.b32 %f1, %f0, 16, 0x1f, 0xffffffff; max.f32 %f0, %f0, %f1;
    shfl.sync.bfly.b32 %f1, %f0,  8, 0x1f, 0xffffffff; max.f32 %f0, %f0, %f1;
    shfl.sync.bfly.b32 %f1, %f0,  4, 0x1f, 0xffffffff; max.f32 %f0, %f0, %f1;
    shfl.sync.bfly.b32 %f1, %f0,  2, 0x1f, 0xffffffff; max.f32 %f0, %f0, %f1;
    shfl.sync.bfly.b32 %f1, %f0,  1, 0x1f, 0xffffffff; max.f32 %f0, %f0, %f1;
    mul.f32 %f1, %f0, 0f3B124925;
    setp.gt.f32 %p4, %f0, 0f00000000;
    div.rn.f32 %f2, 0f43E00000, %f0;
    selp.f32 %f2, %f2, 0.0, %p4;
    mul.f32 %fh8, %fh8, %f2; mul.f32 %fh9, %fh9, %f2;
    mul.f32 %fh10, %fh10, %f2; mul.f32 %fh11, %fh11, %f2;
    cvt.rn.satfinite.e4m3x2.f32 %he0, %fh9, %fh8;
    cvt.rn.satfinite.e4m3x2.f32 %he1, %fh11, %fh10;
    mov.b32 %pk0, {%he0, %he1};
    st.global.b32 [%rd18 + 1024], %pk0;
    @%p2 st.global.f32 [%rd19 + 32], %f1;
    abs.f32 %f0, %fh12; abs.f32 %f1, %fh13; max.f32 %f0, %f0, %f1;
    abs.f32 %f1, %fh14; abs.f32 %f2, %fh15; max.f32 %f1, %f1, %f2;
    max.f32 %f0, %f0, %f1;
    shfl.sync.bfly.b32 %f1, %f0, 16, 0x1f, 0xffffffff; max.f32 %f0, %f0, %f1;
    shfl.sync.bfly.b32 %f1, %f0,  8, 0x1f, 0xffffffff; max.f32 %f0, %f0, %f1;
    shfl.sync.bfly.b32 %f1, %f0,  4, 0x1f, 0xffffffff; max.f32 %f0, %f0, %f1;
    shfl.sync.bfly.b32 %f1, %f0,  2, 0x1f, 0xffffffff; max.f32 %f0, %f0, %f1;
    shfl.sync.bfly.b32 %f1, %f0,  1, 0x1f, 0xffffffff; max.f32 %f0, %f0, %f1;
    mul.f32 %f1, %f0, 0f3B124925;
    setp.gt.f32 %p4, %f0, 0f00000000;
    div.rn.f32 %f2, 0f43E00000, %f0;
    selp.f32 %f2, %f2, 0.0, %p4;
    mul.f32 %fh12, %fh12, %f2; mul.f32 %fh13, %fh13, %f2;
    mul.f32 %fh14, %fh14, %f2; mul.f32 %fh15, %fh15, %f2;
    cvt.rn.satfinite.e4m3x2.f32 %he0, %fh13, %fh12;
    cvt.rn.satfinite.e4m3x2.f32 %he1, %fh15, %fh14;
    mov.b32 %pk0, {%he0, %he1};
    st.global.b32 [%rd18 + 1536], %pk0;
    @%p2 st.global.f32 [%rd19 + 48], %f1;

L_HCF_EXIT:
    ret;
}

// ============================================================================
// 7. q4_hc_combine_norm_quant_inj_bf16xn_f32
//    512-thread single-pass HC combine + RMSNorm + fused FP8 quant + fused hc.inject!
//    Grid: (M, 1, 1), Block: (512, 1, 1).
// ============================================================================
.visible .entry q4_hc_combine_norm_quant_inj_bf16xn_f32(
    .param .u64 p_h,
    .param .u64 p_blk,
    .param .u64 p_inj_in,
    .param .u64 p_w_norm,
    .param .u64 p_xn,
    .param .u64 p_xq,
    .param .u64 p_xs,
    .param .u64 p_w_inj,
    .param .u64 p_out_inj,
    .param .f32 p_eps,
    .param .f32 p_inv_hc,
    .param .u32 p_do_combine,
    .param .u32 p_has_inj
)
{
    .shared .align 16 .f32 s_warp[16];
    .shared .align 16 .f32 s_inj[64];
    .reg .pred %p<8>;
    .reg .b16  %he<2>;
    .reg .b32  %pk<2>;
    .reg .u32  %r<24>;
    .reg .u64  %rd<24>, %rd_wi<4>;
    .reg .f32  %fh<16>, %fb<4>, %fi<4>, %f<14>;

    ld.param.u64 %rd0,  [p_h];
    ld.param.u64 %rd1,  [p_blk];
    ld.param.u64 %rd2,  [p_inj_in];
    ld.param.u64 %rd3,  [p_w_norm];
    ld.param.u64 %rd4,  [p_xn];
    ld.param.u64 %rd15, [p_xq];
    ld.param.u64 %rd16, [p_xs];
    ld.param.u64 %rd20, [p_w_inj];
    ld.param.u64 %rd21, [p_out_inj];
    ld.param.f32 %f9,   [p_eps];
    ld.param.f32 %f10,  [p_inv_hc];
    ld.param.u32 %r2,   [p_do_combine];
    ld.param.u32 %r3,   [p_has_inj];

    mov.u32 %r5,  %ctaid.x;
    mov.u32 %r0,  %tid.x;
    shr.u32 %r4,  %r0, 7;
    and.b32 %r6,  %r0, 127;
    shr.u32 %r7,  %r6, 5;
    and.b32 %r8,  %r0, 31;
    shr.u32 %r15, %r0, 5;

    shl.b32 %r9, %r5, 2; add.u32 %r9, %r9, %r4;
    shl.b32 %r10, %r6, 2;
    cvt.u64.u32 %rd5, %r9; shl.b64 %rd5, %rd5, 11;
    cvt.u64.u32 %rd6, %r10; add.u64 %rd17, %rd5, %rd6;
    shl.b64 %rd7, %rd17, 2;
    add.u64 %rd8,  %rd0, %rd7;
    shl.b64 %rd14, %rd17, 1; add.u64 %rd9, %rd4, %rd14;

    cvt.u64.u32 %rd10, %r5; shl.b64 %rd10, %rd10, 11; add.u64 %rd10, %rd10, %rd6;
    shl.b64 %rd10, %rd10, 2; add.u64 %rd10, %rd1, %rd10;

    cvt.u64.u32 %rd11, %r4; shl.b64 %rd11, %rd11, 11; add.u64 %rd11, %rd11, %rd6;
    shl.b64 %rd11, %rd11, 1; add.u64 %rd11, %rd3, %rd11;

    mov.f32 %f8, 1.0;
    setp.ne.u32 %p0, %r2, 0;
    setp.ne.u32 %p1, %r3, 0;
    // @PDL_WAIT
    @!%p0 bra L_HCFB_NOINJ;
    @!%p1 bra L_HCFB_NOINJ;
    cvt.u64.u32 %rd12, %r9; shl.b64 %rd12, %rd12, 2; add.u64 %rd12, %rd2, %rd12;
    ld.global.f32 %f8, [%rd12];
L_HCFB_NOINJ:

    ld.global.v4.f32 {%fh0,  %fh1,  %fh2,  %fh3},  [%rd8 +    0];
    ld.global.v4.f32 {%fh4,  %fh5,  %fh6,  %fh7},  [%rd8 + 2048];
    ld.global.v4.f32 {%fh8,  %fh9,  %fh10, %fh11}, [%rd8 + 4096];
    ld.global.v4.f32 {%fh12, %fh13, %fh14, %fh15}, [%rd8 + 6144];

    @!%p0 bra L_HCFB_SQ;
    ld.global.v4.f32 {%fb0, %fb1, %fb2, %fb3}, [%rd10 +    0];
    fma.rn.f32 %fh0,  %f8, %fb0, %fh0;  fma.rn.f32 %fh1,  %f8, %fb1, %fh1;
    fma.rn.f32 %fh2,  %f8, %fb2, %fh2;  fma.rn.f32 %fh3,  %f8, %fb3, %fh3;
    st.global.v4.f32 [%rd8 +    0], {%fh0,  %fh1,  %fh2,  %fh3};

    ld.global.v4.f32 {%fb0, %fb1, %fb2, %fb3}, [%rd10 + 2048];
    fma.rn.f32 %fh4,  %f8, %fb0, %fh4;  fma.rn.f32 %fh5,  %f8, %fb1, %fh5;
    fma.rn.f32 %fh6,  %f8, %fb2, %fh6;  fma.rn.f32 %fh7,  %f8, %fb3, %fh7;
    st.global.v4.f32 [%rd8 + 2048], {%fh4,  %fh5,  %fh6,  %fh7};

    ld.global.v4.f32 {%fb0, %fb1, %fb2, %fb3}, [%rd10 + 4096];
    fma.rn.f32 %fh8,  %f8, %fb0, %fh8;  fma.rn.f32 %fh9,  %f8, %fb1, %fh9;
    fma.rn.f32 %fh10, %f8, %fb2, %fh10; fma.rn.f32 %fh11, %f8, %fb3, %fh11;
    st.global.v4.f32 [%rd8 + 4096], {%fh8,  %fh9,  %fh10, %fh11};

    ld.global.v4.f32 {%fb0, %fb1, %fb2, %fb3}, [%rd10 + 6144];
    fma.rn.f32 %fh12, %f8, %fb0, %fh12; fma.rn.f32 %fh13, %f8, %fb1, %fh13;
    fma.rn.f32 %fh14, %f8, %fb2, %fh14; fma.rn.f32 %fh15, %f8, %fb3, %fh15;
    st.global.v4.f32 [%rd8 + 6144], {%fh12, %fh13, %fh14, %fh15};

L_HCFB_SQ:
    mul.f32 %f0, %fh0, %fh0;
    fma.rn.f32 %f0, %fh1,  %fh1,  %f0; fma.rn.f32 %f0, %fh2,  %fh2,  %f0; fma.rn.f32 %f0, %fh3,  %fh3,  %f0;
    fma.rn.f32 %f0, %fh4,  %fh4,  %f0; fma.rn.f32 %f0, %fh5,  %fh5,  %f0; fma.rn.f32 %f0, %fh6,  %fh6,  %f0; fma.rn.f32 %f0, %fh7,  %fh7,  %f0;
    fma.rn.f32 %f0, %fh8,  %fh8,  %f0; fma.rn.f32 %f0, %fh9,  %fh9,  %f0; fma.rn.f32 %f0, %fh10, %fh10, %f0; fma.rn.f32 %f0, %fh11, %fh11, %f0;
    fma.rn.f32 %f0, %fh12, %fh12, %f0; fma.rn.f32 %f0, %fh13, %fh13, %f0; fma.rn.f32 %f0, %fh14, %fh14, %f0; fma.rn.f32 %f0, %fh15, %fh15, %f0;

    shfl.sync.bfly.b32 %f2, %f0, 16, 0x1f, 0xffffffff; add.f32 %f0, %f0, %f2;
    shfl.sync.bfly.b32 %f2, %f0,  8, 0x1f, 0xffffffff; add.f32 %f0, %f0, %f2;
    shfl.sync.bfly.b32 %f2, %f0,  4, 0x1f, 0xffffffff; add.f32 %f0, %f0, %f2;
    shfl.sync.bfly.b32 %f2, %f0,  2, 0x1f, 0xffffffff; add.f32 %f0, %f0, %f2;
    shfl.sync.bfly.b32 %f2, %f0,  1, 0x1f, 0xffffffff; add.f32 %f0, %f0, %f2;
    setp.eq.u32 %p2, %r8, 0;
    mov.u64 %rd13, s_warp; cvt.u64.u32 %rd14, %r15; shl.b64 %rd14, %rd14, 2; add.u64 %rd13, %rd13, %rd14;
    @%p2 st.shared.f32 [%rd13], %f0;
    bar.sync 0;

    shl.b32 %r16, %r4, 4; cvt.u64.u32 %rd14, %r16; mov.u64 %rd13, s_warp; add.u64 %rd13, %rd13, %rd14;
    ld.shared.f32 %f3, [%rd13 +  0]; ld.shared.f32 %f4, [%rd13 +  4];
    ld.shared.f32 %f5, [%rd13 +  8]; ld.shared.f32 %f6, [%rd13 + 12];
    add.f32 %f3, %f3, %f4; add.f32 %f5, %f5, %f6; add.f32 %f3, %f3, %f5;
    mul.f32 %f3, %f3, 0f3A000000;
    add.f32 %f3, %f3, %f9;
    rsqrt.approx.f32 %f7, %f3;

    ld.global.v2.u32 {%r11, %r12}, [%rd11 +    0];
    shl.b32 %r13, %r11, 16; mov.b32 %fb0, %r13; add.f32 %fb0, %fb0, 1.0; mul.f32 %fh0, %fh0, %f7; mul.f32 %fh0, %fh0, %fb0;
    and.b32 %r13, %r11, 0xFFFF0000; mov.b32 %fb1, %r13; add.f32 %fb1, %fb1, 1.0; mul.f32 %fh1, %fh1, %f7; mul.f32 %fh1, %fh1, %fb1;
    shl.b32 %r13, %r12, 16; mov.b32 %fb2, %r13; add.f32 %fb2, %fb2, 1.0; mul.f32 %fh2, %fh2, %f7; mul.f32 %fh2, %fh2, %fb2;
    and.b32 %r13, %r12, 0xFFFF0000; mov.b32 %fb3, %r13; add.f32 %fb3, %fb3, 1.0; mul.f32 %fh3, %fh3, %f7; mul.f32 %fh3, %fh3, %fb3;
    cvt.rn.bf16x2.f32 %pk0, %fh1, %fh0; cvt.rn.bf16x2.f32 %pk1, %fh3, %fh2;
    st.global.v2.b32 [%rd9 +    0], {%pk0, %pk1};

    ld.global.v2.u32 {%r11, %r12}, [%rd11 + 1024];
    shl.b32 %r13, %r11, 16; mov.b32 %fb0, %r13; add.f32 %fb0, %fb0, 1.0; mul.f32 %fh4, %fh4, %f7; mul.f32 %fh4, %fh4, %fb0;
    and.b32 %r13, %r11, 0xFFFF0000; mov.b32 %fb1, %r13; add.f32 %fb1, %fb1, 1.0; mul.f32 %fh5, %fh5, %f7; mul.f32 %fh5, %fh5, %fb1;
    shl.b32 %r13, %r12, 16; mov.b32 %fb2, %r13; add.f32 %fb2, %fb2, 1.0; mul.f32 %fh6, %fh6, %f7; mul.f32 %fh6, %fh6, %fb2;
    and.b32 %r13, %r12, 0xFFFF0000; mov.b32 %fb3, %r13; add.f32 %fb3, %fb3, 1.0; mul.f32 %fh7, %fh7, %f7; mul.f32 %fh7, %fh7, %fb3;
    cvt.rn.bf16x2.f32 %pk0, %fh5, %fh4; cvt.rn.bf16x2.f32 %pk1, %fh7, %fh6;
    st.global.v2.b32 [%rd9 + 1024], {%pk0, %pk1};

    ld.global.v2.u32 {%r11, %r12}, [%rd11 + 2048];
    shl.b32 %r13, %r11, 16; mov.b32 %fb0, %r13; add.f32 %fb0, %fb0, 1.0; mul.f32 %fh8,  %fh8,  %f7; mul.f32 %fh8,  %fh8,  %fb0;
    and.b32 %r13, %r11, 0xFFFF0000; mov.b32 %fb1, %r13; add.f32 %fb1, %fb1, 1.0; mul.f32 %fh9,  %fh9,  %f7; mul.f32 %fh9,  %fh9,  %fb1;
    shl.b32 %r13, %r12, 16; mov.b32 %fb2, %r13; add.f32 %fb2, %fb2, 1.0; mul.f32 %fh10, %fh10, %f7; mul.f32 %fh10, %fh10, %fb2;
    and.b32 %r13, %r12, 0xFFFF0000; mov.b32 %fb3, %r13; add.f32 %fb3, %fb3, 1.0; mul.f32 %fh11, %fh11, %f7; mul.f32 %fh11, %fh11, %fb3;
    cvt.rn.bf16x2.f32 %pk0, %fh9, %fh8; cvt.rn.bf16x2.f32 %pk1, %fh11, %fh10;
    st.global.v2.b32 [%rd9 + 2048], {%pk0, %pk1};

    ld.global.v2.u32 {%r11, %r12}, [%rd11 + 3072];
    shl.b32 %r13, %r11, 16; mov.b32 %fb0, %r13; add.f32 %fb0, %fb0, 1.0; mul.f32 %fh12, %fh12, %f7; mul.f32 %fh12, %fh12, %fb0;
    and.b32 %r13, %r11, 0xFFFF0000; mov.b32 %fb1, %r13; add.f32 %fb1, %fb1, 1.0; mul.f32 %fh13, %fh13, %f7; mul.f32 %fh13, %fh13, %fb1;
    shl.b32 %r13, %r12, 16; mov.b32 %fb2, %r13; add.f32 %fb2, %fb2, 1.0; mul.f32 %fh14, %fh14, %f7; mul.f32 %fh14, %fh14, %fb2;
    and.b32 %r13, %r12, 0xFFFF0000; mov.b32 %fb3, %r13; add.f32 %fb3, %fb3, 1.0; mul.f32 %fh15, %fh15, %f7; mul.f32 %fh15, %fh15, %fb3;
    cvt.rn.bf16x2.f32 %pk0, %fh13, %fh12; cvt.rn.bf16x2.f32 %pk1, %fh15, %fh14;
    st.global.v2.b32 [%rd9 + 3072], {%pk0, %pk1};

    setp.eq.u64 %p5, %rd20, 0;
    @%p5 bra L_HCFB_QUANT;
    cvt.u64.u32 %rd22, %r4; shl.b64 %rd22, %rd22, 11; add.u64 %rd22, %rd22, %rd6; shl.b64 %rd22, %rd22, 1;
    add.u64 %rd_wi0, %rd20, %rd22;
    add.u64 %rd_wi1, %rd_wi0, 16384;
    add.u64 %rd_wi2, %rd_wi1, 16384;
    add.u64 %rd_wi3, %rd_wi2, 16384;
    mov.f32 %fi0, 0.0; mov.f32 %fi1, 0.0; mov.f32 %fi2, 0.0; mov.f32 %fi3, 0.0;
    ld.global.v2.u32 {%r18, %r19}, [%rd_wi0 +    0];
    shl.b32 %r20, %r18, 16; mov.b32 %fb0, %r20; fma.rn.f32 %fi0, %fb0, %fh0, %fi0;
    and.b32 %r20, %r18, 0xFFFF0000; mov.b32 %fb1, %r20; fma.rn.f32 %fi0, %fb1, %fh1, %fi0;
    shl.b32 %r20, %r19, 16; mov.b32 %fb2, %r20; fma.rn.f32 %fi0, %fb2, %fh2, %fi0;
    and.b32 %r20, %r19, 0xFFFF0000; mov.b32 %fb3, %r20; fma.rn.f32 %fi0, %fb3, %fh3, %fi0;
    ld.global.v2.u32 {%r18, %r19}, [%rd_wi1 +    0];
    shl.b32 %r20, %r18, 16; mov.b32 %fb0, %r20; fma.rn.f32 %fi1, %fb0, %fh0, %fi1;
    and.b32 %r20, %r18, 0xFFFF0000; mov.b32 %fb1, %r20; fma.rn.f32 %fi1, %fb1, %fh1, %fi1;
    shl.b32 %r20, %r19, 16; mov.b32 %fb2, %r20; fma.rn.f32 %fi1, %fb2, %fh2, %fi1;
    and.b32 %r20, %r19, 0xFFFF0000; mov.b32 %fb3, %r20; fma.rn.f32 %fi1, %fb3, %fh3, %fi1;
    ld.global.v2.u32 {%r18, %r19}, [%rd_wi2 +    0];
    shl.b32 %r20, %r18, 16; mov.b32 %fb0, %r20; fma.rn.f32 %fi2, %fb0, %fh0, %fi2;
    and.b32 %r20, %r18, 0xFFFF0000; mov.b32 %fb1, %r20; fma.rn.f32 %fi2, %fb1, %fh1, %fi2;
    shl.b32 %r20, %r19, 16; mov.b32 %fb2, %r20; fma.rn.f32 %fi2, %fb2, %fh2, %fi2;
    and.b32 %r20, %r19, 0xFFFF0000; mov.b32 %fb3, %r20; fma.rn.f32 %fi2, %fb3, %fh3, %fi2;
    ld.global.v2.u32 {%r18, %r19}, [%rd_wi3 +    0];
    shl.b32 %r20, %r18, 16; mov.b32 %fb0, %r20; fma.rn.f32 %fi3, %fb0, %fh0, %fi3;
    and.b32 %r20, %r18, 0xFFFF0000; mov.b32 %fb1, %r20; fma.rn.f32 %fi3, %fb1, %fh1, %fi3;
    shl.b32 %r20, %r19, 16; mov.b32 %fb2, %r20; fma.rn.f32 %fi3, %fb2, %fh2, %fi3;
    and.b32 %r20, %r19, 0xFFFF0000; mov.b32 %fb3, %r20; fma.rn.f32 %fi3, %fb3, %fh3, %fi3;
    ld.global.v2.u32 {%r18, %r19}, [%rd_wi0 + 1024];
    shl.b32 %r20, %r18, 16; mov.b32 %fb0, %r20; fma.rn.f32 %fi0, %fb0, %fh4, %fi0;
    and.b32 %r20, %r18, 0xFFFF0000; mov.b32 %fb1, %r20; fma.rn.f32 %fi0, %fb1, %fh5, %fi0;
    shl.b32 %r20, %r19, 16; mov.b32 %fb2, %r20; fma.rn.f32 %fi0, %fb2, %fh6, %fi0;
    and.b32 %r20, %r19, 0xFFFF0000; mov.b32 %fb3, %r20; fma.rn.f32 %fi0, %fb3, %fh7, %fi0;
    ld.global.v2.u32 {%r18, %r19}, [%rd_wi1 + 1024];
    shl.b32 %r20, %r18, 16; mov.b32 %fb0, %r20; fma.rn.f32 %fi1, %fb0, %fh4, %fi1;
    and.b32 %r20, %r18, 0xFFFF0000; mov.b32 %fb1, %r20; fma.rn.f32 %fi1, %fb1, %fh5, %fi1;
    shl.b32 %r20, %r19, 16; mov.b32 %fb2, %r20; fma.rn.f32 %fi1, %fb2, %fh6, %fi1;
    and.b32 %r20, %r19, 0xFFFF0000; mov.b32 %fb3, %r20; fma.rn.f32 %fi1, %fb3, %fh7, %fi1;
    ld.global.v2.u32 {%r18, %r19}, [%rd_wi2 + 1024];
    shl.b32 %r20, %r18, 16; mov.b32 %fb0, %r20; fma.rn.f32 %fi2, %fb0, %fh4, %fi2;
    and.b32 %r20, %r18, 0xFFFF0000; mov.b32 %fb1, %r20; fma.rn.f32 %fi2, %fb1, %fh5, %fi2;
    shl.b32 %r20, %r19, 16; mov.b32 %fb2, %r20; fma.rn.f32 %fi2, %fb2, %fh6, %fi2;
    and.b32 %r20, %r19, 0xFFFF0000; mov.b32 %fb3, %r20; fma.rn.f32 %fi2, %fb3, %fh7, %fi2;
    ld.global.v2.u32 {%r18, %r19}, [%rd_wi3 + 1024];
    shl.b32 %r20, %r18, 16; mov.b32 %fb0, %r20; fma.rn.f32 %fi3, %fb0, %fh4, %fi3;
    and.b32 %r20, %r18, 0xFFFF0000; mov.b32 %fb1, %r20; fma.rn.f32 %fi3, %fb1, %fh5, %fi3;
    shl.b32 %r20, %r19, 16; mov.b32 %fb2, %r20; fma.rn.f32 %fi3, %fb2, %fh6, %fi3;
    and.b32 %r20, %r19, 0xFFFF0000; mov.b32 %fb3, %r20; fma.rn.f32 %fi3, %fb3, %fh7, %fi3;
    ld.global.v2.u32 {%r18, %r19}, [%rd_wi0 + 2048];
    shl.b32 %r20, %r18, 16; mov.b32 %fb0, %r20; fma.rn.f32 %fi0, %fb0, %fh8, %fi0;
    and.b32 %r20, %r18, 0xFFFF0000; mov.b32 %fb1, %r20; fma.rn.f32 %fi0, %fb1, %fh9, %fi0;
    shl.b32 %r20, %r19, 16; mov.b32 %fb2, %r20; fma.rn.f32 %fi0, %fb2, %fh10, %fi0;
    and.b32 %r20, %r19, 0xFFFF0000; mov.b32 %fb3, %r20; fma.rn.f32 %fi0, %fb3, %fh11, %fi0;
    ld.global.v2.u32 {%r18, %r19}, [%rd_wi1 + 2048];
    shl.b32 %r20, %r18, 16; mov.b32 %fb0, %r20; fma.rn.f32 %fi1, %fb0, %fh8, %fi1;
    and.b32 %r20, %r18, 0xFFFF0000; mov.b32 %fb1, %r20; fma.rn.f32 %fi1, %fb1, %fh9, %fi1;
    shl.b32 %r20, %r19, 16; mov.b32 %fb2, %r20; fma.rn.f32 %fi1, %fb2, %fh10, %fi1;
    and.b32 %r20, %r19, 0xFFFF0000; mov.b32 %fb3, %r20; fma.rn.f32 %fi1, %fb3, %fh11, %fi1;
    ld.global.v2.u32 {%r18, %r19}, [%rd_wi2 + 2048];
    shl.b32 %r20, %r18, 16; mov.b32 %fb0, %r20; fma.rn.f32 %fi2, %fb0, %fh8, %fi2;
    and.b32 %r20, %r18, 0xFFFF0000; mov.b32 %fb1, %r20; fma.rn.f32 %fi2, %fb1, %fh9, %fi2;
    shl.b32 %r20, %r19, 16; mov.b32 %fb2, %r20; fma.rn.f32 %fi2, %fb2, %fh10, %fi2;
    and.b32 %r20, %r19, 0xFFFF0000; mov.b32 %fb3, %r20; fma.rn.f32 %fi2, %fb3, %fh11, %fi2;
    ld.global.v2.u32 {%r18, %r19}, [%rd_wi3 + 2048];
    shl.b32 %r20, %r18, 16; mov.b32 %fb0, %r20; fma.rn.f32 %fi3, %fb0, %fh8, %fi3;
    and.b32 %r20, %r18, 0xFFFF0000; mov.b32 %fb1, %r20; fma.rn.f32 %fi3, %fb1, %fh9, %fi3;
    shl.b32 %r20, %r19, 16; mov.b32 %fb2, %r20; fma.rn.f32 %fi3, %fb2, %fh10, %fi3;
    and.b32 %r20, %r19, 0xFFFF0000; mov.b32 %fb3, %r20; fma.rn.f32 %fi3, %fb3, %fh11, %fi3;
    ld.global.v2.u32 {%r18, %r19}, [%rd_wi0 + 3072];
    shl.b32 %r20, %r18, 16; mov.b32 %fb0, %r20; fma.rn.f32 %fi0, %fb0, %fh12, %fi0;
    and.b32 %r20, %r18, 0xFFFF0000; mov.b32 %fb1, %r20; fma.rn.f32 %fi0, %fb1, %fh13, %fi0;
    shl.b32 %r20, %r19, 16; mov.b32 %fb2, %r20; fma.rn.f32 %fi0, %fb2, %fh14, %fi0;
    and.b32 %r20, %r19, 0xFFFF0000; mov.b32 %fb3, %r20; fma.rn.f32 %fi0, %fb3, %fh15, %fi0;
    ld.global.v2.u32 {%r18, %r19}, [%rd_wi1 + 3072];
    shl.b32 %r20, %r18, 16; mov.b32 %fb0, %r20; fma.rn.f32 %fi1, %fb0, %fh12, %fi1;
    and.b32 %r20, %r18, 0xFFFF0000; mov.b32 %fb1, %r20; fma.rn.f32 %fi1, %fb1, %fh13, %fi1;
    shl.b32 %r20, %r19, 16; mov.b32 %fb2, %r20; fma.rn.f32 %fi1, %fb2, %fh14, %fi1;
    and.b32 %r20, %r19, 0xFFFF0000; mov.b32 %fb3, %r20; fma.rn.f32 %fi1, %fb3, %fh15, %fi1;
    ld.global.v2.u32 {%r18, %r19}, [%rd_wi2 + 3072];
    shl.b32 %r20, %r18, 16; mov.b32 %fb0, %r20; fma.rn.f32 %fi2, %fb0, %fh12, %fi2;
    and.b32 %r20, %r18, 0xFFFF0000; mov.b32 %fb1, %r20; fma.rn.f32 %fi2, %fb1, %fh13, %fi2;
    shl.b32 %r20, %r19, 16; mov.b32 %fb2, %r20; fma.rn.f32 %fi2, %fb2, %fh14, %fi2;
    and.b32 %r20, %r19, 0xFFFF0000; mov.b32 %fb3, %r20; fma.rn.f32 %fi2, %fb3, %fh15, %fi2;
    ld.global.v2.u32 {%r18, %r19}, [%rd_wi3 + 3072];
    shl.b32 %r20, %r18, 16; mov.b32 %fb0, %r20; fma.rn.f32 %fi3, %fb0, %fh12, %fi3;
    and.b32 %r20, %r18, 0xFFFF0000; mov.b32 %fb1, %r20; fma.rn.f32 %fi3, %fb1, %fh13, %fi3;
    shl.b32 %r20, %r19, 16; mov.b32 %fb2, %r20; fma.rn.f32 %fi3, %fb2, %fh14, %fi3;
    and.b32 %r20, %r19, 0xFFFF0000; mov.b32 %fb3, %r20; fma.rn.f32 %fi3, %fb3, %fh15, %fi3;

    shfl.sync.bfly.b32 %f0, %fi0, 16, 0x1f, 0xffffffff; add.f32 %fi0, %fi0, %f0;
    shfl.sync.bfly.b32 %f0, %fi0,  8, 0x1f, 0xffffffff; add.f32 %fi0, %fi0, %f0;
    shfl.sync.bfly.b32 %f0, %fi0,  4, 0x1f, 0xffffffff; add.f32 %fi0, %fi0, %f0;
    shfl.sync.bfly.b32 %f0, %fi0,  2, 0x1f, 0xffffffff; add.f32 %fi0, %fi0, %f0;
    shfl.sync.bfly.b32 %f0, %fi0,  1, 0x1f, 0xffffffff; add.f32 %fi0, %fi0, %f0;

    shfl.sync.bfly.b32 %f0, %fi1, 16, 0x1f, 0xffffffff; add.f32 %fi1, %fi1, %f0;
    shfl.sync.bfly.b32 %f0, %fi1,  8, 0x1f, 0xffffffff; add.f32 %fi1, %fi1, %f0;
    shfl.sync.bfly.b32 %f0, %fi1,  4, 0x1f, 0xffffffff; add.f32 %fi1, %fi1, %f0;
    shfl.sync.bfly.b32 %f0, %fi1,  2, 0x1f, 0xffffffff; add.f32 %fi1, %fi1, %f0;
    shfl.sync.bfly.b32 %f0, %fi1,  1, 0x1f, 0xffffffff; add.f32 %fi1, %fi1, %f0;

    shfl.sync.bfly.b32 %f0, %fi2, 16, 0x1f, 0xffffffff; add.f32 %fi2, %fi2, %f0;
    shfl.sync.bfly.b32 %f0, %fi2,  8, 0x1f, 0xffffffff; add.f32 %fi2, %fi2, %f0;
    shfl.sync.bfly.b32 %f0, %fi2,  4, 0x1f, 0xffffffff; add.f32 %fi2, %fi2, %f0;
    shfl.sync.bfly.b32 %f0, %fi2,  2, 0x1f, 0xffffffff; add.f32 %fi2, %fi2, %f0;
    shfl.sync.bfly.b32 %f0, %fi2,  1, 0x1f, 0xffffffff; add.f32 %fi2, %fi2, %f0;

    shfl.sync.bfly.b32 %f0, %fi3, 16, 0x1f, 0xffffffff; add.f32 %fi3, %fi3, %f0;
    shfl.sync.bfly.b32 %f0, %fi3,  8, 0x1f, 0xffffffff; add.f32 %fi3, %fi3, %f0;
    shfl.sync.bfly.b32 %f0, %fi3,  4, 0x1f, 0xffffffff; add.f32 %fi3, %fi3, %f0;
    shfl.sync.bfly.b32 %f0, %fi3,  2, 0x1f, 0xffffffff; add.f32 %fi3, %fi3, %f0;
    shfl.sync.bfly.b32 %f0, %fi3,  1, 0x1f, 0xffffffff; add.f32 %fi3, %fi3, %f0;

    mov.u64 %rd22, s_inj; cvt.u64.u32 %rd23, %r15; shl.b64 %rd23, %rd23, 4; add.u64 %rd22, %rd22, %rd23;
    @%p2 st.shared.v4.f32 [%rd22], {%fi0, %fi1, %fi2, %fi3};
    bar.sync 0;

    setp.lt.u32 %p6, %r0, 4;
    @!%p6 bra L_HCFB_QUANT;
    mov.u64 %rd22, s_inj; cvt.u64.u32 %rd23, %r0; shl.b64 %rd23, %rd23, 2; add.u64 %rd22, %rd22, %rd23;
    ld.shared.f32 %f0, [%rd22 +   0]; ld.shared.f32 %f1, [%rd22 +  16]; add.f32 %f0, %f0, %f1;
    ld.shared.f32 %f1, [%rd22 +  32]; ld.shared.f32 %f2, [%rd22 +  48]; add.f32 %f1, %f1, %f2; add.f32 %f0, %f0, %f1;
    ld.shared.f32 %f1, [%rd22 +  64]; ld.shared.f32 %f2, [%rd22 +  80]; add.f32 %f1, %f1, %f2; add.f32 %f0, %f0, %f1;
    ld.shared.f32 %f1, [%rd22 +  96]; ld.shared.f32 %f2, [%rd22 + 112]; add.f32 %f1, %f1, %f2; add.f32 %f0, %f0, %f1;
    ld.shared.f32 %f1, [%rd22 + 128]; ld.shared.f32 %f2, [%rd22 + 144]; add.f32 %f1, %f1, %f2; add.f32 %f0, %f0, %f1;
    ld.shared.f32 %f1, [%rd22 + 160]; ld.shared.f32 %f2, [%rd22 + 176]; add.f32 %f1, %f1, %f2; add.f32 %f0, %f0, %f1;
    ld.shared.f32 %f1, [%rd22 + 192]; ld.shared.f32 %f2, [%rd22 + 208]; add.f32 %f1, %f1, %f2; add.f32 %f0, %f0, %f1;
    ld.shared.f32 %f1, [%rd22 + 224]; ld.shared.f32 %f2, [%rd22 + 240]; add.f32 %f1, %f1, %f2; add.f32 %f0, %f0, %f1;
    mul.f32 %f0, %f0, %f10;
    mul.f32 %f1, %f0, 0fBFB8AA3B; ex2.approx.f32 %f1, %f1; add.f32 %f1, %f1, 1.0; rcp.approx.f32 %f1, %f1;
    add.f32 %f1, %f1, %f1;
    shl.b32 %r21, %r5, 2; add.u32 %r21, %r21, %r0;
    cvt.u64.u32 %rd22, %r21; shl.b64 %rd22, %rd22, 2; add.u64 %rd22, %rd21, %rd22;
    st.global.f32 [%rd22], %f1;

L_HCFB_QUANT:
    // @PDL_LAUNCH
    setp.eq.u64 %p3, %rd15, 0;
    @%p3 bra L_HCFB_EXIT;
    add.u64 %rd18, %rd15, %rd17;
    shl.b32 %r14, %r9, 4; add.u32 %r14, %r14, %r7;
    cvt.u64.u32 %rd19, %r14; shl.b64 %rd19, %rd19, 2; add.u64 %rd19, %rd16, %rd19;
    abs.f32 %f0, %fh0; abs.f32 %f1, %fh1; max.f32 %f0, %f0, %f1;
    abs.f32 %f1, %fh2; abs.f32 %f2, %fh3; max.f32 %f1, %f1, %f2;
    max.f32 %f0, %f0, %f1;
    shfl.sync.bfly.b32 %f1, %f0, 16, 0x1f, 0xffffffff; max.f32 %f0, %f0, %f1;
    shfl.sync.bfly.b32 %f1, %f0,  8, 0x1f, 0xffffffff; max.f32 %f0, %f0, %f1;
    shfl.sync.bfly.b32 %f1, %f0,  4, 0x1f, 0xffffffff; max.f32 %f0, %f0, %f1;
    shfl.sync.bfly.b32 %f1, %f0,  2, 0x1f, 0xffffffff; max.f32 %f0, %f0, %f1;
    shfl.sync.bfly.b32 %f1, %f0,  1, 0x1f, 0xffffffff; max.f32 %f0, %f0, %f1;
    mul.f32 %f1, %f0, 0f3B124925;
    setp.gt.f32 %p4, %f0, 0f00000000;
    div.rn.f32 %f2, 0f43E00000, %f0;
    selp.f32 %f2, %f2, 0.0, %p4;
    mul.f32 %fh0, %fh0, %f2; mul.f32 %fh1, %fh1, %f2;
    mul.f32 %fh2, %fh2, %f2; mul.f32 %fh3, %fh3, %f2;
    cvt.rn.satfinite.e4m3x2.f32 %he0, %fh1, %fh0;
    cvt.rn.satfinite.e4m3x2.f32 %he1, %fh3, %fh2;
    mov.b32 %pk0, {%he0, %he1};
    st.global.b32 [%rd18 +    0], %pk0;
    @%p2 st.global.f32 [%rd19 +  0], %f1;
    abs.f32 %f0, %fh4; abs.f32 %f1, %fh5; max.f32 %f0, %f0, %f1;
    abs.f32 %f1, %fh6; abs.f32 %f2, %fh7; max.f32 %f1, %f1, %f2;
    max.f32 %f0, %f0, %f1;
    shfl.sync.bfly.b32 %f1, %f0, 16, 0x1f, 0xffffffff; max.f32 %f0, %f0, %f1;
    shfl.sync.bfly.b32 %f1, %f0,  8, 0x1f, 0xffffffff; max.f32 %f0, %f0, %f1;
    shfl.sync.bfly.b32 %f1, %f0,  4, 0x1f, 0xffffffff; max.f32 %f0, %f0, %f1;
    shfl.sync.bfly.b32 %f1, %f0,  2, 0x1f, 0xffffffff; max.f32 %f0, %f0, %f1;
    shfl.sync.bfly.b32 %f1, %f0,  1, 0x1f, 0xffffffff; max.f32 %f0, %f0, %f1;
    mul.f32 %f1, %f0, 0f3B124925;
    setp.gt.f32 %p4, %f0, 0f00000000;
    div.rn.f32 %f2, 0f43E00000, %f0;
    selp.f32 %f2, %f2, 0.0, %p4;
    mul.f32 %fh4, %fh4, %f2; mul.f32 %fh5, %fh5, %f2;
    mul.f32 %fh6, %fh6, %f2; mul.f32 %fh7, %fh7, %f2;
    cvt.rn.satfinite.e4m3x2.f32 %he0, %fh5, %fh4;
    cvt.rn.satfinite.e4m3x2.f32 %he1, %fh7, %fh6;
    mov.b32 %pk0, {%he0, %he1};
    st.global.b32 [%rd18 +  512], %pk0;
    @%p2 st.global.f32 [%rd19 + 16], %f1;
    abs.f32 %f0, %fh8; abs.f32 %f1, %fh9; max.f32 %f0, %f0, %f1;
    abs.f32 %f1, %fh10; abs.f32 %f2, %fh11; max.f32 %f1, %f1, %f2;
    max.f32 %f0, %f0, %f1;
    shfl.sync.bfly.b32 %f1, %f0, 16, 0x1f, 0xffffffff; max.f32 %f0, %f0, %f1;
    shfl.sync.bfly.b32 %f1, %f0,  8, 0x1f, 0xffffffff; max.f32 %f0, %f0, %f1;
    shfl.sync.bfly.b32 %f1, %f0,  4, 0x1f, 0xffffffff; max.f32 %f0, %f0, %f1;
    shfl.sync.bfly.b32 %f1, %f0,  2, 0x1f, 0xffffffff; max.f32 %f0, %f0, %f1;
    shfl.sync.bfly.b32 %f1, %f0,  1, 0x1f, 0xffffffff; max.f32 %f0, %f0, %f1;
    mul.f32 %f1, %f0, 0f3B124925;
    setp.gt.f32 %p4, %f0, 0f00000000;
    div.rn.f32 %f2, 0f43E00000, %f0;
    selp.f32 %f2, %f2, 0.0, %p4;
    mul.f32 %fh8, %fh8, %f2; mul.f32 %fh9, %fh9, %f2;
    mul.f32 %fh10, %fh10, %f2; mul.f32 %fh11, %fh11, %f2;
    cvt.rn.satfinite.e4m3x2.f32 %he0, %fh9, %fh8;
    cvt.rn.satfinite.e4m3x2.f32 %he1, %fh11, %fh10;
    mov.b32 %pk0, {%he0, %he1};
    st.global.b32 [%rd18 + 1024], %pk0;
    @%p2 st.global.f32 [%rd19 + 32], %f1;
    abs.f32 %f0, %fh12; abs.f32 %f1, %fh13; max.f32 %f0, %f0, %f1;
    abs.f32 %f1, %fh14; abs.f32 %f2, %fh15; max.f32 %f1, %f1, %f2;
    max.f32 %f0, %f0, %f1;
    shfl.sync.bfly.b32 %f1, %f0, 16, 0x1f, 0xffffffff; max.f32 %f0, %f0, %f1;
    shfl.sync.bfly.b32 %f1, %f0,  8, 0x1f, 0xffffffff; max.f32 %f0, %f0, %f1;
    shfl.sync.bfly.b32 %f1, %f0,  4, 0x1f, 0xffffffff; max.f32 %f0, %f0, %f1;
    shfl.sync.bfly.b32 %f1, %f0,  2, 0x1f, 0xffffffff; max.f32 %f0, %f0, %f1;
    shfl.sync.bfly.b32 %f1, %f0,  1, 0x1f, 0xffffffff; max.f32 %f0, %f0, %f1;
    mul.f32 %f1, %f0, 0f3B124925;
    setp.gt.f32 %p4, %f0, 0f00000000;
    div.rn.f32 %f2, 0f43E00000, %f0;
    selp.f32 %f2, %f2, 0.0, %p4;
    mul.f32 %fh12, %fh12, %f2; mul.f32 %fh13, %fh13, %f2;
    mul.f32 %fh14, %fh14, %f2; mul.f32 %fh15, %fh15, %f2;
    cvt.rn.satfinite.e4m3x2.f32 %he0, %fh13, %fh12;
    cvt.rn.satfinite.e4m3x2.f32 %he1, %fh15, %fh14;
    mov.b32 %pk0, {%he0, %he1};
    st.global.b32 [%rd18 + 1536], %pk0;
    @%p2 st.global.f32 [%rd19 + 48], %f1;

L_HCFB_EXIT:
    ret;
}

// ============================================================================
// 8. q4_hc_sk_reduce_post_quant_f32
//    Zero-SMEM warp-v4 SK-reduce + (x*inv_hc -> SiLU) + per-128 FP8 quant for N=256!
//    Works for BOTH sk > 1 (decode_sk partials) AND sk == 1 (prefill d_hc_down)!
//    Replaces sk_reduce + q4_hc_post_down + q4_quant(256) in ONE launch! 0-ULP!
//    Grid: (M, 1, 1), Block: (64, 1, 1) -> Warp 0 = cols 0..127, Warp 1 = cols 128..255!
// ============================================================================
.visible .entry q4_hc_sk_reduce_post_quant_f32(
    .param .u64 p_part,
    .param .u64 p_xq,
    .param .u64 p_xs,
    .param .u32 p_M,
    .param .u32 p_sk,
    .param .f32 p_inv_hc
)
{
    .reg .pred %p<4>;
    .reg .b16  %he<2>;
    .reg .b32  %pk<2>;
    .reg .u32  %r<12>;
    .reg .u64  %rd<10>;
    .reg .f32  %fa<4>, %fb<4>, %f<8>;

    ld.param.u64 %rd0, [p_part];
    ld.param.u64 %rd1, [p_xq];
    ld.param.u64 %rd2, [p_xs];
    ld.param.u32 %r0,  [p_M];
    ld.param.u32 %r1,  [p_sk];
    ld.param.f32 %f7,  [p_inv_hc];

    mov.u32 %r2, %ctaid.x;                             // tok
    mov.u32 %r3, %tid.x;                               // 0..63
    shr.u32 %r4, %r3, 5;                               // kb in 0..1
    and.b32 %r5, %r3, 31;                              // lane in 0..31

    // Base offset in split 0: (tok * 256 + tid * 4) * 4 bytes
    shl.b32 %r6, %r2, 8; shl.b32 %r7, %r3, 2; add.u32 %r6, %r6, %r7;
    cvt.u64.u32 %rd3, %r6;
    shl.b64 %rd4, %rd3, 2; add.u64 %rd4, %rd0, %rd4;
    // Stride between splits: M * 256 * 4 bytes
    cvt.u64.u32 %rd5, %r0; shl.b64 %rd5, %rd5, 10;

    // @PDL_WAIT
    ld.global.v4.f32 {%fa0, %fa1, %fa2, %fa3}, [%rd4];
    mov.u32 %r8, 1;
L_HCSQ_SK:
    setp.ge.u32 %p0, %r8, %r1;
    @%p0 bra L_HCSQ_ACT;
    add.u64 %rd4, %rd4, %rd5;
    ld.global.v4.f32 {%fb0, %fb1, %fb2, %fb3}, [%rd4];
    add.f32 %fa0, %fa0, %fb0; add.f32 %fa1, %fa1, %fb1;
    add.f32 %fa2, %fa2, %fb2; add.f32 %fa3, %fa3, %fb3;
    add.u32 %r8, %r8, 1;
    bra L_HCSQ_SK;

L_HCSQ_ACT:
    // Exact q4_hc_post_down: v = x * inv_hc; v = v / (1 + ex2(-v * log2e))
    mul.f32 %fa0, %fa0, %f7; mul.f32 %f3, %fa0, 0fBFB8AA3B; ex2.approx.f32 %f3, %f3; add.f32 %f3, %f3, 1.0; rcp.approx.f32 %f3, %f3; mul.f32 %fa0, %fa0, %f3;
    mul.f32 %fa1, %fa1, %f7; mul.f32 %f3, %fa1, 0fBFB8AA3B; ex2.approx.f32 %f3, %f3; add.f32 %f3, %f3, 1.0; rcp.approx.f32 %f3, %f3; mul.f32 %fa1, %fa1, %f3;
    mul.f32 %fa2, %fa2, %f7; mul.f32 %f3, %fa2, 0fBFB8AA3B; ex2.approx.f32 %f3, %f3; add.f32 %f3, %f3, 1.0; rcp.approx.f32 %f3, %f3; mul.f32 %fa2, %fa2, %f3;
    mul.f32 %fa3, %fa3, %f7; mul.f32 %f3, %fa3, 0fBFB8AA3B; ex2.approx.f32 %f3, %f3; add.f32 %f3, %f3, 1.0; rcp.approx.f32 %f3, %f3; mul.f32 %fa3, %fa3, %f3;

    add.u64 %rd6, %rd1, %rd3;                          // &xq[tok*256 + tid*4]
    shl.b32 %r9, %r2, 1; add.u32 %r9, %r9, %r4;        // tok*2 + kb
    cvt.u64.u32 %rd7, %r9; shl.b64 %rd7, %rd7, 2; add.u64 %rd7, %rd2, %rd7;
    setp.eq.u32 %p1, %r5, 0;
    // @PDL_LAUNCH
    abs.f32 %f0, %fa0; abs.f32 %f1, %fa1; max.f32 %f0, %f0, %f1;
    abs.f32 %f1, %fa2; abs.f32 %f2, %fa3; max.f32 %f1, %f1, %f2;
    max.f32 %f0, %f0, %f1;
    shfl.sync.bfly.b32 %f1, %f0, 16, 0x1f, 0xffffffff; max.f32 %f0, %f0, %f1;
    shfl.sync.bfly.b32 %f1, %f0,  8, 0x1f, 0xffffffff; max.f32 %f0, %f0, %f1;
    shfl.sync.bfly.b32 %f1, %f0,  4, 0x1f, 0xffffffff; max.f32 %f0, %f0, %f1;
    shfl.sync.bfly.b32 %f1, %f0,  2, 0x1f, 0xffffffff; max.f32 %f0, %f0, %f1;
    shfl.sync.bfly.b32 %f1, %f0,  1, 0x1f, 0xffffffff; max.f32 %f0, %f0, %f1;
    mul.f32 %f1, %f0, 0f3B124925;
    setp.gt.f32 %p2, %f0, 0f00000000;
    div.rn.f32 %f2, 0f43E00000, %f0;
    selp.f32 %f2, %f2, 0.0, %p2;
    mul.f32 %fa0, %fa0, %f2; mul.f32 %fa1, %fa1, %f2;
    mul.f32 %fa2, %fa2, %f2; mul.f32 %fa3, %fa3, %f2;
    cvt.rn.satfinite.e4m3x2.f32 %he0, %fa1, %fa0;
    cvt.rn.satfinite.e4m3x2.f32 %he1, %fa3, %fa2;
    mov.b32 %pk0, {%he0, %he1};
    st.global.b32 [%rd6 +    0], %pk0;
    @%p1 st.global.f32 [%rd7 +  0], %f1;
    ret;
}

// ============================================================================
// 9. q4_shared_sk_reduce_swiglu_quant_f32
//    Zero-SMEM warp-v4 SK-reduce(gate + up) + SwiGLU + per-128 FP8 quant!
//    Works for BOTH sk > 1 (decode_sk) AND sk == 1 (prefill)!
//    Grid: (N/128, M, 1), Block: (32, 1, 1) -> 1 warp = 128 elems! 0-ULP!
// ============================================================================
.visible .entry q4_shared_sk_reduce_swiglu_quant_f32(
    .param .u64 p_part_g,
    .param .u64 p_part_u,
    .param .u64 p_xq,
    .param .u64 p_xs,
    .param .u32 p_M,
    .param .u32 p_N,
    .param .u32 p_sk
)
{
    .reg .pred %p<4>;
    .reg .b16  %he<2>;
    .reg .b32  %pk<2>;
    .reg .u32  %r<12>;
    .reg .u64  %rd<12>;
    .reg .f32  %fg<4>, %fu<4>, %ft<4>, %f<6>;

    ld.param.u64 %rd0, [p_part_g];
    ld.param.u64 %rd1, [p_part_u];
    ld.param.u64 %rd2, [p_xq];
    ld.param.u64 %rd3, [p_xs];
    ld.param.u32 %r0,  [p_M];
    ld.param.u32 %r1,  [p_N];
    ld.param.u32 %r2,  [p_sk];

    mov.u32 %r3, %ctaid.x;                             // kb in 0..(N/128 - 1)
    mov.u32 %r4, %ctaid.y;                             // tok in 0..(M - 1)
    mov.u32 %r5, %tid.x;                               // lane in 0..31

    shl.b32 %r6, %r3, 7; shl.b32 %r7, %r5, 2; add.u32 %r6, %r6, %r7; // col = kb*128 + lane*4
    mul.wide.u32 %rd4, %r4, %r1; cvt.u64.u32 %rd5, %r6; add.u64 %rd4, %rd4, %rd5; // elem idx
    shl.b64 %rd6, %rd4, 2;
    add.u64 %rd7, %rd0, %rd6;                          // &part_g[0, tok, col]
    add.u64 %rd8, %rd1, %rd6;                          // &part_u[0, tok, col]
    mul.wide.u32 %rd9, %r0, %r1; shl.b64 %rd9, %rd9, 2; // M * N * 4

    // @PDL_WAIT
    ld.global.v4.f32 {%fg0, %fg1, %fg2, %fg3}, [%rd7];
    ld.global.v4.f32 {%fu0, %fu1, %fu2, %fu3}, [%rd8];
    mov.u32 %r8, 1;
L_SSQ_SK:
    setp.ge.u32 %p0, %r8, %r2;
    @%p0 bra L_SSQ_ACT;
    add.u64 %rd7, %rd7, %rd9;
    add.u64 %rd8, %rd8, %rd9;
    ld.global.v4.f32 {%ft0, %ft1, %ft2, %ft3}, [%rd7];
    add.f32 %fg0, %fg0, %ft0; add.f32 %fg1, %fg1, %ft1;
    add.f32 %fg2, %fg2, %ft2; add.f32 %fg3, %fg3, %ft3;
    ld.global.v4.f32 {%ft0, %ft1, %ft2, %ft3}, [%rd8];
    add.f32 %fu0, %fu0, %ft0; add.f32 %fu1, %fu1, %ft1;
    add.f32 %fu2, %fu2, %ft2; add.f32 %fu3, %fu3, %ft3;
    add.u32 %r8, %r8, 1;
    bra L_SSQ_SK;

L_SSQ_ACT:
    // Exact SwiGLU: silu(g) * u
    mul.f32 %f3, %fg0, 0fBFB8AA3B; ex2.approx.f32 %f3, %f3; add.f32 %f3, %f3, 1.0; rcp.approx.f32 %f3, %f3; mul.f32 %fg0, %fg0, %f3; mul.f32 %fg0, %fg0, %fu0;
    mul.f32 %f3, %fg1, 0fBFB8AA3B; ex2.approx.f32 %f3, %f3; add.f32 %f3, %f3, 1.0; rcp.approx.f32 %f3, %f3; mul.f32 %fg1, %fg1, %f3; mul.f32 %fg1, %fg1, %fu1;
    mul.f32 %f3, %fg2, 0fBFB8AA3B; ex2.approx.f32 %f3, %f3; add.f32 %f3, %f3, 1.0; rcp.approx.f32 %f3, %f3; mul.f32 %fg2, %fg2, %f3; mul.f32 %fg2, %fg2, %fu2;
    mul.f32 %f3, %fg3, 0fBFB8AA3B; ex2.approx.f32 %f3, %f3; add.f32 %f3, %f3, 1.0; rcp.approx.f32 %f3, %f3; mul.f32 %fg3, %fg3, %f3; mul.f32 %fg3, %fg3, %fu3;

    add.u64 %rd10, %rd2, %rd4;
    shr.u32 %r9, %r1, 7;                               // N / 128
    mad.lo.u32 %r10, %r4, %r9, %r3;
    cvt.u64.u32 %rd11, %r10; shl.b64 %rd11, %rd11, 2; add.u64 %rd11, %rd3, %rd11;
    setp.eq.u32 %p1, %r5, 0;
    // @PDL_LAUNCH
    abs.f32 %f0, %fg0; abs.f32 %f1, %fg1; max.f32 %f0, %f0, %f1;
    abs.f32 %f1, %fg2; abs.f32 %f2, %fg3; max.f32 %f1, %f1, %f2;
    max.f32 %f0, %f0, %f1;
    shfl.sync.bfly.b32 %f1, %f0, 16, 0x1f, 0xffffffff; max.f32 %f0, %f0, %f1;
    shfl.sync.bfly.b32 %f1, %f0,  8, 0x1f, 0xffffffff; max.f32 %f0, %f0, %f1;
    shfl.sync.bfly.b32 %f1, %f0,  4, 0x1f, 0xffffffff; max.f32 %f0, %f0, %f1;
    shfl.sync.bfly.b32 %f1, %f0,  2, 0x1f, 0xffffffff; max.f32 %f0, %f0, %f1;
    shfl.sync.bfly.b32 %f1, %f0,  1, 0x1f, 0xffffffff; max.f32 %f0, %f0, %f1;
    mul.f32 %f1, %f0, 0f3B124925;
    setp.gt.f32 %p2, %f0, 0f00000000;
    div.rn.f32 %f2, 0f43E00000, %f0;
    selp.f32 %f2, %f2, 0.0, %p2;
    mul.f32 %fg0, %fg0, %f2; mul.f32 %fg1, %fg1, %f2;
    mul.f32 %fg2, %fg2, %f2; mul.f32 %fg3, %fg3, %f2;
    cvt.rn.satfinite.e4m3x2.f32 %he0, %fg1, %fg0;
    cvt.rn.satfinite.e4m3x2.f32 %he1, %fg3, %fg2;
    mov.b32 %pk0, {%he0, %he1};
    st.global.b32 [%rd10 +    0], %pk0;
    @%p1 st.global.f32 [%rd11 +  0], %f1;
    ret;
}

// ============================================================================
// 10. q4_wgmma_sk_reduce_sigmoid_accum_f32
//     Reduces sk splits of shared_down + accumulates sigmoid(gate_scalar[tok]) * sum into d_out!
//     Grid: (ceil(N/256), M, 1), Block: (256, 1, 1). 0-ULP!
// ============================================================================
.visible .entry q4_wgmma_sk_reduce_sigmoid_accum_f32(
    .param .u64 p_part,
    .param .u64 p_out,
    .param .u64 p_gate_scalar,
    .param .u32 p_M,
    .param .u32 p_N,
    .param .u32 p_sk
)
{
    .reg .pred %p<3>;
    .reg .u32  %r<8>;
    .reg .u64  %rd<10>;
    .reg .f32  %f<6>;

    ld.param.u64 %rd0, [p_part];
    ld.param.u64 %rd1, [p_out];
    ld.param.u64 %rd2, [p_gate_scalar];
    ld.param.u32 %r0,  [p_M];
    ld.param.u32 %r1,  [p_N];
    ld.param.u32 %r2,  [p_sk];

    mov.u32 %r3, %ctaid.x; shl.b32 %r3, %r3, 8; mov.u32 %r4, %tid.x; add.u32 %r3, %r3, %r4;
    setp.ge.u32 %p0, %r3, %r1;
    @%p0 bra L_SRSA_EXIT;
    mov.u32 %r5, %ctaid.y;                             // tok

    mul.wide.u32 %rd3, %r5, %r1; cvt.u64.u32 %rd4, %r3; add.u64 %rd3, %rd3, %rd4;
    shl.b64 %rd3, %rd3, 2;
    add.u64 %rd5, %rd0, %rd3;
    mul.wide.u32 %rd6, %r0, %r1; shl.b64 %rd6, %rd6, 2;

    // @PDL_WAIT
    ld.global.f32 %f0, [%rd5];
    mov.u32 %r6, 1;
L_SRSA_LOOP:
    setp.ge.u32 %p1, %r6, %r2;
    @%p1 bra L_SRSA_ST;
    add.u64 %rd5, %rd5, %rd6;
    ld.global.f32 %f1, [%rd5];
    add.f32 %f0, %f0, %f1;
    add.u32 %r6, %r6, 1;
    bra L_SRSA_LOOP;

L_SRSA_ST:
    cvt.u64.u32 %rd7, %r5; shl.b64 %rd7, %rd7, 2; add.u64 %rd7, %rd2, %rd7;
    ld.global.f32 %f2, [%rd7];
    mul.f32 %f3, %f2, 0fBFB8AA3B; ex2.approx.f32 %f3, %f3; add.f32 %f3, %f3, 1.0; rcp.approx.f32 %f3, %f3;
    add.u64 %rd8, %rd1, %rd3;
    ld.global.f32 %f4, [%rd8];
    fma.rn.f32 %f4, %f3, %f0, %f4;
    // @PDL_LAUNCH
    st.global.f32 [%rd8], %f4;

L_SRSA_EXIT:
    ret;
}

// ============================================================================
// 11. q4_swiglu_quant_f32_to_fp8_b128
//     Zero-SMEM fused SwiGLU(gate, up) + per-128 FP8 E4M3 quant!
//     Grid: (K/128, ceil(M/4), 1), Block: (128, 1, 1) -> 4 warps = 4 rows! 0-ULP!
// ============================================================================
.visible .entry q4_swiglu_quant_f32_to_fp8_b128(
    .param .u64 p_gate,
    .param .u64 p_up,
    .param .u64 p_xq,
    .param .u64 p_xs,
    .param .u32 p_M,
    .param .u32 p_K
)
{
    .reg .pred %p<4>;
    .reg .b16  %he<2>;
    .reg .b32  %pk<2>;
    .reg .u32  %r<12>;
    .reg .u64  %rd<10>;
    .reg .f32  %fg<4>, %fu<4>, %f<6>;

    ld.param.u64 %rd0, [p_gate];
    ld.param.u64 %rd1, [p_up];
    ld.param.u64 %rd2, [p_xq];
    ld.param.u64 %rd3, [p_xs];
    ld.param.u32 %r0,  [p_M];
    ld.param.u32 %r1,  [p_K];

    mov.u32 %r2, %tid.x;
    shr.u32 %r3, %r2, 5;                               // warp 0..3
    and.b32 %r4, %r2, 31;                              // lane 0..31
    mov.u32 %r5, %ctaid.y; shl.b32 %r5, %r5, 2; add.u32 %r5, %r5, %r3; // row m
    setp.ge.u32 %p0, %r5, %r0;
    @%p0 bra L_SWQ_EXIT;

    mov.u32 %r6, %ctaid.x;                             // kb
    shl.b32 %r7, %r6, 7; shl.b32 %r8, %r4, 2; add.u32 %r7, %r7, %r8;
    mul.wide.u32 %rd4, %r5, %r1; cvt.u64.u32 %rd5, %r7; add.u64 %rd4, %rd4, %rd5;
    shl.b64 %rd6, %rd4, 2;
    add.u64 %rd7, %rd0, %rd6;
    add.u64 %rd8, %rd1, %rd6;
    // @PDL_WAIT
    ld.global.v4.f32 {%fg0, %fg1, %fg2, %fg3}, [%rd7];
    ld.global.v4.f32 {%fu0, %fu1, %fu2, %fu3}, [%rd8];

    mul.f32 %f3, %fg0, 0fBFB8AA3B; ex2.approx.f32 %f3, %f3; add.f32 %f3, %f3, 1.0; rcp.approx.f32 %f3, %f3; mul.f32 %fg0, %fg0, %f3; mul.f32 %fg0, %fg0, %fu0;
    mul.f32 %f3, %fg1, 0fBFB8AA3B; ex2.approx.f32 %f3, %f3; add.f32 %f3, %f3, 1.0; rcp.approx.f32 %f3, %f3; mul.f32 %fg1, %fg1, %f3; mul.f32 %fg1, %fg1, %fu1;
    mul.f32 %f3, %fg2, 0fBFB8AA3B; ex2.approx.f32 %f3, %f3; add.f32 %f3, %f3, 1.0; rcp.approx.f32 %f3, %f3; mul.f32 %fg2, %fg2, %f3; mul.f32 %fg2, %fg2, %fu2;
    mul.f32 %f3, %fg3, 0fBFB8AA3B; ex2.approx.f32 %f3, %f3; add.f32 %f3, %f3, 1.0; rcp.approx.f32 %f3, %f3; mul.f32 %fg3, %fg3, %f3; mul.f32 %fg3, %fg3, %fu3;

    add.u64 %rd7, %rd2, %rd4;
    shr.u32 %r9, %r1, 7;
    mad.lo.u32 %r10, %r5, %r9, %r6;
    cvt.u64.u32 %rd8, %r10; shl.b64 %rd8, %rd8, 2; add.u64 %rd8, %rd3, %rd8;
    setp.eq.u32 %p1, %r4, 0;
    // @PDL_LAUNCH
    abs.f32 %f0, %fg0; abs.f32 %f1, %fg1; max.f32 %f0, %f0, %f1;
    abs.f32 %f1, %fg2; abs.f32 %f2, %fg3; max.f32 %f1, %f1, %f2;
    max.f32 %f0, %f0, %f1;
    shfl.sync.bfly.b32 %f1, %f0, 16, 0x1f, 0xffffffff; max.f32 %f0, %f0, %f1;
    shfl.sync.bfly.b32 %f1, %f0,  8, 0x1f, 0xffffffff; max.f32 %f0, %f0, %f1;
    shfl.sync.bfly.b32 %f1, %f0,  4, 0x1f, 0xffffffff; max.f32 %f0, %f0, %f1;
    shfl.sync.bfly.b32 %f1, %f0,  2, 0x1f, 0xffffffff; max.f32 %f0, %f0, %f1;
    shfl.sync.bfly.b32 %f1, %f0,  1, 0x1f, 0xffffffff; max.f32 %f0, %f0, %f1;
    mul.f32 %f1, %f0, 0f3B124925;
    setp.gt.f32 %p2, %f0, 0f00000000;
    div.rn.f32 %f2, 0f43E00000, %f0;
    selp.f32 %f2, %f2, 0.0, %p2;
    mul.f32 %fg0, %fg0, %f2; mul.f32 %fg1, %fg1, %f2;
    mul.f32 %fg2, %fg2, %f2; mul.f32 %fg3, %fg3, %f2;
    cvt.rn.satfinite.e4m3x2.f32 %he0, %fg1, %fg0;
    cvt.rn.satfinite.e4m3x2.f32 %he1, %fg3, %fg2;
    mov.b32 %pk0, {%he0, %he1};
    st.global.b32 [%rd7 +    0], %pk0;
    @%p1 st.global.f32 [%rd8 +  0], %f1;

L_SWQ_EXIT:
    ret;
}

// ============================================================================
// 12. q4_rmsnorm_gated_sigmoid_quant_f32
//     Zero-SMEM warp-v4 RMSNorm(128) * w_bf16 * sigmoid(z) + per-128 FP8 quant!
//     Eliminates d_attn_out F32 write + quant(M, 4096) across all 30 GDN layers!
//     Grid: (ceil(rows/4), 1, 1), Block: (128, 1, 1) -> 4 warps = 4 heads (128 elems each)!
// ============================================================================
.visible .entry q4_rmsnorm_gated_sigmoid_quant_f32(
    .param .u64 p_x,
    .param .u64 p_z,
    .param .u64 p_w_bf16,
    .param .u64 p_xq,
    .param .u64 p_xs,
    .param .u32 p_rows,
    .param .f32 p_eps
)
{
    .reg .pred %p<4>;
    .reg .b16  %he<2>;
    .reg .b32  %pk<2>;
    .reg .u32  %r<12>;
    .reg .u64  %rd<10>;
    .reg .f32  %fx<4>, %fz<4>, %fw<4>, %f<8>;

    ld.param.u64 %rd0, [p_x];
    ld.param.u64 %rd1, [p_z];
    ld.param.u64 %rd2, [p_w_bf16];
    ld.param.u64 %rd3, [p_xq];
    ld.param.u64 %rd4, [p_xs];
    ld.param.u32 %r0,  [p_rows];
    ld.param.f32 %f7,  [p_eps];

    mov.u32 %r1, %tid.x;
    shr.u32 %r2, %r1, 5;                               // warp 0..3
    and.b32 %r3, %r1, 31;                              // lane 0..31
    mov.u32 %r4, %ctaid.x; shl.b32 %r4, %r4, 2; add.u32 %r4, %r4, %r2; // row in 0..rows-1
    setp.ge.u32 %p0, %r4, %r0;
    @%p0 bra L_RGQ_EXIT;

    shl.b32 %r5, %r4, 7; shl.b32 %r6, %r3, 2; add.u32 %r5, %r5, %r6; // row*128 + lane*4
    cvt.u64.u32 %rd5, %r5;
    shl.b64 %rd6, %rd5, 2;
    // @PDL_WAIT
    add.u64 %rd7, %rd0, %rd6; ld.global.v4.f32 {%fx0, %fx1, %fx2, %fx3}, [%rd7];
    add.u64 %rd8, %rd1, %rd6; ld.global.v4.f32 {%fz0, %fz1, %fz2, %fz3}, [%rd8];

    mul.f32 %f3, %fx0, %fx0;
    fma.rn.f32 %f3, %fx1, %fx1, %f3;
    fma.rn.f32 %f3, %fx2, %fx2, %f3;
    fma.rn.f32 %f3, %fx3, %fx3, %f3;
    shfl.sync.bfly.b32 %f4, %f3, 16, 0x1f, 0xffffffff; add.f32 %f3, %f3, %f4;
    shfl.sync.bfly.b32 %f4, %f3,  8, 0x1f, 0xffffffff; add.f32 %f3, %f3, %f4;
    shfl.sync.bfly.b32 %f4, %f3,  4, 0x1f, 0xffffffff; add.f32 %f3, %f3, %f4;
    shfl.sync.bfly.b32 %f4, %f3,  2, 0x1f, 0xffffffff; add.f32 %f3, %f3, %f4;
    shfl.sync.bfly.b32 %f4, %f3,  1, 0x1f, 0xffffffff; add.f32 %f3, %f3, %f4;
    mul.f32 %f3, %f3, 0f3C000000;                      // / 128.0
    add.f32 %f3, %f3, %f7;
    rsqrt.approx.f32 %f3, %f3;

    cvt.u64.u32 %rd9, %r6; shl.b64 %rd9, %rd9, 1; add.u64 %rd9, %rd2, %rd9;
    ld.global.nc.v2.u32 {%r7, %r8}, [%rd9];
    shl.b32 %r9, %r7, 16; mov.b32 %fw0, %r9; and.b32 %r9, %r7, 0xFFFF0000; mov.b32 %fw1, %r9;
    shl.b32 %r9, %r8, 16; mov.b32 %fw2, %r9; and.b32 %r9, %r8, 0xFFFF0000; mov.b32 %fw3, %r9;

    mul.f32 %f4, %fz0, 0fBFB8AA3B; ex2.approx.f32 %f4, %f4; add.f32 %f4, %f4, 1.0; rcp.approx.f32 %f4, %f4;
    mul.f32 %fx0, %fx0, %f3; mul.f32 %fx0, %fx0, %fw0; mul.f32 %fx0, %fx0, %f4;
    mul.f32 %f4, %fz1, 0fBFB8AA3B; ex2.approx.f32 %f4, %f4; add.f32 %f4, %f4, 1.0; rcp.approx.f32 %f4, %f4;
    mul.f32 %fx1, %fx1, %f3; mul.f32 %fx1, %fx1, %fw1; mul.f32 %fx1, %fx1, %f4;
    mul.f32 %f4, %fz2, 0fBFB8AA3B; ex2.approx.f32 %f4, %f4; add.f32 %f4, %f4, 1.0; rcp.approx.f32 %f4, %f4;
    mul.f32 %fx2, %fx2, %f3; mul.f32 %fx2, %fx2, %fw2; mul.f32 %fx2, %fx2, %f4;
    mul.f32 %f4, %fz3, 0fBFB8AA3B; ex2.approx.f32 %f4, %f4; add.f32 %f4, %f4, 1.0; rcp.approx.f32 %f4, %f4;
    mul.f32 %fx3, %fx3, %f3; mul.f32 %fx3, %fx3, %fw3; mul.f32 %fx3, %fx3, %f4;

    setp.eq.u64 %p3, %rd4, 0;
    @%p3 bra L_RGQ_BF16;
    add.u64 %rd7, %rd3, %rd5;
    cvt.u64.u32 %rd8, %r4; shl.b64 %rd8, %rd8, 2; add.u64 %rd8, %rd4, %rd8;
    setp.eq.u32 %p1, %r3, 0;
    // @PDL_LAUNCH
    abs.f32 %f0, %fx0; abs.f32 %f1, %fx1; max.f32 %f0, %f0, %f1;
    abs.f32 %f1, %fx2; abs.f32 %f2, %fx3; max.f32 %f1, %f1, %f2;
    max.f32 %f0, %f0, %f1;
    shfl.sync.bfly.b32 %f1, %f0, 16, 0x1f, 0xffffffff; max.f32 %f0, %f0, %f1;
    shfl.sync.bfly.b32 %f1, %f0,  8, 0x1f, 0xffffffff; max.f32 %f0, %f0, %f1;
    shfl.sync.bfly.b32 %f1, %f0,  4, 0x1f, 0xffffffff; max.f32 %f0, %f0, %f1;
    shfl.sync.bfly.b32 %f1, %f0,  2, 0x1f, 0xffffffff; max.f32 %f0, %f0, %f1;
    shfl.sync.bfly.b32 %f1, %f0,  1, 0x1f, 0xffffffff; max.f32 %f0, %f0, %f1;
    mul.f32 %f1, %f0, 0f3B124925;
    setp.gt.f32 %p2, %f0, 0f00000000;
    div.rn.f32 %f2, 0f43E00000, %f0;
    selp.f32 %f2, %f2, 0.0, %p2;
    mul.f32 %fx0, %fx0, %f2; mul.f32 %fx1, %fx1, %f2;
    mul.f32 %fx2, %fx2, %f2; mul.f32 %fx3, %fx3, %f2;
    cvt.rn.satfinite.e4m3x2.f32 %he0, %fx1, %fx0;
    cvt.rn.satfinite.e4m3x2.f32 %he1, %fx3, %fx2;
    mov.b32 %pk0, {%he0, %he1};
    st.global.b32 [%rd7 +    0], %pk0;
    @%p1 st.global.f32 [%rd8 +  0], %f1;
    ret;
L_RGQ_BF16:
    cvt.rn.bf16x2.f32 %pk0, %fx1, %fx0;
    cvt.rn.bf16x2.f32 %pk1, %fx3, %fx2;
    shl.b64 %rd7, %rd5, 1; add.u64 %rd7, %rd3, %rd7;
    // @PDL_LAUNCH
    st.global.v2.b32 [%rd7 + 0], {%pk0, %pk1};

L_RGQ_EXIT:
    ret;
}

// ============================================================================
// 13. q4_bf16_gemm_ab_pair_f32
//     1-Launch Fused Dual BF16 GEMM (N_a + N_b, each multiple of 4, e.g. in_proj_a+b 32+32)!
//     Reads X[tok, K] ONCE per 4 output rows! Eliminates 30 launches/step at B=1..8192!
//     Grid: ((N_a + N_b)/4, M, 1), Block: (128, 1, 1). 0-ULP token-independent!
// ============================================================================
.visible .entry q4_bf16_gemm_ab_pair_f32(
    .param .u64 p_x,
    .param .u64 p_wa,
    .param .u64 p_oa,
    .param .u32 p_na,
    .param .u64 p_wb,
    .param .u64 p_ob,
    .param .u32 p_nb,
    .param .u32 p_K
)
{
    .shared .align 16 .f32 s_warp[16];
    .reg .pred %p<4>;
    .reg .u32  %r<28>;
    .reg .u64  %rd<16>;
    .reg .f32  %fa<4>, %fx<8>, %fw<8>, %ft;

    ld.param.u64 %rd0, [p_x];
    ld.param.u32 %r12, [p_K];
    ld.param.u32 %r14, [p_na];
    ld.param.u32 %r15, [p_nb];

    mov.u32 %r16, %ctaid.x; shl.b32 %r16, %r16, 2;     // row0 = ctaid.x * 4
    setp.lt.u32 %p0, %r16, %r14;
    @%p0 bra L_AB_SEL_A;
    sub.u32 %r17, %r16, %r14;
    ld.param.u64 %rd1, [p_wb];
    ld.param.u64 %rd2, [p_ob];
    mov.u32 %r18, %r15;                                // N_out = nb
    bra L_AB_GO;
L_AB_SEL_A:
    mov.u32 %r17, %r16;
    ld.param.u64 %rd1, [p_wa];
    ld.param.u64 %rd2, [p_oa];
    mov.u32 %r18, %r14;                                // N_out = na

L_AB_GO:
    mov.u32 %r0, %tid.x;
    shr.u32 %r1, %r0, 5;
    and.b32 %r2, %r0, 31;
    mov.u32 %r4, %ctaid.y;                             // tok

    mul.wide.u32 %rd5, %r4, %r12; shl.b64 %rd5, %rd5, 2; add.u64 %rd5, %rd0, %rd5;
    mul.wide.u32 %rd14, %r17, %r12; shl.b64 %rd14, %rd14, 1; add.u64 %rd1, %rd1, %rd14;
    cvt.u64.u32 %rd10, %r12; shl.b64 %rd10, %rd10, 1;
    add.u64 %rd11, %rd1,  %rd10;
    add.u64 %rd12, %rd11, %rd10;
    add.u64 %rd13, %rd12, %rd10;

    mov.f32 %fa0, 0.0; mov.f32 %fa1, 0.0; mov.f32 %fa2, 0.0; mov.f32 %fa3, 0.0;
    shl.b32 %r5, %r0, 3;
    // @PDL_WAIT
L_AB_LOOP:
    setp.ge.u32 %p0, %r5, %r12;
    @%p0 bra L_AB_RED;

    cvt.u64.u32 %rd6, %r5;
    shl.b64 %rd8, %rd6, 2; add.u64 %rd8, %rd5, %rd8;
    ld.global.v4.f32 {%fx0, %fx1, %fx2, %fx3}, [%rd8 +  0];
    ld.global.v4.f32 {%fx4, %fx5, %fx6, %fx7}, [%rd8 + 16];

    shl.b64 %rd7, %rd6, 1;
    add.u64 %rd9, %rd1, %rd7;
    ld.global.nc.v4.u32 {%r20, %r21, %r22, %r23}, [%rd9];
    shl.b32 %r24, %r20, 16; mov.b32 %fw0, %r24; and.b32 %r24, %r20, 0xFFFF0000; mov.b32 %fw1, %r24;
    shl.b32 %r24, %r21, 16; mov.b32 %fw2, %r24; and.b32 %r24, %r21, 0xFFFF0000; mov.b32 %fw3, %r24;
    shl.b32 %r24, %r22, 16; mov.b32 %fw4, %r24; and.b32 %r24, %r22, 0xFFFF0000; mov.b32 %fw5, %r24;
    shl.b32 %r24, %r23, 16; mov.b32 %fw6, %r24; and.b32 %r24, %r23, 0xFFFF0000; mov.b32 %fw7, %r24;
    fma.rn.f32 %fa0, %fw0, %fx0, %fa0; fma.rn.f32 %fa0, %fw1, %fx1, %fa0;
    fma.rn.f32 %fa0, %fw2, %fx2, %fa0; fma.rn.f32 %fa0, %fw3, %fx3, %fa0;
    fma.rn.f32 %fa0, %fw4, %fx4, %fa0; fma.rn.f32 %fa0, %fw5, %fx5, %fa0;
    fma.rn.f32 %fa0, %fw6, %fx6, %fa0; fma.rn.f32 %fa0, %fw7, %fx7, %fa0;

    add.u64 %rd9, %rd11, %rd7;
    ld.global.nc.v4.u32 {%r20, %r21, %r22, %r23}, [%rd9];
    shl.b32 %r24, %r20, 16; mov.b32 %fw0, %r24; and.b32 %r24, %r20, 0xFFFF0000; mov.b32 %fw1, %r24;
    shl.b32 %r24, %r21, 16; mov.b32 %fw2, %r24; and.b32 %r24, %r21, 0xFFFF0000; mov.b32 %fw3, %r24;
    shl.b32 %r24, %r22, 16; mov.b32 %fw4, %r24; and.b32 %r24, %r22, 0xFFFF0000; mov.b32 %fw5, %r24;
    shl.b32 %r24, %r23, 16; mov.b32 %fw6, %r24; and.b32 %r24, %r23, 0xFFFF0000; mov.b32 %fw7, %r24;
    fma.rn.f32 %fa1, %fw0, %fx0, %fa1; fma.rn.f32 %fa1, %fw1, %fx1, %fa1;
    fma.rn.f32 %fa1, %fw2, %fx2, %fa1; fma.rn.f32 %fa1, %fw3, %fx3, %fa1;
    fma.rn.f32 %fa1, %fw4, %fx4, %fa1; fma.rn.f32 %fa1, %fw5, %fx5, %fa1;
    fma.rn.f32 %fa1, %fw6, %fx6, %fa1; fma.rn.f32 %fa1, %fw7, %fx7, %fa1;

    add.u64 %rd9, %rd12, %rd7;
    ld.global.nc.v4.u32 {%r20, %r21, %r22, %r23}, [%rd9];
    shl.b32 %r24, %r20, 16; mov.b32 %fw0, %r24; and.b32 %r24, %r20, 0xFFFF0000; mov.b32 %fw1, %r24;
    shl.b32 %r24, %r21, 16; mov.b32 %fw2, %r24; and.b32 %r24, %r21, 0xFFFF0000; mov.b32 %fw3, %r24;
    shl.b32 %r24, %r22, 16; mov.b32 %fw4, %r24; and.b32 %r24, %r22, 0xFFFF0000; mov.b32 %fw5, %r24;
    shl.b32 %r24, %r23, 16; mov.b32 %fw6, %r24; and.b32 %r24, %r23, 0xFFFF0000; mov.b32 %fw7, %r24;
    fma.rn.f32 %fa2, %fw0, %fx0, %fa2; fma.rn.f32 %fa2, %fw1, %fx1, %fa2;
    fma.rn.f32 %fa2, %fw2, %fx2, %fa2; fma.rn.f32 %fa2, %fw3, %fx3, %fa2;
    fma.rn.f32 %fa2, %fw4, %fx4, %fa2; fma.rn.f32 %fa2, %fw5, %fx5, %fa2;
    fma.rn.f32 %fa2, %fw6, %fx6, %fa2; fma.rn.f32 %fa2, %fw7, %fx7, %fa2;

    add.u64 %rd9, %rd13, %rd7;
    ld.global.nc.v4.u32 {%r20, %r21, %r22, %r23}, [%rd9];
    shl.b32 %r24, %r20, 16; mov.b32 %fw0, %r24; and.b32 %r24, %r20, 0xFFFF0000; mov.b32 %fw1, %r24;
    shl.b32 %r24, %r21, 16; mov.b32 %fw2, %r24; and.b32 %r24, %r21, 0xFFFF0000; mov.b32 %fw3, %r24;
    shl.b32 %r24, %r22, 16; mov.b32 %fw4, %r24; and.b32 %r24, %r22, 0xFFFF0000; mov.b32 %fw5, %r24;
    shl.b32 %r24, %r23, 16; mov.b32 %fw6, %r24; and.b32 %r24, %r23, 0xFFFF0000; mov.b32 %fw7, %r24;
    fma.rn.f32 %fa3, %fw0, %fx0, %fa3; fma.rn.f32 %fa3, %fw1, %fx1, %fa3;
    fma.rn.f32 %fa3, %fw2, %fx2, %fa3; fma.rn.f32 %fa3, %fw3, %fx3, %fa3;
    fma.rn.f32 %fa3, %fw4, %fx4, %fa3; fma.rn.f32 %fa3, %fw5, %fx5, %fa3;
    fma.rn.f32 %fa3, %fw6, %fx6, %fa3; fma.rn.f32 %fa3, %fw7, %fx7, %fa3;

    add.u32 %r5, %r5, 1024;
    bra L_AB_LOOP;

L_AB_RED:
    shfl.sync.bfly.b32 %ft, %fa0, 16, 0x1f, 0xffffffff; add.f32 %fa0, %fa0, %ft;
    shfl.sync.bfly.b32 %ft, %fa0,  8, 0x1f, 0xffffffff; add.f32 %fa0, %fa0, %ft;
    shfl.sync.bfly.b32 %ft, %fa0,  4, 0x1f, 0xffffffff; add.f32 %fa0, %fa0, %ft;
    shfl.sync.bfly.b32 %ft, %fa0,  2, 0x1f, 0xffffffff; add.f32 %fa0, %fa0, %ft;
    shfl.sync.bfly.b32 %ft, %fa0,  1, 0x1f, 0xffffffff; add.f32 %fa0, %fa0, %ft;

    shfl.sync.bfly.b32 %ft, %fa1, 16, 0x1f, 0xffffffff; add.f32 %fa1, %fa1, %ft;
    shfl.sync.bfly.b32 %ft, %fa1,  8, 0x1f, 0xffffffff; add.f32 %fa1, %fa1, %ft;
    shfl.sync.bfly.b32 %ft, %fa1,  4, 0x1f, 0xffffffff; add.f32 %fa1, %fa1, %ft;
    shfl.sync.bfly.b32 %ft, %fa1,  2, 0x1f, 0xffffffff; add.f32 %fa1, %fa1, %ft;
    shfl.sync.bfly.b32 %ft, %fa1,  1, 0x1f, 0xffffffff; add.f32 %fa1, %fa1, %ft;

    shfl.sync.bfly.b32 %ft, %fa2, 16, 0x1f, 0xffffffff; add.f32 %fa2, %fa2, %ft;
    shfl.sync.bfly.b32 %ft, %fa2,  8, 0x1f, 0xffffffff; add.f32 %fa2, %fa2, %ft;
    shfl.sync.bfly.b32 %ft, %fa2,  4, 0x1f, 0xffffffff; add.f32 %fa2, %fa2, %ft;
    shfl.sync.bfly.b32 %ft, %fa2,  2, 0x1f, 0xffffffff; add.f32 %fa2, %fa2, %ft;
    shfl.sync.bfly.b32 %ft, %fa2,  1, 0x1f, 0xffffffff; add.f32 %fa2, %fa2, %ft;

    shfl.sync.bfly.b32 %ft, %fa3, 16, 0x1f, 0xffffffff; add.f32 %fa3, %fa3, %ft;
    shfl.sync.bfly.b32 %ft, %fa3,  8, 0x1f, 0xffffffff; add.f32 %fa3, %fa3, %ft;
    shfl.sync.bfly.b32 %ft, %fa3,  4, 0x1f, 0xffffffff; add.f32 %fa3, %fa3, %ft;
    shfl.sync.bfly.b32 %ft, %fa3,  2, 0x1f, 0xffffffff; add.f32 %fa3, %fa3, %ft;
    shfl.sync.bfly.b32 %ft, %fa3,  1, 0x1f, 0xffffffff; add.f32 %fa3, %fa3, %ft;

    setp.eq.u32 %p1, %r2, 0;
    mov.u64 %rd6, s_warp; cvt.u64.u32 %rd7, %r1; shl.b64 %rd7, %rd7, 4; add.u64 %rd6, %rd6, %rd7;
    @%p1 st.shared.v4.f32 [%rd6], {%fa0, %fa1, %fa2, %fa3};
    bar.sync 0;
    // @PDL_LAUNCH

    setp.lt.u32 %p2, %r0, 4;
    @!%p2 bra L_AB_EXIT;
    mov.u64 %rd6, s_warp; cvt.u64.u32 %rd7, %r0; shl.b64 %rd7, %rd7, 2; add.u64 %rd6, %rd6, %rd7;
    ld.shared.f32 %fa0, [%rd6 +  0];
    ld.shared.f32 %fa1, [%rd6 + 16];
    ld.shared.f32 %fa2, [%rd6 + 32];
    ld.shared.f32 %fa3, [%rd6 + 48];
    add.f32 %fa0, %fa0, %fa1; add.f32 %fa2, %fa2, %fa3; add.f32 %fa0, %fa0, %fa2;
    mad.lo.u32 %r6, %r4, %r18, %r17; add.u32 %r6, %r6, %r0;
    cvt.u64.u32 %rd8, %r6; shl.b64 %rd8, %rd8, 2; add.u64 %rd8, %rd2, %rd8;
    st.global.f32 [%rd8], %fa0;

L_AB_EXIT:
    ret;
}

// ============================================================================
// 14. q4_sigmoid_inplace_f32
//     In-place x[i] = sigmoid(x[i]) for i < N (used for shared_down p_accum_scale!).
//     Grid: (ceil(N/256), 1, 1), Block: (256, 1, 1).
// ============================================================================
.visible .entry q4_sigmoid_inplace_f32(
    .param .u64 p_x,
    .param .u32 p_N
)
{
    .reg .pred %p0;
    .reg .u32  %r<4>;
    .reg .u64  %rd<4>;
    .reg .f32  %f<3>;

    ld.param.u64 %rd0, [p_x];
    ld.param.u32 %r0,  [p_N];
    mov.u32 %r1, %ctaid.x; shl.b32 %r1, %r1, 8; mov.u32 %r2, %tid.x; add.u32 %r1, %r1, %r2;
    setp.ge.u32 %p0, %r1, %r0;
    @%p0 bra L_SGI_EXIT;
    cvt.u64.u32 %rd1, %r1; shl.b64 %rd1, %rd1, 2; add.u64 %rd1, %rd0, %rd1;
    ld.global.f32 %f0, [%rd1];
    mul.f32 %f1, %f0, 0fBFB8AA3B; ex2.approx.f32 %f1, %f1; add.f32 %f1, %f1, 1.0; rcp.approx.f32 %f1, %f1;
    st.global.f32 [%rd1], %f1;
L_SGI_EXIT:
    ret;
}

// ============================================================================
// 15. q4_moe_reduce8_bf16_f32
//     Vectorized v2.u32 (4 BF16/thread = 512 cols/CTA) 8-way MoE output reduction!
//     Cuts d_tmp_out HBM reads 2x vs F32, sums in exact F32 left-to-right order!
//     Grid: (H/512, M, 1), Block: (128, 1, 1).
// ============================================================================
.visible .entry q4_moe_reduce8_bf16_f32(
    .param .u64 p_tmp_bf16,
    .param .u64 p_y,
    .param .u32 p_H
)
{
    .reg .pred %p0;
    .reg .u32  %r<12>;
    .reg .u64  %rd<8>;
    .reg .f32  %fa<4>, %fb<4>;

    ld.param.u64 %rd0, [p_tmp_bf16];
    ld.param.u64 %rd1, [p_y];
    ld.param.u32 %r0,  [p_H];

    mov.u32 %r1, %ctaid.x; shl.b32 %r1, %r1, 9; mov.u32 %r2, %tid.x; shl.b32 %r2, %r2, 2; add.u32 %r1, %r1, %r2;
    setp.ge.u32 %p0, %r1, %r0;
    @%p0 bra L_MR8B_EXIT;

    mov.u32 %r3, %ctaid.y;                             // tok m
    cvt.u64.u32 %rd2, %r0; shl.b64 %rd2, %rd2, 1;      // stride = H * 2 bytes (BF16)
    shl.b32 %r4, %r3, 3;                               // m * 8
    mul.wide.u32 %rd3, %r4, %r0; cvt.u64.u32 %rd4, %r1; add.u64 %rd3, %rd3, %rd4; shl.b64 %rd3, %rd3, 1;
    add.u64 %rd5, %rd0, %rd3;

    mov.f32 %fa0, 0.0; mov.f32 %fa1, 0.0; mov.f32 %fa2, 0.0; mov.f32 %fa3, 0.0;
    mov.u32 %r5, 0;
L_MR8B_K:
    ld.global.nc.v2.u32 {%r6, %r7}, [%rd5];
    shl.b32 %r8, %r6, 16;          mov.b32 %fb0, %r8; add.f32 %fa0, %fa0, %fb0;
    and.b32 %r8, %r6, 0xFFFF0000;  mov.b32 %fb1, %r8; add.f32 %fa1, %fa1, %fb1;
    shl.b32 %r8, %r7, 16;          mov.b32 %fb2, %r8; add.f32 %fa2, %fa2, %fb2;
    and.b32 %r8, %r7, 0xFFFF0000;  mov.b32 %fb3, %r8; add.f32 %fa3, %fa3, %fb3;
    add.u64 %rd5, %rd5, %rd2;
    add.u32 %r5, %r5, 1;
    setp.lt.u32 %p0, %r5, 8;
    @%p0 bra L_MR8B_K;

    mul.wide.u32 %rd6, %r3, %r0; add.u64 %rd6, %rd6, %rd4; shl.b64 %rd6, %rd6, 2; add.u64 %rd6, %rd1, %rd6;
    st.global.v4.f32 [%rd6], {%fa0, %fa1, %fa2, %fa3};
L_MR8B_EXIT:
    ret;
}

// ============================================================================
// 16. q4_moe_reduce8_v4_f32
//     Vectorized v4.f32 (4 floats/thread = 512 cols/CTA) 0-ULP 8-way F32 MoE reduction!
//     Grid: (H/512, M, 1), Block: (128, 1, 1).
// ============================================================================
.visible .entry q4_moe_reduce8_v4_f32(
    .param .u64 p_tmp,
    .param .u64 p_y,
    .param .u32 p_H
)
{
    .reg .pred %p0;
    .reg .u32  %r<8>;
    .reg .u64  %rd<8>;
    .reg .f32  %fa<4>, %fb<4>;

    ld.param.u64 %rd0, [p_tmp];
    ld.param.u64 %rd1, [p_y];
    ld.param.u32 %r0,  [p_H];

    mov.u32 %r1, %ctaid.x; shl.b32 %r1, %r1, 9; mov.u32 %r2, %tid.x; shl.b32 %r2, %r2, 2; add.u32 %r1, %r1, %r2;
    setp.ge.u32 %p0, %r1, %r0;
    @%p0 bra L_MR8V_EXIT;

    mov.u32 %r3, %ctaid.y;
    cvt.u64.u32 %rd2, %r0; shl.b64 %rd2, %rd2, 2;      // stride = H * 4 bytes
    shl.b32 %r4, %r3, 3;
    mul.wide.u32 %rd3, %r4, %r0; cvt.u64.u32 %rd4, %r1; add.u64 %rd3, %rd3, %rd4; shl.b64 %rd3, %rd3, 2;
    add.u64 %rd5, %rd0, %rd3;

    // @PDL_WAIT
    ld.global.v4.f32 {%fa0, %fa1, %fa2, %fa3}, [%rd5];
    mov.u32 %r5, 1;
L_MR8V_K:
    add.u64 %rd5, %rd5, %rd2;
    ld.global.v4.f32 {%fb0, %fb1, %fb2, %fb3}, [%rd5];
    add.f32 %fa0, %fa0, %fb0; add.f32 %fa1, %fa1, %fb1;
    add.f32 %fa2, %fa2, %fb2; add.f32 %fa3, %fa3, %fb3;
    add.u32 %r5, %r5, 1;
    setp.lt.u32 %p0, %r5, 8;
    @%p0 bra L_MR8V_K;

    // @PDL_LAUNCH
    mul.wide.u32 %rd6, %r3, %r0; add.u64 %rd6, %rd6, %rd4; shl.b64 %rd6, %rd6, 2; add.u64 %rd6, %rd1, %rd6;
    st.global.v4.f32 [%rd6], {%fa0, %fa1, %fa2, %fa3};
L_MR8V_EXIT:
    ret;
}

// ============================================================================
// 17. q4_router_topk_bucket_f32
//     1-Launch Fused Softmax + Deterministic Top-8 + Expert Bucketing + Active Compaction!
//     For M <= 64 (B=1..64): deletes -40 graph nodes & 2 global barriers/layer! 0-ULP!
//     Grid: (1, 1, 1), Block: (256, 1, 1).
// ============================================================================
.visible .entry q4_router_topk_bucket_f32(
    .param .u64 p_logits,
    .param .u64 p_bucket_pairs,
    .param .u64 p_bucket_wts,
    .param .u64 p_bucket_cnt,
    .param .u32 p_M,
    .param .u32 p_max_m,
    .param .u32 p_norm_topk
)
{
    .shared .align 4 .f32 s_val[256];
    .shared .align 4 .f32 s_wmax[8];
    .shared .align 4 .u32 s_widx[8];
    .shared .align 4 .f32 s_topw[8];
    .shared .align 4 .u32 s_tope[8];
    .shared .align 4 .u32 s_eids[512];
    .shared .align 4 .f32 s_wts[512];

    .reg .pred %p<7>;
    .reg .u32  %r<20>;
    .reg .u64  %rd<16>;
    .reg .f32  %f<10>;

    ld.param.u64 %rd0, [p_logits];
    ld.param.u64 %rd1, [p_bucket_pairs];
    ld.param.u64 %rd2, [p_bucket_wts];
    ld.param.u64 %rd3, [p_bucket_cnt];
    ld.param.u32 %r0,  [p_M];
    ld.param.u32 %r1,  [p_max_m];
    ld.param.u32 %r15, [p_norm_topk];

    mov.u32 %r2, %tid.x;           // expert e in 0..255
    shr.u32 %r3, %r2, 5;           // warp 0..7
    and.b32 %r4, %r2, 31;          // lane 0..31
    setp.eq.u32 %p0, %r4, 0;
    mov.u64 %rd4, s_wmax; cvt.u64.u32 %rd5, %r3; shl.b64 %rd5, %rd5, 2; add.u64 %rd4, %rd4, %rd5;
    mov.u64 %rd6, s_val;  cvt.u64.u32 %rd7, %r2; shl.b64 %rd7, %rd7, 2; add.u64 %rd6, %rd6, %rd7;

    // @PDL_WAIT
    // Phase 1: Softmax + Deterministic Top-8 for m = 0..M-1 into SMEM s_eids/s_wts
    mov.u32 %r16, 0;
L_RTB_M:
    setp.ge.u32 %p1, %r16, %r0;
    @%p1 bra L_RTB_BUCK;

    shl.b32 %r5, %r16, 8; add.u32 %r5, %r5, %r2;
    cvt.u64.u32 %rd8, %r5; shl.b64 %rd8, %rd8, 2; add.u64 %rd8, %rd0, %rd8;
    ld.global.f32 %f0, [%rd8];

    mov.f32 %f1, %f0;
    shfl.sync.bfly.b32 %f2, %f1, 16, 0x1f, 0xffffffff; max.f32 %f1, %f1, %f2;
    shfl.sync.bfly.b32 %f2, %f1,  8, 0x1f, 0xffffffff; max.f32 %f1, %f1, %f2;
    shfl.sync.bfly.b32 %f2, %f1,  4, 0x1f, 0xffffffff; max.f32 %f1, %f1, %f2;
    shfl.sync.bfly.b32 %f2, %f1,  2, 0x1f, 0xffffffff; max.f32 %f1, %f1, %f2;
    shfl.sync.bfly.b32 %f2, %f1,  1, 0x1f, 0xffffffff; max.f32 %f1, %f1, %f2;
    @%p0 st.shared.f32 [%rd4], %f1;
    bar.sync 0;
    ld.shared.f32 %f1, [s_wmax];    ld.shared.f32 %f2, [s_wmax+4];  max.f32 %f1, %f1, %f2;
    ld.shared.f32 %f2, [s_wmax+8];  max.f32 %f1, %f1, %f2;
    ld.shared.f32 %f2, [s_wmax+12]; max.f32 %f1, %f1, %f2;
    ld.shared.f32 %f2, [s_wmax+16]; max.f32 %f1, %f1, %f2;
    ld.shared.f32 %f2, [s_wmax+20]; max.f32 %f1, %f1, %f2;
    ld.shared.f32 %f2, [s_wmax+24]; max.f32 %f1, %f1, %f2;
    ld.shared.f32 %f2, [s_wmax+28]; max.f32 %f1, %f1, %f2;

    sub.f32 %f0, %f0, %f1;
    mul.f32 %f0, %f0, 0f3FB8AA3B;
    ex2.approx.f32 %f0, %f0;
    mov.f32 %f3, %f0;
    shfl.sync.bfly.b32 %f2, %f3, 16, 0x1f, 0xffffffff; add.f32 %f3, %f3, %f2;
    shfl.sync.bfly.b32 %f2, %f3,  8, 0x1f, 0xffffffff; add.f32 %f3, %f3, %f2;
    shfl.sync.bfly.b32 %f2, %f3,  4, 0x1f, 0xffffffff; add.f32 %f3, %f3, %f2;
    shfl.sync.bfly.b32 %f2, %f3,  2, 0x1f, 0xffffffff; add.f32 %f3, %f3, %f2;
    shfl.sync.bfly.b32 %f2, %f3,  1, 0x1f, 0xffffffff; add.f32 %f3, %f3, %f2;
    bar.sync 0;
    @%p0 st.shared.f32 [%rd4], %f3;
    bar.sync 0;
    ld.shared.f32 %f3, [s_wmax];    ld.shared.f32 %f2, [s_wmax+4];  add.f32 %f3, %f3, %f2;
    ld.shared.f32 %f2, [s_wmax+8];  add.f32 %f3, %f3, %f2;
    ld.shared.f32 %f2, [s_wmax+12]; add.f32 %f3, %f3, %f2;
    ld.shared.f32 %f2, [s_wmax+16]; add.f32 %f3, %f3, %f2;
    ld.shared.f32 %f2, [s_wmax+20]; add.f32 %f3, %f3, %f2;
    ld.shared.f32 %f2, [s_wmax+24]; add.f32 %f3, %f3, %f2;
    ld.shared.f32 %f2, [s_wmax+28]; add.f32 %f3, %f3, %f2;
    div.rn.f32 %f0, %f0, %f3;
    st.shared.f32 [%rd6], %f0;
    bar.sync 0;

    mov.u32 %r6, 0;
L_RTB_K8:
    setp.ge.u32 %p1, %r6, 8;
    @%p1 bra L_RTB_ST8;
    ld.shared.f32 %f4, [%rd6];
    mov.u32 %r7, %r2;

    shfl.sync.bfly.b32 %f5, %f4, 16, 0x1f, 0xffffffff; shfl.sync.bfly.b32 %r8, %r7, 16, 0x1f, 0xffffffff;
    setp.gt.f32 %p2, %f5, %f4; setp.eq.f32 %p3, %f5, %f4; setp.lt.u32 %p4, %r8, %r7; and.pred %p3, %p3, %p4; or.pred %p2, %p2, %p3;
    selp.f32 %f4, %f5, %f4, %p2; selp.u32 %r7, %r8, %r7, %p2;

    shfl.sync.bfly.b32 %f5, %f4,  8, 0x1f, 0xffffffff; shfl.sync.bfly.b32 %r8, %r7,  8, 0x1f, 0xffffffff;
    setp.gt.f32 %p2, %f5, %f4; setp.eq.f32 %p3, %f5, %f4; setp.lt.u32 %p4, %r8, %r7; and.pred %p3, %p3, %p4; or.pred %p2, %p2, %p3;
    selp.f32 %f4, %f5, %f4, %p2; selp.u32 %r7, %r8, %r7, %p2;

    shfl.sync.bfly.b32 %f5, %f4,  4, 0x1f, 0xffffffff; shfl.sync.bfly.b32 %r8, %r7,  4, 0x1f, 0xffffffff;
    setp.gt.f32 %p2, %f5, %f4; setp.eq.f32 %p3, %f5, %f4; setp.lt.u32 %p4, %r8, %r7; and.pred %p3, %p3, %p4; or.pred %p2, %p2, %p3;
    selp.f32 %f4, %f5, %f4, %p2; selp.u32 %r7, %r8, %r7, %p2;

    shfl.sync.bfly.b32 %f5, %f4,  2, 0x1f, 0xffffffff; shfl.sync.bfly.b32 %r8, %r7,  2, 0x1f, 0xffffffff;
    setp.gt.f32 %p2, %f5, %f4; setp.eq.f32 %p3, %f5, %f4; setp.lt.u32 %p4, %r8, %r7; and.pred %p3, %p3, %p4; or.pred %p2, %p2, %p3;
    selp.f32 %f4, %f5, %f4, %p2; selp.u32 %r7, %r8, %r7, %p2;

    shfl.sync.bfly.b32 %f5, %f4,  1, 0x1f, 0xffffffff; shfl.sync.bfly.b32 %r8, %r7,  1, 0x1f, 0xffffffff;
    setp.gt.f32 %p2, %f5, %f4; setp.eq.f32 %p3, %f5, %f4; setp.lt.u32 %p4, %r8, %r7; and.pred %p3, %p3, %p4; or.pred %p2, %p2, %p3;
    selp.f32 %f4, %f5, %f4, %p2; selp.u32 %r7, %r8, %r7, %p2;

    mov.u64 %rd8, s_widx; add.u64 %rd8, %rd8, %rd5;
    @%p0 st.shared.f32 [%rd4], %f4;
    @%p0 st.shared.u32 [%rd8], %r7;
    bar.sync 0;

    setp.ne.u32 %p5, %r2, 0;
    @%p5 bra L_RTB_K8_N;
    ld.shared.f32 %f6, [s_wmax]; ld.shared.u32 %r9, [s_widx];
    mov.u32 %r10, 1;
L_RTB_W8:
    setp.ge.u32 %p2, %r10, 8; @%p2 bra L_RTB_PICK;
    cvt.u64.u32 %rd9, %r10; shl.b64 %rd9, %rd9, 2;
    mov.u64 %rd8, s_wmax; add.u64 %rd8, %rd8, %rd9; ld.shared.f32 %f7, [%rd8];
    mov.u64 %rd8, s_widx; add.u64 %rd8, %rd8, %rd9; ld.shared.u32 %r11, [%rd8];
    setp.gt.f32 %p2, %f7, %f6; setp.eq.f32 %p3, %f7, %f6; setp.lt.u32 %p4, %r11, %r9; and.pred %p3, %p3, %p4; or.pred %p2, %p2, %p3;
    selp.f32 %f6, %f7, %f6, %p2; selp.u32 %r9, %r11, %r9, %p2;
    add.u32 %r10, %r10, 1; bra L_RTB_W8;

L_RTB_PICK:
    cvt.u64.u32 %rd9, %r6; shl.b64 %rd9, %rd9, 2;
    mov.u64 %rd8, s_topw; add.u64 %rd8, %rd8, %rd9; st.shared.f32 [%rd8], %f6;
    mov.u64 %rd8, s_tope; add.u64 %rd8, %rd8, %rd9; st.shared.u32 [%rd8], %r9;
    cvt.u64.u32 %rd9, %r9; shl.b64 %rd9, %rd9, 2;
    mov.u64 %rd8, s_val; add.u64 %rd8, %rd8, %rd9; mov.f32 %f8, -1.0; st.shared.f32 [%rd8], %f8;

L_RTB_K8_N:
    bar.sync 0;
    add.u32 %r6, %r6, 1;
    bra L_RTB_K8;

L_RTB_ST8:
    setp.lt.u32 %p1, %r2, 8;
    @!%p1 bra L_RTB_M_N;
    cvt.u64.u32 %rd9, %r2; shl.b64 %rd9, %rd9, 2;
    mov.u64 %rd8, s_tope; add.u64 %rd8, %rd8, %rd9; ld.shared.u32 %r12, [%rd8];
    mov.u64 %rd8, s_topw; add.u64 %rd8, %rd8, %rd9; ld.shared.f32 %f6,  [%rd8];
    setp.eq.u32 %p2, %r15, 0;
    @%p2 bra L_RTB_ST8_W;
    ld.shared.f32 %f7, [s_topw];    ld.shared.f32 %f8, [s_topw+4];  add.f32 %f7, %f7, %f8;
    ld.shared.f32 %f8, [s_topw+8];  add.f32 %f7, %f7, %f8;
    ld.shared.f32 %f8, [s_topw+12]; add.f32 %f7, %f7, %f8;
    ld.shared.f32 %f8, [s_topw+16]; add.f32 %f7, %f7, %f8;
    ld.shared.f32 %f8, [s_topw+20]; add.f32 %f7, %f7, %f8;
    ld.shared.f32 %f8, [s_topw+24]; add.f32 %f7, %f7, %f8;
    ld.shared.f32 %f8, [s_topw+28]; add.f32 %f7, %f7, %f8;
    div.rn.f32 %f6, %f6, %f7;
L_RTB_ST8_W:
    shl.b32 %r13, %r16, 3; add.u32 %r13, %r13, %r2;
    cvt.u64.u32 %rd8, %r13; shl.b64 %rd8, %rd8, 2;
    mov.u64 %rd9, s_eids; add.u64 %rd9, %rd9, %rd8; st.shared.u32 [%rd9], %r12;
    mov.u64 %rd9, s_wts;  add.u64 %rd9, %rd9, %rd8; st.shared.f32 [%rd9], %f6;

L_RTB_M_N:
    bar.sync 0;
    add.u32 %r16, %r16, 1;
    bra L_RTB_M;

    // Phase 2: Deterministic per-expert bucketing directly from SMEM s_eids/s_wts + active compaction!
L_RTB_BUCK:
    shl.b32 %r17, %r0, 3;          // n_pairs = M * 8
    mul.wide.u32 %rd8, %r2, %r1; shl.b64 %rd8, %rd8, 2;
    add.u64 %rd10, %rd1, %rd8;     // &bucket_pairs[e, 0]
    add.u64 %rd11, %rd2, %rd8;     // &bucket_wts[e, 0]
    mov.u32 %r6, 0;                // cnt = 0
    mov.u32 %r7, 0;                // j = 0..n_pairs-1
L_RTB_SCAN:
    setp.ge.u32 %p1, %r7, %r17;
    @%p1 bra L_RTB_COMP;
    cvt.u64.u32 %rd8, %r7; shl.b64 %rd8, %rd8, 2;
    mov.u64 %rd9, s_eids; add.u64 %rd9, %rd9, %rd8; ld.shared.u32 %r8, [%rd9];
    setp.ne.u32 %p2, %r8, %r2;
    @%p2 bra L_RTB_SN;
    mov.u64 %rd9, s_wts; add.u64 %rd9, %rd9, %rd8; ld.shared.f32 %f0, [%rd9];
    st.global.u32 [%rd10], %r7;
    st.global.f32 [%rd11], %f0;
    add.u64 %rd10, %rd10, 4;
    add.u64 %rd11, %rd11, 4;
    add.u32 %r6, %r6, 1;
L_RTB_SN:
    add.u32 %r7, %r7, 1;
    bra L_RTB_SCAN;

L_RTB_COMP:
    cvt.u64.u32 %rd12, %r2; shl.b64 %rd12, %rd12, 2; add.u64 %rd12, %rd3, %rd12;
    st.global.u32 [%rd12], %r6;
    bar.sync 0;

    mov.u64 %rd13, s_eids; cvt.u64.u32 %rd14, %r2; shl.b64 %rd14, %rd14, 2; add.u64 %rd15, %rd13, %rd14;
    mov.u32 %r8, 0xffffffff;
    st.shared.u32 [%rd15], %r8;

    setp.gt.u32 %p1, %r6, 0;
    vote.sync.ballot.b32 %r8, %p1, 0xffffffff;
    popc.b32 %r9, %r8;
    mov.u32 %r10, 1; shl.b32 %r10, %r10, %r4; sub.u32 %r10, %r10, 1;
    and.b32 %r10, %r8, %r10;
    popc.b32 %r10, %r10;
    add.u64 %rd14, %rd13, 1024; add.u64 %rd14, %rd14, %rd5;
    @%p0 st.shared.u32 [%rd14], %r9;
    bar.sync 0;

    mov.u32 %r11, 0;
    mov.u32 %r12, 0;
L_RTB_WSUM:
    setp.ge.u32 %p2, %r12, %r3;
    @%p2 bra L_RTB_SCAT;
    cvt.u64.u32 %rd8, %r12; shl.b64 %rd8, %rd8, 2;
    add.u64 %rd14, %rd13, 1024; add.u64 %rd14, %rd14, %rd8;
    ld.shared.u32 %r13, [%rd14];
    add.u32 %r11, %r11, %r13;
    add.u32 %r12, %r12, 1;
    bra L_RTB_WSUM;

L_RTB_SCAT:
    add.u32 %r11, %r11, %r10;
    @!%p1 bra L_RTB_WR;
    cvt.u64.u32 %rd8, %r11; shl.b64 %rd8, %rd8, 2; add.u64 %rd8, %rd13, %rd8;
    st.shared.u32 [%rd8], %r2;
L_RTB_WR:
    bar.sync 0;
    // @PDL_LAUNCH
    ld.shared.u32 %r13, [%rd15];
    st.global.u32 [%rd12 + 1024], %r13;
    ret;
}

// ============================================================================
// 13. q4_moe_bucket_compact_tiles_f32 (V11.9 Compact Tile Map + Bucket Offsets!)
//     Input:  p_bucket_cnt[0..256]   = cnt[e]
//     Output: p_bucket_cnt[256..512] = active_experts[i] (0..255 or 0xffffffff)
//             p_bucket_cnt[512..768] = expert_off[e] (exclusive prefix sum of cnt[e])
//             p_bucket_cnt[768]      = total_tiles = sum_e ceil(cnt[e] / 64)
//             p_bucket_cnt[1024..]   = tile_meta[t] = (e << 16) | local_tile_idx
//     Grid: (1, 1, 1), Block: (256, 1, 1). Zero straggler tail, 100% deterministic.
// ============================================================================
.visible .entry q4_moe_bucket_compact_tiles_f32(
    .param .u64 p_bucket_cnt
)
{
    .shared .align 16 .u32 s_act[264];
    .shared .align 16 .u32 s_ws[16];
    .reg .pred %p<6>;
    .reg .u32  %r<26>;
    .reg .u64  %rd<10>;

    ld.param.u64 %rd0, [p_bucket_cnt];
    mov.u32 %r0, %tid.x;
    shr.u32 %r4, %r0, 5;                  // warp 0..7
    and.b32 %r5, %r0, 31;                 // lane 0..31
    cvt.u64.u32 %rd1, %r0; shl.b64 %rd1, %rd1, 2;
    add.u64 %rd2, %rd0, %rd1;
    // @PDL_WAIT
    ld.global.u32 %r1, [%rd2];         // cnt[e]

    // 1. Active expert compaction into [256..512]
    mov.u64 %rd3, s_act; add.u64 %rd4, %rd3, %rd1;
    mov.u32 %r2, 0xffffffff;
    st.shared.u32 [%rd4], %r2;

    setp.gt.u32 %p0, %r1, 0;
    vote.sync.ballot.b32 %r2, %p0, 0xffffffff;
    popc.b32 %r3, %r2;
    mov.u32 %r6, 1; shl.b32 %r6, %r6, %r5; sub.u32 %r6, %r6, 1;
    and.b32 %r6, %r2, %r6;
    popc.b32 %r6, %r6;
    setp.eq.u32 %p1, %r5, 0;
    add.u64 %rd5, %rd3, 1024; cvt.u64.u32 %rd6, %r4; shl.b64 %rd6, %rd6, 2; add.u64 %rd5, %rd5, %rd6;
    @%p1 st.shared.u32 [%rd5], %r3;
    bar.sync 0;

    mov.u32 %r7, 0;
    mov.u32 %r8, 0;
L_MCT_WSUM:
    setp.ge.u32 %p2, %r8, %r4;
    @%p2 bra L_MCT_SCAT;
    add.u64 %rd5, %rd3, 1024; cvt.u64.u32 %rd6, %r8; shl.b64 %rd6, %rd6, 2; add.u64 %rd5, %rd5, %rd6;
    ld.shared.u32 %r9, [%rd5];
    add.u32 %r7, %r7, %r9;
    add.u32 %r8, %r8, 1;
    bra L_MCT_WSUM;
L_MCT_SCAT:
    add.u32 %r7, %r7, %r6;
    @!%p0 bra L_MCT_WR1;
    cvt.u64.u32 %rd6, %r7; shl.b64 %rd6, %rd6, 2; add.u64 %rd6, %rd3, %rd6;
    st.shared.u32 [%rd6], %r0;
L_MCT_WR1:
    bar.sync 0;
    ld.shared.u32 %r9, [%rd4];
    st.global.u32 [%rd2 + 1024], %r9;

    // 2. Exclusive prefix sum of cnt[e] -> p_bucket_cnt[512 + e]
    mov.u32 %r10, %r1;
    shfl.sync.up.b32 %r11|%p3, %r10,  1, 0, 0xffffffff; @%p3 add.u32 %r10, %r10, %r11;
    shfl.sync.up.b32 %r11|%p3, %r10,  2, 0, 0xffffffff; @%p3 add.u32 %r10, %r10, %r11;
    shfl.sync.up.b32 %r11|%p3, %r10,  4, 0, 0xffffffff; @%p3 add.u32 %r10, %r10, %r11;
    shfl.sync.up.b32 %r11|%p3, %r10,  8, 0, 0xffffffff; @%p3 add.u32 %r10, %r10, %r11;
    shfl.sync.up.b32 %r11|%p3, %r10, 16, 0, 0xffffffff; @%p3 add.u32 %r10, %r10, %r11;
    setp.eq.u32 %p4, %r5, 31;
    mov.u64 %rd7, s_ws; cvt.u64.u32 %rd6, %r4; shl.b64 %rd6, %rd6, 2; add.u64 %rd8, %rd7, %rd6;
    @%p4 st.shared.u32 [%rd8], %r10;
    bar.sync 0;

    mov.u32 %r12, 0;
    mov.u32 %r8, 0;
L_MCT_CWS:
    setp.ge.u32 %p2, %r8, %r4;
    @%p2 bra L_MCT_CWD;
    cvt.u64.u32 %rd6, %r8; shl.b64 %rd6, %rd6, 2; add.u64 %rd8, %rd7, %rd6;
    ld.shared.u32 %r9, [%rd8];
    add.u32 %r12, %r12, %r9;
    add.u32 %r8, %r8, 1;
    bra L_MCT_CWS;
L_MCT_CWD:
    sub.u32 %r13, %r10, %r1;
    add.u32 %r13, %r13, %r12;             // expert_off[e]
    st.global.u32 [%rd2 + 2048], %r13;

    // 3. Exclusive prefix sum of tiles[e] = (cnt[e] + 63) >> 6 -> tile_meta[1024..] + total_tiles[768]
    add.u32 %r14, %r1, 63; shr.u32 %r14, %r14, 6; // tiles_e
    mov.u32 %r15, %r14;
    shfl.sync.up.b32 %r11|%p3, %r15,  1, 0, 0xffffffff; @%p3 add.u32 %r15, %r15, %r11;
    shfl.sync.up.b32 %r11|%p3, %r15,  2, 0, 0xffffffff; @%p3 add.u32 %r15, %r15, %r11;
    shfl.sync.up.b32 %r11|%p3, %r15,  4, 0, 0xffffffff; @%p3 add.u32 %r15, %r15, %r11;
    shfl.sync.up.b32 %r11|%p3, %r15,  8, 0, 0xffffffff; @%p3 add.u32 %r15, %r15, %r11;
    shfl.sync.up.b32 %r11|%p3, %r15, 16, 0, 0xffffffff; @%p3 add.u32 %r15, %r15, %r11;
    bar.sync 0;
    cvt.u64.u32 %rd6, %r4; shl.b64 %rd6, %rd6, 2; add.u64 %rd8, %rd7, %rd6;
    @%p4 st.shared.u32 [%rd8], %r15;
    bar.sync 0;

    mov.u32 %r16, 0;
    mov.u32 %r8, 0;
L_MCT_TWS:
    setp.ge.u32 %p2, %r8, %r4;
    @%p2 bra L_MCT_TWD;
    cvt.u64.u32 %rd6, %r8; shl.b64 %rd6, %rd6, 2; add.u64 %rd8, %rd7, %rd6;
    ld.shared.u32 %r9, [%rd8];
    add.u32 %r16, %r16, %r9;
    add.u32 %r8, %r8, 1;
    bra L_MCT_TWS;
L_MCT_TWD:
    sub.u32 %r17, %r15, %r14;
    add.u32 %r17, %r17, %r16;             // tile_off[e]
    setp.eq.u32 %p5, %r0, 255;
    add.u32 %r18, %r17, %r14;             // total_tiles at e==255
    @%p5 st.global.u32 [%rd0 + 3072], %r18;

    shl.b32 %r19, %r0, 16;                // e << 16
    add.u64 %rd9, %rd0, 4096;             // &tile_meta[0]
    mov.u32 %r20, 0;
L_MCT_EMIT:
    setp.ge.u32 %p2, %r20, %r14;
    @%p2 bra L_MCT_EXIT;
    add.u32 %r21, %r17, %r20;
    or.b32  %r22, %r19, %r20;             // (e << 16) | ti
    cvt.u64.u32 %rd6, %r21; shl.b64 %rd6, %rd6, 2; add.u64 %rd8, %rd9, %rd6;
    st.global.u32 [%rd8], %r22;
    add.u32 %r20, %r20, 1;
    bra L_MCT_EMIT;
L_MCT_EXIT:
    ret;
}


// ============================================================================
// 14. q4_gqa_paged_decode_splitk_v2_f32 (V11.9 GQA-8 Warp-Group Paged Flash-Decode!)
//     1 CTA per (kv_h, slot, split), 8 warps = up to 8 Q heads sharing 1 KV load!
//     8x LESS KV HBM, 32x FEWER bar.sync, 16x FEWER O rescales, double-buffered cp.async!
//     Grid: (nkv, M_or_B, num_splits), Block: (256, 1, 1). SMEM: 32 KiB. 0-ULP BI64!
// ============================================================================
.visible .entry q4_gqa_paged_decode_splitk_v2_f32(
    .param .u64 p_q,
    .param .u64 p_k_pool,
    .param .u64 p_v_pool,
    .param .u64 p_block_tables,
    .param .u64 p_slot_ids,
    .param .u64 p_pos_arr,
    .param .u64 p_part_o,
    .param .u64 p_part_ml,
    .param .u32 p_max_blocks,
    .param .u32 p_nq,
    .param .u32 p_nkv,
    .param .u32 p_num_splits,
    .param .u32 p_is_batched
)
{
    .shared .align 16 .b8 s_kv[32768];
    .reg .pred %p<6>, %p_act, %p_t0, %p_t1, %p_s0, %p_hn;
    .reg .u32  %r<16>, %r_tid, %r_w, %r_w8, %r_l, %r_kvh, %r_bi, %r_sp, %r_grp, %r_qh;
    .reg .u32  %r_mb, %r_nq, %r_nkv, %r_ns, %r_ib, %r_sid, %r_seq, %r_b0, %r_b1;
    .reg .u32  %r_st, %r_et, %r_nc, %r_c, %r_cn, %r_lb, %r_pb, %r_tb, %r_cc, %r_cnt, %r_ti;
    .reg .b32  %rk<4>, %rt;
    .reg .u64  %rd<8>, %rd_bt, %rd_bb, %rd_tb, %rd_tb8, %rd_kb, %rd_vb;
    .reg .u64  %rd_sk0w, %rd_sv0w, %rd_sk1w, %rd_sv1w, %rd_sk0r, %rd_sv0r, %rd_sk1r, %rd_sv1r;
    .reg .u64  %rd_dk, %rd_dv, %rd_sk, %rd_sv, %rd_t0, %rd_t1, %rd_gk, %rd_gv;
    .reg .f32  %fq<8>, %fo<8>, %fs<16>, %fm, %fl, %fm_t, %fm_n, %fa, %fp, %fd, %ft, %fk;

    ld.param.u64 %rd0, [p_q];
    ld.param.u64 %rd1, [p_k_pool];
    ld.param.u64 %rd2, [p_v_pool];
    ld.param.u64 %rd3, [p_block_tables];
    ld.param.u64 %rd4, [p_slot_ids];
    ld.param.u64 %rd5, [p_pos_arr];
    ld.param.u64 %rd6, [p_part_o];
    ld.param.u64 %rd7, [p_part_ml];
    ld.param.u32 %r_mb, [p_max_blocks];
    ld.param.u32 %r_nq, [p_nq];
    ld.param.u32 %r_nkv, [p_nkv];
    ld.param.u32 %r_ns, [p_num_splits];
    ld.param.u32 %r0, [p_is_batched];

    mov.u32 %r_tid, %tid.x;
    shr.u32 %r_w, %r_tid, 5;               // warp 0..7
    and.b32 %r_l, %r_tid, 31;              // lane 0..31
    mov.u32 %r_kvh, %ctaid.x;              // kv_h 0..nkv-1
    mov.u32 %r_bi,  %ctaid.y;              // bi 0..B-1
    mov.u32 %r_sp,  %ctaid.z;              // split 0..ns-1
    div.u32 %r_grp, %r_nq, %r_nkv;         // group_size (<= 8)
    setp.lt.u32 %p_act, %r_w, %r_grp;
    mul.lo.u32 %r_qh, %r_kvh, %r_grp; add.u32 %r_qh, %r_qh, %r_w;

    // @PDL_WAIT
    setp.ne.u32 %p0, %r0, 0;
    selp.u32 %r1, %r_bi, 0, %p0;
    cvt.u64.u32 %rd_t0, %r1; shl.b64 %rd_t0, %rd_t0, 2;
    add.u64 %rd_t1, %rd4, %rd_t0; ld.global.u32 %r_sid, [%rd_t1];
    add.u64 %rd_t1, %rd5, %rd_t0; ld.global.u32 %r_seq, [%rd_t1];
    @!%p0 add.u32 %r_seq, %r_seq, %r_bi;
    add.u32 %r_seq, %r_seq, 1;             // seq_len = cur_pos + 1

    // Exact deterministic block-aligned split range [b0, b1)
    add.u32 %r2, %r_seq, 63; shr.u32 %r2, %r2, 6;              // total_blocks
    add.u32 %r3, %r2, %r_ns; sub.u32 %r3, %r3, 1; div.u32 %r3, %r3, %r_ns; // blks_per_split
    mul.lo.u32 %r_b0, %r_sp, %r3;
    add.u32 %r_b1, %r_b0, %r3; min.u32 %r_b1, %r_b1, %r2;

    mov.f32 %fm, 0fFF7FFFFF;
    mov.f32 %fl, 0.0;
    mov.f32 %fo0, 0.0; mov.f32 %fo1, 0.0; mov.f32 %fo2, 0.0; mov.f32 %fo3, 0.0;
    mov.f32 %fo4, 0.0; mov.f32 %fo5, 0.0; mov.f32 %fo6, 0.0; mov.f32 %fo7, 0.0;

    setp.ge.u32 %p1, %r_b0, %r_b1;
    @%p1 bra L_GQ2_STORE;

    // Active warps load Q[bi, q_h, lane*8 .. +7] * 0.0625 via 2x v4.f32
    @!%p_act bra L_GQ2_QDONE;
    mul.lo.u32 %r4, %r_bi, %r_nq; add.u32 %r4, %r4, %r_qh; shl.b32 %r4, %r4, 8;
    shl.b32 %r5, %r_l, 3; add.u32 %r4, %r4, %r5;
    cvt.u64.u32 %rd_t0, %r4; shl.b64 %rd_t0, %rd_t0, 2; add.u64 %rd_t0, %rd0, %rd_t0;
    ld.global.v4.f32 {%fq0, %fq1, %fq2, %fq3}, [%rd_t0];
    ld.global.v4.f32 {%fq4, %fq5, %fq6, %fq7}, [%rd_t0 + 16];
    mul.f32 %fq0, %fq0, 0f3D800000; mul.f32 %fq1, %fq1, 0f3D800000;
    mul.f32 %fq2, %fq2, 0f3D800000; mul.f32 %fq3, %fq3, 0f3D800000;
    mul.f32 %fq4, %fq4, 0f3D800000; mul.f32 %fq5, %fq5, 0f3D800000;
    mul.f32 %fq6, %fq6, 0f3D800000; mul.f32 %fq7, %fq7, 0f3D800000;
L_GQ2_QDONE:

    shl.b32 %r_st, %r_b0, 6;
    shl.b32 %r_et, %r_b1, 6; min.u32 %r_et, %r_et, %r_seq;
    sub.u32 %r_nc, %r_et, %r_st; add.u32 %r_nc, %r_nc, 15; shr.u32 %r_nc, %r_nc, 4;

    cvt.u64.u32 %rd_t0, %r_nkv;
    shl.b64 %rd_bb,  %rd_t0, 15;          // nkv * 64 * 256 * 2
    shl.b64 %rd_tb,  %rd_t0, 9;           // nkv * 256 * 2
    shl.b64 %rd_tb8, %rd_tb, 3;           // 8 * tok_bytes
    shl.b32 %r6, %r_kvh, 8; shl.b32 %r7, %r_l, 3; add.u32 %r6, %r6, %r7;
    cvt.u64.u32 %rd_t0, %r6; shl.b64 %rd_t0, %rd_t0, 1;
    add.u64 %rd_kb, %rd1, %rd_t0;
    add.u64 %rd_vb, %rd2, %rd_t0;

    mul.lo.u32 %r8, %r_sid, %r_mb; cvt.u64.u32 %rd_t0, %r8; shl.b64 %rd_t0, %rd_t0, 2;
    add.u64 %rd_bt, %rd3, %rd_t0;

    mov.u64 %rd_t0, s_kv;
    shl.b32 %r9, %r_w, 9; shl.b32 %r10, %r_l, 4; add.u32 %r9, %r9, %r10;
    cvt.u64.u32 %rd_t1, %r9; add.u64 %rd_sk0w, %rd_t0, %rd_t1;
    add.u64 %rd_sv0w, %rd_sk0w, 8192;
    add.u64 %rd_sk1w, %rd_sk0w, 16384;
    add.u64 %rd_sv1w, %rd_sk1w, 8192;

    cvt.u64.u32 %rd_t1, %r10; add.u64 %rd_sk0r, %rd_t0, %rd_t1;
    add.u64 %rd_sv0r, %rd_sk0r, 8192;
    add.u64 %rd_sk1r, %rd_sk0r, 16384;
    add.u64 %rd_sv1r, %rd_sk1r, 8192;

    // Prologue: load chunk 0 into stage 0
    mov.u32 %r_c, 0;
    shr.u32 %r_lb, %r_c, 2; add.u32 %r_lb, %r_b0, %r_lb;
    and.b32 %r_ib, %r_c, 3; shl.b32 %r_ib, %r_ib, 4;
    cvt.u64.u32 %rd_t0, %r_lb; shl.b64 %rd_t0, %rd_t0, 2; add.u64 %rd_t0, %rd_bt, %rd_t0;
    ld.global.u32 %r_pb, [%rd_t0];
    shl.b32 %r_tb, %r_c, 4; add.u32 %r_tb, %r_st, %r_tb;
    sub.u32 %r_cc, %r_et, %r_tb; min.u32 %r_cc, %r_cc, 16;
    setp.lt.u32 %p_t0, %r_w, %r_cc;
    add.u32 %r_w8, %r_w, 8; setp.lt.u32 %p_t1, %r_w8, %r_cc;
    cvt.u64.u32 %rd_t0, %r_pb; mul.lo.u64 %rd_t0, %rd_t0, %rd_bb;
    add.u32 %r_ib, %r_ib, %r_w; cvt.u64.u32 %rd_t1, %r_ib; mul.lo.u64 %rd_t1, %rd_t1, %rd_tb;
    add.u64 %rd_t0, %rd_t0, %rd_t1;
    add.u64 %rd_gk, %rd_kb, %rd_t0; add.u64 %rd_gv, %rd_vb, %rd_t0;
    @%p_t0 cp.async.cg.shared.global [%rd_sk0w +    0], [%rd_gk], 16;
    @%p_t0 cp.async.cg.shared.global [%rd_sv0w +    0], [%rd_gv], 16;
    add.u64 %rd_gk, %rd_gk, %rd_tb8; add.u64 %rd_gv, %rd_gv, %rd_tb8;
    @%p_t1 cp.async.cg.shared.global [%rd_sk0w + 4096], [%rd_gk], 16;
    @%p_t1 cp.async.cg.shared.global [%rd_sv0w + 4096], [%rd_gv], 16;
    cp.async.commit_group;
    cp.async.wait_group 0;
    bar.sync 0;

L_GQ2_LOOP:
    add.u32 %r_cn, %r_c, 1;
    setp.lt.u32 %p_hn, %r_cn, %r_nc;
    and.b32 %r11, %r_c, 1;
    setp.eq.u32 %p_s0, %r11, 0;
    @!%p_hn bra L_GQ2_COMP;
    selp.u64 %rd_dk, %rd_sk1w, %rd_sk0w, %p_s0;
    selp.u64 %rd_dv, %rd_sv1w, %rd_sv0w, %p_s0;
    shr.u32 %r_lb, %r_cn, 2; add.u32 %r_lb, %r_b0, %r_lb;
    and.b32 %r_ib, %r_cn, 3; shl.b32 %r_ib, %r_ib, 4;
    cvt.u64.u32 %rd_t0, %r_lb; shl.b64 %rd_t0, %rd_t0, 2; add.u64 %rd_t0, %rd_bt, %rd_t0;
    ld.global.u32 %r_pb, [%rd_t0];
    shl.b32 %r_tb, %r_cn, 4; add.u32 %r_tb, %r_st, %r_tb;
    sub.u32 %r_cc, %r_et, %r_tb; min.u32 %r_cc, %r_cc, 16;
    setp.lt.u32 %p_t0, %r_w, %r_cc;
    add.u32 %r_w8, %r_w, 8; setp.lt.u32 %p_t1, %r_w8, %r_cc;
    cvt.u64.u32 %rd_t0, %r_pb; mul.lo.u64 %rd_t0, %rd_t0, %rd_bb;
    add.u32 %r_ib, %r_ib, %r_w; cvt.u64.u32 %rd_t1, %r_ib; mul.lo.u64 %rd_t1, %rd_t1, %rd_tb;
    add.u64 %rd_t0, %rd_t0, %rd_t1;
    add.u64 %rd_gk, %rd_kb, %rd_t0; add.u64 %rd_gv, %rd_vb, %rd_t0;
    @%p_t0 cp.async.cg.shared.global [%rd_dk +    0], [%rd_gk], 16;
    @%p_t0 cp.async.cg.shared.global [%rd_dv +    0], [%rd_gv], 16;
    add.u64 %rd_gk, %rd_gk, %rd_tb8; add.u64 %rd_gv, %rd_gv, %rd_tb8;
    @%p_t1 cp.async.cg.shared.global [%rd_dk + 4096], [%rd_gk], 16;
    @%p_t1 cp.async.cg.shared.global [%rd_dv + 4096], [%rd_gv], 16;
    cp.async.commit_group;

L_GQ2_COMP:
    @!%p_act bra L_GQ2_SYNC;
    selp.u64 %rd_sk, %rd_sk0r, %rd_sk1r, %p_s0;
    selp.u64 %rd_sv, %rd_sv0r, %rd_sv1r, %p_s0;
    shl.b32 %r12, %r_c, 4; add.u32 %r12, %r_st, %r12;
    sub.u32 %r_cnt, %r_et, %r12; min.u32 %r_cnt, %r_cnt, 16;
    setp.eq.u32 %p2, %r_cnt, 16;
    @!%p2 bra L_GQ2_TAIL;

    // Fast path: 16 full tokens unrolled, 1 single O rescale!
    mov.f32 %fm_t, 0fFF7FFFFF;
    ld.shared.v4.b32 {%rk0, %rk1, %rk2, %rk3}, [%rd_sk +    0];
    shl.b32 %rt, %rk0, 16; mov.b32 %fk, %rt; mul.f32 %fd, %fq0, %fk;
    and.b32 %rt, %rk0, 0xFFFF0000; mov.b32 %fk, %rt; fma.rn.f32 %fd, %fq1, %fk, %fd;
    shl.b32 %rt, %rk1, 16; mov.b32 %fk, %rt; fma.rn.f32 %fd, %fq2, %fk, %fd;
    and.b32 %rt, %rk1, 0xFFFF0000; mov.b32 %fk, %rt; fma.rn.f32 %fd, %fq3, %fk, %fd;
    shl.b32 %rt, %rk2, 16; mov.b32 %fk, %rt; fma.rn.f32 %fd, %fq4, %fk, %fd;
    and.b32 %rt, %rk2, 0xFFFF0000; mov.b32 %fk, %rt; fma.rn.f32 %fd, %fq5, %fk, %fd;
    shl.b32 %rt, %rk3, 16; mov.b32 %fk, %rt; fma.rn.f32 %fd, %fq6, %fk, %fd;
    and.b32 %rt, %rk3, 0xFFFF0000; mov.b32 %fk, %rt; fma.rn.f32 %fd, %fq7, %fk, %fd;
    shfl.sync.bfly.b32 %ft, %fd, 16, 0x1f, 0xffffffff; add.f32 %fd, %fd, %ft;
    shfl.sync.bfly.b32 %ft, %fd,  8, 0x1f, 0xffffffff; add.f32 %fd, %fd, %ft;
    shfl.sync.bfly.b32 %ft, %fd,  4, 0x1f, 0xffffffff; add.f32 %fd, %fd, %ft;
    shfl.sync.bfly.b32 %ft, %fd,  2, 0x1f, 0xffffffff; add.f32 %fd, %fd, %ft;
    shfl.sync.bfly.b32 %ft, %fd,  1, 0x1f, 0xffffffff; add.f32 %fs0, %fd, %ft;
    max.f32 %fm_t, %fm_t, %fs0;
    ld.shared.v4.b32 {%rk0, %rk1, %rk2, %rk3}, [%rd_sk +  512];
    shl.b32 %rt, %rk0, 16; mov.b32 %fk, %rt; mul.f32 %fd, %fq0, %fk;
    and.b32 %rt, %rk0, 0xFFFF0000; mov.b32 %fk, %rt; fma.rn.f32 %fd, %fq1, %fk, %fd;
    shl.b32 %rt, %rk1, 16; mov.b32 %fk, %rt; fma.rn.f32 %fd, %fq2, %fk, %fd;
    and.b32 %rt, %rk1, 0xFFFF0000; mov.b32 %fk, %rt; fma.rn.f32 %fd, %fq3, %fk, %fd;
    shl.b32 %rt, %rk2, 16; mov.b32 %fk, %rt; fma.rn.f32 %fd, %fq4, %fk, %fd;
    and.b32 %rt, %rk2, 0xFFFF0000; mov.b32 %fk, %rt; fma.rn.f32 %fd, %fq5, %fk, %fd;
    shl.b32 %rt, %rk3, 16; mov.b32 %fk, %rt; fma.rn.f32 %fd, %fq6, %fk, %fd;
    and.b32 %rt, %rk3, 0xFFFF0000; mov.b32 %fk, %rt; fma.rn.f32 %fd, %fq7, %fk, %fd;
    shfl.sync.bfly.b32 %ft, %fd, 16, 0x1f, 0xffffffff; add.f32 %fd, %fd, %ft;
    shfl.sync.bfly.b32 %ft, %fd,  8, 0x1f, 0xffffffff; add.f32 %fd, %fd, %ft;
    shfl.sync.bfly.b32 %ft, %fd,  4, 0x1f, 0xffffffff; add.f32 %fd, %fd, %ft;
    shfl.sync.bfly.b32 %ft, %fd,  2, 0x1f, 0xffffffff; add.f32 %fd, %fd, %ft;
    shfl.sync.bfly.b32 %ft, %fd,  1, 0x1f, 0xffffffff; add.f32 %fs1, %fd, %ft;
    max.f32 %fm_t, %fm_t, %fs1;
    ld.shared.v4.b32 {%rk0, %rk1, %rk2, %rk3}, [%rd_sk + 1024];
    shl.b32 %rt, %rk0, 16; mov.b32 %fk, %rt; mul.f32 %fd, %fq0, %fk;
    and.b32 %rt, %rk0, 0xFFFF0000; mov.b32 %fk, %rt; fma.rn.f32 %fd, %fq1, %fk, %fd;
    shl.b32 %rt, %rk1, 16; mov.b32 %fk, %rt; fma.rn.f32 %fd, %fq2, %fk, %fd;
    and.b32 %rt, %rk1, 0xFFFF0000; mov.b32 %fk, %rt; fma.rn.f32 %fd, %fq3, %fk, %fd;
    shl.b32 %rt, %rk2, 16; mov.b32 %fk, %rt; fma.rn.f32 %fd, %fq4, %fk, %fd;
    and.b32 %rt, %rk2, 0xFFFF0000; mov.b32 %fk, %rt; fma.rn.f32 %fd, %fq5, %fk, %fd;
    shl.b32 %rt, %rk3, 16; mov.b32 %fk, %rt; fma.rn.f32 %fd, %fq6, %fk, %fd;
    and.b32 %rt, %rk3, 0xFFFF0000; mov.b32 %fk, %rt; fma.rn.f32 %fd, %fq7, %fk, %fd;
    shfl.sync.bfly.b32 %ft, %fd, 16, 0x1f, 0xffffffff; add.f32 %fd, %fd, %ft;
    shfl.sync.bfly.b32 %ft, %fd,  8, 0x1f, 0xffffffff; add.f32 %fd, %fd, %ft;
    shfl.sync.bfly.b32 %ft, %fd,  4, 0x1f, 0xffffffff; add.f32 %fd, %fd, %ft;
    shfl.sync.bfly.b32 %ft, %fd,  2, 0x1f, 0xffffffff; add.f32 %fd, %fd, %ft;
    shfl.sync.bfly.b32 %ft, %fd,  1, 0x1f, 0xffffffff; add.f32 %fs2, %fd, %ft;
    max.f32 %fm_t, %fm_t, %fs2;
    ld.shared.v4.b32 {%rk0, %rk1, %rk2, %rk3}, [%rd_sk + 1536];
    shl.b32 %rt, %rk0, 16; mov.b32 %fk, %rt; mul.f32 %fd, %fq0, %fk;
    and.b32 %rt, %rk0, 0xFFFF0000; mov.b32 %fk, %rt; fma.rn.f32 %fd, %fq1, %fk, %fd;
    shl.b32 %rt, %rk1, 16; mov.b32 %fk, %rt; fma.rn.f32 %fd, %fq2, %fk, %fd;
    and.b32 %rt, %rk1, 0xFFFF0000; mov.b32 %fk, %rt; fma.rn.f32 %fd, %fq3, %fk, %fd;
    shl.b32 %rt, %rk2, 16; mov.b32 %fk, %rt; fma.rn.f32 %fd, %fq4, %fk, %fd;
    and.b32 %rt, %rk2, 0xFFFF0000; mov.b32 %fk, %rt; fma.rn.f32 %fd, %fq5, %fk, %fd;
    shl.b32 %rt, %rk3, 16; mov.b32 %fk, %rt; fma.rn.f32 %fd, %fq6, %fk, %fd;
    and.b32 %rt, %rk3, 0xFFFF0000; mov.b32 %fk, %rt; fma.rn.f32 %fd, %fq7, %fk, %fd;
    shfl.sync.bfly.b32 %ft, %fd, 16, 0x1f, 0xffffffff; add.f32 %fd, %fd, %ft;
    shfl.sync.bfly.b32 %ft, %fd,  8, 0x1f, 0xffffffff; add.f32 %fd, %fd, %ft;
    shfl.sync.bfly.b32 %ft, %fd,  4, 0x1f, 0xffffffff; add.f32 %fd, %fd, %ft;
    shfl.sync.bfly.b32 %ft, %fd,  2, 0x1f, 0xffffffff; add.f32 %fd, %fd, %ft;
    shfl.sync.bfly.b32 %ft, %fd,  1, 0x1f, 0xffffffff; add.f32 %fs3, %fd, %ft;
    max.f32 %fm_t, %fm_t, %fs3;
    ld.shared.v4.b32 {%rk0, %rk1, %rk2, %rk3}, [%rd_sk + 2048];
    shl.b32 %rt, %rk0, 16; mov.b32 %fk, %rt; mul.f32 %fd, %fq0, %fk;
    and.b32 %rt, %rk0, 0xFFFF0000; mov.b32 %fk, %rt; fma.rn.f32 %fd, %fq1, %fk, %fd;
    shl.b32 %rt, %rk1, 16; mov.b32 %fk, %rt; fma.rn.f32 %fd, %fq2, %fk, %fd;
    and.b32 %rt, %rk1, 0xFFFF0000; mov.b32 %fk, %rt; fma.rn.f32 %fd, %fq3, %fk, %fd;
    shl.b32 %rt, %rk2, 16; mov.b32 %fk, %rt; fma.rn.f32 %fd, %fq4, %fk, %fd;
    and.b32 %rt, %rk2, 0xFFFF0000; mov.b32 %fk, %rt; fma.rn.f32 %fd, %fq5, %fk, %fd;
    shl.b32 %rt, %rk3, 16; mov.b32 %fk, %rt; fma.rn.f32 %fd, %fq6, %fk, %fd;
    and.b32 %rt, %rk3, 0xFFFF0000; mov.b32 %fk, %rt; fma.rn.f32 %fd, %fq7, %fk, %fd;
    shfl.sync.bfly.b32 %ft, %fd, 16, 0x1f, 0xffffffff; add.f32 %fd, %fd, %ft;
    shfl.sync.bfly.b32 %ft, %fd,  8, 0x1f, 0xffffffff; add.f32 %fd, %fd, %ft;
    shfl.sync.bfly.b32 %ft, %fd,  4, 0x1f, 0xffffffff; add.f32 %fd, %fd, %ft;
    shfl.sync.bfly.b32 %ft, %fd,  2, 0x1f, 0xffffffff; add.f32 %fd, %fd, %ft;
    shfl.sync.bfly.b32 %ft, %fd,  1, 0x1f, 0xffffffff; add.f32 %fs4, %fd, %ft;
    max.f32 %fm_t, %fm_t, %fs4;
    ld.shared.v4.b32 {%rk0, %rk1, %rk2, %rk3}, [%rd_sk + 2560];
    shl.b32 %rt, %rk0, 16; mov.b32 %fk, %rt; mul.f32 %fd, %fq0, %fk;
    and.b32 %rt, %rk0, 0xFFFF0000; mov.b32 %fk, %rt; fma.rn.f32 %fd, %fq1, %fk, %fd;
    shl.b32 %rt, %rk1, 16; mov.b32 %fk, %rt; fma.rn.f32 %fd, %fq2, %fk, %fd;
    and.b32 %rt, %rk1, 0xFFFF0000; mov.b32 %fk, %rt; fma.rn.f32 %fd, %fq3, %fk, %fd;
    shl.b32 %rt, %rk2, 16; mov.b32 %fk, %rt; fma.rn.f32 %fd, %fq4, %fk, %fd;
    and.b32 %rt, %rk2, 0xFFFF0000; mov.b32 %fk, %rt; fma.rn.f32 %fd, %fq5, %fk, %fd;
    shl.b32 %rt, %rk3, 16; mov.b32 %fk, %rt; fma.rn.f32 %fd, %fq6, %fk, %fd;
    and.b32 %rt, %rk3, 0xFFFF0000; mov.b32 %fk, %rt; fma.rn.f32 %fd, %fq7, %fk, %fd;
    shfl.sync.bfly.b32 %ft, %fd, 16, 0x1f, 0xffffffff; add.f32 %fd, %fd, %ft;
    shfl.sync.bfly.b32 %ft, %fd,  8, 0x1f, 0xffffffff; add.f32 %fd, %fd, %ft;
    shfl.sync.bfly.b32 %ft, %fd,  4, 0x1f, 0xffffffff; add.f32 %fd, %fd, %ft;
    shfl.sync.bfly.b32 %ft, %fd,  2, 0x1f, 0xffffffff; add.f32 %fd, %fd, %ft;
    shfl.sync.bfly.b32 %ft, %fd,  1, 0x1f, 0xffffffff; add.f32 %fs5, %fd, %ft;
    max.f32 %fm_t, %fm_t, %fs5;
    ld.shared.v4.b32 {%rk0, %rk1, %rk2, %rk3}, [%rd_sk + 3072];
    shl.b32 %rt, %rk0, 16; mov.b32 %fk, %rt; mul.f32 %fd, %fq0, %fk;
    and.b32 %rt, %rk0, 0xFFFF0000; mov.b32 %fk, %rt; fma.rn.f32 %fd, %fq1, %fk, %fd;
    shl.b32 %rt, %rk1, 16; mov.b32 %fk, %rt; fma.rn.f32 %fd, %fq2, %fk, %fd;
    and.b32 %rt, %rk1, 0xFFFF0000; mov.b32 %fk, %rt; fma.rn.f32 %fd, %fq3, %fk, %fd;
    shl.b32 %rt, %rk2, 16; mov.b32 %fk, %rt; fma.rn.f32 %fd, %fq4, %fk, %fd;
    and.b32 %rt, %rk2, 0xFFFF0000; mov.b32 %fk, %rt; fma.rn.f32 %fd, %fq5, %fk, %fd;
    shl.b32 %rt, %rk3, 16; mov.b32 %fk, %rt; fma.rn.f32 %fd, %fq6, %fk, %fd;
    and.b32 %rt, %rk3, 0xFFFF0000; mov.b32 %fk, %rt; fma.rn.f32 %fd, %fq7, %fk, %fd;
    shfl.sync.bfly.b32 %ft, %fd, 16, 0x1f, 0xffffffff; add.f32 %fd, %fd, %ft;
    shfl.sync.bfly.b32 %ft, %fd,  8, 0x1f, 0xffffffff; add.f32 %fd, %fd, %ft;
    shfl.sync.bfly.b32 %ft, %fd,  4, 0x1f, 0xffffffff; add.f32 %fd, %fd, %ft;
    shfl.sync.bfly.b32 %ft, %fd,  2, 0x1f, 0xffffffff; add.f32 %fd, %fd, %ft;
    shfl.sync.bfly.b32 %ft, %fd,  1, 0x1f, 0xffffffff; add.f32 %fs6, %fd, %ft;
    max.f32 %fm_t, %fm_t, %fs6;
    ld.shared.v4.b32 {%rk0, %rk1, %rk2, %rk3}, [%rd_sk + 3584];
    shl.b32 %rt, %rk0, 16; mov.b32 %fk, %rt; mul.f32 %fd, %fq0, %fk;
    and.b32 %rt, %rk0, 0xFFFF0000; mov.b32 %fk, %rt; fma.rn.f32 %fd, %fq1, %fk, %fd;
    shl.b32 %rt, %rk1, 16; mov.b32 %fk, %rt; fma.rn.f32 %fd, %fq2, %fk, %fd;
    and.b32 %rt, %rk1, 0xFFFF0000; mov.b32 %fk, %rt; fma.rn.f32 %fd, %fq3, %fk, %fd;
    shl.b32 %rt, %rk2, 16; mov.b32 %fk, %rt; fma.rn.f32 %fd, %fq4, %fk, %fd;
    and.b32 %rt, %rk2, 0xFFFF0000; mov.b32 %fk, %rt; fma.rn.f32 %fd, %fq5, %fk, %fd;
    shl.b32 %rt, %rk3, 16; mov.b32 %fk, %rt; fma.rn.f32 %fd, %fq6, %fk, %fd;
    and.b32 %rt, %rk3, 0xFFFF0000; mov.b32 %fk, %rt; fma.rn.f32 %fd, %fq7, %fk, %fd;
    shfl.sync.bfly.b32 %ft, %fd, 16, 0x1f, 0xffffffff; add.f32 %fd, %fd, %ft;
    shfl.sync.bfly.b32 %ft, %fd,  8, 0x1f, 0xffffffff; add.f32 %fd, %fd, %ft;
    shfl.sync.bfly.b32 %ft, %fd,  4, 0x1f, 0xffffffff; add.f32 %fd, %fd, %ft;
    shfl.sync.bfly.b32 %ft, %fd,  2, 0x1f, 0xffffffff; add.f32 %fd, %fd, %ft;
    shfl.sync.bfly.b32 %ft, %fd,  1, 0x1f, 0xffffffff; add.f32 %fs7, %fd, %ft;
    max.f32 %fm_t, %fm_t, %fs7;
    ld.shared.v4.b32 {%rk0, %rk1, %rk2, %rk3}, [%rd_sk + 4096];
    shl.b32 %rt, %rk0, 16; mov.b32 %fk, %rt; mul.f32 %fd, %fq0, %fk;
    and.b32 %rt, %rk0, 0xFFFF0000; mov.b32 %fk, %rt; fma.rn.f32 %fd, %fq1, %fk, %fd;
    shl.b32 %rt, %rk1, 16; mov.b32 %fk, %rt; fma.rn.f32 %fd, %fq2, %fk, %fd;
    and.b32 %rt, %rk1, 0xFFFF0000; mov.b32 %fk, %rt; fma.rn.f32 %fd, %fq3, %fk, %fd;
    shl.b32 %rt, %rk2, 16; mov.b32 %fk, %rt; fma.rn.f32 %fd, %fq4, %fk, %fd;
    and.b32 %rt, %rk2, 0xFFFF0000; mov.b32 %fk, %rt; fma.rn.f32 %fd, %fq5, %fk, %fd;
    shl.b32 %rt, %rk3, 16; mov.b32 %fk, %rt; fma.rn.f32 %fd, %fq6, %fk, %fd;
    and.b32 %rt, %rk3, 0xFFFF0000; mov.b32 %fk, %rt; fma.rn.f32 %fd, %fq7, %fk, %fd;
    shfl.sync.bfly.b32 %ft, %fd, 16, 0x1f, 0xffffffff; add.f32 %fd, %fd, %ft;
    shfl.sync.bfly.b32 %ft, %fd,  8, 0x1f, 0xffffffff; add.f32 %fd, %fd, %ft;
    shfl.sync.bfly.b32 %ft, %fd,  4, 0x1f, 0xffffffff; add.f32 %fd, %fd, %ft;
    shfl.sync.bfly.b32 %ft, %fd,  2, 0x1f, 0xffffffff; add.f32 %fd, %fd, %ft;
    shfl.sync.bfly.b32 %ft, %fd,  1, 0x1f, 0xffffffff; add.f32 %fs8, %fd, %ft;
    max.f32 %fm_t, %fm_t, %fs8;
    ld.shared.v4.b32 {%rk0, %rk1, %rk2, %rk3}, [%rd_sk + 4608];
    shl.b32 %rt, %rk0, 16; mov.b32 %fk, %rt; mul.f32 %fd, %fq0, %fk;
    and.b32 %rt, %rk0, 0xFFFF0000; mov.b32 %fk, %rt; fma.rn.f32 %fd, %fq1, %fk, %fd;
    shl.b32 %rt, %rk1, 16; mov.b32 %fk, %rt; fma.rn.f32 %fd, %fq2, %fk, %fd;
    and.b32 %rt, %rk1, 0xFFFF0000; mov.b32 %fk, %rt; fma.rn.f32 %fd, %fq3, %fk, %fd;
    shl.b32 %rt, %rk2, 16; mov.b32 %fk, %rt; fma.rn.f32 %fd, %fq4, %fk, %fd;
    and.b32 %rt, %rk2, 0xFFFF0000; mov.b32 %fk, %rt; fma.rn.f32 %fd, %fq5, %fk, %fd;
    shl.b32 %rt, %rk3, 16; mov.b32 %fk, %rt; fma.rn.f32 %fd, %fq6, %fk, %fd;
    and.b32 %rt, %rk3, 0xFFFF0000; mov.b32 %fk, %rt; fma.rn.f32 %fd, %fq7, %fk, %fd;
    shfl.sync.bfly.b32 %ft, %fd, 16, 0x1f, 0xffffffff; add.f32 %fd, %fd, %ft;
    shfl.sync.bfly.b32 %ft, %fd,  8, 0x1f, 0xffffffff; add.f32 %fd, %fd, %ft;
    shfl.sync.bfly.b32 %ft, %fd,  4, 0x1f, 0xffffffff; add.f32 %fd, %fd, %ft;
    shfl.sync.bfly.b32 %ft, %fd,  2, 0x1f, 0xffffffff; add.f32 %fd, %fd, %ft;
    shfl.sync.bfly.b32 %ft, %fd,  1, 0x1f, 0xffffffff; add.f32 %fs9, %fd, %ft;
    max.f32 %fm_t, %fm_t, %fs9;
    ld.shared.v4.b32 {%rk0, %rk1, %rk2, %rk3}, [%rd_sk + 5120];
    shl.b32 %rt, %rk0, 16; mov.b32 %fk, %rt; mul.f32 %fd, %fq0, %fk;
    and.b32 %rt, %rk0, 0xFFFF0000; mov.b32 %fk, %rt; fma.rn.f32 %fd, %fq1, %fk, %fd;
    shl.b32 %rt, %rk1, 16; mov.b32 %fk, %rt; fma.rn.f32 %fd, %fq2, %fk, %fd;
    and.b32 %rt, %rk1, 0xFFFF0000; mov.b32 %fk, %rt; fma.rn.f32 %fd, %fq3, %fk, %fd;
    shl.b32 %rt, %rk2, 16; mov.b32 %fk, %rt; fma.rn.f32 %fd, %fq4, %fk, %fd;
    and.b32 %rt, %rk2, 0xFFFF0000; mov.b32 %fk, %rt; fma.rn.f32 %fd, %fq5, %fk, %fd;
    shl.b32 %rt, %rk3, 16; mov.b32 %fk, %rt; fma.rn.f32 %fd, %fq6, %fk, %fd;
    and.b32 %rt, %rk3, 0xFFFF0000; mov.b32 %fk, %rt; fma.rn.f32 %fd, %fq7, %fk, %fd;
    shfl.sync.bfly.b32 %ft, %fd, 16, 0x1f, 0xffffffff; add.f32 %fd, %fd, %ft;
    shfl.sync.bfly.b32 %ft, %fd,  8, 0x1f, 0xffffffff; add.f32 %fd, %fd, %ft;
    shfl.sync.bfly.b32 %ft, %fd,  4, 0x1f, 0xffffffff; add.f32 %fd, %fd, %ft;
    shfl.sync.bfly.b32 %ft, %fd,  2, 0x1f, 0xffffffff; add.f32 %fd, %fd, %ft;
    shfl.sync.bfly.b32 %ft, %fd,  1, 0x1f, 0xffffffff; add.f32 %fs10, %fd, %ft;
    max.f32 %fm_t, %fm_t, %fs10;
    ld.shared.v4.b32 {%rk0, %rk1, %rk2, %rk3}, [%rd_sk + 5632];
    shl.b32 %rt, %rk0, 16; mov.b32 %fk, %rt; mul.f32 %fd, %fq0, %fk;
    and.b32 %rt, %rk0, 0xFFFF0000; mov.b32 %fk, %rt; fma.rn.f32 %fd, %fq1, %fk, %fd;
    shl.b32 %rt, %rk1, 16; mov.b32 %fk, %rt; fma.rn.f32 %fd, %fq2, %fk, %fd;
    and.b32 %rt, %rk1, 0xFFFF0000; mov.b32 %fk, %rt; fma.rn.f32 %fd, %fq3, %fk, %fd;
    shl.b32 %rt, %rk2, 16; mov.b32 %fk, %rt; fma.rn.f32 %fd, %fq4, %fk, %fd;
    and.b32 %rt, %rk2, 0xFFFF0000; mov.b32 %fk, %rt; fma.rn.f32 %fd, %fq5, %fk, %fd;
    shl.b32 %rt, %rk3, 16; mov.b32 %fk, %rt; fma.rn.f32 %fd, %fq6, %fk, %fd;
    and.b32 %rt, %rk3, 0xFFFF0000; mov.b32 %fk, %rt; fma.rn.f32 %fd, %fq7, %fk, %fd;
    shfl.sync.bfly.b32 %ft, %fd, 16, 0x1f, 0xffffffff; add.f32 %fd, %fd, %ft;
    shfl.sync.bfly.b32 %ft, %fd,  8, 0x1f, 0xffffffff; add.f32 %fd, %fd, %ft;
    shfl.sync.bfly.b32 %ft, %fd,  4, 0x1f, 0xffffffff; add.f32 %fd, %fd, %ft;
    shfl.sync.bfly.b32 %ft, %fd,  2, 0x1f, 0xffffffff; add.f32 %fd, %fd, %ft;
    shfl.sync.bfly.b32 %ft, %fd,  1, 0x1f, 0xffffffff; add.f32 %fs11, %fd, %ft;
    max.f32 %fm_t, %fm_t, %fs11;
    ld.shared.v4.b32 {%rk0, %rk1, %rk2, %rk3}, [%rd_sk + 6144];
    shl.b32 %rt, %rk0, 16; mov.b32 %fk, %rt; mul.f32 %fd, %fq0, %fk;
    and.b32 %rt, %rk0, 0xFFFF0000; mov.b32 %fk, %rt; fma.rn.f32 %fd, %fq1, %fk, %fd;
    shl.b32 %rt, %rk1, 16; mov.b32 %fk, %rt; fma.rn.f32 %fd, %fq2, %fk, %fd;
    and.b32 %rt, %rk1, 0xFFFF0000; mov.b32 %fk, %rt; fma.rn.f32 %fd, %fq3, %fk, %fd;
    shl.b32 %rt, %rk2, 16; mov.b32 %fk, %rt; fma.rn.f32 %fd, %fq4, %fk, %fd;
    and.b32 %rt, %rk2, 0xFFFF0000; mov.b32 %fk, %rt; fma.rn.f32 %fd, %fq5, %fk, %fd;
    shl.b32 %rt, %rk3, 16; mov.b32 %fk, %rt; fma.rn.f32 %fd, %fq6, %fk, %fd;
    and.b32 %rt, %rk3, 0xFFFF0000; mov.b32 %fk, %rt; fma.rn.f32 %fd, %fq7, %fk, %fd;
    shfl.sync.bfly.b32 %ft, %fd, 16, 0x1f, 0xffffffff; add.f32 %fd, %fd, %ft;
    shfl.sync.bfly.b32 %ft, %fd,  8, 0x1f, 0xffffffff; add.f32 %fd, %fd, %ft;
    shfl.sync.bfly.b32 %ft, %fd,  4, 0x1f, 0xffffffff; add.f32 %fd, %fd, %ft;
    shfl.sync.bfly.b32 %ft, %fd,  2, 0x1f, 0xffffffff; add.f32 %fd, %fd, %ft;
    shfl.sync.bfly.b32 %ft, %fd,  1, 0x1f, 0xffffffff; add.f32 %fs12, %fd, %ft;
    max.f32 %fm_t, %fm_t, %fs12;
    ld.shared.v4.b32 {%rk0, %rk1, %rk2, %rk3}, [%rd_sk + 6656];
    shl.b32 %rt, %rk0, 16; mov.b32 %fk, %rt; mul.f32 %fd, %fq0, %fk;
    and.b32 %rt, %rk0, 0xFFFF0000; mov.b32 %fk, %rt; fma.rn.f32 %fd, %fq1, %fk, %fd;
    shl.b32 %rt, %rk1, 16; mov.b32 %fk, %rt; fma.rn.f32 %fd, %fq2, %fk, %fd;
    and.b32 %rt, %rk1, 0xFFFF0000; mov.b32 %fk, %rt; fma.rn.f32 %fd, %fq3, %fk, %fd;
    shl.b32 %rt, %rk2, 16; mov.b32 %fk, %rt; fma.rn.f32 %fd, %fq4, %fk, %fd;
    and.b32 %rt, %rk2, 0xFFFF0000; mov.b32 %fk, %rt; fma.rn.f32 %fd, %fq5, %fk, %fd;
    shl.b32 %rt, %rk3, 16; mov.b32 %fk, %rt; fma.rn.f32 %fd, %fq6, %fk, %fd;
    and.b32 %rt, %rk3, 0xFFFF0000; mov.b32 %fk, %rt; fma.rn.f32 %fd, %fq7, %fk, %fd;
    shfl.sync.bfly.b32 %ft, %fd, 16, 0x1f, 0xffffffff; add.f32 %fd, %fd, %ft;
    shfl.sync.bfly.b32 %ft, %fd,  8, 0x1f, 0xffffffff; add.f32 %fd, %fd, %ft;
    shfl.sync.bfly.b32 %ft, %fd,  4, 0x1f, 0xffffffff; add.f32 %fd, %fd, %ft;
    shfl.sync.bfly.b32 %ft, %fd,  2, 0x1f, 0xffffffff; add.f32 %fd, %fd, %ft;
    shfl.sync.bfly.b32 %ft, %fd,  1, 0x1f, 0xffffffff; add.f32 %fs13, %fd, %ft;
    max.f32 %fm_t, %fm_t, %fs13;
    ld.shared.v4.b32 {%rk0, %rk1, %rk2, %rk3}, [%rd_sk + 7168];
    shl.b32 %rt, %rk0, 16; mov.b32 %fk, %rt; mul.f32 %fd, %fq0, %fk;
    and.b32 %rt, %rk0, 0xFFFF0000; mov.b32 %fk, %rt; fma.rn.f32 %fd, %fq1, %fk, %fd;
    shl.b32 %rt, %rk1, 16; mov.b32 %fk, %rt; fma.rn.f32 %fd, %fq2, %fk, %fd;
    and.b32 %rt, %rk1, 0xFFFF0000; mov.b32 %fk, %rt; fma.rn.f32 %fd, %fq3, %fk, %fd;
    shl.b32 %rt, %rk2, 16; mov.b32 %fk, %rt; fma.rn.f32 %fd, %fq4, %fk, %fd;
    and.b32 %rt, %rk2, 0xFFFF0000; mov.b32 %fk, %rt; fma.rn.f32 %fd, %fq5, %fk, %fd;
    shl.b32 %rt, %rk3, 16; mov.b32 %fk, %rt; fma.rn.f32 %fd, %fq6, %fk, %fd;
    and.b32 %rt, %rk3, 0xFFFF0000; mov.b32 %fk, %rt; fma.rn.f32 %fd, %fq7, %fk, %fd;
    shfl.sync.bfly.b32 %ft, %fd, 16, 0x1f, 0xffffffff; add.f32 %fd, %fd, %ft;
    shfl.sync.bfly.b32 %ft, %fd,  8, 0x1f, 0xffffffff; add.f32 %fd, %fd, %ft;
    shfl.sync.bfly.b32 %ft, %fd,  4, 0x1f, 0xffffffff; add.f32 %fd, %fd, %ft;
    shfl.sync.bfly.b32 %ft, %fd,  2, 0x1f, 0xffffffff; add.f32 %fd, %fd, %ft;
    shfl.sync.bfly.b32 %ft, %fd,  1, 0x1f, 0xffffffff; add.f32 %fs14, %fd, %ft;
    max.f32 %fm_t, %fm_t, %fs14;
    ld.shared.v4.b32 {%rk0, %rk1, %rk2, %rk3}, [%rd_sk + 7680];
    shl.b32 %rt, %rk0, 16; mov.b32 %fk, %rt; mul.f32 %fd, %fq0, %fk;
    and.b32 %rt, %rk0, 0xFFFF0000; mov.b32 %fk, %rt; fma.rn.f32 %fd, %fq1, %fk, %fd;
    shl.b32 %rt, %rk1, 16; mov.b32 %fk, %rt; fma.rn.f32 %fd, %fq2, %fk, %fd;
    and.b32 %rt, %rk1, 0xFFFF0000; mov.b32 %fk, %rt; fma.rn.f32 %fd, %fq3, %fk, %fd;
    shl.b32 %rt, %rk2, 16; mov.b32 %fk, %rt; fma.rn.f32 %fd, %fq4, %fk, %fd;
    and.b32 %rt, %rk2, 0xFFFF0000; mov.b32 %fk, %rt; fma.rn.f32 %fd, %fq5, %fk, %fd;
    shl.b32 %rt, %rk3, 16; mov.b32 %fk, %rt; fma.rn.f32 %fd, %fq6, %fk, %fd;
    and.b32 %rt, %rk3, 0xFFFF0000; mov.b32 %fk, %rt; fma.rn.f32 %fd, %fq7, %fk, %fd;
    shfl.sync.bfly.b32 %ft, %fd, 16, 0x1f, 0xffffffff; add.f32 %fd, %fd, %ft;
    shfl.sync.bfly.b32 %ft, %fd,  8, 0x1f, 0xffffffff; add.f32 %fd, %fd, %ft;
    shfl.sync.bfly.b32 %ft, %fd,  4, 0x1f, 0xffffffff; add.f32 %fd, %fd, %ft;
    shfl.sync.bfly.b32 %ft, %fd,  2, 0x1f, 0xffffffff; add.f32 %fd, %fd, %ft;
    shfl.sync.bfly.b32 %ft, %fd,  1, 0x1f, 0xffffffff; add.f32 %fs15, %fd, %ft;
    max.f32 %fm_t, %fm_t, %fs15;
    max.f32 %fm_n, %fm, %fm_t;
    sub.f32 %fa, %fm, %fm_n; mul.f32 %fa, %fa, 0f3FB8AA3B; ex2.approx.f32 %fa, %fa;
    mul.f32 %fo0, %fo0, %fa; mul.f32 %fo1, %fo1, %fa; mul.f32 %fo2, %fo2, %fa; mul.f32 %fo3, %fo3, %fa;
    mul.f32 %fo4, %fo4, %fa; mul.f32 %fo5, %fo5, %fa; mul.f32 %fo6, %fo6, %fa; mul.f32 %fo7, %fo7, %fa;
    mul.f32 %fl, %fl, %fa;
    mov.f32 %fm, %fm_n;
    sub.f32 %fp, %fs0, %fm; mul.f32 %fp, %fp, 0f3FB8AA3B; ex2.approx.f32 %fp, %fp;
    add.f32 %fl, %fl, %fp;
    ld.shared.v4.b32 {%rk0, %rk1, %rk2, %rk3}, [%rd_sv +    0];
    shl.b32 %rt, %rk0, 16; mov.b32 %fk, %rt; fma.rn.f32 %fo0, %fp, %fk, %fo0;
    and.b32 %rt, %rk0, 0xFFFF0000; mov.b32 %fk, %rt; fma.rn.f32 %fo1, %fp, %fk, %fo1;
    shl.b32 %rt, %rk1, 16; mov.b32 %fk, %rt; fma.rn.f32 %fo2, %fp, %fk, %fo2;
    and.b32 %rt, %rk1, 0xFFFF0000; mov.b32 %fk, %rt; fma.rn.f32 %fo3, %fp, %fk, %fo3;
    shl.b32 %rt, %rk2, 16; mov.b32 %fk, %rt; fma.rn.f32 %fo4, %fp, %fk, %fo4;
    and.b32 %rt, %rk2, 0xFFFF0000; mov.b32 %fk, %rt; fma.rn.f32 %fo5, %fp, %fk, %fo5;
    shl.b32 %rt, %rk3, 16; mov.b32 %fk, %rt; fma.rn.f32 %fo6, %fp, %fk, %fo6;
    and.b32 %rt, %rk3, 0xFFFF0000; mov.b32 %fk, %rt; fma.rn.f32 %fo7, %fp, %fk, %fo7;
    sub.f32 %fp, %fs1, %fm; mul.f32 %fp, %fp, 0f3FB8AA3B; ex2.approx.f32 %fp, %fp;
    add.f32 %fl, %fl, %fp;
    ld.shared.v4.b32 {%rk0, %rk1, %rk2, %rk3}, [%rd_sv +  512];
    shl.b32 %rt, %rk0, 16; mov.b32 %fk, %rt; fma.rn.f32 %fo0, %fp, %fk, %fo0;
    and.b32 %rt, %rk0, 0xFFFF0000; mov.b32 %fk, %rt; fma.rn.f32 %fo1, %fp, %fk, %fo1;
    shl.b32 %rt, %rk1, 16; mov.b32 %fk, %rt; fma.rn.f32 %fo2, %fp, %fk, %fo2;
    and.b32 %rt, %rk1, 0xFFFF0000; mov.b32 %fk, %rt; fma.rn.f32 %fo3, %fp, %fk, %fo3;
    shl.b32 %rt, %rk2, 16; mov.b32 %fk, %rt; fma.rn.f32 %fo4, %fp, %fk, %fo4;
    and.b32 %rt, %rk2, 0xFFFF0000; mov.b32 %fk, %rt; fma.rn.f32 %fo5, %fp, %fk, %fo5;
    shl.b32 %rt, %rk3, 16; mov.b32 %fk, %rt; fma.rn.f32 %fo6, %fp, %fk, %fo6;
    and.b32 %rt, %rk3, 0xFFFF0000; mov.b32 %fk, %rt; fma.rn.f32 %fo7, %fp, %fk, %fo7;
    sub.f32 %fp, %fs2, %fm; mul.f32 %fp, %fp, 0f3FB8AA3B; ex2.approx.f32 %fp, %fp;
    add.f32 %fl, %fl, %fp;
    ld.shared.v4.b32 {%rk0, %rk1, %rk2, %rk3}, [%rd_sv + 1024];
    shl.b32 %rt, %rk0, 16; mov.b32 %fk, %rt; fma.rn.f32 %fo0, %fp, %fk, %fo0;
    and.b32 %rt, %rk0, 0xFFFF0000; mov.b32 %fk, %rt; fma.rn.f32 %fo1, %fp, %fk, %fo1;
    shl.b32 %rt, %rk1, 16; mov.b32 %fk, %rt; fma.rn.f32 %fo2, %fp, %fk, %fo2;
    and.b32 %rt, %rk1, 0xFFFF0000; mov.b32 %fk, %rt; fma.rn.f32 %fo3, %fp, %fk, %fo3;
    shl.b32 %rt, %rk2, 16; mov.b32 %fk, %rt; fma.rn.f32 %fo4, %fp, %fk, %fo4;
    and.b32 %rt, %rk2, 0xFFFF0000; mov.b32 %fk, %rt; fma.rn.f32 %fo5, %fp, %fk, %fo5;
    shl.b32 %rt, %rk3, 16; mov.b32 %fk, %rt; fma.rn.f32 %fo6, %fp, %fk, %fo6;
    and.b32 %rt, %rk3, 0xFFFF0000; mov.b32 %fk, %rt; fma.rn.f32 %fo7, %fp, %fk, %fo7;
    sub.f32 %fp, %fs3, %fm; mul.f32 %fp, %fp, 0f3FB8AA3B; ex2.approx.f32 %fp, %fp;
    add.f32 %fl, %fl, %fp;
    ld.shared.v4.b32 {%rk0, %rk1, %rk2, %rk3}, [%rd_sv + 1536];
    shl.b32 %rt, %rk0, 16; mov.b32 %fk, %rt; fma.rn.f32 %fo0, %fp, %fk, %fo0;
    and.b32 %rt, %rk0, 0xFFFF0000; mov.b32 %fk, %rt; fma.rn.f32 %fo1, %fp, %fk, %fo1;
    shl.b32 %rt, %rk1, 16; mov.b32 %fk, %rt; fma.rn.f32 %fo2, %fp, %fk, %fo2;
    and.b32 %rt, %rk1, 0xFFFF0000; mov.b32 %fk, %rt; fma.rn.f32 %fo3, %fp, %fk, %fo3;
    shl.b32 %rt, %rk2, 16; mov.b32 %fk, %rt; fma.rn.f32 %fo4, %fp, %fk, %fo4;
    and.b32 %rt, %rk2, 0xFFFF0000; mov.b32 %fk, %rt; fma.rn.f32 %fo5, %fp, %fk, %fo5;
    shl.b32 %rt, %rk3, 16; mov.b32 %fk, %rt; fma.rn.f32 %fo6, %fp, %fk, %fo6;
    and.b32 %rt, %rk3, 0xFFFF0000; mov.b32 %fk, %rt; fma.rn.f32 %fo7, %fp, %fk, %fo7;
    sub.f32 %fp, %fs4, %fm; mul.f32 %fp, %fp, 0f3FB8AA3B; ex2.approx.f32 %fp, %fp;
    add.f32 %fl, %fl, %fp;
    ld.shared.v4.b32 {%rk0, %rk1, %rk2, %rk3}, [%rd_sv + 2048];
    shl.b32 %rt, %rk0, 16; mov.b32 %fk, %rt; fma.rn.f32 %fo0, %fp, %fk, %fo0;
    and.b32 %rt, %rk0, 0xFFFF0000; mov.b32 %fk, %rt; fma.rn.f32 %fo1, %fp, %fk, %fo1;
    shl.b32 %rt, %rk1, 16; mov.b32 %fk, %rt; fma.rn.f32 %fo2, %fp, %fk, %fo2;
    and.b32 %rt, %rk1, 0xFFFF0000; mov.b32 %fk, %rt; fma.rn.f32 %fo3, %fp, %fk, %fo3;
    shl.b32 %rt, %rk2, 16; mov.b32 %fk, %rt; fma.rn.f32 %fo4, %fp, %fk, %fo4;
    and.b32 %rt, %rk2, 0xFFFF0000; mov.b32 %fk, %rt; fma.rn.f32 %fo5, %fp, %fk, %fo5;
    shl.b32 %rt, %rk3, 16; mov.b32 %fk, %rt; fma.rn.f32 %fo6, %fp, %fk, %fo6;
    and.b32 %rt, %rk3, 0xFFFF0000; mov.b32 %fk, %rt; fma.rn.f32 %fo7, %fp, %fk, %fo7;
    sub.f32 %fp, %fs5, %fm; mul.f32 %fp, %fp, 0f3FB8AA3B; ex2.approx.f32 %fp, %fp;
    add.f32 %fl, %fl, %fp;
    ld.shared.v4.b32 {%rk0, %rk1, %rk2, %rk3}, [%rd_sv + 2560];
    shl.b32 %rt, %rk0, 16; mov.b32 %fk, %rt; fma.rn.f32 %fo0, %fp, %fk, %fo0;
    and.b32 %rt, %rk0, 0xFFFF0000; mov.b32 %fk, %rt; fma.rn.f32 %fo1, %fp, %fk, %fo1;
    shl.b32 %rt, %rk1, 16; mov.b32 %fk, %rt; fma.rn.f32 %fo2, %fp, %fk, %fo2;
    and.b32 %rt, %rk1, 0xFFFF0000; mov.b32 %fk, %rt; fma.rn.f32 %fo3, %fp, %fk, %fo3;
    shl.b32 %rt, %rk2, 16; mov.b32 %fk, %rt; fma.rn.f32 %fo4, %fp, %fk, %fo4;
    and.b32 %rt, %rk2, 0xFFFF0000; mov.b32 %fk, %rt; fma.rn.f32 %fo5, %fp, %fk, %fo5;
    shl.b32 %rt, %rk3, 16; mov.b32 %fk, %rt; fma.rn.f32 %fo6, %fp, %fk, %fo6;
    and.b32 %rt, %rk3, 0xFFFF0000; mov.b32 %fk, %rt; fma.rn.f32 %fo7, %fp, %fk, %fo7;
    sub.f32 %fp, %fs6, %fm; mul.f32 %fp, %fp, 0f3FB8AA3B; ex2.approx.f32 %fp, %fp;
    add.f32 %fl, %fl, %fp;
    ld.shared.v4.b32 {%rk0, %rk1, %rk2, %rk3}, [%rd_sv + 3072];
    shl.b32 %rt, %rk0, 16; mov.b32 %fk, %rt; fma.rn.f32 %fo0, %fp, %fk, %fo0;
    and.b32 %rt, %rk0, 0xFFFF0000; mov.b32 %fk, %rt; fma.rn.f32 %fo1, %fp, %fk, %fo1;
    shl.b32 %rt, %rk1, 16; mov.b32 %fk, %rt; fma.rn.f32 %fo2, %fp, %fk, %fo2;
    and.b32 %rt, %rk1, 0xFFFF0000; mov.b32 %fk, %rt; fma.rn.f32 %fo3, %fp, %fk, %fo3;
    shl.b32 %rt, %rk2, 16; mov.b32 %fk, %rt; fma.rn.f32 %fo4, %fp, %fk, %fo4;
    and.b32 %rt, %rk2, 0xFFFF0000; mov.b32 %fk, %rt; fma.rn.f32 %fo5, %fp, %fk, %fo5;
    shl.b32 %rt, %rk3, 16; mov.b32 %fk, %rt; fma.rn.f32 %fo6, %fp, %fk, %fo6;
    and.b32 %rt, %rk3, 0xFFFF0000; mov.b32 %fk, %rt; fma.rn.f32 %fo7, %fp, %fk, %fo7;
    sub.f32 %fp, %fs7, %fm; mul.f32 %fp, %fp, 0f3FB8AA3B; ex2.approx.f32 %fp, %fp;
    add.f32 %fl, %fl, %fp;
    ld.shared.v4.b32 {%rk0, %rk1, %rk2, %rk3}, [%rd_sv + 3584];
    shl.b32 %rt, %rk0, 16; mov.b32 %fk, %rt; fma.rn.f32 %fo0, %fp, %fk, %fo0;
    and.b32 %rt, %rk0, 0xFFFF0000; mov.b32 %fk, %rt; fma.rn.f32 %fo1, %fp, %fk, %fo1;
    shl.b32 %rt, %rk1, 16; mov.b32 %fk, %rt; fma.rn.f32 %fo2, %fp, %fk, %fo2;
    and.b32 %rt, %rk1, 0xFFFF0000; mov.b32 %fk, %rt; fma.rn.f32 %fo3, %fp, %fk, %fo3;
    shl.b32 %rt, %rk2, 16; mov.b32 %fk, %rt; fma.rn.f32 %fo4, %fp, %fk, %fo4;
    and.b32 %rt, %rk2, 0xFFFF0000; mov.b32 %fk, %rt; fma.rn.f32 %fo5, %fp, %fk, %fo5;
    shl.b32 %rt, %rk3, 16; mov.b32 %fk, %rt; fma.rn.f32 %fo6, %fp, %fk, %fo6;
    and.b32 %rt, %rk3, 0xFFFF0000; mov.b32 %fk, %rt; fma.rn.f32 %fo7, %fp, %fk, %fo7;
    sub.f32 %fp, %fs8, %fm; mul.f32 %fp, %fp, 0f3FB8AA3B; ex2.approx.f32 %fp, %fp;
    add.f32 %fl, %fl, %fp;
    ld.shared.v4.b32 {%rk0, %rk1, %rk2, %rk3}, [%rd_sv + 4096];
    shl.b32 %rt, %rk0, 16; mov.b32 %fk, %rt; fma.rn.f32 %fo0, %fp, %fk, %fo0;
    and.b32 %rt, %rk0, 0xFFFF0000; mov.b32 %fk, %rt; fma.rn.f32 %fo1, %fp, %fk, %fo1;
    shl.b32 %rt, %rk1, 16; mov.b32 %fk, %rt; fma.rn.f32 %fo2, %fp, %fk, %fo2;
    and.b32 %rt, %rk1, 0xFFFF0000; mov.b32 %fk, %rt; fma.rn.f32 %fo3, %fp, %fk, %fo3;
    shl.b32 %rt, %rk2, 16; mov.b32 %fk, %rt; fma.rn.f32 %fo4, %fp, %fk, %fo4;
    and.b32 %rt, %rk2, 0xFFFF0000; mov.b32 %fk, %rt; fma.rn.f32 %fo5, %fp, %fk, %fo5;
    shl.b32 %rt, %rk3, 16; mov.b32 %fk, %rt; fma.rn.f32 %fo6, %fp, %fk, %fo6;
    and.b32 %rt, %rk3, 0xFFFF0000; mov.b32 %fk, %rt; fma.rn.f32 %fo7, %fp, %fk, %fo7;
    sub.f32 %fp, %fs9, %fm; mul.f32 %fp, %fp, 0f3FB8AA3B; ex2.approx.f32 %fp, %fp;
    add.f32 %fl, %fl, %fp;
    ld.shared.v4.b32 {%rk0, %rk1, %rk2, %rk3}, [%rd_sv + 4608];
    shl.b32 %rt, %rk0, 16; mov.b32 %fk, %rt; fma.rn.f32 %fo0, %fp, %fk, %fo0;
    and.b32 %rt, %rk0, 0xFFFF0000; mov.b32 %fk, %rt; fma.rn.f32 %fo1, %fp, %fk, %fo1;
    shl.b32 %rt, %rk1, 16; mov.b32 %fk, %rt; fma.rn.f32 %fo2, %fp, %fk, %fo2;
    and.b32 %rt, %rk1, 0xFFFF0000; mov.b32 %fk, %rt; fma.rn.f32 %fo3, %fp, %fk, %fo3;
    shl.b32 %rt, %rk2, 16; mov.b32 %fk, %rt; fma.rn.f32 %fo4, %fp, %fk, %fo4;
    and.b32 %rt, %rk2, 0xFFFF0000; mov.b32 %fk, %rt; fma.rn.f32 %fo5, %fp, %fk, %fo5;
    shl.b32 %rt, %rk3, 16; mov.b32 %fk, %rt; fma.rn.f32 %fo6, %fp, %fk, %fo6;
    and.b32 %rt, %rk3, 0xFFFF0000; mov.b32 %fk, %rt; fma.rn.f32 %fo7, %fp, %fk, %fo7;
    sub.f32 %fp, %fs10, %fm; mul.f32 %fp, %fp, 0f3FB8AA3B; ex2.approx.f32 %fp, %fp;
    add.f32 %fl, %fl, %fp;
    ld.shared.v4.b32 {%rk0, %rk1, %rk2, %rk3}, [%rd_sv + 5120];
    shl.b32 %rt, %rk0, 16; mov.b32 %fk, %rt; fma.rn.f32 %fo0, %fp, %fk, %fo0;
    and.b32 %rt, %rk0, 0xFFFF0000; mov.b32 %fk, %rt; fma.rn.f32 %fo1, %fp, %fk, %fo1;
    shl.b32 %rt, %rk1, 16; mov.b32 %fk, %rt; fma.rn.f32 %fo2, %fp, %fk, %fo2;
    and.b32 %rt, %rk1, 0xFFFF0000; mov.b32 %fk, %rt; fma.rn.f32 %fo3, %fp, %fk, %fo3;
    shl.b32 %rt, %rk2, 16; mov.b32 %fk, %rt; fma.rn.f32 %fo4, %fp, %fk, %fo4;
    and.b32 %rt, %rk2, 0xFFFF0000; mov.b32 %fk, %rt; fma.rn.f32 %fo5, %fp, %fk, %fo5;
    shl.b32 %rt, %rk3, 16; mov.b32 %fk, %rt; fma.rn.f32 %fo6, %fp, %fk, %fo6;
    and.b32 %rt, %rk3, 0xFFFF0000; mov.b32 %fk, %rt; fma.rn.f32 %fo7, %fp, %fk, %fo7;
    sub.f32 %fp, %fs11, %fm; mul.f32 %fp, %fp, 0f3FB8AA3B; ex2.approx.f32 %fp, %fp;
    add.f32 %fl, %fl, %fp;
    ld.shared.v4.b32 {%rk0, %rk1, %rk2, %rk3}, [%rd_sv + 5632];
    shl.b32 %rt, %rk0, 16; mov.b32 %fk, %rt; fma.rn.f32 %fo0, %fp, %fk, %fo0;
    and.b32 %rt, %rk0, 0xFFFF0000; mov.b32 %fk, %rt; fma.rn.f32 %fo1, %fp, %fk, %fo1;
    shl.b32 %rt, %rk1, 16; mov.b32 %fk, %rt; fma.rn.f32 %fo2, %fp, %fk, %fo2;
    and.b32 %rt, %rk1, 0xFFFF0000; mov.b32 %fk, %rt; fma.rn.f32 %fo3, %fp, %fk, %fo3;
    shl.b32 %rt, %rk2, 16; mov.b32 %fk, %rt; fma.rn.f32 %fo4, %fp, %fk, %fo4;
    and.b32 %rt, %rk2, 0xFFFF0000; mov.b32 %fk, %rt; fma.rn.f32 %fo5, %fp, %fk, %fo5;
    shl.b32 %rt, %rk3, 16; mov.b32 %fk, %rt; fma.rn.f32 %fo6, %fp, %fk, %fo6;
    and.b32 %rt, %rk3, 0xFFFF0000; mov.b32 %fk, %rt; fma.rn.f32 %fo7, %fp, %fk, %fo7;
    sub.f32 %fp, %fs12, %fm; mul.f32 %fp, %fp, 0f3FB8AA3B; ex2.approx.f32 %fp, %fp;
    add.f32 %fl, %fl, %fp;
    ld.shared.v4.b32 {%rk0, %rk1, %rk2, %rk3}, [%rd_sv + 6144];
    shl.b32 %rt, %rk0, 16; mov.b32 %fk, %rt; fma.rn.f32 %fo0, %fp, %fk, %fo0;
    and.b32 %rt, %rk0, 0xFFFF0000; mov.b32 %fk, %rt; fma.rn.f32 %fo1, %fp, %fk, %fo1;
    shl.b32 %rt, %rk1, 16; mov.b32 %fk, %rt; fma.rn.f32 %fo2, %fp, %fk, %fo2;
    and.b32 %rt, %rk1, 0xFFFF0000; mov.b32 %fk, %rt; fma.rn.f32 %fo3, %fp, %fk, %fo3;
    shl.b32 %rt, %rk2, 16; mov.b32 %fk, %rt; fma.rn.f32 %fo4, %fp, %fk, %fo4;
    and.b32 %rt, %rk2, 0xFFFF0000; mov.b32 %fk, %rt; fma.rn.f32 %fo5, %fp, %fk, %fo5;
    shl.b32 %rt, %rk3, 16; mov.b32 %fk, %rt; fma.rn.f32 %fo6, %fp, %fk, %fo6;
    and.b32 %rt, %rk3, 0xFFFF0000; mov.b32 %fk, %rt; fma.rn.f32 %fo7, %fp, %fk, %fo7;
    sub.f32 %fp, %fs13, %fm; mul.f32 %fp, %fp, 0f3FB8AA3B; ex2.approx.f32 %fp, %fp;
    add.f32 %fl, %fl, %fp;
    ld.shared.v4.b32 {%rk0, %rk1, %rk2, %rk3}, [%rd_sv + 6656];
    shl.b32 %rt, %rk0, 16; mov.b32 %fk, %rt; fma.rn.f32 %fo0, %fp, %fk, %fo0;
    and.b32 %rt, %rk0, 0xFFFF0000; mov.b32 %fk, %rt; fma.rn.f32 %fo1, %fp, %fk, %fo1;
    shl.b32 %rt, %rk1, 16; mov.b32 %fk, %rt; fma.rn.f32 %fo2, %fp, %fk, %fo2;
    and.b32 %rt, %rk1, 0xFFFF0000; mov.b32 %fk, %rt; fma.rn.f32 %fo3, %fp, %fk, %fo3;
    shl.b32 %rt, %rk2, 16; mov.b32 %fk, %rt; fma.rn.f32 %fo4, %fp, %fk, %fo4;
    and.b32 %rt, %rk2, 0xFFFF0000; mov.b32 %fk, %rt; fma.rn.f32 %fo5, %fp, %fk, %fo5;
    shl.b32 %rt, %rk3, 16; mov.b32 %fk, %rt; fma.rn.f32 %fo6, %fp, %fk, %fo6;
    and.b32 %rt, %rk3, 0xFFFF0000; mov.b32 %fk, %rt; fma.rn.f32 %fo7, %fp, %fk, %fo7;
    sub.f32 %fp, %fs14, %fm; mul.f32 %fp, %fp, 0f3FB8AA3B; ex2.approx.f32 %fp, %fp;
    add.f32 %fl, %fl, %fp;
    ld.shared.v4.b32 {%rk0, %rk1, %rk2, %rk3}, [%rd_sv + 7168];
    shl.b32 %rt, %rk0, 16; mov.b32 %fk, %rt; fma.rn.f32 %fo0, %fp, %fk, %fo0;
    and.b32 %rt, %rk0, 0xFFFF0000; mov.b32 %fk, %rt; fma.rn.f32 %fo1, %fp, %fk, %fo1;
    shl.b32 %rt, %rk1, 16; mov.b32 %fk, %rt; fma.rn.f32 %fo2, %fp, %fk, %fo2;
    and.b32 %rt, %rk1, 0xFFFF0000; mov.b32 %fk, %rt; fma.rn.f32 %fo3, %fp, %fk, %fo3;
    shl.b32 %rt, %rk2, 16; mov.b32 %fk, %rt; fma.rn.f32 %fo4, %fp, %fk, %fo4;
    and.b32 %rt, %rk2, 0xFFFF0000; mov.b32 %fk, %rt; fma.rn.f32 %fo5, %fp, %fk, %fo5;
    shl.b32 %rt, %rk3, 16; mov.b32 %fk, %rt; fma.rn.f32 %fo6, %fp, %fk, %fo6;
    and.b32 %rt, %rk3, 0xFFFF0000; mov.b32 %fk, %rt; fma.rn.f32 %fo7, %fp, %fk, %fo7;
    sub.f32 %fp, %fs15, %fm; mul.f32 %fp, %fp, 0f3FB8AA3B; ex2.approx.f32 %fp, %fp;
    add.f32 %fl, %fl, %fp;
    ld.shared.v4.b32 {%rk0, %rk1, %rk2, %rk3}, [%rd_sv + 7680];
    shl.b32 %rt, %rk0, 16; mov.b32 %fk, %rt; fma.rn.f32 %fo0, %fp, %fk, %fo0;
    and.b32 %rt, %rk0, 0xFFFF0000; mov.b32 %fk, %rt; fma.rn.f32 %fo1, %fp, %fk, %fo1;
    shl.b32 %rt, %rk1, 16; mov.b32 %fk, %rt; fma.rn.f32 %fo2, %fp, %fk, %fo2;
    and.b32 %rt, %rk1, 0xFFFF0000; mov.b32 %fk, %rt; fma.rn.f32 %fo3, %fp, %fk, %fo3;
    shl.b32 %rt, %rk2, 16; mov.b32 %fk, %rt; fma.rn.f32 %fo4, %fp, %fk, %fo4;
    and.b32 %rt, %rk2, 0xFFFF0000; mov.b32 %fk, %rt; fma.rn.f32 %fo5, %fp, %fk, %fo5;
    shl.b32 %rt, %rk3, 16; mov.b32 %fk, %rt; fma.rn.f32 %fo6, %fp, %fk, %fo6;
    and.b32 %rt, %rk3, 0xFFFF0000; mov.b32 %fk, %rt; fma.rn.f32 %fo7, %fp, %fk, %fo7;
    bra L_GQ2_SYNC;

L_GQ2_TAIL:
    // Exact tail loop (1..15 tokens)
    mov.u32 %r_ti, 0;
L_GQ2_TL:
    setp.ge.u32 %p3, %r_ti, %r_cnt;
    @%p3 bra L_GQ2_SYNC;
    ld.shared.v4.b32 {%rk0, %rk1, %rk2, %rk3}, [%rd_sk];
    shl.b32 %rt, %rk0, 16; mov.b32 %fk, %rt; mul.f32 %fd, %fq0, %fk;
    and.b32 %rt, %rk0, 0xFFFF0000; mov.b32 %fk, %rt; fma.rn.f32 %fd, %fq1, %fk, %fd;
    shl.b32 %rt, %rk1, 16; mov.b32 %fk, %rt; fma.rn.f32 %fd, %fq2, %fk, %fd;
    and.b32 %rt, %rk1, 0xFFFF0000; mov.b32 %fk, %rt; fma.rn.f32 %fd, %fq3, %fk, %fd;
    shl.b32 %rt, %rk2, 16; mov.b32 %fk, %rt; fma.rn.f32 %fd, %fq4, %fk, %fd;
    and.b32 %rt, %rk2, 0xFFFF0000; mov.b32 %fk, %rt; fma.rn.f32 %fd, %fq5, %fk, %fd;
    shl.b32 %rt, %rk3, 16; mov.b32 %fk, %rt; fma.rn.f32 %fd, %fq6, %fk, %fd;
    and.b32 %rt, %rk3, 0xFFFF0000; mov.b32 %fk, %rt; fma.rn.f32 %fd, %fq7, %fk, %fd;
    shfl.sync.bfly.b32 %ft, %fd, 16, 0x1f, 0xffffffff; add.f32 %fd, %fd, %ft;
    shfl.sync.bfly.b32 %ft, %fd,  8, 0x1f, 0xffffffff; add.f32 %fd, %fd, %ft;
    shfl.sync.bfly.b32 %ft, %fd,  4, 0x1f, 0xffffffff; add.f32 %fd, %fd, %ft;
    shfl.sync.bfly.b32 %ft, %fd,  2, 0x1f, 0xffffffff; add.f32 %fd, %fd, %ft;
    shfl.sync.bfly.b32 %ft, %fd,  1, 0x1f, 0xffffffff; add.f32 %fd, %fd, %ft;
    max.f32 %fm_n, %fm, %fd;
    sub.f32 %fa, %fm, %fm_n; mul.f32 %fa, %fa, 0f3FB8AA3B; ex2.approx.f32 %fa, %fa;
    sub.f32 %fp, %fd, %fm_n; mul.f32 %fp, %fp, 0f3FB8AA3B; ex2.approx.f32 %fp, %fp;
    ld.shared.v4.b32 {%rk0, %rk1, %rk2, %rk3}, [%rd_sv];
    shl.b32 %rt, %rk0, 16; mov.b32 %fk, %rt; mul.f32 %fo0, %fo0, %fa; fma.rn.f32 %fo0, %fp, %fk, %fo0;
    and.b32 %rt, %rk0, 0xFFFF0000; mov.b32 %fk, %rt; mul.f32 %fo1, %fo1, %fa; fma.rn.f32 %fo1, %fp, %fk, %fo1;
    shl.b32 %rt, %rk1, 16; mov.b32 %fk, %rt; mul.f32 %fo2, %fo2, %fa; fma.rn.f32 %fo2, %fp, %fk, %fo2;
    and.b32 %rt, %rk1, 0xFFFF0000; mov.b32 %fk, %rt; mul.f32 %fo3, %fo3, %fa; fma.rn.f32 %fo3, %fp, %fk, %fo3;
    shl.b32 %rt, %rk2, 16; mov.b32 %fk, %rt; mul.f32 %fo4, %fo4, %fa; fma.rn.f32 %fo4, %fp, %fk, %fo4;
    and.b32 %rt, %rk2, 0xFFFF0000; mov.b32 %fk, %rt; mul.f32 %fo5, %fo5, %fa; fma.rn.f32 %fo5, %fp, %fk, %fo5;
    shl.b32 %rt, %rk3, 16; mov.b32 %fk, %rt; mul.f32 %fo6, %fo6, %fa; fma.rn.f32 %fo6, %fp, %fk, %fo6;
    and.b32 %rt, %rk3, 0xFFFF0000; mov.b32 %fk, %rt; mul.f32 %fo7, %fo7, %fa; fma.rn.f32 %fo7, %fp, %fk, %fo7;
    fma.rn.f32 %fl, %fl, %fa, %fp;
    mov.f32 %fm, %fm_n;
    add.u64 %rd_sk, %rd_sk, 512;
    add.u64 %rd_sv, %rd_sv, 512;
    add.u32 %r_ti, %r_ti, 1;
    bra L_GQ2_TL;

L_GQ2_SYNC:
    @!%p_hn bra L_GQ2_STORE;
    cp.async.wait_group 0;
    bar.sync 0;
    mov.u32 %r_c, %r_cn;
    bra L_GQ2_LOOP;

L_GQ2_STORE:
    // @PDL_LAUNCH
    @!%p_act bra L_GQ2_EXIT;
    mul.lo.u32 %r13, %r_bi, %r_nq; add.u32 %r13, %r13, %r_qh;
    mul.lo.u32 %r13, %r13, %r_ns; add.u32 %r13, %r13, %r_sp;
    cvt.u64.u32 %rd_t0, %r13;
    shl.b64 %rd_t1, %rd_t0, 10;
    shl.b32 %r14, %r_l, 5; cvt.u64.u32 %rd_sk, %r14;
    add.u64 %rd_t1, %rd_t1, %rd_sk; add.u64 %rd_t1, %rd6, %rd_t1;
    st.global.v4.f32 [%rd_t1],      {%fo0, %fo1, %fo2, %fo3};
    st.global.v4.f32 [%rd_t1 + 16], {%fo4, %fo5, %fo6, %fo7};
    setp.eq.u32 %p4, %r_l, 0;
    @!%p4 bra L_GQ2_EXIT;
    shl.b64 %rd_t1, %rd_t0, 3; add.u64 %rd_t1, %rd7, %rd_t1;
    st.global.v2.f32 [%rd_t1], {%fm, %fl};
L_GQ2_EXIT:
    ret;
}

// ============================================================================
// 20. q4_monomoe_fp8_gu_swiglu_f32 (V11.11 MonoMoE 0-ULP BI64 Decode Fused GU+SwiGLU!)
//     Weight-major warp-vectorized FP8 E4M3 MoE Gate+Up+SwiGLU for M<=64:
//       - 0 SMEM, 0 bar.sync, 0 transpose, deletes separate swiglu_quant launch!
//       - Loads each active expert weight ONCE for up to 4 tokens in bucket!
//       - Identical K-block order & warp shfl tree for rem=1..4 -> 0-ULP B=1==B=64!
//     Grid: (I/4, grid_y, 1), Block: (128, 1, 1) (4 warps = 4 output rows/CTA).
// ============================================================================
.visible .entry q4_monomoe_fp8_gu_swiglu_f32(
    .param .u64 p_x,
    .param .u64 p_slab,
    .param .u64 p_bucket_pos,
    .param .u64 p_bucket_cnt,
    .param .u64 p_act,
    .param .u64 p_stride,
    .param .u64 p_off_gw,
    .param .u64 p_off_gs,
    .param .u64 p_off_uw,
    .param .u64 p_off_us,
    .param .u32 p_H,
    .param .u32 p_I,
    .param .u32 p_max_m
)
{
    .reg .pred %p<6>, %pt<4>, %p_l0;
    .reg .b16  %he<6>;
    .reg .b32  %hwp<2>;
    .reg .u32  %r_H, %r_I, %r_mm, %r_tid, %r_w, %r_l, %r_row, %r_e, %r_cnt, %r_nb, %r_rb;
    .reg .u32  %r_t0, %r_rem, %r_kb, %r_rg, %r_ru, %r_s0, %r_s1, %r_s2, %r_s3, %r_tok, %r_tmp;
    .reg .u64  %rd_x, %rd_sl, %rd_bp, %rd_bc, %rd_act, %rd_st, %rd_eb, %rd_o, %rd_t;
    .reg .u64  %rd_wg0, %rd_wu0, %rd_gs0, %rd_us0, %rd_wg, %rd_wu, %rd_gs, %rd_us;
    .reg .u64  %rd_x0, %rd_x1, %rd_x2, %rd_x3, %rd_l16;
    .reg .f32  %fg<4>, %fu<4>, %wg<4>, %wu<4>, %fx<4>, %fsg, %fsu, %ft<2>;

    ld.param.u64 %rd_x,   [p_x];
    ld.param.u64 %rd_sl,  [p_slab];
    ld.param.u64 %rd_bp,  [p_bucket_pos];
    ld.param.u64 %rd_bc,  [p_bucket_cnt];
    ld.param.u64 %rd_act, [p_act];
    ld.param.u64 %rd_st,  [p_stride];
    ld.param.u32 %r_H,    [p_H];
    ld.param.u32 %r_I,    [p_I];
    ld.param.u32 %r_mm,   [p_max_m];

    mov.u32 %r_tid, %tid.x;
    shr.u32 %r_w, %r_tid, 5;
    and.b32 %r_l, %r_tid, 31;
    setp.eq.u32 %p_l0, %r_l, 0;
    mov.u32 %r_row, %ctaid.x; shl.b32 %r_row, %r_row, 2; add.u32 %r_row, %r_row, %r_w;
    setp.ge.u32 %p0, %r_row, %r_I;
    @%p0 bra L_MMGU_EXIT;

    // @PDL_WAIT
    mov.u32 %r_tmp, %ctaid.y; add.u32 %r_tmp, %r_tmp, 256;
    cvt.u64.u32 %rd_t, %r_tmp; shl.b64 %rd_t, %rd_t, 2; add.u64 %rd_t, %rd_bc, %rd_t;
    ld.global.u32 %r_e, [%rd_t];
    setp.ge.u32 %p0, %r_e, 256;
    @%p0 bra L_MMGU_EXIT;
    cvt.u64.u32 %rd_t, %r_e; shl.b64 %rd_t, %rd_t, 2; add.u64 %rd_t, %rd_bc, %rd_t;
    ld.global.u32 %r_cnt, [%rd_t];
    setp.eq.u32 %p0, %r_cnt, 0;
    @%p0 bra L_MMGU_EXIT;

    cvt.u64.u32 %rd_t, %r_e; mul.lo.u64 %rd_eb, %rd_t, %rd_st; add.u64 %rd_eb, %rd_sl, %rd_eb;
    shr.u32 %r_nb, %r_H, 7;
    shr.u32 %r_rb, %r_row, 7;

    ld.param.u64 %rd_t, [p_off_gw]; add.u64 %rd_wg0, %rd_eb, %rd_t;
    ld.param.u64 %rd_t, [p_off_uw]; add.u64 %rd_wu0, %rd_eb, %rd_t;
    mul.wide.u32 %rd_t, %r_row, %r_H; add.u64 %rd_wg0, %rd_wg0, %rd_t; add.u64 %rd_wu0, %rd_wu0, %rd_t;
    shl.b32 %r_tmp, %r_l, 2; cvt.u64.u32 %rd_t, %r_tmp; add.u64 %rd_wg0, %rd_wg0, %rd_t; add.u64 %rd_wu0, %rd_wu0, %rd_t;

    ld.param.u64 %rd_t, [p_off_gs]; add.u64 %rd_gs0, %rd_eb, %rd_t;
    ld.param.u64 %rd_t, [p_off_us]; add.u64 %rd_us0, %rd_eb, %rd_t;
    mul.wide.u32 %rd_t, %r_rb, %r_nb; shl.b64 %rd_t, %rd_t, 2;
    add.u64 %rd_gs0, %rd_gs0, %rd_t; add.u64 %rd_us0, %rd_us0, %rd_t;

    mul.wide.u32 %rd_t, %r_e, %r_mm; shl.b64 %rd_t, %rd_t, 2; add.u64 %rd_bp, %rd_bp, %rd_t;
    shl.b32 %r_tmp, %r_l, 4; cvt.u64.u32 %rd_l16, %r_tmp; // lane * 16 bytes

    mov.u32 %r_t0, 0;
L_MMGU_TB:
    setp.ge.u32 %p0, %r_t0, %r_cnt;
    @%p0 bra L_MMGU_DONE;
    sub.u32 %r_rem, %r_cnt, %r_t0;
    setp.gt.u32 %pt1, %r_rem, 1;
    setp.gt.u32 %pt2, %r_rem, 2;
    setp.gt.u32 %pt3, %r_rem, 3;

    cvt.u64.u32 %rd_t, %r_t0; shl.b64 %rd_t, %rd_t, 2; add.u64 %rd_t, %rd_bp, %rd_t;
    ld.global.u32 %r_s0, [%rd_t + 0];
    mov.u32 %r_s1, %r_s0; mov.u32 %r_s2, %r_s0; mov.u32 %r_s3, %r_s0;
    @%pt1 ld.global.u32 %r_s1, [%rd_t + 4];
    @%pt2 ld.global.u32 %r_s2, [%rd_t + 8];
    @%pt3 ld.global.u32 %r_s3, [%rd_t + 12];

    shr.u32 %r_tok, %r_s0, 3; mul.wide.u32 %rd_x0, %r_tok, %r_H; shl.b64 %rd_x0, %rd_x0, 2; add.u64 %rd_x0, %rd_x, %rd_x0; add.u64 %rd_x0, %rd_x0, %rd_l16;
    shr.u32 %r_tok, %r_s1, 3; mul.wide.u32 %rd_x1, %r_tok, %r_H; shl.b64 %rd_x1, %rd_x1, 2; add.u64 %rd_x1, %rd_x, %rd_x1; add.u64 %rd_x1, %rd_x1, %rd_l16;
    shr.u32 %r_tok, %r_s2, 3; mul.wide.u32 %rd_x2, %r_tok, %r_H; shl.b64 %rd_x2, %rd_x2, 2; add.u64 %rd_x2, %rd_x, %rd_x2; add.u64 %rd_x2, %rd_x2, %rd_l16;
    shr.u32 %r_tok, %r_s3, 3; mul.wide.u32 %rd_x3, %r_tok, %r_H; shl.b64 %rd_x3, %rd_x3, 2; add.u64 %rd_x3, %rd_x, %rd_x3; add.u64 %rd_x3, %rd_x3, %rd_l16;

    mov.u64 %rd_wg, %rd_wg0; mov.u64 %rd_wu, %rd_wu0;
    mov.u64 %rd_gs, %rd_gs0; mov.u64 %rd_us, %rd_us0;
    mov.f32 %fg0, 0.0; mov.f32 %fg1, 0.0; mov.f32 %fg2, 0.0; mov.f32 %fg3, 0.0;
    mov.f32 %fu0, 0.0; mov.f32 %fu1, 0.0; mov.f32 %fu2, 0.0; mov.f32 %fu3, 0.0;

    mov.u32 %r_kb, 0;
L_MMGU_KB:
    setp.ge.u32 %p1, %r_kb, %r_nb;
    @%p1 bra L_MMGU_RED;
    ld.global.nc.u32 %r_rg, [%rd_wg]; add.u64 %rd_wg, %rd_wg, 128;
    ld.global.nc.u32 %r_ru, [%rd_wu]; add.u64 %rd_wu, %rd_wu, 128;
    ld.global.nc.f32 %fsg,  [%rd_gs]; add.u64 %rd_gs, %rd_gs, 4;
    ld.global.nc.f32 %fsu,  [%rd_us]; add.u64 %rd_us, %rd_us, 4;
    mov.b32 {%he0, %he1}, %r_rg;
    cvt.rn.f16x2.e4m3x2 %hwp0, %he0; cvt.rn.f16x2.e4m3x2 %hwp1, %he1;
    mov.b32 {%he2, %he3}, %hwp0; cvt.f32.f16 %wg0, %he2; cvt.f32.f16 %wg1, %he3;
    mov.b32 {%he4, %he5}, %hwp1; cvt.f32.f16 %wg2, %he4; cvt.f32.f16 %wg3, %he5;
    mov.b32 {%he0, %he1}, %r_ru;
    cvt.rn.f16x2.e4m3x2 %hwp0, %he0; cvt.rn.f16x2.e4m3x2 %hwp1, %he1;
    mov.b32 {%he2, %he3}, %hwp0; cvt.f32.f16 %wu0, %he2; cvt.f32.f16 %wu1, %he3;
    mov.b32 {%he4, %he5}, %hwp1; cvt.f32.f16 %wu2, %he4; cvt.f32.f16 %wu3, %he5;
    mul.f32 %wg0, %wg0, %fsg; mul.f32 %wg1, %wg1, %fsg; mul.f32 %wg2, %wg2, %fsg; mul.f32 %wg3, %wg3, %fsg;
    mul.f32 %wu0, %wu0, %fsu; mul.f32 %wu1, %wu1, %fsu; mul.f32 %wu2, %wu2, %fsu; mul.f32 %wu3, %wu3, %fsu;

    ld.global.v4.f32 {%fx0, %fx1, %fx2, %fx3}, [%rd_x0]; add.u64 %rd_x0, %rd_x0, 512;
    fma.rn.f32 %fg0, %fx0, %wg0, %fg0; fma.rn.f32 %fg0, %fx1, %wg1, %fg0; fma.rn.f32 %fg0, %fx2, %wg2, %fg0; fma.rn.f32 %fg0, %fx3, %wg3, %fg0;
    fma.rn.f32 %fu0, %fx0, %wu0, %fu0; fma.rn.f32 %fu0, %fx1, %wu1, %fu0; fma.rn.f32 %fu0, %fx2, %wu2, %fu0; fma.rn.f32 %fu0, %fx3, %wu3, %fu0;
    @!%pt1 bra L_MMGU_KN;
    ld.global.v4.f32 {%fx0, %fx1, %fx2, %fx3}, [%rd_x1]; add.u64 %rd_x1, %rd_x1, 512;
    fma.rn.f32 %fg1, %fx0, %wg0, %fg1; fma.rn.f32 %fg1, %fx1, %wg1, %fg1; fma.rn.f32 %fg1, %fx2, %wg2, %fg1; fma.rn.f32 %fg1, %fx3, %wg3, %fg1;
    fma.rn.f32 %fu1, %fx0, %wu0, %fu1; fma.rn.f32 %fu1, %fx1, %wu1, %fu1; fma.rn.f32 %fu1, %fx2, %wu2, %fu1; fma.rn.f32 %fu1, %fx3, %wu3, %fu1;
    @!%pt2 bra L_MMGU_KN;
    ld.global.v4.f32 {%fx0, %fx1, %fx2, %fx3}, [%rd_x2]; add.u64 %rd_x2, %rd_x2, 512;
    fma.rn.f32 %fg2, %fx0, %wg0, %fg2; fma.rn.f32 %fg2, %fx1, %wg1, %fg2; fma.rn.f32 %fg2, %fx2, %wg2, %fg2; fma.rn.f32 %fg2, %fx3, %wg3, %fg2;
    fma.rn.f32 %fu2, %fx0, %wu0, %fu2; fma.rn.f32 %fu2, %fx1, %wu1, %fu2; fma.rn.f32 %fu2, %fx2, %wu2, %fu2; fma.rn.f32 %fu2, %fx3, %wu3, %fu2;
    @!%pt3 bra L_MMGU_KN;
    ld.global.v4.f32 {%fx0, %fx1, %fx2, %fx3}, [%rd_x3]; add.u64 %rd_x3, %rd_x3, 512;
    fma.rn.f32 %fg3, %fx0, %wg0, %fg3; fma.rn.f32 %fg3, %fx1, %wg1, %fg3; fma.rn.f32 %fg3, %fx2, %wg2, %fg3; fma.rn.f32 %fg3, %fx3, %wg3, %fg3;
    fma.rn.f32 %fu3, %fx0, %wu0, %fu3; fma.rn.f32 %fu3, %fx1, %wu1, %fu3; fma.rn.f32 %fu3, %fx2, %wu2, %fu3; fma.rn.f32 %fu3, %fx3, %wu3, %fu3;
L_MMGU_KN:
    add.u32 %r_kb, %r_kb, 1;
    bra L_MMGU_KB;

L_MMGU_RED:
    shfl.sync.bfly.b32 %ft0, %fg0, 16, 0x1f, 0xffffffff; add.f32 %fg0, %fg0, %ft0;
    shfl.sync.bfly.b32 %ft1, %fu0, 16, 0x1f, 0xffffffff; add.f32 %fu0, %fu0, %ft1;
    shfl.sync.bfly.b32 %ft0, %fg0,  8, 0x1f, 0xffffffff; add.f32 %fg0, %fg0, %ft0;
    shfl.sync.bfly.b32 %ft1, %fu0,  8, 0x1f, 0xffffffff; add.f32 %fu0, %fu0, %ft1;
    shfl.sync.bfly.b32 %ft0, %fg0,  4, 0x1f, 0xffffffff; add.f32 %fg0, %fg0, %ft0;
    shfl.sync.bfly.b32 %ft1, %fu0,  4, 0x1f, 0xffffffff; add.f32 %fu0, %fu0, %ft1;
    shfl.sync.bfly.b32 %ft0, %fg0,  2, 0x1f, 0xffffffff; add.f32 %fg0, %fg0, %ft0;
    shfl.sync.bfly.b32 %ft1, %fu0,  2, 0x1f, 0xffffffff; add.f32 %fu0, %fu0, %ft1;
    shfl.sync.bfly.b32 %ft0, %fg0,  1, 0x1f, 0xffffffff; add.f32 %fg0, %fg0, %ft0;
    shfl.sync.bfly.b32 %ft1, %fu0,  1, 0x1f, 0xffffffff; add.f32 %fu0, %fu0, %ft1;
    @!%p_l0 bra L_MMGU_S0;
    mul.f32 %ft0, %fg0, 0fBFB8AA3B; ex2.approx.f32 %ft0, %ft0; add.f32 %ft0, %ft0, 1.0;
    div.rn.f32 %ft0, %fg0, %ft0; mul.f32 %ft0, %ft0, %fu0;
    mul.wide.u32 %rd_o, %r_s0, %r_I; cvt.u64.u32 %rd_t, %r_row; add.u64 %rd_o, %rd_o, %rd_t;
    shl.b64 %rd_o, %rd_o, 2; add.u64 %rd_o, %rd_act, %rd_o;
    st.global.f32 [%rd_o], %ft0;
L_MMGU_S0:
    @!%pt1 bra L_MMGU_TN;
    shfl.sync.bfly.b32 %ft0, %fg1, 16, 0x1f, 0xffffffff; add.f32 %fg1, %fg1, %ft0;
    shfl.sync.bfly.b32 %ft1, %fu1, 16, 0x1f, 0xffffffff; add.f32 %fu1, %fu1, %ft1;
    shfl.sync.bfly.b32 %ft0, %fg1,  8, 0x1f, 0xffffffff; add.f32 %fg1, %fg1, %ft0;
    shfl.sync.bfly.b32 %ft1, %fu1,  8, 0x1f, 0xffffffff; add.f32 %fu1, %fu1, %ft1;
    shfl.sync.bfly.b32 %ft0, %fg1,  4, 0x1f, 0xffffffff; add.f32 %fg1, %fg1, %ft0;
    shfl.sync.bfly.b32 %ft1, %fu1,  4, 0x1f, 0xffffffff; add.f32 %fu1, %fu1, %ft1;
    shfl.sync.bfly.b32 %ft0, %fg1,  2, 0x1f, 0xffffffff; add.f32 %fg1, %fg1, %ft0;
    shfl.sync.bfly.b32 %ft1, %fu1,  2, 0x1f, 0xffffffff; add.f32 %fu1, %fu1, %ft1;
    shfl.sync.bfly.b32 %ft0, %fg1,  1, 0x1f, 0xffffffff; add.f32 %fg1, %fg1, %ft0;
    shfl.sync.bfly.b32 %ft1, %fu1,  1, 0x1f, 0xffffffff; add.f32 %fu1, %fu1, %ft1;
    @!%p_l0 bra L_MMGU_S1;
    mul.f32 %ft0, %fg1, 0fBFB8AA3B; ex2.approx.f32 %ft0, %ft0; add.f32 %ft0, %ft0, 1.0;
    div.rn.f32 %ft0, %fg1, %ft0; mul.f32 %ft0, %ft0, %fu1;
    mul.wide.u32 %rd_o, %r_s1, %r_I; cvt.u64.u32 %rd_t, %r_row; add.u64 %rd_o, %rd_o, %rd_t;
    shl.b64 %rd_o, %rd_o, 2; add.u64 %rd_o, %rd_act, %rd_o;
    st.global.f32 [%rd_o], %ft0;
L_MMGU_S1:
    @!%pt2 bra L_MMGU_TN;
    shfl.sync.bfly.b32 %ft0, %fg2, 16, 0x1f, 0xffffffff; add.f32 %fg2, %fg2, %ft0;
    shfl.sync.bfly.b32 %ft1, %fu2, 16, 0x1f, 0xffffffff; add.f32 %fu2, %fu2, %ft1;
    shfl.sync.bfly.b32 %ft0, %fg2,  8, 0x1f, 0xffffffff; add.f32 %fg2, %fg2, %ft0;
    shfl.sync.bfly.b32 %ft1, %fu2,  8, 0x1f, 0xffffffff; add.f32 %fu2, %fu2, %ft1;
    shfl.sync.bfly.b32 %ft0, %fg2,  4, 0x1f, 0xffffffff; add.f32 %fg2, %fg2, %ft0;
    shfl.sync.bfly.b32 %ft1, %fu2,  4, 0x1f, 0xffffffff; add.f32 %fu2, %fu2, %ft1;
    shfl.sync.bfly.b32 %ft0, %fg2,  2, 0x1f, 0xffffffff; add.f32 %fg2, %fg2, %ft0;
    shfl.sync.bfly.b32 %ft1, %fu2,  2, 0x1f, 0xffffffff; add.f32 %fu2, %fu2, %ft1;
    shfl.sync.bfly.b32 %ft0, %fg2,  1, 0x1f, 0xffffffff; add.f32 %fg2, %fg2, %ft0;
    shfl.sync.bfly.b32 %ft1, %fu2,  1, 0x1f, 0xffffffff; add.f32 %fu2, %fu2, %ft1;
    @!%p_l0 bra L_MMGU_S2;
    mul.f32 %ft0, %fg2, 0fBFB8AA3B; ex2.approx.f32 %ft0, %ft0; add.f32 %ft0, %ft0, 1.0;
    div.rn.f32 %ft0, %fg2, %ft0; mul.f32 %ft0, %ft0, %fu2;
    mul.wide.u32 %rd_o, %r_s2, %r_I; cvt.u64.u32 %rd_t, %r_row; add.u64 %rd_o, %rd_o, %rd_t;
    shl.b64 %rd_o, %rd_o, 2; add.u64 %rd_o, %rd_act, %rd_o;
    st.global.f32 [%rd_o], %ft0;
L_MMGU_S2:
    @!%pt3 bra L_MMGU_TN;
    shfl.sync.bfly.b32 %ft0, %fg3, 16, 0x1f, 0xffffffff; add.f32 %fg3, %fg3, %ft0;
    shfl.sync.bfly.b32 %ft1, %fu3, 16, 0x1f, 0xffffffff; add.f32 %fu3, %fu3, %ft1;
    shfl.sync.bfly.b32 %ft0, %fg3,  8, 0x1f, 0xffffffff; add.f32 %fg3, %fg3, %ft0;
    shfl.sync.bfly.b32 %ft1, %fu3,  8, 0x1f, 0xffffffff; add.f32 %fu3, %fu3, %ft1;
    shfl.sync.bfly.b32 %ft0, %fg3,  4, 0x1f, 0xffffffff; add.f32 %fg3, %fg3, %ft0;
    shfl.sync.bfly.b32 %ft1, %fu3,  4, 0x1f, 0xffffffff; add.f32 %fu3, %fu3, %ft1;
    shfl.sync.bfly.b32 %ft0, %fg3,  2, 0x1f, 0xffffffff; add.f32 %fg3, %fg3, %ft0;
    shfl.sync.bfly.b32 %ft1, %fu3,  2, 0x1f, 0xffffffff; add.f32 %fu3, %fu3, %ft1;
    shfl.sync.bfly.b32 %ft0, %fg3,  1, 0x1f, 0xffffffff; add.f32 %fg3, %fg3, %ft0;
    shfl.sync.bfly.b32 %ft1, %fu3,  1, 0x1f, 0xffffffff; add.f32 %fu3, %fu3, %ft1;
    @!%p_l0 bra L_MMGU_S3;
    mul.f32 %ft0, %fg3, 0fBFB8AA3B; ex2.approx.f32 %ft0, %ft0; add.f32 %ft0, %ft0, 1.0;
    div.rn.f32 %ft0, %fg3, %ft0; mul.f32 %ft0, %ft0, %fu3;
    mul.wide.u32 %rd_o, %r_s3, %r_I; cvt.u64.u32 %rd_t, %r_row; add.u64 %rd_o, %rd_o, %rd_t;
    shl.b64 %rd_o, %rd_o, 2; add.u64 %rd_o, %rd_act, %rd_o;
    st.global.f32 [%rd_o], %ft0;
L_MMGU_S3:
L_MMGU_TN:
    add.u32 %r_t0, %r_t0, 4;
    bra L_MMGU_TB;

L_MMGU_DONE:
    // @PDL_LAUNCH
L_MMGU_EXIT:
    ret;
}

// ============================================================================
// 21. q4_monomoe_fp8_down_f32 (V11.11 MonoMoE 0-ULP BI64 Decode 2-Row/Warp Down!)
//     Reads d_act[slot, I] F32 ONCE per 2 output rows (r0, r1) & up to 4 tokens!
//     Multiplies by routing weight and writes coalesced v2.f32 -> d_tmp_out!
//     Grid: (H/8, grid_y, 1), Block: (128, 1, 1) (4 warps = 8 output rows/CTA).
// ============================================================================
.visible .entry q4_monomoe_fp8_down_f32(
    .param .u64 p_act,
    .param .u64 p_slab,
    .param .u64 p_bucket_pos,
    .param .u64 p_bucket_w,
    .param .u64 p_bucket_cnt,
    .param .u64 p_tmp_out,
    .param .u64 p_stride,
    .param .u64 p_off_dw,
    .param .u64 p_off_ds,
    .param .u32 p_H,
    .param .u32 p_I,
    .param .u32 p_max_m
)
{
    .reg .pred %p<6>, %pt<4>, %p_l0;
    .reg .b16  %he<6>;
    .reg .b32  %hwp<2>;
    .reg .u32  %r_H, %r_I, %r_mm, %r_tid, %r_w, %r_l, %r_row, %r_e, %r_cnt, %r_nb, %r_rb;
    .reg .u32  %r_t0, %r_rem, %r_kb, %r_ra, %r_rbw, %r_s0, %r_s1, %r_s2, %r_s3, %r_tmp;
    .reg .u64  %rd_act, %rd_sl, %rd_bp, %rd_bw, %rd_bc, %rd_tmp, %rd_st, %rd_eb, %rd_o, %rd_t;
    .reg .u64  %rd_wa0, %rd_wb0, %rd_ds0, %rd_wa, %rd_wb, %rd_ds;
    .reg .u64  %rd_a0, %rd_a1, %rd_a2, %rd_a3, %rd_l16;
    .reg .f32  %fa<4>, %fb<4>, %wa<4>, %wb<4>, %fx<4>, %rw<4>, %fsd, %ft<2>;

    ld.param.u64 %rd_act, [p_act];
    ld.param.u64 %rd_sl,  [p_slab];
    ld.param.u64 %rd_bp,  [p_bucket_pos];
    ld.param.u64 %rd_bw,  [p_bucket_w];
    ld.param.u64 %rd_bc,  [p_bucket_cnt];
    ld.param.u64 %rd_tmp, [p_tmp_out];
    ld.param.u64 %rd_st,  [p_stride];
    ld.param.u32 %r_H,    [p_H];
    ld.param.u32 %r_I,    [p_I];
    ld.param.u32 %r_mm,   [p_max_m];

    mov.u32 %r_tid, %tid.x;
    shr.u32 %r_w, %r_tid, 5;
    and.b32 %r_l, %r_tid, 31;
    setp.eq.u32 %p_l0, %r_l, 0;
    mov.u32 %r_row, %ctaid.x; shl.b32 %r_row, %r_row, 3; shl.b32 %r_tmp, %r_w, 1; add.u32 %r_row, %r_row, %r_tmp;
    setp.ge.u32 %p0, %r_row, %r_H;
    @%p0 bra L_MMDN_EXIT;

    // @PDL_WAIT
    mov.u32 %r_tmp, %ctaid.y; add.u32 %r_tmp, %r_tmp, 256;
    cvt.u64.u32 %rd_t, %r_tmp; shl.b64 %rd_t, %rd_t, 2; add.u64 %rd_t, %rd_bc, %rd_t;
    ld.global.u32 %r_e, [%rd_t];
    setp.ge.u32 %p0, %r_e, 256;
    @%p0 bra L_MMDN_EXIT;
    cvt.u64.u32 %rd_t, %r_e; shl.b64 %rd_t, %rd_t, 2; add.u64 %rd_t, %rd_bc, %rd_t;
    ld.global.u32 %r_cnt, [%rd_t];
    setp.eq.u32 %p0, %r_cnt, 0;
    @%p0 bra L_MMDN_EXIT;

    cvt.u64.u32 %rd_t, %r_e; mul.lo.u64 %rd_eb, %rd_t, %rd_st; add.u64 %rd_eb, %rd_sl, %rd_eb;
    shr.u32 %r_nb, %r_I, 7;
    shr.u32 %r_rb, %r_row, 7;

    ld.param.u64 %rd_t, [p_off_dw]; add.u64 %rd_wa0, %rd_eb, %rd_t;
    mul.wide.u32 %rd_t, %r_row, %r_I; add.u64 %rd_wa0, %rd_wa0, %rd_t;
    shl.b32 %r_tmp, %r_l, 2; cvt.u64.u32 %rd_t, %r_tmp; add.u64 %rd_wa0, %rd_wa0, %rd_t;
    cvt.u64.u32 %rd_t, %r_I; add.u64 %rd_wb0, %rd_wa0, %rd_t; // row r0 + 1

    ld.param.u64 %rd_t, [p_off_ds]; add.u64 %rd_ds0, %rd_eb, %rd_t;
    mul.wide.u32 %rd_t, %r_rb, %r_nb; shl.b64 %rd_t, %rd_t, 2; add.u64 %rd_ds0, %rd_ds0, %rd_t;

    mul.wide.u32 %rd_t, %r_e, %r_mm; shl.b64 %rd_t, %rd_t, 2;
    add.u64 %rd_bp, %rd_bp, %rd_t; add.u64 %rd_bw, %rd_bw, %rd_t;
    shl.b32 %r_tmp, %r_l, 4; cvt.u64.u32 %rd_l16, %r_tmp;

    mov.u32 %r_t0, 0;
L_MMDN_TB:
    setp.ge.u32 %p0, %r_t0, %r_cnt;
    @%p0 bra L_MMDN_DONE;
    sub.u32 %r_rem, %r_cnt, %r_t0;
    setp.gt.u32 %pt1, %r_rem, 1;
    setp.gt.u32 %pt2, %r_rem, 2;
    setp.gt.u32 %pt3, %r_rem, 3;

    cvt.u64.u32 %rd_t, %r_t0; shl.b64 %rd_t, %rd_t, 2;
    add.u64 %rd_o, %rd_bp, %rd_t;
    ld.global.u32 %r_s0, [%rd_o + 0];
    mov.u32 %r_s1, %r_s0; mov.u32 %r_s2, %r_s0; mov.u32 %r_s3, %r_s0;
    @%pt1 ld.global.u32 %r_s1, [%rd_o + 4];
    @%pt2 ld.global.u32 %r_s2, [%rd_o + 8];
    @%pt3 ld.global.u32 %r_s3, [%rd_o + 12];
    add.u64 %rd_o, %rd_bw, %rd_t;
    ld.global.f32 %rw0, [%rd_o + 0];
    mov.f32 %rw1, %rw0; mov.f32 %rw2, %rw0; mov.f32 %rw3, %rw0;
    @%pt1 ld.global.f32 %rw1, [%rd_o + 4];
    @%pt2 ld.global.f32 %rw2, [%rd_o + 8];
    @%pt3 ld.global.f32 %rw3, [%rd_o + 12];

    mul.wide.u32 %rd_a0, %r_s0, %r_I; shl.b64 %rd_a0, %rd_a0, 2; add.u64 %rd_a0, %rd_act, %rd_a0; add.u64 %rd_a0, %rd_a0, %rd_l16;
    mul.wide.u32 %rd_a1, %r_s1, %r_I; shl.b64 %rd_a1, %rd_a1, 2; add.u64 %rd_a1, %rd_act, %rd_a1; add.u64 %rd_a1, %rd_a1, %rd_l16;
    mul.wide.u32 %rd_a2, %r_s2, %r_I; shl.b64 %rd_a2, %rd_a2, 2; add.u64 %rd_a2, %rd_act, %rd_a2; add.u64 %rd_a2, %rd_a2, %rd_l16;
    mul.wide.u32 %rd_a3, %r_s3, %r_I; shl.b64 %rd_a3, %rd_a3, 2; add.u64 %rd_a3, %rd_act, %rd_a3; add.u64 %rd_a3, %rd_a3, %rd_l16;

    mov.u64 %rd_wa, %rd_wa0; mov.u64 %rd_wb, %rd_wb0; mov.u64 %rd_ds, %rd_ds0;
    mov.f32 %fa0, 0.0; mov.f32 %fa1, 0.0; mov.f32 %fa2, 0.0; mov.f32 %fa3, 0.0;
    mov.f32 %fb0, 0.0; mov.f32 %fb1, 0.0; mov.f32 %fb2, 0.0; mov.f32 %fb3, 0.0;

    mov.u32 %r_kb, 0;
L_MMDN_KB:
    setp.ge.u32 %p1, %r_kb, %r_nb;
    @%p1 bra L_MMDN_RED;
    ld.global.nc.u32 %r_ra,  [%rd_wa]; add.u64 %rd_wa, %rd_wa, 128;
    ld.global.nc.u32 %r_rbw, [%rd_wb]; add.u64 %rd_wb, %rd_wb, 128;
    ld.global.nc.f32 %fsd,   [%rd_ds]; add.u64 %rd_ds, %rd_ds, 4;
    mov.b32 {%he0, %he1}, %r_ra;
    cvt.rn.f16x2.e4m3x2 %hwp0, %he0; cvt.rn.f16x2.e4m3x2 %hwp1, %he1;
    mov.b32 {%he2, %he3}, %hwp0; cvt.f32.f16 %wa0, %he2; cvt.f32.f16 %wa1, %he3;
    mov.b32 {%he4, %he5}, %hwp1; cvt.f32.f16 %wa2, %he4; cvt.f32.f16 %wa3, %he5;
    mov.b32 {%he0, %he1}, %r_rbw;
    cvt.rn.f16x2.e4m3x2 %hwp0, %he0; cvt.rn.f16x2.e4m3x2 %hwp1, %he1;
    mov.b32 {%he2, %he3}, %hwp0; cvt.f32.f16 %wb0, %he2; cvt.f32.f16 %wb1, %he3;
    mov.b32 {%he4, %he5}, %hwp1; cvt.f32.f16 %wb2, %he4; cvt.f32.f16 %wb3, %he5;
    mul.f32 %wa0, %wa0, %fsd; mul.f32 %wa1, %wa1, %fsd; mul.f32 %wa2, %wa2, %fsd; mul.f32 %wa3, %wa3, %fsd;
    mul.f32 %wb0, %wb0, %fsd; mul.f32 %wb1, %wb1, %fsd; mul.f32 %wb2, %wb2, %fsd; mul.f32 %wb3, %wb3, %fsd;

    ld.global.v4.f32 {%fx0, %fx1, %fx2, %fx3}, [%rd_a0]; add.u64 %rd_a0, %rd_a0, 512;
    fma.rn.f32 %fa0, %fx0, %wa0, %fa0; fma.rn.f32 %fa0, %fx1, %wa1, %fa0; fma.rn.f32 %fa0, %fx2, %wa2, %fa0; fma.rn.f32 %fa0, %fx3, %wa3, %fa0;
    fma.rn.f32 %fb0, %fx0, %wb0, %fb0; fma.rn.f32 %fb0, %fx1, %wb1, %fb0; fma.rn.f32 %fb0, %fx2, %wb2, %fb0; fma.rn.f32 %fb0, %fx3, %wb3, %fb0;
    @!%pt1 bra L_MMDN_KN;
    ld.global.v4.f32 {%fx0, %fx1, %fx2, %fx3}, [%rd_a1]; add.u64 %rd_a1, %rd_a1, 512;
    fma.rn.f32 %fa1, %fx0, %wa0, %fa1; fma.rn.f32 %fa1, %fx1, %wa1, %fa1; fma.rn.f32 %fa1, %fx2, %wa2, %fa1; fma.rn.f32 %fa1, %fx3, %wa3, %fa1;
    fma.rn.f32 %fb1, %fx0, %wb0, %fb1; fma.rn.f32 %fb1, %fx1, %wb1, %fb1; fma.rn.f32 %fb1, %fx2, %wb2, %fb1; fma.rn.f32 %fb1, %fx3, %wb3, %fb1;
    @!%pt2 bra L_MMDN_KN;
    ld.global.v4.f32 {%fx0, %fx1, %fx2, %fx3}, [%rd_a2]; add.u64 %rd_a2, %rd_a2, 512;
    fma.rn.f32 %fa2, %fx0, %wa0, %fa2; fma.rn.f32 %fa2, %fx1, %wa1, %fa2; fma.rn.f32 %fa2, %fx2, %wa2, %fa2; fma.rn.f32 %fa2, %fx3, %wa3, %fa2;
    fma.rn.f32 %fb2, %fx0, %wb0, %fb2; fma.rn.f32 %fb2, %fx1, %wb1, %fb2; fma.rn.f32 %fb2, %fx2, %wb2, %fb2; fma.rn.f32 %fb2, %fx3, %wb3, %fb2;
    @!%pt3 bra L_MMDN_KN;
    ld.global.v4.f32 {%fx0, %fx1, %fx2, %fx3}, [%rd_a3]; add.u64 %rd_a3, %rd_a3, 512;
    fma.rn.f32 %fa3, %fx0, %wa0, %fa3; fma.rn.f32 %fa3, %fx1, %wa1, %fa3; fma.rn.f32 %fa3, %fx2, %wa2, %fa3; fma.rn.f32 %fa3, %fx3, %wa3, %fa3;
    fma.rn.f32 %fb3, %fx0, %wb0, %fb3; fma.rn.f32 %fb3, %fx1, %wb1, %fb3; fma.rn.f32 %fb3, %fx2, %wb2, %fb3; fma.rn.f32 %fb3, %fx3, %wb3, %fb3;
L_MMDN_KN:
    add.u32 %r_kb, %r_kb, 1;
    bra L_MMDN_KB;

L_MMDN_RED:
    shfl.sync.bfly.b32 %ft0, %fa0, 16, 0x1f, 0xffffffff; add.f32 %fa0, %fa0, %ft0;
    shfl.sync.bfly.b32 %ft1, %fb0, 16, 0x1f, 0xffffffff; add.f32 %fb0, %fb0, %ft1;
    shfl.sync.bfly.b32 %ft0, %fa0,  8, 0x1f, 0xffffffff; add.f32 %fa0, %fa0, %ft0;
    shfl.sync.bfly.b32 %ft1, %fb0,  8, 0x1f, 0xffffffff; add.f32 %fb0, %fb0, %ft1;
    shfl.sync.bfly.b32 %ft0, %fa0,  4, 0x1f, 0xffffffff; add.f32 %fa0, %fa0, %ft0;
    shfl.sync.bfly.b32 %ft1, %fb0,  4, 0x1f, 0xffffffff; add.f32 %fb0, %fb0, %ft1;
    shfl.sync.bfly.b32 %ft0, %fa0,  2, 0x1f, 0xffffffff; add.f32 %fa0, %fa0, %ft0;
    shfl.sync.bfly.b32 %ft1, %fb0,  2, 0x1f, 0xffffffff; add.f32 %fb0, %fb0, %ft1;
    shfl.sync.bfly.b32 %ft0, %fa0,  1, 0x1f, 0xffffffff; add.f32 %fa0, %fa0, %ft0;
    shfl.sync.bfly.b32 %ft1, %fb0,  1, 0x1f, 0xffffffff; add.f32 %fb0, %fb0, %ft1;
    @!%p_l0 bra L_MMDN_S0;
    mul.f32 %fa0, %fa0, %rw0; mul.f32 %fb0, %fb0, %rw0;
    mul.wide.u32 %rd_o, %r_s0, %r_H; cvt.u64.u32 %rd_t, %r_row; add.u64 %rd_o, %rd_o, %rd_t;
    shl.b64 %rd_o, %rd_o, 2; add.u64 %rd_o, %rd_tmp, %rd_o;
    st.global.v2.f32 [%rd_o], {%fa0, %fb0};
L_MMDN_S0:
    @!%pt1 bra L_MMDN_TN;
    shfl.sync.bfly.b32 %ft0, %fa1, 16, 0x1f, 0xffffffff; add.f32 %fa1, %fa1, %ft0;
    shfl.sync.bfly.b32 %ft1, %fb1, 16, 0x1f, 0xffffffff; add.f32 %fb1, %fb1, %ft1;
    shfl.sync.bfly.b32 %ft0, %fa1,  8, 0x1f, 0xffffffff; add.f32 %fa1, %fa1, %ft0;
    shfl.sync.bfly.b32 %ft1, %fb1,  8, 0x1f, 0xffffffff; add.f32 %fb1, %fb1, %ft1;
    shfl.sync.bfly.b32 %ft0, %fa1,  4, 0x1f, 0xffffffff; add.f32 %fa1, %fa1, %ft0;
    shfl.sync.bfly.b32 %ft1, %fb1,  4, 0x1f, 0xffffffff; add.f32 %fb1, %fb1, %ft1;
    shfl.sync.bfly.b32 %ft0, %fa1,  2, 0x1f, 0xffffffff; add.f32 %fa1, %fa1, %ft0;
    shfl.sync.bfly.b32 %ft1, %fb1,  2, 0x1f, 0xffffffff; add.f32 %fb1, %fb1, %ft1;
    shfl.sync.bfly.b32 %ft0, %fa1,  1, 0x1f, 0xffffffff; add.f32 %fa1, %fa1, %ft0;
    shfl.sync.bfly.b32 %ft1, %fb1,  1, 0x1f, 0xffffffff; add.f32 %fb1, %fb1, %ft1;
    @!%p_l0 bra L_MMDN_S1;
    mul.f32 %fa1, %fa1, %rw1; mul.f32 %fb1, %fb1, %rw1;
    mul.wide.u32 %rd_o, %r_s1, %r_H; cvt.u64.u32 %rd_t, %r_row; add.u64 %rd_o, %rd_o, %rd_t;
    shl.b64 %rd_o, %rd_o, 2; add.u64 %rd_o, %rd_tmp, %rd_o;
    st.global.v2.f32 [%rd_o], {%fa1, %fb1};
L_MMDN_S1:
    @!%pt2 bra L_MMDN_TN;
    shfl.sync.bfly.b32 %ft0, %fa2, 16, 0x1f, 0xffffffff; add.f32 %fa2, %fa2, %ft0;
    shfl.sync.bfly.b32 %ft1, %fb2, 16, 0x1f, 0xffffffff; add.f32 %fb2, %fb2, %ft1;
    shfl.sync.bfly.b32 %ft0, %fa2,  8, 0x1f, 0xffffffff; add.f32 %fa2, %fa2, %ft0;
    shfl.sync.bfly.b32 %ft1, %fb2,  8, 0x1f, 0xffffffff; add.f32 %fb2, %fb2, %ft1;
    shfl.sync.bfly.b32 %ft0, %fa2,  4, 0x1f, 0xffffffff; add.f32 %fa2, %fa2, %ft0;
    shfl.sync.bfly.b32 %ft1, %fb2,  4, 0x1f, 0xffffffff; add.f32 %fb2, %fb2, %ft1;
    shfl.sync.bfly.b32 %ft0, %fa2,  2, 0x1f, 0xffffffff; add.f32 %fa2, %fa2, %ft0;
    shfl.sync.bfly.b32 %ft1, %fb2,  2, 0x1f, 0xffffffff; add.f32 %fb2, %fb2, %ft1;
    shfl.sync.bfly.b32 %ft0, %fa2,  1, 0x1f, 0xffffffff; add.f32 %fa2, %fa2, %ft0;
    shfl.sync.bfly.b32 %ft1, %fb2,  1, 0x1f, 0xffffffff; add.f32 %fb2, %fb2, %ft1;
    @!%p_l0 bra L_MMDN_S2;
    mul.f32 %fa2, %fa2, %rw2; mul.f32 %fb2, %fb2, %rw2;
    mul.wide.u32 %rd_o, %r_s2, %r_H; cvt.u64.u32 %rd_t, %r_row; add.u64 %rd_o, %rd_o, %rd_t;
    shl.b64 %rd_o, %rd_o, 2; add.u64 %rd_o, %rd_tmp, %rd_o;
    st.global.v2.f32 [%rd_o], {%fa2, %fb2};
L_MMDN_S2:
    @!%pt3 bra L_MMDN_TN;
    shfl.sync.bfly.b32 %ft0, %fa3, 16, 0x1f, 0xffffffff; add.f32 %fa3, %fa3, %ft0;
    shfl.sync.bfly.b32 %ft1, %fb3, 16, 0x1f, 0xffffffff; add.f32 %fb3, %fb3, %ft1;
    shfl.sync.bfly.b32 %ft0, %fa3,  8, 0x1f, 0xffffffff; add.f32 %fa3, %fa3, %ft0;
    shfl.sync.bfly.b32 %ft1, %fb3,  8, 0x1f, 0xffffffff; add.f32 %fb3, %fb3, %ft1;
    shfl.sync.bfly.b32 %ft0, %fa3,  4, 0x1f, 0xffffffff; add.f32 %fa3, %fa3, %ft0;
    shfl.sync.bfly.b32 %ft1, %fb3,  4, 0x1f, 0xffffffff; add.f32 %fb3, %fb3, %ft1;
    shfl.sync.bfly.b32 %ft0, %fa3,  2, 0x1f, 0xffffffff; add.f32 %fa3, %fa3, %ft0;
    shfl.sync.bfly.b32 %ft1, %fb3,  2, 0x1f, 0xffffffff; add.f32 %fb3, %fb3, %ft1;
    shfl.sync.bfly.b32 %ft0, %fa3,  1, 0x1f, 0xffffffff; add.f32 %fa3, %fa3, %ft0;
    shfl.sync.bfly.b32 %ft1, %fb3,  1, 0x1f, 0xffffffff; add.f32 %fb3, %fb3, %ft1;
    @!%p_l0 bra L_MMDN_S3;
    mul.f32 %fa3, %fa3, %rw3; mul.f32 %fb3, %fb3, %rw3;
    mul.wide.u32 %rd_o, %r_s3, %r_H; cvt.u64.u32 %rd_t, %r_row; add.u64 %rd_o, %rd_o, %rd_t;
    shl.b64 %rd_o, %rd_o, 2; add.u64 %rd_o, %rd_tmp, %rd_o;
    st.global.v2.f32 [%rd_o], {%fa3, %fb3};
L_MMDN_S3:
L_MMDN_TN:
    add.u32 %r_t0, %r_t0, 4;
    bra L_MMDN_TB;

L_MMDN_DONE:
    // @PDL_LAUNCH
L_MMDN_EXIT:
    ret;
}


// ============================================================================
// 15. q4_quant_f32_to_fp8_b128_scalar_f32 (V11.10 Fused FP8 Quant + Scalar Gate!)
//     K = 2048: 512 threads (16 warps x 128 elems) quantize 1 full token row to
//     E4M3 (0-ULP vs q4_quant_f32_to_fp8_b128!) AND compute dot(x, w_scalar_bf16)
//     (with optional sigmoid) in ONE single pass! Deletes 80-120 launches/step!
//     Grid: (M, 1, 1), Block: (512, 1, 1). 100% 0-ULP BI64!
// ============================================================================
.visible .entry q4_quant_f32_to_fp8_b128_scalar_f32(
    .param .u64 p_x,
    .param .u64 p_xq,
    .param .u64 p_xs,
    .param .u64 p_w_bf16,
    .param .u64 p_out_scalar,
    .param .u32 p_M,
    .param .u32 p_apply_sigmoid
)
{
    .shared .align 16 .f32 s_warp[16];
    .reg .pred %p<4>;
    .reg .b16  %he<2>;
    .reg .b32  %pk<2>;
    .reg .u32  %r<16>;
    .reg .u64  %rd<10>;
    .reg .f32  %f<14>;

    ld.param.u64 %rd0, [p_x];
    ld.param.u64 %rd1, [p_xq];
    ld.param.u64 %rd2, [p_xs];
    ld.param.u64 %rd3, [p_w_bf16];
    ld.param.u64 %rd4, [p_out_scalar];
    ld.param.u32 %r0,  [p_M];
    ld.param.u32 %r1,  [p_apply_sigmoid];

    mov.u32 %r2, %ctaid.x;                 // tok in 0..M-1
    setp.ge.u32 %p0, %r2, %r0;
    @%p0 bra L_QFS_EXIT;

    mov.u32 %r3, %tid.x;                   // 0..511
    shr.u32 %r4, %r3, 5;                   // warp = kb in 0..15
    and.b32 %r5, %r3, 31;                  // lane in 0..31
    shl.b32 %r6, %r3, 2;                   // col = tid * 4 in 0..2044

    // Load 4 floats of x[tok, col..col+3]
    shl.b32 %r7, %r2, 11; add.u32 %r7, %r7, %r6; // tok * 2048 + col
    cvt.u64.u32 %rd5, %r7;
    shl.b64 %rd6, %rd5, 2; add.u64 %rd6, %rd0, %rd6;
    // @PDL_WAIT
    ld.global.v4.f32 {%f0, %f1, %f2, %f3}, [%rd6];

    // Load 4 BF16 weights of w_scalar[col..col+3] and compute partial dot product!
    cvt.u64.u32 %rd7, %r6; shl.b64 %rd7, %rd7, 1; add.u64 %rd7, %rd3, %rd7;
    ld.global.nc.v2.u32 {%r8, %r9}, [%rd7];
    shl.b32 %r10, %r8, 16; mov.b32 %f8, %r10; mul.f32 %f12, %f0, %f8;
    and.b32 %r10, %r8, 0xFFFF0000; mov.b32 %f8, %r10; fma.rn.f32 %f12, %f1, %f8, %f12;
    shl.b32 %r10, %r9, 16; mov.b32 %f8, %r10; fma.rn.f32 %f12, %f2, %f8, %f12;
    and.b32 %r10, %r9, 0xFFFF0000; mov.b32 %f8, %r10; fma.rn.f32 %f12, %f3, %f8, %f12;

    // 1. Exact 0-ULP FP8 block-128 quantization within each warp!
    abs.f32 %f4, %f0; abs.f32 %f5, %f1; max.f32 %f4, %f4, %f5;
    abs.f32 %f5, %f2; abs.f32 %f6, %f3; max.f32 %f5, %f5, %f6;
    max.f32 %f4, %f4, %f5;
    shfl.sync.bfly.b32 %f5, %f4, 16, 0x1f, 0xffffffff; max.f32 %f4, %f4, %f5;
    shfl.sync.bfly.b32 %f5, %f4,  8, 0x1f, 0xffffffff; max.f32 %f4, %f4, %f5;
    shfl.sync.bfly.b32 %f5, %f4,  4, 0x1f, 0xffffffff; max.f32 %f4, %f4, %f5;
    shfl.sync.bfly.b32 %f5, %f4,  2, 0x1f, 0xffffffff; max.f32 %f4, %f4, %f5;
    shfl.sync.bfly.b32 %f5, %f4,  1, 0x1f, 0xffffffff; max.f32 %f4, %f4, %f5;

    mul.f32 %f5, %f4, 0f3B124925;
    setp.gt.f32 %p1, %f4, 0f00000000;
    div.rn.f32 %f6, 0f43E00000, %f4;
    selp.f32 %f6, %f6, 0.0, %p1;

    mul.f32 %f0, %f0, %f6; mul.f32 %f1, %f1, %f6;
    mul.f32 %f2, %f2, %f6; mul.f32 %f3, %f3, %f6;
    cvt.rn.satfinite.e4m3x2.f32 %he0, %f1, %f0;
    cvt.rn.satfinite.e4m3x2.f32 %he1, %f3, %f2;
    mov.b32 %pk0, {%he0, %he1};
    add.u64 %rd8, %rd1, %rd5;
    st.global.b32 [%rd8], %pk0;

    setp.eq.u32 %p2, %r5, 0;
    @%p2 shl.b32 %r11, %r2, 4;
    @%p2 add.u32 %r11, %r11, %r4;
    @%p2 cvt.u64.u32 %rd8, %r11;
    @%p2 shl.b64 %rd8, %rd8, 2;
    @%p2 add.u64 %rd8, %rd2, %rd8;
    @%p2 st.global.f32 [%rd8], %f5;

    // 2. Reduce scalar dot product across 16 warps -> out_scalar[tok]
    shfl.sync.bfly.b32 %f9, %f12, 16, 0x1f, 0xffffffff; add.f32 %f12, %f12, %f9;
    shfl.sync.bfly.b32 %f9, %f12,  8, 0x1f, 0xffffffff; add.f32 %f12, %f12, %f9;
    shfl.sync.bfly.b32 %f9, %f12,  4, 0x1f, 0xffffffff; add.f32 %f12, %f12, %f9;
    shfl.sync.bfly.b32 %f9, %f12,  2, 0x1f, 0xffffffff; add.f32 %f12, %f12, %f9;
    shfl.sync.bfly.b32 %f9, %f12,  1, 0x1f, 0xffffffff; add.f32 %f12, %f12, %f9;
    mov.u64 %rd9, s_warp; cvt.u64.u32 %rd8, %r4; shl.b64 %rd8, %rd8, 2; add.u64 %rd9, %rd9, %rd8;
    @%p2 st.shared.f32 [%rd9], %f12;
    bar.sync 0;
    // @PDL_LAUNCH

    setp.ne.u32 %p3, %r3, 0;
    @%p3 bra L_QFS_EXIT;
    ld.shared.f32 %f0, [s_warp +  0]; ld.shared.f32 %f1, [s_warp +  4]; add.f32 %f0, %f0, %f1;
    ld.shared.f32 %f2, [s_warp +  8]; ld.shared.f32 %f3, [s_warp + 12]; add.f32 %f2, %f2, %f3; add.f32 %f0, %f0, %f2;
    ld.shared.f32 %f4, [s_warp + 16]; ld.shared.f32 %f5, [s_warp + 20]; add.f32 %f4, %f4, %f5;
    ld.shared.f32 %f6, [s_warp + 24]; ld.shared.f32 %f7, [s_warp + 28]; add.f32 %f6, %f6, %f7; add.f32 %f4, %f4, %f6;
    add.f32 %f0, %f0, %f4;
    ld.shared.f32 %f8,  [s_warp + 32]; ld.shared.f32 %f9,  [s_warp + 36]; add.f32 %f8,  %f8,  %f9;
    ld.shared.f32 %f10, [s_warp + 40]; ld.shared.f32 %f11, [s_warp + 44]; add.f32 %f10, %f10, %f11; add.f32 %f8, %f8, %f10;
    ld.shared.f32 %f12, [s_warp + 48]; ld.shared.f32 %f13, [s_warp + 52]; add.f32 %f12, %f12, %f13;
    ld.shared.f32 %f1,  [s_warp + 56]; ld.shared.f32 %f2,  [s_warp + 60]; add.f32 %f1,  %f1,  %f2; add.f32 %f12, %f12, %f1;
    add.f32 %f8, %f8, %f12;
    add.f32 %f0, %f0, %f8;

    setp.ne.u32 %p1, %r1, 0;
    @!%p1 bra L_QFS_ST;
    mul.f32 %f1, %f0, 0fBFB8AA3B; ex2.approx.f32 %f1, %f1; add.f32 %f1, %f1, 1.0; rcp.approx.f32 %f0, %f1;
L_QFS_ST:
    cvt.u64.u32 %rd8, %r2; shl.b64 %rd8, %rd8, 2; add.u64 %rd8, %rd4, %rd8;
    st.global.f32 [%rd8], %f0;
L_QFS_EXIT:
    ret;
}

// ============================================================================
// q4_router_sk_topk_bucket_w8_f32
//   S3b v3 32-warp (1024-thread) 4-wide unrolled router SK-reduce + softmax + top-8
//   + 1024-thread 4-thread-per-expert warp-prefix-sum SMEM bucketing + ballot compaction.
//   Phase 1: 4-wide parallel split loads (exact ascending sum order).
//   Phase 2: 4 adjacent lanes per expert (e = tid>>2, q = tid&3), 4x fewer SMEM scan iters,
//   register-cached first 4 hits + 2-cycle warp shfl.up prefix sum. 0-ULP BI64 across B=1..=64.
// ============================================================================
.visible .entry q4_router_sk_topk_bucket_w8_f32(
    .param .u64 p_part_r,
    .param .u64 p_bucket_pairs,
    .param .u64 p_bucket_wts,
    .param .u64 p_bucket_cnt,
    .param .u32 p_M,
    .param .u32 p_max_m,
    .param .u32 p_sk,
    .param .u32 p_norm_topk
)
{
    .shared .align 16 .u32 s_eids[512];
    .shared .align 16 .f32 s_wts[512];
    .shared .align 16 .u32 s_act[256];
    .shared .align 16 .u32 s_wcnt[8];

    .reg .pred %p<12>;
    .reg .u32  %r<36>, %re<4>, %rh<4>;
    .reg .u64  %rd<22>;
    .reg .f32  %fv<8>, %fa<8>, %fb<8>, %fc<8>, %fd<8>, %f<10>;

    ld.param.u64 %rd0, [p_part_r];
    ld.param.u64 %rd1, [p_bucket_pairs];
    ld.param.u64 %rd2, [p_bucket_wts];
    ld.param.u64 %rd3, [p_bucket_cnt];
    ld.param.u32 %r0,  [p_M];
    ld.param.u32 %r1,  [p_max_m];
    ld.param.u32 %r2,  [p_sk];
    ld.param.u32 %r3,  [p_norm_topk];

    mov.u32 %r4, %tid.x;           // 0..1023
    shr.u32 %r5, %r4, 5;           // warp w in 0..31
    and.b32 %r6, %r4, 31;          // lane l in 0..31
    shl.b32 %r26, %r6, 2;          // lane * 4 in 0..124
    setp.eq.u32 %p0, %r6, 0;

    cvt.u64.u32 %rd4, %r0; shl.b64 %rd4, %rd4, 10; // split stride = M * 256 * 4
    shl.b64 %rd18, %rd4, 1;                         // 2 * stride
    add.u64 %rd19, %rd18, %rd4;                     // 3 * stride
    shl.b64 %rd20, %rd4, 2;                         // 4 * stride

    // @PDL_WAIT
    // Phase 1: 32 warps process m = w, w + 32, ... with 4-wide parallel split loads
    mov.u32 %r7, %r5;
L_RTBW8_M:
    setp.ge.u32 %p1, %r7, %r0;
    @%p1 bra L_RTBW8_SYNC;

    shl.b32 %r8, %r7, 8; add.u32 %r8, %r8, %r26;
    cvt.u64.u32 %rd5, %r8; shl.b64 %rd5, %rd5, 2; add.u64 %rd5, %rd0, %rd5;
    mov.u32 %r9, 0;
L_RTBW8_SK4:
    add.u32 %r12, %r9, 4;
    setp.gt.u32 %p2, %r12, %r2;
    @%p2 bra L_RTBW8_SK1;
    add.u64 %rd6, %rd5, %rd4; add.u64 %rd7, %rd5, %rd18; add.u64 %rd8, %rd5, %rd19;
    ld.global.v4.f32 {%fa0, %fa1, %fa2, %fa3}, [%rd5 +   0]; ld.global.v4.f32 {%fa4, %fa5, %fa6, %fa7}, [%rd5 + 512];
    ld.global.v4.f32 {%fb0, %fb1, %fb2, %fb3}, [%rd6 +   0]; ld.global.v4.f32 {%fb4, %fb5, %fb6, %fb7}, [%rd6 + 512];
    ld.global.v4.f32 {%fc0, %fc1, %fc2, %fc3}, [%rd7 +   0]; ld.global.v4.f32 {%fc4, %fc5, %fc6, %fc7}, [%rd7 + 512];
    ld.global.v4.f32 {%fd0, %fd1, %fd2, %fd3}, [%rd8 +   0]; ld.global.v4.f32 {%fd4, %fd5, %fd6, %fd7}, [%rd8 + 512];
    setp.eq.u32 %p3, %r9, 0;
    @%p3 bra L_RTBW8_F4;
    add.f32 %fv0, %fv0, %fa0; add.f32 %fv1, %fv1, %fa1; add.f32 %fv2, %fv2, %fa2; add.f32 %fv3, %fv3, %fa3;
    add.f32 %fv4, %fv4, %fa4; add.f32 %fv5, %fv5, %fa5; add.f32 %fv6, %fv6, %fa6; add.f32 %fv7, %fv7, %fa7;
    bra L_RTBW8_A3;
L_RTBW8_F4:
    mov.f32 %fv0, %fa0; mov.f32 %fv1, %fa1; mov.f32 %fv2, %fa2; mov.f32 %fv3, %fa3;
    mov.f32 %fv4, %fa4; mov.f32 %fv5, %fa5; mov.f32 %fv6, %fa6; mov.f32 %fv7, %fa7;
L_RTBW8_A3:
    add.f32 %fv0, %fv0, %fb0; add.f32 %fv1, %fv1, %fb1; add.f32 %fv2, %fv2, %fb2; add.f32 %fv3, %fv3, %fb3;
    add.f32 %fv4, %fv4, %fb4; add.f32 %fv5, %fv5, %fb5; add.f32 %fv6, %fv6, %fb6; add.f32 %fv7, %fv7, %fb7;
    add.f32 %fv0, %fv0, %fc0; add.f32 %fv1, %fv1, %fc1; add.f32 %fv2, %fv2, %fc2; add.f32 %fv3, %fv3, %fc3;
    add.f32 %fv4, %fv4, %fc4; add.f32 %fv5, %fv5, %fc5; add.f32 %fv6, %fv6, %fc6; add.f32 %fv7, %fv7, %fc7;
    add.f32 %fv0, %fv0, %fd0; add.f32 %fv1, %fv1, %fd1; add.f32 %fv2, %fv2, %fd2; add.f32 %fv3, %fv3, %fd3;
    add.f32 %fv4, %fv4, %fd4; add.f32 %fv5, %fv5, %fd5; add.f32 %fv6, %fv6, %fd6; add.f32 %fv7, %fv7, %fd7;
    add.u64 %rd5, %rd5, %rd20;
    add.u32 %r9, %r9, 4;
    bra L_RTBW8_SK4;
L_RTBW8_SK1:
    add.u32 %r12, %r9, 2;
    setp.gt.u32 %p2, %r12, %r2;
    @%p2 bra L_RTBW8_SK1_TAIL;
    add.u64 %rd6, %rd5, %rd4;
    ld.global.v4.f32 {%fa0, %fa1, %fa2, %fa3}, [%rd5 +   0]; ld.global.v4.f32 {%fa4, %fa5, %fa6, %fa7}, [%rd5 + 512];
    ld.global.v4.f32 {%fb0, %fb1, %fb2, %fb3}, [%rd6 +   0]; ld.global.v4.f32 {%fb4, %fb5, %fb6, %fb7}, [%rd6 + 512];
    setp.eq.u32 %p3, %r9, 0;
    @%p3 bra L_RTBW8_F2;
    add.f32 %fv0, %fv0, %fa0; add.f32 %fv1, %fv1, %fa1; add.f32 %fv2, %fv2, %fa2; add.f32 %fv3, %fv3, %fa3;
    add.f32 %fv4, %fv4, %fa4; add.f32 %fv5, %fv5, %fa5; add.f32 %fv6, %fv6, %fa6; add.f32 %fv7, %fv7, %fa7;
    bra L_RTBW8_A1;
L_RTBW8_F2:
    mov.f32 %fv0, %fa0; mov.f32 %fv1, %fa1; mov.f32 %fv2, %fa2; mov.f32 %fv3, %fa3;
    mov.f32 %fv4, %fa4; mov.f32 %fv5, %fa5; mov.f32 %fv6, %fa6; mov.f32 %fv7, %fa7;
L_RTBW8_A1:
    add.f32 %fv0, %fv0, %fb0; add.f32 %fv1, %fv1, %fb1; add.f32 %fv2, %fv2, %fb2; add.f32 %fv3, %fv3, %fb3;
    add.f32 %fv4, %fv4, %fb4; add.f32 %fv5, %fv5, %fb5; add.f32 %fv6, %fv6, %fb6; add.f32 %fv7, %fv7, %fb7;
    add.u64 %rd5, %rd5, %rd18;
    add.u32 %r9, %r9, 2;
L_RTBW8_SK1_TAIL:
    setp.ge.u32 %p2, %r9, %r2;
    @%p2 bra L_RTBW8_SM;
    ld.global.v4.f32 {%fa0, %fa1, %fa2, %fa3}, [%rd5 +   0];
    ld.global.v4.f32 {%fa4, %fa5, %fa6, %fa7}, [%rd5 + 512];
    setp.eq.u32 %p3, %r9, 0;
    @%p3 mov.f32 %fv0, %fa0; @!%p3 add.f32 %fv0, %fv0, %fa0;
    @%p3 mov.f32 %fv1, %fa1; @!%p3 add.f32 %fv1, %fv1, %fa1;
    @%p3 mov.f32 %fv2, %fa2; @!%p3 add.f32 %fv2, %fv2, %fa2;
    @%p3 mov.f32 %fv3, %fa3; @!%p3 add.f32 %fv3, %fv3, %fa3;
    @%p3 mov.f32 %fv4, %fa4; @!%p3 add.f32 %fv4, %fv4, %fa4;
    @%p3 mov.f32 %fv5, %fa5; @!%p3 add.f32 %fv5, %fv5, %fa5;
    @%p3 mov.f32 %fv6, %fa6; @!%p3 add.f32 %fv6, %fv6, %fa6;
    @%p3 mov.f32 %fv7, %fa7; @!%p3 add.f32 %fv7, %fv7, %fa7;
    add.u64 %rd5, %rd5, %rd4;
    add.u32 %r9, %r9, 1;
    bra L_RTBW8_SK1_TAIL;

L_RTBW8_SM:
    max.f32 %f0, %fv0, %fv1; max.f32 %f1, %fv2, %fv3; max.f32 %f0, %f0, %f1;
    max.f32 %f2, %fv4, %fv5; max.f32 %f3, %fv6, %fv7; max.f32 %f2, %f2, %f3;
    max.f32 %f0, %f0, %f2;
    shfl.sync.bfly.b32 %f1, %f0, 16, 0x1f, 0xffffffff; max.f32 %f0, %f0, %f1;
    shfl.sync.bfly.b32 %f1, %f0,  8, 0x1f, 0xffffffff; max.f32 %f0, %f0, %f1;
    shfl.sync.bfly.b32 %f1, %f0,  4, 0x1f, 0xffffffff; max.f32 %f0, %f0, %f1;
    shfl.sync.bfly.b32 %f1, %f0,  2, 0x1f, 0xffffffff; max.f32 %f0, %f0, %f1;
    shfl.sync.bfly.b32 %f1, %f0,  1, 0x1f, 0xffffffff; max.f32 %f0, %f0, %f1;

    sub.f32 %fv0, %fv0, %f0; mul.f32 %fv0, %fv0, 0f3FB8AA3B; ex2.approx.f32 %fv0, %fv0;
    sub.f32 %fv1, %fv1, %f0; mul.f32 %fv1, %fv1, 0f3FB8AA3B; ex2.approx.f32 %fv1, %fv1;
    sub.f32 %fv2, %fv2, %f0; mul.f32 %fv2, %fv2, 0f3FB8AA3B; ex2.approx.f32 %fv2, %fv2;
    sub.f32 %fv3, %fv3, %f0; mul.f32 %fv3, %fv3, 0f3FB8AA3B; ex2.approx.f32 %fv3, %fv3;
    sub.f32 %fv4, %fv4, %f0; mul.f32 %fv4, %fv4, 0f3FB8AA3B; ex2.approx.f32 %fv4, %fv4;
    sub.f32 %fv5, %fv5, %f0; mul.f32 %fv5, %fv5, 0f3FB8AA3B; ex2.approx.f32 %fv5, %fv5;
    sub.f32 %fv6, %fv6, %f0; mul.f32 %fv6, %fv6, 0f3FB8AA3B; ex2.approx.f32 %fv6, %fv6;
    sub.f32 %fv7, %fv7, %f0; mul.f32 %fv7, %fv7, 0f3FB8AA3B; ex2.approx.f32 %fv7, %fv7;

    add.f32 %f1, %fv0, %fv1; add.f32 %f2, %fv2, %fv3; add.f32 %f1, %f1, %f2;
    add.f32 %f3, %fv4, %fv5; add.f32 %f4, %fv6, %fv7; add.f32 %f3, %f3, %f4;
    add.f32 %f1, %f1, %f3;
    shfl.sync.bfly.b32 %f2, %f1, 16, 0x1f, 0xffffffff; add.f32 %f1, %f1, %f2;
    shfl.sync.bfly.b32 %f2, %f1,  8, 0x1f, 0xffffffff; add.f32 %f1, %f1, %f2;
    shfl.sync.bfly.b32 %f2, %f1,  4, 0x1f, 0xffffffff; add.f32 %f1, %f1, %f2;
    shfl.sync.bfly.b32 %f2, %f1,  2, 0x1f, 0xffffffff; add.f32 %f1, %f1, %f2;
    shfl.sync.bfly.b32 %f2, %f1,  1, 0x1f, 0xffffffff; add.f32 %f1, %f1, %f2;

    div.rn.f32 %fv0, %fv0, %f1; div.rn.f32 %fv1, %fv1, %f1;
    div.rn.f32 %fv2, %fv2, %f1; div.rn.f32 %fv3, %fv3, %f1;
    div.rn.f32 %fv4, %fv4, %f1; div.rn.f32 %fv5, %fv5, %f1;
    div.rn.f32 %fv6, %fv6, %f1; div.rn.f32 %fv7, %fv7, %f1;

    shl.b32 %r10, %r7, 3;
    mov.f32 %f9, 0.0;
    mov.u32 %r11, 0;
L_RTBW8_K8:
    setp.ge.u32 %p2, %r11, 8;
    @%p2 bra L_RTBW8_NORM;
    mov.f32 %f4, %fv0; mov.u32 %r12, %r26;
    setp.gt.f32 %p3, %fv1, %f4; add.u32 %r13, %r26,   1; selp.f32 %f4, %fv1, %f4, %p3; selp.u32 %r12, %r13, %r12, %p3;
    setp.gt.f32 %p3, %fv2, %f4; add.u32 %r13, %r26,   2; selp.f32 %f4, %fv2, %f4, %p3; selp.u32 %r12, %r13, %r12, %p3;
    setp.gt.f32 %p3, %fv3, %f4; add.u32 %r13, %r26,   3; selp.f32 %f4, %fv3, %f4, %p3; selp.u32 %r12, %r13, %r12, %p3;
    setp.gt.f32 %p3, %fv4, %f4; add.u32 %r13, %r26, 128; selp.f32 %f4, %fv4, %f4, %p3; selp.u32 %r12, %r13, %r12, %p3;
    setp.gt.f32 %p3, %fv5, %f4; add.u32 %r13, %r26, 129; selp.f32 %f4, %fv5, %f4, %p3; selp.u32 %r12, %r13, %r12, %p3;
    setp.gt.f32 %p3, %fv6, %f4; add.u32 %r13, %r26, 130; selp.f32 %f4, %fv6, %f4, %p3; selp.u32 %r12, %r13, %r12, %p3;
    setp.gt.f32 %p3, %fv7, %f4; add.u32 %r13, %r26, 131; selp.f32 %f4, %fv7, %f4, %p3; selp.u32 %r12, %r13, %r12, %p3;

    shfl.sync.bfly.b32 %f5, %f4, 16, 0x1f, 0xffffffff; shfl.sync.bfly.b32 %r14, %r12, 16, 0x1f, 0xffffffff;
    setp.gt.f32 %p3, %f5, %f4; setp.eq.f32 %p4, %f5, %f4; setp.lt.u32 %p5, %r14, %r12; and.pred %p4, %p4, %p5; or.pred %p3, %p3, %p4;
    selp.f32 %f4, %f5, %f4, %p3; selp.u32 %r12, %r14, %r12, %p3;
    shfl.sync.bfly.b32 %f5, %f4,  8, 0x1f, 0xffffffff; shfl.sync.bfly.b32 %r14, %r12,  8, 0x1f, 0xffffffff;
    setp.gt.f32 %p3, %f5, %f4; setp.eq.f32 %p4, %f5, %f4; setp.lt.u32 %p5, %r14, %r12; and.pred %p4, %p4, %p5; or.pred %p3, %p3, %p4;
    selp.f32 %f4, %f5, %f4, %p3; selp.u32 %r12, %r14, %r12, %p3;
    shfl.sync.bfly.b32 %f5, %f4,  4, 0x1f, 0xffffffff; shfl.sync.bfly.b32 %r14, %r12,  4, 0x1f, 0xffffffff;
    setp.gt.f32 %p3, %f5, %f4; setp.eq.f32 %p4, %f5, %f4; setp.lt.u32 %p5, %r14, %r12; and.pred %p4, %p4, %p5; or.pred %p3, %p3, %p4;
    selp.f32 %f4, %f5, %f4, %p3; selp.u32 %r12, %r14, %r12, %p3;
    shfl.sync.bfly.b32 %f5, %f4,  2, 0x1f, 0xffffffff; shfl.sync.bfly.b32 %r14, %r12,  2, 0x1f, 0xffffffff;
    setp.gt.f32 %p3, %f5, %f4; setp.eq.f32 %p4, %f5, %f4; setp.lt.u32 %p5, %r14, %r12; and.pred %p4, %p4, %p5; or.pred %p3, %p3, %p4;
    selp.f32 %f4, %f5, %f4, %p3; selp.u32 %r12, %r14, %r12, %p3;
    shfl.sync.bfly.b32 %f5, %f4,  1, 0x1f, 0xffffffff; shfl.sync.bfly.b32 %r14, %r12,  1, 0x1f, 0xffffffff;
    setp.gt.f32 %p3, %f5, %f4; setp.eq.f32 %p4, %f5, %f4; setp.lt.u32 %p5, %r14, %r12; and.pred %p4, %p4, %p5; or.pred %p3, %p3, %p4;
    selp.f32 %f4, %f5, %f4, %p3; selp.u32 %r12, %r14, %r12, %p3;

    mov.f32 %f8, -1.0;
    add.u32 %r13, %r26,   0; setp.eq.u32 %p3, %r13, %r12; selp.f32 %fv0, %f8, %fv0, %p3;
    add.u32 %r13, %r26,   1; setp.eq.u32 %p3, %r13, %r12; selp.f32 %fv1, %f8, %fv1, %p3;
    add.u32 %r13, %r26,   2; setp.eq.u32 %p3, %r13, %r12; selp.f32 %fv2, %f8, %fv2, %p3;
    add.u32 %r13, %r26,   3; setp.eq.u32 %p3, %r13, %r12; selp.f32 %fv3, %f8, %fv3, %p3;
    add.u32 %r13, %r26, 128; setp.eq.u32 %p3, %r13, %r12; selp.f32 %fv4, %f8, %fv4, %p3;
    add.u32 %r13, %r26, 129; setp.eq.u32 %p3, %r13, %r12; selp.f32 %fv5, %f8, %fv5, %p3;
    add.u32 %r13, %r26, 130; setp.eq.u32 %p3, %r13, %r12; selp.f32 %fv6, %f8, %fv6, %p3;
    add.u32 %r13, %r26, 131; setp.eq.u32 %p3, %r13, %r12; selp.f32 %fv7, %f8, %fv7, %p3;

    add.u32 %r15, %r10, %r11;
    cvt.u64.u32 %rd6, %r15; shl.b64 %rd6, %rd6, 2;
    mov.u64 %rd7, s_eids; add.u64 %rd7, %rd7, %rd6;
    mov.u64 %rd8, s_wts;  add.u64 %rd8, %rd8, %rd6;
    @%p0 st.shared.u32 [%rd7], %r12;
    @%p0 st.shared.f32 [%rd8], %f4;
    add.f32 %f9, %f9, %f4;
    add.u32 %r11, %r11, 1;
    bra L_RTBW8_K8;

L_RTBW8_NORM:
    setp.eq.u32 %p2, %r3, 0;
    @%p2 bra L_RTBW8_M_NEXT;
    shfl.sync.idx.b32 %f9, %f9, 0, 0x1f, 0xffffffff;
    setp.lt.u32 %p3, %r6, 8;
    @!%p3 bra L_RTBW8_M_NEXT;
    add.u32 %r15, %r10, %r6;
    cvt.u64.u32 %rd6, %r15; shl.b64 %rd6, %rd6, 2;
    mov.u64 %rd8, s_wts; add.u64 %rd8, %rd8, %rd6;
    ld.shared.f32 %f6, [%rd8];
    div.rn.f32 %f6, %f6, %f9;
    st.shared.f32 [%rd8], %f6;

L_RTBW8_M_NEXT:
    add.u32 %r7, %r7, 32;
    bra L_RTBW8_M;

L_RTBW8_SYNC:
    bar.sync 0;

    // Phase 2: ALL 1024 threads active -> 4 adjacent lanes per expert (e = tid>>2, q = tid&3)
    shr.u32 %r27, %r4, 2;          // expert e in 0..255
    and.b32 %r28, %r4, 3;          // quarter q in 0..3
    shl.b32 %r16, %r0, 3;          // total pairs = M * 8 (multiple of 8)
    add.u32 %r29, %r0, 3; shr.u32 %r29, %r29, 2; shl.b32 %r29, %r29, 3; // chunk = ceil(M/4) * 8
    mul.lo.u32 %r30, %r28, %r29;   // q_start
    add.u32 %r31, %r30, %r29; min.u32 %r31, %r31, %r16; // q_end

    mov.u32 %r17, 0;               // local hit count cnt_q
    mov.u32 %rh0, 0; mov.u32 %rh1, 0; mov.u32 %rh2, 0; mov.u32 %rh3, 0;
    mov.u32 %r18, %r30;
L_RTBW8_QSCAN:
    setp.ge.u32 %p1, %r18, %r31;
    @%p1 bra L_RTBW8_QPREF;
    cvt.u64.u32 %rd12, %r18; shl.b64 %rd12, %rd12, 2;
    mov.u64 %rd13, s_eids; add.u64 %rd13, %rd13, %rd12;
    ld.shared.v4.u32 {%re0, %re1, %re2, %re3}, [%rd13];
    setp.eq.u32 %p2, %re0, %r27;
    setp.eq.u32 %p3, %re1, %r27;
    setp.eq.u32 %p4, %re2, %r27;
    setp.eq.u32 %p5, %re3, %r27;
    or.pred %p6, %p2, %p3; or.pred %p7, %p4, %p5; or.pred %p6, %p6, %p7;
    @!%p6 bra L_RTBW8_QNEXT4;
    @!%p2 bra L_RTBW8_QH1;
    setp.eq.u32 %p8, %r17, 0; selp.u32 %rh0, %r18, %rh0, %p8;
    setp.eq.u32 %p8, %r17, 1; selp.u32 %rh1, %r18, %rh1, %p8;
    setp.eq.u32 %p8, %r17, 2; selp.u32 %rh2, %r18, %rh2, %p8;
    setp.eq.u32 %p8, %r17, 3; selp.u32 %rh3, %r18, %rh3, %p8;
    add.u32 %r17, %r17, 1;
L_RTBW8_QH1:
    @!%p3 bra L_RTBW8_QH2;
    add.u32 %r19, %r18, 1;
    setp.eq.u32 %p8, %r17, 0; selp.u32 %rh0, %r19, %rh0, %p8;
    setp.eq.u32 %p8, %r17, 1; selp.u32 %rh1, %r19, %rh1, %p8;
    setp.eq.u32 %p8, %r17, 2; selp.u32 %rh2, %r19, %rh2, %p8;
    setp.eq.u32 %p8, %r17, 3; selp.u32 %rh3, %r19, %rh3, %p8;
    add.u32 %r17, %r17, 1;
L_RTBW8_QH2:
    @!%p4 bra L_RTBW8_QH3;
    add.u32 %r19, %r18, 2;
    setp.eq.u32 %p8, %r17, 0; selp.u32 %rh0, %r19, %rh0, %p8;
    setp.eq.u32 %p8, %r17, 1; selp.u32 %rh1, %r19, %rh1, %p8;
    setp.eq.u32 %p8, %r17, 2; selp.u32 %rh2, %r19, %rh2, %p8;
    setp.eq.u32 %p8, %r17, 3; selp.u32 %rh3, %r19, %rh3, %p8;
    add.u32 %r17, %r17, 1;
L_RTBW8_QH3:
    @!%p5 bra L_RTBW8_QNEXT4;
    add.u32 %r19, %r18, 3;
    setp.eq.u32 %p8, %r17, 0; selp.u32 %rh0, %r19, %rh0, %p8;
    setp.eq.u32 %p8, %r17, 1; selp.u32 %rh1, %r19, %rh1, %p8;
    setp.eq.u32 %p8, %r17, 2; selp.u32 %rh2, %r19, %rh2, %p8;
    setp.eq.u32 %p8, %r17, 3; selp.u32 %rh3, %r19, %rh3, %p8;
    add.u32 %r17, %r17, 1;
L_RTBW8_QNEXT4:
    add.u32 %r18, %r18, 4;
    bra L_RTBW8_QSCAN;

L_RTBW8_QPREF:
    // 4-lane segmented prefix sum inside warp: sub-group = lanes [4k .. 4k+3]
    mov.u32 %r32, %r17;            // inclusive prefix sum
    shfl.sync.up.b32 %r33, %r32, 1, 0x1c00, 0xffffffff;
    setp.ge.u32 %p1, %r28, 1; @%p1 add.u32 %r32, %r32, %r33;
    shfl.sync.up.b32 %r33, %r32, 2, 0x1c00, 0xffffffff;
    setp.ge.u32 %p1, %r28, 2; @%p1 add.u32 %r32, %r32, %r33;
    sub.u32 %r34, %r32, %r17;      // exclusive start offset off_q
    // Broadcast total_cnt (from q==3 lane) to q==0 lane of the same 4-lane group
    or.b32 %r35, %r6, 3;
    shfl.sync.idx.b32 %r35, %r32, %r35, 0x1f, 0xffffffff;

    setp.eq.u32 %p1, %r17, 0;
    @%p1 bra L_RTBW8_QSTORE_DONE;
    mul.wide.u32 %rd9, %r27, %r1; cvt.u64.u32 %rd12, %r34; add.u64 %rd9, %rd9, %rd12; shl.b64 %rd9, %rd9, 2;
    add.u64 %rd10, %rd1, %rd9;
    add.u64 %rd11, %rd2, %rd9;
    setp.gt.u32 %p2, %r17, 4;
    @%p2 bra L_RTBW8_QSLOW;
    // Fast path (99.95% of quarters): flush cached %rh0..%rh{cnt_q-1} directly
    cvt.u64.u32 %rd14, %rh0; shl.b64 %rd14, %rd14, 2; mov.u64 %rd15, s_wts; add.u64 %rd15, %rd15, %rd14; ld.shared.f32 %f0, [%rd15];
    st.global.u32 [%rd10 +  0], %rh0; st.global.f32 [%rd11 +  0], %f0;
    setp.lt.u32 %p3, %r17, 2; @%p3 bra L_RTBW8_QSTORE_DONE;
    cvt.u64.u32 %rd14, %rh1; shl.b64 %rd14, %rd14, 2; mov.u64 %rd15, s_wts; add.u64 %rd15, %rd15, %rd14; ld.shared.f32 %f0, [%rd15];
    st.global.u32 [%rd10 +  4], %rh1; st.global.f32 [%rd11 +  4], %f0;
    setp.lt.u32 %p3, %r17, 3; @%p3 bra L_RTBW8_QSTORE_DONE;
    cvt.u64.u32 %rd14, %rh2; shl.b64 %rd14, %rd14, 2; mov.u64 %rd15, s_wts; add.u64 %rd15, %rd15, %rd14; ld.shared.f32 %f0, [%rd15];
    st.global.u32 [%rd10 +  8], %rh2; st.global.f32 [%rd11 +  8], %f0;
    setp.lt.u32 %p3, %r17, 4; @%p3 bra L_RTBW8_QSTORE_DONE;
    cvt.u64.u32 %rd14, %rh3; shl.b64 %rd14, %rd14, 2; mov.u64 %rd15, s_wts; add.u64 %rd15, %rd15, %rd14; ld.shared.f32 %f0, [%rd15];
    st.global.u32 [%rd10 + 12], %rh3; st.global.f32 [%rd11 + 12], %f0;
    bra L_RTBW8_QSTORE_DONE;

L_RTBW8_QSLOW:
    // Rare overflow (>4 hits in one quarter): deterministic ascending rescan of [q_start, q_end)
    mov.u32 %r18, %r30;
L_RTBW8_QSL:
    setp.ge.u32 %p2, %r18, %r31;
    @%p2 bra L_RTBW8_QSTORE_DONE;
    cvt.u64.u32 %rd12, %r18; shl.b64 %rd12, %rd12, 2;
    mov.u64 %rd13, s_eids; add.u64 %rd13, %rd13, %rd12; ld.shared.u32 %re0, [%rd13];
    setp.ne.u32 %p3, %re0, %r27;
    @%p3 bra L_RTBW8_QSN;
    mov.u64 %rd14, s_wts; add.u64 %rd14, %rd14, %rd12; ld.shared.f32 %f0, [%rd14];
    st.global.u32 [%rd10], %r18; st.global.f32 [%rd11], %f0;
    add.u64 %rd10, %rd10, 4; add.u64 %rd11, %rd11, 4;
L_RTBW8_QSN:
    add.u32 %r18, %r18, 1;
    bra L_RTBW8_QSL;

L_RTBW8_QSTORE_DONE:
    // Record total_cnt for each expert e in s_eids[e] (free after scan) + d_bucket_cnt[e]
    bar.sync 0;
    setp.eq.u32 %p1, %r28, 0;
    @!%p1 bra L_RTBW8_COMP_SYNC;
    cvt.u64.u32 %rd15, %r27; shl.b64 %rd15, %rd15, 2;
    add.u64 %rd16, %rd3, %rd15;
    st.global.u32 [%rd16], %r35;
    mov.u64 %rd13, s_eids; add.u64 %rd13, %rd13, %rd15;
    st.shared.u32 [%rd13], %r35;

L_RTBW8_COMP_SYNC:
    bar.sync 0;
    // Compact active experts (threads 0..255 only)
    setp.ge.u32 %p1, %r4, 256;
    @%p1 bra L_RTBW8_EXIT;
    cvt.u64.u32 %rd15, %r4; shl.b64 %rd15, %rd15, 2;
    mov.u64 %rd13, s_eids; add.u64 %rd13, %rd13, %rd15; ld.shared.u32 %r17, [%rd13];
    mov.u64 %rd12, s_act; add.u64 %rd13, %rd12, %rd15;
    mov.u32 %r20, 0xffffffff;
    st.shared.u32 [%rd13], %r20;

    setp.gt.u32 %p1, %r17, 0;
    vote.sync.ballot.b32 %r20, %p1, 0xffffffff;
    popc.b32 %r21, %r20;
    mov.u32 %r22, 1; shl.b32 %r22, %r22, %r6; sub.u32 %r22, %r22, 1;
    and.b32 %r22, %r20, %r22;
    popc.b32 %r22, %r22;
    mov.u64 %rd14, s_wcnt; cvt.u64.u32 %rd17, %r5; shl.b64 %rd17, %rd17, 2; add.u64 %rd14, %rd14, %rd17;
    @%p0 st.shared.u32 [%rd14], %r21;
    bar.sync 1, 256;

    mov.u32 %r23, 0;
    mov.u32 %r24, 0;
L_RTBW8_WS:
    setp.ge.u32 %p2, %r24, %r5;
    @%p2 bra L_RTBW8_WSD;
    mov.u64 %rd14, s_wcnt; cvt.u64.u32 %rd17, %r24; shl.b64 %rd17, %rd17, 2; add.u64 %rd14, %rd14, %rd17;
    ld.shared.u32 %r25, [%rd14];
    add.u32 %r23, %r23, %r25;
    add.u32 %r24, %r24, 1;
    bra L_RTBW8_WS;
L_RTBW8_WSD:
    add.u32 %r23, %r23, %r22;
    @!%p1 bra L_RTBW8_WOUT;
    cvt.u64.u32 %rd14, %r23; shl.b64 %rd14, %rd14, 2; add.u64 %rd14, %rd12, %rd14;
    st.shared.u32 [%rd14], %r4;
L_RTBW8_WOUT:
    bar.sync 1, 256;
    // @PDL_LAUNCH
    add.u64 %rd13, %rd12, %rd15;
    ld.shared.u32 %r20, [%rd13];
    add.u64 %rd16, %rd3, 1024; add.u64 %rd16, %rd16, %rd15;
    st.global.u32 [%rd16], %r20;

L_RTBW8_EXIT:
    ret;
}

// ============================================================================
// q4_hc_combine_norm_quant_inj_4cta_f32
//   S3b 4-CTA-per-token HyperConnections combine + RMSNorm + FP8 block-128
//   quant + partial inject (Grid=(4, M), Block=128).
//   Each CTA owns 1 HC stream c in 0..3 (2048 floats, 4 warps = 16 floats/thr).
//   Writes 4 partial inject sums p_out_inj[tok*16 + j*4 + c] for j=0..3;
//   the next HC site sums (p0+p1)+(p2+p3) and applies 2*sigmoid(inv_hc*sum),
//   preserving the exact binary-tree reduction order (0-ULP identical).
// ============================================================================
.visible .entry q4_hc_combine_norm_quant_inj_4cta_f32(
    .param .u64 p_h,
    .param .u64 p_blk,
    .param .u64 p_inj_in,
    .param .u64 p_w_norm,
    .param .u64 p_xn,
    .param .u64 p_xq,
    .param .u64 p_xs,
    .param .u64 p_w_inj,
    .param .u64 p_out_inj,
    .param .f32 p_eps,
    .param .f32 p_inv_hc,
    .param .u32 p_do_combine,
    .param .u32 p_has_inj,
    .param .u32 p_inj_is_partial
)
{
    .shared .align 16 .f32 s_warp[4];
    .shared .align 16 .f32 s_inj[16];
    .reg .pred %p<8>;
    .reg .b16  %he<2>;
    .reg .b32  %pk<2>;
    .reg .u32  %r<36>, %rw<8>;
    .reg .u64  %rd<28>, %rd_wi<4>;
    .reg .f32  %fh<16>, %fb<16>, %ft<16>, %fi<4>, %f<14>;

    ld.param.u64 %rd0,  [p_h];
    ld.param.u64 %rd1,  [p_blk];
    ld.param.u64 %rd2,  [p_inj_in];
    ld.param.u64 %rd3,  [p_w_norm];
    ld.param.u64 %rd4,  [p_xn];
    ld.param.u64 %rd15, [p_xq];
    ld.param.u64 %rd16, [p_xs];
    ld.param.u64 %rd20, [p_w_inj];
    ld.param.u64 %rd21, [p_out_inj];
    ld.param.f32 %f9,   [p_eps];
    ld.param.f32 %f10,  [p_inv_hc];
    ld.param.u32 %r2,   [p_do_combine];
    ld.param.u32 %r3,   [p_has_inj];
    ld.param.u32 %r22,  [p_inj_is_partial];

    mov.u32 %r4,  %ctaid.x;        // stream c in 0..3
    mov.u32 %r5,  %ctaid.y;        // tok in 0..M-1
    mov.u32 %r6,  %tid.x;          // 0..127
    shr.u32 %r7,  %r6, 5;          // warp 0..3
    and.b32 %r8,  %r6, 31;         // lane 0..31

    shl.b32 %r9, %r5, 2; add.u32 %r9, %r9, %r4;       // tok * 4 + c
    shl.b32 %r10, %r6, 2;                              // tid * 4
    cvt.u64.u32 %rd5, %r9; shl.b64 %rd5, %rd5, 11;    // (tok*4 + c) * 2048
    cvt.u64.u32 %rd6, %r10; add.u64 %rd17, %rd5, %rd6; // elem idx in [M, 4, 2048]
    shl.b64 %rd7, %rd17, 2;
    add.u64 %rd8,  %rd0, %rd7;     // &h[tok, c, col]
    add.u64 %rd9,  %rd4, %rd7;     // &xn[tok, c, col]

    cvt.u64.u32 %rd10, %r5; shl.b64 %rd10, %rd10, 11; add.u64 %rd10, %rd10, %rd6;
    shl.b64 %rd10, %rd10, 2; add.u64 %rd10, %rd1, %rd10; // &blk[tok, col]

    cvt.u64.u32 %rd11, %r4; shl.b64 %rd11, %rd11, 11; add.u64 %rd11, %rd11, %rd6;
    shl.b64 %rd11, %rd11, 1; add.u64 %rd11, %rd3, %rd11; // &w_norm[c, col]

    // Preload immutable w_norm[0..3] BEFORE griddepcontrol.wait
    ld.global.v2.u32 {%r24, %r25}, [%rd11 +    0];
    ld.global.v2.u32 {%r26, %r27}, [%rd11 + 1024];
    ld.global.v2.u32 {%r28, %r29}, [%rd11 + 2048];
    ld.global.v2.u32 {%r30, %r31}, [%rd11 + 3072];
    mov.f32 %f8, 1.0;
    setp.ne.u32 %p0, %r2, 0;
    setp.ne.u32 %p1, %r3, 0;
    setp.ne.u32 %p7, %r22, 0;
    // @PDL_WAIT
    @!%p0 bra L_HC4_NOINJ;
    @!%p1 bra L_HC4_NOINJ;
    @%p7 bra L_HC4_PARTINJ;
    cvt.u64.u32 %rd12, %r9; shl.b64 %rd12, %rd12, 2; add.u64 %rd12, %rd2, %rd12;
    ld.global.f32 %f8, [%rd12];
    bra L_HC4_NOINJ;
L_HC4_PARTINJ:
    // Read 4 partial dot products for stream c: p_inj_in[tok*16 + c*4 + 0..3]
    shl.b32 %r23, %r9, 2;
    cvt.u64.u32 %rd12, %r23; shl.b64 %rd12, %rd12, 2; add.u64 %rd12, %rd2, %rd12;
    ld.global.v4.f32 {%fb0, %fb1, %fb2, %fb3}, [%rd12];
    add.f32 %fb0, %fb0, %fb1; add.f32 %fb2, %fb2, %fb3; add.f32 %fb0, %fb0, %fb2;
    mul.f32 %fb0, %fb0, %f10;
    mul.f32 %fb1, %fb0, 0fBFB8AA3B; ex2.approx.f32 %fb1, %fb1; add.f32 %fb1, %fb1, 1.0; rcp.approx.f32 %fb1, %fb1;
    add.f32 %f8, %fb1, %fb1;
L_HC4_NOINJ:

    ld.global.v4.f32 {%fh0,  %fh1,  %fh2,  %fh3},  [%rd8 +    0];
    ld.global.v4.f32 {%fh4,  %fh5,  %fh6,  %fh7},  [%rd8 + 2048];
    ld.global.v4.f32 {%fh8,  %fh9,  %fh10, %fh11}, [%rd8 + 4096];
    ld.global.v4.f32 {%fh12, %fh13, %fh14, %fh15}, [%rd8 + 6144];

    @!%p0 bra L_HC4_SQ;
    // Fast parallel load of split 0 (all 4 chunks in flight together)
    ld.global.v4.f32 {%fb0,  %fb1,  %fb2,  %fb3},  [%rd10 +    0];
    ld.global.v4.f32 {%fb4,  %fb5,  %fb6,  %fb7},  [%rd10 + 2048];
    ld.global.v4.f32 {%fb8,  %fb9,  %fb10, %fb11}, [%rd10 + 4096];
    ld.global.v4.f32 {%fb12, %fb13, %fb14, %fb15}, [%rd10 + 6144];
    setp.ge.u32 %p4, %r2, 65536;
    @!%p4 bra L_HC4_COMB_APPLY;
    // Fused out_proj Split-K reduce: sk = p_do_combine >> 16, m = p_do_combine & 0xFFFF
    shr.u32 %r32, %r2, 16;          // sk (e.g. 4 or 8)
    and.b32 %r33, %r2, 0xFFFF;      // M
    cvt.u64.u32 %rd24, %r33; shl.b64 %rd24, %rd24, 13; // split stride = M * 2048 * 4 bytes
    mov.u32 %r34, 1;
L_HC4_BLKSK:
    setp.ge.u32 %p5, %r34, %r32;
    @%p5 bra L_HC4_COMB_APPLY;
    add.u64 %rd10, %rd10, %rd24;
    ld.global.v4.f32 {%ft0,  %ft1,  %ft2,  %ft3},  [%rd10 +    0];
    ld.global.v4.f32 {%ft4,  %ft5,  %ft6,  %ft7},  [%rd10 + 2048];
    ld.global.v4.f32 {%ft8,  %ft9,  %ft10, %ft11}, [%rd10 + 4096];
    ld.global.v4.f32 {%ft12, %ft13, %ft14, %ft15}, [%rd10 + 6144];
    add.f32 %fb0,  %fb0,  %ft0;  add.f32 %fb1,  %fb1,  %ft1;  add.f32 %fb2,  %fb2,  %ft2;  add.f32 %fb3,  %fb3,  %ft3;
    add.f32 %fb4,  %fb4,  %ft4;  add.f32 %fb5,  %fb5,  %ft5;  add.f32 %fb6,  %fb6,  %ft6;  add.f32 %fb7,  %fb7,  %ft7;
    add.f32 %fb8,  %fb8,  %ft8;  add.f32 %fb9,  %fb9,  %ft9;  add.f32 %fb10, %fb10, %ft10; add.f32 %fb11, %fb11, %ft11;
    add.f32 %fb12, %fb12, %ft12; add.f32 %fb13, %fb13, %ft13; add.f32 %fb14, %fb14, %ft14; add.f32 %fb15, %fb15, %ft15;
    add.u32 %r34, %r34, 1;
    bra L_HC4_BLKSK;
L_HC4_COMB_APPLY:
    fma.rn.f32 %fh0,  %f8, %fb0,  %fh0;  fma.rn.f32 %fh1,  %f8, %fb1,  %fh1;
    fma.rn.f32 %fh2,  %f8, %fb2,  %fh2;  fma.rn.f32 %fh3,  %f8, %fb3,  %fh3;
    fma.rn.f32 %fh4,  %f8, %fb4,  %fh4;  fma.rn.f32 %fh5,  %f8, %fb5,  %fh5;
    fma.rn.f32 %fh6,  %f8, %fb6,  %fh6;  fma.rn.f32 %fh7,  %f8, %fb7,  %fh7;
    fma.rn.f32 %fh8,  %f8, %fb8,  %fh8;  fma.rn.f32 %fh9,  %f8, %fb9,  %fh9;
    fma.rn.f32 %fh10, %f8, %fb10, %fh10; fma.rn.f32 %fh11, %f8, %fb11, %fh11;
    fma.rn.f32 %fh12, %f8, %fb12, %fh12; fma.rn.f32 %fh13, %f8, %fb13, %fh13;
    fma.rn.f32 %fh14, %f8, %fb14, %fh14; fma.rn.f32 %fh15, %f8, %fb15, %fh15;
    st.global.v4.f32 [%rd8 +    0], {%fh0,  %fh1,  %fh2,  %fh3};
    st.global.v4.f32 [%rd8 + 2048], {%fh4,  %fh5,  %fh6,  %fh7};
    st.global.v4.f32 [%rd8 + 4096], {%fh8,  %fh9,  %fh10, %fh11};
    st.global.v4.f32 [%rd8 + 6144], {%fh12, %fh13, %fh14, %fh15};

L_HC4_SQ:
    // If p_xn == 0 && p_xq == 0 (combine-only mode at PLE boundary), exit now.
    // If p_xn == 0 && p_xq != 0, skip F32 d_xn writes and emit BF16 p_xq only (S4-2).
    setp.eq.u64 %p4, %rd4, 0;
    setp.eq.u64 %p3, %rd15, 0;
    and.pred %p3, %p4, %p3;
    @%p3 bra L_HC4_EXIT;

    mul.f32 %f0, %fh0, %fh0;
    fma.rn.f32 %f0, %fh1,  %fh1,  %f0; fma.rn.f32 %f0, %fh2,  %fh2,  %f0; fma.rn.f32 %f0, %fh3,  %fh3,  %f0;
    fma.rn.f32 %f0, %fh4,  %fh4,  %f0; fma.rn.f32 %f0, %fh5,  %fh5,  %f0; fma.rn.f32 %f0, %fh6,  %fh6,  %f0; fma.rn.f32 %f0, %fh7,  %fh7,  %f0;
    fma.rn.f32 %f0, %fh8,  %fh8,  %f0; fma.rn.f32 %f0, %fh9,  %fh9,  %f0; fma.rn.f32 %f0, %fh10, %fh10, %f0; fma.rn.f32 %f0, %fh11, %fh11, %f0;
    fma.rn.f32 %f0, %fh12, %fh12, %f0; fma.rn.f32 %f0, %fh13, %fh13, %f0; fma.rn.f32 %f0, %fh14, %fh14, %f0; fma.rn.f32 %f0, %fh15, %fh15, %f0;

    shfl.sync.bfly.b32 %f2, %f0, 16, 0x1f, 0xffffffff; add.f32 %f0, %f0, %f2;
    shfl.sync.bfly.b32 %f2, %f0,  8, 0x1f, 0xffffffff; add.f32 %f0, %f0, %f2;
    shfl.sync.bfly.b32 %f2, %f0,  4, 0x1f, 0xffffffff; add.f32 %f0, %f0, %f2;
    shfl.sync.bfly.b32 %f2, %f0,  2, 0x1f, 0xffffffff; add.f32 %f0, %f0, %f2;
    shfl.sync.bfly.b32 %f2, %f0,  1, 0x1f, 0xffffffff; add.f32 %f0, %f0, %f2;
    setp.eq.u32 %p2, %r8, 0;
    mov.u64 %rd13, s_warp; cvt.u64.u32 %rd14, %r7; shl.b64 %rd14, %rd14, 2; add.u64 %rd13, %rd13, %rd14;
    @%p2 st.shared.f32 [%rd13], %f0;
    bar.sync 0;

    ld.shared.f32 %f3, [s_warp +  0]; ld.shared.f32 %f4, [s_warp +  4];
    ld.shared.f32 %f5, [s_warp +  8]; ld.shared.f32 %f6, [s_warp + 12];
    add.f32 %f3, %f3, %f4; add.f32 %f5, %f5, %f6; add.f32 %f3, %f3, %f5;
    mul.f32 %f3, %f3, 0f3A000000;
    add.f32 %f3, %f3, %f9;
    rsqrt.approx.f32 %f7, %f3;

    shl.b32 %r13, %r24, 16; mov.b32 %fb0, %r13; add.f32 %fb0, %fb0, 1.0; mul.f32 %fh0, %fh0, %f7; mul.f32 %fh0, %fh0, %fb0;
    and.b32 %r13, %r24, 0xFFFF0000; mov.b32 %fb1, %r13; add.f32 %fb1, %fb1, 1.0; mul.f32 %fh1, %fh1, %f7; mul.f32 %fh1, %fh1, %fb1;
    shl.b32 %r13, %r25, 16; mov.b32 %fb2, %r13; add.f32 %fb2, %fb2, 1.0; mul.f32 %fh2, %fh2, %f7; mul.f32 %fh2, %fh2, %fb2;
    and.b32 %r13, %r25, 0xFFFF0000; mov.b32 %fb3, %r13; add.f32 %fb3, %fb3, 1.0; mul.f32 %fh3, %fh3, %f7; mul.f32 %fh3, %fh3, %fb3;
    @!%p4 st.global.v4.f32 [%rd9 +    0], {%fh0, %fh1, %fh2, %fh3};

    shl.b32 %r13, %r26, 16; mov.b32 %fb0, %r13; add.f32 %fb0, %fb0, 1.0; mul.f32 %fh4, %fh4, %f7; mul.f32 %fh4, %fh4, %fb0;
    and.b32 %r13, %r26, 0xFFFF0000; mov.b32 %fb1, %r13; add.f32 %fb1, %fb1, 1.0; mul.f32 %fh5, %fh5, %f7; mul.f32 %fh5, %fh5, %fb1;
    shl.b32 %r13, %r27, 16; mov.b32 %fb2, %r13; add.f32 %fb2, %fb2, 1.0; mul.f32 %fh6, %fh6, %f7; mul.f32 %fh6, %fh6, %fb2;
    and.b32 %r13, %r27, 0xFFFF0000; mov.b32 %fb3, %r13; add.f32 %fb3, %fb3, 1.0; mul.f32 %fh7, %fh7, %f7; mul.f32 %fh7, %fh7, %fb3;
    @!%p4 st.global.v4.f32 [%rd9 + 2048], {%fh4, %fh5, %fh6, %fh7};

    shl.b32 %r13, %r28, 16; mov.b32 %fb0, %r13; add.f32 %fb0, %fb0, 1.0; mul.f32 %fh8,  %fh8,  %f7; mul.f32 %fh8,  %fh8,  %fb0;
    and.b32 %r13, %r28, 0xFFFF0000; mov.b32 %fb1, %r13; add.f32 %fb1, %fb1, 1.0; mul.f32 %fh9,  %fh9,  %f7; mul.f32 %fh9,  %fh9,  %fb1;
    shl.b32 %r13, %r29, 16; mov.b32 %fb2, %r13; add.f32 %fb2, %fb2, 1.0; mul.f32 %fh10, %fh10, %f7; mul.f32 %fh10, %fh10, %fb2;
    and.b32 %r13, %r29, 0xFFFF0000; mov.b32 %fb3, %r13; add.f32 %fb3, %fb3, 1.0; mul.f32 %fh11, %fh11, %f7; mul.f32 %fh11, %fh11, %fb3;
    @!%p4 st.global.v4.f32 [%rd9 + 4096], {%fh8, %fh9, %fh10, %fh11};

    shl.b32 %r13, %r30, 16; mov.b32 %fb0, %r13; add.f32 %fb0, %fb0, 1.0; mul.f32 %fh12, %fh12, %f7; mul.f32 %fh12, %fh12, %fb0;
    and.b32 %r13, %r30, 0xFFFF0000; mov.b32 %fb1, %r13; add.f32 %fb1, %fb1, 1.0; mul.f32 %fh13, %fh13, %f7; mul.f32 %fh13, %fh13, %fb1;
    shl.b32 %r13, %r31, 16; mov.b32 %fb2, %r13; add.f32 %fb2, %fb2, 1.0; mul.f32 %fh14, %fh14, %f7; mul.f32 %fh14, %fh14, %fb2;
    and.b32 %r13, %r31, 0xFFFF0000; mov.b32 %fb3, %r13; add.f32 %fb3, %fb3, 1.0; mul.f32 %fh15, %fh15, %f7; mul.f32 %fh15, %fh15, %fb3;
    @!%p4 st.global.v4.f32 [%rd9 + 6144], {%fh12, %fh13, %fh14, %fh15};

    // If p_xq != 0 && p_xs == 0: write BF16 d_bf16_x directly and release hc.down early
    setp.ne.u64 %p3, %rd15, 0;
    setp.eq.u64 %p4, %rd16, 0;
    and.pred %p3, %p3, %p4;
    @!%p3 bra L_HC4_INJ_CHK;
    shl.b64 %rd18, %rd17, 1; add.u64 %rd18, %rd15, %rd18;
    cvt.rn.bf16x2.f32 %pk0, %fh1,  %fh0;  cvt.rn.bf16x2.f32 %pk1, %fh3,  %fh2;  st.global.v2.b32 [%rd18 +    0], {%pk0, %pk1};
    cvt.rn.bf16x2.f32 %pk0, %fh5,  %fh4;  cvt.rn.bf16x2.f32 %pk1, %fh7,  %fh6;  st.global.v2.b32 [%rd18 + 1024], {%pk0, %pk1};
    cvt.rn.bf16x2.f32 %pk0, %fh9,  %fh8;  cvt.rn.bf16x2.f32 %pk1, %fh11, %fh10; st.global.v2.b32 [%rd18 + 2048], {%pk0, %pk1};
    cvt.rn.bf16x2.f32 %pk0, %fh13, %fh12; cvt.rn.bf16x2.f32 %pk1, %fh15, %fh14; st.global.v2.b32 [%rd18 + 3072], {%pk0, %pk1};
    // @PDL_LAUNCH
L_HC4_INJ_CHK:

    setp.eq.u64 %p5, %rd20, 0;
    @%p5 bra L_HC4_QUANT;
    cvt.u64.u32 %rd22, %r4; shl.b64 %rd22, %rd22, 11; add.u64 %rd22, %rd22, %rd6; shl.b64 %rd22, %rd22, 1;
    add.u64 %rd_wi0, %rd20, %rd22;
    add.u64 %rd_wi1, %rd_wi0, 16384;
    add.u64 %rd_wi2, %rd_wi1, 16384;
    add.u64 %rd_wi3, %rd_wi2, 16384;
    mov.f32 %fi0, 0.0; mov.f32 %fi1, 0.0; mov.f32 %fi2, 0.0; mov.f32 %fi3, 0.0;

    ld.global.v2.b32 {%rw0, %rw1}, [%rd_wi0 +    0];
    ld.global.v2.b32 {%rw2, %rw3}, [%rd_wi1 +    0];
    ld.global.v2.b32 {%rw4, %rw5}, [%rd_wi2 +    0];
    ld.global.v2.b32 {%rw6, %rw7}, [%rd_wi3 +    0];
    shl.b32 %r20, %rw0, 16; mov.b32 %fb0, %r20; fma.rn.f32 %fi0, %fb0, %fh0, %fi0;
    and.b32 %r20, %rw0, 0xFFFF0000; mov.b32 %fb1, %r20; fma.rn.f32 %fi0, %fb1, %fh1, %fi0;
    shl.b32 %r20, %rw1, 16; mov.b32 %fb2, %r20; fma.rn.f32 %fi0, %fb2, %fh2, %fi0;
    and.b32 %r20, %rw1, 0xFFFF0000; mov.b32 %fb3, %r20; fma.rn.f32 %fi0, %fb3, %fh3, %fi0;
    shl.b32 %r20, %rw2, 16; mov.b32 %fb0, %r20; fma.rn.f32 %fi1, %fb0, %fh0, %fi1;
    and.b32 %r20, %rw2, 0xFFFF0000; mov.b32 %fb1, %r20; fma.rn.f32 %fi1, %fb1, %fh1, %fi1;
    shl.b32 %r20, %rw3, 16; mov.b32 %fb2, %r20; fma.rn.f32 %fi1, %fb2, %fh2, %fi1;
    and.b32 %r20, %rw3, 0xFFFF0000; mov.b32 %fb3, %r20; fma.rn.f32 %fi1, %fb3, %fh3, %fi1;
    shl.b32 %r20, %rw4, 16; mov.b32 %fb0, %r20; fma.rn.f32 %fi2, %fb0, %fh0, %fi2;
    and.b32 %r20, %rw4, 0xFFFF0000; mov.b32 %fb1, %r20; fma.rn.f32 %fi2, %fb1, %fh1, %fi2;
    shl.b32 %r20, %rw5, 16; mov.b32 %fb2, %r20; fma.rn.f32 %fi2, %fb2, %fh2, %fi2;
    and.b32 %r20, %rw5, 0xFFFF0000; mov.b32 %fb3, %r20; fma.rn.f32 %fi2, %fb3, %fh3, %fi2;
    shl.b32 %r20, %rw6, 16; mov.b32 %fb0, %r20; fma.rn.f32 %fi3, %fb0, %fh0, %fi3;
    and.b32 %r20, %rw6, 0xFFFF0000; mov.b32 %fb1, %r20; fma.rn.f32 %fi3, %fb1, %fh1, %fi3;
    shl.b32 %r20, %rw7, 16; mov.b32 %fb2, %r20; fma.rn.f32 %fi3, %fb2, %fh2, %fi3;
    and.b32 %r20, %rw7, 0xFFFF0000; mov.b32 %fb3, %r20; fma.rn.f32 %fi3, %fb3, %fh3, %fi3;

    ld.global.v2.b32 {%rw0, %rw1}, [%rd_wi0 + 1024];
    ld.global.v2.b32 {%rw2, %rw3}, [%rd_wi1 + 1024];
    ld.global.v2.b32 {%rw4, %rw5}, [%rd_wi2 + 1024];
    ld.global.v2.b32 {%rw6, %rw7}, [%rd_wi3 + 1024];
    shl.b32 %r20, %rw0, 16; mov.b32 %fb0, %r20; fma.rn.f32 %fi0, %fb0, %fh4, %fi0;
    and.b32 %r20, %rw0, 0xFFFF0000; mov.b32 %fb1, %r20; fma.rn.f32 %fi0, %fb1, %fh5, %fi0;
    shl.b32 %r20, %rw1, 16; mov.b32 %fb2, %r20; fma.rn.f32 %fi0, %fb2, %fh6, %fi0;
    and.b32 %r20, %rw1, 0xFFFF0000; mov.b32 %fb3, %r20; fma.rn.f32 %fi0, %fb3, %fh7, %fi0;
    shl.b32 %r20, %rw2, 16; mov.b32 %fb0, %r20; fma.rn.f32 %fi1, %fb0, %fh4, %fi1;
    and.b32 %r20, %rw2, 0xFFFF0000; mov.b32 %fb1, %r20; fma.rn.f32 %fi1, %fb1, %fh5, %fi1;
    shl.b32 %r20, %rw3, 16; mov.b32 %fb2, %r20; fma.rn.f32 %fi1, %fb2, %fh6, %fi1;
    and.b32 %r20, %rw3, 0xFFFF0000; mov.b32 %fb3, %r20; fma.rn.f32 %fi1, %fb3, %fh7, %fi1;
    shl.b32 %r20, %rw4, 16; mov.b32 %fb0, %r20; fma.rn.f32 %fi2, %fb0, %fh4, %fi2;
    and.b32 %r20, %rw4, 0xFFFF0000; mov.b32 %fb1, %r20; fma.rn.f32 %fi2, %fb1, %fh5, %fi2;
    shl.b32 %r20, %rw5, 16; mov.b32 %fb2, %r20; fma.rn.f32 %fi2, %fb2, %fh6, %fi2;
    and.b32 %r20, %rw5, 0xFFFF0000; mov.b32 %fb3, %r20; fma.rn.f32 %fi2, %fb3, %fh7, %fi2;
    shl.b32 %r20, %rw6, 16; mov.b32 %fb0, %r20; fma.rn.f32 %fi3, %fb0, %fh4, %fi3;
    and.b32 %r20, %rw6, 0xFFFF0000; mov.b32 %fb1, %r20; fma.rn.f32 %fi3, %fb1, %fh5, %fi3;
    shl.b32 %r20, %rw7, 16; mov.b32 %fb2, %r20; fma.rn.f32 %fi3, %fb2, %fh6, %fi3;
    and.b32 %r20, %rw7, 0xFFFF0000; mov.b32 %fb3, %r20; fma.rn.f32 %fi3, %fb3, %fh7, %fi3;

    ld.global.v2.b32 {%rw0, %rw1}, [%rd_wi0 + 2048];
    ld.global.v2.b32 {%rw2, %rw3}, [%rd_wi1 + 2048];
    ld.global.v2.b32 {%rw4, %rw5}, [%rd_wi2 + 2048];
    ld.global.v2.b32 {%rw6, %rw7}, [%rd_wi3 + 2048];
    shl.b32 %r20, %rw0, 16; mov.b32 %fb0, %r20; fma.rn.f32 %fi0, %fb0, %fh8, %fi0;
    and.b32 %r20, %rw0, 0xFFFF0000; mov.b32 %fb1, %r20; fma.rn.f32 %fi0, %fb1, %fh9, %fi0;
    shl.b32 %r20, %rw1, 16; mov.b32 %fb2, %r20; fma.rn.f32 %fi0, %fb2, %fh10, %fi0;
    and.b32 %r20, %rw1, 0xFFFF0000; mov.b32 %fb3, %r20; fma.rn.f32 %fi0, %fb3, %fh11, %fi0;
    shl.b32 %r20, %rw2, 16; mov.b32 %fb0, %r20; fma.rn.f32 %fi1, %fb0, %fh8, %fi1;
    and.b32 %r20, %rw2, 0xFFFF0000; mov.b32 %fb1, %r20; fma.rn.f32 %fi1, %fb1, %fh9, %fi1;
    shl.b32 %r20, %rw3, 16; mov.b32 %fb2, %r20; fma.rn.f32 %fi1, %fb2, %fh10, %fi1;
    and.b32 %r20, %rw3, 0xFFFF0000; mov.b32 %fb3, %r20; fma.rn.f32 %fi1, %fb3, %fh11, %fi1;
    shl.b32 %r20, %rw4, 16; mov.b32 %fb0, %r20; fma.rn.f32 %fi2, %fb0, %fh8, %fi2;
    and.b32 %r20, %rw4, 0xFFFF0000; mov.b32 %fb1, %r20; fma.rn.f32 %fi2, %fb1, %fh9, %fi2;
    shl.b32 %r20, %rw5, 16; mov.b32 %fb2, %r20; fma.rn.f32 %fi2, %fb2, %fh10, %fi2;
    and.b32 %r20, %rw5, 0xFFFF0000; mov.b32 %fb3, %r20; fma.rn.f32 %fi2, %fb3, %fh11, %fi2;
    shl.b32 %r20, %rw6, 16; mov.b32 %fb0, %r20; fma.rn.f32 %fi3, %fb0, %fh8, %fi3;
    and.b32 %r20, %rw6, 0xFFFF0000; mov.b32 %fb1, %r20; fma.rn.f32 %fi3, %fb1, %fh9, %fi3;
    shl.b32 %r20, %rw7, 16; mov.b32 %fb2, %r20; fma.rn.f32 %fi3, %fb2, %fh10, %fi3;
    and.b32 %r20, %rw7, 0xFFFF0000; mov.b32 %fb3, %r20; fma.rn.f32 %fi3, %fb3, %fh11, %fi3;

    ld.global.v2.b32 {%rw0, %rw1}, [%rd_wi0 + 3072];
    ld.global.v2.b32 {%rw2, %rw3}, [%rd_wi1 + 3072];
    ld.global.v2.b32 {%rw4, %rw5}, [%rd_wi2 + 3072];
    ld.global.v2.b32 {%rw6, %rw7}, [%rd_wi3 + 3072];
    shl.b32 %r20, %rw0, 16; mov.b32 %fb0, %r20; fma.rn.f32 %fi0, %fb0, %fh12, %fi0;
    and.b32 %r20, %rw0, 0xFFFF0000; mov.b32 %fb1, %r20; fma.rn.f32 %fi0, %fb1, %fh13, %fi0;
    shl.b32 %r20, %rw1, 16; mov.b32 %fb2, %r20; fma.rn.f32 %fi0, %fb2, %fh14, %fi0;
    and.b32 %r20, %rw1, 0xFFFF0000; mov.b32 %fb3, %r20; fma.rn.f32 %fi0, %fb3, %fh15, %fi0;
    shl.b32 %r20, %rw2, 16; mov.b32 %fb0, %r20; fma.rn.f32 %fi1, %fb0, %fh12, %fi1;
    and.b32 %r20, %rw2, 0xFFFF0000; mov.b32 %fb1, %r20; fma.rn.f32 %fi1, %fb1, %fh13, %fi1;
    shl.b32 %r20, %rw3, 16; mov.b32 %fb2, %r20; fma.rn.f32 %fi1, %fb2, %fh14, %fi1;
    and.b32 %r20, %rw3, 0xFFFF0000; mov.b32 %fb3, %r20; fma.rn.f32 %fi1, %fb3, %fh15, %fi1;
    shl.b32 %r20, %rw4, 16; mov.b32 %fb0, %r20; fma.rn.f32 %fi2, %fb0, %fh12, %fi2;
    and.b32 %r20, %rw4, 0xFFFF0000; mov.b32 %fb1, %r20; fma.rn.f32 %fi2, %fb1, %fh13, %fi2;
    shl.b32 %r20, %rw5, 16; mov.b32 %fb2, %r20; fma.rn.f32 %fi2, %fb2, %fh14, %fi2;
    and.b32 %r20, %rw5, 0xFFFF0000; mov.b32 %fb3, %r20; fma.rn.f32 %fi2, %fb3, %fh15, %fi2;
    shl.b32 %r20, %rw6, 16; mov.b32 %fb0, %r20; fma.rn.f32 %fi3, %fb0, %fh12, %fi3;
    and.b32 %r20, %rw6, 0xFFFF0000; mov.b32 %fb1, %r20; fma.rn.f32 %fi3, %fb1, %fh13, %fi3;
    shl.b32 %r20, %rw7, 16; mov.b32 %fb2, %r20; fma.rn.f32 %fi3, %fb2, %fh14, %fi3;
    and.b32 %r20, %rw7, 0xFFFF0000; mov.b32 %fb3, %r20; fma.rn.f32 %fi3, %fb3, %fh15, %fi3;

    shfl.sync.bfly.b32 %f0, %fi0, 16, 0x1f, 0xffffffff; add.f32 %fi0, %fi0, %f0;
    shfl.sync.bfly.b32 %f0, %fi0,  8, 0x1f, 0xffffffff; add.f32 %fi0, %fi0, %f0;
    shfl.sync.bfly.b32 %f0, %fi0,  4, 0x1f, 0xffffffff; add.f32 %fi0, %fi0, %f0;
    shfl.sync.bfly.b32 %f0, %fi0,  2, 0x1f, 0xffffffff; add.f32 %fi0, %fi0, %f0;
    shfl.sync.bfly.b32 %f0, %fi0,  1, 0x1f, 0xffffffff; add.f32 %fi0, %fi0, %f0;

    shfl.sync.bfly.b32 %f0, %fi1, 16, 0x1f, 0xffffffff; add.f32 %fi1, %fi1, %f0;
    shfl.sync.bfly.b32 %f0, %fi1,  8, 0x1f, 0xffffffff; add.f32 %fi1, %fi1, %f0;
    shfl.sync.bfly.b32 %f0, %fi1,  4, 0x1f, 0xffffffff; add.f32 %fi1, %fi1, %f0;
    shfl.sync.bfly.b32 %f0, %fi1,  2, 0x1f, 0xffffffff; add.f32 %fi1, %fi1, %f0;
    shfl.sync.bfly.b32 %f0, %fi1,  1, 0x1f, 0xffffffff; add.f32 %fi1, %fi1, %f0;

    shfl.sync.bfly.b32 %f0, %fi2, 16, 0x1f, 0xffffffff; add.f32 %fi2, %fi2, %f0;
    shfl.sync.bfly.b32 %f0, %fi2,  8, 0x1f, 0xffffffff; add.f32 %fi2, %fi2, %f0;
    shfl.sync.bfly.b32 %f0, %fi2,  4, 0x1f, 0xffffffff; add.f32 %fi2, %fi2, %f0;
    shfl.sync.bfly.b32 %f0, %fi2,  2, 0x1f, 0xffffffff; add.f32 %fi2, %fi2, %f0;
    shfl.sync.bfly.b32 %f0, %fi2,  1, 0x1f, 0xffffffff; add.f32 %fi2, %fi2, %f0;

    shfl.sync.bfly.b32 %f0, %fi3, 16, 0x1f, 0xffffffff; add.f32 %fi3, %fi3, %f0;
    shfl.sync.bfly.b32 %f0, %fi3,  8, 0x1f, 0xffffffff; add.f32 %fi3, %fi3, %f0;
    shfl.sync.bfly.b32 %f0, %fi3,  4, 0x1f, 0xffffffff; add.f32 %fi3, %fi3, %f0;
    shfl.sync.bfly.b32 %f0, %fi3,  2, 0x1f, 0xffffffff; add.f32 %fi3, %fi3, %f0;
    shfl.sync.bfly.b32 %f0, %fi3,  1, 0x1f, 0xffffffff; add.f32 %fi3, %fi3, %f0;

    mov.u64 %rd22, s_inj; cvt.u64.u32 %rd23, %r7; shl.b64 %rd23, %rd23, 4; add.u64 %rd22, %rd22, %rd23;
    @%p2 st.shared.v4.f32 [%rd22], {%fi0, %fi1, %fi2, %fi3};
    bar.sync 0;

    setp.lt.u32 %p6, %r6, 4;
    @!%p6 bra L_HC4_QUANT;
    mov.u64 %rd22, s_inj; cvt.u64.u32 %rd23, %r6; shl.b64 %rd23, %rd23, 2; add.u64 %rd22, %rd22, %rd23;
    ld.shared.f32 %f0, [%rd22 +  0]; ld.shared.f32 %f1, [%rd22 + 16]; add.f32 %f0, %f0, %f1;
    ld.shared.f32 %f1, [%rd22 + 32]; ld.shared.f32 %f2, [%rd22 + 48]; add.f32 %f1, %f1, %f2;
    add.f32 %f0, %f0, %f1;
    // Store partial sum into p_out_inj[tok*16 + j*4 + c]
    shl.b32 %r21, %r5, 4; shl.b32 %r23, %r6, 2; add.u32 %r21, %r21, %r23; add.u32 %r21, %r21, %r4;
    cvt.u64.u32 %rd22, %r21; shl.b64 %rd22, %rd22, 2; add.u64 %rd22, %rd21, %rd22;
    st.global.f32 [%rd22], %f0;

L_HC4_QUANT:
    // @PDL_LAUNCH
    setp.eq.u64 %p3, %rd15, 0;
    setp.eq.u64 %p4, %rd16, 0;
    or.pred %p3, %p3, %p4;
    @%p3 bra L_HC4_EXIT;
    add.u64 %rd18, %rd15, %rd17;
    shl.b32 %r14, %r9, 4; add.u32 %r14, %r14, %r7;
    cvt.u64.u32 %rd19, %r14; shl.b64 %rd19, %rd19, 2; add.u64 %rd19, %rd16, %rd19;

    // Block 0 (+0)
    abs.f32 %f0, %fh0; abs.f32 %f1, %fh1; max.f32 %f0, %f0, %f1;
    abs.f32 %f1, %fh2; abs.f32 %f2, %fh3; max.f32 %f1, %f1, %f2;
    max.f32 %f0, %f0, %f1;
    shfl.sync.bfly.b32 %f1, %f0, 16, 0x1f, 0xffffffff; max.f32 %f0, %f0, %f1;
    shfl.sync.bfly.b32 %f1, %f0,  8, 0x1f, 0xffffffff; max.f32 %f0, %f0, %f1;
    shfl.sync.bfly.b32 %f1, %f0,  4, 0x1f, 0xffffffff; max.f32 %f0, %f0, %f1;
    shfl.sync.bfly.b32 %f1, %f0,  2, 0x1f, 0xffffffff; max.f32 %f0, %f0, %f1;
    shfl.sync.bfly.b32 %f1, %f0,  1, 0x1f, 0xffffffff; max.f32 %f0, %f0, %f1;
    mul.f32 %f1, %f0, 0f3B124925;
    setp.gt.f32 %p4, %f0, 0f00000000;
    div.rn.f32 %f2, 0f43E00000, %f0;
    selp.f32 %f2, %f2, 0.0, %p4;
    mul.f32 %fh0, %fh0, %f2; mul.f32 %fh1, %fh1, %f2; mul.f32 %fh2, %fh2, %f2; mul.f32 %fh3, %fh3, %f2;
    cvt.rn.satfinite.e4m3x2.f32 %he0, %fh1, %fh0; cvt.rn.satfinite.e4m3x2.f32 %he1, %fh3, %fh2;
    mov.b32 %pk0, {%he0, %he1};
    st.global.b32 [%rd18 +    0], %pk0;
    @%p2 st.global.f32 [%rd19 +  0], %f1;

    // Block 1 (+512)
    abs.f32 %f0, %fh4; abs.f32 %f1, %fh5; max.f32 %f0, %f0, %f1;
    abs.f32 %f1, %fh6; abs.f32 %f2, %fh7; max.f32 %f1, %f1, %f2;
    max.f32 %f0, %f0, %f1;
    shfl.sync.bfly.b32 %f1, %f0, 16, 0x1f, 0xffffffff; max.f32 %f0, %f0, %f1;
    shfl.sync.bfly.b32 %f1, %f0,  8, 0x1f, 0xffffffff; max.f32 %f0, %f0, %f1;
    shfl.sync.bfly.b32 %f1, %f0,  4, 0x1f, 0xffffffff; max.f32 %f0, %f0, %f1;
    shfl.sync.bfly.b32 %f1, %f0,  2, 0x1f, 0xffffffff; max.f32 %f0, %f0, %f1;
    shfl.sync.bfly.b32 %f1, %f0,  1, 0x1f, 0xffffffff; max.f32 %f0, %f0, %f1;
    mul.f32 %f1, %f0, 0f3B124925;
    setp.gt.f32 %p4, %f0, 0f00000000;
    div.rn.f32 %f2, 0f43E00000, %f0;
    selp.f32 %f2, %f2, 0.0, %p4;
    mul.f32 %fh4, %fh4, %f2; mul.f32 %fh5, %fh5, %f2; mul.f32 %fh6, %fh6, %f2; mul.f32 %fh7, %fh7, %f2;
    cvt.rn.satfinite.e4m3x2.f32 %he0, %fh5, %fh4; cvt.rn.satfinite.e4m3x2.f32 %he1, %fh7, %fh6;
    mov.b32 %pk0, {%he0, %he1};
    st.global.b32 [%rd18 +  512], %pk0;
    @%p2 st.global.f32 [%rd19 + 16], %f1;

    // Block 2 (+1024)
    abs.f32 %f0, %fh8;  abs.f32 %f1, %fh9;  max.f32 %f0, %f0, %f1;
    abs.f32 %f1, %fh10; abs.f32 %f2, %fh11; max.f32 %f1, %f1, %f2;
    max.f32 %f0, %f0, %f1;
    shfl.sync.bfly.b32 %f1, %f0, 16, 0x1f, 0xffffffff; max.f32 %f0, %f0, %f1;
    shfl.sync.bfly.b32 %f1, %f0,  8, 0x1f, 0xffffffff; max.f32 %f0, %f0, %f1;
    shfl.sync.bfly.b32 %f1, %f0,  4, 0x1f, 0xffffffff; max.f32 %f0, %f0, %f1;
    shfl.sync.bfly.b32 %f1, %f0,  2, 0x1f, 0xffffffff; max.f32 %f0, %f0, %f1;
    shfl.sync.bfly.b32 %f1, %f0,  1, 0x1f, 0xffffffff; max.f32 %f0, %f0, %f1;
    mul.f32 %f1, %f0, 0f3B124925;
    setp.gt.f32 %p4, %f0, 0f00000000;
    div.rn.f32 %f2, 0f43E00000, %f0;
    selp.f32 %f2, %f2, 0.0, %p4;
    mul.f32 %fh8, %fh8, %f2; mul.f32 %fh9, %fh9, %f2; mul.f32 %fh10, %fh10, %f2; mul.f32 %fh11, %fh11, %f2;
    cvt.rn.satfinite.e4m3x2.f32 %he0, %fh9, %fh8; cvt.rn.satfinite.e4m3x2.f32 %he1, %fh11, %fh10;
    mov.b32 %pk0, {%he0, %he1};
    st.global.b32 [%rd18 + 1024], %pk0;
    @%p2 st.global.f32 [%rd19 + 32], %f1;

    // Block 3 (+1536)
    abs.f32 %f0, %fh12; abs.f32 %f1, %fh13; max.f32 %f0, %f0, %f1;
    abs.f32 %f1, %fh14; abs.f32 %f2, %fh15; max.f32 %f1, %f1, %f2;
    max.f32 %f0, %f0, %f1;
    shfl.sync.bfly.b32 %f1, %f0, 16, 0x1f, 0xffffffff; max.f32 %f0, %f0, %f1;
    shfl.sync.bfly.b32 %f1, %f0,  8, 0x1f, 0xffffffff; max.f32 %f0, %f0, %f1;
    shfl.sync.bfly.b32 %f1, %f0,  4, 0x1f, 0xffffffff; max.f32 %f0, %f0, %f1;
    shfl.sync.bfly.b32 %f1, %f0,  2, 0x1f, 0xffffffff; max.f32 %f0, %f0, %f1;
    shfl.sync.bfly.b32 %f1, %f0,  1, 0x1f, 0xffffffff; max.f32 %f0, %f0, %f1;
    mul.f32 %f1, %f0, 0f3B124925;
    setp.gt.f32 %p4, %f0, 0f00000000;
    div.rn.f32 %f2, 0f43E00000, %f0;
    selp.f32 %f2, %f2, 0.0, %p4;
    mul.f32 %fh12, %fh12, %f2; mul.f32 %fh13, %fh13, %f2; mul.f32 %fh14, %fh14, %f2; mul.f32 %fh15, %fh15, %f2;
    cvt.rn.satfinite.e4m3x2.f32 %he0, %fh13, %fh12; cvt.rn.satfinite.e4m3x2.f32 %he1, %fh15, %fh14;
    mov.b32 %pk0, {%he0, %he1};
    st.global.b32 [%rd18 + 1536], %pk0;
    @%p2 st.global.f32 [%rd19 + 48], %f1;

L_HC4_EXIT:
    ret;
}

// ============================================================================
// q38_gqa_paged_reduce_quant_f32
//   S3b fused Split-KV GQA reduce + sigmoid gate + FP8 block-128 quantize
//   straight into (p_xq, p_xs) for o_proj, eliminating 10 quant launches/step.
//   Grid: (nq=16, B, 1), Block: (128, 1, 1). Each CTA handles 1 head = 256
//   floats (2 blocks of 128). 0-ULP batch-invariant across B = 1..=64.
// ============================================================================
.visible .entry q38_gqa_paged_reduce_quant_f32(
    .param .u64 p_part_o,
    .param .u64 p_part_ml,
    .param .u64 p_gate,
    .param .u64 p_xq,
    .param .u64 p_xs,
    .param .u32 p_nq,
    .param .u32 p_num_splits
)
{
    .shared .align 16 .f32 s_wmax[4];
    .shared .align 16 .b8  s_q0[128];
    .shared .align 16 .b8  s_q1[128];
    .reg .pred %p<5>;
    .reg .b16  %he<2>;
    .reg .b32  %pk<2>;
    .reg .u32  %r<14>;
    .reg .u64  %rd<14>;
    .reg .f32  %f<20>;

    ld.param.u64 %rd0,  [p_part_o];
    ld.param.u64 %rd1,  [p_part_ml];
    ld.param.u64 %rd2,  [p_gate];
    ld.param.u64 %rd11, [p_xq];
    ld.param.u64 %rd12, [p_xs];
    ld.param.u32 %r5,   [p_nq];
    ld.param.u32 %r6,   [p_num_splits];

    mov.u32 %r1, %ctaid.x;         // q_h
    mov.u32 %r2, %ctaid.y;         // bi
    mov.u32 %r3, %tid.x;           // 0..127
    shr.u32 %r10, %r3, 5;          // warp 0..3
    and.b32 %r11, %r3, 31;         // lane 0..31
    setp.eq.u32 %p3, %r11, 0;

    mul.lo.u32 %r7, %r2, %r5; add.u32 %r7, %r7, %r1; // head_idx = bi * nq + q_h
    mul.lo.u32 %r8, %r7, %r6;
    cvt.u64.u32 %rd4, %r8;
    shl.b64 %rd5, %rd4, 10;
    cvt.u64.u32 %rd6, %r3; shl.b64 %rd6, %rd6, 2;
    add.u64 %rd5, %rd5, %rd6; add.u64 %rd5, %rd0, %rd5;
    shl.b64 %rd7, %rd4, 3;    add.u64 %rd7, %rd1, %rd7;

    mov.f32 %f2, 0fFF7FFFFF;
    mov.f32 %f3, 0.0; mov.f32 %f4, 0.0; mov.f32 %f5, 0.0;

    // @PDL_WAIT
    mov.u32 %r9, 0;
L_Q38RDQ_LOOP:
    setp.ge.u32 %p0, %r9, %r6; @%p0 bra L_Q38RDQ_DONE;
    ld.global.f32 %f6, [%rd7];
    ld.global.f32 %f7, [%rd7 + 4];
    setp.eq.f32 %p1, %f7, 0.0; @%p1 bra L_Q38RDQ_NEXT;

    ld.global.f32 %f8, [%rd5];
    ld.global.f32 %f9, [%rd5 + 512];
    setp.eq.f32 %p2, %f3, 0.0; @!%p2 bra L_Q38RDQ_MERGE;
    mov.f32 %f2, %f6; mov.f32 %f3, %f7; mov.f32 %f4, %f8; mov.f32 %f5, %f9;
    bra L_Q38RDQ_NEXT;

L_Q38RDQ_MERGE:
    max.f32 %f10, %f2, %f6;
    sub.f32 %f11, %f2, %f10; mul.f32 %f11, %f11, 0f3FB8AA3B; ex2.approx.f32 %f11, %f11;
    sub.f32 %f12, %f6, %f10; mul.f32 %f12, %f12, 0f3FB8AA3B; ex2.approx.f32 %f12, %f12;
    mul.f32 %f4, %f4, %f11; fma.rn.f32 %f4, %f8, %f12, %f4;
    mul.f32 %f5, %f5, %f11; fma.rn.f32 %f5, %f9, %f12, %f5;
    mul.f32 %f3, %f3, %f11; fma.rn.f32 %f3, %f7, %f12, %f3;
    mov.f32 %f2, %f10;

L_Q38RDQ_NEXT:
    add.u64 %rd5, %rd5, 1024;
    add.u64 %rd7, %rd7, 8;
    add.u32 %r9, %r9, 1;
    bra L_Q38RDQ_LOOP;

L_Q38RDQ_DONE:
    rcp.approx.f32 %f3, %f3;
    mul.f32 %f4, %f4, %f3; mul.f32 %f5, %f5, %f3;

    cvt.u64.u32 %rd8, %r7; shl.b64 %rd8, %rd8, 10; add.u64 %rd8, %rd8, %rd6;
    add.u64 %rd9, %rd2, %rd8;
    ld.global.f32 %f13, [%rd9]; ld.global.f32 %f14, [%rd9 + 512];
    mul.f32 %f13, %f13, 0fBFB8AA3B; ex2.approx.f32 %f13, %f13; add.f32 %f13, %f13, 1.0; rcp.approx.f32 %f13, %f13;
    mul.f32 %f14, %f14, 0fBFB8AA3B; ex2.approx.f32 %f14, %f14; add.f32 %f14, %f14, 1.0; rcp.approx.f32 %f14, %f14;
    mul.f32 %f4, %f4, %f13; mul.f32 %f5, %f5, %f14;

    // If p_xs == 0: write BF16 [B, nq, 256] directly to p_xq with zero barriers
    setp.eq.u64 %p4, %rd12, 0;
    @!%p4 bra L_Q38RDQ_FP8;
    shfl.sync.bfly.b32 %f18, %f4, 1, 0x1f, 0xffffffff;
    cvt.rn.bf16x2.f32 %pk0, %f18, %f4;
    shfl.sync.bfly.b32 %f19, %f5, 1, 0x1f, 0xffffffff;
    cvt.rn.bf16x2.f32 %pk1, %f19, %f5;
    // @PDL_LAUNCH
    and.b32 %r13, %r3, 1; setp.eq.u32 %p4, %r13, 0;
    @!%p4 bra L_Q38RDQ_EXIT;
    cvt.u64.u32 %rd8, %r7; shl.b64 %rd8, %rd8, 9; // head_idx * 512 bytes (256 BF16)
    shr.u32 %r13, %r3, 1; cvt.u64.u32 %rd3, %r13; shl.b64 %rd3, %rd3, 2; // (tid/2) * 4 bytes
    add.u64 %rd9, %rd11, %rd8; add.u64 %rd9, %rd9, %rd3;
    st.global.b32 [%rd9 +   0], %pk0;
    st.global.b32 [%rd9 + 256], %pk1;
    ret;
L_Q38RDQ_FP8:
    // Quantize block 0 (%f4, dims 0..127)
    abs.f32 %f15, %f4;
    shfl.sync.bfly.b32 %f16, %f15, 16, 0x1f, 0xffffffff; max.f32 %f15, %f15, %f16;
    shfl.sync.bfly.b32 %f16, %f15,  8, 0x1f, 0xffffffff; max.f32 %f15, %f15, %f16;
    shfl.sync.bfly.b32 %f16, %f15,  4, 0x1f, 0xffffffff; max.f32 %f15, %f15, %f16;
    shfl.sync.bfly.b32 %f16, %f15,  2, 0x1f, 0xffffffff; max.f32 %f15, %f15, %f16;
    shfl.sync.bfly.b32 %f16, %f15,  1, 0x1f, 0xffffffff; max.f32 %f15, %f15, %f16;
    mov.u64 %rd10, s_wmax; cvt.u64.u32 %rd13, %r10; shl.b64 %rd13, %rd13, 2; add.u64 %rd10, %rd10, %rd13;
    @%p3 st.shared.f32 [%rd10], %f15;
    bar.sync 0;
    ld.shared.f32 %f15, [s_wmax +  0]; ld.shared.f32 %f16, [s_wmax +  4]; max.f32 %f15, %f15, %f16;
    ld.shared.f32 %f17, [s_wmax +  8]; ld.shared.f32 %f18, [s_wmax + 12]; max.f32 %f17, %f17, %f18;
    max.f32 %f15, %f15, %f17;
    mul.f32 %f16, %f15, 0f3B124925;
    setp.gt.f32 %p4, %f15, 0f00000000;
    div.rn.f32 %f17, 0f43E00000, %f15;
    selp.f32 %f17, %f17, 0.0, %p4;
    mul.f32 %f4, %f4, %f17;
    shfl.sync.bfly.b32 %f18, %f4, 1, 0x1f, 0xffffffff;
    cvt.rn.satfinite.e4m3x2.f32 %he0, %f18, %f4;
    and.b32 %r12, %r3, 1; setp.eq.u32 %p4, %r12, 0;
    mov.u64 %rd13, s_q0; cvt.u64.u32 %rd3, %r3; add.u64 %rd13, %rd13, %rd3;
    @%p4 st.shared.b16 [%rd13], %he0;
    bar.sync 0;

    // Quantize block 1 (%f5, dims 128..255)
    abs.f32 %f15, %f5;
    shfl.sync.bfly.b32 %f19, %f15, 16, 0x1f, 0xffffffff; max.f32 %f15, %f15, %f19;
    shfl.sync.bfly.b32 %f19, %f15,  8, 0x1f, 0xffffffff; max.f32 %f15, %f15, %f19;
    shfl.sync.bfly.b32 %f19, %f15,  4, 0x1f, 0xffffffff; max.f32 %f15, %f15, %f19;
    shfl.sync.bfly.b32 %f19, %f15,  2, 0x1f, 0xffffffff; max.f32 %f15, %f15, %f19;
    shfl.sync.bfly.b32 %f19, %f15,  1, 0x1f, 0xffffffff; max.f32 %f15, %f15, %f19;
    @%p3 st.shared.f32 [%rd10], %f15;
    bar.sync 0;
    ld.shared.f32 %f15, [s_wmax +  0]; ld.shared.f32 %f19, [s_wmax +  4]; max.f32 %f15, %f15, %f19;
    ld.shared.f32 %f17, [s_wmax +  8]; ld.shared.f32 %f18, [s_wmax + 12]; max.f32 %f17, %f17, %f18;
    max.f32 %f15, %f15, %f17;
    mul.f32 %f19, %f15, 0f3B124925;
    setp.gt.f32 %p4, %f15, 0f00000000;
    div.rn.f32 %f17, 0f43E00000, %f15;
    selp.f32 %f17, %f17, 0.0, %p4;
    mul.f32 %f5, %f5, %f17;
    shfl.sync.bfly.b32 %f18, %f5, 1, 0x1f, 0xffffffff;
    cvt.rn.satfinite.e4m3x2.f32 %he1, %f18, %f5;
    and.b32 %r12, %r3, 1; setp.eq.u32 %p4, %r12, 0;
    mov.u64 %rd13, s_q1; cvt.u64.u32 %rd3, %r3; add.u64 %rd13, %rd13, %rd3;
    @%p4 st.shared.b16 [%rd13], %he1;
    bar.sync 0;
    // @PDL_LAUNCH

    // Coalesced 4-byte stores (threads 0..31 write s_q0[0..127] and s_q1[0..127])
    setp.lt.u32 %p4, %r3, 32;
    @!%p4 bra L_Q38RDQ_EXIT;
    cvt.u64.u32 %rd8, %r7; shl.b64 %rd8, %rd8, 8; // head_idx * 256 bytes
    cvt.u64.u32 %rd3, %r3; shl.b64 %rd3, %rd3, 2;
    mov.u64 %rd13, s_q0; add.u64 %rd13, %rd13, %rd3; ld.shared.b32 %pk0, [%rd13];
    add.u64 %rd9, %rd11, %rd8; add.u64 %rd9, %rd9, %rd3; st.global.b32 [%rd9], %pk0;
    mov.u64 %rd13, s_q1; add.u64 %rd13, %rd13, %rd3; ld.shared.b32 %pk0, [%rd13];
    st.global.b32 [%rd9 + 128], %pk0;

    setp.eq.u32 %p4, %r3, 0;
    @!%p4 bra L_Q38RDQ_EXIT;
    cvt.u64.u32 %rd8, %r7; shl.b64 %rd8, %rd8, 3; add.u64 %rd8, %rd12, %rd8; // (head_idx * 2) * 4
    st.global.f32 [%rd8 + 0], %f16;
    st.global.f32 [%rd8 + 4], %f19;

L_Q38RDQ_EXIT:
    ret;
}

// ============================================================================
// q4_hc_sk_reduce_silu_bf16
//   S3b v3 4-wide unrolled SK-reduce + silu(x*inv_hc) + BF16 pack [M, 256].
//   Grid=(M, 1, 1), Block=128. Exact ascending s=0..sk-1 order (0-ULP BI64).
// ============================================================================
.visible .entry q4_hc_sk_reduce_silu_bf16(
    .param .u64 p_part,
    .param .u64 p_out_bf16,
    .param .u32 p_M,
    .param .u32 p_sk,
    .param .f32 p_inv_hc
)
{
    .reg .pred %p<4>;
    .reg .b32  %hb0;
    .reg .u32  %r<10>;
    .reg .u64  %rd<14>;
    .reg .f32  %f<8>, %ft<8>;

    ld.param.u64 %rd0, [p_part];
    ld.param.u64 %rd1, [p_out_bf16];
    ld.param.u32 %r0,  [p_M];
    ld.param.u32 %r1,  [p_sk];
    ld.param.f32 %f6,  [p_inv_hc];

    mov.u32 %r2, %ctaid.x;
    mov.u32 %r3, %tid.x;

    shl.b32 %r4, %r2, 8; shl.b32 %r5, %r3, 1; add.u32 %r4, %r4, %r5;
    cvt.u64.u32 %rd2, %r4; shl.b64 %rd2, %rd2, 2; add.u64 %rd2, %rd0, %rd2;
    cvt.u64.u32 %rd3, %r0; shl.b64 %rd3, %rd3, 10;
    shl.b64 %rd5, %rd3, 1; add.u64 %rd6, %rd5, %rd3; shl.b64 %rd7, %rd3, 2;

    // @PDL_WAIT
    mov.u32 %r6, 0;
L_HCSKB_SK4:
    add.u32 %r7, %r6, 4;
    setp.gt.u32 %p0, %r7, %r1;
    @%p0 bra L_HCSKB_SK1;
    add.u64 %rd8, %rd2, %rd3; add.u64 %rd9, %rd2, %rd5; add.u64 %rd10, %rd2, %rd6;
    ld.global.v2.f32 {%ft0, %ft1}, [%rd2];
    ld.global.v2.f32 {%ft2, %ft3}, [%rd8];
    ld.global.v2.f32 {%ft4, %ft5}, [%rd9];
    ld.global.v2.f32 {%ft6, %ft7}, [%rd10];
    setp.eq.u32 %p1, %r6, 0;
    @%p1 mov.f32 %f0, %ft0; @!%p1 add.f32 %f0, %f0, %ft0;
    @%p1 mov.f32 %f1, %ft1; @!%p1 add.f32 %f1, %f1, %ft1;
    add.f32 %f0, %f0, %ft2; add.f32 %f1, %f1, %ft3;
    add.f32 %f0, %f0, %ft4; add.f32 %f1, %f1, %ft5;
    add.f32 %f0, %f0, %ft6; add.f32 %f1, %f1, %ft7;
    add.u64 %rd2, %rd2, %rd7;
    add.u32 %r6, %r6, 4;
    bra L_HCSKB_SK4;
L_HCSKB_SK1:
    setp.ge.u32 %p0, %r6, %r1;
    @%p0 bra L_HCSKB_ACT;
    ld.global.v2.f32 {%f2, %f3}, [%rd2];
    setp.eq.u32 %p1, %r6, 0;
    @%p1 mov.f32 %f0, %f2; @!%p1 add.f32 %f0, %f0, %f2;
    @%p1 mov.f32 %f1, %f3; @!%p1 add.f32 %f1, %f1, %f3;
    add.u64 %rd2, %rd2, %rd3;
    add.u32 %r6, %r6, 1;
    bra L_HCSKB_SK1;
L_HCSKB_ACT:
    mul.f32 %f0, %f0, %f6; mul.f32 %f4, %f0, 0fBFB8AA3B; ex2.approx.f32 %f4, %f4; add.f32 %f4, %f4, 1.0; rcp.approx.f32 %f4, %f4; mul.f32 %f0, %f0, %f4;
    mul.f32 %f1, %f1, %f6; mul.f32 %f5, %f1, 0fBFB8AA3B; ex2.approx.f32 %f5, %f5; add.f32 %f5, %f5, 1.0; rcp.approx.f32 %f5, %f5; mul.f32 %f1, %f1, %f5;
    cvt.rn.bf16x2.f32 %hb0, %f1, %f0;
    // @PDL_LAUNCH
    cvt.u64.u32 %rd4, %r4; shl.b64 %rd4, %rd4, 1; add.u64 %rd4, %rd1, %rd4;
    st.global.b32 [%rd4], %hb0;
    ret;
}

// ============================================================================
// q4_shared_sk_reduce_swiglu_bf16
//   S3b v3 4-wide unrolled Split-K reduce for shared_gate + shared_up + SwiGLU -> BF16.
//   Grid=(sh_id/128, M, 1), Block=32. Exact ascending s=0..sk-1 order (0-ULP BI64).
// ============================================================================
.visible .entry q4_shared_sk_reduce_swiglu_bf16(
    .param .u64 p_part_g,
    .param .u64 p_part_u,
    .param .u64 p_out_bf16,
    .param .u32 p_M,
    .param .u32 p_sh_id,
    .param .u32 p_sk
)
{
    .reg .pred %p<4>;
    .reg .b32  %hb<2>;
    .reg .u32  %r<12>;
    .reg .u64  %rd<18>;
    .reg .f32  %fg<4>, %fu<4>, %tg<16>, %tu<16>, %fs<4>;

    ld.param.u64 %rd0, [p_part_g];
    ld.param.u64 %rd1, [p_part_u];
    ld.param.u64 %rd2, [p_out_bf16];
    ld.param.u32 %r0,  [p_M];
    ld.param.u32 %r1,  [p_sh_id];
    ld.param.u32 %r2,  [p_sk];

    mov.u32 %r3, %ctaid.x;
    mov.u32 %r4, %ctaid.y;
    mov.u32 %r5, %tid.x;

    shl.b32 %r6, %r3, 7; shl.b32 %r7, %r5, 2; add.u32 %r6, %r6, %r7;
    mul.lo.u32 %r8, %r4, %r1; add.u32 %r8, %r8, %r6;
    cvt.u64.u32 %rd3, %r8;
    shl.b64 %rd8, %rd3, 2;
    add.u64 %rd4, %rd0, %rd8;
    add.u64 %rd5, %rd1, %rd8;
    shl.b64 %rd9, %rd3, 1;
    add.u64 %rd6, %rd2, %rd9;
    mul.wide.u32 %rd7, %r0, %r1; shl.b64 %rd7, %rd7, 2;
    shl.b64 %rd10, %rd7, 1; add.u64 %rd11, %rd10, %rd7; shl.b64 %rd12, %rd7, 2;

    // @PDL_WAIT
    mov.u32 %r9, 0;
L_SSWB_SK4:
    add.u32 %r10, %r9, 4;
    setp.gt.u32 %p0, %r10, %r2;
    @%p0 bra L_SSWB_SK1;
    add.u64 %rd13, %rd4, %rd7; add.u64 %rd14, %rd4, %rd10; add.u64 %rd15, %rd4, %rd11;
    ld.global.v4.f32 {%tg0,  %tg1,  %tg2,  %tg3},  [%rd4];
    ld.global.v4.f32 {%tg4,  %tg5,  %tg6,  %tg7},  [%rd13];
    ld.global.v4.f32 {%tg8,  %tg9,  %tg10, %tg11}, [%rd14];
    ld.global.v4.f32 {%tg12, %tg13, %tg14, %tg15}, [%rd15];
    add.u64 %rd13, %rd5, %rd7; add.u64 %rd14, %rd5, %rd10; add.u64 %rd15, %rd5, %rd11;
    ld.global.v4.f32 {%tu0,  %tu1,  %tu2,  %tu3},  [%rd5];
    ld.global.v4.f32 {%tu4,  %tu5,  %tu6,  %tu7},  [%rd13];
    ld.global.v4.f32 {%tu8,  %tu9,  %tu10, %tu11}, [%rd14];
    ld.global.v4.f32 {%tu12, %tu13, %tu14, %tu15}, [%rd15];
    setp.eq.u32 %p1, %r9, 0;
    @%p1 bra L_SSWB_F4;
    add.f32 %fg0, %fg0, %tg0; add.f32 %fg1, %fg1, %tg1; add.f32 %fg2, %fg2, %tg2; add.f32 %fg3, %fg3, %tg3;
    add.f32 %fu0, %fu0, %tu0; add.f32 %fu1, %fu1, %tu1; add.f32 %fu2, %fu2, %tu2; add.f32 %fu3, %fu3, %tu3;
    bra L_SSWB_A3;
L_SSWB_F4:
    mov.f32 %fg0, %tg0; mov.f32 %fg1, %tg1; mov.f32 %fg2, %tg2; mov.f32 %fg3, %tg3;
    mov.f32 %fu0, %tu0; mov.f32 %fu1, %tu1; mov.f32 %fu2, %tu2; mov.f32 %fu3, %tu3;
L_SSWB_A3:
    add.f32 %fg0, %fg0, %tg4;  add.f32 %fg1, %fg1, %tg5;  add.f32 %fg2, %fg2, %tg6;  add.f32 %fg3, %fg3, %tg7;
    add.f32 %fg0, %fg0, %tg8;  add.f32 %fg1, %fg1, %tg9;  add.f32 %fg2, %fg2, %tg10; add.f32 %fg3, %fg3, %tg11;
    add.f32 %fg0, %fg0, %tg12; add.f32 %fg1, %fg1, %tg13; add.f32 %fg2, %fg2, %tg14; add.f32 %fg3, %fg3, %tg15;
    add.f32 %fu0, %fu0, %tu4;  add.f32 %fu1, %fu1, %tu5;  add.f32 %fu2, %fu2, %tu6;  add.f32 %fu3, %fu3, %tu7;
    add.f32 %fu0, %fu0, %tu8;  add.f32 %fu1, %fu1, %tu9;  add.f32 %fu2, %fu2, %tu10; add.f32 %fu3, %fu3, %tu11;
    add.f32 %fu0, %fu0, %tu12; add.f32 %fu1, %fu1, %tu13; add.f32 %fu2, %fu2, %tu14; add.f32 %fu3, %fu3, %tu15;
    add.u64 %rd4, %rd4, %rd12; add.u64 %rd5, %rd5, %rd12;
    add.u32 %r9, %r9, 4;
    bra L_SSWB_SK4;
L_SSWB_SK1:
    setp.ge.u32 %p0, %r9, %r2;
    @%p0 bra L_SSWB_ACT;
    ld.global.v4.f32 {%tg0, %tg1, %tg2, %tg3}, [%rd4];
    ld.global.v4.f32 {%tu0, %tu1, %tu2, %tu3}, [%rd5];
    setp.eq.u32 %p1, %r9, 0;
    @%p1 mov.f32 %fg0, %tg0; @!%p1 add.f32 %fg0, %fg0, %tg0;
    @%p1 mov.f32 %fg1, %tg1; @!%p1 add.f32 %fg1, %fg1, %tg1;
    @%p1 mov.f32 %fg2, %tg2; @!%p1 add.f32 %fg2, %fg2, %tg2;
    @%p1 mov.f32 %fg3, %tg3; @!%p1 add.f32 %fg3, %fg3, %tg3;
    @%p1 mov.f32 %fu0, %tu0; @!%p1 add.f32 %fu0, %fu0, %tu0;
    @%p1 mov.f32 %fu1, %tu1; @!%p1 add.f32 %fu1, %fu1, %tu1;
    @%p1 mov.f32 %fu2, %tu2; @!%p1 add.f32 %fu2, %fu2, %tu2;
    @%p1 mov.f32 %fu3, %tu3; @!%p1 add.f32 %fu3, %fu3, %tu3;
    add.u64 %rd4, %rd4, %rd7; add.u64 %rd5, %rd5, %rd7;
    add.u32 %r9, %r9, 1;
    bra L_SSWB_SK1;

L_SSWB_ACT:
    mul.f32 %fs0, %fg0, 0fBFB8AA3B; ex2.approx.f32 %fs0, %fs0; add.f32 %fs0, %fs0, 1.0; rcp.approx.f32 %fs0, %fs0; mul.f32 %fg0, %fg0, %fs0; mul.f32 %fg0, %fg0, %fu0;
    mul.f32 %fs1, %fg1, 0fBFB8AA3B; ex2.approx.f32 %fs1, %fs1; add.f32 %fs1, %fs1, 1.0; rcp.approx.f32 %fs1, %fs1; mul.f32 %fg1, %fg1, %fs1; mul.f32 %fg1, %fg1, %fu1;
    mul.f32 %fs2, %fg2, 0fBFB8AA3B; ex2.approx.f32 %fs2, %fs2; add.f32 %fs2, %fs2, 1.0; rcp.approx.f32 %fs2, %fs2; mul.f32 %fg2, %fg2, %fs2; mul.f32 %fg2, %fg2, %fu2;
    mul.f32 %fs3, %fg3, 0fBFB8AA3B; ex2.approx.f32 %fs3, %fs3; add.f32 %fs3, %fs3, 1.0; rcp.approx.f32 %fs3, %fs3; mul.f32 %fg3, %fg3, %fs3; mul.f32 %fg3, %fg3, %fu3;
    cvt.rn.bf16x2.f32 %hb0, %fg1, %fg0;
    cvt.rn.bf16x2.f32 %hb1, %fg3, %fg2;
    // @PDL_LAUNCH
    st.global.v2.b32 [%rd6], {%hb0, %hb1};
    ret;
}

// ============================================================================
// q4_f32_to_bf16_vec
//   S6a vectorized F32 -> BF16 conversion (4 elems/thread, 128 threads/CTA).
//   Grid: (ceil(n / 512), 1, 1), Block: (128, 1, 1). 0-ULP bit-exact cvt.rn.
// ============================================================================
.visible .entry q4_f32_to_bf16_vec(
    .param .u64 p_src,
    .param .u64 p_dst,
    .param .u32 p_n
)
{
    .reg .pred %p<3>;
    .reg .b32  %hb<2>;
    .reg .u32  %r<6>;
    .reg .u64  %rd<6>;
    .reg .f32  %f<4>;

    ld.param.u64 %rd0, [p_src];
    ld.param.u64 %rd1, [p_dst];
    ld.param.u32 %r0,  [p_n];

    mov.u32 %r1, %ctaid.x; shl.b32 %r1, %r1, 7;
    mov.u32 %r2, %tid.x;   add.u32 %r1, %r1, %r2;
    shl.b32 %r1, %r1, 2;                           // idx = (cta*128 + tid) * 4
    add.u32 %r3, %r1, 4;
    setp.le.u32 %p0, %r3, %r0;
    // @PDL_WAIT
    @!%p0 bra L_F2B_TAIL;
    cvt.u64.u32 %rd2, %r1;
    shl.b64 %rd3, %rd2, 2; add.u64 %rd3, %rd0, %rd3;
    shl.b64 %rd4, %rd2, 1; add.u64 %rd4, %rd1, %rd4;
    ld.global.v4.f32 {%f0, %f1, %f2, %f3}, [%rd3];
    cvt.rn.bf16x2.f32 %hb0, %f1, %f0;
    cvt.rn.bf16x2.f32 %hb1, %f3, %f2;
    // @PDL_LAUNCH
    st.global.v2.b32 [%rd4], {%hb0, %hb1};
    ret;
L_F2B_TAIL:
    // @PDL_LAUNCH
    mov.u32 %r4, 0;
L_F2B_TL:
    add.u32 %r5, %r1, %r4;
    setp.ge.u32 %p1, %r5, %r0;
    @%p1 bra L_F2B_EXIT;
    cvt.u64.u32 %rd2, %r5;
    shl.b64 %rd3, %rd2, 2; add.u64 %rd3, %rd0, %rd3;
    shl.b64 %rd4, %rd2, 1; add.u64 %rd4, %rd1, %rd4;
    ld.global.f32 %f0, [%rd3];
    cvt.rn.bf16x2.f32 %hb0, %f0, %f0;
    and.b32 %r3, %hb0, 0xFFFF;
    st.global.u16 [%rd4], %r3;
    add.u32 %r4, %r4, 1;
    setp.lt.u32 %p2, %r4, 4;
    @%p2 bra L_F2B_TL;
L_F2B_EXIT:
    ret;
}

// ============================================================================
// q4_ple_dilated_conv_add_par_f32
//   2D parallel 4-tap dilated causal conv1d (dilation=3: t-9, t-6, t-3, t)
//   + SiLU + residual add into p_h_inout. 0-ULP bit-identical to serial
//   q4_ple_dilated_conv_add_f32.
//   Grid: (ceil(C/128), ceil(M/8), 1), Block: (128, 1, 1).
// ============================================================================
.visible .entry q4_ple_dilated_conv_add_par_f32(
    .param .u64 p_gv,
    .param .u64 p_gvn,
    .param .u64 p_state9,
    .param .u64 p_w_bf16,
    .param .u64 p_h_inout,
    .param .u32 p_M,
    .param .u32 p_C
)
{
    .reg .pred %p<5>;
    .reg .u32  %r<14>;
    .reg .u64  %rd<16>;
    .reg .f32  %f<14>;

    ld.param.u64 %rd0, [p_gv];
    ld.param.u64 %rd1, [p_gvn];
    ld.param.u64 %rd2, [p_state9];
    ld.param.u64 %rd3, [p_w_bf16];
    ld.param.u64 %rd4, [p_h_inout];
    ld.param.u32 %r0,  [p_M];
    ld.param.u32 %r1,  [p_C];

    mov.u32 %r2, %ctaid.x; shl.b32 %r2, %r2, 7; mov.u32 %r3, %tid.x; add.u32 %r2, %r2, %r3;
    setp.ge.u32 %p0, %r2, %r1; @%p0 bra L_PDCP_EXIT;

    // Load 4 BF16 weights once per 8 tokens
    cvt.u64.u32 %rd5, %r2; shl.b64 %rd6, %rd5, 3; add.u64 %rd6, %rd3, %rd6;
    ld.global.nc.v2.u32 {%r4, %r5}, [%rd6];
    shl.b32 %r6, %r4, 16;         mov.b32 %f0, %r6; // w0 (t-9)
    and.b32 %r6, %r4, 0xFFFF0000; mov.b32 %f1, %r6; // w1 (t-6)
    shl.b32 %r6, %r5, 16;         mov.b32 %f2, %r6; // w2 (t-3)
    and.b32 %r6, %r5, 0xFFFF0000; mov.b32 %f3, %r6; // w3 (t)

    cvt.u64.u32 %rd7, %r1; shl.b64 %rd7, %rd7, 2;   // C * 4 bytes
    shl.b64 %rd8, %rd5, 2;                          // c * 4 bytes
    mov.u32 %r7, %ctaid.y; shl.b32 %r7, %r7, 3;     // t0 = by * 8
    add.u32 %r8, %r7, 8; min.u32 %r8, %r8, %r0;     // t_end = min(t0 + 8, M)

L_PDCP_LOOP:
    setp.ge.u32 %p0, %r7, %r8; @%p0 bra L_PDCP_EXIT;

    // tap t-9 -> %f4
    setp.ge.u32 %p1, %r7, 9;
    @%p1 bra L_PDCP_T9G;
    mul.wide.u32 %rd9, %r7, %r1; shl.b64 %rd9, %rd9, 2; add.u64 %rd9, %rd9, %rd8; add.u64 %rd9, %rd2, %rd9;
    ld.global.f32 %f4, [%rd9];
    bra L_PDCP_T6;
L_PDCP_T9G:
    sub.u32 %r9, %r7, 9;
    mul.wide.u32 %rd9, %r9, %r1; shl.b64 %rd9, %rd9, 2; add.u64 %rd9, %rd9, %rd8; add.u64 %rd9, %rd1, %rd9;
    ld.global.f32 %f4, [%rd9];

L_PDCP_T6:
    setp.ge.u32 %p2, %r7, 6;
    @%p2 bra L_PDCP_T6G;
    add.u32 %r9, %r7, 3;
    mul.wide.u32 %rd9, %r9, %r1; shl.b64 %rd9, %rd9, 2; add.u64 %rd9, %rd9, %rd8; add.u64 %rd9, %rd2, %rd9;
    ld.global.f32 %f5, [%rd9];
    bra L_PDCP_T3;
L_PDCP_T6G:
    sub.u32 %r9, %r7, 6;
    mul.wide.u32 %rd9, %r9, %r1; shl.b64 %rd9, %rd9, 2; add.u64 %rd9, %rd9, %rd8; add.u64 %rd9, %rd1, %rd9;
    ld.global.f32 %f5, [%rd9];

L_PDCP_T3:
    setp.ge.u32 %p3, %r7, 3;
    @%p3 bra L_PDCP_T3G;
    add.u32 %r9, %r7, 6;
    mul.wide.u32 %rd9, %r9, %r1; shl.b64 %rd9, %rd9, 2; add.u64 %rd9, %rd9, %rd8; add.u64 %rd9, %rd2, %rd9;
    ld.global.f32 %f6, [%rd9];
    bra L_PDCP_T0;
L_PDCP_T3G:
    sub.u32 %r9, %r7, 3;
    mul.wide.u32 %rd9, %r9, %r1; shl.b64 %rd9, %rd9, 2; add.u64 %rd9, %rd9, %rd8; add.u64 %rd9, %rd1, %rd9;
    ld.global.f32 %f6, [%rd9];

L_PDCP_T0:
    mul.wide.u32 %rd10, %r7, %r1; shl.b64 %rd10, %rd10, 2; add.u64 %rd10, %rd10, %rd8;
    add.u64 %rd11, %rd1, %rd10; ld.global.f32 %f7, [%rd11]; // x_t = gvn[t, c]
    add.u64 %rd12, %rd0, %rd10; ld.global.f32 %f10, [%rd12]; // gv[t, c]
    add.u64 %rd13, %rd4, %rd10; ld.global.f32 %f11, [%rd13]; // h[t, c]

    mul.f32    %f8, %f4, %f0;
    fma.rn.f32 %f8, %f5, %f1, %f8;
    fma.rn.f32 %f8, %f6, %f2, %f8;
    fma.rn.f32 %f8, %f7, %f3, %f8;
    mul.f32 %f9, %f8, 0fBFB8AA3B; ex2.approx.f32 %f9, %f9; add.f32 %f9, %f9, 1.0; rcp.approx.f32 %f9, %f9;
    mul.f32 %f8, %f8, %f9;
    add.f32 %f11, %f11, %f10;
    add.f32 %f11, %f11, %f8;
    st.global.f32 [%rd13], %f11;

    add.u32 %r7, %r7, 1;
    bra L_PDCP_LOOP;

L_PDCP_EXIT:
    ret;
}

// ============================================================================
// q4_ple_conv_update_state_f32
//   Updates 9-row PLE dilated conv ring buffer after q4_ple_dilated_conv_add_par_f32.
//   Grid: (ceil(C/128), 1, 1), Block: (128, 1, 1).
// ============================================================================
.visible .entry q4_ple_conv_update_state_f32(
    .param .u64 p_gvn,
    .param .u64 p_state9,
    .param .u32 p_M,
    .param .u32 p_C
)
{
    .reg .pred %p<2>;
    .reg .u32  %r<8>;
    .reg .u64  %rd<10>;
    .reg .f32  %fs<9>;

    ld.param.u64 %rd0, [p_gvn];
    ld.param.u64 %rd1, [p_state9];
    ld.param.u32 %r0,  [p_M];
    ld.param.u32 %r1,  [p_C];

    mov.u32 %r2, %ctaid.x; shl.b32 %r2, %r2, 7; mov.u32 %r3, %tid.x; add.u32 %r2, %r2, %r3;
    setp.ge.u32 %p0, %r2, %r1; @%p0 bra L_PCU_EXIT;

    cvt.u64.u32 %rd2, %r2; shl.b64 %rd2, %rd2, 2;   // c * 4
    cvt.u64.u32 %rd3, %r1; shl.b64 %rd3, %rd3, 2;   // C * 4

    // Read all 9 new rows into registers before writing state9 (handles M < 9 safely)
    setp.ge.u32 %p0, %r0, 9;
    @%p0 bra L_PCU_GE9;
    // General path for M < 9: k=0..8
    // k=0
    add.u32 %r4, %r0, 0; setp.lt.u32 %p1, %r4, 9;
    @%p1 mul.wide.u32 %rd4, %r4, %r1; @%p1 shl.b64 %rd4, %rd4, 2; @%p1 add.u64 %rd4, %rd4, %rd2; @%p1 add.u64 %rd4, %rd1, %rd4;
    @!%p1 sub.u32 %r5, %r4, 9; @!%p1 mul.wide.u32 %rd4, %r5, %r1; @!%p1 shl.b64 %rd4, %rd4, 2; @!%p1 add.u64 %rd4, %rd4, %rd2; @!%p1 add.u64 %rd4, %rd0, %rd4;
    ld.global.f32 %fs0, [%rd4];
    add.u32 %r4, %r0, 1; setp.lt.u32 %p1, %r4, 9;
    @%p1 mul.wide.u32 %rd4, %r4, %r1; @%p1 shl.b64 %rd4, %rd4, 2; @%p1 add.u64 %rd4, %rd4, %rd2; @%p1 add.u64 %rd4, %rd1, %rd4;
    @!%p1 sub.u32 %r5, %r4, 9; @!%p1 mul.wide.u32 %rd4, %r5, %r1; @!%p1 shl.b64 %rd4, %rd4, 2; @!%p1 add.u64 %rd4, %rd4, %rd2; @!%p1 add.u64 %rd4, %rd0, %rd4;
    ld.global.f32 %fs1, [%rd4];
    add.u32 %r4, %r0, 2; setp.lt.u32 %p1, %r4, 9;
    @%p1 mul.wide.u32 %rd4, %r4, %r1; @%p1 shl.b64 %rd4, %rd4, 2; @%p1 add.u64 %rd4, %rd4, %rd2; @%p1 add.u64 %rd4, %rd1, %rd4;
    @!%p1 sub.u32 %r5, %r4, 9; @!%p1 mul.wide.u32 %rd4, %r5, %r1; @!%p1 shl.b64 %rd4, %rd4, 2; @!%p1 add.u64 %rd4, %rd4, %rd2; @!%p1 add.u64 %rd4, %rd0, %rd4;
    ld.global.f32 %fs2, [%rd4];
    add.u32 %r4, %r0, 3; setp.lt.u32 %p1, %r4, 9;
    @%p1 mul.wide.u32 %rd4, %r4, %r1; @%p1 shl.b64 %rd4, %rd4, 2; @%p1 add.u64 %rd4, %rd4, %rd2; @%p1 add.u64 %rd4, %rd1, %rd4;
    @!%p1 sub.u32 %r5, %r4, 9; @!%p1 mul.wide.u32 %rd4, %r5, %r1; @!%p1 shl.b64 %rd4, %rd4, 2; @!%p1 add.u64 %rd4, %rd4, %rd2; @!%p1 add.u64 %rd4, %rd0, %rd4;
    ld.global.f32 %fs3, [%rd4];
    add.u32 %r4, %r0, 4; setp.lt.u32 %p1, %r4, 9;
    @%p1 mul.wide.u32 %rd4, %r4, %r1; @%p1 shl.b64 %rd4, %rd4, 2; @%p1 add.u64 %rd4, %rd4, %rd2; @%p1 add.u64 %rd4, %rd1, %rd4;
    @!%p1 sub.u32 %r5, %r4, 9; @!%p1 mul.wide.u32 %rd4, %r5, %r1; @!%p1 shl.b64 %rd4, %rd4, 2; @!%p1 add.u64 %rd4, %rd4, %rd2; @!%p1 add.u64 %rd4, %rd0, %rd4;
    ld.global.f32 %fs4, [%rd4];
    add.u32 %r4, %r0, 5; setp.lt.u32 %p1, %r4, 9;
    @%p1 mul.wide.u32 %rd4, %r4, %r1; @%p1 shl.b64 %rd4, %rd4, 2; @%p1 add.u64 %rd4, %rd4, %rd2; @%p1 add.u64 %rd4, %rd1, %rd4;
    @!%p1 sub.u32 %r5, %r4, 9; @!%p1 mul.wide.u32 %rd4, %r5, %r1; @!%p1 shl.b64 %rd4, %rd4, 2; @!%p1 add.u64 %rd4, %rd4, %rd2; @!%p1 add.u64 %rd4, %rd0, %rd4;
    ld.global.f32 %fs5, [%rd4];
    add.u32 %r4, %r0, 6; setp.lt.u32 %p1, %r4, 9;
    @%p1 mul.wide.u32 %rd4, %r4, %r1; @%p1 shl.b64 %rd4, %rd4, 2; @%p1 add.u64 %rd4, %rd4, %rd2; @%p1 add.u64 %rd4, %rd1, %rd4;
    @!%p1 sub.u32 %r5, %r4, 9; @!%p1 mul.wide.u32 %rd4, %r5, %r1; @!%p1 shl.b64 %rd4, %rd4, 2; @!%p1 add.u64 %rd4, %rd4, %rd2; @!%p1 add.u64 %rd4, %rd0, %rd4;
    ld.global.f32 %fs6, [%rd4];
    add.u32 %r4, %r0, 7; setp.lt.u32 %p1, %r4, 9;
    @%p1 mul.wide.u32 %rd4, %r4, %r1; @%p1 shl.b64 %rd4, %rd4, 2; @%p1 add.u64 %rd4, %rd4, %rd2; @%p1 add.u64 %rd4, %rd1, %rd4;
    @!%p1 sub.u32 %r5, %r4, 9; @!%p1 mul.wide.u32 %rd4, %r5, %r1; @!%p1 shl.b64 %rd4, %rd4, 2; @!%p1 add.u64 %rd4, %rd4, %rd2; @!%p1 add.u64 %rd4, %rd0, %rd4;
    ld.global.f32 %fs7, [%rd4];
    add.u32 %r4, %r0, 8; setp.lt.u32 %p1, %r4, 9;
    @%p1 mul.wide.u32 %rd4, %r4, %r1; @%p1 shl.b64 %rd4, %rd4, 2; @%p1 add.u64 %rd4, %rd4, %rd2; @%p1 add.u64 %rd4, %rd1, %rd4;
    @!%p1 sub.u32 %r5, %r4, 9; @!%p1 mul.wide.u32 %rd4, %r5, %r1; @!%p1 shl.b64 %rd4, %rd4, 2; @!%p1 add.u64 %rd4, %rd4, %rd2; @!%p1 add.u64 %rd4, %rd0, %rd4;
    ld.global.f32 %fs8, [%rd4];
    bra L_PCU_ST;

L_PCU_GE9:
    sub.u32 %r4, %r0, 9;
    mul.wide.u32 %rd4, %r4, %r1; shl.b64 %rd4, %rd4, 2; add.u64 %rd4, %rd4, %rd2; add.u64 %rd4, %rd0, %rd4;
    ld.global.f32 %fs0, [%rd4]; add.u64 %rd4, %rd4, %rd3;
    ld.global.f32 %fs1, [%rd4]; add.u64 %rd4, %rd4, %rd3;
    ld.global.f32 %fs2, [%rd4]; add.u64 %rd4, %rd4, %rd3;
    ld.global.f32 %fs3, [%rd4]; add.u64 %rd4, %rd4, %rd3;
    ld.global.f32 %fs4, [%rd4]; add.u64 %rd4, %rd4, %rd3;
    ld.global.f32 %fs5, [%rd4]; add.u64 %rd4, %rd4, %rd3;
    ld.global.f32 %fs6, [%rd4]; add.u64 %rd4, %rd4, %rd3;
    ld.global.f32 %fs7, [%rd4]; add.u64 %rd4, %rd4, %rd3;
    ld.global.f32 %fs8, [%rd4];

L_PCU_ST:
    add.u64 %rd5, %rd1, %rd2;
    st.global.f32 [%rd5], %fs0; add.u64 %rd5, %rd5, %rd3;
    st.global.f32 [%rd5], %fs1; add.u64 %rd5, %rd5, %rd3;
    st.global.f32 [%rd5], %fs2; add.u64 %rd5, %rd5, %rd3;
    st.global.f32 [%rd5], %fs3; add.u64 %rd5, %rd5, %rd3;
    st.global.f32 [%rd5], %fs4; add.u64 %rd5, %rd5, %rd3;
    st.global.f32 [%rd5], %fs5; add.u64 %rd5, %rd5, %rd3;
    st.global.f32 [%rd5], %fs6; add.u64 %rd5, %rd5, %rd3;
    st.global.f32 [%rd5], %fs7; add.u64 %rd5, %rd5, %rd3;
    st.global.f32 [%rd5], %fs8;

L_PCU_EXIT:
    ret;
}

// ============================================================================
// q4_hc_combine_norm_quant_inj_4cta_hbf16
//   Wave S4-3 BF16 HC residual stream (halves d_h HBM traffic: 43.5 -> 21.7 GB @8K).
//   p_flags: bit 0 = inj_is_partial, bit 1 = in_h_bf16, bit 2 = out_h_bf16.
//   Grid: (4, M, 1), Block: (128, 1, 1).
// ============================================================================
.visible .entry q4_hc_combine_norm_quant_inj_4cta_hbf16(
    .param .u64 p_h_f32,
    .param .u64 p_h_bf16,
    .param .u64 p_blk,
    .param .u64 p_inj_in,
    .param .u64 p_w_norm,
    .param .u64 p_xn,
    .param .u64 p_xbf16,
    .param .u64 p_w_inj,
    .param .u64 p_out_inj,
    .param .f32 p_eps,
    .param .f32 p_inv_hc,
    .param .u32 p_do_combine,
    .param .u32 p_has_inj,
    .param .u32 p_flags
)
{
    .shared .align 16 .f32 s_warp[4];
    .shared .align 16 .f32 s_inj[16];
    .reg .pred %p<10>;
    .reg .b32  %pk<2>, %rw<8>;
    .reg .u32  %r<38>;
    .reg .u64  %rd<28>, %rd_wi<4>;
    .reg .f32  %fh<16>, %fb<16>, %ft<16>, %fi<4>, %f<14>;

    ld.param.u64 %rd0,  [p_h_f32];
    ld.param.u64 %rd25, [p_h_bf16];
    ld.param.u64 %rd1,  [p_blk];
    ld.param.u64 %rd2,  [p_inj_in];
    ld.param.u64 %rd3,  [p_w_norm];
    ld.param.u64 %rd4,  [p_xn];
    ld.param.u64 %rd15, [p_xbf16];
    ld.param.u64 %rd20, [p_w_inj];
    ld.param.u64 %rd21, [p_out_inj];
    ld.param.f32 %f9,   [p_eps];
    ld.param.f32 %f10,  [p_inv_hc];
    ld.param.u32 %r2,   [p_do_combine];
    ld.param.u32 %r3,   [p_has_inj];
    ld.param.u32 %r22,  [p_flags];

    mov.u32 %r4,  %ctaid.x;        // stream c in 0..3
    mov.u32 %r5,  %ctaid.y;        // tok in 0..M-1
    mov.u32 %r6,  %tid.x;          // 0..127
    shr.u32 %r7,  %r6, 5;          // warp 0..3
    and.b32 %r8,  %r6, 31;         // lane 0..31

    shl.b32 %r9, %r5, 2; add.u32 %r9, %r9, %r4;       // tok * 4 + c
    shl.b32 %r10, %r6, 2;                              // tid * 4
    cvt.u64.u32 %rd5, %r9; shl.b64 %rd5, %rd5, 11;    // (tok*4 + c) * 2048
    cvt.u64.u32 %rd6, %r10; add.u64 %rd17, %rd5, %rd6; // elem idx in [M, 4, 2048]
    shl.b64 %rd7, %rd17, 2;
    add.u64 %rd8,  %rd0, %rd7;     // &h_f32[tok, c, col]
    add.u64 %rd9,  %rd4, %rd7;     // &xn[tok, c, col]
    shl.b64 %rd26, %rd17, 1;
    add.u64 %rd27, %rd25, %rd26;   // &h_bf16[tok, c, col]

    cvt.u64.u32 %rd10, %r5; shl.b64 %rd10, %rd10, 11; add.u64 %rd10, %rd10, %rd6;
    shl.b64 %rd10, %rd10, 2; add.u64 %rd10, %rd1, %rd10; // &blk[tok, col]

    cvt.u64.u32 %rd11, %r4; shl.b64 %rd11, %rd11, 11; add.u64 %rd11, %rd11, %rd6;
    shl.b64 %rd11, %rd11, 1; add.u64 %rd11, %rd3, %rd11; // &w_norm[c, col]

    // Preload immutable w_norm[0..3] BEFORE griddepcontrol.wait
    ld.global.v2.u32 {%r24, %r25}, [%rd11 +    0];
    ld.global.v2.u32 {%r26, %r27}, [%rd11 + 1024];
    ld.global.v2.u32 {%r28, %r29}, [%rd11 + 2048];
    ld.global.v2.u32 {%r30, %r31}, [%rd11 + 3072];

    mov.f32 %f8, 1.0;
    setp.ne.u32 %p0, %r2, 0;       // do_combine
    setp.ne.u32 %p1, %r3, 0;       // has_inj
    and.b32 %r35, %r22, 1; setp.ne.u32 %p7, %r35, 0; // inj_is_partial
    and.b32 %r36, %r22, 2; setp.ne.u32 %p8, %r36, 0; // in_h_bf16
    and.b32 %r37, %r22, 4; setp.ne.u32 %p9, %r37, 0; // out_h_bf16

    // @PDL_WAIT
    @!%p0 bra L_H4B_NOINJ;
    @!%p1 bra L_H4B_NOINJ;
    @%p7 bra L_H4B_PARTINJ;
    cvt.u64.u32 %rd12, %r9; shl.b64 %rd12, %rd12, 2; add.u64 %rd12, %rd2, %rd12;
    ld.global.f32 %f8, [%rd12];
    bra L_H4B_NOINJ;
L_H4B_PARTINJ:
    shl.b32 %r23, %r9, 2;
    cvt.u64.u32 %rd12, %r23; shl.b64 %rd12, %rd12, 2; add.u64 %rd12, %rd2, %rd12;
    ld.global.v4.f32 {%fb0, %fb1, %fb2, %fb3}, [%rd12];
    add.rn.f32 %fb0, %fb0, %fb1; add.rn.f32 %fb2, %fb2, %fb3; add.rn.f32 %fb0, %fb0, %fb2;
    mul.rn.f32 %fb0, %fb0, %f10;
    mul.rn.f32 %fb1, %fb0, 0fBFB8AA3B; ex2.approx.f32 %fb1, %fb1; add.rn.f32 %fb1, %fb1, 1.0; rcp.approx.f32 %fb1, %fb1;
    add.rn.f32 %f8, %fb1, %fb1;
L_H4B_NOINJ:

    // Load 16 residual elems from either BF16 p_h_bf16 (half HBM) or F32 p_h_f32
    @%p8 bra L_H4B_LD_BF16;
    ld.global.v4.f32 {%fh0,  %fh1,  %fh2,  %fh3},  [%rd8 +    0];
    ld.global.v4.f32 {%fh4,  %fh5,  %fh6,  %fh7},  [%rd8 + 2048];
    ld.global.v4.f32 {%fh8,  %fh9,  %fh10, %fh11}, [%rd8 + 4096];
    ld.global.v4.f32 {%fh12, %fh13, %fh14, %fh15}, [%rd8 + 6144];
    bra L_H4B_COMB_CHK;
L_H4B_LD_BF16:
    ld.global.v2.b32 {%rw0, %rw1}, [%rd27 +    0];
    ld.global.v2.b32 {%rw2, %rw3}, [%rd27 + 1024];
    ld.global.v2.b32 {%rw4, %rw5}, [%rd27 + 2048];
    ld.global.v2.b32 {%rw6, %rw7}, [%rd27 + 3072];
    shl.b32 %r13, %rw0, 16; mov.b32 %fh0,  %r13; and.b32 %r13, %rw0, 0xFFFF0000; mov.b32 %fh1,  %r13;
    shl.b32 %r13, %rw1, 16; mov.b32 %fh2,  %r13; and.b32 %r13, %rw1, 0xFFFF0000; mov.b32 %fh3,  %r13;
    shl.b32 %r13, %rw2, 16; mov.b32 %fh4,  %r13; and.b32 %r13, %rw2, 0xFFFF0000; mov.b32 %fh5,  %r13;
    shl.b32 %r13, %rw3, 16; mov.b32 %fh6,  %r13; and.b32 %r13, %rw3, 0xFFFF0000; mov.b32 %fh7,  %r13;
    shl.b32 %r13, %rw4, 16; mov.b32 %fh8,  %r13; and.b32 %r13, %rw4, 0xFFFF0000; mov.b32 %fh9,  %r13;
    shl.b32 %r13, %rw5, 16; mov.b32 %fh10, %r13; and.b32 %r13, %rw5, 0xFFFF0000; mov.b32 %fh11, %r13;
    shl.b32 %r13, %rw6, 16; mov.b32 %fh12, %r13; and.b32 %r13, %rw6, 0xFFFF0000; mov.b32 %fh13, %r13;
    shl.b32 %r13, %rw7, 16; mov.b32 %fh14, %r13; and.b32 %r13, %rw7, 0xFFFF0000; mov.b32 %fh15, %r13;

L_H4B_COMB_CHK:
    @!%p0 bra L_H4B_STORE_H;
    ld.global.v4.f32 {%fb0,  %fb1,  %fb2,  %fb3},  [%rd10 +    0];
    ld.global.v4.f32 {%fb4,  %fb5,  %fb6,  %fb7},  [%rd10 + 2048];
    ld.global.v4.f32 {%fb8,  %fb9,  %fb10, %fb11}, [%rd10 + 4096];
    ld.global.v4.f32 {%fb12, %fb13, %fb14, %fb15}, [%rd10 + 6144];
    setp.ge.u32 %p4, %r2, 65536;
    @!%p4 bra L_H4B_COMB_APPLY;
    shr.u32 %r32, %r2, 16;
    and.b32 %r33, %r2, 0xFFFF;
    cvt.u64.u32 %rd24, %r33; shl.b64 %rd24, %rd24, 13;
    mov.u32 %r34, 1;
L_H4B_BLKSK:
    setp.ge.u32 %p5, %r34, %r32;
    @%p5 bra L_H4B_COMB_APPLY;
    add.u64 %rd10, %rd10, %rd24;
    ld.global.v4.f32 {%ft0,  %ft1,  %ft2,  %ft3},  [%rd10 +    0];
    ld.global.v4.f32 {%ft4,  %ft5,  %ft6,  %ft7},  [%rd10 + 2048];
    ld.global.v4.f32 {%ft8,  %ft9,  %ft10, %ft11}, [%rd10 + 4096];
    ld.global.v4.f32 {%ft12, %ft13, %ft14, %ft15}, [%rd10 + 6144];
    add.rn.f32 %fb0,  %fb0,  %ft0;  add.rn.f32 %fb1,  %fb1,  %ft1;  add.rn.f32 %fb2,  %fb2,  %ft2;  add.rn.f32 %fb3,  %fb3,  %ft3;
    add.rn.f32 %fb4,  %fb4,  %ft4;  add.rn.f32 %fb5,  %fb5,  %ft5;  add.rn.f32 %fb6,  %fb6,  %ft6;  add.rn.f32 %fb7,  %fb7,  %ft7;
    add.rn.f32 %fb8,  %fb8,  %ft8;  add.rn.f32 %fb9,  %fb9,  %ft9;  add.rn.f32 %fb10, %fb10, %ft10; add.rn.f32 %fb11, %fb11, %ft11;
    add.rn.f32 %fb12, %fb12, %ft12; add.rn.f32 %fb13, %fb13, %ft13; add.rn.f32 %fb14, %fb14, %ft14; add.rn.f32 %fb15, %fb15, %ft15;
    add.u32 %r34, %r34, 1;
    bra L_H4B_BLKSK;
L_H4B_COMB_APPLY:
    fma.rn.f32 %fh0,  %f8, %fb0,  %fh0;  fma.rn.f32 %fh1,  %f8, %fb1,  %fh1;
    fma.rn.f32 %fh2,  %f8, %fb2,  %fh2;  fma.rn.f32 %fh3,  %f8, %fb3,  %fh3;
    fma.rn.f32 %fh4,  %f8, %fb4,  %fh4;  fma.rn.f32 %fh5,  %f8, %fb5,  %fh5;
    fma.rn.f32 %fh6,  %f8, %fb6,  %fh6;  fma.rn.f32 %fh7,  %f8, %fb7,  %fh7;
    fma.rn.f32 %fh8,  %f8, %fb8,  %fh8;  fma.rn.f32 %fh9,  %f8, %fb9,  %fh9;
    fma.rn.f32 %fh10, %f8, %fb10, %fh10; fma.rn.f32 %fh11, %f8, %fb11, %fh11;
    fma.rn.f32 %fh12, %f8, %fb12, %fh12; fma.rn.f32 %fh13, %f8, %fb13, %fh13;
    fma.rn.f32 %fh14, %f8, %fb14, %fh14; fma.rn.f32 %fh15, %f8, %fb15, %fh15;

L_H4B_STORE_H:
    @%p9 bra L_H4B_ST_BF16;
    @!%p0 bra L_H4B_SQ;
    st.global.v4.f32 [%rd8 +    0], {%fh0,  %fh1,  %fh2,  %fh3};
    st.global.v4.f32 [%rd8 + 2048], {%fh4,  %fh5,  %fh6,  %fh7};
    st.global.v4.f32 [%rd8 + 4096], {%fh8,  %fh9,  %fh10, %fh11};
    st.global.v4.f32 [%rd8 + 6144], {%fh12, %fh13, %fh14, %fh15};
    bra L_H4B_SQ;
L_H4B_ST_BF16:
    cvt.rn.bf16x2.f32 %rw0, %fh1,  %fh0;  cvt.rn.bf16x2.f32 %rw1, %fh3,  %fh2;  st.global.v2.b32 [%rd27 +    0], {%rw0, %rw1};
    cvt.rn.bf16x2.f32 %rw2, %fh5,  %fh4;  cvt.rn.bf16x2.f32 %rw3, %fh7,  %fh6;  st.global.v2.b32 [%rd27 + 1024], {%rw2, %rw3};
    cvt.rn.bf16x2.f32 %rw4, %fh9,  %fh8;  cvt.rn.bf16x2.f32 %rw5, %fh11, %fh10; st.global.v2.b32 [%rd27 + 2048], {%rw4, %rw5};
    cvt.rn.bf16x2.f32 %rw6, %fh13, %fh12; cvt.rn.bf16x2.f32 %rw7, %fh15, %fh14; st.global.v2.b32 [%rd27 + 3072], {%rw6, %rw7};
    // Unpack exact BF16 residual back to F32 so RMSNorm matches BF16 storage
    shl.b32 %r13, %rw0, 16; mov.b32 %fh0,  %r13; and.b32 %r13, %rw0, 0xFFFF0000; mov.b32 %fh1,  %r13;
    shl.b32 %r13, %rw1, 16; mov.b32 %fh2,  %r13; and.b32 %r13, %rw1, 0xFFFF0000; mov.b32 %fh3,  %r13;
    shl.b32 %r13, %rw2, 16; mov.b32 %fh4,  %r13; and.b32 %r13, %rw2, 0xFFFF0000; mov.b32 %fh5,  %r13;
    shl.b32 %r13, %rw3, 16; mov.b32 %fh6,  %r13; and.b32 %r13, %rw3, 0xFFFF0000; mov.b32 %fh7,  %r13;
    shl.b32 %r13, %rw4, 16; mov.b32 %fh8,  %r13; and.b32 %r13, %rw4, 0xFFFF0000; mov.b32 %fh9,  %r13;
    shl.b32 %r13, %rw5, 16; mov.b32 %fh10, %r13; and.b32 %r13, %rw5, 0xFFFF0000; mov.b32 %fh11, %r13;
    shl.b32 %r13, %rw6, 16; mov.b32 %fh12, %r13; and.b32 %r13, %rw6, 0xFFFF0000; mov.b32 %fh13, %r13;
    shl.b32 %r13, %rw7, 16; mov.b32 %fh14, %r13; and.b32 %r13, %rw7, 0xFFFF0000; mov.b32 %fh15, %r13;

L_H4B_SQ:
    setp.eq.u64 %p4, %rd4, 0;
    setp.eq.u64 %p3, %rd15, 0;
    and.pred %p3, %p4, %p3;
    @%p3 bra L_H4B_EXIT;

    mul.rn.f32 %f0, %fh0, %fh0;
    fma.rn.f32 %f0, %fh1,  %fh1,  %f0; fma.rn.f32 %f0, %fh2,  %fh2,  %f0; fma.rn.f32 %f0, %fh3,  %fh3,  %f0;
    fma.rn.f32 %f0, %fh4,  %fh4,  %f0; fma.rn.f32 %f0, %fh5,  %fh5,  %f0; fma.rn.f32 %f0, %fh6,  %fh6,  %f0; fma.rn.f32 %f0, %fh7,  %fh7,  %f0;
    fma.rn.f32 %f0, %fh8,  %fh8,  %f0; fma.rn.f32 %f0, %fh9,  %fh9,  %f0; fma.rn.f32 %f0, %fh10, %fh10, %f0; fma.rn.f32 %f0, %fh11, %fh11, %f0;
    fma.rn.f32 %f0, %fh12, %fh12, %f0; fma.rn.f32 %f0, %fh13, %fh13, %f0; fma.rn.f32 %f0, %fh14, %fh14, %f0; fma.rn.f32 %f0, %fh15, %fh15, %f0;

    shfl.sync.bfly.b32 %f2, %f0, 16, 0x1f, 0xffffffff; add.rn.f32 %f0, %f0, %f2;
    shfl.sync.bfly.b32 %f2, %f0,  8, 0x1f, 0xffffffff; add.rn.f32 %f0, %f0, %f2;
    shfl.sync.bfly.b32 %f2, %f0,  4, 0x1f, 0xffffffff; add.rn.f32 %f0, %f0, %f2;
    shfl.sync.bfly.b32 %f2, %f0,  2, 0x1f, 0xffffffff; add.rn.f32 %f0, %f0, %f2;
    shfl.sync.bfly.b32 %f2, %f0,  1, 0x1f, 0xffffffff; add.rn.f32 %f0, %f0, %f2;
    setp.eq.u32 %p2, %r8, 0;
    mov.u64 %rd13, s_warp; cvt.u64.u32 %rd14, %r7; shl.b64 %rd14, %rd14, 2; add.u64 %rd13, %rd13, %rd14;
    @%p2 st.shared.f32 [%rd13], %f0;
    bar.sync 0;

    ld.shared.f32 %f3, [s_warp +  0]; ld.shared.f32 %f4, [s_warp +  4];
    ld.shared.f32 %f5, [s_warp +  8]; ld.shared.f32 %f6, [s_warp + 12];
    add.rn.f32 %f3, %f3, %f4; add.rn.f32 %f5, %f5, %f6; add.rn.f32 %f3, %f3, %f5;
    mul.rn.f32 %f3, %f3, 0f3A000000;
    add.rn.f32 %f3, %f3, %f9;
    rsqrt.approx.f32 %f7, %f3;

    shl.b32 %r13, %r24, 16; mov.b32 %fb0, %r13; add.rn.f32 %fb0, %fb0, 1.0; mul.rn.f32 %fh0, %fh0, %f7; mul.rn.f32 %fh0, %fh0, %fb0;
    and.b32 %r13, %r24, 0xFFFF0000; mov.b32 %fb1, %r13; add.rn.f32 %fb1, %fb1, 1.0; mul.rn.f32 %fh1, %fh1, %f7; mul.rn.f32 %fh1, %fh1, %fb1;
    shl.b32 %r13, %r25, 16; mov.b32 %fb2, %r13; add.rn.f32 %fb2, %fb2, 1.0; mul.rn.f32 %fh2, %fh2, %f7; mul.rn.f32 %fh2, %fh2, %fb2;
    and.b32 %r13, %r25, 0xFFFF0000; mov.b32 %fb3, %r13; add.rn.f32 %fb3, %fb3, 1.0; mul.rn.f32 %fh3, %fh3, %f7; mul.rn.f32 %fh3, %fh3, %fb3;
    @!%p4 st.global.v4.f32 [%rd9 +    0], {%fh0, %fh1, %fh2, %fh3};

    shl.b32 %r13, %r26, 16; mov.b32 %fb0, %r13; add.rn.f32 %fb0, %fb0, 1.0; mul.rn.f32 %fh4, %fh4, %f7; mul.rn.f32 %fh4, %fh4, %fb0;
    and.b32 %r13, %r26, 0xFFFF0000; mov.b32 %fb1, %r13; add.rn.f32 %fb1, %fb1, 1.0; mul.rn.f32 %fh5, %fh5, %f7; mul.rn.f32 %fh5, %fh5, %fb1;
    shl.b32 %r13, %r27, 16; mov.b32 %fb2, %r13; add.rn.f32 %fb2, %fb2, 1.0; mul.rn.f32 %fh6, %fh6, %f7; mul.rn.f32 %fh6, %fh6, %fb2;
    and.b32 %r13, %r27, 0xFFFF0000; mov.b32 %fb3, %r13; add.rn.f32 %fb3, %fb3, 1.0; mul.rn.f32 %fh7, %fh7, %f7; mul.rn.f32 %fh7, %fh7, %fb3;
    @!%p4 st.global.v4.f32 [%rd9 + 2048], {%fh4, %fh5, %fh6, %fh7};

    shl.b32 %r13, %r28, 16; mov.b32 %fb0, %r13; add.rn.f32 %fb0, %fb0, 1.0; mul.rn.f32 %fh8,  %fh8,  %f7; mul.rn.f32 %fh8,  %fh8,  %fb0;
    and.b32 %r13, %r28, 0xFFFF0000; mov.b32 %fb1, %r13; add.rn.f32 %fb1, %fb1, 1.0; mul.rn.f32 %fh9,  %fh9,  %f7; mul.rn.f32 %fh9,  %fh9,  %fb1;
    shl.b32 %r13, %r29, 16; mov.b32 %fb2, %r13; add.rn.f32 %fb2, %fb2, 1.0; mul.rn.f32 %fh10, %fh10, %f7; mul.rn.f32 %fh10, %fh10, %fb2;
    and.b32 %r13, %r29, 0xFFFF0000; mov.b32 %fb3, %r13; add.rn.f32 %fb3, %fb3, 1.0; mul.rn.f32 %fh11, %fh11, %f7; mul.rn.f32 %fh11, %fh11, %fb3;
    @!%p4 st.global.v4.f32 [%rd9 + 4096], {%fh8, %fh9, %fh10, %fh11};

    shl.b32 %r13, %r30, 16; mov.b32 %fb0, %r13; add.rn.f32 %fb0, %fb0, 1.0; mul.rn.f32 %fh12, %fh12, %f7; mul.rn.f32 %fh12, %fh12, %fb0;
    and.b32 %r13, %r30, 0xFFFF0000; mov.b32 %fb1, %r13; add.rn.f32 %fb1, %fb1, 1.0; mul.rn.f32 %fh13, %fh13, %f7; mul.rn.f32 %fh13, %fh13, %fb1;
    shl.b32 %r13, %r31, 16; mov.b32 %fb2, %r13; add.rn.f32 %fb2, %fb2, 1.0; mul.rn.f32 %fh14, %fh14, %f7; mul.rn.f32 %fh14, %fh14, %fb2;
    and.b32 %r13, %r31, 0xFFFF0000; mov.b32 %fb3, %r13; add.rn.f32 %fb3, %fb3, 1.0; mul.rn.f32 %fh15, %fh15, %f7; mul.rn.f32 %fh15, %fh15, %fb3;
    @!%p4 st.global.v4.f32 [%rd9 + 6144], {%fh12, %fh13, %fh14, %fh15};

    setp.ne.u64 %p3, %rd15, 0;
    @!%p3 bra L_H4B_INJ_CHK;
    add.u64 %rd18, %rd15, %rd26;
    cvt.rn.bf16x2.f32 %pk0, %fh1,  %fh0;  cvt.rn.bf16x2.f32 %pk1, %fh3,  %fh2;  st.global.v2.b32 [%rd18 +    0], {%pk0, %pk1};
    cvt.rn.bf16x2.f32 %pk0, %fh5,  %fh4;  cvt.rn.bf16x2.f32 %pk1, %fh7,  %fh6;  st.global.v2.b32 [%rd18 + 1024], {%pk0, %pk1};
    cvt.rn.bf16x2.f32 %pk0, %fh9,  %fh8;  cvt.rn.bf16x2.f32 %pk1, %fh11, %fh10; st.global.v2.b32 [%rd18 + 2048], {%pk0, %pk1};
    cvt.rn.bf16x2.f32 %pk0, %fh13, %fh12; cvt.rn.bf16x2.f32 %pk1, %fh15, %fh14; st.global.v2.b32 [%rd18 + 3072], {%pk0, %pk1};
    // @PDL_LAUNCH

L_H4B_INJ_CHK:
    setp.eq.u64 %p5, %rd20, 0;
    @%p5 bra L_H4B_EXIT;
    cvt.u64.u32 %rd22, %r4; shl.b64 %rd22, %rd22, 11; add.u64 %rd22, %rd22, %rd6; shl.b64 %rd22, %rd22, 1;
    add.u64 %rd_wi0, %rd20, %rd22;
    add.u64 %rd_wi1, %rd_wi0, 16384;
    add.u64 %rd_wi2, %rd_wi1, 16384;
    add.u64 %rd_wi3, %rd_wi2, 16384;
    mov.f32 %fi0, 0.0; mov.f32 %fi1, 0.0; mov.f32 %fi2, 0.0; mov.f32 %fi3, 0.0;

    ld.global.v2.b32 {%rw0, %rw1}, [%rd_wi0 +    0];
    ld.global.v2.b32 {%rw2, %rw3}, [%rd_wi1 +    0];
    ld.global.v2.b32 {%rw4, %rw5}, [%rd_wi2 +    0];
    ld.global.v2.b32 {%rw6, %rw7}, [%rd_wi3 +    0];
    shl.b32 %r20, %rw0, 16; mov.b32 %fb0, %r20; fma.rn.f32 %fi0, %fb0, %fh0, %fi0;
    and.b32 %r20, %rw0, 0xFFFF0000; mov.b32 %fb1, %r20; fma.rn.f32 %fi0, %fb1, %fh1, %fi0;
    shl.b32 %r20, %rw1, 16; mov.b32 %fb2, %r20; fma.rn.f32 %fi0, %fb2, %fh2, %fi0;
    and.b32 %r20, %rw1, 0xFFFF0000; mov.b32 %fb3, %r20; fma.rn.f32 %fi0, %fb3, %fh3, %fi0;
    shl.b32 %r20, %rw2, 16; mov.b32 %fb0, %r20; fma.rn.f32 %fi1, %fb0, %fh0, %fi1;
    and.b32 %r20, %rw2, 0xFFFF0000; mov.b32 %fb1, %r20; fma.rn.f32 %fi1, %fb1, %fh1, %fi1;
    shl.b32 %r20, %rw3, 16; mov.b32 %fb2, %r20; fma.rn.f32 %fi1, %fb2, %fh2, %fi1;
    and.b32 %r20, %rw3, 0xFFFF0000; mov.b32 %fb3, %r20; fma.rn.f32 %fi1, %fb3, %fh3, %fi1;
    shl.b32 %r20, %rw4, 16; mov.b32 %fb0, %r20; fma.rn.f32 %fi2, %fb0, %fh0, %fi2;
    and.b32 %r20, %rw4, 0xFFFF0000; mov.b32 %fb1, %r20; fma.rn.f32 %fi2, %fb1, %fh1, %fi2;
    shl.b32 %r20, %rw5, 16; mov.b32 %fb2, %r20; fma.rn.f32 %fi2, %fb2, %fh2, %fi2;
    and.b32 %r20, %rw5, 0xFFFF0000; mov.b32 %fb3, %r20; fma.rn.f32 %fi2, %fb3, %fh3, %fi2;
    shl.b32 %r20, %rw6, 16; mov.b32 %fb0, %r20; fma.rn.f32 %fi3, %fb0, %fh0, %fi3;
    and.b32 %r20, %rw6, 0xFFFF0000; mov.b32 %fb1, %r20; fma.rn.f32 %fi3, %fb1, %fh1, %fi3;
    shl.b32 %r20, %rw7, 16; mov.b32 %fb2, %r20; fma.rn.f32 %fi3, %fb2, %fh2, %fi3;
    and.b32 %r20, %rw7, 0xFFFF0000; mov.b32 %fb3, %r20; fma.rn.f32 %fi3, %fb3, %fh3, %fi3;
    ld.global.v2.b32 {%rw0, %rw1}, [%rd_wi0 + 1024];
    ld.global.v2.b32 {%rw2, %rw3}, [%rd_wi1 + 1024];
    ld.global.v2.b32 {%rw4, %rw5}, [%rd_wi2 + 1024];
    ld.global.v2.b32 {%rw6, %rw7}, [%rd_wi3 + 1024];
    shl.b32 %r20, %rw0, 16; mov.b32 %fb0, %r20; fma.rn.f32 %fi0, %fb0, %fh4, %fi0;
    and.b32 %r20, %rw0, 0xFFFF0000; mov.b32 %fb1, %r20; fma.rn.f32 %fi0, %fb1, %fh5, %fi0;
    shl.b32 %r20, %rw1, 16; mov.b32 %fb2, %r20; fma.rn.f32 %fi0, %fb2, %fh6, %fi0;
    and.b32 %r20, %rw1, 0xFFFF0000; mov.b32 %fb3, %r20; fma.rn.f32 %fi0, %fb3, %fh7, %fi0;
    shl.b32 %r20, %rw2, 16; mov.b32 %fb0, %r20; fma.rn.f32 %fi1, %fb0, %fh4, %fi1;
    and.b32 %r20, %rw2, 0xFFFF0000; mov.b32 %fb1, %r20; fma.rn.f32 %fi1, %fb1, %fh5, %fi1;
    shl.b32 %r20, %rw3, 16; mov.b32 %fb2, %r20; fma.rn.f32 %fi1, %fb2, %fh6, %fi1;
    and.b32 %r20, %rw3, 0xFFFF0000; mov.b32 %fb3, %r20; fma.rn.f32 %fi1, %fb3, %fh7, %fi1;
    shl.b32 %r20, %rw4, 16; mov.b32 %fb0, %r20; fma.rn.f32 %fi2, %fb0, %fh4, %fi2;
    and.b32 %r20, %rw4, 0xFFFF0000; mov.b32 %fb1, %r20; fma.rn.f32 %fi2, %fb1, %fh5, %fi2;
    shl.b32 %r20, %rw5, 16; mov.b32 %fb2, %r20; fma.rn.f32 %fi2, %fb2, %fh6, %fi2;
    and.b32 %r20, %rw5, 0xFFFF0000; mov.b32 %fb3, %r20; fma.rn.f32 %fi2, %fb3, %fh7, %fi2;
    shl.b32 %r20, %rw6, 16; mov.b32 %fb0, %r20; fma.rn.f32 %fi3, %fb0, %fh4, %fi3;
    and.b32 %r20, %rw6, 0xFFFF0000; mov.b32 %fb1, %r20; fma.rn.f32 %fi3, %fb1, %fh5, %fi3;
    shl.b32 %r20, %rw7, 16; mov.b32 %fb2, %r20; fma.rn.f32 %fi3, %fb2, %fh6, %fi3;
    and.b32 %r20, %rw7, 0xFFFF0000; mov.b32 %fb3, %r20; fma.rn.f32 %fi3, %fb3, %fh7, %fi3;
    ld.global.v2.b32 {%rw0, %rw1}, [%rd_wi0 + 2048];
    ld.global.v2.b32 {%rw2, %rw3}, [%rd_wi1 + 2048];
    ld.global.v2.b32 {%rw4, %rw5}, [%rd_wi2 + 2048];
    ld.global.v2.b32 {%rw6, %rw7}, [%rd_wi3 + 2048];
    shl.b32 %r20, %rw0, 16; mov.b32 %fb0, %r20; fma.rn.f32 %fi0, %fb0, %fh8, %fi0;
    and.b32 %r20, %rw0, 0xFFFF0000; mov.b32 %fb1, %r20; fma.rn.f32 %fi0, %fb1, %fh9, %fi0;
    shl.b32 %r20, %rw1, 16; mov.b32 %fb2, %r20; fma.rn.f32 %fi0, %fb2, %fh10, %fi0;
    and.b32 %r20, %rw1, 0xFFFF0000; mov.b32 %fb3, %r20; fma.rn.f32 %fi0, %fb3, %fh11, %fi0;
    shl.b32 %r20, %rw2, 16; mov.b32 %fb0, %r20; fma.rn.f32 %fi1, %fb0, %fh8, %fi1;
    and.b32 %r20, %rw2, 0xFFFF0000; mov.b32 %fb1, %r20; fma.rn.f32 %fi1, %fb1, %fh9, %fi1;
    shl.b32 %r20, %rw3, 16; mov.b32 %fb2, %r20; fma.rn.f32 %fi1, %fb2, %fh10, %fi1;
    and.b32 %r20, %rw3, 0xFFFF0000; mov.b32 %fb3, %r20; fma.rn.f32 %fi1, %fb3, %fh11, %fi1;
    shl.b32 %r20, %rw4, 16; mov.b32 %fb0, %r20; fma.rn.f32 %fi2, %fb0, %fh8, %fi2;
    and.b32 %r20, %rw4, 0xFFFF0000; mov.b32 %fb1, %r20; fma.rn.f32 %fi2, %fb1, %fh9, %fi2;
    shl.b32 %r20, %rw5, 16; mov.b32 %fb2, %r20; fma.rn.f32 %fi2, %fb2, %fh10, %fi2;
    and.b32 %r20, %rw5, 0xFFFF0000; mov.b32 %fb3, %r20; fma.rn.f32 %fi2, %fb3, %fh11, %fi2;
    shl.b32 %r20, %rw6, 16; mov.b32 %fb0, %r20; fma.rn.f32 %fi3, %fb0, %fh8, %fi3;
    and.b32 %r20, %rw6, 0xFFFF0000; mov.b32 %fb1, %r20; fma.rn.f32 %fi3, %fb1, %fh9, %fi3;
    shl.b32 %r20, %rw7, 16; mov.b32 %fb2, %r20; fma.rn.f32 %fi3, %fb2, %fh10, %fi3;
    and.b32 %r20, %rw7, 0xFFFF0000; mov.b32 %fb3, %r20; fma.rn.f32 %fi3, %fb3, %fh11, %fi3;
    ld.global.v2.b32 {%rw0, %rw1}, [%rd_wi0 + 3072];
    ld.global.v2.b32 {%rw2, %rw3}, [%rd_wi1 + 3072];
    ld.global.v2.b32 {%rw4, %rw5}, [%rd_wi2 + 3072];
    ld.global.v2.b32 {%rw6, %rw7}, [%rd_wi3 + 3072];
    shl.b32 %r20, %rw0, 16; mov.b32 %fb0, %r20; fma.rn.f32 %fi0, %fb0, %fh12, %fi0;
    and.b32 %r20, %rw0, 0xFFFF0000; mov.b32 %fb1, %r20; fma.rn.f32 %fi0, %fb1, %fh13, %fi0;
    shl.b32 %r20, %rw1, 16; mov.b32 %fb2, %r20; fma.rn.f32 %fi0, %fb2, %fh14, %fi0;
    and.b32 %r20, %rw1, 0xFFFF0000; mov.b32 %fb3, %r20; fma.rn.f32 %fi0, %fb3, %fh15, %fi0;
    shl.b32 %r20, %rw2, 16; mov.b32 %fb0, %r20; fma.rn.f32 %fi1, %fb0, %fh12, %fi1;
    and.b32 %r20, %rw2, 0xFFFF0000; mov.b32 %fb1, %r20; fma.rn.f32 %fi1, %fb1, %fh13, %fi1;
    shl.b32 %r20, %rw3, 16; mov.b32 %fb2, %r20; fma.rn.f32 %fi1, %fb2, %fh14, %fi1;
    and.b32 %r20, %rw3, 0xFFFF0000; mov.b32 %fb3, %r20; fma.rn.f32 %fi1, %fb3, %fh15, %fi1;
    shl.b32 %r20, %rw4, 16; mov.b32 %fb0, %r20; fma.rn.f32 %fi2, %fb0, %fh12, %fi2;
    and.b32 %r20, %rw4, 0xFFFF0000; mov.b32 %fb1, %r20; fma.rn.f32 %fi2, %fb1, %fh13, %fi2;
    shl.b32 %r20, %rw5, 16; mov.b32 %fb2, %r20; fma.rn.f32 %fi2, %fb2, %fh14, %fi2;
    and.b32 %r20, %rw5, 0xFFFF0000; mov.b32 %fb3, %r20; fma.rn.f32 %fi2, %fb3, %fh15, %fi2;
    shl.b32 %r20, %rw6, 16; mov.b32 %fb0, %r20; fma.rn.f32 %fi3, %fb0, %fh12, %fi3;
    and.b32 %r20, %rw6, 0xFFFF0000; mov.b32 %fb1, %r20; fma.rn.f32 %fi3, %fb1, %fh13, %fi3;
    shl.b32 %r20, %rw7, 16; mov.b32 %fb2, %r20; fma.rn.f32 %fi3, %fb2, %fh14, %fi3;
    and.b32 %r20, %rw7, 0xFFFF0000; mov.b32 %fb3, %r20; fma.rn.f32 %fi3, %fb3, %fh15, %fi3;
    shfl.sync.bfly.b32 %f0, %fi0, 16, 0x1f, 0xffffffff; add.rn.f32 %fi0, %fi0, %f0;
    shfl.sync.bfly.b32 %f0, %fi0,  8, 0x1f, 0xffffffff; add.rn.f32 %fi0, %fi0, %f0;
    shfl.sync.bfly.b32 %f0, %fi0,  4, 0x1f, 0xffffffff; add.rn.f32 %fi0, %fi0, %f0;
    shfl.sync.bfly.b32 %f0, %fi0,  2, 0x1f, 0xffffffff; add.rn.f32 %fi0, %fi0, %f0;
    shfl.sync.bfly.b32 %f0, %fi0,  1, 0x1f, 0xffffffff; add.rn.f32 %fi0, %fi0, %f0;
    shfl.sync.bfly.b32 %f0, %fi1, 16, 0x1f, 0xffffffff; add.rn.f32 %fi1, %fi1, %f0;
    shfl.sync.bfly.b32 %f0, %fi1,  8, 0x1f, 0xffffffff; add.rn.f32 %fi1, %fi1, %f0;
    shfl.sync.bfly.b32 %f0, %fi1,  4, 0x1f, 0xffffffff; add.rn.f32 %fi1, %fi1, %f0;
    shfl.sync.bfly.b32 %f0, %fi1,  2, 0x1f, 0xffffffff; add.rn.f32 %fi1, %fi1, %f0;
    shfl.sync.bfly.b32 %f0, %fi1,  1, 0x1f, 0xffffffff; add.rn.f32 %fi1, %fi1, %f0;
    shfl.sync.bfly.b32 %f0, %fi2, 16, 0x1f, 0xffffffff; add.rn.f32 %fi2, %fi2, %f0;
    shfl.sync.bfly.b32 %f0, %fi2,  8, 0x1f, 0xffffffff; add.rn.f32 %fi2, %fi2, %f0;
    shfl.sync.bfly.b32 %f0, %fi2,  4, 0x1f, 0xffffffff; add.rn.f32 %fi2, %fi2, %f0;
    shfl.sync.bfly.b32 %f0, %fi2,  2, 0x1f, 0xffffffff; add.rn.f32 %fi2, %fi2, %f0;
    shfl.sync.bfly.b32 %f0, %fi2,  1, 0x1f, 0xffffffff; add.rn.f32 %fi2, %fi2, %f0;
    shfl.sync.bfly.b32 %f0, %fi3, 16, 0x1f, 0xffffffff; add.rn.f32 %fi3, %fi3, %f0;
    shfl.sync.bfly.b32 %f0, %fi3,  8, 0x1f, 0xffffffff; add.rn.f32 %fi3, %fi3, %f0;
    shfl.sync.bfly.b32 %f0, %fi3,  4, 0x1f, 0xffffffff; add.rn.f32 %fi3, %fi3, %f0;
    shfl.sync.bfly.b32 %f0, %fi3,  2, 0x1f, 0xffffffff; add.rn.f32 %fi3, %fi3, %f0;
    shfl.sync.bfly.b32 %f0, %fi3,  1, 0x1f, 0xffffffff; add.rn.f32 %fi3, %fi3, %f0;
    mov.u64 %rd22, s_inj; cvt.u64.u32 %rd23, %r7; shl.b64 %rd23, %rd23, 4; add.u64 %rd22, %rd22, %rd23;
    @%p2 st.shared.v4.f32 [%rd22], {%fi0, %fi1, %fi2, %fi3};
    bar.sync 0;

    setp.lt.u32 %p6, %r6, 4;
    @!%p6 bra L_H4B_EXIT;
    mov.u64 %rd22, s_inj; cvt.u64.u32 %rd23, %r6; shl.b64 %rd23, %rd23, 2; add.u64 %rd22, %rd22, %rd23;
    ld.shared.f32 %f0, [%rd22 +  0]; ld.shared.f32 %f1, [%rd22 + 16]; add.rn.f32 %f0, %f0, %f1;
    ld.shared.f32 %f1, [%rd22 + 32]; ld.shared.f32 %f2, [%rd22 + 48]; add.rn.f32 %f1, %f1, %f2;
    add.rn.f32 %f0, %f0, %f1;
    shl.b32 %r21, %r5, 4; shl.b32 %r23, %r6, 2; add.u32 %r21, %r21, %r23; add.u32 %r21, %r21, %r4;
    cvt.u64.u32 %rd22, %r21; shl.b64 %rd22, %rd22, 2; add.u64 %rd22, %rd21, %rd22;
    st.global.f32 [%rd22], %f0;

L_H4B_EXIT:
    ret;
}


// ============================================================================
// q4_quant_bf16_to_fp8_b128_scalar_f32
//   Wave S4-3 BF16-input FP8-b128 quant + shared_expert_gate scalar dot product.
//   Reads BF16 d_bf16_blk [M, 2048] instead of F32 d_block_in (halves read traffic
//   and lets hc_up skip F32 d_out writes on all 40 MLP blocks).
//   Grid: (M, 1, 1), Block: (512, 1, 1).
// ============================================================================
.visible .entry q4_quant_bf16_to_fp8_b128_scalar_f32(
    .param .u64 p_x_bf16,
    .param .u64 p_xq,
    .param .u64 p_xs,
    .param .u64 p_w_bf16,
    .param .u64 p_out_scalar,
    .param .u32 p_M,
    .param .u32 p_apply_sigmoid
)
{
    .shared .align 16 .f32 s_warp[16];
    .reg .pred %p<4>;
    .reg .b16  %he<2>;
    .reg .b32  %pk<2>;
    .reg .u32  %r<16>;
    .reg .u64  %rd<10>;
    .reg .f32  %f<14>;

    ld.param.u64 %rd0, [p_x_bf16];
    ld.param.u64 %rd1, [p_xq];
    ld.param.u64 %rd2, [p_xs];
    ld.param.u64 %rd3, [p_w_bf16];
    ld.param.u64 %rd4, [p_out_scalar];
    ld.param.u32 %r0,  [p_M];
    ld.param.u32 %r1,  [p_apply_sigmoid];

    mov.u32 %r2, %ctaid.x;
    setp.ge.u32 %p0, %r2, %r0;
    @%p0 bra L_QBS_EXIT;

    mov.u32 %r3, %tid.x;
    shr.u32 %r4, %r3, 5;
    and.b32 %r5, %r3, 31;
    shl.b32 %r6, %r3, 2;

    // Preload immutable w_scalar[col..col+3] BEFORE PDL wait
    cvt.u64.u32 %rd7, %r6; shl.b64 %rd7, %rd7, 1; add.u64 %rd7, %rd3, %rd7;
    ld.global.nc.v2.u32 {%r8, %r9}, [%rd7];

    shl.b32 %r7, %r2, 11; add.u32 %r7, %r7, %r6;
    cvt.u64.u32 %rd5, %r7;
    shl.b64 %rd6, %rd5, 1; add.u64 %rd6, %rd0, %rd6;
    // @PDL_WAIT
    ld.global.v2.u32 {%r12, %r13}, [%rd6];
    shl.b32 %r10, %r12, 16; mov.b32 %f0, %r10;
    and.b32 %r10, %r12, 0xFFFF0000; mov.b32 %f1, %r10;
    shl.b32 %r10, %r13, 16; mov.b32 %f2, %r10;
    and.b32 %r10, %r13, 0xFFFF0000; mov.b32 %f3, %r10;

    shl.b32 %r10, %r8, 16; mov.b32 %f8, %r10; mul.rn.f32 %f12, %f0, %f8;
    and.b32 %r10, %r8, 0xFFFF0000; mov.b32 %f8, %r10; fma.rn.f32 %f12, %f1, %f8, %f12;
    shl.b32 %r10, %r9, 16; mov.b32 %f8, %r10; fma.rn.f32 %f12, %f2, %f8, %f12;
    and.b32 %r10, %r9, 0xFFFF0000; mov.b32 %f8, %r10; fma.rn.f32 %f12, %f3, %f8, %f12;

    abs.f32 %f4, %f0; abs.f32 %f5, %f1; max.f32 %f4, %f4, %f5;
    abs.f32 %f5, %f2; abs.f32 %f6, %f3; max.f32 %f5, %f5, %f6;
    max.f32 %f4, %f4, %f5;
    shfl.sync.bfly.b32 %f5, %f4, 16, 0x1f, 0xffffffff; max.f32 %f4, %f4, %f5;
    shfl.sync.bfly.b32 %f5, %f4,  8, 0x1f, 0xffffffff; max.f32 %f4, %f4, %f5;
    shfl.sync.bfly.b32 %f5, %f4,  4, 0x1f, 0xffffffff; max.f32 %f4, %f4, %f5;
    shfl.sync.bfly.b32 %f5, %f4,  2, 0x1f, 0xffffffff; max.f32 %f4, %f4, %f5;
    shfl.sync.bfly.b32 %f5, %f4,  1, 0x1f, 0xffffffff; max.f32 %f4, %f4, %f5;

    mul.rn.f32 %f5, %f4, 0f3B124925;
    setp.gt.f32 %p1, %f4, 0f00000000;
    div.rn.f32 %f6, 0f43E00000, %f4;
    selp.f32 %f6, %f6, 0.0, %p1;

    mul.rn.f32 %f0, %f0, %f6; mul.rn.f32 %f1, %f1, %f6;
    mul.rn.f32 %f2, %f2, %f6; mul.rn.f32 %f3, %f3, %f6;
    cvt.rn.satfinite.e4m3x2.f32 %he0, %f1, %f0;
    cvt.rn.satfinite.e4m3x2.f32 %he1, %f3, %f2;
    mov.b32 %pk0, {%he0, %he1};
    add.u64 %rd8, %rd1, %rd5;
    st.global.b32 [%rd8], %pk0;

    setp.eq.u32 %p2, %r5, 0;
    @%p2 shl.b32 %r11, %r2, 4;
    @%p2 add.u32 %r11, %r11, %r4;
    @%p2 cvt.u64.u32 %rd8, %r11;
    @%p2 shl.b64 %rd8, %rd8, 2;
    @%p2 add.u64 %rd8, %rd2, %rd8;
    @%p2 st.global.f32 [%rd8], %f5;

    shfl.sync.bfly.b32 %f9, %f12, 16, 0x1f, 0xffffffff; add.rn.f32 %f12, %f12, %f9;
    shfl.sync.bfly.b32 %f9, %f12,  8, 0x1f, 0xffffffff; add.rn.f32 %f12, %f12, %f9;
    shfl.sync.bfly.b32 %f9, %f12,  4, 0x1f, 0xffffffff; add.rn.f32 %f12, %f12, %f9;
    shfl.sync.bfly.b32 %f9, %f12,  2, 0x1f, 0xffffffff; add.rn.f32 %f12, %f12, %f9;
    shfl.sync.bfly.b32 %f9, %f12,  1, 0x1f, 0xffffffff; add.rn.f32 %f12, %f12, %f9;
    mov.u64 %rd9, s_warp; cvt.u64.u32 %rd8, %r4; shl.b64 %rd8, %rd8, 2; add.u64 %rd9, %rd9, %rd8;
    @%p2 st.shared.f32 [%rd9], %f12;
    bar.sync 0;
    // @PDL_LAUNCH

    setp.ne.u32 %p3, %r3, 0;
    @%p3 bra L_QBS_EXIT;
    ld.shared.f32 %f0, [s_warp +  0]; ld.shared.f32 %f1, [s_warp +  4]; add.rn.f32 %f0, %f0, %f1;
    ld.shared.f32 %f2, [s_warp +  8]; ld.shared.f32 %f3, [s_warp + 12]; add.rn.f32 %f2, %f2, %f3; add.rn.f32 %f0, %f0, %f2;
    ld.shared.f32 %f4, [s_warp + 16]; ld.shared.f32 %f5, [s_warp + 20]; add.rn.f32 %f4, %f4, %f5;
    ld.shared.f32 %f6, [s_warp + 24]; ld.shared.f32 %f7, [s_warp + 28]; add.rn.f32 %f6, %f6, %f7; add.rn.f32 %f4, %f4, %f6;
    add.rn.f32 %f0, %f0, %f4;
    ld.shared.f32 %f8,  [s_warp + 32]; ld.shared.f32 %f9,  [s_warp + 36]; add.rn.f32 %f8,  %f8,  %f9;
    ld.shared.f32 %f10, [s_warp + 40]; ld.shared.f32 %f11, [s_warp + 44]; add.rn.f32 %f10, %f10, %f11; add.rn.f32 %f8, %f8, %f10;
    ld.shared.f32 %f12, [s_warp + 48]; ld.shared.f32 %f13, [s_warp + 52]; add.rn.f32 %f12, %f12, %f13;
    ld.shared.f32 %f1,  [s_warp + 56]; ld.shared.f32 %f2,  [s_warp + 60]; add.rn.f32 %f1,  %f1,  %f2; add.rn.f32 %f12, %f12, %f1;
    add.rn.f32 %f8, %f8, %f12;
    add.rn.f32 %f0, %f0, %f8;

    setp.ne.u32 %p1, %r1, 0;
    @!%p1 bra L_QBS_ST;
    mul.rn.f32 %f1, %f0, 0fBFB8AA3B; ex2.approx.f32 %f1, %f1; add.rn.f32 %f1, %f1, 1.0; rcp.approx.f32 %f0, %f1;
L_QBS_ST:
    cvt.u64.u32 %rd8, %r2; shl.b64 %rd8, %rd8, 2; add.u64 %rd8, %rd4, %rd8;
    st.global.f32 [%rd8], %f0;
L_QBS_EXIT:
    ret;
}

// ============================================================================
// Wave S6-D1: q4_router_topk_w1_f32
//   1-warp-per-token (4 tokens/CTA) zero-SMEM zero-barrier router softmax + top-8.
//   Preserves the exact 32-lane warp butterfly sum order and ascending w=0..7 sum
//   order of q4_router_topk_f32 (0-ULP bit-identical).
//   Grid: (ceil(M/4), 1, 1), Block: (128, 1, 1).
// ============================================================================
.visible .entry q4_router_topk_w1_f32(
    .param .u64 p_logits,
    .param .u64 p_eids,
    .param .u64 p_weights,
    .param .u32 p_M,
    .param .u32 p_norm_topk
)
{
    .reg .pred %p<8>;
    .reg .u32  %r<16>;
    .reg .u64  %rd<8>;
    .reg .f32  %fv<8>, %f<10>;

    ld.param.u64 %rd0, [p_logits];
    ld.param.u64 %rd1, [p_eids];
    ld.param.u64 %rd2, [p_weights];
    ld.param.u32 %r0,  [p_M];
    ld.param.u32 %r1,  [p_norm_topk];

    mov.u32 %r2, %tid.x;
    shr.u32 %r3, %r2, 5;                               // warp 0..3
    and.b32 %r4, %r2, 31;                              // lane 0..31
    mov.u32 %r5, %ctaid.x; shl.b32 %r5, %r5, 2; add.u32 %r5, %r5, %r3; // tok = cta*4 + warp
    // @PDL_WAIT
    setp.ge.u32 %p0, %r5, %r0;
    @%p0 bra L_RTKW1_EXIT;

    shl.b32 %r6, %r5, 8; add.u32 %r6, %r6, %r4;        // tok * 256 + lane
    cvt.u64.u32 %rd3, %r6; shl.b64 %rd3, %rd3, 2; add.u64 %rd3, %rd0, %rd3;
    ld.global.f32 %fv0, [%rd3 +   0];
    ld.global.f32 %fv1, [%rd3 + 128];
    ld.global.f32 %fv2, [%rd3 + 256];
    ld.global.f32 %fv3, [%rd3 + 384];
    ld.global.f32 %fv4, [%rd3 + 512];
    ld.global.f32 %fv5, [%rd3 + 640];
    ld.global.f32 %fv6, [%rd3 + 768];
    ld.global.f32 %fv7, [%rd3 + 896];

    // 1. Max across all 256 logits
    max.f32 %f0, %fv0, %fv1; max.f32 %f1, %fv2, %fv3; max.f32 %f0, %f0, %f1;
    max.f32 %f2, %fv4, %fv5; max.f32 %f3, %fv6, %fv7; max.f32 %f2, %f2, %f3;
    max.f32 %f0, %f0, %f2;
    shfl.sync.bfly.b32 %f1, %f0, 16, 0x1f, 0xffffffff; max.f32 %f0, %f0, %f1;
    shfl.sync.bfly.b32 %f1, %f0,  8, 0x1f, 0xffffffff; max.f32 %f0, %f0, %f1;
    shfl.sync.bfly.b32 %f1, %f0,  4, 0x1f, 0xffffffff; max.f32 %f0, %f0, %f1;
    shfl.sync.bfly.b32 %f1, %f0,  2, 0x1f, 0xffffffff; max.f32 %f0, %f0, %f1;
    shfl.sync.bfly.b32 %f1, %f0,  1, 0x1f, 0xffffffff; max.f32 %f0, %f0, %f1;

    sub.rn.f32 %fv0, %fv0, %f0; mul.rn.f32 %fv0, %fv0, 0f3FB8AA3B; ex2.approx.f32 %fv0, %fv0;
    mov.f32 %f2, %fv0;
    shfl.sync.bfly.b32 %f3, %f2, 16, 0x1f, 0xffffffff; add.rn.f32 %f2, %f2, %f3;
    shfl.sync.bfly.b32 %f3, %f2,  8, 0x1f, 0xffffffff; add.rn.f32 %f2, %f2, %f3;
    shfl.sync.bfly.b32 %f3, %f2,  4, 0x1f, 0xffffffff; add.rn.f32 %f2, %f2, %f3;
    shfl.sync.bfly.b32 %f3, %f2,  2, 0x1f, 0xffffffff; add.rn.f32 %f2, %f2, %f3;
    shfl.sync.bfly.b32 %f3, %f2,  1, 0x1f, 0xffffffff; add.rn.f32 %f2, %f2, %f3;
    mov.f32 %f1, %f2;
    sub.rn.f32 %fv1, %fv1, %f0; mul.rn.f32 %fv1, %fv1, 0f3FB8AA3B; ex2.approx.f32 %fv1, %fv1;
    mov.f32 %f2, %fv1;
    shfl.sync.bfly.b32 %f3, %f2, 16, 0x1f, 0xffffffff; add.rn.f32 %f2, %f2, %f3;
    shfl.sync.bfly.b32 %f3, %f2,  8, 0x1f, 0xffffffff; add.rn.f32 %f2, %f2, %f3;
    shfl.sync.bfly.b32 %f3, %f2,  4, 0x1f, 0xffffffff; add.rn.f32 %f2, %f2, %f3;
    shfl.sync.bfly.b32 %f3, %f2,  2, 0x1f, 0xffffffff; add.rn.f32 %f2, %f2, %f3;
    shfl.sync.bfly.b32 %f3, %f2,  1, 0x1f, 0xffffffff; add.rn.f32 %f2, %f2, %f3;
    add.rn.f32 %f1, %f1, %f2;
    sub.rn.f32 %fv2, %fv2, %f0; mul.rn.f32 %fv2, %fv2, 0f3FB8AA3B; ex2.approx.f32 %fv2, %fv2;
    mov.f32 %f2, %fv2;
    shfl.sync.bfly.b32 %f3, %f2, 16, 0x1f, 0xffffffff; add.rn.f32 %f2, %f2, %f3;
    shfl.sync.bfly.b32 %f3, %f2,  8, 0x1f, 0xffffffff; add.rn.f32 %f2, %f2, %f3;
    shfl.sync.bfly.b32 %f3, %f2,  4, 0x1f, 0xffffffff; add.rn.f32 %f2, %f2, %f3;
    shfl.sync.bfly.b32 %f3, %f2,  2, 0x1f, 0xffffffff; add.rn.f32 %f2, %f2, %f3;
    shfl.sync.bfly.b32 %f3, %f2,  1, 0x1f, 0xffffffff; add.rn.f32 %f2, %f2, %f3;
    add.rn.f32 %f1, %f1, %f2;
    sub.rn.f32 %fv3, %fv3, %f0; mul.rn.f32 %fv3, %fv3, 0f3FB8AA3B; ex2.approx.f32 %fv3, %fv3;
    mov.f32 %f2, %fv3;
    shfl.sync.bfly.b32 %f3, %f2, 16, 0x1f, 0xffffffff; add.rn.f32 %f2, %f2, %f3;
    shfl.sync.bfly.b32 %f3, %f2,  8, 0x1f, 0xffffffff; add.rn.f32 %f2, %f2, %f3;
    shfl.sync.bfly.b32 %f3, %f2,  4, 0x1f, 0xffffffff; add.rn.f32 %f2, %f2, %f3;
    shfl.sync.bfly.b32 %f3, %f2,  2, 0x1f, 0xffffffff; add.rn.f32 %f2, %f2, %f3;
    shfl.sync.bfly.b32 %f3, %f2,  1, 0x1f, 0xffffffff; add.rn.f32 %f2, %f2, %f3;
    add.rn.f32 %f1, %f1, %f2;
    sub.rn.f32 %fv4, %fv4, %f0; mul.rn.f32 %fv4, %fv4, 0f3FB8AA3B; ex2.approx.f32 %fv4, %fv4;
    mov.f32 %f2, %fv4;
    shfl.sync.bfly.b32 %f3, %f2, 16, 0x1f, 0xffffffff; add.rn.f32 %f2, %f2, %f3;
    shfl.sync.bfly.b32 %f3, %f2,  8, 0x1f, 0xffffffff; add.rn.f32 %f2, %f2, %f3;
    shfl.sync.bfly.b32 %f3, %f2,  4, 0x1f, 0xffffffff; add.rn.f32 %f2, %f2, %f3;
    shfl.sync.bfly.b32 %f3, %f2,  2, 0x1f, 0xffffffff; add.rn.f32 %f2, %f2, %f3;
    shfl.sync.bfly.b32 %f3, %f2,  1, 0x1f, 0xffffffff; add.rn.f32 %f2, %f2, %f3;
    add.rn.f32 %f1, %f1, %f2;
    sub.rn.f32 %fv5, %fv5, %f0; mul.rn.f32 %fv5, %fv5, 0f3FB8AA3B; ex2.approx.f32 %fv5, %fv5;
    mov.f32 %f2, %fv5;
    shfl.sync.bfly.b32 %f3, %f2, 16, 0x1f, 0xffffffff; add.rn.f32 %f2, %f2, %f3;
    shfl.sync.bfly.b32 %f3, %f2,  8, 0x1f, 0xffffffff; add.rn.f32 %f2, %f2, %f3;
    shfl.sync.bfly.b32 %f3, %f2,  4, 0x1f, 0xffffffff; add.rn.f32 %f2, %f2, %f3;
    shfl.sync.bfly.b32 %f3, %f2,  2, 0x1f, 0xffffffff; add.rn.f32 %f2, %f2, %f3;
    shfl.sync.bfly.b32 %f3, %f2,  1, 0x1f, 0xffffffff; add.rn.f32 %f2, %f2, %f3;
    add.rn.f32 %f1, %f1, %f2;
    sub.rn.f32 %fv6, %fv6, %f0; mul.rn.f32 %fv6, %fv6, 0f3FB8AA3B; ex2.approx.f32 %fv6, %fv6;
    mov.f32 %f2, %fv6;
    shfl.sync.bfly.b32 %f3, %f2, 16, 0x1f, 0xffffffff; add.rn.f32 %f2, %f2, %f3;
    shfl.sync.bfly.b32 %f3, %f2,  8, 0x1f, 0xffffffff; add.rn.f32 %f2, %f2, %f3;
    shfl.sync.bfly.b32 %f3, %f2,  4, 0x1f, 0xffffffff; add.rn.f32 %f2, %f2, %f3;
    shfl.sync.bfly.b32 %f3, %f2,  2, 0x1f, 0xffffffff; add.rn.f32 %f2, %f2, %f3;
    shfl.sync.bfly.b32 %f3, %f2,  1, 0x1f, 0xffffffff; add.rn.f32 %f2, %f2, %f3;
    add.rn.f32 %f1, %f1, %f2;
    sub.rn.f32 %fv7, %fv7, %f0; mul.rn.f32 %fv7, %fv7, 0f3FB8AA3B; ex2.approx.f32 %fv7, %fv7;
    mov.f32 %f2, %fv7;
    shfl.sync.bfly.b32 %f3, %f2, 16, 0x1f, 0xffffffff; add.rn.f32 %f2, %f2, %f3;
    shfl.sync.bfly.b32 %f3, %f2,  8, 0x1f, 0xffffffff; add.rn.f32 %f2, %f2, %f3;
    shfl.sync.bfly.b32 %f3, %f2,  4, 0x1f, 0xffffffff; add.rn.f32 %f2, %f2, %f3;
    shfl.sync.bfly.b32 %f3, %f2,  2, 0x1f, 0xffffffff; add.rn.f32 %f2, %f2, %f3;
    shfl.sync.bfly.b32 %f3, %f2,  1, 0x1f, 0xffffffff; add.rn.f32 %f2, %f2, %f3;
    add.rn.f32 %f1, %f1, %f2;
    div.rn.f32 %fv0, %fv0, %f1;
    div.rn.f32 %fv1, %fv1, %f1;
    div.rn.f32 %fv2, %fv2, %f1;
    div.rn.f32 %fv3, %fv3, %f1;
    div.rn.f32 %fv4, %fv4, %f1;
    div.rn.f32 %fv5, %fv5, %f1;
    div.rn.f32 %fv6, %fv6, %f1;
    div.rn.f32 %fv7, %fv7, %f1;

    // 3. 8 deterministic argmax rounds (lower eid tie-break); lane k captures winner k
    mov.u32 %r14, 0;                                   // out_eid for lane 0..7
    mov.f32 %f8,  0.0;                                 // out_wt for lane 0..7
    mov.f32 %f9,  0.0;                                 // top_sum
    mov.u32 %r7,  0;
L_RTKW1_K8:
    setp.ge.u32 %p1, %r7, 8;
    @%p1 bra L_RTKW1_WRITE;
    mov.f32 %f4, %fv0; mov.u32 %r8, %r4;
    setp.gt.f32 %p2, %fv1, %f4; add.u32 %r9, %r4,  32; selp.f32 %f4, %fv1, %f4, %p2; selp.u32 %r8, %r9, %r8, %p2;
    setp.gt.f32 %p2, %fv2, %f4; add.u32 %r9, %r4,  64; selp.f32 %f4, %fv2, %f4, %p2; selp.u32 %r8, %r9, %r8, %p2;
    setp.gt.f32 %p2, %fv3, %f4; add.u32 %r9, %r4,  96; selp.f32 %f4, %fv3, %f4, %p2; selp.u32 %r8, %r9, %r8, %p2;
    setp.gt.f32 %p2, %fv4, %f4; add.u32 %r9, %r4, 128; selp.f32 %f4, %fv4, %f4, %p2; selp.u32 %r8, %r9, %r8, %p2;
    setp.gt.f32 %p2, %fv5, %f4; add.u32 %r9, %r4, 160; selp.f32 %f4, %fv5, %f4, %p2; selp.u32 %r8, %r9, %r8, %p2;
    setp.gt.f32 %p2, %fv6, %f4; add.u32 %r9, %r4, 192; selp.f32 %f4, %fv6, %f4, %p2; selp.u32 %r8, %r9, %r8, %p2;
    setp.gt.f32 %p2, %fv7, %f4; add.u32 %r9, %r4, 224; selp.f32 %f4, %fv7, %f4, %p2; selp.u32 %r8, %r9, %r8, %p2;

    shfl.sync.bfly.b32 %f5, %f4, 16, 0x1f, 0xffffffff; shfl.sync.bfly.b32 %r10, %r8, 16, 0x1f, 0xffffffff;
    setp.gt.f32 %p2, %f5, %f4; setp.eq.f32 %p3, %f5, %f4; setp.lt.u32 %p4, %r10, %r8; and.pred %p3, %p3, %p4; or.pred %p2, %p2, %p3;
    selp.f32 %f4, %f5, %f4, %p2; selp.u32 %r8, %r10, %r8, %p2;
    shfl.sync.bfly.b32 %f5, %f4,  8, 0x1f, 0xffffffff; shfl.sync.bfly.b32 %r10, %r8,  8, 0x1f, 0xffffffff;
    setp.gt.f32 %p2, %f5, %f4; setp.eq.f32 %p3, %f5, %f4; setp.lt.u32 %p4, %r10, %r8; and.pred %p3, %p3, %p4; or.pred %p2, %p2, %p3;
    selp.f32 %f4, %f5, %f4, %p2; selp.u32 %r8, %r10, %r8, %p2;
    shfl.sync.bfly.b32 %f5, %f4,  4, 0x1f, 0xffffffff; shfl.sync.bfly.b32 %r10, %r8,  4, 0x1f, 0xffffffff;
    setp.gt.f32 %p2, %f5, %f4; setp.eq.f32 %p3, %f5, %f4; setp.lt.u32 %p4, %r10, %r8; and.pred %p3, %p3, %p4; or.pred %p2, %p2, %p3;
    selp.f32 %f4, %f5, %f4, %p2; selp.u32 %r8, %r10, %r8, %p2;
    shfl.sync.bfly.b32 %f5, %f4,  2, 0x1f, 0xffffffff; shfl.sync.bfly.b32 %r10, %r8,  2, 0x1f, 0xffffffff;
    setp.gt.f32 %p2, %f5, %f4; setp.eq.f32 %p3, %f5, %f4; setp.lt.u32 %p4, %r10, %r8; and.pred %p3, %p3, %p4; or.pred %p2, %p2, %p3;
    selp.f32 %f4, %f5, %f4, %p2; selp.u32 %r8, %r10, %r8, %p2;
    shfl.sync.bfly.b32 %f5, %f4,  1, 0x1f, 0xffffffff; shfl.sync.bfly.b32 %r10, %r8,  1, 0x1f, 0xffffffff;
    setp.gt.f32 %p2, %f5, %f4; setp.eq.f32 %p3, %f5, %f4; setp.lt.u32 %p4, %r10, %r8; and.pred %p3, %p3, %p4; or.pred %p2, %p2, %p3;
    selp.f32 %f4, %f5, %f4, %p2; selp.u32 %r8, %r10, %r8, %p2;

    mov.f32 %f6, -1.0;
    add.u32 %r9, %r4,   0; setp.eq.u32 %p2, %r9, %r8; selp.f32 %fv0, %f6, %fv0, %p2;
    add.u32 %r9, %r4,  32; setp.eq.u32 %p2, %r9, %r8; selp.f32 %fv1, %f6, %fv1, %p2;
    add.u32 %r9, %r4,  64; setp.eq.u32 %p2, %r9, %r8; selp.f32 %fv2, %f6, %fv2, %p2;
    add.u32 %r9, %r4,  96; setp.eq.u32 %p2, %r9, %r8; selp.f32 %fv3, %f6, %fv3, %p2;
    add.u32 %r9, %r4, 128; setp.eq.u32 %p2, %r9, %r8; selp.f32 %fv4, %f6, %fv4, %p2;
    add.u32 %r9, %r4, 160; setp.eq.u32 %p2, %r9, %r8; selp.f32 %fv5, %f6, %fv5, %p2;
    add.u32 %r9, %r4, 192; setp.eq.u32 %p2, %r9, %r8; selp.f32 %fv6, %f6, %fv6, %p2;
    add.u32 %r9, %r4, 224; setp.eq.u32 %p2, %r9, %r8; selp.f32 %fv7, %f6, %fv7, %p2;

    setp.eq.u32 %p5, %r4, %r7;
    selp.u32 %r14, %r8, %r14, %p5;
    selp.f32 %f8,  %f4, %f8,  %p5;
    add.rn.f32 %f9, %f9, %f4;
    add.u32 %r7, %r7, 1;
    bra L_RTKW1_K8;

L_RTKW1_WRITE:
    setp.lt.u32 %p6, %r4, 8;
    @!%p6 bra L_RTKW1_EXIT;
    setp.ne.u32 %p7, %r1, 0;
    @%p7 div.rn.f32 %f8, %f8, %f9;
    shl.b32 %r11, %r5, 3; add.u32 %r11, %r11, %r4;
    cvt.u64.u32 %rd4, %r11; shl.b64 %rd4, %rd4, 2;
    add.u64 %rd5, %rd1, %rd4; st.global.u32 [%rd5], %r14;
    add.u64 %rd6, %rd2, %rd4; st.global.f32 [%rd6], %f8;
    // @PDL_LAUNCH
L_RTKW1_EXIT:
    ret;
}

// ============================================================================
// Wave S6-D1: 3-Pass Deterministic SMEM-Broadcast MoE Bucket + Tile Compaction
//   Pass 1: q4_moe_bucket_p1_hist_f32 (Grid=(P,1,1), Block=256, P=ceil(n_pairs/512))
//   Pass 2: q4_moe_bucket_p2_scan_tiles_f32 (Grid=(1,1,1), Block=256)
//   Pass 3: q4_moe_bucket_p3_scatter_f32 (Grid=(P,1,1), Block=256)
//   Zero global atomics, 0-ULP bit-identical ascending pair order vs
//   q4_moe_bucket_par_f32 + q4_moe_bucket_compact_tiles_f32.
// ============================================================================
.visible .entry q4_moe_bucket_p1_hist_f32(
    .param .u64 p_eids,
    .param .u64 p_part,
    .param .u32 p_n_pairs
)
{
    .shared .align 16 .u32 s_cnt[256];
    .reg .pred %p<4>;
    .reg .u32  %r<12>;
    .reg .u64  %rd<8>;

    ld.param.u64 %rd0, [p_eids];
    ld.param.u64 %rd1, [p_part];
    ld.param.u32 %r0,  [p_n_pairs];

    mov.u32 %r1, %ctaid.x;                             // chunk c in 0..P-1
    mov.u32 %r2, %tid.x;                               // 0..255
    mov.u64 %rd2, s_cnt; cvt.u64.u32 %rd3, %r2; shl.b64 %rd3, %rd3, 2; add.u64 %rd4, %rd2, %rd3;
    mov.u32 %r3, 0;
    st.shared.u32 [%rd4], %r3;
    // @PDL_WAIT
    bar.sync 0;

    shl.b32 %r4, %r1, 9;                               // base = chunk * 512
    add.u32 %r5, %r4, %r2;                             // j0 = base + tid
    setp.lt.u32 %p0, %r5, %r0;
    @!%p0 bra L_MBP1_J1;
    cvt.u64.u32 %rd5, %r5; shl.b64 %rd5, %rd5, 2; add.u64 %rd5, %rd0, %rd5;
    ld.global.u32 %r6, [%rd5];
    cvt.u64.u32 %rd6, %r6; shl.b64 %rd6, %rd6, 2; add.u64 %rd6, %rd2, %rd6;
    atom.shared.add.u32 %r7, [%rd6], 1;
L_MBP1_J1:
    add.u32 %r5, %r5, 256;                             // j1 = base + 256 + tid
    setp.lt.u32 %p1, %r5, %r0;
    @!%p1 bra L_MBP1_OUT;
    cvt.u64.u32 %rd5, %r5; shl.b64 %rd5, %rd5, 2; add.u64 %rd5, %rd0, %rd5;
    ld.global.u32 %r6, [%rd5];
    cvt.u64.u32 %rd6, %r6; shl.b64 %rd6, %rd6, 2; add.u64 %rd6, %rd2, %rd6;
    atom.shared.add.u32 %r7, [%rd6], 1;
L_MBP1_OUT:
    bar.sync 0;
    ld.shared.u32 %r8, [%rd4];
    shl.b32 %r9, %r1, 8; add.u32 %r9, %r9, %r2;        // chunk * 256 + tid
    cvt.u64.u32 %rd7, %r9; shl.b64 %rd7, %rd7, 2; add.u64 %rd7, %rd1, %rd7;
    st.global.u32 [%rd7], %r8;
    // @PDL_LAUNCH
    ret;
}

.visible .entry q4_moe_bucket_p2_scan_tiles_f32(
    .param .u64 p_part,
    .param .u64 p_bucket_cnt,
    .param .u32 p_P
)
{
    .shared .align 16 .u32 s_act[264];
    .shared .align 16 .u32 s_ws[16];
    .reg .pred %p<6>;
    .reg .u32  %r<26>;
    .reg .u64  %rd<12>;

    ld.param.u64 %rd10, [p_part];
    ld.param.u64 %rd0,  [p_bucket_cnt];
    ld.param.u32 %r23,  [p_P];

    mov.u32 %r0, %tid.x;                               // expert e in 0..255
    shr.u32 %r4, %r0, 5;                               // warp 0..7
    and.b32 %r5, %r0, 31;                              // lane 0..31
    cvt.u64.u32 %rd1, %r0; shl.b64 %rd1, %rd1, 2;
    add.u64 %rd2, %rd0, %rd1;                          // &bucket_cnt[e]
    add.u64 %rd11, %rd10, %rd1;                        // &part[0, e]
    // @PDL_WAIT

    // Exclusive scan of part[0..P-1, e] in place -> part[c, e] = start offset, %r1 = total cnt[e]
    mov.u32 %r1, 0;
    mov.u32 %r24, 0;
L_MBP2_SCAN:
    setp.ge.u32 %p0, %r24, %r23;
    @%p0 bra L_MBP2_SCAN_DONE;
    ld.global.u32 %r25, [%rd11];
    st.global.u32 [%rd11], %r1;
    add.u32 %r1, %r1, %r25;
    add.u64 %rd11, %rd11, 1024;
    add.u32 %r24, %r24, 1;
    bra L_MBP2_SCAN;

L_MBP2_SCAN_DONE:
    st.global.u32 [%rd2], %r1;                         // bucket_cnt[e] = total cnt[e]

    // 1. Active expert compaction into bucket_cnt[256..512]
    mov.u64 %rd3, s_act; add.u64 %rd4, %rd3, %rd1;
    mov.u32 %r2, 0xffffffff;
    st.shared.u32 [%rd4], %r2;

    setp.gt.u32 %p0, %r1, 0;
    vote.sync.ballot.b32 %r2, %p0, 0xffffffff;
    popc.b32 %r3, %r2;
    mov.u32 %r6, 1; shl.b32 %r6, %r6, %r5; sub.u32 %r6, %r6, 1;
    and.b32 %r6, %r2, %r6;
    popc.b32 %r6, %r6;
    setp.eq.u32 %p1, %r5, 0;
    add.u64 %rd5, %rd3, 1024; cvt.u64.u32 %rd6, %r4; shl.b64 %rd6, %rd6, 2; add.u64 %rd5, %rd5, %rd6;
    @%p1 st.shared.u32 [%rd5], %r3;
    bar.sync 0;

    mov.u32 %r7, 0;
    mov.u32 %r8, 0;
L_MBP2_WSUM:
    setp.ge.u32 %p2, %r8, %r4;
    @%p2 bra L_MBP2_SCAT;
    add.u64 %rd5, %rd3, 1024; cvt.u64.u32 %rd6, %r8; shl.b64 %rd6, %rd6, 2; add.u64 %rd5, %rd5, %rd6;
    ld.shared.u32 %r9, [%rd5];
    add.u32 %r7, %r7, %r9;
    add.u32 %r8, %r8, 1;
    bra L_MBP2_WSUM;
L_MBP2_SCAT:
    add.u32 %r7, %r7, %r6;
    @!%p0 bra L_MBP2_WR1;
    cvt.u64.u32 %rd6, %r7; shl.b64 %rd6, %rd6, 2; add.u64 %rd6, %rd3, %rd6;
    st.shared.u32 [%rd6], %r0;
L_MBP2_WR1:
    bar.sync 0;
    ld.shared.u32 %r9, [%rd4];
    st.global.u32 [%rd2 + 1024], %r9;

    // 2. Exclusive prefix sum of cnt[e] -> bucket_cnt[512 + e]
    mov.u32 %r10, %r1;
    shfl.sync.up.b32 %r11|%p3, %r10,  1, 0, 0xffffffff; @%p3 add.u32 %r10, %r10, %r11;
    shfl.sync.up.b32 %r11|%p3, %r10,  2, 0, 0xffffffff; @%p3 add.u32 %r10, %r10, %r11;
    shfl.sync.up.b32 %r11|%p3, %r10,  4, 0, 0xffffffff; @%p3 add.u32 %r10, %r10, %r11;
    shfl.sync.up.b32 %r11|%p3, %r10,  8, 0, 0xffffffff; @%p3 add.u32 %r10, %r10, %r11;
    shfl.sync.up.b32 %r11|%p3, %r10, 16, 0, 0xffffffff; @%p3 add.u32 %r10, %r10, %r11;
    setp.eq.u32 %p4, %r5, 31;
    mov.u64 %rd7, s_ws; cvt.u64.u32 %rd6, %r4; shl.b64 %rd6, %rd6, 2; add.u64 %rd8, %rd7, %rd6;
    @%p4 st.shared.u32 [%rd8], %r10;
    bar.sync 0;

    mov.u32 %r12, 0;
    mov.u32 %r8, 0;
L_MBP2_CWS:
    setp.ge.u32 %p2, %r8, %r4;
    @%p2 bra L_MBP2_CWD;
    cvt.u64.u32 %rd6, %r8; shl.b64 %rd6, %rd6, 2; add.u64 %rd8, %rd7, %rd6;
    ld.shared.u32 %r9, [%rd8];
    add.u32 %r12, %r12, %r9;
    add.u32 %r8, %r8, 1;
    bra L_MBP2_CWS;
L_MBP2_CWD:
    sub.u32 %r13, %r10, %r1;
    add.u32 %r13, %r13, %r12;
    st.global.u32 [%rd2 + 2048], %r13;

    // 3. Exclusive prefix sum of tiles[e] = (cnt[e] + 63) >> 6 -> tile_meta[1024..] + total_tiles[768]
    add.u32 %r14, %r1, 63; shr.u32 %r14, %r14, 6;
    mov.u32 %r15, %r14;
    shfl.sync.up.b32 %r11|%p3, %r15,  1, 0, 0xffffffff; @%p3 add.u32 %r15, %r15, %r11;
    shfl.sync.up.b32 %r11|%p3, %r15,  2, 0, 0xffffffff; @%p3 add.u32 %r15, %r15, %r11;
    shfl.sync.up.b32 %r11|%p3, %r15,  4, 0, 0xffffffff; @%p3 add.u32 %r15, %r15, %r11;
    shfl.sync.up.b32 %r11|%p3, %r15,  8, 0, 0xffffffff; @%p3 add.u32 %r15, %r15, %r11;
    shfl.sync.up.b32 %r11|%p3, %r15, 16, 0, 0xffffffff; @%p3 add.u32 %r15, %r15, %r11;
    bar.sync 0;
    cvt.u64.u32 %rd6, %r4; shl.b64 %rd6, %rd6, 2; add.u64 %rd8, %rd7, %rd6;
    @%p4 st.shared.u32 [%rd8], %r15;
    bar.sync 0;

    mov.u32 %r16, 0;
    mov.u32 %r8, 0;
L_MBP2_TWS:
    setp.ge.u32 %p2, %r8, %r4;
    @%p2 bra L_MBP2_TWD;
    cvt.u64.u32 %rd6, %r8; shl.b64 %rd6, %rd6, 2; add.u64 %rd8, %rd7, %rd6;
    ld.shared.u32 %r9, [%rd8];
    add.u32 %r16, %r16, %r9;
    add.u32 %r8, %r8, 1;
    bra L_MBP2_TWS;
L_MBP2_TWD:
    sub.u32 %r17, %r15, %r14;
    add.u32 %r17, %r17, %r16;
    setp.eq.u32 %p5, %r0, 255;
    add.u32 %r18, %r17, %r14;
    @%p5 st.global.u32 [%rd0 + 3072], %r18;

    shl.b32 %r19, %r0, 16;
    add.u64 %rd9, %rd0, 4096;
    mov.u32 %r20, 0;
L_MBP2_EMIT:
    setp.ge.u32 %p2, %r20, %r14;
    @%p2 bra L_MBP2_EXIT;
    add.u32 %r21, %r17, %r20;
    or.b32  %r22, %r19, %r20;
    cvt.u64.u32 %rd6, %r21; shl.b64 %rd6, %rd6, 2; add.u64 %rd8, %rd9, %rd6;
    st.global.u32 [%rd8], %r22;
    add.u32 %r20, %r20, 1;
    bra L_MBP2_EMIT;
L_MBP2_EXIT:
    // @PDL_LAUNCH
    ret;
}

.visible .entry q4_moe_bucket_p3_scatter_f32(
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
    .shared .align 16 .b8  s_eid[512];
    .shared .align 16 .f32 s_wt[512];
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

    mov.u32 %r3, %ctaid.x;                             // chunk c in 0..P-1
    mov.u32 %r4, %tid.x;                               // 0..255 (also expert e)
    shl.b32 %r5, %r3, 9;                               // base = chunk * 512
    sub.u32 %r6, %r0, %r5; min.u32 %r6, %r6, 512;      // chunk_len (multiple of 4, <= 512)

    mov.u64 %rd6, s_eid;
    mov.u64 %rd7, s_wt;
    // @PDL_WAIT

    // Load up to 512 (eid_u8, weight_f32) pairs into SMEM
    add.u32 %r7, %r5, %r4;                             // j0 = base + tid
    setp.lt.u32 %p0, %r7, %r0;
    @!%p0 bra L_MBP3_L1;
    cvt.u64.u32 %rd8, %r7; shl.b64 %rd8, %rd8, 2;
    add.u64 %rd9, %rd0, %rd8; ld.global.u32 %r8, [%rd9];
    add.u64 %rd9, %rd1, %rd8; ld.global.f32 %f0, [%rd9];
    cvt.u64.u32 %rd10, %r4; add.u64 %rd11, %rd6, %rd10; st.shared.u8 [%rd11], %r8;
    shl.b64 %rd10, %rd10, 2; add.u64 %rd11, %rd7, %rd10; st.shared.f32 [%rd11], %f0;
L_MBP3_L1:
    add.u32 %r7, %r7, 256;                             // j1 = base + 256 + tid
    setp.lt.u32 %p1, %r7, %r0;
    @!%p1 bra L_MBP3_OFF;
    cvt.u64.u32 %rd8, %r7; shl.b64 %rd8, %rd8, 2;
    add.u64 %rd9, %rd0, %rd8; ld.global.u32 %r8, [%rd9];
    add.u64 %rd9, %rd1, %rd8; ld.global.f32 %f0, [%rd9];
    add.u32 %r9, %r4, 256;
    cvt.u64.u32 %rd10, %r9; add.u64 %rd11, %rd6, %rd10; st.shared.u8 [%rd11], %r8;
    shl.b64 %rd10, %rd10, 2; add.u64 %rd11, %rd7, %rd10; st.shared.f32 [%rd11], %f0;

L_MBP3_OFF:
    // Load start offset and remaining hit count for expert e = tid in this chunk
    shl.b32 %r10, %r3, 8; add.u32 %r10, %r10, %r4;     // c * 256 + e
    cvt.u64.u32 %rd8, %r10; shl.b64 %rd8, %rd8, 2; add.u64 %rd8, %rd2, %rd8;
    ld.global.u32 %r11, [%rd8];                        // off = part[c, e]
    add.u32 %r12, %r3, 1;
    setp.lt.u32 %p2, %r12, %r2;
    @%p2 bra L_MBP3_NXT_P;
    cvt.u64.u32 %rd9, %r4; shl.b64 %rd9, %rd9, 2; add.u64 %rd9, %rd3, %rd9;
    ld.global.u32 %r13, [%rd9];                        // total cnt[e]
    bra L_MBP3_SYNC;
L_MBP3_NXT_P:
    ld.global.u32 %r13, [%rd8 + 1024];                 // part[c+1, e]

L_MBP3_SYNC:
    bar.sync 0;
    sub.u32 %r14, %r13, %r11;                          // rem = next_off - off
    setp.eq.u32 %p3, %r14, 0;
    @%p3 bra L_MBP3_EXIT;

    // Destination pointers for expert e = tid starting at slot off
    mul.wide.u32 %rd12, %r4, %r1; cvt.u64.u32 %rd8, %r11; add.u64 %rd12, %rd12, %rd8; shl.b64 %rd12, %rd12, 2;
    add.u64 %rd13, %rd4, %rd12;                        // &bucket_pairs[e, off]
    add.u64 %rd14, %rd5, %rd12;                        // &bucket_wts[e, off]

    mov.u32 %r15, 0;                                   // k = 0, 4, 8, ...
L_MBP3_LOOP:
    setp.ge.u32 %p4, %r15, %r6;
    @%p4 bra L_MBP3_EXIT;
    cvt.u64.u32 %rd8, %r15; add.u64 %rd9, %rd6, %rd8;
    ld.shared.u32 %r16, [%rd9];                        // warp broadcast of 4 u8 eids
    and.b32 %r17, %r16, 255;
    shr.u32 %r18, %r16, 8;  and.b32 %r18, %r18, 255;
    shr.u32 %r19, %r16, 16; and.b32 %r19, %r19, 255;
    shr.u32 %r20, %r16, 24;
    setp.eq.u32 %p0, %r17, %r4;
    setp.eq.u32 %p1, %r18, %r4;
    setp.eq.u32 %p2, %r19, %r4;
    setp.eq.u32 %p3, %r20, %r4;
    or.pred %p5, %p0, %p1; or.pred %p6, %p2, %p3; or.pred %p5, %p5, %p6;
    @!%p5 bra L_MBP3_NEXT;

    shl.b64 %rd10, %rd8, 2; add.u64 %rd10, %rd7, %rd10; // &s_wt[k]
    @!%p0 bra L_MBP3_H1;
    add.u32 %r21, %r5, %r15;
    ld.shared.f32 %f0, [%rd10 + 0];
    st.global.u32 [%rd13], %r21; st.global.f32 [%rd14], %f0;
    add.u64 %rd13, %rd13, 4; add.u64 %rd14, %rd14, 4; sub.u32 %r14, %r14, 1;
L_MBP3_H1:
    @!%p1 bra L_MBP3_H2;
    add.u32 %r21, %r5, %r15; add.u32 %r21, %r21, 1;
    ld.shared.f32 %f0, [%rd10 + 4];
    st.global.u32 [%rd13], %r21; st.global.f32 [%rd14], %f0;
    add.u64 %rd13, %rd13, 4; add.u64 %rd14, %rd14, 4; sub.u32 %r14, %r14, 1;
L_MBP3_H2:
    @!%p2 bra L_MBP3_H3;
    add.u32 %r21, %r5, %r15; add.u32 %r21, %r21, 2;
    ld.shared.f32 %f0, [%rd10 + 8];
    st.global.u32 [%rd13], %r21; st.global.f32 [%rd14], %f0;
    add.u64 %rd13, %rd13, 4; add.u64 %rd14, %rd14, 4; sub.u32 %r14, %r14, 1;
L_MBP3_H3:
    @!%p3 bra L_MBP3_CHKREM;
    add.u32 %r21, %r5, %r15; add.u32 %r21, %r21, 3;
    ld.shared.f32 %f0, [%rd10 + 12];
    st.global.u32 [%rd13], %r21; st.global.f32 [%rd14], %f0;
    add.u64 %rd13, %rd13, 4; add.u64 %rd14, %rd14, 4; sub.u32 %r14, %r14, 1;
L_MBP3_CHKREM:
    setp.eq.u32 %p7, %r14, 0;
    @%p7 bra L_MBP3_EXIT;
L_MBP3_NEXT:
    add.u32 %r15, %r15, 4;
    bra L_MBP3_LOOP;

L_MBP3_EXIT:
    // @PDL_LAUNCH
    ret;
}

// ============================================================================
// Wave S6-D1: q4_shared_swiglu_bf16_prefill_v4
//   Vectorized 4-wide (128 threads/CTA, 512 elems/CTA) SwiGLU -> BF16 for sk=1.
//   0-ULP bit-identical to q4_shared_sk_reduce_swiglu_bf16 (sk=1), 4x fewer CTAs.
//   Grid: (sh_id/512, M, 1), Block: (128, 1, 1).
// ============================================================================
.visible .entry q4_shared_swiglu_bf16_prefill_v4(
    .param .u64 p_gate,
    .param .u64 p_up,
    .param .u64 p_out_bf16,
    .param .u32 p_M,
    .param .u32 p_sh_id
)
{
    .reg .pred %p<2>;
    .reg .b32  %hb<2>;
    .reg .u32  %r<6>;
    .reg .u64  %rd<8>;
    .reg .f32  %fg<4>, %fu<4>, %ft<4>;

    ld.param.u64 %rd0, [p_gate];
    ld.param.u64 %rd1, [p_up];
    ld.param.u64 %rd2, [p_out_bf16];
    ld.param.u32 %r0,  [p_M];
    ld.param.u32 %r1,  [p_sh_id];

    mov.u32 %r2, %ctaid.y;                             // tok in 0..M-1
    setp.ge.u32 %p0, %r2, %r0;
    @%p0 bra L_SSV4_EXIT;
    mov.u32 %r3, %ctaid.x; shl.b32 %r3, %r3, 9;        // cta_x * 512
    mov.u32 %r4, %tid.x;   shl.b32 %r4, %r4, 2;        // tid * 4
    add.u32 %r3, %r3, %r4;                             // col0
    mul.wide.u32 %rd3, %r2, %r1; cvt.u64.u32 %rd4, %r3; add.u64 %rd3, %rd3, %rd4;
    shl.b64 %rd5, %rd3, 2;
    shl.b64 %rd6, %rd3, 1;
    add.u64 %rd0, %rd0, %rd5;
    add.u64 %rd1, %rd1, %rd5;
    add.u64 %rd2, %rd2, %rd6;
    // @PDL_WAIT
    ld.global.v4.f32 {%fg0, %fg1, %fg2, %fg3}, [%rd0];
    ld.global.v4.f32 {%fu0, %fu1, %fu2, %fu3}, [%rd1];
    mul.rn.f32 %ft0, %fg0, 0fBFB8AA3B; ex2.approx.f32 %ft0, %ft0; add.rn.f32 %ft0, %ft0, 1.0; rcp.approx.f32 %ft0, %ft0; mul.rn.f32 %fg0, %fg0, %ft0; mul.rn.f32 %fg0, %fg0, %fu0;
    mul.rn.f32 %ft1, %fg1, 0fBFB8AA3B; ex2.approx.f32 %ft1, %ft1; add.rn.f32 %ft1, %ft1, 1.0; rcp.approx.f32 %ft1, %ft1; mul.rn.f32 %fg1, %fg1, %ft1; mul.rn.f32 %fg1, %fg1, %fu1;
    mul.rn.f32 %ft2, %fg2, 0fBFB8AA3B; ex2.approx.f32 %ft2, %ft2; add.rn.f32 %ft2, %ft2, 1.0; rcp.approx.f32 %ft2, %ft2; mul.rn.f32 %fg2, %fg2, %ft2; mul.rn.f32 %fg2, %fg2, %fu2;
    mul.rn.f32 %ft3, %fg3, 0fBFB8AA3B; ex2.approx.f32 %ft3, %ft3; add.rn.f32 %ft3, %ft3, 1.0; rcp.approx.f32 %ft3, %ft3; mul.rn.f32 %fg3, %fg3, %ft3; mul.rn.f32 %fg3, %fg3, %fu3;
    cvt.rn.bf16x2.f32 %hb0, %fg1, %fg0;
    cvt.rn.bf16x2.f32 %hb1, %fg3, %fg2;
    // @PDL_LAUNCH
    st.global.v2.b32 [%rd2], {%hb0, %hb1};
L_SSV4_EXIT:
    ret;
}


// ============================================================================
// Wave S4-4 v2: q4_full_attn_prep_fp8kv_f32
//   Q/K RMSNorm + partial NeoX RoPE (64 dims) + per-token-head E4M3 KV cache
//   quantization (K_fp8/V_fp8 [max_seq, 2, 256], K_scale/V_scale [max_seq, 2]).
//   Grid: (18, m, 1), Block: (128, 1, 1). Explicit .rn, PDL-safe.
// ============================================================================
.visible .entry q4_full_attn_prep_fp8kv_f32(
    .param .u64 p_qproj,
    .param .u64 p_k_in,
    .param .u64 p_v_in,
    .param .u64 p_qnorm_bf16,
    .param .u64 p_knorm_bf16,
    .param .u64 p_cos,
    .param .u64 p_sin,
    .param .u64 p_q_out,
    .param .u64 p_gate_out,
    .param .u64 p_k_cache_fp8,
    .param .u64 p_v_cache_fp8,
    .param .u64 p_k_scale,
    .param .u64 p_v_scale,
    .param .u64 p_pos_ptr,
    .param .f32 p_eps
)
{
    .shared .align 16 .f32 s_vec[256];
    .shared .align 16 .f32 s_warp[4];
    .reg .pred %p<5>;
    .reg .b16  %he0;
    .reg .u32  %r<18>;
    .reg .u64  %rd<20>;
    .reg .f32  %f<18>;

    ld.param.u64 %rd0,  [p_qproj];
    ld.param.u64 %rd1,  [p_k_in];
    ld.param.u64 %rd2,  [p_v_in];
    ld.param.u64 %rd3,  [p_qnorm_bf16];
    ld.param.u64 %rd4,  [p_knorm_bf16];
    ld.param.u64 %rd5,  [p_cos];
    ld.param.u64 %rd6,  [p_sin];
    ld.param.u64 %rd7,  [p_q_out];
    ld.param.u64 %rd8,  [p_gate_out];
    ld.param.u64 %rd9,  [p_k_cache_fp8];
    ld.param.u64 %rd10, [p_v_cache_fp8];
    ld.param.u64 %rd17, [p_k_scale];
    ld.param.u64 %rd18, [p_v_scale];
    ld.param.u64 %rd16, [p_pos_ptr];
    ld.param.f32 %f14,  [p_eps];

    mov.u32 %r1, %ctaid.x;         // 0..15 = Q, 16..17 = KV
    mov.u32 %r2, %ctaid.y;         // m
    mov.u32 %r3, %tid.x;           // 0..127
    shr.u32 %r5, %r3, 5;           // warp 0..3
    and.b32 %r6, %r3, 31;          // lane 0..31

    // @PDL_WAIT
    ld.global.u32 %r0, [%rd16];
    add.u32 %r7, %r0, %r2;         // cur_pos = pos + m

    setp.lt.u32 %p0, %r1, 16;      // is_q
    @!%p0 bra L_FAP8_LOAD_KV;

    shl.b32 %r8, %r2, 13;
    shl.b32 %r9, %r1, 9;
    add.u32 %r8, %r8, %r9;
    cvt.u64.u32 %rd11, %r8; shl.b64 %rd11, %rd11, 2; add.u64 %rd11, %rd0, %rd11;
    cvt.u64.u32 %rd12, %r3; shl.b64 %rd12, %rd12, 2;
    add.u64 %rd13, %rd11, %rd12;
    ld.global.f32 %f0, [%rd13];
    ld.global.f32 %f1, [%rd13 + 512];
    ld.global.f32 %f2, [%rd13 + 1024];
    ld.global.f32 %f3, [%rd13 + 1536];
    shl.b32 %r10, %r2, 12;
    shl.b32 %r11, %r1, 8;
    add.u32 %r10, %r10, %r11;
    cvt.u64.u32 %rd14, %r10; shl.b64 %rd14, %rd14, 2; add.u64 %rd14, %rd8, %rd14;
    add.u64 %rd14, %rd14, %rd12;
    st.global.f32 [%rd14],       %f2;
    st.global.f32 [%rd14 + 512], %f3;
    mov.u64 %rd15, %rd3;
    bra L_FAP8_NORM;

L_FAP8_LOAD_KV:
    sub.u32 %r8, %r1, 16;          // kv_h in 0..1
    shl.b32 %r9, %r2, 9;           // m * 512
    shl.b32 %r10, %r8, 8;          // kv_h * 256
    add.u32 %r9, %r9, %r10;
    cvt.u64.u32 %rd11, %r9; shl.b64 %rd11, %rd11, 2;
    cvt.u64.u32 %rd12, %r3; shl.b64 %rd12, %rd12, 2;
    add.u64 %rd13, %rd1, %rd11; add.u64 %rd13, %rd13, %rd12;
    ld.global.f32 %f0, [%rd13];
    ld.global.f32 %f1, [%rd13 + 512];
    add.u64 %rd13, %rd2, %rd11; add.u64 %rd13, %rd13, %rd12;
    ld.global.f32 %f2, [%rd13];
    ld.global.f32 %f3, [%rd13 + 512];
    mov.u64 %rd19, s_vec; add.u64 %rd14, %rd19, %rd12;
    st.shared.f32 [%rd14],       %f2;
    st.shared.f32 [%rd14 + 512], %f3;
    abs.f32 %f4, %f2; abs.f32 %f5, %f3; max.f32 %f4, %f4, %f5;
    shfl.sync.bfly.b32 %f5, %f4, 16, 0x1f, 0xffffffff; max.f32 %f4, %f4, %f5;
    shfl.sync.bfly.b32 %f5, %f4,  8, 0x1f, 0xffffffff; max.f32 %f4, %f4, %f5;
    shfl.sync.bfly.b32 %f5, %f4,  4, 0x1f, 0xffffffff; max.f32 %f4, %f4, %f5;
    shfl.sync.bfly.b32 %f5, %f4,  2, 0x1f, 0xffffffff; max.f32 %f4, %f4, %f5;
    shfl.sync.bfly.b32 %f5, %f4,  1, 0x1f, 0xffffffff; max.f32 %f4, %f4, %f5;
    setp.eq.u32 %p1, %r6, 0;
    mov.u64 %rd13, s_warp; cvt.u64.u32 %rd14, %r5; shl.b64 %rd14, %rd14, 2; add.u64 %rd13, %rd13, %rd14;
    @%p1 st.shared.f32 [%rd13], %f4;
    bar.sync 0;
    ld.shared.f32 %f4, [s_warp]; ld.shared.f32 %f5, [s_warp + 4];
    ld.shared.f32 %f6, [s_warp + 8]; ld.shared.f32 %f7, [s_warp + 12];
    max.f32 %f4, %f4, %f5; max.f32 %f6, %f6, %f7; max.f32 %f4, %f4, %f6;
    mul.rn.f32 %f15, %f4, 0f3B124925;               // scale_v = amax / 448.0
    setp.gt.f32 %p3, %f4, 0.0;
    div.rn.f32 %f16, 0f43E00000, %f4;               // inv_v = 448.0 / amax
    selp.f32 %f16, %f16, 0.0, %p3;
    shl.b32 %r14, %r3, 3; cvt.u64.u32 %rd13, %r14; add.u64 %rd13, %rd19, %rd13;
    ld.shared.v2.f32 {%f5, %f6}, [%rd13];
    mul.rn.f32 %f5, %f5, %f16; mul.rn.f32 %f6, %f6, %f16;
    cvt.rn.satfinite.e4m3x2.f32 %he0, %f6, %f5;
    shl.b32 %r11, %r7, 9; add.u32 %r11, %r11, %r10;
    shl.b32 %r12, %r3, 1; add.u32 %r11, %r11, %r12;
    cvt.u64.u32 %rd14, %r11; add.u64 %rd14, %rd10, %rd14;
    st.global.b16 [%rd14], %he0;
    setp.eq.u32 %p4, %r3, 0;
    @!%p4 bra L_FAP8_VSC_DONE;
    shl.b32 %r12, %r7, 1; add.u32 %r12, %r12, %r8;
    cvt.u64.u32 %rd14, %r12; shl.b64 %rd14, %rd14, 2; add.u64 %rd14, %rd18, %rd14;
    st.global.f32 [%rd14], %f15;
L_FAP8_VSC_DONE:
    bar.sync 0;
    mov.u64 %rd15, %rd4;

L_FAP8_NORM:
    mul.rn.f32 %f4, %f0, %f0;
    fma.rn.f32 %f4, %f1, %f1, %f4;
    shfl.sync.bfly.b32 %f5, %f4, 16, 0x1f, 0xffffffff; add.rn.f32 %f4, %f4, %f5;
    shfl.sync.bfly.b32 %f5, %f4,  8, 0x1f, 0xffffffff; add.rn.f32 %f4, %f4, %f5;
    shfl.sync.bfly.b32 %f5, %f4,  4, 0x1f, 0xffffffff; add.rn.f32 %f4, %f4, %f5;
    shfl.sync.bfly.b32 %f5, %f4,  2, 0x1f, 0xffffffff; add.rn.f32 %f4, %f4, %f5;
    shfl.sync.bfly.b32 %f5, %f4,  1, 0x1f, 0xffffffff; add.rn.f32 %f4, %f4, %f5;
    setp.eq.u32 %p1, %r6, 0;
    mov.u64 %rd11, s_warp; cvt.u64.u32 %rd12, %r5; shl.b64 %rd12, %rd12, 2; add.u64 %rd11, %rd11, %rd12;
    @%p1 st.shared.f32 [%rd11], %f4;
    bar.sync 0;
    ld.shared.f32 %f4, [s_warp]; ld.shared.f32 %f5, [s_warp + 4];
    ld.shared.f32 %f6, [s_warp + 8]; ld.shared.f32 %f7, [s_warp + 12];
    add.rn.f32 %f4, %f4, %f5; add.rn.f32 %f6, %f6, %f7; add.rn.f32 %f4, %f4, %f6;
    mul.rn.f32 %f4, %f4, 0f3B800000;
    add.rn.f32 %f4, %f4, %f14;
    rsqrt.approx.f32 %f4, %f4;

    cvt.u64.u32 %rd11, %r3; shl.b64 %rd11, %rd11, 1; add.u64 %rd11, %rd15, %rd11;
    ld.global.u16 %r12, [%rd11];       shl.b32 %r12, %r12, 16; mov.b32 %f5, %r12; add.rn.f32 %f5, %f5, 1.0;
    ld.global.u16 %r13, [%rd11 + 256]; shl.b32 %r13, %r13, 16; mov.b32 %f6, %r13; add.rn.f32 %f6, %f6, 1.0;
    mul.rn.f32 %f0, %f0, %f4; mul.rn.f32 %f0, %f0, %f5;
    mul.rn.f32 %f1, %f1, %f4; mul.rn.f32 %f1, %f1, %f6;
    mov.u64 %rd19, s_vec; cvt.u64.u32 %rd13, %r3; shl.b64 %rd13, %rd13, 2; add.u64 %rd12, %rd19, %rd13;
    st.shared.f32 [%rd12],       %f0;
    st.shared.f32 [%rd12 + 512], %f1;
    bar.sync 0;

    setp.ge.u32 %p2, %r3, 32;
    @%p2 bra L_FAP8_ROPE_DONE;
    shl.b32 %r14, %r7, 5; add.u32 %r14, %r14, %r3;
    cvt.u64.u32 %rd13, %r14; shl.b64 %rd13, %rd13, 2;
    add.u64 %rd14, %rd5, %rd13; ld.global.nc.f32 %f8, [%rd14];
    add.u64 %rd14, %rd6, %rd13; ld.global.nc.f32 %f9, [%rd14];
    ld.shared.f32 %f10, [%rd12];
    ld.shared.f32 %f11, [%rd12 + 128];
    mul.rn.f32 %f12, %f10, %f8; neg.f32 %f13, %f11; fma.rn.f32 %f12, %f13, %f9, %f12;
    mul.rn.f32 %f13, %f11, %f8; fma.rn.f32 %f13, %f10, %f9, %f13;
    st.shared.f32 [%rd12],       %f12;
    st.shared.f32 [%rd12 + 128], %f13;
L_FAP8_ROPE_DONE:
    bar.sync 0;

    ld.shared.f32 %f0, [%rd12];
    ld.shared.f32 %f1, [%rd12 + 512];

    @!%p0 bra L_FAP8_ST_K;
    shl.b32 %r10, %r2, 12; shl.b32 %r11, %r1, 8; add.u32 %r10, %r10, %r11;
    cvt.u64.u32 %rd14, %r10; shl.b64 %rd14, %rd14, 2; add.u64 %rd14, %rd7, %rd14;
    cvt.u64.u32 %rd13, %r3;  shl.b64 %rd13, %rd13, 2; add.u64 %rd14, %rd14, %rd13;
    st.global.f32 [%rd14],       %f0;
    st.global.f32 [%rd14 + 512], %f1;
    // @PDL_LAUNCH
    ret;

L_FAP8_ST_K:
    abs.f32 %f4, %f0; abs.f32 %f5, %f1; max.f32 %f4, %f4, %f5;
    shfl.sync.bfly.b32 %f5, %f4, 16, 0x1f, 0xffffffff; max.f32 %f4, %f4, %f5;
    shfl.sync.bfly.b32 %f5, %f4,  8, 0x1f, 0xffffffff; max.f32 %f4, %f4, %f5;
    shfl.sync.bfly.b32 %f5, %f4,  4, 0x1f, 0xffffffff; max.f32 %f4, %f4, %f5;
    shfl.sync.bfly.b32 %f5, %f4,  2, 0x1f, 0xffffffff; max.f32 %f4, %f4, %f5;
    shfl.sync.bfly.b32 %f5, %f4,  1, 0x1f, 0xffffffff; max.f32 %f4, %f4, %f5;
    setp.eq.u32 %p1, %r6, 0;
    mov.u64 %rd13, s_warp; cvt.u64.u32 %rd14, %r5; shl.b64 %rd14, %rd14, 2; add.u64 %rd13, %rd13, %rd14;
    @%p1 st.shared.f32 [%rd13], %f4;
    bar.sync 0;
    ld.shared.f32 %f4, [s_warp]; ld.shared.f32 %f5, [s_warp + 4];
    ld.shared.f32 %f6, [s_warp + 8]; ld.shared.f32 %f7, [s_warp + 12];
    max.f32 %f4, %f4, %f5; max.f32 %f6, %f6, %f7; max.f32 %f4, %f4, %f6;
    mul.rn.f32 %f15, %f4, 0f3B124925;
    setp.gt.f32 %p3, %f4, 0.0;
    div.rn.f32 %f16, 0f43E00000, %f4;
    selp.f32 %f16, %f16, 0.0, %p3;
    shl.b32 %r14, %r3, 3; cvt.u64.u32 %rd13, %r14; add.u64 %rd13, %rd19, %rd13;
    ld.shared.v2.f32 {%f5, %f6}, [%rd13];
    mul.rn.f32 %f5, %f5, %f16; mul.rn.f32 %f6, %f6, %f16;
    cvt.rn.satfinite.e4m3x2.f32 %he0, %f6, %f5;
    sub.u32 %r8, %r1, 16;
    shl.b32 %r10, %r8, 8;
    shl.b32 %r11, %r7, 9; add.u32 %r11, %r11, %r10;
    shl.b32 %r12, %r3, 1; add.u32 %r11, %r11, %r12;
    cvt.u64.u32 %rd14, %r11; add.u64 %rd14, %rd9, %rd14;
    st.global.b16 [%rd14], %he0;
    setp.eq.u32 %p4, %r3, 0;
    @!%p4 bra L_FAP8_EXIT;
    shl.b32 %r12, %r7, 1; add.u32 %r12, %r12, %r8;
    cvt.u64.u32 %rd14, %r12; shl.b64 %rd14, %rd14, 2; add.u64 %rd14, %rd17, %rd14;
    st.global.f32 [%rd14], %f15;
L_FAP8_EXIT:
    // @PDL_LAUNCH
    ret;
}


// ============================================================================
// Wave S4-4 v2: q38_full_attn_prep_paged_fp8kv_f32
//   Paged Q/K RMSNorm + partial NeoX RoPE + per-token-head E4M3 KV cache
//   (block=64 toks: K/V [nb, 64, nkv, 256] u8, scales [nb, 64, nkv] f32).
//   Grid: (nq+nkv, m, 1), Block: (128, 1, 1). Explicit .rn, PDL-safe.
// ============================================================================
.visible .entry q38_full_attn_prep_paged_fp8kv_f32(
    .param .u64 p_qproj,
    .param .u64 p_k_in,
    .param .u64 p_v_in,
    .param .u64 p_qnorm_bf16,
    .param .u64 p_knorm_bf16,
    .param .u64 p_cos,
    .param .u64 p_sin,
    .param .u64 p_q_out,
    .param .u64 p_gate_out,
    .param .u64 p_k_pool_fp8,
    .param .u64 p_v_pool_fp8,
    .param .u64 p_k_scale_pool,
    .param .u64 p_v_scale_pool,
    .param .u64 p_block_tables,
    .param .u64 p_slot_ids,
    .param .u64 p_pos_arr,
    .param .u32 p_max_blocks,
    .param .u32 p_nq,
    .param .u32 p_nkv,
    .param .u32 p_is_batched,
    .param .f32 p_eps
)
{
    .shared .align 16 .f32 s_vec[256];
    .shared .align 16 .f32 s_warp[4];
    .reg .pred %p<6>;
    .reg .b16  %he0;
    .reg .u32  %r<30>;
    .reg .u64  %rd<28>;
    .reg .f32  %f<18>;

    ld.param.u64 %rd0,  [p_qproj];
    ld.param.u64 %rd1,  [p_k_in];
    ld.param.u64 %rd2,  [p_v_in];
    ld.param.u64 %rd3,  [p_qnorm_bf16];
    ld.param.u64 %rd4,  [p_knorm_bf16];
    ld.param.u64 %rd5,  [p_cos];
    ld.param.u64 %rd6,  [p_sin];
    ld.param.u64 %rd7,  [p_q_out];
    ld.param.u64 %rd8,  [p_gate_out];
    ld.param.u64 %rd9,  [p_k_pool_fp8];
    ld.param.u64 %rd10, [p_v_pool_fp8];
    ld.param.u64 %rd26, [p_k_scale_pool];
    ld.param.u64 %rd27, [p_v_scale_pool];
    ld.param.u64 %rd16, [p_block_tables];
    ld.param.u64 %rd17, [p_slot_ids];
    ld.param.u64 %rd18, [p_pos_arr];
    ld.param.u32 %r20,  [p_max_blocks];
    ld.param.u32 %r21,  [p_nq];
    ld.param.u32 %r22,  [p_nkv];
    ld.param.u32 %r23,  [p_is_batched];
    ld.param.f32 %f14,  [p_eps];

    mov.u32 %r1, %ctaid.x;
    mov.u32 %r2, %ctaid.y;
    mov.u32 %r3, %tid.x;
    shr.u32 %r5, %r3, 5;
    and.b32 %r6, %r3, 31;

    // @PDL_WAIT
    setp.ne.u32 %p5, %r23, 0;
    selp.u32 %r24, %r2, 0, %p5;
    cvt.u64.u32 %rd19, %r24; shl.b64 %rd19, %rd19, 2;
    add.u64 %rd20, %rd17, %rd19; ld.global.u32 %r25, [%rd20];
    add.u64 %rd20, %rd18, %rd19; ld.global.u32 %r0,  [%rd20];
    selp.u32 %r26, 0, %r2, %p5;
    add.u32 %r7, %r0, %r26;

    setp.lt.u32 %p0, %r1, %r21;
    @!%p0 bra L_PFAP8_LOAD_KV;

    shl.b32 %r27, %r21, 9;
    mul.lo.u32 %r8, %r2, %r27;
    shl.b32 %r9, %r1, 9;
    add.u32 %r8, %r8, %r9;
    cvt.u64.u32 %rd11, %r8; shl.b64 %rd11, %rd11, 2; add.u64 %rd11, %rd0, %rd11;
    cvt.u64.u32 %rd12, %r3; shl.b64 %rd12, %rd12, 2;
    add.u64 %rd13, %rd11, %rd12;
    ld.global.f32 %f0, [%rd13];
    ld.global.f32 %f1, [%rd13 + 512];
    ld.global.f32 %f2, [%rd13 + 1024];
    ld.global.f32 %f3, [%rd13 + 1536];
    shl.b32 %r27, %r21, 8;
    mul.lo.u32 %r10, %r2, %r27;
    shl.b32 %r11, %r1, 8;
    add.u32 %r10, %r10, %r11;
    cvt.u64.u32 %rd14, %r10; shl.b64 %rd14, %rd14, 2; add.u64 %rd14, %rd8, %rd14;
    add.u64 %rd14, %rd14, %rd12;
    st.global.f32 [%rd14],       %f2;
    st.global.f32 [%rd14 + 512], %f3;
    mov.u64 %rd15, %rd3;
    bra L_PFAP8_NORM;

L_PFAP8_LOAD_KV:
    sub.u32 %r8, %r1, %r21;
    shl.b32 %r27, %r22, 8;
    mul.lo.u32 %r9, %r2, %r27;
    shl.b32 %r10, %r8, 8;
    add.u32 %r9, %r9, %r10;
    cvt.u64.u32 %rd11, %r9; shl.b64 %rd11, %rd11, 2;
    cvt.u64.u32 %rd12, %r3; shl.b64 %rd12, %rd12, 2;
    add.u64 %rd13, %rd1, %rd11; add.u64 %rd13, %rd13, %rd12;
    ld.global.f32 %f0, [%rd13];
    ld.global.f32 %f1, [%rd13 + 512];
    add.u64 %rd13, %rd2, %rd11; add.u64 %rd13, %rd13, %rd12;
    ld.global.f32 %f2, [%rd13];
    ld.global.f32 %f3, [%rd13 + 512];

    shr.u32 %r15, %r7, 6;
    and.b32 %r16, %r7, 63;
    mul.lo.u32 %r17, %r25, %r20; add.u32 %r17, %r17, %r15;
    cvt.u64.u32 %rd21, %r17; shl.b64 %rd21, %rd21, 2; add.u64 %rd21, %rd16, %rd21;
    ld.global.u32 %r18, [%rd21];
    shl.b32 %r19, %r18, 6; add.u32 %r19, %r19, %r16;
    mul.lo.u32 %r28, %r19, %r22; add.u32 %r28, %r28, %r8;
    cvt.u64.u32 %rd22, %r28; shl.b64 %rd23, %rd22, 8;
    shl.b64 %rd24, %rd22, 2;

    mov.u64 %rd25, s_vec; add.u64 %rd14, %rd25, %rd12;
    st.shared.f32 [%rd14],       %f2;
    st.shared.f32 [%rd14 + 512], %f3;
    abs.f32 %f4, %f2; abs.f32 %f5, %f3; max.f32 %f4, %f4, %f5;
    shfl.sync.bfly.b32 %f5, %f4, 16, 0x1f, 0xffffffff; max.f32 %f4, %f4, %f5;
    shfl.sync.bfly.b32 %f5, %f4,  8, 0x1f, 0xffffffff; max.f32 %f4, %f4, %f5;
    shfl.sync.bfly.b32 %f5, %f4,  4, 0x1f, 0xffffffff; max.f32 %f4, %f4, %f5;
    shfl.sync.bfly.b32 %f5, %f4,  2, 0x1f, 0xffffffff; max.f32 %f4, %f4, %f5;
    shfl.sync.bfly.b32 %f5, %f4,  1, 0x1f, 0xffffffff; max.f32 %f4, %f4, %f5;
    setp.eq.u32 %p1, %r6, 0;
    mov.u64 %rd13, s_warp; cvt.u64.u32 %rd14, %r5; shl.b64 %rd14, %rd14, 2; add.u64 %rd13, %rd13, %rd14;
    @%p1 st.shared.f32 [%rd13], %f4;
    bar.sync 0;
    ld.shared.f32 %f4, [s_warp]; ld.shared.f32 %f5, [s_warp + 4];
    ld.shared.f32 %f6, [s_warp + 8]; ld.shared.f32 %f7, [s_warp + 12];
    max.f32 %f4, %f4, %f5; max.f32 %f6, %f6, %f7; max.f32 %f4, %f4, %f6;
    mul.rn.f32 %f15, %f4, 0f3B124925;
    setp.gt.f32 %p3, %f4, 0.0;
    div.rn.f32 %f16, 0f43E00000, %f4;
    selp.f32 %f16, %f16, 0.0, %p3;
    shl.b32 %r14, %r3, 3; cvt.u64.u32 %rd13, %r14; add.u64 %rd13, %rd25, %rd13;
    ld.shared.v2.f32 {%f5, %f6}, [%rd13];
    mul.rn.f32 %f5, %f5, %f16; mul.rn.f32 %f6, %f6, %f16;
    cvt.rn.satfinite.e4m3x2.f32 %he0, %f6, %f5;
    cvt.u64.u32 %rd14, %r3; shl.b64 %rd14, %rd14, 1;
    add.u64 %rd14, %rd23, %rd14; add.u64 %rd14, %rd10, %rd14;
    st.global.b16 [%rd14], %he0;
    setp.eq.u32 %p4, %r3, 0;
    @%p4 add.u64 %rd14, %rd27, %rd24;
    @%p4 st.global.f32 [%rd14], %f15;
    bar.sync 0;
    mov.u64 %rd15, %rd4;

L_PFAP8_NORM:
    mul.rn.f32 %f4, %f0, %f0;
    fma.rn.f32 %f4, %f1, %f1, %f4;
    shfl.sync.bfly.b32 %f5, %f4, 16, 0x1f, 0xffffffff; add.rn.f32 %f4, %f4, %f5;
    shfl.sync.bfly.b32 %f5, %f4,  8, 0x1f, 0xffffffff; add.rn.f32 %f4, %f4, %f5;
    shfl.sync.bfly.b32 %f5, %f4,  4, 0x1f, 0xffffffff; add.rn.f32 %f4, %f4, %f5;
    shfl.sync.bfly.b32 %f5, %f4,  2, 0x1f, 0xffffffff; add.rn.f32 %f4, %f4, %f5;
    shfl.sync.bfly.b32 %f5, %f4,  1, 0x1f, 0xffffffff; add.rn.f32 %f4, %f4, %f5;
    setp.eq.u32 %p1, %r6, 0;
    mov.u64 %rd11, s_warp; cvt.u64.u32 %rd12, %r5; shl.b64 %rd12, %rd12, 2; add.u64 %rd11, %rd11, %rd12;
    @%p1 st.shared.f32 [%rd11], %f4;
    bar.sync 0;
    ld.shared.f32 %f4, [s_warp]; ld.shared.f32 %f5, [s_warp + 4];
    ld.shared.f32 %f6, [s_warp + 8]; ld.shared.f32 %f7, [s_warp + 12];
    add.rn.f32 %f4, %f4, %f5; add.rn.f32 %f6, %f6, %f7; add.rn.f32 %f4, %f4, %f6;
    mul.rn.f32 %f4, %f4, 0f3B800000;
    add.rn.f32 %f4, %f4, %f14;
    rsqrt.approx.f32 %f4, %f4;

    cvt.u64.u32 %rd11, %r3; shl.b64 %rd11, %rd11, 1; add.u64 %rd11, %rd15, %rd11;
    ld.global.u16 %r12, [%rd11];       shl.b32 %r12, %r12, 16; mov.b32 %f5, %r12; add.rn.f32 %f5, %f5, 1.0;
    ld.global.u16 %r13, [%rd11 + 256]; shl.b32 %r13, %r13, 16; mov.b32 %f6, %r13; add.rn.f32 %f6, %f6, 1.0;
    mul.rn.f32 %f0, %f0, %f4; mul.rn.f32 %f0, %f0, %f5;
    mul.rn.f32 %f1, %f1, %f4; mul.rn.f32 %f1, %f1, %f6;
    mov.u64 %rd25, s_vec; cvt.u64.u32 %rd13, %r3; shl.b64 %rd13, %rd13, 2; add.u64 %rd12, %rd25, %rd13;
    st.shared.f32 [%rd12],       %f0;
    st.shared.f32 [%rd12 + 512], %f1;
    bar.sync 0;

    setp.ge.u32 %p2, %r3, 32;
    @%p2 bra L_PFAP8_ROPE_DONE;
    shl.b32 %r14, %r7, 5; add.u32 %r14, %r14, %r3;
    cvt.u64.u32 %rd13, %r14; shl.b64 %rd13, %rd13, 2;
    add.u64 %rd14, %rd5, %rd13; ld.global.nc.f32 %f8, [%rd14];
    add.u64 %rd14, %rd6, %rd13; ld.global.nc.f32 %f9, [%rd14];
    ld.shared.f32 %f10, [%rd12];
    ld.shared.f32 %f11, [%rd12 + 128];
    mul.rn.f32 %f12, %f10, %f8; neg.f32 %f13, %f11; fma.rn.f32 %f12, %f13, %f9, %f12;
    mul.rn.f32 %f13, %f11, %f8; fma.rn.f32 %f13, %f10, %f9, %f13;
    st.shared.f32 [%rd12],       %f12;
    st.shared.f32 [%rd12 + 128], %f13;
L_PFAP8_ROPE_DONE:
    bar.sync 0;

    ld.shared.f32 %f0, [%rd12];
    ld.shared.f32 %f1, [%rd12 + 512];

    @!%p0 bra L_PFAP8_ST_K;
    shl.b32 %r27, %r21, 8; mul.lo.u32 %r10, %r2, %r27;
    shl.b32 %r11, %r1, 8; add.u32 %r10, %r10, %r11;
    cvt.u64.u32 %rd14, %r10; shl.b64 %rd14, %rd14, 2; add.u64 %rd14, %rd7, %rd14;
    cvt.u64.u32 %rd13, %r3;  shl.b64 %rd13, %rd13, 2; add.u64 %rd14, %rd14, %rd13;
    st.global.f32 [%rd14],       %f0;
    st.global.f32 [%rd14 + 512], %f1;
    // @PDL_LAUNCH
    ret;

L_PFAP8_ST_K:
    abs.f32 %f4, %f0; abs.f32 %f5, %f1; max.f32 %f4, %f4, %f5;
    shfl.sync.bfly.b32 %f5, %f4, 16, 0x1f, 0xffffffff; max.f32 %f4, %f4, %f5;
    shfl.sync.bfly.b32 %f5, %f4,  8, 0x1f, 0xffffffff; max.f32 %f4, %f4, %f5;
    shfl.sync.bfly.b32 %f5, %f4,  4, 0x1f, 0xffffffff; max.f32 %f4, %f4, %f5;
    shfl.sync.bfly.b32 %f5, %f4,  2, 0x1f, 0xffffffff; max.f32 %f4, %f4, %f5;
    shfl.sync.bfly.b32 %f5, %f4,  1, 0x1f, 0xffffffff; max.f32 %f4, %f4, %f5;
    setp.eq.u32 %p1, %r6, 0;
    mov.u64 %rd13, s_warp; cvt.u64.u32 %rd14, %r5; shl.b64 %rd14, %rd14, 2; add.u64 %rd13, %rd13, %rd14;
    @%p1 st.shared.f32 [%rd13], %f4;
    bar.sync 0;
    ld.shared.f32 %f4, [s_warp]; ld.shared.f32 %f5, [s_warp + 4];
    ld.shared.f32 %f6, [s_warp + 8]; ld.shared.f32 %f7, [s_warp + 12];
    max.f32 %f4, %f4, %f5; max.f32 %f6, %f6, %f7; max.f32 %f4, %f4, %f6;
    mul.rn.f32 %f15, %f4, 0f3B124925;
    setp.gt.f32 %p3, %f4, 0.0;
    div.rn.f32 %f16, 0f43E00000, %f4;
    selp.f32 %f16, %f16, 0.0, %p3;
    shl.b32 %r14, %r3, 3; cvt.u64.u32 %rd13, %r14; add.u64 %rd13, %rd25, %rd13;
    ld.shared.v2.f32 {%f5, %f6}, [%rd13];
    mul.rn.f32 %f5, %f5, %f16; mul.rn.f32 %f6, %f6, %f16;
    cvt.rn.satfinite.e4m3x2.f32 %he0, %f6, %f5;
    cvt.u64.u32 %rd14, %r3; shl.b64 %rd14, %rd14, 1;
    add.u64 %rd14, %rd23, %rd14; add.u64 %rd14, %rd9, %rd14;
    st.global.b16 [%rd14], %he0;
    setp.eq.u32 %p4, %r3, 0;
    @%p4 add.u64 %rd14, %rd26, %rd24;
    @%p4 st.global.f32 [%rd14], %f15;
    // @PDL_LAUNCH
    ret;
}


// ============================================================================
// Wave S4-4 v2: q4_tc_qsa_gqa_paged_splitk_fp8kv
//   Decode B=1..64 FP16 HMMA Split-K QSA GQA reading FP8 E4M3 KV (half bytes)
//   + async 4B cp.async.ca F32 scales + direct cvt.rn.f16x2.e4m3x2 (0 F32 deq).
//   Grid: (tile_m, 2, num_splits), Block: (128, 1, 1). PDL-safe, explicit .rn.
// ============================================================================
.visible .entry q4_tc_qsa_gqa_paged_splitk_fp8kv(
    .param .u64 p_q,
    .param .u64 p_k_cache,
    .param .u64 p_v_cache,
    .param .u64 p_k_scale,
    .param .u64 p_v_scale,
    .param .u64 p_block_tables,
    .param .u64 p_slot_ids,
    .param .u64 p_pos_arr,
    .param .u64 p_topk_idx,
    .param .u64 p_part_o,
    .param .u64 p_part_ml,
    .param .u32 p_row_off,
    .param .u32 p_max_blocks,
    .param .u32 p_num_splits,
    .param .u32 p_is_batched,
    .param .u32 p_topk
)
{
    .shared .align 16 .b8  s_k[8448];
    .shared .align 16 .b8  s_v[8448];
    .shared .align 16 .b8  s_k_raw[8704];
    .shared .align 16 .b8  s_v_raw[8704];
    .shared .align 16 .f32 s_s[512];
    .shared .align 16 .f32 s_ks[32];
    .shared .align 16 .f32 s_vs[32];

    .reg .pred %p<10>;
    .reg .b16  %h<8>;
    .reg .b32  %qb<8>, %ra<4>, %pb<2>, %e4a, %e4b, %hb<4>;
    .reg .u32  %r<55>;
    .reg .u64  %rd<36>, %rd_ks, %rd_vs, %rd_kr, %rd_vr, %rd_sc, %rd_ksc, %rd_vsc;
    .reg .f32  %fo<16>, %fs<4>, %fp<4>, %fm, %fl, %fa, %ft<8>;

    ld.param.u64 %rd0,   [p_q];
    ld.param.u64 %rd2,   [p_k_cache];
    ld.param.u64 %rd3,   [p_v_cache];
    ld.param.u64 %rd_ks, [p_k_scale];
    ld.param.u64 %rd_vs, [p_v_scale];
    ld.param.u64 %rd4,   [p_block_tables];
    ld.param.u64 %rd5,   [p_slot_ids];
    ld.param.u64 %rd6,   [p_pos_arr];
    ld.param.u64 %rd7,   [p_topk_idx];
    ld.param.u64 %rd8,   [p_part_o];
    ld.param.u64 %rd1,   [p_part_ml];
    ld.param.u32 %r10,   [p_row_off];
    ld.param.u32 %r11,   [p_max_blocks];
    ld.param.u32 %r51,   [p_num_splits];
    ld.param.u32 %r12,   [p_is_batched];
    ld.param.u32 %r13,   [p_topk];

    mov.u32 %r0, %tid.x;
    shr.u32 %r1, %r0, 5;
    and.b32 %r2, %r0, 31;
    shr.u32 %r3, %r2, 2;
    and.b32 %r4, %r2, 3;
    mov.u32 %r5, %ctaid.y;
    mov.u32 %r6, %ctaid.x;
    mov.u32 %r48, %ctaid.z;
    add.u32 %r7, %r10, %r6;

    // @PDL_WAIT
    setp.ne.u32 %p0, %r12, 0;
    selp.u32 %r8, %r7, 0, %p0;
    cvt.u64.u32 %rd9, %r8; shl.b64 %rd9, %rd9, 2;
    add.u64 %rd10, %rd6, %rd9; ld.global.u32 %r9, [%rd10];
    @!%p0 add.u32 %r9, %r9, %r7;
    add.u32 %r14, %r9, 1;
    shr.u32 %r15, %r14, 2;
    min.u32 %r16, %r15, %r13;
    setp.gt.u32 %p1, %r15, %r13;
    shl.b32 %r17, %r16, 2;
    and.b32 %r18, %r14, 3;
    add.u32 %r19, %r17, %r18;
    shl.b32 %r20, %r15, 2;

    add.u32 %r52, %r19, 15; shr.u32 %r52, %r52, 4;
    add.u32 %r53, %r52, %r51; sub.u32 %r53, %r53, 1;
    div.u32 %r53, %r53, %r51;
    mul.lo.u32 %r49, %r48, %r53;
    add.u32 %r50, %r49, %r53; min.u32 %r50, %r50, %r52;
    shl.b32 %r49, %r49, 4;
    shl.b32 %r50, %r50, 4; min.u32 %r50, %r50, %r19;

    mov.f32 %fm, 0fF149F2CA;
    mov.f32 %fl, 0.0;
    setp.ge.u32 %p3, %r49, %r50;
    @%p3 bra L_TQS8_EMPTY;

    setp.ne.u64 %p2, %rd4, 0;
    mov.u32 %r21, 0;
    @%p2 add.u64 %rd10, %rd5, %rd9;
    @%p2 ld.global.u32 %r21, [%rd10];
    mul.lo.u32 %r22, %r21, %r11;
    cvt.u64.u32 %rd11, %r22; shl.b64 %rd11, %rd11, 2; add.u64 %rd11, %rd4, %rd11;

    mul.lo.u32 %r22, %r6, %r13;
    cvt.u64.u32 %rd12, %r22; shl.b64 %rd12, %rd12, 2; add.u64 %rd12, %rd7, %rd12;

    // 1. Preload Q[8, 64] scaled by 0.0625 into FP16x2 %qb0..%qb7 (10-bit mantissa)
    shl.b32 %r23, %r5, 3; add.u32 %r23, %r23, %r3;
    shl.b32 %r24, %r7, 12; shl.b32 %r25, %r23, 8; add.u32 %r24, %r24, %r25;
    shl.b32 %r25, %r1, 6; shl.b32 %r26, %r4, 1; add.u32 %r25, %r25, %r26;
    add.u32 %r24, %r24, %r25;
    cvt.u64.u32 %rd13, %r24; shl.b64 %rd13, %rd13, 2; add.u64 %rd13, %rd0, %rd13;

    ld.global.v2.f32 {%ft0, %ft1}, [%rd13 +   0]; mul.rn.f32 %ft0, %ft0, 0f3D800000; mul.rn.f32 %ft1, %ft1, 0f3D800000; cvt.rn.f16x2.f32 %qb0, %ft1, %ft0;
    ld.global.v2.f32 {%ft0, %ft1}, [%rd13 +  32]; mul.rn.f32 %ft0, %ft0, 0f3D800000; mul.rn.f32 %ft1, %ft1, 0f3D800000; cvt.rn.f16x2.f32 %qb1, %ft1, %ft0;
    ld.global.v2.f32 {%ft0, %ft1}, [%rd13 +  64]; mul.rn.f32 %ft0, %ft0, 0f3D800000; mul.rn.f32 %ft1, %ft1, 0f3D800000; cvt.rn.f16x2.f32 %qb2, %ft1, %ft0;
    ld.global.v2.f32 {%ft0, %ft1}, [%rd13 +  96]; mul.rn.f32 %ft0, %ft0, 0f3D800000; mul.rn.f32 %ft1, %ft1, 0f3D800000; cvt.rn.f16x2.f32 %qb3, %ft1, %ft0;
    ld.global.v2.f32 {%ft0, %ft1}, [%rd13 + 128]; mul.rn.f32 %ft0, %ft0, 0f3D800000; mul.rn.f32 %ft1, %ft1, 0f3D800000; cvt.rn.f16x2.f32 %qb4, %ft1, %ft0;
    ld.global.v2.f32 {%ft0, %ft1}, [%rd13 + 160]; mul.rn.f32 %ft0, %ft0, 0f3D800000; mul.rn.f32 %ft1, %ft1, 0f3D800000; cvt.rn.f16x2.f32 %qb5, %ft1, %ft0;
    ld.global.v2.f32 {%ft0, %ft1}, [%rd13 + 192]; mul.rn.f32 %ft0, %ft0, 0f3D800000; mul.rn.f32 %ft1, %ft1, 0f3D800000; cvt.rn.f16x2.f32 %qb6, %ft1, %ft0;
    ld.global.v2.f32 {%ft0, %ft1}, [%rd13 + 224]; mul.rn.f32 %ft0, %ft0, 0f3D800000; mul.rn.f32 %ft1, %ft1, 0f3D800000; cvt.rn.f16x2.f32 %qb7, %ft1, %ft0;

    shr.u32 %r27, %r0, 3;          // row 0..15
    and.b32 %r28, %r0, 7;          // c8 0..7
    shl.b32 %r29, %r28, 5;         // c8 * 32B
    shl.b32 %r30, %r5, 8;          // kv_h * 256B
    add.u32 %r30, %r30, %r29;
    cvt.u64.u32 %rd14, %r30;
    add.u64 %rd15, %rd2, %rd14;
    add.u64 %rd16, %rd3, %rd14;

    // s_k_raw / s_v_raw: 272B padded row stride (4352 B/stage, 0 bank conflicts)
    mul.lo.u32 %r31, %r27, 272; add.u32 %r31, %r31, %r29;
    cvt.u64.u32 %rd17, %r31;
    mov.u64 %rd_kr, s_k_raw; add.u64 %rd_kr, %rd_kr, %rd17;
    mov.u64 %rd_vr, s_v_raw; add.u64 %rd_vr, %rd_vr, %rd17;

    // s_k / s_v FP16 dequant destination pointers (row * 528 + c8 * 64)
    mul.lo.u32 %r31, %r27, 528; shl.b32 %r32, %r28, 6; add.u32 %r31, %r31, %r32;
    cvt.u64.u32 %rd17, %r31;
    mov.u64 %rd18, s_k; add.u64 %rd18, %rd18, %rd17;
    mov.u64 %rd19, s_v; add.u64 %rd19, %rd19, %rd17;

    // HMMA read pointers for s_k and s_v
    mul.lo.u32 %r32, %r3, 528; shl.b32 %r33, %r1, 7; add.u32 %r32, %r32, %r33;
    shl.b32 %r33, %r4, 2; add.u32 %r32, %r32, %r33;
    cvt.u64.u32 %rd20, %r32; mov.u64 %rd21, s_k; add.u64 %rd20, %rd21, %rd20;

    shl.b32 %r32, %r4, 1; mul.lo.u32 %r32, %r32, 528;
    shl.b32 %r33, %r1, 7; add.u32 %r32, %r32, %r33;
    shl.b32 %r33, %r3, 1; add.u32 %r32, %r32, %r33;
    cvt.u64.u32 %rd21, %r32; mov.u64 %rd22, s_v; add.u64 %rd21, %rd22, %rd21;

    shl.b32 %r32, %r1, 7; shl.b32 %r33, %r3, 3; add.u32 %r32, %r32, %r33;
    shl.b32 %r33, %r4, 1; add.u32 %r32, %r32, %r33;
    cvt.u64.u32 %rd22, %r32; shl.b64 %rd22, %rd22, 2; mov.u64 %rd23, s_s; add.u64 %rd22, %rd23, %rd22;

    shl.b32 %r32, %r4, 4; add.u32 %r32, %r32, %r3;
    cvt.u64.u32 %rd23, %r32; shl.b64 %rd23, %rd23, 2; mov.u64 %rd24, s_s; add.u64 %rd23, %rd24, %rd23;

    shl.b32 %r34, %r4, 3;
    add.u32 %r35, %r34, 4;

    mov.f32 %fo0,  0.0; mov.f32 %fo1,  0.0; mov.f32 %fo2,  0.0; mov.f32 %fo3,  0.0;
    mov.f32 %fo4,  0.0; mov.f32 %fo5,  0.0; mov.f32 %fo6,  0.0; mov.f32 %fo7,  0.0;
    mov.f32 %fo8,  0.0; mov.f32 %fo9,  0.0; mov.f32 %fo10, 0.0; mov.f32 %fo11, 0.0;
    mov.f32 %fo12, 0.0; mov.f32 %fo13, 0.0; mov.f32 %fo14, 0.0; mov.f32 %fo15, 0.0;

    // 2. Prologue: async prefetch stage 0 FP8 K/V + 4B async scales (ZERO stall)
    add.u32 %r37, %r49, %r27;
    setp.lt.u32 %p4, %r37, %r50;
    selp.u32 %r44, 16, 0, %p4;
    selp.u32 %r54,  4, 0, %p4;
    mov.u64 %rd26, %rd15;
    mov.u64 %rd27, %rd16;
    mov.u64 %rd_ksc, %rd_ks;
    mov.u64 %rd_vsc, %rd_vs;
    @!%p4 bra L_TQS8_P0_CP;
    setp.lt.u32 %p5, %r37, %r17;
    @!%p5 bra L_TQS8_P0_TAIL;
    shr.u32 %r39, %r37, 2;
    and.b32 %r40, %r37, 3;
    mov.u32 %r41, %r39;
    @%p1 cvt.u64.u32 %rd25, %r39;
    @%p1 shl.b64 %rd25, %rd25, 2;
    @%p1 add.u64 %rd25, %rd12, %rd25;
    @%p1 ld.global.u32 %r41, [%rd25];
    shl.b32 %r38, %r41, 2; add.u32 %r38, %r38, %r40;
    bra L_TQS8_P0_ADDR;
L_TQS8_P0_TAIL:
    sub.u32 %r39, %r37, %r17;
    add.u32 %r38, %r20, %r39;
L_TQS8_P0_ADDR:
    @%p2 bra L_TQS8_P0_PAGED;
    cvt.u64.u32 %rd25, %r38; shl.b64 %rd25, %rd25, 9;
    shl.b32 %r41, %r38, 1; add.u32 %r41, %r41, %r5;
    bra L_TQS8_P0_PTR;
L_TQS8_P0_PAGED:
    shr.u32 %r39, %r38, 6;
    and.b32 %r40, %r38, 63;
    cvt.u64.u32 %rd26, %r39; shl.b64 %rd26, %rd26, 2; add.u64 %rd26, %rd11, %rd26;
    ld.global.u32 %r39, [%rd26];
    shl.b32 %r41, %r39, 6; add.u32 %r41, %r41, %r40;
    cvt.u64.u32 %rd25, %r41; shl.b64 %rd25, %rd25, 9;
    shl.b32 %r41, %r41, 1; add.u32 %r41, %r41, %r5;
L_TQS8_P0_PTR:
    add.u64 %rd26, %rd15, %rd25;
    add.u64 %rd27, %rd16, %rd25;
    cvt.u64.u32 %rd_sc, %r41; shl.b64 %rd_sc, %rd_sc, 2;
    add.u64 %rd_ksc, %rd_ks, %rd_sc;
    add.u64 %rd_vsc, %rd_vs, %rd_sc;
L_TQS8_P0_CP:
    cp.async.cg.shared.global [%rd_kr +  0], [%rd26 +  0], 16, %r44;
    cp.async.cg.shared.global [%rd_kr + 16], [%rd26 + 16], 16, %r44;
    cp.async.cg.shared.global [%rd_vr +  0], [%rd27 +  0], 16, %r44;
    cp.async.cg.shared.global [%rd_vr + 16], [%rd27 + 16], 16, %r44;
    setp.eq.u32 %p6, %r28, 0;
    @%p6 cvt.u64.u32 %rd25, %r27; @%p6 shl.b64 %rd25, %rd25, 2;
    @%p6 mov.u64 %rd_sc, s_ks; @%p6 add.u64 %rd_sc, %rd_sc, %rd25; @%p6 cp.async.ca.shared.global [%rd_sc], [%rd_ksc], 4, %r54;
    @%p6 mov.u64 %rd_sc, s_vs; @%p6 add.u64 %rd_sc, %rd_sc, %rd25; @%p6 cp.async.ca.shared.global [%rd_sc], [%rd_vsc], 4, %r54;
    cp.async.commit_group;

    // 3. Pipelined main loop over [idx_start, idx_end) in chunks of 16
    mov.u32 %r36, %r49;
    mov.u32 %r45, 0;
L_TQS8_LOOP:
    add.u32 %r46, %r36, 16;
    setp.lt.u32 %p3, %r46, %r50;
    @!%p3 bra L_TQS8_WAIT_LAST;

    xor.b32 %r47, %r45, 1;
    mul.lo.u32 %r43, %r47, 4352;
    cvt.u64.u32 %rd28, %r43;
    add.u64 %rd29, %rd_kr, %rd28;
    add.u64 %rd30, %rd_vr, %rd28;

    add.u32 %r37, %r46, %r27;
    setp.lt.u32 %p4, %r37, %r50;
    selp.u32 %r44, 16, 0, %p4;
    selp.u32 %r54,  4, 0, %p4;
    mov.u64 %rd26, %rd15;
    mov.u64 %rd27, %rd16;
    mov.u64 %rd_ksc, %rd_ks;
    mov.u64 %rd_vsc, %rd_vs;
    @!%p4 bra L_TQS8_NX_CP;
    setp.lt.u32 %p5, %r37, %r17;
    @!%p5 bra L_TQS8_NX_TAIL;
    shr.u32 %r39, %r37, 2;
    and.b32 %r40, %r37, 3;
    mov.u32 %r41, %r39;
    @%p1 cvt.u64.u32 %rd25, %r39;
    @%p1 shl.b64 %rd25, %rd25, 2;
    @%p1 add.u64 %rd25, %rd12, %rd25;
    @%p1 ld.global.u32 %r41, [%rd25];
    shl.b32 %r38, %r41, 2; add.u32 %r38, %r38, %r40;
    bra L_TQS8_NX_ADDR;
L_TQS8_NX_TAIL:
    sub.u32 %r39, %r37, %r17;
    add.u32 %r38, %r20, %r39;
L_TQS8_NX_ADDR:
    @%p2 bra L_TQS8_NX_PAGED;
    cvt.u64.u32 %rd25, %r38; shl.b64 %rd25, %rd25, 9;
    shl.b32 %r41, %r38, 1; add.u32 %r41, %r41, %r5;
    bra L_TQS8_NX_PTR;
L_TQS8_NX_PAGED:
    shr.u32 %r39, %r38, 6;
    and.b32 %r40, %r38, 63;
    cvt.u64.u32 %rd26, %r39; shl.b64 %rd26, %rd26, 2; add.u64 %rd26, %rd11, %rd26;
    ld.global.u32 %r39, [%rd26];
    shl.b32 %r41, %r39, 6; add.u32 %r41, %r41, %r40;
    cvt.u64.u32 %rd25, %r41; shl.b64 %rd25, %rd25, 9;
    shl.b32 %r41, %r41, 1; add.u32 %r41, %r41, %r5;
L_TQS8_NX_PTR:
    add.u64 %rd26, %rd15, %rd25;
    add.u64 %rd27, %rd16, %rd25;
    cvt.u64.u32 %rd_sc, %r41; shl.b64 %rd_sc, %rd_sc, 2;
    add.u64 %rd_ksc, %rd_ks, %rd_sc;
    add.u64 %rd_vsc, %rd_vs, %rd_sc;
L_TQS8_NX_CP:
    cp.async.cg.shared.global [%rd29 +  0], [%rd26 +  0], 16, %r44;
    cp.async.cg.shared.global [%rd29 + 16], [%rd26 + 16], 16, %r44;
    cp.async.cg.shared.global [%rd30 +  0], [%rd27 +  0], 16, %r44;
    cp.async.cg.shared.global [%rd30 + 16], [%rd27 + 16], 16, %r44;
    setp.eq.u32 %p6, %r28, 0;
    @%p6 shl.b32 %r43, %r47, 4; @%p6 add.u32 %r43, %r43, %r27; @%p6 cvt.u64.u32 %rd25, %r43; @%p6 shl.b64 %rd25, %rd25, 2;
    @%p6 mov.u64 %rd_sc, s_ks; @%p6 add.u64 %rd_sc, %rd_sc, %rd25; @%p6 cp.async.ca.shared.global [%rd_sc], [%rd_ksc], 4, %r54;
    @%p6 mov.u64 %rd_sc, s_vs; @%p6 add.u64 %rd_sc, %rd_sc, %rd25; @%p6 cp.async.ca.shared.global [%rd_sc], [%rd_vsc], 4, %r54;
    cp.async.commit_group;
    cp.async.wait_group 1;
    bra L_TQS8_KV_READY;

L_TQS8_WAIT_LAST:
    cp.async.wait_group 0;

L_TQS8_KV_READY:
    bar.sync 0;

    // Direct FP8->FP16 dequant (exact, 0 F32 ops, 0 bank conflicts)
    mul.lo.u32 %r43, %r45, 4352; cvt.u64.u32 %rd31, %r43;
    add.u64 %rd32, %rd_kr, %rd31; add.u64 %rd33, %rd_vr, %rd31;
    ld.shared.v2.b32 {%e4a, %e4b}, [%rd32 +  0];
    mov.b32 {%h0, %h1}, %e4a; cvt.rn.f16x2.e4m3x2 %hb0, %h0; cvt.rn.f16x2.e4m3x2 %hb1, %h1;
    mov.b32 {%h0, %h1}, %e4b; cvt.rn.f16x2.e4m3x2 %hb2, %h0; cvt.rn.f16x2.e4m3x2 %hb3, %h1;
    st.shared.v4.b32 [%rd18 +  0], {%hb0, %hb1, %hb2, %hb3};
    ld.shared.v2.b32 {%e4a, %e4b}, [%rd32 +  8];
    mov.b32 {%h0, %h1}, %e4a; cvt.rn.f16x2.e4m3x2 %hb0, %h0; cvt.rn.f16x2.e4m3x2 %hb1, %h1;
    mov.b32 {%h0, %h1}, %e4b; cvt.rn.f16x2.e4m3x2 %hb2, %h0; cvt.rn.f16x2.e4m3x2 %hb3, %h1;
    st.shared.v4.b32 [%rd18 + 16], {%hb0, %hb1, %hb2, %hb3};
    ld.shared.v2.b32 {%e4a, %e4b}, [%rd32 + 16];
    mov.b32 {%h0, %h1}, %e4a; cvt.rn.f16x2.e4m3x2 %hb0, %h0; cvt.rn.f16x2.e4m3x2 %hb1, %h1;
    mov.b32 {%h0, %h1}, %e4b; cvt.rn.f16x2.e4m3x2 %hb2, %h0; cvt.rn.f16x2.e4m3x2 %hb3, %h1;
    st.shared.v4.b32 [%rd18 + 32], {%hb0, %hb1, %hb2, %hb3};
    ld.shared.v2.b32 {%e4a, %e4b}, [%rd32 + 24];
    mov.b32 {%h0, %h1}, %e4a; cvt.rn.f16x2.e4m3x2 %hb0, %h0; cvt.rn.f16x2.e4m3x2 %hb1, %h1;
    mov.b32 {%h0, %h1}, %e4b; cvt.rn.f16x2.e4m3x2 %hb2, %h0; cvt.rn.f16x2.e4m3x2 %hb3, %h1;
    st.shared.v4.b32 [%rd18 + 48], {%hb0, %hb1, %hb2, %hb3};
    ld.shared.v2.b32 {%e4a, %e4b}, [%rd33 +  0];
    mov.b32 {%h0, %h1}, %e4a; cvt.rn.f16x2.e4m3x2 %hb0, %h0; cvt.rn.f16x2.e4m3x2 %hb1, %h1;
    mov.b32 {%h0, %h1}, %e4b; cvt.rn.f16x2.e4m3x2 %hb2, %h0; cvt.rn.f16x2.e4m3x2 %hb3, %h1;
    st.shared.v4.b32 [%rd19 +  0], {%hb0, %hb1, %hb2, %hb3};
    ld.shared.v2.b32 {%e4a, %e4b}, [%rd33 +  8];
    mov.b32 {%h0, %h1}, %e4a; cvt.rn.f16x2.e4m3x2 %hb0, %h0; cvt.rn.f16x2.e4m3x2 %hb1, %h1;
    mov.b32 {%h0, %h1}, %e4b; cvt.rn.f16x2.e4m3x2 %hb2, %h0; cvt.rn.f16x2.e4m3x2 %hb3, %h1;
    st.shared.v4.b32 [%rd19 + 16], {%hb0, %hb1, %hb2, %hb3};
    ld.shared.v2.b32 {%e4a, %e4b}, [%rd33 + 16];
    mov.b32 {%h0, %h1}, %e4a; cvt.rn.f16x2.e4m3x2 %hb0, %h0; cvt.rn.f16x2.e4m3x2 %hb1, %h1;
    mov.b32 {%h0, %h1}, %e4b; cvt.rn.f16x2.e4m3x2 %hb2, %h0; cvt.rn.f16x2.e4m3x2 %hb3, %h1;
    st.shared.v4.b32 [%rd19 + 32], {%hb0, %hb1, %hb2, %hb3};
    ld.shared.v2.b32 {%e4a, %e4b}, [%rd33 + 24];
    mov.b32 {%h0, %h1}, %e4a; cvt.rn.f16x2.e4m3x2 %hb0, %h0; cvt.rn.f16x2.e4m3x2 %hb1, %h1;
    mov.b32 {%h0, %h1}, %e4b; cvt.rn.f16x2.e4m3x2 %hb2, %h0; cvt.rn.f16x2.e4m3x2 %hb3, %h1;
    st.shared.v4.b32 [%rd19 + 48], {%hb0, %hb1, %hb2, %hb3};
    bar.sync 0;
    mov.u64 %rd31, %rd20;
    mov.u64 %rd32, %rd21;

    mov.f32 %fs0, 0.0; mov.f32 %fs1, 0.0; mov.f32 %fs2, 0.0; mov.f32 %fs3, 0.0;
    ld.shared.b32 %ra0, [%rd31 +    0]; ld.shared.b32 %ra1, [%rd31 + 4224];
    ld.shared.b32 %ra2, [%rd31 +   16]; ld.shared.b32 %ra3, [%rd31 + 4240];
    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%fs0,%fs1,%fs2,%fs3}, {%ra0,%ra1,%ra2,%ra3}, {%qb0,%qb1}, {%fs0,%fs1,%fs2,%fs3};
    ld.shared.b32 %ra0, [%rd31 +   32]; ld.shared.b32 %ra1, [%rd31 + 4256];
    ld.shared.b32 %ra2, [%rd31 +   48]; ld.shared.b32 %ra3, [%rd31 + 4272];
    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%fs0,%fs1,%fs2,%fs3}, {%ra0,%ra1,%ra2,%ra3}, {%qb2,%qb3}, {%fs0,%fs1,%fs2,%fs3};
    ld.shared.b32 %ra0, [%rd31 +   64]; ld.shared.b32 %ra1, [%rd31 + 4288];
    ld.shared.b32 %ra2, [%rd31 +   80]; ld.shared.b32 %ra3, [%rd31 + 4304];
    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%fs0,%fs1,%fs2,%fs3}, {%ra0,%ra1,%ra2,%ra3}, {%qb4,%qb5}, {%fs0,%fs1,%fs2,%fs3};
    ld.shared.b32 %ra0, [%rd31 +   96]; ld.shared.b32 %ra1, [%rd31 + 4320];
    ld.shared.b32 %ra2, [%rd31 +  112]; ld.shared.b32 %ra3, [%rd31 + 4336];
    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%fs0,%fs1,%fs2,%fs3}, {%ra0,%ra1,%ra2,%ra3}, {%qb6,%qb7}, {%fs0,%fs1,%fs2,%fs3};

    st.shared.f32 [%rd22 +   0], %fs0;
    st.shared.f32 [%rd22 +   4], %fs1;
    st.shared.f32 [%rd22 + 256], %fs2;
    st.shared.f32 [%rd22 + 260], %fs3;
    bar.sync 0;

    ld.shared.f32 %ft0, [%rd23 +    0]; ld.shared.f32 %ft1, [%rd23 +  512]; add.rn.f32 %ft0, %ft0, %ft1;
    ld.shared.f32 %ft2, [%rd23 + 1024]; ld.shared.f32 %ft3, [%rd23 + 1536]; add.rn.f32 %ft2, %ft2, %ft3;
    add.rn.f32 %fp0, %ft0, %ft2;
    ld.shared.f32 %ft0, [%rd23 +   32]; ld.shared.f32 %ft1, [%rd23 +  544]; add.rn.f32 %ft0, %ft0, %ft1;
    ld.shared.f32 %ft2, [%rd23 + 1056]; ld.shared.f32 %ft3, [%rd23 + 1568]; add.rn.f32 %ft2, %ft2, %ft3;
    add.rn.f32 %fp1, %ft0, %ft2;
    ld.shared.f32 %ft0, [%rd23 +  256]; ld.shared.f32 %ft1, [%rd23 +  768]; add.rn.f32 %ft0, %ft0, %ft1;
    ld.shared.f32 %ft2, [%rd23 + 1280]; ld.shared.f32 %ft3, [%rd23 + 1792]; add.rn.f32 %ft2, %ft2, %ft3;
    add.rn.f32 %fp2, %ft0, %ft2;
    ld.shared.f32 %ft0, [%rd23 +  288]; ld.shared.f32 %ft1, [%rd23 +  800]; add.rn.f32 %ft0, %ft0, %ft1;
    ld.shared.f32 %ft2, [%rd23 + 1312]; ld.shared.f32 %ft3, [%rd23 + 1824]; add.rn.f32 %ft2, %ft2, %ft3;
    add.rn.f32 %fp3, %ft0, %ft2;

    shl.b32 %r43, %r45, 4; shl.b32 %r37, %r4, 1; add.u32 %r43, %r43, %r37;
    cvt.u64.u32 %rd34, %r43; shl.b64 %rd34, %rd34, 2;
    mov.u64 %rd33, s_ks; add.u64 %rd33, %rd33, %rd34;
    ld.shared.v2.f32 {%ft0, %ft1}, [%rd33 +  0];
    ld.shared.v2.f32 {%ft2, %ft3}, [%rd33 + 32];
    mul.rn.f32 %fp0, %fp0, %ft0; mul.rn.f32 %fp1, %fp1, %ft1;
    mul.rn.f32 %fp2, %fp2, %ft2; mul.rn.f32 %fp3, %fp3, %ft3;
    shl.b32 %r37, %r4, 1; add.u32 %r37, %r36, %r37;
    mov.f32 %ft7, 0fF149F2CA;
    setp.lt.u32 %p5, %r37, %r50; selp.f32 %fp0, %fp0, %ft7, %p5;
    add.u32 %r38, %r37, 1; setp.lt.u32 %p6, %r38, %r50; selp.f32 %fp1, %fp1, %ft7, %p6;
    add.u32 %r39, %r37, 8; setp.lt.u32 %p7, %r39, %r50; selp.f32 %fp2, %fp2, %ft7, %p7;
    add.u32 %r40, %r37, 9; setp.lt.u32 %p8, %r40, %r50; selp.f32 %fp3, %fp3, %ft7, %p8;

    max.f32 %ft0, %fp0, %fp1; max.f32 %ft1, %fp2, %fp3; max.f32 %ft0, %ft0, %ft1;
    shfl.sync.bfly.b32 %ft1, %ft0, 2, 0x1f, 0xffffffff; max.f32 %ft0, %ft0, %ft1;
    shfl.sync.bfly.b32 %ft1, %ft0, 1, 0x1f, 0xffffffff; max.f32 %ft0, %ft0, %ft1;
    max.f32 %ft2, %fm, %ft0;
    sub.rn.f32 %fa, %fm, %ft2; mul.rn.f32 %fa, %fa, 0f3FB8AA3B; ex2.approx.f32 %fa, %fa;
    setp.le.f32 %p9, %ft2, 0fEF9A209B; selp.f32 %fa, 1.0, %fa, %p9;
    mov.f32 %fm, %ft2;

    sub.rn.f32 %fp0, %fp0, %fm; mul.rn.f32 %fp0, %fp0, 0f3FB8AA3B; ex2.approx.f32 %fp0, %fp0; selp.f32 %fp0, %fp0, 0.0, %p5;
    sub.rn.f32 %fp1, %fp1, %fm; mul.rn.f32 %fp1, %fp1, 0f3FB8AA3B; ex2.approx.f32 %fp1, %fp1; selp.f32 %fp1, %fp1, 0.0, %p6;
    sub.rn.f32 %fp2, %fp2, %fm; mul.rn.f32 %fp2, %fp2, 0f3FB8AA3B; ex2.approx.f32 %fp2, %fp2; selp.f32 %fp2, %fp2, 0.0, %p7;
    sub.rn.f32 %fp3, %fp3, %fm; mul.rn.f32 %fp3, %fp3, 0f3FB8AA3B; ex2.approx.f32 %fp3, %fp3; selp.f32 %fp3, %fp3, 0.0, %p8;

    add.rn.f32 %ft0, %fp0, %fp1; add.rn.f32 %ft1, %fp2, %fp3; add.rn.f32 %ft0, %ft0, %ft1;
    shfl.sync.bfly.b32 %ft1, %ft0, 2, 0x1f, 0xffffffff; add.rn.f32 %ft0, %ft0, %ft1;
    shfl.sync.bfly.b32 %ft1, %ft0, 1, 0x1f, 0xffffffff; add.rn.f32 %ft0, %ft0, %ft1;
    fma.rn.f32 %fl, %fl, %fa, %ft0;

    mov.u64 %rd33, s_vs; add.u64 %rd33, %rd33, %rd34;
    ld.shared.v2.f32 {%ft0, %ft1}, [%rd33 +  0];
    ld.shared.v2.f32 {%ft2, %ft3}, [%rd33 + 32];
    mul.rn.f32 %ft0, %ft0, 0f42800000; mul.rn.f32 %ft1, %ft1, 0f42800000;
    mul.rn.f32 %ft2, %ft2, 0f42800000; mul.rn.f32 %ft3, %ft3, 0f42800000;
    mul.rn.f32 %fp0, %fp0, %ft0; mul.rn.f32 %fp1, %fp1, %ft1;
    mul.rn.f32 %fp2, %fp2, %ft2; mul.rn.f32 %fp3, %fp3, %ft3;
    cvt.rn.f16x2.f32 %pb0, %fp1, %fp0;
    cvt.rn.f16x2.f32 %pb1, %fp3, %fp2;

    shfl.sync.idx.b32 %ft4, %fa, %r34, 0x1f, 0xffffffff;
    shfl.sync.idx.b32 %ft5, %fa, %r35, 0x1f, 0xffffffff;
    mul.rn.f32 %fo0,  %fo0,  %ft4; mul.rn.f32 %fo1,  %fo1,  %ft5; mul.rn.f32 %fo2,  %fo2,  %ft4; mul.rn.f32 %fo3,  %fo3,  %ft5;
    mul.rn.f32 %fo4,  %fo4,  %ft4; mul.rn.f32 %fo5,  %fo5,  %ft5; mul.rn.f32 %fo6,  %fo6,  %ft4; mul.rn.f32 %fo7,  %fo7,  %ft5;
    mul.rn.f32 %fo8,  %fo8,  %ft4; mul.rn.f32 %fo9,  %fo9,  %ft5; mul.rn.f32 %fo10, %fo10, %ft4; mul.rn.f32 %fo11, %fo11, %ft5;
    mul.rn.f32 %fo12, %fo12, %ft4; mul.rn.f32 %fo13, %fo13, %ft5; mul.rn.f32 %fo14, %fo14, %ft4; mul.rn.f32 %fo15, %fo15, %ft5;

    ld.shared.b16 %h0, [%rd32 +    0]; ld.shared.b16 %h1, [%rd32 +  528]; mov.b32 %ra0, {%h0, %h1};
    ld.shared.b16 %h2, [%rd32 +   16]; ld.shared.b16 %h3, [%rd32 +  544]; mov.b32 %ra1, {%h2, %h3};
    ld.shared.b16 %h4, [%rd32 + 4224]; ld.shared.b16 %h5, [%rd32 + 4752]; mov.b32 %ra2, {%h4, %h5};
    ld.shared.b16 %h6, [%rd32 + 4240]; ld.shared.b16 %h7, [%rd32 + 4768]; mov.b32 %ra3, {%h6, %h7};
    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%fo0,%fo1,%fo2,%fo3}, {%ra0,%ra1,%ra2,%ra3}, {%pb0,%pb1}, {%fo0,%fo1,%fo2,%fo3};

    ld.shared.b16 %h0, [%rd32 +   32]; ld.shared.b16 %h1, [%rd32 +  560]; mov.b32 %ra0, {%h0, %h1};
    ld.shared.b16 %h2, [%rd32 +   48]; ld.shared.b16 %h3, [%rd32 +  576]; mov.b32 %ra1, {%h2, %h3};
    ld.shared.b16 %h4, [%rd32 + 4256]; ld.shared.b16 %h5, [%rd32 + 4784]; mov.b32 %ra2, {%h4, %h5};
    ld.shared.b16 %h6, [%rd32 + 4272]; ld.shared.b16 %h7, [%rd32 + 4800]; mov.b32 %ra3, {%h6, %h7};
    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%fo4,%fo5,%fo6,%fo7}, {%ra0,%ra1,%ra2,%ra3}, {%pb0,%pb1}, {%fo4,%fo5,%fo6,%fo7};

    ld.shared.b16 %h0, [%rd32 +   64]; ld.shared.b16 %h1, [%rd32 +  592]; mov.b32 %ra0, {%h0, %h1};
    ld.shared.b16 %h2, [%rd32 +   80]; ld.shared.b16 %h3, [%rd32 +  608]; mov.b32 %ra1, {%h2, %h3};
    ld.shared.b16 %h4, [%rd32 + 4288]; ld.shared.b16 %h5, [%rd32 + 4816]; mov.b32 %ra2, {%h4, %h5};
    ld.shared.b16 %h6, [%rd32 + 4304]; ld.shared.b16 %h7, [%rd32 + 4832]; mov.b32 %ra3, {%h6, %h7};
    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%fo8,%fo9,%fo10,%fo11}, {%ra0,%ra1,%ra2,%ra3}, {%pb0,%pb1}, {%fo8,%fo9,%fo10,%fo11};

    ld.shared.b16 %h0, [%rd32 +   96]; ld.shared.b16 %h1, [%rd32 +  624]; mov.b32 %ra0, {%h0, %h1};
    ld.shared.b16 %h2, [%rd32 +  112]; ld.shared.b16 %h3, [%rd32 +  640]; mov.b32 %ra1, {%h2, %h3};
    ld.shared.b16 %h4, [%rd32 + 4320]; ld.shared.b16 %h5, [%rd32 + 4848]; mov.b32 %ra2, {%h4, %h5};
    ld.shared.b16 %h6, [%rd32 + 4336]; ld.shared.b16 %h7, [%rd32 + 4864]; mov.b32 %ra3, {%h6, %h7};
    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%fo12,%fo13,%fo14,%fo15}, {%ra0,%ra1,%ra2,%ra3}, {%pb0,%pb1}, {%fo12,%fo13,%fo14,%fo15};

    @!%p3 bra L_TQS8_STORE;
    bar.sync 0;
    mov.u32 %r36, %r46;
    xor.b32 %r45, %r45, 1;
    bra L_TQS8_LOOP;

L_TQS8_STORE:
    mul.rn.f32 %fo0, %fo0, 0f3C800000; mul.rn.f32 %fo1, %fo1, 0f3C800000;
    mul.rn.f32 %fo2, %fo2, 0f3C800000; mul.rn.f32 %fo3, %fo3, 0f3C800000;
    mul.rn.f32 %fo4, %fo4, 0f3C800000; mul.rn.f32 %fo5, %fo5, 0f3C800000;
    mul.rn.f32 %fo6, %fo6, 0f3C800000; mul.rn.f32 %fo7, %fo7, 0f3C800000;
    mul.rn.f32 %fo8, %fo8, 0f3C800000; mul.rn.f32 %fo9, %fo9, 0f3C800000;
    mul.rn.f32 %fo10, %fo10, 0f3C800000; mul.rn.f32 %fo11, %fo11, 0f3C800000;
    mul.rn.f32 %fo12, %fo12, 0f3C800000; mul.rn.f32 %fo13, %fo13, 0f3C800000;
    mul.rn.f32 %fo14, %fo14, 0f3C800000; mul.rn.f32 %fo15, %fo15, 0f3C800000;
    // Write unnormalized O[8, 256] into part_o[(local_m*16 + q_h)*num_splits + split, d]
    shl.b32 %r37, %r5, 3; shl.b32 %r38, %r4, 1; add.u32 %r37, %r37, %r38; // qhe = kv_h*8 + tid_g*2
    shl.b32 %r38, %r6, 4; add.u32 %r38, %r38, %r37;                       // head_idx_e = local_m*16 + qhe
    mul.lo.u32 %r39, %r38, %r51; add.u32 %r39, %r39, %r48;                // slot_e
    cvt.u64.u32 %rd33, %r39; shl.b64 %rd33, %rd33, 10;                    // slot_e * 1024
    shl.b32 %r40, %r1, 6; add.u32 %r40, %r40, %r3;                        // d0 = w*64 + gid
    cvt.u64.u32 %rd34, %r40; shl.b64 %rd34, %rd34, 2;                     // d0 * 4
    add.u64 %rd33, %rd33, %rd34; add.u64 %rd33, %rd8, %rd33;              // &part_o[slot_e, d0]
    cvt.u64.u32 %rd35, %r51; shl.b64 %rd35, %rd35, 10;                    // num_splits * 1024
    add.u64 %rd34, %rd33, %rd35;                                          // &part_o[slot_o, d0]

    st.global.f32 [%rd33 +   0], %fo0;  st.global.f32 [%rd34 +   0], %fo1;
    st.global.f32 [%rd33 +  32], %fo2;  st.global.f32 [%rd34 +  32], %fo3;
    st.global.f32 [%rd33 +  64], %fo4;  st.global.f32 [%rd34 +  64], %fo5;
    st.global.f32 [%rd33 +  96], %fo6;  st.global.f32 [%rd34 +  96], %fo7;
    st.global.f32 [%rd33 + 128], %fo8;  st.global.f32 [%rd34 + 128], %fo9;
    st.global.f32 [%rd33 + 160], %fo10; st.global.f32 [%rd34 + 160], %fo11;
    st.global.f32 [%rd33 + 192], %fo12; st.global.f32 [%rd34 + 192], %fo13;
    st.global.f32 [%rd33 + 224], %fo14; st.global.f32 [%rd34 + 224], %fo15;

L_TQS8_EMPTY:
    // Warp 0, tid_g == 0 (8 threads: gid = 0..7) writes (m, l) for q_h = kv_h*8 + gid
    setp.eq.u32 %p4, %r1, 0;
    setp.eq.u32 %p5, %r4, 0;
    and.pred %p4, %p4, %p5;
    @!%p4 bra L_TQS8_EXIT;
    shl.b32 %r37, %r5, 3; add.u32 %r37, %r37, %r3;                        // q_h = kv_h*8 + gid
    shl.b32 %r38, %r6, 4; add.u32 %r38, %r38, %r37;                       // head_idx = local_m*16 + q_h
    mul.lo.u32 %r39, %r38, %r51; add.u32 %r39, %r39, %r48;                // slot_h
    cvt.u64.u32 %rd33, %r39; shl.b64 %rd33, %rd33, 3; add.u64 %rd33, %rd1, %rd33;
    st.global.f32 [%rd33 + 0], %fm;
    st.global.f32 [%rd33 + 4], %fl;
L_TQS8_EXIT:
    // @PDL_LAUNCH
    ret;
}



// ============================================================================
// Wave S3-B1: q4_conv1d_silu_batched_pdl_f32
//   PDL-enabled batched M=1 causal conv1d + SiLU (preload immutable p_w_bf16
//   before @PDL_WAIT, early @PDL_LAUNCH before state stores, explicit .rn).
//   Grid: (ceil(C/128), B, 1), Block: (128, 1, 1).
// ============================================================================
.visible .entry q4_conv1d_silu_batched_pdl_f32(
    .param .u64 p_in,
    .param .u64 p_states_base,
    .param .u64 p_w_bf16,
    .param .u64 p_out,
    .param .u64 p_slot_ids,
    .param .u32 p_C,
    .param .u64 p_slot_stride_bytes
)
{
    .reg .pred %p0;
    .reg .u32 %r<10>;
    .reg .u64 %rd<16>;
    .reg .f32 %f<16>;

    ld.param.u64 %rd0,  [p_in];
    ld.param.u64 %rd1,  [p_states_base];
    ld.param.u64 %rd2,  [p_w_bf16];
    ld.param.u64 %rd3,  [p_out];
    ld.param.u64 %rd12, [p_slot_ids];
    ld.param.u32 %r1,   [p_C];
    ld.param.u64 %rd13, [p_slot_stride_bytes];

    mov.u32 %r2, %ctaid.x; shl.b32 %r2, %r2, 7; mov.u32 %r3, %tid.x; add.u32 %r2, %r2, %r3;
    setp.lt.u32 %p0, %r2, %r1;

    // Preload immutable 4 BF16 conv weights BEFORE @PDL_WAIT (predicated for in-bounds channels)
    cvt.u64.u32 %rd4, %r2;
    shl.b64 %rd5, %rd4, 3; add.u64 %rd5, %rd2, %rd5;
    mov.u32 %r4, 0; mov.u32 %r5, 0;
    @%p0 ld.global.nc.v2.u32 {%r4, %r5}, [%rd5];
    shl.b32 %r6, %r4, 16;         mov.b32 %f0, %r6;
    and.b32 %r6, %r4, 0xFFFF0000; mov.b32 %f1, %r6;
    shl.b32 %r6, %r5, 16;         mov.b32 %f2, %r6;
    and.b32 %r6, %r5, 0xFFFF0000; mov.b32 %f3, %r6;

    // @PDL_WAIT
    @!%p0 bra L_CVBP_EXIT;
    mov.u32 %r7, %ctaid.y;
    cvt.u64.u32 %rd14, %r7; shl.b64 %rd14, %rd14, 2; add.u64 %rd14, %rd12, %rd14;
    ld.global.u32 %r8, [%rd14];
    cvt.u64.u32 %rd15, %r8; mul.lo.u64 %rd15, %rd15, %rd13;
    add.u64 %rd1, %rd1, %rd15;

    cvt.u64.u32 %rd6, %r1; shl.b64 %rd6, %rd6, 2;
    shl.b64 %rd7, %rd4, 2;
    add.u64 %rd8,  %rd1, %rd7; ld.global.f32 %f4, [%rd8];
    add.u64 %rd9,  %rd8, %rd6; ld.global.f32 %f5, [%rd9];
    add.u64 %rd10, %rd9, %rd6; ld.global.f32 %f6, [%rd10];

    cvt.u64.u32 %rd14, %r7; mul.lo.u64 %rd14, %rd14, %rd6; add.u64 %rd14, %rd14, %rd7;
    add.u64 %rd11, %rd0, %rd14; ld.global.f32 %f7, [%rd11];
    mul.rn.f32 %f8, %f4, %f0;
    fma.rn.f32 %f8, %f5, %f1, %f8;
    fma.rn.f32 %f8, %f6, %f2, %f8;
    fma.rn.f32 %f8, %f7, %f3, %f8;
    mul.rn.f32 %f9, %f8, 0fBFB8AA3B; ex2.approx.f32 %f10, %f9; add.rn.f32 %f10, %f10, 1.0; rcp.approx.f32 %f11, %f10;
    mul.rn.f32 %f8, %f8, %f11;
    add.u64 %rd11, %rd3, %rd14; st.global.f32 [%rd11], %f8;

    // @PDL_LAUNCH
    st.global.f32 [%rd8],  %f5;
    st.global.f32 [%rd9],  %f6;
    st.global.f32 [%rd10], %f7;
    ret;

L_CVBP_EXIT:
    // @PDL_LAUNCH
    ret;
}

// ============================================================================
// Wave S3-B1: q38_gdn_step_batched_pdl_f32
//   PDL-enabled batched M=1 Gated DeltaNet recurrent step (preloads immutable
//   A_log=p_w0 and dt_bias=p_w1 before @PDL_WAIT, merged Q/K norm barrier +
//   split s_red2 -> 3 CTA barriers instead of 5, early @PDL_LAUNCH before 32
//   state stores, explicit .rn, coherent ld.global). Grid: (nv, 4, B), Block: 128.
// ============================================================================
.visible .entry q38_gdn_step_batched_pdl_f32(
    .param .u64 p_qkv,
    .param .u64 p_a,
    .param .u64 p_b,
    .param .u64 p_w0,
    .param .u64 p_w1,
    .param .u64 p_states_base,
    .param .u64 p_out,
    .param .u64 p_slot_ids,
    .param .u32 p_nk,
    .param .u32 p_nv,
    .param .u64 p_slot_stride_bytes
)
{
    .shared .align 16 .f32 s_q[128];
    .shared .align 16 .f32 s_k[128];
    .shared .align 16 .f32 s_v[32];
    .shared .align 16 .f32 s_red[128];
    .shared .align 16 .f32 s_red2[128];
    .shared .align 16 .f32 s_wsum[8];
    .shared .align 16 .f32 s_meta[4];

    .reg .pred %p<6>;
    .reg .u32 %r<28>;
    .reg .u64 %rd<22>;
    .reg .f32 %f<18>;
    .reg .f32 %fs<32>;

    ld.param.u64 %rd0,  [p_qkv];
    ld.param.u64 %rd1,  [p_a];
    ld.param.u64 %rd2,  [p_b];
    ld.param.u64 %rd3,  [p_w0];
    ld.param.u64 %rd4,  [p_w1];
    ld.param.u64 %rd5,  [p_states_base];
    ld.param.u64 %rd6,  [p_out];
    ld.param.u64 %rd18, [p_slot_ids];
    ld.param.u32 %r19,  [p_nk];
    ld.param.u32 %r20,  [p_nv];
    ld.param.u64 %rd19, [p_slot_stride_bytes];

    mov.u32 %r1, %ctaid.x;
    div.u32 %r21, %r20, %r19;
    div.u32 %r2,  %r1,  %r21;
    shl.b32 %r22, %r19, 8;
    shl.b32 %r23, %r20, 7;
    add.u32 %r24, %r22, %r23;
    shl.b32 %r25, %r19, 9;
    cvt.u64.u32 %rd16, %r25;

    mov.u32 %r3, %ctaid.y;
    mov.u32 %r4, %tid.x;
    shr.u32 %r5, %r4, 5;
    and.b32 %r6, %r4, 31;
    shl.b32 %r7, %r3, 5; add.u32 %r7, %r7, %r6;
    shl.b32 %r8, %r5, 5;

    // Preload immutable A_log (p_w0) and dt_bias (p_w1) BEFORE @PDL_WAIT
    cvt.u64.u32 %rd7, %r1; shl.b64 %rd7, %rd7, 1;
    add.u64 %rd8, %rd3, %rd7; ld.global.nc.u16 %r9,  [%rd8]; shl.b32 %r9,  %r9,  16; mov.b32 %f12, %r9;
    add.u64 %rd8, %rd4, %rd7; ld.global.nc.u16 %r10, [%rd8]; shl.b32 %r10, %r10, 16; mov.b32 %f13, %r10;
    mul.rn.f32 %f12, %f12, 0f3FB8AA3B; ex2.approx.f32 %f12, %f12; neg.f32 %f12, %f12;

    // @PDL_WAIT
    mov.u32 %r13, %ctaid.z;
    cvt.u64.u32 %rd20, %r13; shl.b64 %rd20, %rd20, 2; add.u64 %rd20, %rd18, %rd20;
    ld.global.u32 %r26, [%rd20];
    cvt.u64.u32 %rd21, %r26; mul.lo.u64 %rd21, %rd21, %rd19;
    add.u64 %rd5, %rd5, %rd21;

    shl.b32 %r11, %r1, 14; shl.b32 %r12, %r8, 7; add.u32 %r11, %r11, %r12; add.u32 %r11, %r11, %r7;
    cvt.u64.u32 %rd9, %r11; shl.b64 %rd9, %rd9, 2; add.u64 %rd9, %rd5, %rd9;

    ld.global.f32 %fs0, [%rd9 +     0]; ld.global.f32 %fs1, [%rd9 +   512];
    ld.global.f32 %fs2, [%rd9 +  1024]; ld.global.f32 %fs3, [%rd9 +  1536];
    ld.global.f32 %fs4, [%rd9 +  2048]; ld.global.f32 %fs5, [%rd9 +  2560];
    ld.global.f32 %fs6, [%rd9 +  3072]; ld.global.f32 %fs7, [%rd9 +  3584];
    ld.global.f32 %fs8, [%rd9 +  4096]; ld.global.f32 %fs9, [%rd9 +  4608];
    ld.global.f32 %fs10, [%rd9 +  5120]; ld.global.f32 %fs11, [%rd9 +  5632];
    ld.global.f32 %fs12, [%rd9 +  6144]; ld.global.f32 %fs13, [%rd9 +  6656];
    ld.global.f32 %fs14, [%rd9 +  7168]; ld.global.f32 %fs15, [%rd9 +  7680];
    ld.global.f32 %fs16, [%rd9 +  8192]; ld.global.f32 %fs17, [%rd9 +  8704];
    ld.global.f32 %fs18, [%rd9 +  9216]; ld.global.f32 %fs19, [%rd9 +  9728];
    ld.global.f32 %fs20, [%rd9 + 10240]; ld.global.f32 %fs21, [%rd9 + 10752];
    ld.global.f32 %fs22, [%rd9 + 11264]; ld.global.f32 %fs23, [%rd9 + 11776];
    ld.global.f32 %fs24, [%rd9 + 12288]; ld.global.f32 %fs25, [%rd9 + 12800];
    ld.global.f32 %fs26, [%rd9 + 13312]; ld.global.f32 %fs27, [%rd9 + 13824];
    ld.global.f32 %fs28, [%rd9 + 14336]; ld.global.f32 %fs29, [%rd9 + 14848];
    ld.global.f32 %fs30, [%rd9 + 15360]; ld.global.f32 %fs31, [%rd9 + 15872];

    mul.lo.u32 %r14, %r13, %r24;
    shl.b32 %r15, %r2, 7; add.u32 %r15, %r14, %r15; add.u32 %r15, %r15, %r4;
    cvt.u64.u32 %rd10, %r15; shl.b64 %rd10, %rd10, 2; add.u64 %rd10, %rd0, %rd10;
    ld.global.f32 %f0, [%rd10];
    add.u64 %rd17, %rd10, %rd16;
    ld.global.f32 %f1, [%rd17];

    // Merged Q + K L2-norm warp reduction + V/meta load under ONE CTA barrier
    mul.rn.f32 %f2, %f0, %f0;
    shfl.sync.bfly.b32 %f3, %f2, 16, 0x1f, 0xffffffff; add.rn.f32 %f2, %f2, %f3;
    shfl.sync.bfly.b32 %f3, %f2,  8, 0x1f, 0xffffffff; add.rn.f32 %f2, %f2, %f3;
    shfl.sync.bfly.b32 %f3, %f2,  4, 0x1f, 0xffffffff; add.rn.f32 %f2, %f2, %f3;
    shfl.sync.bfly.b32 %f3, %f2,  2, 0x1f, 0xffffffff; add.rn.f32 %f2, %f2, %f3;
    shfl.sync.bfly.b32 %f3, %f2,  1, 0x1f, 0xffffffff; add.rn.f32 %f2, %f2, %f3;

    mul.rn.f32 %f16, %f1, %f1;
    shfl.sync.bfly.b32 %f17, %f16, 16, 0x1f, 0xffffffff; add.rn.f32 %f16, %f16, %f17;
    shfl.sync.bfly.b32 %f17, %f16,  8, 0x1f, 0xffffffff; add.rn.f32 %f16, %f16, %f17;
    shfl.sync.bfly.b32 %f17, %f16,  4, 0x1f, 0xffffffff; add.rn.f32 %f16, %f16, %f17;
    shfl.sync.bfly.b32 %f17, %f16,  2, 0x1f, 0xffffffff; add.rn.f32 %f16, %f16, %f17;
    shfl.sync.bfly.b32 %f17, %f16,  1, 0x1f, 0xffffffff; add.rn.f32 %f16, %f16, %f17;

    setp.eq.u32 %p1, %r6, 0;
    mov.u64 %rd11, s_wsum; cvt.u64.u32 %rd12, %r5; shl.b64 %rd12, %rd12, 2; add.u64 %rd11, %rd11, %rd12;
    @%p1 st.shared.f32 [%rd11 +  0], %f2;
    @%p1 st.shared.f32 [%rd11 + 16], %f16;

    setp.eq.u32 %p2, %r5, 0;
    @!%p2 bra L_Q38GBP_META_DONE;
    add.u32 %r16, %r14, %r22;
    shl.b32 %r17, %r1, 7; add.u32 %r16, %r16, %r17; add.u32 %r16, %r16, %r7;
    cvt.u64.u32 %rd13, %r16; shl.b64 %rd13, %rd13, 2; add.u64 %rd13, %rd0, %rd13;
    ld.global.f32 %f6, [%rd13];
    mov.u64 %rd14, s_v; cvt.u64.u32 %rd15, %r6; shl.b64 %rd15, %rd15, 2; add.u64 %rd14, %rd14, %rd15;
    st.shared.f32 [%rd14], %f6;

    setp.ne.u32 %p3, %r6, 0;
    @%p3 bra L_Q38GBP_META_DONE;
    mad.lo.u32 %r18, %r13, %r20, %r1;
    cvt.u64.u32 %rd13, %r18; shl.b64 %rd13, %rd13, 2;
    add.u64 %rd14, %rd1, %rd13; ld.global.f32 %f6, [%rd14];
    add.u64 %rd14, %rd2, %rd13; ld.global.f32 %f7, [%rd14];
    mul.rn.f32 %f8, %f7, 0fBFB8AA3B; ex2.approx.f32 %f8, %f8; add.rn.f32 %f8, %f8, 1.0; rcp.approx.f32 %f8, %f8;
    add.rn.f32 %f9, %f6, %f13;
    setp.gt.f32 %p4, %f9, 20.0;
    @%p4 bra L_Q38GBP_SP_DONE;
    mul.rn.f32 %f10, %f9, 0f3FB8AA3B; ex2.approx.f32 %f10, %f10; add.rn.f32 %f10, %f10, 1.0;
    lg2.approx.f32 %f10, %f10; mul.rn.f32 %f9, %f10, 0f3F317218;
L_Q38GBP_SP_DONE:
    mul.rn.f32 %f9, %f12, %f9; mul.rn.f32 %f9, %f9, 0f3FB8AA3B; ex2.approx.f32 %f9, %f9;
    st.shared.f32 [s_meta],     %f9;
    st.shared.f32 [s_meta + 4], %f8;
L_Q38GBP_META_DONE:
    bar.sync 0;

    // Normalize Q and K in registers and store into s_q / s_k
    ld.shared.f32 %f2, [s_wsum +  0]; ld.shared.f32 %f3, [s_wsum +  4];
    ld.shared.f32 %f4, [s_wsum +  8]; ld.shared.f32 %f5, [s_wsum + 12];
    add.rn.f32 %f2, %f2, %f3; add.rn.f32 %f4, %f4, %f5; add.rn.f32 %f2, %f2, %f4;
    add.rn.f32 %f2, %f2, 0f358637BD; rsqrt.approx.f32 %f2, %f2; mul.rn.f32 %f2, %f2, 0f3DB504F3;
    mul.rn.f32 %f0, %f0, %f2;
    mov.u64 %rd11, s_q; cvt.u64.u32 %rd12, %r4; shl.b64 %rd12, %rd12, 2; add.u64 %rd11, %rd11, %rd12;
    st.shared.f32 [%rd11], %f0;

    ld.shared.f32 %f2, [s_wsum + 16]; ld.shared.f32 %f3, [s_wsum + 20];
    ld.shared.f32 %f4, [s_wsum + 24]; ld.shared.f32 %f5, [s_wsum + 28];
    add.rn.f32 %f2, %f2, %f3; add.rn.f32 %f4, %f4, %f5; add.rn.f32 %f2, %f2, %f4;
    add.rn.f32 %f2, %f2, 0f358637BD; rsqrt.approx.f32 %f2, %f2; mul.rn.f32 %f1, %f1, %f2;
    mov.u64 %rd11, s_k; add.u64 %rd11, %rd11, %rd12;
    st.shared.f32 [%rd11], %f1;
    bar.sync 0;

    ld.shared.f32 %f14, [s_meta];
    ld.shared.f32 %f15, [s_meta + 4];
    mov.u64 %rd11, s_k; cvt.u64.u32 %rd12, %r8; shl.b64 %rd12, %rd12, 2; add.u64 %rd11, %rd11, %rd12;
    mov.f32 %f0, 0.0;
    mul.rn.f32 %fs0, %fs0, %f14; ld.shared.f32 %f1, [%rd11 +   0]; fma.rn.f32 %f0, %fs0, %f1, %f0;
    mul.rn.f32 %fs1, %fs1, %f14; ld.shared.f32 %f1, [%rd11 +   4]; fma.rn.f32 %f0, %fs1, %f1, %f0;
    mul.rn.f32 %fs2, %fs2, %f14; ld.shared.f32 %f1, [%rd11 +   8]; fma.rn.f32 %f0, %fs2, %f1, %f0;
    mul.rn.f32 %fs3, %fs3, %f14; ld.shared.f32 %f1, [%rd11 +  12]; fma.rn.f32 %f0, %fs3, %f1, %f0;
    mul.rn.f32 %fs4, %fs4, %f14; ld.shared.f32 %f1, [%rd11 +  16]; fma.rn.f32 %f0, %fs4, %f1, %f0;
    mul.rn.f32 %fs5, %fs5, %f14; ld.shared.f32 %f1, [%rd11 +  20]; fma.rn.f32 %f0, %fs5, %f1, %f0;
    mul.rn.f32 %fs6, %fs6, %f14; ld.shared.f32 %f1, [%rd11 +  24]; fma.rn.f32 %f0, %fs6, %f1, %f0;
    mul.rn.f32 %fs7, %fs7, %f14; ld.shared.f32 %f1, [%rd11 +  28]; fma.rn.f32 %f0, %fs7, %f1, %f0;
    mul.rn.f32 %fs8, %fs8, %f14; ld.shared.f32 %f1, [%rd11 +  32]; fma.rn.f32 %f0, %fs8, %f1, %f0;
    mul.rn.f32 %fs9, %fs9, %f14; ld.shared.f32 %f1, [%rd11 +  36]; fma.rn.f32 %f0, %fs9, %f1, %f0;
    mul.rn.f32 %fs10, %fs10, %f14; ld.shared.f32 %f1, [%rd11 +  40]; fma.rn.f32 %f0, %fs10, %f1, %f0;
    mul.rn.f32 %fs11, %fs11, %f14; ld.shared.f32 %f1, [%rd11 +  44]; fma.rn.f32 %f0, %fs11, %f1, %f0;
    mul.rn.f32 %fs12, %fs12, %f14; ld.shared.f32 %f1, [%rd11 +  48]; fma.rn.f32 %f0, %fs12, %f1, %f0;
    mul.rn.f32 %fs13, %fs13, %f14; ld.shared.f32 %f1, [%rd11 +  52]; fma.rn.f32 %f0, %fs13, %f1, %f0;
    mul.rn.f32 %fs14, %fs14, %f14; ld.shared.f32 %f1, [%rd11 +  56]; fma.rn.f32 %f0, %fs14, %f1, %f0;
    mul.rn.f32 %fs15, %fs15, %f14; ld.shared.f32 %f1, [%rd11 +  60]; fma.rn.f32 %f0, %fs15, %f1, %f0;
    mul.rn.f32 %fs16, %fs16, %f14; ld.shared.f32 %f1, [%rd11 +  64]; fma.rn.f32 %f0, %fs16, %f1, %f0;
    mul.rn.f32 %fs17, %fs17, %f14; ld.shared.f32 %f1, [%rd11 +  68]; fma.rn.f32 %f0, %fs17, %f1, %f0;
    mul.rn.f32 %fs18, %fs18, %f14; ld.shared.f32 %f1, [%rd11 +  72]; fma.rn.f32 %f0, %fs18, %f1, %f0;
    mul.rn.f32 %fs19, %fs19, %f14; ld.shared.f32 %f1, [%rd11 +  76]; fma.rn.f32 %f0, %fs19, %f1, %f0;
    mul.rn.f32 %fs20, %fs20, %f14; ld.shared.f32 %f1, [%rd11 +  80]; fma.rn.f32 %f0, %fs20, %f1, %f0;
    mul.rn.f32 %fs21, %fs21, %f14; ld.shared.f32 %f1, [%rd11 +  84]; fma.rn.f32 %f0, %fs21, %f1, %f0;
    mul.rn.f32 %fs22, %fs22, %f14; ld.shared.f32 %f1, [%rd11 +  88]; fma.rn.f32 %f0, %fs22, %f1, %f0;
    mul.rn.f32 %fs23, %fs23, %f14; ld.shared.f32 %f1, [%rd11 +  92]; fma.rn.f32 %f0, %fs23, %f1, %f0;
    mul.rn.f32 %fs24, %fs24, %f14; ld.shared.f32 %f1, [%rd11 +  96]; fma.rn.f32 %f0, %fs24, %f1, %f0;
    mul.rn.f32 %fs25, %fs25, %f14; ld.shared.f32 %f1, [%rd11 + 100]; fma.rn.f32 %f0, %fs25, %f1, %f0;
    mul.rn.f32 %fs26, %fs26, %f14; ld.shared.f32 %f1, [%rd11 + 104]; fma.rn.f32 %f0, %fs26, %f1, %f0;
    mul.rn.f32 %fs27, %fs27, %f14; ld.shared.f32 %f1, [%rd11 + 108]; fma.rn.f32 %f0, %fs27, %f1, %f0;
    mul.rn.f32 %fs28, %fs28, %f14; ld.shared.f32 %f1, [%rd11 + 112]; fma.rn.f32 %f0, %fs28, %f1, %f0;
    mul.rn.f32 %fs29, %fs29, %f14; ld.shared.f32 %f1, [%rd11 + 116]; fma.rn.f32 %f0, %fs29, %f1, %f0;
    mul.rn.f32 %fs30, %fs30, %f14; ld.shared.f32 %f1, [%rd11 + 120]; fma.rn.f32 %f0, %fs30, %f1, %f0;
    mul.rn.f32 %fs31, %fs31, %f14; ld.shared.f32 %f1, [%rd11 + 124]; fma.rn.f32 %f0, %fs31, %f1, %f0;

    mov.u64 %rd13, s_red; cvt.u64.u32 %rd14, %r4; shl.b64 %rd14, %rd14, 2; add.u64 %rd13, %rd13, %rd14;
    st.shared.f32 [%rd13], %f0;
    bar.sync 0;
    mov.u64 %rd13, s_red; cvt.u64.u32 %rd14, %r6; shl.b64 %rd14, %rd14, 2; add.u64 %rd13, %rd13, %rd14;
    ld.shared.f32 %f2, [%rd13 +   0]; ld.shared.f32 %f3, [%rd13 + 128];
    ld.shared.f32 %f4, [%rd13 + 256]; ld.shared.f32 %f5, [%rd13 + 384];
    add.rn.f32 %f2, %f2, %f3; add.rn.f32 %f4, %f4, %f5; add.rn.f32 %f2, %f2, %f4;

    mov.u64 %rd14, s_v; cvt.u64.u32 %rd15, %r6; shl.b64 %rd15, %rd15, 2; add.u64 %rd14, %rd14, %rd15;
    ld.shared.f32 %f6, [%rd14]; sub.rn.f32 %f6, %f6, %f2; mul.rn.f32 %f6, %f6, %f15;

    mov.u64 %rd14, s_q; cvt.u64.u32 %rd15, %r8; shl.b64 %rd15, %rd15, 2; add.u64 %rd14, %rd14, %rd15;
    mov.f32 %f0, 0.0;
    ld.shared.f32 %f1, [%rd11 +   0]; fma.rn.f32 %fs0, %f1, %f6, %fs0; ld.shared.f32 %f2, [%rd14 +   0]; fma.rn.f32 %f0, %fs0, %f2, %f0;
    ld.shared.f32 %f1, [%rd11 +   4]; fma.rn.f32 %fs1, %f1, %f6, %fs1; ld.shared.f32 %f2, [%rd14 +   4]; fma.rn.f32 %f0, %fs1, %f2, %f0;
    ld.shared.f32 %f1, [%rd11 +   8]; fma.rn.f32 %fs2, %f1, %f6, %fs2; ld.shared.f32 %f2, [%rd14 +   8]; fma.rn.f32 %f0, %fs2, %f2, %f0;
    ld.shared.f32 %f1, [%rd11 +  12]; fma.rn.f32 %fs3, %f1, %f6, %fs3; ld.shared.f32 %f2, [%rd14 +  12]; fma.rn.f32 %f0, %fs3, %f2, %f0;
    ld.shared.f32 %f1, [%rd11 +  16]; fma.rn.f32 %fs4, %f1, %f6, %fs4; ld.shared.f32 %f2, [%rd14 +  16]; fma.rn.f32 %f0, %fs4, %f2, %f0;
    ld.shared.f32 %f1, [%rd11 +  20]; fma.rn.f32 %fs5, %f1, %f6, %fs5; ld.shared.f32 %f2, [%rd14 +  20]; fma.rn.f32 %f0, %fs5, %f2, %f0;
    ld.shared.f32 %f1, [%rd11 +  24]; fma.rn.f32 %fs6, %f1, %f6, %fs6; ld.shared.f32 %f2, [%rd14 +  24]; fma.rn.f32 %f0, %fs6, %f2, %f0;
    ld.shared.f32 %f1, [%rd11 +  28]; fma.rn.f32 %fs7, %f1, %f6, %fs7; ld.shared.f32 %f2, [%rd14 +  28]; fma.rn.f32 %f0, %fs7, %f2, %f0;
    ld.shared.f32 %f1, [%rd11 +  32]; fma.rn.f32 %fs8, %f1, %f6, %fs8; ld.shared.f32 %f2, [%rd14 +  32]; fma.rn.f32 %f0, %fs8, %f2, %f0;
    ld.shared.f32 %f1, [%rd11 +  36]; fma.rn.f32 %fs9, %f1, %f6, %fs9; ld.shared.f32 %f2, [%rd14 +  36]; fma.rn.f32 %f0, %fs9, %f2, %f0;
    ld.shared.f32 %f1, [%rd11 +  40]; fma.rn.f32 %fs10, %f1, %f6, %fs10; ld.shared.f32 %f2, [%rd14 +  40]; fma.rn.f32 %f0, %fs10, %f2, %f0;
    ld.shared.f32 %f1, [%rd11 +  44]; fma.rn.f32 %fs11, %f1, %f6, %fs11; ld.shared.f32 %f2, [%rd14 +  44]; fma.rn.f32 %f0, %fs11, %f2, %f0;
    ld.shared.f32 %f1, [%rd11 +  48]; fma.rn.f32 %fs12, %f1, %f6, %fs12; ld.shared.f32 %f2, [%rd14 +  48]; fma.rn.f32 %f0, %fs12, %f2, %f0;
    ld.shared.f32 %f1, [%rd11 +  52]; fma.rn.f32 %fs13, %f1, %f6, %fs13; ld.shared.f32 %f2, [%rd14 +  52]; fma.rn.f32 %f0, %fs13, %f2, %f0;
    ld.shared.f32 %f1, [%rd11 +  56]; fma.rn.f32 %fs14, %f1, %f6, %fs14; ld.shared.f32 %f2, [%rd14 +  56]; fma.rn.f32 %f0, %fs14, %f2, %f0;
    ld.shared.f32 %f1, [%rd11 +  60]; fma.rn.f32 %fs15, %f1, %f6, %fs15; ld.shared.f32 %f2, [%rd14 +  60]; fma.rn.f32 %f0, %fs15, %f2, %f0;
    ld.shared.f32 %f1, [%rd11 +  64]; fma.rn.f32 %fs16, %f1, %f6, %fs16; ld.shared.f32 %f2, [%rd14 +  64]; fma.rn.f32 %f0, %fs16, %f2, %f0;
    ld.shared.f32 %f1, [%rd11 +  68]; fma.rn.f32 %fs17, %f1, %f6, %fs17; ld.shared.f32 %f2, [%rd14 +  68]; fma.rn.f32 %f0, %fs17, %f2, %f0;
    ld.shared.f32 %f1, [%rd11 +  72]; fma.rn.f32 %fs18, %f1, %f6, %fs18; ld.shared.f32 %f2, [%rd14 +  72]; fma.rn.f32 %f0, %fs18, %f2, %f0;
    ld.shared.f32 %f1, [%rd11 +  76]; fma.rn.f32 %fs19, %f1, %f6, %fs19; ld.shared.f32 %f2, [%rd14 +  76]; fma.rn.f32 %f0, %fs19, %f2, %f0;
    ld.shared.f32 %f1, [%rd11 +  80]; fma.rn.f32 %fs20, %f1, %f6, %fs20; ld.shared.f32 %f2, [%rd14 +  80]; fma.rn.f32 %f0, %fs20, %f2, %f0;
    ld.shared.f32 %f1, [%rd11 +  84]; fma.rn.f32 %fs21, %f1, %f6, %fs21; ld.shared.f32 %f2, [%rd14 +  84]; fma.rn.f32 %f0, %fs21, %f2, %f0;
    ld.shared.f32 %f1, [%rd11 +  88]; fma.rn.f32 %fs22, %f1, %f6, %fs22; ld.shared.f32 %f2, [%rd14 +  88]; fma.rn.f32 %f0, %fs22, %f2, %f0;
    ld.shared.f32 %f1, [%rd11 +  92]; fma.rn.f32 %fs23, %f1, %f6, %fs23; ld.shared.f32 %f2, [%rd14 +  92]; fma.rn.f32 %f0, %fs23, %f2, %f0;
    ld.shared.f32 %f1, [%rd11 +  96]; fma.rn.f32 %fs24, %f1, %f6, %fs24; ld.shared.f32 %f2, [%rd14 +  96]; fma.rn.f32 %f0, %fs24, %f2, %f0;
    ld.shared.f32 %f1, [%rd11 + 100]; fma.rn.f32 %fs25, %f1, %f6, %fs25; ld.shared.f32 %f2, [%rd14 + 100]; fma.rn.f32 %f0, %fs25, %f2, %f0;
    ld.shared.f32 %f1, [%rd11 + 104]; fma.rn.f32 %fs26, %f1, %f6, %fs26; ld.shared.f32 %f2, [%rd14 + 104]; fma.rn.f32 %f0, %fs26, %f2, %f0;
    ld.shared.f32 %f1, [%rd11 + 108]; fma.rn.f32 %fs27, %f1, %f6, %fs27; ld.shared.f32 %f2, [%rd14 + 108]; fma.rn.f32 %f0, %fs27, %f2, %f0;
    ld.shared.f32 %f1, [%rd11 + 112]; fma.rn.f32 %fs28, %f1, %f6, %fs28; ld.shared.f32 %f2, [%rd14 + 112]; fma.rn.f32 %f0, %fs28, %f2, %f0;
    ld.shared.f32 %f1, [%rd11 + 116]; fma.rn.f32 %fs29, %f1, %f6, %fs29; ld.shared.f32 %f2, [%rd14 + 116]; fma.rn.f32 %f0, %fs29, %f2, %f0;
    ld.shared.f32 %f1, [%rd11 + 120]; fma.rn.f32 %fs30, %f1, %f6, %fs30; ld.shared.f32 %f2, [%rd14 + 120]; fma.rn.f32 %f0, %fs30, %f2, %f0;
    ld.shared.f32 %f1, [%rd11 + 124]; fma.rn.f32 %fs31, %f1, %f6, %fs31; ld.shared.f32 %f2, [%rd14 + 124]; fma.rn.f32 %f0, %fs31, %f2, %f0;

    mov.u64 %rd13, s_red2; cvt.u64.u32 %rd14, %r4; shl.b64 %rd14, %rd14, 2; add.u64 %rd13, %rd13, %rd14;
    st.shared.f32 [%rd13], %f0;
    bar.sync 0;

    @!%p2 bra L_Q38GBP_STORE;
    mov.u64 %rd13, s_red2; cvt.u64.u32 %rd14, %r6; shl.b64 %rd14, %rd14, 2; add.u64 %rd13, %rd13, %rd14;
    ld.shared.f32 %f2, [%rd13 +   0]; ld.shared.f32 %f3, [%rd13 + 128];
    ld.shared.f32 %f4, [%rd13 + 256]; ld.shared.f32 %f5, [%rd13 + 384];
    add.rn.f32 %f2, %f2, %f3; add.rn.f32 %f4, %f4, %f5; add.rn.f32 %f2, %f2, %f4;
    mul.lo.u32 %r16, %r13, %r23;
    shl.b32 %r17, %r1, 7; add.u32 %r16, %r16, %r17; add.u32 %r16, %r16, %r7;
    cvt.u64.u32 %rd15, %r16; shl.b64 %rd15, %rd15, 2; add.u64 %rd15, %rd6, %rd15;
    st.global.f32 [%rd15], %f2;

L_Q38GBP_STORE:
    // @PDL_LAUNCH
    st.global.f32 [%rd9 +     0], %fs0; st.global.f32 [%rd9 +   512], %fs1;
    st.global.f32 [%rd9 +  1024], %fs2; st.global.f32 [%rd9 +  1536], %fs3;
    st.global.f32 [%rd9 +  2048], %fs4; st.global.f32 [%rd9 +  2560], %fs5;
    st.global.f32 [%rd9 +  3072], %fs6; st.global.f32 [%rd9 +  3584], %fs7;
    st.global.f32 [%rd9 +  4096], %fs8; st.global.f32 [%rd9 +  4608], %fs9;
    st.global.f32 [%rd9 +  5120], %fs10; st.global.f32 [%rd9 +  5632], %fs11;
    st.global.f32 [%rd9 +  6144], %fs12; st.global.f32 [%rd9 +  6656], %fs13;
    st.global.f32 [%rd9 +  7168], %fs14; st.global.f32 [%rd9 +  7680], %fs15;
    st.global.f32 [%rd9 +  8192], %fs16; st.global.f32 [%rd9 +  8704], %fs17;
    st.global.f32 [%rd9 +  9216], %fs18; st.global.f32 [%rd9 +  9728], %fs19;
    st.global.f32 [%rd9 + 10240], %fs20; st.global.f32 [%rd9 + 10752], %fs21;
    st.global.f32 [%rd9 + 11264], %fs22; st.global.f32 [%rd9 + 11776], %fs23;
    st.global.f32 [%rd9 + 12288], %fs24; st.global.f32 [%rd9 + 12800], %fs25;
    st.global.f32 [%rd9 + 13312], %fs26; st.global.f32 [%rd9 + 13824], %fs27;
    st.global.f32 [%rd9 + 14336], %fs28; st.global.f32 [%rd9 + 14848], %fs29;
    st.global.f32 [%rd9 + 15360], %fs30; st.global.f32 [%rd9 + 15872], %fs31;
    ret;
}

// Wave S3-B2: 0-ULP SK=2 SwiGLU + block-128 FP8 quantizer for decode m>4
.visible .entry q4_swiglu_quant_sk2_f32_to_fp8_b128(
    .param .u64 p_gate,
    .param .u64 p_up,
    .param .u64 p_xq,
    .param .u64 p_xs,
    .param .u32 p_M,
    .param .u32 p_K,
    .param .u64 p_sk_bytes
)
{
    .reg .pred %p<4>;
    .reg .b16  %he<2>;
    .reg .b32  %pk<2>;
    .reg .u32  %r<12>;
    .reg .u64  %rd<11>;
    .reg .f32  %fg<4>, %fu<4>, %fm<4>, %f<6>;

    ld.param.u64 %rd0, [p_gate];
    ld.param.u64 %rd1, [p_up];
    ld.param.u64 %rd2, [p_xq];
    ld.param.u64 %rd3, [p_xs];
    ld.param.u32 %r0,  [p_M];
    ld.param.u32 %r1,  [p_K];
    ld.param.u64 %rd9, [p_sk_bytes];

    mov.u32 %r2, %tid.x;
    shr.u32 %r3, %r2, 5;                               // warp 0..3
    and.b32 %r4, %r2, 31;                              // lane 0..31
    mov.u32 %r5, %ctaid.y; shl.b32 %r5, %r5, 2; add.u32 %r5, %r5, %r3; // row m
    setp.ge.u32 %p0, %r5, %r0;
    @%p0 bra L_SWQ2_EXIT;

    mov.u32 %r6, %ctaid.x;                             // kb
    shl.b32 %r7, %r6, 7; shl.b32 %r8, %r4, 2; add.u32 %r7, %r7, %r8;
    mul.wide.u32 %rd4, %r5, %r1; cvt.u64.u32 %rd5, %r7; add.u64 %rd4, %rd4, %rd5;
    shl.b64 %rd6, %rd4, 2;
    add.u64 %rd7, %rd0, %rd6;
    add.u64 %rd8, %rd1, %rd6;
    // @PDL_WAIT
    ld.global.v4.f32 {%fg0, %fg1, %fg2, %fg3}, [%rd7];
    ld.global.v4.f32 {%fu0, %fu1, %fu2, %fu3}, [%rd8];
    add.u64 %rd10, %rd7, %rd9;
    ld.global.v4.f32 {%fm0, %fm1, %fm2, %fm3}, [%rd10];
    add.rn.f32 %fg0, %fg0, %fm0; add.rn.f32 %fg1, %fg1, %fm1; add.rn.f32 %fg2, %fg2, %fm2; add.rn.f32 %fg3, %fg3, %fm3;
    add.u64 %rd10, %rd8, %rd9;
    ld.global.v4.f32 {%fm0, %fm1, %fm2, %fm3}, [%rd10];
    add.rn.f32 %fu0, %fu0, %fm0; add.rn.f32 %fu1, %fu1, %fm1; add.rn.f32 %fu2, %fu2, %fm2; add.rn.f32 %fu3, %fu3, %fm3;

    mul.f32 %f3, %fg0, 0fBFB8AA3B; ex2.approx.f32 %f3, %f3; add.f32 %f3, %f3, 1.0; rcp.approx.f32 %f3, %f3; mul.f32 %fg0, %fg0, %f3; mul.f32 %fg0, %fg0, %fu0;
    mul.f32 %f3, %fg1, 0fBFB8AA3B; ex2.approx.f32 %f3, %f3; add.f32 %f3, %f3, 1.0; rcp.approx.f32 %f3, %f3; mul.f32 %fg1, %fg1, %f3; mul.f32 %fg1, %fg1, %fu1;
    mul.f32 %f3, %fg2, 0fBFB8AA3B; ex2.approx.f32 %f3, %f3; add.f32 %f3, %f3, 1.0; rcp.approx.f32 %f3, %f3; mul.f32 %fg2, %fg2, %f3; mul.f32 %fg2, %fg2, %fu2;
    mul.f32 %f3, %fg3, 0fBFB8AA3B; ex2.approx.f32 %f3, %f3; add.f32 %f3, %f3, 1.0; rcp.approx.f32 %f3, %f3; mul.f32 %fg3, %fg3, %f3; mul.f32 %fg3, %fg3, %fu3;

    add.u64 %rd7, %rd2, %rd4;
    shr.u32 %r9, %r1, 7;
    mad.lo.u32 %r10, %r5, %r9, %r6;
    cvt.u64.u32 %rd8, %r10; shl.b64 %rd8, %rd8, 2; add.u64 %rd8, %rd3, %rd8;
    setp.eq.u32 %p1, %r4, 0;
    // @PDL_LAUNCH
    abs.f32 %f0, %fg0; abs.f32 %f1, %fg1; max.f32 %f0, %f0, %f1;
    abs.f32 %f1, %fg2; abs.f32 %f2, %fg3; max.f32 %f1, %f1, %f2;
    max.f32 %f0, %f0, %f1;
    shfl.sync.bfly.b32 %f1, %f0, 16, 0x1f, 0xffffffff; max.f32 %f0, %f0, %f1;
    shfl.sync.bfly.b32 %f1, %f0,  8, 0x1f, 0xffffffff; max.f32 %f0, %f0, %f1;
    shfl.sync.bfly.b32 %f1, %f0,  4, 0x1f, 0xffffffff; max.f32 %f0, %f0, %f1;
    shfl.sync.bfly.b32 %f1, %f0,  2, 0x1f, 0xffffffff; max.f32 %f0, %f0, %f1;
    shfl.sync.bfly.b32 %f1, %f0,  1, 0x1f, 0xffffffff; max.f32 %f0, %f0, %f1;
    mul.f32 %f1, %f0, 0f3B124925;
    setp.gt.f32 %p2, %f0, 0f00000000;
    div.rn.f32 %f2, 0f43E00000, %f0;
    selp.f32 %f2, %f2, 0.0, %p2;
    mul.f32 %fg0, %fg0, %f2; mul.f32 %fg1, %fg1, %f2;
    mul.f32 %fg2, %fg2, %f2; mul.f32 %fg3, %fg3, %f2;
    cvt.rn.satfinite.e4m3x2.f32 %he0, %fg1, %fg0;
    cvt.rn.satfinite.e4m3x2.f32 %he1, %fg3, %fg2;
    mov.b32 %pk0, {%he0, %he1};
    st.global.b32 [%rd7 +    0], %pk0;
    @%p1 st.global.f32 [%rd8 +  0], %f1;

L_SWQ2_EXIT:
    ret;
}


// ============================================================================
// Wave S6-D8D q4_conv1d_silu_par_packed_f32
//   3D packed 4-tap causal conv1d + SiLU across all packed prefill slots.
//   Reuses pre-uploaded d_gdn_wy_meta: [sid, tok_off, len, c_off] per slot.
//   0-ULP bit-exact with q4_conv1d_silu_par_f32. PDL-safe.
//   Grid: (ceil(C/128), ceil(max_len/32), n_slots), Block: (128, 1, 1).
// ============================================================================
.visible .entry q4_conv1d_silu_par_packed_f32(
    .param .u64 p_in_base,
    .param .u64 p_state_base,
    .param .u64 p_w_bf16,
    .param .u64 p_out_base,
    .param .u64 p_meta,
    .param .u32 p_C
)
{
    .reg .pred %p<4>;
    .reg .u32  %r<20>;
    .reg .u64  %rd<16>;
    .reg .f32  %f<16>;

    ld.param.u64 %rd0,  [p_in_base];
    ld.param.u64 %rd1,  [p_state_base];
    ld.param.u64 %rd2,  [p_w_bf16];
    ld.param.u64 %rd3,  [p_out_base];
    ld.param.u64 %rd14, [p_meta];
    ld.param.u32 %r1,   [p_C];

    mov.u32 %r2, %ctaid.x; shl.b32 %r2, %r2, 7; mov.u32 %r3, %tid.x; add.u32 %r2, %r2, %r3;
    setp.ge.u32 %p0, %r2, %r1;
    // Preload immutable conv1d weight BEFORE griddepcontrol.wait
    cvt.u64.u32 %rd4, %r2;
    shl.b64 %rd5, %rd4, 3; add.u64 %rd5, %rd2, %rd5;
    mov.u32 %r4, 0; mov.u32 %r5, 0;
    @!%p0 ld.global.nc.v2.u32 {%r4, %r5}, [%rd5];
    shl.b32 %r6, %r4, 16;           mov.b32 %f0, %r6;
    and.b32 %r6, %r4, 0xFFFF0000;   mov.b32 %f1, %r6;
    shl.b32 %r6, %r5, 16;           mov.b32 %f2, %r6;
    and.b32 %r6, %r5, 0xFFFF0000;   mov.b32 %f3, %r6;

    mov.u32 %r8, %ctaid.y; shl.b32 %r8, %r8, 5;
    mov.u32 %r12, %ctaid.z; shl.b32 %r12, %r12, 4; cvt.u64.u32 %rd15, %r12; add.u64 %rd15, %rd14, %rd15;

    // @PDL_WAIT
    @%p0 bra L_CVPP_EXIT;
    ld.global.v4.u32 {%r13, %r14, %r0, %r15}, [%rd15]; // sid, tok_off, len, c_off
    setp.ge.u32 %p0, %r8, %r0;
    @%p0 bra L_CVPP_EXIT;
    add.u32 %r9, %r8, 32; min.u32 %r9, %r9, %r0;

    // Offset p_in, p_out by tok_off * C * 4 B; p_state by sid * 3 * C * 4 B
    mul.wide.u32 %rd13, %r14, %r1; shl.b64 %rd13, %rd13, 2;
    add.u64 %rd0, %rd0, %rd13;
    add.u64 %rd3, %rd3, %rd13;
    mul.lo.u32 %r16, %r13, 3; mul.wide.u32 %rd13, %r16, %r1; shl.b64 %rd13, %rd13, 2;
    add.u64 %rd1, %rd1, %rd13;

    cvt.u64.u32 %rd6, %r1; shl.b64 %rd6, %rd6, 2;
    shl.b64 %rd7, %rd4, 2;

    setp.eq.u32 %p1, %r8, 0;
    @!%p1 bra L_CVPP_HALO;
    add.u64 %rd8, %rd1, %rd7;
    ld.global.f32 %f4, [%rd8]; add.u64 %rd8, %rd8, %rd6;
    ld.global.f32 %f5, [%rd8]; add.u64 %rd8, %rd8, %rd6;
    ld.global.f32 %f6, [%rd8];
    bra L_CVPP_RUN;

L_CVPP_HALO:
    sub.u32 %r10, %r8, 3;
    mul.wide.u32 %rd8, %r10, %r1; shl.b64 %rd8, %rd8, 2; add.u64 %rd8, %rd0, %rd8; add.u64 %rd8, %rd8, %rd7;
    ld.global.f32 %f4, [%rd8]; add.u64 %rd8, %rd8, %rd6;
    ld.global.f32 %f5, [%rd8]; add.u64 %rd8, %rd8, %rd6;
    ld.global.f32 %f6, [%rd8];

L_CVPP_RUN:
    mul.wide.u32 %rd10, %r8, %r1; shl.b64 %rd10, %rd10, 2; add.u64 %rd10, %rd10, %rd7;
    add.u64 %rd11, %rd0, %rd10;
    add.u64 %rd12, %rd3, %rd10;
    mov.u32 %r7, %r8;
L_CVPP_LOOP:
    setp.ge.u32 %p2, %r7, %r9;
    @%p2 bra L_CVPP_EXIT;
    ld.global.f32 %f7, [%rd11];
    mul.rn.f32 %f8, %f4, %f0;
    fma.rn.f32 %f8, %f5, %f1, %f8;
    fma.rn.f32 %f8, %f6, %f2, %f8;
    fma.rn.f32 %f8, %f7, %f3, %f8;
    mul.rn.f32 %f9, %f8, 0fBFB8AA3B;
    ex2.approx.f32 %f10, %f9;
    add.rn.f32 %f10, %f10, 1.0;
    rcp.approx.f32 %f11, %f10;
    mul.rn.f32 %f8, %f8, %f11;
    st.global.f32 [%rd12], %f8;
    mov.f32 %f4, %f5;
    mov.f32 %f5, %f6;
    mov.f32 %f6, %f7;
    add.u64 %rd11, %rd11, %rd6;
    add.u64 %rd12, %rd12, %rd6;
    add.u32 %r7, %r7, 1;
    bra L_CVPP_LOOP;

L_CVPP_EXIT:
    // @PDL_LAUNCH
    ret;
}

// ============================================================================
// Wave S6-D8D q4_conv1d_update_state_packed_f32
//   Updates 3-tap conv1d state for all packed prefill slots (len >= 3). PDL-safe.
//   Grid: (ceil(C/128), n_slots, 1), Block: (128, 1, 1).
// ============================================================================
.visible .entry q4_conv1d_update_state_packed_f32(
    .param .u64 p_in_base,
    .param .u64 p_state_base,
    .param .u64 p_meta,
    .param .u32 p_C
)
{
    .reg .pred %p0;
    .reg .u32  %r<12>;
    .reg .u64  %rd<10>;
    .reg .f32  %f<4>;

    ld.param.u64 %rd0, [p_in_base];
    ld.param.u64 %rd1, [p_state_base];
    ld.param.u64 %rd6, [p_meta];
    ld.param.u32 %r1,  [p_C];

    mov.u32 %r2, %ctaid.x; shl.b32 %r2, %r2, 7; mov.u32 %r3, %tid.x; add.u32 %r2, %r2, %r3;
    setp.ge.u32 %p0, %r2, %r1;
    mov.u32 %r5, %ctaid.y; shl.b32 %r5, %r5, 4; cvt.u64.u32 %rd7, %r5; add.u64 %rd7, %rd6, %rd7;

    // @PDL_WAIT
    @%p0 bra L_CVUP_EXIT;
    ld.global.v4.u32 {%r6, %r7, %r0, %r8}, [%rd7]; // sid, tok_off, len, c_off
    mul.wide.u32 %rd8, %r7, %r1; shl.b64 %rd8, %rd8, 2; add.u64 %rd0, %rd0, %rd8;
    mul.lo.u32 %r9, %r6, 3; mul.wide.u32 %rd8, %r9, %r1; shl.b64 %rd8, %rd8, 2; add.u64 %rd1, %rd1, %rd8;

    cvt.u64.u32 %rd2, %r1; shl.b64 %rd2, %rd2, 2;
    cvt.u64.u32 %rd3, %r2; shl.b64 %rd3, %rd3, 2;
    sub.u32 %r4, %r0, 3;
    mul.wide.u32 %rd4, %r4, %r1; shl.b64 %rd4, %rd4, 2; add.u64 %rd4, %rd0, %rd4; add.u64 %rd4, %rd4, %rd3;
    add.u64 %rd5, %rd1, %rd3;

    ld.global.f32 %f0, [%rd4]; add.u64 %rd4, %rd4, %rd2;
    ld.global.f32 %f1, [%rd4]; add.u64 %rd4, %rd4, %rd2;
    ld.global.f32 %f2, [%rd4];
    st.global.f32 [%rd5], %f0; add.u64 %rd5, %rd5, %rd2;
    st.global.f32 [%rd5], %f1; add.u64 %rd5, %rd5, %rd2;
    st.global.f32 [%rd5], %f2;
L_CVUP_EXIT:
    // @PDL_LAUNCH
    ret;
}

// ============================================================================
// Wave S6-D9A q38_full_attn_prep_paged_fp8kv_packed_f32
//   3D packed Q/K RMSNorm + partial NeoX RoPE + per-token-head E4M3 KV cache
//   across all packed prefill slots. Reads pre-uploaded p_meta [sid, off, len, seg_pos].
//   0-ULP bit-identical to q38_full_attn_prep_paged_fp8kv_f32. PDL-safe.
//   Grid: (nq+nkv, max_len, n_slots), Block: (128, 1, 1).
// ============================================================================
.visible .entry q38_full_attn_prep_paged_fp8kv_packed_f32(
    .param .u64 p_qproj,
    .param .u64 p_k_in,
    .param .u64 p_v_in,
    .param .u64 p_qnorm_bf16,
    .param .u64 p_knorm_bf16,
    .param .u64 p_cos,
    .param .u64 p_sin,
    .param .u64 p_q_out,
    .param .u64 p_gate_out,
    .param .u64 p_k_pool_fp8,
    .param .u64 p_v_pool_fp8,
    .param .u64 p_k_scale_pool,
    .param .u64 p_v_scale_pool,
    .param .u64 p_block_tables,
    .param .u64 p_meta,
    .param .u32 p_max_blocks,
    .param .u32 p_nq,
    .param .u32 p_nkv,
    .param .f32 p_eps
)
{
    .shared .align 16 .f32 s_vec[256];
    .shared .align 16 .f32 s_warp[4];
    .reg .pred %p<6>;
    .reg .b16  %he0;
    .reg .u32  %r<32>;
    .reg .u64  %rd<28>;
    .reg .f32  %f<18>;

    ld.param.u64 %rd0,  [p_qproj];
    ld.param.u64 %rd1,  [p_k_in];
    ld.param.u64 %rd2,  [p_v_in];
    ld.param.u64 %rd3,  [p_qnorm_bf16];
    ld.param.u64 %rd4,  [p_knorm_bf16];
    ld.param.u64 %rd5,  [p_cos];
    ld.param.u64 %rd6,  [p_sin];
    ld.param.u64 %rd7,  [p_q_out];
    ld.param.u64 %rd8,  [p_gate_out];
    ld.param.u64 %rd9,  [p_k_pool_fp8];
    ld.param.u64 %rd10, [p_v_pool_fp8];
    ld.param.u64 %rd26, [p_k_scale_pool];
    ld.param.u64 %rd27, [p_v_scale_pool];
    ld.param.u64 %rd16, [p_block_tables];
    ld.param.u64 %rd17, [p_meta];
    ld.param.u32 %r20,  [p_max_blocks];
    ld.param.u32 %r21,  [p_nq];
    ld.param.u32 %r22,  [p_nkv];
    ld.param.f32 %f14,  [p_eps];

    mov.u32 %r1,  %ctaid.x;
    mov.u32 %r29, %ctaid.y;
    mov.u32 %r24, %ctaid.z;
    mov.u32 %r3,  %tid.x;
    shr.u32 %r5,  %r3, 5;
    and.b32 %r6,  %r3, 31;

    // @PDL_WAIT
    shl.b32 %r26, %r24, 4;
    cvt.u64.u32 %rd19, %r26; add.u64 %rd19, %rd17, %rd19;
    ld.global.v4.u32 {%r25, %r26, %r23, %r0}, [%rd19]; // sid, tok_off, len, seg_pos
    setp.ge.u32 %p5, %r29, %r23;
    @%p5 bra L_PFAP8P_EXIT;
    add.u32 %r2, %r26, %r29;                           // global row = tok_off + t_loc
    add.u32 %r7, %r0,  %r29;                           // abs pos = seg_pos + t_loc

    setp.lt.u32 %p0, %r1, %r21;
    @!%p0 bra L_PFAP8P_LOAD_KV;

    shl.b32 %r27, %r21, 9;
    mul.lo.u32 %r8, %r2, %r27;
    shl.b32 %r9, %r1, 9;
    add.u32 %r8, %r8, %r9;
    cvt.u64.u32 %rd11, %r8; shl.b64 %rd11, %rd11, 2; add.u64 %rd11, %rd0, %rd11;
    cvt.u64.u32 %rd12, %r3; shl.b64 %rd12, %rd12, 2;
    add.u64 %rd13, %rd11, %rd12;
    ld.global.f32 %f0, [%rd13];
    ld.global.f32 %f1, [%rd13 + 512];
    ld.global.f32 %f2, [%rd13 + 1024];
    ld.global.f32 %f3, [%rd13 + 1536];
    shl.b32 %r27, %r21, 8;
    mul.lo.u32 %r10, %r2, %r27;
    shl.b32 %r11, %r1, 8;
    add.u32 %r10, %r10, %r11;
    cvt.u64.u32 %rd14, %r10; shl.b64 %rd14, %rd14, 2; add.u64 %rd14, %rd8, %rd14;
    add.u64 %rd14, %rd14, %rd12;
    st.global.f32 [%rd14],       %f2;
    st.global.f32 [%rd14 + 512], %f3;
    mov.u64 %rd15, %rd3;
    bra L_PFAP8P_NORM;

L_PFAP8P_LOAD_KV:
    sub.u32 %r8, %r1, %r21;
    shl.b32 %r27, %r22, 8;
    mul.lo.u32 %r9, %r2, %r27;
    shl.b32 %r10, %r8, 8;
    add.u32 %r9, %r9, %r10;
    cvt.u64.u32 %rd11, %r9; shl.b64 %rd11, %rd11, 2;
    cvt.u64.u32 %rd12, %r3; shl.b64 %rd12, %rd12, 2;
    add.u64 %rd13, %rd1, %rd11; add.u64 %rd13, %rd13, %rd12;
    ld.global.f32 %f0, [%rd13];
    ld.global.f32 %f1, [%rd13 + 512];
    add.u64 %rd13, %rd2, %rd11; add.u64 %rd13, %rd13, %rd12;
    ld.global.f32 %f2, [%rd13];
    ld.global.f32 %f3, [%rd13 + 512];

    shr.u32 %r15, %r7, 6;
    and.b32 %r16, %r7, 63;
    mul.lo.u32 %r17, %r25, %r20; add.u32 %r17, %r17, %r15;
    cvt.u64.u32 %rd21, %r17; shl.b64 %rd21, %rd21, 2; add.u64 %rd21, %rd16, %rd21;
    ld.global.u32 %r18, [%rd21];
    shl.b32 %r19, %r18, 6; add.u32 %r19, %r19, %r16;
    mul.lo.u32 %r28, %r19, %r22; add.u32 %r28, %r28, %r8;
    cvt.u64.u32 %rd22, %r28; shl.b64 %rd23, %rd22, 8;
    shl.b64 %rd24, %rd22, 2;

    mov.u64 %rd25, s_vec; add.u64 %rd14, %rd25, %rd12;
    st.shared.f32 [%rd14],       %f2;
    st.shared.f32 [%rd14 + 512], %f3;
    abs.f32 %f4, %f2; abs.f32 %f5, %f3; max.f32 %f4, %f4, %f5;
    shfl.sync.bfly.b32 %f5, %f4, 16, 0x1f, 0xffffffff; max.f32 %f4, %f4, %f5;
    shfl.sync.bfly.b32 %f5, %f4,  8, 0x1f, 0xffffffff; max.f32 %f4, %f4, %f5;
    shfl.sync.bfly.b32 %f5, %f4,  4, 0x1f, 0xffffffff; max.f32 %f4, %f4, %f5;
    shfl.sync.bfly.b32 %f5, %f4,  2, 0x1f, 0xffffffff; max.f32 %f4, %f4, %f5;
    shfl.sync.bfly.b32 %f5, %f4,  1, 0x1f, 0xffffffff; max.f32 %f4, %f4, %f5;
    setp.eq.u32 %p1, %r6, 0;
    mov.u64 %rd13, s_warp; cvt.u64.u32 %rd14, %r5; shl.b64 %rd14, %rd14, 2; add.u64 %rd13, %rd13, %rd14;
    @%p1 st.shared.f32 [%rd13], %f4;
    bar.sync 0;
    ld.shared.f32 %f4, [s_warp]; ld.shared.f32 %f5, [s_warp + 4];
    ld.shared.f32 %f6, [s_warp + 8]; ld.shared.f32 %f7, [s_warp + 12];
    max.f32 %f4, %f4, %f5; max.f32 %f6, %f6, %f7; max.f32 %f4, %f4, %f6;
    mul.rn.f32 %f15, %f4, 0f3B124925;
    setp.gt.f32 %p3, %f4, 0.0;
    div.rn.f32 %f16, 0f43E00000, %f4;
    selp.f32 %f16, %f16, 0.0, %p3;
    shl.b32 %r14, %r3, 3; cvt.u64.u32 %rd13, %r14; add.u64 %rd13, %rd25, %rd13;
    ld.shared.v2.f32 {%f5, %f6}, [%rd13];
    mul.rn.f32 %f5, %f5, %f16; mul.rn.f32 %f6, %f6, %f16;
    cvt.rn.satfinite.e4m3x2.f32 %he0, %f6, %f5;
    cvt.u64.u32 %rd14, %r3; shl.b64 %rd14, %rd14, 1;
    add.u64 %rd14, %rd23, %rd14; add.u64 %rd14, %rd10, %rd14;
    st.global.b16 [%rd14], %he0;
    setp.eq.u32 %p4, %r3, 0;
    @%p4 add.u64 %rd14, %rd27, %rd24;
    @%p4 st.global.f32 [%rd14], %f15;
    bar.sync 0;
    mov.u64 %rd15, %rd4;

L_PFAP8P_NORM:
    mul.rn.f32 %f4, %f0, %f0;
    fma.rn.f32 %f4, %f1, %f1, %f4;
    shfl.sync.bfly.b32 %f5, %f4, 16, 0x1f, 0xffffffff; add.rn.f32 %f4, %f4, %f5;
    shfl.sync.bfly.b32 %f5, %f4,  8, 0x1f, 0xffffffff; add.rn.f32 %f4, %f4, %f5;
    shfl.sync.bfly.b32 %f5, %f4,  4, 0x1f, 0xffffffff; add.rn.f32 %f4, %f4, %f5;
    shfl.sync.bfly.b32 %f5, %f4,  2, 0x1f, 0xffffffff; add.rn.f32 %f4, %f4, %f5;
    shfl.sync.bfly.b32 %f5, %f4,  1, 0x1f, 0xffffffff; add.rn.f32 %f4, %f4, %f5;
    setp.eq.u32 %p1, %r6, 0;
    mov.u64 %rd11, s_warp; cvt.u64.u32 %rd12, %r5; shl.b64 %rd12, %rd12, 2; add.u64 %rd11, %rd11, %rd12;
    @%p1 st.shared.f32 [%rd11], %f4;
    bar.sync 0;
    ld.shared.f32 %f4, [s_warp]; ld.shared.f32 %f5, [s_warp + 4];
    ld.shared.f32 %f6, [s_warp + 8]; ld.shared.f32 %f7, [s_warp + 12];
    add.rn.f32 %f4, %f4, %f5; add.rn.f32 %f6, %f6, %f7; add.rn.f32 %f4, %f4, %f6;
    mul.rn.f32 %f4, %f4, 0f3B800000;
    add.rn.f32 %f4, %f4, %f14;
    rsqrt.approx.f32 %f4, %f4;

    cvt.u64.u32 %rd11, %r3; shl.b64 %rd11, %rd11, 1; add.u64 %rd11, %rd15, %rd11;
    ld.global.u16 %r12, [%rd11];       shl.b32 %r12, %r12, 16; mov.b32 %f5, %r12; add.rn.f32 %f5, %f5, 1.0;
    ld.global.u16 %r13, [%rd11 + 256]; shl.b32 %r13, %r13, 16; mov.b32 %f6, %r13; add.rn.f32 %f6, %f6, 1.0;
    mul.rn.f32 %f0, %f0, %f4; mul.rn.f32 %f0, %f0, %f5;
    mul.rn.f32 %f1, %f1, %f4; mul.rn.f32 %f1, %f1, %f6;
    mov.u64 %rd25, s_vec; cvt.u64.u32 %rd13, %r3; shl.b64 %rd13, %rd13, 2; add.u64 %rd12, %rd25, %rd13;
    st.shared.f32 [%rd12],       %f0;
    st.shared.f32 [%rd12 + 512], %f1;
    bar.sync 0;

    setp.ge.u32 %p2, %r3, 32;
    @%p2 bra L_PFAP8P_ROPE_DONE;
    shl.b32 %r14, %r7, 5; add.u32 %r14, %r14, %r3;
    cvt.u64.u32 %rd13, %r14; shl.b64 %rd13, %rd13, 2;
    add.u64 %rd14, %rd5, %rd13; ld.global.nc.f32 %f8, [%rd14];
    add.u64 %rd14, %rd6, %rd13; ld.global.nc.f32 %f9, [%rd14];
    ld.shared.f32 %f10, [%rd12];
    ld.shared.f32 %f11, [%rd12 + 128];
    mul.rn.f32 %f12, %f10, %f8; neg.f32 %f13, %f11; fma.rn.f32 %f12, %f13, %f9, %f12;
    mul.rn.f32 %f13, %f11, %f8; fma.rn.f32 %f13, %f10, %f9, %f13;
    st.shared.f32 [%rd12],       %f12;
    st.shared.f32 [%rd12 + 128], %f13;
L_PFAP8P_ROPE_DONE:
    bar.sync 0;

    ld.shared.f32 %f0, [%rd12];
    ld.shared.f32 %f1, [%rd12 + 512];

    @!%p0 bra L_PFAP8P_ST_K;
    shl.b32 %r27, %r21, 8; mul.lo.u32 %r10, %r2, %r27;
    shl.b32 %r11, %r1, 8; add.u32 %r10, %r10, %r11;
    cvt.u64.u32 %rd14, %r10; shl.b64 %rd14, %rd14, 2; add.u64 %rd14, %rd7, %rd14;
    cvt.u64.u32 %rd13, %r3;  shl.b64 %rd13, %rd13, 2; add.u64 %rd14, %rd14, %rd13;
    st.global.f32 [%rd14],       %f0;
    st.global.f32 [%rd14 + 512], %f1;
    // @PDL_LAUNCH
    ret;

L_PFAP8P_ST_K:
    abs.f32 %f4, %f0; abs.f32 %f5, %f1; max.f32 %f4, %f4, %f5;
    shfl.sync.bfly.b32 %f5, %f4, 16, 0x1f, 0xffffffff; max.f32 %f4, %f4, %f5;
    shfl.sync.bfly.b32 %f5, %f4,  8, 0x1f, 0xffffffff; max.f32 %f4, %f4, %f5;
    shfl.sync.bfly.b32 %f5, %f4,  4, 0x1f, 0xffffffff; max.f32 %f4, %f4, %f5;
    shfl.sync.bfly.b32 %f5, %f4,  2, 0x1f, 0xffffffff; max.f32 %f4, %f4, %f5;
    shfl.sync.bfly.b32 %f5, %f4,  1, 0x1f, 0xffffffff; max.f32 %f4, %f4, %f5;
    setp.eq.u32 %p1, %r6, 0;
    mov.u64 %rd13, s_warp; cvt.u64.u32 %rd14, %r5; shl.b64 %rd14, %rd14, 2; add.u64 %rd13, %rd13, %rd14;
    @%p1 st.shared.f32 [%rd13], %f4;
    bar.sync 0;
    ld.shared.f32 %f4, [s_warp]; ld.shared.f32 %f5, [s_warp + 4];
    ld.shared.f32 %f6, [s_warp + 8]; ld.shared.f32 %f7, [s_warp + 12];
    max.f32 %f4, %f4, %f5; max.f32 %f6, %f6, %f7; max.f32 %f4, %f4, %f6;
    mul.rn.f32 %f15, %f4, 0f3B124925;
    setp.gt.f32 %p3, %f4, 0.0;
    div.rn.f32 %f16, 0f43E00000, %f4;
    selp.f32 %f16, %f16, 0.0, %p3;
    shl.b32 %r14, %r3, 3; cvt.u64.u32 %rd13, %r14; add.u64 %rd13, %rd25, %rd13;
    ld.shared.v2.f32 {%f5, %f6}, [%rd13];
    mul.rn.f32 %f5, %f5, %f16; mul.rn.f32 %f6, %f6, %f16;
    cvt.rn.satfinite.e4m3x2.f32 %he0, %f6, %f5;
    cvt.u64.u32 %rd14, %r3; shl.b64 %rd14, %rd14, 1;
    add.u64 %rd14, %rd23, %rd14; add.u64 %rd14, %rd9, %rd14;
    st.global.b16 [%rd14], %he0;
    setp.eq.u32 %p4, %r3, 0;
    @%p4 add.u64 %rd14, %rd26, %rd24;
    @%p4 st.global.f32 [%rd14], %f15;
L_PFAP8P_EXIT:
    // @PDL_LAUNCH
    ret;
}

// ============================================================================
// Wave S6-D9A q4_qsa_pool_k_paged_packed_f32
//   2D packed QSA 4-token avgpool + RMSNorm + partial NeoX RoPE -> paged BF16 pool.
//   0-ULP bit-identical to q4_qsa_pool_k_paged_f32. PDL-safe.
//   Grid: (max_blks, n_slots, 1), Block: (128, 1, 1).
// ============================================================================
.visible .entry q4_qsa_pool_k_paged_packed_f32(
    .param .u64 p_qk_proj,
    .param .u64 p_raw_k_tail_base,
    .param .u64 p_knorm_bf16,
    .param .u64 p_cos,
    .param .u64 p_sin,
    .param .u64 p_k_pool_bf16,
    .param .u64 p_block_tables,
    .param .u64 p_meta,
    .param .u32 p_max_blocks,
    .param .f32 p_eps
)
{
    .shared .align 4 .f32 s_vec[128];
    .shared .align 4 .f32 s_warp[4];
    .reg .pred %p<6>;
    .reg .b16 %h<3>;
    .reg .u32 %r<22>;
    .reg .u64 %rd<18>;
    .reg .f32 %f<18>;

    ld.param.u64 %rd0, [p_qk_proj];
    ld.param.u64 %rd1, [p_raw_k_tail_base];
    ld.param.u64 %rd2, [p_knorm_bf16];
    ld.param.u64 %rd3, [p_cos];
    ld.param.u64 %rd4, [p_sin];
    ld.param.u64 %rd5, [p_k_pool_bf16];
    ld.param.u64 %rd6, [p_block_tables];
    ld.param.u64 %rd7, [p_meta];
    ld.param.u32 %r16, [p_max_blocks];
    ld.param.f32 %f14, [p_eps];

    mov.u32 %r18, %ctaid.y;
    shl.b32 %r19, %r18, 4; cvt.u64.u32 %rd9, %r19; add.u64 %rd9, %rd7, %rd9;

    // @PDL_WAIT
    ld.global.v4.u32 {%r20, %r21, %r0, %r1}, [%rd9]; // sid, tok_off, len, p_start
    add.u32 %r2, %r1, %r0;                            // p_end
    shr.u32 %r3, %r1, 2;                              // b_start
    shr.u32 %r4, %r2, 2;                              // b_end
    mov.u32 %r5, %ctaid.x;
    add.u32 %r6, %r3, %r5;                            // b
    setp.ge.u32 %p0, %r6, %r4;
    @%p0 bra L_PKPP_EX;

    cvt.u64.u32 %rd11, %r20; shl.b64 %rd11, %rd11, 11; add.u64 %rd1, %rd1, %rd11;
    mul.wide.u32 %rd11, %r21, 2560; add.u64 %rd0, %rd0, %rd11;

    mov.u32 %r7, %tid.x;
    shr.u32 %r8, %r7, 5;
    and.b32 %r9, %r7, 31;
    shl.b32 %r10, %r6, 2;

    setp.lt.u32 %p1, %r10, %r1;
    @%p1 bra L_PKPP_T0_TAIL;
    sub.u32 %r11, %r10, %r1; mul.lo.u32 %r11, %r11, 640; add.u32 %r11, %r11, 512; add.u32 %r11, %r11, %r7;
    cvt.u64.u32 %rd12, %r11; shl.b64 %rd12, %rd12, 2; add.u64 %rd12, %rd0, %rd12;
    ld.global.f32 %f0, [%rd12];
    bra L_PKPP_T1;
L_PKPP_T0_TAIL:
    cvt.u64.u32 %rd12, %r7; shl.b64 %rd12, %rd12, 2; add.u64 %rd12, %rd1, %rd12;
    ld.global.f32 %f0, [%rd12];

L_PKPP_T1:
    add.u32 %r12, %r10, 1;
    setp.lt.u32 %p1, %r12, %r1;
    @%p1 bra L_PKPP_T1_TAIL;
    sub.u32 %r11, %r12, %r1; mul.lo.u32 %r11, %r11, 640; add.u32 %r11, %r11, 512; add.u32 %r11, %r11, %r7;
    cvt.u64.u32 %rd12, %r11; shl.b64 %rd12, %rd12, 2; add.u64 %rd12, %rd0, %rd12;
    ld.global.f32 %f1, [%rd12];
    bra L_PKPP_T2;
L_PKPP_T1_TAIL:
    add.u32 %r11, %r7, 128; cvt.u64.u32 %rd12, %r11; shl.b64 %rd12, %rd12, 2; add.u64 %rd12, %rd1, %rd12;
    ld.global.f32 %f1, [%rd12];

L_PKPP_T2:
    add.u32 %r12, %r10, 2;
    setp.lt.u32 %p1, %r12, %r1;
    @%p1 bra L_PKPP_T2_TAIL;
    sub.u32 %r11, %r12, %r1; mul.lo.u32 %r11, %r11, 640; add.u32 %r11, %r11, 512; add.u32 %r11, %r11, %r7;
    cvt.u64.u32 %rd12, %r11; shl.b64 %rd12, %rd12, 2; add.u64 %rd12, %rd0, %rd12;
    ld.global.f32 %f2, [%rd12];
    bra L_PKPP_T3;
L_PKPP_T2_TAIL:
    add.u32 %r11, %r7, 256; cvt.u64.u32 %rd12, %r11; shl.b64 %rd12, %rd12, 2; add.u64 %rd12, %rd1, %rd12;
    ld.global.f32 %f2, [%rd12];

L_PKPP_T3:
    add.u32 %r12, %r10, 3;
    sub.u32 %r11, %r12, %r1; mul.lo.u32 %r11, %r11, 640; add.u32 %r11, %r11, 512; add.u32 %r11, %r11, %r7;
    cvt.u64.u32 %rd12, %r11; shl.b64 %rd12, %rd12, 2; add.u64 %rd12, %rd0, %rd12;
    ld.global.f32 %f3, [%rd12];

    add.rn.f32 %f0, %f0, %f1;
    add.rn.f32 %f2, %f2, %f3;
    add.rn.f32 %f0, %f0, %f2;
    mul.rn.f32 %f0, %f0, 0f3E800000;
    cvt.rn.bf16.f32 %h0, %f0;
    cvt.f32.bf16 %f0, %h0;

    mul.rn.f32 %f4, %f0, %f0;
    shfl.sync.bfly.b32 %f5, %f4, 16, 0x1f, 0xffffffff; add.rn.f32 %f4, %f4, %f5;
    shfl.sync.bfly.b32 %f5, %f4,  8, 0x1f, 0xffffffff; add.rn.f32 %f4, %f4, %f5;
    shfl.sync.bfly.b32 %f5, %f4,  4, 0x1f, 0xffffffff; add.rn.f32 %f4, %f4, %f5;
    shfl.sync.bfly.b32 %f5, %f4,  2, 0x1f, 0xffffffff; add.rn.f32 %f4, %f4, %f5;
    shfl.sync.bfly.b32 %f5, %f4,  1, 0x1f, 0xffffffff; add.rn.f32 %f4, %f4, %f5;
    setp.eq.u32 %p2, %r9, 0;
    mov.u64 %rd12, s_warp; cvt.u64.u32 %rd13, %r8; shl.b64 %rd13, %rd13, 2; add.u64 %rd12, %rd12, %rd13;
    @%p2 st.shared.f32 [%rd12], %f4;
    bar.sync 0;
    ld.shared.f32 %f4, [s_warp];
    ld.shared.f32 %f5, [s_warp + 4];
    ld.shared.f32 %f6, [s_warp + 8];
    ld.shared.f32 %f7, [s_warp + 12];
    add.rn.f32 %f4, %f4, %f5;
    add.rn.f32 %f6, %f6, %f7;
    add.rn.f32 %f4, %f4, %f6;
    mul.rn.f32 %f4, %f4, 0f3C000000;
    add.rn.f32 %f4, %f4, %f14;
    rsqrt.approx.f32 %f4, %f4;

    cvt.u64.u32 %rd12, %r7; shl.b64 %rd12, %rd12, 1; add.u64 %rd12, %rd2, %rd12;
    ld.global.u16 %r13, [%rd12]; shl.b32 %r13, %r13, 16; mov.b32 %f5, %r13;
    add.rn.f32 %f5, %f5, 1.0;
    mul.rn.f32 %f0, %f0, %f4;
    mul.rn.f32 %f0, %f0, %f5;
    cvt.rn.bf16.f32 %h0, %f0;
    cvt.f32.bf16 %f0, %h0;

    mov.u64 %rd14, s_vec; cvt.u64.u32 %rd15, %r7; shl.b64 %rd15, %rd15, 2; add.u64 %rd14, %rd14, %rd15;
    st.shared.f32 [%rd14], %f0;
    bar.sync 0;

    setp.ge.u32 %p3, %r7, 32;
    @%p3 bra L_PKPP_ROPE_DONE;
    shl.b32 %r14, %r10, 5; add.u32 %r14, %r14, %r7;
    cvt.u64.u32 %rd15, %r14; shl.b64 %rd15, %rd15, 2;
    add.u64 %rd16, %rd3, %rd15; ld.global.nc.f32 %f8, [%rd16];
    add.u64 %rd16, %rd4, %rd15; ld.global.nc.f32 %f9, [%rd16];
    ld.shared.f32 %f10, [%rd14];
    ld.shared.f32 %f11, [%rd14 + 128];
    mul.rn.f32 %f12, %f10, %f8; neg.f32 %f13, %f11; fma.rn.f32 %f12, %f13, %f9, %f12;
    mul.rn.f32 %f13, %f11, %f8; fma.rn.f32 %f13, %f10, %f9, %f13;
    st.shared.f32 [%rd14],       %f12;
    st.shared.f32 [%rd14 + 128], %f13;

L_PKPP_ROPE_DONE:
    bar.sync 0;
    ld.shared.f32 %f0, [%rd14];
    cvt.rn.bf16.f32 %h2, %f0;

    shr.u32 %r15, %r6, 4;
    and.b32 %r12, %r6, 15;
    mul.lo.u32 %r11, %r20, %r16; add.u32 %r11, %r11, %r15;
    cvt.u64.u32 %rd16, %r11; shl.b64 %rd16, %rd16, 2; add.u64 %rd16, %rd6, %rd16;
    ld.global.u32 %r13, [%rd16];
    cvt.u64.u32 %rd17, %r13; shl.b64 %rd17, %rd17, 12;
    cvt.u64.u32 %rd16, %r12; shl.b64 %rd16, %rd16, 8; add.u64 %rd17, %rd17, %rd16;
    cvt.u64.u32 %rd16, %r7;  shl.b64 %rd16, %rd16, 1; add.u64 %rd17, %rd17, %rd16;
    add.u64 %rd17, %rd5, %rd17;
    st.global.b16 [%rd17], %h2;
L_PKPP_EX:
    // @PDL_LAUNCH
    ret;
}

// ============================================================================
// Wave S6-D9A q4_qsa_update_tail_paged_packed_f32
//   Packed QSA incomplete 4-token block tail updater across all packed slots.
//   0-ULP bit-identical to q4_qsa_update_tail_paged_f32. PDL-safe.
//   Grid: (1, n_slots, 1), Block: (128, 1, 1).
// ============================================================================
.visible .entry q4_qsa_update_tail_paged_packed_f32(
    .param .u64 p_qk_proj,
    .param .u64 p_raw_k_tail_base,
    .param .u64 p_meta
)
{
    .reg .pred %p<3>;
    .reg .u32 %r<15>;
    .reg .u64 %rd<8>;
    .reg .f32 %f<2>;

    ld.param.u64 %rd0, [p_qk_proj];
    ld.param.u64 %rd1, [p_raw_k_tail_base];
    ld.param.u64 %rd2, [p_meta];

    mov.u32 %r10, %ctaid.y;
    shl.b32 %r11, %r10, 4; cvt.u64.u32 %rd4, %r11; add.u64 %rd4, %rd2, %rd4;

    // @PDL_WAIT
    ld.global.v4.u32 {%r12, %r13, %r0, %r1}, [%rd4]; // sid, tok_off, len, p_start
    add.u32 %r2, %r1, %r0;                            // p_end

    cvt.u64.u32 %rd6, %r12; shl.b64 %rd6, %rd6, 11; add.u64 %rd1, %rd1, %rd6;
    mul.wide.u32 %rd6, %r13, 2560; add.u64 %rd0, %rd0, %rd6;

    and.b32 %r3, %r2, 0xFFFFFFFC;
    max.u32 %r4, %r1, %r3;
    mov.u32 %r5, %tid.x;
    mov.u32 %r6, %r4;
L_UTPP_LOOP:
    setp.ge.u32 %p0, %r6, %r2;
    @%p0 bra L_UTPP_EX;
    sub.u32 %r7, %r6, %r1;
    mul.lo.u32 %r7, %r7, 640; add.u32 %r7, %r7, 512; add.u32 %r7, %r7, %r5;
    cvt.u64.u32 %rd6, %r7; shl.b64 %rd6, %rd6, 2; add.u64 %rd6, %rd0, %rd6;
    ld.global.f32 %f0, [%rd6];
    sub.u32 %r8, %r6, %r3;
    shl.b32 %r8, %r8, 7; add.u32 %r8, %r8, %r5;
    cvt.u64.u32 %rd7, %r8; shl.b64 %rd7, %rd7, 2; add.u64 %rd7, %rd1, %rd7;
    st.global.f32 [%rd7], %f0;
    add.u32 %r6, %r6, 1;
    bra L_UTPP_LOOP;
L_UTPP_EX:
    // @PDL_LAUNCH
    ret;
}

// ============================================================================
// Wave S6-D9B: q4_conv1d_silu_par_packed_v4_f32
//   Vectorized 4-channel v4.f32 + 2-token unrolled 3D packed causal conv1d+SiLU.
//   Requires C % 512 == 0. 0-ULP bit-exact with q4_conv1d_silu_par_packed_f32.
//   Grid: (C/512, ceil(max_len/32), n_slots), Block: (128, 1, 1). PDL-safe.
// ============================================================================
.visible .entry q4_conv1d_silu_par_packed_v4_f32(
    .param .u64 p_in_base,
    .param .u64 p_state_base,
    .param .u64 p_w_bf16,
    .param .u64 p_out_base,
    .param .u64 p_meta,
    .param .u32 p_C
)
{
    .reg .pred %p<5>;
    .reg .u32  %r<22>;
    .reg .u64  %rd<20>;
    .reg .f32  %fw<16>, %fa<4>, %fb<4>, %fc<4>, %fd<4>, %fe<4>, %fy<4>, %fz<4>, %ft<4>;

    ld.param.u64 %rd0,  [p_in_base];
    ld.param.u64 %rd1,  [p_state_base];
    ld.param.u64 %rd2,  [p_w_bf16];
    ld.param.u64 %rd3,  [p_out_base];
    ld.param.u64 %rd14, [p_meta];
    ld.param.u32 %r1,   [p_C];

    mov.u32 %r2, %ctaid.x; shl.b32 %r2, %r2, 7; mov.u32 %r3, %tid.x; add.u32 %r2, %r2, %r3;
    shl.b32 %r2, %r2, 2;                               // c4 = (ctaid.x*128 + tid.x) * 4
    setp.ge.u32 %p0, %r2, %r1;
    // Preload 4 channels x 4 BF16 taps (32 B) BEFORE griddepcontrol.wait
    cvt.u64.u32 %rd4, %r2;
    shl.b64 %rd5, %rd4, 3; add.u64 %rd5, %rd2, %rd5;
    mov.u32 %r4, 0; mov.u32 %r5, 0; mov.u32 %r6, 0; mov.u32 %r18, 0;
    @!%p0 ld.global.nc.v4.u32 {%r4, %r5, %r6, %r18}, [%rd5 + 0];
    shl.b32 %r19, %r4,  16; mov.b32 %fw0,  %r19; and.b32 %r19, %r4,  0xFFFF0000; mov.b32 %fw4,  %r19;
    shl.b32 %r19, %r5,  16; mov.b32 %fw8,  %r19; and.b32 %r19, %r5,  0xFFFF0000; mov.b32 %fw12, %r19;
    shl.b32 %r19, %r6,  16; mov.b32 %fw1,  %r19; and.b32 %r19, %r6,  0xFFFF0000; mov.b32 %fw5,  %r19;
    shl.b32 %r19, %r18, 16; mov.b32 %fw9,  %r19; and.b32 %r19, %r18, 0xFFFF0000; mov.b32 %fw13, %r19;
    mov.u32 %r4, 0; mov.u32 %r5, 0; mov.u32 %r6, 0; mov.u32 %r18, 0;
    @!%p0 ld.global.nc.v4.u32 {%r4, %r5, %r6, %r18}, [%rd5 + 16];
    shl.b32 %r19, %r4,  16; mov.b32 %fw2,  %r19; and.b32 %r19, %r4,  0xFFFF0000; mov.b32 %fw6,  %r19;
    shl.b32 %r19, %r5,  16; mov.b32 %fw10, %r19; and.b32 %r19, %r5,  0xFFFF0000; mov.b32 %fw14, %r19;
    shl.b32 %r19, %r6,  16; mov.b32 %fw3,  %r19; and.b32 %r19, %r6,  0xFFFF0000; mov.b32 %fw7,  %r19;
    shl.b32 %r19, %r18, 16; mov.b32 %fw11, %r19; and.b32 %r19, %r18, 0xFFFF0000; mov.b32 %fw15, %r19;

    mov.u32 %r8, %ctaid.y; shl.b32 %r8, %r8, 5;
    mov.u32 %r12, %ctaid.z; shl.b32 %r12, %r12, 4; cvt.u64.u32 %rd15, %r12; add.u64 %rd15, %rd14, %rd15;

    // @PDL_WAIT
    @%p0 bra L_CVPP4_EXIT;
    ld.global.v4.u32 {%r13, %r14, %r0, %r15}, [%rd15]; // sid, tok_off, len, c_off
    setp.ge.u32 %p0, %r8, %r0;
    @%p0 bra L_CVPP4_EXIT;
    add.u32 %r9, %r8, 32; min.u32 %r9, %r9, %r0;

    mul.wide.u32 %rd13, %r14, %r1; shl.b64 %rd13, %rd13, 2;
    add.u64 %rd0, %rd0, %rd13;
    add.u64 %rd3, %rd3, %rd13;
    mul.lo.u32 %r16, %r13, 3; mul.wide.u32 %rd13, %r16, %r1; shl.b64 %rd13, %rd13, 2;
    add.u64 %rd1, %rd1, %rd13;

    cvt.u64.u32 %rd6, %r1; shl.b64 %rd6, %rd6, 2;      // row stride = C * 4 B
    shl.b64 %rd16, %rd6, 1;                            // 2 * row stride
    shl.b64 %rd7, %rd4, 2;                             // c4 * 4 B

    setp.eq.u32 %p1, %r8, 0;
    @!%p1 bra L_CVPP4_HALO;
    add.u64 %rd8, %rd1, %rd7;
    ld.global.v4.f32 {%fa0, %fa1, %fa2, %fa3}, [%rd8]; add.u64 %rd8, %rd8, %rd6;
    ld.global.v4.f32 {%fb0, %fb1, %fb2, %fb3}, [%rd8]; add.u64 %rd8, %rd8, %rd6;
    ld.global.v4.f32 {%fc0, %fc1, %fc2, %fc3}, [%rd8];
    bra L_CVPP4_RUN;

L_CVPP4_HALO:
    sub.u32 %r10, %r8, 3;
    mul.wide.u32 %rd8, %r10, %r1; shl.b64 %rd8, %rd8, 2; add.u64 %rd8, %rd0, %rd8; add.u64 %rd8, %rd8, %rd7;
    ld.global.v4.f32 {%fa0, %fa1, %fa2, %fa3}, [%rd8]; add.u64 %rd8, %rd8, %rd6;
    ld.global.v4.f32 {%fb0, %fb1, %fb2, %fb3}, [%rd8]; add.u64 %rd8, %rd8, %rd6;
    ld.global.v4.f32 {%fc0, %fc1, %fc2, %fc3}, [%rd8];

L_CVPP4_RUN:
    mul.wide.u32 %rd10, %r8, %r1; shl.b64 %rd10, %rd10, 2; add.u64 %rd10, %rd10, %rd7;
    add.u64 %rd11, %rd0, %rd10;
    add.u64 %rd12, %rd3, %rd10;
    mov.u32 %r7, %r8;
L_CVPP4_LOOP2:
    add.u32 %r17, %r7, 1;
    setp.ge.u32 %p2, %r17, %r9;
    @%p2 bra L_CVPP4_TAIL;
    add.u64 %rd17, %rd11, %rd6;
    ld.global.v4.f32 {%fd0, %fd1, %fd2, %fd3}, [%rd11];
    ld.global.v4.f32 {%fe0, %fe1, %fe2, %fe3}, [%rd17];

    mul.rn.f32 %fy0, %fa0, %fw0; fma.rn.f32 %fy0, %fb0, %fw4, %fy0; fma.rn.f32 %fy0, %fc0, %fw8,  %fy0; fma.rn.f32 %fy0, %fd0, %fw12, %fy0;
    mul.rn.f32 %fy1, %fa1, %fw1; fma.rn.f32 %fy1, %fb1, %fw5, %fy1; fma.rn.f32 %fy1, %fc1, %fw9,  %fy1; fma.rn.f32 %fy1, %fd1, %fw13, %fy1;
    mul.rn.f32 %fy2, %fa2, %fw2; fma.rn.f32 %fy2, %fb2, %fw6, %fy2; fma.rn.f32 %fy2, %fc2, %fw10, %fy2; fma.rn.f32 %fy2, %fd2, %fw14, %fy2;
    mul.rn.f32 %fy3, %fa3, %fw3; fma.rn.f32 %fy3, %fb3, %fw7, %fy3; fma.rn.f32 %fy3, %fc3, %fw11, %fy3; fma.rn.f32 %fy3, %fd3, %fw15, %fy3;
    mul.rn.f32 %ft0, %fy0, 0fBFB8AA3B; ex2.approx.f32 %ft0, %ft0; add.rn.f32 %ft0, %ft0, 1.0; rcp.approx.f32 %ft0, %ft0; mul.rn.f32 %fy0, %fy0, %ft0;
    mul.rn.f32 %ft1, %fy1, 0fBFB8AA3B; ex2.approx.f32 %ft1, %ft1; add.rn.f32 %ft1, %ft1, 1.0; rcp.approx.f32 %ft1, %ft1; mul.rn.f32 %fy1, %fy1, %ft1;
    mul.rn.f32 %ft2, %fy2, 0fBFB8AA3B; ex2.approx.f32 %ft2, %ft2; add.rn.f32 %ft2, %ft2, 1.0; rcp.approx.f32 %ft2, %ft2; mul.rn.f32 %fy2, %fy2, %ft2;
    mul.rn.f32 %ft3, %fy3, 0fBFB8AA3B; ex2.approx.f32 %ft3, %ft3; add.rn.f32 %ft3, %ft3, 1.0; rcp.approx.f32 %ft3, %ft3; mul.rn.f32 %fy3, %fy3, %ft3;
    st.global.v4.f32 [%rd12], {%fy0, %fy1, %fy2, %fy3};

    mul.rn.f32 %fz0, %fb0, %fw0; fma.rn.f32 %fz0, %fc0, %fw4, %fz0; fma.rn.f32 %fz0, %fd0, %fw8,  %fz0; fma.rn.f32 %fz0, %fe0, %fw12, %fz0;
    mul.rn.f32 %fz1, %fb1, %fw1; fma.rn.f32 %fz1, %fc1, %fw5, %fz1; fma.rn.f32 %fz1, %fd1, %fw9,  %fz1; fma.rn.f32 %fz1, %fe1, %fw13, %fz1;
    mul.rn.f32 %fz2, %fb2, %fw2; fma.rn.f32 %fz2, %fc2, %fw6, %fz2; fma.rn.f32 %fz2, %fd2, %fw10, %fz2; fma.rn.f32 %fz2, %fe2, %fw14, %fz2;
    mul.rn.f32 %fz3, %fb3, %fw3; fma.rn.f32 %fz3, %fc3, %fw7, %fz3; fma.rn.f32 %fz3, %fd3, %fw11, %fz3; fma.rn.f32 %fz3, %fe3, %fw15, %fz3;
    mul.rn.f32 %ft0, %fz0, 0fBFB8AA3B; ex2.approx.f32 %ft0, %ft0; add.rn.f32 %ft0, %ft0, 1.0; rcp.approx.f32 %ft0, %ft0; mul.rn.f32 %fz0, %fz0, %ft0;
    mul.rn.f32 %ft1, %fz1, 0fBFB8AA3B; ex2.approx.f32 %ft1, %ft1; add.rn.f32 %ft1, %ft1, 1.0; rcp.approx.f32 %ft1, %ft1; mul.rn.f32 %fz1, %fz1, %ft1;
    mul.rn.f32 %ft2, %fz2, 0fBFB8AA3B; ex2.approx.f32 %ft2, %ft2; add.rn.f32 %ft2, %ft2, 1.0; rcp.approx.f32 %ft2, %ft2; mul.rn.f32 %fz2, %fz2, %ft2;
    mul.rn.f32 %ft3, %fz3, 0fBFB8AA3B; ex2.approx.f32 %ft3, %ft3; add.rn.f32 %ft3, %ft3, 1.0; rcp.approx.f32 %ft3, %ft3; mul.rn.f32 %fz3, %fz3, %ft3;
    add.u64 %rd18, %rd12, %rd6;
    st.global.v4.f32 [%rd18], {%fz0, %fz1, %fz2, %fz3};

    mov.f32 %fa0, %fc0; mov.f32 %fa1, %fc1; mov.f32 %fa2, %fc2; mov.f32 %fa3, %fc3;
    mov.f32 %fb0, %fd0; mov.f32 %fb1, %fd1; mov.f32 %fb2, %fd2; mov.f32 %fb3, %fd3;
    mov.f32 %fc0, %fe0; mov.f32 %fc1, %fe1; mov.f32 %fc2, %fe2; mov.f32 %fc3, %fe3;
    add.u64 %rd11, %rd11, %rd16;
    add.u64 %rd12, %rd12, %rd16;
    add.u32 %r7, %r7, 2;
    bra L_CVPP4_LOOP2;

L_CVPP4_TAIL:
    setp.ge.u32 %p2, %r7, %r9;
    @%p2 bra L_CVPP4_EXIT;
    ld.global.v4.f32 {%fd0, %fd1, %fd2, %fd3}, [%rd11];
    mul.rn.f32 %fy0, %fa0, %fw0; fma.rn.f32 %fy0, %fb0, %fw4, %fy0; fma.rn.f32 %fy0, %fc0, %fw8,  %fy0; fma.rn.f32 %fy0, %fd0, %fw12, %fy0;
    mul.rn.f32 %fy1, %fa1, %fw1; fma.rn.f32 %fy1, %fb1, %fw5, %fy1; fma.rn.f32 %fy1, %fc1, %fw9,  %fy1; fma.rn.f32 %fy1, %fd1, %fw13, %fy1;
    mul.rn.f32 %fy2, %fa2, %fw2; fma.rn.f32 %fy2, %fb2, %fw6, %fy2; fma.rn.f32 %fy2, %fc2, %fw10, %fy2; fma.rn.f32 %fy2, %fd2, %fw14, %fy2;
    mul.rn.f32 %fy3, %fa3, %fw3; fma.rn.f32 %fy3, %fb3, %fw7, %fy3; fma.rn.f32 %fy3, %fc3, %fw11, %fy3; fma.rn.f32 %fy3, %fd3, %fw15, %fy3;
    mul.rn.f32 %ft0, %fy0, 0fBFB8AA3B; ex2.approx.f32 %ft0, %ft0; add.rn.f32 %ft0, %ft0, 1.0; rcp.approx.f32 %ft0, %ft0; mul.rn.f32 %fy0, %fy0, %ft0;
    mul.rn.f32 %ft1, %fy1, 0fBFB8AA3B; ex2.approx.f32 %ft1, %ft1; add.rn.f32 %ft1, %ft1, 1.0; rcp.approx.f32 %ft1, %ft1; mul.rn.f32 %fy1, %fy1, %ft1;
    mul.rn.f32 %ft2, %fy2, 0fBFB8AA3B; ex2.approx.f32 %ft2, %ft2; add.rn.f32 %ft2, %ft2, 1.0; rcp.approx.f32 %ft2, %ft2; mul.rn.f32 %fy2, %fy2, %ft2;
    mul.rn.f32 %ft3, %fy3, 0fBFB8AA3B; ex2.approx.f32 %ft3, %ft3; add.rn.f32 %ft3, %ft3, 1.0; rcp.approx.f32 %ft3, %ft3; mul.rn.f32 %fy3, %fy3, %ft3;
    st.global.v4.f32 [%rd12], {%fy0, %fy1, %fy2, %fy3};

L_CVPP4_EXIT:
    // @PDL_LAUNCH
    ret;
}

// ============================================================================
// Wave S6-D9B: q4_conv1d_silu_par_v4_f32
//   Vectorized 4-channel v4.f32 + 2-token unrolled 2D single-slot conv1d+SiLU.
//   Requires C % 512 == 0. 0-ULP bit-exact with q4_conv1d_silu_par_f32.
//   Grid: (C/512, ceil(M/32), 1), Block: (128, 1, 1). PDL-safe.
// ============================================================================
.visible .entry q4_conv1d_silu_par_v4_f32(
    .param .u64 p_in,
    .param .u64 p_state,
    .param .u64 p_w_bf16,
    .param .u64 p_out,
    .param .u32 p_M,
    .param .u32 p_C
)
{
    .reg .pred %p<5>;
    .reg .u32  %r<20>;
    .reg .u64  %rd<20>;
    .reg .f32  %fw<16>, %fa<4>, %fb<4>, %fc<4>, %fd<4>, %fe<4>, %fy<4>, %fz<4>, %ft<4>;

    ld.param.u64 %rd0, [p_in];
    ld.param.u64 %rd1, [p_state];
    ld.param.u64 %rd2, [p_w_bf16];
    ld.param.u64 %rd3, [p_out];
    ld.param.u32 %r0,  [p_M];
    ld.param.u32 %r1,  [p_C];

    mov.u32 %r2, %ctaid.x; shl.b32 %r2, %r2, 7; mov.u32 %r3, %tid.x; add.u32 %r2, %r2, %r3;
    shl.b32 %r2, %r2, 2;
    setp.ge.u32 %p0, %r2, %r1;
    cvt.u64.u32 %rd4, %r2;
    shl.b64 %rd5, %rd4, 3; add.u64 %rd5, %rd2, %rd5;
    mov.u32 %r4, 0; mov.u32 %r5, 0; mov.u32 %r6, 0; mov.u32 %r18, 0;
    @!%p0 ld.global.nc.v4.u32 {%r4, %r5, %r6, %r18}, [%rd5 + 0];
    shl.b32 %r19, %r4,  16; mov.b32 %fw0,  %r19; and.b32 %r19, %r4,  0xFFFF0000; mov.b32 %fw4,  %r19;
    shl.b32 %r19, %r5,  16; mov.b32 %fw8,  %r19; and.b32 %r19, %r5,  0xFFFF0000; mov.b32 %fw12, %r19;
    shl.b32 %r19, %r6,  16; mov.b32 %fw1,  %r19; and.b32 %r19, %r6,  0xFFFF0000; mov.b32 %fw5,  %r19;
    shl.b32 %r19, %r18, 16; mov.b32 %fw9,  %r19; and.b32 %r19, %r18, 0xFFFF0000; mov.b32 %fw13, %r19;
    mov.u32 %r4, 0; mov.u32 %r5, 0; mov.u32 %r6, 0; mov.u32 %r18, 0;
    @!%p0 ld.global.nc.v4.u32 {%r4, %r5, %r6, %r18}, [%rd5 + 16];
    shl.b32 %r19, %r4,  16; mov.b32 %fw2,  %r19; and.b32 %r19, %r4,  0xFFFF0000; mov.b32 %fw6,  %r19;
    shl.b32 %r19, %r5,  16; mov.b32 %fw10, %r19; and.b32 %r19, %r5,  0xFFFF0000; mov.b32 %fw14, %r19;
    shl.b32 %r19, %r6,  16; mov.b32 %fw3,  %r19; and.b32 %r19, %r6,  0xFFFF0000; mov.b32 %fw7,  %r19;
    shl.b32 %r19, %r18, 16; mov.b32 %fw11, %r19; and.b32 %r19, %r18, 0xFFFF0000; mov.b32 %fw15, %r19;

    mov.u32 %r8, %ctaid.y; shl.b32 %r8, %r8, 5;

    // @PDL_WAIT
    @%p0 bra L_CVP4_EXIT;
    setp.ge.u32 %p0, %r8, %r0;
    @%p0 bra L_CVP4_EXIT;
    add.u32 %r9, %r8, 32; min.u32 %r9, %r9, %r0;

    cvt.u64.u32 %rd6, %r1; shl.b64 %rd6, %rd6, 2;
    shl.b64 %rd16, %rd6, 1;
    shl.b64 %rd7, %rd4, 2;

    setp.eq.u32 %p1, %r8, 0;
    @!%p1 bra L_CVP4_HALO;
    add.u64 %rd8, %rd1, %rd7;
    ld.global.v4.f32 {%fa0, %fa1, %fa2, %fa3}, [%rd8]; add.u64 %rd8, %rd8, %rd6;
    ld.global.v4.f32 {%fb0, %fb1, %fb2, %fb3}, [%rd8]; add.u64 %rd8, %rd8, %rd6;
    ld.global.v4.f32 {%fc0, %fc1, %fc2, %fc3}, [%rd8];
    bra L_CVP4_RUN;

L_CVP4_HALO:
    sub.u32 %r10, %r8, 3;
    mul.wide.u32 %rd8, %r10, %r1; shl.b64 %rd8, %rd8, 2; add.u64 %rd8, %rd0, %rd8; add.u64 %rd8, %rd8, %rd7;
    ld.global.v4.f32 {%fa0, %fa1, %fa2, %fa3}, [%rd8]; add.u64 %rd8, %rd8, %rd6;
    ld.global.v4.f32 {%fb0, %fb1, %fb2, %fb3}, [%rd8]; add.u64 %rd8, %rd8, %rd6;
    ld.global.v4.f32 {%fc0, %fc1, %fc2, %fc3}, [%rd8];

L_CVP4_RUN:
    mul.wide.u32 %rd10, %r8, %r1; shl.b64 %rd10, %rd10, 2; add.u64 %rd10, %rd10, %rd7;
    add.u64 %rd11, %rd0, %rd10;
    add.u64 %rd12, %rd3, %rd10;
    mov.u32 %r7, %r8;
L_CVP4_LOOP2:
    add.u32 %r17, %r7, 1;
    setp.ge.u32 %p2, %r17, %r9;
    @%p2 bra L_CVP4_TAIL;
    add.u64 %rd17, %rd11, %rd6;
    ld.global.v4.f32 {%fd0, %fd1, %fd2, %fd3}, [%rd11];
    ld.global.v4.f32 {%fe0, %fe1, %fe2, %fe3}, [%rd17];

    mul.rn.f32 %fy0, %fa0, %fw0; fma.rn.f32 %fy0, %fb0, %fw4, %fy0; fma.rn.f32 %fy0, %fc0, %fw8,  %fy0; fma.rn.f32 %fy0, %fd0, %fw12, %fy0;
    mul.rn.f32 %fy1, %fa1, %fw1; fma.rn.f32 %fy1, %fb1, %fw5, %fy1; fma.rn.f32 %fy1, %fc1, %fw9,  %fy1; fma.rn.f32 %fy1, %fd1, %fw13, %fy1;
    mul.rn.f32 %fy2, %fa2, %fw2; fma.rn.f32 %fy2, %fb2, %fw6, %fy2; fma.rn.f32 %fy2, %fc2, %fw10, %fy2; fma.rn.f32 %fy2, %fd2, %fw14, %fy2;
    mul.rn.f32 %fy3, %fa3, %fw3; fma.rn.f32 %fy3, %fb3, %fw7, %fy3; fma.rn.f32 %fy3, %fc3, %fw11, %fy3; fma.rn.f32 %fy3, %fd3, %fw15, %fy3;
    mul.rn.f32 %ft0, %fy0, 0fBFB8AA3B; ex2.approx.f32 %ft0, %ft0; add.rn.f32 %ft0, %ft0, 1.0; rcp.approx.f32 %ft0, %ft0; mul.rn.f32 %fy0, %fy0, %ft0;
    mul.rn.f32 %ft1, %fy1, 0fBFB8AA3B; ex2.approx.f32 %ft1, %ft1; add.rn.f32 %ft1, %ft1, 1.0; rcp.approx.f32 %ft1, %ft1; mul.rn.f32 %fy1, %fy1, %ft1;
    mul.rn.f32 %ft2, %fy2, 0fBFB8AA3B; ex2.approx.f32 %ft2, %ft2; add.rn.f32 %ft2, %ft2, 1.0; rcp.approx.f32 %ft2, %ft2; mul.rn.f32 %fy2, %fy2, %ft2;
    mul.rn.f32 %ft3, %fy3, 0fBFB8AA3B; ex2.approx.f32 %ft3, %ft3; add.rn.f32 %ft3, %ft3, 1.0; rcp.approx.f32 %ft3, %ft3; mul.rn.f32 %fy3, %fy3, %ft3;
    st.global.v4.f32 [%rd12], {%fy0, %fy1, %fy2, %fy3};

    mul.rn.f32 %fz0, %fb0, %fw0; fma.rn.f32 %fz0, %fc0, %fw4, %fz0; fma.rn.f32 %fz0, %fd0, %fw8,  %fz0; fma.rn.f32 %fz0, %fe0, %fw12, %fz0;
    mul.rn.f32 %fz1, %fb1, %fw1; fma.rn.f32 %fz1, %fc1, %fw5, %fz1; fma.rn.f32 %fz1, %fd1, %fw9,  %fz1; fma.rn.f32 %fz1, %fe1, %fw13, %fz1;
    mul.rn.f32 %fz2, %fb2, %fw2; fma.rn.f32 %fz2, %fc2, %fw6, %fz2; fma.rn.f32 %fz2, %fd2, %fw10, %fz2; fma.rn.f32 %fz2, %fe2, %fw14, %fz2;
    mul.rn.f32 %fz3, %fb3, %fw3; fma.rn.f32 %fz3, %fc3, %fw7, %fz3; fma.rn.f32 %fz3, %fd3, %fw11, %fz3; fma.rn.f32 %fz3, %fe3, %fw15, %fz3;
    mul.rn.f32 %ft0, %fz0, 0fBFB8AA3B; ex2.approx.f32 %ft0, %ft0; add.rn.f32 %ft0, %ft0, 1.0; rcp.approx.f32 %ft0, %ft0; mul.rn.f32 %fz0, %fz0, %ft0;
    mul.rn.f32 %ft1, %fz1, 0fBFB8AA3B; ex2.approx.f32 %ft1, %ft1; add.rn.f32 %ft1, %ft1, 1.0; rcp.approx.f32 %ft1, %ft1; mul.rn.f32 %fz1, %fz1, %ft1;
    mul.rn.f32 %ft2, %fz2, 0fBFB8AA3B; ex2.approx.f32 %ft2, %ft2; add.rn.f32 %ft2, %ft2, 1.0; rcp.approx.f32 %ft2, %ft2; mul.rn.f32 %fz2, %fz2, %ft2;
    mul.rn.f32 %ft3, %fz3, 0fBFB8AA3B; ex2.approx.f32 %ft3, %ft3; add.rn.f32 %ft3, %ft3, 1.0; rcp.approx.f32 %ft3, %ft3; mul.rn.f32 %fz3, %fz3, %ft3;
    add.u64 %rd18, %rd12, %rd6;
    st.global.v4.f32 [%rd18], {%fz0, %fz1, %fz2, %fz3};

    mov.f32 %fa0, %fc0; mov.f32 %fa1, %fc1; mov.f32 %fa2, %fc2; mov.f32 %fa3, %fc3;
    mov.f32 %fb0, %fd0; mov.f32 %fb1, %fd1; mov.f32 %fb2, %fd2; mov.f32 %fb3, %fd3;
    mov.f32 %fc0, %fe0; mov.f32 %fc1, %fe1; mov.f32 %fc2, %fe2; mov.f32 %fc3, %fe3;
    add.u64 %rd11, %rd11, %rd16;
    add.u64 %rd12, %rd12, %rd16;
    add.u32 %r7, %r7, 2;
    bra L_CVP4_LOOP2;

L_CVP4_TAIL:
    setp.ge.u32 %p2, %r7, %r9;
    @%p2 bra L_CVP4_EXIT;
    ld.global.v4.f32 {%fd0, %fd1, %fd2, %fd3}, [%rd11];
    mul.rn.f32 %fy0, %fa0, %fw0; fma.rn.f32 %fy0, %fb0, %fw4, %fy0; fma.rn.f32 %fy0, %fc0, %fw8,  %fy0; fma.rn.f32 %fy0, %fd0, %fw12, %fy0;
    mul.rn.f32 %fy1, %fa1, %fw1; fma.rn.f32 %fy1, %fb1, %fw5, %fy1; fma.rn.f32 %fy1, %fc1, %fw9,  %fy1; fma.rn.f32 %fy1, %fd1, %fw13, %fy1;
    mul.rn.f32 %fy2, %fa2, %fw2; fma.rn.f32 %fy2, %fb2, %fw6, %fy2; fma.rn.f32 %fy2, %fc2, %fw10, %fy2; fma.rn.f32 %fy2, %fd2, %fw14, %fy2;
    mul.rn.f32 %fy3, %fa3, %fw3; fma.rn.f32 %fy3, %fb3, %fw7, %fy3; fma.rn.f32 %fy3, %fc3, %fw11, %fy3; fma.rn.f32 %fy3, %fd3, %fw15, %fy3;
    mul.rn.f32 %ft0, %fy0, 0fBFB8AA3B; ex2.approx.f32 %ft0, %ft0; add.rn.f32 %ft0, %ft0, 1.0; rcp.approx.f32 %ft0, %ft0; mul.rn.f32 %fy0, %fy0, %ft0;
    mul.rn.f32 %ft1, %fy1, 0fBFB8AA3B; ex2.approx.f32 %ft1, %ft1; add.rn.f32 %ft1, %ft1, 1.0; rcp.approx.f32 %ft1, %ft1; mul.rn.f32 %fy1, %fy1, %ft1;
    mul.rn.f32 %ft2, %fy2, 0fBFB8AA3B; ex2.approx.f32 %ft2, %ft2; add.rn.f32 %ft2, %ft2, 1.0; rcp.approx.f32 %ft2, %ft2; mul.rn.f32 %fy2, %fy2, %ft2;
    mul.rn.f32 %ft3, %fy3, 0fBFB8AA3B; ex2.approx.f32 %ft3, %ft3; add.rn.f32 %ft3, %ft3, 1.0; rcp.approx.f32 %ft3, %ft3; mul.rn.f32 %fy3, %fy3, %ft3;
    st.global.v4.f32 [%rd12], {%fy0, %fy1, %fy2, %fy3};

L_CVP4_EXIT:
    // @PDL_LAUNCH
    ret;
}

// ============================================================================
// Wave S6-D9B: q4_qsa_prep_q_pool_k_paged_pdl_f32
//   PDL-safe fused decode QSA Q-prep + K-pool/tail (preloads qnorm/knorm before wait).
//   0-ULP bit-exact with q4_qsa_prep_q_pool_k_paged_f32. Grid: (5, B, 1), Block: 128.
// ============================================================================
.visible .entry q4_qsa_prep_q_pool_k_paged_pdl_f32(
    .param .u64 p_qk_proj,
    .param .u64 p_raw_k_tail_base,
    .param .u64 p_w0,
    .param .u64 p_w1,
    .param .u64 p_cos,
    .param .u64 p_sin,
    .param .u64 p_q_out,
    .param .u64 p_k_pool_bf16,
    .param .u64 p_block_tables,
    .param .u64 p_slot_ids,
    .param .u64 p_pos_arr,
    .param .u32 p_max_blocks,
    .param .f32 p_eps
)
{
    .shared .align 4 .f32 s_vec[128];
    .shared .align 4 .f32 s_warp[4];
    .reg .pred %p<6>;
    .reg .b16  %h<3>;
    .reg .u32  %r<24>;
    .reg .u64  %rd<20>, %rd_nw, %rd_cs0, %rd_cs1;
    .reg .f32  %f<18>;

    ld.param.u64 %rd0,  [p_qk_proj];
    ld.param.u64 %rd1,  [p_raw_k_tail_base];
    ld.param.u64 %rd2,  [p_w0];
    ld.param.u64 %rd3,  [p_w1];
    ld.param.u64 %rd4,  [p_cos];
    ld.param.u64 %rd5,  [p_sin];
    ld.param.u64 %rd6,  [p_q_out];
    ld.param.u64 %rd7,  [p_k_pool_bf16];
    ld.param.u64 %rd8,  [p_block_tables];
    ld.param.u64 %rd9,  [p_slot_ids];
    ld.param.u64 %rd10, [p_pos_arr];
    ld.param.u32 %r16,  [p_max_blocks];
    ld.param.f32 %f14,  [p_eps];

    mov.u32 %r1, %ctaid.x;         // 0..3 = Q head, 4 = K pool/tail
    mov.u32 %r2, %ctaid.y;         // bi in 0..B-1
    mov.u32 %r3, %tid.x;           // d in 0..127
    shr.u32 %r4, %r3, 5;           // warp 0..3
    and.b32 %r5, %r3, 31;          // lane 0..31

    // Preload immutable qnorm (ctaid.x < 4) or knorm (ctaid.x == 4) BEFORE wait
    setp.eq.u32 %p0, %r1, 4;
    selp.u64 %rd_nw, %rd3, %rd2, %p0;
    cvt.u64.u32 %rd18, %r3; shl.b64 %rd18, %rd18, 1; add.u64 %rd_nw, %rd_nw, %rd18;
    ld.global.nc.u16 %r10, [%rd_nw]; shl.b32 %r10, %r10, 16; mov.b32 %f5, %r10;
    add.rn.f32 %f5, %f5, 1.0;

    cvt.u64.u32 %rd11, %r2; shl.b64 %rd11, %rd11, 2;

    // @PDL_WAIT
    add.u64 %rd12, %rd10, %rd11; ld.global.u32 %r7, [%rd12]; // cur_pos
    @%p0 bra L_QPFPP_K;

    // Q path (ctaid.x in 0..3)
    mul.lo.u32 %r8, %r2, 640; shl.b32 %r9, %r1, 7; add.u32 %r8, %r8, %r9; add.u32 %r8, %r8, %r3;
    cvt.u64.u32 %rd12, %r8; shl.b64 %rd12, %rd12, 2; add.u64 %rd12, %rd0, %rd12;
    ld.global.f32 %f0, [%rd12];

    mul.rn.f32 %f1, %f0, %f0;
    shfl.sync.bfly.b32 %f2, %f1, 16, 0x1f, 0xffffffff; add.rn.f32 %f1, %f1, %f2;
    shfl.sync.bfly.b32 %f2, %f1,  8, 0x1f, 0xffffffff; add.rn.f32 %f1, %f1, %f2;
    shfl.sync.bfly.b32 %f2, %f1,  4, 0x1f, 0xffffffff; add.rn.f32 %f1, %f1, %f2;
    shfl.sync.bfly.b32 %f2, %f1,  2, 0x1f, 0xffffffff; add.rn.f32 %f1, %f1, %f2;
    shfl.sync.bfly.b32 %f2, %f1,  1, 0x1f, 0xffffffff; add.rn.f32 %f1, %f1, %f2;
    setp.eq.u32 %p1, %r5, 0;
    mov.u64 %rd13, s_warp; cvt.u64.u32 %rd14, %r4; shl.b64 %rd14, %rd14, 2; add.u64 %rd13, %rd13, %rd14;
    @%p1 st.shared.f32 [%rd13], %f1;
    bar.sync 0;
    ld.shared.f32 %f1, [s_warp];     ld.shared.f32 %f2, [s_warp + 4];
    ld.shared.f32 %f3, [s_warp + 8]; ld.shared.f32 %f4, [s_warp + 12];
    add.rn.f32 %f1, %f1, %f2; add.rn.f32 %f3, %f3, %f4; add.rn.f32 %f1, %f1, %f3;
    mul.rn.f32 %f1, %f1, 0f3C000000; add.rn.f32 %f1, %f1, %f14; rsqrt.approx.f32 %f1, %f1;

    mul.rn.f32 %f0, %f0, %f1; mul.rn.f32 %f0, %f0, %f5;
    cvt.rn.bf16.f32 %h0, %f0; cvt.f32.bf16 %f0, %h0;

    mov.u64 %rd15, s_vec; cvt.u64.u32 %rd14, %r3; shl.b64 %rd14, %rd14, 2; add.u64 %rd15, %rd15, %rd14;
    st.shared.f32 [%rd15], %f0;
    bar.sync 0;

    setp.ge.u32 %p2, %r3, 32;
    @%p2 bra L_QPFPP_Q_DONE;
    shl.b32 %r11, %r7, 5; add.u32 %r11, %r11, %r3;
    cvt.u64.u32 %rd19, %r11; shl.b64 %rd19, %rd19, 2;
    add.u64 %rd_cs0, %rd4, %rd19; ld.global.nc.f32 %f6, [%rd_cs0];
    add.u64 %rd_cs1, %rd5, %rd19; ld.global.nc.f32 %f7, [%rd_cs1];
    ld.shared.f32 %f8, [%rd15]; ld.shared.f32 %f9, [%rd15 + 128];
    mul.rn.f32 %f10, %f8, %f6; neg.f32 %f11, %f9; fma.rn.f32 %f10, %f11, %f7, %f10;
    mul.rn.f32 %f11, %f9, %f6; fma.rn.f32 %f11, %f8, %f7, %f11;
    cvt.rn.bf16.f32 %h0, %f10; cvt.f32.bf16 %f10, %h0;
    cvt.rn.bf16.f32 %h1, %f11; cvt.f32.bf16 %f11, %h1;
    st.shared.f32 [%rd15],       %f10;
    st.shared.f32 [%rd15 + 128], %f11;

L_QPFPP_Q_DONE:
    bar.sync 0;
    ld.shared.f32 %f0, [%rd15];
    shl.b32 %r12, %r2, 9; shl.b32 %r13, %r1, 7; add.u32 %r12, %r12, %r13; add.u32 %r12, %r12, %r3;
    cvt.u64.u32 %rd16, %r12; shl.b64 %rd16, %rd16, 2; add.u64 %rd16, %rd6, %rd16;
    st.global.f32 [%rd16], %f0;
    bra L_QPFPP_EXIT;

    // K pool + tail path (ctaid.x == 4)
L_QPFPP_K:
    add.u64 %rd12, %rd9, %rd11; ld.global.u32 %r20, [%rd12]; // sid
    cvt.u64.u32 %rd13, %r20; shl.b64 %rd13, %rd13, 11; add.u64 %rd1, %rd1, %rd13;

    mul.lo.u32 %r8, %r2, 640; add.u32 %r8, %r8, 512; add.u32 %r8, %r8, %r3;
    cvt.u64.u32 %rd12, %r8; shl.b64 %rd12, %rd12, 2; add.u64 %rd12, %rd0, %rd12;
    ld.global.f32 %f3, [%rd12];

    and.b32 %r9, %r7, 3;
    setp.eq.u32 %p1, %r9, 3;
    @%p1 bra L_QPFPP_K_POOL;

    shl.b32 %r10, %r9, 7; add.u32 %r10, %r10, %r3;
    cvt.u64.u32 %rd14, %r10; shl.b64 %rd14, %rd14, 2; add.u64 %rd14, %rd1, %rd14;
    st.global.f32 [%rd14], %f3;
    bra L_QPFPP_EXIT;

L_QPFPP_K_POOL:
    cvt.u64.u32 %rd14, %r3; shl.b64 %rd14, %rd14, 2; add.u64 %rd14, %rd1, %rd14;
    ld.global.f32 %f0, [%rd14 +    0];
    ld.global.f32 %f1, [%rd14 +  512];
    ld.global.f32 %f2, [%rd14 + 1024];

    add.rn.f32 %f0, %f0, %f1; add.rn.f32 %f2, %f2, %f3; add.rn.f32 %f0, %f0, %f2;
    mul.rn.f32 %f0, %f0, 0f3E800000;
    cvt.rn.bf16.f32 %h0, %f0; cvt.f32.bf16 %f0, %h0;

    mul.rn.f32 %f4, %f0, %f0;
    shfl.sync.bfly.b32 %f6, %f4, 16, 0x1f, 0xffffffff; add.rn.f32 %f4, %f4, %f6;
    shfl.sync.bfly.b32 %f6, %f4,  8, 0x1f, 0xffffffff; add.rn.f32 %f4, %f4, %f6;
    shfl.sync.bfly.b32 %f6, %f4,  4, 0x1f, 0xffffffff; add.rn.f32 %f4, %f4, %f6;
    shfl.sync.bfly.b32 %f6, %f4,  2, 0x1f, 0xffffffff; add.rn.f32 %f4, %f4, %f6;
    shfl.sync.bfly.b32 %f6, %f4,  1, 0x1f, 0xffffffff; add.rn.f32 %f4, %f4, %f6;
    setp.eq.u32 %p2, %r5, 0;
    mov.u64 %rd13, s_warp; cvt.u64.u32 %rd15, %r4; shl.b64 %rd15, %rd15, 2; add.u64 %rd13, %rd13, %rd15;
    @%p2 st.shared.f32 [%rd13], %f4;
    bar.sync 0;
    ld.shared.f32 %f4, [s_warp];     ld.shared.f32 %f6, [s_warp + 4];
    ld.shared.f32 %f7, [s_warp + 8]; ld.shared.f32 %f8, [s_warp + 12];
    add.rn.f32 %f4, %f4, %f6; add.rn.f32 %f7, %f7, %f8; add.rn.f32 %f4, %f4, %f7;
    mul.rn.f32 %f4, %f4, 0f3C000000; add.rn.f32 %f4, %f4, %f14; rsqrt.approx.f32 %f4, %f4;

    mul.rn.f32 %f0, %f0, %f4; mul.rn.f32 %f0, %f0, %f5;
    cvt.rn.bf16.f32 %h0, %f0; cvt.f32.bf16 %f0, %h0;

    mov.u64 %rd15, s_vec; cvt.u64.u32 %rd14, %r3; shl.b64 %rd14, %rd14, 2; add.u64 %rd15, %rd15, %rd14;
    st.shared.f32 [%rd15], %f0;
    bar.sync 0;

    shr.u32 %r6, %r7, 2;
    shl.b32 %r10, %r6, 2;
    setp.ge.u32 %p3, %r3, 32;
    @%p3 bra L_QPFPP_K_ROPE_DONE;
    shl.b32 %r14, %r10, 5; add.u32 %r14, %r14, %r3;
    cvt.u64.u32 %rd19, %r14; shl.b64 %rd19, %rd19, 2;
    add.u64 %rd_cs0, %rd4, %rd19; ld.global.nc.f32 %f8, [%rd_cs0];
    add.u64 %rd_cs1, %rd5, %rd19; ld.global.nc.f32 %f9, [%rd_cs1];
    ld.shared.f32 %f10, [%rd15]; ld.shared.f32 %f11, [%rd15 + 128];
    mul.rn.f32 %f12, %f10, %f8; neg.f32 %f13, %f11; fma.rn.f32 %f12, %f13, %f9, %f12;
    mul.rn.f32 %f13, %f11, %f8; fma.rn.f32 %f13, %f10, %f9, %f13;
    st.shared.f32 [%rd15],       %f12;
    st.shared.f32 [%rd15 + 128], %f13;

L_QPFPP_K_ROPE_DONE:
    bar.sync 0;
    ld.shared.f32 %f0, [%rd15];
    cvt.rn.bf16.f32 %h2, %f0;

    shr.u32 %r15, %r6, 4;
    and.b32 %r12, %r6, 15;
    mul.lo.u32 %r11, %r20, %r16; add.u32 %r11, %r11, %r15;
    cvt.u64.u32 %rd16, %r11; shl.b64 %rd16, %rd16, 2; add.u64 %rd16, %rd8, %rd16;
    ld.global.u32 %r13, [%rd16];
    cvt.u64.u32 %rd17, %r13; shl.b64 %rd17, %rd17, 12;
    cvt.u64.u32 %rd16, %r12; shl.b64 %rd16, %rd16, 8; add.u64 %rd17, %rd17, %rd16;
    cvt.u64.u32 %rd16, %r3;  shl.b64 %rd16, %rd16, 1; add.u64 %rd17, %rd17, %rd16;
    add.u64 %rd17, %rd7, %rd17;
    st.global.b16 [%rd17], %h2;

L_QPFPP_EXIT:
    // @PDL_LAUNCH
    ret;
}

// ============================================================================
// Wave S6-D9B + C3-W0: q4_qsa_scores_pdl_f32
//   PDL-safe grid-stride QSA indexer scorer with register-preloaded Q[4, 128].
//   Eliminates O(max_seq/4) empty CTAs at large max_seq (48x fewer CTAs at 48K).
//   0-ULP bit-exact with q4_qsa_scores_f32. Grid: (min((stride+3)/4, 64), tile_m, 1), Block: 128.
// ============================================================================
.visible .entry q4_qsa_scores_pdl_f32(
    .param .u64 p_q,
    .param .u64 p_k_comp_bf16,
    .param .u64 p_block_tables,
    .param .u64 p_slot_ids,
    .param .u64 p_pos_arr,
    .param .u64 p_scores,
    .param .u32 p_row_off,
    .param .u32 p_score_stride,
    .param .u32 p_max_blocks,
    .param .u32 p_is_batched,
    .param .u32 p_topk
)
{
    .reg .pred %p<6>;
    .reg .b16 %h<4>;
    .reg .u32 %r<26>;
    .reg .u64 %rd<16>;
    .reg .f32 %k<4>;
    .reg .f32 %q<16>;
    .reg .f32 %f<4>;

    ld.param.u64 %rd0, [p_q];
    ld.param.u64 %rd1, [p_k_comp_bf16];
    ld.param.u64 %rd2, [p_block_tables];
    ld.param.u64 %rd3, [p_slot_ids];
    ld.param.u64 %rd4, [p_pos_arr];
    ld.param.u64 %rd5, [p_scores];
    ld.param.u32 %r0,  [p_row_off];
    ld.param.u32 %r1,  [p_score_stride];
    ld.param.u32 %r2,  [p_max_blocks];
    ld.param.u32 %r3,  [p_is_batched];
    ld.param.u32 %r21, [p_topk];

    mov.u32 %r4, %tid.x;
    shr.u32 %r5, %r4, 5;
    and.b32 %r6, %r4, 31;
    mov.u32 %r7, %ctaid.x; shl.b32 %r7, %r7, 2; add.u32 %r7, %r7, %r5;
    mov.u32 %r22, %nctaid.x; shl.b32 %r22, %r22, 2;
    mov.u32 %r8, %ctaid.y;
    add.u32 %r9, %r0, %r8;

    // @PDL_WAIT
    setp.ne.u32 %p1, %r3, 0;
    selp.u32 %r10, %r9, 0, %p1;
    cvt.u64.u32 %rd6, %r10; shl.b64 %rd6, %rd6, 2;
    add.u64 %rd7, %rd4, %rd6; ld.global.u32 %r11, [%rd7];
    @!%p1 add.u32 %r11, %r11, %r9;
    add.u32 %r12, %r11, 1;
    shr.u32 %r12, %r12, 2;
    setp.le.u32 %p2, %r12, %r21;
    @%p2 bra L_QSP_EX;
    min.u32 %r23, %r12, %r1;
    setp.ge.u32 %p3, %r7, %r23;
    @%p3 bra L_QSP_EX;

    // Pre-load Q[global_row, 0..3, lane*4..lane*4+3] ONCE into %q0..15
    shl.b32 %r13, %r9, 9;
    shl.b32 %r14, %r6, 2;
    add.u32 %r13, %r13, %r14;
    cvt.u64.u32 %rd10, %r13; shl.b64 %rd10, %rd10, 2; add.u64 %rd10, %rd0, %rd10;
    ld.global.v4.f32 {%q0,  %q1,  %q2,  %q3},  [%rd10 +    0];
    ld.global.v4.f32 {%q4,  %q5,  %q6,  %q7},  [%rd10 +  512];
    ld.global.v4.f32 {%q8,  %q9,  %q10, %q11}, [%rd10 + 1024];
    ld.global.v4.f32 {%q12, %q13, %q14, %q15}, [%rd10 + 1536];

    // Precompute paged block-table row ptr and scores row ptr ONCE
    setp.ne.u64 %p4, %rd2, 0;
    mov.u64 %rd12, 0;
    @%p4 add.u64 %rd7, %rd3, %rd6;
    @%p4 ld.global.u32 %r15, [%rd7];
    @%p4 mul.lo.u32 %r18, %r15, %r2;
    @%p4 cvt.u64.u32 %rd12, %r18;
    @%p4 shl.b64 %rd12, %rd12, 2;
    @%p4 add.u64 %rd12, %rd2, %rd12;
    mul.wide.u32 %rd13, %r8, %r1; shl.b64 %rd13, %rd13, 2; add.u64 %rd13, %rd5, %rd13;
    shl.b32 %r24, %r6, 3;
    cvt.u64.u32 %rd14, %r24;
    setp.eq.u32 %p5, %r6, 0;

L_QSP_BLOOP:
    @%p4 bra L_QSP_PAGED_K;
    shl.b32 %r13, %r7, 7;
    add.u32 %r13, %r13, %r14;
    cvt.u64.u32 %rd8, %r13; shl.b64 %rd8, %rd8, 1; add.u64 %rd8, %rd1, %rd8;
    bra L_QSP_LOAD_K;

L_QSP_PAGED_K:
    shr.u32 %r16, %r7, 4;
    and.b32 %r17, %r7, 15;
    cvt.u64.u32 %rd9, %r16; shl.b64 %rd9, %rd9, 2; add.u64 %rd9, %rd12, %rd9;
    ld.global.u32 %r19, [%rd9];
    cvt.u64.u32 %rd8, %r19; shl.b64 %rd8, %rd8, 12;
    cvt.u64.u32 %rd9, %r17; shl.b64 %rd9, %rd9, 8; add.u64 %rd8, %rd8, %rd9;
    add.u64 %rd8, %rd8, %rd14;
    add.u64 %rd8, %rd1, %rd8;

L_QSP_LOAD_K:
    ld.global.v4.b16 {%h0, %h1, %h2, %h3}, [%rd8];
    cvt.f32.bf16 %k0, %h0;
    cvt.f32.bf16 %k1, %h1;
    cvt.f32.bf16 %k2, %h2;
    cvt.f32.bf16 %k3, %h3;

    // Head 0
    mul.rn.f32 %f1, %q0, %k0; fma.rn.f32 %f1, %q1, %k1, %f1; fma.rn.f32 %f1, %q2, %k2, %f1; fma.rn.f32 %f1, %q3, %k3, %f1;
    shfl.sync.bfly.b32 %f2, %f1, 16, 0x1f, 0xffffffff; add.rn.f32 %f1, %f1, %f2;
    shfl.sync.bfly.b32 %f2, %f1,  8, 0x1f, 0xffffffff; add.rn.f32 %f1, %f1, %f2;
    shfl.sync.bfly.b32 %f2, %f1,  4, 0x1f, 0xffffffff; add.rn.f32 %f1, %f1, %f2;
    shfl.sync.bfly.b32 %f2, %f1,  2, 0x1f, 0xffffffff; add.rn.f32 %f1, %f1, %f2;
    shfl.sync.bfly.b32 %f2, %f1,  1, 0x1f, 0xffffffff; add.rn.f32 %f1, %f1, %f2;
    max.f32 %f1, %f1, 0.0; add.rn.f32 %f0, 0.0, %f1;

    // Head 1
    mul.rn.f32 %f1, %q4, %k0; fma.rn.f32 %f1, %q5, %k1, %f1; fma.rn.f32 %f1, %q6, %k2, %f1; fma.rn.f32 %f1, %q7, %k3, %f1;
    shfl.sync.bfly.b32 %f2, %f1, 16, 0x1f, 0xffffffff; add.rn.f32 %f1, %f1, %f2;
    shfl.sync.bfly.b32 %f2, %f1,  8, 0x1f, 0xffffffff; add.rn.f32 %f1, %f1, %f2;
    shfl.sync.bfly.b32 %f2, %f1,  4, 0x1f, 0xffffffff; add.rn.f32 %f1, %f1, %f2;
    shfl.sync.bfly.b32 %f2, %f1,  2, 0x1f, 0xffffffff; add.rn.f32 %f1, %f1, %f2;
    shfl.sync.bfly.b32 %f2, %f1,  1, 0x1f, 0xffffffff; add.rn.f32 %f1, %f1, %f2;
    max.f32 %f1, %f1, 0.0; add.rn.f32 %f0, %f0, %f1;

    // Head 2
    mul.rn.f32 %f1, %q8, %k0; fma.rn.f32 %f1, %q9, %k1, %f1; fma.rn.f32 %f1, %q10, %k2, %f1; fma.rn.f32 %f1, %q11, %k3, %f1;
    shfl.sync.bfly.b32 %f2, %f1, 16, 0x1f, 0xffffffff; add.rn.f32 %f1, %f1, %f2;
    shfl.sync.bfly.b32 %f2, %f1,  8, 0x1f, 0xffffffff; add.rn.f32 %f1, %f1, %f2;
    shfl.sync.bfly.b32 %f2, %f1,  4, 0x1f, 0xffffffff; add.rn.f32 %f1, %f1, %f2;
    shfl.sync.bfly.b32 %f2, %f1,  2, 0x1f, 0xffffffff; add.rn.f32 %f1, %f1, %f2;
    shfl.sync.bfly.b32 %f2, %f1,  1, 0x1f, 0xffffffff; add.rn.f32 %f1, %f1, %f2;
    max.f32 %f1, %f1, 0.0; add.rn.f32 %f0, %f0, %f1;

    // Head 3
    mul.rn.f32 %f1, %q12, %k0; fma.rn.f32 %f1, %q13, %k1, %f1; fma.rn.f32 %f1, %q14, %k2, %f1; fma.rn.f32 %f1, %q15, %k3, %f1;
    shfl.sync.bfly.b32 %f2, %f1, 16, 0x1f, 0xffffffff; add.rn.f32 %f1, %f1, %f2;
    shfl.sync.bfly.b32 %f2, %f1,  8, 0x1f, 0xffffffff; add.rn.f32 %f1, %f1, %f2;
    shfl.sync.bfly.b32 %f2, %f1,  4, 0x1f, 0xffffffff; add.rn.f32 %f1, %f1, %f2;
    shfl.sync.bfly.b32 %f2, %f1,  2, 0x1f, 0xffffffff; add.rn.f32 %f1, %f1, %f2;
    shfl.sync.bfly.b32 %f2, %f1,  1, 0x1f, 0xffffffff; add.rn.f32 %f1, %f1, %f2;
    max.f32 %f1, %f1, 0.0; add.rn.f32 %f0, %f0, %f1;

    mul.rn.f32 %f0, %f0, 0f3DB504F3;
    @%p5 cvt.u64.u32 %rd11, %r7;
    @%p5 shl.b64 %rd11, %rd11, 2;
    @%p5 add.u64 %rd11, %rd13, %rd11;
    @%p5 st.global.f32 [%rd11], %f0;

    add.u32 %r7, %r7, %r22;
    setp.lt.u32 %p0, %r7, %r23;
    @%p0 bra L_QSP_BLOOP;

L_QSP_EX:
    // @PDL_LAUNCH
    ret;
}

// ============================================================================
// Wave S6-D9B: q4_qsa_topk_radix_smem_pdl_f32
//   PDL-safe SMEM-cached 3-pass radix Top-K. 0-ULP bit-exact with q4_qsa_topk_radix_smem_f32.
//   Grid: (tile_m, 1, 1), Block: (256, 1, 1), Dynamic SMEM: 8192 + round_up(stride,256)*4 B.
// ============================================================================
.visible .entry q4_qsa_topk_radix_smem_pdl_f32(
    .param .u64 p_scores,
    .param .u64 p_out_idx,
    .param .u64 p_pos_arr,
    .param .u32 p_row_off,
    .param .u32 p_score_stride,
    .param .u32 p_topk,
    .param .u32 p_is_batched
)
{
    .shared .align 16 .u32 s_w[8];
    .shared .align 16 .u32 s_thresh[2];
    .reg .pred %p<9>;
    .reg .u32  %r<48>;
    .reg .s32  %rs<2>;
    .reg .u64  %rd<14>;

    ld.param.u64 %rd0, [p_scores];
    ld.param.u64 %rd1, [p_out_idx];
    ld.param.u64 %rd8, [p_pos_arr];
    ld.param.u32 %r0,  [p_row_off];
    ld.param.u32 %r1,  [p_score_stride];
    ld.param.u32 %r3,  [p_topk];
    ld.param.u32 %r4,  [p_is_batched];

    mov.u32 %r5, %ctaid.x;
    add.u32 %r36, %r0, %r5;
    mov.u32 %r6, %tid.x;
    shr.u32 %r7, %r6, 5;
    and.b32 %r8, %r6, 31;

    setp.ne.u32 %p0, %r4, 0;
    selp.u32 %r37, %r36, 0, %p0;
    cvt.u64.u32 %rd2, %r37; shl.b64 %rd2, %rd2, 2; add.u64 %rd2, %rd8, %rd2;

    // @PDL_WAIT
    ld.global.u32 %r9, [%rd2];
    @!%p0 add.u32 %r9, %r9, %r36;
    add.u32 %r9, %r9, 1;
    shr.u32 %r9, %r9, 2;
    min.u32 %r9, %r9, %r1;

    setp.le.u32 %p0, %r9, %r3;
    @%p0 bra L_QTSP_EX;
    mov.u32 %r10, %r3;

    mul.wide.u32 %rd2, %r5, %r1; shl.b64 %rd2, %rd2, 2; add.u64 %rd2, %rd0, %rd2;
    mul.wide.u32 %rd3, %r5, %r3; shl.b64 %rd3, %rd3, 2; add.u64 %rd3, %rd1, %rd3;

    mov.u64 %rd4, s_w; cvt.u64.u32 %rd5, %r7; shl.b64 %rd5, %rd5, 2; add.u64 %rd5, %rd4, %rd5;
    mov.u64 %rd9, s_dyn;
    add.u64 %rd10, %rd9, 8192;
    mov.u64 %rd11, s_thresh;

    mov.u32 %r40, 0;
    cvt.u64.u32 %rd6, %r6; shl.b64 %rd6, %rd6, 2; add.u64 %rd6, %rd9, %rd6;
    st.shared.u32 [%rd6 +    0], %r40; st.shared.u32 [%rd6 + 1024], %r40;
    st.shared.u32 [%rd6 + 2048], %r40; st.shared.u32 [%rd6 + 3072], %r40;
    st.shared.u32 [%rd6 + 4096], %r40; st.shared.u32 [%rd6 + 5120], %r40;
    st.shared.u32 [%rd6 + 6144], %r40; st.shared.u32 [%rd6 + 7168], %r40;
    bar.sync 0;

    mov.u32 %r12, 0;
    mov.u32 %r39, 0;
    mov.u32 %r22, %r10;
    mov.u32 %r16, %r6;
L_QTSP_P1_SCAN:
    setp.ge.u32 %p1, %r16, %r9;
    @%p1 bra L_QTSP_P1_DONE;
    cvt.u64.u32 %rd7, %r16; shl.b64 %rd7, %rd7, 2;
    add.u64 %rd12, %rd2, %rd7;
    ld.global.u32 %r17, [%rd12];
    mov.b32 %rs0, %r17; shr.s32 %rs1, %rs0, 31; mov.b32 %r18, %rs1;
    or.b32 %r18, %r18, 0x80000000; xor.b32 %r17, %r17, %r18;
    add.u64 %rd13, %rd10, %rd7;
    st.shared.u32 [%rd13], %r17;
    setp.gt.u32 %p2, %r17, 0x007FFFFF;
    @!%p2 bra L_QTSP_P1_NXT;
    shr.u32 %r42, %r17, 21;
    cvt.u64.u32 %rd12, %r42; shl.b64 %rd12, %rd12, 2; add.u64 %rd12, %rd9, %rd12;
    atom.shared.add.u32 %r43, [%rd12], 1;
L_QTSP_P1_NXT:
    add.u32 %r16, %r16, 256;
    bra L_QTSP_P1_SCAN;

L_QTSP_P1_DONE:
    mov.u32 %r38, 21;
    mov.u32 %r44, 2047;
    mov.u32 %r45, 8;
    bra L_QTSP_REDUCE;

L_QTSP_SMEM_PASS:
    st.shared.u32 [%rd6 +    0], %r40; st.shared.u32 [%rd6 + 1024], %r40;
    st.shared.u32 [%rd6 + 2048], %r40; st.shared.u32 [%rd6 + 3072], %r40;
    setp.eq.u32 %p1, %r45, 8;
    @%p1 st.shared.u32 [%rd6 + 4096], %r40; @%p1 st.shared.u32 [%rd6 + 5120], %r40;
    @%p1 st.shared.u32 [%rd6 + 6144], %r40; @%p1 st.shared.u32 [%rd6 + 7168], %r40;
    bar.sync 0;

    mov.u32 %r16, %r6;
L_QTSP_SM_SCAN:
    setp.ge.u32 %p1, %r16, %r9;
    @%p1 bra L_QTSP_REDUCE;
    cvt.u64.u32 %rd7, %r16; shl.b64 %rd7, %rd7, 2; add.u64 %rd13, %rd10, %rd7;
    ld.shared.u32 %r17, [%rd13];
    setp.gt.u32 %p2, %r17, 0x007FFFFF;
    and.b32 %r41, %r17, %r39;
    setp.eq.u32 %p3, %r41, %r12;
    and.pred %p2, %p2, %p3;
    @!%p2 bra L_QTSP_SM_NXT;
    shr.u32 %r42, %r17, %r38;
    and.b32 %r42, %r42, %r44;
    cvt.u64.u32 %rd12, %r42; shl.b64 %rd12, %rd12, 2; add.u64 %rd12, %rd9, %rd12;
    atom.shared.add.u32 %r43, [%rd12], 1;
L_QTSP_SM_NXT:
    add.u32 %r16, %r16, 256;
    bra L_QTSP_SM_SCAN;

L_QTSP_REDUCE:
    bar.sync 0;
    mul.lo.u32 %r41, %r6, %r45;
    sub.u32 %r41, %r44, %r41;
    mov.u32 %r15, 0;
    mov.u32 %r31, 0;
L_QTSP_SUMG:
    setp.ge.u32 %p2, %r31, %r45;
    @%p2 bra L_QTSP_SUMG_DONE;
    sub.u32 %r42, %r41, %r31;
    cvt.u64.u32 %rd12, %r42; shl.b64 %rd12, %rd12, 2; add.u64 %rd12, %rd9, %rd12;
    ld.shared.u32 %r43, [%rd12];
    add.u32 %r15, %r15, %r43;
    add.u32 %r31, %r31, 1;
    bra L_QTSP_SUMG;
L_QTSP_SUMG_DONE:
    mov.u32 %r42, %r15;
    shfl.sync.up.b32 %r19, %r15,  1, 0, 0xffffffff; setp.ge.u32 %p2, %r8,  1; @%p2 add.u32 %r15, %r15, %r19;
    shfl.sync.up.b32 %r19, %r15,  2, 0, 0xffffffff; setp.ge.u32 %p2, %r8,  2; @%p2 add.u32 %r15, %r15, %r19;
    shfl.sync.up.b32 %r19, %r15,  4, 0, 0xffffffff; setp.ge.u32 %p2, %r8,  4; @%p2 add.u32 %r15, %r15, %r19;
    shfl.sync.up.b32 %r19, %r15,  8, 0, 0xffffffff; setp.ge.u32 %p2, %r8,  8; @%p2 add.u32 %r15, %r15, %r19;
    shfl.sync.up.b32 %r19, %r15, 16, 0, 0xffffffff; setp.ge.u32 %p2, %r8, 16; @%p2 add.u32 %r15, %r15, %r19;
    setp.eq.u32 %p2, %r8, 31;
    @%p2 st.shared.u32 [%rd5], %r15;
    setp.eq.u32 %p3, %r6, 0;
    @%p3 st.shared.u32 [%rd11 + 0], %r40;
    @%p3 st.shared.u32 [%rd11 + 4], %r40;
    bar.sync 0;

    mov.u32 %r20, 0;
    mov.u32 %r31, 0;
L_QTSP_WP:
    setp.ge.u32 %p2, %r31, %r7;
    @%p2 bra L_QTSP_WP_DONE;
    cvt.u64.u32 %rd12, %r31; shl.b64 %rd12, %rd12, 2; add.u64 %rd12, %rd4, %rd12;
    ld.shared.u32 %r32, [%rd12];
    add.u32 %r20, %r20, %r32;
    add.u32 %r31, %r31, 1;
    bra L_QTSP_WP;
L_QTSP_WP_DONE:
    add.u32 %r15, %r15, %r20;
    sub.u32 %r20, %r15, %r42;
    setp.lt.u32 %p2, %r20, %r22;
    setp.ge.u32 %p3, %r15, %r22;
    and.pred %p2, %p2, %p3;
    @!%p2 bra L_QTSP_FIND_DONE;
    mov.u32 %r31, 0;
L_QTSP_FIND:
    setp.ge.u32 %p3, %r31, %r45;
    @%p3 bra L_QTSP_FIND_DONE;
    sub.u32 %r42, %r41, %r31;
    cvt.u64.u32 %rd12, %r42; shl.b64 %rd12, %rd12, 2; add.u64 %rd12, %rd9, %rd12;
    ld.shared.u32 %r43, [%rd12];
    add.u32 %r15, %r20, %r43;
    setp.ge.u32 %p4, %r15, %r22;
    @%p4 sub.u32 %r43, %r22, %r20;
    @%p4 st.shared.u32 [%rd11 + 0], %r42;
    @%p4 st.shared.u32 [%rd11 + 4], %r43;
    @%p4 bra L_QTSP_FIND_DONE;
    mov.u32 %r20, %r15;
    add.u32 %r31, %r31, 1;
    bra L_QTSP_FIND;
L_QTSP_FIND_DONE:
    bar.sync 0;

    ld.shared.u32 %r41, [%rd11 + 0];
    ld.shared.u32 %r22, [%rd11 + 4];
    shl.b32 %r41, %r41, %r38;
    or.b32 %r12, %r12, %r41;
    shl.b32 %r43, %r44, %r38;
    or.b32 %r39, %r39, %r43;
    bar.sync 0;

    setp.eq.u32 %p2, %r38, 0;
    @%p2 bra L_QTSP_EMIT_INIT;
    setp.eq.u32 %p3, %r38, 21;
    @%p3 mov.u32 %r38, 10;
    @%p3 mov.u32 %r44, 2047;
    @%p3 mov.u32 %r45, 8;
    @!%p3 mov.u32 %r38, 0;
    @!%p3 mov.u32 %r44, 1023;
    @!%p3 mov.u32 %r45, 4;
    bra L_QTSP_SMEM_PASS;

L_QTSP_EMIT_INIT:
    mov.u32 %r23, %lanemask_lt;
    mov.u32 %r24, 0;
    mov.u32 %r25, 0;
    mov.u32 %r26, 0;
L_QTSP_EMIT:
    setp.ge.u32 %p1, %r26, %r9;
    @%p1 bra L_QTSP_EX;

    add.u32 %r16, %r26, %r6;
    setp.lt.u32 %p2, %r16, %r9;
    mov.u32 %r17, 0;
    @%p2 cvt.u64.u32 %rd7, %r16;
    @%p2 shl.b64 %rd7, %rd7, 2;
    @%p2 add.u64 %rd13, %rd10, %rd7;
    @%p2 ld.shared.u32 %r17, [%rd13];

    setp.gt.u32 %p3, %r17, 0x007FFFFF;
    and.pred %p2, %p2, %p3;
    setp.gt.u32 %p4, %r17, %r12;
    and.pred %p4, %p4, %p2;
    setp.eq.u32 %p5, %r17, %r12;
    and.pred %p5, %p5, %p2;

    vote.sync.ballot.b32 %r27, %p4, 0xffffffff;
    popc.b32 %r28, %r27;
    vote.sync.ballot.b32 %r29, %p5, 0xffffffff;
    popc.b32 %r30, %r29;
    shl.b32 %r31, %r30, 16; or.b32 %r31, %r31, %r28;
    setp.eq.u32 %p1, %r8, 0;
    @%p1 st.shared.u32 [%rd5], %r31;
    bar.sync 0;

    mov.u32 %r32, 0;
    mov.u32 %r33, 0;
    mov.u32 %r34, 0;
    mov.u32 %r35, 0;
    mov.u32 %r31, 0;
L_QTSP_WLOOP:
    setp.ge.u32 %p1, %r31, 8;
    @%p1 bra L_QTSP_WDONE;
    cvt.u64.u32 %rd12, %r31; shl.b64 %rd12, %rd12, 2; add.u64 %rd12, %rd4, %rd12;
    ld.shared.u32 %r41, [%rd12];
    and.b32 %r42, %r41, 0xFFFF;
    shr.u32 %r43, %r41, 16;
    setp.lt.u32 %p3, %r31, %r7;
    @%p3 add.u32 %r32, %r32, %r42;
    @%p3 add.u32 %r33, %r33, %r43;
    add.u32 %r34, %r34, %r42;
    add.u32 %r35, %r35, %r43;
    add.u32 %r31, %r31, 1;
    bra L_QTSP_WLOOP;
L_QTSP_WDONE:
    sub.u32 %r46, %r22, %r25;
    setp.lt.u32 %p6, %r25, %r22;
    selp.u32 %r46, %r46, 0, %p6;
    min.u32 %r47, %r33, %r46;
    sub.u32 %r41, %r46, %r47;
    and.b32 %r42, %r29, %r23; popc.b32 %r42, %r42;
    setp.lt.u32 %p6, %r42, %r41;
    and.pred %p6, %p5, %p6;
    or.pred %p7, %p4, %p6;
    min.u32 %r43, %r42, %r41;
    and.b32 %r42, %r27, %r23; popc.b32 %r42, %r42;
    add.u32 %r42, %r42, %r32;
    add.u32 %r42, %r42, %r47;
    add.u32 %r42, %r42, %r43;
    add.u32 %r42, %r42, %r24;
    setp.lt.u32 %p8, %r42, %r10;
    and.pred %p7, %p7, %p8;
    @%p7 cvt.u64.u32 %rd12, %r42;
    @%p7 shl.b64 %rd12, %rd12, 2;
    @%p7 add.u64 %rd12, %rd3, %rd12;
    @%p7 st.global.u32 [%rd12], %r16;

    min.u32 %r47, %r35, %r46;
    add.u32 %r24, %r24, %r34;
    add.u32 %r24, %r24, %r47;
    add.u32 %r25, %r25, %r35;
    bar.sync 0;
    setp.ge.u32 %p1, %r24, %r10;
    @%p1 bra L_QTSP_EX;
    add.u32 %r26, %r26, 256;
    bra L_QTSP_EMIT;

L_QTSP_EX:
    // @PDL_LAUNCH
    ret;
}

// ============================================================================
// Wave S6-D9B: q4_qsa_prep_q_rowoff_pdl_f32
//   PDL-safe sparse prefill QSA Q-prep starting at row_off (skips dense prefix rows).
//   0-ULP bit-exact with q4_qsa_prep_q_f32 for rows [row_off, row_off + grid.y).
//   Grid: (4, count, 1), Block: (128, 1, 1).
// ============================================================================
.visible .entry q4_qsa_prep_q_rowoff_pdl_f32(
    .param .u64 p_qk_proj,
    .param .u64 p_w0,
    .param .u64 p_cos,
    .param .u64 p_sin,
    .param .u64 p_q_out,
    .param .u64 p_pos_arr,
    .param .u32 p_row_off,
    .param .u32 p_is_batched,
    .param .f32 p_eps
)
{
    .shared .align 4 .f32 s_vec[128];
    .shared .align 4 .f32 s_warp[4];
    .reg .pred %p<4>;
    .reg .b16 %h<2>;
    .reg .u32 %r<18>;
    .reg .u64 %rd<14>, %rd_nw, %rd_cs0, %rd_cs1;
    .reg .f32 %f<16>;

    ld.param.u64 %rd0, [p_qk_proj];
    ld.param.u64 %rd1, [p_w0];
    ld.param.u64 %rd2, [p_cos];
    ld.param.u64 %rd3, [p_sin];
    ld.param.u64 %rd4, [p_q_out];
    ld.param.u64 %rd5, [p_pos_arr];
    ld.param.u32 %r15, [p_row_off];
    ld.param.u32 %r0,  [p_is_batched];
    ld.param.f32 %f14, [p_eps];

    mov.u32 %r1, %ctaid.x;         // q_h in 0..3
    mov.u32 %r2, %ctaid.y;
    add.u32 %r2, %r2, %r15;        // m = row_off + ctaid.y
    mov.u32 %r3, %tid.x;           // d in 0..127
    shr.u32 %r4, %r3, 5;           // warp 0..3
    and.b32 %r5, %r3, 31;          // lane 0..31

    // Preload immutable qnorm[d] BEFORE griddepcontrol.wait
    cvt.u64.u32 %rd_nw, %r3; shl.b64 %rd_nw, %rd_nw, 1; add.u64 %rd_nw, %rd1, %rd_nw;
    ld.global.nc.u16 %r10, [%rd_nw]; shl.b32 %r10, %r10, 16; mov.b32 %f5, %r10;
    add.rn.f32 %f5, %f5, 1.0;

    // @PDL_WAIT
    setp.ne.u32 %p0, %r0, 0;
    selp.u32 %r6, %r2, 0, %p0;
    cvt.u64.u32 %rd6, %r6; shl.b64 %rd6, %rd6, 2; add.u64 %rd6, %rd5, %rd6;
    ld.global.u32 %r7, [%rd6];
    @!%p0 add.u32 %r7, %r7, %r2;

    mul.lo.u32 %r8, %r2, 640;
    shl.b32 %r9, %r1, 7;
    add.u32 %r8, %r8, %r9;
    add.u32 %r8, %r8, %r3;
    cvt.u64.u32 %rd6, %r8; shl.b64 %rd6, %rd6, 2; add.u64 %rd6, %rd0, %rd6;
    ld.global.f32 %f0, [%rd6];

    mul.rn.f32 %f1, %f0, %f0;
    shfl.sync.bfly.b32 %f2, %f1, 16, 0x1f, 0xffffffff; add.rn.f32 %f1, %f1, %f2;
    shfl.sync.bfly.b32 %f2, %f1,  8, 0x1f, 0xffffffff; add.rn.f32 %f1, %f1, %f2;
    shfl.sync.bfly.b32 %f2, %f1,  4, 0x1f, 0xffffffff; add.rn.f32 %f1, %f1, %f2;
    shfl.sync.bfly.b32 %f2, %f1,  2, 0x1f, 0xffffffff; add.rn.f32 %f1, %f1, %f2;
    shfl.sync.bfly.b32 %f2, %f1,  1, 0x1f, 0xffffffff; add.rn.f32 %f1, %f1, %f2;
    setp.eq.u32 %p1, %r5, 0;
    mov.u64 %rd7, s_warp; cvt.u64.u32 %rd8, %r4; shl.b64 %rd8, %rd8, 2; add.u64 %rd7, %rd7, %rd8;
    @%p1 st.shared.f32 [%rd7], %f1;
    bar.sync 0;
    ld.shared.f32 %f1, [s_warp];
    ld.shared.f32 %f2, [s_warp + 4];
    ld.shared.f32 %f3, [s_warp + 8];
    ld.shared.f32 %f4, [s_warp + 12];
    add.rn.f32 %f1, %f1, %f2;
    add.rn.f32 %f3, %f3, %f4;
    add.rn.f32 %f1, %f1, %f3;
    mul.rn.f32 %f1, %f1, 0f3C000000;
    add.rn.f32 %f1, %f1, %f14;
    rsqrt.approx.f32 %f1, %f1;

    mul.rn.f32 %f0, %f0, %f1;
    mul.rn.f32 %f0, %f0, %f5;
    cvt.rn.bf16.f32 %h0, %f0;
    cvt.f32.bf16 %f0, %h0;

    mov.u64 %rd9, s_vec; cvt.u64.u32 %rd10, %r3; shl.b64 %rd10, %rd10, 2; add.u64 %rd9, %rd9, %rd10;
    st.shared.f32 [%rd9], %f0;
    bar.sync 0;

    setp.ge.u32 %p2, %r3, 32;
    @%p2 bra L_QSA_PQR_DONE;
    shl.b32 %r11, %r7, 5;
    add.u32 %r11, %r11, %r3;
    cvt.u64.u32 %rd12, %r11; shl.b64 %rd12, %rd12, 2;
    add.u64 %rd_cs0, %rd2, %rd12; ld.global.nc.f32 %f6, [%rd_cs0];
    add.u64 %rd_cs1, %rd3, %rd12; ld.global.nc.f32 %f7, [%rd_cs1];
    ld.shared.f32 %f8, [%rd9];
    ld.shared.f32 %f9, [%rd9 + 128];
    mul.rn.f32 %f10, %f8, %f6; neg.f32 %f11, %f9; fma.rn.f32 %f10, %f11, %f7, %f10;
    mul.rn.f32 %f11, %f9, %f6; fma.rn.f32 %f11, %f8, %f7, %f11;
    cvt.rn.bf16.f32 %h0, %f10; cvt.f32.bf16 %f10, %h0;
    cvt.rn.bf16.f32 %h1, %f11; cvt.f32.bf16 %f11, %h1;
    st.shared.f32 [%rd9],       %f10;
    st.shared.f32 [%rd9 + 128], %f11;

L_QSA_PQR_DONE:
    bar.sync 0;
    ld.shared.f32 %f0, [%rd9];
    shl.b32 %r12, %r2, 9;
    shl.b32 %r13, %r1, 7;
    add.u32 %r12, %r12, %r13;
    add.u32 %r12, %r12, %r3;
    cvt.u64.u32 %rd11, %r12; shl.b64 %rd11, %rd11, 2; add.u64 %rd11, %rd4, %rd11;
    st.global.f32 [%rd11], %f0;
    // @PDL_LAUNCH
    ret;
}

// ============================================================================
// C3-W0: q4_hmma_qsa_gqa_prefill_bq1_bkv16_fp8kv
//   1-Warp (32 threads) per (query, kv_head) Sparse QSA GQA Prefill on FP8 KV.
//   Eliminates BQ=8 union inflation (3.5-4.5x wasted KV/TC work at 8K-128K):
//   each query attends to ONLY its exact <=512 selected 4-token blocks (<=128
//   iterations of BKV=16 keys) plus 0..3 causal tail tokens in ascending order.
//   - Q[8, 256] quantized to FP8 E4M3 and held permanently in 16 regs (%qb0..15)
//   - Double-buffered cp.async.ca K_fp8[16,256] + V_fp8[16,256] + F32 scales
//   - Native FP8 mma.sync.m16n8k32 QK + native FP16 mma.sync.m16n8k16 PV
//   - Zero bar.sync, zero cross-query alignment/lead/tail splits, 20.3 KiB SMEM
//   - Runs on SM89 (Ada), SM90 (Hopper), SM100/120/121 (Blackwell), PDL-safe.
//   Grid: (tile_m, 2, 1), Block: (32, 1, 1), Dynamic SMEM: 0 B.
// ============================================================================
.visible .entry q4_hmma_qsa_gqa_prefill_bq1_bkv16_fp8kv(
    .param .u64 p_q,
    .param .u64 p_gate,
    .param .u64 p_k_cache_fp8,
    .param .u64 p_v_cache_fp8,
    .param .u64 p_k_scale,
    .param .u64 p_v_scale,
    .param .u64 p_block_tables,
    .param .u64 p_slot_ids,
    .param .u64 p_pos_arr,
    .param .u64 p_topk_idx,
    .param .u64 p_out,
    .param .u32 p_row_off,
    .param .u32 p_max_blocks,
    .param .u32 p_topk
)
{
    .shared .align 16 .b8  s_k[8192];
    .shared .align 16 .b8  s_v[8704];
    .shared .align 16 .b8  s_vt[1280];
    .shared .align 16 .b8  s_p[256];
    .shared .align 16 .f32 s_ks[32];
    .shared .align 16 .f32 s_vs[32];
    .shared .align 16 .f32 s_qs[8];
    .shared .align 16 .u32 s_topk[512];

    .reg .pred %p<12>, %p_pg, %p_gate, %p_sp, %p_tail, %p_hasn, %p_nxt_t, %p_c0;
    .reg .b16  %he<4>;
    .reg .b32  %qb<16>, %ka<4>, %pb<2>, %hb<4>;
    .reg .u32  %r<44>, %r_nsel, %r_ntail, %r_tstart, %r_bidx, %r_st, %r_nval, %r_st_ld, %r_b_ld, %r_ld_mode;
    .reg .u32  %r_pb0, %r_pb1, %r_pb2, %r_pb3, %r_lk0, %r_lk1, %r_lk2, %r_lk3;
    .reg .u64  %rd<24>, %rd_bt, %rd_kbase, %rd_vbase, %rd_ks, %rd_vs, %rd_out, %rd_gate;
    .reg .u64  %rd_sk_base, %rd_sv_base, %rd_sks_base, %rd_svs_base, %rd_sp_wr, %rd_sp_rd;
    .reg .u64  %rd_svt_wr, %rd_svt_rd0, %rd_svt_rd1, %rd_sk_w0, %rd_sk_w1, %rd_sv_w;
    .reg .f32  %fo<64>, %fs<4>, %fx<8>, %fa<2>, %fm0, %fm1, %fl0, %fl1, %fqs0, %fqs1;

    ld.param.u64 %rd0,    [p_q];
    ld.param.u64 %rd_gate,[p_gate];
    ld.param.u64 %rd2,    [p_k_cache_fp8];
    ld.param.u64 %rd3,    [p_v_cache_fp8];
    ld.param.u64 %rd_ks,  [p_k_scale];
    ld.param.u64 %rd_vs,  [p_v_scale];
    ld.param.u64 %rd4,    [p_block_tables];
    ld.param.u64 %rd5,    [p_slot_ids];
    ld.param.u64 %rd6,    [p_pos_arr];
    ld.param.u64 %rd7,    [p_topk_idx];
    ld.param.u64 %rd_out, [p_out];
    ld.param.u32 %r10,    [p_row_off];
    ld.param.u32 %r11,    [p_max_blocks];
    ld.param.u32 %r12,    [p_topk];

    setp.ne.u64 %p_pg,   %rd4, 0;
    setp.ne.u64 %p_gate, %rd_gate, 0;

    mov.u32 %r0, %tid.x;                                // lane 0..31
    shr.u32 %r1, %r0, 2;                                // g = lane >> 2 (0..7)
    and.b32 %r2, %r0, 3;                                // t = lane & 3 (0..3)
    and.b32 %r3, %r0, 7;                                // c8 = lane & 7 (0..7)
    shr.u32 %r4, %r0, 3;                                // r0 = lane >> 3 (0..3)
    setp.eq.u32 %p_c0, %r3, 0;                          // c8 == 0 (lanes 0, 8, 16, 24)

    mov.u32 %r5, %ctaid.x;                              // local_m
    mov.u32 %r6, %ctaid.y;                              // kv_h 0..1
    add.u32 %r7, %r10, %r5;                             // global_row = row_off + local_m

    // @PDL_WAIT
    ld.global.u32 %r8, [%rd6];                          // base_pos = p_pos_arr[0]
    add.u32 %r8, %r8, %r7;                              // cur_pos = base_pos + global_row
    add.u32 %r9, %r8, 1;                                // seq_len = cur_pos + 1
    shr.u32 %r13, %r9, 2;                               // vis_blocks = seq_len / 4
    min.u32 %r_nsel, %r13, %r12;                        // n_sel = min(vis_blocks, topk)
    setp.gt.u32 %p_sp, %r13, %r12;                      // is_sparse = vis_blocks > topk
    and.b32 %r_ntail, %r9, 3;                           // n_tail = seq_len & 3
    shl.b32 %r_tstart, %r13, 2;                         // tail_tok_start = vis_blocks * 4

    mov.u64 %rd_bt, 0;
    @%p_pg ld.global.u32 %r14, [%rd5];
    @%p_pg mul.lo.u32 %r14, %r14, %r11;
    @%p_pg cvt.u64.u32 %rd_bt, %r14;
    @%p_pg shl.b64 %rd_bt, %rd_bt, 2;
    @%p_pg add.u64 %rd_bt, %rd4, %rd_bt;

    // 0. Async stage s_topk[0..n_sel) (<= 2048 B) overlapped with Q quantization
    @!%p_sp bra L_BQ1_TK_SKIP;
    shl.b32 %r15, %r_nsel, 2;                           // total bytes <= 2048
    setp.eq.u32 %p0, %r15, 0;
    @%p0 bra L_BQ1_TK_SKIP;
    sub.u32 %r16, %r15, 16;
    mul.wide.u32 %rd8, %r5, %r12; shl.b64 %rd8, %rd8, 2; add.u64 %rd8, %rd7, %rd8;
    mov.u64 %rd9, s_topk;
    shl.b32 %r17, %r0, 4;                               // lane * 16 B
    cvt.u64.u32 %rd10, %r17; add.u64 %rd9, %rd9, %rd10;
    mov.u32 %r18, %r17;
    setp.lt.u32 %p0, %r18, %r15; selp.u32 %r19, 16, 0, %p0; min.u32 %r20, %r18, %r16; cvt.u64.u32 %rd10, %r20; add.u64 %rd10, %rd8, %rd10; cp.async.ca.shared.global [%rd9 +    0], [%rd10], 16, %r19;
    add.u32 %r18, %r17, 512;
    setp.lt.u32 %p0, %r18, %r15; selp.u32 %r19, 16, 0, %p0; min.u32 %r20, %r18, %r16; cvt.u64.u32 %rd10, %r20; add.u64 %rd10, %rd8, %rd10; cp.async.ca.shared.global [%rd9 +  512], [%rd10], 16, %r19;
    add.u32 %r18, %r17, 1024;
    setp.lt.u32 %p0, %r18, %r15; selp.u32 %r19, 16, 0, %p0; min.u32 %r20, %r18, %r16; cvt.u64.u32 %rd10, %r20; add.u64 %rd10, %rd8, %rd10; cp.async.ca.shared.global [%rd9 + 1024], [%rd10], 16, %r19;
    add.u32 %r18, %r17, 1536;
    setp.lt.u32 %p0, %r18, %r15; selp.u32 %r19, 16, 0, %p0; min.u32 %r20, %r18, %r16; cvt.u64.u32 %rd10, %r20; add.u64 %rd10, %rd8, %rd10; cp.async.ca.shared.global [%rd9 + 1536], [%rd10], 16, %r19;
    cp.async.commit_group;
L_BQ1_TK_SKIP:

    // 1. Load & quantize Q[8 heads, 256 dims] directly into %qb0..15 + s_qs[0..7]
    //    Thread (g=head 0..7, t=0..3) owns dims {k*32 + {0,16} + t*4 .. +3} for k=0..7.
    shl.b32 %r14, %r6, 3; add.u32 %r14, %r14, %r1;      // head_idx = kv_h*8 + g
    shl.b32 %r15, %r7, 12; shl.b32 %r14, %r14, 8; add.u32 %r15, %r15, %r14;
    shl.b32 %r16, %r2, 2; add.u32 %r15, %r15, %r16;
    cvt.u64.u32 %rd8, %r15; shl.b64 %rd8, %rd8, 2; add.u64 %rd8, %rd0, %rd8;

    // Pass 1: per-head amax over all 256 dims (16 x v4.f32 per thread, L1-cached for Pass 2)
    mov.f32 %fa0, 0.0;
    mov.u32 %r17, 0;
    mov.u64 %rd9, %rd8;
L_BQ1_QAMAX:
    ld.global.v4.f32 {%fx0, %fx1, %fx2, %fx3}, [%rd9];
    abs.f32 %fx0, %fx0; abs.f32 %fx1, %fx1; abs.f32 %fx2, %fx2; abs.f32 %fx3, %fx3;
    max.f32 %fx0, %fx0, %fx1; max.f32 %fx2, %fx2, %fx3; max.f32 %fx0, %fx0, %fx2;
    max.f32 %fa0, %fa0, %fx0;
    add.u64 %rd9, %rd9, 64;
    add.u32 %r17, %r17, 1;
    setp.lt.u32 %p0, %r17, 16;
    @%p0 bra L_BQ1_QAMAX;
    shfl.sync.bfly.b32 %fa1, %fa0, 2, 0x1f, 0xffffffff; max.f32 %fa0, %fa0, %fa1;
    shfl.sync.bfly.b32 %fa1, %fa0, 1, 0x1f, 0xffffffff; max.f32 %fa0, %fa0, %fa1;
    mul.rn.f32 %fa1, %fa0, 0f3B124925; mul.rn.f32 %fa1, %fa1, 0f3D800000;
    setp.eq.u32 %p0, %r2, 0;
    mov.u64 %rd10, s_qs;
    @%p0 cvt.u64.u32 %rd11, %r1; @%p0 shl.b64 %rd11, %rd11, 2; @%p0 add.u64 %rd11, %rd10, %rd11; @%p0 st.shared.f32 [%rd11], %fa1;
    setp.gt.f32 %p0, %fa0, 0.0;
    div.rn.f32 %fa1, 0f43E00000, %fa0; selp.f32 %fa1, %fa1, 0.0, %p0;

    // Pass 2: quantize Q -> %qb0..15 directly from L1 cache
    ld.global.v4.f32 {%fx0,%fx1,%fx2,%fx3}, [%rd8 +   0]; mul.rn.f32 %fx0,%fx0,%fa1; mul.rn.f32 %fx1,%fx1,%fa1; mul.rn.f32 %fx2,%fx2,%fa1; mul.rn.f32 %fx3,%fx3,%fa1; cvt.rn.satfinite.e4m3x2.f32 %he0,%fx1,%fx0; cvt.rn.satfinite.e4m3x2.f32 %he1,%fx3,%fx2; mov.b32 %qb0,  {%he0,%he1};
    ld.global.v4.f32 {%fx0,%fx1,%fx2,%fx3}, [%rd8 +  64]; mul.rn.f32 %fx0,%fx0,%fa1; mul.rn.f32 %fx1,%fx1,%fa1; mul.rn.f32 %fx2,%fx2,%fa1; mul.rn.f32 %fx3,%fx3,%fa1; cvt.rn.satfinite.e4m3x2.f32 %he0,%fx1,%fx0; cvt.rn.satfinite.e4m3x2.f32 %he1,%fx3,%fx2; mov.b32 %qb1,  {%he0,%he1};
    ld.global.v4.f32 {%fx0,%fx1,%fx2,%fx3}, [%rd8 + 128]; mul.rn.f32 %fx0,%fx0,%fa1; mul.rn.f32 %fx1,%fx1,%fa1; mul.rn.f32 %fx2,%fx2,%fa1; mul.rn.f32 %fx3,%fx3,%fa1; cvt.rn.satfinite.e4m3x2.f32 %he0,%fx1,%fx0; cvt.rn.satfinite.e4m3x2.f32 %he1,%fx3,%fx2; mov.b32 %qb2,  {%he0,%he1};
    ld.global.v4.f32 {%fx0,%fx1,%fx2,%fx3}, [%rd8 + 192]; mul.rn.f32 %fx0,%fx0,%fa1; mul.rn.f32 %fx1,%fx1,%fa1; mul.rn.f32 %fx2,%fx2,%fa1; mul.rn.f32 %fx3,%fx3,%fa1; cvt.rn.satfinite.e4m3x2.f32 %he0,%fx1,%fx0; cvt.rn.satfinite.e4m3x2.f32 %he1,%fx3,%fx2; mov.b32 %qb3,  {%he0,%he1};
    ld.global.v4.f32 {%fx0,%fx1,%fx2,%fx3}, [%rd8 + 256]; mul.rn.f32 %fx0,%fx0,%fa1; mul.rn.f32 %fx1,%fx1,%fa1; mul.rn.f32 %fx2,%fx2,%fa1; mul.rn.f32 %fx3,%fx3,%fa1; cvt.rn.satfinite.e4m3x2.f32 %he0,%fx1,%fx0; cvt.rn.satfinite.e4m3x2.f32 %he1,%fx3,%fx2; mov.b32 %qb4,  {%he0,%he1};
    ld.global.v4.f32 {%fx0,%fx1,%fx2,%fx3}, [%rd8 + 320]; mul.rn.f32 %fx0,%fx0,%fa1; mul.rn.f32 %fx1,%fx1,%fa1; mul.rn.f32 %fx2,%fx2,%fa1; mul.rn.f32 %fx3,%fx3,%fa1; cvt.rn.satfinite.e4m3x2.f32 %he0,%fx1,%fx0; cvt.rn.satfinite.e4m3x2.f32 %he1,%fx3,%fx2; mov.b32 %qb5,  {%he0,%he1};
    ld.global.v4.f32 {%fx0,%fx1,%fx2,%fx3}, [%rd8 + 384]; mul.rn.f32 %fx0,%fx0,%fa1; mul.rn.f32 %fx1,%fx1,%fa1; mul.rn.f32 %fx2,%fx2,%fa1; mul.rn.f32 %fx3,%fx3,%fa1; cvt.rn.satfinite.e4m3x2.f32 %he0,%fx1,%fx0; cvt.rn.satfinite.e4m3x2.f32 %he1,%fx3,%fx2; mov.b32 %qb6,  {%he0,%he1};
    ld.global.v4.f32 {%fx0,%fx1,%fx2,%fx3}, [%rd8 + 448]; mul.rn.f32 %fx0,%fx0,%fa1; mul.rn.f32 %fx1,%fx1,%fa1; mul.rn.f32 %fx2,%fx2,%fa1; mul.rn.f32 %fx3,%fx3,%fa1; cvt.rn.satfinite.e4m3x2.f32 %he0,%fx1,%fx0; cvt.rn.satfinite.e4m3x2.f32 %he1,%fx3,%fx2; mov.b32 %qb7,  {%he0,%he1};
    ld.global.v4.f32 {%fx0,%fx1,%fx2,%fx3}, [%rd8 + 512]; mul.rn.f32 %fx0,%fx0,%fa1; mul.rn.f32 %fx1,%fx1,%fa1; mul.rn.f32 %fx2,%fx2,%fa1; mul.rn.f32 %fx3,%fx3,%fa1; cvt.rn.satfinite.e4m3x2.f32 %he0,%fx1,%fx0; cvt.rn.satfinite.e4m3x2.f32 %he1,%fx3,%fx2; mov.b32 %qb8,  {%he0,%he1};
    ld.global.v4.f32 {%fx0,%fx1,%fx2,%fx3}, [%rd8 + 576]; mul.rn.f32 %fx0,%fx0,%fa1; mul.rn.f32 %fx1,%fx1,%fa1; mul.rn.f32 %fx2,%fx2,%fa1; mul.rn.f32 %fx3,%fx3,%fa1; cvt.rn.satfinite.e4m3x2.f32 %he0,%fx1,%fx0; cvt.rn.satfinite.e4m3x2.f32 %he1,%fx3,%fx2; mov.b32 %qb9,  {%he0,%he1};
    ld.global.v4.f32 {%fx0,%fx1,%fx2,%fx3}, [%rd8 + 640]; mul.rn.f32 %fx0,%fx0,%fa1; mul.rn.f32 %fx1,%fx1,%fa1; mul.rn.f32 %fx2,%fx2,%fa1; mul.rn.f32 %fx3,%fx3,%fa1; cvt.rn.satfinite.e4m3x2.f32 %he0,%fx1,%fx0; cvt.rn.satfinite.e4m3x2.f32 %he1,%fx3,%fx2; mov.b32 %qb10, {%he0,%he1};
    ld.global.v4.f32 {%fx0,%fx1,%fx2,%fx3}, [%rd8 + 704]; mul.rn.f32 %fx0,%fx0,%fa1; mul.rn.f32 %fx1,%fx1,%fa1; mul.rn.f32 %fx2,%fx2,%fa1; mul.rn.f32 %fx3,%fx3,%fa1; cvt.rn.satfinite.e4m3x2.f32 %he0,%fx1,%fx0; cvt.rn.satfinite.e4m3x2.f32 %he1,%fx3,%fx2; mov.b32 %qb11, {%he0,%he1};
    ld.global.v4.f32 {%fx0,%fx1,%fx2,%fx3}, [%rd8 + 768]; mul.rn.f32 %fx0,%fx0,%fa1; mul.rn.f32 %fx1,%fx1,%fa1; mul.rn.f32 %fx2,%fx2,%fa1; mul.rn.f32 %fx3,%fx3,%fa1; cvt.rn.satfinite.e4m3x2.f32 %he0,%fx1,%fx0; cvt.rn.satfinite.e4m3x2.f32 %he1,%fx3,%fx2; mov.b32 %qb12, {%he0,%he1};
    ld.global.v4.f32 {%fx0,%fx1,%fx2,%fx3}, [%rd8 + 832]; mul.rn.f32 %fx0,%fx0,%fa1; mul.rn.f32 %fx1,%fx1,%fa1; mul.rn.f32 %fx2,%fx2,%fa1; mul.rn.f32 %fx3,%fx3,%fa1; cvt.rn.satfinite.e4m3x2.f32 %he0,%fx1,%fx0; cvt.rn.satfinite.e4m3x2.f32 %he1,%fx3,%fx2; mov.b32 %qb13, {%he0,%he1};
    ld.global.v4.f32 {%fx0,%fx1,%fx2,%fx3}, [%rd8 + 896]; mul.rn.f32 %fx0,%fx0,%fa1; mul.rn.f32 %fx1,%fx1,%fa1; mul.rn.f32 %fx2,%fx2,%fa1; mul.rn.f32 %fx3,%fx3,%fa1; cvt.rn.satfinite.e4m3x2.f32 %he0,%fx1,%fx0; cvt.rn.satfinite.e4m3x2.f32 %he1,%fx3,%fx2; mov.b32 %qb14, {%he0,%he1};
    ld.global.v4.f32 {%fx0,%fx1,%fx2,%fx3}, [%rd8 + 960]; mul.rn.f32 %fx0,%fx0,%fa1; mul.rn.f32 %fx1,%fx1,%fa1; mul.rn.f32 %fx2,%fx2,%fa1; mul.rn.f32 %fx3,%fx3,%fa1; cvt.rn.satfinite.e4m3x2.f32 %he0,%fx1,%fx0; cvt.rn.satfinite.e4m3x2.f32 %he1,%fx3,%fx2; mov.b32 %qb15, {%he0,%he1};

    @%p_sp cp.async.wait_group 0;
    bar.warp.sync 0xffffffff;
    shl.b32 %r14, %r2, 3;                               // (2*t) * 4 B
    cvt.u64.u32 %rd11, %r14; add.u64 %rd11, %rd10, %rd11;
    ld.shared.f32 %fqs0, [%rd11 + 0];
    ld.shared.f32 %fqs1, [%rd11 + 4];

    // 2. Precompute SMEM bases, swizzled K write/read offsets, V/VT/P pointers, global KV bases
    mov.u64 %rd_sk_base,  s_k;
    mov.u64 %rd_sv_base,  s_v;
    mov.u64 %rd_sks_base, s_ks;
    mov.u64 %rd_svs_base, s_vs;

    shl.b32 %r14, %r6, 8; shl.b32 %r15, %r3, 4; add.u32 %r14, %r14, %r15;
    cvt.u64.u32 %rd10, %r14;
    add.u64 %rd_kbase, %rd2, %rd10;                     // k_cache + kv_h*256 + c8*16
    add.u64 %rd_vbase, %rd3, %rd10;                     // v_cache + kv_h*256 + c8*16

    // Swizzled s_k write offsets for r0 (rows 0..3; +1024 for 8..11) and r0+4 (rows 4..7; +1024 for 12..15)
    xor.b32 %r14, %r3, %r4; shl.b32 %r14, %r14, 4; shl.b32 %r15, %r4, 7; add.u32 %r14, %r14, %r15;
    cvt.u64.u32 %rd_sk_w0, %r14;
    add.u32 %r16, %r4, 4; xor.b32 %r14, %r3, %r16; shl.b32 %r14, %r14, 4; shl.b32 %r15, %r16, 7; add.u32 %r14, %r14, %r15;
    cvt.u64.u32 %rd_sk_w1, %r14;
    // Linear padded s_v write offset: r0*272 + c8*16 (+1088 per 4-row block)
    mul.lo.u32 %r14, %r4, 272; shl.b32 %r15, %r3, 4; add.u32 %r14, %r14, %r15;
    cvt.u64.u32 %rd_sv_w, %r14;

    // ldmatrix.x4 K read offsets %r_lk0..3: mat=lane>>3, row=((mat&1)<<3)|(lane&7), sub_c=mat>>1
    and.b32 %r14, %r4, 1; shl.b32 %r14, %r14, 3; or.b32 %r14, %r14, %r3; // row 0..15
    shl.b32 %r15, %r14, 7;                               // row * 128
    shr.u32 %r16, %r4, 1;                                // sub_c 0..1
    xor.b32 %r17, %r16, %r3; shl.b32 %r17, %r17, 4; add.u32 %r_lk0, %r15, %r17;
    or.b32  %r18, %r16, 2; xor.b32 %r17, %r18, %r3; shl.b32 %r17, %r17, 4; add.u32 %r_lk1, %r15, %r17;
    or.b32  %r18, %r16, 4; xor.b32 %r17, %r18, %r3; shl.b32 %r17, %r17, 4; add.u32 %r_lk2, %r15, %r17;
    or.b32  %r18, %r16, 6; xor.b32 %r17, %r18, %r3; shl.b32 %r17, %r17, 4; add.u32 %r_lk3, %r15, %r17;

    // s_p write (g*16 + t*4) and ldmatrix.x2.trans read ((lane&15)*16)
    mov.u64 %rd10, s_p;
    shl.b32 %r14, %r1, 4; shl.b32 %r15, %r2, 2; add.u32 %r14, %r14, %r15;
    cvt.u64.u32 %rd11, %r14; add.u64 %rd_sp_wr, %rd10, %rd11;
    and.b32 %r14, %r0, 15; shl.b32 %r14, %r14, 4;
    cvt.u64.u32 %rd11, %r14; add.u64 %rd_sp_rd, %rd10, %rd11;

    // s_vt[16 x 80 B] write (vr=lane>>1, vc=(lane&1)*32 -> vr*80 + vc) & ldmatrix.x4.trans read
    mov.u64 %rd10, s_vt;
    shr.u32 %r14, %r0, 1; and.b32 %r15, %r0, 1;
    mul.lo.u32 %r16, %r14, 80; shl.b32 %r17, %r15, 5; add.u32 %r16, %r16, %r17;
    cvt.u64.u32 %rd11, %r16; add.u64 %rd_svt_wr, %rd10, %rd11;
    // ldmatrix.x4.trans: key_r = ((mat>>1)<<3)|(lane&7), dim_b = (mat&1)<<4
    shr.u32 %r16, %r4, 1; shl.b32 %r16, %r16, 3; or.b32 %r16, %r16, %r3;
    and.b32 %r17, %r4, 1; shl.b32 %r17, %r17, 4;
    mul.lo.u32 %r16, %r16, 80; add.u32 %r16, %r16, %r17;
    cvt.u64.u32 %rd11, %r16; add.u64 %rd_svt_rd0, %rd10, %rd11;
    add.u64 %rd_svt_rd1, %rd_svt_rd0, 32;

    // Zero 64 F32 O accumulators + init online softmax state
    mov.f32 %fm0, 0fF149F2CA; mov.f32 %fm1, 0fF149F2CA;
    mov.f32 %fl0, 0.0;        mov.f32 %fl1, 0.0;
    mov.f32 %fo0,  0.0; mov.f32 %fo1,  0.0; mov.f32 %fo2,  0.0; mov.f32 %fo3,  0.0;
    mov.f32 %fo4,  0.0; mov.f32 %fo5,  0.0; mov.f32 %fo6,  0.0; mov.f32 %fo7,  0.0;
    mov.f32 %fo8,  0.0; mov.f32 %fo9,  0.0; mov.f32 %fo10, 0.0; mov.f32 %fo11, 0.0;
    mov.f32 %fo12, 0.0; mov.f32 %fo13, 0.0; mov.f32 %fo14, 0.0; mov.f32 %fo15, 0.0;
    mov.f32 %fo16, 0.0; mov.f32 %fo17, 0.0; mov.f32 %fo18, 0.0; mov.f32 %fo19, 0.0;
    mov.f32 %fo20, 0.0; mov.f32 %fo21, 0.0; mov.f32 %fo22, 0.0; mov.f32 %fo23, 0.0;
    mov.f32 %fo24, 0.0; mov.f32 %fo25, 0.0; mov.f32 %fo26, 0.0; mov.f32 %fo27, 0.0;
    mov.f32 %fo28, 0.0; mov.f32 %fo29, 0.0; mov.f32 %fo30, 0.0; mov.f32 %fo31, 0.0;
    mov.f32 %fo32, 0.0; mov.f32 %fo33, 0.0; mov.f32 %fo34, 0.0; mov.f32 %fo35, 0.0;
    mov.f32 %fo36, 0.0; mov.f32 %fo37, 0.0; mov.f32 %fo38, 0.0; mov.f32 %fo39, 0.0;
    mov.f32 %fo40, 0.0; mov.f32 %fo41, 0.0; mov.f32 %fo42, 0.0; mov.f32 %fo43, 0.0;
    mov.f32 %fo44, 0.0; mov.f32 %fo45, 0.0; mov.f32 %fo46, 0.0; mov.f32 %fo47, 0.0;
    mov.f32 %fo48, 0.0; mov.f32 %fo49, 0.0; mov.f32 %fo50, 0.0; mov.f32 %fo51, 0.0;
    mov.f32 %fo52, 0.0; mov.f32 %fo53, 0.0; mov.f32 %fo54, 0.0; mov.f32 %fo55, 0.0;
    mov.f32 %fo56, 0.0; mov.f32 %fo57, 0.0; mov.f32 %fo58, 0.0; mov.f32 %fo59, 0.0;
    mov.f32 %fo60, 0.0; mov.f32 %fo61, 0.0; mov.f32 %fo62, 0.0; mov.f32 %fo63, 0.0;

    // 3. Prologue: issue initial cp.async into stage 0 (either blocks 0..3 or causal tail if n_sel==0)
    mov.u32 %r_st, 0;
    mov.u32 %r_bidx, 0;
    mov.u32 %r_st_ld, 0;
    mov.u32 %r_b_ld, 0;
    setp.eq.u32 %p_tail, %r_nsel, 0;
    @%p_tail mov.u32 %r_nval, %r_ntail;
    @%p_tail mov.u32 %r_ld_mode, 2;                     // 2 = prologue tail -> jump to L_BQ1_AFTER_PRO
    @!%p_tail shl.b32 %r14, %r_nsel, 2;
    @!%p_tail min.u32 %r_nval, %r14, 16;
    @!%p_tail mov.u32 %r_ld_mode, 0;                    // 0 = prologue blocks -> jump to L_BQ1_AFTER_PRO
    @%p_tail bra L_BQ1_ISSUE_TAIL;
    bra L_BQ1_ISSUE_BLKS;

L_BQ1_AFTER_PRO:
    // 4. Main double-buffered loop: prefetch next stage (blocks or tail), wait current, compute QK+SM+PV
L_BQ1_LOOP:
    @%p_tail bra L_BQ1_WAIT0_END;
    add.u32 %r_b_ld, %r_bidx, 4;
    xor.b32 %r_st_ld, %r_st, 1;
    setp.lt.u32 %p0, %r_b_ld, %r_nsel;
    @%p0 setp.eq.u32 %p_hasn, 1, 1;
    @%p0 setp.eq.u32 %p_nxt_t, 0, 1;
    @%p0 mov.u32 %r_ld_mode, 1;                         // 1 = in-loop prefetch -> jump to L_BQ1_WAIT1
    @%p0 bra L_BQ1_ISSUE_BLKS;
    setp.gt.u32 %p0, %r_ntail, 0;
    @%p0 setp.eq.u32 %p_hasn, 1, 1;
    @%p0 setp.eq.u32 %p_nxt_t, 1, 1;
    @%p0 mov.u32 %r_ld_mode, 3;                         // 3 = in-loop tail prefetch -> jump to L_BQ1_WAIT1
    @%p0 bra L_BQ1_ISSUE_TAIL;
L_BQ1_WAIT0_END:
    setp.eq.u32 %p_hasn, 0, 1;
    cp.async.wait_group 0;
    bra L_BQ1_COMPUTE;

L_BQ1_WAIT1:
    cp.async.wait_group 1;

L_BQ1_COMPUTE:
    bar.warp.sync 0xffffffff;

    // Stage pointers for current %r_st (0 or 1)
    setp.eq.u32 %p0, %r_st, 0;
    selp.u32 %r14, 0, 4096, %p0; cvt.u64.u32 %rd12, %r14; add.u64 %rd12, %rd_sk_base,  %rd12; // s_k_cur
    selp.u32 %r14, 0, 4352, %p0; cvt.u64.u32 %rd13, %r14; add.u64 %rd13, %rd_sv_base,  %rd13; // s_v_cur
    selp.u32 %r14, 0,   64, %p0; cvt.u64.u32 %rd14, %r14; add.u64 %rd15, %rd_sks_base, %rd14; // s_ks_cur
    add.u64 %rd16, %rd_svs_base, %rd14;                                                       // s_vs_cur

    // 4a. QK^T: S^T[16 keys, 8 heads] = K[16, 256] * Q^T[256, 8] via 8x FP8 m16n8k32
    mov.f32 %fs0, 0.0; mov.f32 %fs1, 0.0; mov.f32 %fs2, 0.0; mov.f32 %fs3, 0.0;
    cvt.u64.u32 %rd10, %r_lk0; add.u64 %rd10, %rd12, %rd10;
    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%ka0, %ka1, %ka2, %ka3}, [%rd10 +    0];
    mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%fs0,%fs1,%fs2,%fs3}, {%ka0,%ka1,%ka2,%ka3}, {%qb0,  %qb1},  {%fs0,%fs1,%fs2,%fs3};
    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%ka0, %ka1, %ka2, %ka3}, [%rd10 + 2048];
    mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%fs0,%fs1,%fs2,%fs3}, {%ka0,%ka1,%ka2,%ka3}, {%qb8,  %qb9},  {%fs0,%fs1,%fs2,%fs3};
    cvt.u64.u32 %rd10, %r_lk1; add.u64 %rd10, %rd12, %rd10;
    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%ka0, %ka1, %ka2, %ka3}, [%rd10 +    0];
    mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%fs0,%fs1,%fs2,%fs3}, {%ka0,%ka1,%ka2,%ka3}, {%qb2,  %qb3},  {%fs0,%fs1,%fs2,%fs3};
    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%ka0, %ka1, %ka2, %ka3}, [%rd10 + 2048];
    mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%fs0,%fs1,%fs2,%fs3}, {%ka0,%ka1,%ka2,%ka3}, {%qb10, %qb11}, {%fs0,%fs1,%fs2,%fs3};
    cvt.u64.u32 %rd10, %r_lk2; add.u64 %rd10, %rd12, %rd10;
    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%ka0, %ka1, %ka2, %ka3}, [%rd10 +    0];
    mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%fs0,%fs1,%fs2,%fs3}, {%ka0,%ka1,%ka2,%ka3}, {%qb4,  %qb5},  {%fs0,%fs1,%fs2,%fs3};
    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%ka0, %ka1, %ka2, %ka3}, [%rd10 + 2048];
    mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%fs0,%fs1,%fs2,%fs3}, {%ka0,%ka1,%ka2,%ka3}, {%qb12, %qb13}, {%fs0,%fs1,%fs2,%fs3};
    cvt.u64.u32 %rd10, %r_lk3; add.u64 %rd10, %rd12, %rd10;
    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%ka0, %ka1, %ka2, %ka3}, [%rd10 +    0];
    mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%fs0,%fs1,%fs2,%fs3}, {%ka0,%ka1,%ka2,%ka3}, {%qb6,  %qb7},  {%fs0,%fs1,%fs2,%fs3};
    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%ka0, %ka1, %ka2, %ka3}, [%rd10 + 2048];
    mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%fs0,%fs1,%fs2,%fs3}, {%ka0,%ka1,%ka2,%ka3}, {%qb14, %qb15}, {%fs0,%fs1,%fs2,%fs3};

    // 4b. Dequantize scores + mask invalid keys + online softmax over 16 keys (3 shuffles)
    shl.b32 %r14, %r1, 2; cvt.u64.u32 %rd10, %r14; add.u64 %rd11, %rd15, %rd10;
    ld.shared.f32 %fx0, [%rd11 +  0];                   // ks[g]
    ld.shared.f32 %fx1, [%rd11 + 32];                   // ks[g+8]
    mul.rn.f32 %fx2, %fqs0, %fx0; mul.rn.f32 %fx3, %fqs1, %fx0;
    mul.rn.f32 %fs0, %fs0, %fx2;  mul.rn.f32 %fs1, %fs1, %fx3;
    mul.rn.f32 %fx2, %fqs0, %fx1; mul.rn.f32 %fx3, %fqs1, %fx1;
    mul.rn.f32 %fs2, %fs2, %fx2;  mul.rn.f32 %fs3, %fs3, %fx3;

    setp.lt.u32 %p2, %r1, %r_nval;                      // key g valid
    add.u32 %r15, %r1, 8;
    setp.lt.u32 %p3, %r15, %r_nval;                     // key g+8 valid
    mov.f32 %fx7, 0fF149F2CA;
    selp.f32 %fs0, %fs0, %fx7, %p2; selp.f32 %fs1, %fs1, %fx7, %p2;
    selp.f32 %fs2, %fs2, %fx7, %p3; selp.f32 %fs3, %fs3, %fx7, %p3;

    // Max across g=0..7 (lanes with same t, stride 4 -> masks 16, 8, 4)
    max.f32 %fx0, %fs0, %fs2;
    shfl.sync.bfly.b32 %fx1, %fx0, 16, 0x1f, 0xffffffff; max.f32 %fx0, %fx0, %fx1;
    shfl.sync.bfly.b32 %fx1, %fx0,  8, 0x1f, 0xffffffff; max.f32 %fx0, %fx0, %fx1;
    shfl.sync.bfly.b32 %fx1, %fx0,  4, 0x1f, 0xffffffff; max.f32 %fx0, %fx0, %fx1;
    max.f32 %fx2, %fm0, %fx0; setp.le.f32 %p4, %fx2, 0fEF9A209B;
    sub.rn.f32 %fx4, %fm0, %fx2; mul.rn.f32 %fx4, %fx4, 0f3FB8AA3B; ex2.approx.f32 %fx4, %fx4; selp.f32 %fx4, 1.0, %fx4, %p4; mov.f32 %fm0, %fx2;

    max.f32 %fx0, %fs1, %fs3;
    shfl.sync.bfly.b32 %fx1, %fx0, 16, 0x1f, 0xffffffff; max.f32 %fx0, %fx0, %fx1;
    shfl.sync.bfly.b32 %fx1, %fx0,  8, 0x1f, 0xffffffff; max.f32 %fx0, %fx0, %fx1;
    shfl.sync.bfly.b32 %fx1, %fx0,  4, 0x1f, 0xffffffff; max.f32 %fx0, %fx0, %fx1;
    max.f32 %fx3, %fm1, %fx0; setp.le.f32 %p5, %fx3, 0fEF9A209B;
    sub.rn.f32 %fx5, %fm1, %fx3; mul.rn.f32 %fx5, %fx5, 0f3FB8AA3B; ex2.approx.f32 %fx5, %fx5; selp.f32 %fx5, 1.0, %fx5, %p5; mov.f32 %fm1, %fx3;

    // Exp + sum
    sub.rn.f32 %fs0, %fs0, %fm0; mul.rn.f32 %fs0, %fs0, 0f3FB8AA3B; ex2.approx.f32 %fs0, %fs0; selp.f32 %fs0, %fs0, 0.0, %p2; selp.f32 %fs0, 0.0, %fs0, %p4;
    sub.rn.f32 %fs2, %fs2, %fm0; mul.rn.f32 %fs2, %fs2, 0f3FB8AA3B; ex2.approx.f32 %fs2, %fs2; selp.f32 %fs2, %fs2, 0.0, %p3; selp.f32 %fs2, 0.0, %fs2, %p4;
    sub.rn.f32 %fs1, %fs1, %fm1; mul.rn.f32 %fs1, %fs1, 0f3FB8AA3B; ex2.approx.f32 %fs1, %fs1; selp.f32 %fs1, %fs1, 0.0, %p2; selp.f32 %fs1, 0.0, %fs1, %p5;
    sub.rn.f32 %fs3, %fs3, %fm1; mul.rn.f32 %fs3, %fs3, 0f3FB8AA3B; ex2.approx.f32 %fs3, %fs3; selp.f32 %fs3, %fs3, 0.0, %p3; selp.f32 %fs3, 0.0, %fs3, %p5;

    add.rn.f32 %fx0, %fs0, %fs2;
    shfl.sync.bfly.b32 %fx1, %fx0, 16, 0x1f, 0xffffffff; add.rn.f32 %fx0, %fx0, %fx1;
    shfl.sync.bfly.b32 %fx1, %fx0,  8, 0x1f, 0xffffffff; add.rn.f32 %fx0, %fx0, %fx1;
    shfl.sync.bfly.b32 %fx1, %fx0,  4, 0x1f, 0xffffffff; add.rn.f32 %fx0, %fx0, %fx1;
    fma.rn.f32 %fl0, %fl0, %fx4, %fx0;

    add.rn.f32 %fx0, %fs1, %fs3;
    shfl.sync.bfly.b32 %fx1, %fx0, 16, 0x1f, 0xffffffff; add.rn.f32 %fx0, %fx0, %fx1;
    shfl.sync.bfly.b32 %fx1, %fx0,  8, 0x1f, 0xffffffff; add.rn.f32 %fx0, %fx0, %fx1;
    shfl.sync.bfly.b32 %fx1, %fx0,  4, 0x1f, 0xffffffff; add.rn.f32 %fx0, %fx0, %fx1;
    fma.rn.f32 %fl1, %fl1, %fx5, %fx0;

    // Pack P * (v_scale * 64.0) -> FP16 in s_p[16, 8] -> ldmatrix.x2.trans into %pb0, %pb1
    add.u64 %rd11, %rd16, %rd10;
    ld.shared.f32 %fx0, [%rd11 +  0]; mul.rn.f32 %fx0, %fx0, 0f42800000;
    ld.shared.f32 %fx1, [%rd11 + 32]; mul.rn.f32 %fx1, %fx1, 0f42800000;
    mul.rn.f32 %fs0, %fs0, %fx0; mul.rn.f32 %fs1, %fs1, %fx0; cvt.rn.f16x2.f32 %hb0, %fs1, %fs0;
    mul.rn.f32 %fs2, %fs2, %fx1; mul.rn.f32 %fs3, %fs3, %fx1; cvt.rn.f16x2.f32 %hb1, %fs3, %fs2;
    st.shared.b32 [%rd_sp_wr +   0], %hb0;
    st.shared.b32 [%rd_sp_wr + 128], %hb1;
    bar.warp.sync 0xffffffff;
    ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%pb0, %pb1}, [%rd_sp_rd];

    // Rescale O accumulators (skip if all lanes have alpha == 1.0)
    setp.eq.f32 %p0, %fx4, 1.0; vote.sync.all.pred %p0, %p0, 0xffffffff;
    @%p0 bra L_BQ1_SKO0;
    mul.rn.f32 %fo0,  %fo0,  %fx4; mul.rn.f32 %fo2,  %fo2,  %fx4; mul.rn.f32 %fo4,  %fo4,  %fx4; mul.rn.f32 %fo6,  %fo6,  %fx4;
    mul.rn.f32 %fo8,  %fo8,  %fx4; mul.rn.f32 %fo10, %fo10, %fx4; mul.rn.f32 %fo12, %fo12, %fx4; mul.rn.f32 %fo14, %fo14, %fx4;
    mul.rn.f32 %fo16, %fo16, %fx4; mul.rn.f32 %fo18, %fo18, %fx4; mul.rn.f32 %fo20, %fo20, %fx4; mul.rn.f32 %fo22, %fo22, %fx4;
    mul.rn.f32 %fo24, %fo24, %fx4; mul.rn.f32 %fo26, %fo26, %fx4; mul.rn.f32 %fo28, %fo28, %fx4; mul.rn.f32 %fo30, %fo30, %fx4;
    mul.rn.f32 %fo32, %fo32, %fx4; mul.rn.f32 %fo34, %fo34, %fx4; mul.rn.f32 %fo36, %fo36, %fx4; mul.rn.f32 %fo38, %fo38, %fx4;
    mul.rn.f32 %fo40, %fo40, %fx4; mul.rn.f32 %fo42, %fo42, %fx4; mul.rn.f32 %fo44, %fo44, %fx4; mul.rn.f32 %fo46, %fo46, %fx4;
    mul.rn.f32 %fo48, %fo48, %fx4; mul.rn.f32 %fo50, %fo50, %fx4; mul.rn.f32 %fo52, %fo52, %fx4; mul.rn.f32 %fo54, %fo54, %fx4;
    mul.rn.f32 %fo56, %fo56, %fx4; mul.rn.f32 %fo58, %fo58, %fx4; mul.rn.f32 %fo60, %fo60, %fx4; mul.rn.f32 %fo62, %fo62, %fx4;
L_BQ1_SKO0:
    setp.eq.f32 %p1, %fx5, 1.0; vote.sync.all.pred %p1, %p1, 0xffffffff;
    @%p1 bra L_BQ1_SKO1;
    mul.rn.f32 %fo1,  %fo1,  %fx5; mul.rn.f32 %fo3,  %fo3,  %fx5; mul.rn.f32 %fo5,  %fo5,  %fx5; mul.rn.f32 %fo7,  %fo7,  %fx5;
    mul.rn.f32 %fo9,  %fo9,  %fx5; mul.rn.f32 %fo11, %fo11, %fx5; mul.rn.f32 %fo13, %fo13, %fx5; mul.rn.f32 %fo15, %fo15, %fx5;
    mul.rn.f32 %fo17, %fo17, %fx5; mul.rn.f32 %fo19, %fo19, %fx5; mul.rn.f32 %fo21, %fo21, %fx5; mul.rn.f32 %fo23, %fo23, %fx5;
    mul.rn.f32 %fo25, %fo25, %fx5; mul.rn.f32 %fo27, %fo27, %fx5; mul.rn.f32 %fo29, %fo29, %fx5; mul.rn.f32 %fo31, %fo31, %fx5;
    mul.rn.f32 %fo33, %fo33, %fx5; mul.rn.f32 %fo35, %fo35, %fx5; mul.rn.f32 %fo37, %fo37, %fx5; mul.rn.f32 %fo39, %fo39, %fx5;
    mul.rn.f32 %fo41, %fo41, %fx5; mul.rn.f32 %fo43, %fo43, %fx5; mul.rn.f32 %fo45, %fo45, %fx5; mul.rn.f32 %fo47, %fo47, %fx5;
    mul.rn.f32 %fo49, %fo49, %fx5; mul.rn.f32 %fo51, %fo51, %fx5; mul.rn.f32 %fo53, %fo53, %fx5; mul.rn.f32 %fo55, %fo55, %fx5;
    mul.rn.f32 %fo57, %fo57, %fx5; mul.rn.f32 %fo59, %fo59, %fx5; mul.rn.f32 %fo61, %fo61, %fx5; mul.rn.f32 %fo63, %fo63, %fx5;
L_BQ1_SKO1:

    // 4c. PV: 8 chunks x 32 dims (convert 16x32 V_fp8 -> s_vt[16x80B] -> 2x ldmatrix.x4.trans + m16n8k16)
    shr.u32 %r14, %r0, 1; mul.lo.u32 %r14, %r14, 272;
    and.b32 %r15, %r0, 1; shl.b32 %r15, %r15, 4; add.u32 %r14, %r14, %r15;
    cvt.u64.u32 %rd17, %r14; add.u64 %rd17, %rd13, %rd17; // s_v_cur + vr*272 + vc

    // Chunk 0 (dims 0..31 -> fo0..7)
    ld.shared.v4.b32 {%ka0,%ka1,%ka2,%ka3}, [%rd17 +   0];
    mov.b32 {%he0,%he1}, %ka0; cvt.rn.f16x2.e4m3x2 %hb0, %he0; cvt.rn.f16x2.e4m3x2 %hb1, %he1;
    mov.b32 {%he0,%he1}, %ka1; cvt.rn.f16x2.e4m3x2 %hb2, %he0; cvt.rn.f16x2.e4m3x2 %hb3, %he1;
    st.shared.v4.b32 [%rd_svt_wr +  0], {%hb0,%hb1,%hb2,%hb3};
    mov.b32 {%he0,%he1}, %ka2; cvt.rn.f16x2.e4m3x2 %hb0, %he0; cvt.rn.f16x2.e4m3x2 %hb1, %he1;
    mov.b32 {%he0,%he1}, %ka3; cvt.rn.f16x2.e4m3x2 %hb2, %he0; cvt.rn.f16x2.e4m3x2 %hb3, %he1;
    st.shared.v4.b32 [%rd_svt_wr + 16], {%hb0,%hb1,%hb2,%hb3};
    bar.warp.sync 0xffffffff;
    ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%ka0,%ka1,%ka2,%ka3}, [%rd_svt_rd0];
    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%fo0,%fo1,%fo2,%fo3}, {%ka0,%ka1,%ka2,%ka3}, {%pb0,%pb1}, {%fo0,%fo1,%fo2,%fo3};
    ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%ka0,%ka1,%ka2,%ka3}, [%rd_svt_rd1];
    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%fo4,%fo5,%fo6,%fo7}, {%ka0,%ka1,%ka2,%ka3}, {%pb0,%pb1}, {%fo4,%fo5,%fo6,%fo7};
    bar.warp.sync 0xffffffff;

    // Chunk 1 (dims 32..63 -> fo8..15)
    ld.shared.v4.b32 {%ka0,%ka1,%ka2,%ka3}, [%rd17 +  32];
    mov.b32 {%he0,%he1}, %ka0; cvt.rn.f16x2.e4m3x2 %hb0, %he0; cvt.rn.f16x2.e4m3x2 %hb1, %he1;
    mov.b32 {%he0,%he1}, %ka1; cvt.rn.f16x2.e4m3x2 %hb2, %he0; cvt.rn.f16x2.e4m3x2 %hb3, %he1;
    st.shared.v4.b32 [%rd_svt_wr +  0], {%hb0,%hb1,%hb2,%hb3};
    mov.b32 {%he0,%he1}, %ka2; cvt.rn.f16x2.e4m3x2 %hb0, %he0; cvt.rn.f16x2.e4m3x2 %hb1, %he1;
    mov.b32 {%he0,%he1}, %ka3; cvt.rn.f16x2.e4m3x2 %hb2, %he0; cvt.rn.f16x2.e4m3x2 %hb3, %he1;
    st.shared.v4.b32 [%rd_svt_wr + 16], {%hb0,%hb1,%hb2,%hb3};
    bar.warp.sync 0xffffffff;
    ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%ka0,%ka1,%ka2,%ka3}, [%rd_svt_rd0];
    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%fo8,%fo9,%fo10,%fo11},   {%ka0,%ka1,%ka2,%ka3}, {%pb0,%pb1}, {%fo8,%fo9,%fo10,%fo11};
    ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%ka0,%ka1,%ka2,%ka3}, [%rd_svt_rd1];
    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%fo12,%fo13,%fo14,%fo15}, {%ka0,%ka1,%ka2,%ka3}, {%pb0,%pb1}, {%fo12,%fo13,%fo14,%fo15};
    bar.warp.sync 0xffffffff;

    // Chunk 2 (dims 64..95 -> fo16..23)
    ld.shared.v4.b32 {%ka0,%ka1,%ka2,%ka3}, [%rd17 +  64];
    mov.b32 {%he0,%he1}, %ka0; cvt.rn.f16x2.e4m3x2 %hb0, %he0; cvt.rn.f16x2.e4m3x2 %hb1, %he1;
    mov.b32 {%he0,%he1}, %ka1; cvt.rn.f16x2.e4m3x2 %hb2, %he0; cvt.rn.f16x2.e4m3x2 %hb3, %he1;
    st.shared.v4.b32 [%rd_svt_wr +  0], {%hb0,%hb1,%hb2,%hb3};
    mov.b32 {%he0,%he1}, %ka2; cvt.rn.f16x2.e4m3x2 %hb0, %he0; cvt.rn.f16x2.e4m3x2 %hb1, %he1;
    mov.b32 {%he0,%he1}, %ka3; cvt.rn.f16x2.e4m3x2 %hb2, %he0; cvt.rn.f16x2.e4m3x2 %hb3, %he1;
    st.shared.v4.b32 [%rd_svt_wr + 16], {%hb0,%hb1,%hb2,%hb3};
    bar.warp.sync 0xffffffff;
    ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%ka0,%ka1,%ka2,%ka3}, [%rd_svt_rd0];
    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%fo16,%fo17,%fo18,%fo19}, {%ka0,%ka1,%ka2,%ka3}, {%pb0,%pb1}, {%fo16,%fo17,%fo18,%fo19};
    ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%ka0,%ka1,%ka2,%ka3}, [%rd_svt_rd1];
    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%fo20,%fo21,%fo22,%fo23}, {%ka0,%ka1,%ka2,%ka3}, {%pb0,%pb1}, {%fo20,%fo21,%fo22,%fo23};
    bar.warp.sync 0xffffffff;

    // Chunk 3 (dims 96..127 -> fo24..31)
    ld.shared.v4.b32 {%ka0,%ka1,%ka2,%ka3}, [%rd17 +  96];
    mov.b32 {%he0,%he1}, %ka0; cvt.rn.f16x2.e4m3x2 %hb0, %he0; cvt.rn.f16x2.e4m3x2 %hb1, %he1;
    mov.b32 {%he0,%he1}, %ka1; cvt.rn.f16x2.e4m3x2 %hb2, %he0; cvt.rn.f16x2.e4m3x2 %hb3, %he1;
    st.shared.v4.b32 [%rd_svt_wr +  0], {%hb0,%hb1,%hb2,%hb3};
    mov.b32 {%he0,%he1}, %ka2; cvt.rn.f16x2.e4m3x2 %hb0, %he0; cvt.rn.f16x2.e4m3x2 %hb1, %he1;
    mov.b32 {%he0,%he1}, %ka3; cvt.rn.f16x2.e4m3x2 %hb2, %he0; cvt.rn.f16x2.e4m3x2 %hb3, %he1;
    st.shared.v4.b32 [%rd_svt_wr + 16], {%hb0,%hb1,%hb2,%hb3};
    bar.warp.sync 0xffffffff;
    ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%ka0,%ka1,%ka2,%ka3}, [%rd_svt_rd0];
    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%fo24,%fo25,%fo26,%fo27}, {%ka0,%ka1,%ka2,%ka3}, {%pb0,%pb1}, {%fo24,%fo25,%fo26,%fo27};
    ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%ka0,%ka1,%ka2,%ka3}, [%rd_svt_rd1];
    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%fo28,%fo29,%fo30,%fo31}, {%ka0,%ka1,%ka2,%ka3}, {%pb0,%pb1}, {%fo28,%fo29,%fo30,%fo31};
    bar.warp.sync 0xffffffff;

    // Chunk 4 (dims 128..159 -> fo32..39)
    ld.shared.v4.b32 {%ka0,%ka1,%ka2,%ka3}, [%rd17 + 128];
    mov.b32 {%he0,%he1}, %ka0; cvt.rn.f16x2.e4m3x2 %hb0, %he0; cvt.rn.f16x2.e4m3x2 %hb1, %he1;
    mov.b32 {%he0,%he1}, %ka1; cvt.rn.f16x2.e4m3x2 %hb2, %he0; cvt.rn.f16x2.e4m3x2 %hb3, %he1;
    st.shared.v4.b32 [%rd_svt_wr +  0], {%hb0,%hb1,%hb2,%hb3};
    mov.b32 {%he0,%he1}, %ka2; cvt.rn.f16x2.e4m3x2 %hb0, %he0; cvt.rn.f16x2.e4m3x2 %hb1, %he1;
    mov.b32 {%he0,%he1}, %ka3; cvt.rn.f16x2.e4m3x2 %hb2, %he0; cvt.rn.f16x2.e4m3x2 %hb3, %he1;
    st.shared.v4.b32 [%rd_svt_wr + 16], {%hb0,%hb1,%hb2,%hb3};
    bar.warp.sync 0xffffffff;
    ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%ka0,%ka1,%ka2,%ka3}, [%rd_svt_rd0];
    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%fo32,%fo33,%fo34,%fo35}, {%ka0,%ka1,%ka2,%ka3}, {%pb0,%pb1}, {%fo32,%fo33,%fo34,%fo35};
    ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%ka0,%ka1,%ka2,%ka3}, [%rd_svt_rd1];
    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%fo36,%fo37,%fo38,%fo39}, {%ka0,%ka1,%ka2,%ka3}, {%pb0,%pb1}, {%fo36,%fo37,%fo38,%fo39};
    bar.warp.sync 0xffffffff;

    // Chunk 5 (dims 160..191 -> fo40..47)
    ld.shared.v4.b32 {%ka0,%ka1,%ka2,%ka3}, [%rd17 + 160];
    mov.b32 {%he0,%he1}, %ka0; cvt.rn.f16x2.e4m3x2 %hb0, %he0; cvt.rn.f16x2.e4m3x2 %hb1, %he1;
    mov.b32 {%he0,%he1}, %ka1; cvt.rn.f16x2.e4m3x2 %hb2, %he0; cvt.rn.f16x2.e4m3x2 %hb3, %he1;
    st.shared.v4.b32 [%rd_svt_wr +  0], {%hb0,%hb1,%hb2,%hb3};
    mov.b32 {%he0,%he1}, %ka2; cvt.rn.f16x2.e4m3x2 %hb0, %he0; cvt.rn.f16x2.e4m3x2 %hb1, %he1;
    mov.b32 {%he0,%he1}, %ka3; cvt.rn.f16x2.e4m3x2 %hb2, %he0; cvt.rn.f16x2.e4m3x2 %hb3, %he1;
    st.shared.v4.b32 [%rd_svt_wr + 16], {%hb0,%hb1,%hb2,%hb3};
    bar.warp.sync 0xffffffff;
    ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%ka0,%ka1,%ka2,%ka3}, [%rd_svt_rd0];
    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%fo40,%fo41,%fo42,%fo43}, {%ka0,%ka1,%ka2,%ka3}, {%pb0,%pb1}, {%fo40,%fo41,%fo42,%fo43};
    ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%ka0,%ka1,%ka2,%ka3}, [%rd_svt_rd1];
    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%fo44,%fo45,%fo46,%fo47}, {%ka0,%ka1,%ka2,%ka3}, {%pb0,%pb1}, {%fo44,%fo45,%fo46,%fo47};
    bar.warp.sync 0xffffffff;

    // Chunk 6 (dims 192..223 -> fo48..55)
    ld.shared.v4.b32 {%ka0,%ka1,%ka2,%ka3}, [%rd17 + 192];
    mov.b32 {%he0,%he1}, %ka0; cvt.rn.f16x2.e4m3x2 %hb0, %he0; cvt.rn.f16x2.e4m3x2 %hb1, %he1;
    mov.b32 {%he0,%he1}, %ka1; cvt.rn.f16x2.e4m3x2 %hb2, %he0; cvt.rn.f16x2.e4m3x2 %hb3, %he1;
    st.shared.v4.b32 [%rd_svt_wr +  0], {%hb0,%hb1,%hb2,%hb3};
    mov.b32 {%he0,%he1}, %ka2; cvt.rn.f16x2.e4m3x2 %hb0, %he0; cvt.rn.f16x2.e4m3x2 %hb1, %he1;
    mov.b32 {%he0,%he1}, %ka3; cvt.rn.f16x2.e4m3x2 %hb2, %he0; cvt.rn.f16x2.e4m3x2 %hb3, %he1;
    st.shared.v4.b32 [%rd_svt_wr + 16], {%hb0,%hb1,%hb2,%hb3};
    bar.warp.sync 0xffffffff;
    ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%ka0,%ka1,%ka2,%ka3}, [%rd_svt_rd0];
    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%fo48,%fo49,%fo50,%fo51}, {%ka0,%ka1,%ka2,%ka3}, {%pb0,%pb1}, {%fo48,%fo49,%fo50,%fo51};
    ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%ka0,%ka1,%ka2,%ka3}, [%rd_svt_rd1];
    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%fo52,%fo53,%fo54,%fo55}, {%ka0,%ka1,%ka2,%ka3}, {%pb0,%pb1}, {%fo52,%fo53,%fo54,%fo55};
    bar.warp.sync 0xffffffff;

    // Chunk 7 (dims 224..255 -> fo56..63)
    ld.shared.v4.b32 {%ka0,%ka1,%ka2,%ka3}, [%rd17 + 224];
    mov.b32 {%he0,%he1}, %ka0; cvt.rn.f16x2.e4m3x2 %hb0, %he0; cvt.rn.f16x2.e4m3x2 %hb1, %he1;
    mov.b32 {%he0,%he1}, %ka1; cvt.rn.f16x2.e4m3x2 %hb2, %he0; cvt.rn.f16x2.e4m3x2 %hb3, %he1;
    st.shared.v4.b32 [%rd_svt_wr +  0], {%hb0,%hb1,%hb2,%hb3};
    mov.b32 {%he0,%he1}, %ka2; cvt.rn.f16x2.e4m3x2 %hb0, %he0; cvt.rn.f16x2.e4m3x2 %hb1, %he1;
    mov.b32 {%he0,%he1}, %ka3; cvt.rn.f16x2.e4m3x2 %hb2, %he0; cvt.rn.f16x2.e4m3x2 %hb3, %he1;
    st.shared.v4.b32 [%rd_svt_wr + 16], {%hb0,%hb1,%hb2,%hb3};
    bar.warp.sync 0xffffffff;
    ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%ka0,%ka1,%ka2,%ka3}, [%rd_svt_rd0];
    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%fo56,%fo57,%fo58,%fo59}, {%ka0,%ka1,%ka2,%ka3}, {%pb0,%pb1}, {%fo56,%fo57,%fo58,%fo59};
    ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%ka0,%ka1,%ka2,%ka3}, [%rd_svt_rd1];
    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%fo60,%fo61,%fo62,%fo63}, {%ka0,%ka1,%ka2,%ka3}, {%pb0,%pb1}, {%fo60,%fo61,%fo62,%fo63};
    bar.warp.sync 0xffffffff;

    @!%p_hasn bra L_BQ1_EPILOGUE;
    xor.b32 %r_st, %r_st, 1;
    @%p_nxt_t setp.eq.u32 %p_tail, 1, 1;
    @%p_nxt_t mov.u32 %r_nval, %r_ntail;
    @!%p_nxt_t add.u32 %r_bidx, %r_bidx, 4;
    @!%p_nxt_t sub.u32 %r14, %r_nsel, %r_bidx;
    @!%p_nxt_t shl.b32 %r14, %r14, 2;
    @!%p_nxt_t min.u32 %r_nval, %r14, 16;
    bra L_BQ1_LOOP;

    // ------------------------------------------------------------------------
    // Async loader subroutine A: load 4 QSA blocks [%r_b_ld .. +3] into %r_st_ld
    // ------------------------------------------------------------------------
L_BQ1_ISSUE_BLKS:
    // Lanes 0..3 resolve phys_tok_base for blocks b_ld + 0..3 (only 4 global BT loads total!)
    mov.u32 %r20, 0;
    setp.lt.u32 %p0, %r0, 4;
    add.u32 %r21, %r_b_ld, %r0;
    setp.lt.u32 %p1, %r21, %r_nsel;
    and.pred %p0, %p0, %p1;
    @!%p0 bra L_BQ1_PB_DONE;
    mov.u32 %r22, %r21;
    @%p_sp mov.u64 %rd10, s_topk;
    @%p_sp cvt.u64.u32 %rd11, %r21; @%p_sp shl.b64 %rd11, %rd11, 2; @%p_sp add.u64 %rd10, %rd10, %rd11;
    @%p_sp ld.shared.u32 %r22, [%rd10];
    @%p_pg bra L_BQ1_PB_PG;
    shl.b32 %r20, %r22, 2;
    bra L_BQ1_PB_DONE;
L_BQ1_PB_PG:
    shr.u32 %r23, %r22, 4;                              // kv_page = qblk / 16
    and.b32 %r24, %r22, 15;                             // in_page_qblk
    cvt.u64.u32 %rd10, %r23; shl.b64 %rd10, %rd10, 2; add.u64 %rd10, %rd_bt, %rd10;
    ld.global.u32 %r23, [%rd10];                        // phys_page
    shl.b32 %r23, %r23, 6; shl.b32 %r24, %r24, 2; add.u32 %r20, %r23, %r24;
L_BQ1_PB_DONE:
    shfl.sync.idx.b32 %r_pb0, %r20, 0, 31, 0xffffffff;
    shfl.sync.idx.b32 %r_pb1, %r20, 1, 31, 0xffffffff;
    shfl.sync.idx.b32 %r_pb2, %r20, 2, 31, 0xffffffff;
    shfl.sync.idx.b32 %r_pb3, %r20, 3, 31, 0xffffffff;

    setp.eq.u32 %p0, %r_st_ld, 0;
    selp.u32 %r25, 0, 4096, %p0; cvt.u64.u32 %rd18, %r25; add.u64 %rd18, %rd_sk_base, %rd18;
    selp.u32 %r25, 0, 4352, %p0; cvt.u64.u32 %rd19, %r25; add.u64 %rd19, %rd_sv_base, %rd19;
    selp.u32 %r25, 0,   64, %p0; cvt.u64.u32 %rd20, %r25; add.u64 %rd21, %rd_sks_base, %rd20;
    add.u64 %rd22, %rd_svs_base, %rd20;
    add.u64 %rd19, %rd19, %rd_sv_w;
    shl.b32 %r26, %r4, 2; cvt.u64.u32 %rd23, %r26;      // r0 * 4 B (scale offset)

    // Block j=0 (rows 0..3 -> rd_sk_w0)
    add.u32 %r27, %r_b_ld, 0; setp.lt.u32 %p1, %r27, %r_nsel; selp.u32 %r28, 16, 0, %p1; selp.u32 %r29, 4, 0, %p1;
    add.u32 %r30, %r_pb0, %r4; selp.u32 %r30, %r30, 0, %p1;
    cvt.u64.u32 %rd10, %r30; shl.b64 %rd10, %rd10, 9;
    add.u64 %rd11, %rd_kbase, %rd10; add.u64 %rd12, %rd_vbase, %rd10; add.u64 %rd13, %rd18, %rd_sk_w0;
    cp.async.ca.shared.global [%rd13 +    0], [%rd11 +   0], 16, %r28;
    cp.async.ca.shared.global [%rd13 + 2048], [%rd11 + 128], 16, %r28;
    cp.async.ca.shared.global [%rd19 +    0], [%rd12 +   0], 16, %r28;
    cp.async.ca.shared.global [%rd19 +  128], [%rd12 + 128], 16, %r28;
    @%p_c0 shl.b32 %r31, %r30, 1; @%p_c0 add.u32 %r31, %r31, %r6; @%p_c0 cvt.u64.u32 %rd10, %r31; @%p_c0 shl.b64 %rd10, %rd10, 2;
    @%p_c0 add.u64 %rd11, %rd_ks, %rd10; @%p_c0 add.u64 %rd12, %rd21, %rd23; @%p_c0 cp.async.ca.shared.global [%rd12 +  0], [%rd11], 4, %r29;
    @%p_c0 add.u64 %rd11, %rd_vs, %rd10; @%p_c0 add.u64 %rd12, %rd22, %rd23; @%p_c0 cp.async.ca.shared.global [%rd12 +  0], [%rd11], 4, %r29;

    // Block j=1 (rows 4..7 -> rd_sk_w1)
    add.u32 %r27, %r_b_ld, 1; setp.lt.u32 %p1, %r27, %r_nsel; selp.u32 %r28, 16, 0, %p1; selp.u32 %r29, 4, 0, %p1;
    add.u32 %r30, %r_pb1, %r4; selp.u32 %r30, %r30, 0, %p1;
    cvt.u64.u32 %rd10, %r30; shl.b64 %rd10, %rd10, 9;
    add.u64 %rd11, %rd_kbase, %rd10; add.u64 %rd12, %rd_vbase, %rd10; add.u64 %rd13, %rd18, %rd_sk_w1;
    cp.async.ca.shared.global [%rd13 +    0], [%rd11 +   0], 16, %r28;
    cp.async.ca.shared.global [%rd13 + 2048], [%rd11 + 128], 16, %r28;
    cp.async.ca.shared.global [%rd19 + 1088], [%rd12 +   0], 16, %r28;
    cp.async.ca.shared.global [%rd19 + 1216], [%rd12 + 128], 16, %r28;
    @%p_c0 shl.b32 %r31, %r30, 1; @%p_c0 add.u32 %r31, %r31, %r6; @%p_c0 cvt.u64.u32 %rd10, %r31; @%p_c0 shl.b64 %rd10, %rd10, 2;
    @%p_c0 add.u64 %rd11, %rd_ks, %rd10; @%p_c0 add.u64 %rd12, %rd21, %rd23; @%p_c0 cp.async.ca.shared.global [%rd12 + 16], [%rd11], 4, %r29;
    @%p_c0 add.u64 %rd11, %rd_vs, %rd10; @%p_c0 add.u64 %rd12, %rd22, %rd23; @%p_c0 cp.async.ca.shared.global [%rd12 + 16], [%rd11], 4, %r29;

    // Block j=2 (rows 8..11 -> rd_sk_w0 + 1024)
    add.u32 %r27, %r_b_ld, 2; setp.lt.u32 %p1, %r27, %r_nsel; selp.u32 %r28, 16, 0, %p1; selp.u32 %r29, 4, 0, %p1;
    add.u32 %r30, %r_pb2, %r4; selp.u32 %r30, %r30, 0, %p1;
    cvt.u64.u32 %rd10, %r30; shl.b64 %rd10, %rd10, 9;
    add.u64 %rd11, %rd_kbase, %rd10; add.u64 %rd12, %rd_vbase, %rd10; add.u64 %rd13, %rd18, %rd_sk_w0;
    cp.async.ca.shared.global [%rd13 + 1024], [%rd11 +   0], 16, %r28;
    cp.async.ca.shared.global [%rd13 + 3072], [%rd11 + 128], 16, %r28;
    cp.async.ca.shared.global [%rd19 + 2176], [%rd12 +   0], 16, %r28;
    cp.async.ca.shared.global [%rd19 + 2304], [%rd12 + 128], 16, %r28;
    @%p_c0 shl.b32 %r31, %r30, 1; @%p_c0 add.u32 %r31, %r31, %r6; @%p_c0 cvt.u64.u32 %rd10, %r31; @%p_c0 shl.b64 %rd10, %rd10, 2;
    @%p_c0 add.u64 %rd11, %rd_ks, %rd10; @%p_c0 add.u64 %rd12, %rd21, %rd23; @%p_c0 cp.async.ca.shared.global [%rd12 + 32], [%rd11], 4, %r29;
    @%p_c0 add.u64 %rd11, %rd_vs, %rd10; @%p_c0 add.u64 %rd12, %rd22, %rd23; @%p_c0 cp.async.ca.shared.global [%rd12 + 32], [%rd11], 4, %r29;

    // Block j=3 (rows 12..15 -> rd_sk_w1 + 1024)
    add.u32 %r27, %r_b_ld, 3; setp.lt.u32 %p1, %r27, %r_nsel; selp.u32 %r28, 16, 0, %p1; selp.u32 %r29, 4, 0, %p1;
    add.u32 %r30, %r_pb3, %r4; selp.u32 %r30, %r30, 0, %p1;
    cvt.u64.u32 %rd10, %r30; shl.b64 %rd10, %rd10, 9;
    add.u64 %rd11, %rd_kbase, %rd10; add.u64 %rd12, %rd_vbase, %rd10; add.u64 %rd13, %rd18, %rd_sk_w1;
    cp.async.ca.shared.global [%rd13 + 1024], [%rd11 +   0], 16, %r28;
    cp.async.ca.shared.global [%rd13 + 3072], [%rd11 + 128], 16, %r28;
    cp.async.ca.shared.global [%rd19 + 3264], [%rd12 +   0], 16, %r28;
    cp.async.ca.shared.global [%rd19 + 3392], [%rd12 + 128], 16, %r28;
    @%p_c0 shl.b32 %r31, %r30, 1; @%p_c0 add.u32 %r31, %r31, %r6; @%p_c0 cvt.u64.u32 %rd10, %r31; @%p_c0 shl.b64 %rd10, %rd10, 2;
    @%p_c0 add.u64 %rd11, %rd_ks, %rd10; @%p_c0 add.u64 %rd12, %rd21, %rd23; @%p_c0 cp.async.ca.shared.global [%rd12 + 48], [%rd11], 4, %r29;
    @%p_c0 add.u64 %rd11, %rd_vs, %rd10; @%p_c0 add.u64 %rd12, %rd22, %rd23; @%p_c0 cp.async.ca.shared.global [%rd12 + 48], [%rd11], 4, %r29;

    cp.async.commit_group;
    setp.eq.u32 %p0, %r_ld_mode, 0;
    @%p0 bra L_BQ1_AFTER_PRO;
    bra L_BQ1_WAIT1;

    // ------------------------------------------------------------------------
    // Async loader subroutine B: load 1..3 causal tail tokens into %r_st_ld
    // ------------------------------------------------------------------------
L_BQ1_ISSUE_TAIL:
    // tail_tok_start is always a multiple of 4, so all 1..3 tail tokens share one KV page!
    mov.u32 %r20, %r_tstart;
    @!%p_pg bra L_BQ1_TPB_OK;
    shr.u32 %r23, %r_tstart, 6;
    and.b32 %r24, %r_tstart, 63;
    cvt.u64.u32 %rd10, %r23; shl.b64 %rd10, %rd10, 2; add.u64 %rd10, %rd_bt, %rd10;
    ld.global.u32 %r23, [%rd10];
    shl.b32 %r23, %r23, 6; add.u32 %r20, %r23, %r24;
L_BQ1_TPB_OK:
    setp.eq.u32 %p0, %r_st_ld, 0;
    selp.u32 %r25, 0, 4096, %p0; cvt.u64.u32 %rd18, %r25; add.u64 %rd18, %rd_sk_base, %rd18;
    selp.u32 %r25, 0, 4352, %p0; cvt.u64.u32 %rd19, %r25; add.u64 %rd19, %rd_sv_base, %rd19;
    selp.u32 %r25, 0,   64, %p0; cvt.u64.u32 %rd20, %r25; add.u64 %rd21, %rd_sks_base, %rd20;
    add.u64 %rd22, %rd_svs_base, %rd20;
    add.u64 %rd19, %rd19, %rd_sv_w;
    shl.b32 %r26, %r4, 2; cvt.u64.u32 %rd23, %r26;

    setp.lt.u32 %p1, %r4, %r_ntail;
    selp.u32 %r28, 16, 0, %p1; selp.u32 %r29, 4, 0, %p1;
    add.u32 %r30, %r20, %r4; selp.u32 %r30, %r30, 0, %p1;
    cvt.u64.u32 %rd10, %r30; shl.b64 %rd10, %rd10, 9;
    add.u64 %rd11, %rd_kbase, %rd10; add.u64 %rd12, %rd_vbase, %rd10; add.u64 %rd13, %rd18, %rd_sk_w0;
    cp.async.ca.shared.global [%rd13 +    0], [%rd11 +   0], 16, %r28;
    cp.async.ca.shared.global [%rd13 + 2048], [%rd11 + 128], 16, %r28;
    cp.async.ca.shared.global [%rd19 +    0], [%rd12 +   0], 16, %r28;
    cp.async.ca.shared.global [%rd19 +  128], [%rd12 + 128], 16, %r28;
    @%p_c0 shl.b32 %r31, %r30, 1; @%p_c0 add.u32 %r31, %r31, %r6; @%p_c0 cvt.u64.u32 %rd10, %r31; @%p_c0 shl.b64 %rd10, %rd10, 2;
    @%p_c0 add.u64 %rd11, %rd_ks, %rd10; @%p_c0 add.u64 %rd12, %rd21, %rd23; @%p_c0 cp.async.ca.shared.global [%rd12 + 0], [%rd11], 4, %r29;
    @%p_c0 add.u64 %rd11, %rd_vs, %rd10; @%p_c0 add.u64 %rd12, %rd22, %rd23; @%p_c0 cp.async.ca.shared.global [%rd12 + 0], [%rd11], 4, %r29;
    // Zero remaining rows 4..15 in s_k/s_v so NaN-free MMA inputs are guaranteed
    mov.u32 %r28, 0;
    add.u64 %rd13, %rd18, %rd_sk_w1;
    cp.async.ca.shared.global [%rd13 +    0], [%rd_kbase], 16, %r28;
    cp.async.ca.shared.global [%rd13 + 2048], [%rd_kbase], 16, %r28;
    cp.async.ca.shared.global [%rd13 + 1024], [%rd_kbase], 16, %r28;
    cp.async.ca.shared.global [%rd13 + 3072], [%rd_kbase], 16, %r28;
    add.u64 %rd13, %rd18, %rd_sk_w0;
    cp.async.ca.shared.global [%rd13 + 1024], [%rd_kbase], 16, %r28;
    cp.async.ca.shared.global [%rd13 + 3072], [%rd_kbase], 16, %r28;
    cp.async.ca.shared.global [%rd19 + 1088], [%rd_vbase], 16, %r28;
    cp.async.ca.shared.global [%rd19 + 1216], [%rd_vbase], 16, %r28;
    cp.async.ca.shared.global [%rd19 + 2176], [%rd_vbase], 16, %r28;
    cp.async.ca.shared.global [%rd19 + 2304], [%rd_vbase], 16, %r28;
    cp.async.ca.shared.global [%rd19 + 3264], [%rd_vbase], 16, %r28;
    cp.async.ca.shared.global [%rd19 + 3392], [%rd_vbase], 16, %r28;
    @%p_c0 add.u64 %rd12, %rd21, %rd23;
    @%p_c0 cp.async.ca.shared.global [%rd12 + 16], [%rd_ks], 4, %r28;
    @%p_c0 cp.async.ca.shared.global [%rd12 + 32], [%rd_ks], 4, %r28;
    @%p_c0 cp.async.ca.shared.global [%rd12 + 48], [%rd_ks], 4, %r28;
    @%p_c0 add.u64 %rd12, %rd22, %rd23;
    @%p_c0 cp.async.ca.shared.global [%rd12 + 16], [%rd_vs], 4, %r28;
    @%p_c0 cp.async.ca.shared.global [%rd12 + 32], [%rd_vs], 4, %r28;
    @%p_c0 cp.async.ca.shared.global [%rd12 + 48], [%rd_vs], 4, %r28;
    cp.async.commit_group;
    setp.eq.u32 %p0, %r_ld_mode, 2;
    @%p0 bra L_BQ1_AFTER_PRO;
    bra L_BQ1_WAIT1;

    // ------------------------------------------------------------------------
    // 5. Epilogue: O *= (1/l) * (1/64) [* sigmoid(gate)] -> global store
    //    Thread (g, t) owns:
    //      head h0 = kv_h*8 + 2*t     (even %fo: dim = d_tile*16 + g and +g+8)
    //      head h1 = kv_h*8 + 2*t + 1 (odd  %fo: dim = d_tile*16 + g and +g+8)
    // ------------------------------------------------------------------------
L_BQ1_EPILOGUE:
    rcp.approx.f32 %fx0, %fl0; mul.rn.f32 %fx0, %fx0, 0f3C800000;
    rcp.approx.f32 %fx1, %fl1; mul.rn.f32 %fx1, %fx1, 0f3C800000;
    shl.b32 %r14, %r6, 3; shl.b32 %r15, %r2, 1; add.u32 %r14, %r14, %r15; // h0 = kv_h*8 + 2*t
    shl.b32 %r15, %r7, 12; shl.b32 %r14, %r14, 8; add.u32 %r15, %r15, %r14; add.u32 %r15, %r15, %r1;
    cvt.u64.u32 %rd10, %r15; shl.b64 %rd10, %rd10, 2;
    add.u64 %rd11, %rd_out,  %rd10;                     // out_h0 (h1 is +1024 B)
    add.u64 %rd12, %rd_gate, %rd10;                     // gate_h0 (h1 is +1024 B)
    @!%p_gate bra L_BQ1_PLAIN;

    // Gated store (16 tiles x 4 elems = 64 elems)
    ld.global.f32 %fx2, [%rd12 +    0]; mul.rn.f32 %fx2,%fx2,0fBFB8AA3B; ex2.approx.f32 %fx2,%fx2; add.rn.f32 %fx2,%fx2,1.0; rcp.approx.f32 %fx2,%fx2; mul.rn.f32 %fo0, %fo0, %fx0; mul.rn.f32 %fo0, %fo0, %fx2; st.global.f32 [%rd11 +    0], %fo0;
    ld.global.f32 %fx2, [%rd12 + 1024]; mul.rn.f32 %fx2,%fx2,0fBFB8AA3B; ex2.approx.f32 %fx2,%fx2; add.rn.f32 %fx2,%fx2,1.0; rcp.approx.f32 %fx2,%fx2; mul.rn.f32 %fo1, %fo1, %fx1; mul.rn.f32 %fo1, %fo1, %fx2; st.global.f32 [%rd11 + 1024], %fo1;
    ld.global.f32 %fx2, [%rd12 +   32]; mul.rn.f32 %fx2,%fx2,0fBFB8AA3B; ex2.approx.f32 %fx2,%fx2; add.rn.f32 %fx2,%fx2,1.0; rcp.approx.f32 %fx2,%fx2; mul.rn.f32 %fo2, %fo2, %fx0; mul.rn.f32 %fo2, %fo2, %fx2; st.global.f32 [%rd11 +   32], %fo2;
    ld.global.f32 %fx2, [%rd12 + 1056]; mul.rn.f32 %fx2,%fx2,0fBFB8AA3B; ex2.approx.f32 %fx2,%fx2; add.rn.f32 %fx2,%fx2,1.0; rcp.approx.f32 %fx2,%fx2; mul.rn.f32 %fo3, %fo3, %fx1; mul.rn.f32 %fo3, %fo3, %fx2; st.global.f32 [%rd11 + 1056], %fo3;
    ld.global.f32 %fx2, [%rd12 +   64]; mul.rn.f32 %fx2,%fx2,0fBFB8AA3B; ex2.approx.f32 %fx2,%fx2; add.rn.f32 %fx2,%fx2,1.0; rcp.approx.f32 %fx2,%fx2; mul.rn.f32 %fo4, %fo4, %fx0; mul.rn.f32 %fo4, %fo4, %fx2; st.global.f32 [%rd11 +   64], %fo4;
    ld.global.f32 %fx2, [%rd12 + 1088]; mul.rn.f32 %fx2,%fx2,0fBFB8AA3B; ex2.approx.f32 %fx2,%fx2; add.rn.f32 %fx2,%fx2,1.0; rcp.approx.f32 %fx2,%fx2; mul.rn.f32 %fo5, %fo5, %fx1; mul.rn.f32 %fo5, %fo5, %fx2; st.global.f32 [%rd11 + 1088], %fo5;
    ld.global.f32 %fx2, [%rd12 +   96]; mul.rn.f32 %fx2,%fx2,0fBFB8AA3B; ex2.approx.f32 %fx2,%fx2; add.rn.f32 %fx2,%fx2,1.0; rcp.approx.f32 %fx2,%fx2; mul.rn.f32 %fo6, %fo6, %fx0; mul.rn.f32 %fo6, %fo6, %fx2; st.global.f32 [%rd11 +   96], %fo6;
    ld.global.f32 %fx2, [%rd12 + 1120]; mul.rn.f32 %fx2,%fx2,0fBFB8AA3B; ex2.approx.f32 %fx2,%fx2; add.rn.f32 %fx2,%fx2,1.0; rcp.approx.f32 %fx2,%fx2; mul.rn.f32 %fo7, %fo7, %fx1; mul.rn.f32 %fo7, %fo7, %fx2; st.global.f32 [%rd11 + 1120], %fo7;
    ld.global.f32 %fx2, [%rd12 +  128]; mul.rn.f32 %fx2,%fx2,0fBFB8AA3B; ex2.approx.f32 %fx2,%fx2; add.rn.f32 %fx2,%fx2,1.0; rcp.approx.f32 %fx2,%fx2; mul.rn.f32 %fo8, %fo8, %fx0; mul.rn.f32 %fo8, %fo8, %fx2; st.global.f32 [%rd11 +  128], %fo8;
    ld.global.f32 %fx2, [%rd12 + 1152]; mul.rn.f32 %fx2,%fx2,0fBFB8AA3B; ex2.approx.f32 %fx2,%fx2; add.rn.f32 %fx2,%fx2,1.0; rcp.approx.f32 %fx2,%fx2; mul.rn.f32 %fo9, %fo9, %fx1; mul.rn.f32 %fo9, %fo9, %fx2; st.global.f32 [%rd11 + 1152], %fo9;
    ld.global.f32 %fx2, [%rd12 +  160]; mul.rn.f32 %fx2,%fx2,0fBFB8AA3B; ex2.approx.f32 %fx2,%fx2; add.rn.f32 %fx2,%fx2,1.0; rcp.approx.f32 %fx2,%fx2; mul.rn.f32 %fo10,%fo10,%fx0; mul.rn.f32 %fo10,%fo10,%fx2; st.global.f32 [%rd11 +  160], %fo10;
    ld.global.f32 %fx2, [%rd12 + 1184]; mul.rn.f32 %fx2,%fx2,0fBFB8AA3B; ex2.approx.f32 %fx2,%fx2; add.rn.f32 %fx2,%fx2,1.0; rcp.approx.f32 %fx2,%fx2; mul.rn.f32 %fo11,%fo11,%fx1; mul.rn.f32 %fo11,%fo11,%fx2; st.global.f32 [%rd11 + 1184], %fo11;
    ld.global.f32 %fx2, [%rd12 +  192]; mul.rn.f32 %fx2,%fx2,0fBFB8AA3B; ex2.approx.f32 %fx2,%fx2; add.rn.f32 %fx2,%fx2,1.0; rcp.approx.f32 %fx2,%fx2; mul.rn.f32 %fo12,%fo12,%fx0; mul.rn.f32 %fo12,%fo12,%fx2; st.global.f32 [%rd11 +  192], %fo12;
    ld.global.f32 %fx2, [%rd12 + 1216]; mul.rn.f32 %fx2,%fx2,0fBFB8AA3B; ex2.approx.f32 %fx2,%fx2; add.rn.f32 %fx2,%fx2,1.0; rcp.approx.f32 %fx2,%fx2; mul.rn.f32 %fo13,%fo13,%fx1; mul.rn.f32 %fo13,%fo13,%fx2; st.global.f32 [%rd11 + 1216], %fo13;
    ld.global.f32 %fx2, [%rd12 +  224]; mul.rn.f32 %fx2,%fx2,0fBFB8AA3B; ex2.approx.f32 %fx2,%fx2; add.rn.f32 %fx2,%fx2,1.0; rcp.approx.f32 %fx2,%fx2; mul.rn.f32 %fo14,%fo14,%fx0; mul.rn.f32 %fo14,%fo14,%fx2; st.global.f32 [%rd11 +  224], %fo14;
    ld.global.f32 %fx2, [%rd12 + 1248]; mul.rn.f32 %fx2,%fx2,0fBFB8AA3B; ex2.approx.f32 %fx2,%fx2; add.rn.f32 %fx2,%fx2,1.0; rcp.approx.f32 %fx2,%fx2; mul.rn.f32 %fo15,%fo15,%fx1; mul.rn.f32 %fo15,%fo15,%fx2; st.global.f32 [%rd11 + 1248], %fo15;
    ld.global.f32 %fx2, [%rd12 +  256]; mul.rn.f32 %fx2,%fx2,0fBFB8AA3B; ex2.approx.f32 %fx2,%fx2; add.rn.f32 %fx2,%fx2,1.0; rcp.approx.f32 %fx2,%fx2; mul.rn.f32 %fo16,%fo16,%fx0; mul.rn.f32 %fo16,%fo16,%fx2; st.global.f32 [%rd11 +  256], %fo16;
    ld.global.f32 %fx2, [%rd12 + 1280]; mul.rn.f32 %fx2,%fx2,0fBFB8AA3B; ex2.approx.f32 %fx2,%fx2; add.rn.f32 %fx2,%fx2,1.0; rcp.approx.f32 %fx2,%fx2; mul.rn.f32 %fo17,%fo17,%fx1; mul.rn.f32 %fo17,%fo17,%fx2; st.global.f32 [%rd11 + 1280], %fo17;
    ld.global.f32 %fx2, [%rd12 +  288]; mul.rn.f32 %fx2,%fx2,0fBFB8AA3B; ex2.approx.f32 %fx2,%fx2; add.rn.f32 %fx2,%fx2,1.0; rcp.approx.f32 %fx2,%fx2; mul.rn.f32 %fo18,%fo18,%fx0; mul.rn.f32 %fo18,%fo18,%fx2; st.global.f32 [%rd11 +  288], %fo18;
    ld.global.f32 %fx2, [%rd12 + 1312]; mul.rn.f32 %fx2,%fx2,0fBFB8AA3B; ex2.approx.f32 %fx2,%fx2; add.rn.f32 %fx2,%fx2,1.0; rcp.approx.f32 %fx2,%fx2; mul.rn.f32 %fo19,%fo19,%fx1; mul.rn.f32 %fo19,%fo19,%fx2; st.global.f32 [%rd11 + 1312], %fo19;
    ld.global.f32 %fx2, [%rd12 +  320]; mul.rn.f32 %fx2,%fx2,0fBFB8AA3B; ex2.approx.f32 %fx2,%fx2; add.rn.f32 %fx2,%fx2,1.0; rcp.approx.f32 %fx2,%fx2; mul.rn.f32 %fo20,%fo20,%fx0; mul.rn.f32 %fo20,%fo20,%fx2; st.global.f32 [%rd11 +  320], %fo20;
    ld.global.f32 %fx2, [%rd12 + 1344]; mul.rn.f32 %fx2,%fx2,0fBFB8AA3B; ex2.approx.f32 %fx2,%fx2; add.rn.f32 %fx2,%fx2,1.0; rcp.approx.f32 %fx2,%fx2; mul.rn.f32 %fo21,%fo21,%fx1; mul.rn.f32 %fo21,%fo21,%fx2; st.global.f32 [%rd11 + 1344], %fo21;
    ld.global.f32 %fx2, [%rd12 +  352]; mul.rn.f32 %fx2,%fx2,0fBFB8AA3B; ex2.approx.f32 %fx2,%fx2; add.rn.f32 %fx2,%fx2,1.0; rcp.approx.f32 %fx2,%fx2; mul.rn.f32 %fo22,%fo22,%fx0; mul.rn.f32 %fo22,%fo22,%fx2; st.global.f32 [%rd11 +  352], %fo22;
    ld.global.f32 %fx2, [%rd12 + 1376]; mul.rn.f32 %fx2,%fx2,0fBFB8AA3B; ex2.approx.f32 %fx2,%fx2; add.rn.f32 %fx2,%fx2,1.0; rcp.approx.f32 %fx2,%fx2; mul.rn.f32 %fo23,%fo23,%fx1; mul.rn.f32 %fo23,%fo23,%fx2; st.global.f32 [%rd11 + 1376], %fo23;
    ld.global.f32 %fx2, [%rd12 +  384]; mul.rn.f32 %fx2,%fx2,0fBFB8AA3B; ex2.approx.f32 %fx2,%fx2; add.rn.f32 %fx2,%fx2,1.0; rcp.approx.f32 %fx2,%fx2; mul.rn.f32 %fo24,%fo24,%fx0; mul.rn.f32 %fo24,%fo24,%fx2; st.global.f32 [%rd11 +  384], %fo24;
    ld.global.f32 %fx2, [%rd12 + 1408]; mul.rn.f32 %fx2,%fx2,0fBFB8AA3B; ex2.approx.f32 %fx2,%fx2; add.rn.f32 %fx2,%fx2,1.0; rcp.approx.f32 %fx2,%fx2; mul.rn.f32 %fo25,%fo25,%fx1; mul.rn.f32 %fo25,%fo25,%fx2; st.global.f32 [%rd11 + 1408], %fo25;
    ld.global.f32 %fx2, [%rd12 +  416]; mul.rn.f32 %fx2,%fx2,0fBFB8AA3B; ex2.approx.f32 %fx2,%fx2; add.rn.f32 %fx2,%fx2,1.0; rcp.approx.f32 %fx2,%fx2; mul.rn.f32 %fo26,%fo26,%fx0; mul.rn.f32 %fo26,%fo26,%fx2; st.global.f32 [%rd11 +  416], %fo26;
    ld.global.f32 %fx2, [%rd12 + 1440]; mul.rn.f32 %fx2,%fx2,0fBFB8AA3B; ex2.approx.f32 %fx2,%fx2; add.rn.f32 %fx2,%fx2,1.0; rcp.approx.f32 %fx2,%fx2; mul.rn.f32 %fo27,%fo27,%fx1; mul.rn.f32 %fo27,%fo27,%fx2; st.global.f32 [%rd11 + 1440], %fo27;
    ld.global.f32 %fx2, [%rd12 +  448]; mul.rn.f32 %fx2,%fx2,0fBFB8AA3B; ex2.approx.f32 %fx2,%fx2; add.rn.f32 %fx2,%fx2,1.0; rcp.approx.f32 %fx2,%fx2; mul.rn.f32 %fo28,%fo28,%fx0; mul.rn.f32 %fo28,%fo28,%fx2; st.global.f32 [%rd11 +  448], %fo28;
    ld.global.f32 %fx2, [%rd12 + 1472]; mul.rn.f32 %fx2,%fx2,0fBFB8AA3B; ex2.approx.f32 %fx2,%fx2; add.rn.f32 %fx2,%fx2,1.0; rcp.approx.f32 %fx2,%fx2; mul.rn.f32 %fo29,%fo29,%fx1; mul.rn.f32 %fo29,%fo29,%fx2; st.global.f32 [%rd11 + 1472], %fo29;
    ld.global.f32 %fx2, [%rd12 +  480]; mul.rn.f32 %fx2,%fx2,0fBFB8AA3B; ex2.approx.f32 %fx2,%fx2; add.rn.f32 %fx2,%fx2,1.0; rcp.approx.f32 %fx2,%fx2; mul.rn.f32 %fo30,%fo30,%fx0; mul.rn.f32 %fo30,%fo30,%fx2; st.global.f32 [%rd11 +  480], %fo30;
    ld.global.f32 %fx2, [%rd12 + 1504]; mul.rn.f32 %fx2,%fx2,0fBFB8AA3B; ex2.approx.f32 %fx2,%fx2; add.rn.f32 %fx2,%fx2,1.0; rcp.approx.f32 %fx2,%fx2; mul.rn.f32 %fo31,%fo31,%fx1; mul.rn.f32 %fo31,%fo31,%fx2; st.global.f32 [%rd11 + 1504], %fo31;
    ld.global.f32 %fx2, [%rd12 +  512]; mul.rn.f32 %fx2,%fx2,0fBFB8AA3B; ex2.approx.f32 %fx2,%fx2; add.rn.f32 %fx2,%fx2,1.0; rcp.approx.f32 %fx2,%fx2; mul.rn.f32 %fo32,%fo32,%fx0; mul.rn.f32 %fo32,%fo32,%fx2; st.global.f32 [%rd11 +  512], %fo32;
    ld.global.f32 %fx2, [%rd12 + 1536]; mul.rn.f32 %fx2,%fx2,0fBFB8AA3B; ex2.approx.f32 %fx2,%fx2; add.rn.f32 %fx2,%fx2,1.0; rcp.approx.f32 %fx2,%fx2; mul.rn.f32 %fo33,%fo33,%fx1; mul.rn.f32 %fo33,%fo33,%fx2; st.global.f32 [%rd11 + 1536], %fo33;
    ld.global.f32 %fx2, [%rd12 +  544]; mul.rn.f32 %fx2,%fx2,0fBFB8AA3B; ex2.approx.f32 %fx2,%fx2; add.rn.f32 %fx2,%fx2,1.0; rcp.approx.f32 %fx2,%fx2; mul.rn.f32 %fo34,%fo34,%fx0; mul.rn.f32 %fo34,%fo34,%fx2; st.global.f32 [%rd11 +  544], %fo34;
    ld.global.f32 %fx2, [%rd12 + 1568]; mul.rn.f32 %fx2,%fx2,0fBFB8AA3B; ex2.approx.f32 %fx2,%fx2; add.rn.f32 %fx2,%fx2,1.0; rcp.approx.f32 %fx2,%fx2; mul.rn.f32 %fo35,%fo35,%fx1; mul.rn.f32 %fo35,%fo35,%fx2; st.global.f32 [%rd11 + 1568], %fo35;
    ld.global.f32 %fx2, [%rd12 +  576]; mul.rn.f32 %fx2,%fx2,0fBFB8AA3B; ex2.approx.f32 %fx2,%fx2; add.rn.f32 %fx2,%fx2,1.0; rcp.approx.f32 %fx2,%fx2; mul.rn.f32 %fo36,%fo36,%fx0; mul.rn.f32 %fo36,%fo36,%fx2; st.global.f32 [%rd11 +  576], %fo36;
    ld.global.f32 %fx2, [%rd12 + 1600]; mul.rn.f32 %fx2,%fx2,0fBFB8AA3B; ex2.approx.f32 %fx2,%fx2; add.rn.f32 %fx2,%fx2,1.0; rcp.approx.f32 %fx2,%fx2; mul.rn.f32 %fo37,%fo37,%fx1; mul.rn.f32 %fo37,%fo37,%fx2; st.global.f32 [%rd11 + 1600], %fo37;
    ld.global.f32 %fx2, [%rd12 +  608]; mul.rn.f32 %fx2,%fx2,0fBFB8AA3B; ex2.approx.f32 %fx2,%fx2; add.rn.f32 %fx2,%fx2,1.0; rcp.approx.f32 %fx2,%fx2; mul.rn.f32 %fo38,%fo38,%fx0; mul.rn.f32 %fo38,%fo38,%fx2; st.global.f32 [%rd11 +  608], %fo38;
    ld.global.f32 %fx2, [%rd12 + 1632]; mul.rn.f32 %fx2,%fx2,0fBFB8AA3B; ex2.approx.f32 %fx2,%fx2; add.rn.f32 %fx2,%fx2,1.0; rcp.approx.f32 %fx2,%fx2; mul.rn.f32 %fo39,%fo39,%fx1; mul.rn.f32 %fo39,%fo39,%fx2; st.global.f32 [%rd11 + 1632], %fo39;
    ld.global.f32 %fx2, [%rd12 +  640]; mul.rn.f32 %fx2,%fx2,0fBFB8AA3B; ex2.approx.f32 %fx2,%fx2; add.rn.f32 %fx2,%fx2,1.0; rcp.approx.f32 %fx2,%fx2; mul.rn.f32 %fo40,%fo40,%fx0; mul.rn.f32 %fo40,%fo40,%fx2; st.global.f32 [%rd11 +  640], %fo40;
    ld.global.f32 %fx2, [%rd12 + 1664]; mul.rn.f32 %fx2,%fx2,0fBFB8AA3B; ex2.approx.f32 %fx2,%fx2; add.rn.f32 %fx2,%fx2,1.0; rcp.approx.f32 %fx2,%fx2; mul.rn.f32 %fo41,%fo41,%fx1; mul.rn.f32 %fo41,%fo41,%fx2; st.global.f32 [%rd11 + 1664], %fo41;
    ld.global.f32 %fx2, [%rd12 +  672]; mul.rn.f32 %fx2,%fx2,0fBFB8AA3B; ex2.approx.f32 %fx2,%fx2; add.rn.f32 %fx2,%fx2,1.0; rcp.approx.f32 %fx2,%fx2; mul.rn.f32 %fo42,%fo42,%fx0; mul.rn.f32 %fo42,%fo42,%fx2; st.global.f32 [%rd11 +  672], %fo42;
    ld.global.f32 %fx2, [%rd12 + 1696]; mul.rn.f32 %fx2,%fx2,0fBFB8AA3B; ex2.approx.f32 %fx2,%fx2; add.rn.f32 %fx2,%fx2,1.0; rcp.approx.f32 %fx2,%fx2; mul.rn.f32 %fo43,%fo43,%fx1; mul.rn.f32 %fo43,%fo43,%fx2; st.global.f32 [%rd11 + 1696], %fo43;
    ld.global.f32 %fx2, [%rd12 +  704]; mul.rn.f32 %fx2,%fx2,0fBFB8AA3B; ex2.approx.f32 %fx2,%fx2; add.rn.f32 %fx2,%fx2,1.0; rcp.approx.f32 %fx2,%fx2; mul.rn.f32 %fo44,%fo44,%fx0; mul.rn.f32 %fo44,%fo44,%fx2; st.global.f32 [%rd11 +  704], %fo44;
    ld.global.f32 %fx2, [%rd12 + 1728]; mul.rn.f32 %fx2,%fx2,0fBFB8AA3B; ex2.approx.f32 %fx2,%fx2; add.rn.f32 %fx2,%fx2,1.0; rcp.approx.f32 %fx2,%fx2; mul.rn.f32 %fo45,%fo45,%fx1; mul.rn.f32 %fo45,%fo45,%fx2; st.global.f32 [%rd11 + 1728], %fo45;
    ld.global.f32 %fx2, [%rd12 +  736]; mul.rn.f32 %fx2,%fx2,0fBFB8AA3B; ex2.approx.f32 %fx2,%fx2; add.rn.f32 %fx2,%fx2,1.0; rcp.approx.f32 %fx2,%fx2; mul.rn.f32 %fo46,%fo46,%fx0; mul.rn.f32 %fo46,%fo46,%fx2; st.global.f32 [%rd11 +  736], %fo46;
    ld.global.f32 %fx2, [%rd12 + 1760]; mul.rn.f32 %fx2,%fx2,0fBFB8AA3B; ex2.approx.f32 %fx2,%fx2; add.rn.f32 %fx2,%fx2,1.0; rcp.approx.f32 %fx2,%fx2; mul.rn.f32 %fo47,%fo47,%fx1; mul.rn.f32 %fo47,%fo47,%fx2; st.global.f32 [%rd11 + 1760], %fo47;
    ld.global.f32 %fx2, [%rd12 +  768]; mul.rn.f32 %fx2,%fx2,0fBFB8AA3B; ex2.approx.f32 %fx2,%fx2; add.rn.f32 %fx2,%fx2,1.0; rcp.approx.f32 %fx2,%fx2; mul.rn.f32 %fo48,%fo48,%fx0; mul.rn.f32 %fo48,%fo48,%fx2; st.global.f32 [%rd11 +  768], %fo48;
    ld.global.f32 %fx2, [%rd12 + 1792]; mul.rn.f32 %fx2,%fx2,0fBFB8AA3B; ex2.approx.f32 %fx2,%fx2; add.rn.f32 %fx2,%fx2,1.0; rcp.approx.f32 %fx2,%fx2; mul.rn.f32 %fo49,%fo49,%fx1; mul.rn.f32 %fo49,%fo49,%fx2; st.global.f32 [%rd11 + 1792], %fo49;
    ld.global.f32 %fx2, [%rd12 +  800]; mul.rn.f32 %fx2,%fx2,0fBFB8AA3B; ex2.approx.f32 %fx2,%fx2; add.rn.f32 %fx2,%fx2,1.0; rcp.approx.f32 %fx2,%fx2; mul.rn.f32 %fo50,%fo50,%fx0; mul.rn.f32 %fo50,%fo50,%fx2; st.global.f32 [%rd11 +  800], %fo50;
    ld.global.f32 %fx2, [%rd12 + 1824]; mul.rn.f32 %fx2,%fx2,0fBFB8AA3B; ex2.approx.f32 %fx2,%fx2; add.rn.f32 %fx2,%fx2,1.0; rcp.approx.f32 %fx2,%fx2; mul.rn.f32 %fo51,%fo51,%fx1; mul.rn.f32 %fo51,%fo51,%fx2; st.global.f32 [%rd11 + 1824], %fo51;
    ld.global.f32 %fx2, [%rd12 +  832]; mul.rn.f32 %fx2,%fx2,0fBFB8AA3B; ex2.approx.f32 %fx2,%fx2; add.rn.f32 %fx2,%fx2,1.0; rcp.approx.f32 %fx2,%fx2; mul.rn.f32 %fo52,%fo52,%fx0; mul.rn.f32 %fo52,%fo52,%fx2; st.global.f32 [%rd11 +  832], %fo52;
    ld.global.f32 %fx2, [%rd12 + 1856]; mul.rn.f32 %fx2,%fx2,0fBFB8AA3B; ex2.approx.f32 %fx2,%fx2; add.rn.f32 %fx2,%fx2,1.0; rcp.approx.f32 %fx2,%fx2; mul.rn.f32 %fo53,%fo53,%fx1; mul.rn.f32 %fo53,%fo53,%fx2; st.global.f32 [%rd11 + 1856], %fo53;
    ld.global.f32 %fx2, [%rd12 +  864]; mul.rn.f32 %fx2,%fx2,0fBFB8AA3B; ex2.approx.f32 %fx2,%fx2; add.rn.f32 %fx2,%fx2,1.0; rcp.approx.f32 %fx2,%fx2; mul.rn.f32 %fo54,%fo54,%fx0; mul.rn.f32 %fo54,%fo54,%fx2; st.global.f32 [%rd11 +  864], %fo54;
    ld.global.f32 %fx2, [%rd12 + 1888]; mul.rn.f32 %fx2,%fx2,0fBFB8AA3B; ex2.approx.f32 %fx2,%fx2; add.rn.f32 %fx2,%fx2,1.0; rcp.approx.f32 %fx2,%fx2; mul.rn.f32 %fo55,%fo55,%fx1; mul.rn.f32 %fo55,%fo55,%fx2; st.global.f32 [%rd11 + 1888], %fo55;
    ld.global.f32 %fx2, [%rd12 +  896]; mul.rn.f32 %fx2,%fx2,0fBFB8AA3B; ex2.approx.f32 %fx2,%fx2; add.rn.f32 %fx2,%fx2,1.0; rcp.approx.f32 %fx2,%fx2; mul.rn.f32 %fo56,%fo56,%fx0; mul.rn.f32 %fo56,%fo56,%fx2; st.global.f32 [%rd11 +  896], %fo56;
    ld.global.f32 %fx2, [%rd12 + 1920]; mul.rn.f32 %fx2,%fx2,0fBFB8AA3B; ex2.approx.f32 %fx2,%fx2; add.rn.f32 %fx2,%fx2,1.0; rcp.approx.f32 %fx2,%fx2; mul.rn.f32 %fo57,%fo57,%fx1; mul.rn.f32 %fo57,%fo57,%fx2; st.global.f32 [%rd11 + 1920], %fo57;
    ld.global.f32 %fx2, [%rd12 +  928]; mul.rn.f32 %fx2,%fx2,0fBFB8AA3B; ex2.approx.f32 %fx2,%fx2; add.rn.f32 %fx2,%fx2,1.0; rcp.approx.f32 %fx2,%fx2; mul.rn.f32 %fo58,%fo58,%fx0; mul.rn.f32 %fo58,%fo58,%fx2; st.global.f32 [%rd11 +  928], %fo58;
    ld.global.f32 %fx2, [%rd12 + 1952]; mul.rn.f32 %fx2,%fx2,0fBFB8AA3B; ex2.approx.f32 %fx2,%fx2; add.rn.f32 %fx2,%fx2,1.0; rcp.approx.f32 %fx2,%fx2; mul.rn.f32 %fo59,%fo59,%fx1; mul.rn.f32 %fo59,%fo59,%fx2; st.global.f32 [%rd11 + 1952], %fo59;
    ld.global.f32 %fx2, [%rd12 +  960]; mul.rn.f32 %fx2,%fx2,0fBFB8AA3B; ex2.approx.f32 %fx2,%fx2; add.rn.f32 %fx2,%fx2,1.0; rcp.approx.f32 %fx2,%fx2; mul.rn.f32 %fo60,%fo60,%fx0; mul.rn.f32 %fo60,%fo60,%fx2; st.global.f32 [%rd11 +  960], %fo60;
    ld.global.f32 %fx2, [%rd12 + 1984]; mul.rn.f32 %fx2,%fx2,0fBFB8AA3B; ex2.approx.f32 %fx2,%fx2; add.rn.f32 %fx2,%fx2,1.0; rcp.approx.f32 %fx2,%fx2; mul.rn.f32 %fo61,%fo61,%fx1; mul.rn.f32 %fo61,%fo61,%fx2; st.global.f32 [%rd11 + 1984], %fo61;
    ld.global.f32 %fx2, [%rd12 +  992]; mul.rn.f32 %fx2,%fx2,0fBFB8AA3B; ex2.approx.f32 %fx2,%fx2; add.rn.f32 %fx2,%fx2,1.0; rcp.approx.f32 %fx2,%fx2; mul.rn.f32 %fo62,%fo62,%fx0; mul.rn.f32 %fo62,%fo62,%fx2; st.global.f32 [%rd11 +  992], %fo62;
    ld.global.f32 %fx2, [%rd12 + 2016]; mul.rn.f32 %fx2,%fx2,0fBFB8AA3B; ex2.approx.f32 %fx2,%fx2; add.rn.f32 %fx2,%fx2,1.0; rcp.approx.f32 %fx2,%fx2; mul.rn.f32 %fo63,%fo63,%fx1; mul.rn.f32 %fo63,%fo63,%fx2; st.global.f32 [%rd11 + 2016], %fo63;
    bra L_BQ1_EXIT;

L_BQ1_PLAIN:
    mul.rn.f32 %fo0, %fo0, %fx0; st.global.f32 [%rd11 +    0], %fo0; mul.rn.f32 %fo1, %fo1, %fx1; st.global.f32 [%rd11 + 1024], %fo1;
    mul.rn.f32 %fo2, %fo2, %fx0; st.global.f32 [%rd11 +   32], %fo2; mul.rn.f32 %fo3, %fo3, %fx1; st.global.f32 [%rd11 + 1056], %fo3;
    mul.rn.f32 %fo4, %fo4, %fx0; st.global.f32 [%rd11 +   64], %fo4; mul.rn.f32 %fo5, %fo5, %fx1; st.global.f32 [%rd11 + 1088], %fo5;
    mul.rn.f32 %fo6, %fo6, %fx0; st.global.f32 [%rd11 +   96], %fo6; mul.rn.f32 %fo7, %fo7, %fx1; st.global.f32 [%rd11 + 1120], %fo7;
    mul.rn.f32 %fo8, %fo8, %fx0; st.global.f32 [%rd11 +  128], %fo8; mul.rn.f32 %fo9, %fo9, %fx1; st.global.f32 [%rd11 + 1152], %fo9;
    mul.rn.f32 %fo10,%fo10,%fx0; st.global.f32 [%rd11 +  160], %fo10; mul.rn.f32 %fo11,%fo11,%fx1; st.global.f32 [%rd11 + 1184], %fo11;
    mul.rn.f32 %fo12,%fo12,%fx0; st.global.f32 [%rd11 +  192], %fo12; mul.rn.f32 %fo13,%fo13,%fx1; st.global.f32 [%rd11 + 1216], %fo13;
    mul.rn.f32 %fo14,%fo14,%fx0; st.global.f32 [%rd11 +  224], %fo14; mul.rn.f32 %fo15,%fo15,%fx1; st.global.f32 [%rd11 + 1248], %fo15;
    mul.rn.f32 %fo16,%fo16,%fx0; st.global.f32 [%rd11 +  256], %fo16; mul.rn.f32 %fo17,%fo17,%fx1; st.global.f32 [%rd11 + 1280], %fo17;
    mul.rn.f32 %fo18,%fo18,%fx0; st.global.f32 [%rd11 +  288], %fo18; mul.rn.f32 %fo19,%fo19,%fx1; st.global.f32 [%rd11 + 1312], %fo19;
    mul.rn.f32 %fo20,%fo20,%fx0; st.global.f32 [%rd11 +  320], %fo20; mul.rn.f32 %fo21,%fo21,%fx1; st.global.f32 [%rd11 + 1344], %fo21;
    mul.rn.f32 %fo22,%fo22,%fx0; st.global.f32 [%rd11 +  352], %fo22; mul.rn.f32 %fo23,%fo23,%fx1; st.global.f32 [%rd11 + 1376], %fo23;
    mul.rn.f32 %fo24,%fo24,%fx0; st.global.f32 [%rd11 +  384], %fo24; mul.rn.f32 %fo25,%fo25,%fx1; st.global.f32 [%rd11 + 1408], %fo25;
    mul.rn.f32 %fo26,%fo26,%fx0; st.global.f32 [%rd11 +  416], %fo26; mul.rn.f32 %fo27,%fo27,%fx1; st.global.f32 [%rd11 + 1440], %fo27;
    mul.rn.f32 %fo28,%fo28,%fx0; st.global.f32 [%rd11 +  448], %fo28; mul.rn.f32 %fo29,%fo29,%fx1; st.global.f32 [%rd11 + 1472], %fo29;
    mul.rn.f32 %fo30,%fo30,%fx0; st.global.f32 [%rd11 +  480], %fo30; mul.rn.f32 %fo31,%fo31,%fx1; st.global.f32 [%rd11 + 1504], %fo31;
    mul.rn.f32 %fo32,%fo32,%fx0; st.global.f32 [%rd11 +  512], %fo32; mul.rn.f32 %fo33,%fo33,%fx1; st.global.f32 [%rd11 + 1536], %fo33;
    mul.rn.f32 %fo34,%fo34,%fx0; st.global.f32 [%rd11 +  544], %fo34; mul.rn.f32 %fo35,%fo35,%fx1; st.global.f32 [%rd11 + 1568], %fo35;
    mul.rn.f32 %fo36,%fo36,%fx0; st.global.f32 [%rd11 +  576], %fo36; mul.rn.f32 %fo37,%fo37,%fx1; st.global.f32 [%rd11 + 1600], %fo37;
    mul.rn.f32 %fo38,%fo38,%fx0; st.global.f32 [%rd11 +  608], %fo38; mul.rn.f32 %fo39,%fo39,%fx1; st.global.f32 [%rd11 + 1632], %fo39;
    mul.rn.f32 %fo40,%fo40,%fx0; st.global.f32 [%rd11 +  640], %fo40; mul.rn.f32 %fo41,%fo41,%fx1; st.global.f32 [%rd11 + 1664], %fo41;
    mul.rn.f32 %fo42,%fo42,%fx0; st.global.f32 [%rd11 +  672], %fo42; mul.rn.f32 %fo43,%fo43,%fx1; st.global.f32 [%rd11 + 1696], %fo43;
    mul.rn.f32 %fo44,%fo44,%fx0; st.global.f32 [%rd11 +  704], %fo44; mul.rn.f32 %fo45,%fo45,%fx1; st.global.f32 [%rd11 + 1728], %fo45;
    mul.rn.f32 %fo46,%fo46,%fx0; st.global.f32 [%rd11 +  736], %fo46; mul.rn.f32 %fo47,%fo47,%fx1; st.global.f32 [%rd11 + 1760], %fo47;
    mul.rn.f32 %fo48,%fo48,%fx0; st.global.f32 [%rd11 +  768], %fo48; mul.rn.f32 %fo49,%fo49,%fx1; st.global.f32 [%rd11 + 1792], %fo49;
    mul.rn.f32 %fo50,%fo50,%fx0; st.global.f32 [%rd11 +  800], %fo50; mul.rn.f32 %fo51,%fo51,%fx1; st.global.f32 [%rd11 + 1824], %fo51;
    mul.rn.f32 %fo52,%fo52,%fx0; st.global.f32 [%rd11 +  832], %fo52; mul.rn.f32 %fo53,%fo53,%fx1; st.global.f32 [%rd11 + 1856], %fo53;
    mul.rn.f32 %fo54,%fo54,%fx0; st.global.f32 [%rd11 +  864], %fo54; mul.rn.f32 %fo55,%fo55,%fx1; st.global.f32 [%rd11 + 1888], %fo55;
    mul.rn.f32 %fo56,%fo56,%fx0; st.global.f32 [%rd11 +  896], %fo56; mul.rn.f32 %fo57,%fo57,%fx1; st.global.f32 [%rd11 + 1920], %fo57;
    mul.rn.f32 %fo58,%fo58,%fx0; st.global.f32 [%rd11 +  928], %fo58; mul.rn.f32 %fo59,%fo59,%fx1; st.global.f32 [%rd11 + 1952], %fo59;
    mul.rn.f32 %fo60,%fo60,%fx0; st.global.f32 [%rd11 +  960], %fo60; mul.rn.f32 %fo61,%fo61,%fx1; st.global.f32 [%rd11 + 1984], %fo61;
    mul.rn.f32 %fo62,%fo62,%fx0; st.global.f32 [%rd11 +  992], %fo62; mul.rn.f32 %fo63,%fo63,%fx1; st.global.f32 [%rd11 + 2016], %fo63;

L_BQ1_EXIT:
    // @PDL_LAUNCH
    ret;
}

// ============================================================================
// q4_router_sk_topk_par_f32
//   Cycle 3 multi-CTA parallel router SK-reduce + softmax + top-8 + optional norm.
//   Grid=(M, 1, 1), Block=(32, 1, 1): 1 warp per SM across M SMs (0-ULP identical
//   to Phase 1 of q4_router_sk_topk_bucket_w8_f32, eliminates 1-CTA bottleneck at B>8).
// ============================================================================
.visible .entry q4_router_sk_topk_par_f32(
    .param .u64 p_part_r,
    .param .u64 p_eids,
    .param .u64 p_wts,
    .param .u32 p_M,
    .param .u32 p_sk,
    .param .u32 p_norm_topk
)
{
    .shared .align 16 .u32 s_eids[8];
    .shared .align 16 .f32 s_wts[8];

    .reg .pred %p<8>;
    .reg .u32  %r<20>;
    .reg .u64  %rd<14>;
    .reg .f32  %fv<8>, %fa<8>, %fb<8>, %fc<8>, %fd<8>, %f<10>;

    ld.param.u64 %rd0, [p_part_r];
    ld.param.u64 %rd1, [p_eids];
    ld.param.u64 %rd2, [p_wts];
    ld.param.u32 %r0,  [p_M];
    ld.param.u32 %r2,  [p_sk];
    ld.param.u32 %r3,  [p_norm_topk];

    mov.u32 %r7, %ctaid.x;         // row m in 0..M-1
    mov.u32 %r6, %tid.x;           // lane l in 0..31
    shl.b32 %r16, %r6, 2;          // lane * 4 in 0..124
    setp.eq.u32 %p0, %r6, 0;
    setp.ge.u32 %p1, %r7, %r0;
    @%p1 bra L_RTP_EXIT;

    cvt.u64.u32 %rd4, %r0; shl.b64 %rd4, %rd4, 10; // split stride = M * 256 * 4
    shl.b64 %rd10, %rd4, 1;                        // 2 * stride
    add.u64 %rd11, %rd10, %rd4;                    // 3 * stride
    shl.b64 %rd12, %rd4, 2;                        // 4 * stride

    shl.b32 %r8, %r7, 8; add.u32 %r8, %r8, %r16;
    cvt.u64.u32 %rd5, %r8; shl.b64 %rd5, %rd5, 2; add.u64 %rd5, %rd0, %rd5;
    mov.u32 %r9, 0;

    // @PDL_WAIT
L_RTP_SK4:
    add.u32 %r12, %r9, 4;
    setp.gt.u32 %p2, %r12, %r2;
    @%p2 bra L_RTP_SK2;
    add.u64 %rd6, %rd5, %rd4; add.u64 %rd7, %rd5, %rd10; add.u64 %rd8, %rd5, %rd11;
    ld.global.v4.f32 {%fa0, %fa1, %fa2, %fa3}, [%rd5 +   0]; ld.global.v4.f32 {%fa4, %fa5, %fa6, %fa7}, [%rd5 + 512];
    ld.global.v4.f32 {%fb0, %fb1, %fb2, %fb3}, [%rd6 +   0]; ld.global.v4.f32 {%fb4, %fb5, %fb6, %fb7}, [%rd6 + 512];
    ld.global.v4.f32 {%fc0, %fc1, %fc2, %fc3}, [%rd7 +   0]; ld.global.v4.f32 {%fc4, %fc5, %fc6, %fc7}, [%rd7 + 512];
    ld.global.v4.f32 {%fd0, %fd1, %fd2, %fd3}, [%rd8 +   0]; ld.global.v4.f32 {%fd4, %fd5, %fd6, %fd7}, [%rd8 + 512];
    setp.eq.u32 %p3, %r9, 0;
    @%p3 bra L_RTP_F4;
    add.rn.f32 %fv0, %fv0, %fa0; add.rn.f32 %fv1, %fv1, %fa1; add.rn.f32 %fv2, %fv2, %fa2; add.rn.f32 %fv3, %fv3, %fa3;
    add.rn.f32 %fv4, %fv4, %fa4; add.rn.f32 %fv5, %fv5, %fa5; add.rn.f32 %fv6, %fv6, %fa6; add.rn.f32 %fv7, %fv7, %fa7;
    bra L_RTP_A3;
L_RTP_F4:
    mov.f32 %fv0, %fa0; mov.f32 %fv1, %fa1; mov.f32 %fv2, %fa2; mov.f32 %fv3, %fa3;
    mov.f32 %fv4, %fa4; mov.f32 %fv5, %fa5; mov.f32 %fv6, %fa6; mov.f32 %fv7, %fa7;
L_RTP_A3:
    add.rn.f32 %fv0, %fv0, %fb0; add.rn.f32 %fv1, %fv1, %fb1; add.rn.f32 %fv2, %fv2, %fb2; add.rn.f32 %fv3, %fv3, %fb3;
    add.rn.f32 %fv4, %fv4, %fb4; add.rn.f32 %fv5, %fv5, %fb5; add.rn.f32 %fv6, %fv6, %fb6; add.rn.f32 %fv7, %fv7, %fb7;
    add.rn.f32 %fv0, %fv0, %fc0; add.rn.f32 %fv1, %fv1, %fc1; add.rn.f32 %fv2, %fv2, %fc2; add.rn.f32 %fv3, %fv3, %fc3;
    add.rn.f32 %fv4, %fv4, %fc4; add.rn.f32 %fv5, %fv5, %fc5; add.rn.f32 %fv6, %fv6, %fc6; add.rn.f32 %fv7, %fv7, %fc7;
    add.rn.f32 %fv0, %fv0, %fd0; add.rn.f32 %fv1, %fv1, %fd1; add.rn.f32 %fv2, %fv2, %fd2; add.rn.f32 %fv3, %fv3, %fd3;
    add.rn.f32 %fv4, %fv4, %fd4; add.rn.f32 %fv5, %fv5, %fd5; add.rn.f32 %fv6, %fv6, %fd6; add.rn.f32 %fv7, %fv7, %fd7;
    add.u64 %rd5, %rd5, %rd12;
    add.u32 %r9, %r9, 4;
    bra L_RTP_SK4;
L_RTP_SK2:
    add.u32 %r12, %r9, 2;
    setp.gt.u32 %p2, %r12, %r2;
    @%p2 bra L_RTP_SK1;
    add.u64 %rd6, %rd5, %rd4;
    ld.global.v4.f32 {%fa0, %fa1, %fa2, %fa3}, [%rd5 +   0]; ld.global.v4.f32 {%fa4, %fa5, %fa6, %fa7}, [%rd5 + 512];
    ld.global.v4.f32 {%fb0, %fb1, %fb2, %fb3}, [%rd6 +   0]; ld.global.v4.f32 {%fb4, %fb5, %fb6, %fb7}, [%rd6 + 512];
    setp.eq.u32 %p3, %r9, 0;
    @%p3 bra L_RTP_F2;
    add.rn.f32 %fv0, %fv0, %fa0; add.rn.f32 %fv1, %fv1, %fa1; add.rn.f32 %fv2, %fv2, %fa2; add.rn.f32 %fv3, %fv3, %fa3;
    add.rn.f32 %fv4, %fv4, %fa4; add.rn.f32 %fv5, %fv5, %fa5; add.rn.f32 %fv6, %fv6, %fa6; add.rn.f32 %fv7, %fv7, %fa7;
    bra L_RTP_A1;
L_RTP_F2:
    mov.f32 %fv0, %fa0; mov.f32 %fv1, %fa1; mov.f32 %fv2, %fa2; mov.f32 %fv3, %fa3;
    mov.f32 %fv4, %fa4; mov.f32 %fv5, %fa5; mov.f32 %fv6, %fa6; mov.f32 %fv7, %fa7;
L_RTP_A1:
    add.rn.f32 %fv0, %fv0, %fb0; add.rn.f32 %fv1, %fv1, %fb1; add.rn.f32 %fv2, %fv2, %fb2; add.rn.f32 %fv3, %fv3, %fb3;
    add.rn.f32 %fv4, %fv4, %fb4; add.rn.f32 %fv5, %fv5, %fb5; add.rn.f32 %fv6, %fv6, %fb6; add.rn.f32 %fv7, %fv7, %fb7;
    add.u64 %rd5, %rd5, %rd10;
    add.u32 %r9, %r9, 2;
L_RTP_SK1:
    setp.ge.u32 %p2, %r9, %r2;
    @%p2 bra L_RTP_SM;
    ld.global.v4.f32 {%fa0, %fa1, %fa2, %fa3}, [%rd5 +   0];
    ld.global.v4.f32 {%fa4, %fa5, %fa6, %fa7}, [%rd5 + 512];
    setp.eq.u32 %p3, %r9, 0;
    @%p3 mov.f32 %fv0, %fa0; @!%p3 add.rn.f32 %fv0, %fv0, %fa0;
    @%p3 mov.f32 %fv1, %fa1; @!%p3 add.rn.f32 %fv1, %fv1, %fa1;
    @%p3 mov.f32 %fv2, %fa2; @!%p3 add.rn.f32 %fv2, %fv2, %fa2;
    @%p3 mov.f32 %fv3, %fa3; @!%p3 add.rn.f32 %fv3, %fv3, %fa3;
    @%p3 mov.f32 %fv4, %fa4; @!%p3 add.rn.f32 %fv4, %fv4, %fa4;
    @%p3 mov.f32 %fv5, %fa5; @!%p3 add.rn.f32 %fv5, %fv5, %fa5;
    @%p3 mov.f32 %fv6, %fa6; @!%p3 add.rn.f32 %fv6, %fv6, %fa6;
    @%p3 mov.f32 %fv7, %fa7; @!%p3 add.rn.f32 %fv7, %fv7, %fa7;
    add.u64 %rd5, %rd5, %rd4;
    add.u32 %r9, %r9, 1;
    bra L_RTP_SK1;

L_RTP_SM:
    max.f32 %f0, %fv0, %fv1; max.f32 %f1, %fv2, %fv3; max.f32 %f0, %f0, %f1;
    max.f32 %f2, %fv4, %fv5; max.f32 %f3, %fv6, %fv7; max.f32 %f2, %f2, %f3;
    max.f32 %f0, %f0, %f2;
    shfl.sync.bfly.b32 %f1, %f0, 16, 0x1f, 0xffffffff; max.f32 %f0, %f0, %f1;
    shfl.sync.bfly.b32 %f1, %f0,  8, 0x1f, 0xffffffff; max.f32 %f0, %f0, %f1;
    shfl.sync.bfly.b32 %f1, %f0,  4, 0x1f, 0xffffffff; max.f32 %f0, %f0, %f1;
    shfl.sync.bfly.b32 %f1, %f0,  2, 0x1f, 0xffffffff; max.f32 %f0, %f0, %f1;
    shfl.sync.bfly.b32 %f1, %f0,  1, 0x1f, 0xffffffff; max.f32 %f0, %f0, %f1;

    sub.rn.f32 %fv0, %fv0, %f0; mul.rn.f32 %fv0, %fv0, 0f3FB8AA3B; ex2.approx.f32 %fv0, %fv0;
    sub.rn.f32 %fv1, %fv1, %f0; mul.rn.f32 %fv1, %fv1, 0f3FB8AA3B; ex2.approx.f32 %fv1, %fv1;
    sub.rn.f32 %fv2, %fv2, %f0; mul.rn.f32 %fv2, %fv2, 0f3FB8AA3B; ex2.approx.f32 %fv2, %fv2;
    sub.rn.f32 %fv3, %fv3, %f0; mul.rn.f32 %fv3, %fv3, 0f3FB8AA3B; ex2.approx.f32 %fv3, %fv3;
    sub.rn.f32 %fv4, %fv4, %f0; mul.rn.f32 %fv4, %fv4, 0f3FB8AA3B; ex2.approx.f32 %fv4, %fv4;
    sub.rn.f32 %fv5, %fv5, %f0; mul.rn.f32 %fv5, %fv5, 0f3FB8AA3B; ex2.approx.f32 %fv5, %fv5;
    sub.rn.f32 %fv6, %fv6, %f0; mul.rn.f32 %fv6, %fv6, 0f3FB8AA3B; ex2.approx.f32 %fv6, %fv6;
    sub.rn.f32 %fv7, %fv7, %f0; mul.rn.f32 %fv7, %fv7, 0f3FB8AA3B; ex2.approx.f32 %fv7, %fv7;

    add.rn.f32 %f1, %fv0, %fv1; add.rn.f32 %f2, %fv2, %fv3; add.rn.f32 %f1, %f1, %f2;
    add.rn.f32 %f3, %fv4, %fv5; add.rn.f32 %f4, %fv6, %fv7; add.rn.f32 %f3, %f3, %f4;
    add.rn.f32 %f1, %f1, %f3;
    shfl.sync.bfly.b32 %f2, %f1, 16, 0x1f, 0xffffffff; add.rn.f32 %f1, %f1, %f2;
    shfl.sync.bfly.b32 %f2, %f1,  8, 0x1f, 0xffffffff; add.rn.f32 %f1, %f1, %f2;
    shfl.sync.bfly.b32 %f2, %f1,  4, 0x1f, 0xffffffff; add.rn.f32 %f1, %f1, %f2;
    shfl.sync.bfly.b32 %f2, %f1,  2, 0x1f, 0xffffffff; add.rn.f32 %f1, %f1, %f2;
    shfl.sync.bfly.b32 %f2, %f1,  1, 0x1f, 0xffffffff; add.rn.f32 %f1, %f1, %f2;

    div.rn.f32 %fv0, %fv0, %f1; div.rn.f32 %fv1, %fv1, %f1;
    div.rn.f32 %fv2, %fv2, %f1; div.rn.f32 %fv3, %fv3, %f1;
    div.rn.f32 %fv4, %fv4, %f1; div.rn.f32 %fv5, %fv5, %f1;
    div.rn.f32 %fv6, %fv6, %f1; div.rn.f32 %fv7, %fv7, %f1;

    mov.f32 %f9, 0.0;
    mov.u32 %r11, 0;
L_RTP_K8:
    setp.ge.u32 %p2, %r11, 8;
    @%p2 bra L_RTP_OUT;
    mov.f32 %f4, %fv0; mov.u32 %r12, %r16;
    setp.gt.f32 %p3, %fv1, %f4; add.u32 %r13, %r16,   1; selp.f32 %f4, %fv1, %f4, %p3; selp.u32 %r12, %r13, %r12, %p3;
    setp.gt.f32 %p3, %fv2, %f4; add.u32 %r13, %r16,   2; selp.f32 %f4, %fv2, %f4, %p3; selp.u32 %r12, %r13, %r12, %p3;
    setp.gt.f32 %p3, %fv3, %f4; add.u32 %r13, %r16,   3; selp.f32 %f4, %fv3, %f4, %p3; selp.u32 %r12, %r13, %r12, %p3;
    setp.gt.f32 %p3, %fv4, %f4; add.u32 %r13, %r16, 128; selp.f32 %f4, %fv4, %f4, %p3; selp.u32 %r12, %r13, %r12, %p3;
    setp.gt.f32 %p3, %fv5, %f4; add.u32 %r13, %r16, 129; selp.f32 %f4, %fv5, %f4, %p3; selp.u32 %r12, %r13, %r12, %p3;
    setp.gt.f32 %p3, %fv6, %f4; add.u32 %r13, %r16, 130; selp.f32 %f4, %fv6, %f4, %p3; selp.u32 %r12, %r13, %r12, %p3;
    setp.gt.f32 %p3, %fv7, %f4; add.u32 %r13, %r16, 131; selp.f32 %f4, %fv7, %f4, %p3; selp.u32 %r12, %r13, %r12, %p3;

    shfl.sync.bfly.b32 %f5, %f4, 16, 0x1f, 0xffffffff; shfl.sync.bfly.b32 %r14, %r12, 16, 0x1f, 0xffffffff;
    setp.gt.f32 %p3, %f5, %f4; setp.eq.f32 %p4, %f5, %f4; setp.lt.u32 %p5, %r14, %r12; and.pred %p4, %p4, %p5; or.pred %p3, %p3, %p4;
    selp.f32 %f4, %f5, %f4, %p3; selp.u32 %r12, %r14, %r12, %p3;
    shfl.sync.bfly.b32 %f5, %f4,  8, 0x1f, 0xffffffff; shfl.sync.bfly.b32 %r14, %r12,  8, 0x1f, 0xffffffff;
    setp.gt.f32 %p3, %f5, %f4; setp.eq.f32 %p4, %f5, %f4; setp.lt.u32 %p5, %r14, %r12; and.pred %p4, %p4, %p5; or.pred %p3, %p3, %p4;
    selp.f32 %f4, %f5, %f4, %p3; selp.u32 %r12, %r14, %r12, %p3;
    shfl.sync.bfly.b32 %f5, %f4,  4, 0x1f, 0xffffffff; shfl.sync.bfly.b32 %r14, %r12,  4, 0x1f, 0xffffffff;
    setp.gt.f32 %p3, %f5, %f4; setp.eq.f32 %p4, %f5, %f4; setp.lt.u32 %p5, %r14, %r12; and.pred %p4, %p4, %p5; or.pred %p3, %p3, %p4;
    selp.f32 %f4, %f5, %f4, %p3; selp.u32 %r12, %r14, %r12, %p3;
    shfl.sync.bfly.b32 %f5, %f4,  2, 0x1f, 0xffffffff; shfl.sync.bfly.b32 %r14, %r12,  2, 0x1f, 0xffffffff;
    setp.gt.f32 %p3, %f5, %f4; setp.eq.f32 %p4, %f5, %f4; setp.lt.u32 %p5, %r14, %r12; and.pred %p4, %p4, %p5; or.pred %p3, %p3, %p4;
    selp.f32 %f4, %f5, %f4, %p3; selp.u32 %r12, %r14, %r12, %p3;
    shfl.sync.bfly.b32 %f5, %f4,  1, 0x1f, 0xffffffff; shfl.sync.bfly.b32 %r14, %r12,  1, 0x1f, 0xffffffff;
    setp.gt.f32 %p3, %f5, %f4; setp.eq.f32 %p4, %f5, %f4; setp.lt.u32 %p5, %r14, %r12; and.pred %p4, %p4, %p5; or.pred %p3, %p3, %p4;
    selp.f32 %f4, %f5, %f4, %p3; selp.u32 %r12, %r14, %r12, %p3;

    mov.f32 %f8, -1.0;
    add.u32 %r13, %r16,   0; setp.eq.u32 %p3, %r13, %r12; selp.f32 %fv0, %f8, %fv0, %p3;
    add.u32 %r13, %r16,   1; setp.eq.u32 %p3, %r13, %r12; selp.f32 %fv1, %f8, %fv1, %p3;
    add.u32 %r13, %r16,   2; setp.eq.u32 %p3, %r13, %r12; selp.f32 %fv2, %f8, %fv2, %p3;
    add.u32 %r13, %r16,   3; setp.eq.u32 %p3, %r13, %r12; selp.f32 %fv3, %f8, %fv3, %p3;
    add.u32 %r13, %r16, 128; setp.eq.u32 %p3, %r13, %r12; selp.f32 %fv4, %f8, %fv4, %p3;
    add.u32 %r13, %r16, 129; setp.eq.u32 %p3, %r13, %r12; selp.f32 %fv5, %f8, %fv5, %p3;
    add.u32 %r13, %r16, 130; setp.eq.u32 %p3, %r13, %r12; selp.f32 %fv6, %f8, %fv6, %p3;
    add.u32 %r13, %r16, 131; setp.eq.u32 %p3, %r13, %r12; selp.f32 %fv7, %f8, %fv7, %p3;

    cvt.u64.u32 %rd6, %r11; shl.b64 %rd6, %rd6, 2;
    mov.u64 %rd7, s_eids; add.u64 %rd7, %rd7, %rd6;
    mov.u64 %rd8, s_wts;  add.u64 %rd8, %rd8, %rd6;
    @%p0 st.shared.u32 [%rd7], %r12;
    @%p0 st.shared.f32 [%rd8], %f4;
    add.rn.f32 %f9, %f9, %f4;
    add.u32 %r11, %r11, 1;
    bra L_RTP_K8;

L_RTP_OUT:
    shfl.sync.idx.b32 %f9, %f9, 0, 0x1f, 0xffffffff;
    bar.warp.sync 0xffffffff;
    // @PDL_LAUNCH
    setp.ge.u32 %p3, %r6, 8;
    @%p3 bra L_RTP_EXIT;
    cvt.u64.u32 %rd6, %r6; shl.b64 %rd6, %rd6, 2;
    mov.u64 %rd7, s_eids; add.u64 %rd7, %rd7, %rd6; ld.shared.u32 %r12, [%rd7];
    mov.u64 %rd8, s_wts;  add.u64 %rd8, %rd8, %rd6; ld.shared.f32 %f6,  [%rd8];
    setp.ne.u32 %p2, %r3, 0;
    @%p2 div.rn.f32 %f6, %f6, %f9;
    shl.b32 %r15, %r7, 3; add.u32 %r15, %r15, %r6;
    cvt.u64.u32 %rd9, %r15; shl.b64 %rd9, %rd9, 2;
    add.u64 %rd7, %rd1, %rd9;
    add.u64 %rd8, %rd2, %rd9;
    st.global.u32 [%rd7], %r12;
    st.global.f32 [%rd8], %f6;
L_RTP_EXIT:
    ret;
}

// ============================================================================
// q4_moe_bucket_scatter_par_f32
//   Cycle 3 32-CTA parallel MoE bucket scatter for M <= 64.
//   Grid=(32, 1, 1), Block=(128, 1, 1): 8 experts/CTA, 16 threads/expert.
//   128 threads load up to 512 pairs in ONE vectorized ld.global.v4 instruction!
//   Each thread scans at most 32 pairs (8x v4 loads), 16-lane warp-segmented
//   prefix sum, deterministic ascending order (0-ULP identical to w8 Phase 2).
//   When p_write_identity != 0 (M >= 32, grid_y=256), also writes cnt[256+e].
// ============================================================================
.visible .entry q4_moe_bucket_scatter_par_f32(
    .param .u64 p_eids,
    .param .u64 p_wts,
    .param .u64 p_bucket_pairs,
    .param .u64 p_bucket_wts,
    .param .u64 p_bucket_cnt,
    .param .u32 p_M,
    .param .u32 p_max_m,
    .param .u32 p_write_identity
)
{
    .shared .align 16 .u32 s_eids[512];
    .shared .align 16 .f32 s_wts[512];

    .reg .pred %p<12>;
    .reg .u32  %r<36>, %re<4>, %rh<4>;
    .reg .u64  %rd<18>;
    .reg .f32  %f<4>;

    ld.param.u64 %rd0, [p_eids];
    ld.param.u64 %rd1, [p_wts];
    ld.param.u64 %rd2, [p_bucket_pairs];
    ld.param.u64 %rd3, [p_bucket_wts];
    ld.param.u64 %rd4, [p_bucket_cnt];
    ld.param.u32 %r0,  [p_M];
    ld.param.u32 %r1,  [p_max_m];
    ld.param.u32 %r2,  [p_write_identity];

    mov.u32 %r4, %tid.x;            // 0..127
    and.b32 %r6, %r4, 31;           // lane in 0..31
    shl.b32 %r16, %r0, 3;           // tot_pairs = M * 8 (<= 512, multiple of 8)
    shl.b32 %r5, %r4, 2;            // tid * 4 (multiple of 4, spans 0..508)

    // @PDL_WAIT
    setp.lt.u32 %p0, %r5, %r16;
    @!%p0 bra L_MBSP_SYNC;
    cvt.u64.u32 %rd5, %r5; shl.b64 %rd5, %rd5, 2;
    add.u64 %rd6, %rd0, %rd5; ld.global.v4.u32 {%re0, %re1, %re2, %re3}, [%rd6];
    add.u64 %rd7, %rd1, %rd5; ld.global.v4.f32 {%f0, %f1, %f2, %f3}, [%rd7];
    mov.u64 %rd8, s_eids; add.u64 %rd8, %rd8, %rd5; st.shared.v4.u32 [%rd8], {%re0, %re1, %re2, %re3};
    mov.u64 %rd9, s_wts;  add.u64 %rd9, %rd9, %rd5; st.shared.v4.f32 [%rd9], {%f0, %f1, %f2, %f3};
L_MBSP_SYNC:
    bar.sync 0;

    mov.u32 %r26, %ctaid.x; shl.b32 %r26, %r26, 3;  // cta * 8
    shr.u32 %r27, %r4, 4; add.u32 %r27, %r26, %r27; // expert e in 0..255
    and.b32 %r28, %r4, 15;                          // sub-thread q in 0..15

    add.u32 %r29, %r0, 15; shr.u32 %r29, %r29, 4; shl.b32 %r29, %r29, 3; // chunk = ceil(M/16)*8
    mul.lo.u32 %r30, %r28, %r29;
    add.u32 %r31, %r30, %r29; min.u32 %r31, %r31, %r16;

    mov.u32 %r17, 0;
    mov.u32 %rh0, 0; mov.u32 %rh1, 0; mov.u32 %rh2, 0; mov.u32 %rh3, 0;
    mov.u32 %r18, %r30;
L_MBSP_SCAN:
    setp.ge.u32 %p1, %r18, %r31;
    @%p1 bra L_MBSP_PREF;
    cvt.u64.u32 %rd12, %r18; shl.b64 %rd12, %rd12, 2;
    mov.u64 %rd13, s_eids; add.u64 %rd13, %rd13, %rd12;
    ld.shared.v4.u32 {%re0, %re1, %re2, %re3}, [%rd13];
    setp.eq.u32 %p2, %re0, %r27;
    setp.eq.u32 %p3, %re1, %r27;
    setp.eq.u32 %p4, %re2, %r27;
    setp.eq.u32 %p5, %re3, %r27;
    or.pred %p6, %p2, %p3; or.pred %p7, %p4, %p5; or.pred %p6, %p6, %p7;
    @!%p6 bra L_MBSP_N4;
    @!%p2 bra L_MBSP_H1;
    setp.eq.u32 %p8, %r17, 0; selp.u32 %rh0, %r18, %rh0, %p8;
    setp.eq.u32 %p8, %r17, 1; selp.u32 %rh1, %r18, %rh1, %p8;
    setp.eq.u32 %p8, %r17, 2; selp.u32 %rh2, %r18, %rh2, %p8;
    setp.eq.u32 %p8, %r17, 3; selp.u32 %rh3, %r18, %rh3, %p8;
    add.u32 %r17, %r17, 1;
L_MBSP_H1:
    @!%p3 bra L_MBSP_H2;
    add.u32 %r19, %r18, 1;
    setp.eq.u32 %p8, %r17, 0; selp.u32 %rh0, %r19, %rh0, %p8;
    setp.eq.u32 %p8, %r17, 1; selp.u32 %rh1, %r19, %rh1, %p8;
    setp.eq.u32 %p8, %r17, 2; selp.u32 %rh2, %r19, %rh2, %p8;
    setp.eq.u32 %p8, %r17, 3; selp.u32 %rh3, %r19, %rh3, %p8;
    add.u32 %r17, %r17, 1;
L_MBSP_H2:
    @!%p4 bra L_MBSP_H3;
    add.u32 %r19, %r18, 2;
    setp.eq.u32 %p8, %r17, 0; selp.u32 %rh0, %r19, %rh0, %p8;
    setp.eq.u32 %p8, %r17, 1; selp.u32 %rh1, %r19, %rh1, %p8;
    setp.eq.u32 %p8, %r17, 2; selp.u32 %rh2, %r19, %rh2, %p8;
    setp.eq.u32 %p8, %r17, 3; selp.u32 %rh3, %r19, %rh3, %p8;
    add.u32 %r17, %r17, 1;
L_MBSP_H3:
    @!%p5 bra L_MBSP_N4;
    add.u32 %r19, %r18, 3;
    setp.eq.u32 %p8, %r17, 0; selp.u32 %rh0, %r19, %rh0, %p8;
    setp.eq.u32 %p8, %r17, 1; selp.u32 %rh1, %r19, %rh1, %p8;
    setp.eq.u32 %p8, %r17, 2; selp.u32 %rh2, %r19, %rh2, %p8;
    setp.eq.u32 %p8, %r17, 3; selp.u32 %rh3, %r19, %rh3, %p8;
    add.u32 %r17, %r17, 1;
L_MBSP_N4:
    add.u32 %r18, %r18, 4;
    bra L_MBSP_SCAN;

L_MBSP_PREF:
    // 16-lane warp-segmented inclusive prefix sum (lanes 0..15 and 16..31)
    mov.u32 %r32, %r17;
    shfl.sync.up.b32 %r33, %r32, 1, 0x1000, 0xffffffff; setp.ge.u32 %p1, %r28, 1; @%p1 add.u32 %r32, %r32, %r33;
    shfl.sync.up.b32 %r33, %r32, 2, 0x1000, 0xffffffff; setp.ge.u32 %p1, %r28, 2; @%p1 add.u32 %r32, %r32, %r33;
    shfl.sync.up.b32 %r33, %r32, 4, 0x1000, 0xffffffff; setp.ge.u32 %p1, %r28, 4; @%p1 add.u32 %r32, %r32, %r33;
    shfl.sync.up.b32 %r33, %r32, 8, 0x1000, 0xffffffff; setp.ge.u32 %p1, %r28, 8; @%p1 add.u32 %r32, %r32, %r33;
    sub.u32 %r34, %r32, %r17;
    or.b32 %r35, %r6, 15;
    shfl.sync.idx.b32 %r35, %r32, %r35, 0x1f, 0xffffffff; // total_cnt for expert e

    setp.eq.u32 %p1, %r17, 0;
    @%p1 bra L_MBSP_CNT;
    mul.wide.u32 %rd9, %r27, %r1; cvt.u64.u32 %rd12, %r34; add.u64 %rd9, %rd9, %rd12; shl.b64 %rd9, %rd9, 2;
    add.u64 %rd10, %rd2, %rd9;
    add.u64 %rd11, %rd3, %rd9;
    setp.gt.u32 %p2, %r17, 4;
    @%p2 bra L_MBSP_SLOW;
    cvt.u64.u32 %rd14, %rh0; shl.b64 %rd14, %rd14, 2; mov.u64 %rd15, s_wts; add.u64 %rd15, %rd15, %rd14; ld.shared.f32 %f0, [%rd15];
    st.global.u32 [%rd10 +  0], %rh0; st.global.f32 [%rd11 +  0], %f0;
    setp.lt.u32 %p3, %r17, 2; @%p3 bra L_MBSP_CNT;
    cvt.u64.u32 %rd14, %rh1; shl.b64 %rd14, %rd14, 2; mov.u64 %rd15, s_wts; add.u64 %rd15, %rd15, %rd14; ld.shared.f32 %f0, [%rd15];
    st.global.u32 [%rd10 +  4], %rh1; st.global.f32 [%rd11 +  4], %f0;
    setp.lt.u32 %p3, %r17, 3; @%p3 bra L_MBSP_CNT;
    cvt.u64.u32 %rd14, %rh2; shl.b64 %rd14, %rd14, 2; mov.u64 %rd15, s_wts; add.u64 %rd15, %rd15, %rd14; ld.shared.f32 %f0, [%rd15];
    st.global.u32 [%rd10 +  8], %rh2; st.global.f32 [%rd11 +  8], %f0;
    setp.lt.u32 %p3, %r17, 4; @%p3 bra L_MBSP_CNT;
    cvt.u64.u32 %rd14, %rh3; shl.b64 %rd14, %rd14, 2; mov.u64 %rd15, s_wts; add.u64 %rd15, %rd15, %rd14; ld.shared.f32 %f0, [%rd15];
    st.global.u32 [%rd10 + 12], %rh3; st.global.f32 [%rd11 + 12], %f0;
    bra L_MBSP_CNT;

L_MBSP_SLOW:
    mov.u32 %r18, %r30;
L_MBSP_SL:
    setp.ge.u32 %p2, %r18, %r31;
    @%p2 bra L_MBSP_CNT;
    cvt.u64.u32 %rd12, %r18; shl.b64 %rd12, %rd12, 2;
    mov.u64 %rd13, s_eids; add.u64 %rd13, %rd13, %rd12; ld.shared.u32 %re0, [%rd13];
    setp.ne.u32 %p3, %re0, %r27;
    @%p3 bra L_MBSP_SN;
    mov.u64 %rd14, s_wts; add.u64 %rd14, %rd14, %rd12; ld.shared.f32 %f0, [%rd14];
    st.global.u32 [%rd10], %r18; st.global.f32 [%rd11], %f0;
    add.u64 %rd10, %rd10, 4; add.u64 %rd11, %rd11, 4;
L_MBSP_SN:
    add.u32 %r18, %r18, 1;
    bra L_MBSP_SL;

L_MBSP_CNT:
    // @PDL_LAUNCH
    setp.ne.u32 %p1, %r28, 0;
    @%p1 bra L_MBSP_EXIT;
    cvt.u64.u32 %rd15, %r27; shl.b64 %rd15, %rd15, 2;
    add.u64 %rd16, %rd4, %rd15;
    st.global.u32 [%rd16], %r35;
    setp.eq.u32 %p2, %r2, 0;
    @%p2 bra L_MBSP_EXIT;
    mov.u32 %r20, 0xffffffff;
    setp.gt.u32 %p3, %r35, 0;
    selp.u32 %r20, %r27, %r20, %p3;
    add.u64 %rd16, %rd16, 1024;
    st.global.u32 [%rd16], %r20;
L_MBSP_EXIT:
    ret;
}

// ============================================================================
// q4_moe_bucket_compact_cnt_f32
//   Cycle 3 1-CTA active-expert list compaction from cnt[0..255] -> cnt[256..511].
//   Grid=(1, 1, 1), Block=(256, 1, 1). Used for 9 <= M < 32 where grid_y < 256.
// ============================================================================
.visible .entry q4_moe_bucket_compact_cnt_f32(
    .param .u64 p_bucket_cnt
)
{
    .shared .align 16 .u32 s_act[256];
    .shared .align 16 .u32 s_wcnt[8];

    .reg .pred %p<4>;
    .reg .u32  %r<16>;
    .reg .u64  %rd<8>;

    ld.param.u64 %rd0, [p_bucket_cnt];
    mov.u32 %r0, %tid.x;           // 0..255
    shr.u32 %r1, %r0, 5;           // warp 0..7
    and.b32 %r2, %r0, 31;          // lane 0..31
    setp.eq.u32 %p0, %r2, 0;

    cvt.u64.u32 %rd1, %r0; shl.b64 %rd1, %rd1, 2;
    mov.u64 %rd2, s_act; add.u64 %rd3, %rd2, %rd1;
    mov.u32 %r3, 0xffffffff;
    st.shared.u32 [%rd3], %r3;

    // @PDL_WAIT
    add.u64 %rd4, %rd0, %rd1;
    ld.global.u32 %r4, [%rd4];
    setp.gt.u32 %p1, %r4, 0;
    vote.sync.ballot.b32 %r5, %p1, 0xffffffff;
    popc.b32 %r6, %r5;
    mov.u32 %r7, 1; shl.b32 %r7, %r7, %r2; sub.u32 %r7, %r7, 1;
    and.b32 %r7, %r5, %r7;
    popc.b32 %r7, %r7;
    mov.u64 %rd5, s_wcnt; cvt.u64.u32 %rd6, %r1; shl.b64 %rd6, %rd6, 2; add.u64 %rd5, %rd5, %rd6;
    @%p0 st.shared.u32 [%rd5], %r6;
    bar.sync 0;

    mov.u32 %r8, 0;
    mov.u32 %r9, 0;
L_MBCC_WS:
    setp.ge.u32 %p2, %r9, %r1;
    @%p2 bra L_MBCC_WSD;
    mov.u64 %rd5, s_wcnt; cvt.u64.u32 %rd6, %r9; shl.b64 %rd6, %rd6, 2; add.u64 %rd5, %rd5, %rd6;
    ld.shared.u32 %r10, [%rd5];
    add.u32 %r8, %r8, %r10;
    add.u32 %r9, %r9, 1;
    bra L_MBCC_WS;
L_MBCC_WSD:
    add.u32 %r8, %r8, %r7;
    @!%p1 bra L_MBCC_OUT;
    cvt.u64.u32 %rd6, %r8; shl.b64 %rd6, %rd6, 2; add.u64 %rd6, %rd2, %rd6;
    st.shared.u32 [%rd6], %r0;
L_MBCC_OUT:
    bar.sync 0;
    // @PDL_LAUNCH
    ld.shared.u32 %r11, [%rd3];
    add.u64 %rd4, %rd0, 1024; add.u64 %rd4, %rd4, %rd1;
    st.global.u32 [%rd4], %r11;
    ret;
}

// ============================================================================
// q38_gdn_step_batched_pdl_bf16s
//   Cycle 3 vectorized 2-column (128B-coalesced ld/st.global.b32) BF16-state GDN
//   batched decode kernel. Grid=(nv, 2, B), Block=(128, 1, 1).
//   Each lane owns 2 adjacent v-columns (j0, j1) x 32 k-rows -> full 128B cache
//   lines per load/store, 2x fewer CTAs, 2x fewer s_k/s_q shared loads, and
//   0-ULP bit-identical to q38_gdn_step_batched_pdl_bf16s and q4_gdn_step_bf16s!
// ============================================================================
.visible .entry q38_gdn_step_batched_pdl_bf16s(
    .param .u64 p_qkv,
    .param .u64 p_a,
    .param .u64 p_b,
    .param .u64 p_w0,
    .param .u64 p_w1,
    .param .u64 p_states_base,
    .param .u64 p_out,
    .param .u64 p_slot_ids,
    .param .u32 p_nk,
    .param .u32 p_nv,
    .param .u64 p_slot_stride_bytes
)
{
    .shared .align 16 .f32 s_q[128];
    .shared .align 16 .f32 s_k[128];
    .shared .align 16 .f32 s_v[64];
    .shared .align 16 .f32 s_red[256];
    .shared .align 16 .f32 s_red2[256];
    .shared .align 16 .f32 s_wsum[8];
    .shared .align 16 .f32 s_meta[4];

    .reg .pred %p<6>;
    .reg .b32  %pk<2>;
    .reg .u32  %r<30>;
    .reg .u64  %rd<22>;
    .reg .f32  %f<20>;
    .reg .f32  %fa<32>, %fb<32>;

    ld.param.u64 %rd0,  [p_qkv];
    ld.param.u64 %rd1,  [p_a];
    ld.param.u64 %rd2,  [p_b];
    ld.param.u64 %rd3,  [p_w0];
    ld.param.u64 %rd4,  [p_w1];
    ld.param.u64 %rd5,  [p_states_base];
    ld.param.u64 %rd6,  [p_out];
    ld.param.u64 %rd18, [p_slot_ids];
    ld.param.u32 %r20,  [p_nk];
    ld.param.u32 %r21,  [p_nv];
    ld.param.u64 %rd19, [p_slot_stride_bytes];

    mov.u32 %r1,  %ctaid.x;        // vh in 0..nv-1
    mov.u32 %r2,  %ctaid.y;        // v_tile in 0..1 (64 cols each)
    mov.u32 %r13, %ctaid.z;        // bi in 0..B-1
    mov.u32 %r4,  %tid.x;          // 0..127
    shr.u32 %r5,  %r4, 5;          // warp 0..3
    and.b32 %r6,  %r4, 31;         // lane 0..31
    shl.b32 %r28, %r6, 1;          // lane * 2 in 0..62
    shl.b32 %r7,  %r2, 6;
    add.u32 %r7,  %r7, %r28;       // j0 = v_tile*64 + lane*2 (even!)
    shl.b32 %r8,  %r5, 5;          // r0 = warp * 32
    div.u32 %r22, %r21, %r20;      // ratio = nv / nk
    div.u32 %r3,  %r1, %r22;       // kh = vh / ratio
    shl.b32 %r22, %r20, 7;         // q_dim = nk * 128
    shl.b32 %r23, %r21, 7;         // v_dim = nv * 128
    shl.b32 %r24, %r22, 1;
    add.u32 %r24, %r24, %r23;      // qkv_dim = 2*q_dim + v_dim

    // Preload immutable A_log[vh] and dt_bias[vh] BEFORE PDL wait
    cvt.u64.u32 %rd7, %r1; shl.b64 %rd7, %rd7, 1;
    add.u64 %rd8, %rd3, %rd7; ld.global.nc.u16 %r9, [%rd8]; shl.b32 %r9, %r9, 16; mov.b32 %f12, %r9;
    mul.rn.f32 %f12, %f12, 0f3FB8AA3B; ex2.approx.f32 %f12, %f12; neg.f32 %f12, %f12;
    add.u64 %rd8, %rd4, %rd7; ld.global.nc.u16 %r9, [%rd8]; shl.b32 %r9, %r9, 16; mov.b32 %f13, %r9;

    setp.eq.u32 %p1, %r6, 0;
    setp.eq.u32 %p2, %r5, 0;

    // @PDL_WAIT
    cvt.u64.u32 %rd20, %r13; shl.b64 %rd20, %rd20, 2; add.u64 %rd20, %rd18, %rd20;
    ld.global.u32 %r19, [%rd20];
    mul.wide.u32 %rd20, %r19, 1;
    mul.lo.u64 %rd20, %rd20, %rd19;
    add.u64 %rd21, %rd5, %rd20;

    // BF16 state base for (vh, r0, j0): row stride = 256 bytes, 4B-aligned b32 loads (128B/warp!)
    shl.b32 %r9, %r1, 14;
    shl.b32 %r10, %r8, 7;
    add.u32 %r9, %r9, %r10;
    add.u32 %r9, %r9, %r7;
    cvt.u64.u32 %rd9, %r9; shl.b64 %rd9, %rd9, 1; add.u64 %rd9, %rd21, %rd9;

    // Issue all 32 coalesced 128B-per-warp b32 loads (64 BF16 state elements per thread!)
    ld.global.b32 %pk0, [%rd9 +    0]; shl.b32 %pk1, %pk0, 16; mov.b32 %fa0,  %pk1; and.b32 %pk1, %pk0, 0xFFFF0000; mov.b32 %fb0,  %pk1;
    ld.global.b32 %pk0, [%rd9 +  256]; shl.b32 %pk1, %pk0, 16; mov.b32 %fa1,  %pk1; and.b32 %pk1, %pk0, 0xFFFF0000; mov.b32 %fb1,  %pk1;
    ld.global.b32 %pk0, [%rd9 +  512]; shl.b32 %pk1, %pk0, 16; mov.b32 %fa2,  %pk1; and.b32 %pk1, %pk0, 0xFFFF0000; mov.b32 %fb2,  %pk1;
    ld.global.b32 %pk0, [%rd9 +  768]; shl.b32 %pk1, %pk0, 16; mov.b32 %fa3,  %pk1; and.b32 %pk1, %pk0, 0xFFFF0000; mov.b32 %fb3,  %pk1;
    ld.global.b32 %pk0, [%rd9 + 1024]; shl.b32 %pk1, %pk0, 16; mov.b32 %fa4,  %pk1; and.b32 %pk1, %pk0, 0xFFFF0000; mov.b32 %fb4,  %pk1;
    ld.global.b32 %pk0, [%rd9 + 1280]; shl.b32 %pk1, %pk0, 16; mov.b32 %fa5,  %pk1; and.b32 %pk1, %pk0, 0xFFFF0000; mov.b32 %fb5,  %pk1;
    ld.global.b32 %pk0, [%rd9 + 1536]; shl.b32 %pk1, %pk0, 16; mov.b32 %fa6,  %pk1; and.b32 %pk1, %pk0, 0xFFFF0000; mov.b32 %fb6,  %pk1;
    ld.global.b32 %pk0, [%rd9 + 1792]; shl.b32 %pk1, %pk0, 16; mov.b32 %fa7,  %pk1; and.b32 %pk1, %pk0, 0xFFFF0000; mov.b32 %fb7,  %pk1;
    ld.global.b32 %pk0, [%rd9 + 2048]; shl.b32 %pk1, %pk0, 16; mov.b32 %fa8,  %pk1; and.b32 %pk1, %pk0, 0xFFFF0000; mov.b32 %fb8,  %pk1;
    ld.global.b32 %pk0, [%rd9 + 2304]; shl.b32 %pk1, %pk0, 16; mov.b32 %fa9,  %pk1; and.b32 %pk1, %pk0, 0xFFFF0000; mov.b32 %fb9,  %pk1;
    ld.global.b32 %pk0, [%rd9 + 2560]; shl.b32 %pk1, %pk0, 16; mov.b32 %fa10, %pk1; and.b32 %pk1, %pk0, 0xFFFF0000; mov.b32 %fb10, %pk1;
    ld.global.b32 %pk0, [%rd9 + 2816]; shl.b32 %pk1, %pk0, 16; mov.b32 %fa11, %pk1; and.b32 %pk1, %pk0, 0xFFFF0000; mov.b32 %fb11, %pk1;
    ld.global.b32 %pk0, [%rd9 + 3072]; shl.b32 %pk1, %pk0, 16; mov.b32 %fa12, %pk1; and.b32 %pk1, %pk0, 0xFFFF0000; mov.b32 %fb12, %pk1;
    ld.global.b32 %pk0, [%rd9 + 3328]; shl.b32 %pk1, %pk0, 16; mov.b32 %fa13, %pk1; and.b32 %pk1, %pk0, 0xFFFF0000; mov.b32 %fb13, %pk1;
    ld.global.b32 %pk0, [%rd9 + 3584]; shl.b32 %pk1, %pk0, 16; mov.b32 %fa14, %pk1; and.b32 %pk1, %pk0, 0xFFFF0000; mov.b32 %fb14, %pk1;
    ld.global.b32 %pk0, [%rd9 + 3840]; shl.b32 %pk1, %pk0, 16; mov.b32 %fa15, %pk1; and.b32 %pk1, %pk0, 0xFFFF0000; mov.b32 %fb15, %pk1;
    ld.global.b32 %pk0, [%rd9 + 4096]; shl.b32 %pk1, %pk0, 16; mov.b32 %fa16, %pk1; and.b32 %pk1, %pk0, 0xFFFF0000; mov.b32 %fb16, %pk1;
    ld.global.b32 %pk0, [%rd9 + 4352]; shl.b32 %pk1, %pk0, 16; mov.b32 %fa17, %pk1; and.b32 %pk1, %pk0, 0xFFFF0000; mov.b32 %fb17, %pk1;
    ld.global.b32 %pk0, [%rd9 + 4608]; shl.b32 %pk1, %pk0, 16; mov.b32 %fa18, %pk1; and.b32 %pk1, %pk0, 0xFFFF0000; mov.b32 %fb18, %pk1;
    ld.global.b32 %pk0, [%rd9 + 4864]; shl.b32 %pk1, %pk0, 16; mov.b32 %fa19, %pk1; and.b32 %pk1, %pk0, 0xFFFF0000; mov.b32 %fb19, %pk1;
    ld.global.b32 %pk0, [%rd9 + 5120]; shl.b32 %pk1, %pk0, 16; mov.b32 %fa20, %pk1; and.b32 %pk1, %pk0, 0xFFFF0000; mov.b32 %fb20, %pk1;
    ld.global.b32 %pk0, [%rd9 + 5376]; shl.b32 %pk1, %pk0, 16; mov.b32 %fa21, %pk1; and.b32 %pk1, %pk0, 0xFFFF0000; mov.b32 %fb21, %pk1;
    ld.global.b32 %pk0, [%rd9 + 5632]; shl.b32 %pk1, %pk0, 16; mov.b32 %fa22, %pk1; and.b32 %pk1, %pk0, 0xFFFF0000; mov.b32 %fb22, %pk1;
    ld.global.b32 %pk0, [%rd9 + 5888]; shl.b32 %pk1, %pk0, 16; mov.b32 %fa23, %pk1; and.b32 %pk1, %pk0, 0xFFFF0000; mov.b32 %fb23, %pk1;
    ld.global.b32 %pk0, [%rd9 + 6144]; shl.b32 %pk1, %pk0, 16; mov.b32 %fa24, %pk1; and.b32 %pk1, %pk0, 0xFFFF0000; mov.b32 %fb24, %pk1;
    ld.global.b32 %pk0, [%rd9 + 6400]; shl.b32 %pk1, %pk0, 16; mov.b32 %fa25, %pk1; and.b32 %pk1, %pk0, 0xFFFF0000; mov.b32 %fb25, %pk1;
    ld.global.b32 %pk0, [%rd9 + 6656]; shl.b32 %pk1, %pk0, 16; mov.b32 %fa26, %pk1; and.b32 %pk1, %pk0, 0xFFFF0000; mov.b32 %fb26, %pk1;
    ld.global.b32 %pk0, [%rd9 + 6912]; shl.b32 %pk1, %pk0, 16; mov.b32 %fa27, %pk1; and.b32 %pk1, %pk0, 0xFFFF0000; mov.b32 %fb27, %pk1;
    ld.global.b32 %pk0, [%rd9 + 7168]; shl.b32 %pk1, %pk0, 16; mov.b32 %fa28, %pk1; and.b32 %pk1, %pk0, 0xFFFF0000; mov.b32 %fb28, %pk1;
    ld.global.b32 %pk0, [%rd9 + 7424]; shl.b32 %pk1, %pk0, 16; mov.b32 %fa29, %pk1; and.b32 %pk1, %pk0, 0xFFFF0000; mov.b32 %fb29, %pk1;
    ld.global.b32 %pk0, [%rd9 + 7680]; shl.b32 %pk1, %pk0, 16; mov.b32 %fa30, %pk1; and.b32 %pk1, %pk0, 0xFFFF0000; mov.b32 %fb30, %pk1;
    ld.global.b32 %pk0, [%rd9 + 7936]; shl.b32 %pk1, %pk0, 16; mov.b32 %fa31, %pk1; and.b32 %pk1, %pk0, 0xFFFF0000; mov.b32 %fb31, %pk1;

    mul.lo.u32 %r14, %r13, %r24;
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

    // Load 64 V values into s_v[0..63] using threads 0..63 (warps 0..1)
    setp.lt.u32 %p4, %r4, 64;
    @!%p4 bra L_GBV2_META;
    shl.b32 %r25, %r22, 1; add.u32 %r16, %r14, %r25;
    shl.b32 %r17, %r1, 7; add.u32 %r16, %r16, %r17;
    shl.b32 %r29, %r2, 6; add.u32 %r16, %r16, %r29;
    add.u32 %r16, %r16, %r4;
    cvt.u64.u32 %rd13, %r16; shl.b64 %rd13, %rd13, 2; add.u64 %rd13, %rd0, %rd13;
    ld.global.f32 %f6, [%rd13];
    mov.u64 %rd14, s_v; cvt.u64.u32 %rd15, %r4; shl.b64 %rd15, %rd15, 2; add.u64 %rd14, %rd14, %rd15;
    st.shared.f32 [%rd14], %f6;

L_GBV2_META:
    setp.ne.u32 %p3, %r4, 0;
    @%p3 bra L_GBV2_SYNC1;
    mul.lo.u32 %r18, %r13, %r21; add.u32 %r18, %r18, %r1;
    cvt.u64.u32 %rd13, %r18; shl.b64 %rd13, %rd13, 2;
    add.u64 %rd14, %rd1, %rd13; ld.global.f32 %f6, [%rd14];
    add.u64 %rd14, %rd2, %rd13; ld.global.f32 %f7, [%rd14];
    mul.rn.f32 %f8, %f7, 0fBFB8AA3B; ex2.approx.f32 %f8, %f8; add.rn.f32 %f8, %f8, 1.0; rcp.approx.f32 %f8, %f8;
    add.rn.f32 %f9, %f6, %f13;
    setp.gt.f32 %p4, %f9, 20.0;
    @%p4 bra L_GBV2_SP_DONE;
    mul.rn.f32 %f10, %f9, 0f3FB8AA3B; ex2.approx.f32 %f10, %f10; add.rn.f32 %f10, %f10, 1.0;
    lg2.approx.f32 %f10, %f10; mul.rn.f32 %f9, %f10, 0f3F317218;
L_GBV2_SP_DONE:
    mul.rn.f32 %f9, %f12, %f9; mul.rn.f32 %f9, %f9, 0f3FB8AA3B; ex2.approx.f32 %f9, %f9;
    st.shared.f32 [s_meta],     %f9;
    st.shared.f32 [s_meta + 4], %f8;

L_GBV2_SYNC1:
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
    bar.sync 0;

    // Pass 1: decay S and compute pred = S^T @ k for BOTH columns j0 (%f0) and j1 (%f16)
    mov.u64 %rd11, s_k; cvt.u64.u32 %rd12, %r8; shl.b64 %rd12, %rd12, 2; add.u64 %rd11, %rd11, %rd12;
    mov.f32 %f0,  0.0;
    mov.f32 %f16, 0.0;
    mul.rn.f32 %fa0,  %fa0,  %f14; mul.rn.f32 %fb0,  %fb0,  %f14; ld.shared.f32 %f1, [%rd11 +   0]; fma.rn.f32 %f0, %fa0,  %f1, %f0; fma.rn.f32 %f16, %fb0,  %f1, %f16;
    mul.rn.f32 %fa1,  %fa1,  %f14; mul.rn.f32 %fb1,  %fb1,  %f14; ld.shared.f32 %f1, [%rd11 +   4]; fma.rn.f32 %f0, %fa1,  %f1, %f0; fma.rn.f32 %f16, %fb1,  %f1, %f16;
    mul.rn.f32 %fa2,  %fa2,  %f14; mul.rn.f32 %fb2,  %fb2,  %f14; ld.shared.f32 %f1, [%rd11 +   8]; fma.rn.f32 %f0, %fa2,  %f1, %f0; fma.rn.f32 %f16, %fb2,  %f1, %f16;
    mul.rn.f32 %fa3,  %fa3,  %f14; mul.rn.f32 %fb3,  %fb3,  %f14; ld.shared.f32 %f1, [%rd11 +  12]; fma.rn.f32 %f0, %fa3,  %f1, %f0; fma.rn.f32 %f16, %fb3,  %f1, %f16;
    mul.rn.f32 %fa4,  %fa4,  %f14; mul.rn.f32 %fb4,  %fb4,  %f14; ld.shared.f32 %f1, [%rd11 +  16]; fma.rn.f32 %f0, %fa4,  %f1, %f0; fma.rn.f32 %f16, %fb4,  %f1, %f16;
    mul.rn.f32 %fa5,  %fa5,  %f14; mul.rn.f32 %fb5,  %fb5,  %f14; ld.shared.f32 %f1, [%rd11 +  20]; fma.rn.f32 %f0, %fa5,  %f1, %f0; fma.rn.f32 %f16, %fb5,  %f1, %f16;
    mul.rn.f32 %fa6,  %fa6,  %f14; mul.rn.f32 %fb6,  %fb6,  %f14; ld.shared.f32 %f1, [%rd11 +  24]; fma.rn.f32 %f0, %fa6,  %f1, %f0; fma.rn.f32 %f16, %fb6,  %f1, %f16;
    mul.rn.f32 %fa7,  %fa7,  %f14; mul.rn.f32 %fb7,  %fb7,  %f14; ld.shared.f32 %f1, [%rd11 +  28]; fma.rn.f32 %f0, %fa7,  %f1, %f0; fma.rn.f32 %f16, %fb7,  %f1, %f16;
    mul.rn.f32 %fa8,  %fa8,  %f14; mul.rn.f32 %fb8,  %fb8,  %f14; ld.shared.f32 %f1, [%rd11 +  32]; fma.rn.f32 %f0, %fa8,  %f1, %f0; fma.rn.f32 %f16, %fb8,  %f1, %f16;
    mul.rn.f32 %fa9,  %fa9,  %f14; mul.rn.f32 %fb9,  %fb9,  %f14; ld.shared.f32 %f1, [%rd11 +  36]; fma.rn.f32 %f0, %fa9,  %f1, %f0; fma.rn.f32 %f16, %fb9,  %f1, %f16;
    mul.rn.f32 %fa10, %fa10, %f14; mul.rn.f32 %fb10, %fb10, %f14; ld.shared.f32 %f1, [%rd11 +  40]; fma.rn.f32 %f0, %fa10, %f1, %f0; fma.rn.f32 %f16, %fb10, %f1, %f16;
    mul.rn.f32 %fa11, %fa11, %f14; mul.rn.f32 %fb11, %fb11, %f14; ld.shared.f32 %f1, [%rd11 +  44]; fma.rn.f32 %f0, %fa11, %f1, %f0; fma.rn.f32 %f16, %fb11, %f1, %f16;
    mul.rn.f32 %fa12, %fa12, %f14; mul.rn.f32 %fb12, %fb12, %f14; ld.shared.f32 %f1, [%rd11 +  48]; fma.rn.f32 %f0, %fa12, %f1, %f0; fma.rn.f32 %f16, %fb12, %f1, %f16;
    mul.rn.f32 %fa13, %fa13, %f14; mul.rn.f32 %fb13, %fb13, %f14; ld.shared.f32 %f1, [%rd11 +  52]; fma.rn.f32 %f0, %fa13, %f1, %f0; fma.rn.f32 %f16, %fb13, %f1, %f16;
    mul.rn.f32 %fa14, %fa14, %f14; mul.rn.f32 %fb14, %fb14, %f14; ld.shared.f32 %f1, [%rd11 +  56]; fma.rn.f32 %f0, %fa14, %f1, %f0; fma.rn.f32 %f16, %fb14, %f1, %f16;
    mul.rn.f32 %fa15, %fa15, %f14; mul.rn.f32 %fb15, %fb15, %f14; ld.shared.f32 %f1, [%rd11 +  60]; fma.rn.f32 %f0, %fa15, %f1, %f0; fma.rn.f32 %f16, %fb15, %f1, %f16;
    mul.rn.f32 %fa16, %fa16, %f14; mul.rn.f32 %fb16, %fb16, %f14; ld.shared.f32 %f1, [%rd11 +  64]; fma.rn.f32 %f0, %fa16, %f1, %f0; fma.rn.f32 %f16, %fb16, %f1, %f16;
    mul.rn.f32 %fa17, %fa17, %f14; mul.rn.f32 %fb17, %fb17, %f14; ld.shared.f32 %f1, [%rd11 +  68]; fma.rn.f32 %f0, %fa17, %f1, %f0; fma.rn.f32 %f16, %fb17, %f1, %f16;
    mul.rn.f32 %fa18, %fa18, %f14; mul.rn.f32 %fb18, %fb18, %f14; ld.shared.f32 %f1, [%rd11 +  72]; fma.rn.f32 %f0, %fa18, %f1, %f0; fma.rn.f32 %f16, %fb18, %f1, %f16;
    mul.rn.f32 %fa19, %fa19, %f14; mul.rn.f32 %fb19, %fb19, %f14; ld.shared.f32 %f1, [%rd11 +  76]; fma.rn.f32 %f0, %fa19, %f1, %f0; fma.rn.f32 %f16, %fb19, %f1, %f16;
    mul.rn.f32 %fa20, %fa20, %f14; mul.rn.f32 %fb20, %fb20, %f14; ld.shared.f32 %f1, [%rd11 +  80]; fma.rn.f32 %f0, %fa20, %f1, %f0; fma.rn.f32 %f16, %fb20, %f1, %f16;
    mul.rn.f32 %fa21, %fa21, %f14; mul.rn.f32 %fb21, %fb21, %f14; ld.shared.f32 %f1, [%rd11 +  84]; fma.rn.f32 %f0, %fa21, %f1, %f0; fma.rn.f32 %f16, %fb21, %f1, %f16;
    mul.rn.f32 %fa22, %fa22, %f14; mul.rn.f32 %fb22, %fb22, %f14; ld.shared.f32 %f1, [%rd11 +  88]; fma.rn.f32 %f0, %fa22, %f1, %f0; fma.rn.f32 %f16, %fb22, %f1, %f16;
    mul.rn.f32 %fa23, %fa23, %f14; mul.rn.f32 %fb23, %fb23, %f14; ld.shared.f32 %f1, [%rd11 +  92]; fma.rn.f32 %f0, %fa23, %f1, %f0; fma.rn.f32 %f16, %fb23, %f1, %f16;
    mul.rn.f32 %fa24, %fa24, %f14; mul.rn.f32 %fb24, %fb24, %f14; ld.shared.f32 %f1, [%rd11 +  96]; fma.rn.f32 %f0, %fa24, %f1, %f0; fma.rn.f32 %f16, %fb24, %f1, %f16;
    mul.rn.f32 %fa25, %fa25, %f14; mul.rn.f32 %fb25, %fb25, %f14; ld.shared.f32 %f1, [%rd11 + 100]; fma.rn.f32 %f0, %fa25, %f1, %f0; fma.rn.f32 %f16, %fb25, %f1, %f16;
    mul.rn.f32 %fa26, %fa26, %f14; mul.rn.f32 %fb26, %fb26, %f14; ld.shared.f32 %f1, [%rd11 + 104]; fma.rn.f32 %f0, %fa26, %f1, %f0; fma.rn.f32 %f16, %fb26, %f1, %f16;
    mul.rn.f32 %fa27, %fa27, %f14; mul.rn.f32 %fb27, %fb27, %f14; ld.shared.f32 %f1, [%rd11 + 108]; fma.rn.f32 %f0, %fa27, %f1, %f0; fma.rn.f32 %f16, %fb27, %f1, %f16;
    mul.rn.f32 %fa28, %fa28, %f14; mul.rn.f32 %fb28, %fb28, %f14; ld.shared.f32 %f1, [%rd11 + 112]; fma.rn.f32 %f0, %fa28, %f1, %f0; fma.rn.f32 %f16, %fb28, %f1, %f16;
    mul.rn.f32 %fa29, %fa29, %f14; mul.rn.f32 %fb29, %fb29, %f14; ld.shared.f32 %f1, [%rd11 + 116]; fma.rn.f32 %f0, %fa29, %f1, %f0; fma.rn.f32 %f16, %fb29, %f1, %f16;
    mul.rn.f32 %fa30, %fa30, %f14; mul.rn.f32 %fb30, %fb30, %f14; ld.shared.f32 %f1, [%rd11 + 120]; fma.rn.f32 %f0, %fa30, %f1, %f0; fma.rn.f32 %f16, %fb30, %f1, %f16;
    mul.rn.f32 %fa31, %fa31, %f14; mul.rn.f32 %fb31, %fb31, %f14; ld.shared.f32 %f1, [%rd11 + 124]; fma.rn.f32 %f0, %fa31, %f1, %f0; fma.rn.f32 %f16, %fb31, %f1, %f16;

    // Reduce 4 warps in EXACT (w0+w1)+(w2+w3) order for both j0 and j1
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
    sub.rn.f32 %f6, %f6, %f2; mul.rn.f32 %f6, %f6, %f15; // delta0
    sub.rn.f32 %f7, %f7, %f3; mul.rn.f32 %f7, %f7, %f15; // delta1

    // Pass 2: rank-1 delta update + output dot with Q for both j0 (%f0) and j1 (%f16)
    mov.u64 %rd14, s_q; cvt.u64.u32 %rd15, %r8; shl.b64 %rd15, %rd15, 2; add.u64 %rd14, %rd14, %rd15;
    mov.f32 %f0,  0.0;
    mov.f32 %f16, 0.0;
    ld.shared.f32 %f1, [%rd11 +   0]; ld.shared.f32 %f2, [%rd14 +   0]; fma.rn.f32 %fa0,  %f1, %f6, %fa0;  fma.rn.f32 %f0, %fa0,  %f2, %f0; fma.rn.f32 %fb0,  %f1, %f7, %fb0;  fma.rn.f32 %f16, %fb0,  %f2, %f16;
    ld.shared.f32 %f1, [%rd11 +   4]; ld.shared.f32 %f2, [%rd14 +   4]; fma.rn.f32 %fa1,  %f1, %f6, %fa1;  fma.rn.f32 %f0, %fa1,  %f2, %f0; fma.rn.f32 %fb1,  %f1, %f7, %fb1;  fma.rn.f32 %f16, %fb1,  %f2, %f16;
    ld.shared.f32 %f1, [%rd11 +   8]; ld.shared.f32 %f2, [%rd14 +   8]; fma.rn.f32 %fa2,  %f1, %f6, %fa2;  fma.rn.f32 %f0, %fa2,  %f2, %f0; fma.rn.f32 %fb2,  %f1, %f7, %fb2;  fma.rn.f32 %f16, %fb2,  %f2, %f16;
    ld.shared.f32 %f1, [%rd11 +  12]; ld.shared.f32 %f2, [%rd14 +  12]; fma.rn.f32 %fa3,  %f1, %f6, %fa3;  fma.rn.f32 %f0, %fa3,  %f2, %f0; fma.rn.f32 %fb3,  %f1, %f7, %fb3;  fma.rn.f32 %f16, %fb3,  %f2, %f16;
    ld.shared.f32 %f1, [%rd11 +  16]; ld.shared.f32 %f2, [%rd14 +  16]; fma.rn.f32 %fa4,  %f1, %f6, %fa4;  fma.rn.f32 %f0, %fa4,  %f2, %f0; fma.rn.f32 %fb4,  %f1, %f7, %fb4;  fma.rn.f32 %f16, %fb4,  %f2, %f16;
    ld.shared.f32 %f1, [%rd11 +  20]; ld.shared.f32 %f2, [%rd14 +  20]; fma.rn.f32 %fa5,  %f1, %f6, %fa5;  fma.rn.f32 %f0, %fa5,  %f2, %f0; fma.rn.f32 %fb5,  %f1, %f7, %fb5;  fma.rn.f32 %f16, %fb5,  %f2, %f16;
    ld.shared.f32 %f1, [%rd11 +  24]; ld.shared.f32 %f2, [%rd14 +  24]; fma.rn.f32 %fa6,  %f1, %f6, %fa6;  fma.rn.f32 %f0, %fa6,  %f2, %f0; fma.rn.f32 %fb6,  %f1, %f7, %fb6;  fma.rn.f32 %f16, %fb6,  %f2, %f16;
    ld.shared.f32 %f1, [%rd11 +  28]; ld.shared.f32 %f2, [%rd14 +  28]; fma.rn.f32 %fa7,  %f1, %f6, %fa7;  fma.rn.f32 %f0, %fa7,  %f2, %f0; fma.rn.f32 %fb7,  %f1, %f7, %fb7;  fma.rn.f32 %f16, %fb7,  %f2, %f16;
    ld.shared.f32 %f1, [%rd11 +  32]; ld.shared.f32 %f2, [%rd14 +  32]; fma.rn.f32 %fa8,  %f1, %f6, %fa8;  fma.rn.f32 %f0, %fa8,  %f2, %f0; fma.rn.f32 %fb8,  %f1, %f7, %fb8;  fma.rn.f32 %f16, %fb8,  %f2, %f16;
    ld.shared.f32 %f1, [%rd11 +  36]; ld.shared.f32 %f2, [%rd14 +  36]; fma.rn.f32 %fa9,  %f1, %f6, %fa9;  fma.rn.f32 %f0, %fa9,  %f2, %f0; fma.rn.f32 %fb9,  %f1, %f7, %fb9;  fma.rn.f32 %f16, %fb9,  %f2, %f16;
    ld.shared.f32 %f1, [%rd11 +  40]; ld.shared.f32 %f2, [%rd14 +  40]; fma.rn.f32 %fa10, %f1, %f6, %fa10; fma.rn.f32 %f0, %fa10, %f2, %f0; fma.rn.f32 %fb10, %f1, %f7, %fb10; fma.rn.f32 %f16, %fb10, %f2, %f16;
    ld.shared.f32 %f1, [%rd11 +  44]; ld.shared.f32 %f2, [%rd14 +  44]; fma.rn.f32 %fa11, %f1, %f6, %fa11; fma.rn.f32 %f0, %fa11, %f2, %f0; fma.rn.f32 %fb11, %f1, %f7, %fb11; fma.rn.f32 %f16, %fb11, %f2, %f16;
    ld.shared.f32 %f1, [%rd11 +  48]; ld.shared.f32 %f2, [%rd14 +  48]; fma.rn.f32 %fa12, %f1, %f6, %fa12; fma.rn.f32 %f0, %fa12, %f2, %f0; fma.rn.f32 %fb12, %f1, %f7, %fb12; fma.rn.f32 %f16, %fb12, %f2, %f16;
    ld.shared.f32 %f1, [%rd11 +  52]; ld.shared.f32 %f2, [%rd14 +  52]; fma.rn.f32 %fa13, %f1, %f6, %fa13; fma.rn.f32 %f0, %fa13, %f2, %f0; fma.rn.f32 %fb13, %f1, %f7, %fb13; fma.rn.f32 %f16, %fb13, %f2, %f16;
    ld.shared.f32 %f1, [%rd11 +  56]; ld.shared.f32 %f2, [%rd14 +  56]; fma.rn.f32 %fa14, %f1, %f6, %fa14; fma.rn.f32 %f0, %fa14, %f2, %f0; fma.rn.f32 %fb14, %f1, %f7, %fb14; fma.rn.f32 %f16, %fb14, %f2, %f16;
    ld.shared.f32 %f1, [%rd11 +  60]; ld.shared.f32 %f2, [%rd14 +  60]; fma.rn.f32 %fa15, %f1, %f6, %fa15; fma.rn.f32 %f0, %fa15, %f2, %f0; fma.rn.f32 %fb15, %f1, %f7, %fb15; fma.rn.f32 %f16, %fb15, %f2, %f16;
    ld.shared.f32 %f1, [%rd11 +  64]; ld.shared.f32 %f2, [%rd14 +  64]; fma.rn.f32 %fa16, %f1, %f6, %fa16; fma.rn.f32 %f0, %fa16, %f2, %f0; fma.rn.f32 %fb16, %f1, %f7, %fb16; fma.rn.f32 %f16, %fb16, %f2, %f16;
    ld.shared.f32 %f1, [%rd11 +  68]; ld.shared.f32 %f2, [%rd14 +  68]; fma.rn.f32 %fa17, %f1, %f6, %fa17; fma.rn.f32 %f0, %fa17, %f2, %f0; fma.rn.f32 %fb17, %f1, %f7, %fb17; fma.rn.f32 %f16, %fb17, %f2, %f16;
    ld.shared.f32 %f1, [%rd11 +  72]; ld.shared.f32 %f2, [%rd14 +  72]; fma.rn.f32 %fa18, %f1, %f6, %fa18; fma.rn.f32 %f0, %fa18, %f2, %f0; fma.rn.f32 %fb18, %f1, %f7, %fb18; fma.rn.f32 %f16, %fb18, %f2, %f16;
    ld.shared.f32 %f1, [%rd11 +  76]; ld.shared.f32 %f2, [%rd14 +  76]; fma.rn.f32 %fa19, %f1, %f6, %fa19; fma.rn.f32 %f0, %fa19, %f2, %f0; fma.rn.f32 %fb19, %f1, %f7, %fb19; fma.rn.f32 %f16, %fb19, %f2, %f16;
    ld.shared.f32 %f1, [%rd11 +  80]; ld.shared.f32 %f2, [%rd14 +  80]; fma.rn.f32 %fa20, %f1, %f6, %fa20; fma.rn.f32 %f0, %fa20, %f2, %f0; fma.rn.f32 %fb20, %f1, %f7, %fb20; fma.rn.f32 %f16, %fb20, %f2, %f16;
    ld.shared.f32 %f1, [%rd11 +  84]; ld.shared.f32 %f2, [%rd14 +  84]; fma.rn.f32 %fa21, %f1, %f6, %fa21; fma.rn.f32 %f0, %fa21, %f2, %f0; fma.rn.f32 %fb21, %f1, %f7, %fb21; fma.rn.f32 %f16, %fb21, %f2, %f16;
    ld.shared.f32 %f1, [%rd11 +  88]; ld.shared.f32 %f2, [%rd14 +  88]; fma.rn.f32 %fa22, %f1, %f6, %fa22; fma.rn.f32 %f0, %fa22, %f2, %f0; fma.rn.f32 %fb22, %f1, %f7, %fb22; fma.rn.f32 %f16, %fb22, %f2, %f16;
    ld.shared.f32 %f1, [%rd11 +  92]; ld.shared.f32 %f2, [%rd14 +  92]; fma.rn.f32 %fa23, %f1, %f6, %fa23; fma.rn.f32 %f0, %fa23, %f2, %f0; fma.rn.f32 %fb23, %f1, %f7, %fb23; fma.rn.f32 %f16, %fb23, %f2, %f16;
    ld.shared.f32 %f1, [%rd11 +  96]; ld.shared.f32 %f2, [%rd14 +  96]; fma.rn.f32 %fa24, %f1, %f6, %fa24; fma.rn.f32 %f0, %fa24, %f2, %f0; fma.rn.f32 %fb24, %f1, %f7, %fb24; fma.rn.f32 %f16, %fb24, %f2, %f16;
    ld.shared.f32 %f1, [%rd11 + 100]; ld.shared.f32 %f2, [%rd14 + 100]; fma.rn.f32 %fa25, %f1, %f6, %fa25; fma.rn.f32 %f0, %fa25, %f2, %f0; fma.rn.f32 %fb25, %f1, %f7, %fb25; fma.rn.f32 %f16, %fb25, %f2, %f16;
    ld.shared.f32 %f1, [%rd11 + 104]; ld.shared.f32 %f2, [%rd14 + 104]; fma.rn.f32 %fa26, %f1, %f6, %fa26; fma.rn.f32 %f0, %fa26, %f2, %f0; fma.rn.f32 %fb26, %f1, %f7, %fb26; fma.rn.f32 %f16, %fb26, %f2, %f16;
    ld.shared.f32 %f1, [%rd11 + 108]; ld.shared.f32 %f2, [%rd14 + 108]; fma.rn.f32 %fa27, %f1, %f6, %fa27; fma.rn.f32 %f0, %fa27, %f2, %f0; fma.rn.f32 %fb27, %f1, %f7, %fb27; fma.rn.f32 %f16, %fb27, %f2, %f16;
    ld.shared.f32 %f1, [%rd11 + 112]; ld.shared.f32 %f2, [%rd14 + 112]; fma.rn.f32 %fa28, %f1, %f6, %fa28; fma.rn.f32 %f0, %fa28, %f2, %f0; fma.rn.f32 %fb28, %f1, %f7, %fb28; fma.rn.f32 %f16, %fb28, %f2, %f16;
    ld.shared.f32 %f1, [%rd11 + 116]; ld.shared.f32 %f2, [%rd14 + 116]; fma.rn.f32 %fa29, %f1, %f6, %fa29; fma.rn.f32 %f0, %fa29, %f2, %f0; fma.rn.f32 %fb29, %f1, %f7, %fb29; fma.rn.f32 %f16, %fb29, %f2, %f16;
    ld.shared.f32 %f1, [%rd11 + 120]; ld.shared.f32 %f2, [%rd14 + 120]; fma.rn.f32 %fa30, %f1, %f6, %fa30; fma.rn.f32 %f0, %fa30, %f2, %f0; fma.rn.f32 %fb30, %f1, %f7, %fb30; fma.rn.f32 %f16, %fb30, %f2, %f16;
    ld.shared.f32 %f1, [%rd11 + 124]; ld.shared.f32 %f2, [%rd14 + 124]; fma.rn.f32 %fa31, %f1, %f6, %fa31; fma.rn.f32 %f0, %fa31, %f2, %f0; fma.rn.f32 %fb31, %f1, %f7, %fb31; fma.rn.f32 %f16, %fb31, %f2, %f16;

    mov.u64 %rd13, s_red2; cvt.u64.u32 %rd14, %r4; shl.b64 %rd14, %rd14, 3; add.u64 %rd13, %rd13, %rd14;
    st.shared.v2.f32 [%rd13], {%f0, %f16};
    bar.sync 0;

    @!%p2 bra L_GBV2_STORE;
    mov.u64 %rd13, s_red2; cvt.u64.u32 %rd14, %r6; shl.b64 %rd14, %rd14, 3; add.u64 %rd13, %rd13, %rd14;
    ld.shared.v2.f32 {%f2, %f3}, [%rd13 +   0]; ld.shared.v2.f32 {%f4, %f5}, [%rd13 + 256];
    ld.shared.v2.f32 {%f6, %f7}, [%rd13 + 512]; ld.shared.v2.f32 {%f8, %f9}, [%rd13 + 768];
    add.rn.f32 %f2, %f2, %f4; add.rn.f32 %f6, %f6, %f8; add.rn.f32 %f2, %f2, %f6;
    add.rn.f32 %f3, %f3, %f5; add.rn.f32 %f7, %f7, %f9; add.rn.f32 %f3, %f3, %f7;
    mul.lo.u32 %r16, %r13, %r23;
    shl.b32 %r17, %r1, 7; add.u32 %r16, %r16, %r17; add.u32 %r16, %r16, %r7;
    cvt.u64.u32 %rd15, %r16; shl.b64 %rd15, %rd15, 2; add.u64 %rd15, %rd6, %rd15;
    st.global.v2.f32 [%rd15], {%f2, %f3};

L_GBV2_STORE:
    // @PDL_LAUNCH
    cvt.rn.bf16x2.f32 %pk0, %fb0,  %fa0;  st.global.b32 [%rd9 +    0], %pk0;
    cvt.rn.bf16x2.f32 %pk0, %fb1,  %fa1;  st.global.b32 [%rd9 +  256], %pk0;
    cvt.rn.bf16x2.f32 %pk0, %fb2,  %fa2;  st.global.b32 [%rd9 +  512], %pk0;
    cvt.rn.bf16x2.f32 %pk0, %fb3,  %fa3;  st.global.b32 [%rd9 +  768], %pk0;
    cvt.rn.bf16x2.f32 %pk0, %fb4,  %fa4;  st.global.b32 [%rd9 + 1024], %pk0;
    cvt.rn.bf16x2.f32 %pk0, %fb5,  %fa5;  st.global.b32 [%rd9 + 1280], %pk0;
    cvt.rn.bf16x2.f32 %pk0, %fb6,  %fa6;  st.global.b32 [%rd9 + 1536], %pk0;
    cvt.rn.bf16x2.f32 %pk0, %fb7,  %fa7;  st.global.b32 [%rd9 + 1792], %pk0;
    cvt.rn.bf16x2.f32 %pk0, %fb8,  %fa8;  st.global.b32 [%rd9 + 2048], %pk0;
    cvt.rn.bf16x2.f32 %pk0, %fb9,  %fa9;  st.global.b32 [%rd9 + 2304], %pk0;
    cvt.rn.bf16x2.f32 %pk0, %fb10, %fa10; st.global.b32 [%rd9 + 2560], %pk0;
    cvt.rn.bf16x2.f32 %pk0, %fb11, %fa11; st.global.b32 [%rd9 + 2816], %pk0;
    cvt.rn.bf16x2.f32 %pk0, %fb12, %fa12; st.global.b32 [%rd9 + 3072], %pk0;
    cvt.rn.bf16x2.f32 %pk0, %fb13, %fa13; st.global.b32 [%rd9 + 3328], %pk0;
    cvt.rn.bf16x2.f32 %pk0, %fb14, %fa14; st.global.b32 [%rd9 + 3584], %pk0;
    cvt.rn.bf16x2.f32 %pk0, %fb15, %fa15; st.global.b32 [%rd9 + 3840], %pk0;
    cvt.rn.bf16x2.f32 %pk0, %fb16, %fa16; st.global.b32 [%rd9 + 4096], %pk0;
    cvt.rn.bf16x2.f32 %pk0, %fb17, %fa17; st.global.b32 [%rd9 + 4352], %pk0;
    cvt.rn.bf16x2.f32 %pk0, %fb18, %fa18; st.global.b32 [%rd9 + 4608], %pk0;
    cvt.rn.bf16x2.f32 %pk0, %fb19, %fa19; st.global.b32 [%rd9 + 4864], %pk0;
    cvt.rn.bf16x2.f32 %pk0, %fb20, %fa20; st.global.b32 [%rd9 + 5120], %pk0;
    cvt.rn.bf16x2.f32 %pk0, %fb21, %fa21; st.global.b32 [%rd9 + 5376], %pk0;
    cvt.rn.bf16x2.f32 %pk0, %fb22, %fa22; st.global.b32 [%rd9 + 5632], %pk0;
    cvt.rn.bf16x2.f32 %pk0, %fb23, %fa23; st.global.b32 [%rd9 + 5888], %pk0;
    cvt.rn.bf16x2.f32 %pk0, %fb24, %fa24; st.global.b32 [%rd9 + 6144], %pk0;
    cvt.rn.bf16x2.f32 %pk0, %fb25, %fa25; st.global.b32 [%rd9 + 6400], %pk0;
    cvt.rn.bf16x2.f32 %pk0, %fb26, %fa26; st.global.b32 [%rd9 + 6656], %pk0;
    cvt.rn.bf16x2.f32 %pk0, %fb27, %fa27; st.global.b32 [%rd9 + 6912], %pk0;
    cvt.rn.bf16x2.f32 %pk0, %fb28, %fa28; st.global.b32 [%rd9 + 7168], %pk0;
    cvt.rn.bf16x2.f32 %pk0, %fb29, %fa29; st.global.b32 [%rd9 + 7424], %pk0;
    cvt.rn.bf16x2.f32 %pk0, %fb30, %fa30; st.global.b32 [%rd9 + 7680], %pk0;
    cvt.rn.bf16x2.f32 %pk0, %fb31, %fa31; st.global.b32 [%rd9 + 7936], %pk0;
    ret;
}

"#;
