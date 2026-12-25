//! Hopper (SM90a) fine-granularity FP8 activation (`per_token`, `b64`, `b32`) and
//! lossless W8A16 BF16-WGMMA MoE kernels for Work Order #3 Amendment 3 (B1.3 Option 3).
//!
//! Pure ASCII PTX 8.0 / sm_90a. All kernels are 0-ULP row-independent across batch size M
//! and row permutation.

pub const COCOON_NV_HOPPER_W8A8_FINE_PTX: &str = r#"
.version 8.0
.target sm_90a
.address_size 64

// ============================================================================
// 1. q4_quant_f32_to_fp8_pertoken
//    Per-token dynamic FP8 E4M3 quantization; replicates row scale into K/128
//    block slots so existing Hopper b128 WGMMA MoE kernels run unmodified.
//    Grid: (M, 1, 1), Block: (128, 1, 1).
// ============================================================================
.visible .entry q4_quant_f32_to_fp8_pertoken(
    .param .u64 p_x,
    .param .u64 p_xq,
    .param .u64 p_xs,
    .param .u32 p_M,
    .param .u32 p_K
)
{
    .shared .align 16 .f32 s_max[4];
    .reg .pred %p<5>;
    .reg .b16  %he<2>;
    .reg .b32  %pk0;
    .reg .u32  %r<14>;
    .reg .u64  %rd<10>;
    .reg .f32  %fx<4>, %f<8>;

    ld.param.u64 %rd0, [p_x];
    ld.param.u64 %rd1, [p_xq];
    ld.param.u64 %rd2, [p_xs];
    ld.param.u32 %r0,  [p_M];
    ld.param.u32 %r1,  [p_K];

    mov.u32 %r2, %ctaid.x;
    setp.ge.u32 %p0, %r2, %r0;
    @%p0 bra L_QPT_EXIT;

    mov.u32 %r3, %tid.x;
    shr.u32 %r4, %r3, 5;
    and.b32 %r5, %r3, 31;
    mul.wide.u32 %rd3, %r2, %r1;

    mov.f32 %f0, 0.0;
    shl.b32 %r6, %r3, 2;
L_QPT_M:
    setp.ge.u32 %p1, %r6, %r1;
    @%p1 bra L_QPT_MR;
    cvt.u64.u32 %rd4, %r6; add.u64 %rd4, %rd3, %rd4; shl.b64 %rd4, %rd4, 2; add.u64 %rd4, %rd0, %rd4;
    ld.global.v4.f32 {%fx0, %fx1, %fx2, %fx3}, [%rd4];
    abs.f32 %f1, %fx0; abs.f32 %f2, %fx1; max.f32 %f1, %f1, %f2;
    abs.f32 %f2, %fx2; abs.f32 %f3, %fx3; max.f32 %f2, %f2, %f3;
    max.f32 %f1, %f1, %f2; max.f32 %f0, %f0, %f1;
    add.u32 %r6, %r6, 512;
    bra L_QPT_M;

L_QPT_MR:
    shfl.sync.bfly.b32 %f1, %f0, 16, 0x1f, 0xffffffff; max.f32 %f0, %f0, %f1;
    shfl.sync.bfly.b32 %f1, %f0,  8, 0x1f, 0xffffffff; max.f32 %f0, %f0, %f1;
    shfl.sync.bfly.b32 %f1, %f0,  4, 0x1f, 0xffffffff; max.f32 %f0, %f0, %f1;
    shfl.sync.bfly.b32 %f1, %f0,  2, 0x1f, 0xffffffff; max.f32 %f0, %f0, %f1;
    shfl.sync.bfly.b32 %f1, %f0,  1, 0x1f, 0xffffffff; max.f32 %f0, %f0, %f1;
    setp.eq.u32 %p2, %r5, 0;
    mov.u64 %rd5, s_max;
    cvt.u64.u32 %rd6, %r4; shl.b64 %rd6, %rd6, 2; add.u64 %rd6, %rd5, %rd6;
    @%p2 st.shared.f32 [%rd6], %f0;
    bar.sync 0;

    ld.shared.f32 %f0, [%rd5 +  0]; ld.shared.f32 %f1, [%rd5 +  4]; max.f32 %f0, %f0, %f1;
    ld.shared.f32 %f2, [%rd5 +  8]; ld.shared.f32 %f3, [%rd5 + 12]; max.f32 %f2, %f2, %f3;
    max.f32 %f0, %f0, %f2;
    mul.f32 %f4, %f0, 0f3B124925;
    setp.gt.f32 %p3, %f0, 0f00000000;
    div.rn.f32 %f5, 0f43E00000, %f0;
    selp.f32 %f5, %f5, 0.0, %p3;

    shl.b32 %r6, %r3, 2;
L_QPT_Q:
    setp.ge.u32 %p1, %r6, %r1;
    @%p1 bra L_QPT_S;
    cvt.u64.u32 %rd4, %r6; add.u64 %rd7, %rd3, %rd4;
    shl.b64 %rd4, %rd7, 2; add.u64 %rd4, %rd0, %rd4;
    ld.global.v4.f32 {%fx0, %fx1, %fx2, %fx3}, [%rd4];
    mul.f32 %fx0, %fx0, %f5; mul.f32 %fx1, %fx1, %f5;
    mul.f32 %fx2, %fx2, %f5; mul.f32 %fx3, %fx3, %f5;
    cvt.rn.satfinite.e4m3x2.f32 %he0, %fx1, %fx0;
    cvt.rn.satfinite.e4m3x2.f32 %he1, %fx3, %fx2;
    mov.b32 %pk0, {%he0, %he1};
    add.u64 %rd8, %rd1, %rd7;
    st.global.b32 [%rd8], %pk0;
    add.u32 %r6, %r6, 512;
    bra L_QPT_Q;

L_QPT_S:
    shr.u32 %r7, %r1, 7;
    mul.wide.u32 %rd4, %r2, %r7;
    mov.u32 %r6, %r3;
L_QPT_SL:
    setp.ge.u32 %p1, %r6, %r7;
    @%p1 bra L_QPT_EXIT;
    cvt.u64.u32 %rd6, %r6; add.u64 %rd6, %rd4, %rd6; shl.b64 %rd6, %rd6, 2; add.u64 %rd6, %rd2, %rd6;
    st.global.f32 [%rd6], %f4;
    add.u32 %r6, %r6, 128;
    bra L_QPT_SL;

L_QPT_EXIT:
    ret;
}

// ============================================================================
// 2. q4_swiglu_quant_f32_to_fp8_pertoken
//    Fused SwiGLU + per-token FP8 quantization. Single-pass in registers for
//    K <= 512 (Qwen4 I=512); general 2-pass loop for K > 512.
//    Grid: (M, 1, 1), Block: (128, 1, 1).
// ============================================================================
.visible .entry q4_swiglu_quant_f32_to_fp8_pertoken(
    .param .u64 p_gate,
    .param .u64 p_up,
    .param .u64 p_xq,
    .param .u64 p_xs,
    .param .u32 p_M,
    .param .u32 p_K
)
{
    .shared .align 16 .f32 s_max[4];
    .reg .pred %p<6>;
    .reg .b16  %he<2>;
    .reg .b32  %pk0;
    .reg .u32  %r<14>;
    .reg .u64  %rd<11>;
    .reg .f32  %fg<4>, %fu<4>, %f<8>;

    ld.param.u64 %rd0, [p_gate];
    ld.param.u64 %rd1, [p_up];
    ld.param.u64 %rd2, [p_xq];
    ld.param.u64 %rd3, [p_xs];
    ld.param.u32 %r0,  [p_M];
    ld.param.u32 %r1,  [p_K];

    mov.u32 %r2, %ctaid.x;
    setp.ge.u32 %p0, %r2, %r0;
    @%p0 bra L_SWPT_EXIT;

    mov.u32 %r3, %tid.x;
    shr.u32 %r4, %r3, 5;
    and.b32 %r5, %r3, 31;
    mul.wide.u32 %rd4, %r2, %r1;
    setp.le.u32 %p4, %r1, 512;
    @!%p4 bra L_SWPT_GEN;

    // Fast 1-pass path (K <= 512): keep SwiGLU outputs in %fg0..%fg3
    shl.b32 %r6, %r3, 2;
    setp.lt.u32 %p1, %r6, %r1;
    mov.f32 %f0, 0.0;
    @!%p1 bra L_SWPT_F1_RED;
    cvt.u64.u32 %rd5, %r6; add.u64 %rd9, %rd4, %rd5; shl.b64 %rd6, %rd9, 2;
    add.u64 %rd7, %rd0, %rd6; ld.global.v4.f32 {%fg0, %fg1, %fg2, %fg3}, [%rd7];
    add.u64 %rd8, %rd1, %rd6; ld.global.v4.f32 {%fu0, %fu1, %fu2, %fu3}, [%rd8];
    mul.f32 %f3, %fg0, 0fBFB8AA3B; ex2.approx.f32 %f3, %f3; add.f32 %f3, %f3, 1.0; rcp.approx.f32 %f3, %f3; mul.f32 %fg0, %fg0, %f3; mul.f32 %fg0, %fg0, %fu0;
    mul.f32 %f3, %fg1, 0fBFB8AA3B; ex2.approx.f32 %f3, %f3; add.f32 %f3, %f3, 1.0; rcp.approx.f32 %f3, %f3; mul.f32 %fg1, %fg1, %f3; mul.f32 %fg1, %fg1, %fu1;
    mul.f32 %f3, %fg2, 0fBFB8AA3B; ex2.approx.f32 %f3, %f3; add.f32 %f3, %f3, 1.0; rcp.approx.f32 %f3, %f3; mul.f32 %fg2, %fg2, %f3; mul.f32 %fg2, %fg2, %fu2;
    mul.f32 %f3, %fg3, 0fBFB8AA3B; ex2.approx.f32 %f3, %f3; add.f32 %f3, %f3, 1.0; rcp.approx.f32 %f3, %f3; mul.f32 %fg3, %fg3, %f3; mul.f32 %fg3, %fg3, %fu3;
    abs.f32 %f0, %fg0; abs.f32 %f1, %fg1; max.f32 %f0, %f0, %f1;
    abs.f32 %f1, %fg2; abs.f32 %f2, %fg3; max.f32 %f1, %f1, %f2;
    max.f32 %f0, %f0, %f1;
L_SWPT_F1_RED:
    shfl.sync.bfly.b32 %f1, %f0, 16, 0x1f, 0xffffffff; max.f32 %f0, %f0, %f1;
    shfl.sync.bfly.b32 %f1, %f0,  8, 0x1f, 0xffffffff; max.f32 %f0, %f0, %f1;
    shfl.sync.bfly.b32 %f1, %f0,  4, 0x1f, 0xffffffff; max.f32 %f0, %f0, %f1;
    shfl.sync.bfly.b32 %f1, %f0,  2, 0x1f, 0xffffffff; max.f32 %f0, %f0, %f1;
    shfl.sync.bfly.b32 %f1, %f0,  1, 0x1f, 0xffffffff; max.f32 %f0, %f0, %f1;
    setp.eq.u32 %p2, %r5, 0;
    mov.u64 %rd5, s_max;
    cvt.u64.u32 %rd6, %r4; shl.b64 %rd6, %rd6, 2; add.u64 %rd6, %rd5, %rd6;
    @%p2 st.shared.f32 [%rd6], %f0;
    bar.sync 0;
    ld.shared.f32 %f0, [%rd5 +  0]; ld.shared.f32 %f1, [%rd5 +  4]; max.f32 %f0, %f0, %f1;
    ld.shared.f32 %f2, [%rd5 +  8]; ld.shared.f32 %f3, [%rd5 + 12]; max.f32 %f2, %f2, %f3;
    max.f32 %f0, %f0, %f2;
    mul.f32 %f4, %f0, 0f3B124925;
    setp.gt.f32 %p3, %f0, 0f00000000;
    div.rn.f32 %f5, 0f43E00000, %f0;
    selp.f32 %f5, %f5, 0.0, %p3;
    @!%p1 bra L_SWPT_S;
    mul.f32 %fg0, %fg0, %f5; mul.f32 %fg1, %fg1, %f5;
    mul.f32 %fg2, %fg2, %f5; mul.f32 %fg3, %fg3, %f5;
    cvt.rn.satfinite.e4m3x2.f32 %he0, %fg1, %fg0;
    cvt.rn.satfinite.e4m3x2.f32 %he1, %fg3, %fg2;
    mov.b32 %pk0, {%he0, %he1};
    add.u64 %rd10, %rd2, %rd9;
    st.global.b32 [%rd10], %pk0;
    bra L_SWPT_S;

L_SWPT_GEN:
    mov.f32 %f0, 0.0;
    shl.b32 %r6, %r3, 2;
L_SWPT_M:
    setp.ge.u32 %p1, %r6, %r1;
    @%p1 bra L_SWPT_MR;
    cvt.u64.u32 %rd5, %r6; add.u64 %rd9, %rd4, %rd5; shl.b64 %rd6, %rd9, 2;
    add.u64 %rd7, %rd0, %rd6; ld.global.v4.f32 {%fg0, %fg1, %fg2, %fg3}, [%rd7];
    add.u64 %rd8, %rd1, %rd6; ld.global.v4.f32 {%fu0, %fu1, %fu2, %fu3}, [%rd8];
    mul.f32 %f3, %fg0, 0fBFB8AA3B; ex2.approx.f32 %f3, %f3; add.f32 %f3, %f3, 1.0; rcp.approx.f32 %f3, %f3; mul.f32 %fg0, %fg0, %f3; mul.f32 %fg0, %fg0, %fu0;
    mul.f32 %f3, %fg1, 0fBFB8AA3B; ex2.approx.f32 %f3, %f3; add.f32 %f3, %f3, 1.0; rcp.approx.f32 %f3, %f3; mul.f32 %fg1, %fg1, %f3; mul.f32 %fg1, %fg1, %fu1;
    mul.f32 %f3, %fg2, 0fBFB8AA3B; ex2.approx.f32 %f3, %f3; add.f32 %f3, %f3, 1.0; rcp.approx.f32 %f3, %f3; mul.f32 %fg2, %fg2, %f3; mul.f32 %fg2, %fg2, %fu2;
    mul.f32 %f3, %fg3, 0fBFB8AA3B; ex2.approx.f32 %f3, %f3; add.f32 %f3, %f3, 1.0; rcp.approx.f32 %f3, %f3; mul.f32 %fg3, %fg3, %f3; mul.f32 %fg3, %fg3, %fu3;
    abs.f32 %f1, %fg0; abs.f32 %f2, %fg1; max.f32 %f1, %f1, %f2;
    abs.f32 %f2, %fg2; abs.f32 %f3, %fg3; max.f32 %f2, %f2, %f3;
    max.f32 %f1, %f1, %f2; max.f32 %f0, %f0, %f1;
    add.u32 %r6, %r6, 512;
    bra L_SWPT_M;

L_SWPT_MR:
    shfl.sync.bfly.b32 %f1, %f0, 16, 0x1f, 0xffffffff; max.f32 %f0, %f0, %f1;
    shfl.sync.bfly.b32 %f1, %f0,  8, 0x1f, 0xffffffff; max.f32 %f0, %f0, %f1;
    shfl.sync.bfly.b32 %f1, %f0,  4, 0x1f, 0xffffffff; max.f32 %f0, %f0, %f1;
    shfl.sync.bfly.b32 %f1, %f0,  2, 0x1f, 0xffffffff; max.f32 %f0, %f0, %f1;
    shfl.sync.bfly.b32 %f1, %f0,  1, 0x1f, 0xffffffff; max.f32 %f0, %f0, %f1;
    setp.eq.u32 %p2, %r5, 0;
    mov.u64 %rd5, s_max;
    cvt.u64.u32 %rd6, %r4; shl.b64 %rd6, %rd6, 2; add.u64 %rd6, %rd5, %rd6;
    @%p2 st.shared.f32 [%rd6], %f0;
    bar.sync 0;
    ld.shared.f32 %f0, [%rd5 +  0]; ld.shared.f32 %f1, [%rd5 +  4]; max.f32 %f0, %f0, %f1;
    ld.shared.f32 %f2, [%rd5 +  8]; ld.shared.f32 %f3, [%rd5 + 12]; max.f32 %f2, %f2, %f3;
    max.f32 %f0, %f0, %f2;
    mul.f32 %f4, %f0, 0f3B124925;
    setp.gt.f32 %p3, %f0, 0f00000000;
    div.rn.f32 %f5, 0f43E00000, %f0;
    selp.f32 %f5, %f5, 0.0, %p3;

    shl.b32 %r6, %r3, 2;
L_SWPT_Q:
    setp.ge.u32 %p1, %r6, %r1;
    @%p1 bra L_SWPT_S;
    cvt.u64.u32 %rd5, %r6; add.u64 %rd9, %rd4, %rd5; shl.b64 %rd6, %rd9, 2;
    add.u64 %rd7, %rd0, %rd6; ld.global.v4.f32 {%fg0, %fg1, %fg2, %fg3}, [%rd7];
    add.u64 %rd8, %rd1, %rd6; ld.global.v4.f32 {%fu0, %fu1, %fu2, %fu3}, [%rd8];
    mul.f32 %f3, %fg0, 0fBFB8AA3B; ex2.approx.f32 %f3, %f3; add.f32 %f3, %f3, 1.0; rcp.approx.f32 %f3, %f3; mul.f32 %fg0, %fg0, %f3; mul.f32 %fg0, %fg0, %fu0;
    mul.f32 %f3, %fg1, 0fBFB8AA3B; ex2.approx.f32 %f3, %f3; add.f32 %f3, %f3, 1.0; rcp.approx.f32 %f3, %f3; mul.f32 %fg1, %fg1, %f3; mul.f32 %fg1, %fg1, %fu1;
    mul.f32 %f3, %fg2, 0fBFB8AA3B; ex2.approx.f32 %f3, %f3; add.f32 %f3, %f3, 1.0; rcp.approx.f32 %f3, %f3; mul.f32 %fg2, %fg2, %f3; mul.f32 %fg2, %fg2, %fu2;
    mul.f32 %f3, %fg3, 0fBFB8AA3B; ex2.approx.f32 %f3, %f3; add.f32 %f3, %f3, 1.0; rcp.approx.f32 %f3, %f3; mul.f32 %fg3, %fg3, %f3; mul.f32 %fg3, %fg3, %fu3;
    mul.f32 %fg0, %fg0, %f5; mul.f32 %fg1, %fg1, %f5;
    mul.f32 %fg2, %fg2, %f5; mul.f32 %fg3, %fg3, %f5;
    cvt.rn.satfinite.e4m3x2.f32 %he0, %fg1, %fg0;
    cvt.rn.satfinite.e4m3x2.f32 %he1, %fg3, %fg2;
    mov.b32 %pk0, {%he0, %he1};
    add.u64 %rd10, %rd2, %rd9;
    st.global.b32 [%rd10], %pk0;
    add.u32 %r6, %r6, 512;
    bra L_SWPT_Q;

L_SWPT_S:
    shr.u32 %r7, %r1, 7;
    mul.wide.u32 %rd5, %r2, %r7;
    mov.u32 %r6, %r3;
L_SWPT_SL:
    setp.ge.u32 %p1, %r6, %r7;
    @%p1 bra L_SWPT_EXIT;
    cvt.u64.u32 %rd6, %r6; add.u64 %rd6, %rd5, %rd6; shl.b64 %rd6, %rd6, 2; add.u64 %rd6, %rd3, %rd6;
    st.global.f32 [%rd6], %f4;
    add.u32 %r6, %r6, 128;
    bra L_SWPT_SL;

L_SWPT_EXIT:
    ret;
}

// ============================================================================
// 3. q4_quant_f32_to_fp8_fine
//    Zero-SMEM warp-shuffle FP8 E4M3 quantization for b64 (p_sub=2) or b32 (p_sub=4).
//    Grid: (K/128, ceil(M/4), 1), Block: (128, 1, 1).
// ============================================================================
.visible .entry q4_quant_f32_to_fp8_fine(
    .param .u64 p_x,
    .param .u64 p_xq,
    .param .u64 p_xs,
    .param .u32 p_M,
    .param .u32 p_K,
    .param .u32 p_sub
)
{
    .reg .pred %p<5>;
    .reg .b16  %he<2>;
    .reg .b32  %pk0;
    .reg .u32  %r<16>;
    .reg .u64  %rd<10>;
    .reg .f32  %fx<4>, %f<6>;

    ld.param.u64 %rd0, [p_x];
    ld.param.u64 %rd1, [p_xq];
    ld.param.u64 %rd2, [p_xs];
    ld.param.u32 %r0,  [p_M];
    ld.param.u32 %r1,  [p_K];
    ld.param.u32 %r11, [p_sub];

    mov.u32 %r2, %tid.x;
    shr.u32 %r3, %r2, 5;
    and.b32 %r4, %r2, 31;
    mov.u32 %r5, %ctaid.y; shl.b32 %r5, %r5, 2; add.u32 %r5, %r5, %r3;
    setp.ge.u32 %p0, %r5, %r0;
    @%p0 bra L_QF_EXIT;

    mov.u32 %r6, %ctaid.x;
    shl.b32 %r7, %r6, 7; shl.b32 %r8, %r4, 2; add.u32 %r7, %r7, %r8;
    mul.wide.u32 %rd4, %r5, %r1; cvt.u64.u32 %rd5, %r7; add.u64 %rd4, %rd4, %rd5;
    shl.b64 %rd6, %rd4, 2; add.u64 %rd7, %rd0, %rd6;
    ld.global.v4.f32 {%fx0, %fx1, %fx2, %fx3}, [%rd7];

    abs.f32 %f0, %fx0; abs.f32 %f1, %fx1; max.f32 %f0, %f0, %f1;
    abs.f32 %f1, %fx2; abs.f32 %f2, %fx3; max.f32 %f1, %f1, %f2;
    max.f32 %f0, %f0, %f1;
    // Always reduce within 8-lane (32-elem) sub-block
    shfl.sync.bfly.b32 %f1, %f0, 4, 0x1f, 0xffffffff; max.f32 %f0, %f0, %f1;
    shfl.sync.bfly.b32 %f1, %f0, 2, 0x1f, 0xffffffff; max.f32 %f0, %f0, %f1;
    shfl.sync.bfly.b32 %f1, %f0, 1, 0x1f, 0xffffffff; max.f32 %f0, %f0, %f1;
    setp.eq.u32 %p3, %r11, 2;
    @!%p3 bra L_QF_DONE_RED;
    shfl.sync.bfly.b32 %f1, %f0, 8, 0x1f, 0xffffffff; max.f32 %f0, %f0, %f1;
L_QF_DONE_RED:
    mul.f32 %f1, %f0, 0f3B124925;
    setp.gt.f32 %p2, %f0, 0f00000000;
    div.rn.f32 %f2, 0f43E00000, %f0;
    selp.f32 %f2, %f2, 0.0, %p2;
    mul.f32 %fx0, %fx0, %f2; mul.f32 %fx1, %fx1, %f2;
    mul.f32 %fx2, %fx2, %f2; mul.f32 %fx3, %fx3, %f2;
    cvt.rn.satfinite.e4m3x2.f32 %he0, %fx1, %fx0;
    cvt.rn.satfinite.e4m3x2.f32 %he1, %fx3, %fx2;
    mov.b32 %pk0, {%he0, %he1};
    add.u64 %rd7, %rd1, %rd4;
    st.global.b32 [%rd7], %pk0;

    // Store sub-block scale: p_sub=2 -> lanes 0,16 (sb=lane>>4); p_sub=4 -> lanes 0,8,16,24 (sb=lane>>3)
    selp.u32 %r12, 15, 7, %p3;
    and.b32 %r13, %r4, %r12;
    setp.eq.u32 %p1, %r13, 0;
    @!%p1 bra L_QF_EXIT;
    shr.u32 %r14, %r4, 4; shr.u32 %r15, %r4, 3; selp.u32 %r14, %r14, %r15, %p3;
    shr.u32 %r9, %r1, 7; mul.lo.u32 %r9, %r9, %r11;
    mad.lo.u32 %r10, %r6, %r11, %r14;
    mad.lo.u32 %r10, %r5, %r9, %r10;
    cvt.u64.u32 %rd8, %r10; shl.b64 %rd8, %rd8, 2; add.u64 %rd8, %rd2, %rd8;
    st.global.f32 [%rd8], %f1;

L_QF_EXIT:
    ret;
}

// ============================================================================
// 4. q4_swiglu_quant_f32_to_fp8_fine
//    Zero-SMEM fused SwiGLU + warp-shuffle b64/b32 FP8 E4M3 quantization.
//    Grid: (K/128, ceil(M/4), 1), Block: (128, 1, 1).
// ============================================================================
.visible .entry q4_swiglu_quant_f32_to_fp8_fine(
    .param .u64 p_gate,
    .param .u64 p_up,
    .param .u64 p_xq,
    .param .u64 p_xs,
    .param .u32 p_M,
    .param .u32 p_K,
    .param .u32 p_sub
)
{
    .reg .pred %p<5>;
    .reg .b16  %he<2>;
    .reg .b32  %pk0;
    .reg .u32  %r<16>;
    .reg .u64  %rd<10>;
    .reg .f32  %fg<4>, %fu<4>, %f<6>;

    ld.param.u64 %rd0, [p_gate];
    ld.param.u64 %rd1, [p_up];
    ld.param.u64 %rd2, [p_xq];
    ld.param.u64 %rd3, [p_xs];
    ld.param.u32 %r0,  [p_M];
    ld.param.u32 %r1,  [p_K];
    ld.param.u32 %r11, [p_sub];

    mov.u32 %r2, %tid.x;
    shr.u32 %r3, %r2, 5;
    and.b32 %r4, %r2, 31;
    mov.u32 %r5, %ctaid.y; shl.b32 %r5, %r5, 2; add.u32 %r5, %r5, %r3;
    setp.ge.u32 %p0, %r5, %r0;
    @%p0 bra L_SWQF_EXIT;

    mov.u32 %r6, %ctaid.x;
    shl.b32 %r7, %r6, 7; shl.b32 %r8, %r4, 2; add.u32 %r7, %r7, %r8;
    mul.wide.u32 %rd4, %r5, %r1; cvt.u64.u32 %rd5, %r7; add.u64 %rd4, %rd4, %rd5;
    shl.b64 %rd6, %rd4, 2;
    add.u64 %rd7, %rd0, %rd6; ld.global.v4.f32 {%fg0, %fg1, %fg2, %fg3}, [%rd7];
    add.u64 %rd8, %rd1, %rd6; ld.global.v4.f32 {%fu0, %fu1, %fu2, %fu3}, [%rd8];

    mul.f32 %f3, %fg0, 0fBFB8AA3B; ex2.approx.f32 %f3, %f3; add.f32 %f3, %f3, 1.0; rcp.approx.f32 %f3, %f3; mul.f32 %fg0, %fg0, %f3; mul.f32 %fg0, %fg0, %fu0;
    mul.f32 %f3, %fg1, 0fBFB8AA3B; ex2.approx.f32 %f3, %f3; add.f32 %f3, %f3, 1.0; rcp.approx.f32 %f3, %f3; mul.f32 %fg1, %fg1, %f3; mul.f32 %fg1, %fg1, %fu1;
    mul.f32 %f3, %fg2, 0fBFB8AA3B; ex2.approx.f32 %f3, %f3; add.f32 %f3, %f3, 1.0; rcp.approx.f32 %f3, %f3; mul.f32 %fg2, %fg2, %f3; mul.f32 %fg2, %fg2, %fu2;
    mul.f32 %f3, %fg3, 0fBFB8AA3B; ex2.approx.f32 %f3, %f3; add.f32 %f3, %f3, 1.0; rcp.approx.f32 %f3, %f3; mul.f32 %fg3, %fg3, %f3; mul.f32 %fg3, %fg3, %fu3;

    abs.f32 %f0, %fg0; abs.f32 %f1, %fg1; max.f32 %f0, %f0, %f1;
    abs.f32 %f1, %fg2; abs.f32 %f2, %fg3; max.f32 %f1, %f1, %f2;
    max.f32 %f0, %f0, %f1;
    shfl.sync.bfly.b32 %f1, %f0, 4, 0x1f, 0xffffffff; max.f32 %f0, %f0, %f1;
    shfl.sync.bfly.b32 %f1, %f0, 2, 0x1f, 0xffffffff; max.f32 %f0, %f0, %f1;
    shfl.sync.bfly.b32 %f1, %f0, 1, 0x1f, 0xffffffff; max.f32 %f0, %f0, %f1;
    setp.eq.u32 %p3, %r11, 2;
    @!%p3 bra L_SWQF_DONE_RED;
    shfl.sync.bfly.b32 %f1, %f0, 8, 0x1f, 0xffffffff; max.f32 %f0, %f0, %f1;
L_SWQF_DONE_RED:
    mul.f32 %f1, %f0, 0f3B124925;
    setp.gt.f32 %p2, %f0, 0f00000000;
    div.rn.f32 %f2, 0f43E00000, %f0;
    selp.f32 %f2, %f2, 0.0, %p2;
    mul.f32 %fg0, %fg0, %f2; mul.f32 %fg1, %fg1, %f2;
    mul.f32 %fg2, %fg2, %f2; mul.f32 %fg3, %fg3, %f2;
    cvt.rn.satfinite.e4m3x2.f32 %he0, %fg1, %fg0;
    cvt.rn.satfinite.e4m3x2.f32 %he1, %fg3, %fg2;
    mov.b32 %pk0, {%he0, %he1};
    add.u64 %rd7, %rd2, %rd4;
    st.global.b32 [%rd7], %pk0;

    selp.u32 %r12, 15, 7, %p3;
    and.b32 %r13, %r4, %r12;
    setp.eq.u32 %p1, %r13, 0;
    @!%p1 bra L_SWQF_EXIT;
    shr.u32 %r14, %r4, 4; shr.u32 %r15, %r4, 3; selp.u32 %r14, %r14, %r15, %p3;
    shr.u32 %r9, %r1, 7; mul.lo.u32 %r9, %r9, %r11;
    mad.lo.u32 %r10, %r6, %r11, %r14;
    mad.lo.u32 %r10, %r5, %r9, %r10;
    cvt.u64.u32 %rd8, %r10; shl.b64 %rd8, %rd8, 2; add.u64 %rd8, %rd3, %rd8;
    st.global.f32 [%rd8], %f1;

L_SWQF_EXIT:
    ret;
}

// ============================================================================
// 5. q4_swiglu_f32
//    Pure F32 SwiGLU(gate, up) -> out (may alias gate).
//    Grid: (K/128, ceil(M/4), 1), Block: (128, 1, 1).
// ============================================================================
.visible .entry q4_swiglu_f32(
    .param .u64 p_gate,
    .param .u64 p_up,
    .param .u64 p_out,
    .param .u32 p_M,
    .param .u32 p_K
)
{
    .reg .pred %p0;
    .reg .u32  %r<10>;
    .reg .u64  %rd<10>;
    .reg .f32  %fg<4>, %fu<4>, %f3;

    ld.param.u64 %rd0, [p_gate];
    ld.param.u64 %rd1, [p_up];
    ld.param.u64 %rd2, [p_out];
    ld.param.u32 %r0,  [p_M];
    ld.param.u32 %r1,  [p_K];

    mov.u32 %r2, %tid.x;
    shr.u32 %r3, %r2, 5;
    and.b32 %r4, %r2, 31;
    mov.u32 %r5, %ctaid.y; shl.b32 %r5, %r5, 2; add.u32 %r5, %r5, %r3;
    setp.ge.u32 %p0, %r5, %r0;
    @%p0 bra L_SWF32_EXIT;

    mov.u32 %r6, %ctaid.x;
    shl.b32 %r7, %r6, 7; shl.b32 %r8, %r4, 2; add.u32 %r7, %r7, %r8;
    mul.wide.u32 %rd4, %r5, %r1; cvt.u64.u32 %rd5, %r7; add.u64 %rd4, %rd4, %rd5;
    shl.b64 %rd6, %rd4, 2;
    add.u64 %rd7, %rd0, %rd6; ld.global.v4.f32 {%fg0, %fg1, %fg2, %fg3}, [%rd7];
    add.u64 %rd8, %rd1, %rd6; ld.global.v4.f32 {%fu0, %fu1, %fu2, %fu3}, [%rd8];

    mul.f32 %f3, %fg0, 0fBFB8AA3B; ex2.approx.f32 %f3, %f3; add.f32 %f3, %f3, 1.0; rcp.approx.f32 %f3, %f3; mul.f32 %fg0, %fg0, %f3; mul.f32 %fg0, %fg0, %fu0;
    mul.f32 %f3, %fg1, 0fBFB8AA3B; ex2.approx.f32 %f3, %f3; add.f32 %f3, %f3, 1.0; rcp.approx.f32 %f3, %f3; mul.f32 %fg1, %fg1, %f3; mul.f32 %fg1, %fg1, %fu1;
    mul.f32 %f3, %fg2, 0fBFB8AA3B; ex2.approx.f32 %f3, %f3; add.f32 %f3, %f3, 1.0; rcp.approx.f32 %f3, %f3; mul.f32 %fg2, %fg2, %f3; mul.f32 %fg2, %fg2, %fu2;
    mul.f32 %f3, %fg3, 0fBFB8AA3B; ex2.approx.f32 %f3, %f3; add.f32 %f3, %f3, 1.0; rcp.approx.f32 %f3, %f3; mul.f32 %fg3, %fg3, %f3; mul.f32 %fg3, %fg3, %fu3;

    add.u64 %rd9, %rd2, %rd6;
    st.global.v4.f32 [%rd9], {%fg0, %fg1, %fg2, %fg3};
L_SWF32_EXIT:
    ret;
}

.visible .entry q4_wgmma_fp8_moe_gu_split_fine(
    .param .u64 p_xq,
    .param .u64 p_xs,
    .param .u64 p_slab,
    .param .u64 p_pairs,
    .param .u64 p_cnt,
    .param .u64 p_out_g,
    .param .u64 p_out_u,
    .param .u64 p_stride,
    .param .u32 p_off_gw,
    .param .u32 p_off_gs,
    .param .u32 p_off_uw,
    .param .u32 p_off_us,
    .param .u32 p_H,
    .param .u32 p_I,
    .param .u32 p_max_m,
    .param .u32 p_sub
)
{
    .shared .align 1024 .b8  s_x[16384];
    .shared .align 1024 .b8  s_w[32768];

    .reg .pred %p<14>;
    .reg .u32  %r<45>;
    .reg .u64  %rd<24>, %rd_x0, %rd_x1, %rd_x2, %rd_x3, %rd_w0, %rd_ws16, %rd_ds0;
    .reg .u64  %rd_da0, %rd_da1, %rd_db0, %rd_db1, %rd_da, %rd_db, %rd_ta, %rd_tb;
    .reg .u64  %rd_sx0, %rd_sx1, %rd_sw0, %rd_sw1, %rd_o0, %rd_o1, %rd_xs0, %rd_xs1, %rd_kbb;
    .reg .u64  %rd_stok, %rd_swt, %rd_pb, %rd_wb;
    .reg .f32  %fa<64>, %ft<64>, %fx<4>, %fxs0, %fxs1, %fws, %fsc0, %fsc1, %fwt0, %fwt1;

    ld.param.u64 %rd0, [p_xq];
    ld.param.u64 %rd1, [p_xs];
    ld.param.u64 %rd2, [p_slab];
    ld.param.u64 %rd3, [p_pairs];
    ld.param.u64 %rd4, [p_cnt];
    ld.param.u64 %rd6, [p_stride];
    ld.param.u32 %r14, [p_max_m];
    ld.param.u32 %r42, [p_sub];

    mov.u32 %r30, %ctaid.y;
    add.u32 %r31, %r30, 256;
    cvt.u64.u32 %rd7, %r31; shl.b64 %rd7, %rd7, 2; add.u64 %rd7, %rd4, %rd7;
    ld.global.u32 %r32, [%rd7];
    setp.ge.u32 %p0, %r32, 256;
    @%p0 bra L_MGUF_EXIT;
    cvt.u64.u32 %rd7, %r32; shl.b64 %rd7, %rd7, 2; add.u64 %rd7, %rd4, %rd7;
    ld.global.u32 %r33, [%rd7];
    setp.eq.u32 %p0, %r33, 0;
    @%p0 bra L_MGUF_EXIT;

    ld.param.u32 %r12, [p_H];
    ld.param.u32 %r11, [p_I];
    mov.u32 %r34, %ctaid.x; shr.u32 %r35, %r11, 7;
    setp.ge.u32 %p11, %r34, %r35;
    sub.u32 %r21, %r34, %r35; selp.u32 %r6, %r21, %r34, %p11; shl.b32 %r6, %r6, 7;
    ld.param.u64 %rd14, [p_out_g]; ld.param.u64 %rd15, [p_out_u]; selp.u64 %rd5, %rd15, %rd14, %p11;
    ld.param.u32 %r34, [p_off_gw]; ld.param.u32 %r21, [p_off_uw]; selp.u32 %r34, %r21, %r34, %p11;
    ld.param.u32 %r35, [p_off_gs]; ld.param.u32 %r21, [p_off_us]; selp.u32 %r35, %r21, %r35, %p11;

    mov.u32 %r0, %tid.x;
    shr.u32 %r2, %r0, 5;
    and.b32 %r3, %r0, 31;
    shr.u32 %r4, %r3, 2;
    and.b32 %r5, %r3, 3;
    shr.u32 %r15, %r12, 7;
    mul.lo.u32 %r43, %r15, %r42;
    setp.eq.u32 %p13, %r42, 2;

    and.b32 %r16, %r0, 7;
    shr.u32 %r17, %r0, 3;
    and.b32 %r18, %r17, 7; xor.b32 %r18, %r16, %r18;
    shl.b32 %r19, %r17, 7; shl.b32 %r18, %r18, 4; add.u32 %r19, %r19, %r18;
    shl.b32 %r20, %r16, 4; cvt.u64.u32 %rd9, %r20;

    cvt.u64.u32 %rd7, %r32; mul.lo.u64 %rd7, %rd7, %rd6; add.u64 %rd7, %rd2, %rd7;
    cvt.u64.u32 %rd8, %r34; add.u64 %rd_w0, %rd7, %rd8;
    cvt.u64.u32 %rd8, %r35; add.u64 %rd_ds0, %rd7, %rd8;

    add.u32 %r22, %r6, %r17;
    mul.wide.u32 %rd8, %r22, %r12; add.u64 %rd8, %rd8, %rd9; add.u64 %rd_w0, %rd_w0, %rd8;
    cvt.u64.u32 %rd_ws16, %r12; shl.b64 %rd_ws16, %rd_ws16, 4;

    shr.u32 %r25, %r6, 7; mul.wide.u32 %rd8, %r25, %r15; shl.b64 %rd8, %rd8, 2; add.u64 %rd_ds0, %rd_ds0, %rd8;
    mul.wide.u32 %rd8, %r32, %r14; shl.b64 %rd8, %rd8, 2; add.u64 %rd_pb, %rd3, %rd8;

    mov.u64 %rd10, s_x; cvt.u64.u32 %rd11, %r19; add.u64 %rd_sx0, %rd10, %rd11; add.u64 %rd_sx1, %rd_sx0, 8192;
    and.b64 %rd_da0, %rd10, 0x3FFFF; shr.b64 %rd_da0, %rd_da0, 4; or.b64 %rd_da0, %rd_da0, 0x4000004000010000;
    add.u64 %rd_da1, %rd_da0, 512;

    mov.u64 %rd10, s_w; add.u64 %rd_sw0, %rd10, %rd11; add.u64 %rd_sw1, %rd_sw0, 16384;
    and.b64 %rd_db0, %rd10, 0x3FFFF; shr.b64 %rd_db0, %rd_db0, 4; or.b64 %rd_db0, %rd_db0, 0x4000004000010000;
    add.u64 %rd_db1, %rd_db0, 1024;

    mov.u64 %rd_stok, s_w;
    add.u64 %rd_swt, %rd_stok, 256;
    shl.b32 %r23, %r2, 4; add.u32 %r23, %r23, %r4;
    add.u32 %r24, %r23, 8;
    shl.b32 %r26, %r5, 1; add.u32 %r26, %r6, %r26;

    mov.u32 %r36, %ctaid.z; shl.b32 %r36, %r36, 6;
    mov.u32 %r41, %nctaid.z; shl.b32 %r41, %r41, 6;
L_MGUF_TB:
    setp.ge.u32 %p0, %r36, %r33;
    @%p0 bra L_MGUF_EXIT;
    sub.u32 %r37, %r33, %r36; min.u32 %r37, %r37, 64;
    sub.u32 %r38, %r37, 1;

    setp.lt.u32 %p1, %r0, 64;
    @!%p1 bra L_MGUF_PT_DONE;
    min.u32 %r25, %r0, %r38; add.u32 %r25, %r36, %r25;
    cvt.u64.u32 %rd15, %r25; shl.b64 %rd15, %rd15, 2;
    add.u64 %rd16, %rd_pb, %rd15; ld.global.u32 %r27, [%rd16];
    cvt.u64.u32 %rd14, %r0; shl.b64 %rd14, %rd14, 2;
    add.u64 %rd16, %rd_stok, %rd14; st.shared.u32 [%rd16], %r27;

L_MGUF_PT_DONE:
    bar.sync 0;
    cvt.u64.u32 %rd14, %r17; shl.b64 %rd14, %rd14, 2; add.u64 %rd14, %rd_stok, %rd14;
    ld.shared.u32 %r21, [%rd14 +   0]; shr.u32 %r21, %r21, 3; mul.wide.u32 %rd_x0, %r21, %r12; add.u64 %rd_x0, %rd_x0, %rd9; add.u64 %rd_x0, %rd0, %rd_x0;
    ld.shared.u32 %r21, [%rd14 +  64]; shr.u32 %r21, %r21, 3; mul.wide.u32 %rd_x1, %r21, %r12; add.u64 %rd_x1, %rd_x1, %rd9; add.u64 %rd_x1, %rd0, %rd_x1;
    ld.shared.u32 %r21, [%rd14 + 128]; shr.u32 %r21, %r21, 3; mul.wide.u32 %rd_x2, %r21, %r12; add.u64 %rd_x2, %rd_x2, %rd9; add.u64 %rd_x2, %rd0, %rd_x2;
    ld.shared.u32 %r21, [%rd14 + 192]; shr.u32 %r21, %r21, 3; mul.wide.u32 %rd_x3, %r21, %r12; add.u64 %rd_x3, %rd_x3, %rd9; add.u64 %rd_x3, %rd0, %rd_x3;
    setp.lt.u32 %p0, %r23, %r37;
    setp.lt.u32 %p1, %r24, %r37;
    cvt.u64.u32 %rd14, %r23; shl.b64 %rd14, %rd14, 2; add.u64 %rd14, %rd_stok, %rd14; ld.shared.u32 %r27, [%rd14];
    cvt.u64.u32 %rd14, %r24; shl.b64 %rd14, %rd14, 2; add.u64 %rd14, %rd_stok, %rd14; ld.shared.u32 %r29, [%rd14];

    cvt.u64.u32 %rd15, %r26;
    mul.wide.u32 %rd_o0, %r27, %r11; add.u64 %rd_o0, %rd_o0, %rd15; shl.b64 %rd_o0, %rd_o0, 2; add.u64 %rd_o0, %rd5, %rd_o0;
    mul.wide.u32 %rd_o1, %r29, %r11; add.u64 %rd_o1, %rd_o1, %rd15; shl.b64 %rd_o1, %rd_o1, 2; add.u64 %rd_o1, %rd5, %rd_o1;

    mov.u32 %r21, %r27; shr.u32 %r21, %r21, 3; mul.wide.u32 %rd_xs0, %r21, %r43; shl.b64 %rd_xs0, %rd_xs0, 2; add.u64 %rd_xs0, %rd1, %rd_xs0;
    mov.u32 %r21, %r29; shr.u32 %r21, %r21, 3; mul.wide.u32 %rd_xs1, %r21, %r43; shl.b64 %rd_xs1, %rd_xs1, 2; add.u64 %rd_xs1, %rd1, %rd_xs1;
    bar.sync 0;

    mov.f32 %fa0, 0.0; mov.f32 %fa1, 0.0; mov.f32 %fa2, 0.0; mov.f32 %fa3, 0.0; mov.f32 %fa4, 0.0; mov.f32 %fa5, 0.0; mov.f32 %fa6, 0.0; mov.f32 %fa7, 0.0;
    mov.f32 %fa8, 0.0; mov.f32 %fa9, 0.0; mov.f32 %fa10, 0.0; mov.f32 %fa11, 0.0; mov.f32 %fa12, 0.0; mov.f32 %fa13, 0.0; mov.f32 %fa14, 0.0; mov.f32 %fa15, 0.0;
    mov.f32 %fa16, 0.0; mov.f32 %fa17, 0.0; mov.f32 %fa18, 0.0; mov.f32 %fa19, 0.0; mov.f32 %fa20, 0.0; mov.f32 %fa21, 0.0; mov.f32 %fa22, 0.0; mov.f32 %fa23, 0.0;
    mov.f32 %fa24, 0.0; mov.f32 %fa25, 0.0; mov.f32 %fa26, 0.0; mov.f32 %fa27, 0.0; mov.f32 %fa28, 0.0; mov.f32 %fa29, 0.0; mov.f32 %fa30, 0.0; mov.f32 %fa31, 0.0;
    mov.f32 %fa32, 0.0; mov.f32 %fa33, 0.0; mov.f32 %fa34, 0.0; mov.f32 %fa35, 0.0; mov.f32 %fa36, 0.0; mov.f32 %fa37, 0.0; mov.f32 %fa38, 0.0; mov.f32 %fa39, 0.0;
    mov.f32 %fa40, 0.0; mov.f32 %fa41, 0.0; mov.f32 %fa42, 0.0; mov.f32 %fa43, 0.0; mov.f32 %fa44, 0.0; mov.f32 %fa45, 0.0; mov.f32 %fa46, 0.0; mov.f32 %fa47, 0.0;
    mov.f32 %fa48, 0.0; mov.f32 %fa49, 0.0; mov.f32 %fa50, 0.0; mov.f32 %fa51, 0.0; mov.f32 %fa52, 0.0; mov.f32 %fa53, 0.0; mov.f32 %fa54, 0.0; mov.f32 %fa55, 0.0;
    mov.f32 %fa56, 0.0; mov.f32 %fa57, 0.0; mov.f32 %fa58, 0.0; mov.f32 %fa59, 0.0; mov.f32 %fa60, 0.0; mov.f32 %fa61, 0.0; mov.f32 %fa62, 0.0; mov.f32 %fa63, 0.0;

    mov.u64 %rd8, %rd_ds0;
    mov.u64 %rd_kbb, 0;
    add.u64 %rd18, %rd_w0, %rd_kbb; cp.async.cg.shared.global [%rd_sw0 +     0], [%rd18], 16;
    add.u64 %rd18, %rd18, %rd_ws16; cp.async.cg.shared.global [%rd_sw0 +  2048], [%rd18], 16;
    add.u64 %rd18, %rd18, %rd_ws16; cp.async.cg.shared.global [%rd_sw0 +  4096], [%rd18], 16;
    add.u64 %rd18, %rd18, %rd_ws16; cp.async.cg.shared.global [%rd_sw0 +  6144], [%rd18], 16;
    add.u64 %rd18, %rd18, %rd_ws16; cp.async.cg.shared.global [%rd_sw0 +  8192], [%rd18], 16;
    add.u64 %rd18, %rd18, %rd_ws16; cp.async.cg.shared.global [%rd_sw0 + 10240], [%rd18], 16;
    add.u64 %rd18, %rd18, %rd_ws16; cp.async.cg.shared.global [%rd_sw0 + 12288], [%rd18], 16;
    add.u64 %rd18, %rd18, %rd_ws16; cp.async.cg.shared.global [%rd_sw0 + 14336], [%rd18], 16;
    add.u64 %rd20, %rd_x0, %rd_kbb; cp.async.cg.shared.global [%rd_sx0 +     0], [%rd20], 16;
    add.u64 %rd20, %rd_x1, %rd_kbb; cp.async.cg.shared.global [%rd_sx0 +  2048], [%rd20], 16;
    add.u64 %rd20, %rd_x2, %rd_kbb; cp.async.cg.shared.global [%rd_sx0 +  4096], [%rd20], 16;
    add.u64 %rd20, %rd_x3, %rd_kbb; cp.async.cg.shared.global [%rd_sx0 +  6144], [%rd20], 16;
    cp.async.commit_group;
    cp.async.wait_group 0;
    bar.sync 0;
    fence.proxy.async.shared::cta;

    mov.u32 %r28, 0;
L_MGUF_KB:
    and.b32 %r29, %r28, 1;
    setp.eq.u32 %p6, %r29, 0;
    selp.u64 %rd_da, %rd_da0, %rd_da1, %p6;
    selp.u64 %rd_db, %rd_db0, %rd_db1, %p6;
    ld.global.nc.f32 %fws, [%rd8]; add.u64 %rd8, %rd8, 4;

    @!%p13 bra L_MGUF_B32;
    // p_sub == 2 (b64: two 64-elem sub-blocks per K=128)
    wgmma.fence.sync.aligned;
    wgmma.mma_async.sync.aligned.m64n128k32.f32.e4m3.e4m3 {%ft0,%ft1,%ft2,%ft3,%ft4,%ft5,%ft6,%ft7,%ft8,%ft9,%ft10,%ft11,%ft12,%ft13,%ft14,%ft15,%ft16,%ft17,%ft18,%ft19,%ft20,%ft21,%ft22,%ft23,%ft24,%ft25,%ft26,%ft27,%ft28,%ft29,%ft30,%ft31,%ft32,%ft33,%ft34,%ft35,%ft36,%ft37,%ft38,%ft39,%ft40,%ft41,%ft42,%ft43,%ft44,%ft45,%ft46,%ft47,%ft48,%ft49,%ft50,%ft51,%ft52,%ft53,%ft54,%ft55,%ft56,%ft57,%ft58,%ft59,%ft60,%ft61,%ft62,%ft63}, %rd_da, %rd_db, 0, 1, 1;
    add.u64 %rd_ta, %rd_da, 2; add.u64 %rd_tb, %rd_db, 2;
    wgmma.mma_async.sync.aligned.m64n128k32.f32.e4m3.e4m3 {%ft0,%ft1,%ft2,%ft3,%ft4,%ft5,%ft6,%ft7,%ft8,%ft9,%ft10,%ft11,%ft12,%ft13,%ft14,%ft15,%ft16,%ft17,%ft18,%ft19,%ft20,%ft21,%ft22,%ft23,%ft24,%ft25,%ft26,%ft27,%ft28,%ft29,%ft30,%ft31,%ft32,%ft33,%ft34,%ft35,%ft36,%ft37,%ft38,%ft39,%ft40,%ft41,%ft42,%ft43,%ft44,%ft45,%ft46,%ft47,%ft48,%ft49,%ft50,%ft51,%ft52,%ft53,%ft54,%ft55,%ft56,%ft57,%ft58,%ft59,%ft60,%ft61,%ft62,%ft63}, %rd_ta, %rd_tb, 1, 1, 1;
    wgmma.commit_group.sync.aligned;
    add.u32 %r30, %r28, 1;
    setp.lt.u32 %p7, %r30, %r15;
    @!%p7 bra L_MGUF_PF64_DONE;
    selp.u64 %rd21, %rd_sx1, %rd_sx0, %p6;
    selp.u64 %rd22, %rd_sw1, %rd_sw0, %p6;
    add.u64 %rd_kbb, %rd_kbb, 128;
    add.u64 %rd20, %rd_x0, %rd_kbb; cp.async.cg.shared.global [%rd21 +     0], [%rd20], 16;
    add.u64 %rd20, %rd_x1, %rd_kbb; cp.async.cg.shared.global [%rd21 +  2048], [%rd20], 16;
    add.u64 %rd20, %rd_x2, %rd_kbb; cp.async.cg.shared.global [%rd21 +  4096], [%rd20], 16;
    add.u64 %rd20, %rd_x3, %rd_kbb; cp.async.cg.shared.global [%rd21 +  6144], [%rd20], 16;
    add.u64 %rd18, %rd_w0, %rd_kbb; cp.async.cg.shared.global [%rd22 +     0], [%rd18], 16;
    add.u64 %rd18, %rd18, %rd_ws16; cp.async.cg.shared.global [%rd22 +  2048], [%rd18], 16;
    add.u64 %rd18, %rd18, %rd_ws16; cp.async.cg.shared.global [%rd22 +  4096], [%rd18], 16;
    add.u64 %rd18, %rd18, %rd_ws16; cp.async.cg.shared.global [%rd22 +  6144], [%rd18], 16;
    add.u64 %rd18, %rd18, %rd_ws16; cp.async.cg.shared.global [%rd22 +  8192], [%rd18], 16;
    add.u64 %rd18, %rd18, %rd_ws16; cp.async.cg.shared.global [%rd22 + 10240], [%rd18], 16;
    add.u64 %rd18, %rd18, %rd_ws16; cp.async.cg.shared.global [%rd22 + 12288], [%rd18], 16;
    add.u64 %rd18, %rd18, %rd_ws16; cp.async.cg.shared.global [%rd22 + 14336], [%rd18], 16;
    cp.async.commit_group;
L_MGUF_PF64_DONE:
    ld.global.f32 %fxs0, [%rd_xs0]; add.u64 %rd_xs0, %rd_xs0, 4;
    ld.global.f32 %fxs1, [%rd_xs1]; add.u64 %rd_xs1, %rd_xs1, 4;
    mul.f32 %fsc0, %fxs0, %fws; mul.f32 %fsc1, %fxs1, %fws;
    wgmma.wait_group.sync.aligned 0;
    fma.rn.f32 %fa0, %ft0, %fsc0, %fa0; fma.rn.f32 %fa1, %ft1, %fsc0, %fa1; fma.rn.f32 %fa2, %ft2, %fsc1, %fa2; fma.rn.f32 %fa3, %ft3, %fsc1, %fa3; fma.rn.f32 %fa4, %ft4, %fsc0, %fa4; fma.rn.f32 %fa5, %ft5, %fsc0, %fa5; fma.rn.f32 %fa6, %ft6, %fsc1, %fa6; fma.rn.f32 %fa7, %ft7, %fsc1, %fa7;
    fma.rn.f32 %fa8, %ft8, %fsc0, %fa8; fma.rn.f32 %fa9, %ft9, %fsc0, %fa9; fma.rn.f32 %fa10, %ft10, %fsc1, %fa10; fma.rn.f32 %fa11, %ft11, %fsc1, %fa11; fma.rn.f32 %fa12, %ft12, %fsc0, %fa12; fma.rn.f32 %fa13, %ft13, %fsc0, %fa13; fma.rn.f32 %fa14, %ft14, %fsc1, %fa14; fma.rn.f32 %fa15, %ft15, %fsc1, %fa15;
    fma.rn.f32 %fa16, %ft16, %fsc0, %fa16; fma.rn.f32 %fa17, %ft17, %fsc0, %fa17; fma.rn.f32 %fa18, %ft18, %fsc1, %fa18; fma.rn.f32 %fa19, %ft19, %fsc1, %fa19; fma.rn.f32 %fa20, %ft20, %fsc0, %fa20; fma.rn.f32 %fa21, %ft21, %fsc0, %fa21; fma.rn.f32 %fa22, %ft22, %fsc1, %fa22; fma.rn.f32 %fa23, %ft23, %fsc1, %fa23;
    fma.rn.f32 %fa24, %ft24, %fsc0, %fa24; fma.rn.f32 %fa25, %ft25, %fsc0, %fa25; fma.rn.f32 %fa26, %ft26, %fsc1, %fa26; fma.rn.f32 %fa27, %ft27, %fsc1, %fa27; fma.rn.f32 %fa28, %ft28, %fsc0, %fa28; fma.rn.f32 %fa29, %ft29, %fsc0, %fa29; fma.rn.f32 %fa30, %ft30, %fsc1, %fa30; fma.rn.f32 %fa31, %ft31, %fsc1, %fa31;
    fma.rn.f32 %fa32, %ft32, %fsc0, %fa32; fma.rn.f32 %fa33, %ft33, %fsc0, %fa33; fma.rn.f32 %fa34, %ft34, %fsc1, %fa34; fma.rn.f32 %fa35, %ft35, %fsc1, %fa35; fma.rn.f32 %fa36, %ft36, %fsc0, %fa36; fma.rn.f32 %fa37, %ft37, %fsc0, %fa37; fma.rn.f32 %fa38, %ft38, %fsc1, %fa38; fma.rn.f32 %fa39, %ft39, %fsc1, %fa39;
    fma.rn.f32 %fa40, %ft40, %fsc0, %fa40; fma.rn.f32 %fa41, %ft41, %fsc0, %fa41; fma.rn.f32 %fa42, %ft42, %fsc1, %fa42; fma.rn.f32 %fa43, %ft43, %fsc1, %fa43; fma.rn.f32 %fa44, %ft44, %fsc0, %fa44; fma.rn.f32 %fa45, %ft45, %fsc0, %fa45; fma.rn.f32 %fa46, %ft46, %fsc1, %fa46; fma.rn.f32 %fa47, %ft47, %fsc1, %fa47;
    fma.rn.f32 %fa48, %ft48, %fsc0, %fa48; fma.rn.f32 %fa49, %ft49, %fsc0, %fa49; fma.rn.f32 %fa50, %ft50, %fsc1, %fa50; fma.rn.f32 %fa51, %ft51, %fsc1, %fa51; fma.rn.f32 %fa52, %ft52, %fsc0, %fa52; fma.rn.f32 %fa53, %ft53, %fsc0, %fa53; fma.rn.f32 %fa54, %ft54, %fsc1, %fa54; fma.rn.f32 %fa55, %ft55, %fsc1, %fa55;
    fma.rn.f32 %fa56, %ft56, %fsc0, %fa56; fma.rn.f32 %fa57, %ft57, %fsc0, %fa57; fma.rn.f32 %fa58, %ft58, %fsc1, %fa58; fma.rn.f32 %fa59, %ft59, %fsc1, %fa59; fma.rn.f32 %fa60, %ft60, %fsc0, %fa60; fma.rn.f32 %fa61, %ft61, %fsc0, %fa61; fma.rn.f32 %fa62, %ft62, %fsc1, %fa62; fma.rn.f32 %fa63, %ft63, %fsc1, %fa63;
    wgmma.fence.sync.aligned;
    add.u64 %rd_ta, %rd_da, 4; add.u64 %rd_tb, %rd_db, 4;
    wgmma.mma_async.sync.aligned.m64n128k32.f32.e4m3.e4m3 {%ft0,%ft1,%ft2,%ft3,%ft4,%ft5,%ft6,%ft7,%ft8,%ft9,%ft10,%ft11,%ft12,%ft13,%ft14,%ft15,%ft16,%ft17,%ft18,%ft19,%ft20,%ft21,%ft22,%ft23,%ft24,%ft25,%ft26,%ft27,%ft28,%ft29,%ft30,%ft31,%ft32,%ft33,%ft34,%ft35,%ft36,%ft37,%ft38,%ft39,%ft40,%ft41,%ft42,%ft43,%ft44,%ft45,%ft46,%ft47,%ft48,%ft49,%ft50,%ft51,%ft52,%ft53,%ft54,%ft55,%ft56,%ft57,%ft58,%ft59,%ft60,%ft61,%ft62,%ft63}, %rd_ta, %rd_tb, 0, 1, 1;
    add.u64 %rd_ta, %rd_da, 6; add.u64 %rd_tb, %rd_db, 6;
    wgmma.mma_async.sync.aligned.m64n128k32.f32.e4m3.e4m3 {%ft0,%ft1,%ft2,%ft3,%ft4,%ft5,%ft6,%ft7,%ft8,%ft9,%ft10,%ft11,%ft12,%ft13,%ft14,%ft15,%ft16,%ft17,%ft18,%ft19,%ft20,%ft21,%ft22,%ft23,%ft24,%ft25,%ft26,%ft27,%ft28,%ft29,%ft30,%ft31,%ft32,%ft33,%ft34,%ft35,%ft36,%ft37,%ft38,%ft39,%ft40,%ft41,%ft42,%ft43,%ft44,%ft45,%ft46,%ft47,%ft48,%ft49,%ft50,%ft51,%ft52,%ft53,%ft54,%ft55,%ft56,%ft57,%ft58,%ft59,%ft60,%ft61,%ft62,%ft63}, %rd_ta, %rd_tb, 1, 1, 1;
    wgmma.commit_group.sync.aligned;
    ld.global.f32 %fxs0, [%rd_xs0]; add.u64 %rd_xs0, %rd_xs0, 4;
    ld.global.f32 %fxs1, [%rd_xs1]; add.u64 %rd_xs1, %rd_xs1, 4;
    mul.f32 %fsc0, %fxs0, %fws; mul.f32 %fsc1, %fxs1, %fws;
    wgmma.wait_group.sync.aligned 0;
    fma.rn.f32 %fa0, %ft0, %fsc0, %fa0; fma.rn.f32 %fa1, %ft1, %fsc0, %fa1; fma.rn.f32 %fa2, %ft2, %fsc1, %fa2; fma.rn.f32 %fa3, %ft3, %fsc1, %fa3; fma.rn.f32 %fa4, %ft4, %fsc0, %fa4; fma.rn.f32 %fa5, %ft5, %fsc0, %fa5; fma.rn.f32 %fa6, %ft6, %fsc1, %fa6; fma.rn.f32 %fa7, %ft7, %fsc1, %fa7;
    fma.rn.f32 %fa8, %ft8, %fsc0, %fa8; fma.rn.f32 %fa9, %ft9, %fsc0, %fa9; fma.rn.f32 %fa10, %ft10, %fsc1, %fa10; fma.rn.f32 %fa11, %ft11, %fsc1, %fa11; fma.rn.f32 %fa12, %ft12, %fsc0, %fa12; fma.rn.f32 %fa13, %ft13, %fsc0, %fa13; fma.rn.f32 %fa14, %ft14, %fsc1, %fa14; fma.rn.f32 %fa15, %ft15, %fsc1, %fa15;
    fma.rn.f32 %fa16, %ft16, %fsc0, %fa16; fma.rn.f32 %fa17, %ft17, %fsc0, %fa17; fma.rn.f32 %fa18, %ft18, %fsc1, %fa18; fma.rn.f32 %fa19, %ft19, %fsc1, %fa19; fma.rn.f32 %fa20, %ft20, %fsc0, %fa20; fma.rn.f32 %fa21, %ft21, %fsc0, %fa21; fma.rn.f32 %fa22, %ft22, %fsc1, %fa22; fma.rn.f32 %fa23, %ft23, %fsc1, %fa23;
    fma.rn.f32 %fa24, %ft24, %fsc0, %fa24; fma.rn.f32 %fa25, %ft25, %fsc0, %fa25; fma.rn.f32 %fa26, %ft26, %fsc1, %fa26; fma.rn.f32 %fa27, %ft27, %fsc1, %fa27; fma.rn.f32 %fa28, %ft28, %fsc0, %fa28; fma.rn.f32 %fa29, %ft29, %fsc0, %fa29; fma.rn.f32 %fa30, %ft30, %fsc1, %fa30; fma.rn.f32 %fa31, %ft31, %fsc1, %fa31;
    fma.rn.f32 %fa32, %ft32, %fsc0, %fa32; fma.rn.f32 %fa33, %ft33, %fsc0, %fa33; fma.rn.f32 %fa34, %ft34, %fsc1, %fa34; fma.rn.f32 %fa35, %ft35, %fsc1, %fa35; fma.rn.f32 %fa36, %ft36, %fsc0, %fa36; fma.rn.f32 %fa37, %ft37, %fsc0, %fa37; fma.rn.f32 %fa38, %ft38, %fsc1, %fa38; fma.rn.f32 %fa39, %ft39, %fsc1, %fa39;
    fma.rn.f32 %fa40, %ft40, %fsc0, %fa40; fma.rn.f32 %fa41, %ft41, %fsc0, %fa41; fma.rn.f32 %fa42, %ft42, %fsc1, %fa42; fma.rn.f32 %fa43, %ft43, %fsc1, %fa43; fma.rn.f32 %fa44, %ft44, %fsc0, %fa44; fma.rn.f32 %fa45, %ft45, %fsc0, %fa45; fma.rn.f32 %fa46, %ft46, %fsc1, %fa46; fma.rn.f32 %fa47, %ft47, %fsc1, %fa47;
    fma.rn.f32 %fa48, %ft48, %fsc0, %fa48; fma.rn.f32 %fa49, %ft49, %fsc0, %fa49; fma.rn.f32 %fa50, %ft50, %fsc1, %fa50; fma.rn.f32 %fa51, %ft51, %fsc1, %fa51; fma.rn.f32 %fa52, %ft52, %fsc0, %fa52; fma.rn.f32 %fa53, %ft53, %fsc0, %fa53; fma.rn.f32 %fa54, %ft54, %fsc1, %fa54; fma.rn.f32 %fa55, %ft55, %fsc1, %fa55;
    fma.rn.f32 %fa56, %ft56, %fsc0, %fa56; fma.rn.f32 %fa57, %ft57, %fsc0, %fa57; fma.rn.f32 %fa58, %ft58, %fsc1, %fa58; fma.rn.f32 %fa59, %ft59, %fsc1, %fa59; fma.rn.f32 %fa60, %ft60, %fsc0, %fa60; fma.rn.f32 %fa61, %ft61, %fsc0, %fa61; fma.rn.f32 %fa62, %ft62, %fsc1, %fa62; fma.rn.f32 %fa63, %ft63, %fsc1, %fa63;
    bra L_MGUF_NEXT;

L_MGUF_B32:
    // p_sub == 4 (b32: four 32-elem sub-blocks per K=128)
    wgmma.fence.sync.aligned;
    wgmma.mma_async.sync.aligned.m64n128k32.f32.e4m3.e4m3 {%ft0,%ft1,%ft2,%ft3,%ft4,%ft5,%ft6,%ft7,%ft8,%ft9,%ft10,%ft11,%ft12,%ft13,%ft14,%ft15,%ft16,%ft17,%ft18,%ft19,%ft20,%ft21,%ft22,%ft23,%ft24,%ft25,%ft26,%ft27,%ft28,%ft29,%ft30,%ft31,%ft32,%ft33,%ft34,%ft35,%ft36,%ft37,%ft38,%ft39,%ft40,%ft41,%ft42,%ft43,%ft44,%ft45,%ft46,%ft47,%ft48,%ft49,%ft50,%ft51,%ft52,%ft53,%ft54,%ft55,%ft56,%ft57,%ft58,%ft59,%ft60,%ft61,%ft62,%ft63}, %rd_da, %rd_db, 0, 1, 1;
    wgmma.commit_group.sync.aligned;
    add.u32 %r30, %r28, 1;
    setp.lt.u32 %p7, %r30, %r15;
    @!%p7 bra L_MGUF_PF32_DONE;
    selp.u64 %rd21, %rd_sx1, %rd_sx0, %p6;
    selp.u64 %rd22, %rd_sw1, %rd_sw0, %p6;
    add.u64 %rd_kbb, %rd_kbb, 128;
    add.u64 %rd20, %rd_x0, %rd_kbb; cp.async.cg.shared.global [%rd21 +     0], [%rd20], 16;
    add.u64 %rd20, %rd_x1, %rd_kbb; cp.async.cg.shared.global [%rd21 +  2048], [%rd20], 16;
    add.u64 %rd20, %rd_x2, %rd_kbb; cp.async.cg.shared.global [%rd21 +  4096], [%rd20], 16;
    add.u64 %rd20, %rd_x3, %rd_kbb; cp.async.cg.shared.global [%rd21 +  6144], [%rd20], 16;
    add.u64 %rd18, %rd_w0, %rd_kbb; cp.async.cg.shared.global [%rd22 +     0], [%rd18], 16;
    add.u64 %rd18, %rd18, %rd_ws16; cp.async.cg.shared.global [%rd22 +  2048], [%rd18], 16;
    add.u64 %rd18, %rd18, %rd_ws16; cp.async.cg.shared.global [%rd22 +  4096], [%rd18], 16;
    add.u64 %rd18, %rd18, %rd_ws16; cp.async.cg.shared.global [%rd22 +  6144], [%rd18], 16;
    add.u64 %rd18, %rd18, %rd_ws16; cp.async.cg.shared.global [%rd22 +  8192], [%rd18], 16;
    add.u64 %rd18, %rd18, %rd_ws16; cp.async.cg.shared.global [%rd22 + 10240], [%rd18], 16;
    add.u64 %rd18, %rd18, %rd_ws16; cp.async.cg.shared.global [%rd22 + 12288], [%rd18], 16;
    add.u64 %rd18, %rd18, %rd_ws16; cp.async.cg.shared.global [%rd22 + 14336], [%rd18], 16;
    cp.async.commit_group;
L_MGUF_PF32_DONE:
    ld.global.f32 %fxs0, [%rd_xs0]; add.u64 %rd_xs0, %rd_xs0, 4;
    ld.global.f32 %fxs1, [%rd_xs1]; add.u64 %rd_xs1, %rd_xs1, 4;
    mul.f32 %fsc0, %fxs0, %fws; mul.f32 %fsc1, %fxs1, %fws;
    wgmma.wait_group.sync.aligned 0;
    fma.rn.f32 %fa0, %ft0, %fsc0, %fa0; fma.rn.f32 %fa1, %ft1, %fsc0, %fa1; fma.rn.f32 %fa2, %ft2, %fsc1, %fa2; fma.rn.f32 %fa3, %ft3, %fsc1, %fa3; fma.rn.f32 %fa4, %ft4, %fsc0, %fa4; fma.rn.f32 %fa5, %ft5, %fsc0, %fa5; fma.rn.f32 %fa6, %ft6, %fsc1, %fa6; fma.rn.f32 %fa7, %ft7, %fsc1, %fa7;
    fma.rn.f32 %fa8, %ft8, %fsc0, %fa8; fma.rn.f32 %fa9, %ft9, %fsc0, %fa9; fma.rn.f32 %fa10, %ft10, %fsc1, %fa10; fma.rn.f32 %fa11, %ft11, %fsc1, %fa11; fma.rn.f32 %fa12, %ft12, %fsc0, %fa12; fma.rn.f32 %fa13, %ft13, %fsc0, %fa13; fma.rn.f32 %fa14, %ft14, %fsc1, %fa14; fma.rn.f32 %fa15, %ft15, %fsc1, %fa15;
    fma.rn.f32 %fa16, %ft16, %fsc0, %fa16; fma.rn.f32 %fa17, %ft17, %fsc0, %fa17; fma.rn.f32 %fa18, %ft18, %fsc1, %fa18; fma.rn.f32 %fa19, %ft19, %fsc1, %fa19; fma.rn.f32 %fa20, %ft20, %fsc0, %fa20; fma.rn.f32 %fa21, %ft21, %fsc0, %fa21; fma.rn.f32 %fa22, %ft22, %fsc1, %fa22; fma.rn.f32 %fa23, %ft23, %fsc1, %fa23;
    fma.rn.f32 %fa24, %ft24, %fsc0, %fa24; fma.rn.f32 %fa25, %ft25, %fsc0, %fa25; fma.rn.f32 %fa26, %ft26, %fsc1, %fa26; fma.rn.f32 %fa27, %ft27, %fsc1, %fa27; fma.rn.f32 %fa28, %ft28, %fsc0, %fa28; fma.rn.f32 %fa29, %ft29, %fsc0, %fa29; fma.rn.f32 %fa30, %ft30, %fsc1, %fa30; fma.rn.f32 %fa31, %ft31, %fsc1, %fa31;
    fma.rn.f32 %fa32, %ft32, %fsc0, %fa32; fma.rn.f32 %fa33, %ft33, %fsc0, %fa33; fma.rn.f32 %fa34, %ft34, %fsc1, %fa34; fma.rn.f32 %fa35, %ft35, %fsc1, %fa35; fma.rn.f32 %fa36, %ft36, %fsc0, %fa36; fma.rn.f32 %fa37, %ft37, %fsc0, %fa37; fma.rn.f32 %fa38, %ft38, %fsc1, %fa38; fma.rn.f32 %fa39, %ft39, %fsc1, %fa39;
    fma.rn.f32 %fa40, %ft40, %fsc0, %fa40; fma.rn.f32 %fa41, %ft41, %fsc0, %fa41; fma.rn.f32 %fa42, %ft42, %fsc1, %fa42; fma.rn.f32 %fa43, %ft43, %fsc1, %fa43; fma.rn.f32 %fa44, %ft44, %fsc0, %fa44; fma.rn.f32 %fa45, %ft45, %fsc0, %fa45; fma.rn.f32 %fa46, %ft46, %fsc1, %fa46; fma.rn.f32 %fa47, %ft47, %fsc1, %fa47;
    fma.rn.f32 %fa48, %ft48, %fsc0, %fa48; fma.rn.f32 %fa49, %ft49, %fsc0, %fa49; fma.rn.f32 %fa50, %ft50, %fsc1, %fa50; fma.rn.f32 %fa51, %ft51, %fsc1, %fa51; fma.rn.f32 %fa52, %ft52, %fsc0, %fa52; fma.rn.f32 %fa53, %ft53, %fsc0, %fa53; fma.rn.f32 %fa54, %ft54, %fsc1, %fa54; fma.rn.f32 %fa55, %ft55, %fsc1, %fa55;
    fma.rn.f32 %fa56, %ft56, %fsc0, %fa56; fma.rn.f32 %fa57, %ft57, %fsc0, %fa57; fma.rn.f32 %fa58, %ft58, %fsc1, %fa58; fma.rn.f32 %fa59, %ft59, %fsc1, %fa59; fma.rn.f32 %fa60, %ft60, %fsc0, %fa60; fma.rn.f32 %fa61, %ft61, %fsc0, %fa61; fma.rn.f32 %fa62, %ft62, %fsc1, %fa62; fma.rn.f32 %fa63, %ft63, %fsc1, %fa63;
    wgmma.fence.sync.aligned;
    add.u64 %rd_ta, %rd_da, 2; add.u64 %rd_tb, %rd_db, 2;
    wgmma.mma_async.sync.aligned.m64n128k32.f32.e4m3.e4m3 {%ft0,%ft1,%ft2,%ft3,%ft4,%ft5,%ft6,%ft7,%ft8,%ft9,%ft10,%ft11,%ft12,%ft13,%ft14,%ft15,%ft16,%ft17,%ft18,%ft19,%ft20,%ft21,%ft22,%ft23,%ft24,%ft25,%ft26,%ft27,%ft28,%ft29,%ft30,%ft31,%ft32,%ft33,%ft34,%ft35,%ft36,%ft37,%ft38,%ft39,%ft40,%ft41,%ft42,%ft43,%ft44,%ft45,%ft46,%ft47,%ft48,%ft49,%ft50,%ft51,%ft52,%ft53,%ft54,%ft55,%ft56,%ft57,%ft58,%ft59,%ft60,%ft61,%ft62,%ft63}, %rd_ta, %rd_tb, 0, 1, 1;
    wgmma.commit_group.sync.aligned;
    ld.global.f32 %fxs0, [%rd_xs0]; add.u64 %rd_xs0, %rd_xs0, 4;
    ld.global.f32 %fxs1, [%rd_xs1]; add.u64 %rd_xs1, %rd_xs1, 4;
    mul.f32 %fsc0, %fxs0, %fws; mul.f32 %fsc1, %fxs1, %fws;
    wgmma.wait_group.sync.aligned 0;
    fma.rn.f32 %fa0, %ft0, %fsc0, %fa0; fma.rn.f32 %fa1, %ft1, %fsc0, %fa1; fma.rn.f32 %fa2, %ft2, %fsc1, %fa2; fma.rn.f32 %fa3, %ft3, %fsc1, %fa3; fma.rn.f32 %fa4, %ft4, %fsc0, %fa4; fma.rn.f32 %fa5, %ft5, %fsc0, %fa5; fma.rn.f32 %fa6, %ft6, %fsc1, %fa6; fma.rn.f32 %fa7, %ft7, %fsc1, %fa7;
    fma.rn.f32 %fa8, %ft8, %fsc0, %fa8; fma.rn.f32 %fa9, %ft9, %fsc0, %fa9; fma.rn.f32 %fa10, %ft10, %fsc1, %fa10; fma.rn.f32 %fa11, %ft11, %fsc1, %fa11; fma.rn.f32 %fa12, %ft12, %fsc0, %fa12; fma.rn.f32 %fa13, %ft13, %fsc0, %fa13; fma.rn.f32 %fa14, %ft14, %fsc1, %fa14; fma.rn.f32 %fa15, %ft15, %fsc1, %fa15;
    fma.rn.f32 %fa16, %ft16, %fsc0, %fa16; fma.rn.f32 %fa17, %ft17, %fsc0, %fa17; fma.rn.f32 %fa18, %ft18, %fsc1, %fa18; fma.rn.f32 %fa19, %ft19, %fsc1, %fa19; fma.rn.f32 %fa20, %ft20, %fsc0, %fa20; fma.rn.f32 %fa21, %ft21, %fsc0, %fa21; fma.rn.f32 %fa22, %ft22, %fsc1, %fa22; fma.rn.f32 %fa23, %ft23, %fsc1, %fa23;
    fma.rn.f32 %fa24, %ft24, %fsc0, %fa24; fma.rn.f32 %fa25, %ft25, %fsc0, %fa25; fma.rn.f32 %fa26, %ft26, %fsc1, %fa26; fma.rn.f32 %fa27, %ft27, %fsc1, %fa27; fma.rn.f32 %fa28, %ft28, %fsc0, %fa28; fma.rn.f32 %fa29, %ft29, %fsc0, %fa29; fma.rn.f32 %fa30, %ft30, %fsc1, %fa30; fma.rn.f32 %fa31, %ft31, %fsc1, %fa31;
    fma.rn.f32 %fa32, %ft32, %fsc0, %fa32; fma.rn.f32 %fa33, %ft33, %fsc0, %fa33; fma.rn.f32 %fa34, %ft34, %fsc1, %fa34; fma.rn.f32 %fa35, %ft35, %fsc1, %fa35; fma.rn.f32 %fa36, %ft36, %fsc0, %fa36; fma.rn.f32 %fa37, %ft37, %fsc0, %fa37; fma.rn.f32 %fa38, %ft38, %fsc1, %fa38; fma.rn.f32 %fa39, %ft39, %fsc1, %fa39;
    fma.rn.f32 %fa40, %ft40, %fsc0, %fa40; fma.rn.f32 %fa41, %ft41, %fsc0, %fa41; fma.rn.f32 %fa42, %ft42, %fsc1, %fa42; fma.rn.f32 %fa43, %ft43, %fsc1, %fa43; fma.rn.f32 %fa44, %ft44, %fsc0, %fa44; fma.rn.f32 %fa45, %ft45, %fsc0, %fa45; fma.rn.f32 %fa46, %ft46, %fsc1, %fa46; fma.rn.f32 %fa47, %ft47, %fsc1, %fa47;
    fma.rn.f32 %fa48, %ft48, %fsc0, %fa48; fma.rn.f32 %fa49, %ft49, %fsc0, %fa49; fma.rn.f32 %fa50, %ft50, %fsc1, %fa50; fma.rn.f32 %fa51, %ft51, %fsc1, %fa51; fma.rn.f32 %fa52, %ft52, %fsc0, %fa52; fma.rn.f32 %fa53, %ft53, %fsc0, %fa53; fma.rn.f32 %fa54, %ft54, %fsc1, %fa54; fma.rn.f32 %fa55, %ft55, %fsc1, %fa55;
    fma.rn.f32 %fa56, %ft56, %fsc0, %fa56; fma.rn.f32 %fa57, %ft57, %fsc0, %fa57; fma.rn.f32 %fa58, %ft58, %fsc1, %fa58; fma.rn.f32 %fa59, %ft59, %fsc1, %fa59; fma.rn.f32 %fa60, %ft60, %fsc0, %fa60; fma.rn.f32 %fa61, %ft61, %fsc0, %fa61; fma.rn.f32 %fa62, %ft62, %fsc1, %fa62; fma.rn.f32 %fa63, %ft63, %fsc1, %fa63;
    wgmma.fence.sync.aligned;
    add.u64 %rd_ta, %rd_da, 4; add.u64 %rd_tb, %rd_db, 4;
    wgmma.mma_async.sync.aligned.m64n128k32.f32.e4m3.e4m3 {%ft0,%ft1,%ft2,%ft3,%ft4,%ft5,%ft6,%ft7,%ft8,%ft9,%ft10,%ft11,%ft12,%ft13,%ft14,%ft15,%ft16,%ft17,%ft18,%ft19,%ft20,%ft21,%ft22,%ft23,%ft24,%ft25,%ft26,%ft27,%ft28,%ft29,%ft30,%ft31,%ft32,%ft33,%ft34,%ft35,%ft36,%ft37,%ft38,%ft39,%ft40,%ft41,%ft42,%ft43,%ft44,%ft45,%ft46,%ft47,%ft48,%ft49,%ft50,%ft51,%ft52,%ft53,%ft54,%ft55,%ft56,%ft57,%ft58,%ft59,%ft60,%ft61,%ft62,%ft63}, %rd_ta, %rd_tb, 0, 1, 1;
    wgmma.commit_group.sync.aligned;
    ld.global.f32 %fxs0, [%rd_xs0]; add.u64 %rd_xs0, %rd_xs0, 4;
    ld.global.f32 %fxs1, [%rd_xs1]; add.u64 %rd_xs1, %rd_xs1, 4;
    mul.f32 %fsc0, %fxs0, %fws; mul.f32 %fsc1, %fxs1, %fws;
    wgmma.wait_group.sync.aligned 0;
    fma.rn.f32 %fa0, %ft0, %fsc0, %fa0; fma.rn.f32 %fa1, %ft1, %fsc0, %fa1; fma.rn.f32 %fa2, %ft2, %fsc1, %fa2; fma.rn.f32 %fa3, %ft3, %fsc1, %fa3; fma.rn.f32 %fa4, %ft4, %fsc0, %fa4; fma.rn.f32 %fa5, %ft5, %fsc0, %fa5; fma.rn.f32 %fa6, %ft6, %fsc1, %fa6; fma.rn.f32 %fa7, %ft7, %fsc1, %fa7;
    fma.rn.f32 %fa8, %ft8, %fsc0, %fa8; fma.rn.f32 %fa9, %ft9, %fsc0, %fa9; fma.rn.f32 %fa10, %ft10, %fsc1, %fa10; fma.rn.f32 %fa11, %ft11, %fsc1, %fa11; fma.rn.f32 %fa12, %ft12, %fsc0, %fa12; fma.rn.f32 %fa13, %ft13, %fsc0, %fa13; fma.rn.f32 %fa14, %ft14, %fsc1, %fa14; fma.rn.f32 %fa15, %ft15, %fsc1, %fa15;
    fma.rn.f32 %fa16, %ft16, %fsc0, %fa16; fma.rn.f32 %fa17, %ft17, %fsc0, %fa17; fma.rn.f32 %fa18, %ft18, %fsc1, %fa18; fma.rn.f32 %fa19, %ft19, %fsc1, %fa19; fma.rn.f32 %fa20, %ft20, %fsc0, %fa20; fma.rn.f32 %fa21, %ft21, %fsc0, %fa21; fma.rn.f32 %fa22, %ft22, %fsc1, %fa22; fma.rn.f32 %fa23, %ft23, %fsc1, %fa23;
    fma.rn.f32 %fa24, %ft24, %fsc0, %fa24; fma.rn.f32 %fa25, %ft25, %fsc0, %fa25; fma.rn.f32 %fa26, %ft26, %fsc1, %fa26; fma.rn.f32 %fa27, %ft27, %fsc1, %fa27; fma.rn.f32 %fa28, %ft28, %fsc0, %fa28; fma.rn.f32 %fa29, %ft29, %fsc0, %fa29; fma.rn.f32 %fa30, %ft30, %fsc1, %fa30; fma.rn.f32 %fa31, %ft31, %fsc1, %fa31;
    fma.rn.f32 %fa32, %ft32, %fsc0, %fa32; fma.rn.f32 %fa33, %ft33, %fsc0, %fa33; fma.rn.f32 %fa34, %ft34, %fsc1, %fa34; fma.rn.f32 %fa35, %ft35, %fsc1, %fa35; fma.rn.f32 %fa36, %ft36, %fsc0, %fa36; fma.rn.f32 %fa37, %ft37, %fsc0, %fa37; fma.rn.f32 %fa38, %ft38, %fsc1, %fa38; fma.rn.f32 %fa39, %ft39, %fsc1, %fa39;
    fma.rn.f32 %fa40, %ft40, %fsc0, %fa40; fma.rn.f32 %fa41, %ft41, %fsc0, %fa41; fma.rn.f32 %fa42, %ft42, %fsc1, %fa42; fma.rn.f32 %fa43, %ft43, %fsc1, %fa43; fma.rn.f32 %fa44, %ft44, %fsc0, %fa44; fma.rn.f32 %fa45, %ft45, %fsc0, %fa45; fma.rn.f32 %fa46, %ft46, %fsc1, %fa46; fma.rn.f32 %fa47, %ft47, %fsc1, %fa47;
    fma.rn.f32 %fa48, %ft48, %fsc0, %fa48; fma.rn.f32 %fa49, %ft49, %fsc0, %fa49; fma.rn.f32 %fa50, %ft50, %fsc1, %fa50; fma.rn.f32 %fa51, %ft51, %fsc1, %fa51; fma.rn.f32 %fa52, %ft52, %fsc0, %fa52; fma.rn.f32 %fa53, %ft53, %fsc0, %fa53; fma.rn.f32 %fa54, %ft54, %fsc1, %fa54; fma.rn.f32 %fa55, %ft55, %fsc1, %fa55;
    fma.rn.f32 %fa56, %ft56, %fsc0, %fa56; fma.rn.f32 %fa57, %ft57, %fsc0, %fa57; fma.rn.f32 %fa58, %ft58, %fsc1, %fa58; fma.rn.f32 %fa59, %ft59, %fsc1, %fa59; fma.rn.f32 %fa60, %ft60, %fsc0, %fa60; fma.rn.f32 %fa61, %ft61, %fsc0, %fa61; fma.rn.f32 %fa62, %ft62, %fsc1, %fa62; fma.rn.f32 %fa63, %ft63, %fsc1, %fa63;
    wgmma.fence.sync.aligned;
    add.u64 %rd_ta, %rd_da, 6; add.u64 %rd_tb, %rd_db, 6;
    wgmma.mma_async.sync.aligned.m64n128k32.f32.e4m3.e4m3 {%ft0,%ft1,%ft2,%ft3,%ft4,%ft5,%ft6,%ft7,%ft8,%ft9,%ft10,%ft11,%ft12,%ft13,%ft14,%ft15,%ft16,%ft17,%ft18,%ft19,%ft20,%ft21,%ft22,%ft23,%ft24,%ft25,%ft26,%ft27,%ft28,%ft29,%ft30,%ft31,%ft32,%ft33,%ft34,%ft35,%ft36,%ft37,%ft38,%ft39,%ft40,%ft41,%ft42,%ft43,%ft44,%ft45,%ft46,%ft47,%ft48,%ft49,%ft50,%ft51,%ft52,%ft53,%ft54,%ft55,%ft56,%ft57,%ft58,%ft59,%ft60,%ft61,%ft62,%ft63}, %rd_ta, %rd_tb, 0, 1, 1;
    wgmma.commit_group.sync.aligned;
    ld.global.f32 %fxs0, [%rd_xs0]; add.u64 %rd_xs0, %rd_xs0, 4;
    ld.global.f32 %fxs1, [%rd_xs1]; add.u64 %rd_xs1, %rd_xs1, 4;
    mul.f32 %fsc0, %fxs0, %fws; mul.f32 %fsc1, %fxs1, %fws;
    wgmma.wait_group.sync.aligned 0;
    fma.rn.f32 %fa0, %ft0, %fsc0, %fa0; fma.rn.f32 %fa1, %ft1, %fsc0, %fa1; fma.rn.f32 %fa2, %ft2, %fsc1, %fa2; fma.rn.f32 %fa3, %ft3, %fsc1, %fa3; fma.rn.f32 %fa4, %ft4, %fsc0, %fa4; fma.rn.f32 %fa5, %ft5, %fsc0, %fa5; fma.rn.f32 %fa6, %ft6, %fsc1, %fa6; fma.rn.f32 %fa7, %ft7, %fsc1, %fa7;
    fma.rn.f32 %fa8, %ft8, %fsc0, %fa8; fma.rn.f32 %fa9, %ft9, %fsc0, %fa9; fma.rn.f32 %fa10, %ft10, %fsc1, %fa10; fma.rn.f32 %fa11, %ft11, %fsc1, %fa11; fma.rn.f32 %fa12, %ft12, %fsc0, %fa12; fma.rn.f32 %fa13, %ft13, %fsc0, %fa13; fma.rn.f32 %fa14, %ft14, %fsc1, %fa14; fma.rn.f32 %fa15, %ft15, %fsc1, %fa15;
    fma.rn.f32 %fa16, %ft16, %fsc0, %fa16; fma.rn.f32 %fa17, %ft17, %fsc0, %fa17; fma.rn.f32 %fa18, %ft18, %fsc1, %fa18; fma.rn.f32 %fa19, %ft19, %fsc1, %fa19; fma.rn.f32 %fa20, %ft20, %fsc0, %fa20; fma.rn.f32 %fa21, %ft21, %fsc0, %fa21; fma.rn.f32 %fa22, %ft22, %fsc1, %fa22; fma.rn.f32 %fa23, %ft23, %fsc1, %fa23;
    fma.rn.f32 %fa24, %ft24, %fsc0, %fa24; fma.rn.f32 %fa25, %ft25, %fsc0, %fa25; fma.rn.f32 %fa26, %ft26, %fsc1, %fa26; fma.rn.f32 %fa27, %ft27, %fsc1, %fa27; fma.rn.f32 %fa28, %ft28, %fsc0, %fa28; fma.rn.f32 %fa29, %ft29, %fsc0, %fa29; fma.rn.f32 %fa30, %ft30, %fsc1, %fa30; fma.rn.f32 %fa31, %ft31, %fsc1, %fa31;
    fma.rn.f32 %fa32, %ft32, %fsc0, %fa32; fma.rn.f32 %fa33, %ft33, %fsc0, %fa33; fma.rn.f32 %fa34, %ft34, %fsc1, %fa34; fma.rn.f32 %fa35, %ft35, %fsc1, %fa35; fma.rn.f32 %fa36, %ft36, %fsc0, %fa36; fma.rn.f32 %fa37, %ft37, %fsc0, %fa37; fma.rn.f32 %fa38, %ft38, %fsc1, %fa38; fma.rn.f32 %fa39, %ft39, %fsc1, %fa39;
    fma.rn.f32 %fa40, %ft40, %fsc0, %fa40; fma.rn.f32 %fa41, %ft41, %fsc0, %fa41; fma.rn.f32 %fa42, %ft42, %fsc1, %fa42; fma.rn.f32 %fa43, %ft43, %fsc1, %fa43; fma.rn.f32 %fa44, %ft44, %fsc0, %fa44; fma.rn.f32 %fa45, %ft45, %fsc0, %fa45; fma.rn.f32 %fa46, %ft46, %fsc1, %fa46; fma.rn.f32 %fa47, %ft47, %fsc1, %fa47;
    fma.rn.f32 %fa48, %ft48, %fsc0, %fa48; fma.rn.f32 %fa49, %ft49, %fsc0, %fa49; fma.rn.f32 %fa50, %ft50, %fsc1, %fa50; fma.rn.f32 %fa51, %ft51, %fsc1, %fa51; fma.rn.f32 %fa52, %ft52, %fsc0, %fa52; fma.rn.f32 %fa53, %ft53, %fsc0, %fa53; fma.rn.f32 %fa54, %ft54, %fsc1, %fa54; fma.rn.f32 %fa55, %ft55, %fsc1, %fa55;
    fma.rn.f32 %fa56, %ft56, %fsc0, %fa56; fma.rn.f32 %fa57, %ft57, %fsc0, %fa57; fma.rn.f32 %fa58, %ft58, %fsc1, %fa58; fma.rn.f32 %fa59, %ft59, %fsc1, %fa59; fma.rn.f32 %fa60, %ft60, %fsc0, %fa60; fma.rn.f32 %fa61, %ft61, %fsc0, %fa61; fma.rn.f32 %fa62, %ft62, %fsc1, %fa62; fma.rn.f32 %fa63, %ft63, %fsc1, %fa63;

L_MGUF_NEXT:
    add.u32 %r28, %r28, 1;
    setp.lt.u32 %p2, %r28, %r15;
    @!%p2 bra L_MGUF_ST;
    cp.async.wait_group 0;
    bar.sync 0;
    fence.proxy.async.shared::cta;
    bra L_MGUF_KB;

L_MGUF_ST:
    @%p0 st.global.v2.f32 [%rd_o0 +   0], {%fa0, %fa1}; @%p1 st.global.v2.f32 [%rd_o1 +   0], {%fa2, %fa3};
    @%p0 st.global.v2.f32 [%rd_o0 +  32], {%fa4, %fa5}; @%p1 st.global.v2.f32 [%rd_o1 +  32], {%fa6, %fa7};
    @%p0 st.global.v2.f32 [%rd_o0 +  64], {%fa8, %fa9}; @%p1 st.global.v2.f32 [%rd_o1 +  64], {%fa10, %fa11};
    @%p0 st.global.v2.f32 [%rd_o0 +  96], {%fa12, %fa13}; @%p1 st.global.v2.f32 [%rd_o1 +  96], {%fa14, %fa15};
    @%p0 st.global.v2.f32 [%rd_o0 + 128], {%fa16, %fa17}; @%p1 st.global.v2.f32 [%rd_o1 + 128], {%fa18, %fa19};
    @%p0 st.global.v2.f32 [%rd_o0 + 160], {%fa20, %fa21}; @%p1 st.global.v2.f32 [%rd_o1 + 160], {%fa22, %fa23};
    @%p0 st.global.v2.f32 [%rd_o0 + 192], {%fa24, %fa25}; @%p1 st.global.v2.f32 [%rd_o1 + 192], {%fa26, %fa27};
    @%p0 st.global.v2.f32 [%rd_o0 + 224], {%fa28, %fa29}; @%p1 st.global.v2.f32 [%rd_o1 + 224], {%fa30, %fa31};
    @%p0 st.global.v2.f32 [%rd_o0 + 256], {%fa32, %fa33}; @%p1 st.global.v2.f32 [%rd_o1 + 256], {%fa34, %fa35};
    @%p0 st.global.v2.f32 [%rd_o0 + 288], {%fa36, %fa37}; @%p1 st.global.v2.f32 [%rd_o1 + 288], {%fa38, %fa39};
    @%p0 st.global.v2.f32 [%rd_o0 + 320], {%fa40, %fa41}; @%p1 st.global.v2.f32 [%rd_o1 + 320], {%fa42, %fa43};
    @%p0 st.global.v2.f32 [%rd_o0 + 352], {%fa44, %fa45}; @%p1 st.global.v2.f32 [%rd_o1 + 352], {%fa46, %fa47};
    @%p0 st.global.v2.f32 [%rd_o0 + 384], {%fa48, %fa49}; @%p1 st.global.v2.f32 [%rd_o1 + 384], {%fa50, %fa51};
    @%p0 st.global.v2.f32 [%rd_o0 + 416], {%fa52, %fa53}; @%p1 st.global.v2.f32 [%rd_o1 + 416], {%fa54, %fa55};
    @%p0 st.global.v2.f32 [%rd_o0 + 448], {%fa56, %fa57}; @%p1 st.global.v2.f32 [%rd_o1 + 448], {%fa58, %fa59};
    @%p0 st.global.v2.f32 [%rd_o0 + 480], {%fa60, %fa61}; @%p1 st.global.v2.f32 [%rd_o1 + 480], {%fa62, %fa63};
    bar.sync 0;
    add.u32 %r36, %r36, %r41;
    bra L_MGUF_TB;

L_MGUF_EXIT:
    ret;
}

.visible .entry q4_wgmma_fp8_moe_down_fine(
    .param .u64 p_act_q,
    .param .u64 p_act_s,
    .param .u64 p_slab,
    .param .u64 p_pairs,
    .param .u64 p_wts,
    .param .u64 p_cnt,
    .param .u64 p_tmp_out,
    .param .u64 p_stride,
    .param .u32 p_off_dw,
    .param .u32 p_off_ds,
    .param .u32 p_H,
    .param .u32 p_I,
    .param .u32 p_max_m,
    .param .u32 p_sub
)
{
    .shared .align 1024 .b8  s_x[16384];
    .shared .align 1024 .b8  s_w[32768];

    .reg .pred %p<14>;
    .reg .u32  %r<45>;
    .reg .u64  %rd<24>, %rd_x0, %rd_x1, %rd_x2, %rd_x3, %rd_w0, %rd_ws16, %rd_ds0;
    .reg .u64  %rd_da0, %rd_da1, %rd_db0, %rd_db1, %rd_da, %rd_db, %rd_ta, %rd_tb;
    .reg .u64  %rd_sx0, %rd_sx1, %rd_sw0, %rd_sw1, %rd_o0, %rd_o1, %rd_xs0, %rd_xs1, %rd_kbb;
    .reg .u64  %rd_stok, %rd_swt, %rd_pb, %rd_wb;
    .reg .f32  %fa<64>, %ft<64>, %fx<4>, %fxs0, %fxs1, %fws, %fsc0, %fsc1, %fwt0, %fwt1;

    ld.param.u64 %rd0, [p_act_q];
    ld.param.u64 %rd1, [p_act_s];
    ld.param.u64 %rd2, [p_slab];
    ld.param.u64 %rd3, [p_pairs];
    ld.param.u64 %rd4, [p_cnt];
    ld.param.u64 %rd6, [p_stride];
    ld.param.u32 %r14, [p_max_m];
    ld.param.u32 %r42, [p_sub];

    mov.u32 %r30, %ctaid.y;
    add.u32 %r31, %r30, 256;
    cvt.u64.u32 %rd7, %r31; shl.b64 %rd7, %rd7, 2; add.u64 %rd7, %rd4, %rd7;
    ld.global.u32 %r32, [%rd7];
    setp.ge.u32 %p0, %r32, 256;
    @%p0 bra L_MDF_EXIT;
    cvt.u64.u32 %rd7, %r32; shl.b64 %rd7, %rd7, 2; add.u64 %rd7, %rd4, %rd7;
    ld.global.u32 %r33, [%rd7];
    setp.eq.u32 %p0, %r33, 0;
    @%p0 bra L_MDF_EXIT;

    mov.u32 %r6, %ctaid.x; shl.b32 %r6, %r6, 7;
    ld.param.u64 %rd5, [p_tmp_out];
    ld.param.u32 %r11, [p_H];
    ld.param.u32 %r12, [p_I];
    ld.param.u32 %r34, [p_off_dw];
    ld.param.u32 %r35, [p_off_ds];
    ld.param.u64 %rd_wb, [p_wts];
    mul.wide.u32 %rd8, %r32, %r14; shl.b64 %rd8, %rd8, 2; add.u64 %rd_wb, %rd_wb, %rd8;

    mov.u32 %r0, %tid.x;
    shr.u32 %r2, %r0, 5;
    and.b32 %r3, %r0, 31;
    shr.u32 %r4, %r3, 2;
    and.b32 %r5, %r3, 3;
    shr.u32 %r15, %r12, 7;
    mul.lo.u32 %r43, %r15, %r42;
    setp.eq.u32 %p13, %r42, 2;

    and.b32 %r16, %r0, 7;
    shr.u32 %r17, %r0, 3;
    and.b32 %r18, %r17, 7; xor.b32 %r18, %r16, %r18;
    shl.b32 %r19, %r17, 7; shl.b32 %r18, %r18, 4; add.u32 %r19, %r19, %r18;
    shl.b32 %r20, %r16, 4; cvt.u64.u32 %rd9, %r20;

    cvt.u64.u32 %rd7, %r32; mul.lo.u64 %rd7, %rd7, %rd6; add.u64 %rd7, %rd2, %rd7;
    cvt.u64.u32 %rd8, %r34; add.u64 %rd_w0, %rd7, %rd8;
    cvt.u64.u32 %rd8, %r35; add.u64 %rd_ds0, %rd7, %rd8;

    add.u32 %r22, %r6, %r17;
    mul.wide.u32 %rd8, %r22, %r12; add.u64 %rd8, %rd8, %rd9; add.u64 %rd_w0, %rd_w0, %rd8;
    cvt.u64.u32 %rd_ws16, %r12; shl.b64 %rd_ws16, %rd_ws16, 4;

    shr.u32 %r25, %r6, 7; mul.wide.u32 %rd8, %r25, %r15; shl.b64 %rd8, %rd8, 2; add.u64 %rd_ds0, %rd_ds0, %rd8;
    mul.wide.u32 %rd8, %r32, %r14; shl.b64 %rd8, %rd8, 2; add.u64 %rd_pb, %rd3, %rd8;

    mov.u64 %rd10, s_x; cvt.u64.u32 %rd11, %r19; add.u64 %rd_sx0, %rd10, %rd11; add.u64 %rd_sx1, %rd_sx0, 8192;
    and.b64 %rd_da0, %rd10, 0x3FFFF; shr.b64 %rd_da0, %rd_da0, 4; or.b64 %rd_da0, %rd_da0, 0x4000004000010000;
    add.u64 %rd_da1, %rd_da0, 512;

    mov.u64 %rd10, s_w; add.u64 %rd_sw0, %rd10, %rd11; add.u64 %rd_sw1, %rd_sw0, 16384;
    and.b64 %rd_db0, %rd10, 0x3FFFF; shr.b64 %rd_db0, %rd_db0, 4; or.b64 %rd_db0, %rd_db0, 0x4000004000010000;
    add.u64 %rd_db1, %rd_db0, 1024;

    mov.u64 %rd_stok, s_w;
    add.u64 %rd_swt, %rd_stok, 256;
    shl.b32 %r23, %r2, 4; add.u32 %r23, %r23, %r4;
    add.u32 %r24, %r23, 8;
    shl.b32 %r26, %r5, 1; add.u32 %r26, %r6, %r26;

    mov.u32 %r36, %ctaid.z; shl.b32 %r36, %r36, 6;
    mov.u32 %r41, %nctaid.z; shl.b32 %r41, %r41, 6;
L_MDF_TB:
    setp.ge.u32 %p0, %r36, %r33;
    @%p0 bra L_MDF_EXIT;
    sub.u32 %r37, %r33, %r36; min.u32 %r37, %r37, 64;
    sub.u32 %r38, %r37, 1;

    setp.lt.u32 %p1, %r0, 64;
    @!%p1 bra L_MDF_PT_DONE;
    min.u32 %r25, %r0, %r38; add.u32 %r25, %r36, %r25;
    cvt.u64.u32 %rd15, %r25; shl.b64 %rd15, %rd15, 2;
    add.u64 %rd16, %rd_pb, %rd15; ld.global.u32 %r27, [%rd16];
    cvt.u64.u32 %rd14, %r0; shl.b64 %rd14, %rd14, 2;
    add.u64 %rd16, %rd_stok, %rd14; st.shared.u32 [%rd16], %r27;
    add.u64 %rd16, %rd_wb, %rd15; ld.global.f32 %fx0, [%rd16];
    add.u64 %rd16, %rd_swt, %rd14; st.shared.f32 [%rd16], %fx0;
L_MDF_PT_DONE:
    bar.sync 0;
    cvt.u64.u32 %rd14, %r17; shl.b64 %rd14, %rd14, 2; add.u64 %rd14, %rd_stok, %rd14;
    ld.shared.u32 %r21, [%rd14 +   0]; mul.wide.u32 %rd_x0, %r21, %r12; add.u64 %rd_x0, %rd_x0, %rd9; add.u64 %rd_x0, %rd0, %rd_x0;
    ld.shared.u32 %r21, [%rd14 +  64]; mul.wide.u32 %rd_x1, %r21, %r12; add.u64 %rd_x1, %rd_x1, %rd9; add.u64 %rd_x1, %rd0, %rd_x1;
    ld.shared.u32 %r21, [%rd14 + 128]; mul.wide.u32 %rd_x2, %r21, %r12; add.u64 %rd_x2, %rd_x2, %rd9; add.u64 %rd_x2, %rd0, %rd_x2;
    ld.shared.u32 %r21, [%rd14 + 192]; mul.wide.u32 %rd_x3, %r21, %r12; add.u64 %rd_x3, %rd_x3, %rd9; add.u64 %rd_x3, %rd0, %rd_x3;
    setp.lt.u32 %p0, %r23, %r37;
    setp.lt.u32 %p1, %r24, %r37;
    cvt.u64.u32 %rd14, %r23; shl.b64 %rd14, %rd14, 2; add.u64 %rd14, %rd_stok, %rd14; ld.shared.u32 %r27, [%rd14];
    cvt.u64.u32 %rd14, %r24; shl.b64 %rd14, %rd14, 2; add.u64 %rd14, %rd_stok, %rd14; ld.shared.u32 %r29, [%rd14];

    cvt.u64.u32 %rd15, %r26;
    mul.wide.u32 %rd_o0, %r27, %r11; add.u64 %rd_o0, %rd_o0, %rd15; shl.b64 %rd_o0, %rd_o0, 2; add.u64 %rd_o0, %rd5, %rd_o0;
    mul.wide.u32 %rd_o1, %r29, %r11; add.u64 %rd_o1, %rd_o1, %rd15; shl.b64 %rd_o1, %rd_o1, 2; add.u64 %rd_o1, %rd5, %rd_o1;

    mov.u32 %r21, %r27; mul.wide.u32 %rd_xs0, %r21, %r43; shl.b64 %rd_xs0, %rd_xs0, 2; add.u64 %rd_xs0, %rd1, %rd_xs0;
    mov.u32 %r21, %r29; mul.wide.u32 %rd_xs1, %r21, %r43; shl.b64 %rd_xs1, %rd_xs1, 2; add.u64 %rd_xs1, %rd1, %rd_xs1;
    cvt.u64.u32 %rd14, %r23; shl.b64 %rd14, %rd14, 2; add.u64 %rd16, %rd_swt, %rd14; ld.shared.f32 %fwt0, [%rd16];
    cvt.u64.u32 %rd14, %r24; shl.b64 %rd14, %rd14, 2; add.u64 %rd16, %rd_swt, %rd14; ld.shared.f32 %fwt1, [%rd16];
    bar.sync 0;

    mov.f32 %fa0, 0.0; mov.f32 %fa1, 0.0; mov.f32 %fa2, 0.0; mov.f32 %fa3, 0.0; mov.f32 %fa4, 0.0; mov.f32 %fa5, 0.0; mov.f32 %fa6, 0.0; mov.f32 %fa7, 0.0;
    mov.f32 %fa8, 0.0; mov.f32 %fa9, 0.0; mov.f32 %fa10, 0.0; mov.f32 %fa11, 0.0; mov.f32 %fa12, 0.0; mov.f32 %fa13, 0.0; mov.f32 %fa14, 0.0; mov.f32 %fa15, 0.0;
    mov.f32 %fa16, 0.0; mov.f32 %fa17, 0.0; mov.f32 %fa18, 0.0; mov.f32 %fa19, 0.0; mov.f32 %fa20, 0.0; mov.f32 %fa21, 0.0; mov.f32 %fa22, 0.0; mov.f32 %fa23, 0.0;
    mov.f32 %fa24, 0.0; mov.f32 %fa25, 0.0; mov.f32 %fa26, 0.0; mov.f32 %fa27, 0.0; mov.f32 %fa28, 0.0; mov.f32 %fa29, 0.0; mov.f32 %fa30, 0.0; mov.f32 %fa31, 0.0;
    mov.f32 %fa32, 0.0; mov.f32 %fa33, 0.0; mov.f32 %fa34, 0.0; mov.f32 %fa35, 0.0; mov.f32 %fa36, 0.0; mov.f32 %fa37, 0.0; mov.f32 %fa38, 0.0; mov.f32 %fa39, 0.0;
    mov.f32 %fa40, 0.0; mov.f32 %fa41, 0.0; mov.f32 %fa42, 0.0; mov.f32 %fa43, 0.0; mov.f32 %fa44, 0.0; mov.f32 %fa45, 0.0; mov.f32 %fa46, 0.0; mov.f32 %fa47, 0.0;
    mov.f32 %fa48, 0.0; mov.f32 %fa49, 0.0; mov.f32 %fa50, 0.0; mov.f32 %fa51, 0.0; mov.f32 %fa52, 0.0; mov.f32 %fa53, 0.0; mov.f32 %fa54, 0.0; mov.f32 %fa55, 0.0;
    mov.f32 %fa56, 0.0; mov.f32 %fa57, 0.0; mov.f32 %fa58, 0.0; mov.f32 %fa59, 0.0; mov.f32 %fa60, 0.0; mov.f32 %fa61, 0.0; mov.f32 %fa62, 0.0; mov.f32 %fa63, 0.0;

    mov.u64 %rd8, %rd_ds0;
    mov.u64 %rd_kbb, 0;
    add.u64 %rd18, %rd_w0, %rd_kbb; cp.async.cg.shared.global [%rd_sw0 +     0], [%rd18], 16;
    add.u64 %rd18, %rd18, %rd_ws16; cp.async.cg.shared.global [%rd_sw0 +  2048], [%rd18], 16;
    add.u64 %rd18, %rd18, %rd_ws16; cp.async.cg.shared.global [%rd_sw0 +  4096], [%rd18], 16;
    add.u64 %rd18, %rd18, %rd_ws16; cp.async.cg.shared.global [%rd_sw0 +  6144], [%rd18], 16;
    add.u64 %rd18, %rd18, %rd_ws16; cp.async.cg.shared.global [%rd_sw0 +  8192], [%rd18], 16;
    add.u64 %rd18, %rd18, %rd_ws16; cp.async.cg.shared.global [%rd_sw0 + 10240], [%rd18], 16;
    add.u64 %rd18, %rd18, %rd_ws16; cp.async.cg.shared.global [%rd_sw0 + 12288], [%rd18], 16;
    add.u64 %rd18, %rd18, %rd_ws16; cp.async.cg.shared.global [%rd_sw0 + 14336], [%rd18], 16;
    add.u64 %rd20, %rd_x0, %rd_kbb; cp.async.cg.shared.global [%rd_sx0 +     0], [%rd20], 16;
    add.u64 %rd20, %rd_x1, %rd_kbb; cp.async.cg.shared.global [%rd_sx0 +  2048], [%rd20], 16;
    add.u64 %rd20, %rd_x2, %rd_kbb; cp.async.cg.shared.global [%rd_sx0 +  4096], [%rd20], 16;
    add.u64 %rd20, %rd_x3, %rd_kbb; cp.async.cg.shared.global [%rd_sx0 +  6144], [%rd20], 16;
    cp.async.commit_group;
    cp.async.wait_group 0;
    bar.sync 0;
    fence.proxy.async.shared::cta;

    mov.u32 %r28, 0;
L_MDF_KB:
    and.b32 %r29, %r28, 1;
    setp.eq.u32 %p6, %r29, 0;
    selp.u64 %rd_da, %rd_da0, %rd_da1, %p6;
    selp.u64 %rd_db, %rd_db0, %rd_db1, %p6;
    ld.global.nc.f32 %fws, [%rd8]; add.u64 %rd8, %rd8, 4;

    @!%p13 bra L_MDF_B32;
    // p_sub == 2 (b64: two 64-elem sub-blocks per K=128)
    wgmma.fence.sync.aligned;
    wgmma.mma_async.sync.aligned.m64n128k32.f32.e4m3.e4m3 {%ft0,%ft1,%ft2,%ft3,%ft4,%ft5,%ft6,%ft7,%ft8,%ft9,%ft10,%ft11,%ft12,%ft13,%ft14,%ft15,%ft16,%ft17,%ft18,%ft19,%ft20,%ft21,%ft22,%ft23,%ft24,%ft25,%ft26,%ft27,%ft28,%ft29,%ft30,%ft31,%ft32,%ft33,%ft34,%ft35,%ft36,%ft37,%ft38,%ft39,%ft40,%ft41,%ft42,%ft43,%ft44,%ft45,%ft46,%ft47,%ft48,%ft49,%ft50,%ft51,%ft52,%ft53,%ft54,%ft55,%ft56,%ft57,%ft58,%ft59,%ft60,%ft61,%ft62,%ft63}, %rd_da, %rd_db, 0, 1, 1;
    add.u64 %rd_ta, %rd_da, 2; add.u64 %rd_tb, %rd_db, 2;
    wgmma.mma_async.sync.aligned.m64n128k32.f32.e4m3.e4m3 {%ft0,%ft1,%ft2,%ft3,%ft4,%ft5,%ft6,%ft7,%ft8,%ft9,%ft10,%ft11,%ft12,%ft13,%ft14,%ft15,%ft16,%ft17,%ft18,%ft19,%ft20,%ft21,%ft22,%ft23,%ft24,%ft25,%ft26,%ft27,%ft28,%ft29,%ft30,%ft31,%ft32,%ft33,%ft34,%ft35,%ft36,%ft37,%ft38,%ft39,%ft40,%ft41,%ft42,%ft43,%ft44,%ft45,%ft46,%ft47,%ft48,%ft49,%ft50,%ft51,%ft52,%ft53,%ft54,%ft55,%ft56,%ft57,%ft58,%ft59,%ft60,%ft61,%ft62,%ft63}, %rd_ta, %rd_tb, 1, 1, 1;
    wgmma.commit_group.sync.aligned;
    add.u32 %r30, %r28, 1;
    setp.lt.u32 %p7, %r30, %r15;
    @!%p7 bra L_MDF_PF64_DONE;
    selp.u64 %rd21, %rd_sx1, %rd_sx0, %p6;
    selp.u64 %rd22, %rd_sw1, %rd_sw0, %p6;
    add.u64 %rd_kbb, %rd_kbb, 128;
    add.u64 %rd20, %rd_x0, %rd_kbb; cp.async.cg.shared.global [%rd21 +     0], [%rd20], 16;
    add.u64 %rd20, %rd_x1, %rd_kbb; cp.async.cg.shared.global [%rd21 +  2048], [%rd20], 16;
    add.u64 %rd20, %rd_x2, %rd_kbb; cp.async.cg.shared.global [%rd21 +  4096], [%rd20], 16;
    add.u64 %rd20, %rd_x3, %rd_kbb; cp.async.cg.shared.global [%rd21 +  6144], [%rd20], 16;
    add.u64 %rd18, %rd_w0, %rd_kbb; cp.async.cg.shared.global [%rd22 +     0], [%rd18], 16;
    add.u64 %rd18, %rd18, %rd_ws16; cp.async.cg.shared.global [%rd22 +  2048], [%rd18], 16;
    add.u64 %rd18, %rd18, %rd_ws16; cp.async.cg.shared.global [%rd22 +  4096], [%rd18], 16;
    add.u64 %rd18, %rd18, %rd_ws16; cp.async.cg.shared.global [%rd22 +  6144], [%rd18], 16;
    add.u64 %rd18, %rd18, %rd_ws16; cp.async.cg.shared.global [%rd22 +  8192], [%rd18], 16;
    add.u64 %rd18, %rd18, %rd_ws16; cp.async.cg.shared.global [%rd22 + 10240], [%rd18], 16;
    add.u64 %rd18, %rd18, %rd_ws16; cp.async.cg.shared.global [%rd22 + 12288], [%rd18], 16;
    add.u64 %rd18, %rd18, %rd_ws16; cp.async.cg.shared.global [%rd22 + 14336], [%rd18], 16;
    cp.async.commit_group;
L_MDF_PF64_DONE:
    ld.global.f32 %fxs0, [%rd_xs0]; add.u64 %rd_xs0, %rd_xs0, 4;
    ld.global.f32 %fxs1, [%rd_xs1]; add.u64 %rd_xs1, %rd_xs1, 4;
    mul.f32 %fsc0, %fxs0, %fws; mul.f32 %fsc1, %fxs1, %fws;
    wgmma.wait_group.sync.aligned 0;
    fma.rn.f32 %fa0, %ft0, %fsc0, %fa0; fma.rn.f32 %fa1, %ft1, %fsc0, %fa1; fma.rn.f32 %fa2, %ft2, %fsc1, %fa2; fma.rn.f32 %fa3, %ft3, %fsc1, %fa3; fma.rn.f32 %fa4, %ft4, %fsc0, %fa4; fma.rn.f32 %fa5, %ft5, %fsc0, %fa5; fma.rn.f32 %fa6, %ft6, %fsc1, %fa6; fma.rn.f32 %fa7, %ft7, %fsc1, %fa7;
    fma.rn.f32 %fa8, %ft8, %fsc0, %fa8; fma.rn.f32 %fa9, %ft9, %fsc0, %fa9; fma.rn.f32 %fa10, %ft10, %fsc1, %fa10; fma.rn.f32 %fa11, %ft11, %fsc1, %fa11; fma.rn.f32 %fa12, %ft12, %fsc0, %fa12; fma.rn.f32 %fa13, %ft13, %fsc0, %fa13; fma.rn.f32 %fa14, %ft14, %fsc1, %fa14; fma.rn.f32 %fa15, %ft15, %fsc1, %fa15;
    fma.rn.f32 %fa16, %ft16, %fsc0, %fa16; fma.rn.f32 %fa17, %ft17, %fsc0, %fa17; fma.rn.f32 %fa18, %ft18, %fsc1, %fa18; fma.rn.f32 %fa19, %ft19, %fsc1, %fa19; fma.rn.f32 %fa20, %ft20, %fsc0, %fa20; fma.rn.f32 %fa21, %ft21, %fsc0, %fa21; fma.rn.f32 %fa22, %ft22, %fsc1, %fa22; fma.rn.f32 %fa23, %ft23, %fsc1, %fa23;
    fma.rn.f32 %fa24, %ft24, %fsc0, %fa24; fma.rn.f32 %fa25, %ft25, %fsc0, %fa25; fma.rn.f32 %fa26, %ft26, %fsc1, %fa26; fma.rn.f32 %fa27, %ft27, %fsc1, %fa27; fma.rn.f32 %fa28, %ft28, %fsc0, %fa28; fma.rn.f32 %fa29, %ft29, %fsc0, %fa29; fma.rn.f32 %fa30, %ft30, %fsc1, %fa30; fma.rn.f32 %fa31, %ft31, %fsc1, %fa31;
    fma.rn.f32 %fa32, %ft32, %fsc0, %fa32; fma.rn.f32 %fa33, %ft33, %fsc0, %fa33; fma.rn.f32 %fa34, %ft34, %fsc1, %fa34; fma.rn.f32 %fa35, %ft35, %fsc1, %fa35; fma.rn.f32 %fa36, %ft36, %fsc0, %fa36; fma.rn.f32 %fa37, %ft37, %fsc0, %fa37; fma.rn.f32 %fa38, %ft38, %fsc1, %fa38; fma.rn.f32 %fa39, %ft39, %fsc1, %fa39;
    fma.rn.f32 %fa40, %ft40, %fsc0, %fa40; fma.rn.f32 %fa41, %ft41, %fsc0, %fa41; fma.rn.f32 %fa42, %ft42, %fsc1, %fa42; fma.rn.f32 %fa43, %ft43, %fsc1, %fa43; fma.rn.f32 %fa44, %ft44, %fsc0, %fa44; fma.rn.f32 %fa45, %ft45, %fsc0, %fa45; fma.rn.f32 %fa46, %ft46, %fsc1, %fa46; fma.rn.f32 %fa47, %ft47, %fsc1, %fa47;
    fma.rn.f32 %fa48, %ft48, %fsc0, %fa48; fma.rn.f32 %fa49, %ft49, %fsc0, %fa49; fma.rn.f32 %fa50, %ft50, %fsc1, %fa50; fma.rn.f32 %fa51, %ft51, %fsc1, %fa51; fma.rn.f32 %fa52, %ft52, %fsc0, %fa52; fma.rn.f32 %fa53, %ft53, %fsc0, %fa53; fma.rn.f32 %fa54, %ft54, %fsc1, %fa54; fma.rn.f32 %fa55, %ft55, %fsc1, %fa55;
    fma.rn.f32 %fa56, %ft56, %fsc0, %fa56; fma.rn.f32 %fa57, %ft57, %fsc0, %fa57; fma.rn.f32 %fa58, %ft58, %fsc1, %fa58; fma.rn.f32 %fa59, %ft59, %fsc1, %fa59; fma.rn.f32 %fa60, %ft60, %fsc0, %fa60; fma.rn.f32 %fa61, %ft61, %fsc0, %fa61; fma.rn.f32 %fa62, %ft62, %fsc1, %fa62; fma.rn.f32 %fa63, %ft63, %fsc1, %fa63;
    wgmma.fence.sync.aligned;
    add.u64 %rd_ta, %rd_da, 4; add.u64 %rd_tb, %rd_db, 4;
    wgmma.mma_async.sync.aligned.m64n128k32.f32.e4m3.e4m3 {%ft0,%ft1,%ft2,%ft3,%ft4,%ft5,%ft6,%ft7,%ft8,%ft9,%ft10,%ft11,%ft12,%ft13,%ft14,%ft15,%ft16,%ft17,%ft18,%ft19,%ft20,%ft21,%ft22,%ft23,%ft24,%ft25,%ft26,%ft27,%ft28,%ft29,%ft30,%ft31,%ft32,%ft33,%ft34,%ft35,%ft36,%ft37,%ft38,%ft39,%ft40,%ft41,%ft42,%ft43,%ft44,%ft45,%ft46,%ft47,%ft48,%ft49,%ft50,%ft51,%ft52,%ft53,%ft54,%ft55,%ft56,%ft57,%ft58,%ft59,%ft60,%ft61,%ft62,%ft63}, %rd_ta, %rd_tb, 0, 1, 1;
    add.u64 %rd_ta, %rd_da, 6; add.u64 %rd_tb, %rd_db, 6;
    wgmma.mma_async.sync.aligned.m64n128k32.f32.e4m3.e4m3 {%ft0,%ft1,%ft2,%ft3,%ft4,%ft5,%ft6,%ft7,%ft8,%ft9,%ft10,%ft11,%ft12,%ft13,%ft14,%ft15,%ft16,%ft17,%ft18,%ft19,%ft20,%ft21,%ft22,%ft23,%ft24,%ft25,%ft26,%ft27,%ft28,%ft29,%ft30,%ft31,%ft32,%ft33,%ft34,%ft35,%ft36,%ft37,%ft38,%ft39,%ft40,%ft41,%ft42,%ft43,%ft44,%ft45,%ft46,%ft47,%ft48,%ft49,%ft50,%ft51,%ft52,%ft53,%ft54,%ft55,%ft56,%ft57,%ft58,%ft59,%ft60,%ft61,%ft62,%ft63}, %rd_ta, %rd_tb, 1, 1, 1;
    wgmma.commit_group.sync.aligned;
    ld.global.f32 %fxs0, [%rd_xs0]; add.u64 %rd_xs0, %rd_xs0, 4;
    ld.global.f32 %fxs1, [%rd_xs1]; add.u64 %rd_xs1, %rd_xs1, 4;
    mul.f32 %fsc0, %fxs0, %fws; mul.f32 %fsc1, %fxs1, %fws;
    wgmma.wait_group.sync.aligned 0;
    fma.rn.f32 %fa0, %ft0, %fsc0, %fa0; fma.rn.f32 %fa1, %ft1, %fsc0, %fa1; fma.rn.f32 %fa2, %ft2, %fsc1, %fa2; fma.rn.f32 %fa3, %ft3, %fsc1, %fa3; fma.rn.f32 %fa4, %ft4, %fsc0, %fa4; fma.rn.f32 %fa5, %ft5, %fsc0, %fa5; fma.rn.f32 %fa6, %ft6, %fsc1, %fa6; fma.rn.f32 %fa7, %ft7, %fsc1, %fa7;
    fma.rn.f32 %fa8, %ft8, %fsc0, %fa8; fma.rn.f32 %fa9, %ft9, %fsc0, %fa9; fma.rn.f32 %fa10, %ft10, %fsc1, %fa10; fma.rn.f32 %fa11, %ft11, %fsc1, %fa11; fma.rn.f32 %fa12, %ft12, %fsc0, %fa12; fma.rn.f32 %fa13, %ft13, %fsc0, %fa13; fma.rn.f32 %fa14, %ft14, %fsc1, %fa14; fma.rn.f32 %fa15, %ft15, %fsc1, %fa15;
    fma.rn.f32 %fa16, %ft16, %fsc0, %fa16; fma.rn.f32 %fa17, %ft17, %fsc0, %fa17; fma.rn.f32 %fa18, %ft18, %fsc1, %fa18; fma.rn.f32 %fa19, %ft19, %fsc1, %fa19; fma.rn.f32 %fa20, %ft20, %fsc0, %fa20; fma.rn.f32 %fa21, %ft21, %fsc0, %fa21; fma.rn.f32 %fa22, %ft22, %fsc1, %fa22; fma.rn.f32 %fa23, %ft23, %fsc1, %fa23;
    fma.rn.f32 %fa24, %ft24, %fsc0, %fa24; fma.rn.f32 %fa25, %ft25, %fsc0, %fa25; fma.rn.f32 %fa26, %ft26, %fsc1, %fa26; fma.rn.f32 %fa27, %ft27, %fsc1, %fa27; fma.rn.f32 %fa28, %ft28, %fsc0, %fa28; fma.rn.f32 %fa29, %ft29, %fsc0, %fa29; fma.rn.f32 %fa30, %ft30, %fsc1, %fa30; fma.rn.f32 %fa31, %ft31, %fsc1, %fa31;
    fma.rn.f32 %fa32, %ft32, %fsc0, %fa32; fma.rn.f32 %fa33, %ft33, %fsc0, %fa33; fma.rn.f32 %fa34, %ft34, %fsc1, %fa34; fma.rn.f32 %fa35, %ft35, %fsc1, %fa35; fma.rn.f32 %fa36, %ft36, %fsc0, %fa36; fma.rn.f32 %fa37, %ft37, %fsc0, %fa37; fma.rn.f32 %fa38, %ft38, %fsc1, %fa38; fma.rn.f32 %fa39, %ft39, %fsc1, %fa39;
    fma.rn.f32 %fa40, %ft40, %fsc0, %fa40; fma.rn.f32 %fa41, %ft41, %fsc0, %fa41; fma.rn.f32 %fa42, %ft42, %fsc1, %fa42; fma.rn.f32 %fa43, %ft43, %fsc1, %fa43; fma.rn.f32 %fa44, %ft44, %fsc0, %fa44; fma.rn.f32 %fa45, %ft45, %fsc0, %fa45; fma.rn.f32 %fa46, %ft46, %fsc1, %fa46; fma.rn.f32 %fa47, %ft47, %fsc1, %fa47;
    fma.rn.f32 %fa48, %ft48, %fsc0, %fa48; fma.rn.f32 %fa49, %ft49, %fsc0, %fa49; fma.rn.f32 %fa50, %ft50, %fsc1, %fa50; fma.rn.f32 %fa51, %ft51, %fsc1, %fa51; fma.rn.f32 %fa52, %ft52, %fsc0, %fa52; fma.rn.f32 %fa53, %ft53, %fsc0, %fa53; fma.rn.f32 %fa54, %ft54, %fsc1, %fa54; fma.rn.f32 %fa55, %ft55, %fsc1, %fa55;
    fma.rn.f32 %fa56, %ft56, %fsc0, %fa56; fma.rn.f32 %fa57, %ft57, %fsc0, %fa57; fma.rn.f32 %fa58, %ft58, %fsc1, %fa58; fma.rn.f32 %fa59, %ft59, %fsc1, %fa59; fma.rn.f32 %fa60, %ft60, %fsc0, %fa60; fma.rn.f32 %fa61, %ft61, %fsc0, %fa61; fma.rn.f32 %fa62, %ft62, %fsc1, %fa62; fma.rn.f32 %fa63, %ft63, %fsc1, %fa63;
    bra L_MDF_NEXT;

L_MDF_B32:
    // p_sub == 4 (b32: four 32-elem sub-blocks per K=128)
    wgmma.fence.sync.aligned;
    wgmma.mma_async.sync.aligned.m64n128k32.f32.e4m3.e4m3 {%ft0,%ft1,%ft2,%ft3,%ft4,%ft5,%ft6,%ft7,%ft8,%ft9,%ft10,%ft11,%ft12,%ft13,%ft14,%ft15,%ft16,%ft17,%ft18,%ft19,%ft20,%ft21,%ft22,%ft23,%ft24,%ft25,%ft26,%ft27,%ft28,%ft29,%ft30,%ft31,%ft32,%ft33,%ft34,%ft35,%ft36,%ft37,%ft38,%ft39,%ft40,%ft41,%ft42,%ft43,%ft44,%ft45,%ft46,%ft47,%ft48,%ft49,%ft50,%ft51,%ft52,%ft53,%ft54,%ft55,%ft56,%ft57,%ft58,%ft59,%ft60,%ft61,%ft62,%ft63}, %rd_da, %rd_db, 0, 1, 1;
    wgmma.commit_group.sync.aligned;
    add.u32 %r30, %r28, 1;
    setp.lt.u32 %p7, %r30, %r15;
    @!%p7 bra L_MDF_PF32_DONE;
    selp.u64 %rd21, %rd_sx1, %rd_sx0, %p6;
    selp.u64 %rd22, %rd_sw1, %rd_sw0, %p6;
    add.u64 %rd_kbb, %rd_kbb, 128;
    add.u64 %rd20, %rd_x0, %rd_kbb; cp.async.cg.shared.global [%rd21 +     0], [%rd20], 16;
    add.u64 %rd20, %rd_x1, %rd_kbb; cp.async.cg.shared.global [%rd21 +  2048], [%rd20], 16;
    add.u64 %rd20, %rd_x2, %rd_kbb; cp.async.cg.shared.global [%rd21 +  4096], [%rd20], 16;
    add.u64 %rd20, %rd_x3, %rd_kbb; cp.async.cg.shared.global [%rd21 +  6144], [%rd20], 16;
    add.u64 %rd18, %rd_w0, %rd_kbb; cp.async.cg.shared.global [%rd22 +     0], [%rd18], 16;
    add.u64 %rd18, %rd18, %rd_ws16; cp.async.cg.shared.global [%rd22 +  2048], [%rd18], 16;
    add.u64 %rd18, %rd18, %rd_ws16; cp.async.cg.shared.global [%rd22 +  4096], [%rd18], 16;
    add.u64 %rd18, %rd18, %rd_ws16; cp.async.cg.shared.global [%rd22 +  6144], [%rd18], 16;
    add.u64 %rd18, %rd18, %rd_ws16; cp.async.cg.shared.global [%rd22 +  8192], [%rd18], 16;
    add.u64 %rd18, %rd18, %rd_ws16; cp.async.cg.shared.global [%rd22 + 10240], [%rd18], 16;
    add.u64 %rd18, %rd18, %rd_ws16; cp.async.cg.shared.global [%rd22 + 12288], [%rd18], 16;
    add.u64 %rd18, %rd18, %rd_ws16; cp.async.cg.shared.global [%rd22 + 14336], [%rd18], 16;
    cp.async.commit_group;
L_MDF_PF32_DONE:
    ld.global.f32 %fxs0, [%rd_xs0]; add.u64 %rd_xs0, %rd_xs0, 4;
    ld.global.f32 %fxs1, [%rd_xs1]; add.u64 %rd_xs1, %rd_xs1, 4;
    mul.f32 %fsc0, %fxs0, %fws; mul.f32 %fsc1, %fxs1, %fws;
    wgmma.wait_group.sync.aligned 0;
    fma.rn.f32 %fa0, %ft0, %fsc0, %fa0; fma.rn.f32 %fa1, %ft1, %fsc0, %fa1; fma.rn.f32 %fa2, %ft2, %fsc1, %fa2; fma.rn.f32 %fa3, %ft3, %fsc1, %fa3; fma.rn.f32 %fa4, %ft4, %fsc0, %fa4; fma.rn.f32 %fa5, %ft5, %fsc0, %fa5; fma.rn.f32 %fa6, %ft6, %fsc1, %fa6; fma.rn.f32 %fa7, %ft7, %fsc1, %fa7;
    fma.rn.f32 %fa8, %ft8, %fsc0, %fa8; fma.rn.f32 %fa9, %ft9, %fsc0, %fa9; fma.rn.f32 %fa10, %ft10, %fsc1, %fa10; fma.rn.f32 %fa11, %ft11, %fsc1, %fa11; fma.rn.f32 %fa12, %ft12, %fsc0, %fa12; fma.rn.f32 %fa13, %ft13, %fsc0, %fa13; fma.rn.f32 %fa14, %ft14, %fsc1, %fa14; fma.rn.f32 %fa15, %ft15, %fsc1, %fa15;
    fma.rn.f32 %fa16, %ft16, %fsc0, %fa16; fma.rn.f32 %fa17, %ft17, %fsc0, %fa17; fma.rn.f32 %fa18, %ft18, %fsc1, %fa18; fma.rn.f32 %fa19, %ft19, %fsc1, %fa19; fma.rn.f32 %fa20, %ft20, %fsc0, %fa20; fma.rn.f32 %fa21, %ft21, %fsc0, %fa21; fma.rn.f32 %fa22, %ft22, %fsc1, %fa22; fma.rn.f32 %fa23, %ft23, %fsc1, %fa23;
    fma.rn.f32 %fa24, %ft24, %fsc0, %fa24; fma.rn.f32 %fa25, %ft25, %fsc0, %fa25; fma.rn.f32 %fa26, %ft26, %fsc1, %fa26; fma.rn.f32 %fa27, %ft27, %fsc1, %fa27; fma.rn.f32 %fa28, %ft28, %fsc0, %fa28; fma.rn.f32 %fa29, %ft29, %fsc0, %fa29; fma.rn.f32 %fa30, %ft30, %fsc1, %fa30; fma.rn.f32 %fa31, %ft31, %fsc1, %fa31;
    fma.rn.f32 %fa32, %ft32, %fsc0, %fa32; fma.rn.f32 %fa33, %ft33, %fsc0, %fa33; fma.rn.f32 %fa34, %ft34, %fsc1, %fa34; fma.rn.f32 %fa35, %ft35, %fsc1, %fa35; fma.rn.f32 %fa36, %ft36, %fsc0, %fa36; fma.rn.f32 %fa37, %ft37, %fsc0, %fa37; fma.rn.f32 %fa38, %ft38, %fsc1, %fa38; fma.rn.f32 %fa39, %ft39, %fsc1, %fa39;
    fma.rn.f32 %fa40, %ft40, %fsc0, %fa40; fma.rn.f32 %fa41, %ft41, %fsc0, %fa41; fma.rn.f32 %fa42, %ft42, %fsc1, %fa42; fma.rn.f32 %fa43, %ft43, %fsc1, %fa43; fma.rn.f32 %fa44, %ft44, %fsc0, %fa44; fma.rn.f32 %fa45, %ft45, %fsc0, %fa45; fma.rn.f32 %fa46, %ft46, %fsc1, %fa46; fma.rn.f32 %fa47, %ft47, %fsc1, %fa47;
    fma.rn.f32 %fa48, %ft48, %fsc0, %fa48; fma.rn.f32 %fa49, %ft49, %fsc0, %fa49; fma.rn.f32 %fa50, %ft50, %fsc1, %fa50; fma.rn.f32 %fa51, %ft51, %fsc1, %fa51; fma.rn.f32 %fa52, %ft52, %fsc0, %fa52; fma.rn.f32 %fa53, %ft53, %fsc0, %fa53; fma.rn.f32 %fa54, %ft54, %fsc1, %fa54; fma.rn.f32 %fa55, %ft55, %fsc1, %fa55;
    fma.rn.f32 %fa56, %ft56, %fsc0, %fa56; fma.rn.f32 %fa57, %ft57, %fsc0, %fa57; fma.rn.f32 %fa58, %ft58, %fsc1, %fa58; fma.rn.f32 %fa59, %ft59, %fsc1, %fa59; fma.rn.f32 %fa60, %ft60, %fsc0, %fa60; fma.rn.f32 %fa61, %ft61, %fsc0, %fa61; fma.rn.f32 %fa62, %ft62, %fsc1, %fa62; fma.rn.f32 %fa63, %ft63, %fsc1, %fa63;
    wgmma.fence.sync.aligned;
    add.u64 %rd_ta, %rd_da, 2; add.u64 %rd_tb, %rd_db, 2;
    wgmma.mma_async.sync.aligned.m64n128k32.f32.e4m3.e4m3 {%ft0,%ft1,%ft2,%ft3,%ft4,%ft5,%ft6,%ft7,%ft8,%ft9,%ft10,%ft11,%ft12,%ft13,%ft14,%ft15,%ft16,%ft17,%ft18,%ft19,%ft20,%ft21,%ft22,%ft23,%ft24,%ft25,%ft26,%ft27,%ft28,%ft29,%ft30,%ft31,%ft32,%ft33,%ft34,%ft35,%ft36,%ft37,%ft38,%ft39,%ft40,%ft41,%ft42,%ft43,%ft44,%ft45,%ft46,%ft47,%ft48,%ft49,%ft50,%ft51,%ft52,%ft53,%ft54,%ft55,%ft56,%ft57,%ft58,%ft59,%ft60,%ft61,%ft62,%ft63}, %rd_ta, %rd_tb, 0, 1, 1;
    wgmma.commit_group.sync.aligned;
    ld.global.f32 %fxs0, [%rd_xs0]; add.u64 %rd_xs0, %rd_xs0, 4;
    ld.global.f32 %fxs1, [%rd_xs1]; add.u64 %rd_xs1, %rd_xs1, 4;
    mul.f32 %fsc0, %fxs0, %fws; mul.f32 %fsc1, %fxs1, %fws;
    wgmma.wait_group.sync.aligned 0;
    fma.rn.f32 %fa0, %ft0, %fsc0, %fa0; fma.rn.f32 %fa1, %ft1, %fsc0, %fa1; fma.rn.f32 %fa2, %ft2, %fsc1, %fa2; fma.rn.f32 %fa3, %ft3, %fsc1, %fa3; fma.rn.f32 %fa4, %ft4, %fsc0, %fa4; fma.rn.f32 %fa5, %ft5, %fsc0, %fa5; fma.rn.f32 %fa6, %ft6, %fsc1, %fa6; fma.rn.f32 %fa7, %ft7, %fsc1, %fa7;
    fma.rn.f32 %fa8, %ft8, %fsc0, %fa8; fma.rn.f32 %fa9, %ft9, %fsc0, %fa9; fma.rn.f32 %fa10, %ft10, %fsc1, %fa10; fma.rn.f32 %fa11, %ft11, %fsc1, %fa11; fma.rn.f32 %fa12, %ft12, %fsc0, %fa12; fma.rn.f32 %fa13, %ft13, %fsc0, %fa13; fma.rn.f32 %fa14, %ft14, %fsc1, %fa14; fma.rn.f32 %fa15, %ft15, %fsc1, %fa15;
    fma.rn.f32 %fa16, %ft16, %fsc0, %fa16; fma.rn.f32 %fa17, %ft17, %fsc0, %fa17; fma.rn.f32 %fa18, %ft18, %fsc1, %fa18; fma.rn.f32 %fa19, %ft19, %fsc1, %fa19; fma.rn.f32 %fa20, %ft20, %fsc0, %fa20; fma.rn.f32 %fa21, %ft21, %fsc0, %fa21; fma.rn.f32 %fa22, %ft22, %fsc1, %fa22; fma.rn.f32 %fa23, %ft23, %fsc1, %fa23;
    fma.rn.f32 %fa24, %ft24, %fsc0, %fa24; fma.rn.f32 %fa25, %ft25, %fsc0, %fa25; fma.rn.f32 %fa26, %ft26, %fsc1, %fa26; fma.rn.f32 %fa27, %ft27, %fsc1, %fa27; fma.rn.f32 %fa28, %ft28, %fsc0, %fa28; fma.rn.f32 %fa29, %ft29, %fsc0, %fa29; fma.rn.f32 %fa30, %ft30, %fsc1, %fa30; fma.rn.f32 %fa31, %ft31, %fsc1, %fa31;
    fma.rn.f32 %fa32, %ft32, %fsc0, %fa32; fma.rn.f32 %fa33, %ft33, %fsc0, %fa33; fma.rn.f32 %fa34, %ft34, %fsc1, %fa34; fma.rn.f32 %fa35, %ft35, %fsc1, %fa35; fma.rn.f32 %fa36, %ft36, %fsc0, %fa36; fma.rn.f32 %fa37, %ft37, %fsc0, %fa37; fma.rn.f32 %fa38, %ft38, %fsc1, %fa38; fma.rn.f32 %fa39, %ft39, %fsc1, %fa39;
    fma.rn.f32 %fa40, %ft40, %fsc0, %fa40; fma.rn.f32 %fa41, %ft41, %fsc0, %fa41; fma.rn.f32 %fa42, %ft42, %fsc1, %fa42; fma.rn.f32 %fa43, %ft43, %fsc1, %fa43; fma.rn.f32 %fa44, %ft44, %fsc0, %fa44; fma.rn.f32 %fa45, %ft45, %fsc0, %fa45; fma.rn.f32 %fa46, %ft46, %fsc1, %fa46; fma.rn.f32 %fa47, %ft47, %fsc1, %fa47;
    fma.rn.f32 %fa48, %ft48, %fsc0, %fa48; fma.rn.f32 %fa49, %ft49, %fsc0, %fa49; fma.rn.f32 %fa50, %ft50, %fsc1, %fa50; fma.rn.f32 %fa51, %ft51, %fsc1, %fa51; fma.rn.f32 %fa52, %ft52, %fsc0, %fa52; fma.rn.f32 %fa53, %ft53, %fsc0, %fa53; fma.rn.f32 %fa54, %ft54, %fsc1, %fa54; fma.rn.f32 %fa55, %ft55, %fsc1, %fa55;
    fma.rn.f32 %fa56, %ft56, %fsc0, %fa56; fma.rn.f32 %fa57, %ft57, %fsc0, %fa57; fma.rn.f32 %fa58, %ft58, %fsc1, %fa58; fma.rn.f32 %fa59, %ft59, %fsc1, %fa59; fma.rn.f32 %fa60, %ft60, %fsc0, %fa60; fma.rn.f32 %fa61, %ft61, %fsc0, %fa61; fma.rn.f32 %fa62, %ft62, %fsc1, %fa62; fma.rn.f32 %fa63, %ft63, %fsc1, %fa63;
    wgmma.fence.sync.aligned;
    add.u64 %rd_ta, %rd_da, 4; add.u64 %rd_tb, %rd_db, 4;
    wgmma.mma_async.sync.aligned.m64n128k32.f32.e4m3.e4m3 {%ft0,%ft1,%ft2,%ft3,%ft4,%ft5,%ft6,%ft7,%ft8,%ft9,%ft10,%ft11,%ft12,%ft13,%ft14,%ft15,%ft16,%ft17,%ft18,%ft19,%ft20,%ft21,%ft22,%ft23,%ft24,%ft25,%ft26,%ft27,%ft28,%ft29,%ft30,%ft31,%ft32,%ft33,%ft34,%ft35,%ft36,%ft37,%ft38,%ft39,%ft40,%ft41,%ft42,%ft43,%ft44,%ft45,%ft46,%ft47,%ft48,%ft49,%ft50,%ft51,%ft52,%ft53,%ft54,%ft55,%ft56,%ft57,%ft58,%ft59,%ft60,%ft61,%ft62,%ft63}, %rd_ta, %rd_tb, 0, 1, 1;
    wgmma.commit_group.sync.aligned;
    ld.global.f32 %fxs0, [%rd_xs0]; add.u64 %rd_xs0, %rd_xs0, 4;
    ld.global.f32 %fxs1, [%rd_xs1]; add.u64 %rd_xs1, %rd_xs1, 4;
    mul.f32 %fsc0, %fxs0, %fws; mul.f32 %fsc1, %fxs1, %fws;
    wgmma.wait_group.sync.aligned 0;
    fma.rn.f32 %fa0, %ft0, %fsc0, %fa0; fma.rn.f32 %fa1, %ft1, %fsc0, %fa1; fma.rn.f32 %fa2, %ft2, %fsc1, %fa2; fma.rn.f32 %fa3, %ft3, %fsc1, %fa3; fma.rn.f32 %fa4, %ft4, %fsc0, %fa4; fma.rn.f32 %fa5, %ft5, %fsc0, %fa5; fma.rn.f32 %fa6, %ft6, %fsc1, %fa6; fma.rn.f32 %fa7, %ft7, %fsc1, %fa7;
    fma.rn.f32 %fa8, %ft8, %fsc0, %fa8; fma.rn.f32 %fa9, %ft9, %fsc0, %fa9; fma.rn.f32 %fa10, %ft10, %fsc1, %fa10; fma.rn.f32 %fa11, %ft11, %fsc1, %fa11; fma.rn.f32 %fa12, %ft12, %fsc0, %fa12; fma.rn.f32 %fa13, %ft13, %fsc0, %fa13; fma.rn.f32 %fa14, %ft14, %fsc1, %fa14; fma.rn.f32 %fa15, %ft15, %fsc1, %fa15;
    fma.rn.f32 %fa16, %ft16, %fsc0, %fa16; fma.rn.f32 %fa17, %ft17, %fsc0, %fa17; fma.rn.f32 %fa18, %ft18, %fsc1, %fa18; fma.rn.f32 %fa19, %ft19, %fsc1, %fa19; fma.rn.f32 %fa20, %ft20, %fsc0, %fa20; fma.rn.f32 %fa21, %ft21, %fsc0, %fa21; fma.rn.f32 %fa22, %ft22, %fsc1, %fa22; fma.rn.f32 %fa23, %ft23, %fsc1, %fa23;
    fma.rn.f32 %fa24, %ft24, %fsc0, %fa24; fma.rn.f32 %fa25, %ft25, %fsc0, %fa25; fma.rn.f32 %fa26, %ft26, %fsc1, %fa26; fma.rn.f32 %fa27, %ft27, %fsc1, %fa27; fma.rn.f32 %fa28, %ft28, %fsc0, %fa28; fma.rn.f32 %fa29, %ft29, %fsc0, %fa29; fma.rn.f32 %fa30, %ft30, %fsc1, %fa30; fma.rn.f32 %fa31, %ft31, %fsc1, %fa31;
    fma.rn.f32 %fa32, %ft32, %fsc0, %fa32; fma.rn.f32 %fa33, %ft33, %fsc0, %fa33; fma.rn.f32 %fa34, %ft34, %fsc1, %fa34; fma.rn.f32 %fa35, %ft35, %fsc1, %fa35; fma.rn.f32 %fa36, %ft36, %fsc0, %fa36; fma.rn.f32 %fa37, %ft37, %fsc0, %fa37; fma.rn.f32 %fa38, %ft38, %fsc1, %fa38; fma.rn.f32 %fa39, %ft39, %fsc1, %fa39;
    fma.rn.f32 %fa40, %ft40, %fsc0, %fa40; fma.rn.f32 %fa41, %ft41, %fsc0, %fa41; fma.rn.f32 %fa42, %ft42, %fsc1, %fa42; fma.rn.f32 %fa43, %ft43, %fsc1, %fa43; fma.rn.f32 %fa44, %ft44, %fsc0, %fa44; fma.rn.f32 %fa45, %ft45, %fsc0, %fa45; fma.rn.f32 %fa46, %ft46, %fsc1, %fa46; fma.rn.f32 %fa47, %ft47, %fsc1, %fa47;
    fma.rn.f32 %fa48, %ft48, %fsc0, %fa48; fma.rn.f32 %fa49, %ft49, %fsc0, %fa49; fma.rn.f32 %fa50, %ft50, %fsc1, %fa50; fma.rn.f32 %fa51, %ft51, %fsc1, %fa51; fma.rn.f32 %fa52, %ft52, %fsc0, %fa52; fma.rn.f32 %fa53, %ft53, %fsc0, %fa53; fma.rn.f32 %fa54, %ft54, %fsc1, %fa54; fma.rn.f32 %fa55, %ft55, %fsc1, %fa55;
    fma.rn.f32 %fa56, %ft56, %fsc0, %fa56; fma.rn.f32 %fa57, %ft57, %fsc0, %fa57; fma.rn.f32 %fa58, %ft58, %fsc1, %fa58; fma.rn.f32 %fa59, %ft59, %fsc1, %fa59; fma.rn.f32 %fa60, %ft60, %fsc0, %fa60; fma.rn.f32 %fa61, %ft61, %fsc0, %fa61; fma.rn.f32 %fa62, %ft62, %fsc1, %fa62; fma.rn.f32 %fa63, %ft63, %fsc1, %fa63;
    wgmma.fence.sync.aligned;
    add.u64 %rd_ta, %rd_da, 6; add.u64 %rd_tb, %rd_db, 6;
    wgmma.mma_async.sync.aligned.m64n128k32.f32.e4m3.e4m3 {%ft0,%ft1,%ft2,%ft3,%ft4,%ft5,%ft6,%ft7,%ft8,%ft9,%ft10,%ft11,%ft12,%ft13,%ft14,%ft15,%ft16,%ft17,%ft18,%ft19,%ft20,%ft21,%ft22,%ft23,%ft24,%ft25,%ft26,%ft27,%ft28,%ft29,%ft30,%ft31,%ft32,%ft33,%ft34,%ft35,%ft36,%ft37,%ft38,%ft39,%ft40,%ft41,%ft42,%ft43,%ft44,%ft45,%ft46,%ft47,%ft48,%ft49,%ft50,%ft51,%ft52,%ft53,%ft54,%ft55,%ft56,%ft57,%ft58,%ft59,%ft60,%ft61,%ft62,%ft63}, %rd_ta, %rd_tb, 0, 1, 1;
    wgmma.commit_group.sync.aligned;
    ld.global.f32 %fxs0, [%rd_xs0]; add.u64 %rd_xs0, %rd_xs0, 4;
    ld.global.f32 %fxs1, [%rd_xs1]; add.u64 %rd_xs1, %rd_xs1, 4;
    mul.f32 %fsc0, %fxs0, %fws; mul.f32 %fsc1, %fxs1, %fws;
    wgmma.wait_group.sync.aligned 0;
    fma.rn.f32 %fa0, %ft0, %fsc0, %fa0; fma.rn.f32 %fa1, %ft1, %fsc0, %fa1; fma.rn.f32 %fa2, %ft2, %fsc1, %fa2; fma.rn.f32 %fa3, %ft3, %fsc1, %fa3; fma.rn.f32 %fa4, %ft4, %fsc0, %fa4; fma.rn.f32 %fa5, %ft5, %fsc0, %fa5; fma.rn.f32 %fa6, %ft6, %fsc1, %fa6; fma.rn.f32 %fa7, %ft7, %fsc1, %fa7;
    fma.rn.f32 %fa8, %ft8, %fsc0, %fa8; fma.rn.f32 %fa9, %ft9, %fsc0, %fa9; fma.rn.f32 %fa10, %ft10, %fsc1, %fa10; fma.rn.f32 %fa11, %ft11, %fsc1, %fa11; fma.rn.f32 %fa12, %ft12, %fsc0, %fa12; fma.rn.f32 %fa13, %ft13, %fsc0, %fa13; fma.rn.f32 %fa14, %ft14, %fsc1, %fa14; fma.rn.f32 %fa15, %ft15, %fsc1, %fa15;
    fma.rn.f32 %fa16, %ft16, %fsc0, %fa16; fma.rn.f32 %fa17, %ft17, %fsc0, %fa17; fma.rn.f32 %fa18, %ft18, %fsc1, %fa18; fma.rn.f32 %fa19, %ft19, %fsc1, %fa19; fma.rn.f32 %fa20, %ft20, %fsc0, %fa20; fma.rn.f32 %fa21, %ft21, %fsc0, %fa21; fma.rn.f32 %fa22, %ft22, %fsc1, %fa22; fma.rn.f32 %fa23, %ft23, %fsc1, %fa23;
    fma.rn.f32 %fa24, %ft24, %fsc0, %fa24; fma.rn.f32 %fa25, %ft25, %fsc0, %fa25; fma.rn.f32 %fa26, %ft26, %fsc1, %fa26; fma.rn.f32 %fa27, %ft27, %fsc1, %fa27; fma.rn.f32 %fa28, %ft28, %fsc0, %fa28; fma.rn.f32 %fa29, %ft29, %fsc0, %fa29; fma.rn.f32 %fa30, %ft30, %fsc1, %fa30; fma.rn.f32 %fa31, %ft31, %fsc1, %fa31;
    fma.rn.f32 %fa32, %ft32, %fsc0, %fa32; fma.rn.f32 %fa33, %ft33, %fsc0, %fa33; fma.rn.f32 %fa34, %ft34, %fsc1, %fa34; fma.rn.f32 %fa35, %ft35, %fsc1, %fa35; fma.rn.f32 %fa36, %ft36, %fsc0, %fa36; fma.rn.f32 %fa37, %ft37, %fsc0, %fa37; fma.rn.f32 %fa38, %ft38, %fsc1, %fa38; fma.rn.f32 %fa39, %ft39, %fsc1, %fa39;
    fma.rn.f32 %fa40, %ft40, %fsc0, %fa40; fma.rn.f32 %fa41, %ft41, %fsc0, %fa41; fma.rn.f32 %fa42, %ft42, %fsc1, %fa42; fma.rn.f32 %fa43, %ft43, %fsc1, %fa43; fma.rn.f32 %fa44, %ft44, %fsc0, %fa44; fma.rn.f32 %fa45, %ft45, %fsc0, %fa45; fma.rn.f32 %fa46, %ft46, %fsc1, %fa46; fma.rn.f32 %fa47, %ft47, %fsc1, %fa47;
    fma.rn.f32 %fa48, %ft48, %fsc0, %fa48; fma.rn.f32 %fa49, %ft49, %fsc0, %fa49; fma.rn.f32 %fa50, %ft50, %fsc1, %fa50; fma.rn.f32 %fa51, %ft51, %fsc1, %fa51; fma.rn.f32 %fa52, %ft52, %fsc0, %fa52; fma.rn.f32 %fa53, %ft53, %fsc0, %fa53; fma.rn.f32 %fa54, %ft54, %fsc1, %fa54; fma.rn.f32 %fa55, %ft55, %fsc1, %fa55;
    fma.rn.f32 %fa56, %ft56, %fsc0, %fa56; fma.rn.f32 %fa57, %ft57, %fsc0, %fa57; fma.rn.f32 %fa58, %ft58, %fsc1, %fa58; fma.rn.f32 %fa59, %ft59, %fsc1, %fa59; fma.rn.f32 %fa60, %ft60, %fsc0, %fa60; fma.rn.f32 %fa61, %ft61, %fsc0, %fa61; fma.rn.f32 %fa62, %ft62, %fsc1, %fa62; fma.rn.f32 %fa63, %ft63, %fsc1, %fa63;

L_MDF_NEXT:
    add.u32 %r28, %r28, 1;
    setp.lt.u32 %p2, %r28, %r15;
    @!%p2 bra L_MDF_ST;
    cp.async.wait_group 0;
    bar.sync 0;
    fence.proxy.async.shared::cta;
    bra L_MDF_KB;

L_MDF_ST:
    @%p0 mul.f32 %fx0, %fa0, %fwt0; @%p0 mul.f32 %fx1, %fa1, %fwt0; @%p0 st.global.v2.f32 [%rd_o0 +   0], {%fx0, %fx1}; @%p1 mul.f32 %fx2, %fa2, %fwt1; @%p1 mul.f32 %fx3, %fa3, %fwt1; @%p1 st.global.v2.f32 [%rd_o1 +   0], {%fx2, %fx3};
    @%p0 mul.f32 %fx0, %fa4, %fwt0; @%p0 mul.f32 %fx1, %fa5, %fwt0; @%p0 st.global.v2.f32 [%rd_o0 +  32], {%fx0, %fx1}; @%p1 mul.f32 %fx2, %fa6, %fwt1; @%p1 mul.f32 %fx3, %fa7, %fwt1; @%p1 st.global.v2.f32 [%rd_o1 +  32], {%fx2, %fx3};
    @%p0 mul.f32 %fx0, %fa8, %fwt0; @%p0 mul.f32 %fx1, %fa9, %fwt0; @%p0 st.global.v2.f32 [%rd_o0 +  64], {%fx0, %fx1}; @%p1 mul.f32 %fx2, %fa10, %fwt1; @%p1 mul.f32 %fx3, %fa11, %fwt1; @%p1 st.global.v2.f32 [%rd_o1 +  64], {%fx2, %fx3};
    @%p0 mul.f32 %fx0, %fa12, %fwt0; @%p0 mul.f32 %fx1, %fa13, %fwt0; @%p0 st.global.v2.f32 [%rd_o0 +  96], {%fx0, %fx1}; @%p1 mul.f32 %fx2, %fa14, %fwt1; @%p1 mul.f32 %fx3, %fa15, %fwt1; @%p1 st.global.v2.f32 [%rd_o1 +  96], {%fx2, %fx3};
    @%p0 mul.f32 %fx0, %fa16, %fwt0; @%p0 mul.f32 %fx1, %fa17, %fwt0; @%p0 st.global.v2.f32 [%rd_o0 + 128], {%fx0, %fx1}; @%p1 mul.f32 %fx2, %fa18, %fwt1; @%p1 mul.f32 %fx3, %fa19, %fwt1; @%p1 st.global.v2.f32 [%rd_o1 + 128], {%fx2, %fx3};
    @%p0 mul.f32 %fx0, %fa20, %fwt0; @%p0 mul.f32 %fx1, %fa21, %fwt0; @%p0 st.global.v2.f32 [%rd_o0 + 160], {%fx0, %fx1}; @%p1 mul.f32 %fx2, %fa22, %fwt1; @%p1 mul.f32 %fx3, %fa23, %fwt1; @%p1 st.global.v2.f32 [%rd_o1 + 160], {%fx2, %fx3};
    @%p0 mul.f32 %fx0, %fa24, %fwt0; @%p0 mul.f32 %fx1, %fa25, %fwt0; @%p0 st.global.v2.f32 [%rd_o0 + 192], {%fx0, %fx1}; @%p1 mul.f32 %fx2, %fa26, %fwt1; @%p1 mul.f32 %fx3, %fa27, %fwt1; @%p1 st.global.v2.f32 [%rd_o1 + 192], {%fx2, %fx3};
    @%p0 mul.f32 %fx0, %fa28, %fwt0; @%p0 mul.f32 %fx1, %fa29, %fwt0; @%p0 st.global.v2.f32 [%rd_o0 + 224], {%fx0, %fx1}; @%p1 mul.f32 %fx2, %fa30, %fwt1; @%p1 mul.f32 %fx3, %fa31, %fwt1; @%p1 st.global.v2.f32 [%rd_o1 + 224], {%fx2, %fx3};
    @%p0 mul.f32 %fx0, %fa32, %fwt0; @%p0 mul.f32 %fx1, %fa33, %fwt0; @%p0 st.global.v2.f32 [%rd_o0 + 256], {%fx0, %fx1}; @%p1 mul.f32 %fx2, %fa34, %fwt1; @%p1 mul.f32 %fx3, %fa35, %fwt1; @%p1 st.global.v2.f32 [%rd_o1 + 256], {%fx2, %fx3};
    @%p0 mul.f32 %fx0, %fa36, %fwt0; @%p0 mul.f32 %fx1, %fa37, %fwt0; @%p0 st.global.v2.f32 [%rd_o0 + 288], {%fx0, %fx1}; @%p1 mul.f32 %fx2, %fa38, %fwt1; @%p1 mul.f32 %fx3, %fa39, %fwt1; @%p1 st.global.v2.f32 [%rd_o1 + 288], {%fx2, %fx3};
    @%p0 mul.f32 %fx0, %fa40, %fwt0; @%p0 mul.f32 %fx1, %fa41, %fwt0; @%p0 st.global.v2.f32 [%rd_o0 + 320], {%fx0, %fx1}; @%p1 mul.f32 %fx2, %fa42, %fwt1; @%p1 mul.f32 %fx3, %fa43, %fwt1; @%p1 st.global.v2.f32 [%rd_o1 + 320], {%fx2, %fx3};
    @%p0 mul.f32 %fx0, %fa44, %fwt0; @%p0 mul.f32 %fx1, %fa45, %fwt0; @%p0 st.global.v2.f32 [%rd_o0 + 352], {%fx0, %fx1}; @%p1 mul.f32 %fx2, %fa46, %fwt1; @%p1 mul.f32 %fx3, %fa47, %fwt1; @%p1 st.global.v2.f32 [%rd_o1 + 352], {%fx2, %fx3};
    @%p0 mul.f32 %fx0, %fa48, %fwt0; @%p0 mul.f32 %fx1, %fa49, %fwt0; @%p0 st.global.v2.f32 [%rd_o0 + 384], {%fx0, %fx1}; @%p1 mul.f32 %fx2, %fa50, %fwt1; @%p1 mul.f32 %fx3, %fa51, %fwt1; @%p1 st.global.v2.f32 [%rd_o1 + 384], {%fx2, %fx3};
    @%p0 mul.f32 %fx0, %fa52, %fwt0; @%p0 mul.f32 %fx1, %fa53, %fwt0; @%p0 st.global.v2.f32 [%rd_o0 + 416], {%fx0, %fx1}; @%p1 mul.f32 %fx2, %fa54, %fwt1; @%p1 mul.f32 %fx3, %fa55, %fwt1; @%p1 st.global.v2.f32 [%rd_o1 + 416], {%fx2, %fx3};
    @%p0 mul.f32 %fx0, %fa56, %fwt0; @%p0 mul.f32 %fx1, %fa57, %fwt0; @%p0 st.global.v2.f32 [%rd_o0 + 448], {%fx0, %fx1}; @%p1 mul.f32 %fx2, %fa58, %fwt1; @%p1 mul.f32 %fx3, %fa59, %fwt1; @%p1 st.global.v2.f32 [%rd_o1 + 448], {%fx2, %fx3};
    @%p0 mul.f32 %fx0, %fa60, %fwt0; @%p0 mul.f32 %fx1, %fa61, %fwt0; @%p0 st.global.v2.f32 [%rd_o0 + 480], {%fx0, %fx1}; @%p1 mul.f32 %fx2, %fa62, %fwt1; @%p1 mul.f32 %fx3, %fa63, %fwt1; @%p1 st.global.v2.f32 [%rd_o1 + 480], {%fx2, %fx3};
    bar.sync 0;
    add.u32 %r36, %r36, %r41;
    bra L_MDF_TB;

L_MDF_EXIT:
    ret;
}

.visible .entry q4_wgmma_w8a16_moe_gu_split(
    .param .u64 p_x,
    .param .u64 p_slab,
    .param .u64 p_pairs,
    .param .u64 p_cnt,
    .param .u64 p_out_g,
    .param .u64 p_out_u,
    .param .u64 p_stride,
    .param .u32 p_off_gw,
    .param .u32 p_off_gs,
    .param .u32 p_off_uw,
    .param .u32 p_off_us,
    .param .u32 p_H,
    .param .u32 p_I,
    .param .u32 p_max_m
)
{
    .shared .align 1024 .b8  s_x[16384];
    .shared .align 1024 .b8  s_w[32768];

    .reg .pred %p<12>;
    .reg .b16  %he<2>, %h<2>;
    .reg .b32  %hp<2>, %hb<4>;
    .reg .u32  %r<44>, %rw<2>;
    .reg .u64  %rd<20>, %rd_x0, %rd_x1, %rd_x2, %rd_x3, %rd_w0, %rd_ws16, %rd_ds0;
    .reg .u64  %rd_da0, %rd_da1, %rd_db0, %rd_db1, %rd_ta, %rd_tb;
    .reg .u64  %rd_sx0, %rd_sx1, %rd_sw0, %rd_sw1, %rd_o0, %rd_o1;
    .reg .u64  %rd_kx, %rd_kw, %rd9_x, %rd9_w, %rd_stok, %rd_swt, %rd_pb, %rd_wb;
    .reg .f32  %fa<64>, %ft<64>, %fx<8>, %fws, %fwt0, %fwt1;

    ld.param.u64 %rd0, [p_x];
    ld.param.u64 %rd2, [p_slab];
    ld.param.u64 %rd3, [p_pairs];
    ld.param.u64 %rd4, [p_cnt];
    ld.param.u64 %rd6, [p_stride];
    ld.param.u32 %r14, [p_max_m];

    mov.u32 %r30, %ctaid.y;
    add.u32 %r31, %r30, 256;
    cvt.u64.u32 %rd7, %r31; shl.b64 %rd7, %rd7, 2; add.u64 %rd7, %rd4, %rd7;
    ld.global.u32 %r32, [%rd7];
    setp.ge.u32 %p0, %r32, 256;
    @%p0 bra L_MW16GU_EXIT;
    cvt.u64.u32 %rd7, %r32; shl.b64 %rd7, %rd7, 2; add.u64 %rd7, %rd4, %rd7;
    ld.global.u32 %r33, [%rd7];
    setp.eq.u32 %p0, %r33, 0;
    @%p0 bra L_MW16GU_EXIT;

    ld.param.u32 %r12, [p_H];
    ld.param.u32 %r11, [p_I];
    mov.u32 %r34, %ctaid.x; shr.u32 %r35, %r11, 7;
    setp.ge.u32 %p11, %r34, %r35;
    sub.u32 %r21, %r34, %r35; selp.u32 %r6, %r21, %r34, %p11; shl.b32 %r6, %r6, 7;
    ld.param.u64 %rd14, [p_out_g]; ld.param.u64 %rd15, [p_out_u]; selp.u64 %rd5, %rd15, %rd14, %p11;
    ld.param.u32 %r34, [p_off_gw]; ld.param.u32 %r21, [p_off_uw]; selp.u32 %r34, %r21, %r34, %p11;
    ld.param.u32 %r35, [p_off_gs]; ld.param.u32 %r21, [p_off_us]; selp.u32 %r35, %r21, %r35, %p11;

    mov.u32 %r0, %tid.x;
    shr.u32 %r2, %r0, 5;
    and.b32 %r3, %r0, 31;
    shr.u32 %r4, %r3, 2;
    and.b32 %r5, %r3, 3;
    shr.u32 %r15, %r12, 7;

    and.b32 %r16, %r0, 7;
    shr.u32 %r17, %r0, 3;
    and.b32 %r18, %r17, 7; xor.b32 %r18, %r16, %r18;
    shl.b32 %r19, %r17, 7; shl.b32 %r18, %r18, 4; add.u32 %r19, %r19, %r18;
    shl.b32 %r20, %r16, 5; cvt.u64.u32 %rd9_x, %r20;
    shl.b32 %r20, %r16, 3; cvt.u64.u32 %rd9_w, %r20;

    cvt.u64.u32 %rd7, %r32; mul.lo.u64 %rd7, %rd7, %rd6; add.u64 %rd7, %rd2, %rd7;
    cvt.u64.u32 %rd8, %r34; add.u64 %rd_w0, %rd7, %rd8;
    cvt.u64.u32 %rd8, %r35; add.u64 %rd_ds0, %rd7, %rd8;

    add.u32 %r22, %r6, %r17;
    mul.wide.u32 %rd8, %r22, %r12; add.u64 %rd8, %rd8, %rd9_w; add.u64 %rd_w0, %rd_w0, %rd8;
    cvt.u64.u32 %rd_ws16, %r12; shl.b64 %rd_ws16, %rd_ws16, 4;

    shr.u32 %r25, %r6, 7; mul.wide.u32 %rd8, %r25, %r15; shl.b64 %rd8, %rd8, 2; add.u64 %rd_ds0, %rd_ds0, %rd8;
    mul.wide.u32 %rd8, %r32, %r14; shl.b64 %rd8, %rd8, 2; add.u64 %rd_pb, %rd3, %rd8;

    mov.u64 %rd10, s_x; cvt.u64.u32 %rd11, %r19; add.u64 %rd_sx0, %rd10, %rd11; add.u64 %rd_sx1, %rd_sx0, 8192;
    and.b64 %rd_da0, %rd10, 0x3FFFF; shr.b64 %rd_da0, %rd_da0, 4; or.b64 %rd_da0, %rd_da0, 0x4000004000010000;
    add.u64 %rd_da1, %rd_da0, 512;

    mov.u64 %rd10, s_w; add.u64 %rd_sw0, %rd10, %rd11; add.u64 %rd_sw1, %rd_sw0, 16384;
    and.b64 %rd_db0, %rd10, 0x3FFFF; shr.b64 %rd_db0, %rd_db0, 4; or.b64 %rd_db0, %rd_db0, 0x4000004000010000;
    add.u64 %rd_db1, %rd_db0, 1024;

    mov.u64 %rd_stok, s_w;
    add.u64 %rd_swt, %rd_stok, 256;
    shl.b32 %r23, %r2, 4; add.u32 %r23, %r23, %r4;
    add.u32 %r24, %r23, 8;
    shl.b32 %r26, %r5, 1; add.u32 %r26, %r6, %r26;

    mov.u32 %r36, %ctaid.z; shl.b32 %r36, %r36, 6;
    mov.u32 %r41, %nctaid.z; shl.b32 %r41, %r41, 6;
L_MW16GU_TB:
    setp.ge.u32 %p0, %r36, %r33;
    @%p0 bra L_MW16GU_EXIT;
    sub.u32 %r37, %r33, %r36; min.u32 %r37, %r37, 64;
    sub.u32 %r38, %r37, 1;

    setp.lt.u32 %p1, %r0, 64;
    @!%p1 bra L_MW16GU_PT_DONE;
    min.u32 %r25, %r0, %r38; add.u32 %r25, %r36, %r25;
    cvt.u64.u32 %rd15, %r25; shl.b64 %rd15, %rd15, 2;
    add.u64 %rd16, %rd_pb, %rd15; ld.global.u32 %r27, [%rd16];
    cvt.u64.u32 %rd14, %r0; shl.b64 %rd14, %rd14, 2;
    add.u64 %rd16, %rd_stok, %rd14; st.shared.u32 [%rd16], %r27;

L_MW16GU_PT_DONE:
    bar.sync 0;
    cvt.u64.u32 %rd14, %r17; shl.b64 %rd14, %rd14, 2; add.u64 %rd14, %rd_stok, %rd14;
    ld.shared.u32 %r21, [%rd14 +   0]; shr.u32 %r21, %r21, 3; mul.wide.u32 %rd_x0, %r21, %r12; shl.b64 %rd_x0, %rd_x0, 2; add.u64 %rd_x0, %rd_x0, %rd9_x; add.u64 %rd_x0, %rd0, %rd_x0;
    ld.shared.u32 %r21, [%rd14 +  64]; shr.u32 %r21, %r21, 3; mul.wide.u32 %rd_x1, %r21, %r12; shl.b64 %rd_x1, %rd_x1, 2; add.u64 %rd_x1, %rd_x1, %rd9_x; add.u64 %rd_x1, %rd0, %rd_x1;
    ld.shared.u32 %r21, [%rd14 + 128]; shr.u32 %r21, %r21, 3; mul.wide.u32 %rd_x2, %r21, %r12; shl.b64 %rd_x2, %rd_x2, 2; add.u64 %rd_x2, %rd_x2, %rd9_x; add.u64 %rd_x2, %rd0, %rd_x2;
    ld.shared.u32 %r21, [%rd14 + 192]; shr.u32 %r21, %r21, 3; mul.wide.u32 %rd_x3, %r21, %r12; shl.b64 %rd_x3, %rd_x3, 2; add.u64 %rd_x3, %rd_x3, %rd9_x; add.u64 %rd_x3, %rd0, %rd_x3;
    setp.lt.u32 %p0, %r23, %r37;
    setp.lt.u32 %p1, %r24, %r37;
    cvt.u64.u32 %rd14, %r23; shl.b64 %rd14, %rd14, 2; add.u64 %rd14, %rd_stok, %rd14; ld.shared.u32 %r27, [%rd14];
    cvt.u64.u32 %rd14, %r24; shl.b64 %rd14, %rd14, 2; add.u64 %rd14, %rd_stok, %rd14; ld.shared.u32 %r29, [%rd14];

    cvt.u64.u32 %rd15, %r26;
    mul.wide.u32 %rd_o0, %r27, %r11; add.u64 %rd_o0, %rd_o0, %rd15; shl.b64 %rd_o0, %rd_o0, 2; add.u64 %rd_o0, %rd5, %rd_o0;
    mul.wide.u32 %rd_o1, %r29, %r11; add.u64 %rd_o1, %rd_o1, %rd15; shl.b64 %rd_o1, %rd_o1, 2; add.u64 %rd_o1, %rd5, %rd_o1;

    bar.sync 0;

    mov.f32 %fa0, 0.0; mov.f32 %fa1, 0.0; mov.f32 %fa2, 0.0; mov.f32 %fa3, 0.0; mov.f32 %fa4, 0.0; mov.f32 %fa5, 0.0; mov.f32 %fa6, 0.0; mov.f32 %fa7, 0.0;
    mov.f32 %fa8, 0.0; mov.f32 %fa9, 0.0; mov.f32 %fa10, 0.0; mov.f32 %fa11, 0.0; mov.f32 %fa12, 0.0; mov.f32 %fa13, 0.0; mov.f32 %fa14, 0.0; mov.f32 %fa15, 0.0;
    mov.f32 %fa16, 0.0; mov.f32 %fa17, 0.0; mov.f32 %fa18, 0.0; mov.f32 %fa19, 0.0; mov.f32 %fa20, 0.0; mov.f32 %fa21, 0.0; mov.f32 %fa22, 0.0; mov.f32 %fa23, 0.0;
    mov.f32 %fa24, 0.0; mov.f32 %fa25, 0.0; mov.f32 %fa26, 0.0; mov.f32 %fa27, 0.0; mov.f32 %fa28, 0.0; mov.f32 %fa29, 0.0; mov.f32 %fa30, 0.0; mov.f32 %fa31, 0.0;
    mov.f32 %fa32, 0.0; mov.f32 %fa33, 0.0; mov.f32 %fa34, 0.0; mov.f32 %fa35, 0.0; mov.f32 %fa36, 0.0; mov.f32 %fa37, 0.0; mov.f32 %fa38, 0.0; mov.f32 %fa39, 0.0;
    mov.f32 %fa40, 0.0; mov.f32 %fa41, 0.0; mov.f32 %fa42, 0.0; mov.f32 %fa43, 0.0; mov.f32 %fa44, 0.0; mov.f32 %fa45, 0.0; mov.f32 %fa46, 0.0; mov.f32 %fa47, 0.0;
    mov.f32 %fa48, 0.0; mov.f32 %fa49, 0.0; mov.f32 %fa50, 0.0; mov.f32 %fa51, 0.0; mov.f32 %fa52, 0.0; mov.f32 %fa53, 0.0; mov.f32 %fa54, 0.0; mov.f32 %fa55, 0.0;
    mov.f32 %fa56, 0.0; mov.f32 %fa57, 0.0; mov.f32 %fa58, 0.0; mov.f32 %fa59, 0.0; mov.f32 %fa60, 0.0; mov.f32 %fa61, 0.0; mov.f32 %fa62, 0.0; mov.f32 %fa63, 0.0;

    mov.u64 %rd8, %rd_ds0;
    mov.u64 %rd_kx, 0;
    mov.u64 %rd_kw, 0;
    // Prologue: load kb=0, kh=0 (k=0..63) into buf 0
    add.u64 %rd18, %rd_x0, %rd_kx; ld.global.v4.f32 {%fx0, %fx1, %fx2, %fx3}, [%rd18 + 0]; ld.global.v4.f32 {%fx4, %fx5, %fx6, %fx7}, [%rd18 + 16];
    cvt.rn.bf16x2.f32 %hb0, %fx1, %fx0; cvt.rn.bf16x2.f32 %hb1, %fx3, %fx2; cvt.rn.bf16x2.f32 %hb2, %fx5, %fx4; cvt.rn.bf16x2.f32 %hb3, %fx7, %fx6; st.shared.v4.b32 [%rd_sx0 +    0], {%hb0, %hb1, %hb2, %hb3};
    add.u64 %rd18, %rd_x1, %rd_kx; ld.global.v4.f32 {%fx0, %fx1, %fx2, %fx3}, [%rd18 + 0]; ld.global.v4.f32 {%fx4, %fx5, %fx6, %fx7}, [%rd18 + 16];
    cvt.rn.bf16x2.f32 %hb0, %fx1, %fx0; cvt.rn.bf16x2.f32 %hb1, %fx3, %fx2; cvt.rn.bf16x2.f32 %hb2, %fx5, %fx4; cvt.rn.bf16x2.f32 %hb3, %fx7, %fx6; st.shared.v4.b32 [%rd_sx0 + 2048], {%hb0, %hb1, %hb2, %hb3};
    add.u64 %rd18, %rd_x2, %rd_kx; ld.global.v4.f32 {%fx0, %fx1, %fx2, %fx3}, [%rd18 + 0]; ld.global.v4.f32 {%fx4, %fx5, %fx6, %fx7}, [%rd18 + 16];
    cvt.rn.bf16x2.f32 %hb0, %fx1, %fx0; cvt.rn.bf16x2.f32 %hb1, %fx3, %fx2; cvt.rn.bf16x2.f32 %hb2, %fx5, %fx4; cvt.rn.bf16x2.f32 %hb3, %fx7, %fx6; st.shared.v4.b32 [%rd_sx0 + 4096], {%hb0, %hb1, %hb2, %hb3};
    add.u64 %rd18, %rd_x3, %rd_kx; ld.global.v4.f32 {%fx0, %fx1, %fx2, %fx3}, [%rd18 + 0]; ld.global.v4.f32 {%fx4, %fx5, %fx6, %fx7}, [%rd18 + 16];
    cvt.rn.bf16x2.f32 %hb0, %fx1, %fx0; cvt.rn.bf16x2.f32 %hb1, %fx3, %fx2; cvt.rn.bf16x2.f32 %hb2, %fx5, %fx4; cvt.rn.bf16x2.f32 %hb3, %fx7, %fx6; st.shared.v4.b32 [%rd_sx0 + 6144], {%hb0, %hb1, %hb2, %hb3};
    add.u64 %rd18, %rd_w0, %rd_kw;
    ld.global.nc.v2.u32 {%rw0, %rw1}, [%rd18]; mov.b32 {%he0, %he1}, %rw0; cvt.rn.f16x2.e4m3x2 %hp0, %he0; cvt.rn.f16x2.e4m3x2 %hp1, %he1;
    mov.b32 {%h0, %h1}, %hp0; cvt.f32.f16 %fx0, %h0; cvt.f32.f16 %fx1, %h1; cvt.rn.bf16x2.f32 %hb0, %fx1, %fx0; mov.b32 {%h0, %h1}, %hp1; cvt.f32.f16 %fx2, %h0; cvt.f32.f16 %fx3, %h1; cvt.rn.bf16x2.f32 %hb1, %fx3, %fx2;
    mov.b32 {%he0, %he1}, %rw1; cvt.rn.f16x2.e4m3x2 %hp0, %he0; cvt.rn.f16x2.e4m3x2 %hp1, %he1; mov.b32 {%h0, %h1}, %hp0; cvt.f32.f16 %fx0, %h0; cvt.f32.f16 %fx1, %h1; cvt.rn.bf16x2.f32 %hb2, %fx1, %fx0; mov.b32 {%h0, %h1}, %hp1; cvt.f32.f16 %fx2, %h0; cvt.f32.f16 %fx3, %h1; cvt.rn.bf16x2.f32 %hb3, %fx3, %fx2; st.shared.v4.b32 [%rd_sw0 +     0], {%hb0, %hb1, %hb2, %hb3};
    add.u64 %rd18, %rd18, %rd_ws16; ld.global.nc.v2.u32 {%rw0, %rw1}, [%rd18]; mov.b32 {%he0, %he1}, %rw0; cvt.rn.f16x2.e4m3x2 %hp0, %he0; cvt.rn.f16x2.e4m3x2 %hp1, %he1;
    mov.b32 {%h0, %h1}, %hp0; cvt.f32.f16 %fx0, %h0; cvt.f32.f16 %fx1, %h1; cvt.rn.bf16x2.f32 %hb0, %fx1, %fx0; mov.b32 {%h0, %h1}, %hp1; cvt.f32.f16 %fx2, %h0; cvt.f32.f16 %fx3, %h1; cvt.rn.bf16x2.f32 %hb1, %fx3, %fx2;
    mov.b32 {%he0, %he1}, %rw1; cvt.rn.f16x2.e4m3x2 %hp0, %he0; cvt.rn.f16x2.e4m3x2 %hp1, %he1; mov.b32 {%h0, %h1}, %hp0; cvt.f32.f16 %fx0, %h0; cvt.f32.f16 %fx1, %h1; cvt.rn.bf16x2.f32 %hb2, %fx1, %fx0; mov.b32 {%h0, %h1}, %hp1; cvt.f32.f16 %fx2, %h0; cvt.f32.f16 %fx3, %h1; cvt.rn.bf16x2.f32 %hb3, %fx3, %fx2; st.shared.v4.b32 [%rd_sw0 +  2048], {%hb0, %hb1, %hb2, %hb3};
    add.u64 %rd18, %rd18, %rd_ws16; ld.global.nc.v2.u32 {%rw0, %rw1}, [%rd18]; mov.b32 {%he0, %he1}, %rw0; cvt.rn.f16x2.e4m3x2 %hp0, %he0; cvt.rn.f16x2.e4m3x2 %hp1, %he1;
    mov.b32 {%h0, %h1}, %hp0; cvt.f32.f16 %fx0, %h0; cvt.f32.f16 %fx1, %h1; cvt.rn.bf16x2.f32 %hb0, %fx1, %fx0; mov.b32 {%h0, %h1}, %hp1; cvt.f32.f16 %fx2, %h0; cvt.f32.f16 %fx3, %h1; cvt.rn.bf16x2.f32 %hb1, %fx3, %fx2;
    mov.b32 {%he0, %he1}, %rw1; cvt.rn.f16x2.e4m3x2 %hp0, %he0; cvt.rn.f16x2.e4m3x2 %hp1, %he1; mov.b32 {%h0, %h1}, %hp0; cvt.f32.f16 %fx0, %h0; cvt.f32.f16 %fx1, %h1; cvt.rn.bf16x2.f32 %hb2, %fx1, %fx0; mov.b32 {%h0, %h1}, %hp1; cvt.f32.f16 %fx2, %h0; cvt.f32.f16 %fx3, %h1; cvt.rn.bf16x2.f32 %hb3, %fx3, %fx2; st.shared.v4.b32 [%rd_sw0 +  4096], {%hb0, %hb1, %hb2, %hb3};
    add.u64 %rd18, %rd18, %rd_ws16; ld.global.nc.v2.u32 {%rw0, %rw1}, [%rd18]; mov.b32 {%he0, %he1}, %rw0; cvt.rn.f16x2.e4m3x2 %hp0, %he0; cvt.rn.f16x2.e4m3x2 %hp1, %he1;
    mov.b32 {%h0, %h1}, %hp0; cvt.f32.f16 %fx0, %h0; cvt.f32.f16 %fx1, %h1; cvt.rn.bf16x2.f32 %hb0, %fx1, %fx0; mov.b32 {%h0, %h1}, %hp1; cvt.f32.f16 %fx2, %h0; cvt.f32.f16 %fx3, %h1; cvt.rn.bf16x2.f32 %hb1, %fx3, %fx2;
    mov.b32 {%he0, %he1}, %rw1; cvt.rn.f16x2.e4m3x2 %hp0, %he0; cvt.rn.f16x2.e4m3x2 %hp1, %he1; mov.b32 {%h0, %h1}, %hp0; cvt.f32.f16 %fx0, %h0; cvt.f32.f16 %fx1, %h1; cvt.rn.bf16x2.f32 %hb2, %fx1, %fx0; mov.b32 {%h0, %h1}, %hp1; cvt.f32.f16 %fx2, %h0; cvt.f32.f16 %fx3, %h1; cvt.rn.bf16x2.f32 %hb3, %fx3, %fx2; st.shared.v4.b32 [%rd_sw0 +  6144], {%hb0, %hb1, %hb2, %hb3};
    add.u64 %rd18, %rd18, %rd_ws16; ld.global.nc.v2.u32 {%rw0, %rw1}, [%rd18]; mov.b32 {%he0, %he1}, %rw0; cvt.rn.f16x2.e4m3x2 %hp0, %he0; cvt.rn.f16x2.e4m3x2 %hp1, %he1;
    mov.b32 {%h0, %h1}, %hp0; cvt.f32.f16 %fx0, %h0; cvt.f32.f16 %fx1, %h1; cvt.rn.bf16x2.f32 %hb0, %fx1, %fx0; mov.b32 {%h0, %h1}, %hp1; cvt.f32.f16 %fx2, %h0; cvt.f32.f16 %fx3, %h1; cvt.rn.bf16x2.f32 %hb1, %fx3, %fx2;
    mov.b32 {%he0, %he1}, %rw1; cvt.rn.f16x2.e4m3x2 %hp0, %he0; cvt.rn.f16x2.e4m3x2 %hp1, %he1; mov.b32 {%h0, %h1}, %hp0; cvt.f32.f16 %fx0, %h0; cvt.f32.f16 %fx1, %h1; cvt.rn.bf16x2.f32 %hb2, %fx1, %fx0; mov.b32 {%h0, %h1}, %hp1; cvt.f32.f16 %fx2, %h0; cvt.f32.f16 %fx3, %h1; cvt.rn.bf16x2.f32 %hb3, %fx3, %fx2; st.shared.v4.b32 [%rd_sw0 +  8192], {%hb0, %hb1, %hb2, %hb3};
    add.u64 %rd18, %rd18, %rd_ws16; ld.global.nc.v2.u32 {%rw0, %rw1}, [%rd18]; mov.b32 {%he0, %he1}, %rw0; cvt.rn.f16x2.e4m3x2 %hp0, %he0; cvt.rn.f16x2.e4m3x2 %hp1, %he1;
    mov.b32 {%h0, %h1}, %hp0; cvt.f32.f16 %fx0, %h0; cvt.f32.f16 %fx1, %h1; cvt.rn.bf16x2.f32 %hb0, %fx1, %fx0; mov.b32 {%h0, %h1}, %hp1; cvt.f32.f16 %fx2, %h0; cvt.f32.f16 %fx3, %h1; cvt.rn.bf16x2.f32 %hb1, %fx3, %fx2;
    mov.b32 {%he0, %he1}, %rw1; cvt.rn.f16x2.e4m3x2 %hp0, %he0; cvt.rn.f16x2.e4m3x2 %hp1, %he1; mov.b32 {%h0, %h1}, %hp0; cvt.f32.f16 %fx0, %h0; cvt.f32.f16 %fx1, %h1; cvt.rn.bf16x2.f32 %hb2, %fx1, %fx0; mov.b32 {%h0, %h1}, %hp1; cvt.f32.f16 %fx2, %h0; cvt.f32.f16 %fx3, %h1; cvt.rn.bf16x2.f32 %hb3, %fx3, %fx2; st.shared.v4.b32 [%rd_sw0 + 10240], {%hb0, %hb1, %hb2, %hb3};
    add.u64 %rd18, %rd18, %rd_ws16; ld.global.nc.v2.u32 {%rw0, %rw1}, [%rd18]; mov.b32 {%he0, %he1}, %rw0; cvt.rn.f16x2.e4m3x2 %hp0, %he0; cvt.rn.f16x2.e4m3x2 %hp1, %he1;
    mov.b32 {%h0, %h1}, %hp0; cvt.f32.f16 %fx0, %h0; cvt.f32.f16 %fx1, %h1; cvt.rn.bf16x2.f32 %hb0, %fx1, %fx0; mov.b32 {%h0, %h1}, %hp1; cvt.f32.f16 %fx2, %h0; cvt.f32.f16 %fx3, %h1; cvt.rn.bf16x2.f32 %hb1, %fx3, %fx2;
    mov.b32 {%he0, %he1}, %rw1; cvt.rn.f16x2.e4m3x2 %hp0, %he0; cvt.rn.f16x2.e4m3x2 %hp1, %he1; mov.b32 {%h0, %h1}, %hp0; cvt.f32.f16 %fx0, %h0; cvt.f32.f16 %fx1, %h1; cvt.rn.bf16x2.f32 %hb2, %fx1, %fx0; mov.b32 {%h0, %h1}, %hp1; cvt.f32.f16 %fx2, %h0; cvt.f32.f16 %fx3, %h1; cvt.rn.bf16x2.f32 %hb3, %fx3, %fx2; st.shared.v4.b32 [%rd_sw0 + 12288], {%hb0, %hb1, %hb2, %hb3};
    add.u64 %rd18, %rd18, %rd_ws16; ld.global.nc.v2.u32 {%rw0, %rw1}, [%rd18]; mov.b32 {%he0, %he1}, %rw0; cvt.rn.f16x2.e4m3x2 %hp0, %he0; cvt.rn.f16x2.e4m3x2 %hp1, %he1;
    mov.b32 {%h0, %h1}, %hp0; cvt.f32.f16 %fx0, %h0; cvt.f32.f16 %fx1, %h1; cvt.rn.bf16x2.f32 %hb0, %fx1, %fx0; mov.b32 {%h0, %h1}, %hp1; cvt.f32.f16 %fx2, %h0; cvt.f32.f16 %fx3, %h1; cvt.rn.bf16x2.f32 %hb1, %fx3, %fx2;
    mov.b32 {%he0, %he1}, %rw1; cvt.rn.f16x2.e4m3x2 %hp0, %he0; cvt.rn.f16x2.e4m3x2 %hp1, %he1; mov.b32 {%h0, %h1}, %hp0; cvt.f32.f16 %fx0, %h0; cvt.f32.f16 %fx1, %h1; cvt.rn.bf16x2.f32 %hb2, %fx1, %fx0; mov.b32 {%h0, %h1}, %hp1; cvt.f32.f16 %fx2, %h0; cvt.f32.f16 %fx3, %h1; cvt.rn.bf16x2.f32 %hb3, %fx3, %fx2; st.shared.v4.b32 [%rd_sw0 + 14336], {%hb0, %hb1, %hb2, %hb3};
    bar.sync 0;
    fence.proxy.async.shared::cta;

    mov.u32 %r28, 0;
L_MW16GU_KB:
    // Half 0 (buf 0, k=0..63): clear %ft via scaleD=0 on first MMA
    wgmma.fence.sync.aligned;
    wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%ft0,%ft1,%ft2,%ft3,%ft4,%ft5,%ft6,%ft7,%ft8,%ft9,%ft10,%ft11,%ft12,%ft13,%ft14,%ft15,%ft16,%ft17,%ft18,%ft19,%ft20,%ft21,%ft22,%ft23,%ft24,%ft25,%ft26,%ft27,%ft28,%ft29,%ft30,%ft31,%ft32,%ft33,%ft34,%ft35,%ft36,%ft37,%ft38,%ft39,%ft40,%ft41,%ft42,%ft43,%ft44,%ft45,%ft46,%ft47,%ft48,%ft49,%ft50,%ft51,%ft52,%ft53,%ft54,%ft55,%ft56,%ft57,%ft58,%ft59,%ft60,%ft61,%ft62,%ft63}, %rd_da0, %rd_db0, 0, 1, 1, 0, 0;
    add.u64 %rd_ta, %rd_da0, 2; add.u64 %rd_tb, %rd_db0, 2;
    wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%ft0,%ft1,%ft2,%ft3,%ft4,%ft5,%ft6,%ft7,%ft8,%ft9,%ft10,%ft11,%ft12,%ft13,%ft14,%ft15,%ft16,%ft17,%ft18,%ft19,%ft20,%ft21,%ft22,%ft23,%ft24,%ft25,%ft26,%ft27,%ft28,%ft29,%ft30,%ft31,%ft32,%ft33,%ft34,%ft35,%ft36,%ft37,%ft38,%ft39,%ft40,%ft41,%ft42,%ft43,%ft44,%ft45,%ft46,%ft47,%ft48,%ft49,%ft50,%ft51,%ft52,%ft53,%ft54,%ft55,%ft56,%ft57,%ft58,%ft59,%ft60,%ft61,%ft62,%ft63}, %rd_ta, %rd_tb, 1, 1, 1, 0, 0;
    add.u64 %rd_ta, %rd_da0, 4; add.u64 %rd_tb, %rd_db0, 4;
    wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%ft0,%ft1,%ft2,%ft3,%ft4,%ft5,%ft6,%ft7,%ft8,%ft9,%ft10,%ft11,%ft12,%ft13,%ft14,%ft15,%ft16,%ft17,%ft18,%ft19,%ft20,%ft21,%ft22,%ft23,%ft24,%ft25,%ft26,%ft27,%ft28,%ft29,%ft30,%ft31,%ft32,%ft33,%ft34,%ft35,%ft36,%ft37,%ft38,%ft39,%ft40,%ft41,%ft42,%ft43,%ft44,%ft45,%ft46,%ft47,%ft48,%ft49,%ft50,%ft51,%ft52,%ft53,%ft54,%ft55,%ft56,%ft57,%ft58,%ft59,%ft60,%ft61,%ft62,%ft63}, %rd_ta, %rd_tb, 1, 1, 1, 0, 0;
    add.u64 %rd_ta, %rd_da0, 6; add.u64 %rd_tb, %rd_db0, 6;
    wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%ft0,%ft1,%ft2,%ft3,%ft4,%ft5,%ft6,%ft7,%ft8,%ft9,%ft10,%ft11,%ft12,%ft13,%ft14,%ft15,%ft16,%ft17,%ft18,%ft19,%ft20,%ft21,%ft22,%ft23,%ft24,%ft25,%ft26,%ft27,%ft28,%ft29,%ft30,%ft31,%ft32,%ft33,%ft34,%ft35,%ft36,%ft37,%ft38,%ft39,%ft40,%ft41,%ft42,%ft43,%ft44,%ft45,%ft46,%ft47,%ft48,%ft49,%ft50,%ft51,%ft52,%ft53,%ft54,%ft55,%ft56,%ft57,%ft58,%ft59,%ft60,%ft61,%ft62,%ft63}, %rd_ta, %rd_tb, 1, 1, 1, 0, 0;
    wgmma.commit_group.sync.aligned;

    // Overlap: load kh=1 (k=64..127) into buf 1 while WGMMA reads buf 0
    add.u64 %rd_kx, %rd_kx, 256;
    add.u64 %rd_kw, %rd_kw, 64;
    add.u64 %rd18, %rd_x0, %rd_kx; ld.global.v4.f32 {%fx0, %fx1, %fx2, %fx3}, [%rd18 + 0]; ld.global.v4.f32 {%fx4, %fx5, %fx6, %fx7}, [%rd18 + 16];
    cvt.rn.bf16x2.f32 %hb0, %fx1, %fx0; cvt.rn.bf16x2.f32 %hb1, %fx3, %fx2; cvt.rn.bf16x2.f32 %hb2, %fx5, %fx4; cvt.rn.bf16x2.f32 %hb3, %fx7, %fx6; st.shared.v4.b32 [%rd_sx1 +    0], {%hb0, %hb1, %hb2, %hb3};
    add.u64 %rd18, %rd_x1, %rd_kx; ld.global.v4.f32 {%fx0, %fx1, %fx2, %fx3}, [%rd18 + 0]; ld.global.v4.f32 {%fx4, %fx5, %fx6, %fx7}, [%rd18 + 16];
    cvt.rn.bf16x2.f32 %hb0, %fx1, %fx0; cvt.rn.bf16x2.f32 %hb1, %fx3, %fx2; cvt.rn.bf16x2.f32 %hb2, %fx5, %fx4; cvt.rn.bf16x2.f32 %hb3, %fx7, %fx6; st.shared.v4.b32 [%rd_sx1 + 2048], {%hb0, %hb1, %hb2, %hb3};
    add.u64 %rd18, %rd_x2, %rd_kx; ld.global.v4.f32 {%fx0, %fx1, %fx2, %fx3}, [%rd18 + 0]; ld.global.v4.f32 {%fx4, %fx5, %fx6, %fx7}, [%rd18 + 16];
    cvt.rn.bf16x2.f32 %hb0, %fx1, %fx0; cvt.rn.bf16x2.f32 %hb1, %fx3, %fx2; cvt.rn.bf16x2.f32 %hb2, %fx5, %fx4; cvt.rn.bf16x2.f32 %hb3, %fx7, %fx6; st.shared.v4.b32 [%rd_sx1 + 4096], {%hb0, %hb1, %hb2, %hb3};
    add.u64 %rd18, %rd_x3, %rd_kx; ld.global.v4.f32 {%fx0, %fx1, %fx2, %fx3}, [%rd18 + 0]; ld.global.v4.f32 {%fx4, %fx5, %fx6, %fx7}, [%rd18 + 16];
    cvt.rn.bf16x2.f32 %hb0, %fx1, %fx0; cvt.rn.bf16x2.f32 %hb1, %fx3, %fx2; cvt.rn.bf16x2.f32 %hb2, %fx5, %fx4; cvt.rn.bf16x2.f32 %hb3, %fx7, %fx6; st.shared.v4.b32 [%rd_sx1 + 6144], {%hb0, %hb1, %hb2, %hb3};
    add.u64 %rd18, %rd_w0, %rd_kw;
    ld.global.nc.v2.u32 {%rw0, %rw1}, [%rd18]; mov.b32 {%he0, %he1}, %rw0; cvt.rn.f16x2.e4m3x2 %hp0, %he0; cvt.rn.f16x2.e4m3x2 %hp1, %he1;
    mov.b32 {%h0, %h1}, %hp0; cvt.f32.f16 %fx0, %h0; cvt.f32.f16 %fx1, %h1; cvt.rn.bf16x2.f32 %hb0, %fx1, %fx0; mov.b32 {%h0, %h1}, %hp1; cvt.f32.f16 %fx2, %h0; cvt.f32.f16 %fx3, %h1; cvt.rn.bf16x2.f32 %hb1, %fx3, %fx2;
    mov.b32 {%he0, %he1}, %rw1; cvt.rn.f16x2.e4m3x2 %hp0, %he0; cvt.rn.f16x2.e4m3x2 %hp1, %he1; mov.b32 {%h0, %h1}, %hp0; cvt.f32.f16 %fx0, %h0; cvt.f32.f16 %fx1, %h1; cvt.rn.bf16x2.f32 %hb2, %fx1, %fx0; mov.b32 {%h0, %h1}, %hp1; cvt.f32.f16 %fx2, %h0; cvt.f32.f16 %fx3, %h1; cvt.rn.bf16x2.f32 %hb3, %fx3, %fx2; st.shared.v4.b32 [%rd_sw1 +     0], {%hb0, %hb1, %hb2, %hb3};
    add.u64 %rd18, %rd18, %rd_ws16; ld.global.nc.v2.u32 {%rw0, %rw1}, [%rd18]; mov.b32 {%he0, %he1}, %rw0; cvt.rn.f16x2.e4m3x2 %hp0, %he0; cvt.rn.f16x2.e4m3x2 %hp1, %he1;
    mov.b32 {%h0, %h1}, %hp0; cvt.f32.f16 %fx0, %h0; cvt.f32.f16 %fx1, %h1; cvt.rn.bf16x2.f32 %hb0, %fx1, %fx0; mov.b32 {%h0, %h1}, %hp1; cvt.f32.f16 %fx2, %h0; cvt.f32.f16 %fx3, %h1; cvt.rn.bf16x2.f32 %hb1, %fx3, %fx2;
    mov.b32 {%he0, %he1}, %rw1; cvt.rn.f16x2.e4m3x2 %hp0, %he0; cvt.rn.f16x2.e4m3x2 %hp1, %he1; mov.b32 {%h0, %h1}, %hp0; cvt.f32.f16 %fx0, %h0; cvt.f32.f16 %fx1, %h1; cvt.rn.bf16x2.f32 %hb2, %fx1, %fx0; mov.b32 {%h0, %h1}, %hp1; cvt.f32.f16 %fx2, %h0; cvt.f32.f16 %fx3, %h1; cvt.rn.bf16x2.f32 %hb3, %fx3, %fx2; st.shared.v4.b32 [%rd_sw1 +  2048], {%hb0, %hb1, %hb2, %hb3};
    add.u64 %rd18, %rd18, %rd_ws16; ld.global.nc.v2.u32 {%rw0, %rw1}, [%rd18]; mov.b32 {%he0, %he1}, %rw0; cvt.rn.f16x2.e4m3x2 %hp0, %he0; cvt.rn.f16x2.e4m3x2 %hp1, %he1;
    mov.b32 {%h0, %h1}, %hp0; cvt.f32.f16 %fx0, %h0; cvt.f32.f16 %fx1, %h1; cvt.rn.bf16x2.f32 %hb0, %fx1, %fx0; mov.b32 {%h0, %h1}, %hp1; cvt.f32.f16 %fx2, %h0; cvt.f32.f16 %fx3, %h1; cvt.rn.bf16x2.f32 %hb1, %fx3, %fx2;
    mov.b32 {%he0, %he1}, %rw1; cvt.rn.f16x2.e4m3x2 %hp0, %he0; cvt.rn.f16x2.e4m3x2 %hp1, %he1; mov.b32 {%h0, %h1}, %hp0; cvt.f32.f16 %fx0, %h0; cvt.f32.f16 %fx1, %h1; cvt.rn.bf16x2.f32 %hb2, %fx1, %fx0; mov.b32 {%h0, %h1}, %hp1; cvt.f32.f16 %fx2, %h0; cvt.f32.f16 %fx3, %h1; cvt.rn.bf16x2.f32 %hb3, %fx3, %fx2; st.shared.v4.b32 [%rd_sw1 +  4096], {%hb0, %hb1, %hb2, %hb3};
    add.u64 %rd18, %rd18, %rd_ws16; ld.global.nc.v2.u32 {%rw0, %rw1}, [%rd18]; mov.b32 {%he0, %he1}, %rw0; cvt.rn.f16x2.e4m3x2 %hp0, %he0; cvt.rn.f16x2.e4m3x2 %hp1, %he1;
    mov.b32 {%h0, %h1}, %hp0; cvt.f32.f16 %fx0, %h0; cvt.f32.f16 %fx1, %h1; cvt.rn.bf16x2.f32 %hb0, %fx1, %fx0; mov.b32 {%h0, %h1}, %hp1; cvt.f32.f16 %fx2, %h0; cvt.f32.f16 %fx3, %h1; cvt.rn.bf16x2.f32 %hb1, %fx3, %fx2;
    mov.b32 {%he0, %he1}, %rw1; cvt.rn.f16x2.e4m3x2 %hp0, %he0; cvt.rn.f16x2.e4m3x2 %hp1, %he1; mov.b32 {%h0, %h1}, %hp0; cvt.f32.f16 %fx0, %h0; cvt.f32.f16 %fx1, %h1; cvt.rn.bf16x2.f32 %hb2, %fx1, %fx0; mov.b32 {%h0, %h1}, %hp1; cvt.f32.f16 %fx2, %h0; cvt.f32.f16 %fx3, %h1; cvt.rn.bf16x2.f32 %hb3, %fx3, %fx2; st.shared.v4.b32 [%rd_sw1 +  6144], {%hb0, %hb1, %hb2, %hb3};
    add.u64 %rd18, %rd18, %rd_ws16; ld.global.nc.v2.u32 {%rw0, %rw1}, [%rd18]; mov.b32 {%he0, %he1}, %rw0; cvt.rn.f16x2.e4m3x2 %hp0, %he0; cvt.rn.f16x2.e4m3x2 %hp1, %he1;
    mov.b32 {%h0, %h1}, %hp0; cvt.f32.f16 %fx0, %h0; cvt.f32.f16 %fx1, %h1; cvt.rn.bf16x2.f32 %hb0, %fx1, %fx0; mov.b32 {%h0, %h1}, %hp1; cvt.f32.f16 %fx2, %h0; cvt.f32.f16 %fx3, %h1; cvt.rn.bf16x2.f32 %hb1, %fx3, %fx2;
    mov.b32 {%he0, %he1}, %rw1; cvt.rn.f16x2.e4m3x2 %hp0, %he0; cvt.rn.f16x2.e4m3x2 %hp1, %he1; mov.b32 {%h0, %h1}, %hp0; cvt.f32.f16 %fx0, %h0; cvt.f32.f16 %fx1, %h1; cvt.rn.bf16x2.f32 %hb2, %fx1, %fx0; mov.b32 {%h0, %h1}, %hp1; cvt.f32.f16 %fx2, %h0; cvt.f32.f16 %fx3, %h1; cvt.rn.bf16x2.f32 %hb3, %fx3, %fx2; st.shared.v4.b32 [%rd_sw1 +  8192], {%hb0, %hb1, %hb2, %hb3};
    add.u64 %rd18, %rd18, %rd_ws16; ld.global.nc.v2.u32 {%rw0, %rw1}, [%rd18]; mov.b32 {%he0, %he1}, %rw0; cvt.rn.f16x2.e4m3x2 %hp0, %he0; cvt.rn.f16x2.e4m3x2 %hp1, %he1;
    mov.b32 {%h0, %h1}, %hp0; cvt.f32.f16 %fx0, %h0; cvt.f32.f16 %fx1, %h1; cvt.rn.bf16x2.f32 %hb0, %fx1, %fx0; mov.b32 {%h0, %h1}, %hp1; cvt.f32.f16 %fx2, %h0; cvt.f32.f16 %fx3, %h1; cvt.rn.bf16x2.f32 %hb1, %fx3, %fx2;
    mov.b32 {%he0, %he1}, %rw1; cvt.rn.f16x2.e4m3x2 %hp0, %he0; cvt.rn.f16x2.e4m3x2 %hp1, %he1; mov.b32 {%h0, %h1}, %hp0; cvt.f32.f16 %fx0, %h0; cvt.f32.f16 %fx1, %h1; cvt.rn.bf16x2.f32 %hb2, %fx1, %fx0; mov.b32 {%h0, %h1}, %hp1; cvt.f32.f16 %fx2, %h0; cvt.f32.f16 %fx3, %h1; cvt.rn.bf16x2.f32 %hb3, %fx3, %fx2; st.shared.v4.b32 [%rd_sw1 + 10240], {%hb0, %hb1, %hb2, %hb3};
    add.u64 %rd18, %rd18, %rd_ws16; ld.global.nc.v2.u32 {%rw0, %rw1}, [%rd18]; mov.b32 {%he0, %he1}, %rw0; cvt.rn.f16x2.e4m3x2 %hp0, %he0; cvt.rn.f16x2.e4m3x2 %hp1, %he1;
    mov.b32 {%h0, %h1}, %hp0; cvt.f32.f16 %fx0, %h0; cvt.f32.f16 %fx1, %h1; cvt.rn.bf16x2.f32 %hb0, %fx1, %fx0; mov.b32 {%h0, %h1}, %hp1; cvt.f32.f16 %fx2, %h0; cvt.f32.f16 %fx3, %h1; cvt.rn.bf16x2.f32 %hb1, %fx3, %fx2;
    mov.b32 {%he0, %he1}, %rw1; cvt.rn.f16x2.e4m3x2 %hp0, %he0; cvt.rn.f16x2.e4m3x2 %hp1, %he1; mov.b32 {%h0, %h1}, %hp0; cvt.f32.f16 %fx0, %h0; cvt.f32.f16 %fx1, %h1; cvt.rn.bf16x2.f32 %hb2, %fx1, %fx0; mov.b32 {%h0, %h1}, %hp1; cvt.f32.f16 %fx2, %h0; cvt.f32.f16 %fx3, %h1; cvt.rn.bf16x2.f32 %hb3, %fx3, %fx2; st.shared.v4.b32 [%rd_sw1 + 12288], {%hb0, %hb1, %hb2, %hb3};
    add.u64 %rd18, %rd18, %rd_ws16; ld.global.nc.v2.u32 {%rw0, %rw1}, [%rd18]; mov.b32 {%he0, %he1}, %rw0; cvt.rn.f16x2.e4m3x2 %hp0, %he0; cvt.rn.f16x2.e4m3x2 %hp1, %he1;
    mov.b32 {%h0, %h1}, %hp0; cvt.f32.f16 %fx0, %h0; cvt.f32.f16 %fx1, %h1; cvt.rn.bf16x2.f32 %hb0, %fx1, %fx0; mov.b32 {%h0, %h1}, %hp1; cvt.f32.f16 %fx2, %h0; cvt.f32.f16 %fx3, %h1; cvt.rn.bf16x2.f32 %hb1, %fx3, %fx2;
    mov.b32 {%he0, %he1}, %rw1; cvt.rn.f16x2.e4m3x2 %hp0, %he0; cvt.rn.f16x2.e4m3x2 %hp1, %he1; mov.b32 {%h0, %h1}, %hp0; cvt.f32.f16 %fx0, %h0; cvt.f32.f16 %fx1, %h1; cvt.rn.bf16x2.f32 %hb2, %fx1, %fx0; mov.b32 {%h0, %h1}, %hp1; cvt.f32.f16 %fx2, %h0; cvt.f32.f16 %fx3, %h1; cvt.rn.bf16x2.f32 %hb3, %fx3, %fx2; st.shared.v4.b32 [%rd_sw1 + 14336], {%hb0, %hb1, %hb2, %hb3};
    wgmma.wait_group.sync.aligned 0;
    bar.sync 0;
    fence.proxy.async.shared::cta;

    // Half 1 (buf 1, k=64..127): accumulate into %ft via scaleD=1
    wgmma.fence.sync.aligned;
    wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%ft0,%ft1,%ft2,%ft3,%ft4,%ft5,%ft6,%ft7,%ft8,%ft9,%ft10,%ft11,%ft12,%ft13,%ft14,%ft15,%ft16,%ft17,%ft18,%ft19,%ft20,%ft21,%ft22,%ft23,%ft24,%ft25,%ft26,%ft27,%ft28,%ft29,%ft30,%ft31,%ft32,%ft33,%ft34,%ft35,%ft36,%ft37,%ft38,%ft39,%ft40,%ft41,%ft42,%ft43,%ft44,%ft45,%ft46,%ft47,%ft48,%ft49,%ft50,%ft51,%ft52,%ft53,%ft54,%ft55,%ft56,%ft57,%ft58,%ft59,%ft60,%ft61,%ft62,%ft63}, %rd_da1, %rd_db1, 1, 1, 1, 0, 0;
    add.u64 %rd_ta, %rd_da1, 2; add.u64 %rd_tb, %rd_db1, 2;
    wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%ft0,%ft1,%ft2,%ft3,%ft4,%ft5,%ft6,%ft7,%ft8,%ft9,%ft10,%ft11,%ft12,%ft13,%ft14,%ft15,%ft16,%ft17,%ft18,%ft19,%ft20,%ft21,%ft22,%ft23,%ft24,%ft25,%ft26,%ft27,%ft28,%ft29,%ft30,%ft31,%ft32,%ft33,%ft34,%ft35,%ft36,%ft37,%ft38,%ft39,%ft40,%ft41,%ft42,%ft43,%ft44,%ft45,%ft46,%ft47,%ft48,%ft49,%ft50,%ft51,%ft52,%ft53,%ft54,%ft55,%ft56,%ft57,%ft58,%ft59,%ft60,%ft61,%ft62,%ft63}, %rd_ta, %rd_tb, 1, 1, 1, 0, 0;
    add.u64 %rd_ta, %rd_da1, 4; add.u64 %rd_tb, %rd_db1, 4;
    wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%ft0,%ft1,%ft2,%ft3,%ft4,%ft5,%ft6,%ft7,%ft8,%ft9,%ft10,%ft11,%ft12,%ft13,%ft14,%ft15,%ft16,%ft17,%ft18,%ft19,%ft20,%ft21,%ft22,%ft23,%ft24,%ft25,%ft26,%ft27,%ft28,%ft29,%ft30,%ft31,%ft32,%ft33,%ft34,%ft35,%ft36,%ft37,%ft38,%ft39,%ft40,%ft41,%ft42,%ft43,%ft44,%ft45,%ft46,%ft47,%ft48,%ft49,%ft50,%ft51,%ft52,%ft53,%ft54,%ft55,%ft56,%ft57,%ft58,%ft59,%ft60,%ft61,%ft62,%ft63}, %rd_ta, %rd_tb, 1, 1, 1, 0, 0;
    add.u64 %rd_ta, %rd_da1, 6; add.u64 %rd_tb, %rd_db1, 6;
    wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%ft0,%ft1,%ft2,%ft3,%ft4,%ft5,%ft6,%ft7,%ft8,%ft9,%ft10,%ft11,%ft12,%ft13,%ft14,%ft15,%ft16,%ft17,%ft18,%ft19,%ft20,%ft21,%ft22,%ft23,%ft24,%ft25,%ft26,%ft27,%ft28,%ft29,%ft30,%ft31,%ft32,%ft33,%ft34,%ft35,%ft36,%ft37,%ft38,%ft39,%ft40,%ft41,%ft42,%ft43,%ft44,%ft45,%ft46,%ft47,%ft48,%ft49,%ft50,%ft51,%ft52,%ft53,%ft54,%ft55,%ft56,%ft57,%ft58,%ft59,%ft60,%ft61,%ft62,%ft63}, %rd_ta, %rd_tb, 1, 1, 1, 0, 0;
    wgmma.commit_group.sync.aligned;

    add.u32 %r28, %r28, 1;
    setp.lt.u32 %p2, %r28, %r15;
    @!%p2 bra L_MW16GU_LAST;
    add.u64 %rd_kx, %rd_kx, 256;
    add.u64 %rd_kw, %rd_kw, 64;
    add.u64 %rd18, %rd_x0, %rd_kx; ld.global.v4.f32 {%fx0, %fx1, %fx2, %fx3}, [%rd18 + 0]; ld.global.v4.f32 {%fx4, %fx5, %fx6, %fx7}, [%rd18 + 16];
    cvt.rn.bf16x2.f32 %hb0, %fx1, %fx0; cvt.rn.bf16x2.f32 %hb1, %fx3, %fx2; cvt.rn.bf16x2.f32 %hb2, %fx5, %fx4; cvt.rn.bf16x2.f32 %hb3, %fx7, %fx6; st.shared.v4.b32 [%rd_sx0 +    0], {%hb0, %hb1, %hb2, %hb3};
    add.u64 %rd18, %rd_x1, %rd_kx; ld.global.v4.f32 {%fx0, %fx1, %fx2, %fx3}, [%rd18 + 0]; ld.global.v4.f32 {%fx4, %fx5, %fx6, %fx7}, [%rd18 + 16];
    cvt.rn.bf16x2.f32 %hb0, %fx1, %fx0; cvt.rn.bf16x2.f32 %hb1, %fx3, %fx2; cvt.rn.bf16x2.f32 %hb2, %fx5, %fx4; cvt.rn.bf16x2.f32 %hb3, %fx7, %fx6; st.shared.v4.b32 [%rd_sx0 + 2048], {%hb0, %hb1, %hb2, %hb3};
    add.u64 %rd18, %rd_x2, %rd_kx; ld.global.v4.f32 {%fx0, %fx1, %fx2, %fx3}, [%rd18 + 0]; ld.global.v4.f32 {%fx4, %fx5, %fx6, %fx7}, [%rd18 + 16];
    cvt.rn.bf16x2.f32 %hb0, %fx1, %fx0; cvt.rn.bf16x2.f32 %hb1, %fx3, %fx2; cvt.rn.bf16x2.f32 %hb2, %fx5, %fx4; cvt.rn.bf16x2.f32 %hb3, %fx7, %fx6; st.shared.v4.b32 [%rd_sx0 + 4096], {%hb0, %hb1, %hb2, %hb3};
    add.u64 %rd18, %rd_x3, %rd_kx; ld.global.v4.f32 {%fx0, %fx1, %fx2, %fx3}, [%rd18 + 0]; ld.global.v4.f32 {%fx4, %fx5, %fx6, %fx7}, [%rd18 + 16];
    cvt.rn.bf16x2.f32 %hb0, %fx1, %fx0; cvt.rn.bf16x2.f32 %hb1, %fx3, %fx2; cvt.rn.bf16x2.f32 %hb2, %fx5, %fx4; cvt.rn.bf16x2.f32 %hb3, %fx7, %fx6; st.shared.v4.b32 [%rd_sx0 + 6144], {%hb0, %hb1, %hb2, %hb3};
    add.u64 %rd18, %rd_w0, %rd_kw;
    ld.global.nc.v2.u32 {%rw0, %rw1}, [%rd18]; mov.b32 {%he0, %he1}, %rw0; cvt.rn.f16x2.e4m3x2 %hp0, %he0; cvt.rn.f16x2.e4m3x2 %hp1, %he1;
    mov.b32 {%h0, %h1}, %hp0; cvt.f32.f16 %fx0, %h0; cvt.f32.f16 %fx1, %h1; cvt.rn.bf16x2.f32 %hb0, %fx1, %fx0; mov.b32 {%h0, %h1}, %hp1; cvt.f32.f16 %fx2, %h0; cvt.f32.f16 %fx3, %h1; cvt.rn.bf16x2.f32 %hb1, %fx3, %fx2;
    mov.b32 {%he0, %he1}, %rw1; cvt.rn.f16x2.e4m3x2 %hp0, %he0; cvt.rn.f16x2.e4m3x2 %hp1, %he1; mov.b32 {%h0, %h1}, %hp0; cvt.f32.f16 %fx0, %h0; cvt.f32.f16 %fx1, %h1; cvt.rn.bf16x2.f32 %hb2, %fx1, %fx0; mov.b32 {%h0, %h1}, %hp1; cvt.f32.f16 %fx2, %h0; cvt.f32.f16 %fx3, %h1; cvt.rn.bf16x2.f32 %hb3, %fx3, %fx2; st.shared.v4.b32 [%rd_sw0 +     0], {%hb0, %hb1, %hb2, %hb3};
    add.u64 %rd18, %rd18, %rd_ws16; ld.global.nc.v2.u32 {%rw0, %rw1}, [%rd18]; mov.b32 {%he0, %he1}, %rw0; cvt.rn.f16x2.e4m3x2 %hp0, %he0; cvt.rn.f16x2.e4m3x2 %hp1, %he1;
    mov.b32 {%h0, %h1}, %hp0; cvt.f32.f16 %fx0, %h0; cvt.f32.f16 %fx1, %h1; cvt.rn.bf16x2.f32 %hb0, %fx1, %fx0; mov.b32 {%h0, %h1}, %hp1; cvt.f32.f16 %fx2, %h0; cvt.f32.f16 %fx3, %h1; cvt.rn.bf16x2.f32 %hb1, %fx3, %fx2;
    mov.b32 {%he0, %he1}, %rw1; cvt.rn.f16x2.e4m3x2 %hp0, %he0; cvt.rn.f16x2.e4m3x2 %hp1, %he1; mov.b32 {%h0, %h1}, %hp0; cvt.f32.f16 %fx0, %h0; cvt.f32.f16 %fx1, %h1; cvt.rn.bf16x2.f32 %hb2, %fx1, %fx0; mov.b32 {%h0, %h1}, %hp1; cvt.f32.f16 %fx2, %h0; cvt.f32.f16 %fx3, %h1; cvt.rn.bf16x2.f32 %hb3, %fx3, %fx2; st.shared.v4.b32 [%rd_sw0 +  2048], {%hb0, %hb1, %hb2, %hb3};
    add.u64 %rd18, %rd18, %rd_ws16; ld.global.nc.v2.u32 {%rw0, %rw1}, [%rd18]; mov.b32 {%he0, %he1}, %rw0; cvt.rn.f16x2.e4m3x2 %hp0, %he0; cvt.rn.f16x2.e4m3x2 %hp1, %he1;
    mov.b32 {%h0, %h1}, %hp0; cvt.f32.f16 %fx0, %h0; cvt.f32.f16 %fx1, %h1; cvt.rn.bf16x2.f32 %hb0, %fx1, %fx0; mov.b32 {%h0, %h1}, %hp1; cvt.f32.f16 %fx2, %h0; cvt.f32.f16 %fx3, %h1; cvt.rn.bf16x2.f32 %hb1, %fx3, %fx2;
    mov.b32 {%he0, %he1}, %rw1; cvt.rn.f16x2.e4m3x2 %hp0, %he0; cvt.rn.f16x2.e4m3x2 %hp1, %he1; mov.b32 {%h0, %h1}, %hp0; cvt.f32.f16 %fx0, %h0; cvt.f32.f16 %fx1, %h1; cvt.rn.bf16x2.f32 %hb2, %fx1, %fx0; mov.b32 {%h0, %h1}, %hp1; cvt.f32.f16 %fx2, %h0; cvt.f32.f16 %fx3, %h1; cvt.rn.bf16x2.f32 %hb3, %fx3, %fx2; st.shared.v4.b32 [%rd_sw0 +  4096], {%hb0, %hb1, %hb2, %hb3};
    add.u64 %rd18, %rd18, %rd_ws16; ld.global.nc.v2.u32 {%rw0, %rw1}, [%rd18]; mov.b32 {%he0, %he1}, %rw0; cvt.rn.f16x2.e4m3x2 %hp0, %he0; cvt.rn.f16x2.e4m3x2 %hp1, %he1;
    mov.b32 {%h0, %h1}, %hp0; cvt.f32.f16 %fx0, %h0; cvt.f32.f16 %fx1, %h1; cvt.rn.bf16x2.f32 %hb0, %fx1, %fx0; mov.b32 {%h0, %h1}, %hp1; cvt.f32.f16 %fx2, %h0; cvt.f32.f16 %fx3, %h1; cvt.rn.bf16x2.f32 %hb1, %fx3, %fx2;
    mov.b32 {%he0, %he1}, %rw1; cvt.rn.f16x2.e4m3x2 %hp0, %he0; cvt.rn.f16x2.e4m3x2 %hp1, %he1; mov.b32 {%h0, %h1}, %hp0; cvt.f32.f16 %fx0, %h0; cvt.f32.f16 %fx1, %h1; cvt.rn.bf16x2.f32 %hb2, %fx1, %fx0; mov.b32 {%h0, %h1}, %hp1; cvt.f32.f16 %fx2, %h0; cvt.f32.f16 %fx3, %h1; cvt.rn.bf16x2.f32 %hb3, %fx3, %fx2; st.shared.v4.b32 [%rd_sw0 +  6144], {%hb0, %hb1, %hb2, %hb3};
    add.u64 %rd18, %rd18, %rd_ws16; ld.global.nc.v2.u32 {%rw0, %rw1}, [%rd18]; mov.b32 {%he0, %he1}, %rw0; cvt.rn.f16x2.e4m3x2 %hp0, %he0; cvt.rn.f16x2.e4m3x2 %hp1, %he1;
    mov.b32 {%h0, %h1}, %hp0; cvt.f32.f16 %fx0, %h0; cvt.f32.f16 %fx1, %h1; cvt.rn.bf16x2.f32 %hb0, %fx1, %fx0; mov.b32 {%h0, %h1}, %hp1; cvt.f32.f16 %fx2, %h0; cvt.f32.f16 %fx3, %h1; cvt.rn.bf16x2.f32 %hb1, %fx3, %fx2;
    mov.b32 {%he0, %he1}, %rw1; cvt.rn.f16x2.e4m3x2 %hp0, %he0; cvt.rn.f16x2.e4m3x2 %hp1, %he1; mov.b32 {%h0, %h1}, %hp0; cvt.f32.f16 %fx0, %h0; cvt.f32.f16 %fx1, %h1; cvt.rn.bf16x2.f32 %hb2, %fx1, %fx0; mov.b32 {%h0, %h1}, %hp1; cvt.f32.f16 %fx2, %h0; cvt.f32.f16 %fx3, %h1; cvt.rn.bf16x2.f32 %hb3, %fx3, %fx2; st.shared.v4.b32 [%rd_sw0 +  8192], {%hb0, %hb1, %hb2, %hb3};
    add.u64 %rd18, %rd18, %rd_ws16; ld.global.nc.v2.u32 {%rw0, %rw1}, [%rd18]; mov.b32 {%he0, %he1}, %rw0; cvt.rn.f16x2.e4m3x2 %hp0, %he0; cvt.rn.f16x2.e4m3x2 %hp1, %he1;
    mov.b32 {%h0, %h1}, %hp0; cvt.f32.f16 %fx0, %h0; cvt.f32.f16 %fx1, %h1; cvt.rn.bf16x2.f32 %hb0, %fx1, %fx0; mov.b32 {%h0, %h1}, %hp1; cvt.f32.f16 %fx2, %h0; cvt.f32.f16 %fx3, %h1; cvt.rn.bf16x2.f32 %hb1, %fx3, %fx2;
    mov.b32 {%he0, %he1}, %rw1; cvt.rn.f16x2.e4m3x2 %hp0, %he0; cvt.rn.f16x2.e4m3x2 %hp1, %he1; mov.b32 {%h0, %h1}, %hp0; cvt.f32.f16 %fx0, %h0; cvt.f32.f16 %fx1, %h1; cvt.rn.bf16x2.f32 %hb2, %fx1, %fx0; mov.b32 {%h0, %h1}, %hp1; cvt.f32.f16 %fx2, %h0; cvt.f32.f16 %fx3, %h1; cvt.rn.bf16x2.f32 %hb3, %fx3, %fx2; st.shared.v4.b32 [%rd_sw0 + 10240], {%hb0, %hb1, %hb2, %hb3};
    add.u64 %rd18, %rd18, %rd_ws16; ld.global.nc.v2.u32 {%rw0, %rw1}, [%rd18]; mov.b32 {%he0, %he1}, %rw0; cvt.rn.f16x2.e4m3x2 %hp0, %he0; cvt.rn.f16x2.e4m3x2 %hp1, %he1;
    mov.b32 {%h0, %h1}, %hp0; cvt.f32.f16 %fx0, %h0; cvt.f32.f16 %fx1, %h1; cvt.rn.bf16x2.f32 %hb0, %fx1, %fx0; mov.b32 {%h0, %h1}, %hp1; cvt.f32.f16 %fx2, %h0; cvt.f32.f16 %fx3, %h1; cvt.rn.bf16x2.f32 %hb1, %fx3, %fx2;
    mov.b32 {%he0, %he1}, %rw1; cvt.rn.f16x2.e4m3x2 %hp0, %he0; cvt.rn.f16x2.e4m3x2 %hp1, %he1; mov.b32 {%h0, %h1}, %hp0; cvt.f32.f16 %fx0, %h0; cvt.f32.f16 %fx1, %h1; cvt.rn.bf16x2.f32 %hb2, %fx1, %fx0; mov.b32 {%h0, %h1}, %hp1; cvt.f32.f16 %fx2, %h0; cvt.f32.f16 %fx3, %h1; cvt.rn.bf16x2.f32 %hb3, %fx3, %fx2; st.shared.v4.b32 [%rd_sw0 + 12288], {%hb0, %hb1, %hb2, %hb3};
    add.u64 %rd18, %rd18, %rd_ws16; ld.global.nc.v2.u32 {%rw0, %rw1}, [%rd18]; mov.b32 {%he0, %he1}, %rw0; cvt.rn.f16x2.e4m3x2 %hp0, %he0; cvt.rn.f16x2.e4m3x2 %hp1, %he1;
    mov.b32 {%h0, %h1}, %hp0; cvt.f32.f16 %fx0, %h0; cvt.f32.f16 %fx1, %h1; cvt.rn.bf16x2.f32 %hb0, %fx1, %fx0; mov.b32 {%h0, %h1}, %hp1; cvt.f32.f16 %fx2, %h0; cvt.f32.f16 %fx3, %h1; cvt.rn.bf16x2.f32 %hb1, %fx3, %fx2;
    mov.b32 {%he0, %he1}, %rw1; cvt.rn.f16x2.e4m3x2 %hp0, %he0; cvt.rn.f16x2.e4m3x2 %hp1, %he1; mov.b32 {%h0, %h1}, %hp0; cvt.f32.f16 %fx0, %h0; cvt.f32.f16 %fx1, %h1; cvt.rn.bf16x2.f32 %hb2, %fx1, %fx0; mov.b32 {%h0, %h1}, %hp1; cvt.f32.f16 %fx2, %h0; cvt.f32.f16 %fx3, %h1; cvt.rn.bf16x2.f32 %hb3, %fx3, %fx2; st.shared.v4.b32 [%rd_sw0 + 14336], {%hb0, %hb1, %hb2, %hb3};
L_MW16GU_LAST:
    ld.global.nc.f32 %fws, [%rd8]; add.u64 %rd8, %rd8, 4;
    wgmma.wait_group.sync.aligned 0;
    fma.rn.f32 %fa0, %ft0, %fws, %fa0; fma.rn.f32 %fa1, %ft1, %fws, %fa1; fma.rn.f32 %fa2, %ft2, %fws, %fa2; fma.rn.f32 %fa3, %ft3, %fws, %fa3; fma.rn.f32 %fa4, %ft4, %fws, %fa4; fma.rn.f32 %fa5, %ft5, %fws, %fa5; fma.rn.f32 %fa6, %ft6, %fws, %fa6; fma.rn.f32 %fa7, %ft7, %fws, %fa7;
    fma.rn.f32 %fa8, %ft8, %fws, %fa8; fma.rn.f32 %fa9, %ft9, %fws, %fa9; fma.rn.f32 %fa10, %ft10, %fws, %fa10; fma.rn.f32 %fa11, %ft11, %fws, %fa11; fma.rn.f32 %fa12, %ft12, %fws, %fa12; fma.rn.f32 %fa13, %ft13, %fws, %fa13; fma.rn.f32 %fa14, %ft14, %fws, %fa14; fma.rn.f32 %fa15, %ft15, %fws, %fa15;
    fma.rn.f32 %fa16, %ft16, %fws, %fa16; fma.rn.f32 %fa17, %ft17, %fws, %fa17; fma.rn.f32 %fa18, %ft18, %fws, %fa18; fma.rn.f32 %fa19, %ft19, %fws, %fa19; fma.rn.f32 %fa20, %ft20, %fws, %fa20; fma.rn.f32 %fa21, %ft21, %fws, %fa21; fma.rn.f32 %fa22, %ft22, %fws, %fa22; fma.rn.f32 %fa23, %ft23, %fws, %fa23;
    fma.rn.f32 %fa24, %ft24, %fws, %fa24; fma.rn.f32 %fa25, %ft25, %fws, %fa25; fma.rn.f32 %fa26, %ft26, %fws, %fa26; fma.rn.f32 %fa27, %ft27, %fws, %fa27; fma.rn.f32 %fa28, %ft28, %fws, %fa28; fma.rn.f32 %fa29, %ft29, %fws, %fa29; fma.rn.f32 %fa30, %ft30, %fws, %fa30; fma.rn.f32 %fa31, %ft31, %fws, %fa31;
    fma.rn.f32 %fa32, %ft32, %fws, %fa32; fma.rn.f32 %fa33, %ft33, %fws, %fa33; fma.rn.f32 %fa34, %ft34, %fws, %fa34; fma.rn.f32 %fa35, %ft35, %fws, %fa35; fma.rn.f32 %fa36, %ft36, %fws, %fa36; fma.rn.f32 %fa37, %ft37, %fws, %fa37; fma.rn.f32 %fa38, %ft38, %fws, %fa38; fma.rn.f32 %fa39, %ft39, %fws, %fa39;
    fma.rn.f32 %fa40, %ft40, %fws, %fa40; fma.rn.f32 %fa41, %ft41, %fws, %fa41; fma.rn.f32 %fa42, %ft42, %fws, %fa42; fma.rn.f32 %fa43, %ft43, %fws, %fa43; fma.rn.f32 %fa44, %ft44, %fws, %fa44; fma.rn.f32 %fa45, %ft45, %fws, %fa45; fma.rn.f32 %fa46, %ft46, %fws, %fa46; fma.rn.f32 %fa47, %ft47, %fws, %fa47;
    fma.rn.f32 %fa48, %ft48, %fws, %fa48; fma.rn.f32 %fa49, %ft49, %fws, %fa49; fma.rn.f32 %fa50, %ft50, %fws, %fa50; fma.rn.f32 %fa51, %ft51, %fws, %fa51; fma.rn.f32 %fa52, %ft52, %fws, %fa52; fma.rn.f32 %fa53, %ft53, %fws, %fa53; fma.rn.f32 %fa54, %ft54, %fws, %fa54; fma.rn.f32 %fa55, %ft55, %fws, %fa55;
    fma.rn.f32 %fa56, %ft56, %fws, %fa56; fma.rn.f32 %fa57, %ft57, %fws, %fa57; fma.rn.f32 %fa58, %ft58, %fws, %fa58; fma.rn.f32 %fa59, %ft59, %fws, %fa59; fma.rn.f32 %fa60, %ft60, %fws, %fa60; fma.rn.f32 %fa61, %ft61, %fws, %fa61; fma.rn.f32 %fa62, %ft62, %fws, %fa62; fma.rn.f32 %fa63, %ft63, %fws, %fa63;
    @!%p2 bra L_MW16GU_ST;
    bar.sync 0;
    fence.proxy.async.shared::cta;
    bra L_MW16GU_KB;

L_MW16GU_ST:
    @%p0 st.global.v2.f32 [%rd_o0 +   0], {%fa0, %fa1}; @%p1 st.global.v2.f32 [%rd_o1 +   0], {%fa2, %fa3};
    @%p0 st.global.v2.f32 [%rd_o0 +  32], {%fa4, %fa5}; @%p1 st.global.v2.f32 [%rd_o1 +  32], {%fa6, %fa7};
    @%p0 st.global.v2.f32 [%rd_o0 +  64], {%fa8, %fa9}; @%p1 st.global.v2.f32 [%rd_o1 +  64], {%fa10, %fa11};
    @%p0 st.global.v2.f32 [%rd_o0 +  96], {%fa12, %fa13}; @%p1 st.global.v2.f32 [%rd_o1 +  96], {%fa14, %fa15};
    @%p0 st.global.v2.f32 [%rd_o0 + 128], {%fa16, %fa17}; @%p1 st.global.v2.f32 [%rd_o1 + 128], {%fa18, %fa19};
    @%p0 st.global.v2.f32 [%rd_o0 + 160], {%fa20, %fa21}; @%p1 st.global.v2.f32 [%rd_o1 + 160], {%fa22, %fa23};
    @%p0 st.global.v2.f32 [%rd_o0 + 192], {%fa24, %fa25}; @%p1 st.global.v2.f32 [%rd_o1 + 192], {%fa26, %fa27};
    @%p0 st.global.v2.f32 [%rd_o0 + 224], {%fa28, %fa29}; @%p1 st.global.v2.f32 [%rd_o1 + 224], {%fa30, %fa31};
    @%p0 st.global.v2.f32 [%rd_o0 + 256], {%fa32, %fa33}; @%p1 st.global.v2.f32 [%rd_o1 + 256], {%fa34, %fa35};
    @%p0 st.global.v2.f32 [%rd_o0 + 288], {%fa36, %fa37}; @%p1 st.global.v2.f32 [%rd_o1 + 288], {%fa38, %fa39};
    @%p0 st.global.v2.f32 [%rd_o0 + 320], {%fa40, %fa41}; @%p1 st.global.v2.f32 [%rd_o1 + 320], {%fa42, %fa43};
    @%p0 st.global.v2.f32 [%rd_o0 + 352], {%fa44, %fa45}; @%p1 st.global.v2.f32 [%rd_o1 + 352], {%fa46, %fa47};
    @%p0 st.global.v2.f32 [%rd_o0 + 384], {%fa48, %fa49}; @%p1 st.global.v2.f32 [%rd_o1 + 384], {%fa50, %fa51};
    @%p0 st.global.v2.f32 [%rd_o0 + 416], {%fa52, %fa53}; @%p1 st.global.v2.f32 [%rd_o1 + 416], {%fa54, %fa55};
    @%p0 st.global.v2.f32 [%rd_o0 + 448], {%fa56, %fa57}; @%p1 st.global.v2.f32 [%rd_o1 + 448], {%fa58, %fa59};
    @%p0 st.global.v2.f32 [%rd_o0 + 480], {%fa60, %fa61}; @%p1 st.global.v2.f32 [%rd_o1 + 480], {%fa62, %fa63};
    bar.sync 0;
    add.u32 %r36, %r36, %r41;
    bra L_MW16GU_TB;

L_MW16GU_EXIT:
    ret;
}

.visible .entry q4_wgmma_w8a16_moe_down(
    .param .u64 p_act,
    .param .u64 p_slab,
    .param .u64 p_pairs,
    .param .u64 p_wts,
    .param .u64 p_cnt,
    .param .u64 p_tmp_out,
    .param .u64 p_stride,
    .param .u32 p_off_dw,
    .param .u32 p_off_ds,
    .param .u32 p_H,
    .param .u32 p_I,
    .param .u32 p_max_m
)
{
    .shared .align 1024 .b8  s_x[16384];
    .shared .align 1024 .b8  s_w[32768];

    .reg .pred %p<12>;
    .reg .b16  %he<2>, %h<2>;
    .reg .b32  %hp<2>, %hb<4>;
    .reg .u32  %r<44>, %rw<2>;
    .reg .u64  %rd<20>, %rd_x0, %rd_x1, %rd_x2, %rd_x3, %rd_w0, %rd_ws16, %rd_ds0;
    .reg .u64  %rd_da0, %rd_da1, %rd_db0, %rd_db1, %rd_ta, %rd_tb;
    .reg .u64  %rd_sx0, %rd_sx1, %rd_sw0, %rd_sw1, %rd_o0, %rd_o1;
    .reg .u64  %rd_kx, %rd_kw, %rd9_x, %rd9_w, %rd_stok, %rd_swt, %rd_pb, %rd_wb;
    .reg .f32  %fa<64>, %ft<64>, %fx<8>, %fws, %fwt0, %fwt1;

    ld.param.u64 %rd0, [p_act];
    ld.param.u64 %rd2, [p_slab];
    ld.param.u64 %rd3, [p_pairs];
    ld.param.u64 %rd4, [p_cnt];
    ld.param.u64 %rd6, [p_stride];
    ld.param.u32 %r14, [p_max_m];

    mov.u32 %r30, %ctaid.y;
    add.u32 %r31, %r30, 256;
    cvt.u64.u32 %rd7, %r31; shl.b64 %rd7, %rd7, 2; add.u64 %rd7, %rd4, %rd7;
    ld.global.u32 %r32, [%rd7];
    setp.ge.u32 %p0, %r32, 256;
    @%p0 bra L_MW16D_EXIT;
    cvt.u64.u32 %rd7, %r32; shl.b64 %rd7, %rd7, 2; add.u64 %rd7, %rd4, %rd7;
    ld.global.u32 %r33, [%rd7];
    setp.eq.u32 %p0, %r33, 0;
    @%p0 bra L_MW16D_EXIT;

    mov.u32 %r6, %ctaid.x; shl.b32 %r6, %r6, 7;
    ld.param.u64 %rd5, [p_tmp_out];
    ld.param.u32 %r11, [p_H];
    ld.param.u32 %r12, [p_I];
    ld.param.u32 %r34, [p_off_dw];
    ld.param.u32 %r35, [p_off_ds];
    ld.param.u64 %rd_wb, [p_wts];
    mul.wide.u32 %rd8, %r32, %r14; shl.b64 %rd8, %rd8, 2; add.u64 %rd_wb, %rd_wb, %rd8;

    mov.u32 %r0, %tid.x;
    shr.u32 %r2, %r0, 5;
    and.b32 %r3, %r0, 31;
    shr.u32 %r4, %r3, 2;
    and.b32 %r5, %r3, 3;
    shr.u32 %r15, %r12, 7;

    and.b32 %r16, %r0, 7;
    shr.u32 %r17, %r0, 3;
    and.b32 %r18, %r17, 7; xor.b32 %r18, %r16, %r18;
    shl.b32 %r19, %r17, 7; shl.b32 %r18, %r18, 4; add.u32 %r19, %r19, %r18;
    shl.b32 %r20, %r16, 5; cvt.u64.u32 %rd9_x, %r20;
    shl.b32 %r20, %r16, 3; cvt.u64.u32 %rd9_w, %r20;

    cvt.u64.u32 %rd7, %r32; mul.lo.u64 %rd7, %rd7, %rd6; add.u64 %rd7, %rd2, %rd7;
    cvt.u64.u32 %rd8, %r34; add.u64 %rd_w0, %rd7, %rd8;
    cvt.u64.u32 %rd8, %r35; add.u64 %rd_ds0, %rd7, %rd8;

    add.u32 %r22, %r6, %r17;
    mul.wide.u32 %rd8, %r22, %r12; add.u64 %rd8, %rd8, %rd9_w; add.u64 %rd_w0, %rd_w0, %rd8;
    cvt.u64.u32 %rd_ws16, %r12; shl.b64 %rd_ws16, %rd_ws16, 4;

    shr.u32 %r25, %r6, 7; mul.wide.u32 %rd8, %r25, %r15; shl.b64 %rd8, %rd8, 2; add.u64 %rd_ds0, %rd_ds0, %rd8;
    mul.wide.u32 %rd8, %r32, %r14; shl.b64 %rd8, %rd8, 2; add.u64 %rd_pb, %rd3, %rd8;

    mov.u64 %rd10, s_x; cvt.u64.u32 %rd11, %r19; add.u64 %rd_sx0, %rd10, %rd11; add.u64 %rd_sx1, %rd_sx0, 8192;
    and.b64 %rd_da0, %rd10, 0x3FFFF; shr.b64 %rd_da0, %rd_da0, 4; or.b64 %rd_da0, %rd_da0, 0x4000004000010000;
    add.u64 %rd_da1, %rd_da0, 512;

    mov.u64 %rd10, s_w; add.u64 %rd_sw0, %rd10, %rd11; add.u64 %rd_sw1, %rd_sw0, 16384;
    and.b64 %rd_db0, %rd10, 0x3FFFF; shr.b64 %rd_db0, %rd_db0, 4; or.b64 %rd_db0, %rd_db0, 0x4000004000010000;
    add.u64 %rd_db1, %rd_db0, 1024;

    mov.u64 %rd_stok, s_w;
    add.u64 %rd_swt, %rd_stok, 256;
    shl.b32 %r23, %r2, 4; add.u32 %r23, %r23, %r4;
    add.u32 %r24, %r23, 8;
    shl.b32 %r26, %r5, 1; add.u32 %r26, %r6, %r26;

    mov.u32 %r36, %ctaid.z; shl.b32 %r36, %r36, 6;
    mov.u32 %r41, %nctaid.z; shl.b32 %r41, %r41, 6;
L_MW16D_TB:
    setp.ge.u32 %p0, %r36, %r33;
    @%p0 bra L_MW16D_EXIT;
    sub.u32 %r37, %r33, %r36; min.u32 %r37, %r37, 64;
    sub.u32 %r38, %r37, 1;

    setp.lt.u32 %p1, %r0, 64;
    @!%p1 bra L_MW16D_PT_DONE;
    min.u32 %r25, %r0, %r38; add.u32 %r25, %r36, %r25;
    cvt.u64.u32 %rd15, %r25; shl.b64 %rd15, %rd15, 2;
    add.u64 %rd16, %rd_pb, %rd15; ld.global.u32 %r27, [%rd16];
    cvt.u64.u32 %rd14, %r0; shl.b64 %rd14, %rd14, 2;
    add.u64 %rd16, %rd_stok, %rd14; st.shared.u32 [%rd16], %r27;
    add.u64 %rd16, %rd_wb, %rd15; ld.global.f32 %fx0, [%rd16];
    add.u64 %rd16, %rd_swt, %rd14; st.shared.f32 [%rd16], %fx0;
L_MW16D_PT_DONE:
    bar.sync 0;
    cvt.u64.u32 %rd14, %r17; shl.b64 %rd14, %rd14, 2; add.u64 %rd14, %rd_stok, %rd14;
    ld.shared.u32 %r21, [%rd14 +   0]; mul.wide.u32 %rd_x0, %r21, %r12; shl.b64 %rd_x0, %rd_x0, 2; add.u64 %rd_x0, %rd_x0, %rd9_x; add.u64 %rd_x0, %rd0, %rd_x0;
    ld.shared.u32 %r21, [%rd14 +  64]; mul.wide.u32 %rd_x1, %r21, %r12; shl.b64 %rd_x1, %rd_x1, 2; add.u64 %rd_x1, %rd_x1, %rd9_x; add.u64 %rd_x1, %rd0, %rd_x1;
    ld.shared.u32 %r21, [%rd14 + 128]; mul.wide.u32 %rd_x2, %r21, %r12; shl.b64 %rd_x2, %rd_x2, 2; add.u64 %rd_x2, %rd_x2, %rd9_x; add.u64 %rd_x2, %rd0, %rd_x2;
    ld.shared.u32 %r21, [%rd14 + 192]; mul.wide.u32 %rd_x3, %r21, %r12; shl.b64 %rd_x3, %rd_x3, 2; add.u64 %rd_x3, %rd_x3, %rd9_x; add.u64 %rd_x3, %rd0, %rd_x3;
    setp.lt.u32 %p0, %r23, %r37;
    setp.lt.u32 %p1, %r24, %r37;
    cvt.u64.u32 %rd14, %r23; shl.b64 %rd14, %rd14, 2; add.u64 %rd14, %rd_stok, %rd14; ld.shared.u32 %r27, [%rd14];
    cvt.u64.u32 %rd14, %r24; shl.b64 %rd14, %rd14, 2; add.u64 %rd14, %rd_stok, %rd14; ld.shared.u32 %r29, [%rd14];

    cvt.u64.u32 %rd15, %r26;
    mul.wide.u32 %rd_o0, %r27, %r11; add.u64 %rd_o0, %rd_o0, %rd15; shl.b64 %rd_o0, %rd_o0, 2; add.u64 %rd_o0, %rd5, %rd_o0;
    mul.wide.u32 %rd_o1, %r29, %r11; add.u64 %rd_o1, %rd_o1, %rd15; shl.b64 %rd_o1, %rd_o1, 2; add.u64 %rd_o1, %rd5, %rd_o1;
    cvt.u64.u32 %rd14, %r23; shl.b64 %rd14, %rd14, 2; add.u64 %rd16, %rd_swt, %rd14; ld.shared.f32 %fwt0, [%rd16];
    cvt.u64.u32 %rd14, %r24; shl.b64 %rd14, %rd14, 2; add.u64 %rd16, %rd_swt, %rd14; ld.shared.f32 %fwt1, [%rd16];
    bar.sync 0;

    mov.f32 %fa0, 0.0; mov.f32 %fa1, 0.0; mov.f32 %fa2, 0.0; mov.f32 %fa3, 0.0; mov.f32 %fa4, 0.0; mov.f32 %fa5, 0.0; mov.f32 %fa6, 0.0; mov.f32 %fa7, 0.0;
    mov.f32 %fa8, 0.0; mov.f32 %fa9, 0.0; mov.f32 %fa10, 0.0; mov.f32 %fa11, 0.0; mov.f32 %fa12, 0.0; mov.f32 %fa13, 0.0; mov.f32 %fa14, 0.0; mov.f32 %fa15, 0.0;
    mov.f32 %fa16, 0.0; mov.f32 %fa17, 0.0; mov.f32 %fa18, 0.0; mov.f32 %fa19, 0.0; mov.f32 %fa20, 0.0; mov.f32 %fa21, 0.0; mov.f32 %fa22, 0.0; mov.f32 %fa23, 0.0;
    mov.f32 %fa24, 0.0; mov.f32 %fa25, 0.0; mov.f32 %fa26, 0.0; mov.f32 %fa27, 0.0; mov.f32 %fa28, 0.0; mov.f32 %fa29, 0.0; mov.f32 %fa30, 0.0; mov.f32 %fa31, 0.0;
    mov.f32 %fa32, 0.0; mov.f32 %fa33, 0.0; mov.f32 %fa34, 0.0; mov.f32 %fa35, 0.0; mov.f32 %fa36, 0.0; mov.f32 %fa37, 0.0; mov.f32 %fa38, 0.0; mov.f32 %fa39, 0.0;
    mov.f32 %fa40, 0.0; mov.f32 %fa41, 0.0; mov.f32 %fa42, 0.0; mov.f32 %fa43, 0.0; mov.f32 %fa44, 0.0; mov.f32 %fa45, 0.0; mov.f32 %fa46, 0.0; mov.f32 %fa47, 0.0;
    mov.f32 %fa48, 0.0; mov.f32 %fa49, 0.0; mov.f32 %fa50, 0.0; mov.f32 %fa51, 0.0; mov.f32 %fa52, 0.0; mov.f32 %fa53, 0.0; mov.f32 %fa54, 0.0; mov.f32 %fa55, 0.0;
    mov.f32 %fa56, 0.0; mov.f32 %fa57, 0.0; mov.f32 %fa58, 0.0; mov.f32 %fa59, 0.0; mov.f32 %fa60, 0.0; mov.f32 %fa61, 0.0; mov.f32 %fa62, 0.0; mov.f32 %fa63, 0.0;

    mov.u64 %rd8, %rd_ds0;
    mov.u64 %rd_kx, 0;
    mov.u64 %rd_kw, 0;
    // Prologue: load kb=0, kh=0 (k=0..63) into buf 0
    add.u64 %rd18, %rd_x0, %rd_kx; ld.global.v4.f32 {%fx0, %fx1, %fx2, %fx3}, [%rd18 + 0]; ld.global.v4.f32 {%fx4, %fx5, %fx6, %fx7}, [%rd18 + 16];
    cvt.rn.bf16x2.f32 %hb0, %fx1, %fx0; cvt.rn.bf16x2.f32 %hb1, %fx3, %fx2; cvt.rn.bf16x2.f32 %hb2, %fx5, %fx4; cvt.rn.bf16x2.f32 %hb3, %fx7, %fx6; st.shared.v4.b32 [%rd_sx0 +    0], {%hb0, %hb1, %hb2, %hb3};
    add.u64 %rd18, %rd_x1, %rd_kx; ld.global.v4.f32 {%fx0, %fx1, %fx2, %fx3}, [%rd18 + 0]; ld.global.v4.f32 {%fx4, %fx5, %fx6, %fx7}, [%rd18 + 16];
    cvt.rn.bf16x2.f32 %hb0, %fx1, %fx0; cvt.rn.bf16x2.f32 %hb1, %fx3, %fx2; cvt.rn.bf16x2.f32 %hb2, %fx5, %fx4; cvt.rn.bf16x2.f32 %hb3, %fx7, %fx6; st.shared.v4.b32 [%rd_sx0 + 2048], {%hb0, %hb1, %hb2, %hb3};
    add.u64 %rd18, %rd_x2, %rd_kx; ld.global.v4.f32 {%fx0, %fx1, %fx2, %fx3}, [%rd18 + 0]; ld.global.v4.f32 {%fx4, %fx5, %fx6, %fx7}, [%rd18 + 16];
    cvt.rn.bf16x2.f32 %hb0, %fx1, %fx0; cvt.rn.bf16x2.f32 %hb1, %fx3, %fx2; cvt.rn.bf16x2.f32 %hb2, %fx5, %fx4; cvt.rn.bf16x2.f32 %hb3, %fx7, %fx6; st.shared.v4.b32 [%rd_sx0 + 4096], {%hb0, %hb1, %hb2, %hb3};
    add.u64 %rd18, %rd_x3, %rd_kx; ld.global.v4.f32 {%fx0, %fx1, %fx2, %fx3}, [%rd18 + 0]; ld.global.v4.f32 {%fx4, %fx5, %fx6, %fx7}, [%rd18 + 16];
    cvt.rn.bf16x2.f32 %hb0, %fx1, %fx0; cvt.rn.bf16x2.f32 %hb1, %fx3, %fx2; cvt.rn.bf16x2.f32 %hb2, %fx5, %fx4; cvt.rn.bf16x2.f32 %hb3, %fx7, %fx6; st.shared.v4.b32 [%rd_sx0 + 6144], {%hb0, %hb1, %hb2, %hb3};
    add.u64 %rd18, %rd_w0, %rd_kw;
    ld.global.nc.v2.u32 {%rw0, %rw1}, [%rd18]; mov.b32 {%he0, %he1}, %rw0; cvt.rn.f16x2.e4m3x2 %hp0, %he0; cvt.rn.f16x2.e4m3x2 %hp1, %he1;
    mov.b32 {%h0, %h1}, %hp0; cvt.f32.f16 %fx0, %h0; cvt.f32.f16 %fx1, %h1; cvt.rn.bf16x2.f32 %hb0, %fx1, %fx0; mov.b32 {%h0, %h1}, %hp1; cvt.f32.f16 %fx2, %h0; cvt.f32.f16 %fx3, %h1; cvt.rn.bf16x2.f32 %hb1, %fx3, %fx2;
    mov.b32 {%he0, %he1}, %rw1; cvt.rn.f16x2.e4m3x2 %hp0, %he0; cvt.rn.f16x2.e4m3x2 %hp1, %he1; mov.b32 {%h0, %h1}, %hp0; cvt.f32.f16 %fx0, %h0; cvt.f32.f16 %fx1, %h1; cvt.rn.bf16x2.f32 %hb2, %fx1, %fx0; mov.b32 {%h0, %h1}, %hp1; cvt.f32.f16 %fx2, %h0; cvt.f32.f16 %fx3, %h1; cvt.rn.bf16x2.f32 %hb3, %fx3, %fx2; st.shared.v4.b32 [%rd_sw0 +     0], {%hb0, %hb1, %hb2, %hb3};
    add.u64 %rd18, %rd18, %rd_ws16; ld.global.nc.v2.u32 {%rw0, %rw1}, [%rd18]; mov.b32 {%he0, %he1}, %rw0; cvt.rn.f16x2.e4m3x2 %hp0, %he0; cvt.rn.f16x2.e4m3x2 %hp1, %he1;
    mov.b32 {%h0, %h1}, %hp0; cvt.f32.f16 %fx0, %h0; cvt.f32.f16 %fx1, %h1; cvt.rn.bf16x2.f32 %hb0, %fx1, %fx0; mov.b32 {%h0, %h1}, %hp1; cvt.f32.f16 %fx2, %h0; cvt.f32.f16 %fx3, %h1; cvt.rn.bf16x2.f32 %hb1, %fx3, %fx2;
    mov.b32 {%he0, %he1}, %rw1; cvt.rn.f16x2.e4m3x2 %hp0, %he0; cvt.rn.f16x2.e4m3x2 %hp1, %he1; mov.b32 {%h0, %h1}, %hp0; cvt.f32.f16 %fx0, %h0; cvt.f32.f16 %fx1, %h1; cvt.rn.bf16x2.f32 %hb2, %fx1, %fx0; mov.b32 {%h0, %h1}, %hp1; cvt.f32.f16 %fx2, %h0; cvt.f32.f16 %fx3, %h1; cvt.rn.bf16x2.f32 %hb3, %fx3, %fx2; st.shared.v4.b32 [%rd_sw0 +  2048], {%hb0, %hb1, %hb2, %hb3};
    add.u64 %rd18, %rd18, %rd_ws16; ld.global.nc.v2.u32 {%rw0, %rw1}, [%rd18]; mov.b32 {%he0, %he1}, %rw0; cvt.rn.f16x2.e4m3x2 %hp0, %he0; cvt.rn.f16x2.e4m3x2 %hp1, %he1;
    mov.b32 {%h0, %h1}, %hp0; cvt.f32.f16 %fx0, %h0; cvt.f32.f16 %fx1, %h1; cvt.rn.bf16x2.f32 %hb0, %fx1, %fx0; mov.b32 {%h0, %h1}, %hp1; cvt.f32.f16 %fx2, %h0; cvt.f32.f16 %fx3, %h1; cvt.rn.bf16x2.f32 %hb1, %fx3, %fx2;
    mov.b32 {%he0, %he1}, %rw1; cvt.rn.f16x2.e4m3x2 %hp0, %he0; cvt.rn.f16x2.e4m3x2 %hp1, %he1; mov.b32 {%h0, %h1}, %hp0; cvt.f32.f16 %fx0, %h0; cvt.f32.f16 %fx1, %h1; cvt.rn.bf16x2.f32 %hb2, %fx1, %fx0; mov.b32 {%h0, %h1}, %hp1; cvt.f32.f16 %fx2, %h0; cvt.f32.f16 %fx3, %h1; cvt.rn.bf16x2.f32 %hb3, %fx3, %fx2; st.shared.v4.b32 [%rd_sw0 +  4096], {%hb0, %hb1, %hb2, %hb3};
    add.u64 %rd18, %rd18, %rd_ws16; ld.global.nc.v2.u32 {%rw0, %rw1}, [%rd18]; mov.b32 {%he0, %he1}, %rw0; cvt.rn.f16x2.e4m3x2 %hp0, %he0; cvt.rn.f16x2.e4m3x2 %hp1, %he1;
    mov.b32 {%h0, %h1}, %hp0; cvt.f32.f16 %fx0, %h0; cvt.f32.f16 %fx1, %h1; cvt.rn.bf16x2.f32 %hb0, %fx1, %fx0; mov.b32 {%h0, %h1}, %hp1; cvt.f32.f16 %fx2, %h0; cvt.f32.f16 %fx3, %h1; cvt.rn.bf16x2.f32 %hb1, %fx3, %fx2;
    mov.b32 {%he0, %he1}, %rw1; cvt.rn.f16x2.e4m3x2 %hp0, %he0; cvt.rn.f16x2.e4m3x2 %hp1, %he1; mov.b32 {%h0, %h1}, %hp0; cvt.f32.f16 %fx0, %h0; cvt.f32.f16 %fx1, %h1; cvt.rn.bf16x2.f32 %hb2, %fx1, %fx0; mov.b32 {%h0, %h1}, %hp1; cvt.f32.f16 %fx2, %h0; cvt.f32.f16 %fx3, %h1; cvt.rn.bf16x2.f32 %hb3, %fx3, %fx2; st.shared.v4.b32 [%rd_sw0 +  6144], {%hb0, %hb1, %hb2, %hb3};
    add.u64 %rd18, %rd18, %rd_ws16; ld.global.nc.v2.u32 {%rw0, %rw1}, [%rd18]; mov.b32 {%he0, %he1}, %rw0; cvt.rn.f16x2.e4m3x2 %hp0, %he0; cvt.rn.f16x2.e4m3x2 %hp1, %he1;
    mov.b32 {%h0, %h1}, %hp0; cvt.f32.f16 %fx0, %h0; cvt.f32.f16 %fx1, %h1; cvt.rn.bf16x2.f32 %hb0, %fx1, %fx0; mov.b32 {%h0, %h1}, %hp1; cvt.f32.f16 %fx2, %h0; cvt.f32.f16 %fx3, %h1; cvt.rn.bf16x2.f32 %hb1, %fx3, %fx2;
    mov.b32 {%he0, %he1}, %rw1; cvt.rn.f16x2.e4m3x2 %hp0, %he0; cvt.rn.f16x2.e4m3x2 %hp1, %he1; mov.b32 {%h0, %h1}, %hp0; cvt.f32.f16 %fx0, %h0; cvt.f32.f16 %fx1, %h1; cvt.rn.bf16x2.f32 %hb2, %fx1, %fx0; mov.b32 {%h0, %h1}, %hp1; cvt.f32.f16 %fx2, %h0; cvt.f32.f16 %fx3, %h1; cvt.rn.bf16x2.f32 %hb3, %fx3, %fx2; st.shared.v4.b32 [%rd_sw0 +  8192], {%hb0, %hb1, %hb2, %hb3};
    add.u64 %rd18, %rd18, %rd_ws16; ld.global.nc.v2.u32 {%rw0, %rw1}, [%rd18]; mov.b32 {%he0, %he1}, %rw0; cvt.rn.f16x2.e4m3x2 %hp0, %he0; cvt.rn.f16x2.e4m3x2 %hp1, %he1;
    mov.b32 {%h0, %h1}, %hp0; cvt.f32.f16 %fx0, %h0; cvt.f32.f16 %fx1, %h1; cvt.rn.bf16x2.f32 %hb0, %fx1, %fx0; mov.b32 {%h0, %h1}, %hp1; cvt.f32.f16 %fx2, %h0; cvt.f32.f16 %fx3, %h1; cvt.rn.bf16x2.f32 %hb1, %fx3, %fx2;
    mov.b32 {%he0, %he1}, %rw1; cvt.rn.f16x2.e4m3x2 %hp0, %he0; cvt.rn.f16x2.e4m3x2 %hp1, %he1; mov.b32 {%h0, %h1}, %hp0; cvt.f32.f16 %fx0, %h0; cvt.f32.f16 %fx1, %h1; cvt.rn.bf16x2.f32 %hb2, %fx1, %fx0; mov.b32 {%h0, %h1}, %hp1; cvt.f32.f16 %fx2, %h0; cvt.f32.f16 %fx3, %h1; cvt.rn.bf16x2.f32 %hb3, %fx3, %fx2; st.shared.v4.b32 [%rd_sw0 + 10240], {%hb0, %hb1, %hb2, %hb3};
    add.u64 %rd18, %rd18, %rd_ws16; ld.global.nc.v2.u32 {%rw0, %rw1}, [%rd18]; mov.b32 {%he0, %he1}, %rw0; cvt.rn.f16x2.e4m3x2 %hp0, %he0; cvt.rn.f16x2.e4m3x2 %hp1, %he1;
    mov.b32 {%h0, %h1}, %hp0; cvt.f32.f16 %fx0, %h0; cvt.f32.f16 %fx1, %h1; cvt.rn.bf16x2.f32 %hb0, %fx1, %fx0; mov.b32 {%h0, %h1}, %hp1; cvt.f32.f16 %fx2, %h0; cvt.f32.f16 %fx3, %h1; cvt.rn.bf16x2.f32 %hb1, %fx3, %fx2;
    mov.b32 {%he0, %he1}, %rw1; cvt.rn.f16x2.e4m3x2 %hp0, %he0; cvt.rn.f16x2.e4m3x2 %hp1, %he1; mov.b32 {%h0, %h1}, %hp0; cvt.f32.f16 %fx0, %h0; cvt.f32.f16 %fx1, %h1; cvt.rn.bf16x2.f32 %hb2, %fx1, %fx0; mov.b32 {%h0, %h1}, %hp1; cvt.f32.f16 %fx2, %h0; cvt.f32.f16 %fx3, %h1; cvt.rn.bf16x2.f32 %hb3, %fx3, %fx2; st.shared.v4.b32 [%rd_sw0 + 12288], {%hb0, %hb1, %hb2, %hb3};
    add.u64 %rd18, %rd18, %rd_ws16; ld.global.nc.v2.u32 {%rw0, %rw1}, [%rd18]; mov.b32 {%he0, %he1}, %rw0; cvt.rn.f16x2.e4m3x2 %hp0, %he0; cvt.rn.f16x2.e4m3x2 %hp1, %he1;
    mov.b32 {%h0, %h1}, %hp0; cvt.f32.f16 %fx0, %h0; cvt.f32.f16 %fx1, %h1; cvt.rn.bf16x2.f32 %hb0, %fx1, %fx0; mov.b32 {%h0, %h1}, %hp1; cvt.f32.f16 %fx2, %h0; cvt.f32.f16 %fx3, %h1; cvt.rn.bf16x2.f32 %hb1, %fx3, %fx2;
    mov.b32 {%he0, %he1}, %rw1; cvt.rn.f16x2.e4m3x2 %hp0, %he0; cvt.rn.f16x2.e4m3x2 %hp1, %he1; mov.b32 {%h0, %h1}, %hp0; cvt.f32.f16 %fx0, %h0; cvt.f32.f16 %fx1, %h1; cvt.rn.bf16x2.f32 %hb2, %fx1, %fx0; mov.b32 {%h0, %h1}, %hp1; cvt.f32.f16 %fx2, %h0; cvt.f32.f16 %fx3, %h1; cvt.rn.bf16x2.f32 %hb3, %fx3, %fx2; st.shared.v4.b32 [%rd_sw0 + 14336], {%hb0, %hb1, %hb2, %hb3};
    bar.sync 0;
    fence.proxy.async.shared::cta;

    mov.u32 %r28, 0;
L_MW16D_KB:
    // Half 0 (buf 0, k=0..63): clear %ft via scaleD=0 on first MMA
    wgmma.fence.sync.aligned;
    wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%ft0,%ft1,%ft2,%ft3,%ft4,%ft5,%ft6,%ft7,%ft8,%ft9,%ft10,%ft11,%ft12,%ft13,%ft14,%ft15,%ft16,%ft17,%ft18,%ft19,%ft20,%ft21,%ft22,%ft23,%ft24,%ft25,%ft26,%ft27,%ft28,%ft29,%ft30,%ft31,%ft32,%ft33,%ft34,%ft35,%ft36,%ft37,%ft38,%ft39,%ft40,%ft41,%ft42,%ft43,%ft44,%ft45,%ft46,%ft47,%ft48,%ft49,%ft50,%ft51,%ft52,%ft53,%ft54,%ft55,%ft56,%ft57,%ft58,%ft59,%ft60,%ft61,%ft62,%ft63}, %rd_da0, %rd_db0, 0, 1, 1, 0, 0;
    add.u64 %rd_ta, %rd_da0, 2; add.u64 %rd_tb, %rd_db0, 2;
    wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%ft0,%ft1,%ft2,%ft3,%ft4,%ft5,%ft6,%ft7,%ft8,%ft9,%ft10,%ft11,%ft12,%ft13,%ft14,%ft15,%ft16,%ft17,%ft18,%ft19,%ft20,%ft21,%ft22,%ft23,%ft24,%ft25,%ft26,%ft27,%ft28,%ft29,%ft30,%ft31,%ft32,%ft33,%ft34,%ft35,%ft36,%ft37,%ft38,%ft39,%ft40,%ft41,%ft42,%ft43,%ft44,%ft45,%ft46,%ft47,%ft48,%ft49,%ft50,%ft51,%ft52,%ft53,%ft54,%ft55,%ft56,%ft57,%ft58,%ft59,%ft60,%ft61,%ft62,%ft63}, %rd_ta, %rd_tb, 1, 1, 1, 0, 0;
    add.u64 %rd_ta, %rd_da0, 4; add.u64 %rd_tb, %rd_db0, 4;
    wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%ft0,%ft1,%ft2,%ft3,%ft4,%ft5,%ft6,%ft7,%ft8,%ft9,%ft10,%ft11,%ft12,%ft13,%ft14,%ft15,%ft16,%ft17,%ft18,%ft19,%ft20,%ft21,%ft22,%ft23,%ft24,%ft25,%ft26,%ft27,%ft28,%ft29,%ft30,%ft31,%ft32,%ft33,%ft34,%ft35,%ft36,%ft37,%ft38,%ft39,%ft40,%ft41,%ft42,%ft43,%ft44,%ft45,%ft46,%ft47,%ft48,%ft49,%ft50,%ft51,%ft52,%ft53,%ft54,%ft55,%ft56,%ft57,%ft58,%ft59,%ft60,%ft61,%ft62,%ft63}, %rd_ta, %rd_tb, 1, 1, 1, 0, 0;
    add.u64 %rd_ta, %rd_da0, 6; add.u64 %rd_tb, %rd_db0, 6;
    wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%ft0,%ft1,%ft2,%ft3,%ft4,%ft5,%ft6,%ft7,%ft8,%ft9,%ft10,%ft11,%ft12,%ft13,%ft14,%ft15,%ft16,%ft17,%ft18,%ft19,%ft20,%ft21,%ft22,%ft23,%ft24,%ft25,%ft26,%ft27,%ft28,%ft29,%ft30,%ft31,%ft32,%ft33,%ft34,%ft35,%ft36,%ft37,%ft38,%ft39,%ft40,%ft41,%ft42,%ft43,%ft44,%ft45,%ft46,%ft47,%ft48,%ft49,%ft50,%ft51,%ft52,%ft53,%ft54,%ft55,%ft56,%ft57,%ft58,%ft59,%ft60,%ft61,%ft62,%ft63}, %rd_ta, %rd_tb, 1, 1, 1, 0, 0;
    wgmma.commit_group.sync.aligned;

    // Overlap: load kh=1 (k=64..127) into buf 1 while WGMMA reads buf 0
    add.u64 %rd_kx, %rd_kx, 256;
    add.u64 %rd_kw, %rd_kw, 64;
    add.u64 %rd18, %rd_x0, %rd_kx; ld.global.v4.f32 {%fx0, %fx1, %fx2, %fx3}, [%rd18 + 0]; ld.global.v4.f32 {%fx4, %fx5, %fx6, %fx7}, [%rd18 + 16];
    cvt.rn.bf16x2.f32 %hb0, %fx1, %fx0; cvt.rn.bf16x2.f32 %hb1, %fx3, %fx2; cvt.rn.bf16x2.f32 %hb2, %fx5, %fx4; cvt.rn.bf16x2.f32 %hb3, %fx7, %fx6; st.shared.v4.b32 [%rd_sx1 +    0], {%hb0, %hb1, %hb2, %hb3};
    add.u64 %rd18, %rd_x1, %rd_kx; ld.global.v4.f32 {%fx0, %fx1, %fx2, %fx3}, [%rd18 + 0]; ld.global.v4.f32 {%fx4, %fx5, %fx6, %fx7}, [%rd18 + 16];
    cvt.rn.bf16x2.f32 %hb0, %fx1, %fx0; cvt.rn.bf16x2.f32 %hb1, %fx3, %fx2; cvt.rn.bf16x2.f32 %hb2, %fx5, %fx4; cvt.rn.bf16x2.f32 %hb3, %fx7, %fx6; st.shared.v4.b32 [%rd_sx1 + 2048], {%hb0, %hb1, %hb2, %hb3};
    add.u64 %rd18, %rd_x2, %rd_kx; ld.global.v4.f32 {%fx0, %fx1, %fx2, %fx3}, [%rd18 + 0]; ld.global.v4.f32 {%fx4, %fx5, %fx6, %fx7}, [%rd18 + 16];
    cvt.rn.bf16x2.f32 %hb0, %fx1, %fx0; cvt.rn.bf16x2.f32 %hb1, %fx3, %fx2; cvt.rn.bf16x2.f32 %hb2, %fx5, %fx4; cvt.rn.bf16x2.f32 %hb3, %fx7, %fx6; st.shared.v4.b32 [%rd_sx1 + 4096], {%hb0, %hb1, %hb2, %hb3};
    add.u64 %rd18, %rd_x3, %rd_kx; ld.global.v4.f32 {%fx0, %fx1, %fx2, %fx3}, [%rd18 + 0]; ld.global.v4.f32 {%fx4, %fx5, %fx6, %fx7}, [%rd18 + 16];
    cvt.rn.bf16x2.f32 %hb0, %fx1, %fx0; cvt.rn.bf16x2.f32 %hb1, %fx3, %fx2; cvt.rn.bf16x2.f32 %hb2, %fx5, %fx4; cvt.rn.bf16x2.f32 %hb3, %fx7, %fx6; st.shared.v4.b32 [%rd_sx1 + 6144], {%hb0, %hb1, %hb2, %hb3};
    add.u64 %rd18, %rd_w0, %rd_kw;
    ld.global.nc.v2.u32 {%rw0, %rw1}, [%rd18]; mov.b32 {%he0, %he1}, %rw0; cvt.rn.f16x2.e4m3x2 %hp0, %he0; cvt.rn.f16x2.e4m3x2 %hp1, %he1;
    mov.b32 {%h0, %h1}, %hp0; cvt.f32.f16 %fx0, %h0; cvt.f32.f16 %fx1, %h1; cvt.rn.bf16x2.f32 %hb0, %fx1, %fx0; mov.b32 {%h0, %h1}, %hp1; cvt.f32.f16 %fx2, %h0; cvt.f32.f16 %fx3, %h1; cvt.rn.bf16x2.f32 %hb1, %fx3, %fx2;
    mov.b32 {%he0, %he1}, %rw1; cvt.rn.f16x2.e4m3x2 %hp0, %he0; cvt.rn.f16x2.e4m3x2 %hp1, %he1; mov.b32 {%h0, %h1}, %hp0; cvt.f32.f16 %fx0, %h0; cvt.f32.f16 %fx1, %h1; cvt.rn.bf16x2.f32 %hb2, %fx1, %fx0; mov.b32 {%h0, %h1}, %hp1; cvt.f32.f16 %fx2, %h0; cvt.f32.f16 %fx3, %h1; cvt.rn.bf16x2.f32 %hb3, %fx3, %fx2; st.shared.v4.b32 [%rd_sw1 +     0], {%hb0, %hb1, %hb2, %hb3};
    add.u64 %rd18, %rd18, %rd_ws16; ld.global.nc.v2.u32 {%rw0, %rw1}, [%rd18]; mov.b32 {%he0, %he1}, %rw0; cvt.rn.f16x2.e4m3x2 %hp0, %he0; cvt.rn.f16x2.e4m3x2 %hp1, %he1;
    mov.b32 {%h0, %h1}, %hp0; cvt.f32.f16 %fx0, %h0; cvt.f32.f16 %fx1, %h1; cvt.rn.bf16x2.f32 %hb0, %fx1, %fx0; mov.b32 {%h0, %h1}, %hp1; cvt.f32.f16 %fx2, %h0; cvt.f32.f16 %fx3, %h1; cvt.rn.bf16x2.f32 %hb1, %fx3, %fx2;
    mov.b32 {%he0, %he1}, %rw1; cvt.rn.f16x2.e4m3x2 %hp0, %he0; cvt.rn.f16x2.e4m3x2 %hp1, %he1; mov.b32 {%h0, %h1}, %hp0; cvt.f32.f16 %fx0, %h0; cvt.f32.f16 %fx1, %h1; cvt.rn.bf16x2.f32 %hb2, %fx1, %fx0; mov.b32 {%h0, %h1}, %hp1; cvt.f32.f16 %fx2, %h0; cvt.f32.f16 %fx3, %h1; cvt.rn.bf16x2.f32 %hb3, %fx3, %fx2; st.shared.v4.b32 [%rd_sw1 +  2048], {%hb0, %hb1, %hb2, %hb3};
    add.u64 %rd18, %rd18, %rd_ws16; ld.global.nc.v2.u32 {%rw0, %rw1}, [%rd18]; mov.b32 {%he0, %he1}, %rw0; cvt.rn.f16x2.e4m3x2 %hp0, %he0; cvt.rn.f16x2.e4m3x2 %hp1, %he1;
    mov.b32 {%h0, %h1}, %hp0; cvt.f32.f16 %fx0, %h0; cvt.f32.f16 %fx1, %h1; cvt.rn.bf16x2.f32 %hb0, %fx1, %fx0; mov.b32 {%h0, %h1}, %hp1; cvt.f32.f16 %fx2, %h0; cvt.f32.f16 %fx3, %h1; cvt.rn.bf16x2.f32 %hb1, %fx3, %fx2;
    mov.b32 {%he0, %he1}, %rw1; cvt.rn.f16x2.e4m3x2 %hp0, %he0; cvt.rn.f16x2.e4m3x2 %hp1, %he1; mov.b32 {%h0, %h1}, %hp0; cvt.f32.f16 %fx0, %h0; cvt.f32.f16 %fx1, %h1; cvt.rn.bf16x2.f32 %hb2, %fx1, %fx0; mov.b32 {%h0, %h1}, %hp1; cvt.f32.f16 %fx2, %h0; cvt.f32.f16 %fx3, %h1; cvt.rn.bf16x2.f32 %hb3, %fx3, %fx2; st.shared.v4.b32 [%rd_sw1 +  4096], {%hb0, %hb1, %hb2, %hb3};
    add.u64 %rd18, %rd18, %rd_ws16; ld.global.nc.v2.u32 {%rw0, %rw1}, [%rd18]; mov.b32 {%he0, %he1}, %rw0; cvt.rn.f16x2.e4m3x2 %hp0, %he0; cvt.rn.f16x2.e4m3x2 %hp1, %he1;
    mov.b32 {%h0, %h1}, %hp0; cvt.f32.f16 %fx0, %h0; cvt.f32.f16 %fx1, %h1; cvt.rn.bf16x2.f32 %hb0, %fx1, %fx0; mov.b32 {%h0, %h1}, %hp1; cvt.f32.f16 %fx2, %h0; cvt.f32.f16 %fx3, %h1; cvt.rn.bf16x2.f32 %hb1, %fx3, %fx2;
    mov.b32 {%he0, %he1}, %rw1; cvt.rn.f16x2.e4m3x2 %hp0, %he0; cvt.rn.f16x2.e4m3x2 %hp1, %he1; mov.b32 {%h0, %h1}, %hp0; cvt.f32.f16 %fx0, %h0; cvt.f32.f16 %fx1, %h1; cvt.rn.bf16x2.f32 %hb2, %fx1, %fx0; mov.b32 {%h0, %h1}, %hp1; cvt.f32.f16 %fx2, %h0; cvt.f32.f16 %fx3, %h1; cvt.rn.bf16x2.f32 %hb3, %fx3, %fx2; st.shared.v4.b32 [%rd_sw1 +  6144], {%hb0, %hb1, %hb2, %hb3};
    add.u64 %rd18, %rd18, %rd_ws16; ld.global.nc.v2.u32 {%rw0, %rw1}, [%rd18]; mov.b32 {%he0, %he1}, %rw0; cvt.rn.f16x2.e4m3x2 %hp0, %he0; cvt.rn.f16x2.e4m3x2 %hp1, %he1;
    mov.b32 {%h0, %h1}, %hp0; cvt.f32.f16 %fx0, %h0; cvt.f32.f16 %fx1, %h1; cvt.rn.bf16x2.f32 %hb0, %fx1, %fx0; mov.b32 {%h0, %h1}, %hp1; cvt.f32.f16 %fx2, %h0; cvt.f32.f16 %fx3, %h1; cvt.rn.bf16x2.f32 %hb1, %fx3, %fx2;
    mov.b32 {%he0, %he1}, %rw1; cvt.rn.f16x2.e4m3x2 %hp0, %he0; cvt.rn.f16x2.e4m3x2 %hp1, %he1; mov.b32 {%h0, %h1}, %hp0; cvt.f32.f16 %fx0, %h0; cvt.f32.f16 %fx1, %h1; cvt.rn.bf16x2.f32 %hb2, %fx1, %fx0; mov.b32 {%h0, %h1}, %hp1; cvt.f32.f16 %fx2, %h0; cvt.f32.f16 %fx3, %h1; cvt.rn.bf16x2.f32 %hb3, %fx3, %fx2; st.shared.v4.b32 [%rd_sw1 +  8192], {%hb0, %hb1, %hb2, %hb3};
    add.u64 %rd18, %rd18, %rd_ws16; ld.global.nc.v2.u32 {%rw0, %rw1}, [%rd18]; mov.b32 {%he0, %he1}, %rw0; cvt.rn.f16x2.e4m3x2 %hp0, %he0; cvt.rn.f16x2.e4m3x2 %hp1, %he1;
    mov.b32 {%h0, %h1}, %hp0; cvt.f32.f16 %fx0, %h0; cvt.f32.f16 %fx1, %h1; cvt.rn.bf16x2.f32 %hb0, %fx1, %fx0; mov.b32 {%h0, %h1}, %hp1; cvt.f32.f16 %fx2, %h0; cvt.f32.f16 %fx3, %h1; cvt.rn.bf16x2.f32 %hb1, %fx3, %fx2;
    mov.b32 {%he0, %he1}, %rw1; cvt.rn.f16x2.e4m3x2 %hp0, %he0; cvt.rn.f16x2.e4m3x2 %hp1, %he1; mov.b32 {%h0, %h1}, %hp0; cvt.f32.f16 %fx0, %h0; cvt.f32.f16 %fx1, %h1; cvt.rn.bf16x2.f32 %hb2, %fx1, %fx0; mov.b32 {%h0, %h1}, %hp1; cvt.f32.f16 %fx2, %h0; cvt.f32.f16 %fx3, %h1; cvt.rn.bf16x2.f32 %hb3, %fx3, %fx2; st.shared.v4.b32 [%rd_sw1 + 10240], {%hb0, %hb1, %hb2, %hb3};
    add.u64 %rd18, %rd18, %rd_ws16; ld.global.nc.v2.u32 {%rw0, %rw1}, [%rd18]; mov.b32 {%he0, %he1}, %rw0; cvt.rn.f16x2.e4m3x2 %hp0, %he0; cvt.rn.f16x2.e4m3x2 %hp1, %he1;
    mov.b32 {%h0, %h1}, %hp0; cvt.f32.f16 %fx0, %h0; cvt.f32.f16 %fx1, %h1; cvt.rn.bf16x2.f32 %hb0, %fx1, %fx0; mov.b32 {%h0, %h1}, %hp1; cvt.f32.f16 %fx2, %h0; cvt.f32.f16 %fx3, %h1; cvt.rn.bf16x2.f32 %hb1, %fx3, %fx2;
    mov.b32 {%he0, %he1}, %rw1; cvt.rn.f16x2.e4m3x2 %hp0, %he0; cvt.rn.f16x2.e4m3x2 %hp1, %he1; mov.b32 {%h0, %h1}, %hp0; cvt.f32.f16 %fx0, %h0; cvt.f32.f16 %fx1, %h1; cvt.rn.bf16x2.f32 %hb2, %fx1, %fx0; mov.b32 {%h0, %h1}, %hp1; cvt.f32.f16 %fx2, %h0; cvt.f32.f16 %fx3, %h1; cvt.rn.bf16x2.f32 %hb3, %fx3, %fx2; st.shared.v4.b32 [%rd_sw1 + 12288], {%hb0, %hb1, %hb2, %hb3};
    add.u64 %rd18, %rd18, %rd_ws16; ld.global.nc.v2.u32 {%rw0, %rw1}, [%rd18]; mov.b32 {%he0, %he1}, %rw0; cvt.rn.f16x2.e4m3x2 %hp0, %he0; cvt.rn.f16x2.e4m3x2 %hp1, %he1;
    mov.b32 {%h0, %h1}, %hp0; cvt.f32.f16 %fx0, %h0; cvt.f32.f16 %fx1, %h1; cvt.rn.bf16x2.f32 %hb0, %fx1, %fx0; mov.b32 {%h0, %h1}, %hp1; cvt.f32.f16 %fx2, %h0; cvt.f32.f16 %fx3, %h1; cvt.rn.bf16x2.f32 %hb1, %fx3, %fx2;
    mov.b32 {%he0, %he1}, %rw1; cvt.rn.f16x2.e4m3x2 %hp0, %he0; cvt.rn.f16x2.e4m3x2 %hp1, %he1; mov.b32 {%h0, %h1}, %hp0; cvt.f32.f16 %fx0, %h0; cvt.f32.f16 %fx1, %h1; cvt.rn.bf16x2.f32 %hb2, %fx1, %fx0; mov.b32 {%h0, %h1}, %hp1; cvt.f32.f16 %fx2, %h0; cvt.f32.f16 %fx3, %h1; cvt.rn.bf16x2.f32 %hb3, %fx3, %fx2; st.shared.v4.b32 [%rd_sw1 + 14336], {%hb0, %hb1, %hb2, %hb3};
    wgmma.wait_group.sync.aligned 0;
    bar.sync 0;
    fence.proxy.async.shared::cta;

    // Half 1 (buf 1, k=64..127): accumulate into %ft via scaleD=1
    wgmma.fence.sync.aligned;
    wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%ft0,%ft1,%ft2,%ft3,%ft4,%ft5,%ft6,%ft7,%ft8,%ft9,%ft10,%ft11,%ft12,%ft13,%ft14,%ft15,%ft16,%ft17,%ft18,%ft19,%ft20,%ft21,%ft22,%ft23,%ft24,%ft25,%ft26,%ft27,%ft28,%ft29,%ft30,%ft31,%ft32,%ft33,%ft34,%ft35,%ft36,%ft37,%ft38,%ft39,%ft40,%ft41,%ft42,%ft43,%ft44,%ft45,%ft46,%ft47,%ft48,%ft49,%ft50,%ft51,%ft52,%ft53,%ft54,%ft55,%ft56,%ft57,%ft58,%ft59,%ft60,%ft61,%ft62,%ft63}, %rd_da1, %rd_db1, 1, 1, 1, 0, 0;
    add.u64 %rd_ta, %rd_da1, 2; add.u64 %rd_tb, %rd_db1, 2;
    wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%ft0,%ft1,%ft2,%ft3,%ft4,%ft5,%ft6,%ft7,%ft8,%ft9,%ft10,%ft11,%ft12,%ft13,%ft14,%ft15,%ft16,%ft17,%ft18,%ft19,%ft20,%ft21,%ft22,%ft23,%ft24,%ft25,%ft26,%ft27,%ft28,%ft29,%ft30,%ft31,%ft32,%ft33,%ft34,%ft35,%ft36,%ft37,%ft38,%ft39,%ft40,%ft41,%ft42,%ft43,%ft44,%ft45,%ft46,%ft47,%ft48,%ft49,%ft50,%ft51,%ft52,%ft53,%ft54,%ft55,%ft56,%ft57,%ft58,%ft59,%ft60,%ft61,%ft62,%ft63}, %rd_ta, %rd_tb, 1, 1, 1, 0, 0;
    add.u64 %rd_ta, %rd_da1, 4; add.u64 %rd_tb, %rd_db1, 4;
    wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%ft0,%ft1,%ft2,%ft3,%ft4,%ft5,%ft6,%ft7,%ft8,%ft9,%ft10,%ft11,%ft12,%ft13,%ft14,%ft15,%ft16,%ft17,%ft18,%ft19,%ft20,%ft21,%ft22,%ft23,%ft24,%ft25,%ft26,%ft27,%ft28,%ft29,%ft30,%ft31,%ft32,%ft33,%ft34,%ft35,%ft36,%ft37,%ft38,%ft39,%ft40,%ft41,%ft42,%ft43,%ft44,%ft45,%ft46,%ft47,%ft48,%ft49,%ft50,%ft51,%ft52,%ft53,%ft54,%ft55,%ft56,%ft57,%ft58,%ft59,%ft60,%ft61,%ft62,%ft63}, %rd_ta, %rd_tb, 1, 1, 1, 0, 0;
    add.u64 %rd_ta, %rd_da1, 6; add.u64 %rd_tb, %rd_db1, 6;
    wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%ft0,%ft1,%ft2,%ft3,%ft4,%ft5,%ft6,%ft7,%ft8,%ft9,%ft10,%ft11,%ft12,%ft13,%ft14,%ft15,%ft16,%ft17,%ft18,%ft19,%ft20,%ft21,%ft22,%ft23,%ft24,%ft25,%ft26,%ft27,%ft28,%ft29,%ft30,%ft31,%ft32,%ft33,%ft34,%ft35,%ft36,%ft37,%ft38,%ft39,%ft40,%ft41,%ft42,%ft43,%ft44,%ft45,%ft46,%ft47,%ft48,%ft49,%ft50,%ft51,%ft52,%ft53,%ft54,%ft55,%ft56,%ft57,%ft58,%ft59,%ft60,%ft61,%ft62,%ft63}, %rd_ta, %rd_tb, 1, 1, 1, 0, 0;
    wgmma.commit_group.sync.aligned;

    add.u32 %r28, %r28, 1;
    setp.lt.u32 %p2, %r28, %r15;
    @!%p2 bra L_MW16D_LAST;
    add.u64 %rd_kx, %rd_kx, 256;
    add.u64 %rd_kw, %rd_kw, 64;
    add.u64 %rd18, %rd_x0, %rd_kx; ld.global.v4.f32 {%fx0, %fx1, %fx2, %fx3}, [%rd18 + 0]; ld.global.v4.f32 {%fx4, %fx5, %fx6, %fx7}, [%rd18 + 16];
    cvt.rn.bf16x2.f32 %hb0, %fx1, %fx0; cvt.rn.bf16x2.f32 %hb1, %fx3, %fx2; cvt.rn.bf16x2.f32 %hb2, %fx5, %fx4; cvt.rn.bf16x2.f32 %hb3, %fx7, %fx6; st.shared.v4.b32 [%rd_sx0 +    0], {%hb0, %hb1, %hb2, %hb3};
    add.u64 %rd18, %rd_x1, %rd_kx; ld.global.v4.f32 {%fx0, %fx1, %fx2, %fx3}, [%rd18 + 0]; ld.global.v4.f32 {%fx4, %fx5, %fx6, %fx7}, [%rd18 + 16];
    cvt.rn.bf16x2.f32 %hb0, %fx1, %fx0; cvt.rn.bf16x2.f32 %hb1, %fx3, %fx2; cvt.rn.bf16x2.f32 %hb2, %fx5, %fx4; cvt.rn.bf16x2.f32 %hb3, %fx7, %fx6; st.shared.v4.b32 [%rd_sx0 + 2048], {%hb0, %hb1, %hb2, %hb3};
    add.u64 %rd18, %rd_x2, %rd_kx; ld.global.v4.f32 {%fx0, %fx1, %fx2, %fx3}, [%rd18 + 0]; ld.global.v4.f32 {%fx4, %fx5, %fx6, %fx7}, [%rd18 + 16];
    cvt.rn.bf16x2.f32 %hb0, %fx1, %fx0; cvt.rn.bf16x2.f32 %hb1, %fx3, %fx2; cvt.rn.bf16x2.f32 %hb2, %fx5, %fx4; cvt.rn.bf16x2.f32 %hb3, %fx7, %fx6; st.shared.v4.b32 [%rd_sx0 + 4096], {%hb0, %hb1, %hb2, %hb3};
    add.u64 %rd18, %rd_x3, %rd_kx; ld.global.v4.f32 {%fx0, %fx1, %fx2, %fx3}, [%rd18 + 0]; ld.global.v4.f32 {%fx4, %fx5, %fx6, %fx7}, [%rd18 + 16];
    cvt.rn.bf16x2.f32 %hb0, %fx1, %fx0; cvt.rn.bf16x2.f32 %hb1, %fx3, %fx2; cvt.rn.bf16x2.f32 %hb2, %fx5, %fx4; cvt.rn.bf16x2.f32 %hb3, %fx7, %fx6; st.shared.v4.b32 [%rd_sx0 + 6144], {%hb0, %hb1, %hb2, %hb3};
    add.u64 %rd18, %rd_w0, %rd_kw;
    ld.global.nc.v2.u32 {%rw0, %rw1}, [%rd18]; mov.b32 {%he0, %he1}, %rw0; cvt.rn.f16x2.e4m3x2 %hp0, %he0; cvt.rn.f16x2.e4m3x2 %hp1, %he1;
    mov.b32 {%h0, %h1}, %hp0; cvt.f32.f16 %fx0, %h0; cvt.f32.f16 %fx1, %h1; cvt.rn.bf16x2.f32 %hb0, %fx1, %fx0; mov.b32 {%h0, %h1}, %hp1; cvt.f32.f16 %fx2, %h0; cvt.f32.f16 %fx3, %h1; cvt.rn.bf16x2.f32 %hb1, %fx3, %fx2;
    mov.b32 {%he0, %he1}, %rw1; cvt.rn.f16x2.e4m3x2 %hp0, %he0; cvt.rn.f16x2.e4m3x2 %hp1, %he1; mov.b32 {%h0, %h1}, %hp0; cvt.f32.f16 %fx0, %h0; cvt.f32.f16 %fx1, %h1; cvt.rn.bf16x2.f32 %hb2, %fx1, %fx0; mov.b32 {%h0, %h1}, %hp1; cvt.f32.f16 %fx2, %h0; cvt.f32.f16 %fx3, %h1; cvt.rn.bf16x2.f32 %hb3, %fx3, %fx2; st.shared.v4.b32 [%rd_sw0 +     0], {%hb0, %hb1, %hb2, %hb3};
    add.u64 %rd18, %rd18, %rd_ws16; ld.global.nc.v2.u32 {%rw0, %rw1}, [%rd18]; mov.b32 {%he0, %he1}, %rw0; cvt.rn.f16x2.e4m3x2 %hp0, %he0; cvt.rn.f16x2.e4m3x2 %hp1, %he1;
    mov.b32 {%h0, %h1}, %hp0; cvt.f32.f16 %fx0, %h0; cvt.f32.f16 %fx1, %h1; cvt.rn.bf16x2.f32 %hb0, %fx1, %fx0; mov.b32 {%h0, %h1}, %hp1; cvt.f32.f16 %fx2, %h0; cvt.f32.f16 %fx3, %h1; cvt.rn.bf16x2.f32 %hb1, %fx3, %fx2;
    mov.b32 {%he0, %he1}, %rw1; cvt.rn.f16x2.e4m3x2 %hp0, %he0; cvt.rn.f16x2.e4m3x2 %hp1, %he1; mov.b32 {%h0, %h1}, %hp0; cvt.f32.f16 %fx0, %h0; cvt.f32.f16 %fx1, %h1; cvt.rn.bf16x2.f32 %hb2, %fx1, %fx0; mov.b32 {%h0, %h1}, %hp1; cvt.f32.f16 %fx2, %h0; cvt.f32.f16 %fx3, %h1; cvt.rn.bf16x2.f32 %hb3, %fx3, %fx2; st.shared.v4.b32 [%rd_sw0 +  2048], {%hb0, %hb1, %hb2, %hb3};
    add.u64 %rd18, %rd18, %rd_ws16; ld.global.nc.v2.u32 {%rw0, %rw1}, [%rd18]; mov.b32 {%he0, %he1}, %rw0; cvt.rn.f16x2.e4m3x2 %hp0, %he0; cvt.rn.f16x2.e4m3x2 %hp1, %he1;
    mov.b32 {%h0, %h1}, %hp0; cvt.f32.f16 %fx0, %h0; cvt.f32.f16 %fx1, %h1; cvt.rn.bf16x2.f32 %hb0, %fx1, %fx0; mov.b32 {%h0, %h1}, %hp1; cvt.f32.f16 %fx2, %h0; cvt.f32.f16 %fx3, %h1; cvt.rn.bf16x2.f32 %hb1, %fx3, %fx2;
    mov.b32 {%he0, %he1}, %rw1; cvt.rn.f16x2.e4m3x2 %hp0, %he0; cvt.rn.f16x2.e4m3x2 %hp1, %he1; mov.b32 {%h0, %h1}, %hp0; cvt.f32.f16 %fx0, %h0; cvt.f32.f16 %fx1, %h1; cvt.rn.bf16x2.f32 %hb2, %fx1, %fx0; mov.b32 {%h0, %h1}, %hp1; cvt.f32.f16 %fx2, %h0; cvt.f32.f16 %fx3, %h1; cvt.rn.bf16x2.f32 %hb3, %fx3, %fx2; st.shared.v4.b32 [%rd_sw0 +  4096], {%hb0, %hb1, %hb2, %hb3};
    add.u64 %rd18, %rd18, %rd_ws16; ld.global.nc.v2.u32 {%rw0, %rw1}, [%rd18]; mov.b32 {%he0, %he1}, %rw0; cvt.rn.f16x2.e4m3x2 %hp0, %he0; cvt.rn.f16x2.e4m3x2 %hp1, %he1;
    mov.b32 {%h0, %h1}, %hp0; cvt.f32.f16 %fx0, %h0; cvt.f32.f16 %fx1, %h1; cvt.rn.bf16x2.f32 %hb0, %fx1, %fx0; mov.b32 {%h0, %h1}, %hp1; cvt.f32.f16 %fx2, %h0; cvt.f32.f16 %fx3, %h1; cvt.rn.bf16x2.f32 %hb1, %fx3, %fx2;
    mov.b32 {%he0, %he1}, %rw1; cvt.rn.f16x2.e4m3x2 %hp0, %he0; cvt.rn.f16x2.e4m3x2 %hp1, %he1; mov.b32 {%h0, %h1}, %hp0; cvt.f32.f16 %fx0, %h0; cvt.f32.f16 %fx1, %h1; cvt.rn.bf16x2.f32 %hb2, %fx1, %fx0; mov.b32 {%h0, %h1}, %hp1; cvt.f32.f16 %fx2, %h0; cvt.f32.f16 %fx3, %h1; cvt.rn.bf16x2.f32 %hb3, %fx3, %fx2; st.shared.v4.b32 [%rd_sw0 +  6144], {%hb0, %hb1, %hb2, %hb3};
    add.u64 %rd18, %rd18, %rd_ws16; ld.global.nc.v2.u32 {%rw0, %rw1}, [%rd18]; mov.b32 {%he0, %he1}, %rw0; cvt.rn.f16x2.e4m3x2 %hp0, %he0; cvt.rn.f16x2.e4m3x2 %hp1, %he1;
    mov.b32 {%h0, %h1}, %hp0; cvt.f32.f16 %fx0, %h0; cvt.f32.f16 %fx1, %h1; cvt.rn.bf16x2.f32 %hb0, %fx1, %fx0; mov.b32 {%h0, %h1}, %hp1; cvt.f32.f16 %fx2, %h0; cvt.f32.f16 %fx3, %h1; cvt.rn.bf16x2.f32 %hb1, %fx3, %fx2;
    mov.b32 {%he0, %he1}, %rw1; cvt.rn.f16x2.e4m3x2 %hp0, %he0; cvt.rn.f16x2.e4m3x2 %hp1, %he1; mov.b32 {%h0, %h1}, %hp0; cvt.f32.f16 %fx0, %h0; cvt.f32.f16 %fx1, %h1; cvt.rn.bf16x2.f32 %hb2, %fx1, %fx0; mov.b32 {%h0, %h1}, %hp1; cvt.f32.f16 %fx2, %h0; cvt.f32.f16 %fx3, %h1; cvt.rn.bf16x2.f32 %hb3, %fx3, %fx2; st.shared.v4.b32 [%rd_sw0 +  8192], {%hb0, %hb1, %hb2, %hb3};
    add.u64 %rd18, %rd18, %rd_ws16; ld.global.nc.v2.u32 {%rw0, %rw1}, [%rd18]; mov.b32 {%he0, %he1}, %rw0; cvt.rn.f16x2.e4m3x2 %hp0, %he0; cvt.rn.f16x2.e4m3x2 %hp1, %he1;
    mov.b32 {%h0, %h1}, %hp0; cvt.f32.f16 %fx0, %h0; cvt.f32.f16 %fx1, %h1; cvt.rn.bf16x2.f32 %hb0, %fx1, %fx0; mov.b32 {%h0, %h1}, %hp1; cvt.f32.f16 %fx2, %h0; cvt.f32.f16 %fx3, %h1; cvt.rn.bf16x2.f32 %hb1, %fx3, %fx2;
    mov.b32 {%he0, %he1}, %rw1; cvt.rn.f16x2.e4m3x2 %hp0, %he0; cvt.rn.f16x2.e4m3x2 %hp1, %he1; mov.b32 {%h0, %h1}, %hp0; cvt.f32.f16 %fx0, %h0; cvt.f32.f16 %fx1, %h1; cvt.rn.bf16x2.f32 %hb2, %fx1, %fx0; mov.b32 {%h0, %h1}, %hp1; cvt.f32.f16 %fx2, %h0; cvt.f32.f16 %fx3, %h1; cvt.rn.bf16x2.f32 %hb3, %fx3, %fx2; st.shared.v4.b32 [%rd_sw0 + 10240], {%hb0, %hb1, %hb2, %hb3};
    add.u64 %rd18, %rd18, %rd_ws16; ld.global.nc.v2.u32 {%rw0, %rw1}, [%rd18]; mov.b32 {%he0, %he1}, %rw0; cvt.rn.f16x2.e4m3x2 %hp0, %he0; cvt.rn.f16x2.e4m3x2 %hp1, %he1;
    mov.b32 {%h0, %h1}, %hp0; cvt.f32.f16 %fx0, %h0; cvt.f32.f16 %fx1, %h1; cvt.rn.bf16x2.f32 %hb0, %fx1, %fx0; mov.b32 {%h0, %h1}, %hp1; cvt.f32.f16 %fx2, %h0; cvt.f32.f16 %fx3, %h1; cvt.rn.bf16x2.f32 %hb1, %fx3, %fx2;
    mov.b32 {%he0, %he1}, %rw1; cvt.rn.f16x2.e4m3x2 %hp0, %he0; cvt.rn.f16x2.e4m3x2 %hp1, %he1; mov.b32 {%h0, %h1}, %hp0; cvt.f32.f16 %fx0, %h0; cvt.f32.f16 %fx1, %h1; cvt.rn.bf16x2.f32 %hb2, %fx1, %fx0; mov.b32 {%h0, %h1}, %hp1; cvt.f32.f16 %fx2, %h0; cvt.f32.f16 %fx3, %h1; cvt.rn.bf16x2.f32 %hb3, %fx3, %fx2; st.shared.v4.b32 [%rd_sw0 + 12288], {%hb0, %hb1, %hb2, %hb3};
    add.u64 %rd18, %rd18, %rd_ws16; ld.global.nc.v2.u32 {%rw0, %rw1}, [%rd18]; mov.b32 {%he0, %he1}, %rw0; cvt.rn.f16x2.e4m3x2 %hp0, %he0; cvt.rn.f16x2.e4m3x2 %hp1, %he1;
    mov.b32 {%h0, %h1}, %hp0; cvt.f32.f16 %fx0, %h0; cvt.f32.f16 %fx1, %h1; cvt.rn.bf16x2.f32 %hb0, %fx1, %fx0; mov.b32 {%h0, %h1}, %hp1; cvt.f32.f16 %fx2, %h0; cvt.f32.f16 %fx3, %h1; cvt.rn.bf16x2.f32 %hb1, %fx3, %fx2;
    mov.b32 {%he0, %he1}, %rw1; cvt.rn.f16x2.e4m3x2 %hp0, %he0; cvt.rn.f16x2.e4m3x2 %hp1, %he1; mov.b32 {%h0, %h1}, %hp0; cvt.f32.f16 %fx0, %h0; cvt.f32.f16 %fx1, %h1; cvt.rn.bf16x2.f32 %hb2, %fx1, %fx0; mov.b32 {%h0, %h1}, %hp1; cvt.f32.f16 %fx2, %h0; cvt.f32.f16 %fx3, %h1; cvt.rn.bf16x2.f32 %hb3, %fx3, %fx2; st.shared.v4.b32 [%rd_sw0 + 14336], {%hb0, %hb1, %hb2, %hb3};
L_MW16D_LAST:
    ld.global.nc.f32 %fws, [%rd8]; add.u64 %rd8, %rd8, 4;
    wgmma.wait_group.sync.aligned 0;
    fma.rn.f32 %fa0, %ft0, %fws, %fa0; fma.rn.f32 %fa1, %ft1, %fws, %fa1; fma.rn.f32 %fa2, %ft2, %fws, %fa2; fma.rn.f32 %fa3, %ft3, %fws, %fa3; fma.rn.f32 %fa4, %ft4, %fws, %fa4; fma.rn.f32 %fa5, %ft5, %fws, %fa5; fma.rn.f32 %fa6, %ft6, %fws, %fa6; fma.rn.f32 %fa7, %ft7, %fws, %fa7;
    fma.rn.f32 %fa8, %ft8, %fws, %fa8; fma.rn.f32 %fa9, %ft9, %fws, %fa9; fma.rn.f32 %fa10, %ft10, %fws, %fa10; fma.rn.f32 %fa11, %ft11, %fws, %fa11; fma.rn.f32 %fa12, %ft12, %fws, %fa12; fma.rn.f32 %fa13, %ft13, %fws, %fa13; fma.rn.f32 %fa14, %ft14, %fws, %fa14; fma.rn.f32 %fa15, %ft15, %fws, %fa15;
    fma.rn.f32 %fa16, %ft16, %fws, %fa16; fma.rn.f32 %fa17, %ft17, %fws, %fa17; fma.rn.f32 %fa18, %ft18, %fws, %fa18; fma.rn.f32 %fa19, %ft19, %fws, %fa19; fma.rn.f32 %fa20, %ft20, %fws, %fa20; fma.rn.f32 %fa21, %ft21, %fws, %fa21; fma.rn.f32 %fa22, %ft22, %fws, %fa22; fma.rn.f32 %fa23, %ft23, %fws, %fa23;
    fma.rn.f32 %fa24, %ft24, %fws, %fa24; fma.rn.f32 %fa25, %ft25, %fws, %fa25; fma.rn.f32 %fa26, %ft26, %fws, %fa26; fma.rn.f32 %fa27, %ft27, %fws, %fa27; fma.rn.f32 %fa28, %ft28, %fws, %fa28; fma.rn.f32 %fa29, %ft29, %fws, %fa29; fma.rn.f32 %fa30, %ft30, %fws, %fa30; fma.rn.f32 %fa31, %ft31, %fws, %fa31;
    fma.rn.f32 %fa32, %ft32, %fws, %fa32; fma.rn.f32 %fa33, %ft33, %fws, %fa33; fma.rn.f32 %fa34, %ft34, %fws, %fa34; fma.rn.f32 %fa35, %ft35, %fws, %fa35; fma.rn.f32 %fa36, %ft36, %fws, %fa36; fma.rn.f32 %fa37, %ft37, %fws, %fa37; fma.rn.f32 %fa38, %ft38, %fws, %fa38; fma.rn.f32 %fa39, %ft39, %fws, %fa39;
    fma.rn.f32 %fa40, %ft40, %fws, %fa40; fma.rn.f32 %fa41, %ft41, %fws, %fa41; fma.rn.f32 %fa42, %ft42, %fws, %fa42; fma.rn.f32 %fa43, %ft43, %fws, %fa43; fma.rn.f32 %fa44, %ft44, %fws, %fa44; fma.rn.f32 %fa45, %ft45, %fws, %fa45; fma.rn.f32 %fa46, %ft46, %fws, %fa46; fma.rn.f32 %fa47, %ft47, %fws, %fa47;
    fma.rn.f32 %fa48, %ft48, %fws, %fa48; fma.rn.f32 %fa49, %ft49, %fws, %fa49; fma.rn.f32 %fa50, %ft50, %fws, %fa50; fma.rn.f32 %fa51, %ft51, %fws, %fa51; fma.rn.f32 %fa52, %ft52, %fws, %fa52; fma.rn.f32 %fa53, %ft53, %fws, %fa53; fma.rn.f32 %fa54, %ft54, %fws, %fa54; fma.rn.f32 %fa55, %ft55, %fws, %fa55;
    fma.rn.f32 %fa56, %ft56, %fws, %fa56; fma.rn.f32 %fa57, %ft57, %fws, %fa57; fma.rn.f32 %fa58, %ft58, %fws, %fa58; fma.rn.f32 %fa59, %ft59, %fws, %fa59; fma.rn.f32 %fa60, %ft60, %fws, %fa60; fma.rn.f32 %fa61, %ft61, %fws, %fa61; fma.rn.f32 %fa62, %ft62, %fws, %fa62; fma.rn.f32 %fa63, %ft63, %fws, %fa63;
    @!%p2 bra L_MW16D_ST;
    bar.sync 0;
    fence.proxy.async.shared::cta;
    bra L_MW16D_KB;

L_MW16D_ST:
    @%p0 mul.f32 %fx0, %fa0, %fwt0; @%p0 mul.f32 %fx1, %fa1, %fwt0; @%p0 st.global.v2.f32 [%rd_o0 +   0], {%fx0, %fx1}; @%p1 mul.f32 %fx2, %fa2, %fwt1; @%p1 mul.f32 %fx3, %fa3, %fwt1; @%p1 st.global.v2.f32 [%rd_o1 +   0], {%fx2, %fx3};
    @%p0 mul.f32 %fx0, %fa4, %fwt0; @%p0 mul.f32 %fx1, %fa5, %fwt0; @%p0 st.global.v2.f32 [%rd_o0 +  32], {%fx0, %fx1}; @%p1 mul.f32 %fx2, %fa6, %fwt1; @%p1 mul.f32 %fx3, %fa7, %fwt1; @%p1 st.global.v2.f32 [%rd_o1 +  32], {%fx2, %fx3};
    @%p0 mul.f32 %fx0, %fa8, %fwt0; @%p0 mul.f32 %fx1, %fa9, %fwt0; @%p0 st.global.v2.f32 [%rd_o0 +  64], {%fx0, %fx1}; @%p1 mul.f32 %fx2, %fa10, %fwt1; @%p1 mul.f32 %fx3, %fa11, %fwt1; @%p1 st.global.v2.f32 [%rd_o1 +  64], {%fx2, %fx3};
    @%p0 mul.f32 %fx0, %fa12, %fwt0; @%p0 mul.f32 %fx1, %fa13, %fwt0; @%p0 st.global.v2.f32 [%rd_o0 +  96], {%fx0, %fx1}; @%p1 mul.f32 %fx2, %fa14, %fwt1; @%p1 mul.f32 %fx3, %fa15, %fwt1; @%p1 st.global.v2.f32 [%rd_o1 +  96], {%fx2, %fx3};
    @%p0 mul.f32 %fx0, %fa16, %fwt0; @%p0 mul.f32 %fx1, %fa17, %fwt0; @%p0 st.global.v2.f32 [%rd_o0 + 128], {%fx0, %fx1}; @%p1 mul.f32 %fx2, %fa18, %fwt1; @%p1 mul.f32 %fx3, %fa19, %fwt1; @%p1 st.global.v2.f32 [%rd_o1 + 128], {%fx2, %fx3};
    @%p0 mul.f32 %fx0, %fa20, %fwt0; @%p0 mul.f32 %fx1, %fa21, %fwt0; @%p0 st.global.v2.f32 [%rd_o0 + 160], {%fx0, %fx1}; @%p1 mul.f32 %fx2, %fa22, %fwt1; @%p1 mul.f32 %fx3, %fa23, %fwt1; @%p1 st.global.v2.f32 [%rd_o1 + 160], {%fx2, %fx3};
    @%p0 mul.f32 %fx0, %fa24, %fwt0; @%p0 mul.f32 %fx1, %fa25, %fwt0; @%p0 st.global.v2.f32 [%rd_o0 + 192], {%fx0, %fx1}; @%p1 mul.f32 %fx2, %fa26, %fwt1; @%p1 mul.f32 %fx3, %fa27, %fwt1; @%p1 st.global.v2.f32 [%rd_o1 + 192], {%fx2, %fx3};
    @%p0 mul.f32 %fx0, %fa28, %fwt0; @%p0 mul.f32 %fx1, %fa29, %fwt0; @%p0 st.global.v2.f32 [%rd_o0 + 224], {%fx0, %fx1}; @%p1 mul.f32 %fx2, %fa30, %fwt1; @%p1 mul.f32 %fx3, %fa31, %fwt1; @%p1 st.global.v2.f32 [%rd_o1 + 224], {%fx2, %fx3};
    @%p0 mul.f32 %fx0, %fa32, %fwt0; @%p0 mul.f32 %fx1, %fa33, %fwt0; @%p0 st.global.v2.f32 [%rd_o0 + 256], {%fx0, %fx1}; @%p1 mul.f32 %fx2, %fa34, %fwt1; @%p1 mul.f32 %fx3, %fa35, %fwt1; @%p1 st.global.v2.f32 [%rd_o1 + 256], {%fx2, %fx3};
    @%p0 mul.f32 %fx0, %fa36, %fwt0; @%p0 mul.f32 %fx1, %fa37, %fwt0; @%p0 st.global.v2.f32 [%rd_o0 + 288], {%fx0, %fx1}; @%p1 mul.f32 %fx2, %fa38, %fwt1; @%p1 mul.f32 %fx3, %fa39, %fwt1; @%p1 st.global.v2.f32 [%rd_o1 + 288], {%fx2, %fx3};
    @%p0 mul.f32 %fx0, %fa40, %fwt0; @%p0 mul.f32 %fx1, %fa41, %fwt0; @%p0 st.global.v2.f32 [%rd_o0 + 320], {%fx0, %fx1}; @%p1 mul.f32 %fx2, %fa42, %fwt1; @%p1 mul.f32 %fx3, %fa43, %fwt1; @%p1 st.global.v2.f32 [%rd_o1 + 320], {%fx2, %fx3};
    @%p0 mul.f32 %fx0, %fa44, %fwt0; @%p0 mul.f32 %fx1, %fa45, %fwt0; @%p0 st.global.v2.f32 [%rd_o0 + 352], {%fx0, %fx1}; @%p1 mul.f32 %fx2, %fa46, %fwt1; @%p1 mul.f32 %fx3, %fa47, %fwt1; @%p1 st.global.v2.f32 [%rd_o1 + 352], {%fx2, %fx3};
    @%p0 mul.f32 %fx0, %fa48, %fwt0; @%p0 mul.f32 %fx1, %fa49, %fwt0; @%p0 st.global.v2.f32 [%rd_o0 + 384], {%fx0, %fx1}; @%p1 mul.f32 %fx2, %fa50, %fwt1; @%p1 mul.f32 %fx3, %fa51, %fwt1; @%p1 st.global.v2.f32 [%rd_o1 + 384], {%fx2, %fx3};
    @%p0 mul.f32 %fx0, %fa52, %fwt0; @%p0 mul.f32 %fx1, %fa53, %fwt0; @%p0 st.global.v2.f32 [%rd_o0 + 416], {%fx0, %fx1}; @%p1 mul.f32 %fx2, %fa54, %fwt1; @%p1 mul.f32 %fx3, %fa55, %fwt1; @%p1 st.global.v2.f32 [%rd_o1 + 416], {%fx2, %fx3};
    @%p0 mul.f32 %fx0, %fa56, %fwt0; @%p0 mul.f32 %fx1, %fa57, %fwt0; @%p0 st.global.v2.f32 [%rd_o0 + 448], {%fx0, %fx1}; @%p1 mul.f32 %fx2, %fa58, %fwt1; @%p1 mul.f32 %fx3, %fa59, %fwt1; @%p1 st.global.v2.f32 [%rd_o1 + 448], {%fx2, %fx3};
    @%p0 mul.f32 %fx0, %fa60, %fwt0; @%p0 mul.f32 %fx1, %fa61, %fwt0; @%p0 st.global.v2.f32 [%rd_o0 + 480], {%fx0, %fx1}; @%p1 mul.f32 %fx2, %fa62, %fwt1; @%p1 mul.f32 %fx3, %fa63, %fwt1; @%p1 st.global.v2.f32 [%rd_o1 + 480], {%fx2, %fx3};
    bar.sync 0;
    add.u32 %r36, %r36, %r41;
    bra L_MW16D_TB;

L_MW16D_EXIT:
    ret;
}
"#;
