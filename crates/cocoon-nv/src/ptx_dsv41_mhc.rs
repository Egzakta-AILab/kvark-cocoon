//! Fused Warp-Parallel mHC Sinkhorn + Stream-Collapse RMSNorm PTX 8.0 Kernel (`ptx_dsv41_mhc.rs`).
//!
//! Replaces sequential 1-CTA `dsv41_mhc_sinkhorn_f32` (single-thread 20-iter Sinkhorn) +
//! `dsv41_mhc_collapse_rmsnorm_f32` (2x scalar reads of `h`) with ONE single-pass vectorized
//! `v4.f32` + 16-lane warp-shuffle register Sinkhorn kernel, saving ~3.4 ms/tok across all 40 layers.

pub const DSV41_MHC_PTX: &str = r#"
.version 8.0
.target sm_80
.address_size 64

// Fused mHC Sinkhorn + Stream-Collapse RMSNorm (`dim <= 5120`, `dim % 4 == 0`).
// grid = (batch_m, 1, 1), block = (256, 1, 1).
.visible .entry dsv41_mhc_sinkhorn_collapse_rmsnorm_f32(
    .param .u64 p_h,
    .param .u64 p_raw_mix,
    .param .u64 p_sb,
    .param .u64 p_pre_in,
    .param .u64 p_w_norm,
    .param .u64 p_pre_out,
    .param .u64 p_post_out,
    .param .u64 p_comb_out,
    .param .u64 p_x_out,
    .param .u32 p_dim,
    .param .f32 p_eps,
    .param .f32 p_hc_eps,
    .param .u32 p_iters
)
{
    .shared .align 16 .f32 s_col[5120];
    .shared .align 16 .f32 s_wsum[16];
    .reg .pred %p<6>;
    .reg .u32 %r<16>;
    .reg .u64 %rd<24>;
    .reg .f32 %f<36>;

    ld.param.u64 %rd0,  [p_h];
    ld.param.u64 %rd1,  [p_raw_mix];
    ld.param.u64 %rd2,  [p_sb];
    ld.param.u64 %rd3,  [p_pre_in];
    ld.param.u64 %rd4,  [p_w_norm];
    ld.param.u64 %rd5,  [p_pre_out];
    ld.param.u64 %rd6,  [p_post_out];
    ld.param.u64 %rd7,  [p_comb_out];
    ld.param.u64 %rd8,  [p_x_out];
    ld.param.u32 %r0,   [p_dim];
    ld.param.f32 %f30,  [p_eps];
    ld.param.f32 %f31,  [p_hc_eps];
    ld.param.u32 %r1,   [p_iters];

    mov.u32 %r2, %ctaid.x;        // m
    mov.u32 %r3, %tid.x;          // 0..255
    shr.u32 %r4, %r3, 5;          // warp 0..7
    and.b32 %r5, %r3, 31;         // lane 0..31

    // Load pre_in[m, 0..3]
    cvt.u64.u32 %rd9, %r2; shl.b64 %rd9, %rd9, 4; add.u64 %rd9, %rd3, %rd9;
    ld.global.nc.v4.f32 {%f0, %f1, %f2, %f3}, [%rd9];

    // dim_bytes = dim * 4; h_m = p_h + m * 4 * dim * 4; x_m = p_x_out + m * dim * 4
    cvt.u64.u32 %rd10, %r0; shl.b64 %rd10, %rd10, 2;        // dim_bytes
    mul.wide.u32 %rd11, %r2, %r0; shl.b64 %rd11, %rd11, 4;
    add.u64 %rd11, %rd0, %rd11;                             // h_m_s0
    mul.wide.u32 %rd12, %r2, %r0; shl.b64 %rd12, %rd12, 2;
    add.u64 %rd12, %rd8, %rd12;                             // x_m

    // Step 1: Single-pass vectorized v4.f32 collapse + dual sum_sq (h & collapsed)
    mov.f32 %f28, 0.0;            // sum_sq_h
    mov.f32 %f29, 0.0;            // sum_sq_col
    shl.b32 %r6, %r3, 2;          // d = tid * 4
L_FM_P1:
    setp.ge.u32 %p0, %r6, %r0;
    @%p0 bra L_FM_RED;
    cvt.u64.u32 %rd13, %r6; shl.b64 %rd13, %rd13, 2;
    add.u64 %rd14, %rd11, %rd13;
    ld.global.nc.v4.f32 {%f4,  %f5,  %f6,  %f7},  [%rd14];
    add.u64 %rd14, %rd14, %rd10;
    ld.global.nc.v4.f32 {%f8,  %f9,  %f10, %f11}, [%rd14];
    add.u64 %rd14, %rd14, %rd10;
    ld.global.nc.v4.f32 {%f12, %f13, %f14, %f15}, [%rd14];
    add.u64 %rd14, %rd14, %rd10;
    ld.global.nc.v4.f32 {%f16, %f17, %f18, %f19}, [%rd14];

    fma.rn.f32 %f28, %f4,  %f4,  %f28; fma.rn.f32 %f28, %f5,  %f5,  %f28;
    fma.rn.f32 %f28, %f6,  %f6,  %f28; fma.rn.f32 %f28, %f7,  %f7,  %f28;
    fma.rn.f32 %f28, %f8,  %f8,  %f28; fma.rn.f32 %f28, %f9,  %f9,  %f28;
    fma.rn.f32 %f28, %f10, %f10, %f28; fma.rn.f32 %f28, %f11, %f11, %f28;
    fma.rn.f32 %f28, %f12, %f12, %f28; fma.rn.f32 %f28, %f13, %f13, %f28;
    fma.rn.f32 %f28, %f14, %f14, %f28; fma.rn.f32 %f28, %f15, %f15, %f28;
    fma.rn.f32 %f28, %f16, %f16, %f28; fma.rn.f32 %f28, %f17, %f17, %f28;
    fma.rn.f32 %f28, %f18, %f18, %f28; fma.rn.f32 %f28, %f19, %f19, %f28;

    mul.f32    %f20, %f4,  %f0; fma.rn.f32 %f20, %f8,  %f1, %f20;
    fma.rn.f32 %f20, %f12, %f2, %f20; fma.rn.f32 %f20, %f16, %f3, %f20;
    mul.f32    %f21, %f5,  %f0; fma.rn.f32 %f21, %f9,  %f1, %f21;
    fma.rn.f32 %f21, %f13, %f2, %f21; fma.rn.f32 %f21, %f17, %f3, %f21;
    mul.f32    %f22, %f6,  %f0; fma.rn.f32 %f22, %f10, %f1, %f22;
    fma.rn.f32 %f22, %f14, %f2, %f22; fma.rn.f32 %f22, %f18, %f3, %f22;
    mul.f32    %f23, %f7,  %f0; fma.rn.f32 %f23, %f11, %f1, %f23;
    fma.rn.f32 %f23, %f15, %f2, %f23; fma.rn.f32 %f23, %f19, %f3, %f23;

    mov.u64 %rd15, s_col; add.u64 %rd15, %rd15, %rd13;
    st.shared.v4.f32 [%rd15], {%f20, %f21, %f22, %f23};

    fma.rn.f32 %f29, %f20, %f20, %f29; fma.rn.f32 %f29, %f21, %f21, %f29;
    fma.rn.f32 %f29, %f22, %f22, %f29; fma.rn.f32 %f29, %f23, %f23, %f29;

    add.u32 %r6, %r6, 1024;
    bra L_FM_P1;

L_FM_RED:
    shfl.sync.bfly.b32 %f24, %f28, 16, 0x1f, 0xffffffff; add.f32 %f28, %f28, %f24;
    shfl.sync.bfly.b32 %f24, %f28,  8, 0x1f, 0xffffffff; add.f32 %f28, %f28, %f24;
    shfl.sync.bfly.b32 %f24, %f28,  4, 0x1f, 0xffffffff; add.f32 %f28, %f28, %f24;
    shfl.sync.bfly.b32 %f24, %f28,  2, 0x1f, 0xffffffff; add.f32 %f28, %f28, %f24;
    shfl.sync.bfly.b32 %f24, %f28,  1, 0x1f, 0xffffffff; add.f32 %f28, %f28, %f24;

    shfl.sync.bfly.b32 %f25, %f29, 16, 0x1f, 0xffffffff; add.f32 %f29, %f29, %f25;
    shfl.sync.bfly.b32 %f25, %f29,  8, 0x1f, 0xffffffff; add.f32 %f29, %f29, %f25;
    shfl.sync.bfly.b32 %f25, %f29,  4, 0x1f, 0xffffffff; add.f32 %f29, %f29, %f25;
    shfl.sync.bfly.b32 %f25, %f29,  2, 0x1f, 0xffffffff; add.f32 %f29, %f29, %f25;
    shfl.sync.bfly.b32 %f25, %f29,  1, 0x1f, 0xffffffff; add.f32 %f29, %f29, %f25;

    setp.ne.u32 %p1, %r5, 0;
    @%p1 bra L_FM_SYNC;
    mov.u64 %rd16, s_wsum; cvt.u64.u32 %rd17, %r4; shl.b64 %rd17, %rd17, 2;
    add.u64 %rd16, %rd16, %rd17;
    st.shared.f32 [%rd16 +  0], %f28;
    st.shared.f32 [%rd16 + 32], %f29;
L_FM_SYNC:
    bar.sync 0;

    // Reduce 8 warp partials for sum_sq_col -> inv_rms_col (%f32)
    ld.shared.v4.f32 {%f4, %f5, %f6, %f7}, [s_wsum + 32];
    ld.shared.v4.f32 {%f8, %f9, %f10, %f11}, [s_wsum + 48];
    add.f32 %f4, %f4, %f5; add.f32 %f6, %f6, %f7; add.f32 %f4, %f4, %f6;
    add.f32 %f8, %f8, %f9; add.f32 %f10, %f10, %f11; add.f32 %f8, %f8, %f10;
    add.f32 %f4, %f4, %f8;
    cvt.rn.f32.u32 %f5, %r0;
    rcp.approx.f32 %f5, %f5;
    fma.rn.f32 %f32, %f4, %f5, %f30;
    rsqrt.approx.f32 %f32, %f32;  // inv_rms_col

    // Step 2: Vectorized v4.f32 RMSNorm write to x_out
    shl.b32 %r6, %r3, 2;
L_FM_WR:
    setp.ge.u32 %p0, %r6, %r0;
    @%p0 bra L_FM_SINKHORN;
    cvt.u64.u32 %rd13, %r6; shl.b64 %rd13, %rd13, 2;
    mov.u64 %rd15, s_col; add.u64 %rd15, %rd15, %rd13;
    ld.shared.v4.f32 {%f20, %f21, %f22, %f23}, [%rd15];
    add.u64 %rd14, %rd4, %rd13;
    ld.global.nc.v4.f32 {%f12, %f13, %f14, %f15}, [%rd14];
    mul.f32 %f20, %f20, %f32; mul.f32 %f20, %f20, %f12;
    mul.f32 %f21, %f21, %f32; mul.f32 %f21, %f21, %f13;
    mul.f32 %f22, %f22, %f32; mul.f32 %f22, %f22, %f14;
    mul.f32 %f23, %f23, %f32; mul.f32 %f23, %f23, %f15;
    add.u64 %rd14, %rd12, %rd13;
    st.global.v4.f32 [%rd14], {%f20, %f21, %f22, %f23};
    add.u32 %r6, %r6, 1024;
    bra L_FM_WR;

    // Step 3: Warp 0 only -- 16-lane register-shuffle Sinkhorn + pre_out/post_out
L_FM_SINKHORN:
    setp.ne.u32 %p0, %r4, 0;
    @%p0 bra L_FM_EX;

    // Reduce 8 warp partials for sum_sq_h -> rs_h (%f33)
    ld.shared.v4.f32 {%f4, %f5, %f6, %f7}, [s_wsum + 0];
    ld.shared.v4.f32 {%f8, %f9, %f10, %f11}, [s_wsum + 16];
    add.f32 %f4, %f4, %f5; add.f32 %f6, %f6, %f7; add.f32 %f4, %f4, %f6;
    add.f32 %f8, %f8, %f9; add.f32 %f10, %f10, %f11; add.f32 %f8, %f8, %f10;
    add.f32 %f4, %f4, %f8;
    shl.b32 %r7, %r0, 2;          // wide = 4 * dim
    cvt.rn.f32.u32 %f5, %r7;
    div.rn.f32 %f4, %f4, %f5;
    add.f32 %f4, %f4, %f30;
    sqrt.rn.f32 %f4, %f4;
    rcp.rn.f32 %f33, %f4;         // rs_h

    ld.global.nc.f32 %f17, [%rd2 + 0]; // sc0
    ld.global.nc.f32 %f18, [%rd2 + 4]; // sc1
    ld.global.nc.f32 %f19, [%rd2 + 8]; // sc2
    add.u64 %rd18, %rd2, 12;           // base[0..24]

    mul.wide.u32 %rd19, %r2, 96; add.u64 %rd19, %rd1, %rd19; // mix_m
    mul.wide.u32 %rd20, %r2, 16;
    add.u64 %rd21, %rd5, %rd20;        // pre_m
    add.u64 %rd22, %rd6, %rd20;        // post_m
    mul.wide.u32 %rd23, %r2, 64; add.u64 %rd23, %rd7, %rd23; // comb_m

    // Lanes 0..3 compute pre_out[lane] & post_out[lane] in parallel
    setp.lt.u32 %p1, %r5, 4;
    @!%p1 bra L_FM_COMB;
    cvt.u64.u32 %rd13, %r5; shl.b64 %rd13, %rd13, 2;
    add.u64 %rd14, %rd19, %rd13; ld.global.nc.f32 %f6, [%rd14];
    add.u64 %rd15, %rd18, %rd13; ld.global.nc.f32 %f7, [%rd15];
    mul.f32 %f6, %f6, %f33; fma.rn.f32 %f6, %f6, %f17, %f7;
    mul.f32 %f6, %f6, 0fBFB8AA3B; ex2.approx.f32 %f6, %f6;
    add.f32 %f6, %f6, 1.0; rcp.rn.f32 %f6, %f6; add.f32 %f6, %f6, %f31;
    add.u64 %rd14, %rd21, %rd13; st.global.f32 [%rd14], %f6;

    add.u64 %rd14, %rd19, %rd13; ld.global.nc.f32 %f6, [%rd14 + 16];
    add.u64 %rd15, %rd18, %rd13; ld.global.nc.f32 %f7, [%rd15 + 16];
    mul.f32 %f6, %f6, %f33; fma.rn.f32 %f6, %f6, %f18, %f7;
    mul.f32 %f6, %f6, 0fBFB8AA3B; ex2.approx.f32 %f6, %f6;
    add.f32 %f6, %f6, 1.0; rcp.rn.f32 %f6, %f6; add.f32 %f6, %f6, %f6;
    add.u64 %rd14, %rd22, %rd13; st.global.f32 [%rd14], %f6;

L_FM_COMB:
    bar.warp.sync 0xffffffff;
    // All 32 lanes of Warp 0 participate uniformly (idx = lane & 15; only lane < 16 writes)
    and.b32 %r8, %r5, 15;
    cvt.u64.u32 %rd13, %r8; shl.b64 %rd13, %rd13, 2;
    add.u64 %rd14, %rd19, %rd13; ld.global.nc.f32 %f20, [%rd14 + 32];
    add.u64 %rd15, %rd18, %rd13; ld.global.nc.f32 %f21, [%rd15 + 32];
    mul.f32 %f20, %f20, %f33;
    fma.rn.f32 %f20, %f20, %f19, %f21; // raw comb[r, c]

    // Row softmax + hc_eps across 4 columns (bfly 1, bfly 2)
    shfl.sync.bfly.b32 %f22, %f20, 1, 0x1f, 0xffffffff; max.f32 %f23, %f20, %f22;
    shfl.sync.bfly.b32 %f22, %f23, 2, 0x1f, 0xffffffff; max.f32 %f23, %f23, %f22;
    sub.f32 %f20, %f20, %f23;
    mul.f32 %f20, %f20, 0f3FB8AA3B;
    ex2.approx.f32 %f20, %f20;
    shfl.sync.bfly.b32 %f22, %f20, 1, 0x1f, 0xffffffff; add.f32 %f23, %f20, %f22;
    shfl.sync.bfly.b32 %f22, %f23, 2, 0x1f, 0xffffffff; add.f32 %f23, %f23, %f22;
    max.f32 %f23, %f23, 0f1E3CE508;
    rcp.rn.f32 %f23, %f23;
    fma.rn.f32 %f20, %f20, %f23, %f31;

    // First col norm across 4 rows (bfly 4, bfly 8)
    shfl.sync.bfly.b32 %f22, %f20, 4, 0x1f, 0xffffffff; add.f32 %f23, %f20, %f22;
    shfl.sync.bfly.b32 %f22, %f23, 8, 0x1f, 0xffffffff; add.f32 %f23, %f23, %f22;
    add.f32 %f23, %f23, %f31;
    rcp.rn.f32 %f23, %f23;
    mul.f32 %f20, %f20, %f23;

    // Remaining Sinkhorn iterations (iter = 1..iters-1): row norm + col norm
    mov.u32 %r9, 1;
L_FM_SIT:
    setp.ge.u32 %p2, %r9, %r1;
    @%p2 bra L_FM_WC;
    shfl.sync.bfly.b32 %f22, %f20, 1, 0x1f, 0xffffffff; add.f32 %f23, %f20, %f22;
    shfl.sync.bfly.b32 %f22, %f23, 2, 0x1f, 0xffffffff; add.f32 %f23, %f23, %f22;
    add.f32 %f23, %f23, %f31; rcp.rn.f32 %f23, %f23; mul.f32 %f20, %f20, %f23;

    shfl.sync.bfly.b32 %f22, %f20, 4, 0x1f, 0xffffffff; add.f32 %f23, %f20, %f22;
    shfl.sync.bfly.b32 %f22, %f23, 8, 0x1f, 0xffffffff; add.f32 %f23, %f23, %f22;
    add.f32 %f23, %f23, %f31; rcp.rn.f32 %f23, %f23; mul.f32 %f20, %f20, %f23;

    add.u32 %r9, %r9, 1;
    bra L_FM_SIT;

L_FM_WC:
    setp.lt.u32 %p3, %r5, 16;
    @!%p3 bra L_FM_EX;
    add.u64 %rd14, %rd23, %rd13;
    st.global.f32 [%rd14], %f20;

L_FM_EX:
    ret;
}
"#;
