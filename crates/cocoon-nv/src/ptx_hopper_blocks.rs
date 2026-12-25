//! Isolated Hopper SM90a Block-Library WGMMA Kernels (`ptx_hopper_blocks`).
//!
//! Generalized batch-invariant Hopper SM90a kernels shared across W1 model blocks
//! (`blocks::dense` and `blocks::moe`): small-N BF16 WGMMA, 2-WG fused FP8-b128
//! SwiGLU+quant, and compact-tiled NVFP4/MXFP8 BF16 WGMMA MoE.
//!
//! Kept in its own isolated module so all existing PTX module SHA-256 hashes
//! remain byte-identical. Explicit `.rn` rounding on every FP32 arithmetic op.

pub const HOPPER_BLOCKS_PTX: &str = r#"
.version 8.0
.target sm_90a
.address_size 64

.extern .shared .align 1024 .b8 s_dyn[];

// 1. q_blocks_bf16_smalln_wgmma_64x64
//    Generalized Hopper SM90a BF16 WGMMA for 1 <= N <= 64, K % 64 == 0, any M >= 1.
//    Grid: (ceil(M/64), 1 or 2, 1), Block: (128, 1, 1). 100% row-independent.
.visible .entry q_blocks_bf16_smalln_wgmma_64x64(
    .param .u64 p_x, .param .u64 p_wa, .param .u64 p_oa,
    .param .u64 p_wb, .param .u64 p_ob,
    .param .u32 p_M, .param .u32 p_N, .param .u32 p_K
) {
    .shared .align 1024 .b8 s_x[16384];
    .shared .align 1024 .b8 s_w[16384];
    .reg .pred %p<14>, %pw<4>;
    .reg .u32 %r<38>;
    .reg .u64 %rd<22>, %rd_x0, %rd_x1, %rd_x2, %rd_x3, %rd_w0, %rd_w1, %rd_w2, %rd_w3;
    .reg .u64 %rd_da0, %rd_da1, %rd_db0, %rd_db1, %rd_da, %rd_db, %rd_ta, %rd_tb;
    .reg .u64 %rd_sx0, %rd_sx1, %rd_sw0, %rd_sw1, %rd_o0, %rd_o1, %rd_kbb, %rd_kfx;
    .reg .f32 %fa<32>, %fx<8>;
    .reg .b32 %hb<4>;
    ld.param.u64 %rd0, [p_x];
    ld.param.u32 %r10, [p_M]; ld.param.u32 %r11, [p_N]; ld.param.u32 %r12, [p_K];
    mov.u32 %r1, %ctaid.y; setp.eq.u32 %p9, %r1, 0;
    ld.param.u64 %rd1, [p_wa]; ld.param.u64 %rd2, [p_oa];
    ld.param.u64 %rd3, [p_wb]; ld.param.u64 %rd4, [p_ob];
    selp.u64 %rd1, %rd1, %rd3, %p9; selp.u64 %rd2, %rd2, %rd4, %p9;
    mov.u32 %r0, %tid.x; shr.u32 %r2, %r0, 5; and.b32 %r3, %r0, 31;
    shr.u32 %r4, %r3, 2; and.b32 %r5, %r3, 3;
    mov.u32 %r7, %ctaid.x; shl.b32 %r7, %r7, 6;
    shr.u32 %r15, %r12, 6; sub.u32 %r31, %r10, 1; sub.u32 %r34, %r11, 1;
    and.b32 %r16, %r0, 7; shr.u32 %r17, %r0, 3;
    and.b32 %r18, %r17, 7; xor.b32 %r18, %r16, %r18;
    shl.b32 %r19, %r17, 7; shl.b32 %r18, %r18, 4; add.u32 %r19, %r19, %r18;
    shl.b32 %r20, %r16, 4; cvt.u64.u32 %rd6, %r20;
    shl.b32 %r27, %r16, 5; cvt.u64.u32 %rd7, %r27;
    add.u32 %r21, %r7, %r17; add.u32 %r21, %r21, 0; min.u32 %r21, %r21, %r31; mul.wide.u32 %rd_x0, %r21, %r12; shl.b64 %rd_x0, %rd_x0, 2; add.u64 %rd_x0, %rd_x0, %rd7; add.u64 %rd_x0, %rd0, %rd_x0;
    add.u32 %r21, %r7, %r17; add.u32 %r21, %r21, 16; min.u32 %r21, %r21, %r31; mul.wide.u32 %rd_x1, %r21, %r12; shl.b64 %rd_x1, %rd_x1, 2; add.u64 %rd_x1, %rd_x1, %rd7; add.u64 %rd_x1, %rd0, %rd_x1;
    add.u32 %r21, %r7, %r17; add.u32 %r21, %r21, 32; min.u32 %r21, %r21, %r31; mul.wide.u32 %rd_x2, %r21, %r12; shl.b64 %rd_x2, %rd_x2, 2; add.u64 %rd_x2, %rd_x2, %rd7; add.u64 %rd_x2, %rd0, %rd_x2;
    add.u32 %r21, %r7, %r17; add.u32 %r21, %r21, 48; min.u32 %r21, %r21, %r31; mul.wide.u32 %rd_x3, %r21, %r12; shl.b64 %rd_x3, %rd_x3, 2; add.u64 %rd_x3, %rd_x3, %rd7; add.u64 %rd_x3, %rd0, %rd_x3;
    add.u32 %r21, %r17, 0; setp.lt.u32 %pw0, %r21, %r11; min.u32 %r21, %r21, %r34; mul.wide.u32 %rd_w0, %r21, %r12; shl.b64 %rd_w0, %rd_w0, 1; add.u64 %rd_w0, %rd_w0, %rd6; add.u64 %rd_w0, %rd1, %rd_w0;
    add.u32 %r21, %r17, 16; setp.lt.u32 %pw1, %r21, %r11; min.u32 %r21, %r21, %r34; mul.wide.u32 %rd_w1, %r21, %r12; shl.b64 %rd_w1, %rd_w1, 1; add.u64 %rd_w1, %rd_w1, %rd6; add.u64 %rd_w1, %rd1, %rd_w1;
    add.u32 %r21, %r17, 32; setp.lt.u32 %pw2, %r21, %r11; min.u32 %r21, %r21, %r34; mul.wide.u32 %rd_w2, %r21, %r12; shl.b64 %rd_w2, %rd_w2, 1; add.u64 %rd_w2, %rd_w2, %rd6; add.u64 %rd_w2, %rd1, %rd_w2;
    add.u32 %r21, %r17, 48; setp.lt.u32 %pw3, %r21, %r11; min.u32 %r21, %r21, %r34; mul.wide.u32 %rd_w3, %r21, %r12; shl.b64 %rd_w3, %rd_w3, 1; add.u64 %rd_w3, %rd_w3, %rd6; add.u64 %rd_w3, %rd1, %rd_w3;
    shl.b32 %r23, %r2, 4; add.u32 %r23, %r23, %r4; add.u32 %r23, %r7, %r23; add.u32 %r24, %r23, 8;
    setp.lt.u32 %p0, %r23, %r10; setp.lt.u32 %p1, %r24, %r10;
    min.u32 %r32, %r23, %r31; min.u32 %r33, %r24, %r31;
    shl.b32 %r26, %r5, 1;
    mul.wide.u32 %rd_o0, %r32, %r11; shl.b64 %rd_o0, %rd_o0, 2; add.u64 %rd_o0, %rd2, %rd_o0;
    mul.wide.u32 %rd_o1, %r33, %r11; shl.b64 %rd_o1, %rd_o1, 2; add.u64 %rd_o1, %rd2, %rd_o1;
    mov.u64 %rd9, s_x; cvt.u64.u32 %rd10, %r19; add.u64 %rd_sx0, %rd9, %rd10; add.u64 %rd_sx1, %rd_sx0, 8192;
    and.b64 %rd_da0, %rd9, 0x3FFFF; shr.b64 %rd_da0, %rd_da0, 4; or.b64 %rd_da0, %rd_da0, 0x4000004000010000; add.u64 %rd_da1, %rd_da0, 512;
    mov.u64 %rd9, s_w; add.u64 %rd_sw0, %rd9, %rd10; add.u64 %rd_sw1, %rd_sw0, 8192;
    and.b64 %rd_db0, %rd9, 0x3FFFF; shr.b64 %rd_db0, %rd_db0, 4; or.b64 %rd_db0, %rd_db0, 0x4000004000010000; add.u64 %rd_db1, %rd_db0, 512;
    mov.f32 %fa0, 0.0; mov.f32 %fa1, 0.0; mov.f32 %fa2, 0.0; mov.f32 %fa3, 0.0;
    mov.f32 %fa4, 0.0; mov.f32 %fa5, 0.0; mov.f32 %fa6, 0.0; mov.f32 %fa7, 0.0;
    mov.f32 %fa8, 0.0; mov.f32 %fa9, 0.0; mov.f32 %fa10, 0.0; mov.f32 %fa11, 0.0;
    mov.f32 %fa12, 0.0; mov.f32 %fa13, 0.0; mov.f32 %fa14, 0.0; mov.f32 %fa15, 0.0;
    mov.f32 %fa16, 0.0; mov.f32 %fa17, 0.0; mov.f32 %fa18, 0.0; mov.f32 %fa19, 0.0;
    mov.f32 %fa20, 0.0; mov.f32 %fa21, 0.0; mov.f32 %fa22, 0.0; mov.f32 %fa23, 0.0;
    mov.f32 %fa24, 0.0; mov.f32 %fa25, 0.0; mov.f32 %fa26, 0.0; mov.f32 %fa27, 0.0;
    mov.f32 %fa28, 0.0; mov.f32 %fa29, 0.0; mov.f32 %fa30, 0.0; mov.f32 %fa31, 0.0;
    mov.u64 %rd_kbb, 0; mov.u64 %rd_kfx, 0;
    mov.b32 %hb0, 0; mov.b32 %hb1, 0; mov.b32 %hb2, 0; mov.b32 %hb3, 0;
    add.u64 %rd18, %rd_w0, %rd_kbb; @%pw0 ld.global.nc.v4.b32 {%hb0, %hb1, %hb2, %hb3}, [%rd18];
    st.shared.v4.b32 [%rd_sw0 + 0], {%hb0, %hb1, %hb2, %hb3};
    mov.b32 %hb0, 0; mov.b32 %hb1, 0; mov.b32 %hb2, 0; mov.b32 %hb3, 0;
    add.u64 %rd18, %rd_w1, %rd_kbb; @%pw1 ld.global.nc.v4.b32 {%hb0, %hb1, %hb2, %hb3}, [%rd18];
    st.shared.v4.b32 [%rd_sw0 + 2048], {%hb0, %hb1, %hb2, %hb3};
    mov.b32 %hb0, 0; mov.b32 %hb1, 0; mov.b32 %hb2, 0; mov.b32 %hb3, 0;
    add.u64 %rd18, %rd_w2, %rd_kbb; @%pw2 ld.global.nc.v4.b32 {%hb0, %hb1, %hb2, %hb3}, [%rd18];
    st.shared.v4.b32 [%rd_sw0 + 4096], {%hb0, %hb1, %hb2, %hb3};
    mov.b32 %hb0, 0; mov.b32 %hb1, 0; mov.b32 %hb2, 0; mov.b32 %hb3, 0;
    add.u64 %rd18, %rd_w3, %rd_kbb; @%pw3 ld.global.nc.v4.b32 {%hb0, %hb1, %hb2, %hb3}, [%rd18];
    st.shared.v4.b32 [%rd_sw0 + 6144], {%hb0, %hb1, %hb2, %hb3};
    add.u64 %rd18, %rd_x0, %rd_kfx; ld.global.nc.v4.f32 {%fx0, %fx1, %fx2, %fx3}, [%rd18 + 0]; ld.global.nc.v4.f32 {%fx4, %fx5, %fx6, %fx7}, [%rd18 + 16];
    cvt.rn.bf16x2.f32 %hb0, %fx1, %fx0; cvt.rn.bf16x2.f32 %hb1, %fx3, %fx2; cvt.rn.bf16x2.f32 %hb2, %fx5, %fx4; cvt.rn.bf16x2.f32 %hb3, %fx7, %fx6;
    st.shared.v4.b32 [%rd_sx0 + 0], {%hb0, %hb1, %hb2, %hb3};
    add.u64 %rd18, %rd_x1, %rd_kfx; ld.global.nc.v4.f32 {%fx0, %fx1, %fx2, %fx3}, [%rd18 + 0]; ld.global.nc.v4.f32 {%fx4, %fx5, %fx6, %fx7}, [%rd18 + 16];
    cvt.rn.bf16x2.f32 %hb0, %fx1, %fx0; cvt.rn.bf16x2.f32 %hb1, %fx3, %fx2; cvt.rn.bf16x2.f32 %hb2, %fx5, %fx4; cvt.rn.bf16x2.f32 %hb3, %fx7, %fx6;
    st.shared.v4.b32 [%rd_sx0 + 2048], {%hb0, %hb1, %hb2, %hb3};
    add.u64 %rd18, %rd_x2, %rd_kfx; ld.global.nc.v4.f32 {%fx0, %fx1, %fx2, %fx3}, [%rd18 + 0]; ld.global.nc.v4.f32 {%fx4, %fx5, %fx6, %fx7}, [%rd18 + 16];
    cvt.rn.bf16x2.f32 %hb0, %fx1, %fx0; cvt.rn.bf16x2.f32 %hb1, %fx3, %fx2; cvt.rn.bf16x2.f32 %hb2, %fx5, %fx4; cvt.rn.bf16x2.f32 %hb3, %fx7, %fx6;
    st.shared.v4.b32 [%rd_sx0 + 4096], {%hb0, %hb1, %hb2, %hb3};
    add.u64 %rd18, %rd_x3, %rd_kfx; ld.global.nc.v4.f32 {%fx0, %fx1, %fx2, %fx3}, [%rd18 + 0]; ld.global.nc.v4.f32 {%fx4, %fx5, %fx6, %fx7}, [%rd18 + 16];
    cvt.rn.bf16x2.f32 %hb0, %fx1, %fx0; cvt.rn.bf16x2.f32 %hb1, %fx3, %fx2; cvt.rn.bf16x2.f32 %hb2, %fx5, %fx4; cvt.rn.bf16x2.f32 %hb3, %fx7, %fx6;
    st.shared.v4.b32 [%rd_sx0 + 6144], {%hb0, %hb1, %hb2, %hb3};
    bar.sync 0; fence.proxy.async.shared::cta;
    mov.u32 %r28, 0;
L_BSN_KB:
    and.b32 %r29, %r28, 1; setp.eq.u32 %p6, %r29, 0;
    selp.u64 %rd_da, %rd_da0, %rd_da1, %p6; selp.u64 %rd_db, %rd_db0, %rd_db1, %p6;
    wgmma.fence.sync.aligned;
    wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%fa0,%fa1,%fa2,%fa3,%fa4,%fa5,%fa6,%fa7,%fa8,%fa9,%fa10,%fa11,%fa12,%fa13,%fa14,%fa15,%fa16,%fa17,%fa18,%fa19,%fa20,%fa21,%fa22,%fa23,%fa24,%fa25,%fa26,%fa27,%fa28,%fa29,%fa30,%fa31}, %rd_da, %rd_db, 1, 1, 1, 0, 0;
    add.u64 %rd_ta, %rd_da, 2; add.u64 %rd_tb, %rd_db, 2;
    wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%fa0,%fa1,%fa2,%fa3,%fa4,%fa5,%fa6,%fa7,%fa8,%fa9,%fa10,%fa11,%fa12,%fa13,%fa14,%fa15,%fa16,%fa17,%fa18,%fa19,%fa20,%fa21,%fa22,%fa23,%fa24,%fa25,%fa26,%fa27,%fa28,%fa29,%fa30,%fa31}, %rd_ta, %rd_tb, 1, 1, 1, 0, 0;
    add.u64 %rd_ta, %rd_da, 4; add.u64 %rd_tb, %rd_db, 4;
    wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%fa0,%fa1,%fa2,%fa3,%fa4,%fa5,%fa6,%fa7,%fa8,%fa9,%fa10,%fa11,%fa12,%fa13,%fa14,%fa15,%fa16,%fa17,%fa18,%fa19,%fa20,%fa21,%fa22,%fa23,%fa24,%fa25,%fa26,%fa27,%fa28,%fa29,%fa30,%fa31}, %rd_ta, %rd_tb, 1, 1, 1, 0, 0;
    add.u64 %rd_ta, %rd_da, 6; add.u64 %rd_tb, %rd_db, 6;
    wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%fa0,%fa1,%fa2,%fa3,%fa4,%fa5,%fa6,%fa7,%fa8,%fa9,%fa10,%fa11,%fa12,%fa13,%fa14,%fa15,%fa16,%fa17,%fa18,%fa19,%fa20,%fa21,%fa22,%fa23,%fa24,%fa25,%fa26,%fa27,%fa28,%fa29,%fa30,%fa31}, %rd_ta, %rd_tb, 1, 1, 1, 0, 0;
    wgmma.commit_group.sync.aligned;
    add.u32 %r30, %r28, 1; setp.lt.u32 %p7, %r30, %r15; @!%p7 bra L_BSN_WAIT;
    selp.u64 %rd20, %rd_sx1, %rd_sx0, %p6; selp.u64 %rd21, %rd_sw1, %rd_sw0, %p6;
    add.u64 %rd_kbb, %rd_kbb, 128; add.u64 %rd_kfx, %rd_kfx, 256;
    mov.b32 %hb0, 0; mov.b32 %hb1, 0; mov.b32 %hb2, 0; mov.b32 %hb3, 0;
    add.u64 %rd18, %rd_w0, %rd_kbb; @%pw0 ld.global.nc.v4.b32 {%hb0, %hb1, %hb2, %hb3}, [%rd18];
    st.shared.v4.b32 [%rd21 + 0], {%hb0, %hb1, %hb2, %hb3};
    mov.b32 %hb0, 0; mov.b32 %hb1, 0; mov.b32 %hb2, 0; mov.b32 %hb3, 0;
    add.u64 %rd18, %rd_w1, %rd_kbb; @%pw1 ld.global.nc.v4.b32 {%hb0, %hb1, %hb2, %hb3}, [%rd18];
    st.shared.v4.b32 [%rd21 + 2048], {%hb0, %hb1, %hb2, %hb3};
    mov.b32 %hb0, 0; mov.b32 %hb1, 0; mov.b32 %hb2, 0; mov.b32 %hb3, 0;
    add.u64 %rd18, %rd_w2, %rd_kbb; @%pw2 ld.global.nc.v4.b32 {%hb0, %hb1, %hb2, %hb3}, [%rd18];
    st.shared.v4.b32 [%rd21 + 4096], {%hb0, %hb1, %hb2, %hb3};
    mov.b32 %hb0, 0; mov.b32 %hb1, 0; mov.b32 %hb2, 0; mov.b32 %hb3, 0;
    add.u64 %rd18, %rd_w3, %rd_kbb; @%pw3 ld.global.nc.v4.b32 {%hb0, %hb1, %hb2, %hb3}, [%rd18];
    st.shared.v4.b32 [%rd21 + 6144], {%hb0, %hb1, %hb2, %hb3};
    add.u64 %rd18, %rd_x0, %rd_kfx; ld.global.nc.v4.f32 {%fx0, %fx1, %fx2, %fx3}, [%rd18 + 0]; ld.global.nc.v4.f32 {%fx4, %fx5, %fx6, %fx7}, [%rd18 + 16];
    cvt.rn.bf16x2.f32 %hb0, %fx1, %fx0; cvt.rn.bf16x2.f32 %hb1, %fx3, %fx2; cvt.rn.bf16x2.f32 %hb2, %fx5, %fx4; cvt.rn.bf16x2.f32 %hb3, %fx7, %fx6;
    st.shared.v4.b32 [%rd20 + 0], {%hb0, %hb1, %hb2, %hb3};
    add.u64 %rd18, %rd_x1, %rd_kfx; ld.global.nc.v4.f32 {%fx0, %fx1, %fx2, %fx3}, [%rd18 + 0]; ld.global.nc.v4.f32 {%fx4, %fx5, %fx6, %fx7}, [%rd18 + 16];
    cvt.rn.bf16x2.f32 %hb0, %fx1, %fx0; cvt.rn.bf16x2.f32 %hb1, %fx3, %fx2; cvt.rn.bf16x2.f32 %hb2, %fx5, %fx4; cvt.rn.bf16x2.f32 %hb3, %fx7, %fx6;
    st.shared.v4.b32 [%rd20 + 2048], {%hb0, %hb1, %hb2, %hb3};
    add.u64 %rd18, %rd_x2, %rd_kfx; ld.global.nc.v4.f32 {%fx0, %fx1, %fx2, %fx3}, [%rd18 + 0]; ld.global.nc.v4.f32 {%fx4, %fx5, %fx6, %fx7}, [%rd18 + 16];
    cvt.rn.bf16x2.f32 %hb0, %fx1, %fx0; cvt.rn.bf16x2.f32 %hb1, %fx3, %fx2; cvt.rn.bf16x2.f32 %hb2, %fx5, %fx4; cvt.rn.bf16x2.f32 %hb3, %fx7, %fx6;
    st.shared.v4.b32 [%rd20 + 4096], {%hb0, %hb1, %hb2, %hb3};
    add.u64 %rd18, %rd_x3, %rd_kfx; ld.global.nc.v4.f32 {%fx0, %fx1, %fx2, %fx3}, [%rd18 + 0]; ld.global.nc.v4.f32 {%fx4, %fx5, %fx6, %fx7}, [%rd18 + 16];
    cvt.rn.bf16x2.f32 %hb0, %fx1, %fx0; cvt.rn.bf16x2.f32 %hb1, %fx3, %fx2; cvt.rn.bf16x2.f32 %hb2, %fx5, %fx4; cvt.rn.bf16x2.f32 %hb3, %fx7, %fx6;
    st.shared.v4.b32 [%rd20 + 6144], {%hb0, %hb1, %hb2, %hb3};
L_BSN_WAIT:
    wgmma.wait_group.sync.aligned 0;
    add.u32 %r28, %r28, 1; setp.lt.u32 %p2, %r28, %r15; @!%p2 bra L_BSN_ST;
    bar.sync 0; fence.proxy.async.shared::cta; bra L_BSN_KB;
L_BSN_ST:
    add.u32 %r35, %r26, 0; setp.lt.u32 %p10, %r35, %r11; add.u32 %r36, %r35, 1; setp.lt.u32 %p11, %r36, %r11;
    cvt.u64.u32 %rd18, %r35; shl.b64 %rd18, %rd18, 2;
    and.pred %p12, %p0, %p10; add.u64 %rd19, %rd_o0, %rd18; @%p12 st.global.f32 [%rd19], %fa0;
    and.pred %p13, %p0, %p11; @%p13 st.global.f32 [%rd19 + 4], %fa1;
    and.pred %p12, %p1, %p10; add.u64 %rd19, %rd_o1, %rd18; @%p12 st.global.f32 [%rd19], %fa2;
    and.pred %p13, %p1, %p11; @%p13 st.global.f32 [%rd19 + 4], %fa3;
    add.u32 %r35, %r26, 8; setp.lt.u32 %p10, %r35, %r11; add.u32 %r36, %r35, 1; setp.lt.u32 %p11, %r36, %r11;
    cvt.u64.u32 %rd18, %r35; shl.b64 %rd18, %rd18, 2;
    and.pred %p12, %p0, %p10; add.u64 %rd19, %rd_o0, %rd18; @%p12 st.global.f32 [%rd19], %fa4;
    and.pred %p13, %p0, %p11; @%p13 st.global.f32 [%rd19 + 4], %fa5;
    and.pred %p12, %p1, %p10; add.u64 %rd19, %rd_o1, %rd18; @%p12 st.global.f32 [%rd19], %fa6;
    and.pred %p13, %p1, %p11; @%p13 st.global.f32 [%rd19 + 4], %fa7;
    add.u32 %r35, %r26, 16; setp.lt.u32 %p10, %r35, %r11; add.u32 %r36, %r35, 1; setp.lt.u32 %p11, %r36, %r11;
    cvt.u64.u32 %rd18, %r35; shl.b64 %rd18, %rd18, 2;
    and.pred %p12, %p0, %p10; add.u64 %rd19, %rd_o0, %rd18; @%p12 st.global.f32 [%rd19], %fa8;
    and.pred %p13, %p0, %p11; @%p13 st.global.f32 [%rd19 + 4], %fa9;
    and.pred %p12, %p1, %p10; add.u64 %rd19, %rd_o1, %rd18; @%p12 st.global.f32 [%rd19], %fa10;
    and.pred %p13, %p1, %p11; @%p13 st.global.f32 [%rd19 + 4], %fa11;
    add.u32 %r35, %r26, 24; setp.lt.u32 %p10, %r35, %r11; add.u32 %r36, %r35, 1; setp.lt.u32 %p11, %r36, %r11;
    cvt.u64.u32 %rd18, %r35; shl.b64 %rd18, %rd18, 2;
    and.pred %p12, %p0, %p10; add.u64 %rd19, %rd_o0, %rd18; @%p12 st.global.f32 [%rd19], %fa12;
    and.pred %p13, %p0, %p11; @%p13 st.global.f32 [%rd19 + 4], %fa13;
    and.pred %p12, %p1, %p10; add.u64 %rd19, %rd_o1, %rd18; @%p12 st.global.f32 [%rd19], %fa14;
    and.pred %p13, %p1, %p11; @%p13 st.global.f32 [%rd19 + 4], %fa15;
    add.u32 %r35, %r26, 32; setp.lt.u32 %p10, %r35, %r11; add.u32 %r36, %r35, 1; setp.lt.u32 %p11, %r36, %r11;
    cvt.u64.u32 %rd18, %r35; shl.b64 %rd18, %rd18, 2;
    and.pred %p12, %p0, %p10; add.u64 %rd19, %rd_o0, %rd18; @%p12 st.global.f32 [%rd19], %fa16;
    and.pred %p13, %p0, %p11; @%p13 st.global.f32 [%rd19 + 4], %fa17;
    and.pred %p12, %p1, %p10; add.u64 %rd19, %rd_o1, %rd18; @%p12 st.global.f32 [%rd19], %fa18;
    and.pred %p13, %p1, %p11; @%p13 st.global.f32 [%rd19 + 4], %fa19;
    add.u32 %r35, %r26, 40; setp.lt.u32 %p10, %r35, %r11; add.u32 %r36, %r35, 1; setp.lt.u32 %p11, %r36, %r11;
    cvt.u64.u32 %rd18, %r35; shl.b64 %rd18, %rd18, 2;
    and.pred %p12, %p0, %p10; add.u64 %rd19, %rd_o0, %rd18; @%p12 st.global.f32 [%rd19], %fa20;
    and.pred %p13, %p0, %p11; @%p13 st.global.f32 [%rd19 + 4], %fa21;
    and.pred %p12, %p1, %p10; add.u64 %rd19, %rd_o1, %rd18; @%p12 st.global.f32 [%rd19], %fa22;
    and.pred %p13, %p1, %p11; @%p13 st.global.f32 [%rd19 + 4], %fa23;
    add.u32 %r35, %r26, 48; setp.lt.u32 %p10, %r35, %r11; add.u32 %r36, %r35, 1; setp.lt.u32 %p11, %r36, %r11;
    cvt.u64.u32 %rd18, %r35; shl.b64 %rd18, %rd18, 2;
    and.pred %p12, %p0, %p10; add.u64 %rd19, %rd_o0, %rd18; @%p12 st.global.f32 [%rd19], %fa24;
    and.pred %p13, %p0, %p11; @%p13 st.global.f32 [%rd19 + 4], %fa25;
    and.pred %p12, %p1, %p10; add.u64 %rd19, %rd_o1, %rd18; @%p12 st.global.f32 [%rd19], %fa26;
    and.pred %p13, %p1, %p11; @%p13 st.global.f32 [%rd19 + 4], %fa27;
    add.u32 %r35, %r26, 56; setp.lt.u32 %p10, %r35, %r11; add.u32 %r36, %r35, 1; setp.lt.u32 %p11, %r36, %r11;
    cvt.u64.u32 %rd18, %r35; shl.b64 %rd18, %rd18, 2;
    and.pred %p12, %p0, %p10; add.u64 %rd19, %rd_o0, %rd18; @%p12 st.global.f32 [%rd19], %fa28;
    and.pred %p13, %p0, %p11; @%p13 st.global.f32 [%rd19 + 4], %fa29;
    and.pred %p12, %p1, %p10; add.u64 %rd19, %rd_o1, %rd18; @%p12 st.global.f32 [%rd19], %fa30;
    and.pred %p13, %p1, %p11; @%p13 st.global.f32 [%rd19 + 4], %fa31;
    ret;
}

// 2. q_blocks_fp8_swiglu_gu_wgmma_128
//    2-WG Fused FP8-b128 Gate+Up+SiLU+FP8-b128 Quant (BM=64, BN=128, BK=128).
//    WG0 computes cols 0..63 (gate+up), WG1 computes cols 64..127 (gate+up);
//    2-stage 80 KiB dyn SMEM -> 2 CTAs/SM (136 CTAs in 1 wave on H200!).
.visible .entry q_blocks_fp8_swiglu_gu_wgmma_128(
    .param .u64 p_xq, .param .u64 p_xs,
    .param .u64 p_wg, .param .u64 p_gs,
    .param .u64 p_wu, .param .u64 p_us,
    .param .u64 p_oq, .param .u64 p_os,
    .param .u32 p_M, .param .u32 p_I, .param .u32 p_K
)
.maxntid 256, 1, 1
.minnctapersm 2
{
    .reg .pred %p<14>;
    .reg .u32 %r<44>;
    .reg .u64 %rd<26>, %rd_x0, %rd_x1, %rd_wg0, %rd_wu0, %rd_ws16;
    .reg .u64 %rd_da0, %rd_dg0, %rd_du0, %rd_da, %rd_db, %rd_ta, %rd_tb;
    .reg .u64 %rd_sx0, %rd_swg0, %rd_swu0;
    .reg .u64 %rd_xs0, %rd_xs1, %rd_gs, %rd_us, %rd_kbb, %rd_st0, %rd_st1;
    .reg .f32 %fg<32>, %fu<32>, %ft<32>, %fxs0, %fxs1, %fgs, %fus, %fsc0, %fsc1, %fmx0, %fmx1, %fs0, %fs1, %f0, %f1;
    .reg .b16 %he0, %he1;
    ld.param.u64 %rd0, [p_xq]; ld.param.u64 %rd1, [p_xs];
    ld.param.u64 %rd2, [p_wg]; ld.param.u64 %rd3, [p_gs];
    ld.param.u64 %rd4, [p_wu]; ld.param.u64 %rd5, [p_us];
    ld.param.u64 %rd6, [p_oq]; ld.param.u64 %rd7, [p_os];
    ld.param.u32 %r10, [p_M]; ld.param.u32 %r11, [p_I]; ld.param.u32 %r12, [p_K];
    mov.u32 %r36, %tid.x; shr.u32 %r37, %r36, 7; and.b32 %r0, %r36, 127;
    shr.u32 %r2, %r0, 5; and.b32 %r3, %r0, 31; shr.u32 %r4, %r3, 2; and.b32 %r5, %r3, 3;
    mov.u32 %r6, %ctaid.x; shl.b32 %r6, %r6, 7;
    mov.u32 %r7, %ctaid.y; shl.b32 %r7, %r7, 6;
    shl.b32 %r39, %r37, 6; add.u32 %r8, %r6, %r39;
    shr.u32 %r15, %r12, 7; sub.u32 %r31, %r10, 1;
    and.b32 %r16, %r0, 7; shr.u32 %r17, %r0, 3;
    and.b32 %r18, %r17, 7; xor.b32 %r18, %r16, %r18;
    shl.b32 %r19, %r17, 7; shl.b32 %r18, %r18, 4; add.u32 %r19, %r19, %r18;
    shl.b32 %r20, %r16, 4; cvt.u64.u32 %rd8, %r20;
    shl.b32 %r40, %r37, 5;
    add.u32 %r21, %r7, %r40; add.u32 %r21, %r21, %r17; min.u32 %r21, %r21, %r31; mul.wide.u32 %rd_x0, %r21, %r12; add.u64 %rd_x0, %rd_x0, %rd8; add.u64 %rd_x0, %rd0, %rd_x0;
    add.u32 %r21, %r7, %r40; add.u32 %r21, %r21, %r17; add.u32 %r21, %r21, 16; min.u32 %r21, %r21, %r31; mul.wide.u32 %rd_x1, %r21, %r12; add.u64 %rd_x1, %rd_x1, %rd8; add.u64 %rd_x1, %rd0, %rd_x1;
    add.u32 %r22, %r8, %r17; mul.wide.u32 %rd9, %r22, %r12; add.u64 %rd9, %rd9, %rd8;
    add.u64 %rd_wg0, %rd2, %rd9; add.u64 %rd_wu0, %rd4, %rd9;
    cvt.u64.u32 %rd_ws16, %r12; shl.b64 %rd_ws16, %rd_ws16, 4;
    shl.b32 %r23, %r2, 4; add.u32 %r23, %r23, %r4; add.u32 %r23, %r7, %r23; add.u32 %r24, %r23, 8;
    setp.lt.u32 %p0, %r23, %r10; setp.lt.u32 %p1, %r24, %r10;
    min.u32 %r32, %r23, %r31; min.u32 %r33, %r24, %r31;
    mul.wide.u32 %rd_xs0, %r32, %r15; shl.b64 %rd_xs0, %rd_xs0, 2; add.u64 %rd_xs0, %rd1, %rd_xs0;
    mul.wide.u32 %rd_xs1, %r33, %r15; shl.b64 %rd_xs1, %rd_xs1, 2; add.u64 %rd_xs1, %rd1, %rd_xs1;
    shr.u32 %r25, %r6, 7; mul.wide.u32 %rd9, %r25, %r15; shl.b64 %rd9, %rd9, 2;
    add.u64 %rd_gs, %rd3, %rd9; add.u64 %rd_us, %rd5, %rd9;
    mov.u64 %rd10, s_dyn; cvt.u64.u32 %rd11, %r19;
    shl.b32 %r41, %r37, 12; cvt.u64.u32 %rd12, %r41;
    shl.b32 %r42, %r37, 13; cvt.u64.u32 %rd13, %r42;
    add.u64 %rd_sx0, %rd10, %rd12; add.u64 %rd_sx0, %rd_sx0, %rd11;
    and.b64 %rd_da0, %rd10, 0x3FFFF; shr.b64 %rd_da0, %rd_da0, 4; or.b64 %rd_da0, %rd_da0, 0x4000004000010000;
    add.u64 %rd14, %rd10, 8192; add.u64 %rd14, %rd14, %rd13; add.u64 %rd_swg0, %rd14, %rd11;
    and.b64 %rd_dg0, %rd14, 0x3FFFF; shr.b64 %rd_dg0, %rd_dg0, 4; or.b64 %rd_dg0, %rd_dg0, 0x4000004000010000;
    add.u64 %rd15, %rd10, 24576; add.u64 %rd15, %rd15, %rd13; add.u64 %rd_swu0, %rd15, %rd11;
    and.b64 %rd_du0, %rd15, 0x3FFFF; shr.b64 %rd_du0, %rd_du0, 4; or.b64 %rd_du0, %rd_du0, 0x4000004000010000;
    mov.f32 %fg0, 0.0; mov.f32 %fu0, 0.0; mov.f32 %fg1, 0.0; mov.f32 %fu1, 0.0; mov.f32 %fg2, 0.0; mov.f32 %fu2, 0.0; mov.f32 %fg3, 0.0; mov.f32 %fu3, 0.0;
    mov.f32 %fg4, 0.0; mov.f32 %fu4, 0.0; mov.f32 %fg5, 0.0; mov.f32 %fu5, 0.0; mov.f32 %fg6, 0.0; mov.f32 %fu6, 0.0; mov.f32 %fg7, 0.0; mov.f32 %fu7, 0.0;
    mov.f32 %fg8, 0.0; mov.f32 %fu8, 0.0; mov.f32 %fg9, 0.0; mov.f32 %fu9, 0.0; mov.f32 %fg10, 0.0; mov.f32 %fu10, 0.0; mov.f32 %fg11, 0.0; mov.f32 %fu11, 0.0;
    mov.f32 %fg12, 0.0; mov.f32 %fu12, 0.0; mov.f32 %fg13, 0.0; mov.f32 %fu13, 0.0; mov.f32 %fg14, 0.0; mov.f32 %fu14, 0.0; mov.f32 %fg15, 0.0; mov.f32 %fu15, 0.0;
    mov.f32 %fg16, 0.0; mov.f32 %fu16, 0.0; mov.f32 %fg17, 0.0; mov.f32 %fu17, 0.0; mov.f32 %fg18, 0.0; mov.f32 %fu18, 0.0; mov.f32 %fg19, 0.0; mov.f32 %fu19, 0.0;
    mov.f32 %fg20, 0.0; mov.f32 %fu20, 0.0; mov.f32 %fg21, 0.0; mov.f32 %fu21, 0.0; mov.f32 %fg22, 0.0; mov.f32 %fu22, 0.0; mov.f32 %fg23, 0.0; mov.f32 %fu23, 0.0;
    mov.f32 %fg24, 0.0; mov.f32 %fu24, 0.0; mov.f32 %fg25, 0.0; mov.f32 %fu25, 0.0; mov.f32 %fg26, 0.0; mov.f32 %fu26, 0.0; mov.f32 %fg27, 0.0; mov.f32 %fu27, 0.0;
    mov.f32 %fg28, 0.0; mov.f32 %fu28, 0.0; mov.f32 %fg29, 0.0; mov.f32 %fu29, 0.0; mov.f32 %fg30, 0.0; mov.f32 %fu30, 0.0; mov.f32 %fg31, 0.0; mov.f32 %fu31, 0.0;
    mov.u64 %rd_kbb, 0;
    add.u64 %rd18, %rd_x0, %rd_kbb; cp.async.cg.shared.global [%rd_sx0 +    0], [%rd18], 16;
    add.u64 %rd18, %rd_x1, %rd_kbb; cp.async.cg.shared.global [%rd_sx0 + 2048], [%rd18], 16;
    add.u64 %rd18, %rd_wg0, %rd_kbb; cp.async.cg.shared.global [%rd_swg0 +    0], [%rd18], 16;
    add.u64 %rd18, %rd18, %rd_ws16;  cp.async.cg.shared.global [%rd_swg0 + 2048], [%rd18], 16;
    add.u64 %rd18, %rd18, %rd_ws16;  cp.async.cg.shared.global [%rd_swg0 + 4096], [%rd18], 16;
    add.u64 %rd18, %rd18, %rd_ws16;  cp.async.cg.shared.global [%rd_swg0 + 6144], [%rd18], 16;
    add.u64 %rd18, %rd_wu0, %rd_kbb; cp.async.cg.shared.global [%rd_swu0 +    0], [%rd18], 16;
    add.u64 %rd18, %rd18, %rd_ws16;  cp.async.cg.shared.global [%rd_swu0 + 2048], [%rd18], 16;
    add.u64 %rd18, %rd18, %rd_ws16;  cp.async.cg.shared.global [%rd_swu0 + 4096], [%rd18], 16;
    add.u64 %rd18, %rd18, %rd_ws16;  cp.async.cg.shared.global [%rd_swu0 + 6144], [%rd18], 16;
    cp.async.commit_group; cp.async.wait_group 0; bar.sync 0; fence.proxy.async.shared::cta;
    mov.u32 %r28, 0;
L_BFSG_KB:
    and.b32 %r29, %r28, 1; setp.eq.u32 %p6, %r29, 0;
    selp.u64 %rd23, 0, 2560, %p6;
    add.u64 %rd_da, %rd_da0, %rd23;
    add.u64 %rd_db, %rd_dg0, %rd23;
    wgmma.fence.sync.aligned;
    wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 {%ft0,%ft1,%ft2,%ft3,%ft4,%ft5,%ft6,%ft7,%ft8,%ft9,%ft10,%ft11,%ft12,%ft13,%ft14,%ft15,%ft16,%ft17,%ft18,%ft19,%ft20,%ft21,%ft22,%ft23,%ft24,%ft25,%ft26,%ft27,%ft28,%ft29,%ft30,%ft31}, %rd_da, %rd_db, 0, 1, 1;
    add.u64 %rd_ta, %rd_da, 2; add.u64 %rd_tb, %rd_db, 2;
    wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 {%ft0,%ft1,%ft2,%ft3,%ft4,%ft5,%ft6,%ft7,%ft8,%ft9,%ft10,%ft11,%ft12,%ft13,%ft14,%ft15,%ft16,%ft17,%ft18,%ft19,%ft20,%ft21,%ft22,%ft23,%ft24,%ft25,%ft26,%ft27,%ft28,%ft29,%ft30,%ft31}, %rd_ta, %rd_tb, 1, 1, 1;
    add.u64 %rd_ta, %rd_da, 4; add.u64 %rd_tb, %rd_db, 4;
    wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 {%ft0,%ft1,%ft2,%ft3,%ft4,%ft5,%ft6,%ft7,%ft8,%ft9,%ft10,%ft11,%ft12,%ft13,%ft14,%ft15,%ft16,%ft17,%ft18,%ft19,%ft20,%ft21,%ft22,%ft23,%ft24,%ft25,%ft26,%ft27,%ft28,%ft29,%ft30,%ft31}, %rd_ta, %rd_tb, 1, 1, 1;
    add.u64 %rd_ta, %rd_da, 6; add.u64 %rd_tb, %rd_db, 6;
    wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 {%ft0,%ft1,%ft2,%ft3,%ft4,%ft5,%ft6,%ft7,%ft8,%ft9,%ft10,%ft11,%ft12,%ft13,%ft14,%ft15,%ft16,%ft17,%ft18,%ft19,%ft20,%ft21,%ft22,%ft23,%ft24,%ft25,%ft26,%ft27,%ft28,%ft29,%ft30,%ft31}, %rd_ta, %rd_tb, 1, 1, 1;
    wgmma.commit_group.sync.aligned;
    add.u32 %r30, %r28, 1; setp.lt.u32 %p7, %r30, %r15; @!%p7 bra L_BFSG_GW;
    selp.u64 %rd24, 40960, 0, %p6;
    add.u64 %rd20, %rd_sx0, %rd24; add.u64 %rd21, %rd_swg0, %rd24; add.u64 %rd22, %rd_swu0, %rd24;
    add.u64 %rd_kbb, %rd_kbb, 128;
    add.u64 %rd18, %rd_x0, %rd_kbb; cp.async.cg.shared.global [%rd20 +    0], [%rd18], 16;
    add.u64 %rd18, %rd_x1, %rd_kbb; cp.async.cg.shared.global [%rd20 + 2048], [%rd18], 16;
    add.u64 %rd18, %rd_wg0, %rd_kbb; cp.async.cg.shared.global [%rd21 +    0], [%rd18], 16;
    add.u64 %rd18, %rd18, %rd_ws16;  cp.async.cg.shared.global [%rd21 + 2048], [%rd18], 16;
    add.u64 %rd18, %rd18, %rd_ws16;  cp.async.cg.shared.global [%rd21 + 4096], [%rd18], 16;
    add.u64 %rd18, %rd18, %rd_ws16;  cp.async.cg.shared.global [%rd21 + 6144], [%rd18], 16;
    add.u64 %rd18, %rd_wu0, %rd_kbb; cp.async.cg.shared.global [%rd22 +    0], [%rd18], 16;
    add.u64 %rd18, %rd18, %rd_ws16;  cp.async.cg.shared.global [%rd22 + 2048], [%rd18], 16;
    add.u64 %rd18, %rd18, %rd_ws16;  cp.async.cg.shared.global [%rd22 + 4096], [%rd18], 16;
    add.u64 %rd18, %rd18, %rd_ws16;  cp.async.cg.shared.global [%rd22 + 6144], [%rd18], 16;
    cp.async.commit_group;
L_BFSG_GW:
    ld.global.nc.f32 %fgs, [%rd_gs]; add.u64 %rd_gs, %rd_gs, 4;
    ld.global.nc.f32 %fus, [%rd_us]; add.u64 %rd_us, %rd_us, 4;
    ld.global.f32 %fxs0, [%rd_xs0]; add.u64 %rd_xs0, %rd_xs0, 4;
    ld.global.f32 %fxs1, [%rd_xs1]; add.u64 %rd_xs1, %rd_xs1, 4;
    mul.rn.f32 %fsc0, %fxs0, %fgs; mul.rn.f32 %fsc1, %fxs1, %fgs;
    wgmma.wait_group.sync.aligned 0;
    fma.rn.f32 %fg0, %ft0, %fsc0, %fg0; fma.rn.f32 %fg1, %ft1, %fsc0, %fg1; fma.rn.f32 %fg2, %ft2, %fsc1, %fg2; fma.rn.f32 %fg3, %ft3, %fsc1, %fg3;
    fma.rn.f32 %fg4, %ft4, %fsc0, %fg4; fma.rn.f32 %fg5, %ft5, %fsc0, %fg5; fma.rn.f32 %fg6, %ft6, %fsc1, %fg6; fma.rn.f32 %fg7, %ft7, %fsc1, %fg7;
    fma.rn.f32 %fg8, %ft8, %fsc0, %fg8; fma.rn.f32 %fg9, %ft9, %fsc0, %fg9; fma.rn.f32 %fg10, %ft10, %fsc1, %fg10; fma.rn.f32 %fg11, %ft11, %fsc1, %fg11;
    fma.rn.f32 %fg12, %ft12, %fsc0, %fg12; fma.rn.f32 %fg13, %ft13, %fsc0, %fg13; fma.rn.f32 %fg14, %ft14, %fsc1, %fg14; fma.rn.f32 %fg15, %ft15, %fsc1, %fg15;
    fma.rn.f32 %fg16, %ft16, %fsc0, %fg16; fma.rn.f32 %fg17, %ft17, %fsc0, %fg17; fma.rn.f32 %fg18, %ft18, %fsc1, %fg18; fma.rn.f32 %fg19, %ft19, %fsc1, %fg19;
    fma.rn.f32 %fg20, %ft20, %fsc0, %fg20; fma.rn.f32 %fg21, %ft21, %fsc0, %fg21; fma.rn.f32 %fg22, %ft22, %fsc1, %fg22; fma.rn.f32 %fg23, %ft23, %fsc1, %fg23;
    fma.rn.f32 %fg24, %ft24, %fsc0, %fg24; fma.rn.f32 %fg25, %ft25, %fsc0, %fg25; fma.rn.f32 %fg26, %ft26, %fsc1, %fg26; fma.rn.f32 %fg27, %ft27, %fsc1, %fg27;
    fma.rn.f32 %fg28, %ft28, %fsc0, %fg28; fma.rn.f32 %fg29, %ft29, %fsc0, %fg29; fma.rn.f32 %fg30, %ft30, %fsc1, %fg30; fma.rn.f32 %fg31, %ft31, %fsc1, %fg31;
    add.u64 %rd_db, %rd_du0, %rd23;
    wgmma.fence.sync.aligned;
    wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 {%ft0,%ft1,%ft2,%ft3,%ft4,%ft5,%ft6,%ft7,%ft8,%ft9,%ft10,%ft11,%ft12,%ft13,%ft14,%ft15,%ft16,%ft17,%ft18,%ft19,%ft20,%ft21,%ft22,%ft23,%ft24,%ft25,%ft26,%ft27,%ft28,%ft29,%ft30,%ft31}, %rd_da, %rd_db, 0, 1, 1;
    add.u64 %rd_ta, %rd_da, 2; add.u64 %rd_tb, %rd_db, 2;
    wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 {%ft0,%ft1,%ft2,%ft3,%ft4,%ft5,%ft6,%ft7,%ft8,%ft9,%ft10,%ft11,%ft12,%ft13,%ft14,%ft15,%ft16,%ft17,%ft18,%ft19,%ft20,%ft21,%ft22,%ft23,%ft24,%ft25,%ft26,%ft27,%ft28,%ft29,%ft30,%ft31}, %rd_ta, %rd_tb, 1, 1, 1;
    add.u64 %rd_ta, %rd_da, 4; add.u64 %rd_tb, %rd_db, 4;
    wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 {%ft0,%ft1,%ft2,%ft3,%ft4,%ft5,%ft6,%ft7,%ft8,%ft9,%ft10,%ft11,%ft12,%ft13,%ft14,%ft15,%ft16,%ft17,%ft18,%ft19,%ft20,%ft21,%ft22,%ft23,%ft24,%ft25,%ft26,%ft27,%ft28,%ft29,%ft30,%ft31}, %rd_ta, %rd_tb, 1, 1, 1;
    add.u64 %rd_ta, %rd_da, 6; add.u64 %rd_tb, %rd_db, 6;
    wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 {%ft0,%ft1,%ft2,%ft3,%ft4,%ft5,%ft6,%ft7,%ft8,%ft9,%ft10,%ft11,%ft12,%ft13,%ft14,%ft15,%ft16,%ft17,%ft18,%ft19,%ft20,%ft21,%ft22,%ft23,%ft24,%ft25,%ft26,%ft27,%ft28,%ft29,%ft30,%ft31}, %rd_ta, %rd_tb, 1, 1, 1;
    wgmma.commit_group.sync.aligned;
    mul.rn.f32 %fsc0, %fxs0, %fus; mul.rn.f32 %fsc1, %fxs1, %fus;
    wgmma.wait_group.sync.aligned 0;
    fma.rn.f32 %fu0, %ft0, %fsc0, %fu0; fma.rn.f32 %fu1, %ft1, %fsc0, %fu1; fma.rn.f32 %fu2, %ft2, %fsc1, %fu2; fma.rn.f32 %fu3, %ft3, %fsc1, %fu3;
    fma.rn.f32 %fu4, %ft4, %fsc0, %fu4; fma.rn.f32 %fu5, %ft5, %fsc0, %fu5; fma.rn.f32 %fu6, %ft6, %fsc1, %fu6; fma.rn.f32 %fu7, %ft7, %fsc1, %fu7;
    fma.rn.f32 %fu8, %ft8, %fsc0, %fu8; fma.rn.f32 %fu9, %ft9, %fsc0, %fu9; fma.rn.f32 %fu10, %ft10, %fsc1, %fu10; fma.rn.f32 %fu11, %ft11, %fsc1, %fu11;
    fma.rn.f32 %fu12, %ft12, %fsc0, %fu12; fma.rn.f32 %fu13, %ft13, %fsc0, %fu13; fma.rn.f32 %fu14, %ft14, %fsc1, %fu14; fma.rn.f32 %fu15, %ft15, %fsc1, %fu15;
    fma.rn.f32 %fu16, %ft16, %fsc0, %fu16; fma.rn.f32 %fu17, %ft17, %fsc0, %fu17; fma.rn.f32 %fu18, %ft18, %fsc1, %fu18; fma.rn.f32 %fu19, %ft19, %fsc1, %fu19;
    fma.rn.f32 %fu20, %ft20, %fsc0, %fu20; fma.rn.f32 %fu21, %ft21, %fsc0, %fu21; fma.rn.f32 %fu22, %ft22, %fsc1, %fu22; fma.rn.f32 %fu23, %ft23, %fsc1, %fu23;
    fma.rn.f32 %fu24, %ft24, %fsc0, %fu24; fma.rn.f32 %fu25, %ft25, %fsc0, %fu25; fma.rn.f32 %fu26, %ft26, %fsc1, %fu26; fma.rn.f32 %fu27, %ft27, %fsc1, %fu27;
    fma.rn.f32 %fu28, %ft28, %fsc0, %fu28; fma.rn.f32 %fu29, %ft29, %fsc0, %fu29; fma.rn.f32 %fu30, %ft30, %fsc1, %fu30; fma.rn.f32 %fu31, %ft31, %fsc1, %fu31;
    add.u32 %r28, %r28, 1; setp.lt.u32 %p2, %r28, %r15; @!%p2 bra L_BFSG_EPI;
    cp.async.wait_group 0; bar.sync 0; fence.proxy.async.shared::cta; bra L_BFSG_KB;
L_BFSG_EPI:
    mov.f32 %fmx0, 0.0; mov.f32 %fmx1, 0.0;
    mul.rn.f32 %f0, %fg0, 0fBFB8AA3B; ex2.approx.f32 %f0, %f0; add.rn.f32 %f0, %f0, 1.0; rcp.approx.f32 %f0, %f0; mul.rn.f32 %fg0, %fg0, %f0; mul.rn.f32 %fg0, %fg0, %fu0; abs.f32 %f1, %fg0; max.f32 %fmx0, %fmx0, %f1;
    mul.rn.f32 %f0, %fg1, 0fBFB8AA3B; ex2.approx.f32 %f0, %f0; add.rn.f32 %f0, %f0, 1.0; rcp.approx.f32 %f0, %f0; mul.rn.f32 %fg1, %fg1, %f0; mul.rn.f32 %fg1, %fg1, %fu1; abs.f32 %f1, %fg1; max.f32 %fmx0, %fmx0, %f1;
    mul.rn.f32 %f0, %fg2, 0fBFB8AA3B; ex2.approx.f32 %f0, %f0; add.rn.f32 %f0, %f0, 1.0; rcp.approx.f32 %f0, %f0; mul.rn.f32 %fg2, %fg2, %f0; mul.rn.f32 %fg2, %fg2, %fu2; abs.f32 %f1, %fg2; max.f32 %fmx1, %fmx1, %f1;
    mul.rn.f32 %f0, %fg3, 0fBFB8AA3B; ex2.approx.f32 %f0, %f0; add.rn.f32 %f0, %f0, 1.0; rcp.approx.f32 %f0, %f0; mul.rn.f32 %fg3, %fg3, %f0; mul.rn.f32 %fg3, %fg3, %fu3; abs.f32 %f1, %fg3; max.f32 %fmx1, %fmx1, %f1;
    mul.rn.f32 %f0, %fg4, 0fBFB8AA3B; ex2.approx.f32 %f0, %f0; add.rn.f32 %f0, %f0, 1.0; rcp.approx.f32 %f0, %f0; mul.rn.f32 %fg4, %fg4, %f0; mul.rn.f32 %fg4, %fg4, %fu4; abs.f32 %f1, %fg4; max.f32 %fmx0, %fmx0, %f1;
    mul.rn.f32 %f0, %fg5, 0fBFB8AA3B; ex2.approx.f32 %f0, %f0; add.rn.f32 %f0, %f0, 1.0; rcp.approx.f32 %f0, %f0; mul.rn.f32 %fg5, %fg5, %f0; mul.rn.f32 %fg5, %fg5, %fu5; abs.f32 %f1, %fg5; max.f32 %fmx0, %fmx0, %f1;
    mul.rn.f32 %f0, %fg6, 0fBFB8AA3B; ex2.approx.f32 %f0, %f0; add.rn.f32 %f0, %f0, 1.0; rcp.approx.f32 %f0, %f0; mul.rn.f32 %fg6, %fg6, %f0; mul.rn.f32 %fg6, %fg6, %fu6; abs.f32 %f1, %fg6; max.f32 %fmx1, %fmx1, %f1;
    mul.rn.f32 %f0, %fg7, 0fBFB8AA3B; ex2.approx.f32 %f0, %f0; add.rn.f32 %f0, %f0, 1.0; rcp.approx.f32 %f0, %f0; mul.rn.f32 %fg7, %fg7, %f0; mul.rn.f32 %fg7, %fg7, %fu7; abs.f32 %f1, %fg7; max.f32 %fmx1, %fmx1, %f1;
    mul.rn.f32 %f0, %fg8, 0fBFB8AA3B; ex2.approx.f32 %f0, %f0; add.rn.f32 %f0, %f0, 1.0; rcp.approx.f32 %f0, %f0; mul.rn.f32 %fg8, %fg8, %f0; mul.rn.f32 %fg8, %fg8, %fu8; abs.f32 %f1, %fg8; max.f32 %fmx0, %fmx0, %f1;
    mul.rn.f32 %f0, %fg9, 0fBFB8AA3B; ex2.approx.f32 %f0, %f0; add.rn.f32 %f0, %f0, 1.0; rcp.approx.f32 %f0, %f0; mul.rn.f32 %fg9, %fg9, %f0; mul.rn.f32 %fg9, %fg9, %fu9; abs.f32 %f1, %fg9; max.f32 %fmx0, %fmx0, %f1;
    mul.rn.f32 %f0, %fg10, 0fBFB8AA3B; ex2.approx.f32 %f0, %f0; add.rn.f32 %f0, %f0, 1.0; rcp.approx.f32 %f0, %f0; mul.rn.f32 %fg10, %fg10, %f0; mul.rn.f32 %fg10, %fg10, %fu10; abs.f32 %f1, %fg10; max.f32 %fmx1, %fmx1, %f1;
    mul.rn.f32 %f0, %fg11, 0fBFB8AA3B; ex2.approx.f32 %f0, %f0; add.rn.f32 %f0, %f0, 1.0; rcp.approx.f32 %f0, %f0; mul.rn.f32 %fg11, %fg11, %f0; mul.rn.f32 %fg11, %fg11, %fu11; abs.f32 %f1, %fg11; max.f32 %fmx1, %fmx1, %f1;
    mul.rn.f32 %f0, %fg12, 0fBFB8AA3B; ex2.approx.f32 %f0, %f0; add.rn.f32 %f0, %f0, 1.0; rcp.approx.f32 %f0, %f0; mul.rn.f32 %fg12, %fg12, %f0; mul.rn.f32 %fg12, %fg12, %fu12; abs.f32 %f1, %fg12; max.f32 %fmx0, %fmx0, %f1;
    mul.rn.f32 %f0, %fg13, 0fBFB8AA3B; ex2.approx.f32 %f0, %f0; add.rn.f32 %f0, %f0, 1.0; rcp.approx.f32 %f0, %f0; mul.rn.f32 %fg13, %fg13, %f0; mul.rn.f32 %fg13, %fg13, %fu13; abs.f32 %f1, %fg13; max.f32 %fmx0, %fmx0, %f1;
    mul.rn.f32 %f0, %fg14, 0fBFB8AA3B; ex2.approx.f32 %f0, %f0; add.rn.f32 %f0, %f0, 1.0; rcp.approx.f32 %f0, %f0; mul.rn.f32 %fg14, %fg14, %f0; mul.rn.f32 %fg14, %fg14, %fu14; abs.f32 %f1, %fg14; max.f32 %fmx1, %fmx1, %f1;
    mul.rn.f32 %f0, %fg15, 0fBFB8AA3B; ex2.approx.f32 %f0, %f0; add.rn.f32 %f0, %f0, 1.0; rcp.approx.f32 %f0, %f0; mul.rn.f32 %fg15, %fg15, %f0; mul.rn.f32 %fg15, %fg15, %fu15; abs.f32 %f1, %fg15; max.f32 %fmx1, %fmx1, %f1;
    mul.rn.f32 %f0, %fg16, 0fBFB8AA3B; ex2.approx.f32 %f0, %f0; add.rn.f32 %f0, %f0, 1.0; rcp.approx.f32 %f0, %f0; mul.rn.f32 %fg16, %fg16, %f0; mul.rn.f32 %fg16, %fg16, %fu16; abs.f32 %f1, %fg16; max.f32 %fmx0, %fmx0, %f1;
    mul.rn.f32 %f0, %fg17, 0fBFB8AA3B; ex2.approx.f32 %f0, %f0; add.rn.f32 %f0, %f0, 1.0; rcp.approx.f32 %f0, %f0; mul.rn.f32 %fg17, %fg17, %f0; mul.rn.f32 %fg17, %fg17, %fu17; abs.f32 %f1, %fg17; max.f32 %fmx0, %fmx0, %f1;
    mul.rn.f32 %f0, %fg18, 0fBFB8AA3B; ex2.approx.f32 %f0, %f0; add.rn.f32 %f0, %f0, 1.0; rcp.approx.f32 %f0, %f0; mul.rn.f32 %fg18, %fg18, %f0; mul.rn.f32 %fg18, %fg18, %fu18; abs.f32 %f1, %fg18; max.f32 %fmx1, %fmx1, %f1;
    mul.rn.f32 %f0, %fg19, 0fBFB8AA3B; ex2.approx.f32 %f0, %f0; add.rn.f32 %f0, %f0, 1.0; rcp.approx.f32 %f0, %f0; mul.rn.f32 %fg19, %fg19, %f0; mul.rn.f32 %fg19, %fg19, %fu19; abs.f32 %f1, %fg19; max.f32 %fmx1, %fmx1, %f1;
    mul.rn.f32 %f0, %fg20, 0fBFB8AA3B; ex2.approx.f32 %f0, %f0; add.rn.f32 %f0, %f0, 1.0; rcp.approx.f32 %f0, %f0; mul.rn.f32 %fg20, %fg20, %f0; mul.rn.f32 %fg20, %fg20, %fu20; abs.f32 %f1, %fg20; max.f32 %fmx0, %fmx0, %f1;
    mul.rn.f32 %f0, %fg21, 0fBFB8AA3B; ex2.approx.f32 %f0, %f0; add.rn.f32 %f0, %f0, 1.0; rcp.approx.f32 %f0, %f0; mul.rn.f32 %fg21, %fg21, %f0; mul.rn.f32 %fg21, %fg21, %fu21; abs.f32 %f1, %fg21; max.f32 %fmx0, %fmx0, %f1;
    mul.rn.f32 %f0, %fg22, 0fBFB8AA3B; ex2.approx.f32 %f0, %f0; add.rn.f32 %f0, %f0, 1.0; rcp.approx.f32 %f0, %f0; mul.rn.f32 %fg22, %fg22, %f0; mul.rn.f32 %fg22, %fg22, %fu22; abs.f32 %f1, %fg22; max.f32 %fmx1, %fmx1, %f1;
    mul.rn.f32 %f0, %fg23, 0fBFB8AA3B; ex2.approx.f32 %f0, %f0; add.rn.f32 %f0, %f0, 1.0; rcp.approx.f32 %f0, %f0; mul.rn.f32 %fg23, %fg23, %f0; mul.rn.f32 %fg23, %fg23, %fu23; abs.f32 %f1, %fg23; max.f32 %fmx1, %fmx1, %f1;
    mul.rn.f32 %f0, %fg24, 0fBFB8AA3B; ex2.approx.f32 %f0, %f0; add.rn.f32 %f0, %f0, 1.0; rcp.approx.f32 %f0, %f0; mul.rn.f32 %fg24, %fg24, %f0; mul.rn.f32 %fg24, %fg24, %fu24; abs.f32 %f1, %fg24; max.f32 %fmx0, %fmx0, %f1;
    mul.rn.f32 %f0, %fg25, 0fBFB8AA3B; ex2.approx.f32 %f0, %f0; add.rn.f32 %f0, %f0, 1.0; rcp.approx.f32 %f0, %f0; mul.rn.f32 %fg25, %fg25, %f0; mul.rn.f32 %fg25, %fg25, %fu25; abs.f32 %f1, %fg25; max.f32 %fmx0, %fmx0, %f1;
    mul.rn.f32 %f0, %fg26, 0fBFB8AA3B; ex2.approx.f32 %f0, %f0; add.rn.f32 %f0, %f0, 1.0; rcp.approx.f32 %f0, %f0; mul.rn.f32 %fg26, %fg26, %f0; mul.rn.f32 %fg26, %fg26, %fu26; abs.f32 %f1, %fg26; max.f32 %fmx1, %fmx1, %f1;
    mul.rn.f32 %f0, %fg27, 0fBFB8AA3B; ex2.approx.f32 %f0, %f0; add.rn.f32 %f0, %f0, 1.0; rcp.approx.f32 %f0, %f0; mul.rn.f32 %fg27, %fg27, %f0; mul.rn.f32 %fg27, %fg27, %fu27; abs.f32 %f1, %fg27; max.f32 %fmx1, %fmx1, %f1;
    mul.rn.f32 %f0, %fg28, 0fBFB8AA3B; ex2.approx.f32 %f0, %f0; add.rn.f32 %f0, %f0, 1.0; rcp.approx.f32 %f0, %f0; mul.rn.f32 %fg28, %fg28, %f0; mul.rn.f32 %fg28, %fg28, %fu28; abs.f32 %f1, %fg28; max.f32 %fmx0, %fmx0, %f1;
    mul.rn.f32 %f0, %fg29, 0fBFB8AA3B; ex2.approx.f32 %f0, %f0; add.rn.f32 %f0, %f0, 1.0; rcp.approx.f32 %f0, %f0; mul.rn.f32 %fg29, %fg29, %f0; mul.rn.f32 %fg29, %fg29, %fu29; abs.f32 %f1, %fg29; max.f32 %fmx0, %fmx0, %f1;
    mul.rn.f32 %f0, %fg30, 0fBFB8AA3B; ex2.approx.f32 %f0, %f0; add.rn.f32 %f0, %f0, 1.0; rcp.approx.f32 %f0, %f0; mul.rn.f32 %fg30, %fg30, %f0; mul.rn.f32 %fg30, %fg30, %fu30; abs.f32 %f1, %fg30; max.f32 %fmx1, %fmx1, %f1;
    mul.rn.f32 %f0, %fg31, 0fBFB8AA3B; ex2.approx.f32 %f0, %f0; add.rn.f32 %f0, %f0, 1.0; rcp.approx.f32 %f0, %f0; mul.rn.f32 %fg31, %fg31, %f0; mul.rn.f32 %fg31, %fg31, %fu31; abs.f32 %f1, %fg31; max.f32 %fmx1, %fmx1, %f1;
    shfl.sync.bfly.b32 %f0, %fmx0, 2, 0x1f, 0xffffffff; max.f32 %fmx0, %fmx0, %f0;
    shfl.sync.bfly.b32 %f0, %fmx0, 1, 0x1f, 0xffffffff; max.f32 %fmx0, %fmx0, %f0;
    shfl.sync.bfly.b32 %f0, %fmx1, 2, 0x1f, 0xffffffff; max.f32 %fmx1, %fmx1, %f0;
    shfl.sync.bfly.b32 %f0, %fmx1, 1, 0x1f, 0xffffffff; max.f32 %fmx1, %fmx1, %f0;
    bar.sync 0;
    shl.b32 %r34, %r2, 4; add.u32 %r34, %r34, %r4;
    add.u32 %r35, %r34, 8;
    setp.eq.u32 %p8, %r5, 0;
    @!%p8 bra L_BFSG_MXSYNC;
    shl.b32 %r21, %r37, 6; add.u32 %r21, %r21, %r34; shl.b32 %r21, %r21, 2; cvt.u64.u32 %rd18, %r21; add.u64 %rd18, %rd10, %rd18;
    st.shared.f32 [%rd18], %fmx0; st.shared.f32 [%rd18 + 32], %fmx1;
L_BFSG_MXSYNC:
    bar.sync 0;
    xor.b32 %r21, %r37, 1; shl.b32 %r21, %r21, 6; add.u32 %r21, %r21, %r34; shl.b32 %r21, %r21, 2; cvt.u64.u32 %rd18, %r21; add.u64 %rd18, %rd10, %rd18;
    ld.shared.f32 %f0, [%rd18]; max.f32 %fmx0, %fmx0, %f0;
    ld.shared.f32 %f1, [%rd18 + 32]; max.f32 %fmx1, %fmx1, %f1;
    mul.rn.f32 %fs0, %fmx0, 0f3B124925; setp.gt.f32 %p4, %fmx0, 0f00000000; div.rn.f32 %fsc0, 0f43E00000, %fmx0; selp.f32 %fsc0, %fsc0, 0.0, %p4;
    mul.rn.f32 %fs1, %fmx1, 0f3B124925; setp.gt.f32 %p5, %fmx1, 0f00000000; div.rn.f32 %fsc1, 0f43E00000, %fmx1; selp.f32 %fsc1, %fsc1, 0.0, %p5;
    setp.eq.u32 %p9, %r37, 0; and.pred %p8, %p8, %p9; shr.u32 %r43, %r11, 7;
    and.pred %p4, %p0, %p8; @!%p4 bra L_BFSG_SC1;
    mul.lo.u32 %r21, %r32, %r43; add.u32 %r21, %r21, %r25; cvt.u64.u32 %rd18, %r21; shl.b64 %rd18, %rd18, 2; add.u64 %rd18, %rd7, %rd18; st.global.f32 [%rd18], %fs0;
L_BFSG_SC1:
    and.pred %p5, %p1, %p8; @!%p5 bra L_BFSG_QST;
    mul.lo.u32 %r21, %r33, %r43; add.u32 %r21, %r21, %r25; cvt.u64.u32 %rd18, %r21; shl.b64 %rd18, %rd18, 2; add.u64 %rd18, %rd7, %rd18; st.global.f32 [%rd18], %fs1;
L_BFSG_QST:
    shl.b32 %r26, %r5, 1; add.u32 %r26, %r26, %r39;
    shl.b32 %r21, %r34, 7; add.u32 %r21, %r21, %r26; add.u32 %r21, %r21, 1024; cvt.u64.u32 %rd_st0, %r21; add.u64 %rd_st0, %rd10, %rd_st0;
    add.u64 %rd_st1, %rd_st0, 1024;
    bar.sync 0;
    mul.rn.f32 %fg0, %fg0, %fsc0; mul.rn.f32 %fg1, %fg1, %fsc0; cvt.rn.satfinite.e4m3x2.f32 %he0, %fg1, %fg0; st.shared.b16 [%rd_st0 + 0], %he0;
    mul.rn.f32 %fg2, %fg2, %fsc1; mul.rn.f32 %fg3, %fg3, %fsc1; cvt.rn.satfinite.e4m3x2.f32 %he1, %fg3, %fg2; st.shared.b16 [%rd_st1 + 0], %he1;
    mul.rn.f32 %fg4, %fg4, %fsc0; mul.rn.f32 %fg5, %fg5, %fsc0; cvt.rn.satfinite.e4m3x2.f32 %he0, %fg5, %fg4; st.shared.b16 [%rd_st0 + 8], %he0;
    mul.rn.f32 %fg6, %fg6, %fsc1; mul.rn.f32 %fg7, %fg7, %fsc1; cvt.rn.satfinite.e4m3x2.f32 %he1, %fg7, %fg6; st.shared.b16 [%rd_st1 + 8], %he1;
    mul.rn.f32 %fg8, %fg8, %fsc0; mul.rn.f32 %fg9, %fg9, %fsc0; cvt.rn.satfinite.e4m3x2.f32 %he0, %fg9, %fg8; st.shared.b16 [%rd_st0 + 16], %he0;
    mul.rn.f32 %fg10, %fg10, %fsc1; mul.rn.f32 %fg11, %fg11, %fsc1; cvt.rn.satfinite.e4m3x2.f32 %he1, %fg11, %fg10; st.shared.b16 [%rd_st1 + 16], %he1;
    mul.rn.f32 %fg12, %fg12, %fsc0; mul.rn.f32 %fg13, %fg13, %fsc0; cvt.rn.satfinite.e4m3x2.f32 %he0, %fg13, %fg12; st.shared.b16 [%rd_st0 + 24], %he0;
    mul.rn.f32 %fg14, %fg14, %fsc1; mul.rn.f32 %fg15, %fg15, %fsc1; cvt.rn.satfinite.e4m3x2.f32 %he1, %fg15, %fg14; st.shared.b16 [%rd_st1 + 24], %he1;
    mul.rn.f32 %fg16, %fg16, %fsc0; mul.rn.f32 %fg17, %fg17, %fsc0; cvt.rn.satfinite.e4m3x2.f32 %he0, %fg17, %fg16; st.shared.b16 [%rd_st0 + 32], %he0;
    mul.rn.f32 %fg18, %fg18, %fsc1; mul.rn.f32 %fg19, %fg19, %fsc1; cvt.rn.satfinite.e4m3x2.f32 %he1, %fg19, %fg18; st.shared.b16 [%rd_st1 + 32], %he1;
    mul.rn.f32 %fg20, %fg20, %fsc0; mul.rn.f32 %fg21, %fg21, %fsc0; cvt.rn.satfinite.e4m3x2.f32 %he0, %fg21, %fg20; st.shared.b16 [%rd_st0 + 40], %he0;
    mul.rn.f32 %fg22, %fg22, %fsc1; mul.rn.f32 %fg23, %fg23, %fsc1; cvt.rn.satfinite.e4m3x2.f32 %he1, %fg23, %fg22; st.shared.b16 [%rd_st1 + 40], %he1;
    mul.rn.f32 %fg24, %fg24, %fsc0; mul.rn.f32 %fg25, %fg25, %fsc0; cvt.rn.satfinite.e4m3x2.f32 %he0, %fg25, %fg24; st.shared.b16 [%rd_st0 + 48], %he0;
    mul.rn.f32 %fg26, %fg26, %fsc1; mul.rn.f32 %fg27, %fg27, %fsc1; cvt.rn.satfinite.e4m3x2.f32 %he1, %fg27, %fg26; st.shared.b16 [%rd_st1 + 48], %he1;
    mul.rn.f32 %fg28, %fg28, %fsc0; mul.rn.f32 %fg29, %fg29, %fsc0; cvt.rn.satfinite.e4m3x2.f32 %he0, %fg29, %fg28; st.shared.b16 [%rd_st0 + 56], %he0;
    mul.rn.f32 %fg30, %fg30, %fsc1; mul.rn.f32 %fg31, %fg31, %fsc1; cvt.rn.satfinite.e4m3x2.f32 %he1, %fg31, %fg30; st.shared.b16 [%rd_st1 + 56], %he1;
    bar.sync 0;
    add.u32 %r21, %r6, %r20; cvt.u64.u32 %rd17, %r21;
    add.u64 %rd18, %rd10, 1024;
    add.u32 %r29, %r40, %r17; add.u32 %r29, %r29, 0; add.u32 %r30, %r7, %r29; setp.lt.u32 %p3, %r30, %r10; @!%p3 bra L_BFSG_FL0;
    shl.b32 %r21, %r29, 7; add.u32 %r21, %r21, %r20; cvt.u64.u32 %rd19, %r21; add.u64 %rd19, %rd18, %rd19;
    ld.shared.v4.u32 {%r22, %r23, %r24, %r25}, [%rd19];
    mul.wide.u32 %rd19, %r30, %r11; add.u64 %rd19, %rd19, %rd17; add.u64 %rd19, %rd6, %rd19;
    st.global.v4.u32 [%rd19], {%r22, %r23, %r24, %r25};
L_BFSG_FL0:
    add.u32 %r29, %r40, %r17; add.u32 %r29, %r29, 16; add.u32 %r30, %r7, %r29; setp.lt.u32 %p3, %r30, %r10; @!%p3 bra L_BFSG_FL16;
    shl.b32 %r21, %r29, 7; add.u32 %r21, %r21, %r20; cvt.u64.u32 %rd19, %r21; add.u64 %rd19, %rd18, %rd19;
    ld.shared.v4.u32 {%r22, %r23, %r24, %r25}, [%rd19];
    mul.wide.u32 %rd19, %r30, %r11; add.u64 %rd19, %rd19, %rd17; add.u64 %rd19, %rd6, %rd19;
    st.global.v4.u32 [%rd19], {%r22, %r23, %r24, %r25};
L_BFSG_FL16:
    ret;
}

// q_blocks_nvfp4_moe_wgmma_gu_softcap (BM=64, BN=64, BK=64, Hopper WGMMA BF16, compact tiled)
.visible .entry q_blocks_nvfp4_moe_wgmma_gu_softcap(
    .param .u64 p_x, .param .u64 p_slab,
    .param .u64 p_scale2,
    .param .u64 p_pairs, .param .u64 p_cnt, .param .u64 p_act,
    .param .u64 p_stride,
    .param .u32 p_off_gw, .param .u32 p_off_gs, .param .u32 p_off_uw, .param .u32 p_off_us,
    .param .u32 p_H, .param .u32 p_I, .param .u32 p_max_m,
    .param .f32 p_gcap, .param .f32 p_ucap
) {
    .shared .align 1024 .b8 s_x[8192];
    .shared .align 1024 .b8 s_wg[8192];
    .shared .align 1024 .b8 s_wu[8192];
    .shared .align 16 .u32 s_tok[64];
    .shared .align 16 .f32 s_e2m1[16];
    .reg .pred %p<12>, %p_z;
    .reg .u32 %r<44>, %r_nib, %r_sc, %r_tmp0, %r_w0, %r_w1;
    .reg .u64 %rd<28>, %rd_x0, %rd_x1, %rd_x2, %rd_x3, %rd_t, %rd_lut;
    .reg .u64 %rd_da, %rd_dg, %rd_du, %rd_ta, %rd_tb, %rd_sx, %rd_swg, %rd_swu, %rd_o0, %rd_o1;
    .reg .u64 %rd_gw0, %rd_gs0, %rd_uw0, %rd_us0, %rd_ws16, %rd_ss16, %rd_kfx, %rd_kw, %rd_ks;
    .reg .f32 %fg<32>, %fu<32>, %f<10>, %fs, %fs2g, %fs2u, %fgcap, %fucap, %ft0, %ft1, %ft2, %ft3, %ft4;
    .reg .b32 %hb<4>, %h2;
    .reg .b16 %h0, %h1, %ha, %hb;
    ld.param.u64 %rd0, [p_x]; ld.param.u64 %rd1, [p_slab];
    ld.param.u64 %rd2, [p_scale2];
    ld.param.u64 %rd3, [p_pairs]; ld.param.u64 %rd4, [p_cnt]; ld.param.u64 %rd5, [p_act];
    ld.param.u64 %rd6, [p_stride];
    mov.u32 %r30, %ctaid.y; ld.global.u32 %r31, [%rd4 + 3072]; setp.ge.u32 %p0, %r30, %r31;
    @%p0 bra L_N4GU_EXIT;
    cvt.u64.u32 %rd7, %r30; shl.b64 %rd7, %rd7, 2; add.u64 %rd7, %rd7, 4096; add.u64 %rd7, %rd4, %rd7;
    ld.global.u32 %r31, [%rd7]; shr.u32 %r32, %r31, 16; and.b32 %r36, %r31, 0xFFFF; shl.b32 %r36, %r36, 6;
    cvt.u64.u32 %rd7, %r32; shl.b64 %rd7, %rd7, 2; add.u64 %rd7, %rd4, %rd7;
    ld.global.u32 %r33, [%rd7]; ld.global.u32 %r42, [%rd7 + 2048]; add.u32 %r43, %r42, %r36;
    sub.u32 %r37, %r33, %r36; min.u32 %r37, %r37, 64; sub.u32 %r38, %r37, 1;
    ld.param.u32 %r12, [p_H]; ld.param.u32 %r11, [p_I]; ld.param.u32 %r14, [p_max_m];
    mov.u32 %r0, %tid.x; shr.u32 %r2, %r0, 5; and.b32 %r3, %r0, 31; shr.u32 %r4, %r3, 2; and.b32 %r5, %r3, 3;
    mov.u32 %r6, %ctaid.x; shl.b32 %r6, %r6, 6; shr.u32 %r15, %r12, 6;
    mov.u64 %rd_lut, s_e2m1;
    setp.lt.u32 %p1, %r0, 16; @!%p1 bra L_N4GU_LUTD;
    and.b32 %r21, %r0, 7; and.b32 %r22, %r0, 8; shl.b32 %r22, %r22, 28;
    setp.eq.u32 %p2, %r21, 0; mov.f32 %f0, 0.0;
    setp.eq.u32 %p3, %r21, 1; selp.f32 %f0, 0.5, %f0, %p3;
    setp.eq.u32 %p3, %r21, 2; selp.f32 %f0, 1.0, %f0, %p3;
    setp.eq.u32 %p3, %r21, 3; selp.f32 %f0, 1.5, %f0, %p3;
    setp.eq.u32 %p3, %r21, 4; selp.f32 %f0, 2.0, %f0, %p3;
    setp.eq.u32 %p3, %r21, 5; selp.f32 %f0, 3.0, %f0, %p3;
    setp.eq.u32 %p3, %r21, 6; selp.f32 %f0, 4.0, %f0, %p3;
    setp.eq.u32 %p3, %r21, 7; selp.f32 %f0, 6.0, %f0, %p3;
    mov.b32 %r21, %f0; or.b32 %r21, %r21, %r22; mov.b32 %f0, %r21;
    shl.b32 %r22, %r0, 2; cvt.u64.u32 %rd8, %r22; add.u64 %rd8, %rd_lut, %rd8; st.shared.f32 [%rd8], %f0;
L_N4GU_LUTD:
    mul.lo.u32 %r21, %r32, 3; cvt.u64.u32 %rd8, %r21; shl.b64 %rd8, %rd8, 2; add.u64 %rd8, %rd2, %rd8;
    ld.global.nc.f32 %fs2g, [%rd8]; ld.global.nc.f32 %fs2u, [%rd8 + 4];
    mov.u64 %rd9, s_tok; mul.wide.u32 %rd8, %r32, %r14; cvt.u64.u32 %rd10, %r36; add.u64 %rd8, %rd8, %rd10; shl.b64 %rd8, %rd8, 2; add.u64 %rd8, %rd3, %rd8;
    setp.lt.u32 %p1, %r0, 64; @!%p1 bra L_N4GU_TD;
    min.u32 %r21, %r0, %r38; cvt.u64.u32 %rd10, %r21; shl.b64 %rd10, %rd10, 2; add.u64 %rd10, %rd8, %rd10;
    ld.global.nc.u32 %r22, [%rd10]; shr.u32 %r22, %r22, 3;
    cvt.u64.u32 %rd10, %r0; shl.b64 %rd10, %rd10, 2; add.u64 %rd10, %rd9, %rd10; st.shared.u32 [%rd10], %r22;
L_N4GU_TD:
    bar.sync 0;
    and.b32 %r16, %r0, 7; shr.u32 %r17, %r0, 3;
    and.b32 %r18, %r17, 7; xor.b32 %r18, %r16, %r18;
    shl.b32 %r19, %r17, 7; shl.b32 %r18, %r18, 4; add.u32 %r19, %r19, %r18;
    shl.b32 %r27, %r16, 5; cvt.u64.u32 %rd11, %r27;
    add.u32 %r21, %r17, 0; shl.b32 %r21, %r21, 2; cvt.u64.u32 %rd10, %r21; add.u64 %rd10, %rd9, %rd10; ld.shared.u32 %r22, [%rd10];
    mul.wide.u32 %rd_x0, %r22, %r12; shl.b64 %rd_x0, %rd_x0, 2; add.u64 %rd_x0, %rd_x0, %rd11; add.u64 %rd_x0, %rd0, %rd_x0;
    add.u32 %r21, %r17, 16; shl.b32 %r21, %r21, 2; cvt.u64.u32 %rd10, %r21; add.u64 %rd10, %rd9, %rd10; ld.shared.u32 %r22, [%rd10];
    mul.wide.u32 %rd_x1, %r22, %r12; shl.b64 %rd_x1, %rd_x1, 2; add.u64 %rd_x1, %rd_x1, %rd11; add.u64 %rd_x1, %rd0, %rd_x1;
    add.u32 %r21, %r17, 32; shl.b32 %r21, %r21, 2; cvt.u64.u32 %rd10, %r21; add.u64 %rd10, %rd9, %rd10; ld.shared.u32 %r22, [%rd10];
    mul.wide.u32 %rd_x2, %r22, %r12; shl.b64 %rd_x2, %rd_x2, 2; add.u64 %rd_x2, %rd_x2, %rd11; add.u64 %rd_x2, %rd0, %rd_x2;
    add.u32 %r21, %r17, 48; shl.b32 %r21, %r21, 2; cvt.u64.u32 %rd10, %r21; add.u64 %rd10, %rd9, %rd10; ld.shared.u32 %r22, [%rd10];
    mul.wide.u32 %rd_x3, %r22, %r12; shl.b64 %rd_x3, %rd_x3, 2; add.u64 %rd_x3, %rd_x3, %rd11; add.u64 %rd_x3, %rd0, %rd_x3;
    cvt.u64.u32 %rd12, %r32; mul.lo.u64 %rd12, %rd12, %rd6; add.u64 %rd12, %rd1, %rd12;
    ld.param.u32 %r21, [p_off_gw]; ld.param.u32 %r22, [p_off_gs]; ld.param.u32 %r23, [p_off_uw]; ld.param.u32 %r24, [p_off_us];
    add.u32 %r25, %r6, %r17;
    shr.u32 %r26, %r12, 1; shr.u32 %r27, %r12, 4;
    shl.b32 %r34, %r16, 2; cvt.u64.u32 %rd13, %r34;
    shr.u32 %r35, %r16, 1; cvt.u64.u32 %rd14, %r35;
    mul.wide.u32 %rd15, %r25, %r26; add.u64 %rd15, %rd15, %rd13;
    cvt.u64.u32 %rd16, %r21; add.u64 %rd_gw0, %rd12, %rd16; add.u64 %rd_gw0, %rd_gw0, %rd15;
    cvt.u64.u32 %rd16, %r23; add.u64 %rd_uw0, %rd12, %rd16; add.u64 %rd_uw0, %rd_uw0, %rd15;
    mul.wide.u32 %rd15, %r25, %r27; add.u64 %rd15, %rd15, %rd14;
    cvt.u64.u32 %rd16, %r22; add.u64 %rd_gs0, %rd12, %rd16; add.u64 %rd_gs0, %rd_gs0, %rd15;
    cvt.u64.u32 %rd16, %r24; add.u64 %rd_us0, %rd12, %rd16; add.u64 %rd_us0, %rd_us0, %rd15;
    cvt.u64.u32 %rd_ws16, %r26; shl.b64 %rd_ws16, %rd_ws16, 4;
    cvt.u64.u32 %rd_ss16, %r27; shl.b64 %rd_ss16, %rd_ss16, 4;
    mov.u64 %rd10, s_x; cvt.u64.u32 %rd11, %r19; add.u64 %rd_sx, %rd10, %rd11;
    and.b64 %rd_da, %rd10, 0x3FFFF; shr.b64 %rd_da, %rd_da, 4; or.b64 %rd_da, %rd_da, 0x4000004000010000;
    mov.u64 %rd10, s_wg; add.u64 %rd_swg, %rd10, %rd11;
    and.b64 %rd_dg, %rd10, 0x3FFFF; shr.b64 %rd_dg, %rd_dg, 4; or.b64 %rd_dg, %rd_dg, 0x4000004000010000;
    mov.u64 %rd10, s_wu; add.u64 %rd_swu, %rd10, %rd11;
    and.b64 %rd_du, %rd10, 0x3FFFF; shr.b64 %rd_du, %rd_du, 4; or.b64 %rd_du, %rd_du, 0x4000004000010000;
    mov.f32 %fg0, 0.0; mov.f32 %fu0, 0.0; mov.f32 %fg1, 0.0; mov.f32 %fu1, 0.0; mov.f32 %fg2, 0.0; mov.f32 %fu2, 0.0; mov.f32 %fg3, 0.0; mov.f32 %fu3, 0.0;
    mov.f32 %fg4, 0.0; mov.f32 %fu4, 0.0; mov.f32 %fg5, 0.0; mov.f32 %fu5, 0.0; mov.f32 %fg6, 0.0; mov.f32 %fu6, 0.0; mov.f32 %fg7, 0.0; mov.f32 %fu7, 0.0;
    mov.f32 %fg8, 0.0; mov.f32 %fu8, 0.0; mov.f32 %fg9, 0.0; mov.f32 %fu9, 0.0; mov.f32 %fg10, 0.0; mov.f32 %fu10, 0.0; mov.f32 %fg11, 0.0; mov.f32 %fu11, 0.0;
    mov.f32 %fg12, 0.0; mov.f32 %fu12, 0.0; mov.f32 %fg13, 0.0; mov.f32 %fu13, 0.0; mov.f32 %fg14, 0.0; mov.f32 %fu14, 0.0; mov.f32 %fg15, 0.0; mov.f32 %fu15, 0.0;
    mov.f32 %fg16, 0.0; mov.f32 %fu16, 0.0; mov.f32 %fg17, 0.0; mov.f32 %fu17, 0.0; mov.f32 %fg18, 0.0; mov.f32 %fu18, 0.0; mov.f32 %fg19, 0.0; mov.f32 %fu19, 0.0;
    mov.f32 %fg20, 0.0; mov.f32 %fu20, 0.0; mov.f32 %fg21, 0.0; mov.f32 %fu21, 0.0; mov.f32 %fg22, 0.0; mov.f32 %fu22, 0.0; mov.f32 %fg23, 0.0; mov.f32 %fu23, 0.0;
    mov.f32 %fg24, 0.0; mov.f32 %fu24, 0.0; mov.f32 %fg25, 0.0; mov.f32 %fu25, 0.0; mov.f32 %fg26, 0.0; mov.f32 %fu26, 0.0; mov.f32 %fg27, 0.0; mov.f32 %fu27, 0.0;
    mov.f32 %fg28, 0.0; mov.f32 %fu28, 0.0; mov.f32 %fg29, 0.0; mov.f32 %fu29, 0.0; mov.f32 %fg30, 0.0; mov.f32 %fu30, 0.0; mov.f32 %fg31, 0.0; mov.f32 %fu31, 0.0;
    mov.u32 %r28, 0; mov.u64 %rd_kfx, 0; mov.u64 %rd_kw, 0; mov.u64 %rd_ks, 0;
L_N4GU_KB:
    setp.ge.u32 %p2, %r28, %r15; @%p2 bra L_N4GU_EPI;
    add.u64 %rd18, %rd_x0, %rd_kfx; ld.global.nc.v4.f32 {%f0, %f1, %f2, %f3}, [%rd18 + 0]; ld.global.nc.v4.f32 {%f4, %f5, %f6, %f7}, [%rd18 + 16];
    cvt.rn.bf16x2.f32 %hb0, %f1, %f0; cvt.rn.bf16x2.f32 %hb1, %f3, %f2; cvt.rn.bf16x2.f32 %hb2, %f5, %f4; cvt.rn.bf16x2.f32 %hb3, %f7, %f6;
    st.shared.v4.b32 [%rd_sx + 0], {%hb0, %hb1, %hb2, %hb3};
    add.u64 %rd18, %rd_x1, %rd_kfx; ld.global.nc.v4.f32 {%f0, %f1, %f2, %f3}, [%rd18 + 0]; ld.global.nc.v4.f32 {%f4, %f5, %f6, %f7}, [%rd18 + 16];
    cvt.rn.bf16x2.f32 %hb0, %f1, %f0; cvt.rn.bf16x2.f32 %hb1, %f3, %f2; cvt.rn.bf16x2.f32 %hb2, %f5, %f4; cvt.rn.bf16x2.f32 %hb3, %f7, %f6;
    st.shared.v4.b32 [%rd_sx + 2048], {%hb0, %hb1, %hb2, %hb3};
    add.u64 %rd18, %rd_x2, %rd_kfx; ld.global.nc.v4.f32 {%f0, %f1, %f2, %f3}, [%rd18 + 0]; ld.global.nc.v4.f32 {%f4, %f5, %f6, %f7}, [%rd18 + 16];
    cvt.rn.bf16x2.f32 %hb0, %f1, %f0; cvt.rn.bf16x2.f32 %hb1, %f3, %f2; cvt.rn.bf16x2.f32 %hb2, %f5, %f4; cvt.rn.bf16x2.f32 %hb3, %f7, %f6;
    st.shared.v4.b32 [%rd_sx + 4096], {%hb0, %hb1, %hb2, %hb3};
    add.u64 %rd18, %rd_x3, %rd_kfx; ld.global.nc.v4.f32 {%f0, %f1, %f2, %f3}, [%rd18 + 0]; ld.global.nc.v4.f32 {%f4, %f5, %f6, %f7}, [%rd18 + 16];
    cvt.rn.bf16x2.f32 %hb0, %f1, %f0; cvt.rn.bf16x2.f32 %hb1, %f3, %f2; cvt.rn.bf16x2.f32 %hb2, %f5, %f4; cvt.rn.bf16x2.f32 %hb3, %f7, %f6;
    st.shared.v4.b32 [%rd_sx + 6144], {%hb0, %hb1, %hb2, %hb3};
    add.u64 %rd18, %rd_gw0, %rd_kw; add.u64 %rd19, %rd_gs0, %rd_ks;
    ld.global.nc.u32 %r_nib, [%rd18]; ld.global.nc.u8 %r_sc, [%rd19]; cvt.u16.u32 %h0, %r_sc; cvt.rn.f16x2.e4m3x2 %h2, %h0; mov.b32 {%h0, %h1}, %h2; cvt.f32.f16 %fs, %h0;
    and.b32 %r_tmp0, %r_nib, 15; shl.b32 %r_tmp0, %r_tmp0, 2; cvt.u64.u32 %rd_t, %r_tmp0; add.u64 %rd_t, %rd_lut, %rd_t; ld.shared.f32 %f0, [%rd_t]; mul.rn.f32 %f0, %f0, %fs; shr.u32 %r_tmp0, %r_nib, 4; and.b32 %r_tmp0, %r_tmp0, 15; shl.b32 %r_tmp0, %r_tmp0, 2; cvt.u64.u32 %rd_t, %r_tmp0; add.u64 %rd_t, %rd_lut, %rd_t; ld.shared.f32 %f1, [%rd_t]; mul.rn.f32 %f1, %f1, %fs;
    shr.u32 %r_tmp0, %r_nib, 8; and.b32 %r_tmp0, %r_tmp0, 15; shl.b32 %r_tmp0, %r_tmp0, 2; cvt.u64.u32 %rd_t, %r_tmp0; add.u64 %rd_t, %rd_lut, %rd_t; ld.shared.f32 %f2, [%rd_t]; mul.rn.f32 %f2, %f2, %fs; shr.u32 %r_tmp0, %r_nib, 12; and.b32 %r_tmp0, %r_tmp0, 15; shl.b32 %r_tmp0, %r_tmp0, 2; cvt.u64.u32 %rd_t, %r_tmp0; add.u64 %rd_t, %rd_lut, %rd_t; ld.shared.f32 %f3, [%rd_t]; mul.rn.f32 %f3, %f3, %fs;
    shr.u32 %r_tmp0, %r_nib, 16; and.b32 %r_tmp0, %r_tmp0, 15; shl.b32 %r_tmp0, %r_tmp0, 2; cvt.u64.u32 %rd_t, %r_tmp0; add.u64 %rd_t, %rd_lut, %rd_t; ld.shared.f32 %f4, [%rd_t]; mul.rn.f32 %f4, %f4, %fs; shr.u32 %r_tmp0, %r_nib, 20; and.b32 %r_tmp0, %r_tmp0, 15; shl.b32 %r_tmp0, %r_tmp0, 2; cvt.u64.u32 %rd_t, %r_tmp0; add.u64 %rd_t, %rd_lut, %rd_t; ld.shared.f32 %f5, [%rd_t]; mul.rn.f32 %f5, %f5, %fs;
    shr.u32 %r_tmp0, %r_nib, 24; and.b32 %r_tmp0, %r_tmp0, 15; shl.b32 %r_tmp0, %r_tmp0, 2; cvt.u64.u32 %rd_t, %r_tmp0; add.u64 %rd_t, %rd_lut, %rd_t; ld.shared.f32 %f6, [%rd_t]; mul.rn.f32 %f6, %f6, %fs; shr.u32 %r_tmp0, %r_nib, 28; and.b32 %r_tmp0, %r_tmp0, 15; shl.b32 %r_tmp0, %r_tmp0, 2; cvt.u64.u32 %rd_t, %r_tmp0; add.u64 %rd_t, %rd_lut, %rd_t; ld.shared.f32 %f7, [%rd_t]; mul.rn.f32 %f7, %f7, %fs;
    cvt.rn.bf16x2.f32 %hb0, %f1, %f0; cvt.rn.bf16x2.f32 %hb1, %f3, %f2; cvt.rn.bf16x2.f32 %hb2, %f5, %f4; cvt.rn.bf16x2.f32 %hb3, %f7, %f6; st.shared.v4.b32 [%rd_swg + 0], {%hb0, %hb1, %hb2, %hb3};
    add.u64 %rd18, %rd18, %rd_ws16; add.u64 %rd19, %rd19, %rd_ss16;
    ld.global.nc.u32 %r_nib, [%rd18]; ld.global.nc.u8 %r_sc, [%rd19]; cvt.u16.u32 %h0, %r_sc; cvt.rn.f16x2.e4m3x2 %h2, %h0; mov.b32 {%h0, %h1}, %h2; cvt.f32.f16 %fs, %h0;
    and.b32 %r_tmp0, %r_nib, 15; shl.b32 %r_tmp0, %r_tmp0, 2; cvt.u64.u32 %rd_t, %r_tmp0; add.u64 %rd_t, %rd_lut, %rd_t; ld.shared.f32 %f0, [%rd_t]; mul.rn.f32 %f0, %f0, %fs; shr.u32 %r_tmp0, %r_nib, 4; and.b32 %r_tmp0, %r_tmp0, 15; shl.b32 %r_tmp0, %r_tmp0, 2; cvt.u64.u32 %rd_t, %r_tmp0; add.u64 %rd_t, %rd_lut, %rd_t; ld.shared.f32 %f1, [%rd_t]; mul.rn.f32 %f1, %f1, %fs;
    shr.u32 %r_tmp0, %r_nib, 8; and.b32 %r_tmp0, %r_tmp0, 15; shl.b32 %r_tmp0, %r_tmp0, 2; cvt.u64.u32 %rd_t, %r_tmp0; add.u64 %rd_t, %rd_lut, %rd_t; ld.shared.f32 %f2, [%rd_t]; mul.rn.f32 %f2, %f2, %fs; shr.u32 %r_tmp0, %r_nib, 12; and.b32 %r_tmp0, %r_tmp0, 15; shl.b32 %r_tmp0, %r_tmp0, 2; cvt.u64.u32 %rd_t, %r_tmp0; add.u64 %rd_t, %rd_lut, %rd_t; ld.shared.f32 %f3, [%rd_t]; mul.rn.f32 %f3, %f3, %fs;
    shr.u32 %r_tmp0, %r_nib, 16; and.b32 %r_tmp0, %r_tmp0, 15; shl.b32 %r_tmp0, %r_tmp0, 2; cvt.u64.u32 %rd_t, %r_tmp0; add.u64 %rd_t, %rd_lut, %rd_t; ld.shared.f32 %f4, [%rd_t]; mul.rn.f32 %f4, %f4, %fs; shr.u32 %r_tmp0, %r_nib, 20; and.b32 %r_tmp0, %r_tmp0, 15; shl.b32 %r_tmp0, %r_tmp0, 2; cvt.u64.u32 %rd_t, %r_tmp0; add.u64 %rd_t, %rd_lut, %rd_t; ld.shared.f32 %f5, [%rd_t]; mul.rn.f32 %f5, %f5, %fs;
    shr.u32 %r_tmp0, %r_nib, 24; and.b32 %r_tmp0, %r_tmp0, 15; shl.b32 %r_tmp0, %r_tmp0, 2; cvt.u64.u32 %rd_t, %r_tmp0; add.u64 %rd_t, %rd_lut, %rd_t; ld.shared.f32 %f6, [%rd_t]; mul.rn.f32 %f6, %f6, %fs; shr.u32 %r_tmp0, %r_nib, 28; and.b32 %r_tmp0, %r_tmp0, 15; shl.b32 %r_tmp0, %r_tmp0, 2; cvt.u64.u32 %rd_t, %r_tmp0; add.u64 %rd_t, %rd_lut, %rd_t; ld.shared.f32 %f7, [%rd_t]; mul.rn.f32 %f7, %f7, %fs;
    cvt.rn.bf16x2.f32 %hb0, %f1, %f0; cvt.rn.bf16x2.f32 %hb1, %f3, %f2; cvt.rn.bf16x2.f32 %hb2, %f5, %f4; cvt.rn.bf16x2.f32 %hb3, %f7, %f6; st.shared.v4.b32 [%rd_swg + 2048], {%hb0, %hb1, %hb2, %hb3};
    add.u64 %rd18, %rd18, %rd_ws16; add.u64 %rd19, %rd19, %rd_ss16;
    ld.global.nc.u32 %r_nib, [%rd18]; ld.global.nc.u8 %r_sc, [%rd19]; cvt.u16.u32 %h0, %r_sc; cvt.rn.f16x2.e4m3x2 %h2, %h0; mov.b32 {%h0, %h1}, %h2; cvt.f32.f16 %fs, %h0;
    and.b32 %r_tmp0, %r_nib, 15; shl.b32 %r_tmp0, %r_tmp0, 2; cvt.u64.u32 %rd_t, %r_tmp0; add.u64 %rd_t, %rd_lut, %rd_t; ld.shared.f32 %f0, [%rd_t]; mul.rn.f32 %f0, %f0, %fs; shr.u32 %r_tmp0, %r_nib, 4; and.b32 %r_tmp0, %r_tmp0, 15; shl.b32 %r_tmp0, %r_tmp0, 2; cvt.u64.u32 %rd_t, %r_tmp0; add.u64 %rd_t, %rd_lut, %rd_t; ld.shared.f32 %f1, [%rd_t]; mul.rn.f32 %f1, %f1, %fs;
    shr.u32 %r_tmp0, %r_nib, 8; and.b32 %r_tmp0, %r_tmp0, 15; shl.b32 %r_tmp0, %r_tmp0, 2; cvt.u64.u32 %rd_t, %r_tmp0; add.u64 %rd_t, %rd_lut, %rd_t; ld.shared.f32 %f2, [%rd_t]; mul.rn.f32 %f2, %f2, %fs; shr.u32 %r_tmp0, %r_nib, 12; and.b32 %r_tmp0, %r_tmp0, 15; shl.b32 %r_tmp0, %r_tmp0, 2; cvt.u64.u32 %rd_t, %r_tmp0; add.u64 %rd_t, %rd_lut, %rd_t; ld.shared.f32 %f3, [%rd_t]; mul.rn.f32 %f3, %f3, %fs;
    shr.u32 %r_tmp0, %r_nib, 16; and.b32 %r_tmp0, %r_tmp0, 15; shl.b32 %r_tmp0, %r_tmp0, 2; cvt.u64.u32 %rd_t, %r_tmp0; add.u64 %rd_t, %rd_lut, %rd_t; ld.shared.f32 %f4, [%rd_t]; mul.rn.f32 %f4, %f4, %fs; shr.u32 %r_tmp0, %r_nib, 20; and.b32 %r_tmp0, %r_tmp0, 15; shl.b32 %r_tmp0, %r_tmp0, 2; cvt.u64.u32 %rd_t, %r_tmp0; add.u64 %rd_t, %rd_lut, %rd_t; ld.shared.f32 %f5, [%rd_t]; mul.rn.f32 %f5, %f5, %fs;
    shr.u32 %r_tmp0, %r_nib, 24; and.b32 %r_tmp0, %r_tmp0, 15; shl.b32 %r_tmp0, %r_tmp0, 2; cvt.u64.u32 %rd_t, %r_tmp0; add.u64 %rd_t, %rd_lut, %rd_t; ld.shared.f32 %f6, [%rd_t]; mul.rn.f32 %f6, %f6, %fs; shr.u32 %r_tmp0, %r_nib, 28; and.b32 %r_tmp0, %r_tmp0, 15; shl.b32 %r_tmp0, %r_tmp0, 2; cvt.u64.u32 %rd_t, %r_tmp0; add.u64 %rd_t, %rd_lut, %rd_t; ld.shared.f32 %f7, [%rd_t]; mul.rn.f32 %f7, %f7, %fs;
    cvt.rn.bf16x2.f32 %hb0, %f1, %f0; cvt.rn.bf16x2.f32 %hb1, %f3, %f2; cvt.rn.bf16x2.f32 %hb2, %f5, %f4; cvt.rn.bf16x2.f32 %hb3, %f7, %f6; st.shared.v4.b32 [%rd_swg + 4096], {%hb0, %hb1, %hb2, %hb3};
    add.u64 %rd18, %rd18, %rd_ws16; add.u64 %rd19, %rd19, %rd_ss16;
    ld.global.nc.u32 %r_nib, [%rd18]; ld.global.nc.u8 %r_sc, [%rd19]; cvt.u16.u32 %h0, %r_sc; cvt.rn.f16x2.e4m3x2 %h2, %h0; mov.b32 {%h0, %h1}, %h2; cvt.f32.f16 %fs, %h0;
    and.b32 %r_tmp0, %r_nib, 15; shl.b32 %r_tmp0, %r_tmp0, 2; cvt.u64.u32 %rd_t, %r_tmp0; add.u64 %rd_t, %rd_lut, %rd_t; ld.shared.f32 %f0, [%rd_t]; mul.rn.f32 %f0, %f0, %fs; shr.u32 %r_tmp0, %r_nib, 4; and.b32 %r_tmp0, %r_tmp0, 15; shl.b32 %r_tmp0, %r_tmp0, 2; cvt.u64.u32 %rd_t, %r_tmp0; add.u64 %rd_t, %rd_lut, %rd_t; ld.shared.f32 %f1, [%rd_t]; mul.rn.f32 %f1, %f1, %fs;
    shr.u32 %r_tmp0, %r_nib, 8; and.b32 %r_tmp0, %r_tmp0, 15; shl.b32 %r_tmp0, %r_tmp0, 2; cvt.u64.u32 %rd_t, %r_tmp0; add.u64 %rd_t, %rd_lut, %rd_t; ld.shared.f32 %f2, [%rd_t]; mul.rn.f32 %f2, %f2, %fs; shr.u32 %r_tmp0, %r_nib, 12; and.b32 %r_tmp0, %r_tmp0, 15; shl.b32 %r_tmp0, %r_tmp0, 2; cvt.u64.u32 %rd_t, %r_tmp0; add.u64 %rd_t, %rd_lut, %rd_t; ld.shared.f32 %f3, [%rd_t]; mul.rn.f32 %f3, %f3, %fs;
    shr.u32 %r_tmp0, %r_nib, 16; and.b32 %r_tmp0, %r_tmp0, 15; shl.b32 %r_tmp0, %r_tmp0, 2; cvt.u64.u32 %rd_t, %r_tmp0; add.u64 %rd_t, %rd_lut, %rd_t; ld.shared.f32 %f4, [%rd_t]; mul.rn.f32 %f4, %f4, %fs; shr.u32 %r_tmp0, %r_nib, 20; and.b32 %r_tmp0, %r_tmp0, 15; shl.b32 %r_tmp0, %r_tmp0, 2; cvt.u64.u32 %rd_t, %r_tmp0; add.u64 %rd_t, %rd_lut, %rd_t; ld.shared.f32 %f5, [%rd_t]; mul.rn.f32 %f5, %f5, %fs;
    shr.u32 %r_tmp0, %r_nib, 24; and.b32 %r_tmp0, %r_tmp0, 15; shl.b32 %r_tmp0, %r_tmp0, 2; cvt.u64.u32 %rd_t, %r_tmp0; add.u64 %rd_t, %rd_lut, %rd_t; ld.shared.f32 %f6, [%rd_t]; mul.rn.f32 %f6, %f6, %fs; shr.u32 %r_tmp0, %r_nib, 28; and.b32 %r_tmp0, %r_tmp0, 15; shl.b32 %r_tmp0, %r_tmp0, 2; cvt.u64.u32 %rd_t, %r_tmp0; add.u64 %rd_t, %rd_lut, %rd_t; ld.shared.f32 %f7, [%rd_t]; mul.rn.f32 %f7, %f7, %fs;
    cvt.rn.bf16x2.f32 %hb0, %f1, %f0; cvt.rn.bf16x2.f32 %hb1, %f3, %f2; cvt.rn.bf16x2.f32 %hb2, %f5, %f4; cvt.rn.bf16x2.f32 %hb3, %f7, %f6; st.shared.v4.b32 [%rd_swg + 6144], {%hb0, %hb1, %hb2, %hb3};
    add.u64 %rd18, %rd_uw0, %rd_kw; add.u64 %rd19, %rd_us0, %rd_ks;
    ld.global.nc.u32 %r_nib, [%rd18]; ld.global.nc.u8 %r_sc, [%rd19]; cvt.u16.u32 %h0, %r_sc; cvt.rn.f16x2.e4m3x2 %h2, %h0; mov.b32 {%h0, %h1}, %h2; cvt.f32.f16 %fs, %h0;
    and.b32 %r_tmp0, %r_nib, 15; shl.b32 %r_tmp0, %r_tmp0, 2; cvt.u64.u32 %rd_t, %r_tmp0; add.u64 %rd_t, %rd_lut, %rd_t; ld.shared.f32 %f0, [%rd_t]; mul.rn.f32 %f0, %f0, %fs; shr.u32 %r_tmp0, %r_nib, 4; and.b32 %r_tmp0, %r_tmp0, 15; shl.b32 %r_tmp0, %r_tmp0, 2; cvt.u64.u32 %rd_t, %r_tmp0; add.u64 %rd_t, %rd_lut, %rd_t; ld.shared.f32 %f1, [%rd_t]; mul.rn.f32 %f1, %f1, %fs;
    shr.u32 %r_tmp0, %r_nib, 8; and.b32 %r_tmp0, %r_tmp0, 15; shl.b32 %r_tmp0, %r_tmp0, 2; cvt.u64.u32 %rd_t, %r_tmp0; add.u64 %rd_t, %rd_lut, %rd_t; ld.shared.f32 %f2, [%rd_t]; mul.rn.f32 %f2, %f2, %fs; shr.u32 %r_tmp0, %r_nib, 12; and.b32 %r_tmp0, %r_tmp0, 15; shl.b32 %r_tmp0, %r_tmp0, 2; cvt.u64.u32 %rd_t, %r_tmp0; add.u64 %rd_t, %rd_lut, %rd_t; ld.shared.f32 %f3, [%rd_t]; mul.rn.f32 %f3, %f3, %fs;
    shr.u32 %r_tmp0, %r_nib, 16; and.b32 %r_tmp0, %r_tmp0, 15; shl.b32 %r_tmp0, %r_tmp0, 2; cvt.u64.u32 %rd_t, %r_tmp0; add.u64 %rd_t, %rd_lut, %rd_t; ld.shared.f32 %f4, [%rd_t]; mul.rn.f32 %f4, %f4, %fs; shr.u32 %r_tmp0, %r_nib, 20; and.b32 %r_tmp0, %r_tmp0, 15; shl.b32 %r_tmp0, %r_tmp0, 2; cvt.u64.u32 %rd_t, %r_tmp0; add.u64 %rd_t, %rd_lut, %rd_t; ld.shared.f32 %f5, [%rd_t]; mul.rn.f32 %f5, %f5, %fs;
    shr.u32 %r_tmp0, %r_nib, 24; and.b32 %r_tmp0, %r_tmp0, 15; shl.b32 %r_tmp0, %r_tmp0, 2; cvt.u64.u32 %rd_t, %r_tmp0; add.u64 %rd_t, %rd_lut, %rd_t; ld.shared.f32 %f6, [%rd_t]; mul.rn.f32 %f6, %f6, %fs; shr.u32 %r_tmp0, %r_nib, 28; and.b32 %r_tmp0, %r_tmp0, 15; shl.b32 %r_tmp0, %r_tmp0, 2; cvt.u64.u32 %rd_t, %r_tmp0; add.u64 %rd_t, %rd_lut, %rd_t; ld.shared.f32 %f7, [%rd_t]; mul.rn.f32 %f7, %f7, %fs;
    cvt.rn.bf16x2.f32 %hb0, %f1, %f0; cvt.rn.bf16x2.f32 %hb1, %f3, %f2; cvt.rn.bf16x2.f32 %hb2, %f5, %f4; cvt.rn.bf16x2.f32 %hb3, %f7, %f6; st.shared.v4.b32 [%rd_swu + 0], {%hb0, %hb1, %hb2, %hb3};
    add.u64 %rd18, %rd18, %rd_ws16; add.u64 %rd19, %rd19, %rd_ss16;
    ld.global.nc.u32 %r_nib, [%rd18]; ld.global.nc.u8 %r_sc, [%rd19]; cvt.u16.u32 %h0, %r_sc; cvt.rn.f16x2.e4m3x2 %h2, %h0; mov.b32 {%h0, %h1}, %h2; cvt.f32.f16 %fs, %h0;
    and.b32 %r_tmp0, %r_nib, 15; shl.b32 %r_tmp0, %r_tmp0, 2; cvt.u64.u32 %rd_t, %r_tmp0; add.u64 %rd_t, %rd_lut, %rd_t; ld.shared.f32 %f0, [%rd_t]; mul.rn.f32 %f0, %f0, %fs; shr.u32 %r_tmp0, %r_nib, 4; and.b32 %r_tmp0, %r_tmp0, 15; shl.b32 %r_tmp0, %r_tmp0, 2; cvt.u64.u32 %rd_t, %r_tmp0; add.u64 %rd_t, %rd_lut, %rd_t; ld.shared.f32 %f1, [%rd_t]; mul.rn.f32 %f1, %f1, %fs;
    shr.u32 %r_tmp0, %r_nib, 8; and.b32 %r_tmp0, %r_tmp0, 15; shl.b32 %r_tmp0, %r_tmp0, 2; cvt.u64.u32 %rd_t, %r_tmp0; add.u64 %rd_t, %rd_lut, %rd_t; ld.shared.f32 %f2, [%rd_t]; mul.rn.f32 %f2, %f2, %fs; shr.u32 %r_tmp0, %r_nib, 12; and.b32 %r_tmp0, %r_tmp0, 15; shl.b32 %r_tmp0, %r_tmp0, 2; cvt.u64.u32 %rd_t, %r_tmp0; add.u64 %rd_t, %rd_lut, %rd_t; ld.shared.f32 %f3, [%rd_t]; mul.rn.f32 %f3, %f3, %fs;
    shr.u32 %r_tmp0, %r_nib, 16; and.b32 %r_tmp0, %r_tmp0, 15; shl.b32 %r_tmp0, %r_tmp0, 2; cvt.u64.u32 %rd_t, %r_tmp0; add.u64 %rd_t, %rd_lut, %rd_t; ld.shared.f32 %f4, [%rd_t]; mul.rn.f32 %f4, %f4, %fs; shr.u32 %r_tmp0, %r_nib, 20; and.b32 %r_tmp0, %r_tmp0, 15; shl.b32 %r_tmp0, %r_tmp0, 2; cvt.u64.u32 %rd_t, %r_tmp0; add.u64 %rd_t, %rd_lut, %rd_t; ld.shared.f32 %f5, [%rd_t]; mul.rn.f32 %f5, %f5, %fs;
    shr.u32 %r_tmp0, %r_nib, 24; and.b32 %r_tmp0, %r_tmp0, 15; shl.b32 %r_tmp0, %r_tmp0, 2; cvt.u64.u32 %rd_t, %r_tmp0; add.u64 %rd_t, %rd_lut, %rd_t; ld.shared.f32 %f6, [%rd_t]; mul.rn.f32 %f6, %f6, %fs; shr.u32 %r_tmp0, %r_nib, 28; and.b32 %r_tmp0, %r_tmp0, 15; shl.b32 %r_tmp0, %r_tmp0, 2; cvt.u64.u32 %rd_t, %r_tmp0; add.u64 %rd_t, %rd_lut, %rd_t; ld.shared.f32 %f7, [%rd_t]; mul.rn.f32 %f7, %f7, %fs;
    cvt.rn.bf16x2.f32 %hb0, %f1, %f0; cvt.rn.bf16x2.f32 %hb1, %f3, %f2; cvt.rn.bf16x2.f32 %hb2, %f5, %f4; cvt.rn.bf16x2.f32 %hb3, %f7, %f6; st.shared.v4.b32 [%rd_swu + 2048], {%hb0, %hb1, %hb2, %hb3};
    add.u64 %rd18, %rd18, %rd_ws16; add.u64 %rd19, %rd19, %rd_ss16;
    ld.global.nc.u32 %r_nib, [%rd18]; ld.global.nc.u8 %r_sc, [%rd19]; cvt.u16.u32 %h0, %r_sc; cvt.rn.f16x2.e4m3x2 %h2, %h0; mov.b32 {%h0, %h1}, %h2; cvt.f32.f16 %fs, %h0;
    and.b32 %r_tmp0, %r_nib, 15; shl.b32 %r_tmp0, %r_tmp0, 2; cvt.u64.u32 %rd_t, %r_tmp0; add.u64 %rd_t, %rd_lut, %rd_t; ld.shared.f32 %f0, [%rd_t]; mul.rn.f32 %f0, %f0, %fs; shr.u32 %r_tmp0, %r_nib, 4; and.b32 %r_tmp0, %r_tmp0, 15; shl.b32 %r_tmp0, %r_tmp0, 2; cvt.u64.u32 %rd_t, %r_tmp0; add.u64 %rd_t, %rd_lut, %rd_t; ld.shared.f32 %f1, [%rd_t]; mul.rn.f32 %f1, %f1, %fs;
    shr.u32 %r_tmp0, %r_nib, 8; and.b32 %r_tmp0, %r_tmp0, 15; shl.b32 %r_tmp0, %r_tmp0, 2; cvt.u64.u32 %rd_t, %r_tmp0; add.u64 %rd_t, %rd_lut, %rd_t; ld.shared.f32 %f2, [%rd_t]; mul.rn.f32 %f2, %f2, %fs; shr.u32 %r_tmp0, %r_nib, 12; and.b32 %r_tmp0, %r_tmp0, 15; shl.b32 %r_tmp0, %r_tmp0, 2; cvt.u64.u32 %rd_t, %r_tmp0; add.u64 %rd_t, %rd_lut, %rd_t; ld.shared.f32 %f3, [%rd_t]; mul.rn.f32 %f3, %f3, %fs;
    shr.u32 %r_tmp0, %r_nib, 16; and.b32 %r_tmp0, %r_tmp0, 15; shl.b32 %r_tmp0, %r_tmp0, 2; cvt.u64.u32 %rd_t, %r_tmp0; add.u64 %rd_t, %rd_lut, %rd_t; ld.shared.f32 %f4, [%rd_t]; mul.rn.f32 %f4, %f4, %fs; shr.u32 %r_tmp0, %r_nib, 20; and.b32 %r_tmp0, %r_tmp0, 15; shl.b32 %r_tmp0, %r_tmp0, 2; cvt.u64.u32 %rd_t, %r_tmp0; add.u64 %rd_t, %rd_lut, %rd_t; ld.shared.f32 %f5, [%rd_t]; mul.rn.f32 %f5, %f5, %fs;
    shr.u32 %r_tmp0, %r_nib, 24; and.b32 %r_tmp0, %r_tmp0, 15; shl.b32 %r_tmp0, %r_tmp0, 2; cvt.u64.u32 %rd_t, %r_tmp0; add.u64 %rd_t, %rd_lut, %rd_t; ld.shared.f32 %f6, [%rd_t]; mul.rn.f32 %f6, %f6, %fs; shr.u32 %r_tmp0, %r_nib, 28; and.b32 %r_tmp0, %r_tmp0, 15; shl.b32 %r_tmp0, %r_tmp0, 2; cvt.u64.u32 %rd_t, %r_tmp0; add.u64 %rd_t, %rd_lut, %rd_t; ld.shared.f32 %f7, [%rd_t]; mul.rn.f32 %f7, %f7, %fs;
    cvt.rn.bf16x2.f32 %hb0, %f1, %f0; cvt.rn.bf16x2.f32 %hb1, %f3, %f2; cvt.rn.bf16x2.f32 %hb2, %f5, %f4; cvt.rn.bf16x2.f32 %hb3, %f7, %f6; st.shared.v4.b32 [%rd_swu + 4096], {%hb0, %hb1, %hb2, %hb3};
    add.u64 %rd18, %rd18, %rd_ws16; add.u64 %rd19, %rd19, %rd_ss16;
    ld.global.nc.u32 %r_nib, [%rd18]; ld.global.nc.u8 %r_sc, [%rd19]; cvt.u16.u32 %h0, %r_sc; cvt.rn.f16x2.e4m3x2 %h2, %h0; mov.b32 {%h0, %h1}, %h2; cvt.f32.f16 %fs, %h0;
    and.b32 %r_tmp0, %r_nib, 15; shl.b32 %r_tmp0, %r_tmp0, 2; cvt.u64.u32 %rd_t, %r_tmp0; add.u64 %rd_t, %rd_lut, %rd_t; ld.shared.f32 %f0, [%rd_t]; mul.rn.f32 %f0, %f0, %fs; shr.u32 %r_tmp0, %r_nib, 4; and.b32 %r_tmp0, %r_tmp0, 15; shl.b32 %r_tmp0, %r_tmp0, 2; cvt.u64.u32 %rd_t, %r_tmp0; add.u64 %rd_t, %rd_lut, %rd_t; ld.shared.f32 %f1, [%rd_t]; mul.rn.f32 %f1, %f1, %fs;
    shr.u32 %r_tmp0, %r_nib, 8; and.b32 %r_tmp0, %r_tmp0, 15; shl.b32 %r_tmp0, %r_tmp0, 2; cvt.u64.u32 %rd_t, %r_tmp0; add.u64 %rd_t, %rd_lut, %rd_t; ld.shared.f32 %f2, [%rd_t]; mul.rn.f32 %f2, %f2, %fs; shr.u32 %r_tmp0, %r_nib, 12; and.b32 %r_tmp0, %r_tmp0, 15; shl.b32 %r_tmp0, %r_tmp0, 2; cvt.u64.u32 %rd_t, %r_tmp0; add.u64 %rd_t, %rd_lut, %rd_t; ld.shared.f32 %f3, [%rd_t]; mul.rn.f32 %f3, %f3, %fs;
    shr.u32 %r_tmp0, %r_nib, 16; and.b32 %r_tmp0, %r_tmp0, 15; shl.b32 %r_tmp0, %r_tmp0, 2; cvt.u64.u32 %rd_t, %r_tmp0; add.u64 %rd_t, %rd_lut, %rd_t; ld.shared.f32 %f4, [%rd_t]; mul.rn.f32 %f4, %f4, %fs; shr.u32 %r_tmp0, %r_nib, 20; and.b32 %r_tmp0, %r_tmp0, 15; shl.b32 %r_tmp0, %r_tmp0, 2; cvt.u64.u32 %rd_t, %r_tmp0; add.u64 %rd_t, %rd_lut, %rd_t; ld.shared.f32 %f5, [%rd_t]; mul.rn.f32 %f5, %f5, %fs;
    shr.u32 %r_tmp0, %r_nib, 24; and.b32 %r_tmp0, %r_tmp0, 15; shl.b32 %r_tmp0, %r_tmp0, 2; cvt.u64.u32 %rd_t, %r_tmp0; add.u64 %rd_t, %rd_lut, %rd_t; ld.shared.f32 %f6, [%rd_t]; mul.rn.f32 %f6, %f6, %fs; shr.u32 %r_tmp0, %r_nib, 28; and.b32 %r_tmp0, %r_tmp0, 15; shl.b32 %r_tmp0, %r_tmp0, 2; cvt.u64.u32 %rd_t, %r_tmp0; add.u64 %rd_t, %rd_lut, %rd_t; ld.shared.f32 %f7, [%rd_t]; mul.rn.f32 %f7, %f7, %fs;
    cvt.rn.bf16x2.f32 %hb0, %f1, %f0; cvt.rn.bf16x2.f32 %hb1, %f3, %f2; cvt.rn.bf16x2.f32 %hb2, %f5, %f4; cvt.rn.bf16x2.f32 %hb3, %f7, %f6; st.shared.v4.b32 [%rd_swu + 6144], {%hb0, %hb1, %hb2, %hb3};
    bar.sync 0; fence.proxy.async.shared::cta;
    wgmma.fence.sync.aligned;
    wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%fg0,%fg1,%fg2,%fg3,%fg4,%fg5,%fg6,%fg7,%fg8,%fg9,%fg10,%fg11,%fg12,%fg13,%fg14,%fg15,%fg16,%fg17,%fg18,%fg19,%fg20,%fg21,%fg22,%fg23,%fg24,%fg25,%fg26,%fg27,%fg28,%fg29,%fg30,%fg31}, %rd_da, %rd_dg, 1, 1, 1, 0, 0;
    add.u64 %rd_ta, %rd_da, 2; add.u64 %rd_tb, %rd_dg, 2;
    wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%fg0,%fg1,%fg2,%fg3,%fg4,%fg5,%fg6,%fg7,%fg8,%fg9,%fg10,%fg11,%fg12,%fg13,%fg14,%fg15,%fg16,%fg17,%fg18,%fg19,%fg20,%fg21,%fg22,%fg23,%fg24,%fg25,%fg26,%fg27,%fg28,%fg29,%fg30,%fg31}, %rd_ta, %rd_tb, 1, 1, 1, 0, 0;
    add.u64 %rd_ta, %rd_da, 4; add.u64 %rd_tb, %rd_dg, 4;
    wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%fg0,%fg1,%fg2,%fg3,%fg4,%fg5,%fg6,%fg7,%fg8,%fg9,%fg10,%fg11,%fg12,%fg13,%fg14,%fg15,%fg16,%fg17,%fg18,%fg19,%fg20,%fg21,%fg22,%fg23,%fg24,%fg25,%fg26,%fg27,%fg28,%fg29,%fg30,%fg31}, %rd_ta, %rd_tb, 1, 1, 1, 0, 0;
    add.u64 %rd_ta, %rd_da, 6; add.u64 %rd_tb, %rd_dg, 6;
    wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%fg0,%fg1,%fg2,%fg3,%fg4,%fg5,%fg6,%fg7,%fg8,%fg9,%fg10,%fg11,%fg12,%fg13,%fg14,%fg15,%fg16,%fg17,%fg18,%fg19,%fg20,%fg21,%fg22,%fg23,%fg24,%fg25,%fg26,%fg27,%fg28,%fg29,%fg30,%fg31}, %rd_ta, %rd_tb, 1, 1, 1, 0, 0;
    wgmma.commit_group.sync.aligned;
    wgmma.fence.sync.aligned;
    wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%fu0,%fu1,%fu2,%fu3,%fu4,%fu5,%fu6,%fu7,%fu8,%fu9,%fu10,%fu11,%fu12,%fu13,%fu14,%fu15,%fu16,%fu17,%fu18,%fu19,%fu20,%fu21,%fu22,%fu23,%fu24,%fu25,%fu26,%fu27,%fu28,%fu29,%fu30,%fu31}, %rd_da, %rd_du, 1, 1, 1, 0, 0;
    add.u64 %rd_ta, %rd_da, 2; add.u64 %rd_tb, %rd_du, 2;
    wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%fu0,%fu1,%fu2,%fu3,%fu4,%fu5,%fu6,%fu7,%fu8,%fu9,%fu10,%fu11,%fu12,%fu13,%fu14,%fu15,%fu16,%fu17,%fu18,%fu19,%fu20,%fu21,%fu22,%fu23,%fu24,%fu25,%fu26,%fu27,%fu28,%fu29,%fu30,%fu31}, %rd_ta, %rd_tb, 1, 1, 1, 0, 0;
    add.u64 %rd_ta, %rd_da, 4; add.u64 %rd_tb, %rd_du, 4;
    wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%fu0,%fu1,%fu2,%fu3,%fu4,%fu5,%fu6,%fu7,%fu8,%fu9,%fu10,%fu11,%fu12,%fu13,%fu14,%fu15,%fu16,%fu17,%fu18,%fu19,%fu20,%fu21,%fu22,%fu23,%fu24,%fu25,%fu26,%fu27,%fu28,%fu29,%fu30,%fu31}, %rd_ta, %rd_tb, 1, 1, 1, 0, 0;
    add.u64 %rd_ta, %rd_da, 6; add.u64 %rd_tb, %rd_du, 6;
    wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%fu0,%fu1,%fu2,%fu3,%fu4,%fu5,%fu6,%fu7,%fu8,%fu9,%fu10,%fu11,%fu12,%fu13,%fu14,%fu15,%fu16,%fu17,%fu18,%fu19,%fu20,%fu21,%fu22,%fu23,%fu24,%fu25,%fu26,%fu27,%fu28,%fu29,%fu30,%fu31}, %rd_ta, %rd_tb, 1, 1, 1, 0, 0;
    wgmma.commit_group.sync.aligned;
    wgmma.wait_group.sync.aligned 0; bar.sync 0;
    add.u32 %r28, %r28, 1; add.u64 %rd_kfx, %rd_kfx, 256;
    add.u64 %rd_kw, %rd_kw, 32; add.u64 %rd_ks, %rd_ks, 4; bra L_N4GU_KB;
L_N4GU_EPI:
    ld.param.f32 %fgcap, [p_gcap]; ld.param.f32 %fucap, [p_ucap];
    setp.gt.f32 %p9, %fgcap, 0.0;
    shl.b32 %r23, %r2, 4; add.u32 %r23, %r23, %r4; add.u32 %r24, %r23, 8;
    setp.lt.u32 %p0, %r23, %r37; setp.lt.u32 %p1, %r24, %r37;
    min.u32 %r23, %r23, %r38; min.u32 %r24, %r24, %r38;
    add.u32 %r23, %r43, %r23; add.u32 %r24, %r43, %r24;
    shl.b32 %r26, %r5, 1; add.u32 %r26, %r6, %r26; cvt.u64.u32 %rd9, %r26;
    mul.wide.u32 %rd_o0, %r23, %r11; add.u64 %rd_o0, %rd_o0, %rd9; shl.b64 %rd_o0, %rd_o0, 2; add.u64 %rd_o0, %rd5, %rd_o0;
    mul.wide.u32 %rd_o1, %r24, %r11; add.u64 %rd_o1, %rd_o1, %rd9; shl.b64 %rd_o1, %rd_o1, 2; add.u64 %rd_o1, %rd5, %rd_o1;
    mul.rn.f32 %fg0, %fg0, %fs2g; mul.rn.f32 %fu0, %fu0, %fs2u; mul.rn.f32 %ft0, %fg0, 0fBFB8AA3B; ex2.approx.f32 %ft0, %ft0; add.rn.f32 %ft0, %ft0, 1.0; rcp.approx.f32 %ft0, %ft0; @!%p9 bra L_N4GU_NC0;
    div.rn.f32 %ft1, %fg0, %fgcap; abs.f32 %ft2, %ft1; mul.rn.f32 %ft2, %ft2, 0fC038AA3B; ex2.approx.f32 %ft2, %ft2; sub.rn.f32 %ft3, 1.0, %ft2; add.rn.f32 %ft4, 1.0, %ft2; div.rn.f32 %ft3, %ft3, %ft4; setp.lt.f32 %p5, %ft1, 0.0; neg.f32 %ft4, %ft3; selp.f32 %ft3, %ft4, %ft3, %p5; mul.rn.f32 %fg0, %ft3, %fgcap;
    div.rn.f32 %ft1, %fu0, %fucap; abs.f32 %ft2, %ft1; mul.rn.f32 %ft2, %ft2, 0fC038AA3B; ex2.approx.f32 %ft2, %ft2; sub.rn.f32 %ft3, 1.0, %ft2; add.rn.f32 %ft4, 1.0, %ft2; div.rn.f32 %ft3, %ft3, %ft4; setp.lt.f32 %p5, %ft1, 0.0; neg.f32 %ft4, %ft3; selp.f32 %ft3, %ft4, %ft3, %p5; mul.rn.f32 %fu0, %ft3, %fucap;
L_N4GU_NC0: mul.rn.f32 %fg0, %fg0, %ft0; mul.rn.f32 %fg0, %fg0, %fu0;
    mul.rn.f32 %fg1, %fg1, %fs2g; mul.rn.f32 %fu1, %fu1, %fs2u; mul.rn.f32 %ft0, %fg1, 0fBFB8AA3B; ex2.approx.f32 %ft0, %ft0; add.rn.f32 %ft0, %ft0, 1.0; rcp.approx.f32 %ft0, %ft0; @!%p9 bra L_N4GU_NC1;
    div.rn.f32 %ft1, %fg1, %fgcap; abs.f32 %ft2, %ft1; mul.rn.f32 %ft2, %ft2, 0fC038AA3B; ex2.approx.f32 %ft2, %ft2; sub.rn.f32 %ft3, 1.0, %ft2; add.rn.f32 %ft4, 1.0, %ft2; div.rn.f32 %ft3, %ft3, %ft4; setp.lt.f32 %p5, %ft1, 0.0; neg.f32 %ft4, %ft3; selp.f32 %ft3, %ft4, %ft3, %p5; mul.rn.f32 %fg1, %ft3, %fgcap;
    div.rn.f32 %ft1, %fu1, %fucap; abs.f32 %ft2, %ft1; mul.rn.f32 %ft2, %ft2, 0fC038AA3B; ex2.approx.f32 %ft2, %ft2; sub.rn.f32 %ft3, 1.0, %ft2; add.rn.f32 %ft4, 1.0, %ft2; div.rn.f32 %ft3, %ft3, %ft4; setp.lt.f32 %p5, %ft1, 0.0; neg.f32 %ft4, %ft3; selp.f32 %ft3, %ft4, %ft3, %p5; mul.rn.f32 %fu1, %ft3, %fucap;
L_N4GU_NC1: mul.rn.f32 %fg1, %fg1, %ft0; mul.rn.f32 %fg1, %fg1, %fu1;
    mul.rn.f32 %fg2, %fg2, %fs2g; mul.rn.f32 %fu2, %fu2, %fs2u; mul.rn.f32 %ft0, %fg2, 0fBFB8AA3B; ex2.approx.f32 %ft0, %ft0; add.rn.f32 %ft0, %ft0, 1.0; rcp.approx.f32 %ft0, %ft0; @!%p9 bra L_N4GU_NC2;
    div.rn.f32 %ft1, %fg2, %fgcap; abs.f32 %ft2, %ft1; mul.rn.f32 %ft2, %ft2, 0fC038AA3B; ex2.approx.f32 %ft2, %ft2; sub.rn.f32 %ft3, 1.0, %ft2; add.rn.f32 %ft4, 1.0, %ft2; div.rn.f32 %ft3, %ft3, %ft4; setp.lt.f32 %p5, %ft1, 0.0; neg.f32 %ft4, %ft3; selp.f32 %ft3, %ft4, %ft3, %p5; mul.rn.f32 %fg2, %ft3, %fgcap;
    div.rn.f32 %ft1, %fu2, %fucap; abs.f32 %ft2, %ft1; mul.rn.f32 %ft2, %ft2, 0fC038AA3B; ex2.approx.f32 %ft2, %ft2; sub.rn.f32 %ft3, 1.0, %ft2; add.rn.f32 %ft4, 1.0, %ft2; div.rn.f32 %ft3, %ft3, %ft4; setp.lt.f32 %p5, %ft1, 0.0; neg.f32 %ft4, %ft3; selp.f32 %ft3, %ft4, %ft3, %p5; mul.rn.f32 %fu2, %ft3, %fucap;
L_N4GU_NC2: mul.rn.f32 %fg2, %fg2, %ft0; mul.rn.f32 %fg2, %fg2, %fu2;
    mul.rn.f32 %fg3, %fg3, %fs2g; mul.rn.f32 %fu3, %fu3, %fs2u; mul.rn.f32 %ft0, %fg3, 0fBFB8AA3B; ex2.approx.f32 %ft0, %ft0; add.rn.f32 %ft0, %ft0, 1.0; rcp.approx.f32 %ft0, %ft0; @!%p9 bra L_N4GU_NC3;
    div.rn.f32 %ft1, %fg3, %fgcap; abs.f32 %ft2, %ft1; mul.rn.f32 %ft2, %ft2, 0fC038AA3B; ex2.approx.f32 %ft2, %ft2; sub.rn.f32 %ft3, 1.0, %ft2; add.rn.f32 %ft4, 1.0, %ft2; div.rn.f32 %ft3, %ft3, %ft4; setp.lt.f32 %p5, %ft1, 0.0; neg.f32 %ft4, %ft3; selp.f32 %ft3, %ft4, %ft3, %p5; mul.rn.f32 %fg3, %ft3, %fgcap;
    div.rn.f32 %ft1, %fu3, %fucap; abs.f32 %ft2, %ft1; mul.rn.f32 %ft2, %ft2, 0fC038AA3B; ex2.approx.f32 %ft2, %ft2; sub.rn.f32 %ft3, 1.0, %ft2; add.rn.f32 %ft4, 1.0, %ft2; div.rn.f32 %ft3, %ft3, %ft4; setp.lt.f32 %p5, %ft1, 0.0; neg.f32 %ft4, %ft3; selp.f32 %ft3, %ft4, %ft3, %p5; mul.rn.f32 %fu3, %ft3, %fucap;
L_N4GU_NC3: mul.rn.f32 %fg3, %fg3, %ft0; mul.rn.f32 %fg3, %fg3, %fu3;
    mul.rn.f32 %fg4, %fg4, %fs2g; mul.rn.f32 %fu4, %fu4, %fs2u; mul.rn.f32 %ft0, %fg4, 0fBFB8AA3B; ex2.approx.f32 %ft0, %ft0; add.rn.f32 %ft0, %ft0, 1.0; rcp.approx.f32 %ft0, %ft0; @!%p9 bra L_N4GU_NC4;
    div.rn.f32 %ft1, %fg4, %fgcap; abs.f32 %ft2, %ft1; mul.rn.f32 %ft2, %ft2, 0fC038AA3B; ex2.approx.f32 %ft2, %ft2; sub.rn.f32 %ft3, 1.0, %ft2; add.rn.f32 %ft4, 1.0, %ft2; div.rn.f32 %ft3, %ft3, %ft4; setp.lt.f32 %p5, %ft1, 0.0; neg.f32 %ft4, %ft3; selp.f32 %ft3, %ft4, %ft3, %p5; mul.rn.f32 %fg4, %ft3, %fgcap;
    div.rn.f32 %ft1, %fu4, %fucap; abs.f32 %ft2, %ft1; mul.rn.f32 %ft2, %ft2, 0fC038AA3B; ex2.approx.f32 %ft2, %ft2; sub.rn.f32 %ft3, 1.0, %ft2; add.rn.f32 %ft4, 1.0, %ft2; div.rn.f32 %ft3, %ft3, %ft4; setp.lt.f32 %p5, %ft1, 0.0; neg.f32 %ft4, %ft3; selp.f32 %ft3, %ft4, %ft3, %p5; mul.rn.f32 %fu4, %ft3, %fucap;
L_N4GU_NC4: mul.rn.f32 %fg4, %fg4, %ft0; mul.rn.f32 %fg4, %fg4, %fu4;
    mul.rn.f32 %fg5, %fg5, %fs2g; mul.rn.f32 %fu5, %fu5, %fs2u; mul.rn.f32 %ft0, %fg5, 0fBFB8AA3B; ex2.approx.f32 %ft0, %ft0; add.rn.f32 %ft0, %ft0, 1.0; rcp.approx.f32 %ft0, %ft0; @!%p9 bra L_N4GU_NC5;
    div.rn.f32 %ft1, %fg5, %fgcap; abs.f32 %ft2, %ft1; mul.rn.f32 %ft2, %ft2, 0fC038AA3B; ex2.approx.f32 %ft2, %ft2; sub.rn.f32 %ft3, 1.0, %ft2; add.rn.f32 %ft4, 1.0, %ft2; div.rn.f32 %ft3, %ft3, %ft4; setp.lt.f32 %p5, %ft1, 0.0; neg.f32 %ft4, %ft3; selp.f32 %ft3, %ft4, %ft3, %p5; mul.rn.f32 %fg5, %ft3, %fgcap;
    div.rn.f32 %ft1, %fu5, %fucap; abs.f32 %ft2, %ft1; mul.rn.f32 %ft2, %ft2, 0fC038AA3B; ex2.approx.f32 %ft2, %ft2; sub.rn.f32 %ft3, 1.0, %ft2; add.rn.f32 %ft4, 1.0, %ft2; div.rn.f32 %ft3, %ft3, %ft4; setp.lt.f32 %p5, %ft1, 0.0; neg.f32 %ft4, %ft3; selp.f32 %ft3, %ft4, %ft3, %p5; mul.rn.f32 %fu5, %ft3, %fucap;
L_N4GU_NC5: mul.rn.f32 %fg5, %fg5, %ft0; mul.rn.f32 %fg5, %fg5, %fu5;
    mul.rn.f32 %fg6, %fg6, %fs2g; mul.rn.f32 %fu6, %fu6, %fs2u; mul.rn.f32 %ft0, %fg6, 0fBFB8AA3B; ex2.approx.f32 %ft0, %ft0; add.rn.f32 %ft0, %ft0, 1.0; rcp.approx.f32 %ft0, %ft0; @!%p9 bra L_N4GU_NC6;
    div.rn.f32 %ft1, %fg6, %fgcap; abs.f32 %ft2, %ft1; mul.rn.f32 %ft2, %ft2, 0fC038AA3B; ex2.approx.f32 %ft2, %ft2; sub.rn.f32 %ft3, 1.0, %ft2; add.rn.f32 %ft4, 1.0, %ft2; div.rn.f32 %ft3, %ft3, %ft4; setp.lt.f32 %p5, %ft1, 0.0; neg.f32 %ft4, %ft3; selp.f32 %ft3, %ft4, %ft3, %p5; mul.rn.f32 %fg6, %ft3, %fgcap;
    div.rn.f32 %ft1, %fu6, %fucap; abs.f32 %ft2, %ft1; mul.rn.f32 %ft2, %ft2, 0fC038AA3B; ex2.approx.f32 %ft2, %ft2; sub.rn.f32 %ft3, 1.0, %ft2; add.rn.f32 %ft4, 1.0, %ft2; div.rn.f32 %ft3, %ft3, %ft4; setp.lt.f32 %p5, %ft1, 0.0; neg.f32 %ft4, %ft3; selp.f32 %ft3, %ft4, %ft3, %p5; mul.rn.f32 %fu6, %ft3, %fucap;
L_N4GU_NC6: mul.rn.f32 %fg6, %fg6, %ft0; mul.rn.f32 %fg6, %fg6, %fu6;
    mul.rn.f32 %fg7, %fg7, %fs2g; mul.rn.f32 %fu7, %fu7, %fs2u; mul.rn.f32 %ft0, %fg7, 0fBFB8AA3B; ex2.approx.f32 %ft0, %ft0; add.rn.f32 %ft0, %ft0, 1.0; rcp.approx.f32 %ft0, %ft0; @!%p9 bra L_N4GU_NC7;
    div.rn.f32 %ft1, %fg7, %fgcap; abs.f32 %ft2, %ft1; mul.rn.f32 %ft2, %ft2, 0fC038AA3B; ex2.approx.f32 %ft2, %ft2; sub.rn.f32 %ft3, 1.0, %ft2; add.rn.f32 %ft4, 1.0, %ft2; div.rn.f32 %ft3, %ft3, %ft4; setp.lt.f32 %p5, %ft1, 0.0; neg.f32 %ft4, %ft3; selp.f32 %ft3, %ft4, %ft3, %p5; mul.rn.f32 %fg7, %ft3, %fgcap;
    div.rn.f32 %ft1, %fu7, %fucap; abs.f32 %ft2, %ft1; mul.rn.f32 %ft2, %ft2, 0fC038AA3B; ex2.approx.f32 %ft2, %ft2; sub.rn.f32 %ft3, 1.0, %ft2; add.rn.f32 %ft4, 1.0, %ft2; div.rn.f32 %ft3, %ft3, %ft4; setp.lt.f32 %p5, %ft1, 0.0; neg.f32 %ft4, %ft3; selp.f32 %ft3, %ft4, %ft3, %p5; mul.rn.f32 %fu7, %ft3, %fucap;
L_N4GU_NC7: mul.rn.f32 %fg7, %fg7, %ft0; mul.rn.f32 %fg7, %fg7, %fu7;
    mul.rn.f32 %fg8, %fg8, %fs2g; mul.rn.f32 %fu8, %fu8, %fs2u; mul.rn.f32 %ft0, %fg8, 0fBFB8AA3B; ex2.approx.f32 %ft0, %ft0; add.rn.f32 %ft0, %ft0, 1.0; rcp.approx.f32 %ft0, %ft0; @!%p9 bra L_N4GU_NC8;
    div.rn.f32 %ft1, %fg8, %fgcap; abs.f32 %ft2, %ft1; mul.rn.f32 %ft2, %ft2, 0fC038AA3B; ex2.approx.f32 %ft2, %ft2; sub.rn.f32 %ft3, 1.0, %ft2; add.rn.f32 %ft4, 1.0, %ft2; div.rn.f32 %ft3, %ft3, %ft4; setp.lt.f32 %p5, %ft1, 0.0; neg.f32 %ft4, %ft3; selp.f32 %ft3, %ft4, %ft3, %p5; mul.rn.f32 %fg8, %ft3, %fgcap;
    div.rn.f32 %ft1, %fu8, %fucap; abs.f32 %ft2, %ft1; mul.rn.f32 %ft2, %ft2, 0fC038AA3B; ex2.approx.f32 %ft2, %ft2; sub.rn.f32 %ft3, 1.0, %ft2; add.rn.f32 %ft4, 1.0, %ft2; div.rn.f32 %ft3, %ft3, %ft4; setp.lt.f32 %p5, %ft1, 0.0; neg.f32 %ft4, %ft3; selp.f32 %ft3, %ft4, %ft3, %p5; mul.rn.f32 %fu8, %ft3, %fucap;
L_N4GU_NC8: mul.rn.f32 %fg8, %fg8, %ft0; mul.rn.f32 %fg8, %fg8, %fu8;
    mul.rn.f32 %fg9, %fg9, %fs2g; mul.rn.f32 %fu9, %fu9, %fs2u; mul.rn.f32 %ft0, %fg9, 0fBFB8AA3B; ex2.approx.f32 %ft0, %ft0; add.rn.f32 %ft0, %ft0, 1.0; rcp.approx.f32 %ft0, %ft0; @!%p9 bra L_N4GU_NC9;
    div.rn.f32 %ft1, %fg9, %fgcap; abs.f32 %ft2, %ft1; mul.rn.f32 %ft2, %ft2, 0fC038AA3B; ex2.approx.f32 %ft2, %ft2; sub.rn.f32 %ft3, 1.0, %ft2; add.rn.f32 %ft4, 1.0, %ft2; div.rn.f32 %ft3, %ft3, %ft4; setp.lt.f32 %p5, %ft1, 0.0; neg.f32 %ft4, %ft3; selp.f32 %ft3, %ft4, %ft3, %p5; mul.rn.f32 %fg9, %ft3, %fgcap;
    div.rn.f32 %ft1, %fu9, %fucap; abs.f32 %ft2, %ft1; mul.rn.f32 %ft2, %ft2, 0fC038AA3B; ex2.approx.f32 %ft2, %ft2; sub.rn.f32 %ft3, 1.0, %ft2; add.rn.f32 %ft4, 1.0, %ft2; div.rn.f32 %ft3, %ft3, %ft4; setp.lt.f32 %p5, %ft1, 0.0; neg.f32 %ft4, %ft3; selp.f32 %ft3, %ft4, %ft3, %p5; mul.rn.f32 %fu9, %ft3, %fucap;
L_N4GU_NC9: mul.rn.f32 %fg9, %fg9, %ft0; mul.rn.f32 %fg9, %fg9, %fu9;
    mul.rn.f32 %fg10, %fg10, %fs2g; mul.rn.f32 %fu10, %fu10, %fs2u; mul.rn.f32 %ft0, %fg10, 0fBFB8AA3B; ex2.approx.f32 %ft0, %ft0; add.rn.f32 %ft0, %ft0, 1.0; rcp.approx.f32 %ft0, %ft0; @!%p9 bra L_N4GU_NC10;
    div.rn.f32 %ft1, %fg10, %fgcap; abs.f32 %ft2, %ft1; mul.rn.f32 %ft2, %ft2, 0fC038AA3B; ex2.approx.f32 %ft2, %ft2; sub.rn.f32 %ft3, 1.0, %ft2; add.rn.f32 %ft4, 1.0, %ft2; div.rn.f32 %ft3, %ft3, %ft4; setp.lt.f32 %p5, %ft1, 0.0; neg.f32 %ft4, %ft3; selp.f32 %ft3, %ft4, %ft3, %p5; mul.rn.f32 %fg10, %ft3, %fgcap;
    div.rn.f32 %ft1, %fu10, %fucap; abs.f32 %ft2, %ft1; mul.rn.f32 %ft2, %ft2, 0fC038AA3B; ex2.approx.f32 %ft2, %ft2; sub.rn.f32 %ft3, 1.0, %ft2; add.rn.f32 %ft4, 1.0, %ft2; div.rn.f32 %ft3, %ft3, %ft4; setp.lt.f32 %p5, %ft1, 0.0; neg.f32 %ft4, %ft3; selp.f32 %ft3, %ft4, %ft3, %p5; mul.rn.f32 %fu10, %ft3, %fucap;
L_N4GU_NC10: mul.rn.f32 %fg10, %fg10, %ft0; mul.rn.f32 %fg10, %fg10, %fu10;
    mul.rn.f32 %fg11, %fg11, %fs2g; mul.rn.f32 %fu11, %fu11, %fs2u; mul.rn.f32 %ft0, %fg11, 0fBFB8AA3B; ex2.approx.f32 %ft0, %ft0; add.rn.f32 %ft0, %ft0, 1.0; rcp.approx.f32 %ft0, %ft0; @!%p9 bra L_N4GU_NC11;
    div.rn.f32 %ft1, %fg11, %fgcap; abs.f32 %ft2, %ft1; mul.rn.f32 %ft2, %ft2, 0fC038AA3B; ex2.approx.f32 %ft2, %ft2; sub.rn.f32 %ft3, 1.0, %ft2; add.rn.f32 %ft4, 1.0, %ft2; div.rn.f32 %ft3, %ft3, %ft4; setp.lt.f32 %p5, %ft1, 0.0; neg.f32 %ft4, %ft3; selp.f32 %ft3, %ft4, %ft3, %p5; mul.rn.f32 %fg11, %ft3, %fgcap;
    div.rn.f32 %ft1, %fu11, %fucap; abs.f32 %ft2, %ft1; mul.rn.f32 %ft2, %ft2, 0fC038AA3B; ex2.approx.f32 %ft2, %ft2; sub.rn.f32 %ft3, 1.0, %ft2; add.rn.f32 %ft4, 1.0, %ft2; div.rn.f32 %ft3, %ft3, %ft4; setp.lt.f32 %p5, %ft1, 0.0; neg.f32 %ft4, %ft3; selp.f32 %ft3, %ft4, %ft3, %p5; mul.rn.f32 %fu11, %ft3, %fucap;
L_N4GU_NC11: mul.rn.f32 %fg11, %fg11, %ft0; mul.rn.f32 %fg11, %fg11, %fu11;
    mul.rn.f32 %fg12, %fg12, %fs2g; mul.rn.f32 %fu12, %fu12, %fs2u; mul.rn.f32 %ft0, %fg12, 0fBFB8AA3B; ex2.approx.f32 %ft0, %ft0; add.rn.f32 %ft0, %ft0, 1.0; rcp.approx.f32 %ft0, %ft0; @!%p9 bra L_N4GU_NC12;
    div.rn.f32 %ft1, %fg12, %fgcap; abs.f32 %ft2, %ft1; mul.rn.f32 %ft2, %ft2, 0fC038AA3B; ex2.approx.f32 %ft2, %ft2; sub.rn.f32 %ft3, 1.0, %ft2; add.rn.f32 %ft4, 1.0, %ft2; div.rn.f32 %ft3, %ft3, %ft4; setp.lt.f32 %p5, %ft1, 0.0; neg.f32 %ft4, %ft3; selp.f32 %ft3, %ft4, %ft3, %p5; mul.rn.f32 %fg12, %ft3, %fgcap;
    div.rn.f32 %ft1, %fu12, %fucap; abs.f32 %ft2, %ft1; mul.rn.f32 %ft2, %ft2, 0fC038AA3B; ex2.approx.f32 %ft2, %ft2; sub.rn.f32 %ft3, 1.0, %ft2; add.rn.f32 %ft4, 1.0, %ft2; div.rn.f32 %ft3, %ft3, %ft4; setp.lt.f32 %p5, %ft1, 0.0; neg.f32 %ft4, %ft3; selp.f32 %ft3, %ft4, %ft3, %p5; mul.rn.f32 %fu12, %ft3, %fucap;
L_N4GU_NC12: mul.rn.f32 %fg12, %fg12, %ft0; mul.rn.f32 %fg12, %fg12, %fu12;
    mul.rn.f32 %fg13, %fg13, %fs2g; mul.rn.f32 %fu13, %fu13, %fs2u; mul.rn.f32 %ft0, %fg13, 0fBFB8AA3B; ex2.approx.f32 %ft0, %ft0; add.rn.f32 %ft0, %ft0, 1.0; rcp.approx.f32 %ft0, %ft0; @!%p9 bra L_N4GU_NC13;
    div.rn.f32 %ft1, %fg13, %fgcap; abs.f32 %ft2, %ft1; mul.rn.f32 %ft2, %ft2, 0fC038AA3B; ex2.approx.f32 %ft2, %ft2; sub.rn.f32 %ft3, 1.0, %ft2; add.rn.f32 %ft4, 1.0, %ft2; div.rn.f32 %ft3, %ft3, %ft4; setp.lt.f32 %p5, %ft1, 0.0; neg.f32 %ft4, %ft3; selp.f32 %ft3, %ft4, %ft3, %p5; mul.rn.f32 %fg13, %ft3, %fgcap;
    div.rn.f32 %ft1, %fu13, %fucap; abs.f32 %ft2, %ft1; mul.rn.f32 %ft2, %ft2, 0fC038AA3B; ex2.approx.f32 %ft2, %ft2; sub.rn.f32 %ft3, 1.0, %ft2; add.rn.f32 %ft4, 1.0, %ft2; div.rn.f32 %ft3, %ft3, %ft4; setp.lt.f32 %p5, %ft1, 0.0; neg.f32 %ft4, %ft3; selp.f32 %ft3, %ft4, %ft3, %p5; mul.rn.f32 %fu13, %ft3, %fucap;
L_N4GU_NC13: mul.rn.f32 %fg13, %fg13, %ft0; mul.rn.f32 %fg13, %fg13, %fu13;
    mul.rn.f32 %fg14, %fg14, %fs2g; mul.rn.f32 %fu14, %fu14, %fs2u; mul.rn.f32 %ft0, %fg14, 0fBFB8AA3B; ex2.approx.f32 %ft0, %ft0; add.rn.f32 %ft0, %ft0, 1.0; rcp.approx.f32 %ft0, %ft0; @!%p9 bra L_N4GU_NC14;
    div.rn.f32 %ft1, %fg14, %fgcap; abs.f32 %ft2, %ft1; mul.rn.f32 %ft2, %ft2, 0fC038AA3B; ex2.approx.f32 %ft2, %ft2; sub.rn.f32 %ft3, 1.0, %ft2; add.rn.f32 %ft4, 1.0, %ft2; div.rn.f32 %ft3, %ft3, %ft4; setp.lt.f32 %p5, %ft1, 0.0; neg.f32 %ft4, %ft3; selp.f32 %ft3, %ft4, %ft3, %p5; mul.rn.f32 %fg14, %ft3, %fgcap;
    div.rn.f32 %ft1, %fu14, %fucap; abs.f32 %ft2, %ft1; mul.rn.f32 %ft2, %ft2, 0fC038AA3B; ex2.approx.f32 %ft2, %ft2; sub.rn.f32 %ft3, 1.0, %ft2; add.rn.f32 %ft4, 1.0, %ft2; div.rn.f32 %ft3, %ft3, %ft4; setp.lt.f32 %p5, %ft1, 0.0; neg.f32 %ft4, %ft3; selp.f32 %ft3, %ft4, %ft3, %p5; mul.rn.f32 %fu14, %ft3, %fucap;
L_N4GU_NC14: mul.rn.f32 %fg14, %fg14, %ft0; mul.rn.f32 %fg14, %fg14, %fu14;
    mul.rn.f32 %fg15, %fg15, %fs2g; mul.rn.f32 %fu15, %fu15, %fs2u; mul.rn.f32 %ft0, %fg15, 0fBFB8AA3B; ex2.approx.f32 %ft0, %ft0; add.rn.f32 %ft0, %ft0, 1.0; rcp.approx.f32 %ft0, %ft0; @!%p9 bra L_N4GU_NC15;
    div.rn.f32 %ft1, %fg15, %fgcap; abs.f32 %ft2, %ft1; mul.rn.f32 %ft2, %ft2, 0fC038AA3B; ex2.approx.f32 %ft2, %ft2; sub.rn.f32 %ft3, 1.0, %ft2; add.rn.f32 %ft4, 1.0, %ft2; div.rn.f32 %ft3, %ft3, %ft4; setp.lt.f32 %p5, %ft1, 0.0; neg.f32 %ft4, %ft3; selp.f32 %ft3, %ft4, %ft3, %p5; mul.rn.f32 %fg15, %ft3, %fgcap;
    div.rn.f32 %ft1, %fu15, %fucap; abs.f32 %ft2, %ft1; mul.rn.f32 %ft2, %ft2, 0fC038AA3B; ex2.approx.f32 %ft2, %ft2; sub.rn.f32 %ft3, 1.0, %ft2; add.rn.f32 %ft4, 1.0, %ft2; div.rn.f32 %ft3, %ft3, %ft4; setp.lt.f32 %p5, %ft1, 0.0; neg.f32 %ft4, %ft3; selp.f32 %ft3, %ft4, %ft3, %p5; mul.rn.f32 %fu15, %ft3, %fucap;
L_N4GU_NC15: mul.rn.f32 %fg15, %fg15, %ft0; mul.rn.f32 %fg15, %fg15, %fu15;
    mul.rn.f32 %fg16, %fg16, %fs2g; mul.rn.f32 %fu16, %fu16, %fs2u; mul.rn.f32 %ft0, %fg16, 0fBFB8AA3B; ex2.approx.f32 %ft0, %ft0; add.rn.f32 %ft0, %ft0, 1.0; rcp.approx.f32 %ft0, %ft0; @!%p9 bra L_N4GU_NC16;
    div.rn.f32 %ft1, %fg16, %fgcap; abs.f32 %ft2, %ft1; mul.rn.f32 %ft2, %ft2, 0fC038AA3B; ex2.approx.f32 %ft2, %ft2; sub.rn.f32 %ft3, 1.0, %ft2; add.rn.f32 %ft4, 1.0, %ft2; div.rn.f32 %ft3, %ft3, %ft4; setp.lt.f32 %p5, %ft1, 0.0; neg.f32 %ft4, %ft3; selp.f32 %ft3, %ft4, %ft3, %p5; mul.rn.f32 %fg16, %ft3, %fgcap;
    div.rn.f32 %ft1, %fu16, %fucap; abs.f32 %ft2, %ft1; mul.rn.f32 %ft2, %ft2, 0fC038AA3B; ex2.approx.f32 %ft2, %ft2; sub.rn.f32 %ft3, 1.0, %ft2; add.rn.f32 %ft4, 1.0, %ft2; div.rn.f32 %ft3, %ft3, %ft4; setp.lt.f32 %p5, %ft1, 0.0; neg.f32 %ft4, %ft3; selp.f32 %ft3, %ft4, %ft3, %p5; mul.rn.f32 %fu16, %ft3, %fucap;
L_N4GU_NC16: mul.rn.f32 %fg16, %fg16, %ft0; mul.rn.f32 %fg16, %fg16, %fu16;
    mul.rn.f32 %fg17, %fg17, %fs2g; mul.rn.f32 %fu17, %fu17, %fs2u; mul.rn.f32 %ft0, %fg17, 0fBFB8AA3B; ex2.approx.f32 %ft0, %ft0; add.rn.f32 %ft0, %ft0, 1.0; rcp.approx.f32 %ft0, %ft0; @!%p9 bra L_N4GU_NC17;
    div.rn.f32 %ft1, %fg17, %fgcap; abs.f32 %ft2, %ft1; mul.rn.f32 %ft2, %ft2, 0fC038AA3B; ex2.approx.f32 %ft2, %ft2; sub.rn.f32 %ft3, 1.0, %ft2; add.rn.f32 %ft4, 1.0, %ft2; div.rn.f32 %ft3, %ft3, %ft4; setp.lt.f32 %p5, %ft1, 0.0; neg.f32 %ft4, %ft3; selp.f32 %ft3, %ft4, %ft3, %p5; mul.rn.f32 %fg17, %ft3, %fgcap;
    div.rn.f32 %ft1, %fu17, %fucap; abs.f32 %ft2, %ft1; mul.rn.f32 %ft2, %ft2, 0fC038AA3B; ex2.approx.f32 %ft2, %ft2; sub.rn.f32 %ft3, 1.0, %ft2; add.rn.f32 %ft4, 1.0, %ft2; div.rn.f32 %ft3, %ft3, %ft4; setp.lt.f32 %p5, %ft1, 0.0; neg.f32 %ft4, %ft3; selp.f32 %ft3, %ft4, %ft3, %p5; mul.rn.f32 %fu17, %ft3, %fucap;
L_N4GU_NC17: mul.rn.f32 %fg17, %fg17, %ft0; mul.rn.f32 %fg17, %fg17, %fu17;
    mul.rn.f32 %fg18, %fg18, %fs2g; mul.rn.f32 %fu18, %fu18, %fs2u; mul.rn.f32 %ft0, %fg18, 0fBFB8AA3B; ex2.approx.f32 %ft0, %ft0; add.rn.f32 %ft0, %ft0, 1.0; rcp.approx.f32 %ft0, %ft0; @!%p9 bra L_N4GU_NC18;
    div.rn.f32 %ft1, %fg18, %fgcap; abs.f32 %ft2, %ft1; mul.rn.f32 %ft2, %ft2, 0fC038AA3B; ex2.approx.f32 %ft2, %ft2; sub.rn.f32 %ft3, 1.0, %ft2; add.rn.f32 %ft4, 1.0, %ft2; div.rn.f32 %ft3, %ft3, %ft4; setp.lt.f32 %p5, %ft1, 0.0; neg.f32 %ft4, %ft3; selp.f32 %ft3, %ft4, %ft3, %p5; mul.rn.f32 %fg18, %ft3, %fgcap;
    div.rn.f32 %ft1, %fu18, %fucap; abs.f32 %ft2, %ft1; mul.rn.f32 %ft2, %ft2, 0fC038AA3B; ex2.approx.f32 %ft2, %ft2; sub.rn.f32 %ft3, 1.0, %ft2; add.rn.f32 %ft4, 1.0, %ft2; div.rn.f32 %ft3, %ft3, %ft4; setp.lt.f32 %p5, %ft1, 0.0; neg.f32 %ft4, %ft3; selp.f32 %ft3, %ft4, %ft3, %p5; mul.rn.f32 %fu18, %ft3, %fucap;
L_N4GU_NC18: mul.rn.f32 %fg18, %fg18, %ft0; mul.rn.f32 %fg18, %fg18, %fu18;
    mul.rn.f32 %fg19, %fg19, %fs2g; mul.rn.f32 %fu19, %fu19, %fs2u; mul.rn.f32 %ft0, %fg19, 0fBFB8AA3B; ex2.approx.f32 %ft0, %ft0; add.rn.f32 %ft0, %ft0, 1.0; rcp.approx.f32 %ft0, %ft0; @!%p9 bra L_N4GU_NC19;
    div.rn.f32 %ft1, %fg19, %fgcap; abs.f32 %ft2, %ft1; mul.rn.f32 %ft2, %ft2, 0fC038AA3B; ex2.approx.f32 %ft2, %ft2; sub.rn.f32 %ft3, 1.0, %ft2; add.rn.f32 %ft4, 1.0, %ft2; div.rn.f32 %ft3, %ft3, %ft4; setp.lt.f32 %p5, %ft1, 0.0; neg.f32 %ft4, %ft3; selp.f32 %ft3, %ft4, %ft3, %p5; mul.rn.f32 %fg19, %ft3, %fgcap;
    div.rn.f32 %ft1, %fu19, %fucap; abs.f32 %ft2, %ft1; mul.rn.f32 %ft2, %ft2, 0fC038AA3B; ex2.approx.f32 %ft2, %ft2; sub.rn.f32 %ft3, 1.0, %ft2; add.rn.f32 %ft4, 1.0, %ft2; div.rn.f32 %ft3, %ft3, %ft4; setp.lt.f32 %p5, %ft1, 0.0; neg.f32 %ft4, %ft3; selp.f32 %ft3, %ft4, %ft3, %p5; mul.rn.f32 %fu19, %ft3, %fucap;
L_N4GU_NC19: mul.rn.f32 %fg19, %fg19, %ft0; mul.rn.f32 %fg19, %fg19, %fu19;
    mul.rn.f32 %fg20, %fg20, %fs2g; mul.rn.f32 %fu20, %fu20, %fs2u; mul.rn.f32 %ft0, %fg20, 0fBFB8AA3B; ex2.approx.f32 %ft0, %ft0; add.rn.f32 %ft0, %ft0, 1.0; rcp.approx.f32 %ft0, %ft0; @!%p9 bra L_N4GU_NC20;
    div.rn.f32 %ft1, %fg20, %fgcap; abs.f32 %ft2, %ft1; mul.rn.f32 %ft2, %ft2, 0fC038AA3B; ex2.approx.f32 %ft2, %ft2; sub.rn.f32 %ft3, 1.0, %ft2; add.rn.f32 %ft4, 1.0, %ft2; div.rn.f32 %ft3, %ft3, %ft4; setp.lt.f32 %p5, %ft1, 0.0; neg.f32 %ft4, %ft3; selp.f32 %ft3, %ft4, %ft3, %p5; mul.rn.f32 %fg20, %ft3, %fgcap;
    div.rn.f32 %ft1, %fu20, %fucap; abs.f32 %ft2, %ft1; mul.rn.f32 %ft2, %ft2, 0fC038AA3B; ex2.approx.f32 %ft2, %ft2; sub.rn.f32 %ft3, 1.0, %ft2; add.rn.f32 %ft4, 1.0, %ft2; div.rn.f32 %ft3, %ft3, %ft4; setp.lt.f32 %p5, %ft1, 0.0; neg.f32 %ft4, %ft3; selp.f32 %ft3, %ft4, %ft3, %p5; mul.rn.f32 %fu20, %ft3, %fucap;
L_N4GU_NC20: mul.rn.f32 %fg20, %fg20, %ft0; mul.rn.f32 %fg20, %fg20, %fu20;
    mul.rn.f32 %fg21, %fg21, %fs2g; mul.rn.f32 %fu21, %fu21, %fs2u; mul.rn.f32 %ft0, %fg21, 0fBFB8AA3B; ex2.approx.f32 %ft0, %ft0; add.rn.f32 %ft0, %ft0, 1.0; rcp.approx.f32 %ft0, %ft0; @!%p9 bra L_N4GU_NC21;
    div.rn.f32 %ft1, %fg21, %fgcap; abs.f32 %ft2, %ft1; mul.rn.f32 %ft2, %ft2, 0fC038AA3B; ex2.approx.f32 %ft2, %ft2; sub.rn.f32 %ft3, 1.0, %ft2; add.rn.f32 %ft4, 1.0, %ft2; div.rn.f32 %ft3, %ft3, %ft4; setp.lt.f32 %p5, %ft1, 0.0; neg.f32 %ft4, %ft3; selp.f32 %ft3, %ft4, %ft3, %p5; mul.rn.f32 %fg21, %ft3, %fgcap;
    div.rn.f32 %ft1, %fu21, %fucap; abs.f32 %ft2, %ft1; mul.rn.f32 %ft2, %ft2, 0fC038AA3B; ex2.approx.f32 %ft2, %ft2; sub.rn.f32 %ft3, 1.0, %ft2; add.rn.f32 %ft4, 1.0, %ft2; div.rn.f32 %ft3, %ft3, %ft4; setp.lt.f32 %p5, %ft1, 0.0; neg.f32 %ft4, %ft3; selp.f32 %ft3, %ft4, %ft3, %p5; mul.rn.f32 %fu21, %ft3, %fucap;
L_N4GU_NC21: mul.rn.f32 %fg21, %fg21, %ft0; mul.rn.f32 %fg21, %fg21, %fu21;
    mul.rn.f32 %fg22, %fg22, %fs2g; mul.rn.f32 %fu22, %fu22, %fs2u; mul.rn.f32 %ft0, %fg22, 0fBFB8AA3B; ex2.approx.f32 %ft0, %ft0; add.rn.f32 %ft0, %ft0, 1.0; rcp.approx.f32 %ft0, %ft0; @!%p9 bra L_N4GU_NC22;
    div.rn.f32 %ft1, %fg22, %fgcap; abs.f32 %ft2, %ft1; mul.rn.f32 %ft2, %ft2, 0fC038AA3B; ex2.approx.f32 %ft2, %ft2; sub.rn.f32 %ft3, 1.0, %ft2; add.rn.f32 %ft4, 1.0, %ft2; div.rn.f32 %ft3, %ft3, %ft4; setp.lt.f32 %p5, %ft1, 0.0; neg.f32 %ft4, %ft3; selp.f32 %ft3, %ft4, %ft3, %p5; mul.rn.f32 %fg22, %ft3, %fgcap;
    div.rn.f32 %ft1, %fu22, %fucap; abs.f32 %ft2, %ft1; mul.rn.f32 %ft2, %ft2, 0fC038AA3B; ex2.approx.f32 %ft2, %ft2; sub.rn.f32 %ft3, 1.0, %ft2; add.rn.f32 %ft4, 1.0, %ft2; div.rn.f32 %ft3, %ft3, %ft4; setp.lt.f32 %p5, %ft1, 0.0; neg.f32 %ft4, %ft3; selp.f32 %ft3, %ft4, %ft3, %p5; mul.rn.f32 %fu22, %ft3, %fucap;
L_N4GU_NC22: mul.rn.f32 %fg22, %fg22, %ft0; mul.rn.f32 %fg22, %fg22, %fu22;
    mul.rn.f32 %fg23, %fg23, %fs2g; mul.rn.f32 %fu23, %fu23, %fs2u; mul.rn.f32 %ft0, %fg23, 0fBFB8AA3B; ex2.approx.f32 %ft0, %ft0; add.rn.f32 %ft0, %ft0, 1.0; rcp.approx.f32 %ft0, %ft0; @!%p9 bra L_N4GU_NC23;
    div.rn.f32 %ft1, %fg23, %fgcap; abs.f32 %ft2, %ft1; mul.rn.f32 %ft2, %ft2, 0fC038AA3B; ex2.approx.f32 %ft2, %ft2; sub.rn.f32 %ft3, 1.0, %ft2; add.rn.f32 %ft4, 1.0, %ft2; div.rn.f32 %ft3, %ft3, %ft4; setp.lt.f32 %p5, %ft1, 0.0; neg.f32 %ft4, %ft3; selp.f32 %ft3, %ft4, %ft3, %p5; mul.rn.f32 %fg23, %ft3, %fgcap;
    div.rn.f32 %ft1, %fu23, %fucap; abs.f32 %ft2, %ft1; mul.rn.f32 %ft2, %ft2, 0fC038AA3B; ex2.approx.f32 %ft2, %ft2; sub.rn.f32 %ft3, 1.0, %ft2; add.rn.f32 %ft4, 1.0, %ft2; div.rn.f32 %ft3, %ft3, %ft4; setp.lt.f32 %p5, %ft1, 0.0; neg.f32 %ft4, %ft3; selp.f32 %ft3, %ft4, %ft3, %p5; mul.rn.f32 %fu23, %ft3, %fucap;
L_N4GU_NC23: mul.rn.f32 %fg23, %fg23, %ft0; mul.rn.f32 %fg23, %fg23, %fu23;
    mul.rn.f32 %fg24, %fg24, %fs2g; mul.rn.f32 %fu24, %fu24, %fs2u; mul.rn.f32 %ft0, %fg24, 0fBFB8AA3B; ex2.approx.f32 %ft0, %ft0; add.rn.f32 %ft0, %ft0, 1.0; rcp.approx.f32 %ft0, %ft0; @!%p9 bra L_N4GU_NC24;
    div.rn.f32 %ft1, %fg24, %fgcap; abs.f32 %ft2, %ft1; mul.rn.f32 %ft2, %ft2, 0fC038AA3B; ex2.approx.f32 %ft2, %ft2; sub.rn.f32 %ft3, 1.0, %ft2; add.rn.f32 %ft4, 1.0, %ft2; div.rn.f32 %ft3, %ft3, %ft4; setp.lt.f32 %p5, %ft1, 0.0; neg.f32 %ft4, %ft3; selp.f32 %ft3, %ft4, %ft3, %p5; mul.rn.f32 %fg24, %ft3, %fgcap;
    div.rn.f32 %ft1, %fu24, %fucap; abs.f32 %ft2, %ft1; mul.rn.f32 %ft2, %ft2, 0fC038AA3B; ex2.approx.f32 %ft2, %ft2; sub.rn.f32 %ft3, 1.0, %ft2; add.rn.f32 %ft4, 1.0, %ft2; div.rn.f32 %ft3, %ft3, %ft4; setp.lt.f32 %p5, %ft1, 0.0; neg.f32 %ft4, %ft3; selp.f32 %ft3, %ft4, %ft3, %p5; mul.rn.f32 %fu24, %ft3, %fucap;
L_N4GU_NC24: mul.rn.f32 %fg24, %fg24, %ft0; mul.rn.f32 %fg24, %fg24, %fu24;
    mul.rn.f32 %fg25, %fg25, %fs2g; mul.rn.f32 %fu25, %fu25, %fs2u; mul.rn.f32 %ft0, %fg25, 0fBFB8AA3B; ex2.approx.f32 %ft0, %ft0; add.rn.f32 %ft0, %ft0, 1.0; rcp.approx.f32 %ft0, %ft0; @!%p9 bra L_N4GU_NC25;
    div.rn.f32 %ft1, %fg25, %fgcap; abs.f32 %ft2, %ft1; mul.rn.f32 %ft2, %ft2, 0fC038AA3B; ex2.approx.f32 %ft2, %ft2; sub.rn.f32 %ft3, 1.0, %ft2; add.rn.f32 %ft4, 1.0, %ft2; div.rn.f32 %ft3, %ft3, %ft4; setp.lt.f32 %p5, %ft1, 0.0; neg.f32 %ft4, %ft3; selp.f32 %ft3, %ft4, %ft3, %p5; mul.rn.f32 %fg25, %ft3, %fgcap;
    div.rn.f32 %ft1, %fu25, %fucap; abs.f32 %ft2, %ft1; mul.rn.f32 %ft2, %ft2, 0fC038AA3B; ex2.approx.f32 %ft2, %ft2; sub.rn.f32 %ft3, 1.0, %ft2; add.rn.f32 %ft4, 1.0, %ft2; div.rn.f32 %ft3, %ft3, %ft4; setp.lt.f32 %p5, %ft1, 0.0; neg.f32 %ft4, %ft3; selp.f32 %ft3, %ft4, %ft3, %p5; mul.rn.f32 %fu25, %ft3, %fucap;
L_N4GU_NC25: mul.rn.f32 %fg25, %fg25, %ft0; mul.rn.f32 %fg25, %fg25, %fu25;
    mul.rn.f32 %fg26, %fg26, %fs2g; mul.rn.f32 %fu26, %fu26, %fs2u; mul.rn.f32 %ft0, %fg26, 0fBFB8AA3B; ex2.approx.f32 %ft0, %ft0; add.rn.f32 %ft0, %ft0, 1.0; rcp.approx.f32 %ft0, %ft0; @!%p9 bra L_N4GU_NC26;
    div.rn.f32 %ft1, %fg26, %fgcap; abs.f32 %ft2, %ft1; mul.rn.f32 %ft2, %ft2, 0fC038AA3B; ex2.approx.f32 %ft2, %ft2; sub.rn.f32 %ft3, 1.0, %ft2; add.rn.f32 %ft4, 1.0, %ft2; div.rn.f32 %ft3, %ft3, %ft4; setp.lt.f32 %p5, %ft1, 0.0; neg.f32 %ft4, %ft3; selp.f32 %ft3, %ft4, %ft3, %p5; mul.rn.f32 %fg26, %ft3, %fgcap;
    div.rn.f32 %ft1, %fu26, %fucap; abs.f32 %ft2, %ft1; mul.rn.f32 %ft2, %ft2, 0fC038AA3B; ex2.approx.f32 %ft2, %ft2; sub.rn.f32 %ft3, 1.0, %ft2; add.rn.f32 %ft4, 1.0, %ft2; div.rn.f32 %ft3, %ft3, %ft4; setp.lt.f32 %p5, %ft1, 0.0; neg.f32 %ft4, %ft3; selp.f32 %ft3, %ft4, %ft3, %p5; mul.rn.f32 %fu26, %ft3, %fucap;
L_N4GU_NC26: mul.rn.f32 %fg26, %fg26, %ft0; mul.rn.f32 %fg26, %fg26, %fu26;
    mul.rn.f32 %fg27, %fg27, %fs2g; mul.rn.f32 %fu27, %fu27, %fs2u; mul.rn.f32 %ft0, %fg27, 0fBFB8AA3B; ex2.approx.f32 %ft0, %ft0; add.rn.f32 %ft0, %ft0, 1.0; rcp.approx.f32 %ft0, %ft0; @!%p9 bra L_N4GU_NC27;
    div.rn.f32 %ft1, %fg27, %fgcap; abs.f32 %ft2, %ft1; mul.rn.f32 %ft2, %ft2, 0fC038AA3B; ex2.approx.f32 %ft2, %ft2; sub.rn.f32 %ft3, 1.0, %ft2; add.rn.f32 %ft4, 1.0, %ft2; div.rn.f32 %ft3, %ft3, %ft4; setp.lt.f32 %p5, %ft1, 0.0; neg.f32 %ft4, %ft3; selp.f32 %ft3, %ft4, %ft3, %p5; mul.rn.f32 %fg27, %ft3, %fgcap;
    div.rn.f32 %ft1, %fu27, %fucap; abs.f32 %ft2, %ft1; mul.rn.f32 %ft2, %ft2, 0fC038AA3B; ex2.approx.f32 %ft2, %ft2; sub.rn.f32 %ft3, 1.0, %ft2; add.rn.f32 %ft4, 1.0, %ft2; div.rn.f32 %ft3, %ft3, %ft4; setp.lt.f32 %p5, %ft1, 0.0; neg.f32 %ft4, %ft3; selp.f32 %ft3, %ft4, %ft3, %p5; mul.rn.f32 %fu27, %ft3, %fucap;
L_N4GU_NC27: mul.rn.f32 %fg27, %fg27, %ft0; mul.rn.f32 %fg27, %fg27, %fu27;
    mul.rn.f32 %fg28, %fg28, %fs2g; mul.rn.f32 %fu28, %fu28, %fs2u; mul.rn.f32 %ft0, %fg28, 0fBFB8AA3B; ex2.approx.f32 %ft0, %ft0; add.rn.f32 %ft0, %ft0, 1.0; rcp.approx.f32 %ft0, %ft0; @!%p9 bra L_N4GU_NC28;
    div.rn.f32 %ft1, %fg28, %fgcap; abs.f32 %ft2, %ft1; mul.rn.f32 %ft2, %ft2, 0fC038AA3B; ex2.approx.f32 %ft2, %ft2; sub.rn.f32 %ft3, 1.0, %ft2; add.rn.f32 %ft4, 1.0, %ft2; div.rn.f32 %ft3, %ft3, %ft4; setp.lt.f32 %p5, %ft1, 0.0; neg.f32 %ft4, %ft3; selp.f32 %ft3, %ft4, %ft3, %p5; mul.rn.f32 %fg28, %ft3, %fgcap;
    div.rn.f32 %ft1, %fu28, %fucap; abs.f32 %ft2, %ft1; mul.rn.f32 %ft2, %ft2, 0fC038AA3B; ex2.approx.f32 %ft2, %ft2; sub.rn.f32 %ft3, 1.0, %ft2; add.rn.f32 %ft4, 1.0, %ft2; div.rn.f32 %ft3, %ft3, %ft4; setp.lt.f32 %p5, %ft1, 0.0; neg.f32 %ft4, %ft3; selp.f32 %ft3, %ft4, %ft3, %p5; mul.rn.f32 %fu28, %ft3, %fucap;
L_N4GU_NC28: mul.rn.f32 %fg28, %fg28, %ft0; mul.rn.f32 %fg28, %fg28, %fu28;
    mul.rn.f32 %fg29, %fg29, %fs2g; mul.rn.f32 %fu29, %fu29, %fs2u; mul.rn.f32 %ft0, %fg29, 0fBFB8AA3B; ex2.approx.f32 %ft0, %ft0; add.rn.f32 %ft0, %ft0, 1.0; rcp.approx.f32 %ft0, %ft0; @!%p9 bra L_N4GU_NC29;
    div.rn.f32 %ft1, %fg29, %fgcap; abs.f32 %ft2, %ft1; mul.rn.f32 %ft2, %ft2, 0fC038AA3B; ex2.approx.f32 %ft2, %ft2; sub.rn.f32 %ft3, 1.0, %ft2; add.rn.f32 %ft4, 1.0, %ft2; div.rn.f32 %ft3, %ft3, %ft4; setp.lt.f32 %p5, %ft1, 0.0; neg.f32 %ft4, %ft3; selp.f32 %ft3, %ft4, %ft3, %p5; mul.rn.f32 %fg29, %ft3, %fgcap;
    div.rn.f32 %ft1, %fu29, %fucap; abs.f32 %ft2, %ft1; mul.rn.f32 %ft2, %ft2, 0fC038AA3B; ex2.approx.f32 %ft2, %ft2; sub.rn.f32 %ft3, 1.0, %ft2; add.rn.f32 %ft4, 1.0, %ft2; div.rn.f32 %ft3, %ft3, %ft4; setp.lt.f32 %p5, %ft1, 0.0; neg.f32 %ft4, %ft3; selp.f32 %ft3, %ft4, %ft3, %p5; mul.rn.f32 %fu29, %ft3, %fucap;
L_N4GU_NC29: mul.rn.f32 %fg29, %fg29, %ft0; mul.rn.f32 %fg29, %fg29, %fu29;
    mul.rn.f32 %fg30, %fg30, %fs2g; mul.rn.f32 %fu30, %fu30, %fs2u; mul.rn.f32 %ft0, %fg30, 0fBFB8AA3B; ex2.approx.f32 %ft0, %ft0; add.rn.f32 %ft0, %ft0, 1.0; rcp.approx.f32 %ft0, %ft0; @!%p9 bra L_N4GU_NC30;
    div.rn.f32 %ft1, %fg30, %fgcap; abs.f32 %ft2, %ft1; mul.rn.f32 %ft2, %ft2, 0fC038AA3B; ex2.approx.f32 %ft2, %ft2; sub.rn.f32 %ft3, 1.0, %ft2; add.rn.f32 %ft4, 1.0, %ft2; div.rn.f32 %ft3, %ft3, %ft4; setp.lt.f32 %p5, %ft1, 0.0; neg.f32 %ft4, %ft3; selp.f32 %ft3, %ft4, %ft3, %p5; mul.rn.f32 %fg30, %ft3, %fgcap;
    div.rn.f32 %ft1, %fu30, %fucap; abs.f32 %ft2, %ft1; mul.rn.f32 %ft2, %ft2, 0fC038AA3B; ex2.approx.f32 %ft2, %ft2; sub.rn.f32 %ft3, 1.0, %ft2; add.rn.f32 %ft4, 1.0, %ft2; div.rn.f32 %ft3, %ft3, %ft4; setp.lt.f32 %p5, %ft1, 0.0; neg.f32 %ft4, %ft3; selp.f32 %ft3, %ft4, %ft3, %p5; mul.rn.f32 %fu30, %ft3, %fucap;
L_N4GU_NC30: mul.rn.f32 %fg30, %fg30, %ft0; mul.rn.f32 %fg30, %fg30, %fu30;
    mul.rn.f32 %fg31, %fg31, %fs2g; mul.rn.f32 %fu31, %fu31, %fs2u; mul.rn.f32 %ft0, %fg31, 0fBFB8AA3B; ex2.approx.f32 %ft0, %ft0; add.rn.f32 %ft0, %ft0, 1.0; rcp.approx.f32 %ft0, %ft0; @!%p9 bra L_N4GU_NC31;
    div.rn.f32 %ft1, %fg31, %fgcap; abs.f32 %ft2, %ft1; mul.rn.f32 %ft2, %ft2, 0fC038AA3B; ex2.approx.f32 %ft2, %ft2; sub.rn.f32 %ft3, 1.0, %ft2; add.rn.f32 %ft4, 1.0, %ft2; div.rn.f32 %ft3, %ft3, %ft4; setp.lt.f32 %p5, %ft1, 0.0; neg.f32 %ft4, %ft3; selp.f32 %ft3, %ft4, %ft3, %p5; mul.rn.f32 %fg31, %ft3, %fgcap;
    div.rn.f32 %ft1, %fu31, %fucap; abs.f32 %ft2, %ft1; mul.rn.f32 %ft2, %ft2, 0fC038AA3B; ex2.approx.f32 %ft2, %ft2; sub.rn.f32 %ft3, 1.0, %ft2; add.rn.f32 %ft4, 1.0, %ft2; div.rn.f32 %ft3, %ft3, %ft4; setp.lt.f32 %p5, %ft1, 0.0; neg.f32 %ft4, %ft3; selp.f32 %ft3, %ft4, %ft3, %p5; mul.rn.f32 %fu31, %ft3, %fucap;
L_N4GU_NC31: mul.rn.f32 %fg31, %fg31, %ft0; mul.rn.f32 %fg31, %fg31, %fu31;
    @%p0 st.global.v2.f32 [%rd_o0 + 0], {%fg0, %fg1}; @%p1 st.global.v2.f32 [%rd_o1 + 0], {%fg2, %fg3};
    @%p0 st.global.v2.f32 [%rd_o0 + 32], {%fg4, %fg5}; @%p1 st.global.v2.f32 [%rd_o1 + 32], {%fg6, %fg7};
    @%p0 st.global.v2.f32 [%rd_o0 + 64], {%fg8, %fg9}; @%p1 st.global.v2.f32 [%rd_o1 + 64], {%fg10, %fg11};
    @%p0 st.global.v2.f32 [%rd_o0 + 96], {%fg12, %fg13}; @%p1 st.global.v2.f32 [%rd_o1 + 96], {%fg14, %fg15};
    @%p0 st.global.v2.f32 [%rd_o0 + 128], {%fg16, %fg17}; @%p1 st.global.v2.f32 [%rd_o1 + 128], {%fg18, %fg19};
    @%p0 st.global.v2.f32 [%rd_o0 + 160], {%fg20, %fg21}; @%p1 st.global.v2.f32 [%rd_o1 + 160], {%fg22, %fg23};
    @%p0 st.global.v2.f32 [%rd_o0 + 192], {%fg24, %fg25}; @%p1 st.global.v2.f32 [%rd_o1 + 192], {%fg26, %fg27};
    @%p0 st.global.v2.f32 [%rd_o0 + 224], {%fg28, %fg29}; @%p1 st.global.v2.f32 [%rd_o1 + 224], {%fg30, %fg31};
L_N4GU_EXIT:
    ret;
}

// q_blocks_nvfp4_moe_wgmma_down (BM=64, BN=64, BK=64, Hopper WGMMA BF16, compact tiled)
.visible .entry q_blocks_nvfp4_moe_wgmma_down(
    .param .u64 p_act, .param .u64 p_slab,
    .param .u64 p_scale2,
    .param .u64 p_pairs, .param .u64 p_wts, .param .u64 p_cnt, .param .u64 p_tmp,
    .param .u64 p_stride, .param .u32 p_off_dw, .param .u32 p_off_ds,
    .param .u32 p_H, .param .u32 p_I, .param .u32 p_max_m
) {
    .shared .align 1024 .b8 s_x[16384];
    .shared .align 1024 .b8 s_w[16384];
    .shared .align 16 .u32 s_pair[64];
    .shared .align 16 .f32 s_wt[64];
    .shared .align 16 .f32 s_e2m1[16];
    .reg .pred %p<12>, %p_z;
    .reg .u32 %r<44>, %r_nib, %r_sc, %r_tmp0, %r_w0, %r_w1;
    .reg .u64 %rd<28>, %rd_x0, %rd_x1, %rd_x2, %rd_x3, %rd_t, %rd_lut;
    .reg .u64 %rd_da0, %rd_da1, %rd_db0, %rd_db1, %rd_da, %rd_db, %rd_ta, %rd_tb;
    .reg .u64 %rd_sx0, %rd_sx1, %rd_sw0, %rd_sw1, %rd_o0, %rd_o1;
    .reg .u64 %rd_dw0, %rd_ds0, %rd_ws16, %rd_ss16, %rd_kfx, %rd_kw, %rd_ks;
    .reg .f32 %fa<32>, %f<10>, %fs, %fs2d, %fwt0, %fwt1;
    .reg .b32 %hb<4>, %h2;
    .reg .b16 %h0, %h1, %ha, %hb;
    ld.param.u64 %rd0, [p_act]; ld.param.u64 %rd1, [p_slab];
    ld.param.u64 %rd2, [p_scale2];
    ld.param.u64 %rd3, [p_pairs]; ld.param.u64 %rd4, [p_wts]; ld.param.u64 %rd5, [p_cnt]; ld.param.u64 %rd6, [p_tmp];
    ld.param.u64 %rd7, [p_stride];
    mov.u32 %r30, %ctaid.y; ld.global.u32 %r31, [%rd5 + 3072]; setp.ge.u32 %p0, %r30, %r31;
    @%p0 bra L_N4DN_EXIT;
    cvt.u64.u32 %rd8, %r30; shl.b64 %rd8, %rd8, 2; add.u64 %rd8, %rd8, 4096; add.u64 %rd8, %rd5, %rd8;
    ld.global.u32 %r31, [%rd8]; shr.u32 %r32, %r31, 16; and.b32 %r36, %r31, 0xFFFF; shl.b32 %r36, %r36, 6;
    cvt.u64.u32 %rd8, %r32; shl.b64 %rd8, %rd8, 2; add.u64 %rd8, %rd5, %rd8;
    ld.global.u32 %r33, [%rd8]; ld.global.u32 %r42, [%rd8 + 2048]; add.u32 %r43, %r42, %r36;
    sub.u32 %r37, %r33, %r36; min.u32 %r37, %r37, 64; sub.u32 %r38, %r37, 1;
    ld.param.u32 %r11, [p_H]; ld.param.u32 %r12, [p_I]; ld.param.u32 %r14, [p_max_m];
    mov.u32 %r0, %tid.x; shr.u32 %r2, %r0, 5; and.b32 %r3, %r0, 31; shr.u32 %r4, %r3, 2; and.b32 %r5, %r3, 3;
    mov.u32 %r6, %ctaid.x; shl.b32 %r6, %r6, 6; shr.u32 %r15, %r12, 6;
    mov.u64 %rd_lut, s_e2m1;
    setp.lt.u32 %p1, %r0, 16; @!%p1 bra L_N4DN_LUTD;
    and.b32 %r21, %r0, 7; and.b32 %r22, %r0, 8; shl.b32 %r22, %r22, 28;
    mov.f32 %f0, 0.0;
    setp.eq.u32 %p3, %r21, 1; selp.f32 %f0, 0.5, %f0, %p3;
    setp.eq.u32 %p3, %r21, 2; selp.f32 %f0, 1.0, %f0, %p3;
    setp.eq.u32 %p3, %r21, 3; selp.f32 %f0, 1.5, %f0, %p3;
    setp.eq.u32 %p3, %r21, 4; selp.f32 %f0, 2.0, %f0, %p3;
    setp.eq.u32 %p3, %r21, 5; selp.f32 %f0, 3.0, %f0, %p3;
    setp.eq.u32 %p3, %r21, 6; selp.f32 %f0, 4.0, %f0, %p3;
    setp.eq.u32 %p3, %r21, 7; selp.f32 %f0, 6.0, %f0, %p3;
    mov.b32 %r21, %f0; or.b32 %r21, %r21, %r22; mov.b32 %f0, %r21;
    shl.b32 %r22, %r0, 2; cvt.u64.u32 %rd8, %r22; add.u64 %rd8, %rd_lut, %rd8; st.shared.f32 [%rd8], %f0;
L_N4DN_LUTD:
    mul.lo.u32 %r21, %r32, 3; cvt.u64.u32 %rd8, %r21; shl.b64 %rd8, %rd8, 2; add.u64 %rd8, %rd2, %rd8;
    ld.global.nc.f32 %fs2d, [%rd8 + 8];
    mov.u64 %rd9, s_pair; mov.u64 %rd10, s_wt;
    mul.wide.u32 %rd8, %r32, %r14; cvt.u64.u32 %rd11, %r36; add.u64 %rd8, %rd8, %rd11; shl.b64 %rd8, %rd8, 2;
    setp.lt.u32 %p1, %r0, 64; @!%p1 bra L_N4DN_TD;
    min.u32 %r21, %r0, %r38; cvt.u64.u32 %rd11, %r21; shl.b64 %rd11, %rd11, 2; add.u64 %rd11, %rd8, %rd11;
    add.u64 %rd12, %rd3, %rd11; ld.global.nc.u32 %r22, [%rd12];
    add.u64 %rd12, %rd4, %rd11; ld.global.nc.f32 %f0, [%rd12]; mul.rn.f32 %f0, %f0, %fs2d;
    cvt.u64.u32 %rd12, %r0; shl.b64 %rd12, %rd12, 2; add.u64 %rd13, %rd9, %rd12; st.shared.u32 [%rd13], %r22;
    add.u64 %rd13, %rd10, %rd12; st.shared.f32 [%rd13], %f0;
L_N4DN_TD:
    bar.sync 0;
    and.b32 %r16, %r0, 7; shr.u32 %r17, %r0, 3;
    and.b32 %r18, %r17, 7; xor.b32 %r18, %r16, %r18;
    shl.b32 %r19, %r17, 7; shl.b32 %r18, %r18, 4; add.u32 %r19, %r19, %r18;
    shl.b32 %r27, %r16, 5; cvt.u64.u32 %rd11, %r27;
    add.u32 %r21, %r17, 0; min.u32 %r21, %r21, %r38; add.u32 %r21, %r43, %r21;
    mul.wide.u32 %rd_x0, %r21, %r12; shl.b64 %rd_x0, %rd_x0, 2; add.u64 %rd_x0, %rd_x0, %rd11; add.u64 %rd_x0, %rd0, %rd_x0;
    add.u32 %r21, %r17, 16; min.u32 %r21, %r21, %r38; add.u32 %r21, %r43, %r21;
    mul.wide.u32 %rd_x1, %r21, %r12; shl.b64 %rd_x1, %rd_x1, 2; add.u64 %rd_x1, %rd_x1, %rd11; add.u64 %rd_x1, %rd0, %rd_x1;
    add.u32 %r21, %r17, 32; min.u32 %r21, %r21, %r38; add.u32 %r21, %r43, %r21;
    mul.wide.u32 %rd_x2, %r21, %r12; shl.b64 %rd_x2, %rd_x2, 2; add.u64 %rd_x2, %rd_x2, %rd11; add.u64 %rd_x2, %rd0, %rd_x2;
    add.u32 %r21, %r17, 48; min.u32 %r21, %r21, %r38; add.u32 %r21, %r43, %r21;
    mul.wide.u32 %rd_x3, %r21, %r12; shl.b64 %rd_x3, %rd_x3, 2; add.u64 %rd_x3, %rd_x3, %rd11; add.u64 %rd_x3, %rd0, %rd_x3;
    cvt.u64.u32 %rd12, %r32; mul.lo.u64 %rd12, %rd12, %rd7; add.u64 %rd12, %rd1, %rd12;
    ld.param.u32 %r21, [p_off_dw]; ld.param.u32 %r22, [p_off_ds]; add.u32 %r25, %r6, %r17;
    shr.u32 %r26, %r12, 1; shr.u32 %r27, %r12, 4;
    shl.b32 %r34, %r16, 2; cvt.u64.u32 %rd13, %r34;
    shr.u32 %r35, %r16, 1; cvt.u64.u32 %rd14, %r35;
    mul.wide.u32 %rd15, %r25, %r26; add.u64 %rd15, %rd15, %rd13; cvt.u64.u32 %rd16, %r21; add.u64 %rd_dw0, %rd12, %rd16; add.u64 %rd_dw0, %rd_dw0, %rd15;
    mul.wide.u32 %rd15, %r25, %r27; add.u64 %rd15, %rd15, %rd14; cvt.u64.u32 %rd16, %r22; add.u64 %rd_ds0, %rd12, %rd16; add.u64 %rd_ds0, %rd_ds0, %rd15;
    cvt.u64.u32 %rd_ws16, %r26; shl.b64 %rd_ws16, %rd_ws16, 4;
    cvt.u64.u32 %rd_ss16, %r27; shl.b64 %rd_ss16, %rd_ss16, 4;
    mov.u64 %rd11, s_x; cvt.u64.u32 %rd12, %r19; add.u64 %rd_sx0, %rd11, %rd12; add.u64 %rd_sx1, %rd_sx0, 8192;
    and.b64 %rd_da0, %rd11, 0x3FFFF; shr.b64 %rd_da0, %rd_da0, 4; or.b64 %rd_da0, %rd_da0, 0x4000004000010000; add.u64 %rd_da1, %rd_da0, 512;
    mov.u64 %rd11, s_w; add.u64 %rd_sw0, %rd11, %rd12; add.u64 %rd_sw1, %rd_sw0, 8192;
    and.b64 %rd_db0, %rd11, 0x3FFFF; shr.b64 %rd_db0, %rd_db0, 4; or.b64 %rd_db0, %rd_db0, 0x4000004000010000; add.u64 %rd_db1, %rd_db0, 512;
    mov.f32 %fa0, 0.0; mov.f32 %fa1, 0.0; mov.f32 %fa2, 0.0; mov.f32 %fa3, 0.0;
    mov.f32 %fa4, 0.0; mov.f32 %fa5, 0.0; mov.f32 %fa6, 0.0; mov.f32 %fa7, 0.0;
    mov.f32 %fa8, 0.0; mov.f32 %fa9, 0.0; mov.f32 %fa10, 0.0; mov.f32 %fa11, 0.0;
    mov.f32 %fa12, 0.0; mov.f32 %fa13, 0.0; mov.f32 %fa14, 0.0; mov.f32 %fa15, 0.0;
    mov.f32 %fa16, 0.0; mov.f32 %fa17, 0.0; mov.f32 %fa18, 0.0; mov.f32 %fa19, 0.0;
    mov.f32 %fa20, 0.0; mov.f32 %fa21, 0.0; mov.f32 %fa22, 0.0; mov.f32 %fa23, 0.0;
    mov.f32 %fa24, 0.0; mov.f32 %fa25, 0.0; mov.f32 %fa26, 0.0; mov.f32 %fa27, 0.0;
    mov.f32 %fa28, 0.0; mov.f32 %fa29, 0.0; mov.f32 %fa30, 0.0; mov.f32 %fa31, 0.0;
    mov.u64 %rd_kfx, 0; mov.u64 %rd_kw, 0; mov.u64 %rd_ks, 0;
    add.u64 %rd18, %rd_x0, %rd_kfx; ld.global.nc.v4.f32 {%f0, %f1, %f2, %f3}, [%rd18 + 0]; ld.global.nc.v4.f32 {%f4, %f5, %f6, %f7}, [%rd18 + 16];
    cvt.rn.bf16x2.f32 %hb0, %f1, %f0; cvt.rn.bf16x2.f32 %hb1, %f3, %f2; cvt.rn.bf16x2.f32 %hb2, %f5, %f4; cvt.rn.bf16x2.f32 %hb3, %f7, %f6;
    st.shared.v4.b32 [%rd_sx0 + 0], {%hb0, %hb1, %hb2, %hb3};
    add.u64 %rd18, %rd_x1, %rd_kfx; ld.global.nc.v4.f32 {%f0, %f1, %f2, %f3}, [%rd18 + 0]; ld.global.nc.v4.f32 {%f4, %f5, %f6, %f7}, [%rd18 + 16];
    cvt.rn.bf16x2.f32 %hb0, %f1, %f0; cvt.rn.bf16x2.f32 %hb1, %f3, %f2; cvt.rn.bf16x2.f32 %hb2, %f5, %f4; cvt.rn.bf16x2.f32 %hb3, %f7, %f6;
    st.shared.v4.b32 [%rd_sx0 + 2048], {%hb0, %hb1, %hb2, %hb3};
    add.u64 %rd18, %rd_x2, %rd_kfx; ld.global.nc.v4.f32 {%f0, %f1, %f2, %f3}, [%rd18 + 0]; ld.global.nc.v4.f32 {%f4, %f5, %f6, %f7}, [%rd18 + 16];
    cvt.rn.bf16x2.f32 %hb0, %f1, %f0; cvt.rn.bf16x2.f32 %hb1, %f3, %f2; cvt.rn.bf16x2.f32 %hb2, %f5, %f4; cvt.rn.bf16x2.f32 %hb3, %f7, %f6;
    st.shared.v4.b32 [%rd_sx0 + 4096], {%hb0, %hb1, %hb2, %hb3};
    add.u64 %rd18, %rd_x3, %rd_kfx; ld.global.nc.v4.f32 {%f0, %f1, %f2, %f3}, [%rd18 + 0]; ld.global.nc.v4.f32 {%f4, %f5, %f6, %f7}, [%rd18 + 16];
    cvt.rn.bf16x2.f32 %hb0, %f1, %f0; cvt.rn.bf16x2.f32 %hb1, %f3, %f2; cvt.rn.bf16x2.f32 %hb2, %f5, %f4; cvt.rn.bf16x2.f32 %hb3, %f7, %f6;
    st.shared.v4.b32 [%rd_sx0 + 6144], {%hb0, %hb1, %hb2, %hb3};
    add.u64 %rd18, %rd_dw0, %rd_kw; add.u64 %rd19, %rd_ds0, %rd_ks;
    ld.global.nc.u32 %r_nib, [%rd18]; ld.global.nc.u8 %r_sc, [%rd19]; cvt.u16.u32 %h0, %r_sc; cvt.rn.f16x2.e4m3x2 %h2, %h0; mov.b32 {%h0, %h1}, %h2; cvt.f32.f16 %fs, %h0;
    and.b32 %r_tmp0, %r_nib, 15; shl.b32 %r_tmp0, %r_tmp0, 2; cvt.u64.u32 %rd_t, %r_tmp0; add.u64 %rd_t, %rd_lut, %rd_t; ld.shared.f32 %f0, [%rd_t]; mul.rn.f32 %f0, %f0, %fs; shr.u32 %r_tmp0, %r_nib, 4; and.b32 %r_tmp0, %r_tmp0, 15; shl.b32 %r_tmp0, %r_tmp0, 2; cvt.u64.u32 %rd_t, %r_tmp0; add.u64 %rd_t, %rd_lut, %rd_t; ld.shared.f32 %f1, [%rd_t]; mul.rn.f32 %f1, %f1, %fs;
    shr.u32 %r_tmp0, %r_nib, 8; and.b32 %r_tmp0, %r_tmp0, 15; shl.b32 %r_tmp0, %r_tmp0, 2; cvt.u64.u32 %rd_t, %r_tmp0; add.u64 %rd_t, %rd_lut, %rd_t; ld.shared.f32 %f2, [%rd_t]; mul.rn.f32 %f2, %f2, %fs; shr.u32 %r_tmp0, %r_nib, 12; and.b32 %r_tmp0, %r_tmp0, 15; shl.b32 %r_tmp0, %r_tmp0, 2; cvt.u64.u32 %rd_t, %r_tmp0; add.u64 %rd_t, %rd_lut, %rd_t; ld.shared.f32 %f3, [%rd_t]; mul.rn.f32 %f3, %f3, %fs;
    shr.u32 %r_tmp0, %r_nib, 16; and.b32 %r_tmp0, %r_tmp0, 15; shl.b32 %r_tmp0, %r_tmp0, 2; cvt.u64.u32 %rd_t, %r_tmp0; add.u64 %rd_t, %rd_lut, %rd_t; ld.shared.f32 %f4, [%rd_t]; mul.rn.f32 %f4, %f4, %fs; shr.u32 %r_tmp0, %r_nib, 20; and.b32 %r_tmp0, %r_tmp0, 15; shl.b32 %r_tmp0, %r_tmp0, 2; cvt.u64.u32 %rd_t, %r_tmp0; add.u64 %rd_t, %rd_lut, %rd_t; ld.shared.f32 %f5, [%rd_t]; mul.rn.f32 %f5, %f5, %fs;
    shr.u32 %r_tmp0, %r_nib, 24; and.b32 %r_tmp0, %r_tmp0, 15; shl.b32 %r_tmp0, %r_tmp0, 2; cvt.u64.u32 %rd_t, %r_tmp0; add.u64 %rd_t, %rd_lut, %rd_t; ld.shared.f32 %f6, [%rd_t]; mul.rn.f32 %f6, %f6, %fs; shr.u32 %r_tmp0, %r_nib, 28; and.b32 %r_tmp0, %r_tmp0, 15; shl.b32 %r_tmp0, %r_tmp0, 2; cvt.u64.u32 %rd_t, %r_tmp0; add.u64 %rd_t, %rd_lut, %rd_t; ld.shared.f32 %f7, [%rd_t]; mul.rn.f32 %f7, %f7, %fs;
    cvt.rn.bf16x2.f32 %hb0, %f1, %f0; cvt.rn.bf16x2.f32 %hb1, %f3, %f2; cvt.rn.bf16x2.f32 %hb2, %f5, %f4; cvt.rn.bf16x2.f32 %hb3, %f7, %f6; st.shared.v4.b32 [%rd_sw0 + 0], {%hb0, %hb1, %hb2, %hb3};
    add.u64 %rd18, %rd18, %rd_ws16; add.u64 %rd19, %rd19, %rd_ss16;
    ld.global.nc.u32 %r_nib, [%rd18]; ld.global.nc.u8 %r_sc, [%rd19]; cvt.u16.u32 %h0, %r_sc; cvt.rn.f16x2.e4m3x2 %h2, %h0; mov.b32 {%h0, %h1}, %h2; cvt.f32.f16 %fs, %h0;
    and.b32 %r_tmp0, %r_nib, 15; shl.b32 %r_tmp0, %r_tmp0, 2; cvt.u64.u32 %rd_t, %r_tmp0; add.u64 %rd_t, %rd_lut, %rd_t; ld.shared.f32 %f0, [%rd_t]; mul.rn.f32 %f0, %f0, %fs; shr.u32 %r_tmp0, %r_nib, 4; and.b32 %r_tmp0, %r_tmp0, 15; shl.b32 %r_tmp0, %r_tmp0, 2; cvt.u64.u32 %rd_t, %r_tmp0; add.u64 %rd_t, %rd_lut, %rd_t; ld.shared.f32 %f1, [%rd_t]; mul.rn.f32 %f1, %f1, %fs;
    shr.u32 %r_tmp0, %r_nib, 8; and.b32 %r_tmp0, %r_tmp0, 15; shl.b32 %r_tmp0, %r_tmp0, 2; cvt.u64.u32 %rd_t, %r_tmp0; add.u64 %rd_t, %rd_lut, %rd_t; ld.shared.f32 %f2, [%rd_t]; mul.rn.f32 %f2, %f2, %fs; shr.u32 %r_tmp0, %r_nib, 12; and.b32 %r_tmp0, %r_tmp0, 15; shl.b32 %r_tmp0, %r_tmp0, 2; cvt.u64.u32 %rd_t, %r_tmp0; add.u64 %rd_t, %rd_lut, %rd_t; ld.shared.f32 %f3, [%rd_t]; mul.rn.f32 %f3, %f3, %fs;
    shr.u32 %r_tmp0, %r_nib, 16; and.b32 %r_tmp0, %r_tmp0, 15; shl.b32 %r_tmp0, %r_tmp0, 2; cvt.u64.u32 %rd_t, %r_tmp0; add.u64 %rd_t, %rd_lut, %rd_t; ld.shared.f32 %f4, [%rd_t]; mul.rn.f32 %f4, %f4, %fs; shr.u32 %r_tmp0, %r_nib, 20; and.b32 %r_tmp0, %r_tmp0, 15; shl.b32 %r_tmp0, %r_tmp0, 2; cvt.u64.u32 %rd_t, %r_tmp0; add.u64 %rd_t, %rd_lut, %rd_t; ld.shared.f32 %f5, [%rd_t]; mul.rn.f32 %f5, %f5, %fs;
    shr.u32 %r_tmp0, %r_nib, 24; and.b32 %r_tmp0, %r_tmp0, 15; shl.b32 %r_tmp0, %r_tmp0, 2; cvt.u64.u32 %rd_t, %r_tmp0; add.u64 %rd_t, %rd_lut, %rd_t; ld.shared.f32 %f6, [%rd_t]; mul.rn.f32 %f6, %f6, %fs; shr.u32 %r_tmp0, %r_nib, 28; and.b32 %r_tmp0, %r_tmp0, 15; shl.b32 %r_tmp0, %r_tmp0, 2; cvt.u64.u32 %rd_t, %r_tmp0; add.u64 %rd_t, %rd_lut, %rd_t; ld.shared.f32 %f7, [%rd_t]; mul.rn.f32 %f7, %f7, %fs;
    cvt.rn.bf16x2.f32 %hb0, %f1, %f0; cvt.rn.bf16x2.f32 %hb1, %f3, %f2; cvt.rn.bf16x2.f32 %hb2, %f5, %f4; cvt.rn.bf16x2.f32 %hb3, %f7, %f6; st.shared.v4.b32 [%rd_sw0 + 2048], {%hb0, %hb1, %hb2, %hb3};
    add.u64 %rd18, %rd18, %rd_ws16; add.u64 %rd19, %rd19, %rd_ss16;
    ld.global.nc.u32 %r_nib, [%rd18]; ld.global.nc.u8 %r_sc, [%rd19]; cvt.u16.u32 %h0, %r_sc; cvt.rn.f16x2.e4m3x2 %h2, %h0; mov.b32 {%h0, %h1}, %h2; cvt.f32.f16 %fs, %h0;
    and.b32 %r_tmp0, %r_nib, 15; shl.b32 %r_tmp0, %r_tmp0, 2; cvt.u64.u32 %rd_t, %r_tmp0; add.u64 %rd_t, %rd_lut, %rd_t; ld.shared.f32 %f0, [%rd_t]; mul.rn.f32 %f0, %f0, %fs; shr.u32 %r_tmp0, %r_nib, 4; and.b32 %r_tmp0, %r_tmp0, 15; shl.b32 %r_tmp0, %r_tmp0, 2; cvt.u64.u32 %rd_t, %r_tmp0; add.u64 %rd_t, %rd_lut, %rd_t; ld.shared.f32 %f1, [%rd_t]; mul.rn.f32 %f1, %f1, %fs;
    shr.u32 %r_tmp0, %r_nib, 8; and.b32 %r_tmp0, %r_tmp0, 15; shl.b32 %r_tmp0, %r_tmp0, 2; cvt.u64.u32 %rd_t, %r_tmp0; add.u64 %rd_t, %rd_lut, %rd_t; ld.shared.f32 %f2, [%rd_t]; mul.rn.f32 %f2, %f2, %fs; shr.u32 %r_tmp0, %r_nib, 12; and.b32 %r_tmp0, %r_tmp0, 15; shl.b32 %r_tmp0, %r_tmp0, 2; cvt.u64.u32 %rd_t, %r_tmp0; add.u64 %rd_t, %rd_lut, %rd_t; ld.shared.f32 %f3, [%rd_t]; mul.rn.f32 %f3, %f3, %fs;
    shr.u32 %r_tmp0, %r_nib, 16; and.b32 %r_tmp0, %r_tmp0, 15; shl.b32 %r_tmp0, %r_tmp0, 2; cvt.u64.u32 %rd_t, %r_tmp0; add.u64 %rd_t, %rd_lut, %rd_t; ld.shared.f32 %f4, [%rd_t]; mul.rn.f32 %f4, %f4, %fs; shr.u32 %r_tmp0, %r_nib, 20; and.b32 %r_tmp0, %r_tmp0, 15; shl.b32 %r_tmp0, %r_tmp0, 2; cvt.u64.u32 %rd_t, %r_tmp0; add.u64 %rd_t, %rd_lut, %rd_t; ld.shared.f32 %f5, [%rd_t]; mul.rn.f32 %f5, %f5, %fs;
    shr.u32 %r_tmp0, %r_nib, 24; and.b32 %r_tmp0, %r_tmp0, 15; shl.b32 %r_tmp0, %r_tmp0, 2; cvt.u64.u32 %rd_t, %r_tmp0; add.u64 %rd_t, %rd_lut, %rd_t; ld.shared.f32 %f6, [%rd_t]; mul.rn.f32 %f6, %f6, %fs; shr.u32 %r_tmp0, %r_nib, 28; and.b32 %r_tmp0, %r_tmp0, 15; shl.b32 %r_tmp0, %r_tmp0, 2; cvt.u64.u32 %rd_t, %r_tmp0; add.u64 %rd_t, %rd_lut, %rd_t; ld.shared.f32 %f7, [%rd_t]; mul.rn.f32 %f7, %f7, %fs;
    cvt.rn.bf16x2.f32 %hb0, %f1, %f0; cvt.rn.bf16x2.f32 %hb1, %f3, %f2; cvt.rn.bf16x2.f32 %hb2, %f5, %f4; cvt.rn.bf16x2.f32 %hb3, %f7, %f6; st.shared.v4.b32 [%rd_sw0 + 4096], {%hb0, %hb1, %hb2, %hb3};
    add.u64 %rd18, %rd18, %rd_ws16; add.u64 %rd19, %rd19, %rd_ss16;
    ld.global.nc.u32 %r_nib, [%rd18]; ld.global.nc.u8 %r_sc, [%rd19]; cvt.u16.u32 %h0, %r_sc; cvt.rn.f16x2.e4m3x2 %h2, %h0; mov.b32 {%h0, %h1}, %h2; cvt.f32.f16 %fs, %h0;
    and.b32 %r_tmp0, %r_nib, 15; shl.b32 %r_tmp0, %r_tmp0, 2; cvt.u64.u32 %rd_t, %r_tmp0; add.u64 %rd_t, %rd_lut, %rd_t; ld.shared.f32 %f0, [%rd_t]; mul.rn.f32 %f0, %f0, %fs; shr.u32 %r_tmp0, %r_nib, 4; and.b32 %r_tmp0, %r_tmp0, 15; shl.b32 %r_tmp0, %r_tmp0, 2; cvt.u64.u32 %rd_t, %r_tmp0; add.u64 %rd_t, %rd_lut, %rd_t; ld.shared.f32 %f1, [%rd_t]; mul.rn.f32 %f1, %f1, %fs;
    shr.u32 %r_tmp0, %r_nib, 8; and.b32 %r_tmp0, %r_tmp0, 15; shl.b32 %r_tmp0, %r_tmp0, 2; cvt.u64.u32 %rd_t, %r_tmp0; add.u64 %rd_t, %rd_lut, %rd_t; ld.shared.f32 %f2, [%rd_t]; mul.rn.f32 %f2, %f2, %fs; shr.u32 %r_tmp0, %r_nib, 12; and.b32 %r_tmp0, %r_tmp0, 15; shl.b32 %r_tmp0, %r_tmp0, 2; cvt.u64.u32 %rd_t, %r_tmp0; add.u64 %rd_t, %rd_lut, %rd_t; ld.shared.f32 %f3, [%rd_t]; mul.rn.f32 %f3, %f3, %fs;
    shr.u32 %r_tmp0, %r_nib, 16; and.b32 %r_tmp0, %r_tmp0, 15; shl.b32 %r_tmp0, %r_tmp0, 2; cvt.u64.u32 %rd_t, %r_tmp0; add.u64 %rd_t, %rd_lut, %rd_t; ld.shared.f32 %f4, [%rd_t]; mul.rn.f32 %f4, %f4, %fs; shr.u32 %r_tmp0, %r_nib, 20; and.b32 %r_tmp0, %r_tmp0, 15; shl.b32 %r_tmp0, %r_tmp0, 2; cvt.u64.u32 %rd_t, %r_tmp0; add.u64 %rd_t, %rd_lut, %rd_t; ld.shared.f32 %f5, [%rd_t]; mul.rn.f32 %f5, %f5, %fs;
    shr.u32 %r_tmp0, %r_nib, 24; and.b32 %r_tmp0, %r_tmp0, 15; shl.b32 %r_tmp0, %r_tmp0, 2; cvt.u64.u32 %rd_t, %r_tmp0; add.u64 %rd_t, %rd_lut, %rd_t; ld.shared.f32 %f6, [%rd_t]; mul.rn.f32 %f6, %f6, %fs; shr.u32 %r_tmp0, %r_nib, 28; and.b32 %r_tmp0, %r_tmp0, 15; shl.b32 %r_tmp0, %r_tmp0, 2; cvt.u64.u32 %rd_t, %r_tmp0; add.u64 %rd_t, %rd_lut, %rd_t; ld.shared.f32 %f7, [%rd_t]; mul.rn.f32 %f7, %f7, %fs;
    cvt.rn.bf16x2.f32 %hb0, %f1, %f0; cvt.rn.bf16x2.f32 %hb1, %f3, %f2; cvt.rn.bf16x2.f32 %hb2, %f5, %f4; cvt.rn.bf16x2.f32 %hb3, %f7, %f6; st.shared.v4.b32 [%rd_sw0 + 6144], {%hb0, %hb1, %hb2, %hb3};
    bar.sync 0; fence.proxy.async.shared::cta;
    mov.u32 %r28, 0;
L_N4DN_KB:
    and.b32 %r29, %r28, 1; setp.eq.u32 %p6, %r29, 0;
    selp.u64 %rd_da, %rd_da0, %rd_da1, %p6; selp.u64 %rd_db, %rd_db0, %rd_db1, %p6;
    wgmma.fence.sync.aligned;
    wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%fa0,%fa1,%fa2,%fa3,%fa4,%fa5,%fa6,%fa7,%fa8,%fa9,%fa10,%fa11,%fa12,%fa13,%fa14,%fa15,%fa16,%fa17,%fa18,%fa19,%fa20,%fa21,%fa22,%fa23,%fa24,%fa25,%fa26,%fa27,%fa28,%fa29,%fa30,%fa31}, %rd_da, %rd_db, 1, 1, 1, 0, 0;
    add.u64 %rd_ta, %rd_da, 2; add.u64 %rd_tb, %rd_db, 2;
    wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%fa0,%fa1,%fa2,%fa3,%fa4,%fa5,%fa6,%fa7,%fa8,%fa9,%fa10,%fa11,%fa12,%fa13,%fa14,%fa15,%fa16,%fa17,%fa18,%fa19,%fa20,%fa21,%fa22,%fa23,%fa24,%fa25,%fa26,%fa27,%fa28,%fa29,%fa30,%fa31}, %rd_ta, %rd_tb, 1, 1, 1, 0, 0;
    add.u64 %rd_ta, %rd_da, 4; add.u64 %rd_tb, %rd_db, 4;
    wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%fa0,%fa1,%fa2,%fa3,%fa4,%fa5,%fa6,%fa7,%fa8,%fa9,%fa10,%fa11,%fa12,%fa13,%fa14,%fa15,%fa16,%fa17,%fa18,%fa19,%fa20,%fa21,%fa22,%fa23,%fa24,%fa25,%fa26,%fa27,%fa28,%fa29,%fa30,%fa31}, %rd_ta, %rd_tb, 1, 1, 1, 0, 0;
    add.u64 %rd_ta, %rd_da, 6; add.u64 %rd_tb, %rd_db, 6;
    wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%fa0,%fa1,%fa2,%fa3,%fa4,%fa5,%fa6,%fa7,%fa8,%fa9,%fa10,%fa11,%fa12,%fa13,%fa14,%fa15,%fa16,%fa17,%fa18,%fa19,%fa20,%fa21,%fa22,%fa23,%fa24,%fa25,%fa26,%fa27,%fa28,%fa29,%fa30,%fa31}, %rd_ta, %rd_tb, 1, 1, 1, 0, 0;
    wgmma.commit_group.sync.aligned;
    add.u32 %r30, %r28, 1; setp.lt.u32 %p7, %r30, %r15; @!%p7 bra L_N4DN_WAIT;
    selp.u64 %rd20, %rd_sx1, %rd_sx0, %p6; selp.u64 %rd21, %rd_sw1, %rd_sw0, %p6;
    add.u64 %rd_kfx, %rd_kfx, 256;
    add.u64 %rd_kw, %rd_kw, 32; add.u64 %rd_ks, %rd_ks, 4;
    add.u64 %rd18, %rd_x0, %rd_kfx; ld.global.nc.v4.f32 {%f0, %f1, %f2, %f3}, [%rd18 + 0]; ld.global.nc.v4.f32 {%f4, %f5, %f6, %f7}, [%rd18 + 16];
    cvt.rn.bf16x2.f32 %hb0, %f1, %f0; cvt.rn.bf16x2.f32 %hb1, %f3, %f2; cvt.rn.bf16x2.f32 %hb2, %f5, %f4; cvt.rn.bf16x2.f32 %hb3, %f7, %f6;
    st.shared.v4.b32 [%rd20 + 0], {%hb0, %hb1, %hb2, %hb3};
    add.u64 %rd18, %rd_x1, %rd_kfx; ld.global.nc.v4.f32 {%f0, %f1, %f2, %f3}, [%rd18 + 0]; ld.global.nc.v4.f32 {%f4, %f5, %f6, %f7}, [%rd18 + 16];
    cvt.rn.bf16x2.f32 %hb0, %f1, %f0; cvt.rn.bf16x2.f32 %hb1, %f3, %f2; cvt.rn.bf16x2.f32 %hb2, %f5, %f4; cvt.rn.bf16x2.f32 %hb3, %f7, %f6;
    st.shared.v4.b32 [%rd20 + 2048], {%hb0, %hb1, %hb2, %hb3};
    add.u64 %rd18, %rd_x2, %rd_kfx; ld.global.nc.v4.f32 {%f0, %f1, %f2, %f3}, [%rd18 + 0]; ld.global.nc.v4.f32 {%f4, %f5, %f6, %f7}, [%rd18 + 16];
    cvt.rn.bf16x2.f32 %hb0, %f1, %f0; cvt.rn.bf16x2.f32 %hb1, %f3, %f2; cvt.rn.bf16x2.f32 %hb2, %f5, %f4; cvt.rn.bf16x2.f32 %hb3, %f7, %f6;
    st.shared.v4.b32 [%rd20 + 4096], {%hb0, %hb1, %hb2, %hb3};
    add.u64 %rd18, %rd_x3, %rd_kfx; ld.global.nc.v4.f32 {%f0, %f1, %f2, %f3}, [%rd18 + 0]; ld.global.nc.v4.f32 {%f4, %f5, %f6, %f7}, [%rd18 + 16];
    cvt.rn.bf16x2.f32 %hb0, %f1, %f0; cvt.rn.bf16x2.f32 %hb1, %f3, %f2; cvt.rn.bf16x2.f32 %hb2, %f5, %f4; cvt.rn.bf16x2.f32 %hb3, %f7, %f6;
    st.shared.v4.b32 [%rd20 + 6144], {%hb0, %hb1, %hb2, %hb3};
    add.u64 %rd18, %rd_dw0, %rd_kw; add.u64 %rd19, %rd_ds0, %rd_ks;
    ld.global.nc.u32 %r_nib, [%rd18]; ld.global.nc.u8 %r_sc, [%rd19]; cvt.u16.u32 %h0, %r_sc; cvt.rn.f16x2.e4m3x2 %h2, %h0; mov.b32 {%h0, %h1}, %h2; cvt.f32.f16 %fs, %h0;
    and.b32 %r_tmp0, %r_nib, 15; shl.b32 %r_tmp0, %r_tmp0, 2; cvt.u64.u32 %rd_t, %r_tmp0; add.u64 %rd_t, %rd_lut, %rd_t; ld.shared.f32 %f0, [%rd_t]; mul.rn.f32 %f0, %f0, %fs; shr.u32 %r_tmp0, %r_nib, 4; and.b32 %r_tmp0, %r_tmp0, 15; shl.b32 %r_tmp0, %r_tmp0, 2; cvt.u64.u32 %rd_t, %r_tmp0; add.u64 %rd_t, %rd_lut, %rd_t; ld.shared.f32 %f1, [%rd_t]; mul.rn.f32 %f1, %f1, %fs;
    shr.u32 %r_tmp0, %r_nib, 8; and.b32 %r_tmp0, %r_tmp0, 15; shl.b32 %r_tmp0, %r_tmp0, 2; cvt.u64.u32 %rd_t, %r_tmp0; add.u64 %rd_t, %rd_lut, %rd_t; ld.shared.f32 %f2, [%rd_t]; mul.rn.f32 %f2, %f2, %fs; shr.u32 %r_tmp0, %r_nib, 12; and.b32 %r_tmp0, %r_tmp0, 15; shl.b32 %r_tmp0, %r_tmp0, 2; cvt.u64.u32 %rd_t, %r_tmp0; add.u64 %rd_t, %rd_lut, %rd_t; ld.shared.f32 %f3, [%rd_t]; mul.rn.f32 %f3, %f3, %fs;
    shr.u32 %r_tmp0, %r_nib, 16; and.b32 %r_tmp0, %r_tmp0, 15; shl.b32 %r_tmp0, %r_tmp0, 2; cvt.u64.u32 %rd_t, %r_tmp0; add.u64 %rd_t, %rd_lut, %rd_t; ld.shared.f32 %f4, [%rd_t]; mul.rn.f32 %f4, %f4, %fs; shr.u32 %r_tmp0, %r_nib, 20; and.b32 %r_tmp0, %r_tmp0, 15; shl.b32 %r_tmp0, %r_tmp0, 2; cvt.u64.u32 %rd_t, %r_tmp0; add.u64 %rd_t, %rd_lut, %rd_t; ld.shared.f32 %f5, [%rd_t]; mul.rn.f32 %f5, %f5, %fs;
    shr.u32 %r_tmp0, %r_nib, 24; and.b32 %r_tmp0, %r_tmp0, 15; shl.b32 %r_tmp0, %r_tmp0, 2; cvt.u64.u32 %rd_t, %r_tmp0; add.u64 %rd_t, %rd_lut, %rd_t; ld.shared.f32 %f6, [%rd_t]; mul.rn.f32 %f6, %f6, %fs; shr.u32 %r_tmp0, %r_nib, 28; and.b32 %r_tmp0, %r_tmp0, 15; shl.b32 %r_tmp0, %r_tmp0, 2; cvt.u64.u32 %rd_t, %r_tmp0; add.u64 %rd_t, %rd_lut, %rd_t; ld.shared.f32 %f7, [%rd_t]; mul.rn.f32 %f7, %f7, %fs;
    cvt.rn.bf16x2.f32 %hb0, %f1, %f0; cvt.rn.bf16x2.f32 %hb1, %f3, %f2; cvt.rn.bf16x2.f32 %hb2, %f5, %f4; cvt.rn.bf16x2.f32 %hb3, %f7, %f6; st.shared.v4.b32 [%rd21 + 0], {%hb0, %hb1, %hb2, %hb3};
    add.u64 %rd18, %rd18, %rd_ws16; add.u64 %rd19, %rd19, %rd_ss16;
    ld.global.nc.u32 %r_nib, [%rd18]; ld.global.nc.u8 %r_sc, [%rd19]; cvt.u16.u32 %h0, %r_sc; cvt.rn.f16x2.e4m3x2 %h2, %h0; mov.b32 {%h0, %h1}, %h2; cvt.f32.f16 %fs, %h0;
    and.b32 %r_tmp0, %r_nib, 15; shl.b32 %r_tmp0, %r_tmp0, 2; cvt.u64.u32 %rd_t, %r_tmp0; add.u64 %rd_t, %rd_lut, %rd_t; ld.shared.f32 %f0, [%rd_t]; mul.rn.f32 %f0, %f0, %fs; shr.u32 %r_tmp0, %r_nib, 4; and.b32 %r_tmp0, %r_tmp0, 15; shl.b32 %r_tmp0, %r_tmp0, 2; cvt.u64.u32 %rd_t, %r_tmp0; add.u64 %rd_t, %rd_lut, %rd_t; ld.shared.f32 %f1, [%rd_t]; mul.rn.f32 %f1, %f1, %fs;
    shr.u32 %r_tmp0, %r_nib, 8; and.b32 %r_tmp0, %r_tmp0, 15; shl.b32 %r_tmp0, %r_tmp0, 2; cvt.u64.u32 %rd_t, %r_tmp0; add.u64 %rd_t, %rd_lut, %rd_t; ld.shared.f32 %f2, [%rd_t]; mul.rn.f32 %f2, %f2, %fs; shr.u32 %r_tmp0, %r_nib, 12; and.b32 %r_tmp0, %r_tmp0, 15; shl.b32 %r_tmp0, %r_tmp0, 2; cvt.u64.u32 %rd_t, %r_tmp0; add.u64 %rd_t, %rd_lut, %rd_t; ld.shared.f32 %f3, [%rd_t]; mul.rn.f32 %f3, %f3, %fs;
    shr.u32 %r_tmp0, %r_nib, 16; and.b32 %r_tmp0, %r_tmp0, 15; shl.b32 %r_tmp0, %r_tmp0, 2; cvt.u64.u32 %rd_t, %r_tmp0; add.u64 %rd_t, %rd_lut, %rd_t; ld.shared.f32 %f4, [%rd_t]; mul.rn.f32 %f4, %f4, %fs; shr.u32 %r_tmp0, %r_nib, 20; and.b32 %r_tmp0, %r_tmp0, 15; shl.b32 %r_tmp0, %r_tmp0, 2; cvt.u64.u32 %rd_t, %r_tmp0; add.u64 %rd_t, %rd_lut, %rd_t; ld.shared.f32 %f5, [%rd_t]; mul.rn.f32 %f5, %f5, %fs;
    shr.u32 %r_tmp0, %r_nib, 24; and.b32 %r_tmp0, %r_tmp0, 15; shl.b32 %r_tmp0, %r_tmp0, 2; cvt.u64.u32 %rd_t, %r_tmp0; add.u64 %rd_t, %rd_lut, %rd_t; ld.shared.f32 %f6, [%rd_t]; mul.rn.f32 %f6, %f6, %fs; shr.u32 %r_tmp0, %r_nib, 28; and.b32 %r_tmp0, %r_tmp0, 15; shl.b32 %r_tmp0, %r_tmp0, 2; cvt.u64.u32 %rd_t, %r_tmp0; add.u64 %rd_t, %rd_lut, %rd_t; ld.shared.f32 %f7, [%rd_t]; mul.rn.f32 %f7, %f7, %fs;
    cvt.rn.bf16x2.f32 %hb0, %f1, %f0; cvt.rn.bf16x2.f32 %hb1, %f3, %f2; cvt.rn.bf16x2.f32 %hb2, %f5, %f4; cvt.rn.bf16x2.f32 %hb3, %f7, %f6; st.shared.v4.b32 [%rd21 + 2048], {%hb0, %hb1, %hb2, %hb3};
    add.u64 %rd18, %rd18, %rd_ws16; add.u64 %rd19, %rd19, %rd_ss16;
    ld.global.nc.u32 %r_nib, [%rd18]; ld.global.nc.u8 %r_sc, [%rd19]; cvt.u16.u32 %h0, %r_sc; cvt.rn.f16x2.e4m3x2 %h2, %h0; mov.b32 {%h0, %h1}, %h2; cvt.f32.f16 %fs, %h0;
    and.b32 %r_tmp0, %r_nib, 15; shl.b32 %r_tmp0, %r_tmp0, 2; cvt.u64.u32 %rd_t, %r_tmp0; add.u64 %rd_t, %rd_lut, %rd_t; ld.shared.f32 %f0, [%rd_t]; mul.rn.f32 %f0, %f0, %fs; shr.u32 %r_tmp0, %r_nib, 4; and.b32 %r_tmp0, %r_tmp0, 15; shl.b32 %r_tmp0, %r_tmp0, 2; cvt.u64.u32 %rd_t, %r_tmp0; add.u64 %rd_t, %rd_lut, %rd_t; ld.shared.f32 %f1, [%rd_t]; mul.rn.f32 %f1, %f1, %fs;
    shr.u32 %r_tmp0, %r_nib, 8; and.b32 %r_tmp0, %r_tmp0, 15; shl.b32 %r_tmp0, %r_tmp0, 2; cvt.u64.u32 %rd_t, %r_tmp0; add.u64 %rd_t, %rd_lut, %rd_t; ld.shared.f32 %f2, [%rd_t]; mul.rn.f32 %f2, %f2, %fs; shr.u32 %r_tmp0, %r_nib, 12; and.b32 %r_tmp0, %r_tmp0, 15; shl.b32 %r_tmp0, %r_tmp0, 2; cvt.u64.u32 %rd_t, %r_tmp0; add.u64 %rd_t, %rd_lut, %rd_t; ld.shared.f32 %f3, [%rd_t]; mul.rn.f32 %f3, %f3, %fs;
    shr.u32 %r_tmp0, %r_nib, 16; and.b32 %r_tmp0, %r_tmp0, 15; shl.b32 %r_tmp0, %r_tmp0, 2; cvt.u64.u32 %rd_t, %r_tmp0; add.u64 %rd_t, %rd_lut, %rd_t; ld.shared.f32 %f4, [%rd_t]; mul.rn.f32 %f4, %f4, %fs; shr.u32 %r_tmp0, %r_nib, 20; and.b32 %r_tmp0, %r_tmp0, 15; shl.b32 %r_tmp0, %r_tmp0, 2; cvt.u64.u32 %rd_t, %r_tmp0; add.u64 %rd_t, %rd_lut, %rd_t; ld.shared.f32 %f5, [%rd_t]; mul.rn.f32 %f5, %f5, %fs;
    shr.u32 %r_tmp0, %r_nib, 24; and.b32 %r_tmp0, %r_tmp0, 15; shl.b32 %r_tmp0, %r_tmp0, 2; cvt.u64.u32 %rd_t, %r_tmp0; add.u64 %rd_t, %rd_lut, %rd_t; ld.shared.f32 %f6, [%rd_t]; mul.rn.f32 %f6, %f6, %fs; shr.u32 %r_tmp0, %r_nib, 28; and.b32 %r_tmp0, %r_tmp0, 15; shl.b32 %r_tmp0, %r_tmp0, 2; cvt.u64.u32 %rd_t, %r_tmp0; add.u64 %rd_t, %rd_lut, %rd_t; ld.shared.f32 %f7, [%rd_t]; mul.rn.f32 %f7, %f7, %fs;
    cvt.rn.bf16x2.f32 %hb0, %f1, %f0; cvt.rn.bf16x2.f32 %hb1, %f3, %f2; cvt.rn.bf16x2.f32 %hb2, %f5, %f4; cvt.rn.bf16x2.f32 %hb3, %f7, %f6; st.shared.v4.b32 [%rd21 + 4096], {%hb0, %hb1, %hb2, %hb3};
    add.u64 %rd18, %rd18, %rd_ws16; add.u64 %rd19, %rd19, %rd_ss16;
    ld.global.nc.u32 %r_nib, [%rd18]; ld.global.nc.u8 %r_sc, [%rd19]; cvt.u16.u32 %h0, %r_sc; cvt.rn.f16x2.e4m3x2 %h2, %h0; mov.b32 {%h0, %h1}, %h2; cvt.f32.f16 %fs, %h0;
    and.b32 %r_tmp0, %r_nib, 15; shl.b32 %r_tmp0, %r_tmp0, 2; cvt.u64.u32 %rd_t, %r_tmp0; add.u64 %rd_t, %rd_lut, %rd_t; ld.shared.f32 %f0, [%rd_t]; mul.rn.f32 %f0, %f0, %fs; shr.u32 %r_tmp0, %r_nib, 4; and.b32 %r_tmp0, %r_tmp0, 15; shl.b32 %r_tmp0, %r_tmp0, 2; cvt.u64.u32 %rd_t, %r_tmp0; add.u64 %rd_t, %rd_lut, %rd_t; ld.shared.f32 %f1, [%rd_t]; mul.rn.f32 %f1, %f1, %fs;
    shr.u32 %r_tmp0, %r_nib, 8; and.b32 %r_tmp0, %r_tmp0, 15; shl.b32 %r_tmp0, %r_tmp0, 2; cvt.u64.u32 %rd_t, %r_tmp0; add.u64 %rd_t, %rd_lut, %rd_t; ld.shared.f32 %f2, [%rd_t]; mul.rn.f32 %f2, %f2, %fs; shr.u32 %r_tmp0, %r_nib, 12; and.b32 %r_tmp0, %r_tmp0, 15; shl.b32 %r_tmp0, %r_tmp0, 2; cvt.u64.u32 %rd_t, %r_tmp0; add.u64 %rd_t, %rd_lut, %rd_t; ld.shared.f32 %f3, [%rd_t]; mul.rn.f32 %f3, %f3, %fs;
    shr.u32 %r_tmp0, %r_nib, 16; and.b32 %r_tmp0, %r_tmp0, 15; shl.b32 %r_tmp0, %r_tmp0, 2; cvt.u64.u32 %rd_t, %r_tmp0; add.u64 %rd_t, %rd_lut, %rd_t; ld.shared.f32 %f4, [%rd_t]; mul.rn.f32 %f4, %f4, %fs; shr.u32 %r_tmp0, %r_nib, 20; and.b32 %r_tmp0, %r_tmp0, 15; shl.b32 %r_tmp0, %r_tmp0, 2; cvt.u64.u32 %rd_t, %r_tmp0; add.u64 %rd_t, %rd_lut, %rd_t; ld.shared.f32 %f5, [%rd_t]; mul.rn.f32 %f5, %f5, %fs;
    shr.u32 %r_tmp0, %r_nib, 24; and.b32 %r_tmp0, %r_tmp0, 15; shl.b32 %r_tmp0, %r_tmp0, 2; cvt.u64.u32 %rd_t, %r_tmp0; add.u64 %rd_t, %rd_lut, %rd_t; ld.shared.f32 %f6, [%rd_t]; mul.rn.f32 %f6, %f6, %fs; shr.u32 %r_tmp0, %r_nib, 28; and.b32 %r_tmp0, %r_tmp0, 15; shl.b32 %r_tmp0, %r_tmp0, 2; cvt.u64.u32 %rd_t, %r_tmp0; add.u64 %rd_t, %rd_lut, %rd_t; ld.shared.f32 %f7, [%rd_t]; mul.rn.f32 %f7, %f7, %fs;
    cvt.rn.bf16x2.f32 %hb0, %f1, %f0; cvt.rn.bf16x2.f32 %hb1, %f3, %f2; cvt.rn.bf16x2.f32 %hb2, %f5, %f4; cvt.rn.bf16x2.f32 %hb3, %f7, %f6; st.shared.v4.b32 [%rd21 + 6144], {%hb0, %hb1, %hb2, %hb3};
L_N4DN_WAIT:
    wgmma.wait_group.sync.aligned 0;
    add.u32 %r28, %r28, 1; setp.lt.u32 %p2, %r28, %r15; @!%p2 bra L_N4DN_ST;
    bar.sync 0; fence.proxy.async.shared::cta; bra L_N4DN_KB;
L_N4DN_ST:
    shl.b32 %r23, %r2, 4; add.u32 %r23, %r23, %r4; add.u32 %r24, %r23, 8;
    setp.lt.u32 %p0, %r23, %r37; setp.lt.u32 %p1, %r24, %r37;
    min.u32 %r23, %r23, %r38; min.u32 %r24, %r24, %r38;
    cvt.u64.u32 %rd12, %r23; shl.b64 %rd12, %rd12, 2; add.u64 %rd13, %rd9, %rd12; ld.shared.u32 %r21, [%rd13]; add.u64 %rd13, %rd10, %rd12; ld.shared.f32 %fwt0, [%rd13];
    cvt.u64.u32 %rd12, %r24; shl.b64 %rd12, %rd12, 2; add.u64 %rd13, %rd9, %rd12; ld.shared.u32 %r22, [%rd13]; add.u64 %rd13, %rd10, %rd12; ld.shared.f32 %fwt1, [%rd13];
    shl.b32 %r26, %r5, 1; add.u32 %r26, %r6, %r26; cvt.u64.u32 %rd14, %r26;
    mul.wide.u32 %rd_o0, %r21, %r11; add.u64 %rd_o0, %rd_o0, %rd14; shl.b64 %rd_o0, %rd_o0, 2; add.u64 %rd_o0, %rd6, %rd_o0;
    mul.wide.u32 %rd_o1, %r22, %r11; add.u64 %rd_o1, %rd_o1, %rd14; shl.b64 %rd_o1, %rd_o1, 2; add.u64 %rd_o1, %rd6, %rd_o1;
    mul.rn.f32 %fa0, %fa0, %fwt0; mul.rn.f32 %fa1, %fa1, %fwt0; @%p0 st.global.v2.f32 [%rd_o0 + 0], {%fa0, %fa1};
    mul.rn.f32 %fa2, %fa2, %fwt1; mul.rn.f32 %fa3, %fa3, %fwt1; @%p1 st.global.v2.f32 [%rd_o1 + 0], {%fa2, %fa3};
    mul.rn.f32 %fa4, %fa4, %fwt0; mul.rn.f32 %fa5, %fa5, %fwt0; @%p0 st.global.v2.f32 [%rd_o0 + 32], {%fa4, %fa5};
    mul.rn.f32 %fa6, %fa6, %fwt1; mul.rn.f32 %fa7, %fa7, %fwt1; @%p1 st.global.v2.f32 [%rd_o1 + 32], {%fa6, %fa7};
    mul.rn.f32 %fa8, %fa8, %fwt0; mul.rn.f32 %fa9, %fa9, %fwt0; @%p0 st.global.v2.f32 [%rd_o0 + 64], {%fa8, %fa9};
    mul.rn.f32 %fa10, %fa10, %fwt1; mul.rn.f32 %fa11, %fa11, %fwt1; @%p1 st.global.v2.f32 [%rd_o1 + 64], {%fa10, %fa11};
    mul.rn.f32 %fa12, %fa12, %fwt0; mul.rn.f32 %fa13, %fa13, %fwt0; @%p0 st.global.v2.f32 [%rd_o0 + 96], {%fa12, %fa13};
    mul.rn.f32 %fa14, %fa14, %fwt1; mul.rn.f32 %fa15, %fa15, %fwt1; @%p1 st.global.v2.f32 [%rd_o1 + 96], {%fa14, %fa15};
    mul.rn.f32 %fa16, %fa16, %fwt0; mul.rn.f32 %fa17, %fa17, %fwt0; @%p0 st.global.v2.f32 [%rd_o0 + 128], {%fa16, %fa17};
    mul.rn.f32 %fa18, %fa18, %fwt1; mul.rn.f32 %fa19, %fa19, %fwt1; @%p1 st.global.v2.f32 [%rd_o1 + 128], {%fa18, %fa19};
    mul.rn.f32 %fa20, %fa20, %fwt0; mul.rn.f32 %fa21, %fa21, %fwt0; @%p0 st.global.v2.f32 [%rd_o0 + 160], {%fa20, %fa21};
    mul.rn.f32 %fa22, %fa22, %fwt1; mul.rn.f32 %fa23, %fa23, %fwt1; @%p1 st.global.v2.f32 [%rd_o1 + 160], {%fa22, %fa23};
    mul.rn.f32 %fa24, %fa24, %fwt0; mul.rn.f32 %fa25, %fa25, %fwt0; @%p0 st.global.v2.f32 [%rd_o0 + 192], {%fa24, %fa25};
    mul.rn.f32 %fa26, %fa26, %fwt1; mul.rn.f32 %fa27, %fa27, %fwt1; @%p1 st.global.v2.f32 [%rd_o1 + 192], {%fa26, %fa27};
    mul.rn.f32 %fa28, %fa28, %fwt0; mul.rn.f32 %fa29, %fa29, %fwt0; @%p0 st.global.v2.f32 [%rd_o0 + 224], {%fa28, %fa29};
    mul.rn.f32 %fa30, %fa30, %fwt1; mul.rn.f32 %fa31, %fa31, %fwt1; @%p1 st.global.v2.f32 [%rd_o1 + 224], {%fa30, %fa31};
L_N4DN_EXIT:
    ret;
}

// q_blocks_mxfp8_moe_wgmma_gu_softcap (BM=64, BN=64, BK=64, Hopper WGMMA BF16, compact tiled)
.visible .entry q_blocks_mxfp8_moe_wgmma_gu_softcap(
    .param .u64 p_x, .param .u64 p_slab,
    .param .u64 p_pairs, .param .u64 p_cnt, .param .u64 p_act,
    .param .u64 p_stride,
    .param .u32 p_off_gw, .param .u32 p_off_gs, .param .u32 p_off_uw, .param .u32 p_off_us,
    .param .u32 p_H, .param .u32 p_I, .param .u32 p_max_m,
    .param .f32 p_gcap, .param .f32 p_ucap
) {
    .shared .align 1024 .b8 s_x[8192];
    .shared .align 1024 .b8 s_wg[8192];
    .shared .align 1024 .b8 s_wu[8192];
    .shared .align 16 .u32 s_tok[64];
    .reg .pred %p<12>, %p_z;
    .reg .u32 %r<44>, %r_nib, %r_sc, %r_tmp0, %r_w0, %r_w1;
    .reg .u64 %rd<28>, %rd_x0, %rd_x1, %rd_x2, %rd_x3, %rd_t, %rd_lut;
    .reg .u64 %rd_da, %rd_dg, %rd_du, %rd_ta, %rd_tb, %rd_sx, %rd_swg, %rd_swu, %rd_o0, %rd_o1;
    .reg .u64 %rd_gw0, %rd_gs0, %rd_uw0, %rd_us0, %rd_ws16, %rd_ss16, %rd_kfx, %rd_kw, %rd_ks;
    .reg .f32 %fg<32>, %fu<32>, %f<10>, %fs, %fs2g, %fs2u, %fgcap, %fucap, %ft0, %ft1, %ft2, %ft3, %ft4;
    .reg .b32 %hb<4>, %h2;
    .reg .b16 %h0, %h1, %ha, %hb;
    ld.param.u64 %rd0, [p_x]; ld.param.u64 %rd1, [p_slab];
    ld.param.u64 %rd3, [p_pairs]; ld.param.u64 %rd4, [p_cnt]; ld.param.u64 %rd5, [p_act];
    ld.param.u64 %rd6, [p_stride];
    mov.u32 %r30, %ctaid.y; ld.global.u32 %r31, [%rd4 + 3072]; setp.ge.u32 %p0, %r30, %r31;
    @%p0 bra L_MXGU_EXIT;
    cvt.u64.u32 %rd7, %r30; shl.b64 %rd7, %rd7, 2; add.u64 %rd7, %rd7, 4096; add.u64 %rd7, %rd4, %rd7;
    ld.global.u32 %r31, [%rd7]; shr.u32 %r32, %r31, 16; and.b32 %r36, %r31, 0xFFFF; shl.b32 %r36, %r36, 6;
    cvt.u64.u32 %rd7, %r32; shl.b64 %rd7, %rd7, 2; add.u64 %rd7, %rd4, %rd7;
    ld.global.u32 %r33, [%rd7]; ld.global.u32 %r42, [%rd7 + 2048]; add.u32 %r43, %r42, %r36;
    sub.u32 %r37, %r33, %r36; min.u32 %r37, %r37, 64; sub.u32 %r38, %r37, 1;
    ld.param.u32 %r12, [p_H]; ld.param.u32 %r11, [p_I]; ld.param.u32 %r14, [p_max_m];
    mov.u32 %r0, %tid.x; shr.u32 %r2, %r0, 5; and.b32 %r3, %r0, 31; shr.u32 %r4, %r3, 2; and.b32 %r5, %r3, 3;
    mov.u32 %r6, %ctaid.x; shl.b32 %r6, %r6, 6; shr.u32 %r15, %r12, 6;
    mov.f32 %fs2g, 1.0; mov.f32 %fs2u, 1.0;
    mov.u64 %rd9, s_tok; mul.wide.u32 %rd8, %r32, %r14; cvt.u64.u32 %rd10, %r36; add.u64 %rd8, %rd8, %rd10; shl.b64 %rd8, %rd8, 2; add.u64 %rd8, %rd3, %rd8;
    setp.lt.u32 %p1, %r0, 64; @!%p1 bra L_MXGU_TD;
    min.u32 %r21, %r0, %r38; cvt.u64.u32 %rd10, %r21; shl.b64 %rd10, %rd10, 2; add.u64 %rd10, %rd8, %rd10;
    ld.global.nc.u32 %r22, [%rd10]; shr.u32 %r22, %r22, 3;
    cvt.u64.u32 %rd10, %r0; shl.b64 %rd10, %rd10, 2; add.u64 %rd10, %rd9, %rd10; st.shared.u32 [%rd10], %r22;
L_MXGU_TD:
    bar.sync 0;
    and.b32 %r16, %r0, 7; shr.u32 %r17, %r0, 3;
    and.b32 %r18, %r17, 7; xor.b32 %r18, %r16, %r18;
    shl.b32 %r19, %r17, 7; shl.b32 %r18, %r18, 4; add.u32 %r19, %r19, %r18;
    shl.b32 %r27, %r16, 5; cvt.u64.u32 %rd11, %r27;
    add.u32 %r21, %r17, 0; shl.b32 %r21, %r21, 2; cvt.u64.u32 %rd10, %r21; add.u64 %rd10, %rd9, %rd10; ld.shared.u32 %r22, [%rd10];
    mul.wide.u32 %rd_x0, %r22, %r12; shl.b64 %rd_x0, %rd_x0, 2; add.u64 %rd_x0, %rd_x0, %rd11; add.u64 %rd_x0, %rd0, %rd_x0;
    add.u32 %r21, %r17, 16; shl.b32 %r21, %r21, 2; cvt.u64.u32 %rd10, %r21; add.u64 %rd10, %rd9, %rd10; ld.shared.u32 %r22, [%rd10];
    mul.wide.u32 %rd_x1, %r22, %r12; shl.b64 %rd_x1, %rd_x1, 2; add.u64 %rd_x1, %rd_x1, %rd11; add.u64 %rd_x1, %rd0, %rd_x1;
    add.u32 %r21, %r17, 32; shl.b32 %r21, %r21, 2; cvt.u64.u32 %rd10, %r21; add.u64 %rd10, %rd9, %rd10; ld.shared.u32 %r22, [%rd10];
    mul.wide.u32 %rd_x2, %r22, %r12; shl.b64 %rd_x2, %rd_x2, 2; add.u64 %rd_x2, %rd_x2, %rd11; add.u64 %rd_x2, %rd0, %rd_x2;
    add.u32 %r21, %r17, 48; shl.b32 %r21, %r21, 2; cvt.u64.u32 %rd10, %r21; add.u64 %rd10, %rd9, %rd10; ld.shared.u32 %r22, [%rd10];
    mul.wide.u32 %rd_x3, %r22, %r12; shl.b64 %rd_x3, %rd_x3, 2; add.u64 %rd_x3, %rd_x3, %rd11; add.u64 %rd_x3, %rd0, %rd_x3;
    cvt.u64.u32 %rd12, %r32; mul.lo.u64 %rd12, %rd12, %rd6; add.u64 %rd12, %rd1, %rd12;
    ld.param.u32 %r21, [p_off_gw]; ld.param.u32 %r22, [p_off_gs]; ld.param.u32 %r23, [p_off_uw]; ld.param.u32 %r24, [p_off_us];
    add.u32 %r25, %r6, %r17;
    mov.u32 %r26, %r12; shr.u32 %r27, %r12, 5;
    shl.b32 %r34, %r16, 3; cvt.u64.u32 %rd13, %r34;
    shr.u32 %r35, %r16, 2; cvt.u64.u32 %rd14, %r35;
    mul.wide.u32 %rd15, %r25, %r26; add.u64 %rd15, %rd15, %rd13;
    cvt.u64.u32 %rd16, %r21; add.u64 %rd_gw0, %rd12, %rd16; add.u64 %rd_gw0, %rd_gw0, %rd15;
    cvt.u64.u32 %rd16, %r23; add.u64 %rd_uw0, %rd12, %rd16; add.u64 %rd_uw0, %rd_uw0, %rd15;
    mul.wide.u32 %rd15, %r25, %r27; add.u64 %rd15, %rd15, %rd14;
    cvt.u64.u32 %rd16, %r22; add.u64 %rd_gs0, %rd12, %rd16; add.u64 %rd_gs0, %rd_gs0, %rd15;
    cvt.u64.u32 %rd16, %r24; add.u64 %rd_us0, %rd12, %rd16; add.u64 %rd_us0, %rd_us0, %rd15;
    cvt.u64.u32 %rd_ws16, %r26; shl.b64 %rd_ws16, %rd_ws16, 4;
    cvt.u64.u32 %rd_ss16, %r27; shl.b64 %rd_ss16, %rd_ss16, 4;
    mov.u64 %rd10, s_x; cvt.u64.u32 %rd11, %r19; add.u64 %rd_sx, %rd10, %rd11;
    and.b64 %rd_da, %rd10, 0x3FFFF; shr.b64 %rd_da, %rd_da, 4; or.b64 %rd_da, %rd_da, 0x4000004000010000;
    mov.u64 %rd10, s_wg; add.u64 %rd_swg, %rd10, %rd11;
    and.b64 %rd_dg, %rd10, 0x3FFFF; shr.b64 %rd_dg, %rd_dg, 4; or.b64 %rd_dg, %rd_dg, 0x4000004000010000;
    mov.u64 %rd10, s_wu; add.u64 %rd_swu, %rd10, %rd11;
    and.b64 %rd_du, %rd10, 0x3FFFF; shr.b64 %rd_du, %rd_du, 4; or.b64 %rd_du, %rd_du, 0x4000004000010000;
    mov.f32 %fg0, 0.0; mov.f32 %fu0, 0.0; mov.f32 %fg1, 0.0; mov.f32 %fu1, 0.0; mov.f32 %fg2, 0.0; mov.f32 %fu2, 0.0; mov.f32 %fg3, 0.0; mov.f32 %fu3, 0.0;
    mov.f32 %fg4, 0.0; mov.f32 %fu4, 0.0; mov.f32 %fg5, 0.0; mov.f32 %fu5, 0.0; mov.f32 %fg6, 0.0; mov.f32 %fu6, 0.0; mov.f32 %fg7, 0.0; mov.f32 %fu7, 0.0;
    mov.f32 %fg8, 0.0; mov.f32 %fu8, 0.0; mov.f32 %fg9, 0.0; mov.f32 %fu9, 0.0; mov.f32 %fg10, 0.0; mov.f32 %fu10, 0.0; mov.f32 %fg11, 0.0; mov.f32 %fu11, 0.0;
    mov.f32 %fg12, 0.0; mov.f32 %fu12, 0.0; mov.f32 %fg13, 0.0; mov.f32 %fu13, 0.0; mov.f32 %fg14, 0.0; mov.f32 %fu14, 0.0; mov.f32 %fg15, 0.0; mov.f32 %fu15, 0.0;
    mov.f32 %fg16, 0.0; mov.f32 %fu16, 0.0; mov.f32 %fg17, 0.0; mov.f32 %fu17, 0.0; mov.f32 %fg18, 0.0; mov.f32 %fu18, 0.0; mov.f32 %fg19, 0.0; mov.f32 %fu19, 0.0;
    mov.f32 %fg20, 0.0; mov.f32 %fu20, 0.0; mov.f32 %fg21, 0.0; mov.f32 %fu21, 0.0; mov.f32 %fg22, 0.0; mov.f32 %fu22, 0.0; mov.f32 %fg23, 0.0; mov.f32 %fu23, 0.0;
    mov.f32 %fg24, 0.0; mov.f32 %fu24, 0.0; mov.f32 %fg25, 0.0; mov.f32 %fu25, 0.0; mov.f32 %fg26, 0.0; mov.f32 %fu26, 0.0; mov.f32 %fg27, 0.0; mov.f32 %fu27, 0.0;
    mov.f32 %fg28, 0.0; mov.f32 %fu28, 0.0; mov.f32 %fg29, 0.0; mov.f32 %fu29, 0.0; mov.f32 %fg30, 0.0; mov.f32 %fu30, 0.0; mov.f32 %fg31, 0.0; mov.f32 %fu31, 0.0;
    mov.u32 %r28, 0; mov.u64 %rd_kfx, 0; mov.u64 %rd_kw, 0; mov.u64 %rd_ks, 0;
L_MXGU_KB:
    setp.ge.u32 %p2, %r28, %r15; @%p2 bra L_MXGU_EPI;
    add.u64 %rd18, %rd_x0, %rd_kfx; ld.global.nc.v4.f32 {%f0, %f1, %f2, %f3}, [%rd18 + 0]; ld.global.nc.v4.f32 {%f4, %f5, %f6, %f7}, [%rd18 + 16];
    cvt.rn.bf16x2.f32 %hb0, %f1, %f0; cvt.rn.bf16x2.f32 %hb1, %f3, %f2; cvt.rn.bf16x2.f32 %hb2, %f5, %f4; cvt.rn.bf16x2.f32 %hb3, %f7, %f6;
    st.shared.v4.b32 [%rd_sx + 0], {%hb0, %hb1, %hb2, %hb3};
    add.u64 %rd18, %rd_x1, %rd_kfx; ld.global.nc.v4.f32 {%f0, %f1, %f2, %f3}, [%rd18 + 0]; ld.global.nc.v4.f32 {%f4, %f5, %f6, %f7}, [%rd18 + 16];
    cvt.rn.bf16x2.f32 %hb0, %f1, %f0; cvt.rn.bf16x2.f32 %hb1, %f3, %f2; cvt.rn.bf16x2.f32 %hb2, %f5, %f4; cvt.rn.bf16x2.f32 %hb3, %f7, %f6;
    st.shared.v4.b32 [%rd_sx + 2048], {%hb0, %hb1, %hb2, %hb3};
    add.u64 %rd18, %rd_x2, %rd_kfx; ld.global.nc.v4.f32 {%f0, %f1, %f2, %f3}, [%rd18 + 0]; ld.global.nc.v4.f32 {%f4, %f5, %f6, %f7}, [%rd18 + 16];
    cvt.rn.bf16x2.f32 %hb0, %f1, %f0; cvt.rn.bf16x2.f32 %hb1, %f3, %f2; cvt.rn.bf16x2.f32 %hb2, %f5, %f4; cvt.rn.bf16x2.f32 %hb3, %f7, %f6;
    st.shared.v4.b32 [%rd_sx + 4096], {%hb0, %hb1, %hb2, %hb3};
    add.u64 %rd18, %rd_x3, %rd_kfx; ld.global.nc.v4.f32 {%f0, %f1, %f2, %f3}, [%rd18 + 0]; ld.global.nc.v4.f32 {%f4, %f5, %f6, %f7}, [%rd18 + 16];
    cvt.rn.bf16x2.f32 %hb0, %f1, %f0; cvt.rn.bf16x2.f32 %hb1, %f3, %f2; cvt.rn.bf16x2.f32 %hb2, %f5, %f4; cvt.rn.bf16x2.f32 %hb3, %f7, %f6;
    st.shared.v4.b32 [%rd_sx + 6144], {%hb0, %hb1, %hb2, %hb3};
    add.u64 %rd18, %rd_gw0, %rd_kw; add.u64 %rd19, %rd_gs0, %rd_ks;
    ld.global.nc.v2.u32 {%r_w0, %r_w1}, [%rd18]; ld.global.nc.u8 %r_sc, [%rd19]; setp.eq.u32 %p_z, %r_sc, 0; shl.b32 %r_tmp0, %r_sc, 23; selp.u32 %r_tmp0, 0x00400000, %r_tmp0, %p_z; mov.b32 %fs, %r_tmp0;
    mov.b32 {%h0, %h1}, %r_w0; cvt.rn.f16x2.e4m3x2 %h2, %h0; mov.b32 {%ha, %hb}, %h2; cvt.f32.f16 %f0, %ha; cvt.f32.f16 %f1, %hb; mul.rn.f32 %f0, %f0, %fs; mul.rn.f32 %f1, %f1, %fs; cvt.rn.bf16x2.f32 %hb0, %f1, %f0;
    cvt.rn.f16x2.e4m3x2 %h2, %h1; mov.b32 {%ha, %hb}, %h2; cvt.f32.f16 %f2, %ha; cvt.f32.f16 %f3, %hb; mul.rn.f32 %f2, %f2, %fs; mul.rn.f32 %f3, %f3, %fs; cvt.rn.bf16x2.f32 %hb1, %f3, %f2;
    mov.b32 {%h0, %h1}, %r_w1; cvt.rn.f16x2.e4m3x2 %h2, %h0; mov.b32 {%ha, %hb}, %h2; cvt.f32.f16 %f4, %ha; cvt.f32.f16 %f5, %hb; mul.rn.f32 %f4, %f4, %fs; mul.rn.f32 %f5, %f5, %fs; cvt.rn.bf16x2.f32 %hb2, %f5, %f4;
    cvt.rn.f16x2.e4m3x2 %h2, %h1; mov.b32 {%ha, %hb}, %h2; cvt.f32.f16 %f6, %ha; cvt.f32.f16 %f7, %hb; mul.rn.f32 %f6, %f6, %fs; mul.rn.f32 %f7, %f7, %fs; cvt.rn.bf16x2.f32 %hb3, %f7, %f6; st.shared.v4.b32 [%rd_swg + 0], {%hb0, %hb1, %hb2, %hb3};
    add.u64 %rd18, %rd18, %rd_ws16; add.u64 %rd19, %rd19, %rd_ss16;
    ld.global.nc.v2.u32 {%r_w0, %r_w1}, [%rd18]; ld.global.nc.u8 %r_sc, [%rd19]; setp.eq.u32 %p_z, %r_sc, 0; shl.b32 %r_tmp0, %r_sc, 23; selp.u32 %r_tmp0, 0x00400000, %r_tmp0, %p_z; mov.b32 %fs, %r_tmp0;
    mov.b32 {%h0, %h1}, %r_w0; cvt.rn.f16x2.e4m3x2 %h2, %h0; mov.b32 {%ha, %hb}, %h2; cvt.f32.f16 %f0, %ha; cvt.f32.f16 %f1, %hb; mul.rn.f32 %f0, %f0, %fs; mul.rn.f32 %f1, %f1, %fs; cvt.rn.bf16x2.f32 %hb0, %f1, %f0;
    cvt.rn.f16x2.e4m3x2 %h2, %h1; mov.b32 {%ha, %hb}, %h2; cvt.f32.f16 %f2, %ha; cvt.f32.f16 %f3, %hb; mul.rn.f32 %f2, %f2, %fs; mul.rn.f32 %f3, %f3, %fs; cvt.rn.bf16x2.f32 %hb1, %f3, %f2;
    mov.b32 {%h0, %h1}, %r_w1; cvt.rn.f16x2.e4m3x2 %h2, %h0; mov.b32 {%ha, %hb}, %h2; cvt.f32.f16 %f4, %ha; cvt.f32.f16 %f5, %hb; mul.rn.f32 %f4, %f4, %fs; mul.rn.f32 %f5, %f5, %fs; cvt.rn.bf16x2.f32 %hb2, %f5, %f4;
    cvt.rn.f16x2.e4m3x2 %h2, %h1; mov.b32 {%ha, %hb}, %h2; cvt.f32.f16 %f6, %ha; cvt.f32.f16 %f7, %hb; mul.rn.f32 %f6, %f6, %fs; mul.rn.f32 %f7, %f7, %fs; cvt.rn.bf16x2.f32 %hb3, %f7, %f6; st.shared.v4.b32 [%rd_swg + 2048], {%hb0, %hb1, %hb2, %hb3};
    add.u64 %rd18, %rd18, %rd_ws16; add.u64 %rd19, %rd19, %rd_ss16;
    ld.global.nc.v2.u32 {%r_w0, %r_w1}, [%rd18]; ld.global.nc.u8 %r_sc, [%rd19]; setp.eq.u32 %p_z, %r_sc, 0; shl.b32 %r_tmp0, %r_sc, 23; selp.u32 %r_tmp0, 0x00400000, %r_tmp0, %p_z; mov.b32 %fs, %r_tmp0;
    mov.b32 {%h0, %h1}, %r_w0; cvt.rn.f16x2.e4m3x2 %h2, %h0; mov.b32 {%ha, %hb}, %h2; cvt.f32.f16 %f0, %ha; cvt.f32.f16 %f1, %hb; mul.rn.f32 %f0, %f0, %fs; mul.rn.f32 %f1, %f1, %fs; cvt.rn.bf16x2.f32 %hb0, %f1, %f0;
    cvt.rn.f16x2.e4m3x2 %h2, %h1; mov.b32 {%ha, %hb}, %h2; cvt.f32.f16 %f2, %ha; cvt.f32.f16 %f3, %hb; mul.rn.f32 %f2, %f2, %fs; mul.rn.f32 %f3, %f3, %fs; cvt.rn.bf16x2.f32 %hb1, %f3, %f2;
    mov.b32 {%h0, %h1}, %r_w1; cvt.rn.f16x2.e4m3x2 %h2, %h0; mov.b32 {%ha, %hb}, %h2; cvt.f32.f16 %f4, %ha; cvt.f32.f16 %f5, %hb; mul.rn.f32 %f4, %f4, %fs; mul.rn.f32 %f5, %f5, %fs; cvt.rn.bf16x2.f32 %hb2, %f5, %f4;
    cvt.rn.f16x2.e4m3x2 %h2, %h1; mov.b32 {%ha, %hb}, %h2; cvt.f32.f16 %f6, %ha; cvt.f32.f16 %f7, %hb; mul.rn.f32 %f6, %f6, %fs; mul.rn.f32 %f7, %f7, %fs; cvt.rn.bf16x2.f32 %hb3, %f7, %f6; st.shared.v4.b32 [%rd_swg + 4096], {%hb0, %hb1, %hb2, %hb3};
    add.u64 %rd18, %rd18, %rd_ws16; add.u64 %rd19, %rd19, %rd_ss16;
    ld.global.nc.v2.u32 {%r_w0, %r_w1}, [%rd18]; ld.global.nc.u8 %r_sc, [%rd19]; setp.eq.u32 %p_z, %r_sc, 0; shl.b32 %r_tmp0, %r_sc, 23; selp.u32 %r_tmp0, 0x00400000, %r_tmp0, %p_z; mov.b32 %fs, %r_tmp0;
    mov.b32 {%h0, %h1}, %r_w0; cvt.rn.f16x2.e4m3x2 %h2, %h0; mov.b32 {%ha, %hb}, %h2; cvt.f32.f16 %f0, %ha; cvt.f32.f16 %f1, %hb; mul.rn.f32 %f0, %f0, %fs; mul.rn.f32 %f1, %f1, %fs; cvt.rn.bf16x2.f32 %hb0, %f1, %f0;
    cvt.rn.f16x2.e4m3x2 %h2, %h1; mov.b32 {%ha, %hb}, %h2; cvt.f32.f16 %f2, %ha; cvt.f32.f16 %f3, %hb; mul.rn.f32 %f2, %f2, %fs; mul.rn.f32 %f3, %f3, %fs; cvt.rn.bf16x2.f32 %hb1, %f3, %f2;
    mov.b32 {%h0, %h1}, %r_w1; cvt.rn.f16x2.e4m3x2 %h2, %h0; mov.b32 {%ha, %hb}, %h2; cvt.f32.f16 %f4, %ha; cvt.f32.f16 %f5, %hb; mul.rn.f32 %f4, %f4, %fs; mul.rn.f32 %f5, %f5, %fs; cvt.rn.bf16x2.f32 %hb2, %f5, %f4;
    cvt.rn.f16x2.e4m3x2 %h2, %h1; mov.b32 {%ha, %hb}, %h2; cvt.f32.f16 %f6, %ha; cvt.f32.f16 %f7, %hb; mul.rn.f32 %f6, %f6, %fs; mul.rn.f32 %f7, %f7, %fs; cvt.rn.bf16x2.f32 %hb3, %f7, %f6; st.shared.v4.b32 [%rd_swg + 6144], {%hb0, %hb1, %hb2, %hb3};
    add.u64 %rd18, %rd_uw0, %rd_kw; add.u64 %rd19, %rd_us0, %rd_ks;
    ld.global.nc.v2.u32 {%r_w0, %r_w1}, [%rd18]; ld.global.nc.u8 %r_sc, [%rd19]; setp.eq.u32 %p_z, %r_sc, 0; shl.b32 %r_tmp0, %r_sc, 23; selp.u32 %r_tmp0, 0x00400000, %r_tmp0, %p_z; mov.b32 %fs, %r_tmp0;
    mov.b32 {%h0, %h1}, %r_w0; cvt.rn.f16x2.e4m3x2 %h2, %h0; mov.b32 {%ha, %hb}, %h2; cvt.f32.f16 %f0, %ha; cvt.f32.f16 %f1, %hb; mul.rn.f32 %f0, %f0, %fs; mul.rn.f32 %f1, %f1, %fs; cvt.rn.bf16x2.f32 %hb0, %f1, %f0;
    cvt.rn.f16x2.e4m3x2 %h2, %h1; mov.b32 {%ha, %hb}, %h2; cvt.f32.f16 %f2, %ha; cvt.f32.f16 %f3, %hb; mul.rn.f32 %f2, %f2, %fs; mul.rn.f32 %f3, %f3, %fs; cvt.rn.bf16x2.f32 %hb1, %f3, %f2;
    mov.b32 {%h0, %h1}, %r_w1; cvt.rn.f16x2.e4m3x2 %h2, %h0; mov.b32 {%ha, %hb}, %h2; cvt.f32.f16 %f4, %ha; cvt.f32.f16 %f5, %hb; mul.rn.f32 %f4, %f4, %fs; mul.rn.f32 %f5, %f5, %fs; cvt.rn.bf16x2.f32 %hb2, %f5, %f4;
    cvt.rn.f16x2.e4m3x2 %h2, %h1; mov.b32 {%ha, %hb}, %h2; cvt.f32.f16 %f6, %ha; cvt.f32.f16 %f7, %hb; mul.rn.f32 %f6, %f6, %fs; mul.rn.f32 %f7, %f7, %fs; cvt.rn.bf16x2.f32 %hb3, %f7, %f6; st.shared.v4.b32 [%rd_swu + 0], {%hb0, %hb1, %hb2, %hb3};
    add.u64 %rd18, %rd18, %rd_ws16; add.u64 %rd19, %rd19, %rd_ss16;
    ld.global.nc.v2.u32 {%r_w0, %r_w1}, [%rd18]; ld.global.nc.u8 %r_sc, [%rd19]; setp.eq.u32 %p_z, %r_sc, 0; shl.b32 %r_tmp0, %r_sc, 23; selp.u32 %r_tmp0, 0x00400000, %r_tmp0, %p_z; mov.b32 %fs, %r_tmp0;
    mov.b32 {%h0, %h1}, %r_w0; cvt.rn.f16x2.e4m3x2 %h2, %h0; mov.b32 {%ha, %hb}, %h2; cvt.f32.f16 %f0, %ha; cvt.f32.f16 %f1, %hb; mul.rn.f32 %f0, %f0, %fs; mul.rn.f32 %f1, %f1, %fs; cvt.rn.bf16x2.f32 %hb0, %f1, %f0;
    cvt.rn.f16x2.e4m3x2 %h2, %h1; mov.b32 {%ha, %hb}, %h2; cvt.f32.f16 %f2, %ha; cvt.f32.f16 %f3, %hb; mul.rn.f32 %f2, %f2, %fs; mul.rn.f32 %f3, %f3, %fs; cvt.rn.bf16x2.f32 %hb1, %f3, %f2;
    mov.b32 {%h0, %h1}, %r_w1; cvt.rn.f16x2.e4m3x2 %h2, %h0; mov.b32 {%ha, %hb}, %h2; cvt.f32.f16 %f4, %ha; cvt.f32.f16 %f5, %hb; mul.rn.f32 %f4, %f4, %fs; mul.rn.f32 %f5, %f5, %fs; cvt.rn.bf16x2.f32 %hb2, %f5, %f4;
    cvt.rn.f16x2.e4m3x2 %h2, %h1; mov.b32 {%ha, %hb}, %h2; cvt.f32.f16 %f6, %ha; cvt.f32.f16 %f7, %hb; mul.rn.f32 %f6, %f6, %fs; mul.rn.f32 %f7, %f7, %fs; cvt.rn.bf16x2.f32 %hb3, %f7, %f6; st.shared.v4.b32 [%rd_swu + 2048], {%hb0, %hb1, %hb2, %hb3};
    add.u64 %rd18, %rd18, %rd_ws16; add.u64 %rd19, %rd19, %rd_ss16;
    ld.global.nc.v2.u32 {%r_w0, %r_w1}, [%rd18]; ld.global.nc.u8 %r_sc, [%rd19]; setp.eq.u32 %p_z, %r_sc, 0; shl.b32 %r_tmp0, %r_sc, 23; selp.u32 %r_tmp0, 0x00400000, %r_tmp0, %p_z; mov.b32 %fs, %r_tmp0;
    mov.b32 {%h0, %h1}, %r_w0; cvt.rn.f16x2.e4m3x2 %h2, %h0; mov.b32 {%ha, %hb}, %h2; cvt.f32.f16 %f0, %ha; cvt.f32.f16 %f1, %hb; mul.rn.f32 %f0, %f0, %fs; mul.rn.f32 %f1, %f1, %fs; cvt.rn.bf16x2.f32 %hb0, %f1, %f0;
    cvt.rn.f16x2.e4m3x2 %h2, %h1; mov.b32 {%ha, %hb}, %h2; cvt.f32.f16 %f2, %ha; cvt.f32.f16 %f3, %hb; mul.rn.f32 %f2, %f2, %fs; mul.rn.f32 %f3, %f3, %fs; cvt.rn.bf16x2.f32 %hb1, %f3, %f2;
    mov.b32 {%h0, %h1}, %r_w1; cvt.rn.f16x2.e4m3x2 %h2, %h0; mov.b32 {%ha, %hb}, %h2; cvt.f32.f16 %f4, %ha; cvt.f32.f16 %f5, %hb; mul.rn.f32 %f4, %f4, %fs; mul.rn.f32 %f5, %f5, %fs; cvt.rn.bf16x2.f32 %hb2, %f5, %f4;
    cvt.rn.f16x2.e4m3x2 %h2, %h1; mov.b32 {%ha, %hb}, %h2; cvt.f32.f16 %f6, %ha; cvt.f32.f16 %f7, %hb; mul.rn.f32 %f6, %f6, %fs; mul.rn.f32 %f7, %f7, %fs; cvt.rn.bf16x2.f32 %hb3, %f7, %f6; st.shared.v4.b32 [%rd_swu + 4096], {%hb0, %hb1, %hb2, %hb3};
    add.u64 %rd18, %rd18, %rd_ws16; add.u64 %rd19, %rd19, %rd_ss16;
    ld.global.nc.v2.u32 {%r_w0, %r_w1}, [%rd18]; ld.global.nc.u8 %r_sc, [%rd19]; setp.eq.u32 %p_z, %r_sc, 0; shl.b32 %r_tmp0, %r_sc, 23; selp.u32 %r_tmp0, 0x00400000, %r_tmp0, %p_z; mov.b32 %fs, %r_tmp0;
    mov.b32 {%h0, %h1}, %r_w0; cvt.rn.f16x2.e4m3x2 %h2, %h0; mov.b32 {%ha, %hb}, %h2; cvt.f32.f16 %f0, %ha; cvt.f32.f16 %f1, %hb; mul.rn.f32 %f0, %f0, %fs; mul.rn.f32 %f1, %f1, %fs; cvt.rn.bf16x2.f32 %hb0, %f1, %f0;
    cvt.rn.f16x2.e4m3x2 %h2, %h1; mov.b32 {%ha, %hb}, %h2; cvt.f32.f16 %f2, %ha; cvt.f32.f16 %f3, %hb; mul.rn.f32 %f2, %f2, %fs; mul.rn.f32 %f3, %f3, %fs; cvt.rn.bf16x2.f32 %hb1, %f3, %f2;
    mov.b32 {%h0, %h1}, %r_w1; cvt.rn.f16x2.e4m3x2 %h2, %h0; mov.b32 {%ha, %hb}, %h2; cvt.f32.f16 %f4, %ha; cvt.f32.f16 %f5, %hb; mul.rn.f32 %f4, %f4, %fs; mul.rn.f32 %f5, %f5, %fs; cvt.rn.bf16x2.f32 %hb2, %f5, %f4;
    cvt.rn.f16x2.e4m3x2 %h2, %h1; mov.b32 {%ha, %hb}, %h2; cvt.f32.f16 %f6, %ha; cvt.f32.f16 %f7, %hb; mul.rn.f32 %f6, %f6, %fs; mul.rn.f32 %f7, %f7, %fs; cvt.rn.bf16x2.f32 %hb3, %f7, %f6; st.shared.v4.b32 [%rd_swu + 6144], {%hb0, %hb1, %hb2, %hb3};
    bar.sync 0; fence.proxy.async.shared::cta;
    wgmma.fence.sync.aligned;
    wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%fg0,%fg1,%fg2,%fg3,%fg4,%fg5,%fg6,%fg7,%fg8,%fg9,%fg10,%fg11,%fg12,%fg13,%fg14,%fg15,%fg16,%fg17,%fg18,%fg19,%fg20,%fg21,%fg22,%fg23,%fg24,%fg25,%fg26,%fg27,%fg28,%fg29,%fg30,%fg31}, %rd_da, %rd_dg, 1, 1, 1, 0, 0;
    add.u64 %rd_ta, %rd_da, 2; add.u64 %rd_tb, %rd_dg, 2;
    wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%fg0,%fg1,%fg2,%fg3,%fg4,%fg5,%fg6,%fg7,%fg8,%fg9,%fg10,%fg11,%fg12,%fg13,%fg14,%fg15,%fg16,%fg17,%fg18,%fg19,%fg20,%fg21,%fg22,%fg23,%fg24,%fg25,%fg26,%fg27,%fg28,%fg29,%fg30,%fg31}, %rd_ta, %rd_tb, 1, 1, 1, 0, 0;
    add.u64 %rd_ta, %rd_da, 4; add.u64 %rd_tb, %rd_dg, 4;
    wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%fg0,%fg1,%fg2,%fg3,%fg4,%fg5,%fg6,%fg7,%fg8,%fg9,%fg10,%fg11,%fg12,%fg13,%fg14,%fg15,%fg16,%fg17,%fg18,%fg19,%fg20,%fg21,%fg22,%fg23,%fg24,%fg25,%fg26,%fg27,%fg28,%fg29,%fg30,%fg31}, %rd_ta, %rd_tb, 1, 1, 1, 0, 0;
    add.u64 %rd_ta, %rd_da, 6; add.u64 %rd_tb, %rd_dg, 6;
    wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%fg0,%fg1,%fg2,%fg3,%fg4,%fg5,%fg6,%fg7,%fg8,%fg9,%fg10,%fg11,%fg12,%fg13,%fg14,%fg15,%fg16,%fg17,%fg18,%fg19,%fg20,%fg21,%fg22,%fg23,%fg24,%fg25,%fg26,%fg27,%fg28,%fg29,%fg30,%fg31}, %rd_ta, %rd_tb, 1, 1, 1, 0, 0;
    wgmma.commit_group.sync.aligned;
    wgmma.fence.sync.aligned;
    wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%fu0,%fu1,%fu2,%fu3,%fu4,%fu5,%fu6,%fu7,%fu8,%fu9,%fu10,%fu11,%fu12,%fu13,%fu14,%fu15,%fu16,%fu17,%fu18,%fu19,%fu20,%fu21,%fu22,%fu23,%fu24,%fu25,%fu26,%fu27,%fu28,%fu29,%fu30,%fu31}, %rd_da, %rd_du, 1, 1, 1, 0, 0;
    add.u64 %rd_ta, %rd_da, 2; add.u64 %rd_tb, %rd_du, 2;
    wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%fu0,%fu1,%fu2,%fu3,%fu4,%fu5,%fu6,%fu7,%fu8,%fu9,%fu10,%fu11,%fu12,%fu13,%fu14,%fu15,%fu16,%fu17,%fu18,%fu19,%fu20,%fu21,%fu22,%fu23,%fu24,%fu25,%fu26,%fu27,%fu28,%fu29,%fu30,%fu31}, %rd_ta, %rd_tb, 1, 1, 1, 0, 0;
    add.u64 %rd_ta, %rd_da, 4; add.u64 %rd_tb, %rd_du, 4;
    wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%fu0,%fu1,%fu2,%fu3,%fu4,%fu5,%fu6,%fu7,%fu8,%fu9,%fu10,%fu11,%fu12,%fu13,%fu14,%fu15,%fu16,%fu17,%fu18,%fu19,%fu20,%fu21,%fu22,%fu23,%fu24,%fu25,%fu26,%fu27,%fu28,%fu29,%fu30,%fu31}, %rd_ta, %rd_tb, 1, 1, 1, 0, 0;
    add.u64 %rd_ta, %rd_da, 6; add.u64 %rd_tb, %rd_du, 6;
    wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%fu0,%fu1,%fu2,%fu3,%fu4,%fu5,%fu6,%fu7,%fu8,%fu9,%fu10,%fu11,%fu12,%fu13,%fu14,%fu15,%fu16,%fu17,%fu18,%fu19,%fu20,%fu21,%fu22,%fu23,%fu24,%fu25,%fu26,%fu27,%fu28,%fu29,%fu30,%fu31}, %rd_ta, %rd_tb, 1, 1, 1, 0, 0;
    wgmma.commit_group.sync.aligned;
    wgmma.wait_group.sync.aligned 0; bar.sync 0;
    add.u32 %r28, %r28, 1; add.u64 %rd_kfx, %rd_kfx, 256;
    add.u64 %rd_kw, %rd_kw, 64; add.u64 %rd_ks, %rd_ks, 2; bra L_MXGU_KB;
L_MXGU_EPI:
    ld.param.f32 %fgcap, [p_gcap]; ld.param.f32 %fucap, [p_ucap];
    setp.gt.f32 %p9, %fgcap, 0.0;
    shl.b32 %r23, %r2, 4; add.u32 %r23, %r23, %r4; add.u32 %r24, %r23, 8;
    setp.lt.u32 %p0, %r23, %r37; setp.lt.u32 %p1, %r24, %r37;
    min.u32 %r23, %r23, %r38; min.u32 %r24, %r24, %r38;
    add.u32 %r23, %r43, %r23; add.u32 %r24, %r43, %r24;
    shl.b32 %r26, %r5, 1; add.u32 %r26, %r6, %r26; cvt.u64.u32 %rd9, %r26;
    mul.wide.u32 %rd_o0, %r23, %r11; add.u64 %rd_o0, %rd_o0, %rd9; shl.b64 %rd_o0, %rd_o0, 2; add.u64 %rd_o0, %rd5, %rd_o0;
    mul.wide.u32 %rd_o1, %r24, %r11; add.u64 %rd_o1, %rd_o1, %rd9; shl.b64 %rd_o1, %rd_o1, 2; add.u64 %rd_o1, %rd5, %rd_o1;
    mul.rn.f32 %fg0, %fg0, %fs2g; mul.rn.f32 %fu0, %fu0, %fs2u; mul.rn.f32 %ft0, %fg0, 0fBFB8AA3B; ex2.approx.f32 %ft0, %ft0; add.rn.f32 %ft0, %ft0, 1.0; rcp.approx.f32 %ft0, %ft0; @!%p9 bra L_MXGU_NC0;
    div.rn.f32 %ft1, %fg0, %fgcap; abs.f32 %ft2, %ft1; mul.rn.f32 %ft2, %ft2, 0fC038AA3B; ex2.approx.f32 %ft2, %ft2; sub.rn.f32 %ft3, 1.0, %ft2; add.rn.f32 %ft4, 1.0, %ft2; div.rn.f32 %ft3, %ft3, %ft4; setp.lt.f32 %p5, %ft1, 0.0; neg.f32 %ft4, %ft3; selp.f32 %ft3, %ft4, %ft3, %p5; mul.rn.f32 %fg0, %ft3, %fgcap;
    div.rn.f32 %ft1, %fu0, %fucap; abs.f32 %ft2, %ft1; mul.rn.f32 %ft2, %ft2, 0fC038AA3B; ex2.approx.f32 %ft2, %ft2; sub.rn.f32 %ft3, 1.0, %ft2; add.rn.f32 %ft4, 1.0, %ft2; div.rn.f32 %ft3, %ft3, %ft4; setp.lt.f32 %p5, %ft1, 0.0; neg.f32 %ft4, %ft3; selp.f32 %ft3, %ft4, %ft3, %p5; mul.rn.f32 %fu0, %ft3, %fucap;
L_MXGU_NC0: mul.rn.f32 %fg0, %fg0, %ft0; mul.rn.f32 %fg0, %fg0, %fu0;
    mul.rn.f32 %fg1, %fg1, %fs2g; mul.rn.f32 %fu1, %fu1, %fs2u; mul.rn.f32 %ft0, %fg1, 0fBFB8AA3B; ex2.approx.f32 %ft0, %ft0; add.rn.f32 %ft0, %ft0, 1.0; rcp.approx.f32 %ft0, %ft0; @!%p9 bra L_MXGU_NC1;
    div.rn.f32 %ft1, %fg1, %fgcap; abs.f32 %ft2, %ft1; mul.rn.f32 %ft2, %ft2, 0fC038AA3B; ex2.approx.f32 %ft2, %ft2; sub.rn.f32 %ft3, 1.0, %ft2; add.rn.f32 %ft4, 1.0, %ft2; div.rn.f32 %ft3, %ft3, %ft4; setp.lt.f32 %p5, %ft1, 0.0; neg.f32 %ft4, %ft3; selp.f32 %ft3, %ft4, %ft3, %p5; mul.rn.f32 %fg1, %ft3, %fgcap;
    div.rn.f32 %ft1, %fu1, %fucap; abs.f32 %ft2, %ft1; mul.rn.f32 %ft2, %ft2, 0fC038AA3B; ex2.approx.f32 %ft2, %ft2; sub.rn.f32 %ft3, 1.0, %ft2; add.rn.f32 %ft4, 1.0, %ft2; div.rn.f32 %ft3, %ft3, %ft4; setp.lt.f32 %p5, %ft1, 0.0; neg.f32 %ft4, %ft3; selp.f32 %ft3, %ft4, %ft3, %p5; mul.rn.f32 %fu1, %ft3, %fucap;
L_MXGU_NC1: mul.rn.f32 %fg1, %fg1, %ft0; mul.rn.f32 %fg1, %fg1, %fu1;
    mul.rn.f32 %fg2, %fg2, %fs2g; mul.rn.f32 %fu2, %fu2, %fs2u; mul.rn.f32 %ft0, %fg2, 0fBFB8AA3B; ex2.approx.f32 %ft0, %ft0; add.rn.f32 %ft0, %ft0, 1.0; rcp.approx.f32 %ft0, %ft0; @!%p9 bra L_MXGU_NC2;
    div.rn.f32 %ft1, %fg2, %fgcap; abs.f32 %ft2, %ft1; mul.rn.f32 %ft2, %ft2, 0fC038AA3B; ex2.approx.f32 %ft2, %ft2; sub.rn.f32 %ft3, 1.0, %ft2; add.rn.f32 %ft4, 1.0, %ft2; div.rn.f32 %ft3, %ft3, %ft4; setp.lt.f32 %p5, %ft1, 0.0; neg.f32 %ft4, %ft3; selp.f32 %ft3, %ft4, %ft3, %p5; mul.rn.f32 %fg2, %ft3, %fgcap;
    div.rn.f32 %ft1, %fu2, %fucap; abs.f32 %ft2, %ft1; mul.rn.f32 %ft2, %ft2, 0fC038AA3B; ex2.approx.f32 %ft2, %ft2; sub.rn.f32 %ft3, 1.0, %ft2; add.rn.f32 %ft4, 1.0, %ft2; div.rn.f32 %ft3, %ft3, %ft4; setp.lt.f32 %p5, %ft1, 0.0; neg.f32 %ft4, %ft3; selp.f32 %ft3, %ft4, %ft3, %p5; mul.rn.f32 %fu2, %ft3, %fucap;
L_MXGU_NC2: mul.rn.f32 %fg2, %fg2, %ft0; mul.rn.f32 %fg2, %fg2, %fu2;
    mul.rn.f32 %fg3, %fg3, %fs2g; mul.rn.f32 %fu3, %fu3, %fs2u; mul.rn.f32 %ft0, %fg3, 0fBFB8AA3B; ex2.approx.f32 %ft0, %ft0; add.rn.f32 %ft0, %ft0, 1.0; rcp.approx.f32 %ft0, %ft0; @!%p9 bra L_MXGU_NC3;
    div.rn.f32 %ft1, %fg3, %fgcap; abs.f32 %ft2, %ft1; mul.rn.f32 %ft2, %ft2, 0fC038AA3B; ex2.approx.f32 %ft2, %ft2; sub.rn.f32 %ft3, 1.0, %ft2; add.rn.f32 %ft4, 1.0, %ft2; div.rn.f32 %ft3, %ft3, %ft4; setp.lt.f32 %p5, %ft1, 0.0; neg.f32 %ft4, %ft3; selp.f32 %ft3, %ft4, %ft3, %p5; mul.rn.f32 %fg3, %ft3, %fgcap;
    div.rn.f32 %ft1, %fu3, %fucap; abs.f32 %ft2, %ft1; mul.rn.f32 %ft2, %ft2, 0fC038AA3B; ex2.approx.f32 %ft2, %ft2; sub.rn.f32 %ft3, 1.0, %ft2; add.rn.f32 %ft4, 1.0, %ft2; div.rn.f32 %ft3, %ft3, %ft4; setp.lt.f32 %p5, %ft1, 0.0; neg.f32 %ft4, %ft3; selp.f32 %ft3, %ft4, %ft3, %p5; mul.rn.f32 %fu3, %ft3, %fucap;
L_MXGU_NC3: mul.rn.f32 %fg3, %fg3, %ft0; mul.rn.f32 %fg3, %fg3, %fu3;
    mul.rn.f32 %fg4, %fg4, %fs2g; mul.rn.f32 %fu4, %fu4, %fs2u; mul.rn.f32 %ft0, %fg4, 0fBFB8AA3B; ex2.approx.f32 %ft0, %ft0; add.rn.f32 %ft0, %ft0, 1.0; rcp.approx.f32 %ft0, %ft0; @!%p9 bra L_MXGU_NC4;
    div.rn.f32 %ft1, %fg4, %fgcap; abs.f32 %ft2, %ft1; mul.rn.f32 %ft2, %ft2, 0fC038AA3B; ex2.approx.f32 %ft2, %ft2; sub.rn.f32 %ft3, 1.0, %ft2; add.rn.f32 %ft4, 1.0, %ft2; div.rn.f32 %ft3, %ft3, %ft4; setp.lt.f32 %p5, %ft1, 0.0; neg.f32 %ft4, %ft3; selp.f32 %ft3, %ft4, %ft3, %p5; mul.rn.f32 %fg4, %ft3, %fgcap;
    div.rn.f32 %ft1, %fu4, %fucap; abs.f32 %ft2, %ft1; mul.rn.f32 %ft2, %ft2, 0fC038AA3B; ex2.approx.f32 %ft2, %ft2; sub.rn.f32 %ft3, 1.0, %ft2; add.rn.f32 %ft4, 1.0, %ft2; div.rn.f32 %ft3, %ft3, %ft4; setp.lt.f32 %p5, %ft1, 0.0; neg.f32 %ft4, %ft3; selp.f32 %ft3, %ft4, %ft3, %p5; mul.rn.f32 %fu4, %ft3, %fucap;
L_MXGU_NC4: mul.rn.f32 %fg4, %fg4, %ft0; mul.rn.f32 %fg4, %fg4, %fu4;
    mul.rn.f32 %fg5, %fg5, %fs2g; mul.rn.f32 %fu5, %fu5, %fs2u; mul.rn.f32 %ft0, %fg5, 0fBFB8AA3B; ex2.approx.f32 %ft0, %ft0; add.rn.f32 %ft0, %ft0, 1.0; rcp.approx.f32 %ft0, %ft0; @!%p9 bra L_MXGU_NC5;
    div.rn.f32 %ft1, %fg5, %fgcap; abs.f32 %ft2, %ft1; mul.rn.f32 %ft2, %ft2, 0fC038AA3B; ex2.approx.f32 %ft2, %ft2; sub.rn.f32 %ft3, 1.0, %ft2; add.rn.f32 %ft4, 1.0, %ft2; div.rn.f32 %ft3, %ft3, %ft4; setp.lt.f32 %p5, %ft1, 0.0; neg.f32 %ft4, %ft3; selp.f32 %ft3, %ft4, %ft3, %p5; mul.rn.f32 %fg5, %ft3, %fgcap;
    div.rn.f32 %ft1, %fu5, %fucap; abs.f32 %ft2, %ft1; mul.rn.f32 %ft2, %ft2, 0fC038AA3B; ex2.approx.f32 %ft2, %ft2; sub.rn.f32 %ft3, 1.0, %ft2; add.rn.f32 %ft4, 1.0, %ft2; div.rn.f32 %ft3, %ft3, %ft4; setp.lt.f32 %p5, %ft1, 0.0; neg.f32 %ft4, %ft3; selp.f32 %ft3, %ft4, %ft3, %p5; mul.rn.f32 %fu5, %ft3, %fucap;
L_MXGU_NC5: mul.rn.f32 %fg5, %fg5, %ft0; mul.rn.f32 %fg5, %fg5, %fu5;
    mul.rn.f32 %fg6, %fg6, %fs2g; mul.rn.f32 %fu6, %fu6, %fs2u; mul.rn.f32 %ft0, %fg6, 0fBFB8AA3B; ex2.approx.f32 %ft0, %ft0; add.rn.f32 %ft0, %ft0, 1.0; rcp.approx.f32 %ft0, %ft0; @!%p9 bra L_MXGU_NC6;
    div.rn.f32 %ft1, %fg6, %fgcap; abs.f32 %ft2, %ft1; mul.rn.f32 %ft2, %ft2, 0fC038AA3B; ex2.approx.f32 %ft2, %ft2; sub.rn.f32 %ft3, 1.0, %ft2; add.rn.f32 %ft4, 1.0, %ft2; div.rn.f32 %ft3, %ft3, %ft4; setp.lt.f32 %p5, %ft1, 0.0; neg.f32 %ft4, %ft3; selp.f32 %ft3, %ft4, %ft3, %p5; mul.rn.f32 %fg6, %ft3, %fgcap;
    div.rn.f32 %ft1, %fu6, %fucap; abs.f32 %ft2, %ft1; mul.rn.f32 %ft2, %ft2, 0fC038AA3B; ex2.approx.f32 %ft2, %ft2; sub.rn.f32 %ft3, 1.0, %ft2; add.rn.f32 %ft4, 1.0, %ft2; div.rn.f32 %ft3, %ft3, %ft4; setp.lt.f32 %p5, %ft1, 0.0; neg.f32 %ft4, %ft3; selp.f32 %ft3, %ft4, %ft3, %p5; mul.rn.f32 %fu6, %ft3, %fucap;
L_MXGU_NC6: mul.rn.f32 %fg6, %fg6, %ft0; mul.rn.f32 %fg6, %fg6, %fu6;
    mul.rn.f32 %fg7, %fg7, %fs2g; mul.rn.f32 %fu7, %fu7, %fs2u; mul.rn.f32 %ft0, %fg7, 0fBFB8AA3B; ex2.approx.f32 %ft0, %ft0; add.rn.f32 %ft0, %ft0, 1.0; rcp.approx.f32 %ft0, %ft0; @!%p9 bra L_MXGU_NC7;
    div.rn.f32 %ft1, %fg7, %fgcap; abs.f32 %ft2, %ft1; mul.rn.f32 %ft2, %ft2, 0fC038AA3B; ex2.approx.f32 %ft2, %ft2; sub.rn.f32 %ft3, 1.0, %ft2; add.rn.f32 %ft4, 1.0, %ft2; div.rn.f32 %ft3, %ft3, %ft4; setp.lt.f32 %p5, %ft1, 0.0; neg.f32 %ft4, %ft3; selp.f32 %ft3, %ft4, %ft3, %p5; mul.rn.f32 %fg7, %ft3, %fgcap;
    div.rn.f32 %ft1, %fu7, %fucap; abs.f32 %ft2, %ft1; mul.rn.f32 %ft2, %ft2, 0fC038AA3B; ex2.approx.f32 %ft2, %ft2; sub.rn.f32 %ft3, 1.0, %ft2; add.rn.f32 %ft4, 1.0, %ft2; div.rn.f32 %ft3, %ft3, %ft4; setp.lt.f32 %p5, %ft1, 0.0; neg.f32 %ft4, %ft3; selp.f32 %ft3, %ft4, %ft3, %p5; mul.rn.f32 %fu7, %ft3, %fucap;
L_MXGU_NC7: mul.rn.f32 %fg7, %fg7, %ft0; mul.rn.f32 %fg7, %fg7, %fu7;
    mul.rn.f32 %fg8, %fg8, %fs2g; mul.rn.f32 %fu8, %fu8, %fs2u; mul.rn.f32 %ft0, %fg8, 0fBFB8AA3B; ex2.approx.f32 %ft0, %ft0; add.rn.f32 %ft0, %ft0, 1.0; rcp.approx.f32 %ft0, %ft0; @!%p9 bra L_MXGU_NC8;
    div.rn.f32 %ft1, %fg8, %fgcap; abs.f32 %ft2, %ft1; mul.rn.f32 %ft2, %ft2, 0fC038AA3B; ex2.approx.f32 %ft2, %ft2; sub.rn.f32 %ft3, 1.0, %ft2; add.rn.f32 %ft4, 1.0, %ft2; div.rn.f32 %ft3, %ft3, %ft4; setp.lt.f32 %p5, %ft1, 0.0; neg.f32 %ft4, %ft3; selp.f32 %ft3, %ft4, %ft3, %p5; mul.rn.f32 %fg8, %ft3, %fgcap;
    div.rn.f32 %ft1, %fu8, %fucap; abs.f32 %ft2, %ft1; mul.rn.f32 %ft2, %ft2, 0fC038AA3B; ex2.approx.f32 %ft2, %ft2; sub.rn.f32 %ft3, 1.0, %ft2; add.rn.f32 %ft4, 1.0, %ft2; div.rn.f32 %ft3, %ft3, %ft4; setp.lt.f32 %p5, %ft1, 0.0; neg.f32 %ft4, %ft3; selp.f32 %ft3, %ft4, %ft3, %p5; mul.rn.f32 %fu8, %ft3, %fucap;
L_MXGU_NC8: mul.rn.f32 %fg8, %fg8, %ft0; mul.rn.f32 %fg8, %fg8, %fu8;
    mul.rn.f32 %fg9, %fg9, %fs2g; mul.rn.f32 %fu9, %fu9, %fs2u; mul.rn.f32 %ft0, %fg9, 0fBFB8AA3B; ex2.approx.f32 %ft0, %ft0; add.rn.f32 %ft0, %ft0, 1.0; rcp.approx.f32 %ft0, %ft0; @!%p9 bra L_MXGU_NC9;
    div.rn.f32 %ft1, %fg9, %fgcap; abs.f32 %ft2, %ft1; mul.rn.f32 %ft2, %ft2, 0fC038AA3B; ex2.approx.f32 %ft2, %ft2; sub.rn.f32 %ft3, 1.0, %ft2; add.rn.f32 %ft4, 1.0, %ft2; div.rn.f32 %ft3, %ft3, %ft4; setp.lt.f32 %p5, %ft1, 0.0; neg.f32 %ft4, %ft3; selp.f32 %ft3, %ft4, %ft3, %p5; mul.rn.f32 %fg9, %ft3, %fgcap;
    div.rn.f32 %ft1, %fu9, %fucap; abs.f32 %ft2, %ft1; mul.rn.f32 %ft2, %ft2, 0fC038AA3B; ex2.approx.f32 %ft2, %ft2; sub.rn.f32 %ft3, 1.0, %ft2; add.rn.f32 %ft4, 1.0, %ft2; div.rn.f32 %ft3, %ft3, %ft4; setp.lt.f32 %p5, %ft1, 0.0; neg.f32 %ft4, %ft3; selp.f32 %ft3, %ft4, %ft3, %p5; mul.rn.f32 %fu9, %ft3, %fucap;
L_MXGU_NC9: mul.rn.f32 %fg9, %fg9, %ft0; mul.rn.f32 %fg9, %fg9, %fu9;
    mul.rn.f32 %fg10, %fg10, %fs2g; mul.rn.f32 %fu10, %fu10, %fs2u; mul.rn.f32 %ft0, %fg10, 0fBFB8AA3B; ex2.approx.f32 %ft0, %ft0; add.rn.f32 %ft0, %ft0, 1.0; rcp.approx.f32 %ft0, %ft0; @!%p9 bra L_MXGU_NC10;
    div.rn.f32 %ft1, %fg10, %fgcap; abs.f32 %ft2, %ft1; mul.rn.f32 %ft2, %ft2, 0fC038AA3B; ex2.approx.f32 %ft2, %ft2; sub.rn.f32 %ft3, 1.0, %ft2; add.rn.f32 %ft4, 1.0, %ft2; div.rn.f32 %ft3, %ft3, %ft4; setp.lt.f32 %p5, %ft1, 0.0; neg.f32 %ft4, %ft3; selp.f32 %ft3, %ft4, %ft3, %p5; mul.rn.f32 %fg10, %ft3, %fgcap;
    div.rn.f32 %ft1, %fu10, %fucap; abs.f32 %ft2, %ft1; mul.rn.f32 %ft2, %ft2, 0fC038AA3B; ex2.approx.f32 %ft2, %ft2; sub.rn.f32 %ft3, 1.0, %ft2; add.rn.f32 %ft4, 1.0, %ft2; div.rn.f32 %ft3, %ft3, %ft4; setp.lt.f32 %p5, %ft1, 0.0; neg.f32 %ft4, %ft3; selp.f32 %ft3, %ft4, %ft3, %p5; mul.rn.f32 %fu10, %ft3, %fucap;
L_MXGU_NC10: mul.rn.f32 %fg10, %fg10, %ft0; mul.rn.f32 %fg10, %fg10, %fu10;
    mul.rn.f32 %fg11, %fg11, %fs2g; mul.rn.f32 %fu11, %fu11, %fs2u; mul.rn.f32 %ft0, %fg11, 0fBFB8AA3B; ex2.approx.f32 %ft0, %ft0; add.rn.f32 %ft0, %ft0, 1.0; rcp.approx.f32 %ft0, %ft0; @!%p9 bra L_MXGU_NC11;
    div.rn.f32 %ft1, %fg11, %fgcap; abs.f32 %ft2, %ft1; mul.rn.f32 %ft2, %ft2, 0fC038AA3B; ex2.approx.f32 %ft2, %ft2; sub.rn.f32 %ft3, 1.0, %ft2; add.rn.f32 %ft4, 1.0, %ft2; div.rn.f32 %ft3, %ft3, %ft4; setp.lt.f32 %p5, %ft1, 0.0; neg.f32 %ft4, %ft3; selp.f32 %ft3, %ft4, %ft3, %p5; mul.rn.f32 %fg11, %ft3, %fgcap;
    div.rn.f32 %ft1, %fu11, %fucap; abs.f32 %ft2, %ft1; mul.rn.f32 %ft2, %ft2, 0fC038AA3B; ex2.approx.f32 %ft2, %ft2; sub.rn.f32 %ft3, 1.0, %ft2; add.rn.f32 %ft4, 1.0, %ft2; div.rn.f32 %ft3, %ft3, %ft4; setp.lt.f32 %p5, %ft1, 0.0; neg.f32 %ft4, %ft3; selp.f32 %ft3, %ft4, %ft3, %p5; mul.rn.f32 %fu11, %ft3, %fucap;
L_MXGU_NC11: mul.rn.f32 %fg11, %fg11, %ft0; mul.rn.f32 %fg11, %fg11, %fu11;
    mul.rn.f32 %fg12, %fg12, %fs2g; mul.rn.f32 %fu12, %fu12, %fs2u; mul.rn.f32 %ft0, %fg12, 0fBFB8AA3B; ex2.approx.f32 %ft0, %ft0; add.rn.f32 %ft0, %ft0, 1.0; rcp.approx.f32 %ft0, %ft0; @!%p9 bra L_MXGU_NC12;
    div.rn.f32 %ft1, %fg12, %fgcap; abs.f32 %ft2, %ft1; mul.rn.f32 %ft2, %ft2, 0fC038AA3B; ex2.approx.f32 %ft2, %ft2; sub.rn.f32 %ft3, 1.0, %ft2; add.rn.f32 %ft4, 1.0, %ft2; div.rn.f32 %ft3, %ft3, %ft4; setp.lt.f32 %p5, %ft1, 0.0; neg.f32 %ft4, %ft3; selp.f32 %ft3, %ft4, %ft3, %p5; mul.rn.f32 %fg12, %ft3, %fgcap;
    div.rn.f32 %ft1, %fu12, %fucap; abs.f32 %ft2, %ft1; mul.rn.f32 %ft2, %ft2, 0fC038AA3B; ex2.approx.f32 %ft2, %ft2; sub.rn.f32 %ft3, 1.0, %ft2; add.rn.f32 %ft4, 1.0, %ft2; div.rn.f32 %ft3, %ft3, %ft4; setp.lt.f32 %p5, %ft1, 0.0; neg.f32 %ft4, %ft3; selp.f32 %ft3, %ft4, %ft3, %p5; mul.rn.f32 %fu12, %ft3, %fucap;
L_MXGU_NC12: mul.rn.f32 %fg12, %fg12, %ft0; mul.rn.f32 %fg12, %fg12, %fu12;
    mul.rn.f32 %fg13, %fg13, %fs2g; mul.rn.f32 %fu13, %fu13, %fs2u; mul.rn.f32 %ft0, %fg13, 0fBFB8AA3B; ex2.approx.f32 %ft0, %ft0; add.rn.f32 %ft0, %ft0, 1.0; rcp.approx.f32 %ft0, %ft0; @!%p9 bra L_MXGU_NC13;
    div.rn.f32 %ft1, %fg13, %fgcap; abs.f32 %ft2, %ft1; mul.rn.f32 %ft2, %ft2, 0fC038AA3B; ex2.approx.f32 %ft2, %ft2; sub.rn.f32 %ft3, 1.0, %ft2; add.rn.f32 %ft4, 1.0, %ft2; div.rn.f32 %ft3, %ft3, %ft4; setp.lt.f32 %p5, %ft1, 0.0; neg.f32 %ft4, %ft3; selp.f32 %ft3, %ft4, %ft3, %p5; mul.rn.f32 %fg13, %ft3, %fgcap;
    div.rn.f32 %ft1, %fu13, %fucap; abs.f32 %ft2, %ft1; mul.rn.f32 %ft2, %ft2, 0fC038AA3B; ex2.approx.f32 %ft2, %ft2; sub.rn.f32 %ft3, 1.0, %ft2; add.rn.f32 %ft4, 1.0, %ft2; div.rn.f32 %ft3, %ft3, %ft4; setp.lt.f32 %p5, %ft1, 0.0; neg.f32 %ft4, %ft3; selp.f32 %ft3, %ft4, %ft3, %p5; mul.rn.f32 %fu13, %ft3, %fucap;
L_MXGU_NC13: mul.rn.f32 %fg13, %fg13, %ft0; mul.rn.f32 %fg13, %fg13, %fu13;
    mul.rn.f32 %fg14, %fg14, %fs2g; mul.rn.f32 %fu14, %fu14, %fs2u; mul.rn.f32 %ft0, %fg14, 0fBFB8AA3B; ex2.approx.f32 %ft0, %ft0; add.rn.f32 %ft0, %ft0, 1.0; rcp.approx.f32 %ft0, %ft0; @!%p9 bra L_MXGU_NC14;
    div.rn.f32 %ft1, %fg14, %fgcap; abs.f32 %ft2, %ft1; mul.rn.f32 %ft2, %ft2, 0fC038AA3B; ex2.approx.f32 %ft2, %ft2; sub.rn.f32 %ft3, 1.0, %ft2; add.rn.f32 %ft4, 1.0, %ft2; div.rn.f32 %ft3, %ft3, %ft4; setp.lt.f32 %p5, %ft1, 0.0; neg.f32 %ft4, %ft3; selp.f32 %ft3, %ft4, %ft3, %p5; mul.rn.f32 %fg14, %ft3, %fgcap;
    div.rn.f32 %ft1, %fu14, %fucap; abs.f32 %ft2, %ft1; mul.rn.f32 %ft2, %ft2, 0fC038AA3B; ex2.approx.f32 %ft2, %ft2; sub.rn.f32 %ft3, 1.0, %ft2; add.rn.f32 %ft4, 1.0, %ft2; div.rn.f32 %ft3, %ft3, %ft4; setp.lt.f32 %p5, %ft1, 0.0; neg.f32 %ft4, %ft3; selp.f32 %ft3, %ft4, %ft3, %p5; mul.rn.f32 %fu14, %ft3, %fucap;
L_MXGU_NC14: mul.rn.f32 %fg14, %fg14, %ft0; mul.rn.f32 %fg14, %fg14, %fu14;
    mul.rn.f32 %fg15, %fg15, %fs2g; mul.rn.f32 %fu15, %fu15, %fs2u; mul.rn.f32 %ft0, %fg15, 0fBFB8AA3B; ex2.approx.f32 %ft0, %ft0; add.rn.f32 %ft0, %ft0, 1.0; rcp.approx.f32 %ft0, %ft0; @!%p9 bra L_MXGU_NC15;
    div.rn.f32 %ft1, %fg15, %fgcap; abs.f32 %ft2, %ft1; mul.rn.f32 %ft2, %ft2, 0fC038AA3B; ex2.approx.f32 %ft2, %ft2; sub.rn.f32 %ft3, 1.0, %ft2; add.rn.f32 %ft4, 1.0, %ft2; div.rn.f32 %ft3, %ft3, %ft4; setp.lt.f32 %p5, %ft1, 0.0; neg.f32 %ft4, %ft3; selp.f32 %ft3, %ft4, %ft3, %p5; mul.rn.f32 %fg15, %ft3, %fgcap;
    div.rn.f32 %ft1, %fu15, %fucap; abs.f32 %ft2, %ft1; mul.rn.f32 %ft2, %ft2, 0fC038AA3B; ex2.approx.f32 %ft2, %ft2; sub.rn.f32 %ft3, 1.0, %ft2; add.rn.f32 %ft4, 1.0, %ft2; div.rn.f32 %ft3, %ft3, %ft4; setp.lt.f32 %p5, %ft1, 0.0; neg.f32 %ft4, %ft3; selp.f32 %ft3, %ft4, %ft3, %p5; mul.rn.f32 %fu15, %ft3, %fucap;
L_MXGU_NC15: mul.rn.f32 %fg15, %fg15, %ft0; mul.rn.f32 %fg15, %fg15, %fu15;
    mul.rn.f32 %fg16, %fg16, %fs2g; mul.rn.f32 %fu16, %fu16, %fs2u; mul.rn.f32 %ft0, %fg16, 0fBFB8AA3B; ex2.approx.f32 %ft0, %ft0; add.rn.f32 %ft0, %ft0, 1.0; rcp.approx.f32 %ft0, %ft0; @!%p9 bra L_MXGU_NC16;
    div.rn.f32 %ft1, %fg16, %fgcap; abs.f32 %ft2, %ft1; mul.rn.f32 %ft2, %ft2, 0fC038AA3B; ex2.approx.f32 %ft2, %ft2; sub.rn.f32 %ft3, 1.0, %ft2; add.rn.f32 %ft4, 1.0, %ft2; div.rn.f32 %ft3, %ft3, %ft4; setp.lt.f32 %p5, %ft1, 0.0; neg.f32 %ft4, %ft3; selp.f32 %ft3, %ft4, %ft3, %p5; mul.rn.f32 %fg16, %ft3, %fgcap;
    div.rn.f32 %ft1, %fu16, %fucap; abs.f32 %ft2, %ft1; mul.rn.f32 %ft2, %ft2, 0fC038AA3B; ex2.approx.f32 %ft2, %ft2; sub.rn.f32 %ft3, 1.0, %ft2; add.rn.f32 %ft4, 1.0, %ft2; div.rn.f32 %ft3, %ft3, %ft4; setp.lt.f32 %p5, %ft1, 0.0; neg.f32 %ft4, %ft3; selp.f32 %ft3, %ft4, %ft3, %p5; mul.rn.f32 %fu16, %ft3, %fucap;
L_MXGU_NC16: mul.rn.f32 %fg16, %fg16, %ft0; mul.rn.f32 %fg16, %fg16, %fu16;
    mul.rn.f32 %fg17, %fg17, %fs2g; mul.rn.f32 %fu17, %fu17, %fs2u; mul.rn.f32 %ft0, %fg17, 0fBFB8AA3B; ex2.approx.f32 %ft0, %ft0; add.rn.f32 %ft0, %ft0, 1.0; rcp.approx.f32 %ft0, %ft0; @!%p9 bra L_MXGU_NC17;
    div.rn.f32 %ft1, %fg17, %fgcap; abs.f32 %ft2, %ft1; mul.rn.f32 %ft2, %ft2, 0fC038AA3B; ex2.approx.f32 %ft2, %ft2; sub.rn.f32 %ft3, 1.0, %ft2; add.rn.f32 %ft4, 1.0, %ft2; div.rn.f32 %ft3, %ft3, %ft4; setp.lt.f32 %p5, %ft1, 0.0; neg.f32 %ft4, %ft3; selp.f32 %ft3, %ft4, %ft3, %p5; mul.rn.f32 %fg17, %ft3, %fgcap;
    div.rn.f32 %ft1, %fu17, %fucap; abs.f32 %ft2, %ft1; mul.rn.f32 %ft2, %ft2, 0fC038AA3B; ex2.approx.f32 %ft2, %ft2; sub.rn.f32 %ft3, 1.0, %ft2; add.rn.f32 %ft4, 1.0, %ft2; div.rn.f32 %ft3, %ft3, %ft4; setp.lt.f32 %p5, %ft1, 0.0; neg.f32 %ft4, %ft3; selp.f32 %ft3, %ft4, %ft3, %p5; mul.rn.f32 %fu17, %ft3, %fucap;
L_MXGU_NC17: mul.rn.f32 %fg17, %fg17, %ft0; mul.rn.f32 %fg17, %fg17, %fu17;
    mul.rn.f32 %fg18, %fg18, %fs2g; mul.rn.f32 %fu18, %fu18, %fs2u; mul.rn.f32 %ft0, %fg18, 0fBFB8AA3B; ex2.approx.f32 %ft0, %ft0; add.rn.f32 %ft0, %ft0, 1.0; rcp.approx.f32 %ft0, %ft0; @!%p9 bra L_MXGU_NC18;
    div.rn.f32 %ft1, %fg18, %fgcap; abs.f32 %ft2, %ft1; mul.rn.f32 %ft2, %ft2, 0fC038AA3B; ex2.approx.f32 %ft2, %ft2; sub.rn.f32 %ft3, 1.0, %ft2; add.rn.f32 %ft4, 1.0, %ft2; div.rn.f32 %ft3, %ft3, %ft4; setp.lt.f32 %p5, %ft1, 0.0; neg.f32 %ft4, %ft3; selp.f32 %ft3, %ft4, %ft3, %p5; mul.rn.f32 %fg18, %ft3, %fgcap;
    div.rn.f32 %ft1, %fu18, %fucap; abs.f32 %ft2, %ft1; mul.rn.f32 %ft2, %ft2, 0fC038AA3B; ex2.approx.f32 %ft2, %ft2; sub.rn.f32 %ft3, 1.0, %ft2; add.rn.f32 %ft4, 1.0, %ft2; div.rn.f32 %ft3, %ft3, %ft4; setp.lt.f32 %p5, %ft1, 0.0; neg.f32 %ft4, %ft3; selp.f32 %ft3, %ft4, %ft3, %p5; mul.rn.f32 %fu18, %ft3, %fucap;
L_MXGU_NC18: mul.rn.f32 %fg18, %fg18, %ft0; mul.rn.f32 %fg18, %fg18, %fu18;
    mul.rn.f32 %fg19, %fg19, %fs2g; mul.rn.f32 %fu19, %fu19, %fs2u; mul.rn.f32 %ft0, %fg19, 0fBFB8AA3B; ex2.approx.f32 %ft0, %ft0; add.rn.f32 %ft0, %ft0, 1.0; rcp.approx.f32 %ft0, %ft0; @!%p9 bra L_MXGU_NC19;
    div.rn.f32 %ft1, %fg19, %fgcap; abs.f32 %ft2, %ft1; mul.rn.f32 %ft2, %ft2, 0fC038AA3B; ex2.approx.f32 %ft2, %ft2; sub.rn.f32 %ft3, 1.0, %ft2; add.rn.f32 %ft4, 1.0, %ft2; div.rn.f32 %ft3, %ft3, %ft4; setp.lt.f32 %p5, %ft1, 0.0; neg.f32 %ft4, %ft3; selp.f32 %ft3, %ft4, %ft3, %p5; mul.rn.f32 %fg19, %ft3, %fgcap;
    div.rn.f32 %ft1, %fu19, %fucap; abs.f32 %ft2, %ft1; mul.rn.f32 %ft2, %ft2, 0fC038AA3B; ex2.approx.f32 %ft2, %ft2; sub.rn.f32 %ft3, 1.0, %ft2; add.rn.f32 %ft4, 1.0, %ft2; div.rn.f32 %ft3, %ft3, %ft4; setp.lt.f32 %p5, %ft1, 0.0; neg.f32 %ft4, %ft3; selp.f32 %ft3, %ft4, %ft3, %p5; mul.rn.f32 %fu19, %ft3, %fucap;
L_MXGU_NC19: mul.rn.f32 %fg19, %fg19, %ft0; mul.rn.f32 %fg19, %fg19, %fu19;
    mul.rn.f32 %fg20, %fg20, %fs2g; mul.rn.f32 %fu20, %fu20, %fs2u; mul.rn.f32 %ft0, %fg20, 0fBFB8AA3B; ex2.approx.f32 %ft0, %ft0; add.rn.f32 %ft0, %ft0, 1.0; rcp.approx.f32 %ft0, %ft0; @!%p9 bra L_MXGU_NC20;
    div.rn.f32 %ft1, %fg20, %fgcap; abs.f32 %ft2, %ft1; mul.rn.f32 %ft2, %ft2, 0fC038AA3B; ex2.approx.f32 %ft2, %ft2; sub.rn.f32 %ft3, 1.0, %ft2; add.rn.f32 %ft4, 1.0, %ft2; div.rn.f32 %ft3, %ft3, %ft4; setp.lt.f32 %p5, %ft1, 0.0; neg.f32 %ft4, %ft3; selp.f32 %ft3, %ft4, %ft3, %p5; mul.rn.f32 %fg20, %ft3, %fgcap;
    div.rn.f32 %ft1, %fu20, %fucap; abs.f32 %ft2, %ft1; mul.rn.f32 %ft2, %ft2, 0fC038AA3B; ex2.approx.f32 %ft2, %ft2; sub.rn.f32 %ft3, 1.0, %ft2; add.rn.f32 %ft4, 1.0, %ft2; div.rn.f32 %ft3, %ft3, %ft4; setp.lt.f32 %p5, %ft1, 0.0; neg.f32 %ft4, %ft3; selp.f32 %ft3, %ft4, %ft3, %p5; mul.rn.f32 %fu20, %ft3, %fucap;
L_MXGU_NC20: mul.rn.f32 %fg20, %fg20, %ft0; mul.rn.f32 %fg20, %fg20, %fu20;
    mul.rn.f32 %fg21, %fg21, %fs2g; mul.rn.f32 %fu21, %fu21, %fs2u; mul.rn.f32 %ft0, %fg21, 0fBFB8AA3B; ex2.approx.f32 %ft0, %ft0; add.rn.f32 %ft0, %ft0, 1.0; rcp.approx.f32 %ft0, %ft0; @!%p9 bra L_MXGU_NC21;
    div.rn.f32 %ft1, %fg21, %fgcap; abs.f32 %ft2, %ft1; mul.rn.f32 %ft2, %ft2, 0fC038AA3B; ex2.approx.f32 %ft2, %ft2; sub.rn.f32 %ft3, 1.0, %ft2; add.rn.f32 %ft4, 1.0, %ft2; div.rn.f32 %ft3, %ft3, %ft4; setp.lt.f32 %p5, %ft1, 0.0; neg.f32 %ft4, %ft3; selp.f32 %ft3, %ft4, %ft3, %p5; mul.rn.f32 %fg21, %ft3, %fgcap;
    div.rn.f32 %ft1, %fu21, %fucap; abs.f32 %ft2, %ft1; mul.rn.f32 %ft2, %ft2, 0fC038AA3B; ex2.approx.f32 %ft2, %ft2; sub.rn.f32 %ft3, 1.0, %ft2; add.rn.f32 %ft4, 1.0, %ft2; div.rn.f32 %ft3, %ft3, %ft4; setp.lt.f32 %p5, %ft1, 0.0; neg.f32 %ft4, %ft3; selp.f32 %ft3, %ft4, %ft3, %p5; mul.rn.f32 %fu21, %ft3, %fucap;
L_MXGU_NC21: mul.rn.f32 %fg21, %fg21, %ft0; mul.rn.f32 %fg21, %fg21, %fu21;
    mul.rn.f32 %fg22, %fg22, %fs2g; mul.rn.f32 %fu22, %fu22, %fs2u; mul.rn.f32 %ft0, %fg22, 0fBFB8AA3B; ex2.approx.f32 %ft0, %ft0; add.rn.f32 %ft0, %ft0, 1.0; rcp.approx.f32 %ft0, %ft0; @!%p9 bra L_MXGU_NC22;
    div.rn.f32 %ft1, %fg22, %fgcap; abs.f32 %ft2, %ft1; mul.rn.f32 %ft2, %ft2, 0fC038AA3B; ex2.approx.f32 %ft2, %ft2; sub.rn.f32 %ft3, 1.0, %ft2; add.rn.f32 %ft4, 1.0, %ft2; div.rn.f32 %ft3, %ft3, %ft4; setp.lt.f32 %p5, %ft1, 0.0; neg.f32 %ft4, %ft3; selp.f32 %ft3, %ft4, %ft3, %p5; mul.rn.f32 %fg22, %ft3, %fgcap;
    div.rn.f32 %ft1, %fu22, %fucap; abs.f32 %ft2, %ft1; mul.rn.f32 %ft2, %ft2, 0fC038AA3B; ex2.approx.f32 %ft2, %ft2; sub.rn.f32 %ft3, 1.0, %ft2; add.rn.f32 %ft4, 1.0, %ft2; div.rn.f32 %ft3, %ft3, %ft4; setp.lt.f32 %p5, %ft1, 0.0; neg.f32 %ft4, %ft3; selp.f32 %ft3, %ft4, %ft3, %p5; mul.rn.f32 %fu22, %ft3, %fucap;
L_MXGU_NC22: mul.rn.f32 %fg22, %fg22, %ft0; mul.rn.f32 %fg22, %fg22, %fu22;
    mul.rn.f32 %fg23, %fg23, %fs2g; mul.rn.f32 %fu23, %fu23, %fs2u; mul.rn.f32 %ft0, %fg23, 0fBFB8AA3B; ex2.approx.f32 %ft0, %ft0; add.rn.f32 %ft0, %ft0, 1.0; rcp.approx.f32 %ft0, %ft0; @!%p9 bra L_MXGU_NC23;
    div.rn.f32 %ft1, %fg23, %fgcap; abs.f32 %ft2, %ft1; mul.rn.f32 %ft2, %ft2, 0fC038AA3B; ex2.approx.f32 %ft2, %ft2; sub.rn.f32 %ft3, 1.0, %ft2; add.rn.f32 %ft4, 1.0, %ft2; div.rn.f32 %ft3, %ft3, %ft4; setp.lt.f32 %p5, %ft1, 0.0; neg.f32 %ft4, %ft3; selp.f32 %ft3, %ft4, %ft3, %p5; mul.rn.f32 %fg23, %ft3, %fgcap;
    div.rn.f32 %ft1, %fu23, %fucap; abs.f32 %ft2, %ft1; mul.rn.f32 %ft2, %ft2, 0fC038AA3B; ex2.approx.f32 %ft2, %ft2; sub.rn.f32 %ft3, 1.0, %ft2; add.rn.f32 %ft4, 1.0, %ft2; div.rn.f32 %ft3, %ft3, %ft4; setp.lt.f32 %p5, %ft1, 0.0; neg.f32 %ft4, %ft3; selp.f32 %ft3, %ft4, %ft3, %p5; mul.rn.f32 %fu23, %ft3, %fucap;
L_MXGU_NC23: mul.rn.f32 %fg23, %fg23, %ft0; mul.rn.f32 %fg23, %fg23, %fu23;
    mul.rn.f32 %fg24, %fg24, %fs2g; mul.rn.f32 %fu24, %fu24, %fs2u; mul.rn.f32 %ft0, %fg24, 0fBFB8AA3B; ex2.approx.f32 %ft0, %ft0; add.rn.f32 %ft0, %ft0, 1.0; rcp.approx.f32 %ft0, %ft0; @!%p9 bra L_MXGU_NC24;
    div.rn.f32 %ft1, %fg24, %fgcap; abs.f32 %ft2, %ft1; mul.rn.f32 %ft2, %ft2, 0fC038AA3B; ex2.approx.f32 %ft2, %ft2; sub.rn.f32 %ft3, 1.0, %ft2; add.rn.f32 %ft4, 1.0, %ft2; div.rn.f32 %ft3, %ft3, %ft4; setp.lt.f32 %p5, %ft1, 0.0; neg.f32 %ft4, %ft3; selp.f32 %ft3, %ft4, %ft3, %p5; mul.rn.f32 %fg24, %ft3, %fgcap;
    div.rn.f32 %ft1, %fu24, %fucap; abs.f32 %ft2, %ft1; mul.rn.f32 %ft2, %ft2, 0fC038AA3B; ex2.approx.f32 %ft2, %ft2; sub.rn.f32 %ft3, 1.0, %ft2; add.rn.f32 %ft4, 1.0, %ft2; div.rn.f32 %ft3, %ft3, %ft4; setp.lt.f32 %p5, %ft1, 0.0; neg.f32 %ft4, %ft3; selp.f32 %ft3, %ft4, %ft3, %p5; mul.rn.f32 %fu24, %ft3, %fucap;
L_MXGU_NC24: mul.rn.f32 %fg24, %fg24, %ft0; mul.rn.f32 %fg24, %fg24, %fu24;
    mul.rn.f32 %fg25, %fg25, %fs2g; mul.rn.f32 %fu25, %fu25, %fs2u; mul.rn.f32 %ft0, %fg25, 0fBFB8AA3B; ex2.approx.f32 %ft0, %ft0; add.rn.f32 %ft0, %ft0, 1.0; rcp.approx.f32 %ft0, %ft0; @!%p9 bra L_MXGU_NC25;
    div.rn.f32 %ft1, %fg25, %fgcap; abs.f32 %ft2, %ft1; mul.rn.f32 %ft2, %ft2, 0fC038AA3B; ex2.approx.f32 %ft2, %ft2; sub.rn.f32 %ft3, 1.0, %ft2; add.rn.f32 %ft4, 1.0, %ft2; div.rn.f32 %ft3, %ft3, %ft4; setp.lt.f32 %p5, %ft1, 0.0; neg.f32 %ft4, %ft3; selp.f32 %ft3, %ft4, %ft3, %p5; mul.rn.f32 %fg25, %ft3, %fgcap;
    div.rn.f32 %ft1, %fu25, %fucap; abs.f32 %ft2, %ft1; mul.rn.f32 %ft2, %ft2, 0fC038AA3B; ex2.approx.f32 %ft2, %ft2; sub.rn.f32 %ft3, 1.0, %ft2; add.rn.f32 %ft4, 1.0, %ft2; div.rn.f32 %ft3, %ft3, %ft4; setp.lt.f32 %p5, %ft1, 0.0; neg.f32 %ft4, %ft3; selp.f32 %ft3, %ft4, %ft3, %p5; mul.rn.f32 %fu25, %ft3, %fucap;
L_MXGU_NC25: mul.rn.f32 %fg25, %fg25, %ft0; mul.rn.f32 %fg25, %fg25, %fu25;
    mul.rn.f32 %fg26, %fg26, %fs2g; mul.rn.f32 %fu26, %fu26, %fs2u; mul.rn.f32 %ft0, %fg26, 0fBFB8AA3B; ex2.approx.f32 %ft0, %ft0; add.rn.f32 %ft0, %ft0, 1.0; rcp.approx.f32 %ft0, %ft0; @!%p9 bra L_MXGU_NC26;
    div.rn.f32 %ft1, %fg26, %fgcap; abs.f32 %ft2, %ft1; mul.rn.f32 %ft2, %ft2, 0fC038AA3B; ex2.approx.f32 %ft2, %ft2; sub.rn.f32 %ft3, 1.0, %ft2; add.rn.f32 %ft4, 1.0, %ft2; div.rn.f32 %ft3, %ft3, %ft4; setp.lt.f32 %p5, %ft1, 0.0; neg.f32 %ft4, %ft3; selp.f32 %ft3, %ft4, %ft3, %p5; mul.rn.f32 %fg26, %ft3, %fgcap;
    div.rn.f32 %ft1, %fu26, %fucap; abs.f32 %ft2, %ft1; mul.rn.f32 %ft2, %ft2, 0fC038AA3B; ex2.approx.f32 %ft2, %ft2; sub.rn.f32 %ft3, 1.0, %ft2; add.rn.f32 %ft4, 1.0, %ft2; div.rn.f32 %ft3, %ft3, %ft4; setp.lt.f32 %p5, %ft1, 0.0; neg.f32 %ft4, %ft3; selp.f32 %ft3, %ft4, %ft3, %p5; mul.rn.f32 %fu26, %ft3, %fucap;
L_MXGU_NC26: mul.rn.f32 %fg26, %fg26, %ft0; mul.rn.f32 %fg26, %fg26, %fu26;
    mul.rn.f32 %fg27, %fg27, %fs2g; mul.rn.f32 %fu27, %fu27, %fs2u; mul.rn.f32 %ft0, %fg27, 0fBFB8AA3B; ex2.approx.f32 %ft0, %ft0; add.rn.f32 %ft0, %ft0, 1.0; rcp.approx.f32 %ft0, %ft0; @!%p9 bra L_MXGU_NC27;
    div.rn.f32 %ft1, %fg27, %fgcap; abs.f32 %ft2, %ft1; mul.rn.f32 %ft2, %ft2, 0fC038AA3B; ex2.approx.f32 %ft2, %ft2; sub.rn.f32 %ft3, 1.0, %ft2; add.rn.f32 %ft4, 1.0, %ft2; div.rn.f32 %ft3, %ft3, %ft4; setp.lt.f32 %p5, %ft1, 0.0; neg.f32 %ft4, %ft3; selp.f32 %ft3, %ft4, %ft3, %p5; mul.rn.f32 %fg27, %ft3, %fgcap;
    div.rn.f32 %ft1, %fu27, %fucap; abs.f32 %ft2, %ft1; mul.rn.f32 %ft2, %ft2, 0fC038AA3B; ex2.approx.f32 %ft2, %ft2; sub.rn.f32 %ft3, 1.0, %ft2; add.rn.f32 %ft4, 1.0, %ft2; div.rn.f32 %ft3, %ft3, %ft4; setp.lt.f32 %p5, %ft1, 0.0; neg.f32 %ft4, %ft3; selp.f32 %ft3, %ft4, %ft3, %p5; mul.rn.f32 %fu27, %ft3, %fucap;
L_MXGU_NC27: mul.rn.f32 %fg27, %fg27, %ft0; mul.rn.f32 %fg27, %fg27, %fu27;
    mul.rn.f32 %fg28, %fg28, %fs2g; mul.rn.f32 %fu28, %fu28, %fs2u; mul.rn.f32 %ft0, %fg28, 0fBFB8AA3B; ex2.approx.f32 %ft0, %ft0; add.rn.f32 %ft0, %ft0, 1.0; rcp.approx.f32 %ft0, %ft0; @!%p9 bra L_MXGU_NC28;
    div.rn.f32 %ft1, %fg28, %fgcap; abs.f32 %ft2, %ft1; mul.rn.f32 %ft2, %ft2, 0fC038AA3B; ex2.approx.f32 %ft2, %ft2; sub.rn.f32 %ft3, 1.0, %ft2; add.rn.f32 %ft4, 1.0, %ft2; div.rn.f32 %ft3, %ft3, %ft4; setp.lt.f32 %p5, %ft1, 0.0; neg.f32 %ft4, %ft3; selp.f32 %ft3, %ft4, %ft3, %p5; mul.rn.f32 %fg28, %ft3, %fgcap;
    div.rn.f32 %ft1, %fu28, %fucap; abs.f32 %ft2, %ft1; mul.rn.f32 %ft2, %ft2, 0fC038AA3B; ex2.approx.f32 %ft2, %ft2; sub.rn.f32 %ft3, 1.0, %ft2; add.rn.f32 %ft4, 1.0, %ft2; div.rn.f32 %ft3, %ft3, %ft4; setp.lt.f32 %p5, %ft1, 0.0; neg.f32 %ft4, %ft3; selp.f32 %ft3, %ft4, %ft3, %p5; mul.rn.f32 %fu28, %ft3, %fucap;
L_MXGU_NC28: mul.rn.f32 %fg28, %fg28, %ft0; mul.rn.f32 %fg28, %fg28, %fu28;
    mul.rn.f32 %fg29, %fg29, %fs2g; mul.rn.f32 %fu29, %fu29, %fs2u; mul.rn.f32 %ft0, %fg29, 0fBFB8AA3B; ex2.approx.f32 %ft0, %ft0; add.rn.f32 %ft0, %ft0, 1.0; rcp.approx.f32 %ft0, %ft0; @!%p9 bra L_MXGU_NC29;
    div.rn.f32 %ft1, %fg29, %fgcap; abs.f32 %ft2, %ft1; mul.rn.f32 %ft2, %ft2, 0fC038AA3B; ex2.approx.f32 %ft2, %ft2; sub.rn.f32 %ft3, 1.0, %ft2; add.rn.f32 %ft4, 1.0, %ft2; div.rn.f32 %ft3, %ft3, %ft4; setp.lt.f32 %p5, %ft1, 0.0; neg.f32 %ft4, %ft3; selp.f32 %ft3, %ft4, %ft3, %p5; mul.rn.f32 %fg29, %ft3, %fgcap;
    div.rn.f32 %ft1, %fu29, %fucap; abs.f32 %ft2, %ft1; mul.rn.f32 %ft2, %ft2, 0fC038AA3B; ex2.approx.f32 %ft2, %ft2; sub.rn.f32 %ft3, 1.0, %ft2; add.rn.f32 %ft4, 1.0, %ft2; div.rn.f32 %ft3, %ft3, %ft4; setp.lt.f32 %p5, %ft1, 0.0; neg.f32 %ft4, %ft3; selp.f32 %ft3, %ft4, %ft3, %p5; mul.rn.f32 %fu29, %ft3, %fucap;
L_MXGU_NC29: mul.rn.f32 %fg29, %fg29, %ft0; mul.rn.f32 %fg29, %fg29, %fu29;
    mul.rn.f32 %fg30, %fg30, %fs2g; mul.rn.f32 %fu30, %fu30, %fs2u; mul.rn.f32 %ft0, %fg30, 0fBFB8AA3B; ex2.approx.f32 %ft0, %ft0; add.rn.f32 %ft0, %ft0, 1.0; rcp.approx.f32 %ft0, %ft0; @!%p9 bra L_MXGU_NC30;
    div.rn.f32 %ft1, %fg30, %fgcap; abs.f32 %ft2, %ft1; mul.rn.f32 %ft2, %ft2, 0fC038AA3B; ex2.approx.f32 %ft2, %ft2; sub.rn.f32 %ft3, 1.0, %ft2; add.rn.f32 %ft4, 1.0, %ft2; div.rn.f32 %ft3, %ft3, %ft4; setp.lt.f32 %p5, %ft1, 0.0; neg.f32 %ft4, %ft3; selp.f32 %ft3, %ft4, %ft3, %p5; mul.rn.f32 %fg30, %ft3, %fgcap;
    div.rn.f32 %ft1, %fu30, %fucap; abs.f32 %ft2, %ft1; mul.rn.f32 %ft2, %ft2, 0fC038AA3B; ex2.approx.f32 %ft2, %ft2; sub.rn.f32 %ft3, 1.0, %ft2; add.rn.f32 %ft4, 1.0, %ft2; div.rn.f32 %ft3, %ft3, %ft4; setp.lt.f32 %p5, %ft1, 0.0; neg.f32 %ft4, %ft3; selp.f32 %ft3, %ft4, %ft3, %p5; mul.rn.f32 %fu30, %ft3, %fucap;
L_MXGU_NC30: mul.rn.f32 %fg30, %fg30, %ft0; mul.rn.f32 %fg30, %fg30, %fu30;
    mul.rn.f32 %fg31, %fg31, %fs2g; mul.rn.f32 %fu31, %fu31, %fs2u; mul.rn.f32 %ft0, %fg31, 0fBFB8AA3B; ex2.approx.f32 %ft0, %ft0; add.rn.f32 %ft0, %ft0, 1.0; rcp.approx.f32 %ft0, %ft0; @!%p9 bra L_MXGU_NC31;
    div.rn.f32 %ft1, %fg31, %fgcap; abs.f32 %ft2, %ft1; mul.rn.f32 %ft2, %ft2, 0fC038AA3B; ex2.approx.f32 %ft2, %ft2; sub.rn.f32 %ft3, 1.0, %ft2; add.rn.f32 %ft4, 1.0, %ft2; div.rn.f32 %ft3, %ft3, %ft4; setp.lt.f32 %p5, %ft1, 0.0; neg.f32 %ft4, %ft3; selp.f32 %ft3, %ft4, %ft3, %p5; mul.rn.f32 %fg31, %ft3, %fgcap;
    div.rn.f32 %ft1, %fu31, %fucap; abs.f32 %ft2, %ft1; mul.rn.f32 %ft2, %ft2, 0fC038AA3B; ex2.approx.f32 %ft2, %ft2; sub.rn.f32 %ft3, 1.0, %ft2; add.rn.f32 %ft4, 1.0, %ft2; div.rn.f32 %ft3, %ft3, %ft4; setp.lt.f32 %p5, %ft1, 0.0; neg.f32 %ft4, %ft3; selp.f32 %ft3, %ft4, %ft3, %p5; mul.rn.f32 %fu31, %ft3, %fucap;
L_MXGU_NC31: mul.rn.f32 %fg31, %fg31, %ft0; mul.rn.f32 %fg31, %fg31, %fu31;
    @%p0 st.global.v2.f32 [%rd_o0 + 0], {%fg0, %fg1}; @%p1 st.global.v2.f32 [%rd_o1 + 0], {%fg2, %fg3};
    @%p0 st.global.v2.f32 [%rd_o0 + 32], {%fg4, %fg5}; @%p1 st.global.v2.f32 [%rd_o1 + 32], {%fg6, %fg7};
    @%p0 st.global.v2.f32 [%rd_o0 + 64], {%fg8, %fg9}; @%p1 st.global.v2.f32 [%rd_o1 + 64], {%fg10, %fg11};
    @%p0 st.global.v2.f32 [%rd_o0 + 96], {%fg12, %fg13}; @%p1 st.global.v2.f32 [%rd_o1 + 96], {%fg14, %fg15};
    @%p0 st.global.v2.f32 [%rd_o0 + 128], {%fg16, %fg17}; @%p1 st.global.v2.f32 [%rd_o1 + 128], {%fg18, %fg19};
    @%p0 st.global.v2.f32 [%rd_o0 + 160], {%fg20, %fg21}; @%p1 st.global.v2.f32 [%rd_o1 + 160], {%fg22, %fg23};
    @%p0 st.global.v2.f32 [%rd_o0 + 192], {%fg24, %fg25}; @%p1 st.global.v2.f32 [%rd_o1 + 192], {%fg26, %fg27};
    @%p0 st.global.v2.f32 [%rd_o0 + 224], {%fg28, %fg29}; @%p1 st.global.v2.f32 [%rd_o1 + 224], {%fg30, %fg31};
L_MXGU_EXIT:
    ret;
}

// q_blocks_mxfp8_moe_wgmma_down (BM=64, BN=64, BK=64, Hopper WGMMA BF16, compact tiled)
.visible .entry q_blocks_mxfp8_moe_wgmma_down(
    .param .u64 p_act, .param .u64 p_slab,
    .param .u64 p_pairs, .param .u64 p_wts, .param .u64 p_cnt, .param .u64 p_tmp,
    .param .u64 p_stride, .param .u32 p_off_dw, .param .u32 p_off_ds,
    .param .u32 p_H, .param .u32 p_I, .param .u32 p_max_m
) {
    .shared .align 1024 .b8 s_x[16384];
    .shared .align 1024 .b8 s_w[16384];
    .shared .align 16 .u32 s_pair[64];
    .shared .align 16 .f32 s_wt[64];
    .reg .pred %p<12>, %p_z;
    .reg .u32 %r<44>, %r_nib, %r_sc, %r_tmp0, %r_w0, %r_w1;
    .reg .u64 %rd<28>, %rd_x0, %rd_x1, %rd_x2, %rd_x3, %rd_t, %rd_lut;
    .reg .u64 %rd_da0, %rd_da1, %rd_db0, %rd_db1, %rd_da, %rd_db, %rd_ta, %rd_tb;
    .reg .u64 %rd_sx0, %rd_sx1, %rd_sw0, %rd_sw1, %rd_o0, %rd_o1;
    .reg .u64 %rd_dw0, %rd_ds0, %rd_ws16, %rd_ss16, %rd_kfx, %rd_kw, %rd_ks;
    .reg .f32 %fa<32>, %f<10>, %fs, %fs2d, %fwt0, %fwt1;
    .reg .b32 %hb<4>, %h2;
    .reg .b16 %h0, %h1, %ha, %hb;
    ld.param.u64 %rd0, [p_act]; ld.param.u64 %rd1, [p_slab];
    ld.param.u64 %rd3, [p_pairs]; ld.param.u64 %rd4, [p_wts]; ld.param.u64 %rd5, [p_cnt]; ld.param.u64 %rd6, [p_tmp];
    ld.param.u64 %rd7, [p_stride];
    mov.u32 %r30, %ctaid.y; ld.global.u32 %r31, [%rd5 + 3072]; setp.ge.u32 %p0, %r30, %r31;
    @%p0 bra L_MXDN_EXIT;
    cvt.u64.u32 %rd8, %r30; shl.b64 %rd8, %rd8, 2; add.u64 %rd8, %rd8, 4096; add.u64 %rd8, %rd5, %rd8;
    ld.global.u32 %r31, [%rd8]; shr.u32 %r32, %r31, 16; and.b32 %r36, %r31, 0xFFFF; shl.b32 %r36, %r36, 6;
    cvt.u64.u32 %rd8, %r32; shl.b64 %rd8, %rd8, 2; add.u64 %rd8, %rd5, %rd8;
    ld.global.u32 %r33, [%rd8]; ld.global.u32 %r42, [%rd8 + 2048]; add.u32 %r43, %r42, %r36;
    sub.u32 %r37, %r33, %r36; min.u32 %r37, %r37, 64; sub.u32 %r38, %r37, 1;
    ld.param.u32 %r11, [p_H]; ld.param.u32 %r12, [p_I]; ld.param.u32 %r14, [p_max_m];
    mov.u32 %r0, %tid.x; shr.u32 %r2, %r0, 5; and.b32 %r3, %r0, 31; shr.u32 %r4, %r3, 2; and.b32 %r5, %r3, 3;
    mov.u32 %r6, %ctaid.x; shl.b32 %r6, %r6, 6; shr.u32 %r15, %r12, 6;
    mov.f32 %fs2d, 1.0;
    mov.u64 %rd9, s_pair; mov.u64 %rd10, s_wt;
    mul.wide.u32 %rd8, %r32, %r14; cvt.u64.u32 %rd11, %r36; add.u64 %rd8, %rd8, %rd11; shl.b64 %rd8, %rd8, 2;
    setp.lt.u32 %p1, %r0, 64; @!%p1 bra L_MXDN_TD;
    min.u32 %r21, %r0, %r38; cvt.u64.u32 %rd11, %r21; shl.b64 %rd11, %rd11, 2; add.u64 %rd11, %rd8, %rd11;
    add.u64 %rd12, %rd3, %rd11; ld.global.nc.u32 %r22, [%rd12];
    add.u64 %rd12, %rd4, %rd11; ld.global.nc.f32 %f0, [%rd12]; mul.rn.f32 %f0, %f0, %fs2d;
    cvt.u64.u32 %rd12, %r0; shl.b64 %rd12, %rd12, 2; add.u64 %rd13, %rd9, %rd12; st.shared.u32 [%rd13], %r22;
    add.u64 %rd13, %rd10, %rd12; st.shared.f32 [%rd13], %f0;
L_MXDN_TD:
    bar.sync 0;
    and.b32 %r16, %r0, 7; shr.u32 %r17, %r0, 3;
    and.b32 %r18, %r17, 7; xor.b32 %r18, %r16, %r18;
    shl.b32 %r19, %r17, 7; shl.b32 %r18, %r18, 4; add.u32 %r19, %r19, %r18;
    shl.b32 %r27, %r16, 5; cvt.u64.u32 %rd11, %r27;
    add.u32 %r21, %r17, 0; min.u32 %r21, %r21, %r38; add.u32 %r21, %r43, %r21;
    mul.wide.u32 %rd_x0, %r21, %r12; shl.b64 %rd_x0, %rd_x0, 2; add.u64 %rd_x0, %rd_x0, %rd11; add.u64 %rd_x0, %rd0, %rd_x0;
    add.u32 %r21, %r17, 16; min.u32 %r21, %r21, %r38; add.u32 %r21, %r43, %r21;
    mul.wide.u32 %rd_x1, %r21, %r12; shl.b64 %rd_x1, %rd_x1, 2; add.u64 %rd_x1, %rd_x1, %rd11; add.u64 %rd_x1, %rd0, %rd_x1;
    add.u32 %r21, %r17, 32; min.u32 %r21, %r21, %r38; add.u32 %r21, %r43, %r21;
    mul.wide.u32 %rd_x2, %r21, %r12; shl.b64 %rd_x2, %rd_x2, 2; add.u64 %rd_x2, %rd_x2, %rd11; add.u64 %rd_x2, %rd0, %rd_x2;
    add.u32 %r21, %r17, 48; min.u32 %r21, %r21, %r38; add.u32 %r21, %r43, %r21;
    mul.wide.u32 %rd_x3, %r21, %r12; shl.b64 %rd_x3, %rd_x3, 2; add.u64 %rd_x3, %rd_x3, %rd11; add.u64 %rd_x3, %rd0, %rd_x3;
    cvt.u64.u32 %rd12, %r32; mul.lo.u64 %rd12, %rd12, %rd7; add.u64 %rd12, %rd1, %rd12;
    ld.param.u32 %r21, [p_off_dw]; ld.param.u32 %r22, [p_off_ds]; add.u32 %r25, %r6, %r17;
    mov.u32 %r26, %r12; shr.u32 %r27, %r12, 5;
    shl.b32 %r34, %r16, 3; cvt.u64.u32 %rd13, %r34;
    shr.u32 %r35, %r16, 2; cvt.u64.u32 %rd14, %r35;
    mul.wide.u32 %rd15, %r25, %r26; add.u64 %rd15, %rd15, %rd13; cvt.u64.u32 %rd16, %r21; add.u64 %rd_dw0, %rd12, %rd16; add.u64 %rd_dw0, %rd_dw0, %rd15;
    mul.wide.u32 %rd15, %r25, %r27; add.u64 %rd15, %rd15, %rd14; cvt.u64.u32 %rd16, %r22; add.u64 %rd_ds0, %rd12, %rd16; add.u64 %rd_ds0, %rd_ds0, %rd15;
    cvt.u64.u32 %rd_ws16, %r26; shl.b64 %rd_ws16, %rd_ws16, 4;
    cvt.u64.u32 %rd_ss16, %r27; shl.b64 %rd_ss16, %rd_ss16, 4;
    mov.u64 %rd11, s_x; cvt.u64.u32 %rd12, %r19; add.u64 %rd_sx0, %rd11, %rd12; add.u64 %rd_sx1, %rd_sx0, 8192;
    and.b64 %rd_da0, %rd11, 0x3FFFF; shr.b64 %rd_da0, %rd_da0, 4; or.b64 %rd_da0, %rd_da0, 0x4000004000010000; add.u64 %rd_da1, %rd_da0, 512;
    mov.u64 %rd11, s_w; add.u64 %rd_sw0, %rd11, %rd12; add.u64 %rd_sw1, %rd_sw0, 8192;
    and.b64 %rd_db0, %rd11, 0x3FFFF; shr.b64 %rd_db0, %rd_db0, 4; or.b64 %rd_db0, %rd_db0, 0x4000004000010000; add.u64 %rd_db1, %rd_db0, 512;
    mov.f32 %fa0, 0.0; mov.f32 %fa1, 0.0; mov.f32 %fa2, 0.0; mov.f32 %fa3, 0.0;
    mov.f32 %fa4, 0.0; mov.f32 %fa5, 0.0; mov.f32 %fa6, 0.0; mov.f32 %fa7, 0.0;
    mov.f32 %fa8, 0.0; mov.f32 %fa9, 0.0; mov.f32 %fa10, 0.0; mov.f32 %fa11, 0.0;
    mov.f32 %fa12, 0.0; mov.f32 %fa13, 0.0; mov.f32 %fa14, 0.0; mov.f32 %fa15, 0.0;
    mov.f32 %fa16, 0.0; mov.f32 %fa17, 0.0; mov.f32 %fa18, 0.0; mov.f32 %fa19, 0.0;
    mov.f32 %fa20, 0.0; mov.f32 %fa21, 0.0; mov.f32 %fa22, 0.0; mov.f32 %fa23, 0.0;
    mov.f32 %fa24, 0.0; mov.f32 %fa25, 0.0; mov.f32 %fa26, 0.0; mov.f32 %fa27, 0.0;
    mov.f32 %fa28, 0.0; mov.f32 %fa29, 0.0; mov.f32 %fa30, 0.0; mov.f32 %fa31, 0.0;
    mov.u64 %rd_kfx, 0; mov.u64 %rd_kw, 0; mov.u64 %rd_ks, 0;
    add.u64 %rd18, %rd_x0, %rd_kfx; ld.global.nc.v4.f32 {%f0, %f1, %f2, %f3}, [%rd18 + 0]; ld.global.nc.v4.f32 {%f4, %f5, %f6, %f7}, [%rd18 + 16];
    cvt.rn.bf16x2.f32 %hb0, %f1, %f0; cvt.rn.bf16x2.f32 %hb1, %f3, %f2; cvt.rn.bf16x2.f32 %hb2, %f5, %f4; cvt.rn.bf16x2.f32 %hb3, %f7, %f6;
    st.shared.v4.b32 [%rd_sx0 + 0], {%hb0, %hb1, %hb2, %hb3};
    add.u64 %rd18, %rd_x1, %rd_kfx; ld.global.nc.v4.f32 {%f0, %f1, %f2, %f3}, [%rd18 + 0]; ld.global.nc.v4.f32 {%f4, %f5, %f6, %f7}, [%rd18 + 16];
    cvt.rn.bf16x2.f32 %hb0, %f1, %f0; cvt.rn.bf16x2.f32 %hb1, %f3, %f2; cvt.rn.bf16x2.f32 %hb2, %f5, %f4; cvt.rn.bf16x2.f32 %hb3, %f7, %f6;
    st.shared.v4.b32 [%rd_sx0 + 2048], {%hb0, %hb1, %hb2, %hb3};
    add.u64 %rd18, %rd_x2, %rd_kfx; ld.global.nc.v4.f32 {%f0, %f1, %f2, %f3}, [%rd18 + 0]; ld.global.nc.v4.f32 {%f4, %f5, %f6, %f7}, [%rd18 + 16];
    cvt.rn.bf16x2.f32 %hb0, %f1, %f0; cvt.rn.bf16x2.f32 %hb1, %f3, %f2; cvt.rn.bf16x2.f32 %hb2, %f5, %f4; cvt.rn.bf16x2.f32 %hb3, %f7, %f6;
    st.shared.v4.b32 [%rd_sx0 + 4096], {%hb0, %hb1, %hb2, %hb3};
    add.u64 %rd18, %rd_x3, %rd_kfx; ld.global.nc.v4.f32 {%f0, %f1, %f2, %f3}, [%rd18 + 0]; ld.global.nc.v4.f32 {%f4, %f5, %f6, %f7}, [%rd18 + 16];
    cvt.rn.bf16x2.f32 %hb0, %f1, %f0; cvt.rn.bf16x2.f32 %hb1, %f3, %f2; cvt.rn.bf16x2.f32 %hb2, %f5, %f4; cvt.rn.bf16x2.f32 %hb3, %f7, %f6;
    st.shared.v4.b32 [%rd_sx0 + 6144], {%hb0, %hb1, %hb2, %hb3};
    add.u64 %rd18, %rd_dw0, %rd_kw; add.u64 %rd19, %rd_ds0, %rd_ks;
    ld.global.nc.v2.u32 {%r_w0, %r_w1}, [%rd18]; ld.global.nc.u8 %r_sc, [%rd19]; setp.eq.u32 %p_z, %r_sc, 0; shl.b32 %r_tmp0, %r_sc, 23; selp.u32 %r_tmp0, 0x00400000, %r_tmp0, %p_z; mov.b32 %fs, %r_tmp0;
    mov.b32 {%h0, %h1}, %r_w0; cvt.rn.f16x2.e4m3x2 %h2, %h0; mov.b32 {%ha, %hb}, %h2; cvt.f32.f16 %f0, %ha; cvt.f32.f16 %f1, %hb; mul.rn.f32 %f0, %f0, %fs; mul.rn.f32 %f1, %f1, %fs; cvt.rn.bf16x2.f32 %hb0, %f1, %f0;
    cvt.rn.f16x2.e4m3x2 %h2, %h1; mov.b32 {%ha, %hb}, %h2; cvt.f32.f16 %f2, %ha; cvt.f32.f16 %f3, %hb; mul.rn.f32 %f2, %f2, %fs; mul.rn.f32 %f3, %f3, %fs; cvt.rn.bf16x2.f32 %hb1, %f3, %f2;
    mov.b32 {%h0, %h1}, %r_w1; cvt.rn.f16x2.e4m3x2 %h2, %h0; mov.b32 {%ha, %hb}, %h2; cvt.f32.f16 %f4, %ha; cvt.f32.f16 %f5, %hb; mul.rn.f32 %f4, %f4, %fs; mul.rn.f32 %f5, %f5, %fs; cvt.rn.bf16x2.f32 %hb2, %f5, %f4;
    cvt.rn.f16x2.e4m3x2 %h2, %h1; mov.b32 {%ha, %hb}, %h2; cvt.f32.f16 %f6, %ha; cvt.f32.f16 %f7, %hb; mul.rn.f32 %f6, %f6, %fs; mul.rn.f32 %f7, %f7, %fs; cvt.rn.bf16x2.f32 %hb3, %f7, %f6; st.shared.v4.b32 [%rd_sw0 + 0], {%hb0, %hb1, %hb2, %hb3};
    add.u64 %rd18, %rd18, %rd_ws16; add.u64 %rd19, %rd19, %rd_ss16;
    ld.global.nc.v2.u32 {%r_w0, %r_w1}, [%rd18]; ld.global.nc.u8 %r_sc, [%rd19]; setp.eq.u32 %p_z, %r_sc, 0; shl.b32 %r_tmp0, %r_sc, 23; selp.u32 %r_tmp0, 0x00400000, %r_tmp0, %p_z; mov.b32 %fs, %r_tmp0;
    mov.b32 {%h0, %h1}, %r_w0; cvt.rn.f16x2.e4m3x2 %h2, %h0; mov.b32 {%ha, %hb}, %h2; cvt.f32.f16 %f0, %ha; cvt.f32.f16 %f1, %hb; mul.rn.f32 %f0, %f0, %fs; mul.rn.f32 %f1, %f1, %fs; cvt.rn.bf16x2.f32 %hb0, %f1, %f0;
    cvt.rn.f16x2.e4m3x2 %h2, %h1; mov.b32 {%ha, %hb}, %h2; cvt.f32.f16 %f2, %ha; cvt.f32.f16 %f3, %hb; mul.rn.f32 %f2, %f2, %fs; mul.rn.f32 %f3, %f3, %fs; cvt.rn.bf16x2.f32 %hb1, %f3, %f2;
    mov.b32 {%h0, %h1}, %r_w1; cvt.rn.f16x2.e4m3x2 %h2, %h0; mov.b32 {%ha, %hb}, %h2; cvt.f32.f16 %f4, %ha; cvt.f32.f16 %f5, %hb; mul.rn.f32 %f4, %f4, %fs; mul.rn.f32 %f5, %f5, %fs; cvt.rn.bf16x2.f32 %hb2, %f5, %f4;
    cvt.rn.f16x2.e4m3x2 %h2, %h1; mov.b32 {%ha, %hb}, %h2; cvt.f32.f16 %f6, %ha; cvt.f32.f16 %f7, %hb; mul.rn.f32 %f6, %f6, %fs; mul.rn.f32 %f7, %f7, %fs; cvt.rn.bf16x2.f32 %hb3, %f7, %f6; st.shared.v4.b32 [%rd_sw0 + 2048], {%hb0, %hb1, %hb2, %hb3};
    add.u64 %rd18, %rd18, %rd_ws16; add.u64 %rd19, %rd19, %rd_ss16;
    ld.global.nc.v2.u32 {%r_w0, %r_w1}, [%rd18]; ld.global.nc.u8 %r_sc, [%rd19]; setp.eq.u32 %p_z, %r_sc, 0; shl.b32 %r_tmp0, %r_sc, 23; selp.u32 %r_tmp0, 0x00400000, %r_tmp0, %p_z; mov.b32 %fs, %r_tmp0;
    mov.b32 {%h0, %h1}, %r_w0; cvt.rn.f16x2.e4m3x2 %h2, %h0; mov.b32 {%ha, %hb}, %h2; cvt.f32.f16 %f0, %ha; cvt.f32.f16 %f1, %hb; mul.rn.f32 %f0, %f0, %fs; mul.rn.f32 %f1, %f1, %fs; cvt.rn.bf16x2.f32 %hb0, %f1, %f0;
    cvt.rn.f16x2.e4m3x2 %h2, %h1; mov.b32 {%ha, %hb}, %h2; cvt.f32.f16 %f2, %ha; cvt.f32.f16 %f3, %hb; mul.rn.f32 %f2, %f2, %fs; mul.rn.f32 %f3, %f3, %fs; cvt.rn.bf16x2.f32 %hb1, %f3, %f2;
    mov.b32 {%h0, %h1}, %r_w1; cvt.rn.f16x2.e4m3x2 %h2, %h0; mov.b32 {%ha, %hb}, %h2; cvt.f32.f16 %f4, %ha; cvt.f32.f16 %f5, %hb; mul.rn.f32 %f4, %f4, %fs; mul.rn.f32 %f5, %f5, %fs; cvt.rn.bf16x2.f32 %hb2, %f5, %f4;
    cvt.rn.f16x2.e4m3x2 %h2, %h1; mov.b32 {%ha, %hb}, %h2; cvt.f32.f16 %f6, %ha; cvt.f32.f16 %f7, %hb; mul.rn.f32 %f6, %f6, %fs; mul.rn.f32 %f7, %f7, %fs; cvt.rn.bf16x2.f32 %hb3, %f7, %f6; st.shared.v4.b32 [%rd_sw0 + 4096], {%hb0, %hb1, %hb2, %hb3};
    add.u64 %rd18, %rd18, %rd_ws16; add.u64 %rd19, %rd19, %rd_ss16;
    ld.global.nc.v2.u32 {%r_w0, %r_w1}, [%rd18]; ld.global.nc.u8 %r_sc, [%rd19]; setp.eq.u32 %p_z, %r_sc, 0; shl.b32 %r_tmp0, %r_sc, 23; selp.u32 %r_tmp0, 0x00400000, %r_tmp0, %p_z; mov.b32 %fs, %r_tmp0;
    mov.b32 {%h0, %h1}, %r_w0; cvt.rn.f16x2.e4m3x2 %h2, %h0; mov.b32 {%ha, %hb}, %h2; cvt.f32.f16 %f0, %ha; cvt.f32.f16 %f1, %hb; mul.rn.f32 %f0, %f0, %fs; mul.rn.f32 %f1, %f1, %fs; cvt.rn.bf16x2.f32 %hb0, %f1, %f0;
    cvt.rn.f16x2.e4m3x2 %h2, %h1; mov.b32 {%ha, %hb}, %h2; cvt.f32.f16 %f2, %ha; cvt.f32.f16 %f3, %hb; mul.rn.f32 %f2, %f2, %fs; mul.rn.f32 %f3, %f3, %fs; cvt.rn.bf16x2.f32 %hb1, %f3, %f2;
    mov.b32 {%h0, %h1}, %r_w1; cvt.rn.f16x2.e4m3x2 %h2, %h0; mov.b32 {%ha, %hb}, %h2; cvt.f32.f16 %f4, %ha; cvt.f32.f16 %f5, %hb; mul.rn.f32 %f4, %f4, %fs; mul.rn.f32 %f5, %f5, %fs; cvt.rn.bf16x2.f32 %hb2, %f5, %f4;
    cvt.rn.f16x2.e4m3x2 %h2, %h1; mov.b32 {%ha, %hb}, %h2; cvt.f32.f16 %f6, %ha; cvt.f32.f16 %f7, %hb; mul.rn.f32 %f6, %f6, %fs; mul.rn.f32 %f7, %f7, %fs; cvt.rn.bf16x2.f32 %hb3, %f7, %f6; st.shared.v4.b32 [%rd_sw0 + 6144], {%hb0, %hb1, %hb2, %hb3};
    bar.sync 0; fence.proxy.async.shared::cta;
    mov.u32 %r28, 0;
L_MXDN_KB:
    and.b32 %r29, %r28, 1; setp.eq.u32 %p6, %r29, 0;
    selp.u64 %rd_da, %rd_da0, %rd_da1, %p6; selp.u64 %rd_db, %rd_db0, %rd_db1, %p6;
    wgmma.fence.sync.aligned;
    wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%fa0,%fa1,%fa2,%fa3,%fa4,%fa5,%fa6,%fa7,%fa8,%fa9,%fa10,%fa11,%fa12,%fa13,%fa14,%fa15,%fa16,%fa17,%fa18,%fa19,%fa20,%fa21,%fa22,%fa23,%fa24,%fa25,%fa26,%fa27,%fa28,%fa29,%fa30,%fa31}, %rd_da, %rd_db, 1, 1, 1, 0, 0;
    add.u64 %rd_ta, %rd_da, 2; add.u64 %rd_tb, %rd_db, 2;
    wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%fa0,%fa1,%fa2,%fa3,%fa4,%fa5,%fa6,%fa7,%fa8,%fa9,%fa10,%fa11,%fa12,%fa13,%fa14,%fa15,%fa16,%fa17,%fa18,%fa19,%fa20,%fa21,%fa22,%fa23,%fa24,%fa25,%fa26,%fa27,%fa28,%fa29,%fa30,%fa31}, %rd_ta, %rd_tb, 1, 1, 1, 0, 0;
    add.u64 %rd_ta, %rd_da, 4; add.u64 %rd_tb, %rd_db, 4;
    wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%fa0,%fa1,%fa2,%fa3,%fa4,%fa5,%fa6,%fa7,%fa8,%fa9,%fa10,%fa11,%fa12,%fa13,%fa14,%fa15,%fa16,%fa17,%fa18,%fa19,%fa20,%fa21,%fa22,%fa23,%fa24,%fa25,%fa26,%fa27,%fa28,%fa29,%fa30,%fa31}, %rd_ta, %rd_tb, 1, 1, 1, 0, 0;
    add.u64 %rd_ta, %rd_da, 6; add.u64 %rd_tb, %rd_db, 6;
    wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%fa0,%fa1,%fa2,%fa3,%fa4,%fa5,%fa6,%fa7,%fa8,%fa9,%fa10,%fa11,%fa12,%fa13,%fa14,%fa15,%fa16,%fa17,%fa18,%fa19,%fa20,%fa21,%fa22,%fa23,%fa24,%fa25,%fa26,%fa27,%fa28,%fa29,%fa30,%fa31}, %rd_ta, %rd_tb, 1, 1, 1, 0, 0;
    wgmma.commit_group.sync.aligned;
    add.u32 %r30, %r28, 1; setp.lt.u32 %p7, %r30, %r15; @!%p7 bra L_MXDN_WAIT;
    selp.u64 %rd20, %rd_sx1, %rd_sx0, %p6; selp.u64 %rd21, %rd_sw1, %rd_sw0, %p6;
    add.u64 %rd_kfx, %rd_kfx, 256;
    add.u64 %rd_kw, %rd_kw, 64; add.u64 %rd_ks, %rd_ks, 2;
    add.u64 %rd18, %rd_x0, %rd_kfx; ld.global.nc.v4.f32 {%f0, %f1, %f2, %f3}, [%rd18 + 0]; ld.global.nc.v4.f32 {%f4, %f5, %f6, %f7}, [%rd18 + 16];
    cvt.rn.bf16x2.f32 %hb0, %f1, %f0; cvt.rn.bf16x2.f32 %hb1, %f3, %f2; cvt.rn.bf16x2.f32 %hb2, %f5, %f4; cvt.rn.bf16x2.f32 %hb3, %f7, %f6;
    st.shared.v4.b32 [%rd20 + 0], {%hb0, %hb1, %hb2, %hb3};
    add.u64 %rd18, %rd_x1, %rd_kfx; ld.global.nc.v4.f32 {%f0, %f1, %f2, %f3}, [%rd18 + 0]; ld.global.nc.v4.f32 {%f4, %f5, %f6, %f7}, [%rd18 + 16];
    cvt.rn.bf16x2.f32 %hb0, %f1, %f0; cvt.rn.bf16x2.f32 %hb1, %f3, %f2; cvt.rn.bf16x2.f32 %hb2, %f5, %f4; cvt.rn.bf16x2.f32 %hb3, %f7, %f6;
    st.shared.v4.b32 [%rd20 + 2048], {%hb0, %hb1, %hb2, %hb3};
    add.u64 %rd18, %rd_x2, %rd_kfx; ld.global.nc.v4.f32 {%f0, %f1, %f2, %f3}, [%rd18 + 0]; ld.global.nc.v4.f32 {%f4, %f5, %f6, %f7}, [%rd18 + 16];
    cvt.rn.bf16x2.f32 %hb0, %f1, %f0; cvt.rn.bf16x2.f32 %hb1, %f3, %f2; cvt.rn.bf16x2.f32 %hb2, %f5, %f4; cvt.rn.bf16x2.f32 %hb3, %f7, %f6;
    st.shared.v4.b32 [%rd20 + 4096], {%hb0, %hb1, %hb2, %hb3};
    add.u64 %rd18, %rd_x3, %rd_kfx; ld.global.nc.v4.f32 {%f0, %f1, %f2, %f3}, [%rd18 + 0]; ld.global.nc.v4.f32 {%f4, %f5, %f6, %f7}, [%rd18 + 16];
    cvt.rn.bf16x2.f32 %hb0, %f1, %f0; cvt.rn.bf16x2.f32 %hb1, %f3, %f2; cvt.rn.bf16x2.f32 %hb2, %f5, %f4; cvt.rn.bf16x2.f32 %hb3, %f7, %f6;
    st.shared.v4.b32 [%rd20 + 6144], {%hb0, %hb1, %hb2, %hb3};
    add.u64 %rd18, %rd_dw0, %rd_kw; add.u64 %rd19, %rd_ds0, %rd_ks;
    ld.global.nc.v2.u32 {%r_w0, %r_w1}, [%rd18]; ld.global.nc.u8 %r_sc, [%rd19]; setp.eq.u32 %p_z, %r_sc, 0; shl.b32 %r_tmp0, %r_sc, 23; selp.u32 %r_tmp0, 0x00400000, %r_tmp0, %p_z; mov.b32 %fs, %r_tmp0;
    mov.b32 {%h0, %h1}, %r_w0; cvt.rn.f16x2.e4m3x2 %h2, %h0; mov.b32 {%ha, %hb}, %h2; cvt.f32.f16 %f0, %ha; cvt.f32.f16 %f1, %hb; mul.rn.f32 %f0, %f0, %fs; mul.rn.f32 %f1, %f1, %fs; cvt.rn.bf16x2.f32 %hb0, %f1, %f0;
    cvt.rn.f16x2.e4m3x2 %h2, %h1; mov.b32 {%ha, %hb}, %h2; cvt.f32.f16 %f2, %ha; cvt.f32.f16 %f3, %hb; mul.rn.f32 %f2, %f2, %fs; mul.rn.f32 %f3, %f3, %fs; cvt.rn.bf16x2.f32 %hb1, %f3, %f2;
    mov.b32 {%h0, %h1}, %r_w1; cvt.rn.f16x2.e4m3x2 %h2, %h0; mov.b32 {%ha, %hb}, %h2; cvt.f32.f16 %f4, %ha; cvt.f32.f16 %f5, %hb; mul.rn.f32 %f4, %f4, %fs; mul.rn.f32 %f5, %f5, %fs; cvt.rn.bf16x2.f32 %hb2, %f5, %f4;
    cvt.rn.f16x2.e4m3x2 %h2, %h1; mov.b32 {%ha, %hb}, %h2; cvt.f32.f16 %f6, %ha; cvt.f32.f16 %f7, %hb; mul.rn.f32 %f6, %f6, %fs; mul.rn.f32 %f7, %f7, %fs; cvt.rn.bf16x2.f32 %hb3, %f7, %f6; st.shared.v4.b32 [%rd21 + 0], {%hb0, %hb1, %hb2, %hb3};
    add.u64 %rd18, %rd18, %rd_ws16; add.u64 %rd19, %rd19, %rd_ss16;
    ld.global.nc.v2.u32 {%r_w0, %r_w1}, [%rd18]; ld.global.nc.u8 %r_sc, [%rd19]; setp.eq.u32 %p_z, %r_sc, 0; shl.b32 %r_tmp0, %r_sc, 23; selp.u32 %r_tmp0, 0x00400000, %r_tmp0, %p_z; mov.b32 %fs, %r_tmp0;
    mov.b32 {%h0, %h1}, %r_w0; cvt.rn.f16x2.e4m3x2 %h2, %h0; mov.b32 {%ha, %hb}, %h2; cvt.f32.f16 %f0, %ha; cvt.f32.f16 %f1, %hb; mul.rn.f32 %f0, %f0, %fs; mul.rn.f32 %f1, %f1, %fs; cvt.rn.bf16x2.f32 %hb0, %f1, %f0;
    cvt.rn.f16x2.e4m3x2 %h2, %h1; mov.b32 {%ha, %hb}, %h2; cvt.f32.f16 %f2, %ha; cvt.f32.f16 %f3, %hb; mul.rn.f32 %f2, %f2, %fs; mul.rn.f32 %f3, %f3, %fs; cvt.rn.bf16x2.f32 %hb1, %f3, %f2;
    mov.b32 {%h0, %h1}, %r_w1; cvt.rn.f16x2.e4m3x2 %h2, %h0; mov.b32 {%ha, %hb}, %h2; cvt.f32.f16 %f4, %ha; cvt.f32.f16 %f5, %hb; mul.rn.f32 %f4, %f4, %fs; mul.rn.f32 %f5, %f5, %fs; cvt.rn.bf16x2.f32 %hb2, %f5, %f4;
    cvt.rn.f16x2.e4m3x2 %h2, %h1; mov.b32 {%ha, %hb}, %h2; cvt.f32.f16 %f6, %ha; cvt.f32.f16 %f7, %hb; mul.rn.f32 %f6, %f6, %fs; mul.rn.f32 %f7, %f7, %fs; cvt.rn.bf16x2.f32 %hb3, %f7, %f6; st.shared.v4.b32 [%rd21 + 2048], {%hb0, %hb1, %hb2, %hb3};
    add.u64 %rd18, %rd18, %rd_ws16; add.u64 %rd19, %rd19, %rd_ss16;
    ld.global.nc.v2.u32 {%r_w0, %r_w1}, [%rd18]; ld.global.nc.u8 %r_sc, [%rd19]; setp.eq.u32 %p_z, %r_sc, 0; shl.b32 %r_tmp0, %r_sc, 23; selp.u32 %r_tmp0, 0x00400000, %r_tmp0, %p_z; mov.b32 %fs, %r_tmp0;
    mov.b32 {%h0, %h1}, %r_w0; cvt.rn.f16x2.e4m3x2 %h2, %h0; mov.b32 {%ha, %hb}, %h2; cvt.f32.f16 %f0, %ha; cvt.f32.f16 %f1, %hb; mul.rn.f32 %f0, %f0, %fs; mul.rn.f32 %f1, %f1, %fs; cvt.rn.bf16x2.f32 %hb0, %f1, %f0;
    cvt.rn.f16x2.e4m3x2 %h2, %h1; mov.b32 {%ha, %hb}, %h2; cvt.f32.f16 %f2, %ha; cvt.f32.f16 %f3, %hb; mul.rn.f32 %f2, %f2, %fs; mul.rn.f32 %f3, %f3, %fs; cvt.rn.bf16x2.f32 %hb1, %f3, %f2;
    mov.b32 {%h0, %h1}, %r_w1; cvt.rn.f16x2.e4m3x2 %h2, %h0; mov.b32 {%ha, %hb}, %h2; cvt.f32.f16 %f4, %ha; cvt.f32.f16 %f5, %hb; mul.rn.f32 %f4, %f4, %fs; mul.rn.f32 %f5, %f5, %fs; cvt.rn.bf16x2.f32 %hb2, %f5, %f4;
    cvt.rn.f16x2.e4m3x2 %h2, %h1; mov.b32 {%ha, %hb}, %h2; cvt.f32.f16 %f6, %ha; cvt.f32.f16 %f7, %hb; mul.rn.f32 %f6, %f6, %fs; mul.rn.f32 %f7, %f7, %fs; cvt.rn.bf16x2.f32 %hb3, %f7, %f6; st.shared.v4.b32 [%rd21 + 4096], {%hb0, %hb1, %hb2, %hb3};
    add.u64 %rd18, %rd18, %rd_ws16; add.u64 %rd19, %rd19, %rd_ss16;
    ld.global.nc.v2.u32 {%r_w0, %r_w1}, [%rd18]; ld.global.nc.u8 %r_sc, [%rd19]; setp.eq.u32 %p_z, %r_sc, 0; shl.b32 %r_tmp0, %r_sc, 23; selp.u32 %r_tmp0, 0x00400000, %r_tmp0, %p_z; mov.b32 %fs, %r_tmp0;
    mov.b32 {%h0, %h1}, %r_w0; cvt.rn.f16x2.e4m3x2 %h2, %h0; mov.b32 {%ha, %hb}, %h2; cvt.f32.f16 %f0, %ha; cvt.f32.f16 %f1, %hb; mul.rn.f32 %f0, %f0, %fs; mul.rn.f32 %f1, %f1, %fs; cvt.rn.bf16x2.f32 %hb0, %f1, %f0;
    cvt.rn.f16x2.e4m3x2 %h2, %h1; mov.b32 {%ha, %hb}, %h2; cvt.f32.f16 %f2, %ha; cvt.f32.f16 %f3, %hb; mul.rn.f32 %f2, %f2, %fs; mul.rn.f32 %f3, %f3, %fs; cvt.rn.bf16x2.f32 %hb1, %f3, %f2;
    mov.b32 {%h0, %h1}, %r_w1; cvt.rn.f16x2.e4m3x2 %h2, %h0; mov.b32 {%ha, %hb}, %h2; cvt.f32.f16 %f4, %ha; cvt.f32.f16 %f5, %hb; mul.rn.f32 %f4, %f4, %fs; mul.rn.f32 %f5, %f5, %fs; cvt.rn.bf16x2.f32 %hb2, %f5, %f4;
    cvt.rn.f16x2.e4m3x2 %h2, %h1; mov.b32 {%ha, %hb}, %h2; cvt.f32.f16 %f6, %ha; cvt.f32.f16 %f7, %hb; mul.rn.f32 %f6, %f6, %fs; mul.rn.f32 %f7, %f7, %fs; cvt.rn.bf16x2.f32 %hb3, %f7, %f6; st.shared.v4.b32 [%rd21 + 6144], {%hb0, %hb1, %hb2, %hb3};
L_MXDN_WAIT:
    wgmma.wait_group.sync.aligned 0;
    add.u32 %r28, %r28, 1; setp.lt.u32 %p2, %r28, %r15; @!%p2 bra L_MXDN_ST;
    bar.sync 0; fence.proxy.async.shared::cta; bra L_MXDN_KB;
L_MXDN_ST:
    shl.b32 %r23, %r2, 4; add.u32 %r23, %r23, %r4; add.u32 %r24, %r23, 8;
    setp.lt.u32 %p0, %r23, %r37; setp.lt.u32 %p1, %r24, %r37;
    min.u32 %r23, %r23, %r38; min.u32 %r24, %r24, %r38;
    cvt.u64.u32 %rd12, %r23; shl.b64 %rd12, %rd12, 2; add.u64 %rd13, %rd9, %rd12; ld.shared.u32 %r21, [%rd13]; add.u64 %rd13, %rd10, %rd12; ld.shared.f32 %fwt0, [%rd13];
    cvt.u64.u32 %rd12, %r24; shl.b64 %rd12, %rd12, 2; add.u64 %rd13, %rd9, %rd12; ld.shared.u32 %r22, [%rd13]; add.u64 %rd13, %rd10, %rd12; ld.shared.f32 %fwt1, [%rd13];
    shl.b32 %r26, %r5, 1; add.u32 %r26, %r6, %r26; cvt.u64.u32 %rd14, %r26;
    mul.wide.u32 %rd_o0, %r21, %r11; add.u64 %rd_o0, %rd_o0, %rd14; shl.b64 %rd_o0, %rd_o0, 2; add.u64 %rd_o0, %rd6, %rd_o0;
    mul.wide.u32 %rd_o1, %r22, %r11; add.u64 %rd_o1, %rd_o1, %rd14; shl.b64 %rd_o1, %rd_o1, 2; add.u64 %rd_o1, %rd6, %rd_o1;
    mul.rn.f32 %fa0, %fa0, %fwt0; mul.rn.f32 %fa1, %fa1, %fwt0; @%p0 st.global.v2.f32 [%rd_o0 + 0], {%fa0, %fa1};
    mul.rn.f32 %fa2, %fa2, %fwt1; mul.rn.f32 %fa3, %fa3, %fwt1; @%p1 st.global.v2.f32 [%rd_o1 + 0], {%fa2, %fa3};
    mul.rn.f32 %fa4, %fa4, %fwt0; mul.rn.f32 %fa5, %fa5, %fwt0; @%p0 st.global.v2.f32 [%rd_o0 + 32], {%fa4, %fa5};
    mul.rn.f32 %fa6, %fa6, %fwt1; mul.rn.f32 %fa7, %fa7, %fwt1; @%p1 st.global.v2.f32 [%rd_o1 + 32], {%fa6, %fa7};
    mul.rn.f32 %fa8, %fa8, %fwt0; mul.rn.f32 %fa9, %fa9, %fwt0; @%p0 st.global.v2.f32 [%rd_o0 + 64], {%fa8, %fa9};
    mul.rn.f32 %fa10, %fa10, %fwt1; mul.rn.f32 %fa11, %fa11, %fwt1; @%p1 st.global.v2.f32 [%rd_o1 + 64], {%fa10, %fa11};
    mul.rn.f32 %fa12, %fa12, %fwt0; mul.rn.f32 %fa13, %fa13, %fwt0; @%p0 st.global.v2.f32 [%rd_o0 + 96], {%fa12, %fa13};
    mul.rn.f32 %fa14, %fa14, %fwt1; mul.rn.f32 %fa15, %fa15, %fwt1; @%p1 st.global.v2.f32 [%rd_o1 + 96], {%fa14, %fa15};
    mul.rn.f32 %fa16, %fa16, %fwt0; mul.rn.f32 %fa17, %fa17, %fwt0; @%p0 st.global.v2.f32 [%rd_o0 + 128], {%fa16, %fa17};
    mul.rn.f32 %fa18, %fa18, %fwt1; mul.rn.f32 %fa19, %fa19, %fwt1; @%p1 st.global.v2.f32 [%rd_o1 + 128], {%fa18, %fa19};
    mul.rn.f32 %fa20, %fa20, %fwt0; mul.rn.f32 %fa21, %fa21, %fwt0; @%p0 st.global.v2.f32 [%rd_o0 + 160], {%fa20, %fa21};
    mul.rn.f32 %fa22, %fa22, %fwt1; mul.rn.f32 %fa23, %fa23, %fwt1; @%p1 st.global.v2.f32 [%rd_o1 + 160], {%fa22, %fa23};
    mul.rn.f32 %fa24, %fa24, %fwt0; mul.rn.f32 %fa25, %fa25, %fwt0; @%p0 st.global.v2.f32 [%rd_o0 + 192], {%fa24, %fa25};
    mul.rn.f32 %fa26, %fa26, %fwt1; mul.rn.f32 %fa27, %fa27, %fwt1; @%p1 st.global.v2.f32 [%rd_o1 + 192], {%fa26, %fa27};
    mul.rn.f32 %fa28, %fa28, %fwt0; mul.rn.f32 %fa29, %fa29, %fwt0; @%p0 st.global.v2.f32 [%rd_o0 + 224], {%fa28, %fa29};
    mul.rn.f32 %fa30, %fa30, %fwt1; mul.rn.f32 %fa31, %fa31, %fwt1; @%p1 st.global.v2.f32 [%rd_o1 + 224], {%fa30, %fa31};
L_MXDN_EXIT:
    ret;
}

// 7. q_blocks_i2_sconv_static_par_f32
//    Parallel (C, T/32) causal depthwise ShortConv (k=4) prefill (0-ULP vs i2_sconv_static_f32).
//    Grid: (ceil(C/128), ceil(M/32), 1), Block: (128, 1, 1). Requires non-aliasing p_in != p_out.
.visible .entry q_blocks_i2_sconv_static_par_f32(
    .param .u64 p_in,
    .param .u64 p_state,
    .param .u64 p_w_bf16,
    .param .u64 p_out,
    .param .u32 p_m,
    .param .u32 p_c
) {
    .reg .pred %p<4>;
    .reg .u32 %c, %C, %M, %t0, %t_end, %t, %r0, %r1, %r2;
    .reg .u64 %pin, %pst, %pw, %pout, %c64, %off, %row_b, %pi, %po, %ps0, %ps1, %ps2;
    .reg .f32 %w0, %w1, %w2, %w3, %s0, %s1, %s2, %xt, %y;

    ld.param.u64 %pin, [p_in]; ld.param.u64 %pst, [p_state];
    ld.param.u64 %pw, [p_w_bf16]; ld.param.u64 %pout, [p_out];
    ld.param.u32 %M, [p_m]; ld.param.u32 %C, [p_c];
    mov.u32 %r0, %ctaid.x; shl.b32 %r0, %r0, 7; mov.u32 %r1, %tid.x; add.u32 %c, %r0, %r1;
    setp.ge.u32 %p0, %c, %C; @%p0 bra L_SP_EXIT;
    mov.u32 %t0, %ctaid.y; shl.b32 %t0, %t0, 5;
    setp.ge.u32 %p0, %t0, %M; @%p0 bra L_SP_EXIT;
    add.u32 %t_end, %t0, 32; min.u32 %t_end, %t_end, %M;

    cvt.u64.u32 %c64, %c; shl.b64 %off, %c64, 3; add.u64 %off, %pw, %off;
    ld.global.nc.v2.u32 {%r0, %r1}, [%off];
    shl.b32 %r2, %r0, 16; mov.b32 %w0, %r2;
    and.b32 %r2, %r0, 0xFFFF0000; mov.b32 %w1, %r2;
    shl.b32 %r2, %r1, 16; mov.b32 %w2, %r2;
    and.b32 %r2, %r1, 0xFFFF0000; mov.b32 %w3, %r2;

    cvt.u64.u32 %row_b, %C; shl.b64 %row_b, %row_b, 2;
    shl.b64 %off, %c64, 2;
    setp.eq.u32 %p1, %t0, 0;
    @%p1 bra L_SP_ST;
    sub.u32 %r0, %t0, 3; mul.wide.u32 %ps0, %r0, %C; shl.b64 %ps0, %ps0, 2; add.u64 %ps0, %ps0, %off; add.u64 %ps0, %pin, %ps0;
    add.u64 %ps1, %ps0, %row_b; add.u64 %ps2, %ps1, %row_b;
    bra L_SP_LDS;
L_SP_ST:
    add.u64 %ps0, %pst, %off; add.u64 %ps1, %ps0, %row_b; add.u64 %ps2, %ps1, %row_b;
L_SP_LDS:
    ld.global.f32 %s0, [%ps0]; ld.global.f32 %s1, [%ps1]; ld.global.f32 %s2, [%ps2];
    mul.wide.u32 %pi, %t0, %C; shl.b64 %pi, %pi, 2; add.u64 %pi, %pi, %off;
    add.u64 %po, %pout, %pi; add.u64 %pi, %pin, %pi;
    mov.u32 %t, %t0;
L_SP_LOOP:
    setp.ge.u32 %p2, %t, %t_end; @%p2 bra L_SP_EXIT;
    ld.global.f32 %xt, [%pi];
    mul.rn.f32 %y, %s0, %w0;
    fma.rn.f32 %y, %s1, %w1, %y;
    fma.rn.f32 %y, %s2, %w2, %y;
    fma.rn.f32 %y, %xt, %w3, %y;
    add.rn.f32 %y, %y, %xt;
    mul.rn.f32 %y, %y, 0f3EE4F92E;
    st.global.f32 [%po], %y;
    mov.f32 %s0, %s1; mov.f32 %s1, %s2; mov.f32 %s2, %xt;
    add.u64 %pi, %pi, %row_b; add.u64 %po, %po, %row_b; add.u32 %t, %t, 1;
    bra L_SP_LOOP;
L_SP_EXIT:
    ret;
}

// 8. q_blocks_i2_sconv_dynamic_par_f32
//    Parallel (C, T/32) dynamic causal depthwise ShortConv (k=4) prefill (0-ULP vs i2_sconv_dynamic_f32).
//    Grid: (ceil(C/128), ceil(M/32), 1), Block: (128, 1, 1). Requires non-aliasing p_in != p_out.
.visible .entry q_blocks_i2_sconv_dynamic_par_f32(
    .param .u64 p_in,
    .param .u64 p_dyn,
    .param .u64 p_state,
    .param .u64 p_sw_bf16,
    .param .u64 p_out,
    .param .u32 p_m,
    .param .u32 p_c,
    .param .u32 p_nkv,
    .param .u32 p_hd
) {
    .reg .pred %p<4>;
    .reg .u32 %c, %C, %M, %nkv, %hd, %head, %t0, %t_end, %t, %r0, %r1, %bf;
    .reg .u16 %u16;
    .reg .u64 %pin, %pdyn, %pst, %psw, %pout, %c64, %off, %row_b, %c2_b, %dyn_r, %pi, %po, %pd, %ps0, %ps1, %ps2;
    .reg .f32 %sw0, %sw1, %sw2, %sw3, %dw0, %dw1, %dw2, %dw3, %w0, %w1, %w2, %w3, %s0, %s1, %s2, %xt, %y;

    ld.param.u64 %pin, [p_in]; ld.param.u64 %pdyn, [p_dyn];
    ld.param.u64 %pst, [p_state]; ld.param.u64 %psw, [p_sw_bf16]; ld.param.u64 %pout, [p_out];
    ld.param.u32 %M, [p_m]; ld.param.u32 %C, [p_c]; ld.param.u32 %nkv, [p_nkv]; ld.param.u32 %hd, [p_hd];
    mov.u32 %r0, %ctaid.x; shl.b32 %r0, %r0, 7; mov.u32 %r1, %tid.x; add.u32 %c, %r0, %r1;
    setp.ge.u32 %p0, %c, %C; @%p0 bra L_DP_EXIT;
    mov.u32 %t0, %ctaid.y; shl.b32 %t0, %t0, 5;
    setp.ge.u32 %p0, %t0, %M; @%p0 bra L_DP_EXIT;
    add.u32 %t_end, %t0, 32; min.u32 %t_end, %t_end, %M;
    div.u32 %head, %c, %hd;

    cvt.u64.u32 %c64, %c; cvt.u64.u32 %c2_b, %C; shl.b64 %c2_b, %c2_b, 1;
    shl.b64 %off, %c64, 1; add.u64 %off, %psw, %off;
    ld.global.nc.u16 %u16, [%off]; cvt.u32.u16 %bf, %u16; shl.b32 %bf, %bf, 16; mov.b32 %sw0, %bf; add.u64 %off, %off, %c2_b;
    ld.global.nc.u16 %u16, [%off]; cvt.u32.u16 %bf, %u16; shl.b32 %bf, %bf, 16; mov.b32 %sw1, %bf; add.u64 %off, %off, %c2_b;
    ld.global.nc.u16 %u16, [%off]; cvt.u32.u16 %bf, %u16; shl.b32 %bf, %bf, 16; mov.b32 %sw2, %bf; add.u64 %off, %off, %c2_b;
    ld.global.nc.u16 %u16, [%off]; cvt.u32.u16 %bf, %u16; shl.b32 %bf, %bf, 16; mov.b32 %sw3, %bf;

    cvt.u64.u32 %row_b, %C; shl.b64 %row_b, %row_b, 2;
    cvt.u64.u32 %dyn_r, %nkv; shl.b64 %dyn_r, %dyn_r, 4;
    shl.b64 %off, %c64, 2;
    setp.eq.u32 %p1, %t0, 0;
    @%p1 bra L_DP_ST;
    sub.u32 %r0, %t0, 3; mul.wide.u32 %ps0, %r0, %C; shl.b64 %ps0, %ps0, 2; add.u64 %ps0, %ps0, %off; add.u64 %ps0, %pin, %ps0;
    add.u64 %ps1, %ps0, %row_b; add.u64 %ps2, %ps1, %row_b;
    bra L_DP_LDS;
L_DP_ST:
    add.u64 %ps0, %pst, %off; add.u64 %ps1, %ps0, %row_b; add.u64 %ps2, %ps1, %row_b;
L_DP_LDS:
    ld.global.f32 %s0, [%ps0]; ld.global.f32 %s1, [%ps1]; ld.global.f32 %s2, [%ps2];
    mul.wide.u32 %pi, %t0, %C; shl.b64 %pi, %pi, 2; add.u64 %pi, %pi, %off;
    add.u64 %po, %pout, %pi; add.u64 %pi, %pin, %pi;
    mul.wide.u32 %pd, %t0, %nkv; add.u64 %pd, %pd, 0; shl.b64 %pd, %pd, 4;
    mul.wide.u32 %ps0, %head, 16; add.u64 %pd, %pd, %ps0; add.u64 %pd, %pdyn, %pd;
    mov.u32 %t, %t0;
L_DP_LOOP:
    setp.ge.u32 %p2, %t, %t_end; @%p2 bra L_DP_EXIT;
    ld.global.f32 %xt, [%pi];
    ld.global.nc.v4.f32 {%dw0, %dw1, %dw2, %dw3}, [%pd];
    add.rn.f32 %w0, %sw0, %dw0; add.rn.f32 %w1, %sw1, %dw1;
    add.rn.f32 %w2, %sw2, %dw2; add.rn.f32 %w3, %sw3, %dw3;
    mul.rn.f32 %y, %xt, %w0;
    fma.rn.f32 %y, %s2, %w1, %y;
    fma.rn.f32 %y, %s1, %w2, %y;
    fma.rn.f32 %y, %s0, %w3, %y;
    add.rn.f32 %y, %y, %xt;
    mul.rn.f32 %y, %y, 0f3EAAAAAB;
    st.global.f32 [%po], %y;
    mov.f32 %s0, %s1; mov.f32 %s1, %s2; mov.f32 %s2, %xt;
    add.u64 %pi, %pi, %row_b; add.u64 %po, %po, %row_b; add.u64 %pd, %pd, %dyn_r; add.u32 %t, %t, 1;
    bra L_DP_LOOP;
L_DP_EXIT:
    ret;
}

// 9. q_blocks_i2_sconv_upd_state_f32
//    Updates 3-row ShortConv state [3, C] after a parallel prefill pass of length M >= 1.
.visible .entry q_blocks_i2_sconv_upd_state_f32(
    .param .u64 p_in,
    .param .u64 p_state,
    .param .u32 p_m,
    .param .u32 p_c
) {
    .reg .pred %p<4>;
    .reg .u32 %c, %C, %M, %r0, %r1;
    .reg .u64 %pin, %pst, %c64, %off, %row_b, %ps0, %ps1, %ps2, %pi;
    .reg .f32 %s0, %s1, %s2;

    ld.param.u64 %pin, [p_in]; ld.param.u64 %pst, [p_state];
    ld.param.u32 %M, [p_m]; ld.param.u32 %C, [p_c];
    mov.u32 %r0, %ctaid.x; shl.b32 %r0, %r0, 7; mov.u32 %r1, %tid.x; add.u32 %c, %r0, %r1;
    setp.ge.u32 %p0, %c, %C; @%p0 bra L_US_EXIT;
    setp.eq.u32 %p0, %M, 0; @%p0 bra L_US_EXIT;
    cvt.u64.u32 %c64, %c; shl.b64 %off, %c64, 2;
    cvt.u64.u32 %row_b, %C; shl.b64 %row_b, %row_b, 2;
    add.u64 %ps0, %pst, %off; add.u64 %ps1, %ps0, %row_b; add.u64 %ps2, %ps1, %row_b;
    setp.ge.u32 %p1, %M, 3; @%p1 bra L_US_GE3;
    setp.eq.u32 %p2, %M, 2; @%p2 bra L_US_EQ2;
    // M == 1
    ld.global.f32 %s0, [%ps1]; ld.global.f32 %s1, [%ps2];
    add.u64 %pi, %pin, %off; ld.global.f32 %s2, [%pi];
    bra L_US_ST;
L_US_EQ2:
    ld.global.f32 %s0, [%ps2];
    add.u64 %pi, %pin, %off; ld.global.f32 %s1, [%pi];
    add.u64 %pi, %pi, %row_b; ld.global.f32 %s2, [%pi];
    bra L_US_ST;
L_US_GE3:
    sub.u32 %r0, %M, 3; mul.wide.u32 %pi, %r0, %C; shl.b64 %pi, %pi, 2; add.u64 %pi, %pi, %off; add.u64 %pi, %pin, %pi;
    ld.global.f32 %s0, [%pi]; add.u64 %pi, %pi, %row_b;
    ld.global.f32 %s1, [%pi]; add.u64 %pi, %pi, %row_b;
    ld.global.f32 %s2, [%pi];
L_US_ST:
    st.global.f32 [%ps0], %s0; st.global.f32 [%ps1], %s1; st.global.f32 [%ps2], %s2;
L_US_EXIT:
    ret;
}
"#;
