//! Hopper (SM90a) 4-stage `cp.async` pipelined `b32` FP8 WGMMA MoE decode kernels
//! (`q4_wgmma_fp8_moe_gu_split_b32_4s` and `q4_wgmma_fp8_moe_down_b32_4s`).
//!
//! Pure ASCII PTX 8.4 / `sm_90a`, 0-ULP row-independent across batch size `M = 1..64`
//! and row permutation. Keeps `ptx_hopper_wgmma.rs` and `ptx_hopper_w8a8_fine.rs`
//! byte-identical so existing evidence hashes remain valid.

pub const COCOON_NV_HOPPER_B32_DECODE_PTX: &str = r#"
.version 8.4
.target sm_90a
.address_size 64

.extern .shared .align 1024 .b8 s_dyn[];

// ============================================================================
// 1. q4_wgmma_fp8_moe_gu_split_b32_4s
//    4-stage dynamic-SMEM (64 KiB) BN=64 Hopper WGMMA FP8 MoE Gate/Up decode
//    with fine block-32 dynamic activation scaling (4 sub-blocks per K=128).
//    Double-buffered s_xs[2][4][64] (2 KiB) hides x_scale loads behind WGMMA.
//    Grid: (2 * I/64, active_experts, 1), Block: 128, DynSMEM: 65536.
//    Requires H == 2048 (bk == 16, 64 b32 scales/token).
// ============================================================================
.visible .entry q4_wgmma_fp8_moe_gu_split_b32_4s(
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
    .param .u32 p_max_m
)
{
    .shared .align 16 .f32 s_xs[512];
    .shared .align 16 .f32 s_ws[16];
    .shared .align 16 .u32 s_tok[64];

    .reg .pred %p<16>, %px<4>;
    .reg .u32  %r<45>;
    .reg .u64  %rd<28>, %rd_wstep<4>, %rd_x0, %rd_x1, %rd_x2, %rd_x3, %rd_xsp, %rd_kbb;
    .reg .u64  %rd_da0, %rd_db0, %rd_da, %rd_db, %rd_ta, %rd_tb, %rd_xsr, %rd_sxs_cur;
    .reg .u64  %rd_sw0, %rd_sx0, %rd_sxs0, %rd_stok, %rd_dw, %rd_ds, %rd_pb;
    .reg .f32  %fa<32>, %ft<32>, %fx<8>, %fw<4>, %fws;

    ld.param.u64 %rd0, [p_xq];
    ld.param.u64 %rd1, [p_xs];
    ld.param.u64 %rd2, [p_slab];
    ld.param.u64 %rd3, [p_pairs];
    ld.param.u64 %rd4, [p_cnt];
    ld.param.u64 %rd6, [p_stride];
    ld.param.u32 %r10, [p_H];
    ld.param.u32 %r11, [p_I];
    ld.param.u32 %r12, [p_max_m];

    griddepcontrol.wait;
    mov.u32 %r30, %ctaid.y;
    add.u32 %r31, %r30, 256;
    cvt.u64.u32 %rd7, %r31; shl.b64 %rd7, %rd7, 2; add.u64 %rd7, %rd4, %rd7;
    ld.global.u32 %r32, [%rd7];
    setp.ge.u32 %p0, %r32, 256;
    @%p0 bra L_B32GU_EXIT;

    cvt.u64.u32 %rd7, %r32; shl.b64 %rd7, %rd7, 2; add.u64 %rd7, %rd4, %rd7;
    ld.global.u32 %r33, [%rd7];
    setp.eq.u32 %p0, %r33, 0;
    @%p0 bra L_B32GU_EXIT;

    // Select Gate (ctaid.x < I/64) vs Up (ctaid.x >= I/64)
    mov.u32 %r34, %ctaid.x;
    shr.u32 %r35, %r11, 6;
    setp.ge.u32 %p12, %r34, %r35;
    sub.u32 %r42, %r34, %r35;
    selp.u32 %r5, %r42, %r34, %p12;
    shl.b32 %r5, %r5, 6;

    ld.param.u64 %rd14, [p_out_g];
    ld.param.u64 %rd15, [p_out_u];
    selp.u64 %rd5, %rd15, %rd14, %p12;

    ld.param.u32 %r34, [p_off_gw]; ld.param.u32 %r42, [p_off_uw]; selp.u32 %r34, %r42, %r34, %p12;
    ld.param.u32 %r35, [p_off_gs]; ld.param.u32 %r42, [p_off_us]; selp.u32 %r35, %r42, %r35, %p12;

    mov.u32 %r0, %tid.x;
    shr.u32 %r1, %r0, 5;
    and.b32 %r2, %r0, 31;
    shr.u32 %r3, %r2, 2;
    and.b32 %r4, %r2, 3;
    shl.b32 %r9, %r1, 4; add.u32 %r9, %r9, %r3; add.u32 %r9, %r5, %r9;
    shl.b32 %r14, %r4, 1;

    cvt.u64.u32 %rd7, %r32; mul.lo.u64 %rd7, %rd7, %rd6; add.u64 %rd7, %rd2, %rd7;
    cvt.u64.u32 %rd8, %r34; add.u64 %rd_dw, %rd7, %rd8;
    cvt.u64.u32 %rd8, %r35; add.u64 %rd_ds, %rd7, %rd8;

    and.b32 %r16, %r0, 7;
    shr.u32 %r6, %r0, 3;
    and.b32 %r17, %r6, 7; xor.b32 %r17, %r16, %r17;
    shl.b32 %r18, %r6, 7; shl.b32 %r17, %r17, 4; add.u32 %r18, %r18, %r17;
    shl.b32 %r17, %r16, 4; cvt.u64.u32 %rd9, %r17;

    add.u32 %r19, %r5, %r6;
    mul.wide.u32 %rd8, %r19, %r10; add.u64 %rd8, %rd8, %rd9; add.u64 %rd_dw, %rd_dw, %rd8;
    cvt.u64.u32 %rd_wstep1, %r10; shl.b64 %rd_wstep1, %rd_wstep1, 4;
    shl.b64 %rd_wstep2, %rd_wstep1, 1;
    add.u64 %rd_wstep3, %rd_wstep2, %rd_wstep1;

    shr.u32 %r15, %r10, 7;              // bk = H / 128
    shl.b32 %r43, %r15, 2;              // b32 scales per token = 4 * bk
    shr.u32 %r34, %r5, 7;
    mul.wide.u32 %rd8, %r34, %r15; shl.b64 %rd8, %rd8, 2; add.u64 %rd_ds, %rd_ds, %rd8;

    mul.wide.u32 %rd8, %r32, %r12; shl.b64 %rd8, %rd8, 2;
    add.u64 %rd_pb, %rd3, %rd8;

    mov.u64 %rd8, s_dyn; cvt.u64.u32 %rd10, %r18;
    add.u64 %rd_sw0, %rd8, %rd10;
    add.u64 %rd_sx0, %rd_sw0, 32768;
    and.b64 %rd_da0, %rd8, 0x3FFFF; shr.b64 %rd_da0, %rd_da0, 4; or.b64 %rd_da0, %rd_da0, 0x4000004000010000;
    add.u64 %rd_db0, %rd_da0, 2048;
    mov.u64 %rd_sxs0, s_xs;
    mov.u64 %rd_stok, s_tok;

    mov.u32 %r36, %ctaid.z; shl.b32 %r36, %r36, 6;
    mov.u32 %r41, %nctaid.z; shl.b32 %r41, %r41, 6;
L_B32GU_TB:
    setp.ge.u32 %p0, %r36, %r33;
    @%p0 bra L_B32GU_EXIT;
    sub.u32 %r37, %r33, %r36; min.u32 %r37, %r37, 64;
    sub.u32 %r38, %r37, 1;

    setp.lt.u32 %p1, %r0, 64;
    @!%p1 bra L_B32GU_PT_DONE;
    min.u32 %r25, %r0, %r38; add.u32 %r25, %r36, %r25;
    cvt.u64.u32 %rd14, %r25; shl.b64 %rd14, %rd14, 2;
    add.u64 %rd15, %rd_pb, %rd14; ld.global.u32 %r26, [%rd15];
    cvt.u64.u32 %rd14, %r0; shl.b64 %rd14, %rd14, 2;
    add.u64 %rd15, %rd_stok, %rd14; st.shared.u32 [%rd15], %r26;
L_B32GU_PT_DONE:
    bar.sync 0;
    setp.lt.u32 %px0, %r6, %r37;
    add.u32 %r21, %r6, 16; setp.lt.u32 %px1, %r21, %r37;
    add.u32 %r21, %r6, 32; setp.lt.u32 %px2, %r21, %r37;
    add.u32 %r21, %r6, 48; setp.lt.u32 %px3, %r21, %r37;

    cvt.u64.u32 %rd14, %r6; shl.b64 %rd14, %rd14, 2; add.u64 %rd14, %rd_stok, %rd14;
    ld.shared.u32 %r21, [%rd14 +   0]; shr.u32 %r21, %r21, 3; mul.wide.u32 %rd_x0, %r21, %r10; add.u64 %rd_x0, %rd_x0, %rd9; add.u64 %rd_x0, %rd0, %rd_x0;
    ld.shared.u32 %r21, [%rd14 +  64]; shr.u32 %r21, %r21, 3; mul.wide.u32 %rd_x1, %r21, %r10; add.u64 %rd_x1, %rd_x1, %rd9; add.u64 %rd_x1, %rd0, %rd_x1;
    ld.shared.u32 %r21, [%rd14 + 128]; shr.u32 %r21, %r21, 3; mul.wide.u32 %rd_x2, %r21, %r10; add.u64 %rd_x2, %rd_x2, %rd9; add.u64 %rd_x2, %rd0, %rd_x2;
    ld.shared.u32 %r21, [%rd14 + 192]; shr.u32 %r21, %r21, 3; mul.wide.u32 %rd_x3, %r21, %r10; add.u64 %rd_x3, %rd_x3, %rd9; add.u64 %rd_x3, %rd0, %rd_x3;

    setp.lt.u32 %p11, %r0, %r37;
    mov.u64 %rd_xsp, %rd1;
    @!%p11 bra L_B32GU_XSP_DONE;
    cvt.u64.u32 %rd14, %r0; shl.b64 %rd14, %rd14, 2; add.u64 %rd14, %rd_stok, %rd14;
    ld.shared.u32 %r21, [%rd14]; shr.u32 %r21, %r21, 3;
    mul.wide.u32 %rd_xsp, %r21, %r43; shl.b64 %rd_xsp, %rd_xsp, 2; add.u64 %rd_xsp, %rd1, %rd_xsp;
L_B32GU_XSP_DONE:

    mov.f32 %fa0, 0.0; mov.f32 %fa1, 0.0; mov.f32 %fa2, 0.0; mov.f32 %fa3, 0.0;
    mov.f32 %fa4, 0.0; mov.f32 %fa5, 0.0; mov.f32 %fa6, 0.0; mov.f32 %fa7, 0.0;
    mov.f32 %fa8, 0.0; mov.f32 %fa9, 0.0; mov.f32 %fa10, 0.0; mov.f32 %fa11, 0.0;
    mov.f32 %fa12, 0.0; mov.f32 %fa13, 0.0; mov.f32 %fa14, 0.0; mov.f32 %fa15, 0.0;
    mov.f32 %fa16, 0.0; mov.f32 %fa17, 0.0; mov.f32 %fa18, 0.0; mov.f32 %fa19, 0.0;
    mov.f32 %fa20, 0.0; mov.f32 %fa21, 0.0; mov.f32 %fa22, 0.0; mov.f32 %fa23, 0.0;
    mov.f32 %fa24, 0.0; mov.f32 %fa25, 0.0; mov.f32 %fa26, 0.0; mov.f32 %fa27, 0.0;
    mov.f32 %fa28, 0.0; mov.f32 %fa29, 0.0; mov.f32 %fa30, 0.0; mov.f32 %fa31, 0.0;

    mov.u64 %rd25, %rd_dw;
    // Preload ALL 16 w_scale (threads 0..3 -> s_ws[16])
    setp.lt.u32 %p7, %r0, 4;
    @!%p7 bra L_B32GU_WS_DONE;
    cvt.u64.u32 %rd14, %r0; shl.b64 %rd14, %rd14, 4;
    add.u64 %rd15, %rd_ds, %rd14;
    ld.global.nc.v4.f32 {%fw0, %fw1, %fw2, %fw3}, [%rd15];
    mov.u64 %rd15, s_ws; add.u64 %rd15, %rd15, %rd14;
    st.shared.v4.f32 [%rd15], {%fw0, %fw1, %fw2, %fw3};
L_B32GU_WS_DONE:
    // Preload kb=0 x_scale (4 b32 sub-blocks per active token)
    @%p11 ld.global.v4.f32 {%fx0, %fx1, %fx2, %fx3}, [%rd_xsp];

    // Issue 3 stages of W + X into 4-stage ring
    cp.async.cg.shared.global [%rd_sw0 +    0], [%rd25], 16;
    add.u64 %rd20, %rd25, %rd_wstep1; cp.async.cg.shared.global [%rd_sw0 + 2048], [%rd20], 16;
    add.u64 %rd20, %rd25, %rd_wstep2; cp.async.cg.shared.global [%rd_sw0 + 4096], [%rd20], 16;
    add.u64 %rd20, %rd25, %rd_wstep3; cp.async.cg.shared.global [%rd_sw0 + 6144], [%rd20], 16;
    setp.eq.u32 %p12, %r37, 64;
    @!%p12 bra L_B32GU_PX0_G;
    cp.async.cg.shared.global [%rd_sx0 +    0], [%rd_x0], 16;
    cp.async.cg.shared.global [%rd_sx0 + 2048], [%rd_x1], 16;
    cp.async.cg.shared.global [%rd_sx0 + 4096], [%rd_x2], 16;
    cp.async.cg.shared.global [%rd_sx0 + 6144], [%rd_x3], 16;
    bra L_B32GU_PX0_E;
L_B32GU_PX0_G:
    @%px0 cp.async.cg.shared.global [%rd_sx0 +    0], [%rd_x0], 16;
    setp.le.u32 %p12, %r37, 16; @%p12 bra L_B32GU_PX0_E;
    @%px1 cp.async.cg.shared.global [%rd_sx0 + 2048], [%rd_x1], 16;
    setp.le.u32 %p12, %r37, 32; @%p12 bra L_B32GU_PX0_E;
    @%px2 cp.async.cg.shared.global [%rd_sx0 + 4096], [%rd_x2], 16;
    setp.le.u32 %p12, %r37, 48; @%p12 bra L_B32GU_PX0_E;
    @%px3 cp.async.cg.shared.global [%rd_sx0 + 6144], [%rd_x3], 16;
L_B32GU_PX0_E:
    cp.async.commit_group;

    add.u64 %rd21, %rd_sw0, 8192;
    add.u64 %rd24, %rd25, 128;
    cp.async.cg.shared.global [%rd21 +    0], [%rd24], 16;
    add.u64 %rd20, %rd24, %rd_wstep1; cp.async.cg.shared.global [%rd21 + 2048], [%rd20], 16;
    add.u64 %rd20, %rd24, %rd_wstep2; cp.async.cg.shared.global [%rd21 + 4096], [%rd20], 16;
    add.u64 %rd20, %rd24, %rd_wstep3; cp.async.cg.shared.global [%rd21 + 6144], [%rd20], 16;
    add.u64 %rd22, %rd_sx0, 8192;
    setp.eq.u32 %p12, %r37, 64;
    @!%p12 bra L_B32GU_PX1_G;
    add.u64 %rd20, %rd_x0, 128; cp.async.cg.shared.global [%rd22 +    0], [%rd20], 16;
    add.u64 %rd20, %rd_x1, 128; cp.async.cg.shared.global [%rd22 + 2048], [%rd20], 16;
    add.u64 %rd20, %rd_x2, 128; cp.async.cg.shared.global [%rd22 + 4096], [%rd20], 16;
    add.u64 %rd20, %rd_x3, 128; cp.async.cg.shared.global [%rd22 + 6144], [%rd20], 16;
    bra L_B32GU_PX1_E;
L_B32GU_PX1_G:
    @%px0 add.u64 %rd20, %rd_x0, 128; @%px0 cp.async.cg.shared.global [%rd22 +    0], [%rd20], 16;
    setp.le.u32 %p12, %r37, 16; @%p12 bra L_B32GU_PX1_E;
    @%px1 add.u64 %rd20, %rd_x1, 128; @%px1 cp.async.cg.shared.global [%rd22 + 2048], [%rd20], 16;
    setp.le.u32 %p12, %r37, 32; @%p12 bra L_B32GU_PX1_E;
    @%px2 add.u64 %rd20, %rd_x2, 128; @%px2 cp.async.cg.shared.global [%rd22 + 4096], [%rd20], 16;
    setp.le.u32 %p12, %r37, 48; @%p12 bra L_B32GU_PX1_E;
    @%px3 add.u64 %rd20, %rd_x3, 128; @%px3 cp.async.cg.shared.global [%rd22 + 6144], [%rd20], 16;
L_B32GU_PX1_E:
    cp.async.commit_group;

    add.u64 %rd21, %rd_sw0, 16384;
    add.u64 %rd24, %rd25, 256;
    cp.async.cg.shared.global [%rd21 +    0], [%rd24], 16;
    add.u64 %rd20, %rd24, %rd_wstep1; cp.async.cg.shared.global [%rd21 + 2048], [%rd20], 16;
    add.u64 %rd20, %rd24, %rd_wstep2; cp.async.cg.shared.global [%rd21 + 4096], [%rd20], 16;
    add.u64 %rd20, %rd24, %rd_wstep3; cp.async.cg.shared.global [%rd21 + 6144], [%rd20], 16;
    add.u64 %rd22, %rd_sx0, 16384;
    setp.eq.u32 %p12, %r37, 64;
    @!%p12 bra L_B32GU_PX2_G;
    add.u64 %rd20, %rd_x0, 256; cp.async.cg.shared.global [%rd22 +    0], [%rd20], 16;
    add.u64 %rd20, %rd_x1, 256; cp.async.cg.shared.global [%rd22 + 2048], [%rd20], 16;
    add.u64 %rd20, %rd_x2, 256; cp.async.cg.shared.global [%rd22 + 4096], [%rd20], 16;
    add.u64 %rd20, %rd_x3, 256; cp.async.cg.shared.global [%rd22 + 6144], [%rd20], 16;
    bra L_B32GU_PX2_E;
L_B32GU_PX2_G:
    @%px0 add.u64 %rd20, %rd_x0, 256; @%px0 cp.async.cg.shared.global [%rd22 +    0], [%rd20], 16;
    setp.le.u32 %p12, %r37, 16; @%p12 bra L_B32GU_PX2_E;
    @%px1 add.u64 %rd20, %rd_x1, 256; @%px1 cp.async.cg.shared.global [%rd22 + 2048], [%rd20], 16;
    setp.le.u32 %p12, %r37, 32; @%p12 bra L_B32GU_PX2_E;
    @%px2 add.u64 %rd20, %rd_x2, 256; @%px2 cp.async.cg.shared.global [%rd22 + 4096], [%rd20], 16;
    setp.le.u32 %p12, %r37, 48; @%p12 bra L_B32GU_PX2_E;
    @%px3 add.u64 %rd20, %rd_x3, 256; @%px3 cp.async.cg.shared.global [%rd22 + 6144], [%rd20], 16;
L_B32GU_PX2_E:
    cp.async.commit_group;

    // Store kb=0 x_scale into s_xs[0][0..3][tid] while cp.async runs
    cvt.u64.u32 %rd10, %r0; shl.b64 %rd10, %rd10, 2; add.u64 %rd10, %rd_sxs0, %rd10;
    @%p11 st.shared.f32 [%rd10 +   0], %fx0;
    @%p11 st.shared.f32 [%rd10 + 256], %fx1;
    @%p11 st.shared.f32 [%rd10 + 512], %fx2;
    @%p11 st.shared.f32 [%rd10 + 768], %fx3;

    mov.u32 %r20, 0;
L_B32GU_KB:
    sub.u32 %r22, %r15, %r20;
    setp.ge.u32 %p7, %r22, 3; @%p7 bra L_B32GU_WG2;
    setp.eq.u32 %p7, %r22, 2; @%p7 bra L_B32GU_WG1;
    cp.async.wait_group 0;
    bra L_B32GU_WG_DONE;
L_B32GU_WG2:
    cp.async.wait_group 2;
    bra L_B32GU_WG_DONE;
L_B32GU_WG1:
    cp.async.wait_group 1;
L_B32GU_WG_DONE:
    bar.sync 0;
    fence.proxy.async.shared::cta;

    and.b32 %r29, %r20, 3;
    cvt.u64.u32 %rd14, %r29; shl.b64 %rd15, %rd14, 9;
    add.u64 %rd_da, %rd_da0, %rd15;
    add.u64 %rd_db, %rd_db0, %rd15;

    mov.u64 %rd15, s_ws; cvt.u64.u32 %rd14, %r20; shl.b64 %rd14, %rd14, 2; add.u64 %rd15, %rd15, %rd14;
    ld.shared.f32 %fws, [%rd15];

    and.b32 %r29, %r20, 1;
    cvt.u64.u32 %rd14, %r29; shl.b64 %rd14, %rd14, 10;
    add.u64 %rd_sxs_cur, %rd_sxs0, %rd14;
    cvt.u64.u32 %rd14, %r14; shl.b64 %rd14, %rd14, 2;
    add.u64 %rd_sxs_cur, %rd_sxs_cur, %rd14;

    mov.u32 %r39, 0;
L_B32GU_SB:
    cvt.u64.u32 %rd14, %r39; shl.b64 %rd15, %rd14, 1;
    add.u64 %rd_ta, %rd_da, %rd15;
    add.u64 %rd_tb, %rd_db, %rd15;
    shl.b64 %rd15, %rd14, 8;
    add.u64 %rd_xsr, %rd_sxs_cur, %rd15;

    setp.le.u32 %p10, %r37, 8;  @%p10 bra L_B32GU_ISS_N8;
    setp.le.u32 %p10, %r37, 16; @%p10 bra L_B32GU_ISS_N16;
    setp.le.u32 %p10, %r37, 32; @%p10 bra L_B32GU_ISS_N32;
    wgmma.fence.sync.aligned;
    wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 {%ft0,%ft1,%ft2,%ft3,%ft4,%ft5,%ft6,%ft7,%ft8,%ft9,%ft10,%ft11,%ft12,%ft13,%ft14,%ft15,%ft16,%ft17,%ft18,%ft19,%ft20,%ft21,%ft22,%ft23,%ft24,%ft25,%ft26,%ft27,%ft28,%ft29,%ft30,%ft31}, %rd_ta, %rd_tb, 0, 1, 1;
    wgmma.commit_group.sync.aligned;
    bra L_B32GU_ISS_END;
L_B32GU_ISS_N32:
    wgmma.fence.sync.aligned;
    wgmma.mma_async.sync.aligned.m64n32k32.f32.e4m3.e4m3 {%ft0,%ft1,%ft2,%ft3,%ft4,%ft5,%ft6,%ft7,%ft8,%ft9,%ft10,%ft11,%ft12,%ft13,%ft14,%ft15}, %rd_ta, %rd_tb, 0, 1, 1;
    wgmma.commit_group.sync.aligned;
    bra L_B32GU_ISS_END;
L_B32GU_ISS_N16:
    wgmma.fence.sync.aligned;
    wgmma.mma_async.sync.aligned.m64n16k32.f32.e4m3.e4m3 {%ft0,%ft1,%ft2,%ft3,%ft4,%ft5,%ft6,%ft7}, %rd_ta, %rd_tb, 0, 1, 1;
    wgmma.commit_group.sync.aligned;
    bra L_B32GU_ISS_END;
L_B32GU_ISS_N8:
    wgmma.fence.sync.aligned;
    wgmma.mma_async.sync.aligned.m64n8k32.f32.e4m3.e4m3 {%ft0,%ft1,%ft2,%ft3}, %rd_ta, %rd_tb, 0, 1, 1;
    wgmma.commit_group.sync.aligned;
L_B32GU_ISS_END:

    setp.eq.u32 %p8, %r39, 0;
    @!%p8 bra L_B32GU_PF_SKIP;

    // On sb == 0: overlap W/X[kb+3] cp.async AND next-kb x_scale preload into opposite s_xs buffer
    add.u32 %r21, %r20, 3;
    setp.lt.u32 %p7, %r21, %r15;
    @!%p7 bra L_B32GU_PFXS;
    and.b32 %r24, %r21, 3; cvt.u64.u32 %rd14, %r24; shl.b64 %rd15, %rd14, 13;
    add.u64 %rd21, %rd_sw0, %rd15; add.u64 %rd22, %rd_sx0, %rd15;
    cvt.u64.u32 %rd_kbb, %r21; shl.b64 %rd_kbb, %rd_kbb, 7; add.u64 %rd24, %rd25, %rd_kbb;
    cp.async.cg.shared.global [%rd21 +    0], [%rd24], 16;
    add.u64 %rd20, %rd24, %rd_wstep1; cp.async.cg.shared.global [%rd21 + 2048], [%rd20], 16;
    add.u64 %rd20, %rd24, %rd_wstep2; cp.async.cg.shared.global [%rd21 + 4096], [%rd20], 16;
    add.u64 %rd20, %rd24, %rd_wstep3; cp.async.cg.shared.global [%rd21 + 6144], [%rd20], 16;
    setp.eq.u32 %p12, %r37, 64;
    @!%p12 bra L_B32GU_PFX_G;
    add.u64 %rd20, %rd_x0, %rd_kbb; cp.async.cg.shared.global [%rd22 +    0], [%rd20], 16;
    add.u64 %rd20, %rd_x1, %rd_kbb; cp.async.cg.shared.global [%rd22 + 2048], [%rd20], 16;
    add.u64 %rd20, %rd_x2, %rd_kbb; cp.async.cg.shared.global [%rd22 + 4096], [%rd20], 16;
    add.u64 %rd20, %rd_x3, %rd_kbb; cp.async.cg.shared.global [%rd22 + 6144], [%rd20], 16;
    bra L_B32GU_PFX_E;
L_B32GU_PFX_G:
    @%px0 add.u64 %rd20, %rd_x0, %rd_kbb; @%px0 cp.async.cg.shared.global [%rd22 +    0], [%rd20], 16;
    setp.le.u32 %p12, %r37, 16; @%p12 bra L_B32GU_PFX_E;
    @%px1 add.u64 %rd20, %rd_x1, %rd_kbb; @%px1 cp.async.cg.shared.global [%rd22 + 2048], [%rd20], 16;
    setp.le.u32 %p12, %r37, 32; @%p12 bra L_B32GU_PFX_E;
    @%px2 add.u64 %rd20, %rd_x2, %rd_kbb; @%px2 cp.async.cg.shared.global [%rd22 + 4096], [%rd20], 16;
    setp.le.u32 %p12, %r37, 48; @%p12 bra L_B32GU_PFX_E;
    @%px3 add.u64 %rd20, %rd_x3, %rd_kbb; @%px3 cp.async.cg.shared.global [%rd22 + 6144], [%rd20], 16;
L_B32GU_PFX_E:
    cp.async.commit_group;

L_B32GU_PFXS:
    add.u32 %r21, %r20, 1;
    setp.lt.u32 %p7, %r21, %r15;
    @!%p7 bra L_B32GU_PF_SKIP;
    cvt.u64.u32 %rd14, %r21; shl.b64 %rd14, %rd14, 4; add.u64 %rd15, %rd_xsp, %rd14;
    @%p11 ld.global.v4.f32 {%fx4, %fx5, %fx6, %fx7}, [%rd15];
    and.b32 %r24, %r21, 1; cvt.u64.u32 %rd14, %r24; shl.b64 %rd14, %rd14, 10;
    add.u64 %rd14, %rd_sxs0, %rd14;
    cvt.u64.u32 %rd15, %r0; shl.b64 %rd15, %rd15, 2; add.u64 %rd14, %rd14, %rd15;
    @%p11 st.shared.f32 [%rd14 +   0], %fx4;
    @%p11 st.shared.f32 [%rd14 + 256], %fx5;
    @%p11 st.shared.f32 [%rd14 + 512], %fx6;
    @%p11 st.shared.f32 [%rd14 + 768], %fx7;

L_B32GU_PF_SKIP:
    wgmma.wait_group.sync.aligned 0;
    setp.le.u32 %p10, %r37, 8;  @%p10 bra L_B32GU_ACC_N8;
    setp.le.u32 %p10, %r37, 16; @%p10 bra L_B32GU_ACC_N16;
    setp.le.u32 %p10, %r37, 32; @%p10 bra L_B32GU_ACC_N32;
    ld.shared.f32 %fx0, [%rd_xsr +   0]; ld.shared.f32 %fx1, [%rd_xsr +   4];
    mul.rn.f32 %fx0, %fx0, %fws; mul.rn.f32 %fx1, %fx1, %fws;
    fma.rn.f32 %fa0, %ft0, %fx0, %fa0; fma.rn.f32 %fa1, %ft1, %fx1, %fa1; fma.rn.f32 %fa2, %ft2, %fx0, %fa2; fma.rn.f32 %fa3, %ft3, %fx1, %fa3;
    ld.shared.f32 %fx0, [%rd_xsr +  32]; ld.shared.f32 %fx1, [%rd_xsr +  36];
    mul.rn.f32 %fx0, %fx0, %fws; mul.rn.f32 %fx1, %fx1, %fws;
    fma.rn.f32 %fa4, %ft4, %fx0, %fa4; fma.rn.f32 %fa5, %ft5, %fx1, %fa5; fma.rn.f32 %fa6, %ft6, %fx0, %fa6; fma.rn.f32 %fa7, %ft7, %fx1, %fa7;
    ld.shared.f32 %fx0, [%rd_xsr +  64]; ld.shared.f32 %fx1, [%rd_xsr +  68];
    mul.rn.f32 %fx0, %fx0, %fws; mul.rn.f32 %fx1, %fx1, %fws;
    fma.rn.f32 %fa8, %ft8, %fx0, %fa8; fma.rn.f32 %fa9, %ft9, %fx1, %fa9; fma.rn.f32 %fa10, %ft10, %fx0, %fa10; fma.rn.f32 %fa11, %ft11, %fx1, %fa11;
    ld.shared.f32 %fx0, [%rd_xsr +  96]; ld.shared.f32 %fx1, [%rd_xsr + 100];
    mul.rn.f32 %fx0, %fx0, %fws; mul.rn.f32 %fx1, %fx1, %fws;
    fma.rn.f32 %fa12, %ft12, %fx0, %fa12; fma.rn.f32 %fa13, %ft13, %fx1, %fa13; fma.rn.f32 %fa14, %ft14, %fx0, %fa14; fma.rn.f32 %fa15, %ft15, %fx1, %fa15;
    ld.shared.f32 %fx0, [%rd_xsr + 128]; ld.shared.f32 %fx1, [%rd_xsr + 132];
    mul.rn.f32 %fx0, %fx0, %fws; mul.rn.f32 %fx1, %fx1, %fws;
    fma.rn.f32 %fa16, %ft16, %fx0, %fa16; fma.rn.f32 %fa17, %ft17, %fx1, %fa17; fma.rn.f32 %fa18, %ft18, %fx0, %fa18; fma.rn.f32 %fa19, %ft19, %fx1, %fa19;
    ld.shared.f32 %fx0, [%rd_xsr + 160]; ld.shared.f32 %fx1, [%rd_xsr + 164];
    mul.rn.f32 %fx0, %fx0, %fws; mul.rn.f32 %fx1, %fx1, %fws;
    fma.rn.f32 %fa20, %ft20, %fx0, %fa20; fma.rn.f32 %fa21, %ft21, %fx1, %fa21; fma.rn.f32 %fa22, %ft22, %fx0, %fa22; fma.rn.f32 %fa23, %ft23, %fx1, %fa23;
    ld.shared.f32 %fx0, [%rd_xsr + 192]; ld.shared.f32 %fx1, [%rd_xsr + 196];
    mul.rn.f32 %fx0, %fx0, %fws; mul.rn.f32 %fx1, %fx1, %fws;
    fma.rn.f32 %fa24, %ft24, %fx0, %fa24; fma.rn.f32 %fa25, %ft25, %fx1, %fa25; fma.rn.f32 %fa26, %ft26, %fx0, %fa26; fma.rn.f32 %fa27, %ft27, %fx1, %fa27;
    ld.shared.f32 %fx0, [%rd_xsr + 224]; ld.shared.f32 %fx1, [%rd_xsr + 228];
    mul.rn.f32 %fx0, %fx0, %fws; mul.rn.f32 %fx1, %fx1, %fws;
    fma.rn.f32 %fa28, %ft28, %fx0, %fa28; fma.rn.f32 %fa29, %ft29, %fx1, %fa29; fma.rn.f32 %fa30, %ft30, %fx0, %fa30; fma.rn.f32 %fa31, %ft31, %fx1, %fa31;
    bra L_B32GU_ACC_END;
L_B32GU_ACC_N32:
    ld.shared.f32 %fx0, [%rd_xsr +   0]; ld.shared.f32 %fx1, [%rd_xsr +   4];
    mul.rn.f32 %fx0, %fx0, %fws; mul.rn.f32 %fx1, %fx1, %fws;
    fma.rn.f32 %fa0, %ft0, %fx0, %fa0; fma.rn.f32 %fa1, %ft1, %fx1, %fa1; fma.rn.f32 %fa2, %ft2, %fx0, %fa2; fma.rn.f32 %fa3, %ft3, %fx1, %fa3;
    ld.shared.f32 %fx0, [%rd_xsr +  32]; ld.shared.f32 %fx1, [%rd_xsr +  36];
    mul.rn.f32 %fx0, %fx0, %fws; mul.rn.f32 %fx1, %fx1, %fws;
    fma.rn.f32 %fa4, %ft4, %fx0, %fa4; fma.rn.f32 %fa5, %ft5, %fx1, %fa5; fma.rn.f32 %fa6, %ft6, %fx0, %fa6; fma.rn.f32 %fa7, %ft7, %fx1, %fa7;
    ld.shared.f32 %fx0, [%rd_xsr +  64]; ld.shared.f32 %fx1, [%rd_xsr +  68];
    mul.rn.f32 %fx0, %fx0, %fws; mul.rn.f32 %fx1, %fx1, %fws;
    fma.rn.f32 %fa8, %ft8, %fx0, %fa8; fma.rn.f32 %fa9, %ft9, %fx1, %fa9; fma.rn.f32 %fa10, %ft10, %fx0, %fa10; fma.rn.f32 %fa11, %ft11, %fx1, %fa11;
    ld.shared.f32 %fx0, [%rd_xsr +  96]; ld.shared.f32 %fx1, [%rd_xsr + 100];
    mul.rn.f32 %fx0, %fx0, %fws; mul.rn.f32 %fx1, %fx1, %fws;
    fma.rn.f32 %fa12, %ft12, %fx0, %fa12; fma.rn.f32 %fa13, %ft13, %fx1, %fa13; fma.rn.f32 %fa14, %ft14, %fx0, %fa14; fma.rn.f32 %fa15, %ft15, %fx1, %fa15;
    bra L_B32GU_ACC_END;
L_B32GU_ACC_N16:
    ld.shared.f32 %fx0, [%rd_xsr +   0]; ld.shared.f32 %fx1, [%rd_xsr +   4];
    mul.rn.f32 %fx0, %fx0, %fws; mul.rn.f32 %fx1, %fx1, %fws;
    fma.rn.f32 %fa0, %ft0, %fx0, %fa0; fma.rn.f32 %fa1, %ft1, %fx1, %fa1; fma.rn.f32 %fa2, %ft2, %fx0, %fa2; fma.rn.f32 %fa3, %ft3, %fx1, %fa3;
    ld.shared.f32 %fx0, [%rd_xsr +  32]; ld.shared.f32 %fx1, [%rd_xsr +  36];
    mul.rn.f32 %fx0, %fx0, %fws; mul.rn.f32 %fx1, %fx1, %fws;
    fma.rn.f32 %fa4, %ft4, %fx0, %fa4; fma.rn.f32 %fa5, %ft5, %fx1, %fa5; fma.rn.f32 %fa6, %ft6, %fx0, %fa6; fma.rn.f32 %fa7, %ft7, %fx1, %fa7;
    bra L_B32GU_ACC_END;
L_B32GU_ACC_N8:
    ld.shared.f32 %fx0, [%rd_xsr +   0]; ld.shared.f32 %fx1, [%rd_xsr +   4];
    mul.rn.f32 %fx0, %fx0, %fws; mul.rn.f32 %fx1, %fx1, %fws;
    fma.rn.f32 %fa0, %ft0, %fx0, %fa0; fma.rn.f32 %fa1, %ft1, %fx1, %fa1; fma.rn.f32 %fa2, %ft2, %fx0, %fa2; fma.rn.f32 %fa3, %ft3, %fx1, %fa3;
L_B32GU_ACC_END:

    add.u32 %r39, %r39, 1;
    setp.lt.u32 %p9, %r39, 4;
    @%p9 bra L_B32GU_SB;

    add.u32 %r20, %r20, 1;
    setp.lt.u32 %p2, %r20, %r15;
    @%p2 bra L_B32GU_KB;

L_B32GU_ST:
    bar.sync 0;
    mov.u64 %rd19, s_dyn;
    sub.u32 %r29, %r9, %r5; shl.b32 %r29, %r29, 2;
    add.u32 %r25, %r14, 0;  add.u32 %r26, %r25, 1; setp.lt.u32 %p4, %r25, %r37; @!%p4 bra L_B32GU_TR_SYNC;
    shl.b32 %r27, %r25, 8; add.u32 %r27, %r27, %r29; cvt.u64.u32 %rd15, %r27; add.u64 %rd15, %rd19, %rd15;
    st.shared.f32 [%rd15 +   0], %fa0; st.shared.f32 [%rd15 +  32], %fa2;
    setp.lt.u32 %p5, %r26, %r37; @!%p5 bra L_B32GU_TR_SYNC;
    st.shared.f32 [%rd15 + 256], %fa1; st.shared.f32 [%rd15 + 288], %fa3;

    add.u32 %r25, %r14, 8;  add.u32 %r26, %r25, 1; setp.lt.u32 %p4, %r25, %r37; @!%p4 bra L_B32GU_TR_SYNC;
    shl.b32 %r27, %r25, 8; add.u32 %r27, %r27, %r29; cvt.u64.u32 %rd15, %r27; add.u64 %rd15, %rd19, %rd15;
    st.shared.f32 [%rd15 +   0], %fa4; st.shared.f32 [%rd15 +  32], %fa6;
    setp.lt.u32 %p5, %r26, %r37; @!%p5 bra L_B32GU_TR_SYNC;
    st.shared.f32 [%rd15 + 256], %fa5; st.shared.f32 [%rd15 + 288], %fa7;

    add.u32 %r25, %r14, 16; add.u32 %r26, %r25, 1; setp.lt.u32 %p4, %r25, %r37; @!%p4 bra L_B32GU_TR_SYNC;
    shl.b32 %r27, %r25, 8; add.u32 %r27, %r27, %r29; cvt.u64.u32 %rd15, %r27; add.u64 %rd15, %rd19, %rd15;
    st.shared.f32 [%rd15 +   0], %fa8; st.shared.f32 [%rd15 +  32], %fa10;
    setp.lt.u32 %p5, %r26, %r37; @!%p5 bra L_B32GU_TR_SYNC;
    st.shared.f32 [%rd15 + 256], %fa9; st.shared.f32 [%rd15 + 288], %fa11;

    add.u32 %r25, %r14, 24; add.u32 %r26, %r25, 1; setp.lt.u32 %p4, %r25, %r37; @!%p4 bra L_B32GU_TR_SYNC;
    shl.b32 %r27, %r25, 8; add.u32 %r27, %r27, %r29; cvt.u64.u32 %rd15, %r27; add.u64 %rd15, %rd19, %rd15;
    st.shared.f32 [%rd15 +   0], %fa12; st.shared.f32 [%rd15 +  32], %fa14;
    setp.lt.u32 %p5, %r26, %r37; @!%p5 bra L_B32GU_TR_SYNC;
    st.shared.f32 [%rd15 + 256], %fa13; st.shared.f32 [%rd15 + 288], %fa15;

    add.u32 %r25, %r14, 32; add.u32 %r26, %r25, 1; setp.lt.u32 %p4, %r25, %r37; @!%p4 bra L_B32GU_TR_SYNC;
    shl.b32 %r27, %r25, 8; add.u32 %r27, %r27, %r29; cvt.u64.u32 %rd15, %r27; add.u64 %rd15, %rd19, %rd15;
    st.shared.f32 [%rd15 +   0], %fa16; st.shared.f32 [%rd15 +  32], %fa18;
    setp.lt.u32 %p5, %r26, %r37; @!%p5 bra L_B32GU_TR_SYNC;
    st.shared.f32 [%rd15 + 256], %fa17; st.shared.f32 [%rd15 + 288], %fa19;

    add.u32 %r25, %r14, 40; add.u32 %r26, %r25, 1; setp.lt.u32 %p4, %r25, %r37; @!%p4 bra L_B32GU_TR_SYNC;
    shl.b32 %r27, %r25, 8; add.u32 %r27, %r27, %r29; cvt.u64.u32 %rd15, %r27; add.u64 %rd15, %rd19, %rd15;
    st.shared.f32 [%rd15 +   0], %fa20; st.shared.f32 [%rd15 +  32], %fa22;
    setp.lt.u32 %p5, %r26, %r37; @!%p5 bra L_B32GU_TR_SYNC;
    st.shared.f32 [%rd15 + 256], %fa21; st.shared.f32 [%rd15 + 288], %fa23;

    add.u32 %r25, %r14, 48; add.u32 %r26, %r25, 1; setp.lt.u32 %p4, %r25, %r37; @!%p4 bra L_B32GU_TR_SYNC;
    shl.b32 %r27, %r25, 8; add.u32 %r27, %r27, %r29; cvt.u64.u32 %rd15, %r27; add.u64 %rd15, %rd19, %rd15;
    st.shared.f32 [%rd15 +   0], %fa24; st.shared.f32 [%rd15 +  32], %fa26;
    setp.lt.u32 %p5, %r26, %r37; @!%p5 bra L_B32GU_TR_SYNC;
    st.shared.f32 [%rd15 + 256], %fa25; st.shared.f32 [%rd15 + 288], %fa27;

    add.u32 %r25, %r14, 56; add.u32 %r26, %r25, 1; setp.lt.u32 %p4, %r25, %r37; @!%p4 bra L_B32GU_TR_SYNC;
    shl.b32 %r27, %r25, 8; add.u32 %r27, %r27, %r29; cvt.u64.u32 %rd15, %r27; add.u64 %rd15, %rd19, %rd15;
    st.shared.f32 [%rd15 +   0], %fa28; st.shared.f32 [%rd15 +  32], %fa30;
    setp.lt.u32 %p5, %r26, %r37; @!%p5 bra L_B32GU_TR_SYNC;
    st.shared.f32 [%rd15 + 256], %fa29; st.shared.f32 [%rd15 + 288], %fa31;

L_B32GU_TR_SYNC:
    bar.sync 0;
    griddepcontrol.launch_dependents;
    shr.u32 %r25, %r0, 4;
    and.b32 %r26, %r0, 15;
    shl.b32 %r28, %r26, 2; add.u32 %r28, %r5, %r28;
L_B32GU_CO:
    setp.ge.u32 %p4, %r25, %r37;
    @%p4 bra L_B32GU_ST_DONE;
    cvt.u64.u32 %rd14, %r25; shl.b64 %rd14, %rd14, 2;
    add.u64 %rd16, %rd_stok, %rd14; ld.shared.u32 %r27, [%rd16];
    shl.b32 %r29, %r25, 8; shl.b32 %r30, %r26, 4; add.u32 %r29, %r29, %r30;
    cvt.u64.u32 %rd18, %r29; add.u64 %rd18, %rd19, %rd18;
    ld.shared.v4.f32 {%fx0, %fx1, %fx2, %fx3}, [%rd18];
    mul.wide.u32 %rd15, %r27, %r11; cvt.u64.u32 %rd16, %r28; add.u64 %rd15, %rd15, %rd16;
    shl.b64 %rd15, %rd15, 2; add.u64 %rd15, %rd5, %rd15;
    st.global.v4.f32 [%rd15], {%fx0, %fx1, %fx2, %fx3};
    add.u32 %r25, %r25, 8;
    bra L_B32GU_CO;
L_B32GU_ST_DONE:
    add.u32 %r36, %r36, %r41;
    setp.lt.u32 %p0, %r36, %r33;
    @!%p0 bra L_B32GU_EXIT;
    bar.sync 0;
    bra L_B32GU_TB;

L_B32GU_EXIT:
    ret;
}

// ============================================================================
// 2. q4_wgmma_fp8_moe_down_b32_4s
//    1-burst all-4-K-blocks dynamic-SMEM (64 KiB) BN=64 Hopper WGMMA FP8 MoE
//    Down decode with fine block-32 dynamic activation scaling (16 scales/tok).
//    ONE bar.sync covers the entire K=512 reduction.
//    Grid: (H/64, active_experts, 1), Block: 128, DynSMEM: 65536.
//    Requires I == 512 (bk == 4, 16 b32 scales/token).
// ============================================================================
.visible .entry q4_wgmma_fp8_moe_down_b32_4s(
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
    .param .u32 p_max_m
)
{
    .shared .align 16 .f32 s_xs[1024];
    .shared .align 16 .u32 s_tok[64];
    .shared .align 16 .f32 s_wt[64];

    .reg .pred %p<16>, %px<4>;
    .reg .u32  %r<45>;
    .reg .u64  %rd<28>, %rd_wstep<4>, %rd_x0, %rd_x1, %rd_x2, %rd_x3, %rd_xsp;
    .reg .u64  %rd_da0, %rd_db0, %rd_da, %rd_db, %rd_ta, %rd_tb, %rd_xsr;
    .reg .u64  %rd_sw0, %rd_sx0, %rd_sxs0, %rd_stok, %rd_swt, %rd_dw, %rd_ds, %rd_pb, %rd_wb;
    .reg .f32  %fa<32>, %ft<32>, %fx<16>, %fw<4>, %fws;

    ld.param.u64 %rd0, [p_act_q];
    ld.param.u64 %rd1, [p_act_s];
    ld.param.u64 %rd2, [p_slab];
    ld.param.u64 %rd3, [p_pairs];
    ld.param.u64 %rd4, [p_cnt];
    ld.param.u64 %rd5, [p_tmp_out];
    ld.param.u64 %rd6, [p_stride];
    ld.param.u32 %r10, [p_H];
    ld.param.u32 %r11, [p_I];
    ld.param.u32 %r12, [p_max_m];

    mov.u32 %r30, %ctaid.y;
    add.u32 %r31, %r30, 256;
    cvt.u64.u32 %rd7, %r31; shl.b64 %rd7, %rd7, 2; add.u64 %rd7, %rd4, %rd7;
    griddepcontrol.wait;
    ld.global.u32 %r32, [%rd7];
    setp.ge.u32 %p0, %r32, 256;
    @%p0 bra L_B32DN_EXIT;

    cvt.u64.u32 %rd7, %r32; shl.b64 %rd7, %rd7, 2; add.u64 %rd7, %rd4, %rd7;
    ld.global.u32 %r33, [%rd7];
    setp.eq.u32 %p0, %r33, 0;
    @%p0 bra L_B32DN_EXIT;

    mov.u32 %r0, %tid.x;
    shr.u32 %r1, %r0, 5;
    and.b32 %r2, %r0, 31;
    shr.u32 %r3, %r2, 2;
    and.b32 %r4, %r2, 3;
    mov.u32 %r5, %ctaid.x; shl.b32 %r5, %r5, 6;
    shl.b32 %r9, %r1, 4; add.u32 %r9, %r9, %r3; add.u32 %r9, %r5, %r9;
    shl.b32 %r14, %r4, 1;

    cvt.u64.u32 %rd7, %r32; mul.lo.u64 %rd7, %rd7, %rd6; add.u64 %rd7, %rd2, %rd7;
    ld.param.u32 %r34, [p_off_dw]; cvt.u64.u32 %rd8, %r34; add.u64 %rd_dw, %rd7, %rd8;
    ld.param.u32 %r34, [p_off_ds]; cvt.u64.u32 %rd8, %r34; add.u64 %rd_ds, %rd7, %rd8;

    and.b32 %r16, %r0, 7;
    shr.u32 %r6, %r0, 3;
    and.b32 %r17, %r6, 7; xor.b32 %r17, %r16, %r17;
    shl.b32 %r18, %r6, 7; shl.b32 %r17, %r17, 4; add.u32 %r18, %r18, %r17;
    shl.b32 %r17, %r16, 4; cvt.u64.u32 %rd9, %r17;

    add.u32 %r19, %r5, %r6;
    mul.wide.u32 %rd8, %r19, %r11; add.u64 %rd8, %rd8, %rd9; add.u64 %rd_dw, %rd_dw, %rd8;
    cvt.u64.u32 %rd_wstep1, %r11; shl.b64 %rd_wstep1, %rd_wstep1, 4;
    shl.b64 %rd_wstep2, %rd_wstep1, 1;
    add.u64 %rd_wstep3, %rd_wstep2, %rd_wstep1;

    shr.u32 %r15, %r11, 7;              // bk = 4
    shl.b32 %r43, %r15, 2;              // 16 b32 scales per pair
    shr.u32 %r34, %r5, 7;
    mul.wide.u32 %rd8, %r34, %r15; shl.b64 %rd8, %rd8, 2; add.u64 %rd_ds, %rd_ds, %rd8;

    ld.param.u64 %rd19, [p_wts];
    mul.wide.u32 %rd8, %r32, %r12; shl.b64 %rd8, %rd8, 2;
    add.u64 %rd_pb, %rd3, %rd8;
    add.u64 %rd_wb, %rd19, %rd8;

    mov.u64 %rd8, s_dyn; cvt.u64.u32 %rd10, %r18;
    add.u64 %rd_sw0, %rd8, %rd10;
    add.u64 %rd_sx0, %rd_sw0, 32768;
    and.b64 %rd_da0, %rd8, 0x3FFFF; shr.b64 %rd_da0, %rd_da0, 4; or.b64 %rd_da0, %rd_da0, 0x4000004000010000;
    add.u64 %rd_db0, %rd_da0, 2048;
    mov.u64 %rd_sxs0, s_xs;
    mov.u64 %rd_stok, s_tok;
    mov.u64 %rd_swt, s_wt;

    mov.u32 %r36, %ctaid.z; shl.b32 %r36, %r36, 6;
    mov.u32 %r41, %nctaid.z; shl.b32 %r41, %r41, 6;
L_B32DN_TB:
    setp.ge.u32 %p0, %r36, %r33;
    @%p0 bra L_B32DN_EXIT;
    sub.u32 %r37, %r33, %r36; min.u32 %r37, %r37, 64;
    sub.u32 %r38, %r37, 1;

    setp.lt.u32 %p1, %r0, 64;
    @!%p1 bra L_B32DN_PT_DONE;
    min.u32 %r25, %r0, %r38; add.u32 %r25, %r36, %r25;
    cvt.u64.u32 %rd14, %r25; shl.b64 %rd14, %rd14, 2;
    add.u64 %rd15, %rd_pb, %rd14; ld.global.u32 %r26, [%rd15];
    add.u64 %rd16, %rd_wb, %rd14; ld.global.f32 %fx0, [%rd16];
    cvt.u64.u32 %rd14, %r0; shl.b64 %rd14, %rd14, 2;
    add.u64 %rd15, %rd_stok, %rd14; st.shared.u32 [%rd15], %r26;
    add.u64 %rd16, %rd_swt,  %rd14; st.shared.f32 [%rd16], %fx0;
L_B32DN_PT_DONE:
    bar.sync 0;
    setp.lt.u32 %px0, %r6, %r37;
    add.u32 %r21, %r6, 16; setp.lt.u32 %px1, %r21, %r37;
    add.u32 %r21, %r6, 32; setp.lt.u32 %px2, %r21, %r37;
    add.u32 %r21, %r6, 48; setp.lt.u32 %px3, %r21, %r37;

    cvt.u64.u32 %rd14, %r6; shl.b64 %rd14, %rd14, 2; add.u64 %rd14, %rd_stok, %rd14;
    ld.shared.u32 %r21, [%rd14 +   0]; mul.wide.u32 %rd_x0, %r21, %r11; add.u64 %rd_x0, %rd_x0, %rd9; add.u64 %rd_x0, %rd0, %rd_x0;
    ld.shared.u32 %r21, [%rd14 +  64]; mul.wide.u32 %rd_x1, %r21, %r11; add.u64 %rd_x1, %rd_x1, %rd9; add.u64 %rd_x1, %rd0, %rd_x1;
    ld.shared.u32 %r21, [%rd14 + 128]; mul.wide.u32 %rd_x2, %r21, %r11; add.u64 %rd_x2, %rd_x2, %rd9; add.u64 %rd_x2, %rd0, %rd_x2;
    ld.shared.u32 %r21, [%rd14 + 192]; mul.wide.u32 %rd_x3, %r21, %r11; add.u64 %rd_x3, %rd_x3, %rd9; add.u64 %rd_x3, %rd0, %rd_x3;

    setp.lt.u32 %p11, %r0, %r37;
    mov.u64 %rd_xsp, %rd1;
    @!%p11 bra L_B32DN_XSP_DONE;
    cvt.u64.u32 %rd14, %r0; shl.b64 %rd14, %rd14, 2; add.u64 %rd14, %rd_stok, %rd14;
    ld.shared.u32 %r21, [%rd14];
    mul.wide.u32 %rd_xsp, %r21, %r43; shl.b64 %rd_xsp, %rd_xsp, 2; add.u64 %rd_xsp, %rd1, %rd_xsp;
L_B32DN_XSP_DONE:

    mov.f32 %fa0, 0.0; mov.f32 %fa1, 0.0; mov.f32 %fa2, 0.0; mov.f32 %fa3, 0.0;
    mov.f32 %fa4, 0.0; mov.f32 %fa5, 0.0; mov.f32 %fa6, 0.0; mov.f32 %fa7, 0.0;
    mov.f32 %fa8, 0.0; mov.f32 %fa9, 0.0; mov.f32 %fa10, 0.0; mov.f32 %fa11, 0.0;
    mov.f32 %fa12, 0.0; mov.f32 %fa13, 0.0; mov.f32 %fa14, 0.0; mov.f32 %fa15, 0.0;
    mov.f32 %fa16, 0.0; mov.f32 %fa17, 0.0; mov.f32 %fa18, 0.0; mov.f32 %fa19, 0.0;
    mov.f32 %fa20, 0.0; mov.f32 %fa21, 0.0; mov.f32 %fa22, 0.0; mov.f32 %fa23, 0.0;
    mov.f32 %fa24, 0.0; mov.f32 %fa25, 0.0; mov.f32 %fa26, 0.0; mov.f32 %fa27, 0.0;
    mov.f32 %fa28, 0.0; mov.f32 %fa29, 0.0; mov.f32 %fa30, 0.0; mov.f32 %fa31, 0.0;

    mov.u64 %rd25, %rd_dw;
    // 1. Preload ALL 4 w_scale + ALL 16 b32 x_scale per active token
    ld.global.nc.v4.f32 {%fw0, %fw1, %fw2, %fw3}, [%rd_ds];
    @%p11 ld.global.v4.f32 {%fx0,  %fx1,  %fx2,  %fx3},  [%rd_xsp +  0];
    @%p11 ld.global.v4.f32 {%fx4,  %fx5,  %fx6,  %fx7},  [%rd_xsp + 16];
    @%p11 ld.global.v4.f32 {%fx8,  %fx9,  %fx10, %fx11}, [%rd_xsp + 32];
    @%p11 ld.global.v4.f32 {%fx12, %fx13, %fx14, %fx15}, [%rd_xsp + 48];

    // 2. Issue ALL 4 K-blocks of W (32 KiB) + ALL 4 K-blocks of X (32 KiB) in ONE cp.async burst
    cp.async.cg.shared.global [%rd_sw0 +    0], [%rd25], 16;
    add.u64 %rd20, %rd25, %rd_wstep1; cp.async.cg.shared.global [%rd_sw0 + 2048], [%rd20], 16;
    add.u64 %rd20, %rd25, %rd_wstep2; cp.async.cg.shared.global [%rd_sw0 + 4096], [%rd20], 16;
    add.u64 %rd20, %rd25, %rd_wstep3; cp.async.cg.shared.global [%rd_sw0 + 6144], [%rd20], 16;
    add.u64 %rd21, %rd_sw0,  8192; add.u64 %rd24, %rd25, 128;
    cp.async.cg.shared.global [%rd21 +    0], [%rd24], 16;
    add.u64 %rd20, %rd24, %rd_wstep1; cp.async.cg.shared.global [%rd21 + 2048], [%rd20], 16;
    add.u64 %rd20, %rd24, %rd_wstep2; cp.async.cg.shared.global [%rd21 + 4096], [%rd20], 16;
    add.u64 %rd20, %rd24, %rd_wstep3; cp.async.cg.shared.global [%rd21 + 6144], [%rd20], 16;
    add.u64 %rd21, %rd_sw0, 16384; add.u64 %rd24, %rd25, 256;
    cp.async.cg.shared.global [%rd21 +    0], [%rd24], 16;
    add.u64 %rd20, %rd24, %rd_wstep1; cp.async.cg.shared.global [%rd21 + 2048], [%rd20], 16;
    add.u64 %rd20, %rd24, %rd_wstep2; cp.async.cg.shared.global [%rd21 + 4096], [%rd20], 16;
    add.u64 %rd20, %rd24, %rd_wstep3; cp.async.cg.shared.global [%rd21 + 6144], [%rd20], 16;
    add.u64 %rd21, %rd_sw0, 24576; add.u64 %rd24, %rd25, 384;
    cp.async.cg.shared.global [%rd21 +    0], [%rd24], 16;
    add.u64 %rd20, %rd24, %rd_wstep1; cp.async.cg.shared.global [%rd21 + 2048], [%rd20], 16;
    add.u64 %rd20, %rd24, %rd_wstep2; cp.async.cg.shared.global [%rd21 + 4096], [%rd20], 16;
    add.u64 %rd20, %rd24, %rd_wstep3; cp.async.cg.shared.global [%rd21 + 6144], [%rd20], 16;

    setp.eq.u32 %p12, %r37, 64;
    @!%p12 bra L_B32DN_X0_G;
    cp.async.cg.shared.global [%rd_sx0 +    0], [%rd_x0], 16;
    cp.async.cg.shared.global [%rd_sx0 + 2048], [%rd_x1], 16;
    cp.async.cg.shared.global [%rd_sx0 + 4096], [%rd_x2], 16;
    cp.async.cg.shared.global [%rd_sx0 + 6144], [%rd_x3], 16;
    bra L_B32DN_X0_E;
L_B32DN_X0_G:
    @%px0 cp.async.cg.shared.global [%rd_sx0 +    0], [%rd_x0], 16;
    setp.le.u32 %p12, %r37, 16; @%p12 bra L_B32DN_X0_E;
    @%px1 cp.async.cg.shared.global [%rd_sx0 + 2048], [%rd_x1], 16;
    setp.le.u32 %p12, %r37, 32; @%p12 bra L_B32DN_X0_E;
    @%px2 cp.async.cg.shared.global [%rd_sx0 + 4096], [%rd_x2], 16;
    setp.le.u32 %p12, %r37, 48; @%p12 bra L_B32DN_X0_E;
    @%px3 cp.async.cg.shared.global [%rd_sx0 + 6144], [%rd_x3], 16;
L_B32DN_X0_E:
    add.u64 %rd22, %rd_sx0,  8192;
    setp.eq.u32 %p12, %r37, 64;
    @!%p12 bra L_B32DN_X1_G;
    add.u64 %rd20, %rd_x0, 128; cp.async.cg.shared.global [%rd22 +    0], [%rd20], 16;
    add.u64 %rd20, %rd_x1, 128; cp.async.cg.shared.global [%rd22 + 2048], [%rd20], 16;
    add.u64 %rd20, %rd_x2, 128; cp.async.cg.shared.global [%rd22 + 4096], [%rd20], 16;
    add.u64 %rd20, %rd_x3, 128; cp.async.cg.shared.global [%rd22 + 6144], [%rd20], 16;
    bra L_B32DN_X1_E;
L_B32DN_X1_G:
    @%px0 add.u64 %rd20, %rd_x0, 128; @%px0 cp.async.cg.shared.global [%rd22 +    0], [%rd20], 16;
    setp.le.u32 %p12, %r37, 16; @%p12 bra L_B32DN_X1_E;
    @%px1 add.u64 %rd20, %rd_x1, 128; @%px1 cp.async.cg.shared.global [%rd22 + 2048], [%rd20], 16;
    setp.le.u32 %p12, %r37, 32; @%p12 bra L_B32DN_X1_E;
    @%px2 add.u64 %rd20, %rd_x2, 128; @%px2 cp.async.cg.shared.global [%rd22 + 4096], [%rd20], 16;
    setp.le.u32 %p12, %r37, 48; @%p12 bra L_B32DN_X1_E;
    @%px3 add.u64 %rd20, %rd_x3, 128; @%px3 cp.async.cg.shared.global [%rd22 + 6144], [%rd20], 16;
L_B32DN_X1_E:
    add.u64 %rd22, %rd_sx0, 16384;
    setp.eq.u32 %p12, %r37, 64;
    @!%p12 bra L_B32DN_X2_G;
    add.u64 %rd20, %rd_x0, 256; cp.async.cg.shared.global [%rd22 +    0], [%rd20], 16;
    add.u64 %rd20, %rd_x1, 256; cp.async.cg.shared.global [%rd22 + 2048], [%rd20], 16;
    add.u64 %rd20, %rd_x2, 256; cp.async.cg.shared.global [%rd22 + 4096], [%rd20], 16;
    add.u64 %rd20, %rd_x3, 256; cp.async.cg.shared.global [%rd22 + 6144], [%rd20], 16;
    bra L_B32DN_X2_E;
L_B32DN_X2_G:
    @%px0 add.u64 %rd20, %rd_x0, 256; @%px0 cp.async.cg.shared.global [%rd22 +    0], [%rd20], 16;
    setp.le.u32 %p12, %r37, 16; @%p12 bra L_B32DN_X2_E;
    @%px1 add.u64 %rd20, %rd_x1, 256; @%px1 cp.async.cg.shared.global [%rd22 + 2048], [%rd20], 16;
    setp.le.u32 %p12, %r37, 32; @%p12 bra L_B32DN_X2_E;
    @%px2 add.u64 %rd20, %rd_x2, 256; @%px2 cp.async.cg.shared.global [%rd22 + 4096], [%rd20], 16;
    setp.le.u32 %p12, %r37, 48; @%p12 bra L_B32DN_X2_E;
    @%px3 add.u64 %rd20, %rd_x3, 256; @%px3 cp.async.cg.shared.global [%rd22 + 6144], [%rd20], 16;
L_B32DN_X2_E:
    add.u64 %rd22, %rd_sx0, 24576;
    setp.eq.u32 %p12, %r37, 64;
    @!%p12 bra L_B32DN_X3_G;
    add.u64 %rd20, %rd_x0, 384; cp.async.cg.shared.global [%rd22 +    0], [%rd20], 16;
    add.u64 %rd20, %rd_x1, 384; cp.async.cg.shared.global [%rd22 + 2048], [%rd20], 16;
    add.u64 %rd20, %rd_x2, 384; cp.async.cg.shared.global [%rd22 + 4096], [%rd20], 16;
    add.u64 %rd20, %rd_x3, 384; cp.async.cg.shared.global [%rd22 + 6144], [%rd20], 16;
    bra L_B32DN_X3_E;
L_B32DN_X3_G:
    @%px0 add.u64 %rd20, %rd_x0, 384; @%px0 cp.async.cg.shared.global [%rd22 +    0], [%rd20], 16;
    setp.le.u32 %p12, %r37, 16; @%p12 bra L_B32DN_X3_E;
    @%px1 add.u64 %rd20, %rd_x1, 384; @%px1 cp.async.cg.shared.global [%rd22 + 2048], [%rd20], 16;
    setp.le.u32 %p12, %r37, 32; @%p12 bra L_B32DN_X3_E;
    @%px2 add.u64 %rd20, %rd_x2, 384; @%px2 cp.async.cg.shared.global [%rd22 + 4096], [%rd20], 16;
    setp.le.u32 %p12, %r37, 48; @%p12 bra L_B32DN_X3_E;
    @%px3 add.u64 %rd20, %rd_x3, 384; @%px3 cp.async.cg.shared.global [%rd22 + 6144], [%rd20], 16;
L_B32DN_X3_E:
    cp.async.commit_group;

    // 3. Store all 16 preloaded x_scales into s_xs[0..15][tid] while cp.async runs
    cvt.u64.u32 %rd10, %r0; shl.b64 %rd10, %rd10, 2; add.u64 %rd10, %rd_sxs0, %rd10;
    @%p11 st.shared.f32 [%rd10 +    0], %fx0;
    @%p11 st.shared.f32 [%rd10 +  256], %fx1;
    @%p11 st.shared.f32 [%rd10 +  512], %fx2;
    @%p11 st.shared.f32 [%rd10 +  768], %fx3;
    @%p11 st.shared.f32 [%rd10 + 1024], %fx4;
    @%p11 st.shared.f32 [%rd10 + 1280], %fx5;
    @%p11 st.shared.f32 [%rd10 + 1536], %fx6;
    @%p11 st.shared.f32 [%rd10 + 1792], %fx7;
    @%p11 st.shared.f32 [%rd10 + 2048], %fx8;
    @%p11 st.shared.f32 [%rd10 + 2304], %fx9;
    @%p11 st.shared.f32 [%rd10 + 2560], %fx10;
    @%p11 st.shared.f32 [%rd10 + 2816], %fx11;
    @%p11 st.shared.f32 [%rd10 + 3072], %fx12;
    @%p11 st.shared.f32 [%rd10 + 3328], %fx13;
    @%p11 st.shared.f32 [%rd10 + 3584], %fx14;
    @%p11 st.shared.f32 [%rd10 + 3840], %fx15;

    // 4. ONE SINGLE barrier for the entire K=512 reduction
    cp.async.wait_group 0;
    bar.sync 0;
    fence.proxy.async.shared::cta;

    mov.u32 %r20, 0;
L_B32DN_KB:
    cvt.u64.u32 %rd14, %r20;
    shl.b64 %rd15, %rd14, 9;
    add.u64 %rd_da, %rd_da0, %rd15;
    add.u64 %rd_db, %rd_db0, %rd15;

    setp.eq.u32 %p7, %r20, 0; selp.f32 %fws, %fw0, %fw1, %p7;
    setp.eq.u32 %p7, %r20, 2; selp.f32 %fws, %fw2, %fws, %p7;
    setp.eq.u32 %p7, %r20, 3; selp.f32 %fws, %fw3, %fws, %p7;

    mov.u32 %r39, 0;
L_B32DN_SB:
    cvt.u64.u32 %rd14, %r39; shl.b64 %rd15, %rd14, 1;
    add.u64 %rd_ta, %rd_da, %rd15;
    add.u64 %rd_tb, %rd_db, %rd15;

    shl.b32 %r21, %r20, 2; add.u32 %r21, %r21, %r39;
    cvt.u64.u32 %rd14, %r21; shl.b64 %rd14, %rd14, 8;
    add.u64 %rd_xsr, %rd_sxs0, %rd14;
    cvt.u64.u32 %rd14, %r14; shl.b64 %rd14, %rd14, 2;
    add.u64 %rd_xsr, %rd_xsr, %rd14;

    setp.le.u32 %p10, %r37, 8;  @%p10 bra L_B32DN_ISS_N8;
    setp.le.u32 %p10, %r37, 16; @%p10 bra L_B32DN_ISS_N16;
    setp.le.u32 %p10, %r37, 32; @%p10 bra L_B32DN_ISS_N32;
    wgmma.fence.sync.aligned;
    wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 {%ft0,%ft1,%ft2,%ft3,%ft4,%ft5,%ft6,%ft7,%ft8,%ft9,%ft10,%ft11,%ft12,%ft13,%ft14,%ft15,%ft16,%ft17,%ft18,%ft19,%ft20,%ft21,%ft22,%ft23,%ft24,%ft25,%ft26,%ft27,%ft28,%ft29,%ft30,%ft31}, %rd_ta, %rd_tb, 0, 1, 1;
    wgmma.commit_group.sync.aligned;
    bra L_B32DN_ISS_END;
L_B32DN_ISS_N32:
    wgmma.fence.sync.aligned;
    wgmma.mma_async.sync.aligned.m64n32k32.f32.e4m3.e4m3 {%ft0,%ft1,%ft2,%ft3,%ft4,%ft5,%ft6,%ft7,%ft8,%ft9,%ft10,%ft11,%ft12,%ft13,%ft14,%ft15}, %rd_ta, %rd_tb, 0, 1, 1;
    wgmma.commit_group.sync.aligned;
    bra L_B32DN_ISS_END;
L_B32DN_ISS_N16:
    wgmma.fence.sync.aligned;
    wgmma.mma_async.sync.aligned.m64n16k32.f32.e4m3.e4m3 {%ft0,%ft1,%ft2,%ft3,%ft4,%ft5,%ft6,%ft7}, %rd_ta, %rd_tb, 0, 1, 1;
    wgmma.commit_group.sync.aligned;
    bra L_B32DN_ISS_END;
L_B32DN_ISS_N8:
    wgmma.fence.sync.aligned;
    wgmma.mma_async.sync.aligned.m64n8k32.f32.e4m3.e4m3 {%ft0,%ft1,%ft2,%ft3}, %rd_ta, %rd_tb, 0, 1, 1;
    wgmma.commit_group.sync.aligned;
L_B32DN_ISS_END:
    wgmma.wait_group.sync.aligned 0;
    setp.le.u32 %p10, %r37, 8;  @%p10 bra L_B32DN_ACC_N8;
    setp.le.u32 %p10, %r37, 16; @%p10 bra L_B32DN_ACC_N16;
    setp.le.u32 %p10, %r37, 32; @%p10 bra L_B32DN_ACC_N32;
    ld.shared.f32 %fx0, [%rd_xsr +   0]; ld.shared.f32 %fx1, [%rd_xsr +   4];
    mul.rn.f32 %fx0, %fx0, %fws; mul.rn.f32 %fx1, %fx1, %fws;
    fma.rn.f32 %fa0, %ft0, %fx0, %fa0; fma.rn.f32 %fa1, %ft1, %fx1, %fa1; fma.rn.f32 %fa2, %ft2, %fx0, %fa2; fma.rn.f32 %fa3, %ft3, %fx1, %fa3;
    ld.shared.f32 %fx0, [%rd_xsr +  32]; ld.shared.f32 %fx1, [%rd_xsr +  36];
    mul.rn.f32 %fx0, %fx0, %fws; mul.rn.f32 %fx1, %fx1, %fws;
    fma.rn.f32 %fa4, %ft4, %fx0, %fa4; fma.rn.f32 %fa5, %ft5, %fx1, %fa5; fma.rn.f32 %fa6, %ft6, %fx0, %fa6; fma.rn.f32 %fa7, %ft7, %fx1, %fa7;
    ld.shared.f32 %fx0, [%rd_xsr +  64]; ld.shared.f32 %fx1, [%rd_xsr +  68];
    mul.rn.f32 %fx0, %fx0, %fws; mul.rn.f32 %fx1, %fx1, %fws;
    fma.rn.f32 %fa8, %ft8, %fx0, %fa8; fma.rn.f32 %fa9, %ft9, %fx1, %fa9; fma.rn.f32 %fa10, %ft10, %fx0, %fa10; fma.rn.f32 %fa11, %ft11, %fx1, %fa11;
    ld.shared.f32 %fx0, [%rd_xsr +  96]; ld.shared.f32 %fx1, [%rd_xsr + 100];
    mul.rn.f32 %fx0, %fx0, %fws; mul.rn.f32 %fx1, %fx1, %fws;
    fma.rn.f32 %fa12, %ft12, %fx0, %fa12; fma.rn.f32 %fa13, %ft13, %fx1, %fa13; fma.rn.f32 %fa14, %ft14, %fx0, %fa14; fma.rn.f32 %fa15, %ft15, %fx1, %fa15;
    ld.shared.f32 %fx0, [%rd_xsr + 128]; ld.shared.f32 %fx1, [%rd_xsr + 132];
    mul.rn.f32 %fx0, %fx0, %fws; mul.rn.f32 %fx1, %fx1, %fws;
    fma.rn.f32 %fa16, %ft16, %fx0, %fa16; fma.rn.f32 %fa17, %ft17, %fx1, %fa17; fma.rn.f32 %fa18, %ft18, %fx0, %fa18; fma.rn.f32 %fa19, %ft19, %fx1, %fa19;
    ld.shared.f32 %fx0, [%rd_xsr + 160]; ld.shared.f32 %fx1, [%rd_xsr + 164];
    mul.rn.f32 %fx0, %fx0, %fws; mul.rn.f32 %fx1, %fx1, %fws;
    fma.rn.f32 %fa20, %ft20, %fx0, %fa20; fma.rn.f32 %fa21, %ft21, %fx1, %fa21; fma.rn.f32 %fa22, %ft22, %fx0, %fa22; fma.rn.f32 %fa23, %ft23, %fx1, %fa23;
    ld.shared.f32 %fx0, [%rd_xsr + 192]; ld.shared.f32 %fx1, [%rd_xsr + 196];
    mul.rn.f32 %fx0, %fx0, %fws; mul.rn.f32 %fx1, %fx1, %fws;
    fma.rn.f32 %fa24, %ft24, %fx0, %fa24; fma.rn.f32 %fa25, %ft25, %fx1, %fa25; fma.rn.f32 %fa26, %ft26, %fx0, %fa26; fma.rn.f32 %fa27, %ft27, %fx1, %fa27;
    ld.shared.f32 %fx0, [%rd_xsr + 224]; ld.shared.f32 %fx1, [%rd_xsr + 228];
    mul.rn.f32 %fx0, %fx0, %fws; mul.rn.f32 %fx1, %fx1, %fws;
    fma.rn.f32 %fa28, %ft28, %fx0, %fa28; fma.rn.f32 %fa29, %ft29, %fx1, %fa29; fma.rn.f32 %fa30, %ft30, %fx0, %fa30; fma.rn.f32 %fa31, %ft31, %fx1, %fa31;
    bra L_B32DN_ACC_END;
L_B32DN_ACC_N32:
    ld.shared.f32 %fx0, [%rd_xsr +   0]; ld.shared.f32 %fx1, [%rd_xsr +   4];
    mul.rn.f32 %fx0, %fx0, %fws; mul.rn.f32 %fx1, %fx1, %fws;
    fma.rn.f32 %fa0, %ft0, %fx0, %fa0; fma.rn.f32 %fa1, %ft1, %fx1, %fa1; fma.rn.f32 %fa2, %ft2, %fx0, %fa2; fma.rn.f32 %fa3, %ft3, %fx1, %fa3;
    ld.shared.f32 %fx0, [%rd_xsr +  32]; ld.shared.f32 %fx1, [%rd_xsr +  36];
    mul.rn.f32 %fx0, %fx0, %fws; mul.rn.f32 %fx1, %fx1, %fws;
    fma.rn.f32 %fa4, %ft4, %fx0, %fa4; fma.rn.f32 %fa5, %ft5, %fx1, %fa5; fma.rn.f32 %fa6, %ft6, %fx0, %fa6; fma.rn.f32 %fa7, %ft7, %fx1, %fa7;
    ld.shared.f32 %fx0, [%rd_xsr +  64]; ld.shared.f32 %fx1, [%rd_xsr +  68];
    mul.rn.f32 %fx0, %fx0, %fws; mul.rn.f32 %fx1, %fx1, %fws;
    fma.rn.f32 %fa8, %ft8, %fx0, %fa8; fma.rn.f32 %fa9, %ft9, %fx1, %fa9; fma.rn.f32 %fa10, %ft10, %fx0, %fa10; fma.rn.f32 %fa11, %ft11, %fx1, %fa11;
    ld.shared.f32 %fx0, [%rd_xsr +  96]; ld.shared.f32 %fx1, [%rd_xsr + 100];
    mul.rn.f32 %fx0, %fx0, %fws; mul.rn.f32 %fx1, %fx1, %fws;
    fma.rn.f32 %fa12, %ft12, %fx0, %fa12; fma.rn.f32 %fa13, %ft13, %fx1, %fa13; fma.rn.f32 %fa14, %ft14, %fx0, %fa14; fma.rn.f32 %fa15, %ft15, %fx1, %fa15;
    bra L_B32DN_ACC_END;
L_B32DN_ACC_N16:
    ld.shared.f32 %fx0, [%rd_xsr +   0]; ld.shared.f32 %fx1, [%rd_xsr +   4];
    mul.rn.f32 %fx0, %fx0, %fws; mul.rn.f32 %fx1, %fx1, %fws;
    fma.rn.f32 %fa0, %ft0, %fx0, %fa0; fma.rn.f32 %fa1, %ft1, %fx1, %fa1; fma.rn.f32 %fa2, %ft2, %fx0, %fa2; fma.rn.f32 %fa3, %ft3, %fx1, %fa3;
    ld.shared.f32 %fx0, [%rd_xsr +  32]; ld.shared.f32 %fx1, [%rd_xsr +  36];
    mul.rn.f32 %fx0, %fx0, %fws; mul.rn.f32 %fx1, %fx1, %fws;
    fma.rn.f32 %fa4, %ft4, %fx0, %fa4; fma.rn.f32 %fa5, %ft5, %fx1, %fa5; fma.rn.f32 %fa6, %ft6, %fx0, %fa6; fma.rn.f32 %fa7, %ft7, %fx1, %fa7;
    bra L_B32DN_ACC_END;
L_B32DN_ACC_N8:
    ld.shared.f32 %fx0, [%rd_xsr +   0]; ld.shared.f32 %fx1, [%rd_xsr +   4];
    mul.rn.f32 %fx0, %fx0, %fws; mul.rn.f32 %fx1, %fx1, %fws;
    fma.rn.f32 %fa0, %ft0, %fx0, %fa0; fma.rn.f32 %fa1, %ft1, %fx1, %fa1; fma.rn.f32 %fa2, %ft2, %fx0, %fa2; fma.rn.f32 %fa3, %ft3, %fx1, %fa3;
L_B32DN_ACC_END:

    add.u32 %r39, %r39, 1;
    setp.lt.u32 %p9, %r39, 4;
    @%p9 bra L_B32DN_SB;

    add.u32 %r20, %r20, 1;
    setp.lt.u32 %p2, %r20, %r15;
    @%p2 bra L_B32DN_KB;

L_B32DN_ST:
    bar.sync 0;
    mov.u64 %rd19, s_dyn;
    sub.u32 %r29, %r9, %r5; shl.b32 %r29, %r29, 2;
    add.u32 %r25, %r14, 0;  add.u32 %r26, %r25, 1; setp.lt.u32 %p4, %r25, %r37; @!%p4 bra L_B32DN_TR_SYNC;
    shl.b32 %r27, %r25, 8; add.u32 %r27, %r27, %r29; cvt.u64.u32 %rd15, %r27; add.u64 %rd15, %rd19, %rd15;
    st.shared.f32 [%rd15 +   0], %fa0; st.shared.f32 [%rd15 +  32], %fa2;
    setp.lt.u32 %p5, %r26, %r37; @!%p5 bra L_B32DN_TR_SYNC;
    st.shared.f32 [%rd15 + 256], %fa1; st.shared.f32 [%rd15 + 288], %fa3;

    add.u32 %r25, %r14, 8;  add.u32 %r26, %r25, 1; setp.lt.u32 %p4, %r25, %r37; @!%p4 bra L_B32DN_TR_SYNC;
    shl.b32 %r27, %r25, 8; add.u32 %r27, %r27, %r29; cvt.u64.u32 %rd15, %r27; add.u64 %rd15, %rd19, %rd15;
    st.shared.f32 [%rd15 +   0], %fa4; st.shared.f32 [%rd15 +  32], %fa6;
    setp.lt.u32 %p5, %r26, %r37; @!%p5 bra L_B32DN_TR_SYNC;
    st.shared.f32 [%rd15 + 256], %fa5; st.shared.f32 [%rd15 + 288], %fa7;

    add.u32 %r25, %r14, 16; add.u32 %r26, %r25, 1; setp.lt.u32 %p4, %r25, %r37; @!%p4 bra L_B32DN_TR_SYNC;
    shl.b32 %r27, %r25, 8; add.u32 %r27, %r27, %r29; cvt.u64.u32 %rd15, %r27; add.u64 %rd15, %rd19, %rd15;
    st.shared.f32 [%rd15 +   0], %fa8; st.shared.f32 [%rd15 +  32], %fa10;
    setp.lt.u32 %p5, %r26, %r37; @!%p5 bra L_B32DN_TR_SYNC;
    st.shared.f32 [%rd15 + 256], %fa9; st.shared.f32 [%rd15 + 288], %fa11;

    add.u32 %r25, %r14, 24; add.u32 %r26, %r25, 1; setp.lt.u32 %p4, %r25, %r37; @!%p4 bra L_B32DN_TR_SYNC;
    shl.b32 %r27, %r25, 8; add.u32 %r27, %r27, %r29; cvt.u64.u32 %rd15, %r27; add.u64 %rd15, %rd19, %rd15;
    st.shared.f32 [%rd15 +   0], %fa12; st.shared.f32 [%rd15 +  32], %fa14;
    setp.lt.u32 %p5, %r26, %r37; @!%p5 bra L_B32DN_TR_SYNC;
    st.shared.f32 [%rd15 + 256], %fa13; st.shared.f32 [%rd15 + 288], %fa15;

    add.u32 %r25, %r14, 32; add.u32 %r26, %r25, 1; setp.lt.u32 %p4, %r25, %r37; @!%p4 bra L_B32DN_TR_SYNC;
    shl.b32 %r27, %r25, 8; add.u32 %r27, %r27, %r29; cvt.u64.u32 %rd15, %r27; add.u64 %rd15, %rd19, %rd15;
    st.shared.f32 [%rd15 +   0], %fa16; st.shared.f32 [%rd15 +  32], %fa18;
    setp.lt.u32 %p5, %r26, %r37; @!%p5 bra L_B32DN_TR_SYNC;
    st.shared.f32 [%rd15 + 256], %fa17; st.shared.f32 [%rd15 + 288], %fa19;

    add.u32 %r25, %r14, 40; add.u32 %r26, %r25, 1; setp.lt.u32 %p4, %r25, %r37; @!%p4 bra L_B32DN_TR_SYNC;
    shl.b32 %r27, %r25, 8; add.u32 %r27, %r27, %r29; cvt.u64.u32 %rd15, %r27; add.u64 %rd15, %rd19, %rd15;
    st.shared.f32 [%rd15 +   0], %fa20; st.shared.f32 [%rd15 +  32], %fa22;
    setp.lt.u32 %p5, %r26, %r37; @!%p5 bra L_B32DN_TR_SYNC;
    st.shared.f32 [%rd15 + 256], %fa21; st.shared.f32 [%rd15 + 288], %fa23;

    add.u32 %r25, %r14, 48; add.u32 %r26, %r25, 1; setp.lt.u32 %p4, %r25, %r37; @!%p4 bra L_B32DN_TR_SYNC;
    shl.b32 %r27, %r25, 8; add.u32 %r27, %r27, %r29; cvt.u64.u32 %rd15, %r27; add.u64 %rd15, %rd19, %rd15;
    st.shared.f32 [%rd15 +   0], %fa24; st.shared.f32 [%rd15 +  32], %fa26;
    setp.lt.u32 %p5, %r26, %r37; @!%p5 bra L_B32DN_TR_SYNC;
    st.shared.f32 [%rd15 + 256], %fa25; st.shared.f32 [%rd15 + 288], %fa27;

    add.u32 %r25, %r14, 56; add.u32 %r26, %r25, 1; setp.lt.u32 %p4, %r25, %r37; @!%p4 bra L_B32DN_TR_SYNC;
    shl.b32 %r27, %r25, 8; add.u32 %r27, %r27, %r29; cvt.u64.u32 %rd15, %r27; add.u64 %rd15, %rd19, %rd15;
    st.shared.f32 [%rd15 +   0], %fa28; st.shared.f32 [%rd15 +  32], %fa30;
    setp.lt.u32 %p5, %r26, %r37; @!%p5 bra L_B32DN_TR_SYNC;
    st.shared.f32 [%rd15 + 256], %fa29; st.shared.f32 [%rd15 + 288], %fa31;

L_B32DN_TR_SYNC:
    bar.sync 0;
    griddepcontrol.launch_dependents;
    shr.u32 %r25, %r0, 4;
    and.b32 %r26, %r0, 15;
    shl.b32 %r28, %r26, 2; add.u32 %r28, %r5, %r28;
L_B32DN_CO:
    setp.ge.u32 %p4, %r25, %r37;
    @%p4 bra L_B32DN_ST_DONE;
    cvt.u64.u32 %rd14, %r25; shl.b64 %rd14, %rd14, 2;
    add.u64 %rd16, %rd_stok, %rd14; ld.shared.u32 %r27, [%rd16];
    add.u64 %rd17, %rd_swt,  %rd14; ld.shared.f32 %fws, [%rd17];
    shl.b32 %r29, %r25, 8; shl.b32 %r30, %r26, 4; add.u32 %r29, %r29, %r30;
    cvt.u64.u32 %rd18, %r29; add.u64 %rd18, %rd19, %rd18;
    ld.shared.v4.f32 {%fx0, %fx1, %fx2, %fx3}, [%rd18];
    mul.rn.f32 %fx0, %fx0, %fws; mul.rn.f32 %fx1, %fx1, %fws;
    mul.rn.f32 %fx2, %fx2, %fws; mul.rn.f32 %fx3, %fx3, %fws;
    mul.wide.u32 %rd15, %r27, %r10; cvt.u64.u32 %rd16, %r28; add.u64 %rd15, %rd15, %rd16;
    shl.b64 %rd15, %rd15, 2; add.u64 %rd15, %rd5, %rd15;
    st.global.v4.f32 [%rd15], {%fx0, %fx1, %fx2, %fx3};
    add.u32 %r25, %r25, 8;
    bra L_B32DN_CO;
L_B32DN_ST_DONE:
    add.u32 %r36, %r36, %r41;
    setp.lt.u32 %p0, %r36, %r33;
    @!%p0 bra L_B32DN_EXIT;
    bar.sync 0;
    bra L_B32DN_TB;

L_B32DN_EXIT:
    ret;
}
"#;
