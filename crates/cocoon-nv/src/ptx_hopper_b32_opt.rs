//! Hopper (SM90a) optimized `b32` FP8 WGMMA MoE prefill and decode kernels:
//! 1. `q4_wgmma_fp8_moe_down_b32_128_fp16_3s_tiled_pp` (FP16 10-bit tmp_out, <=168 regs 3 CTAs/SM)
//! 2. `q4_moe_reduce8_fp16_f32` (vectorized 8-way FP16->F32 MoE reduction, explicit add.rn.f32)
//! 3. `q4_quant_f32_to_fp8_b32_scalar_f32` (fused F32->FP8 b32 quant + shared scalar gate, 0-ULP)
//! 4. `q4_wgmma_fp8_moe_gu_swiglu_quant_b32_64_3s_tiled_pp` (3-CTA/SM 166-reg N=64 Gate+Up ping-pong, 0-ULP)
//! 5. `q4_wgmma_fp8_moe_gu_split_b32_3s_n32` (6-CTA/SM 3-stage N=32 Gate/Up decode, 0-ULP)
//! 6. `q4_wgmma_fp8_moe_down_b32_4s_n32` (4-CTA/SM 4-stage N=32 Down decode, 0-ULP, 1 barrier)
//!
//! Pure ASCII PTX 8.4 / `sm_90a`, explicit `.rn`, zero bare f32 ops.

pub const COCOON_NV_HOPPER_B32_OPT_PTX: &str = r#"
.version 8.4
.target sm_90a
.address_size 64

.extern .shared .align 1024 .b8 s_dyn[];


// ============================================================================
// 5. q4_wgmma_fp8_moe_down_b32_128_fp16_3s_tiled_pp
//    3-stage dynamic-SMEM (74,752 B) tiled active-tile Hopper WGMMA prefill MoE
//    Down projection with block-32 activation scaling (FP16 tmp_out, explicit .rn).
//    10-bit mantissa (8x BF16 precision) while halving tmp_out HBM traffic.
//    Grid: (H/128, max_tiles, 1), Block: 128, DynSMEM: 74,752 B.
// ============================================================================
.visible .entry q4_wgmma_fp8_moe_down_b32_128_fp16_3s_tiled_pp(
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
    .reg .pred %p<15>, %px<4>;
    .reg .b32  %hb<2>;
    .reg .u32  %r<50>;
    .reg .u64  %rd<28>, %rd_x0, %rd_x1, %rd_x2, %rd_x3, %rd_w0, %rd_ws16, %rd_ds0;
    .reg .u64  %rd_da0, %rd_db0, %rd_da, %rd_db, %rd_ta, %rd_tb;
    .reg .u64  %rd_sx0, %rd_sw0;
    .reg .u64  %rd_xs0, %rd_xs1, %rd_kbb;
    .reg .u64  %rd_stok, %rd_swt, %rd_pb, %rd_wb;
    .reg .f32  %fa<64>, %ft<64>, %fx<4>, %fy<4>, %fws, %fsc0, %fsc1, %fwt0, %fwt1;
    ld.param.u64 %rd0, [p_act_q];
    ld.param.u64 %rd1, [p_act_s];
    ld.param.u64 %rd2, [p_slab];
    ld.param.u64 %rd3, [p_pairs];
    ld.param.u64 %rd4, [p_cnt];
    ld.param.u64 %rd6, [p_stride];
    ld.param.u32 %r14, [p_max_m];
    mov.u32 %r30, %ctaid.y;
    griddepcontrol.wait;
    ld.global.u32 %r31, [%rd4 + 3072];
    setp.ge.u32 %p0, %r30, %r31;
    @%p0 bra L_MDF3PP_EXIT;
    cvt.u64.u32 %rd7, %r30; shl.b64 %rd7, %rd7, 2; add.u64 %rd7, %rd7, 4096; add.u64 %rd7, %rd4, %rd7;
    ld.global.u32 %r31, [%rd7];
    shr.u32 %r32, %r31, 16;
    and.b32 %r36, %r31, 0xFFFF; shl.b32 %r36, %r36, 6;
    cvt.u64.u32 %rd7, %r32; shl.b64 %rd7, %rd7, 2; add.u64 %rd7, %rd4, %rd7;
    ld.global.u32 %r33, [%rd7];
    ld.global.u32 %r42, [%rd7 + 2048];
    add.u32 %r43, %r42, %r36;
    sub.u32 %r37, %r33, %r36; min.u32 %r37, %r37, 64;
    sub.u32 %r38, %r37, 1;
    mov.u32 %r6, %ctaid.x; shl.b32 %r6, %r6, 7;
    ld.param.u64 %rd5, [p_tmp_out];
    ld.param.u32 %r11, [p_H];
    ld.param.u32 %r12, [p_I];
    ld.param.u32 %r34, [p_off_dw];
    ld.param.u32 %r35, [p_off_ds];
    ld.param.u64 %rd_wb, [p_wts];
    mul.wide.u32 %rd8, %r32, %r14; shl.b64 %rd8, %rd8, 2;
    add.u64 %rd_wb, %rd_wb, %rd8;
    add.u64 %rd_pb, %rd3, %rd8;
    mov.u32 %r0, %tid.x;
    shr.u32 %r2, %r0, 5;
    and.b32 %r3, %r0, 31;
    shr.u32 %r4, %r3, 2;
    and.b32 %r5, %r3, 3;
    shr.u32 %r15, %r12, 7;              // bk = I / 128
    shl.b32 %r45, %r15, 2;              // b32 scales/row = 4 * bk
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
    mov.u64 %rd10, s_dyn; cvt.u64.u32 %rd11, %r19;
    add.u64 %rd_sx0, %rd10, %rd11;
    and.b64 %rd_da0, %rd10, 0x3FFFF; shr.b64 %rd_da0, %rd_da0, 4; or.b64 %rd_da0, %rd_da0, 0x4000004000010000;
    add.u64 %rd12, %rd10, 24576;
    add.u64 %rd_sw0, %rd12, %rd11;
    and.b64 %rd_db0, %rd12, 0x3FFFF; shr.b64 %rd_db0, %rd_db0, 4; or.b64 %rd_db0, %rd_db0, 0x4000004000010000;
    add.u64 %rd_stok, %rd10, 73728;
    add.u64 %rd_swt, %rd_stok, 256;
    setp.lt.u32 %px0, %r17, %r37;
    add.u32 %r21, %r17, 16; setp.lt.u32 %px1, %r21, %r37;
    add.u32 %r21, %r17, 32; setp.lt.u32 %px2, %r21, %r37;
    add.u32 %r21, %r17, 48; setp.lt.u32 %px3, %r21, %r37;
    min.u32 %r21, %r17, %r38; add.u32 %r21, %r43, %r21; mul.wide.u32 %rd_x0, %r21, %r12; add.u64 %rd_x0, %rd_x0, %rd9; add.u64 %rd_x0, %rd0, %rd_x0;
    add.u32 %r21, %r17, 16; min.u32 %r21, %r21, %r38; add.u32 %r21, %r43, %r21; mul.wide.u32 %rd_x1, %r21, %r12; add.u64 %rd_x1, %rd_x1, %rd9; add.u64 %rd_x1, %rd0, %rd_x1;
    add.u32 %r21, %r17, 32; min.u32 %r21, %r21, %r38; add.u32 %r21, %r43, %r21; mul.wide.u32 %rd_x2, %r21, %r12; add.u64 %rd_x2, %rd_x2, %rd9; add.u64 %rd_x2, %rd0, %rd_x2;
    add.u32 %r21, %r17, 48; min.u32 %r21, %r21, %r38; add.u32 %r21, %r43, %r21; mul.wide.u32 %rd_x3, %r21, %r12; add.u64 %rd_x3, %rd_x3, %rd9; add.u64 %rd_x3, %rd0, %rd_x3;
    // Issue Stage 0 (kb=0)
    add.u64 %rd18, %rd_w0, 0; cp.async.cg.shared.global [%rd_sw0 +     0], [%rd18], 16;
    add.u64 %rd18, %rd18, %rd_ws16; cp.async.cg.shared.global [%rd_sw0 +  2048], [%rd18], 16;
    add.u64 %rd18, %rd18, %rd_ws16; cp.async.cg.shared.global [%rd_sw0 +  4096], [%rd18], 16;
    add.u64 %rd18, %rd18, %rd_ws16; cp.async.cg.shared.global [%rd_sw0 +  6144], [%rd18], 16;
    add.u64 %rd18, %rd18, %rd_ws16; cp.async.cg.shared.global [%rd_sw0 +  8192], [%rd18], 16;
    add.u64 %rd18, %rd18, %rd_ws16; cp.async.cg.shared.global [%rd_sw0 + 10240], [%rd18], 16;
    add.u64 %rd18, %rd18, %rd_ws16; cp.async.cg.shared.global [%rd_sw0 + 12288], [%rd18], 16;
    add.u64 %rd18, %rd18, %rd_ws16; cp.async.cg.shared.global [%rd_sw0 + 14336], [%rd18], 16;
    setp.eq.u32 %p12, %r37, 64;
    @!%p12 bra L_MDF3PP_P0_G;
    cp.async.cg.shared.global [%rd_sx0 +     0], [%rd_x0], 16;
    cp.async.cg.shared.global [%rd_sx0 +  2048], [%rd_x1], 16;
    cp.async.cg.shared.global [%rd_sx0 +  4096], [%rd_x2], 16;
    cp.async.cg.shared.global [%rd_sx0 +  6144], [%rd_x3], 16;
    bra L_MDF3PP_P0_E;
L_MDF3PP_P0_G:
    @%px0 cp.async.cg.shared.global [%rd_sx0 +     0], [%rd_x0], 16;
    setp.le.u32 %p12, %r37, 16; @%p12 bra L_MDF3PP_P0_E;
    @%px1 cp.async.cg.shared.global [%rd_sx0 +  2048], [%rd_x1], 16;
    setp.le.u32 %p12, %r37, 32; @%p12 bra L_MDF3PP_P0_E;
    @%px2 cp.async.cg.shared.global [%rd_sx0 +  4096], [%rd_x2], 16;
    setp.le.u32 %p12, %r37, 48; @%p12 bra L_MDF3PP_P0_E;
    @%px3 cp.async.cg.shared.global [%rd_sx0 +  6144], [%rd_x3], 16;
L_MDF3PP_P0_E:
    cp.async.commit_group;
    setp.gt.u32 %p13, %r15, 1;
    @!%p13 bra L_MDF3PP_META;
    add.u64 %rd21, %rd_sx0, 8192;
    add.u64 %rd22, %rd_sw0, 16384;
    add.u64 %rd18, %rd_w0, 128; cp.async.cg.shared.global [%rd22 +     0], [%rd18], 16;
    add.u64 %rd18, %rd18, %rd_ws16; cp.async.cg.shared.global [%rd22 +  2048], [%rd18], 16;
    add.u64 %rd18, %rd18, %rd_ws16; cp.async.cg.shared.global [%rd22 +  4096], [%rd18], 16;
    add.u64 %rd18, %rd18, %rd_ws16; cp.async.cg.shared.global [%rd22 +  6144], [%rd18], 16;
    add.u64 %rd18, %rd18, %rd_ws16; cp.async.cg.shared.global [%rd22 +  8192], [%rd18], 16;
    add.u64 %rd18, %rd18, %rd_ws16; cp.async.cg.shared.global [%rd22 + 10240], [%rd18], 16;
    add.u64 %rd18, %rd18, %rd_ws16; cp.async.cg.shared.global [%rd22 + 12288], [%rd18], 16;
    add.u64 %rd18, %rd18, %rd_ws16; cp.async.cg.shared.global [%rd22 + 14336], [%rd18], 16;
    setp.eq.u32 %p12, %r37, 64;
    @!%p12 bra L_MDF3PP_P1_G;
    add.u64 %rd20, %rd_x0, 128; cp.async.cg.shared.global [%rd21 +     0], [%rd20], 16;
    add.u64 %rd20, %rd_x1, 128; cp.async.cg.shared.global [%rd21 +  2048], [%rd20], 16;
    add.u64 %rd20, %rd_x2, 128; cp.async.cg.shared.global [%rd21 +  4096], [%rd20], 16;
    add.u64 %rd20, %rd_x3, 128; cp.async.cg.shared.global [%rd21 +  6144], [%rd20], 16;
    bra L_MDF3PP_P1_E;
L_MDF3PP_P1_G:
    add.u64 %rd20, %rd_x0, 128; @%px0 cp.async.cg.shared.global [%rd21 +     0], [%rd20], 16;
    setp.le.u32 %p12, %r37, 16; @%p12 bra L_MDF3PP_P1_E;
    add.u64 %rd20, %rd_x1, 128; @%px1 cp.async.cg.shared.global [%rd21 +  2048], [%rd20], 16;
    setp.le.u32 %p12, %r37, 32; @%p12 bra L_MDF3PP_P1_E;
    add.u64 %rd20, %rd_x2, 128; @%px2 cp.async.cg.shared.global [%rd21 +  4096], [%rd20], 16;
    setp.le.u32 %p12, %r37, 48; @%p12 bra L_MDF3PP_P1_E;
    add.u64 %rd20, %rd_x3, 128; @%px3 cp.async.cg.shared.global [%rd21 +  6144], [%rd20], 16;
L_MDF3PP_P1_E:
    cp.async.commit_group;
L_MDF3PP_META:
    shl.b32 %r23, %r2, 4; add.u32 %r23, %r23, %r4;
    add.u32 %r24, %r23, 8;
    shl.b32 %r26, %r5, 1; add.u32 %r26, %r6, %r26;
    setp.lt.u32 %p1, %r0, 64;
    @!%p1 bra L_MDF3PP_PT_DONE;
    min.u32 %r25, %r0, %r38; add.u32 %r25, %r36, %r25;
    cvt.u64.u32 %rd15, %r25; shl.b64 %rd15, %rd15, 2;
    add.u64 %rd16, %rd_pb, %rd15; ld.global.u32 %r27, [%rd16];
    cvt.u64.u32 %rd14, %r0; shl.b64 %rd14, %rd14, 2;
    add.u64 %rd16, %rd_stok, %rd14; st.shared.u32 [%rd16], %r27;
    add.u64 %rd16, %rd_wb, %rd15; ld.global.f32 %fx0, [%rd16];
    add.u64 %rd16, %rd_swt, %rd14; st.shared.f32 [%rd16], %fx0;
L_MDF3PP_PT_DONE:
    bar.sync 0;
    setp.lt.u32 %p0, %r23, %r37;
    setp.lt.u32 %p1, %r24, %r37;
    min.u32 %r21, %r23, %r38; add.u32 %r21, %r43, %r21; mul.wide.u32 %rd_xs0, %r21, %r45; shl.b64 %rd_xs0, %rd_xs0, 2; add.u64 %rd_xs0, %rd1, %rd_xs0;
    min.u32 %r21, %r24, %r38; add.u32 %r21, %r43, %r21; mul.wide.u32 %rd_xs1, %r21, %r45; shl.b64 %rd_xs1, %rd_xs1, 2; add.u64 %rd_xs1, %rd1, %rd_xs1;
    cvt.u64.u32 %rd14, %r23; shl.b64 %rd14, %rd14, 2; add.u64 %rd16, %rd_swt, %rd14; ld.shared.f32 %fwt0, [%rd16];
    cvt.u64.u32 %rd14, %r24; shl.b64 %rd14, %rd14, 2; add.u64 %rd16, %rd_swt, %rd14; ld.shared.f32 %fwt1, [%rd16];
    mov.f32 %fa0, 0.0; mov.f32 %fa1, 0.0; mov.f32 %fa2, 0.0; mov.f32 %fa3, 0.0; mov.f32 %fa4, 0.0; mov.f32 %fa5, 0.0; mov.f32 %fa6, 0.0; mov.f32 %fa7, 0.0;
    mov.f32 %fa8, 0.0; mov.f32 %fa9, 0.0; mov.f32 %fa10, 0.0; mov.f32 %fa11, 0.0; mov.f32 %fa12, 0.0; mov.f32 %fa13, 0.0; mov.f32 %fa14, 0.0; mov.f32 %fa15, 0.0;
    mov.f32 %fa16, 0.0; mov.f32 %fa17, 0.0; mov.f32 %fa18, 0.0; mov.f32 %fa19, 0.0; mov.f32 %fa20, 0.0; mov.f32 %fa21, 0.0; mov.f32 %fa22, 0.0; mov.f32 %fa23, 0.0;
    mov.f32 %fa24, 0.0; mov.f32 %fa25, 0.0; mov.f32 %fa26, 0.0; mov.f32 %fa27, 0.0; mov.f32 %fa28, 0.0; mov.f32 %fa29, 0.0; mov.f32 %fa30, 0.0; mov.f32 %fa31, 0.0;
    mov.f32 %fa32, 0.0; mov.f32 %fa33, 0.0; mov.f32 %fa34, 0.0; mov.f32 %fa35, 0.0; mov.f32 %fa36, 0.0; mov.f32 %fa37, 0.0; mov.f32 %fa38, 0.0; mov.f32 %fa39, 0.0;
    mov.f32 %fa40, 0.0; mov.f32 %fa41, 0.0; mov.f32 %fa42, 0.0; mov.f32 %fa43, 0.0; mov.f32 %fa44, 0.0; mov.f32 %fa45, 0.0; mov.f32 %fa46, 0.0; mov.f32 %fa47, 0.0;
    mov.f32 %fa48, 0.0; mov.f32 %fa49, 0.0; mov.f32 %fa50, 0.0; mov.f32 %fa51, 0.0; mov.f32 %fa52, 0.0; mov.f32 %fa53, 0.0; mov.f32 %fa54, 0.0; mov.f32 %fa55, 0.0;
    mov.f32 %fa56, 0.0; mov.f32 %fa57, 0.0; mov.f32 %fa58, 0.0; mov.f32 %fa59, 0.0; mov.f32 %fa60, 0.0; mov.f32 %fa61, 0.0; mov.f32 %fa62, 0.0; mov.f32 %fa63, 0.0;
    mov.u64 %rd8, %rd_ds0;
    mov.u32 %r28, 0;
    mov.u32 %r39, 0;
    mov.u32 %r44, 2;
    mov.u64 %rd_kbb, 256;
L_MDF3PP_KB:
    ld.global.nc.f32 %fws, [%rd8]; add.u64 %rd8, %rd8, 4;
    ld.global.nc.v4.f32 {%fx0, %fx1, %fx2, %fx3}, [%rd_xs0]; add.u64 %rd_xs0, %rd_xs0, 16;
    ld.global.nc.v4.f32 {%fy0, %fy1, %fy2, %fy3}, [%rd_xs1]; add.u64 %rd_xs1, %rd_xs1, 16;
    add.u32 %r30, %r28, 1;
    setp.lt.u32 %p7, %r30, %r15;
    @%p7 cp.async.wait_group 1;
    @!%p7 cp.async.wait_group 0;
    bar.sync 0;
    fence.proxy.async.shared::cta;
    shl.b32 %r30, %r39, 9; cvt.u64.u32 %rd_da, %r30; add.u64 %rd_da, %rd_da0, %rd_da;
    shl.b32 %r30, %r39, 10; cvt.u64.u32 %rd_db, %r30; add.u64 %rd_db, %rd_db0, %rd_db;
    // Ping-pong m64n64k32 L/R (wait_group 1, <=168 regs = 3 CTAs/SM, 100% TC+FMA+scale overlap)
    wgmma.fence.sync.aligned;
    wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 {%ft0,%ft1,%ft2,%ft3,%ft4,%ft5,%ft6,%ft7,%ft8,%ft9,%ft10,%ft11,%ft12,%ft13,%ft14,%ft15,%ft16,%ft17,%ft18,%ft19,%ft20,%ft21,%ft22,%ft23,%ft24,%ft25,%ft26,%ft27,%ft28,%ft29,%ft30,%ft31}, %rd_da, %rd_db, 0, 1, 1;
    wgmma.commit_group.sync.aligned;
    add.u32 %r30, %r28, 2;
    setp.lt.u32 %p9, %r30, %r15;
    @!%p9 bra L_MDF3PP_PF_DONE;
    shl.b32 %r30, %r44, 13; cvt.u64.u32 %rd21, %r30; add.u64 %rd21, %rd_sx0, %rd21;
    shl.b32 %r30, %r44, 14; cvt.u64.u32 %rd22, %r30; add.u64 %rd22, %rd_sw0, %rd22;
    add.u64 %rd18, %rd_w0, %rd_kbb; cp.async.cg.shared.global [%rd22 +     0], [%rd18], 16;
    add.u64 %rd18, %rd18, %rd_ws16; cp.async.cg.shared.global [%rd22 +  2048], [%rd18], 16;
    add.u64 %rd18, %rd18, %rd_ws16; cp.async.cg.shared.global [%rd22 +  4096], [%rd18], 16;
    add.u64 %rd18, %rd18, %rd_ws16; cp.async.cg.shared.global [%rd22 +  6144], [%rd18], 16;
    add.u64 %rd18, %rd18, %rd_ws16; cp.async.cg.shared.global [%rd22 +  8192], [%rd18], 16;
    add.u64 %rd18, %rd18, %rd_ws16; cp.async.cg.shared.global [%rd22 + 10240], [%rd18], 16;
    add.u64 %rd18, %rd18, %rd_ws16; cp.async.cg.shared.global [%rd22 + 12288], [%rd18], 16;
    add.u64 %rd18, %rd18, %rd_ws16; cp.async.cg.shared.global [%rd22 + 14336], [%rd18], 16;
    setp.eq.u32 %p12, %r37, 64;
    @!%p12 bra L_MDF3PP_N_G;
    add.u64 %rd20, %rd_x0, %rd_kbb; cp.async.cg.shared.global [%rd21 +     0], [%rd20], 16;
    add.u64 %rd20, %rd_x1, %rd_kbb; cp.async.cg.shared.global [%rd21 +  2048], [%rd20], 16;
    add.u64 %rd20, %rd_x2, %rd_kbb; cp.async.cg.shared.global [%rd21 +  4096], [%rd20], 16;
    add.u64 %rd20, %rd_x3, %rd_kbb; cp.async.cg.shared.global [%rd21 +  6144], [%rd20], 16;
    bra L_MDF3PP_N_E;
L_MDF3PP_N_G:
    add.u64 %rd20, %rd_x0, %rd_kbb; @%px0 cp.async.cg.shared.global [%rd21 +     0], [%rd20], 16;
    setp.le.u32 %p12, %r37, 16; @%p12 bra L_MDF3PP_N_E;
    add.u64 %rd20, %rd_x1, %rd_kbb; @%px1 cp.async.cg.shared.global [%rd21 +  2048], [%rd20], 16;
    setp.le.u32 %p12, %r37, 32; @%p12 bra L_MDF3PP_N_E;
    add.u64 %rd20, %rd_x2, %rd_kbb; @%px2 cp.async.cg.shared.global [%rd21 +  4096], [%rd20], 16;
    setp.le.u32 %p12, %r37, 48; @%p12 bra L_MDF3PP_N_E;
    add.u64 %rd20, %rd_x3, %rd_kbb; @%px3 cp.async.cg.shared.global [%rd21 +  6144], [%rd20], 16;
L_MDF3PP_N_E:
    cp.async.commit_group;
    add.u64 %rd_kbb, %rd_kbb, 128;
    add.u32 %r44, %r44, 1;
    setp.eq.u32 %p10, %r44, 3;
    selp.u32 %r44, 0, %r44, %p10;
L_MDF3PP_PF_DONE:
    add.u64 %rd_tb, %rd_db, 512;
    wgmma.fence.sync.aligned;
    wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 {%ft32,%ft33,%ft34,%ft35,%ft36,%ft37,%ft38,%ft39,%ft40,%ft41,%ft42,%ft43,%ft44,%ft45,%ft46,%ft47,%ft48,%ft49,%ft50,%ft51,%ft52,%ft53,%ft54,%ft55,%ft56,%ft57,%ft58,%ft59,%ft60,%ft61,%ft62,%ft63}, %rd_da, %rd_tb, 0, 1, 1;
    wgmma.commit_group.sync.aligned;
    mul.rn.f32 %fsc0, %fx0, %fws; mul.rn.f32 %fsc1, %fy0, %fws;
    wgmma.wait_group.sync.aligned 1;
    fma.rn.f32 %fa0, %ft0, %fsc0, %fa0; fma.rn.f32 %fa1, %ft1, %fsc0, %fa1; fma.rn.f32 %fa2, %ft2, %fsc1, %fa2; fma.rn.f32 %fa3, %ft3, %fsc1, %fa3; fma.rn.f32 %fa4, %ft4, %fsc0, %fa4; fma.rn.f32 %fa5, %ft5, %fsc0, %fa5; fma.rn.f32 %fa6, %ft6, %fsc1, %fa6; fma.rn.f32 %fa7, %ft7, %fsc1, %fa7;
    fma.rn.f32 %fa8, %ft8, %fsc0, %fa8; fma.rn.f32 %fa9, %ft9, %fsc0, %fa9; fma.rn.f32 %fa10, %ft10, %fsc1, %fa10; fma.rn.f32 %fa11, %ft11, %fsc1, %fa11; fma.rn.f32 %fa12, %ft12, %fsc0, %fa12; fma.rn.f32 %fa13, %ft13, %fsc0, %fa13; fma.rn.f32 %fa14, %ft14, %fsc1, %fa14; fma.rn.f32 %fa15, %ft15, %fsc1, %fa15;
    fma.rn.f32 %fa16, %ft16, %fsc0, %fa16; fma.rn.f32 %fa17, %ft17, %fsc0, %fa17; fma.rn.f32 %fa18, %ft18, %fsc1, %fa18; fma.rn.f32 %fa19, %ft19, %fsc1, %fa19; fma.rn.f32 %fa20, %ft20, %fsc0, %fa20; fma.rn.f32 %fa21, %ft21, %fsc0, %fa21; fma.rn.f32 %fa22, %ft22, %fsc1, %fa22; fma.rn.f32 %fa23, %ft23, %fsc1, %fa23;
    fma.rn.f32 %fa24, %ft24, %fsc0, %fa24; fma.rn.f32 %fa25, %ft25, %fsc0, %fa25; fma.rn.f32 %fa26, %ft26, %fsc1, %fa26; fma.rn.f32 %fa27, %ft27, %fsc1, %fa27; fma.rn.f32 %fa28, %ft28, %fsc0, %fa28; fma.rn.f32 %fa29, %ft29, %fsc0, %fa29; fma.rn.f32 %fa30, %ft30, %fsc1, %fa30; fma.rn.f32 %fa31, %ft31, %fsc1, %fa31;
    add.u64 %rd_ta, %rd_da, 2; add.u64 %rd_tb, %rd_db, 2;
    wgmma.fence.sync.aligned;
    wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 {%ft0,%ft1,%ft2,%ft3,%ft4,%ft5,%ft6,%ft7,%ft8,%ft9,%ft10,%ft11,%ft12,%ft13,%ft14,%ft15,%ft16,%ft17,%ft18,%ft19,%ft20,%ft21,%ft22,%ft23,%ft24,%ft25,%ft26,%ft27,%ft28,%ft29,%ft30,%ft31}, %rd_ta, %rd_tb, 0, 1, 1;
    wgmma.commit_group.sync.aligned;
    wgmma.wait_group.sync.aligned 1;
    fma.rn.f32 %fa32, %ft32, %fsc0, %fa32; fma.rn.f32 %fa33, %ft33, %fsc0, %fa33; fma.rn.f32 %fa34, %ft34, %fsc1, %fa34; fma.rn.f32 %fa35, %ft35, %fsc1, %fa35; fma.rn.f32 %fa36, %ft36, %fsc0, %fa36; fma.rn.f32 %fa37, %ft37, %fsc0, %fa37; fma.rn.f32 %fa38, %ft38, %fsc1, %fa38; fma.rn.f32 %fa39, %ft39, %fsc1, %fa39;
    fma.rn.f32 %fa40, %ft40, %fsc0, %fa40; fma.rn.f32 %fa41, %ft41, %fsc0, %fa41; fma.rn.f32 %fa42, %ft42, %fsc1, %fa42; fma.rn.f32 %fa43, %ft43, %fsc1, %fa43; fma.rn.f32 %fa44, %ft44, %fsc0, %fa44; fma.rn.f32 %fa45, %ft45, %fsc0, %fa45; fma.rn.f32 %fa46, %ft46, %fsc1, %fa46; fma.rn.f32 %fa47, %ft47, %fsc1, %fa47;
    fma.rn.f32 %fa48, %ft48, %fsc0, %fa48; fma.rn.f32 %fa49, %ft49, %fsc0, %fa49; fma.rn.f32 %fa50, %ft50, %fsc1, %fa50; fma.rn.f32 %fa51, %ft51, %fsc1, %fa51; fma.rn.f32 %fa52, %ft52, %fsc0, %fa52; fma.rn.f32 %fa53, %ft53, %fsc0, %fa53; fma.rn.f32 %fa54, %ft54, %fsc1, %fa54; fma.rn.f32 %fa55, %ft55, %fsc1, %fa55;
    fma.rn.f32 %fa56, %ft56, %fsc0, %fa56; fma.rn.f32 %fa57, %ft57, %fsc0, %fa57; fma.rn.f32 %fa58, %ft58, %fsc1, %fa58; fma.rn.f32 %fa59, %ft59, %fsc1, %fa59; fma.rn.f32 %fa60, %ft60, %fsc0, %fa60; fma.rn.f32 %fa61, %ft61, %fsc0, %fa61; fma.rn.f32 %fa62, %ft62, %fsc1, %fa62; fma.rn.f32 %fa63, %ft63, %fsc1, %fa63;
    add.u64 %rd_ta, %rd_da, 2; add.u64 %rd_tb, %rd_db, 514;
    wgmma.fence.sync.aligned;
    wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 {%ft32,%ft33,%ft34,%ft35,%ft36,%ft37,%ft38,%ft39,%ft40,%ft41,%ft42,%ft43,%ft44,%ft45,%ft46,%ft47,%ft48,%ft49,%ft50,%ft51,%ft52,%ft53,%ft54,%ft55,%ft56,%ft57,%ft58,%ft59,%ft60,%ft61,%ft62,%ft63}, %rd_ta, %rd_tb, 0, 1, 1;
    wgmma.commit_group.sync.aligned;
    mul.rn.f32 %fsc0, %fx1, %fws; mul.rn.f32 %fsc1, %fy1, %fws;
    wgmma.wait_group.sync.aligned 1;
    fma.rn.f32 %fa0, %ft0, %fsc0, %fa0; fma.rn.f32 %fa1, %ft1, %fsc0, %fa1; fma.rn.f32 %fa2, %ft2, %fsc1, %fa2; fma.rn.f32 %fa3, %ft3, %fsc1, %fa3; fma.rn.f32 %fa4, %ft4, %fsc0, %fa4; fma.rn.f32 %fa5, %ft5, %fsc0, %fa5; fma.rn.f32 %fa6, %ft6, %fsc1, %fa6; fma.rn.f32 %fa7, %ft7, %fsc1, %fa7;
    fma.rn.f32 %fa8, %ft8, %fsc0, %fa8; fma.rn.f32 %fa9, %ft9, %fsc0, %fa9; fma.rn.f32 %fa10, %ft10, %fsc1, %fa10; fma.rn.f32 %fa11, %ft11, %fsc1, %fa11; fma.rn.f32 %fa12, %ft12, %fsc0, %fa12; fma.rn.f32 %fa13, %ft13, %fsc0, %fa13; fma.rn.f32 %fa14, %ft14, %fsc1, %fa14; fma.rn.f32 %fa15, %ft15, %fsc1, %fa15;
    fma.rn.f32 %fa16, %ft16, %fsc0, %fa16; fma.rn.f32 %fa17, %ft17, %fsc0, %fa17; fma.rn.f32 %fa18, %ft18, %fsc1, %fa18; fma.rn.f32 %fa19, %ft19, %fsc1, %fa19; fma.rn.f32 %fa20, %ft20, %fsc0, %fa20; fma.rn.f32 %fa21, %ft21, %fsc0, %fa21; fma.rn.f32 %fa22, %ft22, %fsc1, %fa22; fma.rn.f32 %fa23, %ft23, %fsc1, %fa23;
    fma.rn.f32 %fa24, %ft24, %fsc0, %fa24; fma.rn.f32 %fa25, %ft25, %fsc0, %fa25; fma.rn.f32 %fa26, %ft26, %fsc1, %fa26; fma.rn.f32 %fa27, %ft27, %fsc1, %fa27; fma.rn.f32 %fa28, %ft28, %fsc0, %fa28; fma.rn.f32 %fa29, %ft29, %fsc0, %fa29; fma.rn.f32 %fa30, %ft30, %fsc1, %fa30; fma.rn.f32 %fa31, %ft31, %fsc1, %fa31;
    add.u64 %rd_ta, %rd_da, 4; add.u64 %rd_tb, %rd_db, 4;
    wgmma.fence.sync.aligned;
    wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 {%ft0,%ft1,%ft2,%ft3,%ft4,%ft5,%ft6,%ft7,%ft8,%ft9,%ft10,%ft11,%ft12,%ft13,%ft14,%ft15,%ft16,%ft17,%ft18,%ft19,%ft20,%ft21,%ft22,%ft23,%ft24,%ft25,%ft26,%ft27,%ft28,%ft29,%ft30,%ft31}, %rd_ta, %rd_tb, 0, 1, 1;
    wgmma.commit_group.sync.aligned;
    wgmma.wait_group.sync.aligned 1;
    fma.rn.f32 %fa32, %ft32, %fsc0, %fa32; fma.rn.f32 %fa33, %ft33, %fsc0, %fa33; fma.rn.f32 %fa34, %ft34, %fsc1, %fa34; fma.rn.f32 %fa35, %ft35, %fsc1, %fa35; fma.rn.f32 %fa36, %ft36, %fsc0, %fa36; fma.rn.f32 %fa37, %ft37, %fsc0, %fa37; fma.rn.f32 %fa38, %ft38, %fsc1, %fa38; fma.rn.f32 %fa39, %ft39, %fsc1, %fa39;
    fma.rn.f32 %fa40, %ft40, %fsc0, %fa40; fma.rn.f32 %fa41, %ft41, %fsc0, %fa41; fma.rn.f32 %fa42, %ft42, %fsc1, %fa42; fma.rn.f32 %fa43, %ft43, %fsc1, %fa43; fma.rn.f32 %fa44, %ft44, %fsc0, %fa44; fma.rn.f32 %fa45, %ft45, %fsc0, %fa45; fma.rn.f32 %fa46, %ft46, %fsc1, %fa46; fma.rn.f32 %fa47, %ft47, %fsc1, %fa47;
    fma.rn.f32 %fa48, %ft48, %fsc0, %fa48; fma.rn.f32 %fa49, %ft49, %fsc0, %fa49; fma.rn.f32 %fa50, %ft50, %fsc1, %fa50; fma.rn.f32 %fa51, %ft51, %fsc1, %fa51; fma.rn.f32 %fa52, %ft52, %fsc0, %fa52; fma.rn.f32 %fa53, %ft53, %fsc0, %fa53; fma.rn.f32 %fa54, %ft54, %fsc1, %fa54; fma.rn.f32 %fa55, %ft55, %fsc1, %fa55;
    fma.rn.f32 %fa56, %ft56, %fsc0, %fa56; fma.rn.f32 %fa57, %ft57, %fsc0, %fa57; fma.rn.f32 %fa58, %ft58, %fsc1, %fa58; fma.rn.f32 %fa59, %ft59, %fsc1, %fa59; fma.rn.f32 %fa60, %ft60, %fsc0, %fa60; fma.rn.f32 %fa61, %ft61, %fsc0, %fa61; fma.rn.f32 %fa62, %ft62, %fsc1, %fa62; fma.rn.f32 %fa63, %ft63, %fsc1, %fa63;
    add.u64 %rd_ta, %rd_da, 4; add.u64 %rd_tb, %rd_db, 516;
    wgmma.fence.sync.aligned;
    wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 {%ft32,%ft33,%ft34,%ft35,%ft36,%ft37,%ft38,%ft39,%ft40,%ft41,%ft42,%ft43,%ft44,%ft45,%ft46,%ft47,%ft48,%ft49,%ft50,%ft51,%ft52,%ft53,%ft54,%ft55,%ft56,%ft57,%ft58,%ft59,%ft60,%ft61,%ft62,%ft63}, %rd_ta, %rd_tb, 0, 1, 1;
    wgmma.commit_group.sync.aligned;
    mul.rn.f32 %fsc0, %fx2, %fws; mul.rn.f32 %fsc1, %fy2, %fws;
    wgmma.wait_group.sync.aligned 1;
    fma.rn.f32 %fa0, %ft0, %fsc0, %fa0; fma.rn.f32 %fa1, %ft1, %fsc0, %fa1; fma.rn.f32 %fa2, %ft2, %fsc1, %fa2; fma.rn.f32 %fa3, %ft3, %fsc1, %fa3; fma.rn.f32 %fa4, %ft4, %fsc0, %fa4; fma.rn.f32 %fa5, %ft5, %fsc0, %fa5; fma.rn.f32 %fa6, %ft6, %fsc1, %fa6; fma.rn.f32 %fa7, %ft7, %fsc1, %fa7;
    fma.rn.f32 %fa8, %ft8, %fsc0, %fa8; fma.rn.f32 %fa9, %ft9, %fsc0, %fa9; fma.rn.f32 %fa10, %ft10, %fsc1, %fa10; fma.rn.f32 %fa11, %ft11, %fsc1, %fa11; fma.rn.f32 %fa12, %ft12, %fsc0, %fa12; fma.rn.f32 %fa13, %ft13, %fsc0, %fa13; fma.rn.f32 %fa14, %ft14, %fsc1, %fa14; fma.rn.f32 %fa15, %ft15, %fsc1, %fa15;
    fma.rn.f32 %fa16, %ft16, %fsc0, %fa16; fma.rn.f32 %fa17, %ft17, %fsc0, %fa17; fma.rn.f32 %fa18, %ft18, %fsc1, %fa18; fma.rn.f32 %fa19, %ft19, %fsc1, %fa19; fma.rn.f32 %fa20, %ft20, %fsc0, %fa20; fma.rn.f32 %fa21, %ft21, %fsc0, %fa21; fma.rn.f32 %fa22, %ft22, %fsc1, %fa22; fma.rn.f32 %fa23, %ft23, %fsc1, %fa23;
    fma.rn.f32 %fa24, %ft24, %fsc0, %fa24; fma.rn.f32 %fa25, %ft25, %fsc0, %fa25; fma.rn.f32 %fa26, %ft26, %fsc1, %fa26; fma.rn.f32 %fa27, %ft27, %fsc1, %fa27; fma.rn.f32 %fa28, %ft28, %fsc0, %fa28; fma.rn.f32 %fa29, %ft29, %fsc0, %fa29; fma.rn.f32 %fa30, %ft30, %fsc1, %fa30; fma.rn.f32 %fa31, %ft31, %fsc1, %fa31;
    add.u64 %rd_ta, %rd_da, 6; add.u64 %rd_tb, %rd_db, 6;
    wgmma.fence.sync.aligned;
    wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 {%ft0,%ft1,%ft2,%ft3,%ft4,%ft5,%ft6,%ft7,%ft8,%ft9,%ft10,%ft11,%ft12,%ft13,%ft14,%ft15,%ft16,%ft17,%ft18,%ft19,%ft20,%ft21,%ft22,%ft23,%ft24,%ft25,%ft26,%ft27,%ft28,%ft29,%ft30,%ft31}, %rd_ta, %rd_tb, 0, 1, 1;
    wgmma.commit_group.sync.aligned;
    wgmma.wait_group.sync.aligned 1;
    fma.rn.f32 %fa32, %ft32, %fsc0, %fa32; fma.rn.f32 %fa33, %ft33, %fsc0, %fa33; fma.rn.f32 %fa34, %ft34, %fsc1, %fa34; fma.rn.f32 %fa35, %ft35, %fsc1, %fa35; fma.rn.f32 %fa36, %ft36, %fsc0, %fa36; fma.rn.f32 %fa37, %ft37, %fsc0, %fa37; fma.rn.f32 %fa38, %ft38, %fsc1, %fa38; fma.rn.f32 %fa39, %ft39, %fsc1, %fa39;
    fma.rn.f32 %fa40, %ft40, %fsc0, %fa40; fma.rn.f32 %fa41, %ft41, %fsc0, %fa41; fma.rn.f32 %fa42, %ft42, %fsc1, %fa42; fma.rn.f32 %fa43, %ft43, %fsc1, %fa43; fma.rn.f32 %fa44, %ft44, %fsc0, %fa44; fma.rn.f32 %fa45, %ft45, %fsc0, %fa45; fma.rn.f32 %fa46, %ft46, %fsc1, %fa46; fma.rn.f32 %fa47, %ft47, %fsc1, %fa47;
    fma.rn.f32 %fa48, %ft48, %fsc0, %fa48; fma.rn.f32 %fa49, %ft49, %fsc0, %fa49; fma.rn.f32 %fa50, %ft50, %fsc1, %fa50; fma.rn.f32 %fa51, %ft51, %fsc1, %fa51; fma.rn.f32 %fa52, %ft52, %fsc0, %fa52; fma.rn.f32 %fa53, %ft53, %fsc0, %fa53; fma.rn.f32 %fa54, %ft54, %fsc1, %fa54; fma.rn.f32 %fa55, %ft55, %fsc1, %fa55;
    fma.rn.f32 %fa56, %ft56, %fsc0, %fa56; fma.rn.f32 %fa57, %ft57, %fsc0, %fa57; fma.rn.f32 %fa58, %ft58, %fsc1, %fa58; fma.rn.f32 %fa59, %ft59, %fsc1, %fa59; fma.rn.f32 %fa60, %ft60, %fsc0, %fa60; fma.rn.f32 %fa61, %ft61, %fsc0, %fa61; fma.rn.f32 %fa62, %ft62, %fsc1, %fa62; fma.rn.f32 %fa63, %ft63, %fsc1, %fa63;
    add.u64 %rd_ta, %rd_da, 6; add.u64 %rd_tb, %rd_db, 518;
    wgmma.fence.sync.aligned;
    wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 {%ft32,%ft33,%ft34,%ft35,%ft36,%ft37,%ft38,%ft39,%ft40,%ft41,%ft42,%ft43,%ft44,%ft45,%ft46,%ft47,%ft48,%ft49,%ft50,%ft51,%ft52,%ft53,%ft54,%ft55,%ft56,%ft57,%ft58,%ft59,%ft60,%ft61,%ft62,%ft63}, %rd_ta, %rd_tb, 0, 1, 1;
    wgmma.commit_group.sync.aligned;
    mul.rn.f32 %fsc0, %fx3, %fws; mul.rn.f32 %fsc1, %fy3, %fws;
    wgmma.wait_group.sync.aligned 1;
    fma.rn.f32 %fa0, %ft0, %fsc0, %fa0; fma.rn.f32 %fa1, %ft1, %fsc0, %fa1; fma.rn.f32 %fa2, %ft2, %fsc1, %fa2; fma.rn.f32 %fa3, %ft3, %fsc1, %fa3; fma.rn.f32 %fa4, %ft4, %fsc0, %fa4; fma.rn.f32 %fa5, %ft5, %fsc0, %fa5; fma.rn.f32 %fa6, %ft6, %fsc1, %fa6; fma.rn.f32 %fa7, %ft7, %fsc1, %fa7;
    fma.rn.f32 %fa8, %ft8, %fsc0, %fa8; fma.rn.f32 %fa9, %ft9, %fsc0, %fa9; fma.rn.f32 %fa10, %ft10, %fsc1, %fa10; fma.rn.f32 %fa11, %ft11, %fsc1, %fa11; fma.rn.f32 %fa12, %ft12, %fsc0, %fa12; fma.rn.f32 %fa13, %ft13, %fsc0, %fa13; fma.rn.f32 %fa14, %ft14, %fsc1, %fa14; fma.rn.f32 %fa15, %ft15, %fsc1, %fa15;
    fma.rn.f32 %fa16, %ft16, %fsc0, %fa16; fma.rn.f32 %fa17, %ft17, %fsc0, %fa17; fma.rn.f32 %fa18, %ft18, %fsc1, %fa18; fma.rn.f32 %fa19, %ft19, %fsc1, %fa19; fma.rn.f32 %fa20, %ft20, %fsc0, %fa20; fma.rn.f32 %fa21, %ft21, %fsc0, %fa21; fma.rn.f32 %fa22, %ft22, %fsc1, %fa22; fma.rn.f32 %fa23, %ft23, %fsc1, %fa23;
    fma.rn.f32 %fa24, %ft24, %fsc0, %fa24; fma.rn.f32 %fa25, %ft25, %fsc0, %fa25; fma.rn.f32 %fa26, %ft26, %fsc1, %fa26; fma.rn.f32 %fa27, %ft27, %fsc1, %fa27; fma.rn.f32 %fa28, %ft28, %fsc0, %fa28; fma.rn.f32 %fa29, %ft29, %fsc0, %fa29; fma.rn.f32 %fa30, %ft30, %fsc1, %fa30; fma.rn.f32 %fa31, %ft31, %fsc1, %fa31;
    wgmma.wait_group.sync.aligned 0;
    fma.rn.f32 %fa32, %ft32, %fsc0, %fa32; fma.rn.f32 %fa33, %ft33, %fsc0, %fa33; fma.rn.f32 %fa34, %ft34, %fsc1, %fa34; fma.rn.f32 %fa35, %ft35, %fsc1, %fa35; fma.rn.f32 %fa36, %ft36, %fsc0, %fa36; fma.rn.f32 %fa37, %ft37, %fsc0, %fa37; fma.rn.f32 %fa38, %ft38, %fsc1, %fa38; fma.rn.f32 %fa39, %ft39, %fsc1, %fa39;
    fma.rn.f32 %fa40, %ft40, %fsc0, %fa40; fma.rn.f32 %fa41, %ft41, %fsc0, %fa41; fma.rn.f32 %fa42, %ft42, %fsc1, %fa42; fma.rn.f32 %fa43, %ft43, %fsc1, %fa43; fma.rn.f32 %fa44, %ft44, %fsc0, %fa44; fma.rn.f32 %fa45, %ft45, %fsc0, %fa45; fma.rn.f32 %fa46, %ft46, %fsc1, %fa46; fma.rn.f32 %fa47, %ft47, %fsc1, %fa47;
    fma.rn.f32 %fa48, %ft48, %fsc0, %fa48; fma.rn.f32 %fa49, %ft49, %fsc0, %fa49; fma.rn.f32 %fa50, %ft50, %fsc1, %fa50; fma.rn.f32 %fa51, %ft51, %fsc1, %fa51; fma.rn.f32 %fa52, %ft52, %fsc0, %fa52; fma.rn.f32 %fa53, %ft53, %fsc0, %fa53; fma.rn.f32 %fa54, %ft54, %fsc1, %fa54; fma.rn.f32 %fa55, %ft55, %fsc1, %fa55;
    fma.rn.f32 %fa56, %ft56, %fsc0, %fa56; fma.rn.f32 %fa57, %ft57, %fsc0, %fa57; fma.rn.f32 %fa58, %ft58, %fsc1, %fa58; fma.rn.f32 %fa59, %ft59, %fsc1, %fa59; fma.rn.f32 %fa60, %ft60, %fsc0, %fa60; fma.rn.f32 %fa61, %ft61, %fsc0, %fa61; fma.rn.f32 %fa62, %ft62, %fsc1, %fa62; fma.rn.f32 %fa63, %ft63, %fsc1, %fa63;
    add.u32 %r28, %r28, 1;
    add.u32 %r39, %r39, 1;
    setp.eq.u32 %p10, %r39, 3;
    selp.u32 %r39, 0, %r39, %p10;
    setp.lt.u32 %p2, %r28, %r15;
    @%p2 bra L_MDF3PP_KB;
    // SMEM-coalesced 272B/row cache-streaming FP16 epilogue (clamped [-65504, 65504])
    bar.sync 0;
    mov.u64 %rd10, s_dyn;
    mul.lo.u32 %r28, %r23, 272; shl.b32 %r29, %r5, 2; add.u32 %r28, %r28, %r29;
    cvt.u64.u32 %rd14, %r28; add.u64 %rd14, %rd10, %rd14;
    add.u64 %rd15, %rd14, 2176;
    @%p0 mul.rn.f32 %fx0, %fa0, %fwt0; @%p0 max.f32 %fx0, %fx0, 0fC77FE000; @%p0 min.f32 %fx0, %fx0, 0f477FE000; @%p0 mul.rn.f32 %fx1, %fa1, %fwt0; @%p0 max.f32 %fx1, %fx1, 0fC77FE000; @%p0 min.f32 %fx1, %fx1, 0f477FE000; @%p0 cvt.rn.f16x2.f32 %hb0, %fx1, %fx0; @%p0 st.shared.b32 [%rd14 +   0], %hb0;
    @%p1 mul.rn.f32 %fx2, %fa2, %fwt1; @%p1 max.f32 %fx2, %fx2, 0fC77FE000; @%p1 min.f32 %fx2, %fx2, 0f477FE000; @%p1 mul.rn.f32 %fx3, %fa3, %fwt1; @%p1 max.f32 %fx3, %fx3, 0fC77FE000; @%p1 min.f32 %fx3, %fx3, 0f477FE000; @%p1 cvt.rn.f16x2.f32 %hb1, %fx3, %fx2; @%p1 st.shared.b32 [%rd15 +   0], %hb1;
    @%p0 mul.rn.f32 %fx0, %fa4, %fwt0; @%p0 max.f32 %fx0, %fx0, 0fC77FE000; @%p0 min.f32 %fx0, %fx0, 0f477FE000; @%p0 mul.rn.f32 %fx1, %fa5, %fwt0; @%p0 max.f32 %fx1, %fx1, 0fC77FE000; @%p0 min.f32 %fx1, %fx1, 0f477FE000; @%p0 cvt.rn.f16x2.f32 %hb0, %fx1, %fx0; @%p0 st.shared.b32 [%rd14 +  16], %hb0;
    @%p1 mul.rn.f32 %fx2, %fa6, %fwt1; @%p1 max.f32 %fx2, %fx2, 0fC77FE000; @%p1 min.f32 %fx2, %fx2, 0f477FE000; @%p1 mul.rn.f32 %fx3, %fa7, %fwt1; @%p1 max.f32 %fx3, %fx3, 0fC77FE000; @%p1 min.f32 %fx3, %fx3, 0f477FE000; @%p1 cvt.rn.f16x2.f32 %hb1, %fx3, %fx2; @%p1 st.shared.b32 [%rd15 +  16], %hb1;
    @%p0 mul.rn.f32 %fx0, %fa8, %fwt0; @%p0 max.f32 %fx0, %fx0, 0fC77FE000; @%p0 min.f32 %fx0, %fx0, 0f477FE000; @%p0 mul.rn.f32 %fx1, %fa9, %fwt0; @%p0 max.f32 %fx1, %fx1, 0fC77FE000; @%p0 min.f32 %fx1, %fx1, 0f477FE000; @%p0 cvt.rn.f16x2.f32 %hb0, %fx1, %fx0; @%p0 st.shared.b32 [%rd14 +  32], %hb0;
    @%p1 mul.rn.f32 %fx2, %fa10, %fwt1; @%p1 max.f32 %fx2, %fx2, 0fC77FE000; @%p1 min.f32 %fx2, %fx2, 0f477FE000; @%p1 mul.rn.f32 %fx3, %fa11, %fwt1; @%p1 max.f32 %fx3, %fx3, 0fC77FE000; @%p1 min.f32 %fx3, %fx3, 0f477FE000; @%p1 cvt.rn.f16x2.f32 %hb1, %fx3, %fx2; @%p1 st.shared.b32 [%rd15 +  32], %hb1;
    @%p0 mul.rn.f32 %fx0, %fa12, %fwt0; @%p0 max.f32 %fx0, %fx0, 0fC77FE000; @%p0 min.f32 %fx0, %fx0, 0f477FE000; @%p0 mul.rn.f32 %fx1, %fa13, %fwt0; @%p0 max.f32 %fx1, %fx1, 0fC77FE000; @%p0 min.f32 %fx1, %fx1, 0f477FE000; @%p0 cvt.rn.f16x2.f32 %hb0, %fx1, %fx0; @%p0 st.shared.b32 [%rd14 +  48], %hb0;
    @%p1 mul.rn.f32 %fx2, %fa14, %fwt1; @%p1 max.f32 %fx2, %fx2, 0fC77FE000; @%p1 min.f32 %fx2, %fx2, 0f477FE000; @%p1 mul.rn.f32 %fx3, %fa15, %fwt1; @%p1 max.f32 %fx3, %fx3, 0fC77FE000; @%p1 min.f32 %fx3, %fx3, 0f477FE000; @%p1 cvt.rn.f16x2.f32 %hb1, %fx3, %fx2; @%p1 st.shared.b32 [%rd15 +  48], %hb1;
    @%p0 mul.rn.f32 %fx0, %fa16, %fwt0; @%p0 max.f32 %fx0, %fx0, 0fC77FE000; @%p0 min.f32 %fx0, %fx0, 0f477FE000; @%p0 mul.rn.f32 %fx1, %fa17, %fwt0; @%p0 max.f32 %fx1, %fx1, 0fC77FE000; @%p0 min.f32 %fx1, %fx1, 0f477FE000; @%p0 cvt.rn.f16x2.f32 %hb0, %fx1, %fx0; @%p0 st.shared.b32 [%rd14 +  64], %hb0;
    @%p1 mul.rn.f32 %fx2, %fa18, %fwt1; @%p1 max.f32 %fx2, %fx2, 0fC77FE000; @%p1 min.f32 %fx2, %fx2, 0f477FE000; @%p1 mul.rn.f32 %fx3, %fa19, %fwt1; @%p1 max.f32 %fx3, %fx3, 0fC77FE000; @%p1 min.f32 %fx3, %fx3, 0f477FE000; @%p1 cvt.rn.f16x2.f32 %hb1, %fx3, %fx2; @%p1 st.shared.b32 [%rd15 +  64], %hb1;
    @%p0 mul.rn.f32 %fx0, %fa20, %fwt0; @%p0 max.f32 %fx0, %fx0, 0fC77FE000; @%p0 min.f32 %fx0, %fx0, 0f477FE000; @%p0 mul.rn.f32 %fx1, %fa21, %fwt0; @%p0 max.f32 %fx1, %fx1, 0fC77FE000; @%p0 min.f32 %fx1, %fx1, 0f477FE000; @%p0 cvt.rn.f16x2.f32 %hb0, %fx1, %fx0; @%p0 st.shared.b32 [%rd14 +  80], %hb0;
    @%p1 mul.rn.f32 %fx2, %fa22, %fwt1; @%p1 max.f32 %fx2, %fx2, 0fC77FE000; @%p1 min.f32 %fx2, %fx2, 0f477FE000; @%p1 mul.rn.f32 %fx3, %fa23, %fwt1; @%p1 max.f32 %fx3, %fx3, 0fC77FE000; @%p1 min.f32 %fx3, %fx3, 0f477FE000; @%p1 cvt.rn.f16x2.f32 %hb1, %fx3, %fx2; @%p1 st.shared.b32 [%rd15 +  80], %hb1;
    @%p0 mul.rn.f32 %fx0, %fa24, %fwt0; @%p0 max.f32 %fx0, %fx0, 0fC77FE000; @%p0 min.f32 %fx0, %fx0, 0f477FE000; @%p0 mul.rn.f32 %fx1, %fa25, %fwt0; @%p0 max.f32 %fx1, %fx1, 0fC77FE000; @%p0 min.f32 %fx1, %fx1, 0f477FE000; @%p0 cvt.rn.f16x2.f32 %hb0, %fx1, %fx0; @%p0 st.shared.b32 [%rd14 +  96], %hb0;
    @%p1 mul.rn.f32 %fx2, %fa26, %fwt1; @%p1 max.f32 %fx2, %fx2, 0fC77FE000; @%p1 min.f32 %fx2, %fx2, 0f477FE000; @%p1 mul.rn.f32 %fx3, %fa27, %fwt1; @%p1 max.f32 %fx3, %fx3, 0fC77FE000; @%p1 min.f32 %fx3, %fx3, 0f477FE000; @%p1 cvt.rn.f16x2.f32 %hb1, %fx3, %fx2; @%p1 st.shared.b32 [%rd15 +  96], %hb1;
    @%p0 mul.rn.f32 %fx0, %fa28, %fwt0; @%p0 max.f32 %fx0, %fx0, 0fC77FE000; @%p0 min.f32 %fx0, %fx0, 0f477FE000; @%p0 mul.rn.f32 %fx1, %fa29, %fwt0; @%p0 max.f32 %fx1, %fx1, 0fC77FE000; @%p0 min.f32 %fx1, %fx1, 0f477FE000; @%p0 cvt.rn.f16x2.f32 %hb0, %fx1, %fx0; @%p0 st.shared.b32 [%rd14 + 112], %hb0;
    @%p1 mul.rn.f32 %fx2, %fa30, %fwt1; @%p1 max.f32 %fx2, %fx2, 0fC77FE000; @%p1 min.f32 %fx2, %fx2, 0f477FE000; @%p1 mul.rn.f32 %fx3, %fa31, %fwt1; @%p1 max.f32 %fx3, %fx3, 0fC77FE000; @%p1 min.f32 %fx3, %fx3, 0f477FE000; @%p1 cvt.rn.f16x2.f32 %hb1, %fx3, %fx2; @%p1 st.shared.b32 [%rd15 + 112], %hb1;
    @%p0 mul.rn.f32 %fx0, %fa32, %fwt0; @%p0 max.f32 %fx0, %fx0, 0fC77FE000; @%p0 min.f32 %fx0, %fx0, 0f477FE000; @%p0 mul.rn.f32 %fx1, %fa33, %fwt0; @%p0 max.f32 %fx1, %fx1, 0fC77FE000; @%p0 min.f32 %fx1, %fx1, 0f477FE000; @%p0 cvt.rn.f16x2.f32 %hb0, %fx1, %fx0; @%p0 st.shared.b32 [%rd14 + 128], %hb0;
    @%p1 mul.rn.f32 %fx2, %fa34, %fwt1; @%p1 max.f32 %fx2, %fx2, 0fC77FE000; @%p1 min.f32 %fx2, %fx2, 0f477FE000; @%p1 mul.rn.f32 %fx3, %fa35, %fwt1; @%p1 max.f32 %fx3, %fx3, 0fC77FE000; @%p1 min.f32 %fx3, %fx3, 0f477FE000; @%p1 cvt.rn.f16x2.f32 %hb1, %fx3, %fx2; @%p1 st.shared.b32 [%rd15 + 128], %hb1;
    @%p0 mul.rn.f32 %fx0, %fa36, %fwt0; @%p0 max.f32 %fx0, %fx0, 0fC77FE000; @%p0 min.f32 %fx0, %fx0, 0f477FE000; @%p0 mul.rn.f32 %fx1, %fa37, %fwt0; @%p0 max.f32 %fx1, %fx1, 0fC77FE000; @%p0 min.f32 %fx1, %fx1, 0f477FE000; @%p0 cvt.rn.f16x2.f32 %hb0, %fx1, %fx0; @%p0 st.shared.b32 [%rd14 + 144], %hb0;
    @%p1 mul.rn.f32 %fx2, %fa38, %fwt1; @%p1 max.f32 %fx2, %fx2, 0fC77FE000; @%p1 min.f32 %fx2, %fx2, 0f477FE000; @%p1 mul.rn.f32 %fx3, %fa39, %fwt1; @%p1 max.f32 %fx3, %fx3, 0fC77FE000; @%p1 min.f32 %fx3, %fx3, 0f477FE000; @%p1 cvt.rn.f16x2.f32 %hb1, %fx3, %fx2; @%p1 st.shared.b32 [%rd15 + 144], %hb1;
    @%p0 mul.rn.f32 %fx0, %fa40, %fwt0; @%p0 max.f32 %fx0, %fx0, 0fC77FE000; @%p0 min.f32 %fx0, %fx0, 0f477FE000; @%p0 mul.rn.f32 %fx1, %fa41, %fwt0; @%p0 max.f32 %fx1, %fx1, 0fC77FE000; @%p0 min.f32 %fx1, %fx1, 0f477FE000; @%p0 cvt.rn.f16x2.f32 %hb0, %fx1, %fx0; @%p0 st.shared.b32 [%rd14 + 160], %hb0;
    @%p1 mul.rn.f32 %fx2, %fa42, %fwt1; @%p1 max.f32 %fx2, %fx2, 0fC77FE000; @%p1 min.f32 %fx2, %fx2, 0f477FE000; @%p1 mul.rn.f32 %fx3, %fa43, %fwt1; @%p1 max.f32 %fx3, %fx3, 0fC77FE000; @%p1 min.f32 %fx3, %fx3, 0f477FE000; @%p1 cvt.rn.f16x2.f32 %hb1, %fx3, %fx2; @%p1 st.shared.b32 [%rd15 + 160], %hb1;
    @%p0 mul.rn.f32 %fx0, %fa44, %fwt0; @%p0 max.f32 %fx0, %fx0, 0fC77FE000; @%p0 min.f32 %fx0, %fx0, 0f477FE000; @%p0 mul.rn.f32 %fx1, %fa45, %fwt0; @%p0 max.f32 %fx1, %fx1, 0fC77FE000; @%p0 min.f32 %fx1, %fx1, 0f477FE000; @%p0 cvt.rn.f16x2.f32 %hb0, %fx1, %fx0; @%p0 st.shared.b32 [%rd14 + 176], %hb0;
    @%p1 mul.rn.f32 %fx2, %fa46, %fwt1; @%p1 max.f32 %fx2, %fx2, 0fC77FE000; @%p1 min.f32 %fx2, %fx2, 0f477FE000; @%p1 mul.rn.f32 %fx3, %fa47, %fwt1; @%p1 max.f32 %fx3, %fx3, 0fC77FE000; @%p1 min.f32 %fx3, %fx3, 0f477FE000; @%p1 cvt.rn.f16x2.f32 %hb1, %fx3, %fx2; @%p1 st.shared.b32 [%rd15 + 176], %hb1;
    @%p0 mul.rn.f32 %fx0, %fa48, %fwt0; @%p0 max.f32 %fx0, %fx0, 0fC77FE000; @%p0 min.f32 %fx0, %fx0, 0f477FE000; @%p0 mul.rn.f32 %fx1, %fa49, %fwt0; @%p0 max.f32 %fx1, %fx1, 0fC77FE000; @%p0 min.f32 %fx1, %fx1, 0f477FE000; @%p0 cvt.rn.f16x2.f32 %hb0, %fx1, %fx0; @%p0 st.shared.b32 [%rd14 + 192], %hb0;
    @%p1 mul.rn.f32 %fx2, %fa50, %fwt1; @%p1 max.f32 %fx2, %fx2, 0fC77FE000; @%p1 min.f32 %fx2, %fx2, 0f477FE000; @%p1 mul.rn.f32 %fx3, %fa51, %fwt1; @%p1 max.f32 %fx3, %fx3, 0fC77FE000; @%p1 min.f32 %fx3, %fx3, 0f477FE000; @%p1 cvt.rn.f16x2.f32 %hb1, %fx3, %fx2; @%p1 st.shared.b32 [%rd15 + 192], %hb1;
    @%p0 mul.rn.f32 %fx0, %fa52, %fwt0; @%p0 max.f32 %fx0, %fx0, 0fC77FE000; @%p0 min.f32 %fx0, %fx0, 0f477FE000; @%p0 mul.rn.f32 %fx1, %fa53, %fwt0; @%p0 max.f32 %fx1, %fx1, 0fC77FE000; @%p0 min.f32 %fx1, %fx1, 0f477FE000; @%p0 cvt.rn.f16x2.f32 %hb0, %fx1, %fx0; @%p0 st.shared.b32 [%rd14 + 208], %hb0;
    @%p1 mul.rn.f32 %fx2, %fa54, %fwt1; @%p1 max.f32 %fx2, %fx2, 0fC77FE000; @%p1 min.f32 %fx2, %fx2, 0f477FE000; @%p1 mul.rn.f32 %fx3, %fa55, %fwt1; @%p1 max.f32 %fx3, %fx3, 0fC77FE000; @%p1 min.f32 %fx3, %fx3, 0f477FE000; @%p1 cvt.rn.f16x2.f32 %hb1, %fx3, %fx2; @%p1 st.shared.b32 [%rd15 + 208], %hb1;
    @%p0 mul.rn.f32 %fx0, %fa56, %fwt0; @%p0 max.f32 %fx0, %fx0, 0fC77FE000; @%p0 min.f32 %fx0, %fx0, 0f477FE000; @%p0 mul.rn.f32 %fx1, %fa57, %fwt0; @%p0 max.f32 %fx1, %fx1, 0fC77FE000; @%p0 min.f32 %fx1, %fx1, 0f477FE000; @%p0 cvt.rn.f16x2.f32 %hb0, %fx1, %fx0; @%p0 st.shared.b32 [%rd14 + 224], %hb0;
    @%p1 mul.rn.f32 %fx2, %fa58, %fwt1; @%p1 max.f32 %fx2, %fx2, 0fC77FE000; @%p1 min.f32 %fx2, %fx2, 0f477FE000; @%p1 mul.rn.f32 %fx3, %fa59, %fwt1; @%p1 max.f32 %fx3, %fx3, 0fC77FE000; @%p1 min.f32 %fx3, %fx3, 0f477FE000; @%p1 cvt.rn.f16x2.f32 %hb1, %fx3, %fx2; @%p1 st.shared.b32 [%rd15 + 224], %hb1;
    @%p0 mul.rn.f32 %fx0, %fa60, %fwt0; @%p0 max.f32 %fx0, %fx0, 0fC77FE000; @%p0 min.f32 %fx0, %fx0, 0f477FE000; @%p0 mul.rn.f32 %fx1, %fa61, %fwt0; @%p0 max.f32 %fx1, %fx1, 0fC77FE000; @%p0 min.f32 %fx1, %fx1, 0f477FE000; @%p0 cvt.rn.f16x2.f32 %hb0, %fx1, %fx0; @%p0 st.shared.b32 [%rd14 + 240], %hb0;
    @%p1 mul.rn.f32 %fx2, %fa62, %fwt1; @%p1 max.f32 %fx2, %fx2, 0fC77FE000; @%p1 min.f32 %fx2, %fx2, 0f477FE000; @%p1 mul.rn.f32 %fx3, %fa63, %fwt1; @%p1 max.f32 %fx3, %fx3, 0fC77FE000; @%p1 min.f32 %fx3, %fx3, 0f477FE000; @%p1 cvt.rn.f16x2.f32 %hb1, %fx3, %fx2; @%p1 st.shared.b32 [%rd15 + 240], %hb1;
    bar.sync 0;
    griddepcontrol.launch_dependents;
    shr.u32 %r28, %r0, 4;
    and.b32 %r29, %r0, 15; shl.b32 %r30, %r29, 4;
    shl.b32 %r31, %r6, 1; add.u32 %r31, %r31, %r30; cvt.u64.u32 %rd16, %r31; add.u64 %rd16, %rd5, %rd16;
    mul.lo.u32 %r32, %r28, 272; add.u32 %r32, %r32, %r30; cvt.u64.u32 %rd17, %r32; add.u64 %rd17, %rd10, %rd17;
    mov.u32 %r33, %r28;
L_MDF3PP_FLUSH:
    setp.ge.u32 %p2, %r33, %r37;
    @%p2 bra L_MDF3PP_EXIT;
    cvt.u64.u32 %rd18, %r33; shl.b64 %rd18, %rd18, 2; add.u64 %rd18, %rd_stok, %rd18; ld.shared.u32 %r34, [%rd18];
    ld.shared.v4.u32 {%r35, %r36, %r38, %r39}, [%rd17];
    mul.wide.u32 %rd19, %r34, %r11; shl.b64 %rd19, %rd19, 1; add.u64 %rd19, %rd16, %rd19;
    st.global.cs.v4.u32 [%rd19], {%r35, %r36, %r38, %r39};
    add.u32 %r33, %r33, 8; add.u64 %rd17, %rd17, 2176;
    bra L_MDF3PP_FLUSH;
L_MDF3PP_EXIT:
    ret;
}

// ============================================================================
// 6. q4_moe_reduce8_fp16_f32
//    Vectorized v2.u32 (4 FP16/thread = 512 cols/CTA) 8-way MoE output reduction.
//    Sums in exact ascending k=0..7 order with explicit add.rn.f32.
//    Grid: (H/512, M, 1), Block: (128, 1, 1).
// ============================================================================
.visible .entry q4_moe_reduce8_fp16_f32(
    .param .u64 p_tmp_fp16,
    .param .u64 p_y,
    .param .u32 p_H
)
{
    .reg .pred %p0;
    .reg .b16  %h<4>;
    .reg .u32  %r<8>;
    .reg .u64  %rd<8>;
    .reg .f32  %fa<4>, %fb<4>;
    ld.param.u64 %rd0, [p_tmp_fp16];
    ld.param.u64 %rd1, [p_y];
    ld.param.u32 %r0,  [p_H];
    mov.u32 %r1, %ctaid.x; shl.b32 %r1, %r1, 9; mov.u32 %r2, %tid.x; shl.b32 %r2, %r2, 2; add.u32 %r1, %r1, %r2;
    setp.ge.u32 %p0, %r1, %r0;
    @%p0 bra L_MR8F_EXIT;
    mov.u32 %r3, %ctaid.y;
    cvt.u64.u32 %rd2, %r0; shl.b64 %rd2, %rd2, 1;
    shl.b32 %r4, %r3, 3;
    mul.wide.u32 %rd3, %r4, %r0; cvt.u64.u32 %rd4, %r1; add.u64 %rd3, %rd3, %rd4; shl.b64 %rd3, %rd3, 1;
    add.u64 %rd5, %rd0, %rd3;
    mov.f32 %fa0, 0.0; mov.f32 %fa1, 0.0; mov.f32 %fa2, 0.0; mov.f32 %fa3, 0.0;
    mov.u32 %r5, 0;
    griddepcontrol.wait;
L_MR8F_K:
    ld.global.nc.v2.u32 {%r6, %r7}, [%rd5];
    mov.b32 {%h0, %h1}, %r6; cvt.f32.f16 %fb0, %h0; cvt.f32.f16 %fb1, %h1;
    add.rn.f32 %fa0, %fa0, %fb0; add.rn.f32 %fa1, %fa1, %fb1;
    mov.b32 {%h2, %h3}, %r7; cvt.f32.f16 %fb2, %h2; cvt.f32.f16 %fb3, %h3;
    add.rn.f32 %fa2, %fa2, %fb2; add.rn.f32 %fa3, %fa3, %fb3;
    add.u64 %rd5, %rd5, %rd2;
    add.u32 %r5, %r5, 1;
    setp.lt.u32 %p0, %r5, 8;
    @%p0 bra L_MR8F_K;
    griddepcontrol.launch_dependents;
    mul.wide.u32 %rd6, %r3, %r0; add.u64 %rd6, %rd6, %rd4; shl.b64 %rd6, %rd6, 2; add.u64 %rd6, %rd1, %rd6;
    st.global.v4.f32 [%rd6], {%fa0, %fa1, %fa2, %fa3};
L_MR8F_EXIT:
    ret;
}

// ============================================================================
// 5. q4_quant_f32_to_fp8_b32_scalar_f32
//    Fused F32 -> FP8 block-32 activation quantizer + shared-expert scalar gate
//    (H=2048, 64 b32 blocks/token). Eliminates redundant b128 quant pass + second
//    F32 d_block_in HBM read on all 40 MLP layers in b32 prefill.
//    0-ULP bit-identical to q4_quant_f32_to_fp8_fine (sub=4) + b128_scalar dot.
//    Grid: (M, 1, 1), Block: (512, 1, 1). PDL-safe.
// ============================================================================
.visible .entry q4_quant_f32_to_fp8_b32_scalar_f32(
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
    .reg .pred %p<5>;
    .reg .b16  %he<2>;
    .reg .b32  %pk0;
    .reg .u32  %r<18>;
    .reg .u64  %rd<10>;
    .reg .f32  %f<14>;

    ld.param.u64 %rd0, [p_x];
    ld.param.u64 %rd1, [p_xq];
    ld.param.u64 %rd2, [p_xs];
    ld.param.u64 %rd3, [p_w_bf16];
    ld.param.u64 %rd4, [p_out_scalar];
    ld.param.u32 %r0,  [p_M];
    ld.param.u32 %r1,  [p_apply_sigmoid];

    mov.u32 %r2, %ctaid.x;
    setp.ge.u32 %p0, %r2, %r0;
    @%p0 bra L_QFS32_EXIT;

    mov.u32 %r3, %tid.x;
    shr.u32 %r4, %r3, 5;
    and.b32 %r5, %r3, 31;
    shl.b32 %r6, %r3, 2;

    cvt.u64.u32 %rd7, %r6; shl.b64 %rd7, %rd7, 1; add.u64 %rd7, %rd3, %rd7;
    ld.global.nc.v2.u32 {%r8, %r9}, [%rd7];

    shl.b32 %r7, %r2, 11; add.u32 %r7, %r7, %r6;
    cvt.u64.u32 %rd5, %r7;
    shl.b64 %rd6, %rd5, 2; add.u64 %rd6, %rd0, %rd6;
    griddepcontrol.wait;
    ld.global.v4.f32 {%f0, %f1, %f2, %f3}, [%rd6];

    shl.b32 %r10, %r8, 16; mov.b32 %f8, %r10; mul.rn.f32 %f12, %f0, %f8;
    and.b32 %r10, %r8, 0xFFFF0000; mov.b32 %f8, %r10; fma.rn.f32 %f12, %f1, %f8, %f12;
    shl.b32 %r10, %r9, 16; mov.b32 %f8, %r10; fma.rn.f32 %f12, %f2, %f8, %f12;
    and.b32 %r10, %r9, 0xFFFF0000; mov.b32 %f8, %r10; fma.rn.f32 %f12, %f3, %f8, %f12;

    // 1. Exact 0-ULP FP8 block-32 quantization (8 lanes x 4 floats = 32 elems)
    abs.f32 %f4, %f0; abs.f32 %f5, %f1; max.f32 %f4, %f4, %f5;
    abs.f32 %f5, %f2; abs.f32 %f6, %f3; max.f32 %f5, %f5, %f6;
    max.f32 %f4, %f4, %f5;
    shfl.sync.bfly.b32 %f5, %f4, 4, 0x1f, 0xffffffff; max.f32 %f4, %f4, %f5;
    shfl.sync.bfly.b32 %f5, %f4, 2, 0x1f, 0xffffffff; max.f32 %f4, %f4, %f5;
    shfl.sync.bfly.b32 %f5, %f4, 1, 0x1f, 0xffffffff; max.f32 %f4, %f4, %f5;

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

    and.b32 %r14, %r5, 7;
    setp.eq.u32 %p4, %r14, 0;
    @%p4 shl.b32 %r11, %r2, 6;
    @%p4 shl.b32 %r15, %r4, 2;
    @%p4 add.u32 %r11, %r11, %r15;
    @%p4 shr.u32 %r16, %r5, 3;
    @%p4 add.u32 %r11, %r11, %r16;
    @%p4 cvt.u64.u32 %rd8, %r11;
    @%p4 shl.b64 %rd8, %rd8, 2;
    @%p4 add.u64 %rd8, %rd2, %rd8;
    @%p4 st.global.f32 [%rd8], %f5;

    // 2. Reduce scalar dot product across 16 warps -> out_scalar[tok]
    shfl.sync.bfly.b32 %f9, %f12, 16, 0x1f, 0xffffffff; add.rn.f32 %f12, %f12, %f9;
    shfl.sync.bfly.b32 %f9, %f12,  8, 0x1f, 0xffffffff; add.rn.f32 %f12, %f12, %f9;
    shfl.sync.bfly.b32 %f9, %f12,  4, 0x1f, 0xffffffff; add.rn.f32 %f12, %f12, %f9;
    shfl.sync.bfly.b32 %f9, %f12,  2, 0x1f, 0xffffffff; add.rn.f32 %f12, %f12, %f9;
    shfl.sync.bfly.b32 %f9, %f12,  1, 0x1f, 0xffffffff; add.rn.f32 %f12, %f12, %f9;
    setp.eq.u32 %p2, %r5, 0;
    mov.u64 %rd9, s_warp; cvt.u64.u32 %rd8, %r4; shl.b64 %rd8, %rd8, 2; add.u64 %rd9, %rd9, %rd8;
    @%p2 st.shared.f32 [%rd9], %f12;
    bar.sync 0;

    setp.ne.u32 %p3, %r3, 0;
    @%p3 bra L_QFS32_DONE;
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
    @!%p1 bra L_QFS32_ST;
    mul.rn.f32 %f1, %f0, 0fBFB8AA3B; ex2.approx.f32 %f1, %f1; add.rn.f32 %f1, %f1, 1.0; rcp.approx.f32 %f0, %f1;
L_QFS32_ST:
    cvt.u64.u32 %rd8, %r2; shl.b64 %rd8, %rd8, 2; add.u64 %rd8, %rd4, %rd8;
    st.global.f32 [%rd8], %f0;
L_QFS32_DONE:
    griddepcontrol.launch_dependents;
L_QFS32_EXIT:
    ret;
}

// ============================================================================
// 6. q4_wgmma_fp8_moe_gu_swiglu_quant_b32_64_3s_tiled_pp
//    3-CTA/SM (<=168 regs, 40,960 B SMEM) N=64 fused Gate+Up+SwiGLU+b32 quant.
//    Full Gate/Up ping-pong with zero split-N overhead and 2x SM load balance.
//    0-ULP bit-identical to q4_wgmma_fp8_moe_gu_swiglu_quant_b32_128_3s_tiled_pp.
//    Grid: (I/64, max_tiles, 1), Block: 128, DynSMEM: 40,960 B.
// ============================================================================
.visible .entry q4_wgmma_fp8_moe_gu_swiglu_quant_b32_64_3s_tiled_pp(
    .param .u64 p_xq,
    .param .u64 p_xs,
    .param .u64 p_slab,
    .param .u64 p_pairs,
    .param .u64 p_cnt,
    .param .u64 p_act_q,
    .param .u64 p_act_s,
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
    .reg .pred %p<14>, %px<4>;
    .reg .b16  %he<2>;
    .reg .u32  %r<38>, %r_xc, %r_wg, %r_wu, %r_wf, %r_tmp;
    .reg .u64  %rd<18>, %rd_x0, %rd_x1, %rd_x2, %rd_x3, %rd_wg, %rd_wu, %rd_ws16;
    .reg .u64  %rd_dsg, %rd_dsu, %rd_xs0, %rd_xs1, %rd_da0, %rd_db0, %rd_sx0, %rd_kbb;
    .reg .f32  %fg<32>, %fu<32>, %ft<64>, %fx<8>, %fxs0, %fxs1, %fws, %fsc0, %fsc1;
    ld.param.u64 %rd4, [p_cnt];
    mov.u32 %r30, %ctaid.y;
    griddepcontrol.wait;
    ld.global.u32 %r31, [%rd4 + 3072];
    setp.ge.u32 %p0, %r30, %r31;
    @%p0 bra L_MG64_EXIT;
    cvt.u64.u32 %rd7, %r30; shl.b64 %rd7, %rd7, 2; add.u64 %rd7, %rd7, 4096; add.u64 %rd7, %rd4, %rd7;
    ld.global.u32 %r31, [%rd7];
    shr.u32 %r32, %r31, 16;
    and.b32 %r33, %r31, 0xFFFF; shl.b32 %r33, %r33, 6;
    cvt.u64.u32 %rd7, %r32; shl.b64 %rd7, %rd7, 2; add.u64 %rd7, %rd4, %rd7;
    ld.global.u32 %r34, [%rd7];
    ld.global.u32 %r35, [%rd7 + 2048];
    add.u32 %r35, %r35, %r33;
    sub.u32 %r14, %r34, %r33; min.u32 %r14, %r14, 64;
    sub.u32 %r13, %r14, 1;
    ld.param.u64 %rd0, [p_xq];
    ld.param.u64 %rd1, [p_xs];
    ld.param.u64 %rd2, [p_slab];
    ld.param.u64 %rd3, [p_pairs];
    ld.param.u64 %rd6, [p_stride];
    ld.param.u32 %r12, [p_H];
    ld.param.u32 %r11, [p_max_m];
    mov.u32 %r0, %tid.x;
    shr.u32 %r15, %r12, 7;              // bk = H / 128
    shl.b32 %r36, %r15, 2;              // b32 scales/tok = 4 * bk
    and.b32 %r16, %r0, 7;
    shr.u32 %r17, %r0, 3;
    and.b32 %r18, %r17, 7; xor.b32 %r18, %r16, %r18;
    shl.b32 %r19, %r17, 7; shl.b32 %r18, %r18, 4; add.u32 %r19, %r19, %r18;
    shl.b32 %r20, %r16, 4; cvt.u64.u32 %rd9, %r20;
    mov.u32 %r25, %ctaid.x; shl.b32 %r6, %r25, 6; // N_base = bx * 64
    shr.u32 %r26, %r25, 1;                        // scale_row = bx >> 1 (128-row scale block)
    cvt.u64.u32 %rd7, %r32; mul.lo.u64 %rd7, %rd7, %rd6; add.u64 %rd7, %rd2, %rd7;
    ld.param.u32 %r21, [p_off_gw]; cvt.u64.u32 %rd8, %r21; add.u64 %rd_wg, %rd7, %rd8;
    ld.param.u32 %r21, [p_off_gs]; cvt.u64.u32 %rd8, %r21; add.u64 %rd_dsg, %rd7, %rd8;
    ld.param.u32 %r21, [p_off_uw]; cvt.u64.u32 %rd8, %r21; add.u64 %rd_wu, %rd7, %rd8;
    ld.param.u32 %r21, [p_off_us]; cvt.u64.u32 %rd8, %r21; add.u64 %rd_dsu, %rd7, %rd8;
    add.u32 %r22, %r6, %r17; mul.wide.u32 %rd8, %r22, %r12; add.u64 %rd8, %rd8, %rd9;
    add.u64 %rd_wg, %rd_wg, %rd8; add.u64 %rd_wu, %rd_wu, %rd8;
    cvt.u64.u32 %rd_ws16, %r12; shl.b64 %rd_ws16, %rd_ws16, 4;
    mul.wide.u32 %rd8, %r26, %r15; shl.b64 %rd8, %rd8, 2;
    add.u64 %rd_dsg, %rd_dsg, %rd8; add.u64 %rd_dsu, %rd_dsu, %rd8;
    mov.u64 %rd10, s_dyn;
    mul.wide.u32 %rd8, %r32, %r11; shl.b64 %rd8, %rd8, 2; add.u64 %rd8, %rd3, %rd8;
    setp.lt.u32 %p1, %r0, 64;
    @!%p1 bra L_MG64_PT_OK;
    min.u32 %r27, %r0, %r13; add.u32 %r27, %r33, %r27;
    cvt.u64.u32 %rd12, %r27; shl.b64 %rd12, %rd12, 2; add.u64 %rd12, %rd8, %rd12; ld.global.u32 %r27, [%rd12];
    cvt.u64.u32 %rd12, %r0; shl.b64 %rd12, %rd12, 2; add.u64 %rd12, %rd10, %rd12; st.shared.u32 [%rd12], %r27;
L_MG64_PT_OK:
    bar.sync 0;
    setp.lt.u32 %px0, %r17, %r14;
    add.u32 %r21, %r17, 16; setp.lt.u32 %px1, %r21, %r14;
    add.u32 %r21, %r17, 32; setp.lt.u32 %px2, %r21, %r14;
    add.u32 %r21, %r17, 48; setp.lt.u32 %px3, %r21, %r14;
    cvt.u64.u32 %rd12, %r17; shl.b64 %rd12, %rd12, 2; add.u64 %rd12, %rd10, %rd12;
    ld.shared.u32 %r21, [%rd12 +   0]; shr.u32 %r21, %r21, 3; mul.wide.u32 %rd_x0, %r21, %r12; add.u64 %rd_x0, %rd_x0, %rd9; add.u64 %rd_x0, %rd0, %rd_x0;
    ld.shared.u32 %r21, [%rd12 +  64]; shr.u32 %r21, %r21, 3; mul.wide.u32 %rd_x1, %r21, %r12; add.u64 %rd_x1, %rd_x1, %rd9; add.u64 %rd_x1, %rd0, %rd_x1;
    ld.shared.u32 %r21, [%rd12 + 128]; shr.u32 %r21, %r21, 3; mul.wide.u32 %rd_x2, %r21, %r12; add.u64 %rd_x2, %rd_x2, %rd9; add.u64 %rd_x2, %rd0, %rd_x2;
    ld.shared.u32 %r21, [%rd12 + 192]; shr.u32 %r21, %r21, 3; mul.wide.u32 %rd_x3, %r21, %r12; add.u64 %rd_x3, %rd_x3, %rd9; add.u64 %rd_x3, %rd0, %rd_x3;
    shr.u32 %r2, %r0, 5; and.b32 %r3, %r0, 31; shr.u32 %r4, %r3, 2; and.b32 %r5, %r3, 3;
    shl.b32 %r23, %r2, 4; add.u32 %r23, %r23, %r4; add.u32 %r24, %r23, 8;
    setp.lt.u32 %p0, %r23, %r14; setp.lt.u32 %p1, %r24, %r14;
    cvt.u64.u32 %rd12, %r23; shl.b64 %rd12, %rd12, 2; add.u64 %rd12, %rd10, %rd12; ld.shared.u32 %r21, [%rd12];
    shr.u32 %r21, %r21, 3; mul.wide.u32 %rd_xs0, %r21, %r36; shl.b64 %rd_xs0, %rd_xs0, 2; add.u64 %rd_xs0, %rd1, %rd_xs0;
    cvt.u64.u32 %rd12, %r24; shl.b64 %rd12, %rd12, 2; add.u64 %rd12, %rd10, %rd12; ld.shared.u32 %r21, [%rd12];
    shr.u32 %r21, %r21, 3; mul.wide.u32 %rd_xs1, %r21, %r36; shl.b64 %rd_xs1, %rd_xs1, 2; add.u64 %rd_xs1, %rd1, %rd_xs1;
    bar.sync 0;
    cvt.u64.u32 %rd11, %r19; add.u64 %rd_sx0, %rd10, %rd11;
    and.b64 %rd_da0, %rd10, 0x3FFFF; shr.b64 %rd_da0, %rd_da0, 4; or.b64 %rd_da0, %rd_da0, 0x4000004000010000;
    add.u64 %rd_db0, %rd_da0, 1024;
    mov.f32 %fg0, 0.0; mov.f32 %fg1, 0.0; mov.f32 %fg2, 0.0; mov.f32 %fg3, 0.0; mov.f32 %fg4, 0.0; mov.f32 %fg5, 0.0; mov.f32 %fg6, 0.0; mov.f32 %fg7, 0.0;
    mov.f32 %fg8, 0.0; mov.f32 %fg9, 0.0; mov.f32 %fg10, 0.0; mov.f32 %fg11, 0.0; mov.f32 %fg12, 0.0; mov.f32 %fg13, 0.0; mov.f32 %fg14, 0.0; mov.f32 %fg15, 0.0;
    mov.f32 %fg16, 0.0; mov.f32 %fg17, 0.0; mov.f32 %fg18, 0.0; mov.f32 %fg19, 0.0; mov.f32 %fg20, 0.0; mov.f32 %fg21, 0.0; mov.f32 %fg22, 0.0; mov.f32 %fg23, 0.0;
    mov.f32 %fg24, 0.0; mov.f32 %fg25, 0.0; mov.f32 %fg26, 0.0; mov.f32 %fg27, 0.0; mov.f32 %fg28, 0.0; mov.f32 %fg29, 0.0; mov.f32 %fg30, 0.0; mov.f32 %fg31, 0.0;
    mov.f32 %fu0, 0.0; mov.f32 %fu1, 0.0; mov.f32 %fu2, 0.0; mov.f32 %fu3, 0.0; mov.f32 %fu4, 0.0; mov.f32 %fu5, 0.0; mov.f32 %fu6, 0.0; mov.f32 %fu7, 0.0;
    mov.f32 %fu8, 0.0; mov.f32 %fu9, 0.0; mov.f32 %fu10, 0.0; mov.f32 %fu11, 0.0; mov.f32 %fu12, 0.0; mov.f32 %fu13, 0.0; mov.f32 %fu14, 0.0; mov.f32 %fu15, 0.0;
    mov.f32 %fu16, 0.0; mov.f32 %fu17, 0.0; mov.f32 %fu18, 0.0; mov.f32 %fu19, 0.0; mov.f32 %fu20, 0.0; mov.f32 %fu21, 0.0; mov.f32 %fu22, 0.0; mov.f32 %fu23, 0.0;
    mov.f32 %fu24, 0.0; mov.f32 %fu25, 0.0; mov.f32 %fu26, 0.0; mov.f32 %fu27, 0.0; mov.f32 %fu28, 0.0; mov.f32 %fu29, 0.0; mov.f32 %fu30, 0.0; mov.f32 %fu31, 0.0;
    mov.u64 %rd_kbb, 0;
    setp.eq.u32 %p12, %r14, 64;
    @!%p12 bra L_MG64_P_G;
    cp.async.cg.shared.global [%rd_sx0 +     0], [%rd_x0], 16;
    cp.async.cg.shared.global [%rd_sx0 +  2048], [%rd_x1], 16;
    cp.async.cg.shared.global [%rd_sx0 +  4096], [%rd_x2], 16;
    cp.async.cg.shared.global [%rd_sx0 +  6144], [%rd_x3], 16;
    bra L_MG64_P_W;
L_MG64_P_G:
    @%px0 cp.async.cg.shared.global [%rd_sx0 +     0], [%rd_x0], 16;
    @%px1 cp.async.cg.shared.global [%rd_sx0 +  2048], [%rd_x1], 16;
    @%px2 cp.async.cg.shared.global [%rd_sx0 +  4096], [%rd_x2], 16;
    @%px3 cp.async.cg.shared.global [%rd_sx0 +  6144], [%rd_x3], 16;
L_MG64_P_W:
    add.u64 %rd12, %rd_sx0, 16384;
    mov.u64 %rd13, %rd_wg;
    cp.async.cg.shared.global [%rd12 +     0], [%rd13], 16;
    add.u64 %rd13, %rd13, %rd_ws16; cp.async.cg.shared.global [%rd12 +  2048], [%rd13], 16;
    add.u64 %rd13, %rd13, %rd_ws16; cp.async.cg.shared.global [%rd12 +  4096], [%rd13], 16;
    add.u64 %rd13, %rd13, %rd_ws16; cp.async.cg.shared.global [%rd12 +  6144], [%rd13], 16;
    cp.async.commit_group;
    add.u64 %rd12, %rd_sx0, 24576;
    mov.u64 %rd13, %rd_wu;
    cp.async.cg.shared.global [%rd12 +     0], [%rd13], 16;
    add.u64 %rd13, %rd13, %rd_ws16; cp.async.cg.shared.global [%rd12 +  2048], [%rd13], 16;
    add.u64 %rd13, %rd13, %rd_ws16; cp.async.cg.shared.global [%rd12 +  4096], [%rd13], 16;
    add.u64 %rd13, %rd13, %rd_ws16; cp.async.cg.shared.global [%rd12 +  6144], [%rd13], 16;
    cp.async.commit_group;
    mov.u32 %r28, 0; mov.u32 %r_xc, 0; mov.u32 %r_wg, 0; mov.u32 %r_wu, 1; mov.u32 %r_wf, 2;
L_MG64_KB:
    ld.global.nc.f32 %fws, [%rd_dsg]; add.u64 %rd_dsg, %rd_dsg, 4;
    ld.global.nc.v4.f32 {%fx0, %fx1, %fx2, %fx3}, [%rd_xs0]; add.u64 %rd_xs0, %rd_xs0, 16;
    ld.global.nc.v4.f32 {%fx4, %fx5, %fx6, %fx7}, [%rd_xs1]; add.u64 %rd_xs1, %rd_xs1, 16;
    cp.async.wait_group 1;
    bar.sync 0;
    fence.proxy.async.shared::cta;
    add.u32 %r29, %r28, 1; setp.lt.u32 %p7, %r29, %r15;
    shl.b32 %r_tmp, %r_xc, 9; cvt.u64.u32 %rd12, %r_tmp; add.u64 %rd12, %rd_da0, %rd12;
    shl.b32 %r_tmp, %r_wg, 9; cvt.u64.u32 %rd13, %r_tmp; add.u64 %rd13, %rd_db0, %rd13;
    wgmma.fence.sync.aligned;
    wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 {%ft0,%ft1,%ft2,%ft3,%ft4,%ft5,%ft6,%ft7,%ft8,%ft9,%ft10,%ft11,%ft12,%ft13,%ft14,%ft15,%ft16,%ft17,%ft18,%ft19,%ft20,%ft21,%ft22,%ft23,%ft24,%ft25,%ft26,%ft27,%ft28,%ft29,%ft30,%ft31}, %rd12, %rd13, 0, 1, 1;
    wgmma.commit_group.sync.aligned;
    @!%p7 bra L_MG64_GATE;
    add.u64 %rd_kbb, %rd_kbb, 128;
    xor.b32 %r_tmp, %r_xc, 1; shl.b32 %r_tmp, %r_tmp, 13; cvt.u64.u32 %rd14, %r_tmp; add.u64 %rd14, %rd_sx0, %rd14;
    @!%p12 bra L_MG64_NG;
    add.u64 %rd15, %rd_x0, %rd_kbb; cp.async.cg.shared.global [%rd14 +     0], [%rd15], 16;
    add.u64 %rd15, %rd_x1, %rd_kbb; cp.async.cg.shared.global [%rd14 +  2048], [%rd15], 16;
    add.u64 %rd15, %rd_x2, %rd_kbb; cp.async.cg.shared.global [%rd14 +  4096], [%rd15], 16;
    add.u64 %rd15, %rd_x3, %rd_kbb; cp.async.cg.shared.global [%rd14 +  6144], [%rd15], 16;
    bra L_MG64_NW;
L_MG64_NG:
    add.u64 %rd15, %rd_x0, %rd_kbb; @%px0 cp.async.cg.shared.global [%rd14 +     0], [%rd15], 16;
    add.u64 %rd15, %rd_x1, %rd_kbb; @%px1 cp.async.cg.shared.global [%rd14 +  2048], [%rd15], 16;
    add.u64 %rd15, %rd_x2, %rd_kbb; @%px2 cp.async.cg.shared.global [%rd14 +  4096], [%rd15], 16;
    add.u64 %rd15, %rd_x3, %rd_kbb; @%px3 cp.async.cg.shared.global [%rd14 +  6144], [%rd15], 16;
L_MG64_NW:
    add.u32 %r_tmp, %r_wf, 2; shl.b32 %r_tmp, %r_tmp, 13; cvt.u64.u32 %rd14, %r_tmp; add.u64 %rd14, %rd_sx0, %rd14;
    add.u64 %rd15, %rd_wg, %rd_kbb;
    cp.async.cg.shared.global [%rd14 +     0], [%rd15], 16;
    add.u64 %rd15, %rd15, %rd_ws16; cp.async.cg.shared.global [%rd14 +  2048], [%rd15], 16;
    add.u64 %rd15, %rd15, %rd_ws16; cp.async.cg.shared.global [%rd14 +  4096], [%rd15], 16;
    add.u64 %rd15, %rd15, %rd_ws16; cp.async.cg.shared.global [%rd14 +  6144], [%rd15], 16;
    cp.async.commit_group;
L_MG64_GATE:
    add.u64 %rd14, %rd12, 2; add.u64 %rd15, %rd13, 2;
    wgmma.fence.sync.aligned;
    wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 {%ft32,%ft33,%ft34,%ft35,%ft36,%ft37,%ft38,%ft39,%ft40,%ft41,%ft42,%ft43,%ft44,%ft45,%ft46,%ft47,%ft48,%ft49,%ft50,%ft51,%ft52,%ft53,%ft54,%ft55,%ft56,%ft57,%ft58,%ft59,%ft60,%ft61,%ft62,%ft63}, %rd14, %rd15, 0, 1, 1;
    wgmma.commit_group.sync.aligned;
    mul.rn.f32 %fsc0, %fx0, %fws; mul.rn.f32 %fsc1, %fx4, %fws;
    wgmma.wait_group.sync.aligned 1;
    fma.rn.f32 %fg0, %ft0, %fsc0, %fg0; fma.rn.f32 %fg1, %ft1, %fsc0, %fg1; fma.rn.f32 %fg2, %ft2, %fsc1, %fg2; fma.rn.f32 %fg3, %ft3, %fsc1, %fg3; fma.rn.f32 %fg4, %ft4, %fsc0, %fg4; fma.rn.f32 %fg5, %ft5, %fsc0, %fg5; fma.rn.f32 %fg6, %ft6, %fsc1, %fg6; fma.rn.f32 %fg7, %ft7, %fsc1, %fg7;
    fma.rn.f32 %fg8, %ft8, %fsc0, %fg8; fma.rn.f32 %fg9, %ft9, %fsc0, %fg9; fma.rn.f32 %fg10, %ft10, %fsc1, %fg10; fma.rn.f32 %fg11, %ft11, %fsc1, %fg11; fma.rn.f32 %fg12, %ft12, %fsc0, %fg12; fma.rn.f32 %fg13, %ft13, %fsc0, %fg13; fma.rn.f32 %fg14, %ft14, %fsc1, %fg14; fma.rn.f32 %fg15, %ft15, %fsc1, %fg15;
    fma.rn.f32 %fg16, %ft16, %fsc0, %fg16; fma.rn.f32 %fg17, %ft17, %fsc0, %fg17; fma.rn.f32 %fg18, %ft18, %fsc1, %fg18; fma.rn.f32 %fg19, %ft19, %fsc1, %fg19; fma.rn.f32 %fg20, %ft20, %fsc0, %fg20; fma.rn.f32 %fg21, %ft21, %fsc0, %fg21; fma.rn.f32 %fg22, %ft22, %fsc1, %fg22; fma.rn.f32 %fg23, %ft23, %fsc1, %fg23;
    fma.rn.f32 %fg24, %ft24, %fsc0, %fg24; fma.rn.f32 %fg25, %ft25, %fsc0, %fg25; fma.rn.f32 %fg26, %ft26, %fsc1, %fg26; fma.rn.f32 %fg27, %ft27, %fsc1, %fg27; fma.rn.f32 %fg28, %ft28, %fsc0, %fg28; fma.rn.f32 %fg29, %ft29, %fsc0, %fg29; fma.rn.f32 %fg30, %ft30, %fsc1, %fg30; fma.rn.f32 %fg31, %ft31, %fsc1, %fg31;
    add.u64 %rd14, %rd12, 4; add.u64 %rd15, %rd13, 4;
    wgmma.fence.sync.aligned;
    wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 {%ft0,%ft1,%ft2,%ft3,%ft4,%ft5,%ft6,%ft7,%ft8,%ft9,%ft10,%ft11,%ft12,%ft13,%ft14,%ft15,%ft16,%ft17,%ft18,%ft19,%ft20,%ft21,%ft22,%ft23,%ft24,%ft25,%ft26,%ft27,%ft28,%ft29,%ft30,%ft31}, %rd14, %rd15, 0, 1, 1;
    wgmma.commit_group.sync.aligned;
    mul.rn.f32 %fsc0, %fx1, %fws; mul.rn.f32 %fsc1, %fx5, %fws;
    wgmma.wait_group.sync.aligned 1;
    fma.rn.f32 %fg0, %ft32, %fsc0, %fg0; fma.rn.f32 %fg1, %ft33, %fsc0, %fg1; fma.rn.f32 %fg2, %ft34, %fsc1, %fg2; fma.rn.f32 %fg3, %ft35, %fsc1, %fg3; fma.rn.f32 %fg4, %ft36, %fsc0, %fg4; fma.rn.f32 %fg5, %ft37, %fsc0, %fg5; fma.rn.f32 %fg6, %ft38, %fsc1, %fg6; fma.rn.f32 %fg7, %ft39, %fsc1, %fg7;
    fma.rn.f32 %fg8, %ft40, %fsc0, %fg8; fma.rn.f32 %fg9, %ft41, %fsc0, %fg9; fma.rn.f32 %fg10, %ft42, %fsc1, %fg10; fma.rn.f32 %fg11, %ft43, %fsc1, %fg11; fma.rn.f32 %fg12, %ft44, %fsc0, %fg12; fma.rn.f32 %fg13, %ft45, %fsc0, %fg13; fma.rn.f32 %fg14, %ft46, %fsc1, %fg14; fma.rn.f32 %fg15, %ft47, %fsc1, %fg15;
    fma.rn.f32 %fg16, %ft48, %fsc0, %fg16; fma.rn.f32 %fg17, %ft49, %fsc0, %fg17; fma.rn.f32 %fg18, %ft50, %fsc1, %fg18; fma.rn.f32 %fg19, %ft51, %fsc1, %fg19; fma.rn.f32 %fg20, %ft52, %fsc0, %fg20; fma.rn.f32 %fg21, %ft53, %fsc0, %fg21; fma.rn.f32 %fg22, %ft54, %fsc1, %fg22; fma.rn.f32 %fg23, %ft55, %fsc1, %fg23;
    fma.rn.f32 %fg24, %ft56, %fsc0, %fg24; fma.rn.f32 %fg25, %ft57, %fsc0, %fg25; fma.rn.f32 %fg26, %ft58, %fsc1, %fg26; fma.rn.f32 %fg27, %ft59, %fsc1, %fg27; fma.rn.f32 %fg28, %ft60, %fsc0, %fg28; fma.rn.f32 %fg29, %ft61, %fsc0, %fg29; fma.rn.f32 %fg30, %ft62, %fsc1, %fg30; fma.rn.f32 %fg31, %ft63, %fsc1, %fg31;
    add.u64 %rd14, %rd12, 6; add.u64 %rd15, %rd13, 6;
    wgmma.fence.sync.aligned;
    wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 {%ft32,%ft33,%ft34,%ft35,%ft36,%ft37,%ft38,%ft39,%ft40,%ft41,%ft42,%ft43,%ft44,%ft45,%ft46,%ft47,%ft48,%ft49,%ft50,%ft51,%ft52,%ft53,%ft54,%ft55,%ft56,%ft57,%ft58,%ft59,%ft60,%ft61,%ft62,%ft63}, %rd14, %rd15, 0, 1, 1;
    wgmma.commit_group.sync.aligned;
    mul.rn.f32 %fsc0, %fx2, %fws; mul.rn.f32 %fsc1, %fx6, %fws;
    wgmma.wait_group.sync.aligned 1;
    fma.rn.f32 %fg0, %ft0, %fsc0, %fg0; fma.rn.f32 %fg1, %ft1, %fsc0, %fg1; fma.rn.f32 %fg2, %ft2, %fsc1, %fg2; fma.rn.f32 %fg3, %ft3, %fsc1, %fg3; fma.rn.f32 %fg4, %ft4, %fsc0, %fg4; fma.rn.f32 %fg5, %ft5, %fsc0, %fg5; fma.rn.f32 %fg6, %ft6, %fsc1, %fg6; fma.rn.f32 %fg7, %ft7, %fsc1, %fg7;
    fma.rn.f32 %fg8, %ft8, %fsc0, %fg8; fma.rn.f32 %fg9, %ft9, %fsc0, %fg9; fma.rn.f32 %fg10, %ft10, %fsc1, %fg10; fma.rn.f32 %fg11, %ft11, %fsc1, %fg11; fma.rn.f32 %fg12, %ft12, %fsc0, %fg12; fma.rn.f32 %fg13, %ft13, %fsc0, %fg13; fma.rn.f32 %fg14, %ft14, %fsc1, %fg14; fma.rn.f32 %fg15, %ft15, %fsc1, %fg15;
    fma.rn.f32 %fg16, %ft16, %fsc0, %fg16; fma.rn.f32 %fg17, %ft17, %fsc0, %fg17; fma.rn.f32 %fg18, %ft18, %fsc1, %fg18; fma.rn.f32 %fg19, %ft19, %fsc1, %fg19; fma.rn.f32 %fg20, %ft20, %fsc0, %fg20; fma.rn.f32 %fg21, %ft21, %fsc0, %fg21; fma.rn.f32 %fg22, %ft22, %fsc1, %fg22; fma.rn.f32 %fg23, %ft23, %fsc1, %fg23;
    fma.rn.f32 %fg24, %ft24, %fsc0, %fg24; fma.rn.f32 %fg25, %ft25, %fsc0, %fg25; fma.rn.f32 %fg26, %ft26, %fsc1, %fg26; fma.rn.f32 %fg27, %ft27, %fsc1, %fg27; fma.rn.f32 %fg28, %ft28, %fsc0, %fg28; fma.rn.f32 %fg29, %ft29, %fsc0, %fg29; fma.rn.f32 %fg30, %ft30, %fsc1, %fg30; fma.rn.f32 %fg31, %ft31, %fsc1, %fg31;
    // Wait for s_w[wu] while Gate k=96 executes!
    @%p7 cp.async.wait_group 1;
    @!%p7 cp.async.wait_group 0;
    bar.sync 0;
    fence.proxy.async.shared::cta;
    shl.b32 %r_tmp, %r_wu, 9; cvt.u64.u32 %rd13, %r_tmp; add.u64 %rd13, %rd_db0, %rd13;
    wgmma.fence.sync.aligned;
    wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 {%ft0,%ft1,%ft2,%ft3,%ft4,%ft5,%ft6,%ft7,%ft8,%ft9,%ft10,%ft11,%ft12,%ft13,%ft14,%ft15,%ft16,%ft17,%ft18,%ft19,%ft20,%ft21,%ft22,%ft23,%ft24,%ft25,%ft26,%ft27,%ft28,%ft29,%ft30,%ft31}, %rd12, %rd13, 0, 1, 1;
    wgmma.commit_group.sync.aligned;
    mul.rn.f32 %fsc0, %fx3, %fws; mul.rn.f32 %fsc1, %fx7, %fws;
    ld.global.nc.f32 %fws, [%rd_dsu]; add.u64 %rd_dsu, %rd_dsu, 4;
    wgmma.wait_group.sync.aligned 1;
    fma.rn.f32 %fg0, %ft32, %fsc0, %fg0; fma.rn.f32 %fg1, %ft33, %fsc0, %fg1; fma.rn.f32 %fg2, %ft34, %fsc1, %fg2; fma.rn.f32 %fg3, %ft35, %fsc1, %fg3; fma.rn.f32 %fg4, %ft36, %fsc0, %fg4; fma.rn.f32 %fg5, %ft37, %fsc0, %fg5; fma.rn.f32 %fg6, %ft38, %fsc1, %fg6; fma.rn.f32 %fg7, %ft39, %fsc1, %fg7;
    fma.rn.f32 %fg8, %ft40, %fsc0, %fg8; fma.rn.f32 %fg9, %ft41, %fsc0, %fg9; fma.rn.f32 %fg10, %ft42, %fsc1, %fg10; fma.rn.f32 %fg11, %ft43, %fsc1, %fg11; fma.rn.f32 %fg12, %ft44, %fsc0, %fg12; fma.rn.f32 %fg13, %ft45, %fsc0, %fg13; fma.rn.f32 %fg14, %ft46, %fsc1, %fg14; fma.rn.f32 %fg15, %ft47, %fsc1, %fg15;
    fma.rn.f32 %fg16, %ft48, %fsc0, %fg16; fma.rn.f32 %fg17, %ft49, %fsc0, %fg17; fma.rn.f32 %fg18, %ft50, %fsc1, %fg18; fma.rn.f32 %fg19, %ft51, %fsc1, %fg19; fma.rn.f32 %fg20, %ft52, %fsc0, %fg20; fma.rn.f32 %fg21, %ft53, %fsc0, %fg21; fma.rn.f32 %fg22, %ft54, %fsc1, %fg22; fma.rn.f32 %fg23, %ft55, %fsc1, %fg23;
    fma.rn.f32 %fg24, %ft56, %fsc0, %fg24; fma.rn.f32 %fg25, %ft57, %fsc0, %fg25; fma.rn.f32 %fg26, %ft58, %fsc1, %fg26; fma.rn.f32 %fg27, %ft59, %fsc1, %fg27; fma.rn.f32 %fg28, %ft60, %fsc0, %fg28; fma.rn.f32 %fg29, %ft61, %fsc0, %fg29; fma.rn.f32 %fg30, %ft62, %fsc1, %fg30; fma.rn.f32 %fg31, %ft63, %fsc1, %fg31;
    // Gate k=96 finished -> s_w[wg] is free; prefetch wu[kb+1] into s_w[wg]!
    @!%p7 bra L_MG64_UP;
    bar.sync 0;
    add.u32 %r_tmp, %r_wg, 2; shl.b32 %r_tmp, %r_tmp, 13; cvt.u64.u32 %rd14, %r_tmp; add.u64 %rd14, %rd_sx0, %rd14;
    add.u64 %rd15, %rd_wu, %rd_kbb;
    cp.async.cg.shared.global [%rd14 +     0], [%rd15], 16;
    add.u64 %rd15, %rd15, %rd_ws16; cp.async.cg.shared.global [%rd14 +  2048], [%rd15], 16;
    add.u64 %rd15, %rd15, %rd_ws16; cp.async.cg.shared.global [%rd14 +  4096], [%rd15], 16;
    add.u64 %rd15, %rd15, %rd_ws16; cp.async.cg.shared.global [%rd14 +  6144], [%rd15], 16;
    cp.async.commit_group;
L_MG64_UP:
    add.u64 %rd14, %rd12, 2; add.u64 %rd15, %rd13, 2;
    wgmma.fence.sync.aligned;
    wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 {%ft32,%ft33,%ft34,%ft35,%ft36,%ft37,%ft38,%ft39,%ft40,%ft41,%ft42,%ft43,%ft44,%ft45,%ft46,%ft47,%ft48,%ft49,%ft50,%ft51,%ft52,%ft53,%ft54,%ft55,%ft56,%ft57,%ft58,%ft59,%ft60,%ft61,%ft62,%ft63}, %rd14, %rd15, 0, 1, 1;
    wgmma.commit_group.sync.aligned;
    mul.rn.f32 %fsc0, %fx0, %fws; mul.rn.f32 %fsc1, %fx4, %fws;
    wgmma.wait_group.sync.aligned 1;
    fma.rn.f32 %fu0, %ft0, %fsc0, %fu0; fma.rn.f32 %fu1, %ft1, %fsc0, %fu1; fma.rn.f32 %fu2, %ft2, %fsc1, %fu2; fma.rn.f32 %fu3, %ft3, %fsc1, %fu3; fma.rn.f32 %fu4, %ft4, %fsc0, %fu4; fma.rn.f32 %fu5, %ft5, %fsc0, %fu5; fma.rn.f32 %fu6, %ft6, %fsc1, %fu6; fma.rn.f32 %fu7, %ft7, %fsc1, %fu7;
    fma.rn.f32 %fu8, %ft8, %fsc0, %fu8; fma.rn.f32 %fu9, %ft9, %fsc0, %fu9; fma.rn.f32 %fu10, %ft10, %fsc1, %fu10; fma.rn.f32 %fu11, %ft11, %fsc1, %fu11; fma.rn.f32 %fu12, %ft12, %fsc0, %fu12; fma.rn.f32 %fu13, %ft13, %fsc0, %fu13; fma.rn.f32 %fu14, %ft14, %fsc1, %fu14; fma.rn.f32 %fu15, %ft15, %fsc1, %fu15;
    fma.rn.f32 %fu16, %ft16, %fsc0, %fu16; fma.rn.f32 %fu17, %ft17, %fsc0, %fu17; fma.rn.f32 %fu18, %ft18, %fsc1, %fu18; fma.rn.f32 %fu19, %ft19, %fsc1, %fu19; fma.rn.f32 %fu20, %ft20, %fsc0, %fu20; fma.rn.f32 %fu21, %ft21, %fsc0, %fu21; fma.rn.f32 %fu22, %ft22, %fsc1, %fu22; fma.rn.f32 %fu23, %ft23, %fsc1, %fu23;
    fma.rn.f32 %fu24, %ft24, %fsc0, %fu24; fma.rn.f32 %fu25, %ft25, %fsc0, %fu25; fma.rn.f32 %fu26, %ft26, %fsc1, %fu26; fma.rn.f32 %fu27, %ft27, %fsc1, %fu27; fma.rn.f32 %fu28, %ft28, %fsc0, %fu28; fma.rn.f32 %fu29, %ft29, %fsc0, %fu29; fma.rn.f32 %fu30, %ft30, %fsc1, %fu30; fma.rn.f32 %fu31, %ft31, %fsc1, %fu31;
    add.u64 %rd14, %rd12, 4; add.u64 %rd15, %rd13, 4;
    wgmma.fence.sync.aligned;
    wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 {%ft0,%ft1,%ft2,%ft3,%ft4,%ft5,%ft6,%ft7,%ft8,%ft9,%ft10,%ft11,%ft12,%ft13,%ft14,%ft15,%ft16,%ft17,%ft18,%ft19,%ft20,%ft21,%ft22,%ft23,%ft24,%ft25,%ft26,%ft27,%ft28,%ft29,%ft30,%ft31}, %rd14, %rd15, 0, 1, 1;
    wgmma.commit_group.sync.aligned;
    mul.rn.f32 %fsc0, %fx1, %fws; mul.rn.f32 %fsc1, %fx5, %fws;
    wgmma.wait_group.sync.aligned 1;
    fma.rn.f32 %fu0, %ft32, %fsc0, %fu0; fma.rn.f32 %fu1, %ft33, %fsc0, %fu1; fma.rn.f32 %fu2, %ft34, %fsc1, %fu2; fma.rn.f32 %fu3, %ft35, %fsc1, %fu3; fma.rn.f32 %fu4, %ft36, %fsc0, %fu4; fma.rn.f32 %fu5, %ft37, %fsc0, %fu5; fma.rn.f32 %fu6, %ft38, %fsc1, %fu6; fma.rn.f32 %fu7, %ft39, %fsc1, %fu7;
    fma.rn.f32 %fu8, %ft40, %fsc0, %fu8; fma.rn.f32 %fu9, %ft41, %fsc0, %fu9; fma.rn.f32 %fu10, %ft42, %fsc1, %fu10; fma.rn.f32 %fu11, %ft43, %fsc1, %fu11; fma.rn.f32 %fu12, %ft44, %fsc0, %fu12; fma.rn.f32 %fu13, %ft45, %fsc0, %fu13; fma.rn.f32 %fu14, %ft46, %fsc1, %fu14; fma.rn.f32 %fu15, %ft47, %fsc1, %fu15;
    fma.rn.f32 %fu16, %ft48, %fsc0, %fu16; fma.rn.f32 %fu17, %ft49, %fsc0, %fu17; fma.rn.f32 %fu18, %ft50, %fsc1, %fu18; fma.rn.f32 %fu19, %ft51, %fsc1, %fu19; fma.rn.f32 %fu20, %ft52, %fsc0, %fu20; fma.rn.f32 %fu21, %ft53, %fsc0, %fu21; fma.rn.f32 %fu22, %ft54, %fsc1, %fu22; fma.rn.f32 %fu23, %ft55, %fsc1, %fu23;
    fma.rn.f32 %fu24, %ft56, %fsc0, %fu24; fma.rn.f32 %fu25, %ft57, %fsc0, %fu25; fma.rn.f32 %fu26, %ft58, %fsc1, %fu26; fma.rn.f32 %fu27, %ft59, %fsc1, %fu27; fma.rn.f32 %fu28, %ft60, %fsc0, %fu28; fma.rn.f32 %fu29, %ft61, %fsc0, %fu29; fma.rn.f32 %fu30, %ft62, %fsc1, %fu30; fma.rn.f32 %fu31, %ft63, %fsc1, %fu31;
    add.u64 %rd14, %rd12, 6; add.u64 %rd15, %rd13, 6;
    wgmma.fence.sync.aligned;
    wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 {%ft32,%ft33,%ft34,%ft35,%ft36,%ft37,%ft38,%ft39,%ft40,%ft41,%ft42,%ft43,%ft44,%ft45,%ft46,%ft47,%ft48,%ft49,%ft50,%ft51,%ft52,%ft53,%ft54,%ft55,%ft56,%ft57,%ft58,%ft59,%ft60,%ft61,%ft62,%ft63}, %rd14, %rd15, 0, 1, 1;
    wgmma.commit_group.sync.aligned;
    mul.rn.f32 %fsc0, %fx2, %fws; mul.rn.f32 %fsc1, %fx6, %fws;
    wgmma.wait_group.sync.aligned 1;
    fma.rn.f32 %fu0, %ft0, %fsc0, %fu0; fma.rn.f32 %fu1, %ft1, %fsc0, %fu1; fma.rn.f32 %fu2, %ft2, %fsc1, %fu2; fma.rn.f32 %fu3, %ft3, %fsc1, %fu3; fma.rn.f32 %fu4, %ft4, %fsc0, %fu4; fma.rn.f32 %fu5, %ft5, %fsc0, %fu5; fma.rn.f32 %fu6, %ft6, %fsc1, %fu6; fma.rn.f32 %fu7, %ft7, %fsc1, %fu7;
    fma.rn.f32 %fu8, %ft8, %fsc0, %fu8; fma.rn.f32 %fu9, %ft9, %fsc0, %fu9; fma.rn.f32 %fu10, %ft10, %fsc1, %fu10; fma.rn.f32 %fu11, %ft11, %fsc1, %fu11; fma.rn.f32 %fu12, %ft12, %fsc0, %fu12; fma.rn.f32 %fu13, %ft13, %fsc0, %fu13; fma.rn.f32 %fu14, %ft14, %fsc1, %fu14; fma.rn.f32 %fu15, %ft15, %fsc1, %fu15;
    fma.rn.f32 %fu16, %ft16, %fsc0, %fu16; fma.rn.f32 %fu17, %ft17, %fsc0, %fu17; fma.rn.f32 %fu18, %ft18, %fsc1, %fu18; fma.rn.f32 %fu19, %ft19, %fsc1, %fu19; fma.rn.f32 %fu20, %ft20, %fsc0, %fu20; fma.rn.f32 %fu21, %ft21, %fsc0, %fu21; fma.rn.f32 %fu22, %ft22, %fsc1, %fu22; fma.rn.f32 %fu23, %ft23, %fsc1, %fu23;
    fma.rn.f32 %fu24, %ft24, %fsc0, %fu24; fma.rn.f32 %fu25, %ft25, %fsc0, %fu25; fma.rn.f32 %fu26, %ft26, %fsc1, %fu26; fma.rn.f32 %fu27, %ft27, %fsc1, %fu27; fma.rn.f32 %fu28, %ft28, %fsc0, %fu28; fma.rn.f32 %fu29, %ft29, %fsc0, %fu29; fma.rn.f32 %fu30, %ft30, %fsc1, %fu30; fma.rn.f32 %fu31, %ft31, %fsc1, %fu31;
    mul.rn.f32 %fsc0, %fx3, %fws; mul.rn.f32 %fsc1, %fx7, %fws;
    wgmma.wait_group.sync.aligned 0;
    fma.rn.f32 %fu0, %ft32, %fsc0, %fu0; fma.rn.f32 %fu1, %ft33, %fsc0, %fu1; fma.rn.f32 %fu2, %ft34, %fsc1, %fu2; fma.rn.f32 %fu3, %ft35, %fsc1, %fu3; fma.rn.f32 %fu4, %ft36, %fsc0, %fu4; fma.rn.f32 %fu5, %ft37, %fsc0, %fu5; fma.rn.f32 %fu6, %ft38, %fsc1, %fu6; fma.rn.f32 %fu7, %ft39, %fsc1, %fu7;
    fma.rn.f32 %fu8, %ft40, %fsc0, %fu8; fma.rn.f32 %fu9, %ft41, %fsc0, %fu9; fma.rn.f32 %fu10, %ft42, %fsc1, %fu10; fma.rn.f32 %fu11, %ft43, %fsc1, %fu11; fma.rn.f32 %fu12, %ft44, %fsc0, %fu12; fma.rn.f32 %fu13, %ft45, %fsc0, %fu13; fma.rn.f32 %fu14, %ft46, %fsc1, %fu14; fma.rn.f32 %fu15, %ft47, %fsc1, %fu15;
    fma.rn.f32 %fu16, %ft48, %fsc0, %fu16; fma.rn.f32 %fu17, %ft49, %fsc0, %fu17; fma.rn.f32 %fu18, %ft50, %fsc1, %fu18; fma.rn.f32 %fu19, %ft51, %fsc1, %fu19; fma.rn.f32 %fu20, %ft52, %fsc0, %fu20; fma.rn.f32 %fu21, %ft53, %fsc0, %fu21; fma.rn.f32 %fu22, %ft54, %fsc1, %fu22; fma.rn.f32 %fu23, %ft55, %fsc1, %fu23;
    fma.rn.f32 %fu24, %ft56, %fsc0, %fu24; fma.rn.f32 %fu25, %ft57, %fsc0, %fu25; fma.rn.f32 %fu26, %ft58, %fsc1, %fu26; fma.rn.f32 %fu27, %ft59, %fsc1, %fu27; fma.rn.f32 %fu28, %ft60, %fsc0, %fu28; fma.rn.f32 %fu29, %ft61, %fsc0, %fu29; fma.rn.f32 %fu30, %ft62, %fsc1, %fu30; fma.rn.f32 %fu31, %ft63, %fsc1, %fu31;
    mov.u32 %r28, %r29;
    @!%p7 bra L_MG64_EPI;
    xor.b32 %r_xc, %r_xc, 1;
    mov.u32 %r_tmp, %r_wg; mov.u32 %r_wg, %r_wf; mov.u32 %r_wf, %r_wu; mov.u32 %r_wu, %r_tmp;
    bra L_MG64_KB;
L_MG64_EPI:
    bar.sync 0;
    mov.u64 %rd10, s_dyn;
    shl.b32 %r26, %r5, 1;
    shl.b32 %r21, %r23, 6; add.u32 %r21, %r21, %r26; cvt.u64.u32 %rd12, %r21; add.u64 %rd12, %rd10, %rd12;
    add.u64 %rd13, %rd12, 512;
    // Sub-block 0 (cols 0..31)
    mov.f32 %fxs0, 0.0; mov.f32 %fxs1, 0.0;
    mul.rn.f32 %ft0, %fg0, 0fBFB8AA3B; ex2.approx.f32 %ft0, %ft0; add.rn.f32 %ft0, %ft0, 1.0; rcp.approx.f32 %ft0, %ft0; mul.rn.f32 %fg0, %fg0, %ft0; mul.rn.f32 %fg0, %fg0, %fu0; abs.f32 %ft1, %fg0; max.f32 %fxs0, %fxs0, %ft1; mul.rn.f32 %ft0, %fg1, 0fBFB8AA3B; ex2.approx.f32 %ft0, %ft0; add.rn.f32 %ft0, %ft0, 1.0; rcp.approx.f32 %ft0, %ft0; mul.rn.f32 %fg1, %fg1, %ft0; mul.rn.f32 %fg1, %fg1, %fu1; abs.f32 %ft1, %fg1; max.f32 %fxs0, %fxs0, %ft1;
    mul.rn.f32 %ft0, %fg2, 0fBFB8AA3B; ex2.approx.f32 %ft0, %ft0; add.rn.f32 %ft0, %ft0, 1.0; rcp.approx.f32 %ft0, %ft0; mul.rn.f32 %fg2, %fg2, %ft0; mul.rn.f32 %fg2, %fg2, %fu2; abs.f32 %ft1, %fg2; max.f32 %fxs1, %fxs1, %ft1; mul.rn.f32 %ft0, %fg3, 0fBFB8AA3B; ex2.approx.f32 %ft0, %ft0; add.rn.f32 %ft0, %ft0, 1.0; rcp.approx.f32 %ft0, %ft0; mul.rn.f32 %fg3, %fg3, %ft0; mul.rn.f32 %fg3, %fg3, %fu3; abs.f32 %ft1, %fg3; max.f32 %fxs1, %fxs1, %ft1;
    mul.rn.f32 %ft0, %fg4, 0fBFB8AA3B; ex2.approx.f32 %ft0, %ft0; add.rn.f32 %ft0, %ft0, 1.0; rcp.approx.f32 %ft0, %ft0; mul.rn.f32 %fg4, %fg4, %ft0; mul.rn.f32 %fg4, %fg4, %fu4; abs.f32 %ft1, %fg4; max.f32 %fxs0, %fxs0, %ft1; mul.rn.f32 %ft0, %fg5, 0fBFB8AA3B; ex2.approx.f32 %ft0, %ft0; add.rn.f32 %ft0, %ft0, 1.0; rcp.approx.f32 %ft0, %ft0; mul.rn.f32 %fg5, %fg5, %ft0; mul.rn.f32 %fg5, %fg5, %fu5; abs.f32 %ft1, %fg5; max.f32 %fxs0, %fxs0, %ft1;
    mul.rn.f32 %ft0, %fg6, 0fBFB8AA3B; ex2.approx.f32 %ft0, %ft0; add.rn.f32 %ft0, %ft0, 1.0; rcp.approx.f32 %ft0, %ft0; mul.rn.f32 %fg6, %fg6, %ft0; mul.rn.f32 %fg6, %fg6, %fu6; abs.f32 %ft1, %fg6; max.f32 %fxs1, %fxs1, %ft1; mul.rn.f32 %ft0, %fg7, 0fBFB8AA3B; ex2.approx.f32 %ft0, %ft0; add.rn.f32 %ft0, %ft0, 1.0; rcp.approx.f32 %ft0, %ft0; mul.rn.f32 %fg7, %fg7, %ft0; mul.rn.f32 %fg7, %fg7, %fu7; abs.f32 %ft1, %fg7; max.f32 %fxs1, %fxs1, %ft1;
    mul.rn.f32 %ft0, %fg8, 0fBFB8AA3B; ex2.approx.f32 %ft0, %ft0; add.rn.f32 %ft0, %ft0, 1.0; rcp.approx.f32 %ft0, %ft0; mul.rn.f32 %fg8, %fg8, %ft0; mul.rn.f32 %fg8, %fg8, %fu8; abs.f32 %ft1, %fg8; max.f32 %fxs0, %fxs0, %ft1; mul.rn.f32 %ft0, %fg9, 0fBFB8AA3B; ex2.approx.f32 %ft0, %ft0; add.rn.f32 %ft0, %ft0, 1.0; rcp.approx.f32 %ft0, %ft0; mul.rn.f32 %fg9, %fg9, %ft0; mul.rn.f32 %fg9, %fg9, %fu9; abs.f32 %ft1, %fg9; max.f32 %fxs0, %fxs0, %ft1;
    mul.rn.f32 %ft0, %fg10, 0fBFB8AA3B; ex2.approx.f32 %ft0, %ft0; add.rn.f32 %ft0, %ft0, 1.0; rcp.approx.f32 %ft0, %ft0; mul.rn.f32 %fg10, %fg10, %ft0; mul.rn.f32 %fg10, %fg10, %fu10; abs.f32 %ft1, %fg10; max.f32 %fxs1, %fxs1, %ft1; mul.rn.f32 %ft0, %fg11, 0fBFB8AA3B; ex2.approx.f32 %ft0, %ft0; add.rn.f32 %ft0, %ft0, 1.0; rcp.approx.f32 %ft0, %ft0; mul.rn.f32 %fg11, %fg11, %ft0; mul.rn.f32 %fg11, %fg11, %fu11; abs.f32 %ft1, %fg11; max.f32 %fxs1, %fxs1, %ft1;
    mul.rn.f32 %ft0, %fg12, 0fBFB8AA3B; ex2.approx.f32 %ft0, %ft0; add.rn.f32 %ft0, %ft0, 1.0; rcp.approx.f32 %ft0, %ft0; mul.rn.f32 %fg12, %fg12, %ft0; mul.rn.f32 %fg12, %fg12, %fu12; abs.f32 %ft1, %fg12; max.f32 %fxs0, %fxs0, %ft1; mul.rn.f32 %ft0, %fg13, 0fBFB8AA3B; ex2.approx.f32 %ft0, %ft0; add.rn.f32 %ft0, %ft0, 1.0; rcp.approx.f32 %ft0, %ft0; mul.rn.f32 %fg13, %fg13, %ft0; mul.rn.f32 %fg13, %fg13, %fu13; abs.f32 %ft1, %fg13; max.f32 %fxs0, %fxs0, %ft1;
    mul.rn.f32 %ft0, %fg14, 0fBFB8AA3B; ex2.approx.f32 %ft0, %ft0; add.rn.f32 %ft0, %ft0, 1.0; rcp.approx.f32 %ft0, %ft0; mul.rn.f32 %fg14, %fg14, %ft0; mul.rn.f32 %fg14, %fg14, %fu14; abs.f32 %ft1, %fg14; max.f32 %fxs1, %fxs1, %ft1; mul.rn.f32 %ft0, %fg15, 0fBFB8AA3B; ex2.approx.f32 %ft0, %ft0; add.rn.f32 %ft0, %ft0, 1.0; rcp.approx.f32 %ft0, %ft0; mul.rn.f32 %fg15, %fg15, %ft0; mul.rn.f32 %fg15, %fg15, %fu15; abs.f32 %ft1, %fg15; max.f32 %fxs1, %fxs1, %ft1;
    shfl.sync.bfly.b32 %ft0, %fxs0, 2, 0x1f, 0xffffffff; max.f32 %fxs0, %fxs0, %ft0;
    shfl.sync.bfly.b32 %ft0, %fxs0, 1, 0x1f, 0xffffffff; max.f32 %fxs0, %fxs0, %ft0;
    shfl.sync.bfly.b32 %ft0, %fxs1, 2, 0x1f, 0xffffffff; max.f32 %fxs1, %fxs1, %ft0;
    shfl.sync.bfly.b32 %ft0, %fxs1, 1, 0x1f, 0xffffffff; max.f32 %fxs1, %fxs1, %ft0;
    mul.rn.f32 %ft2, %fxs0, 0f3B124925; setp.gt.f32 %p4, %fxs0, 0f00000000; div.rn.f32 %fsc0, 0f43E00000, %fxs0; selp.f32 %fsc0, %fsc0, 0.0, %p4;
    mul.rn.f32 %ft6, %fxs1, 0f3B124925; setp.gt.f32 %p5, %fxs1, 0f00000000; div.rn.f32 %fsc1, 0f43E00000, %fxs1; selp.f32 %fsc1, %fsc1, 0.0, %p5;
    mul.rn.f32 %fg0, %fg0, %fsc0; mul.rn.f32 %fg1, %fg1, %fsc0; cvt.rn.satfinite.e4m3x2.f32 %he0, %fg1, %fg0; st.shared.b16 [%rd12 +   0], %he0;
    mul.rn.f32 %fg2, %fg2, %fsc1; mul.rn.f32 %fg3, %fg3, %fsc1; cvt.rn.satfinite.e4m3x2.f32 %he1, %fg3, %fg2; st.shared.b16 [%rd13 +   0], %he1;
    mul.rn.f32 %fg4, %fg4, %fsc0; mul.rn.f32 %fg5, %fg5, %fsc0; cvt.rn.satfinite.e4m3x2.f32 %he0, %fg5, %fg4; st.shared.b16 [%rd12 +   8], %he0;
    mul.rn.f32 %fg6, %fg6, %fsc1; mul.rn.f32 %fg7, %fg7, %fsc1; cvt.rn.satfinite.e4m3x2.f32 %he1, %fg7, %fg6; st.shared.b16 [%rd13 +   8], %he1;
    mul.rn.f32 %fg8, %fg8, %fsc0; mul.rn.f32 %fg9, %fg9, %fsc0; cvt.rn.satfinite.e4m3x2.f32 %he0, %fg9, %fg8; st.shared.b16 [%rd12 +  16], %he0;
    mul.rn.f32 %fg10, %fg10, %fsc1; mul.rn.f32 %fg11, %fg11, %fsc1; cvt.rn.satfinite.e4m3x2.f32 %he1, %fg11, %fg10; st.shared.b16 [%rd13 +  16], %he1;
    mul.rn.f32 %fg12, %fg12, %fsc0; mul.rn.f32 %fg13, %fg13, %fsc0; cvt.rn.satfinite.e4m3x2.f32 %he0, %fg13, %fg12; st.shared.b16 [%rd12 +  24], %he0;
    mul.rn.f32 %fg14, %fg14, %fsc1; mul.rn.f32 %fg15, %fg15, %fsc1; cvt.rn.satfinite.e4m3x2.f32 %he1, %fg15, %fg14; st.shared.b16 [%rd13 +  24], %he1;
    // Sub-block 1 (cols 32..63)
    mov.f32 %fxs0, 0.0; mov.f32 %fxs1, 0.0;
    mul.rn.f32 %ft0, %fg16, 0fBFB8AA3B; ex2.approx.f32 %ft0, %ft0; add.rn.f32 %ft0, %ft0, 1.0; rcp.approx.f32 %ft0, %ft0; mul.rn.f32 %fg16, %fg16, %ft0; mul.rn.f32 %fg16, %fg16, %fu16; abs.f32 %ft1, %fg16; max.f32 %fxs0, %fxs0, %ft1; mul.rn.f32 %ft0, %fg17, 0fBFB8AA3B; ex2.approx.f32 %ft0, %ft0; add.rn.f32 %ft0, %ft0, 1.0; rcp.approx.f32 %ft0, %ft0; mul.rn.f32 %fg17, %fg17, %ft0; mul.rn.f32 %fg17, %fg17, %fu17; abs.f32 %ft1, %fg17; max.f32 %fxs0, %fxs0, %ft1;
    mul.rn.f32 %ft0, %fg18, 0fBFB8AA3B; ex2.approx.f32 %ft0, %ft0; add.rn.f32 %ft0, %ft0, 1.0; rcp.approx.f32 %ft0, %ft0; mul.rn.f32 %fg18, %fg18, %ft0; mul.rn.f32 %fg18, %fg18, %fu18; abs.f32 %ft1, %fg18; max.f32 %fxs1, %fxs1, %ft1; mul.rn.f32 %ft0, %fg19, 0fBFB8AA3B; ex2.approx.f32 %ft0, %ft0; add.rn.f32 %ft0, %ft0, 1.0; rcp.approx.f32 %ft0, %ft0; mul.rn.f32 %fg19, %fg19, %ft0; mul.rn.f32 %fg19, %fg19, %fu19; abs.f32 %ft1, %fg19; max.f32 %fxs1, %fxs1, %ft1;
    mul.rn.f32 %ft0, %fg20, 0fBFB8AA3B; ex2.approx.f32 %ft0, %ft0; add.rn.f32 %ft0, %ft0, 1.0; rcp.approx.f32 %ft0, %ft0; mul.rn.f32 %fg20, %fg20, %ft0; mul.rn.f32 %fg20, %fg20, %fu20; abs.f32 %ft1, %fg20; max.f32 %fxs0, %fxs0, %ft1; mul.rn.f32 %ft0, %fg21, 0fBFB8AA3B; ex2.approx.f32 %ft0, %ft0; add.rn.f32 %ft0, %ft0, 1.0; rcp.approx.f32 %ft0, %ft0; mul.rn.f32 %fg21, %fg21, %ft0; mul.rn.f32 %fg21, %fg21, %fu21; abs.f32 %ft1, %fg21; max.f32 %fxs0, %fxs0, %ft1;
    mul.rn.f32 %ft0, %fg22, 0fBFB8AA3B; ex2.approx.f32 %ft0, %ft0; add.rn.f32 %ft0, %ft0, 1.0; rcp.approx.f32 %ft0, %ft0; mul.rn.f32 %fg22, %fg22, %ft0; mul.rn.f32 %fg22, %fg22, %fu22; abs.f32 %ft1, %fg22; max.f32 %fxs1, %fxs1, %ft1; mul.rn.f32 %ft0, %fg23, 0fBFB8AA3B; ex2.approx.f32 %ft0, %ft0; add.rn.f32 %ft0, %ft0, 1.0; rcp.approx.f32 %ft0, %ft0; mul.rn.f32 %fg23, %fg23, %ft0; mul.rn.f32 %fg23, %fg23, %fu23; abs.f32 %ft1, %fg23; max.f32 %fxs1, %fxs1, %ft1;
    mul.rn.f32 %ft0, %fg24, 0fBFB8AA3B; ex2.approx.f32 %ft0, %ft0; add.rn.f32 %ft0, %ft0, 1.0; rcp.approx.f32 %ft0, %ft0; mul.rn.f32 %fg24, %fg24, %ft0; mul.rn.f32 %fg24, %fg24, %fu24; abs.f32 %ft1, %fg24; max.f32 %fxs0, %fxs0, %ft1; mul.rn.f32 %ft0, %fg25, 0fBFB8AA3B; ex2.approx.f32 %ft0, %ft0; add.rn.f32 %ft0, %ft0, 1.0; rcp.approx.f32 %ft0, %ft0; mul.rn.f32 %fg25, %fg25, %ft0; mul.rn.f32 %fg25, %fg25, %fu25; abs.f32 %ft1, %fg25; max.f32 %fxs0, %fxs0, %ft1;
    mul.rn.f32 %ft0, %fg26, 0fBFB8AA3B; ex2.approx.f32 %ft0, %ft0; add.rn.f32 %ft0, %ft0, 1.0; rcp.approx.f32 %ft0, %ft0; mul.rn.f32 %fg26, %fg26, %ft0; mul.rn.f32 %fg26, %fg26, %fu26; abs.f32 %ft1, %fg26; max.f32 %fxs1, %fxs1, %ft1; mul.rn.f32 %ft0, %fg27, 0fBFB8AA3B; ex2.approx.f32 %ft0, %ft0; add.rn.f32 %ft0, %ft0, 1.0; rcp.approx.f32 %ft0, %ft0; mul.rn.f32 %fg27, %fg27, %ft0; mul.rn.f32 %fg27, %fg27, %fu27; abs.f32 %ft1, %fg27; max.f32 %fxs1, %fxs1, %ft1;
    mul.rn.f32 %ft0, %fg28, 0fBFB8AA3B; ex2.approx.f32 %ft0, %ft0; add.rn.f32 %ft0, %ft0, 1.0; rcp.approx.f32 %ft0, %ft0; mul.rn.f32 %fg28, %fg28, %ft0; mul.rn.f32 %fg28, %fg28, %fu28; abs.f32 %ft1, %fg28; max.f32 %fxs0, %fxs0, %ft1; mul.rn.f32 %ft0, %fg29, 0fBFB8AA3B; ex2.approx.f32 %ft0, %ft0; add.rn.f32 %ft0, %ft0, 1.0; rcp.approx.f32 %ft0, %ft0; mul.rn.f32 %fg29, %fg29, %ft0; mul.rn.f32 %fg29, %fg29, %fu29; abs.f32 %ft1, %fg29; max.f32 %fxs0, %fxs0, %ft1;
    mul.rn.f32 %ft0, %fg30, 0fBFB8AA3B; ex2.approx.f32 %ft0, %ft0; add.rn.f32 %ft0, %ft0, 1.0; rcp.approx.f32 %ft0, %ft0; mul.rn.f32 %fg30, %fg30, %ft0; mul.rn.f32 %fg30, %fg30, %fu30; abs.f32 %ft1, %fg30; max.f32 %fxs1, %fxs1, %ft1; mul.rn.f32 %ft0, %fg31, 0fBFB8AA3B; ex2.approx.f32 %ft0, %ft0; add.rn.f32 %ft0, %ft0, 1.0; rcp.approx.f32 %ft0, %ft0; mul.rn.f32 %fg31, %fg31, %ft0; mul.rn.f32 %fg31, %fg31, %fu31; abs.f32 %ft1, %fg31; max.f32 %fxs1, %fxs1, %ft1;
    shfl.sync.bfly.b32 %ft0, %fxs0, 2, 0x1f, 0xffffffff; max.f32 %fxs0, %fxs0, %ft0;
    shfl.sync.bfly.b32 %ft0, %fxs0, 1, 0x1f, 0xffffffff; max.f32 %fxs0, %fxs0, %ft0;
    shfl.sync.bfly.b32 %ft0, %fxs1, 2, 0x1f, 0xffffffff; max.f32 %fxs1, %fxs1, %ft0;
    shfl.sync.bfly.b32 %ft0, %fxs1, 1, 0x1f, 0xffffffff; max.f32 %fxs1, %fxs1, %ft0;
    mul.rn.f32 %ft3, %fxs0, 0f3B124925; setp.gt.f32 %p4, %fxs0, 0f00000000; div.rn.f32 %fsc0, 0f43E00000, %fxs0; selp.f32 %fsc0, %fsc0, 0.0, %p4;
    mul.rn.f32 %ft7, %fxs1, 0f3B124925; setp.gt.f32 %p5, %fxs1, 0f00000000; div.rn.f32 %fsc1, 0f43E00000, %fxs1; selp.f32 %fsc1, %fsc1, 0.0, %p5;
    mul.rn.f32 %fg16, %fg16, %fsc0; mul.rn.f32 %fg17, %fg17, %fsc0; cvt.rn.satfinite.e4m3x2.f32 %he0, %fg17, %fg16; st.shared.b16 [%rd12 +  32], %he0;
    mul.rn.f32 %fg18, %fg18, %fsc1; mul.rn.f32 %fg19, %fg19, %fsc1; cvt.rn.satfinite.e4m3x2.f32 %he1, %fg19, %fg18; st.shared.b16 [%rd13 +  32], %he1;
    mul.rn.f32 %fg20, %fg20, %fsc0; mul.rn.f32 %fg21, %fg21, %fsc0; cvt.rn.satfinite.e4m3x2.f32 %he0, %fg21, %fg20; st.shared.b16 [%rd12 +  40], %he0;
    mul.rn.f32 %fg22, %fg22, %fsc1; mul.rn.f32 %fg23, %fg23, %fsc1; cvt.rn.satfinite.e4m3x2.f32 %he1, %fg23, %fg22; st.shared.b16 [%rd13 +  40], %he1;
    mul.rn.f32 %fg24, %fg24, %fsc0; mul.rn.f32 %fg25, %fg25, %fsc0; cvt.rn.satfinite.e4m3x2.f32 %he0, %fg25, %fg24; st.shared.b16 [%rd12 +  48], %he0;
    mul.rn.f32 %fg26, %fg26, %fsc1; mul.rn.f32 %fg27, %fg27, %fsc1; cvt.rn.satfinite.e4m3x2.f32 %he1, %fg27, %fg26; st.shared.b16 [%rd13 +  48], %he1;
    mul.rn.f32 %fg28, %fg28, %fsc0; mul.rn.f32 %fg29, %fg29, %fsc0; cvt.rn.satfinite.e4m3x2.f32 %he0, %fg29, %fg28; st.shared.b16 [%rd12 +  56], %he0;
    mul.rn.f32 %fg30, %fg30, %fsc1; mul.rn.f32 %fg31, %fg31, %fsc1; cvt.rn.satfinite.e4m3x2.f32 %he1, %fg31, %fg30; st.shared.b16 [%rd13 +  56], %he1;
    griddepcontrol.launch_dependents;
    ld.param.u64 %rd14, [p_act_s];
    ld.param.u32 %r11, [p_I]; shr.u32 %r31, %r11, 5; // I / 32
    shl.b32 %r37, %r25, 1;                           // bx * 2
    setp.eq.u32 %p8, %r5, 0;
    and.pred %p4, %p0, %p8; @!%p4 bra L_MG64_SC1;
    add.u32 %r21, %r35, %r23; mul.wide.u32 %rd12, %r21, %r31; cvt.u64.u32 %rd13, %r37;
    add.u64 %rd12, %rd12, %rd13; shl.b64 %rd12, %rd12, 2; add.u64 %rd12, %rd14, %rd12;
    st.global.v2.f32 [%rd12], {%ft2, %ft3};
L_MG64_SC1:
    and.pred %p5, %p1, %p8; @!%p5 bra L_MG64_FLS;
    add.u32 %r21, %r35, %r24; mul.wide.u32 %rd12, %r21, %r31; cvt.u64.u32 %rd13, %r37;
    add.u64 %rd12, %rd12, %rd13; shl.b64 %rd12, %rd12, 2; add.u64 %rd12, %rd14, %rd12;
    st.global.v2.f32 [%rd12], {%ft6, %ft7};
L_MG64_FLS:
    bar.sync 0;
    ld.param.u64 %rd14, [p_act_q];
    // 64 B/row = 4 x 16B: 128 threads write 32 rows/iter x 2 iters
    and.b32 %r16, %r0, 3; shl.b32 %r20, %r16, 4; // col byte off 0,16,32,48
    shr.u32 %r17, %r0, 2;                        // row in 0..31
    add.u32 %r21, %r6, %r20; cvt.u64.u32 %rd15, %r21;
    setp.ge.u32 %p3, %r17, %r14; @%p3 bra L_MG64_FL1;
    shl.b32 %r31, %r17, 6; add.u32 %r31, %r31, %r20; cvt.u64.u32 %rd12, %r31; add.u64 %rd12, %rd10, %rd12;
    ld.shared.v4.u32 {%r32, %r33, %r34, %r31}, [%rd12];
    add.u32 %r30, %r35, %r17;
    mul.wide.u32 %rd13, %r30, %r11; add.u64 %rd13, %rd13, %rd15; add.u64 %rd13, %rd14, %rd13;
    st.global.v4.u32 [%rd13], {%r32, %r33, %r34, %r31};
L_MG64_FL1:
    add.u32 %r29, %r17, 32;
    setp.ge.u32 %p3, %r29, %r14; @%p3 bra L_MG64_EXIT;
    shl.b32 %r31, %r29, 6; add.u32 %r31, %r31, %r20; cvt.u64.u32 %rd12, %r31; add.u64 %rd12, %rd10, %rd12;
    ld.shared.v4.u32 {%r32, %r33, %r34, %r31}, [%rd12];
    add.u32 %r30, %r35, %r29;
    mul.wide.u32 %rd13, %r30, %r11; add.u64 %rd13, %rd13, %rd15; add.u64 %rd13, %rd14, %rd13;
    st.global.v4.u32 [%rd13], {%r32, %r33, %r34, %r31};
L_MG64_EXIT:
    ret;
}

// ============================================================================
// 5. q4_wgmma_fp8_moe_gu_split_b32_3s_n32
//    High-occupancy (6 CTAs/SM, ~68 regs, 38 KiB total SMEM) 3-stage N=32 Hopper
//    WGMMA FP8 MoE Gate/Up decode with block-32 activation scaling.
//    Zero weight re-reads up to cnt=32; 0-ULP bit-identical to b32_4s for any cnt >= 1.
//    Grid: (2*(I/64), grid_y, 1), Block: 128, DynSMEM: 36,864 B.
// ============================================================================
.visible .entry q4_wgmma_fp8_moe_gu_split_b32_3s_n32(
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
    .shared .align 16 .f32 s_xs[256];
    .shared .align 16 .f32 s_ws[16];
    .shared .align 16 .u32 s_tok[32];
    .reg .pred %p<14>, %px<2>;
    .reg .u32  %r<45>;
    .reg .u64  %rd<25>, %rd_wstep<4>, %rd_x0, %rd_x1, %rd_xsp, %rd_kbb;
    .reg .u64  %rd_da0, %rd_db0, %rd_da, %rd_db, %rd_ta, %rd_tb, %rd_sxs_cur, %rd_xsr;
    .reg .u64  %rd_sw0, %rd_sx0, %rd_sxs0, %rd_stok, %rd_dw, %rd_ds, %rd_pb;
    .reg .f32  %fa<16>, %ft<16>, %fx<4>, %fw<4>, %fws;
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
    @%p0 bra L_B32G3_EXIT;
    cvt.u64.u32 %rd7, %r32; shl.b64 %rd7, %rd7, 2; add.u64 %rd7, %rd4, %rd7;
    ld.global.u32 %r33, [%rd7];
    setp.eq.u32 %p0, %r33, 0;
    @%p0 bra L_B32G3_EXIT;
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
    shr.u32 %r15, %r10, 7;
    shl.b32 %r43, %r15, 2;
    shr.u32 %r34, %r5, 7;
    mul.wide.u32 %rd8, %r34, %r15; shl.b64 %rd8, %rd8, 2; add.u64 %rd_ds, %rd_ds, %rd8;
    setp.lt.u32 %p7, %r0, 4;
    @!%p7 bra L_B32G3_WS_DONE;
    cvt.u64.u32 %rd14, %r0; shl.b64 %rd14, %rd14, 4;
    add.u64 %rd15, %rd_ds, %rd14;
    ld.global.nc.v4.f32 {%fw0, %fw1, %fw2, %fw3}, [%rd15];
    mov.u64 %rd15, s_ws; add.u64 %rd15, %rd15, %rd14;
    st.shared.v4.f32 [%rd15], {%fw0, %fw1, %fw2, %fw3};
L_B32G3_WS_DONE:
    mul.wide.u32 %rd8, %r32, %r12; shl.b64 %rd8, %rd8, 2;
    add.u64 %rd_pb, %rd3, %rd8;
    mov.u64 %rd8, s_dyn; cvt.u64.u32 %rd10, %r18;
    add.u64 %rd_sw0, %rd8, %rd10;
    add.u64 %rd_sx0, %rd_sw0, 24576;
    and.b64 %rd_da0, %rd8, 0x3FFFF; shr.b64 %rd_da0, %rd_da0, 4; or.b64 %rd_da0, %rd_da0, 0x4000004000010000;
    add.u64 %rd_db0, %rd_da0, 1536;
    mov.u64 %rd_sxs0, s_xs;
    mov.u64 %rd_stok, s_tok;
    mov.u32 %r36, %ctaid.z; shl.b32 %r36, %r36, 5;
    mov.u32 %r41, %nctaid.z; shl.b32 %r41, %r41, 5;
L_B32G3_TB:
    setp.ge.u32 %p0, %r36, %r33;
    @%p0 bra L_B32G3_EXIT;
    sub.u32 %r37, %r33, %r36; min.u32 %r37, %r37, 32;
    sub.u32 %r38, %r37, 1;
    setp.lt.u32 %p1, %r0, 32;
    @!%p1 bra L_B32G3_PT_DONE;
    min.u32 %r25, %r0, %r38; add.u32 %r25, %r36, %r25;
    cvt.u64.u32 %rd14, %r25; shl.b64 %rd14, %rd14, 2;
    add.u64 %rd15, %rd_pb, %rd14; ld.global.u32 %r26, [%rd15];
    cvt.u64.u32 %rd14, %r0; shl.b64 %rd14, %rd14, 2;
    add.u64 %rd15, %rd_stok, %rd14; st.shared.u32 [%rd15], %r26;
L_B32G3_PT_DONE:
    bar.sync 0;
    setp.lt.u32 %px0, %r6, %r37;
    add.u32 %r21, %r6, 16; setp.lt.u32 %px1, %r21, %r37;
    cvt.u64.u32 %rd14, %r6; shl.b64 %rd14, %rd14, 2; add.u64 %rd14, %rd_stok, %rd14;
    ld.shared.u32 %r21, [%rd14 +  0]; shr.u32 %r21, %r21, 3; mul.wide.u32 %rd_x0, %r21, %r10; add.u64 %rd_x0, %rd_x0, %rd9; add.u64 %rd_x0, %rd0, %rd_x0;
    ld.shared.u32 %r21, [%rd14 + 64]; shr.u32 %r21, %r21, 3; mul.wide.u32 %rd_x1, %r21, %r10; add.u64 %rd_x1, %rd_x1, %rd9; add.u64 %rd_x1, %rd0, %rd_x1;
    setp.lt.u32 %p11, %r0, %r37;
    mov.u64 %rd_xsp, %rd1;
    @!%p11 bra L_B32G3_XSP_DONE;
    cvt.u64.u32 %rd14, %r0; shl.b64 %rd14, %rd14, 2; add.u64 %rd14, %rd_stok, %rd14;
    ld.shared.u32 %r21, [%rd14]; shr.u32 %r21, %r21, 3;
    mul.wide.u32 %rd_xsp, %r21, %r43; shl.b64 %rd_xsp, %rd_xsp, 2; add.u64 %rd_xsp, %rd1, %rd_xsp;
L_B32G3_XSP_DONE:
    mov.f32 %fa0, 0.0; mov.f32 %fa1, 0.0; mov.f32 %fa2, 0.0; mov.f32 %fa3, 0.0;
    mov.f32 %fa4, 0.0; mov.f32 %fa5, 0.0; mov.f32 %fa6, 0.0; mov.f32 %fa7, 0.0;
    mov.f32 %fa8, 0.0; mov.f32 %fa9, 0.0; mov.f32 %fa10, 0.0; mov.f32 %fa11, 0.0;
    mov.f32 %fa12, 0.0; mov.f32 %fa13, 0.0; mov.f32 %fa14, 0.0; mov.f32 %fa15, 0.0;
    @%p11 ld.global.v4.f32 {%fx0, %fx1, %fx2, %fx3}, [%rd_xsp];
    setp.gt.u32 %p13, %r37, 16;
    // Stage 0 (kb=0)
    cp.async.cg.shared.global [%rd_sw0 +    0], [%rd_dw], 16;
    add.u64 %rd20, %rd_dw, %rd_wstep1; cp.async.cg.shared.global [%rd_sw0 + 2048], [%rd20], 16;
    add.u64 %rd20, %rd_dw, %rd_wstep2; cp.async.cg.shared.global [%rd_sw0 + 4096], [%rd20], 16;
    add.u64 %rd20, %rd_dw, %rd_wstep3; cp.async.cg.shared.global [%rd_sw0 + 6144], [%rd20], 16;
    @%px0 cp.async.cg.shared.global [%rd_sx0 +    0], [%rd_x0], 16;
    @%px1 cp.async.cg.shared.global [%rd_sx0 + 2048], [%rd_x1], 16;
    cp.async.commit_group;
    // Stage 1 (kb=1)
    setp.gt.u32 %p7, %r15, 1;
    @!%p7 bra L_B32G3_XS0_ST;
    add.u64 %rd21, %rd_sw0, 8192;
    add.u64 %rd24, %rd_dw, 128;
    cp.async.cg.shared.global [%rd21 +    0], [%rd24], 16;
    add.u64 %rd20, %rd24, %rd_wstep1; cp.async.cg.shared.global [%rd21 + 2048], [%rd20], 16;
    add.u64 %rd20, %rd24, %rd_wstep2; cp.async.cg.shared.global [%rd21 + 4096], [%rd20], 16;
    add.u64 %rd20, %rd24, %rd_wstep3; cp.async.cg.shared.global [%rd21 + 6144], [%rd20], 16;
    add.u64 %rd22, %rd_sx0, 4096;
    @%px0 add.u64 %rd20, %rd_x0, 128; @%px0 cp.async.cg.shared.global [%rd22 +    0], [%rd20], 16;
    @%px1 add.u64 %rd20, %rd_x1, 128; @%px1 cp.async.cg.shared.global [%rd22 + 2048], [%rd20], 16;
    cp.async.commit_group;
L_B32G3_XS0_ST:
    cvt.u64.u32 %rd10, %r0; shl.b64 %rd10, %rd10, 2; add.u64 %rd10, %rd_sxs0, %rd10;
    @%p11 st.shared.f32 [%rd10 +   0], %fx0;
    @%p11 st.shared.f32 [%rd10 + 128], %fx1;
    @%p11 st.shared.f32 [%rd10 + 256], %fx2;
    @%p11 st.shared.f32 [%rd10 + 384], %fx3;
    mov.u32 %r20, 0;
    mov.u32 %r23, 0;
    mov.u32 %r24, 2;
L_B32G3_KB:
    add.u32 %r21, %r20, 1;
    setp.lt.u32 %p7, %r21, %r15;
    @%p7 cp.async.wait_group 1;
    @!%p7 cp.async.wait_group 0;
    bar.sync 0;
    fence.proxy.async.shared::cta;
    cvt.u64.u32 %rd14, %r23;
    shl.b64 %rd15, %rd14, 9; add.u64 %rd_da, %rd_da0, %rd15;
    shl.b64 %rd15, %rd14, 8; add.u64 %rd_db, %rd_db0, %rd15;
    mov.u64 %rd15, s_ws; cvt.u64.u32 %rd14, %r20; shl.b64 %rd14, %rd14, 2; add.u64 %rd15, %rd15, %rd14;
    ld.shared.f32 %fws, [%rd15];
    and.b32 %r29, %r20, 1;
    cvt.u64.u32 %rd14, %r29; shl.b64 %rd14, %rd14, 9;
    add.u64 %rd_sxs_cur, %rd_sxs0, %rd14;
    cvt.u64.u32 %rd14, %r14; shl.b64 %rd14, %rd14, 2;
    add.u64 %rd_sxs_cur, %rd_sxs_cur, %rd14;
    @%p13 bra L_B32G3_N32_LOOP;
    setp.le.u32 %p10, %r37, 8;
    @!%p10 bra L_B32G3_ISS_N16;
    wgmma.fence.sync.aligned;
    wgmma.mma_async.sync.aligned.m64n8k32.f32.e4m3.e4m3 {%ft0,%ft1,%ft2,%ft3},     %rd_da, %rd_db, 0, 1, 1;
    add.u64 %rd_ta, %rd_da, 2; add.u64 %rd_tb, %rd_db, 2;
    wgmma.mma_async.sync.aligned.m64n8k32.f32.e4m3.e4m3 {%ft4,%ft5,%ft6,%ft7},     %rd_ta, %rd_tb, 0, 1, 1;
    add.u64 %rd_ta, %rd_da, 4; add.u64 %rd_tb, %rd_db, 4;
    wgmma.mma_async.sync.aligned.m64n8k32.f32.e4m3.e4m3 {%ft8,%ft9,%ft10,%ft11},   %rd_ta, %rd_tb, 0, 1, 1;
    add.u64 %rd_ta, %rd_da, 6; add.u64 %rd_tb, %rd_db, 6;
    wgmma.mma_async.sync.aligned.m64n8k32.f32.e4m3.e4m3 {%ft12,%ft13,%ft14,%ft15}, %rd_ta, %rd_tb, 0, 1, 1;
    wgmma.commit_group.sync.aligned;
    bra L_B32G3_PF;
L_B32G3_ISS_N16:
    wgmma.fence.sync.aligned;
    wgmma.mma_async.sync.aligned.m64n16k32.f32.e4m3.e4m3 {%ft0,%ft1,%ft2,%ft3,%ft4,%ft5,%ft6,%ft7},       %rd_da, %rd_db, 0, 1, 1;
    add.u64 %rd_ta, %rd_da, 2; add.u64 %rd_tb, %rd_db, 2;
    wgmma.mma_async.sync.aligned.m64n16k32.f32.e4m3.e4m3 {%ft8,%ft9,%ft10,%ft11,%ft12,%ft13,%ft14,%ft15}, %rd_ta, %rd_tb, 0, 1, 1;
    wgmma.commit_group.sync.aligned;
L_B32G3_PF:
    add.u32 %r21, %r20, 2; setp.lt.u32 %p7, %r21, %r15; @!%p7 bra L_B32G3_PFXS;
    cvt.u64.u32 %rd14, %r24;
    shl.b64 %rd15, %rd14, 13; add.u64 %rd21, %rd_sw0, %rd15;
    shl.b64 %rd15, %rd14, 12; add.u64 %rd22, %rd_sx0, %rd15;
    cvt.u64.u32 %rd_kbb, %r21; shl.b64 %rd_kbb, %rd_kbb, 7; add.u64 %rd24, %rd_dw, %rd_kbb;
    cp.async.cg.shared.global [%rd21 +    0], [%rd24], 16;
    add.u64 %rd20, %rd24, %rd_wstep1; cp.async.cg.shared.global [%rd21 + 2048], [%rd20], 16;
    add.u64 %rd20, %rd24, %rd_wstep2; cp.async.cg.shared.global [%rd21 + 4096], [%rd20], 16;
    add.u64 %rd20, %rd24, %rd_wstep3; cp.async.cg.shared.global [%rd21 + 6144], [%rd20], 16;
    @%px0 add.u64 %rd20, %rd_x0, %rd_kbb; @%px0 cp.async.cg.shared.global [%rd22 + 0], [%rd20], 16;
    cp.async.commit_group;
    add.u32 %r24, %r24, 1; setp.eq.u32 %p8, %r24, 3; selp.u32 %r24, 0, %r24, %p8;
L_B32G3_PFXS:
    add.u32 %r21, %r20, 1; setp.lt.u32 %p7, %r21, %r15; @!%p7 bra L_B32G3_WAIT;
    cvt.u64.u32 %rd14, %r21; shl.b64 %rd14, %rd14, 4; add.u64 %rd15, %rd_xsp, %rd14;
    @%p11 ld.global.v4.f32 {%fx0, %fx1, %fx2, %fx3}, [%rd15];
    and.b32 %r29, %r21, 1; cvt.u64.u32 %rd14, %r29; shl.b64 %rd14, %rd14, 9;
    add.u64 %rd14, %rd_sxs0, %rd14; cvt.u64.u32 %rd15, %r0; shl.b64 %rd15, %rd15, 2; add.u64 %rd14, %rd14, %rd15;
    @%p11 st.shared.f32 [%rd14 +   0], %fx0; @%p11 st.shared.f32 [%rd14 + 128], %fx1;
    @%p11 st.shared.f32 [%rd14 + 256], %fx2; @%p11 st.shared.f32 [%rd14 + 384], %fx3;
L_B32G3_WAIT:
    wgmma.wait_group.sync.aligned 0;
    @!%p10 bra L_B32G3_ACC_N16;
    ld.shared.f32 %fx0, [%rd_sxs_cur +   0]; ld.shared.f32 %fx1, [%rd_sxs_cur +   4]; mul.rn.f32 %fx0, %fx0, %fws; mul.rn.f32 %fx1, %fx1, %fws; fma.rn.f32 %fa0, %ft0,  %fx0, %fa0; fma.rn.f32 %fa1, %ft1,  %fx1, %fa1; fma.rn.f32 %fa2, %ft2,  %fx0, %fa2; fma.rn.f32 %fa3, %ft3,  %fx1, %fa3;
    ld.shared.f32 %fx0, [%rd_sxs_cur + 128]; ld.shared.f32 %fx1, [%rd_sxs_cur + 132]; mul.rn.f32 %fx0, %fx0, %fws; mul.rn.f32 %fx1, %fx1, %fws; fma.rn.f32 %fa0, %ft4,  %fx0, %fa0; fma.rn.f32 %fa1, %ft5,  %fx1, %fa1; fma.rn.f32 %fa2, %ft6,  %fx0, %fa2; fma.rn.f32 %fa3, %ft7,  %fx1, %fa3;
    ld.shared.f32 %fx0, [%rd_sxs_cur + 256]; ld.shared.f32 %fx1, [%rd_sxs_cur + 260]; mul.rn.f32 %fx0, %fx0, %fws; mul.rn.f32 %fx1, %fx1, %fws; fma.rn.f32 %fa0, %ft8,  %fx0, %fa0; fma.rn.f32 %fa1, %ft9,  %fx1, %fa1; fma.rn.f32 %fa2, %ft10, %fx0, %fa2; fma.rn.f32 %fa3, %ft11, %fx1, %fa3;
    ld.shared.f32 %fx0, [%rd_sxs_cur + 384]; ld.shared.f32 %fx1, [%rd_sxs_cur + 388]; mul.rn.f32 %fx0, %fx0, %fws; mul.rn.f32 %fx1, %fx1, %fws; fma.rn.f32 %fa0, %ft12, %fx0, %fa0; fma.rn.f32 %fa1, %ft13, %fx1, %fa1; fma.rn.f32 %fa2, %ft14, %fx0, %fa2; fma.rn.f32 %fa3, %ft15, %fx1, %fa3;
    bra L_B32G3_KB_NEXT;
L_B32G3_ACC_N16:
    ld.shared.f32 %fx0, [%rd_sxs_cur +   0]; ld.shared.f32 %fx1, [%rd_sxs_cur +   4]; mul.rn.f32 %fx0, %fx0, %fws; mul.rn.f32 %fx1, %fx1, %fws; fma.rn.f32 %fa0, %ft0,  %fx0, %fa0; fma.rn.f32 %fa1, %ft1,  %fx1, %fa1; fma.rn.f32 %fa2, %ft2,  %fx0, %fa2; fma.rn.f32 %fa3, %ft3,  %fx1, %fa3;
    ld.shared.f32 %fx0, [%rd_sxs_cur +  32]; ld.shared.f32 %fx1, [%rd_sxs_cur +  36]; mul.rn.f32 %fx0, %fx0, %fws; mul.rn.f32 %fx1, %fx1, %fws; fma.rn.f32 %fa4, %ft4,  %fx0, %fa4; fma.rn.f32 %fa5, %ft5,  %fx1, %fa5; fma.rn.f32 %fa6, %ft6,  %fx0, %fa6; fma.rn.f32 %fa7, %ft7,  %fx1, %fa7;
    ld.shared.f32 %fx0, [%rd_sxs_cur + 128]; ld.shared.f32 %fx1, [%rd_sxs_cur + 132]; mul.rn.f32 %fx0, %fx0, %fws; mul.rn.f32 %fx1, %fx1, %fws; fma.rn.f32 %fa0, %ft8,  %fx0, %fa0; fma.rn.f32 %fa1, %ft9,  %fx1, %fa1; fma.rn.f32 %fa2, %ft10, %fx0, %fa2; fma.rn.f32 %fa3, %ft11, %fx1, %fa3;
    ld.shared.f32 %fx0, [%rd_sxs_cur + 160]; ld.shared.f32 %fx1, [%rd_sxs_cur + 164]; mul.rn.f32 %fx0, %fx0, %fws; mul.rn.f32 %fx1, %fx1, %fws; fma.rn.f32 %fa4, %ft12, %fx0, %fa4; fma.rn.f32 %fa5, %ft13, %fx1, %fa5; fma.rn.f32 %fa6, %ft14, %fx0, %fa6; fma.rn.f32 %fa7, %ft15, %fx1, %fa7;
    wgmma.fence.sync.aligned;
    add.u64 %rd_ta, %rd_da, 4; add.u64 %rd_tb, %rd_db, 4;
    wgmma.mma_async.sync.aligned.m64n16k32.f32.e4m3.e4m3 {%ft0,%ft1,%ft2,%ft3,%ft4,%ft5,%ft6,%ft7},       %rd_ta, %rd_tb, 0, 1, 1;
    add.u64 %rd_ta, %rd_da, 6; add.u64 %rd_tb, %rd_db, 6;
    wgmma.mma_async.sync.aligned.m64n16k32.f32.e4m3.e4m3 {%ft8,%ft9,%ft10,%ft11,%ft12,%ft13,%ft14,%ft15}, %rd_ta, %rd_tb, 0, 1, 1;
    wgmma.commit_group.sync.aligned;
    wgmma.wait_group.sync.aligned 0;
    ld.shared.f32 %fx0, [%rd_sxs_cur + 256]; ld.shared.f32 %fx1, [%rd_sxs_cur + 260]; mul.rn.f32 %fx0, %fx0, %fws; mul.rn.f32 %fx1, %fx1, %fws; fma.rn.f32 %fa0, %ft0,  %fx0, %fa0; fma.rn.f32 %fa1, %ft1,  %fx1, %fa1; fma.rn.f32 %fa2, %ft2,  %fx0, %fa2; fma.rn.f32 %fa3, %ft3,  %fx1, %fa3;
    ld.shared.f32 %fx0, [%rd_sxs_cur + 288]; ld.shared.f32 %fx1, [%rd_sxs_cur + 292]; mul.rn.f32 %fx0, %fx0, %fws; mul.rn.f32 %fx1, %fx1, %fws; fma.rn.f32 %fa4, %ft4,  %fx0, %fa4; fma.rn.f32 %fa5, %ft5,  %fx1, %fa5; fma.rn.f32 %fa6, %ft6,  %fx0, %fa6; fma.rn.f32 %fa7, %ft7,  %fx1, %fa7;
    ld.shared.f32 %fx0, [%rd_sxs_cur + 384]; ld.shared.f32 %fx1, [%rd_sxs_cur + 388]; mul.rn.f32 %fx0, %fx0, %fws; mul.rn.f32 %fx1, %fx1, %fws; fma.rn.f32 %fa0, %ft8,  %fx0, %fa0; fma.rn.f32 %fa1, %ft9,  %fx1, %fa1; fma.rn.f32 %fa2, %ft10, %fx0, %fa2; fma.rn.f32 %fa3, %ft11, %fx1, %fa3;
    ld.shared.f32 %fx0, [%rd_sxs_cur + 416]; ld.shared.f32 %fx1, [%rd_sxs_cur + 420]; mul.rn.f32 %fx0, %fx0, %fws; mul.rn.f32 %fx1, %fx1, %fws; fma.rn.f32 %fa4, %ft12, %fx0, %fa4; fma.rn.f32 %fa5, %ft13, %fx1, %fa5; fma.rn.f32 %fa6, %ft14, %fx0, %fa6; fma.rn.f32 %fa7, %ft15, %fx1, %fa7;
    bra L_B32G3_KB_NEXT;
L_B32G3_N32_LOOP:
    mov.u32 %r39, 0;
L_B32G3_N32_SB:
    cvt.u64.u32 %rd14, %r39; shl.b64 %rd15, %rd14, 1;
    add.u64 %rd_ta, %rd_da, %rd15; add.u64 %rd_tb, %rd_db, %rd15;
    shl.b64 %rd15, %rd14, 7; add.u64 %rd_xsr, %rd_sxs_cur, %rd15;
    wgmma.fence.sync.aligned;
    wgmma.mma_async.sync.aligned.m64n32k32.f32.e4m3.e4m3 {%ft0,%ft1,%ft2,%ft3,%ft4,%ft5,%ft6,%ft7,%ft8,%ft9,%ft10,%ft11,%ft12,%ft13,%ft14,%ft15}, %rd_ta, %rd_tb, 0, 1, 1;
    wgmma.commit_group.sync.aligned;
    setp.eq.u32 %p8, %r39, 0; @!%p8 bra L_B32G3_N32_WAIT;
    add.u32 %r21, %r20, 2; setp.lt.u32 %p7, %r21, %r15; @!%p7 bra L_B32G3_N32_PFXS;
    cvt.u64.u32 %rd14, %r24;
    shl.b64 %rd15, %rd14, 13; add.u64 %rd21, %rd_sw0, %rd15;
    shl.b64 %rd15, %rd14, 12; add.u64 %rd22, %rd_sx0, %rd15;
    cvt.u64.u32 %rd_kbb, %r21; shl.b64 %rd_kbb, %rd_kbb, 7; add.u64 %rd24, %rd_dw, %rd_kbb;
    cp.async.cg.shared.global [%rd21 +    0], [%rd24], 16;
    add.u64 %rd20, %rd24, %rd_wstep1; cp.async.cg.shared.global [%rd21 + 2048], [%rd20], 16;
    add.u64 %rd20, %rd24, %rd_wstep2; cp.async.cg.shared.global [%rd21 + 4096], [%rd20], 16;
    add.u64 %rd20, %rd24, %rd_wstep3; cp.async.cg.shared.global [%rd21 + 6144], [%rd20], 16;
    @%px0 add.u64 %rd20, %rd_x0, %rd_kbb; @%px0 cp.async.cg.shared.global [%rd22 +    0], [%rd20], 16;
    @%px1 add.u64 %rd20, %rd_x1, %rd_kbb; @%px1 cp.async.cg.shared.global [%rd22 + 2048], [%rd20], 16;
    cp.async.commit_group;
    add.u32 %r24, %r24, 1; setp.eq.u32 %p8, %r24, 3; selp.u32 %r24, 0, %r24, %p8;
L_B32G3_N32_PFXS:
    add.u32 %r21, %r20, 1; setp.lt.u32 %p7, %r21, %r15; @!%p7 bra L_B32G3_N32_WAIT;
    cvt.u64.u32 %rd14, %r21; shl.b64 %rd14, %rd14, 4; add.u64 %rd15, %rd_xsp, %rd14;
    @%p11 ld.global.v4.f32 {%fx0, %fx1, %fx2, %fx3}, [%rd15];
    and.b32 %r29, %r21, 1; cvt.u64.u32 %rd14, %r29; shl.b64 %rd14, %rd14, 9;
    add.u64 %rd14, %rd_sxs0, %rd14; cvt.u64.u32 %rd15, %r0; shl.b64 %rd15, %rd15, 2; add.u64 %rd14, %rd14, %rd15;
    @%p11 st.shared.f32 [%rd14 +   0], %fx0; @%p11 st.shared.f32 [%rd14 + 128], %fx1;
    @%p11 st.shared.f32 [%rd14 + 256], %fx2; @%p11 st.shared.f32 [%rd14 + 384], %fx3;
L_B32G3_N32_WAIT:
    wgmma.wait_group.sync.aligned 0;
    ld.shared.f32 %fx0, [%rd_xsr +  0]; ld.shared.f32 %fx1, [%rd_xsr +   4]; mul.rn.f32 %fx0, %fx0, %fws; mul.rn.f32 %fx1, %fx1, %fws; fma.rn.f32 %fa0,  %ft0,  %fx0, %fa0;  fma.rn.f32 %fa1,  %ft1,  %fx1, %fa1;  fma.rn.f32 %fa2,  %ft2,  %fx0, %fa2;  fma.rn.f32 %fa3,  %ft3,  %fx1, %fa3;
    ld.shared.f32 %fx0, [%rd_xsr + 32]; ld.shared.f32 %fx1, [%rd_xsr +  36]; mul.rn.f32 %fx0, %fx0, %fws; mul.rn.f32 %fx1, %fx1, %fws; fma.rn.f32 %fa4,  %ft4,  %fx0, %fa4;  fma.rn.f32 %fa5,  %ft5,  %fx1, %fa5;  fma.rn.f32 %fa6,  %ft6,  %fx0, %fa6;  fma.rn.f32 %fa7,  %ft7,  %fx1, %fa7;
    ld.shared.f32 %fx0, [%rd_xsr + 64]; ld.shared.f32 %fx1, [%rd_xsr +  68]; mul.rn.f32 %fx0, %fx0, %fws; mul.rn.f32 %fx1, %fx1, %fws; fma.rn.f32 %fa8,  %ft8,  %fx0, %fa8;  fma.rn.f32 %fa9,  %ft9,  %fx1, %fa9;  fma.rn.f32 %fa10, %ft10, %fx0, %fa10; fma.rn.f32 %fa11, %ft11, %fx1, %fa11;
    ld.shared.f32 %fx0, [%rd_xsr + 96]; ld.shared.f32 %fx1, [%rd_xsr + 100]; mul.rn.f32 %fx0, %fx0, %fws; mul.rn.f32 %fx1, %fx1, %fws; fma.rn.f32 %fa12, %ft12, %fx0, %fa12; fma.rn.f32 %fa13, %ft13, %fx1, %fa13; fma.rn.f32 %fa14, %ft14, %fx0, %fa14; fma.rn.f32 %fa15, %ft15, %fx1, %fa15;
    add.u32 %r39, %r39, 1; setp.lt.u32 %p9, %r39, 4; @%p9 bra L_B32G3_N32_SB;
L_B32G3_KB_NEXT:
    add.u32 %r20, %r20, 1;
    add.u32 %r23, %r23, 1; setp.eq.u32 %p8, %r23, 3; selp.u32 %r23, 0, %r23, %p8;
    setp.lt.u32 %p2, %r20, %r15;
    @%p2 bra L_B32G3_KB;
    bar.sync 0;
    mov.u64 %rd19, s_dyn;
    sub.u32 %r29, %r9, %r5; shl.b32 %r29, %r29, 2;
    add.u32 %r25, %r14, 0;  add.u32 %r26, %r25, 1; setp.lt.u32 %p4, %r25, %r37; @!%p4 bra L_B32G3_TR_SYNC;
    shl.b32 %r27, %r25, 8; add.u32 %r27, %r27, %r29; cvt.u64.u32 %rd15, %r27; add.u64 %rd15, %rd19, %rd15;
    st.shared.f32 [%rd15 +   0], %fa0; st.shared.f32 [%rd15 +  32], %fa2;
    setp.lt.u32 %p5, %r26, %r37; @!%p5 bra L_B32G3_TR_SYNC;
    st.shared.f32 [%rd15 + 256], %fa1; st.shared.f32 [%rd15 + 288], %fa3;
    add.u32 %r25, %r14, 8;  add.u32 %r26, %r25, 1; setp.lt.u32 %p4, %r25, %r37; @!%p4 bra L_B32G3_TR_SYNC;
    shl.b32 %r27, %r25, 8; add.u32 %r27, %r27, %r29; cvt.u64.u32 %rd15, %r27; add.u64 %rd15, %rd19, %rd15;
    st.shared.f32 [%rd15 +   0], %fa4; st.shared.f32 [%rd15 +  32], %fa6;
    setp.lt.u32 %p5, %r26, %r37; @!%p5 bra L_B32G3_TR_SYNC;
    st.shared.f32 [%rd15 + 256], %fa5; st.shared.f32 [%rd15 + 288], %fa7;
    add.u32 %r25, %r14, 16; add.u32 %r26, %r25, 1; setp.lt.u32 %p4, %r25, %r37; @!%p4 bra L_B32G3_TR_SYNC;
    shl.b32 %r27, %r25, 8; add.u32 %r27, %r27, %r29; cvt.u64.u32 %rd15, %r27; add.u64 %rd15, %rd19, %rd15;
    st.shared.f32 [%rd15 +   0], %fa8; st.shared.f32 [%rd15 +  32], %fa10;
    setp.lt.u32 %p5, %r26, %r37; @!%p5 bra L_B32G3_TR_SYNC;
    st.shared.f32 [%rd15 + 256], %fa9; st.shared.f32 [%rd15 + 288], %fa11;
    add.u32 %r25, %r14, 24; add.u32 %r26, %r25, 1; setp.lt.u32 %p4, %r25, %r37; @!%p4 bra L_B32G3_TR_SYNC;
    shl.b32 %r27, %r25, 8; add.u32 %r27, %r27, %r29; cvt.u64.u32 %rd15, %r27; add.u64 %rd15, %rd19, %rd15;
    st.shared.f32 [%rd15 +   0], %fa12; st.shared.f32 [%rd15 +  32], %fa14;
    setp.lt.u32 %p5, %r26, %r37; @!%p5 bra L_B32G3_TR_SYNC;
    st.shared.f32 [%rd15 + 256], %fa13; st.shared.f32 [%rd15 + 288], %fa15;
L_B32G3_TR_SYNC:
    bar.sync 0;
    griddepcontrol.launch_dependents;
    shr.u32 %r25, %r0, 4;
    and.b32 %r26, %r0, 15;
    shl.b32 %r28, %r26, 2; add.u32 %r28, %r5, %r28;
L_B32G3_CO:
    setp.ge.u32 %p4, %r25, %r37;
    @%p4 bra L_B32G3_ST_DONE;
    cvt.u64.u32 %rd14, %r25; shl.b64 %rd14, %rd14, 2;
    add.u64 %rd16, %rd_stok, %rd14; ld.shared.u32 %r27, [%rd16];
    shl.b32 %r29, %r25, 8; shl.b32 %r30, %r26, 4; add.u32 %r29, %r29, %r30;
    cvt.u64.u32 %rd18, %r29; add.u64 %rd18, %rd19, %rd18;
    ld.shared.v4.f32 {%fx0, %fx1, %fx2, %fx3}, [%rd18];
    mul.wide.u32 %rd15, %r27, %r11; cvt.u64.u32 %rd16, %r28; add.u64 %rd15, %rd15, %rd16;
    shl.b64 %rd15, %rd15, 2; add.u64 %rd15, %rd5, %rd15;
    st.global.v4.f32 [%rd15], {%fx0, %fx1, %fx2, %fx3};
    add.u32 %r25, %r25, 8;
    bra L_B32G3_CO;
L_B32G3_ST_DONE:
    add.u32 %r36, %r36, %r41;
    setp.lt.u32 %p0, %r36, %r33;
    @!%p0 bra L_B32G3_EXIT;
    bar.sync 0;
    bra L_B32G3_TB;
L_B32G3_EXIT:
    ret;
}

// ============================================================================
// 6. q4_wgmma_fp8_moe_down_b32_4s_n32
//    High-occupancy (4 CTAs/SM, ~74 regs, 51 KiB total SMEM) 4-stage N=32 Hopper
//    WGMMA FP8 MoE Down decode with ONE single barrier for the entire K=512
//    reduction and unrolled kb=0..3 ping-pong WGMMA+FMA overlap for N<=8.
//    Zero weight re-reads up to cnt=32; 0-ULP bit-identical to b32_4s for any cnt >= 1.
//    Grid: (H/64, grid_y, 1), Block: 128, DynSMEM: 49,152 B.
// ============================================================================
.visible .entry q4_wgmma_fp8_moe_down_b32_4s_n32(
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
    .shared .align 16 .f32 s_xs[512];
    .shared .align 16 .u32 s_tok[32];
    .shared .align 16 .f32 s_wt[32];
    .reg .pred %p<14>, %px<2>;
    .reg .u32  %r<44>;
    .reg .u64  %rd<26>, %rd_wstep<4>, %rd_x0, %rd_x1, %rd_xsp;
    .reg .u64  %rd_da0, %rd_db0, %rd_da, %rd_db, %rd_ta, %rd_tb, %rd_xsr;
    .reg .u64  %rd_sw0, %rd_sx0, %rd_sxs0, %rd_stok, %rd_swt, %rd_dw, %rd_ds, %rd_pb, %rd_wb;
    .reg .f32  %fa<16>, %ft<32>, %fx<16>, %fw<4>, %fws;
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
    @%p0 bra L_B32DN32_EXIT;
    cvt.u64.u32 %rd7, %r32; shl.b64 %rd7, %rd7, 2; add.u64 %rd7, %rd4, %rd7;
    ld.global.u32 %r33, [%rd7];
    setp.eq.u32 %p0, %r33, 0;
    @%p0 bra L_B32DN32_EXIT;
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
    shr.u32 %r15, %r11, 7;
    shl.b32 %r43, %r15, 2;
    shr.u32 %r34, %r5, 7;
    mul.wide.u32 %rd8, %r34, %r15; shl.b64 %rd8, %rd8, 2; add.u64 %rd_ds, %rd_ds, %rd8;
    ld.global.nc.v4.f32 {%fw0, %fw1, %fw2, %fw3}, [%rd_ds];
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
    mov.u32 %r36, %ctaid.z; shl.b32 %r36, %r36, 5;
    mov.u32 %r41, %nctaid.z; shl.b32 %r41, %r41, 5;
L_B32DN32_TB:
    setp.ge.u32 %p0, %r36, %r33;
    @%p0 bra L_B32DN32_EXIT;
    sub.u32 %r37, %r33, %r36; min.u32 %r37, %r37, 32;
    sub.u32 %r38, %r37, 1;
    setp.lt.u32 %p1, %r0, 32;
    @!%p1 bra L_B32DN32_PT_DONE;
    min.u32 %r25, %r0, %r38; add.u32 %r25, %r36, %r25;
    cvt.u64.u32 %rd14, %r25; shl.b64 %rd14, %rd14, 2;
    add.u64 %rd15, %rd_pb, %rd14; ld.global.u32 %r26, [%rd15];
    add.u64 %rd16, %rd_wb, %rd14; ld.global.f32 %fx0, [%rd16];
    cvt.u64.u32 %rd14, %r0; shl.b64 %rd14, %rd14, 2;
    add.u64 %rd15, %rd_stok, %rd14; st.shared.u32 [%rd15], %r26;
    add.u64 %rd16, %rd_swt,  %rd14; st.shared.f32 [%rd16], %fx0;
L_B32DN32_PT_DONE:
    bar.sync 0;
    setp.lt.u32 %px0, %r6, %r37;
    add.u32 %r21, %r6, 16; setp.lt.u32 %px1, %r21, %r37;
    cvt.u64.u32 %rd14, %r6; shl.b64 %rd14, %rd14, 2; add.u64 %rd14, %rd_stok, %rd14;
    ld.shared.u32 %r21, [%rd14 +  0]; mul.wide.u32 %rd_x0, %r21, %r11; add.u64 %rd_x0, %rd_x0, %rd9; add.u64 %rd_x0, %rd0, %rd_x0;
    ld.shared.u32 %r21, [%rd14 + 64]; mul.wide.u32 %rd_x1, %r21, %r11; add.u64 %rd_x1, %rd_x1, %rd9; add.u64 %rd_x1, %rd0, %rd_x1;
    setp.lt.u32 %p11, %r0, %r37;
    mov.u64 %rd_xsp, %rd1;
    @!%p11 bra L_B32DN32_XSP_DONE;
    cvt.u64.u32 %rd14, %r0; shl.b64 %rd14, %rd14, 2; add.u64 %rd14, %rd_stok, %rd14;
    ld.shared.u32 %r21, [%rd14];
    mul.wide.u32 %rd_xsp, %r21, %r43; shl.b64 %rd_xsp, %rd_xsp, 2; add.u64 %rd_xsp, %rd1, %rd_xsp;
L_B32DN32_XSP_DONE:
    mov.f32 %fa0, 0.0; mov.f32 %fa1, 0.0; mov.f32 %fa2, 0.0; mov.f32 %fa3, 0.0;
    mov.f32 %fa4, 0.0; mov.f32 %fa5, 0.0; mov.f32 %fa6, 0.0; mov.f32 %fa7, 0.0;
    mov.f32 %fa8, 0.0; mov.f32 %fa9, 0.0; mov.f32 %fa10, 0.0; mov.f32 %fa11, 0.0;
    mov.f32 %fa12, 0.0; mov.f32 %fa13, 0.0; mov.f32 %fa14, 0.0; mov.f32 %fa15, 0.0;
    @%p11 ld.global.v4.f32 {%fx0,  %fx1,  %fx2,  %fx3},  [%rd_xsp +  0];
    @%p11 ld.global.v4.f32 {%fx4,  %fx5,  %fx6,  %fx7},  [%rd_xsp + 16];
    @%p11 ld.global.v4.f32 {%fx8,  %fx9,  %fx10, %fx11}, [%rd_xsp + 32];
    @%p11 ld.global.v4.f32 {%fx12, %fx13, %fx14, %fx15}, [%rd_xsp + 48];
    // Issue ALL 4 K-blocks of W (32 KiB) + ALL 4 K-blocks of X (up to 16 KiB) in ONE burst
    cp.async.cg.shared.global [%rd_sw0 +    0], [%rd_dw], 16;
    add.u64 %rd20, %rd_dw, %rd_wstep1; cp.async.cg.shared.global [%rd_sw0 + 2048], [%rd20], 16;
    add.u64 %rd20, %rd_dw, %rd_wstep2; cp.async.cg.shared.global [%rd_sw0 + 4096], [%rd20], 16;
    add.u64 %rd20, %rd_dw, %rd_wstep3; cp.async.cg.shared.global [%rd_sw0 + 6144], [%rd20], 16;
    add.u64 %rd21, %rd_sw0,  8192; add.u64 %rd24, %rd_dw, 128;
    cp.async.cg.shared.global [%rd21 +    0], [%rd24], 16;
    add.u64 %rd20, %rd24, %rd_wstep1; cp.async.cg.shared.global [%rd21 + 2048], [%rd20], 16;
    add.u64 %rd20, %rd24, %rd_wstep2; cp.async.cg.shared.global [%rd21 + 4096], [%rd20], 16;
    add.u64 %rd20, %rd24, %rd_wstep3; cp.async.cg.shared.global [%rd21 + 6144], [%rd20], 16;
    add.u64 %rd21, %rd_sw0, 16384; add.u64 %rd24, %rd_dw, 256;
    cp.async.cg.shared.global [%rd21 +    0], [%rd24], 16;
    add.u64 %rd20, %rd24, %rd_wstep1; cp.async.cg.shared.global [%rd21 + 2048], [%rd20], 16;
    add.u64 %rd20, %rd24, %rd_wstep2; cp.async.cg.shared.global [%rd21 + 4096], [%rd20], 16;
    add.u64 %rd20, %rd24, %rd_wstep3; cp.async.cg.shared.global [%rd21 + 6144], [%rd20], 16;
    add.u64 %rd21, %rd_sw0, 24576; add.u64 %rd24, %rd_dw, 384;
    cp.async.cg.shared.global [%rd21 +    0], [%rd24], 16;
    add.u64 %rd20, %rd24, %rd_wstep1; cp.async.cg.shared.global [%rd21 + 2048], [%rd20], 16;
    add.u64 %rd20, %rd24, %rd_wstep2; cp.async.cg.shared.global [%rd21 + 4096], [%rd20], 16;
    add.u64 %rd20, %rd24, %rd_wstep3; cp.async.cg.shared.global [%rd21 + 6144], [%rd20], 16;
    @%px0 cp.async.cg.shared.global [%rd_sx0 +     0], [%rd_x0], 16;
    @%px0 add.u64 %rd20, %rd_x0, 128; @%px0 cp.async.cg.shared.global [%rd_sx0 +  4096], [%rd20], 16;
    @%px0 add.u64 %rd20, %rd_x0, 256; @%px0 cp.async.cg.shared.global [%rd_sx0 +  8192], [%rd20], 16;
    @%px0 add.u64 %rd20, %rd_x0, 384; @%px0 cp.async.cg.shared.global [%rd_sx0 + 12288], [%rd20], 16;
    setp.le.u32 %p12, %r37, 16; @%p12 bra L_B32DN32_X_DONE;
    @%px1 cp.async.cg.shared.global [%rd_sx0 +  2048], [%rd_x1], 16;
    @%px1 add.u64 %rd20, %rd_x1, 128; @%px1 cp.async.cg.shared.global [%rd_sx0 +  6144], [%rd20], 16;
    @%px1 add.u64 %rd20, %rd_x1, 256; @%px1 cp.async.cg.shared.global [%rd_sx0 + 10240], [%rd20], 16;
    @%px1 add.u64 %rd20, %rd_x1, 384; @%px1 cp.async.cg.shared.global [%rd_sx0 + 14336], [%rd20], 16;
L_B32DN32_X_DONE:
    cp.async.commit_group;
    // Store all 16 preloaded x_scales into s_xs[0..15][tid] (stride 128 B) while cp.async runs
    cvt.u64.u32 %rd10, %r0; shl.b64 %rd10, %rd10, 2; add.u64 %rd10, %rd_sxs0, %rd10;
    @%p11 st.shared.f32 [%rd10 +    0], %fx0;  @%p11 st.shared.f32 [%rd10 +  128], %fx1;
    @%p11 st.shared.f32 [%rd10 +  256], %fx2;  @%p11 st.shared.f32 [%rd10 +  384], %fx3;
    @%p11 st.shared.f32 [%rd10 +  512], %fx4;  @%p11 st.shared.f32 [%rd10 +  640], %fx5;
    @%p11 st.shared.f32 [%rd10 +  768], %fx6;  @%p11 st.shared.f32 [%rd10 +  896], %fx7;
    @%p11 st.shared.f32 [%rd10 + 1024], %fx8;  @%p11 st.shared.f32 [%rd10 + 1152], %fx9;
    @%p11 st.shared.f32 [%rd10 + 1280], %fx10; @%p11 st.shared.f32 [%rd10 + 1408], %fx11;
    @%p11 st.shared.f32 [%rd10 + 1536], %fx12; @%p11 st.shared.f32 [%rd10 + 1664], %fx13;
    @%p11 st.shared.f32 [%rd10 + 1792], %fx14; @%p11 st.shared.f32 [%rd10 + 1920], %fx15;
    cp.async.wait_group 0;
    bar.sync 0;
    fence.proxy.async.shared::cta;
    setp.le.u32 %p10, %r37, 8; @%p10 bra L_B32DN32_ALL4_N8;
    mov.u32 %r20, 0;
L_B32DN32_KB:
    cvt.u64.u32 %rd14, %r20;
    shl.b64 %rd15, %rd14, 9; add.u64 %rd_da, %rd_da0, %rd15;
    shl.b64 %rd15, %rd14, 8; add.u64 %rd_db, %rd_db0, %rd15;
    setp.eq.u32 %p7, %r20, 0; selp.f32 %fws, %fw0, %fw1, %p7;
    setp.eq.u32 %p7, %r20, 2; selp.f32 %fws, %fw2, %fws, %p7;
    setp.eq.u32 %p7, %r20, 3; selp.f32 %fws, %fw3, %fws, %p7;
    shl.b64 %rd15, %rd14, 9; add.u64 %rd_xsr, %rd_sxs0, %rd15;
    cvt.u64.u32 %rd14, %r14; shl.b64 %rd14, %rd14, 2; add.u64 %rd_xsr, %rd_xsr, %rd14;
    setp.le.u32 %p10, %r37, 16; @%p10 bra L_B32DN32_N16;
    // 17 <= N <= 32: 2+2 m64n32k32 sub-blocks
    wgmma.fence.sync.aligned;
    wgmma.mma_async.sync.aligned.m64n32k32.f32.e4m3.e4m3 {%ft0,%ft1,%ft2,%ft3,%ft4,%ft5,%ft6,%ft7,%ft8,%ft9,%ft10,%ft11,%ft12,%ft13,%ft14,%ft15}, %rd_da, %rd_db, 0, 1, 1;
    add.u64 %rd_ta, %rd_da, 2; add.u64 %rd_tb, %rd_db, 2;
    wgmma.mma_async.sync.aligned.m64n32k32.f32.e4m3.e4m3 {%ft16,%ft17,%ft18,%ft19,%ft20,%ft21,%ft22,%ft23,%ft24,%ft25,%ft26,%ft27,%ft28,%ft29,%ft30,%ft31}, %rd_ta, %rd_tb, 0, 1, 1;
    wgmma.commit_group.sync.aligned;
    wgmma.wait_group.sync.aligned 0;
    ld.shared.f32 %fx0, [%rd_xsr +   0]; ld.shared.f32 %fx1, [%rd_xsr +   4]; mul.rn.f32 %fx0, %fx0, %fws; mul.rn.f32 %fx1, %fx1, %fws; fma.rn.f32 %fa0,  %ft0,  %fx0, %fa0;  fma.rn.f32 %fa1,  %ft1,  %fx1, %fa1;  fma.rn.f32 %fa2,  %ft2,  %fx0, %fa2;  fma.rn.f32 %fa3,  %ft3,  %fx1, %fa3;
    ld.shared.f32 %fx0, [%rd_xsr +  32]; ld.shared.f32 %fx1, [%rd_xsr +  36]; mul.rn.f32 %fx0, %fx0, %fws; mul.rn.f32 %fx1, %fx1, %fws; fma.rn.f32 %fa4,  %ft4,  %fx0, %fa4;  fma.rn.f32 %fa5,  %ft5,  %fx1, %fa5;  fma.rn.f32 %fa6,  %ft6,  %fx0, %fa6;  fma.rn.f32 %fa7,  %ft7,  %fx1, %fa7;
    ld.shared.f32 %fx0, [%rd_xsr +  64]; ld.shared.f32 %fx1, [%rd_xsr +  68]; mul.rn.f32 %fx0, %fx0, %fws; mul.rn.f32 %fx1, %fx1, %fws; fma.rn.f32 %fa8,  %ft8,  %fx0, %fa8;  fma.rn.f32 %fa9,  %ft9,  %fx1, %fa9;  fma.rn.f32 %fa10, %ft10, %fx0, %fa10; fma.rn.f32 %fa11, %ft11, %fx1, %fa11;
    ld.shared.f32 %fx0, [%rd_xsr +  96]; ld.shared.f32 %fx1, [%rd_xsr + 100]; mul.rn.f32 %fx0, %fx0, %fws; mul.rn.f32 %fx1, %fx1, %fws; fma.rn.f32 %fa12, %ft12, %fx0, %fa12; fma.rn.f32 %fa13, %ft13, %fx1, %fa13; fma.rn.f32 %fa14, %ft14, %fx0, %fa14; fma.rn.f32 %fa15, %ft15, %fx1, %fa15;
    ld.shared.f32 %fx0, [%rd_xsr + 128]; ld.shared.f32 %fx1, [%rd_xsr + 132]; mul.rn.f32 %fx0, %fx0, %fws; mul.rn.f32 %fx1, %fx1, %fws; fma.rn.f32 %fa0,  %ft16, %fx0, %fa0;  fma.rn.f32 %fa1,  %ft17, %fx1, %fa1;  fma.rn.f32 %fa2,  %ft18, %fx0, %fa2;  fma.rn.f32 %fa3,  %ft19, %fx1, %fa3;
    ld.shared.f32 %fx0, [%rd_xsr + 160]; ld.shared.f32 %fx1, [%rd_xsr + 164]; mul.rn.f32 %fx0, %fx0, %fws; mul.rn.f32 %fx1, %fx1, %fws; fma.rn.f32 %fa4,  %ft20, %fx0, %fa4;  fma.rn.f32 %fa5,  %ft21, %fx1, %fa5;  fma.rn.f32 %fa6,  %ft22, %fx0, %fa6;  fma.rn.f32 %fa7,  %ft23, %fx1, %fa7;
    ld.shared.f32 %fx0, [%rd_xsr + 192]; ld.shared.f32 %fx1, [%rd_xsr + 196]; mul.rn.f32 %fx0, %fx0, %fws; mul.rn.f32 %fx1, %fx1, %fws; fma.rn.f32 %fa8,  %ft24, %fx0, %fa8;  fma.rn.f32 %fa9,  %ft25, %fx1, %fa9;  fma.rn.f32 %fa10, %ft26, %fx0, %fa10; fma.rn.f32 %fa11, %ft27, %fx1, %fa11;
    ld.shared.f32 %fx0, [%rd_xsr + 224]; ld.shared.f32 %fx1, [%rd_xsr + 228]; mul.rn.f32 %fx0, %fx0, %fws; mul.rn.f32 %fx1, %fx1, %fws; fma.rn.f32 %fa12, %ft28, %fx0, %fa12; fma.rn.f32 %fa13, %ft29, %fx1, %fa13; fma.rn.f32 %fa14, %ft30, %fx0, %fa14; fma.rn.f32 %fa15, %ft31, %fx1, %fa15;
    wgmma.fence.sync.aligned;
    add.u64 %rd_ta, %rd_da, 4; add.u64 %rd_tb, %rd_db, 4;
    wgmma.mma_async.sync.aligned.m64n32k32.f32.e4m3.e4m3 {%ft0,%ft1,%ft2,%ft3,%ft4,%ft5,%ft6,%ft7,%ft8,%ft9,%ft10,%ft11,%ft12,%ft13,%ft14,%ft15}, %rd_ta, %rd_tb, 0, 1, 1;
    add.u64 %rd_ta, %rd_da, 6; add.u64 %rd_tb, %rd_db, 6;
    wgmma.mma_async.sync.aligned.m64n32k32.f32.e4m3.e4m3 {%ft16,%ft17,%ft18,%ft19,%ft20,%ft21,%ft22,%ft23,%ft24,%ft25,%ft26,%ft27,%ft28,%ft29,%ft30,%ft31}, %rd_ta, %rd_tb, 0, 1, 1;
    wgmma.commit_group.sync.aligned;
    wgmma.wait_group.sync.aligned 0;
    ld.shared.f32 %fx0, [%rd_xsr + 256]; ld.shared.f32 %fx1, [%rd_xsr + 260]; mul.rn.f32 %fx0, %fx0, %fws; mul.rn.f32 %fx1, %fx1, %fws; fma.rn.f32 %fa0,  %ft0,  %fx0, %fa0;  fma.rn.f32 %fa1,  %ft1,  %fx1, %fa1;  fma.rn.f32 %fa2,  %ft2,  %fx0, %fa2;  fma.rn.f32 %fa3,  %ft3,  %fx1, %fa3;
    ld.shared.f32 %fx0, [%rd_xsr + 288]; ld.shared.f32 %fx1, [%rd_xsr + 292]; mul.rn.f32 %fx0, %fx0, %fws; mul.rn.f32 %fx1, %fx1, %fws; fma.rn.f32 %fa4,  %ft4,  %fx0, %fa4;  fma.rn.f32 %fa5,  %ft5,  %fx1, %fa5;  fma.rn.f32 %fa6,  %ft6,  %fx0, %fa6;  fma.rn.f32 %fa7,  %ft7,  %fx1, %fa7;
    ld.shared.f32 %fx0, [%rd_xsr + 320]; ld.shared.f32 %fx1, [%rd_xsr + 324]; mul.rn.f32 %fx0, %fx0, %fws; mul.rn.f32 %fx1, %fx1, %fws; fma.rn.f32 %fa8,  %ft8,  %fx0, %fa8;  fma.rn.f32 %fa9,  %ft9,  %fx1, %fa9;  fma.rn.f32 %fa10, %ft10, %fx0, %fa10; fma.rn.f32 %fa11, %ft11, %fx1, %fa11;
    ld.shared.f32 %fx0, [%rd_xsr + 352]; ld.shared.f32 %fx1, [%rd_xsr + 356]; mul.rn.f32 %fx0, %fx0, %fws; mul.rn.f32 %fx1, %fx1, %fws; fma.rn.f32 %fa12, %ft12, %fx0, %fa12; fma.rn.f32 %fa13, %ft13, %fx1, %fa13; fma.rn.f32 %fa14, %ft14, %fx0, %fa14; fma.rn.f32 %fa15, %ft15, %fx1, %fa15;
    ld.shared.f32 %fx0, [%rd_xsr + 384]; ld.shared.f32 %fx1, [%rd_xsr + 388]; mul.rn.f32 %fx0, %fx0, %fws; mul.rn.f32 %fx1, %fx1, %fws; fma.rn.f32 %fa0,  %ft16, %fx0, %fa0;  fma.rn.f32 %fa1,  %ft17, %fx1, %fa1;  fma.rn.f32 %fa2,  %ft18, %fx0, %fa2;  fma.rn.f32 %fa3,  %ft19, %fx1, %fa3;
    ld.shared.f32 %fx0, [%rd_xsr + 416]; ld.shared.f32 %fx1, [%rd_xsr + 420]; mul.rn.f32 %fx0, %fx0, %fws; mul.rn.f32 %fx1, %fx1, %fws; fma.rn.f32 %fa4,  %ft20, %fx0, %fa4;  fma.rn.f32 %fa5,  %ft21, %fx1, %fa5;  fma.rn.f32 %fa6,  %ft22, %fx0, %fa6;  fma.rn.f32 %fa7,  %ft23, %fx1, %fa7;
    ld.shared.f32 %fx0, [%rd_xsr + 448]; ld.shared.f32 %fx1, [%rd_xsr + 452]; mul.rn.f32 %fx0, %fx0, %fws; mul.rn.f32 %fx1, %fx1, %fws; fma.rn.f32 %fa8,  %ft24, %fx0, %fa8;  fma.rn.f32 %fa9,  %ft25, %fx1, %fa9;  fma.rn.f32 %fa10, %ft26, %fx0, %fa10; fma.rn.f32 %fa11, %ft27, %fx1, %fa11;
    ld.shared.f32 %fx0, [%rd_xsr + 480]; ld.shared.f32 %fx1, [%rd_xsr + 484]; mul.rn.f32 %fx0, %fx0, %fws; mul.rn.f32 %fx1, %fx1, %fws; fma.rn.f32 %fa12, %ft28, %fx0, %fa12; fma.rn.f32 %fa13, %ft29, %fx1, %fa13; fma.rn.f32 %fa14, %ft30, %fx0, %fa14; fma.rn.f32 %fa15, %ft31, %fx1, %fa15;
    bra L_B32DN32_KB_END;
L_B32DN32_N16:
    wgmma.fence.sync.aligned;
    wgmma.mma_async.sync.aligned.m64n16k32.f32.e4m3.e4m3 {%ft0,%ft1,%ft2,%ft3,%ft4,%ft5,%ft6,%ft7},       %rd_da, %rd_db, 0, 1, 1;
    add.u64 %rd_ta, %rd_da, 2; add.u64 %rd_tb, %rd_db, 2;
    wgmma.mma_async.sync.aligned.m64n16k32.f32.e4m3.e4m3 {%ft8,%ft9,%ft10,%ft11,%ft12,%ft13,%ft14,%ft15}, %rd_ta, %rd_tb, 0, 1, 1;
    add.u64 %rd_ta, %rd_da, 4; add.u64 %rd_tb, %rd_db, 4;
    wgmma.mma_async.sync.aligned.m64n16k32.f32.e4m3.e4m3 {%ft16,%ft17,%ft18,%ft19,%ft20,%ft21,%ft22,%ft23}, %rd_ta, %rd_tb, 0, 1, 1;
    add.u64 %rd_ta, %rd_da, 6; add.u64 %rd_tb, %rd_db, 6;
    wgmma.mma_async.sync.aligned.m64n16k32.f32.e4m3.e4m3 {%ft24,%ft25,%ft26,%ft27,%ft28,%ft29,%ft30,%ft31}, %rd_ta, %rd_tb, 0, 1, 1;
    wgmma.commit_group.sync.aligned;
    wgmma.wait_group.sync.aligned 0;
    ld.shared.f32 %fx0, [%rd_xsr +   0]; ld.shared.f32 %fx1, [%rd_xsr +   4]; mul.rn.f32 %fx0, %fx0, %fws; mul.rn.f32 %fx1, %fx1, %fws; fma.rn.f32 %fa0, %ft0,  %fx0, %fa0; fma.rn.f32 %fa1, %ft1,  %fx1, %fa1; fma.rn.f32 %fa2, %ft2,  %fx0, %fa2; fma.rn.f32 %fa3, %ft3,  %fx1, %fa3;
    ld.shared.f32 %fx0, [%rd_xsr +  32]; ld.shared.f32 %fx1, [%rd_xsr +  36]; mul.rn.f32 %fx0, %fx0, %fws; mul.rn.f32 %fx1, %fx1, %fws; fma.rn.f32 %fa4, %ft4,  %fx0, %fa4; fma.rn.f32 %fa5, %ft5,  %fx1, %fa5; fma.rn.f32 %fa6, %ft6,  %fx0, %fa6; fma.rn.f32 %fa7, %ft7,  %fx1, %fa7;
    ld.shared.f32 %fx0, [%rd_xsr + 128]; ld.shared.f32 %fx1, [%rd_xsr + 132]; mul.rn.f32 %fx0, %fx0, %fws; mul.rn.f32 %fx1, %fx1, %fws; fma.rn.f32 %fa0, %ft8,  %fx0, %fa0; fma.rn.f32 %fa1, %ft9,  %fx1, %fa1; fma.rn.f32 %fa2, %ft10, %fx0, %fa2; fma.rn.f32 %fa3, %ft11, %fx1, %fa3;
    ld.shared.f32 %fx0, [%rd_xsr + 160]; ld.shared.f32 %fx1, [%rd_xsr + 164]; mul.rn.f32 %fx0, %fx0, %fws; mul.rn.f32 %fx1, %fx1, %fws; fma.rn.f32 %fa4, %ft12, %fx0, %fa4; fma.rn.f32 %fa5, %ft13, %fx1, %fa5; fma.rn.f32 %fa6, %ft14, %fx0, %fa6; fma.rn.f32 %fa7, %ft15, %fx1, %fa7;
    ld.shared.f32 %fx0, [%rd_xsr + 256]; ld.shared.f32 %fx1, [%rd_xsr + 260]; mul.rn.f32 %fx0, %fx0, %fws; mul.rn.f32 %fx1, %fx1, %fws; fma.rn.f32 %fa0, %ft16, %fx0, %fa0; fma.rn.f32 %fa1, %ft17, %fx1, %fa1; fma.rn.f32 %fa2, %ft18, %fx0, %fa2; fma.rn.f32 %fa3, %ft19, %fx1, %fa3;
    ld.shared.f32 %fx0, [%rd_xsr + 288]; ld.shared.f32 %fx1, [%rd_xsr + 292]; mul.rn.f32 %fx0, %fx0, %fws; mul.rn.f32 %fx1, %fx1, %fws; fma.rn.f32 %fa4, %ft20, %fx0, %fa4; fma.rn.f32 %fa5, %ft21, %fx1, %fa5; fma.rn.f32 %fa6, %ft22, %fx0, %fa6; fma.rn.f32 %fa7, %ft23, %fx1, %fa7;
    ld.shared.f32 %fx0, [%rd_xsr + 384]; ld.shared.f32 %fx1, [%rd_xsr + 388]; mul.rn.f32 %fx0, %fx0, %fws; mul.rn.f32 %fx1, %fx1, %fws; fma.rn.f32 %fa0, %ft24, %fx0, %fa0; fma.rn.f32 %fa1, %ft25, %fx1, %fa1; fma.rn.f32 %fa2, %ft26, %fx0, %fa2; fma.rn.f32 %fa3, %ft27, %fx1, %fa3;
    ld.shared.f32 %fx0, [%rd_xsr + 416]; ld.shared.f32 %fx1, [%rd_xsr + 420]; mul.rn.f32 %fx0, %fx0, %fws; mul.rn.f32 %fx1, %fx1, %fws; fma.rn.f32 %fa4, %ft28, %fx0, %fa4; fma.rn.f32 %fa5, %ft29, %fx1, %fa5; fma.rn.f32 %fa6, %ft30, %fx0, %fa6; fma.rn.f32 %fa7, %ft31, %fx1, %fa7;
L_B32DN32_KB_END:
    add.u32 %r20, %r20, 1; setp.lt.u32 %p2, %r20, %r15; @%p2 bra L_B32DN32_KB;
    bra L_B32DN32_ST;
L_B32DN32_ALL4_N8:
    cvt.u64.u32 %rd14, %r14; shl.b64 %rd14, %rd14, 2; add.u64 %rd_xsr, %rd_sxs0, %rd14;
    mov.u64 %rd_da, %rd_da0; mov.u64 %rd_db, %rd_db0;
    wgmma.fence.sync.aligned;
    wgmma.mma_async.sync.aligned.m64n8k32.f32.e4m3.e4m3 {%ft0,%ft1,%ft2,%ft3},     %rd_da, %rd_db, 0, 1, 1;
    add.u64 %rd_ta, %rd_da, 2; add.u64 %rd_tb, %rd_db, 2;
    wgmma.mma_async.sync.aligned.m64n8k32.f32.e4m3.e4m3 {%ft4,%ft5,%ft6,%ft7},     %rd_ta, %rd_tb, 0, 1, 1;
    add.u64 %rd_ta, %rd_da, 4; add.u64 %rd_tb, %rd_db, 4;
    wgmma.mma_async.sync.aligned.m64n8k32.f32.e4m3.e4m3 {%ft8,%ft9,%ft10,%ft11},   %rd_ta, %rd_tb, 0, 1, 1;
    add.u64 %rd_ta, %rd_da, 6; add.u64 %rd_tb, %rd_db, 6;
    wgmma.mma_async.sync.aligned.m64n8k32.f32.e4m3.e4m3 {%ft12,%ft13,%ft14,%ft15}, %rd_ta, %rd_tb, 0, 1, 1;
    wgmma.commit_group.sync.aligned;
    add.u64 %rd_da, %rd_da0, 512; add.u64 %rd_db, %rd_db0, 256;
    wgmma.fence.sync.aligned;
    wgmma.mma_async.sync.aligned.m64n8k32.f32.e4m3.e4m3 {%ft16,%ft17,%ft18,%ft19}, %rd_da, %rd_db, 0, 1, 1;
    add.u64 %rd_ta, %rd_da, 2; add.u64 %rd_tb, %rd_db, 2;
    wgmma.mma_async.sync.aligned.m64n8k32.f32.e4m3.e4m3 {%ft20,%ft21,%ft22,%ft23}, %rd_ta, %rd_tb, 0, 1, 1;
    add.u64 %rd_ta, %rd_da, 4; add.u64 %rd_tb, %rd_db, 4;
    wgmma.mma_async.sync.aligned.m64n8k32.f32.e4m3.e4m3 {%ft24,%ft25,%ft26,%ft27}, %rd_ta, %rd_tb, 0, 1, 1;
    add.u64 %rd_ta, %rd_da, 6; add.u64 %rd_tb, %rd_db, 6;
    wgmma.mma_async.sync.aligned.m64n8k32.f32.e4m3.e4m3 {%ft28,%ft29,%ft30,%ft31}, %rd_ta, %rd_tb, 0, 1, 1;
    wgmma.commit_group.sync.aligned;
    wgmma.wait_group.sync.aligned 1;
    ld.shared.f32 %fx0, [%rd_xsr +    0]; ld.shared.f32 %fx1, [%rd_xsr +    4]; mul.rn.f32 %fx0, %fx0, %fw0; mul.rn.f32 %fx1, %fx1, %fw0; fma.rn.f32 %fa0, %ft0,  %fx0, %fa0; fma.rn.f32 %fa1, %ft1,  %fx1, %fa1; fma.rn.f32 %fa2, %ft2,  %fx0, %fa2; fma.rn.f32 %fa3, %ft3,  %fx1, %fa3;
    ld.shared.f32 %fx0, [%rd_xsr +  128]; ld.shared.f32 %fx1, [%rd_xsr +  132]; mul.rn.f32 %fx0, %fx0, %fw0; mul.rn.f32 %fx1, %fx1, %fw0; fma.rn.f32 %fa0, %ft4,  %fx0, %fa0; fma.rn.f32 %fa1, %ft5,  %fx1, %fa1; fma.rn.f32 %fa2, %ft6,  %fx0, %fa2; fma.rn.f32 %fa3, %ft7,  %fx1, %fa3;
    ld.shared.f32 %fx0, [%rd_xsr +  256]; ld.shared.f32 %fx1, [%rd_xsr +  260]; mul.rn.f32 %fx0, %fx0, %fw0; mul.rn.f32 %fx1, %fx1, %fw0; fma.rn.f32 %fa0, %ft8,  %fx0, %fa0; fma.rn.f32 %fa1, %ft9,  %fx1, %fa1; fma.rn.f32 %fa2, %ft10, %fx0, %fa2; fma.rn.f32 %fa3, %ft11, %fx1, %fa3;
    ld.shared.f32 %fx0, [%rd_xsr +  384]; ld.shared.f32 %fx1, [%rd_xsr +  388]; mul.rn.f32 %fx0, %fx0, %fw0; mul.rn.f32 %fx1, %fx1, %fw0; fma.rn.f32 %fa0, %ft12, %fx0, %fa0; fma.rn.f32 %fa1, %ft13, %fx1, %fa1; fma.rn.f32 %fa2, %ft14, %fx0, %fa2; fma.rn.f32 %fa3, %ft15, %fx1, %fa3;
    add.u64 %rd_da, %rd_da0, 1024; add.u64 %rd_db, %rd_db0, 512;
    wgmma.fence.sync.aligned;
    wgmma.mma_async.sync.aligned.m64n8k32.f32.e4m3.e4m3 {%ft0,%ft1,%ft2,%ft3},     %rd_da, %rd_db, 0, 1, 1;
    add.u64 %rd_ta, %rd_da, 2; add.u64 %rd_tb, %rd_db, 2;
    wgmma.mma_async.sync.aligned.m64n8k32.f32.e4m3.e4m3 {%ft4,%ft5,%ft6,%ft7},     %rd_ta, %rd_tb, 0, 1, 1;
    add.u64 %rd_ta, %rd_da, 4; add.u64 %rd_tb, %rd_db, 4;
    wgmma.mma_async.sync.aligned.m64n8k32.f32.e4m3.e4m3 {%ft8,%ft9,%ft10,%ft11},   %rd_ta, %rd_tb, 0, 1, 1;
    add.u64 %rd_ta, %rd_da, 6; add.u64 %rd_tb, %rd_db, 6;
    wgmma.mma_async.sync.aligned.m64n8k32.f32.e4m3.e4m3 {%ft12,%ft13,%ft14,%ft15}, %rd_ta, %rd_tb, 0, 1, 1;
    wgmma.commit_group.sync.aligned;
    wgmma.wait_group.sync.aligned 1;
    ld.shared.f32 %fx0, [%rd_xsr +  512]; ld.shared.f32 %fx1, [%rd_xsr +  516]; mul.rn.f32 %fx0, %fx0, %fw1; mul.rn.f32 %fx1, %fx1, %fw1; fma.rn.f32 %fa0, %ft16, %fx0, %fa0; fma.rn.f32 %fa1, %ft17, %fx1, %fa1; fma.rn.f32 %fa2, %ft18, %fx0, %fa2; fma.rn.f32 %fa3, %ft19, %fx1, %fa3;
    ld.shared.f32 %fx0, [%rd_xsr +  640]; ld.shared.f32 %fx1, [%rd_xsr +  644]; mul.rn.f32 %fx0, %fx0, %fw1; mul.rn.f32 %fx1, %fx1, %fw1; fma.rn.f32 %fa0, %ft20, %fx0, %fa0; fma.rn.f32 %fa1, %ft21, %fx1, %fa1; fma.rn.f32 %fa2, %ft22, %fx0, %fa2; fma.rn.f32 %fa3, %ft23, %fx1, %fa3;
    ld.shared.f32 %fx0, [%rd_xsr +  768]; ld.shared.f32 %fx1, [%rd_xsr +  772]; mul.rn.f32 %fx0, %fx0, %fw1; mul.rn.f32 %fx1, %fx1, %fw1; fma.rn.f32 %fa0, %ft24, %fx0, %fa0; fma.rn.f32 %fa1, %ft25, %fx1, %fa1; fma.rn.f32 %fa2, %ft26, %fx0, %fa2; fma.rn.f32 %fa3, %ft27, %fx1, %fa3;
    ld.shared.f32 %fx0, [%rd_xsr +  896]; ld.shared.f32 %fx1, [%rd_xsr +  900]; mul.rn.f32 %fx0, %fx0, %fw1; mul.rn.f32 %fx1, %fx1, %fw1; fma.rn.f32 %fa0, %ft28, %fx0, %fa0; fma.rn.f32 %fa1, %ft29, %fx1, %fa1; fma.rn.f32 %fa2, %ft30, %fx0, %fa2; fma.rn.f32 %fa3, %ft31, %fx1, %fa3;
    add.u64 %rd_da, %rd_da0, 1536; add.u64 %rd_db, %rd_db0, 768;
    wgmma.fence.sync.aligned;
    wgmma.mma_async.sync.aligned.m64n8k32.f32.e4m3.e4m3 {%ft16,%ft17,%ft18,%ft19}, %rd_da, %rd_db, 0, 1, 1;
    add.u64 %rd_ta, %rd_da, 2; add.u64 %rd_tb, %rd_db, 2;
    wgmma.mma_async.sync.aligned.m64n8k32.f32.e4m3.e4m3 {%ft20,%ft21,%ft22,%ft23}, %rd_ta, %rd_tb, 0, 1, 1;
    add.u64 %rd_ta, %rd_da, 4; add.u64 %rd_tb, %rd_db, 4;
    wgmma.mma_async.sync.aligned.m64n8k32.f32.e4m3.e4m3 {%ft24,%ft25,%ft26,%ft27}, %rd_ta, %rd_tb, 0, 1, 1;
    add.u64 %rd_ta, %rd_da, 6; add.u64 %rd_tb, %rd_db, 6;
    wgmma.mma_async.sync.aligned.m64n8k32.f32.e4m3.e4m3 {%ft28,%ft29,%ft30,%ft31}, %rd_ta, %rd_tb, 0, 1, 1;
    wgmma.commit_group.sync.aligned;
    wgmma.wait_group.sync.aligned 1;
    ld.shared.f32 %fx0, [%rd_xsr + 1024]; ld.shared.f32 %fx1, [%rd_xsr + 1028]; mul.rn.f32 %fx0, %fx0, %fw2; mul.rn.f32 %fx1, %fx1, %fw2; fma.rn.f32 %fa0, %ft0,  %fx0, %fa0; fma.rn.f32 %fa1, %ft1,  %fx1, %fa1; fma.rn.f32 %fa2, %ft2,  %fx0, %fa2; fma.rn.f32 %fa3, %ft3,  %fx1, %fa3;
    ld.shared.f32 %fx0, [%rd_xsr + 1152]; ld.shared.f32 %fx1, [%rd_xsr + 1156]; mul.rn.f32 %fx0, %fx0, %fw2; mul.rn.f32 %fx1, %fx1, %fw2; fma.rn.f32 %fa0, %ft4,  %fx0, %fa0; fma.rn.f32 %fa1, %ft5,  %fx1, %fa1; fma.rn.f32 %fa2, %ft6,  %fx0, %fa2; fma.rn.f32 %fa3, %ft7,  %fx1, %fa3;
    ld.shared.f32 %fx0, [%rd_xsr + 1280]; ld.shared.f32 %fx1, [%rd_xsr + 1284]; mul.rn.f32 %fx0, %fx0, %fw2; mul.rn.f32 %fx1, %fx1, %fw2; fma.rn.f32 %fa0, %ft8,  %fx0, %fa0; fma.rn.f32 %fa1, %ft9,  %fx1, %fa1; fma.rn.f32 %fa2, %ft10, %fx0, %fa2; fma.rn.f32 %fa3, %ft11, %fx1, %fa3;
    ld.shared.f32 %fx0, [%rd_xsr + 1408]; ld.shared.f32 %fx1, [%rd_xsr + 1412]; mul.rn.f32 %fx0, %fx0, %fw2; mul.rn.f32 %fx1, %fx1, %fw2; fma.rn.f32 %fa0, %ft12, %fx0, %fa0; fma.rn.f32 %fa1, %ft13, %fx1, %fa1; fma.rn.f32 %fa2, %ft14, %fx0, %fa2; fma.rn.f32 %fa3, %ft15, %fx1, %fa3;
    wgmma.wait_group.sync.aligned 0;
    ld.shared.f32 %fx0, [%rd_xsr + 1536]; ld.shared.f32 %fx1, [%rd_xsr + 1540]; mul.rn.f32 %fx0, %fx0, %fw3; mul.rn.f32 %fx1, %fx1, %fw3; fma.rn.f32 %fa0, %ft16, %fx0, %fa0; fma.rn.f32 %fa1, %ft17, %fx1, %fa1; fma.rn.f32 %fa2, %ft18, %fx0, %fa2; fma.rn.f32 %fa3, %ft19, %fx1, %fa3;
    ld.shared.f32 %fx0, [%rd_xsr + 1664]; ld.shared.f32 %fx1, [%rd_xsr + 1668]; mul.rn.f32 %fx0, %fx0, %fw3; mul.rn.f32 %fx1, %fx1, %fw3; fma.rn.f32 %fa0, %ft20, %fx0, %fa0; fma.rn.f32 %fa1, %ft21, %fx1, %fa1; fma.rn.f32 %fa2, %ft22, %fx0, %fa2; fma.rn.f32 %fa3, %ft23, %fx1, %fa3;
    ld.shared.f32 %fx0, [%rd_xsr + 1792]; ld.shared.f32 %fx1, [%rd_xsr + 1796]; mul.rn.f32 %fx0, %fx0, %fw3; mul.rn.f32 %fx1, %fx1, %fw3; fma.rn.f32 %fa0, %ft24, %fx0, %fa0; fma.rn.f32 %fa1, %ft25, %fx1, %fa1; fma.rn.f32 %fa2, %ft26, %fx0, %fa2; fma.rn.f32 %fa3, %ft27, %fx1, %fa3;
    ld.shared.f32 %fx0, [%rd_xsr + 1920]; ld.shared.f32 %fx1, [%rd_xsr + 1924]; mul.rn.f32 %fx0, %fx0, %fw3; mul.rn.f32 %fx1, %fx1, %fw3; fma.rn.f32 %fa0, %ft28, %fx0, %fa0; fma.rn.f32 %fa1, %ft29, %fx1, %fa1; fma.rn.f32 %fa2, %ft30, %fx0, %fa2; fma.rn.f32 %fa3, %ft31, %fx1, %fa3;
L_B32DN32_ST:
    bar.sync 0;
    mov.u64 %rd19, s_dyn;
    sub.u32 %r29, %r9, %r5; shl.b32 %r29, %r29, 2;
    add.u32 %r25, %r14, 0;  add.u32 %r26, %r25, 1; setp.lt.u32 %p4, %r25, %r37; @!%p4 bra L_B32DN32_TR_SYNC;
    shl.b32 %r27, %r25, 8; add.u32 %r27, %r27, %r29; cvt.u64.u32 %rd15, %r27; add.u64 %rd15, %rd19, %rd15;
    st.shared.f32 [%rd15 +   0], %fa0; st.shared.f32 [%rd15 +  32], %fa2;
    setp.lt.u32 %p5, %r26, %r37; @!%p5 bra L_B32DN32_TR_SYNC;
    st.shared.f32 [%rd15 + 256], %fa1; st.shared.f32 [%rd15 + 288], %fa3;
    add.u32 %r25, %r14, 8;  add.u32 %r26, %r25, 1; setp.lt.u32 %p4, %r25, %r37; @!%p4 bra L_B32DN32_TR_SYNC;
    shl.b32 %r27, %r25, 8; add.u32 %r27, %r27, %r29; cvt.u64.u32 %rd15, %r27; add.u64 %rd15, %rd19, %rd15;
    st.shared.f32 [%rd15 +   0], %fa4; st.shared.f32 [%rd15 +  32], %fa6;
    setp.lt.u32 %p5, %r26, %r37; @!%p5 bra L_B32DN32_TR_SYNC;
    st.shared.f32 [%rd15 + 256], %fa5; st.shared.f32 [%rd15 + 288], %fa7;
    add.u32 %r25, %r14, 16; add.u32 %r26, %r25, 1; setp.lt.u32 %p4, %r25, %r37; @!%p4 bra L_B32DN32_TR_SYNC;
    shl.b32 %r27, %r25, 8; add.u32 %r27, %r27, %r29; cvt.u64.u32 %rd15, %r27; add.u64 %rd15, %rd19, %rd15;
    st.shared.f32 [%rd15 +   0], %fa8; st.shared.f32 [%rd15 +  32], %fa10;
    setp.lt.u32 %p5, %r26, %r37; @!%p5 bra L_B32DN32_TR_SYNC;
    st.shared.f32 [%rd15 + 256], %fa9; st.shared.f32 [%rd15 + 288], %fa11;
    add.u32 %r25, %r14, 24; add.u32 %r26, %r25, 1; setp.lt.u32 %p4, %r25, %r37; @!%p4 bra L_B32DN32_TR_SYNC;
    shl.b32 %r27, %r25, 8; add.u32 %r27, %r27, %r29; cvt.u64.u32 %rd15, %r27; add.u64 %rd15, %rd19, %rd15;
    st.shared.f32 [%rd15 +   0], %fa12; st.shared.f32 [%rd15 +  32], %fa14;
    setp.lt.u32 %p5, %r26, %r37; @!%p5 bra L_B32DN32_TR_SYNC;
    st.shared.f32 [%rd15 + 256], %fa13; st.shared.f32 [%rd15 + 288], %fa15;
L_B32DN32_TR_SYNC:
    bar.sync 0;
    griddepcontrol.launch_dependents;
    shr.u32 %r25, %r0, 4;
    and.b32 %r26, %r0, 15;
    shl.b32 %r28, %r26, 2; add.u32 %r28, %r5, %r28;
L_B32DN32_CO:
    setp.ge.u32 %p4, %r25, %r37;
    @%p4 bra L_B32DN32_ST_DONE;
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
    bra L_B32DN32_CO;
L_B32DN32_ST_DONE:
    add.u32 %r36, %r36, %r41;
    setp.lt.u32 %p0, %r36, %r33;
    @!%p0 bra L_B32DN32_EXIT;
    bar.sync 0;
    bra L_B32DN32_TB;
L_B32DN32_EXIT:
    ret;
}
"#;
