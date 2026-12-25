//! Compact active-expert & unified 3-tier NVFP4 MoE Tensor Core kernels (`ptx_nvfp4_fast.rs`).
//!
//! Pure ASCII PTX 8.0 (`sm_80`..`sm_121`) built through `build_sm80_safe_fp8_fp4_ptx`:
//! 1. `q4_nvfp4_bucket_compact_f32`   - 1-CTA compaction of active experts into `bucket_cnt[256..512]`
//! 2. `q4_nvfp4_moe_compact_tc_gu`    - Full-VRAM slab NVFP4 Gate+Up+SwiGLU over compact active experts (`grid_y = min(m*8, 256)`)
//! 3. `q4_nvfp4_moe_compact_tc_down`  - Full-VRAM slab NVFP4 Down+Weight+Scatter over compact active experts
//! 4. `q4_nvfp4_moe_tasks_tc_gu`      - 3-Tier `Qwen4ExpertTask` NVFP4 Gate+Up+SwiGLU (bit-identical HMMA to `compact_tc_gu`)
//! 5. `q4_nvfp4_moe_tasks_tc_down`    - 3-Tier `Qwen4ExpertTask` NVFP4 Down+Weight+Scatter (bit-identical HMMA to `compact_tc_down`)
//!
//! Eliminates >96% empty CTAs at B=1..8 (32x fewer CTAs at B=1) and guarantees 0-ULP placement
//! invariance across full-VRAM slab and 3-tier VRAM/RAM/NVMe offload budgets (W3.1 + W3.3).

pub const COCOON_NV_NVFP4_FAST_PTX: &str = r#"
.version 8.0
.target sm_80
.address_size 64

// ============================================================================
// 1. q4_nvfp4_bucket_compact_f32 (1-CTA Active Expert Compaction into cnt[256..512])
//    Grid: (1, 1, 1), Block: (256, 1, 1). Pure SM80+.
// ============================================================================
.visible .entry q4_nvfp4_bucket_compact_f32(
    .param .u64 p_bucket_cnt
)
{
    .shared .align 4 .u32 s_act[264];
    .reg .pred %p<4>;
    .reg .u32 %r<12>;
    .reg .u64 %rd<8>;

    ld.param.u64 %rd0, [p_bucket_cnt];
    mov.u32 %r0, %tid.x;
    cvt.u64.u32 %rd1, %r0; shl.b64 %rd1, %rd1, 2;
    add.u64 %rd2, %rd0, %rd1;
    ld.global.nc.u32 %r1, [%rd2];

    mov.u64 %rd3, s_act; add.u64 %rd4, %rd3, %rd1;
    mov.u32 %r2, 0xffffffff;
    st.shared.u32 [%rd4], %r2;

    setp.gt.u32 %p0, %r1, 0;
    vote.sync.ballot.b32 %r2, %p0, 0xffffffff;
    popc.b32 %r3, %r2;
    shr.u32 %r4, %r0, 5;
    and.b32 %r5, %r0, 31;
    mov.u32 %r6, 1; shl.b32 %r6, %r6, %r5; sub.u32 %r6, %r6, 1;
    and.b32 %r6, %r2, %r6;
    popc.b32 %r6, %r6;
    setp.eq.u32 %p1, %r5, 0;
    add.u64 %rd5, %rd3, 1024; cvt.u64.u32 %rd6, %r4; shl.b64 %rd6, %rd6, 2; add.u64 %rd5, %rd5, %rd6;
    @%p1 st.shared.u32 [%rd5], %r3;
    bar.sync 0;

    mov.u32 %r7, 0;
    mov.u32 %r8, 0;
L_N4BC_WSUM:
    setp.ge.u32 %p2, %r8, %r4;
    @%p2 bra L_N4BC_SCAT;
    add.u64 %rd5, %rd3, 1024; cvt.u64.u32 %rd6, %r8; shl.b64 %rd6, %rd6, 2; add.u64 %rd5, %rd5, %rd6;
    ld.shared.u32 %r9, [%rd5];
    add.u32 %r7, %r7, %r9;
    add.u32 %r8, %r8, 1;
    bra L_N4BC_WSUM;

L_N4BC_SCAT:
    add.u32 %r7, %r7, %r6;
    @!%p0 bra L_N4BC_WR;
    cvt.u64.u32 %rd6, %r7; shl.b64 %rd6, %rd6, 2; add.u64 %rd6, %rd3, %rd6;
    st.shared.u32 [%rd6], %r0;
L_N4BC_WR:
    bar.sync 0;
    ld.shared.u32 %r9, [%rd4];
    st.global.u32 [%rd2 + 1024], %r9;
    ret;
}

// ============================================================================
// 2. q4_nvfp4_moe_compact_tc_gu (Compact Active-Expert BK=128 NVFP4 TC Gate+Up!)
//    Grid: (I/16, min(m*8, 256), 1), Block: (128, 1, 1). Bit-exact with grouped_tc_gu.
// ============================================================================
.visible .entry q4_nvfp4_moe_compact_tc_gu(
    .param .u64 p_x,
    .param .u64 p_slab,
    .param .u64 p_scale2,
    .param .u64 p_bucket_pairs,
    .param .u64 p_bucket_cnt,
    .param .u64 p_act_out,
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
    .shared .align 16 .b8 s_gu_red[4096];
    .shared .align 8  .u64 s_xptr[8];
    .shared .align 16 .b8 s_x[8704];
    .shared .align 16 .b8 s_w[5120];
    .shared .align 16 .b8 s_s[512];
    .reg .pred %p<12>;
    .reg .u32 %r<44>;
    .reg .u64 %rd<38>;
    .reg .f32 %f<30>;
    .reg .b16 %he0;
    .reg .b32 %ma<4>, %mb<2>, %sc<3>, %hx<2>;

    ld.param.u64 %rd0, [p_x];
    ld.param.u64 %rd1, [p_slab];
    ld.param.u64 %rd2, [p_scale2];
    ld.param.u64 %rd3, [p_bucket_pairs];
    ld.param.u64 %rd4, [p_bucket_cnt];
    ld.param.u64 %rd5, [p_act_out];
    ld.param.u64 %rd6, [p_stride];
    ld.param.u32 %r10, [p_off_gw];
    ld.param.u32 %r11, [p_off_gs];
    ld.param.u32 %r12, [p_off_uw];
    ld.param.u32 %r13, [p_off_us];
    ld.param.u32 %r14, [p_H];
    ld.param.u32 %r15, [p_I];
    ld.param.u32 %r16, [p_max_m];

    // Indirect active expert lookup from bucket_cnt[256 + ctaid.y]
    mov.u32 %r41, %ctaid.y;
    add.u32 %r42, %r41, 256;
    cvt.u64.u32 %rd7, %r42; shl.b64 %rd7, %rd7, 2; add.u64 %rd7, %rd4, %rd7;
    ld.global.nc.u32 %r5, [%rd7];
    setp.eq.u32 %p0, %r5, 0xffffffff;
    @%p0 bra L_N4CGU_EXIT;

    cvt.u64.u32 %rd7, %r5; shl.b64 %rd7, %rd7, 2; add.u64 %rd7, %rd4, %rd7;
    ld.global.nc.u32 %r17, [%rd7];
    setp.eq.u32 %p0, %r17, 0;
    @%p0 bra L_N4CGU_EXIT;

    mul.lo.u32 %r19, %r5, 3; cvt.u64.u32 %rd7, %r19; shl.b64 %rd7, %rd7, 2; add.u64 %rd7, %rd2, %rd7;
    ld.global.nc.f32 %f24, [%rd7 + 0];
    ld.global.nc.f32 %f25, [%rd7 + 4];

    mov.u32 %r0, %tid.x;
    shr.u32 %r1, %r0, 5;
    and.b32 %r2, %r0, 31;
    shr.u32 %r3, %r2, 2;
    and.b32 %r4, %r2, 3;
    shl.b32 %r18, %r4, 1;

    mov.u32 %r6, %ctaid.x; shl.b32 %r6, %r6, 4;
    add.u32 %r7, %r6, %r3;

    cvt.u64.u32 %rd7, %r5; mul.lo.u64 %rd7, %rd7, %rd6; add.u64 %rd7, %rd1, %rd7;
    shr.u32 %r9,  %r14, 1;
    shr.u32 %r8,  %r14, 4;
    shr.u32 %r19, %r14, 7;

    shl.b32 %r35, %r4, 4;
    cvt.u64.u32 %rd8, %r35;
    mul.wide.u32 %rd9, %r7, %r9; add.u64 %rd9, %rd9, %rd8;
    cvt.u64.u32 %rd10, %r10; add.u64 %rd10, %rd7, %rd10; add.u64 %rd10, %rd10, %rd9;
    cvt.u64.u32 %rd12, %r12; add.u64 %rd12, %rd7, %rd12; add.u64 %rd12, %rd12, %rd9;
    cvt.u64.u32 %rd11, %r14; shl.b64 %rd11, %rd11, 2;

    setp.lt.u32 %p9, %r2, 16;
    add.u32 %r36, %r6, %r2;
    mul.wide.u32 %rd8, %r36, %r8;
    cvt.u64.u32 %rd14, %r11; add.u64 %rd14, %rd7, %rd14; add.u64 %rd14, %rd14, %rd8;
    cvt.u64.u32 %rd16, %r13; add.u64 %rd16, %rd7, %rd16; add.u64 %rd16, %rd16, %rd8;

    mul.wide.u32 %rd18, %r5, %r16; shl.b64 %rd18, %rd18, 2; add.u64 %rd18, %rd3, %rd18;

    mov.u64 %rd28, s_x;
    mul.lo.u32 %r21, %r1, 2176;
    shl.b32 %r22, %r2, 3; add.u32 %r22, %r21, %r22;
    cvt.u64.u32 %rd29, %r22; add.u64 %rd29, %rd28, %rd29;
    mul.lo.u32 %r22, %r3, 272; add.u32 %r22, %r21, %r22; shl.b32 %r24, %r4, 2; add.u32 %r22, %r22, %r24;
    cvt.u64.u32 %rd30, %r22; add.u64 %rd30, %rd28, %rd30;

    mov.u64 %rd31, s_w;
    mul.lo.u32 %r21, %r1, 1280;
    mul.lo.u32 %r22, %r3, 80; add.u32 %r22, %r21, %r22;
    add.u32 %r24, %r22, %r35; cvt.u64.u32 %rd32, %r24; add.u64 %rd32, %rd31, %rd32;
    add.u32 %r24, %r22, %r4;  cvt.u64.u32 %rd33, %r24; add.u64 %rd33, %rd31, %rd33;

    mov.u64 %rd34, s_s;
    shl.b32 %r21, %r1, 7;
    shl.b32 %r22, %r2, 3; add.u32 %r22, %r21, %r22;
    cvt.u64.u32 %rd35, %r22; add.u64 %rd35, %rd34, %rd35;
    shl.b32 %r22, %r3, 3; add.u32 %r22, %r21, %r22;
    cvt.u64.u32 %rd36, %r22; add.u64 %rd36, %rd34, %rd36;

    setp.lt.u32 %p8, %r0, 8;
    mov.u32 %r20, 0;
L_N4CGU_T0:
    setp.ge.u32 %p1, %r20, %r17;
    @%p1 bra L_N4CGU_EXIT;

    @!%p8 bra L_N4CGU_XP_SYNC;
    add.u32 %r21, %r20, %r0;
    setp.lt.u32 %p2, %r21, %r17;
    mov.u64 %rd19, 0;
    @!%p2 bra L_N4CGU_XP_ST;
    cvt.u64.u32 %rd20, %r21; shl.b64 %rd20, %rd20, 2; add.u64 %rd20, %rd18, %rd20;
    ld.global.nc.u32 %r22, [%rd20];
    shr.u32 %r22, %r22, 3;
    mul.wide.u32 %rd19, %r22, %r14; shl.b64 %rd19, %rd19, 2; add.u64 %rd19, %rd0, %rd19;
L_N4CGU_XP_ST:
    mov.u64 %rd20, s_xptr; cvt.u64.u32 %rd21, %r0; shl.b64 %rd21, %rd21, 3; add.u64 %rd20, %rd20, %rd21;
    st.shared.u64 [%rd20], %rd19;
L_N4CGU_XP_SYNC:
    bar.sync 0;

    mov.f32 %f0, 0.0; mov.f32 %f1, 0.0; mov.f32 %f2, 0.0; mov.f32 %f3, 0.0;
    mov.f32 %f4, 0.0; mov.f32 %f5, 0.0; mov.f32 %f6, 0.0; mov.f32 %f7, 0.0;

    mov.u32 %r23, %r1;
L_N4CGU_BLK:
    setp.ge.u32 %p3, %r23, %r19;
    @%p3 bra L_N4CGU_RED;

    shl.b32 %r24, %r23, 7;
    shl.b32 %r25, %r2, 2; add.u32 %r25, %r24, %r25;
    cvt.u64.u32 %rd20, %r25; shl.b64 %rd20, %rd20, 2;
    mov.u64 %rd21, s_xptr;
    mov.u64 %rd22, %rd29;
    mov.u32 %r25, 0;
L_N4CGU_LDX:
    ld.shared.u64 %rd19, [%rd21];
    setp.ne.u64 %p2, %rd19, 0;
    mov.f32 %f16, 0.0; mov.f32 %f17, 0.0; mov.f32 %f18, 0.0; mov.f32 %f19, 0.0;
    @!%p2 bra L_N4CGU_LDX_ST;
    add.u64 %rd23, %rd19, %rd20;
    ld.global.nc.v4.f32 {%f16, %f17, %f18, %f19}, [%rd23];
L_N4CGU_LDX_ST:
    cvt.rn.f16x2.f32 %hx0, %f17, %f16;
    cvt.rn.f16x2.f32 %hx1, %f19, %f18;
    st.shared.v2.b32 [%rd22], {%hx0, %hx1};
    add.u64 %rd21, %rd21, 8;
    add.u64 %rd22, %rd22, 272;
    add.u32 %r25, %r25, 1;
    setp.lt.u32 %p4, %r25, 8;
    @%p4 bra L_N4CGU_LDX;

    shl.b32 %r25, %r23, 6; cvt.u64.u32 %rd13, %r25;
    shl.b32 %r25, %r23, 3; cvt.u64.u32 %rd15, %r25;
    add.u64 %rd20, %rd10, %rd13;
    ld.global.nc.v4.u32 {%r37, %r38, %r39, %r40}, [%rd20]; st.shared.v4.u32 [%rd32 +   0], {%r37, %r38, %r39, %r40};
    add.u64 %rd20, %rd20, %rd11;
    ld.global.nc.v4.u32 {%r37, %r38, %r39, %r40}, [%rd20]; st.shared.v4.u32 [%rd32 + 640], {%r37, %r38, %r39, %r40};
    @!%p9 bra L_N4CGU_WS_G;
    add.u64 %rd21, %rd14, %rd15; ld.global.nc.u64 %rd37, [%rd21]; st.shared.u64 [%rd35], %rd37;
L_N4CGU_WS_G:
    bar.warp.sync 0xffffffff;

    mov.u64 %rd20, %rd33;
    mov.u64 %rd21, %rd36;
    mov.u64 %rd22, %rd30;
    mov.u32 %r25, 0;
L_N4CGU_SUB_G:
    ld.shared.u8 %r26, [%rd21 +  0]; ld.shared.u8 %r27, [%rd21 + 64];
    shl.b32 %r27, %r27, 8; or.b32 %r26, %r26, %r27; cvt.u16.u32 %he0, %r26;
    // @E4M3X2_F16X2 %he0 %sc0
    prmt.b32 %sc1, %sc0, 0, 0x1010; prmt.b32 %sc2, %sc0, 0, 0x3232;
    ld.shared.u8 %r26, [%rd20 +   0]; ld.shared.u8 %r27, [%rd20 +   4];
    shl.b32 %r27, %r27, 8; or.b32 %r26, %r26, %r27;
    // @E2M1X4_F16X2 %r26 %ma0 %ma2 %r28 %r29 %r30
    mul.rn.f16x2 %ma0, %ma0, %sc1; mul.rn.f16x2 %ma2, %ma2, %sc1;
    ld.shared.u8 %r26, [%rd20 + 640]; ld.shared.u8 %r27, [%rd20 + 644];
    shl.b32 %r27, %r27, 8; or.b32 %r26, %r26, %r27;
    // @E2M1X4_F16X2 %r26 %ma1 %ma3 %r28 %r29 %r30
    mul.rn.f16x2 %ma1, %ma1, %sc2; mul.rn.f16x2 %ma3, %ma3, %sc2;
    ld.shared.b32 %mb0, [%rd22 + 0]; ld.shared.b32 %mb1, [%rd22 + 16];
    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%f0, %f1, %f2, %f3}, {%ma0, %ma1, %ma2, %ma3}, {%mb0, %mb1}, {%f0, %f1, %f2, %f3};
    add.u64 %rd20, %rd20, 8; add.u64 %rd21, %rd21, 1; add.u64 %rd22, %rd22, 32;
    add.u32 %r25, %r25, 1; setp.lt.u32 %p4, %r25, 8; @%p4 bra L_N4CGU_SUB_G;
    bar.warp.sync 0xffffffff;

    add.u64 %rd20, %rd12, %rd13;
    ld.global.nc.v4.u32 {%r37, %r38, %r39, %r40}, [%rd20]; st.shared.v4.u32 [%rd32 +   0], {%r37, %r38, %r39, %r40};
    add.u64 %rd20, %rd20, %rd11;
    ld.global.nc.v4.u32 {%r37, %r38, %r39, %r40}, [%rd20]; st.shared.v4.u32 [%rd32 + 640], {%r37, %r38, %r39, %r40};
    @!%p9 bra L_N4CGU_WS_U;
    add.u64 %rd21, %rd16, %rd15; ld.global.nc.u64 %rd37, [%rd21]; st.shared.u64 [%rd35], %rd37;
L_N4CGU_WS_U:
    bar.warp.sync 0xffffffff;

    mov.u64 %rd20, %rd33;
    mov.u64 %rd21, %rd36;
    mov.u64 %rd22, %rd30;
    mov.u32 %r25, 0;
L_N4CGU_SUB_U:
    ld.shared.u8 %r26, [%rd21 +  0]; ld.shared.u8 %r27, [%rd21 + 64];
    shl.b32 %r27, %r27, 8; or.b32 %r26, %r26, %r27; cvt.u16.u32 %he0, %r26;
    // @E4M3X2_F16X2 %he0 %sc0
    prmt.b32 %sc1, %sc0, 0, 0x1010; prmt.b32 %sc2, %sc0, 0, 0x3232;
    ld.shared.u8 %r26, [%rd20 +   0]; ld.shared.u8 %r27, [%rd20 +   4];
    shl.b32 %r27, %r27, 8; or.b32 %r26, %r26, %r27;
    // @E2M1X4_F16X2 %r26 %ma0 %ma2 %r28 %r29 %r30
    mul.rn.f16x2 %ma0, %ma0, %sc1; mul.rn.f16x2 %ma2, %ma2, %sc1;
    ld.shared.u8 %r26, [%rd20 + 640]; ld.shared.u8 %r27, [%rd20 + 644];
    shl.b32 %r27, %r27, 8; or.b32 %r26, %r26, %r27;
    // @E2M1X4_F16X2 %r26 %ma1 %ma3 %r28 %r29 %r30
    mul.rn.f16x2 %ma1, %ma1, %sc2; mul.rn.f16x2 %ma3, %ma3, %sc2;
    ld.shared.b32 %mb0, [%rd22 + 0]; ld.shared.b32 %mb1, [%rd22 + 16];
    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%f4, %f5, %f6, %f7}, {%ma0, %ma1, %ma2, %ma3}, {%mb0, %mb1}, {%f4, %f5, %f6, %f7};
    add.u64 %rd20, %rd20, 8; add.u64 %rd21, %rd21, 1; add.u64 %rd22, %rd22, 32;
    add.u32 %r25, %r25, 1; setp.lt.u32 %p4, %r25, 8; @%p4 bra L_N4CGU_SUB_U;
    bar.warp.sync 0xffffffff;

    add.u32 %r23, %r23, 4;
    bra L_N4CGU_BLK;

L_N4CGU_RED:
    mov.u64 %rd24, s_gu_red;
    cvt.u64.u32 %rd25, %r0; shl.b64 %rd25, %rd25, 4; add.u64 %rd24, %rd24, %rd25;
    st.shared.v4.f32 [%rd24 +    0], {%f0, %f1, %f2, %f3};
    st.shared.v4.f32 [%rd24 + 2048], {%f4, %f5, %f6, %f7};
    bar.sync 0;

    setp.ne.u32 %p5, %r1, 0;
    @%p5 bra L_N4CGU_NEXT_T0;

    ld.shared.v4.f32 {%f8,  %f9,  %f10, %f11}, [%rd24 +  512];
    ld.shared.v4.f32 {%f12, %f13, %f14, %f15}, [%rd24 + 1024];
    ld.shared.v4.f32 {%f16, %f17, %f18, %f19}, [%rd24 + 1536];
    add.f32 %f0, %f0, %f8;  add.f32 %f12, %f12, %f16; add.f32 %f0, %f0, %f12; mul.f32 %f0, %f0, %f24;
    add.f32 %f1, %f1, %f9;  add.f32 %f13, %f13, %f17; add.f32 %f1, %f1, %f13; mul.f32 %f1, %f1, %f24;
    add.f32 %f2, %f2, %f10; add.f32 %f14, %f14, %f18; add.f32 %f2, %f2, %f14; mul.f32 %f2, %f2, %f24;
    add.f32 %f3, %f3, %f11; add.f32 %f15, %f15, %f19; add.f32 %f3, %f3, %f15; mul.f32 %f3, %f3, %f24;

    ld.shared.v4.f32 {%f8,  %f9,  %f10, %f11}, [%rd24 + 2560];
    ld.shared.v4.f32 {%f12, %f13, %f14, %f15}, [%rd24 + 3072];
    ld.shared.v4.f32 {%f16, %f17, %f18, %f19}, [%rd24 + 3584];
    add.f32 %f4, %f4, %f8;  add.f32 %f12, %f12, %f16; add.f32 %f4, %f4, %f12; mul.f32 %f4, %f4, %f25;
    add.f32 %f5, %f5, %f9;  add.f32 %f13, %f13, %f17; add.f32 %f5, %f5, %f13; mul.f32 %f5, %f5, %f25;
    add.f32 %f6, %f6, %f10; add.f32 %f14, %f14, %f18; add.f32 %f6, %f6, %f14; mul.f32 %f6, %f6, %f25;
    add.f32 %f7, %f7, %f11; add.f32 %f15, %f15, %f19; add.f32 %f7, %f7, %f15; mul.f32 %f7, %f7, %f25;

    mul.f32 %f26, %f0, 0fBFB8AA3B; ex2.approx.f32 %f27, %f26; add.f32 %f27, %f27, 1.0; rcp.approx.f32 %f27, %f27; mul.f32 %f0, %f0, %f27; mul.f32 %f0, %f0, %f4;
    mul.f32 %f26, %f1, 0fBFB8AA3B; ex2.approx.f32 %f27, %f26; add.f32 %f27, %f27, 1.0; rcp.approx.f32 %f27, %f27; mul.f32 %f1, %f1, %f27; mul.f32 %f1, %f1, %f5;
    mul.f32 %f26, %f2, 0fBFB8AA3B; ex2.approx.f32 %f27, %f26; add.f32 %f27, %f27, 1.0; rcp.approx.f32 %f27, %f27; mul.f32 %f2, %f2, %f27; mul.f32 %f2, %f2, %f6;
    mul.f32 %f26, %f3, 0fBFB8AA3B; ex2.approx.f32 %f27, %f26; add.f32 %f27, %f27, 1.0; rcp.approx.f32 %f27, %f27; mul.f32 %f3, %f3, %f27; mul.f32 %f3, %f3, %f7;

    add.u32 %r31, %r20, %r18; add.u32 %r32, %r31, 1;
    setp.lt.u32 %p6, %r31, %r17; setp.lt.u32 %p7, %r32, %r17;
    @!%p6 bra L_N4CGU_ST1;
    cvt.u64.u32 %rd26, %r31; shl.b64 %rd26, %rd26, 2; add.u64 %rd26, %rd18, %rd26;
    ld.global.nc.u32 %r33, [%rd26];
    mul.wide.u32 %rd27, %r33, %r15; cvt.u64.u32 %rd26, %r7; add.u64 %rd27, %rd27, %rd26; shl.b64 %rd27, %rd27, 2; add.u64 %rd27, %rd5, %rd27;
    st.global.f32 [%rd27 +  0], %f0;
    st.global.f32 [%rd27 + 32], %f2;
L_N4CGU_ST1:
    @!%p7 bra L_N4CGU_NEXT_T0;
    cvt.u64.u32 %rd26, %r32; shl.b64 %rd26, %rd26, 2; add.u64 %rd26, %rd18, %rd26;
    ld.global.nc.u32 %r34, [%rd26];
    mul.wide.u32 %rd27, %r34, %r15; cvt.u64.u32 %rd26, %r7; add.u64 %rd27, %rd27, %rd26; shl.b64 %rd27, %rd27, 2; add.u64 %rd27, %rd5, %rd27;
    st.global.f32 [%rd27 +  0], %f1;
    st.global.f32 [%rd27 + 32], %f3;

L_N4CGU_NEXT_T0:
    add.u32 %r20, %r20, 8;
    setp.ge.u32 %p10, %r20, %r17;
    @%p10 bra L_N4CGU_EXIT;
    bar.sync 0;
    bra L_N4CGU_T0;

L_N4CGU_EXIT:
    ret;
}

// ============================================================================
// 3. q4_nvfp4_moe_compact_tc_down (Compact Active-Expert BK=128 NVFP4 TC Down!)
//    Grid: (H/16, min(m*8, 256), 1), Block: (128, 1, 1). Bit-exact with grouped_tc_down.
// ============================================================================
.visible .entry q4_nvfp4_moe_compact_tc_down(
    .param .u64 p_act_in,
    .param .u64 p_slab,
    .param .u64 p_scale2,
    .param .u64 p_bucket_pairs,
    .param .u64 p_bucket_wts,
    .param .u64 p_bucket_cnt,
    .param .u64 p_tmp_out,
    .param .u64 p_stride,
    .param .u32 p_off_dw,
    .param .u32 p_off_ds,
    .param .u32 p_H,
    .param .u32 p_I,
    .param .u32 p_max_m
)
{
    .shared .align 16 .b8 s_dn_red[2048];
    .shared .align 8  .u64 s_xptr[8];
    .shared .align 16 .b8 s_x[8704];
    .shared .align 16 .b8 s_w[5120];
    .shared .align 16 .b8 s_s[512];
    .reg .pred %p<12>;
    .reg .u32 %r<44>;
    .reg .u64 %rd<38>;
    .reg .f32 %f<24>;
    .reg .b16 %he0;
    .reg .b32 %ma<4>, %mb<2>, %sc<3>, %hx<2>;

    ld.param.u64 %rd0, [p_act_in];
    ld.param.u64 %rd1, [p_slab];
    ld.param.u64 %rd2, [p_scale2];
    ld.param.u64 %rd3, [p_bucket_pairs];
    ld.param.u64 %rd4, [p_bucket_wts];
    ld.param.u64 %rd5, [p_bucket_cnt];
    ld.param.u64 %rd6, [p_tmp_out];
    ld.param.u64 %rd7, [p_stride];
    ld.param.u32 %r10, [p_off_dw];
    ld.param.u32 %r11, [p_off_ds];
    ld.param.u32 %r14, [p_H];
    ld.param.u32 %r15, [p_I];
    ld.param.u32 %r16, [p_max_m];

    mov.u32 %r41, %ctaid.y;
    add.u32 %r42, %r41, 256;
    cvt.u64.u32 %rd8, %r42; shl.b64 %rd8, %rd8, 2; add.u64 %rd8, %rd5, %rd8;
    ld.global.nc.u32 %r5, [%rd8];
    setp.eq.u32 %p0, %r5, 0xffffffff;
    @%p0 bra L_N4CDN_EXIT;

    cvt.u64.u32 %rd8, %r5; shl.b64 %rd8, %rd8, 2; add.u64 %rd8, %rd5, %rd8;
    ld.global.nc.u32 %r17, [%rd8];
    setp.eq.u32 %p0, %r17, 0;
    @%p0 bra L_N4CDN_EXIT;

    mul.lo.u32 %r19, %r5, 3; add.u32 %r19, %r19, 2;
    cvt.u64.u32 %rd8, %r19; shl.b64 %rd8, %rd8, 2; add.u64 %rd8, %rd2, %rd8;
    ld.global.nc.f32 %f22, [%rd8];

    mov.u32 %r0, %tid.x;
    shr.u32 %r1, %r0, 5;
    and.b32 %r2, %r0, 31;
    shr.u32 %r3, %r2, 2;
    and.b32 %r4, %r2, 3;
    shl.b32 %r18, %r4, 1;

    mov.u32 %r6, %ctaid.x; shl.b32 %r6, %r6, 4;
    add.u32 %r7, %r6, %r3;

    cvt.u64.u32 %rd8, %r5; mul.lo.u64 %rd8, %rd8, %rd7; add.u64 %rd8, %rd1, %rd8;
    shr.u32 %r9,  %r15, 1;
    shr.u32 %r8,  %r15, 4;
    shr.u32 %r19, %r15, 7;

    shl.b32 %r35, %r4, 4;
    cvt.u64.u32 %rd9, %r35;
    mul.wide.u32 %rd10, %r7, %r9; add.u64 %rd10, %rd10, %rd9;
    cvt.u64.u32 %rd11, %r10; add.u64 %rd11, %rd8, %rd11; add.u64 %rd11, %rd11, %rd10;
    cvt.u64.u32 %rd12, %r15; shl.b64 %rd12, %rd12, 2;

    setp.lt.u32 %p9, %r2, 16;
    add.u32 %r36, %r6, %r2;
    mul.wide.u32 %rd9, %r36, %r8;
    cvt.u64.u32 %rd13, %r11; add.u64 %rd13, %rd8, %rd13; add.u64 %rd13, %rd13, %rd9;

    mul.wide.u32 %rd9, %r5, %r16; shl.b64 %rd9, %rd9, 2;
    add.u64 %rd15, %rd3, %rd9;
    add.u64 %rd16, %rd4, %rd9;

    mov.u64 %rd28, s_x;
    mul.lo.u32 %r21, %r1, 2176;
    shl.b32 %r22, %r2, 3; add.u32 %r22, %r21, %r22;
    cvt.u64.u32 %rd29, %r22; add.u64 %rd29, %rd28, %rd29;
    mul.lo.u32 %r22, %r3, 272; add.u32 %r22, %r21, %r22; shl.b32 %r24, %r4, 2; add.u32 %r22, %r22, %r24;
    cvt.u64.u32 %rd30, %r22; add.u64 %rd30, %rd28, %rd30;

    mov.u64 %rd31, s_w;
    mul.lo.u32 %r21, %r1, 1280;
    mul.lo.u32 %r22, %r3, 80; add.u32 %r22, %r21, %r22;
    add.u32 %r24, %r22, %r35; cvt.u64.u32 %rd32, %r24; add.u64 %rd32, %rd31, %rd32;
    add.u32 %r24, %r22, %r4;  cvt.u64.u32 %rd33, %r24; add.u64 %rd33, %rd31, %rd33;

    mov.u64 %rd34, s_s;
    shl.b32 %r21, %r1, 7;
    shl.b32 %r22, %r2, 3; add.u32 %r22, %r21, %r22;
    cvt.u64.u32 %rd35, %r22; add.u64 %rd35, %rd34, %rd35;
    shl.b32 %r22, %r3, 3; add.u32 %r22, %r21, %r22;
    cvt.u64.u32 %rd36, %r22; add.u64 %rd36, %rd34, %rd36;

    setp.lt.u32 %p8, %r0, 8;
    mov.u32 %r20, 0;
L_N4CDN_T0:
    setp.ge.u32 %p1, %r20, %r17;
    @%p1 bra L_N4CDN_EXIT;

    @!%p8 bra L_N4CDN_XP_SYNC;
    add.u32 %r21, %r20, %r0;
    setp.lt.u32 %p2, %r21, %r17;
    mov.u64 %rd17, 0;
    @!%p2 bra L_N4CDN_XP_ST;
    cvt.u64.u32 %rd18, %r21; shl.b64 %rd18, %rd18, 2; add.u64 %rd18, %rd15, %rd18;
    ld.global.nc.u32 %r22, [%rd18];
    mul.wide.u32 %rd17, %r22, %r15; shl.b64 %rd17, %rd17, 2; add.u64 %rd17, %rd0, %rd17;
L_N4CDN_XP_ST:
    mov.u64 %rd18, s_xptr; cvt.u64.u32 %rd19, %r0; shl.b64 %rd19, %rd19, 3; add.u64 %rd18, %rd18, %rd19;
    st.shared.u64 [%rd18], %rd17;
L_N4CDN_XP_SYNC:
    bar.sync 0;

    mov.f32 %f0, 0.0; mov.f32 %f1, 0.0; mov.f32 %f2, 0.0; mov.f32 %f3, 0.0;
    mov.u32 %r23, %r1;
L_N4CDN_BLK:
    setp.ge.u32 %p3, %r23, %r19;
    @%p3 bra L_N4CDN_RED;

    shl.b32 %r24, %r23, 7;
    shl.b32 %r25, %r2, 2; add.u32 %r25, %r24, %r25;
    cvt.u64.u32 %rd18, %r25; shl.b64 %rd18, %rd18, 2;
    mov.u64 %rd19, s_xptr;
    mov.u64 %rd20, %rd29;
    mov.u32 %r25, 0;
L_N4CDN_LDX:
    ld.shared.u64 %rd17, [%rd19];
    setp.ne.u64 %p2, %rd17, 0;
    mov.f32 %f12, 0.0; mov.f32 %f13, 0.0; mov.f32 %f14, 0.0; mov.f32 %f15, 0.0;
    @!%p2 bra L_N4CDN_LDX_ST;
    add.u64 %rd21, %rd17, %rd18;
    ld.global.nc.v4.f32 {%f12, %f13, %f14, %f15}, [%rd21];
L_N4CDN_LDX_ST:
    cvt.rn.f16x2.f32 %hx0, %f13, %f12;
    cvt.rn.f16x2.f32 %hx1, %f15, %f14;
    st.shared.v2.b32 [%rd20], {%hx0, %hx1};
    add.u64 %rd19, %rd19, 8;
    add.u64 %rd20, %rd20, 272;
    add.u32 %r25, %r25, 1;
    setp.lt.u32 %p4, %r25, 8;
    @%p4 bra L_N4CDN_LDX;

    shl.b32 %r25, %r23, 6; cvt.u64.u32 %rd18, %r25;
    shl.b32 %r25, %r23, 3; cvt.u64.u32 %rd19, %r25;
    add.u64 %rd20, %rd11, %rd18;
    ld.global.nc.v4.u32 {%r37, %r38, %r39, %r40}, [%rd20]; st.shared.v4.u32 [%rd32 +   0], {%r37, %r38, %r39, %r40};
    add.u64 %rd20, %rd20, %rd12;
    ld.global.nc.v4.u32 {%r37, %r38, %r39, %r40}, [%rd20]; st.shared.v4.u32 [%rd32 + 640], {%r37, %r38, %r39, %r40};
    @!%p9 bra L_N4CDN_WS;
    add.u64 %rd21, %rd13, %rd19; ld.global.nc.u64 %rd37, [%rd21]; st.shared.u64 [%rd35], %rd37;
L_N4CDN_WS:
    bar.warp.sync 0xffffffff;

    mov.u64 %rd20, %rd33;
    mov.u64 %rd21, %rd36;
    mov.u64 %rd22, %rd30;
    mov.u32 %r25, 0;
L_N4CDN_SUB:
    ld.shared.u8 %r26, [%rd21 +  0]; ld.shared.u8 %r27, [%rd21 + 64];
    shl.b32 %r27, %r27, 8; or.b32 %r26, %r26, %r27; cvt.u16.u32 %he0, %r26;
    // @E4M3X2_F16X2 %he0 %sc0
    prmt.b32 %sc1, %sc0, 0, 0x1010; prmt.b32 %sc2, %sc0, 0, 0x3232;
    ld.shared.u8 %r26, [%rd20 +   0]; ld.shared.u8 %r27, [%rd20 +   4];
    shl.b32 %r27, %r27, 8; or.b32 %r26, %r26, %r27;
    // @E2M1X4_F16X2 %r26 %ma0 %ma2 %r28 %r29 %r30
    mul.rn.f16x2 %ma0, %ma0, %sc1; mul.rn.f16x2 %ma2, %ma2, %sc1;
    ld.shared.u8 %r26, [%rd20 + 640]; ld.shared.u8 %r27, [%rd20 + 644];
    shl.b32 %r27, %r27, 8; or.b32 %r26, %r26, %r27;
    // @E2M1X4_F16X2 %r26 %ma1 %ma3 %r28 %r29 %r30
    mul.rn.f16x2 %ma1, %ma1, %sc2; mul.rn.f16x2 %ma3, %ma3, %sc2;
    ld.shared.b32 %mb0, [%rd22 + 0]; ld.shared.b32 %mb1, [%rd22 + 16];
    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%f0, %f1, %f2, %f3}, {%ma0, %ma1, %ma2, %ma3}, {%mb0, %mb1}, {%f0, %f1, %f2, %f3};
    add.u64 %rd20, %rd20, 8; add.u64 %rd21, %rd21, 1; add.u64 %rd22, %rd22, 32;
    add.u32 %r25, %r25, 1; setp.lt.u32 %p4, %r25, 8; @%p4 bra L_N4CDN_SUB;
    bar.warp.sync 0xffffffff;

    add.u32 %r23, %r23, 4;
    bra L_N4CDN_BLK;

L_N4CDN_RED:
    mov.u64 %rd22, s_dn_red;
    cvt.u64.u32 %rd23, %r0; shl.b64 %rd23, %rd23, 4; add.u64 %rd22, %rd22, %rd23;
    st.shared.v4.f32 [%rd22], {%f0, %f1, %f2, %f3};
    bar.sync 0;

    setp.ne.u32 %p5, %r1, 0;
    @%p5 bra L_N4CDN_NEXT_T0;

    ld.shared.v4.f32 {%f8,  %f9,  %f10, %f11}, [%rd22 +  512];
    ld.shared.v4.f32 {%f12, %f13, %f14, %f15}, [%rd22 + 1024];
    ld.shared.v4.f32 {%f16, %f17, %f18, %f19}, [%rd22 + 1536];
    add.f32 %f0, %f0, %f8;  add.f32 %f12, %f12, %f16; add.f32 %f0, %f0, %f12;
    add.f32 %f1, %f1, %f9;  add.f32 %f13, %f13, %f17; add.f32 %f1, %f1, %f13;
    add.f32 %f2, %f2, %f10; add.f32 %f14, %f14, %f18; add.f32 %f2, %f2, %f14;
    add.f32 %f3, %f3, %f11; add.f32 %f15, %f15, %f19; add.f32 %f3, %f3, %f15;

    add.u32 %r31, %r20, %r18; add.u32 %r32, %r31, 1;
    setp.lt.u32 %p6, %r31, %r17; setp.lt.u32 %p7, %r32, %r17;
    @!%p6 bra L_N4CDN_ST1;
    cvt.u64.u32 %rd23, %r31; shl.b64 %rd23, %rd23, 2;
    add.u64 %rd24, %rd15, %rd23; ld.global.nc.u32 %r33, [%rd24];
    add.u64 %rd24, %rd16, %rd23; ld.global.nc.f32 %f20, [%rd24];
    mul.f32 %f20, %f20, %f22;
    mul.f32 %f0, %f0, %f20; mul.f32 %f2, %f2, %f20;
    mul.wide.u32 %rd25, %r33, %r14; cvt.u64.u32 %rd24, %r7; add.u64 %rd25, %rd25, %rd24; shl.b64 %rd25, %rd25, 2; add.u64 %rd25, %rd6, %rd25;
    st.global.f32 [%rd25 +  0], %f0;
    st.global.f32 [%rd25 + 32], %f2;
L_N4CDN_ST1:
    @!%p7 bra L_N4CDN_NEXT_T0;
    cvt.u64.u32 %rd23, %r32; shl.b64 %rd23, %rd23, 2;
    add.u64 %rd24, %rd15, %rd23; ld.global.nc.u32 %r34, [%rd24];
    add.u64 %rd24, %rd16, %rd23; ld.global.nc.f32 %f21, [%rd24];
    mul.f32 %f21, %f21, %f22;
    mul.f32 %f1, %f1, %f21; mul.f32 %f3, %f3, %f21;
    mul.wide.u32 %rd25, %r34, %r14; cvt.u64.u32 %rd24, %r7; add.u64 %rd25, %rd25, %rd24; shl.b64 %rd25, %rd25, 2; add.u64 %rd25, %rd6, %rd25;
    st.global.f32 [%rd25 +  0], %f1;
    st.global.f32 [%rd25 + 32], %f3;

L_N4CDN_NEXT_T0:
    add.u32 %r20, %r20, 8;
    setp.ge.u32 %p10, %r20, %r17;
    @%p10 bra L_N4CDN_EXIT;
    bar.sync 0;
    bra L_N4CDN_T0;

L_N4CDN_EXIT:
    ret;
}

// ============================================================================
// 4. q4_nvfp4_moe_tasks_tc_gu (3-Tier Qwen4ExpertTask BK=128 NVFP4 TC Gate+Up!)
//    Grid: (I/16, n_tasks, 1), Block: (128, 1, 1).
//    Exact 0-ULP arithmetic match with q4_nvfp4_moe_compact_tc_gu -> placement invariance!
//    Qwen4ExpertTask layout (144B):
//      0:d_gate_w 8:d_gate_s 16:d_up_w 24:d_up_s 32:d_down_w 40:d_down_s
//      48:scale2_gate 52:scale2_up 56:scale2_down 60:n_toks 64:row_off 68:out_stride_k
//      72:tok_idx[8] 104:weight[8] 136:rank_k[8]
// ============================================================================
.visible .entry q4_nvfp4_moe_tasks_tc_gu(
    .param .u64 p_x,
    .param .u64 p_tasks,
    .param .u64 p_act_out,
    .param .u32 p_H,
    .param .u32 p_I
)
{
    .shared .align 16 .b8 s_gu_red[4096];
    .shared .align 8  .u64 s_xptr[8];
    .shared .align 16 .b8 s_x[8704];
    .shared .align 16 .b8 s_w[5120];
    .shared .align 16 .b8 s_s[512];
    .reg .pred %p<11>;
    .reg .u32 %r<44>;
    .reg .u64 %rd<38>;
    .reg .f32 %f<30>;
    .reg .b16 %he0;
    .reg .b32 %ma<4>, %mb<2>, %sc<3>, %hx<2>;

    ld.param.u64 %rd0, [p_x];
    ld.param.u64 %rd1, [p_tasks];
    ld.param.u64 %rd5, [p_act_out];
    ld.param.u32 %r14, [p_H];
    ld.param.u32 %r15, [p_I];

    mov.u32 %r5, %ctaid.y;
    mul.wide.u32 %rd7, %r5, 144;
    add.u64 %rd7, %rd1, %rd7;       // task_ptr

    ld.global.nc.u32 %r17, [%rd7 + 60]; // n_toks (1..8)
    setp.eq.u32 %p0, %r17, 0;
    @%p0 bra L_N4TGU_EXIT;

    ld.global.nc.u32 %r16, [%rd7 + 64]; // row_off
    ld.global.nc.f32 %f24, [%rd7 + 48]; // scale2_gate
    ld.global.nc.f32 %f25, [%rd7 + 52]; // scale2_up

    mov.u32 %r0, %tid.x;
    shr.u32 %r1, %r0, 5;
    and.b32 %r2, %r0, 31;
    shr.u32 %r3, %r2, 2;
    and.b32 %r4, %r2, 3;
    shl.b32 %r18, %r4, 1;

    mov.u32 %r6, %ctaid.x; shl.b32 %r6, %r6, 4;
    add.u32 %r7, %r6, %r3;

    shr.u32 %r9,  %r14, 1;          // H/2
    shr.u32 %r8,  %r14, 4;          // H/16
    shr.u32 %r19, %r14, 7;          // bk = H/128

    shl.b32 %r35, %r4, 4;
    cvt.u64.u32 %rd8, %r35;
    mul.wide.u32 %rd9, %r7, %r9; add.u64 %rd9, %rd9, %rd8;
    ld.global.nc.u64 %rd10, [%rd7 +  0]; add.u64 %rd10, %rd10, %rd9; // gw_load0
    ld.global.nc.u64 %rd12, [%rd7 + 16]; add.u64 %rd12, %rd12, %rd9; // uw_load0
    cvt.u64.u32 %rd11, %r14; shl.b64 %rd11, %rd11, 2;                // 4*H bytes

    setp.lt.u32 %p9, %r2, 16;
    add.u32 %r36, %r6, %r2;
    mul.wide.u32 %rd8, %r36, %r8;
    ld.global.nc.u64 %rd14, [%rd7 +  8]; add.u64 %rd14, %rd14, %rd8; // gs_load
    ld.global.nc.u64 %rd16, [%rd7 + 24]; add.u64 %rd16, %rd16, %rd8; // us_load

    mov.u64 %rd28, s_x;
    mul.lo.u32 %r21, %r1, 2176;
    shl.b32 %r22, %r2, 3; add.u32 %r22, %r21, %r22;
    cvt.u64.u32 %rd29, %r22; add.u64 %rd29, %rd28, %rd29;
    mul.lo.u32 %r22, %r3, 272; add.u32 %r22, %r21, %r22; shl.b32 %r24, %r4, 2; add.u32 %r22, %r22, %r24;
    cvt.u64.u32 %rd30, %r22; add.u64 %rd30, %rd28, %rd30;

    mov.u64 %rd31, s_w;
    mul.lo.u32 %r21, %r1, 1280;
    mul.lo.u32 %r22, %r3, 80; add.u32 %r22, %r21, %r22;
    add.u32 %r24, %r22, %r35; cvt.u64.u32 %rd32, %r24; add.u64 %rd32, %rd31, %rd32;
    add.u32 %r24, %r22, %r4;  cvt.u64.u32 %rd33, %r24; add.u64 %rd33, %rd31, %rd33;

    mov.u64 %rd34, s_s;
    shl.b32 %r21, %r1, 7;
    shl.b32 %r22, %r2, 3; add.u32 %r22, %r21, %r22;
    cvt.u64.u32 %rd35, %r22; add.u64 %rd35, %rd34, %rd35;
    shl.b32 %r22, %r3, 3; add.u32 %r22, %r21, %r22;
    cvt.u64.u32 %rd36, %r22; add.u64 %rd36, %rd34, %rd36;

    setp.lt.u32 %p8, %r0, 8;
    @!%p8 bra L_N4TGU_XP_SYNC;
    setp.lt.u32 %p2, %r0, %r17;
    mov.u64 %rd19, 0;
    @!%p2 bra L_N4TGU_XP_ST;
    cvt.u64.u32 %rd20, %r0; shl.b64 %rd20, %rd20, 2; add.u64 %rd20, %rd7, %rd20;
    ld.global.nc.u32 %r22, [%rd20 + 72];
    mul.wide.u32 %rd19, %r22, %r14; shl.b64 %rd19, %rd19, 2; add.u64 %rd19, %rd0, %rd19;
L_N4TGU_XP_ST:
    mov.u64 %rd20, s_xptr; cvt.u64.u32 %rd21, %r0; shl.b64 %rd21, %rd21, 3; add.u64 %rd20, %rd20, %rd21;
    st.shared.u64 [%rd20], %rd19;
L_N4TGU_XP_SYNC:
    bar.sync 0;

    mov.f32 %f0, 0.0; mov.f32 %f1, 0.0; mov.f32 %f2, 0.0; mov.f32 %f3, 0.0;
    mov.f32 %f4, 0.0; mov.f32 %f5, 0.0; mov.f32 %f6, 0.0; mov.f32 %f7, 0.0;

    mov.u32 %r23, %r1;
L_N4TGU_BLK:
    setp.ge.u32 %p3, %r23, %r19;
    @%p3 bra L_N4TGU_RED;

    shl.b32 %r24, %r23, 7;
    shl.b32 %r25, %r2, 2; add.u32 %r25, %r24, %r25;
    cvt.u64.u32 %rd20, %r25; shl.b64 %rd20, %rd20, 2;
    mov.u64 %rd21, s_xptr;
    mov.u64 %rd22, %rd29;
    mov.u32 %r25, 0;
L_N4TGU_LDX:
    ld.shared.u64 %rd19, [%rd21];
    setp.ne.u64 %p2, %rd19, 0;
    mov.f32 %f16, 0.0; mov.f32 %f17, 0.0; mov.f32 %f18, 0.0; mov.f32 %f19, 0.0;
    @!%p2 bra L_N4TGU_LDX_ST;
    add.u64 %rd23, %rd19, %rd20;
    ld.global.nc.v4.f32 {%f16, %f17, %f18, %f19}, [%rd23];
L_N4TGU_LDX_ST:
    cvt.rn.f16x2.f32 %hx0, %f17, %f16;
    cvt.rn.f16x2.f32 %hx1, %f19, %f18;
    st.shared.v2.b32 [%rd22], {%hx0, %hx1};
    add.u64 %rd21, %rd21, 8;
    add.u64 %rd22, %rd22, 272;
    add.u32 %r25, %r25, 1;
    setp.lt.u32 %p4, %r25, 8;
    @%p4 bra L_N4TGU_LDX;

    shl.b32 %r25, %r23, 6; cvt.u64.u32 %rd13, %r25;
    shl.b32 %r25, %r23, 3; cvt.u64.u32 %rd15, %r25;
    add.u64 %rd20, %rd10, %rd13;
    ld.global.nc.v4.u32 {%r37, %r38, %r39, %r40}, [%rd20]; st.shared.v4.u32 [%rd32 +   0], {%r37, %r38, %r39, %r40};
    add.u64 %rd20, %rd20, %rd11;
    ld.global.nc.v4.u32 {%r37, %r38, %r39, %r40}, [%rd20]; st.shared.v4.u32 [%rd32 + 640], {%r37, %r38, %r39, %r40};
    @!%p9 bra L_N4TGU_WS_G;
    add.u64 %rd21, %rd14, %rd15; ld.global.nc.u64 %rd37, [%rd21]; st.shared.u64 [%rd35], %rd37;
L_N4TGU_WS_G:
    bar.warp.sync 0xffffffff;

    mov.u64 %rd20, %rd33;
    mov.u64 %rd21, %rd36;
    mov.u64 %rd22, %rd30;
    mov.u32 %r25, 0;
L_N4TGU_SUB_G:
    ld.shared.u8 %r26, [%rd21 +  0]; ld.shared.u8 %r27, [%rd21 + 64];
    shl.b32 %r27, %r27, 8; or.b32 %r26, %r26, %r27; cvt.u16.u32 %he0, %r26;
    // @E4M3X2_F16X2 %he0 %sc0
    prmt.b32 %sc1, %sc0, 0, 0x1010; prmt.b32 %sc2, %sc0, 0, 0x3232;
    ld.shared.u8 %r26, [%rd20 +   0]; ld.shared.u8 %r27, [%rd20 +   4];
    shl.b32 %r27, %r27, 8; or.b32 %r26, %r26, %r27;
    // @E2M1X4_F16X2 %r26 %ma0 %ma2 %r28 %r29 %r30
    mul.rn.f16x2 %ma0, %ma0, %sc1; mul.rn.f16x2 %ma2, %ma2, %sc1;
    ld.shared.u8 %r26, [%rd20 + 640]; ld.shared.u8 %r27, [%rd20 + 644];
    shl.b32 %r27, %r27, 8; or.b32 %r26, %r26, %r27;
    // @E2M1X4_F16X2 %r26 %ma1 %ma3 %r28 %r29 %r30
    mul.rn.f16x2 %ma1, %ma1, %sc2; mul.rn.f16x2 %ma3, %ma3, %sc2;
    ld.shared.b32 %mb0, [%rd22 + 0]; ld.shared.b32 %mb1, [%rd22 + 16];
    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%f0, %f1, %f2, %f3}, {%ma0, %ma1, %ma2, %ma3}, {%mb0, %mb1}, {%f0, %f1, %f2, %f3};
    add.u64 %rd20, %rd20, 8; add.u64 %rd21, %rd21, 1; add.u64 %rd22, %rd22, 32;
    add.u32 %r25, %r25, 1; setp.lt.u32 %p4, %r25, 8; @%p4 bra L_N4TGU_SUB_G;
    bar.warp.sync 0xffffffff;

    add.u64 %rd20, %rd12, %rd13;
    ld.global.nc.v4.u32 {%r37, %r38, %r39, %r40}, [%rd20]; st.shared.v4.u32 [%rd32 +   0], {%r37, %r38, %r39, %r40};
    add.u64 %rd20, %rd20, %rd11;
    ld.global.nc.v4.u32 {%r37, %r38, %r39, %r40}, [%rd20]; st.shared.v4.u32 [%rd32 + 640], {%r37, %r38, %r39, %r40};
    @!%p9 bra L_N4TGU_WS_U;
    add.u64 %rd21, %rd16, %rd15; ld.global.nc.u64 %rd37, [%rd21]; st.shared.u64 [%rd35], %rd37;
L_N4TGU_WS_U:
    bar.warp.sync 0xffffffff;

    mov.u64 %rd20, %rd33;
    mov.u64 %rd21, %rd36;
    mov.u64 %rd22, %rd30;
    mov.u32 %r25, 0;
L_N4TGU_SUB_U:
    ld.shared.u8 %r26, [%rd21 +  0]; ld.shared.u8 %r27, [%rd21 + 64];
    shl.b32 %r27, %r27, 8; or.b32 %r26, %r26, %r27; cvt.u16.u32 %he0, %r26;
    // @E4M3X2_F16X2 %he0 %sc0
    prmt.b32 %sc1, %sc0, 0, 0x1010; prmt.b32 %sc2, %sc0, 0, 0x3232;
    ld.shared.u8 %r26, [%rd20 +   0]; ld.shared.u8 %r27, [%rd20 +   4];
    shl.b32 %r27, %r27, 8; or.b32 %r26, %r26, %r27;
    // @E2M1X4_F16X2 %r26 %ma0 %ma2 %r28 %r29 %r30
    mul.rn.f16x2 %ma0, %ma0, %sc1; mul.rn.f16x2 %ma2, %ma2, %sc1;
    ld.shared.u8 %r26, [%rd20 + 640]; ld.shared.u8 %r27, [%rd20 + 644];
    shl.b32 %r27, %r27, 8; or.b32 %r26, %r26, %r27;
    // @E2M1X4_F16X2 %r26 %ma1 %ma3 %r28 %r29 %r30
    mul.rn.f16x2 %ma1, %ma1, %sc2; mul.rn.f16x2 %ma3, %ma3, %sc2;
    ld.shared.b32 %mb0, [%rd22 + 0]; ld.shared.b32 %mb1, [%rd22 + 16];
    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%f4, %f5, %f6, %f7}, {%ma0, %ma1, %ma2, %ma3}, {%mb0, %mb1}, {%f4, %f5, %f6, %f7};
    add.u64 %rd20, %rd20, 8; add.u64 %rd21, %rd21, 1; add.u64 %rd22, %rd22, 32;
    add.u32 %r25, %r25, 1; setp.lt.u32 %p4, %r25, 8; @%p4 bra L_N4TGU_SUB_U;
    bar.warp.sync 0xffffffff;

    add.u32 %r23, %r23, 4;
    bra L_N4TGU_BLK;

L_N4TGU_RED:
    mov.u64 %rd24, s_gu_red;
    cvt.u64.u32 %rd25, %r0; shl.b64 %rd25, %rd25, 4; add.u64 %rd24, %rd24, %rd25;
    st.shared.v4.f32 [%rd24 +    0], {%f0, %f1, %f2, %f3};
    st.shared.v4.f32 [%rd24 + 2048], {%f4, %f5, %f6, %f7};
    bar.sync 0;

    setp.ne.u32 %p5, %r1, 0;
    @%p5 bra L_N4TGU_EXIT;

    ld.shared.v4.f32 {%f8,  %f9,  %f10, %f11}, [%rd24 +  512];
    ld.shared.v4.f32 {%f12, %f13, %f14, %f15}, [%rd24 + 1024];
    ld.shared.v4.f32 {%f16, %f17, %f18, %f19}, [%rd24 + 1536];
    add.f32 %f0, %f0, %f8;  add.f32 %f12, %f12, %f16; add.f32 %f0, %f0, %f12; mul.f32 %f0, %f0, %f24;
    add.f32 %f1, %f1, %f9;  add.f32 %f13, %f13, %f17; add.f32 %f1, %f1, %f13; mul.f32 %f1, %f1, %f24;
    add.f32 %f2, %f2, %f10; add.f32 %f14, %f14, %f18; add.f32 %f2, %f2, %f14; mul.f32 %f2, %f2, %f24;
    add.f32 %f3, %f3, %f11; add.f32 %f15, %f15, %f19; add.f32 %f3, %f3, %f15; mul.f32 %f3, %f3, %f24;

    ld.shared.v4.f32 {%f8,  %f9,  %f10, %f11}, [%rd24 + 2560];
    ld.shared.v4.f32 {%f12, %f13, %f14, %f15}, [%rd24 + 3072];
    ld.shared.v4.f32 {%f16, %f17, %f18, %f19}, [%rd24 + 3584];
    add.f32 %f4, %f4, %f8;  add.f32 %f12, %f12, %f16; add.f32 %f4, %f4, %f12; mul.f32 %f4, %f4, %f25;
    add.f32 %f5, %f5, %f9;  add.f32 %f13, %f13, %f17; add.f32 %f5, %f5, %f13; mul.f32 %f5, %f5, %f25;
    add.f32 %f6, %f6, %f10; add.f32 %f14, %f14, %f18; add.f32 %f6, %f6, %f14; mul.f32 %f6, %f6, %f25;
    add.f32 %f7, %f7, %f11; add.f32 %f15, %f15, %f19; add.f32 %f7, %f7, %f15; mul.f32 %f7, %f7, %f25;

    mul.f32 %f26, %f0, 0fBFB8AA3B; ex2.approx.f32 %f27, %f26; add.f32 %f27, %f27, 1.0; rcp.approx.f32 %f27, %f27; mul.f32 %f0, %f0, %f27; mul.f32 %f0, %f0, %f4;
    mul.f32 %f26, %f1, 0fBFB8AA3B; ex2.approx.f32 %f27, %f26; add.f32 %f27, %f27, 1.0; rcp.approx.f32 %f27, %f27; mul.f32 %f1, %f1, %f27; mul.f32 %f1, %f1, %f5;
    mul.f32 %f26, %f2, 0fBFB8AA3B; ex2.approx.f32 %f27, %f26; add.f32 %f27, %f27, 1.0; rcp.approx.f32 %f27, %f27; mul.f32 %f2, %f2, %f27; mul.f32 %f2, %f2, %f6;
    mul.f32 %f26, %f3, 0fBFB8AA3B; ex2.approx.f32 %f27, %f26; add.f32 %f27, %f27, 1.0; rcp.approx.f32 %f27, %f27; mul.f32 %f3, %f3, %f27; mul.f32 %f3, %f3, %f7;

    mov.u32 %r31, %r18; add.u32 %r32, %r18, 1;
    setp.lt.u32 %p6, %r31, %r17; setp.lt.u32 %p7, %r32, %r17;
    @!%p6 bra L_N4TGU_ST1;
    add.u32 %r33, %r16, %r31;
    mul.wide.u32 %rd27, %r33, %r15; cvt.u64.u32 %rd26, %r7; add.u64 %rd27, %rd27, %rd26; shl.b64 %rd27, %rd27, 2; add.u64 %rd27, %rd5, %rd27;
    st.global.f32 [%rd27 +  0], %f0;
    st.global.f32 [%rd27 + 32], %f2;
L_N4TGU_ST1:
    @!%p7 bra L_N4TGU_EXIT;
    add.u32 %r34, %r16, %r32;
    mul.wide.u32 %rd27, %r34, %r15; cvt.u64.u32 %rd26, %r7; add.u64 %rd27, %rd27, %rd26; shl.b64 %rd27, %rd27, 2; add.u64 %rd27, %rd5, %rd27;
    st.global.f32 [%rd27 +  0], %f1;
    st.global.f32 [%rd27 + 32], %f3;

L_N4TGU_EXIT:
    ret;
}

// ============================================================================
// 5. q4_nvfp4_moe_tasks_tc_down (3-Tier Qwen4ExpertTask BK=128 NVFP4 TC Down!)
//    Grid: (H/16, n_tasks, 1), Block: (128, 1, 1).
//    Exact 0-ULP arithmetic match with q4_nvfp4_moe_compact_tc_down!
// ============================================================================
.visible .entry q4_nvfp4_moe_tasks_tc_down(
    .param .u64 p_act_in,
    .param .u64 p_tasks,
    .param .u64 p_tmp_out,
    .param .u32 p_H,
    .param .u32 p_I
)
{
    .shared .align 16 .b8 s_dn_red[2048];
    .shared .align 8  .u64 s_xptr[8];
    .shared .align 16 .b8 s_x[8704];
    .shared .align 16 .b8 s_w[5120];
    .shared .align 16 .b8 s_s[512];
    .reg .pred %p<12>;
    .reg .u32 %r<44>;
    .reg .u64 %rd<38>;
    .reg .f32 %f<24>;
    .reg .b16 %he0;
    .reg .b32 %ma<4>, %mb<2>, %sc<3>, %hx<2>;

    ld.param.u64 %rd0, [p_act_in];
    ld.param.u64 %rd1, [p_tasks];
    ld.param.u64 %rd6, [p_tmp_out];
    ld.param.u32 %r14, [p_H];
    ld.param.u32 %r15, [p_I];

    mov.u32 %r5, %ctaid.y;
    mul.wide.u32 %rd15, %r5, 144;
    add.u64 %rd15, %rd1, %rd15;     // task_ptr

    ld.global.nc.u32 %r17, [%rd15 + 60]; // n_toks (1..8)
    setp.eq.u32 %p0, %r17, 0;
    @%p0 bra L_N4TDN_EXIT;

    ld.global.nc.u32 %r16, [%rd15 + 64]; // row_off
    ld.global.nc.u32 %r41, [%rd15 + 68]; // out_stride_k
    ld.global.nc.f32 %f22, [%rd15 + 56]; // scale2_down

    mov.u32 %r0, %tid.x;
    shr.u32 %r1, %r0, 5;
    and.b32 %r2, %r0, 31;
    shr.u32 %r3, %r2, 2;
    and.b32 %r4, %r2, 3;
    shl.b32 %r18, %r4, 1;

    mov.u32 %r6, %ctaid.x; shl.b32 %r6, %r6, 4;
    add.u32 %r7, %r6, %r3;

    shr.u32 %r9,  %r15, 1;          // I/2
    shr.u32 %r8,  %r15, 4;          // I/16
    shr.u32 %r19, %r15, 7;          // bk = I/128

    shl.b32 %r35, %r4, 4;
    cvt.u64.u32 %rd9, %r35;
    mul.wide.u32 %rd10, %r7, %r9; add.u64 %rd10, %rd10, %rd9;
    ld.global.nc.u64 %rd11, [%rd15 + 32]; add.u64 %rd11, %rd11, %rd10; // dw_load0
    cvt.u64.u32 %rd12, %r15; shl.b64 %rd12, %rd12, 2;                  // 4*I bytes

    setp.lt.u32 %p9, %r2, 16;
    add.u32 %r36, %r6, %r2;
    mul.wide.u32 %rd9, %r36, %r8;
    ld.global.nc.u64 %rd13, [%rd15 + 40]; add.u64 %rd13, %rd13, %rd9;  // ds_load

    mov.u64 %rd28, s_x;
    mul.lo.u32 %r21, %r1, 2176;
    shl.b32 %r22, %r2, 3; add.u32 %r22, %r21, %r22;
    cvt.u64.u32 %rd29, %r22; add.u64 %rd29, %rd28, %rd29;
    mul.lo.u32 %r22, %r3, 272; add.u32 %r22, %r21, %r22; shl.b32 %r24, %r4, 2; add.u32 %r22, %r22, %r24;
    cvt.u64.u32 %rd30, %r22; add.u64 %rd30, %rd28, %rd30;

    mov.u64 %rd31, s_w;
    mul.lo.u32 %r21, %r1, 1280;
    mul.lo.u32 %r22, %r3, 80; add.u32 %r22, %r21, %r22;
    add.u32 %r24, %r22, %r35; cvt.u64.u32 %rd32, %r24; add.u64 %rd32, %rd31, %rd32;
    add.u32 %r24, %r22, %r4;  cvt.u64.u32 %rd33, %r24; add.u64 %rd33, %rd31, %rd33;

    mov.u64 %rd34, s_s;
    shl.b32 %r21, %r1, 7;
    shl.b32 %r22, %r2, 3; add.u32 %r22, %r21, %r22;
    cvt.u64.u32 %rd35, %r22; add.u64 %rd35, %rd34, %rd35;
    shl.b32 %r22, %r3, 3; add.u32 %r22, %r21, %r22;
    cvt.u64.u32 %rd36, %r22; add.u64 %rd36, %rd34, %rd36;

    setp.lt.u32 %p8, %r0, 8;
    @!%p8 bra L_N4TDN_XP_SYNC;
    setp.lt.u32 %p2, %r0, %r17;
    mov.u64 %rd17, 0;
    @!%p2 bra L_N4TDN_XP_ST;
    add.u32 %r22, %r16, %r0;
    mul.wide.u32 %rd17, %r22, %r15; shl.b64 %rd17, %rd17, 2; add.u64 %rd17, %rd0, %rd17;
L_N4TDN_XP_ST:
    mov.u64 %rd18, s_xptr; cvt.u64.u32 %rd19, %r0; shl.b64 %rd19, %rd19, 3; add.u64 %rd18, %rd18, %rd19;
    st.shared.u64 [%rd18], %rd17;
L_N4TDN_XP_SYNC:
    bar.sync 0;

    mov.f32 %f0, 0.0; mov.f32 %f1, 0.0; mov.f32 %f2, 0.0; mov.f32 %f3, 0.0;
    mov.u32 %r23, %r1;
L_N4TDN_BLK:
    setp.ge.u32 %p3, %r23, %r19;
    @%p3 bra L_N4TDN_RED;

    shl.b32 %r24, %r23, 7;
    shl.b32 %r25, %r2, 2; add.u32 %r25, %r24, %r25;
    cvt.u64.u32 %rd18, %r25; shl.b64 %rd18, %rd18, 2;
    mov.u64 %rd19, s_xptr;
    mov.u64 %rd20, %rd29;
    mov.u32 %r25, 0;
L_N4TDN_LDX:
    ld.shared.u64 %rd17, [%rd19];
    setp.ne.u64 %p2, %rd17, 0;
    mov.f32 %f12, 0.0; mov.f32 %f13, 0.0; mov.f32 %f14, 0.0; mov.f32 %f15, 0.0;
    @!%p2 bra L_N4TDN_LDX_ST;
    add.u64 %rd21, %rd17, %rd18;
    ld.global.nc.v4.f32 {%f12, %f13, %f14, %f15}, [%rd21];
L_N4TDN_LDX_ST:
    cvt.rn.f16x2.f32 %hx0, %f13, %f12;
    cvt.rn.f16x2.f32 %hx1, %f15, %f14;
    st.shared.v2.b32 [%rd20], {%hx0, %hx1};
    add.u64 %rd19, %rd19, 8;
    add.u64 %rd20, %rd20, 272;
    add.u32 %r25, %r25, 1;
    setp.lt.u32 %p4, %r25, 8;
    @%p4 bra L_N4TDN_LDX;

    shl.b32 %r25, %r23, 6; cvt.u64.u32 %rd18, %r25;
    shl.b32 %r25, %r23, 3; cvt.u64.u32 %rd19, %r25;
    add.u64 %rd20, %rd11, %rd18;
    ld.global.nc.v4.u32 {%r37, %r38, %r39, %r40}, [%rd20]; st.shared.v4.u32 [%rd32 +   0], {%r37, %r38, %r39, %r40};
    add.u64 %rd20, %rd20, %rd12;
    ld.global.nc.v4.u32 {%r37, %r38, %r39, %r40}, [%rd20]; st.shared.v4.u32 [%rd32 + 640], {%r37, %r38, %r39, %r40};
    @!%p9 bra L_N4TDN_WS;
    add.u64 %rd21, %rd13, %rd19; ld.global.nc.u64 %rd37, [%rd21]; st.shared.u64 [%rd35], %rd37;
L_N4TDN_WS:
    bar.warp.sync 0xffffffff;

    mov.u64 %rd20, %rd33;
    mov.u64 %rd21, %rd36;
    mov.u64 %rd22, %rd30;
    mov.u32 %r25, 0;
L_N4TDN_SUB:
    ld.shared.u8 %r26, [%rd21 +  0]; ld.shared.u8 %r27, [%rd21 + 64];
    shl.b32 %r27, %r27, 8; or.b32 %r26, %r26, %r27; cvt.u16.u32 %he0, %r26;
    // @E4M3X2_F16X2 %he0 %sc0
    prmt.b32 %sc1, %sc0, 0, 0x1010; prmt.b32 %sc2, %sc0, 0, 0x3232;
    ld.shared.u8 %r26, [%rd20 +   0]; ld.shared.u8 %r27, [%rd20 +   4];
    shl.b32 %r27, %r27, 8; or.b32 %r26, %r26, %r27;
    // @E2M1X4_F16X2 %r26 %ma0 %ma2 %r28 %r29 %r30
    mul.rn.f16x2 %ma0, %ma0, %sc1; mul.rn.f16x2 %ma2, %ma2, %sc1;
    ld.shared.u8 %r26, [%rd20 + 640]; ld.shared.u8 %r27, [%rd20 + 644];
    shl.b32 %r27, %r27, 8; or.b32 %r26, %r26, %r27;
    // @E2M1X4_F16X2 %r26 %ma1 %ma3 %r28 %r29 %r30
    mul.rn.f16x2 %ma1, %ma1, %sc2; mul.rn.f16x2 %ma3, %ma3, %sc2;
    ld.shared.b32 %mb0, [%rd22 + 0]; ld.shared.b32 %mb1, [%rd22 + 16];
    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%f0, %f1, %f2, %f3}, {%ma0, %ma1, %ma2, %ma3}, {%mb0, %mb1}, {%f0, %f1, %f2, %f3};
    add.u64 %rd20, %rd20, 8; add.u64 %rd21, %rd21, 1; add.u64 %rd22, %rd22, 32;
    add.u32 %r25, %r25, 1; setp.lt.u32 %p4, %r25, 8; @%p4 bra L_N4TDN_SUB;
    bar.warp.sync 0xffffffff;

    add.u32 %r23, %r23, 4;
    bra L_N4TDN_BLK;

L_N4TDN_RED:
    mov.u64 %rd22, s_dn_red;
    cvt.u64.u32 %rd23, %r0; shl.b64 %rd23, %rd23, 4; add.u64 %rd22, %rd22, %rd23;
    st.shared.v4.f32 [%rd22], {%f0, %f1, %f2, %f3};
    bar.sync 0;

    setp.ne.u32 %p5, %r1, 0;
    @%p5 bra L_N4TDN_EXIT;

    ld.shared.v4.f32 {%f8,  %f9,  %f10, %f11}, [%rd22 +  512];
    ld.shared.v4.f32 {%f12, %f13, %f14, %f15}, [%rd22 + 1024];
    ld.shared.v4.f32 {%f16, %f17, %f18, %f19}, [%rd22 + 1536];
    add.f32 %f0, %f0, %f8;  add.f32 %f12, %f12, %f16; add.f32 %f0, %f0, %f12;
    add.f32 %f1, %f1, %f9;  add.f32 %f13, %f13, %f17; add.f32 %f1, %f1, %f13;
    add.f32 %f2, %f2, %f10; add.f32 %f14, %f14, %f18; add.f32 %f2, %f2, %f14;
    add.f32 %f3, %f3, %f11; add.f32 %f15, %f15, %f19; add.f32 %f3, %f3, %f15;

    mov.u32 %r31, %r18; add.u32 %r32, %r18, 1;
    setp.lt.u32 %p6, %r31, %r17; setp.lt.u32 %p7, %r32, %r17;
    setp.gt.u32 %p10, %r41, 0;
    @!%p6 bra L_N4TDN_ST1;
    cvt.u64.u32 %rd23, %r31; shl.b64 %rd24, %rd23, 2;
    add.u64 %rd25, %rd15, %rd24;
    ld.global.nc.u32 %r33, [%rd25 + 72];
    ld.global.nc.f32 %f20, [%rd25 + 104];
    @!%p10 bra L_N4TDN_S0_DIRECT;
    add.u64 %rd26, %rd15, %rd23; ld.global.nc.u8 %r42, [%rd26 + 136];
    mul.lo.u32 %r33, %r33, %r41; add.u32 %r33, %r33, %r42;
L_N4TDN_S0_DIRECT:
    mul.f32 %f20, %f20, %f22;
    mul.f32 %f0, %f0, %f20; mul.f32 %f2, %f2, %f20;
    mul.wide.u32 %rd25, %r33, %r14; cvt.u64.u32 %rd24, %r7; add.u64 %rd25, %rd25, %rd24; shl.b64 %rd25, %rd25, 2; add.u64 %rd25, %rd6, %rd25;
    st.global.f32 [%rd25 +  0], %f0;
    st.global.f32 [%rd25 + 32], %f2;
L_N4TDN_ST1:
    @!%p7 bra L_N4TDN_EXIT;
    cvt.u64.u32 %rd23, %r32; shl.b64 %rd24, %rd23, 2;
    add.u64 %rd25, %rd15, %rd24;
    ld.global.nc.u32 %r34, [%rd25 + 72];
    ld.global.nc.f32 %f21, [%rd25 + 104];
    @!%p10 bra L_N4TDN_S1_DIRECT;
    add.u64 %rd26, %rd15, %rd23; ld.global.nc.u8 %r43, [%rd26 + 136];
    mul.lo.u32 %r34, %r34, %r41; add.u32 %r34, %r34, %r43;
L_N4TDN_S1_DIRECT:
    mul.f32 %f21, %f21, %f22;
    mul.f32 %f1, %f1, %f21; mul.f32 %f3, %f3, %f21;
    mul.wide.u32 %rd25, %r34, %r14; cvt.u64.u32 %rd24, %r7; add.u64 %rd25, %rd25, %rd24; shl.b64 %rd25, %rd25, 2; add.u64 %rd25, %rd6, %rd25;
    st.global.f32 [%rd25 +  0], %f1;
    st.global.f32 [%rd25 + 32], %f3;

L_N4TDN_EXIT:
    ret;
}
"#;
