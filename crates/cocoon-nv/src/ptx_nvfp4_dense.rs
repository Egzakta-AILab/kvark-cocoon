//! Fast B=1..64 0-ULP Batch-Invariant Native HMMA (`m16n8k16.f16.f16`) NVFP4 Dense Kernels (`ptx_nvfp4_dense.rs`).
//!
//! Pure ASCII PTX 8.0 (`sm_80`..`sm_121`) built through `build_sm80_safe_fp8_fp4_ptx`:
//! 1. `q4_nvfp4_hmma_gemm_bm64_bn16_sk4_f32`      - BN=16, BM=64, 4-warp Split-K NVFP4-g16 GEMM (0-ULP B=1..64!)
//! 2. `q4_nvfp4_hmma_swiglu_gu_bm64_bn16_sk4_f32` - Fused NVFP4-g16 Gate+Up+SwiGLU (1x X read, 0-ULP B=1..64!)
//!
//! Used on non-Hopper GPUs (`RTX 3060/3090/4090/5070/5090/RTX PRO 6000/DGX Spark`) for `Qwen3.8-27B-NVFP4`,
//! `Qwen4` 8/12/16 GB `dense=NvFp4`, and `DFlash2` NVFP4. Leaves Hopper WGMMA (`ptx_module_hashes`) untouched.

pub const COCOON_NV_NVFP4_DENSE_PTX: &str = r#"
.version 8.0
.target sm_80
.address_size 64

// ============================================================================
// 1. q4_nvfp4_hmma_gemm_bm64_bn16_sk4_f32
//    Grid: (ceil(N/16), ceil(M/64), 1), Block: (128, 1, 1). SMEM: 16 KB.
//    K must be a multiple of 128 (K >= 128). 0-ULP batch-invariant across B=1..64.
// ============================================================================
.visible .entry q4_nvfp4_hmma_gemm_bm64_bn16_sk4_f32(
    .param .u64 p_x,
    .param .u64 p_w,
    .param .u64 p_s,
    .param .f32 p_scale2,
    .param .u64 p_out,
    .param .u64 p_accum_scale,
    .param .u32 p_M,
    .param .u32 p_N,
    .param .u32 p_K
)
{
    .shared .align 16 .b8 s_buf[16384]; // K-loop: s_w[4][16][80B]=5120B + s_s[4][16][8B]=512B; Epilogue: s_red[4][8][32][16B]=16384B!

    .reg .pred %p<12>, %pr<8>;
    .reg .b16  %he0;
    .reg .b32  %ma<4>, %mb<2>, %sc<3>;
    .reg .u32  %r<44>, %rw<4>;
    .reg .u64  %rd<32>, %rd_swl, %rd_swr, %rd_ssl, %rd_ssr, %rd_x8, %rd_sred, %rd_sc64;
    .reg .f32  %fa<32>, %fx<8>, %fsc2;

    ld.param.u64 %rd0, [p_x];
    ld.param.u64 %rd1, [p_w];
    ld.param.u64 %rd2, [p_s];
    ld.param.f32 %fsc2, [p_scale2];
    ld.param.u64 %rd3, [p_out];
    ld.param.u64 %rd4, [p_accum_scale];
    ld.param.u32 %r10, [p_M];
    ld.param.u32 %r11, [p_N];
    ld.param.u32 %r12, [p_K];

    mov.u32 %r0, %tid.x;
    shr.u32 %r1, %r0, 5;                    // warp 0..3
    and.b32 %r2, %r0, 31;                   // lane 0..31
    shr.u32 %r3, %r2, 2;                    // groupID 0..7
    and.b32 %r4, %r2, 3;                    // tid_in_group 0..3

    mov.u32 %r5, %ctaid.x; shl.b32 %r5, %r5, 4;      // cta_n = ctaid.x * 16
    mov.u32 %r6, %ctaid.y; shl.b32 %r6, %r6, 6;      // cta_m = ctaid.y * 64
    sub.u32 %r34, %r10, %r6; min.u32 %r34, %r34, 64; // r_lim in 1..64
    add.u32 %r35, %r34, 7; shr.u32 %r35, %r35, 3;    // n_mt = ceil(r_lim / 8) in 1..8

    add.u32 %r7, %r3,  0; setp.lt.u32 %pr0, %r7, %r34;
    add.u32 %r7, %r3,  8; setp.lt.u32 %pr1, %r7, %r34;
    add.u32 %r7, %r3, 16; setp.lt.u32 %pr2, %r7, %r34;
    add.u32 %r7, %r3, 24; setp.lt.u32 %pr3, %r7, %r34;
    add.u32 %r7, %r3, 32; setp.lt.u32 %pr4, %r7, %r34;
    add.u32 %r7, %r3, 40; setp.lt.u32 %pr5, %r7, %r34;
    add.u32 %r7, %r3, 48; setp.lt.u32 %pr6, %r7, %r34;
    add.u32 %r7, %r3, 56; setp.lt.u32 %pr7, %r7, %r34;

    // Coalesced W load coords: 8 rows x 4 lanes = 32 lanes (each lane loads 16B for row + row+8)
    // w_row0 = cta_n + groupID, w_row1 = cta_n + groupID + 8, col_byte = tid_in_group * 16
    add.u32 %r7, %r5, %r3;
    add.u32 %r8, %r7, 8;
    setp.lt.u32 %p9, %r7, %r11;
    setp.lt.u32 %p10, %r8, %r11;
    shr.u32 %r14, %r12, 1;                  // K / 2 bytes per W row
    shl.b32 %r9, %r4, 4;                    // tid_in_group * 16
    mul.wide.u32 %rd5, %r7, %r14; cvt.u64.u32 %rd6, %r9; add.u64 %rd5, %rd5, %rd6; add.u64 %rd5, %rd1, %rd5;
    shl.b32 %r13, %r14, 3; cvt.u64.u32 %rd16, %r13; // 8 * (K/2) bytes between row and row+8

    // Scale base for lane < 16: row = cta_n + lane, stride = K / 16 bytes
    shr.u32 %r13, %r12, 4;                  // K / 16
    add.u32 %r16, %r5, %r2;
    setp.lt.u32 %p11, %r2, 16;
    setp.lt.u32 %p6, %r16, %r11;
    and.pred %p11, %p11, %p6;
    mul.wide.u32 %rd6, %r16, %r13; add.u64 %rd6, %rd2, %rd6;

    // Warp-private s_w[warp][16][80B] (bytes 0..5120) and s_s[warp][16][8B] (bytes 5120..5632)
    mov.u64 %rd8, s_buf;
    mul.lo.u32 %r16, %r1, 1280;             // warp * 16 * 80
    mul.lo.u32 %r17, %r3, 80; add.u32 %r17, %r16, %r17;
    add.u32 %r18, %r17, %r9; cvt.u64.u32 %rd9, %r18; add.u64 %rd_swl, %rd8, %rd9;
    add.u32 %r18, %r17, %r4; cvt.u64.u32 %rd9, %r18; add.u64 %rd_swr, %rd8, %rd9;

    add.u64 %rd17, %rd8, 5120;
    shl.b32 %r16, %r1, 7;                   // warp * 128
    shl.b32 %r17, %r2, 3; add.u32 %r17, %r16, %r17; cvt.u64.u32 %rd9, %r17; add.u64 %rd_ssl, %rd17, %rd9;
    shl.b32 %r17, %r3, 3; add.u32 %r17, %r16, %r17; cvt.u64.u32 %rd9, %r17; add.u64 %rd_ssr, %rd17, %rd9;

    // X base for mt=0: &X[(cta_m + min(groupID, r_lim-1)) * K + tid_in_group*2]
    sub.u32 %r20, %r34, 1; min.u32 %r20, %r3, %r20; add.u32 %r20, %r6, %r20;
    shl.b32 %r21, %r4, 1;
    mul.wide.u32 %rd7, %r20, %r12; cvt.u64.u32 %rd9, %r21; add.u64 %rd7, %rd7, %rd9;
    shl.b64 %rd7, %rd7, 2; add.u64 %rd7, %rd0, %rd7;
    cvt.u64.u32 %rd_x8, %r12; shl.b64 %rd_x8, %rd_x8, 5; // 8 * K * 4 bytes

    shr.u32 %r15, %r12, 7;                  // n_kb = K / 128

    mov.f32 %fa0, 0.0; mov.f32 %fa1, 0.0; mov.f32 %fa2, 0.0; mov.f32 %fa3, 0.0;
    mov.f32 %fa4, 0.0; mov.f32 %fa5, 0.0; mov.f32 %fa6, 0.0; mov.f32 %fa7, 0.0;
    mov.f32 %fa8, 0.0; mov.f32 %fa9, 0.0; mov.f32 %fa10, 0.0; mov.f32 %fa11, 0.0;
    mov.f32 %fa12, 0.0; mov.f32 %fa13, 0.0; mov.f32 %fa14, 0.0; mov.f32 %fa15, 0.0;
    mov.f32 %fa16, 0.0; mov.f32 %fa17, 0.0; mov.f32 %fa18, 0.0; mov.f32 %fa19, 0.0;
    mov.f32 %fa20, 0.0; mov.f32 %fa21, 0.0; mov.f32 %fa22, 0.0; mov.f32 %fa23, 0.0;
    mov.f32 %fa24, 0.0; mov.f32 %fa25, 0.0; mov.f32 %fa26, 0.0; mov.f32 %fa27, 0.0;
    mov.f32 %fa28, 0.0; mov.f32 %fa29, 0.0; mov.f32 %fa30, 0.0; mov.f32 %fa31, 0.0;

    // 4-warp Split-K loop (ZERO bar.sync 0 inside K-loop!)
    mov.u32 %r25, %r1;                      // kb = warp, step +4
L_N4D_KB:
    setp.ge.u32 %p1, %r25, %r15;
    @%p1 bra L_N4D_RED;

    // Load 16 x 64B NVFP4 weights (2 x v4.u32 per lane) and 16 x 8B E4M3 scales (u64 for lanes 0..15)
    shl.b32 %r28, %r25, 6; cvt.u64.u32 %rd20, %r28; add.u64 %rd20, %rd5, %rd20;
    mov.u32 %rw0, 0; mov.u32 %rw1, 0; mov.u32 %rw2, 0; mov.u32 %rw3, 0;
    @%p9 ld.global.nc.v4.u32 {%rw0, %rw1, %rw2, %rw3}, [%rd20];
    st.shared.v4.u32 [%rd_swl + 0], {%rw0, %rw1, %rw2, %rw3};
    add.u64 %rd20, %rd20, %rd16;
    mov.u32 %rw0, 0; mov.u32 %rw1, 0; mov.u32 %rw2, 0; mov.u32 %rw3, 0;
    @%p10 ld.global.nc.v4.u32 {%rw0, %rw1, %rw2, %rw3}, [%rd20];
    st.shared.v4.u32 [%rd_swl + 640], {%rw0, %rw1, %rw2, %rw3};

    setp.lt.u32 %p6, %r2, 16;
    @!%p6 bra L_N4D_WS;
    mov.u64 %rd_sc64, 0;
    shl.b32 %r28, %r25, 3; cvt.u64.u32 %rd19, %r28; add.u64 %rd19, %rd6, %rd19;
    @%p11 ld.global.nc.u64 %rd_sc64, [%rd19];
    st.shared.u64 [%rd_ssl], %rd_sc64;
L_N4D_WS:
    bar.warp.sync 0xffffffff;

    // X ptr for this kb: rd24 = rd7 + kb * 128 * 4
    cvt.u64.u32 %rd24, %r25; shl.b64 %rd24, %rd24, 9; add.u64 %rd24, %rd7, %rd24;
    mov.u64 %rd21, %rd_swr;
    mov.u64 %rd26, %rd_ssr;
    mov.u64 %rd22, %rd24;
    mov.u32 %r29, 0;

    setp.le.u32 %p7, %r34, 8;  @%p7 bra L_N4D_M1_SUB;
    setp.le.u32 %p7, %r34, 16; @%p7 bra L_N4D_M2_SUB;
    setp.le.u32 %p7, %r34, 32; @%p7 bra L_N4D_M4_SUB;

L_N4D_M8_SUB:
    ld.shared.u8 %r36, [%rd26 + 0]; ld.shared.u8 %r37, [%rd26 + 64];
    shl.b32 %r37, %r37, 8; or.b32 %r36, %r36, %r37; cvt.u16.u32 %he0, %r36;
    // @E4M3X2_F16X2 %he0 %sc0
    prmt.b32 %sc1, %sc0, 0, 0x1010; prmt.b32 %sc2, %sc0, 0, 0x3232;
    ld.shared.u8 %r36, [%rd21 +   0]; ld.shared.u8 %r37, [%rd21 +   4];
    shl.b32 %r37, %r37, 8; or.b32 %r36, %r36, %r37;
    // @E2M1X4_F16X2 %r36 %ma0 %ma2 %r38 %r39 %r40
    mul.rn.f16x2 %ma0, %ma0, %sc1; mul.rn.f16x2 %ma2, %ma2, %sc1;
    ld.shared.u8 %r36, [%rd21 + 640]; ld.shared.u8 %r37, [%rd21 + 644];
    shl.b32 %r37, %r37, 8; or.b32 %r36, %r36, %r37;
    // @E2M1X4_F16X2 %r36 %ma1 %ma3 %r38 %r39 %r40
    mul.rn.f16x2 %ma1, %ma1, %sc2; mul.rn.f16x2 %ma3, %ma3, %sc2;

    mov.u64 %rd23, %rd22;
    ld.global.nc.v2.f32 {%fx0, %fx1}, [%rd23 +  0]; ld.global.nc.v2.f32 {%fx2, %fx3}, [%rd23 + 32];
    cvt.rn.f16x2.f32 %mb0, %fx1, %fx0; cvt.rn.f16x2.f32 %mb1, %fx3, %fx2;
    selp.b32 %mb0, %mb0, 0, %pr0; selp.b32 %mb1, %mb1, 0, %pr0;
    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%fa0, %fa1, %fa2, %fa3}, {%ma0, %ma1, %ma2, %ma3}, {%mb0, %mb1}, {%fa0, %fa1, %fa2, %fa3};
    add.u64 %rd23, %rd23, %rd_x8; selp.u64 %rd25, %rd23, %rd22, %pr1;
    ld.global.nc.v2.f32 {%fx0, %fx1}, [%rd25 +  0]; ld.global.nc.v2.f32 {%fx2, %fx3}, [%rd25 + 32];
    cvt.rn.f16x2.f32 %mb0, %fx1, %fx0; cvt.rn.f16x2.f32 %mb1, %fx3, %fx2;
    selp.b32 %mb0, %mb0, 0, %pr1; selp.b32 %mb1, %mb1, 0, %pr1;
    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%fa4, %fa5, %fa6, %fa7}, {%ma0, %ma1, %ma2, %ma3}, {%mb0, %mb1}, {%fa4, %fa5, %fa6, %fa7};
    add.u64 %rd23, %rd23, %rd_x8; selp.u64 %rd25, %rd23, %rd22, %pr2;
    ld.global.nc.v2.f32 {%fx0, %fx1}, [%rd25 +  0]; ld.global.nc.v2.f32 {%fx2, %fx3}, [%rd25 + 32];
    cvt.rn.f16x2.f32 %mb0, %fx1, %fx0; cvt.rn.f16x2.f32 %mb1, %fx3, %fx2;
    selp.b32 %mb0, %mb0, 0, %pr2; selp.b32 %mb1, %mb1, 0, %pr2;
    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%fa8, %fa9, %fa10, %fa11}, {%ma0, %ma1, %ma2, %ma3}, {%mb0, %mb1}, {%fa8, %fa9, %fa10, %fa11};
    add.u64 %rd23, %rd23, %rd_x8; selp.u64 %rd25, %rd23, %rd22, %pr3;
    ld.global.nc.v2.f32 {%fx0, %fx1}, [%rd25 +  0]; ld.global.nc.v2.f32 {%fx2, %fx3}, [%rd25 + 32];
    cvt.rn.f16x2.f32 %mb0, %fx1, %fx0; cvt.rn.f16x2.f32 %mb1, %fx3, %fx2;
    selp.b32 %mb0, %mb0, 0, %pr3; selp.b32 %mb1, %mb1, 0, %pr3;
    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%fa12, %fa13, %fa14, %fa15}, {%ma0, %ma1, %ma2, %ma3}, {%mb0, %mb1}, {%fa12, %fa13, %fa14, %fa15};
    add.u64 %rd23, %rd23, %rd_x8; selp.u64 %rd25, %rd23, %rd22, %pr4;
    ld.global.nc.v2.f32 {%fx0, %fx1}, [%rd25 +  0]; ld.global.nc.v2.f32 {%fx2, %fx3}, [%rd25 + 32];
    cvt.rn.f16x2.f32 %mb0, %fx1, %fx0; cvt.rn.f16x2.f32 %mb1, %fx3, %fx2;
    selp.b32 %mb0, %mb0, 0, %pr4; selp.b32 %mb1, %mb1, 0, %pr4;
    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%fa16, %fa17, %fa18, %fa19}, {%ma0, %ma1, %ma2, %ma3}, {%mb0, %mb1}, {%fa16, %fa17, %fa18, %fa19};
    add.u64 %rd23, %rd23, %rd_x8; selp.u64 %rd25, %rd23, %rd22, %pr5;
    ld.global.nc.v2.f32 {%fx0, %fx1}, [%rd25 +  0]; ld.global.nc.v2.f32 {%fx2, %fx3}, [%rd25 + 32];
    cvt.rn.f16x2.f32 %mb0, %fx1, %fx0; cvt.rn.f16x2.f32 %mb1, %fx3, %fx2;
    selp.b32 %mb0, %mb0, 0, %pr5; selp.b32 %mb1, %mb1, 0, %pr5;
    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%fa20, %fa21, %fa22, %fa23}, {%ma0, %ma1, %ma2, %ma3}, {%mb0, %mb1}, {%fa20, %fa21, %fa22, %fa23};
    add.u64 %rd23, %rd23, %rd_x8; selp.u64 %rd25, %rd23, %rd22, %pr6;
    ld.global.nc.v2.f32 {%fx0, %fx1}, [%rd25 +  0]; ld.global.nc.v2.f32 {%fx2, %fx3}, [%rd25 + 32];
    cvt.rn.f16x2.f32 %mb0, %fx1, %fx0; cvt.rn.f16x2.f32 %mb1, %fx3, %fx2;
    selp.b32 %mb0, %mb0, 0, %pr6; selp.b32 %mb1, %mb1, 0, %pr6;
    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%fa24, %fa25, %fa26, %fa27}, {%ma0, %ma1, %ma2, %ma3}, {%mb0, %mb1}, {%fa24, %fa25, %fa26, %fa27};
    add.u64 %rd23, %rd23, %rd_x8; selp.u64 %rd25, %rd23, %rd22, %pr7;
    ld.global.nc.v2.f32 {%fx0, %fx1}, [%rd25 +  0]; ld.global.nc.v2.f32 {%fx2, %fx3}, [%rd25 + 32];
    cvt.rn.f16x2.f32 %mb0, %fx1, %fx0; cvt.rn.f16x2.f32 %mb1, %fx3, %fx2;
    selp.b32 %mb0, %mb0, 0, %pr7; selp.b32 %mb1, %mb1, 0, %pr7;
    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%fa28, %fa29, %fa30, %fa31}, {%ma0, %ma1, %ma2, %ma3}, {%mb0, %mb1}, {%fa28, %fa29, %fa30, %fa31};
    add.u64 %rd21, %rd21, 8; add.u64 %rd26, %rd26, 1; add.u64 %rd22, %rd22, 64;
    add.u32 %r29, %r29, 1; setp.lt.u32 %p8, %r29, 8; @%p8 bra L_N4D_M8_SUB;
    bra L_N4D_KB_NEXT;

L_N4D_M4_SUB:
    ld.shared.u8 %r36, [%rd26 + 0]; ld.shared.u8 %r37, [%rd26 + 64];
    shl.b32 %r37, %r37, 8; or.b32 %r36, %r36, %r37; cvt.u16.u32 %he0, %r36;
    // @E4M3X2_F16X2 %he0 %sc0
    prmt.b32 %sc1, %sc0, 0, 0x1010; prmt.b32 %sc2, %sc0, 0, 0x3232;
    ld.shared.u8 %r36, [%rd21 +   0]; ld.shared.u8 %r37, [%rd21 +   4];
    shl.b32 %r37, %r37, 8; or.b32 %r36, %r36, %r37;
    // @E2M1X4_F16X2 %r36 %ma0 %ma2 %r38 %r39 %r40
    mul.rn.f16x2 %ma0, %ma0, %sc1; mul.rn.f16x2 %ma2, %ma2, %sc1;
    ld.shared.u8 %r36, [%rd21 + 640]; ld.shared.u8 %r37, [%rd21 + 644];
    shl.b32 %r37, %r37, 8; or.b32 %r36, %r36, %r37;
    // @E2M1X4_F16X2 %r36 %ma1 %ma3 %r38 %r39 %r40
    mul.rn.f16x2 %ma1, %ma1, %sc2; mul.rn.f16x2 %ma3, %ma3, %sc2;

    mov.u64 %rd23, %rd22;
    ld.global.nc.v2.f32 {%fx0, %fx1}, [%rd23 +  0]; ld.global.nc.v2.f32 {%fx2, %fx3}, [%rd23 + 32];
    cvt.rn.f16x2.f32 %mb0, %fx1, %fx0; cvt.rn.f16x2.f32 %mb1, %fx3, %fx2;
    selp.b32 %mb0, %mb0, 0, %pr0; selp.b32 %mb1, %mb1, 0, %pr0;
    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%fa0, %fa1, %fa2, %fa3}, {%ma0, %ma1, %ma2, %ma3}, {%mb0, %mb1}, {%fa0, %fa1, %fa2, %fa3};
    add.u64 %rd23, %rd23, %rd_x8; selp.u64 %rd25, %rd23, %rd22, %pr1;
    ld.global.nc.v2.f32 {%fx0, %fx1}, [%rd25 +  0]; ld.global.nc.v2.f32 {%fx2, %fx3}, [%rd25 + 32];
    cvt.rn.f16x2.f32 %mb0, %fx1, %fx0; cvt.rn.f16x2.f32 %mb1, %fx3, %fx2;
    selp.b32 %mb0, %mb0, 0, %pr1; selp.b32 %mb1, %mb1, 0, %pr1;
    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%fa4, %fa5, %fa6, %fa7}, {%ma0, %ma1, %ma2, %ma3}, {%mb0, %mb1}, {%fa4, %fa5, %fa6, %fa7};
    add.u64 %rd23, %rd23, %rd_x8; selp.u64 %rd25, %rd23, %rd22, %pr2;
    ld.global.nc.v2.f32 {%fx0, %fx1}, [%rd25 +  0]; ld.global.nc.v2.f32 {%fx2, %fx3}, [%rd25 + 32];
    cvt.rn.f16x2.f32 %mb0, %fx1, %fx0; cvt.rn.f16x2.f32 %mb1, %fx3, %fx2;
    selp.b32 %mb0, %mb0, 0, %pr2; selp.b32 %mb1, %mb1, 0, %pr2;
    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%fa8, %fa9, %fa10, %fa11}, {%ma0, %ma1, %ma2, %ma3}, {%mb0, %mb1}, {%fa8, %fa9, %fa10, %fa11};
    add.u64 %rd23, %rd23, %rd_x8; selp.u64 %rd25, %rd23, %rd22, %pr3;
    ld.global.nc.v2.f32 {%fx0, %fx1}, [%rd25 +  0]; ld.global.nc.v2.f32 {%fx2, %fx3}, [%rd25 + 32];
    cvt.rn.f16x2.f32 %mb0, %fx1, %fx0; cvt.rn.f16x2.f32 %mb1, %fx3, %fx2;
    selp.b32 %mb0, %mb0, 0, %pr3; selp.b32 %mb1, %mb1, 0, %pr3;
    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%fa12, %fa13, %fa14, %fa15}, {%ma0, %ma1, %ma2, %ma3}, {%mb0, %mb1}, {%fa12, %fa13, %fa14, %fa15};
    add.u64 %rd21, %rd21, 8; add.u64 %rd26, %rd26, 1; add.u64 %rd22, %rd22, 64;
    add.u32 %r29, %r29, 1; setp.lt.u32 %p8, %r29, 8; @%p8 bra L_N4D_M4_SUB;
    bra L_N4D_KB_NEXT;

L_N4D_M2_SUB:
    ld.shared.u8 %r36, [%rd26 + 0]; ld.shared.u8 %r37, [%rd26 + 64];
    shl.b32 %r37, %r37, 8; or.b32 %r36, %r36, %r37; cvt.u16.u32 %he0, %r36;
    // @E4M3X2_F16X2 %he0 %sc0
    prmt.b32 %sc1, %sc0, 0, 0x1010; prmt.b32 %sc2, %sc0, 0, 0x3232;
    ld.shared.u8 %r36, [%rd21 +   0]; ld.shared.u8 %r37, [%rd21 +   4];
    shl.b32 %r37, %r37, 8; or.b32 %r36, %r36, %r37;
    // @E2M1X4_F16X2 %r36 %ma0 %ma2 %r38 %r39 %r40
    mul.rn.f16x2 %ma0, %ma0, %sc1; mul.rn.f16x2 %ma2, %ma2, %sc1;
    ld.shared.u8 %r36, [%rd21 + 640]; ld.shared.u8 %r37, [%rd21 + 644];
    shl.b32 %r37, %r37, 8; or.b32 %r36, %r36, %r37;
    // @E2M1X4_F16X2 %r36 %ma1 %ma3 %r38 %r39 %r40
    mul.rn.f16x2 %ma1, %ma1, %sc2; mul.rn.f16x2 %ma3, %ma3, %sc2;

    mov.u64 %rd23, %rd22;
    ld.global.nc.v2.f32 {%fx0, %fx1}, [%rd23 +  0]; ld.global.nc.v2.f32 {%fx2, %fx3}, [%rd23 + 32];
    cvt.rn.f16x2.f32 %mb0, %fx1, %fx0; cvt.rn.f16x2.f32 %mb1, %fx3, %fx2;
    selp.b32 %mb0, %mb0, 0, %pr0; selp.b32 %mb1, %mb1, 0, %pr0;
    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%fa0, %fa1, %fa2, %fa3}, {%ma0, %ma1, %ma2, %ma3}, {%mb0, %mb1}, {%fa0, %fa1, %fa2, %fa3};
    add.u64 %rd23, %rd23, %rd_x8; selp.u64 %rd25, %rd23, %rd22, %pr1;
    ld.global.nc.v2.f32 {%fx0, %fx1}, [%rd25 +  0]; ld.global.nc.v2.f32 {%fx2, %fx3}, [%rd25 + 32];
    cvt.rn.f16x2.f32 %mb0, %fx1, %fx0; cvt.rn.f16x2.f32 %mb1, %fx3, %fx2;
    selp.b32 %mb0, %mb0, 0, %pr1; selp.b32 %mb1, %mb1, 0, %pr1;
    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%fa4, %fa5, %fa6, %fa7}, {%ma0, %ma1, %ma2, %ma3}, {%mb0, %mb1}, {%fa4, %fa5, %fa6, %fa7};
    add.u64 %rd21, %rd21, 8; add.u64 %rd26, %rd26, 1; add.u64 %rd22, %rd22, 64;
    add.u32 %r29, %r29, 1; setp.lt.u32 %p8, %r29, 8; @%p8 bra L_N4D_M2_SUB;
    bra L_N4D_KB_NEXT;

L_N4D_M1_SUB:
    ld.shared.u8 %r36, [%rd26 + 0]; ld.shared.u8 %r37, [%rd26 + 64];
    shl.b32 %r37, %r37, 8; or.b32 %r36, %r36, %r37; cvt.u16.u32 %he0, %r36;
    // @E4M3X2_F16X2 %he0 %sc0
    prmt.b32 %sc1, %sc0, 0, 0x1010; prmt.b32 %sc2, %sc0, 0, 0x3232;
    ld.shared.u8 %r36, [%rd21 +   0]; ld.shared.u8 %r37, [%rd21 +   4];
    shl.b32 %r37, %r37, 8; or.b32 %r36, %r36, %r37;
    // @E2M1X4_F16X2 %r36 %ma0 %ma2 %r38 %r39 %r40
    mul.rn.f16x2 %ma0, %ma0, %sc1; mul.rn.f16x2 %ma2, %ma2, %sc1;
    ld.shared.u8 %r36, [%rd21 + 640]; ld.shared.u8 %r37, [%rd21 + 644];
    shl.b32 %r37, %r37, 8; or.b32 %r36, %r36, %r37;
    // @E2M1X4_F16X2 %r36 %ma1 %ma3 %r38 %r39 %r40
    mul.rn.f16x2 %ma1, %ma1, %sc2; mul.rn.f16x2 %ma3, %ma3, %sc2;

    ld.global.nc.v2.f32 {%fx0, %fx1}, [%rd22 +  0]; ld.global.nc.v2.f32 {%fx2, %fx3}, [%rd22 + 32];
    cvt.rn.f16x2.f32 %mb0, %fx1, %fx0; cvt.rn.f16x2.f32 %mb1, %fx3, %fx2;
    selp.b32 %mb0, %mb0, 0, %pr0; selp.b32 %mb1, %mb1, 0, %pr0;
    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%fa0, %fa1, %fa2, %fa3}, {%ma0, %ma1, %ma2, %ma3}, {%mb0, %mb1}, {%fa0, %fa1, %fa2, %fa3};
    add.u64 %rd21, %rd21, 8; add.u64 %rd26, %rd26, 1; add.u64 %rd22, %rd22, 64;
    add.u32 %r29, %r29, 1; setp.lt.u32 %p8, %r29, 8; @%p8 bra L_N4D_M1_SUB;

L_N4D_KB_NEXT:
    bar.warp.sync 0xffffffff;
    add.u32 %r25, %r25, 4;
    bra L_N4D_KB;

L_N4D_RED:
    bar.sync 0;
    shl.b32 %r26, %r1, 12;
    shl.b32 %r27, %r2, 4; add.u32 %r26, %r26, %r27;
    cvt.u64.u32 %rd_sred, %r26; add.u64 %rd_sred, %rd8, %rd_sred;
    setp.lt.u32 %p7, 0, %r35; @%p7 st.shared.v4.f32 [%rd_sred +    0], {%fa0, %fa1, %fa2, %fa3};
    setp.lt.u32 %p7, 1, %r35; @%p7 st.shared.v4.f32 [%rd_sred +  512], {%fa4, %fa5, %fa6, %fa7};
    setp.lt.u32 %p7, 2, %r35; @%p7 st.shared.v4.f32 [%rd_sred + 1024], {%fa8, %fa9, %fa10, %fa11};
    setp.lt.u32 %p7, 3, %r35; @%p7 st.shared.v4.f32 [%rd_sred + 1536], {%fa12, %fa13, %fa14, %fa15};
    setp.lt.u32 %p7, 4, %r35; @%p7 st.shared.v4.f32 [%rd_sred + 2048], {%fa16, %fa17, %fa18, %fa19};
    setp.lt.u32 %p7, 5, %r35; @%p7 st.shared.v4.f32 [%rd_sred + 2560], {%fa20, %fa21, %fa22, %fa23};
    setp.lt.u32 %p7, 6, %r35; @%p7 st.shared.v4.f32 [%rd_sred + 3072], {%fa24, %fa25, %fa26, %fa27};
    setp.lt.u32 %p7, 7, %r35; @%p7 st.shared.v4.f32 [%rd_sred + 3584], {%fa28, %fa29, %fa30, %fa31};
    bar.sync 0;

    add.u32 %r30, %r5, %r3;
    add.u32 %r31, %r30, 8;
    setp.lt.u32 %p0, %r30, %r11;
    setp.lt.u32 %p1, %r31, %r11;
    setp.ne.u64 %p5, %rd4, 0;
    shl.b32 %r32, %r4, 1;

    mov.u32 %r25, %r1;
L_N4D_OUT:
    setp.ge.u32 %p2, %r25, %r35;
    @%p2 bra L_N4D_EXIT;

    shl.b32 %r26, %r25, 9; add.u32 %r26, %r26, %r27;
    cvt.u64.u32 %rd10, %r26; add.u64 %rd10, %rd8, %rd10;
    ld.shared.v4.f32 {%fa0, %fa1, %fa2, %fa3}, [%rd10 +     0];
    ld.shared.v4.f32 {%fx0, %fx1, %fx2, %fx3}, [%rd10 +  4096];
    add.rn.f32 %fa0, %fa0, %fx0; add.rn.f32 %fa1, %fa1, %fx1; add.rn.f32 %fa2, %fa2, %fx2; add.rn.f32 %fa3, %fa3, %fx3;
    ld.shared.v4.f32 {%fx0, %fx1, %fx2, %fx3}, [%rd10 +  8192];
    ld.shared.v4.f32 {%fx4, %fx5, %fx6, %fx7}, [%rd10 + 12288];
    add.rn.f32 %fx0, %fx0, %fx4; add.rn.f32 %fx1, %fx1, %fx5; add.rn.f32 %fx2, %fx2, %fx6; add.rn.f32 %fx3, %fx3, %fx7;
    add.rn.f32 %fa0, %fa0, %fx0; add.rn.f32 %fa1, %fa1, %fx1; add.rn.f32 %fa2, %fa2, %fx2; add.rn.f32 %fa3, %fa3, %fx3;
    mul.rn.f32 %fa0, %fa0, %fsc2; mul.rn.f32 %fa1, %fa1, %fsc2; mul.rn.f32 %fa2, %fa2, %fsc2; mul.rn.f32 %fa3, %fa3, %fsc2;

    shl.b32 %r28, %r25, 3; add.u32 %r28, %r28, %r32;
    setp.lt.u32 %p3, %r28, %r34;
    @!%p3 bra L_N4D_OUT_N;
    add.u32 %r29, %r6, %r28;
    mul.wide.u32 %rd11, %r29, %r11; cvt.u64.u32 %rd12, %r30; add.u64 %rd11, %rd11, %rd12;
    shl.b64 %rd11, %rd11, 2; add.u64 %rd11, %rd3, %rd11;
    @!%p5 bra L_N4D_S0;
    cvt.u64.u32 %rd13, %r29; shl.b64 %rd13, %rd13, 2; add.u64 %rd13, %rd4, %rd13; ld.global.nc.f32 %fx0, [%rd13];
    @%p0 ld.global.f32 %fx1, [%rd11];      @%p0 fma.rn.f32 %fa0, %fa0, %fx0, %fx1;
    @%p1 ld.global.f32 %fx2, [%rd11 + 32]; @%p1 fma.rn.f32 %fa2, %fa2, %fx0, %fx2;
L_N4D_S0:
    @%p0 st.global.f32 [%rd11], %fa0;
    @%p1 st.global.f32 [%rd11 + 32], %fa2;

    add.u32 %r28, %r28, 1;
    setp.lt.u32 %p4, %r28, %r34;
    @!%p4 bra L_N4D_OUT_N;
    add.u32 %r29, %r6, %r28;
    mul.wide.u32 %rd11, %r29, %r11; cvt.u64.u32 %rd12, %r30; add.u64 %rd11, %rd11, %rd12;
    shl.b64 %rd11, %rd11, 2; add.u64 %rd11, %rd3, %rd11;
    @!%p5 bra L_N4D_S1;
    cvt.u64.u32 %rd13, %r29; shl.b64 %rd13, %rd13, 2; add.u64 %rd13, %rd4, %rd13; ld.global.nc.f32 %fx0, [%rd13];
    @%p0 ld.global.f32 %fx1, [%rd11];      @%p0 fma.rn.f32 %fa1, %fa1, %fx0, %fx1;
    @%p1 ld.global.f32 %fx2, [%rd11 + 32]; @%p1 fma.rn.f32 %fa3, %fa3, %fx0, %fx2;
L_N4D_S1:
    @%p0 st.global.f32 [%rd11], %fa1;
    @%p1 st.global.f32 [%rd11 + 32], %fa3;

L_N4D_OUT_N:
    add.u32 %r25, %r25, 4;
    bra L_N4D_OUT;

L_N4D_EXIT:
    ret;
}

// ============================================================================
// 2. q4_nvfp4_hmma_swiglu_gu_bm64_bn16_sk4_f32
//    Fused NVFP4-g16 Gate + Up + SiLU(Gate)*Up for B=1..64!
//    Grid: (ceil(I/16), ceil(M/64), 1), Block: (128, 1, 1). SMEM: 32 KB.
//    0-ULP batch-invariant across B=1..64; reads X once per K=128 block.
// ============================================================================
.visible .entry q4_nvfp4_hmma_swiglu_gu_bm64_bn16_sk4_f32(
    .param .u64 p_x,
    .param .u64 p_gw,
    .param .u64 p_gs,
    .param .f32 p_g_scale2,
    .param .u64 p_uw,
    .param .u64 p_us,
    .param .f32 p_u_scale2,
    .param .u64 p_out,
    .param .u32 p_M,
    .param .u32 p_I,
    .param .u32 p_K
)
{
    .shared .align 16 .b8 s_buf[32768]; // K-loop: s_w[4][16][80B]=5120B + s_s[4][16][8B]=512B; Epilogue: s_g[16384] + s_u[16384]!

    .reg .pred %p<12>, %pr<8>;
    .reg .b16  %he0;
    .reg .b32  %ma<4>, %mb<2>, %sc<3>;
    .reg .u32  %r<44>, %rw<4>;
    .reg .u64  %rd<36>, %rd_swl, %rd_swr, %rd_ssl, %rd_ssr, %rd_x8, %rd_sred, %rd_sc64;
    .reg .f32  %fg<32>, %fu<32>, %fx<8>, %fgsc2, %fusc2, %ft<8>;

    ld.param.u64 %rd0, [p_x];
    ld.param.u64 %rd1, [p_gw];
    ld.param.u64 %rd2, [p_gs];
    ld.param.f32 %fgsc2, [p_g_scale2];
    ld.param.u64 %rd28, [p_uw];
    ld.param.u64 %rd29, [p_us];
    ld.param.f32 %fusc2, [p_u_scale2];
    ld.param.u64 %rd3, [p_out];
    ld.param.u32 %r10, [p_M];
    ld.param.u32 %r11, [p_I];
    ld.param.u32 %r12, [p_K];

    mov.u32 %r0, %tid.x;
    shr.u32 %r1, %r0, 5;
    and.b32 %r2, %r0, 31;
    shr.u32 %r3, %r2, 2;
    and.b32 %r4, %r2, 3;

    mov.u32 %r5, %ctaid.x; shl.b32 %r5, %r5, 4;
    mov.u32 %r6, %ctaid.y; shl.b32 %r6, %r6, 6;
    sub.u32 %r34, %r10, %r6; min.u32 %r34, %r34, 64;
    add.u32 %r35, %r34, 7; shr.u32 %r35, %r35, 3;

    add.u32 %r7, %r3,  0; setp.lt.u32 %pr0, %r7, %r34;
    add.u32 %r7, %r3,  8; setp.lt.u32 %pr1, %r7, %r34;
    add.u32 %r7, %r3, 16; setp.lt.u32 %pr2, %r7, %r34;
    add.u32 %r7, %r3, 24; setp.lt.u32 %pr3, %r7, %r34;
    add.u32 %r7, %r3, 32; setp.lt.u32 %pr4, %r7, %r34;
    add.u32 %r7, %r3, 40; setp.lt.u32 %pr5, %r7, %r34;
    add.u32 %r7, %r3, 48; setp.lt.u32 %pr6, %r7, %r34;
    add.u32 %r7, %r3, 56; setp.lt.u32 %pr7, %r7, %r34;

    add.u32 %r7, %r5, %r3;
    add.u32 %r8, %r7, 8;
    setp.lt.u32 %p9, %r7, %r11;
    setp.lt.u32 %p10, %r8, %r11;
    shr.u32 %r14, %r12, 1;
    shl.b32 %r9, %r4, 4;
    mul.wide.u32 %rd5, %r7, %r14; cvt.u64.u32 %rd6, %r9; add.u64 %rd5, %rd5, %rd6;
    add.u64 %rd30, %rd28, %rd5;             // uw row0
    add.u64 %rd5,  %rd1,  %rd5;             // gw row0
    shl.b32 %r13, %r14, 3; cvt.u64.u32 %rd16, %r13;

    shr.u32 %r13, %r12, 4;
    add.u32 %r16, %r5, %r2;
    setp.lt.u32 %p11, %r2, 16;
    setp.lt.u32 %p6, %r16, %r11;
    and.pred %p11, %p11, %p6;
    mul.wide.u32 %rd6, %r16, %r13;
    add.u64 %rd31, %rd29, %rd6;             // us row
    add.u64 %rd6,  %rd2,  %rd6;             // gs row

    mov.u64 %rd8, s_buf;
    mul.lo.u32 %r16, %r1, 1280;
    mul.lo.u32 %r17, %r3, 80; add.u32 %r17, %r16, %r17;
    add.u32 %r18, %r17, %r9; cvt.u64.u32 %rd9, %r18; add.u64 %rd_swl, %rd8, %rd9;
    add.u32 %r18, %r17, %r4; cvt.u64.u32 %rd9, %r18; add.u64 %rd_swr, %rd8, %rd9;

    add.u64 %rd17, %rd8, 5120;
    shl.b32 %r16, %r1, 7;
    shl.b32 %r17, %r2, 3; add.u32 %r17, %r16, %r17; cvt.u64.u32 %rd9, %r17; add.u64 %rd_ssl, %rd17, %rd9;
    shl.b32 %r17, %r3, 3; add.u32 %r17, %r16, %r17; cvt.u64.u32 %rd9, %r17; add.u64 %rd_ssr, %rd17, %rd9;

    sub.u32 %r20, %r34, 1; min.u32 %r20, %r3, %r20; add.u32 %r20, %r6, %r20;
    shl.b32 %r21, %r4, 1;
    mul.wide.u32 %rd7, %r20, %r12; cvt.u64.u32 %rd9, %r21; add.u64 %rd7, %rd7, %rd9;
    shl.b64 %rd7, %rd7, 2; add.u64 %rd7, %rd0, %rd7;
    cvt.u64.u32 %rd_x8, %r12; shl.b64 %rd_x8, %rd_x8, 5;

    shr.u32 %r15, %r12, 7;

    mov.f32 %fg0, 0.0; mov.f32 %fg1, 0.0; mov.f32 %fg2, 0.0; mov.f32 %fg3, 0.0;
    mov.f32 %fg4, 0.0; mov.f32 %fg5, 0.0; mov.f32 %fg6, 0.0; mov.f32 %fg7, 0.0;
    mov.f32 %fg8, 0.0; mov.f32 %fg9, 0.0; mov.f32 %fg10, 0.0; mov.f32 %fg11, 0.0;
    mov.f32 %fg12, 0.0; mov.f32 %fg13, 0.0; mov.f32 %fg14, 0.0; mov.f32 %fg15, 0.0;
    mov.f32 %fg16, 0.0; mov.f32 %fg17, 0.0; mov.f32 %fg18, 0.0; mov.f32 %fg19, 0.0;
    mov.f32 %fg20, 0.0; mov.f32 %fg21, 0.0; mov.f32 %fg22, 0.0; mov.f32 %fg23, 0.0;
    mov.f32 %fg24, 0.0; mov.f32 %fg25, 0.0; mov.f32 %fg26, 0.0; mov.f32 %fg27, 0.0;
    mov.f32 %fg28, 0.0; mov.f32 %fg29, 0.0; mov.f32 %fg30, 0.0; mov.f32 %fg31, 0.0;

    mov.f32 %fu0, 0.0; mov.f32 %fu1, 0.0; mov.f32 %fu2, 0.0; mov.f32 %fu3, 0.0;
    mov.f32 %fu4, 0.0; mov.f32 %fu5, 0.0; mov.f32 %fu6, 0.0; mov.f32 %fu7, 0.0;
    mov.f32 %fu8, 0.0; mov.f32 %fu9, 0.0; mov.f32 %fu10, 0.0; mov.f32 %fu11, 0.0;
    mov.f32 %fu12, 0.0; mov.f32 %fu13, 0.0; mov.f32 %fu14, 0.0; mov.f32 %fu15, 0.0;
    mov.f32 %fu16, 0.0; mov.f32 %fu17, 0.0; mov.f32 %fu18, 0.0; mov.f32 %fu19, 0.0;
    mov.f32 %fu20, 0.0; mov.f32 %fu21, 0.0; mov.f32 %fu22, 0.0; mov.f32 %fu23, 0.0;
    mov.f32 %fu24, 0.0; mov.f32 %fu25, 0.0; mov.f32 %fu26, 0.0; mov.f32 %fu27, 0.0;
    mov.f32 %fu28, 0.0; mov.f32 %fu29, 0.0; mov.f32 %fu30, 0.0; mov.f32 %fu31, 0.0;

    mov.u32 %r25, %r1;
L_N4GU_KB:
    setp.ge.u32 %p1, %r25, %r15;
    @%p1 bra L_N4GU_RED;

    shl.b32 %r28, %r25, 6; cvt.u64.u32 %rd32, %r28;
    shl.b32 %r28, %r25, 3; cvt.u64.u32 %rd33, %r28;
    cvt.u64.u32 %rd24, %r25; shl.b64 %rd24, %rd24, 9; add.u64 %rd24, %rd7, %rd24;

    // --- GATE pass ---
    add.u64 %rd20, %rd5, %rd32;
    mov.u32 %rw0, 0; mov.u32 %rw1, 0; mov.u32 %rw2, 0; mov.u32 %rw3, 0;
    @%p9 ld.global.nc.v4.u32 {%rw0, %rw1, %rw2, %rw3}, [%rd20];
    st.shared.v4.u32 [%rd_swl + 0], {%rw0, %rw1, %rw2, %rw3};
    add.u64 %rd20, %rd20, %rd16;
    mov.u32 %rw0, 0; mov.u32 %rw1, 0; mov.u32 %rw2, 0; mov.u32 %rw3, 0;
    @%p10 ld.global.nc.v4.u32 {%rw0, %rw1, %rw2, %rw3}, [%rd20];
    st.shared.v4.u32 [%rd_swl + 640], {%rw0, %rw1, %rw2, %rw3};
    setp.lt.u32 %p6, %r2, 16;
    @!%p6 bra L_N4GU_WSG;
    mov.u64 %rd_sc64, 0;
    add.u64 %rd19, %rd6, %rd33;
    @%p11 ld.global.nc.u64 %rd_sc64, [%rd19];
    st.shared.u64 [%rd_ssl], %rd_sc64;
L_N4GU_WSG:
    bar.warp.sync 0xffffffff;

    mov.u64 %rd21, %rd_swr; mov.u64 %rd26, %rd_ssr; mov.u64 %rd22, %rd24; mov.u32 %r29, 0;
    setp.le.u32 %p7, %r34, 8;  @%p7 bra L_N4GU_GM1;
    setp.le.u32 %p7, %r34, 16; @%p7 bra L_N4GU_GM2;
L_N4GU_GM8:
    ld.shared.u8 %r36, [%rd26 + 0]; ld.shared.u8 %r37, [%rd26 + 64];
    shl.b32 %r37, %r37, 8; or.b32 %r36, %r36, %r37; cvt.u16.u32 %he0, %r36;
    // @E4M3X2_F16X2 %he0 %sc0
    prmt.b32 %sc1, %sc0, 0, 0x1010; prmt.b32 %sc2, %sc0, 0, 0x3232;
    ld.shared.u8 %r36, [%rd21 +   0]; ld.shared.u8 %r37, [%rd21 +   4];
    shl.b32 %r37, %r37, 8; or.b32 %r36, %r36, %r37;
    // @E2M1X4_F16X2 %r36 %ma0 %ma2 %r38 %r39 %r40
    mul.rn.f16x2 %ma0, %ma0, %sc1; mul.rn.f16x2 %ma2, %ma2, %sc1;
    ld.shared.u8 %r36, [%rd21 + 640]; ld.shared.u8 %r37, [%rd21 + 644];
    shl.b32 %r37, %r37, 8; or.b32 %r36, %r36, %r37;
    // @E2M1X4_F16X2 %r36 %ma1 %ma3 %r38 %r39 %r40
    mul.rn.f16x2 %ma1, %ma1, %sc2; mul.rn.f16x2 %ma3, %ma3, %sc2;
    mov.u64 %rd23, %rd22;
    ld.global.nc.v2.f32 {%fx0, %fx1}, [%rd23 +  0]; ld.global.nc.v2.f32 {%fx2, %fx3}, [%rd23 + 32];
    cvt.rn.f16x2.f32 %mb0, %fx1, %fx0; cvt.rn.f16x2.f32 %mb1, %fx3, %fx2;
    selp.b32 %mb0, %mb0, 0, %pr0; selp.b32 %mb1, %mb1, 0, %pr0;
    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%fg0, %fg1, %fg2, %fg3}, {%ma0, %ma1, %ma2, %ma3}, {%mb0, %mb1}, {%fg0, %fg1, %fg2, %fg3};
    add.u64 %rd23, %rd23, %rd_x8; selp.u64 %rd25, %rd23, %rd22, %pr1;
    ld.global.nc.v2.f32 {%fx0, %fx1}, [%rd25 +  0]; ld.global.nc.v2.f32 {%fx2, %fx3}, [%rd25 + 32];
    cvt.rn.f16x2.f32 %mb0, %fx1, %fx0; cvt.rn.f16x2.f32 %mb1, %fx3, %fx2;
    selp.b32 %mb0, %mb0, 0, %pr1; selp.b32 %mb1, %mb1, 0, %pr1;
    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%fg4, %fg5, %fg6, %fg7}, {%ma0, %ma1, %ma2, %ma3}, {%mb0, %mb1}, {%fg4, %fg5, %fg6, %fg7};
    add.u64 %rd23, %rd23, %rd_x8; selp.u64 %rd25, %rd23, %rd22, %pr2;
    ld.global.nc.v2.f32 {%fx0, %fx1}, [%rd25 +  0]; ld.global.nc.v2.f32 {%fx2, %fx3}, [%rd25 + 32];
    cvt.rn.f16x2.f32 %mb0, %fx1, %fx0; cvt.rn.f16x2.f32 %mb1, %fx3, %fx2;
    selp.b32 %mb0, %mb0, 0, %pr2; selp.b32 %mb1, %mb1, 0, %pr2;
    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%fg8, %fg9, %fg10, %fg11}, {%ma0, %ma1, %ma2, %ma3}, {%mb0, %mb1}, {%fg8, %fg9, %fg10, %fg11};
    add.u64 %rd23, %rd23, %rd_x8; selp.u64 %rd25, %rd23, %rd22, %pr3;
    ld.global.nc.v2.f32 {%fx0, %fx1}, [%rd25 +  0]; ld.global.nc.v2.f32 {%fx2, %fx3}, [%rd25 + 32];
    cvt.rn.f16x2.f32 %mb0, %fx1, %fx0; cvt.rn.f16x2.f32 %mb1, %fx3, %fx2;
    selp.b32 %mb0, %mb0, 0, %pr3; selp.b32 %mb1, %mb1, 0, %pr3;
    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%fg12, %fg13, %fg14, %fg15}, {%ma0, %ma1, %ma2, %ma3}, {%mb0, %mb1}, {%fg12, %fg13, %fg14, %fg15};
    add.u64 %rd23, %rd23, %rd_x8; selp.u64 %rd25, %rd23, %rd22, %pr4;
    ld.global.nc.v2.f32 {%fx0, %fx1}, [%rd25 +  0]; ld.global.nc.v2.f32 {%fx2, %fx3}, [%rd25 + 32];
    cvt.rn.f16x2.f32 %mb0, %fx1, %fx0; cvt.rn.f16x2.f32 %mb1, %fx3, %fx2;
    selp.b32 %mb0, %mb0, 0, %pr4; selp.b32 %mb1, %mb1, 0, %pr4;
    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%fg16, %fg17, %fg18, %fg19}, {%ma0, %ma1, %ma2, %ma3}, {%mb0, %mb1}, {%fg16, %fg17, %fg18, %fg19};
    add.u64 %rd23, %rd23, %rd_x8; selp.u64 %rd25, %rd23, %rd22, %pr5;
    ld.global.nc.v2.f32 {%fx0, %fx1}, [%rd25 +  0]; ld.global.nc.v2.f32 {%fx2, %fx3}, [%rd25 + 32];
    cvt.rn.f16x2.f32 %mb0, %fx1, %fx0; cvt.rn.f16x2.f32 %mb1, %fx3, %fx2;
    selp.b32 %mb0, %mb0, 0, %pr5; selp.b32 %mb1, %mb1, 0, %pr5;
    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%fg20, %fg21, %fg22, %fg23}, {%ma0, %ma1, %ma2, %ma3}, {%mb0, %mb1}, {%fg20, %fg21, %fg22, %fg23};
    add.u64 %rd23, %rd23, %rd_x8; selp.u64 %rd25, %rd23, %rd22, %pr6;
    ld.global.nc.v2.f32 {%fx0, %fx1}, [%rd25 +  0]; ld.global.nc.v2.f32 {%fx2, %fx3}, [%rd25 + 32];
    cvt.rn.f16x2.f32 %mb0, %fx1, %fx0; cvt.rn.f16x2.f32 %mb1, %fx3, %fx2;
    selp.b32 %mb0, %mb0, 0, %pr6; selp.b32 %mb1, %mb1, 0, %pr6;
    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%fg24, %fg25, %fg26, %fg27}, {%ma0, %ma1, %ma2, %ma3}, {%mb0, %mb1}, {%fg24, %fg25, %fg26, %fg27};
    add.u64 %rd23, %rd23, %rd_x8; selp.u64 %rd25, %rd23, %rd22, %pr7;
    ld.global.nc.v2.f32 {%fx0, %fx1}, [%rd25 +  0]; ld.global.nc.v2.f32 {%fx2, %fx3}, [%rd25 + 32];
    cvt.rn.f16x2.f32 %mb0, %fx1, %fx0; cvt.rn.f16x2.f32 %mb1, %fx3, %fx2;
    selp.b32 %mb0, %mb0, 0, %pr7; selp.b32 %mb1, %mb1, 0, %pr7;
    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%fg28, %fg29, %fg30, %fg31}, {%ma0, %ma1, %ma2, %ma3}, {%mb0, %mb1}, {%fg28, %fg29, %fg30, %fg31};
    add.u64 %rd21, %rd21, 8; add.u64 %rd26, %rd26, 1; add.u64 %rd22, %rd22, 64;
    add.u32 %r29, %r29, 1; setp.lt.u32 %p8, %r29, 8; @%p8 bra L_N4GU_GM8;
    bra L_N4GU_UP;

L_N4GU_GM2:
    ld.shared.u8 %r36, [%rd26 + 0]; ld.shared.u8 %r37, [%rd26 + 64];
    shl.b32 %r37, %r37, 8; or.b32 %r36, %r36, %r37; cvt.u16.u32 %he0, %r36;
    // @E4M3X2_F16X2 %he0 %sc0
    prmt.b32 %sc1, %sc0, 0, 0x1010; prmt.b32 %sc2, %sc0, 0, 0x3232;
    ld.shared.u8 %r36, [%rd21 +   0]; ld.shared.u8 %r37, [%rd21 +   4];
    shl.b32 %r37, %r37, 8; or.b32 %r36, %r36, %r37;
    // @E2M1X4_F16X2 %r36 %ma0 %ma2 %r38 %r39 %r40
    mul.rn.f16x2 %ma0, %ma0, %sc1; mul.rn.f16x2 %ma2, %ma2, %sc1;
    ld.shared.u8 %r36, [%rd21 + 640]; ld.shared.u8 %r37, [%rd21 + 644];
    shl.b32 %r37, %r37, 8; or.b32 %r36, %r36, %r37;
    // @E2M1X4_F16X2 %r36 %ma1 %ma3 %r38 %r39 %r40
    mul.rn.f16x2 %ma1, %ma1, %sc2; mul.rn.f16x2 %ma3, %ma3, %sc2;
    mov.u64 %rd23, %rd22;
    ld.global.nc.v2.f32 {%fx0, %fx1}, [%rd23 +  0]; ld.global.nc.v2.f32 {%fx2, %fx3}, [%rd23 + 32];
    cvt.rn.f16x2.f32 %mb0, %fx1, %fx0; cvt.rn.f16x2.f32 %mb1, %fx3, %fx2;
    selp.b32 %mb0, %mb0, 0, %pr0; selp.b32 %mb1, %mb1, 0, %pr0;
    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%fg0, %fg1, %fg2, %fg3}, {%ma0, %ma1, %ma2, %ma3}, {%mb0, %mb1}, {%fg0, %fg1, %fg2, %fg3};
    add.u64 %rd23, %rd23, %rd_x8; selp.u64 %rd25, %rd23, %rd22, %pr1;
    ld.global.nc.v2.f32 {%fx0, %fx1}, [%rd25 +  0]; ld.global.nc.v2.f32 {%fx2, %fx3}, [%rd25 + 32];
    cvt.rn.f16x2.f32 %mb0, %fx1, %fx0; cvt.rn.f16x2.f32 %mb1, %fx3, %fx2;
    selp.b32 %mb0, %mb0, 0, %pr1; selp.b32 %mb1, %mb1, 0, %pr1;
    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%fg4, %fg5, %fg6, %fg7}, {%ma0, %ma1, %ma2, %ma3}, {%mb0, %mb1}, {%fg4, %fg5, %fg6, %fg7};
    add.u64 %rd21, %rd21, 8; add.u64 %rd26, %rd26, 1; add.u64 %rd22, %rd22, 64;
    add.u32 %r29, %r29, 1; setp.lt.u32 %p8, %r29, 8; @%p8 bra L_N4GU_GM2;
    bra L_N4GU_UP;

L_N4GU_GM1:
    ld.shared.u8 %r36, [%rd26 + 0]; ld.shared.u8 %r37, [%rd26 + 64];
    shl.b32 %r37, %r37, 8; or.b32 %r36, %r36, %r37; cvt.u16.u32 %he0, %r36;
    // @E4M3X2_F16X2 %he0 %sc0
    prmt.b32 %sc1, %sc0, 0, 0x1010; prmt.b32 %sc2, %sc0, 0, 0x3232;
    ld.shared.u8 %r36, [%rd21 +   0]; ld.shared.u8 %r37, [%rd21 +   4];
    shl.b32 %r37, %r37, 8; or.b32 %r36, %r36, %r37;
    // @E2M1X4_F16X2 %r36 %ma0 %ma2 %r38 %r39 %r40
    mul.rn.f16x2 %ma0, %ma0, %sc1; mul.rn.f16x2 %ma2, %ma2, %sc1;
    ld.shared.u8 %r36, [%rd21 + 640]; ld.shared.u8 %r37, [%rd21 + 644];
    shl.b32 %r37, %r37, 8; or.b32 %r36, %r36, %r37;
    // @E2M1X4_F16X2 %r36 %ma1 %ma3 %r38 %r39 %r40
    mul.rn.f16x2 %ma1, %ma1, %sc2; mul.rn.f16x2 %ma3, %ma3, %sc2;
    ld.global.nc.v2.f32 {%fx0, %fx1}, [%rd22 +  0]; ld.global.nc.v2.f32 {%fx2, %fx3}, [%rd22 + 32];
    cvt.rn.f16x2.f32 %mb0, %fx1, %fx0; cvt.rn.f16x2.f32 %mb1, %fx3, %fx2;
    selp.b32 %mb0, %mb0, 0, %pr0; selp.b32 %mb1, %mb1, 0, %pr0;
    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%fg0, %fg1, %fg2, %fg3}, {%ma0, %ma1, %ma2, %ma3}, {%mb0, %mb1}, {%fg0, %fg1, %fg2, %fg3};
    add.u64 %rd21, %rd21, 8; add.u64 %rd26, %rd26, 1; add.u64 %rd22, %rd22, 64;
    add.u32 %r29, %r29, 1; setp.lt.u32 %p8, %r29, 8; @%p8 bra L_N4GU_GM1;

L_N4GU_UP:
    bar.warp.sync 0xffffffff;
    // --- UP pass ---
    add.u64 %rd20, %rd30, %rd32;
    mov.u32 %rw0, 0; mov.u32 %rw1, 0; mov.u32 %rw2, 0; mov.u32 %rw3, 0;
    @%p9 ld.global.nc.v4.u32 {%rw0, %rw1, %rw2, %rw3}, [%rd20];
    st.shared.v4.u32 [%rd_swl + 0], {%rw0, %rw1, %rw2, %rw3};
    add.u64 %rd20, %rd20, %rd16;
    mov.u32 %rw0, 0; mov.u32 %rw1, 0; mov.u32 %rw2, 0; mov.u32 %rw3, 0;
    @%p10 ld.global.nc.v4.u32 {%rw0, %rw1, %rw2, %rw3}, [%rd20];
    st.shared.v4.u32 [%rd_swl + 640], {%rw0, %rw1, %rw2, %rw3};
    setp.lt.u32 %p6, %r2, 16;
    @!%p6 bra L_N4GU_WSU;
    mov.u64 %rd_sc64, 0;
    add.u64 %rd19, %rd31, %rd33;
    @%p11 ld.global.nc.u64 %rd_sc64, [%rd19];
    st.shared.u64 [%rd_ssl], %rd_sc64;
L_N4GU_WSU:
    bar.warp.sync 0xffffffff;

    mov.u64 %rd21, %rd_swr; mov.u64 %rd26, %rd_ssr; mov.u64 %rd22, %rd24; mov.u32 %r29, 0;
    setp.le.u32 %p7, %r34, 8;  @%p7 bra L_N4GU_UM1;
    setp.le.u32 %p7, %r34, 16; @%p7 bra L_N4GU_UM2;
L_N4GU_UM8:
    ld.shared.u8 %r36, [%rd26 + 0]; ld.shared.u8 %r37, [%rd26 + 64];
    shl.b32 %r37, %r37, 8; or.b32 %r36, %r36, %r37; cvt.u16.u32 %he0, %r36;
    // @E4M3X2_F16X2 %he0 %sc0
    prmt.b32 %sc1, %sc0, 0, 0x1010; prmt.b32 %sc2, %sc0, 0, 0x3232;
    ld.shared.u8 %r36, [%rd21 +   0]; ld.shared.u8 %r37, [%rd21 +   4];
    shl.b32 %r37, %r37, 8; or.b32 %r36, %r36, %r37;
    // @E2M1X4_F16X2 %r36 %ma0 %ma2 %r38 %r39 %r40
    mul.rn.f16x2 %ma0, %ma0, %sc1; mul.rn.f16x2 %ma2, %ma2, %sc1;
    ld.shared.u8 %r36, [%rd21 + 640]; ld.shared.u8 %r37, [%rd21 + 644];
    shl.b32 %r37, %r37, 8; or.b32 %r36, %r36, %r37;
    // @E2M1X4_F16X2 %r36 %ma1 %ma3 %r38 %r39 %r40
    mul.rn.f16x2 %ma1, %ma1, %sc2; mul.rn.f16x2 %ma3, %ma3, %sc2;
    mov.u64 %rd23, %rd22;
    ld.global.nc.v2.f32 {%fx0, %fx1}, [%rd23 +  0]; ld.global.nc.v2.f32 {%fx2, %fx3}, [%rd23 + 32];
    cvt.rn.f16x2.f32 %mb0, %fx1, %fx0; cvt.rn.f16x2.f32 %mb1, %fx3, %fx2;
    selp.b32 %mb0, %mb0, 0, %pr0; selp.b32 %mb1, %mb1, 0, %pr0;
    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%fu0, %fu1, %fu2, %fu3}, {%ma0, %ma1, %ma2, %ma3}, {%mb0, %mb1}, {%fu0, %fu1, %fu2, %fu3};
    add.u64 %rd23, %rd23, %rd_x8; selp.u64 %rd25, %rd23, %rd22, %pr1;
    ld.global.nc.v2.f32 {%fx0, %fx1}, [%rd25 +  0]; ld.global.nc.v2.f32 {%fx2, %fx3}, [%rd25 + 32];
    cvt.rn.f16x2.f32 %mb0, %fx1, %fx0; cvt.rn.f16x2.f32 %mb1, %fx3, %fx2;
    selp.b32 %mb0, %mb0, 0, %pr1; selp.b32 %mb1, %mb1, 0, %pr1;
    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%fu4, %fu5, %fu6, %fu7}, {%ma0, %ma1, %ma2, %ma3}, {%mb0, %mb1}, {%fu4, %fu5, %fu6, %fu7};
    add.u64 %rd23, %rd23, %rd_x8; selp.u64 %rd25, %rd23, %rd22, %pr2;
    ld.global.nc.v2.f32 {%fx0, %fx1}, [%rd25 +  0]; ld.global.nc.v2.f32 {%fx2, %fx3}, [%rd25 + 32];
    cvt.rn.f16x2.f32 %mb0, %fx1, %fx0; cvt.rn.f16x2.f32 %mb1, %fx3, %fx2;
    selp.b32 %mb0, %mb0, 0, %pr2; selp.b32 %mb1, %mb1, 0, %pr2;
    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%fu8, %fu9, %fu10, %fu11}, {%ma0, %ma1, %ma2, %ma3}, {%mb0, %mb1}, {%fu8, %fu9, %fu10, %fu11};
    add.u64 %rd23, %rd23, %rd_x8; selp.u64 %rd25, %rd23, %rd22, %pr3;
    ld.global.nc.v2.f32 {%fx0, %fx1}, [%rd25 +  0]; ld.global.nc.v2.f32 {%fx2, %fx3}, [%rd25 + 32];
    cvt.rn.f16x2.f32 %mb0, %fx1, %fx0; cvt.rn.f16x2.f32 %mb1, %fx3, %fx2;
    selp.b32 %mb0, %mb0, 0, %pr3; selp.b32 %mb1, %mb1, 0, %pr3;
    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%fu12, %fu13, %fu14, %fu15}, {%ma0, %ma1, %ma2, %ma3}, {%mb0, %mb1}, {%fu12, %fu13, %fu14, %fu15};
    add.u64 %rd23, %rd23, %rd_x8; selp.u64 %rd25, %rd23, %rd22, %pr4;
    ld.global.nc.v2.f32 {%fx0, %fx1}, [%rd25 +  0]; ld.global.nc.v2.f32 {%fx2, %fx3}, [%rd25 + 32];
    cvt.rn.f16x2.f32 %mb0, %fx1, %fx0; cvt.rn.f16x2.f32 %mb1, %fx3, %fx2;
    selp.b32 %mb0, %mb0, 0, %pr4; selp.b32 %mb1, %mb1, 0, %pr4;
    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%fu16, %fu17, %fu18, %fu19}, {%ma0, %ma1, %ma2, %ma3}, {%mb0, %mb1}, {%fu16, %fu17, %fu18, %fu19};
    add.u64 %rd23, %rd23, %rd_x8; selp.u64 %rd25, %rd23, %rd22, %pr5;
    ld.global.nc.v2.f32 {%fx0, %fx1}, [%rd25 +  0]; ld.global.nc.v2.f32 {%fx2, %fx3}, [%rd25 + 32];
    cvt.rn.f16x2.f32 %mb0, %fx1, %fx0; cvt.rn.f16x2.f32 %mb1, %fx3, %fx2;
    selp.b32 %mb0, %mb0, 0, %pr5; selp.b32 %mb1, %mb1, 0, %pr5;
    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%fu20, %fu21, %fu22, %fu23}, {%ma0, %ma1, %ma2, %ma3}, {%mb0, %mb1}, {%fu20, %fu21, %fu22, %fu23};
    add.u64 %rd23, %rd23, %rd_x8; selp.u64 %rd25, %rd23, %rd22, %pr6;
    ld.global.nc.v2.f32 {%fx0, %fx1}, [%rd25 +  0]; ld.global.nc.v2.f32 {%fx2, %fx3}, [%rd25 + 32];
    cvt.rn.f16x2.f32 %mb0, %fx1, %fx0; cvt.rn.f16x2.f32 %mb1, %fx3, %fx2;
    selp.b32 %mb0, %mb0, 0, %pr6; selp.b32 %mb1, %mb1, 0, %pr6;
    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%fu24, %fu25, %fu26, %fu27}, {%ma0, %ma1, %ma2, %ma3}, {%mb0, %mb1}, {%fu24, %fu25, %fu26, %fu27};
    add.u64 %rd23, %rd23, %rd_x8; selp.u64 %rd25, %rd23, %rd22, %pr7;
    ld.global.nc.v2.f32 {%fx0, %fx1}, [%rd25 +  0]; ld.global.nc.v2.f32 {%fx2, %fx3}, [%rd25 + 32];
    cvt.rn.f16x2.f32 %mb0, %fx1, %fx0; cvt.rn.f16x2.f32 %mb1, %fx3, %fx2;
    selp.b32 %mb0, %mb0, 0, %pr7; selp.b32 %mb1, %mb1, 0, %pr7;
    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%fu28, %fu29, %fu30, %fu31}, {%ma0, %ma1, %ma2, %ma3}, {%mb0, %mb1}, {%fu28, %fu29, %fu30, %fu31};
    add.u64 %rd21, %rd21, 8; add.u64 %rd26, %rd26, 1; add.u64 %rd22, %rd22, 64;
    add.u32 %r29, %r29, 1; setp.lt.u32 %p8, %r29, 8; @%p8 bra L_N4GU_UM8;
    bra L_N4GU_NEXT;

L_N4GU_UM2:
    ld.shared.u8 %r36, [%rd26 + 0]; ld.shared.u8 %r37, [%rd26 + 64];
    shl.b32 %r37, %r37, 8; or.b32 %r36, %r36, %r37; cvt.u16.u32 %he0, %r36;
    // @E4M3X2_F16X2 %he0 %sc0
    prmt.b32 %sc1, %sc0, 0, 0x1010; prmt.b32 %sc2, %sc0, 0, 0x3232;
    ld.shared.u8 %r36, [%rd21 +   0]; ld.shared.u8 %r37, [%rd21 +   4];
    shl.b32 %r37, %r37, 8; or.b32 %r36, %r36, %r37;
    // @E2M1X4_F16X2 %r36 %ma0 %ma2 %r38 %r39 %r40
    mul.rn.f16x2 %ma0, %ma0, %sc1; mul.rn.f16x2 %ma2, %ma2, %sc1;
    ld.shared.u8 %r36, [%rd21 + 640]; ld.shared.u8 %r37, [%rd21 + 644];
    shl.b32 %r37, %r37, 8; or.b32 %r36, %r36, %r37;
    // @E2M1X4_F16X2 %r36 %ma1 %ma3 %r38 %r39 %r40
    mul.rn.f16x2 %ma1, %ma1, %sc2; mul.rn.f16x2 %ma3, %ma3, %sc2;
    mov.u64 %rd23, %rd22;
    ld.global.nc.v2.f32 {%fx0, %fx1}, [%rd23 +  0]; ld.global.nc.v2.f32 {%fx2, %fx3}, [%rd23 + 32];
    cvt.rn.f16x2.f32 %mb0, %fx1, %fx0; cvt.rn.f16x2.f32 %mb1, %fx3, %fx2;
    selp.b32 %mb0, %mb0, 0, %pr0; selp.b32 %mb1, %mb1, 0, %pr0;
    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%fu0, %fu1, %fu2, %fu3}, {%ma0, %ma1, %ma2, %ma3}, {%mb0, %mb1}, {%fu0, %fu1, %fu2, %fu3};
    add.u64 %rd23, %rd23, %rd_x8; selp.u64 %rd25, %rd23, %rd22, %pr1;
    ld.global.nc.v2.f32 {%fx0, %fx1}, [%rd25 +  0]; ld.global.nc.v2.f32 {%fx2, %fx3}, [%rd25 + 32];
    cvt.rn.f16x2.f32 %mb0, %fx1, %fx0; cvt.rn.f16x2.f32 %mb1, %fx3, %fx2;
    selp.b32 %mb0, %mb0, 0, %pr1; selp.b32 %mb1, %mb1, 0, %pr1;
    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%fu4, %fu5, %fu6, %fu7}, {%ma0, %ma1, %ma2, %ma3}, {%mb0, %mb1}, {%fu4, %fu5, %fu6, %fu7};
    add.u64 %rd21, %rd21, 8; add.u64 %rd26, %rd26, 1; add.u64 %rd22, %rd22, 64;
    add.u32 %r29, %r29, 1; setp.lt.u32 %p8, %r29, 8; @%p8 bra L_N4GU_UM2;
    bra L_N4GU_NEXT;

L_N4GU_UM1:
    ld.shared.u8 %r36, [%rd26 + 0]; ld.shared.u8 %r37, [%rd26 + 64];
    shl.b32 %r37, %r37, 8; or.b32 %r36, %r36, %r37; cvt.u16.u32 %he0, %r36;
    // @E4M3X2_F16X2 %he0 %sc0
    prmt.b32 %sc1, %sc0, 0, 0x1010; prmt.b32 %sc2, %sc0, 0, 0x3232;
    ld.shared.u8 %r36, [%rd21 +   0]; ld.shared.u8 %r37, [%rd21 +   4];
    shl.b32 %r37, %r37, 8; or.b32 %r36, %r36, %r37;
    // @E2M1X4_F16X2 %r36 %ma0 %ma2 %r38 %r39 %r40
    mul.rn.f16x2 %ma0, %ma0, %sc1; mul.rn.f16x2 %ma2, %ma2, %sc1;
    ld.shared.u8 %r36, [%rd21 + 640]; ld.shared.u8 %r37, [%rd21 + 644];
    shl.b32 %r37, %r37, 8; or.b32 %r36, %r36, %r37;
    // @E2M1X4_F16X2 %r36 %ma1 %ma3 %r38 %r39 %r40
    mul.rn.f16x2 %ma1, %ma1, %sc2; mul.rn.f16x2 %ma3, %ma3, %sc2;
    ld.global.nc.v2.f32 {%fx0, %fx1}, [%rd22 +  0]; ld.global.nc.v2.f32 {%fx2, %fx3}, [%rd22 + 32];
    cvt.rn.f16x2.f32 %mb0, %fx1, %fx0; cvt.rn.f16x2.f32 %mb1, %fx3, %fx2;
    selp.b32 %mb0, %mb0, 0, %pr0; selp.b32 %mb1, %mb1, 0, %pr0;
    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%fu0, %fu1, %fu2, %fu3}, {%ma0, %ma1, %ma2, %ma3}, {%mb0, %mb1}, {%fu0, %fu1, %fu2, %fu3};
    add.u64 %rd21, %rd21, 8; add.u64 %rd26, %rd26, 1; add.u64 %rd22, %rd22, 64;
    add.u32 %r29, %r29, 1; setp.lt.u32 %p8, %r29, 8; @%p8 bra L_N4GU_UM1;

L_N4GU_NEXT:
    bar.warp.sync 0xffffffff;
    add.u32 %r25, %r25, 4;
    bra L_N4GU_KB;

L_N4GU_RED:
    bar.sync 0;
    shl.b32 %r26, %r1, 12;
    shl.b32 %r27, %r2, 4; add.u32 %r26, %r26, %r27;
    cvt.u64.u32 %rd_sred, %r26; add.u64 %rd_sred, %rd8, %rd_sred;
    setp.lt.u32 %p7, 0, %r35; @%p7 st.shared.v4.f32 [%rd_sred +     0], {%fg0, %fg1, %fg2, %fg3};
    setp.lt.u32 %p7, 1, %r35; @%p7 st.shared.v4.f32 [%rd_sred +   512], {%fg4, %fg5, %fg6, %fg7};
    setp.lt.u32 %p7, 2, %r35; @%p7 st.shared.v4.f32 [%rd_sred +  1024], {%fg8, %fg9, %fg10, %fg11};
    setp.lt.u32 %p7, 3, %r35; @%p7 st.shared.v4.f32 [%rd_sred +  1536], {%fg12, %fg13, %fg14, %fg15};
    setp.lt.u32 %p7, 4, %r35; @%p7 st.shared.v4.f32 [%rd_sred +  2048], {%fg16, %fg17, %fg18, %fg19};
    setp.lt.u32 %p7, 5, %r35; @%p7 st.shared.v4.f32 [%rd_sred +  2560], {%fg20, %fg21, %fg22, %fg23};
    setp.lt.u32 %p7, 6, %r35; @%p7 st.shared.v4.f32 [%rd_sred +  3072], {%fg24, %fg25, %fg26, %fg27};
    setp.lt.u32 %p7, 7, %r35; @%p7 st.shared.v4.f32 [%rd_sred +  3584], {%fg28, %fg29, %fg30, %fg31};
    add.u64 %rd10, %rd_sred, 16384;
    setp.lt.u32 %p7, 0, %r35; @%p7 st.shared.v4.f32 [%rd10 +     0], {%fu0, %fu1, %fu2, %fu3};
    setp.lt.u32 %p7, 1, %r35; @%p7 st.shared.v4.f32 [%rd10 +   512], {%fu4, %fu5, %fu6, %fu7};
    setp.lt.u32 %p7, 2, %r35; @%p7 st.shared.v4.f32 [%rd10 +  1024], {%fu8, %fu9, %fu10, %fu11};
    setp.lt.u32 %p7, 3, %r35; @%p7 st.shared.v4.f32 [%rd10 +  1536], {%fu12, %fu13, %fu14, %fu15};
    setp.lt.u32 %p7, 4, %r35; @%p7 st.shared.v4.f32 [%rd10 +  2048], {%fu16, %fu17, %fu18, %fu19};
    setp.lt.u32 %p7, 5, %r35; @%p7 st.shared.v4.f32 [%rd10 +  2560], {%fu20, %fu21, %fu22, %fu23};
    setp.lt.u32 %p7, 6, %r35; @%p7 st.shared.v4.f32 [%rd10 +  3072], {%fu24, %fu25, %fu26, %fu27};
    setp.lt.u32 %p7, 7, %r35; @%p7 st.shared.v4.f32 [%rd10 +  3584], {%fu28, %fu29, %fu30, %fu31};
    bar.sync 0;

    add.u32 %r30, %r5, %r3;
    add.u32 %r31, %r30, 8;
    setp.lt.u32 %p0, %r30, %r11;
    setp.lt.u32 %p1, %r31, %r11;
    shl.b32 %r32, %r4, 1;

    mov.u32 %r25, %r1;
L_N4GU_OUT:
    setp.ge.u32 %p2, %r25, %r35;
    @%p2 bra L_N4GU_EXIT;

    shl.b32 %r26, %r25, 9; add.u32 %r26, %r26, %r27;
    cvt.u64.u32 %rd10, %r26; add.u64 %rd10, %rd8, %rd10;
    // Reduce gate (w0+w1)+(w2+w3)
    ld.shared.v4.f32 {%fg0, %fg1, %fg2, %fg3}, [%rd10 +     0];
    ld.shared.v4.f32 {%fx0, %fx1, %fx2, %fx3}, [%rd10 +  4096];
    add.rn.f32 %fg0, %fg0, %fx0; add.rn.f32 %fg1, %fg1, %fx1; add.rn.f32 %fg2, %fg2, %fx2; add.rn.f32 %fg3, %fg3, %fx3;
    ld.shared.v4.f32 {%fx0, %fx1, %fx2, %fx3}, [%rd10 +  8192];
    ld.shared.v4.f32 {%fx4, %fx5, %fx6, %fx7}, [%rd10 + 12288];
    add.rn.f32 %fx0, %fx0, %fx4; add.rn.f32 %fx1, %fx1, %fx5; add.rn.f32 %fx2, %fx2, %fx6; add.rn.f32 %fx3, %fx3, %fx7;
    add.rn.f32 %fg0, %fg0, %fx0; add.rn.f32 %fg1, %fg1, %fx1; add.rn.f32 %fg2, %fg2, %fx2; add.rn.f32 %fg3, %fg3, %fx3;
    mul.rn.f32 %fg0, %fg0, %fgsc2; mul.rn.f32 %fg1, %fg1, %fgsc2; mul.rn.f32 %fg2, %fg2, %fgsc2; mul.rn.f32 %fg3, %fg3, %fgsc2;

    // Reduce up (w0+w1)+(w2+w3)
    add.u64 %rd10, %rd10, 16384;
    ld.shared.v4.f32 {%fu0, %fu1, %fu2, %fu3}, [%rd10 +     0];
    ld.shared.v4.f32 {%fx0, %fx1, %fx2, %fx3}, [%rd10 +  4096];
    add.rn.f32 %fu0, %fu0, %fx0; add.rn.f32 %fu1, %fu1, %fx1; add.rn.f32 %fu2, %fu2, %fx2; add.rn.f32 %fu3, %fu3, %fx3;
    ld.shared.v4.f32 {%fx0, %fx1, %fx2, %fx3}, [%rd10 +  8192];
    ld.shared.v4.f32 {%fx4, %fx5, %fx6, %fx7}, [%rd10 + 12288];
    add.rn.f32 %fx0, %fx0, %fx4; add.rn.f32 %fx1, %fx1, %fx5; add.rn.f32 %fx2, %fx2, %fx6; add.rn.f32 %fx3, %fx3, %fx7;
    add.rn.f32 %fu0, %fu0, %fx0; add.rn.f32 %fu1, %fu1, %fx1; add.rn.f32 %fu2, %fu2, %fx2; add.rn.f32 %fu3, %fu3, %fx3;
    mul.rn.f32 %fu0, %fu0, %fusc2; mul.rn.f32 %fu1, %fu1, %fusc2; mul.rn.f32 %fu2, %fu2, %fusc2; mul.rn.f32 %fu3, %fu3, %fusc2;

    // SwiGLU: silu(fg) * fu = (fg / (1 + exp(-fg))) * fu
    mul.rn.f32 %ft0, %fg0, 0fBFB8AA3B; ex2.approx.f32 %ft0, %ft0; add.rn.f32 %ft0, %ft0, 1.0; rcp.rn.f32 %ft0, %ft0; mul.rn.f32 %fg0, %fg0, %ft0; mul.rn.f32 %fg0, %fg0, %fu0;
    mul.rn.f32 %ft1, %fg1, 0fBFB8AA3B; ex2.approx.f32 %ft1, %ft1; add.rn.f32 %ft1, %ft1, 1.0; rcp.rn.f32 %ft1, %ft1; mul.rn.f32 %fg1, %fg1, %ft1; mul.rn.f32 %fg1, %fg1, %fu1;
    mul.rn.f32 %ft2, %fg2, 0fBFB8AA3B; ex2.approx.f32 %ft2, %ft2; add.rn.f32 %ft2, %ft2, 1.0; rcp.rn.f32 %ft2, %ft2; mul.rn.f32 %fg2, %fg2, %ft2; mul.rn.f32 %fg2, %fg2, %fu2;
    mul.rn.f32 %ft3, %fg3, 0fBFB8AA3B; ex2.approx.f32 %ft3, %ft3; add.rn.f32 %ft3, %ft3, 1.0; rcp.rn.f32 %ft3, %ft3; mul.rn.f32 %fg3, %fg3, %ft3; mul.rn.f32 %fg3, %fg3, %fu3;

    shl.b32 %r28, %r25, 3; add.u32 %r28, %r28, %r32;
    setp.lt.u32 %p3, %r28, %r34;
    @!%p3 bra L_N4GU_OUT_N;
    add.u32 %r29, %r6, %r28;
    mul.wide.u32 %rd11, %r29, %r11; cvt.u64.u32 %rd12, %r30; add.u64 %rd11, %rd11, %rd12;
    shl.b64 %rd11, %rd11, 2; add.u64 %rd11, %rd3, %rd11;
    @%p0 st.global.f32 [%rd11], %fg0;
    @%p1 st.global.f32 [%rd11 + 32], %fg2;

    add.u32 %r28, %r28, 1;
    setp.lt.u32 %p4, %r28, %r34;
    @!%p4 bra L_N4GU_OUT_N;
    add.u32 %r29, %r6, %r28;
    mul.wide.u32 %rd11, %r29, %r11; cvt.u64.u32 %rd12, %r30; add.u64 %rd11, %rd11, %rd12;
    shl.b64 %rd11, %rd11, 2; add.u64 %rd11, %rd3, %rd11;
    @%p0 st.global.f32 [%rd11], %fg1;
    @%p1 st.global.f32 [%rd11 + 32], %fg3;

L_N4GU_OUT_N:
    add.u32 %r25, %r25, 4;
    bra L_N4GU_OUT;

L_N4GU_EXIT:
    ret;
}
"#;
