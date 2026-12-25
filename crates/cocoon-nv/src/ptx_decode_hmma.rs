//! Hand-crafted strictly-ASCII PTX 8.1 (`sm_89`+: Ada, Hopper H100/H200, Blackwell)
//! World-#1 `B=1..64` `0-ULP` Batch-Invariant Native HMMA (`m16n8k16.f16.f16`) Decode Kernels:
//! 1. `q4_fp8_hmma_gemm_bm64_bn16_sk4_f32` - BN=16, BM=64, 4-warp Split-K, 1x W read B=1..64, ZERO bar.sync in K-loop!
//! 2. `q4_fp8_hmma_hc_down_inj_sk8_s1`     - 136-CTA SK=8 Fused HC.Down + HC.Inject for B=1..64!
//! 3. `q4_fp8_hmma_hc_down_inj_sk8_s2`     - Fixed-order SK=8 Reduce + HC Post-Down (silu + 2*sigmoid)!
//! 4. `q4_fp8_hmma_hc_up_gate_mix_bm64`    - 128-CTA Fused HC.Up + Sigmoid + Mean_c(g*xn), ZERO d_hc_up DRAM!

pub const COCOON_NV_DECODE_HMMA_PTX: &str = r#"
.version 8.1
.target sm_89
.address_size 64

// ============================================================================
// 1. q4_fp8_hmma_gemm_bm64_bn16_sk4_f32
//    Native SM89/Hopper/Blackwell HMMA m16n8k16.f16.f16 Decode GEMM!
//    BN=16 (128..512 CTAs @ B=1!), BM=64 (1x W read @ B=1..64!), 4-warp Split-K.
//    ZERO bar.sync in K-loop, ZERO quant kernel, 16 KB SMEM, 0-ULP B=1..64!
// ============================================================================
.visible .entry q4_fp8_hmma_gemm_bm64_bn16_sk4_f32(
    .param .u64 p_x,
    .param .u64 p_w,
    .param .u64 p_s,
    .param .u64 p_out,
    .param .u64 p_accum_scale,
    .param .u32 p_M,
    .param .u32 p_N,
    .param .u32 p_K
)
{
    .shared .align 16 .b8 s_buf[16384]; // K-loop: s_w[4][16][144B]=9216B; Epilogue: s_red[4][8][32][16B]=16384B!

    .reg .pred %p<12>, %pr<8>;
    .reg .b16  %he<4>;
    .reg .b32  %ma<4>, %mb<2>;
    .reg .u32  %r<40>, %rw<8>;
    .reg .u64  %rd<28>, %rd_swl, %rd_swr, %rd_x8, %rd_sred;
    .reg .f32  %fa<32>, %ft<32>, %fx<8>, %fws;

    ld.param.u64 %rd0, [p_x];
    ld.param.u64 %rd1, [p_w];
    ld.param.u64 %rd2, [p_s];
    ld.param.u64 %rd3, [p_out];
    ld.param.u64 %rd4, [p_accum_scale];
    ld.param.u32 %r10, [p_M];
    ld.param.u32 %r11, [p_N];
    ld.param.u32 %r12, [p_K];

    mov.u32 %r0, %tid.x;
    shr.u32 %r1, %r0, 5;                   // warp 0..3
    and.b32 %r2, %r0, 31;                  // lane 0..31
    shr.u32 %r3, %r2, 2;                   // groupID 0..7
    and.b32 %r4, %r2, 3;                   // tid_in_group 0..3

    mov.u32 %r5, %ctaid.x; shl.b32 %r5, %r5, 4;     // cta_n = ctaid.x * 16
    mov.u32 %r6, %ctaid.y; shl.b32 %r6, %r6, 6;     // cta_m = ctaid.y * 64
    sub.u32 %r34, %r10, %r6; min.u32 %r34, %r34, 64; // r_lim in 1..64
    add.u32 %r35, %r34, 7; shr.u32 %r35, %r35, 3;   // n_mt = ceil(r_lim / 8) in 1..8

    // Predicates %pm0..%pm7 for (mt*8 + groupID) < r_lim
    add.u32 %r7, %r3,  0; setp.lt.u32 %pr0, %r7, %r34;
    add.u32 %r7, %r3,  8; setp.lt.u32 %pr1, %r7, %r34;
    add.u32 %r7, %r3, 16; setp.lt.u32 %pr2, %r7, %r34;
    add.u32 %r7, %r3, 24; setp.lt.u32 %pr3, %r7, %r34;
    add.u32 %r7, %r3, 32; setp.lt.u32 %pr4, %r7, %r34;
    add.u32 %r7, %r3, 40; setp.lt.u32 %pr5, %r7, %r34;
    add.u32 %r7, %r3, 48; setp.lt.u32 %pr6, %r7, %r34;
    add.u32 %r7, %r3, 56; setp.lt.u32 %pr7, %r7, %r34;

    // Coalesced W load coords: w_row = lane >> 1 (0..15), w_half = (lane & 1) * 64
    shr.u32 %r7, %r2, 1;                   // 0..15
    and.b32 %r8, %r2, 1; shl.b32 %r8, %r8, 6; // 0 or 64
    add.u32 %r9, %r5, %r7;                 // global w_row
    setp.lt.u32 %p9, %r9, %r11;
    mul.wide.u32 %rd5, %r9, %r12; cvt.u64.u32 %rd6, %r8; add.u64 %rd5, %rd5, %rd6; add.u64 %rd5, %rd1, %rd5;

    // Warp-private s_w[warp][16][144B] load & read ptrs
    mov.u64 %rd8, s_buf;
    mul.lo.u32 %r16, %r1, 2304;            // warp * 16 * 144
    mul.lo.u32 %r17, %r7, 144; add.u32 %r17, %r16, %r17; add.u32 %r17, %r17, %r8;
    cvt.u64.u32 %rd9, %r17; add.u64 %rd_swl, %rd8, %rd9;
    mul.lo.u32 %r18, %r3, 144; add.u32 %r18, %r16, %r18; shl.b32 %r19, %r4, 1; add.u32 %r18, %r18, %r19;
    cvt.u64.u32 %rd9, %r18; add.u64 %rd_swr, %rd8, %rd9;

    // X base for mt=0: &X[(cta_m + min(groupID, r_lim-1)) * K + tid_in_group*2] (always in-bounds!)
    sub.u32 %r20, %r34, 1; min.u32 %r20, %r3, %r20; add.u32 %r20, %r6, %r20;
    shl.b32 %r21, %r4, 1;
    mul.wide.u32 %rd7, %r20, %r12; cvt.u64.u32 %rd9, %r21; add.u64 %rd7, %rd7, %rd9;
    shl.b64 %rd7, %rd7, 2; add.u64 %rd7, %rd0, %rd7;
    cvt.u64.u32 %rd_x8, %r12; shl.b64 %rd_x8, %rd_x8, 5; // 8 * K * 4 bytes!

    // Scale base: rb = cta_n / 128, bk = K / 128
    shr.u32 %r13, %r5, 7;
    shr.u32 %r15, %r12, 7;
    mul.wide.u32 %rd6, %r13, %r15; shl.b64 %rd6, %rd6, 2; add.u64 %rd6, %rd2, %rd6;

    mov.f32 %fa0, 0.0; mov.f32 %fa1, 0.0; mov.f32 %fa2, 0.0; mov.f32 %fa3, 0.0;
    mov.f32 %fa4, 0.0; mov.f32 %fa5, 0.0; mov.f32 %fa6, 0.0; mov.f32 %fa7, 0.0;
    mov.f32 %fa8, 0.0; mov.f32 %fa9, 0.0; mov.f32 %fa10, 0.0; mov.f32 %fa11, 0.0;
    mov.f32 %fa12, 0.0; mov.f32 %fa13, 0.0; mov.f32 %fa14, 0.0; mov.f32 %fa15, 0.0;
    mov.f32 %fa16, 0.0; mov.f32 %fa17, 0.0; mov.f32 %fa18, 0.0; mov.f32 %fa19, 0.0;
    mov.f32 %fa20, 0.0; mov.f32 %fa21, 0.0; mov.f32 %fa22, 0.0; mov.f32 %fa23, 0.0;
    mov.f32 %fa24, 0.0; mov.f32 %fa25, 0.0; mov.f32 %fa26, 0.0; mov.f32 %fa27, 0.0;
    mov.f32 %fa28, 0.0; mov.f32 %fa29, 0.0; mov.f32 %fa30, 0.0; mov.f32 %fa31, 0.0;

    // 4-warp Split-K loop (ZERO bar.sync 0 inside loop!)
    mov.u32 %r25, %r1;                     // kb = warp, step +4
L_HDG_KB:
    setp.ge.u32 %p1, %r25, %r15;
    @%p1 bra L_HDG_RED;

    cvt.u64.u32 %rd10, %r25; shl.b64 %rd10, %rd10, 2; add.u64 %rd10, %rd6, %rd10;
    ld.global.nc.f32 %fws, [%rd10];

    shl.b32 %r28, %r25, 7;             // kb * 128
    cvt.u64.u32 %rd20, %r28;
    add.u64 %rd20, %rd5, %rd20; // &W[(n_base + (lane>>1))*K + kb*128 + (lane&1)*64]
    mov.u32 %rw0, 0; mov.u32 %rw1, 0; mov.u32 %rw2, 0; mov.u32 %rw3, 0;
    mov.u32 %rw4, 0; mov.u32 %rw5, 0; mov.u32 %rw6, 0; mov.u32 %rw7, 0;
    @%p9 ld.global.nc.v4.u32 {%rw0, %rw1, %rw2, %rw3}, [%rd20 +  0];
    @%p9 ld.global.nc.v4.u32 {%rw4, %rw5, %rw6, %rw7}, [%rd20 + 16];
    st.shared.v4.u32 [%rd_swl +  0], {%rw0, %rw1, %rw2, %rw3};
    st.shared.v4.u32 [%rd_swl + 16], {%rw4, %rw5, %rw6, %rw7};
    mov.u32 %rw0, 0; mov.u32 %rw1, 0; mov.u32 %rw2, 0; mov.u32 %rw3, 0;
    mov.u32 %rw4, 0; mov.u32 %rw5, 0; mov.u32 %rw6, 0; mov.u32 %rw7, 0;
    @%p9 ld.global.nc.v4.u32 {%rw0, %rw1, %rw2, %rw3}, [%rd20 + 32];
    @%p9 ld.global.nc.v4.u32 {%rw4, %rw5, %rw6, %rw7}, [%rd20 + 48];
    st.shared.v4.u32 [%rd_swl + 32], {%rw0, %rw1, %rw2, %rw3};
    st.shared.v4.u32 [%rd_swl + 48], {%rw4, %rw5, %rw6, %rw7};
    bar.warp.sync 0xffffffff;

    // X ptr for this kb: rd24 = rd7 + kb * 128 * 4
    cvt.u64.u32 %rd24, %r25; shl.b64 %rd24, %rd24, 9; add.u64 %rd24, %rd7, %rd24;
    setp.le.u32 %p7, %r34, 8;  @%p7 bra L_HDG_D_M1;
    setp.le.u32 %p7, %r34, 16; @%p7 bra L_HDG_D_M2;
    setp.le.u32 %p7, %r34, 32; @%p7 bra L_HDG_D_M4;
    mov.f32 %ft0, 0.0; mov.f32 %ft1, 0.0; mov.f32 %ft2, 0.0; mov.f32 %ft3, 0.0;
    mov.f32 %ft4, 0.0; mov.f32 %ft5, 0.0; mov.f32 %ft6, 0.0; mov.f32 %ft7, 0.0;
    mov.f32 %ft8, 0.0; mov.f32 %ft9, 0.0; mov.f32 %ft10, 0.0; mov.f32 %ft11, 0.0;
    mov.f32 %ft12, 0.0; mov.f32 %ft13, 0.0; mov.f32 %ft14, 0.0; mov.f32 %ft15, 0.0;
    mov.f32 %ft16, 0.0; mov.f32 %ft17, 0.0; mov.f32 %ft18, 0.0; mov.f32 %ft19, 0.0;
    mov.f32 %ft20, 0.0; mov.f32 %ft21, 0.0; mov.f32 %ft22, 0.0; mov.f32 %ft23, 0.0;
    mov.f32 %ft24, 0.0; mov.f32 %ft25, 0.0; mov.f32 %ft26, 0.0; mov.f32 %ft27, 0.0;
    mov.f32 %ft28, 0.0; mov.f32 %ft29, 0.0; mov.f32 %ft30, 0.0; mov.f32 %ft31, 0.0;
    mov.u64 %rd21, %rd_swr;
    mov.u64 %rd22, %rd24;
    mov.u32 %r29, 0;
L_HDG_M8_SUB:
    ld.shared.u16 %he0, [%rd21 +    0]; ld.shared.u16 %he1, [%rd21 + 1152];
    ld.shared.u16 %he2, [%rd21 +    8]; ld.shared.u16 %he3, [%rd21 + 1160];
    cvt.rn.f16x2.e4m3x2 %ma0, %he0; cvt.rn.f16x2.e4m3x2 %ma1, %he1;
    cvt.rn.f16x2.e4m3x2 %ma2, %he2; cvt.rn.f16x2.e4m3x2 %ma3, %he3;
    mov.u64 %rd23, %rd22;
    ld.global.nc.v2.f32 {%fx0, %fx1}, [%rd23 +  0];
    ld.global.nc.v2.f32 {%fx2, %fx3}, [%rd23 + 32];
    cvt.rn.f16x2.f32 %mb0, %fx1, %fx0;
    cvt.rn.f16x2.f32 %mb1, %fx3, %fx2;
    selp.b32 %mb0, %mb0, 0, %pr0;
    selp.b32 %mb1, %mb1, 0, %pr0;
    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%ft0, %ft1, %ft2, %ft3}, {%ma0, %ma1, %ma2, %ma3}, {%mb0, %mb1}, {%ft0, %ft1, %ft2, %ft3};
    add.u64 %rd23, %rd23, %rd_x8;
    selp.u64 %rd25, %rd23, %rd22, %pr1;
    ld.global.nc.v2.f32 {%fx0, %fx1}, [%rd25 +  0];
    ld.global.nc.v2.f32 {%fx2, %fx3}, [%rd25 + 32];
    cvt.rn.f16x2.f32 %mb0, %fx1, %fx0;
    cvt.rn.f16x2.f32 %mb1, %fx3, %fx2;
    selp.b32 %mb0, %mb0, 0, %pr1;
    selp.b32 %mb1, %mb1, 0, %pr1;
    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%ft4, %ft5, %ft6, %ft7}, {%ma0, %ma1, %ma2, %ma3}, {%mb0, %mb1}, {%ft4, %ft5, %ft6, %ft7};
    add.u64 %rd23, %rd23, %rd_x8;
    selp.u64 %rd25, %rd23, %rd22, %pr2;
    ld.global.nc.v2.f32 {%fx0, %fx1}, [%rd25 +  0];
    ld.global.nc.v2.f32 {%fx2, %fx3}, [%rd25 + 32];
    cvt.rn.f16x2.f32 %mb0, %fx1, %fx0;
    cvt.rn.f16x2.f32 %mb1, %fx3, %fx2;
    selp.b32 %mb0, %mb0, 0, %pr2;
    selp.b32 %mb1, %mb1, 0, %pr2;
    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%ft8, %ft9, %ft10, %ft11}, {%ma0, %ma1, %ma2, %ma3}, {%mb0, %mb1}, {%ft8, %ft9, %ft10, %ft11};
    add.u64 %rd23, %rd23, %rd_x8;
    selp.u64 %rd25, %rd23, %rd22, %pr3;
    ld.global.nc.v2.f32 {%fx0, %fx1}, [%rd25 +  0];
    ld.global.nc.v2.f32 {%fx2, %fx3}, [%rd25 + 32];
    cvt.rn.f16x2.f32 %mb0, %fx1, %fx0;
    cvt.rn.f16x2.f32 %mb1, %fx3, %fx2;
    selp.b32 %mb0, %mb0, 0, %pr3;
    selp.b32 %mb1, %mb1, 0, %pr3;
    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%ft12, %ft13, %ft14, %ft15}, {%ma0, %ma1, %ma2, %ma3}, {%mb0, %mb1}, {%ft12, %ft13, %ft14, %ft15};
    add.u64 %rd23, %rd23, %rd_x8;
    selp.u64 %rd25, %rd23, %rd22, %pr4;
    ld.global.nc.v2.f32 {%fx0, %fx1}, [%rd25 +  0];
    ld.global.nc.v2.f32 {%fx2, %fx3}, [%rd25 + 32];
    cvt.rn.f16x2.f32 %mb0, %fx1, %fx0;
    cvt.rn.f16x2.f32 %mb1, %fx3, %fx2;
    selp.b32 %mb0, %mb0, 0, %pr4;
    selp.b32 %mb1, %mb1, 0, %pr4;
    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%ft16, %ft17, %ft18, %ft19}, {%ma0, %ma1, %ma2, %ma3}, {%mb0, %mb1}, {%ft16, %ft17, %ft18, %ft19};
    add.u64 %rd23, %rd23, %rd_x8;
    selp.u64 %rd25, %rd23, %rd22, %pr5;
    ld.global.nc.v2.f32 {%fx0, %fx1}, [%rd25 +  0];
    ld.global.nc.v2.f32 {%fx2, %fx3}, [%rd25 + 32];
    cvt.rn.f16x2.f32 %mb0, %fx1, %fx0;
    cvt.rn.f16x2.f32 %mb1, %fx3, %fx2;
    selp.b32 %mb0, %mb0, 0, %pr5;
    selp.b32 %mb1, %mb1, 0, %pr5;
    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%ft20, %ft21, %ft22, %ft23}, {%ma0, %ma1, %ma2, %ma3}, {%mb0, %mb1}, {%ft20, %ft21, %ft22, %ft23};
    add.u64 %rd23, %rd23, %rd_x8;
    selp.u64 %rd25, %rd23, %rd22, %pr6;
    ld.global.nc.v2.f32 {%fx0, %fx1}, [%rd25 +  0];
    ld.global.nc.v2.f32 {%fx2, %fx3}, [%rd25 + 32];
    cvt.rn.f16x2.f32 %mb0, %fx1, %fx0;
    cvt.rn.f16x2.f32 %mb1, %fx3, %fx2;
    selp.b32 %mb0, %mb0, 0, %pr6;
    selp.b32 %mb1, %mb1, 0, %pr6;
    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%ft24, %ft25, %ft26, %ft27}, {%ma0, %ma1, %ma2, %ma3}, {%mb0, %mb1}, {%ft24, %ft25, %ft26, %ft27};
    add.u64 %rd23, %rd23, %rd_x8;
    selp.u64 %rd25, %rd23, %rd22, %pr7;
    ld.global.nc.v2.f32 {%fx0, %fx1}, [%rd25 +  0];
    ld.global.nc.v2.f32 {%fx2, %fx3}, [%rd25 + 32];
    cvt.rn.f16x2.f32 %mb0, %fx1, %fx0;
    cvt.rn.f16x2.f32 %mb1, %fx3, %fx2;
    selp.b32 %mb0, %mb0, 0, %pr7;
    selp.b32 %mb1, %mb1, 0, %pr7;
    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%ft28, %ft29, %ft30, %ft31}, {%ma0, %ma1, %ma2, %ma3}, {%mb0, %mb1}, {%ft28, %ft29, %ft30, %ft31};
    add.u64 %rd21, %rd21, 16;
    add.u64 %rd22, %rd22, 64;
    add.u32 %r29, %r29, 1; setp.lt.u32 %p8, %r29, 8; @%p8 bra L_HDG_M8_SUB;
    fma.rn.f32 %fa0, %ft0, %fws, %fa0; fma.rn.f32 %fa1, %ft1, %fws, %fa1; fma.rn.f32 %fa2, %ft2, %fws, %fa2; fma.rn.f32 %fa3, %ft3, %fws, %fa3;
    fma.rn.f32 %fa4, %ft4, %fws, %fa4; fma.rn.f32 %fa5, %ft5, %fws, %fa5; fma.rn.f32 %fa6, %ft6, %fws, %fa6; fma.rn.f32 %fa7, %ft7, %fws, %fa7;
    fma.rn.f32 %fa8, %ft8, %fws, %fa8; fma.rn.f32 %fa9, %ft9, %fws, %fa9; fma.rn.f32 %fa10, %ft10, %fws, %fa10; fma.rn.f32 %fa11, %ft11, %fws, %fa11;
    fma.rn.f32 %fa12, %ft12, %fws, %fa12; fma.rn.f32 %fa13, %ft13, %fws, %fa13; fma.rn.f32 %fa14, %ft14, %fws, %fa14; fma.rn.f32 %fa15, %ft15, %fws, %fa15;
    fma.rn.f32 %fa16, %ft16, %fws, %fa16; fma.rn.f32 %fa17, %ft17, %fws, %fa17; fma.rn.f32 %fa18, %ft18, %fws, %fa18; fma.rn.f32 %fa19, %ft19, %fws, %fa19;
    fma.rn.f32 %fa20, %ft20, %fws, %fa20; fma.rn.f32 %fa21, %ft21, %fws, %fa21; fma.rn.f32 %fa22, %ft22, %fws, %fa22; fma.rn.f32 %fa23, %ft23, %fws, %fa23;
    fma.rn.f32 %fa24, %ft24, %fws, %fa24; fma.rn.f32 %fa25, %ft25, %fws, %fa25; fma.rn.f32 %fa26, %ft26, %fws, %fa26; fma.rn.f32 %fa27, %ft27, %fws, %fa27;
    fma.rn.f32 %fa28, %ft28, %fws, %fa28; fma.rn.f32 %fa29, %ft29, %fws, %fa29; fma.rn.f32 %fa30, %ft30, %fws, %fa30; fma.rn.f32 %fa31, %ft31, %fws, %fa31;
    bra L_HDG_D_DONE;
L_HDG_D_M4:
    mov.f32 %ft0, 0.0; mov.f32 %ft1, 0.0; mov.f32 %ft2, 0.0; mov.f32 %ft3, 0.0;
    mov.f32 %ft4, 0.0; mov.f32 %ft5, 0.0; mov.f32 %ft6, 0.0; mov.f32 %ft7, 0.0;
    mov.f32 %ft8, 0.0; mov.f32 %ft9, 0.0; mov.f32 %ft10, 0.0; mov.f32 %ft11, 0.0;
    mov.f32 %ft12, 0.0; mov.f32 %ft13, 0.0; mov.f32 %ft14, 0.0; mov.f32 %ft15, 0.0;
    mov.u64 %rd21, %rd_swr;
    mov.u64 %rd22, %rd24;
    mov.u32 %r29, 0;
L_HDG_M4_SUB:
    ld.shared.u16 %he0, [%rd21 +    0]; ld.shared.u16 %he1, [%rd21 + 1152];
    ld.shared.u16 %he2, [%rd21 +    8]; ld.shared.u16 %he3, [%rd21 + 1160];
    cvt.rn.f16x2.e4m3x2 %ma0, %he0; cvt.rn.f16x2.e4m3x2 %ma1, %he1;
    cvt.rn.f16x2.e4m3x2 %ma2, %he2; cvt.rn.f16x2.e4m3x2 %ma3, %he3;
    mov.u64 %rd23, %rd22;
    ld.global.nc.v2.f32 {%fx0, %fx1}, [%rd23 +  0];
    ld.global.nc.v2.f32 {%fx2, %fx3}, [%rd23 + 32];
    cvt.rn.f16x2.f32 %mb0, %fx1, %fx0;
    cvt.rn.f16x2.f32 %mb1, %fx3, %fx2;
    selp.b32 %mb0, %mb0, 0, %pr0;
    selp.b32 %mb1, %mb1, 0, %pr0;
    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%ft0, %ft1, %ft2, %ft3}, {%ma0, %ma1, %ma2, %ma3}, {%mb0, %mb1}, {%ft0, %ft1, %ft2, %ft3};
    add.u64 %rd23, %rd23, %rd_x8;
    selp.u64 %rd25, %rd23, %rd22, %pr1;
    ld.global.nc.v2.f32 {%fx0, %fx1}, [%rd25 +  0];
    ld.global.nc.v2.f32 {%fx2, %fx3}, [%rd25 + 32];
    cvt.rn.f16x2.f32 %mb0, %fx1, %fx0;
    cvt.rn.f16x2.f32 %mb1, %fx3, %fx2;
    selp.b32 %mb0, %mb0, 0, %pr1;
    selp.b32 %mb1, %mb1, 0, %pr1;
    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%ft4, %ft5, %ft6, %ft7}, {%ma0, %ma1, %ma2, %ma3}, {%mb0, %mb1}, {%ft4, %ft5, %ft6, %ft7};
    add.u64 %rd23, %rd23, %rd_x8;
    selp.u64 %rd25, %rd23, %rd22, %pr2;
    ld.global.nc.v2.f32 {%fx0, %fx1}, [%rd25 +  0];
    ld.global.nc.v2.f32 {%fx2, %fx3}, [%rd25 + 32];
    cvt.rn.f16x2.f32 %mb0, %fx1, %fx0;
    cvt.rn.f16x2.f32 %mb1, %fx3, %fx2;
    selp.b32 %mb0, %mb0, 0, %pr2;
    selp.b32 %mb1, %mb1, 0, %pr2;
    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%ft8, %ft9, %ft10, %ft11}, {%ma0, %ma1, %ma2, %ma3}, {%mb0, %mb1}, {%ft8, %ft9, %ft10, %ft11};
    add.u64 %rd23, %rd23, %rd_x8;
    selp.u64 %rd25, %rd23, %rd22, %pr3;
    ld.global.nc.v2.f32 {%fx0, %fx1}, [%rd25 +  0];
    ld.global.nc.v2.f32 {%fx2, %fx3}, [%rd25 + 32];
    cvt.rn.f16x2.f32 %mb0, %fx1, %fx0;
    cvt.rn.f16x2.f32 %mb1, %fx3, %fx2;
    selp.b32 %mb0, %mb0, 0, %pr3;
    selp.b32 %mb1, %mb1, 0, %pr3;
    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%ft12, %ft13, %ft14, %ft15}, {%ma0, %ma1, %ma2, %ma3}, {%mb0, %mb1}, {%ft12, %ft13, %ft14, %ft15};
    add.u64 %rd21, %rd21, 16;
    add.u64 %rd22, %rd22, 64;
    add.u32 %r29, %r29, 1; setp.lt.u32 %p8, %r29, 8; @%p8 bra L_HDG_M4_SUB;
    fma.rn.f32 %fa0, %ft0, %fws, %fa0; fma.rn.f32 %fa1, %ft1, %fws, %fa1; fma.rn.f32 %fa2, %ft2, %fws, %fa2; fma.rn.f32 %fa3, %ft3, %fws, %fa3;
    fma.rn.f32 %fa4, %ft4, %fws, %fa4; fma.rn.f32 %fa5, %ft5, %fws, %fa5; fma.rn.f32 %fa6, %ft6, %fws, %fa6; fma.rn.f32 %fa7, %ft7, %fws, %fa7;
    fma.rn.f32 %fa8, %ft8, %fws, %fa8; fma.rn.f32 %fa9, %ft9, %fws, %fa9; fma.rn.f32 %fa10, %ft10, %fws, %fa10; fma.rn.f32 %fa11, %ft11, %fws, %fa11;
    fma.rn.f32 %fa12, %ft12, %fws, %fa12; fma.rn.f32 %fa13, %ft13, %fws, %fa13; fma.rn.f32 %fa14, %ft14, %fws, %fa14; fma.rn.f32 %fa15, %ft15, %fws, %fa15;
    bra L_HDG_D_DONE;
L_HDG_D_M2:
    mov.f32 %ft0, 0.0; mov.f32 %ft1, 0.0; mov.f32 %ft2, 0.0; mov.f32 %ft3, 0.0;
    mov.f32 %ft4, 0.0; mov.f32 %ft5, 0.0; mov.f32 %ft6, 0.0; mov.f32 %ft7, 0.0;
    mov.u64 %rd21, %rd_swr;
    mov.u64 %rd22, %rd24;
    mov.u32 %r29, 0;
L_HDG_M2_SUB:
    ld.shared.u16 %he0, [%rd21 +    0]; ld.shared.u16 %he1, [%rd21 + 1152];
    ld.shared.u16 %he2, [%rd21 +    8]; ld.shared.u16 %he3, [%rd21 + 1160];
    cvt.rn.f16x2.e4m3x2 %ma0, %he0; cvt.rn.f16x2.e4m3x2 %ma1, %he1;
    cvt.rn.f16x2.e4m3x2 %ma2, %he2; cvt.rn.f16x2.e4m3x2 %ma3, %he3;
    mov.u64 %rd23, %rd22;
    ld.global.nc.v2.f32 {%fx0, %fx1}, [%rd23 +  0];
    ld.global.nc.v2.f32 {%fx2, %fx3}, [%rd23 + 32];
    cvt.rn.f16x2.f32 %mb0, %fx1, %fx0;
    cvt.rn.f16x2.f32 %mb1, %fx3, %fx2;
    selp.b32 %mb0, %mb0, 0, %pr0;
    selp.b32 %mb1, %mb1, 0, %pr0;
    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%ft0, %ft1, %ft2, %ft3}, {%ma0, %ma1, %ma2, %ma3}, {%mb0, %mb1}, {%ft0, %ft1, %ft2, %ft3};
    add.u64 %rd23, %rd23, %rd_x8;
    selp.u64 %rd25, %rd23, %rd22, %pr1;
    ld.global.nc.v2.f32 {%fx0, %fx1}, [%rd25 +  0];
    ld.global.nc.v2.f32 {%fx2, %fx3}, [%rd25 + 32];
    cvt.rn.f16x2.f32 %mb0, %fx1, %fx0;
    cvt.rn.f16x2.f32 %mb1, %fx3, %fx2;
    selp.b32 %mb0, %mb0, 0, %pr1;
    selp.b32 %mb1, %mb1, 0, %pr1;
    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%ft4, %ft5, %ft6, %ft7}, {%ma0, %ma1, %ma2, %ma3}, {%mb0, %mb1}, {%ft4, %ft5, %ft6, %ft7};
    add.u64 %rd21, %rd21, 16;
    add.u64 %rd22, %rd22, 64;
    add.u32 %r29, %r29, 1; setp.lt.u32 %p8, %r29, 8; @%p8 bra L_HDG_M2_SUB;
    fma.rn.f32 %fa0, %ft0, %fws, %fa0; fma.rn.f32 %fa1, %ft1, %fws, %fa1; fma.rn.f32 %fa2, %ft2, %fws, %fa2; fma.rn.f32 %fa3, %ft3, %fws, %fa3;
    fma.rn.f32 %fa4, %ft4, %fws, %fa4; fma.rn.f32 %fa5, %ft5, %fws, %fa5; fma.rn.f32 %fa6, %ft6, %fws, %fa6; fma.rn.f32 %fa7, %ft7, %fws, %fa7;
    bra L_HDG_D_DONE;
L_HDG_D_M1:
    mov.f32 %ft0, 0.0; mov.f32 %ft1, 0.0; mov.f32 %ft2, 0.0; mov.f32 %ft3, 0.0;
    mov.u64 %rd21, %rd_swr;
    mov.u64 %rd22, %rd24;
    mov.u32 %r29, 0;
L_HDG_M1_SUB:
    ld.shared.u16 %he0, [%rd21 +    0]; ld.shared.u16 %he1, [%rd21 + 1152];
    ld.shared.u16 %he2, [%rd21 +    8]; ld.shared.u16 %he3, [%rd21 + 1160];
    cvt.rn.f16x2.e4m3x2 %ma0, %he0; cvt.rn.f16x2.e4m3x2 %ma1, %he1;
    cvt.rn.f16x2.e4m3x2 %ma2, %he2; cvt.rn.f16x2.e4m3x2 %ma3, %he3;
    mov.u64 %rd23, %rd22;
    ld.global.nc.v2.f32 {%fx0, %fx1}, [%rd23 +  0];
    ld.global.nc.v2.f32 {%fx2, %fx3}, [%rd23 + 32];
    cvt.rn.f16x2.f32 %mb0, %fx1, %fx0;
    cvt.rn.f16x2.f32 %mb1, %fx3, %fx2;
    selp.b32 %mb0, %mb0, 0, %pr0;
    selp.b32 %mb1, %mb1, 0, %pr0;
    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%ft0, %ft1, %ft2, %ft3}, {%ma0, %ma1, %ma2, %ma3}, {%mb0, %mb1}, {%ft0, %ft1, %ft2, %ft3};
    add.u64 %rd21, %rd21, 16;
    add.u64 %rd22, %rd22, 64;
    add.u32 %r29, %r29, 1; setp.lt.u32 %p8, %r29, 8; @%p8 bra L_HDG_M1_SUB;
    fma.rn.f32 %fa0, %ft0, %fws, %fa0; fma.rn.f32 %fa1, %ft1, %fws, %fa1; fma.rn.f32 %fa2, %ft2, %fws, %fa2; fma.rn.f32 %fa3, %ft3, %fws, %fa3;
L_HDG_D_DONE:

    add.u32 %r25, %r25, 4;
    bra L_HDG_KB;

L_HDG_RED:
    bar.sync 0;                            // finish all s_w reads before reusing s_buf as s_red!
    shl.b32 %r26, %r1, 12;                 // warp * 4096
    shl.b32 %r27, %r2, 4; add.u32 %r26, %r26, %r27; // + lane * 16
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

    // All 4 warps cooperatively reduce & store mt = warp, warp + 4 (< n_mt)!
    add.u32 %r30, %r5, %r3;                // out_n0 = cta_n + groupID
    add.u32 %r31, %r30, 8;                 // out_n1 = out_n0 + 8
    setp.lt.u32 %p0, %r30, %r11;
    setp.lt.u32 %p1, %r31, %r11;
    setp.ne.u64 %p5, %rd4, 0;
    shl.b32 %r32, %r4, 1;                  // col0 = tid_in_group * 2

    mov.u32 %r25, %r1;                     // mt = warp, step +4
L_HDG_OUT:
    setp.ge.u32 %p2, %r25, %r35;
    @%p2 bra L_HDG_EXIT;

    // Fixed reduction order across warps 0..3: (w0 + w1) + (w2 + w3) -> 0-ULP BIT-EXACT!
    shl.b32 %r26, %r25, 9; add.u32 %r26, %r26, %r27; // mt*512 + lane*16
    cvt.u64.u32 %rd10, %r26; add.u64 %rd10, %rd8, %rd10;
    ld.shared.v4.f32 {%fa0, %fa1, %fa2, %fa3}, [%rd10 +     0];
    ld.shared.v4.f32 {%fx0, %fx1, %fx2, %fx3}, [%rd10 +  4096];
    add.f32 %fa0, %fa0, %fx0; add.f32 %fa1, %fa1, %fx1; add.f32 %fa2, %fa2, %fx2; add.f32 %fa3, %fa3, %fx3;
    ld.shared.v4.f32 {%ft0, %ft1, %ft2, %ft3}, [%rd10 +  8192];
    ld.shared.v4.f32 {%fx4, %fx5, %fx6, %fx7}, [%rd10 + 12288];
    add.f32 %ft0, %ft0, %fx4; add.f32 %ft1, %ft1, %fx5; add.f32 %ft2, %ft2, %fx6; add.f32 %ft3, %ft3, %fx7;
    add.f32 %fa0, %fa0, %ft0; add.f32 %fa1, %fa1, %ft1; add.f32 %fa2, %fa2, %ft2; add.f32 %fa3, %fa3, %ft3;

    // Store tok0 = cta_m + mt*8 + col0, tok1 = tok0 + 1
    shl.b32 %r28, %r25, 3; add.u32 %r28, %r28, %r32;
    setp.lt.u32 %p3, %r28, %r34;
    @!%p3 bra L_HDG_OUT_N;
    add.u32 %r29, %r6, %r28;
    mul.wide.u32 %rd11, %r29, %r11; cvt.u64.u32 %rd12, %r30; add.u64 %rd11, %rd11, %rd12;
    shl.b64 %rd11, %rd11, 2; add.u64 %rd11, %rd3, %rd11;
    @!%p5 bra L_HDG_S0;
    cvt.u64.u32 %rd13, %r29; shl.b64 %rd13, %rd13, 2; add.u64 %rd13, %rd4, %rd13; ld.global.nc.f32 %fx0, [%rd13];
    @%p0 ld.global.f32 %fx1, [%rd11];      @%p0 fma.rn.f32 %fa0, %fa0, %fx0, %fx1;
    @%p1 ld.global.f32 %fx2, [%rd11 + 32]; @%p1 fma.rn.f32 %fa2, %fa2, %fx0, %fx2;
L_HDG_S0:
    @%p0 st.global.f32 [%rd11], %fa0;
    @%p1 st.global.f32 [%rd11 + 32], %fa2;

    add.u32 %r28, %r28, 1;
    setp.lt.u32 %p4, %r28, %r34;
    @!%p4 bra L_HDG_OUT_N;
    add.u32 %r29, %r6, %r28;
    mul.wide.u32 %rd11, %r29, %r11; cvt.u64.u32 %rd12, %r30; add.u64 %rd11, %rd11, %rd12;
    shl.b64 %rd11, %rd11, 2; add.u64 %rd11, %rd3, %rd11;
    @!%p5 bra L_HDG_S1;
    cvt.u64.u32 %rd13, %r29; shl.b64 %rd13, %rd13, 2; add.u64 %rd13, %rd4, %rd13; ld.global.nc.f32 %fx0, [%rd13];
    @%p0 ld.global.f32 %fx1, [%rd11];      @%p0 fma.rn.f32 %fa1, %fa1, %fx0, %fx1;
    @%p1 ld.global.f32 %fx2, [%rd11 + 32]; @%p1 fma.rn.f32 %fa3, %fa3, %fx0, %fx2;
L_HDG_S1:
    @%p0 st.global.f32 [%rd11], %fa1;
    @%p1 st.global.f32 [%rd11 + 32], %fa3;

L_HDG_OUT_N:
    add.u32 %r25, %r25, 4;
    bra L_HDG_OUT;

L_HDG_EXIT:
    ret;
}

// ============================================================================
// 2. q4_fp8_hmma_hc_down_inj_sk8_s1
//    Stage 1: 136-CTA Split-K=8 Fused HC.Down (FP8 HMMA) + HC.Inject (BF16) for B=1..64!
//    Grid: (17, 8, 1), Block: (128, 1, 1). SMEM: 16 KB. 0-ULP B=1 == B=64!
// ============================================================================
.visible .entry q4_fp8_hmma_hc_down_inj_sk8_s1(
    .param .u64 p_xn,
    .param .u64 p_w_dn,
    .param .u64 p_s_dn,
    .param .u64 p_w_inj,
    .param .u64 p_part,
    .param .u32 p_M,
    .param .u32 p_K
)
{
    .shared .align 16 .b8 s_buf[16384];

    .reg .pred %p<12>, %pr<8>;
    .reg .b16  %he<4>;
    .reg .b32  %ma<4>, %mb<2>;
    .reg .u32  %r<42>, %rw<8>;
    .reg .u64  %rd<28>, %rd_swl, %rd_swr, %rd_x8, %rd_sred;
    .reg .f32  %fa<32>, %ft<32>, %fx<8>, %fws;

    ld.param.u64 %rd0, [p_xn];
    ld.param.u64 %rd1, [p_w_dn];
    ld.param.u64 %rd2, [p_s_dn];
    ld.param.u64 %rd3, [p_w_inj];
    ld.param.u64 %rd4, [p_part];
    ld.param.u32 %r10, [p_M];
    ld.param.u32 %r12, [p_K];

    mov.u32 %r0, %tid.x;
    shr.u32 %r1, %r0, 5;                   // warp 0..3
    and.b32 %r2, %r0, 31;                  // lane 0..31
    shr.u32 %r3, %r2, 2;                   // groupID 0..7
    and.b32 %r4, %r2, 3;                   // tid_in_group 0..3

    mov.u32 %r5, %ctaid.x;                 // 0..15 = hc.down, 16 = hc.inject!
    mov.u32 %r36, %ctaid.y;                // sk in 0..7
    shr.u32 %r15, %r12, 7;                 // bk = K / 128
    shr.u32 %r37, %r15, 3;                 // bk_per_sk = bk / 8
    mul.lo.u32 %r38, %r36, %r37;           // kb_start = sk * bk_per_sk
    add.u32 %r39, %r38, %r37;              // kb_end = kb_start + bk_per_sk

    setp.eq.u32 %p0, %r5, 16;
    @%p0 bra L_HCS1_INJ;

    // ---- Path A: hc.down (N=256, 16 rows per ctaid.x, BM=64 HMMA) ----
    shl.b32 %r5, %r5, 4;                   // cta_n = ctaid.x * 16
    mov.u32 %r34, %r10;                    // r_lim = M (1..64)
    add.u32 %r35, %r34, 7; shr.u32 %r35, %r35, 3;

    add.u32 %r7, %r3,  0; setp.lt.u32 %pr0, %r7, %r34;
    add.u32 %r7, %r3,  8; setp.lt.u32 %pr1, %r7, %r34;
    add.u32 %r7, %r3, 16; setp.lt.u32 %pr2, %r7, %r34;
    add.u32 %r7, %r3, 24; setp.lt.u32 %pr3, %r7, %r34;
    add.u32 %r7, %r3, 32; setp.lt.u32 %pr4, %r7, %r34;
    add.u32 %r7, %r3, 40; setp.lt.u32 %pr5, %r7, %r34;
    add.u32 %r7, %r3, 48; setp.lt.u32 %pr6, %r7, %r34;
    add.u32 %r7, %r3, 56; setp.lt.u32 %pr7, %r7, %r34;

    shr.u32 %r7, %r2, 1;
    and.b32 %r8, %r2, 1; shl.b32 %r8, %r8, 6;
    add.u32 %r9, %r5, %r7;
    setp.lt.u32 %p9, %r9, 256;
    mul.wide.u32 %rd5, %r9, %r12; cvt.u64.u32 %rd6, %r8; add.u64 %rd5, %rd5, %rd6; add.u64 %rd5, %rd1, %rd5;

    mov.u64 %rd8, s_buf;
    mul.lo.u32 %r16, %r1, 2304;
    mul.lo.u32 %r17, %r7, 144; add.u32 %r17, %r16, %r17; add.u32 %r17, %r17, %r8;
    cvt.u64.u32 %rd9, %r17; add.u64 %rd_swl, %rd8, %rd9;
    mul.lo.u32 %r18, %r3, 144; add.u32 %r18, %r16, %r18; shl.b32 %r19, %r4, 1; add.u32 %r18, %r18, %r19;
    cvt.u64.u32 %rd9, %r18; add.u64 %rd_swr, %rd8, %rd9;

    sub.u32 %r20, %r34, 1; min.u32 %r20, %r3, %r20;
    shl.b32 %r21, %r4, 1;
    mul.wide.u32 %rd7, %r20, %r12; cvt.u64.u32 %rd9, %r21; add.u64 %rd7, %rd7, %rd9;
    shl.b64 %rd7, %rd7, 2; add.u64 %rd7, %rd0, %rd7;
    cvt.u64.u32 %rd_x8, %r12; shl.b64 %rd_x8, %rd_x8, 5;

    shr.u32 %r13, %r5, 7;
    mul.wide.u32 %rd6, %r13, %r15; shl.b64 %rd6, %rd6, 2; add.u64 %rd6, %rd2, %rd6;

    mov.f32 %fa0, 0.0; mov.f32 %fa1, 0.0; mov.f32 %fa2, 0.0; mov.f32 %fa3, 0.0;
    mov.f32 %fa4, 0.0; mov.f32 %fa5, 0.0; mov.f32 %fa6, 0.0; mov.f32 %fa7, 0.0;
    mov.f32 %fa8, 0.0; mov.f32 %fa9, 0.0; mov.f32 %fa10, 0.0; mov.f32 %fa11, 0.0;
    mov.f32 %fa12, 0.0; mov.f32 %fa13, 0.0; mov.f32 %fa14, 0.0; mov.f32 %fa15, 0.0;
    mov.f32 %fa16, 0.0; mov.f32 %fa17, 0.0; mov.f32 %fa18, 0.0; mov.f32 %fa19, 0.0;
    mov.f32 %fa20, 0.0; mov.f32 %fa21, 0.0; mov.f32 %fa22, 0.0; mov.f32 %fa23, 0.0;
    mov.f32 %fa24, 0.0; mov.f32 %fa25, 0.0; mov.f32 %fa26, 0.0; mov.f32 %fa27, 0.0;
    mov.f32 %fa28, 0.0; mov.f32 %fa29, 0.0; mov.f32 %fa30, 0.0; mov.f32 %fa31, 0.0;

    add.u32 %r25, %r38, %r1;               // kb = kb_start + warp, step +4
L_HCS1_KB:
    setp.ge.u32 %p1, %r25, %r39;
    @%p1 bra L_HCS1_RED;
    cvt.u64.u32 %rd10, %r25; shl.b64 %rd10, %rd10, 2; add.u64 %rd10, %rd6, %rd10;
    ld.global.nc.f32 %fws, [%rd10];
    shl.b32 %r28, %r25, 7;             // kb * 128
    cvt.u64.u32 %rd20, %r28;
    add.u64 %rd20, %rd5, %rd20; // &W[(n_base + (lane>>1))*K + kb*128 + (lane&1)*64]
    mov.u32 %rw0, 0; mov.u32 %rw1, 0; mov.u32 %rw2, 0; mov.u32 %rw3, 0;
    mov.u32 %rw4, 0; mov.u32 %rw5, 0; mov.u32 %rw6, 0; mov.u32 %rw7, 0;
    @%p9 ld.global.nc.v4.u32 {%rw0, %rw1, %rw2, %rw3}, [%rd20 +  0];
    @%p9 ld.global.nc.v4.u32 {%rw4, %rw5, %rw6, %rw7}, [%rd20 + 16];
    st.shared.v4.u32 [%rd_swl +  0], {%rw0, %rw1, %rw2, %rw3};
    st.shared.v4.u32 [%rd_swl + 16], {%rw4, %rw5, %rw6, %rw7};
    mov.u32 %rw0, 0; mov.u32 %rw1, 0; mov.u32 %rw2, 0; mov.u32 %rw3, 0;
    mov.u32 %rw4, 0; mov.u32 %rw5, 0; mov.u32 %rw6, 0; mov.u32 %rw7, 0;
    @%p9 ld.global.nc.v4.u32 {%rw0, %rw1, %rw2, %rw3}, [%rd20 + 32];
    @%p9 ld.global.nc.v4.u32 {%rw4, %rw5, %rw6, %rw7}, [%rd20 + 48];
    st.shared.v4.u32 [%rd_swl + 32], {%rw0, %rw1, %rw2, %rw3};
    st.shared.v4.u32 [%rd_swl + 48], {%rw4, %rw5, %rw6, %rw7};
    bar.warp.sync 0xffffffff;
    cvt.u64.u32 %rd24, %r25; shl.b64 %rd24, %rd24, 9; add.u64 %rd24, %rd7, %rd24;
    setp.le.u32 %p7, %r34, 8;  @%p7 bra L_HCS1_D_M1;
    setp.le.u32 %p7, %r34, 16; @%p7 bra L_HCS1_D_M2;
    setp.le.u32 %p7, %r34, 32; @%p7 bra L_HCS1_D_M4;
    mov.f32 %ft0, 0.0; mov.f32 %ft1, 0.0; mov.f32 %ft2, 0.0; mov.f32 %ft3, 0.0;
    mov.f32 %ft4, 0.0; mov.f32 %ft5, 0.0; mov.f32 %ft6, 0.0; mov.f32 %ft7, 0.0;
    mov.f32 %ft8, 0.0; mov.f32 %ft9, 0.0; mov.f32 %ft10, 0.0; mov.f32 %ft11, 0.0;
    mov.f32 %ft12, 0.0; mov.f32 %ft13, 0.0; mov.f32 %ft14, 0.0; mov.f32 %ft15, 0.0;
    mov.f32 %ft16, 0.0; mov.f32 %ft17, 0.0; mov.f32 %ft18, 0.0; mov.f32 %ft19, 0.0;
    mov.f32 %ft20, 0.0; mov.f32 %ft21, 0.0; mov.f32 %ft22, 0.0; mov.f32 %ft23, 0.0;
    mov.f32 %ft24, 0.0; mov.f32 %ft25, 0.0; mov.f32 %ft26, 0.0; mov.f32 %ft27, 0.0;
    mov.f32 %ft28, 0.0; mov.f32 %ft29, 0.0; mov.f32 %ft30, 0.0; mov.f32 %ft31, 0.0;
    mov.u64 %rd21, %rd_swr;
    mov.u64 %rd22, %rd24;
    mov.u32 %r29, 0;
L_HCS1_M8_SUB:
    ld.shared.u16 %he0, [%rd21 +    0]; ld.shared.u16 %he1, [%rd21 + 1152];
    ld.shared.u16 %he2, [%rd21 +    8]; ld.shared.u16 %he3, [%rd21 + 1160];
    cvt.rn.f16x2.e4m3x2 %ma0, %he0; cvt.rn.f16x2.e4m3x2 %ma1, %he1;
    cvt.rn.f16x2.e4m3x2 %ma2, %he2; cvt.rn.f16x2.e4m3x2 %ma3, %he3;
    mov.u64 %rd23, %rd22;
    ld.global.nc.v2.f32 {%fx0, %fx1}, [%rd23 +  0];
    ld.global.nc.v2.f32 {%fx2, %fx3}, [%rd23 + 32];
    cvt.rn.f16x2.f32 %mb0, %fx1, %fx0;
    cvt.rn.f16x2.f32 %mb1, %fx3, %fx2;
    selp.b32 %mb0, %mb0, 0, %pr0;
    selp.b32 %mb1, %mb1, 0, %pr0;
    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%ft0, %ft1, %ft2, %ft3}, {%ma0, %ma1, %ma2, %ma3}, {%mb0, %mb1}, {%ft0, %ft1, %ft2, %ft3};
    add.u64 %rd23, %rd23, %rd_x8;
    selp.u64 %rd25, %rd23, %rd22, %pr1;
    ld.global.nc.v2.f32 {%fx0, %fx1}, [%rd25 +  0];
    ld.global.nc.v2.f32 {%fx2, %fx3}, [%rd25 + 32];
    cvt.rn.f16x2.f32 %mb0, %fx1, %fx0;
    cvt.rn.f16x2.f32 %mb1, %fx3, %fx2;
    selp.b32 %mb0, %mb0, 0, %pr1;
    selp.b32 %mb1, %mb1, 0, %pr1;
    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%ft4, %ft5, %ft6, %ft7}, {%ma0, %ma1, %ma2, %ma3}, {%mb0, %mb1}, {%ft4, %ft5, %ft6, %ft7};
    add.u64 %rd23, %rd23, %rd_x8;
    selp.u64 %rd25, %rd23, %rd22, %pr2;
    ld.global.nc.v2.f32 {%fx0, %fx1}, [%rd25 +  0];
    ld.global.nc.v2.f32 {%fx2, %fx3}, [%rd25 + 32];
    cvt.rn.f16x2.f32 %mb0, %fx1, %fx0;
    cvt.rn.f16x2.f32 %mb1, %fx3, %fx2;
    selp.b32 %mb0, %mb0, 0, %pr2;
    selp.b32 %mb1, %mb1, 0, %pr2;
    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%ft8, %ft9, %ft10, %ft11}, {%ma0, %ma1, %ma2, %ma3}, {%mb0, %mb1}, {%ft8, %ft9, %ft10, %ft11};
    add.u64 %rd23, %rd23, %rd_x8;
    selp.u64 %rd25, %rd23, %rd22, %pr3;
    ld.global.nc.v2.f32 {%fx0, %fx1}, [%rd25 +  0];
    ld.global.nc.v2.f32 {%fx2, %fx3}, [%rd25 + 32];
    cvt.rn.f16x2.f32 %mb0, %fx1, %fx0;
    cvt.rn.f16x2.f32 %mb1, %fx3, %fx2;
    selp.b32 %mb0, %mb0, 0, %pr3;
    selp.b32 %mb1, %mb1, 0, %pr3;
    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%ft12, %ft13, %ft14, %ft15}, {%ma0, %ma1, %ma2, %ma3}, {%mb0, %mb1}, {%ft12, %ft13, %ft14, %ft15};
    add.u64 %rd23, %rd23, %rd_x8;
    selp.u64 %rd25, %rd23, %rd22, %pr4;
    ld.global.nc.v2.f32 {%fx0, %fx1}, [%rd25 +  0];
    ld.global.nc.v2.f32 {%fx2, %fx3}, [%rd25 + 32];
    cvt.rn.f16x2.f32 %mb0, %fx1, %fx0;
    cvt.rn.f16x2.f32 %mb1, %fx3, %fx2;
    selp.b32 %mb0, %mb0, 0, %pr4;
    selp.b32 %mb1, %mb1, 0, %pr4;
    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%ft16, %ft17, %ft18, %ft19}, {%ma0, %ma1, %ma2, %ma3}, {%mb0, %mb1}, {%ft16, %ft17, %ft18, %ft19};
    add.u64 %rd23, %rd23, %rd_x8;
    selp.u64 %rd25, %rd23, %rd22, %pr5;
    ld.global.nc.v2.f32 {%fx0, %fx1}, [%rd25 +  0];
    ld.global.nc.v2.f32 {%fx2, %fx3}, [%rd25 + 32];
    cvt.rn.f16x2.f32 %mb0, %fx1, %fx0;
    cvt.rn.f16x2.f32 %mb1, %fx3, %fx2;
    selp.b32 %mb0, %mb0, 0, %pr5;
    selp.b32 %mb1, %mb1, 0, %pr5;
    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%ft20, %ft21, %ft22, %ft23}, {%ma0, %ma1, %ma2, %ma3}, {%mb0, %mb1}, {%ft20, %ft21, %ft22, %ft23};
    add.u64 %rd23, %rd23, %rd_x8;
    selp.u64 %rd25, %rd23, %rd22, %pr6;
    ld.global.nc.v2.f32 {%fx0, %fx1}, [%rd25 +  0];
    ld.global.nc.v2.f32 {%fx2, %fx3}, [%rd25 + 32];
    cvt.rn.f16x2.f32 %mb0, %fx1, %fx0;
    cvt.rn.f16x2.f32 %mb1, %fx3, %fx2;
    selp.b32 %mb0, %mb0, 0, %pr6;
    selp.b32 %mb1, %mb1, 0, %pr6;
    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%ft24, %ft25, %ft26, %ft27}, {%ma0, %ma1, %ma2, %ma3}, {%mb0, %mb1}, {%ft24, %ft25, %ft26, %ft27};
    add.u64 %rd23, %rd23, %rd_x8;
    selp.u64 %rd25, %rd23, %rd22, %pr7;
    ld.global.nc.v2.f32 {%fx0, %fx1}, [%rd25 +  0];
    ld.global.nc.v2.f32 {%fx2, %fx3}, [%rd25 + 32];
    cvt.rn.f16x2.f32 %mb0, %fx1, %fx0;
    cvt.rn.f16x2.f32 %mb1, %fx3, %fx2;
    selp.b32 %mb0, %mb0, 0, %pr7;
    selp.b32 %mb1, %mb1, 0, %pr7;
    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%ft28, %ft29, %ft30, %ft31}, {%ma0, %ma1, %ma2, %ma3}, {%mb0, %mb1}, {%ft28, %ft29, %ft30, %ft31};
    add.u64 %rd21, %rd21, 16;
    add.u64 %rd22, %rd22, 64;
    add.u32 %r29, %r29, 1; setp.lt.u32 %p8, %r29, 8; @%p8 bra L_HCS1_M8_SUB;
    fma.rn.f32 %fa0, %ft0, %fws, %fa0; fma.rn.f32 %fa1, %ft1, %fws, %fa1; fma.rn.f32 %fa2, %ft2, %fws, %fa2; fma.rn.f32 %fa3, %ft3, %fws, %fa3;
    fma.rn.f32 %fa4, %ft4, %fws, %fa4; fma.rn.f32 %fa5, %ft5, %fws, %fa5; fma.rn.f32 %fa6, %ft6, %fws, %fa6; fma.rn.f32 %fa7, %ft7, %fws, %fa7;
    fma.rn.f32 %fa8, %ft8, %fws, %fa8; fma.rn.f32 %fa9, %ft9, %fws, %fa9; fma.rn.f32 %fa10, %ft10, %fws, %fa10; fma.rn.f32 %fa11, %ft11, %fws, %fa11;
    fma.rn.f32 %fa12, %ft12, %fws, %fa12; fma.rn.f32 %fa13, %ft13, %fws, %fa13; fma.rn.f32 %fa14, %ft14, %fws, %fa14; fma.rn.f32 %fa15, %ft15, %fws, %fa15;
    fma.rn.f32 %fa16, %ft16, %fws, %fa16; fma.rn.f32 %fa17, %ft17, %fws, %fa17; fma.rn.f32 %fa18, %ft18, %fws, %fa18; fma.rn.f32 %fa19, %ft19, %fws, %fa19;
    fma.rn.f32 %fa20, %ft20, %fws, %fa20; fma.rn.f32 %fa21, %ft21, %fws, %fa21; fma.rn.f32 %fa22, %ft22, %fws, %fa22; fma.rn.f32 %fa23, %ft23, %fws, %fa23;
    fma.rn.f32 %fa24, %ft24, %fws, %fa24; fma.rn.f32 %fa25, %ft25, %fws, %fa25; fma.rn.f32 %fa26, %ft26, %fws, %fa26; fma.rn.f32 %fa27, %ft27, %fws, %fa27;
    fma.rn.f32 %fa28, %ft28, %fws, %fa28; fma.rn.f32 %fa29, %ft29, %fws, %fa29; fma.rn.f32 %fa30, %ft30, %fws, %fa30; fma.rn.f32 %fa31, %ft31, %fws, %fa31;
    bra L_HCS1_D_DONE;
L_HCS1_D_M4:
    mov.f32 %ft0, 0.0; mov.f32 %ft1, 0.0; mov.f32 %ft2, 0.0; mov.f32 %ft3, 0.0;
    mov.f32 %ft4, 0.0; mov.f32 %ft5, 0.0; mov.f32 %ft6, 0.0; mov.f32 %ft7, 0.0;
    mov.f32 %ft8, 0.0; mov.f32 %ft9, 0.0; mov.f32 %ft10, 0.0; mov.f32 %ft11, 0.0;
    mov.f32 %ft12, 0.0; mov.f32 %ft13, 0.0; mov.f32 %ft14, 0.0; mov.f32 %ft15, 0.0;
    mov.u64 %rd21, %rd_swr;
    mov.u64 %rd22, %rd24;
    mov.u32 %r29, 0;
L_HCS1_M4_SUB:
    ld.shared.u16 %he0, [%rd21 +    0]; ld.shared.u16 %he1, [%rd21 + 1152];
    ld.shared.u16 %he2, [%rd21 +    8]; ld.shared.u16 %he3, [%rd21 + 1160];
    cvt.rn.f16x2.e4m3x2 %ma0, %he0; cvt.rn.f16x2.e4m3x2 %ma1, %he1;
    cvt.rn.f16x2.e4m3x2 %ma2, %he2; cvt.rn.f16x2.e4m3x2 %ma3, %he3;
    mov.u64 %rd23, %rd22;
    ld.global.nc.v2.f32 {%fx0, %fx1}, [%rd23 +  0];
    ld.global.nc.v2.f32 {%fx2, %fx3}, [%rd23 + 32];
    cvt.rn.f16x2.f32 %mb0, %fx1, %fx0;
    cvt.rn.f16x2.f32 %mb1, %fx3, %fx2;
    selp.b32 %mb0, %mb0, 0, %pr0;
    selp.b32 %mb1, %mb1, 0, %pr0;
    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%ft0, %ft1, %ft2, %ft3}, {%ma0, %ma1, %ma2, %ma3}, {%mb0, %mb1}, {%ft0, %ft1, %ft2, %ft3};
    add.u64 %rd23, %rd23, %rd_x8;
    selp.u64 %rd25, %rd23, %rd22, %pr1;
    ld.global.nc.v2.f32 {%fx0, %fx1}, [%rd25 +  0];
    ld.global.nc.v2.f32 {%fx2, %fx3}, [%rd25 + 32];
    cvt.rn.f16x2.f32 %mb0, %fx1, %fx0;
    cvt.rn.f16x2.f32 %mb1, %fx3, %fx2;
    selp.b32 %mb0, %mb0, 0, %pr1;
    selp.b32 %mb1, %mb1, 0, %pr1;
    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%ft4, %ft5, %ft6, %ft7}, {%ma0, %ma1, %ma2, %ma3}, {%mb0, %mb1}, {%ft4, %ft5, %ft6, %ft7};
    add.u64 %rd23, %rd23, %rd_x8;
    selp.u64 %rd25, %rd23, %rd22, %pr2;
    ld.global.nc.v2.f32 {%fx0, %fx1}, [%rd25 +  0];
    ld.global.nc.v2.f32 {%fx2, %fx3}, [%rd25 + 32];
    cvt.rn.f16x2.f32 %mb0, %fx1, %fx0;
    cvt.rn.f16x2.f32 %mb1, %fx3, %fx2;
    selp.b32 %mb0, %mb0, 0, %pr2;
    selp.b32 %mb1, %mb1, 0, %pr2;
    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%ft8, %ft9, %ft10, %ft11}, {%ma0, %ma1, %ma2, %ma3}, {%mb0, %mb1}, {%ft8, %ft9, %ft10, %ft11};
    add.u64 %rd23, %rd23, %rd_x8;
    selp.u64 %rd25, %rd23, %rd22, %pr3;
    ld.global.nc.v2.f32 {%fx0, %fx1}, [%rd25 +  0];
    ld.global.nc.v2.f32 {%fx2, %fx3}, [%rd25 + 32];
    cvt.rn.f16x2.f32 %mb0, %fx1, %fx0;
    cvt.rn.f16x2.f32 %mb1, %fx3, %fx2;
    selp.b32 %mb0, %mb0, 0, %pr3;
    selp.b32 %mb1, %mb1, 0, %pr3;
    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%ft12, %ft13, %ft14, %ft15}, {%ma0, %ma1, %ma2, %ma3}, {%mb0, %mb1}, {%ft12, %ft13, %ft14, %ft15};
    add.u64 %rd21, %rd21, 16;
    add.u64 %rd22, %rd22, 64;
    add.u32 %r29, %r29, 1; setp.lt.u32 %p8, %r29, 8; @%p8 bra L_HCS1_M4_SUB;
    fma.rn.f32 %fa0, %ft0, %fws, %fa0; fma.rn.f32 %fa1, %ft1, %fws, %fa1; fma.rn.f32 %fa2, %ft2, %fws, %fa2; fma.rn.f32 %fa3, %ft3, %fws, %fa3;
    fma.rn.f32 %fa4, %ft4, %fws, %fa4; fma.rn.f32 %fa5, %ft5, %fws, %fa5; fma.rn.f32 %fa6, %ft6, %fws, %fa6; fma.rn.f32 %fa7, %ft7, %fws, %fa7;
    fma.rn.f32 %fa8, %ft8, %fws, %fa8; fma.rn.f32 %fa9, %ft9, %fws, %fa9; fma.rn.f32 %fa10, %ft10, %fws, %fa10; fma.rn.f32 %fa11, %ft11, %fws, %fa11;
    fma.rn.f32 %fa12, %ft12, %fws, %fa12; fma.rn.f32 %fa13, %ft13, %fws, %fa13; fma.rn.f32 %fa14, %ft14, %fws, %fa14; fma.rn.f32 %fa15, %ft15, %fws, %fa15;
    bra L_HCS1_D_DONE;
L_HCS1_D_M2:
    mov.f32 %ft0, 0.0; mov.f32 %ft1, 0.0; mov.f32 %ft2, 0.0; mov.f32 %ft3, 0.0;
    mov.f32 %ft4, 0.0; mov.f32 %ft5, 0.0; mov.f32 %ft6, 0.0; mov.f32 %ft7, 0.0;
    mov.u64 %rd21, %rd_swr;
    mov.u64 %rd22, %rd24;
    mov.u32 %r29, 0;
L_HCS1_M2_SUB:
    ld.shared.u16 %he0, [%rd21 +    0]; ld.shared.u16 %he1, [%rd21 + 1152];
    ld.shared.u16 %he2, [%rd21 +    8]; ld.shared.u16 %he3, [%rd21 + 1160];
    cvt.rn.f16x2.e4m3x2 %ma0, %he0; cvt.rn.f16x2.e4m3x2 %ma1, %he1;
    cvt.rn.f16x2.e4m3x2 %ma2, %he2; cvt.rn.f16x2.e4m3x2 %ma3, %he3;
    mov.u64 %rd23, %rd22;
    ld.global.nc.v2.f32 {%fx0, %fx1}, [%rd23 +  0];
    ld.global.nc.v2.f32 {%fx2, %fx3}, [%rd23 + 32];
    cvt.rn.f16x2.f32 %mb0, %fx1, %fx0;
    cvt.rn.f16x2.f32 %mb1, %fx3, %fx2;
    selp.b32 %mb0, %mb0, 0, %pr0;
    selp.b32 %mb1, %mb1, 0, %pr0;
    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%ft0, %ft1, %ft2, %ft3}, {%ma0, %ma1, %ma2, %ma3}, {%mb0, %mb1}, {%ft0, %ft1, %ft2, %ft3};
    add.u64 %rd23, %rd23, %rd_x8;
    selp.u64 %rd25, %rd23, %rd22, %pr1;
    ld.global.nc.v2.f32 {%fx0, %fx1}, [%rd25 +  0];
    ld.global.nc.v2.f32 {%fx2, %fx3}, [%rd25 + 32];
    cvt.rn.f16x2.f32 %mb0, %fx1, %fx0;
    cvt.rn.f16x2.f32 %mb1, %fx3, %fx2;
    selp.b32 %mb0, %mb0, 0, %pr1;
    selp.b32 %mb1, %mb1, 0, %pr1;
    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%ft4, %ft5, %ft6, %ft7}, {%ma0, %ma1, %ma2, %ma3}, {%mb0, %mb1}, {%ft4, %ft5, %ft6, %ft7};
    add.u64 %rd21, %rd21, 16;
    add.u64 %rd22, %rd22, 64;
    add.u32 %r29, %r29, 1; setp.lt.u32 %p8, %r29, 8; @%p8 bra L_HCS1_M2_SUB;
    fma.rn.f32 %fa0, %ft0, %fws, %fa0; fma.rn.f32 %fa1, %ft1, %fws, %fa1; fma.rn.f32 %fa2, %ft2, %fws, %fa2; fma.rn.f32 %fa3, %ft3, %fws, %fa3;
    fma.rn.f32 %fa4, %ft4, %fws, %fa4; fma.rn.f32 %fa5, %ft5, %fws, %fa5; fma.rn.f32 %fa6, %ft6, %fws, %fa6; fma.rn.f32 %fa7, %ft7, %fws, %fa7;
    bra L_HCS1_D_DONE;
L_HCS1_D_M1:
    mov.f32 %ft0, 0.0; mov.f32 %ft1, 0.0; mov.f32 %ft2, 0.0; mov.f32 %ft3, 0.0;
    mov.u64 %rd21, %rd_swr;
    mov.u64 %rd22, %rd24;
    mov.u32 %r29, 0;
L_HCS1_M1_SUB:
    ld.shared.u16 %he0, [%rd21 +    0]; ld.shared.u16 %he1, [%rd21 + 1152];
    ld.shared.u16 %he2, [%rd21 +    8]; ld.shared.u16 %he3, [%rd21 + 1160];
    cvt.rn.f16x2.e4m3x2 %ma0, %he0; cvt.rn.f16x2.e4m3x2 %ma1, %he1;
    cvt.rn.f16x2.e4m3x2 %ma2, %he2; cvt.rn.f16x2.e4m3x2 %ma3, %he3;
    mov.u64 %rd23, %rd22;
    ld.global.nc.v2.f32 {%fx0, %fx1}, [%rd23 +  0];
    ld.global.nc.v2.f32 {%fx2, %fx3}, [%rd23 + 32];
    cvt.rn.f16x2.f32 %mb0, %fx1, %fx0;
    cvt.rn.f16x2.f32 %mb1, %fx3, %fx2;
    selp.b32 %mb0, %mb0, 0, %pr0;
    selp.b32 %mb1, %mb1, 0, %pr0;
    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%ft0, %ft1, %ft2, %ft3}, {%ma0, %ma1, %ma2, %ma3}, {%mb0, %mb1}, {%ft0, %ft1, %ft2, %ft3};
    add.u64 %rd21, %rd21, 16;
    add.u64 %rd22, %rd22, 64;
    add.u32 %r29, %r29, 1; setp.lt.u32 %p8, %r29, 8; @%p8 bra L_HCS1_M1_SUB;
    fma.rn.f32 %fa0, %ft0, %fws, %fa0; fma.rn.f32 %fa1, %ft1, %fws, %fa1; fma.rn.f32 %fa2, %ft2, %fws, %fa2; fma.rn.f32 %fa3, %ft3, %fws, %fa3;
L_HCS1_D_DONE:
    add.u32 %r25, %r25, 4;
    bra L_HCS1_KB;

L_HCS1_RED:
    bar.sync 0;
    shl.b32 %r26, %r1, 12; shl.b32 %r27, %r2, 4; add.u32 %r26, %r26, %r27;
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

    // Write partial[sk, tok, n] = p_part + ((sk * M + tok) * 256 + n) * 4
    mul.lo.u32 %r33, %r36, %r10;           // sk * M
    add.u32 %r30, %r5, %r3;                // n0
    shl.b32 %r32, %r4, 1;
    mov.u32 %r25, %r1;
L_HCS1_OUT:
    setp.ge.u32 %p2, %r25, %r35;
    @%p2 bra L_HCS1_EXIT;
    shl.b32 %r26, %r25, 9; add.u32 %r26, %r26, %r27;
    cvt.u64.u32 %rd10, %r26; add.u64 %rd10, %rd8, %rd10;
    ld.shared.v4.f32 {%fa0, %fa1, %fa2, %fa3}, [%rd10 +     0];
    ld.shared.v4.f32 {%fx0, %fx1, %fx2, %fx3}, [%rd10 +  4096];
    add.f32 %fa0, %fa0, %fx0; add.f32 %fa1, %fa1, %fx1; add.f32 %fa2, %fa2, %fx2; add.f32 %fa3, %fa3, %fx3;
    ld.shared.v4.f32 {%ft0, %ft1, %ft2, %ft3}, [%rd10 +  8192];
    ld.shared.v4.f32 {%fx4, %fx5, %fx6, %fx7}, [%rd10 + 12288];
    add.f32 %ft0, %ft0, %fx4; add.f32 %ft1, %ft1, %fx5; add.f32 %ft2, %ft2, %fx6; add.f32 %ft3, %ft3, %fx7;
    add.f32 %fa0, %fa0, %ft0; add.f32 %fa1, %fa1, %ft1; add.f32 %fa2, %fa2, %ft2; add.f32 %fa3, %fa3, %ft3;

    shl.b32 %r28, %r25, 3; add.u32 %r28, %r28, %r32;
    setp.lt.u32 %p3, %r28, %r34;
    @!%p3 bra L_HCS1_ON;
    add.u32 %r29, %r33, %r28; shl.b32 %r29, %r29, 8; add.u32 %r29, %r29, %r30;
    cvt.u64.u32 %rd11, %r29; shl.b64 %rd11, %rd11, 2; add.u64 %rd11, %rd4, %rd11;
    st.global.f32 [%rd11], %fa0; st.global.f32 [%rd11 + 32], %fa2;
    add.u32 %r28, %r28, 1;
    setp.lt.u32 %p4, %r28, %r34;
    @!%p4 bra L_HCS1_ON;
    st.global.f32 [%rd11 + 1024], %fa1; st.global.f32 [%rd11 + 1056], %fa3;
L_HCS1_ON:
    add.u32 %r25, %r25, 4;
    bra L_HCS1_OUT;

    // ---- Path B: ctaid.x == 16 -> hc.inject (BF16 [4, K], 4 warps = 4 rows, SK=8!) ----
L_HCS1_INJ:
    setp.eq.u64 %p0, %rd3, 0;
    @%p0 bra L_HCS1_EXIT;
    shl.b32 %r20, %r38, 7;                 // k_start = kb_start * 128
    shl.b32 %r21, %r39, 7;                 // k_end = kb_end * 128
    // Warp c = %r1 (0..3) computes row c of w_inj[4, K] across ALL tokens t = 0..M-1!
    // Each lane handles k = k_start + lane*4, step +128 -> fixed deterministic warp reduce!
    mul.wide.u32 %rd5, %r1, %r12; shl.b64 %rd5, %rd5, 1; add.u64 %rd5, %rd3, %rd5; // &w_inj[c, 0]
    add.u64 %rd15, %rd4, 524288;           // inj partials base (+512 KB)
    mul.lo.u32 %r33, %r36, %r10;           // sk * M

    mov.u32 %r22, 0;                       // tok = 0..M-1
L_HCS1_ITOK:
    setp.ge.u32 %p1, %r22, %r10;
    @%p1 bra L_HCS1_EXIT;
    mul.wide.u32 %rd7, %r22, %r12; shl.b64 %rd7, %rd7, 2; add.u64 %rd7, %rd0, %rd7;
    mov.f32 %fa0, 0.0;
    shl.b32 %r23, %r2, 2; add.u32 %r23, %r20, %r23; // k = k_start + lane*4
L_HCS1_IK:
    setp.ge.u32 %p2, %r23, %r21;
    @%p2 bra L_HCS1_IRED;
    cvt.u64.u32 %rd8, %r23;
    shl.b64 %rd9, %rd8, 1; add.u64 %rd9, %rd5, %rd9;
    ld.global.nc.v2.u32 {%rw0, %rw1}, [%rd9];
    shl.b64 %rd10, %rd8, 2; add.u64 %rd10, %rd7, %rd10;
    ld.global.nc.v4.f32 {%fx0, %fx1, %fx2, %fx3}, [%rd10];
    shl.b32 %r24, %rw0, 16; mov.b32 %fx4, %r24; fma.rn.f32 %fa0, %fx4, %fx0, %fa0;
    and.b32 %r24, %rw0, 0xFFFF0000; mov.b32 %fx5, %r24; fma.rn.f32 %fa0, %fx5, %fx1, %fa0;
    shl.b32 %r24, %rw1, 16; mov.b32 %fx6, %r24; fma.rn.f32 %fa0, %fx6, %fx2, %fa0;
    and.b32 %r24, %rw1, 0xFFFF0000; mov.b32 %fx7, %r24; fma.rn.f32 %fa0, %fx7, %fx3, %fa0;
    add.u32 %r23, %r23, 128;
    bra L_HCS1_IK;
L_HCS1_IRED:
    shfl.sync.bfly.b32 %fx0, %fa0, 16, 0x1f, 0xffffffff; add.f32 %fa0, %fa0, %fx0;
    shfl.sync.bfly.b32 %fx0, %fa0,  8, 0x1f, 0xffffffff; add.f32 %fa0, %fa0, %fx0;
    shfl.sync.bfly.b32 %fx0, %fa0,  4, 0x1f, 0xffffffff; add.f32 %fa0, %fa0, %fx0;
    shfl.sync.bfly.b32 %fx0, %fa0,  2, 0x1f, 0xffffffff; add.f32 %fa0, %fa0, %fx0;
    shfl.sync.bfly.b32 %fx0, %fa0,  1, 0x1f, 0xffffffff; add.f32 %fa0, %fa0, %fx0;
    setp.eq.u32 %p3, %r2, 0;
    @!%p3 bra L_HCS1_INXT;
    add.u32 %r24, %r33, %r22; shl.b32 %r24, %r24, 2; add.u32 %r24, %r24, %r1; // (sk*M + tok)*4 + c
    cvt.u64.u32 %rd11, %r24; shl.b64 %rd11, %rd11, 2; add.u64 %rd11, %rd15, %rd11;
    st.global.f32 [%rd11], %fa0;
L_HCS1_INXT:
    add.u32 %r22, %r22, 1;
    bra L_HCS1_ITOK;

L_HCS1_EXIT:
    ret;
}

// ============================================================================
// 3. q4_fp8_hmma_hc_down_inj_sk8_s2
//    Stage 2: Deterministic fixed-order SK=8 reduction + hc_post_down (silu + 2*sigmoid)!
//    Grid: (M, 1, 1), Block: (256, 1, 1). 0-ULP B=1 == B=64 BIT-EXACT!
// ============================================================================
.visible .entry q4_fp8_hmma_hc_down_inj_sk8_s2(
    .param .u64 p_part,
    .param .u64 p_down,
    .param .u64 p_inj,
    .param .u32 p_M,
    .param .f32 p_inv_hc
)
{
    .reg .pred %p<4>;
    .reg .u32  %r<12>;
    .reg .u64  %rd<10>;
    .reg .f32  %f<12>;

    ld.param.u64 %rd0, [p_part];
    ld.param.u64 %rd1, [p_down];
    ld.param.u64 %rd2, [p_inj];
    ld.param.u32 %r0,  [p_M];
    ld.param.f32 %f0,  [p_inv_hc];

    mov.u32 %r1, %ctaid.x;                 // tok 0..M-1
    mov.u32 %r2, %tid.x;                   // ch  0..255
    shl.b32 %r3, %r0, 8;                   // stride = M * 256 floats
    cvt.u64.u32 %rd3, %r3; shl.b64 %rd3, %rd3, 2; // byte stride between sk slices

    shl.b32 %r4, %r1, 8; add.u32 %r4, %r4, %r2;
    cvt.u64.u32 %rd4, %r4; shl.b64 %rd4, %rd4, 2;
    add.u64 %rd5, %rd0, %rd4;              // &part_down[0, tok, ch]

    ld.global.nc.f32 %f1, [%rd5]; add.u64 %rd5, %rd5, %rd3;
    ld.global.nc.f32 %f2, [%rd5]; add.u64 %rd5, %rd5, %rd3; add.f32 %f1, %f1, %f2;
    ld.global.nc.f32 %f3, [%rd5]; add.u64 %rd5, %rd5, %rd3;
    ld.global.nc.f32 %f4, [%rd5]; add.u64 %rd5, %rd5, %rd3; add.f32 %f3, %f3, %f4;
    add.f32 %f1, %f1, %f3;
    ld.global.nc.f32 %f5, [%rd5]; add.u64 %rd5, %rd5, %rd3;
    ld.global.nc.f32 %f6, [%rd5]; add.u64 %rd5, %rd5, %rd3; add.f32 %f5, %f5, %f6;
    ld.global.nc.f32 %f7, [%rd5]; add.u64 %rd5, %rd5, %rd3;
    ld.global.nc.f32 %f8, [%rd5];                           add.f32 %f7, %f7, %f8;
    add.f32 %f5, %f5, %f7;
    add.f32 %f1, %f1, %f5;

    // silu(val * inv_hc)
    mul.f32 %f1, %f1, %f0;
    mul.f32 %f2, %f1, 0fBFB8AA3B; ex2.approx.f32 %f3, %f2; add.f32 %f3, %f3, 1.0; rcp.approx.f32 %f4, %f3;
    mul.f32 %f1, %f1, %f4;
    add.u64 %rd6, %rd1, %rd4;
    st.global.f32 [%rd6], %f1;

    // Threads 0..3 reduce hc_inj if p_inj != 0!
    setp.eq.u64 %p0, %rd2, 0;
    @%p0 bra L_HCS2_EXIT;
    setp.ge.u32 %p1, %r2, 4;
    @%p1 bra L_HCS2_EXIT;

    shl.b32 %r5, %r0, 2; cvt.u64.u32 %rd3, %r5; shl.b64 %rd3, %rd3, 2; // M * 4 * 4 bytes
    shl.b32 %r6, %r1, 2; add.u32 %r6, %r6, %r2;
    cvt.u64.u32 %rd4, %r6; shl.b64 %rd4, %rd4, 2;
    add.u64 %rd5, %rd0, 524288; add.u64 %rd5, %rd5, %rd4;

    ld.global.nc.f32 %f1, [%rd5]; add.u64 %rd5, %rd5, %rd3;
    ld.global.nc.f32 %f2, [%rd5]; add.u64 %rd5, %rd5, %rd3; add.f32 %f1, %f1, %f2;
    ld.global.nc.f32 %f3, [%rd5]; add.u64 %rd5, %rd5, %rd3;
    ld.global.nc.f32 %f4, [%rd5]; add.u64 %rd5, %rd5, %rd3; add.f32 %f3, %f3, %f4;
    add.f32 %f1, %f1, %f3;
    ld.global.nc.f32 %f5, [%rd5]; add.u64 %rd5, %rd5, %rd3;
    ld.global.nc.f32 %f6, [%rd5]; add.u64 %rd5, %rd5, %rd3; add.f32 %f5, %f5, %f6;
    ld.global.nc.f32 %f7, [%rd5]; add.u64 %rd5, %rd5, %rd3;
    ld.global.nc.f32 %f8, [%rd5];                           add.f32 %f7, %f7, %f8;
    add.f32 %f5, %f5, %f7;
    add.f32 %f1, %f1, %f5;

    mul.f32 %f1, %f1, %f0;
    mul.f32 %f2, %f1, 0fBFB8AA3B; ex2.approx.f32 %f3, %f2; add.f32 %f3, %f3, 1.0; rcp.approx.f32 %f4, %f3;
    add.f32 %f4, %f4, %f4;                 // 2.0 * sigmoid
    add.u64 %rd6, %rd2, %rd4;
    st.global.f32 [%rd6], %f4;
L_HCS2_EXIT:
    ret;
}

// ============================================================================
// 4. q4_fp8_hmma_hc_up_gate_mix_bm64
//    Native SM89/Hopper/Blackwell HMMA Fused HC.Up + Sigmoid + Mean_c(g * xn)!
//    4 warps = 4 HC streams, 128 CTAs @ B=1..64, ZERO quant kernel, ZERO d_hc_up DRAM!
//    Grid: (H/16, ceil(M/64), 1), Block: (128, 1, 1). SMEM: 16 KB. 0-ULP!
// ============================================================================
.visible .entry q4_fp8_hmma_hc_up_gate_mix_bm64(
    .param .u64 p_d,
    .param .u64 p_w,
    .param .u64 p_s,
    .param .u64 p_xn,
    .param .u64 p_out,
    .param .u32 p_M,
    .param .u32 p_H
)
{
    .shared .align 16 .b8 s_buf[16384];

    .reg .pred %p<12>, %pr<8>;
    .reg .b16  %he<4>;
    .reg .b32  %ma<4>, %mb<2>;
    .reg .u32  %r<40>, %rw<8>;
    .reg .u64  %rd<28>, %rd_swl, %rd_swr, %rd_x8;
    .reg .f32  %fa<32>, %ft<32>, %fx<4>, %fws;

    ld.param.u64 %rd0, [p_d];
    ld.param.u64 %rd1, [p_w];
    ld.param.u64 %rd2, [p_s];
    ld.param.u64 %rd3, [p_xn];
    ld.param.u64 %rd4, [p_out];
    ld.param.u32 %r10, [p_M];
    ld.param.u32 %r11, [p_H];

    mov.u32 %r0, %tid.x;
    shr.u32 %r1, %r0, 5;                   // warp == HC stream c (0..3)
    and.b32 %r2, %r0, 31;
    shr.u32 %r3, %r2, 2;
    and.b32 %r4, %r2, 3;

    mov.u32 %r5, %ctaid.x; shl.b32 %r5, %r5, 4; // cta_h = ctaid.x * 16
    mov.u32 %r6, %ctaid.y; shl.b32 %r6, %r6, 6; // cta_m = ctaid.y * 64
    sub.u32 %r34, %r10, %r6; min.u32 %r34, %r34, 64;
    add.u32 %r30, %r5, %r3;                // cta_h + groupID
    shl.b32 %r32, %r4, 1;                  // col0

    add.u32 %r7, %r3,  0; setp.lt.u32 %pr0, %r7, %r34;
    add.u32 %r7, %r3,  8; setp.lt.u32 %pr1, %r7, %r34;
    add.u32 %r7, %r3, 16; setp.lt.u32 %pr2, %r7, %r34;
    add.u32 %r7, %r3, 24; setp.lt.u32 %pr3, %r7, %r34;
    add.u32 %r7, %r3, 32; setp.lt.u32 %pr4, %r7, %r34;
    add.u32 %r7, %r3, 40; setp.lt.u32 %pr5, %r7, %r34;
    add.u32 %r7, %r3, 48; setp.lt.u32 %pr6, %r7, %r34;
    add.u32 %r7, %r3, 56; setp.lt.u32 %pr7, %r7, %r34;

    // Warp c owns W rows [c*H + cta_h .. +15], K=256!
    shr.u32 %r7, %r2, 1;                   // 0..15
    and.b32 %r8, %r2, 1; shl.b32 %r8, %r8, 6;
    mul.lo.u32 %r9, %r1, %r11; add.u32 %r9, %r9, %r5; add.u32 %r9, %r9, %r7;
    setp.eq.u32 %p9, %r0, %r0;             // always true (H % 16 == 0)
    shl.b32 %r12, %r9, 8;                  // row * 256
    add.u32 %r12, %r12, %r8;
    cvt.u64.u32 %rd5, %r12; add.u64 %rd5, %rd1, %rd5;

    mov.u64 %rd8, s_buf;
    mul.lo.u32 %r16, %r1, 2304;
    mul.lo.u32 %r17, %r7, 144; add.u32 %r17, %r16, %r17; add.u32 %r17, %r17, %r8;
    cvt.u64.u32 %rd9, %r17; add.u64 %rd_swl, %rd8, %rd9;
    mul.lo.u32 %r18, %r3, 144; add.u32 %r18, %r16, %r18; shl.b32 %r19, %r4, 1; add.u32 %r18, %r18, %r19;
    cvt.u64.u32 %rd9, %r18; add.u64 %rd_swr, %rd8, %rd9;

    // d_d base: &d[(cta_m + min(groupID, r_lim-1))*256 + tid_in_group*2] (always in-bounds!)
    sub.u32 %r20, %r34, 1; min.u32 %r20, %r3, %r20; add.u32 %r20, %r6, %r20;
    shl.b32 %r20, %r20, 8; add.u32 %r20, %r20, %r32;
    cvt.u64.u32 %rd7, %r20; shl.b64 %rd7, %rd7, 2; add.u64 %rd7, %rd0, %rd7;
    mov.u64 %rd_x8, 8192;                  // 8 * 256 * 4 bytes

    // Scale base for stream c = warp: rb = (warp*H + cta_h) >> 7, bk = 2
    mul.lo.u32 %r13, %r1, %r11; add.u32 %r13, %r13, %r5; shr.u32 %r13, %r13, 7;
    shl.b32 %r13, %r13, 1; cvt.u64.u32 %rd6, %r13; shl.b64 %rd6, %rd6, 2; add.u64 %rd6, %rd2, %rd6;

    mov.f32 %fa0, 0.0; mov.f32 %fa1, 0.0; mov.f32 %fa2, 0.0; mov.f32 %fa3, 0.0;
    mov.f32 %fa4, 0.0; mov.f32 %fa5, 0.0; mov.f32 %fa6, 0.0; mov.f32 %fa7, 0.0;
    mov.f32 %fa8, 0.0; mov.f32 %fa9, 0.0; mov.f32 %fa10, 0.0; mov.f32 %fa11, 0.0;
    mov.f32 %fa12, 0.0; mov.f32 %fa13, 0.0; mov.f32 %fa14, 0.0; mov.f32 %fa15, 0.0;
    mov.f32 %fa16, 0.0; mov.f32 %fa17, 0.0; mov.f32 %fa18, 0.0; mov.f32 %fa19, 0.0;
    mov.f32 %fa20, 0.0; mov.f32 %fa21, 0.0; mov.f32 %fa22, 0.0; mov.f32 %fa23, 0.0;
    mov.f32 %fa24, 0.0; mov.f32 %fa25, 0.0; mov.f32 %fa26, 0.0; mov.f32 %fa27, 0.0;
    mov.f32 %fa28, 0.0; mov.f32 %fa29, 0.0; mov.f32 %fa30, 0.0; mov.f32 %fa31, 0.0;

    mov.u32 %r25, 0;                       // kb = 0, 1
L_HHU_KB:
    cvt.u64.u32 %rd10, %r25; shl.b64 %rd10, %rd10, 2; add.u64 %rd10, %rd6, %rd10;
    ld.global.nc.f32 %fws, [%rd10];
    shl.b32 %r28, %r25, 7;             // kb * 128
    cvt.u64.u32 %rd20, %r28;
    add.u64 %rd20, %rd5, %rd20; // &W[(n_base + (lane>>1))*K + kb*128 + (lane&1)*64]
    mov.u32 %rw0, 0; mov.u32 %rw1, 0; mov.u32 %rw2, 0; mov.u32 %rw3, 0;
    mov.u32 %rw4, 0; mov.u32 %rw5, 0; mov.u32 %rw6, 0; mov.u32 %rw7, 0;
    @%p9 ld.global.nc.v4.u32 {%rw0, %rw1, %rw2, %rw3}, [%rd20 +  0];
    @%p9 ld.global.nc.v4.u32 {%rw4, %rw5, %rw6, %rw7}, [%rd20 + 16];
    st.shared.v4.u32 [%rd_swl +  0], {%rw0, %rw1, %rw2, %rw3};
    st.shared.v4.u32 [%rd_swl + 16], {%rw4, %rw5, %rw6, %rw7};
    mov.u32 %rw0, 0; mov.u32 %rw1, 0; mov.u32 %rw2, 0; mov.u32 %rw3, 0;
    mov.u32 %rw4, 0; mov.u32 %rw5, 0; mov.u32 %rw6, 0; mov.u32 %rw7, 0;
    @%p9 ld.global.nc.v4.u32 {%rw0, %rw1, %rw2, %rw3}, [%rd20 + 32];
    @%p9 ld.global.nc.v4.u32 {%rw4, %rw5, %rw6, %rw7}, [%rd20 + 48];
    st.shared.v4.u32 [%rd_swl + 32], {%rw0, %rw1, %rw2, %rw3};
    st.shared.v4.u32 [%rd_swl + 48], {%rw4, %rw5, %rw6, %rw7};
    bar.warp.sync 0xffffffff;
    cvt.u64.u32 %rd24, %r25; shl.b64 %rd24, %rd24, 9; add.u64 %rd24, %rd7, %rd24;
    setp.le.u32 %p7, %r34, 8;  @%p7 bra L_HHU_D_M1;
    setp.le.u32 %p7, %r34, 16; @%p7 bra L_HHU_D_M2;
    setp.le.u32 %p7, %r34, 32; @%p7 bra L_HHU_D_M4;
    mov.f32 %ft0, 0.0; mov.f32 %ft1, 0.0; mov.f32 %ft2, 0.0; mov.f32 %ft3, 0.0;
    mov.f32 %ft4, 0.0; mov.f32 %ft5, 0.0; mov.f32 %ft6, 0.0; mov.f32 %ft7, 0.0;
    mov.f32 %ft8, 0.0; mov.f32 %ft9, 0.0; mov.f32 %ft10, 0.0; mov.f32 %ft11, 0.0;
    mov.f32 %ft12, 0.0; mov.f32 %ft13, 0.0; mov.f32 %ft14, 0.0; mov.f32 %ft15, 0.0;
    mov.f32 %ft16, 0.0; mov.f32 %ft17, 0.0; mov.f32 %ft18, 0.0; mov.f32 %ft19, 0.0;
    mov.f32 %ft20, 0.0; mov.f32 %ft21, 0.0; mov.f32 %ft22, 0.0; mov.f32 %ft23, 0.0;
    mov.f32 %ft24, 0.0; mov.f32 %ft25, 0.0; mov.f32 %ft26, 0.0; mov.f32 %ft27, 0.0;
    mov.f32 %ft28, 0.0; mov.f32 %ft29, 0.0; mov.f32 %ft30, 0.0; mov.f32 %ft31, 0.0;
    mov.u64 %rd21, %rd_swr;
    mov.u64 %rd22, %rd24;
    mov.u32 %r29, 0;
L_HHU_M8_SUB:
    ld.shared.u16 %he0, [%rd21 +    0]; ld.shared.u16 %he1, [%rd21 + 1152];
    ld.shared.u16 %he2, [%rd21 +    8]; ld.shared.u16 %he3, [%rd21 + 1160];
    cvt.rn.f16x2.e4m3x2 %ma0, %he0; cvt.rn.f16x2.e4m3x2 %ma1, %he1;
    cvt.rn.f16x2.e4m3x2 %ma2, %he2; cvt.rn.f16x2.e4m3x2 %ma3, %he3;
    mov.u64 %rd23, %rd22;
    ld.global.nc.v2.f32 {%fx0, %fx1}, [%rd23 +  0];
    ld.global.nc.v2.f32 {%fx2, %fx3}, [%rd23 + 32];
    cvt.rn.f16x2.f32 %mb0, %fx1, %fx0;
    cvt.rn.f16x2.f32 %mb1, %fx3, %fx2;
    selp.b32 %mb0, %mb0, 0, %pr0;
    selp.b32 %mb1, %mb1, 0, %pr0;
    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%ft0, %ft1, %ft2, %ft3}, {%ma0, %ma1, %ma2, %ma3}, {%mb0, %mb1}, {%ft0, %ft1, %ft2, %ft3};
    add.u64 %rd23, %rd23, %rd_x8;
    selp.u64 %rd25, %rd23, %rd22, %pr1;
    ld.global.nc.v2.f32 {%fx0, %fx1}, [%rd25 +  0];
    ld.global.nc.v2.f32 {%fx2, %fx3}, [%rd25 + 32];
    cvt.rn.f16x2.f32 %mb0, %fx1, %fx0;
    cvt.rn.f16x2.f32 %mb1, %fx3, %fx2;
    selp.b32 %mb0, %mb0, 0, %pr1;
    selp.b32 %mb1, %mb1, 0, %pr1;
    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%ft4, %ft5, %ft6, %ft7}, {%ma0, %ma1, %ma2, %ma3}, {%mb0, %mb1}, {%ft4, %ft5, %ft6, %ft7};
    add.u64 %rd23, %rd23, %rd_x8;
    selp.u64 %rd25, %rd23, %rd22, %pr2;
    ld.global.nc.v2.f32 {%fx0, %fx1}, [%rd25 +  0];
    ld.global.nc.v2.f32 {%fx2, %fx3}, [%rd25 + 32];
    cvt.rn.f16x2.f32 %mb0, %fx1, %fx0;
    cvt.rn.f16x2.f32 %mb1, %fx3, %fx2;
    selp.b32 %mb0, %mb0, 0, %pr2;
    selp.b32 %mb1, %mb1, 0, %pr2;
    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%ft8, %ft9, %ft10, %ft11}, {%ma0, %ma1, %ma2, %ma3}, {%mb0, %mb1}, {%ft8, %ft9, %ft10, %ft11};
    add.u64 %rd23, %rd23, %rd_x8;
    selp.u64 %rd25, %rd23, %rd22, %pr3;
    ld.global.nc.v2.f32 {%fx0, %fx1}, [%rd25 +  0];
    ld.global.nc.v2.f32 {%fx2, %fx3}, [%rd25 + 32];
    cvt.rn.f16x2.f32 %mb0, %fx1, %fx0;
    cvt.rn.f16x2.f32 %mb1, %fx3, %fx2;
    selp.b32 %mb0, %mb0, 0, %pr3;
    selp.b32 %mb1, %mb1, 0, %pr3;
    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%ft12, %ft13, %ft14, %ft15}, {%ma0, %ma1, %ma2, %ma3}, {%mb0, %mb1}, {%ft12, %ft13, %ft14, %ft15};
    add.u64 %rd23, %rd23, %rd_x8;
    selp.u64 %rd25, %rd23, %rd22, %pr4;
    ld.global.nc.v2.f32 {%fx0, %fx1}, [%rd25 +  0];
    ld.global.nc.v2.f32 {%fx2, %fx3}, [%rd25 + 32];
    cvt.rn.f16x2.f32 %mb0, %fx1, %fx0;
    cvt.rn.f16x2.f32 %mb1, %fx3, %fx2;
    selp.b32 %mb0, %mb0, 0, %pr4;
    selp.b32 %mb1, %mb1, 0, %pr4;
    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%ft16, %ft17, %ft18, %ft19}, {%ma0, %ma1, %ma2, %ma3}, {%mb0, %mb1}, {%ft16, %ft17, %ft18, %ft19};
    add.u64 %rd23, %rd23, %rd_x8;
    selp.u64 %rd25, %rd23, %rd22, %pr5;
    ld.global.nc.v2.f32 {%fx0, %fx1}, [%rd25 +  0];
    ld.global.nc.v2.f32 {%fx2, %fx3}, [%rd25 + 32];
    cvt.rn.f16x2.f32 %mb0, %fx1, %fx0;
    cvt.rn.f16x2.f32 %mb1, %fx3, %fx2;
    selp.b32 %mb0, %mb0, 0, %pr5;
    selp.b32 %mb1, %mb1, 0, %pr5;
    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%ft20, %ft21, %ft22, %ft23}, {%ma0, %ma1, %ma2, %ma3}, {%mb0, %mb1}, {%ft20, %ft21, %ft22, %ft23};
    add.u64 %rd23, %rd23, %rd_x8;
    selp.u64 %rd25, %rd23, %rd22, %pr6;
    ld.global.nc.v2.f32 {%fx0, %fx1}, [%rd25 +  0];
    ld.global.nc.v2.f32 {%fx2, %fx3}, [%rd25 + 32];
    cvt.rn.f16x2.f32 %mb0, %fx1, %fx0;
    cvt.rn.f16x2.f32 %mb1, %fx3, %fx2;
    selp.b32 %mb0, %mb0, 0, %pr6;
    selp.b32 %mb1, %mb1, 0, %pr6;
    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%ft24, %ft25, %ft26, %ft27}, {%ma0, %ma1, %ma2, %ma3}, {%mb0, %mb1}, {%ft24, %ft25, %ft26, %ft27};
    add.u64 %rd23, %rd23, %rd_x8;
    selp.u64 %rd25, %rd23, %rd22, %pr7;
    ld.global.nc.v2.f32 {%fx0, %fx1}, [%rd25 +  0];
    ld.global.nc.v2.f32 {%fx2, %fx3}, [%rd25 + 32];
    cvt.rn.f16x2.f32 %mb0, %fx1, %fx0;
    cvt.rn.f16x2.f32 %mb1, %fx3, %fx2;
    selp.b32 %mb0, %mb0, 0, %pr7;
    selp.b32 %mb1, %mb1, 0, %pr7;
    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%ft28, %ft29, %ft30, %ft31}, {%ma0, %ma1, %ma2, %ma3}, {%mb0, %mb1}, {%ft28, %ft29, %ft30, %ft31};
    add.u64 %rd21, %rd21, 16;
    add.u64 %rd22, %rd22, 64;
    add.u32 %r29, %r29, 1; setp.lt.u32 %p8, %r29, 8; @%p8 bra L_HHU_M8_SUB;
    fma.rn.f32 %fa0, %ft0, %fws, %fa0; fma.rn.f32 %fa1, %ft1, %fws, %fa1; fma.rn.f32 %fa2, %ft2, %fws, %fa2; fma.rn.f32 %fa3, %ft3, %fws, %fa3;
    fma.rn.f32 %fa4, %ft4, %fws, %fa4; fma.rn.f32 %fa5, %ft5, %fws, %fa5; fma.rn.f32 %fa6, %ft6, %fws, %fa6; fma.rn.f32 %fa7, %ft7, %fws, %fa7;
    fma.rn.f32 %fa8, %ft8, %fws, %fa8; fma.rn.f32 %fa9, %ft9, %fws, %fa9; fma.rn.f32 %fa10, %ft10, %fws, %fa10; fma.rn.f32 %fa11, %ft11, %fws, %fa11;
    fma.rn.f32 %fa12, %ft12, %fws, %fa12; fma.rn.f32 %fa13, %ft13, %fws, %fa13; fma.rn.f32 %fa14, %ft14, %fws, %fa14; fma.rn.f32 %fa15, %ft15, %fws, %fa15;
    fma.rn.f32 %fa16, %ft16, %fws, %fa16; fma.rn.f32 %fa17, %ft17, %fws, %fa17; fma.rn.f32 %fa18, %ft18, %fws, %fa18; fma.rn.f32 %fa19, %ft19, %fws, %fa19;
    fma.rn.f32 %fa20, %ft20, %fws, %fa20; fma.rn.f32 %fa21, %ft21, %fws, %fa21; fma.rn.f32 %fa22, %ft22, %fws, %fa22; fma.rn.f32 %fa23, %ft23, %fws, %fa23;
    fma.rn.f32 %fa24, %ft24, %fws, %fa24; fma.rn.f32 %fa25, %ft25, %fws, %fa25; fma.rn.f32 %fa26, %ft26, %fws, %fa26; fma.rn.f32 %fa27, %ft27, %fws, %fa27;
    fma.rn.f32 %fa28, %ft28, %fws, %fa28; fma.rn.f32 %fa29, %ft29, %fws, %fa29; fma.rn.f32 %fa30, %ft30, %fws, %fa30; fma.rn.f32 %fa31, %ft31, %fws, %fa31;
    bra L_HHU_D_DONE;
L_HHU_D_M4:
    mov.f32 %ft0, 0.0; mov.f32 %ft1, 0.0; mov.f32 %ft2, 0.0; mov.f32 %ft3, 0.0;
    mov.f32 %ft4, 0.0; mov.f32 %ft5, 0.0; mov.f32 %ft6, 0.0; mov.f32 %ft7, 0.0;
    mov.f32 %ft8, 0.0; mov.f32 %ft9, 0.0; mov.f32 %ft10, 0.0; mov.f32 %ft11, 0.0;
    mov.f32 %ft12, 0.0; mov.f32 %ft13, 0.0; mov.f32 %ft14, 0.0; mov.f32 %ft15, 0.0;
    mov.u64 %rd21, %rd_swr;
    mov.u64 %rd22, %rd24;
    mov.u32 %r29, 0;
L_HHU_M4_SUB:
    ld.shared.u16 %he0, [%rd21 +    0]; ld.shared.u16 %he1, [%rd21 + 1152];
    ld.shared.u16 %he2, [%rd21 +    8]; ld.shared.u16 %he3, [%rd21 + 1160];
    cvt.rn.f16x2.e4m3x2 %ma0, %he0; cvt.rn.f16x2.e4m3x2 %ma1, %he1;
    cvt.rn.f16x2.e4m3x2 %ma2, %he2; cvt.rn.f16x2.e4m3x2 %ma3, %he3;
    mov.u64 %rd23, %rd22;
    ld.global.nc.v2.f32 {%fx0, %fx1}, [%rd23 +  0];
    ld.global.nc.v2.f32 {%fx2, %fx3}, [%rd23 + 32];
    cvt.rn.f16x2.f32 %mb0, %fx1, %fx0;
    cvt.rn.f16x2.f32 %mb1, %fx3, %fx2;
    selp.b32 %mb0, %mb0, 0, %pr0;
    selp.b32 %mb1, %mb1, 0, %pr0;
    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%ft0, %ft1, %ft2, %ft3}, {%ma0, %ma1, %ma2, %ma3}, {%mb0, %mb1}, {%ft0, %ft1, %ft2, %ft3};
    add.u64 %rd23, %rd23, %rd_x8;
    selp.u64 %rd25, %rd23, %rd22, %pr1;
    ld.global.nc.v2.f32 {%fx0, %fx1}, [%rd25 +  0];
    ld.global.nc.v2.f32 {%fx2, %fx3}, [%rd25 + 32];
    cvt.rn.f16x2.f32 %mb0, %fx1, %fx0;
    cvt.rn.f16x2.f32 %mb1, %fx3, %fx2;
    selp.b32 %mb0, %mb0, 0, %pr1;
    selp.b32 %mb1, %mb1, 0, %pr1;
    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%ft4, %ft5, %ft6, %ft7}, {%ma0, %ma1, %ma2, %ma3}, {%mb0, %mb1}, {%ft4, %ft5, %ft6, %ft7};
    add.u64 %rd23, %rd23, %rd_x8;
    selp.u64 %rd25, %rd23, %rd22, %pr2;
    ld.global.nc.v2.f32 {%fx0, %fx1}, [%rd25 +  0];
    ld.global.nc.v2.f32 {%fx2, %fx3}, [%rd25 + 32];
    cvt.rn.f16x2.f32 %mb0, %fx1, %fx0;
    cvt.rn.f16x2.f32 %mb1, %fx3, %fx2;
    selp.b32 %mb0, %mb0, 0, %pr2;
    selp.b32 %mb1, %mb1, 0, %pr2;
    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%ft8, %ft9, %ft10, %ft11}, {%ma0, %ma1, %ma2, %ma3}, {%mb0, %mb1}, {%ft8, %ft9, %ft10, %ft11};
    add.u64 %rd23, %rd23, %rd_x8;
    selp.u64 %rd25, %rd23, %rd22, %pr3;
    ld.global.nc.v2.f32 {%fx0, %fx1}, [%rd25 +  0];
    ld.global.nc.v2.f32 {%fx2, %fx3}, [%rd25 + 32];
    cvt.rn.f16x2.f32 %mb0, %fx1, %fx0;
    cvt.rn.f16x2.f32 %mb1, %fx3, %fx2;
    selp.b32 %mb0, %mb0, 0, %pr3;
    selp.b32 %mb1, %mb1, 0, %pr3;
    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%ft12, %ft13, %ft14, %ft15}, {%ma0, %ma1, %ma2, %ma3}, {%mb0, %mb1}, {%ft12, %ft13, %ft14, %ft15};
    add.u64 %rd21, %rd21, 16;
    add.u64 %rd22, %rd22, 64;
    add.u32 %r29, %r29, 1; setp.lt.u32 %p8, %r29, 8; @%p8 bra L_HHU_M4_SUB;
    fma.rn.f32 %fa0, %ft0, %fws, %fa0; fma.rn.f32 %fa1, %ft1, %fws, %fa1; fma.rn.f32 %fa2, %ft2, %fws, %fa2; fma.rn.f32 %fa3, %ft3, %fws, %fa3;
    fma.rn.f32 %fa4, %ft4, %fws, %fa4; fma.rn.f32 %fa5, %ft5, %fws, %fa5; fma.rn.f32 %fa6, %ft6, %fws, %fa6; fma.rn.f32 %fa7, %ft7, %fws, %fa7;
    fma.rn.f32 %fa8, %ft8, %fws, %fa8; fma.rn.f32 %fa9, %ft9, %fws, %fa9; fma.rn.f32 %fa10, %ft10, %fws, %fa10; fma.rn.f32 %fa11, %ft11, %fws, %fa11;
    fma.rn.f32 %fa12, %ft12, %fws, %fa12; fma.rn.f32 %fa13, %ft13, %fws, %fa13; fma.rn.f32 %fa14, %ft14, %fws, %fa14; fma.rn.f32 %fa15, %ft15, %fws, %fa15;
    bra L_HHU_D_DONE;
L_HHU_D_M2:
    mov.f32 %ft0, 0.0; mov.f32 %ft1, 0.0; mov.f32 %ft2, 0.0; mov.f32 %ft3, 0.0;
    mov.f32 %ft4, 0.0; mov.f32 %ft5, 0.0; mov.f32 %ft6, 0.0; mov.f32 %ft7, 0.0;
    mov.u64 %rd21, %rd_swr;
    mov.u64 %rd22, %rd24;
    mov.u32 %r29, 0;
L_HHU_M2_SUB:
    ld.shared.u16 %he0, [%rd21 +    0]; ld.shared.u16 %he1, [%rd21 + 1152];
    ld.shared.u16 %he2, [%rd21 +    8]; ld.shared.u16 %he3, [%rd21 + 1160];
    cvt.rn.f16x2.e4m3x2 %ma0, %he0; cvt.rn.f16x2.e4m3x2 %ma1, %he1;
    cvt.rn.f16x2.e4m3x2 %ma2, %he2; cvt.rn.f16x2.e4m3x2 %ma3, %he3;
    mov.u64 %rd23, %rd22;
    ld.global.nc.v2.f32 {%fx0, %fx1}, [%rd23 +  0];
    ld.global.nc.v2.f32 {%fx2, %fx3}, [%rd23 + 32];
    cvt.rn.f16x2.f32 %mb0, %fx1, %fx0;
    cvt.rn.f16x2.f32 %mb1, %fx3, %fx2;
    selp.b32 %mb0, %mb0, 0, %pr0;
    selp.b32 %mb1, %mb1, 0, %pr0;
    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%ft0, %ft1, %ft2, %ft3}, {%ma0, %ma1, %ma2, %ma3}, {%mb0, %mb1}, {%ft0, %ft1, %ft2, %ft3};
    add.u64 %rd23, %rd23, %rd_x8;
    selp.u64 %rd25, %rd23, %rd22, %pr1;
    ld.global.nc.v2.f32 {%fx0, %fx1}, [%rd25 +  0];
    ld.global.nc.v2.f32 {%fx2, %fx3}, [%rd25 + 32];
    cvt.rn.f16x2.f32 %mb0, %fx1, %fx0;
    cvt.rn.f16x2.f32 %mb1, %fx3, %fx2;
    selp.b32 %mb0, %mb0, 0, %pr1;
    selp.b32 %mb1, %mb1, 0, %pr1;
    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%ft4, %ft5, %ft6, %ft7}, {%ma0, %ma1, %ma2, %ma3}, {%mb0, %mb1}, {%ft4, %ft5, %ft6, %ft7};
    add.u64 %rd21, %rd21, 16;
    add.u64 %rd22, %rd22, 64;
    add.u32 %r29, %r29, 1; setp.lt.u32 %p8, %r29, 8; @%p8 bra L_HHU_M2_SUB;
    fma.rn.f32 %fa0, %ft0, %fws, %fa0; fma.rn.f32 %fa1, %ft1, %fws, %fa1; fma.rn.f32 %fa2, %ft2, %fws, %fa2; fma.rn.f32 %fa3, %ft3, %fws, %fa3;
    fma.rn.f32 %fa4, %ft4, %fws, %fa4; fma.rn.f32 %fa5, %ft5, %fws, %fa5; fma.rn.f32 %fa6, %ft6, %fws, %fa6; fma.rn.f32 %fa7, %ft7, %fws, %fa7;
    bra L_HHU_D_DONE;
L_HHU_D_M1:
    mov.f32 %ft0, 0.0; mov.f32 %ft1, 0.0; mov.f32 %ft2, 0.0; mov.f32 %ft3, 0.0;
    mov.u64 %rd21, %rd_swr;
    mov.u64 %rd22, %rd24;
    mov.u32 %r29, 0;
L_HHU_M1_SUB:
    ld.shared.u16 %he0, [%rd21 +    0]; ld.shared.u16 %he1, [%rd21 + 1152];
    ld.shared.u16 %he2, [%rd21 +    8]; ld.shared.u16 %he3, [%rd21 + 1160];
    cvt.rn.f16x2.e4m3x2 %ma0, %he0; cvt.rn.f16x2.e4m3x2 %ma1, %he1;
    cvt.rn.f16x2.e4m3x2 %ma2, %he2; cvt.rn.f16x2.e4m3x2 %ma3, %he3;
    mov.u64 %rd23, %rd22;
    ld.global.nc.v2.f32 {%fx0, %fx1}, [%rd23 +  0];
    ld.global.nc.v2.f32 {%fx2, %fx3}, [%rd23 + 32];
    cvt.rn.f16x2.f32 %mb0, %fx1, %fx0;
    cvt.rn.f16x2.f32 %mb1, %fx3, %fx2;
    selp.b32 %mb0, %mb0, 0, %pr0;
    selp.b32 %mb1, %mb1, 0, %pr0;
    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%ft0, %ft1, %ft2, %ft3}, {%ma0, %ma1, %ma2, %ma3}, {%mb0, %mb1}, {%ft0, %ft1, %ft2, %ft3};
    add.u64 %rd21, %rd21, 16;
    add.u64 %rd22, %rd22, 64;
    add.u32 %r29, %r29, 1; setp.lt.u32 %p8, %r29, 8; @%p8 bra L_HHU_M1_SUB;
    fma.rn.f32 %fa0, %ft0, %fws, %fa0; fma.rn.f32 %fa1, %ft1, %fws, %fa1; fma.rn.f32 %fa2, %ft2, %fws, %fa2; fma.rn.f32 %fa3, %ft3, %fws, %fa3;
L_HHU_D_DONE:
    add.u32 %r25, %r25, 1;
    setp.lt.u32 %p1, %r25, 2;
    @%p1 bra L_HHU_KB;

    bar.sync 0;                            // finish all s_w reads before reusing s_buf as s_red[4][64][16]!
    shl.b32 %r33, %r1, 12; shl.b32 %r31, %r3, 2; add.u32 %r33, %r33, %r31;
    add.u32 %r25, %r32, 0;
    add.u32 %r26, %r25, 1;
    setp.lt.u32 %p4, %r25, %r34;
    @!%p4 bra L_HHU_SIG_DONE;
    add.u32 %r27, %r6, %r25; shl.b32 %r27, %r27, 2; add.u32 %r27, %r27, %r1;
    mul.wide.u32 %rd15, %r27, %r11; cvt.u64.u32 %rd17, %r30; add.u64 %rd15, %rd15, %rd17;
    shl.b64 %rd15, %rd15, 2; add.u64 %rd15, %rd3, %rd15;
    ld.global.nc.f32 %fx0, [%rd15]; ld.global.nc.f32 %fx1, [%rd15 + 32];
    mul.f32 %fx2, %fa0, 0fBFB8AA3B; ex2.approx.f32 %fx2, %fx2; add.f32 %fx2, %fx2, 1.0; rcp.approx.f32 %fx2, %fx2; mul.f32 %fx2, %fx2, %fx0;
    mul.f32 %fx3, %fa2, 0fBFB8AA3B; ex2.approx.f32 %fx3, %fx3; add.f32 %fx3, %fx3, 1.0; rcp.approx.f32 %fx3, %fx3; mul.f32 %fx3, %fx3, %fx1;
    shl.b32 %r28, %r25, 6; add.u32 %r28, %r28, %r33; cvt.u64.u32 %rd16, %r28; add.u64 %rd16, %rd8, %rd16;
    st.shared.f32 [%rd16], %fx2; st.shared.f32 [%rd16 + 32], %fx3;

    setp.lt.u32 %p5, %r26, %r34;
    @!%p5 bra L_HHU_SIG_DONE;
    add.u32 %r27, %r6, %r26; shl.b32 %r27, %r27, 2; add.u32 %r27, %r27, %r1;
    mul.wide.u32 %rd15, %r27, %r11; cvt.u64.u32 %rd17, %r30; add.u64 %rd15, %rd15, %rd17;
    shl.b64 %rd15, %rd15, 2; add.u64 %rd15, %rd3, %rd15;
    ld.global.nc.f32 %fx0, [%rd15]; ld.global.nc.f32 %fx1, [%rd15 + 32];
    mul.f32 %fx2, %fa1, 0fBFB8AA3B; ex2.approx.f32 %fx2, %fx2; add.f32 %fx2, %fx2, 1.0; rcp.approx.f32 %fx2, %fx2; mul.f32 %fx2, %fx2, %fx0;
    mul.f32 %fx3, %fa3, 0fBFB8AA3B; ex2.approx.f32 %fx3, %fx3; add.f32 %fx3, %fx3, 1.0; rcp.approx.f32 %fx3, %fx3; mul.f32 %fx3, %fx3, %fx1;
    st.shared.f32 [%rd16 + 64], %fx2; st.shared.f32 [%rd16 + 96], %fx3;
    add.u32 %r25, %r32, 8;
    add.u32 %r26, %r25, 1;
    setp.lt.u32 %p4, %r25, %r34;
    @!%p4 bra L_HHU_SIG_DONE;
    add.u32 %r27, %r6, %r25; shl.b32 %r27, %r27, 2; add.u32 %r27, %r27, %r1;
    mul.wide.u32 %rd15, %r27, %r11; cvt.u64.u32 %rd17, %r30; add.u64 %rd15, %rd15, %rd17;
    shl.b64 %rd15, %rd15, 2; add.u64 %rd15, %rd3, %rd15;
    ld.global.nc.f32 %fx0, [%rd15]; ld.global.nc.f32 %fx1, [%rd15 + 32];
    mul.f32 %fx2, %fa4, 0fBFB8AA3B; ex2.approx.f32 %fx2, %fx2; add.f32 %fx2, %fx2, 1.0; rcp.approx.f32 %fx2, %fx2; mul.f32 %fx2, %fx2, %fx0;
    mul.f32 %fx3, %fa6, 0fBFB8AA3B; ex2.approx.f32 %fx3, %fx3; add.f32 %fx3, %fx3, 1.0; rcp.approx.f32 %fx3, %fx3; mul.f32 %fx3, %fx3, %fx1;
    shl.b32 %r28, %r25, 6; add.u32 %r28, %r28, %r33; cvt.u64.u32 %rd16, %r28; add.u64 %rd16, %rd8, %rd16;
    st.shared.f32 [%rd16], %fx2; st.shared.f32 [%rd16 + 32], %fx3;

    setp.lt.u32 %p5, %r26, %r34;
    @!%p5 bra L_HHU_SIG_DONE;
    add.u32 %r27, %r6, %r26; shl.b32 %r27, %r27, 2; add.u32 %r27, %r27, %r1;
    mul.wide.u32 %rd15, %r27, %r11; cvt.u64.u32 %rd17, %r30; add.u64 %rd15, %rd15, %rd17;
    shl.b64 %rd15, %rd15, 2; add.u64 %rd15, %rd3, %rd15;
    ld.global.nc.f32 %fx0, [%rd15]; ld.global.nc.f32 %fx1, [%rd15 + 32];
    mul.f32 %fx2, %fa5, 0fBFB8AA3B; ex2.approx.f32 %fx2, %fx2; add.f32 %fx2, %fx2, 1.0; rcp.approx.f32 %fx2, %fx2; mul.f32 %fx2, %fx2, %fx0;
    mul.f32 %fx3, %fa7, 0fBFB8AA3B; ex2.approx.f32 %fx3, %fx3; add.f32 %fx3, %fx3, 1.0; rcp.approx.f32 %fx3, %fx3; mul.f32 %fx3, %fx3, %fx1;
    st.shared.f32 [%rd16 + 64], %fx2; st.shared.f32 [%rd16 + 96], %fx3;
    add.u32 %r25, %r32, 16;
    add.u32 %r26, %r25, 1;
    setp.lt.u32 %p4, %r25, %r34;
    @!%p4 bra L_HHU_SIG_DONE;
    add.u32 %r27, %r6, %r25; shl.b32 %r27, %r27, 2; add.u32 %r27, %r27, %r1;
    mul.wide.u32 %rd15, %r27, %r11; cvt.u64.u32 %rd17, %r30; add.u64 %rd15, %rd15, %rd17;
    shl.b64 %rd15, %rd15, 2; add.u64 %rd15, %rd3, %rd15;
    ld.global.nc.f32 %fx0, [%rd15]; ld.global.nc.f32 %fx1, [%rd15 + 32];
    mul.f32 %fx2, %fa8, 0fBFB8AA3B; ex2.approx.f32 %fx2, %fx2; add.f32 %fx2, %fx2, 1.0; rcp.approx.f32 %fx2, %fx2; mul.f32 %fx2, %fx2, %fx0;
    mul.f32 %fx3, %fa10, 0fBFB8AA3B; ex2.approx.f32 %fx3, %fx3; add.f32 %fx3, %fx3, 1.0; rcp.approx.f32 %fx3, %fx3; mul.f32 %fx3, %fx3, %fx1;
    shl.b32 %r28, %r25, 6; add.u32 %r28, %r28, %r33; cvt.u64.u32 %rd16, %r28; add.u64 %rd16, %rd8, %rd16;
    st.shared.f32 [%rd16], %fx2; st.shared.f32 [%rd16 + 32], %fx3;

    setp.lt.u32 %p5, %r26, %r34;
    @!%p5 bra L_HHU_SIG_DONE;
    add.u32 %r27, %r6, %r26; shl.b32 %r27, %r27, 2; add.u32 %r27, %r27, %r1;
    mul.wide.u32 %rd15, %r27, %r11; cvt.u64.u32 %rd17, %r30; add.u64 %rd15, %rd15, %rd17;
    shl.b64 %rd15, %rd15, 2; add.u64 %rd15, %rd3, %rd15;
    ld.global.nc.f32 %fx0, [%rd15]; ld.global.nc.f32 %fx1, [%rd15 + 32];
    mul.f32 %fx2, %fa9, 0fBFB8AA3B; ex2.approx.f32 %fx2, %fx2; add.f32 %fx2, %fx2, 1.0; rcp.approx.f32 %fx2, %fx2; mul.f32 %fx2, %fx2, %fx0;
    mul.f32 %fx3, %fa11, 0fBFB8AA3B; ex2.approx.f32 %fx3, %fx3; add.f32 %fx3, %fx3, 1.0; rcp.approx.f32 %fx3, %fx3; mul.f32 %fx3, %fx3, %fx1;
    st.shared.f32 [%rd16 + 64], %fx2; st.shared.f32 [%rd16 + 96], %fx3;
    add.u32 %r25, %r32, 24;
    add.u32 %r26, %r25, 1;
    setp.lt.u32 %p4, %r25, %r34;
    @!%p4 bra L_HHU_SIG_DONE;
    add.u32 %r27, %r6, %r25; shl.b32 %r27, %r27, 2; add.u32 %r27, %r27, %r1;
    mul.wide.u32 %rd15, %r27, %r11; cvt.u64.u32 %rd17, %r30; add.u64 %rd15, %rd15, %rd17;
    shl.b64 %rd15, %rd15, 2; add.u64 %rd15, %rd3, %rd15;
    ld.global.nc.f32 %fx0, [%rd15]; ld.global.nc.f32 %fx1, [%rd15 + 32];
    mul.f32 %fx2, %fa12, 0fBFB8AA3B; ex2.approx.f32 %fx2, %fx2; add.f32 %fx2, %fx2, 1.0; rcp.approx.f32 %fx2, %fx2; mul.f32 %fx2, %fx2, %fx0;
    mul.f32 %fx3, %fa14, 0fBFB8AA3B; ex2.approx.f32 %fx3, %fx3; add.f32 %fx3, %fx3, 1.0; rcp.approx.f32 %fx3, %fx3; mul.f32 %fx3, %fx3, %fx1;
    shl.b32 %r28, %r25, 6; add.u32 %r28, %r28, %r33; cvt.u64.u32 %rd16, %r28; add.u64 %rd16, %rd8, %rd16;
    st.shared.f32 [%rd16], %fx2; st.shared.f32 [%rd16 + 32], %fx3;

    setp.lt.u32 %p5, %r26, %r34;
    @!%p5 bra L_HHU_SIG_DONE;
    add.u32 %r27, %r6, %r26; shl.b32 %r27, %r27, 2; add.u32 %r27, %r27, %r1;
    mul.wide.u32 %rd15, %r27, %r11; cvt.u64.u32 %rd17, %r30; add.u64 %rd15, %rd15, %rd17;
    shl.b64 %rd15, %rd15, 2; add.u64 %rd15, %rd3, %rd15;
    ld.global.nc.f32 %fx0, [%rd15]; ld.global.nc.f32 %fx1, [%rd15 + 32];
    mul.f32 %fx2, %fa13, 0fBFB8AA3B; ex2.approx.f32 %fx2, %fx2; add.f32 %fx2, %fx2, 1.0; rcp.approx.f32 %fx2, %fx2; mul.f32 %fx2, %fx2, %fx0;
    mul.f32 %fx3, %fa15, 0fBFB8AA3B; ex2.approx.f32 %fx3, %fx3; add.f32 %fx3, %fx3, 1.0; rcp.approx.f32 %fx3, %fx3; mul.f32 %fx3, %fx3, %fx1;
    st.shared.f32 [%rd16 + 64], %fx2; st.shared.f32 [%rd16 + 96], %fx3;
    add.u32 %r25, %r32, 32;
    add.u32 %r26, %r25, 1;
    setp.lt.u32 %p4, %r25, %r34;
    @!%p4 bra L_HHU_SIG_DONE;
    add.u32 %r27, %r6, %r25; shl.b32 %r27, %r27, 2; add.u32 %r27, %r27, %r1;
    mul.wide.u32 %rd15, %r27, %r11; cvt.u64.u32 %rd17, %r30; add.u64 %rd15, %rd15, %rd17;
    shl.b64 %rd15, %rd15, 2; add.u64 %rd15, %rd3, %rd15;
    ld.global.nc.f32 %fx0, [%rd15]; ld.global.nc.f32 %fx1, [%rd15 + 32];
    mul.f32 %fx2, %fa16, 0fBFB8AA3B; ex2.approx.f32 %fx2, %fx2; add.f32 %fx2, %fx2, 1.0; rcp.approx.f32 %fx2, %fx2; mul.f32 %fx2, %fx2, %fx0;
    mul.f32 %fx3, %fa18, 0fBFB8AA3B; ex2.approx.f32 %fx3, %fx3; add.f32 %fx3, %fx3, 1.0; rcp.approx.f32 %fx3, %fx3; mul.f32 %fx3, %fx3, %fx1;
    shl.b32 %r28, %r25, 6; add.u32 %r28, %r28, %r33; cvt.u64.u32 %rd16, %r28; add.u64 %rd16, %rd8, %rd16;
    st.shared.f32 [%rd16], %fx2; st.shared.f32 [%rd16 + 32], %fx3;

    setp.lt.u32 %p5, %r26, %r34;
    @!%p5 bra L_HHU_SIG_DONE;
    add.u32 %r27, %r6, %r26; shl.b32 %r27, %r27, 2; add.u32 %r27, %r27, %r1;
    mul.wide.u32 %rd15, %r27, %r11; cvt.u64.u32 %rd17, %r30; add.u64 %rd15, %rd15, %rd17;
    shl.b64 %rd15, %rd15, 2; add.u64 %rd15, %rd3, %rd15;
    ld.global.nc.f32 %fx0, [%rd15]; ld.global.nc.f32 %fx1, [%rd15 + 32];
    mul.f32 %fx2, %fa17, 0fBFB8AA3B; ex2.approx.f32 %fx2, %fx2; add.f32 %fx2, %fx2, 1.0; rcp.approx.f32 %fx2, %fx2; mul.f32 %fx2, %fx2, %fx0;
    mul.f32 %fx3, %fa19, 0fBFB8AA3B; ex2.approx.f32 %fx3, %fx3; add.f32 %fx3, %fx3, 1.0; rcp.approx.f32 %fx3, %fx3; mul.f32 %fx3, %fx3, %fx1;
    st.shared.f32 [%rd16 + 64], %fx2; st.shared.f32 [%rd16 + 96], %fx3;
    add.u32 %r25, %r32, 40;
    add.u32 %r26, %r25, 1;
    setp.lt.u32 %p4, %r25, %r34;
    @!%p4 bra L_HHU_SIG_DONE;
    add.u32 %r27, %r6, %r25; shl.b32 %r27, %r27, 2; add.u32 %r27, %r27, %r1;
    mul.wide.u32 %rd15, %r27, %r11; cvt.u64.u32 %rd17, %r30; add.u64 %rd15, %rd15, %rd17;
    shl.b64 %rd15, %rd15, 2; add.u64 %rd15, %rd3, %rd15;
    ld.global.nc.f32 %fx0, [%rd15]; ld.global.nc.f32 %fx1, [%rd15 + 32];
    mul.f32 %fx2, %fa20, 0fBFB8AA3B; ex2.approx.f32 %fx2, %fx2; add.f32 %fx2, %fx2, 1.0; rcp.approx.f32 %fx2, %fx2; mul.f32 %fx2, %fx2, %fx0;
    mul.f32 %fx3, %fa22, 0fBFB8AA3B; ex2.approx.f32 %fx3, %fx3; add.f32 %fx3, %fx3, 1.0; rcp.approx.f32 %fx3, %fx3; mul.f32 %fx3, %fx3, %fx1;
    shl.b32 %r28, %r25, 6; add.u32 %r28, %r28, %r33; cvt.u64.u32 %rd16, %r28; add.u64 %rd16, %rd8, %rd16;
    st.shared.f32 [%rd16], %fx2; st.shared.f32 [%rd16 + 32], %fx3;

    setp.lt.u32 %p5, %r26, %r34;
    @!%p5 bra L_HHU_SIG_DONE;
    add.u32 %r27, %r6, %r26; shl.b32 %r27, %r27, 2; add.u32 %r27, %r27, %r1;
    mul.wide.u32 %rd15, %r27, %r11; cvt.u64.u32 %rd17, %r30; add.u64 %rd15, %rd15, %rd17;
    shl.b64 %rd15, %rd15, 2; add.u64 %rd15, %rd3, %rd15;
    ld.global.nc.f32 %fx0, [%rd15]; ld.global.nc.f32 %fx1, [%rd15 + 32];
    mul.f32 %fx2, %fa21, 0fBFB8AA3B; ex2.approx.f32 %fx2, %fx2; add.f32 %fx2, %fx2, 1.0; rcp.approx.f32 %fx2, %fx2; mul.f32 %fx2, %fx2, %fx0;
    mul.f32 %fx3, %fa23, 0fBFB8AA3B; ex2.approx.f32 %fx3, %fx3; add.f32 %fx3, %fx3, 1.0; rcp.approx.f32 %fx3, %fx3; mul.f32 %fx3, %fx3, %fx1;
    st.shared.f32 [%rd16 + 64], %fx2; st.shared.f32 [%rd16 + 96], %fx3;
    add.u32 %r25, %r32, 48;
    add.u32 %r26, %r25, 1;
    setp.lt.u32 %p4, %r25, %r34;
    @!%p4 bra L_HHU_SIG_DONE;
    add.u32 %r27, %r6, %r25; shl.b32 %r27, %r27, 2; add.u32 %r27, %r27, %r1;
    mul.wide.u32 %rd15, %r27, %r11; cvt.u64.u32 %rd17, %r30; add.u64 %rd15, %rd15, %rd17;
    shl.b64 %rd15, %rd15, 2; add.u64 %rd15, %rd3, %rd15;
    ld.global.nc.f32 %fx0, [%rd15]; ld.global.nc.f32 %fx1, [%rd15 + 32];
    mul.f32 %fx2, %fa24, 0fBFB8AA3B; ex2.approx.f32 %fx2, %fx2; add.f32 %fx2, %fx2, 1.0; rcp.approx.f32 %fx2, %fx2; mul.f32 %fx2, %fx2, %fx0;
    mul.f32 %fx3, %fa26, 0fBFB8AA3B; ex2.approx.f32 %fx3, %fx3; add.f32 %fx3, %fx3, 1.0; rcp.approx.f32 %fx3, %fx3; mul.f32 %fx3, %fx3, %fx1;
    shl.b32 %r28, %r25, 6; add.u32 %r28, %r28, %r33; cvt.u64.u32 %rd16, %r28; add.u64 %rd16, %rd8, %rd16;
    st.shared.f32 [%rd16], %fx2; st.shared.f32 [%rd16 + 32], %fx3;

    setp.lt.u32 %p5, %r26, %r34;
    @!%p5 bra L_HHU_SIG_DONE;
    add.u32 %r27, %r6, %r26; shl.b32 %r27, %r27, 2; add.u32 %r27, %r27, %r1;
    mul.wide.u32 %rd15, %r27, %r11; cvt.u64.u32 %rd17, %r30; add.u64 %rd15, %rd15, %rd17;
    shl.b64 %rd15, %rd15, 2; add.u64 %rd15, %rd3, %rd15;
    ld.global.nc.f32 %fx0, [%rd15]; ld.global.nc.f32 %fx1, [%rd15 + 32];
    mul.f32 %fx2, %fa25, 0fBFB8AA3B; ex2.approx.f32 %fx2, %fx2; add.f32 %fx2, %fx2, 1.0; rcp.approx.f32 %fx2, %fx2; mul.f32 %fx2, %fx2, %fx0;
    mul.f32 %fx3, %fa27, 0fBFB8AA3B; ex2.approx.f32 %fx3, %fx3; add.f32 %fx3, %fx3, 1.0; rcp.approx.f32 %fx3, %fx3; mul.f32 %fx3, %fx3, %fx1;
    st.shared.f32 [%rd16 + 64], %fx2; st.shared.f32 [%rd16 + 96], %fx3;
    add.u32 %r25, %r32, 56;
    add.u32 %r26, %r25, 1;
    setp.lt.u32 %p4, %r25, %r34;
    @!%p4 bra L_HHU_SIG_DONE;
    add.u32 %r27, %r6, %r25; shl.b32 %r27, %r27, 2; add.u32 %r27, %r27, %r1;
    mul.wide.u32 %rd15, %r27, %r11; cvt.u64.u32 %rd17, %r30; add.u64 %rd15, %rd15, %rd17;
    shl.b64 %rd15, %rd15, 2; add.u64 %rd15, %rd3, %rd15;
    ld.global.nc.f32 %fx0, [%rd15]; ld.global.nc.f32 %fx1, [%rd15 + 32];
    mul.f32 %fx2, %fa28, 0fBFB8AA3B; ex2.approx.f32 %fx2, %fx2; add.f32 %fx2, %fx2, 1.0; rcp.approx.f32 %fx2, %fx2; mul.f32 %fx2, %fx2, %fx0;
    mul.f32 %fx3, %fa30, 0fBFB8AA3B; ex2.approx.f32 %fx3, %fx3; add.f32 %fx3, %fx3, 1.0; rcp.approx.f32 %fx3, %fx3; mul.f32 %fx3, %fx3, %fx1;
    shl.b32 %r28, %r25, 6; add.u32 %r28, %r28, %r33; cvt.u64.u32 %rd16, %r28; add.u64 %rd16, %rd8, %rd16;
    st.shared.f32 [%rd16], %fx2; st.shared.f32 [%rd16 + 32], %fx3;

    setp.lt.u32 %p5, %r26, %r34;
    @!%p5 bra L_HHU_SIG_DONE;
    add.u32 %r27, %r6, %r26; shl.b32 %r27, %r27, 2; add.u32 %r27, %r27, %r1;
    mul.wide.u32 %rd15, %r27, %r11; cvt.u64.u32 %rd17, %r30; add.u64 %rd15, %rd15, %rd17;
    shl.b64 %rd15, %rd15, 2; add.u64 %rd15, %rd3, %rd15;
    ld.global.nc.f32 %fx0, [%rd15]; ld.global.nc.f32 %fx1, [%rd15 + 32];
    mul.f32 %fx2, %fa29, 0fBFB8AA3B; ex2.approx.f32 %fx2, %fx2; add.f32 %fx2, %fx2, 1.0; rcp.approx.f32 %fx2, %fx2; mul.f32 %fx2, %fx2, %fx0;
    mul.f32 %fx3, %fa31, 0fBFB8AA3B; ex2.approx.f32 %fx3, %fx3; add.f32 %fx3, %fx3, 1.0; rcp.approx.f32 %fx3, %fx3; mul.f32 %fx3, %fx3, %fx1;
    st.shared.f32 [%rd16 + 64], %fx2; st.shared.f32 [%rd16 + 96], %fx3;
L_HHU_SIG_DONE:
    bar.sync 0;

    and.b32 %r25, %r0, 15;
    shr.u32 %r26, %r0, 4;
    add.u32 %r27, %r5, %r25;
L_HHU_RED:
    setp.ge.u32 %p6, %r26, %r34;
    @%p6 bra L_HHU_EXIT;
    shl.b32 %r28, %r26, 6; shl.b32 %r29, %r25, 2; add.u32 %r28, %r28, %r29;
    cvt.u64.u32 %rd16, %r28; add.u64 %rd16, %rd8, %rd16;
    ld.shared.f32 %fx0, [%rd16 +     0];
    ld.shared.f32 %fx1, [%rd16 +  4096];
    ld.shared.f32 %fx2, [%rd16 +  8192];
    ld.shared.f32 %fx3, [%rd16 + 12288];
    add.f32 %fx0, %fx0, %fx1; add.f32 %fx2, %fx2, %fx3;
    add.f32 %fx0, %fx0, %fx2; mul.f32 %fx0, %fx0, 0f3E800000;
    add.u32 %r28, %r6, %r26;
    mul.wide.u32 %rd15, %r28, %r11; cvt.u64.u32 %rd17, %r27; add.u64 %rd15, %rd15, %rd17;
    shl.b64 %rd15, %rd15, 2; add.u64 %rd15, %rd4, %rd15;
    st.global.f32 [%rd15], %fx0;
    add.u32 %r26, %r26, 8;
    bra L_HHU_RED;
L_HHU_EXIT:
    ret;
}

"#;
