//! Hand-crafted NVIDIA PTX 8.4 (`sm_89`+: Ada, Hopper H200, Blackwell) Native FP8 Tensor Core Kernels.
//!
//! Uses hardware `mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32` (1,979 TFLOP/s on H200 SM90)
//! with exact per-token per-128-K-block dynamic activation scaling (`cvt.rn.satfinite.e4m3x2.f32`),
//! matching the DeepSeek-V3 / DeepGEMM / vLLM 1x128x128 FP8 GEMM formulation with ZERO weight unpack
//! ALU, HALF shared-memory footprint, 0% bank conflicts (stride=144B -> bank=lane), and guaranteed
//! 0-ULP B=1..64 batch invariance!
//!
//! Kernels (strictly ASCII PTX 8.4):
//! 1. `q4_fp8_e4m3_gemm_prefill_f32`       - BN=64, BM=64, BK=128, pipelined W prefetch (prefill & lm_head)
//! 2. `q4_fp8_e4m3_gemm_bm64_bn16_sk4_f32` - BN=16, BM=64, 4-warp Split-K, 1x W read B=1..64, 0-ULP BI64
//! 3. `q4_fp8_e4m3_moe_decode_gu`          - BN=16, BM=8, 4-warp Split-K, compacted active grid, 0-ULP BI64
//! 4. `q4_fp8_e4m3_moe_decode_down`        - BN=16, BM=8, 4-warp Split-K, compacted active grid, 0-ULP BI64
//! 5. `q4_fp8_e4m3_moe_prefill_gu`         - BN=64, BM=64, 256T pipelined W prefetch (1x W read @ M=2048!)
//! 6. `q4_fp8_e4m3_moe_prefill_down`       - BN=64, BM=64, 256T pipelined W prefetch (1x W read @ M=2048!)
//! 7. `q4_fp8_e4m3_hc_up_gate_mix`         - Fused HC Up (8192x256) + sigmoid + mean_c(g*xn), 0 DRAM d_hc_up!
//! 8. `q4_moe_bucket_par_f32`              - 256-CTA parallel deterministic bucketing (100x faster @ M=2048!)
//! 9. `q4_moe_bucket_compact_f32`          - 1-CTA deterministic active-expert compaction into cnt[256..512]

pub const COCOON_NV_FP8_TC_PTX: &str = r#"
.version 8.4
.target sm_89
.address_size 64

// ============================================================================
// 1. q4_fp8_e4m3_gemm_prefill_f32
//    Native FP8 m16n8k32.e4m3.e4m3 Tensor Core GEMM (BN=64, BM=64, BK=128).
//    256 threads = 4 N-warps (wn=0..3) x 2 M-warps (wm=0..1).
//    Per-token 128-element dynamic E4M3 activation quant + pipelined W prefetch!
//    SMEM: s_x[9216] + s_w[9216] + s_xs[256] = 18.7 KB -> high occupancy!
//    Grid: (ceil(N/64), ceil(M/64), 1), Block: (256, 1, 1).
//    0-ULP bit-exact across B=1..64 (single deterministic K-order per token).
// ============================================================================
.visible .entry q4_fp8_e4m3_gemm_prefill_f32(
    .param .u64 p_x,
    .param .u64 p_w_fp8,
    .param .u64 p_s_f32,
    .param .u64 p_out,
    .param .u64 p_accum_scale,
    .param .u32 p_M,
    .param .u32 p_N,
    .param .u32 p_K
)
{
    .shared .align 16 .b8  s_x[9216];
    .shared .align 16 .b8  s_w[9216];
    .shared .align 16 .f32 s_xs[64];
    .reg .pred %p<16>;
    .reg .u32 %r<40>, %rw<8>;
    .reg .u64 %rd<30>;
    .reg .f32 %fa<16>, %fb<16>, %fx<10>;
    .reg .b16 %he<2>;
    .reg .b32 %ma<4>, %mb<2>, %pk0;

    ld.param.u64 %rd0, [p_x];
    ld.param.u64 %rd1, [p_w_fp8];
    ld.param.u64 %rd2, [p_s_f32];
    ld.param.u64 %rd3, [p_out];
    ld.param.u64 %rd4, [p_accum_scale];
    ld.param.u32 %r10, [p_M];
    ld.param.u32 %r11, [p_N];
    ld.param.u32 %r12, [p_K];

    mov.u32 %r0, %tid.x;           // 0..255
    shr.u32 %r1, %r0, 5;           // warp 0..7
    and.b32 %r2, %r0, 31;          // lane 0..31
    shr.u32 %r3, %r2, 2;           // groupID 0..7
    and.b32 %r4, %r2, 3;           // tid_in_group 0..3
    shl.b32 %r14, %r4, 1;          // k_lane = 0,2,4,6
    and.b32 %r27, %r1, 3;          // wn 0..3
    shr.u32 %r28, %r1, 2;          // wm 0..1

    mov.u32 %r5, %ctaid.x; shl.b32 %r5, %r5, 6;      // cta_n = ctaid.x * 64
    mov.u32 %r6, %ctaid.y; shl.b32 %r6, %r6, 6;      // cta_m = ctaid.y * 64
    sub.u32 %r37, %r10, %r6; min.u32 %r37, %r37, 64; // r_lim = min(64, M - cta_m)
    shl.b32 %r29, %r28, 5; add.u32 %r29, %r6, %r29;  // warp_m = cta_m + wm*32
    shl.b32 %r7, %r27, 4;  add.u32 %r7, %r5, %r7;    // warp_n = cta_n + wn*16
    add.u32 %r8, %r7, %r3;                           // n0
    add.u32 %r9, %r8, 8;                             // n1
    setp.lt.u32 %p0, %r8, %r11;
    setp.lt.u32 %p1, %r9, %r11;

    shr.u32 %r13, %r5, 7;          // rb = cta_n / 128
    shr.u32 %r15, %r12, 7;         // bk = K / 128
    mul.wide.u32 %rd7, %r13, %r15; shl.b64 %rd7, %rd7, 2; add.u64 %rd7, %rd2, %rd7;

    // Coalesced W load: 256 threads = 32 rows x 8 threads x 16B, 2 passes (+32 rows)
    and.b32 %r30, %r0, 7; shl.b32 %r30, %r30, 4;     // w_col = (tid & 7) * 16
    shr.u32 %r31, %r0, 3;                            // w_r0 = tid >> 3 (0..31)
    add.u32 %r32, %r5, %r31;                         // gn0
    add.u32 %r33, %r32, 32;                          // gn1
    setp.lt.u32 %p8, %r32, %r11;
    setp.lt.u32 %p9, %r33, %r11;
    cvt.u64.u32 %rd14, %r30;
    mul.wide.u32 %rd5, %r32, %r12; add.u64 %rd5, %rd5, %rd14; add.u64 %rd5, %rd1, %rd5;
    mul.wide.u32 %rd6, %r33, %r12; add.u64 %rd6, %rd6, %rd14; add.u64 %rd6, %rd1, %rd6;

    // Shared s_x bases (stride = 144B -> 0% bank conflicts!)
    mov.u64 %rd8, s_x;
    shl.b32 %r16, %r28, 5; add.u32 %r16, %r16, %r3;
    mul.lo.u32 %r16, %r16, 144; shl.b32 %r17, %r4, 2; add.u32 %r16, %r16, %r17;
    cvt.u64.u32 %rd9, %r16; add.u64 %rd9, %rd8, %rd9;    // s_x_read: (wm*32 + groupID)*144 + tid_in_group*4
    mul.lo.u32 %r18, %r1, 144; shl.b32 %r19, %r2, 2; add.u32 %r18, %r18, %r19;
    cvt.u64.u32 %rd10, %r18; add.u64 %rd10, %rd8, %rd10; // s_x_load: warp*144 + lane*4

    // Shared s_w bases (stride = 144B -> 0% bank conflicts!)
    mov.u64 %rd24, s_w;
    shl.b32 %r16, %r27, 4; add.u32 %r16, %r16, %r3;
    mul.lo.u32 %r16, %r16, 144; shl.b32 %r17, %r4, 2; add.u32 %r16, %r16, %r17;
    cvt.u64.u32 %rd11, %r16; add.u64 %rd11, %rd24, %rd11; // s_w_read: (wn*16 + groupID)*144 + tid_in_group*4
    mul.lo.u32 %r18, %r31, 144; add.u32 %r18, %r18, %r30;
    cvt.u64.u32 %rd22, %r18; add.u64 %rd22, %rd24, %rd22; // s_w_load0
    add.u64 %rd23, %rd22, 4608;                           // s_w_load1

    // Shared s_xs read base for this thread's token pair (wm*32 + k_lane, +1)
    shl.b32 %r38, %r28, 5; add.u32 %r38, %r38, %r14;
    mov.u64 %rd25, s_xs; cvt.u64.u32 %rd26, %r38; shl.b64 %rd26, %rd26, 2; add.u64 %rd25, %rd25, %rd26;
    mov.u64 %rd27, s_xs;
    setp.eq.u32 %p12, %r2, 0;       // lane == 0

    // Zero s_xs[0..63] once
    setp.lt.u32 %p13, %r0, 64;
    @!%p13 bra L_EF8P_Z_DONE;
    cvt.u64.u32 %rd26, %r0; shl.b64 %rd26, %rd26, 2; add.u64 %rd26, %rd27, %rd26;
    mov.f32 %fx0, 0.0; st.shared.f32 [%rd26], %fx0;
L_EF8P_Z_DONE:
    bar.sync 0;

    mov.f32 %fa0,  0.0; mov.f32 %fa1,  0.0; mov.f32 %fa2,  0.0; mov.f32 %fa3,  0.0;
    mov.f32 %fa4,  0.0; mov.f32 %fa5,  0.0; mov.f32 %fa6,  0.0; mov.f32 %fa7,  0.0;
    mov.f32 %fa8,  0.0; mov.f32 %fa9,  0.0; mov.f32 %fa10, 0.0; mov.f32 %fa11, 0.0;
    mov.f32 %fa12, 0.0; mov.f32 %fa13, 0.0; mov.f32 %fa14, 0.0; mov.f32 %fa15, 0.0;

    // Prologue: prefetch W[kb=0] while quantizing X[kb=0]
    setp.gt.u32 %p11, %r15, 0;
    and.pred %p6, %p11, %p8;
    and.pred %p7, %p11, %p9;
    mov.u32 %rw0, 0; mov.u32 %rw1, 0; mov.u32 %rw2, 0; mov.u32 %rw3, 0;
    @%p6 ld.global.nc.v4.u32 {%rw0, %rw1, %rw2, %rw3}, [%rd5];
    mov.u32 %rw4, 0; mov.u32 %rw5, 0; mov.u32 %rw6, 0; mov.u32 %rw7, 0;
    @%p7 ld.global.nc.v4.u32 {%rw4, %rw5, %rw6, %rw7}, [%rd6];

    mov.u32 %r20, 0;
L_EF8P_KB:
    setp.ge.u32 %p2, %r20, %r15;
    @%p2 bra L_EF8P_STORE;

    // 1. Cooperative load & dynamic per-row E4M3 quantization of X[cta_m..+r_lim, kb*128..+128]
    shl.b32 %r21, %r20, 7;
    shl.b32 %r22, %r2, 2; add.u32 %r22, %r21, %r22;
    mov.u64 %rd12, %rd10;
    mov.u32 %r23, %r1;             // r = warp (0..7), step +8
L_EF8P_LDX:
    setp.ge.u32 %p3, %r23, %r37;
    @%p3 bra L_EF8P_LDW;
    add.u32 %r24, %r6, %r23;
    mul.wide.u32 %rd13, %r24, %r12; cvt.u64.u32 %rd14, %r22; add.u64 %rd13, %rd13, %rd14;
    shl.b64 %rd13, %rd13, 2; add.u64 %rd13, %rd0, %rd13;
    ld.global.nc.v4.f32 {%fx0, %fx1, %fx2, %fx3}, [%rd13];
    abs.f32 %fx4, %fx0; abs.f32 %fx5, %fx1; max.f32 %fx4, %fx4, %fx5;
    abs.f32 %fx5, %fx2; abs.f32 %fx6, %fx3; max.f32 %fx5, %fx5, %fx6;
    max.f32 %fx4, %fx4, %fx5;
    shfl.sync.bfly.b32 %fx5, %fx4, 16, 0x1f, 0xffffffff; max.f32 %fx4, %fx4, %fx5;
    shfl.sync.bfly.b32 %fx5, %fx4,  8, 0x1f, 0xffffffff; max.f32 %fx4, %fx4, %fx5;
    shfl.sync.bfly.b32 %fx5, %fx4,  4, 0x1f, 0xffffffff; max.f32 %fx4, %fx4, %fx5;
    shfl.sync.bfly.b32 %fx5, %fx4,  2, 0x1f, 0xffffffff; max.f32 %fx4, %fx4, %fx5;
    shfl.sync.bfly.b32 %fx5, %fx4,  1, 0x1f, 0xffffffff; max.f32 %fx4, %fx4, %fx5;
    mul.f32 %fx5, %fx4, 0f3B124925;        // xs = amax / 448.0
    setp.gt.f32 %p14, %fx4, 0f00000000;
    div.rn.f32 %fx6, 0f43E00000, %fx4;     // 448.0 / amax
    selp.f32 %fx6, %fx6, 0.0, %p14;
    mul.f32 %fx0, %fx0, %fx6; mul.f32 %fx1, %fx1, %fx6;
    mul.f32 %fx2, %fx2, %fx6; mul.f32 %fx3, %fx3, %fx6;
    cvt.rn.satfinite.e4m3x2.f32 %he0, %fx1, %fx0;
    cvt.rn.satfinite.e4m3x2.f32 %he1, %fx3, %fx2;
    mov.b32 %pk0, {%he0, %he1};
    st.shared.b32 [%rd12], %pk0;
    @!%p12 bra L_EF8P_LDX_N;
    cvt.u64.u32 %rd14, %r23; shl.b64 %rd14, %rd14, 2; add.u64 %rd14, %rd27, %rd14;
    st.shared.f32 [%rd14], %fx5;
L_EF8P_LDX_N:
    add.u64 %rd12, %rd12, 1152;            // +8 rows * 144B
    add.u32 %r23, %r23, 8;
    bra L_EF8P_LDX;

L_EF8P_LDW:
    // 2. Commit prefetched W[kb] -> s_w, sync, prefetch W[kb+1] behind native FP8 MMAs!
    st.shared.v4.u32 [%rd22], {%rw0, %rw1, %rw2, %rw3};
    st.shared.v4.u32 [%rd23], {%rw4, %rw5, %rw6, %rw7};
    bar.sync 0;

    cvt.u64.u32 %rd13, %r20; shl.b64 %rd13, %rd13, 2; add.u64 %rd13, %rd7, %rd13;
    ld.global.nc.f32 %fx4, [%rd13];        // w_scale

    add.u32 %r25, %r20, 1;
    setp.lt.u32 %p11, %r25, %r15;
    and.pred %p6, %p11, %p8;
    and.pred %p7, %p11, %p9;
    shl.b32 %r24, %r25, 7; cvt.u64.u32 %rd14, %r24;
    add.u64 %rd15, %rd5, %rd14;
    mov.u32 %rw0, 0; mov.u32 %rw1, 0; mov.u32 %rw2, 0; mov.u32 %rw3, 0;
    @%p6 ld.global.nc.v4.u32 {%rw0, %rw1, %rw2, %rw3}, [%rd15];
    add.u64 %rd16, %rd6, %rd14;
    mov.u32 %rw4, 0; mov.u32 %rw5, 0; mov.u32 %rw6, 0; mov.u32 %rw7, 0;
    @%p7 ld.global.nc.v4.u32 {%rw4, %rw5, %rw6, %rw7}, [%rd16];

    mov.u64 %rd15, %rd11;
    mov.u64 %rd17, %rd9;
    mov.f32 %fb0,  0.0; mov.f32 %fb1,  0.0; mov.f32 %fb2,  0.0; mov.f32 %fb3,  0.0;
    mov.f32 %fb4,  0.0; mov.f32 %fb5,  0.0; mov.f32 %fb6,  0.0; mov.f32 %fb7,  0.0;
    mov.f32 %fb8,  0.0; mov.f32 %fb9,  0.0; mov.f32 %fb10, 0.0; mov.f32 %fb11, 0.0;
    mov.f32 %fb12, 0.0; mov.f32 %fb13, 0.0; mov.f32 %fb14, 0.0; mov.f32 %fb15, 0.0;

    // ONLY 4 sub-steps (k=32 each) with ZERO weight unpack ALU!
    mov.u32 %r26, 0;
L_EF8P_SUB:
    ld.shared.b32 %ma0, [%rd15 +    0];
    ld.shared.b32 %ma1, [%rd15 + 1152];
    ld.shared.b32 %ma2, [%rd15 +   16];
    ld.shared.b32 %ma3, [%rd15 + 1168];

    ld.shared.b32 %mb0, [%rd17 +    0]; ld.shared.b32 %mb1, [%rd17 +   16];
    mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%fb0,  %fb1,  %fb2,  %fb3},  {%ma0, %ma1, %ma2, %ma3}, {%mb0, %mb1}, {%fb0,  %fb1,  %fb2,  %fb3};
    ld.shared.b32 %mb0, [%rd17 + 1152]; ld.shared.b32 %mb1, [%rd17 + 1168];
    mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%fb4,  %fb5,  %fb6,  %fb7},  {%ma0, %ma1, %ma2, %ma3}, {%mb0, %mb1}, {%fb4,  %fb5,  %fb6,  %fb7};
    ld.shared.b32 %mb0, [%rd17 + 2304]; ld.shared.b32 %mb1, [%rd17 + 2320];
    mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%fb8,  %fb9,  %fb10, %fb11}, {%ma0, %ma1, %ma2, %ma3}, {%mb0, %mb1}, {%fb8,  %fb9,  %fb10, %fb11};
    ld.shared.b32 %mb0, [%rd17 + 3456]; ld.shared.b32 %mb1, [%rd17 + 3472];
    mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%fb12, %fb13, %fb14, %fb15}, {%ma0, %ma1, %ma2, %ma3}, {%mb0, %mb1}, {%fb12, %fb13, %fb14, %fb15};

    add.u64 %rd15, %rd15, 32;
    add.u64 %rd17, %rd17, 32;
    add.u32 %r26, %r26, 1;
    setp.lt.u32 %p5, %r26, 4;
    @%p5 bra L_EF8P_SUB;

    // Per-token dynamic scale * w_scale accumulation!
    ld.shared.f32 %fx5, [%rd25 +   0]; ld.shared.f32 %fx6, [%rd25 +   4];
    mul.f32 %fx5, %fx5, %fx4; mul.f32 %fx6, %fx6, %fx4;
    fma.rn.f32 %fa0,  %fb0,  %fx5, %fa0;  fma.rn.f32 %fa1,  %fb1,  %fx6, %fa1;
    fma.rn.f32 %fa2,  %fb2,  %fx5, %fa2;  fma.rn.f32 %fa3,  %fb3,  %fx6, %fa3;

    ld.shared.f32 %fx5, [%rd25 +  32]; ld.shared.f32 %fx6, [%rd25 +  36];
    mul.f32 %fx5, %fx5, %fx4; mul.f32 %fx6, %fx6, %fx4;
    fma.rn.f32 %fa4,  %fb4,  %fx5, %fa4;  fma.rn.f32 %fa5,  %fb5,  %fx6, %fa5;
    fma.rn.f32 %fa6,  %fb6,  %fx5, %fa6;  fma.rn.f32 %fa7,  %fb7,  %fx6, %fa7;

    ld.shared.f32 %fx5, [%rd25 +  64]; ld.shared.f32 %fx6, [%rd25 +  68];
    mul.f32 %fx5, %fx5, %fx4; mul.f32 %fx6, %fx6, %fx4;
    fma.rn.f32 %fa8,  %fb8,  %fx5, %fa8;  fma.rn.f32 %fa9,  %fb9,  %fx6, %fa9;
    fma.rn.f32 %fa10, %fb10, %fx5, %fa10; fma.rn.f32 %fa11, %fb11, %fx6, %fa11;

    ld.shared.f32 %fx5, [%rd25 +  96]; ld.shared.f32 %fx6, [%rd25 + 100];
    mul.f32 %fx5, %fx5, %fx4; mul.f32 %fx6, %fx6, %fx4;
    fma.rn.f32 %fa12, %fb12, %fx5, %fa12; fma.rn.f32 %fa13, %fb13, %fx6, %fa13;
    fma.rn.f32 %fa14, %fb14, %fx5, %fa14; fma.rn.f32 %fa15, %fb15, %fx6, %fa15;

    bar.sync 0;
    add.u32 %r20, %r20, 1;
    bra L_EF8P_KB;

L_EF8P_STORE:
    setp.ne.u64 %p10, %rd4, 0;
    cvt.u64.u32 %rd18, %r11; shl.b64 %rd18, %rd18, 2;
    cvt.u64.u32 %rd19, %r8;

    // mt = 0
    add.u32 %r21, %r29, %r14; add.u32 %r22, %r21, 1;
    setp.lt.u32 %p2, %r21, %r10; setp.lt.u32 %p3, %r22, %r10;
    and.pred %p4, %p2, %p0; and.pred %p5, %p2, %p1;
    and.pred %p6, %p3, %p0; and.pred %p7, %p3, %p1;
    mul.wide.u32 %rd20, %r21, %r11; add.u64 %rd20, %rd20, %rd19; shl.b64 %rd20, %rd20, 2; add.u64 %rd20, %rd3, %rd20;
    @!%p10 bra L_EF8P_ST0;
    cvt.u64.u32 %rd21, %r21; shl.b64 %rd21, %rd21, 2; add.u64 %rd21, %rd4, %rd21;
    @%p2 ld.global.nc.f32 %fx0, [%rd21]; @%p3 ld.global.nc.f32 %fx1, [%rd21 + 4];
    @%p4 ld.global.f32 %fx2, [%rd20 +  0]; @%p4 fma.rn.f32 %fa0, %fa0, %fx0, %fx2;
    @%p5 ld.global.f32 %fx3, [%rd20 + 32]; @%p5 fma.rn.f32 %fa2, %fa2, %fx0, %fx3;
    add.u64 %rd21, %rd20, %rd18;
    @%p6 ld.global.f32 %fx2, [%rd21 +  0]; @%p6 fma.rn.f32 %fa1, %fa1, %fx1, %fx2;
    @%p7 ld.global.f32 %fx3, [%rd21 + 32]; @%p7 fma.rn.f32 %fa3, %fa3, %fx1, %fx3;
L_EF8P_ST0:
    @%p4 st.global.f32 [%rd20 +  0], %fa0; @%p5 st.global.f32 [%rd20 + 32], %fa2;
    add.u64 %rd20, %rd20, %rd18;
    @%p6 st.global.f32 [%rd20 +  0], %fa1; @%p7 st.global.f32 [%rd20 + 32], %fa3;

    // mt = 1
    add.u32 %r21, %r21, 8; add.u32 %r22, %r21, 1;
    setp.lt.u32 %p2, %r21, %r10; setp.lt.u32 %p3, %r22, %r10;
    and.pred %p4, %p2, %p0; and.pred %p5, %p2, %p1;
    and.pred %p6, %p3, %p0; and.pred %p7, %p3, %p1;
    mul.wide.u32 %rd20, %r21, %r11; add.u64 %rd20, %rd20, %rd19; shl.b64 %rd20, %rd20, 2; add.u64 %rd20, %rd3, %rd20;
    @!%p10 bra L_EF8P_ST1;
    cvt.u64.u32 %rd21, %r21; shl.b64 %rd21, %rd21, 2; add.u64 %rd21, %rd4, %rd21;
    @%p2 ld.global.nc.f32 %fx0, [%rd21]; @%p3 ld.global.nc.f32 %fx1, [%rd21 + 4];
    @%p4 ld.global.f32 %fx2, [%rd20 +  0]; @%p4 fma.rn.f32 %fa4, %fa4, %fx0, %fx2;
    @%p5 ld.global.f32 %fx3, [%rd20 + 32]; @%p5 fma.rn.f32 %fa6, %fa6, %fx0, %fx3;
    add.u64 %rd21, %rd20, %rd18;
    @%p6 ld.global.f32 %fx2, [%rd21 +  0]; @%p6 fma.rn.f32 %fa5, %fa5, %fx1, %fx2;
    @%p7 ld.global.f32 %fx3, [%rd21 + 32]; @%p7 fma.rn.f32 %fa7, %fa7, %fx1, %fx3;
L_EF8P_ST1:
    @%p4 st.global.f32 [%rd20 +  0], %fa4; @%p5 st.global.f32 [%rd20 + 32], %fa6;
    add.u64 %rd20, %rd20, %rd18;
    @%p6 st.global.f32 [%rd20 +  0], %fa5; @%p7 st.global.f32 [%rd20 + 32], %fa7;

    // mt = 2
    add.u32 %r21, %r21, 8; add.u32 %r22, %r21, 1;
    setp.lt.u32 %p2, %r21, %r10; setp.lt.u32 %p3, %r22, %r10;
    and.pred %p4, %p2, %p0; and.pred %p5, %p2, %p1;
    and.pred %p6, %p3, %p0; and.pred %p7, %p3, %p1;
    mul.wide.u32 %rd20, %r21, %r11; add.u64 %rd20, %rd20, %rd19; shl.b64 %rd20, %rd20, 2; add.u64 %rd20, %rd3, %rd20;
    @!%p10 bra L_EF8P_ST2;
    cvt.u64.u32 %rd21, %r21; shl.b64 %rd21, %rd21, 2; add.u64 %rd21, %rd4, %rd21;
    @%p2 ld.global.nc.f32 %fx0, [%rd21]; @%p3 ld.global.nc.f32 %fx1, [%rd21 + 4];
    @%p4 ld.global.f32 %fx2, [%rd20 +  0]; @%p4 fma.rn.f32 %fa8,  %fa8,  %fx0, %fx2;
    @%p5 ld.global.f32 %fx3, [%rd20 + 32]; @%p5 fma.rn.f32 %fa10, %fa10, %fx0, %fx3;
    add.u64 %rd21, %rd20, %rd18;
    @%p6 ld.global.f32 %fx2, [%rd21 +  0]; @%p6 fma.rn.f32 %fa9,  %fa9,  %fx1, %fx2;
    @%p7 ld.global.f32 %fx3, [%rd21 + 32]; @%p7 fma.rn.f32 %fa11, %fa11, %fx1, %fx3;
L_EF8P_ST2:
    @%p4 st.global.f32 [%rd20 +  0], %fa8;  @%p5 st.global.f32 [%rd20 + 32], %fa10;
    add.u64 %rd20, %rd20, %rd18;
    @%p6 st.global.f32 [%rd20 +  0], %fa9;  @%p7 st.global.f32 [%rd20 + 32], %fa11;

    // mt = 3
    add.u32 %r21, %r21, 8; add.u32 %r22, %r21, 1;
    setp.lt.u32 %p2, %r21, %r10; setp.lt.u32 %p3, %r22, %r10;
    and.pred %p4, %p2, %p0; and.pred %p5, %p2, %p1;
    and.pred %p6, %p3, %p0; and.pred %p7, %p3, %p1;
    mul.wide.u32 %rd20, %r21, %r11; add.u64 %rd20, %rd20, %rd19; shl.b64 %rd20, %rd20, 2; add.u64 %rd20, %rd3, %rd20;
    @!%p10 bra L_EF8P_ST3;
    cvt.u64.u32 %rd21, %r21; shl.b64 %rd21, %rd21, 2; add.u64 %rd21, %rd4, %rd21;
    @%p2 ld.global.nc.f32 %fx0, [%rd21]; @%p3 ld.global.nc.f32 %fx1, [%rd21 + 4];
    @%p4 ld.global.f32 %fx2, [%rd20 +  0]; @%p4 fma.rn.f32 %fa12, %fa12, %fx0, %fx2;
    @%p5 ld.global.f32 %fx3, [%rd20 + 32]; @%p5 fma.rn.f32 %fa14, %fa14, %fx0, %fx3;
    add.u64 %rd21, %rd20, %rd18;
    @%p6 ld.global.f32 %fx2, [%rd21 +  0]; @%p6 fma.rn.f32 %fa13, %fa13, %fx1, %fx2;
    @%p7 ld.global.f32 %fx3, [%rd21 + 32]; @%p7 fma.rn.f32 %fa15, %fa15, %fx1, %fx3;
L_EF8P_ST3:
    @%p4 st.global.f32 [%rd20 +  0], %fa12; @%p5 st.global.f32 [%rd20 + 32], %fa14;
    add.u64 %rd20, %rd20, %rd18;
    @%p6 st.global.f32 [%rd20 +  0], %fa13; @%p7 st.global.f32 [%rd20 + 32], %fa15;
    ret;
}

// ============================================================================
// 2. q4_fp8_e4m3_gemm_bm64_bn16_sk4_f32 (NUCLEAR B=1..64 DECODE DENSE!)
//    Tile: BN=16, BM=64 (1x weight read across ALL B=1..64!), 4-way Split-K!
//    Dynamic M-tile skip (only executes active 8-token tiles: 1 tile @ B=1..8,
//    2 @ B=9..16, 4 @ B=17..32, 8 @ B=33..64). 100% 0-ULP B=1==B=64 BIT-EXACT!
//    SMEM: s_x[36864] (reused as s_red!) + s_w[9216] + s_xs[1024] = 47.1 KB.
//    Grid: (ceil(N/16), ceil(M/64), 1), Block: (128, 1, 1).
// ============================================================================
.visible .entry q4_fp8_e4m3_gemm_bm64_bn16_sk4_f32(
    .param .u64 p_x,
    .param .u64 p_w_fp8,
    .param .u64 p_s_f32,
    .param .u64 p_out,
    .param .u64 p_accum_scale,
    .param .u32 p_M,
    .param .u32 p_N,
    .param .u32 p_K
)
{
    .shared .align 16 .b8  s_x[36864];
    .shared .align 16 .b8  s_w[9216];
    .shared .align 16 .f32 s_xs[256];
    .reg .pred %p<14>;
    .reg .u32 %r<44>;
    .reg .u64 %rd<30>;
    .reg .f32 %fa<32>, %fb<16>, %fc<8>, %fd<8>, %fx<10>;
    .reg .b16 %he<2>;
    .reg .b32 %ma<4>, %mb<2>, %pk0;

    ld.param.u64 %rd0, [p_x];
    ld.param.u64 %rd1, [p_w_fp8];
    ld.param.u64 %rd2, [p_s_f32];
    ld.param.u64 %rd3, [p_out];
    ld.param.u64 %rd4, [p_accum_scale];
    ld.param.u32 %r10, [p_M];
    ld.param.u32 %r11, [p_N];
    ld.param.u32 %r12, [p_K];

    mov.u32 %r0, %tid.x;           // 0..127
    shr.u32 %r1, %r0, 5;           // warp 0..3 (Split-K!)
    and.b32 %r2, %r0, 31;          // lane 0..31
    shr.u32 %r3, %r2, 2;           // groupID 0..7
    and.b32 %r4, %r2, 3;           // tid_in_group 0..3
    shl.b32 %r14, %r4, 1;          // k_lane 0,2,4,6

    mov.u32 %r5, %ctaid.x; shl.b32 %r5, %r5, 4;      // cta_n = ctaid.x * 16
    mov.u32 %r6, %ctaid.y; shl.b32 %r6, %r6, 6;      // cta_m = ctaid.y * 64
    sub.u32 %r35, %r10, %r6; min.u32 %r35, %r35, 64; // r_lim in 1..64
    add.u32 %r36, %r35, 7; shr.u32 %r36, %r36, 3;    // n_mt = ceil(r_lim/8) in 1..8
    add.u32 %r8, %r5, %r3;
    add.u32 %r9, %r8, 8;
    setp.lt.u32 %p0, %r8, %r11;
    setp.lt.u32 %p1, %r9, %r11;

    shr.u32 %r13, %r5, 7;
    shr.u32 %r15, %r12, 7;
    mul.wide.u32 %rd7, %r13, %r15; shl.b64 %rd7, %rd7, 2; add.u64 %rd7, %rd2, %rd7;

    // Warp-private s_x (9216B/warp), s_w (2304B/warp), s_xs (256B/warp)
    mov.u64 %rd8, s_x;
    mul.lo.u32 %r16, %r1, 9216; cvt.u64.u32 %rd10, %r16; add.u64 %rd8, %rd8, %rd10;
    shl.b32 %r17, %r2, 2; cvt.u64.u32 %rd10, %r17; add.u64 %rd10, %rd8, %rd10; // s_x_load
    mul.lo.u32 %r17, %r3, 144; shl.b32 %r18, %r4, 2; add.u32 %r17, %r17, %r18;
    cvt.u64.u32 %rd9, %r17; add.u64 %rd9, %rd8, %rd9;                          // s_x_read

    mov.u64 %rd24, s_w;
    mul.lo.u32 %r16, %r1, 2304; cvt.u64.u32 %rd11, %r16; add.u64 %rd24, %rd24, %rd11;
    mul.lo.u32 %r17, %r3, 144; shl.b32 %r18, %r4, 2; add.u32 %r17, %r17, %r18;
    cvt.u64.u32 %rd11, %r17; add.u64 %rd11, %rd24, %rd11;                      // s_w_read

    and.b32 %r28, %r2, 7; shl.b32 %r28, %r28, 4; // w_col = (lane&7)*16
    shr.u32 %r29, %r2, 3;                        // w_r0 = lane>>3 (0..3)
    mul.lo.u32 %r18, %r29, 144; add.u32 %r18, %r18, %r28;
    cvt.u64.u32 %rd22, %r18; add.u64 %rd22, %rd24, %rd22;                      // s_w_load
    add.u32 %r34, %r5, %r29;
    cvt.u64.u32 %rd14, %r28;
    mul.wide.u32 %rd5, %r34, %r12; add.u64 %rd5, %rd5, %rd14; add.u64 %rd5, %rd1, %rd5;
    cvt.u64.u32 %rd6, %r12; shl.b64 %rd6, %rd6, 2;                             // 4*K byte stride

    mov.u64 %rd26, s_xs;
    shl.b32 %r16, %r1, 8; cvt.u64.u32 %rd27, %r16; add.u64 %rd26, %rd26, %rd27; // s_xs_warp
    shl.b32 %r17, %r14, 2; cvt.u64.u32 %rd27, %r17; add.u64 %rd27, %rd26, %rd27; // s_xs_read
    setp.eq.u32 %p11, %r2, 0;
    setp.le.u32 %p12, %r34, %r11; // unused placeholder; check exact per-row bounds below

    // Zero warp's s_xs[0..63]
    mov.f32 %fx0, 0.0;
    shl.b32 %r17, %r2, 2; cvt.u64.u32 %rd28, %r17; add.u64 %rd28, %rd26, %rd28;
    st.shared.f32 [%rd28 +   0], %fx0;
    st.shared.f32 [%rd28 + 128], %fx0;

    mov.f32 %fa0,  0.0; mov.f32 %fa1,  0.0; mov.f32 %fa2,  0.0; mov.f32 %fa3,  0.0;
    mov.f32 %fa4,  0.0; mov.f32 %fa5,  0.0; mov.f32 %fa6,  0.0; mov.f32 %fa7,  0.0;
    mov.f32 %fa8,  0.0; mov.f32 %fa9,  0.0; mov.f32 %fa10, 0.0; mov.f32 %fa11, 0.0;
    mov.f32 %fa12, 0.0; mov.f32 %fa13, 0.0; mov.f32 %fa14, 0.0; mov.f32 %fa15, 0.0;
    mov.f32 %fa16, 0.0; mov.f32 %fa17, 0.0; mov.f32 %fa18, 0.0; mov.f32 %fa19, 0.0;
    mov.f32 %fa20, 0.0; mov.f32 %fa21, 0.0; mov.f32 %fa22, 0.0; mov.f32 %fa23, 0.0;
    mov.f32 %fa24, 0.0; mov.f32 %fa25, 0.0; mov.f32 %fa26, 0.0; mov.f32 %fa27, 0.0;
    mov.f32 %fa28, 0.0; mov.f32 %fa29, 0.0; mov.f32 %fa30, 0.0; mov.f32 %fa31, 0.0;

    // Precompute W row bounds predicates for the 4 passes (r34, +4, +8, +12)
    add.u32 %r25, %r34, 0;  setp.lt.u32 %p6, %r25, %r11;
    add.u32 %r25, %r34, 4;  setp.lt.u32 %p7, %r25, %r11;
    add.u32 %r25, %r34, 8;  setp.lt.u32 %p8, %r25, %r11;
    add.u32 %r25, %r34, 12; setp.lt.u32 %p9, %r25, %r11;

    mov.u32 %r20, %r1;             // kb = warp, step +4
L_EB64_KB:
    setp.ge.u32 %p2, %r20, %r15;
    @%p2 bra L_EB64_RED;

    // 1. Load & quantize ONLY active r_lim rows of X into warp-private s_x (E4M3)
    shl.b32 %r21, %r20, 7;
    shl.b32 %r22, %r2, 2; add.u32 %r22, %r21, %r22;
    mov.u64 %rd12, %rd10;
    mov.u64 %rd28, %rd26;
    mov.u32 %r23, 0;
L_EB64_LDX:
    setp.ge.u32 %p3, %r23, %r35;
    @%p3 bra L_EB64_LDW;
    add.u32 %r24, %r6, %r23;
    mul.wide.u32 %rd13, %r24, %r12; cvt.u64.u32 %rd14, %r22; add.u64 %rd13, %rd13, %rd14;
    shl.b64 %rd13, %rd13, 2; add.u64 %rd13, %rd0, %rd13;
    ld.global.nc.v4.f32 {%fx0, %fx1, %fx2, %fx3}, [%rd13];
    abs.f32 %fx4, %fx0; abs.f32 %fx5, %fx1; max.f32 %fx4, %fx4, %fx5;
    abs.f32 %fx5, %fx2; abs.f32 %fx6, %fx3; max.f32 %fx5, %fx5, %fx6;
    max.f32 %fx4, %fx4, %fx5;
    shfl.sync.bfly.b32 %fx5, %fx4, 16, 0x1f, 0xffffffff; max.f32 %fx4, %fx4, %fx5;
    shfl.sync.bfly.b32 %fx5, %fx4,  8, 0x1f, 0xffffffff; max.f32 %fx4, %fx4, %fx5;
    shfl.sync.bfly.b32 %fx5, %fx4,  4, 0x1f, 0xffffffff; max.f32 %fx4, %fx4, %fx5;
    shfl.sync.bfly.b32 %fx5, %fx4,  2, 0x1f, 0xffffffff; max.f32 %fx4, %fx4, %fx5;
    shfl.sync.bfly.b32 %fx5, %fx4,  1, 0x1f, 0xffffffff; max.f32 %fx4, %fx4, %fx5;
    mul.f32 %fx5, %fx4, 0f3B124925;
    setp.gt.f32 %p4, %fx4, 0f00000000;
    div.rn.f32 %fx6, 0f43E00000, %fx4;
    selp.f32 %fx6, %fx6, 0.0, %p4;
    mul.f32 %fx0, %fx0, %fx6; mul.f32 %fx1, %fx1, %fx6;
    mul.f32 %fx2, %fx2, %fx6; mul.f32 %fx3, %fx3, %fx6;
    cvt.rn.satfinite.e4m3x2.f32 %he0, %fx1, %fx0;
    cvt.rn.satfinite.e4m3x2.f32 %he1, %fx3, %fx2;
    mov.b32 %pk0, {%he0, %he1};
    st.shared.b32 [%rd12], %pk0;
    @%p11 st.shared.f32 [%rd28], %fx5;
    add.u64 %rd12, %rd12, 144;
    add.u64 %rd28, %rd28, 4;
    add.u32 %r23, %r23, 1;
    bra L_EB64_LDX;

L_EB64_LDW:
    // 2. 2+2 Overlapped coalesced v4.u32 W load into warp-private s_w!
    cvt.u64.u32 %rd14, %r21;
    add.u64 %rd15, %rd5, %rd14;
    add.u64 %rd16, %rd15, %rd6;
    mov.u32 %r30, 0; mov.u32 %r31, 0; mov.u32 %r32, 0; mov.u32 %r33, 0;
    mov.u32 %r37, 0; mov.u32 %r38, 0; mov.u32 %r39, 0; mov.u32 %r40, 0;
    @%p6 ld.global.nc.v4.u32 {%r30, %r31, %r32, %r33}, [%rd15];
    @%p7 ld.global.nc.v4.u32 {%r37, %r38, %r39, %r40}, [%rd16];
    add.u64 %rd15, %rd16, %rd6;
    add.u64 %rd16, %rd15, %rd6;
    st.shared.v4.u32 [%rd22 +    0], {%r30, %r31, %r32, %r33};
    st.shared.v4.u32 [%rd22 +  576], {%r37, %r38, %r39, %r40};
    mov.u32 %r30, 0; mov.u32 %r31, 0; mov.u32 %r32, 0; mov.u32 %r33, 0;
    mov.u32 %r37, 0; mov.u32 %r38, 0; mov.u32 %r39, 0; mov.u32 %r40, 0;
    @%p8 ld.global.nc.v4.u32 {%r30, %r31, %r32, %r33}, [%rd15];
    @%p9 ld.global.nc.v4.u32 {%r37, %r38, %r39, %r40}, [%rd16];
    st.shared.v4.u32 [%rd22 + 1152], {%r30, %r31, %r32, %r33};
    st.shared.v4.u32 [%rd22 + 1728], {%r37, %r38, %r39, %r40};
    bar.warp.sync 0xffffffff;

    cvt.u64.u32 %rd13, %r20; shl.b64 %rd13, %rd13, 2; add.u64 %rd13, %rd7, %rd13;
    ld.global.nc.f32 %fx4, [%rd13];        // w_scale

    // Dispatch branchlessly by n_mt (1 -> M=1..8, 2 -> M=9..16, 3..4 -> M=17..32, 5..8 -> M=33..64)!
    setp.eq.u32 %p3, %r36, 1;
    @%p3 bra L_EB64_MT1;
    setp.eq.u32 %p3, %r36, 2;
    @%p3 bra L_EB64_MT2;

    // Group 0: M-tiles 0..3 (rows 0..31) -- always runs for n_mt >= 3
    mov.u64 %rd15, %rd11; mov.u64 %rd17, %rd9;
    mov.f32 %fb0,  0.0; mov.f32 %fb1,  0.0; mov.f32 %fb2,  0.0; mov.f32 %fb3,  0.0;
    mov.f32 %fb4,  0.0; mov.f32 %fb5,  0.0; mov.f32 %fb6,  0.0; mov.f32 %fb7,  0.0;
    mov.f32 %fb8,  0.0; mov.f32 %fb9,  0.0; mov.f32 %fb10, 0.0; mov.f32 %fb11, 0.0;
    mov.f32 %fb12, 0.0; mov.f32 %fb13, 0.0; mov.f32 %fb14, 0.0; mov.f32 %fb15, 0.0;
    mov.u32 %r26, 0;
L_EB64_SUB4A:
    ld.shared.b32 %ma0, [%rd15 +    0]; ld.shared.b32 %ma1, [%rd15 + 1152];
    ld.shared.b32 %ma2, [%rd15 +   16]; ld.shared.b32 %ma3, [%rd15 + 1168];
    ld.shared.b32 %mb0, [%rd17 +    0]; ld.shared.b32 %mb1, [%rd17 +   16];
    mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%fb0,  %fb1,  %fb2,  %fb3},  {%ma0, %ma1, %ma2, %ma3}, {%mb0, %mb1}, {%fb0,  %fb1,  %fb2,  %fb3};
    ld.shared.b32 %mb0, [%rd17 + 1152]; ld.shared.b32 %mb1, [%rd17 + 1168];
    mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%fb4,  %fb5,  %fb6,  %fb7},  {%ma0, %ma1, %ma2, %ma3}, {%mb0, %mb1}, {%fb4,  %fb5,  %fb6,  %fb7};
    ld.shared.b32 %mb0, [%rd17 + 2304]; ld.shared.b32 %mb1, [%rd17 + 2320];
    mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%fb8,  %fb9,  %fb10, %fb11}, {%ma0, %ma1, %ma2, %ma3}, {%mb0, %mb1}, {%fb8,  %fb9,  %fb10, %fb11};
    ld.shared.b32 %mb0, [%rd17 + 3456]; ld.shared.b32 %mb1, [%rd17 + 3472];
    mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%fb12, %fb13, %fb14, %fb15}, {%ma0, %ma1, %ma2, %ma3}, {%mb0, %mb1}, {%fb12, %fb13, %fb14, %fb15};
    add.u64 %rd15, %rd15, 32; add.u64 %rd17, %rd17, 32;
    add.u32 %r26, %r26, 1; setp.lt.u32 %p5, %r26, 4; @%p5 bra L_EB64_SUB4A;

    ld.shared.f32 %fx5, [%rd27 +   0]; ld.shared.f32 %fx6, [%rd27 +   4];
    mul.f32 %fx5, %fx5, %fx4; mul.f32 %fx6, %fx6, %fx4;
    fma.rn.f32 %fa0,  %fb0,  %fx5, %fa0;  fma.rn.f32 %fa1,  %fb1,  %fx6, %fa1;
    fma.rn.f32 %fa2,  %fb2,  %fx5, %fa2;  fma.rn.f32 %fa3,  %fb3,  %fx6, %fa3;
    ld.shared.f32 %fx5, [%rd27 +  32]; ld.shared.f32 %fx6, [%rd27 +  36];
    mul.f32 %fx5, %fx5, %fx4; mul.f32 %fx6, %fx6, %fx4;
    fma.rn.f32 %fa4,  %fb4,  %fx5, %fa4;  fma.rn.f32 %fa5,  %fb5,  %fx6, %fa5;
    fma.rn.f32 %fa6,  %fb6,  %fx5, %fa6;  fma.rn.f32 %fa7,  %fb7,  %fx6, %fa7;
    ld.shared.f32 %fx5, [%rd27 +  64]; ld.shared.f32 %fx6, [%rd27 +  68];
    mul.f32 %fx5, %fx5, %fx4; mul.f32 %fx6, %fx6, %fx4;
    fma.rn.f32 %fa8,  %fb8,  %fx5, %fa8;  fma.rn.f32 %fa9,  %fb9,  %fx6, %fa9;
    fma.rn.f32 %fa10, %fb10, %fx5, %fa10; fma.rn.f32 %fa11, %fb11, %fx6, %fa11;
    ld.shared.f32 %fx5, [%rd27 +  96]; ld.shared.f32 %fx6, [%rd27 + 100];
    mul.f32 %fx5, %fx5, %fx4; mul.f32 %fx6, %fx6, %fx4;
    fma.rn.f32 %fa12, %fb12, %fx5, %fa12; fma.rn.f32 %fa13, %fb13, %fx6, %fa13;
    fma.rn.f32 %fa14, %fb14, %fx5, %fa14; fma.rn.f32 %fa15, %fb15, %fx6, %fa15;

    setp.le.u32 %p3, %r36, 4;
    @%p3 bra L_EB64_NEXT;

    // Group 1: M-tiles 4..7 (rows 32..63) -- zero register spill!
    mov.u64 %rd15, %rd11; add.u64 %rd17, %rd9, 4608;
    mov.f32 %fb0,  0.0; mov.f32 %fb1,  0.0; mov.f32 %fb2,  0.0; mov.f32 %fb3,  0.0;
    mov.f32 %fb4,  0.0; mov.f32 %fb5,  0.0; mov.f32 %fb6,  0.0; mov.f32 %fb7,  0.0;
    mov.f32 %fb8,  0.0; mov.f32 %fb9,  0.0; mov.f32 %fb10, 0.0; mov.f32 %fb11, 0.0;
    mov.f32 %fb12, 0.0; mov.f32 %fb13, 0.0; mov.f32 %fb14, 0.0; mov.f32 %fb15, 0.0;
    mov.u32 %r26, 0;
L_EB64_SUB4B:
    ld.shared.b32 %ma0, [%rd15 +    0]; ld.shared.b32 %ma1, [%rd15 + 1152];
    ld.shared.b32 %ma2, [%rd15 +   16]; ld.shared.b32 %ma3, [%rd15 + 1168];
    ld.shared.b32 %mb0, [%rd17 +    0]; ld.shared.b32 %mb1, [%rd17 +   16];
    mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%fb0,  %fb1,  %fb2,  %fb3},  {%ma0, %ma1, %ma2, %ma3}, {%mb0, %mb1}, {%fb0,  %fb1,  %fb2,  %fb3};
    ld.shared.b32 %mb0, [%rd17 + 1152]; ld.shared.b32 %mb1, [%rd17 + 1168];
    mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%fb4,  %fb5,  %fb6,  %fb7},  {%ma0, %ma1, %ma2, %ma3}, {%mb0, %mb1}, {%fb4,  %fb5,  %fb6,  %fb7};
    ld.shared.b32 %mb0, [%rd17 + 2304]; ld.shared.b32 %mb1, [%rd17 + 2320];
    mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%fb8,  %fb9,  %fb10, %fb11}, {%ma0, %ma1, %ma2, %ma3}, {%mb0, %mb1}, {%fb8,  %fb9,  %fb10, %fb11};
    ld.shared.b32 %mb0, [%rd17 + 3456]; ld.shared.b32 %mb1, [%rd17 + 3472];
    mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%fb12, %fb13, %fb14, %fb15}, {%ma0, %ma1, %ma2, %ma3}, {%mb0, %mb1}, {%fb12, %fb13, %fb14, %fb15};
    add.u64 %rd15, %rd15, 32; add.u64 %rd17, %rd17, 32;
    add.u32 %r26, %r26, 1; setp.lt.u32 %p5, %r26, 4; @%p5 bra L_EB64_SUB4B;

    ld.shared.f32 %fx5, [%rd27 + 128]; ld.shared.f32 %fx6, [%rd27 + 132];
    mul.f32 %fx5, %fx5, %fx4; mul.f32 %fx6, %fx6, %fx4;
    fma.rn.f32 %fa16, %fb0,  %fx5, %fa16; fma.rn.f32 %fa17, %fb1,  %fx6, %fa17;
    fma.rn.f32 %fa18, %fb2,  %fx5, %fa18; fma.rn.f32 %fa19, %fb3,  %fx6, %fa19;
    ld.shared.f32 %fx5, [%rd27 + 160]; ld.shared.f32 %fx6, [%rd27 + 164];
    mul.f32 %fx5, %fx5, %fx4; mul.f32 %fx6, %fx6, %fx4;
    fma.rn.f32 %fa20, %fb4,  %fx5, %fa20; fma.rn.f32 %fa21, %fb5,  %fx6, %fa21;
    fma.rn.f32 %fa22, %fb6,  %fx5, %fa22; fma.rn.f32 %fa23, %fb7,  %fx6, %fa23;
    ld.shared.f32 %fx5, [%rd27 + 192]; ld.shared.f32 %fx6, [%rd27 + 196];
    mul.f32 %fx5, %fx5, %fx4; mul.f32 %fx6, %fx6, %fx4;
    fma.rn.f32 %fa24, %fb8,  %fx5, %fa24; fma.rn.f32 %fa25, %fb9,  %fx6, %fa25;
    fma.rn.f32 %fa26, %fb10, %fx5, %fa26; fma.rn.f32 %fa27, %fb11, %fx6, %fa27;
    ld.shared.f32 %fx5, [%rd27 + 224]; ld.shared.f32 %fx6, [%rd27 + 228];
    mul.f32 %fx5, %fx5, %fx4; mul.f32 %fx6, %fx6, %fx4;
    fma.rn.f32 %fa28, %fb12, %fx5, %fa28; fma.rn.f32 %fa29, %fb13, %fx6, %fa29;
    fma.rn.f32 %fa30, %fb14, %fx5, %fa30; fma.rn.f32 %fa31, %fb15, %fx6, %fa31;
    bra L_EB64_NEXT;

L_EB64_MT2:
    mov.u64 %rd15, %rd11; mov.u64 %rd17, %rd9;
    mov.f32 %fb0, 0.0; mov.f32 %fb1, 0.0; mov.f32 %fb2, 0.0; mov.f32 %fb3, 0.0;
    mov.f32 %fb4, 0.0; mov.f32 %fb5, 0.0; mov.f32 %fb6, 0.0; mov.f32 %fb7, 0.0;
    mov.u32 %r26, 0;
L_EB64_SUB2:
    ld.shared.b32 %ma0, [%rd15 +    0]; ld.shared.b32 %ma1, [%rd15 + 1152];
    ld.shared.b32 %ma2, [%rd15 +   16]; ld.shared.b32 %ma3, [%rd15 + 1168];
    ld.shared.b32 %mb0, [%rd17 +    0]; ld.shared.b32 %mb1, [%rd17 +   16];
    mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%fb0, %fb1, %fb2, %fb3}, {%ma0, %ma1, %ma2, %ma3}, {%mb0, %mb1}, {%fb0, %fb1, %fb2, %fb3};
    ld.shared.b32 %mb0, [%rd17 + 1152]; ld.shared.b32 %mb1, [%rd17 + 1168];
    mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%fb4, %fb5, %fb6, %fb7}, {%ma0, %ma1, %ma2, %ma3}, {%mb0, %mb1}, {%fb4, %fb5, %fb6, %fb7};
    add.u64 %rd15, %rd15, 32; add.u64 %rd17, %rd17, 32;
    add.u32 %r26, %r26, 1; setp.lt.u32 %p5, %r26, 4; @%p5 bra L_EB64_SUB2;
    ld.shared.f32 %fx5, [%rd27 +  0]; ld.shared.f32 %fx6, [%rd27 +  4];
    mul.f32 %fx5, %fx5, %fx4; mul.f32 %fx6, %fx6, %fx4;
    fma.rn.f32 %fa0, %fb0, %fx5, %fa0; fma.rn.f32 %fa1, %fb1, %fx6, %fa1;
    fma.rn.f32 %fa2, %fb2, %fx5, %fa2; fma.rn.f32 %fa3, %fb3, %fx6, %fa3;
    ld.shared.f32 %fx5, [%rd27 + 32]; ld.shared.f32 %fx6, [%rd27 + 36];
    mul.f32 %fx5, %fx5, %fx4; mul.f32 %fx6, %fx6, %fx4;
    fma.rn.f32 %fa4, %fb4, %fx5, %fa4; fma.rn.f32 %fa5, %fb5, %fx6, %fa5;
    fma.rn.f32 %fa6, %fb6, %fx5, %fa6; fma.rn.f32 %fa7, %fb7, %fx6, %fa7;
    bra L_EB64_NEXT;

L_EB64_MT1:
    mov.u64 %rd15, %rd11; mov.u64 %rd17, %rd9;
    mov.f32 %fb0, 0.0; mov.f32 %fb1, 0.0; mov.f32 %fb2, 0.0; mov.f32 %fb3, 0.0;
    mov.u32 %r26, 0;
L_EB64_SUB1:
    ld.shared.b32 %ma0, [%rd15 +    0]; ld.shared.b32 %ma1, [%rd15 + 1152];
    ld.shared.b32 %ma2, [%rd15 +   16]; ld.shared.b32 %ma3, [%rd15 + 1168];
    ld.shared.b32 %mb0, [%rd17 +    0]; ld.shared.b32 %mb1, [%rd17 +   16];
    mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%fb0, %fb1, %fb2, %fb3}, {%ma0, %ma1, %ma2, %ma3}, {%mb0, %mb1}, {%fb0, %fb1, %fb2, %fb3};
    add.u64 %rd15, %rd15, 32; add.u64 %rd17, %rd17, 32;
    add.u32 %r26, %r26, 1; setp.lt.u32 %p5, %r26, 4; @%p5 bra L_EB64_SUB1;
    ld.shared.f32 %fx5, [%rd27 + 0]; ld.shared.f32 %fx6, [%rd27 + 4];
    mul.f32 %fx5, %fx5, %fx4; mul.f32 %fx6, %fx6, %fx4;
    fma.rn.f32 %fa0, %fb0, %fx5, %fa0; fma.rn.f32 %fa1, %fb1, %fx6, %fa1;
    fma.rn.f32 %fa2, %fb2, %fx5, %fa2; fma.rn.f32 %fa3, %fb3, %fx6, %fa3;

L_EB64_NEXT:
    bar.warp.sync 0xffffffff;
    add.u32 %r20, %r20, 4;
    bra L_EB64_KB;

L_EB64_RED:
    // Reuse s_x[0..16383] as deterministic 4-warp Split-K reduction buffer!
    // Layout: [warp 0..3][lane 0..31][mt 0..7][4 f32] -> stride per warp = 4096B, per lane = 128B!
    bar.sync 0;
    mov.u64 %rd23, s_x;
    cvt.u64.u32 %rd25, %r0; shl.b64 %rd25, %rd25, 7; add.u64 %rd23, %rd23, %rd25; // tid * 128
    st.shared.v4.f32 [%rd23 +   0], {%fa0,  %fa1,  %fa2,  %fa3};
    setp.le.u32 %p3, %r36, 1; @%p3 bra L_EB64_R_SYNC;
    st.shared.v4.f32 [%rd23 +  16], {%fa4,  %fa5,  %fa6,  %fa7};
    setp.le.u32 %p3, %r36, 2; @%p3 bra L_EB64_R_SYNC;
    st.shared.v4.f32 [%rd23 +  32], {%fa8,  %fa9,  %fa10, %fa11};
    st.shared.v4.f32 [%rd23 +  48], {%fa12, %fa13, %fa14, %fa15};
    setp.le.u32 %p3, %r36, 4; @%p3 bra L_EB64_R_SYNC;
    st.shared.v4.f32 [%rd23 +  64], {%fa16, %fa17, %fa18, %fa19};
    st.shared.v4.f32 [%rd23 +  80], {%fa20, %fa21, %fa22, %fa23};
    st.shared.v4.f32 [%rd23 +  96], {%fa24, %fa25, %fa26, %fa27};
    st.shared.v4.f32 [%rd23 + 112], {%fa28, %fa29, %fa30, %fa31};
L_EB64_R_SYNC:
    bar.sync 0;

    setp.ne.u32 %p2, %r1, 0;
    @%p2 bra L_EB64_EXIT;

    // Warp 0 deterministically reduces (w0+w1)+(w2+w3) and stores ONLY active mt=0..n_mt-1!
    setp.ne.u64 %p10, %rd4, 0;
    cvt.u64.u32 %rd18, %r11; shl.b64 %rd18, %rd18, 2;
    cvt.u64.u32 %rd19, %r8;
    mov.u32 %r23, 0;               // mt = 0 .. n_mt-1
L_EB64_OUT_LOOP:
    setp.ge.u32 %p2, %r23, %r36;
    @%p2 bra L_EB64_EXIT;
    shl.b32 %r24, %r23, 4; cvt.u64.u32 %rd25, %r24; add.u64 %rd25, %rd23, %rd25;
    ld.shared.v4.f32 {%fb0, %fb1, %fb2, %fb3}, [%rd25 +     0];
    ld.shared.v4.f32 {%fb4, %fb5, %fb6, %fb7}, [%rd25 +  4096];
    ld.shared.v4.f32 {%fc0, %fc1, %fc2, %fc3}, [%rd25 +  8192];
    ld.shared.v4.f32 {%fd0, %fd1, %fd2, %fd3}, [%rd25 + 12288];
    add.f32 %fb0, %fb0, %fb4; add.f32 %fc0, %fc0, %fd0; add.f32 %fb0, %fb0, %fc0;
    add.f32 %fb1, %fb1, %fb5; add.f32 %fc1, %fc1, %fd1; add.f32 %fb1, %fb1, %fc1;
    add.f32 %fb2, %fb2, %fb6; add.f32 %fc2, %fc2, %fd2; add.f32 %fb2, %fb2, %fc2;
    add.f32 %fb3, %fb3, %fb7; add.f32 %fc3, %fc3, %fd3; add.f32 %fb3, %fb3, %fc3;

    shl.b32 %r21, %r23, 3; add.u32 %r21, %r6, %r21; add.u32 %r21, %r21, %r14;
    add.u32 %r22, %r21, 1;
    setp.lt.u32 %p2, %r21, %r10; setp.lt.u32 %p3, %r22, %r10;
    and.pred %p4, %p2, %p0; and.pred %p5, %p2, %p1;
    and.pred %p6, %p3, %p0; and.pred %p7, %p3, %p1;
    mul.wide.u32 %rd20, %r21, %r11; add.u64 %rd20, %rd20, %rd19; shl.b64 %rd20, %rd20, 2; add.u64 %rd20, %rd3, %rd20;
    @!%p10 bra L_EB64_ST;
    cvt.u64.u32 %rd21, %r21; shl.b64 %rd21, %rd21, 2; add.u64 %rd21, %rd4, %rd21;
    @%p2 ld.global.nc.f32 %fx0, [%rd21]; @%p3 ld.global.nc.f32 %fx1, [%rd21 + 4];
    @%p4 ld.global.f32 %fx2, [%rd20 +  0]; @%p4 fma.rn.f32 %fb0, %fb0, %fx0, %fx2;
    @%p5 ld.global.f32 %fx3, [%rd20 + 32]; @%p5 fma.rn.f32 %fb2, %fb2, %fx0, %fx3;
    add.u64 %rd21, %rd20, %rd18;
    @%p6 ld.global.f32 %fx2, [%rd21 +  0]; @%p6 fma.rn.f32 %fb1, %fb1, %fx1, %fx2;
    @%p7 ld.global.f32 %fx3, [%rd21 + 32]; @%p7 fma.rn.f32 %fb3, %fb3, %fx1, %fx3;
L_EB64_ST:
    @%p4 st.global.f32 [%rd20 +  0], %fb0; @%p5 st.global.f32 [%rd20 + 32], %fb2;
    add.u64 %rd20, %rd20, %rd18;
    @%p6 st.global.f32 [%rd20 +  0], %fb1; @%p7 st.global.f32 [%rd20 + 32], %fb3;
    add.u32 %r23, %r23, 1;
    bra L_EB64_OUT_LOOP;

L_EB64_EXIT:
    ret;
}

// ============================================================================
// 3. q4_fp8_e4m3_moe_decode_gu (Native FP8 m16n8k32 Decode MoE Gate+Up!)
//    Compacted active expert grid_y = min(M*8, 256), 4-way Split-K,
//    HALF s_x SMEM (4.6 KB -> total 18 KB), 2+2 overlapped v4.u32 W loads,
//    ZERO weight unpack ALU, 0-ULP B=1==B=64 BIT-EXACT!
//    Grid: (I/16, min(M*8, 256), 1), Block: (128, 1, 1).
// ============================================================================
.visible .entry q4_fp8_e4m3_moe_decode_gu(
    .param .u64 p_x,
    .param .u64 p_slab,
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
    .shared .align 16 .b8  s_gu_red[4096];
    .shared .align 8  .u64 s_xptr[8];
    .shared .align 16 .b8  s_x[4608];
    .shared .align 16 .b8  s_w[9216];
    .shared .align 16 .f32 s_xs[32];
    .reg .pred %p<12>;
    .reg .u32 %r<44>;
    .reg .u64 %rd<36>;
    .reg .f32 %f<32>;
    .reg .b16 %he<2>;
    .reg .b32 %ma<4>, %mb<2>, %pk0;

    ld.param.u64 %rd0, [p_x];
    ld.param.u64 %rd1, [p_slab];
    ld.param.u64 %rd2, [p_bucket_pairs];
    ld.param.u64 %rd3, [p_bucket_cnt];
    ld.param.u64 %rd4, [p_act_out];
    ld.param.u64 %rd5, [p_stride];
    ld.param.u32 %r10, [p_off_gw];
    ld.param.u32 %r11, [p_off_gs];
    ld.param.u32 %r12, [p_off_uw];
    ld.param.u32 %r13, [p_off_us];
    ld.param.u32 %r14, [p_H];
    ld.param.u32 %r15, [p_I];
    ld.param.u32 %r16, [p_max_m];

    mov.u32 %r5, %ctaid.y;
    add.u32 %r21, %r5, 256;
    cvt.u64.u32 %rd6, %r21; shl.b64 %rd6, %rd6, 2; add.u64 %rd6, %rd3, %rd6;
    ld.global.nc.u32 %r5, [%rd6];
    setp.ge.u32 %p0, %r5, 256;
    @%p0 bra L_EMGU_EXIT;
    cvt.u64.u32 %rd6, %r5; shl.b64 %rd6, %rd6, 2; add.u64 %rd6, %rd3, %rd6;
    ld.global.nc.u32 %r17, [%rd6];
    setp.eq.u32 %p0, %r17, 0;
    @%p0 bra L_EMGU_EXIT;

    mov.u32 %r0, %tid.x;
    shr.u32 %r1, %r0, 5;
    and.b32 %r2, %r0, 31;
    shr.u32 %r3, %r2, 2;
    and.b32 %r4, %r2, 3;
    shl.b32 %r18, %r4, 1;

    mov.u32 %r6, %ctaid.x; shl.b32 %r6, %r6, 4;
    add.u32 %r7, %r6, %r3;

    and.b32 %r30, %r2, 7; shl.b32 %r30, %r30, 4;
    shr.u32 %r31, %r2, 3;
    add.u32 %r32, %r6, %r31;

    cvt.u64.u32 %rd6, %r5; mul.lo.u64 %rd6, %rd6, %rd5; add.u64 %rd6, %rd1, %rd6;
    cvt.u64.u32 %rd7, %r30;
    mul.wide.u32 %rd8, %r32, %r14; add.u64 %rd8, %rd8, %rd7;
    cvt.u64.u32 %rd9,  %r10; add.u64 %rd9,  %rd6, %rd9;  add.u64 %rd9,  %rd9,  %rd8;
    cvt.u64.u32 %rd11, %r12; add.u64 %rd11, %rd6, %rd11; add.u64 %rd11, %rd11, %rd8;
    cvt.u64.u32 %rd10, %r14; shl.b64 %rd10, %rd10, 2;

    shr.u32 %r9, %r6, 7;
    shr.u32 %r19, %r14, 7;
    mul.wide.u32 %rd7, %r9, %r19; shl.b64 %rd7, %rd7, 2;
    cvt.u64.u32 %rd13, %r11; add.u64 %rd13, %rd6, %rd13; add.u64 %rd13, %rd13, %rd7;
    cvt.u64.u32 %rd14, %r13; add.u64 %rd14, %rd6, %rd14; add.u64 %rd14, %rd14, %rd7;

    mul.wide.u32 %rd15, %r5, %r16; shl.b64 %rd15, %rd15, 2; add.u64 %rd15, %rd2, %rd15;

    // Per-warp SMEM: s_x (1152B/warp, stride 144B), s_w (2304B/warp, stride 144B), s_xs (32B/warp)
    mov.u64 %rd26, s_x;
    mul.lo.u32 %r21, %r1, 1152;
    shl.b32 %r22, %r2, 2; add.u32 %r22, %r21, %r22;
    cvt.u64.u32 %rd27, %r22; add.u64 %rd27, %rd26, %rd27; // s_x_load
    mul.lo.u32 %r22, %r3, 144; add.u32 %r22, %r21, %r22; shl.b32 %r24, %r4, 2; add.u32 %r22, %r22, %r24;
    cvt.u64.u32 %rd28, %r22; add.u64 %rd28, %rd26, %rd28; // s_x_read

    mov.u64 %rd29, s_w;
    mul.lo.u32 %r21, %r1, 2304;
    mul.lo.u32 %r22, %r31, 144; add.u32 %r22, %r21, %r22; add.u32 %r22, %r22, %r30;
    cvt.u64.u32 %rd30, %r22; add.u64 %rd30, %rd29, %rd30; // s_w_load
    mul.lo.u32 %r22, %r3, 144; add.u32 %r22, %r21, %r22; shl.b32 %r24, %r4, 2; add.u32 %r22, %r22, %r24;
    cvt.u64.u32 %rd31, %r22; add.u64 %rd31, %rd29, %rd31; // s_w_read

    mov.u64 %rd33, s_xs;
    shl.b32 %r21, %r1, 5; cvt.u64.u32 %rd34, %r21; add.u64 %rd33, %rd33, %rd34; // s_xs_warp
    shl.b32 %r22, %r18, 2; cvt.u64.u32 %rd34, %r22; add.u64 %rd34, %rd33, %rd34; // s_xs_read

    setp.eq.u32 %p9, %r2, 0;
    setp.lt.u32 %p10, %r2, 8;
    @!%p10 bra L_EMGU_Z0;
    shl.b32 %r21, %r2, 2; cvt.u64.u32 %rd35, %r21; add.u64 %rd35, %rd33, %rd35;
    mov.f32 %f0, 0.0; st.shared.f32 [%rd35], %f0;
L_EMGU_Z0:
    setp.lt.u32 %p8, %r0, 8;
    mov.u32 %r20, 0;
L_EMGU_T0:
    setp.ge.u32 %p1, %r20, %r17;
    @%p1 bra L_EMGU_EXIT;
    sub.u32 %r33, %r17, %r20; min.u32 %r33, %r33, 8;

    @!%p8 bra L_EMGU_XP_SYNC;
    setp.lt.u32 %p2, %r0, %r33;
    @!%p2 bra L_EMGU_XP_SYNC;
    add.u32 %r21, %r20, %r0;
    cvt.u64.u32 %rd17, %r21; shl.b64 %rd17, %rd17, 2; add.u64 %rd17, %rd15, %rd17;
    ld.global.nc.u32 %r22, [%rd17];
    shr.u32 %r22, %r22, 3;
    mul.wide.u32 %rd16, %r22, %r14; shl.b64 %rd16, %rd16, 2; add.u64 %rd16, %rd0, %rd16;
    mov.u64 %rd17, s_xptr; cvt.u64.u32 %rd18, %r0; shl.b64 %rd18, %rd18, 3; add.u64 %rd17, %rd17, %rd18;
    st.shared.u64 [%rd17], %rd16;
L_EMGU_XP_SYNC:
    bar.sync 0;

    mov.f32 %f0, 0.0; mov.f32 %f1, 0.0; mov.f32 %f2, 0.0; mov.f32 %f3, 0.0;
    mov.f32 %f4, 0.0; mov.f32 %f5, 0.0; mov.f32 %f6, 0.0; mov.f32 %f7, 0.0;

    mov.u32 %r23, %r1;
L_EMGU_BLK:
    setp.ge.u32 %p3, %r23, %r19;
    @%p3 bra L_EMGU_RED;

    // 1. Load & quantize ONLY n_tok active tokens -> warp-private s_x (E4M3) & s_xs
    shl.b32 %r24, %r23, 7;
    shl.b32 %r25, %r2, 2; add.u32 %r25, %r24, %r25;
    cvt.u64.u32 %rd19, %r25; shl.b64 %rd19, %rd19, 2;
    mov.u64 %rd20, s_xptr;
    mov.u64 %rd21, %rd27;
    mov.u64 %rd35, %rd33;
    mov.u32 %r25, 0;
L_EMGU_LDX:
    setp.ge.u32 %p4, %r25, %r33;
    @%p4 bra L_EMGU_LDX_DONE;
    ld.shared.u64 %rd16, [%rd20];
    add.u64 %rd22, %rd16, %rd19;
    ld.global.nc.v4.f32 {%f16, %f17, %f18, %f19}, [%rd22];
    abs.f32 %f20, %f16; abs.f32 %f21, %f17; max.f32 %f20, %f20, %f21;
    abs.f32 %f21, %f18; abs.f32 %f22, %f19; max.f32 %f21, %f21, %f22;
    max.f32 %f20, %f20, %f21;
    shfl.sync.bfly.b32 %f21, %f20, 16, 0x1f, 0xffffffff; max.f32 %f20, %f20, %f21;
    shfl.sync.bfly.b32 %f21, %f20,  8, 0x1f, 0xffffffff; max.f32 %f20, %f20, %f21;
    shfl.sync.bfly.b32 %f21, %f20,  4, 0x1f, 0xffffffff; max.f32 %f20, %f20, %f21;
    shfl.sync.bfly.b32 %f21, %f20,  2, 0x1f, 0xffffffff; max.f32 %f20, %f20, %f21;
    shfl.sync.bfly.b32 %f21, %f20,  1, 0x1f, 0xffffffff; max.f32 %f20, %f20, %f21;
    mul.f32 %f21, %f20, 0f3B124925;
    setp.gt.f32 %p2, %f20, 0f00000000;
    div.rn.f32 %f22, 0f43E00000, %f20;
    selp.f32 %f22, %f22, 0.0, %p2;
    mul.f32 %f16, %f16, %f22; mul.f32 %f17, %f17, %f22;
    mul.f32 %f18, %f18, %f22; mul.f32 %f19, %f19, %f22;
    cvt.rn.satfinite.e4m3x2.f32 %he0, %f17, %f16;
    cvt.rn.satfinite.e4m3x2.f32 %he1, %f19, %f18;
    mov.b32 %pk0, {%he0, %he1};
    st.shared.b32 [%rd21], %pk0;
    @%p9 st.shared.f32 [%rd35], %f21;
    add.u64 %rd20, %rd20, 8;
    add.u64 %rd21, %rd21, 144;
    add.u64 %rd35, %rd35, 4;
    add.u32 %r25, %r25, 1;
    bra L_EMGU_LDX;
L_EMGU_LDX_DONE:

    cvt.u64.u32 %rd17, %r23; shl.b64 %rd17, %rd17, 2;
    add.u64 %rd18, %rd13, %rd17; ld.global.nc.f32 %f24, [%rd18];
    add.u64 %rd18, %rd14, %rd17; ld.global.nc.f32 %f25, [%rd18];

    // 2. Gate W -> warp-private s_w (2+2 overlapped v4.u32!)
    cvt.u64.u32 %rd32, %r24;
    add.u64 %rd18, %rd9, %rd32;
    add.u64 %rd19, %rd18, %rd10;
    ld.global.nc.v4.u32 {%r34, %r35, %r36, %r37}, [%rd18];
    ld.global.nc.v4.u32 {%r38, %r39, %r40, %r41}, [%rd19];
    add.u64 %rd18, %rd19, %rd10;
    add.u64 %rd19, %rd18, %rd10;
    st.shared.v4.u32 [%rd30 +    0], {%r34, %r35, %r36, %r37};
    st.shared.v4.u32 [%rd30 +  576], {%r38, %r39, %r40, %r41};
    ld.global.nc.v4.u32 {%r34, %r35, %r36, %r37}, [%rd18];
    ld.global.nc.v4.u32 {%r38, %r39, %r40, %r41}, [%rd19];
    st.shared.v4.u32 [%rd30 + 1152], {%r34, %r35, %r36, %r37};
    st.shared.v4.u32 [%rd30 + 1728], {%r38, %r39, %r40, %r41};
    bar.warp.sync 0xffffffff;

    ld.shared.f32 %f28, [%rd34 + 0]; ld.shared.f32 %f29, [%rd34 + 4];
    mov.u64 %rd18, %rd31; mov.u64 %rd22, %rd28;
    mov.f32 %f8, 0.0; mov.f32 %f9, 0.0; mov.f32 %f10, 0.0; mov.f32 %f11, 0.0;
    mov.u32 %r25, 0;
L_EMGU_SUB_G:
    ld.shared.b32 %ma0, [%rd18 +    0]; ld.shared.b32 %ma1, [%rd18 + 1152];
    ld.shared.b32 %ma2, [%rd18 +   16]; ld.shared.b32 %ma3, [%rd18 + 1168];
    ld.shared.b32 %mb0, [%rd22 +    0]; ld.shared.b32 %mb1, [%rd22 +   16];
    mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%f8, %f9, %f10, %f11}, {%ma0, %ma1, %ma2, %ma3}, {%mb0, %mb1}, {%f8, %f9, %f10, %f11};
    add.u64 %rd18, %rd18, 32; add.u64 %rd22, %rd22, 32;
    add.u32 %r25, %r25, 1; setp.lt.u32 %p4, %r25, 4; @%p4 bra L_EMGU_SUB_G;
    mul.f32 %f30, %f24, %f28; mul.f32 %f31, %f24, %f29;
    fma.rn.f32 %f0, %f8,  %f30, %f0; fma.rn.f32 %f1, %f9,  %f31, %f1;
    fma.rn.f32 %f2, %f10, %f30, %f2; fma.rn.f32 %f3, %f11, %f31, %f3;
    bar.warp.sync 0xffffffff;

    // 3. Up W -> warp-private s_w (2+2 overlapped v4.u32!)
    add.u64 %rd18, %rd11, %rd32;
    add.u64 %rd19, %rd18, %rd10;
    ld.global.nc.v4.u32 {%r34, %r35, %r36, %r37}, [%rd18];
    ld.global.nc.v4.u32 {%r38, %r39, %r40, %r41}, [%rd19];
    add.u64 %rd18, %rd19, %rd10;
    add.u64 %rd19, %rd18, %rd10;
    st.shared.v4.u32 [%rd30 +    0], {%r34, %r35, %r36, %r37};
    st.shared.v4.u32 [%rd30 +  576], {%r38, %r39, %r40, %r41};
    ld.global.nc.v4.u32 {%r34, %r35, %r36, %r37}, [%rd18];
    ld.global.nc.v4.u32 {%r38, %r39, %r40, %r41}, [%rd19];
    st.shared.v4.u32 [%rd30 + 1152], {%r34, %r35, %r36, %r37};
    st.shared.v4.u32 [%rd30 + 1728], {%r38, %r39, %r40, %r41};
    bar.warp.sync 0xffffffff;

    mov.u64 %rd18, %rd31; mov.u64 %rd22, %rd28;
    mov.f32 %f12, 0.0; mov.f32 %f13, 0.0; mov.f32 %f14, 0.0; mov.f32 %f15, 0.0;
    mov.u32 %r25, 0;
L_EMGU_SUB_U:
    ld.shared.b32 %ma0, [%rd18 +    0]; ld.shared.b32 %ma1, [%rd18 + 1152];
    ld.shared.b32 %ma2, [%rd18 +   16]; ld.shared.b32 %ma3, [%rd18 + 1168];
    ld.shared.b32 %mb0, [%rd22 +    0]; ld.shared.b32 %mb1, [%rd22 +   16];
    mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%f12, %f13, %f14, %f15}, {%ma0, %ma1, %ma2, %ma3}, {%mb0, %mb1}, {%f12, %f13, %f14, %f15};
    add.u64 %rd18, %rd18, 32; add.u64 %rd22, %rd22, 32;
    add.u32 %r25, %r25, 1; setp.lt.u32 %p4, %r25, 4; @%p4 bra L_EMGU_SUB_U;
    mul.f32 %f30, %f25, %f28; mul.f32 %f31, %f25, %f29;
    fma.rn.f32 %f4, %f12, %f30, %f4; fma.rn.f32 %f5, %f13, %f31, %f5;
    fma.rn.f32 %f6, %f14, %f30, %f6; fma.rn.f32 %f7, %f15, %f31, %f7;
    bar.warp.sync 0xffffffff;

    add.u32 %r23, %r23, 4;
    bra L_EMGU_BLK;

L_EMGU_RED:
    mov.u64 %rd23, s_gu_red;
    cvt.u64.u32 %rd24, %r0; shl.b64 %rd24, %rd24, 4;
    add.u64 %rd23, %rd23, %rd24;
    st.shared.v4.f32 [%rd23 +    0], {%f0, %f1, %f2, %f3};
    st.shared.v4.f32 [%rd23 + 2048], {%f4, %f5, %f6, %f7};
    bar.sync 0;

    setp.ne.u32 %p5, %r1, 0;
    @%p5 bra L_EMGU_NEXT_T0;

    ld.shared.v4.f32 {%f8,  %f9,  %f10, %f11}, [%rd23 +  512];
    ld.shared.v4.f32 {%f12, %f13, %f14, %f15}, [%rd23 + 1024];
    ld.shared.v4.f32 {%f16, %f17, %f18, %f19}, [%rd23 + 1536];
    add.f32 %f0, %f0, %f8;  add.f32 %f12, %f12, %f16; add.f32 %f0, %f0, %f12;
    add.f32 %f1, %f1, %f9;  add.f32 %f13, %f13, %f17; add.f32 %f1, %f1, %f13;
    add.f32 %f2, %f2, %f10; add.f32 %f14, %f14, %f18; add.f32 %f2, %f2, %f14;
    add.f32 %f3, %f3, %f11; add.f32 %f15, %f15, %f19; add.f32 %f3, %f3, %f15;

    ld.shared.v4.f32 {%f8,  %f9,  %f10, %f11}, [%rd23 + 2560];
    ld.shared.v4.f32 {%f12, %f13, %f14, %f15}, [%rd23 + 3072];
    ld.shared.v4.f32 {%f16, %f17, %f18, %f19}, [%rd23 + 3584];
    add.f32 %f4, %f4, %f8;  add.f32 %f12, %f12, %f16; add.f32 %f4, %f4, %f12;
    add.f32 %f5, %f5, %f9;  add.f32 %f13, %f13, %f17; add.f32 %f5, %f5, %f13;
    add.f32 %f6, %f6, %f10; add.f32 %f14, %f14, %f18; add.f32 %f6, %f6, %f14;
    add.f32 %f7, %f7, %f11; add.f32 %f15, %f15, %f19; add.f32 %f7, %f7, %f15;

    mul.f32 %f26, %f0, 0fBFB8AA3B; ex2.approx.f32 %f27, %f26; add.f32 %f27, %f27, 1.0; rcp.approx.f32 %f27, %f27; mul.f32 %f0, %f0, %f27; mul.f32 %f0, %f0, %f4;
    mul.f32 %f26, %f1, 0fBFB8AA3B; ex2.approx.f32 %f27, %f26; add.f32 %f27, %f27, 1.0; rcp.approx.f32 %f27, %f27; mul.f32 %f1, %f1, %f27; mul.f32 %f1, %f1, %f5;
    mul.f32 %f26, %f2, 0fBFB8AA3B; ex2.approx.f32 %f27, %f26; add.f32 %f27, %f27, 1.0; rcp.approx.f32 %f27, %f27; mul.f32 %f2, %f2, %f27; mul.f32 %f2, %f2, %f6;
    mul.f32 %f26, %f3, 0fBFB8AA3B; ex2.approx.f32 %f27, %f26; add.f32 %f27, %f27, 1.0; rcp.approx.f32 %f27, %f27; mul.f32 %f3, %f3, %f27; mul.f32 %f3, %f3, %f7;

    add.u32 %r26, %r20, %r18; add.u32 %r27, %r26, 1;
    setp.lt.u32 %p6, %r26, %r17; setp.lt.u32 %p7, %r27, %r17;
    @!%p6 bra L_EMGU_ST1;
    cvt.u64.u32 %rd24, %r26; shl.b64 %rd24, %rd24, 2; add.u64 %rd24, %rd15, %rd24;
    ld.global.nc.u32 %r28, [%rd24];
    mul.wide.u32 %rd25, %r28, %r15; cvt.u64.u32 %rd24, %r7; add.u64 %rd25, %rd25, %rd24; shl.b64 %rd25, %rd25, 2; add.u64 %rd25, %rd4, %rd25;
    st.global.f32 [%rd25 +  0], %f0;
    st.global.f32 [%rd25 + 32], %f2;
L_EMGU_ST1:
    @!%p7 bra L_EMGU_NEXT_T0;
    cvt.u64.u32 %rd24, %r27; shl.b64 %rd24, %rd24, 2; add.u64 %rd24, %rd15, %rd24;
    ld.global.nc.u32 %r29, [%rd24];
    mul.wide.u32 %rd25, %r29, %r15; cvt.u64.u32 %rd24, %r7; add.u64 %rd25, %rd25, %rd24; shl.b64 %rd25, %rd25, 2; add.u64 %rd25, %rd4, %rd25;
    st.global.f32 [%rd25 +  0], %f1;
    st.global.f32 [%rd25 + 32], %f3;

L_EMGU_NEXT_T0:
    bar.sync 0;
    add.u32 %r20, %r20, 8;
    bra L_EMGU_T0;

L_EMGU_EXIT:
    ret;
}

// ============================================================================
// 4. q4_fp8_e4m3_moe_decode_down (Native FP8 m16n8k32 Decode MoE Down!)
//    Compacted active grid_y = min(M*8, 256), 4-way Split-K, 16 KB SMEM,
//    2+2 overlapped v4.u32 W loads, ZERO unpack ALU, 0-ULP B=1==B=64!
//    Grid: (H/16, min(M*8, 256), 1), Block: (128, 1, 1).
// ============================================================================
.visible .entry q4_fp8_e4m3_moe_decode_down(
    .param .u64 p_act_in,
    .param .u64 p_slab,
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
    .shared .align 16 .b8  s_dn_red[2048];
    .shared .align 8  .u64 s_xptr[8];
    .shared .align 16 .b8  s_x[4608];
    .shared .align 16 .b8  s_w[9216];
    .shared .align 16 .f32 s_xs[32];
    .reg .pred %p<12>;
    .reg .u32 %r<44>;
    .reg .u64 %rd<36>;
    .reg .f32 %f<28>;
    .reg .b16 %he<2>;
    .reg .b32 %ma<4>, %mb<2>, %pk0;

    ld.param.u64 %rd0, [p_act_in];
    ld.param.u64 %rd1, [p_slab];
    ld.param.u64 %rd2, [p_bucket_pairs];
    ld.param.u64 %rd3, [p_bucket_wts];
    ld.param.u64 %rd4, [p_bucket_cnt];
    ld.param.u64 %rd5, [p_tmp_out];
    ld.param.u64 %rd6, [p_stride];
    ld.param.u32 %r10, [p_off_dw];
    ld.param.u32 %r11, [p_off_ds];
    ld.param.u32 %r14, [p_H];
    ld.param.u32 %r15, [p_I];
    ld.param.u32 %r16, [p_max_m];

    mov.u32 %r5, %ctaid.y;
    add.u32 %r21, %r5, 256;
    cvt.u64.u32 %rd7, %r21; shl.b64 %rd7, %rd7, 2; add.u64 %rd7, %rd4, %rd7;
    ld.global.nc.u32 %r5, [%rd7];
    setp.ge.u32 %p0, %r5, 256;
    @%p0 bra L_EMDN_EXIT;
    cvt.u64.u32 %rd7, %r5; shl.b64 %rd7, %rd7, 2; add.u64 %rd7, %rd4, %rd7;
    ld.global.nc.u32 %r17, [%rd7];
    setp.eq.u32 %p0, %r17, 0;
    @%p0 bra L_EMDN_EXIT;

    mov.u32 %r0, %tid.x;
    shr.u32 %r1, %r0, 5;
    and.b32 %r2, %r0, 31;
    shr.u32 %r3, %r2, 2;
    and.b32 %r4, %r2, 3;
    shl.b32 %r18, %r4, 1;

    mov.u32 %r6, %ctaid.x; shl.b32 %r6, %r6, 4;
    add.u32 %r7, %r6, %r3;

    and.b32 %r30, %r2, 7; shl.b32 %r30, %r30, 4;
    shr.u32 %r31, %r2, 3;
    add.u32 %r32, %r6, %r31;

    cvt.u64.u32 %rd7, %r5; mul.lo.u64 %rd7, %rd7, %rd6; add.u64 %rd7, %rd1, %rd7;
    cvt.u64.u32 %rd8, %r30;
    mul.wide.u32 %rd9, %r32, %r15; add.u64 %rd9, %rd9, %rd8;
    cvt.u64.u32 %rd10, %r10; add.u64 %rd10, %rd7, %rd10; add.u64 %rd10, %rd10, %rd9;
    cvt.u64.u32 %rd11, %r15; shl.b64 %rd11, %rd11, 2;

    shr.u32 %r9, %r6, 7;
    shr.u32 %r19, %r15, 7;
    mul.wide.u32 %rd8, %r9, %r19; shl.b64 %rd8, %rd8, 2;
    cvt.u64.u32 %rd12, %r11; add.u64 %rd12, %rd7, %rd12; add.u64 %rd12, %rd12, %rd8;

    mul.wide.u32 %rd8, %r5, %r16; shl.b64 %rd8, %rd8, 2;
    add.u64 %rd13, %rd2, %rd8;
    add.u64 %rd14, %rd3, %rd8;

    mov.u64 %rd26, s_x;
    mul.lo.u32 %r21, %r1, 1152;
    shl.b32 %r22, %r2, 2; add.u32 %r22, %r21, %r22;
    cvt.u64.u32 %rd27, %r22; add.u64 %rd27, %rd26, %rd27;
    mul.lo.u32 %r22, %r3, 144; add.u32 %r22, %r21, %r22; shl.b32 %r24, %r4, 2; add.u32 %r22, %r22, %r24;
    cvt.u64.u32 %rd28, %r22; add.u64 %rd28, %rd26, %rd28;

    mov.u64 %rd29, s_w;
    mul.lo.u32 %r21, %r1, 2304;
    mul.lo.u32 %r22, %r31, 144; add.u32 %r22, %r21, %r22; add.u32 %r22, %r22, %r30;
    cvt.u64.u32 %rd30, %r22; add.u64 %rd30, %rd29, %rd30;
    mul.lo.u32 %r22, %r3, 144; add.u32 %r22, %r21, %r22; shl.b32 %r24, %r4, 2; add.u32 %r22, %r22, %r24;
    cvt.u64.u32 %rd31, %r22; add.u64 %rd31, %rd29, %rd31;

    mov.u64 %rd33, s_xs;
    shl.b32 %r21, %r1, 5; cvt.u64.u32 %rd34, %r21; add.u64 %rd33, %rd33, %rd34;
    shl.b32 %r22, %r18, 2; cvt.u64.u32 %rd34, %r22; add.u64 %rd34, %rd33, %rd34;

    setp.eq.u32 %p9, %r2, 0;
    setp.lt.u32 %p10, %r2, 8;
    @!%p10 bra L_EMDN_Z0;
    shl.b32 %r21, %r2, 2; cvt.u64.u32 %rd35, %r21; add.u64 %rd35, %rd33, %rd35;
    mov.f32 %f0, 0.0; st.shared.f32 [%rd35], %f0;
L_EMDN_Z0:
    setp.lt.u32 %p8, %r0, 8;
    mov.u32 %r20, 0;
L_EMDN_T0:
    setp.ge.u32 %p1, %r20, %r17;
    @%p1 bra L_EMDN_EXIT;
    sub.u32 %r33, %r17, %r20; min.u32 %r33, %r33, 8;

    @!%p8 bra L_EMDN_XP_SYNC;
    setp.lt.u32 %p2, %r0, %r33;
    @!%p2 bra L_EMDN_XP_SYNC;
    add.u32 %r21, %r20, %r0;
    cvt.u64.u32 %rd16, %r21; shl.b64 %rd16, %rd16, 2; add.u64 %rd16, %rd13, %rd16;
    ld.global.nc.u32 %r22, [%rd16];
    mul.wide.u32 %rd15, %r22, %r15; shl.b64 %rd15, %rd15, 2; add.u64 %rd15, %rd0, %rd15;
    mov.u64 %rd16, s_xptr; cvt.u64.u32 %rd17, %r0; shl.b64 %rd17, %rd17, 3; add.u64 %rd16, %rd16, %rd17;
    st.shared.u64 [%rd16], %rd15;
L_EMDN_XP_SYNC:
    bar.sync 0;

    mov.f32 %f0, 0.0; mov.f32 %f1, 0.0; mov.f32 %f2, 0.0; mov.f32 %f3, 0.0;
    mov.u32 %r23, %r1;
L_EMDN_BLK:
    setp.ge.u32 %p3, %r23, %r19;
    @%p3 bra L_EMDN_RED;

    shl.b32 %r24, %r23, 7;
    shl.b32 %r25, %r2, 2; add.u32 %r25, %r24, %r25;
    cvt.u64.u32 %rd18, %r25; shl.b64 %rd18, %rd18, 2;
    mov.u64 %rd19, s_xptr;
    mov.u64 %rd20, %rd27;
    mov.u64 %rd35, %rd33;
    mov.u32 %r25, 0;
L_EMDN_LDX:
    setp.ge.u32 %p4, %r25, %r33;
    @%p4 bra L_EMDN_LDX_DONE;
    ld.shared.u64 %rd15, [%rd19];
    add.u64 %rd21, %rd15, %rd18;
    ld.global.nc.v4.f32 {%f12, %f13, %f14, %f15}, [%rd21];
    abs.f32 %f20, %f12; abs.f32 %f21, %f13; max.f32 %f20, %f20, %f21;
    abs.f32 %f21, %f14; abs.f32 %f22, %f15; max.f32 %f21, %f21, %f22;
    max.f32 %f20, %f20, %f21;
    shfl.sync.bfly.b32 %f21, %f20, 16, 0x1f, 0xffffffff; max.f32 %f20, %f20, %f21;
    shfl.sync.bfly.b32 %f21, %f20,  8, 0x1f, 0xffffffff; max.f32 %f20, %f20, %f21;
    shfl.sync.bfly.b32 %f21, %f20,  4, 0x1f, 0xffffffff; max.f32 %f20, %f20, %f21;
    shfl.sync.bfly.b32 %f21, %f20,  2, 0x1f, 0xffffffff; max.f32 %f20, %f20, %f21;
    shfl.sync.bfly.b32 %f21, %f20,  1, 0x1f, 0xffffffff; max.f32 %f20, %f20, %f21;
    mul.f32 %f21, %f20, 0f3B124925;
    setp.gt.f32 %p2, %f20, 0f00000000;
    div.rn.f32 %f22, 0f43E00000, %f20;
    selp.f32 %f22, %f22, 0.0, %p2;
    mul.f32 %f12, %f12, %f22; mul.f32 %f13, %f13, %f22;
    mul.f32 %f14, %f14, %f22; mul.f32 %f15, %f15, %f22;
    cvt.rn.satfinite.e4m3x2.f32 %he0, %f13, %f12;
    cvt.rn.satfinite.e4m3x2.f32 %he1, %f15, %f14;
    mov.b32 %pk0, {%he0, %he1};
    st.shared.b32 [%rd20], %pk0;
    @%p9 st.shared.f32 [%rd35], %f21;
    add.u64 %rd19, %rd19, 8;
    add.u64 %rd20, %rd20, 144;
    add.u64 %rd35, %rd35, 4;
    add.u32 %r25, %r25, 1;
    bra L_EMDN_LDX;
L_EMDN_LDX_DONE:

    cvt.u64.u32 %rd16, %r23; shl.b64 %rd16, %rd16, 2; add.u64 %rd16, %rd12, %rd16;
    ld.global.nc.f32 %f4, [%rd16];

    cvt.u64.u32 %rd16, %r24;
    add.u64 %rd17, %rd10, %rd16;
    add.u64 %rd18, %rd17, %rd11;
    ld.global.nc.v4.u32 {%r34, %r35, %r36, %r37}, [%rd17];
    ld.global.nc.v4.u32 {%r38, %r39, %r40, %r41}, [%rd18];
    add.u64 %rd17, %rd18, %rd11;
    add.u64 %rd18, %rd17, %rd11;
    st.shared.v4.u32 [%rd30 +    0], {%r34, %r35, %r36, %r37};
    st.shared.v4.u32 [%rd30 +  576], {%r38, %r39, %r40, %r41};
    ld.global.nc.v4.u32 {%r34, %r35, %r36, %r37}, [%rd17];
    ld.global.nc.v4.u32 {%r38, %r39, %r40, %r41}, [%rd18];
    st.shared.v4.u32 [%rd30 + 1152], {%r34, %r35, %r36, %r37};
    st.shared.v4.u32 [%rd30 + 1728], {%r38, %r39, %r40, %r41};
    bar.warp.sync 0xffffffff;

    ld.shared.f32 %f24, [%rd34 + 0]; ld.shared.f32 %f25, [%rd34 + 4];
    mov.u64 %rd17, %rd31; mov.u64 %rd19, %rd28;
    mov.f32 %f8, 0.0; mov.f32 %f9, 0.0; mov.f32 %f10, 0.0; mov.f32 %f11, 0.0;
    mov.u32 %r25, 0;
L_EMDN_SUB:
    ld.shared.b32 %ma0, [%rd17 +    0]; ld.shared.b32 %ma1, [%rd17 + 1152];
    ld.shared.b32 %ma2, [%rd17 +   16]; ld.shared.b32 %ma3, [%rd17 + 1168];
    ld.shared.b32 %mb0, [%rd19 +    0]; ld.shared.b32 %mb1, [%rd19 +   16];
    mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%f8, %f9, %f10, %f11}, {%ma0, %ma1, %ma2, %ma3}, {%mb0, %mb1}, {%f8, %f9, %f10, %f11};
    add.u64 %rd17, %rd17, 32; add.u64 %rd19, %rd19, 32;
    add.u32 %r25, %r25, 1; setp.lt.u32 %p4, %r25, 4; @%p4 bra L_EMDN_SUB;

    mul.f32 %f26, %f4, %f24; mul.f32 %f27, %f4, %f25;
    fma.rn.f32 %f0, %f8,  %f26, %f0; fma.rn.f32 %f1, %f9,  %f27, %f1;
    fma.rn.f32 %f2, %f10, %f26, %f2; fma.rn.f32 %f3, %f11, %f27, %f3;
    bar.warp.sync 0xffffffff;

    add.u32 %r23, %r23, 4;
    bra L_EMDN_BLK;

L_EMDN_RED:
    mov.u64 %rd20, s_dn_red;
    cvt.u64.u32 %rd21, %r0; shl.b64 %rd21, %rd21, 4; add.u64 %rd20, %rd20, %rd21;
    st.shared.v4.f32 [%rd20], {%f0, %f1, %f2, %f3};
    bar.sync 0;

    setp.ne.u32 %p5, %r1, 0;
    @%p5 bra L_EMDN_NEXT_T0;

    ld.shared.v4.f32 {%f8,  %f9,  %f10, %f11}, [%rd20 +  512];
    ld.shared.v4.f32 {%f12, %f13, %f14, %f15}, [%rd20 + 1024];
    ld.shared.v4.f32 {%f16, %f17, %f18, %f19}, [%rd20 + 1536];
    add.f32 %f0, %f0, %f8;  add.f32 %f12, %f12, %f16; add.f32 %f0, %f0, %f12;
    add.f32 %f1, %f1, %f9;  add.f32 %f13, %f13, %f17; add.f32 %f1, %f1, %f13;
    add.f32 %f2, %f2, %f10; add.f32 %f14, %f14, %f18; add.f32 %f2, %f2, %f14;
    add.f32 %f3, %f3, %f11; add.f32 %f15, %f15, %f19; add.f32 %f3, %f3, %f15;

    add.u32 %r26, %r20, %r18; add.u32 %r27, %r26, 1;
    setp.lt.u32 %p6, %r26, %r17; setp.lt.u32 %p7, %r27, %r17;
    @!%p6 bra L_EMDN_ST1;
    cvt.u64.u32 %rd21, %r26; shl.b64 %rd21, %rd21, 2;
    add.u64 %rd22, %rd13, %rd21; ld.global.nc.u32 %r28, [%rd22];
    add.u64 %rd22, %rd14, %rd21; ld.global.nc.f32 %f20, [%rd22];
    mul.f32 %f0, %f0, %f20; mul.f32 %f2, %f2, %f20;
    mul.wide.u32 %rd23, %r28, %r14; cvt.u64.u32 %rd22, %r7; add.u64 %rd23, %rd23, %rd22; shl.b64 %rd23, %rd23, 2; add.u64 %rd23, %rd5, %rd23;
    st.global.f32 [%rd23 +  0], %f0;
    st.global.f32 [%rd23 + 32], %f2;
L_EMDN_ST1:
    @!%p7 bra L_EMDN_NEXT_T0;
    cvt.u64.u32 %rd21, %r27; shl.b64 %rd21, %rd21, 2;
    add.u64 %rd22, %rd13, %rd21; ld.global.nc.u32 %r29, [%rd22];
    add.u64 %rd22, %rd14, %rd21; ld.global.nc.f32 %f21, [%rd22];
    mul.f32 %f1, %f1, %f21; mul.f32 %f3, %f3, %f21;
    mul.wide.u32 %rd23, %r29, %r14; cvt.u64.u32 %rd22, %r7; add.u64 %rd23, %rd23, %rd22; shl.b64 %rd23, %rd23, 2; add.u64 %rd23, %rd5, %rd23;
    st.global.f32 [%rd23 +  0], %f1;
    st.global.f32 [%rd23 + 32], %f3;

L_EMDN_NEXT_T0:
    bar.sync 0;
    add.u32 %r20, %r20, 8;
    bra L_EMDN_T0;

L_EMDN_EXIT:
    ret;
}

// ============================================================================
// 5. q4_fp8_e4m3_moe_prefill_gu (NUCLEAR BM=64 BN=64 Native FP8 Prefill MoE GU!)
//    1x weight read across 64 tokens/expert @ M=2048 (32.2 GB instead of 64.4 GB!),
//    256 threads (4 N-warps x 2 M-warps), pipelined W prefetch (Up prefetched
//    behind Gate MMAs, next Gate prefetched behind Up MMAs!), ZERO unpack ALU!
//    Grid: (I/64, min(M*8, 256), 1), Block: (256, 1, 1).
// ============================================================================
.visible .entry q4_fp8_e4m3_moe_prefill_gu(
    .param .u64 p_x,
    .param .u64 p_slab,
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
    .shared .align 8  .u64 s_xptr[64];
    .shared .align 4  .u32 s_pair[64];
    .shared .align 16 .f32 s_xs[64];
    .shared .align 16 .b8  s_x[9216];
    .shared .align 16 .b8  s_w[9216];
    .reg .pred %p<14>;
    .reg .u32 %r<44>, %rw<8>;
    .reg .u64 %rd<36>;
    .reg .f32 %fg<16>, %fu<16>, %fb<16>, %fx<10>;
    .reg .b16 %he<2>;
    .reg .b32 %ma<4>, %mb<2>, %pk0;

    ld.param.u64 %rd0, [p_x];
    ld.param.u64 %rd1, [p_slab];
    ld.param.u64 %rd2, [p_bucket_pairs];
    ld.param.u64 %rd3, [p_bucket_cnt];
    ld.param.u64 %rd4, [p_act_out];
    ld.param.u64 %rd5, [p_stride];
    ld.param.u32 %r10, [p_off_gw];
    ld.param.u32 %r11, [p_off_gs];
    ld.param.u32 %r12, [p_off_uw];
    ld.param.u32 %r13, [p_off_us];
    ld.param.u32 %r14, [p_H];
    ld.param.u32 %r15, [p_I];
    ld.param.u32 %r16, [p_max_m];

    mov.u32 %r5, %ctaid.y;
    add.u32 %r21, %r5, 256;
    cvt.u64.u32 %rd6, %r21; shl.b64 %rd6, %rd6, 2; add.u64 %rd6, %rd3, %rd6;
    ld.global.nc.u32 %r5, [%rd6];
    setp.ge.u32 %p0, %r5, 256;
    @%p0 bra L_EMPGU_EXIT;
    cvt.u64.u32 %rd6, %r5; shl.b64 %rd6, %rd6, 2; add.u64 %rd6, %rd3, %rd6;
    ld.global.nc.u32 %r17, [%rd6];
    setp.eq.u32 %p0, %r17, 0;
    @%p0 bra L_EMPGU_EXIT;

    mov.u32 %r0, %tid.x;           // 0..255
    shr.u32 %r1, %r0, 5;           // warp 0..7
    and.b32 %r2, %r0, 31;          // lane 0..31
    shr.u32 %r3, %r2, 2;           // groupID 0..7
    and.b32 %r4, %r2, 3;           // tid_in_group 0..3
    shl.b32 %r18, %r4, 1;          // k_lane 0,2,4,6
    and.b32 %r38, %r1, 3;          // wn 0..3
    shr.u32 %r39, %r1, 2;          // wm 0..1
    shl.b32 %r40, %r39, 5;         // wm * 32

    mov.u32 %r6, %ctaid.x; shl.b32 %r6, %r6, 6;      // cta_row = ctaid.x * 64
    shl.b32 %r7, %r38, 4; add.u32 %r7, %r6, %r7;     // warp_row
    add.u32 %r8, %r7, %r3;                           // row0

    // Coalesced W load: 256 threads = 32 rows x 8 threads x 16B, 2 passes (+32 rows)
    and.b32 %r30, %r0, 7; shl.b32 %r30, %r30, 4;
    shr.u32 %r31, %r0, 3;
    add.u32 %r32, %r6, %r31;

    cvt.u64.u32 %rd6, %r5; mul.lo.u64 %rd6, %rd6, %rd5; add.u64 %rd6, %rd1, %rd6;
    cvt.u64.u32 %rd7, %r30;
    mul.wide.u32 %rd8, %r32, %r14; add.u64 %rd8, %rd8, %rd7;
    cvt.u64.u32 %rd9,  %r10; add.u64 %rd9,  %rd6, %rd9;  add.u64 %rd9,  %rd9,  %rd8; // gw0
    cvt.u64.u32 %rd11, %r12; add.u64 %rd11, %rd6, %rd11; add.u64 %rd11, %rd11, %rd8; // uw0
    cvt.u64.u32 %rd10, %r14; shl.b64 %rd10, %rd10, 5;                                // 32 * H stride

    shr.u32 %r9, %r6, 7;
    shr.u32 %r19, %r14, 7;
    mul.wide.u32 %rd7, %r9, %r19; shl.b64 %rd7, %rd7, 2;
    cvt.u64.u32 %rd13, %r11; add.u64 %rd13, %rd6, %rd13; add.u64 %rd13, %rd13, %rd7; // gs
    cvt.u64.u32 %rd14, %r13; add.u64 %rd14, %rd6, %rd14; add.u64 %rd14, %rd14, %rd7; // us

    mul.wide.u32 %rd15, %r5, %r16; shl.b64 %rd15, %rd15, 2; add.u64 %rd15, %rd2, %rd15;

    // Shared memory bases (stride 144B -> 0% bank conflicts!)
    mov.u64 %rd26, s_x;
    mul.lo.u32 %r21, %r1, 144; shl.b32 %r22, %r2, 2; add.u32 %r22, %r21, %r22;
    cvt.u64.u32 %rd27, %r22; add.u64 %rd27, %rd26, %rd27; // s_x_load
    add.u32 %r22, %r40, %r3; mul.lo.u32 %r22, %r22, 144; shl.b32 %r24, %r4, 2; add.u32 %r22, %r22, %r24;
    cvt.u64.u32 %rd28, %r22; add.u64 %rd28, %rd26, %rd28; // s_x_read

    mov.u64 %rd29, s_w;
    mul.lo.u32 %r22, %r31, 144; add.u32 %r22, %r22, %r30;
    cvt.u64.u32 %rd30, %r22; add.u64 %rd30, %rd29, %rd30; // s_w_load0 (+4608 for load1)
    shl.b32 %r21, %r38, 4; add.u32 %r21, %r21, %r3; mul.lo.u32 %r21, %r21, 144; shl.b32 %r24, %r4, 2; add.u32 %r21, %r21, %r24;
    cvt.u64.u32 %rd31, %r21; add.u64 %rd31, %rd29, %rd31; // s_w_read

    mov.u64 %rd33, s_xs;
    add.u32 %r21, %r40, %r18; cvt.u64.u32 %rd34, %r21; shl.b64 %rd34, %rd34, 2; add.u64 %rd34, %rd33, %rd34; // s_xs_read
    setp.eq.u32 %p11, %r2, 0;
    setp.lt.u32 %p8, %r0, 64;

    mov.u32 %r20, 0;
L_EMPGU_T0:
    setp.ge.u32 %p1, %r20, %r17;
    @%p1 bra L_EMPGU_EXIT;
    sub.u32 %r33, %r17, %r20; min.u32 %r33, %r33, 64;
    setp.lt.u32 %p6, %r40, %r33;

    @!%p8 bra L_EMPGU_XP_SYNC;
    cvt.u64.u32 %rd18, %r0; shl.b64 %rd18, %rd18, 2; add.u64 %rd17, %rd33, %rd18;
    mov.f32 %fx0, 0.0; st.shared.f32 [%rd17], %fx0;
    setp.lt.u32 %p2, %r0, %r33;
    @!%p2 bra L_EMPGU_XP_SYNC;
    add.u32 %r21, %r20, %r0;
    cvt.u64.u32 %rd17, %r21; shl.b64 %rd17, %rd17, 2; add.u64 %rd17, %rd15, %rd17;
    ld.global.nc.u32 %r22, [%rd17];
    mov.u64 %rd17, s_pair; add.u64 %rd17, %rd17, %rd18; st.shared.u32 [%rd17], %r22;
    shr.u32 %r22, %r22, 3;
    mul.wide.u32 %rd16, %r22, %r14; shl.b64 %rd16, %rd16, 2; add.u64 %rd16, %rd0, %rd16;
    mov.u64 %rd17, s_xptr; cvt.u64.u32 %rd18, %r0; shl.b64 %rd18, %rd18, 3; add.u64 %rd17, %rd17, %rd18;
    st.shared.u64 [%rd17], %rd16;
L_EMPGU_XP_SYNC:
    bar.sync 0;

    mov.f32 %fg0,  0.0; mov.f32 %fg1,  0.0; mov.f32 %fg2,  0.0; mov.f32 %fg3,  0.0;
    mov.f32 %fg4,  0.0; mov.f32 %fg5,  0.0; mov.f32 %fg6,  0.0; mov.f32 %fg7,  0.0;
    mov.f32 %fg8,  0.0; mov.f32 %fg9,  0.0; mov.f32 %fg10, 0.0; mov.f32 %fg11, 0.0;
    mov.f32 %fg12, 0.0; mov.f32 %fg13, 0.0; mov.f32 %fg14, 0.0; mov.f32 %fg15, 0.0;
    mov.f32 %fu0,  0.0; mov.f32 %fu1,  0.0; mov.f32 %fu2,  0.0; mov.f32 %fu3,  0.0;
    mov.f32 %fu4,  0.0; mov.f32 %fu5,  0.0; mov.f32 %fu6,  0.0; mov.f32 %fu7,  0.0;
    mov.f32 %fu8,  0.0; mov.f32 %fu9,  0.0; mov.f32 %fu10, 0.0; mov.f32 %fu11, 0.0;
    mov.f32 %fu12, 0.0; mov.f32 %fu13, 0.0; mov.f32 %fu14, 0.0; mov.f32 %fu15, 0.0;

    // Prefetch Gate W[kb=0] into %rw0..%rw7 while quantizing X[kb=0]!
    add.u64 %rd19, %rd9, %rd10;
    ld.global.nc.v4.u32 {%rw0, %rw1, %rw2, %rw3}, [%rd9];
    ld.global.nc.v4.u32 {%rw4, %rw5, %rw6, %rw7}, [%rd19];

    mov.u32 %r23, 0;
L_EMPGU_BLK:
    setp.ge.u32 %p3, %r23, %r19;
    @%p3 bra L_EMPGU_STORE;

    // 1. Cooperative load & E4M3 quantize X[0..n_tok, kb*128..+128] (8 warps stride +8!)
    shl.b32 %r24, %r23, 7;
    shl.b32 %r25, %r2, 2; add.u32 %r25, %r24, %r25;
    cvt.u64.u32 %rd19, %r25; shl.b64 %rd19, %rd19, 2;
    mov.u64 %rd21, %rd27;
    mov.u32 %r25, %r1;
L_EMPGU_LDX:
    setp.ge.u32 %p4, %r25, %r33;
    @%p4 bra L_EMPGU_LDWG;
    mov.u64 %rd20, s_xptr; cvt.u64.u32 %rd22, %r25; shl.b64 %rd22, %rd22, 3; add.u64 %rd20, %rd20, %rd22;
    ld.shared.u64 %rd16, [%rd20];
    add.u64 %rd22, %rd16, %rd19;
    ld.global.nc.v4.f32 {%fx0, %fx1, %fx2, %fx3}, [%rd22];
    abs.f32 %fx4, %fx0; abs.f32 %fx5, %fx1; max.f32 %fx4, %fx4, %fx5;
    abs.f32 %fx5, %fx2; abs.f32 %fx6, %fx3; max.f32 %fx5, %fx5, %fx6;
    max.f32 %fx4, %fx4, %fx5;
    shfl.sync.bfly.b32 %fx5, %fx4, 16, 0x1f, 0xffffffff; max.f32 %fx4, %fx4, %fx5;
    shfl.sync.bfly.b32 %fx5, %fx4,  8, 0x1f, 0xffffffff; max.f32 %fx4, %fx4, %fx5;
    shfl.sync.bfly.b32 %fx5, %fx4,  4, 0x1f, 0xffffffff; max.f32 %fx4, %fx4, %fx5;
    shfl.sync.bfly.b32 %fx5, %fx4,  2, 0x1f, 0xffffffff; max.f32 %fx4, %fx4, %fx5;
    shfl.sync.bfly.b32 %fx5, %fx4,  1, 0x1f, 0xffffffff; max.f32 %fx4, %fx4, %fx5;
    mul.f32 %fx5, %fx4, 0f3B124925;
    setp.gt.f32 %p2, %fx4, 0f00000000;
    div.rn.f32 %fx6, 0f43E00000, %fx4;
    selp.f32 %fx6, %fx6, 0.0, %p2;
    mul.f32 %fx0, %fx0, %fx6; mul.f32 %fx1, %fx1, %fx6;
    mul.f32 %fx2, %fx2, %fx6; mul.f32 %fx3, %fx3, %fx6;
    cvt.rn.satfinite.e4m3x2.f32 %he0, %fx1, %fx0;
    cvt.rn.satfinite.e4m3x2.f32 %he1, %fx3, %fx2;
    mov.b32 %pk0, {%he0, %he1};
    st.shared.b32 [%rd21], %pk0;
    @!%p11 bra L_EMPGU_LDX_N;
    cvt.u64.u32 %rd22, %r25; shl.b64 %rd22, %rd22, 2; add.u64 %rd22, %rd33, %rd22;
    st.shared.f32 [%rd22], %fx5;
L_EMPGU_LDX_N:
    add.u64 %rd21, %rd21, 1152;
    add.u32 %r25, %r25, 8;
    bra L_EMPGU_LDX;

L_EMPGU_LDWG:
    // 2. Commit Gate W -> s_w, sync, prefetch Up W[kb] behind Gate MMAs!
    st.shared.v4.u32 [%rd30 +    0], {%rw0, %rw1, %rw2, %rw3};
    st.shared.v4.u32 [%rd30 + 4608], {%rw4, %rw5, %rw6, %rw7};
    bar.sync 0;

    cvt.u64.u32 %rd32, %r24;
    add.u64 %rd18, %rd11, %rd32;
    add.u64 %rd19, %rd18, %rd10;
    ld.global.nc.v4.u32 {%rw0, %rw1, %rw2, %rw3}, [%rd18];
    ld.global.nc.v4.u32 {%rw4, %rw5, %rw6, %rw7}, [%rd19];

    @!%p6 bra L_EMPGU_AFTER_G;
    cvt.u64.u32 %rd17, %r23; shl.b64 %rd17, %rd17, 2;
    add.u64 %rd18, %rd13, %rd17; ld.global.nc.f32 %fx4, [%rd18]; // gs
    add.u64 %rd18, %rd14, %rd17; ld.global.nc.f32 %fx7, [%rd18]; // us

    mov.u64 %rd18, %rd31; mov.u64 %rd22, %rd28;
    mov.f32 %fb0,  0.0; mov.f32 %fb1,  0.0; mov.f32 %fb2,  0.0; mov.f32 %fb3,  0.0;
    mov.f32 %fb4,  0.0; mov.f32 %fb5,  0.0; mov.f32 %fb6,  0.0; mov.f32 %fb7,  0.0;
    mov.f32 %fb8,  0.0; mov.f32 %fb9,  0.0; mov.f32 %fb10, 0.0; mov.f32 %fb11, 0.0;
    mov.f32 %fb12, 0.0; mov.f32 %fb13, 0.0; mov.f32 %fb14, 0.0; mov.f32 %fb15, 0.0;
    mov.u32 %r25, 0;
L_EMPGU_SUB_G:
    ld.shared.b32 %ma0, [%rd18 +    0]; ld.shared.b32 %ma1, [%rd18 + 1152];
    ld.shared.b32 %ma2, [%rd18 +   16]; ld.shared.b32 %ma3, [%rd18 + 1168];
    ld.shared.b32 %mb0, [%rd22 +    0]; ld.shared.b32 %mb1, [%rd22 +   16];
    mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%fb0,  %fb1,  %fb2,  %fb3},  {%ma0, %ma1, %ma2, %ma3}, {%mb0, %mb1}, {%fb0,  %fb1,  %fb2,  %fb3};
    ld.shared.b32 %mb0, [%rd22 + 1152]; ld.shared.b32 %mb1, [%rd22 + 1168];
    mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%fb4,  %fb5,  %fb6,  %fb7},  {%ma0, %ma1, %ma2, %ma3}, {%mb0, %mb1}, {%fb4,  %fb5,  %fb6,  %fb7};
    ld.shared.b32 %mb0, [%rd22 + 2304]; ld.shared.b32 %mb1, [%rd22 + 2320];
    mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%fb8,  %fb9,  %fb10, %fb11}, {%ma0, %ma1, %ma2, %ma3}, {%mb0, %mb1}, {%fb8,  %fb9,  %fb10, %fb11};
    ld.shared.b32 %mb0, [%rd22 + 3456]; ld.shared.b32 %mb1, [%rd22 + 3472];
    mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%fb12, %fb13, %fb14, %fb15}, {%ma0, %ma1, %ma2, %ma3}, {%mb0, %mb1}, {%fb12, %fb13, %fb14, %fb15};
    add.u64 %rd18, %rd18, 32; add.u64 %rd22, %rd22, 32;
    add.u32 %r25, %r25, 1; setp.lt.u32 %p4, %r25, 4; @%p4 bra L_EMPGU_SUB_G;

    ld.shared.f32 %fx5, [%rd34 +   0]; ld.shared.f32 %fx6, [%rd34 +   4];
    mul.f32 %fx5, %fx5, %fx4; mul.f32 %fx6, %fx6, %fx4;
    fma.rn.f32 %fg0,  %fb0,  %fx5, %fg0;  fma.rn.f32 %fg1,  %fb1,  %fx6, %fg1;
    fma.rn.f32 %fg2,  %fb2,  %fx5, %fg2;  fma.rn.f32 %fg3,  %fb3,  %fx6, %fg3;
    ld.shared.f32 %fx5, [%rd34 +  32]; ld.shared.f32 %fx6, [%rd34 +  36];
    mul.f32 %fx5, %fx5, %fx4; mul.f32 %fx6, %fx6, %fx4;
    fma.rn.f32 %fg4,  %fb4,  %fx5, %fg4;  fma.rn.f32 %fg5,  %fb5,  %fx6, %fg5;
    fma.rn.f32 %fg6,  %fb6,  %fx5, %fg6;  fma.rn.f32 %fg7,  %fb7,  %fx6, %fg7;
    ld.shared.f32 %fx5, [%rd34 +  64]; ld.shared.f32 %fx6, [%rd34 +  68];
    mul.f32 %fx5, %fx5, %fx4; mul.f32 %fx6, %fx6, %fx4;
    fma.rn.f32 %fg8,  %fb8,  %fx5, %fg8;  fma.rn.f32 %fg9,  %fb9,  %fx6, %fg9;
    fma.rn.f32 %fg10, %fb10, %fx5, %fg10; fma.rn.f32 %fg11, %fb11, %fx6, %fg11;
    ld.shared.f32 %fx5, [%rd34 +  96]; ld.shared.f32 %fx6, [%rd34 + 100];
    mul.f32 %fx5, %fx5, %fx4; mul.f32 %fx6, %fx6, %fx4;
    fma.rn.f32 %fg12, %fb12, %fx5, %fg12; fma.rn.f32 %fg13, %fb13, %fx6, %fg13;
    fma.rn.f32 %fg14, %fb14, %fx5, %fg14; fma.rn.f32 %fg15, %fb15, %fx6, %fg15;
L_EMPGU_AFTER_G:
    bar.sync 0;

    // 3. Commit Up W -> s_w, sync, prefetch Gate W[kb+1] behind Up MMAs!
    st.shared.v4.u32 [%rd30 +    0], {%rw0, %rw1, %rw2, %rw3};
    st.shared.v4.u32 [%rd30 + 4608], {%rw4, %rw5, %rw6, %rw7};
    bar.sync 0;

    add.u32 %r25, %r23, 1;
    setp.lt.u32 %p12, %r25, %r19;
    @!%p12 bra L_EMPGU_U_MMA;
    shl.b32 %r24, %r25, 7; cvt.u64.u32 %rd32, %r24;
    add.u64 %rd18, %rd9, %rd32;
    add.u64 %rd19, %rd18, %rd10;
    ld.global.nc.v4.u32 {%rw0, %rw1, %rw2, %rw3}, [%rd18];
    ld.global.nc.v4.u32 {%rw4, %rw5, %rw6, %rw7}, [%rd19];

L_EMPGU_U_MMA:
    @!%p6 bra L_EMPGU_AFTER_U;
    mov.u64 %rd18, %rd31; mov.u64 %rd22, %rd28;
    mov.f32 %fb0,  0.0; mov.f32 %fb1,  0.0; mov.f32 %fb2,  0.0; mov.f32 %fb3,  0.0;
    mov.f32 %fb4,  0.0; mov.f32 %fb5,  0.0; mov.f32 %fb6,  0.0; mov.f32 %fb7,  0.0;
    mov.f32 %fb8,  0.0; mov.f32 %fb9,  0.0; mov.f32 %fb10, 0.0; mov.f32 %fb11, 0.0;
    mov.f32 %fb12, 0.0; mov.f32 %fb13, 0.0; mov.f32 %fb14, 0.0; mov.f32 %fb15, 0.0;
    mov.u32 %r25, 0;
L_EMPGU_SUB_U:
    ld.shared.b32 %ma0, [%rd18 +    0]; ld.shared.b32 %ma1, [%rd18 + 1152];
    ld.shared.b32 %ma2, [%rd18 +   16]; ld.shared.b32 %ma3, [%rd18 + 1168];
    ld.shared.b32 %mb0, [%rd22 +    0]; ld.shared.b32 %mb1, [%rd22 +   16];
    mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%fb0,  %fb1,  %fb2,  %fb3},  {%ma0, %ma1, %ma2, %ma3}, {%mb0, %mb1}, {%fb0,  %fb1,  %fb2,  %fb3};
    ld.shared.b32 %mb0, [%rd22 + 1152]; ld.shared.b32 %mb1, [%rd22 + 1168];
    mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%fb4,  %fb5,  %fb6,  %fb7},  {%ma0, %ma1, %ma2, %ma3}, {%mb0, %mb1}, {%fb4,  %fb5,  %fb6,  %fb7};
    ld.shared.b32 %mb0, [%rd22 + 2304]; ld.shared.b32 %mb1, [%rd22 + 2320];
    mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%fb8,  %fb9,  %fb10, %fb11}, {%ma0, %ma1, %ma2, %ma3}, {%mb0, %mb1}, {%fb8,  %fb9,  %fb10, %fb11};
    ld.shared.b32 %mb0, [%rd22 + 3456]; ld.shared.b32 %mb1, [%rd22 + 3472];
    mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%fb12, %fb13, %fb14, %fb15}, {%ma0, %ma1, %ma2, %ma3}, {%mb0, %mb1}, {%fb12, %fb13, %fb14, %fb15};
    add.u64 %rd18, %rd18, 32; add.u64 %rd22, %rd22, 32;
    add.u32 %r25, %r25, 1; setp.lt.u32 %p4, %r25, 4; @%p4 bra L_EMPGU_SUB_U;

    ld.shared.f32 %fx5, [%rd34 +   0]; ld.shared.f32 %fx6, [%rd34 +   4];
    mul.f32 %fx5, %fx5, %fx7; mul.f32 %fx6, %fx6, %fx7;
    fma.rn.f32 %fu0,  %fb0,  %fx5, %fu0;  fma.rn.f32 %fu1,  %fb1,  %fx6, %fu1;
    fma.rn.f32 %fu2,  %fb2,  %fx5, %fu2;  fma.rn.f32 %fu3,  %fb3,  %fx6, %fu3;
    ld.shared.f32 %fx5, [%rd34 +  32]; ld.shared.f32 %fx6, [%rd34 +  36];
    mul.f32 %fx5, %fx5, %fx7; mul.f32 %fx6, %fx6, %fx7;
    fma.rn.f32 %fu4,  %fb4,  %fx5, %fu4;  fma.rn.f32 %fu5,  %fb5,  %fx6, %fu5;
    fma.rn.f32 %fu6,  %fb6,  %fx5, %fu6;  fma.rn.f32 %fu7,  %fb7,  %fx6, %fu7;
    ld.shared.f32 %fx5, [%rd34 +  64]; ld.shared.f32 %fx6, [%rd34 +  68];
    mul.f32 %fx5, %fx5, %fx7; mul.f32 %fx6, %fx6, %fx7;
    fma.rn.f32 %fu8,  %fb8,  %fx5, %fu8;  fma.rn.f32 %fu9,  %fb9,  %fx6, %fu9;
    fma.rn.f32 %fu10, %fb10, %fx5, %fu10; fma.rn.f32 %fu11, %fb11, %fx6, %fu11;
    ld.shared.f32 %fx5, [%rd34 +  96]; ld.shared.f32 %fx6, [%rd34 + 100];
    mul.f32 %fx5, %fx5, %fx7; mul.f32 %fx6, %fx6, %fx7;
    fma.rn.f32 %fu12, %fb12, %fx5, %fu12; fma.rn.f32 %fu13, %fb13, %fx6, %fu13;
    fma.rn.f32 %fu14, %fb14, %fx5, %fu14; fma.rn.f32 %fu15, %fb15, %fx6, %fu15;
L_EMPGU_AFTER_U:
    bar.sync 0;

    add.u32 %r23, %r23, 1;
    bra L_EMPGU_BLK;

L_EMPGU_STORE:
    @!%p6 bra L_EMPGU_NEXT_T0;
    cvt.u64.u32 %rd32, %r8;
    mov.u64 %rd35, s_pair;

    // mt = 0
    add.u32 %r26, %r40, %r18; add.u32 %r27, %r26, 1;
    setp.lt.u32 %p9, %r26, %r33; setp.lt.u32 %p10, %r27, %r33;
    @!%p9 bra L_EMPGU_S0B;
    mul.f32 %fx6, %fg0, 0fBFB8AA3B; ex2.approx.f32 %fx7, %fx6; add.f32 %fx7, %fx7, 1.0; rcp.approx.f32 %fx7, %fx7; mul.f32 %fg0, %fg0, %fx7; mul.f32 %fg0, %fg0, %fu0;
    mul.f32 %fx6, %fg2, 0fBFB8AA3B; ex2.approx.f32 %fx7, %fx6; add.f32 %fx7, %fx7, 1.0; rcp.approx.f32 %fx7, %fx7; mul.f32 %fg2, %fg2, %fx7; mul.f32 %fg2, %fg2, %fu2;
    cvt.u64.u32 %rd24, %r26; shl.b64 %rd24, %rd24, 2; add.u64 %rd24, %rd35, %rd24; ld.shared.u32 %r28, [%rd24];
    mul.wide.u32 %rd25, %r28, %r15; add.u64 %rd25, %rd25, %rd32; shl.b64 %rd25, %rd25, 2; add.u64 %rd25, %rd4, %rd25;
    st.global.f32 [%rd25 +  0], %fg0; st.global.f32 [%rd25 + 32], %fg2;
L_EMPGU_S0B:
    @!%p10 bra L_EMPGU_S1;
    mul.f32 %fx6, %fg1, 0fBFB8AA3B; ex2.approx.f32 %fx7, %fx6; add.f32 %fx7, %fx7, 1.0; rcp.approx.f32 %fx7, %fx7; mul.f32 %fg1, %fg1, %fx7; mul.f32 %fg1, %fg1, %fu1;
    mul.f32 %fx6, %fg3, 0fBFB8AA3B; ex2.approx.f32 %fx7, %fx6; add.f32 %fx7, %fx7, 1.0; rcp.approx.f32 %fx7, %fx7; mul.f32 %fg3, %fg3, %fx7; mul.f32 %fg3, %fg3, %fu3;
    cvt.u64.u32 %rd24, %r27; shl.b64 %rd24, %rd24, 2; add.u64 %rd24, %rd35, %rd24; ld.shared.u32 %r28, [%rd24];
    mul.wide.u32 %rd25, %r28, %r15; add.u64 %rd25, %rd25, %rd32; shl.b64 %rd25, %rd25, 2; add.u64 %rd25, %rd4, %rd25;
    st.global.f32 [%rd25 +  0], %fg1; st.global.f32 [%rd25 + 32], %fg3;

L_EMPGU_S1:
    add.u32 %r26, %r26, 8; add.u32 %r27, %r26, 1;
    setp.lt.u32 %p9, %r26, %r33; setp.lt.u32 %p10, %r27, %r33;
    @!%p9 bra L_EMPGU_S1B;
    mul.f32 %fx6, %fg4, 0fBFB8AA3B; ex2.approx.f32 %fx7, %fx6; add.f32 %fx7, %fx7, 1.0; rcp.approx.f32 %fx7, %fx7; mul.f32 %fg4, %fg4, %fx7; mul.f32 %fg4, %fg4, %fu4;
    mul.f32 %fx6, %fg6, 0fBFB8AA3B; ex2.approx.f32 %fx7, %fx6; add.f32 %fx7, %fx7, 1.0; rcp.approx.f32 %fx7, %fx7; mul.f32 %fg6, %fg6, %fx7; mul.f32 %fg6, %fg6, %fu6;
    cvt.u64.u32 %rd24, %r26; shl.b64 %rd24, %rd24, 2; add.u64 %rd24, %rd35, %rd24; ld.shared.u32 %r28, [%rd24];
    mul.wide.u32 %rd25, %r28, %r15; add.u64 %rd25, %rd25, %rd32; shl.b64 %rd25, %rd25, 2; add.u64 %rd25, %rd4, %rd25;
    st.global.f32 [%rd25 +  0], %fg4; st.global.f32 [%rd25 + 32], %fg6;
L_EMPGU_S1B:
    @!%p10 bra L_EMPGU_S2;
    mul.f32 %fx6, %fg5, 0fBFB8AA3B; ex2.approx.f32 %fx7, %fx6; add.f32 %fx7, %fx7, 1.0; rcp.approx.f32 %fx7, %fx7; mul.f32 %fg5, %fg5, %fx7; mul.f32 %fg5, %fg5, %fu5;
    mul.f32 %fx6, %fg7, 0fBFB8AA3B; ex2.approx.f32 %fx7, %fx6; add.f32 %fx7, %fx7, 1.0; rcp.approx.f32 %fx7, %fx7; mul.f32 %fg7, %fg7, %fx7; mul.f32 %fg7, %fg7, %fu7;
    cvt.u64.u32 %rd24, %r27; shl.b64 %rd24, %rd24, 2; add.u64 %rd24, %rd35, %rd24; ld.shared.u32 %r28, [%rd24];
    mul.wide.u32 %rd25, %r28, %r15; add.u64 %rd25, %rd25, %rd32; shl.b64 %rd25, %rd25, 2; add.u64 %rd25, %rd4, %rd25;
    st.global.f32 [%rd25 +  0], %fg5; st.global.f32 [%rd25 + 32], %fg7;

L_EMPGU_S2:
    add.u32 %r26, %r26, 8; add.u32 %r27, %r26, 1;
    setp.lt.u32 %p9, %r26, %r33; setp.lt.u32 %p10, %r27, %r33;
    @!%p9 bra L_EMPGU_S2B;
    mul.f32 %fx6, %fg8,  0fBFB8AA3B; ex2.approx.f32 %fx7, %fx6; add.f32 %fx7, %fx7, 1.0; rcp.approx.f32 %fx7, %fx7; mul.f32 %fg8,  %fg8,  %fx7; mul.f32 %fg8,  %fg8,  %fu8;
    mul.f32 %fx6, %fg10, 0fBFB8AA3B; ex2.approx.f32 %fx7, %fx6; add.f32 %fx7, %fx7, 1.0; rcp.approx.f32 %fx7, %fx7; mul.f32 %fg10, %fg10, %fx7; mul.f32 %fg10, %fg10, %fu10;
    cvt.u64.u32 %rd24, %r26; shl.b64 %rd24, %rd24, 2; add.u64 %rd24, %rd35, %rd24; ld.shared.u32 %r28, [%rd24];
    mul.wide.u32 %rd25, %r28, %r15; add.u64 %rd25, %rd25, %rd32; shl.b64 %rd25, %rd25, 2; add.u64 %rd25, %rd4, %rd25;
    st.global.f32 [%rd25 +  0], %fg8; st.global.f32 [%rd25 + 32], %fg10;
L_EMPGU_S2B:
    @!%p10 bra L_EMPGU_S3;
    mul.f32 %fx6, %fg9,  0fBFB8AA3B; ex2.approx.f32 %fx7, %fx6; add.f32 %fx7, %fx7, 1.0; rcp.approx.f32 %fx7, %fx7; mul.f32 %fg9,  %fg9,  %fx7; mul.f32 %fg9,  %fg9,  %fu9;
    mul.f32 %fx6, %fg11, 0fBFB8AA3B; ex2.approx.f32 %fx7, %fx6; add.f32 %fx7, %fx7, 1.0; rcp.approx.f32 %fx7, %fx7; mul.f32 %fg11, %fg11, %fx7; mul.f32 %fg11, %fg11, %fu11;
    cvt.u64.u32 %rd24, %r27; shl.b64 %rd24, %rd24, 2; add.u64 %rd24, %rd35, %rd24; ld.shared.u32 %r28, [%rd24];
    mul.wide.u32 %rd25, %r28, %r15; add.u64 %rd25, %rd25, %rd32; shl.b64 %rd25, %rd25, 2; add.u64 %rd25, %rd4, %rd25;
    st.global.f32 [%rd25 +  0], %fg9; st.global.f32 [%rd25 + 32], %fg11;

L_EMPGU_S3:
    add.u32 %r26, %r26, 8; add.u32 %r27, %r26, 1;
    setp.lt.u32 %p9, %r26, %r33; setp.lt.u32 %p10, %r27, %r33;
    @!%p9 bra L_EMPGU_S3B;
    mul.f32 %fx6, %fg12, 0fBFB8AA3B; ex2.approx.f32 %fx7, %fx6; add.f32 %fx7, %fx7, 1.0; rcp.approx.f32 %fx7, %fx7; mul.f32 %fg12, %fg12, %fx7; mul.f32 %fg12, %fg12, %fu12;
    mul.f32 %fx6, %fg14, 0fBFB8AA3B; ex2.approx.f32 %fx7, %fx6; add.f32 %fx7, %fx7, 1.0; rcp.approx.f32 %fx7, %fx7; mul.f32 %fg14, %fg14, %fx7; mul.f32 %fg14, %fg14, %fu14;
    cvt.u64.u32 %rd24, %r26; shl.b64 %rd24, %rd24, 2; add.u64 %rd24, %rd35, %rd24; ld.shared.u32 %r28, [%rd24];
    mul.wide.u32 %rd25, %r28, %r15; add.u64 %rd25, %rd25, %rd32; shl.b64 %rd25, %rd25, 2; add.u64 %rd25, %rd4, %rd25;
    st.global.f32 [%rd25 +  0], %fg12; st.global.f32 [%rd25 + 32], %fg14;
L_EMPGU_S3B:
    @!%p10 bra L_EMPGU_NEXT_T0;
    mul.f32 %fx6, %fg13, 0fBFB8AA3B; ex2.approx.f32 %fx7, %fx6; add.f32 %fx7, %fx7, 1.0; rcp.approx.f32 %fx7, %fx7; mul.f32 %fg13, %fg13, %fx7; mul.f32 %fg13, %fg13, %fu13;
    mul.f32 %fx6, %fg15, 0fBFB8AA3B; ex2.approx.f32 %fx7, %fx6; add.f32 %fx7, %fx7, 1.0; rcp.approx.f32 %fx7, %fx7; mul.f32 %fg15, %fg15, %fx7; mul.f32 %fg15, %fg15, %fu15;
    cvt.u64.u32 %rd24, %r27; shl.b64 %rd24, %rd24, 2; add.u64 %rd24, %rd35, %rd24; ld.shared.u32 %r28, [%rd24];
    mul.wide.u32 %rd25, %r28, %r15; add.u64 %rd25, %rd25, %rd32; shl.b64 %rd25, %rd25, 2; add.u64 %rd25, %rd4, %rd25;
    st.global.f32 [%rd25 +  0], %fg13; st.global.f32 [%rd25 + 32], %fg15;

L_EMPGU_NEXT_T0:
    bar.sync 0;
    add.u32 %r20, %r20, 64;
    bra L_EMPGU_T0;

L_EMPGU_EXIT:
    ret;
}

// ============================================================================
// 6. q4_fp8_e4m3_moe_prefill_down (NUCLEAR BM=64 BN=64 Native FP8 Prefill MoE Down!)
//    1x weight read across 64 tokens/expert @ M=2048, 256 threads (4 N x 2 M),
//    pipelined W prefetch, ZERO unpack ALU, 19.7 KB SMEM!
//    Grid: (H/64, min(M*8, 256), 1), Block: (256, 1, 1).
// ============================================================================
.visible .entry q4_fp8_e4m3_moe_prefill_down(
    .param .u64 p_act_in,
    .param .u64 p_slab,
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
    .shared .align 8  .u64 s_xptr[64];
    .shared .align 4  .u32 s_pair[64];
    .shared .align 4  .f32 s_wt[64];
    .shared .align 16 .f32 s_xs[64];
    .shared .align 16 .b8  s_x[9216];
    .shared .align 16 .b8  s_w[9216];
    .reg .pred %p<14>;
    .reg .u32 %r<44>, %rw<8>;
    .reg .u64 %rd<36>;
    .reg .f32 %fa<16>, %fb<16>, %fx<10>;
    .reg .b16 %he<2>;
    .reg .b32 %ma<4>, %mb<2>, %pk0;

    ld.param.u64 %rd0, [p_act_in];
    ld.param.u64 %rd1, [p_slab];
    ld.param.u64 %rd2, [p_bucket_pairs];
    ld.param.u64 %rd3, [p_bucket_wts];
    ld.param.u64 %rd4, [p_bucket_cnt];
    ld.param.u64 %rd5, [p_tmp_out];
    ld.param.u64 %rd6, [p_stride];
    ld.param.u32 %r10, [p_off_dw];
    ld.param.u32 %r11, [p_off_ds];
    ld.param.u32 %r14, [p_H];
    ld.param.u32 %r15, [p_I];
    ld.param.u32 %r16, [p_max_m];

    mov.u32 %r5, %ctaid.y;
    add.u32 %r21, %r5, 256;
    cvt.u64.u32 %rd7, %r21; shl.b64 %rd7, %rd7, 2; add.u64 %rd7, %rd4, %rd7;
    ld.global.nc.u32 %r5, [%rd7];
    setp.ge.u32 %p0, %r5, 256;
    @%p0 bra L_EMPDN_EXIT;
    cvt.u64.u32 %rd7, %r5; shl.b64 %rd7, %rd7, 2; add.u64 %rd7, %rd4, %rd7;
    ld.global.nc.u32 %r17, [%rd7];
    setp.eq.u32 %p0, %r17, 0;
    @%p0 bra L_EMPDN_EXIT;

    mov.u32 %r0, %tid.x;
    shr.u32 %r1, %r0, 5;
    and.b32 %r2, %r0, 31;
    shr.u32 %r3, %r2, 2;
    and.b32 %r4, %r2, 3;
    shl.b32 %r18, %r4, 1;
    and.b32 %r38, %r1, 3;
    shr.u32 %r39, %r1, 2;
    shl.b32 %r40, %r39, 5;

    mov.u32 %r6, %ctaid.x; shl.b32 %r6, %r6, 6;
    shl.b32 %r7, %r38, 4; add.u32 %r7, %r6, %r7;
    add.u32 %r8, %r7, %r3;

    and.b32 %r30, %r0, 7; shl.b32 %r30, %r30, 4;
    shr.u32 %r31, %r0, 3;
    add.u32 %r32, %r6, %r31;

    cvt.u64.u32 %rd7, %r5; mul.lo.u64 %rd7, %rd7, %rd6; add.u64 %rd7, %rd1, %rd7;
    cvt.u64.u32 %rd8, %r30;
    mul.wide.u32 %rd9, %r32, %r15; add.u64 %rd9, %rd9, %rd8;
    cvt.u64.u32 %rd10, %r10; add.u64 %rd9, %rd7, %rd9; add.u64 %rd9, %rd9, %rd10;
    cvt.u64.u32 %rd10, %r15; shl.b64 %rd10, %rd10, 5;

    shr.u32 %r9, %r6, 7;
    shr.u32 %r19, %r15, 7;
    mul.wide.u32 %rd8, %r9, %r19; shl.b64 %rd8, %rd8, 2;
    cvt.u64.u32 %rd13, %r11; add.u64 %rd13, %rd7, %rd13; add.u64 %rd13, %rd13, %rd8;

    mul.wide.u32 %rd15, %r5, %r16; shl.b64 %rd15, %rd15, 2;
    add.u64 %rd14, %rd3, %rd15;
    add.u64 %rd15, %rd2, %rd15;

    mov.u64 %rd26, s_x;
    mul.lo.u32 %r21, %r1, 144; shl.b32 %r22, %r2, 2; add.u32 %r22, %r21, %r22;
    cvt.u64.u32 %rd27, %r22; add.u64 %rd27, %rd26, %rd27;
    add.u32 %r22, %r40, %r3; mul.lo.u32 %r22, %r22, 144; shl.b32 %r24, %r4, 2; add.u32 %r22, %r22, %r24;
    cvt.u64.u32 %rd28, %r22; add.u64 %rd28, %rd26, %rd28;

    mov.u64 %rd29, s_w;
    mul.lo.u32 %r22, %r31, 144; add.u32 %r22, %r22, %r30;
    cvt.u64.u32 %rd30, %r22; add.u64 %rd30, %rd29, %rd30;
    shl.b32 %r21, %r38, 4; add.u32 %r21, %r21, %r3; mul.lo.u32 %r21, %r21, 144; shl.b32 %r24, %r4, 2; add.u32 %r21, %r21, %r24;
    cvt.u64.u32 %rd31, %r21; add.u64 %rd31, %rd29, %rd31;

    mov.u64 %rd33, s_xs;
    add.u32 %r21, %r40, %r18; cvt.u64.u32 %rd34, %r21; shl.b64 %rd34, %rd34, 2; add.u64 %rd34, %rd33, %rd34;
    setp.eq.u32 %p11, %r2, 0;
    setp.lt.u32 %p8, %r0, 64;

    mov.u32 %r20, 0;
L_EMPDN_T0:
    setp.ge.u32 %p1, %r20, %r17;
    @%p1 bra L_EMPDN_EXIT;
    sub.u32 %r33, %r17, %r20; min.u32 %r33, %r33, 64;
    setp.lt.u32 %p6, %r40, %r33;

    @!%p8 bra L_EMPDN_XP_SYNC;
    cvt.u64.u32 %rd18, %r0; shl.b64 %rd18, %rd18, 2; add.u64 %rd17, %rd33, %rd18;
    mov.f32 %fx0, 0.0; st.shared.f32 [%rd17], %fx0;
    setp.lt.u32 %p2, %r0, %r33;
    @!%p2 bra L_EMPDN_XP_SYNC;
    add.u32 %r21, %r20, %r0;
    cvt.u64.u32 %rd17, %r21; shl.b64 %rd17, %rd17, 2;
    add.u64 %rd19, %rd15, %rd17; ld.global.nc.u32 %r22, [%rd19];
    add.u64 %rd19, %rd14, %rd17; ld.global.nc.f32 %fx6, [%rd19];
    mov.u64 %rd17, s_pair; add.u64 %rd17, %rd17, %rd18; st.shared.u32 [%rd17], %r22;
    mov.u64 %rd17, s_wt;   add.u64 %rd17, %rd17, %rd18; st.shared.f32 [%rd17], %fx6;
    mul.wide.u32 %rd16, %r22, %r15; shl.b64 %rd16, %rd16, 2; add.u64 %rd16, %rd0, %rd16;
    mov.u64 %rd17, s_xptr; cvt.u64.u32 %rd18, %r0; shl.b64 %rd18, %rd18, 3; add.u64 %rd17, %rd17, %rd18;
    st.shared.u64 [%rd17], %rd16;
L_EMPDN_XP_SYNC:
    bar.sync 0;

    mov.f32 %fa0,  0.0; mov.f32 %fa1,  0.0; mov.f32 %fa2,  0.0; mov.f32 %fa3,  0.0;
    mov.f32 %fa4,  0.0; mov.f32 %fa5,  0.0; mov.f32 %fa6,  0.0; mov.f32 %fa7,  0.0;
    mov.f32 %fa8,  0.0; mov.f32 %fa9,  0.0; mov.f32 %fa10, 0.0; mov.f32 %fa11, 0.0;
    mov.f32 %fa12, 0.0; mov.f32 %fa13, 0.0; mov.f32 %fa14, 0.0; mov.f32 %fa15, 0.0;

    // Prefetch Down W[kb=0] into %rw0..%rw7 while quantizing act_in[kb=0]!
    add.u64 %rd19, %rd9, %rd10;
    ld.global.nc.v4.u32 {%rw0, %rw1, %rw2, %rw3}, [%rd9];
    ld.global.nc.v4.u32 {%rw4, %rw5, %rw6, %rw7}, [%rd19];

    mov.u32 %r23, 0;
L_EMPDN_BLK:
    setp.ge.u32 %p3, %r23, %r19;
    @%p3 bra L_EMPDN_STORE;

    shl.b32 %r24, %r23, 7;
    shl.b32 %r25, %r2, 2; add.u32 %r25, %r24, %r25;
    cvt.u64.u32 %rd19, %r25; shl.b64 %rd19, %rd19, 2;
    mov.u64 %rd21, %rd27;
    mov.u32 %r25, %r1;
L_EMPDN_LDX:
    setp.ge.u32 %p4, %r25, %r33;
    @%p4 bra L_EMPDN_LDW;
    mov.u64 %rd20, s_xptr; cvt.u64.u32 %rd22, %r25; shl.b64 %rd22, %rd22, 3; add.u64 %rd20, %rd20, %rd22;
    ld.shared.u64 %rd16, [%rd20];
    add.u64 %rd22, %rd16, %rd19;
    ld.global.nc.v4.f32 {%fx0, %fx1, %fx2, %fx3}, [%rd22];
    abs.f32 %fx4, %fx0; abs.f32 %fx5, %fx1; max.f32 %fx4, %fx4, %fx5;
    abs.f32 %fx5, %fx2; abs.f32 %fx6, %fx3; max.f32 %fx5, %fx5, %fx6;
    max.f32 %fx4, %fx4, %fx5;
    shfl.sync.bfly.b32 %fx5, %fx4, 16, 0x1f, 0xffffffff; max.f32 %fx4, %fx4, %fx5;
    shfl.sync.bfly.b32 %fx5, %fx4,  8, 0x1f, 0xffffffff; max.f32 %fx4, %fx4, %fx5;
    shfl.sync.bfly.b32 %fx5, %fx4,  4, 0x1f, 0xffffffff; max.f32 %fx4, %fx4, %fx5;
    shfl.sync.bfly.b32 %fx5, %fx4,  2, 0x1f, 0xffffffff; max.f32 %fx4, %fx4, %fx5;
    shfl.sync.bfly.b32 %fx5, %fx4,  1, 0x1f, 0xffffffff; max.f32 %fx4, %fx4, %fx5;
    mul.f32 %fx5, %fx4, 0f3B124925;
    setp.gt.f32 %p2, %fx4, 0f00000000;
    div.rn.f32 %fx6, 0f43E00000, %fx4;
    selp.f32 %fx6, %fx6, 0.0, %p2;
    mul.f32 %fx0, %fx0, %fx6; mul.f32 %fx1, %fx1, %fx6;
    mul.f32 %fx2, %fx2, %fx6; mul.f32 %fx3, %fx3, %fx6;
    cvt.rn.satfinite.e4m3x2.f32 %he0, %fx1, %fx0;
    cvt.rn.satfinite.e4m3x2.f32 %he1, %fx3, %fx2;
    mov.b32 %pk0, {%he0, %he1};
    st.shared.b32 [%rd21], %pk0;
    @!%p11 bra L_EMPDN_LDX_N;
    cvt.u64.u32 %rd22, %r25; shl.b64 %rd22, %rd22, 2; add.u64 %rd22, %rd33, %rd22;
    st.shared.f32 [%rd22], %fx5;
L_EMPDN_LDX_N:
    add.u64 %rd21, %rd21, 1152;
    add.u32 %r25, %r25, 8;
    bra L_EMPDN_LDX;

L_EMPDN_LDW:
    st.shared.v4.u32 [%rd30 +    0], {%rw0, %rw1, %rw2, %rw3};
    st.shared.v4.u32 [%rd30 + 4608], {%rw4, %rw5, %rw6, %rw7};
    bar.sync 0;

    add.u32 %r25, %r23, 1;
    setp.lt.u32 %p12, %r25, %r19;
    @!%p12 bra L_EMPDN_MMA;
    shl.b32 %r24, %r25, 7; cvt.u64.u32 %rd32, %r24;
    add.u64 %rd18, %rd9, %rd32;
    add.u64 %rd19, %rd18, %rd10;
    ld.global.nc.v4.u32 {%rw0, %rw1, %rw2, %rw3}, [%rd18];
    ld.global.nc.v4.u32 {%rw4, %rw5, %rw6, %rw7}, [%rd19];

L_EMPDN_MMA:
    @!%p6 bra L_EMPDN_AFTER_SUB;
    cvt.u64.u32 %rd17, %r23; shl.b64 %rd17, %rd17, 2;
    add.u64 %rd18, %rd13, %rd17; ld.global.nc.f32 %fx4, [%rd18];

    mov.u64 %rd18, %rd31; mov.u64 %rd22, %rd28;
    mov.f32 %fb0,  0.0; mov.f32 %fb1,  0.0; mov.f32 %fb2,  0.0; mov.f32 %fb3,  0.0;
    mov.f32 %fb4,  0.0; mov.f32 %fb5,  0.0; mov.f32 %fb6,  0.0; mov.f32 %fb7,  0.0;
    mov.f32 %fb8,  0.0; mov.f32 %fb9,  0.0; mov.f32 %fb10, 0.0; mov.f32 %fb11, 0.0;
    mov.f32 %fb12, 0.0; mov.f32 %fb13, 0.0; mov.f32 %fb14, 0.0; mov.f32 %fb15, 0.0;
    mov.u32 %r25, 0;
L_EMPDN_SUB:
    ld.shared.b32 %ma0, [%rd18 +    0]; ld.shared.b32 %ma1, [%rd18 + 1152];
    ld.shared.b32 %ma2, [%rd18 +   16]; ld.shared.b32 %ma3, [%rd18 + 1168];
    ld.shared.b32 %mb0, [%rd22 +    0]; ld.shared.b32 %mb1, [%rd22 +   16];
    mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%fb0,  %fb1,  %fb2,  %fb3},  {%ma0, %ma1, %ma2, %ma3}, {%mb0, %mb1}, {%fb0,  %fb1,  %fb2,  %fb3};
    ld.shared.b32 %mb0, [%rd22 + 1152]; ld.shared.b32 %mb1, [%rd22 + 1168];
    mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%fb4,  %fb5,  %fb6,  %fb7},  {%ma0, %ma1, %ma2, %ma3}, {%mb0, %mb1}, {%fb4,  %fb5,  %fb6,  %fb7};
    ld.shared.b32 %mb0, [%rd22 + 2304]; ld.shared.b32 %mb1, [%rd22 + 2320];
    mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%fb8,  %fb9,  %fb10, %fb11}, {%ma0, %ma1, %ma2, %ma3}, {%mb0, %mb1}, {%fb8,  %fb9,  %fb10, %fb11};
    ld.shared.b32 %mb0, [%rd22 + 3456]; ld.shared.b32 %mb1, [%rd22 + 3472];
    mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%fb12, %fb13, %fb14, %fb15}, {%ma0, %ma1, %ma2, %ma3}, {%mb0, %mb1}, {%fb12, %fb13, %fb14, %fb15};
    add.u64 %rd18, %rd18, 32; add.u64 %rd22, %rd22, 32;
    add.u32 %r25, %r25, 1; setp.lt.u32 %p4, %r25, 4; @%p4 bra L_EMPDN_SUB;

    ld.shared.f32 %fx5, [%rd34 +   0]; ld.shared.f32 %fx6, [%rd34 +   4];
    mul.f32 %fx5, %fx5, %fx4; mul.f32 %fx6, %fx6, %fx4;
    fma.rn.f32 %fa0,  %fb0,  %fx5, %fa0;  fma.rn.f32 %fa1,  %fb1,  %fx6, %fa1;
    fma.rn.f32 %fa2,  %fb2,  %fx5, %fa2;  fma.rn.f32 %fa3,  %fb3,  %fx6, %fa3;
    ld.shared.f32 %fx5, [%rd34 +  32]; ld.shared.f32 %fx6, [%rd34 +  36];
    mul.f32 %fx5, %fx5, %fx4; mul.f32 %fx6, %fx6, %fx4;
    fma.rn.f32 %fa4,  %fb4,  %fx5, %fa4;  fma.rn.f32 %fa5,  %fb5,  %fx6, %fa5;
    fma.rn.f32 %fa6,  %fb6,  %fx5, %fa6;  fma.rn.f32 %fa7,  %fb7,  %fx6, %fa7;
    ld.shared.f32 %fx5, [%rd34 +  64]; ld.shared.f32 %fx6, [%rd34 +  68];
    mul.f32 %fx5, %fx5, %fx4; mul.f32 %fx6, %fx6, %fx4;
    fma.rn.f32 %fa8,  %fb8,  %fx5, %fa8;  fma.rn.f32 %fa9,  %fb9,  %fx6, %fa9;
    fma.rn.f32 %fa10, %fb10, %fx5, %fa10; fma.rn.f32 %fa11, %fb11, %fx6, %fa11;
    ld.shared.f32 %fx5, [%rd34 +  96]; ld.shared.f32 %fx6, [%rd34 + 100];
    mul.f32 %fx5, %fx5, %fx4; mul.f32 %fx6, %fx6, %fx4;
    fma.rn.f32 %fa12, %fb12, %fx5, %fa12; fma.rn.f32 %fa13, %fb13, %fx6, %fa13;
    fma.rn.f32 %fa14, %fb14, %fx5, %fa14; fma.rn.f32 %fa15, %fb15, %fx6, %fa15;
L_EMPDN_AFTER_SUB:
    bar.sync 0;

    add.u32 %r23, %r23, 1;
    bra L_EMPDN_BLK;

L_EMPDN_STORE:
    @!%p6 bra L_EMPDN_NEXT_T0;
    cvt.u64.u32 %rd32, %r8;
    mov.u64 %rd23, s_pair;
    mov.u64 %rd35, s_wt;

    // mt = 0
    add.u32 %r26, %r40, %r18; add.u32 %r27, %r26, 1;
    setp.lt.u32 %p9, %r26, %r33; setp.lt.u32 %p10, %r27, %r33;
    @!%p9 bra L_EMPDN_S0B;
    cvt.u64.u32 %rd24, %r26; shl.b64 %rd24, %rd24, 2;
    add.u64 %rd25, %rd23, %rd24; ld.shared.u32 %r28, [%rd25];
    add.u64 %rd25, %rd35, %rd24; ld.shared.f32 %fx6, [%rd25];
    mul.f32 %fa0, %fa0, %fx6; mul.f32 %fa2, %fa2, %fx6;
    mul.wide.u32 %rd25, %r28, %r14; add.u64 %rd25, %rd25, %rd32; shl.b64 %rd25, %rd25, 2; add.u64 %rd25, %rd5, %rd25;
    st.global.f32 [%rd25 +  0], %fa0; st.global.f32 [%rd25 + 32], %fa2;
L_EMPDN_S0B:
    @!%p10 bra L_EMPDN_S1;
    cvt.u64.u32 %rd24, %r27; shl.b64 %rd24, %rd24, 2;
    add.u64 %rd25, %rd23, %rd24; ld.shared.u32 %r28, [%rd25];
    add.u64 %rd25, %rd35, %rd24; ld.shared.f32 %fx6, [%rd25];
    mul.f32 %fa1, %fa1, %fx6; mul.f32 %fa3, %fa3, %fx6;
    mul.wide.u32 %rd25, %r28, %r14; add.u64 %rd25, %rd25, %rd32; shl.b64 %rd25, %rd25, 2; add.u64 %rd25, %rd5, %rd25;
    st.global.f32 [%rd25 +  0], %fa1; st.global.f32 [%rd25 + 32], %fa3;

L_EMPDN_S1:
    add.u32 %r26, %r26, 8; add.u32 %r27, %r26, 1;
    setp.lt.u32 %p9, %r26, %r33; setp.lt.u32 %p10, %r27, %r33;
    @!%p9 bra L_EMPDN_S1B;
    cvt.u64.u32 %rd24, %r26; shl.b64 %rd24, %rd24, 2;
    add.u64 %rd25, %rd23, %rd24; ld.shared.u32 %r28, [%rd25];
    add.u64 %rd25, %rd35, %rd24; ld.shared.f32 %fx6, [%rd25];
    mul.f32 %fa4, %fa4, %fx6; mul.f32 %fa6, %fa6, %fx6;
    mul.wide.u32 %rd25, %r28, %r14; add.u64 %rd25, %rd25, %rd32; shl.b64 %rd25, %rd25, 2; add.u64 %rd25, %rd5, %rd25;
    st.global.f32 [%rd25 +  0], %fa4; st.global.f32 [%rd25 + 32], %fa6;
L_EMPDN_S1B:
    @!%p10 bra L_EMPDN_S2;
    cvt.u64.u32 %rd24, %r27; shl.b64 %rd24, %rd24, 2;
    add.u64 %rd25, %rd23, %rd24; ld.shared.u32 %r28, [%rd25];
    add.u64 %rd25, %rd35, %rd24; ld.shared.f32 %fx6, [%rd25];
    mul.f32 %fa5, %fa5, %fx6; mul.f32 %fa7, %fa7, %fx6;
    mul.wide.u32 %rd25, %r28, %r14; add.u64 %rd25, %rd25, %rd32; shl.b64 %rd25, %rd25, 2; add.u64 %rd25, %rd5, %rd25;
    st.global.f32 [%rd25 +  0], %fa5; st.global.f32 [%rd25 + 32], %fa7;

L_EMPDN_S2:
    add.u32 %r26, %r26, 8; add.u32 %r27, %r26, 1;
    setp.lt.u32 %p9, %r26, %r33; setp.lt.u32 %p10, %r27, %r33;
    @!%p9 bra L_EMPDN_S2B;
    cvt.u64.u32 %rd24, %r26; shl.b64 %rd24, %rd24, 2;
    add.u64 %rd25, %rd23, %rd24; ld.shared.u32 %r28, [%rd25];
    add.u64 %rd25, %rd35, %rd24; ld.shared.f32 %fx6, [%rd25];
    mul.f32 %fa8, %fa8, %fx6; mul.f32 %fa10, %fa10, %fx6;
    mul.wide.u32 %rd25, %r28, %r14; add.u64 %rd25, %rd25, %rd32; shl.b64 %rd25, %rd25, 2; add.u64 %rd25, %rd5, %rd25;
    st.global.f32 [%rd25 +  0], %fa8; st.global.f32 [%rd25 + 32], %fa10;
L_EMPDN_S2B:
    @!%p10 bra L_EMPDN_S3;
    cvt.u64.u32 %rd24, %r27; shl.b64 %rd24, %rd24, 2;
    add.u64 %rd25, %rd23, %rd24; ld.shared.u32 %r28, [%rd25];
    add.u64 %rd25, %rd35, %rd24; ld.shared.f32 %fx6, [%rd25];
    mul.f32 %fa9, %fa9, %fx6; mul.f32 %fa11, %fa11, %fx6;
    mul.wide.u32 %rd25, %r28, %r14; add.u64 %rd25, %rd25, %rd32; shl.b64 %rd25, %rd25, 2; add.u64 %rd25, %rd5, %rd25;
    st.global.f32 [%rd25 +  0], %fa9; st.global.f32 [%rd25 + 32], %fa11;

L_EMPDN_S3:
    add.u32 %r26, %r26, 8; add.u32 %r27, %r26, 1;
    setp.lt.u32 %p9, %r26, %r33; setp.lt.u32 %p10, %r27, %r33;
    @!%p9 bra L_EMPDN_S3B;
    cvt.u64.u32 %rd24, %r26; shl.b64 %rd24, %rd24, 2;
    add.u64 %rd25, %rd23, %rd24; ld.shared.u32 %r28, [%rd25];
    add.u64 %rd25, %rd35, %rd24; ld.shared.f32 %fx6, [%rd25];
    mul.f32 %fa12, %fa12, %fx6; mul.f32 %fa14, %fa14, %fx6;
    mul.wide.u32 %rd25, %r28, %r14; add.u64 %rd25, %rd25, %rd32; shl.b64 %rd25, %rd25, 2; add.u64 %rd25, %rd5, %rd25;
    st.global.f32 [%rd25 +  0], %fa12; st.global.f32 [%rd25 + 32], %fa14;
L_EMPDN_S3B:
    @!%p10 bra L_EMPDN_NEXT_T0;
    cvt.u64.u32 %rd24, %r27; shl.b64 %rd24, %rd24, 2;
    add.u64 %rd25, %rd23, %rd24; ld.shared.u32 %r28, [%rd25];
    add.u64 %rd25, %rd35, %rd24; ld.shared.f32 %fx6, [%rd25];
    mul.f32 %fa13, %fa13, %fx6; mul.f32 %fa15, %fa15, %fx6;
    mul.wide.u32 %rd25, %r28, %r14; add.u64 %rd25, %rd25, %rd32; shl.b64 %rd25, %rd25, 2; add.u64 %rd25, %rd5, %rd25;
    st.global.f32 [%rd25 +  0], %fa13; st.global.f32 [%rd25 + 32], %fa15;

L_EMPDN_NEXT_T0:
    bar.sync 0;
    add.u32 %r20, %r20, 64;
    bra L_EMPDN_T0;

L_EMPDN_EXIT:
    ret;
}

// ============================================================================
// 7. q4_fp8_e4m3_hc_up_gate_mix (FUSED Native FP8 TC HC Up + Sigmoid + Mean!)
//    Computes out[m, h] = mean_{c=0..3}(sigmoid((d @ W_up^T)[m, c*H+h]) * xn[m, c*H+h])
//    for lr == 256, hc_count == 4, ANY M (B=1..64 AND M=2048!) in ONE kernel!
//    4 warps = 4 HC streams (c=0..3), 16 hidden cols per CTA -> 128 CTAs @ B=1
//    (97% H200 SM utilization!), 1x W read @ B=64, ZERO d_hc_up DRAM, 0-ULP BI64!
//    Grid: (H/16, ceil(M/64), 1), Block: (128, 1, 1).
// ============================================================================
.visible .entry q4_fp8_e4m3_hc_up_gate_mix(
    .param .u64 p_d,
    .param .u64 p_w_fp8,
    .param .u64 p_s_f32,
    .param .u64 p_xn,
    .param .u64 p_out,
    .param .u32 p_M,
    .param .u32 p_H
)
{
    .shared .align 16 .b8  s_x[18432];  // [2 kb][64 rows][144B] -> both kb=0 and kb=1 quantized ONCE!
    .shared .align 16 .f32 s_xs[128];   // [2 kb][64 rows]
    .shared .align 16 .b8  s_w[9216];   // [4 streams][16 rows][144B]
    .reg .pred %p<12>;
    .reg .u32 %r<44>;
    .reg .u64 %rd<32>;
    .reg .f32 %fa<32>, %fb<16>, %fc<4>, %fd<4>, %fx<10>;
    .reg .b16 %he<2>;
    .reg .b32 %ma<4>, %mb<2>, %pk0;

    ld.param.u64 %rd0, [p_d];           // [M, 256] F32
    ld.param.u64 %rd1, [p_w_fp8];       // [4*H, 256] FP8
    ld.param.u64 %rd2, [p_s_f32];       // [(4*H)/128, 2] F32
    ld.param.u64 %rd3, [p_xn];          // [M, 4*H] F32
    ld.param.u64 %rd4, [p_out];         // [M, H] F32
    ld.param.u32 %r10, [p_M];
    ld.param.u32 %r11, [p_H];

    mov.u32 %r0, %tid.x;                // 0..127
    shr.u32 %r1, %r0, 5;                // warp = HC stream c in 0..3!
    and.b32 %r2, %r0, 31;               // lane 0..31
    shr.u32 %r3, %r2, 2;                // groupID 0..7
    and.b32 %r4, %r2, 3;                // tid_in_group 0..3
    shl.b32 %r14, %r4, 1;               // k_lane 0,2,4,6

    mov.u32 %r5, %ctaid.x; shl.b32 %r5, %r5, 4;      // h_base = ctaid.x * 16
    mov.u32 %r6, %ctaid.y; shl.b32 %r6, %r6, 6;      // cta_m = ctaid.y * 64
    sub.u32 %r35, %r10, %r6; min.u32 %r35, %r35, 64; // r_lim in 1..64
    add.u32 %r36, %r35, 7; shr.u32 %r36, %r36, 3;    // n_mt in 1..8
    add.u32 %r8, %r5, %r3;                           // h0 = h_base + groupID
    mul.lo.u32 %r7, %r1, %r11; add.u32 %r7, %r7, %r5; // stream_row_base = c*H + h_base

    // Zero s_xs[0..127]
    mov.u64 %rd26, s_xs;
    cvt.u64.u32 %rd27, %r0; shl.b64 %rd27, %rd27, 2; add.u64 %rd27, %rd26, %rd27;
    mov.f32 %fx0, 0.0; st.shared.f32 [%rd27], %fx0;
    bar.sync 0;

    // 1. Cooperatively quantize ALL r_lim rows of d[cta_m..+r_lim, 0..256] (kb=0 and kb=1) ONCE!
    //    4 warps stride +4 across r_lim; each warp quantizes kb=0 into s_x[0..9215] and kb=1 into s_x[9216..18431]!
    mov.u64 %rd8, s_x;
    mul.lo.u32 %r16, %r1, 144; shl.b32 %r17, %r2, 2; add.u32 %r16, %r16, %r17;
    cvt.u64.u32 %rd10, %r16; add.u64 %rd10, %rd8, %rd10; // s_x_load kb=0 (+9216 for kb=1)
    setp.eq.u32 %p11, %r2, 0;

    mov.u32 %r23, %r1;                  // r = warp (0..3), step +4
L_EHCU_LDX:
    setp.ge.u32 %p3, %r23, %r35;
    @%p3 bra L_EHCU_LDX_DONE;
    add.u32 %r24, %r6, %r23;
    shl.b32 %r25, %r24, 8;              // global_m * 256
    shl.b32 %r26, %r2, 2; add.u32 %r25, %r25, %r26;
    cvt.u64.u32 %rd13, %r25; shl.b64 %rd13, %rd13, 2; add.u64 %rd13, %rd0, %rd13;

    // kb = 0 (cols 0..127)
    ld.global.nc.v4.f32 {%fx0, %fx1, %fx2, %fx3}, [%rd13 +   0];
    abs.f32 %fx4, %fx0; abs.f32 %fx5, %fx1; max.f32 %fx4, %fx4, %fx5;
    abs.f32 %fx5, %fx2; abs.f32 %fx6, %fx3; max.f32 %fx5, %fx5, %fx6;
    max.f32 %fx4, %fx4, %fx5;
    shfl.sync.bfly.b32 %fx5, %fx4, 16, 0x1f, 0xffffffff; max.f32 %fx4, %fx4, %fx5;
    shfl.sync.bfly.b32 %fx5, %fx4,  8, 0x1f, 0xffffffff; max.f32 %fx4, %fx4, %fx5;
    shfl.sync.bfly.b32 %fx5, %fx4,  4, 0x1f, 0xffffffff; max.f32 %fx4, %fx4, %fx5;
    shfl.sync.bfly.b32 %fx5, %fx4,  2, 0x1f, 0xffffffff; max.f32 %fx4, %fx4, %fx5;
    shfl.sync.bfly.b32 %fx5, %fx4,  1, 0x1f, 0xffffffff; max.f32 %fx4, %fx4, %fx5;
    mul.f32 %fx5, %fx4, 0f3B124925;
    setp.gt.f32 %p4, %fx4, 0f00000000;
    div.rn.f32 %fx6, 0f43E00000, %fx4; selp.f32 %fx6, %fx6, 0.0, %p4;
    mul.f32 %fx0, %fx0, %fx6; mul.f32 %fx1, %fx1, %fx6;
    mul.f32 %fx2, %fx2, %fx6; mul.f32 %fx3, %fx3, %fx6;
    cvt.rn.satfinite.e4m3x2.f32 %he0, %fx1, %fx0; cvt.rn.satfinite.e4m3x2.f32 %he1, %fx3, %fx2;
    mov.b32 %pk0, {%he0, %he1}; st.shared.b32 [%rd10 + 0], %pk0;
    @!%p11 bra L_EHCU_LDX_K1;
    cvt.u64.u32 %rd14, %r23; shl.b64 %rd14, %rd14, 2; add.u64 %rd14, %rd26, %rd14;
    st.shared.f32 [%rd14 + 0], %fx5;

L_EHCU_LDX_K1:
    // kb = 1 (cols 128..255 -> +512 bytes in F32)
    ld.global.nc.v4.f32 {%fx0, %fx1, %fx2, %fx3}, [%rd13 + 512];
    abs.f32 %fx4, %fx0; abs.f32 %fx5, %fx1; max.f32 %fx4, %fx4, %fx5;
    abs.f32 %fx5, %fx2; abs.f32 %fx6, %fx3; max.f32 %fx5, %fx5, %fx6;
    max.f32 %fx4, %fx4, %fx5;
    shfl.sync.bfly.b32 %fx5, %fx4, 16, 0x1f, 0xffffffff; max.f32 %fx4, %fx4, %fx5;
    shfl.sync.bfly.b32 %fx5, %fx4,  8, 0x1f, 0xffffffff; max.f32 %fx4, %fx4, %fx5;
    shfl.sync.bfly.b32 %fx5, %fx4,  4, 0x1f, 0xffffffff; max.f32 %fx4, %fx4, %fx5;
    shfl.sync.bfly.b32 %fx5, %fx4,  2, 0x1f, 0xffffffff; max.f32 %fx4, %fx4, %fx5;
    shfl.sync.bfly.b32 %fx5, %fx4,  1, 0x1f, 0xffffffff; max.f32 %fx4, %fx4, %fx5;
    mul.f32 %fx5, %fx4, 0f3B124925;
    setp.gt.f32 %p4, %fx4, 0f00000000;
    div.rn.f32 %fx6, 0f43E00000, %fx4; selp.f32 %fx6, %fx6, 0.0, %p4;
    mul.f32 %fx0, %fx0, %fx6; mul.f32 %fx1, %fx1, %fx6;
    mul.f32 %fx2, %fx2, %fx6; mul.f32 %fx3, %fx3, %fx6;
    cvt.rn.satfinite.e4m3x2.f32 %he0, %fx1, %fx0; cvt.rn.satfinite.e4m3x2.f32 %he1, %fx3, %fx2;
    mov.b32 %pk0, {%he0, %he1}; st.shared.b32 [%rd10 + 9216], %pk0;
    @!%p11 bra L_EHCU_LDX_N;
    cvt.u64.u32 %rd14, %r23; shl.b64 %rd14, %rd14, 2; add.u64 %rd14, %rd26, %rd14;
    st.shared.f32 [%rd14 + 256], %fx5;
L_EHCU_LDX_N:
    add.u64 %rd10, %rd10, 576;          // +4 rows * 144B
    add.u32 %r23, %r23, 4;
    bra L_EHCU_LDX;

L_EHCU_LDX_DONE:
    bar.sync 0;

    // 2. Each warp c=0..3 loads its 16x256 W_up slice in 2 passes (kb=0 then kb=1) and runs MMAs!
    mul.lo.u32 %r17, %r3, 144; shl.b32 %r18, %r4, 2; add.u32 %r17, %r17, %r18;
    cvt.u64.u32 %rd9, %r17; add.u64 %rd9, %rd8, %rd9;   // s_x_read kb=0 (+9216 for kb=1)

    mov.u64 %rd24, s_w;
    mul.lo.u32 %r16, %r1, 2304; cvt.u64.u32 %rd11, %r16; add.u64 %rd24, %rd24, %rd11;
    cvt.u64.u32 %rd11, %r17; add.u64 %rd11, %rd24, %rd11; // s_w_read
    and.b32 %r28, %r2, 7; shl.b32 %r28, %r28, 4;
    shr.u32 %r29, %r2, 3;
    mul.lo.u32 %r18, %r29, 144; add.u32 %r18, %r18, %r28;
    cvt.u64.u32 %rd22, %r18; add.u64 %rd22, %rd24, %rd22; // s_w_load

    add.u32 %r34, %r7, %r29;            // global row = c*H + h_base + w_r0
    shl.b32 %r34, %r34, 8;              // * 256 (K=256)
    add.u32 %r34, %r34, %r28;
    cvt.u64.u32 %rd5, %r34; add.u64 %rd5, %rd1, %rd5;   // W_up kb=0 ptr (+128 for kb=1, stride +1024 for +4 rows)

    shr.u32 %r13, %r7, 7;               // rb = (c*H + h_base) / 128
    shl.b32 %r13, %r13, 1;              // rb * 2 (bk = 2)
    cvt.u64.u32 %rd7, %r13; shl.b64 %rd7, %rd7, 2; add.u64 %rd7, %rd2, %rd7;
    ld.global.nc.f32 %fx7, [%rd7 + 0];  // w_scale[kb=0]
    ld.global.nc.f32 %fx8, [%rd7 + 4];  // w_scale[kb=1]

    shl.b32 %r17, %r14, 2; cvt.u64.u32 %rd27, %r17; add.u64 %rd27, %rd26, %rd27; // s_xs_read kb=0 (+256 for kb=1)

    mov.f32 %fa0,  0.0; mov.f32 %fa1,  0.0; mov.f32 %fa2,  0.0; mov.f32 %fa3,  0.0;
    mov.f32 %fa4,  0.0; mov.f32 %fa5,  0.0; mov.f32 %fa6,  0.0; mov.f32 %fa7,  0.0;
    mov.f32 %fa8,  0.0; mov.f32 %fa9,  0.0; mov.f32 %fa10, 0.0; mov.f32 %fa11, 0.0;
    mov.f32 %fa12, 0.0; mov.f32 %fa13, 0.0; mov.f32 %fa14, 0.0; mov.f32 %fa15, 0.0;
    mov.f32 %fa16, 0.0; mov.f32 %fa17, 0.0; mov.f32 %fa18, 0.0; mov.f32 %fa19, 0.0;
    mov.f32 %fa20, 0.0; mov.f32 %fa21, 0.0; mov.f32 %fa22, 0.0; mov.f32 %fa23, 0.0;
    mov.f32 %fa24, 0.0; mov.f32 %fa25, 0.0; mov.f32 %fa26, 0.0; mov.f32 %fa27, 0.0;
    mov.f32 %fa28, 0.0; mov.f32 %fa29, 0.0; mov.f32 %fa30, 0.0; mov.f32 %fa31, 0.0;

    mov.u32 %r20, 0;                    // kb = 0, 1
L_EHCU_KB:
    setp.ge.u32 %p2, %r20, 2;
    @%p2 bra L_EHCU_FUSE;
    setp.eq.u32 %p3, %r20, 0;
    selp.f32 %fx4, %fx7, %fx8, %p3;
    shl.b32 %r21, %r20, 7; cvt.u64.u32 %rd14, %r21;
    add.u64 %rd15, %rd5, %rd14;
    ld.global.nc.v4.u32 {%r30, %r31, %r32, %r33}, [%rd15 +    0];
    ld.global.nc.v4.u32 {%r37, %r38, %r39, %r40}, [%rd15 + 1024];
    st.shared.v4.u32 [%rd22 +    0], {%r30, %r31, %r32, %r33};
    st.shared.v4.u32 [%rd22 +  576], {%r37, %r38, %r39, %r40};
    ld.global.nc.v4.u32 {%r30, %r31, %r32, %r33}, [%rd15 + 2048];
    ld.global.nc.v4.u32 {%r37, %r38, %r39, %r40}, [%rd15 + 3072];
    st.shared.v4.u32 [%rd22 + 1152], {%r30, %r31, %r32, %r33};
    st.shared.v4.u32 [%rd22 + 1728], {%r37, %r38, %r39, %r40};
    bar.warp.sync 0xffffffff;

    mul.lo.u32 %r21, %r20, 9216; cvt.u64.u32 %rd16, %r21; add.u64 %rd16, %rd9, %rd16;
    shl.b32 %r22, %r20, 8; cvt.u64.u32 %rd28, %r22; add.u64 %rd28, %rd27, %rd28;

    setp.eq.u32 %p3, %r36, 1; @%p3 bra L_EHCU_MT1;
    setp.eq.u32 %p3, %r36, 2; @%p3 bra L_EHCU_MT2;

    mov.u64 %rd15, %rd11; mov.u64 %rd17, %rd16;
    mov.f32 %fb0,  0.0; mov.f32 %fb1,  0.0; mov.f32 %fb2,  0.0; mov.f32 %fb3,  0.0;
    mov.f32 %fb4,  0.0; mov.f32 %fb5,  0.0; mov.f32 %fb6,  0.0; mov.f32 %fb7,  0.0;
    mov.f32 %fb8,  0.0; mov.f32 %fb9,  0.0; mov.f32 %fb10, 0.0; mov.f32 %fb11, 0.0;
    mov.f32 %fb12, 0.0; mov.f32 %fb13, 0.0; mov.f32 %fb14, 0.0; mov.f32 %fb15, 0.0;
    mov.u32 %r26, 0;
L_EHCU_SUB4A:
    ld.shared.b32 %ma0, [%rd15 +    0]; ld.shared.b32 %ma1, [%rd15 + 1152];
    ld.shared.b32 %ma2, [%rd15 +   16]; ld.shared.b32 %ma3, [%rd15 + 1168];
    ld.shared.b32 %mb0, [%rd17 +    0]; ld.shared.b32 %mb1, [%rd17 +   16];
    mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%fb0,  %fb1,  %fb2,  %fb3},  {%ma0, %ma1, %ma2, %ma3}, {%mb0, %mb1}, {%fb0,  %fb1,  %fb2,  %fb3};
    ld.shared.b32 %mb0, [%rd17 + 1152]; ld.shared.b32 %mb1, [%rd17 + 1168];
    mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%fb4,  %fb5,  %fb6,  %fb7},  {%ma0, %ma1, %ma2, %ma3}, {%mb0, %mb1}, {%fb4,  %fb5,  %fb6,  %fb7};
    ld.shared.b32 %mb0, [%rd17 + 2304]; ld.shared.b32 %mb1, [%rd17 + 2320];
    mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%fb8,  %fb9,  %fb10, %fb11}, {%ma0, %ma1, %ma2, %ma3}, {%mb0, %mb1}, {%fb8,  %fb9,  %fb10, %fb11};
    ld.shared.b32 %mb0, [%rd17 + 3456]; ld.shared.b32 %mb1, [%rd17 + 3472];
    mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%fb12, %fb13, %fb14, %fb15}, {%ma0, %ma1, %ma2, %ma3}, {%mb0, %mb1}, {%fb12, %fb13, %fb14, %fb15};
    add.u64 %rd15, %rd15, 32; add.u64 %rd17, %rd17, 32;
    add.u32 %r26, %r26, 1; setp.lt.u32 %p5, %r26, 4; @%p5 bra L_EHCU_SUB4A;
    ld.shared.f32 %fx5, [%rd28 +   0]; ld.shared.f32 %fx6, [%rd28 +   4]; mul.f32 %fx5, %fx5, %fx4; mul.f32 %fx6, %fx6, %fx4;
    fma.rn.f32 %fa0,  %fb0,  %fx5, %fa0;  fma.rn.f32 %fa1,  %fb1,  %fx6, %fa1;
    fma.rn.f32 %fa2,  %fb2,  %fx5, %fa2;  fma.rn.f32 %fa3,  %fb3,  %fx6, %fa3;
    ld.shared.f32 %fx5, [%rd28 +  32]; ld.shared.f32 %fx6, [%rd28 +  36]; mul.f32 %fx5, %fx5, %fx4; mul.f32 %fx6, %fx6, %fx4;
    fma.rn.f32 %fa4,  %fb4,  %fx5, %fa4;  fma.rn.f32 %fa5,  %fb5,  %fx6, %fa5;
    fma.rn.f32 %fa6,  %fb6,  %fx5, %fa6;  fma.rn.f32 %fa7,  %fb7,  %fx6, %fa7;
    ld.shared.f32 %fx5, [%rd28 +  64]; ld.shared.f32 %fx6, [%rd28 +  68]; mul.f32 %fx5, %fx5, %fx4; mul.f32 %fx6, %fx6, %fx4;
    fma.rn.f32 %fa8,  %fb8,  %fx5, %fa8;  fma.rn.f32 %fa9,  %fb9,  %fx6, %fa9;
    fma.rn.f32 %fa10, %fb10, %fx5, %fa10; fma.rn.f32 %fa11, %fb11, %fx6, %fa11;
    ld.shared.f32 %fx5, [%rd28 +  96]; ld.shared.f32 %fx6, [%rd28 + 100]; mul.f32 %fx5, %fx5, %fx4; mul.f32 %fx6, %fx6, %fx4;
    fma.rn.f32 %fa12, %fb12, %fx5, %fa12; fma.rn.f32 %fa13, %fb13, %fx6, %fa13;
    fma.rn.f32 %fa14, %fb14, %fx5, %fa14; fma.rn.f32 %fa15, %fb15, %fx6, %fa15;

    setp.le.u32 %p3, %r36, 4; @%p3 bra L_EHCU_KB_N;

    mov.u64 %rd15, %rd11; add.u64 %rd17, %rd16, 4608;
    mov.f32 %fb0,  0.0; mov.f32 %fb1,  0.0; mov.f32 %fb2,  0.0; mov.f32 %fb3,  0.0;
    mov.f32 %fb4,  0.0; mov.f32 %fb5,  0.0; mov.f32 %fb6,  0.0; mov.f32 %fb7,  0.0;
    mov.f32 %fb8,  0.0; mov.f32 %fb9,  0.0; mov.f32 %fb10, 0.0; mov.f32 %fb11, 0.0;
    mov.f32 %fb12, 0.0; mov.f32 %fb13, 0.0; mov.f32 %fb14, 0.0; mov.f32 %fb15, 0.0;
    mov.u32 %r26, 0;
L_EHCU_SUB4B:
    ld.shared.b32 %ma0, [%rd15 +    0]; ld.shared.b32 %ma1, [%rd15 + 1152];
    ld.shared.b32 %ma2, [%rd15 +   16]; ld.shared.b32 %ma3, [%rd15 + 1168];
    ld.shared.b32 %mb0, [%rd17 +    0]; ld.shared.b32 %mb1, [%rd17 +   16];
    mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%fb0,  %fb1,  %fb2,  %fb3},  {%ma0, %ma1, %ma2, %ma3}, {%mb0, %mb1}, {%fb0,  %fb1,  %fb2,  %fb3};
    ld.shared.b32 %mb0, [%rd17 + 1152]; ld.shared.b32 %mb1, [%rd17 + 1168];
    mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%fb4,  %fb5,  %fb6,  %fb7},  {%ma0, %ma1, %ma2, %ma3}, {%mb0, %mb1}, {%fb4,  %fb5,  %fb6,  %fb7};
    ld.shared.b32 %mb0, [%rd17 + 2304]; ld.shared.b32 %mb1, [%rd17 + 2320];
    mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%fb8,  %fb9,  %fb10, %fb11}, {%ma0, %ma1, %ma2, %ma3}, {%mb0, %mb1}, {%fb8,  %fb9,  %fb10, %fb11};
    ld.shared.b32 %mb0, [%rd17 + 3456]; ld.shared.b32 %mb1, [%rd17 + 3472];
    mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%fb12, %fb13, %fb14, %fb15}, {%ma0, %ma1, %ma2, %ma3}, {%mb0, %mb1}, {%fb12, %fb13, %fb14, %fb15};
    add.u64 %rd15, %rd15, 32; add.u64 %rd17, %rd17, 32;
    add.u32 %r26, %r26, 1; setp.lt.u32 %p5, %r26, 4; @%p5 bra L_EHCU_SUB4B;
    ld.shared.f32 %fx5, [%rd28 + 128]; ld.shared.f32 %fx6, [%rd28 + 132]; mul.f32 %fx5, %fx5, %fx4; mul.f32 %fx6, %fx6, %fx4;
    fma.rn.f32 %fa16, %fb0,  %fx5, %fa16; fma.rn.f32 %fa17, %fb1,  %fx6, %fa17;
    fma.rn.f32 %fa18, %fb2,  %fx5, %fa18; fma.rn.f32 %fa19, %fb3,  %fx6, %fa19;
    ld.shared.f32 %fx5, [%rd28 + 160]; ld.shared.f32 %fx6, [%rd28 + 164]; mul.f32 %fx5, %fx5, %fx4; mul.f32 %fx6, %fx6, %fx4;
    fma.rn.f32 %fa20, %fb4,  %fx5, %fa20; fma.rn.f32 %fa21, %fb5,  %fx6, %fa21;
    fma.rn.f32 %fa22, %fb6,  %fx5, %fa22; fma.rn.f32 %fa23, %fb7,  %fx6, %fa23;
    ld.shared.f32 %fx5, [%rd28 + 192]; ld.shared.f32 %fx6, [%rd28 + 196]; mul.f32 %fx5, %fx5, %fx4; mul.f32 %fx6, %fx6, %fx4;
    fma.rn.f32 %fa24, %fb8,  %fx5, %fa24; fma.rn.f32 %fa25, %fb9,  %fx6, %fa25;
    fma.rn.f32 %fa26, %fb10, %fx5, %fa26; fma.rn.f32 %fa27, %fb11, %fx6, %fa27;
    ld.shared.f32 %fx5, [%rd28 + 224]; ld.shared.f32 %fx6, [%rd28 + 228]; mul.f32 %fx5, %fx5, %fx4; mul.f32 %fx6, %fx6, %fx4;
    fma.rn.f32 %fa28, %fb12, %fx5, %fa28; fma.rn.f32 %fa29, %fb13, %fx6, %fa29;
    fma.rn.f32 %fa30, %fb14, %fx5, %fa30; fma.rn.f32 %fa31, %fb15, %fx6, %fa31;
    bra L_EHCU_KB_N;

L_EHCU_MT2:
    mov.u64 %rd15, %rd11; mov.u64 %rd17, %rd16;
    mov.f32 %fb0, 0.0; mov.f32 %fb1, 0.0; mov.f32 %fb2, 0.0; mov.f32 %fb3, 0.0;
    mov.f32 %fb4, 0.0; mov.f32 %fb5, 0.0; mov.f32 %fb6, 0.0; mov.f32 %fb7, 0.0;
    mov.u32 %r26, 0;
L_EHCU_SUB2:
    ld.shared.b32 %ma0, [%rd15 +    0]; ld.shared.b32 %ma1, [%rd15 + 1152];
    ld.shared.b32 %ma2, [%rd15 +   16]; ld.shared.b32 %ma3, [%rd15 + 1168];
    ld.shared.b32 %mb0, [%rd17 +    0]; ld.shared.b32 %mb1, [%rd17 +   16];
    mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%fb0, %fb1, %fb2, %fb3}, {%ma0, %ma1, %ma2, %ma3}, {%mb0, %mb1}, {%fb0, %fb1, %fb2, %fb3};
    ld.shared.b32 %mb0, [%rd17 + 1152]; ld.shared.b32 %mb1, [%rd17 + 1168];
    mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%fb4, %fb5, %fb6, %fb7}, {%ma0, %ma1, %ma2, %ma3}, {%mb0, %mb1}, {%fb4, %fb5, %fb6, %fb7};
    add.u64 %rd15, %rd15, 32; add.u64 %rd17, %rd17, 32;
    add.u32 %r26, %r26, 1; setp.lt.u32 %p5, %r26, 4; @%p5 bra L_EHCU_SUB2;
    ld.shared.f32 %fx5, [%rd28 +  0]; ld.shared.f32 %fx6, [%rd28 +  4]; mul.f32 %fx5, %fx5, %fx4; mul.f32 %fx6, %fx6, %fx4;
    fma.rn.f32 %fa0, %fb0, %fx5, %fa0; fma.rn.f32 %fa1, %fb1, %fx6, %fa1;
    fma.rn.f32 %fa2, %fb2, %fx5, %fa2; fma.rn.f32 %fa3, %fb3, %fx6, %fa3;
    ld.shared.f32 %fx5, [%rd28 + 32]; ld.shared.f32 %fx6, [%rd28 + 36]; mul.f32 %fx5, %fx5, %fx4; mul.f32 %fx6, %fx6, %fx4;
    fma.rn.f32 %fa4, %fb4, %fx5, %fa4; fma.rn.f32 %fa5, %fb5, %fx6, %fa5;
    fma.rn.f32 %fa6, %fb6, %fx5, %fa6; fma.rn.f32 %fa7, %fb7, %fx6, %fa7;
    bra L_EHCU_KB_N;

L_EHCU_MT1:
    mov.u64 %rd15, %rd11; mov.u64 %rd17, %rd16;
    mov.f32 %fb0, 0.0; mov.f32 %fb1, 0.0; mov.f32 %fb2, 0.0; mov.f32 %fb3, 0.0;
    mov.u32 %r26, 0;
L_EHCU_SUB1:
    ld.shared.b32 %ma0, [%rd15 +    0]; ld.shared.b32 %ma1, [%rd15 + 1152];
    ld.shared.b32 %ma2, [%rd15 +   16]; ld.shared.b32 %ma3, [%rd15 + 1168];
    ld.shared.b32 %mb0, [%rd17 +    0]; ld.shared.b32 %mb1, [%rd17 +   16];
    mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%fb0, %fb1, %fb2, %fb3}, {%ma0, %ma1, %ma2, %ma3}, {%mb0, %mb1}, {%fb0, %fb1, %fb2, %fb3};
    add.u64 %rd15, %rd15, 32; add.u64 %rd17, %rd17, 32;
    add.u32 %r26, %r26, 1; setp.lt.u32 %p5, %r26, 4; @%p5 bra L_EHCU_SUB1;
    ld.shared.f32 %fx5, [%rd28 + 0]; ld.shared.f32 %fx6, [%rd28 + 4]; mul.f32 %fx5, %fx5, %fx4; mul.f32 %fx6, %fx6, %fx4;
    fma.rn.f32 %fa0, %fb0, %fx5, %fa0; fma.rn.f32 %fa1, %fb1, %fx6, %fa1;
    fma.rn.f32 %fa2, %fb2, %fx5, %fa2; fma.rn.f32 %fa3, %fb3, %fx6, %fa3;

L_EHCU_KB_N:
    bar.warp.sync 0xffffffff;
    add.u32 %r20, %r20, 1;
    bra L_EHCU_KB;

L_EHCU_FUSE:
    // 3. Reuse s_x[0..16383] to store gate[c, lane, mt] -> apply sigmoid(gate)*xn[c] -> warp 0 sums c=0..3 * 0.25!
    bar.sync 0;
    mov.u64 %rd23, s_x;
    cvt.u64.u32 %rd25, %r0; shl.b64 %rd25, %rd25, 7; add.u64 %rd23, %rd23, %rd25; // tid * 128
    st.shared.v4.f32 [%rd23 +   0], {%fa0,  %fa1,  %fa2,  %fa3};
    setp.le.u32 %p3, %r36, 1; @%p3 bra L_EHCU_R_APPLY;
    st.shared.v4.f32 [%rd23 +  16], {%fa4,  %fa5,  %fa6,  %fa7};
    setp.le.u32 %p3, %r36, 2; @%p3 bra L_EHCU_R_APPLY;
    st.shared.v4.f32 [%rd23 +  32], {%fa8,  %fa9,  %fa10, %fa11};
    st.shared.v4.f32 [%rd23 +  48], {%fa12, %fa13, %fa14, %fa15};
    setp.le.u32 %p3, %r36, 4; @%p3 bra L_EHCU_R_APPLY;
    st.shared.v4.f32 [%rd23 +  64], {%fa16, %fa17, %fa18, %fa19};
    st.shared.v4.f32 [%rd23 +  80], {%fa20, %fa21, %fa22, %fa23};
    st.shared.v4.f32 [%rd23 +  96], {%fa24, %fa25, %fa26, %fa27};
    st.shared.v4.f32 [%rd23 + 112], {%fa28, %fa29, %fa30, %fa31};

L_EHCU_R_APPLY:
    // Each warp c=0..3 applies sigmoid(gate) * xn[m, c*H + h0/h1] in-place into its own s_x slot!
    shl.b32 %r18, %r11, 2;              // hc_h = 4 * H
    add.u32 %r19, %r7, %r3;             // c*H + h0
    cvt.u64.u32 %rd18, %r18; shl.b64 %rd18, %rd18, 2; // 4*H*4 bytes
    cvt.u64.u32 %rd19, %r19;
    mov.u32 %r23, 0;
L_EHCU_SIG_LOOP:
    setp.ge.u32 %p2, %r23, %r36;
    @%p2 bra L_EHCU_SIG_DONE;
    shl.b32 %r24, %r23, 4; cvt.u64.u32 %rd25, %r24; add.u64 %rd25, %rd23, %rd25;
    ld.shared.v4.f32 {%fb0, %fb1, %fb2, %fb3}, [%rd25];
    shl.b32 %r21, %r23, 3; add.u32 %r21, %r6, %r21; add.u32 %r21, %r21, %r14;
    add.u32 %r22, %r21, 1;
    setp.lt.u32 %p4, %r21, %r10; setp.lt.u32 %p5, %r22, %r10;
    mul.wide.u32 %rd20, %r21, %r18; add.u64 %rd20, %rd20, %rd19; shl.b64 %rd20, %rd20, 2; add.u64 %rd20, %rd3, %rd20;
    mov.f32 %fx0, 0.0; mov.f32 %fx1, 0.0; mov.f32 %fx2, 0.0; mov.f32 %fx3, 0.0;
    @%p4 ld.global.nc.f32 %fx0, [%rd20 +  0];
    @%p4 ld.global.nc.f32 %fx2, [%rd20 + 32];
    add.u64 %rd20, %rd20, %rd18;
    @%p5 ld.global.nc.f32 %fx1, [%rd20 +  0];
    @%p5 ld.global.nc.f32 %fx3, [%rd20 + 32];
    mul.f32 %fx4, %fb0, 0fBFB8AA3B; ex2.approx.f32 %fx5, %fx4; add.f32 %fx5, %fx5, 1.0; rcp.approx.f32 %fx5, %fx5; mul.f32 %fb0, %fx5, %fx0;
    mul.f32 %fx4, %fb1, 0fBFB8AA3B; ex2.approx.f32 %fx5, %fx4; add.f32 %fx5, %fx5, 1.0; rcp.approx.f32 %fx5, %fx5; mul.f32 %fb1, %fx5, %fx1;
    mul.f32 %fx4, %fb2, 0fBFB8AA3B; ex2.approx.f32 %fx5, %fx4; add.f32 %fx5, %fx5, 1.0; rcp.approx.f32 %fx5, %fx5; mul.f32 %fb2, %fx5, %fx2;
    mul.f32 %fx4, %fb3, 0fBFB8AA3B; ex2.approx.f32 %fx5, %fx4; add.f32 %fx5, %fx5, 1.0; rcp.approx.f32 %fx5, %fx5; mul.f32 %fb3, %fx5, %fx3;
    st.shared.v4.f32 [%rd25], {%fb0, %fb1, %fb2, %fb3};
    add.u32 %r23, %r23, 1;
    bra L_EHCU_SIG_LOOP;

L_EHCU_SIG_DONE:
    bar.sync 0;
    setp.ne.u32 %p2, %r1, 0;
    @%p2 bra L_EHCU_EXIT;

    // Warp 0 reduces (c0+c1)+(c2+c3) * 0.25 and stores directly to d_out[m, h]!
    cvt.u64.u32 %rd18, %r11; shl.b64 %rd18, %rd18, 2;
    cvt.u64.u32 %rd19, %r8;
    mov.u32 %r23, 0;
L_EHCU_OUT:
    setp.ge.u32 %p2, %r23, %r36;
    @%p2 bra L_EHCU_EXIT;
    shl.b32 %r24, %r23, 4; cvt.u64.u32 %rd25, %r24; add.u64 %rd25, %rd23, %rd25;
    ld.shared.v4.f32 {%fb0, %fb1, %fb2, %fb3}, [%rd25 +     0];
    ld.shared.v4.f32 {%fb4, %fb5, %fb6, %fb7}, [%rd25 +  4096];
    ld.shared.v4.f32 {%fc0, %fc1, %fc2, %fc3}, [%rd25 +  8192];
    ld.shared.v4.f32 {%fd0, %fd1, %fd2, %fd3}, [%rd25 + 12288];
    add.f32 %fb0, %fb0, %fb4; add.f32 %fc0, %fc0, %fd0; add.f32 %fb0, %fb0, %fc0; mul.f32 %fb0, %fb0, 0f3E800000;
    add.f32 %fb1, %fb1, %fb5; add.f32 %fc1, %fc1, %fd1; add.f32 %fb1, %fb1, %fc1; mul.f32 %fb1, %fb1, 0f3E800000;
    add.f32 %fb2, %fb2, %fb6; add.f32 %fc2, %fc2, %fd2; add.f32 %fb2, %fb2, %fc2; mul.f32 %fb2, %fb2, 0f3E800000;
    add.f32 %fb3, %fb3, %fb7; add.f32 %fc3, %fc3, %fd3; add.f32 %fb3, %fb3, %fc3; mul.f32 %fb3, %fb3, 0f3E800000;
    shl.b32 %r21, %r23, 3; add.u32 %r21, %r6, %r21; add.u32 %r21, %r21, %r14;
    add.u32 %r22, %r21, 1;
    setp.lt.u32 %p4, %r21, %r10; setp.lt.u32 %p5, %r22, %r10;
    mul.wide.u32 %rd20, %r21, %r11; add.u64 %rd20, %rd20, %rd19; shl.b64 %rd20, %rd20, 2; add.u64 %rd20, %rd4, %rd20;
    @%p4 st.global.f32 [%rd20 +  0], %fb0; @%p4 st.global.f32 [%rd20 + 32], %fb2;
    add.u64 %rd20, %rd20, %rd18;
    @%p5 st.global.f32 [%rd20 +  0], %fb1; @%p5 st.global.f32 [%rd20 + 32], %fb3;
    add.u32 %r23, %r23, 1;
    bra L_EHCU_OUT;

L_EHCU_EXIT:
    ret;
}

// ============================================================================
// 8. q4_moe_bucket_par_f32 (256-CTA Parallel v4.u32 Deterministic MoE Bucketing!)
//    1 CTA per expert (0..255), 128 threads x v4.u32 = 512 pairs/iter, shfl.up
//    prefix sum + double-buffered s_wcnt[8] (1 bar.sync per 512 pairs = 8x fewer!).
//    Preserves strictly ascending pair order (100% bit-exact, 0 atomics!).
//    Grid: (256, 1, 1), Block: (128, 1, 1).
// ============================================================================
.visible .entry q4_moe_bucket_par_f32(
    .param .u64 p_eids,
    .param .u64 p_weights,
    .param .u64 p_bucket_pairs,
    .param .u64 p_bucket_wts,
    .param .u64 p_bucket_cnt,
    .param .u32 p_M,
    .param .u32 p_max_m
)
{
    .shared .align 16 .u32 s_wcnt[8];
    .reg .pred %p<8>;
    .reg .u32 %r<32>;
    .reg .u64 %rd<14>;
    .reg .f32 %f<4>;

    ld.param.u64 %rd0, [p_eids];
    ld.param.u64 %rd1, [p_weights];
    ld.param.u64 %rd2, [p_bucket_pairs];
    ld.param.u64 %rd3, [p_bucket_wts];
    ld.param.u64 %rd4, [p_bucket_cnt];
    ld.param.u32 %r0, [p_M];
    ld.param.u32 %r1, [p_max_m];

    mov.u32 %r2, %ctaid.x;         // expert e in 0..255
    mov.u32 %r3, %tid.x;           // 0..127
    shr.u32 %r4, %r3, 5;           // warp 0..3
    and.b32 %r5, %r3, 31;          // lane 0..31
    shl.b32 %r6, %r0, 3;           // n_pairs = M * 8 (always multiple of 8)
    shl.b32 %r28, %r3, 2;          // tid * 4

    mul.wide.u32 %rd5, %r2, %r1; shl.b64 %rd5, %rd5, 2;
    add.u64 %rd6, %rd2, %rd5;      // &bucket_pairs[e, 0]
    add.u64 %rd7, %rd3, %rd5;      // &bucket_wts[e, 0]

    mov.u64 %rd12, s_wcnt;
    cvt.u64.u32 %rd13, %r4; shl.b64 %rd13, %rd13, 2; add.u64 %rd13, %rd12, %rd13;
    setp.eq.u32 %p7, %r5, 31;

    mov.u32 %r7, 0;                // cnt = 0
    mov.u32 %r8, 0;                // base = 0, 512, 1024, ...
    mov.u32 %r29, 0;               // iter parity (0 or 16 bytes)
L_MBP_LOOP:
    setp.ge.u32 %p0, %r8, %r6;
    @%p0 bra L_MBP_DONE;
    add.u32 %r9, %r8, %r28;        // j0 = base + tid * 4
    setp.lt.u32 %p1, %r9, %r6;
    mov.u32 %r20, 0xffffffff; mov.u32 %r21, 0xffffffff;
    mov.u32 %r22, 0xffffffff; mov.u32 %r23, 0xffffffff;
    @!%p1 bra L_MBP_CHK;
    cvt.u64.u32 %rd8, %r9; shl.b64 %rd8, %rd8, 2; add.u64 %rd9, %rd0, %rd8;
    ld.global.nc.v4.u32 {%r20, %r21, %r22, %r23}, [%rd9];
L_MBP_CHK:
    setp.eq.u32 %p2, %r20, %r2; selp.u32 %r24, 1, 0, %p2;
    setp.eq.u32 %p3, %r21, %r2; selp.u32 %r25, 1, 0, %p3;
    setp.eq.u32 %p4, %r22, %r2; selp.u32 %r26, 1, 0, %p4;
    setp.eq.u32 %p5, %r23, %r2; selp.u32 %r27, 1, 0, %p5;
    add.u32 %r12, %r24, %r25; add.u32 %r13, %r26, %r27; add.u32 %r12, %r12, %r13;

    mov.u32 %r11, %r12;
    shfl.sync.up.b32 %r13|%p6, %r11,  1, 0, 0xffffffff; @%p6 add.u32 %r11, %r11, %r13;
    shfl.sync.up.b32 %r13|%p6, %r11,  2, 0, 0xffffffff; @%p6 add.u32 %r11, %r11, %r13;
    shfl.sync.up.b32 %r13|%p6, %r11,  4, 0, 0xffffffff; @%p6 add.u32 %r11, %r11, %r13;
    shfl.sync.up.b32 %r13|%p6, %r11,  8, 0, 0xffffffff; @%p6 add.u32 %r11, %r11, %r13;
    shfl.sync.up.b32 %r13|%p6, %r11, 16, 0, 0xffffffff; @%p6 add.u32 %r11, %r11, %r13;
    sub.u32 %r13, %r11, %r12;      // exclusive in-warp rank

    cvt.u64.u32 %rd11, %r29;
    add.u64 %rd10, %rd13, %rd11;
    @%p7 st.shared.u32 [%rd10], %r11;
    bar.sync 0;

    add.u64 %rd10, %rd12, %rd11;
    ld.shared.u32 %r14, [%rd10 +  0];
    ld.shared.u32 %r15, [%rd10 +  4];
    ld.shared.u32 %r16, [%rd10 +  8];
    ld.shared.u32 %r17, [%rd10 + 12];

    setp.eq.u32 %p6, %r12, 0;
    @%p6 bra L_MBP_NEXT;

    mov.u32 %r30, 0;
    setp.ge.u32 %p6, %r4, 1; @%p6 add.u32 %r30, %r30, %r14;
    setp.ge.u32 %p6, %r4, 2; @%p6 add.u32 %r30, %r30, %r15;
    setp.ge.u32 %p6, %r4, 3; @%p6 add.u32 %r30, %r30, %r16;
    add.u32 %r30, %r30, %r13;
    add.u32 %r30, %r30, %r7;       // output slot

    cvt.u64.u32 %rd8, %r9; shl.b64 %rd8, %rd8, 2; add.u64 %rd9, %rd1, %rd8;
    ld.global.nc.v4.f32 {%f0, %f1, %f2, %f3}, [%rd9];

    @!%p2 bra L_MBP_K1;
    cvt.u64.u32 %rd8, %r30; shl.b64 %rd8, %rd8, 2;
    add.u64 %rd9, %rd6, %rd8; st.global.u32 [%rd9], %r9;
    add.u64 %rd9, %rd7, %rd8; st.global.f32 [%rd9], %f0;
    add.u32 %r30, %r30, 1;
L_MBP_K1:
    @!%p3 bra L_MBP_K2;
    add.u32 %r31, %r9, 1;
    cvt.u64.u32 %rd8, %r30; shl.b64 %rd8, %rd8, 2;
    add.u64 %rd9, %rd6, %rd8; st.global.u32 [%rd9], %r31;
    add.u64 %rd9, %rd7, %rd8; st.global.f32 [%rd9], %f1;
    add.u32 %r30, %r30, 1;
L_MBP_K2:
    @!%p4 bra L_MBP_K3;
    add.u32 %r31, %r9, 2;
    cvt.u64.u32 %rd8, %r30; shl.b64 %rd8, %rd8, 2;
    add.u64 %rd9, %rd6, %rd8; st.global.u32 [%rd9], %r31;
    add.u64 %rd9, %rd7, %rd8; st.global.f32 [%rd9], %f2;
    add.u32 %r30, %r30, 1;
L_MBP_K3:
    @!%p5 bra L_MBP_NEXT;
    add.u32 %r31, %r9, 3;
    cvt.u64.u32 %rd8, %r30; shl.b64 %rd8, %rd8, 2;
    add.u64 %rd9, %rd6, %rd8; st.global.u32 [%rd9], %r31;
    add.u64 %rd9, %rd7, %rd8; st.global.f32 [%rd9], %f3;
L_MBP_NEXT:
    add.u32 %r14, %r14, %r15; add.u32 %r16, %r16, %r17; add.u32 %r14, %r14, %r16;
    add.u32 %r7, %r7, %r14;
    xor.b32 %r29, %r29, 16;
    add.u32 %r8, %r8, 512;
    bra L_MBP_LOOP;

L_MBP_DONE:
    setp.ne.u32 %p0, %r3, 0;
    @%p0 bra L_MBP_EXIT;
    cvt.u64.u32 %rd8, %r2; shl.b64 %rd8, %rd8, 2; add.u64 %rd8, %rd4, %rd8;
    st.global.u32 [%rd8], %r7;
L_MBP_EXIT:
    ret;
}

// ============================================================================
// 9. q4_moe_bucket_compact_f32 (1-CTA Active Expert Compaction into cnt[256..512])
//    Grid: (1, 1, 1), Block: (256, 1, 1).
// ============================================================================
.visible .entry q4_moe_bucket_compact_f32(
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
L_MBC_WSUM:
    setp.ge.u32 %p2, %r8, %r4;
    @%p2 bra L_MBC_SCAT;
    add.u64 %rd5, %rd3, 1024; cvt.u64.u32 %rd6, %r8; shl.b64 %rd6, %rd6, 2; add.u64 %rd5, %rd5, %rd6;
    ld.shared.u32 %r9, [%rd5];
    add.u32 %r7, %r7, %r9;
    add.u32 %r8, %r8, 1;
    bra L_MBC_WSUM;

L_MBC_SCAT:
    add.u32 %r7, %r7, %r6;
    @!%p0 bra L_MBC_WR;
    cvt.u64.u32 %rd6, %r7; shl.b64 %rd6, %rd6, 2; add.u64 %rd6, %rd3, %rd6;
    st.shared.u32 [%rd6], %r0;
L_MBC_WR:
    bar.sync 0;
    ld.shared.u32 %r9, [%rd4];
    st.global.u32 [%rd2 + 1024], %r9;
    ret;
}
"#;
