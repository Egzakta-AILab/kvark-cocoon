//! Hopper (SM90a) zero-ULP decode latency kernels for Qwen4 (`cycle3-r35`):
//! 1. `q4_wgmma_bf16_shared_down_raw_sk_n16` - runs on auxiliary stream concurrently with
//!    1-SM `router_sk_topk_bucket_w8` + `moe_gu`, writing raw FP32 WGMMA accumulators to `d_sh_raw`.
//! 2. `q4_moe_reduce8_fma_sh_v4_f32` - 0-ULP 8-expert MoE reduction + shared sigmoid FMA
//!    (for PLE / PP boundary flush and direct unit verification).
//! 3. `q4_hc_combine_moe8_sh_4cta_hbf16` - fuses 8-expert MoE reduction + shared sigmoid FMA
//!    directly into `q4_hc_combine_norm_quant_inj_4cta_hbf16` (0-ULP identical to
//!    `q4_wgmma_bf16_shared_down_sk_n16` + `q4_hc_combine_norm_quant_inj_4cta_hbf16`).
//! 4. `q4_router_sk_topk_bucket_m1_f32` - 256-thread 1-barrier M=1 router SK-reduce + softmax
//!    + top-8 + bucket + sorted active compaction (0-ULP bit-identical to w8_f32 at M=1).
//!
//! Pure ASCII PTX 8.4 / `sm_90a`, zero edits to frozen PTX modules.

pub const COCOON_NV_HOPPER_R35_PTX: &str = r#"
.version 8.4
.target sm_90a
.address_size 64

.extern .shared .align 1024 .b8 s_dyn[];


// ============================================================================
// 1. q4_wgmma_bf16_shared_down_raw_sk_n16
//    Identical WGMMA math to q4_wgmma_bf16_shared_down_sk_n16, emitting raw
//    FP32 accumulators to p_out [M, 2048] for stream fork-join overlap with
//    router_sk_topk_bucket_w8 + moe_gu + moe_down.
//    Grid: (H/16, 1, 1) = 128 CTAs, Block: 128, DynSMEM: 81,920 B.
// ============================================================================
.visible .entry q4_wgmma_bf16_shared_down_raw_sk_n16(
    .param .u64 p_part_g,
    .param .u64 p_part_u,
    .param .u64 p_w_bf16,
    .param .u64 p_out,
    .param .u32 p_M,
    .param .u32 p_N,
    .param .u32 p_sk
)
{
    .reg .pred %p<12>, %px<4>;
    .reg .b32  %hb<2>;
    .reg .u32  %r<40>;
    .reg .u64  %rd<28>, %rd_x0, %rd_x1, %rd_x2, %rd_x3, %rd_w0;
    .reg .u64  %rd_da0, %rd_db0, %rd_da, %rd_db, %rd_ta, %rd_tb;
    .reg .u64  %rd_sx_base, %rd_sx0, %rd_sw0, %rd_o0, %rd_o1;
    .reg .f32  %fa<8>, %fg<4>, %fu<4>, %tg<16>, %tu<16>, %fs<4>;

    ld.param.u64 %rd0, [p_part_g];
    ld.param.u64 %rd1, [p_part_u];
    ld.param.u64 %rd2, [p_w_bf16];
    ld.param.u64 %rd4, [p_out];
    ld.param.u32 %r10, [p_M];
    ld.param.u32 %r11, [p_N];
    ld.param.u32 %r35, [p_sk];

    mov.u32 %r0, %tid.x;
    shr.u32 %r2, %r0, 5;
    and.b32 %r3, %r0, 31;
    shr.u32 %r4, %r3, 2;
    and.b32 %r5, %r3, 3;

    mov.u32 %r6, %ctaid.x; shl.b32 %r6, %r6, 4; // cta_n = ctaid.x * 16
    sub.u32 %r31, %r10, 1;
    min.u32 %r36, %r10, 64;

    and.b32 %r16, %r0, 7;
    shr.u32 %r17, %r0, 3;
    and.b32 %r18, %r17, 7; xor.b32 %r18, %r16, %r18;
    shl.b32 %r19, %r17, 7; shl.b32 %r18, %r18, 4; add.u32 %r19, %r19, %r18;
    shl.b32 %r20, %r16, 4; cvt.u64.u32 %rd6, %r20;

    // W_down [N, 512] BF16: row stride = 1024 bytes (<< 10)
    add.u32 %r22, %r6, %r17; shl.b32 %r22, %r22, 10;
    cvt.u64.u32 %rd_w0, %r22; add.u64 %rd_w0, %rd_w0, %rd6; add.u64 %rd_w0, %rd2, %rd_w0;

    // Dynamic SMEM: s_w[0..16384] (8x2KB), s_x[16384..81920] (8x8KB)
    mov.u64 %rd9, s_dyn; cvt.u64.u32 %rd10, %r19;
    add.u64 %rd_sw0, %rd9, %rd10;
    and.b64 %rd_db0, %rd9, 0x3FFFF; shr.b64 %rd_db0, %rd_db0, 4; or.b64 %rd_db0, %rd_db0, 0x4000004000010000;
    add.u64 %rd_sx_base, %rd9, 16384;
    add.u64 %rd_sx0, %rd_sx_base, %rd10;
    and.b64 %rd_da0, %rd_sx_base, 0x3FFFF; shr.b64 %rd_da0, %rd_da0, 4; or.b64 %rd_da0, %rd_da0, 0x4000004000010000;

    // Prefetch 100% of W_down (all 8 K-blocks = 16 KB)
    add.u64 %rd18, %rd_w0,    0; cp.async.cg.shared.global [%rd_sw0 +     0], [%rd18], 16;
    add.u64 %rd18, %rd_w0,  128; cp.async.cg.shared.global [%rd_sw0 +  2048], [%rd18], 16;
    add.u64 %rd18, %rd_w0,  256; cp.async.cg.shared.global [%rd_sw0 +  4096], [%rd18], 16;
    add.u64 %rd18, %rd_w0,  384; cp.async.cg.shared.global [%rd_sw0 +  6144], [%rd18], 16;
    add.u64 %rd18, %rd_w0,  512; cp.async.cg.shared.global [%rd_sw0 +  8192], [%rd18], 16;
    add.u64 %rd18, %rd_w0,  640; cp.async.cg.shared.global [%rd_sw0 + 10240], [%rd18], 16;
    add.u64 %rd18, %rd_w0,  768; cp.async.cg.shared.global [%rd_sw0 + 12288], [%rd18], 16;
    add.u64 %rd18, %rd_w0,  896; cp.async.cg.shared.global [%rd_sw0 + 14336], [%rd18], 16;
    cp.async.commit_group;

    shl.b32 %r23, %r2, 4; add.u32 %r23, %r23, %r4;
    add.u32 %r24, %r23, 8;
    setp.lt.u32 %p0, %r23, %r10;
    setp.lt.u32 %p1, %r24, %r10;
    min.u32 %r32, %r23, %r31;
    min.u32 %r33, %r24, %r31;
    shl.b32 %r26, %r5, 1; add.u32 %r26, %r6, %r26;
    mul.wide.u32 %rd_o0, %r32, %r11; cvt.u64.u32 %rd11, %r26; add.u64 %rd_o0, %rd_o0, %rd11; shl.b64 %rd_o0, %rd_o0, 2; add.u64 %rd_o0, %rd4, %rd_o0;
    mul.wide.u32 %rd_o1, %r33, %r11; add.u64 %rd_o1, %rd_o1, %rd11; shl.b64 %rd_o1, %rd_o1, 2; add.u64 %rd_o1, %rd4, %rd_o1;

    setp.eq.u32 %p10, %r35, 0;
    @%p10 bra L_SDR16_PRERED;

    // Inline 4-wide SK-reduce + SwiGLU -> swizzled s_x
    cvt.u64.u32 %rd14, %r10; shl.b64 %rd14, %rd14, 11;
    shl.b64 %rd15, %rd14, 1;
    add.u64 %rd16, %rd15, %rd14;
    shl.b64 %rd17, %rd14, 2;
    shr.u32 %r27, %r0, 4;
    and.b32 %r28, %r0, 15; shr.u32 %r28, %r28, 1;
    and.b32 %r29, %r0, 1; shl.b32 %r29, %r29, 3;
    shl.b32 %r30, %r0, 2;
    mov.u32 %r37, 0;
L_SDR16_TOK:
    setp.ge.u32 %p11, %r37, %r36;
    @%p11 bra L_SDR16_SYNC;
    shl.b32 %r38, %r37, 9; add.u32 %r38, %r38, %r30;
    cvt.u64.u32 %rd20, %r38; shl.b64 %rd20, %rd20, 2;
    add.u64 %rd21, %rd0, %rd20;
    add.u64 %rd22, %rd1, %rd20;
    mov.f32 %fg0, 0.0; mov.f32 %fg1, 0.0; mov.f32 %fg2, 0.0; mov.f32 %fg3, 0.0;
    mov.f32 %fu0, 0.0; mov.f32 %fu1, 0.0; mov.f32 %fu2, 0.0; mov.f32 %fu3, 0.0;
    mov.u32 %r39, 0;
L_SDR16_SK4:
    add.u32 %r34, %r39, 4;
    setp.gt.u32 %p2, %r34, %r35;
    @%p2 bra L_SDR16_SK1;
    add.u64 %rd23, %rd21, %rd14; add.u64 %rd24, %rd21, %rd15; add.u64 %rd25, %rd21, %rd16;
    ld.global.v4.f32 {%tg0,  %tg1,  %tg2,  %tg3},  [%rd21];
    ld.global.v4.f32 {%tg4,  %tg5,  %tg6,  %tg7},  [%rd23];
    ld.global.v4.f32 {%tg8,  %tg9,  %tg10, %tg11}, [%rd24];
    ld.global.v4.f32 {%tg12, %tg13, %tg14, %tg15}, [%rd25];
    add.u64 %rd23, %rd22, %rd14; add.u64 %rd24, %rd22, %rd15; add.u64 %rd25, %rd22, %rd16;
    ld.global.v4.f32 {%tu0,  %tu1,  %tu2,  %tu3},  [%rd22];
    ld.global.v4.f32 {%tu4,  %tu5,  %tu6,  %tu7},  [%rd23];
    ld.global.v4.f32 {%tu8,  %tu9,  %tu10, %tu11}, [%rd24];
    ld.global.v4.f32 {%tu12, %tu13, %tu14, %tu15}, [%rd25];
    setp.eq.u32 %p3, %r39, 0;
    @%p3 bra L_SDR16_FIRST4;
    add.f32 %fg0, %fg0, %tg0; add.f32 %fg1, %fg1, %tg1; add.f32 %fg2, %fg2, %tg2; add.f32 %fg3, %fg3, %tg3;
    add.f32 %fu0, %fu0, %tu0; add.f32 %fu1, %fu1, %tu1; add.f32 %fu2, %fu2, %tu2; add.f32 %fu3, %fu3, %tu3;
    bra L_SDR16_ADD3;
L_SDR16_FIRST4:
    mov.f32 %fg0, %tg0; mov.f32 %fg1, %tg1; mov.f32 %fg2, %tg2; mov.f32 %fg3, %tg3;
    mov.f32 %fu0, %tu0; mov.f32 %fu1, %tu1; mov.f32 %fu2, %tu2; mov.f32 %fu3, %tu3;
L_SDR16_ADD3:
    add.f32 %fg0, %fg0, %tg4;  add.f32 %fg1, %fg1, %tg5;  add.f32 %fg2, %fg2, %tg6;  add.f32 %fg3, %fg3, %tg7;
    add.f32 %fg0, %fg0, %tg8;  add.f32 %fg1, %fg1, %tg9;  add.f32 %fg2, %fg2, %tg10; add.f32 %fg3, %fg3, %tg11;
    add.f32 %fg0, %fg0, %tg12; add.f32 %fg1, %fg1, %tg13; add.f32 %fg2, %fg2, %tg14; add.f32 %fg3, %fg3, %tg15;
    add.f32 %fu0, %fu0, %tu4;  add.f32 %fu1, %fu1, %tu5;  add.f32 %fu2, %fu2, %tu6;  add.f32 %fu3, %fu3, %tu7;
    add.f32 %fu0, %fu0, %tu8;  add.f32 %fu1, %fu1, %tu9;  add.f32 %fu2, %fu2, %tu10; add.f32 %fu3, %fu3, %tu11;
    add.f32 %fu0, %fu0, %tu12; add.f32 %fu1, %fu1, %tu13; add.f32 %fu2, %fu2, %tu14; add.f32 %fu3, %fu3, %tu15;
    add.u64 %rd21, %rd21, %rd17; add.u64 %rd22, %rd22, %rd17;
    add.u32 %r39, %r39, 4;
    bra L_SDR16_SK4;
L_SDR16_SK1:
    setp.ge.u32 %p2, %r39, %r35;
    @%p2 bra L_SDR16_ACT;
    ld.global.v4.f32 {%tg0, %tg1, %tg2, %tg3}, [%rd21];
    ld.global.v4.f32 {%tu0, %tu1, %tu2, %tu3}, [%rd22];
    setp.eq.u32 %p3, %r39, 0;
    @%p3 mov.f32 %fg0, %tg0; @!%p3 add.f32 %fg0, %fg0, %tg0;
    @%p3 mov.f32 %fg1, %tg1; @!%p3 add.f32 %fg1, %fg1, %tg1;
    @%p3 mov.f32 %fg2, %tg2; @!%p3 add.f32 %fg2, %fg2, %tg2;
    @%p3 mov.f32 %fg3, %tg3; @!%p3 add.f32 %fg3, %fg3, %tg3;
    @%p3 mov.f32 %fu0, %tu0; @!%p3 add.f32 %fu0, %fu0, %tu0;
    @%p3 mov.f32 %fu1, %tu1; @!%p3 add.f32 %fu1, %fu1, %tu1;
    @%p3 mov.f32 %fu2, %tu2; @!%p3 add.f32 %fu2, %fu2, %tu2;
    @%p3 mov.f32 %fu3, %tu3; @!%p3 add.f32 %fu3, %fu3, %tu3;
    add.u64 %rd21, %rd21, %rd14; add.u64 %rd22, %rd22, %rd14;
    add.u32 %r39, %r39, 1;
    bra L_SDR16_SK1;
L_SDR16_ACT:
    mul.f32 %fs0, %fg0, 0fBFB8AA3B; ex2.approx.f32 %fs0, %fs0; add.f32 %fs0, %fs0, 1.0; rcp.approx.f32 %fs0, %fs0; mul.f32 %fg0, %fg0, %fs0; mul.f32 %fg0, %fg0, %fu0;
    mul.f32 %fs1, %fg1, 0fBFB8AA3B; ex2.approx.f32 %fs1, %fs1; add.f32 %fs1, %fs1, 1.0; rcp.approx.f32 %fs1, %fs1; mul.f32 %fg1, %fg1, %fs1; mul.f32 %fg1, %fg1, %fu1;
    mul.f32 %fs2, %fg2, 0fBFB8AA3B; ex2.approx.f32 %fs2, %fs2; add.f32 %fs2, %fs2, 1.0; rcp.approx.f32 %fs2, %fs2; mul.f32 %fg2, %fg2, %fs2; mul.f32 %fg2, %fg2, %fu2;
    mul.f32 %fs3, %fg3, 0fBFB8AA3B; ex2.approx.f32 %fs3, %fs3; add.f32 %fs3, %fs3, 1.0; rcp.approx.f32 %fs3, %fs3; mul.f32 %fg3, %fg3, %fs3; mul.f32 %fg3, %fg3, %fu3;
    cvt.rn.bf16x2.f32 %hb0, %fg1, %fg0;
    cvt.rn.bf16x2.f32 %hb1, %fg3, %fg2;
    and.b32 %r38, %r37, 7; xor.b32 %r38, %r28, %r38; shl.b32 %r38, %r38, 4; add.u32 %r38, %r38, %r29;
    shl.b32 %r34, %r37, 7; add.u32 %r38, %r38, %r34;
    shl.b32 %r34, %r27, 13; add.u32 %r38, %r38, %r34;
    cvt.u64.u32 %rd26, %r38; add.u64 %rd26, %rd_sx_base, %rd26;
    st.shared.v2.b32 [%rd26], {%hb0, %hb1};
    add.u32 %r37, %r37, 1;
    bra L_SDR16_TOK;

L_SDR16_PRERED:
    setp.lt.u32 %px0, %r17, %r36;
    add.u32 %r21, %r17, 16; setp.lt.u32 %px1, %r21, %r36;
    add.u32 %r21, %r17, 32; setp.lt.u32 %px2, %r21, %r36;
    add.u32 %r21, %r17, 48; setp.lt.u32 %px3, %r21, %r36;
    mov.u32 %r21, %r17;     min.u32 %r21, %r21, %r31; shl.b32 %r21, %r21, 10; cvt.u64.u32 %rd_x0, %r21; add.u64 %rd_x0, %rd_x0, %rd6; add.u64 %rd_x0, %rd0, %rd_x0;
    add.u32 %r21, %r17, 16; min.u32 %r21, %r21, %r31; shl.b32 %r21, %r21, 10; cvt.u64.u32 %rd_x1, %r21; add.u64 %rd_x1, %rd_x1, %rd6; add.u64 %rd_x1, %rd0, %rd_x1;
    add.u32 %r21, %r17, 32; min.u32 %r21, %r21, %r31; shl.b32 %r21, %r21, 10; cvt.u64.u32 %rd_x2, %r21; add.u64 %rd_x2, %rd_x2, %rd6; add.u64 %rd_x2, %rd0, %rd_x2;
    add.u32 %r21, %r17, 48; min.u32 %r21, %r21, %r31; shl.b32 %r21, %r21, 10; cvt.u64.u32 %rd_x3, %r21; add.u64 %rd_x3, %rd_x3, %rd6; add.u64 %rd_x3, %rd0, %rd_x3;
    @%px0 add.u64 %rd18, %rd_x0,    0; @%px0 cp.async.cg.shared.global [%rd_sx0 +     0], [%rd18], 16;
    @%px1 add.u64 %rd18, %rd_x1,    0; @%px1 cp.async.cg.shared.global [%rd_sx0 +  2048], [%rd18], 16;
    @%px2 add.u64 %rd18, %rd_x2,    0; @%px2 cp.async.cg.shared.global [%rd_sx0 +  4096], [%rd18], 16;
    @%px3 add.u64 %rd18, %rd_x3,    0; @%px3 cp.async.cg.shared.global [%rd_sx0 +  6144], [%rd18], 16;
    @%px0 add.u64 %rd18, %rd_x0,  128; @%px0 cp.async.cg.shared.global [%rd_sx0 +  8192], [%rd18], 16;
    @%px1 add.u64 %rd18, %rd_x1,  128; @%px1 cp.async.cg.shared.global [%rd_sx0 + 10240], [%rd18], 16;
    @%px2 add.u64 %rd18, %rd_x2,  128; @%px2 cp.async.cg.shared.global [%rd_sx0 + 12288], [%rd18], 16;
    @%px3 add.u64 %rd18, %rd_x3,  128; @%px3 cp.async.cg.shared.global [%rd_sx0 + 14336], [%rd18], 16;
    @%px0 add.u64 %rd18, %rd_x0,  256; @%px0 cp.async.cg.shared.global [%rd_sx0 + 16384], [%rd18], 16;
    @%px1 add.u64 %rd18, %rd_x1,  256; @%px1 cp.async.cg.shared.global [%rd_sx0 + 18432], [%rd18], 16;
    @%px2 add.u64 %rd18, %rd_x2,  256; @%px2 cp.async.cg.shared.global [%rd_sx0 + 20480], [%rd18], 16;
    @%px3 add.u64 %rd18, %rd_x3,  256; @%px3 cp.async.cg.shared.global [%rd_sx0 + 22528], [%rd18], 16;
    @%px0 add.u64 %rd18, %rd_x0,  384; @%px0 cp.async.cg.shared.global [%rd_sx0 + 24576], [%rd18], 16;
    @%px1 add.u64 %rd18, %rd_x1,  384; @%px1 cp.async.cg.shared.global [%rd_sx0 + 26624], [%rd18], 16;
    @%px2 add.u64 %rd18, %rd_x2,  384; @%px2 cp.async.cg.shared.global [%rd_sx0 + 28672], [%rd18], 16;
    @%px3 add.u64 %rd18, %rd_x3,  384; @%px3 cp.async.cg.shared.global [%rd_sx0 + 30720], [%rd18], 16;
    @%px0 add.u64 %rd18, %rd_x0,  512; @%px0 cp.async.cg.shared.global [%rd_sx0 + 32768], [%rd18], 16;
    @%px1 add.u64 %rd18, %rd_x1,  512; @%px1 cp.async.cg.shared.global [%rd_sx0 + 34816], [%rd18], 16;
    @%px2 add.u64 %rd18, %rd_x2,  512; @%px2 cp.async.cg.shared.global [%rd_sx0 + 36864], [%rd18], 16;
    @%px3 add.u64 %rd18, %rd_x3,  512; @%px3 cp.async.cg.shared.global [%rd_sx0 + 38912], [%rd18], 16;
    @%px0 add.u64 %rd18, %rd_x0,  640; @%px0 cp.async.cg.shared.global [%rd_sx0 + 40960], [%rd18], 16;
    @%px1 add.u64 %rd18, %rd_x1,  640; @%px1 cp.async.cg.shared.global [%rd_sx0 + 43008], [%rd18], 16;
    @%px2 add.u64 %rd18, %rd_x2,  640; @%px2 cp.async.cg.shared.global [%rd_sx0 + 45056], [%rd18], 16;
    @%px3 add.u64 %rd18, %rd_x3,  640; @%px3 cp.async.cg.shared.global [%rd_sx0 + 47104], [%rd18], 16;
    @%px0 add.u64 %rd18, %rd_x0,  768; @%px0 cp.async.cg.shared.global [%rd_sx0 + 49152], [%rd18], 16;
    @%px1 add.u64 %rd18, %rd_x1,  768; @%px1 cp.async.cg.shared.global [%rd_sx0 + 51200], [%rd18], 16;
    @%px2 add.u64 %rd18, %rd_x2,  768; @%px2 cp.async.cg.shared.global [%rd_sx0 + 53248], [%rd18], 16;
    @%px3 add.u64 %rd18, %rd_x3,  768; @%px3 cp.async.cg.shared.global [%rd_sx0 + 55296], [%rd18], 16;
    @%px0 add.u64 %rd18, %rd_x0,  896; @%px0 cp.async.cg.shared.global [%rd_sx0 + 57344], [%rd18], 16;
    @%px1 add.u64 %rd18, %rd_x1,  896; @%px1 cp.async.cg.shared.global [%rd_sx0 + 59392], [%rd18], 16;
    @%px2 add.u64 %rd18, %rd_x2,  896; @%px2 cp.async.cg.shared.global [%rd_sx0 + 61440], [%rd18], 16;
    @%px3 add.u64 %rd18, %rd_x3,  896; @%px3 cp.async.cg.shared.global [%rd_sx0 + 63488], [%rd18], 16;
    cp.async.commit_group;

L_SDR16_SYNC:
    cp.async.wait_group 0;
    bar.sync 0;
    fence.proxy.async.shared::cta;

    wgmma.fence.sync.aligned;
    add.u64 %rd_da, %rd_da0,    0; add.u64 %rd_db, %rd_db0,    0;
    wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%fa0,%fa1,%fa2,%fa3,%fa4,%fa5,%fa6,%fa7}, %rd_da, %rd_db, 0, 1, 1, 0, 0;
    add.u64 %rd_ta, %rd_da, 2; add.u64 %rd_tb, %rd_db, 2;
    wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%fa0,%fa1,%fa2,%fa3,%fa4,%fa5,%fa6,%fa7}, %rd_ta, %rd_tb, 1, 1, 1, 0, 0;
    add.u64 %rd_ta, %rd_da, 4; add.u64 %rd_tb, %rd_db, 4;
    wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%fa0,%fa1,%fa2,%fa3,%fa4,%fa5,%fa6,%fa7}, %rd_ta, %rd_tb, 1, 1, 1, 0, 0;
    add.u64 %rd_ta, %rd_da, 6; add.u64 %rd_tb, %rd_db, 6;
    wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%fa0,%fa1,%fa2,%fa3,%fa4,%fa5,%fa6,%fa7}, %rd_ta, %rd_tb, 1, 1, 1, 0, 0;
    add.u64 %rd_da, %rd_da0,  512; add.u64 %rd_db, %rd_db0,  128;
    wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%fa0,%fa1,%fa2,%fa3,%fa4,%fa5,%fa6,%fa7}, %rd_da, %rd_db, 1, 1, 1, 0, 0;
    add.u64 %rd_ta, %rd_da, 2; add.u64 %rd_tb, %rd_db, 2;
    wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%fa0,%fa1,%fa2,%fa3,%fa4,%fa5,%fa6,%fa7}, %rd_ta, %rd_tb, 1, 1, 1, 0, 0;
    add.u64 %rd_ta, %rd_da, 4; add.u64 %rd_tb, %rd_db, 4;
    wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%fa0,%fa1,%fa2,%fa3,%fa4,%fa5,%fa6,%fa7}, %rd_ta, %rd_tb, 1, 1, 1, 0, 0;
    add.u64 %rd_ta, %rd_da, 6; add.u64 %rd_tb, %rd_db, 6;
    wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%fa0,%fa1,%fa2,%fa3,%fa4,%fa5,%fa6,%fa7}, %rd_ta, %rd_tb, 1, 1, 1, 0, 0;
    add.u64 %rd_da, %rd_da0, 1024; add.u64 %rd_db, %rd_db0,  256;
    wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%fa0,%fa1,%fa2,%fa3,%fa4,%fa5,%fa6,%fa7}, %rd_da, %rd_db, 1, 1, 1, 0, 0;
    add.u64 %rd_ta, %rd_da, 2; add.u64 %rd_tb, %rd_db, 2;
    wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%fa0,%fa1,%fa2,%fa3,%fa4,%fa5,%fa6,%fa7}, %rd_ta, %rd_tb, 1, 1, 1, 0, 0;
    add.u64 %rd_ta, %rd_da, 4; add.u64 %rd_tb, %rd_db, 4;
    wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%fa0,%fa1,%fa2,%fa3,%fa4,%fa5,%fa6,%fa7}, %rd_ta, %rd_tb, 1, 1, 1, 0, 0;
    add.u64 %rd_ta, %rd_da, 6; add.u64 %rd_tb, %rd_db, 6;
    wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%fa0,%fa1,%fa2,%fa3,%fa4,%fa5,%fa6,%fa7}, %rd_ta, %rd_tb, 1, 1, 1, 0, 0;
    add.u64 %rd_da, %rd_da0, 1536; add.u64 %rd_db, %rd_db0,  384;
    wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%fa0,%fa1,%fa2,%fa3,%fa4,%fa5,%fa6,%fa7}, %rd_da, %rd_db, 1, 1, 1, 0, 0;
    add.u64 %rd_ta, %rd_da, 2; add.u64 %rd_tb, %rd_db, 2;
    wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%fa0,%fa1,%fa2,%fa3,%fa4,%fa5,%fa6,%fa7}, %rd_ta, %rd_tb, 1, 1, 1, 0, 0;
    add.u64 %rd_ta, %rd_da, 4; add.u64 %rd_tb, %rd_db, 4;
    wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%fa0,%fa1,%fa2,%fa3,%fa4,%fa5,%fa6,%fa7}, %rd_ta, %rd_tb, 1, 1, 1, 0, 0;
    add.u64 %rd_ta, %rd_da, 6; add.u64 %rd_tb, %rd_db, 6;
    wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%fa0,%fa1,%fa2,%fa3,%fa4,%fa5,%fa6,%fa7}, %rd_ta, %rd_tb, 1, 1, 1, 0, 0;
    add.u64 %rd_da, %rd_da0, 2048; add.u64 %rd_db, %rd_db0,  512;
    wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%fa0,%fa1,%fa2,%fa3,%fa4,%fa5,%fa6,%fa7}, %rd_da, %rd_db, 1, 1, 1, 0, 0;
    add.u64 %rd_ta, %rd_da, 2; add.u64 %rd_tb, %rd_db, 2;
    wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%fa0,%fa1,%fa2,%fa3,%fa4,%fa5,%fa6,%fa7}, %rd_ta, %rd_tb, 1, 1, 1, 0, 0;
    add.u64 %rd_ta, %rd_da, 4; add.u64 %rd_tb, %rd_db, 4;
    wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%fa0,%fa1,%fa2,%fa3,%fa4,%fa5,%fa6,%fa7}, %rd_ta, %rd_tb, 1, 1, 1, 0, 0;
    add.u64 %rd_ta, %rd_da, 6; add.u64 %rd_tb, %rd_db, 6;
    wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%fa0,%fa1,%fa2,%fa3,%fa4,%fa5,%fa6,%fa7}, %rd_ta, %rd_tb, 1, 1, 1, 0, 0;
    add.u64 %rd_da, %rd_da0, 2560; add.u64 %rd_db, %rd_db0,  640;
    wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%fa0,%fa1,%fa2,%fa3,%fa4,%fa5,%fa6,%fa7}, %rd_da, %rd_db, 1, 1, 1, 0, 0;
    add.u64 %rd_ta, %rd_da, 2; add.u64 %rd_tb, %rd_db, 2;
    wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%fa0,%fa1,%fa2,%fa3,%fa4,%fa5,%fa6,%fa7}, %rd_ta, %rd_tb, 1, 1, 1, 0, 0;
    add.u64 %rd_ta, %rd_da, 4; add.u64 %rd_tb, %rd_db, 4;
    wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%fa0,%fa1,%fa2,%fa3,%fa4,%fa5,%fa6,%fa7}, %rd_ta, %rd_tb, 1, 1, 1, 0, 0;
    add.u64 %rd_ta, %rd_da, 6; add.u64 %rd_tb, %rd_db, 6;
    wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%fa0,%fa1,%fa2,%fa3,%fa4,%fa5,%fa6,%fa7}, %rd_ta, %rd_tb, 1, 1, 1, 0, 0;
    add.u64 %rd_da, %rd_da0, 3072; add.u64 %rd_db, %rd_db0,  768;
    wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%fa0,%fa1,%fa2,%fa3,%fa4,%fa5,%fa6,%fa7}, %rd_da, %rd_db, 1, 1, 1, 0, 0;
    add.u64 %rd_ta, %rd_da, 2; add.u64 %rd_tb, %rd_db, 2;
    wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%fa0,%fa1,%fa2,%fa3,%fa4,%fa5,%fa6,%fa7}, %rd_ta, %rd_tb, 1, 1, 1, 0, 0;
    add.u64 %rd_ta, %rd_da, 4; add.u64 %rd_tb, %rd_db, 4;
    wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%fa0,%fa1,%fa2,%fa3,%fa4,%fa5,%fa6,%fa7}, %rd_ta, %rd_tb, 1, 1, 1, 0, 0;
    add.u64 %rd_ta, %rd_da, 6; add.u64 %rd_tb, %rd_db, 6;
    wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%fa0,%fa1,%fa2,%fa3,%fa4,%fa5,%fa6,%fa7}, %rd_ta, %rd_tb, 1, 1, 1, 0, 0;
    add.u64 %rd_da, %rd_da0, 3584; add.u64 %rd_db, %rd_db0,  896;
    wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%fa0,%fa1,%fa2,%fa3,%fa4,%fa5,%fa6,%fa7}, %rd_da, %rd_db, 1, 1, 1, 0, 0;
    add.u64 %rd_ta, %rd_da, 2; add.u64 %rd_tb, %rd_db, 2;
    wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%fa0,%fa1,%fa2,%fa3,%fa4,%fa5,%fa6,%fa7}, %rd_ta, %rd_tb, 1, 1, 1, 0, 0;
    add.u64 %rd_ta, %rd_da, 4; add.u64 %rd_tb, %rd_db, 4;
    wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%fa0,%fa1,%fa2,%fa3,%fa4,%fa5,%fa6,%fa7}, %rd_ta, %rd_tb, 1, 1, 1, 0, 0;
    add.u64 %rd_ta, %rd_da, 6; add.u64 %rd_tb, %rd_db, 6;
    wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%fa0,%fa1,%fa2,%fa3,%fa4,%fa5,%fa6,%fa7}, %rd_ta, %rd_tb, 1, 1, 1, 0, 0;
    wgmma.commit_group.sync.aligned;
    wgmma.wait_group.sync.aligned 0;

    @%p0 st.global.v2.f32 [%rd_o0 +  0], {%fa0, %fa1};
    @%p1 st.global.v2.f32 [%rd_o1 +  0], {%fa2, %fa3};
    @%p0 st.global.v2.f32 [%rd_o0 + 32], {%fa4, %fa5};
    @%p1 st.global.v2.f32 [%rd_o1 + 32], {%fa6, %fa7};
    ret;
}


// ============================================================================
// 2. q4_moe_reduce8_fma_sh_v4_f32
//    0-ULP 8-way MoE reduction (exact 0..7 ascending order) + shared sigmoid FMA.
//    Grid: (H/512, M, 1), Block: (128, 1, 1), H multiple of 512.
// ============================================================================
.visible .entry q4_moe_reduce8_fma_sh_v4_f32(
    .param .u64 p_moe_tmp,
    .param .u64 p_sh_raw,
    .param .u64 p_sh_scalar,
    .param .u64 p_out,
    .param .u32 p_H
)
{
    .reg .u32 %r<6>;
    .reg .u64 %rd<16>;
    .reg .f32 %fa<4>, %fb<4>, %fs<4>, %fsc;

    ld.param.u64 %rd0, [p_moe_tmp];
    ld.param.u64 %rd1, [p_sh_raw];
    ld.param.u64 %rd2, [p_sh_scalar];
    ld.param.u64 %rd3, [p_out];
    ld.param.u32 %r0,  [p_H];

    mov.u32 %r1, %ctaid.y; // tok
    mov.u32 %r2, %ctaid.x;
    mov.u32 %r3, %tid.x;
    mad.lo.u32 %r4, %r2, 128, %r3;
    shl.b32 %r4, %r4, 2;   // col = (ctaid.x * 128 + tid.x) * 4

    cvt.u64.u32 %rd4, %r0; shl.b64 %rd4, %rd4, 2; // exp_stride = H * 4
    shl.b32 %r5, %r1, 3;                          // tok * 8
    mul.wide.u32 %rd5, %r5, %r0;
    cvt.u64.u32 %rd6, %r4;
    add.u64 %rd5, %rd5, %rd6; shl.b64 %rd5, %rd5, 2;
    add.u64 %rd5, %rd0, %rd5;                     // &moe_tmp[tok, 0, col]

    add.u64 %rd7,  %rd5,  %rd4;
    add.u64 %rd8,  %rd7,  %rd4;
    add.u64 %rd9,  %rd8,  %rd4;
    add.u64 %rd10, %rd9,  %rd4;
    add.u64 %rd11, %rd10, %rd4;
    add.u64 %rd12, %rd11, %rd4;
    add.u64 %rd13, %rd12, %rd4;

    mul.wide.u32 %rd14, %r1, %r0; add.u64 %rd14, %rd14, %rd6; shl.b64 %rd14, %rd14, 2;
    add.u64 %rd15, %rd1, %rd14;                   // &sh_raw[tok, col]
    add.u64 %rd14, %rd3, %rd14;                   // &out[tok, col]

    cvt.u64.u32 %rd6, %r1; shl.b64 %rd6, %rd6, 2; add.u64 %rd6, %rd2, %rd6;
    ld.global.f32 %fsc, [%rd6];
    mul.f32 %fsc, %fsc, 0fBFB8AA3B; ex2.approx.f32 %fsc, %fsc; add.f32 %fsc, %fsc, 1.0; rcp.approx.f32 %fsc, %fsc;
    griddepcontrol.wait;

    ld.global.v4.f32 {%fa0, %fa1, %fa2, %fa3}, [%rd5];
    ld.global.v4.f32 {%fb0, %fb1, %fb2, %fb3}, [%rd7];
    add.f32 %fa0, %fa0, %fb0; add.f32 %fa1, %fa1, %fb1; add.f32 %fa2, %fa2, %fb2; add.f32 %fa3, %fa3, %fb3;
    ld.global.v4.f32 {%fb0, %fb1, %fb2, %fb3}, [%rd8];
    add.f32 %fa0, %fa0, %fb0; add.f32 %fa1, %fa1, %fb1; add.f32 %fa2, %fa2, %fb2; add.f32 %fa3, %fa3, %fb3;
    ld.global.v4.f32 {%fb0, %fb1, %fb2, %fb3}, [%rd9];
    add.f32 %fa0, %fa0, %fb0; add.f32 %fa1, %fa1, %fb1; add.f32 %fa2, %fa2, %fb2; add.f32 %fa3, %fa3, %fb3;
    ld.global.v4.f32 {%fb0, %fb1, %fb2, %fb3}, [%rd10];
    add.f32 %fa0, %fa0, %fb0; add.f32 %fa1, %fa1, %fb1; add.f32 %fa2, %fa2, %fb2; add.f32 %fa3, %fa3, %fb3;
    ld.global.v4.f32 {%fb0, %fb1, %fb2, %fb3}, [%rd11];
    add.f32 %fa0, %fa0, %fb0; add.f32 %fa1, %fa1, %fb1; add.f32 %fa2, %fa2, %fb2; add.f32 %fa3, %fa3, %fb3;
    ld.global.v4.f32 {%fb0, %fb1, %fb2, %fb3}, [%rd12];
    add.f32 %fa0, %fa0, %fb0; add.f32 %fa1, %fa1, %fb1; add.f32 %fa2, %fa2, %fb2; add.f32 %fa3, %fa3, %fb3;
    ld.global.v4.f32 {%fb0, %fb1, %fb2, %fb3}, [%rd13];
    add.f32 %fa0, %fa0, %fb0; add.f32 %fa1, %fa1, %fb1; add.f32 %fa2, %fa2, %fb2; add.f32 %fa3, %fa3, %fb3;

    ld.global.v4.f32 {%fs0, %fs1, %fs2, %fs3}, [%rd15];
    fma.rn.f32 %fa0, %fs0, %fsc, %fa0;
    fma.rn.f32 %fa1, %fs1, %fsc, %fa1;
    fma.rn.f32 %fa2, %fs2, %fsc, %fa2;
    fma.rn.f32 %fa3, %fs3, %fsc, %fa3;
    st.global.v4.f32 [%rd14], {%fa0, %fa1, %fa2, %fa3};
    griddepcontrol.launch_dependents;
    ret;
}


// ============================================================================
// 3. q4_hc_combine_moe8_sh_4cta_hbf16
//    Fuses 8-way MoE reduction (0..7 order) + shared sigmoid FMA directly into
//    q4_hc_combine_norm_quant_inj_4cta_hbf16 (H=2048, hc=4).
//    p_moe_tmp: F32 [M, 8, 2048], p_sh_raw: F32 [M, 2048], p_sh_scalar: F32 [M].
//    p_flags: bit 0 = inj_is_partial, bit 1 = in_h_bf16, bit 2 = out_h_bf16.
//    Grid: (4, M, 1), Block: (128, 1, 1).
// ============================================================================
.visible .entry q4_hc_combine_moe8_sh_4cta_hbf16(
    .param .u64 p_h_f32,
    .param .u64 p_h_bf16,
    .param .u64 p_moe_tmp,
    .param .u64 p_sh_raw,
    .param .u64 p_sh_scalar,
    .param .u64 p_inj_in,
    .param .u64 p_w_norm,
    .param .u64 p_xn,
    .param .u64 p_xbf16,
    .param .u64 p_w_inj,
    .param .u64 p_out_inj,
    .param .f32 p_eps,
    .param .f32 p_inv_hc,
    .param .u32 p_has_inj,
    .param .u32 p_flags
)
{
    .shared .align 16 .f32 s_warp[4];
    .shared .align 16 .f32 s_inj[16];
    .reg .pred %p<10>;
    .reg .b32  %pk<2>, %rw<8>;
    .reg .u32  %r<38>;
    .reg .u64  %rd<30>, %rd_wi<4>;
    .reg .f32  %fh<16>, %fb<16>, %ft<32>, %fi<4>, %f<14>;

    ld.param.u64 %rd0,  [p_h_f32];
    ld.param.u64 %rd25, [p_h_bf16];
    ld.param.u64 %rd1,  [p_moe_tmp];
    ld.param.u64 %rd28, [p_sh_raw];
    ld.param.u64 %rd29, [p_sh_scalar];
    ld.param.u64 %rd2,  [p_inj_in];
    ld.param.u64 %rd3,  [p_w_norm];
    ld.param.u64 %rd4,  [p_xn];
    ld.param.u64 %rd15, [p_xbf16];
    ld.param.u64 %rd20, [p_w_inj];
    ld.param.u64 %rd21, [p_out_inj];
    ld.param.f32 %f9,   [p_eps];
    ld.param.f32 %f10,  [p_inv_hc];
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

    // &moe_tmp[tok, 0, col] = p_moe_tmp + (tok << 16) + (col << 2)
    cvt.u64.u32 %rd10, %r5; shl.b64 %rd10, %rd10, 16;
    shl.b64 %rd16, %rd6, 2;
    add.u64 %rd10, %rd10, %rd16; add.u64 %rd10, %rd1, %rd10;

    // &sh_raw[tok, col] = p_sh_raw + (tok << 13) + (col << 2)
    cvt.u64.u32 %rd24, %r5; shl.b64 %rd24, %rd24, 13;
    add.u64 %rd24, %rd24, %rd16; add.u64 %rd24, %rd28, %rd24;

    cvt.u64.u32 %rd11, %r4; shl.b64 %rd11, %rd11, 11; add.u64 %rd11, %rd11, %rd6;
    shl.b64 %rd11, %rd11, 1; add.u64 %rd11, %rd3, %rd11; // &w_norm[c, col]

    // Preload immutable w_norm[0..3], h_bf16/h_f32, inj_part, and sh_scalar BEFORE griddepcontrol.wait
    // (all produced before moe_down starts, hiding their latency behind moe_down via Hopper PDL).
    ld.global.v2.u32 {%r24, %r25}, [%rd11 +    0];
    ld.global.v2.u32 {%r26, %r27}, [%rd11 + 1024];
    ld.global.v2.u32 {%r28, %r29}, [%rd11 + 2048];
    ld.global.v2.u32 {%r30, %r31}, [%rd11 + 3072];

    mov.f32 %f8, 1.0;
    setp.ne.u32 %p1, %r3, 0;
    and.b32 %r35, %r22, 1; setp.ne.u32 %p7, %r35, 0; // inj_is_partial
    and.b32 %r36, %r22, 2; setp.ne.u32 %p8, %r36, 0; // in_h_bf16
    and.b32 %r37, %r22, 4; setp.ne.u32 %p9, %r37, 0; // out_h_bf16

    @!%p1 bra L_HM8_NOINJ;
    @%p7 bra L_HM8_PARTINJ;
    cvt.u64.u32 %rd12, %r9; shl.b64 %rd12, %rd12, 2; add.u64 %rd12, %rd2, %rd12;
    ld.global.f32 %f8, [%rd12];
    bra L_HM8_NOINJ;
L_HM8_PARTINJ:
    shl.b32 %r23, %r9, 2;
    cvt.u64.u32 %rd12, %r23; shl.b64 %rd12, %rd12, 2; add.u64 %rd12, %rd2, %rd12;
    ld.global.v4.f32 {%fb0, %fb1, %fb2, %fb3}, [%rd12];
    add.rn.f32 %fb0, %fb0, %fb1; add.rn.f32 %fb2, %fb2, %fb3; add.rn.f32 %fb0, %fb0, %fb2;
    mul.rn.f32 %fb0, %fb0, %f10;
    mul.rn.f32 %fb1, %fb0, 0fBFB8AA3B; ex2.approx.f32 %fb1, %fb1; add.rn.f32 %fb1, %fb1, 1.0; rcp.approx.f32 %fb1, %fb1;
    add.rn.f32 %f8, %fb1, %fb1;
L_HM8_NOINJ:

    // Shared sigmoid scalar (exact L_SDN16_FUSED_MOE8 sequence)
    cvt.u64.u32 %rd12, %r5; shl.b64 %rd12, %rd12, 2; add.u64 %rd12, %rd29, %rd12;
    ld.global.f32 %f11, [%rd12];
    mul.f32 %f11, %f11, 0fBFB8AA3B; ex2.approx.f32 %f11, %f11; add.f32 %f11, %f11, 1.0; rcp.approx.f32 %f11, %f11;

    // Load 16 residual elems from BF16 p_h_bf16 or F32 p_h_f32
    @%p8 bra L_HM8_LD_BF16;
    ld.global.v4.f32 {%fh0,  %fh1,  %fh2,  %fh3},  [%rd8 +    0];
    ld.global.v4.f32 {%fh4,  %fh5,  %fh6,  %fh7},  [%rd8 + 2048];
    ld.global.v4.f32 {%fh8,  %fh9,  %fh10, %fh11}, [%rd8 + 4096];
    ld.global.v4.f32 {%fh12, %fh13, %fh14, %fh15}, [%rd8 + 6144];
    bra L_HM8_REDUCE;
L_HM8_LD_BF16:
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

L_HM8_REDUCE:
    griddepcontrol.wait;
    // Chunk 0 (+0): issue all 8 expert loads + sh_raw concurrently before exact 0..7 sum
    ld.global.v4.f32 {%fb0,  %fb1,  %fb2,  %fb3},  [%rd10 +     0];
    ld.global.v4.f32 {%ft0,  %ft1,  %ft2,  %ft3},  [%rd10 +  8192];
    ld.global.v4.f32 {%ft4,  %ft5,  %ft6,  %ft7},  [%rd10 + 16384];
    ld.global.v4.f32 {%ft8,  %ft9,  %ft10, %ft11}, [%rd10 + 24576];
    ld.global.v4.f32 {%ft12, %ft13, %ft14, %ft15}, [%rd10 + 32768];
    ld.global.v4.f32 {%ft16, %ft17, %ft18, %ft19}, [%rd10 + 40960];
    ld.global.v4.f32 {%ft20, %ft21, %ft22, %ft23}, [%rd10 + 49152];
    ld.global.v4.f32 {%ft24, %ft25, %ft26, %ft27}, [%rd10 + 57344];
    ld.global.v4.f32 {%ft28, %ft29, %ft30, %ft31}, [%rd24 +     0];
    add.f32 %fb0, %fb0, %ft0;  add.f32 %fb1, %fb1, %ft1;  add.f32 %fb2, %fb2, %ft2;  add.f32 %fb3, %fb3, %ft3;
    add.f32 %fb0, %fb0, %ft4;  add.f32 %fb1, %fb1, %ft5;  add.f32 %fb2, %fb2, %ft6;  add.f32 %fb3, %fb3, %ft7;
    add.f32 %fb0, %fb0, %ft8;  add.f32 %fb1, %fb1, %ft9;  add.f32 %fb2, %fb2, %ft10; add.f32 %fb3, %fb3, %ft11;
    add.f32 %fb0, %fb0, %ft12; add.f32 %fb1, %fb1, %ft13; add.f32 %fb2, %fb2, %ft14; add.f32 %fb3, %fb3, %ft15;
    add.f32 %fb0, %fb0, %ft16; add.f32 %fb1, %fb1, %ft17; add.f32 %fb2, %fb2, %ft18; add.f32 %fb3, %fb3, %ft19;
    add.f32 %fb0, %fb0, %ft20; add.f32 %fb1, %fb1, %ft21; add.f32 %fb2, %fb2, %ft22; add.f32 %fb3, %fb3, %ft23;
    add.f32 %fb0, %fb0, %ft24; add.f32 %fb1, %fb1, %ft25; add.f32 %fb2, %fb2, %ft26; add.f32 %fb3, %fb3, %ft27;
    fma.rn.f32 %fb0, %ft28, %f11, %fb0; fma.rn.f32 %fb1, %ft29, %f11, %fb1;
    fma.rn.f32 %fb2, %ft30, %f11, %fb2; fma.rn.f32 %fb3, %ft31, %f11, %fb3;

    // Chunk 1 (+2048)
    add.u64 %rd10, %rd10, 2048;
    ld.global.v4.f32 {%fb4,  %fb5,  %fb6,  %fb7},  [%rd10 +     0];
    ld.global.v4.f32 {%ft0,  %ft1,  %ft2,  %ft3},  [%rd10 +  8192];
    ld.global.v4.f32 {%ft4,  %ft5,  %ft6,  %ft7},  [%rd10 + 16384];
    ld.global.v4.f32 {%ft8,  %ft9,  %ft10, %ft11}, [%rd10 + 24576];
    ld.global.v4.f32 {%ft12, %ft13, %ft14, %ft15}, [%rd10 + 32768];
    ld.global.v4.f32 {%ft16, %ft17, %ft18, %ft19}, [%rd10 + 40960];
    ld.global.v4.f32 {%ft20, %ft21, %ft22, %ft23}, [%rd10 + 49152];
    ld.global.v4.f32 {%ft24, %ft25, %ft26, %ft27}, [%rd10 + 57344];
    ld.global.v4.f32 {%ft28, %ft29, %ft30, %ft31}, [%rd24 +  2048];
    add.f32 %fb4, %fb4, %ft0;  add.f32 %fb5, %fb5, %ft1;  add.f32 %fb6, %fb6, %ft2;  add.f32 %fb7, %fb7, %ft3;
    add.f32 %fb4, %fb4, %ft4;  add.f32 %fb5, %fb5, %ft5;  add.f32 %fb6, %fb6, %ft6;  add.f32 %fb7, %fb7, %ft7;
    add.f32 %fb4, %fb4, %ft8;  add.f32 %fb5, %fb5, %ft9;  add.f32 %fb6, %fb6, %ft10; add.f32 %fb7, %fb7, %ft11;
    add.f32 %fb4, %fb4, %ft12; add.f32 %fb5, %fb5, %ft13; add.f32 %fb6, %fb6, %ft14; add.f32 %fb7, %fb7, %ft15;
    add.f32 %fb4, %fb4, %ft16; add.f32 %fb5, %fb5, %ft17; add.f32 %fb6, %fb6, %ft18; add.f32 %fb7, %fb7, %ft19;
    add.f32 %fb4, %fb4, %ft20; add.f32 %fb5, %fb5, %ft21; add.f32 %fb6, %fb6, %ft22; add.f32 %fb7, %fb7, %ft23;
    add.f32 %fb4, %fb4, %ft24; add.f32 %fb5, %fb5, %ft25; add.f32 %fb6, %fb6, %ft26; add.f32 %fb7, %fb7, %ft27;
    fma.rn.f32 %fb4, %ft28, %f11, %fb4; fma.rn.f32 %fb5, %ft29, %f11, %fb5;
    fma.rn.f32 %fb6, %ft30, %f11, %fb6; fma.rn.f32 %fb7, %ft31, %f11, %fb7;

    // Chunk 2 (+4096)
    add.u64 %rd10, %rd10, 2048;
    ld.global.v4.f32 {%fb8,  %fb9,  %fb10, %fb11}, [%rd10 +     0];
    ld.global.v4.f32 {%ft0,  %ft1,  %ft2,  %ft3},  [%rd10 +  8192];
    ld.global.v4.f32 {%ft4,  %ft5,  %ft6,  %ft7},  [%rd10 + 16384];
    ld.global.v4.f32 {%ft8,  %ft9,  %ft10, %ft11}, [%rd10 + 24576];
    ld.global.v4.f32 {%ft12, %ft13, %ft14, %ft15}, [%rd10 + 32768];
    ld.global.v4.f32 {%ft16, %ft17, %ft18, %ft19}, [%rd10 + 40960];
    ld.global.v4.f32 {%ft20, %ft21, %ft22, %ft23}, [%rd10 + 49152];
    ld.global.v4.f32 {%ft24, %ft25, %ft26, %ft27}, [%rd10 + 57344];
    ld.global.v4.f32 {%ft28, %ft29, %ft30, %ft31}, [%rd24 +  4096];
    add.f32 %fb8, %fb8, %ft0;  add.f32 %fb9, %fb9, %ft1;  add.f32 %fb10, %fb10, %ft2;  add.f32 %fb11, %fb11, %ft3;
    add.f32 %fb8, %fb8, %ft4;  add.f32 %fb9, %fb9, %ft5;  add.f32 %fb10, %fb10, %ft6;  add.f32 %fb11, %fb11, %ft7;
    add.f32 %fb8, %fb8, %ft8;  add.f32 %fb9, %fb9, %ft9;  add.f32 %fb10, %fb10, %ft10; add.f32 %fb11, %fb11, %ft11;
    add.f32 %fb8, %fb8, %ft12; add.f32 %fb9, %fb9, %ft13; add.f32 %fb10, %fb10, %ft14; add.f32 %fb11, %fb11, %ft15;
    add.f32 %fb8, %fb8, %ft16; add.f32 %fb9, %fb9, %ft17; add.f32 %fb10, %fb10, %ft18; add.f32 %fb11, %fb11, %ft19;
    add.f32 %fb8, %fb8, %ft20; add.f32 %fb9, %fb9, %ft21; add.f32 %fb10, %fb10, %ft22; add.f32 %fb11, %fb11, %ft23;
    add.f32 %fb8, %fb8, %ft24; add.f32 %fb9, %fb9, %ft25; add.f32 %fb10, %fb10, %ft26; add.f32 %fb11, %fb11, %ft27;
    fma.rn.f32 %fb8,  %ft28, %f11, %fb8;  fma.rn.f32 %fb9,  %ft29, %f11, %fb9;
    fma.rn.f32 %fb10, %ft30, %f11, %fb10; fma.rn.f32 %fb11, %ft31, %f11, %fb11;

    // Chunk 3 (+6144)
    add.u64 %rd10, %rd10, 2048;
    ld.global.v4.f32 {%fb12, %fb13, %fb14, %fb15}, [%rd10 +     0];
    ld.global.v4.f32 {%ft0,  %ft1,  %ft2,  %ft3},  [%rd10 +  8192];
    ld.global.v4.f32 {%ft4,  %ft5,  %ft6,  %ft7},  [%rd10 + 16384];
    ld.global.v4.f32 {%ft8,  %ft9,  %ft10, %ft11}, [%rd10 + 24576];
    ld.global.v4.f32 {%ft12, %ft13, %ft14, %ft15}, [%rd10 + 32768];
    ld.global.v4.f32 {%ft16, %ft17, %ft18, %ft19}, [%rd10 + 40960];
    ld.global.v4.f32 {%ft20, %ft21, %ft22, %ft23}, [%rd10 + 49152];
    ld.global.v4.f32 {%ft24, %ft25, %ft26, %ft27}, [%rd10 + 57344];
    ld.global.v4.f32 {%ft28, %ft29, %ft30, %ft31}, [%rd24 +  6144];
    add.f32 %fb12, %fb12, %ft0;  add.f32 %fb13, %fb13, %ft1;  add.f32 %fb14, %fb14, %ft2;  add.f32 %fb15, %fb15, %ft3;
    add.f32 %fb12, %fb12, %ft4;  add.f32 %fb13, %fb13, %ft5;  add.f32 %fb14, %fb14, %ft6;  add.f32 %fb15, %fb15, %ft7;
    add.f32 %fb12, %fb12, %ft8;  add.f32 %fb13, %fb13, %ft9;  add.f32 %fb14, %fb14, %ft10; add.f32 %fb15, %fb15, %ft11;
    add.f32 %fb12, %fb12, %ft12; add.f32 %fb13, %fb13, %ft13; add.f32 %fb14, %fb14, %ft14; add.f32 %fb15, %fb15, %ft15;
    add.f32 %fb12, %fb12, %ft16; add.f32 %fb13, %fb13, %ft17; add.f32 %fb14, %fb14, %ft18; add.f32 %fb15, %fb15, %ft19;
    add.f32 %fb12, %fb12, %ft20; add.f32 %fb13, %fb13, %ft21; add.f32 %fb14, %fb14, %ft22; add.f32 %fb15, %fb15, %ft23;
    add.f32 %fb12, %fb12, %ft24; add.f32 %fb13, %fb13, %ft25; add.f32 %fb14, %fb14, %ft26; add.f32 %fb15, %fb15, %ft27;
    fma.rn.f32 %fb12, %ft28, %f11, %fb12; fma.rn.f32 %fb13, %ft29, %f11, %fb13;
    fma.rn.f32 %fb14, %ft30, %f11, %fb14; fma.rn.f32 %fb15, %ft31, %f11, %fb15;

    // Combine into HC residual
    fma.rn.f32 %fh0,  %f8, %fb0,  %fh0;  fma.rn.f32 %fh1,  %f8, %fb1,  %fh1;
    fma.rn.f32 %fh2,  %f8, %fb2,  %fh2;  fma.rn.f32 %fh3,  %f8, %fb3,  %fh3;
    fma.rn.f32 %fh4,  %f8, %fb4,  %fh4;  fma.rn.f32 %fh5,  %f8, %fb5,  %fh5;
    fma.rn.f32 %fh6,  %f8, %fb6,  %fh6;  fma.rn.f32 %fh7,  %f8, %fb7,  %fh7;
    fma.rn.f32 %fh8,  %f8, %fb8,  %fh8;  fma.rn.f32 %fh9,  %f8, %fb9,  %fh9;
    fma.rn.f32 %fh10, %f8, %fb10, %fh10; fma.rn.f32 %fh11, %f8, %fb11, %fh11;
    fma.rn.f32 %fh12, %f8, %fb12, %fh12; fma.rn.f32 %fh13, %f8, %fb13, %fh13;
    fma.rn.f32 %fh14, %f8, %fb14, %fh14; fma.rn.f32 %fh15, %f8, %fb15, %fh15;

    @%p9 bra L_HM8_ST_BF16;
    st.global.v4.f32 [%rd8 +    0], {%fh0,  %fh1,  %fh2,  %fh3};
    st.global.v4.f32 [%rd8 + 2048], {%fh4,  %fh5,  %fh6,  %fh7};
    st.global.v4.f32 [%rd8 + 4096], {%fh8,  %fh9,  %fh10, %fh11};
    st.global.v4.f32 [%rd8 + 6144], {%fh12, %fh13, %fh14, %fh15};
    bra L_HM8_SQ;
L_HM8_ST_BF16:
    cvt.rn.bf16x2.f32 %rw0, %fh1,  %fh0;  cvt.rn.bf16x2.f32 %rw1, %fh3,  %fh2;  st.global.v2.b32 [%rd27 +    0], {%rw0, %rw1};
    cvt.rn.bf16x2.f32 %rw2, %fh5,  %fh4;  cvt.rn.bf16x2.f32 %rw3, %fh7,  %fh6;  st.global.v2.b32 [%rd27 + 1024], {%rw2, %rw3};
    cvt.rn.bf16x2.f32 %rw4, %fh9,  %fh8;  cvt.rn.bf16x2.f32 %rw5, %fh11, %fh10; st.global.v2.b32 [%rd27 + 2048], {%rw4, %rw5};
    cvt.rn.bf16x2.f32 %rw6, %fh13, %fh12; cvt.rn.bf16x2.f32 %rw7, %fh15, %fh14; st.global.v2.b32 [%rd27 + 3072], {%rw6, %rw7};
    shl.b32 %r13, %rw0, 16; mov.b32 %fh0,  %r13; and.b32 %r13, %rw0, 0xFFFF0000; mov.b32 %fh1,  %r13;
    shl.b32 %r13, %rw1, 16; mov.b32 %fh2,  %r13; and.b32 %r13, %rw1, 0xFFFF0000; mov.b32 %fh3,  %r13;
    shl.b32 %r13, %rw2, 16; mov.b32 %fh4,  %r13; and.b32 %r13, %rw2, 0xFFFF0000; mov.b32 %fh5,  %r13;
    shl.b32 %r13, %rw3, 16; mov.b32 %fh6,  %r13; and.b32 %r13, %rw3, 0xFFFF0000; mov.b32 %fh7,  %r13;
    shl.b32 %r13, %rw4, 16; mov.b32 %fh8,  %r13; and.b32 %r13, %rw4, 0xFFFF0000; mov.b32 %fh9,  %r13;
    shl.b32 %r13, %rw5, 16; mov.b32 %fh10, %r13; and.b32 %r13, %rw5, 0xFFFF0000; mov.b32 %fh11, %r13;
    shl.b32 %r13, %rw6, 16; mov.b32 %fh12, %r13; and.b32 %r13, %rw6, 0xFFFF0000; mov.b32 %fh13, %r13;
    shl.b32 %r13, %rw7, 16; mov.b32 %fh14, %r13; and.b32 %r13, %rw7, 0xFFFF0000; mov.b32 %fh15, %r13;

L_HM8_SQ:
    setp.eq.u64 %p4, %rd4, 0;
    setp.eq.u64 %p3, %rd15, 0;
    and.pred %p3, %p4, %p3;
    @%p3 bra L_HM8_EXIT;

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
    @!%p3 bra L_HM8_INJ_CHK;
    add.u64 %rd18, %rd15, %rd26;
    cvt.rn.bf16x2.f32 %pk0, %fh1,  %fh0;  cvt.rn.bf16x2.f32 %pk1, %fh3,  %fh2;  st.global.v2.b32 [%rd18 +    0], {%pk0, %pk1};
    cvt.rn.bf16x2.f32 %pk0, %fh5,  %fh4;  cvt.rn.bf16x2.f32 %pk1, %fh7,  %fh6;  st.global.v2.b32 [%rd18 + 1024], {%pk0, %pk1};
    cvt.rn.bf16x2.f32 %pk0, %fh9,  %fh8;  cvt.rn.bf16x2.f32 %pk1, %fh11, %fh10; st.global.v2.b32 [%rd18 + 2048], {%pk0, %pk1};
    cvt.rn.bf16x2.f32 %pk0, %fh13, %fh12; cvt.rn.bf16x2.f32 %pk1, %fh15, %fh14; st.global.v2.b32 [%rd18 + 3072], {%pk0, %pk1};
    griddepcontrol.launch_dependents;

L_HM8_INJ_CHK:
    setp.eq.u64 %p5, %rd20, 0;
    @%p5 bra L_HM8_EXIT;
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
    @!%p6 bra L_HM8_EXIT;
    mov.u64 %rd22, s_inj; cvt.u64.u32 %rd23, %r6; shl.b64 %rd23, %rd23, 2; add.u64 %rd22, %rd22, %rd23;
    ld.shared.f32 %f0, [%rd22 +  0]; ld.shared.f32 %f1, [%rd22 + 16]; add.rn.f32 %f0, %f0, %f1;
    ld.shared.f32 %f1, [%rd22 + 32]; ld.shared.f32 %f2, [%rd22 + 48]; add.rn.f32 %f1, %f1, %f2;
    add.rn.f32 %f0, %f0, %f1;
    shl.b32 %r21, %r5, 4; shl.b32 %r23, %r6, 2; add.u32 %r21, %r21, %r23; add.u32 %r21, %r21, %r4;
    cvt.u64.u32 %rd22, %r21; shl.b64 %rd22, %rd22, 2; add.u64 %rd22, %rd21, %rd22;
    st.global.f32 [%rd22], %f0;

L_HM8_EXIT:
    ret;
}


// ============================================================================
// 4. q4_router_sk_topk_bucket_m1_f32
//    256-thread (8-warp), 1-barrier M=1 router SK-reduce + softmax + top-8
//    + direct bucket scatter + sorted active[0..8] compaction.
//    0-ULP bit-identical on every byte of d_bucket_pairs, d_bucket_wts,
//    d_bucket_cnt[0..512] to q4_router_sk_topk_bucket_w8_f32 at M=1.
//    Grid: (1, 1, 1), Block: (256, 1, 1).
// ============================================================================
.visible .entry q4_router_sk_topk_bucket_m1_f32(
    .param .u64 p_part_r,
    .param .u64 p_bucket_pairs,
    .param .u64 p_bucket_wts,
    .param .u64 p_bucket_cnt,
    .param .u32 p_max_m,
    .param .u32 p_sk,
    .param .u32 p_norm_topk
)
{
    .shared .align 16 .u32 s_eids[8];
    .shared .align 16 .f32 s_wts[8];

    .reg .pred %p<10>;
    .reg .u32  %r<26>, %re<8>;
    .reg .u64  %rd<16>;
    .reg .f32  %fv<8>, %fa<8>, %fb<8>, %fc<8>, %fd<8>, %f<10>;

    ld.param.u64 %rd0, [p_part_r];
    ld.param.u64 %rd1, [p_bucket_pairs];
    ld.param.u64 %rd2, [p_bucket_wts];
    ld.param.u64 %rd3, [p_bucket_cnt];
    ld.param.u32 %r1,  [p_max_m];
    ld.param.u32 %r2,  [p_sk];
    ld.param.u32 %r3,  [p_norm_topk];

    mov.u32 %r4, %tid.x;       // 0..255
    shr.u32 %r5, %r4, 5;       // warp 0..7
    and.b32 %r6, %r4, 31;      // lane 0..31
    shl.b32 %r20, %r6, 2;      // lane * 4 in 0..124
    setp.eq.u32 %p0, %r6, 0;

    griddepcontrol.wait;
    setp.ne.u32 %p1, %r5, 0;
    @%p1 bra L_RM1_SYNC;

    // Warp 0: exact Phase-1 SK reduction (M=1 -> split stride = 256*4 = 1024 B)
    cvt.u64.u32 %rd5, %r20; shl.b64 %rd5, %rd5, 2; add.u64 %rd5, %rd0, %rd5;
    mov.u32 %r9, 0;
L_RM1_SK4:
    add.u32 %r12, %r9, 4;
    setp.gt.u32 %p2, %r12, %r2;
    @%p2 bra L_RM1_SK2;
    ld.global.v4.f32 {%fa0, %fa1, %fa2, %fa3}, [%rd5 +    0]; ld.global.v4.f32 {%fa4, %fa5, %fa6, %fa7}, [%rd5 +  512];
    ld.global.v4.f32 {%fb0, %fb1, %fb2, %fb3}, [%rd5 + 1024]; ld.global.v4.f32 {%fb4, %fb5, %fb6, %fb7}, [%rd5 + 1536];
    ld.global.v4.f32 {%fc0, %fc1, %fc2, %fc3}, [%rd5 + 2048]; ld.global.v4.f32 {%fc4, %fc5, %fc6, %fc7}, [%rd5 + 2560];
    ld.global.v4.f32 {%fd0, %fd1, %fd2, %fd3}, [%rd5 + 3072]; ld.global.v4.f32 {%fd4, %fd5, %fd6, %fd7}, [%rd5 + 3584];
    setp.eq.u32 %p3, %r9, 0;
    @%p3 bra L_RM1_F4;
    add.f32 %fv0, %fv0, %fa0; add.f32 %fv1, %fv1, %fa1; add.f32 %fv2, %fv2, %fa2; add.f32 %fv3, %fv3, %fa3;
    add.f32 %fv4, %fv4, %fa4; add.f32 %fv5, %fv5, %fa5; add.f32 %fv6, %fv6, %fa6; add.f32 %fv7, %fv7, %fa7;
    bra L_RM1_A3;
L_RM1_F4:
    mov.f32 %fv0, %fa0; mov.f32 %fv1, %fa1; mov.f32 %fv2, %fa2; mov.f32 %fv3, %fa3;
    mov.f32 %fv4, %fa4; mov.f32 %fv5, %fa5; mov.f32 %fv6, %fa6; mov.f32 %fv7, %fa7;
L_RM1_A3:
    add.f32 %fv0, %fv0, %fb0; add.f32 %fv1, %fv1, %fb1; add.f32 %fv2, %fv2, %fb2; add.f32 %fv3, %fv3, %fb3;
    add.f32 %fv4, %fv4, %fb4; add.f32 %fv5, %fv5, %fb5; add.f32 %fv6, %fv6, %fb6; add.f32 %fv7, %fv7, %fb7;
    add.f32 %fv0, %fv0, %fc0; add.f32 %fv1, %fv1, %fc1; add.f32 %fv2, %fv2, %fc2; add.f32 %fv3, %fv3, %fc3;
    add.f32 %fv4, %fv4, %fc4; add.f32 %fv5, %fv5, %fc5; add.f32 %fv6, %fv6, %fc6; add.f32 %fv7, %fv7, %fc7;
    add.f32 %fv0, %fv0, %fd0; add.f32 %fv1, %fv1, %fd1; add.f32 %fv2, %fv2, %fd2; add.f32 %fv3, %fv3, %fd3;
    add.f32 %fv4, %fv4, %fd4; add.f32 %fv5, %fv5, %fd5; add.f32 %fv6, %fv6, %fd6; add.f32 %fv7, %fv7, %fd7;
    add.u64 %rd5, %rd5, 4096;
    add.u32 %r9, %r9, 4;
    bra L_RM1_SK4;
L_RM1_SK2:
    add.u32 %r12, %r9, 2;
    setp.gt.u32 %p2, %r12, %r2;
    @%p2 bra L_RM1_SK1;
    ld.global.v4.f32 {%fa0, %fa1, %fa2, %fa3}, [%rd5 +    0]; ld.global.v4.f32 {%fa4, %fa5, %fa6, %fa7}, [%rd5 +  512];
    ld.global.v4.f32 {%fb0, %fb1, %fb2, %fb3}, [%rd5 + 1024]; ld.global.v4.f32 {%fb4, %fb5, %fb6, %fb7}, [%rd5 + 1536];
    setp.eq.u32 %p3, %r9, 0;
    @%p3 bra L_RM1_F2;
    add.f32 %fv0, %fv0, %fa0; add.f32 %fv1, %fv1, %fa1; add.f32 %fv2, %fv2, %fa2; add.f32 %fv3, %fv3, %fa3;
    add.f32 %fv4, %fv4, %fa4; add.f32 %fv5, %fv5, %fa5; add.f32 %fv6, %fv6, %fa6; add.f32 %fv7, %fv7, %fa7;
    bra L_RM1_A1;
L_RM1_F2:
    mov.f32 %fv0, %fa0; mov.f32 %fv1, %fa1; mov.f32 %fv2, %fa2; mov.f32 %fv3, %fa3;
    mov.f32 %fv4, %fa4; mov.f32 %fv5, %fa5; mov.f32 %fv6, %fa6; mov.f32 %fv7, %fa7;
L_RM1_A1:
    add.f32 %fv0, %fv0, %fb0; add.f32 %fv1, %fv1, %fb1; add.f32 %fv2, %fv2, %fb2; add.f32 %fv3, %fv3, %fb3;
    add.f32 %fv4, %fv4, %fb4; add.f32 %fv5, %fv5, %fb5; add.f32 %fv6, %fv6, %fb6; add.f32 %fv7, %fv7, %fb7;
    add.u64 %rd5, %rd5, 2048;
    add.u32 %r9, %r9, 2;
L_RM1_SK1:
    setp.ge.u32 %p2, %r9, %r2;
    @%p2 bra L_RM1_SM;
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

L_RM1_SM:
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

    mov.f32 %f9, 0.0;
    mov.u32 %r11, 0;
L_RM1_K8:
    setp.ge.u32 %p2, %r11, 8;
    @%p2 bra L_RM1_NORM;
    mov.f32 %f4, %fv0; mov.u32 %r12, %r20;
    setp.gt.f32 %p3, %fv1, %f4; add.u32 %r13, %r20,   1; selp.f32 %f4, %fv1, %f4, %p3; selp.u32 %r12, %r13, %r12, %p3;
    setp.gt.f32 %p3, %fv2, %f4; add.u32 %r13, %r20,   2; selp.f32 %f4, %fv2, %f4, %p3; selp.u32 %r12, %r13, %r12, %p3;
    setp.gt.f32 %p3, %fv3, %f4; add.u32 %r13, %r20,   3; selp.f32 %f4, %fv3, %f4, %p3; selp.u32 %r12, %r13, %r12, %p3;
    setp.gt.f32 %p3, %fv4, %f4; add.u32 %r13, %r20, 128; selp.f32 %f4, %fv4, %f4, %p3; selp.u32 %r12, %r13, %r12, %p3;
    setp.gt.f32 %p3, %fv5, %f4; add.u32 %r13, %r20, 129; selp.f32 %f4, %fv5, %f4, %p3; selp.u32 %r12, %r13, %r12, %p3;
    setp.gt.f32 %p3, %fv6, %f4; add.u32 %r13, %r20, 130; selp.f32 %f4, %fv6, %f4, %p3; selp.u32 %r12, %r13, %r12, %p3;
    setp.gt.f32 %p3, %fv7, %f4; add.u32 %r13, %r20, 131; selp.f32 %f4, %fv7, %f4, %p3; selp.u32 %r12, %r13, %r12, %p3;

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
    add.u32 %r13, %r20,   0; setp.eq.u32 %p3, %r13, %r12; selp.f32 %fv0, %f8, %fv0, %p3;
    add.u32 %r13, %r20,   1; setp.eq.u32 %p3, %r13, %r12; selp.f32 %fv1, %f8, %fv1, %p3;
    add.u32 %r13, %r20,   2; setp.eq.u32 %p3, %r13, %r12; selp.f32 %fv2, %f8, %fv2, %p3;
    add.u32 %r13, %r20,   3; setp.eq.u32 %p3, %r13, %r12; selp.f32 %fv3, %f8, %fv3, %p3;
    add.u32 %r13, %r20, 128; setp.eq.u32 %p3, %r13, %r12; selp.f32 %fv4, %f8, %fv4, %p3;
    add.u32 %r13, %r20, 129; setp.eq.u32 %p3, %r13, %r12; selp.f32 %fv5, %f8, %fv5, %p3;
    add.u32 %r13, %r20, 130; setp.eq.u32 %p3, %r13, %r12; selp.f32 %fv6, %f8, %fv6, %p3;
    add.u32 %r13, %r20, 131; setp.eq.u32 %p3, %r13, %r12; selp.f32 %fv7, %f8, %fv7, %p3;

    cvt.u64.u32 %rd6, %r11; shl.b64 %rd6, %rd6, 2;
    mov.u64 %rd7, s_eids; add.u64 %rd7, %rd7, %rd6;
    mov.u64 %rd8, s_wts;  add.u64 %rd8, %rd8, %rd6;
    @%p0 st.shared.u32 [%rd7], %r12;
    @%p0 st.shared.f32 [%rd8], %f4;
    add.f32 %f9, %f9, %f4;
    add.u32 %r11, %r11, 1;
    bra L_RM1_K8;

L_RM1_NORM:
    bar.warp.sync 0xffffffff;
    setp.eq.u32 %p2, %r3, 0;
    @%p2 bra L_RM1_SYNC;
    shfl.sync.idx.b32 %f9, %f9, 0, 0x1f, 0xffffffff;
    setp.lt.u32 %p3, %r6, 8;
    @!%p3 bra L_RM1_SYNC;
    cvt.u64.u32 %rd6, %r6; shl.b64 %rd6, %rd6, 2;
    mov.u64 %rd8, s_wts; add.u64 %rd8, %rd8, %rd6;
    ld.shared.f32 %f6, [%rd8];
    div.rn.f32 %f6, %f6, %f9;
    st.shared.f32 [%rd8], %f6;

L_RM1_SYNC:
    bar.sync 0;

    // All 256 threads broadcast s_eids[0..7] in 2 v4 shared loads
    ld.shared.v4.u32 {%re0, %re1, %re2, %re3}, [s_eids +  0];
    ld.shared.v4.u32 {%re4, %re5, %re6, %re7}, [s_eids + 16];

    mov.u32 %r17, 0;
    mov.u32 %r18, 0;
    setp.eq.u32 %p2, %r4, %re0; @%p2 mov.u32 %r17, 1; @%p2 mov.u32 %r18, 0;
    setp.eq.u32 %p2, %r4, %re1; @%p2 mov.u32 %r17, 1; @%p2 mov.u32 %r18, 1;
    setp.eq.u32 %p2, %r4, %re2; @%p2 mov.u32 %r17, 1; @%p2 mov.u32 %r18, 2;
    setp.eq.u32 %p2, %r4, %re3; @%p2 mov.u32 %r17, 1; @%p2 mov.u32 %r18, 3;
    setp.eq.u32 %p2, %r4, %re4; @%p2 mov.u32 %r17, 1; @%p2 mov.u32 %r18, 4;
    setp.eq.u32 %p2, %r4, %re5; @%p2 mov.u32 %r17, 1; @%p2 mov.u32 %r18, 5;
    setp.eq.u32 %p2, %r4, %re6; @%p2 mov.u32 %r17, 1; @%p2 mov.u32 %r18, 6;
    setp.eq.u32 %p2, %r4, %re7; @%p2 mov.u32 %r17, 1; @%p2 mov.u32 %r18, 7;

    cvt.u64.u32 %rd9, %r4; shl.b64 %rd9, %rd9, 2;
    add.u64 %rd10, %rd3, %rd9;
    st.global.u32 [%rd10], %r17;

    setp.eq.u32 %p2, %r17, 0;
    @%p2 bra L_RM1_ACT;
    mul.wide.u32 %rd11, %r4, %r1; shl.b64 %rd11, %rd11, 2;
    add.u64 %rd12, %rd1, %rd11;
    add.u64 %rd13, %rd2, %rd11;
    cvt.u64.u32 %rd14, %r18; shl.b64 %rd14, %rd14, 2;
    mov.u64 %rd15, s_wts; add.u64 %rd15, %rd15, %rd14;
    ld.shared.f32 %f0, [%rd15];
    st.global.u32 [%rd12], %r18;
    st.global.f32 [%rd13], %f0;

L_RM1_ACT:
    setp.lt.u32 %p3, %r4, 8;
    @%p3 bra L_RM1_SORT8;
    mov.u32 %r21, 0xffffffff;
    add.u64 %rd10, %rd3, 1024; add.u64 %rd10, %rd10, %rd9;
    st.global.u32 [%rd10], %r21;
    griddepcontrol.launch_dependents;
    ret;

L_RM1_SORT8:
    mov.u64 %rd14, s_eids; add.u64 %rd14, %rd14, %rd9;
    ld.shared.u32 %r22, [%rd14];
    mov.u32 %r23, 0;
    setp.lt.u32 %p4, %re0, %r22; @%p4 add.u32 %r23, %r23, 1;
    setp.lt.u32 %p4, %re1, %r22; @%p4 add.u32 %r23, %r23, 1;
    setp.lt.u32 %p4, %re2, %r22; @%p4 add.u32 %r23, %r23, 1;
    setp.lt.u32 %p4, %re3, %r22; @%p4 add.u32 %r23, %r23, 1;
    setp.lt.u32 %p4, %re4, %r22; @%p4 add.u32 %r23, %r23, 1;
    setp.lt.u32 %p4, %re5, %r22; @%p4 add.u32 %r23, %r23, 1;
    setp.lt.u32 %p4, %re6, %r22; @%p4 add.u32 %r23, %r23, 1;
    setp.lt.u32 %p4, %re7, %r22; @%p4 add.u32 %r23, %r23, 1;
    cvt.u64.u32 %rd15, %r23; shl.b64 %rd15, %rd15, 2;
    add.u64 %rd10, %rd3, 1024; add.u64 %rd10, %rd10, %rd15;
    st.global.u32 [%rd10], %r22;
    griddepcontrol.launch_dependents;
    ret;
}


// ============================================================================
// 5. q4_wgmma_fp8_moe_gu_split_b32_8s_m8_pdl (early launch_dependents at kb=bk/2)
//    0-ULP bit-identical to q4_wgmma_fp8_moe_gu_split_b32_8s_m8.
// ============================================================================
.visible .entry q4_wgmma_fp8_moe_gu_split_b32_8s_m8_pdl(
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
    .shared .align 16 .u32 s_tok[16];
    .reg .pred %p<15>, %px0;
    .reg .u32  %r<46>;
    .reg .u64  %rd<28>, %rd_wstep<4>, %rd_x0, %rd_xsp, %rd_kbb;
    .reg .u64  %rd_da0, %rd_db0, %rd_da, %rd_db, %rd_ta, %rd_tb, %rd_xsr;
    .reg .u64  %rd_sw0, %rd_sx0, %rd_sxs0, %rd_stok, %rd_dw, %rd_ds, %rd_pb;
    .reg .f32  %fa<4>, %ft<16>, %fx<4>, %fw<4>, %fws;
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
    @%p0 bra L_R35GS8_EARLY;
    cvt.u64.u32 %rd7, %r32; shl.b64 %rd7, %rd7, 2; add.u64 %rd7, %rd4, %rd7;
    ld.global.u32 %r33, [%rd7];
    setp.eq.u32 %p0, %r33, 0;
    @%p0 bra L_R35GS8_EARLY;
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
    shr.u32 %r15, %r10, 7;              // bk = 16
    shl.b32 %r43, %r15, 2;              // b32 scales/tok = 64
    shr.u32 %r34, %r5, 7;
    mul.wide.u32 %rd8, %r34, %r15; shl.b64 %rd8, %rd8, 2; add.u64 %rd_ds, %rd_ds, %rd8;
    mul.wide.u32 %rd8, %r32, %r12; shl.b64 %rd8, %rd8, 2;
    add.u64 %rd_pb, %rd3, %rd8;
    mov.u64 %rd8, s_dyn; cvt.u64.u32 %rd10, %r18;
    add.u64 %rd_sw0, %rd8, %rd10;
    add.u64 %rd_sx0, %rd_sw0, 65536;
    and.b64 %rd_da0, %rd8, 0x3FFFF; shr.b64 %rd_da0, %rd_da0, 4; or.b64 %rd_da0, %rd_da0, 0x4000004000010000;
    add.u64 %rd_db0, %rd_da0, 4096;
    mov.u64 %rd_sxs0, s_xs;
    mov.u64 %rd_stok, s_tok;
    // Preload all 16 weight scales ONCE across all tok_base chunks
    setp.lt.u32 %p7, %r0, 4;
    @!%p7 bra L_R35GS8_WS_DONE;
    cvt.u64.u32 %rd14, %r0; shl.b64 %rd14, %rd14, 4;
    add.u64 %rd15, %rd_ds, %rd14;
    ld.global.nc.v4.f32 {%fw0, %fw1, %fw2, %fw3}, [%rd15];
    mov.u64 %rd15, s_ws; add.u64 %rd15, %rd15, %rd14;
    st.shared.v4.f32 [%rd15], {%fw0, %fw1, %fw2, %fw3};
L_R35GS8_WS_DONE:
    shr.u32 %r44, %r0, 4;               // x_scale tok in 0..7
    and.b32 %r45, %r0, 15;              // x_scale kb in 0..15
    mov.u32 %r36, 0;
L_R35GS8_TB:
    sub.u32 %r37, %r33, %r36; min.u32 %r37, %r37, 8;
    sub.u32 %r38, %r37, 1;
    setp.lt.u32 %p1, %r0, 8;
    @!%p1 bra L_R35GS8_PT_DONE;
    min.u32 %r25, %r0, %r38; add.u32 %r25, %r36, %r25;
    cvt.u64.u32 %rd14, %r25; shl.b64 %rd14, %rd14, 2;
    add.u64 %rd15, %rd_pb, %rd14; ld.global.u32 %r26, [%rd15];
    cvt.u64.u32 %rd14, %r0; shl.b64 %rd14, %rd14, 2;
    add.u64 %rd15, %rd_stok, %rd14; st.shared.u32 [%rd15], %r26;
L_R35GS8_PT_DONE:
    bar.sync 0;
    setp.lt.u32 %px0, %r6, %r37;
    mov.u64 %rd_x0, %rd0;
    @!%px0 bra L_R35GS8_X0_DONE;
    cvt.u64.u32 %rd14, %r6; shl.b64 %rd14, %rd14, 2; add.u64 %rd14, %rd_stok, %rd14;
    ld.shared.u32 %r21, [%rd14]; shr.u32 %r21, %r21, 3;
    mul.wide.u32 %rd_x0, %r21, %r10; add.u64 %rd_x0, %rd_x0, %rd9; add.u64 %rd_x0, %rd0, %rd_x0;
L_R35GS8_X0_DONE:
    // All 128 threads load 4 b32 x_scales each: 8 toks x 16 kb x 4 sb = 512 floats!
    setp.lt.u32 %p11, %r44, %r37;
    mov.u64 %rd_xsp, %rd1;
    @!%p11 bra L_R35GS8_XSP_DONE;
    cvt.u64.u32 %rd14, %r44; shl.b64 %rd14, %rd14, 2; add.u64 %rd14, %rd_stok, %rd14;
    ld.shared.u32 %r21, [%rd14]; shr.u32 %r21, %r21, 3;
    mul.wide.u32 %rd_xsp, %r21, %r43;
    shl.b32 %r21, %r45, 2; cvt.u64.u32 %rd14, %r21; add.u64 %rd_xsp, %rd_xsp, %rd14;
    shl.b64 %rd_xsp, %rd_xsp, 2; add.u64 %rd_xsp, %rd1, %rd_xsp;
L_R35GS8_XSP_DONE:
    mov.f32 %fa0, 0.0; mov.f32 %fa1, 0.0; mov.f32 %fa2, 0.0; mov.f32 %fa3, 0.0;
    mov.u64 %rd25, %rd_dw;
    @%p11 ld.global.v4.f32 {%fx0, %fx1, %fx2, %fx3}, [%rd_xsp];
    cp.async.cg.shared.global [%rd_sw0 +    0], [%rd25], 16;
    add.u64 %rd20, %rd25, %rd_wstep1; cp.async.cg.shared.global [%rd_sw0 + 2048], [%rd20], 16;
    add.u64 %rd20, %rd25, %rd_wstep2; cp.async.cg.shared.global [%rd_sw0 + 4096], [%rd20], 16;
    add.u64 %rd20, %rd25, %rd_wstep3; cp.async.cg.shared.global [%rd_sw0 + 6144], [%rd20], 16;
    @%px0 cp.async.cg.shared.global [%rd_sx0], [%rd_x0], 16;
    cp.async.commit_group;
    add.u64 %rd21, %rd_sw0, 8192; add.u64 %rd24, %rd25, 128;
    cp.async.cg.shared.global [%rd21 +    0], [%rd24], 16;
    add.u64 %rd20, %rd24, %rd_wstep1; cp.async.cg.shared.global [%rd21 + 2048], [%rd20], 16;
    add.u64 %rd20, %rd24, %rd_wstep2; cp.async.cg.shared.global [%rd21 + 4096], [%rd20], 16;
    add.u64 %rd20, %rd24, %rd_wstep3; cp.async.cg.shared.global [%rd21 + 6144], [%rd20], 16;
    @%px0 add.u64 %rd20, %rd_x0, 128; @%px0 cp.async.cg.shared.global [%rd_sx0 + 1024], [%rd20], 16;
    cp.async.commit_group;
    add.u64 %rd21, %rd_sw0, 16384; add.u64 %rd24, %rd25, 256;
    cp.async.cg.shared.global [%rd21 +    0], [%rd24], 16;
    add.u64 %rd20, %rd24, %rd_wstep1; cp.async.cg.shared.global [%rd21 + 2048], [%rd20], 16;
    add.u64 %rd20, %rd24, %rd_wstep2; cp.async.cg.shared.global [%rd21 + 4096], [%rd20], 16;
    add.u64 %rd20, %rd24, %rd_wstep3; cp.async.cg.shared.global [%rd21 + 6144], [%rd20], 16;
    @%px0 add.u64 %rd20, %rd_x0, 256; @%px0 cp.async.cg.shared.global [%rd_sx0 + 2048], [%rd20], 16;
    cp.async.commit_group;
    add.u64 %rd21, %rd_sw0, 24576; add.u64 %rd24, %rd25, 384;
    cp.async.cg.shared.global [%rd21 +    0], [%rd24], 16;
    add.u64 %rd20, %rd24, %rd_wstep1; cp.async.cg.shared.global [%rd21 + 2048], [%rd20], 16;
    add.u64 %rd20, %rd24, %rd_wstep2; cp.async.cg.shared.global [%rd21 + 4096], [%rd20], 16;
    add.u64 %rd20, %rd24, %rd_wstep3; cp.async.cg.shared.global [%rd21 + 6144], [%rd20], 16;
    @%px0 add.u64 %rd20, %rd_x0, 384; @%px0 cp.async.cg.shared.global [%rd_sx0 + 3072], [%rd20], 16;
    cp.async.commit_group;
    add.u64 %rd21, %rd_sw0, 32768; add.u64 %rd24, %rd25, 512;
    cp.async.cg.shared.global [%rd21 +    0], [%rd24], 16;
    add.u64 %rd20, %rd24, %rd_wstep1; cp.async.cg.shared.global [%rd21 + 2048], [%rd20], 16;
    add.u64 %rd20, %rd24, %rd_wstep2; cp.async.cg.shared.global [%rd21 + 4096], [%rd20], 16;
    add.u64 %rd20, %rd24, %rd_wstep3; cp.async.cg.shared.global [%rd21 + 6144], [%rd20], 16;
    @%px0 add.u64 %rd20, %rd_x0, 512; @%px0 cp.async.cg.shared.global [%rd_sx0 + 4096], [%rd20], 16;
    cp.async.commit_group;
    add.u64 %rd21, %rd_sw0, 40960; add.u64 %rd24, %rd25, 640;
    cp.async.cg.shared.global [%rd21 +    0], [%rd24], 16;
    add.u64 %rd20, %rd24, %rd_wstep1; cp.async.cg.shared.global [%rd21 + 2048], [%rd20], 16;
    add.u64 %rd20, %rd24, %rd_wstep2; cp.async.cg.shared.global [%rd21 + 4096], [%rd20], 16;
    add.u64 %rd20, %rd24, %rd_wstep3; cp.async.cg.shared.global [%rd21 + 6144], [%rd20], 16;
    @%px0 add.u64 %rd20, %rd_x0, 640; @%px0 cp.async.cg.shared.global [%rd_sx0 + 5120], [%rd20], 16;
    cp.async.commit_group;
    add.u64 %rd21, %rd_sw0, 49152; add.u64 %rd24, %rd25, 768;
    cp.async.cg.shared.global [%rd21 +    0], [%rd24], 16;
    add.u64 %rd20, %rd24, %rd_wstep1; cp.async.cg.shared.global [%rd21 + 2048], [%rd20], 16;
    add.u64 %rd20, %rd24, %rd_wstep2; cp.async.cg.shared.global [%rd21 + 4096], [%rd20], 16;
    add.u64 %rd20, %rd24, %rd_wstep3; cp.async.cg.shared.global [%rd21 + 6144], [%rd20], 16;
    @%px0 add.u64 %rd20, %rd_x0, 768; @%px0 cp.async.cg.shared.global [%rd_sx0 + 6144], [%rd20], 16;
    cp.async.commit_group;
    // Store all 512 b32 x_scales into s_xs[kb][sb][tok] while 7 stages transfer
    shl.b32 %r21, %r45, 7; shl.b32 %r22, %r44, 2; add.u32 %r21, %r21, %r22;
    cvt.u64.u32 %rd10, %r21; add.u64 %rd10, %rd_sxs0, %rd10;
    @%p11 st.shared.f32 [%rd10 +  0], %fx0;
    @%p11 st.shared.f32 [%rd10 + 32], %fx1;
    @%p11 st.shared.f32 [%rd10 + 64], %fx2;
    @%p11 st.shared.f32 [%rd10 + 96], %fx3;
    mov.u32 %r20, 0;
L_R35GS8_KB:
    sub.u32 %r22, %r15, %r20;
    setp.ge.u32 %p7, %r22, 7; @%p7 bra L_R35GS8_WG6;
    setp.eq.u32 %p7, %r22, 6; @%p7 bra L_R35GS8_WG5;
    setp.eq.u32 %p7, %r22, 5; @%p7 bra L_R35GS8_WG4;
    setp.eq.u32 %p7, %r22, 4; @%p7 bra L_R35GS8_WG3;
    setp.eq.u32 %p7, %r22, 3; @%p7 bra L_R35GS8_WG2;
    setp.eq.u32 %p7, %r22, 2; @%p7 bra L_R35GS8_WG1;
    cp.async.wait_group 0; bra L_R35GS8_WGD;
L_R35GS8_WG6:
    cp.async.wait_group 6; bra L_R35GS8_WGD;
L_R35GS8_WG5:
    cp.async.wait_group 5; bra L_R35GS8_WGD;
L_R35GS8_WG4:
    cp.async.wait_group 4; bra L_R35GS8_WGD;
L_R35GS8_WG3:
    cp.async.wait_group 3; bra L_R35GS8_WGD;
L_R35GS8_WG2:
    cp.async.wait_group 2; bra L_R35GS8_WGD;
L_R35GS8_WG1:
    cp.async.wait_group 1;
L_R35GS8_WGD:
    bar.sync 0;
    fence.proxy.async.shared::cta;
    and.b32 %r29, %r20, 7;
    cvt.u64.u32 %rd14, %r29;
    shl.b64 %rd15, %rd14, 9; add.u64 %rd_da, %rd_da0, %rd15;
    shl.b64 %rd15, %rd14, 6; add.u64 %rd_db, %rd_db0, %rd15;
    cvt.u64.u32 %rd14, %r20; shl.b64 %rd15, %rd14, 7; add.u64 %rd_xsr, %rd_sxs0, %rd15;
    cvt.u64.u32 %rd14, %r14; shl.b64 %rd14, %rd14, 2; add.u64 %rd_xsr, %rd_xsr, %rd14;
    // Issue ALL 4 b32 sub-blocks back-to-back into disjoint %ft0..15
    wgmma.fence.sync.aligned;
    wgmma.mma_async.sync.aligned.m64n8k32.f32.e4m3.e4m3 {%ft0,%ft1,%ft2,%ft3},     %rd_da, %rd_db, 0, 1, 1;
    add.u64 %rd_ta, %rd_da, 2; add.u64 %rd_tb, %rd_db, 2;
    wgmma.mma_async.sync.aligned.m64n8k32.f32.e4m3.e4m3 {%ft4,%ft5,%ft6,%ft7},     %rd_ta, %rd_tb, 0, 1, 1;
    add.u64 %rd_ta, %rd_da, 4; add.u64 %rd_tb, %rd_db, 4;
    wgmma.mma_async.sync.aligned.m64n8k32.f32.e4m3.e4m3 {%ft8,%ft9,%ft10,%ft11},   %rd_ta, %rd_tb, 0, 1, 1;
    add.u64 %rd_ta, %rd_da, 6; add.u64 %rd_tb, %rd_db, 6;
    wgmma.mma_async.sync.aligned.m64n8k32.f32.e4m3.e4m3 {%ft12,%ft13,%ft14,%ft15}, %rd_ta, %rd_tb, 0, 1, 1;
    wgmma.commit_group.sync.aligned;
    add.u32 %r21, %r20, 7;
    setp.lt.u32 %p7, %r21, %r15;
    @!%p7 bra L_R35GS8_WAIT;
    and.b32 %r24, %r21, 7; cvt.u64.u32 %rd14, %r24;
    shl.b64 %rd15, %rd14, 13; add.u64 %rd21, %rd_sw0, %rd15;
    shl.b64 %rd15, %rd14, 10; add.u64 %rd22, %rd_sx0, %rd15;
    cvt.u64.u32 %rd_kbb, %r21; shl.b64 %rd_kbb, %rd_kbb, 7; add.u64 %rd24, %rd25, %rd_kbb;
    cp.async.cg.shared.global [%rd21 +    0], [%rd24], 16;
    add.u64 %rd20, %rd24, %rd_wstep1; cp.async.cg.shared.global [%rd21 + 2048], [%rd20], 16;
    add.u64 %rd20, %rd24, %rd_wstep2; cp.async.cg.shared.global [%rd21 + 4096], [%rd20], 16;
    add.u64 %rd20, %rd24, %rd_wstep3; cp.async.cg.shared.global [%rd21 + 6144], [%rd20], 16;
    @%px0 add.u64 %rd20, %rd_x0, %rd_kbb; @%px0 cp.async.cg.shared.global [%rd22], [%rd20], 16;
    cp.async.commit_group;
L_R35GS8_WAIT:
    mov.u64 %rd15, s_ws; cvt.u64.u32 %rd14, %r20; shl.b64 %rd14, %rd14, 2; add.u64 %rd15, %rd15, %rd14;
    ld.shared.f32 %fws, [%rd15];
    wgmma.wait_group.sync.aligned 0;
    // Accumulate sb=0, 1, 2, 3 in exact sequential order (0-ULP vs b32_4s)
    ld.shared.f32 %fx0, [%rd_xsr +   0]; ld.shared.f32 %fx1, [%rd_xsr +   4];
    mul.rn.f32 %fx0, %fx0, %fws; mul.rn.f32 %fx1, %fx1, %fws;
    fma.rn.f32 %fa0, %ft0,  %fx0, %fa0; fma.rn.f32 %fa1, %ft1,  %fx1, %fa1;
    fma.rn.f32 %fa2, %ft2,  %fx0, %fa2; fma.rn.f32 %fa3, %ft3,  %fx1, %fa3;
    ld.shared.f32 %fx0, [%rd_xsr +  32]; ld.shared.f32 %fx1, [%rd_xsr +  36];
    mul.rn.f32 %fx0, %fx0, %fws; mul.rn.f32 %fx1, %fx1, %fws;
    fma.rn.f32 %fa0, %ft4,  %fx0, %fa0; fma.rn.f32 %fa1, %ft5,  %fx1, %fa1;
    fma.rn.f32 %fa2, %ft6,  %fx0, %fa2; fma.rn.f32 %fa3, %ft7,  %fx1, %fa3;
    ld.shared.f32 %fx0, [%rd_xsr +  64]; ld.shared.f32 %fx1, [%rd_xsr +  68];
    mul.rn.f32 %fx0, %fx0, %fws; mul.rn.f32 %fx1, %fx1, %fws;
    fma.rn.f32 %fa0, %ft8,  %fx0, %fa0; fma.rn.f32 %fa1, %ft9,  %fx1, %fa1;
    fma.rn.f32 %fa2, %ft10, %fx0, %fa2; fma.rn.f32 %fa3, %ft11, %fx1, %fa3;
    ld.shared.f32 %fx0, [%rd_xsr +  96]; ld.shared.f32 %fx1, [%rd_xsr + 100];
    mul.rn.f32 %fx0, %fx0, %fws; mul.rn.f32 %fx1, %fx1, %fws;
    fma.rn.f32 %fa0, %ft12, %fx0, %fa0; fma.rn.f32 %fa1, %ft13, %fx1, %fa1;
    fma.rn.f32 %fa2, %ft14, %fx0, %fa2; fma.rn.f32 %fa3, %ft15, %fx1, %fa3;
    add.u32 %r20, %r20, 1;
    shr.u32 %r40, %r15, 1;
    setp.eq.u32 %p13, %r20, %r40;
    add.u32 %r40, %r36, 8;
    setp.ge.u32 %p14, %r40, %r33;
    and.pred %p13, %p13, %p14;
    @%p13 griddepcontrol.launch_dependents;
    setp.lt.u32 %p2, %r20, %r15;
    @%p2 bra L_R35GS8_KB;
    bar.sync 0;
    mov.u64 %rd19, s_dyn;
    sub.u32 %r29, %r9, %r5; shl.b32 %r29, %r29, 2;
    mov.u32 %r25, %r14;
    add.u32 %r26, %r25, 1;
    setp.lt.u32 %p4, %r25, %r37;
    @!%p4 bra L_R35GS8_TR_SYNC;
    shl.b32 %r27, %r25, 8; add.u32 %r27, %r27, %r29;
    cvt.u64.u32 %rd15, %r27; add.u64 %rd15, %rd19, %rd15;
    st.shared.f32 [%rd15 +   0], %fa0;
    st.shared.f32 [%rd15 +  32], %fa2;
    setp.lt.u32 %p5, %r26, %r37;
    @!%p5 bra L_R35GS8_TR_SYNC;
    st.shared.f32 [%rd15 + 256], %fa1;
    st.shared.f32 [%rd15 + 288], %fa3;
L_R35GS8_TR_SYNC:
    bar.sync 0;
    add.u32 %r40, %r36, 8;
    setp.ge.u32 %p13, %r40, %r33;
    shr.u32 %r25, %r0, 4;
    and.b32 %r26, %r0, 15;
    shl.b32 %r28, %r26, 2; add.u32 %r28, %r5, %r28;
    setp.ge.u32 %p4, %r25, %r37;
    @%p4 bra L_R35GS8_ST_DONE;
    cvt.u64.u32 %rd14, %r25; shl.b64 %rd14, %rd14, 2;
    add.u64 %rd16, %rd_stok, %rd14; ld.shared.u32 %r27, [%rd16];
    shl.b32 %r29, %r25, 8; shl.b32 %r30, %r26, 4; add.u32 %r29, %r29, %r30;
    cvt.u64.u32 %rd18, %r29; add.u64 %rd18, %rd19, %rd18;
    ld.shared.v4.f32 {%fx0, %fx1, %fx2, %fx3}, [%rd18];
    mul.wide.u32 %rd15, %r27, %r11; cvt.u64.u32 %rd16, %r28; add.u64 %rd15, %rd15, %rd16;
    shl.b64 %rd15, %rd15, 2; add.u64 %rd15, %rd5, %rd15;
    st.global.v4.f32 [%rd15], {%fx0, %fx1, %fx2, %fx3};
L_R35GS8_ST_DONE:
    mov.u32 %r36, %r40;
    @%p13 bra L_R35GS8_EXIT;
    bar.sync 0;
    bra L_R35GS8_TB;
L_R35GS8_EARLY:
    griddepcontrol.launch_dependents;
L_R35GS8_EXIT:
    ret;
}

// ============================================================================
// 6. q4_wgmma_fp8_moe_down_b32_n128_m8_pdl (64 KiB W_down preload before PDL wait)
//    0-ULP bit-identical to q4_wgmma_fp8_moe_down_b32_n128_m8.
// ============================================================================
.visible .entry q4_wgmma_fp8_moe_down_b32_n128_m8_pdl(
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
    .param .u64 p_up_f32,
    .param .u64 p_sk_bytes
)
{
    .shared .align 16 .f32 s_tr[1024];
    .shared .align 16 .f32 s_xs[128];
    .shared .align 16 .u32 s_tok[8];
    .shared .align 16 .f32 s_wt[8];
    .reg .pred %p<16>, %px0;
    .reg .u32  %r<46>;
    .reg .u64  %rd<28>, %rd_wstep<4>, %rd_dw0, %rd_dw1, %rd_ds, %rd_pb, %rd_wb;
    .reg .u64  %rd_sw0, %rd_sw1, %rd_sx0, %rd_sxb, %rd_sxs0, %rd_stok, %rd_swt, %rd_str;
    .reg .u64  %rd_da0, %rd_da1, %rd_db0, %rd_da, %rd_da_hi, %rd_db, %rd_ta, %rd_tb;
    .reg .u64  %rd_x0, %rd_xsp, %rd_xsr, %rd_up, %rd_skb;
    .reg .b16  %he<2>;
    .reg .b32  %pk0;
    .reg .f32  %fa<4>, %fb<4>, %ft<16>, %fu<16>, %fx<4>, %fw<4>, %fg<4>, %fp<4>, %fm<4>, %fws;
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
    ld.param.u64 %rd_up, [p_up_f32];
    ld.param.u64 %rd_skb, [p_sk_bytes];
    mov.u32 %r30, %ctaid.y;
    add.u32 %r31, %r30, 256;
    cvt.u64.u32 %rd7, %r31; shl.b64 %rd7, %rd7, 2; add.u64 %rd7, %rd4, %rd7;
    ld.global.u32 %r32, [%rd7];
    setp.ge.u32 %p0, %r32, 256;
    @%p0 bra L_R35DN128_EARLY;
    cvt.u64.u32 %rd7, %r32; shl.b64 %rd7, %rd7, 2; add.u64 %rd7, %rd4, %rd7;
    ld.global.u32 %r33, [%rd7];
    setp.eq.u32 %p0, %r33, 0;
    @%p0 bra L_R35DN128_EARLY;
    mov.u32 %r0, %tid.x;
    shr.u32 %r1, %r0, 5;
    and.b32 %r2, %r0, 31;
    shr.u32 %r3, %r2, 2;
    and.b32 %r4, %r2, 3;
    mov.u32 %r5, %ctaid.x; shl.b32 %r5, %r5, 7;
    shl.b32 %r9, %r1, 4; add.u32 %r9, %r9, %r3;
    shl.b32 %r14, %r4, 1;
    cvt.u64.u32 %rd7, %r32; mul.lo.u64 %rd7, %rd7, %rd6; add.u64 %rd7, %rd2, %rd7;
    ld.param.u32 %r34, [p_off_dw]; cvt.u64.u32 %rd8, %r34; add.u64 %rd_dw0, %rd7, %rd8;
    ld.param.u32 %r34, [p_off_ds]; cvt.u64.u32 %rd8, %r34; add.u64 %rd_ds, %rd7, %rd8;
    and.b32 %r16, %r0, 7;
    shr.u32 %r6, %r0, 3;
    and.b32 %r17, %r6, 7; xor.b32 %r17, %r16, %r17;
    shl.b32 %r18, %r6, 7; shl.b32 %r17, %r17, 4; add.u32 %r18, %r18, %r17;
    shl.b32 %r17, %r16, 4; cvt.u64.u32 %rd9, %r17;
    add.u32 %r19, %r5, %r6;
    mul.wide.u32 %rd8, %r19, %r11; add.u64 %rd8, %rd8, %rd9; add.u64 %rd_dw0, %rd_dw0, %rd8;
    cvt.u64.u32 %rd_wstep1, %r11; shl.b64 %rd_wstep1, %rd_wstep1, 4;
    shl.b64 %rd_wstep2, %rd_wstep1, 1;
    add.u64 %rd_wstep3, %rd_wstep2, %rd_wstep1;
    shl.b64 %rd8, %rd_wstep1, 2;
    add.u64 %rd_dw1, %rd_dw0, %rd8;
    shr.u32 %r15, %r11, 7;              // bk = 4
    shl.b32 %r43, %r15, 2;              // b32 scales/tok = 16
    mov.u32 %r34, %ctaid.x;
    mul.wide.u32 %rd8, %r34, %r15; shl.b64 %rd8, %rd8, 2; add.u64 %rd_ds, %rd_ds, %rd8;
    ld.global.nc.v4.f32 {%fw0, %fw1, %fw2, %fw3}, [%rd_ds];
    ld.param.u64 %rd19, [p_wts];
    mul.wide.u32 %rd8, %r32, %r12; shl.b64 %rd8, %rd8, 2;
    add.u64 %rd_pb, %rd3, %rd8;
    add.u64 %rd_wb, %rd19, %rd8;
    mov.u64 %rd8, s_dyn; cvt.u64.u32 %rd10, %r18;
    add.u64 %rd_sw0, %rd8, %rd10;
    add.u64 %rd_sw1, %rd_sw0, 32768;
    add.u64 %rd_sxb, %rd8, 65536;
    add.u64 %rd_sx0, %rd_sw0, 65536;
    and.b64 %rd_da0, %rd8, 0x3FFFF; shr.b64 %rd_da0, %rd_da0, 4; or.b64 %rd_da0, %rd_da0, 0x4000004000010000;
    add.u64 %rd_da1, %rd_da0, 2048;
    add.u64 %rd_db0, %rd_da0, 4096;
    mov.u64 %rd_sxs0, s_xs;
    mov.u64 %rd_stok, s_tok;
    mov.u64 %rd_swt, s_wt;
    mov.u64 %rd_str, s_tr;
    // Stream ALL 64 KiB of W_down (tile0 + tile1, kb=0..3) ONCE per expert CTA
    cp.async.cg.shared.global [%rd_sw0 +    0], [%rd_dw0], 16;
    add.u64 %rd20, %rd_dw0, %rd_wstep1; cp.async.cg.shared.global [%rd_sw0 + 2048], [%rd20], 16;
    add.u64 %rd20, %rd_dw0, %rd_wstep2; cp.async.cg.shared.global [%rd_sw0 + 4096], [%rd20], 16;
    add.u64 %rd20, %rd_dw0, %rd_wstep3; cp.async.cg.shared.global [%rd_sw0 + 6144], [%rd20], 16;
    cp.async.cg.shared.global [%rd_sw1 +    0], [%rd_dw1], 16;
    add.u64 %rd20, %rd_dw1, %rd_wstep1; cp.async.cg.shared.global [%rd_sw1 + 2048], [%rd20], 16;
    add.u64 %rd20, %rd_dw1, %rd_wstep2; cp.async.cg.shared.global [%rd_sw1 + 4096], [%rd20], 16;
    add.u64 %rd20, %rd_dw1, %rd_wstep3; cp.async.cg.shared.global [%rd_sw1 + 6144], [%rd20], 16;
    add.u64 %rd21, %rd_sw0, 8192; add.u64 %rd24, %rd_dw0, 128;
    cp.async.cg.shared.global [%rd21 +    0], [%rd24], 16;
    add.u64 %rd20, %rd24, %rd_wstep1; cp.async.cg.shared.global [%rd21 + 2048], [%rd20], 16;
    add.u64 %rd20, %rd24, %rd_wstep2; cp.async.cg.shared.global [%rd21 + 4096], [%rd20], 16;
    add.u64 %rd20, %rd24, %rd_wstep3; cp.async.cg.shared.global [%rd21 + 6144], [%rd20], 16;
    add.u64 %rd21, %rd_sw1, 8192; add.u64 %rd24, %rd_dw1, 128;
    cp.async.cg.shared.global [%rd21 +    0], [%rd24], 16;
    add.u64 %rd20, %rd24, %rd_wstep1; cp.async.cg.shared.global [%rd21 + 2048], [%rd20], 16;
    add.u64 %rd20, %rd24, %rd_wstep2; cp.async.cg.shared.global [%rd21 + 4096], [%rd20], 16;
    add.u64 %rd20, %rd24, %rd_wstep3; cp.async.cg.shared.global [%rd21 + 6144], [%rd20], 16;
    add.u64 %rd21, %rd_sw0, 16384; add.u64 %rd24, %rd_dw0, 256;
    cp.async.cg.shared.global [%rd21 +    0], [%rd24], 16;
    add.u64 %rd20, %rd24, %rd_wstep1; cp.async.cg.shared.global [%rd21 + 2048], [%rd20], 16;
    add.u64 %rd20, %rd24, %rd_wstep2; cp.async.cg.shared.global [%rd21 + 4096], [%rd20], 16;
    add.u64 %rd20, %rd24, %rd_wstep3; cp.async.cg.shared.global [%rd21 + 6144], [%rd20], 16;
    add.u64 %rd21, %rd_sw1, 16384; add.u64 %rd24, %rd_dw1, 256;
    cp.async.cg.shared.global [%rd21 +    0], [%rd24], 16;
    add.u64 %rd20, %rd24, %rd_wstep1; cp.async.cg.shared.global [%rd21 + 2048], [%rd20], 16;
    add.u64 %rd20, %rd24, %rd_wstep2; cp.async.cg.shared.global [%rd21 + 4096], [%rd20], 16;
    add.u64 %rd20, %rd24, %rd_wstep3; cp.async.cg.shared.global [%rd21 + 6144], [%rd20], 16;
    add.u64 %rd21, %rd_sw0, 24576; add.u64 %rd24, %rd_dw0, 384;
    cp.async.cg.shared.global [%rd21 +    0], [%rd24], 16;
    add.u64 %rd20, %rd24, %rd_wstep1; cp.async.cg.shared.global [%rd21 + 2048], [%rd20], 16;
    add.u64 %rd20, %rd24, %rd_wstep2; cp.async.cg.shared.global [%rd21 + 4096], [%rd20], 16;
    add.u64 %rd20, %rd24, %rd_wstep3; cp.async.cg.shared.global [%rd21 + 6144], [%rd20], 16;
    add.u64 %rd21, %rd_sw1, 24576; add.u64 %rd24, %rd_dw1, 384;
    cp.async.cg.shared.global [%rd21 +    0], [%rd24], 16;
    add.u64 %rd20, %rd24, %rd_wstep1; cp.async.cg.shared.global [%rd21 + 2048], [%rd20], 16;
    add.u64 %rd20, %rd24, %rd_wstep2; cp.async.cg.shared.global [%rd21 + 4096], [%rd20], 16;
    add.u64 %rd20, %rd24, %rd_wstep3; cp.async.cg.shared.global [%rd21 + 6144], [%rd20], 16;
    cp.async.commit_group;
    mov.u32 %r36, 0;
L_R35DN128_TB:
    sub.u32 %r37, %r33, %r36; min.u32 %r37, %r37, 8;
    sub.u32 %r38, %r37, 1;
    setp.lt.u32 %p1, %r0, 8;
    @!%p1 bra L_R35DN128_PT_DONE;
    min.u32 %r25, %r0, %r38; add.u32 %r25, %r36, %r25;
    cvt.u64.u32 %rd14, %r25; shl.b64 %rd14, %rd14, 2;
    add.u64 %rd15, %rd_pb, %rd14; ld.global.u32 %r26, [%rd15];
    add.u64 %rd16, %rd_wb, %rd14; ld.global.f32 %fx0, [%rd16];
    cvt.u64.u32 %rd14, %r0; shl.b64 %rd14, %rd14, 2;
    add.u64 %rd15, %rd_stok, %rd14; st.shared.u32 [%rd15], %r26;
    add.u64 %rd16, %rd_swt,  %rd14; st.shared.f32 [%rd16], %fx0;
L_R35DN128_PT_DONE:
    bar.sync 0;
    setp.eq.u32 %p13, %r36, 0;
    @%p13 griddepcontrol.wait;
    setp.ne.u64 %p13, %rd_up, 0;
    @%p13 bra L_R35DN128_FUSED;
    // Pre-quantized X path (<= 8 tokens, 16 b32 scales/tok -> 32 threads x v4.f32)
    setp.lt.u32 %px0, %r6, %r37;
    mov.u64 %rd_x0, %rd0;
    @!%px0 bra L_R35DN128_X0_DONE;
    cvt.u64.u32 %rd14, %r6; shl.b64 %rd14, %rd14, 2; add.u64 %rd14, %rd_stok, %rd14;
    ld.shared.u32 %r21, [%rd14];
    mul.wide.u32 %rd_x0, %r21, %r11; add.u64 %rd_x0, %rd_x0, %rd9; add.u64 %rd_x0, %rd0, %rd_x0;
L_R35DN128_X0_DONE:
    shr.u32 %r44, %r0, 2;               // tok in 0..31 (valid < r37 <= 8)
    and.b32 %r45, %r0, 3;               // kb in 0..3
    setp.lt.u32 %p11, %r44, %r37;
    mov.u64 %rd_xsp, %rd1;
    @!%p11 bra L_R35DN128_XSP_DONE;
    cvt.u64.u32 %rd14, %r44; shl.b64 %rd14, %rd14, 2; add.u64 %rd14, %rd_stok, %rd14;
    ld.shared.u32 %r21, [%rd14];
    mul.wide.u32 %rd_xsp, %r21, %r43;
    shl.b32 %r21, %r45, 2; cvt.u64.u32 %rd14, %r21; add.u64 %rd_xsp, %rd_xsp, %rd14;
    shl.b64 %rd_xsp, %rd_xsp, 2; add.u64 %rd_xsp, %rd1, %rd_xsp;
L_R35DN128_XSP_DONE:
    @%p11 ld.global.v4.f32 {%fx0, %fx1, %fx2, %fx3}, [%rd_xsp];
    @%px0 cp.async.cg.shared.global [%rd_sx0 +    0], [%rd_x0], 16;
    @%px0 add.u64 %rd20, %rd_x0, 128; @%px0 cp.async.cg.shared.global [%rd_sx0 + 1024], [%rd20], 16;
    @%px0 add.u64 %rd20, %rd_x0, 256; @%px0 cp.async.cg.shared.global [%rd_sx0 + 2048], [%rd20], 16;
    @%px0 add.u64 %rd20, %rd_x0, 384; @%px0 cp.async.cg.shared.global [%rd_sx0 + 3072], [%rd20], 16;
    cp.async.commit_group;
    shl.b32 %r21, %r45, 7; shl.b32 %r22, %r44, 2; add.u32 %r21, %r21, %r22;
    cvt.u64.u32 %rd10, %r21; add.u64 %rd10, %rd_sxs0, %rd10;
    @%p11 st.shared.f32 [%rd10 +  0], %fx0;
    @%p11 st.shared.f32 [%rd10 + 32], %fx1;
    @%p11 st.shared.f32 [%rd10 + 64], %fx2;
    @%p11 st.shared.f32 [%rd10 + 96], %fx3;
    cp.async.wait_group 0;
    bra L_R35DN128_READY;
L_R35DN128_FUSED:
    // Fused exact SwiGLU + block-32 FP8 quant into 128B-swizzled s_x[4 KiB] & s_xs[128]
    // Completely overlapped with the 64 KiB W_down HBM transfer on iteration 0!
    shl.b32 %r21, %r1, 7;
    shl.b32 %r22, %r2, 2;
    add.u32 %r23, %r21, %r22;           // col_f32 = kb*128 + lane*4
    shr.u32 %r24, %r2, 2;               // c16 = lane >> 2 in 0..7
    and.b32 %r25, %r2, 3; shl.b32 %r25, %r25, 2;
    shl.b32 %r26, %r1, 10;              // kb * 1024 B in s_x
    shl.b32 %r27, %r1, 5;               // kb * 32 floats in s_xs
    shr.u32 %r44, %r2, 3; shl.b32 %r44, %r44, 3; // sb * 8 floats
    add.u32 %r27, %r27, %r44;           // (kb*4 + sb) * 8 floats
    and.b32 %r45, %r2, 7;
    setp.eq.u32 %p14, %r45, 0;          // lanes 0, 8, 16, 24 write b32 scales
    mov.u32 %r20, 0;
L_R35DN128_FT:
    setp.ge.u32 %p12, %r20, %r37;
    @%p12 bra L_R35DN128_FT_DONE;
    cvt.u64.u32 %rd14, %r20; shl.b64 %rd14, %rd14, 2; add.u64 %rd15, %rd_stok, %rd14;
    ld.shared.u32 %r28, [%rd15];
    mul.wide.u32 %rd14, %r28, %r11; cvt.u64.u32 %rd15, %r23; add.u64 %rd14, %rd14, %rd15; shl.b64 %rd14, %rd14, 2;
    add.u64 %rd15, %rd0, %rd14;
    add.u64 %rd16, %rd_up, %rd14;
    ld.global.v4.f32 {%fg0, %fg1, %fg2, %fg3}, [%rd15];
    ld.global.v4.f32 {%fp0, %fp1, %fp2, %fp3}, [%rd16];
    setp.eq.u64 %p12, %rd_skb, 0;
    @%p12 bra L_R35DN128_SK1;
    add.u64 %rd15, %rd15, %rd_skb;
    add.u64 %rd16, %rd16, %rd_skb;
    ld.global.v4.f32 {%fm0, %fm1, %fm2, %fm3}, [%rd15];
    add.rn.f32 %fg0, %fg0, %fm0; add.rn.f32 %fg1, %fg1, %fm1; add.rn.f32 %fg2, %fg2, %fm2; add.rn.f32 %fg3, %fg3, %fm3;
    ld.global.v4.f32 {%fm0, %fm1, %fm2, %fm3}, [%rd16];
    add.rn.f32 %fp0, %fp0, %fm0; add.rn.f32 %fp1, %fp1, %fm1; add.rn.f32 %fp2, %fp2, %fm2; add.rn.f32 %fp3, %fp3, %fm3;
L_R35DN128_SK1:
    mul.rn.f32 %fm3, %fg0, 0fBFB8AA3B; ex2.approx.f32 %fm3, %fm3; add.rn.f32 %fm3, %fm3, 1.0; rcp.approx.f32 %fm3, %fm3; mul.rn.f32 %fg0, %fg0, %fm3; mul.rn.f32 %fg0, %fg0, %fp0;
    mul.rn.f32 %fm3, %fg1, 0fBFB8AA3B; ex2.approx.f32 %fm3, %fm3; add.rn.f32 %fm3, %fm3, 1.0; rcp.approx.f32 %fm3, %fm3; mul.rn.f32 %fg1, %fg1, %fm3; mul.rn.f32 %fg1, %fg1, %fp1;
    mul.rn.f32 %fm3, %fg2, 0fBFB8AA3B; ex2.approx.f32 %fm3, %fm3; add.rn.f32 %fm3, %fm3, 1.0; rcp.approx.f32 %fm3, %fm3; mul.rn.f32 %fg2, %fg2, %fm3; mul.rn.f32 %fg2, %fg2, %fp2;
    mul.rn.f32 %fm3, %fg3, 0fBFB8AA3B; ex2.approx.f32 %fm3, %fm3; add.rn.f32 %fm3, %fm3, 1.0; rcp.approx.f32 %fm3, %fm3; mul.rn.f32 %fg3, %fg3, %fm3; mul.rn.f32 %fg3, %fg3, %fp3;
    abs.f32 %fm0, %fg0; abs.f32 %fm1, %fg1; max.f32 %fm0, %fm0, %fm1;
    abs.f32 %fm1, %fg2; abs.f32 %fm2, %fg3; max.f32 %fm1, %fm1, %fm2;
    max.f32 %fm0, %fm0, %fm1;
    // 8-lane (32-element) b32 butterfly reduction
    shfl.sync.bfly.b32 %fm1, %fm0, 4, 0x1f, 0xffffffff; max.f32 %fm0, %fm0, %fm1;
    shfl.sync.bfly.b32 %fm1, %fm0, 2, 0x1f, 0xffffffff; max.f32 %fm0, %fm0, %fm1;
    shfl.sync.bfly.b32 %fm1, %fm0, 1, 0x1f, 0xffffffff; max.f32 %fm0, %fm0, %fm1;
    mul.rn.f32 %fm1, %fm0, 0f3B124925;
    setp.gt.f32 %p15, %fm0, 0f00000000;
    div.rn.f32 %fm2, 0f43E00000, %fm0;
    selp.f32 %fm2, %fm2, 0.0, %p15;
    mul.rn.f32 %fg0, %fg0, %fm2; mul.rn.f32 %fg1, %fg1, %fm2;
    mul.rn.f32 %fg2, %fg2, %fm2; mul.rn.f32 %fg3, %fg3, %fm2;
    cvt.rn.satfinite.e4m3x2.f32 %he0, %fg1, %fg0;
    cvt.rn.satfinite.e4m3x2.f32 %he1, %fg3, %fg2;
    mov.b32 %pk0, {%he0, %he1};
    and.b32 %r29, %r20, 7; xor.b32 %r29, %r24, %r29; shl.b32 %r29, %r29, 4; add.u32 %r29, %r29, %r25;
    shl.b32 %r39, %r20, 7; add.u32 %r29, %r29, %r39; add.u32 %r29, %r29, %r26;
    cvt.u64.u32 %rd14, %r29; add.u64 %rd14, %rd_sxb, %rd14;
    st.shared.b32 [%rd14], %pk0;
    add.u32 %r29, %r27, %r20; cvt.u64.u32 %rd14, %r29; shl.b64 %rd14, %rd14, 2; add.u64 %rd14, %rd_sxs0, %rd14;
    @%p14 st.shared.f32 [%rd14], %fm1;
    add.u32 %r20, %r20, 1;
    bra L_R35DN128_FT;
L_R35DN128_FT_DONE:
    setp.eq.u32 %p12, %r36, 0;
    @%p12 cp.async.wait_group 0;
L_R35DN128_READY:
    bar.sync 0;
    fence.proxy.async.shared::cta;
    mov.f32 %fa0, 0.0; mov.f32 %fa1, 0.0; mov.f32 %fa2, 0.0; mov.f32 %fa3, 0.0;
    mov.f32 %fb0, 0.0; mov.f32 %fb1, 0.0; mov.f32 %fb2, 0.0; mov.f32 %fb3, 0.0;
    mov.u32 %r20, 0;
L_R35DN128_KB:
    cvt.u64.u32 %rd14, %r20;
    shl.b64 %rd15, %rd14, 9;
    add.u64 %rd_da, %rd_da0, %rd15;
    add.u64 %rd_da_hi, %rd_da1, %rd15;
    shl.b64 %rd15, %rd14, 6;
    add.u64 %rd_db, %rd_db0, %rd15;
    shl.b64 %rd15, %rd14, 7;            // kb * 32 * 4 B = kb * 128 B in s_xs
    add.u64 %rd_xsr, %rd_sxs0, %rd15;
    cvt.u64.u32 %rd14, %r14; shl.b64 %rd14, %rd14, 2; add.u64 %rd_xsr, %rd_xsr, %rd14;
    setp.eq.u32 %p7, %r20, 0; selp.f32 %fws, %fw0, %fw1, %p7;
    setp.eq.u32 %p7, %r20, 2; selp.f32 %fws, %fw2, %fws, %p7;
    setp.eq.u32 %p7, %r20, 3; selp.f32 %fws, %fw3, %fws, %p7;
    // Issue ALL 8 m64n8k32 sub-blocks (Tile 0 -> %ft0..15, Tile 1 -> %fu0..15) in 1 group!
    wgmma.fence.sync.aligned;
    wgmma.mma_async.sync.aligned.m64n8k32.f32.e4m3.e4m3 {%ft0,%ft1,%ft2,%ft3},     %rd_da, %rd_db, 0, 1, 1;
    add.u64 %rd_ta, %rd_da, 2; add.u64 %rd_tb, %rd_db, 2;
    wgmma.mma_async.sync.aligned.m64n8k32.f32.e4m3.e4m3 {%ft4,%ft5,%ft6,%ft7},     %rd_ta, %rd_tb, 0, 1, 1;
    add.u64 %rd_ta, %rd_da, 4; add.u64 %rd_tb, %rd_db, 4;
    wgmma.mma_async.sync.aligned.m64n8k32.f32.e4m3.e4m3 {%ft8,%ft9,%ft10,%ft11},   %rd_ta, %rd_tb, 0, 1, 1;
    add.u64 %rd_ta, %rd_da, 6; add.u64 %rd_tb, %rd_db, 6;
    wgmma.mma_async.sync.aligned.m64n8k32.f32.e4m3.e4m3 {%ft12,%ft13,%ft14,%ft15}, %rd_ta, %rd_tb, 0, 1, 1;
    wgmma.mma_async.sync.aligned.m64n8k32.f32.e4m3.e4m3 {%fu0,%fu1,%fu2,%fu3},     %rd_da_hi, %rd_db, 0, 1, 1;
    add.u64 %rd_ta, %rd_da_hi, 2; add.u64 %rd_tb, %rd_db, 2;
    wgmma.mma_async.sync.aligned.m64n8k32.f32.e4m3.e4m3 {%fu4,%fu5,%fu6,%fu7},     %rd_ta, %rd_tb, 0, 1, 1;
    add.u64 %rd_ta, %rd_da_hi, 4; add.u64 %rd_tb, %rd_db, 4;
    wgmma.mma_async.sync.aligned.m64n8k32.f32.e4m3.e4m3 {%fu8,%fu9,%fu10,%fu11},   %rd_ta, %rd_tb, 0, 1, 1;
    add.u64 %rd_ta, %rd_da_hi, 6; add.u64 %rd_tb, %rd_db, 6;
    wgmma.mma_async.sync.aligned.m64n8k32.f32.e4m3.e4m3 {%fu12,%fu13,%fu14,%fu15}, %rd_ta, %rd_tb, 0, 1, 1;
    wgmma.commit_group.sync.aligned;
    wgmma.wait_group.sync.aligned 0;
    // Accumulate sb=0, 1, 2, 3 in exact order for Tile 0 (%fa) and Tile 1 (%fb)
    ld.shared.f32 %fx0, [%rd_xsr +   0]; ld.shared.f32 %fx1, [%rd_xsr +   4];
    mul.rn.f32 %fx0, %fx0, %fws; mul.rn.f32 %fx1, %fx1, %fws;
    fma.rn.f32 %fa0, %ft0,  %fx0, %fa0; fma.rn.f32 %fa1, %ft1,  %fx1, %fa1;
    fma.rn.f32 %fa2, %ft2,  %fx0, %fa2; fma.rn.f32 %fa3, %ft3,  %fx1, %fa3;
    fma.rn.f32 %fb0, %fu0,  %fx0, %fb0; fma.rn.f32 %fb1, %fu1,  %fx1, %fb1;
    fma.rn.f32 %fb2, %fu2,  %fx0, %fb2; fma.rn.f32 %fb3, %fu3,  %fx1, %fb3;
    ld.shared.f32 %fx0, [%rd_xsr +  32]; ld.shared.f32 %fx1, [%rd_xsr +  36];
    mul.rn.f32 %fx0, %fx0, %fws; mul.rn.f32 %fx1, %fx1, %fws;
    fma.rn.f32 %fa0, %ft4,  %fx0, %fa0; fma.rn.f32 %fa1, %ft5,  %fx1, %fa1;
    fma.rn.f32 %fa2, %ft6,  %fx0, %fa2; fma.rn.f32 %fa3, %ft7,  %fx1, %fa3;
    fma.rn.f32 %fb0, %fu4,  %fx0, %fb0; fma.rn.f32 %fb1, %fu5,  %fx1, %fb1;
    fma.rn.f32 %fb2, %fu6,  %fx0, %fb2; fma.rn.f32 %fb3, %fu7,  %fx1, %fb3;
    ld.shared.f32 %fx0, [%rd_xsr +  64]; ld.shared.f32 %fx1, [%rd_xsr +  68];
    mul.rn.f32 %fx0, %fx0, %fws; mul.rn.f32 %fx1, %fx1, %fws;
    fma.rn.f32 %fa0, %ft8,  %fx0, %fa0; fma.rn.f32 %fa1, %ft9,  %fx1, %fa1;
    fma.rn.f32 %fa2, %ft10, %fx0, %fa2; fma.rn.f32 %fa3, %ft11, %fx1, %fa3;
    fma.rn.f32 %fb0, %fu8,  %fx0, %fb0; fma.rn.f32 %fb1, %fu9,  %fx1, %fb1;
    fma.rn.f32 %fb2, %fu10, %fx0, %fb2; fma.rn.f32 %fb3, %fu11, %fx1, %fb3;
    ld.shared.f32 %fx0, [%rd_xsr +  96]; ld.shared.f32 %fx1, [%rd_xsr + 100];
    mul.rn.f32 %fx0, %fx0, %fws; mul.rn.f32 %fx1, %fx1, %fws;
    fma.rn.f32 %fa0, %ft12, %fx0, %fa0; fma.rn.f32 %fa1, %ft13, %fx1, %fa1;
    fma.rn.f32 %fa2, %ft14, %fx0, %fa2; fma.rn.f32 %fa3, %ft15, %fx1, %fa3;
    fma.rn.f32 %fb0, %fu12, %fx0, %fb0; fma.rn.f32 %fb1, %fu13, %fx1, %fb1;
    fma.rn.f32 %fb2, %fu14, %fx0, %fb2; fma.rn.f32 %fb3, %fu15, %fx1, %fb3;
    add.u32 %r20, %r20, 1;
    setp.lt.u32 %p2, %r20, 4;
    @%p2 bra L_R35DN128_KB;
    shl.b32 %r29, %r9, 2;
    mov.u32 %r25, %r14;
    add.u32 %r26, %r25, 1;
    setp.lt.u32 %p4, %r25, %r37;
    @!%p4 bra L_R35DN128_TR_SYNC;
    shl.b32 %r27, %r25, 9; add.u32 %r27, %r27, %r29;
    cvt.u64.u32 %rd15, %r27; add.u64 %rd15, %rd_str, %rd15;
    st.shared.f32 [%rd15 +   0], %fa0;
    st.shared.f32 [%rd15 +  32], %fa2;
    st.shared.f32 [%rd15 + 256], %fb0;
    st.shared.f32 [%rd15 + 288], %fb2;
    setp.lt.u32 %p5, %r26, %r37;
    @!%p5 bra L_R35DN128_TR_SYNC;
    st.shared.f32 [%rd15 + 512], %fa1;
    st.shared.f32 [%rd15 + 544], %fa3;
    st.shared.f32 [%rd15 + 768], %fb1;
    st.shared.f32 [%rd15 + 800], %fb3;
L_R35DN128_TR_SYNC:
    bar.sync 0;
    add.u32 %r40, %r36, 8;
    setp.ge.u32 %p13, %r40, %r33;
    @%p13 griddepcontrol.launch_dependents;
    shl.b32 %r28, %r2, 2; add.u32 %r28, %r5, %r28;
    mov.u32 %r25, %r1;
    setp.ge.u32 %p4, %r25, %r37;
    @%p4 bra L_R35DN128_P1;
    cvt.u64.u32 %rd14, %r25; shl.b64 %rd14, %rd14, 2;
    add.u64 %rd16, %rd_stok, %rd14; ld.shared.u32 %r27, [%rd16];
    add.u64 %rd17, %rd_swt,  %rd14; ld.shared.f32 %fws, [%rd17];
    shl.b32 %r29, %r25, 9; shl.b32 %r30, %r2, 4; add.u32 %r29, %r29, %r30;
    cvt.u64.u32 %rd18, %r29; add.u64 %rd18, %rd_str, %rd18;
    ld.shared.v4.f32 {%fx0, %fx1, %fx2, %fx3}, [%rd18];
    mul.rn.f32 %fx0, %fx0, %fws; mul.rn.f32 %fx1, %fx1, %fws;
    mul.rn.f32 %fx2, %fx2, %fws; mul.rn.f32 %fx3, %fx3, %fws;
    mul.wide.u32 %rd15, %r27, %r10; cvt.u64.u32 %rd16, %r28; add.u64 %rd15, %rd15, %rd16;
    shl.b64 %rd15, %rd15, 2; add.u64 %rd15, %rd5, %rd15;
    st.global.v4.f32 [%rd15], {%fx0, %fx1, %fx2, %fx3};
L_R35DN128_P1:
    add.u32 %r25, %r1, 4;
    setp.ge.u32 %p4, %r25, %r37;
    @%p4 bra L_R35DN128_ST_DONE;
    cvt.u64.u32 %rd14, %r25; shl.b64 %rd14, %rd14, 2;
    add.u64 %rd16, %rd_stok, %rd14; ld.shared.u32 %r27, [%rd16];
    add.u64 %rd17, %rd_swt,  %rd14; ld.shared.f32 %fws, [%rd17];
    shl.b32 %r29, %r25, 9; shl.b32 %r30, %r2, 4; add.u32 %r29, %r29, %r30;
    cvt.u64.u32 %rd18, %r29; add.u64 %rd18, %rd_str, %rd18;
    ld.shared.v4.f32 {%fx0, %fx1, %fx2, %fx3}, [%rd18];
    mul.rn.f32 %fx0, %fx0, %fws; mul.rn.f32 %fx1, %fx1, %fws;
    mul.rn.f32 %fx2, %fx2, %fws; mul.rn.f32 %fx3, %fx3, %fws;
    mul.wide.u32 %rd15, %r27, %r10; cvt.u64.u32 %rd16, %r28; add.u64 %rd15, %rd15, %rd16;
    shl.b64 %rd15, %rd15, 2; add.u64 %rd15, %rd5, %rd15;
    st.global.v4.f32 [%rd15], {%fx0, %fx1, %fx2, %fx3};
L_R35DN128_ST_DONE:
    mov.u32 %r36, %r40;
    @%p13 bra L_R35DN128_EXIT;
    bar.sync 0;
    bra L_R35DN128_TB;
L_R35DN128_EARLY:
    griddepcontrol.wait;
    griddepcontrol.launch_dependents;
L_R35DN128_EXIT:
    ret;
}
"#;
