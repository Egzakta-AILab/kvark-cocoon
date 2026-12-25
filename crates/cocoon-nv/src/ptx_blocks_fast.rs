//! Amendment 3 Section D (Factory Proof): Generalized Block-Library Fast PTX Kernels (`sm_80+`).
//!
//! Kept in its own PTX module so zero existing Qwen4 v3 evidence hashes are disturbed:
//!  1. `gdn_chunk64_wy_prep_gen_f32`       - Chunk-64 WY GDN prep for arbitrary (nk, nv), d=128
//!  2. `gdn_chunk64_wy_scan_gen_f32`       - Chunk-64 WY GDN scan for arbitrary nv, d=128
//!  3. `gqa_rel_sink_flash_prefill_tc_f32` - BF16 TC FlashAttention-2 prefill for Relative-Bias Sink GQA

pub const PTX_BLOCKS_FAST: &str = r#"
.version 8.0
.target sm_80
.address_size 64

// gdn_chunk64_wy_prep_gen_f32
// Chunk-64 (C=64, d=128) WY-form preparation v2. Static SMEM = 42.5 KiB!
// Grid: (32, n_chunks, 1), Block: (128, 1, 1).
// Scratch layout per cid = chunk_id*32 + v_head (stride = 73,728 B):
//   +0     : Q_hat[64, 128]   BF16 (16384 B)
//   +16384 : K_hat^T[128, 64] BF16 (16384 B, PRE-TRANSPOSED for 0% conflict scan!)
//   +32768 : W[64, 128]       BF16 (16384 B)
//   +49152 : U[64, 128]       BF16 (16384 B)
//   +65536 : M_intra[64, 64]  BF16 ( 8192 B)
// ============================================================================
.visible .entry gdn_chunk64_wy_prep_gen_f32(
    .param .u64 p_qkv,
    .param .u64 p_a,
    .param .u64 p_b,
    .param .u64 p_A_log_bf16,
    .param .u64 p_dt_bias_bf16,
    .param .u64 p_scratch,
    .param .u64 p_decay,
    .param .u32 p_M,
    .param .u32 p_n_chunks,
    .param .u32 p_nk,
    .param .u32 p_nv
)
{
    .shared .align 16 .b8  s_k[17408];
    .shared .align 16 .f32 s_T[4096];
    .shared .align 16 .b8  s_aux[9216];
    .shared .align 4  .f32 s_G[64];
    .shared .align 4  .f32 s_beta[64];

    .reg .pred %p<12>;
    .reg .u32 %r<56>;
    .reg .u64 %rd<40>;
    .reg .f32 %f<36>, %fa<16>;
    .reg .b32 %ma<4>, %mb<4>, %pk<4>;

    ld.param.u64 %rd0, [p_qkv];
    ld.param.u64 %rd1, [p_a];
    ld.param.u64 %rd2, [p_b];
    ld.param.u64 %rd3, [p_A_log_bf16];
    ld.param.u64 %rd4, [p_dt_bias_bf16];
    ld.param.u64 %rd5, [p_scratch];
    ld.param.u64 %rd6, [p_decay];
    ld.param.u32 %r0,  [p_M];
    ld.param.u32 %r1,  [p_n_chunks];
    ld.param.u32 %r48, [p_nk];
    ld.param.u32 %r49, [p_nv];
    div.u32 %r50, %r49, %r48;          // ratio = nv / nk
    shl.b32 %r52, %r48, 7;             // nk * 128
    shl.b32 %r53, %r48, 8;             // v_off = 2 * nk * 128
    shl.b32 %r54, %r49, 7;             // nv * 128
    add.u32 %r51, %r53, %r54;          // conv_dim = (2*nk + nv) * 128
    shl.b32 %r55, %r52, 2;             // k_byte_off = nk * 128 * 4
    cvt.u64.u32 %rd38, %r55;
    mov.u32 %r4, %ctaid.y;

    mov.u32 %r2, %ctaid.x;             // v_head 0..31
    div.u32 %r3, %r2, %r50;            // k_head = v_head / (nv / nk)
    mov.u32 %r5, %tid.x;               // 0..127
    shr.u32 %r6, %r5, 5;               // warp 0..3
    and.b32 %r7, %r5, 31;              // lane 0..31
    shr.u32 %r8, %r7, 2;               // groupID 0..7
    and.b32 %r9, %r7, 3;               // tid_in_group 0..3

    shl.b32 %r10, %r4, 6;              // c_start = chunk_id * 64
    sub.u32 %r11, %r0, %r10;
    min.u32 %r11, %r11, 64;            // c_len = min(64, M - c_start)

    mul.lo.u32 %r12, %r4, %r49; add.u32 %r12, %r12, %r2;
    mul.wide.u32 %rd7, %r12, 73728;
    add.u64 %rd7, %rd5, %rd7;          // chunk_base
    mov.u64 %rd27, s_T;

    // Step 1: Warps 0 and 1 compute g, beta, and 64-element inclusive prefix sum G
    setp.ge.u32 %p0, %r6, 2;
    @%p0 bra L_GW64P_S1_B1;

    cvt.u64.u32 %rd8, %r2; shl.b64 %rd8, %rd8, 1;
    add.u64 %rd9, %rd3, %rd8; ld.global.nc.u16 %r13, [%rd9]; shl.b32 %r13, %r13, 16; mov.b32 %f0, %r13;
    add.u64 %rd9, %rd4, %rd8; ld.global.nc.u16 %r14, [%rd9]; shl.b32 %r14, %r14, 16; mov.b32 %f1, %r14;
    mul.rn.f32 %f0, %f0, 0f3FB8AA3B; ex2.approx.f32 %f0, %f0; neg.f32 %f0, %f0;

    mov.f32 %f2, 0.0;
    mov.f32 %f3, 0.0;
    setp.lt.u32 %p1, %r5, %r11;
    @!%p1 bra L_GW64P_SCAN_G;
    add.u32 %r15, %r10, %r5;
    mul.lo.u32 %r15, %r15, %r49; add.u32 %r15, %r15, %r2;
    cvt.u64.u32 %rd8, %r15; shl.b64 %rd8, %rd8, 2;
    add.u64 %rd9, %rd1, %rd8; ld.global.nc.f32 %f4, [%rd9];
    add.u64 %rd9, %rd2, %rd8; ld.global.nc.f32 %f5, [%rd9];
    mul.rn.f32 %f3, %f5, 0fBFB8AA3B; ex2.approx.f32 %f3, %f3; add.rn.f32 %f3, %f3, 1.0; rcp.approx.f32 %f3, %f3;
    add.rn.f32 %f4, %f4, %f1;
    setp.gt.f32 %p2, %f4, 20.0;
    @%p2 bra L_GW64P_SP_OK;
    mul.rn.f32 %f6, %f4, 0f3FB8AA3B; ex2.approx.f32 %f6, %f6; add.rn.f32 %f6, %f6, 1.0;
    lg2.approx.f32 %f6, %f6; mul.rn.f32 %f4, %f6, 0f3F317218;
L_GW64P_SP_OK:
    mul.rn.f32 %f2, %f0, %f4;

L_GW64P_SCAN_G:
    shfl.sync.up.b32 %f6|%p3, %f2,  1, 0x0, 0xffffffff; @%p3 add.rn.f32 %f2, %f2, %f6;
    shfl.sync.up.b32 %f6|%p3, %f2,  2, 0x0, 0xffffffff; @%p3 add.rn.f32 %f2, %f2, %f6;
    shfl.sync.up.b32 %f6|%p3, %f2,  4, 0x0, 0xffffffff; @%p3 add.rn.f32 %f2, %f2, %f6;
    shfl.sync.up.b32 %f6|%p3, %f2,  8, 0x0, 0xffffffff; @%p3 add.rn.f32 %f2, %f2, %f6;
    shfl.sync.up.b32 %f6|%p3, %f2, 16, 0x0, 0xffffffff; @%p3 add.rn.f32 %f2, %f2, %f6;

    cvt.u64.u32 %rd8, %r5; shl.b64 %rd8, %rd8, 2;
    mov.u64 %rd9, s_beta; add.u64 %rd9, %rd9, %rd8; st.shared.f32 [%rd9], %f3;
    setp.eq.u32 %p4, %r6, 0;
    @%p4 mov.u64 %rd9, s_G; @%p4 add.u64 %rd9, %rd9, %rd8; @%p4 st.shared.f32 [%rd9], %f2;

L_GW64P_S1_B1:
    bar.sync 0;
    setp.eq.u32 %p4, %r6, 1;
    @!%p4 bra L_GW64P_S1_B2;
    mov.u64 %rd9, s_G; ld.shared.f32 %f6, [%rd9 + 124];
    add.rn.f32 %f2, %f2, %f6;
    cvt.u64.u32 %rd8, %r5; shl.b64 %rd8, %rd8, 2; add.u64 %rd9, %rd9, %rd8;
    st.shared.f32 [%rd9], %f2;

L_GW64P_S1_B2:
    bar.sync 0;
    sub.u32 %r15, %r11, 1;
    cvt.u64.u32 %rd8, %r15; shl.b64 %rd8, %rd8, 2;
    mov.u64 %rd9, s_G; add.u64 %rd9, %rd9, %rd8; ld.shared.f32 %f30, [%rd9];
    setp.eq.u32 %p0, %r5, 0;
    @!%p0 bra L_GW64P_S2_K;
    mul.rn.f32 %f6, %f30, 0f3FB8AA3B; ex2.approx.f32 %f6, %f6;
    cvt.u64.u32 %rd8, %r12; shl.b64 %rd8, %rd8, 2; add.u64 %rd8, %rd6, %rd8;
    st.global.f32 [%rd8], %f6;

    // Step 2: Normalize K[0..63] -> s_k AND stage transposed K_hat^T[128, 64] in s_T -> coalesced v4.b32 global write (+16384)!
L_GW64P_S2_K:
    shl.b32 %r22, %r7, 9;              // (lane*4) * 128 B base row in s_T (free right now!)
    mov.u32 %r16, %r6;                 // t = warp, step +4
L_GW64P_K_LP:
    setp.ge.u32 %p0, %r16, 64;
    @%p0 bra L_GW64P_K_DONE;
    mul.lo.u32 %r17, %r16, 272; shl.b32 %r18, %r7, 3; add.u32 %r17, %r17, %r18;
    cvt.u64.u32 %rd12, %r17; mov.u64 %rd10, s_k; add.u64 %rd12, %rd10, %rd12;
    shl.b32 %r23, %r16, 1; add.u32 %r23, %r22, %r23; // &s_T[lane*4, t] (stride 128 B)
    cvt.u64.u32 %rd14, %r23; add.u64 %rd14, %rd27, %rd14;
    setp.lt.u32 %p1, %r16, %r11;
    @!%p1 bra L_GW64P_K_ZERO;
    add.u32 %r19, %r10, %r16; mul.lo.u32 %r19, %r19, %r51;
    shl.b32 %r20, %r3, 7; add.u32 %r19, %r19, %r20;
    shl.b32 %r21, %r7, 2; add.u32 %r19, %r19, %r21;
    cvt.u64.u32 %rd15, %r19; shl.b64 %rd15, %rd15, 2; add.u64 %rd15, %rd0, %rd15;
    add.u64 %rd15, %rd15, %rd38;
    ld.global.nc.v4.f32 {%f4, %f5, %f6, %f7}, [%rd15];
    mul.rn.f32 %f8, %f4, %f4; fma.rn.f32 %f8, %f5, %f5, %f8; fma.rn.f32 %f8, %f6, %f6, %f8; fma.rn.f32 %f8, %f7, %f7, %f8;
    shfl.sync.bfly.b32 %f9, %f8, 16, 0x1f, 0xffffffff; add.rn.f32 %f8, %f8, %f9;
    shfl.sync.bfly.b32 %f9, %f8,  8, 0x1f, 0xffffffff; add.rn.f32 %f8, %f8, %f9;
    shfl.sync.bfly.b32 %f9, %f8,  4, 0x1f, 0xffffffff; add.rn.f32 %f8, %f8, %f9;
    shfl.sync.bfly.b32 %f9, %f8,  2, 0x1f, 0xffffffff; add.rn.f32 %f8, %f8, %f9;
    shfl.sync.bfly.b32 %f9, %f8,  1, 0x1f, 0xffffffff; add.rn.f32 %f8, %f8, %f9;
    add.rn.f32 %f8, %f8, 0f358637BD; rsqrt.approx.f32 %f8, %f8;
    mul.rn.f32 %f4, %f4, %f8; mul.rn.f32 %f5, %f5, %f8; mul.rn.f32 %f6, %f6, %f8; mul.rn.f32 %f7, %f7, %f8;
    cvt.rn.bf16x2.f32 %pk2, %f5, %f4; cvt.rn.bf16x2.f32 %pk3, %f7, %f6;
    st.shared.v2.b32 [%rd12], {%pk2, %pk3};
    cvt.u64.u32 %rd16, %r16; shl.b64 %rd16, %rd16, 2;
    mov.u64 %rd17, s_G; add.u64 %rd17, %rd17, %rd16; ld.shared.f32 %f10, [%rd17];
    sub.rn.f32 %f12, %f30, %f10; mul.rn.f32 %f12, %f12, 0f3FB8AA3B; ex2.approx.f32 %f12, %f12;
    mul.rn.f32 %f4, %f4, %f12; mul.rn.f32 %f5, %f5, %f12; mul.rn.f32 %f6, %f6, %f12; mul.rn.f32 %f7, %f7, %f12;
    cvt.rn.bf16x2.f32 %pk0, %f5, %f4; cvt.rn.bf16x2.f32 %pk1, %f7, %f6;
    and.b32 %r24, %pk0, 0xFFFF; st.shared.u16 [%rd14 +   0], %r24;
    shr.u32 %r24, %pk0, 16;     st.shared.u16 [%rd14 + 128], %r24;
    and.b32 %r24, %pk1, 0xFFFF; st.shared.u16 [%rd14 + 256], %r24;
    shr.u32 %r24, %pk1, 16;     st.shared.u16 [%rd14 + 384], %r24;
    bra L_GW64P_K_NXT;
L_GW64P_K_ZERO:
    mov.b32 %pk0, 0;
    st.shared.v2.b32 [%rd12], {%pk0, %pk0};
    st.shared.u16 [%rd14 +   0], %pk0;
    st.shared.u16 [%rd14 + 128], %pk0;
    st.shared.u16 [%rd14 + 256], %pk0;
    st.shared.u16 [%rd14 + 384], %pk0;
L_GW64P_K_NXT:
    add.u32 %r16, %r16, 4;
    bra L_GW64P_K_LP;
L_GW64P_K_DONE:
    bar.sync 0;

    // Flush K_hat^T[128, 64] (16384 B) from s_T -> chunk_base + 16384 via 8 x coalesced v4.b32!
    shl.b32 %r16, %r5, 4; cvt.u64.u32 %rd10, %r16;
    add.u64 %rd11, %rd27, %rd10;
    add.u64 %rd12, %rd7, 16384; add.u64 %rd12, %rd12, %rd10;
    ld.shared.v4.b32 {%pk0, %pk1, %pk2, %pk3}, [%rd11 +     0]; st.global.v4.b32 [%rd12 +     0], {%pk0, %pk1, %pk2, %pk3};
    ld.shared.v4.b32 {%pk0, %pk1, %pk2, %pk3}, [%rd11 +  2048]; st.global.v4.b32 [%rd12 +  2048], {%pk0, %pk1, %pk2, %pk3};
    ld.shared.v4.b32 {%pk0, %pk1, %pk2, %pk3}, [%rd11 +  4096]; st.global.v4.b32 [%rd12 +  4096], {%pk0, %pk1, %pk2, %pk3};
    ld.shared.v4.b32 {%pk0, %pk1, %pk2, %pk3}, [%rd11 +  6144]; st.global.v4.b32 [%rd12 +  6144], {%pk0, %pk1, %pk2, %pk3};
    ld.shared.v4.b32 {%pk0, %pk1, %pk2, %pk3}, [%rd11 +  8192]; st.global.v4.b32 [%rd12 +  8192], {%pk0, %pk1, %pk2, %pk3};
    ld.shared.v4.b32 {%pk0, %pk1, %pk2, %pk3}, [%rd11 + 10240]; st.global.v4.b32 [%rd12 + 10240], {%pk0, %pk1, %pk2, %pk3};
    ld.shared.v4.b32 {%pk0, %pk1, %pk2, %pk3}, [%rd11 + 12288]; st.global.v4.b32 [%rd12 + 12288], {%pk0, %pk1, %pk2, %pk3};
    ld.shared.v4.b32 {%pk0, %pk1, %pk2, %pk3}, [%rd11 + 14336]; st.global.v4.b32 [%rd12 + 14336], {%pk0, %pk1, %pk2, %pk3};
    bar.sync 0;

    // Step 3a: KK = s_k @ s_k^T [64, 64] -> s_T = I + A (F32), lower-triangular only!
    shl.b32 %r23, %r6, 4;
    add.u32 %r25, %r23, %r8;
    add.u32 %r31, %r25, 8;
    mov.u64 %rd25, s_G;
    mov.u64 %rd26, s_beta;
    cvt.u64.u32 %rd8, %r25; shl.b64 %rd8, %rd8, 2; add.u64 %rd9, %rd25, %rd8; ld.shared.f32 %f10, [%rd9]; add.u64 %rd9, %rd26, %rd8; ld.shared.f32 %f12, [%rd9];
    cvt.u64.u32 %rd8, %r31; shl.b64 %rd8, %rd8, 2; add.u64 %rd9, %rd25, %rd8; ld.shared.f32 %f11, [%rd9]; add.u64 %rd9, %rd26, %rd8; ld.shared.f32 %f13, [%rd9];

    mul.lo.u32 %r27, %r25, 272; shl.b32 %r28, %r9, 2; add.u32 %r27, %r27, %r28;
    cvt.u64.u32 %rd18, %r27; mov.u64 %rd20, s_k; add.u64 %rd18, %rd20, %rd18;

    mov.u32 %r22, 0;
L_GW64P_KK_NB:
    setp.ge.u32 %p0, %r22, 4;
    @%p0 bra L_GW64P_KK_DONE;
    shl.b32 %r24, %r22, 4;
    shl.b32 %r32, %r9, 1; add.u32 %r32, %r24, %r32;
    shl.b32 %r36, %r25, 6; add.u32 %r36, %r36, %r32;
    cvt.u64.u32 %rd29, %r36; shl.b64 %rd29, %rd29, 2; add.u64 %rd30, %rd27, %rd29;

    setp.gt.u32 %p1, %r22, %r6;
    @!%p1 bra L_GW64P_KK_COMP;
    mov.f32 %f20, 0.0;
    st.shared.v2.f32 [%rd30 +    0], {%f20, %f20};
    st.shared.v2.f32 [%rd30 +   32], {%f20, %f20};
    st.shared.v2.f32 [%rd30 + 2048], {%f20, %f20};
    st.shared.v2.f32 [%rd30 + 2080], {%f20, %f20};
    bra L_GW64P_KK_NXT;

L_GW64P_KK_COMP:
    add.u32 %r26, %r24, %r8;
    mul.lo.u32 %r29, %r26, 272; add.u32 %r29, %r29, %r28;
    cvt.u64.u32 %rd22, %r29; add.u64 %rd22, %rd20, %rd22;
    mov.u64 %rd21, %rd18;
    mov.f32 %fa0, 0.0; mov.f32 %fa1, 0.0; mov.f32 %fa2, 0.0; mov.f32 %fa3, 0.0;
    mov.f32 %fa4, 0.0; mov.f32 %fa5, 0.0; mov.f32 %fa6, 0.0; mov.f32 %fa7, 0.0;
    mov.u32 %r30, 0;
L_GW64P_KK_K:
    ld.shared.b32 %mb0, [%rd22 +    0]; ld.shared.b32 %mb1, [%rd22 +   16];
    ld.shared.b32 %mb2, [%rd22 + 2176]; ld.shared.b32 %mb3, [%rd22 + 2192];
    ld.shared.b32 %ma0, [%rd21 +    0]; ld.shared.b32 %ma1, [%rd21 + 2176];
    ld.shared.b32 %ma2, [%rd21 +   16]; ld.shared.b32 %ma3, [%rd21 + 2192];
    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%fa0, %fa1, %fa2, %fa3}, {%ma0, %ma1, %ma2, %ma3}, {%mb0, %mb1}, {%fa0, %fa1, %fa2, %fa3};
    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%fa4, %fa5, %fa6, %fa7}, {%ma0, %ma1, %ma2, %ma3}, {%mb2, %mb3}, {%fa4, %fa5, %fa6, %fa7};
    add.u64 %rd21, %rd21, 32; add.u64 %rd22, %rd22, 32;
    add.u32 %r30, %r30, 1; setp.lt.u32 %p1, %r30, 8; @%p1 bra L_GW64P_KK_K;

    add.u32 %r33, %r32, 1; add.u32 %r34, %r32, 8; add.u32 %r35, %r32, 9;
    cvt.u64.u32 %rd8, %r32; shl.b64 %rd8, %rd8, 2; add.u64 %rd9, %rd25, %rd8; ld.shared.f32 %f14, [%rd9];
    cvt.u64.u32 %rd8, %r33; shl.b64 %rd8, %rd8, 2; add.u64 %rd9, %rd25, %rd8; ld.shared.f32 %f15, [%rd9];
    cvt.u64.u32 %rd8, %r34; shl.b64 %rd8, %rd8, 2; add.u64 %rd9, %rd25, %rd8; ld.shared.f32 %f16, [%rd9];
    cvt.u64.u32 %rd8, %r35; shl.b64 %rd8, %rd8, 2; add.u64 %rd9, %rd25, %rd8; ld.shared.f32 %f17, [%rd9];

    setp.lt.u32 %p2, %r25, %r11;
    setp.lt.u32 %p4, %r32, %r25; and.pred %p5, %p4, %p2;
    setp.eq.u32 %p6, %r32, %r25;
    mov.f32 %f21, 0.0;
    @%p5 sub.rn.f32 %f22, %f10, %f14; @%p5 mul.rn.f32 %f22, %f22, 0f3FB8AA3B; @%p5 ex2.approx.f32 %f22, %f22;
    @%p5 mul.rn.f32 %f21, %fa0, %f22; @%p5 mul.rn.f32 %f21, %f21, %f12;
    @%p6 mov.f32 %f21, 1.0;
    st.shared.f32 [%rd30 + 0], %f21;
    setp.lt.u32 %p4, %r33, %r25; and.pred %p5, %p4, %p2;
    setp.eq.u32 %p6, %r33, %r25;
    mov.f32 %f21, 0.0;
    @%p5 sub.rn.f32 %f22, %f10, %f15; @%p5 mul.rn.f32 %f22, %f22, 0f3FB8AA3B; @%p5 ex2.approx.f32 %f22, %f22;
    @%p5 mul.rn.f32 %f21, %fa1, %f22; @%p5 mul.rn.f32 %f21, %f21, %f12;
    @%p6 mov.f32 %f21, 1.0;
    st.shared.f32 [%rd30 + 4], %f21;
    setp.lt.u32 %p4, %r34, %r25; and.pred %p5, %p4, %p2;
    setp.eq.u32 %p6, %r34, %r25;
    mov.f32 %f21, 0.0;
    @%p5 sub.rn.f32 %f22, %f10, %f16; @%p5 mul.rn.f32 %f22, %f22, 0f3FB8AA3B; @%p5 ex2.approx.f32 %f22, %f22;
    @%p5 mul.rn.f32 %f21, %fa4, %f22; @%p5 mul.rn.f32 %f21, %f21, %f12;
    @%p6 mov.f32 %f21, 1.0;
    st.shared.f32 [%rd30 + 32], %f21;
    setp.lt.u32 %p4, %r35, %r25; and.pred %p5, %p4, %p2;
    setp.eq.u32 %p6, %r35, %r25;
    mov.f32 %f21, 0.0;
    @%p5 sub.rn.f32 %f22, %f10, %f17; @%p5 mul.rn.f32 %f22, %f22, 0f3FB8AA3B; @%p5 ex2.approx.f32 %f22, %f22;
    @%p5 mul.rn.f32 %f21, %fa5, %f22; @%p5 mul.rn.f32 %f21, %f21, %f12;
    @%p6 mov.f32 %f21, 1.0;
    st.shared.f32 [%rd30 + 36], %f21;
    setp.lt.u32 %p2, %r31, %r11;
    setp.lt.u32 %p4, %r32, %r31; and.pred %p5, %p4, %p2;
    setp.eq.u32 %p6, %r32, %r31;
    mov.f32 %f21, 0.0;
    @%p5 sub.rn.f32 %f22, %f11, %f14; @%p5 mul.rn.f32 %f22, %f22, 0f3FB8AA3B; @%p5 ex2.approx.f32 %f22, %f22;
    @%p5 mul.rn.f32 %f21, %fa2, %f22; @%p5 mul.rn.f32 %f21, %f21, %f13;
    @%p6 mov.f32 %f21, 1.0;
    st.shared.f32 [%rd30 + 2048], %f21;
    setp.lt.u32 %p4, %r33, %r31; and.pred %p5, %p4, %p2;
    setp.eq.u32 %p6, %r33, %r31;
    mov.f32 %f21, 0.0;
    @%p5 sub.rn.f32 %f22, %f11, %f15; @%p5 mul.rn.f32 %f22, %f22, 0f3FB8AA3B; @%p5 ex2.approx.f32 %f22, %f22;
    @%p5 mul.rn.f32 %f21, %fa3, %f22; @%p5 mul.rn.f32 %f21, %f21, %f13;
    @%p6 mov.f32 %f21, 1.0;
    st.shared.f32 [%rd30 + 2052], %f21;
    setp.lt.u32 %p4, %r34, %r31; and.pred %p5, %p4, %p2;
    setp.eq.u32 %p6, %r34, %r31;
    mov.f32 %f21, 0.0;
    @%p5 sub.rn.f32 %f22, %f11, %f16; @%p5 mul.rn.f32 %f22, %f22, 0f3FB8AA3B; @%p5 ex2.approx.f32 %f22, %f22;
    @%p5 mul.rn.f32 %f21, %fa6, %f22; @%p5 mul.rn.f32 %f21, %f21, %f13;
    @%p6 mov.f32 %f21, 1.0;
    st.shared.f32 [%rd30 + 2080], %f21;
    setp.lt.u32 %p4, %r35, %r31; and.pred %p5, %p4, %p2;
    setp.eq.u32 %p6, %r35, %r31;
    mov.f32 %f21, 0.0;
    @%p5 sub.rn.f32 %f22, %f11, %f17; @%p5 mul.rn.f32 %f22, %f22, 0f3FB8AA3B; @%p5 ex2.approx.f32 %f22, %f22;
    @%p5 mul.rn.f32 %f21, %fa7, %f22; @%p5 mul.rn.f32 %f21, %f21, %f13;
    @%p6 mov.f32 %f21, 1.0;
    st.shared.f32 [%rd30 + 2084], %f21;

L_GW64P_KK_NXT:
    add.u32 %r22, %r22, 1;
    bra L_GW64P_KK_NB;
L_GW64P_KK_DONE:
    bar.sync 0;

    // Step 3b: Stream Q in 2 halves -> s_aux, write Q_hat (+0) & causal M_intra (+65536)!
    add.u64 %rd28, %rd7, 65536;
    shr.u32 %r21, %r6, 1;
    and.b32 %r22, %r6, 1;
    mov.u32 %r37, 0;
L_GW64P_QH_LP:
    setp.ge.u32 %p0, %r37, 2;
    @%p0 bra L_GW64P_QH_DONE;
    shl.b32 %r38, %r37, 5;

    mov.u32 %r16, %r6;
L_GW64P_Q_LP:
    setp.ge.u32 %p0, %r16, 32;
    @%p0 bra L_GW64P_Q_DONE;
    add.u32 %r39, %r38, %r16;
    mul.lo.u32 %r17, %r16, 272; shl.b32 %r18, %r7, 3; add.u32 %r17, %r17, %r18;
    cvt.u64.u32 %rd11, %r17; mov.u64 %rd10, s_aux; add.u64 %rd11, %rd10, %rd11;
    shl.b32 %r17, %r39, 8; add.u32 %r17, %r17, %r18; cvt.u64.u32 %rd13, %r17; add.u64 %rd13, %rd7, %rd13;
    setp.lt.u32 %p1, %r39, %r11;
    @!%p1 bra L_GW64P_Q_ZERO;
    add.u32 %r19, %r10, %r39; mul.lo.u32 %r19, %r19, %r51;
    shl.b32 %r20, %r3, 7; add.u32 %r19, %r19, %r20;
    shl.b32 %r23, %r7, 2; add.u32 %r19, %r19, %r23;
    cvt.u64.u32 %rd15, %r19; shl.b64 %rd15, %rd15, 2; add.u64 %rd15, %rd0, %rd15;
    ld.global.nc.v4.f32 {%f0, %f1, %f2, %f3}, [%rd15];
    mul.rn.f32 %f8, %f0, %f0; fma.rn.f32 %f8, %f1, %f1, %f8; fma.rn.f32 %f8, %f2, %f2, %f8; fma.rn.f32 %f8, %f3, %f3, %f8;
    shfl.sync.bfly.b32 %f9, %f8, 16, 0x1f, 0xffffffff; add.rn.f32 %f8, %f8, %f9;
    shfl.sync.bfly.b32 %f9, %f8,  8, 0x1f, 0xffffffff; add.rn.f32 %f8, %f8, %f9;
    shfl.sync.bfly.b32 %f9, %f8,  4, 0x1f, 0xffffffff; add.rn.f32 %f8, %f8, %f9;
    shfl.sync.bfly.b32 %f9, %f8,  2, 0x1f, 0xffffffff; add.rn.f32 %f8, %f8, %f9;
    shfl.sync.bfly.b32 %f9, %f8,  1, 0x1f, 0xffffffff; add.rn.f32 %f8, %f8, %f9;
    add.rn.f32 %f8, %f8, 0f358637BD; rsqrt.approx.f32 %f8, %f8; mul.rn.f32 %f8, %f8, 0f3DB504F3;
    mul.rn.f32 %f0, %f0, %f8; mul.rn.f32 %f1, %f1, %f8; mul.rn.f32 %f2, %f2, %f8; mul.rn.f32 %f3, %f3, %f8;
    cvt.rn.bf16x2.f32 %pk0, %f1, %f0; cvt.rn.bf16x2.f32 %pk1, %f3, %f2;
    st.shared.v2.b32 [%rd11], {%pk0, %pk1};
    cvt.u64.u32 %rd16, %r39; shl.b64 %rd16, %rd16, 2; add.u64 %rd17, %rd25, %rd16; ld.shared.f32 %f10, [%rd17];
    mul.rn.f32 %f11, %f10, 0f3FB8AA3B; ex2.approx.f32 %f11, %f11;
    mul.rn.f32 %f0, %f0, %f11; mul.rn.f32 %f1, %f1, %f11; mul.rn.f32 %f2, %f2, %f11; mul.rn.f32 %f3, %f3, %f11;
    cvt.rn.bf16x2.f32 %pk0, %f1, %f0; cvt.rn.bf16x2.f32 %pk1, %f3, %f2;
    st.global.v2.b32 [%rd13], {%pk0, %pk1};
    bra L_GW64P_Q_NXT;
L_GW64P_Q_ZERO:
    mov.b32 %pk0, 0;
    st.shared.v2.b32 [%rd11], {%pk0, %pk0};
    st.global.v2.b32 [%rd13], {%pk0, %pk0};
L_GW64P_Q_NXT:
    add.u32 %r16, %r16, 4;
    bra L_GW64P_Q_LP;
L_GW64P_Q_DONE:
    bar.sync 0;

    shl.b32 %r23, %r21, 4; add.u32 %r24, %r23, %r8;
    add.u32 %r25, %r38, %r24;
    add.u32 %r31, %r25, 8;
    cvt.u64.u32 %rd8, %r25; shl.b64 %rd8, %rd8, 2; add.u64 %rd9, %rd25, %rd8; ld.shared.f32 %f10, [%rd9];
    cvt.u64.u32 %rd8, %r31; shl.b64 %rd8, %rd8, 2; add.u64 %rd9, %rd25, %rd8; ld.shared.f32 %f11, [%rd9];
    mul.lo.u32 %r27, %r24, 272; shl.b32 %r28, %r9, 2; add.u32 %r27, %r27, %r28;
    cvt.u64.u32 %rd18, %r27; mov.u64 %rd23, s_aux; add.u64 %rd18, %rd23, %rd18;

    mov.u32 %r40, 0;
L_GW64P_KH_LP:
    setp.ge.u32 %p0, %r40, 2;
    @%p0 bra L_GW64P_KH_DONE;
    shl.b32 %r41, %r40, 5;
    shl.b32 %r26, %r22, 4; add.u32 %r26, %r41, %r26;
    shl.b32 %r32, %r9, 1; add.u32 %r32, %r26, %r32;
    shl.b32 %r36, %r25, 6; add.u32 %r36, %r36, %r32;
    cvt.u64.u32 %rd35, %r36; shl.b64 %rd35, %rd35, 1; add.u64 %rd35, %rd28, %rd35;

    setp.gt.u32 %p1, %r40, %r37;
    setp.eq.u32 %p3, %r40, %r37;
    setp.gt.u32 %p4, %r22, %r21;
    and.pred %p3, %p3, %p4;
    or.pred %p1, %p1, %p3;
    @!%p1 bra L_GW64P_QK_COMP;
    mov.b32 %pk0, 0;
    st.global.b32 [%rd35 +    0], %pk0;
    st.global.b32 [%rd35 +   16], %pk0;
    st.global.b32 [%rd35 + 1024], %pk0;
    st.global.b32 [%rd35 + 1040], %pk0;
    bra L_GW64P_KH_NXT;

L_GW64P_QK_COMP:
    add.u32 %r29, %r26, %r8;
    mul.lo.u32 %r29, %r29, 272; add.u32 %r29, %r29, %r28;
    cvt.u64.u32 %rd22, %r29; add.u64 %rd22, %rd20, %rd22;
    mov.u64 %rd21, %rd18;
    mov.f32 %fa0, 0.0; mov.f32 %fa1, 0.0; mov.f32 %fa2, 0.0; mov.f32 %fa3, 0.0;
    mov.f32 %fa4, 0.0; mov.f32 %fa5, 0.0; mov.f32 %fa6, 0.0; mov.f32 %fa7, 0.0;
    mov.u32 %r30, 0;
L_GW64P_QK_K:
    ld.shared.b32 %mb0, [%rd22 +    0]; ld.shared.b32 %mb1, [%rd22 +   16];
    ld.shared.b32 %mb2, [%rd22 + 2176]; ld.shared.b32 %mb3, [%rd22 + 2192];
    ld.shared.b32 %ma0, [%rd21 +    0]; ld.shared.b32 %ma1, [%rd21 + 2176];
    ld.shared.b32 %ma2, [%rd21 +   16]; ld.shared.b32 %ma3, [%rd21 + 2192];
    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%fa0, %fa1, %fa2, %fa3}, {%ma0, %ma1, %ma2, %ma3}, {%mb0, %mb1}, {%fa0, %fa1, %fa2, %fa3};
    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%fa4, %fa5, %fa6, %fa7}, {%ma0, %ma1, %ma2, %ma3}, {%mb2, %mb3}, {%fa4, %fa5, %fa6, %fa7};
    add.u64 %rd21, %rd21, 32; add.u64 %rd22, %rd22, 32;
    add.u32 %r30, %r30, 1; setp.lt.u32 %p1, %r30, 8; @%p1 bra L_GW64P_QK_K;

    add.u32 %r33, %r32, 1; add.u32 %r34, %r32, 8; add.u32 %r35, %r32, 9;
    cvt.u64.u32 %rd8, %r32; shl.b64 %rd8, %rd8, 2; add.u64 %rd9, %rd25, %rd8; ld.shared.f32 %f14, [%rd9];
    cvt.u64.u32 %rd8, %r33; shl.b64 %rd8, %rd8, 2; add.u64 %rd9, %rd25, %rd8; ld.shared.f32 %f15, [%rd9];
    cvt.u64.u32 %rd8, %r34; shl.b64 %rd8, %rd8, 2; add.u64 %rd9, %rd25, %rd8; ld.shared.f32 %f16, [%rd9];
    cvt.u64.u32 %rd8, %r35; shl.b64 %rd8, %rd8, 2; add.u64 %rd9, %rd25, %rd8; ld.shared.f32 %f17, [%rd9];

    setp.lt.u32 %p2, %r25, %r11;
    setp.le.u32 %p4, %r32, %r25; and.pred %p5, %p4, %p2;
    mov.f32 %f20, 0.0;
    @%p5 sub.rn.f32 %f22, %f10, %f14; @%p5 mul.rn.f32 %f22, %f22, 0f3FB8AA3B; @%p5 ex2.approx.f32 %f22, %f22;
    @%p5 mul.rn.f32 %f20, %fa0, %f22;
    setp.le.u32 %p4, %r33, %r25; and.pred %p5, %p4, %p2;
    mov.f32 %f23, 0.0;
    @%p5 sub.rn.f32 %f22, %f10, %f15; @%p5 mul.rn.f32 %f22, %f22, 0f3FB8AA3B; @%p5 ex2.approx.f32 %f22, %f22;
    @%p5 mul.rn.f32 %f23, %fa1, %f22;
    cvt.rn.bf16x2.f32 %pk0, %f23, %f20;
    st.global.b32 [%rd35 + 0], %pk0;
    setp.le.u32 %p4, %r34, %r25; and.pred %p5, %p4, %p2;
    mov.f32 %f20, 0.0;
    @%p5 sub.rn.f32 %f22, %f10, %f16; @%p5 mul.rn.f32 %f22, %f22, 0f3FB8AA3B; @%p5 ex2.approx.f32 %f22, %f22;
    @%p5 mul.rn.f32 %f20, %fa4, %f22;
    setp.le.u32 %p4, %r35, %r25; and.pred %p5, %p4, %p2;
    mov.f32 %f23, 0.0;
    @%p5 sub.rn.f32 %f22, %f10, %f17; @%p5 mul.rn.f32 %f22, %f22, 0f3FB8AA3B; @%p5 ex2.approx.f32 %f22, %f22;
    @%p5 mul.rn.f32 %f23, %fa5, %f22;
    cvt.rn.bf16x2.f32 %pk0, %f23, %f20;
    st.global.b32 [%rd35 + 16], %pk0;
    setp.lt.u32 %p2, %r31, %r11;
    setp.le.u32 %p4, %r32, %r31; and.pred %p5, %p4, %p2;
    mov.f32 %f20, 0.0;
    @%p5 sub.rn.f32 %f22, %f11, %f14; @%p5 mul.rn.f32 %f22, %f22, 0f3FB8AA3B; @%p5 ex2.approx.f32 %f22, %f22;
    @%p5 mul.rn.f32 %f20, %fa2, %f22;
    setp.le.u32 %p4, %r33, %r31; and.pred %p5, %p4, %p2;
    mov.f32 %f23, 0.0;
    @%p5 sub.rn.f32 %f22, %f11, %f15; @%p5 mul.rn.f32 %f22, %f22, 0f3FB8AA3B; @%p5 ex2.approx.f32 %f22, %f22;
    @%p5 mul.rn.f32 %f23, %fa3, %f22;
    cvt.rn.bf16x2.f32 %pk0, %f23, %f20;
    st.global.b32 [%rd35 + 1024], %pk0;
    setp.le.u32 %p4, %r34, %r31; and.pred %p5, %p4, %p2;
    mov.f32 %f20, 0.0;
    @%p5 sub.rn.f32 %f22, %f11, %f16; @%p5 mul.rn.f32 %f22, %f22, 0f3FB8AA3B; @%p5 ex2.approx.f32 %f22, %f22;
    @%p5 mul.rn.f32 %f20, %fa6, %f22;
    setp.le.u32 %p4, %r35, %r31; and.pred %p5, %p4, %p2;
    mov.f32 %f23, 0.0;
    @%p5 sub.rn.f32 %f22, %f11, %f17; @%p5 mul.rn.f32 %f22, %f22, 0f3FB8AA3B; @%p5 ex2.approx.f32 %f22, %f22;
    @%p5 mul.rn.f32 %f23, %fa7, %f22;
    cvt.rn.bf16x2.f32 %pk0, %f23, %f20;
    st.global.b32 [%rd35 + 1040], %pk0;

L_GW64P_KH_NXT:
    add.u32 %r40, %r40, 1;
    bra L_GW64P_KH_LP;
L_GW64P_KH_DONE:
    bar.sync 0;
    add.u32 %r37, %r37, 1;
    bra L_GW64P_QH_LP;
L_GW64P_QH_DONE:

    // Step 4: 4-Warp Parallel Block-16 Lower-Triangular Inverse of s_T[64, 64]!
    // Stage 4a: Exact F32 16x16 diagonal block inverses (all 4 warps in parallel!)
    shl.b32 %r16, %r6, 4;
    shl.b32 %r17, %r6, 6;
    cvt.u64.u32 %rd10, %r17; mov.u64 %rd11, s_aux; add.u64 %rd10, %rd11, %rd10;
    mov.u32 %r37, 1;
L_GW64P_INV16_I:
    setp.ge.u32 %p0, %r37, 16;
    @%p0 bra L_GW64P_INV16_DONE;
    add.u32 %r18, %r16, %r37;
    add.u32 %r19, %r16, %r7;
    setp.lt.u32 %p1, %r7, 16;
    @!%p1 bra L_GW64P_INV16_S1;
    shl.b32 %r20, %r18, 6; add.u32 %r20, %r20, %r19;
    cvt.u64.u32 %rd30, %r20; shl.b64 %rd30, %rd30, 2; add.u64 %rd30, %rd27, %rd30;
    ld.shared.f32 %f0, [%rd30];
    cvt.u64.u32 %rd31, %r7; shl.b64 %rd31, %rd31, 2; add.u64 %rd32, %rd10, %rd31;
    st.shared.f32 [%rd32], %f0;
L_GW64P_INV16_S1:
    bar.warp.sync 0xffffffff;
    setp.lt.u32 %p2, %r7, %r37;
    @!%p2 bra L_GW64P_INV16_S2;
    mov.f32 %f1, 0.0;
    mov.u32 %r39, %r7;
L_GW64P_INV16_M:
    cvt.u64.u32 %rd31, %r39; shl.b64 %rd31, %rd31, 2; add.u64 %rd32, %rd10, %rd31;
    ld.shared.f32 %f2, [%rd32];
    add.u32 %r40, %r16, %r39; shl.b32 %r40, %r40, 6; add.u32 %r40, %r40, %r19;
    cvt.u64.u32 %rd33, %r40; shl.b64 %rd33, %rd33, 2; add.u64 %rd33, %rd27, %rd33;
    ld.shared.f32 %f3, [%rd33];
    fma.rn.f32 %f1, %f2, %f3, %f1;
    add.u32 %r39, %r39, 1; setp.lt.u32 %p3, %r39, %r37; @%p3 bra L_GW64P_INV16_M;
    neg.f32 %f1, %f1;
    st.shared.f32 [%rd30], %f1;
L_GW64P_INV16_S2:
    bar.warp.sync 0xffffffff;
    add.u32 %r37, %r37, 1;
    bra L_GW64P_INV16_I;
L_GW64P_INV16_DONE:
    bar.sync 0;

    // Stage 4b: Level-1 Schur 16x16 blocks (T_10 and T_32 simultaneously via exact F32!)
    shr.u32 %r16, %r6, 1;
    and.b32 %r17, %r6, 1;
    shl.b32 %r18, %r16, 5;
    add.u32 %r19, %r18, 16;
    shl.b32 %r20, %r16, 10; cvt.u64.u32 %rd10, %r20; mov.u64 %rd11, s_aux; add.u64 %rd10, %rd11, %rd10;
    and.b32 %r21, %r7, 15;
    shr.u32 %r22, %r7, 4;
    shl.b32 %r23, %r17, 3; shl.b32 %r24, %r22, 2; add.u32 %r23, %r23, %r24;

    mov.u32 %r37, 0;
L_GW64P_S4B1_R:
    setp.ge.u32 %p0, %r37, 4;
    @%p0 bra L_GW64P_S4B1_DONE;
    add.u32 %r25, %r23, %r37;
    add.u32 %r26, %r19, %r25; shl.b32 %r26, %r26, 6; add.u32 %r26, %r26, %r18;
    add.u32 %r27, %r18, %r21;
    mov.f32 %f0, 0.0;
    mov.u32 %r30, %r21;
L_GW64P_S4B1_K:
    add.u32 %r28, %r26, %r30; cvt.u64.u32 %rd30, %r28; shl.b64 %rd30, %rd30, 2; add.u64 %rd30, %rd27, %rd30;
    ld.shared.f32 %f1, [%rd30];
    add.u32 %r29, %r18, %r30; shl.b32 %r29, %r29, 6; add.u32 %r29, %r29, %r27;
    cvt.u64.u32 %rd31, %r29; shl.b64 %rd31, %rd31, 2; add.u64 %rd31, %rd27, %rd31;
    ld.shared.f32 %f2, [%rd31];
    fma.rn.f32 %f0, %f1, %f2, %f0;
    add.u32 %r30, %r30, 1; setp.lt.u32 %p1, %r30, 16; @%p1 bra L_GW64P_S4B1_K;
    shl.b32 %r28, %r25, 4; add.u32 %r28, %r28, %r21; cvt.u64.u32 %rd30, %r28; shl.b64 %rd30, %rd30, 2; add.u64 %rd30, %rd10, %rd30;
    st.shared.f32 [%rd30], %f0;
    add.u32 %r37, %r37, 1;
    bra L_GW64P_S4B1_R;
L_GW64P_S4B1_DONE:
    bar.sync 0;

    mov.u32 %r37, 0;
L_GW64P_S4B2_R:
    setp.ge.u32 %p0, %r37, 4;
    @%p0 bra L_GW64P_S4B2_DONE;
    add.u32 %r25, %r23, %r37;
    add.u32 %r26, %r19, %r25; shl.b32 %r27, %r26, 6; add.u32 %r28, %r27, %r19;
    mov.f32 %f0, 0.0;
    mov.u32 %r30, 0;
L_GW64P_S4B2_K:
    add.u32 %r29, %r28, %r30; cvt.u64.u32 %rd30, %r29; shl.b64 %rd30, %rd30, 2; add.u64 %rd30, %rd27, %rd30;
    ld.shared.f32 %f1, [%rd30];
    shl.b32 %r29, %r30, 4; add.u32 %r29, %r29, %r21; cvt.u64.u32 %rd31, %r29; shl.b64 %rd31, %rd31, 2; add.u64 %rd31, %rd10, %rd31;
    ld.shared.f32 %f2, [%rd31];
    fma.rn.f32 %f0, %f1, %f2, %f0;
    add.u32 %r30, %r30, 1; setp.le.u32 %p1, %r30, %r25; @%p1 bra L_GW64P_S4B2_K;
    neg.f32 %f0, %f0;
    add.u32 %r29, %r27, %r18; add.u32 %r29, %r29, %r21;
    cvt.u64.u32 %rd30, %r29; shl.b64 %rd30, %rd30, 2; add.u64 %rd30, %rd27, %rd30;
    st.shared.f32 [%rd30], %f0;
    add.u32 %r37, %r37, 1;
    bra L_GW64P_S4B2_R;
L_GW64P_S4B2_DONE:
    bar.sync 0;

    // Stage 4c: Level-2 Schur 32x32 bottom-left block on BF16 Tensor Core MMA m16n8k16 (ONLY 8 MMAs!)
    // s_aux+0    : A_blk[32, 32] BF16 row-major (stride 80 B = 2560 B)
    // s_aux+2560 : B_blk^T[32, 32] BF16 transposed (stride 80 B = 2560 B)
    // s_aux+5120 : Tmp^T[32, 32] BF16 transposed (stride 80 B = 2560 B)
    // Pack L_BL (s_T[32..63, 0..31]) -> s_aux+0 AND T_TT^T (s_T[0..31, 0..31]^T) -> s_aux+2560!
    // 128 threads: row = tid >> 2 (0..31), q = tid & 3 (8 floats/thread)
    shr.u32 %r16, %r5, 2;              // r = 0..31
    and.b32 %r17, %r5, 3;              // q = 0..3
    shl.b32 %r18, %r17, 3;             // c0 = q * 8
    mov.u64 %rd10, s_aux;
    // L_BL[r, c0..+8] -> s_aux[r*80 + q*16]
    add.u32 %r19, %r16, 32; shl.b32 %r19, %r19, 6; add.u32 %r19, %r19, %r18;
    cvt.u64.u32 %rd30, %r19; shl.b64 %rd30, %rd30, 2; add.u64 %rd30, %rd27, %rd30;
    ld.shared.v4.f32 {%f0, %f1, %f2, %f3}, [%rd30 +  0];
    ld.shared.v4.f32 {%f4, %f5, %f6, %f7}, [%rd30 + 16];
    cvt.rn.bf16x2.f32 %pk0, %f1, %f0; cvt.rn.bf16x2.f32 %pk1, %f3, %f2;
    cvt.rn.bf16x2.f32 %pk2, %f5, %f4; cvt.rn.bf16x2.f32 %pk3, %f7, %f6;
    mul.lo.u32 %r20, %r16, 80; shl.b32 %r21, %r17, 4; add.u32 %r20, %r20, %r21;
    cvt.u64.u32 %rd31, %r20; add.u64 %rd31, %rd10, %rd31;
    st.shared.v4.b32 [%rd31], {%pk0, %pk1, %pk2, %pk3};

    // T_TT[r, c0..+8] -> s_aux+2560 transposed [(c0+j)*80 + r*2]
    shl.b32 %r19, %r16, 6; add.u32 %r19, %r19, %r18;
    cvt.u64.u32 %rd30, %r19; shl.b64 %rd30, %rd30, 2; add.u64 %rd30, %rd27, %rd30;
    ld.shared.v4.f32 {%f0, %f1, %f2, %f3}, [%rd30 +  0];
    ld.shared.v4.f32 {%f4, %f5, %f6, %f7}, [%rd30 + 16];
    cvt.rn.bf16x2.f32 %pk0, %f1, %f0; cvt.rn.bf16x2.f32 %pk1, %f3, %f2;
    cvt.rn.bf16x2.f32 %pk2, %f5, %f4; cvt.rn.bf16x2.f32 %pk3, %f7, %f6;
    mul.lo.u32 %r20, %r18, 80; shl.b32 %r21, %r16, 1; add.u32 %r20, %r20, %r21;
    cvt.u64.u32 %rd31, %r20; add.u64 %rd31, %rd10, %rd31; add.u64 %rd31, %rd31, 2560;
    and.b32 %r22, %pk0, 0xFFFF; st.shared.u16 [%rd31 +   0], %r22; shr.u32 %r22, %pk0, 16; st.shared.u16 [%rd31 +  80], %r22;
    and.b32 %r22, %pk1, 0xFFFF; st.shared.u16 [%rd31 + 160], %r22; shr.u32 %r22, %pk1, 16; st.shared.u16 [%rd31 + 240], %r22;
    and.b32 %r22, %pk2, 0xFFFF; st.shared.u16 [%rd31 + 320], %r22; shr.u32 %r22, %pk2, 16; st.shared.u16 [%rd31 + 400], %r22;
    and.b32 %r22, %pk3, 0xFFFF; st.shared.u16 [%rd31 + 480], %r22; shr.u32 %r22, %pk3, 16; st.shared.u16 [%rd31 + 560], %r22;
    bar.sync 0;

    // 4c-1: Tmp = L_BL @ T_TT (2 BF16 MMA K-steps!) -> store transposed BF16 into s_aux+5120!
    shr.u32 %r21, %r6, 1;              // wm 0..1
    and.b32 %r22, %r6, 1;              // wn 0..1
    shl.b32 %r23, %r21, 4; add.u32 %r23, %r23, %r8; // r0 = wm*16 + groupID
    shl.b32 %r24, %r22, 4; add.u32 %r24, %r24, %r8; // n0 = wn*16 + groupID
    shl.b32 %r28, %r9, 2;
    mul.lo.u32 %r25, %r23, 80; add.u32 %r25, %r25, %r28; cvt.u64.u32 %rd18, %r25; add.u64 %rd18, %rd10, %rd18;
    mul.lo.u32 %r26, %r24, 80; add.u32 %r26, %r26, %r28; cvt.u64.u32 %rd19, %r26; add.u64 %rd19, %rd10, %rd19; add.u64 %rd19, %rd19, 2560;
    mov.f32 %fa0, 0.0; mov.f32 %fa1, 0.0; mov.f32 %fa2, 0.0; mov.f32 %fa3, 0.0;
    mov.f32 %fa4, 0.0; mov.f32 %fa5, 0.0; mov.f32 %fa6, 0.0; mov.f32 %fa7, 0.0;
    ld.shared.b32 %ma0, [%rd18 +   0]; ld.shared.b32 %ma1, [%rd18 + 640]; ld.shared.b32 %ma2, [%rd18 +  16]; ld.shared.b32 %ma3, [%rd18 + 656];
    ld.shared.b32 %mb0, [%rd19 +   0]; ld.shared.b32 %mb1, [%rd19 +  16]; ld.shared.b32 %mb2, [%rd19 + 640]; ld.shared.b32 %mb3, [%rd19 + 656];
    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%fa0, %fa1, %fa2, %fa3}, {%ma0, %ma1, %ma2, %ma3}, {%mb0, %mb1}, {%fa0, %fa1, %fa2, %fa3};
    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%fa4, %fa5, %fa6, %fa7}, {%ma0, %ma1, %ma2, %ma3}, {%mb2, %mb3}, {%fa4, %fa5, %fa6, %fa7};
    ld.shared.b32 %ma0, [%rd18 +  32]; ld.shared.b32 %ma1, [%rd18 + 672]; ld.shared.b32 %ma2, [%rd18 +  48]; ld.shared.b32 %ma3, [%rd18 + 688];
    ld.shared.b32 %mb0, [%rd19 +  32]; ld.shared.b32 %mb1, [%rd19 +  48]; ld.shared.b32 %mb2, [%rd19 + 672]; ld.shared.b32 %mb3, [%rd19 + 688];
    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%fa0, %fa1, %fa2, %fa3}, {%ma0, %ma1, %ma2, %ma3}, {%mb0, %mb1}, {%fa0, %fa1, %fa2, %fa3};
    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%fa4, %fa5, %fa6, %fa7}, {%ma0, %ma1, %ma2, %ma3}, {%mb2, %mb3}, {%fa4, %fa5, %fa6, %fa7};

    // Store Tmp transposed BF16 into s_aux+5120[c0, r0] (stride 80 B)
    shl.b32 %r29, %r22, 4; shl.b32 %r30, %r9, 1; add.u32 %r29, %r29, %r30; // c0
    mul.lo.u32 %r31, %r29, 80; shl.b32 %r32, %r23, 1; add.u32 %r31, %r31, %r32;
    cvt.u64.u32 %rd31, %r31; add.u64 %rd31, %rd10, %rd31; add.u64 %rd31, %rd31, 5120;
    cvt.rn.bf16x2.f32 %pk0, %fa1, %fa0; cvt.rn.bf16x2.f32 %pk1, %fa3, %fa2;
    cvt.rn.bf16x2.f32 %pk2, %fa5, %fa4; cvt.rn.bf16x2.f32 %pk3, %fa7, %fa6;
    and.b32 %r33, %pk0, 0xFFFF; st.shared.u16 [%rd31 +   0], %r33; shr.u32 %r33, %pk0, 16; st.shared.u16 [%rd31 +  80], %r33;
    and.b32 %r33, %pk1, 0xFFFF; st.shared.u16 [%rd31 +  16], %r33; shr.u32 %r33, %pk1, 16; st.shared.u16 [%rd31 +  96], %r33;
    and.b32 %r33, %pk2, 0xFFFF; st.shared.u16 [%rd31 + 640], %r33; shr.u32 %r33, %pk2, 16; st.shared.u16 [%rd31 + 720], %r33;
    and.b32 %r33, %pk3, 0xFFFF; st.shared.u16 [%rd31 + 656], %r33; shr.u32 %r33, %pk3, 16; st.shared.u16 [%rd31 + 736], %r33;
    bar.sync 0;

    // Pack T_BB (s_T[32..63, 32..63]) -> s_aux+0 (row-major BF16, stride 80 B)
    add.u32 %r19, %r16, 32; shl.b32 %r19, %r19, 6; add.u32 %r19, %r19, 32; add.u32 %r19, %r19, %r18;
    cvt.u64.u32 %rd30, %r19; shl.b64 %rd30, %rd30, 2; add.u64 %rd30, %rd27, %rd30;
    ld.shared.v4.f32 {%f0, %f1, %f2, %f3}, [%rd30 +  0];
    ld.shared.v4.f32 {%f4, %f5, %f6, %f7}, [%rd30 + 16];
    cvt.rn.bf16x2.f32 %pk0, %f1, %f0; cvt.rn.bf16x2.f32 %pk1, %f3, %f2;
    cvt.rn.bf16x2.f32 %pk2, %f5, %f4; cvt.rn.bf16x2.f32 %pk3, %f7, %f6;
    mul.lo.u32 %r20, %r16, 80; shl.b32 %r34, %r17, 4; add.u32 %r20, %r20, %r34;
    cvt.u64.u32 %rd31, %r20; add.u64 %rd31, %rd10, %rd31;
    st.shared.v4.b32 [%rd31], {%pk0, %pk1, %pk2, %pk3};
    bar.sync 0;

    // 4c-2: T_BL = -(T_BB @ Tmp) -> store directly into s_T[32..63, 0..31] F32!
    add.u64 %rd19, %rd19, 2560;        // now points to s_aux+5120 (Tmp^T!)
    mov.f32 %fa0, 0.0; mov.f32 %fa1, 0.0; mov.f32 %fa2, 0.0; mov.f32 %fa3, 0.0;
    mov.f32 %fa4, 0.0; mov.f32 %fa5, 0.0; mov.f32 %fa6, 0.0; mov.f32 %fa7, 0.0;
    ld.shared.b32 %ma0, [%rd18 +   0]; ld.shared.b32 %ma1, [%rd18 + 640]; ld.shared.b32 %ma2, [%rd18 +  16]; ld.shared.b32 %ma3, [%rd18 + 656];
    ld.shared.b32 %mb0, [%rd19 +   0]; ld.shared.b32 %mb1, [%rd19 +  16]; ld.shared.b32 %mb2, [%rd19 + 640]; ld.shared.b32 %mb3, [%rd19 + 656];
    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%fa0, %fa1, %fa2, %fa3}, {%ma0, %ma1, %ma2, %ma3}, {%mb0, %mb1}, {%fa0, %fa1, %fa2, %fa3};
    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%fa4, %fa5, %fa6, %fa7}, {%ma0, %ma1, %ma2, %ma3}, {%mb2, %mb3}, {%fa4, %fa5, %fa6, %fa7};
    ld.shared.b32 %ma0, [%rd18 +  32]; ld.shared.b32 %ma1, [%rd18 + 672]; ld.shared.b32 %ma2, [%rd18 +  48]; ld.shared.b32 %ma3, [%rd18 + 688];
    ld.shared.b32 %mb0, [%rd19 +  32]; ld.shared.b32 %mb1, [%rd19 +  48]; ld.shared.b32 %mb2, [%rd19 + 672]; ld.shared.b32 %mb3, [%rd19 + 688];
    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%fa0, %fa1, %fa2, %fa3}, {%ma0, %ma1, %ma2, %ma3}, {%mb0, %mb1}, {%fa0, %fa1, %fa2, %fa3};
    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%fa4, %fa5, %fa6, %fa7}, {%ma0, %ma1, %ma2, %ma3}, {%mb2, %mb3}, {%fa4, %fa5, %fa6, %fa7};

    neg.f32 %fa0, %fa0; neg.f32 %fa1, %fa1; neg.f32 %fa2, %fa2; neg.f32 %fa3, %fa3;
    neg.f32 %fa4, %fa4; neg.f32 %fa5, %fa5; neg.f32 %fa6, %fa6; neg.f32 %fa7, %fa7;
    add.u32 %r31, %r23, 32; shl.b32 %r31, %r31, 6; add.u32 %r31, %r31, %r29;
    cvt.u64.u32 %rd30, %r31; shl.b64 %rd30, %rd30, 2; add.u64 %rd30, %rd27, %rd30;
    st.shared.v2.f32 [%rd30 +    0], {%fa0, %fa1};
    st.shared.v2.f32 [%rd30 +   32], {%fa4, %fa5};
    st.shared.v2.f32 [%rd30 + 2048], {%fa2, %fa3};
    st.shared.v2.f32 [%rd30 + 2080], {%fa6, %fa7};
    bar.sync 0;

    // Step 5a: Pack s_T[64, 64] F32 -> s_Tb[64, 144B] BF16 inside s_aux!
    shr.u32 %r16, %r5, 3;
    and.b32 %r17, %r5, 7;
    mov.u32 %r37, 0;
L_GW64P_PACK_T:
    setp.ge.u32 %p0, %r37, 4;
    @%p0 bra L_GW64P_PACK_T_DONE;
    shl.b32 %r18, %r37, 4; add.u32 %r18, %r18, %r16;
    shl.b32 %r19, %r18, 6; shl.b32 %r20, %r17, 3; add.u32 %r19, %r19, %r20;
    cvt.u64.u32 %rd10, %r19; shl.b64 %rd10, %rd10, 2; add.u64 %rd10, %rd27, %rd10;
    ld.shared.v4.f32 {%f0, %f1, %f2, %f3}, [%rd10 +  0];
    ld.shared.v4.f32 {%f4, %f5, %f6, %f7}, [%rd10 + 16];
    cvt.rn.bf16x2.f32 %pk0, %f1, %f0; cvt.rn.bf16x2.f32 %pk1, %f3, %f2;
    cvt.rn.bf16x2.f32 %pk2, %f5, %f4; cvt.rn.bf16x2.f32 %pk3, %f7, %f6;
    mul.lo.u32 %r21, %r18, 144; shl.b32 %r22, %r17, 4; add.u32 %r21, %r21, %r22;
    cvt.u64.u32 %rd11, %r21; mov.u64 %rd12, s_aux; add.u64 %rd11, %rd12, %rd11;
    st.shared.v4.b32 [%rd11], {%pk0, %pk1, %pk2, %pk3};
    add.u32 %r37, %r37, 1;
    bra L_GW64P_PACK_T;
L_GW64P_PACK_T_DONE:
    bar.sync 0;

    // Step 5b: Scale s_k by beta*exp(G) -> store TRANSPOSED 16B-XOR-swizzled K_tilde^T[128, 64] into s_T (FREE!)
    // For lane (d0 = lane*4): (d0 & 7) is 0 if (lane&1)==0, 4 if (lane&1)==1.
    // Swizzled t-bytes for d0+0,1,2,3 are t_b ^ ((d0&7)+(0, 1, 2, 3))<<4!
    shl.b32 %r22, %r7, 9;              // d0 * 128
    and.b32 %r23, %r7, 1; shl.b32 %r23, %r23, 6; // (d0 & 7) << 4  (0 or 64)
    mov.u32 %r16, %r6;
L_GW64P_KT_LP:
    setp.ge.u32 %p0, %r16, 64;
    @%p0 bra L_GW64P_KT_DONE;
    cvt.u64.u32 %rd16, %r16; shl.b64 %rd16, %rd16, 2;
    add.u64 %rd17, %rd25, %rd16; ld.shared.f32 %f10, [%rd17];
    add.u64 %rd17, %rd26, %rd16; ld.shared.f32 %f11, [%rd17];
    mul.rn.f32 %f10, %f10, 0f3FB8AA3B; ex2.approx.f32 %f10, %f10; mul.rn.f32 %f12, %f10, %f11;
    mul.lo.u32 %r17, %r16, 272; shl.b32 %r18, %r7, 3; add.u32 %r17, %r17, %r18;
    cvt.u64.u32 %rd12, %r17; mov.u64 %rd13, s_k; add.u64 %rd12, %rd13, %rd12;
    ld.shared.v2.b32 {%pk0, %pk1}, [%rd12];
    shl.b32 %r19, %pk0, 16; mov.b32 %f0, %r19; and.b32 %r19, %pk0, 0xFFFF0000; mov.b32 %f1, %r19;
    shl.b32 %r19, %pk1, 16; mov.b32 %f2, %r19; and.b32 %r19, %pk1, 0xFFFF0000; mov.b32 %f3, %r19;
    mul.rn.f32 %f0, %f0, %f12; mul.rn.f32 %f1, %f1, %f12; mul.rn.f32 %f2, %f2, %f12; mul.rn.f32 %f3, %f3, %f12;
    cvt.rn.bf16x2.f32 %pk0, %f1, %f0; cvt.rn.bf16x2.f32 %pk1, %f3, %f2;
    shl.b32 %r20, %r16, 1; xor.b32 %r20, %r20, %r23; // (t*2) ^ ((d0&7)<<4)
    add.u32 %r21, %r22, %r20; cvt.u64.u32 %rd14, %r21; add.u64 %rd14, %rd27, %rd14;
    and.b32 %r19, %pk0, 0xFFFF; st.shared.u16 [%rd14], %r19;
    xor.b32 %r21, %r20, 16; add.u32 %r21, %r22, %r21; add.u32 %r21, %r21, 128; cvt.u64.u32 %rd14, %r21; add.u64 %rd14, %rd27, %rd14;
    shr.u32 %r19, %pk0, 16;     st.shared.u16 [%rd14], %r19;
    xor.b32 %r21, %r20, 32; add.u32 %r21, %r22, %r21; add.u32 %r21, %r21, 256; cvt.u64.u32 %rd14, %r21; add.u64 %rd14, %rd27, %rd14;
    and.b32 %r19, %pk1, 0xFFFF; st.shared.u16 [%rd14], %r19;
    xor.b32 %r21, %r20, 48; add.u32 %r21, %r22, %r21; add.u32 %r21, %r21, 384; cvt.u64.u32 %rd14, %r21; add.u64 %rd14, %rd27, %rd14;
    shr.u32 %r19, %pk1, 16;     st.shared.u16 [%rd14], %r19;
    add.u32 %r16, %r16, 4;
    bra L_GW64P_KT_LP;
L_GW64P_KT_DONE:
    bar.sync 0;

    // Step 6a: W = T @ K_tilde -> scratch + 32768 (0% conflict ld.shared.b32!)
    add.u64 %rd33, %rd7, 32768;
    shl.b32 %r24, %r6, 5;              // n_base = warp * 32
    // Row base in s_T for nt=0: d = n_base + groupID -> byte = d * 128
    add.u32 %r39, %r24, %r8; shl.b32 %r39, %r39, 7;
    cvt.u64.u32 %rd19, %r39; add.u64 %rd19, %rd27, %rd19; // &s_T[n_base+groupID, 0]
    // Pre-swizzle mask for tig*4 ^ (groupID<<4)
    shl.b32 %r40, %r8, 4; shl.b32 %r41, %r9, 2; xor.b32 %r40, %r40, %r41;
    // s_Tb base [groupID, tig*2] (stride 144 B)
    mul.lo.u32 %r27, %r8, 144; shl.b32 %r28, %r9, 2; add.u32 %r27, %r27, %r28;
    cvt.u64.u32 %rd18, %r27; mov.u64 %rd20, s_aux; add.u64 %rd18, %rd20, %rd18;

    mov.u32 %r37, 0;                   // mb = 0..3
L_GW64P_W_MB:
    setp.ge.u32 %p0, %r37, 4;
    @%p0 bra L_GW64P_W_DONE;
    mul.lo.u32 %r38, %r37, 2304; cvt.u64.u32 %rd24, %r38; add.u64 %rd24, %rd18, %rd24;
    mov.f32 %fa0, 0.0; mov.f32 %fa1, 0.0; mov.f32 %fa2, 0.0; mov.f32 %fa3, 0.0;
    mov.f32 %fa4, 0.0; mov.f32 %fa5, 0.0; mov.f32 %fa6, 0.0; mov.f32 %fa7, 0.0;
    mov.f32 %fa8, 0.0; mov.f32 %fa9, 0.0; mov.f32 %fa10, 0.0; mov.f32 %fa11, 0.0;
    mov.f32 %fa12, 0.0; mov.f32 %fa13, 0.0; mov.f32 %fa14, 0.0; mov.f32 %fa15, 0.0;
    ld.shared.b32 %ma0, [%rd24 +    0];
    ld.shared.b32 %ma1, [%rd24 + 1152];
    ld.shared.b32 %ma2, [%rd24 +   16];
    ld.shared.b32 %ma3, [%rd24 + 1168];
    xor.b32 %r41, %r40, 0; cvt.u64.u32 %rd21, %r41; add.u64 %rd21, %rd19, %rd21;
    xor.b32 %r42, %r40, 16; cvt.u64.u32 %rd22, %r42; add.u64 %rd22, %rd19, %rd22;
    ld.shared.b32 %mb0, [%rd21 +    0]; ld.shared.b32 %mb1, [%rd22 +    0];
    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%fa0, %fa1, %fa2, %fa3}, {%ma0, %ma1, %ma2, %ma3}, {%mb0, %mb1}, {%fa0, %fa1, %fa2, %fa3};
    ld.shared.b32 %mb0, [%rd21 + 1024]; ld.shared.b32 %mb1, [%rd22 + 1024];
    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%fa4, %fa5, %fa6, %fa7}, {%ma0, %ma1, %ma2, %ma3}, {%mb0, %mb1}, {%fa4, %fa5, %fa6, %fa7};
    ld.shared.b32 %mb0, [%rd21 + 2048]; ld.shared.b32 %mb1, [%rd22 + 2048];
    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%fa8, %fa9, %fa10, %fa11}, {%ma0, %ma1, %ma2, %ma3}, {%mb0, %mb1}, {%fa8, %fa9, %fa10, %fa11};
    ld.shared.b32 %mb0, [%rd21 + 3072]; ld.shared.b32 %mb1, [%rd22 + 3072];
    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%fa12, %fa13, %fa14, %fa15}, {%ma0, %ma1, %ma2, %ma3}, {%mb0, %mb1}, {%fa12, %fa13, %fa14, %fa15};
    setp.lt.u32 %p1, %r37, 1;
    @%p1 bra L_GW64P_W_ST;
    ld.shared.b32 %ma0, [%rd24 +   32];
    ld.shared.b32 %ma1, [%rd24 + 1184];
    ld.shared.b32 %ma2, [%rd24 +   48];
    ld.shared.b32 %ma3, [%rd24 + 1200];
    xor.b32 %r41, %r40, 32; cvt.u64.u32 %rd21, %r41; add.u64 %rd21, %rd19, %rd21;
    xor.b32 %r42, %r40, 48; cvt.u64.u32 %rd22, %r42; add.u64 %rd22, %rd19, %rd22;
    ld.shared.b32 %mb0, [%rd21 +    0]; ld.shared.b32 %mb1, [%rd22 +    0];
    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%fa0, %fa1, %fa2, %fa3}, {%ma0, %ma1, %ma2, %ma3}, {%mb0, %mb1}, {%fa0, %fa1, %fa2, %fa3};
    ld.shared.b32 %mb0, [%rd21 + 1024]; ld.shared.b32 %mb1, [%rd22 + 1024];
    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%fa4, %fa5, %fa6, %fa7}, {%ma0, %ma1, %ma2, %ma3}, {%mb0, %mb1}, {%fa4, %fa5, %fa6, %fa7};
    ld.shared.b32 %mb0, [%rd21 + 2048]; ld.shared.b32 %mb1, [%rd22 + 2048];
    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%fa8, %fa9, %fa10, %fa11}, {%ma0, %ma1, %ma2, %ma3}, {%mb0, %mb1}, {%fa8, %fa9, %fa10, %fa11};
    ld.shared.b32 %mb0, [%rd21 + 3072]; ld.shared.b32 %mb1, [%rd22 + 3072];
    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%fa12, %fa13, %fa14, %fa15}, {%ma0, %ma1, %ma2, %ma3}, {%mb0, %mb1}, {%fa12, %fa13, %fa14, %fa15};
    setp.lt.u32 %p1, %r37, 2;
    @%p1 bra L_GW64P_W_ST;
    ld.shared.b32 %ma0, [%rd24 +   64];
    ld.shared.b32 %ma1, [%rd24 + 1216];
    ld.shared.b32 %ma2, [%rd24 +   80];
    ld.shared.b32 %ma3, [%rd24 + 1232];
    xor.b32 %r41, %r40, 64; cvt.u64.u32 %rd21, %r41; add.u64 %rd21, %rd19, %rd21;
    xor.b32 %r42, %r40, 80; cvt.u64.u32 %rd22, %r42; add.u64 %rd22, %rd19, %rd22;
    ld.shared.b32 %mb0, [%rd21 +    0]; ld.shared.b32 %mb1, [%rd22 +    0];
    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%fa0, %fa1, %fa2, %fa3}, {%ma0, %ma1, %ma2, %ma3}, {%mb0, %mb1}, {%fa0, %fa1, %fa2, %fa3};
    ld.shared.b32 %mb0, [%rd21 + 1024]; ld.shared.b32 %mb1, [%rd22 + 1024];
    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%fa4, %fa5, %fa6, %fa7}, {%ma0, %ma1, %ma2, %ma3}, {%mb0, %mb1}, {%fa4, %fa5, %fa6, %fa7};
    ld.shared.b32 %mb0, [%rd21 + 2048]; ld.shared.b32 %mb1, [%rd22 + 2048];
    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%fa8, %fa9, %fa10, %fa11}, {%ma0, %ma1, %ma2, %ma3}, {%mb0, %mb1}, {%fa8, %fa9, %fa10, %fa11};
    ld.shared.b32 %mb0, [%rd21 + 3072]; ld.shared.b32 %mb1, [%rd22 + 3072];
    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%fa12, %fa13, %fa14, %fa15}, {%ma0, %ma1, %ma2, %ma3}, {%mb0, %mb1}, {%fa12, %fa13, %fa14, %fa15};
    setp.lt.u32 %p1, %r37, 3;
    @%p1 bra L_GW64P_W_ST;
    ld.shared.b32 %ma0, [%rd24 +   96];
    ld.shared.b32 %ma1, [%rd24 + 1248];
    ld.shared.b32 %ma2, [%rd24 +  112];
    ld.shared.b32 %ma3, [%rd24 + 1264];
    xor.b32 %r41, %r40, 96; cvt.u64.u32 %rd21, %r41; add.u64 %rd21, %rd19, %rd21;
    xor.b32 %r42, %r40, 112; cvt.u64.u32 %rd22, %r42; add.u64 %rd22, %rd19, %rd22;
    ld.shared.b32 %mb0, [%rd21 +    0]; ld.shared.b32 %mb1, [%rd22 +    0];
    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%fa0, %fa1, %fa2, %fa3}, {%ma0, %ma1, %ma2, %ma3}, {%mb0, %mb1}, {%fa0, %fa1, %fa2, %fa3};
    ld.shared.b32 %mb0, [%rd21 + 1024]; ld.shared.b32 %mb1, [%rd22 + 1024];
    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%fa4, %fa5, %fa6, %fa7}, {%ma0, %ma1, %ma2, %ma3}, {%mb0, %mb1}, {%fa4, %fa5, %fa6, %fa7};
    ld.shared.b32 %mb0, [%rd21 + 2048]; ld.shared.b32 %mb1, [%rd22 + 2048];
    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%fa8, %fa9, %fa10, %fa11}, {%ma0, %ma1, %ma2, %ma3}, {%mb0, %mb1}, {%fa8, %fa9, %fa10, %fa11};
    ld.shared.b32 %mb0, [%rd21 + 3072]; ld.shared.b32 %mb1, [%rd22 + 3072];
    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%fa12, %fa13, %fa14, %fa15}, {%ma0, %ma1, %ma2, %ma3}, {%mb0, %mb1}, {%fa12, %fa13, %fa14, %fa15};
L_GW64P_W_ST:
    shl.b32 %r39, %r37, 4; add.u32 %r39, %r39, %r8;
    shl.b32 %r41, %r9, 1; add.u32 %r41, %r24, %r41;
    shl.b32 %r42, %r39, 7; add.u32 %r42, %r42, %r41;
    cvt.u64.u32 %rd30, %r42; shl.b64 %rd30, %rd30, 1; add.u64 %rd30, %rd33, %rd30;
    cvt.rn.bf16x2.f32 %pk0, %fa1, %fa0; st.global.b32 [%rd30 +    0], %pk0;
    cvt.rn.bf16x2.f32 %pk1, %fa3, %fa2; st.global.b32 [%rd30 + 2048], %pk1;
    cvt.rn.bf16x2.f32 %pk0, %fa5, %fa4; st.global.b32 [%rd30 +   16], %pk0;
    cvt.rn.bf16x2.f32 %pk1, %fa7, %fa6; st.global.b32 [%rd30 + 2064], %pk1;
    cvt.rn.bf16x2.f32 %pk0, %fa9, %fa8; st.global.b32 [%rd30 +   32], %pk0;
    cvt.rn.bf16x2.f32 %pk1, %fa11, %fa10; st.global.b32 [%rd30 + 2080], %pk1;
    cvt.rn.bf16x2.f32 %pk0, %fa13, %fa12; st.global.b32 [%rd30 +   48], %pk0;
    cvt.rn.bf16x2.f32 %pk1, %fa15, %fa14; st.global.b32 [%rd30 + 2096], %pk1;
    add.u32 %r37, %r37, 1;
    bra L_GW64P_W_MB;
L_GW64P_W_DONE:
    bar.sync 0;

    // Step 6b: Load V_tilde = beta * V -> transposed 16B-XOR-swizzled into s_T, then U = T @ V_tilde!
    shl.b32 %r22, %r7, 9;
    and.b32 %r23, %r7, 1; shl.b32 %r23, %r23, 6;
    mov.u32 %r16, %r6;
L_GW64P_V_LP:
    setp.ge.u32 %p0, %r16, 64;
    @%p0 bra L_GW64P_V_DONE;
    shl.b32 %r20, %r16, 1; xor.b32 %r20, %r20, %r23;
    setp.lt.u32 %p1, %r16, %r11;
    @!%p1 bra L_GW64P_V_ZERO;
    cvt.u64.u32 %rd16, %r16; shl.b64 %rd16, %rd16, 2; add.u64 %rd17, %rd26, %rd16; ld.shared.f32 %f11, [%rd17];
    add.u32 %r19, %r10, %r16; mul.lo.u32 %r19, %r19, %r51; add.u32 %r19, %r19, %r53;
    shl.b32 %r17, %r2, 7; add.u32 %r19, %r19, %r17;
    shl.b32 %r18, %r7, 2; add.u32 %r19, %r19, %r18;
    cvt.u64.u32 %rd15, %r19; shl.b64 %rd15, %rd15, 2; add.u64 %rd15, %rd0, %rd15;
    ld.global.nc.v4.f32 {%f4, %f5, %f6, %f7}, [%rd15];
    mul.rn.f32 %f4, %f4, %f11; mul.rn.f32 %f5, %f5, %f11; mul.rn.f32 %f6, %f6, %f11; mul.rn.f32 %f7, %f7, %f11;
    cvt.rn.bf16x2.f32 %pk0, %f5, %f4; cvt.rn.bf16x2.f32 %pk1, %f7, %f6;
    bra L_GW64P_V_ST;
L_GW64P_V_ZERO:
    mov.b32 %pk0, 0; mov.b32 %pk1, 0;
L_GW64P_V_ST:
    add.u32 %r21, %r22, %r20; cvt.u64.u32 %rd14, %r21; add.u64 %rd14, %rd27, %rd14;
    and.b32 %r19, %pk0, 0xFFFF; st.shared.u16 [%rd14], %r19;
    xor.b32 %r21, %r20, 16; add.u32 %r21, %r22, %r21; add.u32 %r21, %r21, 128; cvt.u64.u32 %rd14, %r21; add.u64 %rd14, %rd27, %rd14;
    shr.u32 %r19, %pk0, 16;     st.shared.u16 [%rd14], %r19;
    xor.b32 %r21, %r20, 32; add.u32 %r21, %r22, %r21; add.u32 %r21, %r21, 256; cvt.u64.u32 %rd14, %r21; add.u64 %rd14, %rd27, %rd14;
    and.b32 %r19, %pk1, 0xFFFF; st.shared.u16 [%rd14], %r19;
    xor.b32 %r21, %r20, 48; add.u32 %r21, %r22, %r21; add.u32 %r21, %r21, 384; cvt.u64.u32 %rd14, %r21; add.u64 %rd14, %rd27, %rd14;
    shr.u32 %r19, %pk1, 16;     st.shared.u16 [%rd14], %r19;
    add.u32 %r16, %r16, 4;
    bra L_GW64P_V_LP;
L_GW64P_V_DONE:
    bar.sync 0;

    add.u64 %rd33, %rd7, 49152;
    shl.b32 %r24, %r6, 5;              // n_base = warp * 32
    // Row base in s_T for nt=0: d = n_base + groupID -> byte = d * 128
    add.u32 %r39, %r24, %r8; shl.b32 %r39, %r39, 7;
    cvt.u64.u32 %rd19, %r39; add.u64 %rd19, %rd27, %rd19; // &s_T[n_base+groupID, 0]
    // Pre-swizzle mask for tig*4 ^ (groupID<<4)
    shl.b32 %r40, %r8, 4; shl.b32 %r41, %r9, 2; xor.b32 %r40, %r40, %r41;
    // s_Tb base [groupID, tig*2] (stride 144 B)
    mul.lo.u32 %r27, %r8, 144; shl.b32 %r28, %r9, 2; add.u32 %r27, %r27, %r28;
    cvt.u64.u32 %rd18, %r27; mov.u64 %rd20, s_aux; add.u64 %rd18, %rd20, %rd18;

    mov.u32 %r37, 0;                   // mb = 0..3
L_GW64P_U_MB:
    setp.ge.u32 %p0, %r37, 4;
    @%p0 bra L_GW64P_U_DONE;
    mul.lo.u32 %r38, %r37, 2304; cvt.u64.u32 %rd24, %r38; add.u64 %rd24, %rd18, %rd24;
    mov.f32 %fa0, 0.0; mov.f32 %fa1, 0.0; mov.f32 %fa2, 0.0; mov.f32 %fa3, 0.0;
    mov.f32 %fa4, 0.0; mov.f32 %fa5, 0.0; mov.f32 %fa6, 0.0; mov.f32 %fa7, 0.0;
    mov.f32 %fa8, 0.0; mov.f32 %fa9, 0.0; mov.f32 %fa10, 0.0; mov.f32 %fa11, 0.0;
    mov.f32 %fa12, 0.0; mov.f32 %fa13, 0.0; mov.f32 %fa14, 0.0; mov.f32 %fa15, 0.0;
    ld.shared.b32 %ma0, [%rd24 +    0];
    ld.shared.b32 %ma1, [%rd24 + 1152];
    ld.shared.b32 %ma2, [%rd24 +   16];
    ld.shared.b32 %ma3, [%rd24 + 1168];
    xor.b32 %r41, %r40, 0; cvt.u64.u32 %rd21, %r41; add.u64 %rd21, %rd19, %rd21;
    xor.b32 %r42, %r40, 16; cvt.u64.u32 %rd22, %r42; add.u64 %rd22, %rd19, %rd22;
    ld.shared.b32 %mb0, [%rd21 +    0]; ld.shared.b32 %mb1, [%rd22 +    0];
    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%fa0, %fa1, %fa2, %fa3}, {%ma0, %ma1, %ma2, %ma3}, {%mb0, %mb1}, {%fa0, %fa1, %fa2, %fa3};
    ld.shared.b32 %mb0, [%rd21 + 1024]; ld.shared.b32 %mb1, [%rd22 + 1024];
    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%fa4, %fa5, %fa6, %fa7}, {%ma0, %ma1, %ma2, %ma3}, {%mb0, %mb1}, {%fa4, %fa5, %fa6, %fa7};
    ld.shared.b32 %mb0, [%rd21 + 2048]; ld.shared.b32 %mb1, [%rd22 + 2048];
    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%fa8, %fa9, %fa10, %fa11}, {%ma0, %ma1, %ma2, %ma3}, {%mb0, %mb1}, {%fa8, %fa9, %fa10, %fa11};
    ld.shared.b32 %mb0, [%rd21 + 3072]; ld.shared.b32 %mb1, [%rd22 + 3072];
    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%fa12, %fa13, %fa14, %fa15}, {%ma0, %ma1, %ma2, %ma3}, {%mb0, %mb1}, {%fa12, %fa13, %fa14, %fa15};
    setp.lt.u32 %p1, %r37, 1;
    @%p1 bra L_GW64P_U_ST;
    ld.shared.b32 %ma0, [%rd24 +   32];
    ld.shared.b32 %ma1, [%rd24 + 1184];
    ld.shared.b32 %ma2, [%rd24 +   48];
    ld.shared.b32 %ma3, [%rd24 + 1200];
    xor.b32 %r41, %r40, 32; cvt.u64.u32 %rd21, %r41; add.u64 %rd21, %rd19, %rd21;
    xor.b32 %r42, %r40, 48; cvt.u64.u32 %rd22, %r42; add.u64 %rd22, %rd19, %rd22;
    ld.shared.b32 %mb0, [%rd21 +    0]; ld.shared.b32 %mb1, [%rd22 +    0];
    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%fa0, %fa1, %fa2, %fa3}, {%ma0, %ma1, %ma2, %ma3}, {%mb0, %mb1}, {%fa0, %fa1, %fa2, %fa3};
    ld.shared.b32 %mb0, [%rd21 + 1024]; ld.shared.b32 %mb1, [%rd22 + 1024];
    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%fa4, %fa5, %fa6, %fa7}, {%ma0, %ma1, %ma2, %ma3}, {%mb0, %mb1}, {%fa4, %fa5, %fa6, %fa7};
    ld.shared.b32 %mb0, [%rd21 + 2048]; ld.shared.b32 %mb1, [%rd22 + 2048];
    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%fa8, %fa9, %fa10, %fa11}, {%ma0, %ma1, %ma2, %ma3}, {%mb0, %mb1}, {%fa8, %fa9, %fa10, %fa11};
    ld.shared.b32 %mb0, [%rd21 + 3072]; ld.shared.b32 %mb1, [%rd22 + 3072];
    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%fa12, %fa13, %fa14, %fa15}, {%ma0, %ma1, %ma2, %ma3}, {%mb0, %mb1}, {%fa12, %fa13, %fa14, %fa15};
    setp.lt.u32 %p1, %r37, 2;
    @%p1 bra L_GW64P_U_ST;
    ld.shared.b32 %ma0, [%rd24 +   64];
    ld.shared.b32 %ma1, [%rd24 + 1216];
    ld.shared.b32 %ma2, [%rd24 +   80];
    ld.shared.b32 %ma3, [%rd24 + 1232];
    xor.b32 %r41, %r40, 64; cvt.u64.u32 %rd21, %r41; add.u64 %rd21, %rd19, %rd21;
    xor.b32 %r42, %r40, 80; cvt.u64.u32 %rd22, %r42; add.u64 %rd22, %rd19, %rd22;
    ld.shared.b32 %mb0, [%rd21 +    0]; ld.shared.b32 %mb1, [%rd22 +    0];
    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%fa0, %fa1, %fa2, %fa3}, {%ma0, %ma1, %ma2, %ma3}, {%mb0, %mb1}, {%fa0, %fa1, %fa2, %fa3};
    ld.shared.b32 %mb0, [%rd21 + 1024]; ld.shared.b32 %mb1, [%rd22 + 1024];
    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%fa4, %fa5, %fa6, %fa7}, {%ma0, %ma1, %ma2, %ma3}, {%mb0, %mb1}, {%fa4, %fa5, %fa6, %fa7};
    ld.shared.b32 %mb0, [%rd21 + 2048]; ld.shared.b32 %mb1, [%rd22 + 2048];
    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%fa8, %fa9, %fa10, %fa11}, {%ma0, %ma1, %ma2, %ma3}, {%mb0, %mb1}, {%fa8, %fa9, %fa10, %fa11};
    ld.shared.b32 %mb0, [%rd21 + 3072]; ld.shared.b32 %mb1, [%rd22 + 3072];
    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%fa12, %fa13, %fa14, %fa15}, {%ma0, %ma1, %ma2, %ma3}, {%mb0, %mb1}, {%fa12, %fa13, %fa14, %fa15};
    setp.lt.u32 %p1, %r37, 3;
    @%p1 bra L_GW64P_U_ST;
    ld.shared.b32 %ma0, [%rd24 +   96];
    ld.shared.b32 %ma1, [%rd24 + 1248];
    ld.shared.b32 %ma2, [%rd24 +  112];
    ld.shared.b32 %ma3, [%rd24 + 1264];
    xor.b32 %r41, %r40, 96; cvt.u64.u32 %rd21, %r41; add.u64 %rd21, %rd19, %rd21;
    xor.b32 %r42, %r40, 112; cvt.u64.u32 %rd22, %r42; add.u64 %rd22, %rd19, %rd22;
    ld.shared.b32 %mb0, [%rd21 +    0]; ld.shared.b32 %mb1, [%rd22 +    0];
    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%fa0, %fa1, %fa2, %fa3}, {%ma0, %ma1, %ma2, %ma3}, {%mb0, %mb1}, {%fa0, %fa1, %fa2, %fa3};
    ld.shared.b32 %mb0, [%rd21 + 1024]; ld.shared.b32 %mb1, [%rd22 + 1024];
    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%fa4, %fa5, %fa6, %fa7}, {%ma0, %ma1, %ma2, %ma3}, {%mb0, %mb1}, {%fa4, %fa5, %fa6, %fa7};
    ld.shared.b32 %mb0, [%rd21 + 2048]; ld.shared.b32 %mb1, [%rd22 + 2048];
    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%fa8, %fa9, %fa10, %fa11}, {%ma0, %ma1, %ma2, %ma3}, {%mb0, %mb1}, {%fa8, %fa9, %fa10, %fa11};
    ld.shared.b32 %mb0, [%rd21 + 3072]; ld.shared.b32 %mb1, [%rd22 + 3072];
    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%fa12, %fa13, %fa14, %fa15}, {%ma0, %ma1, %ma2, %ma3}, {%mb0, %mb1}, {%fa12, %fa13, %fa14, %fa15};
L_GW64P_U_ST:
    shl.b32 %r39, %r37, 4; add.u32 %r39, %r39, %r8;
    shl.b32 %r41, %r9, 1; add.u32 %r41, %r24, %r41;
    shl.b32 %r42, %r39, 7; add.u32 %r42, %r42, %r41;
    cvt.u64.u32 %rd30, %r42; shl.b64 %rd30, %rd30, 1; add.u64 %rd30, %rd33, %rd30;
    cvt.rn.bf16x2.f32 %pk0, %fa1, %fa0; st.global.b32 [%rd30 +    0], %pk0;
    cvt.rn.bf16x2.f32 %pk1, %fa3, %fa2; st.global.b32 [%rd30 + 2048], %pk1;
    cvt.rn.bf16x2.f32 %pk0, %fa5, %fa4; st.global.b32 [%rd30 +   16], %pk0;
    cvt.rn.bf16x2.f32 %pk1, %fa7, %fa6; st.global.b32 [%rd30 + 2064], %pk1;
    cvt.rn.bf16x2.f32 %pk0, %fa9, %fa8; st.global.b32 [%rd30 +   32], %pk0;
    cvt.rn.bf16x2.f32 %pk1, %fa11, %fa10; st.global.b32 [%rd30 + 2080], %pk1;
    cvt.rn.bf16x2.f32 %pk0, %fa13, %fa12; st.global.b32 [%rd30 +   48], %pk0;
    cvt.rn.bf16x2.f32 %pk1, %fa15, %fa14; st.global.b32 [%rd30 + 2096], %pk1;
    add.u32 %r37, %r37, 1;
    bra L_GW64P_U_MB;
L_GW64P_U_DONE:

L_GW64P_EXIT:
    ret;
}


// ============================================================================
// gdn_chunk64_wy_scan_gen_f32
// Chunk-64 (C=64) Inter-Chunk BF16 Tensor Core State Scan v2 (46.0 KiB SMEM!).
// Unified %fa<16> regs + pre-transposed XOR-swizzled K_hat^T -> 0% bank conflicts!
// Grid: (32 /* v_head */, 4 /* v_tile */, 1), Block: (128, 1, 1).
// ============================================================================
.visible .entry gdn_chunk64_wy_scan_gen_f32(
    .param .u64 p_scratch,
    .param .u64 p_decay,
    .param .u64 p_state,
    .param .u64 p_out,
    .param .u32 p_M,
    .param .u32 p_n_chunks,
    .param .u32 p_state_bf16,
    .param .u32 p_nv
)
{
    .shared .align 16 .f32 s_S[4096];
    .shared .align 16 .b8  s_Sb[8704];
    .shared .align 16 .b8  s_Db[4608];
    .shared .align 16 .b8  s_A[17408];

    .reg .pred %p<8>, %p_bf16;
    .reg .u32 %r<48>;
    .reg .u64 %rd<38>;
    .reg .f32 %f<10>, %fa<16>;
    .reg .b32 %ma<8>, %mb<4>, %pk<4>;

    ld.param.u64 %rd0, [p_scratch];
    ld.param.u64 %rd1, [p_decay];
    ld.param.u64 %rd2, [p_state];
    ld.param.u64 %rd3, [p_out];
    ld.param.u32 %r0,  [p_M];
    ld.param.u32 %r1,  [p_n_chunks];
    ld.param.u32 %r45, [p_state_bf16];
    ld.param.u32 %r46, [p_nv];
    shl.b32 %r47, %r46, 7;             // v_dim = nv * 128
    setp.ne.u32 %p_bf16, %r45, 0;

    mov.u32 %r2, %ctaid.x;
    mov.u32 %r3, %ctaid.y;
    mov.u32 %r4, %tid.x;
    shr.u32 %r5, %r4, 5;
    and.b32 %r6, %r4, 31;
    shr.u32 %r7, %r6, 2;
    and.b32 %r8, %r6, 3;
    shl.b32 %r9, %r3, 5;

    and.b32 %r10, %r4, 7; shl.b32 %r10, %r10, 2;
    shr.u32 %r11, %r4, 3;
    shl.b32 %r12, %r2, 14; shl.b32 %r13, %r11, 7; add.u32 %r12, %r12, %r13;
    add.u32 %r12, %r12, %r9; add.u32 %r12, %r12, %r10;
    cvt.u64.u32 %rd4, %r12;
    @!%p_bf16 shl.b64 %rd4, %rd4, 2;
    @%p_bf16  shl.b64 %rd4, %rd4, 1;
    add.u64 %rd4, %rd2, %rd4;

    shl.b32 %r14, %r11, 5; add.u32 %r14, %r14, %r10;
    cvt.u64.u32 %rd5, %r14; shl.b64 %rd5, %rd5, 2;
    mov.u64 %rd6, s_S; add.u64 %rd6, %rd6, %rd5;

    mul.lo.u32 %r14, %r10, 272; shl.b32 %r15, %r11, 1; add.u32 %r14, %r14, %r15;
    cvt.u64.u32 %rd30, %r14; mov.u64 %rd31, s_Sb; add.u64 %rd30, %rd31, %rd30;

    mov.u64 %rd7, %rd4;
    mov.u64 %rd8, %rd6;
    mov.u32 %r15, 0;
    @%p_bf16 bra L_GW64S_LDS_B16;
L_GW64S_LDS:
    ld.global.v4.f32 {%f0, %f1, %f2, %f3}, [%rd7];
    st.shared.v4.f32 [%rd8], {%f0, %f1, %f2, %f3};
    cvt.rn.bf16x2.f32 %pk0, %f1, %f0;
    cvt.rn.bf16x2.f32 %pk1, %f3, %f2;
    and.b32 %r20, %pk0, 0xFFFF; st.shared.u16 [%rd30 +   0], %r20;
    shr.u32 %r20, %pk0, 16;     st.shared.u16 [%rd30 + 272], %r20;
    and.b32 %r20, %pk1, 0xFFFF; st.shared.u16 [%rd30 + 544], %r20;
    shr.u32 %r20, %pk1, 16;     st.shared.u16 [%rd30 + 816], %r20;
    add.u64 %rd7, %rd7, 8192;
    add.u64 %rd8, %rd8, 2048;
    add.u64 %rd30, %rd30, 32;
    add.u32 %r15, %r15, 1; setp.lt.u32 %p0, %r15, 8; @%p0 bra L_GW64S_LDS;
    bra L_GW64S_LDS_DONE;
L_GW64S_LDS_B16:
    ld.global.v2.b32 {%pk0, %pk1}, [%rd7];
    shl.b32 %r20, %pk0, 16; mov.b32 %f0, %r20; and.b32 %r20, %pk0, 0xFFFF0000; mov.b32 %f1, %r20;
    shl.b32 %r20, %pk1, 16; mov.b32 %f2, %r20; and.b32 %r20, %pk1, 0xFFFF0000; mov.b32 %f3, %r20;
    st.shared.v4.f32 [%rd8], {%f0, %f1, %f2, %f3};
    and.b32 %r20, %pk0, 0xFFFF; st.shared.u16 [%rd30 +   0], %r20;
    shr.u32 %r20, %pk0, 16;     st.shared.u16 [%rd30 + 272], %r20;
    and.b32 %r20, %pk1, 0xFFFF; st.shared.u16 [%rd30 + 544], %r20;
    shr.u32 %r20, %pk1, 16;     st.shared.u16 [%rd30 + 816], %r20;
    add.u64 %rd7, %rd7, 4096;
    add.u64 %rd8, %rd8, 2048;
    add.u64 %rd30, %rd30, 32;
    add.u32 %r15, %r15, 1; setp.lt.u32 %p0, %r15, 8; @%p0 bra L_GW64S_LDS_B16;
L_GW64S_LDS_DONE:
    bar.sync 0;

    shr.u32 %r16, %r5, 1;
    and.b32 %r17, %r5, 1;
    shl.b32 %r18, %r16, 5;
    shl.b32 %r19, %r17, 4;

    add.u32 %r20, %r18, %r7; mul.lo.u32 %r20, %r20, 272; shl.b32 %r21, %r8, 2; add.u32 %r20, %r20, %r21;
    cvt.u64.u32 %rd9, %r20; mov.u64 %rd10, s_A; add.u64 %rd9, %rd10, %rd9;
    add.u32 %r20, %r19, %r7; mul.lo.u32 %r22, %r20, 272; add.u32 %r22, %r22, %r21;
    cvt.u64.u32 %rd11, %r22; mov.u64 %rd12, s_Sb; add.u64 %rd11, %rd12, %rd11;

    add.u32 %r20, %r18, %r7; mul.lo.u32 %r20, %r20, 144; add.u32 %r20, %r20, %r21;
    cvt.u64.u32 %rd13, %r20; add.u64 %rd13, %rd10, %rd13;
    add.u32 %r20, %r19, %r7; mul.lo.u32 %r22, %r20, 144; add.u32 %r22, %r22, %r21;
    cvt.u64.u32 %rd14, %r22; mov.u64 %rd15, s_Db; add.u64 %rd14, %rd15, %rd14;

    add.u32 %r24, %r18, %r7;
    shl.b32 %r25, %r8, 1; add.u32 %r25, %r19, %r25;
    mul.lo.u32 %r26, %r25, 144; shl.b32 %r27, %r24, 1; add.u32 %r26, %r26, %r27;
    cvt.u64.u32 %rd17, %r26; add.u64 %rd17, %rd15, %rd17;

    // 16384B [64, 128] cp.async offsets
    shr.u32 %r26, %r4, 4;
    and.b32 %r27, %r4, 15; shl.b32 %r27, %r27, 4;
    shl.b32 %r29, %r26, 8; add.u32 %r29, %r29, %r27; cvt.u64.u32 %rd18, %r29;
    mul.lo.u32 %r29, %r26, 272; add.u32 %r29, %r29, %r27; cvt.u64.u32 %rd19, %r29; add.u64 %rd19, %rd10, %rd19;

    // 8192B [64, 64] M_intra AND 16384B [128, 64] K_hat^T cp.async offsets!
    shr.u32 %r26, %r4, 3;              // m_r / kr0 (0..15)
    and.b32 %r27, %r4, 7;              // kc16 (0..7)
    shl.b32 %r29, %r27, 4;             // col_b (0..112)
    shl.b32 %r30, %r26, 7; add.u32 %r31, %r30, %r29; cvt.u64.u32 %rd32, %r31; // gmem off (128B/row!)
    mul.lo.u32 %r31, %r26, 144; add.u32 %r31, %r31, %r29; cvt.u64.u32 %rd33, %r31; add.u64 %rd33, %rd10, %rd33; // smem M_intra
    // 16B XOR swizzled smem off for K_hat^T[128, 64]: kr0*128 + ((kc16 ^ (kr0&7)) << 4)
    and.b32 %r31, %r26, 7; xor.b32 %r31, %r27, %r31; shl.b32 %r31, %r31, 4; add.u32 %r31, %r30, %r31;
    cvt.u64.u32 %rd35, %r31; add.u64 %rd35, %rd10, %rd35;

    mov.u64 %rd34, s_S;

    mov.u32 %r28, 0;
L_GW64S_CHUNK:
    setp.ge.u32 %p0, %r28, %r1;
    @%p0 bra L_GW64S_STORE_S;

    mul.lo.u32 %r29, %r28, %r46; add.u32 %r29, %r29, %r2;
    mul.wide.u32 %rd20, %r29, 73728; add.u64 %rd20, %rd0, %rd20;

    // 2a. Load W[64, 128] -> s_A
    add.u64 %rd21, %rd20, 32768; add.u64 %rd21, %rd21, %rd18;
    cp.async.cg.shared.global [%rd19 +     0], [%rd21 +     0], 16;
    cp.async.cg.shared.global [%rd19 +  2176], [%rd21 +  2048], 16;
    cp.async.cg.shared.global [%rd19 +  4352], [%rd21 +  4096], 16;
    cp.async.cg.shared.global [%rd19 +  6528], [%rd21 +  6144], 16;
    cp.async.cg.shared.global [%rd19 +  8704], [%rd21 +  8192], 16;
    cp.async.cg.shared.global [%rd19 + 10880], [%rd21 + 10240], 16;
    cp.async.cg.shared.global [%rd19 + 13056], [%rd21 + 12288], 16;
    cp.async.cg.shared.global [%rd19 + 15232], [%rd21 + 14336], 16;
    cp.async.commit_group;
    cp.async.wait_group 0; bar.sync 0;

    // 2b. Delta = U - W @ S -> s_Db[v, t], OVERLAPPING cp.async Q_hat behind U-WS!
    mov.u64 %rd21, %rd9;
    mov.u64 %rd22, %rd11;
    mov.f32 %fa0, 0.0; mov.f32 %fa1, 0.0; mov.f32 %fa2, 0.0; mov.f32 %fa3, 0.0; mov.f32 %fa4, 0.0; mov.f32 %fa5, 0.0; mov.f32 %fa6, 0.0; mov.f32 %fa7, 0.0; mov.f32 %fa8, 0.0; mov.f32 %fa9, 0.0; mov.f32 %fa10, 0.0; mov.f32 %fa11, 0.0; mov.f32 %fa12, 0.0; mov.f32 %fa13, 0.0; mov.f32 %fa14, 0.0; mov.f32 %fa15, 0.0;
    mov.u32 %r30, 0;
L_GW64S_WS:
    ld.shared.b32 %mb0, [%rd22 +    0]; ld.shared.b32 %mb1, [%rd22 +   16];
    ld.shared.b32 %mb2, [%rd22 + 2176]; ld.shared.b32 %mb3, [%rd22 + 2192];
    ld.shared.b32 %ma0, [%rd21 +    0]; ld.shared.b32 %ma1, [%rd21 + 2176];
    ld.shared.b32 %ma2, [%rd21 +   16]; ld.shared.b32 %ma3, [%rd21 + 2192];
    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%fa0, %fa1, %fa2, %fa3}, {%ma0, %ma1, %ma2, %ma3}, {%mb0, %mb1}, {%fa0, %fa1, %fa2, %fa3};
    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%fa4, %fa5, %fa6, %fa7}, {%ma0, %ma1, %ma2, %ma3}, {%mb2, %mb3}, {%fa4, %fa5, %fa6, %fa7};
    ld.shared.b32 %ma0, [%rd21 + 4352]; ld.shared.b32 %ma1, [%rd21 + 6528];
    ld.shared.b32 %ma2, [%rd21 + 4368]; ld.shared.b32 %ma3, [%rd21 + 6544];
    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%fa8, %fa9, %fa10, %fa11}, {%ma0, %ma1, %ma2, %ma3}, {%mb0, %mb1}, {%fa8, %fa9, %fa10, %fa11};
    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%fa12, %fa13, %fa14, %fa15}, {%ma0, %ma1, %ma2, %ma3}, {%mb2, %mb3}, {%fa12, %fa13, %fa14, %fa15};
    add.u64 %rd21, %rd21, 32;
    add.u64 %rd22, %rd22, 32;
    add.u32 %r30, %r30, 1; setp.lt.u32 %p1, %r30, 8; @%p1 bra L_GW64S_WS;
    bar.sync 0;
    // 2c. Issue cp.async Q_hat[64, 128] -> s_A NOW (overlaps 100% behind U load + s_Db write!)
    add.u64 %rd21, %rd20, %rd18;
    cp.async.cg.shared.global [%rd19 +     0], [%rd21 +     0], 16;
    cp.async.cg.shared.global [%rd19 +  2176], [%rd21 +  2048], 16;
    cp.async.cg.shared.global [%rd19 +  4352], [%rd21 +  4096], 16;
    cp.async.cg.shared.global [%rd19 +  6528], [%rd21 +  6144], 16;
    cp.async.cg.shared.global [%rd19 +  8704], [%rd21 +  8192], 16;
    cp.async.cg.shared.global [%rd19 + 10880], [%rd21 + 10240], 16;
    cp.async.cg.shared.global [%rd19 + 13056], [%rd21 + 12288], 16;
    cp.async.cg.shared.global [%rd19 + 15232], [%rd21 + 14336], 16;
    cp.async.commit_group;
    shl.b32 %r31, %r24, 7; add.u32 %r31, %r31, %r9; add.u32 %r31, %r31, %r25;
    cvt.u64.u32 %rd23, %r31; shl.b64 %rd23, %rd23, 1; add.u64 %rd23, %rd20, %rd23; add.u64 %rd23, %rd23, 49152;
    ld.global.nc.b32 %pk0, [%rd23 +    0];
    ld.global.nc.b32 %pk1, [%rd23 + 2048];
    ld.global.nc.b32 %pk2, [%rd23 +   16];
    ld.global.nc.b32 %pk3, [%rd23 + 2064];
    shl.b32 %r32, %pk0, 16; mov.b32 %f0, %r32; sub.rn.f32 %fa0, %f0, %fa0;
    and.b32 %r32, %pk0, 0xFFFF0000; mov.b32 %f1, %r32; sub.rn.f32 %fa1, %f1, %fa1;
    shl.b32 %r32, %pk1, 16; mov.b32 %f2, %r32; sub.rn.f32 %fa2, %f2, %fa2;
    and.b32 %r32, %pk1, 0xFFFF0000; mov.b32 %f3, %r32; sub.rn.f32 %fa3, %f3, %fa3;
    shl.b32 %r32, %pk2, 16; mov.b32 %f4, %r32; sub.rn.f32 %fa4, %f4, %fa4;
    and.b32 %r32, %pk2, 0xFFFF0000; mov.b32 %f5, %r32; sub.rn.f32 %fa5, %f5, %fa5;
    shl.b32 %r32, %pk3, 16; mov.b32 %f6, %r32; sub.rn.f32 %fa6, %f6, %fa6;
    and.b32 %r32, %pk3, 0xFFFF0000; mov.b32 %f7, %r32; sub.rn.f32 %fa7, %f7, %fa7;
    cvt.rn.bf16x2.f32 %pk0, %fa1, %fa0;
    cvt.rn.bf16x2.f32 %pk1, %fa3, %fa2;
    cvt.rn.bf16x2.f32 %pk2, %fa5, %fa4;
    cvt.rn.bf16x2.f32 %pk3, %fa7, %fa6;
    and.b32 %r32, %pk0, 0xFFFF; st.shared.u16 [%rd17 +    0], %r32;
    shr.u32 %r32, %pk0, 16;     st.shared.u16 [%rd17 +  144], %r32;
    and.b32 %r32, %pk1, 0xFFFF; st.shared.u16 [%rd17 +   16], %r32;
    shr.u32 %r32, %pk1, 16;     st.shared.u16 [%rd17 +  160], %r32;
    and.b32 %r32, %pk2, 0xFFFF; st.shared.u16 [%rd17 + 1152], %r32;
    shr.u32 %r32, %pk2, 16;     st.shared.u16 [%rd17 + 1296], %r32;
    and.b32 %r32, %pk3, 0xFFFF; st.shared.u16 [%rd17 + 1168], %r32;
    shr.u32 %r32, %pk3, 16;     st.shared.u16 [%rd17 + 1312], %r32;
    ld.global.nc.b32 %pk0, [%rd23 + 4096];
    ld.global.nc.b32 %pk1, [%rd23 + 6144];
    ld.global.nc.b32 %pk2, [%rd23 + 4112];
    ld.global.nc.b32 %pk3, [%rd23 + 6160];
    shl.b32 %r32, %pk0, 16; mov.b32 %f0, %r32; sub.rn.f32 %fa8, %f0, %fa8;
    and.b32 %r32, %pk0, 0xFFFF0000; mov.b32 %f1, %r32; sub.rn.f32 %fa9, %f1, %fa9;
    shl.b32 %r32, %pk1, 16; mov.b32 %f2, %r32; sub.rn.f32 %fa10, %f2, %fa10;
    and.b32 %r32, %pk1, 0xFFFF0000; mov.b32 %f3, %r32; sub.rn.f32 %fa11, %f3, %fa11;
    shl.b32 %r32, %pk2, 16; mov.b32 %f4, %r32; sub.rn.f32 %fa12, %f4, %fa12;
    and.b32 %r32, %pk2, 0xFFFF0000; mov.b32 %f5, %r32; sub.rn.f32 %fa13, %f5, %fa13;
    shl.b32 %r32, %pk3, 16; mov.b32 %f6, %r32; sub.rn.f32 %fa14, %f6, %fa14;
    and.b32 %r32, %pk3, 0xFFFF0000; mov.b32 %f7, %r32; sub.rn.f32 %fa15, %f7, %fa15;
    cvt.rn.bf16x2.f32 %pk0, %fa9, %fa8;
    cvt.rn.bf16x2.f32 %pk1, %fa11, %fa10;
    cvt.rn.bf16x2.f32 %pk2, %fa13, %fa12;
    cvt.rn.bf16x2.f32 %pk3, %fa15, %fa14;
    and.b32 %r32, %pk0, 0xFFFF; st.shared.u16 [%rd17 +   32], %r32;
    shr.u32 %r32, %pk0, 16;     st.shared.u16 [%rd17 +  176], %r32;
    and.b32 %r32, %pk1, 0xFFFF; st.shared.u16 [%rd17 +   48], %r32;
    shr.u32 %r32, %pk1, 16;     st.shared.u16 [%rd17 +  192], %r32;
    and.b32 %r32, %pk2, 0xFFFF; st.shared.u16 [%rd17 + 1184], %r32;
    shr.u32 %r32, %pk2, 16;     st.shared.u16 [%rd17 + 1328], %r32;
    and.b32 %r32, %pk3, 0xFFFF; st.shared.u16 [%rd17 + 1200], %r32;
    shr.u32 %r32, %pk3, 16;     st.shared.u16 [%rd17 + 1344], %r32;
    cp.async.wait_group 0;
    bar.sync 0;

    // 2d. O_inter = Q_hat @ S -> %fa0..15
    mov.u64 %rd21, %rd9;
    mov.u64 %rd22, %rd11;
    mov.f32 %fa0, 0.0; mov.f32 %fa1, 0.0; mov.f32 %fa2, 0.0; mov.f32 %fa3, 0.0; mov.f32 %fa4, 0.0; mov.f32 %fa5, 0.0; mov.f32 %fa6, 0.0; mov.f32 %fa7, 0.0; mov.f32 %fa8, 0.0; mov.f32 %fa9, 0.0; mov.f32 %fa10, 0.0; mov.f32 %fa11, 0.0; mov.f32 %fa12, 0.0; mov.f32 %fa13, 0.0; mov.f32 %fa14, 0.0; mov.f32 %fa15, 0.0;
    mov.u32 %r30, 0;
L_GW64S_QS:
    ld.shared.b32 %mb0, [%rd22 +    0]; ld.shared.b32 %mb1, [%rd22 +   16];
    ld.shared.b32 %mb2, [%rd22 + 2176]; ld.shared.b32 %mb3, [%rd22 + 2192];
    ld.shared.b32 %ma0, [%rd21 +    0]; ld.shared.b32 %ma1, [%rd21 + 2176];
    ld.shared.b32 %ma2, [%rd21 +   16]; ld.shared.b32 %ma3, [%rd21 + 2192];
    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%fa0, %fa1, %fa2, %fa3}, {%ma0, %ma1, %ma2, %ma3}, {%mb0, %mb1}, {%fa0, %fa1, %fa2, %fa3};
    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%fa4, %fa5, %fa6, %fa7}, {%ma0, %ma1, %ma2, %ma3}, {%mb2, %mb3}, {%fa4, %fa5, %fa6, %fa7};
    ld.shared.b32 %ma0, [%rd21 + 4352]; ld.shared.b32 %ma1, [%rd21 + 6528];
    ld.shared.b32 %ma2, [%rd21 + 4368]; ld.shared.b32 %ma3, [%rd21 + 6544];
    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%fa8, %fa9, %fa10, %fa11}, {%ma0, %ma1, %ma2, %ma3}, {%mb0, %mb1}, {%fa8, %fa9, %fa10, %fa11};
    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%fa12, %fa13, %fa14, %fa15}, {%ma0, %ma1, %ma2, %ma3}, {%mb2, %mb3}, {%fa12, %fa13, %fa14, %fa15};
    add.u64 %rd21, %rd21, 32;
    add.u64 %rd22, %rd22, 32;
    add.u32 %r30, %r30, 1; setp.lt.u32 %p1, %r30, 8; @%p1 bra L_GW64S_QS;
    bar.sync 0;

    // 2e. Load M_intra[64, 64] -> s_A
    add.u64 %rd21, %rd20, 65536; add.u64 %rd21, %rd21, %rd32;
    cp.async.cg.shared.global [%rd33 +     0], [%rd21 +     0], 16;
    cp.async.cg.shared.global [%rd33 +  2304], [%rd21 +  2048], 16;
    cp.async.cg.shared.global [%rd33 +  4608], [%rd21 +  4096], 16;
    cp.async.cg.shared.global [%rd33 +  6912], [%rd21 +  6144], 16;
    cp.async.commit_group; cp.async.wait_group 0; bar.sync 0;

    // 2f. O += M_intra @ Delta (lower-triangular skip!)
    mov.u64 %rd21, %rd13;
    mov.u64 %rd22, %rd14;
    shl.b32 %r31, %r16, 1;
    add.u32 %r32, %r31, 1;
    mov.u32 %r30, 0;
L_GW64S_MD:
    setp.gt.u32 %p1, %r30, %r32;
    @%p1 bra L_GW64S_MD_DONE;
    ld.shared.b32 %mb0, [%rd22 +    0]; ld.shared.b32 %mb1, [%rd22 +   16];
    ld.shared.b32 %mb2, [%rd22 + 1152]; ld.shared.b32 %mb3, [%rd22 + 1168];
    setp.le.u32 %p2, %r30, %r31;
    @!%p2 bra L_GW64S_MD_T1;
    ld.shared.b32 %ma0, [%rd21 +    0]; ld.shared.b32 %ma1, [%rd21 + 1152];
    ld.shared.b32 %ma2, [%rd21 +   16]; ld.shared.b32 %ma3, [%rd21 + 1168];
    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%fa0, %fa1, %fa2, %fa3}, {%ma0, %ma1, %ma2, %ma3}, {%mb0, %mb1}, {%fa0, %fa1, %fa2, %fa3};
    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%fa4, %fa5, %fa6, %fa7}, {%ma0, %ma1, %ma2, %ma3}, {%mb2, %mb3}, {%fa4, %fa5, %fa6, %fa7};
L_GW64S_MD_T1:
    ld.shared.b32 %ma0, [%rd21 + 2304]; ld.shared.b32 %ma1, [%rd21 + 3456];
    ld.shared.b32 %ma2, [%rd21 + 2320]; ld.shared.b32 %ma3, [%rd21 + 3472];
    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%fa8, %fa9, %fa10, %fa11}, {%ma0, %ma1, %ma2, %ma3}, {%mb0, %mb1}, {%fa8, %fa9, %fa10, %fa11};
    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%fa12, %fa13, %fa14, %fa15}, {%ma0, %ma1, %ma2, %ma3}, {%mb2, %mb3}, {%fa12, %fa13, %fa14, %fa15};
    add.u64 %rd21, %rd21, 32;
    add.u64 %rd22, %rd22, 32;
    add.u32 %r30, %r30, 1; setp.lt.u32 %p1, %r30, 4; @%p1 bra L_GW64S_MD;
L_GW64S_MD_DONE:
    bar.sync 0;
    // 2g. Issue cp.async K_hat^T[128, 64] -> s_A NOW (overlaps 100% behind O global stores & decay load!)
    add.u64 %rd21, %rd20, 16384; add.u64 %rd21, %rd21, %rd32;
    cp.async.cg.shared.global [%rd35 +     0], [%rd21 +     0], 16;
    cp.async.cg.shared.global [%rd35 +  2048], [%rd21 +  2048], 16;
    cp.async.cg.shared.global [%rd35 +  4096], [%rd21 +  4096], 16;
    cp.async.cg.shared.global [%rd35 +  6144], [%rd21 +  6144], 16;
    cp.async.cg.shared.global [%rd35 +  8192], [%rd21 +  8192], 16;
    cp.async.cg.shared.global [%rd35 + 10240], [%rd21 + 10240], 16;
    cp.async.cg.shared.global [%rd35 + 12288], [%rd21 + 12288], 16;
    cp.async.cg.shared.global [%rd35 + 14336], [%rd21 + 14336], 16;
    cp.async.commit_group;

    shl.b32 %r32, %r28, 6; add.u32 %r32, %r32, %r24;
    shl.b32 %r35, %r2, 7; add.u32 %r35, %r35, %r9; add.u32 %r35, %r35, %r25;
    add.u32 %r33, %r32, 0;
    setp.lt.u32 %p2, %r33, %r0;
    @!%p2 bra L_GW64S_O_0;
    mul.lo.u32 %r36, %r33, %r47; add.u32 %r36, %r36, %r35; cvt.u64.u32 %rd24, %r36; shl.b64 %rd24, %rd24, 2; add.u64 %rd24, %rd3, %rd24;
    st.global.v2.f32 [%rd24 +  0], {%fa0, %fa1};
    st.global.v2.f32 [%rd24 + 32], {%fa4, %fa5};
L_GW64S_O_0:
    add.u32 %r33, %r32, 8;
    setp.lt.u32 %p2, %r33, %r0;
    @!%p2 bra L_GW64S_O_1;
    mul.lo.u32 %r36, %r33, %r47; add.u32 %r36, %r36, %r35; cvt.u64.u32 %rd24, %r36; shl.b64 %rd24, %rd24, 2; add.u64 %rd24, %rd3, %rd24;
    st.global.v2.f32 [%rd24 +  0], {%fa2, %fa3};
    st.global.v2.f32 [%rd24 + 32], {%fa6, %fa7};
L_GW64S_O_1:
    add.u32 %r33, %r32, 16;
    setp.lt.u32 %p2, %r33, %r0;
    @!%p2 bra L_GW64S_O_2;
    mul.lo.u32 %r36, %r33, %r47; add.u32 %r36, %r36, %r35; cvt.u64.u32 %rd24, %r36; shl.b64 %rd24, %rd24, 2; add.u64 %rd24, %rd3, %rd24;
    st.global.v2.f32 [%rd24 +  0], {%fa8, %fa9};
    st.global.v2.f32 [%rd24 + 32], {%fa12, %fa13};
L_GW64S_O_2:
    add.u32 %r33, %r32, 24;
    setp.lt.u32 %p2, %r33, %r0;
    @!%p2 bra L_GW64S_O_3;
    mul.lo.u32 %r36, %r33, %r47; add.u32 %r36, %r36, %r35; cvt.u64.u32 %rd24, %r36; shl.b64 %rd24, %rd24, 2; add.u64 %rd24, %rd3, %rd24;
    st.global.v2.f32 [%rd24 +  0], {%fa10, %fa11};
    st.global.v2.f32 [%rd24 + 32], {%fa14, %fa15};
L_GW64S_O_3:

    // 2h. S[128, 32] = dec * S + K_hat^T[128, 64] @ Delta[64, 32] (0% conflict ld.shared.b32!)
    cvt.u64.u32 %rd25, %r29; shl.b64 %rd25, %rd25, 2; add.u64 %rd25, %rd1, %rd25;
    ld.global.nc.f32 %f9, [%rd25];
    cp.async.wait_group 0;
    bar.sync 0;

    shl.b32 %r31, %r5, 5;
    add.u32 %r32, %r31, %r7;           // k0 = warp*32 + groupID
    shl.b32 %r34, %r32, 7; cvt.u64.u32 %rd26, %r34; add.u64 %rd26, %rd10, %rd26; // &s_A[k0, 0]
    shl.b32 %r33, %r7, 4; shl.b32 %r34, %r8, 2; xor.b32 %r33, %r33, %r34; // (groupID<<4) ^ (tig*4)

    mov.u32 %r37, 0;
L_GW64S_SU_NT:
    setp.ge.u32 %p1, %r37, 4;
    @%p1 bra L_GW64S_SU_DONE;
    shl.b32 %r38, %r37, 3;
    shl.b32 %r39, %r8, 1; add.u32 %r39, %r38, %r39;
    shl.b32 %r36, %r32, 5; add.u32 %r36, %r36, %r39; cvt.u64.u32 %rd27, %r36; shl.b64 %rd27, %rd27, 2;
    add.u64 %rd27, %rd34, %rd27;
    ld.shared.v2.f32 {%fa0, %fa1}, [%rd27 +    0]; mul.rn.f32 %fa0, %fa0, %f9; mul.rn.f32 %fa1, %fa1, %f9;
    ld.shared.v2.f32 {%fa2, %fa3}, [%rd27 + 1024]; mul.rn.f32 %fa2, %fa2, %f9; mul.rn.f32 %fa3, %fa3, %f9;
    ld.shared.v2.f32 {%fa4, %fa5}, [%rd27 + 2048]; mul.rn.f32 %fa4, %fa4, %f9; mul.rn.f32 %fa5, %fa5, %f9;
    ld.shared.v2.f32 {%fa6, %fa7}, [%rd27 + 3072]; mul.rn.f32 %fa6, %fa6, %f9; mul.rn.f32 %fa7, %fa7, %f9;

    add.u32 %r36, %r38, %r7; mul.lo.u32 %r35, %r36, 144; shl.b32 %r36, %r8, 2; add.u32 %r35, %r35, %r36;
    cvt.u64.u32 %rd28, %r35; add.u64 %rd28, %rd15, %rd28;

    xor.b32 %r40, %r33, 0; cvt.u64.u32 %rd29, %r40; add.u64 %rd29, %rd26, %rd29;
    xor.b32 %r41, %r33, 16; cvt.u64.u32 %rd16, %r41; add.u64 %rd16, %rd26, %rd16;
    ld.shared.b32 %ma0, [%rd29 +    0]; ld.shared.b32 %ma1, [%rd29 + 1024];
    ld.shared.b32 %ma2, [%rd16 +    0]; ld.shared.b32 %ma3, [%rd16 + 1024];
    ld.shared.b32 %ma4, [%rd29 + 2048]; ld.shared.b32 %ma5, [%rd29 + 3072];
    ld.shared.b32 %ma6, [%rd16 + 2048]; ld.shared.b32 %ma7, [%rd16 + 3072];
    ld.shared.b32 %mb0, [%rd28 +   0];
    ld.shared.b32 %mb1, [%rd28 +  16];
    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%fa0, %fa1, %fa2, %fa3}, {%ma0, %ma1, %ma2, %ma3}, {%mb0, %mb1}, {%fa0, %fa1, %fa2, %fa3};
    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%fa4, %fa5, %fa6, %fa7}, {%ma4, %ma5, %ma6, %ma7}, {%mb0, %mb1}, {%fa4, %fa5, %fa6, %fa7};
    xor.b32 %r40, %r33, 32; cvt.u64.u32 %rd29, %r40; add.u64 %rd29, %rd26, %rd29;
    xor.b32 %r41, %r33, 48; cvt.u64.u32 %rd16, %r41; add.u64 %rd16, %rd26, %rd16;
    ld.shared.b32 %ma0, [%rd29 +    0]; ld.shared.b32 %ma1, [%rd29 + 1024];
    ld.shared.b32 %ma2, [%rd16 +    0]; ld.shared.b32 %ma3, [%rd16 + 1024];
    ld.shared.b32 %ma4, [%rd29 + 2048]; ld.shared.b32 %ma5, [%rd29 + 3072];
    ld.shared.b32 %ma6, [%rd16 + 2048]; ld.shared.b32 %ma7, [%rd16 + 3072];
    ld.shared.b32 %mb0, [%rd28 +  32];
    ld.shared.b32 %mb1, [%rd28 +  48];
    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%fa0, %fa1, %fa2, %fa3}, {%ma0, %ma1, %ma2, %ma3}, {%mb0, %mb1}, {%fa0, %fa1, %fa2, %fa3};
    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%fa4, %fa5, %fa6, %fa7}, {%ma4, %ma5, %ma6, %ma7}, {%mb0, %mb1}, {%fa4, %fa5, %fa6, %fa7};
    xor.b32 %r40, %r33, 64; cvt.u64.u32 %rd29, %r40; add.u64 %rd29, %rd26, %rd29;
    xor.b32 %r41, %r33, 80; cvt.u64.u32 %rd16, %r41; add.u64 %rd16, %rd26, %rd16;
    ld.shared.b32 %ma0, [%rd29 +    0]; ld.shared.b32 %ma1, [%rd29 + 1024];
    ld.shared.b32 %ma2, [%rd16 +    0]; ld.shared.b32 %ma3, [%rd16 + 1024];
    ld.shared.b32 %ma4, [%rd29 + 2048]; ld.shared.b32 %ma5, [%rd29 + 3072];
    ld.shared.b32 %ma6, [%rd16 + 2048]; ld.shared.b32 %ma7, [%rd16 + 3072];
    ld.shared.b32 %mb0, [%rd28 +  64];
    ld.shared.b32 %mb1, [%rd28 +  80];
    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%fa0, %fa1, %fa2, %fa3}, {%ma0, %ma1, %ma2, %ma3}, {%mb0, %mb1}, {%fa0, %fa1, %fa2, %fa3};
    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%fa4, %fa5, %fa6, %fa7}, {%ma4, %ma5, %ma6, %ma7}, {%mb0, %mb1}, {%fa4, %fa5, %fa6, %fa7};
    xor.b32 %r40, %r33, 96; cvt.u64.u32 %rd29, %r40; add.u64 %rd29, %rd26, %rd29;
    xor.b32 %r41, %r33, 112; cvt.u64.u32 %rd16, %r41; add.u64 %rd16, %rd26, %rd16;
    ld.shared.b32 %ma0, [%rd29 +    0]; ld.shared.b32 %ma1, [%rd29 + 1024];
    ld.shared.b32 %ma2, [%rd16 +    0]; ld.shared.b32 %ma3, [%rd16 + 1024];
    ld.shared.b32 %ma4, [%rd29 + 2048]; ld.shared.b32 %ma5, [%rd29 + 3072];
    ld.shared.b32 %ma6, [%rd16 + 2048]; ld.shared.b32 %ma7, [%rd16 + 3072];
    ld.shared.b32 %mb0, [%rd28 +  96];
    ld.shared.b32 %mb1, [%rd28 + 112];
    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%fa0, %fa1, %fa2, %fa3}, {%ma0, %ma1, %ma2, %ma3}, {%mb0, %mb1}, {%fa0, %fa1, %fa2, %fa3};
    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%fa4, %fa5, %fa6, %fa7}, {%ma4, %ma5, %ma6, %ma7}, {%mb0, %mb1}, {%fa4, %fa5, %fa6, %fa7};

    cvt.rn.bf16x2.f32 %pk0, %fa1, %fa0;
    cvt.rn.bf16x2.f32 %pk1, %fa3, %fa2;
    cvt.rn.bf16x2.f32 %pk2, %fa5, %fa4;
    cvt.rn.bf16x2.f32 %pk3, %fa7, %fa6;
    @%p_bf16 shl.b32 %r40, %pk0, 16; @%p_bf16 mov.b32 %fa0, %r40; @%p_bf16 and.b32 %r40, %pk0, 0xFFFF0000; @%p_bf16 mov.b32 %fa1, %r40;
    @%p_bf16 shl.b32 %r40, %pk1, 16; @%p_bf16 mov.b32 %fa2, %r40; @%p_bf16 and.b32 %r40, %pk1, 0xFFFF0000; @%p_bf16 mov.b32 %fa3, %r40;
    @%p_bf16 shl.b32 %r40, %pk2, 16; @%p_bf16 mov.b32 %fa4, %r40; @%p_bf16 and.b32 %r40, %pk2, 0xFFFF0000; @%p_bf16 mov.b32 %fa5, %r40;
    @%p_bf16 shl.b32 %r40, %pk3, 16; @%p_bf16 mov.b32 %fa6, %r40; @%p_bf16 and.b32 %r40, %pk3, 0xFFFF0000; @%p_bf16 mov.b32 %fa7, %r40;

    st.shared.v2.f32 [%rd27 +    0], {%fa0, %fa1};
    st.shared.v2.f32 [%rd27 + 1024], {%fa2, %fa3};
    st.shared.v2.f32 [%rd27 + 2048], {%fa4, %fa5};
    st.shared.v2.f32 [%rd27 + 3072], {%fa6, %fa7};

    mul.lo.u32 %r35, %r39, 272; shl.b32 %r36, %r32, 1; add.u32 %r35, %r35, %r36;
    cvt.u64.u32 %rd30, %r35; add.u64 %rd30, %rd12, %rd30;
    and.b32 %r40, %pk0, 0xFFFF; st.shared.u16 [%rd30 +   0], %r40; shr.u32 %r40, %pk0, 16; st.shared.u16 [%rd30 + 272], %r40;
    and.b32 %r40, %pk1, 0xFFFF; st.shared.u16 [%rd30 +  16], %r40; shr.u32 %r40, %pk1, 16; st.shared.u16 [%rd30 + 288], %r40;
    and.b32 %r40, %pk2, 0xFFFF; st.shared.u16 [%rd30 +  32], %r40; shr.u32 %r40, %pk2, 16; st.shared.u16 [%rd30 + 304], %r40;
    and.b32 %r40, %pk3, 0xFFFF; st.shared.u16 [%rd30 +  48], %r40; shr.u32 %r40, %pk3, 16; st.shared.u16 [%rd30 + 320], %r40;

    add.u32 %r37, %r37, 1;
    bra L_GW64S_SU_NT;

L_GW64S_SU_DONE:
    bar.sync 0;
    add.u32 %r28, %r28, 1;
    bra L_GW64S_CHUNK;

L_GW64S_STORE_S:
    mov.u64 %rd7, %rd4;
    mov.u64 %rd8, %rd6;
    mov.u32 %r15, 0;
    @%p_bf16 bra L_GW64S_STS_B16;
L_GW64S_STS:
    ld.shared.v4.f32 {%f0, %f1, %f2, %f3}, [%rd8];
    st.global.v4.f32 [%rd7], {%f0, %f1, %f2, %f3};
    add.u64 %rd7, %rd7, 8192;
    add.u64 %rd8, %rd8, 2048;
    add.u32 %r15, %r15, 1; setp.lt.u32 %p0, %r15, 8; @%p0 bra L_GW64S_STS;
    ret;
L_GW64S_STS_B16:
    ld.shared.v4.f32 {%f0, %f1, %f2, %f3}, [%rd8];
    cvt.rn.bf16x2.f32 %pk0, %f1, %f0;
    cvt.rn.bf16x2.f32 %pk1, %f3, %f2;
    st.global.v2.b32 [%rd7], {%pk0, %pk1};
    add.u64 %rd7, %rd7, 4096;
    add.u64 %rd8, %rd8, 2048;
    add.u32 %r15, %r15, 1; setp.lt.u32 %p0, %r15, 8; @%p0 bra L_GW64S_STS_B16;
    ret;
}


// ============================================================================
// gqa_rel_sink_flash_prefill_tc_f32
// Generalized BF16 Tensor Core (m16n8k16) FlashAttention-2 Prefill for
// Relative-Bias Per-Token-Sink GQA (hd=128, d_rel=16, window >= 0, sigmoid gate).
// Grid: (nq, ceil(M / 16), 1), Block: (128, 1, 1). Static SMEM = 30,400 B.
// Alignment invariant: KV tile loop starts at (t_start_raw & ~63) so online
// softmax reduction boundaries are independent of prefill chunk cut points.
// ============================================================================
.visible .entry gqa_rel_sink_flash_prefill_tc_f32(
    .param .u64 p_q,
    .param .u64 p_r,
    .param .u64 p_gate,
    .param .u64 p_sinks,
    .param .u64 p_rel_proj_t,
    .param .u64 p_k_cache,
    .param .u64 p_v_cache,
    .param .u64 p_out,
    .param .u64 p_pos_ptr,
    .param .u32 p_M,
    .param .u32 p_nq,
    .param .u32 p_nkv,
    .param .u32 p_window,
    .param .u32 p_rel_extent
)
{
    .shared .align 16 .b8  s_q[4352];    // [16, 128] BF16 stride 272 B
    .shared .align 16 .f32 s_r[256];     // [16, 16]  F32
    .shared .align 16 .b8  s_kv[18432];  // K[64,128] (272B) or V^T[128,64] (144B)
    .shared .align 16 .f32 s_s[1024];    // [16, 64]  F32 scores
    .shared .align 16 .b8  s_p[2304];    // [16, 64]  BF16 stride 144 B
    .shared .align 4  .f32 s_m[16];
    .shared .align 4  .f32 s_l[16];
    .shared .align 4  .f32 s_alpha[16];

    .reg .pred %p<12>;
    .reg .u32  %r<48>;
    .reg .u64  %rd<28>;
    .reg .f32  %f<24>, %fs<8>, %fo<16>;
    .reg .b32  %ma<4>, %mb<4>, %pk<4>;

    ld.param.u64 %rd0, [p_q];
    ld.param.u64 %rd1, [p_r];
    ld.param.u64 %rd2, [p_gate];
    ld.param.u64 %rd3, [p_sinks];
    ld.param.u64 %rd4, [p_rel_proj_t];
    ld.param.u64 %rd5, [p_k_cache];
    ld.param.u64 %rd6, [p_v_cache];
    ld.param.u64 %rd7, [p_out];
    ld.param.u64 %rd8, [p_pos_ptr];
    ld.param.u32 %r0,  [p_M];
    ld.param.u32 %r1,  [p_nq];
    ld.param.u32 %r2,  [p_nkv];
    ld.param.u32 %r3,  [p_window];
    ld.param.u32 %r4,  [p_rel_extent];

    mov.u32 %r5, %tid.x;               // 0..127
    mov.u32 %r6, %ctaid.x;             // hq
    mov.u32 %r7, %ctaid.y; shl.b32 %r7, %r7, 4; // q_base = ctaid.y * 16
    shr.u32 %r8, %r5, 5;               // warp 0..3
    and.b32 %r9, %r5, 31;              // lane 0..31
    shr.u32 %r10, %r9, 2;              // gid 0..7
    and.b32 %r11, %r9, 3;              // tig 0..3

    ld.global.u32 %r12, [%rd8];        // pos0
    div.u32 %r13, %r1, %r2;            // grp = nq / nkv
    div.u32 %r14, %r6, %r13;           // hkv = hq / grp
    shl.b32 %r15, %r2, 8;              // kv_row_bytes = nkv * 128 * 2
    cvt.u64.u32 %rd9, %r15;
    shl.b32 %r16, %r14, 8;             // hkv * 128 * 2
    cvt.u64.u32 %rd10, %r16;
    add.u64 %rd5, %rd5, %rd10;         // K base for hkv
    add.u64 %rd6, %rd6, %rd10;         // V base for hkv

    // 1. Load Q[16, 128] scaled by 1/sqrt(128) -> s_q[16, 272 B] BF16
    shr.u32 %r17, %r5, 3;              // qr 0..15
    and.b32 %r18, %r5, 7;              // blk 0..7 (16 floats each)
    add.u32 %r19, %r7, %r17;           // q_row
    mul.lo.u32 %r20, %r17, 272; shl.b32 %r21, %r18, 5; add.u32 %r20, %r20, %r21;
    cvt.u64.u32 %rd11, %r20; mov.u64 %rd12, s_q; add.u64 %rd11, %rd12, %rd11;
    setp.lt.u32 %p0, %r19, %r0;
    @!%p0 bra L_RSF_Q_ZERO;
    mul.lo.u32 %r22, %r19, %r1; add.u32 %r22, %r22, %r6;
    shl.b32 %r22, %r22, 7; shl.b32 %r23, %r18, 4; add.u32 %r22, %r22, %r23;
    mul.wide.u32 %rd13, %r22, 4; add.u64 %rd13, %rd0, %rd13;
    mov.f32 %f16, 0f3DB504F3;          // 1/sqrt(128)
    ld.global.nc.v4.f32 {%f0, %f1, %f2, %f3}, [%rd13 +  0];
    mul.rn.f32 %f0, %f0, %f16; mul.rn.f32 %f1, %f1, %f16; mul.rn.f32 %f2, %f2, %f16; mul.rn.f32 %f3, %f3, %f16;
    cvt.rn.bf16x2.f32 %pk0, %f1, %f0; cvt.rn.bf16x2.f32 %pk1, %f3, %f2;
    st.shared.v2.b32 [%rd11 +  0], {%pk0, %pk1};
    ld.global.nc.v4.f32 {%f0, %f1, %f2, %f3}, [%rd13 + 16];
    mul.rn.f32 %f0, %f0, %f16; mul.rn.f32 %f1, %f1, %f16; mul.rn.f32 %f2, %f2, %f16; mul.rn.f32 %f3, %f3, %f16;
    cvt.rn.bf16x2.f32 %pk0, %f1, %f0; cvt.rn.bf16x2.f32 %pk1, %f3, %f2;
    st.shared.v2.b32 [%rd11 +  8], {%pk0, %pk1};
    ld.global.nc.v4.f32 {%f0, %f1, %f2, %f3}, [%rd13 + 32];
    mul.rn.f32 %f0, %f0, %f16; mul.rn.f32 %f1, %f1, %f16; mul.rn.f32 %f2, %f2, %f16; mul.rn.f32 %f3, %f3, %f16;
    cvt.rn.bf16x2.f32 %pk0, %f1, %f0; cvt.rn.bf16x2.f32 %pk1, %f3, %f2;
    st.shared.v2.b32 [%rd11 + 16], {%pk0, %pk1};
    ld.global.nc.v4.f32 {%f0, %f1, %f2, %f3}, [%rd13 + 48];
    mul.rn.f32 %f0, %f0, %f16; mul.rn.f32 %f1, %f1, %f16; mul.rn.f32 %f2, %f2, %f16; mul.rn.f32 %f3, %f3, %f16;
    cvt.rn.bf16x2.f32 %pk0, %f1, %f0; cvt.rn.bf16x2.f32 %pk1, %f3, %f2;
    st.shared.v2.b32 [%rd11 + 24], {%pk0, %pk1};
    bra L_RSF_LOAD_R;
L_RSF_Q_ZERO:
    mov.b32 %pk0, 0;
    st.shared.v4.b32 [%rd11 +  0], {%pk0, %pk0, %pk0, %pk0};
    st.shared.v4.b32 [%rd11 + 16], {%pk0, %pk0, %pk0, %pk0};

L_RSF_LOAD_R:
    // 2. Load R[16, 16] F32 -> s_r (128 threads x 2 floats)
    shl.b32 %r20, %r5, 1;
    shr.u32 %r21, %r20, 4;             // qr 0..15
    and.b32 %r22, %r20, 15;            // rc 0..14 (even)
    add.u32 %r23, %r7, %r21;
    cvt.u64.u32 %rd11, %r20; shl.b64 %rd11, %rd11, 2; mov.u64 %rd12, s_r; add.u64 %rd11, %rd12, %rd11;
    setp.lt.u32 %p0, %r23, %r0;
    @!%p0 bra L_RSF_R_ZERO;
    mul.lo.u32 %r24, %r23, %r1; add.u32 %r24, %r24, %r6; shl.b32 %r24, %r24, 4; add.u32 %r24, %r24, %r22;
    mul.wide.u32 %rd13, %r24, 4; add.u64 %rd13, %rd1, %rd13;
    ld.global.nc.v2.f32 {%f0, %f1}, [%rd13];
    st.shared.v2.f32 [%rd11], {%f0, %f1};
    bra L_RSF_LOAD_SINK;
L_RSF_R_ZERO:
    mov.f32 %f0, 0.0;
    st.shared.v2.f32 [%rd11], {%f0, %f0};

L_RSF_LOAD_SINK:
    setp.lt.u32 %p0, %r5, 16;
    @!%p0 bra L_RSF_INIT_ACC;
    add.u32 %r23, %r7, %r5;
    mov.f32 %f0, 0.0;
    setp.lt.u32 %p1, %r23, %r0;
    @!%p1 bra L_RSF_ST_SINK;
    mul.lo.u32 %r24, %r23, %r1; add.u32 %r24, %r24, %r6;
    mul.wide.u32 %rd13, %r24, 4; add.u64 %rd13, %rd3, %rd13;
    ld.global.nc.f32 %f0, [%rd13];
L_RSF_ST_SINK:
    cvt.u64.u32 %rd11, %r5; shl.b64 %rd11, %rd11, 2;
    mov.u64 %rd12, s_m; add.u64 %rd13, %rd12, %rd11; st.shared.f32 [%rd13], %f0;
    mov.u64 %rd12, s_l; add.u64 %rd13, %rd12, %rd11; mov.f32 %f1, 1.0; st.shared.f32 [%rd13], %f1;

L_RSF_INIT_ACC:
    mov.f32 %fo0,  0.0; mov.f32 %fo1,  0.0; mov.f32 %fo2,  0.0; mov.f32 %fo3,  0.0;
    mov.f32 %fo4,  0.0; mov.f32 %fo5,  0.0; mov.f32 %fo6,  0.0; mov.f32 %fo7,  0.0;
    mov.f32 %fo8,  0.0; mov.f32 %fo9,  0.0; mov.f32 %fo10, 0.0; mov.f32 %fo11, 0.0;
    mov.f32 %fo12, 0.0; mov.f32 %fo13, 0.0; mov.f32 %fo14, 0.0; mov.f32 %fo15, 0.0;
    bar.sync 0;

    // Tile range: pos_first = pos0 + q_base; pos_last = pos0 + min(q_base+15, M-1)
    add.u32 %r25, %r12, %r7;           // pos_first
    add.u32 %r26, %r7, 15;
    sub.u32 %r27, %r0, 1;
    min.u32 %r26, %r26, %r27;
    add.u32 %r26, %r12, %r26;          // pos_last

    mov.u32 %r28, 0;                   // t_tile
    setp.gt.u32 %p0, %r3, 0;
    @!%p0 bra L_RSF_TILE_LP;
    add.u32 %r29, %r25, 1;
    setp.gt.u32 %p1, %r29, %r3;
    @%p1 sub.u32 %r28, %r29, %r3;
    and.b32 %r28, %r28, 0xFFFFFFC0;    // align to 64-key chunk boundary

L_RSF_TILE_LP:
    setp.gt.u32 %p0, %r28, %r26;
    @%p0 bra L_RSF_EPILOGUE;

    // 3a. Load K[64, 128] BF16 -> s_kv[64, 272 B]
    shr.u32 %r30, %r5, 4;              // kr 0..7
    and.b32 %r31, %r5, 15; shl.b32 %r31, %r31, 4; // kcol_b 0..240
    mov.u32 %r32, 0;                   // u = 0..7
L_RSF_LDK:
    setp.ge.u32 %p0, %r32, 8;
    @%p0 bra L_RSF_LDK_DONE;
    shl.b32 %r33, %r32, 3; add.u32 %r33, %r33, %r30; // local_r 0..63
    add.u32 %r34, %r28, %r33;          // t = t_tile + local_r
    mul.lo.u32 %r35, %r33, 272; add.u32 %r35, %r35, %r31;
    cvt.u64.u32 %rd11, %r35; mov.u64 %rd12, s_kv; add.u64 %rd11, %rd12, %rd11;
    setp.le.u32 %p1, %r34, %r26;
    @!%p1 bra L_RSF_LDK_Z;
    cvt.u64.u32 %rd13, %r34; mul.lo.u64 %rd13, %rd13, %rd9; add.u64 %rd13, %rd5, %rd13;
    cvt.u64.u32 %rd14, %r31; add.u64 %rd13, %rd13, %rd14;
    ld.global.nc.v4.b32 {%pk0, %pk1, %pk2, %pk3}, [%rd13];
    st.shared.v4.b32 [%rd11], {%pk0, %pk1, %pk2, %pk3};
    bra L_RSF_LDK_NXT;
L_RSF_LDK_Z:
    mov.b32 %pk0, 0;
    st.shared.v4.b32 [%rd11], {%pk0, %pk0, %pk0, %pk0};
L_RSF_LDK_NXT:
    add.u32 %r32, %r32, 1;
    bra L_RSF_LDK;
L_RSF_LDK_DONE:
    bar.sync 0;

    // 3b. S[16, 64] = Q[16, 128] @ K[64, 128]^T via m16n8k16 (each warp owns 16 K cols)
    shl.b32 %r30, %r8, 4;              // kn_base = warp * 16
    mul.lo.u32 %r31, %r10, 272; shl.b32 %r32, %r11, 2; add.u32 %r31, %r31, %r32;
    cvt.u64.u32 %rd11, %r31; mov.u64 %rd12, s_q; add.u64 %rd11, %rd12, %rd11;
    add.u32 %r33, %r30, %r10; mul.lo.u32 %r33, %r33, 272; add.u32 %r33, %r33, %r32;
    cvt.u64.u32 %rd13, %r33; mov.u64 %rd14, s_kv; add.u64 %rd13, %rd14, %rd13;
    mov.f32 %fs0, 0.0; mov.f32 %fs1, 0.0; mov.f32 %fs2, 0.0; mov.f32 %fs3, 0.0;
    mov.f32 %fs4, 0.0; mov.f32 %fs5, 0.0; mov.f32 %fs6, 0.0; mov.f32 %fs7, 0.0;
    mov.u32 %r34, 0;
L_RSF_QK_K:
    ld.shared.b32 %ma0, [%rd11 +    0]; ld.shared.b32 %ma1, [%rd11 + 2176];
    ld.shared.b32 %ma2, [%rd11 +   16]; ld.shared.b32 %ma3, [%rd11 + 2192];
    ld.shared.b32 %mb0, [%rd13 +    0]; ld.shared.b32 %mb1, [%rd13 +   16];
    ld.shared.b32 %mb2, [%rd13 + 2176]; ld.shared.b32 %mb3, [%rd13 + 2192];
    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%fs0, %fs1, %fs2, %fs3}, {%ma0, %ma1, %ma2, %ma3}, {%mb0, %mb1}, {%fs0, %fs1, %fs2, %fs3};
    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%fs4, %fs5, %fs6, %fs7}, {%ma0, %ma1, %ma2, %ma3}, {%mb2, %mb3}, {%fs4, %fs5, %fs6, %fs7};
    add.u64 %rd11, %rd11, 32; add.u64 %rd13, %rd13, 32;
    add.u32 %r34, %r34, 1; setp.lt.u32 %p0, %r34, 8; @%p0 bra L_RSF_QK_K;

    // 3c. Store S[16, 64] to s_s (raw QK^T first)
    shl.b32 %r35, %r11, 1; add.u32 %r35, %r30, %r35; // c0 = kn_base + tig*2
    shl.b32 %r36, %r10, 6; add.u32 %r36, %r36, %r35;
    cvt.u64.u32 %rd15, %r36; shl.b64 %rd15, %rd15, 2; mov.u64 %rd16, s_s; add.u64 %rd15, %rd16, %rd15;
    st.shared.v2.f32 [%rd15 +    0], {%fs0, %fs1};
    st.shared.v2.f32 [%rd15 +   32], {%fs4, %fs5};
    st.shared.v2.f32 [%rd15 + 2048], {%fs2, %fs3};
    st.shared.v2.f32 [%rd15 + 2080], {%fs6, %fs7};
    bar.sync 0;

    // 3d. Add relative-position bias + causal/window mask + Online Softmax per Q row!
    // Each warp w owns 4 Q rows: r = w*4 + 0..3; 32 lanes x 2 cols = 64 K cols.
    shl.b32 %r30, %r8, 2;              // r_base = warp * 4
    mov.u32 %r31, 0;                   // dr = 0..3
L_RSF_SM_R:
    setp.ge.u32 %p0, %r31, 4;
    @%p0 bra L_RSF_SM_DONE;
    add.u32 %r32, %r30, %r31;          // r 0..15
    add.u32 %r33, %r7, %r32;           // q_row = q_base + r
    add.u32 %r34, %r12, %r33;          // q_pos = pos0 + q_row
    shl.b32 %r35, %r32, 6; shl.b32 %r36, %r9, 1; add.u32 %r35, %r35, %r36;
    cvt.u64.u32 %rd11, %r35; shl.b64 %rd11, %rd11, 2; mov.u64 %rd12, s_s; add.u64 %rd11, %rd12, %rd11;
    ld.shared.v2.f32 {%f0, %f1}, [%rd11]; // scores for c0=lane*2, c1=lane*2+1

    // Pointer to s_r[r, 0..15]
    shl.b32 %r37, %r32, 6; cvt.u64.u32 %rd17, %r37; mov.u64 %rd18, s_r; add.u64 %rd17, %rd18, %rd17;

    // Element 0: k_pos0 = t_tile + lane*2
    add.u32 %r38, %r28, %r36;
    setp.lt.u32 %p1, %r33, %r0;
    setp.le.u32 %p2, %r38, %r34;
    and.pred %p1, %p1, %p2;
    @!%p1 bra L_RSF_M0_NEG;
    sub.u32 %r39, %r34, %r38;          // dist0
    setp.gt.u32 %p2, %r3, 0;
    setp.ge.u32 %p3, %r39, %r3;
    and.pred %p2, %p2, %p3;
    @%p2 bra L_RSF_M0_NEG;
    setp.lt.u32 %p4, %r39, %r4;        // dist0 < rel_extent
    @!%p4 bra L_RSF_M0_OK;
    shl.b32 %r40, %r39, 5; cvt.u64.u32 %rd19, %r40; add.u64 %rd19, %rd4, %rd19;
    mov.f32 %f8, 0.0;
    mov.u32 %r41, 0;
L_RSF_RB0:
    cvt.u64.u32 %rd20, %r41;
    shl.b64 %rd21, %rd20, 3; add.u64 %rd21, %rd19, %rd21;
    ld.global.nc.v2.b32 {%pk0, %pk1}, [%rd21];
    shl.b64 %rd22, %rd20, 4; add.u64 %rd22, %rd17, %rd22;
    ld.shared.v4.f32 {%f4, %f5, %f6, %f7}, [%rd22];
    shl.b32 %r42, %pk0, 16; mov.b32 %f10, %r42; fma.rn.f32 %f8, %f4, %f10, %f8;
    and.b32 %r42, %pk0, 0xFFFF0000; mov.b32 %f10, %r42; fma.rn.f32 %f8, %f5, %f10, %f8;
    shl.b32 %r42, %pk1, 16; mov.b32 %f10, %r42; fma.rn.f32 %f8, %f6, %f10, %f8;
    and.b32 %r42, %pk1, 0xFFFF0000; mov.b32 %f10, %r42; fma.rn.f32 %f8, %f7, %f10, %f8;
    add.u32 %r41, %r41, 1; setp.lt.u32 %p5, %r41, 4; @%p5 bra L_RSF_RB0;
    add.rn.f32 %f0, %f0, %f8;
    bra L_RSF_M0_OK;
L_RSF_M0_NEG:
    mov.f32 %f0, 0fF1800000;           // -1e30 (well below any sink)
L_RSF_M0_OK:

    // Element 1: k_pos1 = t_tile + lane*2 + 1
    add.u32 %r38, %r38, 1;
    setp.lt.u32 %p1, %r33, %r0;
    setp.le.u32 %p2, %r38, %r34;
    and.pred %p1, %p1, %p2;
    @!%p1 bra L_RSF_M1_NEG;
    sub.u32 %r39, %r34, %r38;          // dist1
    setp.gt.u32 %p2, %r3, 0;
    setp.ge.u32 %p3, %r39, %r3;
    and.pred %p2, %p2, %p3;
    @%p2 bra L_RSF_M1_NEG;
    setp.lt.u32 %p4, %r39, %r4;
    @!%p4 bra L_RSF_M1_OK;
    shl.b32 %r40, %r39, 5; cvt.u64.u32 %rd19, %r40; add.u64 %rd19, %rd4, %rd19;
    mov.f32 %f8, 0.0;
    mov.u32 %r41, 0;
L_RSF_RB1:
    cvt.u64.u32 %rd20, %r41;
    shl.b64 %rd21, %rd20, 3; add.u64 %rd21, %rd19, %rd21;
    ld.global.nc.v2.b32 {%pk0, %pk1}, [%rd21];
    shl.b64 %rd22, %rd20, 4; add.u64 %rd22, %rd17, %rd22;
    ld.shared.v4.f32 {%f4, %f5, %f6, %f7}, [%rd22];
    shl.b32 %r42, %pk0, 16; mov.b32 %f10, %r42; fma.rn.f32 %f8, %f4, %f10, %f8;
    and.b32 %r42, %pk0, 0xFFFF0000; mov.b32 %f10, %r42; fma.rn.f32 %f8, %f5, %f10, %f8;
    shl.b32 %r42, %pk1, 16; mov.b32 %f10, %r42; fma.rn.f32 %f8, %f6, %f10, %f8;
    and.b32 %r42, %pk1, 0xFFFF0000; mov.b32 %f10, %r42; fma.rn.f32 %f8, %f7, %f10, %f8;
    add.u32 %r41, %r41, 1; setp.lt.u32 %p5, %r41, 4; @%p5 bra L_RSF_RB1;
    add.rn.f32 %f1, %f1, %f8;
    bra L_RSF_M1_OK;
L_RSF_M1_NEG:
    mov.f32 %f1, 0fF1800000;
L_RSF_M1_OK:

    // Warp-wide max across 64 cols
    max.f32 %f2, %f0, %f1;
    shfl.sync.bfly.b32 %f3, %f2, 16, 0x1f, 0xffffffff; max.f32 %f2, %f2, %f3;
    shfl.sync.bfly.b32 %f3, %f2,  8, 0x1f, 0xffffffff; max.f32 %f2, %f2, %f3;
    shfl.sync.bfly.b32 %f3, %f2,  4, 0x1f, 0xffffffff; max.f32 %f2, %f2, %f3;
    shfl.sync.bfly.b32 %f3, %f2,  2, 0x1f, 0xffffffff; max.f32 %f2, %f2, %f3;
    shfl.sync.bfly.b32 %f3, %f2,  1, 0x1f, 0xffffffff; max.f32 %f2, %f2, %f3;

    cvt.u64.u32 %rd13, %r32; shl.b64 %rd13, %rd13, 2;
    mov.u64 %rd14, s_m; add.u64 %rd14, %rd14, %rd13; ld.shared.f32 %f4, [%rd14]; // m_old
    max.f32 %f5, %f4, %f2;             // m_new
    sub.rn.f32 %f6, %f4, %f5; mul.rn.f32 %f6, %f6, 0f3FB8AA3B; ex2.approx.f32 %f6, %f6; // alpha

    // p0, p1
    setp.le.f32 %p6, %f0, 0fF0000000;
    mov.f32 %f12, 0.0;
    @!%p6 sub.rn.f32 %f12, %f0, %f5; @!%p6 mul.rn.f32 %f12, %f12, 0f3FB8AA3B; @!%p6 ex2.approx.f32 %f12, %f12;
    setp.le.f32 %p6, %f1, 0fF0000000;
    mov.f32 %f13, 0.0;
    @!%p6 sub.rn.f32 %f13, %f1, %f5; @!%p6 mul.rn.f32 %f13, %f13, 0f3FB8AA3B; @!%p6 ex2.approx.f32 %f13, %f13;

    // Pack P[r, lane*2..+2] BF16 -> s_p[r*144 + lane*4]
    cvt.rn.bf16x2.f32 %pk0, %f13, %f12;
    mul.lo.u32 %r40, %r32, 144; shl.b32 %r41, %r9, 2; add.u32 %r40, %r40, %r41;
    cvt.u64.u32 %rd15, %r40; mov.u64 %rd16, s_p; add.u64 %rd15, %rd16, %rd15;
    st.shared.b32 [%rd15], %pk0;

    // Sum p across warp
    add.rn.f32 %f14, %f12, %f13;
    shfl.sync.bfly.b32 %f15, %f14, 16, 0x1f, 0xffffffff; add.rn.f32 %f14, %f14, %f15;
    shfl.sync.bfly.b32 %f15, %f14,  8, 0x1f, 0xffffffff; add.rn.f32 %f14, %f14, %f15;
    shfl.sync.bfly.b32 %f15, %f14,  4, 0x1f, 0xffffffff; add.rn.f32 %f14, %f14, %f15;
    shfl.sync.bfly.b32 %f15, %f14,  2, 0x1f, 0xffffffff; add.rn.f32 %f14, %f14, %f15;
    shfl.sync.bfly.b32 %f15, %f14,  1, 0x1f, 0xffffffff; add.rn.f32 %f14, %f14, %f15;

    setp.eq.u32 %p7, %r9, 0;
    @!%p7 bra L_RSF_SM_NXT;
    st.shared.f32 [%rd14], %f5;
    mov.u64 %rd15, s_l; add.u64 %rd15, %rd15, %rd13; ld.shared.f32 %f7, [%rd15];
    fma.rn.f32 %f7, %f7, %f6, %f14; st.shared.f32 [%rd15], %f7;
    mov.u64 %rd15, s_alpha; add.u64 %rd15, %rd15, %rd13; st.shared.f32 [%rd15], %f6;
L_RSF_SM_NXT:
    add.u32 %r31, %r31, 1;
    bra L_RSF_SM_R;
L_RSF_SM_DONE:
    bar.sync 0;

    // 3e. Load V[64, 128] BF16 transposed into s_kv as V^T[128, 64] (stride 144 B)
    shr.u32 %r30, %r5, 4;              // vr 0..7
    and.b32 %r31, %r5, 15; shl.b32 %r31, %r31, 3; // vcol 0..120 (8 BF16s)
    mov.u32 %r32, 0;
L_RSF_LDV:
    setp.ge.u32 %p0, %r32, 8;
    @%p0 bra L_RSF_LDV_DONE;
    shl.b32 %r33, %r32, 3; add.u32 %r33, %r33, %r30; // local_r 0..63
    add.u32 %r34, %r28, %r33;          // t
    setp.le.u32 %p1, %r34, %r26;
    @!%p1 bra L_RSF_LDV_Z;
    cvt.u64.u32 %rd13, %r34; mul.lo.u64 %rd13, %rd13, %rd9; add.u64 %rd13, %rd6, %rd13;
    shl.b32 %r35, %r31, 1; cvt.u64.u32 %rd14, %r35; add.u64 %rd13, %rd13, %rd14;
    ld.global.nc.v4.b32 {%pk0, %pk1, %pk2, %pk3}, [%rd13];
    bra L_RSF_LDV_ST;
L_RSF_LDV_Z:
    mov.b32 %pk0, 0; mov.b32 %pk1, 0; mov.b32 %pk2, 0; mov.b32 %pk3, 0;
L_RSF_LDV_ST:
    mul.lo.u32 %r36, %r31, 144; shl.b32 %r37, %r33, 1; add.u32 %r36, %r36, %r37;
    cvt.u64.u32 %rd11, %r36; mov.u64 %rd12, s_kv; add.u64 %rd11, %rd12, %rd11;
    and.b32 %r38, %pk0, 0xFFFF; st.shared.u16 [%rd11 +    0], %r38;
    shr.u32 %r38, %pk0, 16;     st.shared.u16 [%rd11 +  144], %r38;
    and.b32 %r38, %pk1, 0xFFFF; st.shared.u16 [%rd11 +  288], %r38;
    shr.u32 %r38, %pk1, 16;     st.shared.u16 [%rd11 +  432], %r38;
    and.b32 %r38, %pk2, 0xFFFF; st.shared.u16 [%rd11 +  576], %r38;
    shr.u32 %r38, %pk2, 16;     st.shared.u16 [%rd11 +  720], %r38;
    and.b32 %r38, %pk3, 0xFFFF; st.shared.u16 [%rd11 +  864], %r38;
    shr.u32 %r38, %pk3, 16;     st.shared.u16 [%rd11 + 1008], %r38;
    add.u32 %r32, %r32, 1;
    bra L_RSF_LDV;
L_RSF_LDV_DONE:
    bar.sync 0;

    // 3f. Rescale O_acc by s_alpha[gid] / s_alpha[gid+8] and accumulate P[16, 64] @ V[64, 128]
    cvt.u64.u32 %rd13, %r10; shl.b64 %rd13, %rd13, 2; mov.u64 %rd14, s_alpha; add.u64 %rd14, %rd14, %rd13;
    ld.shared.f32 %f0, [%rd14 +  0];
    ld.shared.f32 %f1, [%rd14 + 32];
    mul.rn.f32 %fo0,  %fo0,  %f0; mul.rn.f32 %fo1,  %fo1,  %f0; mul.rn.f32 %fo2,  %fo2,  %f1; mul.rn.f32 %fo3,  %fo3,  %f1;
    mul.rn.f32 %fo4,  %fo4,  %f0; mul.rn.f32 %fo5,  %fo5,  %f0; mul.rn.f32 %fo6,  %fo6,  %f1; mul.rn.f32 %fo7,  %fo7,  %f1;
    mul.rn.f32 %fo8,  %fo8,  %f0; mul.rn.f32 %fo9,  %fo9,  %f0; mul.rn.f32 %fo10, %fo10, %f1; mul.rn.f32 %fo11, %fo11, %f1;
    mul.rn.f32 %fo12, %fo12, %f0; mul.rn.f32 %fo13, %fo13, %f0; mul.rn.f32 %fo14, %fo14, %f1; mul.rn.f32 %fo15, %fo15, %f1;

    mul.lo.u32 %r31, %r10, 144; shl.b32 %r32, %r11, 2; add.u32 %r31, %r31, %r32;
    cvt.u64.u32 %rd11, %r31; mov.u64 %rd12, s_p; add.u64 %rd11, %rd12, %rd11;
    shl.b32 %r33, %r8, 5; add.u32 %r33, %r33, %r10; // d_base + gid
    mul.lo.u32 %r33, %r33, 144; add.u32 %r33, %r33, %r32;
    cvt.u64.u32 %rd13, %r33; mov.u64 %rd14, s_kv; add.u64 %rd13, %rd14, %rd13;
    mov.u32 %r34, 0;
L_RSF_PV_K:
    ld.shared.b32 %ma0, [%rd11 +    0]; ld.shared.b32 %ma1, [%rd11 + 1152];
    ld.shared.b32 %ma2, [%rd11 +   16]; ld.shared.b32 %ma3, [%rd11 + 1168];
    ld.shared.b32 %mb0, [%rd13 +    0]; ld.shared.b32 %mb1, [%rd13 +   16];
    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%fo0,  %fo1,  %fo2,  %fo3},  {%ma0, %ma1, %ma2, %ma3}, {%mb0, %mb1}, {%fo0,  %fo1,  %fo2,  %fo3};
    ld.shared.b32 %mb0, [%rd13 + 1152]; ld.shared.b32 %mb1, [%rd13 + 1168];
    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%fo4,  %fo5,  %fo6,  %fo7},  {%ma0, %ma1, %ma2, %ma3}, {%mb0, %mb1}, {%fo4,  %fo5,  %fo6,  %fo7};
    ld.shared.b32 %mb0, [%rd13 + 2304]; ld.shared.b32 %mb1, [%rd13 + 2320];
    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%fo8,  %fo9,  %fo10, %fo11}, {%ma0, %ma1, %ma2, %ma3}, {%mb0, %mb1}, {%fo8,  %fo9,  %fo10, %fo11};
    ld.shared.b32 %mb0, [%rd13 + 3456]; ld.shared.b32 %mb1, [%rd13 + 3472];
    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%fo12, %fo13, %fo14, %fo15}, {%ma0, %ma1, %ma2, %ma3}, {%mb0, %mb1}, {%fo12, %fo13, %fo14, %fo15};
    add.u64 %rd11, %rd11, 32; add.u64 %rd13, %rd13, 32;
    add.u32 %r34, %r34, 1; setp.lt.u32 %p0, %r34, 4; @%p0 bra L_RSF_PV_K;

    bar.sync 0;
    add.u32 %r28, %r28, 64;
    bra L_RSF_TILE_LP;

L_RSF_EPILOGUE:
    // 4. Normalize by s_l[r], multiply by sigmoid(gate), store out[q_row, hq, d]
    cvt.u64.u32 %rd13, %r10; shl.b64 %rd13, %rd13, 2; mov.u64 %rd14, s_l; add.u64 %rd14, %rd14, %rd13;
    ld.shared.f32 %f0, [%rd14 +  0]; rcp.rn.f32 %f0, %f0; // inv_l0
    ld.shared.f32 %f1, [%rd14 + 32]; rcp.rn.f32 %f1, %f1; // inv_l1

    shl.b32 %r30, %r8, 5; shl.b32 %r31, %r11, 1; add.u32 %r30, %r30, %r31; // d0 = warp*32 + tig*2

    // Row 0: q_row0 = q_base + gid
    add.u32 %r32, %r7, %r10;
    setp.lt.u32 %p0, %r32, %r0;
    @!%p0 bra L_RSF_EP_R1;
    mul.lo.u32 %r33, %r32, %r1; add.u32 %r33, %r33, %r6; shl.b32 %r33, %r33, 7; add.u32 %r33, %r33, %r30;
    mul.wide.u32 %rd15, %r33, 4; add.u64 %rd16, %rd2, %rd15; add.u64 %rd17, %rd7, %rd15;

    ld.global.nc.v2.f32 {%f4, %f5}, [%rd16 +  0];
    mul.rn.f32 %f6, %f4, 0fBFB8AA3B; ex2.approx.f32 %f6, %f6; add.rn.f32 %f6, %f6, 1.0; rcp.rn.f32 %f6, %f6;
    mul.rn.f32 %f7, %f5, 0fBFB8AA3B; ex2.approx.f32 %f7, %f7; add.rn.f32 %f7, %f7, 1.0; rcp.rn.f32 %f7, %f7;
    mul.rn.f32 %f4, %fo0, %f0; mul.rn.f32 %f4, %f4, %f6;
    mul.rn.f32 %f5, %fo1, %f0; mul.rn.f32 %f5, %f5, %f7;
    st.global.v2.f32 [%rd17 +  0], {%f4, %f5};

    ld.global.nc.v2.f32 {%f4, %f5}, [%rd16 + 32];
    mul.rn.f32 %f6, %f4, 0fBFB8AA3B; ex2.approx.f32 %f6, %f6; add.rn.f32 %f6, %f6, 1.0; rcp.rn.f32 %f6, %f6;
    mul.rn.f32 %f7, %f5, 0fBFB8AA3B; ex2.approx.f32 %f7, %f7; add.rn.f32 %f7, %f7, 1.0; rcp.rn.f32 %f7, %f7;
    mul.rn.f32 %f4, %fo4, %f0; mul.rn.f32 %f4, %f4, %f6;
    mul.rn.f32 %f5, %fo5, %f0; mul.rn.f32 %f5, %f5, %f7;
    st.global.v2.f32 [%rd17 + 32], {%f4, %f5};

    ld.global.nc.v2.f32 {%f4, %f5}, [%rd16 + 64];
    mul.rn.f32 %f6, %f4, 0fBFB8AA3B; ex2.approx.f32 %f6, %f6; add.rn.f32 %f6, %f6, 1.0; rcp.rn.f32 %f6, %f6;
    mul.rn.f32 %f7, %f5, 0fBFB8AA3B; ex2.approx.f32 %f7, %f7; add.rn.f32 %f7, %f7, 1.0; rcp.rn.f32 %f7, %f7;
    mul.rn.f32 %f4, %fo8, %f0; mul.rn.f32 %f4, %f4, %f6;
    mul.rn.f32 %f5, %fo9, %f0; mul.rn.f32 %f5, %f5, %f7;
    st.global.v2.f32 [%rd17 + 64], {%f4, %f5};

    ld.global.nc.v2.f32 {%f4, %f5}, [%rd16 + 96];
    mul.rn.f32 %f6, %f4, 0fBFB8AA3B; ex2.approx.f32 %f6, %f6; add.rn.f32 %f6, %f6, 1.0; rcp.rn.f32 %f6, %f6;
    mul.rn.f32 %f7, %f5, 0fBFB8AA3B; ex2.approx.f32 %f7, %f7; add.rn.f32 %f7, %f7, 1.0; rcp.rn.f32 %f7, %f7;
    mul.rn.f32 %f4, %fo12, %f0; mul.rn.f32 %f4, %f4, %f6;
    mul.rn.f32 %f5, %fo13, %f0; mul.rn.f32 %f5, %f5, %f7;
    st.global.v2.f32 [%rd17 + 96], {%f4, %f5};

L_RSF_EP_R1:
    // Row 1: q_row1 = q_base + gid + 8
    add.u32 %r32, %r32, 8;
    setp.lt.u32 %p0, %r32, %r0;
    @!%p0 bra L_RSF_RET;
    mul.lo.u32 %r33, %r32, %r1; add.u32 %r33, %r33, %r6; shl.b32 %r33, %r33, 7; add.u32 %r33, %r33, %r30;
    mul.wide.u32 %rd15, %r33, 4; add.u64 %rd16, %rd2, %rd15; add.u64 %rd17, %rd7, %rd15;

    ld.global.nc.v2.f32 {%f4, %f5}, [%rd16 +  0];
    mul.rn.f32 %f6, %f4, 0fBFB8AA3B; ex2.approx.f32 %f6, %f6; add.rn.f32 %f6, %f6, 1.0; rcp.rn.f32 %f6, %f6;
    mul.rn.f32 %f7, %f5, 0fBFB8AA3B; ex2.approx.f32 %f7, %f7; add.rn.f32 %f7, %f7, 1.0; rcp.rn.f32 %f7, %f7;
    mul.rn.f32 %f4, %fo2, %f1; mul.rn.f32 %f4, %f4, %f6;
    mul.rn.f32 %f5, %fo3, %f1; mul.rn.f32 %f5, %f5, %f7;
    st.global.v2.f32 [%rd17 +  0], {%f4, %f5};

    ld.global.nc.v2.f32 {%f4, %f5}, [%rd16 + 32];
    mul.rn.f32 %f6, %f4, 0fBFB8AA3B; ex2.approx.f32 %f6, %f6; add.rn.f32 %f6, %f6, 1.0; rcp.rn.f32 %f6, %f6;
    mul.rn.f32 %f7, %f5, 0fBFB8AA3B; ex2.approx.f32 %f7, %f7; add.rn.f32 %f7, %f7, 1.0; rcp.rn.f32 %f7, %f7;
    mul.rn.f32 %f4, %fo6, %f1; mul.rn.f32 %f4, %f4, %f6;
    mul.rn.f32 %f5, %fo7, %f1; mul.rn.f32 %f5, %f5, %f7;
    st.global.v2.f32 [%rd17 + 32], {%f4, %f5};

    ld.global.nc.v2.f32 {%f4, %f5}, [%rd16 + 64];
    mul.rn.f32 %f6, %f4, 0fBFB8AA3B; ex2.approx.f32 %f6, %f6; add.rn.f32 %f6, %f6, 1.0; rcp.rn.f32 %f6, %f6;
    mul.rn.f32 %f7, %f5, 0fBFB8AA3B; ex2.approx.f32 %f7, %f7; add.rn.f32 %f7, %f7, 1.0; rcp.rn.f32 %f7, %f7;
    mul.rn.f32 %f4, %fo10, %f1; mul.rn.f32 %f4, %f4, %f6;
    mul.rn.f32 %f5, %fo11, %f1; mul.rn.f32 %f5, %f5, %f7;
    st.global.v2.f32 [%rd17 + 64], {%f4, %f5};

    ld.global.nc.v2.f32 {%f4, %f5}, [%rd16 + 96];
    mul.rn.f32 %f6, %f4, 0fBFB8AA3B; ex2.approx.f32 %f6, %f6; add.rn.f32 %f6, %f6, 1.0; rcp.rn.f32 %f6, %f6;
    mul.rn.f32 %f7, %f5, 0fBFB8AA3B; ex2.approx.f32 %f7, %f7; add.rn.f32 %f7, %f7, 1.0; rcp.rn.f32 %f7, %f7;
    mul.rn.f32 %f4, %fo14, %f1; mul.rn.f32 %f4, %f4, %f6;
    mul.rn.f32 %f5, %fo15, %f1; mul.rn.f32 %f5, %f5, %f7;
    st.global.v2.f32 [%rd17 + 96], {%f4, %f5};

L_RSF_RET:
    ret;
}
"#;
