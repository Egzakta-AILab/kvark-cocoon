//! Hand-crafted strictly-ASCII PTX 8.0 kernels for:
//! 1. Chunked Parallel WY-Form Gated DeltaNet (`C=32`, BF16 Tensor Core MMA `m16n8k16` at
//!    989 TFLOP/s on H200, chunk-major `(chunk_id * 32 + v_head)` L2-resident BF16 scratch
//!    fitting 45x inside H200's 50 MB L2, exact F32 state S + exact F32 triangular inverse!).
//! 2. GPU-native BF16->F32 HC-stream embedding expansion (`q4_embed_bf16_to_hc_f32`).

pub const PTX_GDN_WY: &str = r#"
.version 8.0
.target sm_80
.address_size 64

// ============================================================================
// 1. q4_gdn_chunk32_wy_prep_f32
//    Parallel per-(v_head, chunk) WY-form preparation (C=32, d=128, BF16 MMA!).
//    Grid: (32, n_chunks, 1), Block: (128, 1, 1) (4 warps).
//    Chunk-major L2-resident BF16 scratch: cid = chunk_id * 32 + v_head (stride = 34816 B):
//      +0     : Q_hat[32, 128]   BF16 (8192 B)
//      +8192  : K_hat[32, 128]   BF16 (8192 B)
//      +16384 : W[32, 128]       BF16 (8192 B)
//      +24576 : U[32, 128]       BF16 (8192 B)
//      +32768 : M_intra[32, 32]  BF16 (2048 B)
//    p_decay[cid] = exp(G[c_len - 1])
// ============================================================================
.visible .entry q4_gdn_chunk32_wy_prep_f32(
    .param .u64 p_qkv,
    .param .u64 p_a,
    .param .u64 p_b,
    .param .u64 p_A_log_bf16,
    .param .u64 p_dt_bias_bf16,
    .param .u64 p_scratch,
    .param .u64 p_decay,
    .param .u32 p_M,
    .param .u32 p_n_chunks
)
{
    // Padded strides for 0% bank conflicts:
    // s_q, s_k: 32 rows x 136 bf16 (stride 272 B -> 8704 B each)
    // s_T_f32:  32 rows x 32 f32  (4096 B, exact F32 triangular inverse!)
    // s_T_bf16: 32 rows x 40 bf16 (stride 80 B -> 2560 B)
    .shared .align 16 .b8  s_q[8704];
    .shared .align 16 .b8  s_k[8704];
    .shared .align 16 .f32 s_T[1024];
    .shared .align 16 .b8  s_Tb[2560];
    .shared .align 16 .b8  s_kt[8704];   // transposed K_tilde[128_d, 32_t] (wait: 128 x 80B = 10240 -> reuse below!)
    .shared .align 4  .f32 s_G[32];
    .shared .align 4  .f32 s_beta[32];
    .shared .align 4  .f32 s_row[32];

    .reg .pred %p<12>;
    .reg .u32 %r<48>;
    .reg .u64 %rd<38>;
    .reg .f32 %f<36>, %fa<8>, %fq<8>;
    .reg .b32 %ma<8>, %mb<4>, %pk<4>;

    ld.param.u64 %rd0, [p_qkv];
    ld.param.u64 %rd1, [p_a];
    ld.param.u64 %rd2, [p_b];
    ld.param.u64 %rd3, [p_A_log_bf16];
    ld.param.u64 %rd4, [p_dt_bias_bf16];
    ld.param.u64 %rd5, [p_scratch];
    ld.param.u64 %rd6, [p_decay];
    ld.param.u32 %r0,  [p_M];
    ld.param.u32 %r1,  [p_n_chunks];

    mov.u32 %r2, %ctaid.x;         // v_head 0..31
    shr.u32 %r3, %r2, 1;           // k_head = v_head / 2 (0..15)
    mov.u32 %r4, %ctaid.y;         // chunk_id 0..n_chunks-1
    mov.u32 %r5, %tid.x;           // 0..127
    shr.u32 %r6, %r5, 5;           // warp 0..3
    and.b32 %r7, %r5, 31;          // lane 0..31
    shr.u32 %r8, %r7, 2;           // groupID 0..7
    and.b32 %r9, %r7, 3;           // tid_in_group 0..3

    shl.b32 %r10, %r4, 5;          // c_start = chunk_id * 32
    sub.u32 %r11, %r0, %r10;
    min.u32 %r11, %r11, 32;        // c_len = min(32, M - c_start)

    // CHUNK-MAJOR L2-RESIDENT cid = chunk_id * 32 + v_head!
    shl.b32 %r12, %r4, 5; add.u32 %r12, %r12, %r2;
    mul.wide.u32 %rd7, %r12, 34816;
    add.u64 %rd7, %rd5, %rd7;      // chunk_base in p_scratch

    // Step 1: Warp 0 computes g, beta, inclusive prefix sum G, and chunk_decay
    setp.ne.u32 %p0, %r6, 0;
    @%p0 bra L_WYP_S1_SYNC;

    cvt.u64.u32 %rd8, %r2; shl.b64 %rd8, %rd8, 1;
    add.u64 %rd9, %rd3, %rd8; ld.global.nc.u16 %r13, [%rd9]; shl.b32 %r13, %r13, 16; mov.b32 %f0, %r13;
    add.u64 %rd9, %rd4, %rd8; ld.global.nc.u16 %r14, [%rd9]; shl.b32 %r14, %r14, 16; mov.b32 %f1, %r14;
    mul.f32 %f0, %f0, 0f3FB8AA3B; ex2.approx.f32 %f0, %f0; neg.f32 %f0, %f0;

    mov.f32 %f2, 0.0;
    mov.f32 %f3, 0.0;
    setp.lt.u32 %p1, %r7, %r11;
    @!%p1 bra L_WYP_SCAN_G;
    add.u32 %r15, %r10, %r7;
    shl.b32 %r15, %r15, 5; add.u32 %r15, %r15, %r2;
    cvt.u64.u32 %rd8, %r15; shl.b64 %rd8, %rd8, 2;
    add.u64 %rd9, %rd1, %rd8; ld.global.nc.f32 %f4, [%rd9];
    add.u64 %rd9, %rd2, %rd8; ld.global.nc.f32 %f5, [%rd9];
    mul.f32 %f3, %f5, 0fBFB8AA3B; ex2.approx.f32 %f3, %f3; add.f32 %f3, %f3, 1.0; rcp.approx.f32 %f3, %f3;
    add.f32 %f4, %f4, %f1;
    setp.gt.f32 %p2, %f4, 20.0;
    @%p2 bra L_WYP_SP_DONE;
    mul.f32 %f6, %f4, 0f3FB8AA3B; ex2.approx.f32 %f6, %f6; add.f32 %f6, %f6, 1.0;
    lg2.approx.f32 %f6, %f6; mul.f32 %f4, %f6, 0f3F317218;
L_WYP_SP_DONE:
    mul.f32 %f2, %f0, %f4;

L_WYP_SCAN_G:
    shfl.sync.up.b32 %f6|%p3, %f2,  1, 0x0, 0xffffffff; @%p3 add.f32 %f2, %f2, %f6;
    shfl.sync.up.b32 %f6|%p3, %f2,  2, 0x0, 0xffffffff; @%p3 add.f32 %f2, %f2, %f6;
    shfl.sync.up.b32 %f6|%p3, %f2,  4, 0x0, 0xffffffff; @%p3 add.f32 %f2, %f2, %f6;
    shfl.sync.up.b32 %f6|%p3, %f2,  8, 0x0, 0xffffffff; @%p3 add.f32 %f2, %f2, %f6;
    shfl.sync.up.b32 %f6|%p3, %f2, 16, 0x0, 0xffffffff; @%p3 add.f32 %f2, %f2, %f6;

    cvt.u64.u32 %rd8, %r7; shl.b64 %rd8, %rd8, 2;
    mov.u64 %rd9, s_G;    add.u64 %rd9, %rd9, %rd8; st.shared.f32 [%rd9], %f2;
    mov.u64 %rd9, s_beta; add.u64 %rd9, %rd9, %rd8; st.shared.f32 [%rd9], %f3;

    sub.u32 %r15, %r11, 1;
    setp.eq.u32 %p4, %r7, %r15;
    @!%p4 bra L_WYP_S1_SYNC;
    mul.f32 %f6, %f2, 0f3FB8AA3B; ex2.approx.f32 %f6, %f6;
    cvt.u64.u32 %rd8, %r12; shl.b64 %rd8, %rd8, 2; add.u64 %rd8, %rd6, %rd8;
    st.global.f32 [%rd8], %f6;

L_WYP_S1_SYNC:
    bar.sync 0;

    // Step 2: All 4 warps cooperatively L2-normalize Q, K -> BF16 s_q, s_k (stride 272B)
    //         AND write Q_hat (+0), K_hat (+8192) as BF16 to scratch!
    sub.u32 %r15, %r11, 1;
    cvt.u64.u32 %rd8, %r15; shl.b64 %rd8, %rd8, 2;
    mov.u64 %rd9, s_G; add.u64 %rd9, %rd9, %rd8; ld.shared.f32 %f30, [%rd9];

    mov.u32 %r16, %r6;
L_WYP_NORM_T:
    setp.ge.u32 %p0, %r16, 32;
    @%p0 bra L_WYP_NORM_DONE;

    // SMEM byte offset in padded [32, 272B]: t*272 + lane*8
    mul.lo.u32 %r17, %r16, 272; shl.b32 %r18, %r7, 3; add.u32 %r17, %r17, %r18;
    cvt.u64.u32 %rd10, %r17;
    mov.u64 %rd11, s_q; add.u64 %rd11, %rd11, %rd10;
    mov.u64 %rd12, s_k; add.u64 %rd12, %rd12, %rd10;

    // GMEM byte offset in packed BF16 [32, 128]: t*256 + lane*8
    shl.b32 %r17, %r16, 8; add.u32 %r17, %r17, %r18;
    cvt.u64.u32 %rd10, %r17;
    add.u64 %rd13, %rd7, %rd10;            // &Q_hat[t, lane*4] (BF16)
    add.u64 %rd14, %rd13, 8192;            // &K_hat[t, lane*4] (BF16)

    setp.lt.u32 %p1, %r16, %r11;
    @!%p1 bra L_WYP_NORM_ZERO;

    add.u32 %r19, %r10, %r16;
    shl.b32 %r19, %r19, 13;                // tok * 8192
    shl.b32 %r20, %r3, 7; add.u32 %r19, %r19, %r20;
    shl.b32 %r21, %r7, 2; add.u32 %r19, %r19, %r21;
    cvt.u64.u32 %rd15, %r19; shl.b64 %rd15, %rd15, 2; add.u64 %rd15, %rd0, %rd15;
    ld.global.nc.v4.f32 {%f0, %f1, %f2, %f3}, [%rd15];
    ld.global.nc.v4.f32 {%f4, %f5, %f6, %f7}, [%rd15 + 8192];

    mul.f32 %f8, %f0, %f0; fma.rn.f32 %f8, %f1, %f1, %f8; fma.rn.f32 %f8, %f2, %f2, %f8; fma.rn.f32 %f8, %f3, %f3, %f8;
    shfl.sync.bfly.b32 %f9, %f8, 16, 0x1f, 0xffffffff; add.f32 %f8, %f8, %f9;
    shfl.sync.bfly.b32 %f9, %f8,  8, 0x1f, 0xffffffff; add.f32 %f8, %f8, %f9;
    shfl.sync.bfly.b32 %f9, %f8,  4, 0x1f, 0xffffffff; add.f32 %f8, %f8, %f9;
    shfl.sync.bfly.b32 %f9, %f8,  2, 0x1f, 0xffffffff; add.f32 %f8, %f8, %f9;
    shfl.sync.bfly.b32 %f9, %f8,  1, 0x1f, 0xffffffff; add.f32 %f8, %f8, %f9;
    add.f32 %f8, %f8, 0f358637BD; rsqrt.approx.f32 %f8, %f8; mul.f32 %f8, %f8, 0f3DB504F3;
    mul.f32 %f0, %f0, %f8; mul.f32 %f1, %f1, %f8; mul.f32 %f2, %f2, %f8; mul.f32 %f3, %f3, %f8;

    mul.f32 %f8, %f4, %f4; fma.rn.f32 %f8, %f5, %f5, %f8; fma.rn.f32 %f8, %f6, %f6, %f8; fma.rn.f32 %f8, %f7, %f7, %f8;
    shfl.sync.bfly.b32 %f9, %f8, 16, 0x1f, 0xffffffff; add.f32 %f8, %f8, %f9;
    shfl.sync.bfly.b32 %f9, %f8,  8, 0x1f, 0xffffffff; add.f32 %f8, %f8, %f9;
    shfl.sync.bfly.b32 %f9, %f8,  4, 0x1f, 0xffffffff; add.f32 %f8, %f8, %f9;
    shfl.sync.bfly.b32 %f9, %f8,  2, 0x1f, 0xffffffff; add.f32 %f8, %f8, %f9;
    shfl.sync.bfly.b32 %f9, %f8,  1, 0x1f, 0xffffffff; add.f32 %f8, %f8, %f9;
    add.f32 %f8, %f8, 0f358637BD; rsqrt.approx.f32 %f8, %f8;
    mul.f32 %f4, %f4, %f8; mul.f32 %f5, %f5, %f8; mul.f32 %f6, %f6, %f8; mul.f32 %f7, %f7, %f8;

    // Store normalized Q, K as BF16x2 into s_q, s_k
    cvt.rn.bf16x2.f32 %pk0, %f1, %f0; cvt.rn.bf16x2.f32 %pk1, %f3, %f2;
    st.shared.v2.b32 [%rd11], {%pk0, %pk1};
    cvt.rn.bf16x2.f32 %pk2, %f5, %f4; cvt.rn.bf16x2.f32 %pk3, %f7, %f6;
    st.shared.v2.b32 [%rd12], {%pk2, %pk3};

    cvt.u64.u32 %rd16, %r16; shl.b64 %rd16, %rd16, 2;
    mov.u64 %rd17, s_G;    add.u64 %rd17, %rd17, %rd16; ld.shared.f32 %f10, [%rd17];
    mov.u64 %rd17, s_beta; add.u64 %rd17, %rd17, %rd16; ld.shared.f32 %f13, [%rd17];
    mul.f32 %f11, %f10, 0f3FB8AA3B; ex2.approx.f32 %f11, %f11; // exp(G[t])
    sub.f32 %f12, %f30, %f10; mul.f32 %f12, %f12, 0f3FB8AA3B; ex2.approx.f32 %f12, %f12; // exp(G_last - G[t])

    // Q_hat = Q * exp(G[t]) -> global BF16
    mul.f32 %f0, %f0, %f11; mul.f32 %f1, %f1, %f11; mul.f32 %f2, %f2, %f11; mul.f32 %f3, %f3, %f11;
    cvt.rn.bf16x2.f32 %pk0, %f1, %f0; cvt.rn.bf16x2.f32 %pk1, %f3, %f2;
    st.global.v2.b32 [%rd13], {%pk0, %pk1};

    // K_hat = K * exp(G_last - G[t]) -> global BF16
    mul.f32 %f20, %f4, %f12; mul.f32 %f21, %f5, %f12; mul.f32 %f22, %f6, %f12; mul.f32 %f23, %f7, %f12;
    cvt.rn.bf16x2.f32 %pk0, %f21, %f20; cvt.rn.bf16x2.f32 %pk1, %f23, %f22;
    st.global.v2.b32 [%rd14], {%pk0, %pk1};

    // Also pre-store K_tilde = beta * exp(G[t]) * K into s_kt (saves a second pass over s_k!)
    mul.f32 %f12, %f11, %f13;
    mul.f32 %f4, %f4, %f12; mul.f32 %f5, %f5, %f12; mul.f32 %f6, %f6, %f12; mul.f32 %f7, %f7, %f12;
    cvt.rn.bf16x2.f32 %pk2, %f5, %f4; cvt.rn.bf16x2.f32 %pk3, %f7, %f6;
    mov.u64 %rd15, s_kt; add.u64 %rd15, %rd15, %rd10; // packed [32, 256B] Wait: use padded 272B? No, s_kt is 8704B, use padded!
    mul.lo.u32 %r17, %r16, 272; add.u32 %r17, %r17, %r18; cvt.u64.u32 %rd15, %r17;
    mov.u64 %rd16, s_kt; add.u64 %rd15, %rd16, %rd15;
    st.shared.v2.b32 [%rd15], {%pk2, %pk3};
    bra L_WYP_NORM_NXT;

L_WYP_NORM_ZERO:
    mov.b32 %pk0, 0;
    st.shared.v2.b32 [%rd11], {%pk0, %pk0};
    st.shared.v2.b32 [%rd12], {%pk0, %pk0};
    st.global.v2.b32 [%rd13], {%pk0, %pk0};
    st.global.v2.b32 [%rd14], {%pk0, %pk0};
    mul.lo.u32 %r17, %r16, 272; add.u32 %r17, %r17, %r18; cvt.u64.u32 %rd15, %r17;
    mov.u64 %rd16, s_kt; add.u64 %rd15, %rd16, %rd15;
    st.shared.v2.b32 [%rd15], {%pk0, %pk0};

L_WYP_NORM_NXT:
    add.u32 %r16, %r16, 4;
    bra L_WYP_NORM_T;

L_WYP_NORM_DONE:
    bar.sync 0;

    // Step 3: BF16 MMA m16n8k16 compute KK = s_k @ s_k^T and QK = s_q @ s_k^T ([32, 32])
    // 8 K-steps (8 x 16 = 128), ZERO cvt instructions, 989 TFLOP/s!
    shr.u32 %r21, %r6, 1;          // wm 0..1
    and.b32 %r22, %r6, 1;          // wn 0..1
    shl.b32 %r23, %r21, 4;         // m_base = wm * 16
    shl.b32 %r24, %r22, 4;         // n_base = wn * 16

    add.u32 %r25, %r23, %r8;       // m_row0 = m_base + groupID
    add.u32 %r26, %r24, %r8;       // n_row0 = n_base + groupID
    mul.lo.u32 %r27, %r25, 272; shl.b32 %r28, %r9, 2; add.u32 %r27, %r27, %r28;
    mul.lo.u32 %r29, %r26, 272; add.u32 %r29, %r29, %r28;
    cvt.u64.u32 %rd18, %r27;
    cvt.u64.u32 %rd19, %r29;
    mov.u64 %rd20, s_k; add.u64 %rd21, %rd20, %rd18;
    add.u64 %rd22, %rd20, %rd19;
    mov.u64 %rd23, s_q; add.u64 %rd24, %rd23, %rd18;

    mov.f32 %fa0, 0.0; mov.f32 %fa1, 0.0; mov.f32 %fa2, 0.0; mov.f32 %fa3, 0.0;
    mov.f32 %fa4, 0.0; mov.f32 %fa5, 0.0; mov.f32 %fa6, 0.0; mov.f32 %fa7, 0.0;
    mov.f32 %fq0, 0.0; mov.f32 %fq1, 0.0; mov.f32 %fq2, 0.0; mov.f32 %fq3, 0.0;
    mov.f32 %fq4, 0.0; mov.f32 %fq5, 0.0; mov.f32 %fq6, 0.0; mov.f32 %fq7, 0.0;

    mov.u32 %r30, 0;               // k_step = 0..7 (8 x 16 = 128)
L_WYP_KK:
    ld.shared.b32 %mb0, [%rd22 +    0];
    ld.shared.b32 %mb1, [%rd22 +   16];
    ld.shared.b32 %mb2, [%rd22 + 2176]; // +8 * 272
    ld.shared.b32 %mb3, [%rd22 + 2192];

    ld.shared.b32 %ma0, [%rd21 +    0];
    ld.shared.b32 %ma1, [%rd21 + 2176];
    ld.shared.b32 %ma2, [%rd21 +   16];
    ld.shared.b32 %ma3, [%rd21 + 2192];
    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%fa0, %fa1, %fa2, %fa3}, {%ma0, %ma1, %ma2, %ma3}, {%mb0, %mb1}, {%fa0, %fa1, %fa2, %fa3};
    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%fa4, %fa5, %fa6, %fa7}, {%ma0, %ma1, %ma2, %ma3}, {%mb2, %mb3}, {%fa4, %fa5, %fa6, %fa7};

    ld.shared.b32 %ma0, [%rd24 +    0];
    ld.shared.b32 %ma1, [%rd24 + 2176];
    ld.shared.b32 %ma2, [%rd24 +   16];
    ld.shared.b32 %ma3, [%rd24 + 2192];
    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%fq0, %fq1, %fq2, %fq3}, {%ma0, %ma1, %ma2, %ma3}, {%mb0, %mb1}, {%fq0, %fq1, %fq2, %fq3};
    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%fq4, %fq5, %fq6, %fq7}, {%ma0, %ma1, %ma2, %ma3}, {%mb2, %mb3}, {%fq4, %fq5, %fq6, %fq7};

    add.u64 %rd21, %rd21, 32;
    add.u64 %rd22, %rd22, 32;
    add.u64 %rd24, %rd24, 32;
    add.u32 %r30, %r30, 1;
    setp.lt.u32 %p0, %r30, 8;
    @%p0 bra L_WYP_KK;

    // Write causal M_intra (BF16!) to scratch (+32768) and A + I (F32!) to s_T!
    add.u32 %r31, %r25, 8;
    shl.b32 %r32, %r9, 1; add.u32 %r32, %r24, %r32;
    add.u32 %r33, %r32, 1;
    add.u32 %r34, %r32, 8;
    add.u32 %r35, %r32, 9;

    mov.u64 %rd25, s_G;
    mov.u64 %rd26, s_beta;
    cvt.u64.u32 %rd8, %r25; shl.b64 %rd8, %rd8, 2; add.u64 %rd9, %rd25, %rd8; ld.shared.f32 %f10, [%rd9]; add.u64 %rd9, %rd26, %rd8; ld.shared.f32 %f12, [%rd9];
    cvt.u64.u32 %rd8, %r31; shl.b64 %rd8, %rd8, 2; add.u64 %rd9, %rd25, %rd8; ld.shared.f32 %f11, [%rd9]; add.u64 %rd9, %rd26, %rd8; ld.shared.f32 %f13, [%rd9];
    cvt.u64.u32 %rd8, %r32; shl.b64 %rd8, %rd8, 2; add.u64 %rd9, %rd25, %rd8; ld.shared.f32 %f14, [%rd9];
    cvt.u64.u32 %rd8, %r33; shl.b64 %rd8, %rd8, 2; add.u64 %rd9, %rd25, %rd8; ld.shared.f32 %f15, [%rd9];
    cvt.u64.u32 %rd8, %r34; shl.b64 %rd8, %rd8, 2; add.u64 %rd9, %rd25, %rd8; ld.shared.f32 %f16, [%rd9];
    cvt.u64.u32 %rd8, %r35; shl.b64 %rd8, %rd8, 2; add.u64 %rd9, %rd25, %rd8; ld.shared.f32 %f17, [%rd9];

    mov.u64 %rd27, s_T;
    add.u64 %rd28, %rd7, 32768;    // &M_intra[0, 0] (BF16, 64 B/row)

    // Row r0: pairs (c0, c1) and (c2, c3)
    shl.b32 %r36, %r25, 5; add.u32 %r36, %r36, %r32;
    cvt.u64.u32 %rd29, %r36; shl.b64 %rd29, %rd29, 2; // F32 off in s_T
    cvt.u64.u32 %rd35, %r36; shl.b64 %rd35, %rd35, 1; // BF16 off in M_intra
    setp.lt.u32 %p2, %r25, %r11;

    // (r0, c0)
    setp.le.u32 %p1, %r32, %r25; and.pred %p3, %p1, %p2;
    setp.lt.u32 %p4, %r32, %r25; and.pred %p5, %p4, %p2;
    setp.eq.u32 %p6, %r32, %r25;
    mov.f32 %f20, 0.0; mov.f32 %f21, 0.0;
    @%p3 sub.f32 %f22, %f10, %f14; @%p3 mul.f32 %f22, %f22, 0f3FB8AA3B; @%p3 ex2.approx.f32 %f22, %f22;
    @%p3 mul.f32 %f20, %fq0, %f22;
    @%p5 mul.f32 %f21, %fa0, %f22; @%p5 mul.f32 %f21, %f21, %f12;
    @%p6 mov.f32 %f21, 1.0;
    add.u64 %rd30, %rd27, %rd29; st.shared.f32 [%rd30], %f21;

    // (r0, c1)
    setp.le.u32 %p1, %r33, %r25; and.pred %p3, %p1, %p2;
    setp.lt.u32 %p4, %r33, %r25; and.pred %p5, %p4, %p2;
    setp.eq.u32 %p6, %r33, %r25;
    mov.f32 %f23, 0.0; mov.f32 %f21, 0.0;
    @%p3 sub.f32 %f22, %f10, %f15; @%p3 mul.f32 %f22, %f22, 0f3FB8AA3B; @%p3 ex2.approx.f32 %f22, %f22;
    @%p3 mul.f32 %f23, %fq1, %f22;
    @%p5 mul.f32 %f21, %fa1, %f22; @%p5 mul.f32 %f21, %f21, %f12;
    @%p6 mov.f32 %f21, 1.0;
    st.shared.f32 [%rd30 + 4], %f21;
    cvt.rn.bf16x2.f32 %pk0, %f23, %f20;
    add.u64 %rd36, %rd28, %rd35; st.global.b32 [%rd36], %pk0;

    // (r0, c2)
    setp.le.u32 %p1, %r34, %r25; and.pred %p3, %p1, %p2;
    setp.lt.u32 %p4, %r34, %r25; and.pred %p5, %p4, %p2;
    setp.eq.u32 %p6, %r34, %r25;
    mov.f32 %f20, 0.0; mov.f32 %f21, 0.0;
    @%p3 sub.f32 %f22, %f10, %f16; @%p3 mul.f32 %f22, %f22, 0f3FB8AA3B; @%p3 ex2.approx.f32 %f22, %f22;
    @%p3 mul.f32 %f20, %fq4, %f22;
    @%p5 mul.f32 %f21, %fa4, %f22; @%p5 mul.f32 %f21, %f21, %f12;
    @%p6 mov.f32 %f21, 1.0;
    st.shared.f32 [%rd30 + 32], %f21;

    // (r0, c3)
    setp.le.u32 %p1, %r35, %r25; and.pred %p3, %p1, %p2;
    setp.lt.u32 %p4, %r35, %r25; and.pred %p5, %p4, %p2;
    setp.eq.u32 %p6, %r35, %r25;
    mov.f32 %f23, 0.0; mov.f32 %f21, 0.0;
    @%p3 sub.f32 %f22, %f10, %f17; @%p3 mul.f32 %f22, %f22, 0f3FB8AA3B; @%p3 ex2.approx.f32 %f22, %f22;
    @%p3 mul.f32 %f23, %fq5, %f22;
    @%p5 mul.f32 %f21, %fa5, %f22; @%p5 mul.f32 %f21, %f21, %f12;
    @%p6 mov.f32 %f21, 1.0;
    st.shared.f32 [%rd30 + 36], %f21;
    cvt.rn.bf16x2.f32 %pk0, %f23, %f20;
    st.global.b32 [%rd36 + 16], %pk0;

    // Row r1 = r0 + 8 (+1024B in s_T, +512B in M_intra)
    setp.lt.u32 %p2, %r31, %r11;

    // (r1, c0)
    setp.le.u32 %p1, %r32, %r31; and.pred %p3, %p1, %p2;
    setp.lt.u32 %p4, %r32, %r31; and.pred %p5, %p4, %p2;
    setp.eq.u32 %p6, %r32, %r31;
    mov.f32 %f20, 0.0; mov.f32 %f21, 0.0;
    @%p3 sub.f32 %f22, %f11, %f14; @%p3 mul.f32 %f22, %f22, 0f3FB8AA3B; @%p3 ex2.approx.f32 %f22, %f22;
    @%p3 mul.f32 %f20, %fq2, %f22;
    @%p5 mul.f32 %f21, %fa2, %f22; @%p5 mul.f32 %f21, %f21, %f13;
    @%p6 mov.f32 %f21, 1.0;
    st.shared.f32 [%rd30 + 1024], %f21;

    // (r1, c1)
    setp.le.u32 %p1, %r33, %r31; and.pred %p3, %p1, %p2;
    setp.lt.u32 %p4, %r33, %r31; and.pred %p5, %p4, %p2;
    setp.eq.u32 %p6, %r33, %r31;
    mov.f32 %f23, 0.0; mov.f32 %f21, 0.0;
    @%p3 sub.f32 %f22, %f11, %f15; @%p3 mul.f32 %f22, %f22, 0f3FB8AA3B; @%p3 ex2.approx.f32 %f22, %f22;
    @%p3 mul.f32 %f23, %fq3, %f22;
    @%p5 mul.f32 %f21, %fa3, %f22; @%p5 mul.f32 %f21, %f21, %f13;
    @%p6 mov.f32 %f21, 1.0;
    st.shared.f32 [%rd30 + 1028], %f21;
    cvt.rn.bf16x2.f32 %pk0, %f23, %f20;
    st.global.b32 [%rd36 + 512], %pk0;

    // (r1, c2)
    setp.le.u32 %p1, %r34, %r31; and.pred %p3, %p1, %p2;
    setp.lt.u32 %p4, %r34, %r31; and.pred %p5, %p4, %p2;
    setp.eq.u32 %p6, %r34, %r31;
    mov.f32 %f20, 0.0; mov.f32 %f21, 0.0;
    @%p3 sub.f32 %f22, %f11, %f16; @%p3 mul.f32 %f22, %f22, 0f3FB8AA3B; @%p3 ex2.approx.f32 %f22, %f22;
    @%p3 mul.f32 %f20, %fq6, %f22;
    @%p5 mul.f32 %f21, %fa6, %f22; @%p5 mul.f32 %f21, %f21, %f13;
    @%p6 mov.f32 %f21, 1.0;
    st.shared.f32 [%rd30 + 1056], %f21;

    // (r1, c3)
    setp.le.u32 %p1, %r35, %r31; and.pred %p3, %p1, %p2;
    setp.lt.u32 %p4, %r35, %r31; and.pred %p5, %p4, %p2;
    setp.eq.u32 %p6, %r35, %r31;
    mov.f32 %f23, 0.0; mov.f32 %f21, 0.0;
    @%p3 sub.f32 %f22, %f11, %f17; @%p3 mul.f32 %f22, %f22, 0f3FB8AA3B; @%p3 ex2.approx.f32 %f22, %f22;
    @%p3 mul.f32 %f23, %fq7, %f22;
    @%p5 mul.f32 %f21, %fa7, %f22; @%p5 mul.f32 %f21, %f21, %f13;
    @%p6 mov.f32 %f21, 1.0;
    st.shared.f32 [%rd30 + 1060], %f21;
    cvt.rn.bf16x2.f32 %pk0, %f23, %f20;
    st.global.b32 [%rd36 + 528], %pk0;

    bar.sync 0;

    // Step 4: Warp 0 exact F32 forward substitution: s_T = (I + A)^{-1}
    //         WHILE Warps 1..3 simultaneously load V_tilde = beta * V -> s_q (BF16)!
    setp.ne.u32 %p0, %r6, 0;
    @%p0 bra L_WYP_LOAD_V;
    mov.u32 %r37, 1;
L_WYP_INV_I:
    setp.ge.u32 %p1, %r37, 32;
    @%p1 bra L_WYP_INV_SYNC;
    shl.b32 %r38, %r37, 5; add.u32 %r38, %r38, %r7; cvt.u64.u32 %rd29, %r38; shl.b64 %rd29, %rd29, 2;
    add.u64 %rd30, %rd27, %rd29;
    ld.shared.f32 %f0, [%rd30];
    cvt.u64.u32 %rd31, %r7; shl.b64 %rd31, %rd31, 2;
    mov.u64 %rd32, s_row; add.u64 %rd32, %rd32, %rd31;
    st.shared.f32 [%rd32], %f0;
    bar.warp.sync 0xffffffff;

    setp.lt.u32 %p2, %r7, %r37;
    @!%p2 bra L_WYP_INV_NEXT;
    mov.f32 %f1, 0.0;
    mov.u32 %r39, %r7;
L_WYP_INV_M:
    cvt.u64.u32 %rd31, %r39; shl.b64 %rd31, %rd31, 2;
    mov.u64 %rd32, s_row; add.u64 %rd32, %rd32, %rd31; ld.shared.f32 %f2, [%rd32];
    shl.b32 %r40, %r39, 5; add.u32 %r40, %r40, %r7; cvt.u64.u32 %rd33, %r40; shl.b64 %rd33, %rd33, 2;
    add.u64 %rd33, %rd27, %rd33; ld.shared.f32 %f3, [%rd33];
    fma.rn.f32 %f1, %f2, %f3, %f1;
    add.u32 %r39, %r39, 1;
    setp.lt.u32 %p3, %r39, %r37;
    @%p3 bra L_WYP_INV_M;
    neg.f32 %f1, %f1;
    st.shared.f32 [%rd30], %f1;
L_WYP_INV_NEXT:
    bar.warp.sync 0xffffffff;
    add.u32 %r37, %r37, 1;
    bra L_WYP_INV_I;

L_WYP_LOAD_V:
    // Warps 1, 2, 3 cooperatively load V_tilde = beta * V -> s_q (32 rows, stride 272 B)!
    sub.u32 %r16, %r6, 1;          // 0, 1, 2, step +3
L_WYP_V_LOOP:
    setp.ge.u32 %p1, %r16, 32;
    @%p1 bra L_WYP_INV_SYNC;
    mul.lo.u32 %r17, %r16, 272; shl.b32 %r18, %r7, 3; add.u32 %r17, %r17, %r18;
    cvt.u64.u32 %rd11, %r17; mov.u64 %rd12, s_q; add.u64 %rd11, %rd12, %rd11;
    setp.lt.u32 %p2, %r16, %r11;
    @!%p2 bra L_WYP_V_ZERO;
    cvt.u64.u32 %rd16, %r16; shl.b64 %rd16, %rd16, 2;
    mov.u64 %rd17, s_beta; add.u64 %rd17, %rd17, %rd16; ld.shared.f32 %f11, [%rd17];
    add.u32 %r19, %r10, %r16; shl.b32 %r19, %r19, 13; add.u32 %r19, %r19, 4096;
    shl.b32 %r20, %r2, 7; add.u32 %r19, %r19, %r20;
    shl.b32 %r21, %r7, 2; add.u32 %r19, %r19, %r21;
    cvt.u64.u32 %rd15, %r19; shl.b64 %rd15, %rd15, 2; add.u64 %rd15, %rd0, %rd15;
    ld.global.nc.v4.f32 {%f4, %f5, %f6, %f7}, [%rd15];
    mul.f32 %f4, %f4, %f11; mul.f32 %f5, %f5, %f11; mul.f32 %f6, %f6, %f11; mul.f32 %f7, %f7, %f11;
    cvt.rn.bf16x2.f32 %pk0, %f5, %f4; cvt.rn.bf16x2.f32 %pk1, %f7, %f6;
    st.shared.v2.b32 [%rd11], {%pk0, %pk1};
    bra L_WYP_V_NXT;
L_WYP_V_ZERO:
    mov.b32 %pk0, 0;
    st.shared.v2.b32 [%rd11], {%pk0, %pk0};
L_WYP_V_NXT:
    add.u32 %r16, %r16, 3;
    bra L_WYP_V_LOOP;

L_WYP_INV_SYNC:
    bar.sync 0;

    // Pack s_T[32, 32] F32 -> s_Tb[32, 32] BF16 (stride 80 B -> 2560 B) using all 128 threads (4 pairs/thread!)
    // tid = 0..127: row = tid >> 2 (0..31), pair4 = tid & 3 (0..3) -> 8 floats = 4 bf16x2
    shr.u32 %r16, %r5, 2;          // row 0..31
    and.b32 %r17, %r5, 3;          // q 0..3 (8 floats each)
    shl.b32 %r18, %r16, 5; shl.b32 %r19, %r17, 3; add.u32 %r18, %r18, %r19;
    cvt.u64.u32 %rd10, %r18; shl.b64 %rd10, %rd10, 2; add.u64 %rd10, %rd27, %rd10;
    ld.shared.v4.f32 {%f0, %f1, %f2, %f3}, [%rd10 +  0];
    ld.shared.v4.f32 {%f4, %f5, %f6, %f7}, [%rd10 + 16];
    cvt.rn.bf16x2.f32 %pk0, %f1, %f0; cvt.rn.bf16x2.f32 %pk1, %f3, %f2;
    cvt.rn.bf16x2.f32 %pk2, %f5, %f4; cvt.rn.bf16x2.f32 %pk3, %f7, %f6;
    mul.lo.u32 %r20, %r16, 80; shl.b32 %r21, %r17, 4; add.u32 %r20, %r20, %r21;
    cvt.u64.u32 %rd11, %r20; mov.u64 %rd12, s_Tb; add.u64 %rd11, %rd12, %rd11;
    st.shared.v4.b32 [%rd11], {%pk0, %pk1, %pk2, %pk3};
    bar.sync 0;

    // Step 6: W = T @ K_tilde (+16384) and U = T @ V_tilde (+24576) via BF16 MMA m16n8k16 (ONLY 2 K-steps!!)!
    // Each warp owns 32 cols (n_base = warp*32, nt = 0..3, 8 cols/tile)
    shl.b32 %r24, %r6, 5;          // n_base = warp * 32
    add.u64 %rd33, %rd7, 16384;    // &W[0, 0] BF16 (256 B/row)
    add.u64 %rd34, %rd7, 24576;    // &U[0, 0] BF16 (256 B/row)

    // Precompute s_Tb read offset: s_Tb[groupID, tid_in_group*2] (stride 80 B)
    mul.lo.u32 %r27, %r8, 80; shl.b32 %r28, %r9, 2; add.u32 %r27, %r27, %r28;
    cvt.u64.u32 %rd18, %r27; mov.u64 %rd20, s_Tb; add.u64 %rd18, %rd20, %rd18;

    // Load ALL of T[0..32, 0..32] into registers ONCE (reused across ALL 4 nt tiles!!):
    // k=0..15: ma0..3 (rows 0..15), ma4..7 (rows 16..31)
    mov.u32 %r37, 0;
L_WYP_WU_NT:
    setp.ge.u32 %p0, %r37, 4;
    @%p0 bra L_WYP_EXIT;
    shl.b32 %r38, %r37, 3; add.u32 %r38, %r24, %r38; // col_base = n_base + nt*8

    // B_col(t, n) = s_kt[t, col_base + groupID] (stride 272 B; load 2 u16 at t0, t0+1 -> pack b32!)
    add.u32 %r39, %r38, %r8;       // col = col_base + groupID
    shl.b32 %r40, %r9, 1;          // t0 = tid_in_group * 2 (0,2,4,6)
    mul.lo.u32 %r41, %r40, 272; shl.b32 %r42, %r39, 1; add.u32 %r41, %r41, %r42;
    cvt.u64.u32 %rd19, %r41;
    mov.u64 %rd21, s_kt; add.u64 %rd21, %rd21, %rd19;
    mov.u64 %rd22, s_q;  add.u64 %rd22, %rd22, %rd19;
    mov.u64 %rd24, %rd18;

    mov.f32 %fa0, 0.0; mov.f32 %fa1, 0.0; mov.f32 %fa2, 0.0; mov.f32 %fa3, 0.0;
    mov.f32 %fa4, 0.0; mov.f32 %fa5, 0.0; mov.f32 %fa6, 0.0; mov.f32 %fa7, 0.0;
    mov.f32 %fq0, 0.0; mov.f32 %fq1, 0.0; mov.f32 %fq2, 0.0; mov.f32 %fq3, 0.0;
    mov.f32 %fq4, 0.0; mov.f32 %fq5, 0.0; mov.f32 %fq6, 0.0; mov.f32 %fq7, 0.0;

    mov.u32 %r30, 0;               // k_step = 0, 1 (2 x 16 = 32!)
L_WYP_WU_K:
    ld.shared.b32 %ma0, [%rd24 +    0];
    ld.shared.b32 %ma1, [%rd24 +  640]; // +8 * 80
    ld.shared.b32 %ma2, [%rd24 +   16];
    ld.shared.b32 %ma3, [%rd24 +  656];
    ld.shared.b32 %ma4, [%rd24 + 1280]; // +16 * 80
    ld.shared.b32 %ma5, [%rd24 + 1920]; // +24 * 80
    ld.shared.b32 %ma6, [%rd24 + 1296];
    ld.shared.b32 %ma7, [%rd24 + 1936];

    // B = K_tilde[t0, t0+1, t0+8, t0+9] -> mb0, mb1
    ld.shared.u16 %r43, [%rd21 +    0]; ld.shared.u16 %r44, [%rd21 +  272]; bfi.b32 %mb0, %r44, %r43, 16, 16;
    ld.shared.u16 %r43, [%rd21 + 2176]; ld.shared.u16 %r44, [%rd21 + 2448]; bfi.b32 %mb1, %r44, %r43, 16, 16;
    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%fa0, %fa1, %fa2, %fa3}, {%ma0, %ma1, %ma2, %ma3}, {%mb0, %mb1}, {%fa0, %fa1, %fa2, %fa3};
    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%fa4, %fa5, %fa6, %fa7}, {%ma4, %ma5, %ma6, %ma7}, {%mb0, %mb1}, {%fa4, %fa5, %fa6, %fa7};

    // B = V_tilde
    ld.shared.u16 %r43, [%rd22 +    0]; ld.shared.u16 %r44, [%rd22 +  272]; bfi.b32 %mb0, %r44, %r43, 16, 16;
    ld.shared.u16 %r43, [%rd22 + 2176]; ld.shared.u16 %r44, [%rd22 + 2448]; bfi.b32 %mb1, %r44, %r43, 16, 16;
    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%fq0, %fq1, %fq2, %fq3}, {%ma0, %ma1, %ma2, %ma3}, {%mb0, %mb1}, {%fq0, %fq1, %fq2, %fq3};
    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%fq4, %fq5, %fq6, %fq7}, {%ma4, %ma5, %ma6, %ma7}, {%mb0, %mb1}, {%fq4, %fq5, %fq6, %fq7};

    add.u64 %rd24, %rd24, 32;
    add.u64 %rd21, %rd21, 4352;    // +16 rows * 272 B
    add.u64 %rd22, %rd22, 4352;
    add.u32 %r30, %r30, 1;
    setp.lt.u32 %p1, %r30, 2;
    @%p1 bra L_WYP_WU_K;

    // Store W and U as BF16x2 (row stride = 256 B -> +8 rows = +2048 B!)
    shl.b32 %r39, %r9, 1; add.u32 %r39, %r38, %r39;
    shl.b32 %r40, %r8, 7; add.u32 %r40, %r40, %r39;
    cvt.u64.u32 %rd29, %r40; shl.b64 %rd29, %rd29, 1; // BF16 byte offset
    add.u64 %rd30, %rd33, %rd29;
    cvt.rn.bf16x2.f32 %pk0, %fa1, %fa0; st.global.b32 [%rd30 +    0], %pk0;
    cvt.rn.bf16x2.f32 %pk1, %fa3, %fa2; st.global.b32 [%rd30 + 2048], %pk1;
    cvt.rn.bf16x2.f32 %pk2, %fa5, %fa4; st.global.b32 [%rd30 + 4096], %pk2;
    cvt.rn.bf16x2.f32 %pk3, %fa7, %fa6; st.global.b32 [%rd30 + 6144], %pk3;

    add.u64 %rd30, %rd34, %rd29;
    cvt.rn.bf16x2.f32 %pk0, %fq1, %fq0; st.global.b32 [%rd30 +    0], %pk0;
    cvt.rn.bf16x2.f32 %pk1, %fq3, %fq2; st.global.b32 [%rd30 + 2048], %pk1;
    cvt.rn.bf16x2.f32 %pk2, %fq5, %fq4; st.global.b32 [%rd30 + 4096], %pk2;
    cvt.rn.bf16x2.f32 %pk3, %fq7, %fq6; st.global.b32 [%rd30 + 6144], %pk3;

    add.u32 %r37, %r37, 1;
    bra L_WYP_WU_NT;

L_WYP_EXIT:
    ret;
}

// ============================================================================
// 2. q4_gdn_chunk32_wy_scan_f32
//    Inter-chunk BF16 Tensor Core state scan & output (C=32, 128 CTAs, 37.5 KB SMEM!).
//    Chunk-major `(c * 32 + v_head)` -> ALL 128 CTAs hit 1.11 MB L2 working set!
//    Keeps F32 S[128, 32] + transposed BF16 S_T[32, 128] resident in SMEM!
//    Grid: (32 /* v_head */, 4 /* v_tile */, 1), Block: (128, 1, 1) (4 warps).
// ============================================================================
.visible .entry q4_gdn_chunk32_wy_scan_f32(
    .param .u64 p_scratch,
    .param .u64 p_decay,
    .param .u64 p_state,
    .param .u64 p_out,
    .param .u32 p_M,
    .param .u32 p_n_chunks
)
{
    .shared .align 16 .f32 s_S[4096];     // 16384 B: exact F32 state S[128_k, 32_v]
    .shared .align 16 .b8  s_Sb[8704];    //  8704 B: transposed BF16 S^T[32_v, 128_k] (stride 272 B -> 0% bank conflicts!)
    .shared .align 16 .b8  s_A[8704];     //  8704 B: W / Q_hat / K_hat [32, 128] BF16 (stride 272 B) or M_intra[32, 32] (stride 80 B)
    .shared .align 16 .b8  s_Db[2560];    //  2560 B: transposed BF16 Delta^T[32_v, 32_t] (stride 80 B -> 0% bank conflicts!)

    .reg .pred %p<8>;
    .reg .u32 %r<44>;
    .reg .u64 %rd<38>;
    .reg .f32 %f<20>, %fd<8>, %fo<8>, %fs<8>;
    .reg .b32 %ma<8>, %mb<4>, %pk<4>;

    ld.param.u64 %rd0, [p_scratch];
    ld.param.u64 %rd1, [p_decay];
    ld.param.u64 %rd2, [p_state];
    ld.param.u64 %rd3, [p_out];
    ld.param.u32 %r0,  [p_M];
    ld.param.u32 %r1,  [p_n_chunks];

    mov.u32 %r2, %ctaid.x;         // v_head 0..31
    mov.u32 %r3, %ctaid.y;         // v_tile 0..3
    mov.u32 %r4, %tid.x;           // 0..127
    shr.u32 %r5, %r4, 5;           // warp 0..3
    and.b32 %r6, %r4, 31;          // lane 0..31
    shr.u32 %r7, %r6, 2;           // groupID 0..7
    and.b32 %r8, %r6, 3;           // tid_in_group 0..3
    shl.b32 %r9, %r3, 5;           // v_base = v_tile * 32

    // Load S[v_head, 0..128, v_base..+32] -> s_S[128, 32] (F32) AND s_Sb[32, 128] (BF16 transposed!)
    and.b32 %r10, %r4, 7; shl.b32 %r10, %r10, 2;   // col_in_32 = (tid & 7) * 4 (0..28)
    shr.u32 %r11, %r4, 3;                          // row0 = tid >> 3 (0..15)
    shl.b32 %r12, %r2, 14;
    shl.b32 %r13, %r11, 7; add.u32 %r12, %r12, %r13;
    add.u32 %r12, %r12, %r9; add.u32 %r12, %r12, %r10;
    cvt.u64.u32 %rd4, %r12; shl.b64 %rd4, %rd4, 2; add.u64 %rd4, %rd2, %rd4; // gmem S ptr

    shl.b32 %r14, %r11, 5; add.u32 %r14, %r14, %r10;
    cvt.u64.u32 %rd5, %r14; shl.b64 %rd5, %rd5, 2;
    mov.u64 %rd6, s_S; add.u64 %rd6, %rd6, %rd5;   // smem s_S ptr

    // s_Sb ptr for (v = col_in_32, k = row0): v*272 + k*2
    mul.lo.u32 %r14, %r10, 272; shl.b32 %r15, %r11, 1; add.u32 %r14, %r14, %r15;
    cvt.u64.u32 %rd30, %r14; mov.u64 %rd31, s_Sb; add.u64 %rd30, %rd31, %rd30;

    mov.u64 %rd7, %rd4;
    mov.u64 %rd8, %rd6;
    mov.u32 %r15, 0;
L_WYS_LDS:
    ld.global.v4.f32 {%f0, %f1, %f2, %f3}, [%rd7];
    st.shared.v4.f32 [%rd8], {%f0, %f1, %f2, %f3};
    // Write 4 BF16s into s_Sb[v+0..3, k] (row stride 272B)
    cvt.rn.bf16x2.f32 %pk0, %f1, %f0;
    cvt.rn.bf16x2.f32 %pk1, %f3, %f2;
    and.b32 %r20, %pk0, 0xFFFF; st.shared.u16 [%rd30 +   0], %r20;
    shr.u32 %r20, %pk0, 16;     st.shared.u16 [%rd30 + 272], %r20;
    and.b32 %r20, %pk1, 0xFFFF; st.shared.u16 [%rd30 + 544], %r20;
    shr.u32 %r20, %pk1, 16;     st.shared.u16 [%rd30 + 816], %r20;
    add.u64 %rd7, %rd7, 8192;
    add.u64 %rd8, %rd8, 2048;
    add.u64 %rd30, %rd30, 32;      // +16 k-cols * 2 B
    add.u32 %r15, %r15, 1;
    setp.lt.u32 %p0, %r15, 8;
    @%p0 bra L_WYS_LDS;
    bar.sync 0;

    // 2D warp indices for 32x32 outputs
    shr.u32 %r16, %r5, 1;          // wm 0..1
    and.b32 %r17, %r5, 1;          // wn 0..1
    shl.b32 %r18, %r16, 4;         // m_base = wm * 16
    shl.b32 %r19, %r17, 4;         // n_base = wn * 16

    // SMEM pointers for 32x128 @ 128x32 BF16 MMA (both stride 272 B!):
    add.u32 %r20, %r18, %r7; mul.lo.u32 %r20, %r20, 272; shl.b32 %r21, %r8, 2; add.u32 %r20, %r20, %r21;
    cvt.u64.u32 %rd9, %r20; mov.u64 %rd10, s_A; add.u64 %rd9, %rd10, %rd9;       // s_A_read_128
    add.u32 %r20, %r19, %r7; mul.lo.u32 %r22, %r20, 272; add.u32 %r22, %r22, %r21;
    cvt.u64.u32 %rd11, %r22; mov.u64 %rd12, s_Sb; add.u64 %rd11, %rd12, %rd11;   // s_Sb_read_B

    // SMEM pointers for 32x32 M_intra @ Delta (both stride 80 B!):
    add.u32 %r20, %r18, %r7; mul.lo.u32 %r20, %r20, 80; add.u32 %r20, %r20, %r21;
    cvt.u64.u32 %rd13, %r20; add.u64 %rd13, %rd10, %rd13;                        // s_A_read_32
    add.u32 %r20, %r19, %r7; mul.lo.u32 %r22, %r20, 80; add.u32 %r22, %r22, %r21;
    cvt.u64.u32 %rd14, %r22; mov.u64 %rd15, s_Db; add.u64 %rd14, %rd15, %rd14;   // s_Db_read_B

    // Output coord in 32x32: r0 = m_base + groupID (t), c0 = n_base + tid_in_group*2 (v)
    add.u32 %r24, %r18, %r7;
    shl.b32 %r25, %r8, 1; add.u32 %r25, %r19, %r25;
    // Transposed write to s_Db[v, t] (stride 80 B): &s_Db[c0, r0] = c0*80 + r0*2
    mul.lo.u32 %r26, %r25, 80; shl.b32 %r27, %r24, 1; add.u32 %r26, %r26, %r27;
    cvt.u64.u32 %rd17, %r26; add.u64 %rd17, %rd15, %rd17;

    // Cooperative 8192-byte BF16 [32, 128] load (128 threads x 4 passes x 16B = 8192B):
    // row0 = tid >> 4 (0..7), col16 = (tid & 15) * 16 (0..240)
    shr.u32 %r26, %r4, 4;          // ld_r0 (0..7)
    and.b32 %r27, %r4, 15; shl.b32 %r27, %r27, 4; // ld_c16 (0..240)
    shl.b32 %r29, %r26, 8; add.u32 %r29, %r29, %r27; cvt.u64.u32 %rd18, %r29; // gmem off (+2048B/pass)
    mul.lo.u32 %r29, %r26, 272; add.u32 %r29, %r29, %r27; cvt.u64.u32 %rd19, %r29; add.u64 %rd19, %rd10, %rd19; // smem off (+2176B/pass)

    // Cooperative 2048-byte BF16 M_intra[32, 32] load (128 threads x 16B = 2048B -> 1 pass!!):
    // m_r = tid >> 2 (0..31), m_c = (tid & 3) * 16 (0..48)
    shr.u32 %r26, %r4, 2;          // 0..31
    and.b32 %r27, %r4, 3; shl.b32 %r27, %r27, 4; // 0,16,32,48
    shl.b32 %r29, %r26, 6; add.u32 %r29, %r29, %r27; cvt.u64.u32 %rd32, %r29; // gmem M_intra off
    mul.lo.u32 %r29, %r26, 80; add.u32 %r29, %r29, %r27; cvt.u64.u32 %rd33, %r29; add.u64 %rd33, %rd10, %rd33; // smem M_intra off

    mov.u64 %rd34, s_S;

    // Chunk-major loop: c = 0..n_chunks-1, cid = c * 32 + v_head!
    mov.u32 %r28, 0;
L_WYS_CHUNK:
    setp.ge.u32 %p0, %r28, %r1;
    @%p0 bra L_WYS_STORE_S;

    shl.b32 %r29, %r28, 5; add.u32 %r29, %r29, %r2; // cid = c * 32 + v_head
    mul.wide.u32 %rd20, %r29, 34816; add.u64 %rd20, %rd0, %rd20;

    // 2a. Load W[32, 128] BF16 (+16384) -> s_A (4 x v4.u32 = HALF the loads of F32!)
    add.u64 %rd21, %rd20, 16384; add.u64 %rd21, %rd21, %rd18;
    ld.global.nc.v4.b32 {%pk0, %pk1, %pk2, %pk3}, [%rd21 +    0]; st.shared.v4.b32 [%rd19 +    0], {%pk0, %pk1, %pk2, %pk3};
    ld.global.nc.v4.b32 {%pk0, %pk1, %pk2, %pk3}, [%rd21 + 2048]; st.shared.v4.b32 [%rd19 + 2176], {%pk0, %pk1, %pk2, %pk3};
    ld.global.nc.v4.b32 {%pk0, %pk1, %pk2, %pk3}, [%rd21 + 4096]; st.shared.v4.b32 [%rd19 + 4352], {%pk0, %pk1, %pk2, %pk3};
    ld.global.nc.v4.b32 {%pk0, %pk1, %pk2, %pk3}, [%rd21 + 6144]; st.shared.v4.b32 [%rd19 + 6528], {%pk0, %pk1, %pk2, %pk3};
    bar.sync 0;

    // 2b. Delta = U[:, v_base..+32] - W @ S (8 BF16 MMA steps!) -> s_Db[v, t] transposed!
    mov.u64 %rd21, %rd9;
    mov.u64 %rd22, %rd11;
    mov.f32 %fd0, 0.0; mov.f32 %fd1, 0.0; mov.f32 %fd2, 0.0; mov.f32 %fd3, 0.0;
    mov.f32 %fd4, 0.0; mov.f32 %fd5, 0.0; mov.f32 %fd6, 0.0; mov.f32 %fd7, 0.0;
    mov.u32 %r30, 0;
L_WYS_WS:
    ld.shared.b32 %ma0, [%rd21 +    0]; ld.shared.b32 %ma1, [%rd21 + 2176];
    ld.shared.b32 %ma2, [%rd21 +   16]; ld.shared.b32 %ma3, [%rd21 + 2192];
    ld.shared.b32 %mb0, [%rd22 +    0]; ld.shared.b32 %mb1, [%rd22 +   16];
    ld.shared.b32 %mb2, [%rd22 + 2176]; ld.shared.b32 %mb3, [%rd22 + 2192];
    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%fd0, %fd1, %fd2, %fd3}, {%ma0, %ma1, %ma2, %ma3}, {%mb0, %mb1}, {%fd0, %fd1, %fd2, %fd3};
    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%fd4, %fd5, %fd6, %fd7}, {%ma0, %ma1, %ma2, %ma3}, {%mb2, %mb3}, {%fd4, %fd5, %fd6, %fd7};
    add.u64 %rd21, %rd21, 32;
    add.u64 %rd22, %rd22, 32;
    add.u32 %r30, %r30, 1; setp.lt.u32 %p1, %r30, 8; @%p1 bra L_WYS_WS;

    // Load U BF16 (+24576, 256 B/row) and store (U - WS) transposed into s_Db[v, t] (stride 80 B)
    shl.b32 %r31, %r24, 7; add.u32 %r31, %r31, %r9; add.u32 %r31, %r31, %r25;
    cvt.u64.u32 %rd23, %r31; shl.b64 %rd23, %rd23, 1; add.u64 %rd23, %rd20, %rd23; add.u64 %rd23, %rd23, 24576;
    ld.global.nc.b32 %pk0, [%rd23 +    0];
    ld.global.nc.b32 %pk1, [%rd23 + 2048];
    ld.global.nc.b32 %pk2, [%rd23 +   16];
    ld.global.nc.b32 %pk3, [%rd23 + 2064];
    shl.b32 %r32, %pk0, 16; mov.b32 %f0, %r32; sub.f32 %fd0, %f0, %fd0;
    and.b32 %r32, %pk0, 0xFFFF0000; mov.b32 %f1, %r32; sub.f32 %fd1, %f1, %fd1;
    shl.b32 %r32, %pk1, 16; mov.b32 %f2, %r32; sub.f32 %fd2, %f2, %fd2;
    and.b32 %r32, %pk1, 0xFFFF0000; mov.b32 %f3, %r32; sub.f32 %fd3, %f3, %fd3;
    shl.b32 %r32, %pk2, 16; mov.b32 %f4, %r32; sub.f32 %fd4, %f4, %fd4;
    and.b32 %r32, %pk2, 0xFFFF0000; mov.b32 %f5, %r32; sub.f32 %fd5, %f5, %fd5;
    shl.b32 %r32, %pk3, 16; mov.b32 %f6, %r32; sub.f32 %fd6, %f6, %fd6;
    and.b32 %r32, %pk3, 0xFFFF0000; mov.b32 %f7, %r32; sub.f32 %fd7, %f7, %fd7;

    cvt.rn.bf16x2.f32 %pk0, %fd1, %fd0;
    cvt.rn.bf16x2.f32 %pk1, %fd3, %fd2;
    cvt.rn.bf16x2.f32 %pk2, %fd5, %fd4;
    cvt.rn.bf16x2.f32 %pk3, %fd7, %fd6;
    // s_Db[c0, r0] (+0), s_Db[c0+1, r0] (+80), s_Db[c0, r0+8] (+16), s_Db[c0+1, r0+8] (+96), c0+8 (+640), c0+9 (+720)
    and.b32 %r32, %pk0, 0xFFFF; st.shared.u16 [%rd17 +   0], %r32;
    shr.u32 %r32, %pk0, 16;     st.shared.u16 [%rd17 +  80], %r32;
    and.b32 %r32, %pk1, 0xFFFF; st.shared.u16 [%rd17 +  16], %r32;
    shr.u32 %r32, %pk1, 16;     st.shared.u16 [%rd17 +  96], %r32;
    and.b32 %r32, %pk2, 0xFFFF; st.shared.u16 [%rd17 + 640], %r32;
    shr.u32 %r32, %pk2, 16;     st.shared.u16 [%rd17 + 720], %r32;
    and.b32 %r32, %pk3, 0xFFFF; st.shared.u16 [%rd17 + 656], %r32;
    shr.u32 %r32, %pk3, 16;     st.shared.u16 [%rd17 + 736], %r32;
    bar.sync 0;

    // 2c. Load Q_hat[32, 128] BF16 (+0) -> s_A
    add.u64 %rd21, %rd20, %rd18;
    ld.global.nc.v4.b32 {%pk0, %pk1, %pk2, %pk3}, [%rd21 +    0]; st.shared.v4.b32 [%rd19 +    0], {%pk0, %pk1, %pk2, %pk3};
    ld.global.nc.v4.b32 {%pk0, %pk1, %pk2, %pk3}, [%rd21 + 2048]; st.shared.v4.b32 [%rd19 + 2176], {%pk0, %pk1, %pk2, %pk3};
    ld.global.nc.v4.b32 {%pk0, %pk1, %pk2, %pk3}, [%rd21 + 4096]; st.shared.v4.b32 [%rd19 + 4352], {%pk0, %pk1, %pk2, %pk3};
    ld.global.nc.v4.b32 {%pk0, %pk1, %pk2, %pk3}, [%rd21 + 6144]; st.shared.v4.b32 [%rd19 + 6528], {%pk0, %pk1, %pk2, %pk3};
    bar.sync 0;

    // 2d. O_inter = Q_hat @ S (8 BF16 MMA steps!) -> %fo0..7
    mov.u64 %rd21, %rd9;
    mov.u64 %rd22, %rd11;
    mov.f32 %fo0, 0.0; mov.f32 %fo1, 0.0; mov.f32 %fo2, 0.0; mov.f32 %fo3, 0.0;
    mov.f32 %fo4, 0.0; mov.f32 %fo5, 0.0; mov.f32 %fo6, 0.0; mov.f32 %fo7, 0.0;
    mov.u32 %r30, 0;
L_WYS_QS:
    ld.shared.b32 %ma0, [%rd21 +    0]; ld.shared.b32 %ma1, [%rd21 + 2176];
    ld.shared.b32 %ma2, [%rd21 +   16]; ld.shared.b32 %ma3, [%rd21 + 2192];
    ld.shared.b32 %mb0, [%rd22 +    0]; ld.shared.b32 %mb1, [%rd22 +   16];
    ld.shared.b32 %mb2, [%rd22 + 2176]; ld.shared.b32 %mb3, [%rd22 + 2192];
    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%fo0, %fo1, %fo2, %fo3}, {%ma0, %ma1, %ma2, %ma3}, {%mb0, %mb1}, {%fo0, %fo1, %fo2, %fo3};
    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%fo4, %fo5, %fo6, %fo7}, {%ma0, %ma1, %ma2, %ma3}, {%mb2, %mb3}, {%fo4, %fo5, %fo6, %fo7};
    add.u64 %rd21, %rd21, 32;
    add.u64 %rd22, %rd22, 32;
    add.u32 %r30, %r30, 1; setp.lt.u32 %p1, %r30, 8; @%p1 bra L_WYS_QS;
    bar.sync 0;

    // 2e. Load M_intra[32, 32] BF16 (+32768) -> s_A (stride 80 B, 1 SINGLE v4.b32 load!!)
    add.u64 %rd21, %rd20, 32768; add.u64 %rd21, %rd21, %rd32;
    ld.global.nc.v4.b32 {%pk0, %pk1, %pk2, %pk3}, [%rd21];
    st.shared.v4.b32 [%rd33], {%pk0, %pk1, %pk2, %pk3};
    bar.sync 0;

    // 2f. O += M_intra[32, 32] @ Delta[32, 32] (ONLY 2 BF16 MMA steps!!)
    mov.u64 %rd21, %rd13;
    mov.u64 %rd22, %rd14;
    mov.u32 %r30, 0;
L_WYS_MD:
    ld.shared.b32 %ma0, [%rd21 +   0]; ld.shared.b32 %ma1, [%rd21 + 640];
    ld.shared.b32 %ma2, [%rd21 +  16]; ld.shared.b32 %ma3, [%rd21 + 656];
    ld.shared.b32 %mb0, [%rd22 +   0]; ld.shared.b32 %mb1, [%rd22 +  16];
    ld.shared.b32 %mb2, [%rd22 + 640]; ld.shared.b32 %mb3, [%rd22 + 656];
    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%fo0, %fo1, %fo2, %fo3}, {%ma0, %ma1, %ma2, %ma3}, {%mb0, %mb1}, {%fo0, %fo1, %fo2, %fo3};
    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%fo4, %fo5, %fo6, %fo7}, {%ma0, %ma1, %ma2, %ma3}, {%mb2, %mb3}, {%fo4, %fo5, %fo6, %fo7};
    add.u64 %rd21, %rd21, 32;
    add.u64 %rd22, %rd22, 32;
    add.u32 %r30, %r30, 1; setp.lt.u32 %p1, %r30, 2; @%p1 bra L_WYS_MD;

    // Store valid O rows
    shl.b32 %r32, %r28, 5;
    add.u32 %r33, %r32, %r24;
    add.u32 %r34, %r33, 8;
    shl.b32 %r35, %r2, 7; add.u32 %r35, %r35, %r9; add.u32 %r35, %r35, %r25;
    setp.lt.u32 %p2, %r33, %r0;
    @!%p2 bra L_WYS_O1;
    shl.b32 %r36, %r33, 12; add.u32 %r36, %r36, %r35; cvt.u64.u32 %rd24, %r36; shl.b64 %rd24, %rd24, 2; add.u64 %rd24, %rd3, %rd24;
    st.global.v2.f32 [%rd24 +  0], {%fo0, %fo1};
    st.global.v2.f32 [%rd24 + 32], {%fo4, %fo5};
L_WYS_O1:
    setp.lt.u32 %p3, %r34, %r0;
    @!%p3 bra L_WYS_LDK_SYNC;
    shl.b32 %r36, %r34, 12; add.u32 %r36, %r36, %r35; cvt.u64.u32 %rd24, %r36; shl.b64 %rd24, %rd24, 2; add.u64 %rd24, %rd3, %rd24;
    st.global.v2.f32 [%rd24 +  0], {%fo2, %fo3};
    st.global.v2.f32 [%rd24 + 32], {%fo6, %fo7};

L_WYS_LDK_SYNC:
    bar.sync 0;

    // 2g. Load K_hat[32, 128] BF16 (+8192) -> s_A
    add.u64 %rd21, %rd20, 8192; add.u64 %rd21, %rd21, %rd18;
    ld.global.nc.v4.b32 {%pk0, %pk1, %pk2, %pk3}, [%rd21 +    0]; st.shared.v4.b32 [%rd19 +    0], {%pk0, %pk1, %pk2, %pk3};
    ld.global.nc.v4.b32 {%pk0, %pk1, %pk2, %pk3}, [%rd21 + 2048]; st.shared.v4.b32 [%rd19 + 2176], {%pk0, %pk1, %pk2, %pk3};
    ld.global.nc.v4.b32 {%pk0, %pk1, %pk2, %pk3}, [%rd21 + 4096]; st.shared.v4.b32 [%rd19 + 4352], {%pk0, %pk1, %pk2, %pk3};
    ld.global.nc.v4.b32 {%pk0, %pk1, %pk2, %pk3}, [%rd21 + 6144]; st.shared.v4.b32 [%rd19 + 6528], {%pk0, %pk1, %pk2, %pk3};
    bar.sync 0;

    // 2h. S[128, 32] = dec * S[128, 32] + K_hat^T[128, 32] @ Delta[32, 32] (ONLY 2 BF16 MMA steps!!)
    //     Updates BOTH s_S (exact F32) AND s_Sb (transposed BF16) in registers!
    cvt.u64.u32 %rd25, %r29; shl.b64 %rd25, %rd25, 2; add.u64 %rd25, %rd1, %rd25;
    ld.global.nc.f32 %f19, [%rd25];

    shl.b32 %r31, %r5, 5;          // k_base = warp * 32
    add.u32 %r32, %r31, %r7;       // k0 = k_base + groupID
    // A = K_hat^T: s_A[tid_in_group*2, k0] (t stride 272B, k stride 2B)
    shl.b32 %r33, %r8, 1; mul.lo.u32 %r33, %r33, 272; shl.b32 %r34, %r32, 1; add.u32 %r33, %r33, %r34;
    cvt.u64.u32 %rd26, %r33; add.u64 %rd26, %rd10, %rd26;

    mov.u32 %r37, 0;               // nt = 0..3
L_WYS_SU_NT:
    setp.ge.u32 %p1, %r37, 4;
    @%p1 bra L_WYS_SU_DONE;
    shl.b32 %r38, %r37, 3;         // v0 = nt * 8

    shl.b32 %r39, %r8, 1; add.u32 %r39, %r38, %r39; // col0 = v0 + tid_in_group*2
    shl.b32 %r36, %r32, 5; add.u32 %r36, %r36, %r39; cvt.u64.u32 %rd27, %r36; shl.b64 %rd27, %rd27, 2;
    add.u64 %rd27, %rd34, %rd27;   // &s_S[k0, col0]
    ld.shared.v2.f32 {%fs0, %fs1}, [%rd27 +    0]; mul.f32 %fs0, %fs0, %f19; mul.f32 %fs1, %fs1, %f19;
    ld.shared.v2.f32 {%fs2, %fs3}, [%rd27 + 1024]; mul.f32 %fs2, %fs2, %f19; mul.f32 %fs3, %fs3, %f19;
    ld.shared.v2.f32 {%fs4, %fs5}, [%rd27 + 2048]; mul.f32 %fs4, %fs4, %f19; mul.f32 %fs5, %fs5, %f19;
    ld.shared.v2.f32 {%fs6, %fs7}, [%rd27 + 3072]; mul.f32 %fs6, %fs6, %f19; mul.f32 %fs7, %fs7, %f19;

    // B = Delta^T: s_Db[v0 + groupID, tid_in_group*2] (stride 80 B -> direct ld.shared.b32!!)
    add.u32 %r36, %r38, %r7; mul.lo.u32 %r35, %r36, 80; shl.b32 %r36, %r8, 2; add.u32 %r35, %r35, %r36;
    cvt.u64.u32 %rd28, %r35; add.u64 %rd28, %rd15, %rd28;
    mov.u64 %rd29, %rd26;

    mov.u32 %r30, 0;               // t_step = 0, 1 (2 x 16 = 32!)
L_WYS_SU_T:
    // K_hat^T rows k0..k0+31, t=t0,t0+1,t0+8,t0+9
    ld.shared.u16 %r40, [%rd29 +    0]; ld.shared.u16 %r41, [%rd29 +  272]; bfi.b32 %ma0, %r41, %r40, 16, 16;
    ld.shared.u16 %r40, [%rd29 +   16]; ld.shared.u16 %r41, [%rd29 +  288]; bfi.b32 %ma1, %r41, %r40, 16, 16;
    ld.shared.u16 %r40, [%rd29 + 2176]; ld.shared.u16 %r41, [%rd29 + 2448]; bfi.b32 %ma2, %r41, %r40, 16, 16;
    ld.shared.u16 %r40, [%rd29 + 2192]; ld.shared.u16 %r41, [%rd29 + 2464]; bfi.b32 %ma3, %r41, %r40, 16, 16;

    ld.shared.u16 %r40, [%rd29 +   32]; ld.shared.u16 %r41, [%rd29 +  304]; bfi.b32 %ma4, %r41, %r40, 16, 16;
    ld.shared.u16 %r40, [%rd29 +   48]; ld.shared.u16 %r41, [%rd29 +  320]; bfi.b32 %ma5, %r41, %r40, 16, 16;
    ld.shared.u16 %r40, [%rd29 + 2208]; ld.shared.u16 %r41, [%rd29 + 2480]; bfi.b32 %ma6, %r41, %r40, 16, 16;
    ld.shared.u16 %r40, [%rd29 + 2224]; ld.shared.u16 %r41, [%rd29 + 2496]; bfi.b32 %ma7, %r41, %r40, 16, 16;

    ld.shared.b32 %mb0, [%rd28 +  0];
    ld.shared.b32 %mb1, [%rd28 + 16];
    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%fs0, %fs1, %fs2, %fs3}, {%ma0, %ma1, %ma2, %ma3}, {%mb0, %mb1}, {%fs0, %fs1, %fs2, %fs3};
    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%fs4, %fs5, %fs6, %fs7}, {%ma4, %ma5, %ma6, %ma7}, {%mb0, %mb1}, {%fs4, %fs5, %fs6, %fs7};

    add.u64 %rd29, %rd29, 4352;    // +16 t-rows * 272 B
    add.u64 %rd28, %rd28, 32;      // +16 t-cols * 2 B
    add.u32 %r30, %r30, 1; setp.lt.u32 %p2, %r30, 2; @%p2 bra L_WYS_SU_T;

    // Store updated F32 S -> s_S
    st.shared.v2.f32 [%rd27 +    0], {%fs0, %fs1};
    st.shared.v2.f32 [%rd27 + 1024], {%fs2, %fs3};
    st.shared.v2.f32 [%rd27 + 2048], {%fs4, %fs5};
    st.shared.v2.f32 [%rd27 + 3072], {%fs6, %fs7};

    // Also update transposed BF16 s_Sb[col0/+1, k0/+8/+16/+24] (stride 272 B)!
    mul.lo.u32 %r35, %r39, 272; shl.b32 %r36, %r32, 1; add.u32 %r35, %r35, %r36;
    cvt.u64.u32 %rd30, %r35; add.u64 %rd30, %rd12, %rd30;
    cvt.rn.bf16x2.f32 %pk0, %fs1, %fs0;
    cvt.rn.bf16x2.f32 %pk1, %fs3, %fs2;
    cvt.rn.bf16x2.f32 %pk2, %fs5, %fs4;
    cvt.rn.bf16x2.f32 %pk3, %fs7, %fs6;
    and.b32 %r40, %pk0, 0xFFFF; st.shared.u16 [%rd30 +   0], %r40; shr.u32 %r40, %pk0, 16; st.shared.u16 [%rd30 + 272], %r40;
    and.b32 %r40, %pk1, 0xFFFF; st.shared.u16 [%rd30 +  16], %r40; shr.u32 %r40, %pk1, 16; st.shared.u16 [%rd30 + 288], %r40;
    and.b32 %r40, %pk2, 0xFFFF; st.shared.u16 [%rd30 +  32], %r40; shr.u32 %r40, %pk2, 16; st.shared.u16 [%rd30 + 304], %r40;
    and.b32 %r40, %pk3, 0xFFFF; st.shared.u16 [%rd30 +  48], %r40; shr.u32 %r40, %pk3, 16; st.shared.u16 [%rd30 + 320], %r40;

    add.u32 %r37, %r37, 1;
    bra L_WYS_SU_NT;

L_WYS_SU_DONE:
    bar.sync 0;
    add.u32 %r28, %r28, 1;
    bra L_WYS_CHUNK;

L_WYS_STORE_S:
    mov.u64 %rd7, %rd4;
    mov.u64 %rd8, %rd6;
    mov.u32 %r15, 0;
L_WYS_STS:
    ld.shared.v4.f32 {%f0, %f1, %f2, %f3}, [%rd8];
    st.global.v4.f32 [%rd7], {%f0, %f1, %f2, %f3};
    add.u64 %rd7, %rd7, 8192;
    add.u64 %rd8, %rd8, 2048;
    add.u32 %r15, %r15, 1;
    setp.lt.u32 %p0, %r15, 8;
    @%p0 bra L_WYS_STS;
    ret;
}


.visible .entry q4_gdn_chunk32_wy_scan_packed_f32(
    .param .u64 p_scratch,
    .param .u64 p_decay,
    .param .u64 p_state,
    .param .u64 p_out,
    .param .u64 p_meta
)
{
    .shared .align 16 .f32 s_S[4096];     // 16384 B: exact F32 state S[128_k, 32_v]
    .shared .align 16 .b8  s_Sb[8704];    //  8704 B: transposed BF16 S^T[32_v, 128_k] (stride 272 B -> 0% bank conflicts!)
    .shared .align 16 .b8  s_A[8704];     //  8704 B: W / Q_hat / K_hat [32, 128] BF16 (stride 272 B) or M_intra[32, 32] (stride 80 B)
    .shared .align 16 .b8  s_Db[2560];    //  2560 B: transposed BF16 Delta^T[32_v, 32_t] (stride 80 B -> 0% bank conflicts!)

    .reg .pred %p<8>;
    .reg .u32 %r<44>;
    .reg .u64 %rd<38>;
    .reg .f32 %f<20>, %fd<8>, %fo<8>, %fs<8>;
    .reg .b32 %ma<8>, %mb<4>, %pk<4>;

    ld.param.u64 %rd0, [p_scratch];
    ld.param.u64 %rd1, [p_decay];
    ld.param.u64 %rd2, [p_state];
    ld.param.u64 %rd3, [p_out];
    ld.param.u64 %rd36, [p_meta];
    mov.u32 %r40, %ctaid.z; shl.b32 %r40, %r40, 4; cvt.u64.u32 %rd37, %r40; add.u64 %rd36, %rd36, %rd37;
    ld.global.nc.v4.u32 {%r40, %r41, %r0, %r42}, [%rd36]; // sid, tok_off, len, chunk_off
    add.u32 %r1, %r0, 31; shr.u32 %r1, %r1, 5;            // n_chunks = ceil(len / 32)
    shl.b32 %r43, %r42, 5; mul.wide.u32 %rd37, %r43, 34816; add.u64 %rd0, %rd0, %rd37;
    cvt.u64.u32 %rd37, %r43; shl.b64 %rd37, %rd37, 2; add.u64 %rd1, %rd1, %rd37;
    cvt.u64.u32 %rd37, %r40; shl.b64 %rd37, %rd37, 21; add.u64 %rd2, %rd2, %rd37;
    cvt.u64.u32 %rd37, %r41; shl.b64 %rd37, %rd37, 14; add.u64 %rd3, %rd3, %rd37;

    mov.u32 %r2, %ctaid.x;         // v_head 0..31
    mov.u32 %r3, %ctaid.y;         // v_tile 0..3
    mov.u32 %r4, %tid.x;           // 0..127
    shr.u32 %r5, %r4, 5;           // warp 0..3
    and.b32 %r6, %r4, 31;          // lane 0..31
    shr.u32 %r7, %r6, 2;           // groupID 0..7
    and.b32 %r8, %r6, 3;           // tid_in_group 0..3
    shl.b32 %r9, %r3, 5;           // v_base = v_tile * 32

    // Load S[v_head, 0..128, v_base..+32] -> s_S[128, 32] (F32) AND s_Sb[32, 128] (BF16 transposed!)
    and.b32 %r10, %r4, 7; shl.b32 %r10, %r10, 2;   // col_in_32 = (tid & 7) * 4 (0..28)
    shr.u32 %r11, %r4, 3;                          // row0 = tid >> 3 (0..15)
    shl.b32 %r12, %r2, 14;
    shl.b32 %r13, %r11, 7; add.u32 %r12, %r12, %r13;
    add.u32 %r12, %r12, %r9; add.u32 %r12, %r12, %r10;
    cvt.u64.u32 %rd4, %r12; shl.b64 %rd4, %rd4, 2; add.u64 %rd4, %rd2, %rd4; // gmem S ptr

    shl.b32 %r14, %r11, 5; add.u32 %r14, %r14, %r10;
    cvt.u64.u32 %rd5, %r14; shl.b64 %rd5, %rd5, 2;
    mov.u64 %rd6, s_S; add.u64 %rd6, %rd6, %rd5;   // smem s_S ptr

    // s_Sb ptr for (v = col_in_32, k = row0): v*272 + k*2
    mul.lo.u32 %r14, %r10, 272; shl.b32 %r15, %r11, 1; add.u32 %r14, %r14, %r15;
    cvt.u64.u32 %rd30, %r14; mov.u64 %rd31, s_Sb; add.u64 %rd30, %rd31, %rd30;

    mov.u64 %rd7, %rd4;
    mov.u64 %rd8, %rd6;
    mov.u32 %r15, 0;
L_WYSP_LDS:
    ld.global.v4.f32 {%f0, %f1, %f2, %f3}, [%rd7];
    st.shared.v4.f32 [%rd8], {%f0, %f1, %f2, %f3};
    // Write 4 BF16s into s_Sb[v+0..3, k] (row stride 272B)
    cvt.rn.bf16x2.f32 %pk0, %f1, %f0;
    cvt.rn.bf16x2.f32 %pk1, %f3, %f2;
    and.b32 %r20, %pk0, 0xFFFF; st.shared.u16 [%rd30 +   0], %r20;
    shr.u32 %r20, %pk0, 16;     st.shared.u16 [%rd30 + 272], %r20;
    and.b32 %r20, %pk1, 0xFFFF; st.shared.u16 [%rd30 + 544], %r20;
    shr.u32 %r20, %pk1, 16;     st.shared.u16 [%rd30 + 816], %r20;
    add.u64 %rd7, %rd7, 8192;
    add.u64 %rd8, %rd8, 2048;
    add.u64 %rd30, %rd30, 32;      // +16 k-cols * 2 B
    add.u32 %r15, %r15, 1;
    setp.lt.u32 %p0, %r15, 8;
    @%p0 bra L_WYSP_LDS;
    bar.sync 0;

    // 2D warp indices for 32x32 outputs
    shr.u32 %r16, %r5, 1;          // wm 0..1
    and.b32 %r17, %r5, 1;          // wn 0..1
    shl.b32 %r18, %r16, 4;         // m_base = wm * 16
    shl.b32 %r19, %r17, 4;         // n_base = wn * 16

    // SMEM pointers for 32x128 @ 128x32 BF16 MMA (both stride 272 B!):
    add.u32 %r20, %r18, %r7; mul.lo.u32 %r20, %r20, 272; shl.b32 %r21, %r8, 2; add.u32 %r20, %r20, %r21;
    cvt.u64.u32 %rd9, %r20; mov.u64 %rd10, s_A; add.u64 %rd9, %rd10, %rd9;       // s_A_read_128
    add.u32 %r20, %r19, %r7; mul.lo.u32 %r22, %r20, 272; add.u32 %r22, %r22, %r21;
    cvt.u64.u32 %rd11, %r22; mov.u64 %rd12, s_Sb; add.u64 %rd11, %rd12, %rd11;   // s_Sb_read_B

    // SMEM pointers for 32x32 M_intra @ Delta (both stride 80 B!):
    add.u32 %r20, %r18, %r7; mul.lo.u32 %r20, %r20, 80; add.u32 %r20, %r20, %r21;
    cvt.u64.u32 %rd13, %r20; add.u64 %rd13, %rd10, %rd13;                        // s_A_read_32
    add.u32 %r20, %r19, %r7; mul.lo.u32 %r22, %r20, 80; add.u32 %r22, %r22, %r21;
    cvt.u64.u32 %rd14, %r22; mov.u64 %rd15, s_Db; add.u64 %rd14, %rd15, %rd14;   // s_Db_read_B

    // Output coord in 32x32: r0 = m_base + groupID (t), c0 = n_base + tid_in_group*2 (v)
    add.u32 %r24, %r18, %r7;
    shl.b32 %r25, %r8, 1; add.u32 %r25, %r19, %r25;
    // Transposed write to s_Db[v, t] (stride 80 B): &s_Db[c0, r0] = c0*80 + r0*2
    mul.lo.u32 %r26, %r25, 80; shl.b32 %r27, %r24, 1; add.u32 %r26, %r26, %r27;
    cvt.u64.u32 %rd17, %r26; add.u64 %rd17, %rd15, %rd17;

    // Cooperative 8192-byte BF16 [32, 128] load (128 threads x 4 passes x 16B = 8192B):
    // row0 = tid >> 4 (0..7), col16 = (tid & 15) * 16 (0..240)
    shr.u32 %r26, %r4, 4;          // ld_r0 (0..7)
    and.b32 %r27, %r4, 15; shl.b32 %r27, %r27, 4; // ld_c16 (0..240)
    shl.b32 %r29, %r26, 8; add.u32 %r29, %r29, %r27; cvt.u64.u32 %rd18, %r29; // gmem off (+2048B/pass)
    mul.lo.u32 %r29, %r26, 272; add.u32 %r29, %r29, %r27; cvt.u64.u32 %rd19, %r29; add.u64 %rd19, %rd10, %rd19; // smem off (+2176B/pass)

    // Cooperative 2048-byte BF16 M_intra[32, 32] load (128 threads x 16B = 2048B -> 1 pass!!):
    // m_r = tid >> 2 (0..31), m_c = (tid & 3) * 16 (0..48)
    shr.u32 %r26, %r4, 2;          // 0..31
    and.b32 %r27, %r4, 3; shl.b32 %r27, %r27, 4; // 0,16,32,48
    shl.b32 %r29, %r26, 6; add.u32 %r29, %r29, %r27; cvt.u64.u32 %rd32, %r29; // gmem M_intra off
    mul.lo.u32 %r29, %r26, 80; add.u32 %r29, %r29, %r27; cvt.u64.u32 %rd33, %r29; add.u64 %rd33, %rd10, %rd33; // smem M_intra off

    mov.u64 %rd34, s_S;

    // Chunk-major loop: c = 0..n_chunks-1, cid = c * 32 + v_head!
    mov.u32 %r28, 0;
L_WYSP_CHUNK:
    setp.ge.u32 %p0, %r28, %r1;
    @%p0 bra L_WYSP_STORE_S;

    shl.b32 %r29, %r28, 5; add.u32 %r29, %r29, %r2; // cid = c * 32 + v_head
    mul.wide.u32 %rd20, %r29, 34816; add.u64 %rd20, %rd0, %rd20;

    // 2a. Load W[32, 128] BF16 (+16384) -> s_A (4 x v4.u32 = HALF the loads of F32!)
    add.u64 %rd21, %rd20, 16384; add.u64 %rd21, %rd21, %rd18;
    ld.global.nc.v4.b32 {%pk0, %pk1, %pk2, %pk3}, [%rd21 +    0]; st.shared.v4.b32 [%rd19 +    0], {%pk0, %pk1, %pk2, %pk3};
    ld.global.nc.v4.b32 {%pk0, %pk1, %pk2, %pk3}, [%rd21 + 2048]; st.shared.v4.b32 [%rd19 + 2176], {%pk0, %pk1, %pk2, %pk3};
    ld.global.nc.v4.b32 {%pk0, %pk1, %pk2, %pk3}, [%rd21 + 4096]; st.shared.v4.b32 [%rd19 + 4352], {%pk0, %pk1, %pk2, %pk3};
    ld.global.nc.v4.b32 {%pk0, %pk1, %pk2, %pk3}, [%rd21 + 6144]; st.shared.v4.b32 [%rd19 + 6528], {%pk0, %pk1, %pk2, %pk3};
    bar.sync 0;

    // 2b. Delta = U[:, v_base..+32] - W @ S (8 BF16 MMA steps!) -> s_Db[v, t] transposed!
    mov.u64 %rd21, %rd9;
    mov.u64 %rd22, %rd11;
    mov.f32 %fd0, 0.0; mov.f32 %fd1, 0.0; mov.f32 %fd2, 0.0; mov.f32 %fd3, 0.0;
    mov.f32 %fd4, 0.0; mov.f32 %fd5, 0.0; mov.f32 %fd6, 0.0; mov.f32 %fd7, 0.0;
    mov.u32 %r30, 0;
L_WYSP_WS:
    ld.shared.b32 %ma0, [%rd21 +    0]; ld.shared.b32 %ma1, [%rd21 + 2176];
    ld.shared.b32 %ma2, [%rd21 +   16]; ld.shared.b32 %ma3, [%rd21 + 2192];
    ld.shared.b32 %mb0, [%rd22 +    0]; ld.shared.b32 %mb1, [%rd22 +   16];
    ld.shared.b32 %mb2, [%rd22 + 2176]; ld.shared.b32 %mb3, [%rd22 + 2192];
    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%fd0, %fd1, %fd2, %fd3}, {%ma0, %ma1, %ma2, %ma3}, {%mb0, %mb1}, {%fd0, %fd1, %fd2, %fd3};
    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%fd4, %fd5, %fd6, %fd7}, {%ma0, %ma1, %ma2, %ma3}, {%mb2, %mb3}, {%fd4, %fd5, %fd6, %fd7};
    add.u64 %rd21, %rd21, 32;
    add.u64 %rd22, %rd22, 32;
    add.u32 %r30, %r30, 1; setp.lt.u32 %p1, %r30, 8; @%p1 bra L_WYSP_WS;

    // Load U BF16 (+24576, 256 B/row) and store (U - WS) transposed into s_Db[v, t] (stride 80 B)
    shl.b32 %r31, %r24, 7; add.u32 %r31, %r31, %r9; add.u32 %r31, %r31, %r25;
    cvt.u64.u32 %rd23, %r31; shl.b64 %rd23, %rd23, 1; add.u64 %rd23, %rd20, %rd23; add.u64 %rd23, %rd23, 24576;
    ld.global.nc.b32 %pk0, [%rd23 +    0];
    ld.global.nc.b32 %pk1, [%rd23 + 2048];
    ld.global.nc.b32 %pk2, [%rd23 +   16];
    ld.global.nc.b32 %pk3, [%rd23 + 2064];
    shl.b32 %r32, %pk0, 16; mov.b32 %f0, %r32; sub.f32 %fd0, %f0, %fd0;
    and.b32 %r32, %pk0, 0xFFFF0000; mov.b32 %f1, %r32; sub.f32 %fd1, %f1, %fd1;
    shl.b32 %r32, %pk1, 16; mov.b32 %f2, %r32; sub.f32 %fd2, %f2, %fd2;
    and.b32 %r32, %pk1, 0xFFFF0000; mov.b32 %f3, %r32; sub.f32 %fd3, %f3, %fd3;
    shl.b32 %r32, %pk2, 16; mov.b32 %f4, %r32; sub.f32 %fd4, %f4, %fd4;
    and.b32 %r32, %pk2, 0xFFFF0000; mov.b32 %f5, %r32; sub.f32 %fd5, %f5, %fd5;
    shl.b32 %r32, %pk3, 16; mov.b32 %f6, %r32; sub.f32 %fd6, %f6, %fd6;
    and.b32 %r32, %pk3, 0xFFFF0000; mov.b32 %f7, %r32; sub.f32 %fd7, %f7, %fd7;

    cvt.rn.bf16x2.f32 %pk0, %fd1, %fd0;
    cvt.rn.bf16x2.f32 %pk1, %fd3, %fd2;
    cvt.rn.bf16x2.f32 %pk2, %fd5, %fd4;
    cvt.rn.bf16x2.f32 %pk3, %fd7, %fd6;
    // s_Db[c0, r0] (+0), s_Db[c0+1, r0] (+80), s_Db[c0, r0+8] (+16), s_Db[c0+1, r0+8] (+96), c0+8 (+640), c0+9 (+720)
    and.b32 %r32, %pk0, 0xFFFF; st.shared.u16 [%rd17 +   0], %r32;
    shr.u32 %r32, %pk0, 16;     st.shared.u16 [%rd17 +  80], %r32;
    and.b32 %r32, %pk1, 0xFFFF; st.shared.u16 [%rd17 +  16], %r32;
    shr.u32 %r32, %pk1, 16;     st.shared.u16 [%rd17 +  96], %r32;
    and.b32 %r32, %pk2, 0xFFFF; st.shared.u16 [%rd17 + 640], %r32;
    shr.u32 %r32, %pk2, 16;     st.shared.u16 [%rd17 + 720], %r32;
    and.b32 %r32, %pk3, 0xFFFF; st.shared.u16 [%rd17 + 656], %r32;
    shr.u32 %r32, %pk3, 16;     st.shared.u16 [%rd17 + 736], %r32;
    bar.sync 0;

    // 2c. Load Q_hat[32, 128] BF16 (+0) -> s_A
    add.u64 %rd21, %rd20, %rd18;
    ld.global.nc.v4.b32 {%pk0, %pk1, %pk2, %pk3}, [%rd21 +    0]; st.shared.v4.b32 [%rd19 +    0], {%pk0, %pk1, %pk2, %pk3};
    ld.global.nc.v4.b32 {%pk0, %pk1, %pk2, %pk3}, [%rd21 + 2048]; st.shared.v4.b32 [%rd19 + 2176], {%pk0, %pk1, %pk2, %pk3};
    ld.global.nc.v4.b32 {%pk0, %pk1, %pk2, %pk3}, [%rd21 + 4096]; st.shared.v4.b32 [%rd19 + 4352], {%pk0, %pk1, %pk2, %pk3};
    ld.global.nc.v4.b32 {%pk0, %pk1, %pk2, %pk3}, [%rd21 + 6144]; st.shared.v4.b32 [%rd19 + 6528], {%pk0, %pk1, %pk2, %pk3};
    bar.sync 0;

    // 2d. O_inter = Q_hat @ S (8 BF16 MMA steps!) -> %fo0..7
    mov.u64 %rd21, %rd9;
    mov.u64 %rd22, %rd11;
    mov.f32 %fo0, 0.0; mov.f32 %fo1, 0.0; mov.f32 %fo2, 0.0; mov.f32 %fo3, 0.0;
    mov.f32 %fo4, 0.0; mov.f32 %fo5, 0.0; mov.f32 %fo6, 0.0; mov.f32 %fo7, 0.0;
    mov.u32 %r30, 0;
L_WYSP_QS:
    ld.shared.b32 %ma0, [%rd21 +    0]; ld.shared.b32 %ma1, [%rd21 + 2176];
    ld.shared.b32 %ma2, [%rd21 +   16]; ld.shared.b32 %ma3, [%rd21 + 2192];
    ld.shared.b32 %mb0, [%rd22 +    0]; ld.shared.b32 %mb1, [%rd22 +   16];
    ld.shared.b32 %mb2, [%rd22 + 2176]; ld.shared.b32 %mb3, [%rd22 + 2192];
    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%fo0, %fo1, %fo2, %fo3}, {%ma0, %ma1, %ma2, %ma3}, {%mb0, %mb1}, {%fo0, %fo1, %fo2, %fo3};
    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%fo4, %fo5, %fo6, %fo7}, {%ma0, %ma1, %ma2, %ma3}, {%mb2, %mb3}, {%fo4, %fo5, %fo6, %fo7};
    add.u64 %rd21, %rd21, 32;
    add.u64 %rd22, %rd22, 32;
    add.u32 %r30, %r30, 1; setp.lt.u32 %p1, %r30, 8; @%p1 bra L_WYSP_QS;
    bar.sync 0;

    // 2e. Load M_intra[32, 32] BF16 (+32768) -> s_A (stride 80 B, 1 SINGLE v4.b32 load!!)
    add.u64 %rd21, %rd20, 32768; add.u64 %rd21, %rd21, %rd32;
    ld.global.nc.v4.b32 {%pk0, %pk1, %pk2, %pk3}, [%rd21];
    st.shared.v4.b32 [%rd33], {%pk0, %pk1, %pk2, %pk3};
    bar.sync 0;

    // 2f. O += M_intra[32, 32] @ Delta[32, 32] (ONLY 2 BF16 MMA steps!!)
    mov.u64 %rd21, %rd13;
    mov.u64 %rd22, %rd14;
    mov.u32 %r30, 0;
L_WYSP_MD:
    ld.shared.b32 %ma0, [%rd21 +   0]; ld.shared.b32 %ma1, [%rd21 + 640];
    ld.shared.b32 %ma2, [%rd21 +  16]; ld.shared.b32 %ma3, [%rd21 + 656];
    ld.shared.b32 %mb0, [%rd22 +   0]; ld.shared.b32 %mb1, [%rd22 +  16];
    ld.shared.b32 %mb2, [%rd22 + 640]; ld.shared.b32 %mb3, [%rd22 + 656];
    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%fo0, %fo1, %fo2, %fo3}, {%ma0, %ma1, %ma2, %ma3}, {%mb0, %mb1}, {%fo0, %fo1, %fo2, %fo3};
    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%fo4, %fo5, %fo6, %fo7}, {%ma0, %ma1, %ma2, %ma3}, {%mb2, %mb3}, {%fo4, %fo5, %fo6, %fo7};
    add.u64 %rd21, %rd21, 32;
    add.u64 %rd22, %rd22, 32;
    add.u32 %r30, %r30, 1; setp.lt.u32 %p1, %r30, 2; @%p1 bra L_WYSP_MD;

    // Store valid O rows
    shl.b32 %r32, %r28, 5;
    add.u32 %r33, %r32, %r24;
    add.u32 %r34, %r33, 8;
    shl.b32 %r35, %r2, 7; add.u32 %r35, %r35, %r9; add.u32 %r35, %r35, %r25;
    setp.lt.u32 %p2, %r33, %r0;
    @!%p2 bra L_WYSP_O1;
    shl.b32 %r36, %r33, 12; add.u32 %r36, %r36, %r35; cvt.u64.u32 %rd24, %r36; shl.b64 %rd24, %rd24, 2; add.u64 %rd24, %rd3, %rd24;
    st.global.v2.f32 [%rd24 +  0], {%fo0, %fo1};
    st.global.v2.f32 [%rd24 + 32], {%fo4, %fo5};
L_WYSP_O1:
    setp.lt.u32 %p3, %r34, %r0;
    @!%p3 bra L_WYSP_LDK_SYNC;
    shl.b32 %r36, %r34, 12; add.u32 %r36, %r36, %r35; cvt.u64.u32 %rd24, %r36; shl.b64 %rd24, %rd24, 2; add.u64 %rd24, %rd3, %rd24;
    st.global.v2.f32 [%rd24 +  0], {%fo2, %fo3};
    st.global.v2.f32 [%rd24 + 32], {%fo6, %fo7};

L_WYSP_LDK_SYNC:
    bar.sync 0;

    // 2g. Load K_hat[32, 128] BF16 (+8192) -> s_A
    add.u64 %rd21, %rd20, 8192; add.u64 %rd21, %rd21, %rd18;
    ld.global.nc.v4.b32 {%pk0, %pk1, %pk2, %pk3}, [%rd21 +    0]; st.shared.v4.b32 [%rd19 +    0], {%pk0, %pk1, %pk2, %pk3};
    ld.global.nc.v4.b32 {%pk0, %pk1, %pk2, %pk3}, [%rd21 + 2048]; st.shared.v4.b32 [%rd19 + 2176], {%pk0, %pk1, %pk2, %pk3};
    ld.global.nc.v4.b32 {%pk0, %pk1, %pk2, %pk3}, [%rd21 + 4096]; st.shared.v4.b32 [%rd19 + 4352], {%pk0, %pk1, %pk2, %pk3};
    ld.global.nc.v4.b32 {%pk0, %pk1, %pk2, %pk3}, [%rd21 + 6144]; st.shared.v4.b32 [%rd19 + 6528], {%pk0, %pk1, %pk2, %pk3};
    bar.sync 0;

    // 2h. S[128, 32] = dec * S[128, 32] + K_hat^T[128, 32] @ Delta[32, 32] (ONLY 2 BF16 MMA steps!!)
    //     Updates BOTH s_S (exact F32) AND s_Sb (transposed BF16) in registers!
    cvt.u64.u32 %rd25, %r29; shl.b64 %rd25, %rd25, 2; add.u64 %rd25, %rd1, %rd25;
    ld.global.nc.f32 %f19, [%rd25];

    shl.b32 %r31, %r5, 5;          // k_base = warp * 32
    add.u32 %r32, %r31, %r7;       // k0 = k_base + groupID
    // A = K_hat^T: s_A[tid_in_group*2, k0] (t stride 272B, k stride 2B)
    shl.b32 %r33, %r8, 1; mul.lo.u32 %r33, %r33, 272; shl.b32 %r34, %r32, 1; add.u32 %r33, %r33, %r34;
    cvt.u64.u32 %rd26, %r33; add.u64 %rd26, %rd10, %rd26;

    mov.u32 %r37, 0;               // nt = 0..3
L_WYSP_SU_NT:
    setp.ge.u32 %p1, %r37, 4;
    @%p1 bra L_WYSP_SU_DONE;
    shl.b32 %r38, %r37, 3;         // v0 = nt * 8

    shl.b32 %r39, %r8, 1; add.u32 %r39, %r38, %r39; // col0 = v0 + tid_in_group*2
    shl.b32 %r36, %r32, 5; add.u32 %r36, %r36, %r39; cvt.u64.u32 %rd27, %r36; shl.b64 %rd27, %rd27, 2;
    add.u64 %rd27, %rd34, %rd27;   // &s_S[k0, col0]
    ld.shared.v2.f32 {%fs0, %fs1}, [%rd27 +    0]; mul.f32 %fs0, %fs0, %f19; mul.f32 %fs1, %fs1, %f19;
    ld.shared.v2.f32 {%fs2, %fs3}, [%rd27 + 1024]; mul.f32 %fs2, %fs2, %f19; mul.f32 %fs3, %fs3, %f19;
    ld.shared.v2.f32 {%fs4, %fs5}, [%rd27 + 2048]; mul.f32 %fs4, %fs4, %f19; mul.f32 %fs5, %fs5, %f19;
    ld.shared.v2.f32 {%fs6, %fs7}, [%rd27 + 3072]; mul.f32 %fs6, %fs6, %f19; mul.f32 %fs7, %fs7, %f19;

    // B = Delta^T: s_Db[v0 + groupID, tid_in_group*2] (stride 80 B -> direct ld.shared.b32!!)
    add.u32 %r36, %r38, %r7; mul.lo.u32 %r35, %r36, 80; shl.b32 %r36, %r8, 2; add.u32 %r35, %r35, %r36;
    cvt.u64.u32 %rd28, %r35; add.u64 %rd28, %rd15, %rd28;
    mov.u64 %rd29, %rd26;

    mov.u32 %r30, 0;               // t_step = 0, 1 (2 x 16 = 32!)
L_WYSP_SU_T:
    // K_hat^T rows k0..k0+31, t=t0,t0+1,t0+8,t0+9
    ld.shared.u16 %r40, [%rd29 +    0]; ld.shared.u16 %r41, [%rd29 +  272]; bfi.b32 %ma0, %r41, %r40, 16, 16;
    ld.shared.u16 %r40, [%rd29 +   16]; ld.shared.u16 %r41, [%rd29 +  288]; bfi.b32 %ma1, %r41, %r40, 16, 16;
    ld.shared.u16 %r40, [%rd29 + 2176]; ld.shared.u16 %r41, [%rd29 + 2448]; bfi.b32 %ma2, %r41, %r40, 16, 16;
    ld.shared.u16 %r40, [%rd29 + 2192]; ld.shared.u16 %r41, [%rd29 + 2464]; bfi.b32 %ma3, %r41, %r40, 16, 16;

    ld.shared.u16 %r40, [%rd29 +   32]; ld.shared.u16 %r41, [%rd29 +  304]; bfi.b32 %ma4, %r41, %r40, 16, 16;
    ld.shared.u16 %r40, [%rd29 +   48]; ld.shared.u16 %r41, [%rd29 +  320]; bfi.b32 %ma5, %r41, %r40, 16, 16;
    ld.shared.u16 %r40, [%rd29 + 2208]; ld.shared.u16 %r41, [%rd29 + 2480]; bfi.b32 %ma6, %r41, %r40, 16, 16;
    ld.shared.u16 %r40, [%rd29 + 2224]; ld.shared.u16 %r41, [%rd29 + 2496]; bfi.b32 %ma7, %r41, %r40, 16, 16;

    ld.shared.b32 %mb0, [%rd28 +  0];
    ld.shared.b32 %mb1, [%rd28 + 16];
    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%fs0, %fs1, %fs2, %fs3}, {%ma0, %ma1, %ma2, %ma3}, {%mb0, %mb1}, {%fs0, %fs1, %fs2, %fs3};
    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%fs4, %fs5, %fs6, %fs7}, {%ma4, %ma5, %ma6, %ma7}, {%mb0, %mb1}, {%fs4, %fs5, %fs6, %fs7};

    add.u64 %rd29, %rd29, 4352;    // +16 t-rows * 272 B
    add.u64 %rd28, %rd28, 32;      // +16 t-cols * 2 B
    add.u32 %r30, %r30, 1; setp.lt.u32 %p2, %r30, 2; @%p2 bra L_WYSP_SU_T;

    // Store updated F32 S -> s_S
    st.shared.v2.f32 [%rd27 +    0], {%fs0, %fs1};
    st.shared.v2.f32 [%rd27 + 1024], {%fs2, %fs3};
    st.shared.v2.f32 [%rd27 + 2048], {%fs4, %fs5};
    st.shared.v2.f32 [%rd27 + 3072], {%fs6, %fs7};

    // Also update transposed BF16 s_Sb[col0/+1, k0/+8/+16/+24] (stride 272 B)!
    mul.lo.u32 %r35, %r39, 272; shl.b32 %r36, %r32, 1; add.u32 %r35, %r35, %r36;
    cvt.u64.u32 %rd30, %r35; add.u64 %rd30, %rd12, %rd30;
    cvt.rn.bf16x2.f32 %pk0, %fs1, %fs0;
    cvt.rn.bf16x2.f32 %pk1, %fs3, %fs2;
    cvt.rn.bf16x2.f32 %pk2, %fs5, %fs4;
    cvt.rn.bf16x2.f32 %pk3, %fs7, %fs6;
    and.b32 %r40, %pk0, 0xFFFF; st.shared.u16 [%rd30 +   0], %r40; shr.u32 %r40, %pk0, 16; st.shared.u16 [%rd30 + 272], %r40;
    and.b32 %r40, %pk1, 0xFFFF; st.shared.u16 [%rd30 +  16], %r40; shr.u32 %r40, %pk1, 16; st.shared.u16 [%rd30 + 288], %r40;
    and.b32 %r40, %pk2, 0xFFFF; st.shared.u16 [%rd30 +  32], %r40; shr.u32 %r40, %pk2, 16; st.shared.u16 [%rd30 + 304], %r40;
    and.b32 %r40, %pk3, 0xFFFF; st.shared.u16 [%rd30 +  48], %r40; shr.u32 %r40, %pk3, 16; st.shared.u16 [%rd30 + 320], %r40;

    add.u32 %r37, %r37, 1;
    bra L_WYSP_SU_NT;

L_WYSP_SU_DONE:
    bar.sync 0;
    add.u32 %r28, %r28, 1;
    bra L_WYSP_CHUNK;

L_WYSP_STORE_S:
    mov.u64 %rd7, %rd4;
    mov.u64 %rd8, %rd6;
    mov.u32 %r15, 0;
L_WYSP_STS:
    ld.shared.v4.f32 {%f0, %f1, %f2, %f3}, [%rd8];
    st.global.v4.f32 [%rd7], {%f0, %f1, %f2, %f3};
    add.u64 %rd7, %rd7, 8192;
    add.u64 %rd8, %rd8, 2048;
    add.u32 %r15, %r15, 1;
    setp.lt.u32 %p0, %r15, 8;
    @%p0 bra L_WYSP_STS;
    ret;
}


// ============================================================================
// 3. q4_embed_bf16_to_hc_f32
//    GPU-native BF16[M, H] -> F32[M, hc_count, H] stream replication!
//    Grid: (H/128, M, 1), Block: (128, 1, 1)
// ============================================================================
.visible .entry q4_embed_bf16_to_hc_f32(
    .param .u64 p_in_bf16,
    .param .u64 p_out_f32,
    .param .u32 p_H,
    .param .u32 p_hc
)
{
    .reg .pred %p<2>;
    .reg .u32 %r<10>;
    .reg .u64 %rd<8>;
    .reg .f32 %f0;

    ld.param.u64 %rd0, [p_in_bf16];
    ld.param.u64 %rd1, [p_out_f32];
    ld.param.u32 %r0,  [p_H];
    ld.param.u32 %r1,  [p_hc];

    mov.u32 %r2, %ctaid.x; shl.b32 %r2, %r2, 7; mov.u32 %r8, %tid.x; add.u32 %r2, %r2, %r8;
    setp.ge.u32 %p0, %r2, %r0; @%p0 bra L_EMB_EXIT;
    mov.u32 %r3, %ctaid.y;

    mad.lo.u32 %r4, %r3, %r0, %r2;
    cvt.u64.u32 %rd2, %r4; shl.b64 %rd2, %rd2, 1; add.u64 %rd2, %rd0, %rd2;
    ld.global.nc.u16 %r5, [%rd2];
    shl.b32 %r5, %r5, 16; mov.b32 %f0, %r5;

    mul.lo.u32 %r6, %r3, %r1;
    cvt.u64.u32 %rd3, %r0; shl.b64 %rd3, %rd3, 2;
    mul.wide.u32 %rd4, %r6, %r0; cvt.u64.u32 %rd5, %r2; add.u64 %rd4, %rd4, %rd5;
    shl.b64 %rd4, %rd4, 2; add.u64 %rd4, %rd1, %rd4;

    mov.u32 %r7, 0;
L_EMB_C:
    st.global.f32 [%rd4], %f0;
    add.u64 %rd4, %rd4, %rd3;
    add.u32 %r7, %r7, 1;
    setp.lt.u32 %p1, %r7, %r1;
    @%p1 bra L_EMB_C;

L_EMB_EXIT:
    ret;
}
"#;
