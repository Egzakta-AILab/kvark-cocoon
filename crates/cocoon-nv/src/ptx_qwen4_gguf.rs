//! Portable `sm_80+` Native GGUF PTX 8.0 Kernels for Qwen4 / `Egzakta/Kvark-Sparkle-2.2-35B-A3B-GGUF`.
//!
//! Pure ASCII PTX 8.0 (`sm_80` portable across Ampere/Ada/Hopper/Blackwell `sm_80..sm_121`,
//! `0` bare f32 ops, `0 B` static & dynamic SMEM, `0` global atomics, `0` register spills,
//! 100% CUDA-Graph capturable, `0-ULP` batch-invariant `M=1 == M=4 == M=8 == M=64`, and
//! `0-ULP` placement-invariant `d_slab == d_exp_ptrs`):
//! 1. `q4_gguf_embed_f32`          - Embedding lookup (`Q8_0`/`Q4_K`/`Q5_K`/`Q6_K` -> `BF16` and/or `F32`)
//! 2. `q4_gguf_gemm_q8_0_f32`      - Dense GEMM/GEMV (`Q8_0`, `M_TILE=4`, optional scale & accum)
//! 3. `q4_gguf_gemm_q4_k_f32`      - Dense GEMM/GEMV (`Q4_K`, `M_TILE=4`, optional scale & accum)
//! 4. `q4_gguf_gemm_q5_k_f32`      - Dense GEMM/GEMV (`Q5_K`, `M_TILE=4`, optional scale & accum)
//! 5. `q4_gguf_gemm_q6_k_f32`      - Dense GEMM/GEMV (`Q6_K`, `M_TILE=4`, optional scale & accum)
//! 6. `q4_gguf_moe_up_swiglu_f32`  - Routed MoE fused `gate`/`up` + SwiGLU (`Q8_0`/`Q4_K`/`Q5_K`/`Q6_K`, `d_slab` or `d_exp_ptrs`)
//! 7. `q4_gguf_moe_down_reduce_f32`- Routed MoE `down` + canonical ascending `k=0..K-1` weighted sum (`0-ULP` BI)
//!
//! Formally verified in `proofs/qwen4_sparkle22_gguf_safety.lean`.

pub fn source_lf_bytes() -> Vec<u8> {
    PTX_QWEN4_GGUF
        .as_bytes()
        .iter()
        .copied()
        .filter(|&b| b != b'\r')
        .collect()
}

pub const PTX_QWEN4_GGUF: &str = r#"
.version 8.0
.target sm_80
.address_size 64

// ============================================================================
// 1. q4_gguf_embed_f32
//    Grid: (m, ceil(h / 256), 1), Block: (256, 1, 1)
//    Dequantizes token embedding rows from Q8_0 (8), Q4_K (12), Q5_K (13),
//    or Q6_K (14) into BF16 (if p_out_bf16 != 0) and/or F32 (if p_out_f32 != 0).
// ============================================================================
.visible .entry q4_gguf_embed_f32(
    .param .u64 p_emb,
    .param .u64 p_tok_ids,
    .param .u64 p_out_bf16,
    .param .u64 p_out_f32,
    .param .u32 p_m,
    .param .u32 p_h,
    .param .u32 p_vocab,
    .param .u32 p_ty
) {
    .reg .pred %p<10>;
    .reg .b16 %h<4>;
    .reg .s32 %rs<6>;
    .reg .u32 %r<28>;
    .reg .u64 %rd<14>;
    .reg .f32 %f<10>;

    ld.param.u64 %rd0, [p_emb];
    ld.param.u64 %rd1, [p_tok_ids];
    ld.param.u64 %rd2, [p_out_bf16];
    ld.param.u64 %rd3, [p_out_f32];
    ld.param.u32 %r0, [p_m];
    ld.param.u32 %r1, [p_h];
    ld.param.u32 %r2, [p_vocab];
    ld.param.u32 %r3, [p_ty];

    mov.u32 %r4, %ctaid.x;          // tok_i
    setp.ge.u32 %p0, %r4, %r0;
    @%p0 bra L_EMB_EXIT;

    mov.u32 %r5, %ctaid.y;
    shl.b32 %r5, %r5, 8;
    mov.u32 %r6, %tid.x;
    add.u32 %r5, %r5, %r6;          // col
    setp.ge.u32 %p1, %r5, %r1;
    @%p1 bra L_EMB_EXIT;

    mul.wide.u32 %rd4, %r4, 4;
    add.u64 %rd5, %rd1, %rd4;
    ld.global.nc.u32 %r7, [%rd5];   // tok_id
    setp.ge.u32 %p2, %r7, %r2;
    @%p2 mov.f32 %f0, 0f00000000;
    @%p2 bra L_EMB_STORE;

    // Dispatch on GGML type: 8=Q8_0, 12=Q4_K, 13=Q5_K, 14=Q6_K
    setp.eq.u32 %p3, %r3, 8;
    @%p3 bra L_EMB_Q8_0;
    setp.eq.u32 %p4, %r3, 12;
    @%p4 bra L_EMB_Q4_K;
    setp.eq.u32 %p5, %r3, 13;
    @%p5 bra L_EMB_Q5_K;
    setp.eq.u32 %p6, %r3, 14;
    @%p6 bra L_EMB_Q6_K;
    mov.f32 %f0, 0f00000000;
    bra L_EMB_STORE;

L_EMB_Q8_0:
    shr.u32 %r8, %r1, 5;            // nb = h / 32
    mul.lo.u32 %r9, %r8, 34;        // row_bytes
    mul.wide.u32 %rd6, %r7, %r9;
    shr.u32 %r10, %r5, 5;           // blk = col / 32
    and.b32 %r11, %r5, 31;          // in_blk = col % 32
    mul.wide.u32 %rd7, %r10, 34;
    add.u64 %rd6, %rd6, %rd7;
    add.u64 %rd6, %rd0, %rd6;       // blk_ptr
    ld.global.nc.b16 %h0, [%rd6];
    cvt.f32.f16 %f1, %h0;
    add.u32 %r12, %r11, 2;
    cvt.u64.u32 %rd8, %r12;
    add.u64 %rd8, %rd6, %rd8;
    ld.global.nc.s8 %rs0, [%rd8];
    cvt.rn.f32.s32 %f2, %rs0;
    mul.rn.f32 %f0, %f1, %f2;
    bra L_EMB_STORE;

L_EMB_Q4_K:
    shr.u32 %r8, %r1, 8;            // nb = h / 256
    mul.lo.u32 %r9, %r8, 144;
    mul.wide.u32 %rd6, %r7, %r9;
    shr.u32 %r10, %r5, 8;           // blk
    and.b32 %r11, %r5, 255;         // in_blk
    mul.wide.u32 %rd7, %r10, 144;
    add.u64 %rd6, %rd6, %rd7;
    add.u64 %rd6, %rd0, %rd6;       // blk_ptr
    ld.global.nc.b16 %h0, [%rd6];
    cvt.f32.f16 %f1, %h0;           // d
    ld.global.nc.b16 %h1, [%rd6+2];
    cvt.f32.f16 %f2, %h1;           // dmin
    shr.u32 %r12, %r11, 6;          // chunk = 0..3
    shr.u32 %r13, %r11, 5;
    and.b32 %r13, %r13, 1;          // sub = 0..1
    and.b32 %r14, %r11, 31;         // l = 0..31
    shl.b32 %r15, %r12, 1;
    add.u32 %r15, %r15, %r13;       // j = 0..7
    setp.lt.u32 %p7, %r15, 4;
    @!%p7 bra L_EMB_Q4K_HI;
    add.u32 %r16, %r15, 4;
    cvt.u64.u32 %rd8, %r16;
    add.u64 %rd8, %rd6, %rd8;
    ld.global.nc.u8 %r17, [%rd8];
    and.b32 %r18, %r17, 63;         // sc
    add.u32 %r16, %r15, 8;
    cvt.u64.u32 %rd8, %r16;
    add.u64 %rd8, %rd6, %rd8;
    ld.global.nc.u8 %r17, [%rd8];
    and.b32 %r19, %r17, 63;         // mn
    bra L_EMB_Q4K_Q;
L_EMB_Q4K_HI:
    add.u32 %r16, %r15, 8;
    cvt.u64.u32 %rd8, %r16;
    add.u64 %rd8, %rd6, %rd8;
    ld.global.nc.u8 %r17, [%rd8];   // scales[j+4]
    cvt.u64.u32 %rd9, %r15;
    add.u64 %rd9, %rd6, %rd9;
    ld.global.nc.u8 %r20, [%rd9];   // scales[j-4]
    add.u32 %r16, %r15, 4;
    cvt.u64.u32 %rd9, %r16;
    add.u64 %rd9, %rd6, %rd9;
    ld.global.nc.u8 %r21, [%rd9];   // scales[j]
    and.b32 %r18, %r17, 15;
    shr.u32 %r22, %r20, 6;
    shl.b32 %r22, %r22, 4;
    or.b32 %r18, %r18, %r22;        // sc
    shr.u32 %r19, %r17, 4;
    shr.u32 %r22, %r21, 6;
    shl.b32 %r22, %r22, 4;
    or.b32 %r19, %r19, %r22;        // mn
L_EMB_Q4K_Q:
    shl.b32 %r16, %r12, 5;
    add.u32 %r16, %r16, %r14;
    add.u32 %r16, %r16, 16;
    cvt.u64.u32 %rd8, %r16;
    add.u64 %rd8, %rd6, %rd8;
    ld.global.nc.u8 %r23, [%rd8];
    and.b32 %r24, %r23, 15;
    shr.u32 %r25, %r23, 4;
    setp.eq.u32 %p8, %r13, 0;
    selp.u32 %r24, %r24, %r25, %p8;
    cvt.rn.f32.u32 %f3, %r18;
    mul.rn.f32 %f3, %f1, %f3;       // d * sc
    cvt.rn.f32.u32 %f4, %r19;
    mul.rn.f32 %f4, %f2, %f4;       // dmin * mn
    neg.f32 %f4, %f4;
    cvt.rn.f32.u32 %f5, %r24;
    fma.rn.f32 %f0, %f3, %f5, %f4;
    bra L_EMB_STORE;

L_EMB_Q5_K:
    shr.u32 %r8, %r1, 8;
    mul.lo.u32 %r9, %r8, 176;
    mul.wide.u32 %rd6, %r7, %r9;
    shr.u32 %r10, %r5, 8;
    and.b32 %r11, %r5, 255;
    mul.wide.u32 %rd7, %r10, 176;
    add.u64 %rd6, %rd6, %rd7;
    add.u64 %rd6, %rd0, %rd6;       // blk_ptr
    ld.global.nc.b16 %h0, [%rd6];
    cvt.f32.f16 %f1, %h0;
    ld.global.nc.b16 %h1, [%rd6+2];
    cvt.f32.f16 %f2, %h1;
    shr.u32 %r12, %r11, 6;
    shr.u32 %r13, %r11, 5;
    and.b32 %r13, %r13, 1;
    and.b32 %r14, %r11, 31;
    shl.b32 %r15, %r12, 1;
    add.u32 %r15, %r15, %r13;       // j = 0..7
    setp.lt.u32 %p7, %r15, 4;
    @!%p7 bra L_EMB_Q5K_HI;
    add.u32 %r16, %r15, 4;
    cvt.u64.u32 %rd8, %r16;
    add.u64 %rd8, %rd6, %rd8;
    ld.global.nc.u8 %r17, [%rd8];
    and.b32 %r18, %r17, 63;
    add.u32 %r16, %r15, 8;
    cvt.u64.u32 %rd8, %r16;
    add.u64 %rd8, %rd6, %rd8;
    ld.global.nc.u8 %r17, [%rd8];
    and.b32 %r19, %r17, 63;
    bra L_EMB_Q5K_Q;
L_EMB_Q5K_HI:
    add.u32 %r16, %r15, 8;
    cvt.u64.u32 %rd8, %r16;
    add.u64 %rd8, %rd6, %rd8;
    ld.global.nc.u8 %r17, [%rd8];
    cvt.u64.u32 %rd9, %r15;
    add.u64 %rd9, %rd6, %rd9;
    ld.global.nc.u8 %r20, [%rd9];
    add.u32 %r16, %r15, 4;
    cvt.u64.u32 %rd9, %r16;
    add.u64 %rd9, %rd6, %rd9;
    ld.global.nc.u8 %r21, [%rd9];
    and.b32 %r18, %r17, 15;
    shr.u32 %r22, %r20, 6;
    shl.b32 %r22, %r22, 4;
    or.b32 %r18, %r18, %r22;
    shr.u32 %r19, %r17, 4;
    shr.u32 %r22, %r21, 6;
    shl.b32 %r22, %r22, 4;
    or.b32 %r19, %r19, %r22;
L_EMB_Q5K_Q:
    add.u32 %r16, %r14, 16;
    cvt.u64.u32 %rd8, %r16;
    add.u64 %rd8, %rd6, %rd8;
    ld.global.nc.u8 %r26, [%rd8];   // qh[l]
    shr.u32 %r26, %r26, %r15;
    and.b32 %r26, %r26, 1;
    shl.b32 %r26, %r26, 4;          // high bit (0 or 16)
    shl.b32 %r16, %r12, 5;
    add.u32 %r16, %r16, %r14;
    add.u32 %r16, %r16, 48;
    cvt.u64.u32 %rd8, %r16;
    add.u64 %rd8, %rd6, %rd8;
    ld.global.nc.u8 %r23, [%rd8];
    and.b32 %r24, %r23, 15;
    shr.u32 %r25, %r23, 4;
    setp.eq.u32 %p8, %r13, 0;
    selp.u32 %r24, %r24, %r25, %p8;
    or.b32 %r24, %r24, %r26;
    cvt.rn.f32.u32 %f3, %r18;
    mul.rn.f32 %f3, %f1, %f3;
    cvt.rn.f32.u32 %f4, %r19;
    mul.rn.f32 %f4, %f2, %f4;
    neg.f32 %f4, %f4;
    cvt.rn.f32.u32 %f5, %r24;
    fma.rn.f32 %f0, %f3, %f5, %f4;
    bra L_EMB_STORE;

L_EMB_Q6_K:
    shr.u32 %r8, %r1, 8;
    mul.lo.u32 %r9, %r8, 210;
    mul.wide.u32 %rd6, %r7, %r9;
    shr.u32 %r10, %r5, 8;
    and.b32 %r11, %r5, 255;
    mul.wide.u32 %rd7, %r10, 210;
    add.u64 %rd6, %rd6, %rd7;
    add.u64 %rd6, %rd0, %rd6;       // blk_ptr
    ld.global.nc.b16 %h0, [%rd6+208];
    cvt.f32.f16 %f1, %h0;           // d
    shr.u32 %r12, %r11, 7;          // half = 0..1
    and.b32 %r13, %r11, 127;        // rem = 0..127
    shr.u32 %r14, %r13, 5;          // qgrp = 0..3
    and.b32 %r15, %r13, 31;         // l = 0..31
    // ql_off = half*64 + (qgrp&1)*32 + l
    shl.b32 %r16, %r12, 6;
    and.b32 %r17, %r14, 1;
    shl.b32 %r17, %r17, 5;
    add.u32 %r16, %r16, %r17;
    add.u32 %r16, %r16, %r15;
    cvt.u64.u32 %rd8, %r16;
    add.u64 %rd8, %rd6, %rd8;
    ld.global.nc.u8 %r18, [%rd8];
    and.b32 %r19, %r18, 15;
    shr.u32 %r20, %r18, 4;
    setp.lt.u32 %p7, %r14, 2;
    selp.u32 %r19, %r19, %r20, %p7; // lo4
    // qh_off = 128 + half*32 + l
    shl.b32 %r16, %r12, 5;
    add.u32 %r16, %r16, %r15;
    add.u32 %r16, %r16, 128;
    cvt.u64.u32 %rd8, %r16;
    add.u64 %rd8, %rd6, %rd8;
    ld.global.nc.u8 %r21, [%rd8];
    shl.b32 %r22, %r14, 1;
    shr.u32 %r21, %r21, %r22;
    and.b32 %r21, %r21, 3;
    shl.b32 %r21, %r21, 4;
    or.b32 %r19, %r19, %r21;        // 0..63
    mov.b32 %rs0, %r19; sub.s32 %rs0, %rs0, 32;         // q in -32..31
    // sc_off = 192 + half*8 + (l>>4) + qgrp*2
    shl.b32 %r16, %r12, 3;
    shr.u32 %r23, %r15, 4;
    add.u32 %r16, %r16, %r23;
    add.u32 %r16, %r16, %r22;
    add.u32 %r16, %r16, 192;
    cvt.u64.u32 %rd8, %r16;
    add.u64 %rd8, %rd6, %rd8;
    ld.global.nc.s8 %rs1, [%rd8];
    cvt.rn.f32.s32 %f2, %rs1;
    mul.rn.f32 %f2, %f1, %f2;       // d * sc
    cvt.rn.f32.s32 %f3, %rs0;
    mul.rn.f32 %f0, %f2, %f3;

L_EMB_STORE:
    mul.lo.u32 %r27, %r4, %r1;
    add.u32 %r27, %r27, %r5;        // tok_i * h + col
    setp.ne.u64 %p8, %rd2, 0;
    @!%p8 bra L_EMB_ST_F32;
    mul.wide.u32 %rd10, %r27, 2;
    add.u64 %rd10, %rd2, %rd10;
    cvt.rn.bf16.f32 %h2, %f0;
    st.global.b16 [%rd10], %h2;
L_EMB_ST_F32:
    setp.ne.u64 %p9, %rd3, 0;
    @!%p9 bra L_EMB_EXIT;
    mul.wide.u32 %rd11, %r27, 4;
    add.u64 %rd11, %rd3, %rd11;
    st.global.f32 [%rd11], %f0;
L_EMB_EXIT:
    ret;
}

// ============================================================================
// 2. q4_gguf_gemm_q8_0_f32
//    Grid: (ceil(n / 8), ceil(m / 4), 1), Block: (256, 1, 1)
//    8 warps/CTA = 8 rows/CTA, M_TILE=4 register blocking -> 0-ULP M=1==M=64!
// ============================================================================
.visible .entry q4_gguf_gemm_q8_0_f32(
    .param .u64 p_x,
    .param .u64 p_w,
    .param .u64 p_out,
    .param .u64 p_d_scale,
    .param .u32 p_m,
    .param .u32 p_n,
    .param .u32 p_k,
    .param .u32 p_accum
) {
    .reg .pred %p<10>;
    .reg .b16 %h<2>;
    .reg .s32 %rs<2>;
    .reg .u32 %r<16>;
    .reg .u64 %rd<18>;
    .reg .f32 %f<18>;

    ld.param.u64 %rd0, [p_x];
    ld.param.u64 %rd1, [p_w];
    ld.param.u64 %rd2, [p_out];
    ld.param.u64 %rd3, [p_d_scale];
    ld.param.u32 %r0, [p_m];
    ld.param.u32 %r1, [p_n];
    ld.param.u32 %r2, [p_k];
    ld.param.u32 %r3, [p_accum];

    mov.u32 %r4, %tid.x;
    shr.u32 %r5, %r4, 5;            // warp_id 0..7
    and.b32 %r6, %r4, 31;           // lane 0..31
    mov.u32 %r7, %ctaid.x;
    shl.b32 %r7, %r7, 3;
    add.u32 %r7, %r7, %r5;          // row
    setp.ge.u32 %p0, %r7, %r1;
    @%p0 bra L_Q8G_EXIT;

    mov.u32 %r8, %ctaid.y;
    shl.b32 %r8, %r8, 2;            // t0 = ctaid.y * 4
    setp.ge.u32 %p1, %r8, %r0;
    @%p1 bra L_Q8G_EXIT;

    add.u32 %r9, %r8, 1;
    add.u32 %r10, %r8, 2;
    add.u32 %r11, %r8, 3;
    setp.lt.u32 %p2, %r9, %r0;      // valid t1
    setp.lt.u32 %p3, %r10, %r0;     // valid t2
    setp.lt.u32 %p4, %r11, %r0;     // valid t3

    shr.u32 %r12, %r2, 5;           // nb = k / 32
    mul.lo.u32 %r13, %r12, 34;      // row_bytes
    mul.wide.u32 %rd4, %r7, %r13;
    add.u64 %rd4, %rd1, %rd4;       // blk_ptr

    mul.wide.u32 %rd5, %r2, 4;      // k_bytes
    mul.wide.u32 %rd6, %r8, %r2;
    shl.b64 %rd6, %rd6, 2;
    add.u64 %rd6, %rd0, %rd6;       // x0 base
    mul.wide.u32 %rd7, %r6, 4;
    add.u64 %rd6, %rd6, %rd7;       // x0 + lane*4
    add.u64 %rd8, %rd6, %rd5;       // x1 + lane*4
    add.u64 %rd9, %rd8, %rd5;       // x2 + lane*4
    add.u64 %rd10, %rd9, %rd5;      // x3 + lane*4

    add.u32 %r14, %r6, 2;
    cvt.u64.u32 %rd11, %r14;        // lane + 2

    mov.f32 %f0, 0f00000000;        // acc0
    mov.f32 %f1, 0f00000000;        // acc1
    mov.f32 %f2, 0f00000000;        // acc2
    mov.f32 %f3, 0f00000000;        // acc3
    mov.u32 %r15, 0;                // b = 0

L_Q8G_LOOP:
    setp.ge.u32 %p5, %r15, %r12;
    @%p5 bra L_Q8G_REDUCE;

    ld.global.nc.b16 %h0, [%rd4];
    cvt.f32.f16 %f4, %h0;
    add.u64 %rd12, %rd4, %rd11;
    ld.global.nc.s8 %rs0, [%rd12];
    cvt.rn.f32.s32 %f5, %rs0;
    mul.rn.f32 %f6, %f4, %f5;       // w

    ld.global.nc.f32 %f7, [%rd6];
    fma.rn.f32 %f0, %f6, %f7, %f0;
    @%p2 ld.global.nc.f32 %f8, [%rd8];
    @%p2 fma.rn.f32 %f1, %f6, %f8, %f1;
    @%p3 ld.global.nc.f32 %f9, [%rd9];
    @%p3 fma.rn.f32 %f2, %f6, %f9, %f2;
    @%p4 ld.global.nc.f32 %f10, [%rd10];
    @%p4 fma.rn.f32 %f3, %f6, %f10, %f3;

    add.u64 %rd4, %rd4, 34;
    add.u64 %rd6, %rd6, 128;
    add.u64 %rd8, %rd8, 128;
    add.u64 %rd9, %rd9, 128;
    add.u64 %rd10, %rd10, 128;
    add.u32 %r15, %r15, 1;
    bra L_Q8G_LOOP;

L_Q8G_REDUCE:
    shfl.sync.bfly.b32 %f11, %f0, 16, 0x1f, 0xffffffff; add.rn.f32 %f0, %f0, %f11;
    shfl.sync.bfly.b32 %f11, %f0,  8, 0x1f, 0xffffffff; add.rn.f32 %f0, %f0, %f11;
    shfl.sync.bfly.b32 %f11, %f0,  4, 0x1f, 0xffffffff; add.rn.f32 %f0, %f0, %f11;
    shfl.sync.bfly.b32 %f11, %f0,  2, 0x1f, 0xffffffff; add.rn.f32 %f0, %f0, %f11;
    shfl.sync.bfly.b32 %f11, %f0,  1, 0x1f, 0xffffffff; add.rn.f32 %f0, %f0, %f11;

    shfl.sync.bfly.b32 %f11, %f1, 16, 0x1f, 0xffffffff; add.rn.f32 %f1, %f1, %f11;
    shfl.sync.bfly.b32 %f11, %f1,  8, 0x1f, 0xffffffff; add.rn.f32 %f1, %f1, %f11;
    shfl.sync.bfly.b32 %f11, %f1,  4, 0x1f, 0xffffffff; add.rn.f32 %f1, %f1, %f11;
    shfl.sync.bfly.b32 %f11, %f1,  2, 0x1f, 0xffffffff; add.rn.f32 %f1, %f1, %f11;
    shfl.sync.bfly.b32 %f11, %f1,  1, 0x1f, 0xffffffff; add.rn.f32 %f1, %f1, %f11;

    shfl.sync.bfly.b32 %f11, %f2, 16, 0x1f, 0xffffffff; add.rn.f32 %f2, %f2, %f11;
    shfl.sync.bfly.b32 %f11, %f2,  8, 0x1f, 0xffffffff; add.rn.f32 %f2, %f2, %f11;
    shfl.sync.bfly.b32 %f11, %f2,  4, 0x1f, 0xffffffff; add.rn.f32 %f2, %f2, %f11;
    shfl.sync.bfly.b32 %f11, %f2,  2, 0x1f, 0xffffffff; add.rn.f32 %f2, %f2, %f11;
    shfl.sync.bfly.b32 %f11, %f2,  1, 0x1f, 0xffffffff; add.rn.f32 %f2, %f2, %f11;

    shfl.sync.bfly.b32 %f11, %f3, 16, 0x1f, 0xffffffff; add.rn.f32 %f3, %f3, %f11;
    shfl.sync.bfly.b32 %f11, %f3,  8, 0x1f, 0xffffffff; add.rn.f32 %f3, %f3, %f11;
    shfl.sync.bfly.b32 %f11, %f3,  4, 0x1f, 0xffffffff; add.rn.f32 %f3, %f3, %f11;
    shfl.sync.bfly.b32 %f11, %f3,  2, 0x1f, 0xffffffff; add.rn.f32 %f3, %f3, %f11;
    shfl.sync.bfly.b32 %f11, %f3,  1, 0x1f, 0xffffffff; add.rn.f32 %f3, %f3, %f11;

    setp.ne.u32 %p6, %r6, 0;
    @%p6 bra L_Q8G_EXIT;

    setp.ne.u64 %p7, %rd3, 0;
    setp.ne.u32 %p8, %r3, 0;
    mul.wide.u32 %rd13, %r1, 4;     // n_bytes
    mul.wide.u32 %rd14, %r8, %r1;
    cvt.u64.u32 %rd15, %r7;
    add.u64 %rd14, %rd14, %rd15;
    shl.b64 %rd14, %rd14, 2;
    add.u64 %rd14, %rd2, %rd14;     // &out[t0 * n + row]

    // t0
    @!%p7 bra L_Q8G_S0;
    mul.wide.u32 %rd16, %r8, 4;
    add.u64 %rd16, %rd3, %rd16;
    ld.global.nc.f32 %f12, [%rd16];
    mul.rn.f32 %f0, %f0, %f12;
L_Q8G_S0:
    @!%p8 bra L_Q8G_W0;
    ld.global.f32 %f13, [%rd14];
    add.rn.f32 %f0, %f0, %f13;
L_Q8G_W0:
    st.global.f32 [%rd14], %f0;

    // t1
    @!%p2 bra L_Q8G_EXIT;
    add.u64 %rd14, %rd14, %rd13;
    @!%p7 bra L_Q8G_S1;
    mul.wide.u32 %rd16, %r9, 4;
    add.u64 %rd16, %rd3, %rd16;
    ld.global.nc.f32 %f12, [%rd16];
    mul.rn.f32 %f1, %f1, %f12;
L_Q8G_S1:
    @!%p8 bra L_Q8G_W1;
    ld.global.f32 %f13, [%rd14];
    add.rn.f32 %f1, %f1, %f13;
L_Q8G_W1:
    st.global.f32 [%rd14], %f1;

    // t2
    @!%p3 bra L_Q8G_EXIT;
    add.u64 %rd14, %rd14, %rd13;
    @!%p7 bra L_Q8G_S2;
    mul.wide.u32 %rd16, %r10, 4;
    add.u64 %rd16, %rd3, %rd16;
    ld.global.nc.f32 %f12, [%rd16];
    mul.rn.f32 %f2, %f2, %f12;
L_Q8G_S2:
    @!%p8 bra L_Q8G_W2;
    ld.global.f32 %f13, [%rd14];
    add.rn.f32 %f2, %f2, %f13;
L_Q8G_W2:
    st.global.f32 [%rd14], %f2;

    // t3
    @!%p4 bra L_Q8G_EXIT;
    add.u64 %rd14, %rd14, %rd13;
    @!%p7 bra L_Q8G_S3;
    mul.wide.u32 %rd16, %r11, 4;
    add.u64 %rd16, %rd3, %rd16;
    ld.global.nc.f32 %f12, [%rd16];
    mul.rn.f32 %f3, %f3, %f12;
L_Q8G_S3:
    @!%p8 bra L_Q8G_W3;
    ld.global.f32 %f13, [%rd14];
    add.rn.f32 %f3, %f3, %f13;
L_Q8G_W3:
    st.global.f32 [%rd14], %f3;

L_Q8G_EXIT:
    ret;
}

// ============================================================================
// 3. q4_gguf_gemm_q4_k_f32
//    Grid: (ceil(n / 8), ceil(m / 4), 1), Block: (256, 1, 1)
// ============================================================================
.visible .entry q4_gguf_gemm_q4_k_f32(
    .param .u64 p_x,
    .param .u64 p_w,
    .param .u64 p_out,
    .param .u64 p_d_scale,
    .param .u32 p_m,
    .param .u32 p_n,
    .param .u32 p_k,
    .param .u32 p_accum
) {
    .reg .pred %p<10>;
    .reg .b16 %h<2>;
    .reg .u32 %r<28>;
    .reg .u64 %rd<18>;
    .reg .f32 %f<22>;

    ld.param.u64 %rd0, [p_x];
    ld.param.u64 %rd1, [p_w];
    ld.param.u64 %rd2, [p_out];
    ld.param.u64 %rd3, [p_d_scale];
    ld.param.u32 %r0, [p_m];
    ld.param.u32 %r1, [p_n];
    ld.param.u32 %r2, [p_k];
    ld.param.u32 %r3, [p_accum];

    mov.u32 %r4, %tid.x;
    shr.u32 %r5, %r4, 5;
    and.b32 %r6, %r4, 31;           // lane 0..31
    mov.u32 %r7, %ctaid.x;
    shl.b32 %r7, %r7, 3;
    add.u32 %r7, %r7, %r5;          // row
    setp.ge.u32 %p0, %r7, %r1;
    @%p0 bra L_Q4K_EXIT;

    mov.u32 %r8, %ctaid.y;
    shl.b32 %r8, %r8, 2;            // t0
    setp.ge.u32 %p1, %r8, %r0;
    @%p1 bra L_Q4K_EXIT;

    add.u32 %r9, %r8, 1;
    add.u32 %r10, %r8, 2;
    add.u32 %r11, %r8, 3;
    setp.lt.u32 %p2, %r9, %r0;
    setp.lt.u32 %p3, %r10, %r0;
    setp.lt.u32 %p4, %r11, %r0;

    shr.u32 %r12, %r2, 8;           // nb = k / 256
    mul.lo.u32 %r13, %r12, 144;
    mul.wide.u32 %rd4, %r7, %r13;
    add.u64 %rd4, %rd1, %rd4;       // blk_ptr

    mul.wide.u32 %rd5, %r2, 4;      // k_bytes
    mul.wide.u32 %rd6, %r8, %r2;
    shl.b64 %rd6, %rd6, 2;
    add.u64 %rd6, %rd0, %rd6;
    mul.wide.u32 %rd7, %r6, 4;
    add.u64 %rd6, %rd6, %rd7;       // x0 + lane*4
    add.u64 %rd8, %rd6, %rd5;
    add.u64 %rd9, %rd8, %rd5;
    add.u64 %rd10, %rd9, %rd5;

    mov.f32 %f0, 0f00000000;
    mov.f32 %f1, 0f00000000;
    mov.f32 %f2, 0f00000000;
    mov.f32 %f3, 0f00000000;
    mov.u32 %r14, 0;                // b = 0

L_Q4K_BLK:
    setp.ge.u32 %p5, %r14, %r12;
    @%p5 bra L_Q4K_REDUCE;

    ld.global.nc.b16 %h0, [%rd4];
    cvt.f32.f16 %f4, %h0;           // d
    ld.global.nc.b16 %h1, [%rd4+2];
    cvt.f32.f16 %f5, %h1;           // dmin
    mov.u32 %r15, 0;                // c = 0..3

L_Q4K_CHK:
    shl.b32 %r16, %r15, 1;          // is0 = 2*c
    add.u32 %r17, %r16, 1;          // is1 = 2*c + 1
    setp.lt.u32 %p9, %r15, 2;
    @!%p9 bra L_Q4K_SCHI;
    // is0, is1 < 4
    add.u32 %r18, %r16, 4; cvt.u64.u32 %rd11, %r18; add.u64 %rd11, %rd4, %rd11;
    ld.global.nc.u8 %r19, [%rd11]; and.b32 %r20, %r19, 63;      // sc0
    ld.global.nc.u8 %r19, [%rd11+1]; and.b32 %r21, %r19, 63;    // sc1
    ld.global.nc.u8 %r19, [%rd11+4]; and.b32 %r22, %r19, 63;    // mn0
    ld.global.nc.u8 %r19, [%rd11+5]; and.b32 %r23, %r19, 63;    // mn1
    bra L_Q4K_SCDONE;
L_Q4K_SCHI:
    // is0, is1 >= 4: scales[j+4] at blk+8+j, scales[j-4] at blk+j, scales[j] at blk+4+j
    add.u32 %r18, %r16, 8; cvt.u64.u32 %rd11, %r18; add.u64 %rd11, %rd4, %rd11;
    ld.global.nc.u8 %r19, [%rd11];      // scales[is0+4]
    ld.global.nc.u8 %r24, [%rd11+1];    // scales[is1+4]
    cvt.u64.u32 %rd12, %r16; add.u64 %rd12, %rd4, %rd12;
    ld.global.nc.u8 %r25, [%rd12];      // scales[is0-4]
    ld.global.nc.u8 %r26, [%rd12+1];    // scales[is1-4]
    ld.global.nc.u8 %r27, [%rd12+4];    // scales[is0]
    and.b32 %r20, %r19, 15; shr.u32 %r25, %r25, 6; shl.b32 %r25, %r25, 4; or.b32 %r20, %r20, %r25; // sc0
    shr.u32 %r22, %r19, 4;  shr.u32 %r27, %r27, 6; shl.b32 %r27, %r27, 4; or.b32 %r22, %r22, %r27; // mn0
    ld.global.nc.u8 %r27, [%rd12+5];    // scales[is1]
    and.b32 %r21, %r24, 15; shr.u32 %r26, %r26, 6; shl.b32 %r26, %r26, 4; or.b32 %r21, %r21, %r26; // sc1
    shr.u32 %r23, %r24, 4;  shr.u32 %r27, %r27, 6; shl.b32 %r27, %r27, 4; or.b32 %r23, %r23, %r27; // mn1
L_Q4K_SCDONE:
    cvt.rn.f32.u32 %f6, %r20; mul.rn.f32 %f6, %f4, %f6;   // d_sc0
    cvt.rn.f32.u32 %f7, %r22; mul.rn.f32 %f7, %f5, %f7; neg.f32 %f7, %f7; // -dm0
    cvt.rn.f32.u32 %f8, %r21; mul.rn.f32 %f8, %f4, %f8;   // d_sc1
    cvt.rn.f32.u32 %f9, %r23; mul.rn.f32 %f9, %f5, %f9; neg.f32 %f9, %f9; // -dm1

    shl.b32 %r18, %r15, 5;
    add.u32 %r18, %r18, %r6;
    add.u32 %r18, %r18, 16;
    cvt.u64.u32 %rd11, %r18;
    add.u64 %rd11, %rd4, %rd11;
    ld.global.nc.u8 %r19, [%rd11];
    and.b32 %r20, %r19, 15;
    shr.u32 %r21, %r19, 4;
    cvt.rn.f32.u32 %f10, %r20; fma.rn.f32 %f10, %f6, %f10, %f7; // w0
    cvt.rn.f32.u32 %f11, %r21; fma.rn.f32 %f11, %f8, %f11, %f9; // w1

    ld.global.nc.f32 %f12, [%rd6];     fma.rn.f32 %f0, %f10, %f12, %f0;
    ld.global.nc.f32 %f13, [%rd6+128]; fma.rn.f32 %f0, %f11, %f13, %f0;
    @%p2 ld.global.nc.f32 %f14, [%rd8];     @%p2 fma.rn.f32 %f1, %f10, %f14, %f1;
    @%p2 ld.global.nc.f32 %f15, [%rd8+128]; @%p2 fma.rn.f32 %f1, %f11, %f15, %f1;
    @%p3 ld.global.nc.f32 %f16, [%rd9];     @%p3 fma.rn.f32 %f2, %f10, %f16, %f2;
    @%p3 ld.global.nc.f32 %f17, [%rd9+128]; @%p3 fma.rn.f32 %f2, %f11, %f17, %f2;
    @%p4 ld.global.nc.f32 %f18, [%rd10];     @%p4 fma.rn.f32 %f3, %f10, %f18, %f3;
    @%p4 ld.global.nc.f32 %f19, [%rd10+128]; @%p4 fma.rn.f32 %f3, %f11, %f19, %f3;

    add.u64 %rd6, %rd6, 256;
    add.u64 %rd8, %rd8, 256;
    add.u64 %rd9, %rd9, 256;
    add.u64 %rd10, %rd10, 256;
    add.u32 %r15, %r15, 1;
    setp.lt.u32 %p9, %r15, 4;
    @%p9 bra L_Q4K_CHK;

    add.u64 %rd4, %rd4, 144;
    add.u32 %r14, %r14, 1;
    bra L_Q4K_BLK;

L_Q4K_REDUCE:
    shfl.sync.bfly.b32 %f20, %f0, 16, 0x1f, 0xffffffff; add.rn.f32 %f0, %f0, %f20;
    shfl.sync.bfly.b32 %f20, %f0,  8, 0x1f, 0xffffffff; add.rn.f32 %f0, %f0, %f20;
    shfl.sync.bfly.b32 %f20, %f0,  4, 0x1f, 0xffffffff; add.rn.f32 %f0, %f0, %f20;
    shfl.sync.bfly.b32 %f20, %f0,  2, 0x1f, 0xffffffff; add.rn.f32 %f0, %f0, %f20;
    shfl.sync.bfly.b32 %f20, %f0,  1, 0x1f, 0xffffffff; add.rn.f32 %f0, %f0, %f20;

    shfl.sync.bfly.b32 %f20, %f1, 16, 0x1f, 0xffffffff; add.rn.f32 %f1, %f1, %f20;
    shfl.sync.bfly.b32 %f20, %f1,  8, 0x1f, 0xffffffff; add.rn.f32 %f1, %f1, %f20;
    shfl.sync.bfly.b32 %f20, %f1,  4, 0x1f, 0xffffffff; add.rn.f32 %f1, %f1, %f20;
    shfl.sync.bfly.b32 %f20, %f1,  2, 0x1f, 0xffffffff; add.rn.f32 %f1, %f1, %f20;
    shfl.sync.bfly.b32 %f20, %f1,  1, 0x1f, 0xffffffff; add.rn.f32 %f1, %f1, %f20;

    shfl.sync.bfly.b32 %f20, %f2, 16, 0x1f, 0xffffffff; add.rn.f32 %f2, %f2, %f20;
    shfl.sync.bfly.b32 %f20, %f2,  8, 0x1f, 0xffffffff; add.rn.f32 %f2, %f2, %f20;
    shfl.sync.bfly.b32 %f20, %f2,  4, 0x1f, 0xffffffff; add.rn.f32 %f2, %f2, %f20;
    shfl.sync.bfly.b32 %f20, %f2,  2, 0x1f, 0xffffffff; add.rn.f32 %f2, %f2, %f20;
    shfl.sync.bfly.b32 %f20, %f2,  1, 0x1f, 0xffffffff; add.rn.f32 %f2, %f2, %f20;

    shfl.sync.bfly.b32 %f20, %f3, 16, 0x1f, 0xffffffff; add.rn.f32 %f3, %f3, %f20;
    shfl.sync.bfly.b32 %f20, %f3,  8, 0x1f, 0xffffffff; add.rn.f32 %f3, %f3, %f20;
    shfl.sync.bfly.b32 %f20, %f3,  4, 0x1f, 0xffffffff; add.rn.f32 %f3, %f3, %f20;
    shfl.sync.bfly.b32 %f20, %f3,  2, 0x1f, 0xffffffff; add.rn.f32 %f3, %f3, %f20;
    shfl.sync.bfly.b32 %f20, %f3,  1, 0x1f, 0xffffffff; add.rn.f32 %f3, %f3, %f20;

    setp.ne.u32 %p6, %r6, 0;
    @%p6 bra L_Q4K_EXIT;

    setp.ne.u64 %p7, %rd3, 0;
    setp.ne.u32 %p8, %r3, 0;
    mul.wide.u32 %rd13, %r1, 4;
    mul.wide.u32 %rd14, %r8, %r1;
    cvt.u64.u32 %rd15, %r7;
    add.u64 %rd14, %rd14, %rd15;
    shl.b64 %rd14, %rd14, 2;
    add.u64 %rd14, %rd2, %rd14;

    @!%p7 bra L_Q4K_S0;
    mul.wide.u32 %rd16, %r8, 4; add.u64 %rd16, %rd3, %rd16; ld.global.nc.f32 %f20, [%rd16]; mul.rn.f32 %f0, %f0, %f20;
L_Q4K_S0:
    @!%p8 bra L_Q4K_W0;
    ld.global.f32 %f21, [%rd14]; add.rn.f32 %f0, %f0, %f21;
L_Q4K_W0:
    st.global.f32 [%rd14], %f0;

    @!%p2 bra L_Q4K_EXIT;
    add.u64 %rd14, %rd14, %rd13;
    @!%p7 bra L_Q4K_S1;
    mul.wide.u32 %rd16, %r9, 4; add.u64 %rd16, %rd3, %rd16; ld.global.nc.f32 %f20, [%rd16]; mul.rn.f32 %f1, %f1, %f20;
L_Q4K_S1:
    @!%p8 bra L_Q4K_W1;
    ld.global.f32 %f21, [%rd14]; add.rn.f32 %f1, %f1, %f21;
L_Q4K_W1:
    st.global.f32 [%rd14], %f1;

    @!%p3 bra L_Q4K_EXIT;
    add.u64 %rd14, %rd14, %rd13;
    @!%p7 bra L_Q4K_S2;
    mul.wide.u32 %rd16, %r10, 4; add.u64 %rd16, %rd3, %rd16; ld.global.nc.f32 %f20, [%rd16]; mul.rn.f32 %f2, %f2, %f20;
L_Q4K_S2:
    @!%p8 bra L_Q4K_W2;
    ld.global.f32 %f21, [%rd14]; add.rn.f32 %f2, %f2, %f21;
L_Q4K_W2:
    st.global.f32 [%rd14], %f2;

    @!%p4 bra L_Q4K_EXIT;
    add.u64 %rd14, %rd14, %rd13;
    @!%p7 bra L_Q4K_S3;
    mul.wide.u32 %rd16, %r11, 4; add.u64 %rd16, %rd3, %rd16; ld.global.nc.f32 %f20, [%rd16]; mul.rn.f32 %f3, %f3, %f20;
L_Q4K_S3:
    @!%p8 bra L_Q4K_W3;
    ld.global.f32 %f21, [%rd14]; add.rn.f32 %f3, %f3, %f21;
L_Q4K_W3:
    st.global.f32 [%rd14], %f3;

L_Q4K_EXIT:
    ret;
}

// ============================================================================
// 4. q4_gguf_gemm_q5_k_f32
//    Grid: (ceil(n / 8), ceil(m / 4), 1), Block: (256, 1, 1)
// ============================================================================
.visible .entry q4_gguf_gemm_q5_k_f32(
    .param .u64 p_x,
    .param .u64 p_w,
    .param .u64 p_out,
    .param .u64 p_d_scale,
    .param .u32 p_m,
    .param .u32 p_n,
    .param .u32 p_k,
    .param .u32 p_accum
) {
    .reg .pred %p<10>;
    .reg .b16 %h<2>;
    .reg .u32 %r<30>;
    .reg .u64 %rd<18>;
    .reg .f32 %f<22>;

    ld.param.u64 %rd0, [p_x];
    ld.param.u64 %rd1, [p_w];
    ld.param.u64 %rd2, [p_out];
    ld.param.u64 %rd3, [p_d_scale];
    ld.param.u32 %r0, [p_m];
    ld.param.u32 %r1, [p_n];
    ld.param.u32 %r2, [p_k];
    ld.param.u32 %r3, [p_accum];

    mov.u32 %r4, %tid.x;
    shr.u32 %r5, %r4, 5;
    and.b32 %r6, %r4, 31;
    mov.u32 %r7, %ctaid.x;
    shl.b32 %r7, %r7, 3;
    add.u32 %r7, %r7, %r5;
    setp.ge.u32 %p0, %r7, %r1;
    @%p0 bra L_Q5K_EXIT;

    mov.u32 %r8, %ctaid.y;
    shl.b32 %r8, %r8, 2;
    setp.ge.u32 %p1, %r8, %r0;
    @%p1 bra L_Q5K_EXIT;

    add.u32 %r9, %r8, 1;
    add.u32 %r10, %r8, 2;
    add.u32 %r11, %r8, 3;
    setp.lt.u32 %p2, %r9, %r0;
    setp.lt.u32 %p3, %r10, %r0;
    setp.lt.u32 %p4, %r11, %r0;

    shr.u32 %r12, %r2, 8;
    mul.lo.u32 %r13, %r12, 176;
    mul.wide.u32 %rd4, %r7, %r13;
    add.u64 %rd4, %rd1, %rd4;

    mul.wide.u32 %rd5, %r2, 4;
    mul.wide.u32 %rd6, %r8, %r2;
    shl.b64 %rd6, %rd6, 2;
    add.u64 %rd6, %rd0, %rd6;
    mul.wide.u32 %rd7, %r6, 4;
    add.u64 %rd6, %rd6, %rd7;
    add.u64 %rd8, %rd6, %rd5;
    add.u64 %rd9, %rd8, %rd5;
    add.u64 %rd10, %rd9, %rd5;

    mov.f32 %f0, 0f00000000;
    mov.f32 %f1, 0f00000000;
    mov.f32 %f2, 0f00000000;
    mov.f32 %f3, 0f00000000;
    mov.u32 %r14, 0;

L_Q5K_BLK:
    setp.ge.u32 %p5, %r14, %r12;
    @%p5 bra L_Q5K_REDUCE;

    ld.global.nc.b16 %h0, [%rd4];
    cvt.f32.f16 %f4, %h0;
    ld.global.nc.b16 %h1, [%rd4+2];
    cvt.f32.f16 %f5, %h1;
    // qh[lane] at blk + 16 + lane
    add.u32 %r18, %r6, 16; cvt.u64.u32 %rd11, %r18; add.u64 %rd11, %rd4, %rd11;
    ld.global.nc.u8 %r28, [%rd11];  // qh_byte
    mov.u32 %r15, 0;

L_Q5K_CHK:
    shl.b32 %r16, %r15, 1;
    add.u32 %r17, %r16, 1;
    setp.lt.u32 %p9, %r15, 2;
    @!%p9 bra L_Q5K_SCHI;
    add.u32 %r18, %r16, 4; cvt.u64.u32 %rd11, %r18; add.u64 %rd11, %rd4, %rd11;
    ld.global.nc.u8 %r19, [%rd11]; and.b32 %r20, %r19, 63;
    ld.global.nc.u8 %r19, [%rd11+1]; and.b32 %r21, %r19, 63;
    ld.global.nc.u8 %r19, [%rd11+4]; and.b32 %r22, %r19, 63;
    ld.global.nc.u8 %r19, [%rd11+5]; and.b32 %r23, %r19, 63;
    bra L_Q5K_SCDONE;
L_Q5K_SCHI:
    add.u32 %r18, %r16, 8; cvt.u64.u32 %rd11, %r18; add.u64 %rd11, %rd4, %rd11;
    ld.global.nc.u8 %r19, [%rd11];
    ld.global.nc.u8 %r24, [%rd11+1];
    cvt.u64.u32 %rd12, %r16; add.u64 %rd12, %rd4, %rd12;
    ld.global.nc.u8 %r25, [%rd12];
    ld.global.nc.u8 %r26, [%rd12+1];
    ld.global.nc.u8 %r27, [%rd12+4];
    and.b32 %r20, %r19, 15; shr.u32 %r25, %r25, 6; shl.b32 %r25, %r25, 4; or.b32 %r20, %r20, %r25;
    shr.u32 %r22, %r19, 4;  shr.u32 %r27, %r27, 6; shl.b32 %r27, %r27, 4; or.b32 %r22, %r22, %r27;
    ld.global.nc.u8 %r27, [%rd12+5];
    and.b32 %r21, %r24, 15; shr.u32 %r26, %r26, 6; shl.b32 %r26, %r26, 4; or.b32 %r21, %r21, %r26;
    shr.u32 %r23, %r24, 4;  shr.u32 %r27, %r27, 6; shl.b32 %r27, %r27, 4; or.b32 %r23, %r23, %r27;
L_Q5K_SCDONE:
    cvt.rn.f32.u32 %f6, %r20; mul.rn.f32 %f6, %f4, %f6;
    cvt.rn.f32.u32 %f7, %r22; mul.rn.f32 %f7, %f5, %f7; neg.f32 %f7, %f7;
    cvt.rn.f32.u32 %f8, %r21; mul.rn.f32 %f8, %f4, %f8;
    cvt.rn.f32.u32 %f9, %r23; mul.rn.f32 %f9, %f5, %f9; neg.f32 %f9, %f9;

    shl.b32 %r18, %r15, 5;
    add.u32 %r18, %r18, %r6;
    add.u32 %r18, %r18, 48;
    cvt.u64.u32 %rd11, %r18;
    add.u64 %rd11, %rd4, %rd11;
    ld.global.nc.u8 %r19, [%rd11];
    and.b32 %r20, %r19, 15;
    shr.u32 %r29, %r28, %r16; and.b32 %r29, %r29, 1; shl.b32 %r29, %r29, 4; or.b32 %r20, %r20, %r29;
    shr.u32 %r21, %r19, 4;
    shr.u32 %r29, %r28, %r17; and.b32 %r29, %r29, 1; shl.b32 %r29, %r29, 4; or.b32 %r21, %r21, %r29;
    cvt.rn.f32.u32 %f10, %r20; fma.rn.f32 %f10, %f6, %f10, %f7;
    cvt.rn.f32.u32 %f11, %r21; fma.rn.f32 %f11, %f8, %f11, %f9;

    ld.global.nc.f32 %f12, [%rd6];     fma.rn.f32 %f0, %f10, %f12, %f0;
    ld.global.nc.f32 %f13, [%rd6+128]; fma.rn.f32 %f0, %f11, %f13, %f0;
    @%p2 ld.global.nc.f32 %f14, [%rd8];     @%p2 fma.rn.f32 %f1, %f10, %f14, %f1;
    @%p2 ld.global.nc.f32 %f15, [%rd8+128]; @%p2 fma.rn.f32 %f1, %f11, %f15, %f1;
    @%p3 ld.global.nc.f32 %f16, [%rd9];     @%p3 fma.rn.f32 %f2, %f10, %f16, %f2;
    @%p3 ld.global.nc.f32 %f17, [%rd9+128]; @%p3 fma.rn.f32 %f2, %f11, %f17, %f2;
    @%p4 ld.global.nc.f32 %f18, [%rd10];     @%p4 fma.rn.f32 %f3, %f10, %f18, %f3;
    @%p4 ld.global.nc.f32 %f19, [%rd10+128]; @%p4 fma.rn.f32 %f3, %f11, %f19, %f3;

    add.u64 %rd6, %rd6, 256;
    add.u64 %rd8, %rd8, 256;
    add.u64 %rd9, %rd9, 256;
    add.u64 %rd10, %rd10, 256;
    add.u32 %r15, %r15, 1;
    setp.lt.u32 %p9, %r15, 4;
    @%p9 bra L_Q5K_CHK;

    add.u64 %rd4, %rd4, 176;
    add.u32 %r14, %r14, 1;
    bra L_Q5K_BLK;

L_Q5K_REDUCE:
    shfl.sync.bfly.b32 %f20, %f0, 16, 0x1f, 0xffffffff; add.rn.f32 %f0, %f0, %f20;
    shfl.sync.bfly.b32 %f20, %f0,  8, 0x1f, 0xffffffff; add.rn.f32 %f0, %f0, %f20;
    shfl.sync.bfly.b32 %f20, %f0,  4, 0x1f, 0xffffffff; add.rn.f32 %f0, %f0, %f20;
    shfl.sync.bfly.b32 %f20, %f0,  2, 0x1f, 0xffffffff; add.rn.f32 %f0, %f0, %f20;
    shfl.sync.bfly.b32 %f20, %f0,  1, 0x1f, 0xffffffff; add.rn.f32 %f0, %f0, %f20;

    shfl.sync.bfly.b32 %f20, %f1, 16, 0x1f, 0xffffffff; add.rn.f32 %f1, %f1, %f20;
    shfl.sync.bfly.b32 %f20, %f1,  8, 0x1f, 0xffffffff; add.rn.f32 %f1, %f1, %f20;
    shfl.sync.bfly.b32 %f20, %f1,  4, 0x1f, 0xffffffff; add.rn.f32 %f1, %f1, %f20;
    shfl.sync.bfly.b32 %f20, %f1,  2, 0x1f, 0xffffffff; add.rn.f32 %f1, %f1, %f20;
    shfl.sync.bfly.b32 %f20, %f1,  1, 0x1f, 0xffffffff; add.rn.f32 %f1, %f1, %f20;

    shfl.sync.bfly.b32 %f20, %f2, 16, 0x1f, 0xffffffff; add.rn.f32 %f2, %f2, %f20;
    shfl.sync.bfly.b32 %f20, %f2,  8, 0x1f, 0xffffffff; add.rn.f32 %f2, %f2, %f20;
    shfl.sync.bfly.b32 %f20, %f2,  4, 0x1f, 0xffffffff; add.rn.f32 %f2, %f2, %f20;
    shfl.sync.bfly.b32 %f20, %f2,  2, 0x1f, 0xffffffff; add.rn.f32 %f2, %f2, %f20;
    shfl.sync.bfly.b32 %f20, %f2,  1, 0x1f, 0xffffffff; add.rn.f32 %f2, %f2, %f20;

    shfl.sync.bfly.b32 %f20, %f3, 16, 0x1f, 0xffffffff; add.rn.f32 %f3, %f3, %f20;
    shfl.sync.bfly.b32 %f20, %f3,  8, 0x1f, 0xffffffff; add.rn.f32 %f3, %f3, %f20;
    shfl.sync.bfly.b32 %f20, %f3,  4, 0x1f, 0xffffffff; add.rn.f32 %f3, %f3, %f20;
    shfl.sync.bfly.b32 %f20, %f3,  2, 0x1f, 0xffffffff; add.rn.f32 %f3, %f3, %f20;
    shfl.sync.bfly.b32 %f20, %f3,  1, 0x1f, 0xffffffff; add.rn.f32 %f3, %f3, %f20;

    setp.ne.u32 %p6, %r6, 0;
    @%p6 bra L_Q5K_EXIT;

    setp.ne.u64 %p7, %rd3, 0;
    setp.ne.u32 %p8, %r3, 0;
    mul.wide.u32 %rd13, %r1, 4;
    mul.wide.u32 %rd14, %r8, %r1;
    cvt.u64.u32 %rd15, %r7;
    add.u64 %rd14, %rd14, %rd15;
    shl.b64 %rd14, %rd14, 2;
    add.u64 %rd14, %rd2, %rd14;

    @!%p7 bra L_Q5K_S0;
    mul.wide.u32 %rd16, %r8, 4; add.u64 %rd16, %rd3, %rd16; ld.global.nc.f32 %f20, [%rd16]; mul.rn.f32 %f0, %f0, %f20;
L_Q5K_S0:
    @!%p8 bra L_Q5K_W0;
    ld.global.f32 %f21, [%rd14]; add.rn.f32 %f0, %f0, %f21;
L_Q5K_W0:
    st.global.f32 [%rd14], %f0;

    @!%p2 bra L_Q5K_EXIT;
    add.u64 %rd14, %rd14, %rd13;
    @!%p7 bra L_Q5K_S1;
    mul.wide.u32 %rd16, %r9, 4; add.u64 %rd16, %rd3, %rd16; ld.global.nc.f32 %f20, [%rd16]; mul.rn.f32 %f1, %f1, %f20;
L_Q5K_S1:
    @!%p8 bra L_Q5K_W1;
    ld.global.f32 %f21, [%rd14]; add.rn.f32 %f1, %f1, %f21;
L_Q5K_W1:
    st.global.f32 [%rd14], %f1;

    @!%p3 bra L_Q5K_EXIT;
    add.u64 %rd14, %rd14, %rd13;
    @!%p7 bra L_Q5K_S2;
    mul.wide.u32 %rd16, %r10, 4; add.u64 %rd16, %rd3, %rd16; ld.global.nc.f32 %f20, [%rd16]; mul.rn.f32 %f2, %f2, %f20;
L_Q5K_S2:
    @!%p8 bra L_Q5K_W2;
    ld.global.f32 %f21, [%rd14]; add.rn.f32 %f2, %f2, %f21;
L_Q5K_W2:
    st.global.f32 [%rd14], %f2;

    @!%p4 bra L_Q5K_EXIT;
    add.u64 %rd14, %rd14, %rd13;
    @!%p7 bra L_Q5K_S3;
    mul.wide.u32 %rd16, %r11, 4; add.u64 %rd16, %rd3, %rd16; ld.global.nc.f32 %f20, [%rd16]; mul.rn.f32 %f3, %f3, %f20;
L_Q5K_S3:
    @!%p8 bra L_Q5K_W3;
    ld.global.f32 %f21, [%rd14]; add.rn.f32 %f3, %f3, %f21;
L_Q5K_W3:
    st.global.f32 [%rd14], %f3;

L_Q5K_EXIT:
    ret;
}

// ============================================================================
// 5. q4_gguf_gemm_q6_k_f32
//    Grid: (ceil(n / 8), ceil(m / 4), 1), Block: (256, 1, 1)
// ============================================================================
.visible .entry q4_gguf_gemm_q6_k_f32(
    .param .u64 p_x,
    .param .u64 p_w,
    .param .u64 p_out,
    .param .u64 p_d_scale,
    .param .u32 p_m,
    .param .u32 p_n,
    .param .u32 p_k,
    .param .u32 p_accum
) {
    .reg .pred %p<10>;
    .reg .b16 %h<2>;
    .reg .s32 %rs<8>;
    .reg .u32 %r<24>;
    .reg .u64 %rd<18>;
    .reg .f32 %f<20>;

    ld.param.u64 %rd0, [p_x];
    ld.param.u64 %rd1, [p_w];
    ld.param.u64 %rd2, [p_out];
    ld.param.u64 %rd3, [p_d_scale];
    ld.param.u32 %r0, [p_m];
    ld.param.u32 %r1, [p_n];
    ld.param.u32 %r2, [p_k];
    ld.param.u32 %r3, [p_accum];

    mov.u32 %r4, %tid.x;
    shr.u32 %r5, %r4, 5;
    and.b32 %r6, %r4, 31;           // lane 0..31
    mov.u32 %r7, %ctaid.x;
    shl.b32 %r7, %r7, 3;
    add.u32 %r7, %r7, %r5;          // row
    setp.ge.u32 %p0, %r7, %r1;
    @%p0 bra L_Q6K_EXIT;

    mov.u32 %r8, %ctaid.y;
    shl.b32 %r8, %r8, 2;            // t0
    setp.ge.u32 %p1, %r8, %r0;
    @%p1 bra L_Q6K_EXIT;

    add.u32 %r9, %r8, 1;
    add.u32 %r10, %r8, 2;
    add.u32 %r11, %r8, 3;
    setp.lt.u32 %p2, %r9, %r0;
    setp.lt.u32 %p3, %r10, %r0;
    setp.lt.u32 %p4, %r11, %r0;

    shr.u32 %r12, %r2, 8;
    mul.lo.u32 %r13, %r12, 210;
    mul.wide.u32 %rd4, %r7, %r13;
    add.u64 %rd4, %rd1, %rd4;

    mul.wide.u32 %rd5, %r2, 4;
    mul.wide.u32 %rd6, %r8, %r2;
    shl.b64 %rd6, %rd6, 2;
    add.u64 %rd6, %rd0, %rd6;
    mul.wide.u32 %rd7, %r6, 4;
    add.u64 %rd6, %rd6, %rd7;
    add.u64 %rd8, %rd6, %rd5;
    add.u64 %rd9, %rd8, %rd5;
    add.u64 %rd10, %rd9, %rd5;

    shr.u32 %r16, %r6, 4;           // is = lane >> 4 (0 or 1)
    mov.f32 %f0, 0f00000000;
    mov.f32 %f1, 0f00000000;
    mov.f32 %f2, 0f00000000;
    mov.f32 %f3, 0f00000000;
    mov.u32 %r14, 0;

L_Q6K_BLK:
    setp.ge.u32 %p5, %r14, %r12;
    @%p5 bra L_Q6K_REDUCE;

    ld.global.nc.b16 %h0, [%rd4+208];
    cvt.f32.f16 %f4, %h0;           // d
    mov.u32 %r15, 0;                // half = 0..1

L_Q6K_HALF:
    // ql_off = half*64 + lane
    shl.b32 %r17, %r15, 6;
    add.u32 %r17, %r17, %r6;
    cvt.u64.u32 %rd11, %r17; add.u64 %rd11, %rd4, %rd11;
    ld.global.nc.u8 %r18, [%rd11];      // ql[l]
    ld.global.nc.u8 %r19, [%rd11+32];   // ql[l+32]
    // qh_off = 128 + half*32 + lane
    shl.b32 %r17, %r15, 5;
    add.u32 %r17, %r17, %r6;
    add.u32 %r17, %r17, 128;
    cvt.u64.u32 %rd11, %r17; add.u64 %rd11, %rd4, %rd11;
    ld.global.nc.u8 %r20, [%rd11];      // qh[l]
    // sc_base = 192 + half*8 + is
    shl.b32 %r17, %r15, 3;
    add.u32 %r17, %r17, %r16;
    add.u32 %r17, %r17, 192;
    cvt.u64.u32 %rd12, %r17; add.u64 %rd12, %rd4, %rd12;

    // q1 (+0): lo=(ql0&15), hi=(qh0&3)<<4, sc=sc[is+0]
    ld.global.nc.s8 %rs0, [%rd12];
    and.b32 %r21, %r18, 15; and.b32 %r22, %r20, 3; shl.b32 %r22, %r22, 4; or.b32 %r21, %r21, %r22;
    mov.b32 %rs1, %r21; sub.s32 %rs1, %rs1, 32;
    cvt.rn.f32.s32 %f5, %rs0; mul.rn.f32 %f5, %f4, %f5;
    cvt.rn.f32.s32 %f6, %rs1; mul.rn.f32 %f7, %f5, %f6; // w1
    ld.global.nc.f32 %f12, [%rd6]; fma.rn.f32 %f0, %f7, %f12, %f0;
    @%p2 ld.global.nc.f32 %f13, [%rd8]; @%p2 fma.rn.f32 %f1, %f7, %f13, %f1;
    @%p3 ld.global.nc.f32 %f14, [%rd9]; @%p3 fma.rn.f32 %f2, %f7, %f14, %f2;
    @%p4 ld.global.nc.f32 %f15, [%rd10]; @%p4 fma.rn.f32 %f3, %f7, %f15, %f3;

    // q2 (+32 = +128B): lo=(ql32&15), hi=((qh0>>2)&3)<<4, sc=sc[is+2]
    ld.global.nc.s8 %rs0, [%rd12+2];
    and.b32 %r21, %r19, 15; shr.u32 %r22, %r20, 2; and.b32 %r22, %r22, 3; shl.b32 %r22, %r22, 4; or.b32 %r21, %r21, %r22;
    mov.b32 %rs1, %r21; sub.s32 %rs1, %rs1, 32;
    cvt.rn.f32.s32 %f5, %rs0; mul.rn.f32 %f5, %f4, %f5;
    cvt.rn.f32.s32 %f6, %rs1; mul.rn.f32 %f7, %f5, %f6; // w2
    ld.global.nc.f32 %f12, [%rd6+128]; fma.rn.f32 %f0, %f7, %f12, %f0;
    @%p2 ld.global.nc.f32 %f13, [%rd8+128]; @%p2 fma.rn.f32 %f1, %f7, %f13, %f1;
    @%p3 ld.global.nc.f32 %f14, [%rd9+128]; @%p3 fma.rn.f32 %f2, %f7, %f14, %f2;
    @%p4 ld.global.nc.f32 %f15, [%rd10+128]; @%p4 fma.rn.f32 %f3, %f7, %f15, %f3;

    // q3 (+64 = +256B): lo=(ql0>>4), hi=((qh0>>4)&3)<<4, sc=sc[is+4]
    ld.global.nc.s8 %rs0, [%rd12+4];
    shr.u32 %r21, %r18, 4; shr.u32 %r22, %r20, 4; and.b32 %r22, %r22, 3; shl.b32 %r22, %r22, 4; or.b32 %r21, %r21, %r22;
    mov.b32 %rs1, %r21; sub.s32 %rs1, %rs1, 32;
    cvt.rn.f32.s32 %f5, %rs0; mul.rn.f32 %f5, %f4, %f5;
    cvt.rn.f32.s32 %f6, %rs1; mul.rn.f32 %f7, %f5, %f6; // w3
    ld.global.nc.f32 %f12, [%rd6+256]; fma.rn.f32 %f0, %f7, %f12, %f0;
    @%p2 ld.global.nc.f32 %f13, [%rd8+256]; @%p2 fma.rn.f32 %f1, %f7, %f13, %f1;
    @%p3 ld.global.nc.f32 %f14, [%rd9+256]; @%p3 fma.rn.f32 %f2, %f7, %f14, %f2;
    @%p4 ld.global.nc.f32 %f15, [%rd10+256]; @%p4 fma.rn.f32 %f3, %f7, %f15, %f3;

    // q4 (+96 = +384B): lo=(ql32>>4), hi=((qh0>>6)&3)<<4, sc=sc[is+6]
    ld.global.nc.s8 %rs0, [%rd12+6];
    shr.u32 %r21, %r19, 4; shr.u32 %r22, %r20, 6; and.b32 %r22, %r22, 3; shl.b32 %r22, %r22, 4; or.b32 %r21, %r21, %r22;
    mov.b32 %rs1, %r21; sub.s32 %rs1, %rs1, 32;
    cvt.rn.f32.s32 %f5, %rs0; mul.rn.f32 %f5, %f4, %f5;
    cvt.rn.f32.s32 %f6, %rs1; mul.rn.f32 %f7, %f5, %f6; // w4
    ld.global.nc.f32 %f12, [%rd6+384]; fma.rn.f32 %f0, %f7, %f12, %f0;
    @%p2 ld.global.nc.f32 %f13, [%rd8+384]; @%p2 fma.rn.f32 %f1, %f7, %f13, %f1;
    @%p3 ld.global.nc.f32 %f14, [%rd9+384]; @%p3 fma.rn.f32 %f2, %f7, %f14, %f2;
    @%p4 ld.global.nc.f32 %f15, [%rd10+384]; @%p4 fma.rn.f32 %f3, %f7, %f15, %f3;

    add.u64 %rd6, %rd6, 512;
    add.u64 %rd8, %rd8, 512;
    add.u64 %rd9, %rd9, 512;
    add.u64 %rd10, %rd10, 512;
    add.u32 %r15, %r15, 1;
    setp.lt.u32 %p9, %r15, 2;
    @%p9 bra L_Q6K_HALF;

    add.u64 %rd4, %rd4, 210;
    add.u32 %r14, %r14, 1;
    bra L_Q6K_BLK;

L_Q6K_REDUCE:
    shfl.sync.bfly.b32 %f18, %f0, 16, 0x1f, 0xffffffff; add.rn.f32 %f0, %f0, %f18;
    shfl.sync.bfly.b32 %f18, %f0,  8, 0x1f, 0xffffffff; add.rn.f32 %f0, %f0, %f18;
    shfl.sync.bfly.b32 %f18, %f0,  4, 0x1f, 0xffffffff; add.rn.f32 %f0, %f0, %f18;
    shfl.sync.bfly.b32 %f18, %f0,  2, 0x1f, 0xffffffff; add.rn.f32 %f0, %f0, %f18;
    shfl.sync.bfly.b32 %f18, %f0,  1, 0x1f, 0xffffffff; add.rn.f32 %f0, %f0, %f18;

    shfl.sync.bfly.b32 %f18, %f1, 16, 0x1f, 0xffffffff; add.rn.f32 %f1, %f1, %f18;
    shfl.sync.bfly.b32 %f18, %f1,  8, 0x1f, 0xffffffff; add.rn.f32 %f1, %f1, %f18;
    shfl.sync.bfly.b32 %f18, %f1,  4, 0x1f, 0xffffffff; add.rn.f32 %f1, %f1, %f18;
    shfl.sync.bfly.b32 %f18, %f1,  2, 0x1f, 0xffffffff; add.rn.f32 %f1, %f1, %f18;
    shfl.sync.bfly.b32 %f18, %f1,  1, 0x1f, 0xffffffff; add.rn.f32 %f1, %f1, %f18;

    shfl.sync.bfly.b32 %f18, %f2, 16, 0x1f, 0xffffffff; add.rn.f32 %f2, %f2, %f18;
    shfl.sync.bfly.b32 %f18, %f2,  8, 0x1f, 0xffffffff; add.rn.f32 %f2, %f2, %f18;
    shfl.sync.bfly.b32 %f18, %f2,  4, 0x1f, 0xffffffff; add.rn.f32 %f2, %f2, %f18;
    shfl.sync.bfly.b32 %f18, %f2,  2, 0x1f, 0xffffffff; add.rn.f32 %f2, %f2, %f18;
    shfl.sync.bfly.b32 %f18, %f2,  1, 0x1f, 0xffffffff; add.rn.f32 %f2, %f2, %f18;

    shfl.sync.bfly.b32 %f18, %f3, 16, 0x1f, 0xffffffff; add.rn.f32 %f3, %f3, %f18;
    shfl.sync.bfly.b32 %f18, %f3,  8, 0x1f, 0xffffffff; add.rn.f32 %f3, %f3, %f18;
    shfl.sync.bfly.b32 %f18, %f3,  4, 0x1f, 0xffffffff; add.rn.f32 %f3, %f3, %f18;
    shfl.sync.bfly.b32 %f18, %f3,  2, 0x1f, 0xffffffff; add.rn.f32 %f3, %f3, %f18;
    shfl.sync.bfly.b32 %f18, %f3,  1, 0x1f, 0xffffffff; add.rn.f32 %f3, %f3, %f18;

    setp.ne.u32 %p6, %r6, 0;
    @%p6 bra L_Q6K_EXIT;

    setp.ne.u64 %p7, %rd3, 0;
    setp.ne.u32 %p8, %r3, 0;
    mul.wide.u32 %rd13, %r1, 4;
    mul.wide.u32 %rd14, %r8, %r1;
    cvt.u64.u32 %rd15, %r7;
    add.u64 %rd14, %rd14, %rd15;
    shl.b64 %rd14, %rd14, 2;
    add.u64 %rd14, %rd2, %rd14;

    @!%p7 bra L_Q6K_S0;
    mul.wide.u32 %rd16, %r8, 4; add.u64 %rd16, %rd3, %rd16; ld.global.nc.f32 %f18, [%rd16]; mul.rn.f32 %f0, %f0, %f18;
L_Q6K_S0:
    @!%p8 bra L_Q6K_W0;
    ld.global.f32 %f19, [%rd14]; add.rn.f32 %f0, %f0, %f19;
L_Q6K_W0:
    st.global.f32 [%rd14], %f0;

    @!%p2 bra L_Q6K_EXIT;
    add.u64 %rd14, %rd14, %rd13;
    @!%p7 bra L_Q6K_S1;
    mul.wide.u32 %rd16, %r9, 4; add.u64 %rd16, %rd3, %rd16; ld.global.nc.f32 %f18, [%rd16]; mul.rn.f32 %f1, %f1, %f18;
L_Q6K_S1:
    @!%p8 bra L_Q6K_W1;
    ld.global.f32 %f19, [%rd14]; add.rn.f32 %f1, %f1, %f19;
L_Q6K_W1:
    st.global.f32 [%rd14], %f1;

    @!%p3 bra L_Q6K_EXIT;
    add.u64 %rd14, %rd14, %rd13;
    @!%p7 bra L_Q6K_S2;
    mul.wide.u32 %rd16, %r10, 4; add.u64 %rd16, %rd3, %rd16; ld.global.nc.f32 %f18, [%rd16]; mul.rn.f32 %f2, %f2, %f18;
L_Q6K_S2:
    @!%p8 bra L_Q6K_W2;
    ld.global.f32 %f19, [%rd14]; add.rn.f32 %f2, %f2, %f19;
L_Q6K_W2:
    st.global.f32 [%rd14], %f2;

    @!%p4 bra L_Q6K_EXIT;
    add.u64 %rd14, %rd14, %rd13;
    @!%p7 bra L_Q6K_S3;
    mul.wide.u32 %rd16, %r11, 4; add.u64 %rd16, %rd3, %rd16; ld.global.nc.f32 %f18, [%rd16]; mul.rn.f32 %f3, %f3, %f18;
L_Q6K_S3:
    @!%p8 bra L_Q6K_W3;
    ld.global.f32 %f19, [%rd14]; add.rn.f32 %f3, %f3, %f19;
L_Q6K_W3:
    st.global.f32 [%rd14], %f3;

L_Q6K_EXIT:
    ret;
}

// ============================================================================
// 6. q4_gguf_moe_up_swiglu_f32
//    Grid: (ceil(i_dim / 8), m * top_k, 1), Block: (256, 1, 1)
//    Two-pass warp-cooperative gate & up dot products over Q8_0 (8), Q4_K (12),
//    Q5_K (13), or Q6_K (14), followed by overflow-free silu(g) * u.
//    Supports BOTH contiguous d_slab AND [E] u64 d_exp_ptrs with 0-ULP parity!
// ============================================================================
.visible .entry q4_gguf_moe_up_swiglu_f32(
    .param .u64 p_x,
    .param .u64 p_slab,
    .param .u64 p_exp_ptrs,
    .param .u64 p_top_eids,
    .param .u64 p_out_act,
    .param .u32 p_m,
    .param .u32 p_h,
    .param .u32 p_i,
    .param .u32 p_k,
    .param .u64 p_stride,
    .param .u64 p_off_gate,
    .param .u64 p_off_up,
    .param .u32 p_ty_gate,
    .param .u32 p_ty_up
) {
    .reg .pred %p<12>;
    .reg .b16 %h<2>;
    .reg .s32 %rs<4>;
    .reg .u32 %r<32>;
    .reg .u64 %rd<18>;
    .reg .f32 %f<18>;

    ld.param.u64 %rd0, [p_x];
    ld.param.u64 %rd1, [p_slab];
    ld.param.u64 %rd2, [p_exp_ptrs];
    ld.param.u64 %rd3, [p_top_eids];
    ld.param.u64 %rd4, [p_out_act];
    ld.param.u32 %r0, [p_m];
    ld.param.u32 %r1, [p_h];
    ld.param.u32 %r2, [p_i];
    ld.param.u32 %r3, [p_k];
    ld.param.u64 %rd5, [p_stride];
    ld.param.u64 %rd6, [p_off_gate];
    ld.param.u64 %rd7, [p_off_up];

    mov.u32 %r4, %tid.x;
    shr.u32 %r5, %r4, 5;            // warp_id 0..7
    and.b32 %r6, %r4, 31;           // lane 0..31
    mov.u32 %r7, %ctaid.x;
    shl.b32 %r7, %r7, 3;
    add.u32 %r7, %r7, %r5;          // row in 0..i_dim-1
    setp.ge.u32 %p0, %r7, %r2;
    @%p0 bra L_MU_EXIT;

    mov.u32 %r8, %ctaid.y;          // slot = t * k + ki
    mul.lo.u32 %r9, %r0, %r3;
    setp.ge.u32 %p1, %r8, %r9;
    @%p1 bra L_MU_EXIT;

    div.u32 %r10, %r8, %r3;         // t = slot / k
    mul.wide.u32 %rd8, %r8, 4;
    add.u64 %rd8, %rd3, %rd8;
    ld.global.nc.u32 %r11, [%rd8];  // eid

    // Resolve expert base pointer (exp_ptrs if non-null, else slab + eid * stride)
    setp.ne.u64 %p2, %rd2, 0;
    @!%p2 bra L_MU_SLAB;
    mul.wide.u32 %rd9, %r11, 8;
    add.u64 %rd9, %rd2, %rd9;
    ld.global.nc.u64 %rd10, [%rd9];
    bra L_MU_HAVE_BASE;
L_MU_SLAB:
    cvt.u64.u32 %rd9, %r11;
    mul.lo.u64 %rd9, %rd9, %rd5;
    add.u64 %rd10, %rd1, %rd9;
L_MU_HAVE_BASE:
    setp.eq.u64 %p3, %rd10, 0;
    @!%p3 bra L_MU_RUN;
    // Null expert pointer -> write 0.0 safely
    setp.eq.u32 %p4, %r6, 0;
    @!%p4 bra L_MU_EXIT;
    mul.wide.u32 %rd11, %r8, %r2;
    cvt.u64.u32 %rd12, %r7;
    add.u64 %rd11, %rd11, %rd12;
    shl.b64 %rd11, %rd11, 2;
    add.u64 %rd11, %rd4, %rd11;
    st.global.f32 [%rd11], 0f00000000;
    bra L_MU_EXIT;

L_MU_RUN:
    // x_base = p_x + (t * h + lane) * 4
    mul.wide.u32 %rd11, %r10, %r1;
    cvt.u64.u32 %rd12, %r6;
    add.u64 %rd11, %rd11, %rd12;
    shl.b64 %rd11, %rd11, 2;
    add.u64 %rd11, %rd0, %rd11;     // x_base_lane

    mov.u32 %r12, 0;                // pass = 0 (gate), 1 (up)
    mov.f32 %f14, 0f00000000;       // saved g

L_MU_PASS:
    setp.eq.u32 %p4, %r12, 0;
    @%p4 ld.param.u32 %r13, [p_ty_gate];
    @!%p4 ld.param.u32 %r13, [p_ty_up];
    selp.u64 %rd12, %rd6, %rd7, %p4;
    add.u64 %rd12, %rd10, %rd12;    // weight matrix base
    mov.u64 %rd13, %rd11;           // x_ptr = x_base_lane
    mov.f32 %f0, 0f00000000;        // acc

    setp.eq.u32 %p5, %r13, 8;
    @%p5 bra L_MU_Q8;
    setp.eq.u32 %p6, %r13, 12;
    @%p6 bra L_MU_Q4K;
    setp.eq.u32 %p7, %r13, 13;
    @%p7 bra L_MU_Q5K;
    setp.eq.u32 %p8, %r13, 14;
    @%p8 bra L_MU_Q6K;
    bra L_MU_RED;

L_MU_Q8:
    shr.u32 %r14, %r1, 5;           // nb
    mul.lo.u32 %r15, %r14, 34;
    mul.wide.u32 %rd14, %r7, %r15;
    add.u64 %rd12, %rd12, %rd14;
    add.u32 %r16, %r6, 2; cvt.u64.u32 %rd15, %r16;
    mov.u32 %r17, 0;
L_MU_Q8_L:
    setp.ge.u32 %p9, %r17, %r14;
    @%p9 bra L_MU_RED;
    ld.global.nc.b16 %h0, [%rd12]; cvt.f32.f16 %f1, %h0;
    add.u64 %rd16, %rd12, %rd15;
    ld.global.nc.s8 %rs0, [%rd16]; cvt.rn.f32.s32 %f2, %rs0;
    mul.rn.f32 %f3, %f1, %f2;
    ld.global.nc.f32 %f4, [%rd13];
    fma.rn.f32 %f0, %f3, %f4, %f0;
    add.u64 %rd12, %rd12, 34;
    add.u64 %rd13, %rd13, 128;
    add.u32 %r17, %r17, 1;
    bra L_MU_Q8_L;

L_MU_Q4K:
    shr.u32 %r14, %r1, 8;
    mul.lo.u32 %r15, %r14, 144;
    mul.wide.u32 %rd14, %r7, %r15;
    add.u64 %rd12, %rd12, %rd14;
    mov.u32 %r17, 0;
L_MU_Q4K_B:
    setp.ge.u32 %p9, %r17, %r14;
    @%p9 bra L_MU_RED;
    ld.global.nc.b16 %h0, [%rd12]; cvt.f32.f16 %f1, %h0;
    ld.global.nc.b16 %h1, [%rd12+2]; cvt.f32.f16 %f2, %h1;
    mov.u32 %r18, 0;
L_MU_Q4K_C:
    shl.b32 %r19, %r18, 1;
    setp.lt.u32 %p10, %r18, 2;
    @!%p10 bra L_MU_Q4K_HI;
    add.u32 %r20, %r19, 4; cvt.u64.u32 %rd15, %r20; add.u64 %rd15, %rd12, %rd15;
    ld.global.nc.u8 %r21, [%rd15]; and.b32 %r22, %r21, 63;
    ld.global.nc.u8 %r21, [%rd15+1]; and.b32 %r23, %r21, 63;
    ld.global.nc.u8 %r21, [%rd15+4]; and.b32 %r24, %r21, 63;
    ld.global.nc.u8 %r21, [%rd15+5]; and.b32 %r25, %r21, 63;
    bra L_MU_Q4K_Q;
L_MU_Q4K_HI:
    add.u32 %r20, %r19, 8; cvt.u64.u32 %rd15, %r20; add.u64 %rd15, %rd12, %rd15;
    ld.global.nc.u8 %r21, [%rd15]; ld.global.nc.u8 %r26, [%rd15+1];
    cvt.u64.u32 %rd16, %r19; add.u64 %rd16, %rd12, %rd16;
    ld.global.nc.u8 %r27, [%rd16]; ld.global.nc.u8 %r28, [%rd16+1]; ld.global.nc.u8 %r29, [%rd16+4];
    and.b32 %r22, %r21, 15; shr.u32 %r27, %r27, 6; shl.b32 %r27, %r27, 4; or.b32 %r22, %r22, %r27;
    shr.u32 %r24, %r21, 4;  shr.u32 %r29, %r29, 6; shl.b32 %r29, %r29, 4; or.b32 %r24, %r24, %r29;
    ld.global.nc.u8 %r29, [%rd16+5];
    and.b32 %r23, %r26, 15; shr.u32 %r28, %r28, 6; shl.b32 %r28, %r28, 4; or.b32 %r23, %r23, %r28;
    shr.u32 %r25, %r26, 4;  shr.u32 %r29, %r29, 6; shl.b32 %r29, %r29, 4; or.b32 %r25, %r25, %r29;
L_MU_Q4K_Q:
    cvt.rn.f32.u32 %f3, %r22; mul.rn.f32 %f3, %f1, %f3;
    cvt.rn.f32.u32 %f4, %r24; mul.rn.f32 %f4, %f2, %f4; neg.f32 %f4, %f4;
    cvt.rn.f32.u32 %f5, %r23; mul.rn.f32 %f5, %f1, %f5;
    cvt.rn.f32.u32 %f6, %r25; mul.rn.f32 %f6, %f2, %f6; neg.f32 %f6, %f6;
    shl.b32 %r20, %r18, 5; add.u32 %r20, %r20, %r6; add.u32 %r20, %r20, 16;
    cvt.u64.u32 %rd15, %r20; add.u64 %rd15, %rd12, %rd15;
    ld.global.nc.u8 %r21, [%rd15];
    and.b32 %r22, %r21, 15; shr.u32 %r23, %r21, 4;
    cvt.rn.f32.u32 %f7, %r22; fma.rn.f32 %f7, %f3, %f7, %f4;
    cvt.rn.f32.u32 %f8, %r23; fma.rn.f32 %f8, %f5, %f8, %f6;
    ld.global.nc.f32 %f9, [%rd13]; fma.rn.f32 %f0, %f7, %f9, %f0;
    ld.global.nc.f32 %f10, [%rd13+128]; fma.rn.f32 %f0, %f8, %f10, %f0;
    add.u64 %rd13, %rd13, 256;
    add.u32 %r18, %r18, 1;
    setp.lt.u32 %p10, %r18, 4;
    @%p10 bra L_MU_Q4K_C;
    add.u64 %rd12, %rd12, 144;
    add.u32 %r17, %r17, 1;
    bra L_MU_Q4K_B;

L_MU_Q5K:
    shr.u32 %r14, %r1, 8;
    mul.lo.u32 %r15, %r14, 176;
    mul.wide.u32 %rd14, %r7, %r15;
    add.u64 %rd12, %rd12, %rd14;
    mov.u32 %r17, 0;
L_MU_Q5K_B:
    setp.ge.u32 %p9, %r17, %r14;
    @%p9 bra L_MU_RED;
    ld.global.nc.b16 %h0, [%rd12]; cvt.f32.f16 %f1, %h0;
    ld.global.nc.b16 %h1, [%rd12+2]; cvt.f32.f16 %f2, %h1;
    add.u32 %r20, %r6, 16; cvt.u64.u32 %rd15, %r20; add.u64 %rd15, %rd12, %rd15;
    ld.global.nc.u8 %r30, [%rd15];  // qh
    mov.u32 %r18, 0;
L_MU_Q5K_C:
    shl.b32 %r19, %r18, 1;
    add.u32 %r31, %r19, 1;
    setp.lt.u32 %p10, %r18, 2;
    @!%p10 bra L_MU_Q5K_HI;
    add.u32 %r20, %r19, 4; cvt.u64.u32 %rd15, %r20; add.u64 %rd15, %rd12, %rd15;
    ld.global.nc.u8 %r21, [%rd15]; and.b32 %r22, %r21, 63;
    ld.global.nc.u8 %r21, [%rd15+1]; and.b32 %r23, %r21, 63;
    ld.global.nc.u8 %r21, [%rd15+4]; and.b32 %r24, %r21, 63;
    ld.global.nc.u8 %r21, [%rd15+5]; and.b32 %r25, %r21, 63;
    bra L_MU_Q5K_Q;
L_MU_Q5K_HI:
    add.u32 %r20, %r19, 8; cvt.u64.u32 %rd15, %r20; add.u64 %rd15, %rd12, %rd15;
    ld.global.nc.u8 %r21, [%rd15]; ld.global.nc.u8 %r26, [%rd15+1];
    cvt.u64.u32 %rd16, %r19; add.u64 %rd16, %rd12, %rd16;
    ld.global.nc.u8 %r27, [%rd16]; ld.global.nc.u8 %r28, [%rd16+1]; ld.global.nc.u8 %r29, [%rd16+4];
    and.b32 %r22, %r21, 15; shr.u32 %r27, %r27, 6; shl.b32 %r27, %r27, 4; or.b32 %r22, %r22, %r27;
    shr.u32 %r24, %r21, 4;  shr.u32 %r29, %r29, 6; shl.b32 %r29, %r29, 4; or.b32 %r24, %r24, %r29;
    ld.global.nc.u8 %r29, [%rd16+5];
    and.b32 %r23, %r26, 15; shr.u32 %r28, %r28, 6; shl.b32 %r28, %r28, 4; or.b32 %r23, %r23, %r28;
    shr.u32 %r25, %r26, 4;  shr.u32 %r29, %r29, 6; shl.b32 %r29, %r29, 4; or.b32 %r25, %r25, %r29;
L_MU_Q5K_Q:
    cvt.rn.f32.u32 %f3, %r22; mul.rn.f32 %f3, %f1, %f3;
    cvt.rn.f32.u32 %f4, %r24; mul.rn.f32 %f4, %f2, %f4; neg.f32 %f4, %f4;
    cvt.rn.f32.u32 %f5, %r23; mul.rn.f32 %f5, %f1, %f5;
    cvt.rn.f32.u32 %f6, %r25; mul.rn.f32 %f6, %f2, %f6; neg.f32 %f6, %f6;
    shl.b32 %r20, %r18, 5; add.u32 %r20, %r20, %r6; add.u32 %r20, %r20, 48;
    cvt.u64.u32 %rd15, %r20; add.u64 %rd15, %rd12, %rd15;
    ld.global.nc.u8 %r21, [%rd15];
    and.b32 %r22, %r21, 15; shr.u32 %r26, %r30, %r19; and.b32 %r26, %r26, 1; shl.b32 %r26, %r26, 4; or.b32 %r22, %r22, %r26;
    shr.u32 %r23, %r21, 4;  shr.u32 %r26, %r30, %r31; and.b32 %r26, %r26, 1; shl.b32 %r26, %r26, 4; or.b32 %r23, %r23, %r26;
    cvt.rn.f32.u32 %f7, %r22; fma.rn.f32 %f7, %f3, %f7, %f4;
    cvt.rn.f32.u32 %f8, %r23; fma.rn.f32 %f8, %f5, %f8, %f6;
    ld.global.nc.f32 %f9, [%rd13]; fma.rn.f32 %f0, %f7, %f9, %f0;
    ld.global.nc.f32 %f10, [%rd13+128]; fma.rn.f32 %f0, %f8, %f10, %f0;
    add.u64 %rd13, %rd13, 256;
    add.u32 %r18, %r18, 1;
    setp.lt.u32 %p10, %r18, 4;
    @%p10 bra L_MU_Q5K_C;
    add.u64 %rd12, %rd12, 176;
    add.u32 %r17, %r17, 1;
    bra L_MU_Q5K_B;

L_MU_Q6K:
    shr.u32 %r14, %r1, 8;
    mul.lo.u32 %r15, %r14, 210;
    mul.wide.u32 %rd14, %r7, %r15;
    add.u64 %rd12, %rd12, %rd14;
    shr.u32 %r16, %r6, 4;           // is = lane >> 4
    mov.u32 %r17, 0;
L_MU_Q6K_B:
    setp.ge.u32 %p9, %r17, %r14;
    @%p9 bra L_MU_RED;
    ld.global.nc.b16 %h0, [%rd12+208]; cvt.f32.f16 %f1, %h0;
    mov.u32 %r18, 0;
L_MU_Q6K_H:
    shl.b32 %r19, %r18, 6; add.u32 %r19, %r19, %r6; cvt.u64.u32 %rd15, %r19; add.u64 %rd15, %rd12, %rd15;
    ld.global.nc.u8 %r20, [%rd15]; ld.global.nc.u8 %r21, [%rd15+32];
    shl.b32 %r19, %r18, 5; add.u32 %r19, %r19, %r6; add.u32 %r19, %r19, 128; cvt.u64.u32 %rd15, %r19; add.u64 %rd15, %rd12, %rd15;
    ld.global.nc.u8 %r22, [%rd15];
    shl.b32 %r19, %r18, 3; add.u32 %r19, %r19, %r16; add.u32 %r19, %r19, 192; cvt.u64.u32 %rd16, %r19; add.u64 %rd16, %rd12, %rd16;

    ld.global.nc.s8 %rs0, [%rd16];
    and.b32 %r23, %r20, 15; and.b32 %r24, %r22, 3; shl.b32 %r24, %r24, 4; or.b32 %r23, %r23, %r24; mov.b32 %rs1, %r23; sub.s32 %rs1, %rs1, 32;
    cvt.rn.f32.s32 %f2, %rs0; mul.rn.f32 %f2, %f1, %f2; cvt.rn.f32.s32 %f3, %rs1; mul.rn.f32 %f4, %f2, %f3;
    ld.global.nc.f32 %f5, [%rd13]; fma.rn.f32 %f0, %f4, %f5, %f0;

    ld.global.nc.s8 %rs0, [%rd16+2];
    and.b32 %r23, %r21, 15; shr.u32 %r24, %r22, 2; and.b32 %r24, %r24, 3; shl.b32 %r24, %r24, 4; or.b32 %r23, %r23, %r24; mov.b32 %rs1, %r23; sub.s32 %rs1, %rs1, 32;
    cvt.rn.f32.s32 %f2, %rs0; mul.rn.f32 %f2, %f1, %f2; cvt.rn.f32.s32 %f3, %rs1; mul.rn.f32 %f4, %f2, %f3;
    ld.global.nc.f32 %f5, [%rd13+128]; fma.rn.f32 %f0, %f4, %f5, %f0;

    ld.global.nc.s8 %rs0, [%rd16+4];
    shr.u32 %r23, %r20, 4; shr.u32 %r24, %r22, 4; and.b32 %r24, %r24, 3; shl.b32 %r24, %r24, 4; or.b32 %r23, %r23, %r24; mov.b32 %rs1, %r23; sub.s32 %rs1, %rs1, 32;
    cvt.rn.f32.s32 %f2, %rs0; mul.rn.f32 %f2, %f1, %f2; cvt.rn.f32.s32 %f3, %rs1; mul.rn.f32 %f4, %f2, %f3;
    ld.global.nc.f32 %f5, [%rd13+256]; fma.rn.f32 %f0, %f4, %f5, %f0;

    ld.global.nc.s8 %rs0, [%rd16+6];
    shr.u32 %r23, %r21, 4; shr.u32 %r24, %r22, 6; and.b32 %r24, %r24, 3; shl.b32 %r24, %r24, 4; or.b32 %r23, %r23, %r24; mov.b32 %rs1, %r23; sub.s32 %rs1, %rs1, 32;
    cvt.rn.f32.s32 %f2, %rs0; mul.rn.f32 %f2, %f1, %f2; cvt.rn.f32.s32 %f3, %rs1; mul.rn.f32 %f4, %f2, %f3;
    ld.global.nc.f32 %f5, [%rd13+384]; fma.rn.f32 %f0, %f4, %f5, %f0;

    add.u64 %rd13, %rd13, 512;
    add.u32 %r18, %r18, 1;
    setp.lt.u32 %p10, %r18, 2;
    @%p10 bra L_MU_Q6K_H;
    add.u64 %rd12, %rd12, 210;
    add.u32 %r17, %r17, 1;
    bra L_MU_Q6K_B;

L_MU_RED:
    shfl.sync.bfly.b32 %f11, %f0, 16, 0x1f, 0xffffffff; add.rn.f32 %f0, %f0, %f11;
    shfl.sync.bfly.b32 %f11, %f0,  8, 0x1f, 0xffffffff; add.rn.f32 %f0, %f0, %f11;
    shfl.sync.bfly.b32 %f11, %f0,  4, 0x1f, 0xffffffff; add.rn.f32 %f0, %f0, %f11;
    shfl.sync.bfly.b32 %f11, %f0,  2, 0x1f, 0xffffffff; add.rn.f32 %f0, %f0, %f11;
    shfl.sync.bfly.b32 %f11, %f0,  1, 0x1f, 0xffffffff; add.rn.f32 %f0, %f0, %f11;

    setp.eq.u32 %p11, %r12, 0;
    @%p11 mov.f32 %f14, %f0;
    add.u32 %r12, %r12, 1;
    setp.lt.u32 %p11, %r12, 2;
    @%p11 bra L_MU_PASS;

    // Lane 0: silu(g) * u where g=%f14, u=%f0
    setp.ne.u32 %p11, %r6, 0;
    @%p11 bra L_MU_EXIT;
    abs.f32 %f12, %f14;
    mul.rn.f32 %f12, %f12, 0fBFB8AA3B; // -log2(e)
    ex2.approx.f32 %f12, %f12;         // exp(-|g|)
    add.rn.f32 %f13, 0f3F800000, %f12; // 1 + exp(-|g|)
    setp.ge.f32 %p11, %f14, 0f00000000;
    selp.f32 %f15, 0f3F800000, %f12, %p11;
    div.rn.f32 %f15, %f15, %f13;       // sigmoid(g)
    mul.rn.f32 %f16, %f14, %f15;       // silu(g)
    mul.rn.f32 %f17, %f16, %f0;        // silu(g) * u

    mul.wide.u32 %rd17, %r8, %r2;
    cvt.u64.u32 %rd16, %r7;
    add.u64 %rd17, %rd17, %rd16;
    shl.b64 %rd17, %rd17, 2;
    add.u64 %rd17, %rd4, %rd17;
    st.global.f32 [%rd17], %f17;

L_MU_EXIT:
    ret;
}

// ============================================================================
// 7. q4_gguf_moe_down_reduce_f32
//    Grid: (ceil(h / 8), m, 1), Block: (256, 1, 1)
//    Canonical ascending k=0..top_k-1 weighted sum of GGUF down_proj outputs.
//    0-ULP batch-invariant (M=1 == M=8 == M=64) and placement-invariant!
// ============================================================================
.visible .entry q4_gguf_moe_down_reduce_f32(
    .param .u64 p_act,
    .param .u64 p_slab,
    .param .u64 p_exp_ptrs,
    .param .u64 p_top_eids,
    .param .u64 p_top_wts,
    .param .u64 p_out,
    .param .u32 p_m,
    .param .u32 p_h,
    .param .u32 p_i,
    .param .u32 p_k,
    .param .u64 p_stride,
    .param .u64 p_off_down,
    .param .u32 p_ty_down,
    .param .u32 p_accum
) {
    .reg .pred %p<12>;
    .reg .b16 %h<2>;
    .reg .s32 %rs<4>;
    .reg .u32 %r<32>;
    .reg .u64 %rd<18>;
    .reg .f32 %f<16>;

    ld.param.u64 %rd0, [p_act];
    ld.param.u64 %rd1, [p_slab];
    ld.param.u64 %rd2, [p_exp_ptrs];
    ld.param.u64 %rd3, [p_top_eids];
    ld.param.u64 %rd4, [p_top_wts];
    ld.param.u64 %rd5, [p_out];
    ld.param.u32 %r0, [p_m];
    ld.param.u32 %r1, [p_h];
    ld.param.u32 %r2, [p_i];
    ld.param.u32 %r3, [p_k];
    ld.param.u64 %rd6, [p_stride];
    ld.param.u64 %rd7, [p_off_down];
    ld.param.u32 %r13, [p_ty_down];

    mov.u32 %r4, %tid.x;
    shr.u32 %r5, %r4, 5;            // warp_id 0..7
    and.b32 %r6, %r4, 31;           // lane 0..31
    mov.u32 %r7, %ctaid.x;
    shl.b32 %r7, %r7, 3;
    add.u32 %r7, %r7, %r5;          // row in 0..h-1
    setp.ge.u32 %p0, %r7, %r1;
    @%p0 bra L_MD_EXIT;

    mov.u32 %r8, %ctaid.y;          // t in 0..m-1
    setp.ge.u32 %p1, %r8, %r0;
    @%p1 bra L_MD_EXIT;

    mov.f32 %f14, 0f00000000;       // weighted sum
    mov.u32 %r9, 0;                 // ki = 0..k-1

L_MD_KLOOP:
    setp.ge.u32 %p2, %r9, %r3;
    @%p2 bra L_MD_DONE;

    mul.lo.u32 %r10, %r8, %r3;
    add.u32 %r10, %r10, %r9;        // slot = t * k + ki
    mul.wide.u32 %rd8, %r10, 4;
    add.u64 %rd9, %rd3, %rd8;
    ld.global.nc.u32 %r11, [%rd9];  // eid
    add.u64 %rd9, %rd4, %rd8;
    ld.global.nc.f32 %f13, [%rd9];  // wt

    setp.ne.u64 %p3, %rd2, 0;
    @!%p3 bra L_MD_SLAB;
    mul.wide.u32 %rd10, %r11, 8;
    add.u64 %rd10, %rd2, %rd10;
    ld.global.nc.u64 %rd11, [%rd10];
    bra L_MD_HAVE_BASE;
L_MD_SLAB:
    cvt.u64.u32 %rd10, %r11;
    mul.lo.u64 %rd10, %rd10, %rd6;
    add.u64 %rd11, %rd1, %rd10;
L_MD_HAVE_BASE:
    setp.eq.u64 %p4, %rd11, 0;
    @%p4 bra L_MD_KNEXT;

    add.u64 %rd12, %rd11, %rd7;     // down weight base
    // act_ptr = p_act + (slot * i + lane) * 4
    mul.wide.u32 %rd13, %r10, %r2;
    cvt.u64.u32 %rd14, %r6;
    add.u64 %rd13, %rd13, %rd14;
    shl.b64 %rd13, %rd13, 2;
    add.u64 %rd13, %rd0, %rd13;
    mov.f32 %f0, 0f00000000;

    setp.eq.u32 %p5, %r13, 8;
    @%p5 bra L_MD_Q8;
    setp.eq.u32 %p6, %r13, 12;
    @%p6 bra L_MD_Q4K;
    setp.eq.u32 %p7, %r13, 13;
    @%p7 bra L_MD_Q5K;
    setp.eq.u32 %p8, %r13, 14;
    @%p8 bra L_MD_Q6K;
    bra L_MD_RED;

L_MD_Q8:
    shr.u32 %r14, %r2, 5;
    mul.lo.u32 %r15, %r14, 34;
    mul.wide.u32 %rd14, %r7, %r15;
    add.u64 %rd12, %rd12, %rd14;
    add.u32 %r16, %r6, 2; cvt.u64.u32 %rd15, %r16;
    mov.u32 %r17, 0;
L_MD_Q8_L:
    setp.ge.u32 %p9, %r17, %r14;
    @%p9 bra L_MD_RED;
    ld.global.nc.b16 %h0, [%rd12]; cvt.f32.f16 %f1, %h0;
    add.u64 %rd16, %rd12, %rd15;
    ld.global.nc.s8 %rs0, [%rd16]; cvt.rn.f32.s32 %f2, %rs0;
    mul.rn.f32 %f3, %f1, %f2;
    ld.global.nc.f32 %f4, [%rd13];
    fma.rn.f32 %f0, %f3, %f4, %f0;
    add.u64 %rd12, %rd12, 34;
    add.u64 %rd13, %rd13, 128;
    add.u32 %r17, %r17, 1;
    bra L_MD_Q8_L;

L_MD_Q4K:
    shr.u32 %r14, %r2, 8;
    mul.lo.u32 %r15, %r14, 144;
    mul.wide.u32 %rd14, %r7, %r15;
    add.u64 %rd12, %rd12, %rd14;
    mov.u32 %r17, 0;
L_MD_Q4K_B:
    setp.ge.u32 %p9, %r17, %r14;
    @%p9 bra L_MD_RED;
    ld.global.nc.b16 %h0, [%rd12]; cvt.f32.f16 %f1, %h0;
    ld.global.nc.b16 %h1, [%rd12+2]; cvt.f32.f16 %f2, %h1;
    mov.u32 %r18, 0;
L_MD_Q4K_C:
    shl.b32 %r19, %r18, 1;
    setp.lt.u32 %p10, %r18, 2;
    @!%p10 bra L_MD_Q4K_HI;
    add.u32 %r20, %r19, 4; cvt.u64.u32 %rd15, %r20; add.u64 %rd15, %rd12, %rd15;
    ld.global.nc.u8 %r21, [%rd15]; and.b32 %r22, %r21, 63;
    ld.global.nc.u8 %r21, [%rd15+1]; and.b32 %r23, %r21, 63;
    ld.global.nc.u8 %r21, [%rd15+4]; and.b32 %r24, %r21, 63;
    ld.global.nc.u8 %r21, [%rd15+5]; and.b32 %r25, %r21, 63;
    bra L_MD_Q4K_Q;
L_MD_Q4K_HI:
    add.u32 %r20, %r19, 8; cvt.u64.u32 %rd15, %r20; add.u64 %rd15, %rd12, %rd15;
    ld.global.nc.u8 %r21, [%rd15]; ld.global.nc.u8 %r26, [%rd15+1];
    cvt.u64.u32 %rd16, %r19; add.u64 %rd16, %rd12, %rd16;
    ld.global.nc.u8 %r27, [%rd16]; ld.global.nc.u8 %r28, [%rd16+1]; ld.global.nc.u8 %r29, [%rd16+4];
    and.b32 %r22, %r21, 15; shr.u32 %r27, %r27, 6; shl.b32 %r27, %r27, 4; or.b32 %r22, %r22, %r27;
    shr.u32 %r24, %r21, 4;  shr.u32 %r29, %r29, 6; shl.b32 %r29, %r29, 4; or.b32 %r24, %r24, %r29;
    ld.global.nc.u8 %r29, [%rd16+5];
    and.b32 %r23, %r26, 15; shr.u32 %r28, %r28, 6; shl.b32 %r28, %r28, 4; or.b32 %r23, %r23, %r28;
    shr.u32 %r25, %r26, 4;  shr.u32 %r29, %r29, 6; shl.b32 %r29, %r29, 4; or.b32 %r25, %r25, %r29;
L_MD_Q4K_Q:
    cvt.rn.f32.u32 %f3, %r22; mul.rn.f32 %f3, %f1, %f3;
    cvt.rn.f32.u32 %f4, %r24; mul.rn.f32 %f4, %f2, %f4; neg.f32 %f4, %f4;
    cvt.rn.f32.u32 %f5, %r23; mul.rn.f32 %f5, %f1, %f5;
    cvt.rn.f32.u32 %f6, %r25; mul.rn.f32 %f6, %f2, %f6; neg.f32 %f6, %f6;
    shl.b32 %r20, %r18, 5; add.u32 %r20, %r20, %r6; add.u32 %r20, %r20, 16;
    cvt.u64.u32 %rd15, %r20; add.u64 %rd15, %rd12, %rd15;
    ld.global.nc.u8 %r21, [%rd15];
    and.b32 %r22, %r21, 15; shr.u32 %r23, %r21, 4;
    cvt.rn.f32.u32 %f7, %r22; fma.rn.f32 %f7, %f3, %f7, %f4;
    cvt.rn.f32.u32 %f8, %r23; fma.rn.f32 %f8, %f5, %f8, %f6;
    ld.global.nc.f32 %f9, [%rd13]; fma.rn.f32 %f0, %f7, %f9, %f0;
    ld.global.nc.f32 %f10, [%rd13+128]; fma.rn.f32 %f0, %f8, %f10, %f0;
    add.u64 %rd13, %rd13, 256;
    add.u32 %r18, %r18, 1;
    setp.lt.u32 %p10, %r18, 4;
    @%p10 bra L_MD_Q4K_C;
    add.u64 %rd12, %rd12, 144;
    add.u32 %r17, %r17, 1;
    bra L_MD_Q4K_B;

L_MD_Q5K:
    shr.u32 %r14, %r2, 8;
    mul.lo.u32 %r15, %r14, 176;
    mul.wide.u32 %rd14, %r7, %r15;
    add.u64 %rd12, %rd12, %rd14;
    mov.u32 %r17, 0;
L_MD_Q5K_B:
    setp.ge.u32 %p9, %r17, %r14;
    @%p9 bra L_MD_RED;
    ld.global.nc.b16 %h0, [%rd12]; cvt.f32.f16 %f1, %h0;
    ld.global.nc.b16 %h1, [%rd12+2]; cvt.f32.f16 %f2, %h1;
    add.u32 %r20, %r6, 16; cvt.u64.u32 %rd15, %r20; add.u64 %rd15, %rd12, %rd15;
    ld.global.nc.u8 %r30, [%rd15];
    mov.u32 %r18, 0;
L_MD_Q5K_C:
    shl.b32 %r19, %r18, 1;
    add.u32 %r31, %r19, 1;
    setp.lt.u32 %p10, %r18, 2;
    @!%p10 bra L_MD_Q5K_HI;
    add.u32 %r20, %r19, 4; cvt.u64.u32 %rd15, %r20; add.u64 %rd15, %rd12, %rd15;
    ld.global.nc.u8 %r21, [%rd15]; and.b32 %r22, %r21, 63;
    ld.global.nc.u8 %r21, [%rd15+1]; and.b32 %r23, %r21, 63;
    ld.global.nc.u8 %r21, [%rd15+4]; and.b32 %r24, %r21, 63;
    ld.global.nc.u8 %r21, [%rd15+5]; and.b32 %r25, %r21, 63;
    bra L_MD_Q5K_Q;
L_MD_Q5K_HI:
    add.u32 %r20, %r19, 8; cvt.u64.u32 %rd15, %r20; add.u64 %rd15, %rd12, %rd15;
    ld.global.nc.u8 %r21, [%rd15]; ld.global.nc.u8 %r26, [%rd15+1];
    cvt.u64.u32 %rd16, %r19; add.u64 %rd16, %rd12, %rd16;
    ld.global.nc.u8 %r27, [%rd16]; ld.global.nc.u8 %r28, [%rd16+1]; ld.global.nc.u8 %r29, [%rd16+4];
    and.b32 %r22, %r21, 15; shr.u32 %r27, %r27, 6; shl.b32 %r27, %r27, 4; or.b32 %r22, %r22, %r27;
    shr.u32 %r24, %r21, 4;  shr.u32 %r29, %r29, 6; shl.b32 %r29, %r29, 4; or.b32 %r24, %r24, %r29;
    ld.global.nc.u8 %r29, [%rd16+5];
    and.b32 %r23, %r26, 15; shr.u32 %r28, %r28, 6; shl.b32 %r28, %r28, 4; or.b32 %r23, %r23, %r28;
    shr.u32 %r25, %r26, 4;  shr.u32 %r29, %r29, 6; shl.b32 %r29, %r29, 4; or.b32 %r25, %r25, %r29;
L_MD_Q5K_Q:
    cvt.rn.f32.u32 %f3, %r22; mul.rn.f32 %f3, %f1, %f3;
    cvt.rn.f32.u32 %f4, %r24; mul.rn.f32 %f4, %f2, %f4; neg.f32 %f4, %f4;
    cvt.rn.f32.u32 %f5, %r23; mul.rn.f32 %f5, %f1, %f5;
    cvt.rn.f32.u32 %f6, %r25; mul.rn.f32 %f6, %f2, %f6; neg.f32 %f6, %f6;
    shl.b32 %r20, %r18, 5; add.u32 %r20, %r20, %r6; add.u32 %r20, %r20, 48;
    cvt.u64.u32 %rd15, %r20; add.u64 %rd15, %rd12, %rd15;
    ld.global.nc.u8 %r21, [%rd15];
    and.b32 %r22, %r21, 15; shr.u32 %r26, %r30, %r19; and.b32 %r26, %r26, 1; shl.b32 %r26, %r26, 4; or.b32 %r22, %r22, %r26;
    shr.u32 %r23, %r21, 4;  shr.u32 %r26, %r30, %r31; and.b32 %r26, %r26, 1; shl.b32 %r26, %r26, 4; or.b32 %r23, %r23, %r26;
    cvt.rn.f32.u32 %f7, %r22; fma.rn.f32 %f7, %f3, %f7, %f4;
    cvt.rn.f32.u32 %f8, %r23; fma.rn.f32 %f8, %f5, %f8, %f6;
    ld.global.nc.f32 %f9, [%rd13]; fma.rn.f32 %f0, %f7, %f9, %f0;
    ld.global.nc.f32 %f10, [%rd13+128]; fma.rn.f32 %f0, %f8, %f10, %f0;
    add.u64 %rd13, %rd13, 256;
    add.u32 %r18, %r18, 1;
    setp.lt.u32 %p10, %r18, 4;
    @%p10 bra L_MD_Q5K_C;
    add.u64 %rd12, %rd12, 176;
    add.u32 %r17, %r17, 1;
    bra L_MD_Q5K_B;

L_MD_Q6K:
    shr.u32 %r14, %r2, 8;
    mul.lo.u32 %r15, %r14, 210;
    mul.wide.u32 %rd14, %r7, %r15;
    add.u64 %rd12, %rd12, %rd14;
    shr.u32 %r16, %r6, 4;
    mov.u32 %r17, 0;
L_MD_Q6K_B:
    setp.ge.u32 %p9, %r17, %r14;
    @%p9 bra L_MD_RED;
    ld.global.nc.b16 %h0, [%rd12+208]; cvt.f32.f16 %f1, %h0;
    mov.u32 %r18, 0;
L_MD_Q6K_H:
    shl.b32 %r19, %r18, 6; add.u32 %r19, %r19, %r6; cvt.u64.u32 %rd15, %r19; add.u64 %rd15, %rd12, %rd15;
    ld.global.nc.u8 %r20, [%rd15]; ld.global.nc.u8 %r21, [%rd15+32];
    shl.b32 %r19, %r18, 5; add.u32 %r19, %r19, %r6; add.u32 %r19, %r19, 128; cvt.u64.u32 %rd15, %r19; add.u64 %rd15, %rd12, %rd15;
    ld.global.nc.u8 %r22, [%rd15];
    shl.b32 %r19, %r18, 3; add.u32 %r19, %r19, %r16; add.u32 %r19, %r19, 192; cvt.u64.u32 %rd16, %r19; add.u64 %rd16, %rd12, %rd16;

    ld.global.nc.s8 %rs0, [%rd16];
    and.b32 %r23, %r20, 15; and.b32 %r24, %r22, 3; shl.b32 %r24, %r24, 4; or.b32 %r23, %r23, %r24; mov.b32 %rs1, %r23; sub.s32 %rs1, %rs1, 32;
    cvt.rn.f32.s32 %f2, %rs0; mul.rn.f32 %f2, %f1, %f2; cvt.rn.f32.s32 %f3, %rs1; mul.rn.f32 %f4, %f2, %f3;
    ld.global.nc.f32 %f5, [%rd13]; fma.rn.f32 %f0, %f4, %f5, %f0;

    ld.global.nc.s8 %rs0, [%rd16+2];
    and.b32 %r23, %r21, 15; shr.u32 %r24, %r22, 2; and.b32 %r24, %r24, 3; shl.b32 %r24, %r24, 4; or.b32 %r23, %r23, %r24; mov.b32 %rs1, %r23; sub.s32 %rs1, %rs1, 32;
    cvt.rn.f32.s32 %f2, %rs0; mul.rn.f32 %f2, %f1, %f2; cvt.rn.f32.s32 %f3, %rs1; mul.rn.f32 %f4, %f2, %f3;
    ld.global.nc.f32 %f5, [%rd13+128]; fma.rn.f32 %f0, %f4, %f5, %f0;

    ld.global.nc.s8 %rs0, [%rd16+4];
    shr.u32 %r23, %r20, 4; shr.u32 %r24, %r22, 4; and.b32 %r24, %r24, 3; shl.b32 %r24, %r24, 4; or.b32 %r23, %r23, %r24; mov.b32 %rs1, %r23; sub.s32 %rs1, %rs1, 32;
    cvt.rn.f32.s32 %f2, %rs0; mul.rn.f32 %f2, %f1, %f2; cvt.rn.f32.s32 %f3, %rs1; mul.rn.f32 %f4, %f2, %f3;
    ld.global.nc.f32 %f5, [%rd13+256]; fma.rn.f32 %f0, %f4, %f5, %f0;

    ld.global.nc.s8 %rs0, [%rd16+6];
    shr.u32 %r23, %r21, 4; shr.u32 %r24, %r22, 6; and.b32 %r24, %r24, 3; shl.b32 %r24, %r24, 4; or.b32 %r23, %r23, %r24; mov.b32 %rs1, %r23; sub.s32 %rs1, %rs1, 32;
    cvt.rn.f32.s32 %f2, %rs0; mul.rn.f32 %f2, %f1, %f2; cvt.rn.f32.s32 %f3, %rs1; mul.rn.f32 %f4, %f2, %f3;
    ld.global.nc.f32 %f5, [%rd13+384]; fma.rn.f32 %f0, %f4, %f5, %f0;

    add.u64 %rd13, %rd13, 512;
    add.u32 %r18, %r18, 1;
    setp.lt.u32 %p10, %r18, 2;
    @%p10 bra L_MD_Q6K_H;
    add.u64 %rd12, %rd12, 210;
    add.u32 %r17, %r17, 1;
    bra L_MD_Q6K_B;

L_MD_RED:
    shfl.sync.bfly.b32 %f11, %f0, 16, 0x1f, 0xffffffff; add.rn.f32 %f0, %f0, %f11;
    shfl.sync.bfly.b32 %f11, %f0,  8, 0x1f, 0xffffffff; add.rn.f32 %f0, %f0, %f11;
    shfl.sync.bfly.b32 %f11, %f0,  4, 0x1f, 0xffffffff; add.rn.f32 %f0, %f0, %f11;
    shfl.sync.bfly.b32 %f11, %f0,  2, 0x1f, 0xffffffff; add.rn.f32 %f0, %f0, %f11;
    shfl.sync.bfly.b32 %f11, %f0,  1, 0x1f, 0xffffffff; add.rn.f32 %f0, %f0, %f11;
    fma.rn.f32 %f14, %f13, %f0, %f14;

L_MD_KNEXT:
    add.u32 %r9, %r9, 1;
    bra L_MD_KLOOP;

L_MD_DONE:
    setp.ne.u32 %p11, %r6, 0;
    @%p11 bra L_MD_EXIT;

    ld.param.u32 %r12, [p_accum];
    mul.wide.u32 %rd17, %r8, %r1;
    cvt.u64.u32 %rd16, %r7;
    add.u64 %rd17, %rd17, %rd16;
    shl.b64 %rd17, %rd17, 2;
    add.u64 %rd17, %rd5, %rd17;
    setp.ne.u32 %p11, %r12, 0;
    @!%p11 bra L_MD_ST;
    ld.global.f32 %f15, [%rd17];
    add.rn.f32 %f14, %f14, %f15;
L_MD_ST:
    st.global.f32 [%rd17], %f14;

L_MD_EXIT:
    ret;
}
"#;
