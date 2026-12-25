//! Pure-ASCII PTX 8.0 (sm_80+) kernels for Qwen Sparse Attention (QSA) indexing and sparse GQA.
//!
//! Ported directly from the reference Qwen4Exp QSA specification:
//! - Indexer projection: `index_qk_proj` [640, 2048] -> 4 Q heads (d=128) + 1 raw K head (d=128)
//! - Queries: GemmaRMSNorm (1 + w, eps) + partial NeoX RoPE (rotary_dim = 64) at token position
//! - Compressed keys: average-pooled over complete blocks of r = 4 tokens, rounded to BF16,
//!   GemmaRMSNorm (1 + w, eps) + partial NeoX RoPE at block start position (4 * b), stored as BF16
//! - Scores: `sum_{h=0..3} max(0, dot(q[h], k_comp[b])) / sqrt(128)` for `b < (pos + 1) / 4`
//! - Top-K: exact 32-step order-preserving radix selection of `min(512, vis_blocks)` blocks in
//!   strictly ascending block order with deterministic lower-index tie-breaking
//! - Sparse GQA: attends to the `4 * n_sel` tokens of selected blocks plus the `0..3` causal tail
//!   tokens of the current incomplete block.
//!
//! All floating-point add/sub/mul/fma instructions carry explicit `.rn` rounding modifiers.

pub const PTX_QSA: &str = r#"
.version 8.0
.target sm_80
.address_size 64

// ============================================================================
// 1. q4_qsa_prep_q_f32
//    Input:  p_qk_proj [M, 640] F32 (first 512 = 4 Q heads x 128, last 128 = raw K)
//    Output: p_q_out   [M, 4, 128] F32 (GemmaRMSNorm + partial NeoX RoPE, rotary_dim=64)
//    Grid: (4, M, 1), Block: (128, 1, 1)
// ============================================================================
.visible .entry q4_qsa_prep_q_f32(
    .param .u64 p_qk_proj,
    .param .u64 p_qnorm_bf16,
    .param .u64 p_cos,
    .param .u64 p_sin,
    .param .u64 p_q_out,
    .param .u64 p_pos_arr,
    .param .u32 p_is_batched,
    .param .f32 p_eps
)
{
    .shared .align 4 .f32 s_vec[128];
    .shared .align 4 .f32 s_warp[4];
    .reg .pred %p<4>;
    .reg .b16 %h<2>;
    .reg .u32 %r<16>;
    .reg .u64 %rd<12>;
    .reg .f32 %f<16>;

    ld.param.u64 %rd0, [p_qk_proj];
    ld.param.u64 %rd1, [p_qnorm_bf16];
    ld.param.u64 %rd2, [p_cos];
    ld.param.u64 %rd3, [p_sin];
    ld.param.u64 %rd4, [p_q_out];
    ld.param.u64 %rd5, [p_pos_arr];
    ld.param.u32 %r0,  [p_is_batched];
    ld.param.f32 %f14, [p_eps];

    mov.u32 %r1, %ctaid.x;         // q_h in 0..3
    mov.u32 %r2, %ctaid.y;         // m in 0..M-1
    mov.u32 %r3, %tid.x;           // d in 0..127
    shr.u32 %r4, %r3, 5;           // warp 0..3
    and.b32 %r5, %r3, 31;          // lane 0..31

    // cur_pos = is_batched ? pos_arr[m] : pos_arr[0] + m
    setp.ne.u32 %p0, %r0, 0;
    selp.u32 %r6, %r2, 0, %p0;
    cvt.u64.u32 %rd6, %r6; shl.b64 %rd6, %rd6, 2; add.u64 %rd6, %rd5, %rd6;
    ld.global.nc.u32 %r7, [%rd6];
    @!%p0 add.u32 %r7, %r7, %r2;   // cur_pos

    // Load x = qk_proj[m * 640 + q_h * 128 + d]
    mul.lo.u32 %r8, %r2, 640;
    shl.b32 %r9, %r1, 7;
    add.u32 %r8, %r8, %r9;
    add.u32 %r8, %r8, %r3;
    cvt.u64.u32 %rd6, %r8; shl.b64 %rd6, %rd6, 2; add.u64 %rd6, %rd0, %rd6;
    ld.global.nc.f32 %f0, [%rd6];

    // RMSNorm over 128 dims
    mul.rn.f32 %f1, %f0, %f0;
    shfl.sync.bfly.b32 %f2, %f1, 16, 0x1f, 0xffffffff; add.rn.f32 %f1, %f1, %f2;
    shfl.sync.bfly.b32 %f2, %f1,  8, 0x1f, 0xffffffff; add.rn.f32 %f1, %f1, %f2;
    shfl.sync.bfly.b32 %f2, %f1,  4, 0x1f, 0xffffffff; add.rn.f32 %f1, %f1, %f2;
    shfl.sync.bfly.b32 %f2, %f1,  2, 0x1f, 0xffffffff; add.rn.f32 %f1, %f1, %f2;
    shfl.sync.bfly.b32 %f2, %f1,  1, 0x1f, 0xffffffff; add.rn.f32 %f1, %f1, %f2;
    setp.eq.u32 %p1, %r5, 0;
    mov.u64 %rd7, s_warp; cvt.u64.u32 %rd8, %r4; shl.b64 %rd8, %rd8, 2; add.u64 %rd7, %rd7, %rd8;
    @%p1 st.shared.f32 [%rd7], %f1;
    bar.sync 0;
    ld.shared.f32 %f1, [s_warp];
    ld.shared.f32 %f2, [s_warp + 4];
    ld.shared.f32 %f3, [s_warp + 8];
    ld.shared.f32 %f4, [s_warp + 12];
    add.rn.f32 %f1, %f1, %f2;
    add.rn.f32 %f3, %f3, %f4;
    add.rn.f32 %f1, %f1, %f3;
    mul.rn.f32 %f1, %f1, 0f3C000000; // / 128.0
    add.rn.f32 %f1, %f1, %f14;
    rsqrt.approx.f32 %f1, %f1;

    // Multiply by (1.0 + qnorm[d]) and round to BF16->F32 like HF Qwen4ExpTextRMSNorm
    cvt.u64.u32 %rd7, %r3; shl.b64 %rd7, %rd7, 1; add.u64 %rd7, %rd1, %rd7;
    ld.global.nc.u16 %r10, [%rd7]; shl.b32 %r10, %r10, 16; mov.b32 %f5, %r10;
    add.rn.f32 %f5, %f5, 1.0;
    mul.rn.f32 %f0, %f0, %f1;
    mul.rn.f32 %f0, %f0, %f5;
    cvt.rn.bf16.f32 %h0, %f0;
    cvt.f32.bf16 %f0, %h0;

    mov.u64 %rd9, s_vec; cvt.u64.u32 %rd10, %r3; shl.b64 %rd10, %rd10, 2; add.u64 %rd9, %rd9, %rd10;
    st.shared.f32 [%rd9], %f0;
    bar.sync 0;

    // Partial NeoX RoPE on first 64 dims: threads 0..31 rotate pair (d, d+32)
    setp.ge.u32 %p2, %r3, 32;
    @%p2 bra L_QSA_PQ_DONE;
    shl.b32 %r11, %r7, 5;          // cur_pos * 32
    add.u32 %r11, %r11, %r3;
    cvt.u64.u32 %rd10, %r11; shl.b64 %rd10, %rd10, 2;
    add.u64 %rd11, %rd2, %rd10; ld.global.nc.f32 %f6, [%rd11]; // cos
    add.u64 %rd11, %rd3, %rd10; ld.global.nc.f32 %f7, [%rd11]; // sin
    ld.shared.f32 %f8, [%rd9];         // x1
    ld.shared.f32 %f9, [%rd9 + 128];   // x2
    mul.rn.f32 %f10, %f8, %f6; neg.f32 %f11, %f9; fma.rn.f32 %f10, %f11, %f7, %f10;
    mul.rn.f32 %f11, %f9, %f6; fma.rn.f32 %f11, %f8, %f7, %f11;
    cvt.rn.bf16.f32 %h0, %f10; cvt.f32.bf16 %f10, %h0;
    cvt.rn.bf16.f32 %h1, %f11; cvt.f32.bf16 %f11, %h1;
    st.shared.f32 [%rd9],       %f10;
    st.shared.f32 [%rd9 + 128], %f11;

L_QSA_PQ_DONE:
    bar.sync 0;
    ld.shared.f32 %f0, [%rd9];
    // Store q_out[m * 512 + q_h * 128 + d]
    shl.b32 %r12, %r2, 9;
    shl.b32 %r13, %r1, 7;
    add.u32 %r12, %r12, %r13;
    add.u32 %r12, %r12, %r3;
    cvt.u64.u32 %rd11, %r12; shl.b64 %rd11, %rd11, 2; add.u64 %rd11, %rd4, %rd11;
    st.global.f32 [%rd11], %f0;
    ret;
}

// ============================================================================
// 2. q4_qsa_pool_k_single_f32
//    Pools all newly completed 4-token blocks in [pos, pos + M) into p_k_comp_bf16.
//    Grid: ((M + 3) / 4, 1, 1), Block: (128, 1, 1)
// ============================================================================
.visible .entry q4_qsa_pool_k_single_f32(
    .param .u64 p_qk_proj,
    .param .u64 p_raw_k_tail,
    .param .u64 p_knorm_bf16,
    .param .u64 p_cos,
    .param .u64 p_sin,
    .param .u64 p_k_comp_bf16,
    .param .u64 p_pos_ptr,
    .param .u32 p_m,
    .param .f32 p_eps
)
{
    .shared .align 4 .f32 s_vec[128];
    .shared .align 4 .f32 s_warp[4];
    .reg .pred %p<6>;
    .reg .b16 %h<3>;
    .reg .u32 %r<18>;
    .reg .u64 %rd<14>;
    .reg .f32 %f<18>;

    ld.param.u64 %rd0, [p_qk_proj];
    ld.param.u64 %rd1, [p_raw_k_tail];
    ld.param.u64 %rd2, [p_knorm_bf16];
    ld.param.u64 %rd3, [p_cos];
    ld.param.u64 %rd4, [p_sin];
    ld.param.u64 %rd5, [p_k_comp_bf16];
    ld.param.u64 %rd6, [p_pos_ptr];
    ld.param.u32 %r0,  [p_m];
    ld.param.f32 %f14, [p_eps];

    ld.global.nc.u32 %r1, [%rd6];  // p_start = pos
    add.u32 %r2, %r1, %r0;         // p_end = pos + M
    shr.u32 %r3, %r1, 2;           // b_start = p_start / 4
    shr.u32 %r4, %r2, 2;           // b_end = p_end / 4
    mov.u32 %r5, %ctaid.x;
    add.u32 %r6, %r3, %r5;         // b = b_start + ctaid.x
    setp.ge.u32 %p0, %r6, %r4;
    @%p0 bra L_PK_EX;

    mov.u32 %r7, %tid.x;           // d in 0..127
    shr.u32 %r8, %r7, 5;           // warp 0..3
    and.b32 %r9, %r7, 31;          // lane 0..31
    shl.b32 %r10, %r6, 2;          // blk_tok_start = 4 * b

    // Load 4 raw_k values for tokens t = 4*b + {0,1,2,3}
    // Token 0:
    setp.lt.u32 %p1, %r10, %r1;
    @%p1 bra L_PK_T0_TAIL;
    sub.u32 %r11, %r10, %r1; mul.lo.u32 %r11, %r11, 640; add.u32 %r11, %r11, 512; add.u32 %r11, %r11, %r7;
    cvt.u64.u32 %rd7, %r11; shl.b64 %rd7, %rd7, 2; add.u64 %rd7, %rd0, %rd7;
    ld.global.nc.f32 %f0, [%rd7];
    bra L_PK_T1;
L_PK_T0_TAIL:
    cvt.u64.u32 %rd7, %r7; shl.b64 %rd7, %rd7, 2; add.u64 %rd7, %rd1, %rd7;
    ld.global.nc.f32 %f0, [%rd7];

L_PK_T1:
    add.u32 %r12, %r10, 1;
    setp.lt.u32 %p1, %r12, %r1;
    @%p1 bra L_PK_T1_TAIL;
    sub.u32 %r11, %r12, %r1; mul.lo.u32 %r11, %r11, 640; add.u32 %r11, %r11, 512; add.u32 %r11, %r11, %r7;
    cvt.u64.u32 %rd7, %r11; shl.b64 %rd7, %rd7, 2; add.u64 %rd7, %rd0, %rd7;
    ld.global.nc.f32 %f1, [%rd7];
    bra L_PK_T2;
L_PK_T1_TAIL:
    add.u32 %r11, %r7, 128; cvt.u64.u32 %rd7, %r11; shl.b64 %rd7, %rd7, 2; add.u64 %rd7, %rd1, %rd7;
    ld.global.nc.f32 %f1, [%rd7];

L_PK_T2:
    add.u32 %r12, %r10, 2;
    setp.lt.u32 %p1, %r12, %r1;
    @%p1 bra L_PK_T2_TAIL;
    sub.u32 %r11, %r12, %r1; mul.lo.u32 %r11, %r11, 640; add.u32 %r11, %r11, 512; add.u32 %r11, %r11, %r7;
    cvt.u64.u32 %rd7, %r11; shl.b64 %rd7, %rd7, 2; add.u64 %rd7, %rd0, %rd7;
    ld.global.nc.f32 %f2, [%rd7];
    bra L_PK_T3;
L_PK_T2_TAIL:
    add.u32 %r11, %r7, 256; cvt.u64.u32 %rd7, %r11; shl.b64 %rd7, %rd7, 2; add.u64 %rd7, %rd1, %rd7;
    ld.global.nc.f32 %f2, [%rd7];

L_PK_T3:
    add.u32 %r12, %r10, 3;
    // t3 is always >= p_start because b < p_end/4 and b >= p_start/4 implies 4*b+3 >= p_start
    sub.u32 %r11, %r12, %r1; mul.lo.u32 %r11, %r11, 640; add.u32 %r11, %r11, 512; add.u32 %r11, %r11, %r7;
    cvt.u64.u32 %rd7, %r11; shl.b64 %rd7, %rd7, 2; add.u64 %rd7, %rd0, %rd7;
    ld.global.nc.f32 %f3, [%rd7];

    // Fixed-order average: ((k0 + k1) + (k2 + k3)) * 0.25 -> BF16 -> F32
    add.rn.f32 %f0, %f0, %f1;
    add.rn.f32 %f2, %f2, %f3;
    add.rn.f32 %f0, %f0, %f2;
    mul.rn.f32 %f0, %f0, 0f3E800000; // * 0.25
    cvt.rn.bf16.f32 %h0, %f0;
    cvt.f32.bf16 %f0, %h0;

    // GemmaRMSNorm over 128 dims
    mul.rn.f32 %f4, %f0, %f0;
    shfl.sync.bfly.b32 %f5, %f4, 16, 0x1f, 0xffffffff; add.rn.f32 %f4, %f4, %f5;
    shfl.sync.bfly.b32 %f5, %f4,  8, 0x1f, 0xffffffff; add.rn.f32 %f4, %f4, %f5;
    shfl.sync.bfly.b32 %f5, %f4,  4, 0x1f, 0xffffffff; add.rn.f32 %f4, %f4, %f5;
    shfl.sync.bfly.b32 %f5, %f4,  2, 0x1f, 0xffffffff; add.rn.f32 %f4, %f4, %f5;
    shfl.sync.bfly.b32 %f5, %f4,  1, 0x1f, 0xffffffff; add.rn.f32 %f4, %f4, %f5;
    setp.eq.u32 %p2, %r9, 0;
    mov.u64 %rd8, s_warp; cvt.u64.u32 %rd9, %r8; shl.b64 %rd9, %rd9, 2; add.u64 %rd8, %rd8, %rd9;
    @%p2 st.shared.f32 [%rd8], %f4;
    bar.sync 0;
    ld.shared.f32 %f4, [s_warp];
    ld.shared.f32 %f5, [s_warp + 4];
    ld.shared.f32 %f6, [s_warp + 8];
    ld.shared.f32 %f7, [s_warp + 12];
    add.rn.f32 %f4, %f4, %f5;
    add.rn.f32 %f6, %f6, %f7;
    add.rn.f32 %f4, %f4, %f6;
    mul.rn.f32 %f4, %f4, 0f3C000000; // / 128.0
    add.rn.f32 %f4, %f4, %f14;
    rsqrt.approx.f32 %f4, %f4;

    cvt.u64.u32 %rd8, %r7; shl.b64 %rd8, %rd8, 1; add.u64 %rd8, %rd2, %rd8;
    ld.global.nc.u16 %r13, [%rd8]; shl.b32 %r13, %r13, 16; mov.b32 %f5, %r13;
    add.rn.f32 %f5, %f5, 1.0;
    mul.rn.f32 %f0, %f0, %f4;
    mul.rn.f32 %f0, %f0, %f5;
    cvt.rn.bf16.f32 %h0, %f0;
    cvt.f32.bf16 %f0, %h0;

    mov.u64 %rd10, s_vec; cvt.u64.u32 %rd11, %r7; shl.b64 %rd11, %rd11, 2; add.u64 %rd10, %rd10, %rd11;
    st.shared.f32 [%rd10], %f0;
    bar.sync 0;

    // Partial NeoX RoPE at block start position blk_tok_start = 4 * b
    setp.ge.u32 %p3, %r7, 32;
    @%p3 bra L_PK_ROPE_DONE;
    shl.b32 %r14, %r10, 5;         // (4 * b) * 32
    add.u32 %r14, %r14, %r7;
    cvt.u64.u32 %rd11, %r14; shl.b64 %rd11, %rd11, 2;
    add.u64 %rd12, %rd3, %rd11; ld.global.nc.f32 %f8, [%rd12];  // cos
    add.u64 %rd12, %rd4, %rd11; ld.global.nc.f32 %f9, [%rd12];  // sin
    ld.shared.f32 %f10, [%rd10];
    ld.shared.f32 %f11, [%rd10 + 128];
    mul.rn.f32 %f12, %f10, %f8; neg.f32 %f13, %f11; fma.rn.f32 %f12, %f13, %f9, %f12;
    mul.rn.f32 %f13, %f11, %f8; fma.rn.f32 %f13, %f10, %f9, %f13;
    st.shared.f32 [%rd10],       %f12;
    st.shared.f32 [%rd10 + 128], %f13;

L_PK_ROPE_DONE:
    bar.sync 0;
    ld.shared.f32 %f0, [%rd10];
    cvt.rn.bf16.f32 %h2, %f0;
    // Store BF16 at k_comp_bf16[b * 128 + d]
    shl.b32 %r15, %r6, 7; add.u32 %r15, %r15, %r7;
    cvt.u64.u32 %rd13, %r15; shl.b64 %rd13, %rd13, 1; add.u64 %rd13, %rd5, %rd13;
    st.global.b16 [%rd13], %h2;
L_PK_EX:
    ret;
}

// ============================================================================
// 3. q4_qsa_update_tail_single_f32
//    Saves trailing incomplete block tokens [4*((pos+M)/4) .. pos+M) into p_raw_k_tail.
//    Grid: (1, 1, 1), Block: (128, 1, 1)
// ============================================================================
.visible .entry q4_qsa_update_tail_single_f32(
    .param .u64 p_qk_proj,
    .param .u64 p_raw_k_tail,
    .param .u64 p_pos_ptr,
    .param .u32 p_m
)
{
    .reg .pred %p<3>;
    .reg .u32 %r<10>;
    .reg .u64 %rd<6>;
    .reg .f32 %f<2>;

    ld.param.u64 %rd0, [p_qk_proj];
    ld.param.u64 %rd1, [p_raw_k_tail];
    ld.param.u64 %rd2, [p_pos_ptr];
    ld.param.u32 %r0,  [p_m];

    ld.global.nc.u32 %r1, [%rd2];  // p_start
    add.u32 %r2, %r1, %r0;         // p_end
    and.b32 %r3, %r2, 0xFFFFFFFC;  // tail_start = (p_end / 4) * 4
    max.u32 %r4, %r1, %r3;         // copy_start = max(p_start, tail_start)
    mov.u32 %r5, %tid.x;           // d in 0..127

    mov.u32 %r6, %r4;
L_UT_LOOP:
    setp.ge.u32 %p0, %r6, %r2;
    @%p0 bra L_UT_EX;
    sub.u32 %r7, %r6, %r1;         // local row = t - p_start
    mul.lo.u32 %r7, %r7, 640; add.u32 %r7, %r7, 512; add.u32 %r7, %r7, %r5;
    cvt.u64.u32 %rd3, %r7; shl.b64 %rd3, %rd3, 2; add.u64 %rd3, %rd0, %rd3;
    ld.global.nc.f32 %f0, [%rd3];
    sub.u32 %r8, %r6, %r3;         // r = t - tail_start in 0..2
    shl.b32 %r8, %r8, 7; add.u32 %r8, %r8, %r5;
    cvt.u64.u32 %rd4, %r8; shl.b64 %rd4, %rd4, 2; add.u64 %rd4, %rd1, %rd4;
    st.global.f32 [%rd4], %f0;
    add.u32 %r6, %r6, 1;
    bra L_UT_LOOP;
L_UT_EX:
    ret;
}

// ============================================================================
// 4. q4_qsa_pool_k_paged_f32
//    Pools completed 4-token blocks into paged p_qsa_k_pool [num_blocks, 16, 128] BF16.
//    - is_batched == 1: Grid (1, B, 1) -> each CTA handles slot bi (m=1 token at pos_arr[bi]).
//    - is_batched == 0: Grid ((M + 3) / 4, 1, 1) -> handles slot_ids[0], M tokens at pos_arr[0].
//    Block: (128, 1, 1)
// ============================================================================
.visible .entry q4_qsa_pool_k_paged_f32(
    .param .u64 p_qk_proj,
    .param .u64 p_raw_k_tail_base,
    .param .u64 p_knorm_bf16,
    .param .u64 p_cos,
    .param .u64 p_sin,
    .param .u64 p_k_pool_bf16,
    .param .u64 p_block_tables,
    .param .u64 p_slot_ids,
    .param .u64 p_pos_arr,
    .param .u32 p_max_blocks,
    .param .u32 p_m,
    .param .u32 p_is_batched,
    .param .f32 p_eps
)
{
    .shared .align 4 .f32 s_vec[128];
    .shared .align 4 .f32 s_warp[4];
    .reg .pred %p<6>;
    .reg .b16 %h<3>;
    .reg .u32 %r<22>;
    .reg .u64 %rd<18>;
    .reg .f32 %f<18>;

    ld.param.u64 %rd0, [p_qk_proj];
    ld.param.u64 %rd1, [p_raw_k_tail_base];
    ld.param.u64 %rd2, [p_knorm_bf16];
    ld.param.u64 %rd3, [p_cos];
    ld.param.u64 %rd4, [p_sin];
    ld.param.u64 %rd5, [p_k_pool_bf16];
    ld.param.u64 %rd6, [p_block_tables];
    ld.param.u64 %rd7, [p_slot_ids];
    ld.param.u64 %rd8, [p_pos_arr];
    ld.param.u32 %r16, [p_max_blocks];
    ld.param.u32 %r0,  [p_m];
    ld.param.u32 %r17, [p_is_batched];
    ld.param.f32 %f14, [p_eps];

    mov.u32 %r18, %ctaid.y;        // bi (0..B-1 if batched, 0 if prefill)
    setp.ne.u32 %p5, %r17, 0;
    selp.u32 %r19, %r18, 0, %p5;
    cvt.u64.u32 %rd9, %r19; shl.b64 %rd9, %rd9, 2;
    add.u64 %rd10, %rd7, %rd9; ld.global.nc.u32 %r20, [%rd10]; // sid
    add.u64 %rd10, %rd8, %rd9; ld.global.nc.u32 %r1,  [%rd10]; // p_start
    selp.u32 %r21, 1, %r0, %p5;    // m_eff = is_batched ? 1 : p_m
    add.u32 %r2, %r1, %r21;        // p_end

    shr.u32 %r3, %r1, 2;           // b_start
    shr.u32 %r4, %r2, 2;           // b_end
    mov.u32 %r5, %ctaid.x;
    add.u32 %r6, %r3, %r5;         // b
    setp.ge.u32 %p0, %r6, %r4;
    @%p0 bra L_PKP_EX;

    // Offset p_raw_k_tail to slot sid (each slot = 4 * 128 F32 = 2048 bytes)
    cvt.u64.u32 %rd11, %r20; shl.b64 %rd11, %rd11, 11; add.u64 %rd1, %rd1, %rd11;
    // Offset p_qk_proj if batched (row bi = bi * 640 * 4 bytes)
    mul.lo.u32 %r19, %r18, 640;
    cvt.u64.u32 %rd11, %r19; shl.b64 %rd11, %rd11, 2;
    @%p5 add.u64 %rd0, %rd0, %rd11;

    mov.u32 %r7, %tid.x;           // d in 0..127
    shr.u32 %r8, %r7, 5;
    and.b32 %r9, %r7, 31;
    shl.b32 %r10, %r6, 2;          // blk_tok_start = 4 * b

    setp.lt.u32 %p1, %r10, %r1;
    @%p1 bra L_PKP_T0_TAIL;
    sub.u32 %r11, %r10, %r1; mul.lo.u32 %r11, %r11, 640; add.u32 %r11, %r11, 512; add.u32 %r11, %r11, %r7;
    cvt.u64.u32 %rd12, %r11; shl.b64 %rd12, %rd12, 2; add.u64 %rd12, %rd0, %rd12;
    ld.global.nc.f32 %f0, [%rd12];
    bra L_PKP_T1;
L_PKP_T0_TAIL:
    cvt.u64.u32 %rd12, %r7; shl.b64 %rd12, %rd12, 2; add.u64 %rd12, %rd1, %rd12;
    ld.global.nc.f32 %f0, [%rd12];

L_PKP_T1:
    add.u32 %r12, %r10, 1;
    setp.lt.u32 %p1, %r12, %r1;
    @%p1 bra L_PKP_T1_TAIL;
    sub.u32 %r11, %r12, %r1; mul.lo.u32 %r11, %r11, 640; add.u32 %r11, %r11, 512; add.u32 %r11, %r11, %r7;
    cvt.u64.u32 %rd12, %r11; shl.b64 %rd12, %rd12, 2; add.u64 %rd12, %rd0, %rd12;
    ld.global.nc.f32 %f1, [%rd12];
    bra L_PKP_T2;
L_PKP_T1_TAIL:
    add.u32 %r11, %r7, 128; cvt.u64.u32 %rd12, %r11; shl.b64 %rd12, %rd12, 2; add.u64 %rd12, %rd1, %rd12;
    ld.global.nc.f32 %f1, [%rd12];

L_PKP_T2:
    add.u32 %r12, %r10, 2;
    setp.lt.u32 %p1, %r12, %r1;
    @%p1 bra L_PKP_T2_TAIL;
    sub.u32 %r11, %r12, %r1; mul.lo.u32 %r11, %r11, 640; add.u32 %r11, %r11, 512; add.u32 %r11, %r11, %r7;
    cvt.u64.u32 %rd12, %r11; shl.b64 %rd12, %rd12, 2; add.u64 %rd12, %rd0, %rd12;
    ld.global.nc.f32 %f2, [%rd12];
    bra L_PKP_T3;
L_PKP_T2_TAIL:
    add.u32 %r11, %r7, 256; cvt.u64.u32 %rd12, %r11; shl.b64 %rd12, %rd12, 2; add.u64 %rd12, %rd1, %rd12;
    ld.global.nc.f32 %f2, [%rd12];

L_PKP_T3:
    add.u32 %r12, %r10, 3;
    sub.u32 %r11, %r12, %r1; mul.lo.u32 %r11, %r11, 640; add.u32 %r11, %r11, 512; add.u32 %r11, %r11, %r7;
    cvt.u64.u32 %rd12, %r11; shl.b64 %rd12, %rd12, 2; add.u64 %rd12, %rd0, %rd12;
    ld.global.nc.f32 %f3, [%rd12];

    add.rn.f32 %f0, %f0, %f1;
    add.rn.f32 %f2, %f2, %f3;
    add.rn.f32 %f0, %f0, %f2;
    mul.rn.f32 %f0, %f0, 0f3E800000;
    cvt.rn.bf16.f32 %h0, %f0;
    cvt.f32.bf16 %f0, %h0;

    mul.rn.f32 %f4, %f0, %f0;
    shfl.sync.bfly.b32 %f5, %f4, 16, 0x1f, 0xffffffff; add.rn.f32 %f4, %f4, %f5;
    shfl.sync.bfly.b32 %f5, %f4,  8, 0x1f, 0xffffffff; add.rn.f32 %f4, %f4, %f5;
    shfl.sync.bfly.b32 %f5, %f4,  4, 0x1f, 0xffffffff; add.rn.f32 %f4, %f4, %f5;
    shfl.sync.bfly.b32 %f5, %f4,  2, 0x1f, 0xffffffff; add.rn.f32 %f4, %f4, %f5;
    shfl.sync.bfly.b32 %f5, %f4,  1, 0x1f, 0xffffffff; add.rn.f32 %f4, %f4, %f5;
    setp.eq.u32 %p2, %r9, 0;
    mov.u64 %rd12, s_warp; cvt.u64.u32 %rd13, %r8; shl.b64 %rd13, %rd13, 2; add.u64 %rd12, %rd12, %rd13;
    @%p2 st.shared.f32 [%rd12], %f4;
    bar.sync 0;
    ld.shared.f32 %f4, [s_warp];
    ld.shared.f32 %f5, [s_warp + 4];
    ld.shared.f32 %f6, [s_warp + 8];
    ld.shared.f32 %f7, [s_warp + 12];
    add.rn.f32 %f4, %f4, %f5;
    add.rn.f32 %f6, %f6, %f7;
    add.rn.f32 %f4, %f4, %f6;
    mul.rn.f32 %f4, %f4, 0f3C000000;
    add.rn.f32 %f4, %f4, %f14;
    rsqrt.approx.f32 %f4, %f4;

    cvt.u64.u32 %rd12, %r7; shl.b64 %rd12, %rd12, 1; add.u64 %rd12, %rd2, %rd12;
    ld.global.nc.u16 %r13, [%rd12]; shl.b32 %r13, %r13, 16; mov.b32 %f5, %r13;
    add.rn.f32 %f5, %f5, 1.0;
    mul.rn.f32 %f0, %f0, %f4;
    mul.rn.f32 %f0, %f0, %f5;
    cvt.rn.bf16.f32 %h0, %f0;
    cvt.f32.bf16 %f0, %h0;

    mov.u64 %rd14, s_vec; cvt.u64.u32 %rd15, %r7; shl.b64 %rd15, %rd15, 2; add.u64 %rd14, %rd14, %rd15;
    st.shared.f32 [%rd14], %f0;
    bar.sync 0;

    setp.ge.u32 %p3, %r7, 32;
    @%p3 bra L_PKP_ROPE_DONE;
    shl.b32 %r14, %r10, 5; add.u32 %r14, %r14, %r7;
    cvt.u64.u32 %rd15, %r14; shl.b64 %rd15, %rd15, 2;
    add.u64 %rd16, %rd3, %rd15; ld.global.nc.f32 %f8, [%rd16];
    add.u64 %rd16, %rd4, %rd15; ld.global.nc.f32 %f9, [%rd16];
    ld.shared.f32 %f10, [%rd14];
    ld.shared.f32 %f11, [%rd14 + 128];
    mul.rn.f32 %f12, %f10, %f8; neg.f32 %f13, %f11; fma.rn.f32 %f12, %f13, %f9, %f12;
    mul.rn.f32 %f13, %f11, %f8; fma.rn.f32 %f13, %f10, %f9, %f13;
    st.shared.f32 [%rd14],       %f12;
    st.shared.f32 [%rd14 + 128], %f13;

L_PKP_ROPE_DONE:
    bar.sync 0;
    ld.shared.f32 %f0, [%rd14];
    cvt.rn.bf16.f32 %h2, %f0;

    // Paged destination: page = b / 16, off_in_page = b % 16 (16 QSA blocks per 64-tok KV page!)
    shr.u32 %r15, %r6, 4;          // logical page
    and.b32 %r12, %r6, 15;         // block in page (0..15)
    mul.lo.u32 %r11, %r20, %r16; add.u32 %r11, %r11, %r15;
    cvt.u64.u32 %rd16, %r11; shl.b64 %rd16, %rd16, 2; add.u64 %rd16, %rd6, %rd16;
    ld.global.nc.u32 %r13, [%rd16]; // phys_page
    // byte_off = (phys_page * 16 + off_in_page) * 128 * 2 + d * 2 = (phys_page << 12) + (off_in_page << 8) + (d << 1)
    cvt.u64.u32 %rd17, %r13; shl.b64 %rd17, %rd17, 12;
    cvt.u64.u32 %rd16, %r12; shl.b64 %rd16, %rd16, 8; add.u64 %rd17, %rd17, %rd16;
    cvt.u64.u32 %rd16, %r7;  shl.b64 %rd16, %rd16, 1; add.u64 %rd17, %rd17, %rd16;
    add.u64 %rd17, %rd5, %rd17;
    st.global.b16 [%rd17], %h2;
L_PKP_EX:
    ret;
}

// ============================================================================
// 5. q4_qsa_update_tail_paged_f32
//    Grid: (1, B_or_1, 1), Block: (128, 1, 1)
// ============================================================================
.visible .entry q4_qsa_update_tail_paged_f32(
    .param .u64 p_qk_proj,
    .param .u64 p_raw_k_tail_base,
    .param .u64 p_slot_ids,
    .param .u64 p_pos_arr,
    .param .u32 p_m,
    .param .u32 p_is_batched
)
{
    .reg .pred %p<3>;
    .reg .u32 %r<14>;
    .reg .u64 %rd<8>;
    .reg .f32 %f<2>;

    ld.param.u64 %rd0, [p_qk_proj];
    ld.param.u64 %rd1, [p_raw_k_tail_base];
    ld.param.u64 %rd2, [p_slot_ids];
    ld.param.u64 %rd3, [p_pos_arr];
    ld.param.u32 %r0,  [p_m];
    ld.param.u32 %r9,  [p_is_batched];

    mov.u32 %r10, %ctaid.y;        // bi
    setp.ne.u32 %p1, %r9, 0;
    selp.u32 %r11, %r10, 0, %p1;
    cvt.u64.u32 %rd4, %r11; shl.b64 %rd4, %rd4, 2;
    add.u64 %rd5, %rd2, %rd4; ld.global.nc.u32 %r12, [%rd5]; // sid
    add.u64 %rd5, %rd3, %rd4; ld.global.nc.u32 %r1,  [%rd5]; // p_start
    selp.u32 %r13, 1, %r0, %p1;
    add.u32 %r2, %r1, %r13;        // p_end

    cvt.u64.u32 %rd6, %r12; shl.b64 %rd6, %rd6, 11; add.u64 %rd1, %rd1, %rd6;
    mul.lo.u32 %r11, %r10, 640;
    cvt.u64.u32 %rd6, %r11; shl.b64 %rd6, %rd6, 2;
    @%p1 add.u64 %rd0, %rd0, %rd6;

    and.b32 %r3, %r2, 0xFFFFFFFC;
    max.u32 %r4, %r1, %r3;
    mov.u32 %r5, %tid.x;
    mov.u32 %r6, %r4;
L_UTP_LOOP:
    setp.ge.u32 %p0, %r6, %r2;
    @%p0 bra L_UTP_EX;
    sub.u32 %r7, %r6, %r1;
    mul.lo.u32 %r7, %r7, 640; add.u32 %r7, %r7, 512; add.u32 %r7, %r7, %r5;
    cvt.u64.u32 %rd6, %r7; shl.b64 %rd6, %rd6, 2; add.u64 %rd6, %rd0, %rd6;
    ld.global.nc.f32 %f0, [%rd6];
    sub.u32 %r8, %r6, %r3;
    shl.b32 %r8, %r8, 7; add.u32 %r8, %r8, %r5;
    cvt.u64.u32 %rd7, %r8; shl.b64 %rd7, %rd7, 2; add.u64 %rd7, %rd1, %rd7;
    st.global.f32 [%rd7], %f0;
    add.u32 %r6, %r6, 1;
    bra L_UTP_LOOP;
L_UTP_EX:
    ret;
}

// ============================================================================
// 6. q4_qsa_scores_f32
//    Computes QSA relevance scores for a tile of `tile_m` queries starting at `row_off`:
//      scores[m, j] = (sum_{h=0..3} max(0, dot(q[row_off+m, h], k_comp[j]))) / sqrt(128)
//    Supports BOTH contiguous single-seq (p_block_tables == 0) AND paged KV (p_block_tables != 0).
//    Grid: ((score_stride + 3) / 4, tile_m, 1), Block: (128, 1, 1) (4 warps/CTA = 1 warp/(j, m)).
// ============================================================================
.visible .entry q4_qsa_scores_f32(
    .param .u64 p_q,
    .param .u64 p_k_comp_bf16,
    .param .u64 p_block_tables,
    .param .u64 p_slot_ids,
    .param .u64 p_pos_arr,
    .param .u64 p_scores,
    .param .u32 p_row_off,
    .param .u32 p_score_stride,
    .param .u32 p_max_blocks,
    .param .u32 p_is_batched,
    .param .u32 p_topk
)
{
    .reg .pred %p<6>;
    .reg .b16 %h<4>;
    .reg .u32 %r<22>;
    .reg .u64 %rd<14>;
    .reg .f32 %k<4>;
    .reg .f32 %q<4>;
    .reg .f32 %f<6>;

    ld.param.u64 %rd0, [p_q];
    ld.param.u64 %rd1, [p_k_comp_bf16];
    ld.param.u64 %rd2, [p_block_tables];
    ld.param.u64 %rd3, [p_slot_ids];
    ld.param.u64 %rd4, [p_pos_arr];
    ld.param.u64 %rd5, [p_scores];
    ld.param.u32 %r0,  [p_row_off];
    ld.param.u32 %r1,  [p_score_stride];
    ld.param.u32 %r2,  [p_max_blocks];
    ld.param.u32 %r3,  [p_is_batched];
    ld.param.u32 %r21, [p_topk];

    mov.u32 %r4, %tid.x;
    shr.u32 %r5, %r4, 5;           // warp 0..3
    and.b32 %r6, %r4, 31;          // lane 0..31
    mov.u32 %r7, %ctaid.x; shl.b32 %r7, %r7, 2; add.u32 %r7, %r7, %r5; // j
    setp.ge.u32 %p0, %r7, %r1;
    @%p0 bra L_QS_EX;

    mov.u32 %r8, %ctaid.y;         // local m in 0..tile_m-1
    add.u32 %r9, %r0, %r8;         // global row = row_off + m

    setp.ne.u32 %p1, %r3, 0;
    selp.u32 %r10, %r9, 0, %p1;
    cvt.u64.u32 %rd6, %r10; shl.b64 %rd6, %rd6, 2;
    add.u64 %rd7, %rd4, %rd6; ld.global.nc.u32 %r11, [%rd7]; // base_pos
    @!%p1 add.u32 %r11, %r11, %r9; // cur_pos
    add.u32 %r12, %r11, 1;
    shr.u32 %r12, %r12, 2;         // vis_blocks = (cur_pos + 1) / 4
    // If vis_blocks <= topk (e.g. <= 512), dense path needs no scores; exit immediately!
    setp.le.u32 %p2, %r12, %r21;
    @%p2 bra L_QS_EX;
    setp.ge.u32 %p3, %r7, %r12;
    @%p3 bra L_QS_EX;

    // Resolve k_comp pointer for block j, elements lane*4 .. lane*4+3 (4 BF16 = 8 bytes)
    setp.ne.u64 %p4, %rd2, 0;
    @%p4 bra L_QS_PAGED_K;
    shl.b32 %r13, %r7, 7;          // j * 128
    shl.b32 %r14, %r6, 2;          // lane * 4
    add.u32 %r13, %r13, %r14;
    cvt.u64.u32 %rd8, %r13; shl.b64 %rd8, %rd8, 1; add.u64 %rd8, %rd1, %rd8;
    bra L_QS_LOAD_K;

L_QS_PAGED_K:
    add.u64 %rd7, %rd3, %rd6; ld.global.nc.u32 %r15, [%rd7]; // sid
    shr.u32 %r16, %r7, 4;          // logical page = j / 16
    and.b32 %r17, %r7, 15;         // blk in page = j % 16
    mul.lo.u32 %r18, %r15, %r2; add.u32 %r18, %r18, %r16;
    cvt.u64.u32 %rd9, %r18; shl.b64 %rd9, %rd9, 2; add.u64 %rd9, %rd2, %rd9;
    ld.global.nc.u32 %r19, [%rd9]; // phys_page
    cvt.u64.u32 %rd8, %r19; shl.b64 %rd8, %rd8, 12; // phys_page * 4096
    cvt.u64.u32 %rd9, %r17; shl.b64 %rd9, %rd9, 8;  add.u64 %rd8, %rd8, %rd9;
    shl.b32 %r14, %r6, 3;          // lane * 4 * 2 bytes
    cvt.u64.u32 %rd9, %r14; add.u64 %rd8, %rd8, %rd9;
    add.u64 %rd8, %rd1, %rd8;

L_QS_LOAD_K:
    ld.global.nc.v4.b16 {%h0, %h1, %h2, %h3}, [%rd8];
    cvt.f32.bf16 %k0, %h0;
    cvt.f32.bf16 %k1, %h1;
    cvt.f32.bf16 %k2, %h2;
    cvt.f32.bf16 %k3, %h3;

    // Q base: p_q + (global_row * 512 + lane * 4) * 4
    shl.b32 %r13, %r9, 9;
    shl.b32 %r14, %r6, 2;
    add.u32 %r13, %r13, %r14;
    cvt.u64.u32 %rd10, %r13; shl.b64 %rd10, %rd10, 2; add.u64 %rd10, %rd0, %rd10;

    mov.f32 %f0, 0.0;
    mov.u32 %r20, 0;
L_QS_HLOOP:
    setp.ge.u32 %p5, %r20, 4;
    @%p5 bra L_QS_DONE;

    ld.global.nc.v4.f32 {%q0, %q1, %q2, %q3}, [%rd10];
    mul.rn.f32 %f1, %q0, %k0;
    fma.rn.f32 %f1, %q1, %k1, %f1;
    fma.rn.f32 %f1, %q2, %k2, %f1;
    fma.rn.f32 %f1, %q3, %k3, %f1;

    shfl.sync.bfly.b32 %f2, %f1, 16, 0x1f, 0xffffffff; add.rn.f32 %f1, %f1, %f2;
    shfl.sync.bfly.b32 %f2, %f1,  8, 0x1f, 0xffffffff; add.rn.f32 %f1, %f1, %f2;
    shfl.sync.bfly.b32 %f2, %f1,  4, 0x1f, 0xffffffff; add.rn.f32 %f1, %f1, %f2;
    shfl.sync.bfly.b32 %f2, %f1,  2, 0x1f, 0xffffffff; add.rn.f32 %f1, %f1, %f2;
    shfl.sync.bfly.b32 %f2, %f1,  1, 0x1f, 0xffffffff; add.rn.f32 %f1, %f1, %f2;

    max.f32 %f1, %f1, 0.0;
    add.rn.f32 %f0, %f0, %f1;

    add.u64 %rd10, %rd10, 512;     // +128 F32
    add.u32 %r20, %r20, 1;
    bra L_QS_HLOOP;

L_QS_DONE:
    // Multiply by 1 / sqrt(128) = 0.08838834764831845 (0f3DB504F3)
    mul.rn.f32 %f0, %f0, 0f3DB504F3;
    setp.eq.u32 %p5, %r6, 0;
    @!%p5 bra L_QS_EX;
    mul.lo.u32 %r13, %r8, %r1; add.u32 %r13, %r13, %r7;
    cvt.u64.u32 %rd11, %r13; shl.b64 %rd11, %rd11, 2; add.u64 %rd11, %rd5, %rd11;
    st.global.f32 [%rd11], %f0;
L_QS_EX:
    ret;
}

// ============================================================================
// 7. q4_qsa_topk_radix_f32
//    Deterministic exact Top-K selection emitting ascending block indices
//    with lower-index tie-breaking via 4-pass 256-bin SMEM histogram radix
//    select (5 global scans vs 34 in bit-by-bit search).
//    Grid: (tile_m, 1, 1), Block: (256, 1, 1). SMEM: ~1.1 KiB.
// ============================================================================
.visible .entry q4_qsa_topk_radix_f32(
    .param .u64 p_scores,
    .param .u64 p_out_idx,
    .param .u64 p_pos_arr,
    .param .u32 p_row_off,
    .param .u32 p_score_stride,
    .param .u32 p_topk,
    .param .u32 p_is_batched
)
{
    .shared .align 16 .u32 s_hist[256];
    .shared .align 16 .u32 s_w0[8];
    .shared .align 16 .u32 s_w1[8];
    .shared .align 16 .u32 s_thresh[2];
    .reg .pred %p<8>;
    .reg .u32 %r<45>;
    .reg .s32 %rs<2>;
    .reg .u64 %rd<12>;

    ld.param.u64 %rd0, [p_scores];
    ld.param.u64 %rd1, [p_out_idx];
    ld.param.u64 %rd8, [p_pos_arr];
    ld.param.u32 %r0,  [p_row_off];
    ld.param.u32 %r1,  [p_score_stride];
    ld.param.u32 %r3,  [p_topk];
    ld.param.u32 %r4,  [p_is_batched];

    mov.u32 %r5, %ctaid.x;         // local m
    add.u32 %r36, %r0, %r5;        // global row = row_off + m
    mov.u32 %r6, %tid.x;           // 0..255
    shr.u32 %r7, %r6, 5;           // warp 0..7
    and.b32 %r8, %r6, 31;          // lane 0..31

    setp.ne.u32 %p0, %r4, 0;
    selp.u32 %r37, %r36, 0, %p0;
    cvt.u64.u32 %rd2, %r37; shl.b64 %rd2, %rd2, 2; add.u64 %rd2, %rd8, %rd2;
    ld.global.u32 %r9, [%rd2];
    @!%p0 add.u32 %r9, %r9, %r36;  // cur_pos
    add.u32 %r9, %r9, 1;
    shr.u32 %r9, %r9, 2;           // vis_blocks = (cur_pos + 1) / 4
    min.u32 %r9, %r9, %r1;         // clamp to score_stride

    // If vis_blocks <= topk, attention runs dense without indirection -> done
    setp.le.u32 %p0, %r9, %r3;
    @%p0 bra L_QTK_EX;
    mov.u32 %r10, %r3;             // kk = topk

    mul.lo.u32 %r11, %r5, %r1;
    cvt.u64.u32 %rd2, %r11; shl.b64 %rd2, %rd2, 2; add.u64 %rd2, %rd0, %rd2; // row_scores
    mul.lo.u32 %r11, %r5, %r3;
    cvt.u64.u32 %rd3, %r11; shl.b64 %rd3, %rd3, 2; add.u64 %rd3, %rd1, %rd3; // row_out

    mov.u64 %rd4, s_w0; cvt.u64.u32 %rd5, %r7; shl.b64 %rd5, %rd5, 2; add.u64 %rd5, %rd4, %rd5;
    mov.u64 %rd6, s_w1; cvt.u64.u32 %rd7, %r7; shl.b64 %rd7, %rd7, 2; add.u64 %rd7, %rd6, %rd7;
    mov.u64 %rd9, s_hist; cvt.u64.u32 %rd10, %r6; shl.b64 %rd10, %rd10, 2; add.u64 %rd10, %rd9, %rd10;
    mov.u64 %rd11, s_thresh;

    // 1. 4-pass 256-bin histogram radix select (bits 31..24, 23..16, 15..8, 7..0)
    //    Yields exact threshold key %r12 and exact eq_allow %r22 = kk - count(key > %r12).
    mov.u32 %r12, 0;               // prefix
    mov.u32 %r39, 0;               // mask of resolved high bits
    mov.u32 %r22, %r10;            // k_rem = kk
    mov.u32 %r38, 24;              // shift = 24, 16, 8, 0
    mov.u32 %r40, 0;               // zero constant
L_QTK_RADIX:
    st.shared.u32 [%rd10], %r40;
    bar.sync 0;

    mov.u32 %r16, %r6;
L_QTK_RS_SCAN:
    setp.ge.u32 %p1, %r16, %r9;
    @%p1 bra L_QTK_RS_HIST_DONE;
    cvt.u64.u32 %rd0, %r16; shl.b64 %rd0, %rd0, 2; add.u64 %rd0, %rd2, %rd0;
    ld.global.u32 %r17, [%rd0];
    mov.b32 %rs0, %r17; shr.s32 %rs1, %rs0, 31; mov.b32 %r18, %rs1;
    or.b32 %r18, %r18, 0x80000000; xor.b32 %r17, %r17, %r18;
    setp.gt.u32 %p2, %r17, 0x007FFFFF;
    and.b32 %r41, %r17, %r39;
    setp.eq.u32 %p3, %r41, %r12;
    and.pred %p2, %p2, %p3;
    @!%p2 bra L_QTK_RS_NEXT;
    shr.u32 %r42, %r17, %r38;
    and.b32 %r42, %r42, 255;
    cvt.u64.u32 %rd0, %r42; shl.b64 %rd0, %rd0, 2; add.u64 %rd0, %rd9, %rd0;
    atom.shared.add.u32 %r43, [%rd0], 1;
L_QTK_RS_NEXT:
    add.u32 %r16, %r16, 256;
    bra L_QTK_RS_SCAN;

L_QTK_RS_HIST_DONE:
    bar.sync 0;

    // Descending inclusive scan of s_hist[255 - tid]
    sub.u32 %r41, 255, %r6;        // bin = 255 - tid
    cvt.u64.u32 %rd0, %r41; shl.b64 %rd0, %rd0, 2; add.u64 %rd0, %rd9, %rd0;
    ld.shared.u32 %r15, [%rd0];    // c = s_hist[bin]
    mov.u32 %r42, %r15;            // orig c
    shfl.sync.up.b32 %r19, %r15,  1, 0, 0xffffffff; setp.ge.u32 %p2, %r8,  1; @%p2 add.u32 %r15, %r15, %r19;
    shfl.sync.up.b32 %r19, %r15,  2, 0, 0xffffffff; setp.ge.u32 %p2, %r8,  2; @%p2 add.u32 %r15, %r15, %r19;
    shfl.sync.up.b32 %r19, %r15,  4, 0, 0xffffffff; setp.ge.u32 %p2, %r8,  4; @%p2 add.u32 %r15, %r15, %r19;
    shfl.sync.up.b32 %r19, %r15,  8, 0, 0xffffffff; setp.ge.u32 %p2, %r8,  8; @%p2 add.u32 %r15, %r15, %r19;
    shfl.sync.up.b32 %r19, %r15, 16, 0, 0xffffffff; setp.ge.u32 %p2, %r8, 16; @%p2 add.u32 %r15, %r15, %r19;
    setp.eq.u32 %p2, %r8, 31;
    @%p2 st.shared.u32 [%rd5], %r15;
    setp.eq.u32 %p3, %r6, 0;
    @%p3 st.shared.u32 [%rd11 + 0], %r40;
    @%p3 st.shared.u32 [%rd11 + 4], %r40;
    bar.sync 0;

    mov.u32 %r20, 0;
    mov.u32 %r31, 0;
L_QTK_WP:
    setp.ge.u32 %p2, %r31, %r7;
    @%p2 bra L_QTK_WP_DONE;
    cvt.u64.u32 %rd0, %r31; shl.b64 %rd0, %rd0, 2; add.u64 %rd0, %rd4, %rd0;
    ld.shared.u32 %r32, [%rd0];
    add.u32 %r20, %r20, %r32;
    add.u32 %r31, %r31, 1;
    bra L_QTK_WP;
L_QTK_WP_DONE:
    add.u32 %r15, %r15, %r20;      // incl[tid]
    sub.u32 %r20, %r15, %r42;      // excl[tid]
    setp.lt.u32 %p2, %r20, %r22;   // excl < k_rem
    setp.ge.u32 %p3, %r15, %r22;   // incl >= k_rem
    and.pred %p2, %p2, %p3;
    @%p2 sub.u32 %r43, %r22, %r20;
    @%p2 st.shared.u32 [%rd11 + 0], %r41;
    @%p2 st.shared.u32 [%rd11 + 4], %r43;
    bar.sync 0;

    ld.shared.u32 %r41, [%rd11 + 0];
    ld.shared.u32 %r22, [%rd11 + 4];
    shl.b32 %r41, %r41, %r38;
    or.b32 %r12, %r12, %r41;
    mov.u32 %r43, 0xFF;
    shl.b32 %r43, %r43, %r38;
    or.b32 %r39, %r39, %r43;
    bar.sync 0;

    setp.eq.u32 %p2, %r38, 0;
    @%p2 bra L_QTK_EMIT_INIT;
    sub.u32 %r38, %r38, 8;
    bra L_QTK_RADIX;

L_QTK_EMIT_INIT:
    // 2. Chunked 256-element warp-ballot scan emitting ascending indices
    mov.u32 %r23, %lanemask_lt;
    mov.u32 %r24, 0;               // emitted_so_far
    mov.u32 %r25, 0;               // eq_taken_so_far
    mov.u32 %r26, 0;               // base
L_QTK_EMIT:
    setp.ge.u32 %p1, %r26, %r9;
    @%p1 bra L_QTK_EX;

    add.u32 %r16, %r26, %r6;
    setp.lt.u32 %p2, %r16, %r9;
    mov.u32 %r17, 0;
    @%p2 cvt.u64.u32 %rd0, %r16;
    @%p2 shl.b64 %rd0, %rd0, 2;
    @%p2 add.u64 %rd0, %rd2, %rd0;
    @%p2 ld.global.u32 %r17, [%rd0];
    mov.b32 %rs0, %r17; shr.s32 %rs1, %rs0, 31; mov.b32 %r18, %rs1;
    or.b32 %r18, %r18, 0x80000000; xor.b32 %r17, %r17, %r18;

    setp.gt.u32 %p3, %r17, 0x007FFFFF;
    and.pred %p2, %p2, %p3;
    setp.gt.u32 %p4, %r17, %r12;
    and.pred %p4, %p4, %p2;
    setp.eq.u32 %p5, %r17, %r12;
    and.pred %p5, %p5, %p2;

    vote.sync.ballot.b32 %r27, %p5, 0xffffffff;
    popc.b32 %r28, %r27;
    setp.eq.u32 %p1, %r8, 0;
    @%p1 st.shared.u32 [%rd7], %r28;
    bar.sync 0;

    mov.u32 %r29, 0; mov.u32 %r30, 0; mov.u32 %r31, 0;
L_QTK_W1:
    setp.ge.u32 %p1, %r31, 8; @%p1 bra L_QTK_W1_DONE;
    cvt.u64.u32 %rd0, %r31; shl.b64 %rd0, %rd0, 2; add.u64 %rd0, %rd6, %rd0;
    ld.shared.u32 %r32, [%rd0];
    setp.lt.u32 %p3, %r31, %r7;
    @%p3 add.u32 %r29, %r29, %r32;
    add.u32 %r30, %r30, %r32;
    add.u32 %r31, %r31, 1;
    bra L_QTK_W1;
L_QTK_W1_DONE:
    and.b32 %r32, %r27, %r23; popc.b32 %r32, %r32;
    add.u32 %r33, %r25, %r29; add.u32 %r33, %r33, %r32;
    setp.lt.u32 %p6, %r33, %r22;
    and.pred %p6, %p5, %p6;
    or.pred %p7, %p4, %p6;

    vote.sync.ballot.b32 %r27, %p7, 0xffffffff;
    popc.b32 %r28, %r27;
    setp.eq.u32 %p1, %r8, 0;
    @%p1 st.shared.u32 [%rd5], %r28;
    bar.sync 0;

    mov.u32 %r29, 0; mov.u32 %r34, 0; mov.u32 %r31, 0;
L_QTK_W0:
    setp.ge.u32 %p1, %r31, 8; @%p1 bra L_QTK_W0_DONE;
    cvt.u64.u32 %rd0, %r31; shl.b64 %rd0, %rd0, 2; add.u64 %rd0, %rd4, %rd0;
    ld.shared.u32 %r32, [%rd0];
    setp.lt.u32 %p3, %r31, %r7;
    @%p3 add.u32 %r29, %r29, %r32;
    add.u32 %r34, %r34, %r32;
    add.u32 %r31, %r31, 1;
    bra L_QTK_W0;
L_QTK_W0_DONE:
    and.b32 %r32, %r27, %r23; popc.b32 %r32, %r32;
    add.u32 %r35, %r24, %r29; add.u32 %r35, %r35, %r32;
    setp.lt.u32 %p6, %r35, %r10;
    and.pred %p7, %p7, %p6;
    @%p7 cvt.u64.u32 %rd0, %r35;
    @%p7 shl.b64 %rd0, %rd0, 2;
    @%p7 add.u64 %rd0, %rd3, %rd0;
    @%p7 st.global.u32 [%rd0], %r16;

    add.u32 %r24, %r24, %r34;
    add.u32 %r25, %r25, %r30;
    bar.sync 0;
    setp.ge.u32 %p1, %r24, %r10;
    @%p1 bra L_QTK_EX;
    add.u32 %r26, %r26, 256;
    bra L_QTK_EMIT;

L_QTK_EX:
    ret;
}

// ============================================================================
// 8. q4_qsa_gqa_single_f32
//    Sparse online-softmax GQA for single-seq tile [row_off .. row_off + tile_m).
//    Attends to top-512 selected 4-token blocks (or all blocks if vis_blocks <= 512)
//    plus the 0..3 causal tail tokens, then multiplies by sigmoid(gate).
//    Grid: (16, tile_m, 1), Block: (128, 1, 1)
// ============================================================================
.visible .entry q4_qsa_gqa_single_f32(
    .param .u64 p_q,
    .param .u64 p_gate,
    .param .u64 p_k_cache_bf16,
    .param .u64 p_v_cache_bf16,
    .param .u64 p_topk_idx,
    .param .u64 p_out,
    .param .u64 p_pos_ptr,
    .param .u32 p_row_off,
    .param .u32 p_topk
)
{
    .shared .align 4 .f32 s_warp[4];
    .reg .pred %p<5>;
    .reg .u32 %r<22>;
    .reg .u64 %rd<16>;
    .reg .f32 %f<20>;

    ld.param.u64 %rd0, [p_q];
    ld.param.u64 %rd1, [p_gate];
    ld.param.u64 %rd2, [p_k_cache_bf16];
    ld.param.u64 %rd3, [p_v_cache_bf16];
    ld.param.u64 %rd13, [p_topk_idx];
    ld.param.u64 %rd4, [p_out];
    ld.param.u64 %rd12, [p_pos_ptr];
    ld.param.u32 %r14, [p_row_off];
    ld.param.u32 %r15, [p_topk];

    ld.global.nc.u32 %r0, [%rd12]; // base_pos
    mov.u32 %r1, %ctaid.x;         // q_h 0..15
    shr.u32 %r2, %r1, 3;           // kv_h 0..1
    mov.u32 %r16, %ctaid.y;        // local m
    add.u32 %r3, %r14, %r16;       // global row = row_off + m
    mov.u32 %r4, %tid.x;           // 0..127
    shr.u32 %r5, %r4, 5;           // warp 0..3
    and.b32 %r6, %r4, 31;          // lane 0..31

    add.u32 %r7, %r0, %r3;         // cur_pos
    add.u32 %r7, %r7, 1;           // seq_len = cur_pos + 1
    shr.u32 %r17, %r7, 2;          // vis_blocks = seq_len / 4
    min.u32 %r18, %r17, %r15;      // n_sel = min(vis_blocks, topk)
    setp.gt.u32 %p4, %r17, %r15;   // is_sparse = vis_blocks > topk

    // Load scaled Q[global_row, q_h, tid & tid+128]
    shl.b32 %r8, %r3, 12; shl.b32 %r9, %r1, 8; add.u32 %r8, %r8, %r9;
    cvt.u64.u32 %rd5, %r8; shl.b64 %rd5, %rd5, 2;
    cvt.u64.u32 %rd6, %r4; shl.b64 %rd6, %rd6, 2;
    add.u64 %rd7, %rd0, %rd5; add.u64 %rd7, %rd7, %rd6;
    ld.global.nc.f32 %f0, [%rd7];        mul.rn.f32 %f0, %f0, 0f3D800000;
    ld.global.nc.f32 %f1, [%rd7 + 512];  mul.rn.f32 %f1, %f1, 0f3D800000;

    mov.f32 %f2, 0fFF7FFFFF;       // m_max
    mov.f32 %f3, 0.0;              // l_sum
    mov.f32 %f4, 0.0;              // o0
    mov.f32 %f5, 0.0;              // o1

    // Base KV offset for kv_h, tid
    shl.b32 %r10, %r2, 8; add.u32 %r10, %r10, %r4;
    cvt.u64.u32 %rd8, %r10; shl.b64 %rd8, %rd8, 1;
    add.u64 %rd9,  %rd2, %rd8;     // k_base
    add.u64 %rd10, %rd3, %rd8;     // v_base

    // topk row ptr = p_topk_idx + local_m * topk * 4
    mul.lo.u32 %r19, %r16, %r15;
    cvt.u64.u32 %rd14, %r19; shl.b64 %rd14, %rd14, 2; add.u64 %rd14, %rd13, %rd14;

    // 1. Selected complete 4-token blocks
    mov.u32 %r11, 0;               // bi = 0..n_sel-1
L_QSG_BLK:
    setp.ge.u32 %p0, %r11, %r18;
    @%p0 bra L_QSG_TAIL_INIT;
    mov.u32 %r20, %r11;
    @%p4 cvt.u64.u32 %rd15, %r11;
    @%p4 shl.b64 %rd15, %rd15, 2;
    @%p4 add.u64 %rd15, %rd14, %rd15;
    @%p4 ld.global.nc.u32 %r20, [%rd15]; // blk_id

    // Byte offset of token 4*blk_id = (blk_id * 4) * 1024 = blk_id << 12
    cvt.u64.u32 %rd15, %r20; shl.b64 %rd15, %rd15, 12;
    add.u64 %rd11, %rd9,  %rd15;   // cur k_ptr
    add.u64 %rd12, %rd10, %rd15;   // cur v_ptr

    mov.u32 %r21, 0;
L_QSG_IN4:
    setp.ge.u32 %p2, %r21, 4;
    @%p2 bra L_QSG_BLK_NEXT;
    ld.global.nc.u16 %r12, [%rd11];       shl.b32 %r12, %r12, 16; mov.b32 %f6, %r12;
    ld.global.nc.u16 %r13, [%rd11 + 256]; shl.b32 %r13, %r13, 16; mov.b32 %f7, %r13;
    mul.rn.f32 %f8, %f0, %f6; fma.rn.f32 %f8, %f1, %f7, %f8;

    shfl.sync.bfly.b32 %f9, %f8, 16, 0x1f, 0xffffffff; add.rn.f32 %f8, %f8, %f9;
    shfl.sync.bfly.b32 %f9, %f8,  8, 0x1f, 0xffffffff; add.rn.f32 %f8, %f8, %f9;
    shfl.sync.bfly.b32 %f9, %f8,  4, 0x1f, 0xffffffff; add.rn.f32 %f8, %f8, %f9;
    shfl.sync.bfly.b32 %f9, %f8,  2, 0x1f, 0xffffffff; add.rn.f32 %f8, %f8, %f9;
    shfl.sync.bfly.b32 %f9, %f8,  1, 0x1f, 0xffffffff; add.rn.f32 %f8, %f8, %f9;
    setp.eq.u32 %p1, %r6, 0;
    mov.u64 %rd7, s_warp; cvt.u64.u32 %rd15, %r5; shl.b64 %rd15, %rd15, 2; add.u64 %rd7, %rd7, %rd15;
    @%p1 st.shared.f32 [%rd7], %f8;
    bar.sync 0;
    ld.shared.f32 %f8, [s_warp]; ld.shared.f32 %f9, [s_warp + 4];
    ld.shared.f32 %f10, [s_warp + 8]; ld.shared.f32 %f11, [s_warp + 12];
    add.rn.f32 %f8, %f8, %f9; add.rn.f32 %f10, %f10, %f11; add.rn.f32 %f8, %f8, %f10;

    max.f32 %f12, %f2, %f8;
    sub.rn.f32 %f13, %f2, %f12; mul.rn.f32 %f13, %f13, 0f3FB8AA3B; ex2.approx.f32 %f13, %f13;
    sub.rn.f32 %f14, %f8, %f12; mul.rn.f32 %f14, %f14, 0f3FB8AA3B; ex2.approx.f32 %f14, %f14;

    ld.global.nc.u16 %r12, [%rd12];       shl.b32 %r12, %r12, 16; mov.b32 %f15, %r12;
    ld.global.nc.u16 %r13, [%rd12 + 256]; shl.b32 %r13, %r13, 16; mov.b32 %f16, %r13;

    mul.rn.f32 %f4, %f4, %f13; fma.rn.f32 %f4, %f14, %f15, %f4;
    mul.rn.f32 %f5, %f5, %f13; fma.rn.f32 %f5, %f14, %f16, %f5;
    fma.rn.f32 %f3, %f3, %f13, %f14;
    mov.f32 %f2, %f12;

    add.u64 %rd11, %rd11, 1024;
    add.u64 %rd12, %rd12, 1024;
    add.u32 %r21, %r21, 1;
    bar.sync 0;
    bra L_QSG_IN4;

L_QSG_BLK_NEXT:
    add.u32 %r11, %r11, 1;
    bra L_QSG_BLK;

    // 2. Causal tail tokens: [vis_blocks * 4 .. seq_len)
L_QSG_TAIL_INIT:
    shl.b32 %r11, %r17, 2;         // tail_start = vis_blocks * 4
    cvt.u64.u32 %rd15, %r11; shl.b64 %rd15, %rd15, 10;
    add.u64 %rd11, %rd9,  %rd15;
    add.u64 %rd12, %rd10, %rd15;
L_QSG_TAIL:
    setp.ge.u32 %p0, %r11, %r7;
    @%p0 bra L_QSG_DONE;
    ld.global.nc.u16 %r12, [%rd11];       shl.b32 %r12, %r12, 16; mov.b32 %f6, %r12;
    ld.global.nc.u16 %r13, [%rd11 + 256]; shl.b32 %r13, %r13, 16; mov.b32 %f7, %r13;
    mul.rn.f32 %f8, %f0, %f6; fma.rn.f32 %f8, %f1, %f7, %f8;

    shfl.sync.bfly.b32 %f9, %f8, 16, 0x1f, 0xffffffff; add.rn.f32 %f8, %f8, %f9;
    shfl.sync.bfly.b32 %f9, %f8,  8, 0x1f, 0xffffffff; add.rn.f32 %f8, %f8, %f9;
    shfl.sync.bfly.b32 %f9, %f8,  4, 0x1f, 0xffffffff; add.rn.f32 %f8, %f8, %f9;
    shfl.sync.bfly.b32 %f9, %f8,  2, 0x1f, 0xffffffff; add.rn.f32 %f8, %f8, %f9;
    shfl.sync.bfly.b32 %f9, %f8,  1, 0x1f, 0xffffffff; add.rn.f32 %f8, %f8, %f9;
    setp.eq.u32 %p1, %r6, 0;
    mov.u64 %rd7, s_warp; cvt.u64.u32 %rd15, %r5; shl.b64 %rd15, %rd15, 2; add.u64 %rd7, %rd7, %rd15;
    @%p1 st.shared.f32 [%rd7], %f8;
    bar.sync 0;
    ld.shared.f32 %f8, [s_warp]; ld.shared.f32 %f9, [s_warp + 4];
    ld.shared.f32 %f10, [s_warp + 8]; ld.shared.f32 %f11, [s_warp + 12];
    add.rn.f32 %f8, %f8, %f9; add.rn.f32 %f10, %f10, %f11; add.rn.f32 %f8, %f8, %f10;

    max.f32 %f12, %f2, %f8;
    sub.rn.f32 %f13, %f2, %f12; mul.rn.f32 %f13, %f13, 0f3FB8AA3B; ex2.approx.f32 %f13, %f13;
    sub.rn.f32 %f14, %f8, %f12; mul.rn.f32 %f14, %f14, 0f3FB8AA3B; ex2.approx.f32 %f14, %f14;

    ld.global.nc.u16 %r12, [%rd12];       shl.b32 %r12, %r12, 16; mov.b32 %f15, %r12;
    ld.global.nc.u16 %r13, [%rd12 + 256]; shl.b32 %r13, %r13, 16; mov.b32 %f16, %r13;

    mul.rn.f32 %f4, %f4, %f13; fma.rn.f32 %f4, %f14, %f15, %f4;
    mul.rn.f32 %f5, %f5, %f13; fma.rn.f32 %f5, %f14, %f16, %f5;
    fma.rn.f32 %f3, %f3, %f13, %f14;
    mov.f32 %f2, %f12;

    add.u64 %rd11, %rd11, 1024;
    add.u64 %rd12, %rd12, 1024;
    add.u32 %r11, %r11, 1;
    bar.sync 0;
    bra L_QSG_TAIL;

L_QSG_DONE:
    rcp.approx.f32 %f3, %f3;
    mul.rn.f32 %f4, %f4, %f3;
    mul.rn.f32 %f5, %f5, %f3;

    add.u64 %rd7, %rd1, %rd5; add.u64 %rd7, %rd7, %rd6;
    ld.global.nc.f32 %f15, [%rd7];
    ld.global.nc.f32 %f16, [%rd7 + 512];
    mul.rn.f32 %f15, %f15, 0fBFB8AA3B; ex2.approx.f32 %f15, %f15; add.rn.f32 %f15, %f15, 1.0; rcp.approx.f32 %f15, %f15;
    mul.rn.f32 %f16, %f16, 0fBFB8AA3B; ex2.approx.f32 %f16, %f16; add.rn.f32 %f16, %f16, 1.0; rcp.approx.f32 %f16, %f16;
    mul.rn.f32 %f4, %f4, %f15;
    mul.rn.f32 %f5, %f5, %f16;

    add.u64 %rd7, %rd4, %rd5; add.u64 %rd7, %rd7, %rd6;
    st.global.f32 [%rd7],       %f4;
    st.global.f32 [%rd7 + 512], %f5;
    ret;
}

// ============================================================================
// 9. q4_qsa_gqa_paged_splitk_f32
//    Sparse deterministic Split-KV GQA over Paged KV pool [num_blocks, 64, 2, 256] BF16.
//    Compatible with q38_gqa_paged_reduce_f32 (pass p_out + row_off*4096*4 and p_gate + row_off*4096*4).
//    Grid: (16, tile_m, num_splits), Block: (128, 1, 1)
// ============================================================================
.visible .entry q4_qsa_gqa_paged_splitk_f32(
    .param .u64 p_q,
    .param .u64 p_k_pool,
    .param .u64 p_v_pool,
    .param .u64 p_block_tables,
    .param .u64 p_slot_ids,
    .param .u64 p_pos_arr,
    .param .u64 p_topk_idx,
    .param .u64 p_part_o,
    .param .u64 p_part_ml,
    .param .u32 p_row_off,
    .param .u32 p_max_blocks,
    .param .u32 p_num_splits,
    .param .u32 p_is_batched,
    .param .u32 p_topk
)
{
    .shared .align 4 .f32 s_warp[4];
    .reg .pred %p<6>;
    .reg .u32 %r<36>;
    .reg .u64 %rd<28>;
    .reg .f32 %f<20>;

    ld.param.u64 %rd0, [p_q];
    ld.param.u64 %rd1, [p_k_pool];
    ld.param.u64 %rd2, [p_v_pool];
    ld.param.u64 %rd3, [p_block_tables];
    ld.param.u64 %rd4, [p_slot_ids];
    ld.param.u64 %rd5, [p_pos_arr];
    ld.param.u64 %rd24, [p_topk_idx];
    ld.param.u64 %rd6, [p_part_o];
    ld.param.u64 %rd7, [p_part_ml];
    ld.param.u32 %r14, [p_row_off];
    ld.param.u32 %r15, [p_max_blocks];
    ld.param.u32 %r17, [p_num_splits];
    ld.param.u32 %r18, [p_is_batched];
    ld.param.u32 %r16, [p_topk];

    mov.u32 %r1,  %ctaid.x;        // q_h 0..15
    shr.u32 %r2,  %r1, 3;          // kv_h 0..1
    mov.u32 %r3,  %ctaid.y;        // local m in 0..tile_m-1
    add.u32 %r35, %r14, %r3;       // global row = row_off + m
    mov.u32 %r19, %ctaid.z;        // split_id 0..num_splits-1
    mov.u32 %r4,  %tid.x;          // 0..127
    shr.u32 %r5,  %r4, 5;          // warp 0..3
    and.b32 %r6,  %r4, 31;         // lane 0..31

    setp.ne.u32 %p0, %r18, 0;
    selp.u32 %r20, %r35, 0, %p0;
    cvt.u64.u32 %rd8, %r20; shl.b64 %rd8, %rd8, 2;
    add.u64 %rd9, %rd4, %rd8; ld.global.nc.u32 %r21, [%rd9]; // sid
    add.u64 %rd9, %rd5, %rd8; ld.global.nc.u32 %r7,  [%rd9]; // base_pos
    @!%p0 add.u32 %r7, %r7, %r35;
    add.u32 %r7, %r7, 1;           // seq_len = cur_pos + 1

    shr.u32 %r22, %r7, 2;          // vis_blocks = seq_len / 4
    min.u32 %r31, %r22, %r16;      // n_sel = min(vis_blocks, topk)
    setp.gt.u32 %p5, %r22, %r16;   // is_sparse

    // Partition [0 .. n_sel) deterministically across num_splits
    add.u32 %r23, %r31, %r17; sub.u32 %r23, %r23, 1; div.u32 %r23, %r23, %r17;
    mul.lo.u32 %r24, %r19, %r23;                  // s_start
    add.u32 %r25, %r24, %r23; min.u32 %r25, %r25, %r31; // s_end

    // slot_split_idx = (local_m * 16 + q_h) * num_splits + split_id
    shl.b32 %r26, %r3, 4; add.u32 %r26, %r26, %r1;
    mul.lo.u32 %r26, %r26, %r17; add.u32 %r26, %r26, %r19;

    mov.f32 %f2, 0fFF7FFFFF;
    mov.f32 %f3, 0.0; mov.f32 %f4, 0.0; mov.f32 %f5, 0.0;

    sub.u32 %r32, %r17, 1;
    setp.eq.u32 %p4, %r19, %r32;   // is_last_split (handles causal tail 0..3 tokens)
    setp.ge.u32 %p1, %r24, %r25;
    and.pred %p2, %p1, %p4;
    // Only skip entirely if s_start >= s_end AND !is_last_split
    @!%p1 bra L_QSP_WORK;
    @!%p4 bra L_QSP_STORE;

L_QSP_WORK:
    // Load scaled Q[global_row, q_h, tid & tid+128]
    shl.b32 %r8, %r35, 12; shl.b32 %r9, %r1, 8; add.u32 %r8, %r8, %r9;
    cvt.u64.u32 %rd10, %r8; shl.b64 %rd10, %rd10, 2;
    cvt.u64.u32 %rd11, %r4; shl.b64 %rd11, %rd11, 2;
    add.u64 %rd12, %rd0, %rd10; add.u64 %rd12, %rd12, %rd11;
    ld.global.nc.f32 %f0, [%rd12];        mul.rn.f32 %f0, %f0, 0f3D800000;
    ld.global.nc.f32 %f1, [%rd12 + 512];  mul.rn.f32 %f1, %f1, 0f3D800000;

    // KV pool base for kv_h, tid (nkv=2 -> page_bytes = 65536 = 1<<16, tok_bytes = 1024 = 1<<10)
    shl.b32 %r9, %r2, 8; add.u32 %r9, %r9, %r4;
    cvt.u64.u32 %rd16, %r9; shl.b64 %rd16, %rd16, 1;
    add.u64 %rd17, %rd1, %rd16;    // k_pool + head_tid
    add.u64 %rd18, %rd2, %rd16;    // v_pool + head_tid

    // block_tables[sid, 0]
    mul.lo.u32 %r27, %r21, %r15;
    cvt.u64.u32 %rd19, %r27; shl.b64 %rd19, %rd19, 2; add.u64 %rd19, %rd3, %rd19;

    // topk_idx[local_m, 0]
    mul.lo.u32 %r33, %r3, %r16;
    cvt.u64.u32 %rd25, %r33; shl.b64 %rd25, %rd25, 2; add.u64 %rd25, %rd24, %rd25;

    // 1. Selected 4-token blocks in [s_start .. s_end)
    mov.u32 %r28, %r24;
L_QSP_BLK:
    setp.ge.u32 %p1, %r28, %r25;
    @%p1 bra L_QSP_TAIL_CHK;
    mov.u32 %r29, %r28;
    @%p5 cvt.u64.u32 %rd20, %r28;
    @%p5 shl.b64 %rd20, %rd20, 2;
    @%p5 add.u64 %rd20, %rd25, %rd20;
    @%p5 ld.global.nc.u32 %r29, [%rd20]; // blk_id

    // page = blk_id / 16, sub_blk = blk_id % 16 -> tok_in_page = sub_blk * 4
    shr.u32 %r30, %r29, 4;
    and.b32 %r34, %r29, 15;
    cvt.u64.u32 %rd20, %r30; shl.b64 %rd20, %rd20, 2; add.u64 %rd20, %rd19, %rd20;
    ld.global.nc.u32 %r30, [%rd20]; // phys_page
    cvt.u64.u32 %rd21, %r30; shl.b64 %rd21, %rd21, 16; // phys_page * 65536
    cvt.u64.u32 %rd20, %r34; shl.b64 %rd20, %rd20, 12; // sub_blk * 4 * 1024
    add.u64 %rd21, %rd21, %rd20;
    add.u64 %rd22, %rd17, %rd21;
    add.u64 %rd23, %rd18, %rd21;

    mov.u32 %r11, 0;
L_QSP_IN4:
    setp.ge.u32 %p2, %r11, 4;
    @%p2 bra L_QSP_BLK_NEXT;
    ld.global.nc.u16 %r12, [%rd22];       shl.b32 %r12, %r12, 16; mov.b32 %f6, %r12;
    ld.global.nc.u16 %r13, [%rd22 + 256]; shl.b32 %r13, %r13, 16; mov.b32 %f7, %r13;
    mul.rn.f32 %f8, %f0, %f6; fma.rn.f32 %f8, %f1, %f7, %f8;

    shfl.sync.bfly.b32 %f9, %f8, 16, 0x1f, 0xffffffff; add.rn.f32 %f8, %f8, %f9;
    shfl.sync.bfly.b32 %f9, %f8,  8, 0x1f, 0xffffffff; add.rn.f32 %f8, %f8, %f9;
    shfl.sync.bfly.b32 %f9, %f8,  4, 0x1f, 0xffffffff; add.rn.f32 %f8, %f8, %f9;
    shfl.sync.bfly.b32 %f9, %f8,  2, 0x1f, 0xffffffff; add.rn.f32 %f8, %f8, %f9;
    shfl.sync.bfly.b32 %f9, %f8,  1, 0x1f, 0xffffffff; add.rn.f32 %f8, %f8, %f9;
    setp.eq.u32 %p3, %r6, 0;
    mov.u64 %rd11, s_warp; cvt.u64.u32 %rd12, %r5; shl.b64 %rd12, %rd12, 2; add.u64 %rd11, %rd11, %rd12;
    @%p3 st.shared.f32 [%rd11], %f8;
    bar.sync 0;
    ld.shared.f32 %f8, [s_warp]; ld.shared.f32 %f9, [s_warp + 4];
    ld.shared.f32 %f10, [s_warp + 8]; ld.shared.f32 %f11, [s_warp + 12];
    add.rn.f32 %f8, %f8, %f9; add.rn.f32 %f10, %f10, %f11; add.rn.f32 %f8, %f8, %f10;

    max.f32 %f12, %f2, %f8;
    sub.rn.f32 %f13, %f2, %f12; mul.rn.f32 %f13, %f13, 0f3FB8AA3B; ex2.approx.f32 %f13, %f13;
    sub.rn.f32 %f14, %f8, %f12; mul.rn.f32 %f14, %f14, 0f3FB8AA3B; ex2.approx.f32 %f14, %f14;

    ld.global.nc.u16 %r12, [%rd23];       shl.b32 %r12, %r12, 16; mov.b32 %f15, %r12;
    ld.global.nc.u16 %r13, [%rd23 + 256]; shl.b32 %r13, %r13, 16; mov.b32 %f16, %r13;

    mul.rn.f32 %f4, %f4, %f13; fma.rn.f32 %f4, %f14, %f15, %f4;
    mul.rn.f32 %f5, %f5, %f13; fma.rn.f32 %f5, %f14, %f16, %f5;
    fma.rn.f32 %f3, %f3, %f13, %f14;
    mov.f32 %f2, %f12;

    add.u64 %rd22, %rd22, 1024;
    add.u64 %rd23, %rd23, 1024;
    add.u32 %r11, %r11, 1;
    bar.sync 0;
    bra L_QSP_IN4;

L_QSP_BLK_NEXT:
    add.u32 %r28, %r28, 1;
    bra L_QSP_BLK;

    // 2. Causal tail tokens on last split: [vis_blocks * 4 .. seq_len)
L_QSP_TAIL_CHK:
    @!%p4 bra L_QSP_STORE;
    shl.b32 %r28, %r22, 2;         // tail_start = vis_blocks * 4
    setp.ge.u32 %p1, %r28, %r7;
    @%p1 bra L_QSP_STORE;
    // All 1..3 tail tokens lie in the same 64-token KV page (since tail_start is a multiple of 4)!
    shr.u32 %r30, %r28, 6;         // logical page = tail_start / 64
    and.b32 %r34, %r28, 63;        // tok_in_page = tail_start % 64
    cvt.u64.u32 %rd20, %r30; shl.b64 %rd20, %rd20, 2; add.u64 %rd20, %rd19, %rd20;
    ld.global.nc.u32 %r30, [%rd20];
    cvt.u64.u32 %rd21, %r30; shl.b64 %rd21, %rd21, 16;
    cvt.u64.u32 %rd20, %r34; shl.b64 %rd20, %rd20, 10;
    add.u64 %rd21, %rd21, %rd20;
    add.u64 %rd22, %rd17, %rd21;
    add.u64 %rd23, %rd18, %rd21;

L_QSP_TAIL:
    setp.ge.u32 %p1, %r28, %r7;
    @%p1 bra L_QSP_STORE;
    ld.global.nc.u16 %r12, [%rd22];       shl.b32 %r12, %r12, 16; mov.b32 %f6, %r12;
    ld.global.nc.u16 %r13, [%rd22 + 256]; shl.b32 %r13, %r13, 16; mov.b32 %f7, %r13;
    mul.rn.f32 %f8, %f0, %f6; fma.rn.f32 %f8, %f1, %f7, %f8;

    shfl.sync.bfly.b32 %f9, %f8, 16, 0x1f, 0xffffffff; add.rn.f32 %f8, %f8, %f9;
    shfl.sync.bfly.b32 %f9, %f8,  8, 0x1f, 0xffffffff; add.rn.f32 %f8, %f8, %f9;
    shfl.sync.bfly.b32 %f9, %f8,  4, 0x1f, 0xffffffff; add.rn.f32 %f8, %f8, %f9;
    shfl.sync.bfly.b32 %f9, %f8,  2, 0x1f, 0xffffffff; add.rn.f32 %f8, %f8, %f9;
    shfl.sync.bfly.b32 %f9, %f8,  1, 0x1f, 0xffffffff; add.rn.f32 %f8, %f8, %f9;
    setp.eq.u32 %p3, %r6, 0;
    mov.u64 %rd11, s_warp; cvt.u64.u32 %rd12, %r5; shl.b64 %rd12, %rd12, 2; add.u64 %rd11, %rd11, %rd12;
    @%p3 st.shared.f32 [%rd11], %f8;
    bar.sync 0;
    ld.shared.f32 %f8, [s_warp]; ld.shared.f32 %f9, [s_warp + 4];
    ld.shared.f32 %f10, [s_warp + 8]; ld.shared.f32 %f11, [s_warp + 12];
    add.rn.f32 %f8, %f8, %f9; add.rn.f32 %f10, %f10, %f11; add.rn.f32 %f8, %f8, %f10;

    max.f32 %f12, %f2, %f8;
    sub.rn.f32 %f13, %f2, %f12; mul.rn.f32 %f13, %f13, 0f3FB8AA3B; ex2.approx.f32 %f13, %f13;
    sub.rn.f32 %f14, %f8, %f12; mul.rn.f32 %f14, %f14, 0f3FB8AA3B; ex2.approx.f32 %f14, %f14;

    ld.global.nc.u16 %r12, [%rd23];       shl.b32 %r12, %r12, 16; mov.b32 %f15, %r12;
    ld.global.nc.u16 %r13, [%rd23 + 256]; shl.b32 %r13, %r13, 16; mov.b32 %f16, %r13;

    mul.rn.f32 %f4, %f4, %f13; fma.rn.f32 %f4, %f14, %f15, %f4;
    mul.rn.f32 %f5, %f5, %f13; fma.rn.f32 %f5, %f14, %f16, %f5;
    fma.rn.f32 %f3, %f3, %f13, %f14;
    mov.f32 %f2, %f12;

    add.u64 %rd22, %rd22, 1024;
    add.u64 %rd23, %rd23, 1024;
    add.u32 %r28, %r28, 1;
    bar.sync 0;
    bra L_QSP_TAIL;

L_QSP_STORE:
    cvt.u64.u32 %rd26, %r26;
    shl.b64 %rd27, %rd26, 10;
    cvt.u64.u32 %rd20, %r4; shl.b64 %rd20, %rd20, 2;
    add.u64 %rd27, %rd27, %rd20; add.u64 %rd27, %rd6, %rd27;
    st.global.f32 [%rd27],       %f4;
    st.global.f32 [%rd27 + 512], %f5;
    setp.eq.u32 %p4, %r4, 0;
    @!%p4 bra L_QSP_EXIT;
    shl.b64 %rd27, %rd26, 3; add.u64 %rd27, %rd7, %rd27;
    st.global.f32 [%rd27],     %f2;
    st.global.f32 [%rd27 + 4], %f3;
L_QSP_EXIT:
    ret;
}

// ============================================================================
// 10. q4_tc_qsa_sparse_gqa_bf16
//     S5 Tensor Core (mma.sync.aligned.m16n8k16 BF16, sm_80+) Sparse GQA.
//     1 CTA per (local_m in 0..tile_m-1, kv_h in 0..1), 4 warps = 128 threads.
//     Grid: (tile_m, 2, 1) so all queries for kv_h=0 share L2 before kv_h=1.
//     2-stage cp.async.cg double-buffered K/V with 528B padded row stride
//     (zero bank conflicts on s_k and s_v). 0-ULP invariant across tile_m.
//     SMEM: 35.0 KiB static (6 CTAs/SM on H200).
// ============================================================================
.visible .entry q4_tc_qsa_sparse_gqa_bf16(
    .param .u64 p_q,
    .param .u64 p_gate,
    .param .u64 p_k_cache,
    .param .u64 p_v_cache,
    .param .u64 p_block_tables,
    .param .u64 p_slot_ids,
    .param .u64 p_pos_arr,
    .param .u64 p_topk_idx,
    .param .u64 p_out,
    .param .u32 p_row_off,
    .param .u32 p_max_blocks,
    .param .u32 p_is_batched,
    .param .u32 p_topk
)
{
    // 2 stages x 16 rows x 528B = 16,896B each (+16B row pad eliminates bank conflicts)
    .shared .align 16 .b8  s_k[16896];
    .shared .align 16 .b8  s_v[16896];
    .shared .align 16 .f32 s_s[512];

    .reg .pred %p<10>;
    .reg .b16  %h<8>;
    .reg .b32  %qb<8>, %ra<4>, %pb<2>;
    .reg .u32  %r<48>;
    .reg .u64  %rd<34>;
    .reg .f32  %fo<16>, %fs<4>, %fp<4>, %fm, %fl, %fa, %ft<8>;

    ld.param.u64 %rd0,  [p_q];
    ld.param.u64 %rd1,  [p_gate];
    ld.param.u64 %rd2,  [p_k_cache];
    ld.param.u64 %rd3,  [p_v_cache];
    ld.param.u64 %rd4,  [p_block_tables];
    ld.param.u64 %rd5,  [p_slot_ids];
    ld.param.u64 %rd6,  [p_pos_arr];
    ld.param.u64 %rd7,  [p_topk_idx];
    ld.param.u64 %rd8,  [p_out];
    ld.param.u32 %r10,  [p_row_off];
    ld.param.u32 %r11,  [p_max_blocks];
    ld.param.u32 %r12,  [p_is_batched];
    ld.param.u32 %r13,  [p_topk];

    mov.u32 %r0, %tid.x;           // 0..127
    shr.u32 %r1, %r0, 5;           // warp w in 0..3
    and.b32 %r2, %r0, 31;          // lane 0..31
    shr.u32 %r3, %r2, 2;           // gid 0..7
    and.b32 %r4, %r2, 3;           // tid_g 0..3
    mov.u32 %r5, %ctaid.y;         // kv_h 0..1 (outer dim for L2 reuse)
    mov.u32 %r6, %ctaid.x;         // local_m
    add.u32 %r7, %r10, %r6;        // global_row = row_off + local_m

    // Resolve cur_pos and sid
    setp.ne.u32 %p0, %r12, 0;      // is_batched
    selp.u32 %r8, %r7, 0, %p0;
    cvt.u64.u32 %rd9, %r8; shl.b64 %rd9, %rd9, 2;
    add.u64 %rd10, %rd6, %rd9; ld.global.u32 %r9, [%rd10]; // base_pos
    @!%p0 add.u32 %r9, %r9, %r7;   // cur_pos
    add.u32 %r14, %r9, 1;          // seq_len = cur_pos + 1
    shr.u32 %r15, %r14, 2;         // vis_blocks = seq_len / 4
    min.u32 %r16, %r15, %r13;      // n_sel = min(vis_blocks, topk)
    setp.gt.u32 %p1, %r15, %r13;   // is_sparse
    shl.b32 %r17, %r16, 2;         // n_sel_toks = n_sel * 4
    and.b32 %r18, %r14, 3;         // n_tail = seq_len % 4
    add.u32 %r19, %r17, %r18;      // n_total = n_sel*4 + n_tail
    shl.b32 %r20, %r15, 2;         // tail_tok_start = vis_blocks * 4

    setp.ne.u64 %p2, %rd4, 0;      // is_paged
    mov.u32 %r21, 0;
    @%p2 add.u64 %rd10, %rd5, %rd9;
    @%p2 ld.global.u32 %r21, [%rd10]; // sid
    mul.lo.u32 %r22, %r21, %r11;
    cvt.u64.u32 %rd11, %r22; shl.b64 %rd11, %rd11, 2; add.u64 %rd11, %rd4, %rd11; // &bt[sid, 0]

    // topk_idx row ptr: p_topk_idx + local_m * topk * 4
    mul.lo.u32 %r22, %r6, %r13;
    cvt.u64.u32 %rd12, %r22; shl.b64 %rd12, %rd12, 2; add.u64 %rd12, %rd7, %rd12;

    // 1. Preload Q[8, 64] for warp w into %qb0..%qb7 (scaled by 0.0625, packed BF16x2)
    shl.b32 %r23, %r5, 3; add.u32 %r23, %r23, %r3;
    shl.b32 %r24, %r7, 12; shl.b32 %r25, %r23, 8; add.u32 %r24, %r24, %r25;
    shl.b32 %r25, %r1, 6; shl.b32 %r26, %r4, 1; add.u32 %r25, %r25, %r26;
    add.u32 %r24, %r24, %r25;
    cvt.u64.u32 %rd13, %r24; shl.b64 %rd13, %rd13, 2; add.u64 %rd13, %rd0, %rd13;

    ld.global.v2.f32 {%ft0, %ft1}, [%rd13 +   0]; mul.rn.f32 %ft0, %ft0, 0f3D800000; mul.rn.f32 %ft1, %ft1, 0f3D800000; cvt.rn.bf16x2.f32 %qb0, %ft1, %ft0;
    ld.global.v2.f32 {%ft0, %ft1}, [%rd13 +  32]; mul.rn.f32 %ft0, %ft0, 0f3D800000; mul.rn.f32 %ft1, %ft1, 0f3D800000; cvt.rn.bf16x2.f32 %qb1, %ft1, %ft0;
    ld.global.v2.f32 {%ft0, %ft1}, [%rd13 +  64]; mul.rn.f32 %ft0, %ft0, 0f3D800000; mul.rn.f32 %ft1, %ft1, 0f3D800000; cvt.rn.bf16x2.f32 %qb2, %ft1, %ft0;
    ld.global.v2.f32 {%ft0, %ft1}, [%rd13 +  96]; mul.rn.f32 %ft0, %ft0, 0f3D800000; mul.rn.f32 %ft1, %ft1, 0f3D800000; cvt.rn.bf16x2.f32 %qb3, %ft1, %ft0;
    ld.global.v2.f32 {%ft0, %ft1}, [%rd13 + 128]; mul.rn.f32 %ft0, %ft0, 0f3D800000; mul.rn.f32 %ft1, %ft1, 0f3D800000; cvt.rn.bf16x2.f32 %qb4, %ft1, %ft0;
    ld.global.v2.f32 {%ft0, %ft1}, [%rd13 + 160]; mul.rn.f32 %ft0, %ft0, 0f3D800000; mul.rn.f32 %ft1, %ft1, 0f3D800000; cvt.rn.bf16x2.f32 %qb5, %ft1, %ft0;
    ld.global.v2.f32 {%ft0, %ft1}, [%rd13 + 192]; mul.rn.f32 %ft0, %ft0, 0f3D800000; mul.rn.f32 %ft1, %ft1, 0f3D800000; cvt.rn.bf16x2.f32 %qb6, %ft1, %ft0;
    ld.global.v2.f32 {%ft0, %ft1}, [%rd13 + 224]; mul.rn.f32 %ft0, %ft0, 0f3D800000; mul.rn.f32 %ft1, %ft1, 0f3D800000; cvt.rn.bf16x2.f32 %qb7, %ft1, %ft0;

    // Precompute KV load geometry (stride 528B per row, zero bank conflicts)
    shr.u32 %r27, %r0, 3;          // t_row 0..15
    and.b32 %r28, %r0, 7;          // c8 0..7
    shl.b32 %r29, %r28, 4;         // c8 * 16 bytes
    shl.b32 %r30, %r5, 9;          // kv_h * 512 bytes
    add.u32 %r30, %r30, %r29;      // kv_h*512 + c8*16
    cvt.u64.u32 %rd14, %r30;
    add.u64 %rd15, %rd2, %rd14;    // k_base + kv_h*512 + c8*16
    add.u64 %rd16, %rd3, %rd14;    // v_base + kv_h*512 + c8*16

    // SMEM stage-0 write ptrs: base + t_row*528 + c8*16
    mul.lo.u32 %r31, %r27, 528; add.u32 %r31, %r31, %r29;
    cvt.u64.u32 %rd17, %r31;
    mov.u64 %rd18, s_k; add.u64 %rd18, %rd18, %rd17;       // s_k_wr0
    mov.u64 %rd19, s_v; add.u64 %rd19, %rd19, %rd17;       // s_v_wr0

    // SMEM stage-0 K read base: s_k + gid*528 + w*128 + tid_g*4
    mul.lo.u32 %r32, %r3, 528; shl.b32 %r33, %r1, 7; add.u32 %r32, %r32, %r33;
    shl.b32 %r33, %r4, 2; add.u32 %r32, %r32, %r33;
    cvt.u64.u32 %rd20, %r32; mov.u64 %rd21, s_k; add.u64 %rd20, %rd21, %rd20; // s_k_rd0

    // SMEM stage-0 V read base: s_v + (tid_g*2)*528 + w*128 + gid*2
    shl.b32 %r32, %r4, 1; mul.lo.u32 %r32, %r32, 528;
    shl.b32 %r33, %r1, 7; add.u32 %r32, %r32, %r33;
    shl.b32 %r33, %r3, 1; add.u32 %r32, %r32, %r33;
    cvt.u64.u32 %rd21, %r32; mov.u64 %rd22, s_v; add.u64 %rd21, %rd22, %rd21; // s_v_rd0

    // SMEM partial score write base: s_s + (w*128 + gid*8 + tid_g*2) * 4
    shl.b32 %r32, %r1, 7; shl.b32 %r33, %r3, 3; add.u32 %r32, %r32, %r33;
    shl.b32 %r33, %r4, 1; add.u32 %r32, %r32, %r33;
    cvt.u64.u32 %rd22, %r32; shl.b64 %rd22, %rd22, 2; mov.u64 %rd23, s_s; add.u64 %rd22, %rd23, %rd22;

    // SMEM partial score read base for softmax
    shl.b32 %r32, %r4, 4; add.u32 %r32, %r32, %r3;
    cvt.u64.u32 %rd23, %r32; shl.b64 %rd23, %rd23, 2; mov.u64 %rd24, s_s; add.u64 %rd23, %rd24, %rd23;

    shl.b32 %r34, %r4, 3;          // lane_e = (tid_g*2) * 4
    add.u32 %r35, %r34, 4;         // lane_o = (tid_g*2+1) * 4

    mov.f32 %fm, 0fF149F2CA;       // -1e30
    mov.f32 %fl, 0.0;
    mov.f32 %fo0,  0.0; mov.f32 %fo1,  0.0; mov.f32 %fo2,  0.0; mov.f32 %fo3,  0.0;
    mov.f32 %fo4,  0.0; mov.f32 %fo5,  0.0; mov.f32 %fo6,  0.0; mov.f32 %fo7,  0.0;
    mov.f32 %fo8,  0.0; mov.f32 %fo9,  0.0; mov.f32 %fo10, 0.0; mov.f32 %fo11, 0.0;
    mov.f32 %fo12, 0.0; mov.f32 %fo13, 0.0; mov.f32 %fo14, 0.0; mov.f32 %fo15, 0.0;

    setp.eq.u32 %p3, %r19, 0;
    @%p3 bra L_TQSA_EPI;

    // 2. Prologue: async prefetch stage 0 (base_idx = 0) via cp.async.cg
    mov.u32 %r37, %r27;            // idx = 0 + t_row
    setp.lt.u32 %p4, %r37, %r19;
    selp.u32 %r44, 16, 0, %p4;     // cp.async src_size (16 or 0)
    mov.u64 %rd26, %rd15;
    mov.u64 %rd27, %rd16;
    @!%p4 bra L_TQSA_P0_CP;
    setp.lt.u32 %p5, %r37, %r17;
    @!%p5 bra L_TQSA_P0_TAIL;
    shr.u32 %r39, %r37, 2;
    and.b32 %r40, %r37, 3;
    mov.u32 %r41, %r39;
    @%p1 cvt.u64.u32 %rd25, %r39;
    @%p1 shl.b64 %rd25, %rd25, 2;
    @%p1 add.u64 %rd25, %rd12, %rd25;
    @%p1 ld.global.u32 %r41, [%rd25];
    shl.b32 %r38, %r41, 2; add.u32 %r38, %r38, %r40;
    bra L_TQSA_P0_ADDR;
L_TQSA_P0_TAIL:
    sub.u32 %r39, %r37, %r17;
    add.u32 %r38, %r20, %r39;
L_TQSA_P0_ADDR:
    @%p2 bra L_TQSA_P0_PAGED;
    cvt.u64.u32 %rd25, %r38; shl.b64 %rd25, %rd25, 10;
    bra L_TQSA_P0_PTR;
L_TQSA_P0_PAGED:
    shr.u32 %r39, %r38, 6;
    and.b32 %r40, %r38, 63;
    cvt.u64.u32 %rd26, %r39; shl.b64 %rd26, %rd26, 2; add.u64 %rd26, %rd11, %rd26;
    ld.global.u32 %r39, [%rd26];
    cvt.u64.u32 %rd25, %r39; shl.b64 %rd25, %rd25, 16;
    cvt.u64.u32 %rd26, %r40; shl.b64 %rd26, %rd26, 10; add.u64 %rd25, %rd25, %rd26;
L_TQSA_P0_PTR:
    add.u64 %rd26, %rd15, %rd25;
    add.u64 %rd27, %rd16, %rd25;
L_TQSA_P0_CP:
    cp.async.cg.shared.global [%rd18 +   0], [%rd26 +   0], 16, %r44;
    cp.async.cg.shared.global [%rd18 + 128], [%rd26 + 128], 16, %r44;
    cp.async.cg.shared.global [%rd18 + 256], [%rd26 + 256], 16, %r44;
    cp.async.cg.shared.global [%rd18 + 384], [%rd26 + 384], 16, %r44;
    cp.async.cg.shared.global [%rd19 +   0], [%rd27 +   0], 16, %r44;
    cp.async.cg.shared.global [%rd19 + 128], [%rd27 + 128], 16, %r44;
    cp.async.cg.shared.global [%rd19 + 256], [%rd27 + 256], 16, %r44;
    cp.async.cg.shared.global [%rd19 + 384], [%rd27 + 384], 16, %r44;
    cp.async.commit_group;

    // 3. Pipelined main loop over n_total KV tokens in ascending chunks of 16
    mov.u32 %r36, 0;               // base_idx
    mov.u32 %r45, 0;               // stage in {0, 1}
L_TQSA_LOOP:
    add.u32 %r46, %r36, 16;        // next_base_idx
    setp.lt.u32 %p3, %r46, %r19;   // has_next
    @!%p3 bra L_TQSA_WAIT_LAST;

    // Issue cp.async for next_base_idx into next_stage = stage ^ 1
    xor.b32 %r47, %r45, 1;
    mul.lo.u32 %r43, %r47, 8448;
    cvt.u64.u32 %rd28, %r43;
    add.u64 %rd29, %rd18, %rd28;   // s_k_wr[next_stage]
    add.u64 %rd30, %rd19, %rd28;   // s_v_wr[next_stage]

    add.u32 %r37, %r46, %r27;      // idx = next_base_idx + t_row
    setp.lt.u32 %p4, %r37, %r19;
    selp.u32 %r44, 16, 0, %p4;
    mov.u64 %rd26, %rd15;
    mov.u64 %rd27, %rd16;
    @!%p4 bra L_TQSA_NX_CP;
    setp.lt.u32 %p5, %r37, %r17;
    @!%p5 bra L_TQSA_NX_TAIL;
    shr.u32 %r39, %r37, 2;
    and.b32 %r40, %r37, 3;
    mov.u32 %r41, %r39;
    @%p1 cvt.u64.u32 %rd25, %r39;
    @%p1 shl.b64 %rd25, %rd25, 2;
    @%p1 add.u64 %rd25, %rd12, %rd25;
    @%p1 ld.global.u32 %r41, [%rd25];
    shl.b32 %r38, %r41, 2; add.u32 %r38, %r38, %r40;
    bra L_TQSA_NX_ADDR;
L_TQSA_NX_TAIL:
    sub.u32 %r39, %r37, %r17;
    add.u32 %r38, %r20, %r39;
L_TQSA_NX_ADDR:
    @%p2 bra L_TQSA_NX_PAGED;
    cvt.u64.u32 %rd25, %r38; shl.b64 %rd25, %rd25, 10;
    bra L_TQSA_NX_PTR;
L_TQSA_NX_PAGED:
    shr.u32 %r39, %r38, 6;
    and.b32 %r40, %r38, 63;
    cvt.u64.u32 %rd26, %r39; shl.b64 %rd26, %rd26, 2; add.u64 %rd26, %rd11, %rd26;
    ld.global.u32 %r39, [%rd26];
    cvt.u64.u32 %rd25, %r39; shl.b64 %rd25, %rd25, 16;
    cvt.u64.u32 %rd26, %r40; shl.b64 %rd26, %rd26, 10; add.u64 %rd25, %rd25, %rd26;
L_TQSA_NX_PTR:
    add.u64 %rd26, %rd15, %rd25;
    add.u64 %rd27, %rd16, %rd25;
L_TQSA_NX_CP:
    cp.async.cg.shared.global [%rd29 +   0], [%rd26 +   0], 16, %r44;
    cp.async.cg.shared.global [%rd29 + 128], [%rd26 + 128], 16, %r44;
    cp.async.cg.shared.global [%rd29 + 256], [%rd26 + 256], 16, %r44;
    cp.async.cg.shared.global [%rd29 + 384], [%rd26 + 384], 16, %r44;
    cp.async.cg.shared.global [%rd30 +   0], [%rd27 +   0], 16, %r44;
    cp.async.cg.shared.global [%rd30 + 128], [%rd27 + 128], 16, %r44;
    cp.async.cg.shared.global [%rd30 + 256], [%rd27 + 256], 16, %r44;
    cp.async.cg.shared.global [%rd30 + 384], [%rd27 + 384], 16, %r44;
    cp.async.commit_group;
    cp.async.wait_group 1;
    bra L_TQSA_KV_READY;

L_TQSA_WAIT_LAST:
    cp.async.wait_group 0;

L_TQSA_KV_READY:
    bar.sync 0;

    // Stage read ptrs for current stage (%r45)
    mul.lo.u32 %r43, %r45, 8448;
    cvt.u64.u32 %rd28, %r43;
    add.u64 %rd31, %rd20, %rd28;   // s_k_rd[stage]
    add.u64 %rd32, %rd21, %rd28;   // s_v_rd[stage]

    // 3a. S_w[16, 8] = K[16, w*64..+64] @ Q[8, w*64..+64]^T via 4x mma.m16n8k16 (zero bank conflicts)
    mov.f32 %fs0, 0.0; mov.f32 %fs1, 0.0; mov.f32 %fs2, 0.0; mov.f32 %fs3, 0.0;
    ld.shared.b32 %ra0, [%rd31 +    0]; ld.shared.b32 %ra1, [%rd31 + 4224];
    ld.shared.b32 %ra2, [%rd31 +   16]; ld.shared.b32 %ra3, [%rd31 + 4240];
    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%fs0,%fs1,%fs2,%fs3}, {%ra0,%ra1,%ra2,%ra3}, {%qb0,%qb1}, {%fs0,%fs1,%fs2,%fs3};
    ld.shared.b32 %ra0, [%rd31 +   32]; ld.shared.b32 %ra1, [%rd31 + 4256];
    ld.shared.b32 %ra2, [%rd31 +   48]; ld.shared.b32 %ra3, [%rd31 + 4272];
    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%fs0,%fs1,%fs2,%fs3}, {%ra0,%ra1,%ra2,%ra3}, {%qb2,%qb3}, {%fs0,%fs1,%fs2,%fs3};
    ld.shared.b32 %ra0, [%rd31 +   64]; ld.shared.b32 %ra1, [%rd31 + 4288];
    ld.shared.b32 %ra2, [%rd31 +   80]; ld.shared.b32 %ra3, [%rd31 + 4304];
    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%fs0,%fs1,%fs2,%fs3}, {%ra0,%ra1,%ra2,%ra3}, {%qb4,%qb5}, {%fs0,%fs1,%fs2,%fs3};
    ld.shared.b32 %ra0, [%rd31 +   96]; ld.shared.b32 %ra1, [%rd31 + 4320];
    ld.shared.b32 %ra2, [%rd31 +  112]; ld.shared.b32 %ra3, [%rd31 + 4336];
    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%fs0,%fs1,%fs2,%fs3}, {%ra0,%ra1,%ra2,%ra3}, {%qb6,%qb7}, {%fs0,%fs1,%fs2,%fs3};

    st.shared.f32 [%rd22 +   0], %fs0;
    st.shared.f32 [%rd22 +   4], %fs1;
    st.shared.f32 [%rd22 + 256], %fs2;
    st.shared.f32 [%rd22 + 260], %fs3;
    bar.sync 0;

    // 3b. Fixed-order 4-warp score sum + exact in-warp online softmax -> %pb0, %pb1
    ld.shared.f32 %ft0, [%rd23 +    0]; ld.shared.f32 %ft1, [%rd23 +  512]; add.rn.f32 %ft0, %ft0, %ft1;
    ld.shared.f32 %ft2, [%rd23 + 1024]; ld.shared.f32 %ft3, [%rd23 + 1536]; add.rn.f32 %ft2, %ft2, %ft3;
    add.rn.f32 %fp0, %ft0, %ft2;
    ld.shared.f32 %ft0, [%rd23 +   32]; ld.shared.f32 %ft1, [%rd23 +  544]; add.rn.f32 %ft0, %ft0, %ft1;
    ld.shared.f32 %ft2, [%rd23 + 1056]; ld.shared.f32 %ft3, [%rd23 + 1568]; add.rn.f32 %ft2, %ft2, %ft3;
    add.rn.f32 %fp1, %ft0, %ft2;
    ld.shared.f32 %ft0, [%rd23 +  256]; ld.shared.f32 %ft1, [%rd23 +  768]; add.rn.f32 %ft0, %ft0, %ft1;
    ld.shared.f32 %ft2, [%rd23 + 1280]; ld.shared.f32 %ft3, [%rd23 + 1792]; add.rn.f32 %ft2, %ft2, %ft3;
    add.rn.f32 %fp2, %ft0, %ft2;
    ld.shared.f32 %ft0, [%rd23 +  288]; ld.shared.f32 %ft1, [%rd23 +  800]; add.rn.f32 %ft0, %ft0, %ft1;
    ld.shared.f32 %ft2, [%rd23 + 1312]; ld.shared.f32 %ft3, [%rd23 + 1824]; add.rn.f32 %ft2, %ft2, %ft3;
    add.rn.f32 %fp3, %ft0, %ft2;

    shl.b32 %r37, %r4, 1; add.u32 %r37, %r36, %r37;
    mov.f32 %ft7, 0fF149F2CA;
    setp.lt.u32 %p5, %r37, %r19; selp.f32 %fp0, %fp0, %ft7, %p5;
    add.u32 %r38, %r37, 1; setp.lt.u32 %p6, %r38, %r19; selp.f32 %fp1, %fp1, %ft7, %p6;
    add.u32 %r39, %r37, 8; setp.lt.u32 %p7, %r39, %r19; selp.f32 %fp2, %fp2, %ft7, %p7;
    add.u32 %r40, %r37, 9; setp.lt.u32 %p8, %r40, %r19; selp.f32 %fp3, %fp3, %ft7, %p8;

    max.f32 %ft0, %fp0, %fp1; max.f32 %ft1, %fp2, %fp3; max.f32 %ft0, %ft0, %ft1;
    shfl.sync.bfly.b32 %ft1, %ft0, 2, 0x1f, 0xffffffff; max.f32 %ft0, %ft0, %ft1;
    shfl.sync.bfly.b32 %ft1, %ft0, 1, 0x1f, 0xffffffff; max.f32 %ft0, %ft0, %ft1;
    max.f32 %ft2, %fm, %ft0;
    sub.rn.f32 %fa, %fm, %ft2; mul.rn.f32 %fa, %fa, 0f3FB8AA3B; ex2.approx.f32 %fa, %fa;
    setp.le.f32 %p9, %ft2, 0fEF9A209B; selp.f32 %fa, 1.0, %fa, %p9;
    mov.f32 %fm, %ft2;

    sub.rn.f32 %fp0, %fp0, %fm; mul.rn.f32 %fp0, %fp0, 0f3FB8AA3B; ex2.approx.f32 %fp0, %fp0; selp.f32 %fp0, %fp0, 0.0, %p5;
    sub.rn.f32 %fp1, %fp1, %fm; mul.rn.f32 %fp1, %fp1, 0f3FB8AA3B; ex2.approx.f32 %fp1, %fp1; selp.f32 %fp1, %fp1, 0.0, %p6;
    sub.rn.f32 %fp2, %fp2, %fm; mul.rn.f32 %fp2, %fp2, 0f3FB8AA3B; ex2.approx.f32 %fp2, %fp2; selp.f32 %fp2, %fp2, 0.0, %p7;
    sub.rn.f32 %fp3, %fp3, %fm; mul.rn.f32 %fp3, %fp3, 0f3FB8AA3B; ex2.approx.f32 %fp3, %fp3; selp.f32 %fp3, %fp3, 0.0, %p8;

    add.rn.f32 %ft0, %fp0, %fp1; add.rn.f32 %ft1, %fp2, %fp3; add.rn.f32 %ft0, %ft0, %ft1;
    shfl.sync.bfly.b32 %ft1, %ft0, 2, 0x1f, 0xffffffff; add.rn.f32 %ft0, %ft0, %ft1;
    shfl.sync.bfly.b32 %ft1, %ft0, 1, 0x1f, 0xffffffff; add.rn.f32 %ft0, %ft0, %ft1;
    fma.rn.f32 %fl, %fl, %fa, %ft0;

    cvt.rn.bf16x2.f32 %pb0, %fp1, %fp0;
    cvt.rn.bf16x2.f32 %pb1, %fp3, %fp2;

    shfl.sync.idx.b32 %ft4, %fa, %r34, 0x1f, 0xffffffff;
    shfl.sync.idx.b32 %ft5, %fa, %r35, 0x1f, 0xffffffff;
    mul.rn.f32 %fo0,  %fo0,  %ft4; mul.rn.f32 %fo1,  %fo1,  %ft5; mul.rn.f32 %fo2,  %fo2,  %ft4; mul.rn.f32 %fo3,  %fo3,  %ft5;
    mul.rn.f32 %fo4,  %fo4,  %ft4; mul.rn.f32 %fo5,  %fo5,  %ft5; mul.rn.f32 %fo6,  %fo6,  %ft4; mul.rn.f32 %fo7,  %fo7,  %ft5;
    mul.rn.f32 %fo8,  %fo8,  %ft4; mul.rn.f32 %fo9,  %fo9,  %ft5; mul.rn.f32 %fo10, %fo10, %ft4; mul.rn.f32 %fo11, %fo11, %ft5;
    mul.rn.f32 %fo12, %fo12, %ft4; mul.rn.f32 %fo13, %fo13, %ft5; mul.rn.f32 %fo14, %fo14, %ft4; mul.rn.f32 %fo15, %fo15, %ft5;

    // 3c. O^T[64, 8] += V^T[64, 16] @ P^T[16, 8] via 4x mma.m16n8k16 (528B stride, conflict-free)
    // dc = 0
    ld.shared.b16 %h0, [%rd32 +    0]; ld.shared.b16 %h1, [%rd32 +  528]; mov.b32 %ra0, {%h0, %h1};
    ld.shared.b16 %h2, [%rd32 +   16]; ld.shared.b16 %h3, [%rd32 +  544]; mov.b32 %ra1, {%h2, %h3};
    ld.shared.b16 %h4, [%rd32 + 4224]; ld.shared.b16 %h5, [%rd32 + 4752]; mov.b32 %ra2, {%h4, %h5};
    ld.shared.b16 %h6, [%rd32 + 4240]; ld.shared.b16 %h7, [%rd32 + 4768]; mov.b32 %ra3, {%h6, %h7};
    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%fo0,%fo1,%fo2,%fo3}, {%ra0,%ra1,%ra2,%ra3}, {%pb0,%pb1}, {%fo0,%fo1,%fo2,%fo3};
    // dc = 1 (+32B)
    ld.shared.b16 %h0, [%rd32 +   32]; ld.shared.b16 %h1, [%rd32 +  560]; mov.b32 %ra0, {%h0, %h1};
    ld.shared.b16 %h2, [%rd32 +   48]; ld.shared.b16 %h3, [%rd32 +  576]; mov.b32 %ra1, {%h2, %h3};
    ld.shared.b16 %h4, [%rd32 + 4256]; ld.shared.b16 %h5, [%rd32 + 4784]; mov.b32 %ra2, {%h4, %h5};
    ld.shared.b16 %h6, [%rd32 + 4272]; ld.shared.b16 %h7, [%rd32 + 4800]; mov.b32 %ra3, {%h6, %h7};
    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%fo4,%fo5,%fo6,%fo7}, {%ra0,%ra1,%ra2,%ra3}, {%pb0,%pb1}, {%fo4,%fo5,%fo6,%fo7};
    // dc = 2 (+64B)
    ld.shared.b16 %h0, [%rd32 +   64]; ld.shared.b16 %h1, [%rd32 +  592]; mov.b32 %ra0, {%h0, %h1};
    ld.shared.b16 %h2, [%rd32 +   80]; ld.shared.b16 %h3, [%rd32 +  608]; mov.b32 %ra1, {%h2, %h3};
    ld.shared.b16 %h4, [%rd32 + 4288]; ld.shared.b16 %h5, [%rd32 + 4816]; mov.b32 %ra2, {%h4, %h5};
    ld.shared.b16 %h6, [%rd32 + 4304]; ld.shared.b16 %h7, [%rd32 + 4832]; mov.b32 %ra3, {%h6, %h7};
    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%fo8,%fo9,%fo10,%fo11}, {%ra0,%ra1,%ra2,%ra3}, {%pb0,%pb1}, {%fo8,%fo9,%fo10,%fo11};
    // dc = 3 (+96B)
    ld.shared.b16 %h0, [%rd32 +   96]; ld.shared.b16 %h1, [%rd32 +  624]; mov.b32 %ra0, {%h0, %h1};
    ld.shared.b16 %h2, [%rd32 +  112]; ld.shared.b16 %h3, [%rd32 +  640]; mov.b32 %ra1, {%h2, %h3};
    ld.shared.b16 %h4, [%rd32 + 4320]; ld.shared.b16 %h5, [%rd32 + 4848]; mov.b32 %ra2, {%h4, %h5};
    ld.shared.b16 %h6, [%rd32 + 4336]; ld.shared.b16 %h7, [%rd32 + 4864]; mov.b32 %ra3, {%h6, %h7};
    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%fo12,%fo13,%fo14,%fo15}, {%ra0,%ra1,%ra2,%ra3}, {%pb0,%pb1}, {%fo12,%fo13,%fo14,%fo15};

    @!%p3 bra L_TQSA_EPI;
    bar.sync 0;
    mov.u32 %r36, %r46;
    xor.b32 %r45, %r45, 1;
    bra L_TQSA_LOOP;

L_TQSA_EPI:
    // Normalize by 1/l and apply sigmoid(gate)
    shfl.sync.idx.b32 %ft4, %fl, %r34, 0x1f, 0xffffffff; rcp.approx.f32 %ft4, %ft4; // invl_e (qhe = kv_h*8 + tid_g*2)
    shfl.sync.idx.b32 %ft5, %fl, %r35, 0x1f, 0xffffffff; rcp.approx.f32 %ft5, %ft5; // invl_o (qho = qhe + 1)

    shl.b32 %r37, %r5, 3; shl.b32 %r38, %r4, 1; add.u32 %r37, %r37, %r38; // qhe
    shl.b32 %r38, %r7, 12; shl.b32 %r39, %r37, 8; add.u32 %r38, %r38, %r39;
    shl.b32 %r39, %r1, 6; add.u32 %r38, %r38, %r39; add.u32 %r38, %r38, %r3; // (global_row*4096 + qhe*256 + w*64 + gid)
    cvt.u64.u32 %rd25, %r38; shl.b64 %rd25, %rd25, 2;
    add.u64 %rd26, %rd1, %rd25; // &gate[global_row, qhe, w*64 + gid]
    add.u64 %rd27, %rd8, %rd25; // &out [global_row, qhe, w*64 + gid]
    // qho is +256 floats = +1024 bytes; d+8 is +32 bytes; dc*16 is +dc*64 bytes

    // dc = 0 (+0, +32)
    ld.global.f32 %ft0, [%rd26 +    0]; mul.rn.f32 %ft0, %ft0, 0fBFB8AA3B; ex2.approx.f32 %ft0, %ft0; add.rn.f32 %ft0, %ft0, 1.0; rcp.approx.f32 %ft0, %ft0; mul.rn.f32 %fo0, %fo0, %ft4; mul.rn.f32 %fo0, %fo0, %ft0; st.global.f32 [%rd27 +    0], %fo0;
    ld.global.f32 %ft0, [%rd26 + 1024]; mul.rn.f32 %ft0, %ft0, 0fBFB8AA3B; ex2.approx.f32 %ft0, %ft0; add.rn.f32 %ft0, %ft0, 1.0; rcp.approx.f32 %ft0, %ft0; mul.rn.f32 %fo1, %fo1, %ft5; mul.rn.f32 %fo1, %fo1, %ft0; st.global.f32 [%rd27 + 1024], %fo1;
    ld.global.f32 %ft0, [%rd26 +   32]; mul.rn.f32 %ft0, %ft0, 0fBFB8AA3B; ex2.approx.f32 %ft0, %ft0; add.rn.f32 %ft0, %ft0, 1.0; rcp.approx.f32 %ft0, %ft0; mul.rn.f32 %fo2, %fo2, %ft4; mul.rn.f32 %fo2, %fo2, %ft0; st.global.f32 [%rd27 +   32], %fo2;
    ld.global.f32 %ft0, [%rd26 + 1056]; mul.rn.f32 %ft0, %ft0, 0fBFB8AA3B; ex2.approx.f32 %ft0, %ft0; add.rn.f32 %ft0, %ft0, 1.0; rcp.approx.f32 %ft0, %ft0; mul.rn.f32 %fo3, %fo3, %ft5; mul.rn.f32 %fo3, %fo3, %ft0; st.global.f32 [%rd27 + 1056], %fo3;
    // dc = 1 (+64, +96)
    ld.global.f32 %ft0, [%rd26 +   64]; mul.rn.f32 %ft0, %ft0, 0fBFB8AA3B; ex2.approx.f32 %ft0, %ft0; add.rn.f32 %ft0, %ft0, 1.0; rcp.approx.f32 %ft0, %ft0; mul.rn.f32 %fo4, %fo4, %ft4; mul.rn.f32 %fo4, %fo4, %ft0; st.global.f32 [%rd27 +   64], %fo4;
    ld.global.f32 %ft0, [%rd26 + 1088]; mul.rn.f32 %ft0, %ft0, 0fBFB8AA3B; ex2.approx.f32 %ft0, %ft0; add.rn.f32 %ft0, %ft0, 1.0; rcp.approx.f32 %ft0, %ft0; mul.rn.f32 %fo5, %fo5, %ft5; mul.rn.f32 %fo5, %fo5, %ft0; st.global.f32 [%rd27 + 1088], %fo5;
    ld.global.f32 %ft0, [%rd26 +   96]; mul.rn.f32 %ft0, %ft0, 0fBFB8AA3B; ex2.approx.f32 %ft0, %ft0; add.rn.f32 %ft0, %ft0, 1.0; rcp.approx.f32 %ft0, %ft0; mul.rn.f32 %fo6, %fo6, %ft4; mul.rn.f32 %fo6, %fo6, %ft0; st.global.f32 [%rd27 +   96], %fo6;
    ld.global.f32 %ft0, [%rd26 + 1120]; mul.rn.f32 %ft0, %ft0, 0fBFB8AA3B; ex2.approx.f32 %ft0, %ft0; add.rn.f32 %ft0, %ft0, 1.0; rcp.approx.f32 %ft0, %ft0; mul.rn.f32 %fo7, %fo7, %ft5; mul.rn.f32 %fo7, %fo7, %ft0; st.global.f32 [%rd27 + 1120], %fo7;
    // dc = 2 (+128, +160)
    ld.global.f32 %ft0, [%rd26 +  128]; mul.rn.f32 %ft0, %ft0, 0fBFB8AA3B; ex2.approx.f32 %ft0, %ft0; add.rn.f32 %ft0, %ft0, 1.0; rcp.approx.f32 %ft0, %ft0; mul.rn.f32 %fo8,  %fo8,  %ft4; mul.rn.f32 %fo8,  %fo8,  %ft0; st.global.f32 [%rd27 +  128], %fo8;
    ld.global.f32 %ft0, [%rd26 + 1152]; mul.rn.f32 %ft0, %ft0, 0fBFB8AA3B; ex2.approx.f32 %ft0, %ft0; add.rn.f32 %ft0, %ft0, 1.0; rcp.approx.f32 %ft0, %ft0; mul.rn.f32 %fo9,  %fo9,  %ft5; mul.rn.f32 %fo9,  %fo9,  %ft0; st.global.f32 [%rd27 + 1152], %fo9;
    ld.global.f32 %ft0, [%rd26 +  160]; mul.rn.f32 %ft0, %ft0, 0fBFB8AA3B; ex2.approx.f32 %ft0, %ft0; add.rn.f32 %ft0, %ft0, 1.0; rcp.approx.f32 %ft0, %ft0; mul.rn.f32 %fo10, %fo10, %ft4; mul.rn.f32 %fo10, %fo10, %ft0; st.global.f32 [%rd27 +  160], %fo10;
    ld.global.f32 %ft0, [%rd26 + 1184]; mul.rn.f32 %ft0, %ft0, 0fBFB8AA3B; ex2.approx.f32 %ft0, %ft0; add.rn.f32 %ft0, %ft0, 1.0; rcp.approx.f32 %ft0, %ft0; mul.rn.f32 %fo11, %fo11, %ft5; mul.rn.f32 %fo11, %fo11, %ft0; st.global.f32 [%rd27 + 1184], %fo11;
    // dc = 3 (+192, +224)
    ld.global.f32 %ft0, [%rd26 +  192]; mul.rn.f32 %ft0, %ft0, 0fBFB8AA3B; ex2.approx.f32 %ft0, %ft0; add.rn.f32 %ft0, %ft0, 1.0; rcp.approx.f32 %ft0, %ft0; mul.rn.f32 %fo12, %fo12, %ft4; mul.rn.f32 %fo12, %fo12, %ft0; st.global.f32 [%rd27 +  192], %fo12;
    ld.global.f32 %ft0, [%rd26 + 1216]; mul.rn.f32 %ft0, %ft0, 0fBFB8AA3B; ex2.approx.f32 %ft0, %ft0; add.rn.f32 %ft0, %ft0, 1.0; rcp.approx.f32 %ft0, %ft0; mul.rn.f32 %fo13, %fo13, %ft5; mul.rn.f32 %fo13, %fo13, %ft0; st.global.f32 [%rd27 + 1216], %fo13;
    ld.global.f32 %ft0, [%rd26 +  224]; mul.rn.f32 %ft0, %ft0, 0fBFB8AA3B; ex2.approx.f32 %ft0, %ft0; add.rn.f32 %ft0, %ft0, 1.0; rcp.approx.f32 %ft0, %ft0; mul.rn.f32 %fo14, %fo14, %ft4; mul.rn.f32 %fo14, %fo14, %ft0; st.global.f32 [%rd27 +  224], %fo14;
    ld.global.f32 %ft0, [%rd26 + 1248]; mul.rn.f32 %ft0, %ft0, 0fBFB8AA3B; ex2.approx.f32 %ft0, %ft0; add.rn.f32 %ft0, %ft0, 1.0; rcp.approx.f32 %ft0, %ft0; mul.rn.f32 %fo15, %fo15, %ft5; mul.rn.f32 %fo15, %fo15, %ft0; st.global.f32 [%rd27 + 1248], %fo15;
    ret;
}

// ============================================================================
// 11. q4_tc_qsa_gqa_paged_splitk_bf16
//     S3 GQA-8 Shared Tensor Core (mma.m16n8k16 BF16, sm_80+) Split-KV Decode.
//     1 CTA per (local_m, kv_h in 0..1, split in 0..num_splits-1), 128 threads.
//     Shares K/V loads across all 8 GQA query heads (8x less KV HBM traffic
//     than scalar q4_qsa_gqa_paged_splitk_f32), 2-stage cp.async, 528B padded
//     row stride (zero bank conflicts), outputs unnormalized (part_o, part_ml)
//     for fixed-order q38_gqa_paged_reduce_f32. 0-ULP invariant across B=1..64.
//     Grid: (tile_m, 2, num_splits), Block: (128, 1, 1). SMEM: 35.0 KiB.
// ============================================================================
.visible .entry q4_tc_qsa_gqa_paged_splitk_bf16(
    .param .u64 p_q,
    .param .u64 p_k_cache,
    .param .u64 p_v_cache,
    .param .u64 p_block_tables,
    .param .u64 p_slot_ids,
    .param .u64 p_pos_arr,
    .param .u64 p_topk_idx,
    .param .u64 p_part_o,
    .param .u64 p_part_ml,
    .param .u32 p_row_off,
    .param .u32 p_max_blocks,
    .param .u32 p_num_splits,
    .param .u32 p_is_batched,
    .param .u32 p_topk
)
{
    .shared .align 16 .b8  s_k[16896];
    .shared .align 16 .b8  s_v[16896];
    .shared .align 16 .f32 s_s[512];

    .reg .pred %p<10>;
    .reg .b16  %h<8>;
    .reg .b32  %qb<8>, %ra<4>, %pb<2>;
    .reg .u32  %r<54>;
    .reg .u64  %rd<36>;
    .reg .f32  %fo<16>, %fs<4>, %fp<4>, %fm, %fl, %fa, %ft<8>;

    ld.param.u64 %rd0,  [p_q];
    ld.param.u64 %rd2,  [p_k_cache];
    ld.param.u64 %rd3,  [p_v_cache];
    ld.param.u64 %rd4,  [p_block_tables];
    ld.param.u64 %rd5,  [p_slot_ids];
    ld.param.u64 %rd6,  [p_pos_arr];
    ld.param.u64 %rd7,  [p_topk_idx];
    ld.param.u64 %rd8,  [p_part_o];
    ld.param.u64 %rd1,  [p_part_ml];
    ld.param.u32 %r10,  [p_row_off];
    ld.param.u32 %r11,  [p_max_blocks];
    ld.param.u32 %r51,  [p_num_splits];
    ld.param.u32 %r12,  [p_is_batched];
    ld.param.u32 %r13,  [p_topk];

    mov.u32 %r0, %tid.x;           // 0..127
    shr.u32 %r1, %r0, 5;           // warp w in 0..3
    and.b32 %r2, %r0, 31;          // lane 0..31
    shr.u32 %r3, %r2, 2;           // gid 0..7
    and.b32 %r4, %r2, 3;           // tid_g 0..3
    mov.u32 %r5, %ctaid.y;         // kv_h 0..1
    mov.u32 %r6, %ctaid.x;         // local_m
    mov.u32 %r48, %ctaid.z;        // split 0..num_splits-1
    add.u32 %r7, %r10, %r6;        // global_row = row_off + local_m

    // Resolve cur_pos and sid
    setp.ne.u32 %p0, %r12, 0;
    selp.u32 %r8, %r7, 0, %p0;
    cvt.u64.u32 %rd9, %r8; shl.b64 %rd9, %rd9, 2;
    add.u64 %rd10, %rd6, %rd9; ld.global.u32 %r9, [%rd10];
    @!%p0 add.u32 %r9, %r9, %r7;
    add.u32 %r14, %r9, 1;          // seq_len = cur_pos + 1
    shr.u32 %r15, %r14, 2;         // vis_blocks = seq_len / 4
    min.u32 %r16, %r15, %r13;      // n_sel = min(vis_blocks, topk)
    setp.gt.u32 %p1, %r15, %r13;   // is_sparse
    shl.b32 %r17, %r16, 2;         // n_sel_toks = n_sel * 4
    and.b32 %r18, %r14, 3;         // n_tail = seq_len % 4
    add.u32 %r19, %r17, %r18;      // n_total = n_sel*4 + n_tail
    shl.b32 %r20, %r15, 2;         // tail_tok_start = vis_blocks * 4

    // Deterministic 16-token-aligned split range [idx_start, idx_end)
    add.u32 %r52, %r19, 15; shr.u32 %r52, %r52, 4;              // chunks_total
    add.u32 %r53, %r52, %r51; sub.u32 %r53, %r53, 1;
    div.u32 %r53, %r53, %r51;                                   // chunks_per_split
    mul.lo.u32 %r49, %r48, %r53;                                // c_start
    add.u32 %r50, %r49, %r53; min.u32 %r50, %r50, %r52;         // c_end
    shl.b32 %r49, %r49, 4;                                      // idx_start
    shl.b32 %r50, %r50, 4; min.u32 %r50, %r50, %r19;            // idx_end

    mov.f32 %fm, 0fF149F2CA;
    mov.f32 %fl, 0.0;
    setp.ge.u32 %p3, %r49, %r50;
    @%p3 bra L_TQS_EMPTY;

    setp.ne.u64 %p2, %rd4, 0;
    mov.u32 %r21, 0;
    @%p2 add.u64 %rd10, %rd5, %rd9;
    @%p2 ld.global.u32 %r21, [%rd10];
    mul.lo.u32 %r22, %r21, %r11;
    cvt.u64.u32 %rd11, %r22; shl.b64 %rd11, %rd11, 2; add.u64 %rd11, %rd4, %rd11;

    mul.lo.u32 %r22, %r6, %r13;
    cvt.u64.u32 %rd12, %r22; shl.b64 %rd12, %rd12, 2; add.u64 %rd12, %rd7, %rd12;

    // 1. Preload Q[8, 64] scaled by 0.0625 into %qb0..%qb7
    shl.b32 %r23, %r5, 3; add.u32 %r23, %r23, %r3;
    shl.b32 %r24, %r7, 12; shl.b32 %r25, %r23, 8; add.u32 %r24, %r24, %r25;
    shl.b32 %r25, %r1, 6; shl.b32 %r26, %r4, 1; add.u32 %r25, %r25, %r26;
    add.u32 %r24, %r24, %r25;
    cvt.u64.u32 %rd13, %r24; shl.b64 %rd13, %rd13, 2; add.u64 %rd13, %rd0, %rd13;

    ld.global.v2.f32 {%ft0, %ft1}, [%rd13 +   0]; mul.rn.f32 %ft0, %ft0, 0f3D800000; mul.rn.f32 %ft1, %ft1, 0f3D800000; cvt.rn.bf16x2.f32 %qb0, %ft1, %ft0;
    ld.global.v2.f32 {%ft0, %ft1}, [%rd13 +  32]; mul.rn.f32 %ft0, %ft0, 0f3D800000; mul.rn.f32 %ft1, %ft1, 0f3D800000; cvt.rn.bf16x2.f32 %qb1, %ft1, %ft0;
    ld.global.v2.f32 {%ft0, %ft1}, [%rd13 +  64]; mul.rn.f32 %ft0, %ft0, 0f3D800000; mul.rn.f32 %ft1, %ft1, 0f3D800000; cvt.rn.bf16x2.f32 %qb2, %ft1, %ft0;
    ld.global.v2.f32 {%ft0, %ft1}, [%rd13 +  96]; mul.rn.f32 %ft0, %ft0, 0f3D800000; mul.rn.f32 %ft1, %ft1, 0f3D800000; cvt.rn.bf16x2.f32 %qb3, %ft1, %ft0;
    ld.global.v2.f32 {%ft0, %ft1}, [%rd13 + 128]; mul.rn.f32 %ft0, %ft0, 0f3D800000; mul.rn.f32 %ft1, %ft1, 0f3D800000; cvt.rn.bf16x2.f32 %qb4, %ft1, %ft0;
    ld.global.v2.f32 {%ft0, %ft1}, [%rd13 + 160]; mul.rn.f32 %ft0, %ft0, 0f3D800000; mul.rn.f32 %ft1, %ft1, 0f3D800000; cvt.rn.bf16x2.f32 %qb5, %ft1, %ft0;
    ld.global.v2.f32 {%ft0, %ft1}, [%rd13 + 192]; mul.rn.f32 %ft0, %ft0, 0f3D800000; mul.rn.f32 %ft1, %ft1, 0f3D800000; cvt.rn.bf16x2.f32 %qb6, %ft1, %ft0;
    ld.global.v2.f32 {%ft0, %ft1}, [%rd13 + 224]; mul.rn.f32 %ft0, %ft0, 0f3D800000; mul.rn.f32 %ft1, %ft1, 0f3D800000; cvt.rn.bf16x2.f32 %qb7, %ft1, %ft0;

    shr.u32 %r27, %r0, 3;
    and.b32 %r28, %r0, 7;
    shl.b32 %r29, %r28, 4;
    shl.b32 %r30, %r5, 9;
    add.u32 %r30, %r30, %r29;
    cvt.u64.u32 %rd14, %r30;
    add.u64 %rd15, %rd2, %rd14;
    add.u64 %rd16, %rd3, %rd14;

    mul.lo.u32 %r31, %r27, 528; add.u32 %r31, %r31, %r29;
    cvt.u64.u32 %rd17, %r31;
    mov.u64 %rd18, s_k; add.u64 %rd18, %rd18, %rd17;
    mov.u64 %rd19, s_v; add.u64 %rd19, %rd19, %rd17;

    mul.lo.u32 %r32, %r3, 528; shl.b32 %r33, %r1, 7; add.u32 %r32, %r32, %r33;
    shl.b32 %r33, %r4, 2; add.u32 %r32, %r32, %r33;
    cvt.u64.u32 %rd20, %r32; mov.u64 %rd21, s_k; add.u64 %rd20, %rd21, %rd20;

    shl.b32 %r32, %r4, 1; mul.lo.u32 %r32, %r32, 528;
    shl.b32 %r33, %r1, 7; add.u32 %r32, %r32, %r33;
    shl.b32 %r33, %r3, 1; add.u32 %r32, %r32, %r33;
    cvt.u64.u32 %rd21, %r32; mov.u64 %rd22, s_v; add.u64 %rd21, %rd22, %rd21;

    shl.b32 %r32, %r1, 7; shl.b32 %r33, %r3, 3; add.u32 %r32, %r32, %r33;
    shl.b32 %r33, %r4, 1; add.u32 %r32, %r32, %r33;
    cvt.u64.u32 %rd22, %r32; shl.b64 %rd22, %rd22, 2; mov.u64 %rd23, s_s; add.u64 %rd22, %rd23, %rd22;

    shl.b32 %r32, %r4, 4; add.u32 %r32, %r32, %r3;
    cvt.u64.u32 %rd23, %r32; shl.b64 %rd23, %rd23, 2; mov.u64 %rd24, s_s; add.u64 %rd23, %rd24, %rd23;

    shl.b32 %r34, %r4, 3;
    add.u32 %r35, %r34, 4;

    mov.f32 %fo0,  0.0; mov.f32 %fo1,  0.0; mov.f32 %fo2,  0.0; mov.f32 %fo3,  0.0;
    mov.f32 %fo4,  0.0; mov.f32 %fo5,  0.0; mov.f32 %fo6,  0.0; mov.f32 %fo7,  0.0;
    mov.f32 %fo8,  0.0; mov.f32 %fo9,  0.0; mov.f32 %fo10, 0.0; mov.f32 %fo11, 0.0;
    mov.f32 %fo12, 0.0; mov.f32 %fo13, 0.0; mov.f32 %fo14, 0.0; mov.f32 %fo15, 0.0;

    // 2. Prologue: async prefetch stage 0 (idx_start)
    add.u32 %r37, %r49, %r27;
    setp.lt.u32 %p4, %r37, %r50;
    selp.u32 %r44, 16, 0, %p4;
    mov.u64 %rd26, %rd15;
    mov.u64 %rd27, %rd16;
    @!%p4 bra L_TQS_P0_CP;
    setp.lt.u32 %p5, %r37, %r17;
    @!%p5 bra L_TQS_P0_TAIL;
    shr.u32 %r39, %r37, 2;
    and.b32 %r40, %r37, 3;
    mov.u32 %r41, %r39;
    @%p1 cvt.u64.u32 %rd25, %r39;
    @%p1 shl.b64 %rd25, %rd25, 2;
    @%p1 add.u64 %rd25, %rd12, %rd25;
    @%p1 ld.global.u32 %r41, [%rd25];
    shl.b32 %r38, %r41, 2; add.u32 %r38, %r38, %r40;
    bra L_TQS_P0_ADDR;
L_TQS_P0_TAIL:
    sub.u32 %r39, %r37, %r17;
    add.u32 %r38, %r20, %r39;
L_TQS_P0_ADDR:
    @%p2 bra L_TQS_P0_PAGED;
    cvt.u64.u32 %rd25, %r38; shl.b64 %rd25, %rd25, 10;
    bra L_TQS_P0_PTR;
L_TQS_P0_PAGED:
    shr.u32 %r39, %r38, 6;
    and.b32 %r40, %r38, 63;
    cvt.u64.u32 %rd26, %r39; shl.b64 %rd26, %rd26, 2; add.u64 %rd26, %rd11, %rd26;
    ld.global.u32 %r39, [%rd26];
    cvt.u64.u32 %rd25, %r39; shl.b64 %rd25, %rd25, 16;
    cvt.u64.u32 %rd26, %r40; shl.b64 %rd26, %rd26, 10; add.u64 %rd25, %rd25, %rd26;
L_TQS_P0_PTR:
    add.u64 %rd26, %rd15, %rd25;
    add.u64 %rd27, %rd16, %rd25;
L_TQS_P0_CP:
    cp.async.cg.shared.global [%rd18 +   0], [%rd26 +   0], 16, %r44;
    cp.async.cg.shared.global [%rd18 + 128], [%rd26 + 128], 16, %r44;
    cp.async.cg.shared.global [%rd18 + 256], [%rd26 + 256], 16, %r44;
    cp.async.cg.shared.global [%rd18 + 384], [%rd26 + 384], 16, %r44;
    cp.async.cg.shared.global [%rd19 +   0], [%rd27 +   0], 16, %r44;
    cp.async.cg.shared.global [%rd19 + 128], [%rd27 + 128], 16, %r44;
    cp.async.cg.shared.global [%rd19 + 256], [%rd27 + 256], 16, %r44;
    cp.async.cg.shared.global [%rd19 + 384], [%rd27 + 384], 16, %r44;
    cp.async.commit_group;

    // 3. Pipelined main loop over [idx_start, idx_end) in chunks of 16
    mov.u32 %r36, %r49;
    mov.u32 %r45, 0;
L_TQS_LOOP:
    add.u32 %r46, %r36, 16;
    setp.lt.u32 %p3, %r46, %r50;
    @!%p3 bra L_TQS_WAIT_LAST;

    xor.b32 %r47, %r45, 1;
    mul.lo.u32 %r43, %r47, 8448;
    cvt.u64.u32 %rd28, %r43;
    add.u64 %rd29, %rd18, %rd28;
    add.u64 %rd30, %rd19, %rd28;

    add.u32 %r37, %r46, %r27;
    setp.lt.u32 %p4, %r37, %r50;
    selp.u32 %r44, 16, 0, %p4;
    mov.u64 %rd26, %rd15;
    mov.u64 %rd27, %rd16;
    @!%p4 bra L_TQS_NX_CP;
    setp.lt.u32 %p5, %r37, %r17;
    @!%p5 bra L_TQS_NX_TAIL;
    shr.u32 %r39, %r37, 2;
    and.b32 %r40, %r37, 3;
    mov.u32 %r41, %r39;
    @%p1 cvt.u64.u32 %rd25, %r39;
    @%p1 shl.b64 %rd25, %rd25, 2;
    @%p1 add.u64 %rd25, %rd12, %rd25;
    @%p1 ld.global.u32 %r41, [%rd25];
    shl.b32 %r38, %r41, 2; add.u32 %r38, %r38, %r40;
    bra L_TQS_NX_ADDR;
L_TQS_NX_TAIL:
    sub.u32 %r39, %r37, %r17;
    add.u32 %r38, %r20, %r39;
L_TQS_NX_ADDR:
    @%p2 bra L_TQS_NX_PAGED;
    cvt.u64.u32 %rd25, %r38; shl.b64 %rd25, %rd25, 10;
    bra L_TQS_NX_PTR;
L_TQS_NX_PAGED:
    shr.u32 %r39, %r38, 6;
    and.b32 %r40, %r38, 63;
    cvt.u64.u32 %rd26, %r39; shl.b64 %rd26, %rd26, 2; add.u64 %rd26, %rd11, %rd26;
    ld.global.u32 %r39, [%rd26];
    cvt.u64.u32 %rd25, %r39; shl.b64 %rd25, %rd25, 16;
    cvt.u64.u32 %rd26, %r40; shl.b64 %rd26, %rd26, 10; add.u64 %rd25, %rd25, %rd26;
L_TQS_NX_PTR:
    add.u64 %rd26, %rd15, %rd25;
    add.u64 %rd27, %rd16, %rd25;
L_TQS_NX_CP:
    cp.async.cg.shared.global [%rd29 +   0], [%rd26 +   0], 16, %r44;
    cp.async.cg.shared.global [%rd29 + 128], [%rd26 + 128], 16, %r44;
    cp.async.cg.shared.global [%rd29 + 256], [%rd26 + 256], 16, %r44;
    cp.async.cg.shared.global [%rd29 + 384], [%rd26 + 384], 16, %r44;
    cp.async.cg.shared.global [%rd30 +   0], [%rd27 +   0], 16, %r44;
    cp.async.cg.shared.global [%rd30 + 128], [%rd27 + 128], 16, %r44;
    cp.async.cg.shared.global [%rd30 + 256], [%rd27 + 256], 16, %r44;
    cp.async.cg.shared.global [%rd30 + 384], [%rd27 + 384], 16, %r44;
    cp.async.commit_group;
    cp.async.wait_group 1;
    bra L_TQS_KV_READY;

L_TQS_WAIT_LAST:
    cp.async.wait_group 0;

L_TQS_KV_READY:
    bar.sync 0;

    mul.lo.u32 %r43, %r45, 8448;
    cvt.u64.u32 %rd28, %r43;
    add.u64 %rd31, %rd20, %rd28;
    add.u64 %rd32, %rd21, %rd28;

    mov.f32 %fs0, 0.0; mov.f32 %fs1, 0.0; mov.f32 %fs2, 0.0; mov.f32 %fs3, 0.0;
    ld.shared.b32 %ra0, [%rd31 +    0]; ld.shared.b32 %ra1, [%rd31 + 4224];
    ld.shared.b32 %ra2, [%rd31 +   16]; ld.shared.b32 %ra3, [%rd31 + 4240];
    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%fs0,%fs1,%fs2,%fs3}, {%ra0,%ra1,%ra2,%ra3}, {%qb0,%qb1}, {%fs0,%fs1,%fs2,%fs3};
    ld.shared.b32 %ra0, [%rd31 +   32]; ld.shared.b32 %ra1, [%rd31 + 4256];
    ld.shared.b32 %ra2, [%rd31 +   48]; ld.shared.b32 %ra3, [%rd31 + 4272];
    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%fs0,%fs1,%fs2,%fs3}, {%ra0,%ra1,%ra2,%ra3}, {%qb2,%qb3}, {%fs0,%fs1,%fs2,%fs3};
    ld.shared.b32 %ra0, [%rd31 +   64]; ld.shared.b32 %ra1, [%rd31 + 4288];
    ld.shared.b32 %ra2, [%rd31 +   80]; ld.shared.b32 %ra3, [%rd31 + 4304];
    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%fs0,%fs1,%fs2,%fs3}, {%ra0,%ra1,%ra2,%ra3}, {%qb4,%qb5}, {%fs0,%fs1,%fs2,%fs3};
    ld.shared.b32 %ra0, [%rd31 +   96]; ld.shared.b32 %ra1, [%rd31 + 4320];
    ld.shared.b32 %ra2, [%rd31 +  112]; ld.shared.b32 %ra3, [%rd31 + 4336];
    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%fs0,%fs1,%fs2,%fs3}, {%ra0,%ra1,%ra2,%ra3}, {%qb6,%qb7}, {%fs0,%fs1,%fs2,%fs3};

    st.shared.f32 [%rd22 +   0], %fs0;
    st.shared.f32 [%rd22 +   4], %fs1;
    st.shared.f32 [%rd22 + 256], %fs2;
    st.shared.f32 [%rd22 + 260], %fs3;
    bar.sync 0;

    ld.shared.f32 %ft0, [%rd23 +    0]; ld.shared.f32 %ft1, [%rd23 +  512]; add.rn.f32 %ft0, %ft0, %ft1;
    ld.shared.f32 %ft2, [%rd23 + 1024]; ld.shared.f32 %ft3, [%rd23 + 1536]; add.rn.f32 %ft2, %ft2, %ft3;
    add.rn.f32 %fp0, %ft0, %ft2;
    ld.shared.f32 %ft0, [%rd23 +   32]; ld.shared.f32 %ft1, [%rd23 +  544]; add.rn.f32 %ft0, %ft0, %ft1;
    ld.shared.f32 %ft2, [%rd23 + 1056]; ld.shared.f32 %ft3, [%rd23 + 1568]; add.rn.f32 %ft2, %ft2, %ft3;
    add.rn.f32 %fp1, %ft0, %ft2;
    ld.shared.f32 %ft0, [%rd23 +  256]; ld.shared.f32 %ft1, [%rd23 +  768]; add.rn.f32 %ft0, %ft0, %ft1;
    ld.shared.f32 %ft2, [%rd23 + 1280]; ld.shared.f32 %ft3, [%rd23 + 1792]; add.rn.f32 %ft2, %ft2, %ft3;
    add.rn.f32 %fp2, %ft0, %ft2;
    ld.shared.f32 %ft0, [%rd23 +  288]; ld.shared.f32 %ft1, [%rd23 +  800]; add.rn.f32 %ft0, %ft0, %ft1;
    ld.shared.f32 %ft2, [%rd23 + 1312]; ld.shared.f32 %ft3, [%rd23 + 1824]; add.rn.f32 %ft2, %ft2, %ft3;
    add.rn.f32 %fp3, %ft0, %ft2;

    shl.b32 %r37, %r4, 1; add.u32 %r37, %r36, %r37;
    mov.f32 %ft7, 0fF149F2CA;
    setp.lt.u32 %p5, %r37, %r50; selp.f32 %fp0, %fp0, %ft7, %p5;
    add.u32 %r38, %r37, 1; setp.lt.u32 %p6, %r38, %r50; selp.f32 %fp1, %fp1, %ft7, %p6;
    add.u32 %r39, %r37, 8; setp.lt.u32 %p7, %r39, %r50; selp.f32 %fp2, %fp2, %ft7, %p7;
    add.u32 %r40, %r37, 9; setp.lt.u32 %p8, %r40, %r50; selp.f32 %fp3, %fp3, %ft7, %p8;

    max.f32 %ft0, %fp0, %fp1; max.f32 %ft1, %fp2, %fp3; max.f32 %ft0, %ft0, %ft1;
    shfl.sync.bfly.b32 %ft1, %ft0, 2, 0x1f, 0xffffffff; max.f32 %ft0, %ft0, %ft1;
    shfl.sync.bfly.b32 %ft1, %ft0, 1, 0x1f, 0xffffffff; max.f32 %ft0, %ft0, %ft1;
    max.f32 %ft2, %fm, %ft0;
    sub.rn.f32 %fa, %fm, %ft2; mul.rn.f32 %fa, %fa, 0f3FB8AA3B; ex2.approx.f32 %fa, %fa;
    setp.le.f32 %p9, %ft2, 0fEF9A209B; selp.f32 %fa, 1.0, %fa, %p9;
    mov.f32 %fm, %ft2;

    sub.rn.f32 %fp0, %fp0, %fm; mul.rn.f32 %fp0, %fp0, 0f3FB8AA3B; ex2.approx.f32 %fp0, %fp0; selp.f32 %fp0, %fp0, 0.0, %p5;
    sub.rn.f32 %fp1, %fp1, %fm; mul.rn.f32 %fp1, %fp1, 0f3FB8AA3B; ex2.approx.f32 %fp1, %fp1; selp.f32 %fp1, %fp1, 0.0, %p6;
    sub.rn.f32 %fp2, %fp2, %fm; mul.rn.f32 %fp2, %fp2, 0f3FB8AA3B; ex2.approx.f32 %fp2, %fp2; selp.f32 %fp2, %fp2, 0.0, %p7;
    sub.rn.f32 %fp3, %fp3, %fm; mul.rn.f32 %fp3, %fp3, 0f3FB8AA3B; ex2.approx.f32 %fp3, %fp3; selp.f32 %fp3, %fp3, 0.0, %p8;

    add.rn.f32 %ft0, %fp0, %fp1; add.rn.f32 %ft1, %fp2, %fp3; add.rn.f32 %ft0, %ft0, %ft1;
    shfl.sync.bfly.b32 %ft1, %ft0, 2, 0x1f, 0xffffffff; add.rn.f32 %ft0, %ft0, %ft1;
    shfl.sync.bfly.b32 %ft1, %ft0, 1, 0x1f, 0xffffffff; add.rn.f32 %ft0, %ft0, %ft1;
    fma.rn.f32 %fl, %fl, %fa, %ft0;

    cvt.rn.bf16x2.f32 %pb0, %fp1, %fp0;
    cvt.rn.bf16x2.f32 %pb1, %fp3, %fp2;

    shfl.sync.idx.b32 %ft4, %fa, %r34, 0x1f, 0xffffffff;
    shfl.sync.idx.b32 %ft5, %fa, %r35, 0x1f, 0xffffffff;
    mul.rn.f32 %fo0,  %fo0,  %ft4; mul.rn.f32 %fo1,  %fo1,  %ft5; mul.rn.f32 %fo2,  %fo2,  %ft4; mul.rn.f32 %fo3,  %fo3,  %ft5;
    mul.rn.f32 %fo4,  %fo4,  %ft4; mul.rn.f32 %fo5,  %fo5,  %ft5; mul.rn.f32 %fo6,  %fo6,  %ft4; mul.rn.f32 %fo7,  %fo7,  %ft5;
    mul.rn.f32 %fo8,  %fo8,  %ft4; mul.rn.f32 %fo9,  %fo9,  %ft5; mul.rn.f32 %fo10, %fo10, %ft4; mul.rn.f32 %fo11, %fo11, %ft5;
    mul.rn.f32 %fo12, %fo12, %ft4; mul.rn.f32 %fo13, %fo13, %ft5; mul.rn.f32 %fo14, %fo14, %ft4; mul.rn.f32 %fo15, %fo15, %ft5;

    ld.shared.b16 %h0, [%rd32 +    0]; ld.shared.b16 %h1, [%rd32 +  528]; mov.b32 %ra0, {%h0, %h1};
    ld.shared.b16 %h2, [%rd32 +   16]; ld.shared.b16 %h3, [%rd32 +  544]; mov.b32 %ra1, {%h2, %h3};
    ld.shared.b16 %h4, [%rd32 + 4224]; ld.shared.b16 %h5, [%rd32 + 4752]; mov.b32 %ra2, {%h4, %h5};
    ld.shared.b16 %h6, [%rd32 + 4240]; ld.shared.b16 %h7, [%rd32 + 4768]; mov.b32 %ra3, {%h6, %h7};
    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%fo0,%fo1,%fo2,%fo3}, {%ra0,%ra1,%ra2,%ra3}, {%pb0,%pb1}, {%fo0,%fo1,%fo2,%fo3};

    ld.shared.b16 %h0, [%rd32 +   32]; ld.shared.b16 %h1, [%rd32 +  560]; mov.b32 %ra0, {%h0, %h1};
    ld.shared.b16 %h2, [%rd32 +   48]; ld.shared.b16 %h3, [%rd32 +  576]; mov.b32 %ra1, {%h2, %h3};
    ld.shared.b16 %h4, [%rd32 + 4256]; ld.shared.b16 %h5, [%rd32 + 4784]; mov.b32 %ra2, {%h4, %h5};
    ld.shared.b16 %h6, [%rd32 + 4272]; ld.shared.b16 %h7, [%rd32 + 4800]; mov.b32 %ra3, {%h6, %h7};
    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%fo4,%fo5,%fo6,%fo7}, {%ra0,%ra1,%ra2,%ra3}, {%pb0,%pb1}, {%fo4,%fo5,%fo6,%fo7};

    ld.shared.b16 %h0, [%rd32 +   64]; ld.shared.b16 %h1, [%rd32 +  592]; mov.b32 %ra0, {%h0, %h1};
    ld.shared.b16 %h2, [%rd32 +   80]; ld.shared.b16 %h3, [%rd32 +  608]; mov.b32 %ra1, {%h2, %h3};
    ld.shared.b16 %h4, [%rd32 + 4288]; ld.shared.b16 %h5, [%rd32 + 4816]; mov.b32 %ra2, {%h4, %h5};
    ld.shared.b16 %h6, [%rd32 + 4304]; ld.shared.b16 %h7, [%rd32 + 4832]; mov.b32 %ra3, {%h6, %h7};
    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%fo8,%fo9,%fo10,%fo11}, {%ra0,%ra1,%ra2,%ra3}, {%pb0,%pb1}, {%fo8,%fo9,%fo10,%fo11};

    ld.shared.b16 %h0, [%rd32 +   96]; ld.shared.b16 %h1, [%rd32 +  624]; mov.b32 %ra0, {%h0, %h1};
    ld.shared.b16 %h2, [%rd32 +  112]; ld.shared.b16 %h3, [%rd32 +  640]; mov.b32 %ra1, {%h2, %h3};
    ld.shared.b16 %h4, [%rd32 + 4320]; ld.shared.b16 %h5, [%rd32 + 4848]; mov.b32 %ra2, {%h4, %h5};
    ld.shared.b16 %h6, [%rd32 + 4336]; ld.shared.b16 %h7, [%rd32 + 4864]; mov.b32 %ra3, {%h6, %h7};
    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%fo12,%fo13,%fo14,%fo15}, {%ra0,%ra1,%ra2,%ra3}, {%pb0,%pb1}, {%fo12,%fo13,%fo14,%fo15};

    @!%p3 bra L_TQS_STORE;
    bar.sync 0;
    mov.u32 %r36, %r46;
    xor.b32 %r45, %r45, 1;
    bra L_TQS_LOOP;

L_TQS_STORE:
    // Write unnormalized O[8, 256] into part_o[(local_m*16 + q_h)*num_splits + split, d]
    shl.b32 %r37, %r5, 3; shl.b32 %r38, %r4, 1; add.u32 %r37, %r37, %r38; // qhe = kv_h*8 + tid_g*2
    shl.b32 %r38, %r6, 4; add.u32 %r38, %r38, %r37;                       // head_idx_e = local_m*16 + qhe
    mul.lo.u32 %r39, %r38, %r51; add.u32 %r39, %r39, %r48;                // slot_e
    cvt.u64.u32 %rd33, %r39; shl.b64 %rd33, %rd33, 10;                    // slot_e * 1024
    shl.b32 %r40, %r1, 6; add.u32 %r40, %r40, %r3;                        // d0 = w*64 + gid
    cvt.u64.u32 %rd34, %r40; shl.b64 %rd34, %rd34, 2;                     // d0 * 4
    add.u64 %rd33, %rd33, %rd34; add.u64 %rd33, %rd8, %rd33;              // &part_o[slot_e, d0]
    cvt.u64.u32 %rd35, %r51; shl.b64 %rd35, %rd35, 10;                    // num_splits * 1024
    add.u64 %rd34, %rd33, %rd35;                                          // &part_o[slot_o, d0]

    st.global.f32 [%rd33 +   0], %fo0;  st.global.f32 [%rd34 +   0], %fo1;
    st.global.f32 [%rd33 +  32], %fo2;  st.global.f32 [%rd34 +  32], %fo3;
    st.global.f32 [%rd33 +  64], %fo4;  st.global.f32 [%rd34 +  64], %fo5;
    st.global.f32 [%rd33 +  96], %fo6;  st.global.f32 [%rd34 +  96], %fo7;
    st.global.f32 [%rd33 + 128], %fo8;  st.global.f32 [%rd34 + 128], %fo9;
    st.global.f32 [%rd33 + 160], %fo10; st.global.f32 [%rd34 + 160], %fo11;
    st.global.f32 [%rd33 + 192], %fo12; st.global.f32 [%rd34 + 192], %fo13;
    st.global.f32 [%rd33 + 224], %fo14; st.global.f32 [%rd34 + 224], %fo15;

L_TQS_EMPTY:
    // Warp 0, tid_g == 0 (8 threads: gid = 0..7) writes (m, l) for q_h = kv_h*8 + gid
    setp.eq.u32 %p4, %r1, 0;
    setp.eq.u32 %p5, %r4, 0;
    and.pred %p4, %p4, %p5;
    @!%p4 bra L_TQS_EXIT;
    shl.b32 %r37, %r5, 3; add.u32 %r37, %r37, %r3;                        // q_h = kv_h*8 + gid
    shl.b32 %r38, %r6, 4; add.u32 %r38, %r38, %r37;                       // head_idx = local_m*16 + q_h
    mul.lo.u32 %r39, %r38, %r51; add.u32 %r39, %r39, %r48;                // slot_h
    cvt.u64.u32 %rd33, %r39; shl.b64 %rd33, %rd33, 3; add.u64 %rd33, %rd1, %rd33;
    st.global.f32 [%rd33 + 0], %fm;
    st.global.f32 [%rd33 + 4], %fl;
L_TQS_EXIT:
    ret;
}

// ============================================================================
// q4_qsa_prep_q_pool_k_paged_f32
//   S3b fused batched-decode QSA Q prep (ctaid.x in 0..3) + K pool/tail update
//   (ctaid.x == 4) in a single launch (Grid=(5, B), Block=128).
//   Replaces q4_qsa_prep_q + q4_qsa_pool_k_paged + q4_qsa_update_tail_paged
//   (-20 launches/step). 0-ULP bit-identical.
// ============================================================================
.visible .entry q4_qsa_prep_q_pool_k_paged_f32(
    .param .u64 p_qk_proj,
    .param .u64 p_raw_k_tail_base,
    .param .u64 p_qnorm_bf16,
    .param .u64 p_knorm_bf16,
    .param .u64 p_cos,
    .param .u64 p_sin,
    .param .u64 p_q_out,
    .param .u64 p_k_pool_bf16,
    .param .u64 p_block_tables,
    .param .u64 p_slot_ids,
    .param .u64 p_pos_arr,
    .param .u32 p_max_blocks,
    .param .f32 p_eps
)
{
    .shared .align 4 .f32 s_vec[128];
    .shared .align 4 .f32 s_warp[4];
    .reg .pred %p<6>;
    .reg .b16  %h<3>;
    .reg .u32  %r<24>;
    .reg .u64  %rd<18>;
    .reg .f32  %f<18>;

    ld.param.u64 %rd0,  [p_qk_proj];
    ld.param.u64 %rd1,  [p_raw_k_tail_base];
    ld.param.u64 %rd2,  [p_qnorm_bf16];
    ld.param.u64 %rd3,  [p_knorm_bf16];
    ld.param.u64 %rd4,  [p_cos];
    ld.param.u64 %rd5,  [p_sin];
    ld.param.u64 %rd6,  [p_q_out];
    ld.param.u64 %rd7,  [p_k_pool_bf16];
    ld.param.u64 %rd8,  [p_block_tables];
    ld.param.u64 %rd9,  [p_slot_ids];
    ld.param.u64 %rd10, [p_pos_arr];
    ld.param.u32 %r16,  [p_max_blocks];
    ld.param.f32 %f14,  [p_eps];

    mov.u32 %r1, %ctaid.x;         // 0..3 = Q head, 4 = K pool/tail
    mov.u32 %r2, %ctaid.y;         // bi in 0..B-1
    mov.u32 %r3, %tid.x;           // d in 0..127
    shr.u32 %r4, %r3, 5;           // warp 0..3
    and.b32 %r5, %r3, 31;          // lane 0..31

    cvt.u64.u32 %rd11, %r2; shl.b64 %rd11, %rd11, 2;
    add.u64 %rd12, %rd10, %rd11; ld.global.u32 %r7, [%rd12]; // cur_pos

    setp.eq.u32 %p0, %r1, 4;
    @%p0 bra L_QPFP_K;

    // --- Q path (ctaid.x in 0..3): exact q4_qsa_prep_q_f32 ---
    mul.lo.u32 %r8, %r2, 640; shl.b32 %r9, %r1, 7; add.u32 %r8, %r8, %r9; add.u32 %r8, %r8, %r3;
    cvt.u64.u32 %rd12, %r8; shl.b64 %rd12, %rd12, 2; add.u64 %rd12, %rd0, %rd12;
    ld.global.f32 %f0, [%rd12];

    mul.rn.f32 %f1, %f0, %f0;
    shfl.sync.bfly.b32 %f2, %f1, 16, 0x1f, 0xffffffff; add.rn.f32 %f1, %f1, %f2;
    shfl.sync.bfly.b32 %f2, %f1,  8, 0x1f, 0xffffffff; add.rn.f32 %f1, %f1, %f2;
    shfl.sync.bfly.b32 %f2, %f1,  4, 0x1f, 0xffffffff; add.rn.f32 %f1, %f1, %f2;
    shfl.sync.bfly.b32 %f2, %f1,  2, 0x1f, 0xffffffff; add.rn.f32 %f1, %f1, %f2;
    shfl.sync.bfly.b32 %f2, %f1,  1, 0x1f, 0xffffffff; add.rn.f32 %f1, %f1, %f2;
    setp.eq.u32 %p1, %r5, 0;
    mov.u64 %rd13, s_warp; cvt.u64.u32 %rd14, %r4; shl.b64 %rd14, %rd14, 2; add.u64 %rd13, %rd13, %rd14;
    @%p1 st.shared.f32 [%rd13], %f1;
    bar.sync 0;
    ld.shared.f32 %f1, [s_warp];     ld.shared.f32 %f2, [s_warp + 4];
    ld.shared.f32 %f3, [s_warp + 8]; ld.shared.f32 %f4, [s_warp + 12];
    add.rn.f32 %f1, %f1, %f2; add.rn.f32 %f3, %f3, %f4; add.rn.f32 %f1, %f1, %f3;
    mul.rn.f32 %f1, %f1, 0f3C000000; add.rn.f32 %f1, %f1, %f14; rsqrt.approx.f32 %f1, %f1;

    cvt.u64.u32 %rd13, %r3; shl.b64 %rd13, %rd13, 1; add.u64 %rd13, %rd2, %rd13;
    ld.global.nc.u16 %r10, [%rd13]; shl.b32 %r10, %r10, 16; mov.b32 %f5, %r10;
    add.rn.f32 %f5, %f5, 1.0; mul.rn.f32 %f0, %f0, %f1; mul.rn.f32 %f0, %f0, %f5;
    cvt.rn.bf16.f32 %h0, %f0; cvt.f32.bf16 %f0, %h0;

    mov.u64 %rd15, s_vec; cvt.u64.u32 %rd14, %r3; shl.b64 %rd14, %rd14, 2; add.u64 %rd15, %rd15, %rd14;
    st.shared.f32 [%rd15], %f0;
    bar.sync 0;

    setp.ge.u32 %p2, %r3, 32;
    @%p2 bra L_QPFP_Q_DONE;
    shl.b32 %r11, %r7, 5; add.u32 %r11, %r11, %r3;
    cvt.u64.u32 %rd14, %r11; shl.b64 %rd14, %rd14, 2;
    add.u64 %rd16, %rd4, %rd14; ld.global.nc.f32 %f6, [%rd16];
    add.u64 %rd16, %rd5, %rd14; ld.global.nc.f32 %f7, [%rd16];
    ld.shared.f32 %f8, [%rd15]; ld.shared.f32 %f9, [%rd15 + 128];
    mul.rn.f32 %f10, %f8, %f6; neg.f32 %f11, %f9; fma.rn.f32 %f10, %f11, %f7, %f10;
    mul.rn.f32 %f11, %f9, %f6; fma.rn.f32 %f11, %f8, %f7, %f11;
    cvt.rn.bf16.f32 %h0, %f10; cvt.f32.bf16 %f10, %h0;
    cvt.rn.bf16.f32 %h1, %f11; cvt.f32.bf16 %f11, %h1;
    st.shared.f32 [%rd15],       %f10;
    st.shared.f32 [%rd15 + 128], %f11;

L_QPFP_Q_DONE:
    bar.sync 0;
    ld.shared.f32 %f0, [%rd15];
    shl.b32 %r12, %r2, 9; shl.b32 %r13, %r1, 7; add.u32 %r12, %r12, %r13; add.u32 %r12, %r12, %r3;
    cvt.u64.u32 %rd16, %r12; shl.b64 %rd16, %rd16, 2; add.u64 %rd16, %rd6, %rd16;
    st.global.f32 [%rd16], %f0;
    ret;

    // --- K pool + tail path (ctaid.x == 4) ---
L_QPFP_K:
    add.u64 %rd12, %rd9, %rd11; ld.global.u32 %r20, [%rd12]; // sid
    cvt.u64.u32 %rd13, %r20; shl.b64 %rd13, %rd13, 11; add.u64 %rd1, %rd1, %rd13; // &raw_k_tail[sid, 0, 0]

    mul.lo.u32 %r8, %r2, 640; add.u32 %r8, %r8, 512; add.u32 %r8, %r8, %r3;
    cvt.u64.u32 %rd12, %r8; shl.b64 %rd12, %rd12, 2; add.u64 %rd12, %rd0, %rd12;
    ld.global.f32 %f3, [%rd12];    // current k_raw[bi, d]

    and.b32 %r9, %r7, 3;           // slot = cur_pos & 3
    setp.eq.u32 %p1, %r9, 3;
    @%p1 bra L_QPFP_K_POOL;

    // slot in 0..2: just append to raw_k_tail[sid, slot, d] and exit
    shl.b32 %r10, %r9, 7; add.u32 %r10, %r10, %r3;
    cvt.u64.u32 %rd14, %r10; shl.b64 %rd14, %rd14, 2; add.u64 %rd14, %rd1, %rd14;
    st.global.f32 [%rd14], %f3;
    ret;

L_QPFP_K_POOL:
    // slot == 3: pool raw_k_tail[0..2] + current %f3 into block b = cur_pos >> 2
    cvt.u64.u32 %rd14, %r3; shl.b64 %rd14, %rd14, 2; add.u64 %rd14, %rd1, %rd14;
    ld.global.f32 %f0, [%rd14 +    0];
    ld.global.f32 %f1, [%rd14 +  512];
    ld.global.f32 %f2, [%rd14 + 1024];

    add.rn.f32 %f0, %f0, %f1; add.rn.f32 %f2, %f2, %f3; add.rn.f32 %f0, %f0, %f2;
    mul.rn.f32 %f0, %f0, 0f3E800000;
    cvt.rn.bf16.f32 %h0, %f0; cvt.f32.bf16 %f0, %h0;

    mul.rn.f32 %f4, %f0, %f0;
    shfl.sync.bfly.b32 %f5, %f4, 16, 0x1f, 0xffffffff; add.rn.f32 %f4, %f4, %f5;
    shfl.sync.bfly.b32 %f5, %f4,  8, 0x1f, 0xffffffff; add.rn.f32 %f4, %f4, %f5;
    shfl.sync.bfly.b32 %f5, %f4,  4, 0x1f, 0xffffffff; add.rn.f32 %f4, %f4, %f5;
    shfl.sync.bfly.b32 %f5, %f4,  2, 0x1f, 0xffffffff; add.rn.f32 %f4, %f4, %f5;
    shfl.sync.bfly.b32 %f5, %f4,  1, 0x1f, 0xffffffff; add.rn.f32 %f4, %f4, %f5;
    setp.eq.u32 %p2, %r5, 0;
    mov.u64 %rd13, s_warp; cvt.u64.u32 %rd15, %r4; shl.b64 %rd15, %rd15, 2; add.u64 %rd13, %rd13, %rd15;
    @%p2 st.shared.f32 [%rd13], %f4;
    bar.sync 0;
    ld.shared.f32 %f4, [s_warp];     ld.shared.f32 %f5, [s_warp + 4];
    ld.shared.f32 %f6, [s_warp + 8]; ld.shared.f32 %f7, [s_warp + 12];
    add.rn.f32 %f4, %f4, %f5; add.rn.f32 %f6, %f6, %f7; add.rn.f32 %f4, %f4, %f6;
    mul.rn.f32 %f4, %f4, 0f3C000000; add.rn.f32 %f4, %f4, %f14; rsqrt.approx.f32 %f4, %f4;

    cvt.u64.u32 %rd13, %r3; shl.b64 %rd13, %rd13, 1; add.u64 %rd13, %rd3, %rd13;
    ld.global.nc.u16 %r13, [%rd13]; shl.b32 %r13, %r13, 16; mov.b32 %f5, %r13;
    add.rn.f32 %f5, %f5, 1.0; mul.rn.f32 %f0, %f0, %f4; mul.rn.f32 %f0, %f0, %f5;
    cvt.rn.bf16.f32 %h0, %f0; cvt.f32.bf16 %f0, %h0;

    mov.u64 %rd15, s_vec; cvt.u64.u32 %rd14, %r3; shl.b64 %rd14, %rd14, 2; add.u64 %rd15, %rd15, %rd14;
    st.shared.f32 [%rd15], %f0;
    bar.sync 0;

    shr.u32 %r6, %r7, 2;           // b = cur_pos >> 2
    shl.b32 %r10, %r6, 2;          // blk_tok_start = 4 * b
    setp.ge.u32 %p3, %r3, 32;
    @%p3 bra L_QPFP_K_ROPE_DONE;
    shl.b32 %r14, %r10, 5; add.u32 %r14, %r14, %r3;
    cvt.u64.u32 %rd14, %r14; shl.b64 %rd14, %rd14, 2;
    add.u64 %rd16, %rd4, %rd14; ld.global.nc.f32 %f8, [%rd16];
    add.u64 %rd16, %rd5, %rd14; ld.global.nc.f32 %f9, [%rd16];
    ld.shared.f32 %f10, [%rd15]; ld.shared.f32 %f11, [%rd15 + 128];
    mul.rn.f32 %f12, %f10, %f8; neg.f32 %f13, %f11; fma.rn.f32 %f12, %f13, %f9, %f12;
    mul.rn.f32 %f13, %f11, %f8; fma.rn.f32 %f13, %f10, %f9, %f13;
    st.shared.f32 [%rd15],       %f12;
    st.shared.f32 [%rd15 + 128], %f13;

L_QPFP_K_ROPE_DONE:
    bar.sync 0;
    ld.shared.f32 %f0, [%rd15];
    cvt.rn.bf16.f32 %h2, %f0;

    shr.u32 %r15, %r6, 4;
    and.b32 %r12, %r6, 15;
    mul.lo.u32 %r11, %r20, %r16; add.u32 %r11, %r11, %r15;
    cvt.u64.u32 %rd16, %r11; shl.b64 %rd16, %rd16, 2; add.u64 %rd16, %rd8, %rd16;
    ld.global.u32 %r13, [%rd16];
    cvt.u64.u32 %rd17, %r13; shl.b64 %rd17, %rd17, 12;
    cvt.u64.u32 %rd16, %r12; shl.b64 %rd16, %rd16, 8; add.u64 %rd17, %rd17, %rd16;
    cvt.u64.u32 %rd16, %r3;  shl.b64 %rd16, %rd16, 1; add.u64 %rd17, %rd17, %rd16;
    add.u64 %rd17, %rd7, %rd17;
    st.global.b16 [%rd17], %h2;
    ret;
}

// ============================================================================
// 13. q4_hmma_qsa_gqa_prefill_bq1_bkv32_bf16
//     1-warp (32-thread) BQ=1 BKV=32 HMMA (m16n8k16 BF16, sm_80+) Sparse GQA.
//     Zero bar.sync, zero 8-way union bloat: each CTA processes exactly one
//     query token (8 GQA heads) over its exact <=512 selected 4-token blocks
//     plus 0..3 causal tail tokens in strictly ascending order.
//     Ping-pong cp.async.ca overlaps K[t+1] with PV[t] and V[t] with QK[t].
//     Grid: (tile_m, 2, 1), Block: (32, 1, 1). Static SMEM: 36,864 B.
// ============================================================================
.visible .entry q4_hmma_qsa_gqa_prefill_bq1_bkv32_bf16(
    .param .u64 p_q,
    .param .u64 p_gate,
    .param .u64 p_k_cache,
    .param .u64 p_v_cache,
    .param .u64 p_block_tables,
    .param .u64 p_slot_ids,
    .param .u64 p_pos_arr,
    .param .u64 p_topk_idx,
    .param .u64 p_out,
    .param .u32 p_row_off,
    .param .u32 p_max_blocks,
    .param .u32 p_is_batched,
    .param .u32 p_topk
)
{
    .shared .align 16 .b8 s_q[4096];
    .shared .align 16 .b8 s_k[16384];
    .shared .align 16 .b8 s_v[16384];

    .reg .pred %p<12>;
    .reg .u32  %r<44>, %r_zero, %r_my_phys, %r_phys_nxt, %r_phys_cur, %r_sz, %r_base, %r_nb;
    .reg .b32  %qa<2>, %kb<8>, %vb<4>, %pa<4>, %hb<4>;
    .reg .u64  %rd<28>, %rd_q<4>, %rd_k<4>, %rd_v<4>, %rd_sk_e, %rd_sk_o, %rd_sv_e, %rd_sv_o;
    .reg .f32  %fo<64>, %fs<8>, %fd<2>, %fx<8>, %fm, %fl, %fmt, %fa, %flt, %fg<2>;

    ld.param.u64 %rd0,  [p_q];
    ld.param.u64 %rd1,  [p_gate];
    ld.param.u64 %rd2,  [p_k_cache];
    ld.param.u64 %rd3,  [p_v_cache];
    ld.param.u64 %rd4,  [p_block_tables];
    ld.param.u64 %rd5,  [p_slot_ids];
    ld.param.u64 %rd6,  [p_pos_arr];
    ld.param.u64 %rd7,  [p_topk_idx];
    ld.param.u64 %rd8,  [p_out];
    ld.param.u32 %r10,  [p_row_off];
    ld.param.u32 %r11,  [p_max_blocks];
    ld.param.u32 %r12,  [p_is_batched];
    ld.param.u32 %r13,  [p_topk];

    mov.u32 %r0, %tid.x;           // lane 0..31
    shr.u32 %r1, %r0, 2;           // gid 0..7
    and.b32 %r2, %r0, 3;           // tid_g 0..3
    and.b32 %r3, %r0, 7;           // c8 0..7
    shr.u32 %r4, %r0, 3;           // r0 0..3 (token within 4-tok QSA block)
    mov.u32 %r5, %ctaid.y;         // kv_h 0..1
    mov.u32 %r6, %ctaid.x;         // local_m
    add.u32 %r7, %r10, %r6;        // global_row = row_off + local_m
    mov.u32 %r_zero, 0;

    // Resolve cur_pos and sid
    setp.ne.u32 %p0, %r12, 0;      // is_batched
    selp.u32 %r8, %r7, 0, %p0;
    cvt.u64.u32 %rd9, %r8; shl.b64 %rd9, %rd9, 2;
    add.u64 %rd10, %rd6, %rd9; ld.global.u32 %r9, [%rd10];
    @!%p0 add.u32 %r9, %r9, %r7;   // cur_pos
    add.u32 %r14, %r9, 1;          // seq_len = cur_pos + 1
    shr.u32 %r15, %r14, 2;         // vis_blocks = seq_len / 4
    min.u32 %r16, %r15, %r13;      // n_sel = min(vis_blocks, topk)
    setp.gt.u32 %p1, %r15, %r13;   // is_sparse
    shl.b32 %r17, %r16, 2;         // n_sel_toks = n_sel * 4
    and.b32 %r18, %r14, 3;         // n_tail = seq_len % 4
    add.u32 %r19, %r17, %r18;      // n_total = n_sel*4 + n_tail
    shl.b32 %r20, %r15, 2;         // tail_tok_start = vis_blocks * 4

    setp.ne.u64 %p2, %rd4, 0;      // is_paged
    setp.ne.u64 %p10, %rd1, 0;     // has_gate
    mov.u32 %r21, 0;
    @%p2 add.u64 %rd10, %rd5, %rd9;
    @%p2 ld.global.u32 %r21, [%rd10];
    mul.lo.u32 %r22, %r21, %r11;
    cvt.u64.u32 %rd11, %r22; shl.b64 %rd11, %rd11, 2; add.u64 %rd11, %rd4, %rd11; // &bt[sid, 0]

    // topk_idx row ptr: p_topk_idx + local_m * topk * 4
    mul.lo.u32 %r22, %r6, %r13;
    cvt.u64.u32 %rd12, %r22; shl.b64 %rd12, %rd12, 2; add.u64 %rd12, %rd7, %rd12;

    // 1. Load Q[8, 256] * 0.0625 -> s_q[4 chunks x 8 rows x 64 BF16, 128B swizzled]
    //    sw_even = r0*128 + ((c8 ^ r0)*16); sw_odd = (r0+4)*128 + ((c8 ^ (r0^4))*16)
    xor.b32 %r23, %r3, %r4; shl.b32 %r23, %r23, 4; shl.b32 %r24, %r4, 7; add.u32 %r23, %r23, %r24; // sw_even
    xor.b32 %r25, %r4, 4; xor.b32 %r26, %r3, %r25; shl.b32 %r26, %r26, 4; add.u32 %r26, %r26, %r24; // sw_odd (within 4-row blk)
    add.u32 %r27, %r26, 512; // for s_q rows 4..7

    mov.u64 %rd13, s_q;
    cvt.u64.u32 %rd14, %r23; add.u64 %rd14, %rd13, %rd14; // s_q wr row r0 (0..3)
    cvt.u64.u32 %rd15, %r27; add.u64 %rd15, %rd13, %rd15; // s_q wr row r0+4 (4..7)

    // Q global base: (global_row*4096 + (kv_h*8 + r0)*256 + c8*8) * 4
    shl.b32 %r28, %r5, 3; add.u32 %r28, %r28, %r4;
    shl.b32 %r29, %r7, 12; shl.b32 %r28, %r28, 8; add.u32 %r29, %r29, %r28;
    shl.b32 %r28, %r3, 3; add.u32 %r29, %r29, %r28;
    cvt.u64.u32 %rd16, %r29; shl.b64 %rd16, %rd16, 2; add.u64 %rd16, %rd0, %rd16; // Q row r0
    add.u64 %rd17, %rd16, 4096;                                                   // Q row r0+4 (+4*256*4B)

    ld.global.v4.f32 {%fx0, %fx1, %fx2, %fx3}, [%rd16 +    0];
    ld.global.v4.f32 {%fx4, %fx5, %fx6, %fx7}, [%rd16 +   16];
    mul.rn.f32 %fx0, %fx0, 0f3D800000; mul.rn.f32 %fx1, %fx1, 0f3D800000; mul.rn.f32 %fx2, %fx2, 0f3D800000; mul.rn.f32 %fx3, %fx3, 0f3D800000;
    mul.rn.f32 %fx4, %fx4, 0f3D800000; mul.rn.f32 %fx5, %fx5, 0f3D800000; mul.rn.f32 %fx6, %fx6, 0f3D800000; mul.rn.f32 %fx7, %fx7, 0f3D800000;
    cvt.rn.bf16x2.f32 %hb0, %fx1, %fx0; cvt.rn.bf16x2.f32 %hb1, %fx3, %fx2; cvt.rn.bf16x2.f32 %hb2, %fx5, %fx4; cvt.rn.bf16x2.f32 %hb3, %fx7, %fx6;
    st.shared.v4.b32 [%rd14 +    0], {%hb0, %hb1, %hb2, %hb3};
    ld.global.v4.f32 {%fx0, %fx1, %fx2, %fx3}, [%rd17 +    0];
    ld.global.v4.f32 {%fx4, %fx5, %fx6, %fx7}, [%rd17 +   16];
    mul.rn.f32 %fx0, %fx0, 0f3D800000; mul.rn.f32 %fx1, %fx1, 0f3D800000; mul.rn.f32 %fx2, %fx2, 0f3D800000; mul.rn.f32 %fx3, %fx3, 0f3D800000;
    mul.rn.f32 %fx4, %fx4, 0f3D800000; mul.rn.f32 %fx5, %fx5, 0f3D800000; mul.rn.f32 %fx6, %fx6, 0f3D800000; mul.rn.f32 %fx7, %fx7, 0f3D800000;
    cvt.rn.bf16x2.f32 %hb0, %fx1, %fx0; cvt.rn.bf16x2.f32 %hb1, %fx3, %fx2; cvt.rn.bf16x2.f32 %hb2, %fx5, %fx4; cvt.rn.bf16x2.f32 %hb3, %fx7, %fx6;
    st.shared.v4.b32 [%rd15 +    0], {%hb0, %hb1, %hb2, %hb3};
    ld.global.v4.f32 {%fx0, %fx1, %fx2, %fx3}, [%rd16 +  256];
    ld.global.v4.f32 {%fx4, %fx5, %fx6, %fx7}, [%rd16 +  272];
    mul.rn.f32 %fx0, %fx0, 0f3D800000; mul.rn.f32 %fx1, %fx1, 0f3D800000; mul.rn.f32 %fx2, %fx2, 0f3D800000; mul.rn.f32 %fx3, %fx3, 0f3D800000;
    mul.rn.f32 %fx4, %fx4, 0f3D800000; mul.rn.f32 %fx5, %fx5, 0f3D800000; mul.rn.f32 %fx6, %fx6, 0f3D800000; mul.rn.f32 %fx7, %fx7, 0f3D800000;
    cvt.rn.bf16x2.f32 %hb0, %fx1, %fx0; cvt.rn.bf16x2.f32 %hb1, %fx3, %fx2; cvt.rn.bf16x2.f32 %hb2, %fx5, %fx4; cvt.rn.bf16x2.f32 %hb3, %fx7, %fx6;
    st.shared.v4.b32 [%rd14 + 1024], {%hb0, %hb1, %hb2, %hb3};
    ld.global.v4.f32 {%fx0, %fx1, %fx2, %fx3}, [%rd17 +  256];
    ld.global.v4.f32 {%fx4, %fx5, %fx6, %fx7}, [%rd17 +  272];
    mul.rn.f32 %fx0, %fx0, 0f3D800000; mul.rn.f32 %fx1, %fx1, 0f3D800000; mul.rn.f32 %fx2, %fx2, 0f3D800000; mul.rn.f32 %fx3, %fx3, 0f3D800000;
    mul.rn.f32 %fx4, %fx4, 0f3D800000; mul.rn.f32 %fx5, %fx5, 0f3D800000; mul.rn.f32 %fx6, %fx6, 0f3D800000; mul.rn.f32 %fx7, %fx7, 0f3D800000;
    cvt.rn.bf16x2.f32 %hb0, %fx1, %fx0; cvt.rn.bf16x2.f32 %hb1, %fx3, %fx2; cvt.rn.bf16x2.f32 %hb2, %fx5, %fx4; cvt.rn.bf16x2.f32 %hb3, %fx7, %fx6;
    st.shared.v4.b32 [%rd15 + 1024], {%hb0, %hb1, %hb2, %hb3};
    ld.global.v4.f32 {%fx0, %fx1, %fx2, %fx3}, [%rd16 +  512];
    ld.global.v4.f32 {%fx4, %fx5, %fx6, %fx7}, [%rd16 +  528];
    mul.rn.f32 %fx0, %fx0, 0f3D800000; mul.rn.f32 %fx1, %fx1, 0f3D800000; mul.rn.f32 %fx2, %fx2, 0f3D800000; mul.rn.f32 %fx3, %fx3, 0f3D800000;
    mul.rn.f32 %fx4, %fx4, 0f3D800000; mul.rn.f32 %fx5, %fx5, 0f3D800000; mul.rn.f32 %fx6, %fx6, 0f3D800000; mul.rn.f32 %fx7, %fx7, 0f3D800000;
    cvt.rn.bf16x2.f32 %hb0, %fx1, %fx0; cvt.rn.bf16x2.f32 %hb1, %fx3, %fx2; cvt.rn.bf16x2.f32 %hb2, %fx5, %fx4; cvt.rn.bf16x2.f32 %hb3, %fx7, %fx6;
    st.shared.v4.b32 [%rd14 + 2048], {%hb0, %hb1, %hb2, %hb3};
    ld.global.v4.f32 {%fx0, %fx1, %fx2, %fx3}, [%rd17 +  512];
    ld.global.v4.f32 {%fx4, %fx5, %fx6, %fx7}, [%rd17 +  528];
    mul.rn.f32 %fx0, %fx0, 0f3D800000; mul.rn.f32 %fx1, %fx1, 0f3D800000; mul.rn.f32 %fx2, %fx2, 0f3D800000; mul.rn.f32 %fx3, %fx3, 0f3D800000;
    mul.rn.f32 %fx4, %fx4, 0f3D800000; mul.rn.f32 %fx5, %fx5, 0f3D800000; mul.rn.f32 %fx6, %fx6, 0f3D800000; mul.rn.f32 %fx7, %fx7, 0f3D800000;
    cvt.rn.bf16x2.f32 %hb0, %fx1, %fx0; cvt.rn.bf16x2.f32 %hb1, %fx3, %fx2; cvt.rn.bf16x2.f32 %hb2, %fx5, %fx4; cvt.rn.bf16x2.f32 %hb3, %fx7, %fx6;
    st.shared.v4.b32 [%rd15 + 2048], {%hb0, %hb1, %hb2, %hb3};
    ld.global.v4.f32 {%fx0, %fx1, %fx2, %fx3}, [%rd16 +  768];
    ld.global.v4.f32 {%fx4, %fx5, %fx6, %fx7}, [%rd16 +  784];
    mul.rn.f32 %fx0, %fx0, 0f3D800000; mul.rn.f32 %fx1, %fx1, 0f3D800000; mul.rn.f32 %fx2, %fx2, 0f3D800000; mul.rn.f32 %fx3, %fx3, 0f3D800000;
    mul.rn.f32 %fx4, %fx4, 0f3D800000; mul.rn.f32 %fx5, %fx5, 0f3D800000; mul.rn.f32 %fx6, %fx6, 0f3D800000; mul.rn.f32 %fx7, %fx7, 0f3D800000;
    cvt.rn.bf16x2.f32 %hb0, %fx1, %fx0; cvt.rn.bf16x2.f32 %hb1, %fx3, %fx2; cvt.rn.bf16x2.f32 %hb2, %fx5, %fx4; cvt.rn.bf16x2.f32 %hb3, %fx7, %fx6;
    st.shared.v4.b32 [%rd14 + 3072], {%hb0, %hb1, %hb2, %hb3};
    ld.global.v4.f32 {%fx0, %fx1, %fx2, %fx3}, [%rd17 +  768];
    ld.global.v4.f32 {%fx4, %fx5, %fx6, %fx7}, [%rd17 +  784];
    mul.rn.f32 %fx0, %fx0, 0f3D800000; mul.rn.f32 %fx1, %fx1, 0f3D800000; mul.rn.f32 %fx2, %fx2, 0f3D800000; mul.rn.f32 %fx3, %fx3, 0f3D800000;
    mul.rn.f32 %fx4, %fx4, 0f3D800000; mul.rn.f32 %fx5, %fx5, 0f3D800000; mul.rn.f32 %fx6, %fx6, 0f3D800000; mul.rn.f32 %fx7, %fx7, 0f3D800000;
    cvt.rn.bf16x2.f32 %hb0, %fx1, %fx0; cvt.rn.bf16x2.f32 %hb1, %fx3, %fx2; cvt.rn.bf16x2.f32 %hb2, %fx5, %fx4; cvt.rn.bf16x2.f32 %hb3, %fx7, %fx6;
    st.shared.v4.b32 [%rd15 + 3072], {%hb0, %hb1, %hb2, %hb3};

    // 2. Precompute KV global bases and SMEM write / ldmatrix read pointers
    shl.b32 %r28, %r5, 9; shl.b32 %r29, %r3, 4; add.u32 %r28, %r28, %r29; // kv_h*512 + c8*16
    cvt.u64.u32 %rd18, %r28;
    add.u64 %rd19, %rd2, %rd18;    // k_base + kv_h*512 + c8*16
    add.u64 %rd20, %rd3, %rd18;    // v_base + kv_h*512 + c8*16

    mov.u64 %rd21, s_k;
    mov.u64 %rd22, s_v;
    cvt.u64.u32 %rd23, %r23;       // sw_even
    cvt.u64.u32 %rd24, %r26;       // sw_odd
    add.u64 %rd_sk_e, %rd21, %rd23;
    add.u64 %rd_sk_o, %rd21, %rd24;
    add.u64 %rd_sv_e, %rd22, %rd23;
    add.u64 %rd_sv_o, %rd22, %rd24;

    // ldmatrix Q pointers (%rd_q0..%rd_q3) for ks = 0..3:
    //   threads 0..7: row = c8, c8_slot = 2*ks; threads 8..15: row = c8, c8_slot = 2*ks+1
    and.b32 %r28, %r4, 1;          // (tid >> 3) & 1
    xor.b32 %r29, %r28, %r3;       // base_sw = ((tid>>3)&1) ^ (tid&7)
    shl.b32 %r30, %r3, 7;          // (tid&7) * 128

    xor.b32 %r31, %r29, 0; shl.b32 %r31, %r31, 4; add.u32 %r31, %r31, %r30; cvt.u64.u32 %rd25, %r31; add.u64 %rd_q0, %rd13, %rd25;
    xor.b32 %r31, %r29, 2; shl.b32 %r31, %r31, 4; add.u32 %r31, %r31, %r30; cvt.u64.u32 %rd25, %r31; add.u64 %rd_q1, %rd13, %rd25;
    xor.b32 %r31, %r29, 4; shl.b32 %r31, %r31, 4; add.u32 %r31, %r31, %r30; cvt.u64.u32 %rd25, %r31; add.u64 %rd_q2, %rd13, %rd25;
    xor.b32 %r31, %r29, 6; shl.b32 %r31, %r31, 4; add.u32 %r31, %r31, %r30; cvt.u64.u32 %rd25, %r31; add.u64 %rd_q3, %rd13, %rd25;
    // ldmatrix K pointers (%rd_k0..%rd_k3) for ks = 0..3 (nt=0..1; nt=2..3 is +2048B):
    //   row_local = (tid&7) + ((tid&16)>>1) -> rows 0..7 (t0..15), 8..15 (t16..31)
    and.b32 %r32, %r0, 16; shr.u32 %r32, %r32, 1; add.u32 %r32, %r3, %r32; shl.b32 %r32, %r32, 7;

    xor.b32 %r31, %r29, 0; shl.b32 %r31, %r31, 4; add.u32 %r31, %r31, %r32; cvt.u64.u32 %rd25, %r31; add.u64 %rd_k0, %rd21, %rd25;
    xor.b32 %r31, %r29, 2; shl.b32 %r31, %r31, 4; add.u32 %r31, %r31, %r32; cvt.u64.u32 %rd25, %r31; add.u64 %rd_k1, %rd21, %rd25;
    xor.b32 %r31, %r29, 4; shl.b32 %r31, %r31, 4; add.u32 %r31, %r31, %r32; cvt.u64.u32 %rd25, %r31; add.u64 %rd_k2, %rd21, %rd25;
    xor.b32 %r31, %r29, 6; shl.b32 %r31, %r31, 4; add.u32 %r31, %r31, %r32; cvt.u64.u32 %rd25, %r31; add.u64 %rd_k3, %rd21, %rd25;
    // ldmatrix.trans V pointers (%rd_v0..%rd_v3) for cp = 0,2,4,6 (vk=0; vk=1 is +2048B):
    //   v_row = (tid&7) + (tid&8) -> rows 0..7 (t0..7,16..23), 8..15 (t8..15,24..31)
    //   v_c8  = cp + ((tid>>4)&1) -> cp (t0..15), cp+1 (t16..31)
    and.b32 %r33, %r0, 8; add.u32 %r33, %r3, %r33; shl.b32 %r33, %r33, 7;
    shr.u32 %r34, %r0, 4; and.b32 %r34, %r34, 1; xor.b32 %r34, %r34, %r3; // ((tid>>4)&1) ^ (tid&7)

    xor.b32 %r31, %r34, 0; shl.b32 %r31, %r31, 4; add.u32 %r31, %r31, %r33; cvt.u64.u32 %rd25, %r31; add.u64 %rd_v0, %rd22, %rd25;
    xor.b32 %r31, %r34, 2; shl.b32 %r31, %r31, 4; add.u32 %r31, %r31, %r33; cvt.u64.u32 %rd25, %r31; add.u64 %rd_v1, %rd22, %rd25;
    xor.b32 %r31, %r34, 4; shl.b32 %r31, %r31, 4; add.u32 %r31, %r31, %r33; cvt.u64.u32 %rd25, %r31; add.u64 %rd_v2, %rd22, %rd25;
    xor.b32 %r31, %r34, 6; shl.b32 %r31, %r31, 4; add.u32 %r31, %r31, %r33; cvt.u64.u32 %rd25, %r31; add.u64 %rd_v3, %rd22, %rd25;
    mov.f32 %fm, 0fF149F2CA;
    mov.f32 %fl, 0.0;
    mov.f32 %fo0, 0.0; mov.f32 %fo1, 0.0; mov.f32 %fo2, 0.0; mov.f32 %fo3, 0.0;
    mov.f32 %fo4, 0.0; mov.f32 %fo5, 0.0; mov.f32 %fo6, 0.0; mov.f32 %fo7, 0.0;
    mov.f32 %fo8, 0.0; mov.f32 %fo9, 0.0; mov.f32 %fo10, 0.0; mov.f32 %fo11, 0.0;
    mov.f32 %fo12, 0.0; mov.f32 %fo13, 0.0; mov.f32 %fo14, 0.0; mov.f32 %fo15, 0.0;
    mov.f32 %fo16, 0.0; mov.f32 %fo17, 0.0; mov.f32 %fo18, 0.0; mov.f32 %fo19, 0.0;
    mov.f32 %fo20, 0.0; mov.f32 %fo21, 0.0; mov.f32 %fo22, 0.0; mov.f32 %fo23, 0.0;
    mov.f32 %fo24, 0.0; mov.f32 %fo25, 0.0; mov.f32 %fo26, 0.0; mov.f32 %fo27, 0.0;
    mov.f32 %fo28, 0.0; mov.f32 %fo29, 0.0; mov.f32 %fo30, 0.0; mov.f32 %fo31, 0.0;
    mov.f32 %fo32, 0.0; mov.f32 %fo33, 0.0; mov.f32 %fo34, 0.0; mov.f32 %fo35, 0.0;
    mov.f32 %fo36, 0.0; mov.f32 %fo37, 0.0; mov.f32 %fo38, 0.0; mov.f32 %fo39, 0.0;
    mov.f32 %fo40, 0.0; mov.f32 %fo41, 0.0; mov.f32 %fo42, 0.0; mov.f32 %fo43, 0.0;
    mov.f32 %fo44, 0.0; mov.f32 %fo45, 0.0; mov.f32 %fo46, 0.0; mov.f32 %fo47, 0.0;
    mov.f32 %fo48, 0.0; mov.f32 %fo49, 0.0; mov.f32 %fo50, 0.0; mov.f32 %fo51, 0.0;
    mov.f32 %fo52, 0.0; mov.f32 %fo53, 0.0; mov.f32 %fo54, 0.0; mov.f32 %fo55, 0.0;
    mov.f32 %fo56, 0.0; mov.f32 %fo57, 0.0; mov.f32 %fo58, 0.0; mov.f32 %fo59, 0.0;
    mov.f32 %fo60, 0.0; mov.f32 %fo61, 0.0; mov.f32 %fo62, 0.0; mov.f32 %fo63, 0.0;

    setp.eq.u32 %p3, %r19, 0;
    @%p3 bra L_B1_EPI;

    setp.lt.u32 %p11, %r0, 8;      // lanes 0..7 resolve the 8 block addresses per BKV=32 tile
    mov.u32 %r_base, 0;

    // Helper: resolve 8 physical block token bases into %r_my_phys for %r_base = 0
    mov.u32 %r_my_phys, 0;
    @!%p11 bra L_B1_P0_CPK;
    mov.u32 %r35, %r0;             // t_blk = (0 >> 2) + lane
    setp.lt.u32 %p4, %r35, %r16;   // t_blk < n_sel
    setp.eq.u32 %p5, %r35, %r16;   // t_blk == n_sel
    setp.gt.u32 %p6, %r18, 0;      // n_tail > 0
    and.pred %p5, %p5, %p6;
    or.pred %p6, %p4, %p5;
    @!%p6 bra L_B1_P0_CPK;
    mov.u32 %r36, %r20;            // default tail_tok_start
    @!%p4 bra L_B1_P0_ADR;
    mov.u32 %r37, %r35;
    @%p1 cvt.u64.u32 %rd25, %r35;
    @%p1 shl.b64 %rd25, %rd25, 2;
    @%p1 add.u64 %rd25, %rd12, %rd25;
    @%p1 ld.global.u32 %r37, [%rd25];
    shl.b32 %r36, %r37, 2;         // tok0 = blk_id * 4
L_B1_P0_ADR:
    mov.u32 %r_my_phys, %r36;
    @!%p2 bra L_B1_P0_CPK;
    shr.u32 %r37, %r36, 6;
    and.b32 %r38, %r36, 63;
    cvt.u64.u32 %rd25, %r37; shl.b64 %rd25, %rd25, 2; add.u64 %rd25, %rd11, %rd25;
    ld.global.u32 %r37, [%rd25];
    shl.b32 %r37, %r37, 6; or.b32 %r_my_phys, %r37, %r38;
L_B1_P0_CPK:
    // Prologue: issue cp.async K[0] -> s_k (8 blocks x 4 chunks)

    shfl.sync.idx.b32 %r_phys_cur, %r_my_phys, 0, 0x1f, 0xffffffff;
    add.u32 %r39, %r_base, 0; add.u32 %r39, %r39, %r4; setp.lt.u32 %p4, %r39, %r19; selp.u32 %r_sz, 16, 0, %p4;
    add.u32 %r40, %r_phys_cur, %r4; cvt.u64.u32 %rd26, %r40; shl.b64 %rd26, %rd26, 10; add.u64 %rd26, %rd19, %rd26;
    cp.async.ca.shared.global [%rd_sk_e +     0], [%rd26 +   0], 16, %r_sz;
    cp.async.ca.shared.global [%rd_sk_e +  4096], [%rd26 + 128], 16, %r_sz;
    cp.async.ca.shared.global [%rd_sk_e +  8192], [%rd26 + 256], 16, %r_sz;
    cp.async.ca.shared.global [%rd_sk_e + 12288], [%rd26 + 384], 16, %r_sz;
    shfl.sync.idx.b32 %r_phys_cur, %r_my_phys, 1, 0x1f, 0xffffffff;
    add.u32 %r39, %r_base, 4; add.u32 %r39, %r39, %r4; setp.lt.u32 %p4, %r39, %r19; selp.u32 %r_sz, 16, 0, %p4;
    add.u32 %r40, %r_phys_cur, %r4; cvt.u64.u32 %rd26, %r40; shl.b64 %rd26, %rd26, 10; add.u64 %rd26, %rd19, %rd26;
    cp.async.ca.shared.global [%rd_sk_o +   512], [%rd26 +   0], 16, %r_sz;
    cp.async.ca.shared.global [%rd_sk_o +  4608], [%rd26 + 128], 16, %r_sz;
    cp.async.ca.shared.global [%rd_sk_o +  8704], [%rd26 + 256], 16, %r_sz;
    cp.async.ca.shared.global [%rd_sk_o + 12800], [%rd26 + 384], 16, %r_sz;
    shfl.sync.idx.b32 %r_phys_cur, %r_my_phys, 2, 0x1f, 0xffffffff;
    add.u32 %r39, %r_base, 8; add.u32 %r39, %r39, %r4; setp.lt.u32 %p4, %r39, %r19; selp.u32 %r_sz, 16, 0, %p4;
    add.u32 %r40, %r_phys_cur, %r4; cvt.u64.u32 %rd26, %r40; shl.b64 %rd26, %rd26, 10; add.u64 %rd26, %rd19, %rd26;
    cp.async.ca.shared.global [%rd_sk_e +  1024], [%rd26 +   0], 16, %r_sz;
    cp.async.ca.shared.global [%rd_sk_e +  5120], [%rd26 + 128], 16, %r_sz;
    cp.async.ca.shared.global [%rd_sk_e +  9216], [%rd26 + 256], 16, %r_sz;
    cp.async.ca.shared.global [%rd_sk_e + 13312], [%rd26 + 384], 16, %r_sz;
    shfl.sync.idx.b32 %r_phys_cur, %r_my_phys, 3, 0x1f, 0xffffffff;
    add.u32 %r39, %r_base, 12; add.u32 %r39, %r39, %r4; setp.lt.u32 %p4, %r39, %r19; selp.u32 %r_sz, 16, 0, %p4;
    add.u32 %r40, %r_phys_cur, %r4; cvt.u64.u32 %rd26, %r40; shl.b64 %rd26, %rd26, 10; add.u64 %rd26, %rd19, %rd26;
    cp.async.ca.shared.global [%rd_sk_o +  1536], [%rd26 +   0], 16, %r_sz;
    cp.async.ca.shared.global [%rd_sk_o +  5632], [%rd26 + 128], 16, %r_sz;
    cp.async.ca.shared.global [%rd_sk_o +  9728], [%rd26 + 256], 16, %r_sz;
    cp.async.ca.shared.global [%rd_sk_o + 13824], [%rd26 + 384], 16, %r_sz;
    shfl.sync.idx.b32 %r_phys_cur, %r_my_phys, 4, 0x1f, 0xffffffff;
    add.u32 %r39, %r_base, 16; add.u32 %r39, %r39, %r4; setp.lt.u32 %p4, %r39, %r19; selp.u32 %r_sz, 16, 0, %p4;
    add.u32 %r40, %r_phys_cur, %r4; cvt.u64.u32 %rd26, %r40; shl.b64 %rd26, %rd26, 10; add.u64 %rd26, %rd19, %rd26;
    cp.async.ca.shared.global [%rd_sk_e +  2048], [%rd26 +   0], 16, %r_sz;
    cp.async.ca.shared.global [%rd_sk_e +  6144], [%rd26 + 128], 16, %r_sz;
    cp.async.ca.shared.global [%rd_sk_e + 10240], [%rd26 + 256], 16, %r_sz;
    cp.async.ca.shared.global [%rd_sk_e + 14336], [%rd26 + 384], 16, %r_sz;
    shfl.sync.idx.b32 %r_phys_cur, %r_my_phys, 5, 0x1f, 0xffffffff;
    add.u32 %r39, %r_base, 20; add.u32 %r39, %r39, %r4; setp.lt.u32 %p4, %r39, %r19; selp.u32 %r_sz, 16, 0, %p4;
    add.u32 %r40, %r_phys_cur, %r4; cvt.u64.u32 %rd26, %r40; shl.b64 %rd26, %rd26, 10; add.u64 %rd26, %rd19, %rd26;
    cp.async.ca.shared.global [%rd_sk_o +  2560], [%rd26 +   0], 16, %r_sz;
    cp.async.ca.shared.global [%rd_sk_o +  6656], [%rd26 + 128], 16, %r_sz;
    cp.async.ca.shared.global [%rd_sk_o + 10752], [%rd26 + 256], 16, %r_sz;
    cp.async.ca.shared.global [%rd_sk_o + 14848], [%rd26 + 384], 16, %r_sz;
    shfl.sync.idx.b32 %r_phys_cur, %r_my_phys, 6, 0x1f, 0xffffffff;
    add.u32 %r39, %r_base, 24; add.u32 %r39, %r39, %r4; setp.lt.u32 %p4, %r39, %r19; selp.u32 %r_sz, 16, 0, %p4;
    add.u32 %r40, %r_phys_cur, %r4; cvt.u64.u32 %rd26, %r40; shl.b64 %rd26, %rd26, 10; add.u64 %rd26, %rd19, %rd26;
    cp.async.ca.shared.global [%rd_sk_e +  3072], [%rd26 +   0], 16, %r_sz;
    cp.async.ca.shared.global [%rd_sk_e +  7168], [%rd26 + 128], 16, %r_sz;
    cp.async.ca.shared.global [%rd_sk_e + 11264], [%rd26 + 256], 16, %r_sz;
    cp.async.ca.shared.global [%rd_sk_e + 15360], [%rd26 + 384], 16, %r_sz;
    shfl.sync.idx.b32 %r_phys_cur, %r_my_phys, 7, 0x1f, 0xffffffff;
    add.u32 %r39, %r_base, 28; add.u32 %r39, %r39, %r4; setp.lt.u32 %p4, %r39, %r19; selp.u32 %r_sz, 16, 0, %p4;
    add.u32 %r40, %r_phys_cur, %r4; cvt.u64.u32 %rd26, %r40; shl.b64 %rd26, %rd26, 10; add.u64 %rd26, %rd19, %rd26;
    cp.async.ca.shared.global [%rd_sk_o +  3584], [%rd26 +   0], 16, %r_sz;
    cp.async.ca.shared.global [%rd_sk_o +  7680], [%rd26 + 128], 16, %r_sz;
    cp.async.ca.shared.global [%rd_sk_o + 11776], [%rd26 + 256], 16, %r_sz;
    cp.async.ca.shared.global [%rd_sk_o + 15872], [%rd26 + 384], 16, %r_sz;
    cp.async.commit_group;

L_B1_LOOP:
    // A. Issue cp.async V[cur] -> s_v (overlaps with QK[cur])

    shfl.sync.idx.b32 %r_phys_cur, %r_my_phys, 0, 0x1f, 0xffffffff;
    add.u32 %r39, %r_base, 0; add.u32 %r39, %r39, %r4; setp.lt.u32 %p4, %r39, %r19; selp.u32 %r_sz, 16, 0, %p4;
    add.u32 %r40, %r_phys_cur, %r4; cvt.u64.u32 %rd26, %r40; shl.b64 %rd26, %rd26, 10; add.u64 %rd26, %rd20, %rd26;
    cp.async.ca.shared.global [%rd_sv_e +     0], [%rd26 +   0], 16, %r_sz;
    cp.async.ca.shared.global [%rd_sv_e +  4096], [%rd26 + 128], 16, %r_sz;
    cp.async.ca.shared.global [%rd_sv_e +  8192], [%rd26 + 256], 16, %r_sz;
    cp.async.ca.shared.global [%rd_sv_e + 12288], [%rd26 + 384], 16, %r_sz;
    shfl.sync.idx.b32 %r_phys_cur, %r_my_phys, 1, 0x1f, 0xffffffff;
    add.u32 %r39, %r_base, 4; add.u32 %r39, %r39, %r4; setp.lt.u32 %p4, %r39, %r19; selp.u32 %r_sz, 16, 0, %p4;
    add.u32 %r40, %r_phys_cur, %r4; cvt.u64.u32 %rd26, %r40; shl.b64 %rd26, %rd26, 10; add.u64 %rd26, %rd20, %rd26;
    cp.async.ca.shared.global [%rd_sv_o +   512], [%rd26 +   0], 16, %r_sz;
    cp.async.ca.shared.global [%rd_sv_o +  4608], [%rd26 + 128], 16, %r_sz;
    cp.async.ca.shared.global [%rd_sv_o +  8704], [%rd26 + 256], 16, %r_sz;
    cp.async.ca.shared.global [%rd_sv_o + 12800], [%rd26 + 384], 16, %r_sz;
    shfl.sync.idx.b32 %r_phys_cur, %r_my_phys, 2, 0x1f, 0xffffffff;
    add.u32 %r39, %r_base, 8; add.u32 %r39, %r39, %r4; setp.lt.u32 %p4, %r39, %r19; selp.u32 %r_sz, 16, 0, %p4;
    add.u32 %r40, %r_phys_cur, %r4; cvt.u64.u32 %rd26, %r40; shl.b64 %rd26, %rd26, 10; add.u64 %rd26, %rd20, %rd26;
    cp.async.ca.shared.global [%rd_sv_e +  1024], [%rd26 +   0], 16, %r_sz;
    cp.async.ca.shared.global [%rd_sv_e +  5120], [%rd26 + 128], 16, %r_sz;
    cp.async.ca.shared.global [%rd_sv_e +  9216], [%rd26 + 256], 16, %r_sz;
    cp.async.ca.shared.global [%rd_sv_e + 13312], [%rd26 + 384], 16, %r_sz;
    shfl.sync.idx.b32 %r_phys_cur, %r_my_phys, 3, 0x1f, 0xffffffff;
    add.u32 %r39, %r_base, 12; add.u32 %r39, %r39, %r4; setp.lt.u32 %p4, %r39, %r19; selp.u32 %r_sz, 16, 0, %p4;
    add.u32 %r40, %r_phys_cur, %r4; cvt.u64.u32 %rd26, %r40; shl.b64 %rd26, %rd26, 10; add.u64 %rd26, %rd20, %rd26;
    cp.async.ca.shared.global [%rd_sv_o +  1536], [%rd26 +   0], 16, %r_sz;
    cp.async.ca.shared.global [%rd_sv_o +  5632], [%rd26 + 128], 16, %r_sz;
    cp.async.ca.shared.global [%rd_sv_o +  9728], [%rd26 + 256], 16, %r_sz;
    cp.async.ca.shared.global [%rd_sv_o + 13824], [%rd26 + 384], 16, %r_sz;
    shfl.sync.idx.b32 %r_phys_cur, %r_my_phys, 4, 0x1f, 0xffffffff;
    add.u32 %r39, %r_base, 16; add.u32 %r39, %r39, %r4; setp.lt.u32 %p4, %r39, %r19; selp.u32 %r_sz, 16, 0, %p4;
    add.u32 %r40, %r_phys_cur, %r4; cvt.u64.u32 %rd26, %r40; shl.b64 %rd26, %rd26, 10; add.u64 %rd26, %rd20, %rd26;
    cp.async.ca.shared.global [%rd_sv_e +  2048], [%rd26 +   0], 16, %r_sz;
    cp.async.ca.shared.global [%rd_sv_e +  6144], [%rd26 + 128], 16, %r_sz;
    cp.async.ca.shared.global [%rd_sv_e + 10240], [%rd26 + 256], 16, %r_sz;
    cp.async.ca.shared.global [%rd_sv_e + 14336], [%rd26 + 384], 16, %r_sz;
    shfl.sync.idx.b32 %r_phys_cur, %r_my_phys, 5, 0x1f, 0xffffffff;
    add.u32 %r39, %r_base, 20; add.u32 %r39, %r39, %r4; setp.lt.u32 %p4, %r39, %r19; selp.u32 %r_sz, 16, 0, %p4;
    add.u32 %r40, %r_phys_cur, %r4; cvt.u64.u32 %rd26, %r40; shl.b64 %rd26, %rd26, 10; add.u64 %rd26, %rd20, %rd26;
    cp.async.ca.shared.global [%rd_sv_o +  2560], [%rd26 +   0], 16, %r_sz;
    cp.async.ca.shared.global [%rd_sv_o +  6656], [%rd26 + 128], 16, %r_sz;
    cp.async.ca.shared.global [%rd_sv_o + 10752], [%rd26 + 256], 16, %r_sz;
    cp.async.ca.shared.global [%rd_sv_o + 14848], [%rd26 + 384], 16, %r_sz;
    shfl.sync.idx.b32 %r_phys_cur, %r_my_phys, 6, 0x1f, 0xffffffff;
    add.u32 %r39, %r_base, 24; add.u32 %r39, %r39, %r4; setp.lt.u32 %p4, %r39, %r19; selp.u32 %r_sz, 16, 0, %p4;
    add.u32 %r40, %r_phys_cur, %r4; cvt.u64.u32 %rd26, %r40; shl.b64 %rd26, %rd26, 10; add.u64 %rd26, %rd20, %rd26;
    cp.async.ca.shared.global [%rd_sv_e +  3072], [%rd26 +   0], 16, %r_sz;
    cp.async.ca.shared.global [%rd_sv_e +  7168], [%rd26 + 128], 16, %r_sz;
    cp.async.ca.shared.global [%rd_sv_e + 11264], [%rd26 + 256], 16, %r_sz;
    cp.async.ca.shared.global [%rd_sv_e + 15360], [%rd26 + 384], 16, %r_sz;
    shfl.sync.idx.b32 %r_phys_cur, %r_my_phys, 7, 0x1f, 0xffffffff;
    add.u32 %r39, %r_base, 28; add.u32 %r39, %r39, %r4; setp.lt.u32 %p4, %r39, %r19; selp.u32 %r_sz, 16, 0, %p4;
    add.u32 %r40, %r_phys_cur, %r4; cvt.u64.u32 %rd26, %r40; shl.b64 %rd26, %rd26, 10; add.u64 %rd26, %rd20, %rd26;
    cp.async.ca.shared.global [%rd_sv_o +  3584], [%rd26 +   0], 16, %r_sz;
    cp.async.ca.shared.global [%rd_sv_o +  7680], [%rd26 + 128], 16, %r_sz;
    cp.async.ca.shared.global [%rd_sv_o + 11776], [%rd26 + 256], 16, %r_sz;
    cp.async.ca.shared.global [%rd_sv_o + 15872], [%rd26 + 384], 16, %r_sz;
    cp.async.commit_group;
    // B. Wait for K[cur] in s_k (V[cur] still in flight)
    cp.async.wait_group 1;

    // C. Compute S[8, 32] = Q[8, 256] @ K[32, 256]^T via 64x mma.m16n8k16
    mov.f32 %fs0, 0.0; mov.f32 %fs1, 0.0; mov.f32 %fs2, 0.0; mov.f32 %fs3, 0.0;
    mov.f32 %fs4, 0.0; mov.f32 %fs5, 0.0; mov.f32 %fs6, 0.0; mov.f32 %fs7, 0.0;
    mov.f32 %fd0, 0.0; mov.f32 %fd1, 0.0;

    ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%qa0, %qa1}, [%rd_q0 + 0];
    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%kb0, %kb1, %kb2, %kb3}, [%rd_k0 + 0];
    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%kb4, %kb5, %kb6, %kb7}, [%rd_k0 + 2048];
    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%fs0,%fs1,%fd0,%fd1}, {%qa0,%r_zero,%qa1,%r_zero}, {%kb0,%kb1}, {%fs0,%fs1,%fd0,%fd1};
    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%fs2,%fs3,%fd0,%fd1}, {%qa0,%r_zero,%qa1,%r_zero}, {%kb2,%kb3}, {%fs2,%fs3,%fd0,%fd1};
    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%fs4,%fs5,%fd0,%fd1}, {%qa0,%r_zero,%qa1,%r_zero}, {%kb4,%kb5}, {%fs4,%fs5,%fd0,%fd1};
    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%fs6,%fs7,%fd0,%fd1}, {%qa0,%r_zero,%qa1,%r_zero}, {%kb6,%kb7}, {%fs6,%fs7,%fd0,%fd1};
    ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%qa0, %qa1}, [%rd_q1 + 0];
    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%kb0, %kb1, %kb2, %kb3}, [%rd_k1 + 0];
    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%kb4, %kb5, %kb6, %kb7}, [%rd_k1 + 2048];
    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%fs0,%fs1,%fd0,%fd1}, {%qa0,%r_zero,%qa1,%r_zero}, {%kb0,%kb1}, {%fs0,%fs1,%fd0,%fd1};
    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%fs2,%fs3,%fd0,%fd1}, {%qa0,%r_zero,%qa1,%r_zero}, {%kb2,%kb3}, {%fs2,%fs3,%fd0,%fd1};
    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%fs4,%fs5,%fd0,%fd1}, {%qa0,%r_zero,%qa1,%r_zero}, {%kb4,%kb5}, {%fs4,%fs5,%fd0,%fd1};
    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%fs6,%fs7,%fd0,%fd1}, {%qa0,%r_zero,%qa1,%r_zero}, {%kb6,%kb7}, {%fs6,%fs7,%fd0,%fd1};
    ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%qa0, %qa1}, [%rd_q2 + 0];
    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%kb0, %kb1, %kb2, %kb3}, [%rd_k2 + 0];
    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%kb4, %kb5, %kb6, %kb7}, [%rd_k2 + 2048];
    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%fs0,%fs1,%fd0,%fd1}, {%qa0,%r_zero,%qa1,%r_zero}, {%kb0,%kb1}, {%fs0,%fs1,%fd0,%fd1};
    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%fs2,%fs3,%fd0,%fd1}, {%qa0,%r_zero,%qa1,%r_zero}, {%kb2,%kb3}, {%fs2,%fs3,%fd0,%fd1};
    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%fs4,%fs5,%fd0,%fd1}, {%qa0,%r_zero,%qa1,%r_zero}, {%kb4,%kb5}, {%fs4,%fs5,%fd0,%fd1};
    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%fs6,%fs7,%fd0,%fd1}, {%qa0,%r_zero,%qa1,%r_zero}, {%kb6,%kb7}, {%fs6,%fs7,%fd0,%fd1};
    ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%qa0, %qa1}, [%rd_q3 + 0];
    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%kb0, %kb1, %kb2, %kb3}, [%rd_k3 + 0];
    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%kb4, %kb5, %kb6, %kb7}, [%rd_k3 + 2048];
    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%fs0,%fs1,%fd0,%fd1}, {%qa0,%r_zero,%qa1,%r_zero}, {%kb0,%kb1}, {%fs0,%fs1,%fd0,%fd1};
    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%fs2,%fs3,%fd0,%fd1}, {%qa0,%r_zero,%qa1,%r_zero}, {%kb2,%kb3}, {%fs2,%fs3,%fd0,%fd1};
    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%fs4,%fs5,%fd0,%fd1}, {%qa0,%r_zero,%qa1,%r_zero}, {%kb4,%kb5}, {%fs4,%fs5,%fd0,%fd1};
    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%fs6,%fs7,%fd0,%fd1}, {%qa0,%r_zero,%qa1,%r_zero}, {%kb6,%kb7}, {%fs6,%fs7,%fd0,%fd1};
    ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%qa0, %qa1}, [%rd_q0 + 1024];
    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%kb0, %kb1, %kb2, %kb3}, [%rd_k0 + 4096];
    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%kb4, %kb5, %kb6, %kb7}, [%rd_k0 + 6144];
    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%fs0,%fs1,%fd0,%fd1}, {%qa0,%r_zero,%qa1,%r_zero}, {%kb0,%kb1}, {%fs0,%fs1,%fd0,%fd1};
    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%fs2,%fs3,%fd0,%fd1}, {%qa0,%r_zero,%qa1,%r_zero}, {%kb2,%kb3}, {%fs2,%fs3,%fd0,%fd1};
    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%fs4,%fs5,%fd0,%fd1}, {%qa0,%r_zero,%qa1,%r_zero}, {%kb4,%kb5}, {%fs4,%fs5,%fd0,%fd1};
    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%fs6,%fs7,%fd0,%fd1}, {%qa0,%r_zero,%qa1,%r_zero}, {%kb6,%kb7}, {%fs6,%fs7,%fd0,%fd1};
    ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%qa0, %qa1}, [%rd_q1 + 1024];
    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%kb0, %kb1, %kb2, %kb3}, [%rd_k1 + 4096];
    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%kb4, %kb5, %kb6, %kb7}, [%rd_k1 + 6144];
    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%fs0,%fs1,%fd0,%fd1}, {%qa0,%r_zero,%qa1,%r_zero}, {%kb0,%kb1}, {%fs0,%fs1,%fd0,%fd1};
    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%fs2,%fs3,%fd0,%fd1}, {%qa0,%r_zero,%qa1,%r_zero}, {%kb2,%kb3}, {%fs2,%fs3,%fd0,%fd1};
    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%fs4,%fs5,%fd0,%fd1}, {%qa0,%r_zero,%qa1,%r_zero}, {%kb4,%kb5}, {%fs4,%fs5,%fd0,%fd1};
    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%fs6,%fs7,%fd0,%fd1}, {%qa0,%r_zero,%qa1,%r_zero}, {%kb6,%kb7}, {%fs6,%fs7,%fd0,%fd1};
    ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%qa0, %qa1}, [%rd_q2 + 1024];
    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%kb0, %kb1, %kb2, %kb3}, [%rd_k2 + 4096];
    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%kb4, %kb5, %kb6, %kb7}, [%rd_k2 + 6144];
    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%fs0,%fs1,%fd0,%fd1}, {%qa0,%r_zero,%qa1,%r_zero}, {%kb0,%kb1}, {%fs0,%fs1,%fd0,%fd1};
    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%fs2,%fs3,%fd0,%fd1}, {%qa0,%r_zero,%qa1,%r_zero}, {%kb2,%kb3}, {%fs2,%fs3,%fd0,%fd1};
    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%fs4,%fs5,%fd0,%fd1}, {%qa0,%r_zero,%qa1,%r_zero}, {%kb4,%kb5}, {%fs4,%fs5,%fd0,%fd1};
    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%fs6,%fs7,%fd0,%fd1}, {%qa0,%r_zero,%qa1,%r_zero}, {%kb6,%kb7}, {%fs6,%fs7,%fd0,%fd1};
    ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%qa0, %qa1}, [%rd_q3 + 1024];
    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%kb0, %kb1, %kb2, %kb3}, [%rd_k3 + 4096];
    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%kb4, %kb5, %kb6, %kb7}, [%rd_k3 + 6144];
    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%fs0,%fs1,%fd0,%fd1}, {%qa0,%r_zero,%qa1,%r_zero}, {%kb0,%kb1}, {%fs0,%fs1,%fd0,%fd1};
    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%fs2,%fs3,%fd0,%fd1}, {%qa0,%r_zero,%qa1,%r_zero}, {%kb2,%kb3}, {%fs2,%fs3,%fd0,%fd1};
    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%fs4,%fs5,%fd0,%fd1}, {%qa0,%r_zero,%qa1,%r_zero}, {%kb4,%kb5}, {%fs4,%fs5,%fd0,%fd1};
    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%fs6,%fs7,%fd0,%fd1}, {%qa0,%r_zero,%qa1,%r_zero}, {%kb6,%kb7}, {%fs6,%fs7,%fd0,%fd1};
    ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%qa0, %qa1}, [%rd_q0 + 2048];
    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%kb0, %kb1, %kb2, %kb3}, [%rd_k0 + 8192];
    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%kb4, %kb5, %kb6, %kb7}, [%rd_k0 + 10240];
    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%fs0,%fs1,%fd0,%fd1}, {%qa0,%r_zero,%qa1,%r_zero}, {%kb0,%kb1}, {%fs0,%fs1,%fd0,%fd1};
    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%fs2,%fs3,%fd0,%fd1}, {%qa0,%r_zero,%qa1,%r_zero}, {%kb2,%kb3}, {%fs2,%fs3,%fd0,%fd1};
    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%fs4,%fs5,%fd0,%fd1}, {%qa0,%r_zero,%qa1,%r_zero}, {%kb4,%kb5}, {%fs4,%fs5,%fd0,%fd1};
    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%fs6,%fs7,%fd0,%fd1}, {%qa0,%r_zero,%qa1,%r_zero}, {%kb6,%kb7}, {%fs6,%fs7,%fd0,%fd1};
    ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%qa0, %qa1}, [%rd_q1 + 2048];
    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%kb0, %kb1, %kb2, %kb3}, [%rd_k1 + 8192];
    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%kb4, %kb5, %kb6, %kb7}, [%rd_k1 + 10240];
    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%fs0,%fs1,%fd0,%fd1}, {%qa0,%r_zero,%qa1,%r_zero}, {%kb0,%kb1}, {%fs0,%fs1,%fd0,%fd1};
    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%fs2,%fs3,%fd0,%fd1}, {%qa0,%r_zero,%qa1,%r_zero}, {%kb2,%kb3}, {%fs2,%fs3,%fd0,%fd1};
    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%fs4,%fs5,%fd0,%fd1}, {%qa0,%r_zero,%qa1,%r_zero}, {%kb4,%kb5}, {%fs4,%fs5,%fd0,%fd1};
    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%fs6,%fs7,%fd0,%fd1}, {%qa0,%r_zero,%qa1,%r_zero}, {%kb6,%kb7}, {%fs6,%fs7,%fd0,%fd1};
    ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%qa0, %qa1}, [%rd_q2 + 2048];
    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%kb0, %kb1, %kb2, %kb3}, [%rd_k2 + 8192];
    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%kb4, %kb5, %kb6, %kb7}, [%rd_k2 + 10240];
    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%fs0,%fs1,%fd0,%fd1}, {%qa0,%r_zero,%qa1,%r_zero}, {%kb0,%kb1}, {%fs0,%fs1,%fd0,%fd1};
    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%fs2,%fs3,%fd0,%fd1}, {%qa0,%r_zero,%qa1,%r_zero}, {%kb2,%kb3}, {%fs2,%fs3,%fd0,%fd1};
    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%fs4,%fs5,%fd0,%fd1}, {%qa0,%r_zero,%qa1,%r_zero}, {%kb4,%kb5}, {%fs4,%fs5,%fd0,%fd1};
    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%fs6,%fs7,%fd0,%fd1}, {%qa0,%r_zero,%qa1,%r_zero}, {%kb6,%kb7}, {%fs6,%fs7,%fd0,%fd1};
    ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%qa0, %qa1}, [%rd_q3 + 2048];
    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%kb0, %kb1, %kb2, %kb3}, [%rd_k3 + 8192];
    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%kb4, %kb5, %kb6, %kb7}, [%rd_k3 + 10240];
    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%fs0,%fs1,%fd0,%fd1}, {%qa0,%r_zero,%qa1,%r_zero}, {%kb0,%kb1}, {%fs0,%fs1,%fd0,%fd1};
    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%fs2,%fs3,%fd0,%fd1}, {%qa0,%r_zero,%qa1,%r_zero}, {%kb2,%kb3}, {%fs2,%fs3,%fd0,%fd1};
    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%fs4,%fs5,%fd0,%fd1}, {%qa0,%r_zero,%qa1,%r_zero}, {%kb4,%kb5}, {%fs4,%fs5,%fd0,%fd1};
    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%fs6,%fs7,%fd0,%fd1}, {%qa0,%r_zero,%qa1,%r_zero}, {%kb6,%kb7}, {%fs6,%fs7,%fd0,%fd1};
    ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%qa0, %qa1}, [%rd_q0 + 3072];
    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%kb0, %kb1, %kb2, %kb3}, [%rd_k0 + 12288];
    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%kb4, %kb5, %kb6, %kb7}, [%rd_k0 + 14336];
    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%fs0,%fs1,%fd0,%fd1}, {%qa0,%r_zero,%qa1,%r_zero}, {%kb0,%kb1}, {%fs0,%fs1,%fd0,%fd1};
    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%fs2,%fs3,%fd0,%fd1}, {%qa0,%r_zero,%qa1,%r_zero}, {%kb2,%kb3}, {%fs2,%fs3,%fd0,%fd1};
    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%fs4,%fs5,%fd0,%fd1}, {%qa0,%r_zero,%qa1,%r_zero}, {%kb4,%kb5}, {%fs4,%fs5,%fd0,%fd1};
    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%fs6,%fs7,%fd0,%fd1}, {%qa0,%r_zero,%qa1,%r_zero}, {%kb6,%kb7}, {%fs6,%fs7,%fd0,%fd1};
    ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%qa0, %qa1}, [%rd_q1 + 3072];
    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%kb0, %kb1, %kb2, %kb3}, [%rd_k1 + 12288];
    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%kb4, %kb5, %kb6, %kb7}, [%rd_k1 + 14336];
    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%fs0,%fs1,%fd0,%fd1}, {%qa0,%r_zero,%qa1,%r_zero}, {%kb0,%kb1}, {%fs0,%fs1,%fd0,%fd1};
    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%fs2,%fs3,%fd0,%fd1}, {%qa0,%r_zero,%qa1,%r_zero}, {%kb2,%kb3}, {%fs2,%fs3,%fd0,%fd1};
    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%fs4,%fs5,%fd0,%fd1}, {%qa0,%r_zero,%qa1,%r_zero}, {%kb4,%kb5}, {%fs4,%fs5,%fd0,%fd1};
    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%fs6,%fs7,%fd0,%fd1}, {%qa0,%r_zero,%qa1,%r_zero}, {%kb6,%kb7}, {%fs6,%fs7,%fd0,%fd1};
    ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%qa0, %qa1}, [%rd_q2 + 3072];
    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%kb0, %kb1, %kb2, %kb3}, [%rd_k2 + 12288];
    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%kb4, %kb5, %kb6, %kb7}, [%rd_k2 + 14336];
    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%fs0,%fs1,%fd0,%fd1}, {%qa0,%r_zero,%qa1,%r_zero}, {%kb0,%kb1}, {%fs0,%fs1,%fd0,%fd1};
    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%fs2,%fs3,%fd0,%fd1}, {%qa0,%r_zero,%qa1,%r_zero}, {%kb2,%kb3}, {%fs2,%fs3,%fd0,%fd1};
    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%fs4,%fs5,%fd0,%fd1}, {%qa0,%r_zero,%qa1,%r_zero}, {%kb4,%kb5}, {%fs4,%fs5,%fd0,%fd1};
    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%fs6,%fs7,%fd0,%fd1}, {%qa0,%r_zero,%qa1,%r_zero}, {%kb6,%kb7}, {%fs6,%fs7,%fd0,%fd1};
    ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%qa0, %qa1}, [%rd_q3 + 3072];
    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%kb0, %kb1, %kb2, %kb3}, [%rd_k3 + 12288];
    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%kb4, %kb5, %kb6, %kb7}, [%rd_k3 + 14336];
    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%fs0,%fs1,%fd0,%fd1}, {%qa0,%r_zero,%qa1,%r_zero}, {%kb0,%kb1}, {%fs0,%fs1,%fd0,%fd1};
    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%fs2,%fs3,%fd0,%fd1}, {%qa0,%r_zero,%qa1,%r_zero}, {%kb2,%kb3}, {%fs2,%fs3,%fd0,%fd1};
    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%fs4,%fs5,%fd0,%fd1}, {%qa0,%r_zero,%qa1,%r_zero}, {%kb4,%kb5}, {%fs4,%fs5,%fd0,%fd1};
    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%fs6,%fs7,%fd0,%fd1}, {%qa0,%r_zero,%qa1,%r_zero}, {%kb6,%kb7}, {%fs6,%fs7,%fd0,%fd1};

    // D. s_k is now free; if next tile exists, resolve its 8 block addrs and issue cp.async K[next] -> s_k
    add.u32 %r_nb, %r_base, 32;
    setp.lt.u32 %p9, %r_nb, %r19;  // has_next
    @!%p9 bra L_B1_WAITV0;
    mov.u32 %r_phys_nxt, 0;
    @!%p11 bra L_B1_NXT_CPK;
    shr.u32 %r35, %r_nb, 2; add.u32 %r35, %r35, %r0;
    setp.lt.u32 %p4, %r35, %r16;
    setp.eq.u32 %p5, %r35, %r16;
    setp.gt.u32 %p6, %r18, 0;
    and.pred %p5, %p5, %p6;
    or.pred %p6, %p4, %p5;
    @!%p6 bra L_B1_NXT_CPK;
    mov.u32 %r36, %r20;
    @!%p4 bra L_B1_NXT_ADR;
    mov.u32 %r37, %r35;
    @%p1 cvt.u64.u32 %rd25, %r35;
    @%p1 shl.b64 %rd25, %rd25, 2;
    @%p1 add.u64 %rd25, %rd12, %rd25;
    @%p1 ld.global.u32 %r37, [%rd25];
    shl.b32 %r36, %r37, 2;
L_B1_NXT_ADR:
    mov.u32 %r_phys_nxt, %r36;
    @!%p2 bra L_B1_NXT_CPK;
    shr.u32 %r37, %r36, 6;
    and.b32 %r38, %r36, 63;
    cvt.u64.u32 %rd25, %r37; shl.b64 %rd25, %rd25, 2; add.u64 %rd25, %rd11, %rd25;
    ld.global.u32 %r37, [%rd25];
    shl.b32 %r37, %r37, 6; or.b32 %r_phys_nxt, %r37, %r38;
L_B1_NXT_CPK:

    shfl.sync.idx.b32 %r_phys_cur, %r_phys_nxt, 0, 0x1f, 0xffffffff;
    add.u32 %r39, %r_nb, 0; add.u32 %r39, %r39, %r4; setp.lt.u32 %p4, %r39, %r19; selp.u32 %r_sz, 16, 0, %p4;
    add.u32 %r40, %r_phys_cur, %r4; cvt.u64.u32 %rd26, %r40; shl.b64 %rd26, %rd26, 10; add.u64 %rd26, %rd19, %rd26;
    cp.async.ca.shared.global [%rd_sk_e +     0], [%rd26 +   0], 16, %r_sz;
    cp.async.ca.shared.global [%rd_sk_e +  4096], [%rd26 + 128], 16, %r_sz;
    cp.async.ca.shared.global [%rd_sk_e +  8192], [%rd26 + 256], 16, %r_sz;
    cp.async.ca.shared.global [%rd_sk_e + 12288], [%rd26 + 384], 16, %r_sz;
    shfl.sync.idx.b32 %r_phys_cur, %r_phys_nxt, 1, 0x1f, 0xffffffff;
    add.u32 %r39, %r_nb, 4; add.u32 %r39, %r39, %r4; setp.lt.u32 %p4, %r39, %r19; selp.u32 %r_sz, 16, 0, %p4;
    add.u32 %r40, %r_phys_cur, %r4; cvt.u64.u32 %rd26, %r40; shl.b64 %rd26, %rd26, 10; add.u64 %rd26, %rd19, %rd26;
    cp.async.ca.shared.global [%rd_sk_o +   512], [%rd26 +   0], 16, %r_sz;
    cp.async.ca.shared.global [%rd_sk_o +  4608], [%rd26 + 128], 16, %r_sz;
    cp.async.ca.shared.global [%rd_sk_o +  8704], [%rd26 + 256], 16, %r_sz;
    cp.async.ca.shared.global [%rd_sk_o + 12800], [%rd26 + 384], 16, %r_sz;
    shfl.sync.idx.b32 %r_phys_cur, %r_phys_nxt, 2, 0x1f, 0xffffffff;
    add.u32 %r39, %r_nb, 8; add.u32 %r39, %r39, %r4; setp.lt.u32 %p4, %r39, %r19; selp.u32 %r_sz, 16, 0, %p4;
    add.u32 %r40, %r_phys_cur, %r4; cvt.u64.u32 %rd26, %r40; shl.b64 %rd26, %rd26, 10; add.u64 %rd26, %rd19, %rd26;
    cp.async.ca.shared.global [%rd_sk_e +  1024], [%rd26 +   0], 16, %r_sz;
    cp.async.ca.shared.global [%rd_sk_e +  5120], [%rd26 + 128], 16, %r_sz;
    cp.async.ca.shared.global [%rd_sk_e +  9216], [%rd26 + 256], 16, %r_sz;
    cp.async.ca.shared.global [%rd_sk_e + 13312], [%rd26 + 384], 16, %r_sz;
    shfl.sync.idx.b32 %r_phys_cur, %r_phys_nxt, 3, 0x1f, 0xffffffff;
    add.u32 %r39, %r_nb, 12; add.u32 %r39, %r39, %r4; setp.lt.u32 %p4, %r39, %r19; selp.u32 %r_sz, 16, 0, %p4;
    add.u32 %r40, %r_phys_cur, %r4; cvt.u64.u32 %rd26, %r40; shl.b64 %rd26, %rd26, 10; add.u64 %rd26, %rd19, %rd26;
    cp.async.ca.shared.global [%rd_sk_o +  1536], [%rd26 +   0], 16, %r_sz;
    cp.async.ca.shared.global [%rd_sk_o +  5632], [%rd26 + 128], 16, %r_sz;
    cp.async.ca.shared.global [%rd_sk_o +  9728], [%rd26 + 256], 16, %r_sz;
    cp.async.ca.shared.global [%rd_sk_o + 13824], [%rd26 + 384], 16, %r_sz;
    shfl.sync.idx.b32 %r_phys_cur, %r_phys_nxt, 4, 0x1f, 0xffffffff;
    add.u32 %r39, %r_nb, 16; add.u32 %r39, %r39, %r4; setp.lt.u32 %p4, %r39, %r19; selp.u32 %r_sz, 16, 0, %p4;
    add.u32 %r40, %r_phys_cur, %r4; cvt.u64.u32 %rd26, %r40; shl.b64 %rd26, %rd26, 10; add.u64 %rd26, %rd19, %rd26;
    cp.async.ca.shared.global [%rd_sk_e +  2048], [%rd26 +   0], 16, %r_sz;
    cp.async.ca.shared.global [%rd_sk_e +  6144], [%rd26 + 128], 16, %r_sz;
    cp.async.ca.shared.global [%rd_sk_e + 10240], [%rd26 + 256], 16, %r_sz;
    cp.async.ca.shared.global [%rd_sk_e + 14336], [%rd26 + 384], 16, %r_sz;
    shfl.sync.idx.b32 %r_phys_cur, %r_phys_nxt, 5, 0x1f, 0xffffffff;
    add.u32 %r39, %r_nb, 20; add.u32 %r39, %r39, %r4; setp.lt.u32 %p4, %r39, %r19; selp.u32 %r_sz, 16, 0, %p4;
    add.u32 %r40, %r_phys_cur, %r4; cvt.u64.u32 %rd26, %r40; shl.b64 %rd26, %rd26, 10; add.u64 %rd26, %rd19, %rd26;
    cp.async.ca.shared.global [%rd_sk_o +  2560], [%rd26 +   0], 16, %r_sz;
    cp.async.ca.shared.global [%rd_sk_o +  6656], [%rd26 + 128], 16, %r_sz;
    cp.async.ca.shared.global [%rd_sk_o + 10752], [%rd26 + 256], 16, %r_sz;
    cp.async.ca.shared.global [%rd_sk_o + 14848], [%rd26 + 384], 16, %r_sz;
    shfl.sync.idx.b32 %r_phys_cur, %r_phys_nxt, 6, 0x1f, 0xffffffff;
    add.u32 %r39, %r_nb, 24; add.u32 %r39, %r39, %r4; setp.lt.u32 %p4, %r39, %r19; selp.u32 %r_sz, 16, 0, %p4;
    add.u32 %r40, %r_phys_cur, %r4; cvt.u64.u32 %rd26, %r40; shl.b64 %rd26, %rd26, 10; add.u64 %rd26, %rd19, %rd26;
    cp.async.ca.shared.global [%rd_sk_e +  3072], [%rd26 +   0], 16, %r_sz;
    cp.async.ca.shared.global [%rd_sk_e +  7168], [%rd26 + 128], 16, %r_sz;
    cp.async.ca.shared.global [%rd_sk_e + 11264], [%rd26 + 256], 16, %r_sz;
    cp.async.ca.shared.global [%rd_sk_e + 15360], [%rd26 + 384], 16, %r_sz;
    shfl.sync.idx.b32 %r_phys_cur, %r_phys_nxt, 7, 0x1f, 0xffffffff;
    add.u32 %r39, %r_nb, 28; add.u32 %r39, %r39, %r4; setp.lt.u32 %p4, %r39, %r19; selp.u32 %r_sz, 16, 0, %p4;
    add.u32 %r40, %r_phys_cur, %r4; cvt.u64.u32 %rd26, %r40; shl.b64 %rd26, %rd26, 10; add.u64 %rd26, %rd19, %rd26;
    cp.async.ca.shared.global [%rd_sk_o +  3584], [%rd26 +   0], 16, %r_sz;
    cp.async.ca.shared.global [%rd_sk_o +  7680], [%rd26 + 128], 16, %r_sz;
    cp.async.ca.shared.global [%rd_sk_o + 11776], [%rd26 + 256], 16, %r_sz;
    cp.async.ca.shared.global [%rd_sk_o + 15872], [%rd26 + 384], 16, %r_sz;
    cp.async.commit_group;
    cp.async.wait_group 1;
    bra L_B1_SOFTMAX;
L_B1_WAITV0:
    cp.async.wait_group 0;

L_B1_SOFTMAX:
    // E. Mask out-of-bounds columns (only needed on final partial tile where %r_nb > %r19)
    setp.le.u32 %p7, %r_nb, %r19;
    @%p7 bra L_B1_NOMASK;
    shl.b32 %r35, %r2, 1; add.u32 %r35, %r_base, %r35;

    add.u32 %r36, %r35, 0; setp.lt.u32 %p4, %r36, %r19; selp.f32 %fs0, %fs0, 0fF149F2CA, %p4;
    add.u32 %r36, %r35, 1; setp.lt.u32 %p4, %r36, %r19; selp.f32 %fs1, %fs1, 0fF149F2CA, %p4;
    add.u32 %r36, %r35, 8; setp.lt.u32 %p4, %r36, %r19; selp.f32 %fs2, %fs2, 0fF149F2CA, %p4;
    add.u32 %r36, %r35, 9; setp.lt.u32 %p4, %r36, %r19; selp.f32 %fs3, %fs3, 0fF149F2CA, %p4;
    add.u32 %r36, %r35, 16; setp.lt.u32 %p4, %r36, %r19; selp.f32 %fs4, %fs4, 0fF149F2CA, %p4;
    add.u32 %r36, %r35, 17; setp.lt.u32 %p4, %r36, %r19; selp.f32 %fs5, %fs5, 0fF149F2CA, %p4;
    add.u32 %r36, %r35, 24; setp.lt.u32 %p4, %r36, %r19; selp.f32 %fs6, %fs6, 0fF149F2CA, %p4;
    add.u32 %r36, %r35, 25; setp.lt.u32 %p4, %r36, %r19; selp.f32 %fs7, %fs7, 0fF149F2CA, %p4;
L_B1_NOMASK:
    // Row max across 8 local scores + 4-thread butterfly (tid_g 0..3 -> delta 2, 1)
    max.f32 %fmt, %fs0, %fs1; max.f32 %fx0, %fs2, %fs3; max.f32 %fmt, %fmt, %fx0;
    max.f32 %fx1, %fs4, %fs5; max.f32 %fx2, %fs6, %fs7; max.f32 %fx1, %fx1, %fx2;
    max.f32 %fmt, %fmt, %fx1;
    shfl.sync.bfly.b32 %fx0, %fmt, 2, 0x1f, 0xffffffff; max.f32 %fmt, %fmt, %fx0;
    shfl.sync.bfly.b32 %fx0, %fmt, 1, 0x1f, 0xffffffff; max.f32 %fmt, %fmt, %fx0;
    max.f32 %fmt, %fm, %fmt;       // m_new

    sub.rn.f32 %fa, %fm, %fmt; mul.rn.f32 %fa, %fa, 0f3FB8AA3B; ex2.approx.f32 %fa, %fa;
    mov.f32 %fm, %fmt;

    sub.rn.f32 %fs0, %fs0, %fm; mul.rn.f32 %fs0, %fs0, 0f3FB8AA3B; ex2.approx.f32 %fs0, %fs0;
    sub.rn.f32 %fs1, %fs1, %fm; mul.rn.f32 %fs1, %fs1, 0f3FB8AA3B; ex2.approx.f32 %fs1, %fs1;
    sub.rn.f32 %fs2, %fs2, %fm; mul.rn.f32 %fs2, %fs2, 0f3FB8AA3B; ex2.approx.f32 %fs2, %fs2;
    sub.rn.f32 %fs3, %fs3, %fm; mul.rn.f32 %fs3, %fs3, 0f3FB8AA3B; ex2.approx.f32 %fs3, %fs3;
    sub.rn.f32 %fs4, %fs4, %fm; mul.rn.f32 %fs4, %fs4, 0f3FB8AA3B; ex2.approx.f32 %fs4, %fs4;
    sub.rn.f32 %fs5, %fs5, %fm; mul.rn.f32 %fs5, %fs5, 0f3FB8AA3B; ex2.approx.f32 %fs5, %fs5;
    sub.rn.f32 %fs6, %fs6, %fm; mul.rn.f32 %fs6, %fs6, 0f3FB8AA3B; ex2.approx.f32 %fs6, %fs6;
    sub.rn.f32 %fs7, %fs7, %fm; mul.rn.f32 %fs7, %fs7, 0f3FB8AA3B; ex2.approx.f32 %fs7, %fs7;
    add.rn.f32 %flt, %fs0, %fs1; add.rn.f32 %fx0, %fs2, %fs3; add.rn.f32 %flt, %flt, %fx0;
    add.rn.f32 %fx1, %fs4, %fs5; add.rn.f32 %fx2, %fs6, %fs7; add.rn.f32 %fx1, %fx1, %fx2;
    add.rn.f32 %flt, %flt, %fx1;
    shfl.sync.bfly.b32 %fx0, %flt, 2, 0x1f, 0xffffffff; add.rn.f32 %flt, %flt, %fx0;
    shfl.sync.bfly.b32 %fx0, %flt, 1, 0x1f, 0xffffffff; add.rn.f32 %flt, %flt, %fx0;
    fma.rn.f32 %fl, %fl, %fa, %flt;

    cvt.rn.bf16x2.f32 %pa0, %fs1, %fs0;
    cvt.rn.bf16x2.f32 %pa1, %fs3, %fs2;
    cvt.rn.bf16x2.f32 %pa2, %fs5, %fs4;
    cvt.rn.bf16x2.f32 %pa3, %fs7, %fs6;

    // F. Rescale O[64] interleaved with PV K-step 0 (k=0..15) + PV K-step 1 (k=16..31)

    mul.rn.f32 %fo0, %fo0, %fa; mul.rn.f32 %fo1, %fo1, %fa; mul.rn.f32 %fo2, %fo2, %fa; mul.rn.f32 %fo3, %fo3, %fa;
    ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%vb0, %vb1, %vb2, %vb3}, [%rd_v0 + 0];
    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%fo0,%fo1,%fd0,%fd1}, {%pa0,%r_zero,%pa1,%r_zero}, {%vb0,%vb1}, {%fo0,%fo1,%fd0,%fd1};
    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%fo2,%fo3,%fd0,%fd1}, {%pa0,%r_zero,%pa1,%r_zero}, {%vb2,%vb3}, {%fo2,%fo3,%fd0,%fd1};
    mul.rn.f32 %fo4, %fo4, %fa; mul.rn.f32 %fo5, %fo5, %fa; mul.rn.f32 %fo6, %fo6, %fa; mul.rn.f32 %fo7, %fo7, %fa;
    ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%vb0, %vb1, %vb2, %vb3}, [%rd_v1 + 0];
    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%fo4,%fo5,%fd0,%fd1}, {%pa0,%r_zero,%pa1,%r_zero}, {%vb0,%vb1}, {%fo4,%fo5,%fd0,%fd1};
    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%fo6,%fo7,%fd0,%fd1}, {%pa0,%r_zero,%pa1,%r_zero}, {%vb2,%vb3}, {%fo6,%fo7,%fd0,%fd1};
    mul.rn.f32 %fo8, %fo8, %fa; mul.rn.f32 %fo9, %fo9, %fa; mul.rn.f32 %fo10, %fo10, %fa; mul.rn.f32 %fo11, %fo11, %fa;
    ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%vb0, %vb1, %vb2, %vb3}, [%rd_v2 + 0];
    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%fo8,%fo9,%fd0,%fd1}, {%pa0,%r_zero,%pa1,%r_zero}, {%vb0,%vb1}, {%fo8,%fo9,%fd0,%fd1};
    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%fo10,%fo11,%fd0,%fd1}, {%pa0,%r_zero,%pa1,%r_zero}, {%vb2,%vb3}, {%fo10,%fo11,%fd0,%fd1};
    mul.rn.f32 %fo12, %fo12, %fa; mul.rn.f32 %fo13, %fo13, %fa; mul.rn.f32 %fo14, %fo14, %fa; mul.rn.f32 %fo15, %fo15, %fa;
    ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%vb0, %vb1, %vb2, %vb3}, [%rd_v3 + 0];
    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%fo12,%fo13,%fd0,%fd1}, {%pa0,%r_zero,%pa1,%r_zero}, {%vb0,%vb1}, {%fo12,%fo13,%fd0,%fd1};
    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%fo14,%fo15,%fd0,%fd1}, {%pa0,%r_zero,%pa1,%r_zero}, {%vb2,%vb3}, {%fo14,%fo15,%fd0,%fd1};
    mul.rn.f32 %fo16, %fo16, %fa; mul.rn.f32 %fo17, %fo17, %fa; mul.rn.f32 %fo18, %fo18, %fa; mul.rn.f32 %fo19, %fo19, %fa;
    ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%vb0, %vb1, %vb2, %vb3}, [%rd_v0 + 4096];
    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%fo16,%fo17,%fd0,%fd1}, {%pa0,%r_zero,%pa1,%r_zero}, {%vb0,%vb1}, {%fo16,%fo17,%fd0,%fd1};
    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%fo18,%fo19,%fd0,%fd1}, {%pa0,%r_zero,%pa1,%r_zero}, {%vb2,%vb3}, {%fo18,%fo19,%fd0,%fd1};
    mul.rn.f32 %fo20, %fo20, %fa; mul.rn.f32 %fo21, %fo21, %fa; mul.rn.f32 %fo22, %fo22, %fa; mul.rn.f32 %fo23, %fo23, %fa;
    ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%vb0, %vb1, %vb2, %vb3}, [%rd_v1 + 4096];
    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%fo20,%fo21,%fd0,%fd1}, {%pa0,%r_zero,%pa1,%r_zero}, {%vb0,%vb1}, {%fo20,%fo21,%fd0,%fd1};
    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%fo22,%fo23,%fd0,%fd1}, {%pa0,%r_zero,%pa1,%r_zero}, {%vb2,%vb3}, {%fo22,%fo23,%fd0,%fd1};
    mul.rn.f32 %fo24, %fo24, %fa; mul.rn.f32 %fo25, %fo25, %fa; mul.rn.f32 %fo26, %fo26, %fa; mul.rn.f32 %fo27, %fo27, %fa;
    ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%vb0, %vb1, %vb2, %vb3}, [%rd_v2 + 4096];
    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%fo24,%fo25,%fd0,%fd1}, {%pa0,%r_zero,%pa1,%r_zero}, {%vb0,%vb1}, {%fo24,%fo25,%fd0,%fd1};
    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%fo26,%fo27,%fd0,%fd1}, {%pa0,%r_zero,%pa1,%r_zero}, {%vb2,%vb3}, {%fo26,%fo27,%fd0,%fd1};
    mul.rn.f32 %fo28, %fo28, %fa; mul.rn.f32 %fo29, %fo29, %fa; mul.rn.f32 %fo30, %fo30, %fa; mul.rn.f32 %fo31, %fo31, %fa;
    ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%vb0, %vb1, %vb2, %vb3}, [%rd_v3 + 4096];
    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%fo28,%fo29,%fd0,%fd1}, {%pa0,%r_zero,%pa1,%r_zero}, {%vb0,%vb1}, {%fo28,%fo29,%fd0,%fd1};
    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%fo30,%fo31,%fd0,%fd1}, {%pa0,%r_zero,%pa1,%r_zero}, {%vb2,%vb3}, {%fo30,%fo31,%fd0,%fd1};
    mul.rn.f32 %fo32, %fo32, %fa; mul.rn.f32 %fo33, %fo33, %fa; mul.rn.f32 %fo34, %fo34, %fa; mul.rn.f32 %fo35, %fo35, %fa;
    ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%vb0, %vb1, %vb2, %vb3}, [%rd_v0 + 8192];
    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%fo32,%fo33,%fd0,%fd1}, {%pa0,%r_zero,%pa1,%r_zero}, {%vb0,%vb1}, {%fo32,%fo33,%fd0,%fd1};
    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%fo34,%fo35,%fd0,%fd1}, {%pa0,%r_zero,%pa1,%r_zero}, {%vb2,%vb3}, {%fo34,%fo35,%fd0,%fd1};
    mul.rn.f32 %fo36, %fo36, %fa; mul.rn.f32 %fo37, %fo37, %fa; mul.rn.f32 %fo38, %fo38, %fa; mul.rn.f32 %fo39, %fo39, %fa;
    ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%vb0, %vb1, %vb2, %vb3}, [%rd_v1 + 8192];
    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%fo36,%fo37,%fd0,%fd1}, {%pa0,%r_zero,%pa1,%r_zero}, {%vb0,%vb1}, {%fo36,%fo37,%fd0,%fd1};
    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%fo38,%fo39,%fd0,%fd1}, {%pa0,%r_zero,%pa1,%r_zero}, {%vb2,%vb3}, {%fo38,%fo39,%fd0,%fd1};
    mul.rn.f32 %fo40, %fo40, %fa; mul.rn.f32 %fo41, %fo41, %fa; mul.rn.f32 %fo42, %fo42, %fa; mul.rn.f32 %fo43, %fo43, %fa;
    ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%vb0, %vb1, %vb2, %vb3}, [%rd_v2 + 8192];
    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%fo40,%fo41,%fd0,%fd1}, {%pa0,%r_zero,%pa1,%r_zero}, {%vb0,%vb1}, {%fo40,%fo41,%fd0,%fd1};
    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%fo42,%fo43,%fd0,%fd1}, {%pa0,%r_zero,%pa1,%r_zero}, {%vb2,%vb3}, {%fo42,%fo43,%fd0,%fd1};
    mul.rn.f32 %fo44, %fo44, %fa; mul.rn.f32 %fo45, %fo45, %fa; mul.rn.f32 %fo46, %fo46, %fa; mul.rn.f32 %fo47, %fo47, %fa;
    ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%vb0, %vb1, %vb2, %vb3}, [%rd_v3 + 8192];
    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%fo44,%fo45,%fd0,%fd1}, {%pa0,%r_zero,%pa1,%r_zero}, {%vb0,%vb1}, {%fo44,%fo45,%fd0,%fd1};
    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%fo46,%fo47,%fd0,%fd1}, {%pa0,%r_zero,%pa1,%r_zero}, {%vb2,%vb3}, {%fo46,%fo47,%fd0,%fd1};
    mul.rn.f32 %fo48, %fo48, %fa; mul.rn.f32 %fo49, %fo49, %fa; mul.rn.f32 %fo50, %fo50, %fa; mul.rn.f32 %fo51, %fo51, %fa;
    ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%vb0, %vb1, %vb2, %vb3}, [%rd_v0 + 12288];
    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%fo48,%fo49,%fd0,%fd1}, {%pa0,%r_zero,%pa1,%r_zero}, {%vb0,%vb1}, {%fo48,%fo49,%fd0,%fd1};
    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%fo50,%fo51,%fd0,%fd1}, {%pa0,%r_zero,%pa1,%r_zero}, {%vb2,%vb3}, {%fo50,%fo51,%fd0,%fd1};
    mul.rn.f32 %fo52, %fo52, %fa; mul.rn.f32 %fo53, %fo53, %fa; mul.rn.f32 %fo54, %fo54, %fa; mul.rn.f32 %fo55, %fo55, %fa;
    ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%vb0, %vb1, %vb2, %vb3}, [%rd_v1 + 12288];
    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%fo52,%fo53,%fd0,%fd1}, {%pa0,%r_zero,%pa1,%r_zero}, {%vb0,%vb1}, {%fo52,%fo53,%fd0,%fd1};
    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%fo54,%fo55,%fd0,%fd1}, {%pa0,%r_zero,%pa1,%r_zero}, {%vb2,%vb3}, {%fo54,%fo55,%fd0,%fd1};
    mul.rn.f32 %fo56, %fo56, %fa; mul.rn.f32 %fo57, %fo57, %fa; mul.rn.f32 %fo58, %fo58, %fa; mul.rn.f32 %fo59, %fo59, %fa;
    ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%vb0, %vb1, %vb2, %vb3}, [%rd_v2 + 12288];
    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%fo56,%fo57,%fd0,%fd1}, {%pa0,%r_zero,%pa1,%r_zero}, {%vb0,%vb1}, {%fo56,%fo57,%fd0,%fd1};
    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%fo58,%fo59,%fd0,%fd1}, {%pa0,%r_zero,%pa1,%r_zero}, {%vb2,%vb3}, {%fo58,%fo59,%fd0,%fd1};
    mul.rn.f32 %fo60, %fo60, %fa; mul.rn.f32 %fo61, %fo61, %fa; mul.rn.f32 %fo62, %fo62, %fa; mul.rn.f32 %fo63, %fo63, %fa;
    ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%vb0, %vb1, %vb2, %vb3}, [%rd_v3 + 12288];
    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%fo60,%fo61,%fd0,%fd1}, {%pa0,%r_zero,%pa1,%r_zero}, {%vb0,%vb1}, {%fo60,%fo61,%fd0,%fd1};
    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%fo62,%fo63,%fd0,%fd1}, {%pa0,%r_zero,%pa1,%r_zero}, {%vb2,%vb3}, {%fo62,%fo63,%fd0,%fd1};
    ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%vb0, %vb1, %vb2, %vb3}, [%rd_v0 + 2048];
    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%fo0,%fo1,%fd0,%fd1}, {%pa2,%r_zero,%pa3,%r_zero}, {%vb0,%vb1}, {%fo0,%fo1,%fd0,%fd1};
    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%fo2,%fo3,%fd0,%fd1}, {%pa2,%r_zero,%pa3,%r_zero}, {%vb2,%vb3}, {%fo2,%fo3,%fd0,%fd1};
    ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%vb0, %vb1, %vb2, %vb3}, [%rd_v1 + 2048];
    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%fo4,%fo5,%fd0,%fd1}, {%pa2,%r_zero,%pa3,%r_zero}, {%vb0,%vb1}, {%fo4,%fo5,%fd0,%fd1};
    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%fo6,%fo7,%fd0,%fd1}, {%pa2,%r_zero,%pa3,%r_zero}, {%vb2,%vb3}, {%fo6,%fo7,%fd0,%fd1};
    ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%vb0, %vb1, %vb2, %vb3}, [%rd_v2 + 2048];
    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%fo8,%fo9,%fd0,%fd1}, {%pa2,%r_zero,%pa3,%r_zero}, {%vb0,%vb1}, {%fo8,%fo9,%fd0,%fd1};
    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%fo10,%fo11,%fd0,%fd1}, {%pa2,%r_zero,%pa3,%r_zero}, {%vb2,%vb3}, {%fo10,%fo11,%fd0,%fd1};
    ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%vb0, %vb1, %vb2, %vb3}, [%rd_v3 + 2048];
    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%fo12,%fo13,%fd0,%fd1}, {%pa2,%r_zero,%pa3,%r_zero}, {%vb0,%vb1}, {%fo12,%fo13,%fd0,%fd1};
    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%fo14,%fo15,%fd0,%fd1}, {%pa2,%r_zero,%pa3,%r_zero}, {%vb2,%vb3}, {%fo14,%fo15,%fd0,%fd1};
    ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%vb0, %vb1, %vb2, %vb3}, [%rd_v0 + 6144];
    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%fo16,%fo17,%fd0,%fd1}, {%pa2,%r_zero,%pa3,%r_zero}, {%vb0,%vb1}, {%fo16,%fo17,%fd0,%fd1};
    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%fo18,%fo19,%fd0,%fd1}, {%pa2,%r_zero,%pa3,%r_zero}, {%vb2,%vb3}, {%fo18,%fo19,%fd0,%fd1};
    ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%vb0, %vb1, %vb2, %vb3}, [%rd_v1 + 6144];
    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%fo20,%fo21,%fd0,%fd1}, {%pa2,%r_zero,%pa3,%r_zero}, {%vb0,%vb1}, {%fo20,%fo21,%fd0,%fd1};
    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%fo22,%fo23,%fd0,%fd1}, {%pa2,%r_zero,%pa3,%r_zero}, {%vb2,%vb3}, {%fo22,%fo23,%fd0,%fd1};
    ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%vb0, %vb1, %vb2, %vb3}, [%rd_v2 + 6144];
    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%fo24,%fo25,%fd0,%fd1}, {%pa2,%r_zero,%pa3,%r_zero}, {%vb0,%vb1}, {%fo24,%fo25,%fd0,%fd1};
    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%fo26,%fo27,%fd0,%fd1}, {%pa2,%r_zero,%pa3,%r_zero}, {%vb2,%vb3}, {%fo26,%fo27,%fd0,%fd1};
    ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%vb0, %vb1, %vb2, %vb3}, [%rd_v3 + 6144];
    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%fo28,%fo29,%fd0,%fd1}, {%pa2,%r_zero,%pa3,%r_zero}, {%vb0,%vb1}, {%fo28,%fo29,%fd0,%fd1};
    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%fo30,%fo31,%fd0,%fd1}, {%pa2,%r_zero,%pa3,%r_zero}, {%vb2,%vb3}, {%fo30,%fo31,%fd0,%fd1};
    ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%vb0, %vb1, %vb2, %vb3}, [%rd_v0 + 10240];
    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%fo32,%fo33,%fd0,%fd1}, {%pa2,%r_zero,%pa3,%r_zero}, {%vb0,%vb1}, {%fo32,%fo33,%fd0,%fd1};
    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%fo34,%fo35,%fd0,%fd1}, {%pa2,%r_zero,%pa3,%r_zero}, {%vb2,%vb3}, {%fo34,%fo35,%fd0,%fd1};
    ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%vb0, %vb1, %vb2, %vb3}, [%rd_v1 + 10240];
    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%fo36,%fo37,%fd0,%fd1}, {%pa2,%r_zero,%pa3,%r_zero}, {%vb0,%vb1}, {%fo36,%fo37,%fd0,%fd1};
    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%fo38,%fo39,%fd0,%fd1}, {%pa2,%r_zero,%pa3,%r_zero}, {%vb2,%vb3}, {%fo38,%fo39,%fd0,%fd1};
    ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%vb0, %vb1, %vb2, %vb3}, [%rd_v2 + 10240];
    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%fo40,%fo41,%fd0,%fd1}, {%pa2,%r_zero,%pa3,%r_zero}, {%vb0,%vb1}, {%fo40,%fo41,%fd0,%fd1};
    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%fo42,%fo43,%fd0,%fd1}, {%pa2,%r_zero,%pa3,%r_zero}, {%vb2,%vb3}, {%fo42,%fo43,%fd0,%fd1};
    ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%vb0, %vb1, %vb2, %vb3}, [%rd_v3 + 10240];
    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%fo44,%fo45,%fd0,%fd1}, {%pa2,%r_zero,%pa3,%r_zero}, {%vb0,%vb1}, {%fo44,%fo45,%fd0,%fd1};
    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%fo46,%fo47,%fd0,%fd1}, {%pa2,%r_zero,%pa3,%r_zero}, {%vb2,%vb3}, {%fo46,%fo47,%fd0,%fd1};
    ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%vb0, %vb1, %vb2, %vb3}, [%rd_v0 + 14336];
    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%fo48,%fo49,%fd0,%fd1}, {%pa2,%r_zero,%pa3,%r_zero}, {%vb0,%vb1}, {%fo48,%fo49,%fd0,%fd1};
    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%fo50,%fo51,%fd0,%fd1}, {%pa2,%r_zero,%pa3,%r_zero}, {%vb2,%vb3}, {%fo50,%fo51,%fd0,%fd1};
    ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%vb0, %vb1, %vb2, %vb3}, [%rd_v1 + 14336];
    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%fo52,%fo53,%fd0,%fd1}, {%pa2,%r_zero,%pa3,%r_zero}, {%vb0,%vb1}, {%fo52,%fo53,%fd0,%fd1};
    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%fo54,%fo55,%fd0,%fd1}, {%pa2,%r_zero,%pa3,%r_zero}, {%vb2,%vb3}, {%fo54,%fo55,%fd0,%fd1};
    ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%vb0, %vb1, %vb2, %vb3}, [%rd_v2 + 14336];
    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%fo56,%fo57,%fd0,%fd1}, {%pa2,%r_zero,%pa3,%r_zero}, {%vb0,%vb1}, {%fo56,%fo57,%fd0,%fd1};
    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%fo58,%fo59,%fd0,%fd1}, {%pa2,%r_zero,%pa3,%r_zero}, {%vb2,%vb3}, {%fo58,%fo59,%fd0,%fd1};
    ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%vb0, %vb1, %vb2, %vb3}, [%rd_v3 + 14336];
    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%fo60,%fo61,%fd0,%fd1}, {%pa2,%r_zero,%pa3,%r_zero}, {%vb0,%vb1}, {%fo60,%fo61,%fd0,%fd1};
    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%fo62,%fo63,%fd0,%fd1}, {%pa2,%r_zero,%pa3,%r_zero}, {%vb2,%vb3}, {%fo62,%fo63,%fd0,%fd1};

    @!%p9 bra L_B1_EPI;
    mov.u32 %r_base, %r_nb;
    mov.u32 %r_my_phys, %r_phys_nxt;
    bra L_B1_LOOP;

L_B1_EPI:
    setp.gt.f32 %p4, %fl, 0.0;
    rcp.approx.f32 %fa, %fl;
    selp.f32 %fa, %fa, 0.0, %p4;

    // Out / Gate base: (global_row*4096 + (kv_h*8 + gid)*256 + tid_g*2) * 4
    shl.b32 %r35, %r5, 3; add.u32 %r35, %r35, %r1;
    shl.b32 %r36, %r7, 12; shl.b32 %r35, %r35, 8; add.u32 %r36, %r36, %r35;
    shl.b32 %r35, %r2, 1; add.u32 %r36, %r36, %r35;
    cvt.u64.u32 %rd25, %r36; shl.b64 %rd25, %rd25, 2;
    add.u64 %rd26, %rd1, %rd25;    // gate ptr
    add.u64 %rd27, %rd8, %rd25;    // out ptr

    mul.rn.f32 %fo0, %fo0, %fa; mul.rn.f32 %fo1, %fo1, %fa;
    @!%p10 bra L_B1_ST_0;
    ld.global.v2.f32 {%fg0, %fg1}, [%rd26 +    0];
    mul.rn.f32 %fg0, %fg0, 0fBFB8AA3B; ex2.approx.f32 %fg0, %fg0; add.rn.f32 %fg0, %fg0, 1.0; rcp.approx.f32 %fg0, %fg0;
    mul.rn.f32 %fg1, %fg1, 0fBFB8AA3B; ex2.approx.f32 %fg1, %fg1; add.rn.f32 %fg1, %fg1, 1.0; rcp.approx.f32 %fg1, %fg1;
    mul.rn.f32 %fo0, %fo0, %fg0; mul.rn.f32 %fo1, %fo1, %fg1;
L_B1_ST_0:
    st.global.v2.f32 [%rd27 +    0], {%fo0, %fo1};
    mul.rn.f32 %fo2, %fo2, %fa; mul.rn.f32 %fo3, %fo3, %fa;
    @!%p10 bra L_B1_ST_1;
    ld.global.v2.f32 {%fg0, %fg1}, [%rd26 +   32];
    mul.rn.f32 %fg0, %fg0, 0fBFB8AA3B; ex2.approx.f32 %fg0, %fg0; add.rn.f32 %fg0, %fg0, 1.0; rcp.approx.f32 %fg0, %fg0;
    mul.rn.f32 %fg1, %fg1, 0fBFB8AA3B; ex2.approx.f32 %fg1, %fg1; add.rn.f32 %fg1, %fg1, 1.0; rcp.approx.f32 %fg1, %fg1;
    mul.rn.f32 %fo2, %fo2, %fg0; mul.rn.f32 %fo3, %fo3, %fg1;
L_B1_ST_1:
    st.global.v2.f32 [%rd27 +   32], {%fo2, %fo3};
    mul.rn.f32 %fo4, %fo4, %fa; mul.rn.f32 %fo5, %fo5, %fa;
    @!%p10 bra L_B1_ST_2;
    ld.global.v2.f32 {%fg0, %fg1}, [%rd26 +   64];
    mul.rn.f32 %fg0, %fg0, 0fBFB8AA3B; ex2.approx.f32 %fg0, %fg0; add.rn.f32 %fg0, %fg0, 1.0; rcp.approx.f32 %fg0, %fg0;
    mul.rn.f32 %fg1, %fg1, 0fBFB8AA3B; ex2.approx.f32 %fg1, %fg1; add.rn.f32 %fg1, %fg1, 1.0; rcp.approx.f32 %fg1, %fg1;
    mul.rn.f32 %fo4, %fo4, %fg0; mul.rn.f32 %fo5, %fo5, %fg1;
L_B1_ST_2:
    st.global.v2.f32 [%rd27 +   64], {%fo4, %fo5};
    mul.rn.f32 %fo6, %fo6, %fa; mul.rn.f32 %fo7, %fo7, %fa;
    @!%p10 bra L_B1_ST_3;
    ld.global.v2.f32 {%fg0, %fg1}, [%rd26 +   96];
    mul.rn.f32 %fg0, %fg0, 0fBFB8AA3B; ex2.approx.f32 %fg0, %fg0; add.rn.f32 %fg0, %fg0, 1.0; rcp.approx.f32 %fg0, %fg0;
    mul.rn.f32 %fg1, %fg1, 0fBFB8AA3B; ex2.approx.f32 %fg1, %fg1; add.rn.f32 %fg1, %fg1, 1.0; rcp.approx.f32 %fg1, %fg1;
    mul.rn.f32 %fo6, %fo6, %fg0; mul.rn.f32 %fo7, %fo7, %fg1;
L_B1_ST_3:
    st.global.v2.f32 [%rd27 +   96], {%fo6, %fo7};
    mul.rn.f32 %fo8, %fo8, %fa; mul.rn.f32 %fo9, %fo9, %fa;
    @!%p10 bra L_B1_ST_4;
    ld.global.v2.f32 {%fg0, %fg1}, [%rd26 +  128];
    mul.rn.f32 %fg0, %fg0, 0fBFB8AA3B; ex2.approx.f32 %fg0, %fg0; add.rn.f32 %fg0, %fg0, 1.0; rcp.approx.f32 %fg0, %fg0;
    mul.rn.f32 %fg1, %fg1, 0fBFB8AA3B; ex2.approx.f32 %fg1, %fg1; add.rn.f32 %fg1, %fg1, 1.0; rcp.approx.f32 %fg1, %fg1;
    mul.rn.f32 %fo8, %fo8, %fg0; mul.rn.f32 %fo9, %fo9, %fg1;
L_B1_ST_4:
    st.global.v2.f32 [%rd27 +  128], {%fo8, %fo9};
    mul.rn.f32 %fo10, %fo10, %fa; mul.rn.f32 %fo11, %fo11, %fa;
    @!%p10 bra L_B1_ST_5;
    ld.global.v2.f32 {%fg0, %fg1}, [%rd26 +  160];
    mul.rn.f32 %fg0, %fg0, 0fBFB8AA3B; ex2.approx.f32 %fg0, %fg0; add.rn.f32 %fg0, %fg0, 1.0; rcp.approx.f32 %fg0, %fg0;
    mul.rn.f32 %fg1, %fg1, 0fBFB8AA3B; ex2.approx.f32 %fg1, %fg1; add.rn.f32 %fg1, %fg1, 1.0; rcp.approx.f32 %fg1, %fg1;
    mul.rn.f32 %fo10, %fo10, %fg0; mul.rn.f32 %fo11, %fo11, %fg1;
L_B1_ST_5:
    st.global.v2.f32 [%rd27 +  160], {%fo10, %fo11};
    mul.rn.f32 %fo12, %fo12, %fa; mul.rn.f32 %fo13, %fo13, %fa;
    @!%p10 bra L_B1_ST_6;
    ld.global.v2.f32 {%fg0, %fg1}, [%rd26 +  192];
    mul.rn.f32 %fg0, %fg0, 0fBFB8AA3B; ex2.approx.f32 %fg0, %fg0; add.rn.f32 %fg0, %fg0, 1.0; rcp.approx.f32 %fg0, %fg0;
    mul.rn.f32 %fg1, %fg1, 0fBFB8AA3B; ex2.approx.f32 %fg1, %fg1; add.rn.f32 %fg1, %fg1, 1.0; rcp.approx.f32 %fg1, %fg1;
    mul.rn.f32 %fo12, %fo12, %fg0; mul.rn.f32 %fo13, %fo13, %fg1;
L_B1_ST_6:
    st.global.v2.f32 [%rd27 +  192], {%fo12, %fo13};
    mul.rn.f32 %fo14, %fo14, %fa; mul.rn.f32 %fo15, %fo15, %fa;
    @!%p10 bra L_B1_ST_7;
    ld.global.v2.f32 {%fg0, %fg1}, [%rd26 +  224];
    mul.rn.f32 %fg0, %fg0, 0fBFB8AA3B; ex2.approx.f32 %fg0, %fg0; add.rn.f32 %fg0, %fg0, 1.0; rcp.approx.f32 %fg0, %fg0;
    mul.rn.f32 %fg1, %fg1, 0fBFB8AA3B; ex2.approx.f32 %fg1, %fg1; add.rn.f32 %fg1, %fg1, 1.0; rcp.approx.f32 %fg1, %fg1;
    mul.rn.f32 %fo14, %fo14, %fg0; mul.rn.f32 %fo15, %fo15, %fg1;
L_B1_ST_7:
    st.global.v2.f32 [%rd27 +  224], {%fo14, %fo15};
    mul.rn.f32 %fo16, %fo16, %fa; mul.rn.f32 %fo17, %fo17, %fa;
    @!%p10 bra L_B1_ST_8;
    ld.global.v2.f32 {%fg0, %fg1}, [%rd26 +  256];
    mul.rn.f32 %fg0, %fg0, 0fBFB8AA3B; ex2.approx.f32 %fg0, %fg0; add.rn.f32 %fg0, %fg0, 1.0; rcp.approx.f32 %fg0, %fg0;
    mul.rn.f32 %fg1, %fg1, 0fBFB8AA3B; ex2.approx.f32 %fg1, %fg1; add.rn.f32 %fg1, %fg1, 1.0; rcp.approx.f32 %fg1, %fg1;
    mul.rn.f32 %fo16, %fo16, %fg0; mul.rn.f32 %fo17, %fo17, %fg1;
L_B1_ST_8:
    st.global.v2.f32 [%rd27 +  256], {%fo16, %fo17};
    mul.rn.f32 %fo18, %fo18, %fa; mul.rn.f32 %fo19, %fo19, %fa;
    @!%p10 bra L_B1_ST_9;
    ld.global.v2.f32 {%fg0, %fg1}, [%rd26 +  288];
    mul.rn.f32 %fg0, %fg0, 0fBFB8AA3B; ex2.approx.f32 %fg0, %fg0; add.rn.f32 %fg0, %fg0, 1.0; rcp.approx.f32 %fg0, %fg0;
    mul.rn.f32 %fg1, %fg1, 0fBFB8AA3B; ex2.approx.f32 %fg1, %fg1; add.rn.f32 %fg1, %fg1, 1.0; rcp.approx.f32 %fg1, %fg1;
    mul.rn.f32 %fo18, %fo18, %fg0; mul.rn.f32 %fo19, %fo19, %fg1;
L_B1_ST_9:
    st.global.v2.f32 [%rd27 +  288], {%fo18, %fo19};
    mul.rn.f32 %fo20, %fo20, %fa; mul.rn.f32 %fo21, %fo21, %fa;
    @!%p10 bra L_B1_ST_10;
    ld.global.v2.f32 {%fg0, %fg1}, [%rd26 +  320];
    mul.rn.f32 %fg0, %fg0, 0fBFB8AA3B; ex2.approx.f32 %fg0, %fg0; add.rn.f32 %fg0, %fg0, 1.0; rcp.approx.f32 %fg0, %fg0;
    mul.rn.f32 %fg1, %fg1, 0fBFB8AA3B; ex2.approx.f32 %fg1, %fg1; add.rn.f32 %fg1, %fg1, 1.0; rcp.approx.f32 %fg1, %fg1;
    mul.rn.f32 %fo20, %fo20, %fg0; mul.rn.f32 %fo21, %fo21, %fg1;
L_B1_ST_10:
    st.global.v2.f32 [%rd27 +  320], {%fo20, %fo21};
    mul.rn.f32 %fo22, %fo22, %fa; mul.rn.f32 %fo23, %fo23, %fa;
    @!%p10 bra L_B1_ST_11;
    ld.global.v2.f32 {%fg0, %fg1}, [%rd26 +  352];
    mul.rn.f32 %fg0, %fg0, 0fBFB8AA3B; ex2.approx.f32 %fg0, %fg0; add.rn.f32 %fg0, %fg0, 1.0; rcp.approx.f32 %fg0, %fg0;
    mul.rn.f32 %fg1, %fg1, 0fBFB8AA3B; ex2.approx.f32 %fg1, %fg1; add.rn.f32 %fg1, %fg1, 1.0; rcp.approx.f32 %fg1, %fg1;
    mul.rn.f32 %fo22, %fo22, %fg0; mul.rn.f32 %fo23, %fo23, %fg1;
L_B1_ST_11:
    st.global.v2.f32 [%rd27 +  352], {%fo22, %fo23};
    mul.rn.f32 %fo24, %fo24, %fa; mul.rn.f32 %fo25, %fo25, %fa;
    @!%p10 bra L_B1_ST_12;
    ld.global.v2.f32 {%fg0, %fg1}, [%rd26 +  384];
    mul.rn.f32 %fg0, %fg0, 0fBFB8AA3B; ex2.approx.f32 %fg0, %fg0; add.rn.f32 %fg0, %fg0, 1.0; rcp.approx.f32 %fg0, %fg0;
    mul.rn.f32 %fg1, %fg1, 0fBFB8AA3B; ex2.approx.f32 %fg1, %fg1; add.rn.f32 %fg1, %fg1, 1.0; rcp.approx.f32 %fg1, %fg1;
    mul.rn.f32 %fo24, %fo24, %fg0; mul.rn.f32 %fo25, %fo25, %fg1;
L_B1_ST_12:
    st.global.v2.f32 [%rd27 +  384], {%fo24, %fo25};
    mul.rn.f32 %fo26, %fo26, %fa; mul.rn.f32 %fo27, %fo27, %fa;
    @!%p10 bra L_B1_ST_13;
    ld.global.v2.f32 {%fg0, %fg1}, [%rd26 +  416];
    mul.rn.f32 %fg0, %fg0, 0fBFB8AA3B; ex2.approx.f32 %fg0, %fg0; add.rn.f32 %fg0, %fg0, 1.0; rcp.approx.f32 %fg0, %fg0;
    mul.rn.f32 %fg1, %fg1, 0fBFB8AA3B; ex2.approx.f32 %fg1, %fg1; add.rn.f32 %fg1, %fg1, 1.0; rcp.approx.f32 %fg1, %fg1;
    mul.rn.f32 %fo26, %fo26, %fg0; mul.rn.f32 %fo27, %fo27, %fg1;
L_B1_ST_13:
    st.global.v2.f32 [%rd27 +  416], {%fo26, %fo27};
    mul.rn.f32 %fo28, %fo28, %fa; mul.rn.f32 %fo29, %fo29, %fa;
    @!%p10 bra L_B1_ST_14;
    ld.global.v2.f32 {%fg0, %fg1}, [%rd26 +  448];
    mul.rn.f32 %fg0, %fg0, 0fBFB8AA3B; ex2.approx.f32 %fg0, %fg0; add.rn.f32 %fg0, %fg0, 1.0; rcp.approx.f32 %fg0, %fg0;
    mul.rn.f32 %fg1, %fg1, 0fBFB8AA3B; ex2.approx.f32 %fg1, %fg1; add.rn.f32 %fg1, %fg1, 1.0; rcp.approx.f32 %fg1, %fg1;
    mul.rn.f32 %fo28, %fo28, %fg0; mul.rn.f32 %fo29, %fo29, %fg1;
L_B1_ST_14:
    st.global.v2.f32 [%rd27 +  448], {%fo28, %fo29};
    mul.rn.f32 %fo30, %fo30, %fa; mul.rn.f32 %fo31, %fo31, %fa;
    @!%p10 bra L_B1_ST_15;
    ld.global.v2.f32 {%fg0, %fg1}, [%rd26 +  480];
    mul.rn.f32 %fg0, %fg0, 0fBFB8AA3B; ex2.approx.f32 %fg0, %fg0; add.rn.f32 %fg0, %fg0, 1.0; rcp.approx.f32 %fg0, %fg0;
    mul.rn.f32 %fg1, %fg1, 0fBFB8AA3B; ex2.approx.f32 %fg1, %fg1; add.rn.f32 %fg1, %fg1, 1.0; rcp.approx.f32 %fg1, %fg1;
    mul.rn.f32 %fo30, %fo30, %fg0; mul.rn.f32 %fo31, %fo31, %fg1;
L_B1_ST_15:
    st.global.v2.f32 [%rd27 +  480], {%fo30, %fo31};
    mul.rn.f32 %fo32, %fo32, %fa; mul.rn.f32 %fo33, %fo33, %fa;
    @!%p10 bra L_B1_ST_16;
    ld.global.v2.f32 {%fg0, %fg1}, [%rd26 +  512];
    mul.rn.f32 %fg0, %fg0, 0fBFB8AA3B; ex2.approx.f32 %fg0, %fg0; add.rn.f32 %fg0, %fg0, 1.0; rcp.approx.f32 %fg0, %fg0;
    mul.rn.f32 %fg1, %fg1, 0fBFB8AA3B; ex2.approx.f32 %fg1, %fg1; add.rn.f32 %fg1, %fg1, 1.0; rcp.approx.f32 %fg1, %fg1;
    mul.rn.f32 %fo32, %fo32, %fg0; mul.rn.f32 %fo33, %fo33, %fg1;
L_B1_ST_16:
    st.global.v2.f32 [%rd27 +  512], {%fo32, %fo33};
    mul.rn.f32 %fo34, %fo34, %fa; mul.rn.f32 %fo35, %fo35, %fa;
    @!%p10 bra L_B1_ST_17;
    ld.global.v2.f32 {%fg0, %fg1}, [%rd26 +  544];
    mul.rn.f32 %fg0, %fg0, 0fBFB8AA3B; ex2.approx.f32 %fg0, %fg0; add.rn.f32 %fg0, %fg0, 1.0; rcp.approx.f32 %fg0, %fg0;
    mul.rn.f32 %fg1, %fg1, 0fBFB8AA3B; ex2.approx.f32 %fg1, %fg1; add.rn.f32 %fg1, %fg1, 1.0; rcp.approx.f32 %fg1, %fg1;
    mul.rn.f32 %fo34, %fo34, %fg0; mul.rn.f32 %fo35, %fo35, %fg1;
L_B1_ST_17:
    st.global.v2.f32 [%rd27 +  544], {%fo34, %fo35};
    mul.rn.f32 %fo36, %fo36, %fa; mul.rn.f32 %fo37, %fo37, %fa;
    @!%p10 bra L_B1_ST_18;
    ld.global.v2.f32 {%fg0, %fg1}, [%rd26 +  576];
    mul.rn.f32 %fg0, %fg0, 0fBFB8AA3B; ex2.approx.f32 %fg0, %fg0; add.rn.f32 %fg0, %fg0, 1.0; rcp.approx.f32 %fg0, %fg0;
    mul.rn.f32 %fg1, %fg1, 0fBFB8AA3B; ex2.approx.f32 %fg1, %fg1; add.rn.f32 %fg1, %fg1, 1.0; rcp.approx.f32 %fg1, %fg1;
    mul.rn.f32 %fo36, %fo36, %fg0; mul.rn.f32 %fo37, %fo37, %fg1;
L_B1_ST_18:
    st.global.v2.f32 [%rd27 +  576], {%fo36, %fo37};
    mul.rn.f32 %fo38, %fo38, %fa; mul.rn.f32 %fo39, %fo39, %fa;
    @!%p10 bra L_B1_ST_19;
    ld.global.v2.f32 {%fg0, %fg1}, [%rd26 +  608];
    mul.rn.f32 %fg0, %fg0, 0fBFB8AA3B; ex2.approx.f32 %fg0, %fg0; add.rn.f32 %fg0, %fg0, 1.0; rcp.approx.f32 %fg0, %fg0;
    mul.rn.f32 %fg1, %fg1, 0fBFB8AA3B; ex2.approx.f32 %fg1, %fg1; add.rn.f32 %fg1, %fg1, 1.0; rcp.approx.f32 %fg1, %fg1;
    mul.rn.f32 %fo38, %fo38, %fg0; mul.rn.f32 %fo39, %fo39, %fg1;
L_B1_ST_19:
    st.global.v2.f32 [%rd27 +  608], {%fo38, %fo39};
    mul.rn.f32 %fo40, %fo40, %fa; mul.rn.f32 %fo41, %fo41, %fa;
    @!%p10 bra L_B1_ST_20;
    ld.global.v2.f32 {%fg0, %fg1}, [%rd26 +  640];
    mul.rn.f32 %fg0, %fg0, 0fBFB8AA3B; ex2.approx.f32 %fg0, %fg0; add.rn.f32 %fg0, %fg0, 1.0; rcp.approx.f32 %fg0, %fg0;
    mul.rn.f32 %fg1, %fg1, 0fBFB8AA3B; ex2.approx.f32 %fg1, %fg1; add.rn.f32 %fg1, %fg1, 1.0; rcp.approx.f32 %fg1, %fg1;
    mul.rn.f32 %fo40, %fo40, %fg0; mul.rn.f32 %fo41, %fo41, %fg1;
L_B1_ST_20:
    st.global.v2.f32 [%rd27 +  640], {%fo40, %fo41};
    mul.rn.f32 %fo42, %fo42, %fa; mul.rn.f32 %fo43, %fo43, %fa;
    @!%p10 bra L_B1_ST_21;
    ld.global.v2.f32 {%fg0, %fg1}, [%rd26 +  672];
    mul.rn.f32 %fg0, %fg0, 0fBFB8AA3B; ex2.approx.f32 %fg0, %fg0; add.rn.f32 %fg0, %fg0, 1.0; rcp.approx.f32 %fg0, %fg0;
    mul.rn.f32 %fg1, %fg1, 0fBFB8AA3B; ex2.approx.f32 %fg1, %fg1; add.rn.f32 %fg1, %fg1, 1.0; rcp.approx.f32 %fg1, %fg1;
    mul.rn.f32 %fo42, %fo42, %fg0; mul.rn.f32 %fo43, %fo43, %fg1;
L_B1_ST_21:
    st.global.v2.f32 [%rd27 +  672], {%fo42, %fo43};
    mul.rn.f32 %fo44, %fo44, %fa; mul.rn.f32 %fo45, %fo45, %fa;
    @!%p10 bra L_B1_ST_22;
    ld.global.v2.f32 {%fg0, %fg1}, [%rd26 +  704];
    mul.rn.f32 %fg0, %fg0, 0fBFB8AA3B; ex2.approx.f32 %fg0, %fg0; add.rn.f32 %fg0, %fg0, 1.0; rcp.approx.f32 %fg0, %fg0;
    mul.rn.f32 %fg1, %fg1, 0fBFB8AA3B; ex2.approx.f32 %fg1, %fg1; add.rn.f32 %fg1, %fg1, 1.0; rcp.approx.f32 %fg1, %fg1;
    mul.rn.f32 %fo44, %fo44, %fg0; mul.rn.f32 %fo45, %fo45, %fg1;
L_B1_ST_22:
    st.global.v2.f32 [%rd27 +  704], {%fo44, %fo45};
    mul.rn.f32 %fo46, %fo46, %fa; mul.rn.f32 %fo47, %fo47, %fa;
    @!%p10 bra L_B1_ST_23;
    ld.global.v2.f32 {%fg0, %fg1}, [%rd26 +  736];
    mul.rn.f32 %fg0, %fg0, 0fBFB8AA3B; ex2.approx.f32 %fg0, %fg0; add.rn.f32 %fg0, %fg0, 1.0; rcp.approx.f32 %fg0, %fg0;
    mul.rn.f32 %fg1, %fg1, 0fBFB8AA3B; ex2.approx.f32 %fg1, %fg1; add.rn.f32 %fg1, %fg1, 1.0; rcp.approx.f32 %fg1, %fg1;
    mul.rn.f32 %fo46, %fo46, %fg0; mul.rn.f32 %fo47, %fo47, %fg1;
L_B1_ST_23:
    st.global.v2.f32 [%rd27 +  736], {%fo46, %fo47};
    mul.rn.f32 %fo48, %fo48, %fa; mul.rn.f32 %fo49, %fo49, %fa;
    @!%p10 bra L_B1_ST_24;
    ld.global.v2.f32 {%fg0, %fg1}, [%rd26 +  768];
    mul.rn.f32 %fg0, %fg0, 0fBFB8AA3B; ex2.approx.f32 %fg0, %fg0; add.rn.f32 %fg0, %fg0, 1.0; rcp.approx.f32 %fg0, %fg0;
    mul.rn.f32 %fg1, %fg1, 0fBFB8AA3B; ex2.approx.f32 %fg1, %fg1; add.rn.f32 %fg1, %fg1, 1.0; rcp.approx.f32 %fg1, %fg1;
    mul.rn.f32 %fo48, %fo48, %fg0; mul.rn.f32 %fo49, %fo49, %fg1;
L_B1_ST_24:
    st.global.v2.f32 [%rd27 +  768], {%fo48, %fo49};
    mul.rn.f32 %fo50, %fo50, %fa; mul.rn.f32 %fo51, %fo51, %fa;
    @!%p10 bra L_B1_ST_25;
    ld.global.v2.f32 {%fg0, %fg1}, [%rd26 +  800];
    mul.rn.f32 %fg0, %fg0, 0fBFB8AA3B; ex2.approx.f32 %fg0, %fg0; add.rn.f32 %fg0, %fg0, 1.0; rcp.approx.f32 %fg0, %fg0;
    mul.rn.f32 %fg1, %fg1, 0fBFB8AA3B; ex2.approx.f32 %fg1, %fg1; add.rn.f32 %fg1, %fg1, 1.0; rcp.approx.f32 %fg1, %fg1;
    mul.rn.f32 %fo50, %fo50, %fg0; mul.rn.f32 %fo51, %fo51, %fg1;
L_B1_ST_25:
    st.global.v2.f32 [%rd27 +  800], {%fo50, %fo51};
    mul.rn.f32 %fo52, %fo52, %fa; mul.rn.f32 %fo53, %fo53, %fa;
    @!%p10 bra L_B1_ST_26;
    ld.global.v2.f32 {%fg0, %fg1}, [%rd26 +  832];
    mul.rn.f32 %fg0, %fg0, 0fBFB8AA3B; ex2.approx.f32 %fg0, %fg0; add.rn.f32 %fg0, %fg0, 1.0; rcp.approx.f32 %fg0, %fg0;
    mul.rn.f32 %fg1, %fg1, 0fBFB8AA3B; ex2.approx.f32 %fg1, %fg1; add.rn.f32 %fg1, %fg1, 1.0; rcp.approx.f32 %fg1, %fg1;
    mul.rn.f32 %fo52, %fo52, %fg0; mul.rn.f32 %fo53, %fo53, %fg1;
L_B1_ST_26:
    st.global.v2.f32 [%rd27 +  832], {%fo52, %fo53};
    mul.rn.f32 %fo54, %fo54, %fa; mul.rn.f32 %fo55, %fo55, %fa;
    @!%p10 bra L_B1_ST_27;
    ld.global.v2.f32 {%fg0, %fg1}, [%rd26 +  864];
    mul.rn.f32 %fg0, %fg0, 0fBFB8AA3B; ex2.approx.f32 %fg0, %fg0; add.rn.f32 %fg0, %fg0, 1.0; rcp.approx.f32 %fg0, %fg0;
    mul.rn.f32 %fg1, %fg1, 0fBFB8AA3B; ex2.approx.f32 %fg1, %fg1; add.rn.f32 %fg1, %fg1, 1.0; rcp.approx.f32 %fg1, %fg1;
    mul.rn.f32 %fo54, %fo54, %fg0; mul.rn.f32 %fo55, %fo55, %fg1;
L_B1_ST_27:
    st.global.v2.f32 [%rd27 +  864], {%fo54, %fo55};
    mul.rn.f32 %fo56, %fo56, %fa; mul.rn.f32 %fo57, %fo57, %fa;
    @!%p10 bra L_B1_ST_28;
    ld.global.v2.f32 {%fg0, %fg1}, [%rd26 +  896];
    mul.rn.f32 %fg0, %fg0, 0fBFB8AA3B; ex2.approx.f32 %fg0, %fg0; add.rn.f32 %fg0, %fg0, 1.0; rcp.approx.f32 %fg0, %fg0;
    mul.rn.f32 %fg1, %fg1, 0fBFB8AA3B; ex2.approx.f32 %fg1, %fg1; add.rn.f32 %fg1, %fg1, 1.0; rcp.approx.f32 %fg1, %fg1;
    mul.rn.f32 %fo56, %fo56, %fg0; mul.rn.f32 %fo57, %fo57, %fg1;
L_B1_ST_28:
    st.global.v2.f32 [%rd27 +  896], {%fo56, %fo57};
    mul.rn.f32 %fo58, %fo58, %fa; mul.rn.f32 %fo59, %fo59, %fa;
    @!%p10 bra L_B1_ST_29;
    ld.global.v2.f32 {%fg0, %fg1}, [%rd26 +  928];
    mul.rn.f32 %fg0, %fg0, 0fBFB8AA3B; ex2.approx.f32 %fg0, %fg0; add.rn.f32 %fg0, %fg0, 1.0; rcp.approx.f32 %fg0, %fg0;
    mul.rn.f32 %fg1, %fg1, 0fBFB8AA3B; ex2.approx.f32 %fg1, %fg1; add.rn.f32 %fg1, %fg1, 1.0; rcp.approx.f32 %fg1, %fg1;
    mul.rn.f32 %fo58, %fo58, %fg0; mul.rn.f32 %fo59, %fo59, %fg1;
L_B1_ST_29:
    st.global.v2.f32 [%rd27 +  928], {%fo58, %fo59};
    mul.rn.f32 %fo60, %fo60, %fa; mul.rn.f32 %fo61, %fo61, %fa;
    @!%p10 bra L_B1_ST_30;
    ld.global.v2.f32 {%fg0, %fg1}, [%rd26 +  960];
    mul.rn.f32 %fg0, %fg0, 0fBFB8AA3B; ex2.approx.f32 %fg0, %fg0; add.rn.f32 %fg0, %fg0, 1.0; rcp.approx.f32 %fg0, %fg0;
    mul.rn.f32 %fg1, %fg1, 0fBFB8AA3B; ex2.approx.f32 %fg1, %fg1; add.rn.f32 %fg1, %fg1, 1.0; rcp.approx.f32 %fg1, %fg1;
    mul.rn.f32 %fo60, %fo60, %fg0; mul.rn.f32 %fo61, %fo61, %fg1;
L_B1_ST_30:
    st.global.v2.f32 [%rd27 +  960], {%fo60, %fo61};
    mul.rn.f32 %fo62, %fo62, %fa; mul.rn.f32 %fo63, %fo63, %fa;
    @!%p10 bra L_B1_ST_31;
    ld.global.v2.f32 {%fg0, %fg1}, [%rd26 +  992];
    mul.rn.f32 %fg0, %fg0, 0fBFB8AA3B; ex2.approx.f32 %fg0, %fg0; add.rn.f32 %fg0, %fg0, 1.0; rcp.approx.f32 %fg0, %fg0;
    mul.rn.f32 %fg1, %fg1, 0fBFB8AA3B; ex2.approx.f32 %fg1, %fg1; add.rn.f32 %fg1, %fg1, 1.0; rcp.approx.f32 %fg1, %fg1;
    mul.rn.f32 %fo62, %fo62, %fg0; mul.rn.f32 %fo63, %fo63, %fg1;
L_B1_ST_31:
    st.global.v2.f32 [%rd27 +  992], {%fo62, %fo63};
    ret;
}

// ============================================================================
// 14. q4_qsa_topk_radix_smem_f32
//     Exact 3-pass (11+11+10 bit) SMEM radix top-K for QSA indexer scores.
//     Single HBM read of d_scores into dynamic SMEM s_keys[vis_blocks], fused
//     with Pass 1 (bits 31..21, 2048 bins). Passes 2, 3, and ascending emit
//     run 100% from SMEM with 1 bar.sync per 256-element emit chunk.
//     0-ULP bit-identical to q4_qsa_topk_radix_f32.
//     Grid: (tile_m, 1, 1), Block: (256, 1, 1).
//     Dynamic SMEM: 8192 + round_up(vis_blocks, 256) * 4 bytes.
// ============================================================================
.extern .shared .align 16 .b8 s_dyn[];

.visible .entry q4_qsa_topk_radix_smem_f32(
    .param .u64 p_scores,
    .param .u64 p_out_idx,
    .param .u64 p_pos_arr,
    .param .u32 p_row_off,
    .param .u32 p_score_stride,
    .param .u32 p_topk,
    .param .u32 p_is_batched
)
{
    .shared .align 16 .u32 s_w[8];
    .shared .align 16 .u32 s_thresh[2];
    .reg .pred %p<9>;
    .reg .u32  %r<48>;
    .reg .s32  %rs<2>;
    .reg .u64  %rd<14>;

    ld.param.u64 %rd0, [p_scores];
    ld.param.u64 %rd1, [p_out_idx];
    ld.param.u64 %rd8, [p_pos_arr];
    ld.param.u32 %r0,  [p_row_off];
    ld.param.u32 %r1,  [p_score_stride];
    ld.param.u32 %r3,  [p_topk];
    ld.param.u32 %r4,  [p_is_batched];

    mov.u32 %r5, %ctaid.x;         // local m
    add.u32 %r36, %r0, %r5;        // global row = row_off + m
    mov.u32 %r6, %tid.x;           // 0..255
    shr.u32 %r7, %r6, 5;           // warp 0..7
    and.b32 %r8, %r6, 31;          // lane 0..31

    setp.ne.u32 %p0, %r4, 0;
    selp.u32 %r37, %r36, 0, %p0;
    cvt.u64.u32 %rd2, %r37; shl.b64 %rd2, %rd2, 2; add.u64 %rd2, %rd8, %rd2;
    ld.global.u32 %r9, [%rd2];
    @!%p0 add.u32 %r9, %r9, %r36;  // cur_pos
    add.u32 %r9, %r9, 1;
    shr.u32 %r9, %r9, 2;           // vis_blocks
    min.u32 %r9, %r9, %r1;         // clamp to score_stride

    setp.le.u32 %p0, %r9, %r3;
    @%p0 bra L_QTS_EX;
    mov.u32 %r10, %r3;             // kk = topk

    mul.wide.u32 %rd2, %r5, %r1; shl.b64 %rd2, %rd2, 2; add.u64 %rd2, %rd0, %rd2; // row_scores
    mul.wide.u32 %rd3, %r5, %r3; shl.b64 %rd3, %rd3, 2; add.u64 %rd3, %rd1, %rd3; // row_out

    mov.u64 %rd4, s_w; cvt.u64.u32 %rd5, %r7; shl.b64 %rd5, %rd5, 2; add.u64 %rd5, %rd4, %rd5;
    mov.u64 %rd9, s_dyn;           // s_hist[2048] (8192 B)
    add.u64 %rd10, %rd9, 8192;     // s_keys[vis_blocks] (u32)
    mov.u64 %rd11, s_thresh;

    // Clear s_hist[2048] (8 u32 per thread)
    mov.u32 %r40, 0;
    cvt.u64.u32 %rd6, %r6; shl.b64 %rd6, %rd6, 2; add.u64 %rd6, %rd9, %rd6;
    st.shared.u32 [%rd6 +    0], %r40; st.shared.u32 [%rd6 + 1024], %r40;
    st.shared.u32 [%rd6 + 2048], %r40; st.shared.u32 [%rd6 + 3072], %r40;
    st.shared.u32 [%rd6 + 4096], %r40; st.shared.u32 [%rd6 + 5120], %r40;
    st.shared.u32 [%rd6 + 6144], %r40; st.shared.u32 [%rd6 + 7168], %r40;
    bar.sync 0;

    // Pass 1 (bits 31..21, 2048 bins) fused with single HBM load -> s_keys
    mov.u32 %r12, 0;               // prefix
    mov.u32 %r39, 0;               // resolved_mask
    mov.u32 %r22, %r10;            // k_rem = kk
    mov.u32 %r16, %r6;
L_QTS_P1_SCAN:
    setp.ge.u32 %p1, %r16, %r9;
    @%p1 bra L_QTS_P1_DONE;
    cvt.u64.u32 %rd7, %r16; shl.b64 %rd7, %rd7, 2;
    add.u64 %rd12, %rd2, %rd7;
    ld.global.nc.u32 %r17, [%rd12];
    mov.b32 %rs0, %r17; shr.s32 %rs1, %rs0, 31; mov.b32 %r18, %rs1;
    or.b32 %r18, %r18, 0x80000000; xor.b32 %r17, %r17, %r18;
    add.u64 %rd13, %rd10, %rd7;
    st.shared.u32 [%rd13], %r17;
    setp.gt.u32 %p2, %r17, 0x007FFFFF;
    @!%p2 bra L_QTS_P1_NXT;
    shr.u32 %r42, %r17, 21;
    cvt.u64.u32 %rd12, %r42; shl.b64 %rd12, %rd12, 2; add.u64 %rd12, %rd9, %rd12;
    atom.shared.add.u32 %r43, [%rd12], 1;
L_QTS_P1_NXT:
    add.u32 %r16, %r16, 256;
    bra L_QTS_P1_SCAN;

L_QTS_P1_DONE:
    mov.u32 %r38, 21;              // shift = 21 (pass 1)
    mov.u32 %r44, 2047;            // n_bins - 1 (2047 for passes 1,2; 1023 for pass 3)
    mov.u32 %r45, 8;               // bins_per_thread (8 for 2048, 4 for 1024)
    bra L_QTS_REDUCE;

    // Passes 2 (shift=10, 2048 bins) and 3 (shift=0, 1024 bins) from SMEM s_keys
L_QTS_SMEM_PASS:
    st.shared.u32 [%rd6 +    0], %r40; st.shared.u32 [%rd6 + 1024], %r40;
    st.shared.u32 [%rd6 + 2048], %r40; st.shared.u32 [%rd6 + 3072], %r40;
    setp.eq.u32 %p1, %r45, 8;
    @%p1 st.shared.u32 [%rd6 + 4096], %r40; @%p1 st.shared.u32 [%rd6 + 5120], %r40;
    @%p1 st.shared.u32 [%rd6 + 6144], %r40; @%p1 st.shared.u32 [%rd6 + 7168], %r40;
    bar.sync 0;

    mov.u32 %r16, %r6;
L_QTS_SM_SCAN:
    setp.ge.u32 %p1, %r16, %r9;
    @%p1 bra L_QTS_REDUCE;
    cvt.u64.u32 %rd7, %r16; shl.b64 %rd7, %rd7, 2; add.u64 %rd13, %rd10, %rd7;
    ld.shared.u32 %r17, [%rd13];
    setp.gt.u32 %p2, %r17, 0x007FFFFF;
    and.b32 %r41, %r17, %r39;
    setp.eq.u32 %p3, %r41, %r12;
    and.pred %p2, %p2, %p3;
    @!%p2 bra L_QTS_SM_NXT;
    shr.u32 %r42, %r17, %r38;
    and.b32 %r42, %r42, %r44;
    cvt.u64.u32 %rd12, %r42; shl.b64 %rd12, %rd12, 2; add.u64 %rd12, %rd9, %rd12;
    atom.shared.add.u32 %r43, [%rd12], 1;
L_QTS_SM_NXT:
    add.u32 %r16, %r16, 256;
    bra L_QTS_SM_SCAN;

L_QTS_REDUCE:
    bar.sync 0;
    // Each thread tid sums %r45 descending bins starting at bin_hi = %r44 - tid * %r45
    mul.lo.u32 %r41, %r6, %r45;
    sub.u32 %r41, %r44, %r41;      // bin_hi
    mov.u32 %r15, 0;
    mov.u32 %r31, 0;
L_QTS_SUMG:
    setp.ge.u32 %p2, %r31, %r45;
    @%p2 bra L_QTS_SUMG_DONE;
    sub.u32 %r42, %r41, %r31;
    cvt.u64.u32 %rd12, %r42; shl.b64 %rd12, %rd12, 2; add.u64 %rd12, %rd9, %rd12;
    ld.shared.u32 %r43, [%rd12];
    add.u32 %r15, %r15, %r43;
    add.u32 %r31, %r31, 1;
    bra L_QTS_SUMG;
L_QTS_SUMG_DONE:
    mov.u32 %r42, %r15;            // orig group sum
    shfl.sync.up.b32 %r19, %r15,  1, 0, 0xffffffff; setp.ge.u32 %p2, %r8,  1; @%p2 add.u32 %r15, %r15, %r19;
    shfl.sync.up.b32 %r19, %r15,  2, 0, 0xffffffff; setp.ge.u32 %p2, %r8,  2; @%p2 add.u32 %r15, %r15, %r19;
    shfl.sync.up.b32 %r19, %r15,  4, 0, 0xffffffff; setp.ge.u32 %p2, %r8,  4; @%p2 add.u32 %r15, %r15, %r19;
    shfl.sync.up.b32 %r19, %r15,  8, 0, 0xffffffff; setp.ge.u32 %p2, %r8,  8; @%p2 add.u32 %r15, %r15, %r19;
    shfl.sync.up.b32 %r19, %r15, 16, 0, 0xffffffff; setp.ge.u32 %p2, %r8, 16; @%p2 add.u32 %r15, %r15, %r19;
    setp.eq.u32 %p2, %r8, 31;
    @%p2 st.shared.u32 [%rd5], %r15;
    setp.eq.u32 %p3, %r6, 0;
    @%p3 st.shared.u32 [%rd11 + 0], %r40;
    @%p3 st.shared.u32 [%rd11 + 4], %r40;
    bar.sync 0;

    mov.u32 %r20, 0;
    mov.u32 %r31, 0;
L_QTS_WP:
    setp.ge.u32 %p2, %r31, %r7;
    @%p2 bra L_QTS_WP_DONE;
    cvt.u64.u32 %rd12, %r31; shl.b64 %rd12, %rd12, 2; add.u64 %rd12, %rd4, %rd12;
    ld.shared.u32 %r32, [%rd12];
    add.u32 %r20, %r20, %r32;
    add.u32 %r31, %r31, 1;
    bra L_QTS_WP;
L_QTS_WP_DONE:
    add.u32 %r15, %r15, %r20;      // incl_group
    sub.u32 %r20, %r15, %r42;      // excl_group
    setp.lt.u32 %p2, %r20, %r22;
    setp.ge.u32 %p3, %r15, %r22;
    and.pred %p2, %p2, %p3;
    @!%p2 bra L_QTS_FIND_DONE;
    // Winning thread walks its 4 or 8 bins descending to pinpoint exact bin
    mov.u32 %r31, 0;
L_QTS_FIND:
    setp.ge.u32 %p3, %r31, %r45;
    @%p3 bra L_QTS_FIND_DONE;
    sub.u32 %r42, %r41, %r31;
    cvt.u64.u32 %rd12, %r42; shl.b64 %rd12, %rd12, 2; add.u64 %rd12, %rd9, %rd12;
    ld.shared.u32 %r43, [%rd12];
    add.u32 %r15, %r20, %r43;      // incl_bin
    setp.ge.u32 %p4, %r15, %r22;
    @%p4 sub.u32 %r43, %r22, %r20;
    @%p4 st.shared.u32 [%rd11 + 0], %r42;
    @%p4 st.shared.u32 [%rd11 + 4], %r43;
    @%p4 bra L_QTS_FIND_DONE;
    mov.u32 %r20, %r15;
    add.u32 %r31, %r31, 1;
    bra L_QTS_FIND;
L_QTS_FIND_DONE:
    bar.sync 0;

    ld.shared.u32 %r41, [%rd11 + 0];
    ld.shared.u32 %r22, [%rd11 + 4];
    shl.b32 %r41, %r41, %r38;
    or.b32 %r12, %r12, %r41;
    shl.b32 %r43, %r44, %r38;
    or.b32 %r39, %r39, %r43;
    bar.sync 0;

    setp.eq.u32 %p2, %r38, 0;
    @%p2 bra L_QTS_EMIT_INIT;
    setp.eq.u32 %p3, %r38, 21;
    @%p3 mov.u32 %r38, 10;
    @%p3 mov.u32 %r44, 2047;
    @%p3 mov.u32 %r45, 8;
    @!%p3 mov.u32 %r38, 0;
    @!%p3 mov.u32 %r44, 1023;
    @!%p3 mov.u32 %r45, 4;
    bra L_QTS_SMEM_PASS;

L_QTS_EMIT_INIT:
    // Emit ascending indices from s_keys with ONE packed warp count barrier per 256 elements.
    // Packed u32 in s_w[warp]: (eq_cnt << 16) | gt_cnt
    mov.u32 %r23, %lanemask_lt;
    mov.u32 %r24, 0;               // emitted_so_far
    mov.u32 %r25, 0;               // eq_taken_so_far
    mov.u32 %r26, 0;               // base
L_QTS_EMIT:
    setp.ge.u32 %p1, %r26, %r9;
    @%p1 bra L_QTS_EX;

    add.u32 %r16, %r26, %r6;
    setp.lt.u32 %p2, %r16, %r9;
    mov.u32 %r17, 0;
    @%p2 cvt.u64.u32 %rd7, %r16;
    @%p2 shl.b64 %rd7, %rd7, 2;
    @%p2 add.u64 %rd13, %rd10, %rd7;
    @%p2 ld.shared.u32 %r17, [%rd13];

    setp.gt.u32 %p3, %r17, 0x007FFFFF;
    and.pred %p2, %p2, %p3;
    setp.gt.u32 %p4, %r17, %r12;
    and.pred %p4, %p4, %p2;        // is_gt
    setp.eq.u32 %p5, %r17, %r12;
    and.pred %p5, %p5, %p2;        // is_eq

    vote.sync.ballot.b32 %r27, %p4, 0xffffffff;
    popc.b32 %r28, %r27;           // warp_gt
    vote.sync.ballot.b32 %r29, %p5, 0xffffffff;
    popc.b32 %r30, %r29;           // warp_eq
    shl.b32 %r31, %r30, 16; or.b32 %r31, %r31, %r28;
    setp.eq.u32 %p1, %r8, 0;
    @%p1 st.shared.u32 [%rd5], %r31;
    bar.sync 0;

    // Prefix sum BOTH warp_gt and warp_eq across warps 0..7 in ONE loop.
    mov.u32 %r32, 0;               // excl_gt
    mov.u32 %r33, 0;               // excl_eq
    mov.u32 %r34, 0;               // tot_gt
    mov.u32 %r35, 0;               // tot_eq
    mov.u32 %r31, 0;
L_QTS_WLOOP:
    setp.ge.u32 %p1, %r31, 8;
    @%p1 bra L_QTS_WDONE;
    cvt.u64.u32 %rd12, %r31; shl.b64 %rd12, %rd12, 2; add.u64 %rd12, %rd4, %rd12;
    ld.shared.u32 %r41, [%rd12];
    and.b32 %r42, %r41, 0xFFFF;    // w_gt
    shr.u32 %r43, %r41, 16;        // w_eq
    setp.lt.u32 %p3, %r31, %r7;
    @%p3 add.u32 %r32, %r32, %r42;
    @%p3 add.u32 %r33, %r33, %r43;
    add.u32 %r34, %r34, %r42;
    add.u32 %r35, %r35, %r43;
    add.u32 %r31, %r31, 1;
    bra L_QTS_WLOOP;
L_QTS_WDONE:
    // Notice: if a warp has eq elements that exceed k_rem, exact output pos for any thread is:
    //   prior_taken = emitted_so_far + excl_gt + min(excl_eq, k_rem - eq_taken_so_far) + lane_gt + min(lane_eq, rem_in_warp)
    // Simpler and exact: how many eq elements from earlier warps + earlier lanes were accepted?
    sub.u32 %r46, %r22, %r25;      // eq_rem_chunk = k_rem - eq_taken_so_far (unsigned >= 0 when r25 <= r22)
    setp.lt.u32 %p6, %r25, %r22;
    selp.u32 %r46, %r46, 0, %p6;
    min.u32 %r47, %r33, %r46;      // accepted_eq_before_my_warp
    sub.u32 %r41, %r46, %r47;      // eq_rem_in_my_warp
    and.b32 %r42, %r29, %r23; popc.b32 %r42, %r42; // lane_eq_before
    setp.lt.u32 %p6, %r42, %r41;
    and.pred %p6, %p5, %p6;        // take_eq
    or.pred %p7, %p4, %p6;         // take = is_gt || take_eq
    min.u32 %r43, %r42, %r41;      // accepted_eq_before_me_in_warp
    and.b32 %r42, %r27, %r23; popc.b32 %r42, %r42; // lane_gt_before
    add.u32 %r42, %r42, %r32;      // total gt before me in chunk
    add.u32 %r42, %r42, %r47;      // + accepted eq before my warp
    add.u32 %r42, %r42, %r43;      // + accepted eq before me in warp
    add.u32 %r42, %r42, %r24;      // final output slot
    setp.lt.u32 %p8, %r42, %r10;
    and.pred %p7, %p7, %p8;
    @%p7 cvt.u64.u32 %rd12, %r42;
    @%p7 shl.b64 %rd12, %rd12, 2;
    @%p7 add.u64 %rd12, %rd3, %rd12;
    @%p7 st.global.u32 [%rd12], %r16;

    min.u32 %r47, %r35, %r46;      // accepted_eq_in_chunk
    add.u32 %r24, %r24, %r34;
    add.u32 %r24, %r24, %r47;      // emitted_so_far += tot_gt + accepted_eq_in_chunk
    add.u32 %r25, %r25, %r35;      // eq_taken_so_far += tot_eq
    bar.sync 0;
    setp.ge.u32 %p1, %r24, %r10;
    @%p1 bra L_QTS_EX;
    add.u32 %r26, %r26, 256;
    bra L_QTS_EMIT;

L_QTS_EX:
    ret;
}
"#;
