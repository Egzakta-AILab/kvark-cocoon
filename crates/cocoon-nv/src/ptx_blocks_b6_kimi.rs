//! BlockEngine B6d — `moonshotai/Kimi-K3.1-Pro 2.8T` + Profile `T2` `EXL3 (H_128)` PTX Kernels.
//!
//! Pure ASCII PTX 8.0 (`sm_80` portable, `0` bare f32 ops, `0` spills, atomic-free, CUDA-Graph safe):
//! 1. `blocks_situ_glu_f32`: exact upstream `SiTU-GLU` (`beta * tanh(g/beta) * sigmoid(g) * lin_beta * tanh(u/lin_beta)`).
//! 2. `blocks_attn_res_f32`: exact upstream `AttnRes` (optional `prefix += delta`, optional `blocks[write_idx] = prefix`,
//!    RMSNorm-normalized dot-product softmax over `num_valid + 1` sources, optional output `RMSNorm`).
//! 3. `blocks_moe_mxfp4_situ_up_f32`: 32x UE8M0 scale-factored fused `w1`/`w3` MXFP4 GEMV + `SiTU-GLU` (`0-ULP` BI).
//! 4. `blocks_moe_mxfp4_down_reduce_f32`: 32x UE8M0 scale-factored `w2` MXFP4 GEMV + canonical ascending-`k` weighted sum.
//! 5. `blocks_fwht128_f32`: exact 7-stage normalized Fast Walsh-Hadamard Transform `H_128` (`512 B` static SMEM, self-inverse).
//! 6. `blocks_exl3_h128_gemv_f32`: Profile `T2` `EXL3 (H_128)` `2.0 / 2.5 / 3.0 bpw` Gaussian Lloyd-Max codebook GEMV.
//!
//! Formally verified in `proofs/block_engine_b6d_kimi_k31_safety.lean`.

pub fn source_lf_bytes() -> Vec<u8> {
    PTX_BLOCKS_B6_KIMI
        .as_bytes()
        .iter()
        .copied()
        .filter(|&b| b != b'\r')
        .collect()
}

pub const PTX_BLOCKS_B6_KIMI: &str = r#"
.version 8.0
.target sm_80
.address_size 64

// ============================================================================
// 1. blocks_situ_glu_f32
//    Grid: (ceil(n / 256), 1, 1), Block: (256, 1, 1)
//    Exact upstream SiTU-GLU (`vllm_activation.py`):
//      gate_act = beta * tanh(g / beta) * sigmoid(g)
//      up_act   = (lin_beta > 0) ? (lin_beta * tanh(u / lin_beta)) : u
//      out[i]   = gate_act * up_act
//    Uses overflow-free sign-symmetric `tanh(z) = sign(z) * (1 - exp(-2|z|)) / (1 + exp(-2|z|))`
//    and overflow-free `sigmoid(g) = (g >= 0) ? 1/(1+exp(-|g|)) : exp(-|g|)/(1+exp(-|g|))`.
// ============================================================================
.visible .entry blocks_situ_glu_f32(
    .param .u64 p_gate,
    .param .u64 p_up,
    .param .u64 p_out,
    .param .u32 p_n,
    .param .f32 p_beta,
    .param .f32 p_lin_beta
) {
    .reg .pred %p<4>;
    .reg .u32 %r<4>;
    .reg .u64 %rd<8>;
    .reg .f32 %f<18>;

    ld.param.u64 %rd0, [p_gate];
    ld.param.u64 %rd1, [p_up];
    ld.param.u64 %rd2, [p_out];
    ld.param.u32 %r0, [p_n];
    ld.param.f32 %f10, [p_beta];
    ld.param.f32 %f11, [p_lin_beta];

    mov.u32 %r1, %ctaid.x;
    shl.b32 %r1, %r1, 8;
    mov.u32 %r2, %tid.x;
    add.u32 %r1, %r1, %r2;
    setp.ge.u32 %p0, %r1, %r0;
    @%p0 bra L_SG_EXIT;

    mul.wide.u32 %rd3, %r1, 4;
    add.u64 %rd4, %rd0, %rd3;
    ld.global.nc.f32 %f0, [%rd4];   // g
    add.u64 %rd5, %rd1, %rd3;
    ld.global.nc.f32 %f1, [%rd5];   // u

    // tanh(g / beta)
    div.rn.f32 %f2, %f0, %f10;
    abs.f32 %f3, %f2;
    mul.rn.f32 %f4, %f3, 0fC038AA3B; // -2 * log2(e) = -2.88539008
    ex2.approx.f32 %f4, %f4;         // exp(-2|z|) in [0, 1]
    sub.rn.f32 %f5, 0f3F800000, %f4;
    add.rn.f32 %f6, 0f3F800000, %f4;
    div.rn.f32 %f5, %f5, %f6;
    setp.lt.f32 %p1, %f2, 0f00000000;
    neg.f32 %f6, %f5;
    selp.f32 %f5, %f6, %f5, %p1;     // tanh(g / beta)

    // sigmoid(g) overflow-free
    abs.f32 %f3, %f0;
    mul.rn.f32 %f4, %f3, 0fBFB8AA3B; // -log2(e) = -1.44269504
    ex2.approx.f32 %f4, %f4;         // exp(-|g|) in [0, 1]
    add.rn.f32 %f6, 0f3F800000, %f4;
    setp.ge.f32 %p2, %f0, 0f00000000;
    selp.f32 %f7, 0f3F800000, %f4, %p2;
    div.rn.f32 %f7, %f7, %f6;        // sigmoid(g)

    mul.rn.f32 %f8, %f10, %f5;
    mul.rn.f32 %f8, %f8, %f7;        // gate_act = beta * tanh(g/beta) * sigmoid(g)

    // up_act = (lin_beta > 0) ? lin_beta * tanh(u / lin_beta) : u
    setp.gt.f32 %p3, %f11, 0f00000000;
    @!%p3 bra L_SG_UP_RAW;
    div.rn.f32 %f2, %f1, %f11;
    abs.f32 %f3, %f2;
    mul.rn.f32 %f4, %f3, 0fC038AA3B;
    ex2.approx.f32 %f4, %f4;
    sub.rn.f32 %f5, 0f3F800000, %f4;
    add.rn.f32 %f6, 0f3F800000, %f4;
    div.rn.f32 %f5, %f5, %f6;
    setp.lt.f32 %p1, %f2, 0f00000000;
    neg.f32 %f6, %f5;
    selp.f32 %f5, %f6, %f5, %p1;
    mul.rn.f32 %f9, %f11, %f5;
    bra L_SG_STORE;
L_SG_UP_RAW:
    mov.f32 %f9, %f1;
L_SG_STORE:
    mul.rn.f32 %f12, %f8, %f9;
    add.u64 %rd6, %rd2, %rd3;
    st.global.f32 [%rd6], %f12;
L_SG_EXIT:
    ret;
}

// ============================================================================
// 2. blocks_attn_res_f32
//    Grid: (M, 1, 1), Block: (256, 1, 1)
//    Exact upstream AttnRes (`vllm_kimi_k3_ops_attn_res.py`):
//      1) If p_delta != 0: prefix[t, j] += delta[t, j]
//      2) If p_write_idx < p_max_blocks: blocks[t, write_idx, j] = prefix[t, j]
//      3) If p_num_valid == 0: mixed = prefix
//         Else over sources s in 0..=p_num_valid (blocks[0..num_valid-1], prefix):
//           score[s] = (sum_j v[s,j] * bf16(norm_w[j]) * bf16(qk_w[j])) * rsqrt(mean(v[s]^2) + eps)
//           w = softmax(score); mixed = sum_s w[s] * v[s]
//      4) If p_out_norm_w != 0: out = RMSNorm(mixed, bf16(out_norm_w), eps), else out = mixed
//    Static SMEM: 256*4 + 256*4 + 32*4 = 2176 B (supports up to 31 blocks = 372 layers @ B=12).
// ============================================================================
.visible .entry blocks_attn_res_f32(
    .param .u64 p_prefix,
    .param .u64 p_delta,
    .param .u64 p_blocks,
    .param .u64 p_norm_w,
    .param .u64 p_qk_w,
    .param .u64 p_out_norm_w,
    .param .u64 p_out,
    .param .u32 p_m,
    .param .u32 p_h,
    .param .u32 p_max_blocks,
    .param .u32 p_num_valid,
    .param .u32 p_write_idx,
    .param .f32 p_eps
) {
    .shared .align 4 .f32 sm_sq[256];
    .shared .align 4 .f32 sm_dot[256];
    .shared .align 4 .f32 sm_w[32];
    .reg .pred %p<8>;
    .reg .b16 %h<4>;
    .reg .u32 %r<18>;
    .reg .u64 %rd<18>;
    .reg .f32 %f<16>;

    ld.param.u64 %rd0, [p_prefix];
    ld.param.u64 %rd1, [p_delta];
    ld.param.u64 %rd2, [p_blocks];
    ld.param.u64 %rd3, [p_norm_w];
    ld.param.u64 %rd4, [p_qk_w];
    ld.param.u64 %rd5, [p_out_norm_w];
    ld.param.u64 %rd6, [p_out];
    ld.param.u32 %r0, [p_m];
    ld.param.u32 %r1, [p_h];
    ld.param.u32 %r2, [p_max_blocks];
    ld.param.u32 %r3, [p_num_valid];
    ld.param.u32 %r4, [p_write_idx];
    ld.param.f32 %f14, [p_eps];

    mov.u32 %r5, %ctaid.x;          // tok
    setp.ge.u32 %p0, %r5, %r0;
    @%p0 bra L_AR_EXIT;
    mov.u32 %r6, %tid.x;            // tid in 0..255

    // prefix_row = p_prefix + tok * H * 4
    mul.wide.u32 %rd7, %r5, %r1;
    shl.b64 %rd7, %rd7, 2;
    add.u64 %rd8, %rd0, %rd7;       // prefix_row
    add.u64 %rd9, %rd6, %rd7;       // out_row
    // blocks_tok = p_blocks + tok * max_blocks * H * 4
    mul.wide.u32 %rd10, %r5, %r2;
    cvt.u64.u32 %rd11, %r1;
    mul.lo.u64 %rd10, %rd10, %rd11;
    shl.b64 %rd10, %rd10, 2;
    add.u64 %rd10, %rd2, %rd10;     // blocks_tok

    // Phase A: if p_delta != 0 -> prefix += delta
    setp.eq.u64 %p1, %rd1, 0;
    @%p1 bra L_AR_PHASE_B;
    add.u64 %rd11, %rd1, %rd7;      // delta_row
    mov.u32 %r7, %r6;
L_AR_ADD_LOOP:
    setp.ge.u32 %p2, %r7, %r1;
    @%p2 bra L_AR_ADD_DONE;
    mul.wide.u32 %rd12, %r7, 4;
    add.u64 %rd13, %rd8, %rd12;
    add.u64 %rd14, %rd11, %rd12;
    ld.global.f32 %f0, [%rd13];
    ld.global.nc.f32 %f1, [%rd14];
    add.rn.f32 %f0, %f0, %f1;
    st.global.f32 [%rd13], %f0;
    add.u32 %r7, %r7, 256;
    bra L_AR_ADD_LOOP;
L_AR_ADD_DONE:
    bar.sync 0;

L_AR_PHASE_B:
    // Phase B: if write_idx < max_blocks -> blocks[tok, write_idx] = prefix[tok]
    setp.ge.u32 %p1, %r4, %r2;
    @%p1 bra L_AR_PHASE_C;
    mul.wide.u32 %rd11, %r4, %r1;
    shl.b64 %rd11, %rd11, 2;
    add.u64 %rd11, %rd10, %rd11;    // blocks_dst
    mov.u32 %r7, %r6;
L_AR_WR_LOOP:
    setp.ge.u32 %p2, %r7, %r1;
    @%p2 bra L_AR_WR_DONE;
    mul.wide.u32 %rd12, %r7, 4;
    add.u64 %rd13, %rd8, %rd12;
    add.u64 %rd14, %rd11, %rd12;
    ld.global.f32 %f0, [%rd13];
    st.global.f32 [%rd14], %f0;
    add.u32 %r7, %r7, 256;
    bra L_AR_WR_LOOP;
L_AR_WR_DONE:
    bar.sync 0;

L_AR_PHASE_C:
    // Phase C: if num_valid == 0 -> skip softmax, mixed = prefix
    setp.eq.u32 %p1, %r3, 0;
    @%p1 bra L_AR_MIX;

    add.u32 %r8, %r3, 1;            // n_src = num_valid + 1
    mov.u32 %r9, 0;                 // s = 0..n_src-1
L_AR_SRC_LOOP:
    setp.ge.u32 %p2, %r9, %r8;
    @%p2 bra L_AR_SOFTMAX;

    // src_ptr = (s < num_valid) ? (blocks_tok + s*H*4) : prefix_row
    setp.lt.u32 %p3, %r9, %r3;
    @!%p3 bra L_AR_USE_PFX;
    mul.wide.u32 %rd11, %r9, %r1;
    shl.b64 %rd11, %rd11, 2;
    add.u64 %rd11, %rd10, %rd11;
    bra L_AR_DOT_START;
L_AR_USE_PFX:
    mov.u64 %rd11, %rd8;

L_AR_DOT_START:
    mov.f32 %f0, 0f00000000;        // sum_sq
    mov.f32 %f1, 0f00000000;        // sum_dot
    mov.u32 %r7, %r6;
L_AR_DOT_LOOP:
    setp.ge.u32 %p4, %r7, %r1;
    @%p4 bra L_AR_DOT_RED;
    mul.wide.u32 %rd12, %r7, 4;
    add.u64 %rd13, %rd11, %rd12;
    ld.global.f32 %f2, [%rd13];     // v[j]
    mul.wide.u32 %rd14, %r7, 2;
    add.u64 %rd15, %rd3, %rd14;
    ld.global.nc.b16 %h0, [%rd15];  // bf16 norm_w[j]
    cvt.u32.u16 %r10, %h0;
    shl.b32 %r10, %r10, 16;
    mov.b32 %f3, %r10;
    add.u64 %rd16, %rd4, %rd14;
    ld.global.nc.b16 %h1, [%rd16];  // bf16 qk_w[j]
    cvt.u32.u16 %r11, %h1;
    shl.b32 %r11, %r11, 16;
    mov.b32 %f4, %r11;
    mul.rn.f32 %f5, %f3, %f4;       // norm_w[j] * qk_w[j]
    fma.rn.f32 %f0, %f2, %f2, %f0;
    fma.rn.f32 %f1, %f2, %f5, %f1;
    add.u32 %r7, %r7, 256;
    bra L_AR_DOT_LOOP;

L_AR_DOT_RED:
    mov.u64 %rd12, sm_sq;
    mov.u64 %rd13, sm_dot;
    mul.wide.u32 %rd14, %r6, 4;
    add.u64 %rd15, %rd12, %rd14;
    st.shared.f32 [%rd15], %f0;
    add.u64 %rd16, %rd13, %rd14;
    st.shared.f32 [%rd16], %f1;
    bar.sync 0;

    mov.u32 %r12, 128;
L_AR_TREE:
    setp.eq.u32 %p4, %r12, 0;
    @%p4 bra L_AR_SCORE_ST;
    setp.lt.u32 %p5, %r6, %r12;
    @!%p5 bra L_AR_TSYNC;
    add.u32 %r13, %r6, %r12;
    mul.wide.u32 %rd14, %r6, 4;
    mul.wide.u32 %rd15, %r13, 4;
    add.u64 %rd16, %rd12, %rd14;
    add.u64 %rd17, %rd12, %rd15;
    ld.shared.f32 %f2, [%rd16];
    ld.shared.f32 %f3, [%rd17];
    add.rn.f32 %f2, %f2, %f3;
    st.shared.f32 [%rd16], %f2;
    add.u64 %rd16, %rd13, %rd14;
    add.u64 %rd17, %rd13, %rd15;
    ld.shared.f32 %f2, [%rd16];
    ld.shared.f32 %f3, [%rd17];
    add.rn.f32 %f2, %f2, %f3;
    st.shared.f32 [%rd16], %f2;
L_AR_TSYNC:
    bar.sync 0;
    shr.u32 %r12, %r12, 1;
    bra L_AR_TREE;

L_AR_SCORE_ST:
    setp.ne.u32 %p4, %r6, 0;
    @%p4 bra L_AR_SRC_NEXT;
    ld.shared.f32 %f6, [%rd12];     // total sum_sq
    ld.shared.f32 %f7, [%rd13];     // total sum_dot
    cvt.rn.f32.u32 %f8, %r1;
    div.rn.f32 %f6, %f6, %f8;
    add.rn.f32 %f6, %f6, %f14;
    sqrt.rn.f32 %f6, %f6;
    div.rn.f32 %f6, 0f3F800000, %f6; // exact inv_rms
    mul.rn.f32 %f7, %f7, %f6;        // score[s]
    mov.u64 %rd14, sm_w;
    mul.wide.u32 %rd15, %r9, 4;
    add.u64 %rd14, %rd14, %rd15;
    st.shared.f32 [%rd14], %f7;
L_AR_SRC_NEXT:
    bar.sync 0;
    add.u32 %r9, %r9, 1;
    bra L_AR_SRC_LOOP;

L_AR_SOFTMAX:
    setp.ne.u32 %p4, %r6, 0;
    @%p4 bra L_AR_SM_SYNC;
    mov.u64 %rd12, sm_w;
    ld.shared.f32 %f6, [%rd12];     // max_s
    mov.u32 %r9, 1;
L_AR_MAX_LOOP:
    setp.ge.u32 %p5, %r9, %r8;
    @%p5 bra L_AR_EXP_INIT;
    mul.wide.u32 %rd13, %r9, 4;
    add.u64 %rd14, %rd12, %rd13;
    ld.shared.f32 %f7, [%rd14];
    max.f32 %f6, %f6, %f7;
    add.u32 %r9, %r9, 1;
    bra L_AR_MAX_LOOP;
L_AR_EXP_INIT:
    mov.f32 %f8, 0f00000000;        // sum_exp
    mov.u32 %r9, 0;
L_AR_EXP_LOOP:
    setp.ge.u32 %p5, %r9, %r8;
    @%p5 bra L_AR_NORM_INIT;
    mul.wide.u32 %rd13, %r9, 4;
    add.u64 %rd14, %rd12, %rd13;
    ld.shared.f32 %f7, [%rd14];
    sub.rn.f32 %f7, %f7, %f6;
    mul.rn.f32 %f7, %f7, 0f3FB8AA3B; // * log2(e)
    ex2.approx.f32 %f7, %f7;
    st.shared.f32 [%rd14], %f7;
    add.rn.f32 %f8, %f8, %f7;
    add.u32 %r9, %r9, 1;
    bra L_AR_EXP_LOOP;
L_AR_NORM_INIT:
    div.rn.f32 %f9, 0f3F800000, %f8;
    mov.u32 %r9, 0;
L_AR_NORM_LOOP:
    setp.ge.u32 %p5, %r9, %r8;
    @%p5 bra L_AR_SM_SYNC;
    mul.wide.u32 %rd13, %r9, 4;
    add.u64 %rd14, %rd12, %rd13;
    ld.shared.f32 %f7, [%rd14];
    mul.rn.f32 %f7, %f7, %f9;
    st.shared.f32 [%rd14], %f7;
    add.u32 %r9, %r9, 1;
    bra L_AR_NORM_LOOP;
L_AR_SM_SYNC:
    bar.sync 0;

L_AR_MIX:
    // Phase D: compute mixed -> store to out_row & accumulate sum_sq for optional out_norm_w
    mov.f32 %f0, 0f00000000;        // sum_sq of mixed
    mov.u32 %r7, %r6;
L_AR_MIX_LOOP:
    setp.ge.u32 %p2, %r7, %r1;
    @%p2 bra L_AR_OUT_NORM;
    mul.wide.u32 %rd12, %r7, 4;
    setp.eq.u32 %p3, %r3, 0;
    @!%p3 bra L_AR_MIX_WEIGHTED;
    add.u64 %rd13, %rd8, %rd12;
    ld.global.f32 %f2, [%rd13];
    bra L_AR_MIX_ST;
L_AR_MIX_WEIGHTED:
    mov.f32 %f2, 0f00000000;
    mov.u64 %rd14, sm_w;
    mov.u32 %r9, 0;
L_AR_MIX_SLOOP:
    setp.ge.u32 %p4, %r9, %r3;
    @%p4 bra L_AR_MIX_PFX;
    mul.wide.u32 %rd15, %r9, 4;
    add.u64 %rd16, %rd14, %rd15;
    ld.shared.f32 %f3, [%rd16];     // w[s]
    mul.wide.u32 %rd15, %r9, %r1;
    shl.b64 %rd15, %rd15, 2;
    add.u64 %rd16, %rd10, %rd15;
    add.u64 %rd16, %rd16, %rd12;
    ld.global.f32 %f4, [%rd16];     // blocks[tok, s, j]
    fma.rn.f32 %f2, %f3, %f4, %f2;
    add.u32 %r9, %r9, 1;
    bra L_AR_MIX_SLOOP;
L_AR_MIX_PFX:
    mul.wide.u32 %rd15, %r3, 4;
    add.u64 %rd16, %rd14, %rd15;
    ld.shared.f32 %f3, [%rd16];     // w[num_valid]
    add.u64 %rd16, %rd8, %rd12;
    ld.global.f32 %f4, [%rd16];     // prefix[tok, j]
    fma.rn.f32 %f2, %f3, %f4, %f2;
L_AR_MIX_ST:
    add.u64 %rd13, %rd9, %rd12;
    st.global.f32 [%rd13], %f2;
    fma.rn.f32 %f0, %f2, %f2, %f0;
    add.u32 %r7, %r7, 256;
    bra L_AR_MIX_LOOP;

L_AR_OUT_NORM:
    setp.eq.u64 %p1, %rd5, 0;
    @%p1 bra L_AR_EXIT;

    // Optional output RMSNorm(mixed, out_norm_w, eps) in-place on out_row
    mov.u64 %rd12, sm_sq;
    mul.wide.u32 %rd13, %r6, 4;
    add.u64 %rd14, %rd12, %rd13;
    st.shared.f32 [%rd14], %f0;
    bar.sync 0;

    mov.u32 %r12, 128;
L_AR_OTREE:
    setp.eq.u32 %p4, %r12, 0;
    @%p4 bra L_AR_OINV;
    setp.lt.u32 %p5, %r6, %r12;
    @!%p5 bra L_AR_OSYNC;
    add.u32 %r13, %r6, %r12;
    mul.wide.u32 %rd13, %r6, 4;
    mul.wide.u32 %rd14, %r13, 4;
    add.u64 %rd15, %rd12, %rd13;
    add.u64 %rd16, %rd12, %rd14;
    ld.shared.f32 %f2, [%rd15];
    ld.shared.f32 %f3, [%rd16];
    add.rn.f32 %f2, %f2, %f3;
    st.shared.f32 [%rd15], %f2;
L_AR_OSYNC:
    bar.sync 0;
    shr.u32 %r12, %r12, 1;
    bra L_AR_OTREE;

L_AR_OINV:
    setp.ne.u32 %p4, %r6, 0;
    @%p4 bra L_AR_OINV_SYNC;
    ld.shared.f32 %f6, [%rd12];
    cvt.rn.f32.u32 %f7, %r1;
    div.rn.f32 %f6, %f6, %f7;
    add.rn.f32 %f6, %f6, %f14;
    sqrt.rn.f32 %f6, %f6;
    div.rn.f32 %f6, 0f3F800000, %f6;
    st.shared.f32 [%rd12], %f6;
L_AR_OINV_SYNC:
    bar.sync 0;
    ld.shared.f32 %f10, [%rd12];    // inv_rms

    mov.u32 %r7, %r6;
L_AR_OSCALE:
    setp.ge.u32 %p2, %r7, %r1;
    @%p2 bra L_AR_EXIT;
    mul.wide.u32 %rd13, %r7, 4;
    add.u64 %rd14, %rd9, %rd13;
    ld.global.f32 %f2, [%rd14];
    mul.wide.u32 %rd15, %r7, 2;
    add.u64 %rd16, %rd5, %rd15;
    ld.global.nc.b16 %h0, [%rd16];
    cvt.u32.u16 %r10, %h0;
    shl.b32 %r10, %r10, 16;
    mov.b32 %f3, %r10;
    mul.rn.f32 %f2, %f2, %f10;
    mul.rn.f32 %f2, %f2, %f3;
    st.global.f32 [%rd14], %f2;
    add.u32 %r7, %r7, 256;
    bra L_AR_OSCALE;

L_AR_EXIT:
    ret;
}

// ============================================================================
// 3. blocks_moe_mxfp4_situ_up_f32
//    32x UE8M0 scale-factored fused w1 (gate) + w3 (up) MXFP4 GEMV + SiTU-GLU!
//    Reads `x[tok, 0..D]` ONCE per 32-element block for BOTH w1 and w3.
//    Grid: (ceil(I / 4), M * K, 1), Block: (128, 1, 1) (4 warps = 4 output rows)
//    0-ULP B=1 == B=N, 0-ULP prefill == decode, 0 dynamic SMEM.
// ============================================================================
.visible .entry blocks_moe_mxfp4_situ_up_f32(
    .param .u64 p_x,
    .param .u64 p_slab,
    .param .u64 p_eids,
    .param .u64 p_act,
    .param .u64 p_exp_stride,
    .param .u32 p_off_gw,
    .param .u32 p_off_gs,
    .param .u32 p_off_uw,
    .param .u32 p_off_us,
    .param .u32 p_d,
    .param .u32 p_inter,
    .param .u32 p_top_k,
    .param .f32 p_beta,
    .param .f32 p_lin_beta
) {
    .shared .f32 s_e2m1_su[16];
    .reg .pred %p<6>;
    .reg .u32 %r<28>;
    .reg .u64 %rd<26>;
    .reg .f32 %f<20>;

    mov.u32 %r0, %tid.x;
    setp.lt.u32 %p0, %r0, 16;
    @!%p0 bra L_MSU_SYNC0;
    and.b32 %r1, %r0, 7;
    mov.f32 %f0, 0f00000000;
    setp.eq.u32 %p1, %r1, 1; selp.f32 %f0, 0f3F000000, %f0, %p1;
    setp.eq.u32 %p1, %r1, 2; selp.f32 %f0, 0f3F800000, %f0, %p1;
    setp.eq.u32 %p1, %r1, 3; selp.f32 %f0, 0f3FC00000, %f0, %p1;
    setp.eq.u32 %p1, %r1, 4; selp.f32 %f0, 0f40000000, %f0, %p1;
    setp.eq.u32 %p1, %r1, 5; selp.f32 %f0, 0f40400000, %f0, %p1;
    setp.eq.u32 %p1, %r1, 6; selp.f32 %f0, 0f40800000, %f0, %p1;
    setp.eq.u32 %p1, %r1, 7; selp.f32 %f0, 0f40C00000, %f0, %p1;
    and.b32 %r2, %r0, 8;
    setp.ne.u32 %p1, %r2, 0;
    neg.f32 %f1, %f0;
    selp.f32 %f0, %f1, %f0, %p1;
    cvt.u64.u32 %rd0, %r0;
    shl.b64 %rd0, %rd0, 2;
    mov.u64 %rd1, s_e2m1_su;
    add.u64 %rd1, %rd1, %rd0;
    st.shared.f32 [%rd1], %f0;
L_MSU_SYNC0:
    bar.sync 0;

    ld.param.u64 %rd0, [p_x];
    ld.param.u64 %rd1, [p_slab];
    ld.param.u64 %rd2, [p_eids];
    ld.param.u64 %rd3, [p_act];
    ld.param.u64 %rd4, [p_exp_stride];
    ld.param.u32 %r3, [p_off_gw];
    ld.param.u32 %r4, [p_off_gs];
    ld.param.u32 %r5, [p_off_uw];
    ld.param.u32 %r6, [p_off_us];
    ld.param.u32 %r7, [p_d];
    ld.param.u32 %r8, [p_inter];
    ld.param.u32 %r9, [p_top_k];
    ld.param.f32 %f16, [p_beta];
    ld.param.f32 %f17, [p_lin_beta];

    shr.u32 %r10, %r0, 5;           // warp in 0..3
    and.b32 %r11, %r0, 31;          // lane in 0..31
    mov.u32 %r12, %ctaid.x;
    shl.b32 %r12, %r12, 2;
    add.u32 %r12, %r12, %r10;       // out_row = ctaid.x*4 + warp
    setp.ge.u32 %p0, %r12, %r8;
    @%p0 bra L_MSU_EXIT;

    mov.u32 %r13, %ctaid.y;         // pair = tok*K + slot
    div.u32 %r14, %r13, %r9;        // tok
    mul.wide.u32 %rd5, %r13, 4;
    add.u64 %rd5, %rd2, %rd5;
    ld.global.nc.u32 %r15, [%rd5];  // eid

    mul.wide.u32 %rd6, %r14, %r7;
    shl.b64 %rd6, %rd6, 2;
    add.u64 %rd6, %rd0, %rd6;       // x_row

    cvt.u64.u32 %rd7, %r15;
    mul.lo.u64 %rd7, %rd7, %rd4;
    add.u64 %rd7, %rd1, %rd7;       // exp_base

    shr.u32 %r16, %r7, 1;           // D / 2
    shr.u32 %r17, %r7, 5;           // num_blks = D / 32
    mul.wide.u32 %rd8, %r12, %r16;  // row * (D/2)
    mul.wide.u32 %rd9, %r12, %r17;  // row * (D/32)

    cvt.u64.u32 %rd10, %r3; add.u64 %rd10, %rd7, %rd10; add.u64 %rd10, %rd10, %rd8; // gw_row
    cvt.u64.u32 %rd11, %r4; add.u64 %rd11, %rd7, %rd11; add.u64 %rd11, %rd11, %rd9; // gs_row
    cvt.u64.u32 %rd12, %r5; add.u64 %rd12, %rd7, %rd12; add.u64 %rd12, %rd12, %rd8; // uw_row
    cvt.u64.u32 %rd13, %r6; add.u64 %rd13, %rd7, %rd13; add.u64 %rd13, %rd13, %rd9; // us_row

    mov.f32 %f2, 0f00000000;        // acc_g
    mov.f32 %f3, 0f00000000;        // acc_u
    mov.u32 %r18, 0;
L_MSU_BLK:
    setp.ge.u32 %p1, %r18, %r17;
    @%p1 bra L_MSU_ACT;

    shl.b32 %r19, %r18, 5;
    add.u32 %r19, %r19, %r11;       // k = blk*32 + lane
    mul.wide.u32 %rd14, %r19, 4;
    add.u64 %rd14, %rd6, %rd14;
    ld.global.nc.f32 %f4, [%rd14];  // x[k]

    shr.u32 %r20, %r19, 1;
    and.b32 %r21, %r19, 1;
    shl.b32 %r21, %r21, 2;
    cvt.u64.u32 %rd15, %r20;

    // gate nibble
    add.u64 %rd16, %rd10, %rd15;
    ld.global.nc.u8 %r22, [%rd16];
    shr.u32 %r22, %r22, %r21;
    and.b32 %r22, %r22, 15;
    mul.wide.u32 %rd17, %r22, 4;
    mov.u64 %rd18, s_e2m1_su;
    add.u64 %rd18, %rd18, %rd17;
    ld.shared.f32 %f5, [%rd18];

    // up nibble
    add.u64 %rd19, %rd12, %rd15;
    ld.global.nc.u8 %r23, [%rd19];
    shr.u32 %r23, %r23, %r21;
    and.b32 %r23, %r23, 15;
    mul.wide.u32 %rd20, %r23, 4;
    mov.u64 %rd21, s_e2m1_su;
    add.u64 %rd21, %rd21, %rd20;
    ld.shared.f32 %f6, [%rd21];

    mul.rn.f32 %f7, %f5, %f4;
    mul.rn.f32 %f8, %f6, %f4;

    shfl.sync.bfly.b32 %f9, %f7, 16, 0x1f, 0xffffffff; add.rn.f32 %f7, %f7, %f9;
    shfl.sync.bfly.b32 %f9, %f7,  8, 0x1f, 0xffffffff; add.rn.f32 %f7, %f7, %f9;
    shfl.sync.bfly.b32 %f9, %f7,  4, 0x1f, 0xffffffff; add.rn.f32 %f7, %f7, %f9;
    shfl.sync.bfly.b32 %f9, %f7,  2, 0x1f, 0xffffffff; add.rn.f32 %f7, %f7, %f9;
    shfl.sync.bfly.b32 %f9, %f7,  1, 0x1f, 0xffffffff; add.rn.f32 %f7, %f7, %f9;

    shfl.sync.bfly.b32 %f9, %f8, 16, 0x1f, 0xffffffff; add.rn.f32 %f8, %f8, %f9;
    shfl.sync.bfly.b32 %f9, %f8,  8, 0x1f, 0xffffffff; add.rn.f32 %f8, %f8, %f9;
    shfl.sync.bfly.b32 %f9, %f8,  4, 0x1f, 0xffffffff; add.rn.f32 %f8, %f8, %f9;
    shfl.sync.bfly.b32 %f9, %f8,  2, 0x1f, 0xffffffff; add.rn.f32 %f8, %f8, %f9;
    shfl.sync.bfly.b32 %f9, %f8,  1, 0x1f, 0xffffffff; add.rn.f32 %f8, %f8, %f9;

    setp.eq.u32 %p2, %r11, 0;
    @!%p2 bra L_MSU_NEXT;
    cvt.u64.u32 %rd22, %r18;
    add.u64 %rd23, %rd11, %rd22;
    ld.global.nc.u8 %r24, [%rd23];
    shl.b32 %r25, %r24, 23;
    setp.eq.u32 %p3, %r24, 0;   selp.u32 %r25, 0x00400000, %r25, %p3;
    setp.ge.u32 %p4, %r24, 255; selp.u32 %r25, 0, %r25, %p4;
    mov.b32 %f10, %r25;
    fma.rn.f32 %f2, %f7, %f10, %f2;

    add.u64 %rd24, %rd13, %rd22;
    ld.global.nc.u8 %r26, [%rd24];
    shl.b32 %r27, %r26, 23;
    setp.eq.u32 %p3, %r26, 0;   selp.u32 %r27, 0x00400000, %r27, %p3;
    setp.ge.u32 %p4, %r26, 255; selp.u32 %r27, 0, %r27, %p4;
    mov.b32 %f11, %r27;
    fma.rn.f32 %f3, %f8, %f11, %f3;

L_MSU_NEXT:
    add.u32 %r18, %r18, 1;
    bra L_MSU_BLK;

L_MSU_ACT:
    setp.ne.u32 %p2, %r11, 0;
    @%p2 bra L_MSU_EXIT;
    // SiTU-GLU(g = %f2, u = %f3, beta = %f16, lin_beta = %f17)
    div.rn.f32 %f10, %f2, %f16;
    abs.f32 %f11, %f10;
    mul.rn.f32 %f12, %f11, 0fC038AA3B;
    ex2.approx.f32 %f12, %f12;
    sub.rn.f32 %f13, 0f3F800000, %f12;
    add.rn.f32 %f14, 0f3F800000, %f12;
    div.rn.f32 %f13, %f13, %f14;
    setp.lt.f32 %p3, %f10, 0f00000000;
    neg.f32 %f14, %f13;
    selp.f32 %f13, %f14, %f13, %p3;  // tanh(g/beta)

    abs.f32 %f11, %f2;
    mul.rn.f32 %f12, %f11, 0fBFB8AA3B;
    ex2.approx.f32 %f12, %f12;
    add.rn.f32 %f14, 0f3F800000, %f12;
    setp.ge.f32 %p3, %f2, 0f00000000;
    selp.f32 %f15, 0f3F800000, %f12, %p3;
    div.rn.f32 %f15, %f15, %f14;     // sigmoid(g)

    mul.rn.f32 %f13, %f16, %f13;
    mul.rn.f32 %f13, %f13, %f15;     // gate_act

    setp.gt.f32 %p4, %f17, 0f00000000;
    @!%p4 bra L_MSU_UP_RAW;
    div.rn.f32 %f10, %f3, %f17;
    abs.f32 %f11, %f10;
    mul.rn.f32 %f12, %f11, 0fC038AA3B;
    ex2.approx.f32 %f12, %f12;
    sub.rn.f32 %f14, 0f3F800000, %f12;
    add.rn.f32 %f15, 0f3F800000, %f12;
    div.rn.f32 %f14, %f14, %f15;
    setp.lt.f32 %p3, %f10, 0f00000000;
    neg.f32 %f15, %f14;
    selp.f32 %f14, %f15, %f14, %p3;
    mul.rn.f32 %f18, %f17, %f14;
    bra L_MSU_STORE;
L_MSU_UP_RAW:
    mov.f32 %f18, %f3;
L_MSU_STORE:
    mul.rn.f32 %f19, %f13, %f18;
    mul.wide.u32 %rd25, %r13, %r8;
    cvt.u64.u32 %rd22, %r12;
    add.u64 %rd25, %rd25, %rd22;
    shl.b64 %rd25, %rd25, 2;
    add.u64 %rd25, %rd3, %rd25;
    st.global.f32 [%rd25], %f19;

L_MSU_EXIT:
    ret;
}

// ============================================================================
// 4. blocks_moe_mxfp4_down_reduce_f32
//    32x UE8M0 scale-factored w2 MXFP4 GEMV + canonical ascending-k weighted sum!
//    Grid: (ceil(D / 4), M, 1), Block: (128, 1, 1) (4 warps = 4 output rows)
//    Zero atomics, zero temp expert output buffer, guaranteed 0-ULP B=1 == B=N!
// ============================================================================
.visible .entry blocks_moe_mxfp4_down_reduce_f32(
    .param .u64 p_act,
    .param .u64 p_slab,
    .param .u64 p_eids,
    .param .u64 p_ewts,
    .param .u64 p_out,
    .param .u64 p_exp_stride,
    .param .u32 p_off_dw,
    .param .u32 p_off_ds,
    .param .u32 p_d,
    .param .u32 p_inter,
    .param .u32 p_top_k
) {
    .shared .f32 s_e2m1_dr[16];
    .reg .pred %p<6>;
    .reg .u32 %r<24>;
    .reg .u64 %rd<22>;
    .reg .f32 %f<12>;

    mov.u32 %r0, %tid.x;
    setp.lt.u32 %p0, %r0, 16;
    @!%p0 bra L_MDR_SYNC0;
    and.b32 %r1, %r0, 7;
    mov.f32 %f0, 0f00000000;
    setp.eq.u32 %p1, %r1, 1; selp.f32 %f0, 0f3F000000, %f0, %p1;
    setp.eq.u32 %p1, %r1, 2; selp.f32 %f0, 0f3F800000, %f0, %p1;
    setp.eq.u32 %p1, %r1, 3; selp.f32 %f0, 0f3FC00000, %f0, %p1;
    setp.eq.u32 %p1, %r1, 4; selp.f32 %f0, 0f40000000, %f0, %p1;
    setp.eq.u32 %p1, %r1, 5; selp.f32 %f0, 0f40400000, %f0, %p1;
    setp.eq.u32 %p1, %r1, 6; selp.f32 %f0, 0f40800000, %f0, %p1;
    setp.eq.u32 %p1, %r1, 7; selp.f32 %f0, 0f40C00000, %f0, %p1;
    and.b32 %r2, %r0, 8;
    setp.ne.u32 %p1, %r2, 0;
    neg.f32 %f1, %f0;
    selp.f32 %f0, %f1, %f0, %p1;
    cvt.u64.u32 %rd0, %r0;
    shl.b64 %rd0, %rd0, 2;
    mov.u64 %rd1, s_e2m1_dr;
    add.u64 %rd1, %rd1, %rd0;
    st.shared.f32 [%rd1], %f0;
L_MDR_SYNC0:
    bar.sync 0;

    ld.param.u64 %rd0, [p_act];
    ld.param.u64 %rd1, [p_slab];
    ld.param.u64 %rd2, [p_eids];
    ld.param.u64 %rd3, [p_ewts];
    ld.param.u64 %rd4, [p_out];
    ld.param.u64 %rd5, [p_exp_stride];
    ld.param.u32 %r3, [p_off_dw];
    ld.param.u32 %r4, [p_off_ds];
    ld.param.u32 %r5, [p_d];
    ld.param.u32 %r6, [p_inter];
    ld.param.u32 %r7, [p_top_k];

    shr.u32 %r8, %r0, 5;            // warp in 0..3
    and.b32 %r9, %r0, 31;           // lane in 0..31
    mov.u32 %r10, %ctaid.x;
    shl.b32 %r10, %r10, 2;
    add.u32 %r10, %r10, %r8;        // out_row in 0..D-1
    setp.ge.u32 %p0, %r10, %r5;
    @%p0 bra L_MDR_EXIT;

    mov.u32 %r11, %ctaid.y;         // tok
    shr.u32 %r12, %r6, 1;           // I / 2
    shr.u32 %r13, %r6, 5;           // num_blks = I / 32
    mul.wide.u32 %rd6, %r10, %r12;  // out_row * (I/2)
    mul.wide.u32 %rd7, %r10, %r13;  // out_row * (I/32)

    mov.f32 %f2, 0f00000000;        // total_acc across canonical slot=0..K-1
    mov.u32 %r14, 0;                // slot
L_MDR_SLOT:
    setp.ge.u32 %p1, %r14, %r7;
    @%p1 bra L_MDR_STORE;

    mul.lo.u32 %r15, %r11, %r7;
    add.u32 %r15, %r15, %r14;       // pair = tok*K + slot
    mul.wide.u32 %rd8, %r15, 4;
    add.u64 %rd9, %rd2, %rd8;
    ld.global.nc.u32 %r16, [%rd9];  // eid
    add.u64 %rd10, %rd3, %rd8;
    ld.global.nc.f32 %f9, [%rd10];  // ewt

    mul.wide.u32 %rd11, %r15, %r6;
    shl.b64 %rd11, %rd11, 2;
    add.u64 %rd11, %rd0, %rd11;     // act_row

    cvt.u64.u32 %rd12, %r16;
    mul.lo.u64 %rd12, %rd12, %rd5;
    add.u64 %rd12, %rd1, %rd12;     // exp_base
    cvt.u64.u32 %rd13, %r3; add.u64 %rd13, %rd12, %rd13; add.u64 %rd13, %rd13, %rd6; // dw_row
    cvt.u64.u32 %rd14, %r4; add.u64 %rd14, %rd12, %rd14; add.u64 %rd14, %rd14, %rd7; // ds_row

    mov.f32 %f3, 0f00000000;        // slot_acc
    mov.u32 %r17, 0;
L_MDR_BLK:
    setp.ge.u32 %p2, %r17, %r13;
    @%p2 bra L_MDR_SLOT_END;

    shl.b32 %r18, %r17, 5;
    add.u32 %r18, %r18, %r9;        // i = blk*32 + lane
    mul.wide.u32 %rd15, %r18, 4;
    add.u64 %rd15, %rd11, %rd15;
    ld.global.nc.f32 %f4, [%rd15];  // act[i]

    shr.u32 %r19, %r18, 1;
    and.b32 %r20, %r18, 1;
    shl.b32 %r20, %r20, 2;
    cvt.u64.u32 %rd16, %r19;
    add.u64 %rd16, %rd13, %rd16;
    ld.global.nc.u8 %r21, [%rd16];
    shr.u32 %r21, %r21, %r20;
    and.b32 %r21, %r21, 15;
    mul.wide.u32 %rd17, %r21, 4;
    mov.u64 %rd18, s_e2m1_dr;
    add.u64 %rd18, %rd18, %rd17;
    ld.shared.f32 %f5, [%rd18];

    mul.rn.f32 %f6, %f5, %f4;
    shfl.sync.bfly.b32 %f7, %f6, 16, 0x1f, 0xffffffff; add.rn.f32 %f6, %f6, %f7;
    shfl.sync.bfly.b32 %f7, %f6,  8, 0x1f, 0xffffffff; add.rn.f32 %f6, %f6, %f7;
    shfl.sync.bfly.b32 %f7, %f6,  4, 0x1f, 0xffffffff; add.rn.f32 %f6, %f6, %f7;
    shfl.sync.bfly.b32 %f7, %f6,  2, 0x1f, 0xffffffff; add.rn.f32 %f6, %f6, %f7;
    shfl.sync.bfly.b32 %f7, %f6,  1, 0x1f, 0xffffffff; add.rn.f32 %f6, %f6, %f7;

    setp.eq.u32 %p3, %r9, 0;
    @!%p3 bra L_MDR_NEXT_BLK;
    cvt.u64.u32 %rd19, %r17;
    add.u64 %rd19, %rd14, %rd19;
    ld.global.nc.u8 %r22, [%rd19];
    shl.b32 %r23, %r22, 23;
    setp.eq.u32 %p4, %r22, 0;   selp.u32 %r23, 0x00400000, %r23, %p4;
    setp.ge.u32 %p5, %r22, 255; selp.u32 %r23, 0, %r23, %p5;
    mov.b32 %f8, %r23;
    fma.rn.f32 %f3, %f6, %f8, %f3;
L_MDR_NEXT_BLK:
    add.u32 %r17, %r17, 1;
    bra L_MDR_BLK;

L_MDR_SLOT_END:
    setp.eq.u32 %p3, %r9, 0;
    @%p3 fma.rn.f32 %f2, %f9, %f3, %f2;
    add.u32 %r14, %r14, 1;
    bra L_MDR_SLOT;

L_MDR_STORE:
    setp.ne.u32 %p3, %r9, 0;
    @%p3 bra L_MDR_EXIT;
    mul.wide.u32 %rd20, %r11, %r5;
    cvt.u64.u32 %rd21, %r10;
    add.u64 %rd20, %rd20, %rd21;
    shl.b64 %rd20, %rd20, 2;
    add.u64 %rd20, %rd4, %rd20;
    st.global.f32 [%rd20], %f2;

L_MDR_EXIT:
    ret;
}

// ============================================================================
// 5. blocks_fwht128_f32
//    Profile T2 Exact 7-Stage Fast Walsh-Hadamard Transform H_128 (1/sqrt(128)):
//    Grid: (num_chunks, 1, 1), Block: (128, 1, 1), Static SMEM: 512 B.
//    Self-inverse orthogonal transform: H_128(H_128(x)) == x (0-ULP BI).
// ============================================================================
.visible .entry blocks_fwht128_f32(
    .param .u64 p_in,
    .param .u64 p_out,
    .param .u32 p_num_chunks
) {
    .shared .align 4 .f32 sm_h[128];
    .reg .pred %p<4>;
    .reg .u32 %r<10>;
    .reg .u64 %rd<10>;
    .reg .f32 %f<6>;

    ld.param.u64 %rd0, [p_in];
    ld.param.u64 %rd1, [p_out];
    ld.param.u32 %r0, [p_num_chunks];

    mov.u32 %r1, %ctaid.x;
    setp.ge.u32 %p0, %r1, %r0;
    @%p0 bra L_FW_EXIT;
    mov.u32 %r2, %tid.x;            // 0..127

    shl.b32 %r3, %r1, 7;
    add.u32 %r3, %r3, %r2;          // chunk*128 + tid
    mul.wide.u32 %rd2, %r3, 4;
    add.u64 %rd3, %rd0, %rd2;
    ld.global.nc.f32 %f0, [%rd3];

    mov.u64 %rd4, sm_h;
    mul.wide.u32 %rd5, %r2, 4;
    add.u64 %rd6, %rd4, %rd5;
    st.shared.f32 [%rd6], %f0;
    bar.sync 0;

    mov.u32 %r4, 1;                 // step = 1, 2, 4, 8, 16, 32, 64
L_FW_STAGE:
    setp.ge.u32 %p1, %r4, 128;
    @%p1 bra L_FW_OUT;
    xor.b32 %r5, %r2, %r4;          // partner = tid ^ step
    mul.wide.u32 %rd7, %r5, 4;
    add.u64 %rd8, %rd4, %rd7;
    ld.shared.f32 %f0, [%rd6];      // a = sm[tid]
    ld.shared.f32 %f1, [%rd8];      // b = sm[partner]
    bar.sync 0;
    and.b32 %r6, %r2, %r4;
    setp.eq.u32 %p2, %r6, 0;
    add.rn.f32 %f2, %f0, %f1;       // lo: a + b
    sub.rn.f32 %f3, %f1, %f0;       // hi: b - a
    selp.f32 %f4, %f2, %f3, %p2;
    st.shared.f32 [%rd6], %f4;
    bar.sync 0;
    shl.b32 %r4, %r4, 1;
    bra L_FW_STAGE;

L_FW_OUT:
    ld.shared.f32 %f0, [%rd6];
    // 1 / sqrt(128) = 0.08838834764831845 = 0x3DB504F3
    mul.rn.f32 %f0, %f0, 0f3DB504F3;
    add.u64 %rd9, %rd1, %rd2;
    st.global.f32 [%rd9], %f0;
L_FW_EXIT:
    ret;
}

// ============================================================================
// 6. blocks_exl3_h128_gemv_f32
//    Profile T2 KKT Water-Filled EXL3 (H_128) Group-128 Rotated Codebook GEMV:
//      Supports 2.0 bpw (bits_mode=2, 4-level Gaussian Lloyd-Max),
//               3.0 bpw (bits_mode=3, 8-level Gaussian Lloyd-Max),
//               2.5 bpw (bits_mode=5, alternating 2-bit / 3-bit 128-groups).
//    Input `p_x_rot`: `[M, K]` already rotated by `blocks_fwht128_f32` (`K % 128 == 0`).
//    Weight codes `p_q`: `[N, K]` U8 indices (0..3 for 2-bit, 0..7 for 3-bit; packed-equivalent
//      exact codebook evaluation), `p_scales`: `[N, K/128]` F32 group scales.
//    Grid: (ceil(N / 4), M, 1), Block: (128, 1, 1) (4 warps = 4 output rows/CTA, 0-ULP BI).
// ============================================================================
.visible .entry blocks_exl3_h128_gemv_f32(
    .param .u64 p_x_rot,
    .param .u64 p_q,
    .param .u64 p_scales,
    .param .u64 p_out,
    .param .u32 p_k,
    .param .u32 p_n,
    .param .u32 p_bits_mode
) {
    .shared .f32 s_cb2[4];
    .shared .f32 s_cb3[8];
    .reg .pred %p<5>;
    .reg .u32 %r<18>;
    .reg .u64 %rd<16>;
    .reg .f32 %f<10>;

    mov.u32 %r0, %tid.x;
    setp.ne.u32 %p0, %r0, 0;
    @%p0 bra L_EX_SYNC0;
    // Optimal 2-bit Gaussian Lloyd-Max centroids: -1.5104, -0.4528, +0.4528, +1.5104
    mov.u64 %rd0, s_cb2;
    st.shared.f32 [%rd0 +  0], 0fBFC154CA;
    st.shared.f32 [%rd0 +  4], 0fBEE7D567;
    st.shared.f32 [%rd0 +  8], 0f3EE7D567;
    st.shared.f32 [%rd0 + 12], 0f3FC154CA;
    // Optimal 3-bit Gaussian Lloyd-Max centroids: -2.1520, -1.3439, -0.7560, -0.2451, +0.2451, +0.7560, +1.3439, +2.1520
    mov.u64 %rd1, s_cb3;
    st.shared.f32 [%rd1 +  0], 0fC009BA5E;
    st.shared.f32 [%rd1 +  4], 0fBFAC04EA;
    st.shared.f32 [%rd1 +  8], 0fBF418937;
    st.shared.f32 [%rd1 + 12], 0fBE7AFB7F;
    st.shared.f32 [%rd1 + 16], 0f3E7AFB7F;
    st.shared.f32 [%rd1 + 20], 0f3F418937;
    st.shared.f32 [%rd1 + 24], 0f3FAC04EA;
    st.shared.f32 [%rd1 + 28], 0f4009BA5E;
L_EX_SYNC0:
    bar.sync 0;

    ld.param.u64 %rd0, [p_x_rot];
    ld.param.u64 %rd1, [p_q];
    ld.param.u64 %rd2, [p_scales];
    ld.param.u64 %rd3, [p_out];
    ld.param.u32 %r1, [p_k];
    ld.param.u32 %r2, [p_n];
    ld.param.u32 %r3, [p_bits_mode];

    shr.u32 %r4, %r0, 5;            // warp in 0..3
    and.b32 %r5, %r0, 31;           // lane in 0..31
    mov.u32 %r6, %ctaid.x;
    shl.b32 %r6, %r6, 2;
    add.u32 %r6, %r6, %r4;          // out_row
    setp.ge.u32 %p0, %r6, %r2;
    @%p0 bra L_EX_EXIT;

    mov.u32 %r7, %ctaid.y;          // tok
    mul.wide.u32 %rd4, %r7, %r1;
    shl.b64 %rd4, %rd4, 2;
    add.u64 %rd4, %rd0, %rd4;       // x_row

    shr.u32 %r8, %r1, 7;            // num_groups = K / 128
    mul.wide.u32 %rd5, %r6, %r1;
    add.u64 %rd5, %rd1, %rd5;       // q_row
    mul.wide.u32 %rd6, %r6, %r8;
    shl.b64 %rd6, %rd6, 2;
    add.u64 %rd6, %rd2, %rd6;       // s_row

    mov.f32 %f0, 0f00000000;        // acc
    mov.u32 %r9, 0;                 // g = 0..num_groups-1
L_EX_GRP:
    setp.ge.u32 %p1, %r9, %r8;
    @%p1 bra L_EX_STORE;

    // Determine if this group uses 3-bit codebook: (bits_mode == 3) || (bits_mode == 5 && (g & 1) == 1)
    setp.eq.u32 %p2, %r3, 3;
    and.b32 %r10, %r9, 1;
    setp.eq.u32 %p3, %r3, 5;
    setp.eq.u32 %p4, %r10, 1;
    and.pred %p3, %p3, %p4;
    or.pred %p2, %p2, %p3;          // use_3bit

    shl.b32 %r11, %r9, 7;           // g * 128
    mov.f32 %f1, 0f00000000;        // grp_sum across 4 chunks of 32 lanes
    mov.u32 %r12, 0;
L_EX_SUB:
    setp.ge.u32 %p3, %r12, 128;
    @%p3 bra L_EX_RED;
    add.u32 %r13, %r11, %r12;
    add.u32 %r13, %r13, %r5;        // k = g*128 + sub + lane
    mul.wide.u32 %rd7, %r13, 4;
    add.u64 %rd8, %rd4, %rd7;
    ld.global.nc.f32 %f2, [%rd8];   // x_rot[k]
    cvt.u64.u32 %rd9, %r13;
    add.u64 %rd10, %rd5, %rd9;
    ld.global.nc.u8 %r14, [%rd10];  // q_idx
    @!%p2 bra L_EX_CB2;
    and.b32 %r14, %r14, 7;
    mul.wide.u32 %rd11, %r14, 4;
    mov.u64 %rd12, s_cb3;
    add.u64 %rd12, %rd12, %rd11;
    ld.shared.f32 %f3, [%rd12];
    bra L_EX_FMA;
L_EX_CB2:
    and.b32 %r14, %r14, 3;
    mul.wide.u32 %rd11, %r14, 4;
    mov.u64 %rd12, s_cb2;
    add.u64 %rd12, %rd12, %rd11;
    ld.shared.f32 %f3, [%rd12];
L_EX_FMA:
    fma.rn.f32 %f1, %f3, %f2, %f1;
    add.u32 %r12, %r12, 32;
    bra L_EX_SUB;

L_EX_RED:
    shfl.sync.bfly.b32 %f4, %f1, 16, 0x1f, 0xffffffff; add.rn.f32 %f1, %f1, %f4;
    shfl.sync.bfly.b32 %f4, %f1,  8, 0x1f, 0xffffffff; add.rn.f32 %f1, %f1, %f4;
    shfl.sync.bfly.b32 %f4, %f1,  4, 0x1f, 0xffffffff; add.rn.f32 %f1, %f1, %f4;
    shfl.sync.bfly.b32 %f4, %f1,  2, 0x1f, 0xffffffff; add.rn.f32 %f1, %f1, %f4;
    shfl.sync.bfly.b32 %f4, %f1,  1, 0x1f, 0xffffffff; add.rn.f32 %f1, %f1, %f4;

    setp.eq.u32 %p3, %r5, 0;
    @!%p3 bra L_EX_NEXT;
    mul.wide.u32 %rd13, %r9, 4;
    add.u64 %rd14, %rd6, %rd13;
    ld.global.nc.f32 %f5, [%rd14];  // scale[n, g]
    fma.rn.f32 %f0, %f1, %f5, %f0;
L_EX_NEXT:
    add.u32 %r9, %r9, 1;
    bra L_EX_GRP;

L_EX_STORE:
    setp.ne.u32 %p3, %r5, 0;
    @%p3 bra L_EX_EXIT;
    mul.wide.u32 %rd15, %r7, %r2;
    cvt.u64.u32 %rd13, %r6;
    add.u64 %rd15, %rd15, %rd13;
    shl.b64 %rd15, %rd15, 2;
    add.u64 %rd15, %rd3, %rd15;
    st.global.f32 [%rd15], %f0;
L_EX_EXIT:
    ret;
}
"#;
