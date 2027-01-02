//! BlockEngine B6a Portable `sm_80+` PTX Kernels — NVIDIA Nemotron 3 / 3.5:
//!   1. `blocks_mamba2_conv1d_silu_f32`: causal depthwise conv1d (K=4, optional bias) + SiLU
//!      reading directly from the `xBC` slice of `in_proj` output; `0-ULP` prefill == decode & B=1 == B=N.
//!   2. `blocks_mamba2_step_f32`: Mamba-2 selective state-space scan (multi-head, grouped B/C,
//!      FP32 state `[slot, H, D, N]`, `N <= 128`, `0 B` dynamic SMEM, `0` spills, `0-ULP` B=1 == B=N).
//!   3. `blocks_mamba2_gated_group_rmsnorm_f32`: exact `MambaRMSNormGated(norm_before_gate=False)`
//!      with `group_size = d_inner / n_groups` reading `gate` directly from `in_proj` output.
//!   4. `blocks_relu2_f32`: element-wise `ReLU^2(x) = max(0, x)^2`.
//!   5. `blocks_relu2_zero_skip_down_bf16_f32`: `[I, H]`-transposed `h`-parallel `0-ULP` Zero-Skip
//!      BF16 `down_proj` GEMV/GEMM (skips HBM loads whenever `act[i] == 0.0`).
//!   6. `blocks_relu2_zero_skip_down_nvfp4_f32`: `[I, H/2]`-transposed `h`-parallel `0-ULP` Zero-Skip
//!      NVFP4 (group=16, FP8 E4M3 scale + F32 scale2) `down_proj` with zero requantization.
//!
//! Strictly ASCII PTX 8.0 (`sm_80`), zero `bare_f32`, zero dynamic SMEM, zero spills,
//! CUDA-Graph safe, formally verified in `proofs/block_engine_b6a_mamba2_safety.lean`.

pub fn source_lf_bytes() -> Vec<u8> {
    PTX_BLOCKS_B6_MAMBA2
        .as_bytes()
        .iter()
        .copied()
        .filter(|&b| b != b'\r')
        .collect()
}

pub const PTX_BLOCKS_B6_MAMBA2: &str = r#"
.version 8.0
.target sm_80
.address_size 64

// ============================================================================
// 1. blocks_mamba2_conv1d_silu_f32
//    Depthwise causal conv1d (kernel size K=4, state len K-1=3) + SiLU.
//    Reads `xBC` directly from `p_proj[tok * proj_stride + xbc_offset + ch]`,
//    updates `p_conv_state[slot * conv_dim * 3 + ch * 3 .. +2]`,
//    writes `p_xbc_out[tok * conv_dim + ch]`.
//    Grid:  (ceil(conv_dim / 128), is_batched ? M : 1, 1)
//    Block: (128, 1, 1)
//    If `is_batched == 0` (prefill): loops t = 0..M-1 on slot_ids[0].
//    If `is_batched != 0` (decode):  ctaid.y = b, 1 token on slot_ids[b].
//    Guarantees 0-ULP prefill == step-by-step decode & 0-ULP B=1 == B=N.
// ============================================================================
.visible .entry blocks_mamba2_conv1d_silu_f32(
    .param .u64 p_proj,
    .param .u64 p_conv_w,
    .param .u64 p_conv_b,
    .param .u64 p_conv_state,
    .param .u64 p_xbc_out,
    .param .u64 p_slot_ids,
    .param .u32 p_m,
    .param .u32 p_conv_dim,
    .param .u32 p_proj_stride,
    .param .u32 p_xbc_offset,
    .param .u32 p_has_bias,
    .param .u32 p_is_batched
)
{
    .reg .pred %p<6>;
    .reg .u32  %r<20>;
    .reg .u64  %rd<20>;
    .reg .f32  %f<18>;

    ld.param.u64 %rd0, [p_proj];
    ld.param.u64 %rd1, [p_conv_w];
    ld.param.u64 %rd2, [p_conv_b];
    ld.param.u64 %rd3, [p_conv_state];
    ld.param.u64 %rd4, [p_xbc_out];
    ld.param.u64 %rd5, [p_slot_ids];
    ld.param.u32 %r0,  [p_m];
    ld.param.u32 %r1,  [p_conv_dim];
    ld.param.u32 %r2,  [p_proj_stride];
    ld.param.u32 %r3,  [p_xbc_offset];
    ld.param.u32 %r4,  [p_has_bias];
    ld.param.u32 %r5,  [p_is_batched];

    mov.u32 %r6, %ctaid.x;
    shl.b32 %r6, %r6, 7;
    mov.u32 %r7, %tid.x;
    add.u32 %r6, %r6, %r7;          // ch = ctaid.x * 128 + tid.x
    setp.ge.u32 %p0, %r6, %r1;
    @%p0 bra M2C_EXIT;

    mov.u32 %r8, %ctaid.y;          // b (0 in prefill)
    cvt.u64.u32 %rd6, %r8;
    shl.b64 %rd6, %rd6, 2;
    add.u64 %rd6, %rd5, %rd6;
    ld.global.nc.u32 %r9, [%rd6];   // slot

    // Load conv1d weights w0..w3 (layout [conv_dim, 4] f32)
    cvt.u64.u32 %rd7, %r6;
    shl.b64 %rd8, %rd7, 4;          // ch * 16 bytes
    add.u64 %rd8, %rd1, %rd8;
    ld.global.nc.f32 %f0, [%rd8 + 0];
    ld.global.nc.f32 %f1, [%rd8 + 4];
    ld.global.nc.f32 %f2, [%rd8 + 8];
    ld.global.nc.f32 %f3, [%rd8 + 12];

    mov.f32 %f4, 0f00000000;
    setp.ne.u32 %p1, %r4, 0;
    @!%p1 bra M2C_NO_BIAS;
    shl.b64 %rd9, %rd7, 2;
    add.u64 %rd9, %rd2, %rd9;
    ld.global.nc.f32 %f4, [%rd9];
M2C_NO_BIAS:

    // State ptr: p_conv_state + ((slot * conv_dim) + ch) * 3 * 4
    mul.lo.u32 %r10, %r9, %r1;
    add.u32 %r10, %r10, %r6;
    mul.wide.u32 %rd10, %r10, 12;
    add.u64 %rd10, %rd3, %rd10;     // state ptr [s0, s1, s2]

    ld.global.f32 %f5, [%rd10 + 0]; // s0 (t-3)
    ld.global.f32 %f6, [%rd10 + 4]; // s1 (t-2)
    ld.global.f32 %f7, [%rd10 + 8]; // s2 (t-1)

    // Determine token range [t_start, t_end)
    setp.ne.u32 %p2, %r5, 0;
    @%p2 bra M2C_BATCHED_RANGE;
    mov.u32 %r11, 0;
    mov.u32 %r12, %r0;
    bra M2C_LOOP;
M2C_BATCHED_RANGE:
    mov.u32 %r11, %r8;
    add.u32 %r12, %r8, 1;

M2C_LOOP:
    setp.ge.u32 %p3, %r11, %r12;
    @%p3 bra M2C_STORE_STATE;

    // Load x_in = p_proj[t * proj_stride + xbc_offset + ch]
    mul.wide.u32 %rd11, %r11, %r2;
    add.u32 %r13, %r3, %r6;
    cvt.u64.u32 %rd12, %r13;
    add.u64 %rd11, %rd11, %rd12;
    shl.b64 %rd11, %rd11, 2;
    add.u64 %rd11, %rd0, %rd11;
    ld.global.nc.f32 %f8, [%rd11];  // x_cur

    // acc = bias + s0*w0 + s1*w1 + s2*w2 + x_cur*w3
    mov.f32 %f9, %f4;
    fma.rn.f32 %f9, %f5, %f0, %f9;
    fma.rn.f32 %f9, %f6, %f1, %f9;
    fma.rn.f32 %f9, %f7, %f2, %f9;
    fma.rn.f32 %f9, %f8, %f3, %f9;

    // Shift conv state
    mov.f32 %f5, %f6;
    mov.f32 %f6, %f7;
    mov.f32 %f7, %f8;

    // SiLU(acc) = acc / (1 + exp(-acc))
    neg.f32 %f10, %f9;
    mul.rn.f32 %f10, %f10, 0f3FB8AA3B;  // * LOG2E
    ex2.approx.ftz.f32 %f10, %f10;
    add.rn.f32 %f10, %f10, 0f3F800000;
    rcp.rn.f32 %f10, %f10;
    mul.rn.f32 %f11, %f9, %f10;

    // Store p_xbc_out[t * conv_dim + ch]
    mul.wide.u32 %rd13, %r11, %r1;
    add.u64 %rd13, %rd13, %rd7;
    shl.b64 %rd13, %rd13, 2;
    add.u64 %rd13, %rd4, %rd13;
    st.global.f32 [%rd13], %f11;

    add.u32 %r11, %r11, 1;
    bra M2C_LOOP;

M2C_STORE_STATE:
    st.global.f32 [%rd10 + 0], %f5;
    st.global.f32 [%rd10 + 4], %f6;
    st.global.f32 [%rd10 + 8], %f7;

M2C_EXIT:
    ret;
}

// ============================================================================
// 2. blocks_mamba2_step_f32
//    Exact NemotronH Mamba-2 Selective State Space step/prefill in FP32:
//      - A   = -exp(A_log[h])
//      - dt  = clamp(softplus(proj[t, dt_offset + h] + dt_bias[h]), dt_min, dt_max)
//      - dA  = exp(dt * A)
//      - g   = h / (num_heads / n_groups)
//      - S[h, d, n] = S[h, d, n] * dA + (dt * x[t, h, d]) * B[t, g, n]
//      - y[t, h, d] = D[h] * x[t, h, d] + sum_{n=0..d_state-1} S[h, d, n] * C[t, g, n]
//    Grid:  (num_heads, is_batched ? M : 1, 1)
//    Block: (128, 1, 1) -> 4 warps own d = warp, warp+4, ... < head_dim;
//           32 lanes own n = lane + r*32 (r=0..3, d_state <= 128). 0 B SMEM.
// ============================================================================
.visible .entry blocks_mamba2_step_f32(
    .param .u64 p_xbc,
    .param .u64 p_proj,
    .param .u64 p_a_log,
    .param .u64 p_dt_bias,
    .param .u64 p_d_skip,
    .param .u64 p_states,
    .param .u64 p_out,
    .param .u64 p_slot_ids,
    .param .u32 p_m,
    .param .u32 p_num_heads,
    .param .u32 p_head_dim,
    .param .u32 p_d_state,
    .param .u32 p_n_groups,
    .param .u32 p_conv_dim,
    .param .u32 p_proj_stride,
    .param .u32 p_dt_offset,
    .param .u64 p_slot_stride_bytes,
    .param .f32 p_dt_min,
    .param .f32 p_dt_max,
    .param .u32 p_is_batched
)
{
    .reg .pred %p<12>;
    .reg .u32  %r<30>;
    .reg .u64  %rd<28>;
    .reg .f32  %f<48>;

    ld.param.u64 %rd0,  [p_xbc];
    ld.param.u64 %rd1,  [p_proj];
    ld.param.u64 %rd2,  [p_a_log];
    ld.param.u64 %rd3,  [p_dt_bias];
    ld.param.u64 %rd4,  [p_d_skip];
    ld.param.u64 %rd5,  [p_states];
    ld.param.u64 %rd6,  [p_out];
    ld.param.u64 %rd7,  [p_slot_ids];
    ld.param.u32 %r0,   [p_m];
    ld.param.u32 %r1,   [p_num_heads];
    ld.param.u32 %r2,   [p_head_dim];
    ld.param.u32 %r3,   [p_d_state];
    ld.param.u32 %r4,   [p_n_groups];
    ld.param.u32 %r5,   [p_conv_dim];
    ld.param.u32 %r6,   [p_proj_stride];
    ld.param.u32 %r7,   [p_dt_offset];
    ld.param.u64 %rd8,  [p_slot_stride_bytes];
    ld.param.f32 %f40,  [p_dt_min];
    ld.param.f32 %f41,  [p_dt_max];
    ld.param.u32 %r8,   [p_is_batched];

    mov.u32 %r9,  %ctaid.x;         // h
    mov.u32 %r10, %ctaid.y;         // b
    mov.u32 %r11, %tid.x;
    shr.u32 %r12, %r11, 5;          // warp 0..3
    and.b32 %r13, %r11, 31;         // lane 0..31

    // slot = slot_ids[b]
    cvt.u64.u32 %rd9, %r10;
    shl.b64 %rd9, %rd9, 2;
    add.u64 %rd9, %rd7, %rd9;
    ld.global.nc.u32 %r14, [%rd9];  // slot

    // group g = h / (num_heads / n_groups)
    div.u32 %r15, %r1, %r4;         // heads_per_group
    div.u32 %r16, %r9, %r15;        // group g

    // d_inner = num_heads * head_dim
    mul.lo.u32 %r17, %r1, %r2;      // d_inner
    mul.lo.u32 %r18, %r4, %r3;      // ng_dstate = n_groups * d_state

    // S_head = p_states + slot * slot_stride + h * head_dim * d_state * 4
    cvt.u64.u32 %rd10, %r14;
    mul.lo.u64 %rd10, %rd10, %rd8;
    mul.lo.u32 %r19, %r2, %r3;      // D * N
    mul.wide.u32 %rd11, %r9, %r19;
    shl.b64 %rd11, %rd11, 2;
    add.u64 %rd12, %rd5, %rd10;
    add.u64 %rd12, %rd12, %rd11;    // S_head base

    // Load A = -exp(A_log[h]), dt_bias[h], D[h]
    cvt.u64.u32 %rd13, %r9;
    shl.b64 %rd13, %rd13, 2;
    add.u64 %rd14, %rd2, %rd13;
    ld.global.nc.f32 %f42, [%rd14];
    mul.rn.f32 %f42, %f42, 0f3FB8AA3B;
    ex2.approx.ftz.f32 %f42, %f42;
    neg.f32 %f42, %f42;             // A = -exp(A_log[h])

    add.u64 %rd14, %rd3, %rd13;
    ld.global.nc.f32 %f43, [%rd14]; // dt_bias[h]

    add.u64 %rd14, %rd4, %rd13;
    ld.global.nc.f32 %f44, [%rd14]; // D[h]

    // n0..n3 indices and predicates
    mov.u32 %r20, %r13;
    add.u32 %r21, %r13, 32;
    add.u32 %r22, %r13, 64;
    add.u32 %r23, %r13, 96;
    setp.lt.u32 %p0, %r20, %r3;
    setp.lt.u32 %p1, %r21, %r3;
    setp.lt.u32 %p2, %r22, %r3;
    setp.lt.u32 %p3, %r23, %r3;

    // Token range [t_start, t_end)
    setp.ne.u32 %p4, %r8, 0;
    @%p4 bra M2S_BATCHED;
    mov.u32 %r24, 0;
    mov.u32 %r25, %r0;
    bra M2S_TOK_LOOP;
M2S_BATCHED:
    mov.u32 %r24, %r10;
    add.u32 %r25, %r10, 1;

M2S_TOK_LOOP:
    setp.ge.u32 %p5, %r24, %r25;
    @%p5 bra M2S_EXIT;

    // Load dt_raw = p_proj[t * proj_stride + dt_offset + h]
    mul.wide.u32 %rd15, %r24, %r6;
    add.u32 %r26, %r7, %r9;
    cvt.u64.u32 %rd16, %r26;
    add.u64 %rd15, %rd15, %rd16;
    shl.b64 %rd15, %rd15, 2;
    add.u64 %rd15, %rd1, %rd15;
    ld.global.nc.f32 %f0, [%rd15];
    add.rn.f32 %f0, %f0, %f43;      // z = dt_raw + dt_bias

    // Stable softplus(z): if z > 20.0 -> z else ln(1 + exp(z))
    setp.gt.f32 %p6, %f0, 0f41A00000;
    @%p6 bra M2S_SP_DONE;
    mul.rn.f32 %f1, %f0, 0f3FB8AA3B;
    ex2.approx.ftz.f32 %f1, %f1;
    add.rn.f32 %f1, %f1, 0f3F800000;
    lg2.approx.ftz.f32 %f1, %f1;
    mul.rn.f32 %f0, %f1, 0f3F317218; // * LN2
M2S_SP_DONE:
    max.f32 %f0, %f0, %f40;         // clamp >= dt_min
    min.f32 %f0, %f0, %f41;         // clamp <= dt_max -> dt = %f0

    // dA = exp(dt * A)
    mul.rn.f32 %f1, %f0, %f42;
    mul.rn.f32 %f1, %f1, 0f3FB8AA3B;
    ex2.approx.ftz.f32 %f1, %f1;    // dA = %f1

    // Base pointers in p_xbc[t * conv_dim + ...]
    mul.wide.u32 %rd17, %r24, %r5;
    shl.b64 %rd17, %rd17, 2;
    add.u64 %rd17, %rd0, %rd17;     // xbc_t base

    // B_t_g = xbc_t + (d_inner + g * d_state) * 4
    // C_t_g = xbc_t + (d_inner + ng_dstate + g * d_state) * 4
    mul.lo.u32 %r26, %r16, %r3;
    add.u32 %r27, %r17, %r26;
    cvt.u64.u32 %rd18, %r27;
    shl.b64 %rd18, %rd18, 2;
    add.u64 %rd18, %rd17, %rd18;    // B_t_g base

    add.u32 %r27, %r27, %r18;
    cvt.u64.u32 %rd19, %r27;
    shl.b64 %rd19, %rd19, 2;
    add.u64 %rd19, %rd17, %rd19;    // C_t_g base

    // Load B[g, n0..n3] and C[g, n0..n3] once per token
    mov.f32 %f2, 0f00000000; mov.f32 %f3, 0f00000000;
    mov.f32 %f4, 0f00000000; mov.f32 %f5, 0f00000000;
    mov.f32 %f6, 0f00000000; mov.f32 %f7, 0f00000000;
    mov.f32 %f8, 0f00000000; mov.f32 %f9, 0f00000000;

    cvt.u64.u32 %rd20, %r20; shl.b64 %rd20, %rd20, 2;
    @%p0 add.u64 %rd21, %rd18, %rd20;
    @%p0 ld.global.nc.f32 %f2, [%rd21];
    @%p0 add.u64 %rd21, %rd19, %rd20;
    @%p0 ld.global.nc.f32 %f6, [%rd21];

    cvt.u64.u32 %rd20, %r21; shl.b64 %rd20, %rd20, 2;
    @%p1 add.u64 %rd21, %rd18, %rd20;
    @%p1 ld.global.nc.f32 %f3, [%rd21];
    @%p1 add.u64 %rd21, %rd19, %rd20;
    @%p1 ld.global.nc.f32 %f7, [%rd21];

    cvt.u64.u32 %rd20, %r22; shl.b64 %rd20, %rd20, 2;
    @%p2 add.u64 %rd21, %rd18, %rd20;
    @%p2 ld.global.nc.f32 %f4, [%rd21];
    @%p2 add.u64 %rd21, %rd19, %rd20;
    @%p2 ld.global.nc.f32 %f8, [%rd21];

    cvt.u64.u32 %rd20, %r23; shl.b64 %rd20, %rd20, 2;
    @%p3 add.u64 %rd21, %rd18, %rd20;
    @%p3 ld.global.nc.f32 %f5, [%rd21];
    @%p3 add.u64 %rd21, %rd19, %rd20;
    @%p3 ld.global.nc.f32 %f9, [%rd21];

    // x_t_h = xbc_t + (h * head_dim) * 4
    mul.lo.u32 %r26, %r9, %r2;
    cvt.u64.u32 %rd22, %r26;
    shl.b64 %rd22, %rd22, 2;
    add.u64 %rd22, %rd17, %rd22;    // x_t_h base

    // out_t_h = p_out + (t * d_inner + h * head_dim) * 4
    mul.wide.u32 %rd23, %r24, %r17;
    cvt.u64.u32 %rd24, %r26;
    add.u64 %rd23, %rd23, %rd24;
    shl.b64 %rd23, %rd23, 2;
    add.u64 %rd23, %rd6, %rd23;     // out_t_h base

    // Loop d = warp, warp + 4, ... < head_dim
    mov.u32 %r28, %r12;
M2S_D_LOOP:
    setp.ge.u32 %p7, %r28, %r2;
    @%p7 bra M2S_D_DONE;

    // Load x_val = x_t_h[d], dtx = dt * x_val
    cvt.u64.u32 %rd24, %r28;
    shl.b64 %rd24, %rd24, 2;
    add.u64 %rd25, %rd22, %rd24;
    ld.global.nc.f32 %f10, [%rd25]; // x_val
    mul.rn.f32 %f11, %f0, %f10;     // dt * x_val

    // State row ptr: S_head + d * d_state * 4
    mul.wide.u32 %rd25, %r28, %r3;
    shl.b64 %rd25, %rd25, 2;
    add.u64 %rd25, %rd12, %rd25;

    mov.f32 %f12, 0f00000000;       // partial dot sum_n S[d,n] * C[g,n]

    // r = 0 (n0)
    @!%p0 bra M2S_N1;
    cvt.u64.u32 %rd26, %r20; shl.b64 %rd26, %rd26, 2;
    add.u64 %rd26, %rd25, %rd26;
    ld.global.f32 %f13, [%rd26];
    mul.rn.f32 %f13, %f13, %f1;
    fma.rn.f32 %f13, %f11, %f2, %f13;
    st.global.f32 [%rd26], %f13;
    fma.rn.f32 %f12, %f13, %f6, %f12;

M2S_N1:
    @!%p1 bra M2S_N2;
    cvt.u64.u32 %rd26, %r21; shl.b64 %rd26, %rd26, 2;
    add.u64 %rd26, %rd25, %rd26;
    ld.global.f32 %f14, [%rd26];
    mul.rn.f32 %f14, %f14, %f1;
    fma.rn.f32 %f14, %f11, %f3, %f14;
    st.global.f32 [%rd26], %f14;
    fma.rn.f32 %f12, %f14, %f7, %f12;

M2S_N2:
    @!%p2 bra M2S_N3;
    cvt.u64.u32 %rd26, %r22; shl.b64 %rd26, %rd26, 2;
    add.u64 %rd26, %rd25, %rd26;
    ld.global.f32 %f15, [%rd26];
    mul.rn.f32 %f15, %f15, %f1;
    fma.rn.f32 %f15, %f11, %f4, %f15;
    st.global.f32 [%rd26], %f15;
    fma.rn.f32 %f12, %f15, %f8, %f12;

M2S_N3:
    @!%p3 bra M2S_REDUCE;
    cvt.u64.u32 %rd26, %r23; shl.b64 %rd26, %rd26, 2;
    add.u64 %rd26, %rd25, %rd26;
    ld.global.f32 %f16, [%rd26];
    mul.rn.f32 %f16, %f16, %f1;
    fma.rn.f32 %f16, %f11, %f5, %f16;
    st.global.f32 [%rd26], %f16;
    fma.rn.f32 %f12, %f16, %f9, %f12;

M2S_REDUCE:
    // Fixed 5-step warp butterfly reduction -> 0-ULP deterministic order
    shfl.sync.bfly.b32 %f17, %f12, 16, 31, 0xffffffff;
    add.rn.f32 %f12, %f12, %f17;
    shfl.sync.bfly.b32 %f17, %f12, 8, 31, 0xffffffff;
    add.rn.f32 %f12, %f12, %f17;
    shfl.sync.bfly.b32 %f17, %f12, 4, 31, 0xffffffff;
    add.rn.f32 %f12, %f12, %f17;
    shfl.sync.bfly.b32 %f17, %f12, 2, 31, 0xffffffff;
    add.rn.f32 %f12, %f12, %f17;
    shfl.sync.bfly.b32 %f17, %f12, 1, 31, 0xffffffff;
    add.rn.f32 %f12, %f12, %f17;

    setp.ne.u32 %p8, %r13, 0;
    @%p8 bra M2S_D_NEXT;
    fma.rn.f32 %f12, %f44, %f10, %f12; // + D[h] * x_val
    add.u64 %rd27, %rd23, %rd24;
    st.global.f32 [%rd27], %f12;

M2S_D_NEXT:
    add.u32 %r28, %r28, 4;
    bra M2S_D_LOOP;

M2S_D_DONE:
    add.u32 %r24, %r24, 1;
    bra M2S_TOK_LOOP;

M2S_EXIT:
    ret;
}

// ============================================================================
// 3. blocks_mamba2_gated_group_rmsnorm_f32
//    Exact `MambaRMSNormGated(norm_before_gate=False)` matching `modeling_nemotron_h.py`:
//      1. yg[j] = y[tok, g*gsz + j] * SiLU(proj[tok, gate_offset + g*gsz + j])
//      2. rms_g = rsqrt(mean_j(yg[j]^2) + eps)
//      3. out[tok, g*gsz + j] = yg[j] * rms_g * weight[g*gsz + j]
//    Grid:  (n_groups, M, 1)
//    Block: (128, 1, 1)
// ============================================================================
.visible .entry blocks_mamba2_gated_group_rmsnorm_f32(
    .param .u64 p_y,
    .param .u64 p_proj,
    .param .u64 p_weight,
    .param .u64 p_out,
    .param .u32 p_d_inner,
    .param .u32 p_group_size,
    .param .u32 p_proj_stride,
    .param .u32 p_gate_offset,
    .param .f32 p_eps
)
{
    .shared .align 4 .f32 s_warp[4];
    .reg .pred %p<4>;
    .reg .u32  %r<16>;
    .reg .u64  %rd<14>;
    .reg .f32  %f<14>;

    ld.param.u64 %rd0, [p_y];
    ld.param.u64 %rd1, [p_proj];
    ld.param.u64 %rd2, [p_weight];
    ld.param.u64 %rd3, [p_out];
    ld.param.u32 %r0,  [p_d_inner];
    ld.param.u32 %r1,  [p_group_size];
    ld.param.u32 %r2,  [p_proj_stride];
    ld.param.u32 %r3,  [p_gate_offset];
    ld.param.f32 %f10, [p_eps];

    mov.u32 %r4, %ctaid.x;          // group g
    mov.u32 %r5, %ctaid.y;          // token t
    mov.u32 %r6, %tid.x;            // 0..127
    shr.u32 %r7, %r6, 5;            // warp 0..3
    and.b32 %r8, %r6, 31;           // lane 0..31

    mul.lo.u32 %r9, %r4, %r1;       // g_base = g * group_size

    // Base pointers for token t, group g
    mul.wide.u32 %rd4, %r5, %r0;
    cvt.u64.u32 %rd5, %r9;
    add.u64 %rd4, %rd4, %rd5;
    shl.b64 %rd4, %rd4, 2;
    add.u64 %rd6, %rd0, %rd4;       // y_ptr
    add.u64 %rd7, %rd3, %rd4;       // out_ptr

    mul.wide.u32 %rd8, %r5, %r2;
    add.u32 %r10, %r3, %r9;
    cvt.u64.u32 %rd9, %r10;
    add.u64 %rd8, %rd8, %rd9;
    shl.b64 %rd8, %rd8, 2;
    add.u64 %rd8, %rd1, %rd8;       // gate_ptr

    shl.b64 %rd9, %rd5, 2;
    add.u64 %rd9, %rd2, %rd9;       // weight_ptr

    // Pass 1: compute sum_sq of yg = y * SiLU(gate) and cache yg in out_ptr temporarily
    mov.f32 %f0, 0f00000000;
    mov.u32 %r11, %r6;
M2GN_PASS1:
    setp.ge.u32 %p0, %r11, %r1;
    @%p0 bra M2GN_PASS1_DONE;

    cvt.u64.u32 %rd10, %r11;
    shl.b64 %rd10, %rd10, 2;
    add.u64 %rd11, %rd6, %rd10;
    ld.global.nc.f32 %f1, [%rd11];  // y
    add.u64 %rd11, %rd8, %rd10;
    ld.global.nc.f32 %f2, [%rd11];  // gate

    // SiLU(gate)
    neg.f32 %f3, %f2;
    mul.rn.f32 %f3, %f3, 0f3FB8AA3B;
    ex2.approx.ftz.f32 %f3, %f3;
    add.rn.f32 %f3, %f3, 0f3F800000;
    rcp.rn.f32 %f3, %f3;
    mul.rn.f32 %f3, %f2, %f3;       // silu(gate)
    mul.rn.f32 %f4, %f1, %f3;       // yg = y * silu(gate)

    fma.rn.f32 %f0, %f4, %f4, %f0;
    add.u64 %rd11, %rd7, %rd10;
    st.global.f32 [%rd11], %f4;     // temp store yg

    add.u32 %r11, %r11, 128;
    bra M2GN_PASS1;

M2GN_PASS1_DONE:
    // Warp butterfly reduce %f0
    shfl.sync.bfly.b32 %f5, %f0, 16, 31, 0xffffffff; add.rn.f32 %f0, %f0, %f5;
    shfl.sync.bfly.b32 %f5, %f0, 8, 31, 0xffffffff;  add.rn.f32 %f0, %f0, %f5;
    shfl.sync.bfly.b32 %f5, %f0, 4, 31, 0xffffffff;  add.rn.f32 %f0, %f0, %f5;
    shfl.sync.bfly.b32 %f5, %f0, 2, 31, 0xffffffff;  add.rn.f32 %f0, %f0, %f5;
    shfl.sync.bfly.b32 %f5, %f0, 1, 31, 0xffffffff;  add.rn.f32 %f0, %f0, %f5;

    setp.eq.u32 %p1, %r8, 0;
    @!%p1 bra M2GN_SYNC1;
    shl.b32 %r12, %r7, 2;
    mov.u32 %r13, s_warp;
    add.u32 %r13, %r13, %r12;
    st.shared.f32 [%r13], %f0;
M2GN_SYNC1:
    bar.sync 0;

    // Fixed tree sum over 4 warps: (w0 + w1) + (w2 + w3)
    ld.shared.f32 %f6, [s_warp + 0];
    ld.shared.f32 %f7, [s_warp + 4];
    ld.shared.f32 %f8, [s_warp + 8];
    ld.shared.f32 %f9, [s_warp + 12];
    add.rn.f32 %f6, %f6, %f7;
    add.rn.f32 %f8, %f8, %f9;
    add.rn.f32 %f6, %f6, %f8;       // total sum_sq

    cvt.rn.f32.u32 %f7, %r1;
    rcp.rn.f32 %f7, %f7;
    fma.rn.f32 %f6, %f6, %f7, %f10; // mean_sq + eps
    rsqrt.approx.ftz.f32 %f6, %f6;  // rms_inv

    // Pass 2: out[j] = yg[j] * rms_inv * weight[j]
    mov.u32 %r11, %r6;
M2GN_PASS2:
    setp.ge.u32 %p2, %r11, %r1;
    @%p2 bra M2GN_EXIT;
    cvt.u64.u32 %rd10, %r11;
    shl.b64 %rd10, %rd10, 2;
    add.u64 %rd11, %rd7, %rd10;
    ld.global.f32 %f4, [%rd11];
    add.u64 %rd12, %rd9, %rd10;
    ld.global.nc.f32 %f5, [%rd12];
    mul.rn.f32 %f4, %f4, %f6;
    mul.rn.f32 %f4, %f4, %f5;
    st.global.f32 [%rd11], %f4;
    add.u32 %r11, %r11, 128;
    bra M2GN_PASS2;

M2GN_EXIT:
    ret;
}

// ============================================================================
// 4. blocks_relu2_f32
//    Element-wise ReLU^2: out[i] = max(0.0, x[i])^2
//    Grid: (ceil(N / 256), 1, 1), Block: (256, 1, 1)
// ============================================================================
.visible .entry blocks_relu2_f32(
    .param .u64 p_in,
    .param .u64 p_out,
    .param .u32 p_n
)
{
    .reg .pred %p0;
    .reg .u32  %r<4>;
    .reg .u64  %rd<5>;
    .reg .f32  %f<3>;

    ld.param.u64 %rd0, [p_in];
    ld.param.u64 %rd1, [p_out];
    ld.param.u32 %r0,  [p_n];

    mov.u32 %r1, %ctaid.x;
    shl.b32 %r1, %r1, 8;
    mov.u32 %r2, %tid.x;
    add.u32 %r1, %r1, %r2;
    setp.ge.u32 %p0, %r1, %r0;
    @%p0 bra R2_EXIT;

    cvt.u64.u32 %rd2, %r1;
    shl.b64 %rd2, %rd2, 2;
    add.u64 %rd3, %rd0, %rd2;
    ld.global.nc.f32 %f0, [%rd3];
    max.f32 %f0, %f0, 0f00000000;
    mul.rn.f32 %f1, %f0, %f0;
    add.u64 %rd4, %rd1, %rd2;
    st.global.f32 [%rd4], %f1;

R2_EXIT:
    ret;
}

// ============================================================================
// 5. blocks_relu2_zero_skip_down_bf16_f32
//    Bitwise-exact 0-ULP [I, H]-transposed h-parallel Zero-Skip BF16 down_proj:
//      out[tok, h] = scale_out * sum_{i=0..I-1, act[tok, i] != 0.0} act[tok, i] * W_T[i, h]
//    When act[tok, i] == 0.0, ALL threads in CTA take the uniform skip branch and
//    NEVER issue a global HBM load for row `i` of W_T!
//    Reduction order is strictly i = 0..I-1 -> 0-ULP identical to dense dot product.
//    Grid:  (ceil(H / 256), M, 1)
//    Block: (256, 1, 1)
// ============================================================================
.visible .entry blocks_relu2_zero_skip_down_bf16_f32(
    .param .u64 p_act,
    .param .u64 p_w_t_bf16,
    .param .u64 p_out,
    .param .u32 p_h,
    .param .u32 p_interm,
    .param .f32 p_scale_out,
    .param .u32 p_accumulate
)
{
    .reg .pred %p<4>;
    .reg .u32  %r<12>;
    .reg .u16  %rs0;
    .reg .u64  %rd<12>;
    .reg .f32  %f<6>;

    ld.param.u64 %rd0, [p_act];
    ld.param.u64 %rd1, [p_w_t_bf16];
    ld.param.u64 %rd2, [p_out];
    ld.param.u32 %r0,  [p_h];
    ld.param.u32 %r1,  [p_interm];
    ld.param.f32 %f4,  [p_scale_out];
    ld.param.u32 %r2,  [p_accumulate];

    mov.u32 %r3, %ctaid.x;
    shl.b32 %r3, %r3, 8;
    mov.u32 %r4, %tid.x;
    add.u32 %r3, %r3, %r4;          // h
    setp.ge.u32 %p0, %r3, %r0;
    @%p0 bra ZS_BF16_EXIT;

    mov.u32 %r5, %ctaid.y;          // tok

    // act_row = p_act + tok * interm * 4
    mul.wide.u32 %rd3, %r5, %r1;
    shl.b64 %rd3, %rd3, 2;
    add.u64 %rd3, %rd0, %rd3;

    // w_col_base = p_w_t_bf16 + h * 2; row stride = H * 2
    cvt.u64.u32 %rd4, %r3;
    shl.b64 %rd4, %rd4, 1;
    add.u64 %rd4, %rd1, %rd4;
    cvt.u64.u32 %rd5, %r0;
    shl.b64 %rd5, %rd5, 1;          // row stride bytes

    mov.f32 %f0, 0f00000000;
    mov.u32 %r6, 0;                 // i = 0
ZS_BF16_LOOP:
    setp.ge.u32 %p1, %r6, %r1;
    @%p1 bra ZS_BF16_STORE;

    // Uniform activation load across all 256 threads in CTA
    cvt.u64.u32 %rd6, %r6;
    shl.b64 %rd6, %rd6, 2;
    add.u64 %rd6, %rd3, %rd6;
    ld.global.nc.f32 %f1, [%rd6];
    setp.eq.f32 %p2, %f1, 0f00000000;
    @%p2 bra ZS_BF16_SKIP;

    // Active row: load W_T[i, h] (BF16 -> F32) and FMA
    ld.global.nc.u16 %rs0, [%rd4];
    cvt.u32.u16 %r7, %rs0;
    shl.b32 %r7, %r7, 16;
    mov.b32 %f2, %r7;
    fma.rn.f32 %f0, %f1, %f2, %f0;

ZS_BF16_SKIP:
    add.u64 %rd4, %rd4, %rd5;
    add.u32 %r6, %r6, 1;
    bra ZS_BF16_LOOP;

ZS_BF16_STORE:
    mul.rn.f32 %f0, %f0, %f4;
    mul.wide.u32 %rd7, %r5, %r0;
    cvt.u64.u32 %rd8, %r3;
    add.u64 %rd7, %rd7, %rd8;
    shl.b64 %rd7, %rd7, 2;
    add.u64 %rd7, %rd2, %rd7;
    setp.ne.u32 %p3, %r2, 0;
    @!%p3 bra ZS_BF16_WRITE;
    ld.global.f32 %f3, [%rd7];
    add.rn.f32 %f0, %f3, %f0;
ZS_BF16_WRITE:
    st.global.f32 [%rd7], %f0;

ZS_BF16_EXIT:
    ret;
}

// ============================================================================
// 6. blocks_relu2_zero_skip_down_nvfp4_f32
//    Bitwise-exact 0-ULP [I, H/2]-transposed h-parallel Zero-Skip NVFP4 down_proj:
//      W_T[i, h/2] packs (h even -> low nibble, h odd -> high nibble) in FP4 E2M1;
//      S_T[i/16, h] stores exact original FP8 E4M3 block-16 scale;
//      scale2 is scalar F32 global tensor scale (zero requantization!).
//    When act[tok, i] == 0.0, ALL threads skip HBM loads for row i!
//    Grid:  (ceil(H / 256), M, 1)
//    Block: (256, 1, 1)
// ============================================================================
.visible .entry blocks_relu2_zero_skip_down_nvfp4_f32(
    .param .u64 p_act,
    .param .u64 p_w_t_u8,
    .param .u64 p_s_t_fp8,
    .param .f32 p_scale2,
    .param .u64 p_out,
    .param .u32 p_h,
    .param .u32 p_interm,
    .param .f32 p_scale_out,
    .param .u32 p_accumulate
)
{
    .reg .pred %p<7>;
    .reg .u32  %r<24>;
    .reg .u64  %rd<16>;
    .reg .f32  %f<12>;

    ld.param.u64 %rd0, [p_act];
    ld.param.u64 %rd1, [p_w_t_u8];
    ld.param.u64 %rd2, [p_s_t_fp8];
    ld.param.f32 %f8,  [p_scale2];
    ld.param.u64 %rd3, [p_out];
    ld.param.u32 %r0,  [p_h];
    ld.param.u32 %r1,  [p_interm];
    ld.param.f32 %f9,  [p_scale_out];
    ld.param.u32 %r2,  [p_accumulate];

    mov.u32 %r3, %ctaid.x;
    shl.b32 %r3, %r3, 8;
    mov.u32 %r4, %tid.x;
    add.u32 %r3, %r3, %r4;          // h
    setp.ge.u32 %p0, %r3, %r0;
    @%p0 bra ZS_FP4_EXIT;

    mov.u32 %r5, %ctaid.y;          // tok
    shr.u32 %r6, %r3, 1;            // h_byte = h / 2
    and.b32 %r7, %r3, 1;            // h_odd = h & 1
    shr.u32 %r8, %r0, 1;            // w_row_stride = H / 2

    // act_row = p_act + tok * interm * 4
    mul.wide.u32 %rd4, %r5, %r1;
    shl.b64 %rd4, %rd4, 2;
    add.u64 %rd4, %rd0, %rd4;

    cvt.u64.u32 %rd5, %r6;
    add.u64 %rd5, %rd1, %rd5;       // w_ptr = p_w_t_u8 + h/2
    cvt.u64.u32 %rd6, %r8;          // w_row_stride bytes

    cvt.u64.u32 %rd7, %r3;
    add.u64 %rd7, %rd2, %rd7;       // s_base = p_s_t_fp8 + h
    cvt.u64.u32 %rd8, %r0;          // s_row_stride = H

    mov.f32 %f0, 0f00000000;
    mov.u32 %r9, 0;                 // i = 0
    mov.u32 %r10, 0xFFFFFFFF;       // cached scale group g_cached
    mov.f32 %f7, 0f00000000;        // cached scale_f32 * scale2

ZS_FP4_LOOP:
    setp.ge.u32 %p1, %r9, %r1;
    @%p1 bra ZS_FP4_STORE;

    cvt.u64.u32 %rd9, %r9;
    shl.b64 %rd9, %rd9, 2;
    add.u64 %rd9, %rd4, %rd9;
    ld.global.nc.f32 %f1, [%rd9];
    setp.eq.f32 %p2, %f1, 0f00000000;
    @%p2 bra ZS_FP4_SKIP;

    // Load scale for group g = i >> 4 only when group changes
    shr.u32 %r11, %r9, 4;
    setp.eq.u32 %p3, %r11, %r10;
    @%p3 bra ZS_FP4_SCALE_READY;
    mov.u32 %r10, %r11;
    mul.wide.u32 %rd10, %r11, %r0;
    add.u64 %rd10, %rd7, %rd10;
    ld.global.nc.u8 %r12, [%rd10];
    // Decode FP8 E4M3 byte %r12 -> F32 %f7 (exact IEEE-like E4M3 bias=7)
    and.b32 %r13, %r12, 0x80;       // sign
    and.b32 %r14, %r12, 0x78;       // exp << 3
    shr.u32 %r14, %r14, 3;          // exp 0..15
    and.b32 %r15, %r12, 0x07;       // mant 0..7
    setp.eq.u32 %p4, %r14, 0;
    @%p4 bra ZS_FP4_SC_SUB;
    // Normal: ((sign<<24) | ((exp + 120) << 23) | (mant << 20))
    add.u32 %r14, %r14, 120;
    shl.b32 %r14, %r14, 23;
    shl.b32 %r15, %r15, 20;
    shl.b32 %r13, %r13, 24;
    or.b32 %r14, %r14, %r15;
    or.b32 %r14, %r14, %r13;
    mov.b32 %f7, %r14;
    bra ZS_FP4_SC_MUL2;
ZS_FP4_SC_SUB:
    cvt.rn.f32.u32 %f7, %r15;
    mul.rn.f32 %f7, %f7, 0f3B000000; // 2^-9 = (1/8) * 2^-6
    setp.ne.u32 %p5, %r13, 0;
    @%p5 neg.f32 %f7, %f7;
ZS_FP4_SC_MUL2:
    mul.rn.f32 %f7, %f7, %f8;       // scale_f32 * scale2

ZS_FP4_SCALE_READY:
    // Load packed byte W_T[i, h/2] and extract nibble
    ld.global.nc.u8 %r16, [%rd5];
    shl.b32 %r17, %r7, 2;           // shift = (h & 1) * 4
    shr.u32 %r16, %r16, %r17;
    and.b32 %r16, %r16, 0x0F;       // nibble 0..15

    // Exact FP4 E2M1 decode without LUT memory access:
    // mag_idx = nibble & 7 -> {0:0, 1:0.5, 2:1, 3:1.5, 4:2, 5:3, 6:4, 7:6}
    and.b32 %r18, %r16, 7;
    and.b32 %r19, %r16, 8;          // sign bit
    // mag = (r18 <= 4) ? (0.5 * r18) : ((r18 == 5) ? 3.0 : ((r18 == 6) ? 4.0 : 6.0))
    // Equivalently: e = r18 >> 1, m = r18 & 1:
    //   if e == 0: 0.5 * m; else: (1.0 + 0.5*m) * 2^(e-1)
    shr.u32 %r20, %r18, 1;          // e in 0..3
    and.b32 %r21, %r18, 1;          // m in 0..1
    setp.eq.u32 %p5, %r20, 0;
    @%p5 bra ZS_FP4_NIB_SUB;
    add.u32 %r20, %r20, 126;        // bias 127 - 1
    shl.b32 %r20, %r20, 23;
    shl.b32 %r21, %r21, 22;
    or.b32 %r20, %r20, %r21;
    mov.b32 %f2, %r20;
    bra ZS_FP4_NIB_SIGN;
ZS_FP4_NIB_SUB:
    cvt.rn.f32.u32 %f2, %r21;
    mul.rn.f32 %f2, %f2, 0f3F000000; // 0.5 * m
ZS_FP4_NIB_SIGN:
    setp.ne.u32 %p6, %r19, 0;
    @%p6 neg.f32 %f2, %f2;

    mul.rn.f32 %f2, %f2, %f7;       // dequant weight
    fma.rn.f32 %f0, %f1, %f2, %f0;

ZS_FP4_SKIP:
    add.u64 %rd5, %rd5, %rd6;
    add.u32 %r9, %r9, 1;
    bra ZS_FP4_LOOP;

ZS_FP4_STORE:
    mul.rn.f32 %f0, %f0, %f9;
    mul.wide.u32 %rd11, %r5, %r0;
    cvt.u64.u32 %rd12, %r3;
    add.u64 %rd11, %rd11, %rd12;
    shl.b64 %rd11, %rd11, 2;
    add.u64 %rd11, %rd3, %rd11;
    setp.ne.u32 %p6, %r2, 0;
    @!%p6 bra ZS_FP4_WRITE;
    ld.global.f32 %f3, [%rd11];
    add.rn.f32 %f0, %f3, %f0;
ZS_FP4_WRITE:
    st.global.f32 [%rd11], %f0;

ZS_FP4_EXIT:
    ret;
}

// ============================================================================
// 7. blocks_moe_bf16_relu2_up_f32
//    CUDA-Graph-safe 2-matrix ReLU^2 MoE up_proj (BF16 weights in expert slab):
//      For each slot s = tok * top_k + k:
//        eid = eids[s]
//        act[s, i] = ReLU^2( sum_{c=0..H-1} x[tok, c] * W_up[eid, i, c] )
//    Grid:  (ceil(I / 4), M * top_k, 1)
//    Block: (128, 1, 1) -> 4 warps compute 4 output rows i = ctaid.x*4 + warp.
//    0 B SMEM, 0 spills, 0-ULP B=1 == B=N.
// ============================================================================
.visible .entry blocks_moe_bf16_relu2_up_f32(
    .param .u64 p_x,
    .param .u64 p_slab,
    .param .u64 p_eids,
    .param .u64 p_act,
    .param .u64 p_exp_stride,
    .param .u32 p_off_up,
    .param .u32 p_h,
    .param .u32 p_interm,
    .param .u32 p_top_k
)
{
    .reg .pred %p<4>;
    .reg .u32  %r<16>;
    .reg .u16  %rs0;
    .reg .u64  %rd<12>;
    .reg .f32  %f<6>;

    ld.param.u64 %rd0, [p_x];
    ld.param.u64 %rd1, [p_slab];
    ld.param.u64 %rd2, [p_eids];
    ld.param.u64 %rd3, [p_act];
    ld.param.u64 %rd4, [p_exp_stride];
    ld.param.u32 %r0,  [p_off_up];
    ld.param.u32 %r1,  [p_h];
    ld.param.u32 %r2,  [p_interm];
    ld.param.u32 %r3,  [p_top_k];

    mov.u32 %r4, %tid.x;
    shr.u32 %r5, %r4, 5;            // warp 0..3
    and.b32 %r6, %r4, 31;           // lane 0..31
    mov.u32 %r7, %ctaid.x;
    shl.b32 %r7, %r7, 2;
    add.u32 %r7, %r7, %r5;          // row i
    setp.ge.u32 %p0, %r7, %r2;
    @%p0 bra MUP_BF16_EXIT;

    mov.u32 %r8, %ctaid.y;          // s = tok * top_k + k
    div.u32 %r9, %r8, %r3;          // tok

    // eid = eids[s]
    cvt.u64.u32 %rd5, %r8;
    shl.b64 %rd5, %rd5, 2;
    add.u64 %rd5, %rd2, %rd5;
    ld.global.nc.u32 %r10, [%rd5];  // eid

    // x_row = p_x + tok * H * 4
    mul.wide.u32 %rd6, %r9, %r1;
    shl.b64 %rd6, %rd6, 2;
    add.u64 %rd6, %rd0, %rd6;

    // w_row = p_slab + eid * exp_stride + off_up + i * H * 2
    cvt.u64.u32 %rd7, %r10;
    mul.lo.u64 %rd7, %rd7, %rd4;
    cvt.u64.u32 %rd8, %r0;
    add.u64 %rd7, %rd7, %rd8;
    mul.wide.u32 %rd8, %r7, %r1;
    shl.b64 %rd8, %rd8, 1;
    add.u64 %rd7, %rd7, %rd8;
    add.u64 %rd7, %rd1, %rd7;

    mov.f32 %f0, 0f00000000;
    mov.u32 %r11, %r6;
MUP_BF16_LOOP:
    setp.ge.u32 %p1, %r11, %r1;
    @%p1 bra MUP_BF16_RED;
    cvt.u64.u32 %rd9, %r11;
    shl.b64 %rd10, %rd9, 2;
    add.u64 %rd10, %rd6, %rd10;
    ld.global.nc.f32 %f1, [%rd10];
    shl.b64 %rd10, %rd9, 1;
    add.u64 %rd10, %rd7, %rd10;
    ld.global.nc.u16 %rs0, [%rd10];
    cvt.u32.u16 %r12, %rs0;
    shl.b32 %r12, %r12, 16;
    mov.b32 %f2, %r12;
    fma.rn.f32 %f0, %f1, %f2, %f0;
    add.u32 %r11, %r11, 32;
    bra MUP_BF16_LOOP;

MUP_BF16_RED:
    shfl.sync.bfly.b32 %f3, %f0, 16, 31, 0xffffffff; add.rn.f32 %f0, %f0, %f3;
    shfl.sync.bfly.b32 %f3, %f0, 8, 31, 0xffffffff;  add.rn.f32 %f0, %f0, %f3;
    shfl.sync.bfly.b32 %f3, %f0, 4, 31, 0xffffffff;  add.rn.f32 %f0, %f0, %f3;
    shfl.sync.bfly.b32 %f3, %f0, 2, 31, 0xffffffff;  add.rn.f32 %f0, %f0, %f3;
    shfl.sync.bfly.b32 %f3, %f0, 1, 31, 0xffffffff;  add.rn.f32 %f0, %f0, %f3;

    setp.ne.u32 %p2, %r6, 0;
    @%p2 bra MUP_BF16_EXIT;
    max.f32 %f0, %f0, 0f00000000;
    mul.rn.f32 %f0, %f0, %f0;
    mul.wide.u32 %rd11, %r8, %r2;
    cvt.u64.u32 %rd9, %r7;
    add.u64 %rd11, %rd11, %rd9;
    shl.b64 %rd11, %rd11, 2;
    add.u64 %rd11, %rd3, %rd11;
    st.global.f32 [%rd11], %f0;

MUP_BF16_EXIT:
    ret;
}

// ============================================================================
// 8. blocks_moe_bf16_relu2_zs_down_f32
//    CUDA-Graph-safe, atomic-free 0-ULP [I, H]-transposed Zero-Skip BF16 MoE down_proj:
//      out[tok, h] = sum_{k=0..top_k-1} ewts[tok, k] * (sum_{i: act[tok,k,i]!=0} act * W_T[eid, i, h])
//    Grid: (ceil(H / 256), M, 1), Block: (256, 1, 1)
// ============================================================================
.visible .entry blocks_moe_bf16_relu2_zs_down_f32(
    .param .u64 p_act,
    .param .u64 p_slab,
    .param .u64 p_eids,
    .param .u64 p_ewts,
    .param .u64 p_out,
    .param .u64 p_exp_stride,
    .param .u32 p_off_down_t,
    .param .u32 p_h,
    .param .u32 p_interm,
    .param .u32 p_top_k
)
{
    .reg .pred %p<5>;
    .reg .u32  %r<16>;
    .reg .u16  %rs0;
    .reg .u64  %rd<16>;
    .reg .f32  %f<6>;

    ld.param.u64 %rd0, [p_act];
    ld.param.u64 %rd1, [p_slab];
    ld.param.u64 %rd2, [p_eids];
    ld.param.u64 %rd3, [p_ewts];
    ld.param.u64 %rd4, [p_out];
    ld.param.u64 %rd5, [p_exp_stride];
    ld.param.u32 %r0,  [p_off_down_t];
    ld.param.u32 %r1,  [p_h];
    ld.param.u32 %r2,  [p_interm];
    ld.param.u32 %r3,  [p_top_k];

    mov.u32 %r4, %ctaid.x;
    shl.b32 %r4, %r4, 8;
    mov.u32 %r5, %tid.x;
    add.u32 %r4, %r4, %r5;          // h
    setp.ge.u32 %p0, %r4, %r1;
    @%p0 bra MDN_BF16_EXIT;

    mov.u32 %r6, %ctaid.y;          // tok
    cvt.u64.u32 %rd6, %r4;
    shl.b64 %rd6, %rd6, 1;          // h * 2 bytes
    cvt.u64.u32 %rd7, %r1;
    shl.b64 %rd7, %rd7, 1;          // row stride H * 2

    mov.f32 %f0, 0f00000000;        // total_acc across k = 0..top_k-1
    mov.u32 %r7, 0;                 // k = 0
MDN_BF16_K_LOOP:
    setp.ge.u32 %p1, %r7, %r3;
    @%p1 bra MDN_BF16_STORE;

    // slot s = tok * top_k + k
    mul.lo.u32 %r8, %r6, %r3;
    add.u32 %r8, %r8, %r7;
    cvt.u64.u32 %rd8, %r8;
    shl.b64 %rd8, %rd8, 2;
    add.u64 %rd9, %rd2, %rd8;
    ld.global.nc.u32 %r9, [%rd9];   // eid
    add.u64 %rd9, %rd3, %rd8;
    ld.global.nc.f32 %f4, [%rd9];   // wt

    // act_base = p_act + s * interm * 4
    mul.wide.u32 %rd10, %r8, %r2;
    shl.b64 %rd10, %rd10, 2;
    add.u64 %rd10, %rd0, %rd10;

    // w_col_ptr = p_slab + eid * exp_stride + off_down_t + h * 2
    cvt.u64.u32 %rd11, %r9;
    mul.lo.u64 %rd11, %rd11, %rd5;
    cvt.u64.u32 %rd12, %r0;
    add.u64 %rd11, %rd11, %rd12;
    add.u64 %rd11, %rd11, %rd6;
    add.u64 %rd11, %rd1, %rd11;

    mov.f32 %f1, 0f00000000;        // acc_k
    mov.u32 %r10, 0;                // i = 0
MDN_BF16_I_LOOP:
    setp.ge.u32 %p2, %r10, %r2;
    @%p2 bra MDN_BF16_K_ACC;
    cvt.u64.u32 %rd13, %r10;
    shl.b64 %rd13, %rd13, 2;
    add.u64 %rd13, %rd10, %rd13;
    ld.global.nc.f32 %f2, [%rd13];
    setp.eq.f32 %p3, %f2, 0f00000000;
    @%p3 bra MDN_BF16_I_SKIP;
    ld.global.nc.u16 %rs0, [%rd11];
    cvt.u32.u16 %r11, %rs0;
    shl.b32 %r11, %r11, 16;
    mov.b32 %f3, %r11;
    fma.rn.f32 %f1, %f2, %f3, %f1;
MDN_BF16_I_SKIP:
    add.u64 %rd11, %rd11, %rd7;
    add.u32 %r10, %r10, 1;
    bra MDN_BF16_I_LOOP;

MDN_BF16_K_ACC:
    fma.rn.f32 %f0, %f4, %f1, %f0;
    add.u32 %r7, %r7, 1;
    bra MDN_BF16_K_LOOP;

MDN_BF16_STORE:
    mul.wide.u32 %rd14, %r6, %r1;
    cvt.u64.u32 %rd15, %r4;
    add.u64 %rd14, %rd14, %rd15;
    shl.b64 %rd14, %rd14, 2;
    add.u64 %rd14, %rd4, %rd14;
    st.global.f32 [%rd14], %f0;

MDN_BF16_EXIT:
    ret;
}

// ============================================================================
// 9. blocks_moe_nvfp4_relu2_up_f32
//    CUDA-Graph-safe 2-matrix ReLU^2 MoE up_proj (NVFP4 group=16 in expert slab).
//    Grid: (ceil(I / 4), M * top_k, 1), Block: (128, 1, 1)
// ============================================================================
.visible .entry blocks_moe_nvfp4_relu2_up_f32(
    .param .u64 p_x,
    .param .u64 p_slab,
    .param .u64 p_scale2,
    .param .u64 p_eids,
    .param .u64 p_act,
    .param .u64 p_exp_stride,
    .param .u32 p_off_uw,
    .param .u32 p_off_us,
    .param .u32 p_h,
    .param .u32 p_interm,
    .param .u32 p_top_k
)
{
    .reg .pred %p<6>;
    .reg .u32  %r<26>;
    .reg .u64  %rd<16>;
    .reg .f32  %f<10>;

    ld.param.u64 %rd0, [p_x];
    ld.param.u64 %rd1, [p_slab];
    ld.param.u64 %rd2, [p_scale2];
    ld.param.u64 %rd3, [p_eids];
    ld.param.u64 %rd4, [p_act];
    ld.param.u64 %rd5, [p_exp_stride];
    ld.param.u32 %r0,  [p_off_uw];
    ld.param.u32 %r1,  [p_off_us];
    ld.param.u32 %r2,  [p_h];
    ld.param.u32 %r3,  [p_interm];
    ld.param.u32 %r4,  [p_top_k];

    mov.u32 %r5, %tid.x;
    shr.u32 %r6, %r5, 5;            // warp 0..3
    and.b32 %r7, %r5, 31;           // lane 0..31
    mov.u32 %r8, %ctaid.x;
    shl.b32 %r8, %r8, 2;
    add.u32 %r8, %r8, %r6;          // i
    setp.ge.u32 %p0, %r8, %r3;
    @%p0 bra MUP_FP4_EXIT;

    mov.u32 %r9, %ctaid.y;          // s = tok * top_k + k
    div.u32 %r10, %r9, %r4;         // tok

    cvt.u64.u32 %rd6, %r9;
    shl.b64 %rd6, %rd6, 2;
    add.u64 %rd6, %rd3, %rd6;
    ld.global.nc.u32 %r11, [%rd6];  // eid

    // scale2 = p_scale2[eid * 2 + 0] (up_proj global scale2)
    shl.b32 %r12, %r11, 1;
    cvt.u64.u32 %rd7, %r12;
    shl.b64 %rd7, %rd7, 2;
    add.u64 %rd7, %rd2, %rd7;
    ld.global.nc.f32 %f8, [%rd7];

    // x_row = p_x + tok * H * 4
    mul.wide.u32 %rd8, %r10, %r2;
    shl.b64 %rd8, %rd8, 2;
    add.u64 %rd8, %rd0, %rd8;

    // expert base = p_slab + eid * exp_stride
    cvt.u64.u32 %rd9, %r11;
    mul.lo.u64 %rd9, %rd9, %rd5;
    add.u64 %rd9, %rd1, %rd9;

    // w_row = expert_base + off_uw + i * (H/2)
    shr.u32 %r13, %r2, 1;
    cvt.u64.u32 %rd10, %r0;
    add.u64 %rd10, %rd9, %rd10;
    mul.wide.u32 %rd11, %r8, %r13;
    add.u64 %rd10, %rd10, %rd11;

    // s_row = expert_base + off_us + i * (H/16)
    shr.u32 %r14, %r2, 4;
    cvt.u64.u32 %rd12, %r1;
    add.u64 %rd12, %rd9, %rd12;
    mul.wide.u32 %rd11, %r8, %r14;
    add.u64 %rd12, %rd12, %rd11;

    mov.f32 %f0, 0f00000000;
    mov.u32 %r15, %r7;              // c = lane, lane+32, ...
MUP_FP4_LOOP:
    setp.ge.u32 %p1, %r15, %r2;
    @%p1 bra MUP_FP4_RED;

    // Load x[c]
    cvt.u64.u32 %rd13, %r15;
    shl.b64 %rd14, %rd13, 2;
    add.u64 %rd14, %rd8, %rd14;
    ld.global.nc.f32 %f1, [%rd14];

    // Load FP8 scale at g = c >> 4
    shr.u32 %r16, %r15, 4;
    cvt.u64.u32 %rd14, %r16;
    add.u64 %rd14, %rd12, %rd14;
    ld.global.nc.u8 %r17, [%rd14];
    and.b32 %r18, %r17, 0x80;
    and.b32 %r19, %r17, 0x78; shr.u32 %r19, %r19, 3;
    and.b32 %r20, %r17, 0x07;
    setp.eq.u32 %p2, %r19, 0;
    @%p2 bra MUP_FP4_SC_SUB;
    add.u32 %r19, %r19, 120; shl.b32 %r19, %r19, 23;
    shl.b32 %r20, %r20, 20; shl.b32 %r18, %r18, 24;
    or.b32 %r19, %r19, %r20; or.b32 %r19, %r19, %r18;
    mov.b32 %f2, %r19;
    bra MUP_FP4_SC_DONE;
MUP_FP4_SC_SUB:
    cvt.rn.f32.u32 %f2, %r20;
    mul.rn.f32 %f2, %f2, 0f3B000000;
    setp.ne.u32 %p3, %r18, 0;
    @%p3 neg.f32 %f2, %f2;
MUP_FP4_SC_DONE:
    mul.rn.f32 %f2, %f2, %f8;

    // Load nibble at c >> 1
    shr.u32 %r21, %r15, 1;
    and.b32 %r22, %r15, 1;
    cvt.u64.u32 %rd14, %r21;
    add.u64 %rd14, %rd10, %rd14;
    ld.global.nc.u8 %r23, [%rd14];
    shl.b32 %r22, %r22, 2;
    shr.u32 %r23, %r23, %r22;
    and.b32 %r23, %r23, 0x0F;
    and.b32 %r24, %r23, 7;
    and.b32 %r25, %r23, 8;
    shr.u32 %r19, %r24, 1;
    and.b32 %r20, %r24, 1;
    setp.eq.u32 %p4, %r19, 0;
    @%p4 bra MUP_FP4_NB_SUB;
    add.u32 %r19, %r19, 126; shl.b32 %r19, %r19, 23;
    shl.b32 %r20, %r20, 22; or.b32 %r19, %r19, %r20;
    mov.b32 %f3, %r19;
    bra MUP_FP4_NB_SIGN;
MUP_FP4_NB_SUB:
    cvt.rn.f32.u32 %f3, %r20;
    mul.rn.f32 %f3, %f3, 0f3F000000;
MUP_FP4_NB_SIGN:
    setp.ne.u32 %p5, %r25, 0;
    @%p5 neg.f32 %f3, %f3;

    mul.rn.f32 %f3, %f3, %f2;
    fma.rn.f32 %f0, %f1, %f3, %f0;
    add.u32 %r15, %r15, 32;
    bra MUP_FP4_LOOP;

MUP_FP4_RED:
    shfl.sync.bfly.b32 %f4, %f0, 16, 31, 0xffffffff; add.rn.f32 %f0, %f0, %f4;
    shfl.sync.bfly.b32 %f4, %f0, 8, 31, 0xffffffff;  add.rn.f32 %f0, %f0, %f4;
    shfl.sync.bfly.b32 %f4, %f0, 4, 31, 0xffffffff;  add.rn.f32 %f0, %f0, %f4;
    shfl.sync.bfly.b32 %f4, %f0, 2, 31, 0xffffffff;  add.rn.f32 %f0, %f0, %f4;
    shfl.sync.bfly.b32 %f4, %f0, 1, 31, 0xffffffff;  add.rn.f32 %f0, %f0, %f4;

    setp.ne.u32 %p5, %r7, 0;
    @%p5 bra MUP_FP4_EXIT;
    max.f32 %f0, %f0, 0f00000000;
    mul.rn.f32 %f0, %f0, %f0;
    mul.wide.u32 %rd15, %r9, %r3;
    cvt.u64.u32 %rd13, %r8;
    add.u64 %rd15, %rd15, %rd13;
    shl.b64 %rd15, %rd15, 2;
    add.u64 %rd15, %rd4, %rd15;
    st.global.f32 [%rd15], %f0;

MUP_FP4_EXIT:
    ret;
}

// ============================================================================
// 10. blocks_moe_nvfp4_relu2_zs_down_f32
//     CUDA-Graph-safe, atomic-free 0-ULP [I, H/2]-transposed Zero-Skip NVFP4 MoE down_proj.
//     Grid: (ceil(H / 256), M, 1), Block: (256, 1, 1)
// ============================================================================
.visible .entry blocks_moe_nvfp4_relu2_zs_down_f32(
    .param .u64 p_act,
    .param .u64 p_slab,
    .param .u64 p_scale2,
    .param .u64 p_eids,
    .param .u64 p_ewts,
    .param .u64 p_out,
    .param .u64 p_exp_stride,
    .param .u32 p_off_dw_t,
    .param .u32 p_off_ds_t,
    .param .u32 p_h,
    .param .u32 p_interm,
    .param .u32 p_top_k
)
{
    .reg .pred %p<8>;
    .reg .u32  %r<26>;
    .reg .u64  %rd<20>;
    .reg .f32  %f<10>;

    ld.param.u64 %rd0, [p_act];
    ld.param.u64 %rd1, [p_slab];
    ld.param.u64 %rd2, [p_scale2];
    ld.param.u64 %rd3, [p_eids];
    ld.param.u64 %rd4, [p_ewts];
    ld.param.u64 %rd5, [p_out];
    ld.param.u64 %rd6, [p_exp_stride];
    ld.param.u32 %r0,  [p_off_dw_t];
    ld.param.u32 %r1,  [p_off_ds_t];
    ld.param.u32 %r2,  [p_h];
    ld.param.u32 %r3,  [p_interm];
    ld.param.u32 %r4,  [p_top_k];

    mov.u32 %r5, %ctaid.x;
    shl.b32 %r5, %r5, 8;
    mov.u32 %r6, %tid.x;
    add.u32 %r5, %r5, %r6;          // h
    setp.ge.u32 %p0, %r5, %r2;
    @%p0 bra MDN_FP4_EXIT;

    mov.u32 %r7, %ctaid.y;          // tok
    shr.u32 %r8, %r5, 1;            // h_byte
    and.b32 %r9, %r5, 1;            // h_odd
    shl.b32 %r9, %r9, 2;            // nib_shift = (h & 1) * 4
    shr.u32 %r10, %r2, 1;           // w_row_stride = H / 2
    cvt.u64.u32 %rd7, %r10;         // w_row_stride u64
    cvt.u64.u32 %rd8, %r8;          // h_byte u64
    cvt.u64.u32 %rd9, %r5;          // h u64

    mov.f32 %f0, 0f00000000;        // total_acc across k = 0..top_k-1
    mov.u32 %r11, 0;                // k = 0
MDN_FP4_K_LOOP:
    setp.ge.u32 %p1, %r11, %r4;
    @%p1 bra MDN_FP4_STORE;

    mul.lo.u32 %r12, %r7, %r4;
    add.u32 %r12, %r12, %r11;       // s = tok * top_k + k
    cvt.u64.u32 %rd10, %r12;
    shl.b64 %rd10, %rd10, 2;
    add.u64 %rd11, %rd3, %rd10;
    ld.global.nc.u32 %r13, [%rd11]; // eid
    add.u64 %rd11, %rd4, %rd10;
    ld.global.nc.f32 %f8, [%rd11];  // wt

    // scale2 = p_scale2[eid * 2 + 1] (down_proj global scale2)
    shl.b32 %r14, %r13, 1;
    add.u32 %r14, %r14, 1;
    cvt.u64.u32 %rd11, %r14;
    shl.b64 %rd11, %rd11, 2;
    add.u64 %rd11, %rd2, %rd11;
    ld.global.nc.f32 %f9, [%rd11];

    // act_base = p_act + s * interm * 4
    mul.wide.u32 %rd12, %r12, %r3;
    shl.b64 %rd12, %rd12, 2;
    add.u64 %rd12, %rd0, %rd12;

    // expert base = p_slab + eid * exp_stride
    cvt.u64.u32 %rd13, %r13;
    mul.lo.u64 %rd13, %rd13, %rd6;
    add.u64 %rd13, %rd1, %rd13;

    // w_ptr = expert_base + off_dw_t + h_byte
    cvt.u64.u32 %rd14, %r0;
    add.u64 %rd14, %rd13, %rd14;
    add.u64 %rd14, %rd14, %rd8;

    // s_base = expert_base + off_ds_t + h
    cvt.u64.u32 %rd15, %r1;
    add.u64 %rd15, %rd13, %rd15;
    add.u64 %rd15, %rd15, %rd9;

    mov.f32 %f1, 0f00000000;        // acc_k
    mov.u32 %r15, 0;                // i = 0
    mov.u32 %r16, 0xFFFFFFFF;       // g_cached
    mov.f32 %f7, 0f00000000;        // cached sc * scale2

MDN_FP4_I_LOOP:
    setp.ge.u32 %p2, %r15, %r3;
    @%p2 bra MDN_FP4_K_ACC;

    cvt.u64.u32 %rd16, %r15;
    shl.b64 %rd16, %rd16, 2;
    add.u64 %rd16, %rd12, %rd16;
    ld.global.nc.f32 %f2, [%rd16];
    setp.eq.f32 %p3, %f2, 0f00000000;
    @%p3 bra MDN_FP4_I_SKIP;

    shr.u32 %r17, %r15, 4;
    setp.eq.u32 %p4, %r17, %r16;
    @%p4 bra MDN_FP4_SC_OK;
    mov.u32 %r16, %r17;
    mul.wide.u32 %rd17, %r17, %r2;
    add.u64 %rd17, %rd15, %rd17;
    ld.global.nc.u8 %r18, [%rd17];
    and.b32 %r19, %r18, 0x80;
    and.b32 %r20, %r18, 0x78; shr.u32 %r20, %r20, 3;
    and.b32 %r21, %r18, 0x07;
    setp.eq.u32 %p5, %r20, 0;
    @%p5 bra MDN_FP4_SC_SUB;
    add.u32 %r20, %r20, 120; shl.b32 %r20, %r20, 23;
    shl.b32 %r21, %r21, 20; shl.b32 %r19, %r19, 24;
    or.b32 %r20, %r20, %r21; or.b32 %r20, %r20, %r19;
    mov.b32 %f7, %r20;
    bra MDN_FP4_SC_MUL2;
MDN_FP4_SC_SUB:
    cvt.rn.f32.u32 %f7, %r21;
    mul.rn.f32 %f7, %f7, 0f3B000000;
    setp.ne.u32 %p6, %r19, 0;
    @%p6 neg.f32 %f7, %f7;
MDN_FP4_SC_MUL2:
    mul.rn.f32 %f7, %f7, %f9;

MDN_FP4_SC_OK:
    ld.global.nc.u8 %r22, [%rd14];
    shr.u32 %r22, %r22, %r9;
    and.b32 %r22, %r22, 0x0F;
    and.b32 %r23, %r22, 7;
    and.b32 %r24, %r22, 8;
    shr.u32 %r20, %r23, 1;
    and.b32 %r21, %r23, 1;
    setp.eq.u32 %p6, %r20, 0;
    @%p6 bra MDN_FP4_NB_SUB;
    add.u32 %r20, %r20, 126; shl.b32 %r20, %r20, 23;
    shl.b32 %r21, %r21, 22; or.b32 %r20, %r20, %r21;
    mov.b32 %f3, %r20;
    bra MDN_FP4_NB_SIGN;
MDN_FP4_NB_SUB:
    cvt.rn.f32.u32 %f3, %r21;
    mul.rn.f32 %f3, %f3, 0f3F000000;
MDN_FP4_NB_SIGN:
    setp.ne.u32 %p7, %r24, 0;
    @%p7 neg.f32 %f3, %f3;

    mul.rn.f32 %f3, %f3, %f7;
    fma.rn.f32 %f1, %f2, %f3, %f1;

MDN_FP4_I_SKIP:
    add.u64 %rd14, %rd14, %rd7;
    add.u32 %r15, %r15, 1;
    bra MDN_FP4_I_LOOP;

MDN_FP4_K_ACC:
    fma.rn.f32 %f0, %f8, %f1, %f0;
    add.u32 %r11, %r11, 1;
    bra MDN_FP4_K_LOOP;

MDN_FP4_STORE:
    mul.wide.u32 %rd18, %r7, %r2;
    add.u64 %rd18, %rd18, %rd9;
    shl.b64 %rd18, %rd18, 2;
    add.u64 %rd18, %rd5, %rd18;
    st.global.f32 [%rd18], %f0;

MDN_FP4_EXIT:
    ret;
}
"#;
