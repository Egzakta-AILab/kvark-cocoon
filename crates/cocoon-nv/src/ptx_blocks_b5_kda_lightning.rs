//! BlockEngine B5 Portable `sm_80+` PTX Kernels — Kimi Delta Attention (KDA),
//! MiniMax Lightning Attention, Sigmoid Output Gating & PostNorm Scaled Residuals.
//!
//! Strictly ASCII PTX 8.0 (`sm_80`), zero `bare_f32`, zero dynamic SMEM,
//! 100% CTA-uniform execution, zero register spills, CUDA-Graph safe,
//! `0-ULP` prefill == step-by-step decode & `0-ULP` `B=1 == B=N`.
//! Formally verified in `proofs/block_engine_b5_kda_lightning_safety.lean`.

pub fn source_lf_bytes() -> Vec<u8> {
    PTX_BLOCKS_B5_KDA_LIGHTNING
        .as_bytes()
        .iter()
        .copied()
        .filter(|&b| b != b'\r')
        .collect()
}

pub const PTX_BLOCKS_B5_KDA_LIGHTNING: &str = r#"
.version 8.0
.target sm_80
.address_size 64

// ============================================================================
// 1. blocks_kda_step_f32
//    Kimi Delta Attention (KDA): exact channel-wise decay Delta Rule matching
//    `fla/ops/kda/{naive,gate}.py` & `moonshotai/Kimi-Linear` / `Kimi-K3`:
//      - L2-norm q and k per head (eps=1e-6), scale q by dk^-0.5
//      - If p_gate_lb < 0.0: g_k = p_gate_lb * sigmoid(exp(A_log[h]) * (g_raw + dt_bias))
//        Else:               g_k = -exp(A_log[h]) * softplus(g_raw + dt_bias)
//      - S[k, v] = S[k, v] * exp(g_k[k])
//      - pred_v  = sum_k k[k] * S[k, v]
//      - delta   = sigmoid(b_raw[h]) * (v[v] - pred_v)
//      - S[k, v] = S[k, v] + k[k] * delta
//      - o[v]    = sum_k q[k] * S[k, v]
//    Grid:  (H, is_batched ? M : 1, 1)
//    Block: (128, 1, 1) -> 4 warps, each warp owns v = warp, warp+4, ... < dv;
//           32 lanes own k = lane + r*32 (r=0..3, dk <= 128). 0 B SMEM.
// ============================================================================
.visible .entry blocks_kda_step_f32(
    .param .u64 p_q,
    .param .u64 p_k,
    .param .u64 p_v,
    .param .u64 p_g,
    .param .u64 p_beta,
    .param .u64 p_a_log,
    .param .u64 p_dt_bias,
    .param .u64 p_states,
    .param .u64 p_out,
    .param .u64 p_slot_ids,
    .param .u32 p_m,
    .param .u32 p_h,
    .param .u32 p_dk,
    .param .u32 p_dv,
    .param .u64 p_slot_stride_bytes,
    .param .f32 p_gate_lb,
    .param .u32 p_is_batched
)
{
    .reg .pred %p<12>;
    .reg .u32  %r<24>;
    .reg .u64  %rd<28>;
    .reg .f32  %f<48>;

    ld.param.u64 %rd0,  [p_q];
    ld.param.u64 %rd1,  [p_k];
    ld.param.u64 %rd2,  [p_v];
    ld.param.u64 %rd3,  [p_g];
    ld.param.u64 %rd4,  [p_beta];
    ld.param.u64 %rd5,  [p_a_log];
    ld.param.u64 %rd6,  [p_dt_bias];
    ld.param.u64 %rd7,  [p_states];
    ld.param.u64 %rd8,  [p_out];
    ld.param.u64 %rd9,  [p_slot_ids];
    ld.param.u32 %r0,   [p_m];
    ld.param.u32 %r1,   [p_h];
    ld.param.u32 %r2,   [p_dk];
    ld.param.u32 %r3,   [p_dv];
    ld.param.u64 %rd10, [p_slot_stride_bytes];
    ld.param.f32 %f40,  [p_gate_lb];
    ld.param.u32 %r4,   [p_is_batched];

    mov.u32 %r5, %ctaid.x;          // head
    mov.u32 %r6, %ctaid.y;          // batch idx (0 if prefill)
    mov.u32 %r7, %tid.x;
    shr.u32 %r8, %r7, 5;            // warp 0..3
    and.b32 %r9, %r7, 31;           // lane 0..31

    // slot = slot_ids[by]
    cvt.u64.u32 %rd11, %r6;
    shl.b64 %rd11, %rd11, 2;
    add.u64 %rd11, %rd9, %rd11;
    ld.global.nc.u32 %r10, [%rd11]; // slot

    // S_head = p_states + slot * slot_stride + head * dk * dv * 4
    cvt.u64.u32 %rd12, %r10;
    mul.lo.u64 %rd12, %rd12, %rd10;
    mul.lo.u32 %r11, %r2, %r3;      // dk * dv
    mul.wide.u32 %rd13, %r5, %r11;
    shl.b64 %rd13, %rd13, 2;
    add.u64 %rd14, %rd7, %rd12;
    add.u64 %rd14, %rd14, %rd13;    // S_head base

    // a_exp = exp(A_log[head])
    cvt.u64.u32 %rd15, %r5;
    shl.b64 %rd15, %rd15, 2;
    add.u64 %rd15, %rd5, %rd15;
    ld.global.nc.f32 %f41, [%rd15];
    mul.rn.f32 %f41, %f41, 0f3FB8AA3B; // * LOG2E
    ex2.approx.ftz.f32 %f41, %f41;     // a_exp

    // q_scale = rsqrt(dk)
    cvt.rn.f32.u32 %f42, %r2;
    rsqrt.approx.ftz.f32 %f42, %f42;

    // k0..k3 indices and predicates
    mov.u32 %r12, %r9;
    add.u32 %r13, %r9, 32;
    add.u32 %r14, %r9, 64;
    add.u32 %r15, %r9, 96;
    setp.lt.u32 %p0, %r12, %r2;
    setp.lt.u32 %p1, %r13, %r2;
    setp.lt.u32 %p2, %r14, %r2;
    setp.lt.u32 %p3, %r15, %r2;
    setp.lt.f32 %p5, %f40, 0.0;        // use_lower_bound
    setp.ne.u64 %p6, %rd6, 0;          // has_dt_bias

    // Load dt_bias[head * dk + k_r] once -> %f36..%f39
    mov.f32 %f36, 0.0;
    mov.f32 %f37, 0.0;
    mov.f32 %f38, 0.0;
    mov.f32 %f39, 0.0;
    @!%p6 bra L_KDA_BIAS_DONE;
    mul.wide.u32 %rd16, %r5, %r2;
    shl.b64 %rd16, %rd16, 2;
    add.u64 %rd16, %rd6, %rd16;
    @%p0 cvt.u64.u32 %rd17, %r12; @%p0 shl.b64 %rd17, %rd17, 2; @%p0 add.u64 %rd17, %rd16, %rd17; @%p0 ld.global.nc.f32 %f36, [%rd17];
    @%p1 cvt.u64.u32 %rd17, %r13; @%p1 shl.b64 %rd17, %rd17, 2; @%p1 add.u64 %rd17, %rd16, %rd17; @%p1 ld.global.nc.f32 %f37, [%rd17];
    @%p2 cvt.u64.u32 %rd17, %r14; @%p2 shl.b64 %rd17, %rd17, 2; @%p2 add.u64 %rd17, %rd16, %rd17; @%p2 ld.global.nc.f32 %f38, [%rd17];
    @%p3 cvt.u64.u32 %rd17, %r15; @%p3 shl.b64 %rd17, %rd17, 2; @%p3 add.u64 %rd17, %rd16, %rd17; @%p3 ld.global.nc.f32 %f39, [%rd17];
L_KDA_BIAS_DONE:

    // Token range [t_start, t_end)
    setp.ne.u32 %p7, %r4, 0;
    selp.u32 %r16, %r6, 0, %p7;        // t_start
    add.u32 %r17, %r6, 1;
    selp.u32 %r17, %r17, %r0, %p7;     // t_end

    // Outer loop over v = warp; v < dv; v += 4
    mov.u32 %r18, %r8;
L_KDA_V_LOOP:
    setp.ge.u32 %p8, %r18, %r3;
    @%p8 bra L_KDA_EXIT;

    // Load s0..s3 from S_head[k_r * dv + v]
    mov.f32 %f0, 0.0;
    mov.f32 %f1, 0.0;
    mov.f32 %f2, 0.0;
    mov.f32 %f3, 0.0;
    @%p0 mad.lo.u32 %r19, %r12, %r3, %r18; @%p0 cvt.u64.u32 %rd18, %r19; @%p0 shl.b64 %rd18, %rd18, 2; @%p0 add.u64 %rd18, %rd14, %rd18; @%p0 ld.global.f32 %f0, [%rd18];
    @%p1 mad.lo.u32 %r19, %r13, %r3, %r18; @%p1 cvt.u64.u32 %rd18, %r19; @%p1 shl.b64 %rd18, %rd18, 2; @%p1 add.u64 %rd18, %rd14, %rd18; @%p1 ld.global.f32 %f1, [%rd18];
    @%p2 mad.lo.u32 %r19, %r14, %r3, %r18; @%p2 cvt.u64.u32 %rd18, %r19; @%p2 shl.b64 %rd18, %rd18, 2; @%p2 add.u64 %rd18, %rd14, %rd18; @%p2 ld.global.f32 %f2, [%rd18];
    @%p3 mad.lo.u32 %r19, %r15, %r3, %r18; @%p3 cvt.u64.u32 %rd18, %r19; @%p3 shl.b64 %rd18, %rd18, 2; @%p3 add.u64 %rd18, %rd14, %rd18; @%p3 ld.global.f32 %f3, [%rd18];

    // Inner loop over t = t_start .. t_end
    mov.u32 %r20, %r16;
L_KDA_T_LOOP:
    setp.ge.u32 %p9, %r20, %r17;
    @%p9 bra L_KDA_V_STORE;

    // Base offset for (t, head) in dk-strided arrays: (t * H + head) * dk * 4
    mad.lo.u32 %r21, %r20, %r1, %r5;
    mul.wide.u32 %rd19, %r21, %r2;
    shl.b64 %rd19, %rd19, 2;

    // Load q0..q3 -> %f4..%f7
    add.u64 %rd20, %rd0, %rd19;
    mov.f32 %f4, 0.0; mov.f32 %f5, 0.0; mov.f32 %f6, 0.0; mov.f32 %f7, 0.0;
    @%p0 cvt.u64.u32 %rd21, %r12; @%p0 shl.b64 %rd21, %rd21, 2; @%p0 add.u64 %rd21, %rd20, %rd21; @%p0 ld.global.nc.f32 %f4, [%rd21];
    @%p1 cvt.u64.u32 %rd21, %r13; @%p1 shl.b64 %rd21, %rd21, 2; @%p1 add.u64 %rd21, %rd20, %rd21; @%p1 ld.global.nc.f32 %f5, [%rd21];
    @%p2 cvt.u64.u32 %rd21, %r14; @%p2 shl.b64 %rd21, %rd21, 2; @%p2 add.u64 %rd21, %rd20, %rd21; @%p2 ld.global.nc.f32 %f6, [%rd21];
    @%p3 cvt.u64.u32 %rd21, %r15; @%p3 shl.b64 %rd21, %rd21, 2; @%p3 add.u64 %rd21, %rd20, %rd21; @%p3 ld.global.nc.f32 %f7, [%rd21];

    // L2-norm q + scale by dk^-0.5
    mul.rn.f32 %f20, %f4, %f4;
    fma.rn.f32 %f20, %f5, %f5, %f20;
    fma.rn.f32 %f20, %f6, %f6, %f20;
    fma.rn.f32 %f20, %f7, %f7, %f20;
    shfl.sync.bfly.b32 %f21, %f20, 16, 0x1f, 0xffffffff; add.rn.f32 %f20, %f20, %f21;
    shfl.sync.bfly.b32 %f21, %f20,  8, 0x1f, 0xffffffff; add.rn.f32 %f20, %f20, %f21;
    shfl.sync.bfly.b32 %f21, %f20,  4, 0x1f, 0xffffffff; add.rn.f32 %f20, %f20, %f21;
    shfl.sync.bfly.b32 %f21, %f20,  2, 0x1f, 0xffffffff; add.rn.f32 %f20, %f20, %f21;
    shfl.sync.bfly.b32 %f21, %f20,  1, 0x1f, 0xffffffff; add.rn.f32 %f20, %f20, %f21;
    add.rn.f32 %f20, %f20, 0f358637BD; // + 1e-6
    rsqrt.approx.ftz.f32 %f20, %f20;
    mul.rn.f32 %f20, %f20, %f42;       // * rsqrt(dk)
    mul.rn.f32 %f4, %f4, %f20;
    mul.rn.f32 %f5, %f5, %f20;
    mul.rn.f32 %f6, %f6, %f20;
    mul.rn.f32 %f7, %f7, %f20;

    // Load k0..k3 -> %f8..%f11 and L2-norm k
    add.u64 %rd20, %rd1, %rd19;
    mov.f32 %f8, 0.0; mov.f32 %f9, 0.0; mov.f32 %f10, 0.0; mov.f32 %f11, 0.0;
    @%p0 cvt.u64.u32 %rd21, %r12; @%p0 shl.b64 %rd21, %rd21, 2; @%p0 add.u64 %rd21, %rd20, %rd21; @%p0 ld.global.nc.f32 %f8,  [%rd21];
    @%p1 cvt.u64.u32 %rd21, %r13; @%p1 shl.b64 %rd21, %rd21, 2; @%p1 add.u64 %rd21, %rd20, %rd21; @%p1 ld.global.nc.f32 %f9,  [%rd21];
    @%p2 cvt.u64.u32 %rd21, %r14; @%p2 shl.b64 %rd21, %rd21, 2; @%p2 add.u64 %rd21, %rd20, %rd21; @%p2 ld.global.nc.f32 %f10, [%rd21];
    @%p3 cvt.u64.u32 %rd21, %r15; @%p3 shl.b64 %rd21, %rd21, 2; @%p3 add.u64 %rd21, %rd20, %rd21; @%p3 ld.global.nc.f32 %f11, [%rd21];

    mul.rn.f32 %f20, %f8, %f8;
    fma.rn.f32 %f20, %f9, %f9, %f20;
    fma.rn.f32 %f20, %f10, %f10, %f20;
    fma.rn.f32 %f20, %f11, %f11, %f20;
    shfl.sync.bfly.b32 %f21, %f20, 16, 0x1f, 0xffffffff; add.rn.f32 %f20, %f20, %f21;
    shfl.sync.bfly.b32 %f21, %f20,  8, 0x1f, 0xffffffff; add.rn.f32 %f20, %f20, %f21;
    shfl.sync.bfly.b32 %f21, %f20,  4, 0x1f, 0xffffffff; add.rn.f32 %f20, %f20, %f21;
    shfl.sync.bfly.b32 %f21, %f20,  2, 0x1f, 0xffffffff; add.rn.f32 %f20, %f20, %f21;
    shfl.sync.bfly.b32 %f21, %f20,  1, 0x1f, 0xffffffff; add.rn.f32 %f20, %f20, %f21;
    add.rn.f32 %f20, %f20, 0f358637BD;
    rsqrt.approx.ftz.f32 %f20, %f20;
    mul.rn.f32 %f8,  %f8,  %f20;
    mul.rn.f32 %f9,  %f9,  %f20;
    mul.rn.f32 %f10, %f10, %f20;
    mul.rn.f32 %f11, %f11, %f20;

    // Load g_raw0..3 -> %f12..%f15, add dt_bias, compute exp(g_gated), decay s0..s3
    add.u64 %rd20, %rd3, %rd19;
    mov.f32 %f12, 0.0; mov.f32 %f13, 0.0; mov.f32 %f14, 0.0; mov.f32 %f15, 0.0;
    @%p0 cvt.u64.u32 %rd21, %r12; @%p0 shl.b64 %rd21, %rd21, 2; @%p0 add.u64 %rd21, %rd20, %rd21; @%p0 ld.global.nc.f32 %f12, [%rd21];
    @%p1 cvt.u64.u32 %rd21, %r13; @%p1 shl.b64 %rd21, %rd21, 2; @%p1 add.u64 %rd21, %rd20, %rd21; @%p1 ld.global.nc.f32 %f13, [%rd21];
    @%p2 cvt.u64.u32 %rd21, %r14; @%p2 shl.b64 %rd21, %rd21, 2; @%p2 add.u64 %rd21, %rd20, %rd21; @%p2 ld.global.nc.f32 %f14, [%rd21];
    @%p3 cvt.u64.u32 %rd21, %r15; @%p3 shl.b64 %rd21, %rd21, 2; @%p3 add.u64 %rd21, %rd20, %rd21; @%p3 ld.global.nc.f32 %f15, [%rd21];
    add.rn.f32 %f12, %f12, %f36;
    add.rn.f32 %f13, %f13, %f37;
    add.rn.f32 %f14, %f14, %f38;
    add.rn.f32 %f15, %f15, %f39;

    @%p5 bra L_KDA_GATE_LB;

    // Standard KDA gate: g_log = -a_exp * softplus(x)
    // r=0
    setp.gt.f32 %p10, %f12, 20.0;
    min.f32 %f22, %f12, 20.0;
    max.f32 %f22, %f22, -80.0;
    mul.rn.f32 %f22, %f22, 0f3FB8AA3B; ex2.approx.ftz.f32 %f22, %f22;
    add.rn.f32 %f22, %f22, 1.0; lg2.approx.ftz.f32 %f22, %f22; mul.rn.f32 %f22, %f22, 0f3F317218;
    selp.f32 %f22, %f12, %f22, %p10;
    mul.rn.f32 %f22, %f22, %f41; neg.f32 %f22, %f22; max.f32 %f22, %f22, -80.0;
    mul.rn.f32 %f22, %f22, 0f3FB8AA3B; ex2.approx.ftz.f32 %f12, %f22;
    // r=1
    setp.gt.f32 %p10, %f13, 20.0;
    min.f32 %f22, %f13, 20.0;
    max.f32 %f22, %f22, -80.0;
    mul.rn.f32 %f22, %f22, 0f3FB8AA3B; ex2.approx.ftz.f32 %f22, %f22;
    add.rn.f32 %f22, %f22, 1.0; lg2.approx.ftz.f32 %f22, %f22; mul.rn.f32 %f22, %f22, 0f3F317218;
    selp.f32 %f22, %f13, %f22, %p10;
    mul.rn.f32 %f22, %f22, %f41; neg.f32 %f22, %f22; max.f32 %f22, %f22, -80.0;
    mul.rn.f32 %f22, %f22, 0f3FB8AA3B; ex2.approx.ftz.f32 %f13, %f22;
    // r=2
    setp.gt.f32 %p10, %f14, 20.0;
    min.f32 %f22, %f14, 20.0;
    max.f32 %f22, %f22, -80.0;
    mul.rn.f32 %f22, %f22, 0f3FB8AA3B; ex2.approx.ftz.f32 %f22, %f22;
    add.rn.f32 %f22, %f22, 1.0; lg2.approx.ftz.f32 %f22, %f22; mul.rn.f32 %f22, %f22, 0f3F317218;
    selp.f32 %f22, %f14, %f22, %p10;
    mul.rn.f32 %f22, %f22, %f41; neg.f32 %f22, %f22; max.f32 %f22, %f22, -80.0;
    mul.rn.f32 %f22, %f22, 0f3FB8AA3B; ex2.approx.ftz.f32 %f14, %f22;
    // r=3
    setp.gt.f32 %p10, %f15, 20.0;
    min.f32 %f22, %f15, 20.0;
    max.f32 %f22, %f22, -80.0;
    mul.rn.f32 %f22, %f22, 0f3FB8AA3B; ex2.approx.ftz.f32 %f22, %f22;
    add.rn.f32 %f22, %f22, 1.0; lg2.approx.ftz.f32 %f22, %f22; mul.rn.f32 %f22, %f22, 0f3F317218;
    selp.f32 %f22, %f15, %f22, %p10;
    mul.rn.f32 %f22, %f22, %f41; neg.f32 %f22, %f22; max.f32 %f22, %f22, -80.0;
    mul.rn.f32 %f22, %f22, 0f3FB8AA3B; ex2.approx.ftz.f32 %f15, %f22;
    bra L_KDA_GATE_DONE;

L_KDA_GATE_LB:
    // Lowerbound KDA gate (Kimi-K3): g_log = gate_lb * sigmoid(a_exp * x)
    // r=0
    mul.rn.f32 %f22, %f12, %f41; neg.f32 %f22, %f22; min.f32 %f22, %f22, 80.0; max.f32 %f22, %f22, -80.0;
    mul.rn.f32 %f22, %f22, 0f3FB8AA3B; ex2.approx.ftz.f32 %f22, %f22; add.rn.f32 %f22, %f22, 1.0; rcp.approx.ftz.f32 %f22, %f22;
    mul.rn.f32 %f22, %f22, %f40; max.f32 %f22, %f22, -80.0; mul.rn.f32 %f22, %f22, 0f3FB8AA3B; ex2.approx.ftz.f32 %f12, %f22;
    // r=1
    mul.rn.f32 %f22, %f13, %f41; neg.f32 %f22, %f22; min.f32 %f22, %f22, 80.0; max.f32 %f22, %f22, -80.0;
    mul.rn.f32 %f22, %f22, 0f3FB8AA3B; ex2.approx.ftz.f32 %f22, %f22; add.rn.f32 %f22, %f22, 1.0; rcp.approx.ftz.f32 %f22, %f22;
    mul.rn.f32 %f22, %f22, %f40; max.f32 %f22, %f22, -80.0; mul.rn.f32 %f22, %f22, 0f3FB8AA3B; ex2.approx.ftz.f32 %f13, %f22;
    // r=2
    mul.rn.f32 %f22, %f14, %f41; neg.f32 %f22, %f22; min.f32 %f22, %f22, 80.0; max.f32 %f22, %f22, -80.0;
    mul.rn.f32 %f22, %f22, 0f3FB8AA3B; ex2.approx.ftz.f32 %f22, %f22; add.rn.f32 %f22, %f22, 1.0; rcp.approx.ftz.f32 %f22, %f22;
    mul.rn.f32 %f22, %f22, %f40; max.f32 %f22, %f22, -80.0; mul.rn.f32 %f22, %f22, 0f3FB8AA3B; ex2.approx.ftz.f32 %f14, %f22;
    // r=3
    mul.rn.f32 %f22, %f15, %f41; neg.f32 %f22, %f22; min.f32 %f22, %f22, 80.0; max.f32 %f22, %f22, -80.0;
    mul.rn.f32 %f22, %f22, 0f3FB8AA3B; ex2.approx.ftz.f32 %f22, %f22; add.rn.f32 %f22, %f22, 1.0; rcp.approx.ftz.f32 %f22, %f22;
    mul.rn.f32 %f22, %f22, %f40; max.f32 %f22, %f22, -80.0; mul.rn.f32 %f22, %f22, 0f3FB8AA3B; ex2.approx.ftz.f32 %f15, %f22;

L_KDA_GATE_DONE:
    // Channel-wise decay S[:, v] *= exp(g[:])
    mul.rn.f32 %f0, %f0, %f12;
    mul.rn.f32 %f1, %f1, %f13;
    mul.rn.f32 %f2, %f2, %f14;
    mul.rn.f32 %f3, %f3, %f15;

    // pred_v = dot(k, S[:, v])
    mul.rn.f32 %f23, %f8, %f0;
    fma.rn.f32 %f23, %f9,  %f1, %f23;
    fma.rn.f32 %f23, %f10, %f2, %f23;
    fma.rn.f32 %f23, %f11, %f3, %f23;
    shfl.sync.bfly.b32 %f24, %f23, 16, 0x1f, 0xffffffff; add.rn.f32 %f23, %f23, %f24;
    shfl.sync.bfly.b32 %f24, %f23,  8, 0x1f, 0xffffffff; add.rn.f32 %f23, %f23, %f24;
    shfl.sync.bfly.b32 %f24, %f23,  4, 0x1f, 0xffffffff; add.rn.f32 %f23, %f23, %f24;
    shfl.sync.bfly.b32 %f24, %f23,  2, 0x1f, 0xffffffff; add.rn.f32 %f23, %f23, %f24;
    shfl.sync.bfly.b32 %f24, %f23,  1, 0x1f, 0xffffffff; add.rn.f32 %f23, %f23, %f24;

    // Load v[(t * H + head) * dv + v] and beta[t * H + head]
    mul.wide.u32 %rd22, %r21, %r3;
    cvt.u64.u32 %rd23, %r18;
    add.u64 %rd22, %rd22, %rd23;
    shl.b64 %rd22, %rd22, 2;
    add.u64 %rd24, %rd2, %rd22;
    ld.global.nc.f32 %f25, [%rd24];    // v_val

    cvt.u64.u32 %rd25, %r21;
    shl.b64 %rd25, %rd25, 2;
    add.u64 %rd25, %rd4, %rd25;
    ld.global.nc.f32 %f26, [%rd25];    // b_raw
    neg.f32 %f26, %f26; min.f32 %f26, %f26, 80.0; max.f32 %f26, %f26, -80.0;
    mul.rn.f32 %f26, %f26, 0f3FB8AA3B; ex2.approx.ftz.f32 %f26, %f26;
    add.rn.f32 %f26, %f26, 1.0; rcp.approx.ftz.f32 %f26, %f26; // beta = sigmoid(b_raw)

    // delta = beta * (v_val - pred_v); S[:, v] += k * delta
    sub.rn.f32 %f27, %f25, %f23;
    mul.rn.f32 %f27, %f26, %f27;
    fma.rn.f32 %f0, %f8,  %f27, %f0;
    fma.rn.f32 %f1, %f9,  %f27, %f1;
    fma.rn.f32 %f2, %f10, %f27, %f2;
    fma.rn.f32 %f3, %f11, %f27, %f3;

    // o_val = dot(q, S[:, v])
    mul.rn.f32 %f28, %f4, %f0;
    fma.rn.f32 %f28, %f5, %f1, %f28;
    fma.rn.f32 %f28, %f6, %f2, %f28;
    fma.rn.f32 %f28, %f7, %f3, %f28;
    shfl.sync.bfly.b32 %f29, %f28, 16, 0x1f, 0xffffffff; add.rn.f32 %f28, %f28, %f29;
    shfl.sync.bfly.b32 %f29, %f28,  8, 0x1f, 0xffffffff; add.rn.f32 %f28, %f28, %f29;
    shfl.sync.bfly.b32 %f29, %f28,  4, 0x1f, 0xffffffff; add.rn.f32 %f28, %f28, %f29;
    shfl.sync.bfly.b32 %f29, %f28,  2, 0x1f, 0xffffffff; add.rn.f32 %f28, %f28, %f29;
    shfl.sync.bfly.b32 %f29, %f28,  1, 0x1f, 0xffffffff; add.rn.f32 %f28, %f28, %f29;

    setp.eq.u32 %p11, %r9, 0;
    @%p11 add.u64 %rd26, %rd8, %rd22;
    @%p11 st.global.f32 [%rd26], %f28;

    add.u32 %r20, %r20, 1;
    bra L_KDA_T_LOOP;

L_KDA_V_STORE:
    @%p0 mad.lo.u32 %r19, %r12, %r3, %r18; @%p0 cvt.u64.u32 %rd18, %r19; @%p0 shl.b64 %rd18, %rd18, 2; @%p0 add.u64 %rd18, %rd14, %rd18; @%p0 st.global.f32 [%rd18], %f0;
    @%p1 mad.lo.u32 %r19, %r13, %r3, %r18; @%p1 cvt.u64.u32 %rd18, %r19; @%p1 shl.b64 %rd18, %rd18, 2; @%p1 add.u64 %rd18, %rd14, %rd18; @%p1 st.global.f32 [%rd18], %f1;
    @%p2 mad.lo.u32 %r19, %r14, %r3, %r18; @%p2 cvt.u64.u32 %rd18, %r19; @%p2 shl.b64 %rd18, %rd18, 2; @%p2 add.u64 %rd18, %rd14, %rd18; @%p2 st.global.f32 [%rd18], %f2;
    @%p3 mad.lo.u32 %r19, %r15, %r3, %r18; @%p3 cvt.u64.u32 %rd18, %r19; @%p3 shl.b64 %rd18, %rd18, 2; @%p3 add.u64 %rd18, %rd14, %rd18; @%p3 st.global.f32 [%rd18], %f3;

    add.u32 %r18, %r18, 4;
    bra L_KDA_V_LOOP;

L_KDA_EXIT:
    ret;
}

// ============================================================================
// 2. blocks_lightning_step_f32
//    MiniMax Lightning Attention (`MiniMax-M1` / `MiniMax-Text-01`):
//      - Reads head-interleaved raw `qkv_proj(x)` of shape `[M, H, 3, D]`
//      - Applies inline SiLU(x) = x / (1 + exp(-x)) to Q, K, V
//      - Loads precomputed per-head decay `ratio = exp(-slope_rate[l, h])`
//      - Exact recurrence:
//          S[k, v] = ratio * S[k, v] + k[k] * v[v]
//          o[v]    = sum_k q[k] * S[k, v]
//    Grid:  (H, is_batched ? M : 1, 1)
//    Block: (128, 1, 1), 0 B SMEM, 0-ULP prefill == decode & B=1 == B=N.
// ============================================================================
.visible .entry blocks_lightning_step_f32(
    .param .u64 p_qkv,
    .param .u64 p_ratio,
    .param .u64 p_states,
    .param .u64 p_out,
    .param .u64 p_slot_ids,
    .param .u32 p_m,
    .param .u32 p_h,
    .param .u32 p_d,
    .param .u64 p_slot_stride_bytes,
    .param .u32 p_is_batched
)
{
    .reg .pred %p<10>;
    .reg .u32  %r<24>;
    .reg .u64  %rd<24>;
    .reg .f32  %f<36>;

    ld.param.u64 %rd0, [p_qkv];
    ld.param.u64 %rd1, [p_ratio];
    ld.param.u64 %rd2, [p_states];
    ld.param.u64 %rd3, [p_out];
    ld.param.u64 %rd4, [p_slot_ids];
    ld.param.u32 %r0,  [p_m];
    ld.param.u32 %r1,  [p_h];
    ld.param.u32 %r2,  [p_d];
    ld.param.u64 %rd5, [p_slot_stride_bytes];
    ld.param.u32 %r3,  [p_is_batched];

    mov.u32 %r4, %ctaid.x;          // head
    mov.u32 %r5, %ctaid.y;          // batch idx
    mov.u32 %r6, %tid.x;
    shr.u32 %r7, %r6, 5;            // warp 0..3
    and.b32 %r8, %r6, 31;           // lane 0..31

    // slot = slot_ids[by]
    cvt.u64.u32 %rd6, %r5;
    shl.b64 %rd6, %rd6, 2;
    add.u64 %rd6, %rd4, %rd6;
    ld.global.nc.u32 %r9, [%rd6];

    // S_head = p_states + slot * slot_stride + head * D * D * 4
    cvt.u64.u32 %rd7, %r9;
    mul.lo.u64 %rd7, %rd7, %rd5;
    mul.lo.u32 %r10, %r2, %r2;      // D * D
    mul.wide.u32 %rd8, %r4, %r10;
    shl.b64 %rd8, %rd8, 2;
    add.u64 %rd9, %rd2, %rd7;
    add.u64 %rd9, %rd9, %rd8;       // S_head base

    // ratio = p_ratio[head]
    cvt.u64.u32 %rd10, %r4;
    shl.b64 %rd10, %rd10, 2;
    add.u64 %rd10, %rd1, %rd10;
    ld.global.nc.f32 %f30, [%rd10];

    // k0..k3
    mov.u32 %r11, %r8;
    add.u32 %r12, %r8, 32;
    add.u32 %r13, %r8, 64;
    add.u32 %r14, %r8, 96;
    setp.lt.u32 %p0, %r11, %r2;
    setp.lt.u32 %p1, %r12, %r2;
    setp.lt.u32 %p2, %r13, %r2;
    setp.lt.u32 %p3, %r14, %r2;

    // [t_start, t_end)
    setp.ne.u32 %p4, %r3, 0;
    selp.u32 %r15, %r5, 0, %p4;
    add.u32 %r16, %r5, 1;
    selp.u32 %r16, %r16, %r0, %p4;

    // D * 4 byte stride between Q, K, V within head
    cvt.u64.u32 %rd11, %r2;
    shl.b64 %rd11, %rd11, 2;        // D * 4
    shl.b64 %rd12, %rd11, 1;        // 2 * D * 4

    mov.u32 %r17, %r7;              // v = warp
L_LTN_V_LOOP:
    setp.ge.u32 %p5, %r17, %r2;
    @%p5 bra L_LTN_EXIT;

    mov.f32 %f0, 0.0; mov.f32 %f1, 0.0; mov.f32 %f2, 0.0; mov.f32 %f3, 0.0;
    @%p0 mad.lo.u32 %r18, %r11, %r2, %r17; @%p0 cvt.u64.u32 %rd13, %r18; @%p0 shl.b64 %rd13, %rd13, 2; @%p0 add.u64 %rd13, %rd9, %rd13; @%p0 ld.global.f32 %f0, [%rd13];
    @%p1 mad.lo.u32 %r18, %r12, %r2, %r17; @%p1 cvt.u64.u32 %rd13, %r18; @%p1 shl.b64 %rd13, %rd13, 2; @%p1 add.u64 %rd13, %rd9, %rd13; @%p1 ld.global.f32 %f1, [%rd13];
    @%p2 mad.lo.u32 %r18, %r13, %r2, %r17; @%p2 cvt.u64.u32 %rd13, %r18; @%p2 shl.b64 %rd13, %rd13, 2; @%p2 add.u64 %rd13, %rd9, %rd13; @%p2 ld.global.f32 %f2, [%rd13];
    @%p3 mad.lo.u32 %r18, %r14, %r2, %r17; @%p3 cvt.u64.u32 %rd13, %r18; @%p3 shl.b64 %rd13, %rd13, 2; @%p3 add.u64 %rd13, %rd9, %rd13; @%p3 ld.global.f32 %f3, [%rd13];

    mov.u32 %r19, %r15;             // t = t_start
L_LTN_T_LOOP:
    setp.ge.u32 %p6, %r19, %r16;
    @%p6 bra L_LTN_V_STORE;

    // q_base = p_qkv + ((t * H + head) * 3 * D) * 4
    mad.lo.u32 %r20, %r19, %r1, %r4;
    mul.lo.u32 %r21, %r20, 3;
    mul.wide.u32 %rd14, %r21, %r2;
    shl.b64 %rd14, %rd14, 2;
    add.u64 %rd15, %rd0, %rd14;     // q_ptr
    add.u64 %rd16, %rd15, %rd11;    // k_ptr
    add.u64 %rd17, %rd15, %rd12;    // v_ptr

    // Load Q and apply inline SiLU -> %f4..%f7
    mov.f32 %f4, 0.0; mov.f32 %f5, 0.0; mov.f32 %f6, 0.0; mov.f32 %f7, 0.0;
    @%p0 cvt.u64.u32 %rd18, %r11; @%p0 shl.b64 %rd18, %rd18, 2; @%p0 add.u64 %rd18, %rd15, %rd18; @%p0 ld.global.nc.f32 %f4, [%rd18];
    @%p1 cvt.u64.u32 %rd18, %r12; @%p1 shl.b64 %rd18, %rd18, 2; @%p1 add.u64 %rd18, %rd15, %rd18; @%p1 ld.global.nc.f32 %f5, [%rd18];
    @%p2 cvt.u64.u32 %rd18, %r13; @%p2 shl.b64 %rd18, %rd18, 2; @%p2 add.u64 %rd18, %rd15, %rd18; @%p2 ld.global.nc.f32 %f6, [%rd18];
    @%p3 cvt.u64.u32 %rd18, %r14; @%p3 shl.b64 %rd18, %rd18, 2; @%p3 add.u64 %rd18, %rd15, %rd18; @%p3 ld.global.nc.f32 %f7, [%rd18];

    neg.f32 %f20, %f4; min.f32 %f20, %f20, 80.0; max.f32 %f20, %f20, -80.0; mul.rn.f32 %f20, %f20, 0f3FB8AA3B; ex2.approx.ftz.f32 %f20, %f20; add.rn.f32 %f20, %f20, 1.0; rcp.approx.ftz.f32 %f20, %f20; mul.rn.f32 %f4, %f4, %f20;
    neg.f32 %f20, %f5; min.f32 %f20, %f20, 80.0; max.f32 %f20, %f20, -80.0; mul.rn.f32 %f20, %f20, 0f3FB8AA3B; ex2.approx.ftz.f32 %f20, %f20; add.rn.f32 %f20, %f20, 1.0; rcp.approx.ftz.f32 %f20, %f20; mul.rn.f32 %f5, %f5, %f20;
    neg.f32 %f20, %f6; min.f32 %f20, %f20, 80.0; max.f32 %f20, %f20, -80.0; mul.rn.f32 %f20, %f20, 0f3FB8AA3B; ex2.approx.ftz.f32 %f20, %f20; add.rn.f32 %f20, %f20, 1.0; rcp.approx.ftz.f32 %f20, %f20; mul.rn.f32 %f6, %f6, %f20;
    neg.f32 %f20, %f7; min.f32 %f20, %f20, 80.0; max.f32 %f20, %f20, -80.0; mul.rn.f32 %f20, %f20, 0f3FB8AA3B; ex2.approx.ftz.f32 %f20, %f20; add.rn.f32 %f20, %f20, 1.0; rcp.approx.ftz.f32 %f20, %f20; mul.rn.f32 %f7, %f7, %f20;

    // Load K and apply inline SiLU -> %f8..%f11
    mov.f32 %f8, 0.0; mov.f32 %f9, 0.0; mov.f32 %f10, 0.0; mov.f32 %f11, 0.0;
    @%p0 cvt.u64.u32 %rd18, %r11; @%p0 shl.b64 %rd18, %rd18, 2; @%p0 add.u64 %rd18, %rd16, %rd18; @%p0 ld.global.nc.f32 %f8,  [%rd18];
    @%p1 cvt.u64.u32 %rd18, %r12; @%p1 shl.b64 %rd18, %rd18, 2; @%p1 add.u64 %rd18, %rd16, %rd18; @%p1 ld.global.nc.f32 %f9,  [%rd18];
    @%p2 cvt.u64.u32 %rd18, %r13; @%p2 shl.b64 %rd18, %rd18, 2; @%p2 add.u64 %rd18, %rd16, %rd18; @%p2 ld.global.nc.f32 %f10, [%rd18];
    @%p3 cvt.u64.u32 %rd18, %r14; @%p3 shl.b64 %rd18, %rd18, 2; @%p3 add.u64 %rd18, %rd16, %rd18; @%p3 ld.global.nc.f32 %f11, [%rd18];

    neg.f32 %f20, %f8;  min.f32 %f20, %f20, 80.0; max.f32 %f20, %f20, -80.0; mul.rn.f32 %f20, %f20, 0f3FB8AA3B; ex2.approx.ftz.f32 %f20, %f20; add.rn.f32 %f20, %f20, 1.0; rcp.approx.ftz.f32 %f20, %f20; mul.rn.f32 %f8,  %f8,  %f20;
    neg.f32 %f20, %f9;  min.f32 %f20, %f20, 80.0; max.f32 %f20, %f20, -80.0; mul.rn.f32 %f20, %f20, 0f3FB8AA3B; ex2.approx.ftz.f32 %f20, %f20; add.rn.f32 %f20, %f20, 1.0; rcp.approx.ftz.f32 %f20, %f20; mul.rn.f32 %f9,  %f9,  %f20;
    neg.f32 %f20, %f10; min.f32 %f20, %f20, 80.0; max.f32 %f20, %f20, -80.0; mul.rn.f32 %f20, %f20, 0f3FB8AA3B; ex2.approx.ftz.f32 %f20, %f20; add.rn.f32 %f20, %f20, 1.0; rcp.approx.ftz.f32 %f20, %f20; mul.rn.f32 %f10, %f10, %f20;
    neg.f32 %f20, %f11; min.f32 %f20, %f20, 80.0; max.f32 %f20, %f20, -80.0; mul.rn.f32 %f20, %f20, 0f3FB8AA3B; ex2.approx.ftz.f32 %f20, %f20; add.rn.f32 %f20, %f20, 1.0; rcp.approx.ftz.f32 %f20, %f20; mul.rn.f32 %f11, %f11, %f20;

    // Load V[v] and apply inline SiLU -> %f21
    cvt.u64.u32 %rd19, %r17;
    shl.b64 %rd19, %rd19, 2;
    add.u64 %rd20, %rd17, %rd19;
    ld.global.nc.f32 %f21, [%rd20];
    neg.f32 %f20, %f21; min.f32 %f20, %f20, 80.0; max.f32 %f20, %f20, -80.0; mul.rn.f32 %f20, %f20, 0f3FB8AA3B; ex2.approx.ftz.f32 %f20, %f20; add.rn.f32 %f20, %f20, 1.0; rcp.approx.ftz.f32 %f20, %f20; mul.rn.f32 %f21, %f21, %f20;

    // S[:, v] = ratio * S[:, v] + k * v_val
    mul.rn.f32 %f22, %f8,  %f21; fma.rn.f32 %f0, %f30, %f0, %f22;
    mul.rn.f32 %f22, %f9,  %f21; fma.rn.f32 %f1, %f30, %f1, %f22;
    mul.rn.f32 %f22, %f10, %f21; fma.rn.f32 %f2, %f30, %f2, %f22;
    mul.rn.f32 %f22, %f11, %f21; fma.rn.f32 %f3, %f30, %f3, %f22;

    // o[v] = dot(q, S[:, v])
    mul.rn.f32 %f23, %f4, %f0;
    fma.rn.f32 %f23, %f5, %f1, %f23;
    fma.rn.f32 %f23, %f6, %f2, %f23;
    fma.rn.f32 %f23, %f7, %f3, %f23;
    shfl.sync.bfly.b32 %f24, %f23, 16, 0x1f, 0xffffffff; add.rn.f32 %f23, %f23, %f24;
    shfl.sync.bfly.b32 %f24, %f23,  8, 0x1f, 0xffffffff; add.rn.f32 %f23, %f23, %f24;
    shfl.sync.bfly.b32 %f24, %f23,  4, 0x1f, 0xffffffff; add.rn.f32 %f23, %f23, %f24;
    shfl.sync.bfly.b32 %f24, %f23,  2, 0x1f, 0xffffffff; add.rn.f32 %f23, %f23, %f24;
    shfl.sync.bfly.b32 %f24, %f23,  1, 0x1f, 0xffffffff; add.rn.f32 %f23, %f23, %f24;

    setp.eq.u32 %p7, %r8, 0;
    @%p7 mul.wide.u32 %rd21, %r20, %r2;
    @%p7 cvt.u64.u32 %rd22, %r17;
    @%p7 add.u64 %rd21, %rd21, %rd22;
    @%p7 shl.b64 %rd21, %rd21, 2;
    @%p7 add.u64 %rd21, %rd3, %rd21;
    @%p7 st.global.f32 [%rd21], %f23;

    add.u32 %r19, %r19, 1;
    bra L_LTN_T_LOOP;

L_LTN_V_STORE:
    @%p0 mad.lo.u32 %r18, %r11, %r2, %r17; @%p0 cvt.u64.u32 %rd13, %r18; @%p0 shl.b64 %rd13, %rd13, 2; @%p0 add.u64 %rd13, %rd9, %rd13; @%p0 st.global.f32 [%rd13], %f0;
    @%p1 mad.lo.u32 %r18, %r12, %r2, %r17; @%p1 cvt.u64.u32 %rd13, %r18; @%p1 shl.b64 %rd13, %rd13, 2; @%p1 add.u64 %rd13, %rd9, %rd13; @%p1 st.global.f32 [%rd13], %f1;
    @%p2 mad.lo.u32 %r18, %r13, %r2, %r17; @%p2 cvt.u64.u32 %rd13, %r18; @%p2 shl.b64 %rd13, %rd13, 2; @%p2 add.u64 %rd13, %rd9, %rd13; @%p2 st.global.f32 [%rd13], %f2;
    @%p3 mad.lo.u32 %r18, %r14, %r2, %r17; @%p3 cvt.u64.u32 %rd13, %r18; @%p3 shl.b64 %rd13, %rd13, 2; @%p3 add.u64 %rd13, %rd9, %rd13; @%p3 st.global.f32 [%rd13], %f3;

    add.u32 %r17, %r17, 4;
    bra L_LTN_V_LOOP;

L_LTN_EXIT:
    ret;
}

// ============================================================================
// 3. blocks_sigmoid_mul_f32
//    out[i] = sigmoid(gate[i]) * x[i]  (MiniMax Lightning Attention output gate)
//    Grid: ((n + 255) / 256, 1, 1), Block: (256, 1, 1), 0 B SMEM.
// ============================================================================
.visible .entry blocks_sigmoid_mul_f32(
    .param .u64 p_x,
    .param .u64 p_gate,
    .param .u64 p_out,
    .param .u32 p_n
)
{
    .reg .pred %p0;
    .reg .u32  %r<4>;
    .reg .u64  %rd<8>;
    .reg .f32  %f<4>;

    ld.param.u64 %rd0, [p_x];
    ld.param.u64 %rd1, [p_gate];
    ld.param.u64 %rd2, [p_out];
    ld.param.u32 %r0,  [p_n];

    mov.u32 %r1, %ctaid.x;
    mov.u32 %r2, %tid.x;
    mad.lo.u32 %r3, %r1, 256, %r2;
    setp.ge.u32 %p0, %r3, %r0;
    @%p0 bra L_SIGM_EXIT;

    cvt.u64.u32 %rd3, %r3;
    shl.b64 %rd3, %rd3, 2;
    add.u64 %rd4, %rd0, %rd3;
    add.u64 %rd5, %rd1, %rd3;
    add.u64 %rd6, %rd2, %rd3;
    ld.global.nc.f32 %f0, [%rd4];
    ld.global.nc.f32 %f1, [%rd5];

    neg.f32 %f2, %f1;
    min.f32 %f2, %f2, 80.0;
    max.f32 %f2, %f2, -80.0;
    mul.rn.f32 %f2, %f2, 0f3FB8AA3B;
    ex2.approx.ftz.f32 %f2, %f2;
    add.rn.f32 %f2, %f2, 1.0;
    rcp.approx.ftz.f32 %f2, %f2;
    mul.rn.f32 %f3, %f0, %f2;
    st.global.f32 [%rd6], %f3;

L_SIGM_EXIT:
    ret;
}

// ============================================================================
// 4. blocks_scaled_residual_add_f32
//    dst[i] = alpha * a[i] + beta * b[i]  (MiniMax-M1 postnorm alpha/beta)
//    Grid: ((n + 255) / 256, 1, 1), Block: (256, 1, 1), 0 B SMEM.
// ============================================================================
.visible .entry blocks_scaled_residual_add_f32(
    .param .u64 p_a,
    .param .u64 p_b,
    .param .u64 p_dst,
    .param .f32 p_alpha,
    .param .f32 p_beta,
    .param .u32 p_n
)
{
    .reg .pred %p0;
    .reg .u32  %r<4>;
    .reg .u64  %rd<8>;
    .reg .f32  %f<6>;

    ld.param.u64 %rd0, [p_a];
    ld.param.u64 %rd1, [p_b];
    ld.param.u64 %rd2, [p_dst];
    ld.param.f32 %f4,  [p_alpha];
    ld.param.f32 %f5,  [p_beta];
    ld.param.u32 %r0,  [p_n];

    mov.u32 %r1, %ctaid.x;
    mov.u32 %r2, %tid.x;
    mad.lo.u32 %r3, %r1, 256, %r2;
    setp.ge.u32 %p0, %r3, %r0;
    @%p0 bra L_SRA_EXIT;

    cvt.u64.u32 %rd3, %r3;
    shl.b64 %rd3, %rd3, 2;
    add.u64 %rd4, %rd0, %rd3;
    add.u64 %rd5, %rd1, %rd3;
    add.u64 %rd6, %rd2, %rd3;
    ld.global.nc.f32 %f0, [%rd4];
    ld.global.nc.f32 %f1, [%rd5];
    mul.rn.f32 %f2, %f4, %f0;
    fma.rn.f32 %f3, %f5, %f1, %f2;
    st.global.f32 [%rd6], %f3;

L_SRA_EXIT:
    ret;
}

// ============================================================================
// 5. blocks_partial_rope_f32
//    Contiguous-prefix split-half partial RoPE for `rotary_dim < head_dim`
//    (MiniMax-M1 / MiniMax-M2.5 `rotary_dim=64, head_dim=128`):
//      For each (tok, head) and i < rot_half:
//        pair (x[i], x[i + rot_half]) rotated by (cos[pos, i], sin[pos, i]);
//      elements [2*rot_half .. head_dim) remain untouched.
//    Grid: (n_heads, m, 1), Block: (128, 1, 1) (supports rot_half <= 128).
// ============================================================================
.visible .entry blocks_partial_rope_f32(
    .param .u64 p_x,
    .param .u64 p_cos,
    .param .u64 p_sin,
    .param .u64 p_pos_arr,
    .param .u32 p_n_heads,
    .param .u32 p_hd,
    .param .u32 p_rot_half,
    .param .u32 p_is_batched
)
{
    .reg .pred %p<4>;
    .reg .u32  %r<12>;
    .reg .u64  %rd<12>;
    .reg .f32  %f<10>;

    ld.param.u64 %rd0, [p_x];
    ld.param.u64 %rd1, [p_cos];
    ld.param.u64 %rd2, [p_sin];
    ld.param.u64 %rd3, [p_pos_arr];
    ld.param.u32 %r0,  [p_n_heads];
    ld.param.u32 %r1,  [p_hd];
    ld.param.u32 %r2,  [p_rot_half];
    ld.param.u32 %r3,  [p_is_batched];

    mov.u32 %r4, %ctaid.x;          // head
    mov.u32 %r5, %ctaid.y;          // tok
    mov.u32 %r6, %tid.x;            // i < rot_half
    setp.ge.u32 %p0, %r6, %r2;
    @%p0 bra L_PROPE_EXIT;

    // pos = is_batched ? pos_arr[tok] : (pos_arr[0] + tok)
    setp.ne.u32 %p1, %r3, 0;
    @%p1 bra L_PROPE_BAT;
    ld.global.nc.u32 %r7, [%rd3];
    add.u32 %r7, %r7, %r5;
    bra L_PROPE_POS_OK;
L_PROPE_BAT:
    cvt.u64.u32 %rd4, %r5;
    shl.b64 %rd4, %rd4, 2;
    add.u64 %rd4, %rd3, %rd4;
    ld.global.nc.u32 %r7, [%rd4];
L_PROPE_POS_OK:

    // cos/sin index = pos * rot_half + i
    mad.lo.u32 %r8, %r7, %r2, %r6;
    cvt.u64.u32 %rd5, %r8;
    shl.b64 %rd5, %rd5, 2;
    add.u64 %rd6, %rd1, %rd5;
    add.u64 %rd7, %rd2, %rd5;
    ld.global.nc.f32 %f0, [%rd6];   // cos
    ld.global.nc.f32 %f1, [%rd7];   // sin

    // x base = ((tok * n_heads + head) * hd) * 4
    mad.lo.u32 %r9, %r5, %r0, %r4;
    mul.wide.u32 %rd8, %r9, %r1;
    shl.b64 %rd8, %rd8, 2;
    add.u64 %rd8, %rd0, %rd8;

    cvt.u64.u32 %rd9, %r6;
    shl.b64 %rd9, %rd9, 2;
    add.u64 %rd10, %rd8, %rd9;      // &x[i]
    add.u32 %r10, %r6, %r2;
    cvt.u64.u32 %rd9, %r10;
    shl.b64 %rd9, %rd9, 2;
    add.u64 %rd11, %rd8, %rd9;      // &x[i + rot_half]

    ld.global.f32 %f2, [%rd10];     // x0
    ld.global.f32 %f3, [%rd11];     // x1
    neg.f32 %f4, %f1;
    mul.rn.f32 %f5, %f2, %f0;
    fma.rn.f32 %f5, %f3, %f4, %f5;  // x0 * cos - x1 * sin
    mul.rn.f32 %f6, %f2, %f1;
    fma.rn.f32 %f6, %f3, %f0, %f6;  // x0 * sin + x1 * cos
    st.global.f32 [%rd10], %f5;
    st.global.f32 [%rd11], %f6;

L_PROPE_EXIT:
    ret;
}
"#;
