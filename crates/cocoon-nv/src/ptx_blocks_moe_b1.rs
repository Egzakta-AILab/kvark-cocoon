//! Production `BlockEngine` `B1` General Routed MoE PTX Kernels (`ptx_blocks_moe_b1.rs`).
//!
//! Brand-new additive pure-ASCII PTX 8.0 (`sm_80` portable across Ampere, Ada, Hopper,
//! and Blackwell; never modifies any frozen PTX module). Machine-checked bounds and
//! non-overlap invariants live in `proofs/block_engine_b1_safety.lean`.
//!
//! Kernels:
//! - `blocks_moe_bf16_gu_f32`: general BF16 Gate+Up+(SwiGLU|GeGLU) for arbitrary `E<=1024, top_k<=16`.
//! - `blocks_moe_bf16_down_f32`: general BF16 Down + router-weight scaling for `blocks_moe_reduce_k_f32`.
//! - `blocks_moe_fp8_b128_gu_f32`: general FP8-E4M3FN block-128 Gate+Up+(SwiGLU|GeGLU).
//! - `blocks_moe_fp8_b128_down_f32`: general FP8-E4M3FN block-128 Down + router-weight scaling.
//! - `blocks_moe_sigmoid_scale_add_f32`: `y[m, c] += sigmoid(gate[m]) * shared[m, c]` for gated shared experts.
//!
//! All reductions use fixed 32-lane warp-butterfly + ascending `k = 0..top_k` order -> `0-ULP`
//! batch-invariant (`M=1 == M=64`).

/// Canonical LF-normalized source bytes for deterministic cross-platform SHA-256 provenance.
pub fn source_lf_bytes() -> Vec<u8> {
    include_str!("ptx_blocks_moe_b1.rs")
        .replace("\r\n", "\n")
        .into_bytes()
}

pub const PTX_BLOCKS_MOE_B1: &str = r#"
.version 8.0
.target sm_80
.address_size 64

// ============================================================================
// 1. blocks_moe_bf16_gu_f32
//    General BF16 MoE Gate+Up+(SwiGLU|GeGLU) for arbitrary E<=1024, top_k<=16.
//    Pair layout: (m << 4) | k_slot (from blocks_moe_bucket_general_u32).
//    Grid: (ceil(I / 4), num_exp, 1), Block: (128, 1, 1) (4 warps, 1 row/warp).
//    0 B SMEM, exact 32-lane warp butterfly reduction -> 0-ULP M=1 == M=64.
// ============================================================================
.visible .entry blocks_moe_bf16_gu_f32(
    .param .u64 p_x,
    .param .u64 p_slab,
    .param .u64 p_pairs,
    .param .u64 p_cnt,
    .param .u64 p_act,
    .param .u64 p_stride,
    .param .u32 p_off_gw,
    .param .u32 p_off_uw,
    .param .u32 p_H,
    .param .u32 p_I,
    .param .u32 p_max_m,
    .param .u32 p_top_k,
    .param .u32 p_is_geglu
)
{
    .reg .pred %p<6>;
    .reg .u16 %h<4>;
    .reg .u32 %r<32>;
    .reg .u64 %rd<24>;
    .reg .f32 %f<18>;

    ld.param.u64 %rd3, [p_cnt];
    mov.u32 %r1, %ctaid.y;
    cvt.u64.u32 %rd10, %r1;
    shl.b64 %rd10, %rd10, 2;
    add.u64 %rd10, %rd3, %rd10;
    ld.global.nc.u32 %r2, [%rd10];
    setp.eq.u32 %p0, %r2, 0;
    @%p0 bra L_BGU_EXIT;

    ld.param.u64 %rd0, [p_x];
    ld.param.u64 %rd1, [p_slab];
    ld.param.u64 %rd2, [p_pairs];
    ld.param.u64 %rd4, [p_act];
    ld.param.u64 %rd5, [p_stride];
    ld.param.u32 %r10, [p_off_gw];
    ld.param.u32 %r11, [p_off_uw];
    ld.param.u32 %r14, [p_H];
    ld.param.u32 %r15, [p_I];
    ld.param.u32 %r16, [p_max_m];
    ld.param.u32 %r17, [p_top_k];
    ld.param.u32 %r18, [p_is_geglu];

    mov.u32 %r0, %tid.x;
    shr.u32 %r4, %r0, 5;
    and.b32 %r5, %r0, 31;
    mov.u32 %r6, %ctaid.x;
    shl.b32 %r6, %r6, 2;
    add.u32 %r6, %r6, %r4;
    setp.ge.u32 %p0, %r6, %r15;
    @%p0 bra L_BGU_EXIT;

    cvt.u64.u32 %rd10, %r1;
    mul.lo.u64 %rd10, %rd10, %rd5;
    add.u64 %rd1, %rd1, %rd10;

    mul.wide.u32 %rd14, %r6, %r14;
    shl.b64 %rd14, %rd14, 1;
    cvt.u64.u32 %rd16, %r10; add.u64 %rd16, %rd1, %rd16; add.u64 %rd16, %rd16, %rd14;
    cvt.u64.u32 %rd17, %r11; add.u64 %rd17, %rd1, %rd17; add.u64 %rd17, %rd17, %rd14;

    mul.wide.u32 %rd18, %r1, %r16;
    shl.b64 %rd18, %rd18, 2;
    add.u64 %rd18, %rd2, %rd18;

    mov.u32 %r20, 0;
L_BGU_TOK:
    setp.ge.u32 %p0, %r20, %r2;
    @%p0 bra L_BGU_EXIT;

    cvt.u64.u32 %rd10, %r20;
    shl.b64 %rd10, %rd10, 2;
    add.u64 %rd10, %rd18, %rd10;
    ld.global.nc.u32 %r21, [%rd10];
    shr.u32 %r22, %r21, 4;
    and.b32 %r23, %r21, 15;

    mul.wide.u32 %rd19, %r22, %r14;
    shl.b64 %rd19, %rd19, 2;
    add.u64 %rd19, %rd0, %rd19;

    mov.f32 %f0, 0.0;
    mov.f32 %f1, 0.0;
    mov.u32 %r24, %r5;
L_BGU_K:
    setp.ge.u32 %p1, %r24, %r14;
    @%p1 bra L_BGU_RED;

    cvt.u64.u32 %rd11, %r24;
    shl.b64 %rd12, %rd11, 2;
    add.u64 %rd12, %rd19, %rd12;
    ld.global.nc.f32 %f2, [%rd12];

    shl.b64 %rd13, %rd11, 1;
    add.u64 %rd12, %rd16, %rd13;
    ld.global.nc.u16 %h0, [%rd12];
    cvt.u32.u16 %r25, %h0;
    shl.b32 %r25, %r25, 16;
    mov.b32 %f3, %r25;

    add.u64 %rd12, %rd17, %rd13;
    ld.global.nc.u16 %h1, [%rd12];
    cvt.u32.u16 %r26, %h1;
    shl.b32 %r26, %r26, 16;
    mov.b32 %f4, %r26;

    fma.rn.f32 %f0, %f3, %f2, %f0;
    fma.rn.f32 %f1, %f4, %f2, %f1;

    add.u32 %r24, %r24, 32;
    bra L_BGU_K;

L_BGU_RED:
    shfl.sync.bfly.b32 %f5, %f0, 16, 0x1f, 0xffffffff; add.rn.f32 %f0, %f0, %f5;
    shfl.sync.bfly.b32 %f5, %f0,  8, 0x1f, 0xffffffff; add.rn.f32 %f0, %f0, %f5;
    shfl.sync.bfly.b32 %f5, %f0,  4, 0x1f, 0xffffffff; add.rn.f32 %f0, %f0, %f5;
    shfl.sync.bfly.b32 %f5, %f0,  2, 0x1f, 0xffffffff; add.rn.f32 %f0, %f0, %f5;
    shfl.sync.bfly.b32 %f5, %f0,  1, 0x1f, 0xffffffff; add.rn.f32 %f0, %f0, %f5;

    shfl.sync.bfly.b32 %f6, %f1, 16, 0x1f, 0xffffffff; add.rn.f32 %f1, %f1, %f6;
    shfl.sync.bfly.b32 %f6, %f1,  8, 0x1f, 0xffffffff; add.rn.f32 %f1, %f1, %f6;
    shfl.sync.bfly.b32 %f6, %f1,  4, 0x1f, 0xffffffff; add.rn.f32 %f1, %f1, %f6;
    shfl.sync.bfly.b32 %f6, %f1,  2, 0x1f, 0xffffffff; add.rn.f32 %f1, %f1, %f6;
    shfl.sync.bfly.b32 %f6, %f1,  1, 0x1f, 0xffffffff; add.rn.f32 %f1, %f1, %f6;

    setp.ne.u32 %p2, %r5, 0;
    @%p2 bra L_BGU_NEXT;

    setp.ne.u32 %p3, %r18, 0;
    @%p3 bra L_BGU_GEGLU;

    // SwiGLU: (g / (1 + exp(-g))) * u
    neg.f32 %f12, %f0;
    mul.rn.f32 %f12, %f12, 0f3FB8AA3B;
    ex2.approx.f32 %f12, %f12;
    add.rn.f32 %f12, %f12, 1.0;
    rcp.rn.f32 %f12, %f12;
    mul.rn.f32 %f12, %f0, %f12;
    mul.rn.f32 %f12, %f12, %f1;
    bra L_BGU_STORE;

L_BGU_GEGLU:
    // GeGLU: 0.5 * g * (1 + tanh(sqrt(2/pi) * (g + 0.044715 * g^3))) * u
    mul.rn.f32 %f7, %f0, %f0;
    mul.rn.f32 %f7, %f7, %f0;
    fma.rn.f32 %f8, 0f3D372713, %f7, %f0;
    mul.rn.f32 %f8, %f8, 0f3F4C422A;
    abs.f32 %f9, %f8;
    mul.rn.f32 %f10, %f9, 0fC038AA3B;
    ex2.approx.f32 %f10, %f10;
    sub.rn.f32 %f11, 0f3F800000, %f10;
    add.rn.f32 %f13, 0f3F800000, %f10;
    div.rn.f32 %f14, %f11, %f13;
    setp.lt.f32 %p4, %f8, 0f00000000;
    neg.f32 %f15, %f14;
    selp.f32 %f14, %f15, %f14, %p4;
    add.rn.f32 %f14, %f14, 0f3F800000;
    mul.rn.f32 %f12, %f0, 0f3F000000;
    mul.rn.f32 %f12, %f12, %f14;
    mul.rn.f32 %f12, %f12, %f1;

L_BGU_STORE:
    mul.lo.u32 %r27, %r22, %r17;
    add.u32 %r27, %r27, %r23;
    mul.wide.u32 %rd20, %r27, %r15;
    cvt.u64.u32 %rd21, %r6;
    add.u64 %rd20, %rd20, %rd21;
    shl.b64 %rd20, %rd20, 2;
    add.u64 %rd20, %rd4, %rd20;
    st.global.f32 [%rd20], %f12;

L_BGU_NEXT:
    add.u32 %r20, %r20, 1;
    bra L_BGU_TOK;
L_BGU_EXIT:
    ret;
}

// ============================================================================
// 2. blocks_moe_bf16_down_f32
//    General BF16 MoE Down projection + router weight scaling.
//    Writes d_tmp[(m * top_k + k_slot) * H + row] for blocks_moe_reduce_k_f32.
//    Grid: (ceil(H / 4), num_exp, 1), Block: (128, 1, 1).
// ============================================================================
.visible .entry blocks_moe_bf16_down_f32(
    .param .u64 p_act,
    .param .u64 p_slab,
    .param .u64 p_pairs,
    .param .u64 p_bwts,
    .param .u64 p_cnt,
    .param .u64 p_tmp,
    .param .u64 p_stride,
    .param .u32 p_off_dw,
    .param .u32 p_H,
    .param .u32 p_I,
    .param .u32 p_max_m,
    .param .u32 p_top_k
)
{
    .reg .pred %p<4>;
    .reg .u16 %h<2>;
    .reg .u32 %r<30>;
    .reg .u64 %rd<24>;
    .reg .f32 %f<10>;

    ld.param.u64 %rd4, [p_cnt];
    mov.u32 %r1, %ctaid.y;
    cvt.u64.u32 %rd10, %r1;
    shl.b64 %rd10, %rd10, 2;
    add.u64 %rd10, %rd4, %rd10;
    ld.global.nc.u32 %r2, [%rd10];
    setp.eq.u32 %p0, %r2, 0;
    @%p0 bra L_BDN_EXIT;

    ld.param.u64 %rd0, [p_act];
    ld.param.u64 %rd1, [p_slab];
    ld.param.u64 %rd2, [p_pairs];
    ld.param.u64 %rd3, [p_bwts];
    ld.param.u64 %rd5, [p_tmp];
    ld.param.u64 %rd6, [p_stride];
    ld.param.u32 %r10, [p_off_dw];
    ld.param.u32 %r14, [p_H];
    ld.param.u32 %r15, [p_I];
    ld.param.u32 %r16, [p_max_m];
    ld.param.u32 %r17, [p_top_k];

    mov.u32 %r0, %tid.x;
    shr.u32 %r4, %r0, 5;
    and.b32 %r5, %r0, 31;
    mov.u32 %r6, %ctaid.x;
    shl.b32 %r6, %r6, 2;
    add.u32 %r6, %r6, %r4;
    setp.ge.u32 %p0, %r6, %r14;
    @%p0 bra L_BDN_EXIT;

    cvt.u64.u32 %rd10, %r1;
    mul.lo.u64 %rd10, %rd10, %rd6;
    add.u64 %rd1, %rd1, %rd10;

    mul.wide.u32 %rd14, %r6, %r15;
    shl.b64 %rd14, %rd14, 1;
    cvt.u64.u32 %rd16, %r10; add.u64 %rd16, %rd1, %rd16; add.u64 %rd16, %rd16, %rd14;

    mul.wide.u32 %rd17, %r1, %r16;
    shl.b64 %rd17, %rd17, 2;
    add.u64 %rd18, %rd2, %rd17;
    add.u64 %rd19, %rd3, %rd17;

    mov.u32 %r20, 0;
L_BDN_TOK:
    setp.ge.u32 %p0, %r20, %r2;
    @%p0 bra L_BDN_EXIT;

    cvt.u64.u32 %rd10, %r20;
    shl.b64 %rd10, %rd10, 2;
    add.u64 %rd11, %rd18, %rd10; ld.global.nc.u32 %r21, [%rd11];
    add.u64 %rd11, %rd19, %rd10; ld.global.nc.f32 %f6, [%rd11];
    shr.u32 %r22, %r21, 4;
    and.b32 %r23, %r21, 15;

    mul.lo.u32 %r27, %r22, %r17;
    add.u32 %r27, %r27, %r23;
    mul.wide.u32 %rd20, %r27, %r15;
    shl.b64 %rd20, %rd20, 2;
    add.u64 %rd20, %rd0, %rd20;

    mov.f32 %f0, 0.0;
    mov.u32 %r24, %r5;
L_BDN_K:
    setp.ge.u32 %p1, %r24, %r15;
    @%p1 bra L_BDN_RED;

    cvt.u64.u32 %rd11, %r24;
    shl.b64 %rd12, %rd11, 2;
    add.u64 %rd12, %rd20, %rd12;
    ld.global.nc.f32 %f2, [%rd12];

    shl.b64 %rd13, %rd11, 1;
    add.u64 %rd12, %rd16, %rd13;
    ld.global.nc.u16 %h0, [%rd12];
    cvt.u32.u16 %r25, %h0;
    shl.b32 %r25, %r25, 16;
    mov.b32 %f3, %r25;

    fma.rn.f32 %f0, %f3, %f2, %f0;
    add.u32 %r24, %r24, 32;
    bra L_BDN_K;

L_BDN_RED:
    shfl.sync.bfly.b32 %f4, %f0, 16, 0x1f, 0xffffffff; add.rn.f32 %f0, %f0, %f4;
    shfl.sync.bfly.b32 %f4, %f0,  8, 0x1f, 0xffffffff; add.rn.f32 %f0, %f0, %f4;
    shfl.sync.bfly.b32 %f4, %f0,  4, 0x1f, 0xffffffff; add.rn.f32 %f0, %f0, %f4;
    shfl.sync.bfly.b32 %f4, %f0,  2, 0x1f, 0xffffffff; add.rn.f32 %f0, %f0, %f4;
    shfl.sync.bfly.b32 %f4, %f0,  1, 0x1f, 0xffffffff; add.rn.f32 %f0, %f0, %f4;

    setp.ne.u32 %p2, %r5, 0;
    @%p2 bra L_BDN_NEXT;

    mul.rn.f32 %f0, %f0, %f6;
    mul.wide.u32 %rd21, %r27, %r14;
    cvt.u64.u32 %rd22, %r6;
    add.u64 %rd21, %rd21, %rd22;
    shl.b64 %rd21, %rd21, 2;
    add.u64 %rd21, %rd5, %rd21;
    st.global.f32 [%rd21], %f0;

L_BDN_NEXT:
    add.u32 %r20, %r20, 1;
    bra L_BDN_TOK;
L_BDN_EXIT:
    ret;
}

// ============================================================================
// 3. blocks_moe_fp8_b128_gu_f32
//    General FP8-E4M3FN block-128 MoE Gate+Up+(SwiGLU|GeGLU).
//    Scale tensor layout: [ceil(I/128), ceil(H/128)] F32.
//    Grid: (ceil(I / 4), num_exp, 1), Block: (128, 1, 1), 1024 B SMEM.
// ============================================================================
.visible .entry blocks_moe_fp8_b128_gu_f32(
    .param .u64 p_x,
    .param .u64 p_slab,
    .param .u64 p_e4m3_lut,
    .param .u64 p_pairs,
    .param .u64 p_cnt,
    .param .u64 p_act,
    .param .u64 p_stride,
    .param .u32 p_off_gw,
    .param .u32 p_off_gs,
    .param .u32 p_off_uw,
    .param .u32 p_off_us,
    .param .u32 p_H,
    .param .u32 p_I,
    .param .u32 p_max_m,
    .param .u32 p_top_k,
    .param .u32 p_is_geglu
)
{
    .shared .align 4 .f32 s_e4m3[256];

    .reg .pred %p<6>;
    .reg .u32 %r<36>;
    .reg .u64 %rd<28>;
    .reg .f32 %f<20>;

    ld.param.u64 %rd4, [p_cnt];
    mov.u32 %r1, %ctaid.y;
    cvt.u64.u32 %rd10, %r1;
    shl.b64 %rd10, %rd10, 2;
    add.u64 %rd10, %rd4, %rd10;
    ld.global.nc.u32 %r2, [%rd10];
    setp.eq.u32 %p0, %r2, 0;
    @%p0 bra L_FGU_EXIT;

    ld.param.u64 %rd2, [p_e4m3_lut];
    mov.u32 %r0, %tid.x;
    cvt.u64.u32 %rd10, %r0;
    shl.b64 %rd10, %rd10, 2;
    add.u64 %rd11, %rd2, %rd10;
    ld.global.nc.f32 %f0, [%rd11];
    ld.global.nc.f32 %f1, [%rd11 + 512];
    mov.u64 %rd12, s_e4m3;
    add.u64 %rd12, %rd12, %rd10;
    st.shared.f32 [%rd12], %f0;
    st.shared.f32 [%rd12 + 512], %f1;
    bar.sync 0;

    ld.param.u64 %rd0, [p_x];
    ld.param.u64 %rd1, [p_slab];
    ld.param.u64 %rd3, [p_pairs];
    ld.param.u64 %rd5, [p_act];
    ld.param.u64 %rd6, [p_stride];
    ld.param.u32 %r10, [p_off_gw];
    ld.param.u32 %r11, [p_off_gs];
    ld.param.u32 %r12, [p_off_uw];
    ld.param.u32 %r13, [p_off_us];
    ld.param.u32 %r14, [p_H];
    ld.param.u32 %r15, [p_I];
    ld.param.u32 %r16, [p_max_m];
    ld.param.u32 %r17, [p_top_k];
    ld.param.u32 %r18, [p_is_geglu];

    shr.u32 %r4, %r0, 5;
    and.b32 %r5, %r0, 31;
    mov.u32 %r6, %ctaid.x;
    shl.b32 %r6, %r6, 2;
    add.u32 %r6, %r6, %r4;
    setp.ge.u32 %p0, %r6, %r15;
    @%p0 bra L_FGU_EXIT;

    cvt.u64.u32 %rd10, %r1;
    mul.lo.u64 %rd10, %rd10, %rd6;
    add.u64 %rd1, %rd1, %rd10;

    mul.wide.u32 %rd14, %r6, %r14;
    cvt.u64.u32 %rd16, %r10; add.u64 %rd16, %rd1, %rd16; add.u64 %rd16, %rd16, %rd14;
    cvt.u64.u32 %rd18, %r12; add.u64 %rd18, %rd1, %rd18; add.u64 %rd18, %rd18, %rd14;

    shr.u32 %r7, %r6, 7;
    add.u32 %r8, %r14, 127;
    shr.u32 %r8, %r8, 7;
    mul.wide.u32 %rd15, %r7, %r8;
    shl.b64 %rd15, %rd15, 2;
    cvt.u64.u32 %rd17, %r11; add.u64 %rd17, %rd1, %rd17; add.u64 %rd17, %rd17, %rd15;
    cvt.u64.u32 %rd19, %r13; add.u64 %rd19, %rd1, %rd19; add.u64 %rd19, %rd19, %rd15;

    mul.wide.u32 %rd20, %r1, %r16;
    shl.b64 %rd20, %rd20, 2;
    add.u64 %rd20, %rd3, %rd20;

    mov.u32 %r20, 0;
L_FGU_TOK:
    setp.ge.u32 %p0, %r20, %r2;
    @%p0 bra L_FGU_EXIT;

    cvt.u64.u32 %rd10, %r20;
    shl.b64 %rd10, %rd10, 2;
    add.u64 %rd10, %rd20, %rd10;
    ld.global.nc.u32 %r21, [%rd10];
    shr.u32 %r22, %r21, 4;
    and.b32 %r23, %r21, 15;

    mul.wide.u32 %rd21, %r22, %r14;
    shl.b64 %rd21, %rd21, 2;
    add.u64 %rd21, %rd0, %rd21;

    mov.f32 %f0, 0.0;
    mov.f32 %f1, 0.0;
    mov.u32 %r24, %r5;
L_FGU_K:
    setp.ge.u32 %p1, %r24, %r14;
    @%p1 bra L_FGU_RED;

    cvt.u64.u32 %rd11, %r24;
    shl.b64 %rd12, %rd11, 2;
    add.u64 %rd12, %rd21, %rd12;
    ld.global.nc.f32 %f2, [%rd12];

    shr.u32 %r25, %r24, 7;
    cvt.u64.u32 %rd22, %r25;
    shl.b64 %rd22, %rd22, 2;
    add.u64 %rd12, %rd17, %rd22; ld.global.nc.f32 %f3, [%rd12];
    add.u64 %rd12, %rd19, %rd22; ld.global.nc.f32 %f4, [%rd12];

    add.u64 %rd12, %rd16, %rd11; ld.global.nc.u8 %r26, [%rd12];
    mov.u64 %rd13, s_e4m3; cvt.u64.u32 %rd23, %r26; shl.b64 %rd23, %rd23, 2; add.u64 %rd13, %rd13, %rd23;
    ld.shared.f32 %f5, [%rd13];
    mul.rn.f32 %f5, %f5, %f3;
    fma.rn.f32 %f0, %f5, %f2, %f0;

    add.u64 %rd12, %rd18, %rd11; ld.global.nc.u8 %r27, [%rd12];
    mov.u64 %rd13, s_e4m3; cvt.u64.u32 %rd23, %r27; shl.b64 %rd23, %rd23, 2; add.u64 %rd13, %rd13, %rd23;
    ld.shared.f32 %f6, [%rd13];
    mul.rn.f32 %f6, %f6, %f4;
    fma.rn.f32 %f1, %f6, %f2, %f1;

    add.u32 %r24, %r24, 32;
    bra L_FGU_K;

L_FGU_RED:
    shfl.sync.bfly.b32 %f7, %f0, 16, 0x1f, 0xffffffff; add.rn.f32 %f0, %f0, %f7;
    shfl.sync.bfly.b32 %f7, %f0,  8, 0x1f, 0xffffffff; add.rn.f32 %f0, %f0, %f7;
    shfl.sync.bfly.b32 %f7, %f0,  4, 0x1f, 0xffffffff; add.rn.f32 %f0, %f0, %f7;
    shfl.sync.bfly.b32 %f7, %f0,  2, 0x1f, 0xffffffff; add.rn.f32 %f0, %f0, %f7;
    shfl.sync.bfly.b32 %f7, %f0,  1, 0x1f, 0xffffffff; add.rn.f32 %f0, %f0, %f7;

    shfl.sync.bfly.b32 %f8, %f1, 16, 0x1f, 0xffffffff; add.rn.f32 %f1, %f1, %f8;
    shfl.sync.bfly.b32 %f8, %f1,  8, 0x1f, 0xffffffff; add.rn.f32 %f1, %f1, %f8;
    shfl.sync.bfly.b32 %f8, %f1,  4, 0x1f, 0xffffffff; add.rn.f32 %f1, %f1, %f8;
    shfl.sync.bfly.b32 %f8, %f1,  2, 0x1f, 0xffffffff; add.rn.f32 %f1, %f1, %f8;
    shfl.sync.bfly.b32 %f8, %f1,  1, 0x1f, 0xffffffff; add.rn.f32 %f1, %f1, %f8;

    setp.ne.u32 %p2, %r5, 0;
    @%p2 bra L_FGU_NEXT;

    setp.ne.u32 %p3, %r18, 0;
    @%p3 bra L_FGU_GEGLU;

    neg.f32 %f12, %f0;
    mul.rn.f32 %f12, %f12, 0f3FB8AA3B;
    ex2.approx.f32 %f12, %f12;
    add.rn.f32 %f12, %f12, 1.0;
    rcp.rn.f32 %f12, %f12;
    mul.rn.f32 %f12, %f0, %f12;
    mul.rn.f32 %f12, %f12, %f1;
    bra L_FGU_STORE;

L_FGU_GEGLU:
    mul.rn.f32 %f7, %f0, %f0;
    mul.rn.f32 %f7, %f7, %f0;
    fma.rn.f32 %f8, 0f3D372713, %f7, %f0;
    mul.rn.f32 %f8, %f8, 0f3F4C422A;
    abs.f32 %f9, %f8;
    mul.rn.f32 %f10, %f9, 0fC038AA3B;
    ex2.approx.f32 %f10, %f10;
    sub.rn.f32 %f11, 0f3F800000, %f10;
    add.rn.f32 %f13, 0f3F800000, %f10;
    div.rn.f32 %f14, %f11, %f13;
    setp.lt.f32 %p4, %f8, 0f00000000;
    neg.f32 %f15, %f14;
    selp.f32 %f14, %f15, %f14, %p4;
    add.rn.f32 %f14, %f14, 0f3F800000;
    mul.rn.f32 %f12, %f0, 0f3F000000;
    mul.rn.f32 %f12, %f12, %f14;
    mul.rn.f32 %f12, %f12, %f1;

L_FGU_STORE:
    mul.lo.u32 %r28, %r22, %r17;
    add.u32 %r28, %r28, %r23;
    mul.wide.u32 %rd24, %r28, %r15;
    cvt.u64.u32 %rd25, %r6;
    add.u64 %rd24, %rd24, %rd25;
    shl.b64 %rd24, %rd24, 2;
    add.u64 %rd24, %rd5, %rd24;
    st.global.f32 [%rd24], %f12;

L_FGU_NEXT:
    add.u32 %r20, %r20, 1;
    bra L_FGU_TOK;
L_FGU_EXIT:
    ret;
}

// ============================================================================
// 4. blocks_moe_fp8_b128_down_f32
//    General FP8-E4M3FN block-128 MoE Down projection + router weight scaling.
//    Scale tensor layout: [ceil(H/128), ceil(I/128)] F32.
//    Grid: (ceil(H / 4), num_exp, 1), Block: (128, 1, 1), 1024 B SMEM.
// ============================================================================
.visible .entry blocks_moe_fp8_b128_down_f32(
    .param .u64 p_act,
    .param .u64 p_slab,
    .param .u64 p_e4m3_lut,
    .param .u64 p_pairs,
    .param .u64 p_bwts,
    .param .u64 p_cnt,
    .param .u64 p_tmp,
    .param .u64 p_stride,
    .param .u32 p_off_dw,
    .param .u32 p_off_ds,
    .param .u32 p_H,
    .param .u32 p_I,
    .param .u32 p_max_m,
    .param .u32 p_top_k
)
{
    .shared .align 4 .f32 s_e4m3[256];

    .reg .pred %p<4>;
    .reg .u32 %r<32>;
    .reg .u64 %rd<26>;
    .reg .f32 %f<12>;

    ld.param.u64 %rd5, [p_cnt];
    mov.u32 %r1, %ctaid.y;
    cvt.u64.u32 %rd10, %r1;
    shl.b64 %rd10, %rd10, 2;
    add.u64 %rd10, %rd5, %rd10;
    ld.global.nc.u32 %r2, [%rd10];
    setp.eq.u32 %p0, %r2, 0;
    @%p0 bra L_FDN_EXIT;

    ld.param.u64 %rd2, [p_e4m3_lut];
    mov.u32 %r0, %tid.x;
    cvt.u64.u32 %rd10, %r0;
    shl.b64 %rd10, %rd10, 2;
    add.u64 %rd11, %rd2, %rd10;
    ld.global.nc.f32 %f0, [%rd11];
    ld.global.nc.f32 %f1, [%rd11 + 512];
    mov.u64 %rd12, s_e4m3;
    add.u64 %rd12, %rd12, %rd10;
    st.shared.f32 [%rd12], %f0;
    st.shared.f32 [%rd12 + 512], %f1;
    bar.sync 0;

    ld.param.u64 %rd0, [p_act];
    ld.param.u64 %rd1, [p_slab];
    ld.param.u64 %rd3, [p_pairs];
    ld.param.u64 %rd4, [p_bwts];
    ld.param.u64 %rd6, [p_tmp];
    ld.param.u64 %rd7, [p_stride];
    ld.param.u32 %r10, [p_off_dw];
    ld.param.u32 %r11, [p_off_ds];
    ld.param.u32 %r14, [p_H];
    ld.param.u32 %r15, [p_I];
    ld.param.u32 %r16, [p_max_m];
    ld.param.u32 %r17, [p_top_k];

    shr.u32 %r4, %r0, 5;
    and.b32 %r5, %r0, 31;
    mov.u32 %r6, %ctaid.x;
    shl.b32 %r6, %r6, 2;
    add.u32 %r6, %r6, %r4;
    setp.ge.u32 %p0, %r6, %r14;
    @%p0 bra L_FDN_EXIT;

    cvt.u64.u32 %rd10, %r1;
    mul.lo.u64 %rd10, %rd10, %rd7;
    add.u64 %rd1, %rd1, %rd10;

    mul.wide.u32 %rd14, %r6, %r15;
    cvt.u64.u32 %rd16, %r10; add.u64 %rd16, %rd1, %rd16; add.u64 %rd16, %rd16, %rd14;

    shr.u32 %r7, %r6, 7;
    add.u32 %r8, %r15, 127;
    shr.u32 %r8, %r8, 7;
    mul.wide.u32 %rd15, %r7, %r8;
    shl.b64 %rd15, %rd15, 2;
    cvt.u64.u32 %rd17, %r11; add.u64 %rd17, %rd1, %rd17; add.u64 %rd17, %rd17, %rd15;

    mul.wide.u32 %rd18, %r1, %r16;
    shl.b64 %rd18, %rd18, 2;
    add.u64 %rd19, %rd3, %rd18;
    add.u64 %rd20, %rd4, %rd18;

    mov.u32 %r20, 0;
L_FDN_TOK:
    setp.ge.u32 %p0, %r20, %r2;
    @%p0 bra L_FDN_EXIT;

    cvt.u64.u32 %rd10, %r20;
    shl.b64 %rd10, %rd10, 2;
    add.u64 %rd11, %rd19, %rd10; ld.global.nc.u32 %r21, [%rd11];
    add.u64 %rd11, %rd20, %rd10; ld.global.nc.f32 %f7, [%rd11];
    shr.u32 %r22, %r21, 4;
    and.b32 %r23, %r21, 15;

    mul.lo.u32 %r27, %r22, %r17;
    add.u32 %r27, %r27, %r23;
    mul.wide.u32 %rd21, %r27, %r15;
    shl.b64 %rd21, %rd21, 2;
    add.u64 %rd21, %rd0, %rd21;

    mov.f32 %f0, 0.0;
    mov.u32 %r24, %r5;
L_FDN_K:
    setp.ge.u32 %p1, %r24, %r15;
    @%p1 bra L_FDN_RED;

    cvt.u64.u32 %rd11, %r24;
    shl.b64 %rd12, %rd11, 2;
    add.u64 %rd12, %rd21, %rd12;
    ld.global.nc.f32 %f2, [%rd12];

    shr.u32 %r25, %r24, 7;
    cvt.u64.u32 %rd22, %r25;
    shl.b64 %rd22, %rd22, 2;
    add.u64 %rd12, %rd17, %rd22; ld.global.nc.f32 %f3, [%rd12];

    add.u64 %rd12, %rd16, %rd11; ld.global.nc.u8 %r26, [%rd12];
    mov.u64 %rd13, s_e4m3; cvt.u64.u32 %rd23, %r26; shl.b64 %rd23, %rd23, 2; add.u64 %rd13, %rd13, %rd23;
    ld.shared.f32 %f4, [%rd13];
    mul.rn.f32 %f4, %f4, %f3;
    fma.rn.f32 %f0, %f4, %f2, %f0;

    add.u32 %r24, %r24, 32;
    bra L_FDN_K;

L_FDN_RED:
    shfl.sync.bfly.b32 %f5, %f0, 16, 0x1f, 0xffffffff; add.rn.f32 %f0, %f0, %f5;
    shfl.sync.bfly.b32 %f5, %f0,  8, 0x1f, 0xffffffff; add.rn.f32 %f0, %f0, %f5;
    shfl.sync.bfly.b32 %f5, %f0,  4, 0x1f, 0xffffffff; add.rn.f32 %f0, %f0, %f5;
    shfl.sync.bfly.b32 %f5, %f0,  2, 0x1f, 0xffffffff; add.rn.f32 %f0, %f0, %f5;
    shfl.sync.bfly.b32 %f5, %f0,  1, 0x1f, 0xffffffff; add.rn.f32 %f0, %f0, %f5;

    setp.ne.u32 %p2, %r5, 0;
    @%p2 bra L_FDN_NEXT;

    mul.rn.f32 %f0, %f0, %f7;
    mul.wide.u32 %rd24, %r27, %r14;
    cvt.u64.u32 %rd25, %r6;
    add.u64 %rd24, %rd24, %rd25;
    shl.b64 %rd24, %rd24, 2;
    add.u64 %rd24, %rd6, %rd24;
    st.global.f32 [%rd24], %f0;

L_FDN_NEXT:
    add.u32 %r20, %r20, 1;
    bra L_FDN_TOK;
L_FDN_EXIT:
    ret;
}

// ============================================================================
// 5. blocks_moe_sigmoid_scale_add_f32
//    Grid: (ceil(H / 128), M, 1), Block: (128, 1, 1)
//    y[m, c] += sigmoid(gate[m]) * shared[m, c]
// ============================================================================
.visible .entry blocks_moe_sigmoid_scale_add_f32(
    .param .u64 p_shared,
    .param .u64 p_gate,
    .param .u64 p_y,
    .param .u32 p_H
)
{
    .reg .pred %p<2>;
    .reg .u32 %r<6>;
    .reg .u64 %rd<8>;
    .reg .f32 %f<5>;

    ld.param.u64 %rd0, [p_shared];
    ld.param.u64 %rd1, [p_gate];
    ld.param.u64 %rd2, [p_y];
    ld.param.u32 %r0, [p_H];

    mov.u32 %r1, %ctaid.x;
    shl.b32 %r1, %r1, 7;
    mov.u32 %r2, %tid.x;
    add.u32 %r1, %r1, %r2;
    setp.ge.u32 %p0, %r1, %r0;
    @%p0 bra L_SSA_EXIT;

    mov.u32 %r3, %ctaid.y;
    cvt.u64.u32 %rd3, %r3;
    shl.b64 %rd3, %rd3, 2;
    add.u64 %rd3, %rd1, %rd3;
    ld.global.nc.f32 %f0, [%rd3];
    neg.f32 %f0, %f0;
    mul.rn.f32 %f0, %f0, 0f3FB8AA3B;
    ex2.approx.f32 %f0, %f0;
    add.rn.f32 %f0, %f0, 1.0;
    rcp.rn.f32 %f0, %f0;

    mul.wide.u32 %rd4, %r3, %r0;
    cvt.u64.u32 %rd5, %r1;
    add.u64 %rd4, %rd4, %rd5;
    shl.b64 %rd4, %rd4, 2;
    add.u64 %rd6, %rd0, %rd4;
    add.u64 %rd7, %rd2, %rd4;
    ld.global.nc.f32 %f1, [%rd6];
    ld.global.f32 %f2, [%rd7];
    fma.rn.f32 %f2, %f1, %f0, %f2;
    st.global.f32 [%rd7], %f2;
L_SSA_EXIT:
    ret;
}
"#;
