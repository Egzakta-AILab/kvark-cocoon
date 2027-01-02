//! Hand-crafted NVIDIA PTX 8.4 (`sm_89+`: Ada, Hopper H200 `sm_90`, Blackwell RTX PRO 6000 `sm_120`)
//! and PTX 8.7 (`sm_120a` native MXFP4) Kernels for Official `DeepSeek-V4.1-Flash-1214`
//! (`MXFP4 E2M1+UE8M0` + `FP8 E4M3 32x32 UE8M0` + `FP4 CSA2 KV 890 B/tok`).
//!
//! Brand-new isolated PTX module — leaves all Wave 1 frozen PTX hashes untouched.
//!
//! Guarantees:
//! - Pure ASCII PTX, explicit `.rn` rounding, zero external libraries.
//! - 0-ULP batch invariance (`M = 1..=256`): unified 4-warp Split-K4 `m16n8k32` Tensor Core
//!   formulation with canonical binary-tree reduction `(w0+w1)+(w2+w3)` — identical instruction
//!   stream for every `(m, n)` regardless of batch size `M`.
//! - 0-ULP EP invariance (`EP = 1, 2, 4, 8`): routed experts write to disjoint `[m, slot, dim]`
//!   buffers followed by canonical `reduce6` / `reduce3` + shared expert add.
//! - Zero-branch 10-instruction `prmt.b32` E2M1x8 -> E4M3x8 register unpack on `sm_89`/`sm_90`,
//!   plus native `mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::2X.m16n8k64` on `sm_120a`.

/// Compact 64-byte task descriptor for one active routed MXFP4 expert in a batched forward pass.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct Dsv41Mxfp4ExpertTask {
    pub d_w1_q: u64,   // +0:  [inter, dim/2] I8 packed E2M1
    pub d_w1_s: u64,   // +8:  [inter, dim/32] F8_E8M0
    pub d_w3_q: u64,   // +16: [inter, dim/2] I8 packed E2M1
    pub d_w3_s: u64,   // +24: [inter, dim/32] F8_E8M0
    pub d_w2_q: u64,   // +32: [dim, inter/2] I8 packed E2M1
    pub d_w2_s: u64,   // +40: [dim, inter/32] F8_E8M0
    pub pair_off: u32, // +48: starting index in flat routed-pair arrays
    pub pair_cnt: u32, // +52: number of tokens assigned to this expert
    pub _pad0: u32,    // +56
    pub _pad1: u32,    // +60
}

/// Core `sm_89+` (H200 `sm_90`, RTX PRO 6000 `sm_120`, Ada `sm_89`) PTX 8.4 kernels for
/// official `DeepSeek-V4.1-Flash-1214` (`MXFP4` + `FP8 32x32 UE8M0` + `FP4 CSA2 KV`).
pub const COCOON_NV_DSV41_MXFP4_PTX: &str = r#"
.version 8.4
.target sm_89
.address_size 64

// ============================================================================
// Helper macro patterns documented inline:
// - UE8M0 byte (%ru) -> f32 (%fs):
//     setp.eq.u32 %pu, %ru, 0;
//     shl.b32 %rt, %ru, 23;
//     selp.u32 %rt, 0x00400000, %rt, %pu;
//     mov.b32 %fs, %rt;
// - E2M1x8 (%raw32) -> exact E4M3x8 (%o0, %o1) in 10 instructions:
//     and.b32 %t0, %raw32, 0x7777;
//     prmt.b32 %m0, 0x3C383000, 0x4C484440, %t0;
//     shr.u32 %t1, %raw32, 16; and.b32 %t1, %t1, 0x7777;
//     prmt.b32 %m1, 0x3C383000, 0x4C484440, %t1;
//     shl.b32 %se, %raw32, 4; and.b32 %se, %se, 0x80808080;
//     and.b32 %so, %raw32, 0x80808080;
//     prmt.b32 %sg0, %se, %so, 0x5140;
//     prmt.b32 %sg1, %se, %so, 0x7362;
//     or.b32 %o0, %m0, %sg0; or.b32 %o1, %m1, %sg1;
// ============================================================================

// ============================================================================
// 1. dsv41_mxfp4_quant_act_b32_ue8m0
//    Dynamic 1x32 FP8 E4M3 + UE8M0 activation quantization (exact kernel.py match).
//    grid = (K/32, M, 1), block = (32, 1, 1).
// ============================================================================
.visible .entry dsv41_mxfp4_quant_act_b32_ue8m0(
    .param .u64 p_x,
    .param .u64 p_yq,
    .param .u64 p_ys,
    .param .u32 p_m,
    .param .u32 p_k
)
{
    .reg .pred %p<4>;
    .reg .b16  %he<2>;
    .reg .u32  %r<16>;
    .reg .u64  %rd<10>;
    .reg .f32  %f<10>;

    ld.param.u64 %rd0, [p_x];
    ld.param.u64 %rd1, [p_yq];
    ld.param.u64 %rd2, [p_ys];
    ld.param.u32 %r0,  [p_m];
    ld.param.u32 %r1,  [p_k];

    mov.u32 %r2, %ctaid.x;          // blk in 0..K/32
    mov.u32 %r3, %ctaid.y;          // row m in 0..M
    mov.u32 %r4, %tid.x;            // lane 0..31
    setp.ge.u32 %p0, %r3, %r0;
    @%p0 bra L_QA_RET;

    shl.b32 %r5, %r2, 5;            // blk * 32
    add.u32 %r6, %r5, %r4;          // col = blk*32 + lane
    mul.wide.u32 %rd3, %r3, %r1;
    cvt.u64.u32 %rd4, %r6;
    add.u64 %rd5, %rd3, %rd4;
    shl.b64 %rd6, %rd5, 2;
    add.u64 %rd6, %rd0, %rd6;
    ld.global.nc.f32 %f0, [%rd6];

    abs.f32 %f1, %f0;
    max.f32 %f1, %f1, 0f38D1B717;   // 1e-4f32
    shfl.sync.bfly.b32 %f2, %f1, 16, 0x1f, 0xffffffff; max.f32 %f1, %f1, %f2;
    shfl.sync.bfly.b32 %f2, %f1,  8, 0x1f, 0xffffffff; max.f32 %f1, %f1, %f2;
    shfl.sync.bfly.b32 %f2, %f1,  4, 0x1f, 0xffffffff; max.f32 %f1, %f1, %f2;
    shfl.sync.bfly.b32 %f2, %f1,  2, 0x1f, 0xffffffff; max.f32 %f1, %f1, %f2;
    shfl.sync.bfly.b32 %f2, %f1,  1, 0x1f, 0xffffffff; max.f32 %f1, %f1, %f2;

    // fast_round_scale(amax, 1/448)
    mul.rn.f32 %f3, %f1, 0f3B124925;        // amax / 448.0
    mov.b32 %r7, %f3;
    shr.u32 %r8, %r7, 23; and.b32 %r8, %r8, 0xFF;
    and.b32 %r9, %r7, 0x007FFFFF;
    setp.ne.u32 %p1, %r9, 0;
    selp.u32 %r10, 1, 0, %p1;
    add.u32 %r8, %r8, %r10;                 // ue8m0_byte = exp + (man!=0)
    max.u32 %r8, %r8, 1;
    min.u32 %r8, %r8, 253;
    // scale_f32 = 2^(r8 - 127), inv_scale_f32 = 2^(127 - r8)
    sub.u32 %r11, 254, %r8;
    shl.b32 %r11, %r11, 23;
    mov.b32 %f4, %r11;                      // inv_scale_f32
    mul.rn.f32 %f5, %f0, %f4;
    min.f32 %f5, %f5, 0f43E00000;           // +448.0
    max.f32 %f5, %f5, 0fC3E00000;           // -448.0
    cvt.rn.satfinite.e4m3x2.f32 %he0, %f5, %f5;
    cvt.u32.u16 %r12, %he0;
    and.b32 %r12, %r12, 0xFF;
    add.u64 %rd7, %rd1, %rd5;
    st.global.u8 [%rd7], %r12;

    setp.eq.u32 %p2, %r4, 0;
    @!%p2 bra L_QA_RET;
    shr.u32 %r13, %r1, 5;                   // K / 32
    mul.wide.u32 %rd8, %r3, %r13;
    cvt.u64.u32 %rd9, %r2;
    add.u64 %rd8, %rd8, %rd9;
    add.u64 %rd8, %rd2, %rd8;
    st.global.u8 [%rd8], %r8;

L_QA_RET:
    ret;
}

// ============================================================================
// 2. dsv41_mxfp4_act_quant_inplace_b32_ue8m0
//    In-place f32 -> FP8 E4M3 (b32 UE8M0) -> f32 (window KV & post-attn o).
//    grid = (K/32, M, 1), block = (32, 1, 1).
// ============================================================================
.visible .entry dsv41_mxfp4_act_quant_inplace_b32_ue8m0(
    .param .u64 p_x,
    .param .u32 p_m,
    .param .u32 p_k
)
{
    .reg .pred %p<4>;
    .reg .b16  %he0;
    .reg .b32  %hf0;
    .reg .f16  %h0, %h1;
    .reg .u32  %r<14>;
    .reg .u64  %rd<8>;
    .reg .f32  %f<10>;

    ld.param.u64 %rd0, [p_x];
    ld.param.u32 %r0,  [p_m];
    ld.param.u32 %r1,  [p_k];
    mov.u32 %r2, %ctaid.x;
    mov.u32 %r3, %ctaid.y;
    mov.u32 %r4, %tid.x;
    setp.ge.u32 %p0, %r3, %r0;
    @%p0 bra L_QAI_RET;

    shl.b32 %r5, %r2, 5;
    add.u32 %r6, %r5, %r4;
    mul.wide.u32 %rd3, %r3, %r1;
    cvt.u64.u32 %rd4, %r6;
    add.u64 %rd5, %rd3, %rd4;
    shl.b64 %rd5, %rd5, 2;
    add.u64 %rd5, %rd0, %rd5;
    ld.global.f32 %f0, [%rd5];

    abs.f32 %f1, %f0;
    max.f32 %f1, %f1, 0f38D1B717;
    shfl.sync.bfly.b32 %f2, %f1, 16, 0x1f, 0xffffffff; max.f32 %f1, %f1, %f2;
    shfl.sync.bfly.b32 %f2, %f1,  8, 0x1f, 0xffffffff; max.f32 %f1, %f1, %f2;
    shfl.sync.bfly.b32 %f2, %f1,  4, 0x1f, 0xffffffff; max.f32 %f1, %f1, %f2;
    shfl.sync.bfly.b32 %f2, %f1,  2, 0x1f, 0xffffffff; max.f32 %f1, %f1, %f2;
    shfl.sync.bfly.b32 %f2, %f1,  1, 0x1f, 0xffffffff; max.f32 %f1, %f1, %f2;

    mul.rn.f32 %f3, %f1, 0f3B124925;
    mov.b32 %r7, %f3;
    shr.u32 %r8, %r7, 23; and.b32 %r8, %r8, 0xFF;
    and.b32 %r9, %r7, 0x007FFFFF;
    setp.ne.u32 %p1, %r9, 0;
    selp.u32 %r10, 1, 0, %p1;
    add.u32 %r8, %r8, %r10;
    max.u32 %r8, %r8, 1;
    min.u32 %r8, %r8, 253;
    shl.b32 %r11, %r8, 23; mov.b32 %f6, %r11;        // scale_f32
    sub.u32 %r12, 254, %r8; shl.b32 %r12, %r12, 23; mov.b32 %f4, %r12; // inv_scale
    mul.rn.f32 %f5, %f0, %f4;
    min.f32 %f5, %f5, 0f43E00000;
    max.f32 %f5, %f5, 0fC3E00000;
    cvt.rn.satfinite.e4m3x2.f32 %he0, %f5, %f5;
    cvt.rn.f16x2.e4m3x2 %hf0, %he0;
    mov.b32 {%h0, %h1}, %hf0;
    cvt.f32.f16 %f7, %h0;
    mul.rn.f32 %f7, %f7, %f6;
    st.global.f32 [%rd5], %f7;

L_QAI_RET:
    ret;
}

// ============================================================================
// 3. dsv41_mxfp4_fp4_pack_b16_e4m3
//    Packs 16-element groups into exact compressed KV (FP4 E2M1 + E4M3 scale).
//    grid = (dim/16, M, 1), block = (16, 1, 1).
// ============================================================================
.visible .entry dsv41_mxfp4_fp4_pack_b16_e4m3(
    .param .u64 p_x,
    .param .u64 p_pk,
    .param .u64 p_sc,
    .param .u32 p_m,
    .param .u32 p_dim
)
{
    .shared .align 4 .u32 s_nib[16];
    .reg .pred %p<12>;
    .reg .b16  %he0;
    .reg .b32  %hf0;
    .reg .f16  %h0, %h1;
    .reg .u32  %r<16>;
    .reg .u64  %rd<10>;
    .reg .f32  %f<12>;

    ld.param.u64 %rd0, [p_x];
    ld.param.u64 %rd1, [p_pk];
    ld.param.u64 %rd2, [p_sc];
    ld.param.u32 %r0,  [p_m];
    ld.param.u32 %r1,  [p_dim];
    mov.u32 %r2, %ctaid.x;          // blk in 0..dim/16
    mov.u32 %r3, %ctaid.y;          // row m
    mov.u32 %r4, %tid.x;            // lane 0..15
    setp.ge.u32 %p0, %r3, %r0;
    @%p0 bra L_F4P_RET;

    shl.b32 %r5, %r2, 4;
    add.u32 %r6, %r5, %r4;
    mul.wide.u32 %rd3, %r3, %r1;
    cvt.u64.u32 %rd4, %r6;
    add.u64 %rd5, %rd3, %rd4;
    shl.b64 %rd5, %rd5, 2;
    add.u64 %rd5, %rd0, %rd5;
    ld.global.nc.f32 %f0, [%rd5];

    abs.f32 %f1, %f0;
    max.f32 %f1, %f1, 0f3C400000;   // 6 * 2^-9 = 0.01171875
    shfl.sync.bfly.b32 %f2, %f1, 8, 0x1f, 0x0000ffff; max.f32 %f1, %f1, %f2;
    shfl.sync.bfly.b32 %f2, %f1, 4, 0x1f, 0x0000ffff; max.f32 %f1, %f1, %f2;
    shfl.sync.bfly.b32 %f2, %f1, 2, 0x1f, 0x0000ffff; max.f32 %f1, %f1, %f2;
    shfl.sync.bfly.b32 %f2, %f1, 1, 0x1f, 0x0000ffff; max.f32 %f1, %f1, %f2;

    mul.rn.f32 %f3, %f1, 0f3E2AAAAB; // amax / 6.0
    cvt.rn.satfinite.e4m3x2.f32 %he0, %f3, %f3;
    cvt.rn.f16x2.e4m3x2 %hf0, %he0;
    mov.b32 {%h0, %h1}, %hf0;
    cvt.f32.f16 %f4, %h0;           // quantized E4M3 scale as f32
    div.rn.f32 %f5, %f0, %f4;
    // Exact tie-to-even E2M1 quantization of %f5
    mov.b32 %r7, %f5;
    shr.u32 %r8, %r7, 28; and.b32 %r8, %r8, 8; // sign bit at bit 3
    abs.f32 %f6, %f5;
    setp.le.f32 %p1, %f6, 0f3E800000; // <= 0.25 -> 0
    setp.lt.f32 %p2, %f6, 0f3F400000; // <  0.75 -> 1
    setp.le.f32 %p3, %f6, 0f3FA00000; // <= 1.25 -> 2
    setp.lt.f32 %p4, %f6, 0f3FE00000; // <  1.75 -> 3
    setp.le.f32 %p5, %f6, 0f40200000; // <= 2.50 -> 4
    setp.lt.f32 %p6, %f6, 0f40600000; // <  3.50 -> 5
    setp.le.f32 %p7, %f6, 0f40A00000; // <= 5.00 -> 6
    mov.u32 %r9, 7;
    selp.u32 %r9, 6, %r9, %p7;
    selp.u32 %r9, 5, %r9, %p6;
    selp.u32 %r9, 4, %r9, %p5;
    selp.u32 %r9, 3, %r9, %p4;
    selp.u32 %r9, 2, %r9, %p3;
    selp.u32 %r9, 1, %r9, %p2;
    selp.u32 %r9, 0, %r9, %p1;
    or.b32 %r9, %r9, %r8;

    cvt.u64.u32 %rd6, %r4; shl.b64 %rd6, %rd6, 2;
    mov.u64 %rd7, s_nib; add.u64 %rd7, %rd7, %rd6;
    st.shared.u32 [%rd7], %r9;
    bar.sync 0;

    setp.lt.u32 %p8, %r4, 8;
    @!%p8 bra L_F4P_SC;
    shl.b32 %r10, %r4, 1;
    cvt.u64.u32 %rd6, %r10; shl.b64 %rd6, %rd6, 2;
    mov.u64 %rd7, s_nib; add.u64 %rd7, %rd7, %rd6;
    ld.shared.u32 %r11, [%rd7 + 0];
    ld.shared.u32 %r12, [%rd7 + 4];
    shl.b32 %r12, %r12, 4;
    or.b32 %r11, %r11, %r12;
    shr.u32 %r13, %r1, 1;           // dim / 2
    mul.wide.u32 %rd8, %r3, %r13;
    shl.b32 %r14, %r2, 3; add.u32 %r14, %r14, %r4;
    cvt.u64.u32 %rd9, %r14; add.u64 %rd8, %rd8, %rd9; add.u64 %rd8, %rd1, %rd8;
    st.global.u8 [%rd8], %r11;

L_F4P_SC:
    setp.eq.u32 %p9, %r4, 0;
    @!%p9 bra L_F4P_RET;
    cvt.u32.u16 %r15, %he0; and.b32 %r15, %r15, 0xFF;
    shr.u32 %r13, %r1, 4;           // dim / 16
    mul.wide.u32 %rd8, %r3, %r13;
    cvt.u64.u32 %rd9, %r2; add.u64 %rd8, %rd8, %rd9; add.u64 %rd8, %rd2, %rd8;
    st.global.u8 [%rd8], %r15;

L_F4P_RET:
    ret;
}

// ============================================================================
// 4. dsv41_mxfp4_fp4_unpack_b16_e4m3
//    Unpacks compressed KV (FP4 E2M1 + E4M3 scale) -> f32.
//    grid = (dim/16, M, 1), block = (16, 1, 1).
// ============================================================================
.visible .entry dsv41_mxfp4_fp4_unpack_b16_e4m3(
    .param .u64 p_pk,
    .param .u64 p_sc,
    .param .u64 p_out,
    .param .u32 p_m,
    .param .u32 p_dim
)
{
    .reg .pred %p<4>;
    .reg .b16  %he0;
    .reg .b32  %hf0;
    .reg .f16  %h0, %h1;
    .reg .u32  %r<16>;
    .reg .u64  %rd<10>;
    .reg .f32  %f<6>;

    ld.param.u64 %rd0, [p_pk];
    ld.param.u64 %rd1, [p_sc];
    ld.param.u64 %rd2, [p_out];
    ld.param.u32 %r0,  [p_m];
    ld.param.u32 %r1,  [p_dim];
    mov.u32 %r2, %ctaid.x;
    mov.u32 %r3, %ctaid.y;
    mov.u32 %r4, %tid.x;
    setp.ge.u32 %p0, %r3, %r0;
    @%p0 bra L_F4U_RET;

    shr.u32 %r5, %r1, 4;
    mul.wide.u32 %rd3, %r3, %r5; cvt.u64.u32 %rd4, %r2;
    add.u64 %rd3, %rd3, %rd4; add.u64 %rd3, %rd1, %rd3;
    ld.global.nc.u8 %r6, [%rd3];
    cvt.u16.u32 %he0, %r6;
    cvt.rn.f16x2.e4m3x2 %hf0, %he0;
    mov.b32 {%h0, %h1}, %hf0;
    cvt.f32.f16 %f0, %h0;           // scale_f32

    shr.u32 %r7, %r1, 1;
    mul.wide.u32 %rd5, %r3, %r7;
    shl.b32 %r8, %r2, 3; shr.u32 %r9, %r4, 1; add.u32 %r8, %r8, %r9;
    cvt.u64.u32 %rd6, %r8; add.u64 %rd5, %rd5, %rd6; add.u64 %rd5, %rd0, %rd5;
    ld.global.nc.u8 %r10, [%rd5];
    and.b32 %r11, %r4, 1;
    shl.b32 %r11, %r11, 2;
    shr.u32 %r10, %r10, %r11;
    and.b32 %r12, %r10, 7;          // mag nibble 0..7
    prmt.b32 %r13, 0x3C383000, 0x4C484440, %r12;
    and.b32 %r13, %r13, 0xFF;
    and.b32 %r14, %r10, 8; shl.b32 %r14, %r14, 4;
    or.b32 %r13, %r13, %r14;        // exact E4M3FN byte!
    cvt.u16.u32 %he0, %r13;
    cvt.rn.f16x2.e4m3x2 %hf0, %he0;
    mov.b32 {%h0, %h1}, %hf0;
    cvt.f32.f16 %f1, %h0;
    mul.rn.f32 %f1, %f1, %f0;

    mul.wide.u32 %rd7, %r3, %r1;
    shl.b32 %r15, %r2, 4; add.u32 %r15, %r15, %r4;
    cvt.u64.u32 %rd8, %r15; add.u64 %rd7, %rd7, %rd8; shl.b64 %rd7, %rd7, 2;
    add.u64 %rd7, %rd2, %rd7;
    st.global.f32 [%rd7], %f1;

L_F4U_RET:
    ret;
}

// ============================================================================
// 5. dsv41_mxfp4_fp4_inplace_b32_ue8m0
//    Exact CSA2 indexer Q/K 1x32 FP4 E2M1 + UE8M0 in-place quant-dequant.
//    grid = (dim/32, M, 1), block = (32, 1, 1).
// ============================================================================
.visible .entry dsv41_mxfp4_fp4_inplace_b32_ue8m0(
    .param .u64 p_x,
    .param .u32 p_m,
    .param .u32 p_dim
)
{
    .reg .pred %p<12>;
    .reg .b16  %he0;
    .reg .b32  %hf0;
    .reg .f16  %h0, %h1;
    .reg .u32  %r<16>;
    .reg .u64  %rd<8>;
    .reg .f32  %f<10>;

    ld.param.u64 %rd0, [p_x];
    ld.param.u32 %r0,  [p_m];
    ld.param.u32 %r1,  [p_dim];
    mov.u32 %r2, %ctaid.x;
    mov.u32 %r3, %ctaid.y;
    mov.u32 %r4, %tid.x;
    setp.ge.u32 %p0, %r3, %r0;
    @%p0 bra L_F4I_RET;

    shl.b32 %r5, %r2, 5; add.u32 %r6, %r5, %r4;
    mul.wide.u32 %rd3, %r3, %r1; cvt.u64.u32 %rd4, %r6;
    add.u64 %rd5, %rd3, %rd4; shl.b64 %rd5, %rd5, 2; add.u64 %rd5, %rd0, %rd5;
    ld.global.f32 %f0, [%rd5];

    abs.f32 %f1, %f0;
    max.f32 %f1, %f1, 0f01C00000;   // 6 * 2^-126
    shfl.sync.bfly.b32 %f2, %f1, 16, 0x1f, 0xffffffff; max.f32 %f1, %f1, %f2;
    shfl.sync.bfly.b32 %f2, %f1,  8, 0x1f, 0xffffffff; max.f32 %f1, %f1, %f2;
    shfl.sync.bfly.b32 %f2, %f1,  4, 0x1f, 0xffffffff; max.f32 %f1, %f1, %f2;
    shfl.sync.bfly.b32 %f2, %f1,  2, 0x1f, 0xffffffff; max.f32 %f1, %f1, %f2;
    shfl.sync.bfly.b32 %f2, %f1,  1, 0x1f, 0xffffffff; max.f32 %f1, %f1, %f2;

    mul.rn.f32 %f3, %f1, 0f3E2AAAAB; // amax / 6.0
    mov.b32 %r7, %f3;
    shr.u32 %r8, %r7, 23; and.b32 %r8, %r8, 0xFF;
    and.b32 %r9, %r7, 0x007FFFFF;
    setp.ne.u32 %p1, %r9, 0;
    selp.u32 %r10, 1, 0, %p1;
    add.u32 %r8, %r8, %r10;
    max.u32 %r8, %r8, 1;
    min.u32 %r8, %r8, 253;
    shl.b32 %r11, %r8, 23; mov.b32 %f4, %r11; // scale
    div.rn.f32 %f5, %f0, %f4;
    mov.b32 %r12, %f5;
    shr.u32 %r13, %r12, 24; and.b32 %r13, %r13, 0x80; // sign bit at bit 7
    abs.f32 %f6, %f5;
    setp.le.f32 %p1, %f6, 0f3E800000;
    setp.lt.f32 %p2, %f6, 0f3F400000;
    setp.le.f32 %p3, %f6, 0f3FA00000;
    setp.lt.f32 %p4, %f6, 0f3FE00000;
    setp.le.f32 %p5, %f6, 0f40200000;
    setp.lt.f32 %p6, %f6, 0f40600000;
    setp.le.f32 %p7, %f6, 0f40A00000;
    mov.u32 %r14, 7;
    selp.u32 %r14, 6, %r14, %p7;
    selp.u32 %r14, 5, %r14, %p6;
    selp.u32 %r14, 4, %r14, %p5;
    selp.u32 %r14, 3, %r14, %p4;
    selp.u32 %r14, 2, %r14, %p3;
    selp.u32 %r14, 1, %r14, %p2;
    selp.u32 %r14, 0, %r14, %p1;
    prmt.b32 %r15, 0x3C383000, 0x4C484440, %r14;
    and.b32 %r15, %r15, 0xFF;
    or.b32 %r15, %r15, %r13;
    cvt.u16.u32 %he0, %r15;
    cvt.rn.f16x2.e4m3x2 %hf0, %he0;
    mov.b32 {%h0, %h1}, %hf0;
    cvt.f32.f16 %f7, %h0;
    mul.rn.f32 %f7, %f7, %f4;
    st.global.f32 [%rd5], %f7;

L_F4I_RET:
    ret;
}

// ============================================================================
// 6. dsv41_fp8_b32_gemm_sk4_tc_f32
//    4-warp Split-K4 Native FP8 Tensor Core GEMM (m16n8k32.f32.e4m3.e4m3)
//    for 32x32 UE8M0 block-scaled weights & 1x32 UE8M0 activations.
//    BN = 16, BM = 8, canonical binary-tree reduction `(w0+w1)+(w2+w3)`.
//    0-ULP batch-invariant from M = 1 to M = 256 (identical K-order per (m,n)).
//    grid = (N/16, ceil(M/8), 1), block = (128, 1, 1).
// ============================================================================
.visible .entry dsv41_fp8_b32_gemm_sk4_tc_f32(
    .param .u64 p_aq,
    .param .u64 p_as,
    .param .u64 p_wq,
    .param .u64 p_ws,
    .param .u64 p_out,
    .param .u32 p_m,
    .param .u32 p_n,
    .param .u32 p_k
)
{
    .shared .align 16 .f32 s_red[512]; // 4 warps * 32 lanes * 4 f32 = 2048 B
    .reg .pred %p<12>;
    .reg .u32  %r<36>, %ma<4>, %mb<2>;
    .reg .u64  %rd<28>;
    .reg .f32  %fa<4>, %tb<4>, %fx<8>, %fws, %fas0, %fas1, %fs0, %fs1;

    ld.param.u64 %rd0, [p_aq];
    ld.param.u64 %rd1, [p_as];
    ld.param.u64 %rd2, [p_wq];
    ld.param.u64 %rd3, [p_ws];
    ld.param.u64 %rd4, [p_out];
    ld.param.u32 %r0,  [p_m];
    ld.param.u32 %r1,  [p_n];
    ld.param.u32 %r2,  [p_k];

    mov.u32 %r3,  %tid.x;           // 0..127
    shr.u32 %r4,  %r3, 5;           // warp 0..3
    and.b32 %r5,  %r3, 31;          // lane 0..31
    shr.u32 %r6,  %r5, 2;           // g = lane/4 (0..7)
    and.b32 %r7,  %r5, 3;           // t = lane%4 (0..3)

    mov.u32 %r8,  %ctaid.x; shl.b32 %r8,  %r8,  4; // n_base = cta.x * 16
    mov.u32 %r9,  %ctaid.y; shl.b32 %r9,  %r9,  3; // m_base = cta.y * 8
    setp.ge.u32 %p0, %r8, %r1;
    setp.ge.u32 %p1, %r9, %r0;
    or.pred %p0, %p0, %p1;
    @%p0 bra L_F8G_RET;

    shr.u32 %r10, %r2, 5;           // kb_total = K / 32
    // Split-K4 chunk bounds for warp %r4: contiguous quarters so canonical tree == fixed order
    add.u32 %r11, %r10, 3; shr.u32 %r11, %r11, 2; // chunk = ceil(kb_total / 4)
    mul.lo.u32 %r12, %r4, %r11;                   // kb_start
    add.u32 %r13, %r12, %r11; min.u32 %r13, %r13, %r10; // kb_end

    // Weight base pointers for row (n_base+g) and (n_base+g+8), byte offset 4*t
    add.u32 %r14, %r8, %r6;         // row0 = n_base + g
    add.u32 %r15, %r14, 8;          // row1 = n_base + g + 8
    setp.lt.u32 %p2, %r14, %r1;
    setp.lt.u32 %p3, %r15, %r1;
    shl.b32 %r16, %r7, 2;           // 4 * t
    cvt.u64.u32 %rd5, %r16;
    mul.wide.u32 %rd6, %r14, %r2; add.u64 %rd6, %rd6, %rd5; add.u64 %rd6, %rd2, %rd6; // &W[row0, 4t]
    mul.wide.u32 %rd7, %r15, %r2; add.u64 %rd7, %rd7, %rd5; add.u64 %rd7, %rd2, %rd7; // &W[row1, 4t]

    // Weight scale pointer: all 16 rows in [n_base..n_base+15] share n_blk = n_base >> 5!
    shr.u32 %r17, %r8, 5;
    mul.wide.u32 %rd8, %r17, %r10; add.u64 %rd8, %rd3, %rd8; // &Ws[n_blk, 0]

    // Activation base pointer for batch row (m_base + g), clamped for OOB
    add.u32 %r18, %r9, %r6;
    setp.lt.u32 %p4, %r18, %r0;
    sub.u32 %r19, %r0, 1;
    min.u32 %r20, %r18, %r19;
    mul.wide.u32 %rd9, %r20, %r2; add.u64 %rd9, %rd9, %rd5; add.u64 %rd9, %rd0, %rd9; // &A[m_base+g, 4t]

    // Activation scale pointers for (m_base + 2*t) and (m_base + 2*t + 1)
    shl.b32 %r21, %r7, 1;
    add.u32 %r22, %r9, %r21;        // m0 = m_base + 2*t
    add.u32 %r23, %r22, 1;          // m1 = m_base + 2*t + 1
    setp.lt.u32 %p5, %r22, %r0;
    setp.lt.u32 %p6, %r23, %r0;
    min.u32 %r24, %r22, %r19;
    min.u32 %r25, %r23, %r19;
    mul.wide.u32 %rd10, %r24, %r10; add.u64 %rd10, %rd1, %rd10; // &As[m0, 0]
    mul.wide.u32 %rd11, %r25, %r10; add.u64 %rd11, %rd1, %rd11; // &As[m1, 0]

    mov.f32 %fa0, 0.0; mov.f32 %fa1, 0.0; mov.f32 %fa2, 0.0; mov.f32 %fa3, 0.0;

    mov.u32 %r26, %r12;             // kb = kb_start
L_F8G_KB:
    setp.ge.u32 %p7, %r26, %r13;
    @%p7 bra L_F8G_RED;

    shl.b32 %r27, %r26, 5; cvt.u64.u32 %rd12, %r27; // kb * 32
    cvt.u64.u32 %rd13, %r26;                        // kb

    mov.u32 %ma0, 0; mov.u32 %ma1, 0; mov.u32 %ma2, 0; mov.u32 %ma3, 0;
    add.u64 %rd14, %rd6, %rd12;
    @%p2 ld.global.nc.u32 %ma0, [%rd14 +  0];
    @%p2 ld.global.nc.u32 %ma2, [%rd14 + 16];
    add.u64 %rd15, %rd7, %rd12;
    @%p3 ld.global.nc.u32 %ma1, [%rd15 +  0];
    @%p3 ld.global.nc.u32 %ma3, [%rd15 + 16];

    mov.u32 %mb0, 0; mov.u32 %mb1, 0;
    add.u64 %rd16, %rd9, %rd12;
    @%p4 ld.global.nc.u32 %mb0, [%rd16 +  0];
    @%p4 ld.global.nc.u32 %mb1, [%rd16 + 16];

    mov.f32 %tb0, 0.0; mov.f32 %tb1, 0.0; mov.f32 %tb2, 0.0; mov.f32 %tb3, 0.0;
    mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32
        {%tb0, %tb1, %tb2, %tb3},
        {%ma0, %ma1, %ma2, %ma3},
        {%mb0, %mb1},
        {%tb0, %tb1, %tb2, %tb3};

    // Load UE8M0 scales: ws, as0, as1
    add.u64 %rd17, %rd8,  %rd13; ld.global.nc.u8 %r28, [%rd17];
    add.u64 %rd18, %rd10, %rd13; ld.global.nc.u8 %r29, [%rd18];
    add.u64 %rd19, %rd11, %rd13; ld.global.nc.u8 %r30, [%rd19];

    setp.eq.u32 %p8, %r28, 0; shl.b32 %r31, %r28, 23; selp.u32 %r31, 0x00400000, %r31, %p8; mov.b32 %fws,  %r31;
    setp.eq.u32 %p8, %r29, 0; shl.b32 %r31, %r29, 23; selp.u32 %r31, 0x00400000, %r31, %p8; mov.b32 %fas0, %r31;
    setp.eq.u32 %p8, %r30, 0; shl.b32 %r31, %r30, 23; selp.u32 %r31, 0x00400000, %r31, %p8; mov.b32 %fas1, %r31;

    mul.rn.f32 %fs0, %fws, %fas0;
    mul.rn.f32 %fs1, %fws, %fas1;
    fma.rn.f32 %fa0, %tb0, %fs0, %fa0;
    fma.rn.f32 %fa1, %tb1, %fs1, %fa1;
    fma.rn.f32 %fa2, %tb2, %fs0, %fa2;
    fma.rn.f32 %fa3, %tb3, %fs1, %fa3;

    add.u32 %r26, %r26, 1;
    bra L_F8G_KB;

L_F8G_RED:
    mov.u64 %rd20, s_red;
    shl.b32 %r32, %r4, 9; shl.b32 %r33, %r5, 4; add.u32 %r32, %r32, %r33;
    cvt.u64.u32 %rd21, %r32; add.u64 %rd21, %rd20, %rd21;
    st.shared.v4.f32 [%rd21], {%fa0, %fa1, %fa2, %fa3};
    bar.sync 0;

    setp.ne.u32 %p9, %r4, 0;
    @%p9 bra L_F8G_RET;

    cvt.u64.u32 %rd21, %r33; add.u64 %rd21, %rd20, %rd21;
    ld.shared.v4.f32 {%fa0, %fa1, %fa2, %fa3}, [%rd21 +    0];
    ld.shared.v4.f32 {%fx0, %fx1, %fx2, %fx3}, [%rd21 +  512];
    add.rn.f32 %fa0, %fa0, %fx0; add.rn.f32 %fa1, %fa1, %fx1;
    add.rn.f32 %fa2, %fa2, %fx2; add.rn.f32 %fa3, %fa3, %fx3;
    ld.shared.v4.f32 {%fx0, %fx1, %fx2, %fx3}, [%rd21 + 1024];
    ld.shared.v4.f32 {%fx4, %fx5, %fx6, %fx7}, [%rd21 + 1536];
    add.rn.f32 %fx0, %fx0, %fx4; add.rn.f32 %fx1, %fx1, %fx5;
    add.rn.f32 %fx2, %fx2, %fx6; add.rn.f32 %fx3, %fx3, %fx7;
    add.rn.f32 %fa0, %fa0, %fx0; add.rn.f32 %fa1, %fa1, %fx1;
    add.rn.f32 %fa2, %fa2, %fx2; add.rn.f32 %fa3, %fa3, %fx3;

    // Store Out[m0, row0], Out[m0, row1], Out[m1, row0], Out[m1, row1]
    and.pred %p7, %p5, %p2;
    and.pred %p8, %p5, %p3;
    and.pred %p9, %p6, %p2;
    and.pred %p10, %p6, %p3;
    mul.wide.u32 %rd22, %r22, %r1; cvt.u64.u32 %rd23, %r14; add.u64 %rd22, %rd22, %rd23;
    shl.b64 %rd22, %rd22, 2; add.u64 %rd22, %rd4, %rd22;
    @%p7 st.global.f32 [%rd22 +  0], %fa0;
    @%p8 st.global.f32 [%rd22 + 32], %fa2;
    cvt.u64.u32 %rd24, %r1; shl.b64 %rd24, %rd24, 2;
    add.u64 %rd22, %rd22, %rd24;
    @%p9  st.global.f32 [%rd22 +  0], %fa1;
    @%p10 st.global.f32 [%rd22 + 32], %fa3;

L_F8G_RET:
    ret;
}

// ============================================================================
// 7. dsv41_fp8_b32_grouped_wo_a_sk4_tc_f32
//    Fused 8-group block-diagonal `wo_a` (`[M, 8, 4096] -> [M, 8, 1024]`) in 1 launch!
//    `p_aq`: [M, 8*4096] FP8, `p_as`: [M, 8*128] UE8M0
//    `p_wq`: [8*1024, 4096] FP8, `p_ws`: [8*32, 128] UE8M0
//    `p_out`: [M, 8*1024] F32
//    grid = (1024/16 = 64, ceil(M/8), 8), block = (128, 1, 1).
// ============================================================================
.visible .entry dsv41_fp8_b32_grouped_wo_a_sk4_tc_f32(
    .param .u64 p_aq,
    .param .u64 p_as,
    .param .u64 p_wq,
    .param .u64 p_ws,
    .param .u64 p_out,
    .param .u32 p_m
)
{
    .shared .align 16 .f32 s_red[512];
    .reg .pred %p<12>;
    .reg .u32  %r<36>, %ma<4>, %mb<2>;
    .reg .u64  %rd<28>;
    .reg .f32  %fa<4>, %tb<4>, %fx<8>, %fws, %fas0, %fas1, %fs0, %fs1;

    ld.param.u64 %rd0, [p_aq];
    ld.param.u64 %rd1, [p_as];
    ld.param.u64 %rd2, [p_wq];
    ld.param.u64 %rd3, [p_ws];
    ld.param.u64 %rd4, [p_out];
    ld.param.u32 %r0,  [p_m];

    mov.u32 %r3,  %tid.x;
    shr.u32 %r4,  %r3, 5;           // warp 0..3
    and.b32 %r5,  %r3, 31;          // lane 0..31
    shr.u32 %r6,  %r5, 2;           // g 0..7
    and.b32 %r7,  %r5, 3;           // t 0..3

    mov.u32 %r8,  %ctaid.x; shl.b32 %r8, %r8, 4; // local n_base in 0..1024
    mov.u32 %r9,  %ctaid.y; shl.b32 %r9, %r9, 3; // m_base
    mov.u32 %r1,  %ctaid.z;                      // group grp in 0..7
    setp.ge.u32 %p0, %r9, %r0;
    @%p0 bra L_WOA_RET;

    // K = 4096 -> kb_total = 128, Split-K4 -> chunk = 32 per warp
    shl.b32 %r12, %r4, 5;           // kb_start = warp * 32
    add.u32 %r13, %r12, 32;         // kb_end

    // Global weight rows: grp*1024 + n_base + g
    shl.b32 %r2,  %r1, 10;          // grp * 1024
    add.u32 %r14, %r2, %r8; add.u32 %r14, %r14, %r6; // row0
    add.u32 %r15, %r14, 8;                           // row1
    shl.b32 %r16, %r7, 2; cvt.u64.u32 %rd5, %r16;
    mul.wide.u32 %rd6, %r14, 4096; add.u64 %rd6, %rd6, %rd5; add.u64 %rd6, %rd2, %rd6;
    mul.wide.u32 %rd7, %r15, 4096; add.u64 %rd7, %rd7, %rd5; add.u64 %rd7, %rd2, %rd7;

    shr.u32 %r17, %r14, 5;          // n_blk = row0 / 32
    mul.wide.u32 %rd8, %r17, 128; add.u64 %rd8, %rd3, %rd8;

    // A row stride = 32768 (8*4096), group offset = grp*4096
    add.u32 %r18, %r9, %r6;
    setp.lt.u32 %p4, %r18, %r0;
    sub.u32 %r19, %r0, 1;
    min.u32 %r20, %r18, %r19;
    mul.wide.u32 %rd9, %r20, 32768;
    mul.wide.u32 %rd25, %r1, 4096;
    add.u64 %rd9, %rd9, %rd25; add.u64 %rd9, %rd9, %rd5; add.u64 %rd9, %rd0, %rd9;

    // As row stride = 1024 (8*128), group offset = grp*128
    shl.b32 %r21, %r7, 1;
    add.u32 %r22, %r9, %r21;
    add.u32 %r23, %r22, 1;
    setp.lt.u32 %p5, %r22, %r0;
    setp.lt.u32 %p6, %r23, %r0;
    min.u32 %r24, %r22, %r19;
    min.u32 %r25, %r23, %r19;
    shl.b32 %r10, %r1, 7; cvt.u64.u32 %rd26, %r10; // grp * 128
    mul.wide.u32 %rd10, %r24, 1024; add.u64 %rd10, %rd10, %rd26; add.u64 %rd10, %rd1, %rd10;
    mul.wide.u32 %rd11, %r25, 1024; add.u64 %rd11, %rd11, %rd26; add.u64 %rd11, %rd1, %rd11;

    mov.f32 %fa0, 0.0; mov.f32 %fa1, 0.0; mov.f32 %fa2, 0.0; mov.f32 %fa3, 0.0;
    mov.u32 %r26, %r12;
L_WOA_KB:
    setp.ge.u32 %p7, %r26, %r13;
    @%p7 bra L_WOA_RED;
    shl.b32 %r27, %r26, 5; cvt.u64.u32 %rd12, %r27;
    cvt.u64.u32 %rd13, %r26;
    add.u64 %rd14, %rd6, %rd12;
    ld.global.nc.u32 %ma0, [%rd14 +  0];
    ld.global.nc.u32 %ma2, [%rd14 + 16];
    add.u64 %rd15, %rd7, %rd12;
    ld.global.nc.u32 %ma1, [%rd15 +  0];
    ld.global.nc.u32 %ma3, [%rd15 + 16];
    mov.u32 %mb0, 0; mov.u32 %mb1, 0;
    add.u64 %rd16, %rd9, %rd12;
    @%p4 ld.global.nc.u32 %mb0, [%rd16 +  0];
    @%p4 ld.global.nc.u32 %mb1, [%rd16 + 16];
    mov.f32 %tb0, 0.0; mov.f32 %tb1, 0.0; mov.f32 %tb2, 0.0; mov.f32 %tb3, 0.0;
    mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32
        {%tb0, %tb1, %tb2, %tb3}, {%ma0, %ma1, %ma2, %ma3}, {%mb0, %mb1}, {%tb0, %tb1, %tb2, %tb3};
    add.u64 %rd17, %rd8,  %rd13; ld.global.nc.u8 %r28, [%rd17];
    add.u64 %rd18, %rd10, %rd13; ld.global.nc.u8 %r29, [%rd18];
    add.u64 %rd19, %rd11, %rd13; ld.global.nc.u8 %r30, [%rd19];
    setp.eq.u32 %p8, %r28, 0; shl.b32 %r31, %r28, 23; selp.u32 %r31, 0x00400000, %r31, %p8; mov.b32 %fws,  %r31;
    setp.eq.u32 %p8, %r29, 0; shl.b32 %r31, %r29, 23; selp.u32 %r31, 0x00400000, %r31, %p8; mov.b32 %fas0, %r31;
    setp.eq.u32 %p8, %r30, 0; shl.b32 %r31, %r30, 23; selp.u32 %r31, 0x00400000, %r31, %p8; mov.b32 %fas1, %r31;
    mul.rn.f32 %fs0, %fws, %fas0; mul.rn.f32 %fs1, %fws, %fas1;
    fma.rn.f32 %fa0, %tb0, %fs0, %fa0; fma.rn.f32 %fa1, %tb1, %fs1, %fa1;
    fma.rn.f32 %fa2, %tb2, %fs0, %fa2; fma.rn.f32 %fa3, %tb3, %fs1, %fa3;
    add.u32 %r26, %r26, 1;
    bra L_WOA_KB;

L_WOA_RED:
    mov.u64 %rd20, s_red;
    shl.b32 %r32, %r4, 9; shl.b32 %r33, %r5, 4; add.u32 %r32, %r32, %r33;
    cvt.u64.u32 %rd21, %r32; add.u64 %rd21, %rd20, %rd21;
    st.shared.v4.f32 [%rd21], {%fa0, %fa1, %fa2, %fa3};
    bar.sync 0;
    setp.ne.u32 %p9, %r4, 0;
    @%p9 bra L_WOA_RET;
    cvt.u64.u32 %rd21, %r33; add.u64 %rd21, %rd20, %rd21;
    ld.shared.v4.f32 {%fa0, %fa1, %fa2, %fa3}, [%rd21 +    0];
    ld.shared.v4.f32 {%fx0, %fx1, %fx2, %fx3}, [%rd21 +  512];
    add.rn.f32 %fa0, %fa0, %fx0; add.rn.f32 %fa1, %fa1, %fx1;
    add.rn.f32 %fa2, %fa2, %fx2; add.rn.f32 %fa3, %fa3, %fx3;
    ld.shared.v4.f32 {%fx0, %fx1, %fx2, %fx3}, [%rd21 + 1024];
    ld.shared.v4.f32 {%fx4, %fx5, %fx6, %fx7}, [%rd21 + 1536];
    add.rn.f32 %fx0, %fx0, %fx4; add.rn.f32 %fx1, %fx1, %fx5;
    add.rn.f32 %fx2, %fx2, %fx6; add.rn.f32 %fx3, %fx3, %fx7;
    add.rn.f32 %fa0, %fa0, %fx0; add.rn.f32 %fa1, %fa1, %fx1;
    add.rn.f32 %fa2, %fa2, %fx2; add.rn.f32 %fa3, %fa3, %fx3;

    // Out stride = 8192 f32 = 32768 B; col = row0 (= grp*1024 + n_base + g)
    mul.wide.u32 %rd22, %r22, 8192; cvt.u64.u32 %rd23, %r14; add.u64 %rd22, %rd22, %rd23;
    shl.b64 %rd22, %rd22, 2; add.u64 %rd22, %rd4, %rd22;
    @%p5 st.global.f32 [%rd22 +  0], %fa0;
    @%p5 st.global.f32 [%rd22 + 32], %fa2;
    add.u64 %rd22, %rd22, 32768;
    @%p6 st.global.f32 [%rd22 +  0], %fa1;
    @%p6 st.global.f32 [%rd22 + 32], %fa3;

L_WOA_RET:
    ret;
}

// ============================================================================
// 8. dsv41_mxfp4_b32_gemm_sk4_tc_f32
//    4-warp Split-K4 Native FP8 Tensor Core GEMM with 10-inst `prmt.b32`
//    E2M1x8 -> E4M3x8 register unpack for OCP MXFP4 (1x32 per-row UE8M0).
//    0-ULP batch-invariant from M = 1 to M = 256.
//    grid = (N/16, ceil(M/8), 1), block = (128, 1, 1).
// ============================================================================
.visible .entry dsv41_mxfp4_b32_gemm_sk4_tc_f32(
    .param .u64 p_aq,
    .param .u64 p_as,
    .param .u64 p_wq,
    .param .u64 p_ws,
    .param .u64 p_out,
    .param .u32 p_m,
    .param .u32 p_n,
    .param .u32 p_k
)
{
    .shared .align 16 .f32 s_red[512];
    .reg .pred %p<12>;
    .reg .u16  %hu<4>;
    .reg .u32  %r<44>, %ma<4>, %mb<2>, %raw0, %raw1, %pm<4>, %pse, %pso, %psg<2>;
    .reg .u64  %rd<28>;
    .reg .f32  %fa<4>, %tb<4>, %fx<8>, %fws0, %fws1, %fas0, %fas1, %fs<4>;

    ld.param.u64 %rd0, [p_aq];
    ld.param.u64 %rd1, [p_as];
    ld.param.u64 %rd2, [p_wq];
    ld.param.u64 %rd3, [p_ws];
    ld.param.u64 %rd4, [p_out];
    ld.param.u32 %r0,  [p_m];
    ld.param.u32 %r1,  [p_n];
    ld.param.u32 %r2,  [p_k];

    mov.u32 %r3,  %tid.x;
    shr.u32 %r4,  %r3, 5;           // warp 0..3
    and.b32 %r5,  %r3, 31;          // lane 0..31
    shr.u32 %r6,  %r5, 2;           // g 0..7
    and.b32 %r7,  %r5, 3;           // t 0..3

    mov.u32 %r8,  %ctaid.x; shl.b32 %r8, %r8, 4; // n_base
    mov.u32 %r9,  %ctaid.y; shl.b32 %r9, %r9, 3; // m_base
    setp.ge.u32 %p0, %r8, %r1;
    setp.ge.u32 %p1, %r9, %r0;
    or.pred %p0, %p0, %p1;
    @%p0 bra L_MXG_RET;

    shr.u32 %r10, %r2, 5;           // kb_total = K / 32
    shr.u32 %r35, %r2, 1;           // K_half = K / 2 (packed weight row stride in bytes)
    add.u32 %r11, %r10, 3; shr.u32 %r11, %r11, 2;
    mul.lo.u32 %r12, %r4, %r11;
    add.u32 %r13, %r12, %r11; min.u32 %r13, %r13, %r10;

    add.u32 %r14, %r8, %r6;         // row0 = n_base + g
    add.u32 %r15, %r14, 8;          // row1 = n_base + g + 8
    setp.lt.u32 %p2, %r14, %r1;
    setp.lt.u32 %p3, %r15, %r1;
    shl.b32 %r16, %r7, 1;           // 2 * t (byte offset in 16-byte packed MXFP4 block!)
    cvt.u64.u32 %rd5, %r16;
    mul.wide.u32 %rd6, %r14, %r35; add.u64 %rd6, %rd6, %rd5; add.u64 %rd6, %rd2, %rd6; // &W[row0, 2t]
    mul.wide.u32 %rd7, %r15, %r35; add.u64 %rd7, %rd7, %rd5; add.u64 %rd7, %rd2, %rd7; // &W[row1, 2t]

    // Per-row UE8M0 scale pointers for row0 and row1
    mul.wide.u32 %rd8,  %r14, %r10; add.u64 %rd8,  %rd3, %rd8;
    mul.wide.u32 %rd25, %r15, %r10; add.u64 %rd25, %rd3, %rd25;

    // Activation pointers (4*t byte offset)
    shl.b32 %r36, %r7, 2; cvt.u64.u32 %rd26, %r36;
    add.u32 %r18, %r9, %r6;
    setp.lt.u32 %p4, %r18, %r0;
    sub.u32 %r19, %r0, 1;
    min.u32 %r20, %r18, %r19;
    mul.wide.u32 %rd9, %r20, %r2; add.u64 %rd9, %rd9, %rd26; add.u64 %rd9, %rd0, %rd9;

    shl.b32 %r21, %r7, 1;
    add.u32 %r22, %r9, %r21;
    add.u32 %r23, %r22, 1;
    setp.lt.u32 %p5, %r22, %r0;
    setp.lt.u32 %p6, %r23, %r0;
    min.u32 %r24, %r22, %r19;
    min.u32 %r25, %r23, %r19;
    mul.wide.u32 %rd10, %r24, %r10; add.u64 %rd10, %rd1, %rd10;
    mul.wide.u32 %rd11, %r25, %r10; add.u64 %rd11, %rd1, %rd11;

    mov.f32 %fa0, 0.0; mov.f32 %fa1, 0.0; mov.f32 %fa2, 0.0; mov.f32 %fa3, 0.0;
    mov.u32 %r26, %r12;
L_MXG_KB:
    setp.ge.u32 %p7, %r26, %r13;
    @%p7 bra L_MXG_RED;

    shl.b32 %r27, %r26, 4; cvt.u64.u32 %rd12, %r27; // kb * 16 (weight bytes)
    shl.b32 %r37, %r26, 5; cvt.u64.u32 %rd27, %r37; // kb * 32 (act bytes)
    cvt.u64.u32 %rd13, %r26;                        // kb (scale byte)

    // Load 4+4 packed E2M1 nibbles for row0 -> pack into %raw0 -> 10-inst prmt -> %ma0, %ma2
    mov.u16 %hu0, 0; mov.u16 %hu1, 0;
    add.u64 %rd14, %rd6, %rd12;
    @%p2 ld.global.nc.u16 %hu0, [%rd14 + 0];
    @%p2 ld.global.nc.u16 %hu1, [%rd14 + 8];
    mov.b32 %raw0, {%hu0, %hu1};
    and.b32 %pm0, %raw0, 0x7777;
    prmt.b32 %pm2, 0x3C383000, 0x4C484440, %pm0;
    shr.u32 %pm1, %raw0, 16; and.b32 %pm1, %pm1, 0x7777;
    prmt.b32 %pm3, 0x3C383000, 0x4C484440, %pm1;
    shl.b32 %pse, %raw0, 4; and.b32 %pse, %pse, 0x80808080;
    and.b32 %pso, %raw0, 0x80808080;
    prmt.b32 %psg0, %pse, %pso, 0x5140;
    prmt.b32 %psg1, %pse, %pso, 0x7362;
    or.b32 %ma0, %pm2, %psg0;
    or.b32 %ma2, %pm3, %psg1;

    // Same for row1 -> %ma1, %ma3
    mov.u16 %hu2, 0; mov.u16 %hu3, 0;
    add.u64 %rd15, %rd7, %rd12;
    @%p3 ld.global.nc.u16 %hu2, [%rd15 + 0];
    @%p3 ld.global.nc.u16 %hu3, [%rd15 + 8];
    mov.b32 %raw1, {%hu2, %hu3};
    and.b32 %pm0, %raw1, 0x7777;
    prmt.b32 %pm2, 0x3C383000, 0x4C484440, %pm0;
    shr.u32 %pm1, %raw1, 16; and.b32 %pm1, %pm1, 0x7777;
    prmt.b32 %pm3, 0x3C383000, 0x4C484440, %pm1;
    shl.b32 %pse, %raw1, 4; and.b32 %pse, %pse, 0x80808080;
    and.b32 %pso, %raw1, 0x80808080;
    prmt.b32 %psg0, %pse, %pso, 0x5140;
    prmt.b32 %psg1, %pse, %pso, 0x7362;
    or.b32 %ma1, %pm2, %psg0;
    or.b32 %ma3, %pm3, %psg1;

    mov.u32 %mb0, 0; mov.u32 %mb1, 0;
    add.u64 %rd16, %rd9, %rd27;
    @%p4 ld.global.nc.u32 %mb0, [%rd16 +  0];
    @%p4 ld.global.nc.u32 %mb1, [%rd16 + 16];

    mov.f32 %tb0, 0.0; mov.f32 %tb1, 0.0; mov.f32 %tb2, 0.0; mov.f32 %tb3, 0.0;
    mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32
        {%tb0, %tb1, %tb2, %tb3}, {%ma0, %ma1, %ma2, %ma3}, {%mb0, %mb1}, {%tb0, %tb1, %tb2, %tb3};

    mov.u32 %r28, 0; mov.u32 %r38, 0;
    add.u64 %rd17, %rd8,  %rd13; @%p2 ld.global.nc.u8 %r28, [%rd17];
    add.u64 %rd17, %rd25, %rd13; @%p3 ld.global.nc.u8 %r38, [%rd17];
    add.u64 %rd18, %rd10, %rd13; ld.global.nc.u8 %r29, [%rd18];
    add.u64 %rd19, %rd11, %rd13; ld.global.nc.u8 %r30, [%rd19];

    setp.eq.u32 %p8, %r28, 0; shl.b32 %r31, %r28, 23; selp.u32 %r31, 0x00400000, %r31, %p8; mov.b32 %fws0, %r31;
    setp.eq.u32 %p8, %r38, 0; shl.b32 %r31, %r38, 23; selp.u32 %r31, 0x00400000, %r31, %p8; mov.b32 %fws1, %r31;
    setp.eq.u32 %p8, %r29, 0; shl.b32 %r31, %r29, 23; selp.u32 %r31, 0x00400000, %r31, %p8; mov.b32 %fas0, %r31;
    setp.eq.u32 %p8, %r30, 0; shl.b32 %r31, %r30, 23; selp.u32 %r31, 0x00400000, %r31, %p8; mov.b32 %fas1, %r31;

    mul.rn.f32 %fs0, %fws0, %fas0;
    mul.rn.f32 %fs1, %fws0, %fas1;
    mul.rn.f32 %fs2, %fws1, %fas0;
    mul.rn.f32 %fs3, %fws1, %fas1;
    fma.rn.f32 %fa0, %tb0, %fs0, %fa0;
    fma.rn.f32 %fa1, %tb1, %fs1, %fa1;
    fma.rn.f32 %fa2, %tb2, %fs2, %fa2;
    fma.rn.f32 %fa3, %tb3, %fs3, %fa3;

    add.u32 %r26, %r26, 1;
    bra L_MXG_KB;

L_MXG_RED:
    mov.u64 %rd20, s_red;
    shl.b32 %r32, %r4, 9; shl.b32 %r33, %r5, 4; add.u32 %r32, %r32, %r33;
    cvt.u64.u32 %rd21, %r32; add.u64 %rd21, %rd20, %rd21;
    st.shared.v4.f32 [%rd21], {%fa0, %fa1, %fa2, %fa3};
    bar.sync 0;
    setp.ne.u32 %p9, %r4, 0;
    @%p9 bra L_MXG_RET;
    cvt.u64.u32 %rd21, %r33; add.u64 %rd21, %rd20, %rd21;
    ld.shared.v4.f32 {%fa0, %fa1, %fa2, %fa3}, [%rd21 +    0];
    ld.shared.v4.f32 {%fx0, %fx1, %fx2, %fx3}, [%rd21 +  512];
    add.rn.f32 %fa0, %fa0, %fx0; add.rn.f32 %fa1, %fa1, %fx1;
    add.rn.f32 %fa2, %fa2, %fx2; add.rn.f32 %fa3, %fa3, %fx3;
    ld.shared.v4.f32 {%fx0, %fx1, %fx2, %fx3}, [%rd21 + 1024];
    ld.shared.v4.f32 {%fx4, %fx5, %fx6, %fx7}, [%rd21 + 1536];
    add.rn.f32 %fx0, %fx0, %fx4; add.rn.f32 %fx1, %fx1, %fx5;
    add.rn.f32 %fx2, %fx2, %fx6; add.rn.f32 %fx3, %fx3, %fx7;
    add.rn.f32 %fa0, %fa0, %fx0; add.rn.f32 %fa1, %fa1, %fx1;
    add.rn.f32 %fa2, %fa2, %fx2; add.rn.f32 %fa3, %fa3, %fx3;

    and.pred %p7, %p5, %p2;
    and.pred %p8, %p5, %p3;
    and.pred %p9, %p6, %p2;
    and.pred %p10, %p6, %p3;
    mul.wide.u32 %rd22, %r22, %r1; cvt.u64.u32 %rd23, %r14; add.u64 %rd22, %rd22, %rd23;
    shl.b64 %rd22, %rd22, 2; add.u64 %rd22, %rd4, %rd22;
    @%p7 st.global.f32 [%rd22 +  0], %fa0;
    @%p8 st.global.f32 [%rd22 + 32], %fa2;
    cvt.u64.u32 %rd24, %r1; shl.b64 %rd24, %rd24, 2;
    add.u64 %rd22, %rd22, %rd24;
    @%p9  st.global.f32 [%rd22 +  0], %fa1;
    @%p10 st.global.f32 [%rd22 + 32], %fa3;

L_MXG_RET:
    ret;
}

// ============================================================================
// 9. dsv41_mxfp4_moe_gu_swiglu_quant_sk4_tc
//    Fused Batched Routed MXFP4 Gate(w1) + Up(w3) + Asymmetric Clamped SwiGLU
//    + Routing Weight Multiply + 1x32 FP8 UE8M0 Quantization in ONE launch!
//    `p_tiles`: array of `u32` entries `(task_idx << 16) | m_tile_idx` (each m_tile <= 8 pairs).
//    `p_pair_tok`: `[total_pairs]` u32 token row index in `p_aq` / `p_as`.
//    `p_pair_w`:   `[total_pairs]` f32 routing weight.
//    grid = (inter / 32, num_tiles, 1), block = (128, 1, 1).
// ============================================================================
.visible .entry dsv41_mxfp4_moe_gu_swiglu_quant_sk4_tc(
    .param .u64 p_aq,
    .param .u64 p_as,
    .param .u64 p_tasks,
    .param .u64 p_tiles,
    .param .u64 p_pair_tok,
    .param .u64 p_pair_w,
    .param .u64 p_mid_q,
    .param .u64 p_mid_s,
    .param .u32 p_num_tiles,
    .param .u32 p_k,
    .param .u32 p_inter,
    .param .f32 p_limit
)
{
    .shared .align 16 .f32 s_red[1024]; // 2 * 512 f32 (gate + up)
    .shared .align 16 .f32 s_mid[256];  // 8 pairs * 32 inter elems
    .shared .align 16 .u32 s_tok[8];
    .shared .align 16 .f32 s_rw[8];
    .reg .pred %p<12>;
    .reg .b16  %he0;
    .reg .u16  %hu<4>;
    .reg .u32  %r<48>, %ma<4>, %mb<2>, %raw0, %raw1, %pm<4>, %pse, %pso, %psg<2>;
    .reg .u64  %rd<34>;
    .reg .f32  %fg<4>, %fu<4>, %tb<4>, %fx<8>, %fws0, %fws1, %fas0, %fas1, %fs<4>, %flim, %fv<4>;

    ld.param.u32 %r0, [p_num_tiles];
    mov.u32 %r1, %ctaid.y;
    setp.ge.u32 %p0, %r1, %r0;
    @%p0 bra L_MGU_RET;

    ld.param.u64 %rd0, [p_aq];
    ld.param.u64 %rd1, [p_as];
    ld.param.u64 %rd2, [p_tasks];
    ld.param.u64 %rd3, [p_tiles];
    ld.param.u64 %rd4, [p_pair_tok];
    ld.param.u64 %rd5, [p_pair_w];
    ld.param.u64 %rd6, [p_mid_q];
    ld.param.u64 %rd7, [p_mid_s];
    ld.param.u32 %r2,  [p_k];
    ld.param.u32 %r3,  [p_inter];
    ld.param.f32 %flim, [p_limit];

    cvt.u64.u32 %rd8, %r1; shl.b64 %rd8, %rd8, 2; add.u64 %rd8, %rd3, %rd8;
    ld.global.nc.u32 %r4, [%rd8];
    shr.u32 %r5, %r4, 16;           // task_idx
    and.b32 %r6, %r4, 0xFFFF; shl.b32 %r6, %r6, 3; // m_tile * 8

    cvt.u64.u32 %rd9, %r5; shl.b64 %rd9, %rd9, 6; add.u64 %rd9, %rd2, %rd9; // &tasks[task_idx]
    ld.global.nc.u64 %rd10, [%rd9 +  0]; // d_w1_q
    ld.global.nc.u64 %rd11, [%rd9 +  8]; // d_w1_s
    ld.global.nc.u64 %rd12, [%rd9 + 16]; // d_w3_q
    ld.global.nc.u64 %rd13, [%rd9 + 24]; // d_w3_s
    ld.global.nc.u32 %r7,   [%rd9 + 48]; // pair_off
    ld.global.nc.u32 %r8,   [%rd9 + 52]; // pair_cnt

    sub.u32 %r9, %r8, %r6; min.u32 %r9, %r9, 8; // n_valid in 1..=8
    add.u32 %r10, %r7, %r6;                     // pair_base

    mov.u32 %r11, %tid.x;
    shr.u32 %r12, %r11, 5;          // warp 0..3
    and.b32 %r13, %r11, 31;         // lane 0..31
    shr.u32 %r14, %r13, 2;          // g 0..7
    and.b32 %r15, %r13, 3;          // t 0..3

    // Load up to 8 token indices and routing weights into SMEM
    setp.lt.u32 %p1, %r11, 8;
    @!%p1 bra L_MGU_SYNC0;
    setp.lt.u32 %p2, %r11, %r9;
    add.u32 %r16, %r10, %r11;
    cvt.u64.u32 %rd14, %r16; shl.b64 %rd14, %rd14, 2;
    mov.u32 %r17, 0; mov.f32 %fv0, 0.0;
    add.u64 %rd15, %rd4, %rd14;
    add.u64 %rd16, %rd5, %rd14;
    @%p2 ld.global.nc.u32 %r17, [%rd15];
    @%p2 ld.global.nc.f32 %fv0, [%rd16];
    cvt.u64.u32 %rd17, %r11; shl.b64 %rd17, %rd17, 2;
    mov.u64 %rd18, s_tok; add.u64 %rd18, %rd18, %rd17; st.shared.u32 [%rd18], %r17;
    mov.u64 %rd18, s_rw;  add.u64 %rd18, %rd18, %rd17; st.shared.f32 [%rd18], %fv0;
L_MGU_SYNC0:
    bar.sync 0;

    shr.u32 %r18, %r2, 5;           // kb_total = K / 32
    shr.u32 %r19, %r2, 1;           // K_half = K / 2
    add.u32 %r20, %r18, 3; shr.u32 %r20, %r20, 2;
    mul.lo.u32 %r21, %r12, %r20;    // kb_start
    add.u32 %r22, %r21, %r20; min.u32 %r22, %r22, %r18; // kb_end

    // Activation pointer for token s_tok[g]
    setp.lt.u32 %p3, %r14, %r9;
    cvt.u64.u32 %rd17, %r14; shl.b64 %rd17, %rd17, 2;
    mov.u64 %rd18, s_tok; add.u64 %rd18, %rd18, %rd17;
    ld.shared.u32 %r23, [%rd18];
    shl.b32 %r24, %r15, 2; cvt.u64.u32 %rd19, %r24; // 4*t
    mul.wide.u32 %rd20, %r23, %r2; add.u64 %rd20, %rd20, %rd19; add.u64 %rd20, %rd0, %rd20;

    // Activation scale pointers for s_tok[2*t] and s_tok[2*t + 1]
    shl.b32 %r25, %r15, 1;
    add.u32 %r26, %r25, 1;
    setp.lt.u32 %p4, %r25, %r9;
    setp.lt.u32 %p5, %r26, %r9;
    cvt.u64.u32 %rd17, %r25; shl.b64 %rd17, %rd17, 2;
    mov.u64 %rd18, s_tok; add.u64 %rd18, %rd18, %rd17;
    ld.shared.u32 %r27, [%rd18 + 0];
    ld.shared.u32 %r28, [%rd18 + 4];
    mul.wide.u32 %rd21, %r27, %r18; add.u64 %rd21, %rd1, %rd21;
    mul.wide.u32 %rd22, %r28, %r18; add.u64 %rd22, %rd1, %rd22;

    mov.u32 %r29, %ctaid.x; shl.b32 %r29, %r29, 5; // cta_n = cta.x * 32
    shl.b32 %r30, %r15, 1;                         // 2*t (MXFP4 byte offset)

    // Two sub-blocks of 16 output rows (`sub = 0` -> +0..15, `sub = 1` -> +16..31)
    mov.u32 %r31, 0;
L_MGU_SUB:
    setp.ge.u32 %p6, %r31, 2;
    @%p6 bra L_MGU_QUANT;

    shl.b32 %r32, %r31, 4;
    add.u32 %r33, %r29, %r32; add.u32 %r33, %r33, %r14; // row0 = cta_n + sub*16 + g
    add.u32 %r34, %r33, 8;                              // row1 = row0 + 8

    cvt.u64.u32 %rd14, %r30;
    mul.wide.u32 %rd23, %r33, %r19; add.u64 %rd23, %rd23, %rd14; // row0 weight offset + 2t
    mul.wide.u32 %rd24, %r34, %r19; add.u64 %rd24, %rd24, %rd14; // row1 weight offset + 2t
    mul.wide.u32 %rd25, %r33, %r18;                              // row0 scale offset
    mul.wide.u32 %rd26, %r34, %r18;                              // row1 scale offset

    mov.f32 %fg0, 0.0; mov.f32 %fg1, 0.0; mov.f32 %fg2, 0.0; mov.f32 %fg3, 0.0;
    mov.f32 %fu0, 0.0; mov.f32 %fu1, 0.0; mov.f32 %fu2, 0.0; mov.f32 %fu3, 0.0;

    mov.u32 %r35, %r21;             // kb = kb_start
L_MGU_KB:
    setp.ge.u32 %p7, %r35, %r22;
    @%p7 bra L_MGU_SRED;

    shl.b32 %r36, %r35, 4; cvt.u64.u32 %rd27, %r36; // kb * 16
    shl.b32 %r37, %r35, 5; cvt.u64.u32 %rd28, %r37; // kb * 32
    cvt.u64.u32 %rd29, %r35;                        // kb

    // Load activation ONCE for BOTH w1 (gate) and w3 (up)!
    mov.u32 %mb0, 0; mov.u32 %mb1, 0;
    add.u64 %rd30, %rd20, %rd28;
    @%p3 ld.global.nc.u32 %mb0, [%rd30 +  0];
    @%p3 ld.global.nc.u32 %mb1, [%rd30 + 16];

    add.u64 %rd30, %rd21, %rd29; ld.global.nc.u8 %r38, [%rd30];
    add.u64 %rd30, %rd22, %rd29; ld.global.nc.u8 %r39, [%rd30];
    setp.eq.u32 %p8, %r38, 0; shl.b32 %r40, %r38, 23; selp.u32 %r40, 0x00400000, %r40, %p8; mov.b32 %fas0, %r40;
    setp.eq.u32 %p8, %r39, 0; shl.b32 %r40, %r39, 23; selp.u32 %r40, 0x00400000, %r40, %p8; mov.b32 %fas1, %r40;

    // --- Gate (w1) ---
    add.u64 %rd31, %rd10, %rd23; add.u64 %rd31, %rd31, %rd27;
    ld.global.nc.u16 %hu0, [%rd31 + 0]; ld.global.nc.u16 %hu1, [%rd31 + 8];
    mov.b32 %raw0, {%hu0, %hu1};
    and.b32 %pm0, %raw0, 0x7777; prmt.b32 %pm2, 0x3C383000, 0x4C484440, %pm0;
    shr.u32 %pm1, %raw0, 16; and.b32 %pm1, %pm1, 0x7777; prmt.b32 %pm3, 0x3C383000, 0x4C484440, %pm1;
    shl.b32 %pse, %raw0, 4; and.b32 %pse, %pse, 0x80808080; and.b32 %pso, %raw0, 0x80808080;
    prmt.b32 %psg0, %pse, %pso, 0x5140; prmt.b32 %psg1, %pse, %pso, 0x7362;
    or.b32 %ma0, %pm2, %psg0; or.b32 %ma2, %pm3, %psg1;

    add.u64 %rd31, %rd10, %rd24; add.u64 %rd31, %rd31, %rd27;
    ld.global.nc.u16 %hu2, [%rd31 + 0]; ld.global.nc.u16 %hu3, [%rd31 + 8];
    mov.b32 %raw1, {%hu2, %hu3};
    and.b32 %pm0, %raw1, 0x7777; prmt.b32 %pm2, 0x3C383000, 0x4C484440, %pm0;
    shr.u32 %pm1, %raw1, 16; and.b32 %pm1, %pm1, 0x7777; prmt.b32 %pm3, 0x3C383000, 0x4C484440, %pm1;
    shl.b32 %pse, %raw1, 4; and.b32 %pse, %pse, 0x80808080; and.b32 %pso, %raw1, 0x80808080;
    prmt.b32 %psg0, %pse, %pso, 0x5140; prmt.b32 %psg1, %pse, %pso, 0x7362;
    or.b32 %ma1, %pm2, %psg0; or.b32 %ma3, %pm3, %psg1;

    mov.f32 %tb0, 0.0; mov.f32 %tb1, 0.0; mov.f32 %tb2, 0.0; mov.f32 %tb3, 0.0;
    mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32
        {%tb0, %tb1, %tb2, %tb3}, {%ma0, %ma1, %ma2, %ma3}, {%mb0, %mb1}, {%tb0, %tb1, %tb2, %tb3};
    add.u64 %rd32, %rd11, %rd25; add.u64 %rd32, %rd32, %rd29; ld.global.nc.u8 %r41, [%rd32];
    add.u64 %rd32, %rd11, %rd26; add.u64 %rd32, %rd32, %rd29; ld.global.nc.u8 %r42, [%rd32];
    setp.eq.u32 %p8, %r41, 0; shl.b32 %r40, %r41, 23; selp.u32 %r40, 0x00400000, %r40, %p8; mov.b32 %fws0, %r40;
    setp.eq.u32 %p8, %r42, 0; shl.b32 %r40, %r42, 23; selp.u32 %r40, 0x00400000, %r40, %p8; mov.b32 %fws1, %r40;
    mul.rn.f32 %fs0, %fws0, %fas0; mul.rn.f32 %fs1, %fws0, %fas1;
    mul.rn.f32 %fs2, %fws1, %fas0; mul.rn.f32 %fs3, %fws1, %fas1;
    fma.rn.f32 %fg0, %tb0, %fs0, %fg0; fma.rn.f32 %fg1, %tb1, %fs1, %fg1;
    fma.rn.f32 %fg2, %tb2, %fs2, %fg2; fma.rn.f32 %fg3, %tb3, %fs3, %fg3;

    // --- Up (w3) ---
    add.u64 %rd31, %rd12, %rd23; add.u64 %rd31, %rd31, %rd27;
    ld.global.nc.u16 %hu0, [%rd31 + 0]; ld.global.nc.u16 %hu1, [%rd31 + 8];
    mov.b32 %raw0, {%hu0, %hu1};
    and.b32 %pm0, %raw0, 0x7777; prmt.b32 %pm2, 0x3C383000, 0x4C484440, %pm0;
    shr.u32 %pm1, %raw0, 16; and.b32 %pm1, %pm1, 0x7777; prmt.b32 %pm3, 0x3C383000, 0x4C484440, %pm1;
    shl.b32 %pse, %raw0, 4; and.b32 %pse, %pse, 0x80808080; and.b32 %pso, %raw0, 0x80808080;
    prmt.b32 %psg0, %pse, %pso, 0x5140; prmt.b32 %psg1, %pse, %pso, 0x7362;
    or.b32 %ma0, %pm2, %psg0; or.b32 %ma2, %pm3, %psg1;

    add.u64 %rd31, %rd12, %rd24; add.u64 %rd31, %rd31, %rd27;
    ld.global.nc.u16 %hu2, [%rd31 + 0]; ld.global.nc.u16 %hu3, [%rd31 + 8];
    mov.b32 %raw1, {%hu2, %hu3};
    and.b32 %pm0, %raw1, 0x7777; prmt.b32 %pm2, 0x3C383000, 0x4C484440, %pm0;
    shr.u32 %pm1, %raw1, 16; and.b32 %pm1, %pm1, 0x7777; prmt.b32 %pm3, 0x3C383000, 0x4C484440, %pm1;
    shl.b32 %pse, %raw1, 4; and.b32 %pse, %pse, 0x80808080; and.b32 %pso, %raw1, 0x80808080;
    prmt.b32 %psg0, %pse, %pso, 0x5140; prmt.b32 %psg1, %pse, %pso, 0x7362;
    or.b32 %ma1, %pm2, %psg0; or.b32 %ma3, %pm3, %psg1;

    mov.f32 %tb0, 0.0; mov.f32 %tb1, 0.0; mov.f32 %tb2, 0.0; mov.f32 %tb3, 0.0;
    mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32
        {%tb0, %tb1, %tb2, %tb3}, {%ma0, %ma1, %ma2, %ma3}, {%mb0, %mb1}, {%tb0, %tb1, %tb2, %tb3};
    add.u64 %rd32, %rd13, %rd25; add.u64 %rd32, %rd32, %rd29; ld.global.nc.u8 %r41, [%rd32];
    add.u64 %rd32, %rd13, %rd26; add.u64 %rd32, %rd32, %rd29; ld.global.nc.u8 %r42, [%rd32];
    setp.eq.u32 %p8, %r41, 0; shl.b32 %r40, %r41, 23; selp.u32 %r40, 0x00400000, %r40, %p8; mov.b32 %fws0, %r40;
    setp.eq.u32 %p8, %r42, 0; shl.b32 %r40, %r42, 23; selp.u32 %r40, 0x00400000, %r40, %p8; mov.b32 %fws1, %r40;
    mul.rn.f32 %fs0, %fws0, %fas0; mul.rn.f32 %fs1, %fws0, %fas1;
    mul.rn.f32 %fs2, %fws1, %fas0; mul.rn.f32 %fs3, %fws1, %fas1;
    fma.rn.f32 %fu0, %tb0, %fs0, %fu0; fma.rn.f32 %fu1, %tb1, %fs1, %fu1;
    fma.rn.f32 %fu2, %tb2, %fs2, %fu2; fma.rn.f32 %fu3, %tb3, %fs3, %fu3;

    add.u32 %r35, %r35, 1;
    bra L_MGU_KB;

L_MGU_SRED:
    mov.u64 %rd30, s_red;
    shl.b32 %r43, %r12, 9; shl.b32 %r44, %r13, 4; add.u32 %r43, %r43, %r44;
    cvt.u64.u32 %rd31, %r43; add.u64 %rd31, %rd30, %rd31;
    st.shared.v4.f32 [%rd31 +    0], {%fg0, %fg1, %fg2, %fg3};
    st.shared.v4.f32 [%rd31 + 2048], {%fu0, %fu1, %fu2, %fu3};
    bar.sync 0;

    setp.ne.u32 %p9, %r12, 0;
    @%p9 bra L_MGU_SUB_NEXT;

    // Canonical binary-tree reduction for gate & up in warp 0
    cvt.u64.u32 %rd31, %r44; add.u64 %rd31, %rd30, %rd31;
    ld.shared.v4.f32 {%fg0, %fg1, %fg2, %fg3}, [%rd31 +    0];
    ld.shared.v4.f32 {%fx0, %fx1, %fx2, %fx3}, [%rd31 +  512];
    add.rn.f32 %fg0, %fg0, %fx0; add.rn.f32 %fg1, %fg1, %fx1;
    add.rn.f32 %fg2, %fg2, %fx2; add.rn.f32 %fg3, %fg3, %fx3;
    ld.shared.v4.f32 {%fx0, %fx1, %fx2, %fx3}, [%rd31 + 1024];
    ld.shared.v4.f32 {%fx4, %fx5, %fx6, %fx7}, [%rd31 + 1536];
    add.rn.f32 %fx0, %fx0, %fx4; add.rn.f32 %fx1, %fx1, %fx5;
    add.rn.f32 %fx2, %fx2, %fx6; add.rn.f32 %fx3, %fx3, %fx7;
    add.rn.f32 %fg0, %fg0, %fx0; add.rn.f32 %fg1, %fg1, %fx1;
    add.rn.f32 %fg2, %fg2, %fx2; add.rn.f32 %fg3, %fg3, %fx3;

    ld.shared.v4.f32 {%fu0, %fu1, %fu2, %fu3}, [%rd31 + 2048];
    ld.shared.v4.f32 {%fx0, %fx1, %fx2, %fx3}, [%rd31 + 2560];
    add.rn.f32 %fu0, %fu0, %fx0; add.rn.f32 %fu1, %fu1, %fx1;
    add.rn.f32 %fu2, %fu2, %fx2; add.rn.f32 %fu3, %fu3, %fx3;
    ld.shared.v4.f32 {%fx0, %fx1, %fx2, %fx3}, [%rd31 + 3072];
    ld.shared.v4.f32 {%fx4, %fx5, %fx6, %fx7}, [%rd31 + 3584];
    add.rn.f32 %fx0, %fx0, %fx4; add.rn.f32 %fx1, %fx1, %fx5;
    add.rn.f32 %fx2, %fx2, %fx6; add.rn.f32 %fx3, %fx3, %fx7;
    add.rn.f32 %fu0, %fu0, %fx0; add.rn.f32 %fu1, %fu1, %fx1;
    add.rn.f32 %fu2, %fu2, %fx2; add.rn.f32 %fu3, %fu3, %fx3;

    // Asymmetric clamped SwiGLU + routing weight multiply -> store to s_mid[tm, sub*16 + row]
    // Load s_rw[2*t] (%fv0) and s_rw[2*t + 1] (%fv1)
    cvt.u64.u32 %rd32, %r25; shl.b64 %rd32, %rd32, 2;
    mov.u64 %rd33, s_rw; add.u64 %rd33, %rd33, %rd32;
    ld.shared.f32 %fv0, [%rd33 + 0];
    ld.shared.f32 %fv1, [%rd33 + 4];
    neg.f32 %fv2, %flim;            // -limit

    // Helper: silu(min(g, limit)) * clamp(u, -limit, limit) * rw
    min.f32 %fg0, %fg0, %flim; min.f32 %fu0, %fu0, %flim; max.f32 %fu0, %fu0, %fv2;
    mul.rn.f32 %fx0, %fg0, 0fBFB8AA3B; ex2.approx.f32 %fx0, %fx0; add.rn.f32 %fx0, %fx0, 1.0; rcp.rn.f32 %fx0, %fx0;
    mul.rn.f32 %fx0, %fg0, %fx0; mul.rn.f32 %fx0, %fx0, %fu0; mul.rn.f32 %fx0, %fx0, %fv0;

    min.f32 %fg1, %fg1, %flim; min.f32 %fu1, %fu1, %flim; max.f32 %fu1, %fu1, %fv2;
    mul.rn.f32 %fx1, %fg1, 0fBFB8AA3B; ex2.approx.f32 %fx1, %fx1; add.rn.f32 %fx1, %fx1, 1.0; rcp.rn.f32 %fx1, %fx1;
    mul.rn.f32 %fx1, %fg1, %fx1; mul.rn.f32 %fx1, %fx1, %fu1; mul.rn.f32 %fx1, %fx1, %fv1;

    min.f32 %fg2, %fg2, %flim; min.f32 %fu2, %fu2, %flim; max.f32 %fu2, %fu2, %fv2;
    mul.rn.f32 %fx2, %fg2, 0fBFB8AA3B; ex2.approx.f32 %fx2, %fx2; add.rn.f32 %fx2, %fx2, 1.0; rcp.rn.f32 %fx2, %fx2;
    mul.rn.f32 %fx2, %fg2, %fx2; mul.rn.f32 %fx2, %fx2, %fu2; mul.rn.f32 %fx2, %fx2, %fv0;

    min.f32 %fg3, %fg3, %flim; min.f32 %fu3, %fu3, %flim; max.f32 %fu3, %fu3, %fv2;
    mul.rn.f32 %fx3, %fg3, 0fBFB8AA3B; ex2.approx.f32 %fx3, %fx3; add.rn.f32 %fx3, %fx3, 1.0; rcp.rn.f32 %fx3, %fx3;
    mul.rn.f32 %fx3, %fg3, %fx3; mul.rn.f32 %fx3, %fx3, %fu3; mul.rn.f32 %fx3, %fx3, %fv1;

    // Store into s_mid[tm*32 + sub*16 + g (+8)]
    mov.u64 %rd30, s_mid;
    shl.b32 %r45, %r25, 5; add.u32 %r45, %r45, %r32; add.u32 %r45, %r45, %r14;
    cvt.u64.u32 %rd31, %r45; shl.b64 %rd31, %rd31, 2; add.u64 %rd31, %rd30, %rd31;
    @%p4 st.shared.f32 [%rd31 +   0], %fx0;
    @%p4 st.shared.f32 [%rd31 +  32], %fx2;
    @%p5 st.shared.f32 [%rd31 + 128], %fx1;
    @%p5 st.shared.f32 [%rd31 + 160], %fx3;

L_MGU_SUB_NEXT:
    bar.sync 0;
    add.u32 %r31, %r31, 1;
    bra L_MGU_SUB;

L_MGU_QUANT:
    // Warp 0 quantizes each valid pair's 32-element s_mid[tm, 0..31] -> mid_q & mid_s!
    setp.ne.u32 %p9, %r12, 0;
    @%p9 bra L_MGU_RET;

    mov.u32 %r45, 0;                // tm = 0..n_valid
    shr.u32 %r46, %r3, 5;           // inter / 32
    mov.u32 %r47, %ctaid.x;         // n_blk
L_MGU_Q_LOOP:
    setp.ge.u32 %p10, %r45, %r9;
    @%p10 bra L_MGU_RET;

    shl.b32 %r43, %r45, 5; add.u32 %r43, %r43, %r13;
    cvt.u64.u32 %rd30, %r43; shl.b64 %rd30, %rd30, 2;
    mov.u64 %rd31, s_mid; add.u64 %rd31, %rd31, %rd30;
    ld.shared.f32 %fx0, [%rd31];

    abs.f32 %fx1, %fx0; max.f32 %fx1, %fx1, 0f38D1B717;
    shfl.sync.bfly.b32 %fx2, %fx1, 16, 0x1f, 0xffffffff; max.f32 %fx1, %fx1, %fx2;
    shfl.sync.bfly.b32 %fx2, %fx1,  8, 0x1f, 0xffffffff; max.f32 %fx1, %fx1, %fx2;
    shfl.sync.bfly.b32 %fx2, %fx1,  4, 0x1f, 0xffffffff; max.f32 %fx1, %fx1, %fx2;
    shfl.sync.bfly.b32 %fx2, %fx1,  2, 0x1f, 0xffffffff; max.f32 %fx1, %fx1, %fx2;
    shfl.sync.bfly.b32 %fx2, %fx1,  1, 0x1f, 0xffffffff; max.f32 %fx1, %fx1, %fx2;

    mul.rn.f32 %fx3, %fx1, 0f3B124925;
    mov.b32 %r38, %fx3;
    shr.u32 %r39, %r38, 23; and.b32 %r39, %r39, 0xFF;
    and.b32 %r40, %r38, 0x007FFFFF;
    setp.ne.u32 %p11, %r40, 0;
    selp.u32 %r41, 1, 0, %p11;
    add.u32 %r39, %r39, %r41;
    max.u32 %r39, %r39, 1;
    min.u32 %r39, %r39, 253;
    sub.u32 %r42, 254, %r39; shl.b32 %r42, %r42, 23; mov.b32 %fx4, %r42;
    mul.rn.f32 %fx5, %fx0, %fx4;
    min.f32 %fx5, %fx5, 0f43E00000; max.f32 %fx5, %fx5, 0fC3E00000;
    cvt.rn.satfinite.e4m3x2.f32 %he0, %fx5, %fx5;
    cvt.u32.u16 %r44, %he0; and.b32 %r44, %r44, 0xFF;

    add.u32 %r43, %r10, %r45;       // global pair idx = pair_base + tm
    mul.wide.u32 %rd32, %r43, %r3;
    add.u32 %r38, %r29, %r13; cvt.u64.u32 %rd33, %r38;
    add.u64 %rd32, %rd32, %rd33; add.u64 %rd32, %rd6, %rd32;
    st.global.u8 [%rd32], %r44;

    setp.eq.u32 %p11, %r13, 0;
    @!%p11 bra L_MGU_Q_NEXT;
    mul.wide.u32 %rd32, %r43, %r46;
    cvt.u64.u32 %rd33, %r47; add.u64 %rd32, %rd32, %rd33; add.u64 %rd32, %rd7, %rd32;
    st.global.u8 [%rd32], %r39;

L_MGU_Q_NEXT:
    add.u32 %r45, %r45, 1;
    bra L_MGU_Q_LOOP;

L_MGU_RET:
    ret;
}

// ============================================================================
// 10. dsv41_mxfp4_moe_down_scatter_sk4_tc
//     Batched Routed MXFP4 Down (w2) + Disjoint Slot Scatter into
//     `p_slots[(tok_m * topk + slot_k) * dim + n]` (0-ULP EP-invariant!).
//     grid = (dim / 16, num_tiles, 1), block = (128, 1, 1).
// ============================================================================
.visible .entry dsv41_mxfp4_moe_down_scatter_sk4_tc(
    .param .u64 p_mid_q,
    .param .u64 p_mid_s,
    .param .u64 p_tasks,
    .param .u64 p_tiles,
    .param .u64 p_pair_tok,
    .param .u64 p_pair_slot,
    .param .u64 p_slots_out,
    .param .u32 p_num_tiles,
    .param .u32 p_inter,
    .param .u32 p_dim,
    .param .u32 p_topk
)
{
    .shared .align 16 .f32 s_red[512];
    .shared .align 16 .u32 s_dst_row[8]; // tok_m * topk + slot_k
    .reg .pred %p<12>;
    .reg .u16  %hu<4>;
    .reg .u32  %r<44>, %ma<4>, %mb<2>, %raw0, %raw1, %pm<4>, %pse, %pso, %psg<2>;
    .reg .u64  %rd<28>;
    .reg .f32  %fa<4>, %tb<4>, %fx<8>, %fws0, %fws1, %fas0, %fas1, %fs<4>;

    ld.param.u32 %r0, [p_num_tiles];
    mov.u32 %r1, %ctaid.y;
    setp.ge.u32 %p0, %r1, %r0;
    @%p0 bra L_MDS_RET;

    ld.param.u64 %rd0, [p_mid_q];
    ld.param.u64 %rd1, [p_mid_s];
    ld.param.u64 %rd2, [p_tasks];
    ld.param.u64 %rd3, [p_tiles];
    ld.param.u64 %rd4, [p_pair_tok];
    ld.param.u64 %rd5, [p_pair_slot];
    ld.param.u64 %rd6, [p_slots_out];
    ld.param.u32 %r2,  [p_inter];
    ld.param.u32 %r3,  [p_dim];
    ld.param.u32 %r4,  [p_topk];

    cvt.u64.u32 %rd7, %r1; shl.b64 %rd7, %rd7, 2; add.u64 %rd7, %rd3, %rd7;
    ld.global.nc.u32 %r5, [%rd7];
    shr.u32 %r6, %r5, 16;           // task_idx
    and.b32 %r7, %r5, 0xFFFF; shl.b32 %r7, %r7, 3; // m_tile * 8

    cvt.u64.u32 %rd8, %r6; shl.b64 %rd8, %rd8, 6; add.u64 %rd8, %rd2, %rd8;
    ld.global.nc.u64 %rd9,  [%rd8 + 32]; // d_w2_q
    ld.global.nc.u64 %rd10, [%rd8 + 40]; // d_w2_s
    ld.global.nc.u32 %r8,   [%rd8 + 48]; // pair_off
    ld.global.nc.u32 %r9,   [%rd8 + 52]; // pair_cnt

    sub.u32 %r10, %r9, %r7; min.u32 %r10, %r10, 8; // n_valid
    add.u32 %r11, %r8, %r7;                        // pair_base

    mov.u32 %r12, %tid.x;
    shr.u32 %r13, %r12, 5;          // warp 0..3
    and.b32 %r14, %r12, 31;         // lane 0..31
    shr.u32 %r15, %r14, 2;          // g 0..7
    and.b32 %r16, %r14, 3;          // t 0..3

    setp.lt.u32 %p1, %r12, 8;
    @!%p1 bra L_MDS_SYNC0;
    setp.lt.u32 %p2, %r12, %r10;
    add.u32 %r17, %r11, %r12;
    cvt.u64.u32 %rd11, %r17; shl.b64 %rd11, %rd11, 2;
    mov.u32 %r18, 0; mov.u32 %r19, 0;
    add.u64 %rd12, %rd4, %rd11; @%p2 ld.global.nc.u32 %r18, [%rd12];
    add.u64 %rd12, %rd5, %rd11; @%p2 ld.global.nc.u32 %r19, [%rd12];
    mad.lo.u32 %r18, %r18, %r4, %r19; // dst_row = tok_m * topk + slot_k
    cvt.u64.u32 %rd13, %r12; shl.b64 %rd13, %rd13, 2;
    mov.u64 %rd14, s_dst_row; add.u64 %rd14, %rd14, %rd13;
    st.shared.u32 [%rd14], %r18;
L_MDS_SYNC0:
    bar.sync 0;

    mov.u32 %r20, %ctaid.x; shl.b32 %r20, %r20, 4; // n_base
    add.u32 %r21, %r20, %r15;                      // row0
    add.u32 %r22, %r21, 8;                         // row1
    setp.lt.u32 %p2, %r21, %r3;
    setp.lt.u32 %p3, %r22, %r3;

    shr.u32 %r23, %r2, 5;           // kb_total = inter / 32
    shr.u32 %r24, %r2, 1;           // inter / 2
    add.u32 %r25, %r23, 3; shr.u32 %r25, %r25, 2;
    mul.lo.u32 %r26, %r13, %r25;    // kb_start
    add.u32 %r27, %r26, %r25; min.u32 %r27, %r27, %r23; // kb_end

    shl.b32 %r28, %r16, 1; cvt.u64.u32 %rd15, %r28; // 2*t
    mul.wide.u32 %rd16, %r21, %r24; add.u64 %rd16, %rd16, %rd15; add.u64 %rd16, %rd9, %rd16;
    mul.wide.u32 %rd17, %r22, %r24; add.u64 %rd17, %rd17, %rd15; add.u64 %rd17, %rd9, %rd17;
    mul.wide.u32 %rd18, %r21, %r23; add.u64 %rd18, %rd10, %rd18;
    mul.wide.u32 %rd19, %r22, %r23; add.u64 %rd19, %rd10, %rd19;

    // mid_q indexed by flat pair = pair_base + g
    setp.lt.u32 %p4, %r15, %r10;
    sub.u32 %r29, %r10, 1;
    min.u32 %r30, %r15, %r29;
    add.u32 %r30, %r11, %r30;
    shl.b32 %r31, %r16, 2; cvt.u64.u32 %rd20, %r31; // 4*t
    mul.wide.u32 %rd21, %r30, %r2; add.u64 %rd21, %rd21, %rd20; add.u64 %rd21, %rd0, %rd21;

    shl.b32 %r32, %r16, 1;
    add.u32 %r33, %r32, 1;
    setp.lt.u32 %p5, %r32, %r10;
    setp.lt.u32 %p6, %r33, %r10;
    min.u32 %r34, %r32, %r29; add.u32 %r34, %r11, %r34;
    min.u32 %r35, %r33, %r29; add.u32 %r35, %r11, %r35;
    mul.wide.u32 %rd22, %r34, %r23; add.u64 %rd22, %rd1, %rd22;
    mul.wide.u32 %rd23, %r35, %r23; add.u64 %rd23, %rd1, %rd23;

    mov.f32 %fa0, 0.0; mov.f32 %fa1, 0.0; mov.f32 %fa2, 0.0; mov.f32 %fa3, 0.0;
    mov.u32 %r36, %r26;
L_MDS_KB:
    setp.ge.u32 %p7, %r36, %r27;
    @%p7 bra L_MDS_RED;

    shl.b32 %r37, %r36, 4; cvt.u64.u32 %rd24, %r37;
    shl.b32 %r38, %r36, 5; cvt.u64.u32 %rd25, %r38;
    cvt.u64.u32 %rd26, %r36;

    mov.u16 %hu0, 0; mov.u16 %hu1, 0;
    add.u64 %rd27, %rd16, %rd24;
    @%p2 ld.global.nc.u16 %hu0, [%rd27 + 0]; @%p2 ld.global.nc.u16 %hu1, [%rd27 + 8];
    mov.b32 %raw0, {%hu0, %hu1};
    and.b32 %pm0, %raw0, 0x7777; prmt.b32 %pm2, 0x3C383000, 0x4C484440, %pm0;
    shr.u32 %pm1, %raw0, 16; and.b32 %pm1, %pm1, 0x7777; prmt.b32 %pm3, 0x3C383000, 0x4C484440, %pm1;
    shl.b32 %pse, %raw0, 4; and.b32 %pse, %pse, 0x80808080; and.b32 %pso, %raw0, 0x80808080;
    prmt.b32 %psg0, %pse, %pso, 0x5140; prmt.b32 %psg1, %pse, %pso, 0x7362;
    or.b32 %ma0, %pm2, %psg0; or.b32 %ma2, %pm3, %psg1;

    mov.u16 %hu2, 0; mov.u16 %hu3, 0;
    add.u64 %rd27, %rd17, %rd24;
    @%p3 ld.global.nc.u16 %hu2, [%rd27 + 0]; @%p3 ld.global.nc.u16 %hu3, [%rd27 + 8];
    mov.b32 %raw1, {%hu2, %hu3};
    and.b32 %pm0, %raw1, 0x7777; prmt.b32 %pm2, 0x3C383000, 0x4C484440, %pm0;
    shr.u32 %pm1, %raw1, 16; and.b32 %pm1, %pm1, 0x7777; prmt.b32 %pm3, 0x3C383000, 0x4C484440, %pm1;
    shl.b32 %pse, %raw1, 4; and.b32 %pse, %pse, 0x80808080; and.b32 %pso, %raw1, 0x80808080;
    prmt.b32 %psg0, %pse, %pso, 0x5140; prmt.b32 %psg1, %pse, %pso, 0x7362;
    or.b32 %ma1, %pm2, %psg0; or.b32 %ma3, %pm3, %psg1;

    mov.u32 %mb0, 0; mov.u32 %mb1, 0;
    add.u64 %rd27, %rd21, %rd25;
    @%p4 ld.global.nc.u32 %mb0, [%rd27 +  0];
    @%p4 ld.global.nc.u32 %mb1, [%rd27 + 16];

    mov.f32 %tb0, 0.0; mov.f32 %tb1, 0.0; mov.f32 %tb2, 0.0; mov.f32 %tb3, 0.0;
    mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32
        {%tb0, %tb1, %tb2, %tb3}, {%ma0, %ma1, %ma2, %ma3}, {%mb0, %mb1}, {%tb0, %tb1, %tb2, %tb3};

    mov.u32 %r39, 0; mov.u32 %r40, 0;
    add.u64 %rd27, %rd18, %rd26; @%p2 ld.global.nc.u8 %r39, [%rd27];
    add.u64 %rd27, %rd19, %rd26; @%p3 ld.global.nc.u8 %r40, [%rd27];
    add.u64 %rd27, %rd22, %rd26; ld.global.nc.u8 %r41, [%rd27];
    add.u64 %rd27, %rd23, %rd26; ld.global.nc.u8 %r42, [%rd27];
    setp.eq.u32 %p8, %r39, 0; shl.b32 %r43, %r39, 23; selp.u32 %r43, 0x00400000, %r43, %p8; mov.b32 %fws0, %r43;
    setp.eq.u32 %p8, %r40, 0; shl.b32 %r43, %r40, 23; selp.u32 %r43, 0x00400000, %r43, %p8; mov.b32 %fws1, %r43;
    setp.eq.u32 %p8, %r41, 0; shl.b32 %r43, %r41, 23; selp.u32 %r43, 0x00400000, %r43, %p8; mov.b32 %fas0, %r43;
    setp.eq.u32 %p8, %r42, 0; shl.b32 %r43, %r42, 23; selp.u32 %r43, 0x00400000, %r43, %p8; mov.b32 %fas1, %r43;

    mul.rn.f32 %fs0, %fws0, %fas0; mul.rn.f32 %fs1, %fws0, %fas1;
    mul.rn.f32 %fs2, %fws1, %fas0; mul.rn.f32 %fs3, %fws1, %fas1;
    fma.rn.f32 %fa0, %tb0, %fs0, %fa0; fma.rn.f32 %fa1, %tb1, %fs1, %fa1;
    fma.rn.f32 %fa2, %tb2, %fs2, %fa2; fma.rn.f32 %fa3, %tb3, %fs3, %fa3;

    add.u32 %r36, %r36, 1;
    bra L_MDS_KB;

L_MDS_RED:
    mov.u64 %rd24, s_red;
    shl.b32 %r37, %r13, 9; shl.b32 %r38, %r14, 4; add.u32 %r37, %r37, %r38;
    cvt.u64.u32 %rd25, %r37; add.u64 %rd25, %rd24, %rd25;
    st.shared.v4.f32 [%rd25], {%fa0, %fa1, %fa2, %fa3};
    bar.sync 0;
    setp.ne.u32 %p9, %r13, 0;
    @%p9 bra L_MDS_RET;

    cvt.u64.u32 %rd25, %r38; add.u64 %rd25, %rd24, %rd25;
    ld.shared.v4.f32 {%fa0, %fa1, %fa2, %fa3}, [%rd25 +    0];
    ld.shared.v4.f32 {%fx0, %fx1, %fx2, %fx3}, [%rd25 +  512];
    add.rn.f32 %fa0, %fa0, %fx0; add.rn.f32 %fa1, %fa1, %fx1;
    add.rn.f32 %fa2, %fa2, %fx2; add.rn.f32 %fa3, %fa3, %fx3;
    ld.shared.v4.f32 {%fx0, %fx1, %fx2, %fx3}, [%rd25 + 1024];
    ld.shared.v4.f32 {%fx4, %fx5, %fx6, %fx7}, [%rd25 + 1536];
    add.rn.f32 %fx0, %fx0, %fx4; add.rn.f32 %fx1, %fx1, %fx5;
    add.rn.f32 %fx2, %fx2, %fx6; add.rn.f32 %fx3, %fx3, %fx7;
    add.rn.f32 %fa0, %fa0, %fx0; add.rn.f32 %fa1, %fa1, %fx1;
    add.rn.f32 %fa2, %fa2, %fx2; add.rn.f32 %fa3, %fa3, %fx3;

    cvt.u64.u32 %rd26, %r32; shl.b64 %rd26, %rd26, 2;
    mov.u64 %rd27, s_dst_row; add.u64 %rd27, %rd27, %rd26;
    ld.shared.u32 %r39, [%rd27 + 0];
    ld.shared.u32 %r40, [%rd27 + 4];

    and.pred %p7, %p5, %p2;
    and.pred %p8, %p5, %p3;
    and.pred %p9, %p6, %p2;
    and.pred %p10, %p6, %p3;

    mul.wide.u32 %rd24, %r39, %r3; cvt.u64.u32 %rd25, %r21; add.u64 %rd24, %rd24, %rd25;
    shl.b64 %rd24, %rd24, 2; add.u64 %rd24, %rd6, %rd24;
    @%p7 st.global.f32 [%rd24 +  0], %fa0;
    @%p8 st.global.f32 [%rd24 + 32], %fa2;

    mul.wide.u32 %rd24, %r40, %r3; add.u64 %rd24, %rd24, %rd25;
    shl.b64 %rd24, %rd24, 2; add.u64 %rd24, %rd6, %rd24;
    @%p9  st.global.f32 [%rd24 +  0], %fa1;
    @%p10 st.global.f32 [%rd24 + 32], %fa3;

L_MDS_RET:
    ret;
}

// ============================================================================
// 11. dsv41_moe_reduce_slots_add_shared_f32
//     Canonical binary-tree slot reduction + shared expert output (0-ULP EP-invariant!).
//     Supports topk == 6 (`((s0+s1)+(s2+s3))+(s4+s5)`) and topk == 3 (`(s0+s1)+s2`).
//     grid = (ceil(dim / 256), M, 1), block = (256, 1, 1).
// ============================================================================
.visible .entry dsv41_moe_reduce_slots_add_shared_f32(
    .param .u64 p_slots,
    .param .u64 p_shared,
    .param .u64 p_out,
    .param .u32 p_m,
    .param .u32 p_dim,
    .param .u32 p_topk
)
{
    .reg .pred %p<4>;
    .reg .u32  %r<8>;
    .reg .u64  %rd<12>;
    .reg .f32  %f<10>;

    ld.param.u64 %rd0, [p_slots];
    ld.param.u64 %rd1, [p_shared];
    ld.param.u64 %rd2, [p_out];
    ld.param.u32 %r0,  [p_m];
    ld.param.u32 %r1,  [p_dim];
    ld.param.u32 %r2,  [p_topk];

    mov.u32 %r3, %ctaid.x; shl.b32 %r3, %r3, 8; mov.u32 %r6, %tid.x; add.u32 %r3, %r3, %r6; // col
    mov.u32 %r4, %ctaid.y;                                                // m
    setp.ge.u32 %p0, %r3, %r1;
    setp.ge.u32 %p1, %r4, %r0;
    or.pred %p0, %p0, %p1;
    @%p0 bra L_MRS_RET;

    cvt.u64.u32 %rd3, %r1; shl.b64 %rd3, %rd3, 2;        // dim_bytes
    mul.lo.u32 %r5, %r4, %r2;
    mul.wide.u32 %rd4, %r5, %r1; cvt.u64.u32 %rd5, %r3; add.u64 %rd4, %rd4, %rd5;
    shl.b64 %rd4, %rd4, 2; add.u64 %rd4, %rd0, %rd4;     // &slots[m, 0, col]

    ld.global.nc.f32 %f0, [%rd4]; add.u64 %rd4, %rd4, %rd3;
    ld.global.nc.f32 %f1, [%rd4]; add.u64 %rd4, %rd4, %rd3;
    ld.global.nc.f32 %f2, [%rd4];
    add.rn.f32 %f6, %f0, %f1;
    setp.eq.u32 %p2, %r2, 3;
    @%p2 bra L_MRS_K3;
    // topk == 6: ((s0+s1) + (s2+s3)) + (s4+s5)
    add.u64 %rd4, %rd4, %rd3; ld.global.nc.f32 %f3, [%rd4];
    add.u64 %rd4, %rd4, %rd3; ld.global.nc.f32 %f4, [%rd4];
    add.u64 %rd4, %rd4, %rd3; ld.global.nc.f32 %f5, [%rd4];
    add.rn.f32 %f7, %f2, %f3;
    add.rn.f32 %f8, %f4, %f5;
    add.rn.f32 %f6, %f6, %f7;
    add.rn.f32 %f6, %f6, %f8;
    bra L_MRS_SH;
L_MRS_K3:
    add.rn.f32 %f6, %f6, %f2;
L_MRS_SH:
    mul.wide.u32 %rd6, %r4, %r1; add.u64 %rd6, %rd6, %rd5; shl.b64 %rd6, %rd6, 2;
    add.u64 %rd7, %rd1, %rd6;
    ld.global.nc.f32 %f9, [%rd7];
    add.rn.f32 %f6, %f6, %f9;
    add.u64 %rd8, %rd2, %rd6;
    st.global.f32 [%rd8], %f6;

L_MRS_RET:
    ret;
}

// ============================================================================
// 12. dsv41_bf16_gemm_f32
//     Coalesced warp-per-row BF16 GEMM (`Out[M, N] = X_f32[M, K] @ W_bf16[N, K]^T`).
//     0-ULP batch-invariant (exact same K-order for every (m, n)).
//     grid = (ceil(N/4), M, 1), block = (128, 1, 1).
// ============================================================================
.visible .entry dsv41_bf16_gemm_f32(
    .param .u64 p_x,
    .param .u64 p_w_bf16,
    .param .u64 p_out,
    .param .u32 p_m,
    .param .u32 p_n,
    .param .u32 p_k
)
{
    .reg .pred %p<4>;
    .reg .u32  %r<16>;
    .reg .u64  %rd<10>;
    .reg .f32  %f<14>;

    ld.param.u64 %rd0, [p_x];
    ld.param.u64 %rd1, [p_w_bf16];
    ld.param.u64 %rd2, [p_out];
    ld.param.u32 %r0,  [p_m];
    ld.param.u32 %r1,  [p_n];
    ld.param.u32 %r2,  [p_k];

    mov.u32 %r3, %tid.x;
    shr.u32 %r4, %r3, 5;            // warp 0..3
    and.b32 %r5, %r3, 31;           // lane 0..31
    mov.u32 %r6, %ctaid.x; shl.b32 %r6, %r6, 2; add.u32 %r6, %r6, %r4; // row n
    mov.u32 %r7, %ctaid.y;                                             // m
    setp.ge.u32 %p0, %r6, %r1;
    setp.ge.u32 %p1, %r7, %r0;
    or.pred %p0, %p0, %p1;
    @%p0 bra L_BFG_RET;

    mul.wide.u32 %rd3, %r7, %r2; shl.b64 %rd3, %rd3, 2; add.u64 %rd3, %rd0, %rd3; // &X[m, 0]
    mul.wide.u32 %rd4, %r6, %r2; shl.b64 %rd4, %rd4, 1; add.u64 %rd4, %rd1, %rd4; // &W[n, 0]

    mov.f32 %f0, 0.0;
    shl.b32 %r8, %r5, 2;            // k = lane * 4, step 128
L_BFG_K:
    setp.ge.u32 %p2, %r8, %r2;
    @%p2 bra L_BFG_RED;
    cvt.u64.u32 %rd5, %r8;
    shl.b64 %rd6, %rd5, 2; add.u64 %rd6, %rd3, %rd6;
    shl.b64 %rd7, %rd5, 1; add.u64 %rd7, %rd4, %rd7;
    ld.global.nc.v4.f32 {%f1, %f2, %f3, %f4}, [%rd6];
    ld.global.nc.v2.u32 {%r9, %r10}, [%rd7];
    shl.b32 %r11, %r9,  16; mov.b32 %f5, %r11;
    and.b32 %r12, %r9,  0xFFFF0000; mov.b32 %f6, %r12;
    shl.b32 %r13, %r10, 16; mov.b32 %f7, %r13;
    and.b32 %r14, %r10, 0xFFFF0000; mov.b32 %f8, %r14;
    fma.rn.f32 %f0, %f1, %f5, %f0;
    fma.rn.f32 %f0, %f2, %f6, %f0;
    fma.rn.f32 %f0, %f3, %f7, %f0;
    fma.rn.f32 %f0, %f4, %f8, %f0;
    add.u32 %r8, %r8, 128;
    bra L_BFG_K;

L_BFG_RED:
    shfl.sync.bfly.b32 %f9, %f0, 16, 0x1f, 0xffffffff; add.rn.f32 %f0, %f0, %f9;
    shfl.sync.bfly.b32 %f9, %f0,  8, 0x1f, 0xffffffff; add.rn.f32 %f0, %f0, %f9;
    shfl.sync.bfly.b32 %f9, %f0,  4, 0x1f, 0xffffffff; add.rn.f32 %f0, %f0, %f9;
    shfl.sync.bfly.b32 %f9, %f0,  2, 0x1f, 0xffffffff; add.rn.f32 %f0, %f0, %f9;
    shfl.sync.bfly.b32 %f9, %f0,  1, 0x1f, 0xffffffff; add.rn.f32 %f0, %f0, %f9;
    setp.eq.u32 %p3, %r5, 0;
    @!%p3 bra L_BFG_RET;
    mul.wide.u32 %rd8, %r7, %r1; cvt.u64.u32 %rd9, %r6; add.u64 %rd8, %rd8, %rd9;
    shl.b64 %rd8, %rd8, 2; add.u64 %rd8, %rd2, %rd8;
    st.global.f32 [%rd8], %f0;

L_BFG_RET:
    ret;
}

// ============================================================================
// 13. dsv41_rmsnorm_bf16w_f32
//     Exact RMSNorm (`eps = 1e-20`, `BF16` weights) for arbitrary `dim % 4 == 0`.
//     grid = (M, 1, 1), block = (256, 1, 1).
// ============================================================================
.visible .entry dsv41_rmsnorm_bf16w_f32(
    .param .u64 p_x,
    .param .u64 p_w_bf16,
    .param .u64 p_out,
    .param .u32 p_m,
    .param .u32 p_dim,
    .param .f32 p_eps
)
{
    .shared .align 4 .f32 s_wsum[8];
    .reg .pred %p<4>;
    .reg .u32  %r<16>;
    .reg .u64  %rd<10>;
    .reg .f32  %f<16>;

    ld.param.u64 %rd0, [p_x];
    ld.param.u64 %rd1, [p_w_bf16];
    ld.param.u64 %rd2, [p_out];
    ld.param.u32 %r0,  [p_m];
    ld.param.u32 %r1,  [p_dim];
    ld.param.f32 %f14, [p_eps];

    mov.u32 %r2, %ctaid.x;          // m
    mov.u32 %r3, %tid.x;            // 0..255
    shr.u32 %r4, %r3, 5;            // warp 0..7
    and.b32 %r5, %r3, 31;           // lane 0..31
    setp.ge.u32 %p0, %r2, %r0;
    @%p0 bra L_RMN_RET;

    mul.wide.u32 %rd3, %r2, %r1; shl.b64 %rd3, %rd3, 2;
    add.u64 %rd4, %rd0, %rd3;       // &x[m, 0]
    add.u64 %rd5, %rd2, %rd3;       // &out[m, 0]

    mov.f32 %f0, 0.0;
    shl.b32 %r6, %r3, 2;            // d = tid * 4, step 1024
L_RMN_P1:
    setp.ge.u32 %p1, %r6, %r1;
    @%p1 bra L_RMN_RED;
    cvt.u64.u32 %rd6, %r6; shl.b64 %rd6, %rd6, 2; add.u64 %rd6, %rd4, %rd6;
    ld.global.nc.v4.f32 {%f1, %f2, %f3, %f4}, [%rd6];
    fma.rn.f32 %f0, %f1, %f1, %f0;
    fma.rn.f32 %f0, %f2, %f2, %f0;
    fma.rn.f32 %f0, %f3, %f3, %f0;
    fma.rn.f32 %f0, %f4, %f4, %f0;
    add.u32 %r6, %r6, 1024;
    bra L_RMN_P1;

L_RMN_RED:
    shfl.sync.bfly.b32 %f5, %f0, 16, 0x1f, 0xffffffff; add.rn.f32 %f0, %f0, %f5;
    shfl.sync.bfly.b32 %f5, %f0,  8, 0x1f, 0xffffffff; add.rn.f32 %f0, %f0, %f5;
    shfl.sync.bfly.b32 %f5, %f0,  4, 0x1f, 0xffffffff; add.rn.f32 %f0, %f0, %f5;
    shfl.sync.bfly.b32 %f5, %f0,  2, 0x1f, 0xffffffff; add.rn.f32 %f0, %f0, %f5;
    shfl.sync.bfly.b32 %f5, %f0,  1, 0x1f, 0xffffffff; add.rn.f32 %f0, %f0, %f5;
    setp.eq.u32 %p2, %r5, 0;
    @!%p2 bra L_RMN_B0;
    cvt.u64.u32 %rd6, %r4; shl.b64 %rd6, %rd6, 2; mov.u64 %rd7, s_wsum; add.u64 %rd7, %rd7, %rd6;
    st.shared.f32 [%rd7], %f0;
L_RMN_B0:
    bar.sync 0;
    mov.u64 %rd7, s_wsum;
    ld.shared.f32 %f6,  [%rd7 +  0]; ld.shared.f32 %f7,  [%rd7 +  4];
    ld.shared.f32 %f8,  [%rd7 +  8]; ld.shared.f32 %f9,  [%rd7 + 12];
    ld.shared.f32 %f10, [%rd7 + 16]; ld.shared.f32 %f11, [%rd7 + 20];
    ld.shared.f32 %f12, [%rd7 + 24]; ld.shared.f32 %f13, [%rd7 + 28];
    add.rn.f32 %f6, %f6, %f7; add.rn.f32 %f8, %f8, %f9;
    add.rn.f32 %f10, %f10, %f11; add.rn.f32 %f12, %f12, %f13;
    add.rn.f32 %f6, %f6, %f8; add.rn.f32 %f10, %f10, %f12;
    add.rn.f32 %f6, %f6, %f10;
    cvt.rn.f32.u32 %f7, %r1;
    div.rn.f32 %f6, %f6, %f7;
    add.rn.f32 %f6, %f6, %f14;
    sqrt.rn.f32 %f6, %f6;
    rcp.rn.f32 %f15, %f6;           // rstd = 1 / sqrt(mean(x^2) + eps)

    shl.b32 %r6, %r3, 2;
L_RMN_P2:
    setp.ge.u32 %p1, %r6, %r1;
    @%p1 bra L_RMN_RET;
    cvt.u64.u32 %rd6, %r6;
    shl.b64 %rd7, %rd6, 2; add.u64 %rd8, %rd4, %rd7; add.u64 %rd9, %rd5, %rd7;
    shl.b64 %rd6, %rd6, 1; add.u64 %rd6, %rd1, %rd6;
    ld.global.nc.v4.f32 {%f1, %f2, %f3, %f4}, [%rd8];
    ld.global.nc.v2.u32 {%r9, %r10}, [%rd6];
    shl.b32 %r11, %r9,  16; mov.b32 %f5, %r11;
    and.b32 %r12, %r9,  0xFFFF0000; mov.b32 %f6, %r12;
    shl.b32 %r13, %r10, 16; mov.b32 %f7, %r13;
    and.b32 %r14, %r10, 0xFFFF0000; mov.b32 %f8, %r14;
    mul.rn.f32 %f1, %f1, %f15; mul.rn.f32 %f1, %f1, %f5;
    mul.rn.f32 %f2, %f2, %f15; mul.rn.f32 %f2, %f2, %f6;
    mul.rn.f32 %f3, %f3, %f15; mul.rn.f32 %f3, %f3, %f7;
    mul.rn.f32 %f4, %f4, %f15; mul.rn.f32 %f4, %f4, %f8;
    st.global.v4.f32 [%rd9], {%f1, %f2, %f3, %f4};
    add.u32 %r6, %r6, 1024;
    bra L_RMN_P2;

L_RMN_RET:
    ret;
}

// ============================================================================
// 14. dsv41_router_sqrtsoftplus_topk_f32
//     Exact Gate.forward: scores = sqrt(softplus(raw)), select top-k by
//     (scores + bias) with deterministic lower-index tie-break, gather
//     unbiased scores, normalize / (sum + 1e-20) * route_scale.
//     Supports n_experts <= 512, topk <= 8.
//     grid = (M, 1, 1), block = (1, 1, 1) (tiny 384-elem router per token).
// ============================================================================
.visible .entry dsv41_router_sqrtsoftplus_topk_f32(
    .param .u64 p_raw,
    .param .u64 p_bias,
    .param .u64 p_out_idx,
    .param .u64 p_out_w,
    .param .u32 p_m,
    .param .u32 p_ne,
    .param .u32 p_topk,
    .param .f32 p_rscale
)
{
    .shared .align 4 .f32 s_sc[512];
    .shared .align 4 .f32 s_bi[512];
    .reg .pred %p<6>;
    .reg .u32  %r<12>;
    .reg .u64  %rd<10>;
    .reg .f32  %f<14>;

    ld.param.u64 %rd0, [p_raw];
    ld.param.u64 %rd1, [p_bias];
    ld.param.u64 %rd2, [p_out_idx];
    ld.param.u64 %rd3, [p_out_w];
    ld.param.u32 %r0,  [p_m];
    ld.param.u32 %r1,  [p_ne];
    ld.param.u32 %r2,  [p_topk];
    ld.param.f32 %f13, [p_rscale];

    mov.u32 %r3, %ctaid.x;
    setp.ge.u32 %p0, %r3, %r0;
    @%p0 bra L_RT_RET;

    mul.wide.u32 %rd4, %r3, %r1; shl.b64 %rd4, %rd4, 2; add.u64 %rd4, %rd0, %rd4;
    mov.u32 %r4, 0;
L_RT_SC:
    setp.ge.u32 %p1, %r4, %r1;
    @%p1 bra L_RT_TOPK;
    cvt.u64.u32 %rd5, %r4; shl.b64 %rd5, %rd5, 2;
    add.u64 %rd6, %rd4, %rd5; ld.global.nc.f32 %f0, [%rd6];
    add.u64 %rd7, %rd1, %rd5; ld.global.nc.f32 %f1, [%rd7];
    // Stable softplus(x) = x > 20 ? x : log(1 + exp(x))
    setp.gt.f32 %p2, %f0, 0f41A00000;
    @%p2 mov.f32 %f2, %f0;
    @%p2 bra L_RT_SQRT;
    mul.rn.f32 %f3, %f0, 0f3FB8AA3B; // x * log2(e)
    ex2.approx.f32 %f3, %f3;
    add.rn.f32 %f3, %f3, 1.0;
    lg2.approx.f32 %f3, %f3;
    mul.rn.f32 %f2, %f3, 0f3F317218; // * ln(2)
L_RT_SQRT:
    max.f32 %f2, %f2, 0.0;
    sqrt.rn.f32 %f2, %f2;
    add.rn.f32 %f4, %f2, %f1;
    mov.u64 %rd8, s_sc; add.u64 %rd8, %rd8, %rd5; st.shared.f32 [%rd8], %f2;
    mov.u64 %rd9, s_bi; add.u64 %rd9, %rd9, %rd5; st.shared.f32 [%rd9], %f4;
    add.u32 %r4, %r4, 1;
    bra L_RT_SC;

L_RT_TOPK:
    mul.wide.u32 %rd6, %r3, %r2; shl.b64 %rd6, %rd6, 2;
    add.u64 %rd7, %rd2, %rd6;       // &out_idx[m, 0]
    add.u64 %rd8, %rd3, %rd6;       // &out_w[m, 0]
    mov.f32 %f10, 0.0;              // weight sum
    mov.u32 %r5, 0;
L_RT_K:
    setp.ge.u32 %p1, %r5, %r2;
    @%p1 bra L_RT_NORM;
    mov.f32 %f5, 0fFF7FFFFF;        // -FLT_MAX
    mov.u32 %r6, 0;
    mov.u32 %r4, 0;
L_RT_SCAN:
    setp.ge.u32 %p2, %r4, %r1;
    @%p2 bra L_RT_PICK;
    cvt.u64.u32 %rd5, %r4; shl.b64 %rd5, %rd5, 2;
    mov.u64 %rd9, s_bi; add.u64 %rd9, %rd9, %rd5;
    ld.shared.f32 %f6, [%rd9];
    setp.gt.f32 %p3, %f6, %f5;
    selp.f32 %f5, %f6, %f5, %p3;
    selp.u32 %r6, %r4, %r6, %p3;
    add.u32 %r4, %r4, 1;
    bra L_RT_SCAN;
L_RT_PICK:
    cvt.u64.u32 %rd5, %r6; shl.b64 %rd5, %rd5, 2;
    mov.u64 %rd9, s_bi; add.u64 %rd9, %rd9, %rd5;
    mov.f32 %f7, 0fFF800000;        // -inf
    st.shared.f32 [%rd9], %f7;
    mov.u64 %rd9, s_sc; add.u64 %rd9, %rd9, %rd5;
    ld.shared.f32 %f8, [%rd9];      // unbiased score!
    add.rn.f32 %f10, %f10, %f8;
    cvt.u64.u32 %rd5, %r5; shl.b64 %rd5, %rd5, 2;
    add.u64 %rd9, %rd7, %rd5; st.global.u32 [%rd9], %r6;
    add.u64 %rd9, %rd8, %rd5; st.global.f32 [%rd9], %f8;
    add.u32 %r5, %r5, 1;
    bra L_RT_K;

L_RT_NORM:
    add.rn.f32 %f10, %f10, 0f1E3CE508; // + 1e-20
    div.rn.f32 %f11, %f13, %f10;       // route_scale / (sum + 1e-20)
    mov.u32 %r5, 0;
L_RT_NW:
    setp.ge.u32 %p1, %r5, %r2;
    @%p1 bra L_RT_RET;
    cvt.u64.u32 %rd5, %r5; shl.b64 %rd5, %rd5, 2;
    add.u64 %rd9, %rd8, %rd5;
    ld.global.f32 %f8, [%rd9];
    mul.rn.f32 %f8, %f8, %f11;
    st.global.f32 [%rd9], %f8;
    add.u32 %r5, %r5, 1;
    bra L_RT_NW;

L_RT_RET:
    ret;
}

// ============================================================================
// 15. dsv41_embed_bf16_expand_hc_f32
//     Looks up BF16 embeddings for M token IDs and expands into hc_mult copies.
//     grid = (ceil(dim / 256), M, 1), block = (256, 1, 1).
// ============================================================================
.visible .entry dsv41_embed_bf16_expand_hc_f32(
    .param .u64 p_tok_ids,
    .param .u64 p_embed_bf16,
    .param .u64 p_h_out,
    .param .u32 p_m,
    .param .u32 p_dim,
    .param .u32 p_hc
)
{
    .reg .pred %p<4>;
    .reg .u16  %hu0;
    .reg .u32  %r<10>;
    .reg .u64  %rd<8>;
    .reg .f32  %f0;

    ld.param.u64 %rd0, [p_tok_ids];
    ld.param.u64 %rd1, [p_embed_bf16];
    ld.param.u64 %rd2, [p_h_out];
    ld.param.u32 %r0,  [p_m];
    ld.param.u32 %r1,  [p_dim];
    ld.param.u32 %r2,  [p_hc];

    mov.u32 %r3, %ctaid.x; shl.b32 %r3, %r3, 8; mov.u32 %r9, %tid.x; add.u32 %r3, %r3, %r9;
    mov.u32 %r4, %ctaid.y;
    setp.ge.u32 %p0, %r3, %r1;
    setp.ge.u32 %p1, %r4, %r0;
    or.pred %p0, %p0, %p1;
    @%p0 bra L_EMB_RET;

    cvt.u64.u32 %rd3, %r4; shl.b64 %rd3, %rd3, 2; add.u64 %rd3, %rd0, %rd3;
    ld.global.nc.u32 %r5, [%rd3];
    mul.wide.u32 %rd4, %r5, %r1; cvt.u64.u32 %rd5, %r3; add.u64 %rd4, %rd4, %rd5;
    shl.b64 %rd4, %rd4, 1; add.u64 %rd4, %rd1, %rd4;
    ld.global.nc.u16 %hu0, [%rd4];
    cvt.u32.u16 %r6, %hu0; shl.b32 %r6, %r6, 16; mov.b32 %f0, %r6;

    mul.lo.u32 %r7, %r4, %r2;
    cvt.u64.u32 %rd6, %r1; shl.b64 %rd6, %rd6, 2;
    mul.wide.u32 %rd7, %r7, %r1; add.u64 %rd7, %rd7, %rd5; shl.b64 %rd7, %rd7, 2;
    add.u64 %rd7, %rd2, %rd7;
    mov.u32 %r8, 0;
L_EMB_HC:
    setp.ge.u32 %p2, %r8, %r2;
    @%p2 bra L_EMB_RET;
    st.global.f32 [%rd7], %f0;
    add.u64 %rd7, %rd7, %rd6;
    add.u32 %r8, %r8, 1;
    bra L_EMB_HC;

L_EMB_RET:
    ret;
}

// ============================================================================
// 16. dsv41_f32_gemm_f32
//     Coalesced warp-per-row F32 GEMM (`Out[M, N] = X_f32[M, K] @ W_f32[N, K]^T`).
//     Used for mHC `hc_attn_fn` / `hc_ffn_fn` (`N=24, K=20480`). 0-ULP batch-invariant.
//     grid = (ceil(N/4), M, 1), block = (128, 1, 1).
// ============================================================================
.visible .entry dsv41_f32_gemm_f32(
    .param .u64 p_x,
    .param .u64 p_w,
    .param .u64 p_out,
    .param .u32 p_m,
    .param .u32 p_n,
    .param .u32 p_k
)
{
    .reg .pred %p<4>;
    .reg .u32  %r<10>;
    .reg .u64  %rd<10>;
    .reg .f32  %f<10>;

    ld.param.u64 %rd0, [p_x];
    ld.param.u64 %rd1, [p_w];
    ld.param.u64 %rd2, [p_out];
    ld.param.u32 %r0,  [p_m];
    ld.param.u32 %r1,  [p_n];
    ld.param.u32 %r2,  [p_k];

    mov.u32 %r3, %tid.x;
    shr.u32 %r4, %r3, 5;
    and.b32 %r5, %r3, 31;
    mov.u32 %r6, %ctaid.x; shl.b32 %r6, %r6, 2; add.u32 %r6, %r6, %r4;
    mov.u32 %r7, %ctaid.y;
    setp.ge.u32 %p0, %r6, %r1;
    setp.ge.u32 %p1, %r7, %r0;
    or.pred %p0, %p0, %p1;
    @%p0 bra L_F32G_RET;

    mul.wide.u32 %rd3, %r7, %r2; shl.b64 %rd3, %rd3, 2; add.u64 %rd3, %rd0, %rd3;
    mul.wide.u32 %rd4, %r6, %r2; shl.b64 %rd4, %rd4, 2; add.u64 %rd4, %rd1, %rd4;
    mov.f32 %f0, 0.0;
    shl.b32 %r8, %r5, 2;
L_F32G_K:
    setp.ge.u32 %p2, %r8, %r2;
    @%p2 bra L_F32G_RED;
    cvt.u64.u32 %rd5, %r8; shl.b64 %rd5, %rd5, 2;
    add.u64 %rd6, %rd3, %rd5;
    add.u64 %rd7, %rd4, %rd5;
    ld.global.nc.v4.f32 {%f1, %f2, %f3, %f4}, [%rd6];
    ld.global.nc.v4.f32 {%f5, %f6, %f7, %f8}, [%rd7];
    fma.rn.f32 %f0, %f1, %f5, %f0;
    fma.rn.f32 %f0, %f2, %f6, %f0;
    fma.rn.f32 %f0, %f3, %f7, %f0;
    fma.rn.f32 %f0, %f4, %f8, %f0;
    add.u32 %r8, %r8, 128;
    bra L_F32G_K;
L_F32G_RED:
    shfl.sync.bfly.b32 %f9, %f0, 16, 0x1f, 0xffffffff; add.rn.f32 %f0, %f0, %f9;
    shfl.sync.bfly.b32 %f9, %f0,  8, 0x1f, 0xffffffff; add.rn.f32 %f0, %f0, %f9;
    shfl.sync.bfly.b32 %f9, %f0,  4, 0x1f, 0xffffffff; add.rn.f32 %f0, %f0, %f9;
    shfl.sync.bfly.b32 %f9, %f0,  2, 0x1f, 0xffffffff; add.rn.f32 %f0, %f0, %f9;
    shfl.sync.bfly.b32 %f9, %f0,  1, 0x1f, 0xffffffff; add.rn.f32 %f0, %f0, %f9;
    setp.eq.u32 %p3, %r5, 0;
    @!%p3 bra L_F32G_RET;
    mul.wide.u32 %rd8, %r7, %r1; cvt.u64.u32 %rd9, %r6; add.u64 %rd8, %rd8, %rd9;
    shl.b64 %rd8, %rd8, 2; add.u64 %rd8, %rd2, %rd8;
    st.global.f32 [%rd8], %f0;
L_F32G_RET:
    ret;
}

// ============================================================================
// 17. dsv41_kv_ring_store_f32
//     Stores M KV rows `[M, head_dim]` into circular ring `ring[(base_pos+m) % ring_size]`.
//     grid = (ceil(head_dim/128), M, 1), block = (128, 1, 1).
// ============================================================================
.visible .entry dsv41_kv_ring_store_f32(
    .param .u64 p_kv,
    .param .u64 p_ring,
    .param .u32 p_base_pos,
    .param .u32 p_ring_size,
    .param .u32 p_m,
    .param .u32 p_hd
)
{
    .reg .pred %p<4>;
    .reg .u32  %r<10>;
    .reg .u64  %rd<8>;
    .reg .f32  %f0;

    ld.param.u64 %rd0, [p_kv];
    ld.param.u64 %rd1, [p_ring];
    ld.param.u32 %r0,  [p_base_pos];
    ld.param.u32 %r1,  [p_ring_size];
    ld.param.u32 %r2,  [p_m];
    ld.param.u32 %r3,  [p_hd];

    mov.u32 %r4, %ctaid.x; shl.b32 %r4, %r4, 7; mov.u32 %r8, %tid.x; add.u32 %r4, %r4, %r8;
    mov.u32 %r5, %ctaid.y;
    setp.ge.u32 %p0, %r4, %r3;
    setp.ge.u32 %p1, %r5, %r2;
    or.pred %p0, %p0, %p1;
    @%p0 bra L_KVR_RET;

    add.u32 %r6, %r0, %r5;
    rem.u32 %r7, %r6, %r1;
    mul.wide.u32 %rd2, %r5, %r3; cvt.u64.u32 %rd3, %r4; add.u64 %rd2, %rd2, %rd3; shl.b64 %rd2, %rd2, 2;
    add.u64 %rd2, %rd0, %rd2;
    mul.wide.u32 %rd4, %r7, %r3; add.u64 %rd4, %rd4, %rd3; shl.b64 %rd4, %rd4, 2;
    add.u64 %rd4, %rd1, %rd4;
    ld.global.nc.f32 %f0, [%rd2];
    st.global.f32 [%rd4], %f0;
L_KVR_RET:
    ret;
}

// ============================================================================
// 18. dsv41_mxfp4_fp4_gather_unpack_multislot_b16_e4m3
//     Gathers and unpacks up to `n_comp` (<= 512) FP4 compressed KV latents
//     per token across `batch_m` tokens from per-slot 288 B/latent FP4 caches
//     into contiguous `p_out[m, 0..n_comp, 512]` f32 for Tensor Core MQA!
//     Desc (32 B): { u64 d_pk_base, u64 d_sc_base, u64 d_c_idx, u32 n_comp, u32 pad }.
//     grid = (max_n_comp, batch_m, 1), block = (256, 1, 1).
// ============================================================================
.visible .entry dsv41_mxfp4_fp4_gather_unpack_multislot_b16_e4m3(
    .param .u64 p_desc,
    .param .u64 p_out,
    .param .u32 p_out_stride
)
{
    .reg .pred %p<6>;
    .reg .b16  %he0;
    .reg .b32  %hf0;
    .reg .f16  %h0, %h1;
    .reg .u32  %r<22>;
    .reg .s32  %si0;
    .reg .u64  %rd<12>;
    .reg .f32  %f<8>;

    ld.param.u64 %rd0, [p_desc];
    ld.param.u64 %rd1, [p_out];
    ld.param.u32 %r0,  [p_out_stride];

    mov.u32 %r1, %ctaid.x;          // k in 0..max_n_comp
    mov.u32 %r2, %ctaid.y;          // m in 0..batch_m
    mov.u32 %r3, %tid.x;            // byte_idx in 0..255 (covers 2 elements)

    mul.wide.u32 %rd2, %r2, 32;
    add.u64 %rd2, %rd0, %rd2;
    ld.global.nc.u32 %r4, [%rd2 + 24]; // n_comp
    setp.ge.u32 %p0, %r1, %r4;
    @%p0 bra L_F4GU_RET;

    ld.global.nc.u64 %rd3, [%rd2 +  0]; // d_pk_base
    ld.global.nc.u64 %rd4, [%rd2 +  8]; // d_sc_base
    ld.global.nc.u64 %rd5, [%rd2 + 16]; // d_c_idx (0 => iota)

    // Output address: p_out + ((m * out_stride + k) * 512 + 2 * tid) * 4
    mad.lo.u32 %r5, %r2, %r0, %r1;
    mul.wide.u32 %rd6, %r5, 512;
    shl.b32 %r6, %r3, 1;
    cvt.u64.u32 %rd7, %r6;
    add.u64 %rd6, %rd6, %rd7;
    shl.b64 %rd6, %rd6, 2;
    add.u64 %rd6, %rd1, %rd6;

    setp.eq.u64 %p1, %rd5, 0;
    @%p1 bra L_F4GU_IOTA;
    cvt.u64.u32 %rd8, %r1; shl.b64 %rd8, %rd8, 2; add.u64 %rd8, %rd5, %rd8;
    ld.global.nc.s32 %si0, [%rd8];
    setp.lt.s32 %p2, %si0, 0;
    @!%p2 bra L_F4GU_HAVE_ROW;
    mov.f32 %f0, 0.0;
    st.global.v2.f32 [%rd6], {%f0, %f0};
    ret;
L_F4GU_IOTA:
    mov.b32 %si0, %r1;
L_F4GU_HAVE_ROW:
    mov.b32 %r7, %si0;              // src_row >= 0

    // Load packed byte (2 E2M1 nibbles) and E4M3 scale for blk16 = tid >> 3
    mul.wide.u32 %rd9, %r7, 256;
    cvt.u64.u32 %rd10, %r3;
    add.u64 %rd9, %rd9, %rd10;
    add.u64 %rd9, %rd3, %rd9;
    ld.global.nc.u8 %r8, [%rd9];

    mul.wide.u32 %rd11, %r7, 32;
    shr.u32 %r9, %r3, 3;
    cvt.u64.u32 %rd10, %r9;
    add.u64 %rd11, %rd11, %rd10;
    add.u64 %rd11, %rd4, %rd11;
    ld.global.nc.u8 %r10, [%rd11];
    cvt.u16.u32 %he0, %r10;
    cvt.rn.f16x2.e4m3x2 %hf0, %he0;
    mov.b32 {%h0, %h1}, %hf0;
    cvt.f32.f16 %f0, %h0;           // scale_f32

    // Decode low nibble (%r11) and high nibble (%r12) via exact E2M1 -> E4M3 LUT -> f16x2 -> f32
    and.b32 %r11, %r8, 0x0F;
    shr.u32 %r12, %r8, 4;
    and.b32 %r12, %r12, 0x0F;

    // Exact E2M1 -> E4M3: bit3=sign, bits[2:0]=mag_code in 0..7 -> {0x00,0x30,0x38,0x3C,0x40,0x44,0x48,0x4C}
    and.b32 %r13, %r11, 7;
    and.b32 %r14, %r11, 8; shl.b32 %r14, %r14, 4; // sign << 7
    shl.b32 %r15, %r13, 2; add.u32 %r15, %r15, 0x30;
    setp.eq.u32 %p3, %r13, 0; selp.u32 %r15, 0, %r15, %p3;
    setp.eq.u32 %p4, %r13, 1; selp.u32 %r15, 0x30, %r15, %p4;
    // Wait: exact map for mag 0..7: 0->0x00, 1->0x30(0.5), 2->0x38(1.0), 3->0x3C(1.5), 4->0x40(2.0), 5->0x44(3.0), 6->0x48(4.0), 7->0x4C(6.0)!
    // Check formula: for m>=2: 0x30 + m*4 => 2:0x38, 3:0x3C, 4:0x40, 5:0x44, 6:0x48, 7:0x4C!! EXACT!!
    or.b32 %r15, %r15, %r14;

    and.b32 %r16, %r12, 7;
    and.b32 %r17, %r12, 8; shl.b32 %r17, %r17, 4;
    shl.b32 %r18, %r16, 2; add.u32 %r18, %r18, 0x30;
    setp.eq.u32 %p3, %r16, 0; selp.u32 %r18, 0, %r18, %p3;
    setp.eq.u32 %p4, %r16, 1; selp.u32 %r18, 0x30, %r18, %p4;
    or.b32 %r18, %r18, %r17;

    shl.b32 %r18, %r18, 8;
    or.b32 %r19, %r15, %r18;
    cvt.u16.u32 %he0, %r19;
    cvt.rn.f16x2.e4m3x2 %hf0, %he0;
    mov.b32 {%h0, %h1}, %hf0;
    cvt.f32.f16 %f1, %h0;
    cvt.f32.f16 %f2, %h1;
    mul.rn.f32 %f1, %f1, %f0;
    mul.rn.f32 %f2, %f2, %f0;
    st.global.v2.f32 [%rd6], {%f1, %f2};

L_F4GU_RET:
    ret;
}
"#;

/// Blackwell `sm_120a` (RTX PRO 6000 96 GB / RTX 5090) Native Hardware OCP MXFP4xFP8 Kernel!
/// Uses `mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e2m1.e4m3.f32.ue8m0`
/// (native hardware block-32 UE8M0 microscaling on Blackwell Tensor Cores!).
pub const COCOON_NV_DSV41_SM120_MXFP4_PTX: &str = r#"
.version 8.7
.target sm_120a
.address_size 64

// Native Blackwell MXFP4xFP8 Block-32 UE8M0 Tensor Core GEMM (Split-K4, BN=16, BM=8).
// `p_wq`: [N, K/2] packed E2M1, `p_ws`: [N, K/32] UE8M0
// `p_aq`: [M, K]   FP8 E4M3,    `p_as`: [M, K/32] UE8M0
// Requires K % 32 == 0. grid = (N/16, ceil(M/8), 1), block = (128, 1, 1).
.visible .entry dsv41_sm120_mxfp4_gemm_sk4_f32(
    .param .u64 p_aq,
    .param .u64 p_as,
    .param .u64 p_wq,
    .param .u64 p_ws,
    .param .u64 p_out,
    .param .u32 p_m,
    .param .u32 p_n,
    .param .u32 p_k
)
{
    .shared .align 16 .f32 s_red[512];
    .reg .pred %p<12>;
    .reg .u16  %hu<4>;
    .reg .u32  %r<36>;
    .reg .b32  %a<4>, %b<2>, %sfa, %sfb;
    .reg .u64  %rd<26>;
    .reg .f32  %c<4>, %fx<8>;

    ld.param.u64 %rd0, [p_aq];
    ld.param.u64 %rd1, [p_as];
    ld.param.u64 %rd2, [p_wq];
    ld.param.u64 %rd3, [p_ws];
    ld.param.u64 %rd4, [p_out];
    ld.param.u32 %r0,  [p_m];
    ld.param.u32 %r1,  [p_n];
    ld.param.u32 %r2,  [p_k];

    mov.u32 %r3, %tid.x;
    shr.u32 %r4, %r3, 5;            // warp 0..3
    and.b32 %r5, %r3, 31;           // lane 0..31
    shr.u32 %r6, %r5, 2;            // g 0..7
    and.b32 %r7, %r5, 3;            // t 0..3

    mov.u32 %r8, %ctaid.x; shl.b32 %r8, %r8, 4;
    mov.u32 %r9, %ctaid.y; shl.b32 %r9, %r9, 3;
    setp.ge.u32 %p0, %r8, %r1;
    setp.ge.u32 %p1, %r9, %r0;
    or.pred %p0, %p0, %p1;
    @%p0 bra L_S120_RET;

    shr.u32 %r11, %r2, 5;           // kb32_total = K / 32
    shr.u32 %r12, %r2, 1;           // K / 2
    add.u32 %r13, %r11, 3; shr.u32 %r13, %r13, 2;
    mul.lo.u32 %r14, %r4, %r13;
    add.u32 %r15, %r14, %r13; min.u32 %r15, %r15, %r11;

    add.u32 %r16, %r8, %r6;         // row0 = n_base + g
    add.u32 %r17, %r16, 8;          // row1 = n_base + g + 8
    setp.lt.u32 %p2, %r16, %r1;
    setp.lt.u32 %p3, %r17, %r1;
    shl.b32 %r18, %r7, 1; cvt.u64.u32 %rd5, %r18; // 2*t bytes (4 E2M1 nibbles)

    mul.wide.u32 %rd6, %r16, %r12; add.u64 %rd6, %rd6, %rd5; add.u64 %rd6, %rd2, %rd6;
    mul.wide.u32 %rd7, %r17, %r12; add.u64 %rd7, %rd7, %rd5; add.u64 %rd7, %rd2, %rd7;

    // scale_vec::1X (k=32): lane (g, t) provides 1 UE8M0 byte for row g (t<2) / row g+8 (t>=2)
    shr.u32 %r19, %r7, 1;
    shl.b32 %r20, %r19, 3;
    add.u32 %r21, %r16, %r20;
    setp.lt.u32 %p4, %r21, %r1;
    mul.wide.u32 %rd8, %r21, %r11; add.u64 %rd8, %rd3, %rd8;

    add.u32 %r22, %r9, %r6;
    setp.lt.u32 %p5, %r22, %r0;
    sub.u32 %r23, %r0, 1;
    min.u32 %r24, %r22, %r23;
    shl.b32 %r25, %r7, 2; cvt.u64.u32 %rd9, %r25; // 4*t bytes for FP8 B
    mul.wide.u32 %rd10, %r24, %r2; add.u64 %rd10, %rd10, %rd9; add.u64 %rd10, %rd0, %rd10;
    mul.wide.u32 %rd11, %r24, %r11; add.u64 %rd11, %rd1, %rd11;

    mov.f32 %c0, 0.0; mov.f32 %c1, 0.0; mov.f32 %c2, 0.0; mov.f32 %c3, 0.0;
    mov.u32 %r26, %r14;
L_S120_KB:
    setp.ge.u32 %p6, %r26, %r15;
    @%p6 bra L_S120_RED;

    shl.b32 %r27, %r26, 4; cvt.u64.u32 %rd12, %r27; // kb * 16 bytes (E2M1)
    shl.b32 %r28, %r26, 5; cvt.u64.u32 %rd13, %r28; // kb * 32 bytes (FP8)
    cvt.u64.u32 %rd14, %r26;                        // kb (1 scale byte)

    mov.u16 %hu0, 0; mov.u16 %hu1, 0; mov.u16 %hu2, 0; mov.u16 %hu3, 0;
    add.u64 %rd15, %rd6, %rd12;
    @%p2 ld.global.nc.u16 %hu0, [%rd15 + 0];
    @%p2 ld.global.nc.u16 %hu2, [%rd15 + 8];
    add.u64 %rd16, %rd7, %rd12;
    @%p3 ld.global.nc.u16 %hu1, [%rd16 + 0];
    @%p3 ld.global.nc.u16 %hu3, [%rd16 + 8];
    cvt.u32.u16 %a0, %hu0; cvt.u32.u16 %a1, %hu1;
    cvt.u32.u16 %a2, %hu2; cvt.u32.u16 %a3, %hu3;

    mov.u32 %b0, 0; mov.u32 %b1, 0;
    add.u64 %rd17, %rd10, %rd13;
    @%p5 ld.global.nc.u32 %b0, [%rd17 +  0];
    @%p5 ld.global.nc.u32 %b1, [%rd17 + 16];

    mov.u32 %sfa, 0; mov.u32 %sfb, 0;
    add.u64 %rd18, %rd8,  %rd14; @%p4 ld.global.nc.u8 %sfa, [%rd18];
    add.u64 %rd19, %rd11, %rd14; @%p5 ld.global.nc.u8 %sfb, [%rd19];

    mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e2m1.e4m3.f32.ue8m0
        {%c0, %c1, %c2, %c3},
        {%a0, %a1, %a2, %a3},
        {%b0, %b1},
        {%c0, %c1, %c2, %c3},
        %sfa, {0, 0},
        %sfb, {0, 0};

    add.u32 %r26, %r26, 1;
    bra L_S120_KB;

L_S120_RED:
    mov.u64 %rd20, s_red;
    shl.b32 %r30, %r4, 9; shl.b32 %r31, %r5, 4; add.u32 %r30, %r30, %r31;
    cvt.u64.u32 %rd21, %r30; add.u64 %rd21, %rd20, %rd21;
    st.shared.v4.f32 [%rd21], {%c0, %c1, %c2, %c3};
    bar.sync 0;
    setp.ne.u32 %p7, %r4, 0;
    @%p7 bra L_S120_RET;
    cvt.u64.u32 %rd21, %r31; add.u64 %rd21, %rd20, %rd21;
    ld.shared.v4.f32 {%c0,  %c1,  %c2,  %c3},  [%rd21 +    0];
    ld.shared.v4.f32 {%fx0, %fx1, %fx2, %fx3}, [%rd21 +  512];
    add.rn.f32 %c0, %c0, %fx0; add.rn.f32 %c1, %c1, %fx1;
    add.rn.f32 %c2, %c2, %fx2; add.rn.f32 %c3, %c3, %fx3;
    ld.shared.v4.f32 {%fx0, %fx1, %fx2, %fx3}, [%rd21 + 1024];
    ld.shared.v4.f32 {%fx4, %fx5, %fx6, %fx7}, [%rd21 + 1536];
    add.rn.f32 %fx0, %fx0, %fx4; add.rn.f32 %fx1, %fx1, %fx5;
    add.rn.f32 %fx2, %fx2, %fx6; add.rn.f32 %fx3, %fx3, %fx7;
    add.rn.f32 %c0, %c0, %fx0; add.rn.f32 %c1, %c1, %fx1;
    add.rn.f32 %c2, %c2, %fx2; add.rn.f32 %c3, %c3, %fx3;

    shl.b32 %r32, %r7, 1;
    add.u32 %r33, %r9, %r32;
    add.u32 %r34, %r33, 1;
    setp.lt.u32 %p8, %r33, %r0;
    setp.lt.u32 %p9, %r34, %r0;
    and.pred %p10, %p8, %p2; and.pred %p11, %p8, %p3;
    mul.wide.u32 %rd22, %r33, %r1; cvt.u64.u32 %rd23, %r16; add.u64 %rd22, %rd22, %rd23;
    shl.b64 %rd22, %rd22, 2; add.u64 %rd22, %rd4, %rd22;
    @%p10 st.global.f32 [%rd22 +  0], %c0;
    @%p11 st.global.f32 [%rd22 + 32], %c2;
    and.pred %p10, %p9, %p2; and.pred %p11, %p9, %p3;
    cvt.u64.u32 %rd24, %r1; shl.b64 %rd24, %rd24, 2; add.u64 %rd22, %rd22, %rd24;
    @%p10 st.global.f32 [%rd22 +  0], %c1;
    @%p11 st.global.f32 [%rd22 + 32], %c3;

L_S120_RET:
    ret;
}
"#;
