//! Isolated Hopper SM90a Block-Library Fast Kernels v2 (`ptx_hopper_i2_fast2`).
//!
//! 1. `q_blocks_rmsnorm_v4`                       - Vectorized v4.f32 plain RMSNorm (H % 4 == 0)
//! 2. `q_blocks_i2_msg_gate_prep_bf16`            - Vectorized v4.f32 RMSNorm(x, msg) -> BF16 [M, 2*H]
//! 3. `q_blocks_bf16_smalln_sk_wgmma`             - 3-stage Split-K BF16 WGMMA (1 <= N <= 64, K % 64 == 0)
//! 4. `q_blocks_bf16_k64_dual_msg_apply_wgmma`    - Fused K=64 dual BF16 WGMMA + (1-tanh(f))*x + tanh(g)*msg
//! 5. `q_blocks_i2_sconv_static_par`              - 2D-parallel k=4 static causal ShortConv (0-ULP vs serial)
//! 6. `q_blocks_i2_sconv_dynamic_par`             - 2D-parallel k=4 dynamic causal ShortConv (0-ULP vs serial)
//! 7. `q_blocks_i2_qkvr_prep_v2`                  - Single-launch B=1..64 batched/prefill Q/K/V/R prep
//! 8. `q_blocks_moe_bucket_1cta`                  - Single-CTA parallel-bitmask MoE bucketing (M <= 64, E <= 256)
//! 9. `q_blocks_i2_attn_res_mix_h2304`            - 576t (18-warp) 1-pass AttnRes (H <= 2304, zero %sb/%qb)
//! 10. `q_blocks_i2_sconv_static_v4_dec`          - Vectorized v4.f32 decode static ShortConv (dual + res_add)
//! 11. `q_blocks_strip_pad_f32`                   - 1-launch 2D [rows, v_pad] -> [rows, v_unpad] copy
//!
//! Pure ASCII PTX 8.4 (`sm_90a`), explicit `.rn` rounding on every FP32 op.

pub const HOPPER_I2_FAST2_PTX: &str = r#"
.version 8.4
.target sm_90a
.address_size 64

// 1. q_blocks_rmsnorm_v4: vectorized v4.f32 plain RMSNorm (y = x * inv * w_bf16, H % 4 == 0)
//    Grid = (M, 1, 1), Block = (256, 1, 1). 0-ULP BI.
.visible .entry q_blocks_rmsnorm_v4(
    .param .u64 p_x, .param .u64 p_w_bf16, .param .u64 p_out, .param .u32 p_H, .param .f32 p_eps
)
.maxntid 256, 1, 1
{
    .shared .align 16 .f32 s_warp[8];
    .reg .pred %p0;
    .reg .u32 %tx, %m, %H, %Hv, %warp, %lane, %iv, %u0, %u1, %bf;
    .reg .u64 %px, %pw, %po, %row4, %off, %addr;
    .reg .f32 %eps, %ss, %o, %inv, %hf, %v0, %v1, %v2, %v3, %w0, %w1, %w2, %w3, %t0, %t1;
    ld.param.u64 %px, [p_x]; ld.param.u64 %pw, [p_w_bf16]; ld.param.u64 %po, [p_out];
    ld.param.u32 %H, [p_H]; ld.param.f32 %eps, [p_eps];
    mov.u32 %tx, %tid.x; mov.u32 %m, %ctaid.x; shr.u32 %warp, %tx, 5; and.b32 %lane, %tx, 31; shr.u32 %Hv, %H, 2;
    mul.wide.u32 %row4, %m, %H; shl.b64 %row4, %row4, 2; add.u64 %px, %px, %row4; add.u64 %po, %po, %row4;
    mov.f32 %ss, 0.0; mov.u32 %iv, %tx;
L_RN4_S:
    setp.ge.u32 %p0, %iv, %Hv; @%p0 bra L_RN4_R;
    mul.wide.u32 %off, %iv, 16; add.u64 %addr, %px, %off; ld.global.nc.v4.f32 {%v0, %v1, %v2, %v3}, [%addr];
    fma.rn.f32 %ss, %v0, %v0, %ss; fma.rn.f32 %ss, %v1, %v1, %ss; fma.rn.f32 %ss, %v2, %v2, %ss; fma.rn.f32 %ss, %v3, %v3, %ss;
    add.u32 %iv, %iv, 256; bra L_RN4_S;
L_RN4_R:
    shfl.sync.bfly.b32 %o, %ss, 16, 31, 0xffffffff; add.rn.f32 %ss, %ss, %o;
    shfl.sync.bfly.b32 %o, %ss,  8, 31, 0xffffffff; add.rn.f32 %ss, %ss, %o;
    shfl.sync.bfly.b32 %o, %ss,  4, 31, 0xffffffff; add.rn.f32 %ss, %ss, %o;
    shfl.sync.bfly.b32 %o, %ss,  2, 31, 0xffffffff; add.rn.f32 %ss, %ss, %o;
    shfl.sync.bfly.b32 %o, %ss,  1, 31, 0xffffffff; add.rn.f32 %ss, %ss, %o;
    setp.eq.u32 %p0, %lane, 0; mov.u64 %addr, s_warp; cvt.u64.u32 %off, %warp; shl.b64 %off, %off, 2; add.u64 %addr, %addr, %off;
    @%p0 st.shared.f32 [%addr], %ss; bar.sync 0;
    ld.shared.v4.f32 {%v0, %v1, %v2, %v3}, [s_warp + 0]; ld.shared.v4.f32 {%w0, %w1, %w2, %w3}, [s_warp + 16];
    add.rn.f32 %ss, %v0, %v1; add.rn.f32 %t0, %v2, %v3; add.rn.f32 %ss, %ss, %t0;
    add.rn.f32 %t0, %w0, %w1; add.rn.f32 %t1, %w2, %w3; add.rn.f32 %t0, %t0, %t1; add.rn.f32 %ss, %ss, %t0;
    cvt.rn.f32.u32 %hf, %H; div.rn.f32 %ss, %ss, %hf; add.rn.f32 %ss, %ss, %eps; rsqrt.approx.f32 %inv, %ss;
    mov.u32 %iv, %tx;
L_RN4_O:
    setp.ge.u32 %p0, %iv, %Hv; @%p0 bra L_RN4_X;
    mul.wide.u32 %off, %iv, 16; add.u64 %addr, %px, %off; ld.global.nc.v4.f32 {%v0, %v1, %v2, %v3}, [%addr];
    mul.wide.u32 %off, %iv, 8; add.u64 %addr, %pw, %off; ld.global.nc.v2.u32 {%u0, %u1}, [%addr];
    shl.b32 %bf, %u0, 16; mov.b32 %w0, %bf; and.b32 %bf, %u0, 0xFFFF0000; mov.b32 %w1, %bf;
    shl.b32 %bf, %u1, 16; mov.b32 %w2, %bf; and.b32 %bf, %u1, 0xFFFF0000; mov.b32 %w3, %bf;
    mul.rn.f32 %v0, %v0, %inv; mul.rn.f32 %v0, %v0, %w0; mul.rn.f32 %v1, %v1, %inv; mul.rn.f32 %v1, %v1, %w1;
    mul.rn.f32 %v2, %v2, %inv; mul.rn.f32 %v2, %v2, %w2; mul.rn.f32 %v3, %v3, %inv; mul.rn.f32 %v3, %v3, %w3;
    mul.wide.u32 %off, %iv, 16; add.u64 %addr, %po, %off; st.global.v4.f32 [%addr], {%v0, %v1, %v2, %v3};
    add.u32 %iv, %iv, 256; bra L_RN4_O;
L_RN4_X: ret;
}

// 2. q_blocks_i2_msg_gate_prep_bf16: v4.f32 unweighted RMSNorm(x, msg) -> BF16 [M, 2*H]
//    Grid = (M, 2, 1), Block = (256, 1, 1). H % 4 == 0. 0-ULP BI.
.visible .entry q_blocks_i2_msg_gate_prep_bf16(
    .param .u64 p_x, .param .u64 p_msg, .param .u64 p_cat_bf16, .param .u32 p_H, .param .f32 p_eps
)
.maxntid 256, 1, 1
{
    .shared .align 16 .f32 s_warp[8];
    .reg .pred %p0;
    .reg .u32 %tx, %m, %wh, %H, %Hv, %warp, %lane, %iv;
    .reg .b32 %hb0, %hb1;
    .reg .u64 %psrc, %pcat, %off, %addr;
    .reg .f32 %eps, %ss, %o, %inv, %hf, %v0, %v1, %v2, %v3, %w0, %w1, %w2, %w3, %t0, %t1;
    ld.param.u32 %H, [p_H]; ld.param.f32 %eps, [p_eps];
    mov.u32 %tx, %tid.x; mov.u32 %m, %ctaid.x; mov.u32 %wh, %ctaid.y;
    setp.eq.u32 %p0, %wh, 0; @%p0 ld.param.u64 %psrc, [p_x]; @!%p0 ld.param.u64 %psrc, [p_msg];
    ld.param.u64 %pcat, [p_cat_bf16];
    shr.u32 %warp, %tx, 5; and.b32 %lane, %tx, 31; shr.u32 %Hv, %H, 2;
    mul.wide.u32 %off, %m, %H; shl.b64 %off, %off, 2; add.u64 %psrc, %psrc, %off;
    shl.b32 %iv, %m, 1; add.u32 %iv, %iv, %wh; mul.wide.u32 %off, %iv, %H; shl.b64 %off, %off, 1; add.u64 %pcat, %pcat, %off;
    mov.f32 %ss, 0.0; mov.u32 %iv, %tx;
L_MPB_S:
    setp.ge.u32 %p0, %iv, %Hv; @%p0 bra L_MPB_R;
    mul.wide.u32 %off, %iv, 16; add.u64 %addr, %psrc, %off; ld.global.nc.v4.f32 {%v0, %v1, %v2, %v3}, [%addr];
    fma.rn.f32 %ss, %v0, %v0, %ss; fma.rn.f32 %ss, %v1, %v1, %ss; fma.rn.f32 %ss, %v2, %v2, %ss; fma.rn.f32 %ss, %v3, %v3, %ss;
    add.u32 %iv, %iv, 256; bra L_MPB_S;
L_MPB_R:
    shfl.sync.bfly.b32 %o, %ss, 16, 31, 0xffffffff; add.rn.f32 %ss, %ss, %o;
    shfl.sync.bfly.b32 %o, %ss,  8, 31, 0xffffffff; add.rn.f32 %ss, %ss, %o;
    shfl.sync.bfly.b32 %o, %ss,  4, 31, 0xffffffff; add.rn.f32 %ss, %ss, %o;
    shfl.sync.bfly.b32 %o, %ss,  2, 31, 0xffffffff; add.rn.f32 %ss, %ss, %o;
    shfl.sync.bfly.b32 %o, %ss,  1, 31, 0xffffffff; add.rn.f32 %ss, %ss, %o;
    setp.eq.u32 %p0, %lane, 0; mov.u64 %addr, s_warp; cvt.u64.u32 %off, %warp; shl.b64 %off, %off, 2; add.u64 %addr, %addr, %off;
    @%p0 st.shared.f32 [%addr], %ss; bar.sync 0;
    ld.shared.v4.f32 {%v0, %v1, %v2, %v3}, [s_warp + 0]; ld.shared.v4.f32 {%w0, %w1, %w2, %w3}, [s_warp + 16];
    add.rn.f32 %ss, %v0, %v1; add.rn.f32 %t0, %v2, %v3; add.rn.f32 %ss, %ss, %t0;
    add.rn.f32 %t0, %w0, %w1; add.rn.f32 %t1, %w2, %w3; add.rn.f32 %t0, %t0, %t1; add.rn.f32 %ss, %ss, %t0;
    cvt.rn.f32.u32 %hf, %H; div.rn.f32 %ss, %ss, %hf; add.rn.f32 %ss, %ss, %eps; rsqrt.approx.f32 %inv, %ss;
    mov.u32 %iv, %tx;
L_MPB_O:
    setp.ge.u32 %p0, %iv, %Hv; @%p0 bra L_MPB_X;
    mul.wide.u32 %off, %iv, 16; add.u64 %addr, %psrc, %off; ld.global.nc.v4.f32 {%v0, %v1, %v2, %v3}, [%addr];
    mul.rn.f32 %v0, %v0, %inv; mul.rn.f32 %v1, %v1, %inv; mul.rn.f32 %v2, %v2, %inv; mul.rn.f32 %v3, %v3, %inv;
    cvt.rn.bf16x2.f32 %hb0, %v1, %v0; cvt.rn.bf16x2.f32 %hb1, %v3, %v2;
    mul.wide.u32 %off, %iv, 8; add.u64 %addr, %pcat, %off; st.global.v2.b32 [%addr], {%hb0, %hb1};
    add.u32 %iv, %iv, 256; bra L_MPB_O;
L_MPB_X: ret;
}

// 3. q_blocks_bf16_smalln_sk_wgmma: 3-stage Split-K BF16 WGMMA (1 <= N <= 64, K % 64 == 0, BF16 X)
//    Grid = (ceil(M/64), sk, 1 or 2), Block = (128, 1, 1). Static SMEM = 48 KiB. 0-ULP BI.
.visible .entry q_blocks_bf16_smalln_sk_wgmma(
    .param .u64 p_x_bf16, .param .u64 p_wa, .param .u64 p_oa,
    .param .u64 p_wb, .param .u64 p_ob,
    .param .u32 p_M, .param .u32 p_N, .param .u32 p_K, .param .u32 p_sk
)
.maxntid 128, 1, 1
{
    .shared .align 1024 .b8 s_buf[49152];
    .reg .pred %p<10>, %pw0, %pw1, %pw2, %pw3;
    .reg .u32 %r<36>;
    .reg .u64 %rd<22>, %rd_x0, %rd_x1, %rd_x2, %rd_x3, %rd_w0, %rd_w1, %rd_w2, %rd_w3;
    .reg .u64 %rd_sx0, %rd_sw0, %rd_da0, %rd_da, %rd_db, %rd_ta, %rd_tb, %rd_kbb;
    .reg .f32 %fa<32>;
    .reg .b32 %z0;
    ld.param.u64 %rd0, [p_x_bf16];
    mov.u32 %r28, %ctaid.z; setp.eq.u32 %p0, %r28, 0;
    @%p0 ld.param.u64 %rd1, [p_wa]; @%p0 ld.param.u64 %rd2, [p_oa];
    @!%p0 ld.param.u64 %rd1, [p_wb]; @!%p0 ld.param.u64 %rd2, [p_ob];
    ld.param.u32 %r10, [p_M]; ld.param.u32 %r11, [p_N]; ld.param.u32 %r12, [p_K]; ld.param.u32 %r13, [p_sk];
    mov.u32 %r0, %tid.x; shr.u32 %r1, %r0, 5; and.b32 %r2, %r0, 31; shr.u32 %r3, %r2, 2; and.b32 %r4, %r2, 3;
    mov.u32 %r6, %ctaid.x; shl.b32 %r6, %r6, 6; // m_base
    mov.u32 %r7, %ctaid.y; // sid in 0..sk-1
    shr.u32 %r14, %r12, 6; // total bk = K / 64
    mul.lo.u32 %r15, %r7, %r14; div.u32 %r15, %r15, %r13; // kb_start
    add.u32 %r29, %r7, 1; mul.lo.u32 %r16, %r29, %r14; div.u32 %r16, %r16, %r13; // kb_end
    sub.u32 %r17, %r16, %r15; setp.eq.u32 %p0, %r17, 0; @%p0 bra L_SN_EXIT;
    sub.u32 %r18, %r10, 1; // M - 1
    sub.u32 %r19, %r11, 1; // N - 1
    and.b32 %r20, %r0, 7; shr.u32 %r21, %r0, 3; and.b32 %r22, %r21, 7; xor.b32 %r22, %r20, %r22;
    shl.b32 %r23, %r21, 7; shl.b32 %r22, %r22, 4; add.u32 %r23, %r23, %r22; cvt.u64.u32 %rd5, %r23;
    shl.b32 %r24, %r20, 4; cvt.u64.u32 %rd6, %r24; // col byte off
    shl.b32 %r25, %r15, 7; cvt.u64.u32 %rd7, %r25; add.u64 %rd6, %rd6, %rd7; // + kb_start * 128 B
    // X pointers (4 rows per thread, clamped to M-1)
    add.u32 %r26, %r6, %r21; min.u32 %r26, %r26, %r18; mul.wide.u32 %rd_x0, %r26, %r12; shl.b64 %rd_x0, %rd_x0, 1; add.u64 %rd_x0, %rd_x0, %rd6; add.u64 %rd_x0, %rd0, %rd_x0;
    add.u32 %r26, %r6, %r21; add.u32 %r26, %r26, 16; min.u32 %r26, %r26, %r18; mul.wide.u32 %rd_x1, %r26, %r12; shl.b64 %rd_x1, %rd_x1, 1; add.u64 %rd_x1, %rd_x1, %rd6; add.u64 %rd_x1, %rd0, %rd_x1;
    add.u32 %r26, %r6, %r21; add.u32 %r26, %r26, 32; min.u32 %r26, %r26, %r18; mul.wide.u32 %rd_x2, %r26, %r12; shl.b64 %rd_x2, %rd_x2, 1; add.u64 %rd_x2, %rd_x2, %rd6; add.u64 %rd_x2, %rd0, %rd_x2;
    add.u32 %r26, %r6, %r21; add.u32 %r26, %r26, 48; min.u32 %r26, %r26, %r18; mul.wide.u32 %rd_x3, %r26, %r12; shl.b64 %rd_x3, %rd_x3, 1; add.u64 %rd_x3, %rd_x3, %rd6; add.u64 %rd_x3, %rd0, %rd_x3;
    // W pointers (4 rows per thread, predicated < N, clamped to N-1)
    setp.lt.u32 %pw0, %r21, %r11; min.u32 %r26, %r21, %r19; mul.wide.u32 %rd_w0, %r26, %r12; shl.b64 %rd_w0, %rd_w0, 1; add.u64 %rd_w0, %rd_w0, %rd6; add.u64 %rd_w0, %rd1, %rd_w0;
    add.u32 %r27, %r21, 16; setp.lt.u32 %pw1, %r27, %r11; min.u32 %r26, %r27, %r19; mul.wide.u32 %rd_w1, %r26, %r12; shl.b64 %rd_w1, %rd_w1, 1; add.u64 %rd_w1, %rd_w1, %rd6; add.u64 %rd_w1, %rd1, %rd_w1;
    add.u32 %r27, %r21, 32; setp.lt.u32 %pw2, %r27, %r11; min.u32 %r26, %r27, %r19; mul.wide.u32 %rd_w2, %r26, %r12; shl.b64 %rd_w2, %rd_w2, 1; add.u64 %rd_w2, %rd_w2, %rd6; add.u64 %rd_w2, %rd1, %rd_w2;
    add.u32 %r27, %r21, 48; setp.lt.u32 %pw3, %r27, %r11; min.u32 %r26, %r27, %r19; mul.wide.u32 %rd_w3, %r26, %r12; shl.b64 %rd_w3, %rd_w3, 1; add.u64 %rd_w3, %rd_w3, %rd6; add.u64 %rd_w3, %rd1, %rd_w3;
    mov.u64 %rd8, s_buf; add.u64 %rd_sx0, %rd8, %rd5; add.u64 %rd_sw0, %rd_sx0, 8192;
    and.b64 %rd_da0, %rd8, 0x3FFFF; shr.b64 %rd_da0, %rd_da0, 4; or.b64 %rd_da0, %rd_da0, 0x4000004000010000;
    mov.b32 %z0, 0;
    // Zero out-of-bounds W rows (>= N) in all 3 SMEM stages once so WGMMA never reads garbage/NaN
    @!%pw0 st.shared.v4.b32 [%rd_sw0 +     0], {%z0,%z0,%z0,%z0}; @!%pw0 st.shared.v4.b32 [%rd_sw0 + 16384], {%z0,%z0,%z0,%z0}; @!%pw0 st.shared.v4.b32 [%rd_sw0 + 32768], {%z0,%z0,%z0,%z0};
    @!%pw1 st.shared.v4.b32 [%rd_sw0 +  2048], {%z0,%z0,%z0,%z0}; @!%pw1 st.shared.v4.b32 [%rd_sw0 + 18432], {%z0,%z0,%z0,%z0}; @!%pw1 st.shared.v4.b32 [%rd_sw0 + 34816], {%z0,%z0,%z0,%z0};
    @!%pw2 st.shared.v4.b32 [%rd_sw0 +  4096], {%z0,%z0,%z0,%z0}; @!%pw2 st.shared.v4.b32 [%rd_sw0 + 20480], {%z0,%z0,%z0,%z0}; @!%pw2 st.shared.v4.b32 [%rd_sw0 + 36864], {%z0,%z0,%z0,%z0};
    @!%pw3 st.shared.v4.b32 [%rd_sw0 +  6144], {%z0,%z0,%z0,%z0}; @!%pw3 st.shared.v4.b32 [%rd_sw0 + 22528], {%z0,%z0,%z0,%z0}; @!%pw3 st.shared.v4.b32 [%rd_sw0 + 38912], {%z0,%z0,%z0,%z0};
    mov.f32 %fa0,0.0; mov.f32 %fa1,0.0; mov.f32 %fa2,0.0; mov.f32 %fa3,0.0; mov.f32 %fa4,0.0; mov.f32 %fa5,0.0; mov.f32 %fa6,0.0; mov.f32 %fa7,0.0;
    mov.f32 %fa8,0.0; mov.f32 %fa9,0.0; mov.f32 %fa10,0.0; mov.f32 %fa11,0.0; mov.f32 %fa12,0.0; mov.f32 %fa13,0.0; mov.f32 %fa14,0.0; mov.f32 %fa15,0.0;
    mov.f32 %fa16,0.0; mov.f32 %fa17,0.0; mov.f32 %fa18,0.0; mov.f32 %fa19,0.0; mov.f32 %fa20,0.0; mov.f32 %fa21,0.0; mov.f32 %fa22,0.0; mov.f32 %fa23,0.0;
    mov.f32 %fa24,0.0; mov.f32 %fa25,0.0; mov.f32 %fa26,0.0; mov.f32 %fa27,0.0; mov.f32 %fa28,0.0; mov.f32 %fa29,0.0; mov.f32 %fa30,0.0; mov.f32 %fa31,0.0;
    mov.u64 %rd_kbb, 0;
    add.u64 %rd10, %rd_sx0, 0; add.u64 %rd11, %rd_sw0, 0;
    add.u64 %rd12, %rd_x0, %rd_kbb; cp.async.cg.shared.global [%rd10 + 0], [%rd12], 16;
    add.u64 %rd12, %rd_x1, %rd_kbb; cp.async.cg.shared.global [%rd10 + 2048], [%rd12], 16;
    add.u64 %rd12, %rd_x2, %rd_kbb; cp.async.cg.shared.global [%rd10 + 4096], [%rd12], 16;
    add.u64 %rd12, %rd_x3, %rd_kbb; cp.async.cg.shared.global [%rd10 + 6144], [%rd12], 16;
    add.u64 %rd13, %rd_w0, %rd_kbb; @%pw0 cp.async.cg.shared.global [%rd11 + 0], [%rd13], 16;
    add.u64 %rd13, %rd_w1, %rd_kbb; @%pw1 cp.async.cg.shared.global [%rd11 + 2048], [%rd13], 16;
    add.u64 %rd13, %rd_w2, %rd_kbb; @%pw2 cp.async.cg.shared.global [%rd11 + 4096], [%rd13], 16;
    add.u64 %rd13, %rd_w3, %rd_kbb; @%pw3 cp.async.cg.shared.global [%rd11 + 6144], [%rd13], 16;
    cp.async.commit_group;
    setp.gt.u32 %p1, %r17, 1; @!%p1 bra L_SN_LP0;
    mov.u64 %rd_kbb, 128;
    add.u64 %rd10, %rd_sx0, 16384; add.u64 %rd11, %rd_sw0, 16384;
    add.u64 %rd12, %rd_x0, %rd_kbb; cp.async.cg.shared.global [%rd10 + 0], [%rd12], 16;
    add.u64 %rd12, %rd_x1, %rd_kbb; cp.async.cg.shared.global [%rd10 + 2048], [%rd12], 16;
    add.u64 %rd12, %rd_x2, %rd_kbb; cp.async.cg.shared.global [%rd10 + 4096], [%rd12], 16;
    add.u64 %rd12, %rd_x3, %rd_kbb; cp.async.cg.shared.global [%rd10 + 6144], [%rd12], 16;
    add.u64 %rd13, %rd_w0, %rd_kbb; @%pw0 cp.async.cg.shared.global [%rd11 + 0], [%rd13], 16;
    add.u64 %rd13, %rd_w1, %rd_kbb; @%pw1 cp.async.cg.shared.global [%rd11 + 2048], [%rd13], 16;
    add.u64 %rd13, %rd_w2, %rd_kbb; @%pw2 cp.async.cg.shared.global [%rd11 + 4096], [%rd13], 16;
    add.u64 %rd13, %rd_w3, %rd_kbb; @%pw3 cp.async.cg.shared.global [%rd11 + 6144], [%rd13], 16;
    cp.async.commit_group;
L_SN_LP0:
    mov.u32 %r30, 0; mov.u32 %r31, 0; mov.u32 %r32, 2;
L_SN_LP:
    add.u32 %r33, %r30, 1; setp.lt.u32 %p2, %r33, %r17; @%p2 bra L_SN_W1; cp.async.wait_group 0; bra L_SN_GO;
L_SN_W1: cp.async.wait_group 1;
L_SN_GO:
    bar.sync 0; fence.proxy.async.shared::cta;
    shl.b32 %r34, %r31, 10; cvt.u64.u32 %rd14, %r34; add.u64 %rd_da, %rd_da0, %rd14; add.u64 %rd_db, %rd_da, 512;
    wgmma.fence.sync.aligned;
    wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%fa0,%fa1,%fa2,%fa3,%fa4,%fa5,%fa6,%fa7,%fa8,%fa9,%fa10,%fa11,%fa12,%fa13,%fa14,%fa15,%fa16,%fa17,%fa18,%fa19,%fa20,%fa21,%fa22,%fa23,%fa24,%fa25,%fa26,%fa27,%fa28,%fa29,%fa30,%fa31}, %rd_da, %rd_db, 1, 1, 1, 0, 0;
    add.u64 %rd_ta, %rd_da, 2; add.u64 %rd_tb, %rd_db, 2;
    wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%fa0,%fa1,%fa2,%fa3,%fa4,%fa5,%fa6,%fa7,%fa8,%fa9,%fa10,%fa11,%fa12,%fa13,%fa14,%fa15,%fa16,%fa17,%fa18,%fa19,%fa20,%fa21,%fa22,%fa23,%fa24,%fa25,%fa26,%fa27,%fa28,%fa29,%fa30,%fa31}, %rd_ta, %rd_tb, 1, 1, 1, 0, 0;
    add.u64 %rd_ta, %rd_da, 4; add.u64 %rd_tb, %rd_db, 4;
    wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%fa0,%fa1,%fa2,%fa3,%fa4,%fa5,%fa6,%fa7,%fa8,%fa9,%fa10,%fa11,%fa12,%fa13,%fa14,%fa15,%fa16,%fa17,%fa18,%fa19,%fa20,%fa21,%fa22,%fa23,%fa24,%fa25,%fa26,%fa27,%fa28,%fa29,%fa30,%fa31}, %rd_ta, %rd_tb, 1, 1, 1, 0, 0;
    add.u64 %rd_ta, %rd_da, 6; add.u64 %rd_tb, %rd_db, 6;
    wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%fa0,%fa1,%fa2,%fa3,%fa4,%fa5,%fa6,%fa7,%fa8,%fa9,%fa10,%fa11,%fa12,%fa13,%fa14,%fa15,%fa16,%fa17,%fa18,%fa19,%fa20,%fa21,%fa22,%fa23,%fa24,%fa25,%fa26,%fa27,%fa28,%fa29,%fa30,%fa31}, %rd_ta, %rd_tb, 1, 1, 1, 0, 0;
    wgmma.commit_group.sync.aligned;
    add.u32 %r33, %r30, 2; setp.lt.u32 %p2, %r33, %r17; @!%p2 bra L_SN_DW;
    shl.b32 %r34, %r32, 14; cvt.u64.u32 %rd14, %r34; add.u64 %rd_kbb, %rd_kbb, 128;
    add.u64 %rd10, %rd_sx0, %rd14; add.u64 %rd11, %rd_sw0, %rd14;
    add.u64 %rd12, %rd_x0, %rd_kbb; cp.async.cg.shared.global [%rd10 + 0], [%rd12], 16;
    add.u64 %rd12, %rd_x1, %rd_kbb; cp.async.cg.shared.global [%rd10 + 2048], [%rd12], 16;
    add.u64 %rd12, %rd_x2, %rd_kbb; cp.async.cg.shared.global [%rd10 + 4096], [%rd12], 16;
    add.u64 %rd12, %rd_x3, %rd_kbb; cp.async.cg.shared.global [%rd10 + 6144], [%rd12], 16;
    add.u64 %rd13, %rd_w0, %rd_kbb; @%pw0 cp.async.cg.shared.global [%rd11 + 0], [%rd13], 16;
    add.u64 %rd13, %rd_w1, %rd_kbb; @%pw1 cp.async.cg.shared.global [%rd11 + 2048], [%rd13], 16;
    add.u64 %rd13, %rd_w2, %rd_kbb; @%pw2 cp.async.cg.shared.global [%rd11 + 4096], [%rd13], 16;
    add.u64 %rd13, %rd_w3, %rd_kbb; @%pw3 cp.async.cg.shared.global [%rd11 + 6144], [%rd13], 16;
    cp.async.commit_group;
L_SN_DW:
    wgmma.wait_group.sync.aligned 0;
    add.u32 %r30, %r30, 1;
    add.u32 %r31, %r31, 1; setp.eq.u32 %p3, %r31, 3; selp.u32 %r31, 0, %r31, %p3;
    add.u32 %r32, %r32, 1; setp.eq.u32 %p3, %r32, 3; selp.u32 %r32, 0, %r32, %p3;
    setp.lt.u32 %p2, %r30, %r17; @%p2 bra L_SN_LP;
    // Store output: row0 = m_base + warp*16 + groupID, row1 = row0 + 8; base += sid * M * N * 4
    mul.lo.u32 %r26, %r7, %r10; mul.wide.u32 %rd15, %r26, %r11; shl.b64 %rd15, %rd15, 2; add.u64 %rd2, %rd2, %rd15;
    shl.b32 %r26, %r1, 4; add.u32 %r26, %r26, %r3; add.u32 %r27, %r26, 8;
    add.u32 %r26, %r6, %r26; add.u32 %r27, %r6, %r27;
    setp.lt.u32 %p0, %r26, %r10; setp.lt.u32 %p1, %r27, %r10;
    mul.wide.u32 %rd16, %r26, %r11; shl.b64 %rd16, %rd16, 2; add.u64 %rd16, %rd2, %rd16;
    mul.wide.u32 %rd17, %r27, %r11; shl.b64 %rd17, %rd17, 2; add.u64 %rd17, %rd2, %rd17;
    shl.b32 %r28, %r4, 1;
    add.u32 %r29, %r28, 0; add.u32 %r30, %r29, 1;
    setp.lt.u32 %p2, %r29, %r11; setp.lt.u32 %p3, %r30, %r11;
    cvt.u64.u32 %rd18, %r29; shl.b64 %rd18, %rd18, 2;
    and.pred %p4, %p0, %p2; add.u64 %rd19, %rd16, %rd18; @%p4 st.global.f32 [%rd19+0], %fa0;
    and.pred %p4, %p0, %p3; @%p4 st.global.f32 [%rd19+4], %fa1;
    and.pred %p4, %p1, %p2; add.u64 %rd19, %rd17, %rd18; @%p4 st.global.f32 [%rd19+0], %fa2;
    and.pred %p4, %p1, %p3; @%p4 st.global.f32 [%rd19+4], %fa3;
    add.u32 %r29, %r28, 8; add.u32 %r30, %r29, 1;
    setp.lt.u32 %p2, %r29, %r11; setp.lt.u32 %p3, %r30, %r11;
    cvt.u64.u32 %rd18, %r29; shl.b64 %rd18, %rd18, 2;
    and.pred %p4, %p0, %p2; add.u64 %rd19, %rd16, %rd18; @%p4 st.global.f32 [%rd19+0], %fa4;
    and.pred %p4, %p0, %p3; @%p4 st.global.f32 [%rd19+4], %fa5;
    and.pred %p4, %p1, %p2; add.u64 %rd19, %rd17, %rd18; @%p4 st.global.f32 [%rd19+0], %fa6;
    and.pred %p4, %p1, %p3; @%p4 st.global.f32 [%rd19+4], %fa7;
    add.u32 %r29, %r28, 16; add.u32 %r30, %r29, 1;
    setp.lt.u32 %p2, %r29, %r11; setp.lt.u32 %p3, %r30, %r11;
    cvt.u64.u32 %rd18, %r29; shl.b64 %rd18, %rd18, 2;
    and.pred %p4, %p0, %p2; add.u64 %rd19, %rd16, %rd18; @%p4 st.global.f32 [%rd19+0], %fa8;
    and.pred %p4, %p0, %p3; @%p4 st.global.f32 [%rd19+4], %fa9;
    and.pred %p4, %p1, %p2; add.u64 %rd19, %rd17, %rd18; @%p4 st.global.f32 [%rd19+0], %fa10;
    and.pred %p4, %p1, %p3; @%p4 st.global.f32 [%rd19+4], %fa11;
    add.u32 %r29, %r28, 24; add.u32 %r30, %r29, 1;
    setp.lt.u32 %p2, %r29, %r11; setp.lt.u32 %p3, %r30, %r11;
    cvt.u64.u32 %rd18, %r29; shl.b64 %rd18, %rd18, 2;
    and.pred %p4, %p0, %p2; add.u64 %rd19, %rd16, %rd18; @%p4 st.global.f32 [%rd19+0], %fa12;
    and.pred %p4, %p0, %p3; @%p4 st.global.f32 [%rd19+4], %fa13;
    and.pred %p4, %p1, %p2; add.u64 %rd19, %rd17, %rd18; @%p4 st.global.f32 [%rd19+0], %fa14;
    and.pred %p4, %p1, %p3; @%p4 st.global.f32 [%rd19+4], %fa15;
    add.u32 %r29, %r28, 32; add.u32 %r30, %r29, 1;
    setp.lt.u32 %p2, %r29, %r11; setp.lt.u32 %p3, %r30, %r11;
    cvt.u64.u32 %rd18, %r29; shl.b64 %rd18, %rd18, 2;
    and.pred %p4, %p0, %p2; add.u64 %rd19, %rd16, %rd18; @%p4 st.global.f32 [%rd19+0], %fa16;
    and.pred %p4, %p0, %p3; @%p4 st.global.f32 [%rd19+4], %fa17;
    and.pred %p4, %p1, %p2; add.u64 %rd19, %rd17, %rd18; @%p4 st.global.f32 [%rd19+0], %fa18;
    and.pred %p4, %p1, %p3; @%p4 st.global.f32 [%rd19+4], %fa19;
    add.u32 %r29, %r28, 40; add.u32 %r30, %r29, 1;
    setp.lt.u32 %p2, %r29, %r11; setp.lt.u32 %p3, %r30, %r11;
    cvt.u64.u32 %rd18, %r29; shl.b64 %rd18, %rd18, 2;
    and.pred %p4, %p0, %p2; add.u64 %rd19, %rd16, %rd18; @%p4 st.global.f32 [%rd19+0], %fa20;
    and.pred %p4, %p0, %p3; @%p4 st.global.f32 [%rd19+4], %fa21;
    and.pred %p4, %p1, %p2; add.u64 %rd19, %rd17, %rd18; @%p4 st.global.f32 [%rd19+0], %fa22;
    and.pred %p4, %p1, %p3; @%p4 st.global.f32 [%rd19+4], %fa23;
    add.u32 %r29, %r28, 48; add.u32 %r30, %r29, 1;
    setp.lt.u32 %p2, %r29, %r11; setp.lt.u32 %p3, %r30, %r11;
    cvt.u64.u32 %rd18, %r29; shl.b64 %rd18, %rd18, 2;
    and.pred %p4, %p0, %p2; add.u64 %rd19, %rd16, %rd18; @%p4 st.global.f32 [%rd19+0], %fa24;
    and.pred %p4, %p0, %p3; @%p4 st.global.f32 [%rd19+4], %fa25;
    and.pred %p4, %p1, %p2; add.u64 %rd19, %rd17, %rd18; @%p4 st.global.f32 [%rd19+0], %fa26;
    and.pred %p4, %p1, %p3; @%p4 st.global.f32 [%rd19+4], %fa27;
    add.u32 %r29, %r28, 56; add.u32 %r30, %r29, 1;
    setp.lt.u32 %p2, %r29, %r11; setp.lt.u32 %p3, %r30, %r11;
    cvt.u64.u32 %rd18, %r29; shl.b64 %rd18, %rd18, 2;
    and.pred %p4, %p0, %p2; add.u64 %rd19, %rd16, %rd18; @%p4 st.global.f32 [%rd19+0], %fa28;
    and.pred %p4, %p0, %p3; @%p4 st.global.f32 [%rd19+4], %fa29;
    and.pred %p4, %p1, %p2; add.u64 %rd19, %rd17, %rd18; @%p4 st.global.f32 [%rd19+0], %fa30;
    and.pred %p4, %p1, %p3; @%p4 st.global.f32 [%rd19+4], %fa31;
L_SN_EXIT: ret;
}

// 4. q_blocks_bf16_k64_dual_msg_apply_wgmma: K=64 dual WGMMA + fused (1-tanh(f))*x + tanh(g)*msg
//    Grid = (N/64, ceil(M/64), 1), Block = (128, 1, 1). Static SMEM = 24 KiB. 0-ULP BI.
.visible .entry q_blocks_bf16_k64_dual_msg_apply_wgmma(
    .param .u64 p_g, .param .u64 p_wf, .param .u64 p_wg,
    .param .u64 p_x, .param .u64 p_msg, .param .u64 p_out,
    .param .u32 p_M, .param .u32 p_N
)
.maxntid 128, 1, 1
{
    .shared .align 1024 .b8 s_x[8192];
    .shared .align 1024 .b8 s_w0[8192];
    .shared .align 1024 .b8 s_w1[8192];
    .reg .pred %p<6>;
    .reg .u32 %r<28>;
    .reg .u64 %rd<22>, %rd_da, %rd_db0, %rd_db1, %rd_ta, %rd_tb;
    .reg .u64 %rd_x0, %rd_x1, %rd_m0, %rd_m1, %rd_o0, %rd_o1;
    .reg .f32 %fa<32>, %fb<32>, %f<8>, %fx0, %fx1, %fm0, %fm1, %ft0, %fg0, %fz, %fe, %fn, %fd;
    .reg .b32 %hb<4>;
    ld.param.u64 %rd0, [p_g]; ld.param.u64 %rd1, [p_wf]; ld.param.u64 %rd3, [p_wg];
    ld.param.u32 %r10, [p_M]; ld.param.u32 %r11, [p_N];
    mov.u32 %r0, %tid.x; shr.u32 %r1, %r0, 5; and.b32 %r2, %r0, 31; shr.u32 %r3, %r2, 2; and.b32 %r4, %r2, 3;
    mov.u32 %r5, %ctaid.x; shl.b32 %r5, %r5, 6; mov.u32 %r6, %ctaid.y; shl.b32 %r6, %r6, 6;
    sub.u32 %r12, %r10, %r6; min.u32 %r12, %r12, 64; sub.u32 %r13, %r10, 1;
    and.b32 %r16, %r0, 7; shr.u32 %r17, %r0, 3; and.b32 %r18, %r17, 7; xor.b32 %r18, %r16, %r18;
    shl.b32 %r19, %r17, 7; shl.b32 %r18, %r18, 4; add.u32 %r19, %r19, %r18; cvt.u64.u32 %rd5, %r19;
    mov.u64 %rd6, s_w0; add.u64 %rd7, %rd6, %rd5; mov.u64 %rd8, s_w1; add.u64 %rd9, %rd8, %rd5;
    shl.b32 %r20, %r16, 4; cvt.u64.u32 %rd10, %r20;
    add.u32 %r21, %r5, %r17; shl.b32 %r21, %r21, 7; cvt.u64.u32 %rd11, %r21; add.u64 %rd11, %rd11, %rd10;
    add.u64 %rd12, %rd1, %rd11; add.u64 %rd13, %rd3, %rd11;
    cp.async.cg.shared.global [%rd7 + 0], [%rd12 + 0], 16; cp.async.cg.shared.global [%rd9 + 0], [%rd13 + 0], 16;
    cp.async.cg.shared.global [%rd7 + 2048], [%rd12 + 2048], 16; cp.async.cg.shared.global [%rd9 + 2048], [%rd13 + 2048], 16;
    cp.async.cg.shared.global [%rd7 + 4096], [%rd12 + 4096], 16; cp.async.cg.shared.global [%rd9 + 4096], [%rd13 + 4096], 16;
    cp.async.cg.shared.global [%rd7 + 6144], [%rd12 + 6144], 16; cp.async.cg.shared.global [%rd9 + 6144], [%rd13 + 6144], 16;
    cp.async.commit_group;
    mov.u64 %rd14, s_x; add.u64 %rd15, %rd14, %rd5; shl.b32 %r20, %r16, 5; cvt.u64.u32 %rd10, %r20;
    add.u32 %r21, %r6, %r17; add.u32 %r21, %r21, 0; min.u32 %r21, %r21, %r13;
    shl.b32 %r21, %r21, 8; cvt.u64.u32 %rd11, %r21; add.u64 %rd11, %rd11, %rd10; add.u64 %rd11, %rd0, %rd11;
    ld.global.nc.v4.f32 {%f0,%f1,%f2,%f3}, [%rd11 + 0]; ld.global.nc.v4.f32 {%f4,%f5,%f6,%f7}, [%rd11 + 16];
    cvt.rn.bf16x2.f32 %hb0, %f1, %f0; cvt.rn.bf16x2.f32 %hb1, %f3, %f2; cvt.rn.bf16x2.f32 %hb2, %f5, %f4; cvt.rn.bf16x2.f32 %hb3, %f7, %f6;
    st.shared.v4.b32 [%rd15 + 0], {%hb0, %hb1, %hb2, %hb3};
    add.u32 %r21, %r6, %r17; add.u32 %r21, %r21, 16; min.u32 %r21, %r21, %r13;
    shl.b32 %r21, %r21, 8; cvt.u64.u32 %rd11, %r21; add.u64 %rd11, %rd11, %rd10; add.u64 %rd11, %rd0, %rd11;
    ld.global.nc.v4.f32 {%f0,%f1,%f2,%f3}, [%rd11 + 0]; ld.global.nc.v4.f32 {%f4,%f5,%f6,%f7}, [%rd11 + 16];
    cvt.rn.bf16x2.f32 %hb0, %f1, %f0; cvt.rn.bf16x2.f32 %hb1, %f3, %f2; cvt.rn.bf16x2.f32 %hb2, %f5, %f4; cvt.rn.bf16x2.f32 %hb3, %f7, %f6;
    st.shared.v4.b32 [%rd15 + 2048], {%hb0, %hb1, %hb2, %hb3};
    add.u32 %r21, %r6, %r17; add.u32 %r21, %r21, 32; min.u32 %r21, %r21, %r13;
    shl.b32 %r21, %r21, 8; cvt.u64.u32 %rd11, %r21; add.u64 %rd11, %rd11, %rd10; add.u64 %rd11, %rd0, %rd11;
    ld.global.nc.v4.f32 {%f0,%f1,%f2,%f3}, [%rd11 + 0]; ld.global.nc.v4.f32 {%f4,%f5,%f6,%f7}, [%rd11 + 16];
    cvt.rn.bf16x2.f32 %hb0, %f1, %f0; cvt.rn.bf16x2.f32 %hb1, %f3, %f2; cvt.rn.bf16x2.f32 %hb2, %f5, %f4; cvt.rn.bf16x2.f32 %hb3, %f7, %f6;
    st.shared.v4.b32 [%rd15 + 4096], {%hb0, %hb1, %hb2, %hb3};
    add.u32 %r21, %r6, %r17; add.u32 %r21, %r21, 48; min.u32 %r21, %r21, %r13;
    shl.b32 %r21, %r21, 8; cvt.u64.u32 %rd11, %r21; add.u64 %rd11, %rd11, %rd10; add.u64 %rd11, %rd0, %rd11;
    ld.global.nc.v4.f32 {%f0,%f1,%f2,%f3}, [%rd11 + 0]; ld.global.nc.v4.f32 {%f4,%f5,%f6,%f7}, [%rd11 + 16];
    cvt.rn.bf16x2.f32 %hb0, %f1, %f0; cvt.rn.bf16x2.f32 %hb1, %f3, %f2; cvt.rn.bf16x2.f32 %hb2, %f5, %f4; cvt.rn.bf16x2.f32 %hb3, %f7, %f6;
    st.shared.v4.b32 [%rd15 + 6144], {%hb0, %hb1, %hb2, %hb3};
    cp.async.wait_group 0; bar.sync 0; fence.proxy.async.shared::cta;
    and.b64 %rd_da,  %rd14, 0x3FFFF; shr.b64 %rd_da,  %rd_da,  4; or.b64 %rd_da,  %rd_da,  0x4000004000010000;
    and.b64 %rd_db0, %rd6,  0x3FFFF; shr.b64 %rd_db0, %rd_db0, 4; or.b64 %rd_db0, %rd_db0, 0x4000004000010000;
    and.b64 %rd_db1, %rd8,  0x3FFFF; shr.b64 %rd_db1, %rd_db1, 4; or.b64 %rd_db1, %rd_db1, 0x4000004000010000;
    wgmma.fence.sync.aligned;
    wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%fa0,%fa1,%fa2,%fa3,%fa4,%fa5,%fa6,%fa7,%fa8,%fa9,%fa10,%fa11,%fa12,%fa13,%fa14,%fa15,%fa16,%fa17,%fa18,%fa19,%fa20,%fa21,%fa22,%fa23,%fa24,%fa25,%fa26,%fa27,%fa28,%fa29,%fa30,%fa31}, %rd_da, %rd_db0, 0, 1, 1, 0, 0;
    add.u64 %rd_ta, %rd_da, 2; add.u64 %rd_tb, %rd_db0, 2;
    wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%fa0,%fa1,%fa2,%fa3,%fa4,%fa5,%fa6,%fa7,%fa8,%fa9,%fa10,%fa11,%fa12,%fa13,%fa14,%fa15,%fa16,%fa17,%fa18,%fa19,%fa20,%fa21,%fa22,%fa23,%fa24,%fa25,%fa26,%fa27,%fa28,%fa29,%fa30,%fa31}, %rd_ta, %rd_tb, 1, 1, 1, 0, 0;
    add.u64 %rd_ta, %rd_da, 4; add.u64 %rd_tb, %rd_db0, 4;
    wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%fa0,%fa1,%fa2,%fa3,%fa4,%fa5,%fa6,%fa7,%fa8,%fa9,%fa10,%fa11,%fa12,%fa13,%fa14,%fa15,%fa16,%fa17,%fa18,%fa19,%fa20,%fa21,%fa22,%fa23,%fa24,%fa25,%fa26,%fa27,%fa28,%fa29,%fa30,%fa31}, %rd_ta, %rd_tb, 1, 1, 1, 0, 0;
    add.u64 %rd_ta, %rd_da, 6; add.u64 %rd_tb, %rd_db0, 6;
    wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%fa0,%fa1,%fa2,%fa3,%fa4,%fa5,%fa6,%fa7,%fa8,%fa9,%fa10,%fa11,%fa12,%fa13,%fa14,%fa15,%fa16,%fa17,%fa18,%fa19,%fa20,%fa21,%fa22,%fa23,%fa24,%fa25,%fa26,%fa27,%fa28,%fa29,%fa30,%fa31}, %rd_ta, %rd_tb, 1, 1, 1, 0, 0;
    wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%fb0,%fb1,%fb2,%fb3,%fb4,%fb5,%fb6,%fb7,%fb8,%fb9,%fb10,%fb11,%fb12,%fb13,%fb14,%fb15,%fb16,%fb17,%fb18,%fb19,%fb20,%fb21,%fb22,%fb23,%fb24,%fb25,%fb26,%fb27,%fb28,%fb29,%fb30,%fb31}, %rd_da, %rd_db1, 0, 1, 1, 0, 0;
    add.u64 %rd_ta, %rd_da, 2; add.u64 %rd_tb, %rd_db1, 2;
    wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%fb0,%fb1,%fb2,%fb3,%fb4,%fb5,%fb6,%fb7,%fb8,%fb9,%fb10,%fb11,%fb12,%fb13,%fb14,%fb15,%fb16,%fb17,%fb18,%fb19,%fb20,%fb21,%fb22,%fb23,%fb24,%fb25,%fb26,%fb27,%fb28,%fb29,%fb30,%fb31}, %rd_ta, %rd_tb, 1, 1, 1, 0, 0;
    add.u64 %rd_ta, %rd_da, 4; add.u64 %rd_tb, %rd_db1, 4;
    wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%fb0,%fb1,%fb2,%fb3,%fb4,%fb5,%fb6,%fb7,%fb8,%fb9,%fb10,%fb11,%fb12,%fb13,%fb14,%fb15,%fb16,%fb17,%fb18,%fb19,%fb20,%fb21,%fb22,%fb23,%fb24,%fb25,%fb26,%fb27,%fb28,%fb29,%fb30,%fb31}, %rd_ta, %rd_tb, 1, 1, 1, 0, 0;
    add.u64 %rd_ta, %rd_da, 6; add.u64 %rd_tb, %rd_db1, 6;
    wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%fb0,%fb1,%fb2,%fb3,%fb4,%fb5,%fb6,%fb7,%fb8,%fb9,%fb10,%fb11,%fb12,%fb13,%fb14,%fb15,%fb16,%fb17,%fb18,%fb19,%fb20,%fb21,%fb22,%fb23,%fb24,%fb25,%fb26,%fb27,%fb28,%fb29,%fb30,%fb31}, %rd_ta, %rd_tb, 1, 1, 1, 0, 0;
    wgmma.commit_group.sync.aligned; wgmma.wait_group.sync.aligned 0;
    ld.param.u64 %rd2, [p_x]; ld.param.u64 %rd4, [p_msg]; ld.param.u64 %rd19, [p_out];
    shl.b32 %r21, %r1, 4; add.u32 %r21, %r21, %r3; add.u32 %r22, %r21, 8;
    setp.lt.u32 %p0, %r21, %r12; setp.lt.u32 %p1, %r22, %r12;
    add.u32 %r23, %r6, %r21; add.u32 %r24, %r6, %r22;
    shl.b32 %r25, %r4, 1; add.u32 %r25, %r5, %r25; cvt.u64.u32 %rd16, %r25;
    mul.wide.u32 %rd17, %r23, %r11; add.u64 %rd17, %rd17, %rd16; shl.b64 %rd17, %rd17, 2;
    mul.wide.u32 %rd18, %r24, %r11; add.u64 %rd18, %rd18, %rd16; shl.b64 %rd18, %rd18, 2;
    add.u64 %rd_x0, %rd2, %rd17; add.u64 %rd_x1, %rd2, %rd18;
    add.u64 %rd_m0, %rd4, %rd17; add.u64 %rd_m1, %rd4, %rd18;
    add.u64 %rd_o0, %rd19, %rd17; add.u64 %rd_o1, %rd19, %rd18;
    @!%p0 bra L_MA_P1;
    ld.global.nc.v2.f32 {%fx0,%fx1},[%rd_x0+0]; ld.global.nc.v2.f32 {%fm0,%fm1},[%rd_m0+0];
    tanh.approx.f32 %ft0,%fa0; sub.rn.f32 %ft0,1.0,%ft0; tanh.approx.f32 %fg0,%fb0; mul.rn.f32 %fa0,%ft0,%fx0; fma.rn.f32 %fa0,%fg0,%fm0,%fa0;
    tanh.approx.f32 %ft0,%fa1; sub.rn.f32 %ft0,1.0,%ft0; tanh.approx.f32 %fg0,%fb1; mul.rn.f32 %fa1,%ft0,%fx1; fma.rn.f32 %fa1,%fg0,%fm1,%fa1;
    st.global.v2.f32 [%rd_o0+0],{%fa0,%fa1};
    ld.global.nc.v2.f32 {%fx0,%fx1},[%rd_x0+32]; ld.global.nc.v2.f32 {%fm0,%fm1},[%rd_m0+32];
    tanh.approx.f32 %ft0,%fa4; sub.rn.f32 %ft0,1.0,%ft0; tanh.approx.f32 %fg0,%fb4; mul.rn.f32 %fa4,%ft0,%fx0; fma.rn.f32 %fa4,%fg0,%fm0,%fa4;
    tanh.approx.f32 %ft0,%fa5; sub.rn.f32 %ft0,1.0,%ft0; tanh.approx.f32 %fg0,%fb5; mul.rn.f32 %fa5,%ft0,%fx1; fma.rn.f32 %fa5,%fg0,%fm1,%fa5;
    st.global.v2.f32 [%rd_o0+32],{%fa4,%fa5};
    ld.global.nc.v2.f32 {%fx0,%fx1},[%rd_x0+64]; ld.global.nc.v2.f32 {%fm0,%fm1},[%rd_m0+64];
    tanh.approx.f32 %ft0,%fa8; sub.rn.f32 %ft0,1.0,%ft0; tanh.approx.f32 %fg0,%fb8; mul.rn.f32 %fa8,%ft0,%fx0; fma.rn.f32 %fa8,%fg0,%fm0,%fa8;
    tanh.approx.f32 %ft0,%fa9; sub.rn.f32 %ft0,1.0,%ft0; tanh.approx.f32 %fg0,%fb9; mul.rn.f32 %fa9,%ft0,%fx1; fma.rn.f32 %fa9,%fg0,%fm1,%fa9;
    st.global.v2.f32 [%rd_o0+64],{%fa8,%fa9};
    ld.global.nc.v2.f32 {%fx0,%fx1},[%rd_x0+96]; ld.global.nc.v2.f32 {%fm0,%fm1},[%rd_m0+96];
    tanh.approx.f32 %ft0,%fa12; sub.rn.f32 %ft0,1.0,%ft0; tanh.approx.f32 %fg0,%fb12; mul.rn.f32 %fa12,%ft0,%fx0; fma.rn.f32 %fa12,%fg0,%fm0,%fa12;
    tanh.approx.f32 %ft0,%fa13; sub.rn.f32 %ft0,1.0,%ft0; tanh.approx.f32 %fg0,%fb13; mul.rn.f32 %fa13,%ft0,%fx1; fma.rn.f32 %fa13,%fg0,%fm1,%fa13;
    st.global.v2.f32 [%rd_o0+96],{%fa12,%fa13};
    ld.global.nc.v2.f32 {%fx0,%fx1},[%rd_x0+128]; ld.global.nc.v2.f32 {%fm0,%fm1},[%rd_m0+128];
    tanh.approx.f32 %ft0,%fa16; sub.rn.f32 %ft0,1.0,%ft0; tanh.approx.f32 %fg0,%fb16; mul.rn.f32 %fa16,%ft0,%fx0; fma.rn.f32 %fa16,%fg0,%fm0,%fa16;
    tanh.approx.f32 %ft0,%fa17; sub.rn.f32 %ft0,1.0,%ft0; tanh.approx.f32 %fg0,%fb17; mul.rn.f32 %fa17,%ft0,%fx1; fma.rn.f32 %fa17,%fg0,%fm1,%fa17;
    st.global.v2.f32 [%rd_o0+128],{%fa16,%fa17};
    ld.global.nc.v2.f32 {%fx0,%fx1},[%rd_x0+160]; ld.global.nc.v2.f32 {%fm0,%fm1},[%rd_m0+160];
    tanh.approx.f32 %ft0,%fa20; sub.rn.f32 %ft0,1.0,%ft0; tanh.approx.f32 %fg0,%fb20; mul.rn.f32 %fa20,%ft0,%fx0; fma.rn.f32 %fa20,%fg0,%fm0,%fa20;
    tanh.approx.f32 %ft0,%fa21; sub.rn.f32 %ft0,1.0,%ft0; tanh.approx.f32 %fg0,%fb21; mul.rn.f32 %fa21,%ft0,%fx1; fma.rn.f32 %fa21,%fg0,%fm1,%fa21;
    st.global.v2.f32 [%rd_o0+160],{%fa20,%fa21};
    ld.global.nc.v2.f32 {%fx0,%fx1},[%rd_x0+192]; ld.global.nc.v2.f32 {%fm0,%fm1},[%rd_m0+192];
    tanh.approx.f32 %ft0,%fa24; sub.rn.f32 %ft0,1.0,%ft0; tanh.approx.f32 %fg0,%fb24; mul.rn.f32 %fa24,%ft0,%fx0; fma.rn.f32 %fa24,%fg0,%fm0,%fa24;
    tanh.approx.f32 %ft0,%fa25; sub.rn.f32 %ft0,1.0,%ft0; tanh.approx.f32 %fg0,%fb25; mul.rn.f32 %fa25,%ft0,%fx1; fma.rn.f32 %fa25,%fg0,%fm1,%fa25;
    st.global.v2.f32 [%rd_o0+192],{%fa24,%fa25};
    ld.global.nc.v2.f32 {%fx0,%fx1},[%rd_x0+224]; ld.global.nc.v2.f32 {%fm0,%fm1},[%rd_m0+224];
    tanh.approx.f32 %ft0,%fa28; sub.rn.f32 %ft0,1.0,%ft0; tanh.approx.f32 %fg0,%fb28; mul.rn.f32 %fa28,%ft0,%fx0; fma.rn.f32 %fa28,%fg0,%fm0,%fa28;
    tanh.approx.f32 %ft0,%fa29; sub.rn.f32 %ft0,1.0,%ft0; tanh.approx.f32 %fg0,%fb29; mul.rn.f32 %fa29,%ft0,%fx1; fma.rn.f32 %fa29,%fg0,%fm1,%fa29;
    st.global.v2.f32 [%rd_o0+224],{%fa28,%fa29};
L_MA_P1:
    @!%p1 bra L_MA_DONE;
    ld.global.nc.v2.f32 {%fx0,%fx1},[%rd_x1+0]; ld.global.nc.v2.f32 {%fm0,%fm1},[%rd_m1+0];
    tanh.approx.f32 %ft0,%fa2; sub.rn.f32 %ft0,1.0,%ft0; tanh.approx.f32 %fg0,%fb2; mul.rn.f32 %fa2,%ft0,%fx0; fma.rn.f32 %fa2,%fg0,%fm0,%fa2;
    tanh.approx.f32 %ft0,%fa3; sub.rn.f32 %ft0,1.0,%ft0; tanh.approx.f32 %fg0,%fb3; mul.rn.f32 %fa3,%ft0,%fx1; fma.rn.f32 %fa3,%fg0,%fm1,%fa3;
    st.global.v2.f32 [%rd_o1+0],{%fa2,%fa3};
    ld.global.nc.v2.f32 {%fx0,%fx1},[%rd_x1+32]; ld.global.nc.v2.f32 {%fm0,%fm1},[%rd_m1+32];
    tanh.approx.f32 %ft0,%fa6; sub.rn.f32 %ft0,1.0,%ft0; tanh.approx.f32 %fg0,%fb6; mul.rn.f32 %fa6,%ft0,%fx0; fma.rn.f32 %fa6,%fg0,%fm0,%fa6;
    tanh.approx.f32 %ft0,%fa7; sub.rn.f32 %ft0,1.0,%ft0; tanh.approx.f32 %fg0,%fb7; mul.rn.f32 %fa7,%ft0,%fx1; fma.rn.f32 %fa7,%fg0,%fm1,%fa7;
    st.global.v2.f32 [%rd_o1+32],{%fa6,%fa7};
    ld.global.nc.v2.f32 {%fx0,%fx1},[%rd_x1+64]; ld.global.nc.v2.f32 {%fm0,%fm1},[%rd_m1+64];
    tanh.approx.f32 %ft0,%fa10; sub.rn.f32 %ft0,1.0,%ft0; tanh.approx.f32 %fg0,%fb10; mul.rn.f32 %fa10,%ft0,%fx0; fma.rn.f32 %fa10,%fg0,%fm0,%fa10;
    tanh.approx.f32 %ft0,%fa11; sub.rn.f32 %ft0,1.0,%ft0; tanh.approx.f32 %fg0,%fb11; mul.rn.f32 %fa11,%ft0,%fx1; fma.rn.f32 %fa11,%fg0,%fm1,%fa11;
    st.global.v2.f32 [%rd_o1+64],{%fa10,%fa11};
    ld.global.nc.v2.f32 {%fx0,%fx1},[%rd_x1+96]; ld.global.nc.v2.f32 {%fm0,%fm1},[%rd_m1+96];
    tanh.approx.f32 %ft0,%fa14; sub.rn.f32 %ft0,1.0,%ft0; tanh.approx.f32 %fg0,%fb14; mul.rn.f32 %fa14,%ft0,%fx0; fma.rn.f32 %fa14,%fg0,%fm0,%fa14;
    tanh.approx.f32 %ft0,%fa15; sub.rn.f32 %ft0,1.0,%ft0; tanh.approx.f32 %fg0,%fb15; mul.rn.f32 %fa15,%ft0,%fx1; fma.rn.f32 %fa15,%fg0,%fm1,%fa15;
    st.global.v2.f32 [%rd_o1+96],{%fa14,%fa15};
    ld.global.nc.v2.f32 {%fx0,%fx1},[%rd_x1+128]; ld.global.nc.v2.f32 {%fm0,%fm1},[%rd_m1+128];
    tanh.approx.f32 %ft0,%fa18; sub.rn.f32 %ft0,1.0,%ft0; tanh.approx.f32 %fg0,%fb18; mul.rn.f32 %fa18,%ft0,%fx0; fma.rn.f32 %fa18,%fg0,%fm0,%fa18;
    tanh.approx.f32 %ft0,%fa19; sub.rn.f32 %ft0,1.0,%ft0; tanh.approx.f32 %fg0,%fb19; mul.rn.f32 %fa19,%ft0,%fx1; fma.rn.f32 %fa19,%fg0,%fm1,%fa19;
    st.global.v2.f32 [%rd_o1+128],{%fa18,%fa19};
    ld.global.nc.v2.f32 {%fx0,%fx1},[%rd_x1+160]; ld.global.nc.v2.f32 {%fm0,%fm1},[%rd_m1+160];
    tanh.approx.f32 %ft0,%fa22; sub.rn.f32 %ft0,1.0,%ft0; tanh.approx.f32 %fg0,%fb22; mul.rn.f32 %fa22,%ft0,%fx0; fma.rn.f32 %fa22,%fg0,%fm0,%fa22;
    tanh.approx.f32 %ft0,%fa23; sub.rn.f32 %ft0,1.0,%ft0; tanh.approx.f32 %fg0,%fb23; mul.rn.f32 %fa23,%ft0,%fx1; fma.rn.f32 %fa23,%fg0,%fm1,%fa23;
    st.global.v2.f32 [%rd_o1+160],{%fa22,%fa23};
    ld.global.nc.v2.f32 {%fx0,%fx1},[%rd_x1+192]; ld.global.nc.v2.f32 {%fm0,%fm1},[%rd_m1+192];
    tanh.approx.f32 %ft0,%fa26; sub.rn.f32 %ft0,1.0,%ft0; tanh.approx.f32 %fg0,%fb26; mul.rn.f32 %fa26,%ft0,%fx0; fma.rn.f32 %fa26,%fg0,%fm0,%fa26;
    tanh.approx.f32 %ft0,%fa27; sub.rn.f32 %ft0,1.0,%ft0; tanh.approx.f32 %fg0,%fb27; mul.rn.f32 %fa27,%ft0,%fx1; fma.rn.f32 %fa27,%fg0,%fm1,%fa27;
    st.global.v2.f32 [%rd_o1+192],{%fa26,%fa27};
    ld.global.nc.v2.f32 {%fx0,%fx1},[%rd_x1+224]; ld.global.nc.v2.f32 {%fm0,%fm1},[%rd_m1+224];
    tanh.approx.f32 %ft0,%fa30; sub.rn.f32 %ft0,1.0,%ft0; tanh.approx.f32 %fg0,%fb30; mul.rn.f32 %fa30,%ft0,%fx0; fma.rn.f32 %fa30,%fg0,%fm0,%fa30;
    tanh.approx.f32 %ft0,%fa31; sub.rn.f32 %ft0,1.0,%ft0; tanh.approx.f32 %fg0,%fb31; mul.rn.f32 %fa31,%ft0,%fx1; fma.rn.f32 %fa31,%fg0,%fm1,%fa31;
    st.global.v2.f32 [%rd_o1+224],{%fa30,%fa31};
L_MA_DONE:
    ret;
}

// 5. q_blocks_i2_sconv_static_par: 2D-parallel k=4 static ShortConv (out-of-place, 0-ULP vs serial)
//    Grid = (ceil(C/128), ceil(M/32), 1), Block = (128, 1, 1).
.visible .entry q_blocks_i2_sconv_static_par(
    .param .u64 p_in, .param .u64 p_state, .param .u64 p_w_bf16, .param .u64 p_out,
    .param .u32 p_m, .param .u32 p_c
)
.maxntid 128, 1, 1
{
    .reg .pred %p<4>;
    .reg .u32 %c, %C, %M, %t0, %t1, %t, %r0, %r1, %r2;
    .reg .u64 %pin, %pst, %pw, %pout, %cu, %off, %rowb, %ps0, %ps1, %ps2, %pi, %po;
    .reg .f32 %w0, %w1, %w2, %w3, %s0, %s1, %s2, %xt, %y;
    ld.param.u64 %pin, [p_in]; ld.param.u64 %pst, [p_state]; ld.param.u64 %pw, [p_w_bf16]; ld.param.u64 %pout, [p_out];
    ld.param.u32 %M, [p_m]; ld.param.u32 %C, [p_c];
    mov.u32 %r0, %ctaid.x; shl.b32 %r0, %r0, 7; mov.u32 %r1, %tid.x; add.u32 %c, %r0, %r1;
    setp.ge.u32 %p0, %c, %C; @%p0 bra L_SP_EXIT;
    mov.u32 %t0, %ctaid.y; shl.b32 %t0, %t0, 5; setp.ge.u32 %p0, %t0, %M; @%p0 bra L_SP_EXIT;
    add.u32 %t1, %t0, 32; min.u32 %t1, %t1, %M;
    cvt.u64.u32 %cu, %c; shl.b64 %off, %cu, 3; add.u64 %off, %pw, %off;
    ld.global.nc.v2.u32 {%r0, %r1}, [%off];
    shl.b32 %r2, %r0, 16; mov.b32 %w0, %r2; and.b32 %r2, %r0, 0xFFFF0000; mov.b32 %w1, %r2;
    shl.b32 %r2, %r1, 16; mov.b32 %w2, %r2; and.b32 %r2, %r1, 0xFFFF0000; mov.b32 %w3, %r2;
    cvt.u64.u32 %rowb, %C; shl.b64 %rowb, %rowb, 2; shl.b64 %off, %cu, 2;
    add.u64 %ps0, %pst, %off; add.u64 %ps1, %ps0, %rowb; add.u64 %ps2, %ps1, %rowb;
    // Load 3 halo elements: for t0 == 0 read p_state; for t0 >= 32 read p_in[t0-3..t0-1]!
    setp.eq.u32 %p1, %t0, 0; @!%p1 bra L_SP_HALO;
    ld.global.f32 %s0, [%ps0]; ld.global.f32 %s1, [%ps1]; ld.global.f32 %s2, [%ps2]; bra L_SP_GO;
L_SP_HALO:
    sub.u32 %r0, %t0, 3; cvt.u64.u32 %pi, %r0; mul.lo.u64 %pi, %pi, %rowb; add.u64 %pi, %pin, %pi; add.u64 %pi, %pi, %off;
    ld.global.nc.f32 %s0, [%pi]; add.u64 %pi, %pi, %rowb; ld.global.nc.f32 %s1, [%pi]; add.u64 %pi, %pi, %rowb; ld.global.nc.f32 %s2, [%pi];
L_SP_GO:
    cvt.u64.u32 %pi, %t0; mul.lo.u64 %pi, %pi, %rowb; add.u64 %pi, %pi, %off;
    add.u64 %po, %pout, %pi; add.u64 %pi, %pin, %pi; mov.u32 %t, %t0;
L_SP_LP:
    setp.ge.u32 %p1, %t, %t1; @%p1 bra L_SP_ST;
    ld.global.nc.f32 %xt, [%pi];
    mul.rn.f32 %y, %s0, %w0; fma.rn.f32 %y, %s1, %w1, %y; fma.rn.f32 %y, %s2, %w2, %y; fma.rn.f32 %y, %xt, %w3, %y;
    add.rn.f32 %y, %y, %xt; mul.rn.f32 %y, %y, 0f3EE4F92E;
    st.global.f32 [%po], %y;
    mov.f32 %s0, %s1; mov.f32 %s1, %s2; mov.f32 %s2, %xt;
    add.u64 %pi, %pi, %rowb; add.u64 %po, %po, %rowb; add.u32 %t, %t, 1; bra L_SP_LP;
L_SP_ST:
L_SP_EXIT: ret;
}

// 6. q_blocks_i2_sconv_dynamic_par: 2D-parallel k=4 dynamic ShortConv (out-of-place, 0-ULP vs serial)
//    Grid = (ceil(C/128), ceil(M/32), 1), Block = (128, 1, 1).
.visible .entry q_blocks_i2_sconv_dynamic_par(
    .param .u64 p_in, .param .u64 p_dyn, .param .u64 p_state, .param .u64 p_sw_bf16, .param .u64 p_out,
    .param .u32 p_m, .param .u32 p_c, .param .u32 p_nkv, .param .u32 p_hd
)
.maxntid 128, 1, 1
{
    .reg .pred %p<4>;
    .reg .u32 %c, %C, %M, %nkv, %hd, %head, %t0, %t1, %t, %r0, %r1, %bf;
    .reg .u16 %u16;
    .reg .u64 %pin, %pdyn, %pst, %psw, %pout, %cu, %off, %rowb, %c2b, %drow, %ps0, %ps1, %ps2, %pi, %po, %pd;
    .reg .f32 %sw0, %sw1, %sw2, %sw3, %dw0, %dw1, %dw2, %dw3, %w0, %w1, %w2, %w3, %s0, %s1, %s2, %xt, %y;
    ld.param.u64 %pin, [p_in]; ld.param.u64 %pdyn, [p_dyn]; ld.param.u64 %pst, [p_state];
    ld.param.u64 %psw, [p_sw_bf16]; ld.param.u64 %pout, [p_out];
    ld.param.u32 %M, [p_m]; ld.param.u32 %C, [p_c]; ld.param.u32 %nkv, [p_nkv]; ld.param.u32 %hd, [p_hd];
    mov.u32 %r0, %ctaid.x; shl.b32 %r0, %r0, 7; mov.u32 %r1, %tid.x; add.u32 %c, %r0, %r1;
    setp.ge.u32 %p0, %c, %C; @%p0 bra L_DP_EXIT;
    mov.u32 %t0, %ctaid.y; shl.b32 %t0, %t0, 5; setp.ge.u32 %p0, %t0, %M; @%p0 bra L_DP_EXIT;
    add.u32 %t1, %t0, 32; min.u32 %t1, %t1, %M; div.u32 %head, %c, %hd;
    cvt.u64.u32 %cu, %c; cvt.u64.u32 %c2b, %C; shl.b64 %c2b, %c2b, 1; shl.b64 %off, %cu, 1; add.u64 %off, %psw, %off;
    ld.global.nc.u16 %u16, [%off]; cvt.u32.u16 %bf, %u16; shl.b32 %bf, %bf, 16; mov.b32 %sw0, %bf; add.u64 %off, %off, %c2b;
    ld.global.nc.u16 %u16, [%off]; cvt.u32.u16 %bf, %u16; shl.b32 %bf, %bf, 16; mov.b32 %sw1, %bf; add.u64 %off, %off, %c2b;
    ld.global.nc.u16 %u16, [%off]; cvt.u32.u16 %bf, %u16; shl.b32 %bf, %bf, 16; mov.b32 %sw2, %bf; add.u64 %off, %off, %c2b;
    ld.global.nc.u16 %u16, [%off]; cvt.u32.u16 %bf, %u16; shl.b32 %bf, %bf, 16; mov.b32 %sw3, %bf;
    cvt.u64.u32 %rowb, %C; shl.b64 %rowb, %rowb, 2; cvt.u64.u32 %drow, %nkv; shl.b64 %drow, %drow, 4; shl.b64 %off, %cu, 2;
    add.u64 %ps0, %pst, %off; add.u64 %ps1, %ps0, %rowb; add.u64 %ps2, %ps1, %rowb;
    setp.eq.u32 %p1, %t0, 0; @!%p1 bra L_DP_HALO;
    ld.global.f32 %s0, [%ps0]; ld.global.f32 %s1, [%ps1]; ld.global.f32 %s2, [%ps2]; bra L_DP_GO;
L_DP_HALO:
    sub.u32 %r0, %t0, 3; cvt.u64.u32 %pi, %r0; mul.lo.u64 %pi, %pi, %rowb; add.u64 %pi, %pin, %pi; add.u64 %pi, %pi, %off;
    ld.global.nc.f32 %s0, [%pi]; add.u64 %pi, %pi, %rowb; ld.global.nc.f32 %s1, [%pi]; add.u64 %pi, %pi, %rowb; ld.global.nc.f32 %s2, [%pi];
L_DP_GO:
    cvt.u64.u32 %pi, %t0; mul.lo.u64 %pi, %pi, %rowb; add.u64 %pi, %pi, %off;
    add.u64 %po, %pout, %pi; add.u64 %pi, %pin, %pi;
    cvt.u64.u32 %pd, %t0; mul.lo.u64 %pd, %pd, %drow; mul.wide.u32 %off, %head, 16; add.u64 %pd, %pd, %off; add.u64 %pd, %pdyn, %pd;
    mov.u32 %t, %t0;
L_DP_LP:
    setp.ge.u32 %p1, %t, %t1; @%p1 bra L_DP_ST;
    ld.global.nc.f32 %xt, [%pi]; ld.global.nc.v4.f32 {%dw0, %dw1, %dw2, %dw3}, [%pd];
    add.rn.f32 %w0, %sw0, %dw0; add.rn.f32 %w1, %sw1, %dw1; add.rn.f32 %w2, %sw2, %dw2; add.rn.f32 %w3, %sw3, %dw3;
    mul.rn.f32 %y, %xt, %w0; fma.rn.f32 %y, %s2, %w1, %y; fma.rn.f32 %y, %s1, %w2, %y; fma.rn.f32 %y, %s0, %w3, %y;
    add.rn.f32 %y, %y, %xt; mul.rn.f32 %y, %y, 0f3EAAAAAB;
    st.global.f32 [%po], %y;
    mov.f32 %s0, %s1; mov.f32 %s1, %s2; mov.f32 %s2, %xt;
    add.u64 %pi, %pi, %rowb; add.u64 %po, %po, %rowb; add.u64 %pd, %pd, %drow; add.u32 %t, %t, 1; bra L_DP_LP;
L_DP_ST:
L_DP_EXIT: ret;
}

// 7. q_blocks_i2_qkvr_prep_v2: single-launch B=1..64 Q/K/V/R prep (eliminates 8-wave 384-launch loop!)
//    Grid = (2*nq + 2*nkv, M, 1), Block = (128, 1, 1).
.visible .entry q_blocks_i2_qkvr_prep_v2(
    .param .u64 p_q_in, .param .u64 p_k_in, .param .u64 p_v_in, .param .u64 p_r_in,
    .param .u64 p_q_scale, .param .u64 p_r_scale, .param .u64 p_q_out, .param .u64 p_r_out,
    .param .u64 p_k_cache, .param .u64 p_v_cache, .param .u64 p_meta,
    .param .u32 p_nq, .param .u32 p_nkv, .param .f32 p_qk_thresh, .param .f32 p_rel_thresh,
    .param .f32 p_eps, .param .u32 p_is_full, .param .u32 p_log_floor, .param .f32 p_log_alpha,
    .param .u64 p_kv_stride, .param .u32 p_batched, .param .u32 p_pos_off
)
.maxntid 128, 1, 1
{
    .shared .align 16 .f32 s_wsum[4];
    .reg .u64 %pqi, %pki, %pvi, %pri, %pqs, %prs, %pqo, %pro, %pkc, %pvc, %pmeta, %kv_stride;
    .reg .u64 %off, %addr, %slot_off, %pos_off64;
    .reg .u32 %blk, %m, %tx, %lane, %warp, %nq, %nkv, %is_full, %lfloor, %bat, %pos_off;
    .reg .u32 %sid, %pos, %h, %t1, %t2, %t3, %bf, %bits;
    .reg .u16 %u16;
    .reg .f32 %qkt, %relt, %eps, %lalpha, %v, %s, %ss, %o, %norm, %scale, %tau, %fp, %fl;
    .reg .pred %p<6>;
    ld.param.u64 %pqi, [p_q_in]; ld.param.u64 %pki, [p_k_in]; ld.param.u64 %pvi, [p_v_in]; ld.param.u64 %pri, [p_r_in];
    ld.param.u64 %pqs, [p_q_scale]; ld.param.u64 %prs, [p_r_scale]; ld.param.u64 %pqo, [p_q_out]; ld.param.u64 %pro, [p_r_out];
    ld.param.u64 %pkc, [p_k_cache]; ld.param.u64 %pvc, [p_v_cache]; ld.param.u64 %pmeta, [p_meta];
    ld.param.u32 %nq, [p_nq]; ld.param.u32 %nkv, [p_nkv];
    ld.param.f32 %qkt, [p_qk_thresh]; ld.param.f32 %relt, [p_rel_thresh]; ld.param.f32 %eps, [p_eps];
    ld.param.u32 %is_full, [p_is_full]; ld.param.u32 %lfloor, [p_log_floor]; ld.param.f32 %lalpha, [p_log_alpha];
    ld.param.u64 %kv_stride, [p_kv_stride]; ld.param.u32 %bat, [p_batched]; ld.param.u32 %pos_off, [p_pos_off];
    mov.u32 %blk, %ctaid.x; mov.u32 %m, %ctaid.y; mov.u32 %tx, %tid.x; and.b32 %lane, %tx, 31; shr.b32 %warp, %tx, 5;
    setp.ne.u32 %p0, %bat, 0; @%p0 bra L_QV2_BAT;
    mov.u32 %sid, 0; ld.global.u32 %pos, [%pmeta]; add.u32 %pos, %pos, %m; bra L_QV2_META;
L_QV2_BAT:
    mul.wide.u32 %off, %m, 4; add.u64 %addr, %pmeta, %off; ld.global.nc.u32 %sid, [%addr];
    cvt.u64.u32 %pos_off64, %pos_off; add.u64 %addr, %addr, %pos_off64; ld.global.nc.u32 %pos, [%addr];
L_QV2_META:
    mov.f32 %tau, 1.0;
    setp.ne.u32 %p0, %is_full, 0; setp.ge.u32 %p1, %pos, %lfloor; and.pred %p0, %p0, %p1; @!%p0 bra L_QV2_DISP;
    add.u32 %t1, %pos, 1; cvt.rn.f32.u32 %fp, %t1; cvt.rn.f32.u32 %fl, %lfloor; div.rn.f32 %fp, %fp, %fl;
    lg2.approx.f32 %fp, %fp; mul.rn.f32 %fp, %fp, 0f3F317218; fma.rn.f32 %tau, %lalpha, %fp, 1.0;
L_QV2_DISP:
    setp.lt.u32 %p0, %blk, %nq; @%p0 bra L_QV2_Q;
    add.u32 %t1, %nq, %nkv; setp.lt.u32 %p0, %blk, %t1; @%p0 bra L_QV2_K;
    add.u32 %t2, %t1, %nkv; setp.lt.u32 %p0, %blk, %t2; @%p0 bra L_QV2_V;
    bra L_QV2_R;
L_QV2_Q:
    mov.u32 %h, %blk; mul.lo.u32 %t1, %m, %nq; add.u32 %t1, %t1, %h; shl.b32 %t1, %t1, 7; add.u32 %t1, %t1, %tx;
    mul.wide.u32 %off, %t1, 4; add.u64 %addr, %pqi, %off; ld.global.nc.f32 %v, [%addr];
    shl.b32 %t2, %h, 7; add.u32 %t2, %t2, %tx; mul.wide.u32 %slot_off, %t2, 2; add.u64 %addr, %pqs, %slot_off;
    ld.global.nc.u16 %u16, [%addr]; cvt.u32.u16 %bf, %u16; shl.b32 %bf, %bf, 16; mov.b32 %s, %bf; mul.rn.f32 %v, %v, %s;
    mul.rn.f32 %ss, %v, %v;
    shfl.sync.bfly.b32 %o, %ss, 16, 31, 0xffffffff; add.rn.f32 %ss, %ss, %o;
    shfl.sync.bfly.b32 %o, %ss,  8, 31, 0xffffffff; add.rn.f32 %ss, %ss, %o;
    shfl.sync.bfly.b32 %o, %ss,  4, 31, 0xffffffff; add.rn.f32 %ss, %ss, %o;
    shfl.sync.bfly.b32 %o, %ss,  2, 31, 0xffffffff; add.rn.f32 %ss, %ss, %o;
    shfl.sync.bfly.b32 %o, %ss,  1, 31, 0xffffffff; add.rn.f32 %ss, %ss, %o;
    setp.eq.u32 %p0, %lane, 0; mov.u64 %addr, s_wsum; cvt.u64.u32 %slot_off, %warp; shl.b64 %slot_off, %slot_off, 2; add.u64 %addr, %addr, %slot_off;
    @%p0 st.shared.f32 [%addr], %ss; bar.sync 0;
    ld.shared.f32 %ss, [s_wsum+0]; ld.shared.f32 %o, [s_wsum+4]; add.rn.f32 %ss, %ss, %o; ld.shared.f32 %o, [s_wsum+8]; add.rn.f32 %ss, %ss, %o; ld.shared.f32 %o, [s_wsum+12]; add.rn.f32 %ss, %ss, %o;
    sqrt.rn.f32 %norm, %ss; add.rn.f32 %norm, %norm, 0f358637BD; div.rn.f32 %scale, %qkt, %norm; min.f32 %scale, %scale, 1.0;
    mul.rn.f32 %v, %v, %scale; mul.rn.f32 %v, %v, %tau;
    add.u64 %addr, %pqo, %off; st.global.f32 [%addr], %v; ret;
L_QV2_K:
    sub.u32 %h, %blk, %nq; mul.lo.u32 %t1, %m, %nkv; add.u32 %t1, %t1, %h; shl.b32 %t1, %t1, 7; add.u32 %t1, %t1, %tx;
    mul.wide.u32 %off, %t1, 4; add.u64 %addr, %pki, %off; ld.global.nc.f32 %v, [%addr];
    mul.rn.f32 %ss, %v, %v;
    shfl.sync.bfly.b32 %o, %ss, 16, 31, 0xffffffff; add.rn.f32 %ss, %ss, %o;
    shfl.sync.bfly.b32 %o, %ss,  8, 31, 0xffffffff; add.rn.f32 %ss, %ss, %o;
    shfl.sync.bfly.b32 %o, %ss,  4, 31, 0xffffffff; add.rn.f32 %ss, %ss, %o;
    shfl.sync.bfly.b32 %o, %ss,  2, 31, 0xffffffff; add.rn.f32 %ss, %ss, %o;
    shfl.sync.bfly.b32 %o, %ss,  1, 31, 0xffffffff; add.rn.f32 %ss, %ss, %o;
    setp.eq.u32 %p0, %lane, 0; mov.u64 %addr, s_wsum; cvt.u64.u32 %slot_off, %warp; shl.b64 %slot_off, %slot_off, 2; add.u64 %addr, %addr, %slot_off;
    @%p0 st.shared.f32 [%addr], %ss; bar.sync 0;
    ld.shared.f32 %ss, [s_wsum+0]; ld.shared.f32 %o, [s_wsum+4]; add.rn.f32 %ss, %ss, %o; ld.shared.f32 %o, [s_wsum+8]; add.rn.f32 %ss, %ss, %o; ld.shared.f32 %o, [s_wsum+12]; add.rn.f32 %ss, %ss, %o;
    sqrt.rn.f32 %norm, %ss; add.rn.f32 %norm, %norm, 0f358637BD; div.rn.f32 %scale, %qkt, %norm; min.f32 %scale, %scale, 1.0; mul.rn.f32 %v, %v, %scale;
    mov.b32 %bits, %v; shr.u32 %bf, %bits, 16; and.b32 %bf, %bf, 1; add.u32 %bits, %bits, 0x7FFF; add.u32 %bits, %bits, %bf; shr.u32 %bits, %bits, 16; cvt.u16.u32 %u16, %bits;
    cvt.u64.u32 %slot_off, %sid; mul.lo.u64 %slot_off, %slot_off, %kv_stride;
    mul.lo.u32 %t2, %pos, %nkv; add.u32 %t2, %t2, %h; shl.b32 %t2, %t2, 7; add.u32 %t2, %t2, %tx;
    mul.wide.u32 %off, %t2, 2; add.u64 %addr, %pkc, %slot_off; add.u64 %addr, %addr, %off; st.global.u16 [%addr], %u16; ret;
L_QV2_V:
    sub.u32 %h, %blk, %t1; mul.lo.u32 %t2, %m, %nkv; add.u32 %t2, %t2, %h; shl.b32 %t2, %t2, 7; add.u32 %t2, %t2, %tx;
    mul.wide.u32 %off, %t2, 4; add.u64 %addr, %pvi, %off; ld.global.nc.f32 %v, [%addr];
    mul.rn.f32 %ss, %v, %v;
    shfl.sync.bfly.b32 %o, %ss, 16, 31, 0xffffffff; add.rn.f32 %ss, %ss, %o;
    shfl.sync.bfly.b32 %o, %ss,  8, 31, 0xffffffff; add.rn.f32 %ss, %ss, %o;
    shfl.sync.bfly.b32 %o, %ss,  4, 31, 0xffffffff; add.rn.f32 %ss, %ss, %o;
    shfl.sync.bfly.b32 %o, %ss,  2, 31, 0xffffffff; add.rn.f32 %ss, %ss, %o;
    shfl.sync.bfly.b32 %o, %ss,  1, 31, 0xffffffff; add.rn.f32 %ss, %ss, %o;
    setp.eq.u32 %p0, %lane, 0; mov.u64 %addr, s_wsum; cvt.u64.u32 %slot_off, %warp; shl.b64 %slot_off, %slot_off, 2; add.u64 %addr, %addr, %slot_off;
    @%p0 st.shared.f32 [%addr], %ss; bar.sync 0;
    ld.shared.f32 %ss, [s_wsum+0]; ld.shared.f32 %o, [s_wsum+4]; add.rn.f32 %ss, %ss, %o; ld.shared.f32 %o, [s_wsum+8]; add.rn.f32 %ss, %ss, %o; ld.shared.f32 %o, [s_wsum+12]; add.rn.f32 %ss, %ss, %o;
    mul.rn.f32 %ss, %ss, 0f3C000000; add.rn.f32 %ss, %ss, %eps; rsqrt.approx.f32 %scale, %ss; mul.rn.f32 %v, %v, %scale;
    mov.b32 %bits, %v; shr.u32 %bf, %bits, 16; and.b32 %bf, %bf, 1; add.u32 %bits, %bits, 0x7FFF; add.u32 %bits, %bits, %bf; shr.u32 %bits, %bits, 16; cvt.u16.u32 %u16, %bits;
    cvt.u64.u32 %slot_off, %sid; mul.lo.u64 %slot_off, %slot_off, %kv_stride;
    mul.lo.u32 %t3, %pos, %nkv; add.u32 %t3, %t3, %h; shl.b32 %t3, %t3, 7; add.u32 %t3, %t3, %tx;
    mul.wide.u32 %off, %t3, 2; add.u64 %addr, %pvc, %slot_off; add.u64 %addr, %addr, %off; st.global.u16 [%addr], %u16; ret;
L_QV2_R:
    setp.ge.u32 %p0, %tx, 16; @%p0 bra L_QV2_X;
    sub.u32 %h, %blk, %t2; mul.lo.u32 %t3, %m, %nq; add.u32 %t3, %t3, %h; shl.b32 %t3, %t3, 4; add.u32 %t3, %t3, %tx;
    mul.wide.u32 %off, %t3, 4; add.u64 %addr, %pri, %off; ld.global.nc.f32 %v, [%addr];
    shl.b32 %t1, %h, 4; add.u32 %t1, %t1, %tx; mul.wide.u32 %slot_off, %t1, 2; add.u64 %addr, %prs, %slot_off;
    ld.global.nc.u16 %u16, [%addr]; cvt.u32.u16 %bf, %u16; shl.b32 %bf, %bf, 16; mov.b32 %s, %bf; mul.rn.f32 %v, %v, %s;
    mul.rn.f32 %ss, %v, %v;
    shfl.sync.bfly.b32 %o, %ss, 8, 31, 0x0000ffff; add.rn.f32 %ss, %ss, %o;
    shfl.sync.bfly.b32 %o, %ss, 4, 31, 0x0000ffff; add.rn.f32 %ss, %ss, %o;
    shfl.sync.bfly.b32 %o, %ss, 2, 31, 0x0000ffff; add.rn.f32 %ss, %ss, %o;
    shfl.sync.bfly.b32 %o, %ss, 1, 31, 0x0000ffff; add.rn.f32 %ss, %ss, %o;
    sqrt.rn.f32 %norm, %ss; add.rn.f32 %norm, %norm, 0f358637BD; div.rn.f32 %scale, %relt, %norm; min.f32 %scale, %scale, 1.0;
    mul.rn.f32 %v, %v, %scale; mul.rn.f32 %v, %v, %tau;
    add.u64 %addr, %pro, %off; st.global.f32 [%addr], %v;
L_QV2_X: ret;
}

// 8. q_blocks_moe_bucket_1cta: 1-launch parallel-bitmask deterministic MoE bucketing for M <= 64 (E <= 256)
//    Grid = (1, 1, 1), Block = (256, 1, 1). Parallel SMEM bitmask [256][16] + ascending LSB scan + 8-warp prefix sum.
//    Exact 0-ULP bit-identical ABI to 3-pass bucket_tiles.
.visible .entry q_blocks_moe_bucket_1cta(
    .param .u64 p_eids, .param .u64 p_wts_in, .param .u64 p_pairs, .param .u64 p_wts_out,
    .param .u64 p_cnt, .param .u32 p_M, .param .u32 p_max_m
)
.maxntid 256, 1, 1
{
    .shared .align 16 .u32 s_bm[4096];  // [256 experts][16 u32 words = 512 pair bits]
    .shared .align 16 .f32 s_wts[512];
    .shared .align 16 .u32 s_wcnt[8];
    .shared .align 16 .u32 s_wnt[8];
    .reg .pred %p<4>;
    .reg .u32 %tx, %warp, %lane, %M, %np, %mm, %i, %e, %cnt, %nt, %w, %mask, %rev, %bit, %off, %toff, %t, %val, %r0, %r1, %r2;
    .reg .u32 %sbm, %swts, %sw_c, %sw_n, %sptr;
    .reg .u64 %pe, %pwi, %pp, %pwo, %pc, %base, %addr, %boff;
    .reg .f32 %wt;
    ld.param.u64 %pe, [p_eids]; ld.param.u64 %pwi, [p_wts_in]; ld.param.u64 %pp, [p_pairs];
    ld.param.u64 %pwo, [p_wts_out]; ld.param.u64 %pc, [p_cnt];
    ld.param.u32 %M, [p_M]; ld.param.u32 %mm, [p_max_m];
    mov.u32 %tx, %tid.x; shr.u32 %warp, %tx, 5; and.b32 %lane, %tx, 31; shl.b32 %np, %M, 3;
    mov.u32 %sbm, s_bm; mov.u32 %swts, s_wts; mov.u32 %sw_c, s_wcnt; mov.u32 %sw_n, s_wnt;
    // 1. Zero s_bm[4096] (256 threads x 4 x v4.u32 = 16384 B)
    mov.u32 %r0, 0; shl.b32 %r1, %tx, 6; add.u32 %sptr, %sbm, %r1;
    st.shared.v4.u32 [%sptr +  0], {%r0,%r0,%r0,%r0}; st.shared.v4.u32 [%sptr + 16], {%r0,%r0,%r0,%r0};
    st.shared.v4.u32 [%sptr + 32], {%r0,%r0,%r0,%r0}; st.shared.v4.u32 [%sptr + 48], {%r0,%r0,%r0,%r0};
    bar.sync 0;
    // 2. Cooperatively load wts + set bitmask s_bm[e][i>>5] |= (1 << (i&31))
    mov.u32 %i, %tx;
L_B1_LD:
    setp.ge.u32 %p0, %i, %np; @%p0 bra L_B1_LDD;
    mul.wide.u32 %boff, %i, 4; add.u64 %addr, %pe, %boff; ld.global.nc.u32 %e, [%addr];
    add.u64 %addr, %pwi, %boff; ld.global.nc.f32 %wt, [%addr];
    shl.b32 %r0, %i, 2; add.u32 %sptr, %swts, %r0; st.shared.f32 [%sptr], %wt;
    shr.u32 %r0, %i, 5; and.b32 %r1, %i, 31; mov.u32 %r2, 1; shl.b32 %r2, %r2, %r1;
    shl.b32 %r1, %e, 6; shl.b32 %r0, %r0, 2; add.u32 %sptr, %sbm, %r1; add.u32 %sptr, %sptr, %r0;
    atom.shared.or.b32 %r0, [%sptr], %r2;
    add.u32 %i, %i, 256; bra L_B1_LD;
L_B1_LDD: bar.sync 0;
    // 3. Thread tx owns expert tx: scan only 16 bitmask words in ascending order!
    mul.wide.u32 %base, %tx, %mm; shl.b64 %base, %base, 2;
    mov.u32 %cnt, 0; mov.u32 %w, 0; shl.b32 %r2, %tx, 6; add.u32 %r2, %sbm, %r2;
L_B1_WLP:
    setp.ge.u32 %p0, %w, 16; @%p0 bra L_B1_SCD;
    shl.b32 %r0, %w, 2; add.u32 %sptr, %r2, %r0; ld.shared.u32 %mask, [%sptr];
L_B1_BLP:
    setp.eq.u32 %p1, %mask, 0; @%p1 bra L_B1_WN;
    brev.b32 %rev, %mask; clz.b32 %bit, %rev;
    sub.u32 %r0, %mask, 1; and.b32 %mask, %mask, %r0;
    shl.b32 %i, %w, 5; or.b32 %i, %i, %bit;
    shl.b32 %r0, %i, 2; add.u32 %sptr, %swts, %r0; ld.shared.f32 %wt, [%sptr];
    mul.wide.u32 %boff, %cnt, 4; add.u64 %boff, %base, %boff;
    add.u64 %addr, %pp, %boff; st.global.u32 [%addr], %i;
    add.u64 %addr, %pwo, %boff; st.global.f32 [%addr], %wt;
    add.u32 %cnt, %cnt, 1; bra L_B1_BLP;
L_B1_WN: add.u32 %w, %w, 1; bra L_B1_WLP;
L_B1_SCD:
    cvt.u64.u32 %boff, %tx; shl.b64 %boff, %boff, 2;
    add.u64 %addr, %pc, %boff; st.global.u32 [%addr], %cnt;
    add.u32 %nt, %cnt, 63; shr.u32 %nt, %nt, 6;
    // 4. Parallel 8-warp inclusive scan -> exclusive prefix sum for cnt & nt!
    mov.u32 %off, %cnt; mov.u32 %toff, %nt;
    shfl.sync.up.b32 %val|%p0, %off,  1, 0, 0xffffffff; @%p0 add.u32 %off,  %off,  %val;
    shfl.sync.up.b32 %val|%p0, %toff, 1, 0, 0xffffffff; @%p0 add.u32 %toff, %toff, %val;
    shfl.sync.up.b32 %val|%p0, %off,  2, 0, 0xffffffff; @%p0 add.u32 %off,  %off,  %val;
    shfl.sync.up.b32 %val|%p0, %toff, 2, 0, 0xffffffff; @%p0 add.u32 %toff, %toff, %val;
    shfl.sync.up.b32 %val|%p0, %off,  4, 0, 0xffffffff; @%p0 add.u32 %off,  %off,  %val;
    shfl.sync.up.b32 %val|%p0, %toff, 4, 0, 0xffffffff; @%p0 add.u32 %toff, %toff, %val;
    shfl.sync.up.b32 %val|%p0, %off,  8, 0, 0xffffffff; @%p0 add.u32 %off,  %off,  %val;
    shfl.sync.up.b32 %val|%p0, %toff, 8, 0, 0xffffffff; @%p0 add.u32 %toff, %toff, %val;
    shfl.sync.up.b32 %val|%p0, %off,  16, 0, 0xffffffff; @%p0 add.u32 %off,  %off,  %val;
    shfl.sync.up.b32 %val|%p0, %toff, 16, 0, 0xffffffff; @%p0 add.u32 %toff, %toff, %val;
    setp.eq.u32 %p0, %lane, 31; @!%p0 bra L_B1_WST_D;
    shl.b32 %r0, %warp, 2; add.u32 %sptr, %sw_c, %r0; st.shared.u32 [%sptr], %off;
    add.u32 %sptr, %sw_n, %r0; st.shared.u32 [%sptr], %toff;
L_B1_WST_D: bar.sync 0;
    setp.lt.u32 %p0, %tx, 8; @!%p0 bra L_B1_WSC_D;
    shl.b32 %r0, %tx, 2; add.u32 %sptr, %sw_c, %r0; ld.shared.u32 %r1, [%sptr];
    add.u32 %sptr, %sw_n, %r0; ld.shared.u32 %r2, [%sptr];
    shfl.sync.up.b32 %val|%p1, %r1, 1, 0, 0x000000ff; @%p1 add.u32 %r1, %r1, %val;
    shfl.sync.up.b32 %val|%p1, %r2, 1, 0, 0x000000ff; @%p1 add.u32 %r2, %r2, %val;
    shfl.sync.up.b32 %val|%p1, %r1, 2, 0, 0x000000ff; @%p1 add.u32 %r1, %r1, %val;
    shfl.sync.up.b32 %val|%p1, %r2, 2, 0, 0x000000ff; @%p1 add.u32 %r2, %r2, %val;
    shfl.sync.up.b32 %val|%p1, %r1, 4, 0, 0x000000ff; @%p1 add.u32 %r1, %r1, %val;
    shfl.sync.up.b32 %val|%p1, %r2, 4, 0, 0x000000ff; @%p1 add.u32 %r2, %r2, %val;
    add.u32 %sptr, %sw_c, %r0; st.shared.u32 [%sptr], %r1;
    add.u32 %sptr, %sw_n, %r0; st.shared.u32 [%sptr], %r2;
    setp.eq.u32 %p1, %tx, 7; @%p1 st.global.u32 [%pc + 3072], %r2;
L_B1_WSC_D: bar.sync 0;
    mov.u32 %r1, 0; mov.u32 %r2, 0;
    setp.gt.u32 %p0, %warp, 0; @!%p0 bra L_B1_EX;
    sub.u32 %r0, %warp, 1; shl.b32 %r0, %r0, 2;
    add.u32 %sptr, %sw_c, %r0; ld.shared.u32 %r1, [%sptr];
    add.u32 %sptr, %sw_n, %r0; ld.shared.u32 %r2, [%sptr];
L_B1_EX:
    add.u32 %off, %off, %r1; sub.u32 %off, %off, %cnt;
    add.u32 %toff, %toff, %r2; sub.u32 %toff, %toff, %nt;
    add.u64 %addr, %pc, 2048; add.u64 %addr, %addr, %boff; st.global.u32 [%addr], %off;
    // 5. Thread tx writes its tile_map entries [(tx<<16) | t] for t=0..nt-1
    setp.eq.u32 %p0, %nt, 0; @%p0 bra L_B1_EXIT;
    shl.b32 %r0, %tx, 16; mov.u32 %t, 0;
L_B1_TML:
    setp.ge.u32 %p0, %t, %nt; @%p0 bra L_B1_EXIT;
    add.u32 %val, %r0, %t; add.u32 %i, %toff, %t; cvt.u64.u32 %boff, %i; shl.b64 %boff, %boff, 2;
    add.u64 %addr, %pc, 4096; add.u64 %addr, %addr, %boff; st.global.u32 [%addr], %val;
    add.u32 %t, %t, 1; bra L_B1_TML;
L_B1_EXIT: ret;
}

// 9. q_blocks_i2_attn_res_mix_h2304: 576t (18 warps) exact 1-pass reg-resident AttnRes (H <= 2304, K <= 6, 0-ULP BI)
//    Grid = (M, 1, 1), Block = (576, 1, 1). Identical 13-param ABI to i2_attn_res_mix_f32. Zero %sb/%qb -> half regs!
.visible .entry q_blocks_i2_attn_res_mix_h2304(
    .param .u64 p_s0, .param .u64 p_s1, .param .u64 p_s2, .param .u64 p_s3, .param .u64 p_s4, .param .u64 p_s5,
    .param .u64 p_q, .param .u64 p_out,
    .param .u32 p_k, .param .u32 p_nq, .param .u32 p_m, .param .u32 p_h, .param .f32 p_eps
)
.maxntid 576, 1, 1
{
    .shared .align 8 .u64 s_ptrs[6];
    .shared .align 16 .f32 s_red[600]; // [k in 0..6][metric 0..5][warp 0..19] (stride 20 floats = 80B/metric, 400B/k)
    .shared .align 16 .f32 s_inv[8];
    .shared .align 16 .f32 s_sc[24];
    .reg .u64 %ps, %pq, %pout, %row_off, %h_bytes, %m_bytes, %addr, %sptr, %soff, %soff0, %tmp64;
    .reg .u32 %tx, %m, %K, %nq, %M, %H, %Hv, %k, %lane, %warp, %mask, %qi, %idx, %rb, %w;
    .reg .f32 %eps, %hf, %inv_sqrt_h, %ss, %d0, %d1, %d2, %d3, %o, %inv, %mx, %sm, %e, %w0, %v0, %v1, %v2, %v3;
    .reg .f32 %a0, %a1, %a2, %a3, %sa<24>, %qa<16>;
    .reg .pred %p, %pi0, %pq1, %pq2, %pq3, %pk<6>;

    ld.param.u64 %pq, [p_q]; ld.param.u64 %pout, [p_out];
    ld.param.u32 %K, [p_k]; ld.param.u32 %nq, [p_nq]; ld.param.u32 %M, [p_m]; ld.param.u32 %H, [p_h]; ld.param.f32 %eps, [p_eps];
    mov.u32 %tx, %tid.x; mov.u32 %m, %ctaid.x; and.b32 %lane, %tx, 31; shr.u32 %warp, %tx, 5; mov.u32 %mask, 0xffffffff;
    shr.u32 %Hv, %H, 2;
    mul.wide.u32 %row_off, %m, %H; shl.b64 %row_off, %row_off, 2;
    cvt.u64.u32 %h_bytes, %H; shl.b64 %h_bytes, %h_bytes, 2;
    mul.wide.u32 %m_bytes, %M, %H; shl.b64 %m_bytes, %m_bytes, 2;
    setp.eq.u32 %p, %tx, 0; @!%p bra L_AH_PS;
    ld.param.u64 %tmp64, [p_s0]; add.u64 %tmp64, %tmp64, %row_off; st.shared.u64 [s_ptrs +  0], %tmp64;
    ld.param.u64 %tmp64, [p_s1]; add.u64 %tmp64, %tmp64, %row_off; st.shared.u64 [s_ptrs +  8], %tmp64;
    ld.param.u64 %tmp64, [p_s2]; add.u64 %tmp64, %tmp64, %row_off; st.shared.u64 [s_ptrs + 16], %tmp64;
    ld.param.u64 %tmp64, [p_s3]; add.u64 %tmp64, %tmp64, %row_off; st.shared.u64 [s_ptrs + 24], %tmp64;
    ld.param.u64 %tmp64, [p_s4]; add.u64 %tmp64, %tmp64, %row_off; st.shared.u64 [s_ptrs + 32], %tmp64;
    ld.param.u64 %tmp64, [p_s5]; add.u64 %tmp64, %tmp64, %row_off; st.shared.u64 [s_ptrs + 40], %tmp64;
L_AH_PS: bar.sync 0;
    setp.gt.u32 %pq1, %nq, 1; setp.gt.u32 %pq2, %nq, 2; setp.gt.u32 %pq3, %nq, 3;
    setp.lt.u32 %pi0, %tx, %Hv; mul.wide.u32 %soff0, %tx, 16;
    setp.gt.u32 %pk0, %K, 0; setp.gt.u32 %pk1, %K, 1; setp.gt.u32 %pk2, %K, 2;
    setp.gt.u32 %pk3, %K, 3; setp.gt.u32 %pk4, %K, 4; setp.gt.u32 %pk5, %K, 5;
    mov.f32 %qa0,0.0; mov.f32 %qa1,0.0; mov.f32 %qa2,0.0; mov.f32 %qa3,0.0;
    mov.f32 %qa4,0.0; mov.f32 %qa5,0.0; mov.f32 %qa6,0.0; mov.f32 %qa7,0.0;
    mov.f32 %qa8,0.0; mov.f32 %qa9,0.0; mov.f32 %qa10,0.0; mov.f32 %qa11,0.0;
    mov.f32 %qa12,0.0; mov.f32 %qa13,0.0; mov.f32 %qa14,0.0; mov.f32 %qa15,0.0;
    add.u64 %addr, %pq, %soff0; @%pi0 ld.global.nc.v4.f32 {%qa0,%qa1,%qa2,%qa3}, [%addr];
    @!%pq1 bra L_AH_K;
    add.u64 %addr, %pq, %h_bytes; add.u64 %tmp64, %addr, %soff0; @%pi0 ld.global.nc.v4.f32 {%qa4,%qa5,%qa6,%qa7}, [%tmp64];
    @!%pq2 bra L_AH_K;
    add.u64 %addr, %addr, %h_bytes; add.u64 %tmp64, %addr, %soff0; @%pi0 ld.global.nc.v4.f32 {%qa8,%qa9,%qa10,%qa11}, [%tmp64];
    @!%pq3 bra L_AH_K;
    add.u64 %addr, %addr, %h_bytes; add.u64 %tmp64, %addr, %soff0; @%pi0 ld.global.nc.v4.f32 {%qa12,%qa13,%qa14,%qa15}, [%tmp64];
L_AH_K:
    @!%pk0 bra L_AH_RED;
    ld.shared.u64 %ps, [s_ptrs + 0];
    mov.f32 %sa0,0.0; mov.f32 %sa1,0.0; mov.f32 %sa2,0.0; mov.f32 %sa3,0.0;
    add.u64 %addr, %ps, %soff0; @%pi0 ld.global.nc.v4.f32 {%sa0,%sa1,%sa2,%sa3}, [%addr];
    mul.rn.f32 %ss,%sa0,%sa0; fma.rn.f32 %ss,%sa1,%sa1,%ss; fma.rn.f32 %ss,%sa2,%sa2,%ss; fma.rn.f32 %ss,%sa3,%sa3,%ss;
    mul.rn.f32 %d0,%qa0,%sa0; fma.rn.f32 %d0,%qa1,%sa1,%d0; fma.rn.f32 %d0,%qa2,%sa2,%d0; fma.rn.f32 %d0,%qa3,%sa3,%d0;
    mov.f32 %d1,0.0; mov.f32 %d2,0.0; mov.f32 %d3,0.0;
    @!%pq1 bra L_AH_R0;
    mul.rn.f32 %d1,%qa4,%sa0; fma.rn.f32 %d1,%qa5,%sa1,%d1; fma.rn.f32 %d1,%qa6,%sa2,%d1; fma.rn.f32 %d1,%qa7,%sa3,%d1;
    @!%pq2 bra L_AH_R0;
    mul.rn.f32 %d2,%qa8,%sa0; fma.rn.f32 %d2,%qa9,%sa1,%d2; fma.rn.f32 %d2,%qa10,%sa2,%d2; fma.rn.f32 %d2,%qa11,%sa3,%d2;
    @!%pq3 bra L_AH_R0;
    mul.rn.f32 %d3,%qa12,%sa0; fma.rn.f32 %d3,%qa13,%sa1,%d3; fma.rn.f32 %d3,%qa14,%sa2,%d3; fma.rn.f32 %d3,%qa15,%sa3,%d3;
L_AH_R0:
    shfl.sync.bfly.b32 %o,%ss,16,31,%mask; add.rn.f32 %ss,%ss,%o; shfl.sync.bfly.b32 %o,%ss,8,31,%mask; add.rn.f32 %ss,%ss,%o; shfl.sync.bfly.b32 %o,%ss,4,31,%mask; add.rn.f32 %ss,%ss,%o; shfl.sync.bfly.b32 %o,%ss,2,31,%mask; add.rn.f32 %ss,%ss,%o; shfl.sync.bfly.b32 %o,%ss,1,31,%mask; add.rn.f32 %ss,%ss,%o;
    shfl.sync.bfly.b32 %o,%d0,16,31,%mask; add.rn.f32 %d0,%d0,%o; shfl.sync.bfly.b32 %o,%d0,8,31,%mask; add.rn.f32 %d0,%d0,%o; shfl.sync.bfly.b32 %o,%d0,4,31,%mask; add.rn.f32 %d0,%d0,%o; shfl.sync.bfly.b32 %o,%d0,2,31,%mask; add.rn.f32 %d0,%d0,%o; shfl.sync.bfly.b32 %o,%d0,1,31,%mask; add.rn.f32 %d0,%d0,%o;
    @!%pq1 bra L_AH_S0;
    shfl.sync.bfly.b32 %o,%d1,16,31,%mask; add.rn.f32 %d1,%d1,%o; shfl.sync.bfly.b32 %o,%d1,8,31,%mask; add.rn.f32 %d1,%d1,%o; shfl.sync.bfly.b32 %o,%d1,4,31,%mask; add.rn.f32 %d1,%d1,%o; shfl.sync.bfly.b32 %o,%d1,2,31,%mask; add.rn.f32 %d1,%d1,%o; shfl.sync.bfly.b32 %o,%d1,1,31,%mask; add.rn.f32 %d1,%d1,%o;
    @!%pq2 bra L_AH_S0;
    shfl.sync.bfly.b32 %o,%d2,16,31,%mask; add.rn.f32 %d2,%d2,%o; shfl.sync.bfly.b32 %o,%d2,8,31,%mask; add.rn.f32 %d2,%d2,%o; shfl.sync.bfly.b32 %o,%d2,4,31,%mask; add.rn.f32 %d2,%d2,%o; shfl.sync.bfly.b32 %o,%d2,2,31,%mask; add.rn.f32 %d2,%d2,%o; shfl.sync.bfly.b32 %o,%d2,1,31,%mask; add.rn.f32 %d2,%d2,%o;
    @!%pq3 bra L_AH_S0;
    shfl.sync.bfly.b32 %o,%d3,16,31,%mask; add.rn.f32 %d3,%d3,%o; shfl.sync.bfly.b32 %o,%d3,8,31,%mask; add.rn.f32 %d3,%d3,%o; shfl.sync.bfly.b32 %o,%d3,4,31,%mask; add.rn.f32 %d3,%d3,%o; shfl.sync.bfly.b32 %o,%d3,2,31,%mask; add.rn.f32 %d3,%d3,%o; shfl.sync.bfly.b32 %o,%d3,1,31,%mask; add.rn.f32 %d3,%d3,%o;
L_AH_S0: setp.eq.u32 %p, %lane, 0; @!%p bra L_AH_N0;
    shl.b32 %idx, %warp, 2; add.u32 %rb, %idx, 0; mov.u64 %sptr, s_red; cvt.u64.u32 %soff, %rb; add.u64 %sptr, %sptr, %soff;
    st.shared.f32 [%sptr +   0], %ss; st.shared.f32 [%sptr +  80], %d0; st.shared.f32 [%sptr + 160], %d1; st.shared.f32 [%sptr + 240], %d2; st.shared.f32 [%sptr + 320], %d3;
L_AH_N0:
    @!%pk1 bra L_AH_RED;
    ld.shared.u64 %ps, [s_ptrs + 8];
    mov.f32 %sa4,0.0; mov.f32 %sa5,0.0; mov.f32 %sa6,0.0; mov.f32 %sa7,0.0;
    add.u64 %addr, %ps, %soff0; @%pi0 ld.global.nc.v4.f32 {%sa4,%sa5,%sa6,%sa7}, [%addr];
    mul.rn.f32 %ss,%sa4,%sa4; fma.rn.f32 %ss,%sa5,%sa5,%ss; fma.rn.f32 %ss,%sa6,%sa6,%ss; fma.rn.f32 %ss,%sa7,%sa7,%ss;
    mul.rn.f32 %d0,%qa0,%sa4; fma.rn.f32 %d0,%qa1,%sa5,%d0; fma.rn.f32 %d0,%qa2,%sa6,%d0; fma.rn.f32 %d0,%qa3,%sa7,%d0;
    mov.f32 %d1,0.0; mov.f32 %d2,0.0; mov.f32 %d3,0.0;
    @!%pq1 bra L_AH_R1;
    mul.rn.f32 %d1,%qa4,%sa4; fma.rn.f32 %d1,%qa5,%sa5,%d1; fma.rn.f32 %d1,%qa6,%sa6,%d1; fma.rn.f32 %d1,%qa7,%sa7,%d1;
    @!%pq2 bra L_AH_R1;
    mul.rn.f32 %d2,%qa8,%sa4; fma.rn.f32 %d2,%qa9,%sa5,%d2; fma.rn.f32 %d2,%qa10,%sa6,%d2; fma.rn.f32 %d2,%qa11,%sa7,%d2;
    @!%pq3 bra L_AH_R1;
    mul.rn.f32 %d3,%qa12,%sa4; fma.rn.f32 %d3,%qa13,%sa5,%d3; fma.rn.f32 %d3,%qa14,%sa6,%d3; fma.rn.f32 %d3,%qa15,%sa7,%d3;
L_AH_R1:
    shfl.sync.bfly.b32 %o,%ss,16,31,%mask; add.rn.f32 %ss,%ss,%o; shfl.sync.bfly.b32 %o,%ss,8,31,%mask; add.rn.f32 %ss,%ss,%o; shfl.sync.bfly.b32 %o,%ss,4,31,%mask; add.rn.f32 %ss,%ss,%o; shfl.sync.bfly.b32 %o,%ss,2,31,%mask; add.rn.f32 %ss,%ss,%o; shfl.sync.bfly.b32 %o,%ss,1,31,%mask; add.rn.f32 %ss,%ss,%o;
    shfl.sync.bfly.b32 %o,%d0,16,31,%mask; add.rn.f32 %d0,%d0,%o; shfl.sync.bfly.b32 %o,%d0,8,31,%mask; add.rn.f32 %d0,%d0,%o; shfl.sync.bfly.b32 %o,%d0,4,31,%mask; add.rn.f32 %d0,%d0,%o; shfl.sync.bfly.b32 %o,%d0,2,31,%mask; add.rn.f32 %d0,%d0,%o; shfl.sync.bfly.b32 %o,%d0,1,31,%mask; add.rn.f32 %d0,%d0,%o;
    @!%pq1 bra L_AH_S1;
    shfl.sync.bfly.b32 %o,%d1,16,31,%mask; add.rn.f32 %d1,%d1,%o; shfl.sync.bfly.b32 %o,%d1,8,31,%mask; add.rn.f32 %d1,%d1,%o; shfl.sync.bfly.b32 %o,%d1,4,31,%mask; add.rn.f32 %d1,%d1,%o; shfl.sync.bfly.b32 %o,%d1,2,31,%mask; add.rn.f32 %d1,%d1,%o; shfl.sync.bfly.b32 %o,%d1,1,31,%mask; add.rn.f32 %d1,%d1,%o;
    @!%pq2 bra L_AH_S1;
    shfl.sync.bfly.b32 %o,%d2,16,31,%mask; add.rn.f32 %d2,%d2,%o; shfl.sync.bfly.b32 %o,%d2,8,31,%mask; add.rn.f32 %d2,%d2,%o; shfl.sync.bfly.b32 %o,%d2,4,31,%mask; add.rn.f32 %d2,%d2,%o; shfl.sync.bfly.b32 %o,%d2,2,31,%mask; add.rn.f32 %d2,%d2,%o; shfl.sync.bfly.b32 %o,%d2,1,31,%mask; add.rn.f32 %d2,%d2,%o;
    @!%pq3 bra L_AH_S1;
    shfl.sync.bfly.b32 %o,%d3,16,31,%mask; add.rn.f32 %d3,%d3,%o; shfl.sync.bfly.b32 %o,%d3,8,31,%mask; add.rn.f32 %d3,%d3,%o; shfl.sync.bfly.b32 %o,%d3,4,31,%mask; add.rn.f32 %d3,%d3,%o; shfl.sync.bfly.b32 %o,%d3,2,31,%mask; add.rn.f32 %d3,%d3,%o; shfl.sync.bfly.b32 %o,%d3,1,31,%mask; add.rn.f32 %d3,%d3,%o;
L_AH_S1: setp.eq.u32 %p, %lane, 0; @!%p bra L_AH_N1;
    shl.b32 %idx, %warp, 2; add.u32 %rb, %idx, 400; mov.u64 %sptr, s_red; cvt.u64.u32 %soff, %rb; add.u64 %sptr, %sptr, %soff;
    st.shared.f32 [%sptr +   0], %ss; st.shared.f32 [%sptr +  80], %d0; st.shared.f32 [%sptr + 160], %d1; st.shared.f32 [%sptr + 240], %d2; st.shared.f32 [%sptr + 320], %d3;
L_AH_N1:
    @!%pk2 bra L_AH_RED;
    ld.shared.u64 %ps, [s_ptrs + 16];
    mov.f32 %sa8,0.0; mov.f32 %sa9,0.0; mov.f32 %sa10,0.0; mov.f32 %sa11,0.0;
    add.u64 %addr, %ps, %soff0; @%pi0 ld.global.nc.v4.f32 {%sa8,%sa9,%sa10,%sa11}, [%addr];
    mul.rn.f32 %ss,%sa8,%sa8; fma.rn.f32 %ss,%sa9,%sa9,%ss; fma.rn.f32 %ss,%sa10,%sa10,%ss; fma.rn.f32 %ss,%sa11,%sa11,%ss;
    mul.rn.f32 %d0,%qa0,%sa8; fma.rn.f32 %d0,%qa1,%sa9,%d0; fma.rn.f32 %d0,%qa2,%sa10,%d0; fma.rn.f32 %d0,%qa3,%sa11,%d0;
    mov.f32 %d1,0.0; mov.f32 %d2,0.0; mov.f32 %d3,0.0;
    @!%pq1 bra L_AH_R2;
    mul.rn.f32 %d1,%qa4,%sa8; fma.rn.f32 %d1,%qa5,%sa9,%d1; fma.rn.f32 %d1,%qa6,%sa10,%d1; fma.rn.f32 %d1,%qa7,%sa11,%d1;
    @!%pq2 bra L_AH_R2;
    mul.rn.f32 %d2,%qa8,%sa8; fma.rn.f32 %d2,%qa9,%sa9,%d2; fma.rn.f32 %d2,%qa10,%sa10,%d2; fma.rn.f32 %d2,%qa11,%sa11,%d2;
    @!%pq3 bra L_AH_R2;
    mul.rn.f32 %d3,%qa12,%sa8; fma.rn.f32 %d3,%qa13,%sa9,%d3; fma.rn.f32 %d3,%qa14,%sa10,%d3; fma.rn.f32 %d3,%qa15,%sa11,%d3;
L_AH_R2:
    shfl.sync.bfly.b32 %o,%ss,16,31,%mask; add.rn.f32 %ss,%ss,%o; shfl.sync.bfly.b32 %o,%ss,8,31,%mask; add.rn.f32 %ss,%ss,%o; shfl.sync.bfly.b32 %o,%ss,4,31,%mask; add.rn.f32 %ss,%ss,%o; shfl.sync.bfly.b32 %o,%ss,2,31,%mask; add.rn.f32 %ss,%ss,%o; shfl.sync.bfly.b32 %o,%ss,1,31,%mask; add.rn.f32 %ss,%ss,%o;
    shfl.sync.bfly.b32 %o,%d0,16,31,%mask; add.rn.f32 %d0,%d0,%o; shfl.sync.bfly.b32 %o,%d0,8,31,%mask; add.rn.f32 %d0,%d0,%o; shfl.sync.bfly.b32 %o,%d0,4,31,%mask; add.rn.f32 %d0,%d0,%o; shfl.sync.bfly.b32 %o,%d0,2,31,%mask; add.rn.f32 %d0,%d0,%o; shfl.sync.bfly.b32 %o,%d0,1,31,%mask; add.rn.f32 %d0,%d0,%o;
    @!%pq1 bra L_AH_S2;
    shfl.sync.bfly.b32 %o,%d1,16,31,%mask; add.rn.f32 %d1,%d1,%o; shfl.sync.bfly.b32 %o,%d1,8,31,%mask; add.rn.f32 %d1,%d1,%o; shfl.sync.bfly.b32 %o,%d1,4,31,%mask; add.rn.f32 %d1,%d1,%o; shfl.sync.bfly.b32 %o,%d1,2,31,%mask; add.rn.f32 %d1,%d1,%o; shfl.sync.bfly.b32 %o,%d1,1,31,%mask; add.rn.f32 %d1,%d1,%o;
    @!%pq2 bra L_AH_S2;
    shfl.sync.bfly.b32 %o,%d2,16,31,%mask; add.rn.f32 %d2,%d2,%o; shfl.sync.bfly.b32 %o,%d2,8,31,%mask; add.rn.f32 %d2,%d2,%o; shfl.sync.bfly.b32 %o,%d2,4,31,%mask; add.rn.f32 %d2,%d2,%o; shfl.sync.bfly.b32 %o,%d2,2,31,%mask; add.rn.f32 %d2,%d2,%o; shfl.sync.bfly.b32 %o,%d2,1,31,%mask; add.rn.f32 %d2,%d2,%o;
    @!%pq3 bra L_AH_S2;
    shfl.sync.bfly.b32 %o,%d3,16,31,%mask; add.rn.f32 %d3,%d3,%o; shfl.sync.bfly.b32 %o,%d3,8,31,%mask; add.rn.f32 %d3,%d3,%o; shfl.sync.bfly.b32 %o,%d3,4,31,%mask; add.rn.f32 %d3,%d3,%o; shfl.sync.bfly.b32 %o,%d3,2,31,%mask; add.rn.f32 %d3,%d3,%o; shfl.sync.bfly.b32 %o,%d3,1,31,%mask; add.rn.f32 %d3,%d3,%o;
L_AH_S2: setp.eq.u32 %p, %lane, 0; @!%p bra L_AH_N2;
    shl.b32 %idx, %warp, 2; add.u32 %rb, %idx, 800; mov.u64 %sptr, s_red; cvt.u64.u32 %soff, %rb; add.u64 %sptr, %sptr, %soff;
    st.shared.f32 [%sptr +   0], %ss; st.shared.f32 [%sptr +  80], %d0; st.shared.f32 [%sptr + 160], %d1; st.shared.f32 [%sptr + 240], %d2; st.shared.f32 [%sptr + 320], %d3;
L_AH_N2:
    @!%pk3 bra L_AH_RED;
    ld.shared.u64 %ps, [s_ptrs + 24];
    mov.f32 %sa12,0.0; mov.f32 %sa13,0.0; mov.f32 %sa14,0.0; mov.f32 %sa15,0.0;
    add.u64 %addr, %ps, %soff0; @%pi0 ld.global.nc.v4.f32 {%sa12,%sa13,%sa14,%sa15}, [%addr];
    mul.rn.f32 %ss,%sa12,%sa12; fma.rn.f32 %ss,%sa13,%sa13,%ss; fma.rn.f32 %ss,%sa14,%sa14,%ss; fma.rn.f32 %ss,%sa15,%sa15,%ss;
    mul.rn.f32 %d0,%qa0,%sa12; fma.rn.f32 %d0,%qa1,%sa13,%d0; fma.rn.f32 %d0,%qa2,%sa14,%d0; fma.rn.f32 %d0,%qa3,%sa15,%d0;
    mov.f32 %d1,0.0; mov.f32 %d2,0.0; mov.f32 %d3,0.0;
    @!%pq1 bra L_AH_R3;
    mul.rn.f32 %d1,%qa4,%sa12; fma.rn.f32 %d1,%qa5,%sa13,%d1; fma.rn.f32 %d1,%qa6,%sa14,%d1; fma.rn.f32 %d1,%qa7,%sa15,%d1;
    @!%pq2 bra L_AH_R3;
    mul.rn.f32 %d2,%qa8,%sa12; fma.rn.f32 %d2,%qa9,%sa13,%d2; fma.rn.f32 %d2,%qa10,%sa14,%d2; fma.rn.f32 %d2,%qa11,%sa15,%d2;
    @!%pq3 bra L_AH_R3;
    mul.rn.f32 %d3,%qa12,%sa12; fma.rn.f32 %d3,%qa13,%sa13,%d3; fma.rn.f32 %d3,%qa14,%sa14,%d3; fma.rn.f32 %d3,%qa15,%sa15,%d3;
L_AH_R3:
    shfl.sync.bfly.b32 %o,%ss,16,31,%mask; add.rn.f32 %ss,%ss,%o; shfl.sync.bfly.b32 %o,%ss,8,31,%mask; add.rn.f32 %ss,%ss,%o; shfl.sync.bfly.b32 %o,%ss,4,31,%mask; add.rn.f32 %ss,%ss,%o; shfl.sync.bfly.b32 %o,%ss,2,31,%mask; add.rn.f32 %ss,%ss,%o; shfl.sync.bfly.b32 %o,%ss,1,31,%mask; add.rn.f32 %ss,%ss,%o;
    shfl.sync.bfly.b32 %o,%d0,16,31,%mask; add.rn.f32 %d0,%d0,%o; shfl.sync.bfly.b32 %o,%d0,8,31,%mask; add.rn.f32 %d0,%d0,%o; shfl.sync.bfly.b32 %o,%d0,4,31,%mask; add.rn.f32 %d0,%d0,%o; shfl.sync.bfly.b32 %o,%d0,2,31,%mask; add.rn.f32 %d0,%d0,%o; shfl.sync.bfly.b32 %o,%d0,1,31,%mask; add.rn.f32 %d0,%d0,%o;
    @!%pq1 bra L_AH_S3;
    shfl.sync.bfly.b32 %o,%d1,16,31,%mask; add.rn.f32 %d1,%d1,%o; shfl.sync.bfly.b32 %o,%d1,8,31,%mask; add.rn.f32 %d1,%d1,%o; shfl.sync.bfly.b32 %o,%d1,4,31,%mask; add.rn.f32 %d1,%d1,%o; shfl.sync.bfly.b32 %o,%d1,2,31,%mask; add.rn.f32 %d1,%d1,%o; shfl.sync.bfly.b32 %o,%d1,1,31,%mask; add.rn.f32 %d1,%d1,%o;
    @!%pq2 bra L_AH_S3;
    shfl.sync.bfly.b32 %o,%d2,16,31,%mask; add.rn.f32 %d2,%d2,%o; shfl.sync.bfly.b32 %o,%d2,8,31,%mask; add.rn.f32 %d2,%d2,%o; shfl.sync.bfly.b32 %o,%d2,4,31,%mask; add.rn.f32 %d2,%d2,%o; shfl.sync.bfly.b32 %o,%d2,2,31,%mask; add.rn.f32 %d2,%d2,%o; shfl.sync.bfly.b32 %o,%d2,1,31,%mask; add.rn.f32 %d2,%d2,%o;
    @!%pq3 bra L_AH_S3;
    shfl.sync.bfly.b32 %o,%d3,16,31,%mask; add.rn.f32 %d3,%d3,%o; shfl.sync.bfly.b32 %o,%d3,8,31,%mask; add.rn.f32 %d3,%d3,%o; shfl.sync.bfly.b32 %o,%d3,4,31,%mask; add.rn.f32 %d3,%d3,%o; shfl.sync.bfly.b32 %o,%d3,2,31,%mask; add.rn.f32 %d3,%d3,%o; shfl.sync.bfly.b32 %o,%d3,1,31,%mask; add.rn.f32 %d3,%d3,%o;
L_AH_S3: setp.eq.u32 %p, %lane, 0; @!%p bra L_AH_N3;
    shl.b32 %idx, %warp, 2; add.u32 %rb, %idx, 1200; mov.u64 %sptr, s_red; cvt.u64.u32 %soff, %rb; add.u64 %sptr, %sptr, %soff;
    st.shared.f32 [%sptr +   0], %ss; st.shared.f32 [%sptr +  80], %d0; st.shared.f32 [%sptr + 160], %d1; st.shared.f32 [%sptr + 240], %d2; st.shared.f32 [%sptr + 320], %d3;
L_AH_N3:
    @!%pk4 bra L_AH_RED;
    ld.shared.u64 %ps, [s_ptrs + 32];
    mov.f32 %sa16,0.0; mov.f32 %sa17,0.0; mov.f32 %sa18,0.0; mov.f32 %sa19,0.0;
    add.u64 %addr, %ps, %soff0; @%pi0 ld.global.nc.v4.f32 {%sa16,%sa17,%sa18,%sa19}, [%addr];
    mul.rn.f32 %ss,%sa16,%sa16; fma.rn.f32 %ss,%sa17,%sa17,%ss; fma.rn.f32 %ss,%sa18,%sa18,%ss; fma.rn.f32 %ss,%sa19,%sa19,%ss;
    mul.rn.f32 %d0,%qa0,%sa16; fma.rn.f32 %d0,%qa1,%sa17,%d0; fma.rn.f32 %d0,%qa2,%sa18,%d0; fma.rn.f32 %d0,%qa3,%sa19,%d0;
    mov.f32 %d1,0.0; mov.f32 %d2,0.0; mov.f32 %d3,0.0;
    @!%pq1 bra L_AH_R4;
    mul.rn.f32 %d1,%qa4,%sa16; fma.rn.f32 %d1,%qa5,%sa17,%d1; fma.rn.f32 %d1,%qa6,%sa18,%d1; fma.rn.f32 %d1,%qa7,%sa19,%d1;
    @!%pq2 bra L_AH_R4;
    mul.rn.f32 %d2,%qa8,%sa16; fma.rn.f32 %d2,%qa9,%sa17,%d2; fma.rn.f32 %d2,%qa10,%sa18,%d2; fma.rn.f32 %d2,%qa11,%sa19,%d2;
    @!%pq3 bra L_AH_R4;
    mul.rn.f32 %d3,%qa12,%sa16; fma.rn.f32 %d3,%qa13,%sa17,%d3; fma.rn.f32 %d3,%qa14,%sa18,%d3; fma.rn.f32 %d3,%qa15,%sa19,%d3;
L_AH_R4:
    shfl.sync.bfly.b32 %o,%ss,16,31,%mask; add.rn.f32 %ss,%ss,%o; shfl.sync.bfly.b32 %o,%ss,8,31,%mask; add.rn.f32 %ss,%ss,%o; shfl.sync.bfly.b32 %o,%ss,4,31,%mask; add.rn.f32 %ss,%ss,%o; shfl.sync.bfly.b32 %o,%ss,2,31,%mask; add.rn.f32 %ss,%ss,%o; shfl.sync.bfly.b32 %o,%ss,1,31,%mask; add.rn.f32 %ss,%ss,%o;
    shfl.sync.bfly.b32 %o,%d0,16,31,%mask; add.rn.f32 %d0,%d0,%o; shfl.sync.bfly.b32 %o,%d0,8,31,%mask; add.rn.f32 %d0,%d0,%o; shfl.sync.bfly.b32 %o,%d0,4,31,%mask; add.rn.f32 %d0,%d0,%o; shfl.sync.bfly.b32 %o,%d0,2,31,%mask; add.rn.f32 %d0,%d0,%o; shfl.sync.bfly.b32 %o,%d0,1,31,%mask; add.rn.f32 %d0,%d0,%o;
    @!%pq1 bra L_AH_S4;
    shfl.sync.bfly.b32 %o,%d1,16,31,%mask; add.rn.f32 %d1,%d1,%o; shfl.sync.bfly.b32 %o,%d1,8,31,%mask; add.rn.f32 %d1,%d1,%o; shfl.sync.bfly.b32 %o,%d1,4,31,%mask; add.rn.f32 %d1,%d1,%o; shfl.sync.bfly.b32 %o,%d1,2,31,%mask; add.rn.f32 %d1,%d1,%o; shfl.sync.bfly.b32 %o,%d1,1,31,%mask; add.rn.f32 %d1,%d1,%o;
    @!%pq2 bra L_AH_S4;
    shfl.sync.bfly.b32 %o,%d2,16,31,%mask; add.rn.f32 %d2,%d2,%o; shfl.sync.bfly.b32 %o,%d2,8,31,%mask; add.rn.f32 %d2,%d2,%o; shfl.sync.bfly.b32 %o,%d2,4,31,%mask; add.rn.f32 %d2,%d2,%o; shfl.sync.bfly.b32 %o,%d2,2,31,%mask; add.rn.f32 %d2,%d2,%o; shfl.sync.bfly.b32 %o,%d2,1,31,%mask; add.rn.f32 %d2,%d2,%o;
    @!%pq3 bra L_AH_S4;
    shfl.sync.bfly.b32 %o,%d3,16,31,%mask; add.rn.f32 %d3,%d3,%o; shfl.sync.bfly.b32 %o,%d3,8,31,%mask; add.rn.f32 %d3,%d3,%o; shfl.sync.bfly.b32 %o,%d3,4,31,%mask; add.rn.f32 %d3,%d3,%o; shfl.sync.bfly.b32 %o,%d3,2,31,%mask; add.rn.f32 %d3,%d3,%o; shfl.sync.bfly.b32 %o,%d3,1,31,%mask; add.rn.f32 %d3,%d3,%o;
L_AH_S4: setp.eq.u32 %p, %lane, 0; @!%p bra L_AH_N4;
    shl.b32 %idx, %warp, 2; add.u32 %rb, %idx, 1600; mov.u64 %sptr, s_red; cvt.u64.u32 %soff, %rb; add.u64 %sptr, %sptr, %soff;
    st.shared.f32 [%sptr +   0], %ss; st.shared.f32 [%sptr +  80], %d0; st.shared.f32 [%sptr + 160], %d1; st.shared.f32 [%sptr + 240], %d2; st.shared.f32 [%sptr + 320], %d3;
L_AH_N4:
    @!%pk5 bra L_AH_RED;
    ld.shared.u64 %ps, [s_ptrs + 40];
    mov.f32 %sa20,0.0; mov.f32 %sa21,0.0; mov.f32 %sa22,0.0; mov.f32 %sa23,0.0;
    add.u64 %addr, %ps, %soff0; @%pi0 ld.global.nc.v4.f32 {%sa20,%sa21,%sa22,%sa23}, [%addr];
    mul.rn.f32 %ss,%sa20,%sa20; fma.rn.f32 %ss,%sa21,%sa21,%ss; fma.rn.f32 %ss,%sa22,%sa22,%ss; fma.rn.f32 %ss,%sa23,%sa23,%ss;
    mul.rn.f32 %d0,%qa0,%sa20; fma.rn.f32 %d0,%qa1,%sa21,%d0; fma.rn.f32 %d0,%qa2,%sa22,%d0; fma.rn.f32 %d0,%qa3,%sa23,%d0;
    mov.f32 %d1,0.0; mov.f32 %d2,0.0; mov.f32 %d3,0.0;
    @!%pq1 bra L_AH_R5;
    mul.rn.f32 %d1,%qa4,%sa20; fma.rn.f32 %d1,%qa5,%sa21,%d1; fma.rn.f32 %d1,%qa6,%sa22,%d1; fma.rn.f32 %d1,%qa7,%sa23,%d1;
    @!%pq2 bra L_AH_R5;
    mul.rn.f32 %d2,%qa8,%sa20; fma.rn.f32 %d2,%qa9,%sa21,%d2; fma.rn.f32 %d2,%qa10,%sa22,%d2; fma.rn.f32 %d2,%qa11,%sa23,%d2;
    @!%pq3 bra L_AH_R5;
    mul.rn.f32 %d3,%qa12,%sa20; fma.rn.f32 %d3,%qa13,%sa21,%d3; fma.rn.f32 %d3,%qa14,%sa22,%d3; fma.rn.f32 %d3,%qa15,%sa23,%d3;
L_AH_R5:
    shfl.sync.bfly.b32 %o,%ss,16,31,%mask; add.rn.f32 %ss,%ss,%o; shfl.sync.bfly.b32 %o,%ss,8,31,%mask; add.rn.f32 %ss,%ss,%o; shfl.sync.bfly.b32 %o,%ss,4,31,%mask; add.rn.f32 %ss,%ss,%o; shfl.sync.bfly.b32 %o,%ss,2,31,%mask; add.rn.f32 %ss,%ss,%o; shfl.sync.bfly.b32 %o,%ss,1,31,%mask; add.rn.f32 %ss,%ss,%o;
    shfl.sync.bfly.b32 %o,%d0,16,31,%mask; add.rn.f32 %d0,%d0,%o; shfl.sync.bfly.b32 %o,%d0,8,31,%mask; add.rn.f32 %d0,%d0,%o; shfl.sync.bfly.b32 %o,%d0,4,31,%mask; add.rn.f32 %d0,%d0,%o; shfl.sync.bfly.b32 %o,%d0,2,31,%mask; add.rn.f32 %d0,%d0,%o; shfl.sync.bfly.b32 %o,%d0,1,31,%mask; add.rn.f32 %d0,%d0,%o;
    @!%pq1 bra L_AH_S5;
    shfl.sync.bfly.b32 %o,%d1,16,31,%mask; add.rn.f32 %d1,%d1,%o; shfl.sync.bfly.b32 %o,%d1,8,31,%mask; add.rn.f32 %d1,%d1,%o; shfl.sync.bfly.b32 %o,%d1,4,31,%mask; add.rn.f32 %d1,%d1,%o; shfl.sync.bfly.b32 %o,%d1,2,31,%mask; add.rn.f32 %d1,%d1,%o; shfl.sync.bfly.b32 %o,%d1,1,31,%mask; add.rn.f32 %d1,%d1,%o;
    @!%pq2 bra L_AH_S5;
    shfl.sync.bfly.b32 %o,%d2,16,31,%mask; add.rn.f32 %d2,%d2,%o; shfl.sync.bfly.b32 %o,%d2,8,31,%mask; add.rn.f32 %d2,%d2,%o; shfl.sync.bfly.b32 %o,%d2,4,31,%mask; add.rn.f32 %d2,%d2,%o; shfl.sync.bfly.b32 %o,%d2,2,31,%mask; add.rn.f32 %d2,%d2,%o; shfl.sync.bfly.b32 %o,%d2,1,31,%mask; add.rn.f32 %d2,%d2,%o;
    @!%pq3 bra L_AH_S5;
    shfl.sync.bfly.b32 %o,%d3,16,31,%mask; add.rn.f32 %d3,%d3,%o; shfl.sync.bfly.b32 %o,%d3,8,31,%mask; add.rn.f32 %d3,%d3,%o; shfl.sync.bfly.b32 %o,%d3,4,31,%mask; add.rn.f32 %d3,%d3,%o; shfl.sync.bfly.b32 %o,%d3,2,31,%mask; add.rn.f32 %d3,%d3,%o; shfl.sync.bfly.b32 %o,%d3,1,31,%mask; add.rn.f32 %d3,%d3,%o;
L_AH_S5: setp.eq.u32 %p, %lane, 0; @!%p bra L_AH_N5;
    shl.b32 %idx, %warp, 2; add.u32 %rb, %idx, 2000; mov.u64 %sptr, s_red; cvt.u64.u32 %soff, %rb; add.u64 %sptr, %sptr, %soff;
    st.shared.f32 [%sptr +   0], %ss; st.shared.f32 [%sptr +  80], %d0; st.shared.f32 [%sptr + 160], %d1; st.shared.f32 [%sptr + 240], %d2; st.shared.f32 [%sptr + 320], %d3;
L_AH_N5:
L_AH_RED: bar.sync 0;
    // Parallel warp 0 reduction across 18 warps (lanes 0..17 hold warp 0..17, lanes 18..31 hold 0.0 -> 5-step shfl.bfly!)
    setp.eq.u32 %p, %warp, 0; @!%p bra L_AH_COMB;
    cvt.rn.f32.u32 %hf, %H; rsqrt.approx.f32 %inv_sqrt_h, %hf;
    setp.lt.u32 %p, %lane, 18;
    mov.u32 %k, 0;
L_AH_RK: setp.ge.u32 %pk0, %k, %K; @%pk0 bra L_AH_SM;
    mul.lo.u32 %rb, %k, 400; shl.b32 %idx, %lane, 2; add.u32 %rb, %rb, %idx;
    mov.u64 %sptr, s_red; cvt.u64.u32 %soff, %rb; add.u64 %sptr, %sptr, %soff;
    mov.f32 %ss, 0.0; @%p ld.shared.f32 %ss, [%sptr + 0];
    shfl.sync.bfly.b32 %o,%ss,16,31,%mask; add.rn.f32 %ss,%ss,%o; shfl.sync.bfly.b32 %o,%ss,8,31,%mask; add.rn.f32 %ss,%ss,%o; shfl.sync.bfly.b32 %o,%ss,4,31,%mask; add.rn.f32 %ss,%ss,%o; shfl.sync.bfly.b32 %o,%ss,2,31,%mask; add.rn.f32 %ss,%ss,%o; shfl.sync.bfly.b32 %o,%ss,1,31,%mask; add.rn.f32 %ss,%ss,%o;
    div.rn.f32 %ss, %ss, %hf; add.rn.f32 %ss, %ss, %eps; rsqrt.approx.f32 %inv, %ss;
    setp.eq.u32 %pk1, %lane, 0; mov.u64 %addr, s_inv; cvt.u64.u32 %soff, %k; shl.b64 %soff, %soff, 2; add.u64 %addr, %addr, %soff; @%pk1 st.shared.f32 [%addr], %inv;
    mul.rn.f32 %inv, %inv, %inv_sqrt_h; mov.u32 %qi, 0;
L_AH_RQ: setp.ge.u32 %pk0, %qi, %nq; @%pk0 bra L_AH_RKN;
    add.u32 %idx, %qi, 1; mul.lo.u32 %idx, %idx, 80; cvt.u64.u32 %soff, %idx; add.u64 %addr, %sptr, %soff;
    mov.f32 %d0, 0.0; @%p ld.shared.f32 %d0, [%addr];
    shfl.sync.bfly.b32 %o,%d0,16,31,%mask; add.rn.f32 %d0,%d0,%o; shfl.sync.bfly.b32 %o,%d0,8,31,%mask; add.rn.f32 %d0,%d0,%o; shfl.sync.bfly.b32 %o,%d0,4,31,%mask; add.rn.f32 %d0,%d0,%o; shfl.sync.bfly.b32 %o,%d0,2,31,%mask; add.rn.f32 %d0,%d0,%o; shfl.sync.bfly.b32 %o,%d0,1,31,%mask; add.rn.f32 %d0,%d0,%o;
    mul.rn.f32 %d0, %d0, %inv;
    mul.lo.u32 %idx, %qi, 6; add.u32 %idx, %idx, %k; mov.u64 %addr, s_sc; cvt.u64.u32 %soff, %idx; shl.b64 %soff, %soff, 2; add.u64 %addr, %addr, %soff;
    @%pk1 st.shared.f32 [%addr], %d0;
    add.u32 %qi, %qi, 1; bra L_AH_RQ;
L_AH_RKN: add.u32 %k, %k, 1; bra L_AH_RK;
L_AH_SM:
    setp.eq.u32 %p, %lane, 0; @!%p bra L_AH_COMB;
    mov.u32 %qi, 0;
L_AH_SMQ: setp.ge.u32 %p, %qi, %nq; @%p bra L_AH_COMB;
    mul.lo.u32 %idx, %qi, 6; mov.u64 %sptr, s_sc; cvt.u64.u32 %soff, %idx; shl.b64 %soff, %soff, 2; add.u64 %sptr, %sptr, %soff;
    ld.shared.f32 %mx, [%sptr]; mov.u32 %k, 1;
L_AH_SMM: setp.ge.u32 %p, %k, %K; @%p bra L_AH_SME;
    cvt.u64.u32 %soff, %k; shl.b64 %soff, %soff, 2; add.u64 %addr, %sptr, %soff; ld.shared.f32 %v0, [%addr]; max.f32 %mx, %mx, %v0; add.u32 %k, %k, 1; bra L_AH_SMM;
L_AH_SME: mov.f32 %sm, 0.0; mov.u32 %k, 0;
L_AH_SMEL: setp.ge.u32 %p, %k, %K; @%p bra L_AH_SMN;
    cvt.u64.u32 %soff, %k; shl.b64 %soff, %soff, 2; add.u64 %addr, %sptr, %soff; ld.shared.f32 %v0, [%addr];
    sub.rn.f32 %v0, %v0, %mx; mul.rn.f32 %v0, %v0, 0f3FB8AA3B; ex2.approx.f32 %e, %v0; st.shared.f32 [%addr], %e; add.rn.f32 %sm, %sm, %e; add.u32 %k, %k, 1; bra L_AH_SMEL;
L_AH_SMN: mov.u32 %k, 0;
L_AH_SMNL: setp.ge.u32 %p, %k, %K; @%p bra L_AH_SMQN;
    cvt.u64.u32 %soff, %k; shl.b64 %soff, %soff, 2; add.u64 %addr, %sptr, %soff; ld.shared.f32 %e, [%addr]; div.rn.f32 %e, %e, %sm;
    mov.u64 %tmp64, s_inv; add.u64 %tmp64, %tmp64, %soff; ld.shared.f32 %inv, [%tmp64]; mul.rn.f32 %e, %e, %inv; st.shared.f32 [%addr], %e; add.u32 %k, %k, 1; bra L_AH_SMNL;
L_AH_SMQN: add.u32 %qi, %qi, 1; bra L_AH_SMQ;

L_AH_COMB: bar.sync 0;
    @!%pi0 bra L_AH_EXIT;
    setp.gt.u32 %pk1, %K, 1; setp.gt.u32 %pk2, %K, 2; setp.gt.u32 %pk3, %K, 3; setp.gt.u32 %pk4, %K, 4; setp.gt.u32 %pk5, %K, 5;
    mov.u32 %qi, 0; add.u64 %tmp64, %pout, %row_off; add.u64 %tmp64, %tmp64, %soff0;
L_AH_1PO: setp.ge.u32 %p, %qi, %nq; @%p bra L_AH_EXIT;
    mul.lo.u32 %idx, %qi, 6; mov.u64 %sptr, s_sc; cvt.u64.u32 %soff, %idx; shl.b64 %soff, %soff, 2; add.u64 %sptr, %sptr, %soff;
    ld.shared.f32 %w0, [%sptr + 0];
    mul.rn.f32 %a0,%w0,%sa0; mul.rn.f32 %a1,%w0,%sa1; mul.rn.f32 %a2,%w0,%sa2; mul.rn.f32 %a3,%w0,%sa3;
    @!%pk1 bra L_AH_ST;
    ld.shared.f32 %w0, [%sptr + 4];
    fma.rn.f32 %a0,%w0,%sa4,%a0; fma.rn.f32 %a1,%w0,%sa5,%a1; fma.rn.f32 %a2,%w0,%sa6,%a2; fma.rn.f32 %a3,%w0,%sa7,%a3;
    @!%pk2 bra L_AH_ST;
    ld.shared.f32 %w0, [%sptr + 8];
    fma.rn.f32 %a0,%w0,%sa8,%a0; fma.rn.f32 %a1,%w0,%sa9,%a1; fma.rn.f32 %a2,%w0,%sa10,%a2; fma.rn.f32 %a3,%w0,%sa11,%a3;
    @!%pk3 bra L_AH_ST;
    ld.shared.f32 %w0, [%sptr + 12];
    fma.rn.f32 %a0,%w0,%sa12,%a0; fma.rn.f32 %a1,%w0,%sa13,%a1; fma.rn.f32 %a2,%w0,%sa14,%a2; fma.rn.f32 %a3,%w0,%sa15,%a3;
    @!%pk4 bra L_AH_ST;
    ld.shared.f32 %w0, [%sptr + 16];
    fma.rn.f32 %a0,%w0,%sa16,%a0; fma.rn.f32 %a1,%w0,%sa17,%a1; fma.rn.f32 %a2,%w0,%sa18,%a2; fma.rn.f32 %a3,%w0,%sa19,%a3;
    @!%pk5 bra L_AH_ST;
    ld.shared.f32 %w0, [%sptr + 20];
    fma.rn.f32 %a0,%w0,%sa20,%a0; fma.rn.f32 %a1,%w0,%sa21,%a1; fma.rn.f32 %a2,%w0,%sa22,%a2; fma.rn.f32 %a3,%w0,%sa23,%a3;
L_AH_ST:
    st.global.v4.f32 [%tmp64], {%a0,%a1,%a2,%a3};
    add.u64 %tmp64, %tmp64, %m_bytes; add.u32 %qi, %qi, 1; bra L_AH_1PO;
L_AH_EXIT: ret;
}

// 10. q_blocks_i2_sconv_static_v4_dec: vectorized v4.f32 decode static ShortConv (C % 4 == 0)
//     Optional dual K+V (Grid.z = 2) AND optional fused residual_add (p_res != 0). Exact 0-ULP BI!
//     Grid = (ceil(C/512), M, 1 or 2), Block = (128, 1, 1).
.visible .entry q_blocks_i2_sconv_static_v4_dec(
    .param .u64 p_in0, .param .u64 p_st0, .param .u64 p_w0, .param .u64 p_out0,
    .param .u64 p_in1, .param .u64 p_st1, .param .u64 p_w1, .param .u64 p_out1,
    .param .u64 p_res, .param .u64 p_meta,
    .param .u32 p_c, .param .u64 p_slot_stride, .param .u32 p_batched
)
.maxntid 128, 1, 1
{
    .reg .pred %p<4>;
    .reg .u32 %cv, %Cv, %c, %m, %wh, %bat, %sid, %u0, %u1, %bf;
    .reg .u64 %pin, %pst, %pw, %pout, %pres, %pmeta, %stride, %rowb, %off, %so, %addr;
    .reg .f32 %s0_<4>, %s1_<4>, %s2_<4>, %x<4>, %y<4>, %r<4>, %w0, %w1, %w2, %w3;
    ld.param.u32 %c, [p_c]; shr.u32 %Cv, %c, 2;
    mov.u32 %cv, %ctaid.x; shl.b32 %cv, %cv, 7; mov.u32 %u0, %tid.x; add.u32 %cv, %cv, %u0;
    setp.ge.u32 %p0, %cv, %Cv; @%p0 bra L_SV4_X;
    mov.u32 %m, %ctaid.y; mov.u32 %wh, %ctaid.z;
    setp.eq.u32 %p0, %wh, 0;
    @%p0 ld.param.u64 %pin, [p_in0]; @%p0 ld.param.u64 %pst, [p_st0]; @%p0 ld.param.u64 %pw, [p_w0]; @%p0 ld.param.u64 %pout, [p_out0];
    @!%p0 ld.param.u64 %pin, [p_in1]; @!%p0 ld.param.u64 %pst, [p_st1]; @!%p0 ld.param.u64 %pw, [p_w1]; @!%p0 ld.param.u64 %pout, [p_out1];
    ld.param.u64 %pres, [p_res]; ld.param.u64 %pmeta, [p_meta]; ld.param.u64 %stride, [p_slot_stride]; ld.param.u32 %bat, [p_batched];
    mov.u32 %sid, 0; setp.ne.u32 %p1, %bat, 0; @!%p1 bra L_SV4_SID;
    mul.wide.u32 %off, %m, 4; add.u64 %addr, %pmeta, %off; ld.global.nc.u32 %sid, [%addr];
L_SV4_SID:
    cvt.u64.u32 %so, %sid; mul.lo.u64 %so, %so, %stride; add.u64 %pst, %pst, %so;
    cvt.u64.u32 %rowb, %c; shl.b64 %rowb, %rowb, 2;
    mul.wide.u32 %off, %cv, 16; add.u64 %pst, %pst, %off;
    ld.global.v4.f32 {%s0_0,%s0_1,%s0_2,%s0_3}, [%pst];
    add.u64 %addr, %pst, %rowb; ld.global.v4.f32 {%s1_0,%s1_1,%s1_2,%s1_3}, [%addr];
    add.u64 %addr, %addr, %rowb; ld.global.v4.f32 {%s2_0,%s2_1,%s2_2,%s2_3}, [%addr];
    mul.wide.u32 %so, %m, %c; shl.b64 %so, %so, 2; add.u64 %so, %so, %off;
    add.u64 %addr, %pin, %so; ld.global.nc.v4.f32 {%x0,%x1,%x2,%x3}, [%addr];
    // Store shifted state (s1, s2, x)
    st.global.v4.f32 [%pst], {%s1_0,%s1_1,%s1_2,%s1_3};
    add.u64 %addr, %pst, %rowb; st.global.v4.f32 [%addr], {%s2_0,%s2_1,%s2_2,%s2_3};
    add.u64 %addr, %addr, %rowb; st.global.v4.f32 [%addr], {%x0,%x1,%x2,%x3};
    // Weights layout: [C, 4] BF16 -> 4 channels x 8 B = 32 B
    mul.wide.u32 %off, %cv, 32; add.u64 %pw, %pw, %off;
    ld.global.nc.v2.u32 {%u0, %u1}, [%pw + 0];
    shl.b32 %bf, %u0, 16; mov.b32 %w0, %bf; and.b32 %bf, %u0, 0xFFFF0000; mov.b32 %w1, %bf;
    shl.b32 %bf, %u1, 16; mov.b32 %w2, %bf; and.b32 %bf, %u1, 0xFFFF0000; mov.b32 %w3, %bf;
    mul.rn.f32 %y0, %s0_0, %w0; fma.rn.f32 %y0, %s1_0, %w1, %y0; fma.rn.f32 %y0, %s2_0, %w2, %y0; fma.rn.f32 %y0, %x0, %w3, %y0;
    add.rn.f32 %y0, %y0, %x0; mul.rn.f32 %y0, %y0, 0f3EE4F92E;
    ld.global.nc.v2.u32 {%u0, %u1}, [%pw + 8];
    shl.b32 %bf, %u0, 16; mov.b32 %w0, %bf; and.b32 %bf, %u0, 0xFFFF0000; mov.b32 %w1, %bf;
    shl.b32 %bf, %u1, 16; mov.b32 %w2, %bf; and.b32 %bf, %u1, 0xFFFF0000; mov.b32 %w3, %bf;
    mul.rn.f32 %y1, %s0_1, %w0; fma.rn.f32 %y1, %s1_1, %w1, %y1; fma.rn.f32 %y1, %s2_1, %w2, %y1; fma.rn.f32 %y1, %x1, %w3, %y1;
    add.rn.f32 %y1, %y1, %x1; mul.rn.f32 %y1, %y1, 0f3EE4F92E;
    ld.global.nc.v2.u32 {%u0, %u1}, [%pw + 16];
    shl.b32 %bf, %u0, 16; mov.b32 %w0, %bf; and.b32 %bf, %u0, 0xFFFF0000; mov.b32 %w1, %bf;
    shl.b32 %bf, %u1, 16; mov.b32 %w2, %bf; and.b32 %bf, %u1, 0xFFFF0000; mov.b32 %w3, %bf;
    mul.rn.f32 %y2, %s0_2, %w0; fma.rn.f32 %y2, %s1_2, %w1, %y2; fma.rn.f32 %y2, %s2_2, %w2, %y2; fma.rn.f32 %y2, %x2, %w3, %y2;
    add.rn.f32 %y2, %y2, %x2; mul.rn.f32 %y2, %y2, 0f3EE4F92E;
    ld.global.nc.v2.u32 {%u0, %u1}, [%pw + 24];
    shl.b32 %bf, %u0, 16; mov.b32 %w0, %bf; and.b32 %bf, %u0, 0xFFFF0000; mov.b32 %w1, %bf;
    shl.b32 %bf, %u1, 16; mov.b32 %w2, %bf; and.b32 %bf, %u1, 0xFFFF0000; mov.b32 %w3, %bf;
    mul.rn.f32 %y3, %s0_3, %w0; fma.rn.f32 %y3, %s1_3, %w1, %y3; fma.rn.f32 %y3, %s2_3, %w2, %y3; fma.rn.f32 %y3, %x3, %w3, %y3;
    add.rn.f32 %y3, %y3, %x3; mul.rn.f32 %y3, %y3, 0f3EE4F92E;
    setp.ne.u64 %p2, %pres, 0; @!%p2 bra L_SV4_ST;
    add.u64 %addr, %pres, %so; ld.global.nc.v4.f32 {%r0,%r1,%r2,%r3}, [%addr];
    add.rn.f32 %y0, %r0, %y0; add.rn.f32 %y1, %r1, %y1; add.rn.f32 %y2, %r2, %y2; add.rn.f32 %y3, %r3, %y3;
L_SV4_ST:
    add.u64 %addr, %pout, %so; st.global.v4.f32 [%addr], {%y0,%y1,%y2,%y3};
L_SV4_X: ret;
}

// 11. q_blocks_strip_pad_f32: 1-launch 2D copy [rows, v_pad] -> [rows, v_unpad] (eliminates B=64 DtoD loop!)
//     Grid = (ceil(v_unpad / 256), rows, 1), Block = (256, 1, 1).
.visible .entry q_blocks_strip_pad_f32(
    .param .u64 p_src, .param .u64 p_dst, .param .u32 p_v_pad, .param .u32 p_v_unpad
)
.maxntid 256, 1, 1
{
    .reg .pred %p0;
    .reg .u32 %c, %r, %vp, %vu, %tx;
    .reg .u64 %ps, %pd, %off, %off2;
    .reg .f32 %v;
    ld.param.u64 %ps, [p_src]; ld.param.u64 %pd, [p_dst]; ld.param.u32 %vp, [p_v_pad]; ld.param.u32 %vu, [p_v_unpad];
    mov.u32 %c, %ctaid.x; shl.b32 %c, %c, 8; mov.u32 %tx, %tid.x; add.u32 %c, %c, %tx;
    setp.ge.u32 %p0, %c, %vu; @%p0 bra L_STP_X;
    mov.u32 %r, %ctaid.y; cvt.u64.u32 %off2, %c;
    mul.wide.u32 %off, %r, %vp; add.u64 %off, %off, %off2; shl.b64 %off, %off, 2;
    add.u64 %ps, %ps, %off; ld.global.nc.f32 %v, [%ps];
    mul.wide.u32 %off, %r, %vu; add.u64 %off, %off, %off2; shl.b64 %off, %off, 2;
    add.u64 %pd, %pd, %off; st.global.f32 [%pd], %v;
L_STP_X: ret;
}

// 12. q_blocks_i2_qkvr_prep_v3: vectorized 1-warp/head Q/K/V (v4.f32) + 4-R-heads/warp (v2.f32)
//     8 warps/CTA (256t), ZERO SMEM, ZERO bar.sync. Grid = (ceil((nq+2*nkv+ceil(nq/4))/8), M, 1).
.visible .entry q_blocks_i2_qkvr_prep_v3(
    .param .u64 p_q_in, .param .u64 p_k_in, .param .u64 p_v_in, .param .u64 p_r_in,
    .param .u64 p_q_scale, .param .u64 p_r_scale, .param .u64 p_q_out, .param .u64 p_r_out,
    .param .u64 p_k_cache, .param .u64 p_v_cache, .param .u64 p_meta,
    .param .u32 p_nq, .param .u32 p_nkv, .param .f32 p_qk_thresh, .param .f32 p_rel_thresh,
    .param .f32 p_eps, .param .u32 p_is_full, .param .u32 p_log_floor, .param .f32 p_log_alpha,
    .param .u64 p_kv_stride, .param .u32 p_batched, .param .u32 p_pos_off
)
.maxntid 256, 1, 1
{
    .reg .pred %p<6>;
    .reg .u32 %tx, %warp, %lane, %wid, %m, %nq, %nkv, %is_full, %lfloor, %bat, %pos_off;
    .reg .u32 %sid, %pos, %h, %t1, %t2, %t3, %u0, %u1, %bf;
    .reg .u64 %pqi, %pki, %pvi, %pri, %pqs, %prs, %pqo, %pro, %pkc, %pvc, %pmeta, %kv_stride;
    .reg .u64 %off, %addr, %slot_off, %pos_off64;
    .reg .f32 %qkt, %relt, %eps, %lalpha, %v0, %v1, %v2, %v3, %s0, %s1, %s2, %s3, %ss, %o, %norm, %scale, %tau, %fp, %fl;
    .reg .b32 %hb0, %hb1;
    ld.param.u32 %nq, [p_nq]; ld.param.u32 %nkv, [p_nkv];
    mov.u32 %tx, %tid.x; shr.u32 %warp, %tx, 5; and.b32 %lane, %tx, 31;
    mov.u32 %wid, %ctaid.x; shl.b32 %wid, %wid, 3; add.u32 %wid, %wid, %warp;
    add.u32 %t1, %nq, %nkv; add.u32 %t2, %t1, %nkv; add.u32 %t3, %nq, 3; shr.u32 %t3, %t3, 2; add.u32 %t3, %t2, %t3;
    setp.ge.u32 %p0, %wid, %t3; @%p0 bra L_QV3_X;
    mov.u32 %m, %ctaid.y;
    ld.param.u64 %pmeta, [p_meta]; ld.param.u32 %bat, [p_batched]; ld.param.u32 %pos_off, [p_pos_off];
    setp.ne.u32 %p0, %bat, 0; @%p0 bra L_QV3_BAT;
    mov.u32 %sid, 0; ld.global.u32 %pos, [%pmeta]; add.u32 %pos, %pos, %m; bra L_QV3_META;
L_QV3_BAT:
    mul.wide.u32 %off, %m, 4; add.u64 %addr, %pmeta, %off; ld.global.nc.u32 %sid, [%addr];
    cvt.u64.u32 %pos_off64, %pos_off; add.u64 %addr, %addr, %pos_off64; ld.global.nc.u32 %pos, [%addr];
L_QV3_META:
    ld.param.u32 %is_full, [p_is_full]; ld.param.u32 %lfloor, [p_log_floor]; ld.param.f32 %lalpha, [p_log_alpha];
    mov.f32 %tau, 1.0;
    setp.ne.u32 %p0, %is_full, 0; setp.ge.u32 %p1, %pos, %lfloor; and.pred %p0, %p0, %p1; @!%p0 bra L_QV3_DISP;
    add.u32 %u0, %pos, 1; cvt.rn.f32.u32 %fp, %u0; cvt.rn.f32.u32 %fl, %lfloor; div.rn.f32 %fp, %fp, %fl;
    lg2.approx.f32 %fp, %fp; mul.rn.f32 %fp, %fp, 0f3F317218; fma.rn.f32 %tau, %lalpha, %fp, 1.0;
L_QV3_DISP:
    setp.lt.u32 %p0, %wid, %nq; @%p0 bra L_QV3_Q;
    setp.lt.u32 %p0, %wid, %t1; @%p0 bra L_QV3_K;
    setp.lt.u32 %p0, %wid, %t2; @%p0 bra L_QV3_V;
    bra L_QV3_R;
L_QV3_Q:
    ld.param.u64 %pqi, [p_q_in]; ld.param.u64 %pqs, [p_q_scale]; ld.param.u64 %pqo, [p_q_out]; ld.param.f32 %qkt, [p_qk_thresh];
    mov.u32 %h, %wid; mul.lo.u32 %u0, %m, %nq; add.u32 %u0, %u0, %h; shl.b32 %u0, %u0, 7; shl.b32 %u1, %lane, 2; add.u32 %u0, %u0, %u1;
    mul.wide.u32 %off, %u0, 4; add.u64 %addr, %pqi, %off; ld.global.nc.v4.f32 {%v0,%v1,%v2,%v3}, [%addr];
    shl.b32 %u0, %h, 7; add.u32 %u0, %u0, %u1; mul.wide.u32 %slot_off, %u0, 2; add.u64 %addr, %pqs, %slot_off;
    ld.global.nc.v2.u32 {%u0, %u1}, [%addr];
    shl.b32 %bf, %u0, 16; mov.b32 %s0, %bf; and.b32 %bf, %u0, 0xFFFF0000; mov.b32 %s1, %bf;
    shl.b32 %bf, %u1, 16; mov.b32 %s2, %bf; and.b32 %bf, %u1, 0xFFFF0000; mov.b32 %s3, %bf;
    mul.rn.f32 %v0, %v0, %s0; mul.rn.f32 %v1, %v1, %s1; mul.rn.f32 %v2, %v2, %s2; mul.rn.f32 %v3, %v3, %s3;
    mul.rn.f32 %ss, %v0, %v0; fma.rn.f32 %ss, %v1, %v1, %ss; fma.rn.f32 %ss, %v2, %v2, %ss; fma.rn.f32 %ss, %v3, %v3, %ss;
    shfl.sync.bfly.b32 %o, %ss, 16, 31, 0xffffffff; add.rn.f32 %ss, %ss, %o;
    shfl.sync.bfly.b32 %o, %ss,  8, 31, 0xffffffff; add.rn.f32 %ss, %ss, %o;
    shfl.sync.bfly.b32 %o, %ss,  4, 31, 0xffffffff; add.rn.f32 %ss, %ss, %o;
    shfl.sync.bfly.b32 %o, %ss,  2, 31, 0xffffffff; add.rn.f32 %ss, %ss, %o;
    shfl.sync.bfly.b32 %o, %ss,  1, 31, 0xffffffff; add.rn.f32 %ss, %ss, %o;
    sqrt.rn.f32 %norm, %ss; add.rn.f32 %norm, %norm, 0f358637BD; div.rn.f32 %scale, %qkt, %norm; min.f32 %scale, %scale, 1.0;
    mul.rn.f32 %scale, %scale, %tau;
    mul.rn.f32 %v0, %v0, %scale; mul.rn.f32 %v1, %v1, %scale; mul.rn.f32 %v2, %v2, %scale; mul.rn.f32 %v3, %v3, %scale;
    add.u64 %addr, %pqo, %off; st.global.v4.f32 [%addr], {%v0,%v1,%v2,%v3}; ret;
L_QV3_K:
    ld.param.u64 %pki, [p_k_in]; ld.param.u64 %pkc, [p_k_cache]; ld.param.u64 %kv_stride, [p_kv_stride]; ld.param.f32 %qkt, [p_qk_thresh];
    sub.u32 %h, %wid, %nq; mul.lo.u32 %u0, %m, %nkv; add.u32 %u0, %u0, %h; shl.b32 %u0, %u0, 7; shl.b32 %u1, %lane, 2; add.u32 %u0, %u0, %u1;
    mul.wide.u32 %off, %u0, 4; add.u64 %addr, %pki, %off; ld.global.nc.v4.f32 {%v0,%v1,%v2,%v3}, [%addr];
    mul.rn.f32 %ss, %v0, %v0; fma.rn.f32 %ss, %v1, %v1, %ss; fma.rn.f32 %ss, %v2, %v2, %ss; fma.rn.f32 %ss, %v3, %v3, %ss;
    shfl.sync.bfly.b32 %o, %ss, 16, 31, 0xffffffff; add.rn.f32 %ss, %ss, %o;
    shfl.sync.bfly.b32 %o, %ss,  8, 31, 0xffffffff; add.rn.f32 %ss, %ss, %o;
    shfl.sync.bfly.b32 %o, %ss,  4, 31, 0xffffffff; add.rn.f32 %ss, %ss, %o;
    shfl.sync.bfly.b32 %o, %ss,  2, 31, 0xffffffff; add.rn.f32 %ss, %ss, %o;
    shfl.sync.bfly.b32 %o, %ss,  1, 31, 0xffffffff; add.rn.f32 %ss, %ss, %o;
    sqrt.rn.f32 %norm, %ss; add.rn.f32 %norm, %norm, 0f358637BD; div.rn.f32 %scale, %qkt, %norm; min.f32 %scale, %scale, 1.0;
    mul.rn.f32 %v0, %v0, %scale; mul.rn.f32 %v1, %v1, %scale; mul.rn.f32 %v2, %v2, %scale; mul.rn.f32 %v3, %v3, %scale;
    cvt.rn.bf16x2.f32 %hb0, %v1, %v0; cvt.rn.bf16x2.f32 %hb1, %v3, %v2;
    cvt.u64.u32 %slot_off, %sid; mul.lo.u64 %slot_off, %slot_off, %kv_stride;
    mul.lo.u32 %u0, %pos, %nkv; add.u32 %u0, %u0, %h; shl.b32 %u0, %u0, 7; add.u32 %u0, %u0, %u1;
    mul.wide.u32 %off, %u0, 2; add.u64 %addr, %pkc, %slot_off; add.u64 %addr, %addr, %off; st.global.v2.b32 [%addr], {%hb0, %hb1}; ret;
L_QV3_V:
    ld.param.u64 %pvi, [p_v_in]; ld.param.u64 %pvc, [p_v_cache]; ld.param.u64 %kv_stride, [p_kv_stride]; ld.param.f32 %eps, [p_eps];
    sub.u32 %h, %wid, %t1; mul.lo.u32 %u0, %m, %nkv; add.u32 %u0, %u0, %h; shl.b32 %u0, %u0, 7; shl.b32 %u1, %lane, 2; add.u32 %u0, %u0, %u1;
    mul.wide.u32 %off, %u0, 4; add.u64 %addr, %pvi, %off; ld.global.nc.v4.f32 {%v0,%v1,%v2,%v3}, [%addr];
    mul.rn.f32 %ss, %v0, %v0; fma.rn.f32 %ss, %v1, %v1, %ss; fma.rn.f32 %ss, %v2, %v2, %ss; fma.rn.f32 %ss, %v3, %v3, %ss;
    shfl.sync.bfly.b32 %o, %ss, 16, 31, 0xffffffff; add.rn.f32 %ss, %ss, %o;
    shfl.sync.bfly.b32 %o, %ss,  8, 31, 0xffffffff; add.rn.f32 %ss, %ss, %o;
    shfl.sync.bfly.b32 %o, %ss,  4, 31, 0xffffffff; add.rn.f32 %ss, %ss, %o;
    shfl.sync.bfly.b32 %o, %ss,  2, 31, 0xffffffff; add.rn.f32 %ss, %ss, %o;
    shfl.sync.bfly.b32 %o, %ss,  1, 31, 0xffffffff; add.rn.f32 %ss, %ss, %o;
    mul.rn.f32 %ss, %ss, 0f3C000000; add.rn.f32 %ss, %ss, %eps; rsqrt.approx.f32 %scale, %ss;
    mul.rn.f32 %v0, %v0, %scale; mul.rn.f32 %v1, %v1, %scale; mul.rn.f32 %v2, %v2, %scale; mul.rn.f32 %v3, %v3, %scale;
    cvt.rn.bf16x2.f32 %hb0, %v1, %v0; cvt.rn.bf16x2.f32 %hb1, %v3, %v2;
    cvt.u64.u32 %slot_off, %sid; mul.lo.u64 %slot_off, %slot_off, %kv_stride;
    mul.lo.u32 %u0, %pos, %nkv; add.u32 %u0, %u0, %h; shl.b32 %u0, %u0, 7; add.u32 %u0, %u0, %u1;
    mul.wide.u32 %off, %u0, 2; add.u64 %addr, %pvc, %slot_off; add.u64 %addr, %addr, %off; st.global.v2.b32 [%addr], {%hb0, %hb1}; ret;
L_QV3_R:
    // 4 R-heads per warp (8 lanes x v2.f32 = 16 floats/head; 3-step shfl stays in aligned 8-lane groups)
    sub.u32 %u0, %wid, %t2; shl.b32 %u0, %u0, 2; shr.u32 %u1, %lane, 3; add.u32 %h, %u0, %u1;
    setp.ge.u32 %p0, %h, %nq; @%p0 bra L_QV3_X;
    ld.param.u64 %pri, [p_r_in]; ld.param.u64 %prs, [p_r_scale]; ld.param.u64 %pro, [p_r_out]; ld.param.f32 %relt, [p_rel_thresh];
    and.b32 %u1, %lane, 7; shl.b32 %u1, %u1, 1;
    mul.lo.u32 %u0, %m, %nq; add.u32 %u0, %u0, %h; shl.b32 %u0, %u0, 4; add.u32 %u0, %u0, %u1;
    mul.wide.u32 %off, %u0, 4; add.u64 %addr, %pri, %off; ld.global.nc.v2.f32 {%v0, %v1}, [%addr];
    shl.b32 %u0, %h, 4; add.u32 %u0, %u0, %u1; mul.wide.u32 %slot_off, %u0, 2; add.u64 %addr, %prs, %slot_off;
    ld.global.nc.u32 %u0, [%addr]; shl.b32 %bf, %u0, 16; mov.b32 %s0, %bf; and.b32 %bf, %u0, 0xFFFF0000; mov.b32 %s1, %bf;
    mul.rn.f32 %v0, %v0, %s0; mul.rn.f32 %v1, %v1, %s1;
    mul.rn.f32 %ss, %v0, %v0; fma.rn.f32 %ss, %v1, %v1, %ss;
    shfl.sync.bfly.b32 %o, %ss, 4, 31, 0xffffffff; add.rn.f32 %ss, %ss, %o;
    shfl.sync.bfly.b32 %o, %ss, 2, 31, 0xffffffff; add.rn.f32 %ss, %ss, %o;
    shfl.sync.bfly.b32 %o, %ss, 1, 31, 0xffffffff; add.rn.f32 %ss, %ss, %o;
    sqrt.rn.f32 %norm, %ss; add.rn.f32 %norm, %norm, 0f358637BD; div.rn.f32 %scale, %relt, %norm; min.f32 %scale, %scale, 1.0;
    mul.rn.f32 %scale, %scale, %tau; mul.rn.f32 %v0, %v0, %scale; mul.rn.f32 %v1, %v1, %scale;
    add.u64 %addr, %pro, %off; st.global.v2.f32 [%addr], {%v0, %v1};
L_QV3_X: ret;
}

// 13. q_blocks_rmsnorm_v4_3: 3-stream Grid=(M, 3, 1) plain RMSNorm (in-place safe, 0-ULP BI)
.visible .entry q_blocks_rmsnorm_v4_3(
    .param .u64 p_x0, .param .u64 p_w0, .param .u64 p_o0,
    .param .u64 p_x1, .param .u64 p_w1, .param .u64 p_o1,
    .param .u64 p_x2, .param .u64 p_w2, .param .u64 p_o2,
    .param .u32 p_H, .param .f32 p_eps
)
.maxntid 256, 1, 1
{
    .shared .align 16 .f32 s_warp[8];
    .reg .pred %p0, %p1;
    .reg .u32 %tx, %m, %z, %H, %Hv, %warp, %lane, %iv, %u0, %u1, %bf;
    .reg .u64 %px, %pw, %po, %row4, %off, %addr;
    .reg .f32 %eps, %ss, %o, %inv, %hf, %v0, %v1, %v2, %v3, %w0, %w1, %w2, %w3, %t0, %t1;
    mov.u32 %z, %ctaid.y;
    setp.eq.u32 %p0, %z, 0; setp.eq.u32 %p1, %z, 1;
    @%p0 ld.param.u64 %px, [p_x0]; @%p0 ld.param.u64 %pw, [p_w0]; @%p0 ld.param.u64 %po, [p_o0];
    @%p1 ld.param.u64 %px, [p_x1]; @%p1 ld.param.u64 %pw, [p_w1]; @%p1 ld.param.u64 %po, [p_o1];
    or.pred %p0, %p0, %p1;
    @!%p0 ld.param.u64 %px, [p_x2]; @!%p0 ld.param.u64 %pw, [p_w2]; @!%p0 ld.param.u64 %po, [p_o2];
    ld.param.u32 %H, [p_H]; ld.param.f32 %eps, [p_eps];
    mov.u32 %tx, %tid.x; mov.u32 %m, %ctaid.x; shr.u32 %warp, %tx, 5; and.b32 %lane, %tx, 31; shr.u32 %Hv, %H, 2;
    mul.wide.u32 %row4, %m, %H; shl.b64 %row4, %row4, 2; add.u64 %px, %px, %row4; add.u64 %po, %po, %row4;
    mov.f32 %ss, 0.0; mov.u32 %iv, %tx;
L_RN3_S:
    setp.ge.u32 %p0, %iv, %Hv; @%p0 bra L_RN3_R;
    mul.wide.u32 %off, %iv, 16; add.u64 %addr, %px, %off; ld.global.nc.v4.f32 {%v0, %v1, %v2, %v3}, [%addr];
    fma.rn.f32 %ss, %v0, %v0, %ss; fma.rn.f32 %ss, %v1, %v1, %ss; fma.rn.f32 %ss, %v2, %v2, %ss; fma.rn.f32 %ss, %v3, %v3, %ss;
    add.u32 %iv, %iv, 256; bra L_RN3_S;
L_RN3_R:
    shfl.sync.bfly.b32 %o, %ss, 16, 31, 0xffffffff; add.rn.f32 %ss, %ss, %o;
    shfl.sync.bfly.b32 %o, %ss,  8, 31, 0xffffffff; add.rn.f32 %ss, %ss, %o;
    shfl.sync.bfly.b32 %o, %ss,  4, 31, 0xffffffff; add.rn.f32 %ss, %ss, %o;
    shfl.sync.bfly.b32 %o, %ss,  2, 31, 0xffffffff; add.rn.f32 %ss, %ss, %o;
    shfl.sync.bfly.b32 %o, %ss,  1, 31, 0xffffffff; add.rn.f32 %ss, %ss, %o;
    setp.eq.u32 %p0, %lane, 0; mov.u64 %addr, s_warp; cvt.u64.u32 %off, %warp; shl.b64 %off, %off, 2; add.u64 %addr, %addr, %off;
    @%p0 st.shared.f32 [%addr], %ss; bar.sync 0;
    ld.shared.v4.f32 {%v0, %v1, %v2, %v3}, [s_warp + 0]; ld.shared.v4.f32 {%w0, %w1, %w2, %w3}, [s_warp + 16];
    add.rn.f32 %ss, %v0, %v1; add.rn.f32 %t0, %v2, %v3; add.rn.f32 %ss, %ss, %t0;
    add.rn.f32 %t0, %w0, %w1; add.rn.f32 %t1, %w2, %w3; add.rn.f32 %t0, %t0, %t1; add.rn.f32 %ss, %ss, %t0;
    cvt.rn.f32.u32 %hf, %H; div.rn.f32 %ss, %ss, %hf; add.rn.f32 %ss, %ss, %eps; rsqrt.approx.f32 %inv, %ss;
    mov.u32 %iv, %tx;
L_RN3_O:
    setp.ge.u32 %p0, %iv, %Hv; @%p0 bra L_RN3_X;
    mul.wide.u32 %off, %iv, 16; add.u64 %addr, %px, %off; ld.global.nc.v4.f32 {%v0, %v1, %v2, %v3}, [%addr];
    mul.wide.u32 %off, %iv, 8; add.u64 %addr, %pw, %off; ld.global.nc.v2.u32 {%u0, %u1}, [%addr];
    shl.b32 %bf, %u0, 16; mov.b32 %w0, %bf; and.b32 %bf, %u0, 0xFFFF0000; mov.b32 %w1, %bf;
    shl.b32 %bf, %u1, 16; mov.b32 %w2, %bf; and.b32 %bf, %u1, 0xFFFF0000; mov.b32 %w3, %bf;
    mul.rn.f32 %v0, %v0, %inv; mul.rn.f32 %v0, %v0, %w0; mul.rn.f32 %v1, %v1, %inv; mul.rn.f32 %v1, %v1, %w1;
    mul.rn.f32 %v2, %v2, %inv; mul.rn.f32 %v2, %v2, %w2; mul.rn.f32 %v3, %v3, %inv; mul.rn.f32 %v3, %v3, %w3;
    mul.wide.u32 %off, %iv, 16; add.u64 %addr, %po, %off; st.global.v4.f32 [%addr], {%v0, %v1, %v2, %v3};
    add.u32 %iv, %iv, 256; bra L_RN3_O;
L_RN3_X: ret;
}

// 14. q_blocks_i2_msg_gate_prep_bf16_3: 3-controller Grid=(M, 2, 3) message-gate prep (0-ULP BI)
.visible .entry q_blocks_i2_msg_gate_prep_bf16_3(
    .param .u64 p_x0, .param .u64 p_msg0, .param .u64 p_cat0,
    .param .u64 p_x1, .param .u64 p_msg1, .param .u64 p_cat1,
    .param .u64 p_x2, .param .u64 p_msg2, .param .u64 p_cat2,
    .param .u32 p_H, .param .f32 p_eps
)
.maxntid 256, 1, 1
{
    .shared .align 16 .f32 s_warp[8];
    .reg .pred %p0, %p1;
    .reg .u32 %tx, %m, %wh, %z, %H, %Hv, %warp, %lane, %iv;
    .reg .b32 %hb0, %hb1;
    .reg .u64 %px, %pmsg, %psrc, %pcat, %off, %addr;
    .reg .f32 %eps, %ss, %o, %inv, %hf, %v0, %v1, %v2, %v3, %w0, %w1, %w2, %w3, %t0, %t1;
    mov.u32 %z, %ctaid.z; setp.eq.u32 %p0, %z, 0; setp.eq.u32 %p1, %z, 1;
    @%p0 ld.param.u64 %px, [p_x0]; @%p0 ld.param.u64 %pmsg, [p_msg0]; @%p0 ld.param.u64 %pcat, [p_cat0];
    @%p1 ld.param.u64 %px, [p_x1]; @%p1 ld.param.u64 %pmsg, [p_msg1]; @%p1 ld.param.u64 %pcat, [p_cat1];
    or.pred %p0, %p0, %p1;
    @!%p0 ld.param.u64 %px, [p_x2]; @!%p0 ld.param.u64 %pmsg, [p_msg2]; @!%p0 ld.param.u64 %pcat, [p_cat2];
    mov.u32 %wh, %ctaid.y; setp.eq.u32 %p0, %wh, 0; selp.u64 %psrc, %px, %pmsg, %p0;
    ld.param.u32 %H, [p_H]; ld.param.f32 %eps, [p_eps];
    mov.u32 %tx, %tid.x; mov.u32 %m, %ctaid.x; shr.u32 %warp, %tx, 5; and.b32 %lane, %tx, 31; shr.u32 %Hv, %H, 2;
    mul.wide.u32 %off, %m, %H; shl.b64 %off, %off, 2; add.u64 %psrc, %psrc, %off;
    shl.b32 %iv, %m, 1; add.u32 %iv, %iv, %wh; mul.wide.u32 %off, %iv, %H; shl.b64 %off, %off, 1; add.u64 %pcat, %pcat, %off;
    mov.f32 %ss, 0.0; mov.u32 %iv, %tx;
L_MP3_S:
    setp.ge.u32 %p0, %iv, %Hv; @%p0 bra L_MP3_R;
    mul.wide.u32 %off, %iv, 16; add.u64 %addr, %psrc, %off; ld.global.nc.v4.f32 {%v0, %v1, %v2, %v3}, [%addr];
    fma.rn.f32 %ss, %v0, %v0, %ss; fma.rn.f32 %ss, %v1, %v1, %ss; fma.rn.f32 %ss, %v2, %v2, %ss; fma.rn.f32 %ss, %v3, %v3, %ss;
    add.u32 %iv, %iv, 256; bra L_MP3_S;
L_MP3_R:
    shfl.sync.bfly.b32 %o, %ss, 16, 31, 0xffffffff; add.rn.f32 %ss, %ss, %o;
    shfl.sync.bfly.b32 %o, %ss,  8, 31, 0xffffffff; add.rn.f32 %ss, %ss, %o;
    shfl.sync.bfly.b32 %o, %ss,  4, 31, 0xffffffff; add.rn.f32 %ss, %ss, %o;
    shfl.sync.bfly.b32 %o, %ss,  2, 31, 0xffffffff; add.rn.f32 %ss, %ss, %o;
    shfl.sync.bfly.b32 %o, %ss,  1, 31, 0xffffffff; add.rn.f32 %ss, %ss, %o;
    setp.eq.u32 %p0, %lane, 0; mov.u64 %addr, s_warp; cvt.u64.u32 %off, %warp; shl.b64 %off, %off, 2; add.u64 %addr, %addr, %off;
    @%p0 st.shared.f32 [%addr], %ss; bar.sync 0;
    ld.shared.v4.f32 {%v0, %v1, %v2, %v3}, [s_warp + 0]; ld.shared.v4.f32 {%w0, %w1, %w2, %w3}, [s_warp + 16];
    add.rn.f32 %ss, %v0, %v1; add.rn.f32 %t0, %v2, %v3; add.rn.f32 %ss, %ss, %t0;
    add.rn.f32 %t0, %w0, %w1; add.rn.f32 %t1, %w2, %w3; add.rn.f32 %t0, %t0, %t1; add.rn.f32 %ss, %ss, %t0;
    cvt.rn.f32.u32 %hf, %H; div.rn.f32 %ss, %ss, %hf; add.rn.f32 %ss, %ss, %eps; rsqrt.approx.f32 %inv, %ss;
    mov.u32 %iv, %tx;
L_MP3_O:
    setp.ge.u32 %p0, %iv, %Hv; @%p0 bra L_MP3_X;
    mul.wide.u32 %off, %iv, 16; add.u64 %addr, %psrc, %off; ld.global.nc.v4.f32 {%v0, %v1, %v2, %v3}, [%addr];
    mul.rn.f32 %v0, %v0, %inv; mul.rn.f32 %v1, %v1, %inv; mul.rn.f32 %v2, %v2, %inv; mul.rn.f32 %v3, %v3, %inv;
    cvt.rn.bf16x2.f32 %hb0, %v1, %v0; cvt.rn.bf16x2.f32 %hb1, %v3, %v2;
    mul.wide.u32 %off, %iv, 8; add.u64 %addr, %pcat, %off; st.global.v2.b32 [%addr], {%hb0, %hb1};
    add.u32 %iv, %iv, 256; bra L_MP3_O;
L_MP3_X: ret;
}

// 15. q_blocks_bf16_smalln_dec_3: 3-controller BF16-X decode m16n8k16 Split-K (Grid.z = sk*3, 0-ULP BI)
.visible .entry q_blocks_bf16_smalln_dec_3(
    .param .u64 p_x0, .param .u64 p_w0, .param .u64 p_o0,
    .param .u64 p_x1, .param .u64 p_w1, .param .u64 p_o1,
    .param .u64 p_x2, .param .u64 p_w2, .param .u64 p_o2,
    .param .u32 p_M, .param .u32 p_N, .param .u32 p_K, .param .u32 p_sk
)
.maxntid 256, 1, 1
{
    .shared .align 16 .f32 s_red[1024];
    .reg .pred %p0, %p1, %p_m0, %p_m1, %pnw, %pc0, %pc1, %pw0;
    .reg .u32 %tx, %warp, %lane, %grp, %tig, %n0, %m0, %r_M, %r_N, %r_K, %r_k, %r_kend, %r_sk, %r_skid, %r_mid, %r_kps, %r_m0, %r_m1, %r_nw, %r_c0, %r_c1, %t;
    .reg .b32 %a0, %a1, %a2, %a3, %b0, %b1;
    .reg .u64 %rd_x, %rd_w, %rd_o, %rd_x0, %rd_x1, %rd_w0, %rd_sr, %rd4, %rd5;
    .reg .f32 %fa0, %fa1, %fa2, %fa3, %fb0, %fb1, %fb2, %fb3, %fc0, %fc1, %fc2, %fc3, %fd0, %fd1, %fd2, %fd3;
    ld.param.u32 %r_M,[p_M]; ld.param.u32 %r_N,[p_N]; ld.param.u32 %r_K,[p_K]; ld.param.u32 %r_sk,[p_sk];
    mov.u32 %t, %ctaid.z; rem.u32 %r_skid, %t, %r_sk; div.u32 %r_mid, %t, %r_sk;
    setp.eq.u32 %p0, %r_mid, 0; setp.eq.u32 %p1, %r_mid, 1;
    @%p0 ld.param.u64 %rd_x,[p_x0]; @%p0 ld.param.u64 %rd_w,[p_w0]; @%p0 ld.param.u64 %rd_o,[p_o0];
    @%p1 ld.param.u64 %rd_x,[p_x1]; @%p1 ld.param.u64 %rd_w,[p_w1]; @%p1 ld.param.u64 %rd_o,[p_o1];
    or.pred %p0, %p0, %p1;
    @!%p0 ld.param.u64 %rd_x,[p_x2]; @!%p0 ld.param.u64 %rd_w,[p_w2]; @!%p0 ld.param.u64 %rd_o,[p_o2];
    mul.lo.u32 %t, %r_M, %r_N; mul.wide.u32 %rd4, %r_skid, %t; shl.b64 %rd4, %rd4, 2; add.u64 %rd_o, %rd_o, %rd4;
    mov.u32 %tx, %tid.x; shr.u32 %warp, %tx, 5; and.b32 %lane, %tx, 31; shr.u32 %grp, %lane, 2; and.b32 %tig, %lane, 3;
    mov.u32 %n0, %ctaid.x; shl.b32 %n0, %n0, 3; mov.u32 %m0, %ctaid.y; shl.b32 %m0, %m0, 4;
    add.u32 %r_m0, %m0, %grp; add.u32 %r_m1, %r_m0, 8; setp.lt.u32 %p_m0, %r_m0, %r_M; setp.lt.u32 %p_m1, %r_m1, %r_M;
    add.u32 %r_nw, %n0, %grp; setp.lt.u32 %pnw, %r_nw, %r_N;
    shl.b32 %t, %tig, 1; add.u32 %r_c0, %n0, %t; add.u32 %r_c1, %r_c0, 1; setp.lt.u32 %pc0, %r_c0, %r_N; setp.lt.u32 %pc1, %r_c1, %r_N;
    div.u32 %r_kps, %r_K, %r_sk; mul.lo.u32 %t, %r_skid, %r_kps; add.u32 %r_kend, %t, %r_kps;
    shl.b32 %r_k, %warp, 4; add.u32 %r_k, %r_k, %t; add.u32 %t, %r_k, %tig; add.u32 %t, %t, %tig;
    mul.wide.u32 %rd4, %r_nw, %r_K; cvt.u64.u32 %rd5, %t; add.u64 %rd4, %rd4, %rd5; shl.b64 %rd4, %rd4, 1; add.u64 %rd_w0, %rd_w, %rd4;
    mul.wide.u32 %rd_x0, %r_m0, %r_K; add.u64 %rd_x0, %rd_x0, %rd5; shl.b64 %rd_x0, %rd_x0, 1; add.u64 %rd_x0, %rd_x, %rd_x0;
    mul.wide.u32 %rd_x1, %r_m1, %r_K; add.u64 %rd_x1, %rd_x1, %rd5; shl.b64 %rd_x1, %rd_x1, 1; add.u64 %rd_x1, %rd_x, %rd_x1;
    mov.f32 %fa0, 0.0; mov.f32 %fa1, 0.0; mov.f32 %fa2, 0.0; mov.f32 %fa3, 0.0;
L_SD3_LP:
    setp.ge.u32 %p0, %r_k, %r_kend; @%p0 bra L_SD3_RED;
    mov.b32 %b0, 0; mov.b32 %b1, 0; @%pnw ld.global.nc.b32 %b0, [%rd_w0 + 0]; @%pnw ld.global.nc.b32 %b1, [%rd_w0 + 16];
    mov.b32 %a0, 0; mov.b32 %a2, 0; @%p_m0 ld.global.nc.b32 %a0, [%rd_x0 + 0]; @%p_m0 ld.global.nc.b32 %a2, [%rd_x0 + 16];
    mov.b32 %a1, 0; mov.b32 %a3, 0; @%p_m1 ld.global.nc.b32 %a1, [%rd_x1 + 0]; @%p_m1 ld.global.nc.b32 %a3, [%rd_x1 + 16];
    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%fa0,%fa1,%fa2,%fa3}, {%a0,%a1,%a2,%a3}, {%b0,%b1}, {%fa0,%fa1,%fa2,%fa3};
    add.u64 %rd_w0, %rd_w0, 256; add.u64 %rd_x0, %rd_x0, 256; add.u64 %rd_x1, %rd_x1, 256; add.u32 %r_k, %r_k, 128; bra L_SD3_LP;
L_SD3_RED:
    mov.u64 %rd_sr, s_red; shl.b32 %t, %tx, 4; cvt.u64.u32 %rd4, %t; add.u64 %rd4, %rd_sr, %rd4; st.shared.v4.f32 [%rd4], {%fa0,%fa1,%fa2,%fa3};
    bar.sync 0; setp.eq.u32 %pw0, %warp, 0; @!%pw0 bra L_SD3_X;
    shl.b32 %t, %lane, 4; cvt.u64.u32 %rd4, %t; add.u64 %rd4, %rd_sr, %rd4;
    ld.shared.v4.f32 {%fb0,%fb1,%fb2,%fb3}, [%rd4 + 512]; add.rn.f32 %fa0,%fa0,%fb0; add.rn.f32 %fa1,%fa1,%fb1; add.rn.f32 %fa2,%fa2,%fb2; add.rn.f32 %fa3,%fa3,%fb3;
    ld.shared.v4.f32 {%fb0,%fb1,%fb2,%fb3}, [%rd4 + 1024]; ld.shared.v4.f32 {%fc0,%fc1,%fc2,%fc3}, [%rd4 + 1536];
    add.rn.f32 %fb0,%fb0,%fc0; add.rn.f32 %fb1,%fb1,%fc1; add.rn.f32 %fb2,%fb2,%fc2; add.rn.f32 %fb3,%fb3,%fc3;
    add.rn.f32 %fa0,%fa0,%fb0; add.rn.f32 %fa1,%fa1,%fb1; add.rn.f32 %fa2,%fa2,%fb2; add.rn.f32 %fa3,%fa3,%fb3;
    ld.shared.v4.f32 {%fb0,%fb1,%fb2,%fb3}, [%rd4 + 2048]; ld.shared.v4.f32 {%fc0,%fc1,%fc2,%fc3}, [%rd4 + 2560];
    add.rn.f32 %fb0,%fb0,%fc0; add.rn.f32 %fb1,%fb1,%fc1; add.rn.f32 %fb2,%fb2,%fc2; add.rn.f32 %fb3,%fb3,%fc3;
    ld.shared.v4.f32 {%fc0,%fc1,%fc2,%fc3}, [%rd4 + 3072]; ld.shared.v4.f32 {%fd0,%fd1,%fd2,%fd3}, [%rd4 + 3584];
    add.rn.f32 %fc0,%fc0,%fd0; add.rn.f32 %fc1,%fc1,%fd1; add.rn.f32 %fc2,%fc2,%fd2; add.rn.f32 %fc3,%fc3,%fd3;
    add.rn.f32 %fb0,%fb0,%fc0; add.rn.f32 %fb1,%fb1,%fc1; add.rn.f32 %fb2,%fb2,%fc2; add.rn.f32 %fb3,%fb3,%fc3;
    add.rn.f32 %fa0,%fa0,%fb0; add.rn.f32 %fa1,%fa1,%fb1; add.rn.f32 %fa2,%fa2,%fb2; add.rn.f32 %fa3,%fa3,%fb3;
    @!%p_m0 bra L_SD3_ST1;
    mul.wide.u32 %rd4, %r_m0, %r_N; cvt.u64.u32 %rd5, %r_c0; add.u64 %rd4, %rd4, %rd5; shl.b64 %rd4, %rd4, 2; add.u64 %rd4, %rd_o, %rd4;
    @%pc0 st.global.f32 [%rd4 + 0], %fa0; @%pc1 st.global.f32 [%rd4 + 4], %fa1;
L_SD3_ST1:
    @!%p_m1 bra L_SD3_X;
    mul.wide.u32 %rd4, %r_m1, %r_N; cvt.u64.u32 %rd5, %r_c0; add.u64 %rd4, %rd4, %rd5; shl.b64 %rd4, %rd4, 2; add.u64 %rd4, %rd_o, %rd4;
    @%pc0 st.global.f32 [%rd4 + 0], %fa2; @%pc1 st.global.f32 [%rd4 + 4], %fa3;
L_SD3_X: ret;
}

// 16. q_blocks_wgmma_sk_reduce_3_f32: 3-stream Split-K reduction (Grid.z=3, 0-ULP BI)
.visible .entry q_blocks_wgmma_sk_reduce_3_f32(
    .param .u64 p_s0, .param .u64 p_d0, .param .u64 p_s1, .param .u64 p_d1,
    .param .u64 p_s2, .param .u64 p_d2, .param .u32 p_mn, .param .u32 p_sk
)
.maxntid 256, 1, 1
{
    .reg .pred %p0, %p1;
    .reg .u32 %idx, %mn, %sk, %s, %z, %tx;
    .reg .u64 %ps, %pd, %str, %off;
    .reg .f32 %acc, %v;
    ld.param.u32 %mn,[p_mn]; ld.param.u32 %sk,[p_sk];
    mov.u32 %idx,%ctaid.x; shl.b32 %idx,%idx,8; mov.u32 %tx,%tid.x; add.u32 %idx,%idx,%tx;
    setp.ge.u32 %p0,%idx,%mn; @%p0 bra L_SR3_X;
    mov.u32 %z,%ctaid.z; setp.eq.u32 %p0,%z,0; setp.eq.u32 %p1,%z,1;
    @%p0 ld.param.u64 %ps,[p_s0]; @%p0 ld.param.u64 %pd,[p_d0];
    @%p1 ld.param.u64 %ps,[p_s1]; @%p1 ld.param.u64 %pd,[p_d1];
    or.pred %p0,%p0,%p1; @!%p0 ld.param.u64 %ps,[p_s2]; @!%p0 ld.param.u64 %pd,[p_d2];
    cvt.u64.u32 %off,%idx; shl.b64 %off,%off,2; add.u64 %ps,%ps,%off; add.u64 %pd,%pd,%off;
    cvt.u64.u32 %str,%mn; shl.b64 %str,%str,2; mov.f32 %acc,0.0; mov.u32 %s,0;
L_SR3_LP:
    setp.ge.u32 %p0,%s,%sk; @%p0 bra L_SR3_ST;
    ld.global.nc.f32 %v,[%ps]; add.rn.f32 %acc,%acc,%v; add.u64 %ps,%ps,%str; add.u32 %s,%s,1; bra L_SR3_LP;
L_SR3_ST: st.global.f32 [%pd],%acc;
L_SR3_X: ret;
}

// 17. q_blocks_bf16_k64_dual_msg_apply_wgmma_3: 3-controller Grid.z=3 K=64 dual WGMMA + apply (0-ULP BI)
.visible .entry q_blocks_bf16_k64_dual_msg_apply_wgmma_3(
    .param .u64 p_g0, .param .u64 p_wf0, .param .u64 p_wg0, .param .u64 p_x0, .param .u64 p_m0, .param .u64 p_o0,
    .param .u64 p_g1, .param .u64 p_wf1, .param .u64 p_wg1, .param .u64 p_x1, .param .u64 p_m1, .param .u64 p_o1,
    .param .u64 p_g2, .param .u64 p_wf2, .param .u64 p_wg2, .param .u64 p_x2, .param .u64 p_m2, .param .u64 p_o2,
    .param .u32 p_M, .param .u32 p_N
)
.maxntid 128, 1, 1
{
    .shared .align 1024 .b8 s_x[8192];
    .shared .align 1024 .b8 s_w0[8192];
    .shared .align 1024 .b8 s_w1[8192];
    .reg .pred %p<6>;
    .reg .u32 %r<29>;
    .reg .u64 %rd<22>, %rd_da, %rd_db0, %rd_db1, %rd_ta, %rd_tb;
    .reg .u64 %rd_x0, %rd_x1, %rd_m0, %rd_m1, %rd_o0, %rd_o1;
    .reg .f32 %fa<32>, %fb<32>, %f<8>, %fx0, %fx1, %fm0, %fm1, %ft0, %fg0;
    .reg .b32 %hb<4>;
    mov.u32 %r28, %ctaid.z; setp.eq.u32 %p0, %r28, 0; setp.eq.u32 %p1, %r28, 1;
    @%p0 ld.param.u64 %rd0,[p_g0]; @%p0 ld.param.u64 %rd1,[p_wf0]; @%p0 ld.param.u64 %rd3,[p_wg0];
    @%p1 ld.param.u64 %rd0,[p_g1]; @%p1 ld.param.u64 %rd1,[p_wf1]; @%p1 ld.param.u64 %rd3,[p_wg1];
    or.pred %p2, %p0, %p1;
    @!%p2 ld.param.u64 %rd0,[p_g2]; @!%p2 ld.param.u64 %rd1,[p_wf2]; @!%p2 ld.param.u64 %rd3,[p_wg2];
    ld.param.u32 %r10, [p_M]; ld.param.u32 %r11, [p_N];
    mov.u32 %r0, %tid.x; shr.u32 %r1, %r0, 5; and.b32 %r2, %r0, 31; shr.u32 %r3, %r2, 2; and.b32 %r4, %r2, 3;
    mov.u32 %r5, %ctaid.x; shl.b32 %r5, %r5, 6; mov.u32 %r6, %ctaid.y; shl.b32 %r6, %r6, 6;
    sub.u32 %r12, %r10, %r6; min.u32 %r12, %r12, 64; sub.u32 %r13, %r10, 1;
    and.b32 %r16, %r0, 7; shr.u32 %r17, %r0, 3; and.b32 %r18, %r17, 7; xor.b32 %r18, %r16, %r18;
    shl.b32 %r19, %r17, 7; shl.b32 %r18, %r18, 4; add.u32 %r19, %r19, %r18; cvt.u64.u32 %rd5, %r19;
    mov.u64 %rd6, s_w0; add.u64 %rd7, %rd6, %rd5; mov.u64 %rd8, s_w1; add.u64 %rd9, %rd8, %rd5;
    shl.b32 %r20, %r16, 4; cvt.u64.u32 %rd10, %r20;
    add.u32 %r21, %r5, %r17; shl.b32 %r21, %r21, 7; cvt.u64.u32 %rd11, %r21; add.u64 %rd11, %rd11, %rd10;
    add.u64 %rd12, %rd1, %rd11; add.u64 %rd13, %rd3, %rd11;
    cp.async.cg.shared.global [%rd7 + 0], [%rd12 + 0], 16; cp.async.cg.shared.global [%rd9 + 0], [%rd13 + 0], 16;
    cp.async.cg.shared.global [%rd7 + 2048], [%rd12 + 2048], 16; cp.async.cg.shared.global [%rd9 + 2048], [%rd13 + 2048], 16;
    cp.async.cg.shared.global [%rd7 + 4096], [%rd12 + 4096], 16; cp.async.cg.shared.global [%rd9 + 4096], [%rd13 + 4096], 16;
    cp.async.cg.shared.global [%rd7 + 6144], [%rd12 + 6144], 16; cp.async.cg.shared.global [%rd9 + 6144], [%rd13 + 6144], 16;
    cp.async.commit_group;
    mov.u64 %rd14, s_x; add.u64 %rd15, %rd14, %rd5; shl.b32 %r20, %r16, 5; cvt.u64.u32 %rd10, %r20;
    add.u32 %r21, %r6, %r17; add.u32 %r21, %r21, 0; min.u32 %r21, %r21, %r13;
    shl.b32 %r21, %r21, 8; cvt.u64.u32 %rd11, %r21; add.u64 %rd11, %rd11, %rd10; add.u64 %rd11, %rd0, %rd11;
    ld.global.nc.v4.f32 {%f0,%f1,%f2,%f3}, [%rd11 + 0]; ld.global.nc.v4.f32 {%f4,%f5,%f6,%f7}, [%rd11 + 16];
    cvt.rn.bf16x2.f32 %hb0, %f1, %f0; cvt.rn.bf16x2.f32 %hb1, %f3, %f2; cvt.rn.bf16x2.f32 %hb2, %f5, %f4; cvt.rn.bf16x2.f32 %hb3, %f7, %f6;
    st.shared.v4.b32 [%rd15 + 0], {%hb0, %hb1, %hb2, %hb3};
    add.u32 %r21, %r6, %r17; add.u32 %r21, %r21, 16; min.u32 %r21, %r21, %r13;
    shl.b32 %r21, %r21, 8; cvt.u64.u32 %rd11, %r21; add.u64 %rd11, %rd11, %rd10; add.u64 %rd11, %rd0, %rd11;
    ld.global.nc.v4.f32 {%f0,%f1,%f2,%f3}, [%rd11 + 0]; ld.global.nc.v4.f32 {%f4,%f5,%f6,%f7}, [%rd11 + 16];
    cvt.rn.bf16x2.f32 %hb0, %f1, %f0; cvt.rn.bf16x2.f32 %hb1, %f3, %f2; cvt.rn.bf16x2.f32 %hb2, %f5, %f4; cvt.rn.bf16x2.f32 %hb3, %f7, %f6;
    st.shared.v4.b32 [%rd15 + 2048], {%hb0, %hb1, %hb2, %hb3};
    add.u32 %r21, %r6, %r17; add.u32 %r21, %r21, 32; min.u32 %r21, %r21, %r13;
    shl.b32 %r21, %r21, 8; cvt.u64.u32 %rd11, %r21; add.u64 %rd11, %rd11, %rd10; add.u64 %rd11, %rd0, %rd11;
    ld.global.nc.v4.f32 {%f0,%f1,%f2,%f3}, [%rd11 + 0]; ld.global.nc.v4.f32 {%f4,%f5,%f6,%f7}, [%rd11 + 16];
    cvt.rn.bf16x2.f32 %hb0, %f1, %f0; cvt.rn.bf16x2.f32 %hb1, %f3, %f2; cvt.rn.bf16x2.f32 %hb2, %f5, %f4; cvt.rn.bf16x2.f32 %hb3, %f7, %f6;
    st.shared.v4.b32 [%rd15 + 4096], {%hb0, %hb1, %hb2, %hb3};
    add.u32 %r21, %r6, %r17; add.u32 %r21, %r21, 48; min.u32 %r21, %r21, %r13;
    shl.b32 %r21, %r21, 8; cvt.u64.u32 %rd11, %r21; add.u64 %rd11, %rd11, %rd10; add.u64 %rd11, %rd0, %rd11;
    ld.global.nc.v4.f32 {%f0,%f1,%f2,%f3}, [%rd11 + 0]; ld.global.nc.v4.f32 {%f4,%f5,%f6,%f7}, [%rd11 + 16];
    cvt.rn.bf16x2.f32 %hb0, %f1, %f0; cvt.rn.bf16x2.f32 %hb1, %f3, %f2; cvt.rn.bf16x2.f32 %hb2, %f5, %f4; cvt.rn.bf16x2.f32 %hb3, %f7, %f6;
    st.shared.v4.b32 [%rd15 + 6144], {%hb0, %hb1, %hb2, %hb3};
    cp.async.wait_group 0; bar.sync 0; fence.proxy.async.shared::cta;
    and.b64 %rd_da,  %rd14, 0x3FFFF; shr.b64 %rd_da,  %rd_da,  4; or.b64 %rd_da,  %rd_da,  0x4000004000010000;
    and.b64 %rd_db0, %rd6,  0x3FFFF; shr.b64 %rd_db0, %rd_db0, 4; or.b64 %rd_db0, %rd_db0, 0x4000004000010000;
    and.b64 %rd_db1, %rd8,  0x3FFFF; shr.b64 %rd_db1, %rd_db1, 4; or.b64 %rd_db1, %rd_db1, 0x4000004000010000;
    wgmma.fence.sync.aligned;
    wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%fa0,%fa1,%fa2,%fa3,%fa4,%fa5,%fa6,%fa7,%fa8,%fa9,%fa10,%fa11,%fa12,%fa13,%fa14,%fa15,%fa16,%fa17,%fa18,%fa19,%fa20,%fa21,%fa22,%fa23,%fa24,%fa25,%fa26,%fa27,%fa28,%fa29,%fa30,%fa31}, %rd_da, %rd_db0, 0, 1, 1, 0, 0;
    add.u64 %rd_ta, %rd_da, 2; add.u64 %rd_tb, %rd_db0, 2;
    wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%fa0,%fa1,%fa2,%fa3,%fa4,%fa5,%fa6,%fa7,%fa8,%fa9,%fa10,%fa11,%fa12,%fa13,%fa14,%fa15,%fa16,%fa17,%fa18,%fa19,%fa20,%fa21,%fa22,%fa23,%fa24,%fa25,%fa26,%fa27,%fa28,%fa29,%fa30,%fa31}, %rd_ta, %rd_tb, 1, 1, 1, 0, 0;
    add.u64 %rd_ta, %rd_da, 4; add.u64 %rd_tb, %rd_db0, 4;
    wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%fa0,%fa1,%fa2,%fa3,%fa4,%fa5,%fa6,%fa7,%fa8,%fa9,%fa10,%fa11,%fa12,%fa13,%fa14,%fa15,%fa16,%fa17,%fa18,%fa19,%fa20,%fa21,%fa22,%fa23,%fa24,%fa25,%fa26,%fa27,%fa28,%fa29,%fa30,%fa31}, %rd_ta, %rd_tb, 1, 1, 1, 0, 0;
    add.u64 %rd_ta, %rd_da, 6; add.u64 %rd_tb, %rd_db0, 6;
    wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%fa0,%fa1,%fa2,%fa3,%fa4,%fa5,%fa6,%fa7,%fa8,%fa9,%fa10,%fa11,%fa12,%fa13,%fa14,%fa15,%fa16,%fa17,%fa18,%fa19,%fa20,%fa21,%fa22,%fa23,%fa24,%fa25,%fa26,%fa27,%fa28,%fa29,%fa30,%fa31}, %rd_ta, %rd_tb, 1, 1, 1, 0, 0;
    wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%fb0,%fb1,%fb2,%fb3,%fb4,%fb5,%fb6,%fb7,%fb8,%fb9,%fb10,%fb11,%fb12,%fb13,%fb14,%fb15,%fb16,%fb17,%fb18,%fb19,%fb20,%fb21,%fb22,%fb23,%fb24,%fb25,%fb26,%fb27,%fb28,%fb29,%fb30,%fb31}, %rd_da, %rd_db1, 0, 1, 1, 0, 0;
    add.u64 %rd_ta, %rd_da, 2; add.u64 %rd_tb, %rd_db1, 2;
    wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%fb0,%fb1,%fb2,%fb3,%fb4,%fb5,%fb6,%fb7,%fb8,%fb9,%fb10,%fb11,%fb12,%fb13,%fb14,%fb15,%fb16,%fb17,%fb18,%fb19,%fb20,%fb21,%fb22,%fb23,%fb24,%fb25,%fb26,%fb27,%fb28,%fb29,%fb30,%fb31}, %rd_ta, %rd_tb, 1, 1, 1, 0, 0;
    add.u64 %rd_ta, %rd_da, 4; add.u64 %rd_tb, %rd_db1, 4;
    wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%fb0,%fb1,%fb2,%fb3,%fb4,%fb5,%fb6,%fb7,%fb8,%fb9,%fb10,%fb11,%fb12,%fb13,%fb14,%fb15,%fb16,%fb17,%fb18,%fb19,%fb20,%fb21,%fb22,%fb23,%fb24,%fb25,%fb26,%fb27,%fb28,%fb29,%fb30,%fb31}, %rd_ta, %rd_tb, 1, 1, 1, 0, 0;
    add.u64 %rd_ta, %rd_da, 6; add.u64 %rd_tb, %rd_db1, 6;
    wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%fb0,%fb1,%fb2,%fb3,%fb4,%fb5,%fb6,%fb7,%fb8,%fb9,%fb10,%fb11,%fb12,%fb13,%fb14,%fb15,%fb16,%fb17,%fb18,%fb19,%fb20,%fb21,%fb22,%fb23,%fb24,%fb25,%fb26,%fb27,%fb28,%fb29,%fb30,%fb31}, %rd_ta, %rd_tb, 1, 1, 1, 0, 0;
    wgmma.commit_group.sync.aligned; wgmma.wait_group.sync.aligned 0;
    setp.eq.u32 %p3, %r28, 0; setp.eq.u32 %p4, %r28, 1; or.pred %p5, %p3, %p4;
    @%p3 ld.param.u64 %rd2,[p_x0]; @%p3 ld.param.u64 %rd4,[p_m0]; @%p3 ld.param.u64 %rd19,[p_o0];
    @%p4 ld.param.u64 %rd2,[p_x1]; @%p4 ld.param.u64 %rd4,[p_m1]; @%p4 ld.param.u64 %rd19,[p_o1];
    @!%p5 ld.param.u64 %rd2,[p_x2]; @!%p5 ld.param.u64 %rd4,[p_m2]; @!%p5 ld.param.u64 %rd19,[p_o2];
    shl.b32 %r21, %r1, 4; add.u32 %r21, %r21, %r3; add.u32 %r22, %r21, 8;
    setp.lt.u32 %p0, %r21, %r12; setp.lt.u32 %p1, %r22, %r12;
    add.u32 %r23, %r6, %r21; add.u32 %r24, %r6, %r22;
    shl.b32 %r25, %r4, 1; add.u32 %r25, %r5, %r25; cvt.u64.u32 %rd16, %r25;
    mul.wide.u32 %rd17, %r23, %r11; add.u64 %rd17, %rd17, %rd16; shl.b64 %rd17, %rd17, 2;
    mul.wide.u32 %rd18, %r24, %r11; add.u64 %rd18, %rd18, %rd16; shl.b64 %rd18, %rd18, 2;
    add.u64 %rd_x0, %rd2, %rd17; add.u64 %rd_x1, %rd2, %rd18;
    add.u64 %rd_m0, %rd4, %rd17; add.u64 %rd_m1, %rd4, %rd18;
    add.u64 %rd_o0, %rd19, %rd17; add.u64 %rd_o1, %rd19, %rd18;
    @!%p0 bra L_MA3_P1;
    ld.global.nc.v2.f32 {%fx0,%fx1},[%rd_x0+0]; ld.global.nc.v2.f32 {%fm0,%fm1},[%rd_m0+0];
    tanh.approx.f32 %ft0,%fa0; sub.rn.f32 %ft0,1.0,%ft0; tanh.approx.f32 %fg0,%fb0; mul.rn.f32 %fa0,%ft0,%fx0; fma.rn.f32 %fa0,%fg0,%fm0,%fa0;
    tanh.approx.f32 %ft0,%fa1; sub.rn.f32 %ft0,1.0,%ft0; tanh.approx.f32 %fg0,%fb1; mul.rn.f32 %fa1,%ft0,%fx1; fma.rn.f32 %fa1,%fg0,%fm1,%fa1;
    st.global.v2.f32 [%rd_o0+0],{%fa0,%fa1};
    ld.global.nc.v2.f32 {%fx0,%fx1},[%rd_x0+32]; ld.global.nc.v2.f32 {%fm0,%fm1},[%rd_m0+32];
    tanh.approx.f32 %ft0,%fa4; sub.rn.f32 %ft0,1.0,%ft0; tanh.approx.f32 %fg0,%fb4; mul.rn.f32 %fa4,%ft0,%fx0; fma.rn.f32 %fa4,%fg0,%fm0,%fa4;
    tanh.approx.f32 %ft0,%fa5; sub.rn.f32 %ft0,1.0,%ft0; tanh.approx.f32 %fg0,%fb5; mul.rn.f32 %fa5,%ft0,%fx1; fma.rn.f32 %fa5,%fg0,%fm1,%fa5;
    st.global.v2.f32 [%rd_o0+32],{%fa4,%fa5};
    ld.global.nc.v2.f32 {%fx0,%fx1},[%rd_x0+64]; ld.global.nc.v2.f32 {%fm0,%fm1},[%rd_m0+64];
    tanh.approx.f32 %ft0,%fa8; sub.rn.f32 %ft0,1.0,%ft0; tanh.approx.f32 %fg0,%fb8; mul.rn.f32 %fa8,%ft0,%fx0; fma.rn.f32 %fa8,%fg0,%fm0,%fa8;
    tanh.approx.f32 %ft0,%fa9; sub.rn.f32 %ft0,1.0,%ft0; tanh.approx.f32 %fg0,%fb9; mul.rn.f32 %fa9,%ft0,%fx1; fma.rn.f32 %fa9,%fg0,%fm1,%fa9;
    st.global.v2.f32 [%rd_o0+64],{%fa8,%fa9};
    ld.global.nc.v2.f32 {%fx0,%fx1},[%rd_x0+96]; ld.global.nc.v2.f32 {%fm0,%fm1},[%rd_m0+96];
    tanh.approx.f32 %ft0,%fa12; sub.rn.f32 %ft0,1.0,%ft0; tanh.approx.f32 %fg0,%fb12; mul.rn.f32 %fa12,%ft0,%fx0; fma.rn.f32 %fa12,%fg0,%fm0,%fa12;
    tanh.approx.f32 %ft0,%fa13; sub.rn.f32 %ft0,1.0,%ft0; tanh.approx.f32 %fg0,%fb13; mul.rn.f32 %fa13,%ft0,%fx1; fma.rn.f32 %fa13,%fg0,%fm1,%fa13;
    st.global.v2.f32 [%rd_o0+96],{%fa12,%fa13};
    ld.global.nc.v2.f32 {%fx0,%fx1},[%rd_x0+128]; ld.global.nc.v2.f32 {%fm0,%fm1},[%rd_m0+128];
    tanh.approx.f32 %ft0,%fa16; sub.rn.f32 %ft0,1.0,%ft0; tanh.approx.f32 %fg0,%fb16; mul.rn.f32 %fa16,%ft0,%fx0; fma.rn.f32 %fa16,%fg0,%fm0,%fa16;
    tanh.approx.f32 %ft0,%fa17; sub.rn.f32 %ft0,1.0,%ft0; tanh.approx.f32 %fg0,%fb17; mul.rn.f32 %fa17,%ft0,%fx1; fma.rn.f32 %fa17,%fg0,%fm1,%fa17;
    st.global.v2.f32 [%rd_o0+128],{%fa16,%fa17};
    ld.global.nc.v2.f32 {%fx0,%fx1},[%rd_x0+160]; ld.global.nc.v2.f32 {%fm0,%fm1},[%rd_m0+160];
    tanh.approx.f32 %ft0,%fa20; sub.rn.f32 %ft0,1.0,%ft0; tanh.approx.f32 %fg0,%fb20; mul.rn.f32 %fa20,%ft0,%fx0; fma.rn.f32 %fa20,%fg0,%fm0,%fa20;
    tanh.approx.f32 %ft0,%fa21; sub.rn.f32 %ft0,1.0,%ft0; tanh.approx.f32 %fg0,%fb21; mul.rn.f32 %fa21,%ft0,%fx1; fma.rn.f32 %fa21,%fg0,%fm1,%fa21;
    st.global.v2.f32 [%rd_o0+160],{%fa20,%fa21};
    ld.global.nc.v2.f32 {%fx0,%fx1},[%rd_x0+192]; ld.global.nc.v2.f32 {%fm0,%fm1},[%rd_m0+192];
    tanh.approx.f32 %ft0,%fa24; sub.rn.f32 %ft0,1.0,%ft0; tanh.approx.f32 %fg0,%fb24; mul.rn.f32 %fa24,%ft0,%fx0; fma.rn.f32 %fa24,%fg0,%fm0,%fa24;
    tanh.approx.f32 %ft0,%fa25; sub.rn.f32 %ft0,1.0,%ft0; tanh.approx.f32 %fg0,%fb25; mul.rn.f32 %fa25,%ft0,%fx1; fma.rn.f32 %fa25,%fg0,%fm1,%fa25;
    st.global.v2.f32 [%rd_o0+192],{%fa24,%fa25};
    ld.global.nc.v2.f32 {%fx0,%fx1},[%rd_x0+224]; ld.global.nc.v2.f32 {%fm0,%fm1},[%rd_m0+224];
    tanh.approx.f32 %ft0,%fa28; sub.rn.f32 %ft0,1.0,%ft0; tanh.approx.f32 %fg0,%fb28; mul.rn.f32 %fa28,%ft0,%fx0; fma.rn.f32 %fa28,%fg0,%fm0,%fa28;
    tanh.approx.f32 %ft0,%fa29; sub.rn.f32 %ft0,1.0,%ft0; tanh.approx.f32 %fg0,%fb29; mul.rn.f32 %fa29,%ft0,%fx1; fma.rn.f32 %fa29,%fg0,%fm1,%fa29;
    st.global.v2.f32 [%rd_o0+224],{%fa28,%fa29};
L_MA3_P1:
    @!%p1 bra L_MA3_X;
    ld.global.nc.v2.f32 {%fx0,%fx1},[%rd_x1+0]; ld.global.nc.v2.f32 {%fm0,%fm1},[%rd_m1+0];
    tanh.approx.f32 %ft0,%fa2; sub.rn.f32 %ft0,1.0,%ft0; tanh.approx.f32 %fg0,%fb2; mul.rn.f32 %fa2,%ft0,%fx0; fma.rn.f32 %fa2,%fg0,%fm0,%fa2;
    tanh.approx.f32 %ft0,%fa3; sub.rn.f32 %ft0,1.0,%ft0; tanh.approx.f32 %fg0,%fb3; mul.rn.f32 %fa3,%ft0,%fx1; fma.rn.f32 %fa3,%fg0,%fm1,%fa3;
    st.global.v2.f32 [%rd_o1+0],{%fa2,%fa3};
    ld.global.nc.v2.f32 {%fx0,%fx1},[%rd_x1+32]; ld.global.nc.v2.f32 {%fm0,%fm1},[%rd_m1+32];
    tanh.approx.f32 %ft0,%fa6; sub.rn.f32 %ft0,1.0,%ft0; tanh.approx.f32 %fg0,%fb6; mul.rn.f32 %fa6,%ft0,%fx0; fma.rn.f32 %fa6,%fg0,%fm0,%fa6;
    tanh.approx.f32 %ft0,%fa7; sub.rn.f32 %ft0,1.0,%ft0; tanh.approx.f32 %fg0,%fb7; mul.rn.f32 %fa7,%ft0,%fx1; fma.rn.f32 %fa7,%fg0,%fm1,%fa7;
    st.global.v2.f32 [%rd_o1+32],{%fa6,%fa7};
    ld.global.nc.v2.f32 {%fx0,%fx1},[%rd_x1+64]; ld.global.nc.v2.f32 {%fm0,%fm1},[%rd_m1+64];
    tanh.approx.f32 %ft0,%fa10; sub.rn.f32 %ft0,1.0,%ft0; tanh.approx.f32 %fg0,%fb10; mul.rn.f32 %fa10,%ft0,%fx0; fma.rn.f32 %fa10,%fg0,%fm0,%fa10;
    tanh.approx.f32 %ft0,%fa11; sub.rn.f32 %ft0,1.0,%ft0; tanh.approx.f32 %fg0,%fb11; mul.rn.f32 %fa11,%ft0,%fx1; fma.rn.f32 %fa11,%fg0,%fm1,%fa11;
    st.global.v2.f32 [%rd_o1+64],{%fa10,%fa11};
    ld.global.nc.v2.f32 {%fx0,%fx1},[%rd_x1+96]; ld.global.nc.v2.f32 {%fm0,%fm1},[%rd_m1+96];
    tanh.approx.f32 %ft0,%fa14; sub.rn.f32 %ft0,1.0,%ft0; tanh.approx.f32 %fg0,%fb14; mul.rn.f32 %fa14,%ft0,%fx0; fma.rn.f32 %fa14,%fg0,%fm0,%fa14;
    tanh.approx.f32 %ft0,%fa15; sub.rn.f32 %ft0,1.0,%ft0; tanh.approx.f32 %fg0,%fb15; mul.rn.f32 %fa15,%ft0,%fx1; fma.rn.f32 %fa15,%fg0,%fm1,%fa15;
    st.global.v2.f32 [%rd_o1+96],{%fa14,%fa15};
    ld.global.nc.v2.f32 {%fx0,%fx1},[%rd_x1+128]; ld.global.nc.v2.f32 {%fm0,%fm1},[%rd_m1+128];
    tanh.approx.f32 %ft0,%fa18; sub.rn.f32 %ft0,1.0,%ft0; tanh.approx.f32 %fg0,%fb18; mul.rn.f32 %fa18,%ft0,%fx0; fma.rn.f32 %fa18,%fg0,%fm0,%fa18;
    tanh.approx.f32 %ft0,%fa19; sub.rn.f32 %ft0,1.0,%ft0; tanh.approx.f32 %fg0,%fb19; mul.rn.f32 %fa19,%ft0,%fx1; fma.rn.f32 %fa19,%fg0,%fm1,%fa19;
    st.global.v2.f32 [%rd_o1+128],{%fa18,%fa19};
    ld.global.nc.v2.f32 {%fx0,%fx1},[%rd_x1+160]; ld.global.nc.v2.f32 {%fm0,%fm1},[%rd_m1+160];
    tanh.approx.f32 %ft0,%fa22; sub.rn.f32 %ft0,1.0,%ft0; tanh.approx.f32 %fg0,%fb22; mul.rn.f32 %fa22,%ft0,%fx0; fma.rn.f32 %fa22,%fg0,%fm0,%fa22;
    tanh.approx.f32 %ft0,%fa23; sub.rn.f32 %ft0,1.0,%ft0; tanh.approx.f32 %fg0,%fb23; mul.rn.f32 %fa23,%ft0,%fx1; fma.rn.f32 %fa23,%fg0,%fm1,%fa23;
    st.global.v2.f32 [%rd_o1+160],{%fa22,%fa23};
    ld.global.nc.v2.f32 {%fx0,%fx1},[%rd_x1+192]; ld.global.nc.v2.f32 {%fm0,%fm1},[%rd_m1+192];
    tanh.approx.f32 %ft0,%fa26; sub.rn.f32 %ft0,1.0,%ft0; tanh.approx.f32 %fg0,%fb26; mul.rn.f32 %fa26,%ft0,%fx0; fma.rn.f32 %fa26,%fg0,%fm0,%fa26;
    tanh.approx.f32 %ft0,%fa27; sub.rn.f32 %ft0,1.0,%ft0; tanh.approx.f32 %fg0,%fb27; mul.rn.f32 %fa27,%ft0,%fx1; fma.rn.f32 %fa27,%fg0,%fm1,%fa27;
    st.global.v2.f32 [%rd_o1+192],{%fa26,%fa27};
    ld.global.nc.v2.f32 {%fx0,%fx1},[%rd_x1+224]; ld.global.nc.v2.f32 {%fm0,%fm1},[%rd_m1+224];
    tanh.approx.f32 %ft0,%fa30; sub.rn.f32 %ft0,1.0,%ft0; tanh.approx.f32 %fg0,%fb30; mul.rn.f32 %fa30,%ft0,%fx0; fma.rn.f32 %fa30,%fg0,%fm0,%fa30;
    tanh.approx.f32 %ft0,%fa31; sub.rn.f32 %ft0,1.0,%ft0; tanh.approx.f32 %fg0,%fb31; mul.rn.f32 %fa31,%ft0,%fx1; fma.rn.f32 %fa31,%fg0,%fm1,%fa31;
    st.global.v2.f32 [%rd_o1+224],{%fa30,%fa31};
L_MA3_X: ret;
}
"#;
