//! Isolated Hopper SM90a Dense FP8 & Small-N Block-Library Fast Kernels (`ptx_hopper_q38_fast`).
//!
//! 1. `q_blocks_res_add_gemma_rmsnorm_quant_fp8_b128` - 1-pass reg-cached res-add + GemmaRMSNorm + opt BF16 + FP8-b128
//! 2. `q_blocks_gdn_rmsnorm_gated_silu_quant_fp8`     - 4-warp/CTA GDN norm*w*silu(z) -> FP8-b128 quant
//! 3. `q_blocks_fp8_gemm_2wg_128x128_4s_pp`           - 2-WG 128x128 4-stage m64n128k32 double-buffered FP8 GEMM
//! 4. `q_blocks_fp8_swiglu_gu_2wg_128x128_3s_pp`      - 2-WG 128x128 3-stage m64n128k32 fused SwiGLU-GU
//! 5. `q_blocks_bf16_smalln_dec_1l`                   - 1-launch 8-warp m16n8k16 Warp-MMA Decode Small-N (F32/BF16 X, single/pair, 0-ULP BI)
//! 6. `q_blocks_gdn_step_batched_bf16s_v4`            - 4-warp vectorized BF16-state GDN Decode Step (0-ULP BI)
//! 7. `q_blocks_gqa_paged_decode_splitk_tc_async`     - 4-warp cp.async-pipelined TC (m16n8k16 + ldmatrix.x4.trans) Paged GQA Decode Split-K (d=256, 0-ULP BI)
//! 8. `q_blocks_wgmma_sk_reduce_pair_f32`             - 1-launch Split-K pair reduction (Grid.z=1 or 2, 0-ULP identical to sk_reduce_f32)
//!
//! Pure ASCII PTX 8.4 (`sm_90a`), explicit `.rn` rounding on every FP32 op.

pub const HOPPER_Q38_FAST_PTX: &str = r#"
.version 8.4
.target sm_90a
.address_size 64

.extern .shared .align 1024 .b8 s_dyn[];

// 1. q_blocks_res_add_gemma_rmsnorm_quant_fp8_b128
//    1-pass reg-cached (H <= 5120) + 2-pass fallback: h += blk, GemmaRMSNorm, optional F32 p_xn, optional BF16 p_xbf16, FP8-b128 (p_xq, p_xs).
//    Grid = (M, 1, 1), Block = (256, 1, 1). H % 128 == 0. 0-ULP BI.
.visible .entry q_blocks_res_add_gemma_rmsnorm_quant_fp8_b128(
    .param .u64 p_h, .param .u64 p_blk, .param .u64 p_w_bf16,
    .param .u64 p_xn, .param .u64 p_xbf16, .param .u64 p_xq, .param .u64 p_xs,
    .param .u32 p_H, .param .f32 p_eps
)
.maxntid 256, 1, 1
{
    .shared .align 16 .f32 s_warp[8];
    .reg .pred %p<6>, %pblk, %pxn, %pxb, %p1p, %ps<5>;
    .reg .u32 %tx, %m, %H, %Hv, %bk, %warp, %lane, %iv, %kb, %el, %u0, %u1, %bf, %pk;
    .reg .b32 %bu0, %bu1;
    .reg .b16 %he0, %he1;
    .reg .u64 %ph, %pblk_p, %pw, %pxn_p, %pxb_p, %pxq, %pxs, %row4, %row2, %row1, %row_s, %off, %addr;
    .reg .f32 %eps, %ss, %o, %inv, %hf, %v0, %v1, %v2, %v3, %b0, %b1, %b2, %b3;
    .reg .f32 %w0, %w1, %w2, %w3, %am, %sc, %isc, %t0, %t1, %c<20>;
    ld.param.u64 %ph, [p_h]; ld.param.u64 %pblk_p, [p_blk]; ld.param.u64 %pw, [p_w_bf16];
    ld.param.u64 %pxn_p, [p_xn]; ld.param.u64 %pxb_p, [p_xbf16]; ld.param.u64 %pxq, [p_xq]; ld.param.u64 %pxs, [p_xs];
    ld.param.u32 %H, [p_H]; ld.param.f32 %eps, [p_eps];
    setp.ne.u64 %pblk, %pblk_p, 0; setp.ne.u64 %pxn, %pxn_p, 0; setp.ne.u64 %pxb, %pxb_p, 0;
    mov.u32 %tx, %tid.x; mov.u32 %m, %ctaid.x; shr.u32 %warp, %tx, 5; and.b32 %lane, %tx, 31;
    shr.u32 %Hv, %H, 2; shr.u32 %bk, %H, 7;
    mul.wide.u32 %row1, %m, %H; shl.b64 %row2, %row1, 1; shl.b64 %row4, %row1, 2; mul.wide.u32 %row_s, %m, %bk; shl.b64 %row_s, %row_s, 2;
    add.u64 %ph, %ph, %row4; add.u64 %pblk_p, %pblk_p, %row4; add.u64 %pxn_p, %pxn_p, %row4;
    add.u64 %pxb_p, %pxb_p, %row2; add.u64 %pxq, %pxq, %row1; add.u64 %pxs, %pxs, %row_s;
    mov.f32 %ss, 0.0; setp.eq.u32 %p1, %lane, 0;
    setp.le.u32 %p1p, %bk, 40; @!%p1p bra L_RNQ_2P;
    setp.lt.u32 %ps0, 1, 0; setp.lt.u32 %ps1, 1, 0; setp.lt.u32 %ps2, 1, 0; setp.lt.u32 %ps3, 1, 0; setp.lt.u32 %ps4, 1, 0;
    add.u32 %kb, %warp, 0; setp.lt.u32 %ps0, %kb, %bk; @!%ps0 bra L_RNQ_1PRED;
    shl.b32 %el, %kb, 7; shl.b32 %u0, %lane, 2; add.u32 %el, %el, %u0;
    mul.wide.u32 %off, %el, 4; add.u64 %addr, %ph, %off;
    ld.global.v4.f32 {%c0, %c1, %c2, %c3}, [%addr];
    @!%pblk bra L_RNQ_1SQ0;
    add.u64 %addr, %pblk_p, %off; ld.global.nc.v4.f32 {%b0, %b1, %b2, %b3}, [%addr];
    add.rn.f32 %c0, %c0, %b0; add.rn.f32 %c1, %c1, %b1; add.rn.f32 %c2, %c2, %b2; add.rn.f32 %c3, %c3, %b3;
    add.u64 %addr, %ph, %off; st.global.v4.f32 [%addr], {%c0, %c1, %c2, %c3};
L_RNQ_1SQ0:
    fma.rn.f32 %ss, %c0, %c0, %ss; fma.rn.f32 %ss, %c1, %c1, %ss;
    fma.rn.f32 %ss, %c2, %c2, %ss; fma.rn.f32 %ss, %c3, %c3, %ss;
    add.u32 %kb, %warp, 8; setp.lt.u32 %ps1, %kb, %bk; @!%ps1 bra L_RNQ_1PRED;
    shl.b32 %el, %kb, 7; shl.b32 %u0, %lane, 2; add.u32 %el, %el, %u0;
    mul.wide.u32 %off, %el, 4; add.u64 %addr, %ph, %off;
    ld.global.v4.f32 {%c4, %c5, %c6, %c7}, [%addr];
    @!%pblk bra L_RNQ_1SQ1;
    add.u64 %addr, %pblk_p, %off; ld.global.nc.v4.f32 {%b0, %b1, %b2, %b3}, [%addr];
    add.rn.f32 %c4, %c4, %b0; add.rn.f32 %c5, %c5, %b1; add.rn.f32 %c6, %c6, %b2; add.rn.f32 %c7, %c7, %b3;
    add.u64 %addr, %ph, %off; st.global.v4.f32 [%addr], {%c4, %c5, %c6, %c7};
L_RNQ_1SQ1:
    fma.rn.f32 %ss, %c4, %c4, %ss; fma.rn.f32 %ss, %c5, %c5, %ss;
    fma.rn.f32 %ss, %c6, %c6, %ss; fma.rn.f32 %ss, %c7, %c7, %ss;
    add.u32 %kb, %warp, 16; setp.lt.u32 %ps2, %kb, %bk; @!%ps2 bra L_RNQ_1PRED;
    shl.b32 %el, %kb, 7; shl.b32 %u0, %lane, 2; add.u32 %el, %el, %u0;
    mul.wide.u32 %off, %el, 4; add.u64 %addr, %ph, %off;
    ld.global.v4.f32 {%c8, %c9, %c10, %c11}, [%addr];
    @!%pblk bra L_RNQ_1SQ2;
    add.u64 %addr, %pblk_p, %off; ld.global.nc.v4.f32 {%b0, %b1, %b2, %b3}, [%addr];
    add.rn.f32 %c8, %c8, %b0; add.rn.f32 %c9, %c9, %b1; add.rn.f32 %c10, %c10, %b2; add.rn.f32 %c11, %c11, %b3;
    add.u64 %addr, %ph, %off; st.global.v4.f32 [%addr], {%c8, %c9, %c10, %c11};
L_RNQ_1SQ2:
    fma.rn.f32 %ss, %c8, %c8, %ss; fma.rn.f32 %ss, %c9, %c9, %ss;
    fma.rn.f32 %ss, %c10, %c10, %ss; fma.rn.f32 %ss, %c11, %c11, %ss;
    add.u32 %kb, %warp, 24; setp.lt.u32 %ps3, %kb, %bk; @!%ps3 bra L_RNQ_1PRED;
    shl.b32 %el, %kb, 7; shl.b32 %u0, %lane, 2; add.u32 %el, %el, %u0;
    mul.wide.u32 %off, %el, 4; add.u64 %addr, %ph, %off;
    ld.global.v4.f32 {%c12, %c13, %c14, %c15}, [%addr];
    @!%pblk bra L_RNQ_1SQ3;
    add.u64 %addr, %pblk_p, %off; ld.global.nc.v4.f32 {%b0, %b1, %b2, %b3}, [%addr];
    add.rn.f32 %c12, %c12, %b0; add.rn.f32 %c13, %c13, %b1; add.rn.f32 %c14, %c14, %b2; add.rn.f32 %c15, %c15, %b3;
    add.u64 %addr, %ph, %off; st.global.v4.f32 [%addr], {%c12, %c13, %c14, %c15};
L_RNQ_1SQ3:
    fma.rn.f32 %ss, %c12, %c12, %ss; fma.rn.f32 %ss, %c13, %c13, %ss;
    fma.rn.f32 %ss, %c14, %c14, %ss; fma.rn.f32 %ss, %c15, %c15, %ss;
    add.u32 %kb, %warp, 32; setp.lt.u32 %ps4, %kb, %bk; @!%ps4 bra L_RNQ_1PRED;
    shl.b32 %el, %kb, 7; shl.b32 %u0, %lane, 2; add.u32 %el, %el, %u0;
    mul.wide.u32 %off, %el, 4; add.u64 %addr, %ph, %off;
    ld.global.v4.f32 {%c16, %c17, %c18, %c19}, [%addr];
    @!%pblk bra L_RNQ_1SQ4;
    add.u64 %addr, %pblk_p, %off; ld.global.nc.v4.f32 {%b0, %b1, %b2, %b3}, [%addr];
    add.rn.f32 %c16, %c16, %b0; add.rn.f32 %c17, %c17, %b1; add.rn.f32 %c18, %c18, %b2; add.rn.f32 %c19, %c19, %b3;
    add.u64 %addr, %ph, %off; st.global.v4.f32 [%addr], {%c16, %c17, %c18, %c19};
L_RNQ_1SQ4:
    fma.rn.f32 %ss, %c16, %c16, %ss; fma.rn.f32 %ss, %c17, %c17, %ss;
    fma.rn.f32 %ss, %c18, %c18, %ss; fma.rn.f32 %ss, %c19, %c19, %ss;
L_RNQ_1PRED:
    shfl.sync.bfly.b32 %o, %ss, 16, 31, 0xffffffff; add.rn.f32 %ss, %ss, %o;
    shfl.sync.bfly.b32 %o, %ss,  8, 31, 0xffffffff; add.rn.f32 %ss, %ss, %o;
    shfl.sync.bfly.b32 %o, %ss,  4, 31, 0xffffffff; add.rn.f32 %ss, %ss, %o;
    shfl.sync.bfly.b32 %o, %ss,  2, 31, 0xffffffff; add.rn.f32 %ss, %ss, %o;
    shfl.sync.bfly.b32 %o, %ss,  1, 31, 0xffffffff; add.rn.f32 %ss, %ss, %o;
    mov.u64 %addr, s_warp; cvt.u64.u32 %off, %warp; shl.b64 %off, %off, 2; add.u64 %addr, %addr, %off;
    @%p1 st.shared.f32 [%addr], %ss; bar.sync 0;
    ld.shared.v4.f32 {%v0, %v1, %v2, %v3}, [s_warp +  0]; ld.shared.v4.f32 {%b0, %b1, %b2, %b3}, [s_warp + 16];
    add.rn.f32 %ss, %v0, %v1; add.rn.f32 %t0, %v2, %v3; add.rn.f32 %ss, %ss, %t0;
    add.rn.f32 %t0, %b0, %b1; add.rn.f32 %t1, %b2, %b3; add.rn.f32 %t0, %t0, %t1; add.rn.f32 %ss, %ss, %t0;
    cvt.rn.f32.u32 %hf, %H; div.rn.f32 %ss, %ss, %hf; add.rn.f32 %ss, %ss, %eps; rsqrt.approx.f32 %inv, %ss;
    @!%ps0 bra L_RNQ_EXIT;
    add.u32 %kb, %warp, 0; shl.b32 %el, %kb, 7; shl.b32 %u0, %lane, 2; add.u32 %el, %el, %u0;
    mul.wide.u32 %off, %el, 2; add.u64 %addr, %pw, %off; ld.global.nc.v2.u32 {%u0, %u1}, [%addr];
    shl.b32 %bf, %u0, 16; mov.b32 %w0, %bf; add.rn.f32 %w0, %w0, 1.0;
    and.b32 %bf, %u0, 0xFFFF0000; mov.b32 %w1, %bf; add.rn.f32 %w1, %w1, 1.0;
    shl.b32 %bf, %u1, 16; mov.b32 %w2, %bf; add.rn.f32 %w2, %w2, 1.0;
    and.b32 %bf, %u1, 0xFFFF0000; mov.b32 %w3, %bf; add.rn.f32 %w3, %w3, 1.0;
    mul.rn.f32 %v0, %c0, %inv; mul.rn.f32 %v0, %v0, %w0;
    mul.rn.f32 %v1, %c1, %inv; mul.rn.f32 %v1, %v1, %w1;
    mul.rn.f32 %v2, %c2, %inv; mul.rn.f32 %v2, %v2, %w2;
    mul.rn.f32 %v3, %c3, %inv; mul.rn.f32 %v3, %v3, %w3;
    @!%pxn bra L_RNQ_1B0;
    mul.wide.u32 %off, %el, 4; add.u64 %addr, %pxn_p, %off; st.global.v4.f32 [%addr], {%v0, %v1, %v2, %v3};
L_RNQ_1B0:
    @!%pxb bra L_RNQ_1Q0;
    cvt.rn.bf16x2.f32 %bu0, %v1, %v0; cvt.rn.bf16x2.f32 %bu1, %v3, %v2;
    mul.wide.u32 %off, %el, 2; add.u64 %addr, %pxb_p, %off; st.global.v2.b32 [%addr], {%bu0, %bu1};
L_RNQ_1Q0:
    abs.f32 %t0, %v0; abs.f32 %t1, %v1; max.f32 %am, %t0, %t1;
    abs.f32 %t0, %v2; abs.f32 %t1, %v3; max.f32 %t0, %t0, %t1; max.f32 %am, %am, %t0;
    shfl.sync.bfly.b32 %o, %am, 16, 31, 0xffffffff; max.f32 %am, %am, %o;
    shfl.sync.bfly.b32 %o, %am,  8, 31, 0xffffffff; max.f32 %am, %am, %o;
    shfl.sync.bfly.b32 %o, %am,  4, 31, 0xffffffff; max.f32 %am, %am, %o;
    shfl.sync.bfly.b32 %o, %am,  2, 31, 0xffffffff; max.f32 %am, %am, %o;
    shfl.sync.bfly.b32 %o, %am,  1, 31, 0xffffffff; max.f32 %am, %am, %o;
    mul.rn.f32 %sc, %am, 0f3B124925; setp.gt.f32 %p2, %am, 0f00000000; div.rn.f32 %isc, 0f43E00000, %am; selp.f32 %isc, %isc, 0.0, %p2;
    mul.rn.f32 %v0, %v0, %isc; mul.rn.f32 %v1, %v1, %isc; mul.rn.f32 %v2, %v2, %isc; mul.rn.f32 %v3, %v3, %isc;
    cvt.rn.satfinite.e4m3x2.f32 %he0, %v1, %v0; cvt.rn.satfinite.e4m3x2.f32 %he1, %v3, %v2; mov.b32 %pk, {%he0, %he1};
    cvt.u64.u32 %off, %el; add.u64 %addr, %pxq, %off; st.global.b32 [%addr], %pk;
    cvt.u64.u32 %off, %kb; shl.b64 %off, %off, 2; add.u64 %addr, %pxs, %off; @%p1 st.global.f32 [%addr], %sc;
    @!%ps1 bra L_RNQ_EXIT;
    add.u32 %kb, %warp, 8; shl.b32 %el, %kb, 7; shl.b32 %u0, %lane, 2; add.u32 %el, %el, %u0;
    mul.wide.u32 %off, %el, 2; add.u64 %addr, %pw, %off; ld.global.nc.v2.u32 {%u0, %u1}, [%addr];
    shl.b32 %bf, %u0, 16; mov.b32 %w0, %bf; add.rn.f32 %w0, %w0, 1.0;
    and.b32 %bf, %u0, 0xFFFF0000; mov.b32 %w1, %bf; add.rn.f32 %w1, %w1, 1.0;
    shl.b32 %bf, %u1, 16; mov.b32 %w2, %bf; add.rn.f32 %w2, %w2, 1.0;
    and.b32 %bf, %u1, 0xFFFF0000; mov.b32 %w3, %bf; add.rn.f32 %w3, %w3, 1.0;
    mul.rn.f32 %v0, %c4, %inv; mul.rn.f32 %v0, %v0, %w0;
    mul.rn.f32 %v1, %c5, %inv; mul.rn.f32 %v1, %v1, %w1;
    mul.rn.f32 %v2, %c6, %inv; mul.rn.f32 %v2, %v2, %w2;
    mul.rn.f32 %v3, %c7, %inv; mul.rn.f32 %v3, %v3, %w3;
    @!%pxn bra L_RNQ_1B1;
    mul.wide.u32 %off, %el, 4; add.u64 %addr, %pxn_p, %off; st.global.v4.f32 [%addr], {%v0, %v1, %v2, %v3};
L_RNQ_1B1:
    @!%pxb bra L_RNQ_1Q1;
    cvt.rn.bf16x2.f32 %bu0, %v1, %v0; cvt.rn.bf16x2.f32 %bu1, %v3, %v2;
    mul.wide.u32 %off, %el, 2; add.u64 %addr, %pxb_p, %off; st.global.v2.b32 [%addr], {%bu0, %bu1};
L_RNQ_1Q1:
    abs.f32 %t0, %v0; abs.f32 %t1, %v1; max.f32 %am, %t0, %t1;
    abs.f32 %t0, %v2; abs.f32 %t1, %v3; max.f32 %t0, %t0, %t1; max.f32 %am, %am, %t0;
    shfl.sync.bfly.b32 %o, %am, 16, 31, 0xffffffff; max.f32 %am, %am, %o;
    shfl.sync.bfly.b32 %o, %am,  8, 31, 0xffffffff; max.f32 %am, %am, %o;
    shfl.sync.bfly.b32 %o, %am,  4, 31, 0xffffffff; max.f32 %am, %am, %o;
    shfl.sync.bfly.b32 %o, %am,  2, 31, 0xffffffff; max.f32 %am, %am, %o;
    shfl.sync.bfly.b32 %o, %am,  1, 31, 0xffffffff; max.f32 %am, %am, %o;
    mul.rn.f32 %sc, %am, 0f3B124925; setp.gt.f32 %p2, %am, 0f00000000; div.rn.f32 %isc, 0f43E00000, %am; selp.f32 %isc, %isc, 0.0, %p2;
    mul.rn.f32 %v0, %v0, %isc; mul.rn.f32 %v1, %v1, %isc; mul.rn.f32 %v2, %v2, %isc; mul.rn.f32 %v3, %v3, %isc;
    cvt.rn.satfinite.e4m3x2.f32 %he0, %v1, %v0; cvt.rn.satfinite.e4m3x2.f32 %he1, %v3, %v2; mov.b32 %pk, {%he0, %he1};
    cvt.u64.u32 %off, %el; add.u64 %addr, %pxq, %off; st.global.b32 [%addr], %pk;
    cvt.u64.u32 %off, %kb; shl.b64 %off, %off, 2; add.u64 %addr, %pxs, %off; @%p1 st.global.f32 [%addr], %sc;
    @!%ps2 bra L_RNQ_EXIT;
    add.u32 %kb, %warp, 16; shl.b32 %el, %kb, 7; shl.b32 %u0, %lane, 2; add.u32 %el, %el, %u0;
    mul.wide.u32 %off, %el, 2; add.u64 %addr, %pw, %off; ld.global.nc.v2.u32 {%u0, %u1}, [%addr];
    shl.b32 %bf, %u0, 16; mov.b32 %w0, %bf; add.rn.f32 %w0, %w0, 1.0;
    and.b32 %bf, %u0, 0xFFFF0000; mov.b32 %w1, %bf; add.rn.f32 %w1, %w1, 1.0;
    shl.b32 %bf, %u1, 16; mov.b32 %w2, %bf; add.rn.f32 %w2, %w2, 1.0;
    and.b32 %bf, %u1, 0xFFFF0000; mov.b32 %w3, %bf; add.rn.f32 %w3, %w3, 1.0;
    mul.rn.f32 %v0, %c8, %inv; mul.rn.f32 %v0, %v0, %w0;
    mul.rn.f32 %v1, %c9, %inv; mul.rn.f32 %v1, %v1, %w1;
    mul.rn.f32 %v2, %c10, %inv; mul.rn.f32 %v2, %v2, %w2;
    mul.rn.f32 %v3, %c11, %inv; mul.rn.f32 %v3, %v3, %w3;
    @!%pxn bra L_RNQ_1B2;
    mul.wide.u32 %off, %el, 4; add.u64 %addr, %pxn_p, %off; st.global.v4.f32 [%addr], {%v0, %v1, %v2, %v3};
L_RNQ_1B2:
    @!%pxb bra L_RNQ_1Q2;
    cvt.rn.bf16x2.f32 %bu0, %v1, %v0; cvt.rn.bf16x2.f32 %bu1, %v3, %v2;
    mul.wide.u32 %off, %el, 2; add.u64 %addr, %pxb_p, %off; st.global.v2.b32 [%addr], {%bu0, %bu1};
L_RNQ_1Q2:
    abs.f32 %t0, %v0; abs.f32 %t1, %v1; max.f32 %am, %t0, %t1;
    abs.f32 %t0, %v2; abs.f32 %t1, %v3; max.f32 %t0, %t0, %t1; max.f32 %am, %am, %t0;
    shfl.sync.bfly.b32 %o, %am, 16, 31, 0xffffffff; max.f32 %am, %am, %o;
    shfl.sync.bfly.b32 %o, %am,  8, 31, 0xffffffff; max.f32 %am, %am, %o;
    shfl.sync.bfly.b32 %o, %am,  4, 31, 0xffffffff; max.f32 %am, %am, %o;
    shfl.sync.bfly.b32 %o, %am,  2, 31, 0xffffffff; max.f32 %am, %am, %o;
    shfl.sync.bfly.b32 %o, %am,  1, 31, 0xffffffff; max.f32 %am, %am, %o;
    mul.rn.f32 %sc, %am, 0f3B124925; setp.gt.f32 %p2, %am, 0f00000000; div.rn.f32 %isc, 0f43E00000, %am; selp.f32 %isc, %isc, 0.0, %p2;
    mul.rn.f32 %v0, %v0, %isc; mul.rn.f32 %v1, %v1, %isc; mul.rn.f32 %v2, %v2, %isc; mul.rn.f32 %v3, %v3, %isc;
    cvt.rn.satfinite.e4m3x2.f32 %he0, %v1, %v0; cvt.rn.satfinite.e4m3x2.f32 %he1, %v3, %v2; mov.b32 %pk, {%he0, %he1};
    cvt.u64.u32 %off, %el; add.u64 %addr, %pxq, %off; st.global.b32 [%addr], %pk;
    cvt.u64.u32 %off, %kb; shl.b64 %off, %off, 2; add.u64 %addr, %pxs, %off; @%p1 st.global.f32 [%addr], %sc;
    @!%ps3 bra L_RNQ_EXIT;
    add.u32 %kb, %warp, 24; shl.b32 %el, %kb, 7; shl.b32 %u0, %lane, 2; add.u32 %el, %el, %u0;
    mul.wide.u32 %off, %el, 2; add.u64 %addr, %pw, %off; ld.global.nc.v2.u32 {%u0, %u1}, [%addr];
    shl.b32 %bf, %u0, 16; mov.b32 %w0, %bf; add.rn.f32 %w0, %w0, 1.0;
    and.b32 %bf, %u0, 0xFFFF0000; mov.b32 %w1, %bf; add.rn.f32 %w1, %w1, 1.0;
    shl.b32 %bf, %u1, 16; mov.b32 %w2, %bf; add.rn.f32 %w2, %w2, 1.0;
    and.b32 %bf, %u1, 0xFFFF0000; mov.b32 %w3, %bf; add.rn.f32 %w3, %w3, 1.0;
    mul.rn.f32 %v0, %c12, %inv; mul.rn.f32 %v0, %v0, %w0;
    mul.rn.f32 %v1, %c13, %inv; mul.rn.f32 %v1, %v1, %w1;
    mul.rn.f32 %v2, %c14, %inv; mul.rn.f32 %v2, %v2, %w2;
    mul.rn.f32 %v3, %c15, %inv; mul.rn.f32 %v3, %v3, %w3;
    @!%pxn bra L_RNQ_1B3;
    mul.wide.u32 %off, %el, 4; add.u64 %addr, %pxn_p, %off; st.global.v4.f32 [%addr], {%v0, %v1, %v2, %v3};
L_RNQ_1B3:
    @!%pxb bra L_RNQ_1Q3;
    cvt.rn.bf16x2.f32 %bu0, %v1, %v0; cvt.rn.bf16x2.f32 %bu1, %v3, %v2;
    mul.wide.u32 %off, %el, 2; add.u64 %addr, %pxb_p, %off; st.global.v2.b32 [%addr], {%bu0, %bu1};
L_RNQ_1Q3:
    abs.f32 %t0, %v0; abs.f32 %t1, %v1; max.f32 %am, %t0, %t1;
    abs.f32 %t0, %v2; abs.f32 %t1, %v3; max.f32 %t0, %t0, %t1; max.f32 %am, %am, %t0;
    shfl.sync.bfly.b32 %o, %am, 16, 31, 0xffffffff; max.f32 %am, %am, %o;
    shfl.sync.bfly.b32 %o, %am,  8, 31, 0xffffffff; max.f32 %am, %am, %o;
    shfl.sync.bfly.b32 %o, %am,  4, 31, 0xffffffff; max.f32 %am, %am, %o;
    shfl.sync.bfly.b32 %o, %am,  2, 31, 0xffffffff; max.f32 %am, %am, %o;
    shfl.sync.bfly.b32 %o, %am,  1, 31, 0xffffffff; max.f32 %am, %am, %o;
    mul.rn.f32 %sc, %am, 0f3B124925; setp.gt.f32 %p2, %am, 0f00000000; div.rn.f32 %isc, 0f43E00000, %am; selp.f32 %isc, %isc, 0.0, %p2;
    mul.rn.f32 %v0, %v0, %isc; mul.rn.f32 %v1, %v1, %isc; mul.rn.f32 %v2, %v2, %isc; mul.rn.f32 %v3, %v3, %isc;
    cvt.rn.satfinite.e4m3x2.f32 %he0, %v1, %v0; cvt.rn.satfinite.e4m3x2.f32 %he1, %v3, %v2; mov.b32 %pk, {%he0, %he1};
    cvt.u64.u32 %off, %el; add.u64 %addr, %pxq, %off; st.global.b32 [%addr], %pk;
    cvt.u64.u32 %off, %kb; shl.b64 %off, %off, 2; add.u64 %addr, %pxs, %off; @%p1 st.global.f32 [%addr], %sc;
    @!%ps4 bra L_RNQ_EXIT;
    add.u32 %kb, %warp, 32; shl.b32 %el, %kb, 7; shl.b32 %u0, %lane, 2; add.u32 %el, %el, %u0;
    mul.wide.u32 %off, %el, 2; add.u64 %addr, %pw, %off; ld.global.nc.v2.u32 {%u0, %u1}, [%addr];
    shl.b32 %bf, %u0, 16; mov.b32 %w0, %bf; add.rn.f32 %w0, %w0, 1.0;
    and.b32 %bf, %u0, 0xFFFF0000; mov.b32 %w1, %bf; add.rn.f32 %w1, %w1, 1.0;
    shl.b32 %bf, %u1, 16; mov.b32 %w2, %bf; add.rn.f32 %w2, %w2, 1.0;
    and.b32 %bf, %u1, 0xFFFF0000; mov.b32 %w3, %bf; add.rn.f32 %w3, %w3, 1.0;
    mul.rn.f32 %v0, %c16, %inv; mul.rn.f32 %v0, %v0, %w0;
    mul.rn.f32 %v1, %c17, %inv; mul.rn.f32 %v1, %v1, %w1;
    mul.rn.f32 %v2, %c18, %inv; mul.rn.f32 %v2, %v2, %w2;
    mul.rn.f32 %v3, %c19, %inv; mul.rn.f32 %v3, %v3, %w3;
    @!%pxn bra L_RNQ_1B4;
    mul.wide.u32 %off, %el, 4; add.u64 %addr, %pxn_p, %off; st.global.v4.f32 [%addr], {%v0, %v1, %v2, %v3};
L_RNQ_1B4:
    @!%pxb bra L_RNQ_1Q4;
    cvt.rn.bf16x2.f32 %bu0, %v1, %v0; cvt.rn.bf16x2.f32 %bu1, %v3, %v2;
    mul.wide.u32 %off, %el, 2; add.u64 %addr, %pxb_p, %off; st.global.v2.b32 [%addr], {%bu0, %bu1};
L_RNQ_1Q4:
    abs.f32 %t0, %v0; abs.f32 %t1, %v1; max.f32 %am, %t0, %t1;
    abs.f32 %t0, %v2; abs.f32 %t1, %v3; max.f32 %t0, %t0, %t1; max.f32 %am, %am, %t0;
    shfl.sync.bfly.b32 %o, %am, 16, 31, 0xffffffff; max.f32 %am, %am, %o;
    shfl.sync.bfly.b32 %o, %am,  8, 31, 0xffffffff; max.f32 %am, %am, %o;
    shfl.sync.bfly.b32 %o, %am,  4, 31, 0xffffffff; max.f32 %am, %am, %o;
    shfl.sync.bfly.b32 %o, %am,  2, 31, 0xffffffff; max.f32 %am, %am, %o;
    shfl.sync.bfly.b32 %o, %am,  1, 31, 0xffffffff; max.f32 %am, %am, %o;
    mul.rn.f32 %sc, %am, 0f3B124925; setp.gt.f32 %p2, %am, 0f00000000; div.rn.f32 %isc, 0f43E00000, %am; selp.f32 %isc, %isc, 0.0, %p2;
    mul.rn.f32 %v0, %v0, %isc; mul.rn.f32 %v1, %v1, %isc; mul.rn.f32 %v2, %v2, %isc; mul.rn.f32 %v3, %v3, %isc;
    cvt.rn.satfinite.e4m3x2.f32 %he0, %v1, %v0; cvt.rn.satfinite.e4m3x2.f32 %he1, %v3, %v2; mov.b32 %pk, {%he0, %he1};
    cvt.u64.u32 %off, %el; add.u64 %addr, %pxq, %off; st.global.b32 [%addr], %pk;
    cvt.u64.u32 %off, %kb; shl.b64 %off, %off, 2; add.u64 %addr, %pxs, %off; @%p1 st.global.f32 [%addr], %sc;
    bra L_RNQ_EXIT;
L_RNQ_2P:
    mov.u32 %iv, %tx;
L_RNQ_P1:
    setp.ge.u32 %p0, %iv, %Hv; @%p0 bra L_RNQ_RED;
    mul.wide.u32 %off, %iv, 16; add.u64 %addr, %ph, %off;
    ld.global.v4.f32 {%v0, %v1, %v2, %v3}, [%addr];
    @!%pblk bra L_RNQ_SQ;
    add.u64 %addr, %pblk_p, %off; ld.global.nc.v4.f32 {%b0, %b1, %b2, %b3}, [%addr];
    add.rn.f32 %v0, %v0, %b0; add.rn.f32 %v1, %v1, %b1; add.rn.f32 %v2, %v2, %b2; add.rn.f32 %v3, %v3, %b3;
    add.u64 %addr, %ph, %off; st.global.v4.f32 [%addr], {%v0, %v1, %v2, %v3};
L_RNQ_SQ:
    fma.rn.f32 %ss, %v0, %v0, %ss; fma.rn.f32 %ss, %v1, %v1, %ss;
    fma.rn.f32 %ss, %v2, %v2, %ss; fma.rn.f32 %ss, %v3, %v3, %ss;
    add.u32 %iv, %iv, 256; bra L_RNQ_P1;
L_RNQ_RED:
    shfl.sync.bfly.b32 %o, %ss, 16, 31, 0xffffffff; add.rn.f32 %ss, %ss, %o;
    shfl.sync.bfly.b32 %o, %ss,  8, 31, 0xffffffff; add.rn.f32 %ss, %ss, %o;
    shfl.sync.bfly.b32 %o, %ss,  4, 31, 0xffffffff; add.rn.f32 %ss, %ss, %o;
    shfl.sync.bfly.b32 %o, %ss,  2, 31, 0xffffffff; add.rn.f32 %ss, %ss, %o;
    shfl.sync.bfly.b32 %o, %ss,  1, 31, 0xffffffff; add.rn.f32 %ss, %ss, %o;
    mov.u64 %addr, s_warp; cvt.u64.u32 %off, %warp; shl.b64 %off, %off, 2; add.u64 %addr, %addr, %off;
    @%p1 st.shared.f32 [%addr], %ss; bar.sync 0;
    ld.shared.v4.f32 {%v0, %v1, %v2, %v3}, [s_warp +  0]; ld.shared.v4.f32 {%b0, %b1, %b2, %b3}, [s_warp + 16];
    add.rn.f32 %ss, %v0, %v1; add.rn.f32 %t0, %v2, %v3; add.rn.f32 %ss, %ss, %t0;
    add.rn.f32 %t0, %b0, %b1; add.rn.f32 %t1, %b2, %b3; add.rn.f32 %t0, %t0, %t1; add.rn.f32 %ss, %ss, %t0;
    cvt.rn.f32.u32 %hf, %H; div.rn.f32 %ss, %ss, %hf; add.rn.f32 %ss, %ss, %eps; rsqrt.approx.f32 %inv, %ss;
    mov.u32 %kb, %warp;
L_RNQ_P2:
    setp.ge.u32 %p0, %kb, %bk; @%p0 bra L_RNQ_EXIT;
    shl.b32 %el, %kb, 7; shl.b32 %u0, %lane, 2; add.u32 %el, %el, %u0;
    mul.wide.u32 %off, %el, 4; add.u64 %addr, %ph, %off; ld.global.v4.f32 {%v0, %v1, %v2, %v3}, [%addr];
    mul.wide.u32 %off, %el, 2; add.u64 %addr, %pw, %off; ld.global.nc.v2.u32 {%u0, %u1}, [%addr];
    shl.b32 %bf, %u0, 16; mov.b32 %w0, %bf; add.rn.f32 %w0, %w0, 1.0;
    and.b32 %bf, %u0, 0xFFFF0000; mov.b32 %w1, %bf; add.rn.f32 %w1, %w1, 1.0;
    shl.b32 %bf, %u1, 16; mov.b32 %w2, %bf; add.rn.f32 %w2, %w2, 1.0;
    and.b32 %bf, %u1, 0xFFFF0000; mov.b32 %w3, %bf; add.rn.f32 %w3, %w3, 1.0;
    mul.rn.f32 %v0, %v0, %inv; mul.rn.f32 %v0, %v0, %w0;
    mul.rn.f32 %v1, %v1, %inv; mul.rn.f32 %v1, %v1, %w1;
    mul.rn.f32 %v2, %v2, %inv; mul.rn.f32 %v2, %v2, %w2;
    mul.rn.f32 %v3, %v3, %inv; mul.rn.f32 %v3, %v3, %w3;
    @!%pxn bra L_RNQ_2B;
    mul.wide.u32 %off, %el, 4; add.u64 %addr, %pxn_p, %off; st.global.v4.f32 [%addr], {%v0, %v1, %v2, %v3};
L_RNQ_2B:
    @!%pxb bra L_RNQ_Q;
    cvt.rn.bf16x2.f32 %bu0, %v1, %v0; cvt.rn.bf16x2.f32 %bu1, %v3, %v2;
    mul.wide.u32 %off, %el, 2; add.u64 %addr, %pxb_p, %off; st.global.v2.b32 [%addr], {%bu0, %bu1};
L_RNQ_Q:
    abs.f32 %t0, %v0; abs.f32 %t1, %v1; max.f32 %am, %t0, %t1;
    abs.f32 %t0, %v2; abs.f32 %t1, %v3; max.f32 %t0, %t0, %t1; max.f32 %am, %am, %t0;
    shfl.sync.bfly.b32 %o, %am, 16, 31, 0xffffffff; max.f32 %am, %am, %o;
    shfl.sync.bfly.b32 %o, %am,  8, 31, 0xffffffff; max.f32 %am, %am, %o;
    shfl.sync.bfly.b32 %o, %am,  4, 31, 0xffffffff; max.f32 %am, %am, %o;
    shfl.sync.bfly.b32 %o, %am,  2, 31, 0xffffffff; max.f32 %am, %am, %o;
    shfl.sync.bfly.b32 %o, %am,  1, 31, 0xffffffff; max.f32 %am, %am, %o;
    mul.rn.f32 %sc, %am, 0f3B124925; setp.gt.f32 %p2, %am, 0f00000000; div.rn.f32 %isc, 0f43E00000, %am; selp.f32 %isc, %isc, 0.0, %p2;
    mul.rn.f32 %v0, %v0, %isc; mul.rn.f32 %v1, %v1, %isc; mul.rn.f32 %v2, %v2, %isc; mul.rn.f32 %v3, %v3, %isc;
    cvt.rn.satfinite.e4m3x2.f32 %he0, %v1, %v0; cvt.rn.satfinite.e4m3x2.f32 %he1, %v3, %v2; mov.b32 %pk, {%he0, %he1};
    cvt.u64.u32 %off, %el; add.u64 %addr, %pxq, %off; st.global.b32 [%addr], %pk;
    cvt.u64.u32 %off, %kb; shl.b64 %off, %off, 2; add.u64 %addr, %pxs, %off; @%p1 st.global.f32 [%addr], %sc;
    add.u32 %kb, %kb, 8; bra L_RNQ_P2;
L_RNQ_EXIT:
    ret;
}

// 2. q_blocks_gdn_rmsnorm_gated_silu_quant_fp8
//    4 warps/CTA (128t, 4 heads/CTA, 32 thr x v4.f32 = 128 elems = exact 1 FP8-b128 block). Zero SMEM, zero bar.sync.
//    Grid = (ceil(nv/4), M, 1), Block = (128, 1, 1). Exact norm(x)*w_bf16*silu(z) -> FP8 (p_xq, p_xs).
.visible .entry q_blocks_gdn_rmsnorm_gated_silu_quant_fp8(
    .param .u64 p_x, .param .u64 p_z, .param .u64 p_w_bf16,
    .param .u64 p_out, .param .u64 p_xq, .param .u64 p_xs,
    .param .u32 p_nv, .param .f32 p_eps
)
.maxntid 128, 1, 1
{
    .reg .pred %pout_en, %p0, %p1, %p2;
    .reg .u32 %tx, %warp, %lane, %h, %m, %nv, %row, %el, %u0, %u1, %bf, %pk;
    .reg .b16 %he0, %he1;
    .reg .u64 %px, %pz, %pw, %pout, %pxq, %pxs, %off, %addr;
    .reg .f32 %eps, %ss, %o, %inv, %am, %sc, %isc, %t0, %t1;
    .reg .f32 %x0, %x1, %x2, %x3, %z0, %z1, %z2, %z3, %w0, %w1, %w2, %w3;
    ld.param.u64 %px, [p_x]; ld.param.u64 %pz, [p_z]; ld.param.u64 %pw, [p_w_bf16];
    ld.param.u64 %pout, [p_out]; ld.param.u64 %pxq, [p_xq]; ld.param.u64 %pxs, [p_xs];
    ld.param.u32 %nv, [p_nv]; ld.param.f32 %eps, [p_eps];
    mov.u32 %tx, %tid.x; shr.u32 %warp, %tx, 5; and.b32 %lane, %tx, 31;
    mov.u32 %h, %ctaid.x; shl.b32 %h, %h, 2; add.u32 %h, %h, %warp;
    setp.ge.u32 %p0, %h, %nv; @%p0 bra L_GSQ_RET;
    setp.ne.u64 %pout_en, %pout, 0;
    mov.u32 %m, %ctaid.y;
    mad.lo.u32 %row, %m, %nv, %h; shl.b32 %el, %row, 7; shl.b32 %u0, %lane, 2; add.u32 %el, %el, %u0;
    mul.wide.u32 %off, %el, 4;
    add.u64 %addr, %px, %off; ld.global.nc.v4.f32 {%x0, %x1, %x2, %x3}, [%addr];
    add.u64 %addr, %pz, %off; ld.global.nc.v4.f32 {%z0, %z1, %z2, %z3}, [%addr];
    mul.wide.u32 %off, %lane, 8; add.u64 %addr, %pw, %off; ld.global.nc.v2.u32 {%u0, %u1}, [%addr];
    shl.b32 %bf, %u0, 16; mov.b32 %w0, %bf; and.b32 %bf, %u0, 0xFFFF0000; mov.b32 %w1, %bf;
    shl.b32 %bf, %u1, 16; mov.b32 %w2, %bf; and.b32 %bf, %u1, 0xFFFF0000; mov.b32 %w3, %bf;
    mul.rn.f32 %ss, %x0, %x0; fma.rn.f32 %ss, %x1, %x1, %ss; fma.rn.f32 %ss, %x2, %x2, %ss; fma.rn.f32 %ss, %x3, %x3, %ss;
    shfl.sync.bfly.b32 %o, %ss, 16, 31, 0xffffffff; add.rn.f32 %ss, %ss, %o;
    shfl.sync.bfly.b32 %o, %ss,  8, 31, 0xffffffff; add.rn.f32 %ss, %ss, %o;
    shfl.sync.bfly.b32 %o, %ss,  4, 31, 0xffffffff; add.rn.f32 %ss, %ss, %o;
    shfl.sync.bfly.b32 %o, %ss,  2, 31, 0xffffffff; add.rn.f32 %ss, %ss, %o;
    shfl.sync.bfly.b32 %o, %ss,  1, 31, 0xffffffff; add.rn.f32 %ss, %ss, %o;
    mul.rn.f32 %ss, %ss, 0f3C000000; add.rn.f32 %ss, %ss, %eps; rsqrt.approx.f32 %inv, %ss;
    mul.rn.f32 %t0, %z0, 0fBFB8AA3B; ex2.approx.f32 %t0, %t0; add.rn.f32 %t0, %t0, 1.0; rcp.approx.f32 %t0, %t0; mul.rn.f32 %t0, %z0, %t0; mul.rn.f32 %x0, %x0, %inv; mul.rn.f32 %x0, %x0, %w0; mul.rn.f32 %x0, %x0, %t0;
    mul.rn.f32 %t0, %z1, 0fBFB8AA3B; ex2.approx.f32 %t0, %t0; add.rn.f32 %t0, %t0, 1.0; rcp.approx.f32 %t0, %t0; mul.rn.f32 %t0, %z1, %t0; mul.rn.f32 %x1, %x1, %inv; mul.rn.f32 %x1, %x1, %w1; mul.rn.f32 %x1, %x1, %t0;
    mul.rn.f32 %t0, %z2, 0fBFB8AA3B; ex2.approx.f32 %t0, %t0; add.rn.f32 %t0, %t0, 1.0; rcp.approx.f32 %t0, %t0; mul.rn.f32 %t0, %z2, %t0; mul.rn.f32 %x2, %x2, %inv; mul.rn.f32 %x2, %x2, %w2; mul.rn.f32 %x2, %x2, %t0;
    mul.rn.f32 %t0, %z3, 0fBFB8AA3B; ex2.approx.f32 %t0, %t0; add.rn.f32 %t0, %t0, 1.0; rcp.approx.f32 %t0, %t0; mul.rn.f32 %t0, %z3, %t0; mul.rn.f32 %x3, %x3, %inv; mul.rn.f32 %x3, %x3, %w3; mul.rn.f32 %x3, %x3, %t0;
    @!%pout_en bra L_GSQ_Q;
    mul.wide.u32 %off, %el, 4; add.u64 %addr, %pout, %off; st.global.v4.f32 [%addr], {%x0, %x1, %x2, %x3};
L_GSQ_Q:
    abs.f32 %t0, %x0; abs.f32 %t1, %x1; max.f32 %am, %t0, %t1;
    abs.f32 %t0, %x2; abs.f32 %t1, %x3; max.f32 %t0, %t0, %t1; max.f32 %am, %am, %t0;
    shfl.sync.bfly.b32 %o, %am, 16, 31, 0xffffffff; max.f32 %am, %am, %o;
    shfl.sync.bfly.b32 %o, %am,  8, 31, 0xffffffff; max.f32 %am, %am, %o;
    shfl.sync.bfly.b32 %o, %am,  4, 31, 0xffffffff; max.f32 %am, %am, %o;
    shfl.sync.bfly.b32 %o, %am,  2, 31, 0xffffffff; max.f32 %am, %am, %o;
    shfl.sync.bfly.b32 %o, %am,  1, 31, 0xffffffff; max.f32 %am, %am, %o;
    mul.rn.f32 %sc, %am, 0f3B124925; setp.gt.f32 %p2, %am, 0f00000000; div.rn.f32 %isc, 0f43E00000, %am; selp.f32 %isc, %isc, 0.0, %p2;
    mul.rn.f32 %x0, %x0, %isc; mul.rn.f32 %x1, %x1, %isc; mul.rn.f32 %x2, %x2, %isc; mul.rn.f32 %x3, %x3, %isc;
    cvt.rn.satfinite.e4m3x2.f32 %he0, %x1, %x0; cvt.rn.satfinite.e4m3x2.f32 %he1, %x3, %x2; mov.b32 %pk, {%he0, %he1};
    cvt.u64.u32 %off, %el; add.u64 %addr, %pxq, %off; st.global.b32 [%addr], %pk;
    setp.eq.u32 %p1, %lane, 0; mul.wide.u32 %off, %row, 4; add.u64 %addr, %pxs, %off; @%p1 st.global.f32 [%addr], %sc;
L_GSQ_RET:
    ret;
}

// 3. q_blocks_fp8_gemm_2wg_128x128_4s_pp
//    2-WG BM=128 BN=128 BK=128 4-stage cp.async.cg (131,072 B dyn SMEM) + m64n128k32 double-buffered %ftA/%ftB.
//    Grid = (N/128, ceil(M/128), 1), Block = (256, 1, 1). K % 128 == 0, N % 128 == 0. 0-ULP BI.
.visible .entry q_blocks_fp8_gemm_2wg_128x128_4s_pp(
    .param .u64 p_xq, .param .u64 p_xs, .param .u64 p_w, .param .u64 p_ws,
    .param .u64 p_out, .param .u64 p_accum_scale,
    .param .u32 p_M, .param .u32 p_N, .param .u32 p_K
)
.maxntid 256, 1, 1
{
    .reg .pred %p<10>;
    .reg .u32 %r<46>;
    .reg .u64 %rd<20>, %rd_x0, %rd_x1, %rd_x2, %rd_x3, %rd_w0, %rd_ws16, %rd_sx0, %rd_sw0, %rd_kbb;
    .reg .u64 %rd_da0, %rd_da, %rd_db, %rd_ta, %rd_tb, %rd_xs0, %rd_xs1, %rd_o0, %rd_o1;
    .reg .f32 %fa<64>, %ftA<64>, %ftB<64>, %fws, %fxs0, %fxs1, %fsc0A, %fsc1A, %fsc0B, %fsc1B, %fas, %fp0, %fp1;
    ld.param.u64 %rd0,[p_xq]; ld.param.u64 %rd1,[p_xs]; ld.param.u64 %rd2,[p_w]; ld.param.u64 %rd3,[p_ws];
    ld.param.u32 %r10,[p_M]; ld.param.u32 %r11,[p_N]; ld.param.u32 %r12,[p_K];
    mov.u32 %r1,%tid.x; shr.u32 %r37,%r1,7; and.b32 %r0,%r1,127;
    shr.u32 %r2,%r0,5; and.b32 %r3,%r0,31; shr.u32 %r4,%r3,2; and.b32 %r5,%r3,3;
    mov.u32 %r28,%nctaid.x; mov.u32 %r29,%nctaid.y; mov.u32 %r30,%ctaid.y; mov.u32 %r31,%ctaid.x;
    mad.lo.u32 %r30,%r30,%r28,%r31; shl.b32 %r31,%r28,3; div.u32 %r32,%r30,%r31; shl.b32 %r33,%r32,3;
    sub.u32 %r34,%r29,%r33; min.u32 %r34,%r34,8; mul.lo.u32 %r35,%r32,%r31; sub.u32 %r30,%r30,%r35;
    rem.u32 %r31,%r30,%r34; add.u32 %r38,%r33,%r31; div.u32 %r6,%r30,%r34;
    shl.b32 %r6,%r6,7; shl.b32 %r38,%r38,7; shl.b32 %r39,%r37,6; add.u32 %r7,%r38,%r39;
    shr.u32 %r15,%r12,7; sub.u32 %r31,%r10,1;
    and.b32 %r16,%r0,7; shr.u32 %r17,%r0,3; and.b32 %r18,%r17,7; xor.b32 %r18,%r16,%r18;
    shl.b32 %r19,%r17,7; shl.b32 %r18,%r18,4; add.u32 %r19,%r19,%r18; shl.b32 %r20,%r16,4; cvt.u64.u32 %rd6,%r20;
    add.u32 %r21,%r7,%r17; min.u32 %r21,%r21,%r31; mul.wide.u32 %rd_x0,%r21,%r12; add.u64 %rd_x0,%rd_x0,%rd6; add.u64 %rd_x0,%rd0,%rd_x0;
    add.u32 %r21,%r7,%r17; add.u32 %r21,%r21,16; min.u32 %r21,%r21,%r31; mul.wide.u32 %rd_x1,%r21,%r12; add.u64 %rd_x1,%rd_x1,%rd6; add.u64 %rd_x1,%rd0,%rd_x1;
    add.u32 %r21,%r7,%r17; add.u32 %r21,%r21,32; min.u32 %r21,%r21,%r31; mul.wide.u32 %rd_x2,%r21,%r12; add.u64 %rd_x2,%rd_x2,%rd6; add.u64 %rd_x2,%rd0,%rd_x2;
    add.u32 %r21,%r7,%r17; add.u32 %r21,%r21,48; min.u32 %r21,%r21,%r31; mul.wide.u32 %rd_x3,%r21,%r12; add.u64 %rd_x3,%rd_x3,%rd6; add.u64 %rd_x3,%rd0,%rd_x3;
    add.u32 %r22,%r6,%r39; add.u32 %r22,%r22,%r17; mul.wide.u32 %rd_w0,%r22,%r12; add.u64 %rd_w0,%rd_w0,%rd6; add.u64 %rd_w0,%rd2,%rd_w0;
    cvt.u64.u32 %rd_ws16,%r12; shl.b64 %rd_ws16,%rd_ws16,4;
    shl.b32 %r23,%r2,4; add.u32 %r23,%r23,%r4; add.u32 %r23,%r7,%r23; add.u32 %r24,%r23,8;
    setp.lt.u32 %p0,%r23,%r10; setp.lt.u32 %p1,%r24,%r10; min.u32 %r32,%r23,%r31; min.u32 %r33,%r24,%r31;
    mul.wide.u32 %rd_xs0,%r32,%r15; shl.b64 %rd_xs0,%rd_xs0,2; add.u64 %rd_xs0,%rd1,%rd_xs0;
    mul.wide.u32 %rd_xs1,%r33,%r15; shl.b64 %rd_xs1,%rd_xs1,2; add.u64 %rd_xs1,%rd1,%rd_xs1;
    shr.u32 %r25,%r6,7; mul.wide.u32 %rd8,%r25,%r15; shl.b64 %rd8,%rd8,2; add.u64 %rd8,%rd3,%rd8;
    mov.u64 %rd9,s_dyn; cvt.u64.u32 %rd10,%r19; shl.b32 %r40,%r37,13; cvt.u64.u32 %rd11,%r40;
    add.u64 %rd_sx0,%rd9,%rd10; add.u64 %rd_sx0,%rd_sx0,%rd11; add.u64 %rd_sw0,%rd_sx0,16384;
    and.b64 %rd_da0,%rd9,0x3FFFF; shr.b64 %rd_da0,%rd_da0,4; or.b64 %rd_da0,%rd_da0,0x4000004000010000;
    shl.b32 %r41,%r37,9; cvt.u64.u32 %rd18,%r41;
    mov.f32 %fa0,0.0; mov.f32 %fa1,0.0; mov.f32 %fa2,0.0; mov.f32 %fa3,0.0; mov.f32 %fa4,0.0; mov.f32 %fa5,0.0; mov.f32 %fa6,0.0; mov.f32 %fa7,0.0;
    mov.f32 %fa8,0.0; mov.f32 %fa9,0.0; mov.f32 %fa10,0.0; mov.f32 %fa11,0.0; mov.f32 %fa12,0.0; mov.f32 %fa13,0.0; mov.f32 %fa14,0.0; mov.f32 %fa15,0.0;
    mov.f32 %fa16,0.0; mov.f32 %fa17,0.0; mov.f32 %fa18,0.0; mov.f32 %fa19,0.0; mov.f32 %fa20,0.0; mov.f32 %fa21,0.0; mov.f32 %fa22,0.0; mov.f32 %fa23,0.0;
    mov.f32 %fa24,0.0; mov.f32 %fa25,0.0; mov.f32 %fa26,0.0; mov.f32 %fa27,0.0; mov.f32 %fa28,0.0; mov.f32 %fa29,0.0; mov.f32 %fa30,0.0; mov.f32 %fa31,0.0;
    mov.f32 %fa32,0.0; mov.f32 %fa33,0.0; mov.f32 %fa34,0.0; mov.f32 %fa35,0.0; mov.f32 %fa36,0.0; mov.f32 %fa37,0.0; mov.f32 %fa38,0.0; mov.f32 %fa39,0.0;
    mov.f32 %fa40,0.0; mov.f32 %fa41,0.0; mov.f32 %fa42,0.0; mov.f32 %fa43,0.0; mov.f32 %fa44,0.0; mov.f32 %fa45,0.0; mov.f32 %fa46,0.0; mov.f32 %fa47,0.0;
    mov.f32 %fa48,0.0; mov.f32 %fa49,0.0; mov.f32 %fa50,0.0; mov.f32 %fa51,0.0; mov.f32 %fa52,0.0; mov.f32 %fa53,0.0; mov.f32 %fa54,0.0; mov.f32 %fa55,0.0;
    mov.f32 %fa56,0.0; mov.f32 %fa57,0.0; mov.f32 %fa58,0.0; mov.f32 %fa59,0.0; mov.f32 %fa60,0.0; mov.f32 %fa61,0.0; mov.f32 %fa62,0.0; mov.f32 %fa63,0.0;
    mov.u64 %rd_kbb, 0;
    add.u64 %rd10, %rd_sx0, 0; add.u64 %rd11, %rd_sw0, 0;
    add.u64 %rd12, %rd_w0, %rd_kbb; cp.async.cg.shared.global [%rd11 + 0], [%rd12], 16;
    add.u64 %rd12, %rd12, %rd_ws16; cp.async.cg.shared.global [%rd11 + 2048], [%rd12], 16;
    add.u64 %rd12, %rd12, %rd_ws16; cp.async.cg.shared.global [%rd11 + 4096], [%rd12], 16;
    add.u64 %rd12, %rd12, %rd_ws16; cp.async.cg.shared.global [%rd11 + 6144], [%rd12], 16;
    add.u64 %rd13, %rd_x0, %rd_kbb; cp.async.cg.shared.global [%rd10 + 0], [%rd13], 16;
    add.u64 %rd13, %rd_x1, %rd_kbb; cp.async.cg.shared.global [%rd10 + 2048], [%rd13], 16;
    add.u64 %rd13, %rd_x2, %rd_kbb; cp.async.cg.shared.global [%rd10 + 4096], [%rd13], 16;
    add.u64 %rd13, %rd_x3, %rd_kbb; cp.async.cg.shared.global [%rd10 + 6144], [%rd13], 16;
    cp.async.commit_group;
    setp.gt.u32 %p5,%r15,1; @!%p5 bra L_P0_GO;
    mov.u64 %rd_kbb, 128;
    add.u64 %rd10, %rd_sx0, 32768; add.u64 %rd11, %rd_sw0, 32768;
    add.u64 %rd12, %rd_w0, %rd_kbb; cp.async.cg.shared.global [%rd11 + 0], [%rd12], 16;
    add.u64 %rd12, %rd12, %rd_ws16; cp.async.cg.shared.global [%rd11 + 2048], [%rd12], 16;
    add.u64 %rd12, %rd12, %rd_ws16; cp.async.cg.shared.global [%rd11 + 4096], [%rd12], 16;
    add.u64 %rd12, %rd12, %rd_ws16; cp.async.cg.shared.global [%rd11 + 6144], [%rd12], 16;
    add.u64 %rd13, %rd_x0, %rd_kbb; cp.async.cg.shared.global [%rd10 + 0], [%rd13], 16;
    add.u64 %rd13, %rd_x1, %rd_kbb; cp.async.cg.shared.global [%rd10 + 2048], [%rd13], 16;
    add.u64 %rd13, %rd_x2, %rd_kbb; cp.async.cg.shared.global [%rd10 + 4096], [%rd13], 16;
    add.u64 %rd13, %rd_x3, %rd_kbb; cp.async.cg.shared.global [%rd10 + 6144], [%rd13], 16;
    cp.async.commit_group;
    setp.gt.u32 %p5,%r15,2; @!%p5 bra L_P0_GO;
    mov.u64 %rd_kbb, 256;
    add.u64 %rd10, %rd_sx0, 65536; add.u64 %rd11, %rd_sw0, 65536;
    add.u64 %rd12, %rd_w0, %rd_kbb; cp.async.cg.shared.global [%rd11 + 0], [%rd12], 16;
    add.u64 %rd12, %rd12, %rd_ws16; cp.async.cg.shared.global [%rd11 + 2048], [%rd12], 16;
    add.u64 %rd12, %rd12, %rd_ws16; cp.async.cg.shared.global [%rd11 + 4096], [%rd12], 16;
    add.u64 %rd12, %rd12, %rd_ws16; cp.async.cg.shared.global [%rd11 + 6144], [%rd12], 16;
    add.u64 %rd13, %rd_x0, %rd_kbb; cp.async.cg.shared.global [%rd10 + 0], [%rd13], 16;
    add.u64 %rd13, %rd_x1, %rd_kbb; cp.async.cg.shared.global [%rd10 + 2048], [%rd13], 16;
    add.u64 %rd13, %rd_x2, %rd_kbb; cp.async.cg.shared.global [%rd10 + 4096], [%rd13], 16;
    add.u64 %rd13, %rd_x3, %rd_kbb; cp.async.cg.shared.global [%rd10 + 6144], [%rd13], 16;
    cp.async.commit_group;
L_P0_GO:
    setp.gt.u32 %p7,%r15,2; @%p7 bra L_P0_W2;
    setp.gt.u32 %p7,%r15,1; @%p7 bra L_P0_W1;
    cp.async.wait_group 0; bra L_P0_S;
L_P0_W2: cp.async.wait_group 2; bra L_P0_S;
L_P0_W1: cp.async.wait_group 1;
L_P0_S:
    bar.sync 0; fence.proxy.async.shared::cta;
    add.u64 %rd_da,%rd_da0,%rd18; add.u64 %rd_db,%rd_da0,1024;
    wgmma.fence.sync.aligned;
    wgmma.mma_async.sync.aligned.m64n128k32.f32.e4m3.e4m3 {%ftA0,%ftA1,%ftA2,%ftA3,%ftA4,%ftA5,%ftA6,%ftA7,%ftA8,%ftA9,%ftA10,%ftA11,%ftA12,%ftA13,%ftA14,%ftA15,%ftA16,%ftA17,%ftA18,%ftA19,%ftA20,%ftA21,%ftA22,%ftA23,%ftA24,%ftA25,%ftA26,%ftA27,%ftA28,%ftA29,%ftA30,%ftA31,%ftA32,%ftA33,%ftA34,%ftA35,%ftA36,%ftA37,%ftA38,%ftA39,%ftA40,%ftA41,%ftA42,%ftA43,%ftA44,%ftA45,%ftA46,%ftA47,%ftA48,%ftA49,%ftA50,%ftA51,%ftA52,%ftA53,%ftA54,%ftA55,%ftA56,%ftA57,%ftA58,%ftA59,%ftA60,%ftA61,%ftA62,%ftA63}, %rd_da, %rd_db, 0, 1, 1;
    add.u64 %rd_ta, %rd_da, 2; add.u64 %rd_tb, %rd_db, 2;
    wgmma.mma_async.sync.aligned.m64n128k32.f32.e4m3.e4m3 {%ftA0,%ftA1,%ftA2,%ftA3,%ftA4,%ftA5,%ftA6,%ftA7,%ftA8,%ftA9,%ftA10,%ftA11,%ftA12,%ftA13,%ftA14,%ftA15,%ftA16,%ftA17,%ftA18,%ftA19,%ftA20,%ftA21,%ftA22,%ftA23,%ftA24,%ftA25,%ftA26,%ftA27,%ftA28,%ftA29,%ftA30,%ftA31,%ftA32,%ftA33,%ftA34,%ftA35,%ftA36,%ftA37,%ftA38,%ftA39,%ftA40,%ftA41,%ftA42,%ftA43,%ftA44,%ftA45,%ftA46,%ftA47,%ftA48,%ftA49,%ftA50,%ftA51,%ftA52,%ftA53,%ftA54,%ftA55,%ftA56,%ftA57,%ftA58,%ftA59,%ftA60,%ftA61,%ftA62,%ftA63}, %rd_ta, %rd_tb, 1, 1, 1;
    add.u64 %rd_ta, %rd_da, 4; add.u64 %rd_tb, %rd_db, 4;
    wgmma.mma_async.sync.aligned.m64n128k32.f32.e4m3.e4m3 {%ftA0,%ftA1,%ftA2,%ftA3,%ftA4,%ftA5,%ftA6,%ftA7,%ftA8,%ftA9,%ftA10,%ftA11,%ftA12,%ftA13,%ftA14,%ftA15,%ftA16,%ftA17,%ftA18,%ftA19,%ftA20,%ftA21,%ftA22,%ftA23,%ftA24,%ftA25,%ftA26,%ftA27,%ftA28,%ftA29,%ftA30,%ftA31,%ftA32,%ftA33,%ftA34,%ftA35,%ftA36,%ftA37,%ftA38,%ftA39,%ftA40,%ftA41,%ftA42,%ftA43,%ftA44,%ftA45,%ftA46,%ftA47,%ftA48,%ftA49,%ftA50,%ftA51,%ftA52,%ftA53,%ftA54,%ftA55,%ftA56,%ftA57,%ftA58,%ftA59,%ftA60,%ftA61,%ftA62,%ftA63}, %rd_ta, %rd_tb, 1, 1, 1;
    add.u64 %rd_ta, %rd_da, 6; add.u64 %rd_tb, %rd_db, 6;
    wgmma.mma_async.sync.aligned.m64n128k32.f32.e4m3.e4m3 {%ftA0,%ftA1,%ftA2,%ftA3,%ftA4,%ftA5,%ftA6,%ftA7,%ftA8,%ftA9,%ftA10,%ftA11,%ftA12,%ftA13,%ftA14,%ftA15,%ftA16,%ftA17,%ftA18,%ftA19,%ftA20,%ftA21,%ftA22,%ftA23,%ftA24,%ftA25,%ftA26,%ftA27,%ftA28,%ftA29,%ftA30,%ftA31,%ftA32,%ftA33,%ftA34,%ftA35,%ftA36,%ftA37,%ftA38,%ftA39,%ftA40,%ftA41,%ftA42,%ftA43,%ftA44,%ftA45,%ftA46,%ftA47,%ftA48,%ftA49,%ftA50,%ftA51,%ftA52,%ftA53,%ftA54,%ftA55,%ftA56,%ftA57,%ftA58,%ftA59,%ftA60,%ftA61,%ftA62,%ftA63}, %rd_ta, %rd_tb, 1, 1, 1;
    wgmma.commit_group.sync.aligned;
    ld.global.nc.f32 %fws,[%rd8]; add.u64 %rd8,%rd8,4;
    ld.global.f32 %fxs0,[%rd_xs0]; add.u64 %rd_xs0,%rd_xs0,4;
    ld.global.f32 %fxs1,[%rd_xs1]; add.u64 %rd_xs1,%rd_xs1,4;
    mul.rn.f32 %fsc0A,%fxs0,%fws; mul.rn.f32 %fsc1A,%fxs1,%fws;
    mov.u32 %r28,1; mov.u32 %r42,1; mov.u32 %r43,3;
    setp.lt.u32 %p7,%r43,%r15; @!%p7 bra L_PP_CHK;
    shl.b32 %r40, %r43, 15; cvt.u64.u32 %rd14, %r40; add.u64 %rd_kbb, %rd_kbb, 128;
    add.u64 %rd10, %rd_sx0, %rd14; add.u64 %rd11, %rd_sw0, %rd14;
    add.u64 %rd12, %rd_w0, %rd_kbb; cp.async.cg.shared.global [%rd11 + 0], [%rd12], 16;
    add.u64 %rd12, %rd12, %rd_ws16; cp.async.cg.shared.global [%rd11 + 2048], [%rd12], 16;
    add.u64 %rd12, %rd12, %rd_ws16; cp.async.cg.shared.global [%rd11 + 4096], [%rd12], 16;
    add.u64 %rd12, %rd12, %rd_ws16; cp.async.cg.shared.global [%rd11 + 6144], [%rd12], 16;
    add.u64 %rd13, %rd_x0, %rd_kbb; cp.async.cg.shared.global [%rd10 + 0], [%rd13], 16;
    add.u64 %rd13, %rd_x1, %rd_kbb; cp.async.cg.shared.global [%rd10 + 2048], [%rd13], 16;
    add.u64 %rd13, %rd_x2, %rd_kbb; cp.async.cg.shared.global [%rd10 + 4096], [%rd13], 16;
    add.u64 %rd13, %rd_x3, %rd_kbb; cp.async.cg.shared.global [%rd10 + 6144], [%rd13], 16;
    cp.async.commit_group;
    add.u32 %r43,%r43,1; and.b32 %r43,%r43,3;
L_PP_CHK:
    setp.ge.u32 %p2,%r28,%r15; @%p2 bra L_TAIL_A;

L_PP_LP:
    add.u32 %r30,%r28,2; setp.lt.u32 %p7,%r30,%r15; @%p7 bra L_O_W2;
    add.u32 %r30,%r28,1; setp.lt.u32 %p7,%r30,%r15; @%p7 bra L_O_W1;
    cp.async.wait_group 0; bra L_O_S;
L_O_W2: cp.async.wait_group 2; bra L_O_S;
L_O_W1: cp.async.wait_group 1;
L_O_S:
    bar.sync 0; fence.proxy.async.shared::cta;
    shl.b32 %r40,%r42,11; cvt.u64.u32 %rd14,%r40; add.u64 %rd15,%rd_da0,%rd14;
    add.u64 %rd_da,%rd15,%rd18; add.u64 %rd_db,%rd15,1024;
    wgmma.fence.sync.aligned;
    wgmma.mma_async.sync.aligned.m64n128k32.f32.e4m3.e4m3 {%ftB0,%ftB1,%ftB2,%ftB3,%ftB4,%ftB5,%ftB6,%ftB7,%ftB8,%ftB9,%ftB10,%ftB11,%ftB12,%ftB13,%ftB14,%ftB15,%ftB16,%ftB17,%ftB18,%ftB19,%ftB20,%ftB21,%ftB22,%ftB23,%ftB24,%ftB25,%ftB26,%ftB27,%ftB28,%ftB29,%ftB30,%ftB31,%ftB32,%ftB33,%ftB34,%ftB35,%ftB36,%ftB37,%ftB38,%ftB39,%ftB40,%ftB41,%ftB42,%ftB43,%ftB44,%ftB45,%ftB46,%ftB47,%ftB48,%ftB49,%ftB50,%ftB51,%ftB52,%ftB53,%ftB54,%ftB55,%ftB56,%ftB57,%ftB58,%ftB59,%ftB60,%ftB61,%ftB62,%ftB63}, %rd_da, %rd_db, 0, 1, 1;
    add.u64 %rd_ta, %rd_da, 2; add.u64 %rd_tb, %rd_db, 2;
    wgmma.mma_async.sync.aligned.m64n128k32.f32.e4m3.e4m3 {%ftB0,%ftB1,%ftB2,%ftB3,%ftB4,%ftB5,%ftB6,%ftB7,%ftB8,%ftB9,%ftB10,%ftB11,%ftB12,%ftB13,%ftB14,%ftB15,%ftB16,%ftB17,%ftB18,%ftB19,%ftB20,%ftB21,%ftB22,%ftB23,%ftB24,%ftB25,%ftB26,%ftB27,%ftB28,%ftB29,%ftB30,%ftB31,%ftB32,%ftB33,%ftB34,%ftB35,%ftB36,%ftB37,%ftB38,%ftB39,%ftB40,%ftB41,%ftB42,%ftB43,%ftB44,%ftB45,%ftB46,%ftB47,%ftB48,%ftB49,%ftB50,%ftB51,%ftB52,%ftB53,%ftB54,%ftB55,%ftB56,%ftB57,%ftB58,%ftB59,%ftB60,%ftB61,%ftB62,%ftB63}, %rd_ta, %rd_tb, 1, 1, 1;
    add.u64 %rd_ta, %rd_da, 4; add.u64 %rd_tb, %rd_db, 4;
    wgmma.mma_async.sync.aligned.m64n128k32.f32.e4m3.e4m3 {%ftB0,%ftB1,%ftB2,%ftB3,%ftB4,%ftB5,%ftB6,%ftB7,%ftB8,%ftB9,%ftB10,%ftB11,%ftB12,%ftB13,%ftB14,%ftB15,%ftB16,%ftB17,%ftB18,%ftB19,%ftB20,%ftB21,%ftB22,%ftB23,%ftB24,%ftB25,%ftB26,%ftB27,%ftB28,%ftB29,%ftB30,%ftB31,%ftB32,%ftB33,%ftB34,%ftB35,%ftB36,%ftB37,%ftB38,%ftB39,%ftB40,%ftB41,%ftB42,%ftB43,%ftB44,%ftB45,%ftB46,%ftB47,%ftB48,%ftB49,%ftB50,%ftB51,%ftB52,%ftB53,%ftB54,%ftB55,%ftB56,%ftB57,%ftB58,%ftB59,%ftB60,%ftB61,%ftB62,%ftB63}, %rd_ta, %rd_tb, 1, 1, 1;
    add.u64 %rd_ta, %rd_da, 6; add.u64 %rd_tb, %rd_db, 6;
    wgmma.mma_async.sync.aligned.m64n128k32.f32.e4m3.e4m3 {%ftB0,%ftB1,%ftB2,%ftB3,%ftB4,%ftB5,%ftB6,%ftB7,%ftB8,%ftB9,%ftB10,%ftB11,%ftB12,%ftB13,%ftB14,%ftB15,%ftB16,%ftB17,%ftB18,%ftB19,%ftB20,%ftB21,%ftB22,%ftB23,%ftB24,%ftB25,%ftB26,%ftB27,%ftB28,%ftB29,%ftB30,%ftB31,%ftB32,%ftB33,%ftB34,%ftB35,%ftB36,%ftB37,%ftB38,%ftB39,%ftB40,%ftB41,%ftB42,%ftB43,%ftB44,%ftB45,%ftB46,%ftB47,%ftB48,%ftB49,%ftB50,%ftB51,%ftB52,%ftB53,%ftB54,%ftB55,%ftB56,%ftB57,%ftB58,%ftB59,%ftB60,%ftB61,%ftB62,%ftB63}, %rd_ta, %rd_tb, 1, 1, 1;
    wgmma.commit_group.sync.aligned;
    wgmma.wait_group.sync.aligned 1;
    fma.rn.f32 %fa0,%ftA0,%fsc0A,%fa0; fma.rn.f32 %fa1,%ftA1,%fsc0A,%fa1; fma.rn.f32 %fa2,%ftA2,%fsc1A,%fa2; fma.rn.f32 %fa3,%ftA3,%fsc1A,%fa3;
    fma.rn.f32 %fa4,%ftA4,%fsc0A,%fa4; fma.rn.f32 %fa5,%ftA5,%fsc0A,%fa5; fma.rn.f32 %fa6,%ftA6,%fsc1A,%fa6; fma.rn.f32 %fa7,%ftA7,%fsc1A,%fa7;
    fma.rn.f32 %fa8,%ftA8,%fsc0A,%fa8; fma.rn.f32 %fa9,%ftA9,%fsc0A,%fa9; fma.rn.f32 %fa10,%ftA10,%fsc1A,%fa10; fma.rn.f32 %fa11,%ftA11,%fsc1A,%fa11;
    fma.rn.f32 %fa12,%ftA12,%fsc0A,%fa12; fma.rn.f32 %fa13,%ftA13,%fsc0A,%fa13; fma.rn.f32 %fa14,%ftA14,%fsc1A,%fa14; fma.rn.f32 %fa15,%ftA15,%fsc1A,%fa15;
    fma.rn.f32 %fa16,%ftA16,%fsc0A,%fa16; fma.rn.f32 %fa17,%ftA17,%fsc0A,%fa17; fma.rn.f32 %fa18,%ftA18,%fsc1A,%fa18; fma.rn.f32 %fa19,%ftA19,%fsc1A,%fa19;
    fma.rn.f32 %fa20,%ftA20,%fsc0A,%fa20; fma.rn.f32 %fa21,%ftA21,%fsc0A,%fa21; fma.rn.f32 %fa22,%ftA22,%fsc1A,%fa22; fma.rn.f32 %fa23,%ftA23,%fsc1A,%fa23;
    fma.rn.f32 %fa24,%ftA24,%fsc0A,%fa24; fma.rn.f32 %fa25,%ftA25,%fsc0A,%fa25; fma.rn.f32 %fa26,%ftA26,%fsc1A,%fa26; fma.rn.f32 %fa27,%ftA27,%fsc1A,%fa27;
    fma.rn.f32 %fa28,%ftA28,%fsc0A,%fa28; fma.rn.f32 %fa29,%ftA29,%fsc0A,%fa29; fma.rn.f32 %fa30,%ftA30,%fsc1A,%fa30; fma.rn.f32 %fa31,%ftA31,%fsc1A,%fa31;
    fma.rn.f32 %fa32,%ftA32,%fsc0A,%fa32; fma.rn.f32 %fa33,%ftA33,%fsc0A,%fa33; fma.rn.f32 %fa34,%ftA34,%fsc1A,%fa34; fma.rn.f32 %fa35,%ftA35,%fsc1A,%fa35;
    fma.rn.f32 %fa36,%ftA36,%fsc0A,%fa36; fma.rn.f32 %fa37,%ftA37,%fsc0A,%fa37; fma.rn.f32 %fa38,%ftA38,%fsc1A,%fa38; fma.rn.f32 %fa39,%ftA39,%fsc1A,%fa39;
    fma.rn.f32 %fa40,%ftA40,%fsc0A,%fa40; fma.rn.f32 %fa41,%ftA41,%fsc0A,%fa41; fma.rn.f32 %fa42,%ftA42,%fsc1A,%fa42; fma.rn.f32 %fa43,%ftA43,%fsc1A,%fa43;
    fma.rn.f32 %fa44,%ftA44,%fsc0A,%fa44; fma.rn.f32 %fa45,%ftA45,%fsc0A,%fa45; fma.rn.f32 %fa46,%ftA46,%fsc1A,%fa46; fma.rn.f32 %fa47,%ftA47,%fsc1A,%fa47;
    fma.rn.f32 %fa48,%ftA48,%fsc0A,%fa48; fma.rn.f32 %fa49,%ftA49,%fsc0A,%fa49; fma.rn.f32 %fa50,%ftA50,%fsc1A,%fa50; fma.rn.f32 %fa51,%ftA51,%fsc1A,%fa51;
    fma.rn.f32 %fa52,%ftA52,%fsc0A,%fa52; fma.rn.f32 %fa53,%ftA53,%fsc0A,%fa53; fma.rn.f32 %fa54,%ftA54,%fsc1A,%fa54; fma.rn.f32 %fa55,%ftA55,%fsc1A,%fa55;
    fma.rn.f32 %fa56,%ftA56,%fsc0A,%fa56; fma.rn.f32 %fa57,%ftA57,%fsc0A,%fa57; fma.rn.f32 %fa58,%ftA58,%fsc1A,%fa58; fma.rn.f32 %fa59,%ftA59,%fsc1A,%fa59;
    fma.rn.f32 %fa60,%ftA60,%fsc0A,%fa60; fma.rn.f32 %fa61,%ftA61,%fsc0A,%fa61; fma.rn.f32 %fa62,%ftA62,%fsc1A,%fa62; fma.rn.f32 %fa63,%ftA63,%fsc1A,%fa63;
    ld.global.nc.f32 %fws,[%rd8]; add.u64 %rd8,%rd8,4;
    ld.global.f32 %fxs0,[%rd_xs0]; add.u64 %rd_xs0,%rd_xs0,4;
    ld.global.f32 %fxs1,[%rd_xs1]; add.u64 %rd_xs1,%rd_xs1,4;
    mul.rn.f32 %fsc0B,%fxs0,%fws; mul.rn.f32 %fsc1B,%fxs1,%fws;
    bar.sync 0;
    add.u32 %r30,%r28,3; setp.lt.u32 %p7,%r30,%r15; @!%p7 bra L_O_NP;
    shl.b32 %r40, %r43, 15; cvt.u64.u32 %rd14, %r40; add.u64 %rd_kbb, %rd_kbb, 128;
    add.u64 %rd10, %rd_sx0, %rd14; add.u64 %rd11, %rd_sw0, %rd14;
    add.u64 %rd12, %rd_w0, %rd_kbb; cp.async.cg.shared.global [%rd11 + 0], [%rd12], 16;
    add.u64 %rd12, %rd12, %rd_ws16; cp.async.cg.shared.global [%rd11 + 2048], [%rd12], 16;
    add.u64 %rd12, %rd12, %rd_ws16; cp.async.cg.shared.global [%rd11 + 4096], [%rd12], 16;
    add.u64 %rd12, %rd12, %rd_ws16; cp.async.cg.shared.global [%rd11 + 6144], [%rd12], 16;
    add.u64 %rd13, %rd_x0, %rd_kbb; cp.async.cg.shared.global [%rd10 + 0], [%rd13], 16;
    add.u64 %rd13, %rd_x1, %rd_kbb; cp.async.cg.shared.global [%rd10 + 2048], [%rd13], 16;
    add.u64 %rd13, %rd_x2, %rd_kbb; cp.async.cg.shared.global [%rd10 + 4096], [%rd13], 16;
    add.u64 %rd13, %rd_x3, %rd_kbb; cp.async.cg.shared.global [%rd10 + 6144], [%rd13], 16;
    cp.async.commit_group;
L_O_NP:
    add.u32 %r28,%r28,1; add.u32 %r42,%r42,1; and.b32 %r42,%r42,3; add.u32 %r43,%r43,1; and.b32 %r43,%r43,3;
    setp.ge.u32 %p2,%r28,%r15; @%p2 bra L_TAIL_B;

    add.u32 %r30,%r28,2; setp.lt.u32 %p7,%r30,%r15; @%p7 bra L_E_W2;
    add.u32 %r30,%r28,1; setp.lt.u32 %p7,%r30,%r15; @%p7 bra L_E_W1;
    cp.async.wait_group 0; bra L_E_S;
L_E_W2: cp.async.wait_group 2; bra L_E_S;
L_E_W1: cp.async.wait_group 1;
L_E_S:
    bar.sync 0; fence.proxy.async.shared::cta;
    shl.b32 %r40,%r42,11; cvt.u64.u32 %rd14,%r40; add.u64 %rd15,%rd_da0,%rd14;
    add.u64 %rd_da,%rd15,%rd18; add.u64 %rd_db,%rd15,1024;
    wgmma.fence.sync.aligned;
    wgmma.mma_async.sync.aligned.m64n128k32.f32.e4m3.e4m3 {%ftA0,%ftA1,%ftA2,%ftA3,%ftA4,%ftA5,%ftA6,%ftA7,%ftA8,%ftA9,%ftA10,%ftA11,%ftA12,%ftA13,%ftA14,%ftA15,%ftA16,%ftA17,%ftA18,%ftA19,%ftA20,%ftA21,%ftA22,%ftA23,%ftA24,%ftA25,%ftA26,%ftA27,%ftA28,%ftA29,%ftA30,%ftA31,%ftA32,%ftA33,%ftA34,%ftA35,%ftA36,%ftA37,%ftA38,%ftA39,%ftA40,%ftA41,%ftA42,%ftA43,%ftA44,%ftA45,%ftA46,%ftA47,%ftA48,%ftA49,%ftA50,%ftA51,%ftA52,%ftA53,%ftA54,%ftA55,%ftA56,%ftA57,%ftA58,%ftA59,%ftA60,%ftA61,%ftA62,%ftA63}, %rd_da, %rd_db, 0, 1, 1;
    add.u64 %rd_ta, %rd_da, 2; add.u64 %rd_tb, %rd_db, 2;
    wgmma.mma_async.sync.aligned.m64n128k32.f32.e4m3.e4m3 {%ftA0,%ftA1,%ftA2,%ftA3,%ftA4,%ftA5,%ftA6,%ftA7,%ftA8,%ftA9,%ftA10,%ftA11,%ftA12,%ftA13,%ftA14,%ftA15,%ftA16,%ftA17,%ftA18,%ftA19,%ftA20,%ftA21,%ftA22,%ftA23,%ftA24,%ftA25,%ftA26,%ftA27,%ftA28,%ftA29,%ftA30,%ftA31,%ftA32,%ftA33,%ftA34,%ftA35,%ftA36,%ftA37,%ftA38,%ftA39,%ftA40,%ftA41,%ftA42,%ftA43,%ftA44,%ftA45,%ftA46,%ftA47,%ftA48,%ftA49,%ftA50,%ftA51,%ftA52,%ftA53,%ftA54,%ftA55,%ftA56,%ftA57,%ftA58,%ftA59,%ftA60,%ftA61,%ftA62,%ftA63}, %rd_ta, %rd_tb, 1, 1, 1;
    add.u64 %rd_ta, %rd_da, 4; add.u64 %rd_tb, %rd_db, 4;
    wgmma.mma_async.sync.aligned.m64n128k32.f32.e4m3.e4m3 {%ftA0,%ftA1,%ftA2,%ftA3,%ftA4,%ftA5,%ftA6,%ftA7,%ftA8,%ftA9,%ftA10,%ftA11,%ftA12,%ftA13,%ftA14,%ftA15,%ftA16,%ftA17,%ftA18,%ftA19,%ftA20,%ftA21,%ftA22,%ftA23,%ftA24,%ftA25,%ftA26,%ftA27,%ftA28,%ftA29,%ftA30,%ftA31,%ftA32,%ftA33,%ftA34,%ftA35,%ftA36,%ftA37,%ftA38,%ftA39,%ftA40,%ftA41,%ftA42,%ftA43,%ftA44,%ftA45,%ftA46,%ftA47,%ftA48,%ftA49,%ftA50,%ftA51,%ftA52,%ftA53,%ftA54,%ftA55,%ftA56,%ftA57,%ftA58,%ftA59,%ftA60,%ftA61,%ftA62,%ftA63}, %rd_ta, %rd_tb, 1, 1, 1;
    add.u64 %rd_ta, %rd_da, 6; add.u64 %rd_tb, %rd_db, 6;
    wgmma.mma_async.sync.aligned.m64n128k32.f32.e4m3.e4m3 {%ftA0,%ftA1,%ftA2,%ftA3,%ftA4,%ftA5,%ftA6,%ftA7,%ftA8,%ftA9,%ftA10,%ftA11,%ftA12,%ftA13,%ftA14,%ftA15,%ftA16,%ftA17,%ftA18,%ftA19,%ftA20,%ftA21,%ftA22,%ftA23,%ftA24,%ftA25,%ftA26,%ftA27,%ftA28,%ftA29,%ftA30,%ftA31,%ftA32,%ftA33,%ftA34,%ftA35,%ftA36,%ftA37,%ftA38,%ftA39,%ftA40,%ftA41,%ftA42,%ftA43,%ftA44,%ftA45,%ftA46,%ftA47,%ftA48,%ftA49,%ftA50,%ftA51,%ftA52,%ftA53,%ftA54,%ftA55,%ftA56,%ftA57,%ftA58,%ftA59,%ftA60,%ftA61,%ftA62,%ftA63}, %rd_ta, %rd_tb, 1, 1, 1;
    wgmma.commit_group.sync.aligned;
    wgmma.wait_group.sync.aligned 1;
    fma.rn.f32 %fa0,%ftB0,%fsc0B,%fa0; fma.rn.f32 %fa1,%ftB1,%fsc0B,%fa1; fma.rn.f32 %fa2,%ftB2,%fsc1B,%fa2; fma.rn.f32 %fa3,%ftB3,%fsc1B,%fa3;
    fma.rn.f32 %fa4,%ftB4,%fsc0B,%fa4; fma.rn.f32 %fa5,%ftB5,%fsc0B,%fa5; fma.rn.f32 %fa6,%ftB6,%fsc1B,%fa6; fma.rn.f32 %fa7,%ftB7,%fsc1B,%fa7;
    fma.rn.f32 %fa8,%ftB8,%fsc0B,%fa8; fma.rn.f32 %fa9,%ftB9,%fsc0B,%fa9; fma.rn.f32 %fa10,%ftB10,%fsc1B,%fa10; fma.rn.f32 %fa11,%ftB11,%fsc1B,%fa11;
    fma.rn.f32 %fa12,%ftB12,%fsc0B,%fa12; fma.rn.f32 %fa13,%ftB13,%fsc0B,%fa13; fma.rn.f32 %fa14,%ftB14,%fsc1B,%fa14; fma.rn.f32 %fa15,%ftB15,%fsc1B,%fa15;
    fma.rn.f32 %fa16,%ftB16,%fsc0B,%fa16; fma.rn.f32 %fa17,%ftB17,%fsc0B,%fa17; fma.rn.f32 %fa18,%ftB18,%fsc1B,%fa18; fma.rn.f32 %fa19,%ftB19,%fsc1B,%fa19;
    fma.rn.f32 %fa20,%ftB20,%fsc0B,%fa20; fma.rn.f32 %fa21,%ftB21,%fsc0B,%fa21; fma.rn.f32 %fa22,%ftB22,%fsc1B,%fa22; fma.rn.f32 %fa23,%ftB23,%fsc1B,%fa23;
    fma.rn.f32 %fa24,%ftB24,%fsc0B,%fa24; fma.rn.f32 %fa25,%ftB25,%fsc0B,%fa25; fma.rn.f32 %fa26,%ftB26,%fsc1B,%fa26; fma.rn.f32 %fa27,%ftB27,%fsc1B,%fa27;
    fma.rn.f32 %fa28,%ftB28,%fsc0B,%fa28; fma.rn.f32 %fa29,%ftB29,%fsc0B,%fa29; fma.rn.f32 %fa30,%ftB30,%fsc1B,%fa30; fma.rn.f32 %fa31,%ftB31,%fsc1B,%fa31;
    fma.rn.f32 %fa32,%ftB32,%fsc0B,%fa32; fma.rn.f32 %fa33,%ftB33,%fsc0B,%fa33; fma.rn.f32 %fa34,%ftB34,%fsc1B,%fa34; fma.rn.f32 %fa35,%ftB35,%fsc1B,%fa35;
    fma.rn.f32 %fa36,%ftB36,%fsc0B,%fa36; fma.rn.f32 %fa37,%ftB37,%fsc0B,%fa37; fma.rn.f32 %fa38,%ftB38,%fsc1B,%fa38; fma.rn.f32 %fa39,%ftB39,%fsc1B,%fa39;
    fma.rn.f32 %fa40,%ftB40,%fsc0B,%fa40; fma.rn.f32 %fa41,%ftB41,%fsc0B,%fa41; fma.rn.f32 %fa42,%ftB42,%fsc1B,%fa42; fma.rn.f32 %fa43,%ftB43,%fsc1B,%fa43;
    fma.rn.f32 %fa44,%ftB44,%fsc0B,%fa44; fma.rn.f32 %fa45,%ftB45,%fsc0B,%fa45; fma.rn.f32 %fa46,%ftB46,%fsc1B,%fa46; fma.rn.f32 %fa47,%ftB47,%fsc1B,%fa47;
    fma.rn.f32 %fa48,%ftB48,%fsc0B,%fa48; fma.rn.f32 %fa49,%ftB49,%fsc0B,%fa49; fma.rn.f32 %fa50,%ftB50,%fsc1B,%fa50; fma.rn.f32 %fa51,%ftB51,%fsc1B,%fa51;
    fma.rn.f32 %fa52,%ftB52,%fsc0B,%fa52; fma.rn.f32 %fa53,%ftB53,%fsc0B,%fa53; fma.rn.f32 %fa54,%ftB54,%fsc1B,%fa54; fma.rn.f32 %fa55,%ftB55,%fsc1B,%fa55;
    fma.rn.f32 %fa56,%ftB56,%fsc0B,%fa56; fma.rn.f32 %fa57,%ftB57,%fsc0B,%fa57; fma.rn.f32 %fa58,%ftB58,%fsc1B,%fa58; fma.rn.f32 %fa59,%ftB59,%fsc1B,%fa59;
    fma.rn.f32 %fa60,%ftB60,%fsc0B,%fa60; fma.rn.f32 %fa61,%ftB61,%fsc0B,%fa61; fma.rn.f32 %fa62,%ftB62,%fsc1B,%fa62; fma.rn.f32 %fa63,%ftB63,%fsc1B,%fa63;
    ld.global.nc.f32 %fws,[%rd8]; add.u64 %rd8,%rd8,4;
    ld.global.f32 %fxs0,[%rd_xs0]; add.u64 %rd_xs0,%rd_xs0,4;
    ld.global.f32 %fxs1,[%rd_xs1]; add.u64 %rd_xs1,%rd_xs1,4;
    mul.rn.f32 %fsc0A,%fxs0,%fws; mul.rn.f32 %fsc1A,%fxs1,%fws;
    bar.sync 0;
    add.u32 %r30,%r28,3; setp.lt.u32 %p7,%r30,%r15; @!%p7 bra L_E_NP;
    shl.b32 %r40, %r43, 15; cvt.u64.u32 %rd14, %r40; add.u64 %rd_kbb, %rd_kbb, 128;
    add.u64 %rd10, %rd_sx0, %rd14; add.u64 %rd11, %rd_sw0, %rd14;
    add.u64 %rd12, %rd_w0, %rd_kbb; cp.async.cg.shared.global [%rd11 + 0], [%rd12], 16;
    add.u64 %rd12, %rd12, %rd_ws16; cp.async.cg.shared.global [%rd11 + 2048], [%rd12], 16;
    add.u64 %rd12, %rd12, %rd_ws16; cp.async.cg.shared.global [%rd11 + 4096], [%rd12], 16;
    add.u64 %rd12, %rd12, %rd_ws16; cp.async.cg.shared.global [%rd11 + 6144], [%rd12], 16;
    add.u64 %rd13, %rd_x0, %rd_kbb; cp.async.cg.shared.global [%rd10 + 0], [%rd13], 16;
    add.u64 %rd13, %rd_x1, %rd_kbb; cp.async.cg.shared.global [%rd10 + 2048], [%rd13], 16;
    add.u64 %rd13, %rd_x2, %rd_kbb; cp.async.cg.shared.global [%rd10 + 4096], [%rd13], 16;
    add.u64 %rd13, %rd_x3, %rd_kbb; cp.async.cg.shared.global [%rd10 + 6144], [%rd13], 16;
    cp.async.commit_group;
L_E_NP:
    add.u32 %r28,%r28,1; add.u32 %r42,%r42,1; and.b32 %r42,%r42,3; add.u32 %r43,%r43,1; and.b32 %r43,%r43,3;
    setp.lt.u32 %p2,%r28,%r15; @%p2 bra L_PP_LP;

L_TAIL_A:
    wgmma.wait_group.sync.aligned 0;
    fma.rn.f32 %fa0,%ftA0,%fsc0A,%fa0; fma.rn.f32 %fa1,%ftA1,%fsc0A,%fa1; fma.rn.f32 %fa2,%ftA2,%fsc1A,%fa2; fma.rn.f32 %fa3,%ftA3,%fsc1A,%fa3;
    fma.rn.f32 %fa4,%ftA4,%fsc0A,%fa4; fma.rn.f32 %fa5,%ftA5,%fsc0A,%fa5; fma.rn.f32 %fa6,%ftA6,%fsc1A,%fa6; fma.rn.f32 %fa7,%ftA7,%fsc1A,%fa7;
    fma.rn.f32 %fa8,%ftA8,%fsc0A,%fa8; fma.rn.f32 %fa9,%ftA9,%fsc0A,%fa9; fma.rn.f32 %fa10,%ftA10,%fsc1A,%fa10; fma.rn.f32 %fa11,%ftA11,%fsc1A,%fa11;
    fma.rn.f32 %fa12,%ftA12,%fsc0A,%fa12; fma.rn.f32 %fa13,%ftA13,%fsc0A,%fa13; fma.rn.f32 %fa14,%ftA14,%fsc1A,%fa14; fma.rn.f32 %fa15,%ftA15,%fsc1A,%fa15;
    fma.rn.f32 %fa16,%ftA16,%fsc0A,%fa16; fma.rn.f32 %fa17,%ftA17,%fsc0A,%fa17; fma.rn.f32 %fa18,%ftA18,%fsc1A,%fa18; fma.rn.f32 %fa19,%ftA19,%fsc1A,%fa19;
    fma.rn.f32 %fa20,%ftA20,%fsc0A,%fa20; fma.rn.f32 %fa21,%ftA21,%fsc0A,%fa21; fma.rn.f32 %fa22,%ftA22,%fsc1A,%fa22; fma.rn.f32 %fa23,%ftA23,%fsc1A,%fa23;
    fma.rn.f32 %fa24,%ftA24,%fsc0A,%fa24; fma.rn.f32 %fa25,%ftA25,%fsc0A,%fa25; fma.rn.f32 %fa26,%ftA26,%fsc1A,%fa26; fma.rn.f32 %fa27,%ftA27,%fsc1A,%fa27;
    fma.rn.f32 %fa28,%ftA28,%fsc0A,%fa28; fma.rn.f32 %fa29,%ftA29,%fsc0A,%fa29; fma.rn.f32 %fa30,%ftA30,%fsc1A,%fa30; fma.rn.f32 %fa31,%ftA31,%fsc1A,%fa31;
    fma.rn.f32 %fa32,%ftA32,%fsc0A,%fa32; fma.rn.f32 %fa33,%ftA33,%fsc0A,%fa33; fma.rn.f32 %fa34,%ftA34,%fsc1A,%fa34; fma.rn.f32 %fa35,%ftA35,%fsc1A,%fa35;
    fma.rn.f32 %fa36,%ftA36,%fsc0A,%fa36; fma.rn.f32 %fa37,%ftA37,%fsc0A,%fa37; fma.rn.f32 %fa38,%ftA38,%fsc1A,%fa38; fma.rn.f32 %fa39,%ftA39,%fsc1A,%fa39;
    fma.rn.f32 %fa40,%ftA40,%fsc0A,%fa40; fma.rn.f32 %fa41,%ftA41,%fsc0A,%fa41; fma.rn.f32 %fa42,%ftA42,%fsc1A,%fa42; fma.rn.f32 %fa43,%ftA43,%fsc1A,%fa43;
    fma.rn.f32 %fa44,%ftA44,%fsc0A,%fa44; fma.rn.f32 %fa45,%ftA45,%fsc0A,%fa45; fma.rn.f32 %fa46,%ftA46,%fsc1A,%fa46; fma.rn.f32 %fa47,%ftA47,%fsc1A,%fa47;
    fma.rn.f32 %fa48,%ftA48,%fsc0A,%fa48; fma.rn.f32 %fa49,%ftA49,%fsc0A,%fa49; fma.rn.f32 %fa50,%ftA50,%fsc1A,%fa50; fma.rn.f32 %fa51,%ftA51,%fsc1A,%fa51;
    fma.rn.f32 %fa52,%ftA52,%fsc0A,%fa52; fma.rn.f32 %fa53,%ftA53,%fsc0A,%fa53; fma.rn.f32 %fa54,%ftA54,%fsc1A,%fa54; fma.rn.f32 %fa55,%ftA55,%fsc1A,%fa55;
    fma.rn.f32 %fa56,%ftA56,%fsc0A,%fa56; fma.rn.f32 %fa57,%ftA57,%fsc0A,%fa57; fma.rn.f32 %fa58,%ftA58,%fsc1A,%fa58; fma.rn.f32 %fa59,%ftA59,%fsc1A,%fa59;
    fma.rn.f32 %fa60,%ftA60,%fsc0A,%fa60; fma.rn.f32 %fa61,%ftA61,%fsc0A,%fa61; fma.rn.f32 %fa62,%ftA62,%fsc1A,%fa62; fma.rn.f32 %fa63,%ftA63,%fsc1A,%fa63;
    bra L_EPI;
L_TAIL_B:
    wgmma.wait_group.sync.aligned 0;
    fma.rn.f32 %fa0,%ftB0,%fsc0B,%fa0; fma.rn.f32 %fa1,%ftB1,%fsc0B,%fa1; fma.rn.f32 %fa2,%ftB2,%fsc1B,%fa2; fma.rn.f32 %fa3,%ftB3,%fsc1B,%fa3;
    fma.rn.f32 %fa4,%ftB4,%fsc0B,%fa4; fma.rn.f32 %fa5,%ftB5,%fsc0B,%fa5; fma.rn.f32 %fa6,%ftB6,%fsc1B,%fa6; fma.rn.f32 %fa7,%ftB7,%fsc1B,%fa7;
    fma.rn.f32 %fa8,%ftB8,%fsc0B,%fa8; fma.rn.f32 %fa9,%ftB9,%fsc0B,%fa9; fma.rn.f32 %fa10,%ftB10,%fsc1B,%fa10; fma.rn.f32 %fa11,%ftB11,%fsc1B,%fa11;
    fma.rn.f32 %fa12,%ftB12,%fsc0B,%fa12; fma.rn.f32 %fa13,%ftB13,%fsc0B,%fa13; fma.rn.f32 %fa14,%ftB14,%fsc1B,%fa14; fma.rn.f32 %fa15,%ftB15,%fsc1B,%fa15;
    fma.rn.f32 %fa16,%ftB16,%fsc0B,%fa16; fma.rn.f32 %fa17,%ftB17,%fsc0B,%fa17; fma.rn.f32 %fa18,%ftB18,%fsc1B,%fa18; fma.rn.f32 %fa19,%ftB19,%fsc1B,%fa19;
    fma.rn.f32 %fa20,%ftB20,%fsc0B,%fa20; fma.rn.f32 %fa21,%ftB21,%fsc0B,%fa21; fma.rn.f32 %fa22,%ftB22,%fsc1B,%fa22; fma.rn.f32 %fa23,%ftB23,%fsc1B,%fa23;
    fma.rn.f32 %fa24,%ftB24,%fsc0B,%fa24; fma.rn.f32 %fa25,%ftB25,%fsc0B,%fa25; fma.rn.f32 %fa26,%ftB26,%fsc1B,%fa26; fma.rn.f32 %fa27,%ftB27,%fsc1B,%fa27;
    fma.rn.f32 %fa28,%ftB28,%fsc0B,%fa28; fma.rn.f32 %fa29,%ftB29,%fsc0B,%fa29; fma.rn.f32 %fa30,%ftB30,%fsc1B,%fa30; fma.rn.f32 %fa31,%ftB31,%fsc1B,%fa31;
    fma.rn.f32 %fa32,%ftB32,%fsc0B,%fa32; fma.rn.f32 %fa33,%ftB33,%fsc0B,%fa33; fma.rn.f32 %fa34,%ftB34,%fsc1B,%fa34; fma.rn.f32 %fa35,%ftB35,%fsc1B,%fa35;
    fma.rn.f32 %fa36,%ftB36,%fsc0B,%fa36; fma.rn.f32 %fa37,%ftB37,%fsc0B,%fa37; fma.rn.f32 %fa38,%ftB38,%fsc1B,%fa38; fma.rn.f32 %fa39,%ftB39,%fsc1B,%fa39;
    fma.rn.f32 %fa40,%ftB40,%fsc0B,%fa40; fma.rn.f32 %fa41,%ftB41,%fsc0B,%fa41; fma.rn.f32 %fa42,%ftB42,%fsc1B,%fa42; fma.rn.f32 %fa43,%ftB43,%fsc1B,%fa43;
    fma.rn.f32 %fa44,%ftB44,%fsc0B,%fa44; fma.rn.f32 %fa45,%ftB45,%fsc0B,%fa45; fma.rn.f32 %fa46,%ftB46,%fsc1B,%fa46; fma.rn.f32 %fa47,%ftB47,%fsc1B,%fa47;
    fma.rn.f32 %fa48,%ftB48,%fsc0B,%fa48; fma.rn.f32 %fa49,%ftB49,%fsc0B,%fa49; fma.rn.f32 %fa50,%ftB50,%fsc1B,%fa50; fma.rn.f32 %fa51,%ftB51,%fsc1B,%fa51;
    fma.rn.f32 %fa52,%ftB52,%fsc0B,%fa52; fma.rn.f32 %fa53,%ftB53,%fsc0B,%fa53; fma.rn.f32 %fa54,%ftB54,%fsc1B,%fa54; fma.rn.f32 %fa55,%ftB55,%fsc1B,%fa55;
    fma.rn.f32 %fa56,%ftB56,%fsc0B,%fa56; fma.rn.f32 %fa57,%ftB57,%fsc0B,%fa57; fma.rn.f32 %fa58,%ftB58,%fsc1B,%fa58; fma.rn.f32 %fa59,%ftB59,%fsc1B,%fa59;
    fma.rn.f32 %fa60,%ftB60,%fsc0B,%fa60; fma.rn.f32 %fa61,%ftB61,%fsc0B,%fa61; fma.rn.f32 %fa62,%ftB62,%fsc1B,%fa62; fma.rn.f32 %fa63,%ftB63,%fsc1B,%fa63;
L_EPI:
    ld.param.u64 %rd4,[p_out]; ld.param.u64 %rd5,[p_accum_scale];
    shl.b32 %r26,%r5,1; add.u32 %r26,%r6,%r26; cvt.u64.u32 %rd12,%r26;
    mul.wide.u32 %rd_o0,%r23,%r11; add.u64 %rd_o0,%rd_o0,%rd12; shl.b64 %rd_o0,%rd_o0,2; add.u64 %rd_o0,%rd4,%rd_o0;
    mul.wide.u32 %rd_o1,%r24,%r11; add.u64 %rd_o1,%rd_o1,%rd12; shl.b64 %rd_o1,%rd_o1,2; add.u64 %rd_o1,%rd4,%rd_o1;
    setp.ne.u64 %p3,%rd5,0; mov.f32 %fas,0.0; @%p3 ld.global.nc.f32 %fas,[%rd5];
    and.pred %p4,%p0,%p3; and.pred %p5,%p1,%p3;
    @%p4 ld.global.v2.f32 {%fp0,%fp1},[%rd_o0+0]; @%p4 fma.rn.f32 %fa0,%fa0,%fas,%fp0; @%p4 fma.rn.f32 %fa1,%fa1,%fas,%fp1; @%p0 st.global.v2.f32 [%rd_o0+0],{%fa0,%fa1};
    @%p5 ld.global.v2.f32 {%fp0,%fp1},[%rd_o1+0]; @%p5 fma.rn.f32 %fa2,%fa2,%fas,%fp0; @%p5 fma.rn.f32 %fa3,%fa3,%fas,%fp1; @%p1 st.global.v2.f32 [%rd_o1+0],{%fa2,%fa3};
    @%p4 ld.global.v2.f32 {%fp0,%fp1},[%rd_o0+32]; @%p4 fma.rn.f32 %fa4,%fa4,%fas,%fp0; @%p4 fma.rn.f32 %fa5,%fa5,%fas,%fp1; @%p0 st.global.v2.f32 [%rd_o0+32],{%fa4,%fa5};
    @%p5 ld.global.v2.f32 {%fp0,%fp1},[%rd_o1+32]; @%p5 fma.rn.f32 %fa6,%fa6,%fas,%fp0; @%p5 fma.rn.f32 %fa7,%fa7,%fas,%fp1; @%p1 st.global.v2.f32 [%rd_o1+32],{%fa6,%fa7};
    @%p4 ld.global.v2.f32 {%fp0,%fp1},[%rd_o0+64]; @%p4 fma.rn.f32 %fa8,%fa8,%fas,%fp0; @%p4 fma.rn.f32 %fa9,%fa9,%fas,%fp1; @%p0 st.global.v2.f32 [%rd_o0+64],{%fa8,%fa9};
    @%p5 ld.global.v2.f32 {%fp0,%fp1},[%rd_o1+64]; @%p5 fma.rn.f32 %fa10,%fa10,%fas,%fp0; @%p5 fma.rn.f32 %fa11,%fa11,%fas,%fp1; @%p1 st.global.v2.f32 [%rd_o1+64],{%fa10,%fa11};
    @%p4 ld.global.v2.f32 {%fp0,%fp1},[%rd_o0+96]; @%p4 fma.rn.f32 %fa12,%fa12,%fas,%fp0; @%p4 fma.rn.f32 %fa13,%fa13,%fas,%fp1; @%p0 st.global.v2.f32 [%rd_o0+96],{%fa12,%fa13};
    @%p5 ld.global.v2.f32 {%fp0,%fp1},[%rd_o1+96]; @%p5 fma.rn.f32 %fa14,%fa14,%fas,%fp0; @%p5 fma.rn.f32 %fa15,%fa15,%fas,%fp1; @%p1 st.global.v2.f32 [%rd_o1+96],{%fa14,%fa15};
    @%p4 ld.global.v2.f32 {%fp0,%fp1},[%rd_o0+128]; @%p4 fma.rn.f32 %fa16,%fa16,%fas,%fp0; @%p4 fma.rn.f32 %fa17,%fa17,%fas,%fp1; @%p0 st.global.v2.f32 [%rd_o0+128],{%fa16,%fa17};
    @%p5 ld.global.v2.f32 {%fp0,%fp1},[%rd_o1+128]; @%p5 fma.rn.f32 %fa18,%fa18,%fas,%fp0; @%p5 fma.rn.f32 %fa19,%fa19,%fas,%fp1; @%p1 st.global.v2.f32 [%rd_o1+128],{%fa18,%fa19};
    @%p4 ld.global.v2.f32 {%fp0,%fp1},[%rd_o0+160]; @%p4 fma.rn.f32 %fa20,%fa20,%fas,%fp0; @%p4 fma.rn.f32 %fa21,%fa21,%fas,%fp1; @%p0 st.global.v2.f32 [%rd_o0+160],{%fa20,%fa21};
    @%p5 ld.global.v2.f32 {%fp0,%fp1},[%rd_o1+160]; @%p5 fma.rn.f32 %fa22,%fa22,%fas,%fp0; @%p5 fma.rn.f32 %fa23,%fa23,%fas,%fp1; @%p1 st.global.v2.f32 [%rd_o1+160],{%fa22,%fa23};
    @%p4 ld.global.v2.f32 {%fp0,%fp1},[%rd_o0+192]; @%p4 fma.rn.f32 %fa24,%fa24,%fas,%fp0; @%p4 fma.rn.f32 %fa25,%fa25,%fas,%fp1; @%p0 st.global.v2.f32 [%rd_o0+192],{%fa24,%fa25};
    @%p5 ld.global.v2.f32 {%fp0,%fp1},[%rd_o1+192]; @%p5 fma.rn.f32 %fa26,%fa26,%fas,%fp0; @%p5 fma.rn.f32 %fa27,%fa27,%fas,%fp1; @%p1 st.global.v2.f32 [%rd_o1+192],{%fa26,%fa27};
    @%p4 ld.global.v2.f32 {%fp0,%fp1},[%rd_o0+224]; @%p4 fma.rn.f32 %fa28,%fa28,%fas,%fp0; @%p4 fma.rn.f32 %fa29,%fa29,%fas,%fp1; @%p0 st.global.v2.f32 [%rd_o0+224],{%fa28,%fa29};
    @%p5 ld.global.v2.f32 {%fp0,%fp1},[%rd_o1+224]; @%p5 fma.rn.f32 %fa30,%fa30,%fas,%fp0; @%p5 fma.rn.f32 %fa31,%fa31,%fas,%fp1; @%p1 st.global.v2.f32 [%rd_o1+224],{%fa30,%fa31};
    @%p4 ld.global.v2.f32 {%fp0,%fp1},[%rd_o0+256]; @%p4 fma.rn.f32 %fa32,%fa32,%fas,%fp0; @%p4 fma.rn.f32 %fa33,%fa33,%fas,%fp1; @%p0 st.global.v2.f32 [%rd_o0+256],{%fa32,%fa33};
    @%p5 ld.global.v2.f32 {%fp0,%fp1},[%rd_o1+256]; @%p5 fma.rn.f32 %fa34,%fa34,%fas,%fp0; @%p5 fma.rn.f32 %fa35,%fa35,%fas,%fp1; @%p1 st.global.v2.f32 [%rd_o1+256],{%fa34,%fa35};
    @%p4 ld.global.v2.f32 {%fp0,%fp1},[%rd_o0+288]; @%p4 fma.rn.f32 %fa36,%fa36,%fas,%fp0; @%p4 fma.rn.f32 %fa37,%fa37,%fas,%fp1; @%p0 st.global.v2.f32 [%rd_o0+288],{%fa36,%fa37};
    @%p5 ld.global.v2.f32 {%fp0,%fp1},[%rd_o1+288]; @%p5 fma.rn.f32 %fa38,%fa38,%fas,%fp0; @%p5 fma.rn.f32 %fa39,%fa39,%fas,%fp1; @%p1 st.global.v2.f32 [%rd_o1+288],{%fa38,%fa39};
    @%p4 ld.global.v2.f32 {%fp0,%fp1},[%rd_o0+320]; @%p4 fma.rn.f32 %fa40,%fa40,%fas,%fp0; @%p4 fma.rn.f32 %fa41,%fa41,%fas,%fp1; @%p0 st.global.v2.f32 [%rd_o0+320],{%fa40,%fa41};
    @%p5 ld.global.v2.f32 {%fp0,%fp1},[%rd_o1+320]; @%p5 fma.rn.f32 %fa42,%fa42,%fas,%fp0; @%p5 fma.rn.f32 %fa43,%fa43,%fas,%fp1; @%p1 st.global.v2.f32 [%rd_o1+320],{%fa42,%fa43};
    @%p4 ld.global.v2.f32 {%fp0,%fp1},[%rd_o0+352]; @%p4 fma.rn.f32 %fa44,%fa44,%fas,%fp0; @%p4 fma.rn.f32 %fa45,%fa45,%fas,%fp1; @%p0 st.global.v2.f32 [%rd_o0+352],{%fa44,%fa45};
    @%p5 ld.global.v2.f32 {%fp0,%fp1},[%rd_o1+352]; @%p5 fma.rn.f32 %fa46,%fa46,%fas,%fp0; @%p5 fma.rn.f32 %fa47,%fa47,%fas,%fp1; @%p1 st.global.v2.f32 [%rd_o1+352],{%fa46,%fa47};
    @%p4 ld.global.v2.f32 {%fp0,%fp1},[%rd_o0+384]; @%p4 fma.rn.f32 %fa48,%fa48,%fas,%fp0; @%p4 fma.rn.f32 %fa49,%fa49,%fas,%fp1; @%p0 st.global.v2.f32 [%rd_o0+384],{%fa48,%fa49};
    @%p5 ld.global.v2.f32 {%fp0,%fp1},[%rd_o1+384]; @%p5 fma.rn.f32 %fa50,%fa50,%fas,%fp0; @%p5 fma.rn.f32 %fa51,%fa51,%fas,%fp1; @%p1 st.global.v2.f32 [%rd_o1+384],{%fa50,%fa51};
    @%p4 ld.global.v2.f32 {%fp0,%fp1},[%rd_o0+416]; @%p4 fma.rn.f32 %fa52,%fa52,%fas,%fp0; @%p4 fma.rn.f32 %fa53,%fa53,%fas,%fp1; @%p0 st.global.v2.f32 [%rd_o0+416],{%fa52,%fa53};
    @%p5 ld.global.v2.f32 {%fp0,%fp1},[%rd_o1+416]; @%p5 fma.rn.f32 %fa54,%fa54,%fas,%fp0; @%p5 fma.rn.f32 %fa55,%fa55,%fas,%fp1; @%p1 st.global.v2.f32 [%rd_o1+416],{%fa54,%fa55};
    @%p4 ld.global.v2.f32 {%fp0,%fp1},[%rd_o0+448]; @%p4 fma.rn.f32 %fa56,%fa56,%fas,%fp0; @%p4 fma.rn.f32 %fa57,%fa57,%fas,%fp1; @%p0 st.global.v2.f32 [%rd_o0+448],{%fa56,%fa57};
    @%p5 ld.global.v2.f32 {%fp0,%fp1},[%rd_o1+448]; @%p5 fma.rn.f32 %fa58,%fa58,%fas,%fp0; @%p5 fma.rn.f32 %fa59,%fa59,%fas,%fp1; @%p1 st.global.v2.f32 [%rd_o1+448],{%fa58,%fa59};
    @%p4 ld.global.v2.f32 {%fp0,%fp1},[%rd_o0+480]; @%p4 fma.rn.f32 %fa60,%fa60,%fas,%fp0; @%p4 fma.rn.f32 %fa61,%fa61,%fas,%fp1; @%p0 st.global.v2.f32 [%rd_o0+480],{%fa60,%fa61};
    @%p5 ld.global.v2.f32 {%fp0,%fp1},[%rd_o1+480]; @%p5 fma.rn.f32 %fa62,%fa62,%fas,%fp0; @%p5 fma.rn.f32 %fa63,%fa63,%fas,%fp1; @%p1 st.global.v2.f32 [%rd_o1+480],{%fa62,%fa63};
    ret;
}

// 4. q_blocks_fp8_swiglu_gu_2wg_128x128_3s_pp
//    2-WG BM=128 BN=128 BK=128 3-stage cp.async.cg (147,456 B dyn SMEM) + m64n128k32 G/U + fused SiLU(G)*U -> FP8-b128.
//    Grid = (I/128, ceil(M/128), 1), Block = (256, 1, 1). K % 128 == 0, I % 128 == 0. 0-ULP BI.
.visible .entry q_blocks_fp8_swiglu_gu_2wg_128x128_3s_pp(
    .param .u64 p_xq, .param .u64 p_xs, .param .u64 p_wg, .param .u64 p_gs,
    .param .u64 p_wu, .param .u64 p_us, .param .u64 p_oq, .param .u64 p_os,
    .param .u32 p_M, .param .u32 p_I, .param .u32 p_K
)
.maxntid 256, 1, 1
{
    .reg .pred %p<10>;
    .reg .b16 %u16;
    .reg .u32 %r<46>;
    .reg .u64 %rd<22>, %rd_x0, %rd_x1, %rd_x2, %rd_x3, %rd_wg0, %rd_wu0, %rd_ws16, %rd_sx0, %rd_swG0, %rd_swU0, %rd_kbb;
    .reg .u64 %rd_da0, %rd_da, %rd_dbG, %rd_dbU, %rd_ta, %rd_tb, %rd_xs0, %rd_xs1, %rd_gs, %rd_us, %rd_oq0, %rd_oq1, %rd_os0, %rd_os1, %rd_oq_sm;
    .reg .f32 %fg<64>, %fu<64>, %ft<64>, %fgs, %fus, %fxs0, %fxs1, %fscG0, %fscG1, %fscU0, %fscU1, %fmx0, %fmx1, %finv0, %finv1, %fo;
    ld.param.u64 %rd0,[p_xq]; ld.param.u64 %rd1,[p_xs]; ld.param.u64 %rd2,[p_wg]; ld.param.u64 %rd3,[p_gs];
    ld.param.u64 %rd4,[p_wu]; ld.param.u64 %rd5,[p_us];
    ld.param.u32 %r10,[p_M]; ld.param.u32 %r11,[p_I]; ld.param.u32 %r12,[p_K];
    mov.u32 %r1,%tid.x; shr.u32 %r37,%r1,7; and.b32 %r0,%r1,127;
    shr.u32 %r2,%r0,5; and.b32 %r3,%r0,31; shr.u32 %r4,%r3,2; and.b32 %r5,%r3,3;
    mov.u32 %r28,%nctaid.x; mov.u32 %r29,%nctaid.y; mov.u32 %r30,%ctaid.y; mov.u32 %r31,%ctaid.x;
    mad.lo.u32 %r30,%r30,%r28,%r31; shl.b32 %r31,%r28,3; div.u32 %r32,%r30,%r31; shl.b32 %r33,%r32,3;
    sub.u32 %r34,%r29,%r33; min.u32 %r34,%r34,8; mul.lo.u32 %r35,%r32,%r31; sub.u32 %r30,%r30,%r35;
    rem.u32 %r31,%r30,%r34; add.u32 %r38,%r33,%r31; div.u32 %r6,%r30,%r34;
    shl.b32 %r6,%r6,7; shl.b32 %r38,%r38,7; shl.b32 %r39,%r37,6; add.u32 %r7,%r38,%r39;
    shr.u32 %r15,%r12,7; sub.u32 %r31,%r10,1;
    and.b32 %r16,%r0,7; shr.u32 %r17,%r0,3; and.b32 %r18,%r17,7; xor.b32 %r18,%r16,%r18;
    shl.b32 %r19,%r17,7; shl.b32 %r18,%r18,4; add.u32 %r19,%r19,%r18; shl.b32 %r20,%r16,4; cvt.u64.u32 %rd6,%r20;
    add.u32 %r21,%r7,%r17; min.u32 %r21,%r21,%r31; mul.wide.u32 %rd_x0,%r21,%r12; add.u64 %rd_x0,%rd_x0,%rd6; add.u64 %rd_x0,%rd0,%rd_x0;
    add.u32 %r21,%r7,%r17; add.u32 %r21,%r21,16; min.u32 %r21,%r21,%r31; mul.wide.u32 %rd_x1,%r21,%r12; add.u64 %rd_x1,%rd_x1,%rd6; add.u64 %rd_x1,%rd0,%rd_x1;
    add.u32 %r21,%r7,%r17; add.u32 %r21,%r21,32; min.u32 %r21,%r21,%r31; mul.wide.u32 %rd_x2,%r21,%r12; add.u64 %rd_x2,%rd_x2,%rd6; add.u64 %rd_x2,%rd0,%rd_x2;
    add.u32 %r21,%r7,%r17; add.u32 %r21,%r21,48; min.u32 %r21,%r21,%r31; mul.wide.u32 %rd_x3,%r21,%r12; add.u64 %rd_x3,%rd_x3,%rd6; add.u64 %rd_x3,%rd0,%rd_x3;
    add.u32 %r22,%r6,%r39; add.u32 %r22,%r22,%r17; mul.wide.u32 %rd_wg0,%r22,%r12; add.u64 %rd_wg0,%rd_wg0,%rd6;
    add.u64 %rd_wu0,%rd4,%rd_wg0; add.u64 %rd_wg0,%rd2,%rd_wg0;
    cvt.u64.u32 %rd_ws16,%r12; shl.b64 %rd_ws16,%rd_ws16,4;
    shl.b32 %r23,%r2,4; add.u32 %r23,%r23,%r4; add.u32 %r23,%r7,%r23; add.u32 %r24,%r23,8;
    setp.lt.u32 %p0,%r23,%r10; setp.lt.u32 %p1,%r24,%r10; min.u32 %r32,%r23,%r31; min.u32 %r33,%r24,%r31;
    mul.wide.u32 %rd_xs0,%r32,%r15; shl.b64 %rd_xs0,%rd_xs0,2; add.u64 %rd_xs0,%rd1,%rd_xs0;
    mul.wide.u32 %rd_xs1,%r33,%r15; shl.b64 %rd_xs1,%rd_xs1,2; add.u64 %rd_xs1,%rd1,%rd_xs1;
    shr.u32 %r25,%r6,7; mul.wide.u32 %rd_gs,%r25,%r15; shl.b64 %rd_gs,%rd_gs,2;
    add.u64 %rd_us,%rd5,%rd_gs; add.u64 %rd_gs,%rd3,%rd_gs;
    mov.u64 %rd9,s_dyn; cvt.u64.u32 %rd10,%r19; shl.b32 %r40,%r37,13; cvt.u64.u32 %rd11,%r40;
    add.u64 %rd_sx0,%rd9,%rd10; add.u64 %rd_sx0,%rd_sx0,%rd11; add.u64 %rd_swG0,%rd_sx0,16384; add.u64 %rd_swU0,%rd_sx0,32768;
    and.b64 %rd_da0,%rd9,0x3FFFF; shr.b64 %rd_da0,%rd_da0,4; or.b64 %rd_da0,%rd_da0,0x4000004000010000;
    shl.b32 %r41,%r37,9; cvt.u64.u32 %rd18,%r41;
    mov.f32 %fg0,0.0; mov.f32 %fu0,0.0; mov.f32 %fg1,0.0; mov.f32 %fu1,0.0; mov.f32 %fg2,0.0; mov.f32 %fu2,0.0; mov.f32 %fg3,0.0; mov.f32 %fu3,0.0;
    mov.f32 %fg4,0.0; mov.f32 %fu4,0.0; mov.f32 %fg5,0.0; mov.f32 %fu5,0.0; mov.f32 %fg6,0.0; mov.f32 %fu6,0.0; mov.f32 %fg7,0.0; mov.f32 %fu7,0.0;
    mov.f32 %fg8,0.0; mov.f32 %fu8,0.0; mov.f32 %fg9,0.0; mov.f32 %fu9,0.0; mov.f32 %fg10,0.0; mov.f32 %fu10,0.0; mov.f32 %fg11,0.0; mov.f32 %fu11,0.0;
    mov.f32 %fg12,0.0; mov.f32 %fu12,0.0; mov.f32 %fg13,0.0; mov.f32 %fu13,0.0; mov.f32 %fg14,0.0; mov.f32 %fu14,0.0; mov.f32 %fg15,0.0; mov.f32 %fu15,0.0;
    mov.f32 %fg16,0.0; mov.f32 %fu16,0.0; mov.f32 %fg17,0.0; mov.f32 %fu17,0.0; mov.f32 %fg18,0.0; mov.f32 %fu18,0.0; mov.f32 %fg19,0.0; mov.f32 %fu19,0.0;
    mov.f32 %fg20,0.0; mov.f32 %fu20,0.0; mov.f32 %fg21,0.0; mov.f32 %fu21,0.0; mov.f32 %fg22,0.0; mov.f32 %fu22,0.0; mov.f32 %fg23,0.0; mov.f32 %fu23,0.0;
    mov.f32 %fg24,0.0; mov.f32 %fu24,0.0; mov.f32 %fg25,0.0; mov.f32 %fu25,0.0; mov.f32 %fg26,0.0; mov.f32 %fu26,0.0; mov.f32 %fg27,0.0; mov.f32 %fu27,0.0;
    mov.f32 %fg28,0.0; mov.f32 %fu28,0.0; mov.f32 %fg29,0.0; mov.f32 %fu29,0.0; mov.f32 %fg30,0.0; mov.f32 %fu30,0.0; mov.f32 %fg31,0.0; mov.f32 %fu31,0.0;
    mov.f32 %fg32,0.0; mov.f32 %fu32,0.0; mov.f32 %fg33,0.0; mov.f32 %fu33,0.0; mov.f32 %fg34,0.0; mov.f32 %fu34,0.0; mov.f32 %fg35,0.0; mov.f32 %fu35,0.0;
    mov.f32 %fg36,0.0; mov.f32 %fu36,0.0; mov.f32 %fg37,0.0; mov.f32 %fu37,0.0; mov.f32 %fg38,0.0; mov.f32 %fu38,0.0; mov.f32 %fg39,0.0; mov.f32 %fu39,0.0;
    mov.f32 %fg40,0.0; mov.f32 %fu40,0.0; mov.f32 %fg41,0.0; mov.f32 %fu41,0.0; mov.f32 %fg42,0.0; mov.f32 %fu42,0.0; mov.f32 %fg43,0.0; mov.f32 %fu43,0.0;
    mov.f32 %fg44,0.0; mov.f32 %fu44,0.0; mov.f32 %fg45,0.0; mov.f32 %fu45,0.0; mov.f32 %fg46,0.0; mov.f32 %fu46,0.0; mov.f32 %fg47,0.0; mov.f32 %fu47,0.0;
    mov.f32 %fg48,0.0; mov.f32 %fu48,0.0; mov.f32 %fg49,0.0; mov.f32 %fu49,0.0; mov.f32 %fg50,0.0; mov.f32 %fu50,0.0; mov.f32 %fg51,0.0; mov.f32 %fu51,0.0;
    mov.f32 %fg52,0.0; mov.f32 %fu52,0.0; mov.f32 %fg53,0.0; mov.f32 %fu53,0.0; mov.f32 %fg54,0.0; mov.f32 %fu54,0.0; mov.f32 %fg55,0.0; mov.f32 %fu55,0.0;
    mov.f32 %fg56,0.0; mov.f32 %fu56,0.0; mov.f32 %fg57,0.0; mov.f32 %fu57,0.0; mov.f32 %fg58,0.0; mov.f32 %fu58,0.0; mov.f32 %fg59,0.0; mov.f32 %fu59,0.0;
    mov.f32 %fg60,0.0; mov.f32 %fu60,0.0; mov.f32 %fg61,0.0; mov.f32 %fu61,0.0; mov.f32 %fg62,0.0; mov.f32 %fu62,0.0; mov.f32 %fg63,0.0; mov.f32 %fu63,0.0;
    mov.u64 %rd_kbb, 0;
    add.u64 %rd10, %rd_sx0, 0; add.u64 %rd11, %rd_swG0, 0; add.u64 %rd16, %rd_swU0, 0;
    add.u64 %rd12, %rd_wg0, %rd_kbb; cp.async.cg.shared.global [%rd11 + 0], [%rd12], 16;
    add.u64 %rd12, %rd12, %rd_ws16; cp.async.cg.shared.global [%rd11 + 2048], [%rd12], 16;
    add.u64 %rd12, %rd12, %rd_ws16; cp.async.cg.shared.global [%rd11 + 4096], [%rd12], 16;
    add.u64 %rd12, %rd12, %rd_ws16; cp.async.cg.shared.global [%rd11 + 6144], [%rd12], 16;
    add.u64 %rd12, %rd_wu0, %rd_kbb; cp.async.cg.shared.global [%rd16 + 0], [%rd12], 16;
    add.u64 %rd12, %rd12, %rd_ws16; cp.async.cg.shared.global [%rd16 + 2048], [%rd12], 16;
    add.u64 %rd12, %rd12, %rd_ws16; cp.async.cg.shared.global [%rd16 + 4096], [%rd12], 16;
    add.u64 %rd12, %rd12, %rd_ws16; cp.async.cg.shared.global [%rd16 + 6144], [%rd12], 16;
    add.u64 %rd13, %rd_x0, %rd_kbb; cp.async.cg.shared.global [%rd10 + 0], [%rd13], 16;
    add.u64 %rd13, %rd_x1, %rd_kbb; cp.async.cg.shared.global [%rd10 + 2048], [%rd13], 16;
    add.u64 %rd13, %rd_x2, %rd_kbb; cp.async.cg.shared.global [%rd10 + 4096], [%rd13], 16;
    add.u64 %rd13, %rd_x3, %rd_kbb; cp.async.cg.shared.global [%rd10 + 6144], [%rd13], 16;
    cp.async.commit_group;
    setp.gt.u32 %p5,%r15,1; @!%p5 bra L_SW_LP0;
    mov.u64 %rd_kbb, 128;
    add.u64 %rd10, %rd_sx0, 49152; add.u64 %rd11, %rd_swG0, 49152; add.u64 %rd16, %rd_swU0, 49152;
    add.u64 %rd12, %rd_wg0, %rd_kbb; cp.async.cg.shared.global [%rd11 + 0], [%rd12], 16;
    add.u64 %rd12, %rd12, %rd_ws16; cp.async.cg.shared.global [%rd11 + 2048], [%rd12], 16;
    add.u64 %rd12, %rd12, %rd_ws16; cp.async.cg.shared.global [%rd11 + 4096], [%rd12], 16;
    add.u64 %rd12, %rd12, %rd_ws16; cp.async.cg.shared.global [%rd11 + 6144], [%rd12], 16;
    add.u64 %rd12, %rd_wu0, %rd_kbb; cp.async.cg.shared.global [%rd16 + 0], [%rd12], 16;
    add.u64 %rd12, %rd12, %rd_ws16; cp.async.cg.shared.global [%rd16 + 2048], [%rd12], 16;
    add.u64 %rd12, %rd12, %rd_ws16; cp.async.cg.shared.global [%rd16 + 4096], [%rd12], 16;
    add.u64 %rd12, %rd12, %rd_ws16; cp.async.cg.shared.global [%rd16 + 6144], [%rd12], 16;
    add.u64 %rd13, %rd_x0, %rd_kbb; cp.async.cg.shared.global [%rd10 + 0], [%rd13], 16;
    add.u64 %rd13, %rd_x1, %rd_kbb; cp.async.cg.shared.global [%rd10 + 2048], [%rd13], 16;
    add.u64 %rd13, %rd_x2, %rd_kbb; cp.async.cg.shared.global [%rd10 + 4096], [%rd13], 16;
    add.u64 %rd13, %rd_x3, %rd_kbb; cp.async.cg.shared.global [%rd10 + 6144], [%rd13], 16;
    cp.async.commit_group;
L_SW_LP0:
    mov.u32 %r28,0; mov.u32 %r42,0; mov.u32 %r43,2;
L_SW_LP:
    add.u32 %r30,%r28,1; setp.lt.u32 %p7,%r30,%r15; @%p7 bra L_SW_W1;
    cp.async.wait_group 0; bra L_SW_S;
L_SW_W1: cp.async.wait_group 1;
L_SW_S:
    bar.sync 0; fence.proxy.async.shared::cta;
    mul.lo.u32 %r40,%r42,3072; cvt.u64.u32 %rd14,%r40; add.u64 %rd15,%rd_da0,%rd14;
    add.u64 %rd_da,%rd15,%rd18; add.u64 %rd_dbG,%rd15,1024; add.u64 %rd_dbU,%rd15,2048;
    wgmma.fence.sync.aligned;
    wgmma.mma_async.sync.aligned.m64n128k32.f32.e4m3.e4m3 {%ft0,%ft1,%ft2,%ft3,%ft4,%ft5,%ft6,%ft7,%ft8,%ft9,%ft10,%ft11,%ft12,%ft13,%ft14,%ft15,%ft16,%ft17,%ft18,%ft19,%ft20,%ft21,%ft22,%ft23,%ft24,%ft25,%ft26,%ft27,%ft28,%ft29,%ft30,%ft31,%ft32,%ft33,%ft34,%ft35,%ft36,%ft37,%ft38,%ft39,%ft40,%ft41,%ft42,%ft43,%ft44,%ft45,%ft46,%ft47,%ft48,%ft49,%ft50,%ft51,%ft52,%ft53,%ft54,%ft55,%ft56,%ft57,%ft58,%ft59,%ft60,%ft61,%ft62,%ft63}, %rd_da, %rd_dbG, 0, 1, 1;
    add.u64 %rd_ta, %rd_da, 2; add.u64 %rd_tb, %rd_dbG, 2;
    wgmma.mma_async.sync.aligned.m64n128k32.f32.e4m3.e4m3 {%ft0,%ft1,%ft2,%ft3,%ft4,%ft5,%ft6,%ft7,%ft8,%ft9,%ft10,%ft11,%ft12,%ft13,%ft14,%ft15,%ft16,%ft17,%ft18,%ft19,%ft20,%ft21,%ft22,%ft23,%ft24,%ft25,%ft26,%ft27,%ft28,%ft29,%ft30,%ft31,%ft32,%ft33,%ft34,%ft35,%ft36,%ft37,%ft38,%ft39,%ft40,%ft41,%ft42,%ft43,%ft44,%ft45,%ft46,%ft47,%ft48,%ft49,%ft50,%ft51,%ft52,%ft53,%ft54,%ft55,%ft56,%ft57,%ft58,%ft59,%ft60,%ft61,%ft62,%ft63}, %rd_ta, %rd_tb, 1, 1, 1;
    add.u64 %rd_ta, %rd_da, 4; add.u64 %rd_tb, %rd_dbG, 4;
    wgmma.mma_async.sync.aligned.m64n128k32.f32.e4m3.e4m3 {%ft0,%ft1,%ft2,%ft3,%ft4,%ft5,%ft6,%ft7,%ft8,%ft9,%ft10,%ft11,%ft12,%ft13,%ft14,%ft15,%ft16,%ft17,%ft18,%ft19,%ft20,%ft21,%ft22,%ft23,%ft24,%ft25,%ft26,%ft27,%ft28,%ft29,%ft30,%ft31,%ft32,%ft33,%ft34,%ft35,%ft36,%ft37,%ft38,%ft39,%ft40,%ft41,%ft42,%ft43,%ft44,%ft45,%ft46,%ft47,%ft48,%ft49,%ft50,%ft51,%ft52,%ft53,%ft54,%ft55,%ft56,%ft57,%ft58,%ft59,%ft60,%ft61,%ft62,%ft63}, %rd_ta, %rd_tb, 1, 1, 1;
    add.u64 %rd_ta, %rd_da, 6; add.u64 %rd_tb, %rd_dbG, 6;
    wgmma.mma_async.sync.aligned.m64n128k32.f32.e4m3.e4m3 {%ft0,%ft1,%ft2,%ft3,%ft4,%ft5,%ft6,%ft7,%ft8,%ft9,%ft10,%ft11,%ft12,%ft13,%ft14,%ft15,%ft16,%ft17,%ft18,%ft19,%ft20,%ft21,%ft22,%ft23,%ft24,%ft25,%ft26,%ft27,%ft28,%ft29,%ft30,%ft31,%ft32,%ft33,%ft34,%ft35,%ft36,%ft37,%ft38,%ft39,%ft40,%ft41,%ft42,%ft43,%ft44,%ft45,%ft46,%ft47,%ft48,%ft49,%ft50,%ft51,%ft52,%ft53,%ft54,%ft55,%ft56,%ft57,%ft58,%ft59,%ft60,%ft61,%ft62,%ft63}, %rd_ta, %rd_tb, 1, 1, 1;
    wgmma.commit_group.sync.aligned;
    ld.global.nc.f32 %fgs,[%rd_gs]; add.u64 %rd_gs,%rd_gs,4;
    ld.global.nc.f32 %fus,[%rd_us]; add.u64 %rd_us,%rd_us,4;
    ld.global.f32 %fxs0,[%rd_xs0]; add.u64 %rd_xs0,%rd_xs0,4;
    ld.global.f32 %fxs1,[%rd_xs1]; add.u64 %rd_xs1,%rd_xs1,4;
    mul.rn.f32 %fscG0,%fxs0,%fgs; mul.rn.f32 %fscG1,%fxs1,%fgs;
    mul.rn.f32 %fscU0,%fxs0,%fus; mul.rn.f32 %fscU1,%fxs1,%fus;
    wgmma.wait_group.sync.aligned 0;
    fma.rn.f32 %fg0,%ft0,%fscG0,%fg0; fma.rn.f32 %fg1,%ft1,%fscG0,%fg1; fma.rn.f32 %fg2,%ft2,%fscG1,%fg2; fma.rn.f32 %fg3,%ft3,%fscG1,%fg3;
    fma.rn.f32 %fg4,%ft4,%fscG0,%fg4; fma.rn.f32 %fg5,%ft5,%fscG0,%fg5; fma.rn.f32 %fg6,%ft6,%fscG1,%fg6; fma.rn.f32 %fg7,%ft7,%fscG1,%fg7;
    fma.rn.f32 %fg8,%ft8,%fscG0,%fg8; fma.rn.f32 %fg9,%ft9,%fscG0,%fg9; fma.rn.f32 %fg10,%ft10,%fscG1,%fg10; fma.rn.f32 %fg11,%ft11,%fscG1,%fg11;
    fma.rn.f32 %fg12,%ft12,%fscG0,%fg12; fma.rn.f32 %fg13,%ft13,%fscG0,%fg13; fma.rn.f32 %fg14,%ft14,%fscG1,%fg14; fma.rn.f32 %fg15,%ft15,%fscG1,%fg15;
    fma.rn.f32 %fg16,%ft16,%fscG0,%fg16; fma.rn.f32 %fg17,%ft17,%fscG0,%fg17; fma.rn.f32 %fg18,%ft18,%fscG1,%fg18; fma.rn.f32 %fg19,%ft19,%fscG1,%fg19;
    fma.rn.f32 %fg20,%ft20,%fscG0,%fg20; fma.rn.f32 %fg21,%ft21,%fscG0,%fg21; fma.rn.f32 %fg22,%ft22,%fscG1,%fg22; fma.rn.f32 %fg23,%ft23,%fscG1,%fg23;
    fma.rn.f32 %fg24,%ft24,%fscG0,%fg24; fma.rn.f32 %fg25,%ft25,%fscG0,%fg25; fma.rn.f32 %fg26,%ft26,%fscG1,%fg26; fma.rn.f32 %fg27,%ft27,%fscG1,%fg27;
    fma.rn.f32 %fg28,%ft28,%fscG0,%fg28; fma.rn.f32 %fg29,%ft29,%fscG0,%fg29; fma.rn.f32 %fg30,%ft30,%fscG1,%fg30; fma.rn.f32 %fg31,%ft31,%fscG1,%fg31;
    fma.rn.f32 %fg32,%ft32,%fscG0,%fg32; fma.rn.f32 %fg33,%ft33,%fscG0,%fg33; fma.rn.f32 %fg34,%ft34,%fscG1,%fg34; fma.rn.f32 %fg35,%ft35,%fscG1,%fg35;
    fma.rn.f32 %fg36,%ft36,%fscG0,%fg36; fma.rn.f32 %fg37,%ft37,%fscG0,%fg37; fma.rn.f32 %fg38,%ft38,%fscG1,%fg38; fma.rn.f32 %fg39,%ft39,%fscG1,%fg39;
    fma.rn.f32 %fg40,%ft40,%fscG0,%fg40; fma.rn.f32 %fg41,%ft41,%fscG0,%fg41; fma.rn.f32 %fg42,%ft42,%fscG1,%fg42; fma.rn.f32 %fg43,%ft43,%fscG1,%fg43;
    fma.rn.f32 %fg44,%ft44,%fscG0,%fg44; fma.rn.f32 %fg45,%ft45,%fscG0,%fg45; fma.rn.f32 %fg46,%ft46,%fscG1,%fg46; fma.rn.f32 %fg47,%ft47,%fscG1,%fg47;
    fma.rn.f32 %fg48,%ft48,%fscG0,%fg48; fma.rn.f32 %fg49,%ft49,%fscG0,%fg49; fma.rn.f32 %fg50,%ft50,%fscG1,%fg50; fma.rn.f32 %fg51,%ft51,%fscG1,%fg51;
    fma.rn.f32 %fg52,%ft52,%fscG0,%fg52; fma.rn.f32 %fg53,%ft53,%fscG0,%fg53; fma.rn.f32 %fg54,%ft54,%fscG1,%fg54; fma.rn.f32 %fg55,%ft55,%fscG1,%fg55;
    fma.rn.f32 %fg56,%ft56,%fscG0,%fg56; fma.rn.f32 %fg57,%ft57,%fscG0,%fg57; fma.rn.f32 %fg58,%ft58,%fscG1,%fg58; fma.rn.f32 %fg59,%ft59,%fscG1,%fg59;
    fma.rn.f32 %fg60,%ft60,%fscG0,%fg60; fma.rn.f32 %fg61,%ft61,%fscG0,%fg61; fma.rn.f32 %fg62,%ft62,%fscG1,%fg62; fma.rn.f32 %fg63,%ft63,%fscG1,%fg63;
    wgmma.fence.sync.aligned;
    wgmma.mma_async.sync.aligned.m64n128k32.f32.e4m3.e4m3 {%ft0,%ft1,%ft2,%ft3,%ft4,%ft5,%ft6,%ft7,%ft8,%ft9,%ft10,%ft11,%ft12,%ft13,%ft14,%ft15,%ft16,%ft17,%ft18,%ft19,%ft20,%ft21,%ft22,%ft23,%ft24,%ft25,%ft26,%ft27,%ft28,%ft29,%ft30,%ft31,%ft32,%ft33,%ft34,%ft35,%ft36,%ft37,%ft38,%ft39,%ft40,%ft41,%ft42,%ft43,%ft44,%ft45,%ft46,%ft47,%ft48,%ft49,%ft50,%ft51,%ft52,%ft53,%ft54,%ft55,%ft56,%ft57,%ft58,%ft59,%ft60,%ft61,%ft62,%ft63}, %rd_da, %rd_dbU, 0, 1, 1;
    add.u64 %rd_ta, %rd_da, 2; add.u64 %rd_tb, %rd_dbU, 2;
    wgmma.mma_async.sync.aligned.m64n128k32.f32.e4m3.e4m3 {%ft0,%ft1,%ft2,%ft3,%ft4,%ft5,%ft6,%ft7,%ft8,%ft9,%ft10,%ft11,%ft12,%ft13,%ft14,%ft15,%ft16,%ft17,%ft18,%ft19,%ft20,%ft21,%ft22,%ft23,%ft24,%ft25,%ft26,%ft27,%ft28,%ft29,%ft30,%ft31,%ft32,%ft33,%ft34,%ft35,%ft36,%ft37,%ft38,%ft39,%ft40,%ft41,%ft42,%ft43,%ft44,%ft45,%ft46,%ft47,%ft48,%ft49,%ft50,%ft51,%ft52,%ft53,%ft54,%ft55,%ft56,%ft57,%ft58,%ft59,%ft60,%ft61,%ft62,%ft63}, %rd_ta, %rd_tb, 1, 1, 1;
    add.u64 %rd_ta, %rd_da, 4; add.u64 %rd_tb, %rd_dbU, 4;
    wgmma.mma_async.sync.aligned.m64n128k32.f32.e4m3.e4m3 {%ft0,%ft1,%ft2,%ft3,%ft4,%ft5,%ft6,%ft7,%ft8,%ft9,%ft10,%ft11,%ft12,%ft13,%ft14,%ft15,%ft16,%ft17,%ft18,%ft19,%ft20,%ft21,%ft22,%ft23,%ft24,%ft25,%ft26,%ft27,%ft28,%ft29,%ft30,%ft31,%ft32,%ft33,%ft34,%ft35,%ft36,%ft37,%ft38,%ft39,%ft40,%ft41,%ft42,%ft43,%ft44,%ft45,%ft46,%ft47,%ft48,%ft49,%ft50,%ft51,%ft52,%ft53,%ft54,%ft55,%ft56,%ft57,%ft58,%ft59,%ft60,%ft61,%ft62,%ft63}, %rd_ta, %rd_tb, 1, 1, 1;
    add.u64 %rd_ta, %rd_da, 6; add.u64 %rd_tb, %rd_dbU, 6;
    wgmma.mma_async.sync.aligned.m64n128k32.f32.e4m3.e4m3 {%ft0,%ft1,%ft2,%ft3,%ft4,%ft5,%ft6,%ft7,%ft8,%ft9,%ft10,%ft11,%ft12,%ft13,%ft14,%ft15,%ft16,%ft17,%ft18,%ft19,%ft20,%ft21,%ft22,%ft23,%ft24,%ft25,%ft26,%ft27,%ft28,%ft29,%ft30,%ft31,%ft32,%ft33,%ft34,%ft35,%ft36,%ft37,%ft38,%ft39,%ft40,%ft41,%ft42,%ft43,%ft44,%ft45,%ft46,%ft47,%ft48,%ft49,%ft50,%ft51,%ft52,%ft53,%ft54,%ft55,%ft56,%ft57,%ft58,%ft59,%ft60,%ft61,%ft62,%ft63}, %rd_ta, %rd_tb, 1, 1, 1;
    wgmma.commit_group.sync.aligned;
    add.u32 %r30,%r28,2; setp.lt.u32 %p7,%r30,%r15; @!%p7 bra L_SW_NP;
    mul.lo.u32 %r40, %r43, 49152; cvt.u64.u32 %rd14, %r40; add.u64 %rd_kbb, %rd_kbb, 128;
    add.u64 %rd10, %rd_sx0, %rd14; add.u64 %rd11, %rd_swG0, %rd14; add.u64 %rd16, %rd_swU0, %rd14;
    add.u64 %rd12, %rd_wg0, %rd_kbb; cp.async.cg.shared.global [%rd11 + 0], [%rd12], 16;
    add.u64 %rd12, %rd12, %rd_ws16; cp.async.cg.shared.global [%rd11 + 2048], [%rd12], 16;
    add.u64 %rd12, %rd12, %rd_ws16; cp.async.cg.shared.global [%rd11 + 4096], [%rd12], 16;
    add.u64 %rd12, %rd12, %rd_ws16; cp.async.cg.shared.global [%rd11 + 6144], [%rd12], 16;
    add.u64 %rd12, %rd_wu0, %rd_kbb; cp.async.cg.shared.global [%rd16 + 0], [%rd12], 16;
    add.u64 %rd12, %rd12, %rd_ws16; cp.async.cg.shared.global [%rd16 + 2048], [%rd12], 16;
    add.u64 %rd12, %rd12, %rd_ws16; cp.async.cg.shared.global [%rd16 + 4096], [%rd12], 16;
    add.u64 %rd12, %rd12, %rd_ws16; cp.async.cg.shared.global [%rd16 + 6144], [%rd12], 16;
    add.u64 %rd13, %rd_x0, %rd_kbb; cp.async.cg.shared.global [%rd10 + 0], [%rd13], 16;
    add.u64 %rd13, %rd_x1, %rd_kbb; cp.async.cg.shared.global [%rd10 + 2048], [%rd13], 16;
    add.u64 %rd13, %rd_x2, %rd_kbb; cp.async.cg.shared.global [%rd10 + 4096], [%rd13], 16;
    add.u64 %rd13, %rd_x3, %rd_kbb; cp.async.cg.shared.global [%rd10 + 6144], [%rd13], 16;
    cp.async.commit_group;
L_SW_NP:
    wgmma.wait_group.sync.aligned 0;
    fma.rn.f32 %fu0,%ft0,%fscU0,%fu0; fma.rn.f32 %fu1,%ft1,%fscU0,%fu1; fma.rn.f32 %fu2,%ft2,%fscU1,%fu2; fma.rn.f32 %fu3,%ft3,%fscU1,%fu3;
    fma.rn.f32 %fu4,%ft4,%fscU0,%fu4; fma.rn.f32 %fu5,%ft5,%fscU0,%fu5; fma.rn.f32 %fu6,%ft6,%fscU1,%fu6; fma.rn.f32 %fu7,%ft7,%fscU1,%fu7;
    fma.rn.f32 %fu8,%ft8,%fscU0,%fu8; fma.rn.f32 %fu9,%ft9,%fscU0,%fu9; fma.rn.f32 %fu10,%ft10,%fscU1,%fu10; fma.rn.f32 %fu11,%ft11,%fscU1,%fu11;
    fma.rn.f32 %fu12,%ft12,%fscU0,%fu12; fma.rn.f32 %fu13,%ft13,%fscU0,%fu13; fma.rn.f32 %fu14,%ft14,%fscU1,%fu14; fma.rn.f32 %fu15,%ft15,%fscU1,%fu15;
    fma.rn.f32 %fu16,%ft16,%fscU0,%fu16; fma.rn.f32 %fu17,%ft17,%fscU0,%fu17; fma.rn.f32 %fu18,%ft18,%fscU1,%fu18; fma.rn.f32 %fu19,%ft19,%fscU1,%fu19;
    fma.rn.f32 %fu20,%ft20,%fscU0,%fu20; fma.rn.f32 %fu21,%ft21,%fscU0,%fu21; fma.rn.f32 %fu22,%ft22,%fscU1,%fu22; fma.rn.f32 %fu23,%ft23,%fscU1,%fu23;
    fma.rn.f32 %fu24,%ft24,%fscU0,%fu24; fma.rn.f32 %fu25,%ft25,%fscU0,%fu25; fma.rn.f32 %fu26,%ft26,%fscU1,%fu26; fma.rn.f32 %fu27,%ft27,%fscU1,%fu27;
    fma.rn.f32 %fu28,%ft28,%fscU0,%fu28; fma.rn.f32 %fu29,%ft29,%fscU0,%fu29; fma.rn.f32 %fu30,%ft30,%fscU1,%fu30; fma.rn.f32 %fu31,%ft31,%fscU1,%fu31;
    fma.rn.f32 %fu32,%ft32,%fscU0,%fu32; fma.rn.f32 %fu33,%ft33,%fscU0,%fu33; fma.rn.f32 %fu34,%ft34,%fscU1,%fu34; fma.rn.f32 %fu35,%ft35,%fscU1,%fu35;
    fma.rn.f32 %fu36,%ft36,%fscU0,%fu36; fma.rn.f32 %fu37,%ft37,%fscU0,%fu37; fma.rn.f32 %fu38,%ft38,%fscU1,%fu38; fma.rn.f32 %fu39,%ft39,%fscU1,%fu39;
    fma.rn.f32 %fu40,%ft40,%fscU0,%fu40; fma.rn.f32 %fu41,%ft41,%fscU0,%fu41; fma.rn.f32 %fu42,%ft42,%fscU1,%fu42; fma.rn.f32 %fu43,%ft43,%fscU1,%fu43;
    fma.rn.f32 %fu44,%ft44,%fscU0,%fu44; fma.rn.f32 %fu45,%ft45,%fscU0,%fu45; fma.rn.f32 %fu46,%ft46,%fscU1,%fu46; fma.rn.f32 %fu47,%ft47,%fscU1,%fu47;
    fma.rn.f32 %fu48,%ft48,%fscU0,%fu48; fma.rn.f32 %fu49,%ft49,%fscU0,%fu49; fma.rn.f32 %fu50,%ft50,%fscU1,%fu50; fma.rn.f32 %fu51,%ft51,%fscU1,%fu51;
    fma.rn.f32 %fu52,%ft52,%fscU0,%fu52; fma.rn.f32 %fu53,%ft53,%fscU0,%fu53; fma.rn.f32 %fu54,%ft54,%fscU1,%fu54; fma.rn.f32 %fu55,%ft55,%fscU1,%fu55;
    fma.rn.f32 %fu56,%ft56,%fscU0,%fu56; fma.rn.f32 %fu57,%ft57,%fscU0,%fu57; fma.rn.f32 %fu58,%ft58,%fscU1,%fu58; fma.rn.f32 %fu59,%ft59,%fscU1,%fu59;
    fma.rn.f32 %fu60,%ft60,%fscU0,%fu60; fma.rn.f32 %fu61,%ft61,%fscU0,%fu61; fma.rn.f32 %fu62,%ft62,%fscU1,%fu62; fma.rn.f32 %fu63,%ft63,%fscU1,%fu63;
    add.u32 %r28,%r28,1; add.u32 %r42,%r42,1; setp.eq.u32 %p7,%r42,3; @%p7 mov.u32 %r42,0;
    add.u32 %r43,%r43,1; setp.eq.u32 %p7,%r43,3; @%p7 mov.u32 %r43,0;
    setp.lt.u32 %p2,%r28,%r15; @%p2 bra L_SW_LP;
    mul.rn.f32 %ft0,%fg0,0fBFB8AA3B; ex2.approx.f32 %ft0,%ft0; add.rn.f32 %ft0,%ft0,1.0; rcp.approx.f32 %ft0,%ft0; mul.rn.f32 %fg0,%fg0,%ft0; mul.rn.f32 %fg0,%fg0,%fu0;
    mul.rn.f32 %ft0,%fg1,0fBFB8AA3B; ex2.approx.f32 %ft0,%ft0; add.rn.f32 %ft0,%ft0,1.0; rcp.approx.f32 %ft0,%ft0; mul.rn.f32 %fg1,%fg1,%ft0; mul.rn.f32 %fg1,%fg1,%fu1;
    mul.rn.f32 %ft0,%fg2,0fBFB8AA3B; ex2.approx.f32 %ft0,%ft0; add.rn.f32 %ft0,%ft0,1.0; rcp.approx.f32 %ft0,%ft0; mul.rn.f32 %fg2,%fg2,%ft0; mul.rn.f32 %fg2,%fg2,%fu2;
    mul.rn.f32 %ft0,%fg3,0fBFB8AA3B; ex2.approx.f32 %ft0,%ft0; add.rn.f32 %ft0,%ft0,1.0; rcp.approx.f32 %ft0,%ft0; mul.rn.f32 %fg3,%fg3,%ft0; mul.rn.f32 %fg3,%fg3,%fu3;
    mul.rn.f32 %ft0,%fg4,0fBFB8AA3B; ex2.approx.f32 %ft0,%ft0; add.rn.f32 %ft0,%ft0,1.0; rcp.approx.f32 %ft0,%ft0; mul.rn.f32 %fg4,%fg4,%ft0; mul.rn.f32 %fg4,%fg4,%fu4;
    mul.rn.f32 %ft0,%fg5,0fBFB8AA3B; ex2.approx.f32 %ft0,%ft0; add.rn.f32 %ft0,%ft0,1.0; rcp.approx.f32 %ft0,%ft0; mul.rn.f32 %fg5,%fg5,%ft0; mul.rn.f32 %fg5,%fg5,%fu5;
    mul.rn.f32 %ft0,%fg6,0fBFB8AA3B; ex2.approx.f32 %ft0,%ft0; add.rn.f32 %ft0,%ft0,1.0; rcp.approx.f32 %ft0,%ft0; mul.rn.f32 %fg6,%fg6,%ft0; mul.rn.f32 %fg6,%fg6,%fu6;
    mul.rn.f32 %ft0,%fg7,0fBFB8AA3B; ex2.approx.f32 %ft0,%ft0; add.rn.f32 %ft0,%ft0,1.0; rcp.approx.f32 %ft0,%ft0; mul.rn.f32 %fg7,%fg7,%ft0; mul.rn.f32 %fg7,%fg7,%fu7;
    mul.rn.f32 %ft0,%fg8,0fBFB8AA3B; ex2.approx.f32 %ft0,%ft0; add.rn.f32 %ft0,%ft0,1.0; rcp.approx.f32 %ft0,%ft0; mul.rn.f32 %fg8,%fg8,%ft0; mul.rn.f32 %fg8,%fg8,%fu8;
    mul.rn.f32 %ft0,%fg9,0fBFB8AA3B; ex2.approx.f32 %ft0,%ft0; add.rn.f32 %ft0,%ft0,1.0; rcp.approx.f32 %ft0,%ft0; mul.rn.f32 %fg9,%fg9,%ft0; mul.rn.f32 %fg9,%fg9,%fu9;
    mul.rn.f32 %ft0,%fg10,0fBFB8AA3B; ex2.approx.f32 %ft0,%ft0; add.rn.f32 %ft0,%ft0,1.0; rcp.approx.f32 %ft0,%ft0; mul.rn.f32 %fg10,%fg10,%ft0; mul.rn.f32 %fg10,%fg10,%fu10;
    mul.rn.f32 %ft0,%fg11,0fBFB8AA3B; ex2.approx.f32 %ft0,%ft0; add.rn.f32 %ft0,%ft0,1.0; rcp.approx.f32 %ft0,%ft0; mul.rn.f32 %fg11,%fg11,%ft0; mul.rn.f32 %fg11,%fg11,%fu11;
    mul.rn.f32 %ft0,%fg12,0fBFB8AA3B; ex2.approx.f32 %ft0,%ft0; add.rn.f32 %ft0,%ft0,1.0; rcp.approx.f32 %ft0,%ft0; mul.rn.f32 %fg12,%fg12,%ft0; mul.rn.f32 %fg12,%fg12,%fu12;
    mul.rn.f32 %ft0,%fg13,0fBFB8AA3B; ex2.approx.f32 %ft0,%ft0; add.rn.f32 %ft0,%ft0,1.0; rcp.approx.f32 %ft0,%ft0; mul.rn.f32 %fg13,%fg13,%ft0; mul.rn.f32 %fg13,%fg13,%fu13;
    mul.rn.f32 %ft0,%fg14,0fBFB8AA3B; ex2.approx.f32 %ft0,%ft0; add.rn.f32 %ft0,%ft0,1.0; rcp.approx.f32 %ft0,%ft0; mul.rn.f32 %fg14,%fg14,%ft0; mul.rn.f32 %fg14,%fg14,%fu14;
    mul.rn.f32 %ft0,%fg15,0fBFB8AA3B; ex2.approx.f32 %ft0,%ft0; add.rn.f32 %ft0,%ft0,1.0; rcp.approx.f32 %ft0,%ft0; mul.rn.f32 %fg15,%fg15,%ft0; mul.rn.f32 %fg15,%fg15,%fu15;
    mul.rn.f32 %ft0,%fg16,0fBFB8AA3B; ex2.approx.f32 %ft0,%ft0; add.rn.f32 %ft0,%ft0,1.0; rcp.approx.f32 %ft0,%ft0; mul.rn.f32 %fg16,%fg16,%ft0; mul.rn.f32 %fg16,%fg16,%fu16;
    mul.rn.f32 %ft0,%fg17,0fBFB8AA3B; ex2.approx.f32 %ft0,%ft0; add.rn.f32 %ft0,%ft0,1.0; rcp.approx.f32 %ft0,%ft0; mul.rn.f32 %fg17,%fg17,%ft0; mul.rn.f32 %fg17,%fg17,%fu17;
    mul.rn.f32 %ft0,%fg18,0fBFB8AA3B; ex2.approx.f32 %ft0,%ft0; add.rn.f32 %ft0,%ft0,1.0; rcp.approx.f32 %ft0,%ft0; mul.rn.f32 %fg18,%fg18,%ft0; mul.rn.f32 %fg18,%fg18,%fu18;
    mul.rn.f32 %ft0,%fg19,0fBFB8AA3B; ex2.approx.f32 %ft0,%ft0; add.rn.f32 %ft0,%ft0,1.0; rcp.approx.f32 %ft0,%ft0; mul.rn.f32 %fg19,%fg19,%ft0; mul.rn.f32 %fg19,%fg19,%fu19;
    mul.rn.f32 %ft0,%fg20,0fBFB8AA3B; ex2.approx.f32 %ft0,%ft0; add.rn.f32 %ft0,%ft0,1.0; rcp.approx.f32 %ft0,%ft0; mul.rn.f32 %fg20,%fg20,%ft0; mul.rn.f32 %fg20,%fg20,%fu20;
    mul.rn.f32 %ft0,%fg21,0fBFB8AA3B; ex2.approx.f32 %ft0,%ft0; add.rn.f32 %ft0,%ft0,1.0; rcp.approx.f32 %ft0,%ft0; mul.rn.f32 %fg21,%fg21,%ft0; mul.rn.f32 %fg21,%fg21,%fu21;
    mul.rn.f32 %ft0,%fg22,0fBFB8AA3B; ex2.approx.f32 %ft0,%ft0; add.rn.f32 %ft0,%ft0,1.0; rcp.approx.f32 %ft0,%ft0; mul.rn.f32 %fg22,%fg22,%ft0; mul.rn.f32 %fg22,%fg22,%fu22;
    mul.rn.f32 %ft0,%fg23,0fBFB8AA3B; ex2.approx.f32 %ft0,%ft0; add.rn.f32 %ft0,%ft0,1.0; rcp.approx.f32 %ft0,%ft0; mul.rn.f32 %fg23,%fg23,%ft0; mul.rn.f32 %fg23,%fg23,%fu23;
    mul.rn.f32 %ft0,%fg24,0fBFB8AA3B; ex2.approx.f32 %ft0,%ft0; add.rn.f32 %ft0,%ft0,1.0; rcp.approx.f32 %ft0,%ft0; mul.rn.f32 %fg24,%fg24,%ft0; mul.rn.f32 %fg24,%fg24,%fu24;
    mul.rn.f32 %ft0,%fg25,0fBFB8AA3B; ex2.approx.f32 %ft0,%ft0; add.rn.f32 %ft0,%ft0,1.0; rcp.approx.f32 %ft0,%ft0; mul.rn.f32 %fg25,%fg25,%ft0; mul.rn.f32 %fg25,%fg25,%fu25;
    mul.rn.f32 %ft0,%fg26,0fBFB8AA3B; ex2.approx.f32 %ft0,%ft0; add.rn.f32 %ft0,%ft0,1.0; rcp.approx.f32 %ft0,%ft0; mul.rn.f32 %fg26,%fg26,%ft0; mul.rn.f32 %fg26,%fg26,%fu26;
    mul.rn.f32 %ft0,%fg27,0fBFB8AA3B; ex2.approx.f32 %ft0,%ft0; add.rn.f32 %ft0,%ft0,1.0; rcp.approx.f32 %ft0,%ft0; mul.rn.f32 %fg27,%fg27,%ft0; mul.rn.f32 %fg27,%fg27,%fu27;
    mul.rn.f32 %ft0,%fg28,0fBFB8AA3B; ex2.approx.f32 %ft0,%ft0; add.rn.f32 %ft0,%ft0,1.0; rcp.approx.f32 %ft0,%ft0; mul.rn.f32 %fg28,%fg28,%ft0; mul.rn.f32 %fg28,%fg28,%fu28;
    mul.rn.f32 %ft0,%fg29,0fBFB8AA3B; ex2.approx.f32 %ft0,%ft0; add.rn.f32 %ft0,%ft0,1.0; rcp.approx.f32 %ft0,%ft0; mul.rn.f32 %fg29,%fg29,%ft0; mul.rn.f32 %fg29,%fg29,%fu29;
    mul.rn.f32 %ft0,%fg30,0fBFB8AA3B; ex2.approx.f32 %ft0,%ft0; add.rn.f32 %ft0,%ft0,1.0; rcp.approx.f32 %ft0,%ft0; mul.rn.f32 %fg30,%fg30,%ft0; mul.rn.f32 %fg30,%fg30,%fu30;
    mul.rn.f32 %ft0,%fg31,0fBFB8AA3B; ex2.approx.f32 %ft0,%ft0; add.rn.f32 %ft0,%ft0,1.0; rcp.approx.f32 %ft0,%ft0; mul.rn.f32 %fg31,%fg31,%ft0; mul.rn.f32 %fg31,%fg31,%fu31;
    mul.rn.f32 %ft0,%fg32,0fBFB8AA3B; ex2.approx.f32 %ft0,%ft0; add.rn.f32 %ft0,%ft0,1.0; rcp.approx.f32 %ft0,%ft0; mul.rn.f32 %fg32,%fg32,%ft0; mul.rn.f32 %fg32,%fg32,%fu32;
    mul.rn.f32 %ft0,%fg33,0fBFB8AA3B; ex2.approx.f32 %ft0,%ft0; add.rn.f32 %ft0,%ft0,1.0; rcp.approx.f32 %ft0,%ft0; mul.rn.f32 %fg33,%fg33,%ft0; mul.rn.f32 %fg33,%fg33,%fu33;
    mul.rn.f32 %ft0,%fg34,0fBFB8AA3B; ex2.approx.f32 %ft0,%ft0; add.rn.f32 %ft0,%ft0,1.0; rcp.approx.f32 %ft0,%ft0; mul.rn.f32 %fg34,%fg34,%ft0; mul.rn.f32 %fg34,%fg34,%fu34;
    mul.rn.f32 %ft0,%fg35,0fBFB8AA3B; ex2.approx.f32 %ft0,%ft0; add.rn.f32 %ft0,%ft0,1.0; rcp.approx.f32 %ft0,%ft0; mul.rn.f32 %fg35,%fg35,%ft0; mul.rn.f32 %fg35,%fg35,%fu35;
    mul.rn.f32 %ft0,%fg36,0fBFB8AA3B; ex2.approx.f32 %ft0,%ft0; add.rn.f32 %ft0,%ft0,1.0; rcp.approx.f32 %ft0,%ft0; mul.rn.f32 %fg36,%fg36,%ft0; mul.rn.f32 %fg36,%fg36,%fu36;
    mul.rn.f32 %ft0,%fg37,0fBFB8AA3B; ex2.approx.f32 %ft0,%ft0; add.rn.f32 %ft0,%ft0,1.0; rcp.approx.f32 %ft0,%ft0; mul.rn.f32 %fg37,%fg37,%ft0; mul.rn.f32 %fg37,%fg37,%fu37;
    mul.rn.f32 %ft0,%fg38,0fBFB8AA3B; ex2.approx.f32 %ft0,%ft0; add.rn.f32 %ft0,%ft0,1.0; rcp.approx.f32 %ft0,%ft0; mul.rn.f32 %fg38,%fg38,%ft0; mul.rn.f32 %fg38,%fg38,%fu38;
    mul.rn.f32 %ft0,%fg39,0fBFB8AA3B; ex2.approx.f32 %ft0,%ft0; add.rn.f32 %ft0,%ft0,1.0; rcp.approx.f32 %ft0,%ft0; mul.rn.f32 %fg39,%fg39,%ft0; mul.rn.f32 %fg39,%fg39,%fu39;
    mul.rn.f32 %ft0,%fg40,0fBFB8AA3B; ex2.approx.f32 %ft0,%ft0; add.rn.f32 %ft0,%ft0,1.0; rcp.approx.f32 %ft0,%ft0; mul.rn.f32 %fg40,%fg40,%ft0; mul.rn.f32 %fg40,%fg40,%fu40;
    mul.rn.f32 %ft0,%fg41,0fBFB8AA3B; ex2.approx.f32 %ft0,%ft0; add.rn.f32 %ft0,%ft0,1.0; rcp.approx.f32 %ft0,%ft0; mul.rn.f32 %fg41,%fg41,%ft0; mul.rn.f32 %fg41,%fg41,%fu41;
    mul.rn.f32 %ft0,%fg42,0fBFB8AA3B; ex2.approx.f32 %ft0,%ft0; add.rn.f32 %ft0,%ft0,1.0; rcp.approx.f32 %ft0,%ft0; mul.rn.f32 %fg42,%fg42,%ft0; mul.rn.f32 %fg42,%fg42,%fu42;
    mul.rn.f32 %ft0,%fg43,0fBFB8AA3B; ex2.approx.f32 %ft0,%ft0; add.rn.f32 %ft0,%ft0,1.0; rcp.approx.f32 %ft0,%ft0; mul.rn.f32 %fg43,%fg43,%ft0; mul.rn.f32 %fg43,%fg43,%fu43;
    mul.rn.f32 %ft0,%fg44,0fBFB8AA3B; ex2.approx.f32 %ft0,%ft0; add.rn.f32 %ft0,%ft0,1.0; rcp.approx.f32 %ft0,%ft0; mul.rn.f32 %fg44,%fg44,%ft0; mul.rn.f32 %fg44,%fg44,%fu44;
    mul.rn.f32 %ft0,%fg45,0fBFB8AA3B; ex2.approx.f32 %ft0,%ft0; add.rn.f32 %ft0,%ft0,1.0; rcp.approx.f32 %ft0,%ft0; mul.rn.f32 %fg45,%fg45,%ft0; mul.rn.f32 %fg45,%fg45,%fu45;
    mul.rn.f32 %ft0,%fg46,0fBFB8AA3B; ex2.approx.f32 %ft0,%ft0; add.rn.f32 %ft0,%ft0,1.0; rcp.approx.f32 %ft0,%ft0; mul.rn.f32 %fg46,%fg46,%ft0; mul.rn.f32 %fg46,%fg46,%fu46;
    mul.rn.f32 %ft0,%fg47,0fBFB8AA3B; ex2.approx.f32 %ft0,%ft0; add.rn.f32 %ft0,%ft0,1.0; rcp.approx.f32 %ft0,%ft0; mul.rn.f32 %fg47,%fg47,%ft0; mul.rn.f32 %fg47,%fg47,%fu47;
    mul.rn.f32 %ft0,%fg48,0fBFB8AA3B; ex2.approx.f32 %ft0,%ft0; add.rn.f32 %ft0,%ft0,1.0; rcp.approx.f32 %ft0,%ft0; mul.rn.f32 %fg48,%fg48,%ft0; mul.rn.f32 %fg48,%fg48,%fu48;
    mul.rn.f32 %ft0,%fg49,0fBFB8AA3B; ex2.approx.f32 %ft0,%ft0; add.rn.f32 %ft0,%ft0,1.0; rcp.approx.f32 %ft0,%ft0; mul.rn.f32 %fg49,%fg49,%ft0; mul.rn.f32 %fg49,%fg49,%fu49;
    mul.rn.f32 %ft0,%fg50,0fBFB8AA3B; ex2.approx.f32 %ft0,%ft0; add.rn.f32 %ft0,%ft0,1.0; rcp.approx.f32 %ft0,%ft0; mul.rn.f32 %fg50,%fg50,%ft0; mul.rn.f32 %fg50,%fg50,%fu50;
    mul.rn.f32 %ft0,%fg51,0fBFB8AA3B; ex2.approx.f32 %ft0,%ft0; add.rn.f32 %ft0,%ft0,1.0; rcp.approx.f32 %ft0,%ft0; mul.rn.f32 %fg51,%fg51,%ft0; mul.rn.f32 %fg51,%fg51,%fu51;
    mul.rn.f32 %ft0,%fg52,0fBFB8AA3B; ex2.approx.f32 %ft0,%ft0; add.rn.f32 %ft0,%ft0,1.0; rcp.approx.f32 %ft0,%ft0; mul.rn.f32 %fg52,%fg52,%ft0; mul.rn.f32 %fg52,%fg52,%fu52;
    mul.rn.f32 %ft0,%fg53,0fBFB8AA3B; ex2.approx.f32 %ft0,%ft0; add.rn.f32 %ft0,%ft0,1.0; rcp.approx.f32 %ft0,%ft0; mul.rn.f32 %fg53,%fg53,%ft0; mul.rn.f32 %fg53,%fg53,%fu53;
    mul.rn.f32 %ft0,%fg54,0fBFB8AA3B; ex2.approx.f32 %ft0,%ft0; add.rn.f32 %ft0,%ft0,1.0; rcp.approx.f32 %ft0,%ft0; mul.rn.f32 %fg54,%fg54,%ft0; mul.rn.f32 %fg54,%fg54,%fu54;
    mul.rn.f32 %ft0,%fg55,0fBFB8AA3B; ex2.approx.f32 %ft0,%ft0; add.rn.f32 %ft0,%ft0,1.0; rcp.approx.f32 %ft0,%ft0; mul.rn.f32 %fg55,%fg55,%ft0; mul.rn.f32 %fg55,%fg55,%fu55;
    mul.rn.f32 %ft0,%fg56,0fBFB8AA3B; ex2.approx.f32 %ft0,%ft0; add.rn.f32 %ft0,%ft0,1.0; rcp.approx.f32 %ft0,%ft0; mul.rn.f32 %fg56,%fg56,%ft0; mul.rn.f32 %fg56,%fg56,%fu56;
    mul.rn.f32 %ft0,%fg57,0fBFB8AA3B; ex2.approx.f32 %ft0,%ft0; add.rn.f32 %ft0,%ft0,1.0; rcp.approx.f32 %ft0,%ft0; mul.rn.f32 %fg57,%fg57,%ft0; mul.rn.f32 %fg57,%fg57,%fu57;
    mul.rn.f32 %ft0,%fg58,0fBFB8AA3B; ex2.approx.f32 %ft0,%ft0; add.rn.f32 %ft0,%ft0,1.0; rcp.approx.f32 %ft0,%ft0; mul.rn.f32 %fg58,%fg58,%ft0; mul.rn.f32 %fg58,%fg58,%fu58;
    mul.rn.f32 %ft0,%fg59,0fBFB8AA3B; ex2.approx.f32 %ft0,%ft0; add.rn.f32 %ft0,%ft0,1.0; rcp.approx.f32 %ft0,%ft0; mul.rn.f32 %fg59,%fg59,%ft0; mul.rn.f32 %fg59,%fg59,%fu59;
    mul.rn.f32 %ft0,%fg60,0fBFB8AA3B; ex2.approx.f32 %ft0,%ft0; add.rn.f32 %ft0,%ft0,1.0; rcp.approx.f32 %ft0,%ft0; mul.rn.f32 %fg60,%fg60,%ft0; mul.rn.f32 %fg60,%fg60,%fu60;
    mul.rn.f32 %ft0,%fg61,0fBFB8AA3B; ex2.approx.f32 %ft0,%ft0; add.rn.f32 %ft0,%ft0,1.0; rcp.approx.f32 %ft0,%ft0; mul.rn.f32 %fg61,%fg61,%ft0; mul.rn.f32 %fg61,%fg61,%fu61;
    mul.rn.f32 %ft0,%fg62,0fBFB8AA3B; ex2.approx.f32 %ft0,%ft0; add.rn.f32 %ft0,%ft0,1.0; rcp.approx.f32 %ft0,%ft0; mul.rn.f32 %fg62,%fg62,%ft0; mul.rn.f32 %fg62,%fg62,%fu62;
    mul.rn.f32 %ft0,%fg63,0fBFB8AA3B; ex2.approx.f32 %ft0,%ft0; add.rn.f32 %ft0,%ft0,1.0; rcp.approx.f32 %ft0,%ft0; mul.rn.f32 %fg63,%fg63,%ft0; mul.rn.f32 %fg63,%fg63,%fu63;
    mov.f32 %fmx0,0.0; mov.f32 %fmx1,0.0;
    abs.f32 %ft0,%fg0; max.f32 %fmx0,%fmx0,%ft0; abs.f32 %ft0,%fg1; max.f32 %fmx0,%fmx0,%ft0;
    abs.f32 %ft0,%fg4; max.f32 %fmx0,%fmx0,%ft0; abs.f32 %ft0,%fg5; max.f32 %fmx0,%fmx0,%ft0;
    abs.f32 %ft0,%fg8; max.f32 %fmx0,%fmx0,%ft0; abs.f32 %ft0,%fg9; max.f32 %fmx0,%fmx0,%ft0;
    abs.f32 %ft0,%fg12; max.f32 %fmx0,%fmx0,%ft0; abs.f32 %ft0,%fg13; max.f32 %fmx0,%fmx0,%ft0;
    abs.f32 %ft0,%fg16; max.f32 %fmx0,%fmx0,%ft0; abs.f32 %ft0,%fg17; max.f32 %fmx0,%fmx0,%ft0;
    abs.f32 %ft0,%fg20; max.f32 %fmx0,%fmx0,%ft0; abs.f32 %ft0,%fg21; max.f32 %fmx0,%fmx0,%ft0;
    abs.f32 %ft0,%fg24; max.f32 %fmx0,%fmx0,%ft0; abs.f32 %ft0,%fg25; max.f32 %fmx0,%fmx0,%ft0;
    abs.f32 %ft0,%fg28; max.f32 %fmx0,%fmx0,%ft0; abs.f32 %ft0,%fg29; max.f32 %fmx0,%fmx0,%ft0;
    abs.f32 %ft0,%fg32; max.f32 %fmx0,%fmx0,%ft0; abs.f32 %ft0,%fg33; max.f32 %fmx0,%fmx0,%ft0;
    abs.f32 %ft0,%fg36; max.f32 %fmx0,%fmx0,%ft0; abs.f32 %ft0,%fg37; max.f32 %fmx0,%fmx0,%ft0;
    abs.f32 %ft0,%fg40; max.f32 %fmx0,%fmx0,%ft0; abs.f32 %ft0,%fg41; max.f32 %fmx0,%fmx0,%ft0;
    abs.f32 %ft0,%fg44; max.f32 %fmx0,%fmx0,%ft0; abs.f32 %ft0,%fg45; max.f32 %fmx0,%fmx0,%ft0;
    abs.f32 %ft0,%fg48; max.f32 %fmx0,%fmx0,%ft0; abs.f32 %ft0,%fg49; max.f32 %fmx0,%fmx0,%ft0;
    abs.f32 %ft0,%fg52; max.f32 %fmx0,%fmx0,%ft0; abs.f32 %ft0,%fg53; max.f32 %fmx0,%fmx0,%ft0;
    abs.f32 %ft0,%fg56; max.f32 %fmx0,%fmx0,%ft0; abs.f32 %ft0,%fg57; max.f32 %fmx0,%fmx0,%ft0;
    abs.f32 %ft0,%fg60; max.f32 %fmx0,%fmx0,%ft0; abs.f32 %ft0,%fg61; max.f32 %fmx0,%fmx0,%ft0;
    abs.f32 %ft0,%fg2; max.f32 %fmx1,%fmx1,%ft0; abs.f32 %ft0,%fg3; max.f32 %fmx1,%fmx1,%ft0;
    abs.f32 %ft0,%fg6; max.f32 %fmx1,%fmx1,%ft0; abs.f32 %ft0,%fg7; max.f32 %fmx1,%fmx1,%ft0;
    abs.f32 %ft0,%fg10; max.f32 %fmx1,%fmx1,%ft0; abs.f32 %ft0,%fg11; max.f32 %fmx1,%fmx1,%ft0;
    abs.f32 %ft0,%fg14; max.f32 %fmx1,%fmx1,%ft0; abs.f32 %ft0,%fg15; max.f32 %fmx1,%fmx1,%ft0;
    abs.f32 %ft0,%fg18; max.f32 %fmx1,%fmx1,%ft0; abs.f32 %ft0,%fg19; max.f32 %fmx1,%fmx1,%ft0;
    abs.f32 %ft0,%fg22; max.f32 %fmx1,%fmx1,%ft0; abs.f32 %ft0,%fg23; max.f32 %fmx1,%fmx1,%ft0;
    abs.f32 %ft0,%fg26; max.f32 %fmx1,%fmx1,%ft0; abs.f32 %ft0,%fg27; max.f32 %fmx1,%fmx1,%ft0;
    abs.f32 %ft0,%fg30; max.f32 %fmx1,%fmx1,%ft0; abs.f32 %ft0,%fg31; max.f32 %fmx1,%fmx1,%ft0;
    abs.f32 %ft0,%fg34; max.f32 %fmx1,%fmx1,%ft0; abs.f32 %ft0,%fg35; max.f32 %fmx1,%fmx1,%ft0;
    abs.f32 %ft0,%fg38; max.f32 %fmx1,%fmx1,%ft0; abs.f32 %ft0,%fg39; max.f32 %fmx1,%fmx1,%ft0;
    abs.f32 %ft0,%fg42; max.f32 %fmx1,%fmx1,%ft0; abs.f32 %ft0,%fg43; max.f32 %fmx1,%fmx1,%ft0;
    abs.f32 %ft0,%fg46; max.f32 %fmx1,%fmx1,%ft0; abs.f32 %ft0,%fg47; max.f32 %fmx1,%fmx1,%ft0;
    abs.f32 %ft0,%fg50; max.f32 %fmx1,%fmx1,%ft0; abs.f32 %ft0,%fg51; max.f32 %fmx1,%fmx1,%ft0;
    abs.f32 %ft0,%fg54; max.f32 %fmx1,%fmx1,%ft0; abs.f32 %ft0,%fg55; max.f32 %fmx1,%fmx1,%ft0;
    abs.f32 %ft0,%fg58; max.f32 %fmx1,%fmx1,%ft0; abs.f32 %ft0,%fg59; max.f32 %fmx1,%fmx1,%ft0;
    abs.f32 %ft0,%fg62; max.f32 %fmx1,%fmx1,%ft0; abs.f32 %ft0,%fg63; max.f32 %fmx1,%fmx1,%ft0;
    shfl.sync.bfly.b32 %fo,%fmx0,2,31,0xffffffff; max.f32 %fmx0,%fmx0,%fo;
    shfl.sync.bfly.b32 %fo,%fmx0,1,31,0xffffffff; max.f32 %fmx0,%fmx0,%fo;
    shfl.sync.bfly.b32 %fo,%fmx1,2,31,0xffffffff; max.f32 %fmx1,%fmx1,%fo;
    shfl.sync.bfly.b32 %fo,%fmx1,1,31,0xffffffff; max.f32 %fmx1,%fmx1,%fo;
    setp.gt.f32 %p4,%fmx0,0f00000000; div.rn.f32 %finv0,0f43E00000,%fmx0; selp.f32 %finv0,%finv0,0.0,%p4; mul.rn.f32 %fmx0,%fmx0,0f3B124925;
    setp.gt.f32 %p5,%fmx1,0f00000000; div.rn.f32 %finv1,0f43E00000,%fmx1; selp.f32 %finv1,%finv1,0.0,%p5; mul.rn.f32 %fmx1,%fmx1,0f3B124925;
    ld.param.u64 %rd19,[p_oq]; ld.param.u64 %rd20,[p_os];
    shr.u32 %r27,%r11,7; shr.u32 %r25,%r6,7;
    mul.wide.u32 %rd_os0,%r23,%r27; cvt.u64.u32 %rd14,%r25; add.u64 %rd_os0,%rd_os0,%rd14; shl.b64 %rd_os0,%rd_os0,2; add.u64 %rd_os0,%rd20,%rd_os0;
    mul.wide.u32 %rd_os1,%r24,%r27; add.u64 %rd_os1,%rd_os1,%rd14; shl.b64 %rd_os1,%rd_os1,2; add.u64 %rd_os1,%rd20,%rd_os1;
    setp.eq.u32 %p6,%r5,0; and.pred %p7,%p0,%p6; @%p7 st.global.f32 [%rd_os0],%fmx0;
    and.pred %p7,%p1,%p6; @%p7 st.global.f32 [%rd_os1],%fmx1;
    bar.sync 0;
    shl.b32 %r40,%r37,13; cvt.u64.u32 %rd_oq_sm,%r40; add.u64 %rd_oq_sm,%rd9,%rd_oq_sm;
    shl.b32 %r26,%r2,4; add.u32 %r26,%r26,%r4; shl.b32 %r26,%r26,7; shl.b32 %r27,%r5,1; add.u32 %r26,%r26,%r27;
    cvt.u64.u32 %rd12,%r26; add.u64 %rd_oq0,%rd_oq_sm,%rd12; add.u64 %rd_oq1,%rd_oq0,1024;
    mul.rn.f32 %ft0,%fg0,%finv0; mul.rn.f32 %ft1,%fg1,%finv0; cvt.rn.satfinite.e4m3x2.f32 %u16,%ft1,%ft0; st.shared.b16 [%rd_oq0+0],%u16;
    mul.rn.f32 %ft0,%fg2,%finv1; mul.rn.f32 %ft1,%fg3,%finv1; cvt.rn.satfinite.e4m3x2.f32 %u16,%ft1,%ft0; st.shared.b16 [%rd_oq1+0],%u16;
    mul.rn.f32 %ft0,%fg4,%finv0; mul.rn.f32 %ft1,%fg5,%finv0; cvt.rn.satfinite.e4m3x2.f32 %u16,%ft1,%ft0; st.shared.b16 [%rd_oq0+8],%u16;
    mul.rn.f32 %ft0,%fg6,%finv1; mul.rn.f32 %ft1,%fg7,%finv1; cvt.rn.satfinite.e4m3x2.f32 %u16,%ft1,%ft0; st.shared.b16 [%rd_oq1+8],%u16;
    mul.rn.f32 %ft0,%fg8,%finv0; mul.rn.f32 %ft1,%fg9,%finv0; cvt.rn.satfinite.e4m3x2.f32 %u16,%ft1,%ft0; st.shared.b16 [%rd_oq0+16],%u16;
    mul.rn.f32 %ft0,%fg10,%finv1; mul.rn.f32 %ft1,%fg11,%finv1; cvt.rn.satfinite.e4m3x2.f32 %u16,%ft1,%ft0; st.shared.b16 [%rd_oq1+16],%u16;
    mul.rn.f32 %ft0,%fg12,%finv0; mul.rn.f32 %ft1,%fg13,%finv0; cvt.rn.satfinite.e4m3x2.f32 %u16,%ft1,%ft0; st.shared.b16 [%rd_oq0+24],%u16;
    mul.rn.f32 %ft0,%fg14,%finv1; mul.rn.f32 %ft1,%fg15,%finv1; cvt.rn.satfinite.e4m3x2.f32 %u16,%ft1,%ft0; st.shared.b16 [%rd_oq1+24],%u16;
    mul.rn.f32 %ft0,%fg16,%finv0; mul.rn.f32 %ft1,%fg17,%finv0; cvt.rn.satfinite.e4m3x2.f32 %u16,%ft1,%ft0; st.shared.b16 [%rd_oq0+32],%u16;
    mul.rn.f32 %ft0,%fg18,%finv1; mul.rn.f32 %ft1,%fg19,%finv1; cvt.rn.satfinite.e4m3x2.f32 %u16,%ft1,%ft0; st.shared.b16 [%rd_oq1+32],%u16;
    mul.rn.f32 %ft0,%fg20,%finv0; mul.rn.f32 %ft1,%fg21,%finv0; cvt.rn.satfinite.e4m3x2.f32 %u16,%ft1,%ft0; st.shared.b16 [%rd_oq0+40],%u16;
    mul.rn.f32 %ft0,%fg22,%finv1; mul.rn.f32 %ft1,%fg23,%finv1; cvt.rn.satfinite.e4m3x2.f32 %u16,%ft1,%ft0; st.shared.b16 [%rd_oq1+40],%u16;
    mul.rn.f32 %ft0,%fg24,%finv0; mul.rn.f32 %ft1,%fg25,%finv0; cvt.rn.satfinite.e4m3x2.f32 %u16,%ft1,%ft0; st.shared.b16 [%rd_oq0+48],%u16;
    mul.rn.f32 %ft0,%fg26,%finv1; mul.rn.f32 %ft1,%fg27,%finv1; cvt.rn.satfinite.e4m3x2.f32 %u16,%ft1,%ft0; st.shared.b16 [%rd_oq1+48],%u16;
    mul.rn.f32 %ft0,%fg28,%finv0; mul.rn.f32 %ft1,%fg29,%finv0; cvt.rn.satfinite.e4m3x2.f32 %u16,%ft1,%ft0; st.shared.b16 [%rd_oq0+56],%u16;
    mul.rn.f32 %ft0,%fg30,%finv1; mul.rn.f32 %ft1,%fg31,%finv1; cvt.rn.satfinite.e4m3x2.f32 %u16,%ft1,%ft0; st.shared.b16 [%rd_oq1+56],%u16;
    mul.rn.f32 %ft0,%fg32,%finv0; mul.rn.f32 %ft1,%fg33,%finv0; cvt.rn.satfinite.e4m3x2.f32 %u16,%ft1,%ft0; st.shared.b16 [%rd_oq0+64],%u16;
    mul.rn.f32 %ft0,%fg34,%finv1; mul.rn.f32 %ft1,%fg35,%finv1; cvt.rn.satfinite.e4m3x2.f32 %u16,%ft1,%ft0; st.shared.b16 [%rd_oq1+64],%u16;
    mul.rn.f32 %ft0,%fg36,%finv0; mul.rn.f32 %ft1,%fg37,%finv0; cvt.rn.satfinite.e4m3x2.f32 %u16,%ft1,%ft0; st.shared.b16 [%rd_oq0+72],%u16;
    mul.rn.f32 %ft0,%fg38,%finv1; mul.rn.f32 %ft1,%fg39,%finv1; cvt.rn.satfinite.e4m3x2.f32 %u16,%ft1,%ft0; st.shared.b16 [%rd_oq1+72],%u16;
    mul.rn.f32 %ft0,%fg40,%finv0; mul.rn.f32 %ft1,%fg41,%finv0; cvt.rn.satfinite.e4m3x2.f32 %u16,%ft1,%ft0; st.shared.b16 [%rd_oq0+80],%u16;
    mul.rn.f32 %ft0,%fg42,%finv1; mul.rn.f32 %ft1,%fg43,%finv1; cvt.rn.satfinite.e4m3x2.f32 %u16,%ft1,%ft0; st.shared.b16 [%rd_oq1+80],%u16;
    mul.rn.f32 %ft0,%fg44,%finv0; mul.rn.f32 %ft1,%fg45,%finv0; cvt.rn.satfinite.e4m3x2.f32 %u16,%ft1,%ft0; st.shared.b16 [%rd_oq0+88],%u16;
    mul.rn.f32 %ft0,%fg46,%finv1; mul.rn.f32 %ft1,%fg47,%finv1; cvt.rn.satfinite.e4m3x2.f32 %u16,%ft1,%ft0; st.shared.b16 [%rd_oq1+88],%u16;
    mul.rn.f32 %ft0,%fg48,%finv0; mul.rn.f32 %ft1,%fg49,%finv0; cvt.rn.satfinite.e4m3x2.f32 %u16,%ft1,%ft0; st.shared.b16 [%rd_oq0+96],%u16;
    mul.rn.f32 %ft0,%fg50,%finv1; mul.rn.f32 %ft1,%fg51,%finv1; cvt.rn.satfinite.e4m3x2.f32 %u16,%ft1,%ft0; st.shared.b16 [%rd_oq1+96],%u16;
    mul.rn.f32 %ft0,%fg52,%finv0; mul.rn.f32 %ft1,%fg53,%finv0; cvt.rn.satfinite.e4m3x2.f32 %u16,%ft1,%ft0; st.shared.b16 [%rd_oq0+104],%u16;
    mul.rn.f32 %ft0,%fg54,%finv1; mul.rn.f32 %ft1,%fg55,%finv1; cvt.rn.satfinite.e4m3x2.f32 %u16,%ft1,%ft0; st.shared.b16 [%rd_oq1+104],%u16;
    mul.rn.f32 %ft0,%fg56,%finv0; mul.rn.f32 %ft1,%fg57,%finv0; cvt.rn.satfinite.e4m3x2.f32 %u16,%ft1,%ft0; st.shared.b16 [%rd_oq0+112],%u16;
    mul.rn.f32 %ft0,%fg58,%finv1; mul.rn.f32 %ft1,%fg59,%finv1; cvt.rn.satfinite.e4m3x2.f32 %u16,%ft1,%ft0; st.shared.b16 [%rd_oq1+112],%u16;
    mul.rn.f32 %ft0,%fg60,%finv0; mul.rn.f32 %ft1,%fg61,%finv0; cvt.rn.satfinite.e4m3x2.f32 %u16,%ft1,%ft0; st.shared.b16 [%rd_oq0+120],%u16;
    mul.rn.f32 %ft0,%fg62,%finv1; mul.rn.f32 %ft1,%fg63,%finv1; cvt.rn.satfinite.e4m3x2.f32 %u16,%ft1,%ft0; st.shared.b16 [%rd_oq1+120],%u16;
    bar.sync 0;
    add.u32 %r21,%r6,%r20; cvt.u64.u32 %rd12,%r21;
    add.u32 %r29, %r17, 0; add.u32 %r30, %r7, %r29; setp.lt.u32 %p3, %r30, %r10; @!%p3 bra L_SWFL_0;
    shl.b32 %r21, %r29, 7; add.u32 %r21, %r21, %r20; cvt.u64.u32 %rd13, %r21; add.u64 %rd13, %rd_oq_sm, %rd13;
    ld.shared.v4.u32 {%r22,%r23,%r24,%r25}, [%rd13];
    mul.wide.u32 %rd13, %r30, %r11; add.u64 %rd13, %rd13, %rd12; add.u64 %rd13, %rd19, %rd13;
    st.global.v4.u32 [%rd13], {%r22,%r23,%r24,%r25};
L_SWFL_0:
    add.u32 %r29, %r17, 16; add.u32 %r30, %r7, %r29; setp.lt.u32 %p3, %r30, %r10; @!%p3 bra L_SWFL_16;
    shl.b32 %r21, %r29, 7; add.u32 %r21, %r21, %r20; cvt.u64.u32 %rd13, %r21; add.u64 %rd13, %rd_oq_sm, %rd13;
    ld.shared.v4.u32 {%r22,%r23,%r24,%r25}, [%rd13];
    mul.wide.u32 %rd13, %r30, %r11; add.u64 %rd13, %rd13, %rd12; add.u64 %rd13, %rd19, %rd13;
    st.global.v4.u32 [%rd13], {%r22,%r23,%r24,%r25};
L_SWFL_16:
    add.u32 %r29, %r17, 32; add.u32 %r30, %r7, %r29; setp.lt.u32 %p3, %r30, %r10; @!%p3 bra L_SWFL_32;
    shl.b32 %r21, %r29, 7; add.u32 %r21, %r21, %r20; cvt.u64.u32 %rd13, %r21; add.u64 %rd13, %rd_oq_sm, %rd13;
    ld.shared.v4.u32 {%r22,%r23,%r24,%r25}, [%rd13];
    mul.wide.u32 %rd13, %r30, %r11; add.u64 %rd13, %rd13, %rd12; add.u64 %rd13, %rd19, %rd13;
    st.global.v4.u32 [%rd13], {%r22,%r23,%r24,%r25};
L_SWFL_32:
    add.u32 %r29, %r17, 48; add.u32 %r30, %r7, %r29; setp.lt.u32 %p3, %r30, %r10; @!%p3 bra L_SWFL_48;
    shl.b32 %r21, %r29, 7; add.u32 %r21, %r21, %r20; cvt.u64.u32 %rd13, %r21; add.u64 %rd13, %rd_oq_sm, %rd13;
    ld.shared.v4.u32 {%r22,%r23,%r24,%r25}, [%rd13];
    mul.wide.u32 %rd13, %r30, %r11; add.u64 %rd13, %rd13, %rd12; add.u64 %rd13, %rd19, %rd13;
    st.global.v4.u32 [%rd13], {%r22,%r23,%r24,%r25};
L_SWFL_48:
    ret;
}

// 5. q_blocks_bf16_smalln_dec_1l
//    Split-K 8-warp m16n8k16 Warp-MMA Decode Small-N (single or pair): F32/BF16 X[M, K] @ BF16 W[N, K]^T -> F32 Y[sk, M, N].
//    Grid = (ceil(N/8), ceil(M/16), sk * (1 or 2)), Block = (256, 1, 1). K % (sk * 16) == 0. 0-ULP BI across ALL M.
.visible .entry q_blocks_bf16_smalln_dec_1l(
    .param .u64 p_x, .param .u64 p_wa, .param .u64 p_oa,
    .param .u64 p_wb, .param .u64 p_ob,
    .param .u32 p_M, .param .u32 p_N, .param .u32 p_K, .param .u32 p_x_bf16, .param .u32 p_sk
)
.maxntid 256, 1, 1
{
    .shared .align 16 .f32 s_red[1024];
    .reg .pred %p0, %pxb, %pz1, %p_m0, %p_m1, %pnw, %pc0, %pc1, %pw0;
    .reg .u32 %tx, %warp, %lane, %grp, %tig, %n0, %m0, %r_M, %r_N, %r_K, %r_k, %r_kend, %r_sk, %r_skid, %r_mid, %r_kps, %r_m0, %r_m1, %r_nw, %r_c0, %r_c1, %t;
    .reg .b32 %a0, %a1, %a2, %a3, %b0, %b1;
    .reg .u64 %rd_x, %rd_w, %rd_o, %rd_wb, %rd_ob, %rd_x0, %rd_x1, %rd_w0, %rd_sr, %rd4, %rd5;
    .reg .f32 %fa0, %fa1, %fa2, %fa3, %fb0, %fb1, %fb2, %fb3, %fc0, %fc1, %fc2, %fc3, %fd0, %fd1, %fd2, %fd3;

    ld.param.u64 %rd_x,[p_x]; ld.param.u64 %rd_w,[p_wa]; ld.param.u64 %rd_o,[p_oa];
    ld.param.u64 %rd_wb,[p_wb]; ld.param.u64 %rd_ob,[p_ob];
    ld.param.u32 %r_M,[p_M]; ld.param.u32 %r_N,[p_N]; ld.param.u32 %r_K,[p_K];
    ld.param.u32 %t,[p_x_bf16]; ld.param.u32 %r_sk,[p_sk];
    setp.ne.u32 %pxb, %t, 0;
    mov.u32 %t, %ctaid.z;
    rem.u32 %r_skid, %t, %r_sk;
    div.u32 %r_mid, %t, %r_sk;
    setp.ne.u32 %pz1, %r_mid, 0;
    selp.u64 %rd_w, %rd_wb, %rd_w, %pz1;
    selp.u64 %rd_o, %rd_ob, %rd_o, %pz1;
    // Offset output to split slice: sk_id * M * N * 4 bytes (0 when sk == 1)
    mul.lo.u32 %t, %r_M, %r_N;
    mul.wide.u32 %rd4, %r_skid, %t; shl.b64 %rd4, %rd4, 2; add.u64 %rd_o, %rd_o, %rd4;

    mov.u32 %tx, %tid.x; shr.u32 %warp, %tx, 5; and.b32 %lane, %tx, 31;
    shr.u32 %grp, %lane, 2; and.b32 %tig, %lane, 3;
    mov.u32 %n0, %ctaid.x; shl.b32 %n0, %n0, 3;
    mov.u32 %m0, %ctaid.y; shl.b32 %m0, %m0, 4;

    add.u32 %r_m0, %m0, %grp; add.u32 %r_m1, %r_m0, 8;
    setp.lt.u32 %p_m0, %r_m0, %r_M; setp.lt.u32 %p_m1, %r_m1, %r_M;
    add.u32 %r_nw, %n0, %grp; setp.lt.u32 %pnw, %r_nw, %r_N;
    shl.b32 %t, %tig, 1; add.u32 %r_c0, %n0, %t; add.u32 %r_c1, %r_c0, 1;
    setp.lt.u32 %pc0, %r_c0, %r_N; setp.lt.u32 %pc1, %r_c1, %r_N;

    div.u32 %r_kps, %r_K, %r_sk;
    mul.lo.u32 %t, %r_skid, %r_kps;
    add.u32 %r_kend, %t, %r_kps;
    shl.b32 %r_k, %warp, 4; add.u32 %r_k, %r_k, %t;
    add.u32 %t, %r_k, %tig; add.u32 %t, %t, %tig;
    mul.wide.u32 %rd4, %r_nw, %r_K; cvt.u64.u32 %rd5, %t; add.u64 %rd4, %rd4, %rd5; shl.b64 %rd4, %rd4, 1;
    add.u64 %rd_w0, %rd_w, %rd4;
    mul.wide.u32 %rd_x0, %r_m0, %r_K; add.u64 %rd_x0, %rd_x0, %rd5;
    mul.wide.u32 %rd_x1, %r_m1, %r_K; add.u64 %rd_x1, %rd_x1, %rd5;
    @%pxb shl.b64 %rd_x0, %rd_x0, 1; @!%pxb shl.b64 %rd_x0, %rd_x0, 2;
    @%pxb shl.b64 %rd_x1, %rd_x1, 1; @!%pxb shl.b64 %rd_x1, %rd_x1, 2;
    add.u64 %rd_x0, %rd_x, %rd_x0; add.u64 %rd_x1, %rd_x, %rd_x1;

    mov.f32 %fa0, 0.0; mov.f32 %fa1, 0.0; mov.f32 %fa2, 0.0; mov.f32 %fa3, 0.0;
    @%pxb bra L_SMMA_B16;

L_SMMA_F32:
    setp.ge.u32 %p0, %r_k, %r_kend; @%p0 bra L_SMMA_RED;
    mov.b32 %b0, 0; mov.b32 %b1, 0;
    @%pnw ld.global.nc.b32 %b0, [%rd_w0 +  0];
    @%pnw ld.global.nc.b32 %b1, [%rd_w0 + 16];
    mov.f32 %fb0, 0.0; mov.f32 %fb1, 0.0; mov.f32 %fb2, 0.0; mov.f32 %fb3, 0.0;
    @%p_m0 ld.global.nc.v2.f32 {%fb0, %fb1}, [%rd_x0 +  0];
    @%p_m0 ld.global.nc.v2.f32 {%fb2, %fb3}, [%rd_x0 + 32];
    cvt.rn.bf16x2.f32 %a0, %fb1, %fb0; cvt.rn.bf16x2.f32 %a2, %fb3, %fb2;
    mov.f32 %fb0, 0.0; mov.f32 %fb1, 0.0; mov.f32 %fb2, 0.0; mov.f32 %fb3, 0.0;
    @%p_m1 ld.global.nc.v2.f32 {%fb0, %fb1}, [%rd_x1 +  0];
    @%p_m1 ld.global.nc.v2.f32 {%fb2, %fb3}, [%rd_x1 + 32];
    cvt.rn.bf16x2.f32 %a1, %fb1, %fb0; cvt.rn.bf16x2.f32 %a3, %fb3, %fb2;
    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%fa0,%fa1,%fa2,%fa3}, {%a0,%a1,%a2,%a3}, {%b0,%b1}, {%fa0,%fa1,%fa2,%fa3};
    add.u64 %rd_w0, %rd_w0, 256; add.u64 %rd_x0, %rd_x0, 512; add.u64 %rd_x1, %rd_x1, 512;
    add.u32 %r_k, %r_k, 128; bra L_SMMA_F32;

L_SMMA_B16:
    setp.ge.u32 %p0, %r_k, %r_kend; @%p0 bra L_SMMA_RED;
    mov.b32 %b0, 0; mov.b32 %b1, 0;
    @%pnw ld.global.nc.b32 %b0, [%rd_w0 +  0];
    @%pnw ld.global.nc.b32 %b1, [%rd_w0 + 16];
    mov.b32 %a0, 0; mov.b32 %a2, 0;
    @%p_m0 ld.global.nc.b32 %a0, [%rd_x0 +  0];
    @%p_m0 ld.global.nc.b32 %a2, [%rd_x0 + 16];
    mov.b32 %a1, 0; mov.b32 %a3, 0;
    @%p_m1 ld.global.nc.b32 %a1, [%rd_x1 +  0];
    @%p_m1 ld.global.nc.b32 %a3, [%rd_x1 + 16];
    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%fa0,%fa1,%fa2,%fa3}, {%a0,%a1,%a2,%a3}, {%b0,%b1}, {%fa0,%fa1,%fa2,%fa3};
    add.u64 %rd_w0, %rd_w0, 256; add.u64 %rd_x0, %rd_x0, 256; add.u64 %rd_x1, %rd_x1, 256;
    add.u32 %r_k, %r_k, 128; bra L_SMMA_B16;

L_SMMA_RED:
    mov.u64 %rd_sr, s_red;
    shl.b32 %t, %tx, 4; cvt.u64.u32 %rd4, %t; add.u64 %rd4, %rd_sr, %rd4;
    st.shared.v4.f32 [%rd4], {%fa0, %fa1, %fa2, %fa3};
    bar.sync 0;
    setp.eq.u32 %pw0, %warp, 0; @!%pw0 bra L_SMMA_EXIT;
    shl.b32 %t, %lane, 4; cvt.u64.u32 %rd4, %t; add.u64 %rd4, %rd_sr, %rd4;
    ld.shared.v4.f32 {%fb0,%fb1,%fb2,%fb3}, [%rd4 +  512];
    add.rn.f32 %fa0,%fa0,%fb0; add.rn.f32 %fa1,%fa1,%fb1; add.rn.f32 %fa2,%fa2,%fb2; add.rn.f32 %fa3,%fa3,%fb3;
    ld.shared.v4.f32 {%fb0,%fb1,%fb2,%fb3}, [%rd4 + 1024];
    ld.shared.v4.f32 {%fc0,%fc1,%fc2,%fc3}, [%rd4 + 1536];
    add.rn.f32 %fb0,%fb0,%fc0; add.rn.f32 %fb1,%fb1,%fc1; add.rn.f32 %fb2,%fb2,%fc2; add.rn.f32 %fb3,%fb3,%fc3;
    add.rn.f32 %fa0,%fa0,%fb0; add.rn.f32 %fa1,%fa1,%fb1; add.rn.f32 %fa2,%fa2,%fb2; add.rn.f32 %fa3,%fa3,%fb3;
    ld.shared.v4.f32 {%fb0,%fb1,%fb2,%fb3}, [%rd4 + 2048];
    ld.shared.v4.f32 {%fc0,%fc1,%fc2,%fc3}, [%rd4 + 2560];
    add.rn.f32 %fb0,%fb0,%fc0; add.rn.f32 %fb1,%fb1,%fc1; add.rn.f32 %fb2,%fb2,%fc2; add.rn.f32 %fb3,%fb3,%fc3;
    ld.shared.v4.f32 {%fc0,%fc1,%fc2,%fc3}, [%rd4 + 3072];
    ld.shared.v4.f32 {%fd0,%fd1,%fd2,%fd3}, [%rd4 + 3584];
    add.rn.f32 %fc0,%fc0,%fd0; add.rn.f32 %fc1,%fc1,%fd1; add.rn.f32 %fc2,%fc2,%fd2; add.rn.f32 %fc3,%fc3,%fd3;
    add.rn.f32 %fb0,%fb0,%fc0; add.rn.f32 %fb1,%fb1,%fc1; add.rn.f32 %fb2,%fb2,%fc2; add.rn.f32 %fb3,%fb3,%fc3;
    add.rn.f32 %fa0,%fa0,%fb0; add.rn.f32 %fa1,%fa1,%fb1; add.rn.f32 %fa2,%fa2,%fb2; add.rn.f32 %fa3,%fa3,%fb3;
    @!%p_m0 bra L_SMMA_ST1;
    mul.wide.u32 %rd4, %r_m0, %r_N; cvt.u64.u32 %rd5, %r_c0; add.u64 %rd4, %rd4, %rd5; shl.b64 %rd4, %rd4, 2; add.u64 %rd4, %rd_o, %rd4;
    @%pc0 st.global.f32 [%rd4 + 0], %fa0;
    @%pc1 st.global.f32 [%rd4 + 4], %fa1;
L_SMMA_ST1:
    @!%p_m1 bra L_SMMA_EXIT;
    mul.wide.u32 %rd4, %r_m1, %r_N; cvt.u64.u32 %rd5, %r_c0; add.u64 %rd4, %rd4, %rd5; shl.b64 %rd4, %rd4, 2; add.u64 %rd4, %rd_o, %rd4;
    @%pc0 st.global.f32 [%rd4 + 0], %fa2;
    @%pc1 st.global.f32 [%rd4 + 4], %fa3;
L_SMMA_EXIT:
    ret;
}

// 6. q_blocks_gdn_step_batched_bf16s_v4
//    128-bit coalesced ld/st.global.v4.b32 Batched GDN Decode (BF16 state, d=128). Grid=(nv, 2, B), Block=(128, 1, 1). 0-ULP BI.
.visible .entry q_blocks_gdn_step_batched_bf16s_v4(
    .param .u64 p_qkv, .param .u64 p_a, .param .u64 p_b,
    .param .u64 p_A_log, .param .u64 p_dt_bias,
    .param .u64 p_states, .param .u64 p_out, .param .u64 p_slot_ids,
    .param .u32 p_nk, .param .u32 p_nv, .param .u64 p_slot_stride
)
.maxntid 128, 1, 1
{
    .shared .align 16 .f32 s_q[128];
    .shared .align 16 .f32 s_k[128];
    .shared .align 16 .f32 s_v[64];
    .shared .align 16 .f32 s_wsum[8];
    .shared .align 16 .f32 s_meta[2];
    .shared .align 16 .f32 s_red[256];
    .shared .align 16 .f32 s_red2[256];
    .reg .pred %p0, %p1, %p2, %p3, %p4;
    .reg .u32 %r<32>;
    .reg .u64 %rd<18>;
    .reg .b32 %pk<32>, %t0;
    .reg .f32 %fs<64>, %fp<8>, %fd<8>, %f<20>;
    ld.param.u64 %rd0,[p_qkv]; ld.param.u64 %rd1,[p_a]; ld.param.u64 %rd2,[p_b];
    ld.param.u64 %rd3,[p_A_log]; ld.param.u64 %rd4,[p_dt_bias];
    ld.param.u64 %rd5,[p_states]; ld.param.u64 %rd6,[p_out]; ld.param.u64 %rd7,[p_slot_ids];
    ld.param.u32 %r20,[p_nk]; ld.param.u32 %r21,[p_nv]; ld.param.u64 %rd8,[p_slot_stride];
    mov.u32 %r1, %ctaid.x; mov.u32 %r2, %ctaid.y; mov.u32 %r13, %ctaid.z;
    div.u32 %r26, %r21, %r20; div.u32 %r3, %r1, %r26;
    shl.b32 %r22, %r20, 7; shl.b32 %r23, %r21, 7; shl.b32 %r24, %r22, 1; add.u32 %r24, %r24, %r23;
    mov.u32 %r4, %tid.x; shr.u32 %r5, %r4, 5; and.b32 %r6, %r4, 31;
    shr.u32 %r7, %r6, 3; and.b32 %r8, %r6, 7;
    shl.b32 %r9, %r5, 2; add.u32 %r9, %r9, %r7;
    shl.b32 %r10, %r2, 6; shl.b32 %r11, %r8, 3; add.u32 %r10, %r10, %r11;
    setp.eq.u32 %p1, %r6, 0; setp.eq.u32 %p2, %r5, 0;
    cvt.u64.u32 %rd9, %r13; shl.b64 %rd9, %rd9, 2; add.u64 %rd9, %rd7, %rd9; ld.global.nc.u32 %r12, [%rd9];
    cvt.u64.u32 %rd9, %r12; mul.lo.u64 %rd9, %rd9, %rd8; add.u64 %rd9, %rd5, %rd9;
    shl.b32 %r14, %r1, 15; cvt.u64.u32 %rd10, %r14; add.u64 %rd9, %rd9, %rd10;
    shl.b32 %r14, %r9, 8; shl.b32 %r15, %r10, 1; add.u32 %r14, %r14, %r15;
    cvt.u64.u32 %rd10, %r14; add.u64 %rd9, %rd9, %rd10;
    ld.global.v4.b32 {%pk0,%pk1,%pk2,%pk3}, [%rd9 + 0];
    ld.global.v4.b32 {%pk4,%pk5,%pk6,%pk7}, [%rd9 + 4096];
    ld.global.v4.b32 {%pk8,%pk9,%pk10,%pk11}, [%rd9 + 8192];
    ld.global.v4.b32 {%pk12,%pk13,%pk14,%pk15}, [%rd9 + 12288];
    ld.global.v4.b32 {%pk16,%pk17,%pk18,%pk19}, [%rd9 + 16384];
    ld.global.v4.b32 {%pk20,%pk21,%pk22,%pk23}, [%rd9 + 20480];
    ld.global.v4.b32 {%pk24,%pk25,%pk26,%pk27}, [%rd9 + 24576];
    ld.global.v4.b32 {%pk28,%pk29,%pk30,%pk31}, [%rd9 + 28672];
    cvt.u64.u32 %rd10, %r1; shl.b64 %rd10, %rd10, 1;
    add.u64 %rd11, %rd3, %rd10; ld.global.nc.u16 %r14, [%rd11]; shl.b32 %r14, %r14, 16; mov.b32 %f12, %r14;
    mul.rn.f32 %f12, %f12, 0f3FB8AA3B; ex2.approx.f32 %f12, %f12; neg.f32 %f12, %f12;
    add.u64 %rd11, %rd4, %rd10; ld.global.nc.u16 %r14, [%rd11]; shl.b32 %r14, %r14, 16; mov.b32 %f13, %r14;
    mul.lo.u32 %r14, %r13, %r24;
    shl.b32 %r15, %r3, 7; add.u32 %r15, %r14, %r15; add.u32 %r15, %r15, %r4;
    cvt.u64.u32 %rd10, %r15; shl.b64 %rd10, %rd10, 2; add.u64 %rd10, %rd0, %rd10;
    ld.global.nc.f32 %f0, [%rd10];
    cvt.u64.u32 %rd11, %r22; shl.b64 %rd11, %rd11, 2; add.u64 %rd11, %rd10, %rd11;
    ld.global.nc.f32 %f1, [%rd11];
    mul.rn.f32 %f2, %f0, %f0;
    shfl.sync.bfly.b32 %f3, %f2, 16, 0x1f, 0xffffffff; add.rn.f32 %f2, %f2, %f3;
    shfl.sync.bfly.b32 %f3, %f2,  8, 0x1f, 0xffffffff; add.rn.f32 %f2, %f2, %f3;
    shfl.sync.bfly.b32 %f3, %f2,  4, 0x1f, 0xffffffff; add.rn.f32 %f2, %f2, %f3;
    shfl.sync.bfly.b32 %f3, %f2,  2, 0x1f, 0xffffffff; add.rn.f32 %f2, %f2, %f3;
    shfl.sync.bfly.b32 %f3, %f2,  1, 0x1f, 0xffffffff; add.rn.f32 %f2, %f2, %f3;
    mov.u64 %rd11, s_wsum; cvt.u64.u32 %rd12, %r5; shl.b64 %rd12, %rd12, 2; add.u64 %rd11, %rd11, %rd12;
    @%p1 st.shared.f32 [%rd11], %f2;
    mul.rn.f32 %f16, %f1, %f1;
    shfl.sync.bfly.b32 %f17, %f16, 16, 0x1f, 0xffffffff; add.rn.f32 %f16, %f16, %f17;
    shfl.sync.bfly.b32 %f17, %f16,  8, 0x1f, 0xffffffff; add.rn.f32 %f16, %f16, %f17;
    shfl.sync.bfly.b32 %f17, %f16,  4, 0x1f, 0xffffffff; add.rn.f32 %f16, %f16, %f17;
    shfl.sync.bfly.b32 %f17, %f16,  2, 0x1f, 0xffffffff; add.rn.f32 %f16, %f16, %f17;
    shfl.sync.bfly.b32 %f17, %f16,  1, 0x1f, 0xffffffff; add.rn.f32 %f16, %f16, %f17;
    @%p1 st.shared.f32 [%rd11 + 16], %f16;
    setp.lt.u32 %p4, %r4, 64; @!%p4 bra L_GV4_META;
    shl.b32 %r25, %r22, 1; add.u32 %r16, %r14, %r25;
    shl.b32 %r17, %r1, 7; add.u32 %r16, %r16, %r17;
    shl.b32 %r29, %r2, 6; add.u32 %r16, %r16, %r29; add.u32 %r16, %r16, %r4;
    cvt.u64.u32 %rd13, %r16; shl.b64 %rd13, %rd13, 2; add.u64 %rd13, %rd0, %rd13;
    ld.global.nc.f32 %f6, [%rd13];
    mov.u64 %rd14, s_v; cvt.u64.u32 %rd15, %r4; shl.b64 %rd15, %rd15, 2; add.u64 %rd14, %rd14, %rd15;
    st.shared.f32 [%rd14], %f6;
L_GV4_META:
    setp.ne.u32 %p3, %r4, 0; @%p3 bra L_GV4_S1;
    mul.lo.u32 %r18, %r13, %r21; add.u32 %r18, %r18, %r1;
    cvt.u64.u32 %rd13, %r18; shl.b64 %rd13, %rd13, 2;
    add.u64 %rd14, %rd1, %rd13; ld.global.nc.f32 %f6, [%rd14];
    add.u64 %rd14, %rd2, %rd13; ld.global.nc.f32 %f7, [%rd14];
    mul.rn.f32 %f8, %f7, 0fBFB8AA3B; ex2.approx.f32 %f8, %f8; add.rn.f32 %f8, %f8, 1.0; rcp.approx.f32 %f8, %f8;
    add.rn.f32 %f9, %f6, %f13; setp.gt.f32 %p4, %f9, 20.0; @%p4 bra L_GV4_SP;
    mul.rn.f32 %f10, %f9, 0f3FB8AA3B; ex2.approx.f32 %f10, %f10; add.rn.f32 %f10, %f10, 1.0;
    lg2.approx.f32 %f10, %f10; mul.rn.f32 %f9, %f10, 0f3F317218;
L_GV4_SP:
    mul.rn.f32 %f9, %f12, %f9; mul.rn.f32 %f9, %f9, 0f3FB8AA3B; ex2.approx.f32 %f9, %f9;
    st.shared.f32 [s_meta], %f9; st.shared.f32 [s_meta + 4], %f8;
L_GV4_S1:
    bar.sync 0;
    ld.shared.f32 %f2,[s_wsum]; ld.shared.f32 %f3,[s_wsum+4]; ld.shared.f32 %f4,[s_wsum+8]; ld.shared.f32 %f5,[s_wsum+12];
    add.rn.f32 %f2,%f2,%f3; add.rn.f32 %f4,%f4,%f5; add.rn.f32 %f2,%f2,%f4;
    add.rn.f32 %f2,%f2,0f358637BD; rsqrt.approx.f32 %f2,%f2; mul.rn.f32 %f2,%f2,0f3DB504F3; mul.rn.f32 %f0,%f0,%f2;
    mov.u64 %rd11, s_q; cvt.u64.u32 %rd12, %r4; shl.b64 %rd12, %rd12, 2; add.u64 %rd11, %rd11, %rd12; st.shared.f32 [%rd11], %f0;
    ld.shared.f32 %f2,[s_wsum+16]; ld.shared.f32 %f3,[s_wsum+20]; ld.shared.f32 %f4,[s_wsum+24]; ld.shared.f32 %f5,[s_wsum+28];
    add.rn.f32 %f2,%f2,%f3; add.rn.f32 %f4,%f4,%f5; add.rn.f32 %f2,%f2,%f4;
    add.rn.f32 %f2,%f2,0f358637BD; rsqrt.approx.f32 %f2,%f2; mul.rn.f32 %f1,%f1,%f2;
    mov.u64 %rd11, s_k; add.u64 %rd11, %rd11, %rd12; st.shared.f32 [%rd11], %f1;
    ld.shared.f32 %f14, [s_meta]; ld.shared.f32 %f15, [s_meta + 4];
    bar.sync 0;
    mov.u64 %rd11, s_k; cvt.u64.u32 %rd12, %r9; shl.b64 %rd12, %rd12, 2; add.u64 %rd11, %rd11, %rd12;
    mov.f32 %fp0,0.0; mov.f32 %fp1,0.0; mov.f32 %fp2,0.0; mov.f32 %fp3,0.0;
    mov.f32 %fp4,0.0; mov.f32 %fp5,0.0; mov.f32 %fp6,0.0; mov.f32 %fp7,0.0;
    ld.shared.f32 %f1, [%rd11 + 0];
    shl.b32 %t0,%pk0,16; mov.b32 %fs0,%t0; and.b32 %t0,%pk0,0xFFFF0000; mov.b32 %fs1,%t0; mul.rn.f32 %fs0,%fs0,%f14; mul.rn.f32 %fs1,%fs1,%f14; fma.rn.f32 %fp0,%fs0,%f1,%fp0; fma.rn.f32 %fp1,%fs1,%f1,%fp1;
    shl.b32 %t0,%pk1,16; mov.b32 %fs2,%t0; and.b32 %t0,%pk1,0xFFFF0000; mov.b32 %fs3,%t0; mul.rn.f32 %fs2,%fs2,%f14; mul.rn.f32 %fs3,%fs3,%f14; fma.rn.f32 %fp2,%fs2,%f1,%fp2; fma.rn.f32 %fp3,%fs3,%f1,%fp3;
    shl.b32 %t0,%pk2,16; mov.b32 %fs4,%t0; and.b32 %t0,%pk2,0xFFFF0000; mov.b32 %fs5,%t0; mul.rn.f32 %fs4,%fs4,%f14; mul.rn.f32 %fs5,%fs5,%f14; fma.rn.f32 %fp4,%fs4,%f1,%fp4; fma.rn.f32 %fp5,%fs5,%f1,%fp5;
    shl.b32 %t0,%pk3,16; mov.b32 %fs6,%t0; and.b32 %t0,%pk3,0xFFFF0000; mov.b32 %fs7,%t0; mul.rn.f32 %fs6,%fs6,%f14; mul.rn.f32 %fs7,%fs7,%f14; fma.rn.f32 %fp6,%fs6,%f1,%fp6; fma.rn.f32 %fp7,%fs7,%f1,%fp7;
    ld.shared.f32 %f1, [%rd11 + 64];
    shl.b32 %t0,%pk4,16; mov.b32 %fs8,%t0; and.b32 %t0,%pk4,0xFFFF0000; mov.b32 %fs9,%t0; mul.rn.f32 %fs8,%fs8,%f14; mul.rn.f32 %fs9,%fs9,%f14; fma.rn.f32 %fp0,%fs8,%f1,%fp0; fma.rn.f32 %fp1,%fs9,%f1,%fp1;
    shl.b32 %t0,%pk5,16; mov.b32 %fs10,%t0; and.b32 %t0,%pk5,0xFFFF0000; mov.b32 %fs11,%t0; mul.rn.f32 %fs10,%fs10,%f14; mul.rn.f32 %fs11,%fs11,%f14; fma.rn.f32 %fp2,%fs10,%f1,%fp2; fma.rn.f32 %fp3,%fs11,%f1,%fp3;
    shl.b32 %t0,%pk6,16; mov.b32 %fs12,%t0; and.b32 %t0,%pk6,0xFFFF0000; mov.b32 %fs13,%t0; mul.rn.f32 %fs12,%fs12,%f14; mul.rn.f32 %fs13,%fs13,%f14; fma.rn.f32 %fp4,%fs12,%f1,%fp4; fma.rn.f32 %fp5,%fs13,%f1,%fp5;
    shl.b32 %t0,%pk7,16; mov.b32 %fs14,%t0; and.b32 %t0,%pk7,0xFFFF0000; mov.b32 %fs15,%t0; mul.rn.f32 %fs14,%fs14,%f14; mul.rn.f32 %fs15,%fs15,%f14; fma.rn.f32 %fp6,%fs14,%f1,%fp6; fma.rn.f32 %fp7,%fs15,%f1,%fp7;
    ld.shared.f32 %f1, [%rd11 + 128];
    shl.b32 %t0,%pk8,16; mov.b32 %fs16,%t0; and.b32 %t0,%pk8,0xFFFF0000; mov.b32 %fs17,%t0; mul.rn.f32 %fs16,%fs16,%f14; mul.rn.f32 %fs17,%fs17,%f14; fma.rn.f32 %fp0,%fs16,%f1,%fp0; fma.rn.f32 %fp1,%fs17,%f1,%fp1;
    shl.b32 %t0,%pk9,16; mov.b32 %fs18,%t0; and.b32 %t0,%pk9,0xFFFF0000; mov.b32 %fs19,%t0; mul.rn.f32 %fs18,%fs18,%f14; mul.rn.f32 %fs19,%fs19,%f14; fma.rn.f32 %fp2,%fs18,%f1,%fp2; fma.rn.f32 %fp3,%fs19,%f1,%fp3;
    shl.b32 %t0,%pk10,16; mov.b32 %fs20,%t0; and.b32 %t0,%pk10,0xFFFF0000; mov.b32 %fs21,%t0; mul.rn.f32 %fs20,%fs20,%f14; mul.rn.f32 %fs21,%fs21,%f14; fma.rn.f32 %fp4,%fs20,%f1,%fp4; fma.rn.f32 %fp5,%fs21,%f1,%fp5;
    shl.b32 %t0,%pk11,16; mov.b32 %fs22,%t0; and.b32 %t0,%pk11,0xFFFF0000; mov.b32 %fs23,%t0; mul.rn.f32 %fs22,%fs22,%f14; mul.rn.f32 %fs23,%fs23,%f14; fma.rn.f32 %fp6,%fs22,%f1,%fp6; fma.rn.f32 %fp7,%fs23,%f1,%fp7;
    ld.shared.f32 %f1, [%rd11 + 192];
    shl.b32 %t0,%pk12,16; mov.b32 %fs24,%t0; and.b32 %t0,%pk12,0xFFFF0000; mov.b32 %fs25,%t0; mul.rn.f32 %fs24,%fs24,%f14; mul.rn.f32 %fs25,%fs25,%f14; fma.rn.f32 %fp0,%fs24,%f1,%fp0; fma.rn.f32 %fp1,%fs25,%f1,%fp1;
    shl.b32 %t0,%pk13,16; mov.b32 %fs26,%t0; and.b32 %t0,%pk13,0xFFFF0000; mov.b32 %fs27,%t0; mul.rn.f32 %fs26,%fs26,%f14; mul.rn.f32 %fs27,%fs27,%f14; fma.rn.f32 %fp2,%fs26,%f1,%fp2; fma.rn.f32 %fp3,%fs27,%f1,%fp3;
    shl.b32 %t0,%pk14,16; mov.b32 %fs28,%t0; and.b32 %t0,%pk14,0xFFFF0000; mov.b32 %fs29,%t0; mul.rn.f32 %fs28,%fs28,%f14; mul.rn.f32 %fs29,%fs29,%f14; fma.rn.f32 %fp4,%fs28,%f1,%fp4; fma.rn.f32 %fp5,%fs29,%f1,%fp5;
    shl.b32 %t0,%pk15,16; mov.b32 %fs30,%t0; and.b32 %t0,%pk15,0xFFFF0000; mov.b32 %fs31,%t0; mul.rn.f32 %fs30,%fs30,%f14; mul.rn.f32 %fs31,%fs31,%f14; fma.rn.f32 %fp6,%fs30,%f1,%fp6; fma.rn.f32 %fp7,%fs31,%f1,%fp7;
    ld.shared.f32 %f1, [%rd11 + 256];
    shl.b32 %t0,%pk16,16; mov.b32 %fs32,%t0; and.b32 %t0,%pk16,0xFFFF0000; mov.b32 %fs33,%t0; mul.rn.f32 %fs32,%fs32,%f14; mul.rn.f32 %fs33,%fs33,%f14; fma.rn.f32 %fp0,%fs32,%f1,%fp0; fma.rn.f32 %fp1,%fs33,%f1,%fp1;
    shl.b32 %t0,%pk17,16; mov.b32 %fs34,%t0; and.b32 %t0,%pk17,0xFFFF0000; mov.b32 %fs35,%t0; mul.rn.f32 %fs34,%fs34,%f14; mul.rn.f32 %fs35,%fs35,%f14; fma.rn.f32 %fp2,%fs34,%f1,%fp2; fma.rn.f32 %fp3,%fs35,%f1,%fp3;
    shl.b32 %t0,%pk18,16; mov.b32 %fs36,%t0; and.b32 %t0,%pk18,0xFFFF0000; mov.b32 %fs37,%t0; mul.rn.f32 %fs36,%fs36,%f14; mul.rn.f32 %fs37,%fs37,%f14; fma.rn.f32 %fp4,%fs36,%f1,%fp4; fma.rn.f32 %fp5,%fs37,%f1,%fp5;
    shl.b32 %t0,%pk19,16; mov.b32 %fs38,%t0; and.b32 %t0,%pk19,0xFFFF0000; mov.b32 %fs39,%t0; mul.rn.f32 %fs38,%fs38,%f14; mul.rn.f32 %fs39,%fs39,%f14; fma.rn.f32 %fp6,%fs38,%f1,%fp6; fma.rn.f32 %fp7,%fs39,%f1,%fp7;
    ld.shared.f32 %f1, [%rd11 + 320];
    shl.b32 %t0,%pk20,16; mov.b32 %fs40,%t0; and.b32 %t0,%pk20,0xFFFF0000; mov.b32 %fs41,%t0; mul.rn.f32 %fs40,%fs40,%f14; mul.rn.f32 %fs41,%fs41,%f14; fma.rn.f32 %fp0,%fs40,%f1,%fp0; fma.rn.f32 %fp1,%fs41,%f1,%fp1;
    shl.b32 %t0,%pk21,16; mov.b32 %fs42,%t0; and.b32 %t0,%pk21,0xFFFF0000; mov.b32 %fs43,%t0; mul.rn.f32 %fs42,%fs42,%f14; mul.rn.f32 %fs43,%fs43,%f14; fma.rn.f32 %fp2,%fs42,%f1,%fp2; fma.rn.f32 %fp3,%fs43,%f1,%fp3;
    shl.b32 %t0,%pk22,16; mov.b32 %fs44,%t0; and.b32 %t0,%pk22,0xFFFF0000; mov.b32 %fs45,%t0; mul.rn.f32 %fs44,%fs44,%f14; mul.rn.f32 %fs45,%fs45,%f14; fma.rn.f32 %fp4,%fs44,%f1,%fp4; fma.rn.f32 %fp5,%fs45,%f1,%fp5;
    shl.b32 %t0,%pk23,16; mov.b32 %fs46,%t0; and.b32 %t0,%pk23,0xFFFF0000; mov.b32 %fs47,%t0; mul.rn.f32 %fs46,%fs46,%f14; mul.rn.f32 %fs47,%fs47,%f14; fma.rn.f32 %fp6,%fs46,%f1,%fp6; fma.rn.f32 %fp7,%fs47,%f1,%fp7;
    ld.shared.f32 %f1, [%rd11 + 384];
    shl.b32 %t0,%pk24,16; mov.b32 %fs48,%t0; and.b32 %t0,%pk24,0xFFFF0000; mov.b32 %fs49,%t0; mul.rn.f32 %fs48,%fs48,%f14; mul.rn.f32 %fs49,%fs49,%f14; fma.rn.f32 %fp0,%fs48,%f1,%fp0; fma.rn.f32 %fp1,%fs49,%f1,%fp1;
    shl.b32 %t0,%pk25,16; mov.b32 %fs50,%t0; and.b32 %t0,%pk25,0xFFFF0000; mov.b32 %fs51,%t0; mul.rn.f32 %fs50,%fs50,%f14; mul.rn.f32 %fs51,%fs51,%f14; fma.rn.f32 %fp2,%fs50,%f1,%fp2; fma.rn.f32 %fp3,%fs51,%f1,%fp3;
    shl.b32 %t0,%pk26,16; mov.b32 %fs52,%t0; and.b32 %t0,%pk26,0xFFFF0000; mov.b32 %fs53,%t0; mul.rn.f32 %fs52,%fs52,%f14; mul.rn.f32 %fs53,%fs53,%f14; fma.rn.f32 %fp4,%fs52,%f1,%fp4; fma.rn.f32 %fp5,%fs53,%f1,%fp5;
    shl.b32 %t0,%pk27,16; mov.b32 %fs54,%t0; and.b32 %t0,%pk27,0xFFFF0000; mov.b32 %fs55,%t0; mul.rn.f32 %fs54,%fs54,%f14; mul.rn.f32 %fs55,%fs55,%f14; fma.rn.f32 %fp6,%fs54,%f1,%fp6; fma.rn.f32 %fp7,%fs55,%f1,%fp7;
    ld.shared.f32 %f1, [%rd11 + 448];
    shl.b32 %t0,%pk28,16; mov.b32 %fs56,%t0; and.b32 %t0,%pk28,0xFFFF0000; mov.b32 %fs57,%t0; mul.rn.f32 %fs56,%fs56,%f14; mul.rn.f32 %fs57,%fs57,%f14; fma.rn.f32 %fp0,%fs56,%f1,%fp0; fma.rn.f32 %fp1,%fs57,%f1,%fp1;
    shl.b32 %t0,%pk29,16; mov.b32 %fs58,%t0; and.b32 %t0,%pk29,0xFFFF0000; mov.b32 %fs59,%t0; mul.rn.f32 %fs58,%fs58,%f14; mul.rn.f32 %fs59,%fs59,%f14; fma.rn.f32 %fp2,%fs58,%f1,%fp2; fma.rn.f32 %fp3,%fs59,%f1,%fp3;
    shl.b32 %t0,%pk30,16; mov.b32 %fs60,%t0; and.b32 %t0,%pk30,0xFFFF0000; mov.b32 %fs61,%t0; mul.rn.f32 %fs60,%fs60,%f14; mul.rn.f32 %fs61,%fs61,%f14; fma.rn.f32 %fp4,%fs60,%f1,%fp4; fma.rn.f32 %fp5,%fs61,%f1,%fp5;
    shl.b32 %t0,%pk31,16; mov.b32 %fs62,%t0; and.b32 %t0,%pk31,0xFFFF0000; mov.b32 %fs63,%t0; mul.rn.f32 %fs62,%fs62,%f14; mul.rn.f32 %fs63,%fs63,%f14; fma.rn.f32 %fp6,%fs62,%f1,%fp6; fma.rn.f32 %fp7,%fs63,%f1,%fp7;
    shfl.sync.bfly.b32 %f2,%fp0,16,0x1f,0xffffffff; add.rn.f32 %fp0,%fp0,%f2; shfl.sync.bfly.b32 %f2,%fp0,8,0x1f,0xffffffff; add.rn.f32 %fp0,%fp0,%f2;
    shfl.sync.bfly.b32 %f2,%fp1,16,0x1f,0xffffffff; add.rn.f32 %fp1,%fp1,%f2; shfl.sync.bfly.b32 %f2,%fp1,8,0x1f,0xffffffff; add.rn.f32 %fp1,%fp1,%f2;
    shfl.sync.bfly.b32 %f2,%fp2,16,0x1f,0xffffffff; add.rn.f32 %fp2,%fp2,%f2; shfl.sync.bfly.b32 %f2,%fp2,8,0x1f,0xffffffff; add.rn.f32 %fp2,%fp2,%f2;
    shfl.sync.bfly.b32 %f2,%fp3,16,0x1f,0xffffffff; add.rn.f32 %fp3,%fp3,%f2; shfl.sync.bfly.b32 %f2,%fp3,8,0x1f,0xffffffff; add.rn.f32 %fp3,%fp3,%f2;
    shfl.sync.bfly.b32 %f2,%fp4,16,0x1f,0xffffffff; add.rn.f32 %fp4,%fp4,%f2; shfl.sync.bfly.b32 %f2,%fp4,8,0x1f,0xffffffff; add.rn.f32 %fp4,%fp4,%f2;
    shfl.sync.bfly.b32 %f2,%fp5,16,0x1f,0xffffffff; add.rn.f32 %fp5,%fp5,%f2; shfl.sync.bfly.b32 %f2,%fp5,8,0x1f,0xffffffff; add.rn.f32 %fp5,%fp5,%f2;
    shfl.sync.bfly.b32 %f2,%fp6,16,0x1f,0xffffffff; add.rn.f32 %fp6,%fp6,%f2; shfl.sync.bfly.b32 %f2,%fp6,8,0x1f,0xffffffff; add.rn.f32 %fp6,%fp6,%f2;
    shfl.sync.bfly.b32 %f2,%fp7,16,0x1f,0xffffffff; add.rn.f32 %fp7,%fp7,%f2; shfl.sync.bfly.b32 %f2,%fp7,8,0x1f,0xffffffff; add.rn.f32 %fp7,%fp7,%f2;
    setp.eq.u32 %p0, %r7, 0; @!%p0 bra L_GV4_R1;
    shl.b32 %r14, %r5, 6; shl.b32 %r15, %r8, 3; add.u32 %r14, %r14, %r15;
    mov.u64 %rd13, s_red; cvt.u64.u32 %rd14, %r14; shl.b64 %rd14, %rd14, 2; add.u64 %rd13, %rd13, %rd14;
    st.shared.v4.f32 [%rd13 +  0], {%fp0,%fp1,%fp2,%fp3};
    st.shared.v4.f32 [%rd13 + 16], {%fp4,%fp5,%fp6,%fp7};
L_GV4_R1:
    bar.sync 0;
    shl.b32 %r15, %r8, 3; cvt.u64.u32 %rd14, %r15; shl.b64 %rd14, %rd14, 2;
    mov.u64 %rd13, s_red; add.u64 %rd13, %rd13, %rd14;
    ld.shared.v4.f32 {%fp0,%fp1,%fp2,%fp3}, [%rd13 +   0]; ld.shared.v4.f32 {%f2,%f3,%f4,%f5}, [%rd13 + 256];
    add.rn.f32 %fp0,%fp0,%f2; add.rn.f32 %fp1,%fp1,%f3; add.rn.f32 %fp2,%fp2,%f4; add.rn.f32 %fp3,%fp3,%f5;
    ld.shared.v4.f32 {%f6,%f7,%f8,%f9}, [%rd13 + 512]; ld.shared.v4.f32 {%f2,%f3,%f4,%f5}, [%rd13 + 768];
    add.rn.f32 %f6,%f6,%f2; add.rn.f32 %f7,%f7,%f3; add.rn.f32 %f8,%f8,%f4; add.rn.f32 %f9,%f9,%f5;
    add.rn.f32 %fp0,%fp0,%f6; add.rn.f32 %fp1,%fp1,%f7; add.rn.f32 %fp2,%fp2,%f8; add.rn.f32 %fp3,%fp3,%f9;
    ld.shared.v4.f32 {%fp4,%fp5,%fp6,%fp7}, [%rd13 +  16]; ld.shared.v4.f32 {%f2,%f3,%f4,%f5}, [%rd13 + 272];
    add.rn.f32 %fp4,%fp4,%f2; add.rn.f32 %fp5,%fp5,%f3; add.rn.f32 %fp6,%fp6,%f4; add.rn.f32 %fp7,%fp7,%f5;
    ld.shared.v4.f32 {%f6,%f7,%f8,%f9}, [%rd13 + 528]; ld.shared.v4.f32 {%f2,%f3,%f4,%f5}, [%rd13 + 784];
    add.rn.f32 %f6,%f6,%f2; add.rn.f32 %f7,%f7,%f3; add.rn.f32 %f8,%f8,%f4; add.rn.f32 %f9,%f9,%f5;
    add.rn.f32 %fp4,%fp4,%f6; add.rn.f32 %fp5,%fp5,%f7; add.rn.f32 %fp6,%fp6,%f8; add.rn.f32 %fp7,%fp7,%f9;
    mov.u64 %rd15, s_v; add.u64 %rd15, %rd15, %rd14;
    ld.shared.v4.f32 {%fd0,%fd1,%fd2,%fd3}, [%rd15 +  0]; ld.shared.v4.f32 {%fd4,%fd5,%fd6,%fd7}, [%rd15 + 16];
    sub.rn.f32 %fd0,%fd0,%fp0; mul.rn.f32 %fd0,%fd0,%f15; sub.rn.f32 %fd1,%fd1,%fp1; mul.rn.f32 %fd1,%fd1,%f15;
    sub.rn.f32 %fd2,%fd2,%fp2; mul.rn.f32 %fd2,%fd2,%f15; sub.rn.f32 %fd3,%fd3,%fp3; mul.rn.f32 %fd3,%fd3,%f15;
    sub.rn.f32 %fd4,%fd4,%fp4; mul.rn.f32 %fd4,%fd4,%f15; sub.rn.f32 %fd5,%fd5,%fp5; mul.rn.f32 %fd5,%fd5,%f15;
    sub.rn.f32 %fd6,%fd6,%fp6; mul.rn.f32 %fd6,%fd6,%f15; sub.rn.f32 %fd7,%fd7,%fp7; mul.rn.f32 %fd7,%fd7,%f15;
    mov.u64 %rd15, s_q; add.u64 %rd15, %rd15, %rd12;
    mov.f32 %fp0,0.0; mov.f32 %fp1,0.0; mov.f32 %fp2,0.0; mov.f32 %fp3,0.0;
    mov.f32 %fp4,0.0; mov.f32 %fp5,0.0; mov.f32 %fp6,0.0; mov.f32 %fp7,0.0;
    ld.shared.f32 %f1, [%rd11 + 0]; ld.shared.f32 %f2, [%rd15 + 0];
    fma.rn.f32 %fs0,%f1,%fd0,%fs0; fma.rn.f32 %fp0,%fs0,%f2,%fp0; fma.rn.f32 %fs1,%f1,%fd1,%fs1; fma.rn.f32 %fp1,%fs1,%f2,%fp1; cvt.rn.bf16x2.f32 %pk0,%fs1,%fs0;
    fma.rn.f32 %fs2,%f1,%fd2,%fs2; fma.rn.f32 %fp2,%fs2,%f2,%fp2; fma.rn.f32 %fs3,%f1,%fd3,%fs3; fma.rn.f32 %fp3,%fs3,%f2,%fp3; cvt.rn.bf16x2.f32 %pk1,%fs3,%fs2;
    fma.rn.f32 %fs4,%f1,%fd4,%fs4; fma.rn.f32 %fp4,%fs4,%f2,%fp4; fma.rn.f32 %fs5,%f1,%fd5,%fs5; fma.rn.f32 %fp5,%fs5,%f2,%fp5; cvt.rn.bf16x2.f32 %pk2,%fs5,%fs4;
    fma.rn.f32 %fs6,%f1,%fd6,%fs6; fma.rn.f32 %fp6,%fs6,%f2,%fp6; fma.rn.f32 %fs7,%f1,%fd7,%fs7; fma.rn.f32 %fp7,%fs7,%f2,%fp7; cvt.rn.bf16x2.f32 %pk3,%fs7,%fs6;
    st.global.v4.b32 [%rd9 + 0], {%pk0,%pk1,%pk2,%pk3};
    ld.shared.f32 %f1, [%rd11 + 64]; ld.shared.f32 %f2, [%rd15 + 64];
    fma.rn.f32 %fs8,%f1,%fd0,%fs8; fma.rn.f32 %fp0,%fs8,%f2,%fp0; fma.rn.f32 %fs9,%f1,%fd1,%fs9; fma.rn.f32 %fp1,%fs9,%f2,%fp1; cvt.rn.bf16x2.f32 %pk0,%fs9,%fs8;
    fma.rn.f32 %fs10,%f1,%fd2,%fs10; fma.rn.f32 %fp2,%fs10,%f2,%fp2; fma.rn.f32 %fs11,%f1,%fd3,%fs11; fma.rn.f32 %fp3,%fs11,%f2,%fp3; cvt.rn.bf16x2.f32 %pk1,%fs11,%fs10;
    fma.rn.f32 %fs12,%f1,%fd4,%fs12; fma.rn.f32 %fp4,%fs12,%f2,%fp4; fma.rn.f32 %fs13,%f1,%fd5,%fs13; fma.rn.f32 %fp5,%fs13,%f2,%fp5; cvt.rn.bf16x2.f32 %pk2,%fs13,%fs12;
    fma.rn.f32 %fs14,%f1,%fd6,%fs14; fma.rn.f32 %fp6,%fs14,%f2,%fp6; fma.rn.f32 %fs15,%f1,%fd7,%fs15; fma.rn.f32 %fp7,%fs15,%f2,%fp7; cvt.rn.bf16x2.f32 %pk3,%fs15,%fs14;
    st.global.v4.b32 [%rd9 + 4096], {%pk0,%pk1,%pk2,%pk3};
    ld.shared.f32 %f1, [%rd11 + 128]; ld.shared.f32 %f2, [%rd15 + 128];
    fma.rn.f32 %fs16,%f1,%fd0,%fs16; fma.rn.f32 %fp0,%fs16,%f2,%fp0; fma.rn.f32 %fs17,%f1,%fd1,%fs17; fma.rn.f32 %fp1,%fs17,%f2,%fp1; cvt.rn.bf16x2.f32 %pk0,%fs17,%fs16;
    fma.rn.f32 %fs18,%f1,%fd2,%fs18; fma.rn.f32 %fp2,%fs18,%f2,%fp2; fma.rn.f32 %fs19,%f1,%fd3,%fs19; fma.rn.f32 %fp3,%fs19,%f2,%fp3; cvt.rn.bf16x2.f32 %pk1,%fs19,%fs18;
    fma.rn.f32 %fs20,%f1,%fd4,%fs20; fma.rn.f32 %fp4,%fs20,%f2,%fp4; fma.rn.f32 %fs21,%f1,%fd5,%fs21; fma.rn.f32 %fp5,%fs21,%f2,%fp5; cvt.rn.bf16x2.f32 %pk2,%fs21,%fs20;
    fma.rn.f32 %fs22,%f1,%fd6,%fs22; fma.rn.f32 %fp6,%fs22,%f2,%fp6; fma.rn.f32 %fs23,%f1,%fd7,%fs23; fma.rn.f32 %fp7,%fs23,%f2,%fp7; cvt.rn.bf16x2.f32 %pk3,%fs23,%fs22;
    st.global.v4.b32 [%rd9 + 8192], {%pk0,%pk1,%pk2,%pk3};
    ld.shared.f32 %f1, [%rd11 + 192]; ld.shared.f32 %f2, [%rd15 + 192];
    fma.rn.f32 %fs24,%f1,%fd0,%fs24; fma.rn.f32 %fp0,%fs24,%f2,%fp0; fma.rn.f32 %fs25,%f1,%fd1,%fs25; fma.rn.f32 %fp1,%fs25,%f2,%fp1; cvt.rn.bf16x2.f32 %pk0,%fs25,%fs24;
    fma.rn.f32 %fs26,%f1,%fd2,%fs26; fma.rn.f32 %fp2,%fs26,%f2,%fp2; fma.rn.f32 %fs27,%f1,%fd3,%fs27; fma.rn.f32 %fp3,%fs27,%f2,%fp3; cvt.rn.bf16x2.f32 %pk1,%fs27,%fs26;
    fma.rn.f32 %fs28,%f1,%fd4,%fs28; fma.rn.f32 %fp4,%fs28,%f2,%fp4; fma.rn.f32 %fs29,%f1,%fd5,%fs29; fma.rn.f32 %fp5,%fs29,%f2,%fp5; cvt.rn.bf16x2.f32 %pk2,%fs29,%fs28;
    fma.rn.f32 %fs30,%f1,%fd6,%fs30; fma.rn.f32 %fp6,%fs30,%f2,%fp6; fma.rn.f32 %fs31,%f1,%fd7,%fs31; fma.rn.f32 %fp7,%fs31,%f2,%fp7; cvt.rn.bf16x2.f32 %pk3,%fs31,%fs30;
    st.global.v4.b32 [%rd9 + 12288], {%pk0,%pk1,%pk2,%pk3};
    ld.shared.f32 %f1, [%rd11 + 256]; ld.shared.f32 %f2, [%rd15 + 256];
    fma.rn.f32 %fs32,%f1,%fd0,%fs32; fma.rn.f32 %fp0,%fs32,%f2,%fp0; fma.rn.f32 %fs33,%f1,%fd1,%fs33; fma.rn.f32 %fp1,%fs33,%f2,%fp1; cvt.rn.bf16x2.f32 %pk0,%fs33,%fs32;
    fma.rn.f32 %fs34,%f1,%fd2,%fs34; fma.rn.f32 %fp2,%fs34,%f2,%fp2; fma.rn.f32 %fs35,%f1,%fd3,%fs35; fma.rn.f32 %fp3,%fs35,%f2,%fp3; cvt.rn.bf16x2.f32 %pk1,%fs35,%fs34;
    fma.rn.f32 %fs36,%f1,%fd4,%fs36; fma.rn.f32 %fp4,%fs36,%f2,%fp4; fma.rn.f32 %fs37,%f1,%fd5,%fs37; fma.rn.f32 %fp5,%fs37,%f2,%fp5; cvt.rn.bf16x2.f32 %pk2,%fs37,%fs36;
    fma.rn.f32 %fs38,%f1,%fd6,%fs38; fma.rn.f32 %fp6,%fs38,%f2,%fp6; fma.rn.f32 %fs39,%f1,%fd7,%fs39; fma.rn.f32 %fp7,%fs39,%f2,%fp7; cvt.rn.bf16x2.f32 %pk3,%fs39,%fs38;
    st.global.v4.b32 [%rd9 + 16384], {%pk0,%pk1,%pk2,%pk3};
    ld.shared.f32 %f1, [%rd11 + 320]; ld.shared.f32 %f2, [%rd15 + 320];
    fma.rn.f32 %fs40,%f1,%fd0,%fs40; fma.rn.f32 %fp0,%fs40,%f2,%fp0; fma.rn.f32 %fs41,%f1,%fd1,%fs41; fma.rn.f32 %fp1,%fs41,%f2,%fp1; cvt.rn.bf16x2.f32 %pk0,%fs41,%fs40;
    fma.rn.f32 %fs42,%f1,%fd2,%fs42; fma.rn.f32 %fp2,%fs42,%f2,%fp2; fma.rn.f32 %fs43,%f1,%fd3,%fs43; fma.rn.f32 %fp3,%fs43,%f2,%fp3; cvt.rn.bf16x2.f32 %pk1,%fs43,%fs42;
    fma.rn.f32 %fs44,%f1,%fd4,%fs44; fma.rn.f32 %fp4,%fs44,%f2,%fp4; fma.rn.f32 %fs45,%f1,%fd5,%fs45; fma.rn.f32 %fp5,%fs45,%f2,%fp5; cvt.rn.bf16x2.f32 %pk2,%fs45,%fs44;
    fma.rn.f32 %fs46,%f1,%fd6,%fs46; fma.rn.f32 %fp6,%fs46,%f2,%fp6; fma.rn.f32 %fs47,%f1,%fd7,%fs47; fma.rn.f32 %fp7,%fs47,%f2,%fp7; cvt.rn.bf16x2.f32 %pk3,%fs47,%fs46;
    st.global.v4.b32 [%rd9 + 20480], {%pk0,%pk1,%pk2,%pk3};
    ld.shared.f32 %f1, [%rd11 + 384]; ld.shared.f32 %f2, [%rd15 + 384];
    fma.rn.f32 %fs48,%f1,%fd0,%fs48; fma.rn.f32 %fp0,%fs48,%f2,%fp0; fma.rn.f32 %fs49,%f1,%fd1,%fs49; fma.rn.f32 %fp1,%fs49,%f2,%fp1; cvt.rn.bf16x2.f32 %pk0,%fs49,%fs48;
    fma.rn.f32 %fs50,%f1,%fd2,%fs50; fma.rn.f32 %fp2,%fs50,%f2,%fp2; fma.rn.f32 %fs51,%f1,%fd3,%fs51; fma.rn.f32 %fp3,%fs51,%f2,%fp3; cvt.rn.bf16x2.f32 %pk1,%fs51,%fs50;
    fma.rn.f32 %fs52,%f1,%fd4,%fs52; fma.rn.f32 %fp4,%fs52,%f2,%fp4; fma.rn.f32 %fs53,%f1,%fd5,%fs53; fma.rn.f32 %fp5,%fs53,%f2,%fp5; cvt.rn.bf16x2.f32 %pk2,%fs53,%fs52;
    fma.rn.f32 %fs54,%f1,%fd6,%fs54; fma.rn.f32 %fp6,%fs54,%f2,%fp6; fma.rn.f32 %fs55,%f1,%fd7,%fs55; fma.rn.f32 %fp7,%fs55,%f2,%fp7; cvt.rn.bf16x2.f32 %pk3,%fs55,%fs54;
    st.global.v4.b32 [%rd9 + 24576], {%pk0,%pk1,%pk2,%pk3};
    ld.shared.f32 %f1, [%rd11 + 448]; ld.shared.f32 %f2, [%rd15 + 448];
    fma.rn.f32 %fs56,%f1,%fd0,%fs56; fma.rn.f32 %fp0,%fs56,%f2,%fp0; fma.rn.f32 %fs57,%f1,%fd1,%fs57; fma.rn.f32 %fp1,%fs57,%f2,%fp1; cvt.rn.bf16x2.f32 %pk0,%fs57,%fs56;
    fma.rn.f32 %fs58,%f1,%fd2,%fs58; fma.rn.f32 %fp2,%fs58,%f2,%fp2; fma.rn.f32 %fs59,%f1,%fd3,%fs59; fma.rn.f32 %fp3,%fs59,%f2,%fp3; cvt.rn.bf16x2.f32 %pk1,%fs59,%fs58;
    fma.rn.f32 %fs60,%f1,%fd4,%fs60; fma.rn.f32 %fp4,%fs60,%f2,%fp4; fma.rn.f32 %fs61,%f1,%fd5,%fs61; fma.rn.f32 %fp5,%fs61,%f2,%fp5; cvt.rn.bf16x2.f32 %pk2,%fs61,%fs60;
    fma.rn.f32 %fs62,%f1,%fd6,%fs62; fma.rn.f32 %fp6,%fs62,%f2,%fp6; fma.rn.f32 %fs63,%f1,%fd7,%fs63; fma.rn.f32 %fp7,%fs63,%f2,%fp7; cvt.rn.bf16x2.f32 %pk3,%fs63,%fs62;
    st.global.v4.b32 [%rd9 + 28672], {%pk0,%pk1,%pk2,%pk3};
    shfl.sync.bfly.b32 %f2,%fp0,16,0x1f,0xffffffff; add.rn.f32 %fp0,%fp0,%f2; shfl.sync.bfly.b32 %f2,%fp0,8,0x1f,0xffffffff; add.rn.f32 %fp0,%fp0,%f2;
    shfl.sync.bfly.b32 %f2,%fp1,16,0x1f,0xffffffff; add.rn.f32 %fp1,%fp1,%f2; shfl.sync.bfly.b32 %f2,%fp1,8,0x1f,0xffffffff; add.rn.f32 %fp1,%fp1,%f2;
    shfl.sync.bfly.b32 %f2,%fp2,16,0x1f,0xffffffff; add.rn.f32 %fp2,%fp2,%f2; shfl.sync.bfly.b32 %f2,%fp2,8,0x1f,0xffffffff; add.rn.f32 %fp2,%fp2,%f2;
    shfl.sync.bfly.b32 %f2,%fp3,16,0x1f,0xffffffff; add.rn.f32 %fp3,%fp3,%f2; shfl.sync.bfly.b32 %f2,%fp3,8,0x1f,0xffffffff; add.rn.f32 %fp3,%fp3,%f2;
    shfl.sync.bfly.b32 %f2,%fp4,16,0x1f,0xffffffff; add.rn.f32 %fp4,%fp4,%f2; shfl.sync.bfly.b32 %f2,%fp4,8,0x1f,0xffffffff; add.rn.f32 %fp4,%fp4,%f2;
    shfl.sync.bfly.b32 %f2,%fp5,16,0x1f,0xffffffff; add.rn.f32 %fp5,%fp5,%f2; shfl.sync.bfly.b32 %f2,%fp5,8,0x1f,0xffffffff; add.rn.f32 %fp5,%fp5,%f2;
    shfl.sync.bfly.b32 %f2,%fp6,16,0x1f,0xffffffff; add.rn.f32 %fp6,%fp6,%f2; shfl.sync.bfly.b32 %f2,%fp6,8,0x1f,0xffffffff; add.rn.f32 %fp6,%fp6,%f2;
    shfl.sync.bfly.b32 %f2,%fp7,16,0x1f,0xffffffff; add.rn.f32 %fp7,%fp7,%f2; shfl.sync.bfly.b32 %f2,%fp7,8,0x1f,0xffffffff; add.rn.f32 %fp7,%fp7,%f2;
    @!%p0 bra L_GV4_R2;
    shl.b32 %r14, %r5, 6; shl.b32 %r15, %r8, 3; add.u32 %r14, %r14, %r15;
    mov.u64 %rd13, s_red2; cvt.u64.u32 %rd14, %r14; shl.b64 %rd14, %rd14, 2; add.u64 %rd13, %rd13, %rd14;
    st.shared.v4.f32 [%rd13 +  0], {%fp0,%fp1,%fp2,%fp3};
    st.shared.v4.f32 [%rd13 + 16], {%fp4,%fp5,%fp6,%fp7};
L_GV4_R2:
    bar.sync 0;
    and.pred %p3, %p2, %p0; @!%p3 bra L_GV4_DONE;
    shl.b32 %r15, %r8, 3; cvt.u64.u32 %rd14, %r15; shl.b64 %rd14, %rd14, 2;
    mov.u64 %rd13, s_red2; add.u64 %rd13, %rd13, %rd14;
    ld.shared.v4.f32 {%fp0,%fp1,%fp2,%fp3}, [%rd13 +   0]; ld.shared.v4.f32 {%f2,%f3,%f4,%f5}, [%rd13 + 256];
    add.rn.f32 %fp0,%fp0,%f2; add.rn.f32 %fp1,%fp1,%f3; add.rn.f32 %fp2,%fp2,%f4; add.rn.f32 %fp3,%fp3,%f5;
    ld.shared.v4.f32 {%f6,%f7,%f8,%f9}, [%rd13 + 512]; ld.shared.v4.f32 {%f2,%f3,%f4,%f5}, [%rd13 + 768];
    add.rn.f32 %f6,%f6,%f2; add.rn.f32 %f7,%f7,%f3; add.rn.f32 %f8,%f8,%f4; add.rn.f32 %f9,%f9,%f5;
    add.rn.f32 %fp0,%fp0,%f6; add.rn.f32 %fp1,%fp1,%f7; add.rn.f32 %fp2,%fp2,%f8; add.rn.f32 %fp3,%fp3,%f9;
    ld.shared.v4.f32 {%fp4,%fp5,%fp6,%fp7}, [%rd13 +  16]; ld.shared.v4.f32 {%f2,%f3,%f4,%f5}, [%rd13 + 272];
    add.rn.f32 %fp4,%fp4,%f2; add.rn.f32 %fp5,%fp5,%f3; add.rn.f32 %fp6,%fp6,%f4; add.rn.f32 %fp7,%fp7,%f5;
    ld.shared.v4.f32 {%f6,%f7,%f8,%f9}, [%rd13 + 528]; ld.shared.v4.f32 {%f2,%f3,%f4,%f5}, [%rd13 + 784];
    add.rn.f32 %f6,%f6,%f2; add.rn.f32 %f7,%f7,%f3; add.rn.f32 %f8,%f8,%f4; add.rn.f32 %f9,%f9,%f5;
    add.rn.f32 %fp4,%fp4,%f6; add.rn.f32 %fp5,%fp5,%f7; add.rn.f32 %fp6,%fp6,%f8; add.rn.f32 %fp7,%fp7,%f9;
    mul.lo.u32 %r16, %r13, %r23; shl.b32 %r17, %r1, 7; add.u32 %r16, %r16, %r17; add.u32 %r16, %r16, %r10;
    cvt.u64.u32 %rd15, %r16; shl.b64 %rd15, %rd15, 2; add.u64 %rd15, %rd6, %rd15;
    st.global.v4.f32 [%rd15 +  0], {%fp0,%fp1,%fp2,%fp3};
    st.global.v4.f32 [%rd15 + 16], {%fp4,%fp5,%fp6,%fp7};
L_GV4_DONE:
    ret;
}

// 7. q_blocks_gqa_paged_decode_splitk_tc_async
//    4-warp (128t) cp.async-pipelined Tensor-Core (m16n8k16 + ldmatrix.x4.trans) Paged GQA Decode Split-K (d=256).
//    102,400 B dyn SMEM (2 CTAs/SM). Grid = (nkv, B, num_splits), Block = (128, 1, 1). 0-ULP BI.
.visible .entry q_blocks_gqa_paged_decode_splitk_tc_async(
    .param .u64 p_q, .param .u64 p_k_pool, .param .u64 p_v_pool, .param .u64 p_block_tables,
    .param .u64 p_slot_ids, .param .u64 p_pos_arr, .param .u64 p_part_o, .param .u64 p_part_ml,
    .param .u32 p_max_blocks, .param .u32 p_nq, .param .u32 p_nkv, .param .u32 p_num_splits, .param .u32 p_is_batched
) .maxntid 128, 1, 1 {
    .shared .align 16 .f32 s_ml[64];
    .reg .pred %p<14>, %p_act, %p_hasn;
    .reg .u32 %r<48>, %r_tid, %r_w, %r_l, %r_gid, %r_t4, %r_kvh, %r_bi, %r_sp, %r_grp;
    .reg .u32 %r_mb, %r_nq, %r_nkv, %r_ns, %r_sid, %r_seq, %r_b0, %r_b1, %r_et, %r_lb, %r_pb, %r_tok0, %r_st, %r_ntok0;
    .reg .b32 %qa<4>, %kb<8>, %pa<4>, %vb<4>, %z0;
    .reg .u64 %rd<24>, %rd_bt, %rd_bb, %rd_tb, %rd_kb, %rd_vb, %rd_sq, %rd_sk0, %rd_sk1, %rd_sv, %rd_sk, %rd_gk, %rd_gv;
    .reg .u64 %rd_skw, %rd_skr0, %rd_skr8;
    .reg .f32 %fo<64>, %fs<8>, %fm, %fl, %fm_t, %fm_n, %fa, %fl_t, %ft0, %ft1, %f<8>;
    ld.param.u64 %rd0,[p_q]; ld.param.u64 %rd1,[p_k_pool]; ld.param.u64 %rd2,[p_v_pool]; ld.param.u64 %rd3,[p_block_tables];
    ld.param.u64 %rd4,[p_slot_ids]; ld.param.u64 %rd5,[p_pos_arr]; ld.param.u64 %rd6,[p_part_o]; ld.param.u64 %rd7,[p_part_ml];
    ld.param.u32 %r_mb,[p_max_blocks]; ld.param.u32 %r_nq,[p_nq]; ld.param.u32 %r_nkv,[p_nkv]; ld.param.u32 %r_ns,[p_num_splits]; ld.param.u32 %r0,[p_is_batched];
    mov.u32 %r_tid,%tid.x; shr.u32 %r_w,%r_tid,5; and.b32 %r_l,%r_tid,31; shr.u32 %r_gid,%r_l,2; and.b32 %r_t4,%r_l,3;
    mov.u32 %r_kvh,%ctaid.x; mov.u32 %r_bi,%ctaid.y; mov.u32 %r_sp,%ctaid.z; div.u32 %r_grp,%r_nq,%r_nkv;
    setp.lt.u32 %p_act,%r_gid,%r_grp; mov.b32 %z0,0;
    setp.ne.u32 %p0,%r0,0; selp.u32 %r1,%r_bi,0,%p0;
    cvt.u64.u32 %rd8,%r1; shl.b64 %rd8,%rd8,2;
    add.u64 %rd9,%rd4,%rd8; ld.global.nc.u32 %r_sid,[%rd9];
    add.u64 %rd9,%rd5,%rd8; ld.global.nc.u32 %r_seq,[%rd9];
    @!%p0 add.u32 %r_seq,%r_seq,%r_bi; add.u32 %r_seq,%r_seq,1;
    add.u32 %r2,%r_seq,63; shr.u32 %r2,%r2,6;
    add.u32 %r3,%r2,%r_ns; sub.u32 %r3,%r3,1; div.u32 %r3,%r3,%r_ns;
    mul.lo.u32 %r_b0,%r_sp,%r3; add.u32 %r_b1,%r_b0,%r3; min.u32 %r_b1,%r_b1,%r2;
    mov.f32 %fm,0fF149F2CA; mov.f32 %fl,0.0;
    mov.f32 %fo0,0.0; mov.f32 %fo1,0.0; mov.f32 %fo2,0.0; mov.f32 %fo3,0.0; mov.f32 %fo4,0.0; mov.f32 %fo5,0.0; mov.f32 %fo6,0.0; mov.f32 %fo7,0.0; mov.f32 %fo8,0.0; mov.f32 %fo9,0.0; mov.f32 %fo10,0.0; mov.f32 %fo11,0.0; mov.f32 %fo12,0.0; mov.f32 %fo13,0.0; mov.f32 %fo14,0.0; mov.f32 %fo15,0.0;
    mov.f32 %fo16,0.0; mov.f32 %fo17,0.0; mov.f32 %fo18,0.0; mov.f32 %fo19,0.0; mov.f32 %fo20,0.0; mov.f32 %fo21,0.0; mov.f32 %fo22,0.0; mov.f32 %fo23,0.0; mov.f32 %fo24,0.0; mov.f32 %fo25,0.0; mov.f32 %fo26,0.0; mov.f32 %fo27,0.0; mov.f32 %fo28,0.0; mov.f32 %fo29,0.0; mov.f32 %fo30,0.0; mov.f32 %fo31,0.0;
    mov.f32 %fo32,0.0; mov.f32 %fo33,0.0; mov.f32 %fo34,0.0; mov.f32 %fo35,0.0; mov.f32 %fo36,0.0; mov.f32 %fo37,0.0; mov.f32 %fo38,0.0; mov.f32 %fo39,0.0; mov.f32 %fo40,0.0; mov.f32 %fo41,0.0; mov.f32 %fo42,0.0; mov.f32 %fo43,0.0; mov.f32 %fo44,0.0; mov.f32 %fo45,0.0; mov.f32 %fo46,0.0; mov.f32 %fo47,0.0;
    mov.f32 %fo48,0.0; mov.f32 %fo49,0.0; mov.f32 %fo50,0.0; mov.f32 %fo51,0.0; mov.f32 %fo52,0.0; mov.f32 %fo53,0.0; mov.f32 %fo54,0.0; mov.f32 %fo55,0.0; mov.f32 %fo56,0.0; mov.f32 %fo57,0.0; mov.f32 %fo58,0.0; mov.f32 %fo59,0.0; mov.f32 %fo60,0.0; mov.f32 %fo61,0.0; mov.f32 %fo62,0.0; mov.f32 %fo63,0.0;
    setp.ge.u32 %p1,%r_b0,%r_b1; @%p1 bra L_TC_EMPTY;
    mul.lo.u32 %r10,%r_bi,%r_nq; mul.lo.u32 %r11,%r_kvh,%r_grp; add.u32 %r10,%r10,%r11;
    mov.u64 %rd_sq, s_dyn;
    setp.lt.u32 %p2,%r_w,%r_grp;
    shl.b32 %r12,%r_w,9; shl.b32 %r13,%r_l,4; add.u32 %r12,%r12,%r13; cvt.u64.u32 %rd10,%r12; add.u64 %rd10,%rd_sq,%rd10;
    mov.b32 %qa0,0; mov.b32 %qa1,0; mov.b32 %qa2,0; mov.b32 %qa3,0; @!%p2 bra L_Q0_ST;
    add.u32 %r14,%r10,%r_w; shl.b32 %r14,%r14,8; shl.b32 %r15,%r_l,3; add.u32 %r14,%r14,%r15;
    cvt.u64.u32 %rd11,%r14; shl.b64 %rd11,%rd11,2; add.u64 %rd11,%rd0,%rd11;
    ld.global.nc.v4.f32 {%f0,%f1,%f2,%f3},[%rd11+0]; ld.global.nc.v4.f32 {%f4,%f5,%f6,%f7},[%rd11+16];
    mul.rn.f32 %f0,%f0,0f3D800000; mul.rn.f32 %f1,%f1,0f3D800000; mul.rn.f32 %f2,%f2,0f3D800000; mul.rn.f32 %f3,%f3,0f3D800000;
    mul.rn.f32 %f4,%f4,0f3D800000; mul.rn.f32 %f5,%f5,0f3D800000; mul.rn.f32 %f6,%f6,0f3D800000; mul.rn.f32 %f7,%f7,0f3D800000;
    cvt.rn.bf16x2.f32 %qa0,%f1,%f0; cvt.rn.bf16x2.f32 %qa1,%f3,%f2; cvt.rn.bf16x2.f32 %qa2,%f5,%f4; cvt.rn.bf16x2.f32 %qa3,%f7,%f6;
L_Q0_ST: st.shared.v4.b32 [%rd10],{%qa0,%qa1,%qa2,%qa3};
    add.u32 %r16,%r_w,4; setp.lt.u32 %p2,%r16,%r_grp;
    mov.b32 %qa0,0; mov.b32 %qa1,0; mov.b32 %qa2,0; mov.b32 %qa3,0; @!%p2 bra L_Q1_ST;
    add.u32 %r14,%r10,%r16; shl.b32 %r14,%r14,8; shl.b32 %r15,%r_l,3; add.u32 %r14,%r14,%r15;
    cvt.u64.u32 %rd11,%r14; shl.b64 %rd11,%rd11,2; add.u64 %rd11,%rd0,%rd11;
    ld.global.nc.v4.f32 {%f0,%f1,%f2,%f3},[%rd11+0]; ld.global.nc.v4.f32 {%f4,%f5,%f6,%f7},[%rd11+16];
    mul.rn.f32 %f0,%f0,0f3D800000; mul.rn.f32 %f1,%f1,0f3D800000; mul.rn.f32 %f2,%f2,0f3D800000; mul.rn.f32 %f3,%f3,0f3D800000;
    mul.rn.f32 %f4,%f4,0f3D800000; mul.rn.f32 %f5,%f5,0f3D800000; mul.rn.f32 %f6,%f6,0f3D800000; mul.rn.f32 %f7,%f7,0f3D800000;
    cvt.rn.bf16x2.f32 %qa0,%f1,%f0; cvt.rn.bf16x2.f32 %qa1,%f3,%f2; cvt.rn.bf16x2.f32 %qa2,%f5,%f4; cvt.rn.bf16x2.f32 %qa3,%f7,%f6;
L_Q1_ST: st.shared.v4.b32 [%rd10+2048],{%qa0,%qa1,%qa2,%qa3};
    bar.sync 0;
    shl.b32 %r12,%r_gid,9; shl.b32 %r13,%r_t4,4; add.u32 %r12,%r12,%r13; cvt.u64.u32 %rd12,%r12; add.u64 %rd_sq,%rd_sq,%rd12;
    shl.b32 %r12,%r_w,13; cvt.u64.u32 %rd12,%r12; mov.u64 %rd8,s_dyn; add.u64 %rd8,%rd8,%rd12;
    add.u64 %rd_sk0,%rd8,4096; add.u64 %rd_sk1,%rd8,36864; add.u64 %rd_sv,%rd8,69632;
    shl.b32 %r14,%r_l,4; cvt.u64.u32 %rd_skw,%r14;
    shl.b32 %r15,%r_gid,9; shl.b32 %r16,%r_t4,4; add.u32 %r15,%r15,%r16; cvt.u64.u32 %rd_skr0,%r15; add.u64 %rd_skr8,%rd_skr0,4096;
    shl.b32 %r_et,%r_b1,6; min.u32 %r_et,%r_et,%r_seq;
    cvt.u64.u32 %rd8,%r_nkv; shl.b64 %rd_bb,%rd8,15; shl.b64 %rd_tb,%rd8,9;
    shl.b32 %r18,%r_kvh,9; cvt.u64.u32 %rd8,%r18;
    shl.b32 %r19,%r_w,4; cvt.u64.u32 %rd9,%r19; mul.lo.u64 %rd9,%rd9,%rd_tb;
    add.u64 %rd8,%rd8,%rd9; add.u64 %rd8,%rd8,%rd_skw;
    add.u64 %rd_kb,%rd1,%rd8; add.u64 %rd_vb,%rd2,%rd8;
    mul.lo.u32 %r18,%r_sid,%r_mb; cvt.u64.u32 %rd8,%r18; shl.b64 %rd8,%rd8,2; add.u64 %rd_bt,%rd3,%rd8;
    mov.u32 %r_lb,%r_b0; mov.u32 %r_st, 0;
    shl.b32 %r_tok0,%r_lb,6; shl.b32 %r20,%r_w,4; add.u32 %r_tok0,%r_tok0,%r20;
    setp.ge.u32 %p2,%r_tok0,%r_et; @%p2 bra L_TC_MERGE;
    cvt.u64.u32 %rd8,%r_lb; shl.b64 %rd8,%rd8,2; add.u64 %rd8,%rd_bt,%rd8; ld.global.nc.u32 %r_pb,[%rd8];
    cvt.u64.u32 %rd8,%r_pb; mul.lo.u64 %rd8,%rd8,%rd_bb; add.u64 %rd_gk,%rd_kb,%rd8;
    add.u64 %rd10,%rd_sk0,%rd_skw;
    add.u32 %r21,%r_tok0,0; setp.lt.u32 %p3,%r21,%r_et; selp.u32 %r22,16,0,%p3; cp.async.cg.shared.global [%rd10 + 0], [%rd_gk], 16, %r22;
    add.u32 %r21,%r_tok0,1; setp.lt.u32 %p3,%r21,%r_et; selp.u32 %r22,16,0,%p3; add.u64 %rd_gk,%rd_gk,%rd_tb; cp.async.cg.shared.global [%rd10 + 512], [%rd_gk], 16, %r22;
    add.u32 %r21,%r_tok0,2; setp.lt.u32 %p3,%r21,%r_et; selp.u32 %r22,16,0,%p3; add.u64 %rd_gk,%rd_gk,%rd_tb; cp.async.cg.shared.global [%rd10 + 1024], [%rd_gk], 16, %r22;
    add.u32 %r21,%r_tok0,3; setp.lt.u32 %p3,%r21,%r_et; selp.u32 %r22,16,0,%p3; add.u64 %rd_gk,%rd_gk,%rd_tb; cp.async.cg.shared.global [%rd10 + 1536], [%rd_gk], 16, %r22;
    add.u32 %r21,%r_tok0,4; setp.lt.u32 %p3,%r21,%r_et; selp.u32 %r22,16,0,%p3; add.u64 %rd_gk,%rd_gk,%rd_tb; cp.async.cg.shared.global [%rd10 + 2048], [%rd_gk], 16, %r22;
    add.u32 %r21,%r_tok0,5; setp.lt.u32 %p3,%r21,%r_et; selp.u32 %r22,16,0,%p3; add.u64 %rd_gk,%rd_gk,%rd_tb; cp.async.cg.shared.global [%rd10 + 2560], [%rd_gk], 16, %r22;
    add.u32 %r21,%r_tok0,6; setp.lt.u32 %p3,%r21,%r_et; selp.u32 %r22,16,0,%p3; add.u64 %rd_gk,%rd_gk,%rd_tb; cp.async.cg.shared.global [%rd10 + 3072], [%rd_gk], 16, %r22;
    add.u32 %r21,%r_tok0,7; setp.lt.u32 %p3,%r21,%r_et; selp.u32 %r22,16,0,%p3; add.u64 %rd_gk,%rd_gk,%rd_tb; cp.async.cg.shared.global [%rd10 + 3584], [%rd_gk], 16, %r22;
    add.u32 %r21,%r_tok0,8; setp.lt.u32 %p3,%r21,%r_et; selp.u32 %r22,16,0,%p3; add.u64 %rd_gk,%rd_gk,%rd_tb; cp.async.cg.shared.global [%rd10 + 4096], [%rd_gk], 16, %r22;
    add.u32 %r21,%r_tok0,9; setp.lt.u32 %p3,%r21,%r_et; selp.u32 %r22,16,0,%p3; add.u64 %rd_gk,%rd_gk,%rd_tb; cp.async.cg.shared.global [%rd10 + 4608], [%rd_gk], 16, %r22;
    add.u32 %r21,%r_tok0,10; setp.lt.u32 %p3,%r21,%r_et; selp.u32 %r22,16,0,%p3; add.u64 %rd_gk,%rd_gk,%rd_tb; cp.async.cg.shared.global [%rd10 + 5120], [%rd_gk], 16, %r22;
    add.u32 %r21,%r_tok0,11; setp.lt.u32 %p3,%r21,%r_et; selp.u32 %r22,16,0,%p3; add.u64 %rd_gk,%rd_gk,%rd_tb; cp.async.cg.shared.global [%rd10 + 5632], [%rd_gk], 16, %r22;
    add.u32 %r21,%r_tok0,12; setp.lt.u32 %p3,%r21,%r_et; selp.u32 %r22,16,0,%p3; add.u64 %rd_gk,%rd_gk,%rd_tb; cp.async.cg.shared.global [%rd10 + 6144], [%rd_gk], 16, %r22;
    add.u32 %r21,%r_tok0,13; setp.lt.u32 %p3,%r21,%r_et; selp.u32 %r22,16,0,%p3; add.u64 %rd_gk,%rd_gk,%rd_tb; cp.async.cg.shared.global [%rd10 + 6656], [%rd_gk], 16, %r22;
    add.u32 %r21,%r_tok0,14; setp.lt.u32 %p3,%r21,%r_et; selp.u32 %r22,16,0,%p3; add.u64 %rd_gk,%rd_gk,%rd_tb; cp.async.cg.shared.global [%rd10 + 7168], [%rd_gk], 16, %r22;
    add.u32 %r21,%r_tok0,15; setp.lt.u32 %p3,%r21,%r_et; selp.u32 %r22,16,0,%p3; add.u64 %rd_gk,%rd_gk,%rd_tb; cp.async.cg.shared.global [%rd10 + 7680], [%rd_gk], 16, %r22;
    cp.async.commit_group;
    shr.u32 %r40,%r_l,3; and.b32 %r41,%r_l,7; shl.b32 %r42,%r40,11;
    and.b32 %r43,%r_l,15; shr.u32 %r44,%r_l,4; shl.b32 %r45,%r43,7; and.b32 %r46,%r43,7;
L_TC_BLK:
    cvt.u64.u32 %rd8,%r_pb; mul.lo.u64 %rd8,%rd8,%rd_bb; add.u64 %rd_gv,%rd_vb,%rd8;
    add.u32 %r21,%r_tok0,0; setp.lt.u32 %p3,%r21,%r_et; selp.u32 %r22,16,0,%p3; xor.b32 %r23,%r41,0; shl.b32 %r23,%r23,4; add.u32 %r23,%r23,%r42; add.u32 %r23,%r23,0; cvt.u64.u32 %rd11,%r23; add.u64 %rd11,%rd_sv,%rd11; cp.async.cg.shared.global [%rd11], [%rd_gv], 16, %r22;
    add.u32 %r21,%r_tok0,1; setp.lt.u32 %p3,%r21,%r_et; selp.u32 %r22,16,0,%p3; xor.b32 %r23,%r41,1; shl.b32 %r23,%r23,4; add.u32 %r23,%r23,%r42; add.u32 %r23,%r23,128; cvt.u64.u32 %rd11,%r23; add.u64 %rd11,%rd_sv,%rd11; add.u64 %rd_gv,%rd_gv,%rd_tb; cp.async.cg.shared.global [%rd11], [%rd_gv], 16, %r22;
    add.u32 %r21,%r_tok0,2; setp.lt.u32 %p3,%r21,%r_et; selp.u32 %r22,16,0,%p3; xor.b32 %r23,%r41,2; shl.b32 %r23,%r23,4; add.u32 %r23,%r23,%r42; add.u32 %r23,%r23,256; cvt.u64.u32 %rd11,%r23; add.u64 %rd11,%rd_sv,%rd11; add.u64 %rd_gv,%rd_gv,%rd_tb; cp.async.cg.shared.global [%rd11], [%rd_gv], 16, %r22;
    add.u32 %r21,%r_tok0,3; setp.lt.u32 %p3,%r21,%r_et; selp.u32 %r22,16,0,%p3; xor.b32 %r23,%r41,3; shl.b32 %r23,%r23,4; add.u32 %r23,%r23,%r42; add.u32 %r23,%r23,384; cvt.u64.u32 %rd11,%r23; add.u64 %rd11,%rd_sv,%rd11; add.u64 %rd_gv,%rd_gv,%rd_tb; cp.async.cg.shared.global [%rd11], [%rd_gv], 16, %r22;
    add.u32 %r21,%r_tok0,4; setp.lt.u32 %p3,%r21,%r_et; selp.u32 %r22,16,0,%p3; xor.b32 %r23,%r41,4; shl.b32 %r23,%r23,4; add.u32 %r23,%r23,%r42; add.u32 %r23,%r23,512; cvt.u64.u32 %rd11,%r23; add.u64 %rd11,%rd_sv,%rd11; add.u64 %rd_gv,%rd_gv,%rd_tb; cp.async.cg.shared.global [%rd11], [%rd_gv], 16, %r22;
    add.u32 %r21,%r_tok0,5; setp.lt.u32 %p3,%r21,%r_et; selp.u32 %r22,16,0,%p3; xor.b32 %r23,%r41,5; shl.b32 %r23,%r23,4; add.u32 %r23,%r23,%r42; add.u32 %r23,%r23,640; cvt.u64.u32 %rd11,%r23; add.u64 %rd11,%rd_sv,%rd11; add.u64 %rd_gv,%rd_gv,%rd_tb; cp.async.cg.shared.global [%rd11], [%rd_gv], 16, %r22;
    add.u32 %r21,%r_tok0,6; setp.lt.u32 %p3,%r21,%r_et; selp.u32 %r22,16,0,%p3; xor.b32 %r23,%r41,6; shl.b32 %r23,%r23,4; add.u32 %r23,%r23,%r42; add.u32 %r23,%r23,768; cvt.u64.u32 %rd11,%r23; add.u64 %rd11,%rd_sv,%rd11; add.u64 %rd_gv,%rd_gv,%rd_tb; cp.async.cg.shared.global [%rd11], [%rd_gv], 16, %r22;
    add.u32 %r21,%r_tok0,7; setp.lt.u32 %p3,%r21,%r_et; selp.u32 %r22,16,0,%p3; xor.b32 %r23,%r41,7; shl.b32 %r23,%r23,4; add.u32 %r23,%r23,%r42; add.u32 %r23,%r23,896; cvt.u64.u32 %rd11,%r23; add.u64 %rd11,%rd_sv,%rd11; add.u64 %rd_gv,%rd_gv,%rd_tb; cp.async.cg.shared.global [%rd11], [%rd_gv], 16, %r22;
    add.u32 %r21,%r_tok0,8; setp.lt.u32 %p3,%r21,%r_et; selp.u32 %r22,16,0,%p3; xor.b32 %r23,%r41,0; shl.b32 %r23,%r23,4; add.u32 %r23,%r23,%r42; add.u32 %r23,%r23,1024; cvt.u64.u32 %rd11,%r23; add.u64 %rd11,%rd_sv,%rd11; add.u64 %rd_gv,%rd_gv,%rd_tb; cp.async.cg.shared.global [%rd11], [%rd_gv], 16, %r22;
    add.u32 %r21,%r_tok0,9; setp.lt.u32 %p3,%r21,%r_et; selp.u32 %r22,16,0,%p3; xor.b32 %r23,%r41,1; shl.b32 %r23,%r23,4; add.u32 %r23,%r23,%r42; add.u32 %r23,%r23,1152; cvt.u64.u32 %rd11,%r23; add.u64 %rd11,%rd_sv,%rd11; add.u64 %rd_gv,%rd_gv,%rd_tb; cp.async.cg.shared.global [%rd11], [%rd_gv], 16, %r22;
    add.u32 %r21,%r_tok0,10; setp.lt.u32 %p3,%r21,%r_et; selp.u32 %r22,16,0,%p3; xor.b32 %r23,%r41,2; shl.b32 %r23,%r23,4; add.u32 %r23,%r23,%r42; add.u32 %r23,%r23,1280; cvt.u64.u32 %rd11,%r23; add.u64 %rd11,%rd_sv,%rd11; add.u64 %rd_gv,%rd_gv,%rd_tb; cp.async.cg.shared.global [%rd11], [%rd_gv], 16, %r22;
    add.u32 %r21,%r_tok0,11; setp.lt.u32 %p3,%r21,%r_et; selp.u32 %r22,16,0,%p3; xor.b32 %r23,%r41,3; shl.b32 %r23,%r23,4; add.u32 %r23,%r23,%r42; add.u32 %r23,%r23,1408; cvt.u64.u32 %rd11,%r23; add.u64 %rd11,%rd_sv,%rd11; add.u64 %rd_gv,%rd_gv,%rd_tb; cp.async.cg.shared.global [%rd11], [%rd_gv], 16, %r22;
    add.u32 %r21,%r_tok0,12; setp.lt.u32 %p3,%r21,%r_et; selp.u32 %r22,16,0,%p3; xor.b32 %r23,%r41,4; shl.b32 %r23,%r23,4; add.u32 %r23,%r23,%r42; add.u32 %r23,%r23,1536; cvt.u64.u32 %rd11,%r23; add.u64 %rd11,%rd_sv,%rd11; add.u64 %rd_gv,%rd_gv,%rd_tb; cp.async.cg.shared.global [%rd11], [%rd_gv], 16, %r22;
    add.u32 %r21,%r_tok0,13; setp.lt.u32 %p3,%r21,%r_et; selp.u32 %r22,16,0,%p3; xor.b32 %r23,%r41,5; shl.b32 %r23,%r23,4; add.u32 %r23,%r23,%r42; add.u32 %r23,%r23,1664; cvt.u64.u32 %rd11,%r23; add.u64 %rd11,%rd_sv,%rd11; add.u64 %rd_gv,%rd_gv,%rd_tb; cp.async.cg.shared.global [%rd11], [%rd_gv], 16, %r22;
    add.u32 %r21,%r_tok0,14; setp.lt.u32 %p3,%r21,%r_et; selp.u32 %r22,16,0,%p3; xor.b32 %r23,%r41,6; shl.b32 %r23,%r23,4; add.u32 %r23,%r23,%r42; add.u32 %r23,%r23,1792; cvt.u64.u32 %rd11,%r23; add.u64 %rd11,%rd_sv,%rd11; add.u64 %rd_gv,%rd_gv,%rd_tb; cp.async.cg.shared.global [%rd11], [%rd_gv], 16, %r22;
    add.u32 %r21,%r_tok0,15; setp.lt.u32 %p3,%r21,%r_et; selp.u32 %r22,16,0,%p3; xor.b32 %r23,%r41,7; shl.b32 %r23,%r23,4; add.u32 %r23,%r23,%r42; add.u32 %r23,%r23,1920; cvt.u64.u32 %rd11,%r23; add.u64 %rd11,%rd_sv,%rd11; add.u64 %rd_gv,%rd_gv,%rd_tb; cp.async.cg.shared.global [%rd11], [%rd_gv], 16, %r22;
    cp.async.commit_group;
    add.u32 %r24,%r_lb,1; setp.lt.u32 %p_hasn,%r24,%r_b1;
    shl.b32 %r_ntok0,%r24,6; shl.b32 %r20,%r_w,4; add.u32 %r_ntok0,%r_ntok0,%r20;
    setp.lt.u32 %p2,%r_ntok0,%r_et; and.pred %p_hasn,%p_hasn,%p2;
    @!%p_hasn bra L_NO_NK;
    cvt.u64.u32 %rd8,%r24; shl.b64 %rd8,%rd8,2; add.u64 %rd8,%rd_bt,%rd8; ld.global.nc.u32 %r_pb,[%rd8];
    cvt.u64.u32 %rd8,%r_pb; mul.lo.u64 %rd8,%rd8,%rd_bb; add.u64 %rd_gk,%rd_kb,%rd8;
    setp.eq.u32 %p2,%r_st,0; selp.u64 %rd10,%rd_sk1,%rd_sk0,%p2; add.u64 %rd10,%rd10,%rd_skw;
    add.u32 %r21,%r_ntok0,0; setp.lt.u32 %p3,%r21,%r_et; selp.u32 %r22,16,0,%p3; cp.async.cg.shared.global [%rd10 + 0], [%rd_gk], 16, %r22;
    add.u32 %r21,%r_ntok0,1; setp.lt.u32 %p3,%r21,%r_et; selp.u32 %r22,16,0,%p3; add.u64 %rd_gk,%rd_gk,%rd_tb; cp.async.cg.shared.global [%rd10 + 512], [%rd_gk], 16, %r22;
    add.u32 %r21,%r_ntok0,2; setp.lt.u32 %p3,%r21,%r_et; selp.u32 %r22,16,0,%p3; add.u64 %rd_gk,%rd_gk,%rd_tb; cp.async.cg.shared.global [%rd10 + 1024], [%rd_gk], 16, %r22;
    add.u32 %r21,%r_ntok0,3; setp.lt.u32 %p3,%r21,%r_et; selp.u32 %r22,16,0,%p3; add.u64 %rd_gk,%rd_gk,%rd_tb; cp.async.cg.shared.global [%rd10 + 1536], [%rd_gk], 16, %r22;
    add.u32 %r21,%r_ntok0,4; setp.lt.u32 %p3,%r21,%r_et; selp.u32 %r22,16,0,%p3; add.u64 %rd_gk,%rd_gk,%rd_tb; cp.async.cg.shared.global [%rd10 + 2048], [%rd_gk], 16, %r22;
    add.u32 %r21,%r_ntok0,5; setp.lt.u32 %p3,%r21,%r_et; selp.u32 %r22,16,0,%p3; add.u64 %rd_gk,%rd_gk,%rd_tb; cp.async.cg.shared.global [%rd10 + 2560], [%rd_gk], 16, %r22;
    add.u32 %r21,%r_ntok0,6; setp.lt.u32 %p3,%r21,%r_et; selp.u32 %r22,16,0,%p3; add.u64 %rd_gk,%rd_gk,%rd_tb; cp.async.cg.shared.global [%rd10 + 3072], [%rd_gk], 16, %r22;
    add.u32 %r21,%r_ntok0,7; setp.lt.u32 %p3,%r21,%r_et; selp.u32 %r22,16,0,%p3; add.u64 %rd_gk,%rd_gk,%rd_tb; cp.async.cg.shared.global [%rd10 + 3584], [%rd_gk], 16, %r22;
    add.u32 %r21,%r_ntok0,8; setp.lt.u32 %p3,%r21,%r_et; selp.u32 %r22,16,0,%p3; add.u64 %rd_gk,%rd_gk,%rd_tb; cp.async.cg.shared.global [%rd10 + 4096], [%rd_gk], 16, %r22;
    add.u32 %r21,%r_ntok0,9; setp.lt.u32 %p3,%r21,%r_et; selp.u32 %r22,16,0,%p3; add.u64 %rd_gk,%rd_gk,%rd_tb; cp.async.cg.shared.global [%rd10 + 4608], [%rd_gk], 16, %r22;
    add.u32 %r21,%r_ntok0,10; setp.lt.u32 %p3,%r21,%r_et; selp.u32 %r22,16,0,%p3; add.u64 %rd_gk,%rd_gk,%rd_tb; cp.async.cg.shared.global [%rd10 + 5120], [%rd_gk], 16, %r22;
    add.u32 %r21,%r_ntok0,11; setp.lt.u32 %p3,%r21,%r_et; selp.u32 %r22,16,0,%p3; add.u64 %rd_gk,%rd_gk,%rd_tb; cp.async.cg.shared.global [%rd10 + 5632], [%rd_gk], 16, %r22;
    add.u32 %r21,%r_ntok0,12; setp.lt.u32 %p3,%r21,%r_et; selp.u32 %r22,16,0,%p3; add.u64 %rd_gk,%rd_gk,%rd_tb; cp.async.cg.shared.global [%rd10 + 6144], [%rd_gk], 16, %r22;
    add.u32 %r21,%r_ntok0,13; setp.lt.u32 %p3,%r21,%r_et; selp.u32 %r22,16,0,%p3; add.u64 %rd_gk,%rd_gk,%rd_tb; cp.async.cg.shared.global [%rd10 + 6656], [%rd_gk], 16, %r22;
    add.u32 %r21,%r_ntok0,14; setp.lt.u32 %p3,%r21,%r_et; selp.u32 %r22,16,0,%p3; add.u64 %rd_gk,%rd_gk,%rd_tb; cp.async.cg.shared.global [%rd10 + 7168], [%rd_gk], 16, %r22;
    add.u32 %r21,%r_ntok0,15; setp.lt.u32 %p3,%r21,%r_et; selp.u32 %r22,16,0,%p3; add.u64 %rd_gk,%rd_gk,%rd_tb; cp.async.cg.shared.global [%rd10 + 7680], [%rd_gk], 16, %r22;
    cp.async.commit_group;
    cp.async.wait_group 2; bra L_K_RDY;
L_NO_NK:
    cp.async.wait_group 1;
L_K_RDY:
    bar.warp.sync 0xffffffff;
    setp.eq.u32 %p2,%r_st,0; selp.u64 %rd_sk,%rd_sk0,%rd_sk1,%p2;
    add.u64 %rd15,%rd_sk,%rd_skr0; add.u64 %rd16,%rd_sk,%rd_skr8;
    mov.f32 %fs0,0.0; mov.f32 %fs1,0.0; mov.f32 %fs2,0.0; mov.f32 %fs3,0.0; mov.f32 %fs4,0.0; mov.f32 %fs5,0.0; mov.f32 %fs6,0.0; mov.f32 %fs7,0.0;
    ld.shared.v4.b32 {%qa0,%qa1,%qa2,%qa3},[%rd_sq+0]; ld.shared.v4.b32 {%kb0,%kb1,%kb2,%kb3},[%rd15+0]; ld.shared.v4.b32 {%kb4,%kb5,%kb6,%kb7},[%rd16+0];
    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%fs0,%fs1,%fs2,%fs3},{%qa0,%z0,%qa1,%z0},{%kb0,%kb1},{%fs0,%fs1,%fs2,%fs3}; mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%fs0,%fs1,%fs2,%fs3},{%qa2,%z0,%qa3,%z0},{%kb2,%kb3},{%fs0,%fs1,%fs2,%fs3};
    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%fs4,%fs5,%fs6,%fs7},{%qa0,%z0,%qa1,%z0},{%kb4,%kb5},{%fs4,%fs5,%fs6,%fs7}; mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%fs4,%fs5,%fs6,%fs7},{%qa2,%z0,%qa3,%z0},{%kb6,%kb7},{%fs4,%fs5,%fs6,%fs7};
    ld.shared.v4.b32 {%qa0,%qa1,%qa2,%qa3},[%rd_sq+64]; ld.shared.v4.b32 {%kb0,%kb1,%kb2,%kb3},[%rd15+64]; ld.shared.v4.b32 {%kb4,%kb5,%kb6,%kb7},[%rd16+64];
    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%fs0,%fs1,%fs2,%fs3},{%qa0,%z0,%qa1,%z0},{%kb0,%kb1},{%fs0,%fs1,%fs2,%fs3}; mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%fs0,%fs1,%fs2,%fs3},{%qa2,%z0,%qa3,%z0},{%kb2,%kb3},{%fs0,%fs1,%fs2,%fs3};
    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%fs4,%fs5,%fs6,%fs7},{%qa0,%z0,%qa1,%z0},{%kb4,%kb5},{%fs4,%fs5,%fs6,%fs7}; mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%fs4,%fs5,%fs6,%fs7},{%qa2,%z0,%qa3,%z0},{%kb6,%kb7},{%fs4,%fs5,%fs6,%fs7};
    ld.shared.v4.b32 {%qa0,%qa1,%qa2,%qa3},[%rd_sq+128]; ld.shared.v4.b32 {%kb0,%kb1,%kb2,%kb3},[%rd15+128]; ld.shared.v4.b32 {%kb4,%kb5,%kb6,%kb7},[%rd16+128];
    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%fs0,%fs1,%fs2,%fs3},{%qa0,%z0,%qa1,%z0},{%kb0,%kb1},{%fs0,%fs1,%fs2,%fs3}; mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%fs0,%fs1,%fs2,%fs3},{%qa2,%z0,%qa3,%z0},{%kb2,%kb3},{%fs0,%fs1,%fs2,%fs3};
    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%fs4,%fs5,%fs6,%fs7},{%qa0,%z0,%qa1,%z0},{%kb4,%kb5},{%fs4,%fs5,%fs6,%fs7}; mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%fs4,%fs5,%fs6,%fs7},{%qa2,%z0,%qa3,%z0},{%kb6,%kb7},{%fs4,%fs5,%fs6,%fs7};
    ld.shared.v4.b32 {%qa0,%qa1,%qa2,%qa3},[%rd_sq+192]; ld.shared.v4.b32 {%kb0,%kb1,%kb2,%kb3},[%rd15+192]; ld.shared.v4.b32 {%kb4,%kb5,%kb6,%kb7},[%rd16+192];
    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%fs0,%fs1,%fs2,%fs3},{%qa0,%z0,%qa1,%z0},{%kb0,%kb1},{%fs0,%fs1,%fs2,%fs3}; mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%fs0,%fs1,%fs2,%fs3},{%qa2,%z0,%qa3,%z0},{%kb2,%kb3},{%fs0,%fs1,%fs2,%fs3};
    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%fs4,%fs5,%fs6,%fs7},{%qa0,%z0,%qa1,%z0},{%kb4,%kb5},{%fs4,%fs5,%fs6,%fs7}; mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%fs4,%fs5,%fs6,%fs7},{%qa2,%z0,%qa3,%z0},{%kb6,%kb7},{%fs4,%fs5,%fs6,%fs7};
    ld.shared.v4.b32 {%qa0,%qa1,%qa2,%qa3},[%rd_sq+256]; ld.shared.v4.b32 {%kb0,%kb1,%kb2,%kb3},[%rd15+256]; ld.shared.v4.b32 {%kb4,%kb5,%kb6,%kb7},[%rd16+256];
    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%fs0,%fs1,%fs2,%fs3},{%qa0,%z0,%qa1,%z0},{%kb0,%kb1},{%fs0,%fs1,%fs2,%fs3}; mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%fs0,%fs1,%fs2,%fs3},{%qa2,%z0,%qa3,%z0},{%kb2,%kb3},{%fs0,%fs1,%fs2,%fs3};
    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%fs4,%fs5,%fs6,%fs7},{%qa0,%z0,%qa1,%z0},{%kb4,%kb5},{%fs4,%fs5,%fs6,%fs7}; mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%fs4,%fs5,%fs6,%fs7},{%qa2,%z0,%qa3,%z0},{%kb6,%kb7},{%fs4,%fs5,%fs6,%fs7};
    ld.shared.v4.b32 {%qa0,%qa1,%qa2,%qa3},[%rd_sq+320]; ld.shared.v4.b32 {%kb0,%kb1,%kb2,%kb3},[%rd15+320]; ld.shared.v4.b32 {%kb4,%kb5,%kb6,%kb7},[%rd16+320];
    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%fs0,%fs1,%fs2,%fs3},{%qa0,%z0,%qa1,%z0},{%kb0,%kb1},{%fs0,%fs1,%fs2,%fs3}; mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%fs0,%fs1,%fs2,%fs3},{%qa2,%z0,%qa3,%z0},{%kb2,%kb3},{%fs0,%fs1,%fs2,%fs3};
    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%fs4,%fs5,%fs6,%fs7},{%qa0,%z0,%qa1,%z0},{%kb4,%kb5},{%fs4,%fs5,%fs6,%fs7}; mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%fs4,%fs5,%fs6,%fs7},{%qa2,%z0,%qa3,%z0},{%kb6,%kb7},{%fs4,%fs5,%fs6,%fs7};
    ld.shared.v4.b32 {%qa0,%qa1,%qa2,%qa3},[%rd_sq+384]; ld.shared.v4.b32 {%kb0,%kb1,%kb2,%kb3},[%rd15+384]; ld.shared.v4.b32 {%kb4,%kb5,%kb6,%kb7},[%rd16+384];
    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%fs0,%fs1,%fs2,%fs3},{%qa0,%z0,%qa1,%z0},{%kb0,%kb1},{%fs0,%fs1,%fs2,%fs3}; mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%fs0,%fs1,%fs2,%fs3},{%qa2,%z0,%qa3,%z0},{%kb2,%kb3},{%fs0,%fs1,%fs2,%fs3};
    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%fs4,%fs5,%fs6,%fs7},{%qa0,%z0,%qa1,%z0},{%kb4,%kb5},{%fs4,%fs5,%fs6,%fs7}; mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%fs4,%fs5,%fs6,%fs7},{%qa2,%z0,%qa3,%z0},{%kb6,%kb7},{%fs4,%fs5,%fs6,%fs7};
    ld.shared.v4.b32 {%qa0,%qa1,%qa2,%qa3},[%rd_sq+448]; ld.shared.v4.b32 {%kb0,%kb1,%kb2,%kb3},[%rd15+448]; ld.shared.v4.b32 {%kb4,%kb5,%kb6,%kb7},[%rd16+448];
    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%fs0,%fs1,%fs2,%fs3},{%qa0,%z0,%qa1,%z0},{%kb0,%kb1},{%fs0,%fs1,%fs2,%fs3}; mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%fs0,%fs1,%fs2,%fs3},{%qa2,%z0,%qa3,%z0},{%kb2,%kb3},{%fs0,%fs1,%fs2,%fs3};
    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%fs4,%fs5,%fs6,%fs7},{%qa0,%z0,%qa1,%z0},{%kb4,%kb5},{%fs4,%fs5,%fs6,%fs7}; mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%fs4,%fs5,%fs6,%fs7},{%qa2,%z0,%qa3,%z0},{%kb6,%kb7},{%fs4,%fs5,%fs6,%fs7};
    shl.b32 %r23,%r_t4,1; add.u32 %r23,%r_tok0,%r23; mov.f32 %ft0,0fF149F2CA;
    setp.lt.u32 %p5,%r23,%r_et; selp.f32 %fs0,%fs0,%ft0,%p5; add.u32 %r24,%r23,1; setp.lt.u32 %p6,%r24,%r_et; selp.f32 %fs1,%fs1,%ft0,%p6;
    add.u32 %r25,%r23,8; setp.lt.u32 %p7,%r25,%r_et; selp.f32 %fs4,%fs4,%ft0,%p7; add.u32 %r26,%r23,9; setp.lt.u32 %p8,%r26,%r_et; selp.f32 %fs5,%fs5,%ft0,%p8;
    max.f32 %fm_t,%fs0,%fs1; max.f32 %ft1,%fs4,%fs5; max.f32 %fm_t,%fm_t,%ft1;
    shfl.sync.bfly.b32 %ft1,%fm_t,2,0x1f,0xffffffff; max.f32 %fm_t,%fm_t,%ft1; shfl.sync.bfly.b32 %ft1,%fm_t,1,0x1f,0xffffffff; max.f32 %fm_t,%fm_t,%ft1;
    max.f32 %fm_n,%fm,%fm_t; sub.rn.f32 %fa,%fm,%fm_n; mul.rn.f32 %fa,%fa,0f3FB8AA3B; ex2.approx.f32 %fa,%fa;
    setp.le.f32 %p9,%fm_n,0fEF9A209B; selp.f32 %fa,1.0,%fa,%p9; mov.f32 %fm,%fm_n;
    sub.rn.f32 %fs0,%fs0,%fm; mul.rn.f32 %fs0,%fs0,0f3FB8AA3B; ex2.approx.f32 %fs0,%fs0; selp.f32 %fs0,%fs0,0.0,%p5;
    sub.rn.f32 %fs1,%fs1,%fm; mul.rn.f32 %fs1,%fs1,0f3FB8AA3B; ex2.approx.f32 %fs1,%fs1; selp.f32 %fs1,%fs1,0.0,%p6;
    sub.rn.f32 %fs4,%fs4,%fm; mul.rn.f32 %fs4,%fs4,0f3FB8AA3B; ex2.approx.f32 %fs4,%fs4; selp.f32 %fs4,%fs4,0.0,%p7;
    sub.rn.f32 %fs5,%fs5,%fm; mul.rn.f32 %fs5,%fs5,0f3FB8AA3B; ex2.approx.f32 %fs5,%fs5; selp.f32 %fs5,%fs5,0.0,%p8;
    add.rn.f32 %fl_t,%fs0,%fs1; add.rn.f32 %ft1,%fs4,%fs5; add.rn.f32 %fl_t,%fl_t,%ft1;
    shfl.sync.bfly.b32 %ft1,%fl_t,2,0x1f,0xffffffff; add.rn.f32 %fl_t,%fl_t,%ft1; shfl.sync.bfly.b32 %ft1,%fl_t,1,0x1f,0xffffffff; add.rn.f32 %fl_t,%fl_t,%ft1;
    fma.rn.f32 %fl,%fl,%fa,%fl_t; cvt.rn.bf16x2.f32 %pa0,%fs1,%fs0; cvt.rn.bf16x2.f32 %pa2,%fs5,%fs4;
    setp.eq.f32 %p9,%fa,1.0; @%p9 bra L_TC_NOSC;
    mul.rn.f32 %fo0,%fo0,%fa; mul.rn.f32 %fo1,%fo1,%fa; mul.rn.f32 %fo2,%fo2,%fa; mul.rn.f32 %fo3,%fo3,%fa; mul.rn.f32 %fo4,%fo4,%fa; mul.rn.f32 %fo5,%fo5,%fa; mul.rn.f32 %fo6,%fo6,%fa; mul.rn.f32 %fo7,%fo7,%fa; mul.rn.f32 %fo8,%fo8,%fa; mul.rn.f32 %fo9,%fo9,%fa; mul.rn.f32 %fo10,%fo10,%fa; mul.rn.f32 %fo11,%fo11,%fa; mul.rn.f32 %fo12,%fo12,%fa; mul.rn.f32 %fo13,%fo13,%fa; mul.rn.f32 %fo14,%fo14,%fa; mul.rn.f32 %fo15,%fo15,%fa;
    mul.rn.f32 %fo16,%fo16,%fa; mul.rn.f32 %fo17,%fo17,%fa; mul.rn.f32 %fo18,%fo18,%fa; mul.rn.f32 %fo19,%fo19,%fa; mul.rn.f32 %fo20,%fo20,%fa; mul.rn.f32 %fo21,%fo21,%fa; mul.rn.f32 %fo22,%fo22,%fa; mul.rn.f32 %fo23,%fo23,%fa; mul.rn.f32 %fo24,%fo24,%fa; mul.rn.f32 %fo25,%fo25,%fa; mul.rn.f32 %fo26,%fo26,%fa; mul.rn.f32 %fo27,%fo27,%fa; mul.rn.f32 %fo28,%fo28,%fa; mul.rn.f32 %fo29,%fo29,%fa; mul.rn.f32 %fo30,%fo30,%fa; mul.rn.f32 %fo31,%fo31,%fa;
    mul.rn.f32 %fo32,%fo32,%fa; mul.rn.f32 %fo33,%fo33,%fa; mul.rn.f32 %fo34,%fo34,%fa; mul.rn.f32 %fo35,%fo35,%fa; mul.rn.f32 %fo36,%fo36,%fa; mul.rn.f32 %fo37,%fo37,%fa; mul.rn.f32 %fo38,%fo38,%fa; mul.rn.f32 %fo39,%fo39,%fa; mul.rn.f32 %fo40,%fo40,%fa; mul.rn.f32 %fo41,%fo41,%fa; mul.rn.f32 %fo42,%fo42,%fa; mul.rn.f32 %fo43,%fo43,%fa; mul.rn.f32 %fo44,%fo44,%fa; mul.rn.f32 %fo45,%fo45,%fa; mul.rn.f32 %fo46,%fo46,%fa; mul.rn.f32 %fo47,%fo47,%fa;
    mul.rn.f32 %fo48,%fo48,%fa; mul.rn.f32 %fo49,%fo49,%fa; mul.rn.f32 %fo50,%fo50,%fa; mul.rn.f32 %fo51,%fo51,%fa; mul.rn.f32 %fo52,%fo52,%fa; mul.rn.f32 %fo53,%fo53,%fa; mul.rn.f32 %fo54,%fo54,%fa; mul.rn.f32 %fo55,%fo55,%fa; mul.rn.f32 %fo56,%fo56,%fa; mul.rn.f32 %fo57,%fo57,%fa; mul.rn.f32 %fo58,%fo58,%fa; mul.rn.f32 %fo59,%fo59,%fa; mul.rn.f32 %fo60,%fo60,%fa; mul.rn.f32 %fo61,%fo61,%fa; mul.rn.f32 %fo62,%fo62,%fa; mul.rn.f32 %fo63,%fo63,%fa;
L_TC_NOSC:
    @%p_hasn cp.async.wait_group 1; @!%p_hasn cp.async.wait_group 0; bar.warp.sync 0xffffffff;
    add.u32 %r23,%r44,0; xor.b32 %r23,%r23,%r46; shl.b32 %r23,%r23,4; add.u32 %r23,%r23,%r45; add.u32 %r23,%r23,0; cvt.u64.u32 %rd19,%r23; add.u64 %rd19,%rd_sv,%rd19; ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%vb0,%vb1,%vb2,%vb3},[%rd19];
    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%fo0,%fo1,%fs2,%fs3},{%pa0,%z0,%pa2,%z0},{%vb0,%vb1},{%fo0,%fo1,%fs2,%fs3}; mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%fo2,%fo3,%fs2,%fs3},{%pa0,%z0,%pa2,%z0},{%vb2,%vb3},{%fo2,%fo3,%fs2,%fs3};
    add.u32 %r23,%r44,2; xor.b32 %r23,%r23,%r46; shl.b32 %r23,%r23,4; add.u32 %r23,%r23,%r45; add.u32 %r23,%r23,0; cvt.u64.u32 %rd19,%r23; add.u64 %rd19,%rd_sv,%rd19; ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%vb0,%vb1,%vb2,%vb3},[%rd19];
    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%fo4,%fo5,%fs2,%fs3},{%pa0,%z0,%pa2,%z0},{%vb0,%vb1},{%fo4,%fo5,%fs2,%fs3}; mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%fo6,%fo7,%fs2,%fs3},{%pa0,%z0,%pa2,%z0},{%vb2,%vb3},{%fo6,%fo7,%fs2,%fs3};
    add.u32 %r23,%r44,4; xor.b32 %r23,%r23,%r46; shl.b32 %r23,%r23,4; add.u32 %r23,%r23,%r45; add.u32 %r23,%r23,0; cvt.u64.u32 %rd19,%r23; add.u64 %rd19,%rd_sv,%rd19; ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%vb0,%vb1,%vb2,%vb3},[%rd19];
    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%fo8,%fo9,%fs2,%fs3},{%pa0,%z0,%pa2,%z0},{%vb0,%vb1},{%fo8,%fo9,%fs2,%fs3}; mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%fo10,%fo11,%fs2,%fs3},{%pa0,%z0,%pa2,%z0},{%vb2,%vb3},{%fo10,%fo11,%fs2,%fs3};
    add.u32 %r23,%r44,6; xor.b32 %r23,%r23,%r46; shl.b32 %r23,%r23,4; add.u32 %r23,%r23,%r45; add.u32 %r23,%r23,0; cvt.u64.u32 %rd19,%r23; add.u64 %rd19,%rd_sv,%rd19; ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%vb0,%vb1,%vb2,%vb3},[%rd19];
    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%fo12,%fo13,%fs2,%fs3},{%pa0,%z0,%pa2,%z0},{%vb0,%vb1},{%fo12,%fo13,%fs2,%fs3}; mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%fo14,%fo15,%fs2,%fs3},{%pa0,%z0,%pa2,%z0},{%vb2,%vb3},{%fo14,%fo15,%fs2,%fs3};
    add.u32 %r23,%r44,0; xor.b32 %r23,%r23,%r46; shl.b32 %r23,%r23,4; add.u32 %r23,%r23,%r45; add.u32 %r23,%r23,2048; cvt.u64.u32 %rd19,%r23; add.u64 %rd19,%rd_sv,%rd19; ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%vb0,%vb1,%vb2,%vb3},[%rd19];
    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%fo16,%fo17,%fs2,%fs3},{%pa0,%z0,%pa2,%z0},{%vb0,%vb1},{%fo16,%fo17,%fs2,%fs3}; mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%fo18,%fo19,%fs2,%fs3},{%pa0,%z0,%pa2,%z0},{%vb2,%vb3},{%fo18,%fo19,%fs2,%fs3};
    add.u32 %r23,%r44,2; xor.b32 %r23,%r23,%r46; shl.b32 %r23,%r23,4; add.u32 %r23,%r23,%r45; add.u32 %r23,%r23,2048; cvt.u64.u32 %rd19,%r23; add.u64 %rd19,%rd_sv,%rd19; ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%vb0,%vb1,%vb2,%vb3},[%rd19];
    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%fo20,%fo21,%fs2,%fs3},{%pa0,%z0,%pa2,%z0},{%vb0,%vb1},{%fo20,%fo21,%fs2,%fs3}; mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%fo22,%fo23,%fs2,%fs3},{%pa0,%z0,%pa2,%z0},{%vb2,%vb3},{%fo22,%fo23,%fs2,%fs3};
    add.u32 %r23,%r44,4; xor.b32 %r23,%r23,%r46; shl.b32 %r23,%r23,4; add.u32 %r23,%r23,%r45; add.u32 %r23,%r23,2048; cvt.u64.u32 %rd19,%r23; add.u64 %rd19,%rd_sv,%rd19; ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%vb0,%vb1,%vb2,%vb3},[%rd19];
    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%fo24,%fo25,%fs2,%fs3},{%pa0,%z0,%pa2,%z0},{%vb0,%vb1},{%fo24,%fo25,%fs2,%fs3}; mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%fo26,%fo27,%fs2,%fs3},{%pa0,%z0,%pa2,%z0},{%vb2,%vb3},{%fo26,%fo27,%fs2,%fs3};
    add.u32 %r23,%r44,6; xor.b32 %r23,%r23,%r46; shl.b32 %r23,%r23,4; add.u32 %r23,%r23,%r45; add.u32 %r23,%r23,2048; cvt.u64.u32 %rd19,%r23; add.u64 %rd19,%rd_sv,%rd19; ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%vb0,%vb1,%vb2,%vb3},[%rd19];
    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%fo28,%fo29,%fs2,%fs3},{%pa0,%z0,%pa2,%z0},{%vb0,%vb1},{%fo28,%fo29,%fs2,%fs3}; mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%fo30,%fo31,%fs2,%fs3},{%pa0,%z0,%pa2,%z0},{%vb2,%vb3},{%fo30,%fo31,%fs2,%fs3};
    add.u32 %r23,%r44,0; xor.b32 %r23,%r23,%r46; shl.b32 %r23,%r23,4; add.u32 %r23,%r23,%r45; add.u32 %r23,%r23,4096; cvt.u64.u32 %rd19,%r23; add.u64 %rd19,%rd_sv,%rd19; ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%vb0,%vb1,%vb2,%vb3},[%rd19];
    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%fo32,%fo33,%fs2,%fs3},{%pa0,%z0,%pa2,%z0},{%vb0,%vb1},{%fo32,%fo33,%fs2,%fs3}; mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%fo34,%fo35,%fs2,%fs3},{%pa0,%z0,%pa2,%z0},{%vb2,%vb3},{%fo34,%fo35,%fs2,%fs3};
    add.u32 %r23,%r44,2; xor.b32 %r23,%r23,%r46; shl.b32 %r23,%r23,4; add.u32 %r23,%r23,%r45; add.u32 %r23,%r23,4096; cvt.u64.u32 %rd19,%r23; add.u64 %rd19,%rd_sv,%rd19; ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%vb0,%vb1,%vb2,%vb3},[%rd19];
    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%fo36,%fo37,%fs2,%fs3},{%pa0,%z0,%pa2,%z0},{%vb0,%vb1},{%fo36,%fo37,%fs2,%fs3}; mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%fo38,%fo39,%fs2,%fs3},{%pa0,%z0,%pa2,%z0},{%vb2,%vb3},{%fo38,%fo39,%fs2,%fs3};
    add.u32 %r23,%r44,4; xor.b32 %r23,%r23,%r46; shl.b32 %r23,%r23,4; add.u32 %r23,%r23,%r45; add.u32 %r23,%r23,4096; cvt.u64.u32 %rd19,%r23; add.u64 %rd19,%rd_sv,%rd19; ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%vb0,%vb1,%vb2,%vb3},[%rd19];
    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%fo40,%fo41,%fs2,%fs3},{%pa0,%z0,%pa2,%z0},{%vb0,%vb1},{%fo40,%fo41,%fs2,%fs3}; mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%fo42,%fo43,%fs2,%fs3},{%pa0,%z0,%pa2,%z0},{%vb2,%vb3},{%fo42,%fo43,%fs2,%fs3};
    add.u32 %r23,%r44,6; xor.b32 %r23,%r23,%r46; shl.b32 %r23,%r23,4; add.u32 %r23,%r23,%r45; add.u32 %r23,%r23,4096; cvt.u64.u32 %rd19,%r23; add.u64 %rd19,%rd_sv,%rd19; ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%vb0,%vb1,%vb2,%vb3},[%rd19];
    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%fo44,%fo45,%fs2,%fs3},{%pa0,%z0,%pa2,%z0},{%vb0,%vb1},{%fo44,%fo45,%fs2,%fs3}; mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%fo46,%fo47,%fs2,%fs3},{%pa0,%z0,%pa2,%z0},{%vb2,%vb3},{%fo46,%fo47,%fs2,%fs3};
    add.u32 %r23,%r44,0; xor.b32 %r23,%r23,%r46; shl.b32 %r23,%r23,4; add.u32 %r23,%r23,%r45; add.u32 %r23,%r23,6144; cvt.u64.u32 %rd19,%r23; add.u64 %rd19,%rd_sv,%rd19; ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%vb0,%vb1,%vb2,%vb3},[%rd19];
    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%fo48,%fo49,%fs2,%fs3},{%pa0,%z0,%pa2,%z0},{%vb0,%vb1},{%fo48,%fo49,%fs2,%fs3}; mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%fo50,%fo51,%fs2,%fs3},{%pa0,%z0,%pa2,%z0},{%vb2,%vb3},{%fo50,%fo51,%fs2,%fs3};
    add.u32 %r23,%r44,2; xor.b32 %r23,%r23,%r46; shl.b32 %r23,%r23,4; add.u32 %r23,%r23,%r45; add.u32 %r23,%r23,6144; cvt.u64.u32 %rd19,%r23; add.u64 %rd19,%rd_sv,%rd19; ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%vb0,%vb1,%vb2,%vb3},[%rd19];
    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%fo52,%fo53,%fs2,%fs3},{%pa0,%z0,%pa2,%z0},{%vb0,%vb1},{%fo52,%fo53,%fs2,%fs3}; mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%fo54,%fo55,%fs2,%fs3},{%pa0,%z0,%pa2,%z0},{%vb2,%vb3},{%fo54,%fo55,%fs2,%fs3};
    add.u32 %r23,%r44,4; xor.b32 %r23,%r23,%r46; shl.b32 %r23,%r23,4; add.u32 %r23,%r23,%r45; add.u32 %r23,%r23,6144; cvt.u64.u32 %rd19,%r23; add.u64 %rd19,%rd_sv,%rd19; ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%vb0,%vb1,%vb2,%vb3},[%rd19];
    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%fo56,%fo57,%fs2,%fs3},{%pa0,%z0,%pa2,%z0},{%vb0,%vb1},{%fo56,%fo57,%fs2,%fs3}; mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%fo58,%fo59,%fs2,%fs3},{%pa0,%z0,%pa2,%z0},{%vb2,%vb3},{%fo58,%fo59,%fs2,%fs3};
    add.u32 %r23,%r44,6; xor.b32 %r23,%r23,%r46; shl.b32 %r23,%r23,4; add.u32 %r23,%r23,%r45; add.u32 %r23,%r23,6144; cvt.u64.u32 %rd19,%r23; add.u64 %rd19,%rd_sv,%rd19; ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%vb0,%vb1,%vb2,%vb3},[%rd19];
    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%fo60,%fo61,%fs2,%fs3},{%pa0,%z0,%pa2,%z0},{%vb0,%vb1},{%fo60,%fo61,%fs2,%fs3}; mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%fo62,%fo63,%fs2,%fs3},{%pa0,%z0,%pa2,%z0},{%vb2,%vb3},{%fo62,%fo63,%fs2,%fs3};
    @!%p_hasn bra L_TC_MERGE;
    add.u32 %r_lb,%r_lb,1; mov.u32 %r_tok0,%r_ntok0; xor.b32 %r_st,%r_st,1; bra L_TC_BLK;
L_TC_MERGE:
    bar.sync 0; @!%p_act bra L_TC_MW;
    setp.eq.u32 %p2,%r_t4,0; @!%p2 bra L_TC_MO;
    shl.b32 %r20,%r_w,4; shl.b32 %r21,%r_gid,1; add.u32 %r20,%r20,%r21;
    cvt.u64.u32 %rd8,%r20; shl.b64 %rd8,%rd8,2; mov.u64 %rd9,s_ml; add.u64 %rd9,%rd9,%rd8; st.shared.v2.f32 [%rd9],{%fm,%fl};
L_TC_MO:
    shl.b32 %r20,%r_w,3; add.u32 %r20,%r20,%r_gid; shl.b32 %r20,%r20,8; shl.b32 %r21,%r_t4,1; add.u32 %r20,%r20,%r21;
    cvt.u64.u32 %rd8,%r20; shl.b64 %rd8,%rd8,2; mov.u64 %rd9,s_dyn; add.u64 %rd9,%rd9,%rd8;
    st.shared.v2.f32 [%rd9+0],{%fo0,%fo1}; st.shared.v2.f32 [%rd9+32],{%fo2,%fo3}; st.shared.v2.f32 [%rd9+64],{%fo4,%fo5}; st.shared.v2.f32 [%rd9+96],{%fo6,%fo7};
    st.shared.v2.f32 [%rd9+128],{%fo8,%fo9}; st.shared.v2.f32 [%rd9+160],{%fo10,%fo11}; st.shared.v2.f32 [%rd9+192],{%fo12,%fo13}; st.shared.v2.f32 [%rd9+224],{%fo14,%fo15};
    st.shared.v2.f32 [%rd9+256],{%fo16,%fo17}; st.shared.v2.f32 [%rd9+288],{%fo18,%fo19}; st.shared.v2.f32 [%rd9+320],{%fo20,%fo21}; st.shared.v2.f32 [%rd9+352],{%fo22,%fo23};
    st.shared.v2.f32 [%rd9+384],{%fo24,%fo25}; st.shared.v2.f32 [%rd9+416],{%fo26,%fo27}; st.shared.v2.f32 [%rd9+448],{%fo28,%fo29}; st.shared.v2.f32 [%rd9+480],{%fo30,%fo31};
    st.shared.v2.f32 [%rd9+512],{%fo32,%fo33}; st.shared.v2.f32 [%rd9+544],{%fo34,%fo35}; st.shared.v2.f32 [%rd9+576],{%fo36,%fo37}; st.shared.v2.f32 [%rd9+608],{%fo38,%fo39};
    st.shared.v2.f32 [%rd9+640],{%fo40,%fo41}; st.shared.v2.f32 [%rd9+672],{%fo42,%fo43}; st.shared.v2.f32 [%rd9+704],{%fo44,%fo45}; st.shared.v2.f32 [%rd9+736],{%fo46,%fo47};
    st.shared.v2.f32 [%rd9+768],{%fo48,%fo49}; st.shared.v2.f32 [%rd9+800],{%fo50,%fo51}; st.shared.v2.f32 [%rd9+832],{%fo52,%fo53}; st.shared.v2.f32 [%rd9+864],{%fo54,%fo55};
    st.shared.v2.f32 [%rd9+896],{%fo56,%fo57}; st.shared.v2.f32 [%rd9+928],{%fo58,%fo59}; st.shared.v2.f32 [%rd9+960],{%fo60,%fo61}; st.shared.v2.f32 [%rd9+992],{%fo62,%fo63};
L_TC_MW:
    bar.sync 0; mov.u32 %r31,%r_w;
L_TC_RH:
    setp.ge.u32 %p2,%r31,%r_grp; @%p2 bra L_TC_EXIT;
    shl.b32 %r20,%r31,1; cvt.u64.u32 %rd8,%r20; shl.b64 %rd8,%rd8,2; mov.u64 %rd9,s_ml; add.u64 %rd9,%rd9,%rd8;
    ld.shared.v2.f32 {%f0,%f4},[%rd9+0]; ld.shared.v2.f32 {%f1,%f5},[%rd9+64]; ld.shared.v2.f32 {%f2,%f6},[%rd9+128]; ld.shared.v2.f32 {%f3,%f7},[%rd9+192];
    max.f32 %fm,%f0,%f1; max.f32 %ft0,%f2,%f3; max.f32 %fm,%fm,%ft0; setp.le.f32 %p9,%fm,0fEF9A209B;
    sub.rn.f32 %f0,%f0,%fm; mul.rn.f32 %f0,%f0,0f3FB8AA3B; ex2.approx.f32 %f0,%f0; selp.f32 %f0,0.0,%f0,%p9;
    sub.rn.f32 %f1,%f1,%fm; mul.rn.f32 %f1,%f1,0f3FB8AA3B; ex2.approx.f32 %f1,%f1; selp.f32 %f1,0.0,%f1,%p9;
    sub.rn.f32 %f2,%f2,%fm; mul.rn.f32 %f2,%f2,0f3FB8AA3B; ex2.approx.f32 %f2,%f2; selp.f32 %f2,0.0,%f2,%p9;
    sub.rn.f32 %f3,%f3,%fm; mul.rn.f32 %f3,%f3,0f3FB8AA3B; ex2.approx.f32 %f3,%f3; selp.f32 %f3,0.0,%f3,%p9;
    mul.rn.f32 %fl,%f4,%f0; fma.rn.f32 %fl,%f5,%f1,%fl; fma.rn.f32 %fl,%f6,%f2,%fl; fma.rn.f32 %fl,%f7,%f3,%fl;
    selp.f32 %fm,0fFF7FFFFF,%fm,%p9;
    mul.lo.u32 %r32,%r_kvh,%r_grp; add.u32 %r32,%r32,%r31;
    mul.lo.u32 %r33,%r_bi,%r_nq; add.u32 %r33,%r33,%r32; mul.lo.u32 %r33,%r33,%r_ns; add.u32 %r33,%r33,%r_sp;
    setp.eq.u32 %p3,%r_l,0; @!%p3 bra L_TC_RO;
    cvt.u64.u32 %rd10,%r33; shl.b64 %rd10,%rd10,3; add.u64 %rd10,%rd7,%rd10; st.global.v2.f32 [%rd10],{%fm,%fl};
L_TC_RO:
    shl.b32 %r34,%r31,8; shl.b32 %r35,%r_l,3; add.u32 %r34,%r34,%r35;
    cvt.u64.u32 %rd11,%r34; shl.b64 %rd11,%rd11,2; mov.u64 %rd12,s_dyn; add.u64 %rd12,%rd12,%rd11;
    ld.shared.v4.f32 {%fo0,%fo1,%fo2,%fo3},[%rd12+0]; ld.shared.v4.f32 {%fo4,%fo5,%fo6,%fo7},[%rd12+16];
    mul.rn.f32 %fo0,%fo0,%f0; mul.rn.f32 %fo1,%fo1,%f0; mul.rn.f32 %fo2,%fo2,%f0; mul.rn.f32 %fo3,%fo3,%f0; mul.rn.f32 %fo4,%fo4,%f0; mul.rn.f32 %fo5,%fo5,%f0; mul.rn.f32 %fo6,%fo6,%f0; mul.rn.f32 %fo7,%fo7,%f0;
    ld.shared.v4.f32 {%fs0,%fs1,%fs2,%fs3},[%rd12+8192]; ld.shared.v4.f32 {%fs4,%fs5,%fs6,%fs7},[%rd12+8208];
    fma.rn.f32 %fo0,%fs0,%f1,%fo0; fma.rn.f32 %fo1,%fs1,%f1,%fo1; fma.rn.f32 %fo2,%fs2,%f1,%fo2; fma.rn.f32 %fo3,%fs3,%f1,%fo3; fma.rn.f32 %fo4,%fs4,%f1,%fo4; fma.rn.f32 %fo5,%fs5,%f1,%fo5; fma.rn.f32 %fo6,%fs6,%f1,%fo6; fma.rn.f32 %fo7,%fs7,%f1,%fo7;
    ld.shared.v4.f32 {%fs0,%fs1,%fs2,%fs3},[%rd12+16384]; ld.shared.v4.f32 {%fs4,%fs5,%fs6,%fs7},[%rd12+16400];
    fma.rn.f32 %fo0,%fs0,%f2,%fo0; fma.rn.f32 %fo1,%fs1,%f2,%fo1; fma.rn.f32 %fo2,%fs2,%f2,%fo2; fma.rn.f32 %fo3,%fs3,%f2,%fo3; fma.rn.f32 %fo4,%fs4,%f2,%fo4; fma.rn.f32 %fo5,%fs5,%f2,%fo5; fma.rn.f32 %fo6,%fs6,%f2,%fo6; fma.rn.f32 %fo7,%fs7,%f2,%fo7;
    ld.shared.v4.f32 {%fs0,%fs1,%fs2,%fs3},[%rd12+24576]; ld.shared.v4.f32 {%fs4,%fs5,%fs6,%fs7},[%rd12+24592];
    fma.rn.f32 %fo0,%fs0,%f3,%fo0; fma.rn.f32 %fo1,%fs1,%f3,%fo1; fma.rn.f32 %fo2,%fs2,%f3,%fo2; fma.rn.f32 %fo3,%fs3,%f3,%fo3; fma.rn.f32 %fo4,%fs4,%f3,%fo4; fma.rn.f32 %fo5,%fs5,%f3,%fo5; fma.rn.f32 %fo6,%fs6,%f3,%fo6; fma.rn.f32 %fo7,%fs7,%f3,%fo7;
    cvt.u64.u32 %rd13,%r33; shl.b64 %rd13,%rd13,10; cvt.u64.u32 %rd14,%r35; shl.b64 %rd14,%rd14,2; add.u64 %rd13,%rd13,%rd14; add.u64 %rd13,%rd6,%rd13;
    st.global.v4.f32 [%rd13+0],{%fo0,%fo1,%fo2,%fo3}; st.global.v4.f32 [%rd13+16],{%fo4,%fo5,%fo6,%fo7};
    add.u32 %r31,%r31,4; bra L_TC_RH;
L_TC_EMPTY:
    mov.u32 %r31,%r_w; mov.f32 %fm,0fFF7FFFFF; mov.f32 %fl,0.0;
L_TC_EL:
    setp.ge.u32 %p2,%r31,%r_grp; @%p2 bra L_TC_EXIT;
    mul.lo.u32 %r32,%r_kvh,%r_grp; add.u32 %r32,%r32,%r31;
    mul.lo.u32 %r33,%r_bi,%r_nq; add.u32 %r33,%r33,%r32; mul.lo.u32 %r33,%r33,%r_ns; add.u32 %r33,%r33,%r_sp;
    setp.eq.u32 %p3,%r_l,0; @!%p3 bra L_TC_EO;
    cvt.u64.u32 %rd10,%r33; shl.b64 %rd10,%rd10,3; add.u64 %rd10,%rd7,%rd10; st.global.v2.f32 [%rd10],{%fm,%fl};
L_TC_EO:
    shl.b32 %r35,%r_l,3; cvt.u64.u32 %rd13,%r33; shl.b64 %rd13,%rd13,10; cvt.u64.u32 %rd14,%r35; shl.b64 %rd14,%rd14,2; add.u64 %rd13,%rd13,%rd14; add.u64 %rd13,%rd6,%rd13;
    st.global.v4.f32 [%rd13+0],{%fl,%fl,%fl,%fl}; st.global.v4.f32 [%rd13+16],{%fl,%fl,%fl,%fl};
    add.u32 %r31,%r31,4; bra L_TC_EL;
L_TC_EXIT: ret;
}

// 8. q_blocks_wgmma_sk_reduce_pair_f32
//    1-launch split-K reduction for 1 or 2 output tensors (Grid.z = 1 or 2). 0-ULP identical to sk_reduce_f32.
.visible .entry q_blocks_wgmma_sk_reduce_pair_f32(
    .param .u64 p_part_a, .param .u64 p_dst_a, .param .u64 p_part_b, .param .u64 p_dst_b,
    .param .u32 p_M, .param .u32 p_N, .param .u32 p_sk
) .maxntid 256, 1, 1 {
    .reg .pred %p<3>;
    .reg .u32 %r<8>;
    .reg .u64 %rd<7>;
    .reg .f32 %f0, %f1;
    mov.u32 %r0, %ctaid.x; shl.b32 %r0, %r0, 8; mov.u32 %r1, %tid.x; add.u32 %r0, %r0, %r1;
    ld.param.u32 %r2, [p_N]; setp.ge.u32 %p0, %r0, %r2; @%p0 bra L_SRP_END;
    mov.u32 %r3, %ctaid.y; ld.param.u32 %r4, [p_M]; setp.ge.u32 %p0, %r3, %r4; @%p0 bra L_SRP_END;
    ld.param.u32 %r5, [p_sk];
    mov.u32 %r6, %ctaid.z; setp.eq.u32 %p1, %r6, 0;
    ld.param.u64 %rd0, [p_part_a]; ld.param.u64 %rd1, [p_dst_a];
    ld.param.u64 %rd2, [p_part_b]; ld.param.u64 %rd3, [p_dst_b];
    selp.u64 %rd0, %rd0, %rd2, %p1; selp.u64 %rd1, %rd1, %rd3, %p1;
    mul.lo.u32 %r6, %r4, %r2; cvt.u64.u32 %rd4, %r6; shl.b64 %rd4, %rd4, 2;
    mul.lo.u32 %r7, %r3, %r2; add.u32 %r7, %r7, %r0; cvt.u64.u32 %rd5, %r7; shl.b64 %rd5, %rd5, 2;
    add.u64 %rd6, %rd0, %rd5; mov.f32 %f0, 0.0; mov.u32 %r7, 0;
L_SRP_LP:
    ld.global.nc.f32 %f1, [%rd6]; add.rn.f32 %f0, %f0, %f1;
    add.u64 %rd6, %rd6, %rd4; add.u32 %r7, %r7, 1; setp.lt.u32 %p2, %r7, %r5; @%p2 bra L_SRP_LP;
    add.u64 %rd6, %rd1, %rd5; st.global.f32 [%rd6], %f0;
L_SRP_END: ret;
}
"#;
