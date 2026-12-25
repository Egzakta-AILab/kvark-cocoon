//! Non-Hopper (`sm_80..sm_121`) Arena B V14 kernel suite (`ptx_sm120_fast14.rs`, r63):
//!  1-4. Zero-extra-VRAM `save_s0_only` fused `verify_k` kernels (`conv1d_s0`, `gdn_s0_f32`,
//!       `gdn_s0_bf16s`, `qsa_prep_s0`) eliminating 560 sequential graph nodes on 8-12 GB cards.
//!  5.   `sm120_q4_router_topk_bucket_par8_f32` - 8-warp parallel-M fused softmax + top-8 + bucket
//!       (2 barriers per 8 tokens vs 160 in `m64`, 0-ULP bit-identical to `m64` for M=1..64).
//!  6.   `sm120_nvfp4_hc_down_inj_zstc_bm8_f32` - Zero-bank-conflict F16 SMEM `s_x` + `m16n8k16`
//!       F16 Tensor Core NVFP4 `hc.down` (+SiLU) and BF16 `hc.inject` (+2*sig), prefill phase.
//!  7.   `sm120_nvfp4_hc_up_gate_mix_zstc_bm8_f32` - 4-warp parallel-stream `c=0..3` `m16n8k16`
//!       F16 Tensor Core NVFP4 `hc.up` + sigmoid + `mean_c(g * xn)` (0-bank-conflict `s_d`), BI64.
//!  8.   `sm120_fp8_rtr_nvfp4_shgu_shs_bm8_bn8_sk4_f32` - 1-launch fused FP8 block-128 Router +
//!       NVFP4 Shared Gate+Up+SwiGLU + BF16 Shared Scalar (eliminates FP8 quant + separate router).
//!  9.   `sm120_nvfp4_smem_zstc_dec_bm8_bn8_sk4_f32` - 0-bank-conflict 8 KiB SMEM `s_x` + hoisted
//!       HBM W/S prefetch + BN=8 m16n8k16 TC NVFP4 decode (0-ULP == fast13/fast12/fast9!).
//!  10.  `sm120_nvfp4_hc_down_inj_zstc_bm8_sk8_f32` - 8-way Split-K (264 CTAs) F16/BF16 TC NVFP4
//!       `hc.down` + BF16 `hc.inject` with hoisted HBM prefetch and 0-ULP BI64.
//!  11.  `sm120_hc_down_inj_sk8_reduce_post_f32` - L2-resident deterministic 8-way tree reduce +
//!       fused `scale2 * inv_hc` + SiLU / `2*sigmoid` epilogue for kernel 10.
//!  12.  `sm120_nvfp4_moe_ptrtbl_mxf4_gu_bn64_2s_f32` (sm_120a/121a) - 2-stage double-buffered
//!       BN=64 256-thread native mxf4nvf4 MoE prefill GU+SwiGLU (1 barrier/K-step, 0-ULP == fast5).
//!  13.  `sm120_nvfp4_moe_ptrtbl_mxf4_down_bn128_2s_f32` (sm_120a/121a) - 2-stage double-buffered
//!       BN=128 256-thread native mxf4nvf4 MoE prefill Down+Weight (1 barrier/K-step, 0-ULP == fast5).
//!  14.  `sm120_nvfp4_moe_ptrtbl_mxf4_gu_bn64_2s_tiled_f32` (sm_120a/121a) - compact-tiled
//!       zero-straggler variant of Kernel 12 reading `p_cnt[768]` & `p_cnt[1024+by]` (0-ULP == fast5).
//!  15.  `sm120_nvfp4_moe_ptrtbl_mxf4_down_bn128_2s_tiled_f32` (sm_120a/121a) - compact-tiled
//!       zero-straggler variant of Kernel 13 reading `p_cnt[768]` & `p_cnt[1024+by]` (0-ULP == fast5).
//!  16.  `sm120_hmma_gqa_flash_prefill_bq8_bkv16_fp8kv` (sm_89+ / sm_120a / sm_121a) - 8-warp
//!       256-thread cooperative-SMEM BQ=8 BKV=16 dense causal FP8-KV FlashAttention (8x KV reuse,
//!       0-ULP identical per query to `q4_hmma_qsa_gqa_prefill_bq1_bkv16_fp8kv` for pos < 2048).
//!
//! Never loaded on Hopper (`use_hopper_wgmma`). Pure ASCII PTX (`sm_80+` / `sm_120a` / `sm_121a`).

use std::fmt::Write;

/// Canonical LF-normalized source bytes for deterministic Rule-5 PTX module hashing.
pub fn source_lf_bytes() -> Vec<u8> {
    include_str!("ptx_sm120_fast14.rs")
        .replace("\r\n", "\n")
        .into_bytes()
}

const PTX_VERIFY_S0_BODY: &str = r#"

// 11. dflash2_gdn_verify_k_f32
// Fused K+1-step register-resident GDN speculative verify + step-ring snapshot.
// Loads the 32-float per-thread GDN state slice %fs0..%fs31 ONCE from HBM,
// executes s = 0..=k with instruction-for-instruction identical arithmetic to
// q38_gdn_step_batched_pdl_f32 (0-ULP bit-identical!), writes each s < k
// snapshot directly from registers to p_snap_ring[(s * max_b + bi)] (zero
// extra HBM reads!), and writes final s == k state ONCE back to p_states_base.
// Grid: (nv, 4, B), Block: (128, 1, 1).
// -----------------------------------------------------------------------------
.visible .entry sm120_dflash2_gdn_verify_k_s0_f32(
    .param .u64 p_qkv,
    .param .u64 p_a,
    .param .u64 p_b,
    .param .u64 p_w0,
    .param .u64 p_w1,
    .param .u64 p_states_base,
    .param .u64 p_snap_ring,
    .param .u64 p_out,
    .param .u64 p_slot_ids,
    .param .u32 p_nk,
    .param .u32 p_nv,
    .param .u64 p_slot_stride_bytes,
    .param .u32 p_batch_b,
    .param .u32 p_max_b,
    .param .u32 p_k
) {
    .shared .align 16 .f32 s_q[128];
    .shared .align 16 .f32 s_k[128];
    .shared .align 16 .f32 s_v[32];
    .shared .align 16 .f32 s_red[128];
    .shared .align 16 .f32 s_red2[128];
    .shared .align 16 .f32 s_wsum[8];
    .shared .align 16 .f32 s_meta[4];

    .reg .pred %p<8>;
    .reg .u32 %r<34>;
    .reg .u64 %rd<28>;
    .reg .f32 %f<18>;
    .reg .f32 %fs<32>;

    ld.param.u64 %rd0,  [p_qkv];
    ld.param.u64 %rd1,  [p_a];
    ld.param.u64 %rd2,  [p_b];
    ld.param.u64 %rd3,  [p_w0];
    ld.param.u64 %rd4,  [p_w1];
    ld.param.u64 %rd5,  [p_states_base];
    ld.param.u64 %rd22, [p_snap_ring];
    ld.param.u64 %rd6,  [p_out];
    ld.param.u64 %rd18, [p_slot_ids];
    ld.param.u32 %r19,  [p_nk];
    ld.param.u32 %r20,  [p_nv];
    ld.param.u64 %rd19, [p_slot_stride_bytes];
    ld.param.u32 %r28,  [p_batch_b];
    ld.param.u32 %r29,  [p_max_b];
    ld.param.u32 %r30,  [p_k];

    mov.u32 %r1, %ctaid.x;
    div.u32 %r21, %r20, %r19;
    div.u32 %r2,  %r1,  %r21;
    shl.b32 %r22, %r19, 8;
    shl.b32 %r23, %r20, 7;
    add.u32 %r24, %r22, %r23;
    shl.b32 %r25, %r19, 9;
    cvt.u64.u32 %rd16, %r25;

    mov.u32 %r3, %ctaid.y;
    mov.u32 %r4, %tid.x;
    shr.u32 %r5, %r4, 5;
    and.b32 %r6, %r4, 31;
    shl.b32 %r7, %r3, 5; add.u32 %r7, %r7, %r6;
    shl.b32 %r8, %r5, 5;

    // Preload immutable A_log (p_w0) and dt_bias (p_w1) ONCE across all k+1 steps
    cvt.u64.u32 %rd7, %r1; shl.b64 %rd7, %rd7, 1;
    add.u64 %rd8, %rd3, %rd7; ld.global.nc.u16 %r9,  [%rd8]; shl.b32 %r9,  %r9,  16; mov.b32 %f12, %r9;
    add.u64 %rd8, %rd4, %rd7; ld.global.nc.u16 %r10, [%rd8]; shl.b32 %r10, %r10, 16; mov.b32 %f13, %r10;
    mul.rn.f32 %f12, %f12, 0f3FB8AA3B; ex2.approx.f32 %f12, %f12; neg.f32 %f12, %f12;

    mov.u32 %r13, %ctaid.z; // bi in 0..B
    cvt.u64.u32 %rd20, %r13; shl.b64 %rd20, %rd20, 2; add.u64 %rd20, %rd18, %rd20;
    ld.global.u32 %r26, [%rd20];
    cvt.u64.u32 %rd21, %r26; mul.lo.u64 %rd21, %rd21, %rd19;
    add.u64 %rd5, %rd5, %rd21;

    // Tile byte offset within one slot's GDN state: %rd25
    shl.b32 %r11, %r1, 14; shl.b32 %r12, %r8, 7; add.u32 %r11, %r11, %r12; add.u32 %r11, %r11, %r7;
    cvt.u64.u32 %rd25, %r11; shl.b64 %rd25, %rd25, 2;
    add.u64 %rd9, %rd5, %rd25;

    // Precompute snapshot ring base for (s=0, bi) and step stride (%rd23 = max_b * slot_stride_bytes)
    setp.ne.u64 %p6, %rd22, 0;
    cvt.u64.u32 %rd23, %r29; mul.lo.u64 %rd23, %rd23, %rd19;
    cvt.u64.u32 %rd24, %r13; mul.lo.u64 %rd24, %rd24, %rd19;
    add.u64 %rd24, %rd24, %rd25;
    add.u64 %rd24, %rd22, %rd24; // &snap_ring[0 * max_b + bi] + tile_off

    // Load GDN state slice ONCE into %fs0..%fs31
    ld.global.f32 %fs0,  [%rd9 +     0]; ld.global.f32 %fs1,  [%rd9 +   512];
    ld.global.f32 %fs2,  [%rd9 +  1024]; ld.global.f32 %fs3,  [%rd9 +  1536];
    ld.global.f32 %fs4,  [%rd9 +  2048]; ld.global.f32 %fs5,  [%rd9 +  2560];
    ld.global.f32 %fs6,  [%rd9 +  3072]; ld.global.f32 %fs7,  [%rd9 +  3584];
    ld.global.f32 %fs8,  [%rd9 +  4096]; ld.global.f32 %fs9,  [%rd9 +  4608];
    ld.global.f32 %fs10, [%rd9 +  5120]; ld.global.f32 %fs11, [%rd9 +  5632];
    ld.global.f32 %fs12, [%rd9 +  6144]; ld.global.f32 %fs13, [%rd9 +  6656];
    ld.global.f32 %fs14, [%rd9 +  7168]; ld.global.f32 %fs15, [%rd9 +  7680];
    ld.global.f32 %fs16, [%rd9 +  8192]; ld.global.f32 %fs17, [%rd9 +  8704];
    ld.global.f32 %fs18, [%rd9 +  9216]; ld.global.f32 %fs19, [%rd9 +  9728];
    ld.global.f32 %fs20, [%rd9 + 10240]; ld.global.f32 %fs21, [%rd9 + 10752];
    ld.global.f32 %fs22, [%rd9 + 11264]; ld.global.f32 %fs23, [%rd9 + 11776];
    ld.global.f32 %fs24, [%rd9 + 12288]; ld.global.f32 %fs25, [%rd9 + 12800];
    ld.global.f32 %fs26, [%rd9 + 13312]; ld.global.f32 %fs27, [%rd9 + 13824];
    ld.global.f32 %fs28, [%rd9 + 14336]; ld.global.f32 %fs29, [%rd9 + 14848];
    ld.global.f32 %fs30, [%rd9 + 15360]; ld.global.f32 %fs31, [%rd9 + 15872];

    mov.u32 %r31, 0; // s = 0..=k
L_GDNK_LOOP:
    mad.lo.u32 %r32, %r31, %r28, %r13; // row = s * B + bi
    mul.lo.u32 %r14, %r32, %r24;
    shl.b32 %r15, %r2, 7; add.u32 %r15, %r14, %r15; add.u32 %r15, %r15, %r4;
    cvt.u64.u32 %rd10, %r15; shl.b64 %rd10, %rd10, 2; add.u64 %rd10, %rd0, %rd10;
    ld.global.f32 %f0, [%rd10];
    add.u64 %rd17, %rd10, %rd16;
    ld.global.f32 %f1, [%rd17];

    mul.rn.f32 %f2, %f0, %f0;
    shfl.sync.bfly.b32 %f3, %f2, 16, 0x1f, 0xffffffff; add.rn.f32 %f2, %f2, %f3;
    shfl.sync.bfly.b32 %f3, %f2,  8, 0x1f, 0xffffffff; add.rn.f32 %f2, %f2, %f3;
    shfl.sync.bfly.b32 %f3, %f2,  4, 0x1f, 0xffffffff; add.rn.f32 %f2, %f2, %f3;
    shfl.sync.bfly.b32 %f3, %f2,  2, 0x1f, 0xffffffff; add.rn.f32 %f2, %f2, %f3;
    shfl.sync.bfly.b32 %f3, %f2,  1, 0x1f, 0xffffffff; add.rn.f32 %f2, %f2, %f3;

    mul.rn.f32 %f16, %f1, %f1;
    shfl.sync.bfly.b32 %f17, %f16, 16, 0x1f, 0xffffffff; add.rn.f32 %f16, %f16, %f17;
    shfl.sync.bfly.b32 %f17, %f16,  8, 0x1f, 0xffffffff; add.rn.f32 %f16, %f16, %f17;
    shfl.sync.bfly.b32 %f17, %f16,  4, 0x1f, 0xffffffff; add.rn.f32 %f16, %f16, %f17;
    shfl.sync.bfly.b32 %f17, %f16,  2, 0x1f, 0xffffffff; add.rn.f32 %f16, %f16, %f17;
    shfl.sync.bfly.b32 %f17, %f16,  1, 0x1f, 0xffffffff; add.rn.f32 %f16, %f16, %f17;

    setp.eq.u32 %p1, %r6, 0;
    mov.u64 %rd11, s_wsum; cvt.u64.u32 %rd12, %r5; shl.b64 %rd12, %rd12, 2; add.u64 %rd11, %rd11, %rd12;
    @%p1 st.shared.f32 [%rd11 +  0], %f2;
    @%p1 st.shared.f32 [%rd11 + 16], %f16;

    setp.eq.u32 %p2, %r5, 0;
    @!%p2 bra L_GDNK_META_DONE;
    add.u32 %r16, %r14, %r22;
    shl.b32 %r17, %r1, 7; add.u32 %r16, %r16, %r17; add.u32 %r16, %r16, %r7;
    cvt.u64.u32 %rd13, %r16; shl.b64 %rd13, %rd13, 2; add.u64 %rd13, %rd0, %rd13;
    ld.global.f32 %f6, [%rd13];
    mov.u64 %rd14, s_v; cvt.u64.u32 %rd15, %r6; shl.b64 %rd15, %rd15, 2; add.u64 %rd14, %rd14, %rd15;
    st.shared.f32 [%rd14], %f6;

    setp.ne.u32 %p3, %r6, 0;
    @%p3 bra L_GDNK_META_DONE;
    mad.lo.u32 %r18, %r32, %r20, %r1;
    cvt.u64.u32 %rd13, %r18; shl.b64 %rd13, %rd13, 2;
    add.u64 %rd14, %rd1, %rd13; ld.global.f32 %f6, [%rd14];
    add.u64 %rd14, %rd2, %rd13; ld.global.f32 %f7, [%rd14];
    mul.rn.f32 %f8, %f7, 0fBFB8AA3B; ex2.approx.f32 %f8, %f8; add.rn.f32 %f8, %f8, 1.0; rcp.approx.f32 %f8, %f8;
    add.rn.f32 %f9, %f6, %f13;
    setp.gt.f32 %p4, %f9, 20.0;
    @%p4 bra L_GDNK_SP_DONE;
    mul.rn.f32 %f10, %f9, 0f3FB8AA3B; ex2.approx.f32 %f10, %f10; add.rn.f32 %f10, %f10, 1.0;
    lg2.approx.f32 %f10, %f10; mul.rn.f32 %f9, %f10, 0f3F317218;
L_GDNK_SP_DONE:
    mul.rn.f32 %f9, %f12, %f9; mul.rn.f32 %f9, %f9, 0f3FB8AA3B; ex2.approx.f32 %f9, %f9;
    st.shared.f32 [s_meta],     %f9;
    st.shared.f32 [s_meta + 4], %f8;
L_GDNK_META_DONE:
    bar.sync 0;

    ld.shared.f32 %f2, [s_wsum +  0]; ld.shared.f32 %f3, [s_wsum +  4];
    ld.shared.f32 %f4, [s_wsum +  8]; ld.shared.f32 %f5, [s_wsum + 12];
    add.rn.f32 %f2, %f2, %f3; add.rn.f32 %f4, %f4, %f5; add.rn.f32 %f2, %f2, %f4;
    add.rn.f32 %f2, %f2, 0f358637BD; rsqrt.approx.f32 %f2, %f2; mul.rn.f32 %f2, %f2, 0f3DB504F3;
    mul.rn.f32 %f0, %f0, %f2;
    mov.u64 %rd11, s_q; cvt.u64.u32 %rd12, %r4; shl.b64 %rd12, %rd12, 2; add.u64 %rd11, %rd11, %rd12;
    st.shared.f32 [%rd11], %f0;

    ld.shared.f32 %f2, [s_wsum + 16]; ld.shared.f32 %f3, [s_wsum + 20];
    ld.shared.f32 %f4, [s_wsum + 24]; ld.shared.f32 %f5, [s_wsum + 28];
    add.rn.f32 %f2, %f2, %f3; add.rn.f32 %f4, %f4, %f5; add.rn.f32 %f2, %f2, %f4;
    add.rn.f32 %f2, %f2, 0f358637BD; rsqrt.approx.f32 %f2, %f2; mul.rn.f32 %f1, %f1, %f2;
    mov.u64 %rd11, s_k; add.u64 %rd11, %rd11, %rd12;
    st.shared.f32 [%rd11], %f1;
    bar.sync 0;

    ld.shared.f32 %f14, [s_meta];
    ld.shared.f32 %f15, [s_meta + 4];
    mov.u64 %rd11, s_k; cvt.u64.u32 %rd12, %r8; shl.b64 %rd12, %rd12, 2; add.u64 %rd11, %rd11, %rd12;
    mov.f32 %f0, 0.0;
    mul.rn.f32 %fs0,  %fs0,  %f14; ld.shared.f32 %f1, [%rd11 +   0]; fma.rn.f32 %f0, %fs0,  %f1, %f0;
    mul.rn.f32 %fs1,  %fs1,  %f14; ld.shared.f32 %f1, [%rd11 +   4]; fma.rn.f32 %f0, %fs1,  %f1, %f0;
    mul.rn.f32 %fs2,  %fs2,  %f14; ld.shared.f32 %f1, [%rd11 +   8]; fma.rn.f32 %f0, %fs2,  %f1, %f0;
    mul.rn.f32 %fs3,  %fs3,  %f14; ld.shared.f32 %f1, [%rd11 +  12]; fma.rn.f32 %f0, %fs3,  %f1, %f0;
    mul.rn.f32 %fs4,  %fs4,  %f14; ld.shared.f32 %f1, [%rd11 +  16]; fma.rn.f32 %f0, %fs4,  %f1, %f0;
    mul.rn.f32 %fs5,  %fs5,  %f14; ld.shared.f32 %f1, [%rd11 +  20]; fma.rn.f32 %f0, %fs5,  %f1, %f0;
    mul.rn.f32 %fs6,  %fs6,  %f14; ld.shared.f32 %f1, [%rd11 +  24]; fma.rn.f32 %f0, %fs6,  %f1, %f0;
    mul.rn.f32 %fs7,  %fs7,  %f14; ld.shared.f32 %f1, [%rd11 +  28]; fma.rn.f32 %f0, %fs7,  %f1, %f0;
    mul.rn.f32 %fs8,  %fs8,  %f14; ld.shared.f32 %f1, [%rd11 +  32]; fma.rn.f32 %f0, %fs8,  %f1, %f0;
    mul.rn.f32 %fs9,  %fs9,  %f14; ld.shared.f32 %f1, [%rd11 +  36]; fma.rn.f32 %f0, %fs9,  %f1, %f0;
    mul.rn.f32 %fs10, %fs10, %f14; ld.shared.f32 %f1, [%rd11 +  40]; fma.rn.f32 %f0, %fs10, %f1, %f0;
    mul.rn.f32 %fs11, %fs11, %f14; ld.shared.f32 %f1, [%rd11 +  44]; fma.rn.f32 %f0, %fs11, %f1, %f0;
    mul.rn.f32 %fs12, %fs12, %f14; ld.shared.f32 %f1, [%rd11 +  48]; fma.rn.f32 %f0, %fs12, %f1, %f0;
    mul.rn.f32 %fs13, %fs13, %f14; ld.shared.f32 %f1, [%rd11 +  52]; fma.rn.f32 %f0, %fs13, %f1, %f0;
    mul.rn.f32 %fs14, %fs14, %f14; ld.shared.f32 %f1, [%rd11 +  56]; fma.rn.f32 %f0, %fs14, %f1, %f0;
    mul.rn.f32 %fs15, %fs15, %f14; ld.shared.f32 %f1, [%rd11 +  60]; fma.rn.f32 %f0, %fs15, %f1, %f0;
    mul.rn.f32 %fs16, %fs16, %f14; ld.shared.f32 %f1, [%rd11 +  64]; fma.rn.f32 %f0, %fs16, %f1, %f0;
    mul.rn.f32 %fs17, %fs17, %f14; ld.shared.f32 %f1, [%rd11 +  68]; fma.rn.f32 %f0, %fs17, %f1, %f0;
    mul.rn.f32 %fs18, %fs18, %f14; ld.shared.f32 %f1, [%rd11 +  72]; fma.rn.f32 %f0, %fs18, %f1, %f0;
    mul.rn.f32 %fs19, %fs19, %f14; ld.shared.f32 %f1, [%rd11 +  76]; fma.rn.f32 %f0, %fs19, %f1, %f0;
    mul.rn.f32 %fs20, %fs20, %f14; ld.shared.f32 %f1, [%rd11 +  80]; fma.rn.f32 %f0, %fs20, %f1, %f0;
    mul.rn.f32 %fs21, %fs21, %f14; ld.shared.f32 %f1, [%rd11 +  84]; fma.rn.f32 %f0, %fs21, %f1, %f0;
    mul.rn.f32 %fs22, %fs22, %f14; ld.shared.f32 %f1, [%rd11 +  88]; fma.rn.f32 %f0, %fs22, %f1, %f0;
    mul.rn.f32 %fs23, %fs23, %f14; ld.shared.f32 %f1, [%rd11 +  92]; fma.rn.f32 %f0, %fs23, %f1, %f0;
    mul.rn.f32 %fs24, %fs24, %f14; ld.shared.f32 %f1, [%rd11 +  96]; fma.rn.f32 %f0, %fs24, %f1, %f0;
    mul.rn.f32 %fs25, %fs25, %f14; ld.shared.f32 %f1, [%rd11 + 100]; fma.rn.f32 %f0, %fs25, %f1, %f0;
    mul.rn.f32 %fs26, %fs26, %f14; ld.shared.f32 %f1, [%rd11 + 104]; fma.rn.f32 %f0, %fs26, %f1, %f0;
    mul.rn.f32 %fs27, %fs27, %f14; ld.shared.f32 %f1, [%rd11 + 108]; fma.rn.f32 %f0, %fs27, %f1, %f0;
    mul.rn.f32 %fs28, %fs28, %f14; ld.shared.f32 %f1, [%rd11 + 112]; fma.rn.f32 %f0, %fs28, %f1, %f0;
    mul.rn.f32 %fs29, %fs29, %f14; ld.shared.f32 %f1, [%rd11 + 116]; fma.rn.f32 %f0, %fs29, %f1, %f0;
    mul.rn.f32 %fs30, %fs30, %f14; ld.shared.f32 %f1, [%rd11 + 120]; fma.rn.f32 %f0, %fs30, %f1, %f0;
    mul.rn.f32 %fs31, %fs31, %f14; ld.shared.f32 %f1, [%rd11 + 124]; fma.rn.f32 %f0, %fs31, %f1, %f0;

    mov.u64 %rd13, s_red; cvt.u64.u32 %rd14, %r4; shl.b64 %rd14, %rd14, 2; add.u64 %rd13, %rd13, %rd14;
    st.shared.f32 [%rd13], %f0;
    bar.sync 0;
    mov.u64 %rd13, s_red; cvt.u64.u32 %rd14, %r6; shl.b64 %rd14, %rd14, 2; add.u64 %rd13, %rd13, %rd14;
    ld.shared.f32 %f2, [%rd13 +   0]; ld.shared.f32 %f3, [%rd13 + 128];
    ld.shared.f32 %f4, [%rd13 + 256]; ld.shared.f32 %f5, [%rd13 + 384];
    add.rn.f32 %f2, %f2, %f3; add.rn.f32 %f4, %f4, %f5; add.rn.f32 %f2, %f2, %f4;

    mov.u64 %rd14, s_v; cvt.u64.u32 %rd15, %r6; shl.b64 %rd15, %rd15, 2; add.u64 %rd14, %rd14, %rd15;
    ld.shared.f32 %f6, [%rd14]; sub.rn.f32 %f6, %f6, %f2; mul.rn.f32 %f6, %f6, %f15;

    mov.u64 %rd14, s_q; cvt.u64.u32 %rd15, %r8; shl.b64 %rd15, %rd15, 2; add.u64 %rd14, %rd14, %rd15;
    mov.f32 %f0, 0.0;
    ld.shared.f32 %f1, [%rd11 +   0]; fma.rn.f32 %fs0,  %f1, %f6, %fs0;  ld.shared.f32 %f2, [%rd14 +   0]; fma.rn.f32 %f0, %fs0,  %f2, %f0;
    ld.shared.f32 %f1, [%rd11 +   4]; fma.rn.f32 %fs1,  %f1, %f6, %fs1;  ld.shared.f32 %f2, [%rd14 +   4]; fma.rn.f32 %f0, %fs1,  %f2, %f0;
    ld.shared.f32 %f1, [%rd11 +   8]; fma.rn.f32 %fs2,  %f1, %f6, %fs2;  ld.shared.f32 %f2, [%rd14 +   8]; fma.rn.f32 %f0, %fs2,  %f2, %f0;
    ld.shared.f32 %f1, [%rd11 +  12]; fma.rn.f32 %fs3,  %f1, %f6, %fs3;  ld.shared.f32 %f2, [%rd14 +  12]; fma.rn.f32 %f0, %fs3,  %f2, %f0;
    ld.shared.f32 %f1, [%rd11 +  16]; fma.rn.f32 %fs4,  %f1, %f6, %fs4;  ld.shared.f32 %f2, [%rd14 +  16]; fma.rn.f32 %f0, %fs4,  %f2, %f0;
    ld.shared.f32 %f1, [%rd11 +  20]; fma.rn.f32 %fs5,  %f1, %f6, %fs5;  ld.shared.f32 %f2, [%rd14 +  20]; fma.rn.f32 %f0, %fs5,  %f2, %f0;
    ld.shared.f32 %f1, [%rd11 +  24]; fma.rn.f32 %fs6,  %f1, %f6, %fs6;  ld.shared.f32 %f2, [%rd14 +  24]; fma.rn.f32 %f0, %fs6,  %f2, %f0;
    ld.shared.f32 %f1, [%rd11 +  28]; fma.rn.f32 %fs7,  %f1, %f6, %fs7;  ld.shared.f32 %f2, [%rd14 +  28]; fma.rn.f32 %f0, %fs7,  %f2, %f0;
    ld.shared.f32 %f1, [%rd11 +  32]; fma.rn.f32 %fs8,  %f1, %f6, %fs8;  ld.shared.f32 %f2, [%rd14 +  32]; fma.rn.f32 %f0, %fs8,  %f2, %f0;
    ld.shared.f32 %f1, [%rd11 +  36]; fma.rn.f32 %fs9,  %f1, %f6, %fs9;  ld.shared.f32 %f2, [%rd14 +  36]; fma.rn.f32 %f0, %fs9,  %f2, %f0;
    ld.shared.f32 %f1, [%rd11 +  40]; fma.rn.f32 %fs10, %f1, %f6, %fs10; ld.shared.f32 %f2, [%rd14 +  40]; fma.rn.f32 %f0, %fs10, %f2, %f0;
    ld.shared.f32 %f1, [%rd11 +  44]; fma.rn.f32 %fs11, %f1, %f6, %fs11; ld.shared.f32 %f2, [%rd14 +  44]; fma.rn.f32 %f0, %fs11, %f2, %f0;
    ld.shared.f32 %f1, [%rd11 +  48]; fma.rn.f32 %fs12, %f1, %f6, %fs12; ld.shared.f32 %f2, [%rd14 +  48]; fma.rn.f32 %f0, %fs12, %f2, %f0;
    ld.shared.f32 %f1, [%rd11 +  52]; fma.rn.f32 %fs13, %f1, %f6, %fs13; ld.shared.f32 %f2, [%rd14 +  52]; fma.rn.f32 %f0, %fs13, %f2, %f0;
    ld.shared.f32 %f1, [%rd11 +  56]; fma.rn.f32 %fs14, %f1, %f6, %fs14; ld.shared.f32 %f2, [%rd14 +  56]; fma.rn.f32 %f0, %fs14, %f2, %f0;
    ld.shared.f32 %f1, [%rd11 +  60]; fma.rn.f32 %fs15, %f1, %f6, %fs15; ld.shared.f32 %f2, [%rd14 +  60]; fma.rn.f32 %f0, %fs15, %f2, %f0;
    ld.shared.f32 %f1, [%rd11 +  64]; fma.rn.f32 %fs16, %f1, %f6, %fs16; ld.shared.f32 %f2, [%rd14 +  64]; fma.rn.f32 %f0, %fs16, %f2, %f0;
    ld.shared.f32 %f1, [%rd11 +  68]; fma.rn.f32 %fs17, %f1, %f6, %fs17; ld.shared.f32 %f2, [%rd14 +  68]; fma.rn.f32 %f0, %fs17, %f2, %f0;
    ld.shared.f32 %f1, [%rd11 +  72]; fma.rn.f32 %fs18, %f1, %f6, %fs18; ld.shared.f32 %f2, [%rd14 +  72]; fma.rn.f32 %f0, %fs18, %f2, %f0;
    ld.shared.f32 %f1, [%rd11 +  76]; fma.rn.f32 %fs19, %f1, %f6, %fs19; ld.shared.f32 %f2, [%rd14 +  76]; fma.rn.f32 %f0, %fs19, %f2, %f0;
    ld.shared.f32 %f1, [%rd11 +  80]; fma.rn.f32 %fs20, %f1, %f6, %fs20; ld.shared.f32 %f2, [%rd14 +  80]; fma.rn.f32 %f0, %fs20, %f2, %f0;
    ld.shared.f32 %f1, [%rd11 +  84]; fma.rn.f32 %fs21, %f1, %f6, %fs21; ld.shared.f32 %f2, [%rd14 +  84]; fma.rn.f32 %f0, %fs21, %f2, %f0;
    ld.shared.f32 %f1, [%rd11 +  88]; fma.rn.f32 %fs22, %f1, %f6, %fs22; ld.shared.f32 %f2, [%rd14 +  88]; fma.rn.f32 %f0, %fs22, %f2, %f0;
    ld.shared.f32 %f1, [%rd11 +  92]; fma.rn.f32 %fs23, %f1, %f6, %fs23; ld.shared.f32 %f2, [%rd14 +  92]; fma.rn.f32 %f0, %fs23, %f2, %f0;
    ld.shared.f32 %f1, [%rd11 +  96]; fma.rn.f32 %fs24, %f1, %f6, %fs24; ld.shared.f32 %f2, [%rd14 +  96]; fma.rn.f32 %f0, %fs24, %f2, %f0;
    ld.shared.f32 %f1, [%rd11 + 100]; fma.rn.f32 %fs25, %f1, %f6, %fs25; ld.shared.f32 %f2, [%rd14 + 100]; fma.rn.f32 %f0, %fs25, %f2, %f0;
    ld.shared.f32 %f1, [%rd11 + 104]; fma.rn.f32 %fs26, %f1, %f6, %fs26; ld.shared.f32 %f2, [%rd14 + 104]; fma.rn.f32 %f0, %fs26, %f2, %f0;
    ld.shared.f32 %f1, [%rd11 + 108]; fma.rn.f32 %fs27, %f1, %f6, %fs27; ld.shared.f32 %f2, [%rd14 + 108]; fma.rn.f32 %f0, %fs27, %f2, %f0;
    ld.shared.f32 %f1, [%rd11 + 112]; fma.rn.f32 %fs28, %f1, %f6, %fs28; ld.shared.f32 %f2, [%rd14 + 112]; fma.rn.f32 %f0, %fs28, %f2, %f0;
    ld.shared.f32 %f1, [%rd11 + 116]; fma.rn.f32 %fs29, %f1, %f6, %fs29; ld.shared.f32 %f2, [%rd14 + 116]; fma.rn.f32 %f0, %fs29, %f2, %f0;
    ld.shared.f32 %f1, [%rd11 + 120]; fma.rn.f32 %fs30, %f1, %f6, %fs30; ld.shared.f32 %f2, [%rd14 + 120]; fma.rn.f32 %f0, %fs30, %f2, %f0;
    ld.shared.f32 %f1, [%rd11 + 124]; fma.rn.f32 %fs31, %f1, %f6, %fs31; ld.shared.f32 %f2, [%rd14 + 124]; fma.rn.f32 %f0, %fs31, %f2, %f0;

    mov.u64 %rd13, s_red2; cvt.u64.u32 %rd14, %r4; shl.b64 %rd14, %rd14, 2; add.u64 %rd13, %rd13, %rd14;
    st.shared.f32 [%rd13], %f0;
    bar.sync 0;

    @!%p2 bra L_GDNK_SNAP;
    mov.u64 %rd13, s_red2; cvt.u64.u32 %rd14, %r6; shl.b64 %rd14, %rd14, 2; add.u64 %rd13, %rd13, %rd14;
    ld.shared.f32 %f2, [%rd13 +   0]; ld.shared.f32 %f3, [%rd13 + 128];
    ld.shared.f32 %f4, [%rd13 + 256]; ld.shared.f32 %f5, [%rd13 + 384];
    add.rn.f32 %f2, %f2, %f3; add.rn.f32 %f4, %f4, %f5; add.rn.f32 %f2, %f2, %f4;
    mul.lo.u32 %r16, %r32, %r23;
    shl.b32 %r17, %r1, 7; add.u32 %r16, %r16, %r17; add.u32 %r16, %r16, %r7;
    cvt.u64.u32 %rd15, %r16; shl.b64 %rd15, %rd15, 2; add.u64 %rd15, %rd6, %rd15;
    st.global.f32 [%rd15], %f2;

L_GDNK_SNAP:
    // If s < k and snap_ring != 0, snapshot %fs0..%fs31 straight from registers (zero extra reads!)
    setp.eq.u32 %p5, %r31, 0;
    and.pred %p7, %p5, %p6;
    @!%p7 bra L_GDNK_NEXT;
    cvt.u64.u32 %rd26, %r31;
    mad.lo.u64 %rd27, %rd26, %rd23, %rd24;
    st.global.f32 [%rd27 +     0], %fs0;  st.global.f32 [%rd27 +   512], %fs1;
    st.global.f32 [%rd27 +  1024], %fs2;  st.global.f32 [%rd27 +  1536], %fs3;
    st.global.f32 [%rd27 +  2048], %fs4;  st.global.f32 [%rd27 +  2560], %fs5;
    st.global.f32 [%rd27 +  3072], %fs6;  st.global.f32 [%rd27 +  3584], %fs7;
    st.global.f32 [%rd27 +  4096], %fs8;  st.global.f32 [%rd27 +  4608], %fs9;
    st.global.f32 [%rd27 +  5120], %fs10; st.global.f32 [%rd27 +  5632], %fs11;
    st.global.f32 [%rd27 +  6144], %fs12; st.global.f32 [%rd27 +  6656], %fs13;
    st.global.f32 [%rd27 +  7168], %fs14; st.global.f32 [%rd27 +  7680], %fs15;
    st.global.f32 [%rd27 +  8192], %fs16; st.global.f32 [%rd27 +  8704], %fs17;
    st.global.f32 [%rd27 +  9216], %fs18; st.global.f32 [%rd27 +  9728], %fs19;
    st.global.f32 [%rd27 + 10240], %fs20; st.global.f32 [%rd27 + 10752], %fs21;
    st.global.f32 [%rd27 + 11264], %fs22; st.global.f32 [%rd27 + 11776], %fs23;
    st.global.f32 [%rd27 + 12288], %fs24; st.global.f32 [%rd27 + 12800], %fs25;
    st.global.f32 [%rd27 + 13312], %fs26; st.global.f32 [%rd27 + 13824], %fs27;
    st.global.f32 [%rd27 + 14336], %fs28; st.global.f32 [%rd27 + 14848], %fs29;
    st.global.f32 [%rd27 + 15360], %fs30; st.global.f32 [%rd27 + 15872], %fs31;

L_GDNK_NEXT:
    bar.sync 0;
    add.u32 %r31, %r31, 1;
    setp.le.u32 %p5, %r31, %r30;
    @%p5 bra L_GDNK_LOOP;

    // Final store of live GDN state at s == k ONCE back to HBM
    st.global.f32 [%rd9 +     0], %fs0;  st.global.f32 [%rd9 +   512], %fs1;
    st.global.f32 [%rd9 +  1024], %fs2;  st.global.f32 [%rd9 +  1536], %fs3;
    st.global.f32 [%rd9 +  2048], %fs4;  st.global.f32 [%rd9 +  2560], %fs5;
    st.global.f32 [%rd9 +  3072], %fs6;  st.global.f32 [%rd9 +  3584], %fs7;
    st.global.f32 [%rd9 +  4096], %fs8;  st.global.f32 [%rd9 +  4608], %fs9;
    st.global.f32 [%rd9 +  5120], %fs10; st.global.f32 [%rd9 +  5632], %fs11;
    st.global.f32 [%rd9 +  6144], %fs12; st.global.f32 [%rd9 +  6656], %fs13;
    st.global.f32 [%rd9 +  7168], %fs14; st.global.f32 [%rd9 +  7680], %fs15;
    st.global.f32 [%rd9 +  8192], %fs16; st.global.f32 [%rd9 +  8704], %fs17;
    st.global.f32 [%rd9 +  9216], %fs18; st.global.f32 [%rd9 +  9728], %fs19;
    st.global.f32 [%rd9 + 10240], %fs20; st.global.f32 [%rd9 + 10752], %fs21;
    st.global.f32 [%rd9 + 11264], %fs22; st.global.f32 [%rd9 + 11776], %fs23;
    st.global.f32 [%rd9 + 12288], %fs24; st.global.f32 [%rd9 + 12800], %fs25;
    st.global.f32 [%rd9 + 13312], %fs26; st.global.f32 [%rd9 + 13824], %fs27;
    st.global.f32 [%rd9 + 14336], %fs28; st.global.f32 [%rd9 + 14848], %fs29;
    st.global.f32 [%rd9 + 15360], %fs30; st.global.f32 [%rd9 + 15872], %fs31;
    ret;
}

// -----------------------------------------------------------------------------
// 12. dflash2_conv1d_silu_verify_k_f32
// Fused K+1-step register-resident conv1d + SiLU speculative verify + step-ring
// snapshot. Loads the 4 BF16 weights and 3 F32 conv state taps ONCE from HBM,
// loops s = 0..=k in registers with instruction-for-instruction identical math
// to q4_conv1d_silu_batched_f32 (0-ULP bit-identical!), writes each s < k
// snapshot directly from registers to p_snap_ring[(s * max_b + bi)], and writes
// final s == k state ONCE back to p_states_base[sid].
// Eliminates 420 sequential CUDA Graph nodes per verify step (30 layers x 14).
// Grid: (ceil(C/128), B, 1), Block: (128, 1, 1).
// -----------------------------------------------------------------------------
.visible .entry sm120_dflash2_conv1d_silu_verify_k_s0_f32(
    .param .u64 p_in,
    .param .u64 p_states_base,
    .param .u64 p_snap_ring,
    .param .u64 p_w_bf16,
    .param .u64 p_out,
    .param .u64 p_slot_ids,
    .param .u32 p_C,
    .param .u32 p_B,
    .param .u32 p_max_b,
    .param .u32 p_k,
    .param .u64 p_slot_stride_bytes
) {
    .reg .pred %p<4>;
    .reg .u32 %r<16>;
    .reg .u64 %rd<22>;
    .reg .f32 %f<16>;

    ld.param.u64 %rd0,  [p_in];
    ld.param.u64 %rd1,  [p_states_base];
    ld.param.u64 %rd16, [p_snap_ring];
    ld.param.u64 %rd2,  [p_w_bf16];
    ld.param.u64 %rd3,  [p_out];
    ld.param.u64 %rd12, [p_slot_ids];
    ld.param.u32 %r1,   [p_C];
    ld.param.u32 %r9,   [p_B];
    ld.param.u32 %r10,  [p_max_b];
    ld.param.u32 %r11,  [p_k];
    ld.param.u64 %rd13, [p_slot_stride_bytes];

    mov.u32 %r2, %ctaid.x; shl.b32 %r2, %r2, 7; mov.u32 %r3, %tid.x; add.u32 %r2, %r2, %r3;
    setp.ge.u32 %p0, %r2, %r1;
    @%p0 bra L_CVK_EXIT;

    mov.u32 %r7, %ctaid.y; // bi in 0..B-1
    cvt.u64.u32 %rd14, %r7; shl.b64 %rd14, %rd14, 2; add.u64 %rd14, %rd12, %rd14;
    ld.global.nc.u32 %r8, [%rd14]; // sid = slot_ids[bi]
    cvt.u64.u32 %rd15, %r8; mul.lo.u64 %rd15, %rd15, %rd13;
    add.u64 %rd1, %rd1, %rd15; // &states[sid, 0, 0]

    // Load 4 BF16 weights ONCE for channel c
    cvt.u64.u32 %rd4, %r2;
    shl.b64 %rd5, %rd4, 3; add.u64 %rd5, %rd2, %rd5;
    ld.global.nc.v2.u32 {%r4, %r5}, [%rd5];
    shl.b32 %r6, %r4, 16;         mov.b32 %f0, %r6;
    and.b32 %r6, %r4, 0xFFFF0000; mov.b32 %f1, %r6;
    shl.b32 %r6, %r5, 16;         mov.b32 %f2, %r6;
    and.b32 %r6, %r5, 0xFFFF0000; mov.b32 %f3, %r6;

    cvt.u64.u32 %rd6, %r1; shl.b64 %rd6, %rd6, 2; // C * 4 bytes
    shl.b64 %rd7, %rd4, 2;                         // c * 4 bytes
    add.u64 %rd8,  %rd1, %rd7; ld.global.f32 %f4, [%rd8];
    add.u64 %rd9,  %rd8, %rd6; ld.global.f32 %f5, [%rd9];
    add.u64 %rd10, %rd9, %rd6; ld.global.f32 %f6, [%rd10];

    // Step stride in p_in/p_out: B * C * 4 bytes
    cvt.u64.u32 %rd17, %r9; mul.lo.u64 %rd17, %rd17, %rd6;
    // Initial row offset for s=0: bi * C * 4 + c * 4
    cvt.u64.u32 %rd14, %r7; mul.lo.u64 %rd14, %rd14, %rd6; add.u64 %rd14, %rd14, %rd7;

    mov.u32 %r12, 0; // s = 0..=k
L_CVK_STEP:
    add.u64 %rd11, %rd0, %rd14; ld.global.nc.f32 %f7, [%rd11];
    mul.f32 %f8, %f4, %f0;
    fma.rn.f32 %f8, %f5, %f1, %f8;
    fma.rn.f32 %f8, %f6, %f2, %f8;
    fma.rn.f32 %f8, %f7, %f3, %f8;
    mul.f32 %f9, %f8, 0fBFB8AA3B; ex2.approx.f32 %f10, %f9; add.f32 %f10, %f10, 1.0; rcp.approx.f32 %f11, %f10;
    mul.f32 %f8, %f8, %f11;
    add.u64 %rd11, %rd3, %rd14; st.global.f32 [%rd11], %f8;

    // Shift state in registers: (f4, f5, f6) <- (f5, f6, f7)
    mov.f32 %f4, %f5;
    mov.f32 %f5, %f6;
    mov.f32 %f6, %f7;

    // If s < k and snap_ring != 0: store snapshot (f4, f5, f6) directly from registers!
    setp.eq.u32 %p1, %r12, 0;
    setp.ne.u64 %p2, %rd16, 0;
    and.pred %p1, %p1, %p2;
    @!%p1 bra L_CVK_NEXT;

    mad.lo.u32 %r13, %r12, %r10, %r7; // s * max_b + bi
    cvt.u64.u32 %rd18, %r13; mul.lo.u64 %rd18, %rd18, %rd13;
    add.u64 %rd18, %rd16, %rd18;
    add.u64 %rd19, %rd18, %rd7;
    st.global.f32 [%rd19], %f4;
    add.u64 %rd19, %rd19, %rd6;
    st.global.f32 [%rd19], %f5;
    add.u64 %rd19, %rd19, %rd6;
    st.global.f32 [%rd19], %f6;

L_CVK_NEXT:
    setp.eq.u32 %p3, %r12, %r11;
    @%p3 bra L_CVK_STORE_FINAL;
    add.u32 %r12, %r12, 1;
    add.u64 %rd14, %rd14, %rd17;
    bra L_CVK_STEP;

L_CVK_STORE_FINAL:
    st.global.f32 [%rd8],  %f4;
    st.global.f32 [%rd9],  %f5;
    st.global.f32 [%rd10], %f6;

L_CVK_EXIT:
    ret;
}

// -----------------------------------------------------------------------------
// 13. dflash2_qsa_prep_verify_k_f32
// Fused K+1-step QSA Q-prep + register-resident K-pool/tail + step-ring snap.
// Grid: (5, (k + 1) * B, 1), Block: (128, 1, 1).
//   - ctaid.x in 0..3: exact q4_qsa_prep_q_f32 for row = ctaid.y in 0..M-1.
//   - ctaid.x == 4: only ctaid.y < B runs; loads raw_k_tail[sid, 0..3, d] ONCE
//     into registers, loops s = 0..=k with instruction-for-instruction identical
//     math to q4_qsa_prep_q_pool_k_paged_f32 (0-ULP bit-identical!), writes each
//     s < k snapshot to p_snap_tail[(s * max_b + bi)], and writes final tail ONCE.
// Eliminates 140 sequential CUDA Graph nodes per verify step (10 layers x 14).
// -----------------------------------------------------------------------------
.visible .entry sm120_dflash2_qsa_prep_verify_k_s0_f32(
    .param .u64 p_qk_proj,
    .param .u64 p_raw_k_tail_base,
    .param .u64 p_snap_tail_ring,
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
    .param .u32 p_B,
    .param .u32 p_max_b,
    .param .u32 p_k,
    .param .f32 p_eps
) {
    .shared .align 4 .f32 s_vec[128];
    .shared .align 4 .f32 s_warp[4];
    .reg .pred %p<10>;
    .reg .b16  %h<3>;
    .reg .u32  %r<32>;
    .reg .u64  %rd<24>;
    .reg .f32  %f<20>;
    .reg .f32  %ft0, %ft1, %ft2, %ft3;

    ld.param.u64 %rd0,  [p_qk_proj];
    ld.param.u64 %rd1,  [p_raw_k_tail_base];
    ld.param.u64 %rd18, [p_snap_tail_ring];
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
    ld.param.u32 %r21,  [p_B];
    ld.param.u32 %r22,  [p_max_b];
    ld.param.u32 %r23,  [p_k];
    ld.param.f32 %f14,  [p_eps];

    mov.u32 %r1, %ctaid.x;  // 0..3 = Q head, 4 = K pool/tail loop
    mov.u32 %r2, %ctaid.y;  // row in 0..M-1 (or bi in 0..B-1 for K)
    mov.u32 %r3, %tid.x;    // d in 0..127
    shr.u32 %r4, %r3, 5;    // warp 0..3
    and.b32 %r5, %r3, 31;   // lane 0..31

    setp.eq.u32 %p0, %r1, 4;
    @%p0 bra L_QVK_K;

    // --- Q path (ctaid.x in 0..3): exact q4_qsa_prep_q_f32 for row = ctaid.y ---
    cvt.u64.u32 %rd11, %r2; shl.b64 %rd11, %rd11, 2;
    add.u64 %rd12, %rd10, %rd11; ld.global.u32 %r7, [%rd12]; // cur_pos[row]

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
    @%p2 bra L_QVK_Q_DONE;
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

L_QVK_Q_DONE:
    bar.sync 0;
    ld.shared.f32 %f0, [%rd15];
    shl.b32 %r12, %r2, 9; shl.b32 %r13, %r1, 7; add.u32 %r12, %r12, %r13; add.u32 %r12, %r12, %r3;
    cvt.u64.u32 %rd16, %r12; shl.b64 %rd16, %rd16, 2; add.u64 %rd16, %rd6, %rd16;
    st.global.f32 [%rd16], %f0;
    ret;

    // --- K pool + tail path (ctaid.x == 4): only bi = ctaid.y < B executes ---
L_QVK_K:
    setp.ge.u32 %p1, %r2, %r21;
    @%p1 bra L_QVK_EXIT;

    cvt.u64.u32 %rd11, %r2; shl.b64 %rd11, %rd11, 2;
    add.u64 %rd12, %rd9, %rd11; ld.global.u32 %r20, [%rd12]; // sid = slot_ids[bi]
    cvt.u64.u32 %rd13, %r20; shl.b64 %rd13, %rd13, 11; add.u64 %rd1, %rd1, %rd13; // &raw_k_tail[sid, 0, 0]

    // Load 4 tail entries ONCE into registers (%ft0..%ft3)
    cvt.u64.u32 %rd19, %r3; shl.b64 %rd19, %rd19, 2;
    add.u64 %rd20, %rd1, %rd19;
    ld.global.f32 %ft0, [%rd20 +    0];
    ld.global.f32 %ft1, [%rd20 +  512];
    ld.global.f32 %ft2, [%rd20 + 1024];
    ld.global.f32 %ft3, [%rd20 + 1536];

    // Load knorm[d] ONCE
    cvt.u64.u32 %rd13, %r3; shl.b64 %rd13, %rd13, 1; add.u64 %rd13, %rd3, %rd13;
    ld.global.nc.u16 %r24, [%rd13]; shl.b32 %r24, %r24, 16; mov.b32 %f15, %r24;
    add.rn.f32 %f15, %f15, 1.0;

    mov.u64 %rd15, s_vec; add.u64 %rd15, %rd15, %rd19;
    mov.u32 %r25, 0; // s = 0..=k
L_QVK_K_STEP:
    mad.lo.u32 %r26, %r25, %r21, %r2; // row = s * B + bi
    cvt.u64.u32 %rd11, %r26; shl.b64 %rd11, %rd11, 2;
    add.u64 %rd12, %rd10, %rd11; ld.global.u32 %r7, [%rd12]; // cur_pos = pos_arr[row]

    mul.lo.u32 %r8, %r26, 640; add.u32 %r8, %r8, 512; add.u32 %r8, %r8, %r3;
    cvt.u64.u32 %rd12, %r8; shl.b64 %rd12, %rd12, 2; add.u64 %rd12, %rd0, %rd12;
    ld.global.f32 %f3, [%rd12]; // k_raw[row, d]

    and.b32 %r9, %r7, 3; // slot = cur_pos & 3
    setp.eq.u32 %p2, %r9, 0;
    @%p2 mov.f32 %ft0, %f3;
    setp.eq.u32 %p3, %r9, 1;
    @%p3 mov.f32 %ft1, %f3;
    setp.eq.u32 %p4, %r9, 2;
    @%p4 mov.f32 %ft2, %f3;
    setp.eq.u32 %p5, %r9, 3;
    @!%p5 bra L_QVK_K_SNAP;

    // slot == 3: exact pool of (%ft0, %ft1, %ft2, %f3) -> k_pool_bf16
    add.rn.f32 %f0, %ft0, %ft1; add.rn.f32 %f2, %ft2, %f3; add.rn.f32 %f0, %f0, %f2;
    mul.rn.f32 %f0, %f0, 0f3E800000;
    cvt.rn.bf16.f32 %h0, %f0; cvt.f32.bf16 %f0, %h0;

    mul.rn.f32 %f4, %f0, %f0;
    shfl.sync.bfly.b32 %f5, %f4, 16, 0x1f, 0xffffffff; add.rn.f32 %f4, %f4, %f5;
    shfl.sync.bfly.b32 %f5, %f4,  8, 0x1f, 0xffffffff; add.rn.f32 %f4, %f4, %f5;
    shfl.sync.bfly.b32 %f5, %f4,  4, 0x1f, 0xffffffff; add.rn.f32 %f4, %f4, %f5;
    shfl.sync.bfly.b32 %f5, %f4,  2, 0x1f, 0xffffffff; add.rn.f32 %f4, %f4, %f5;
    shfl.sync.bfly.b32 %f5, %f4,  1, 0x1f, 0xffffffff; add.rn.f32 %f4, %f4, %f5;
    setp.eq.u32 %p6, %r5, 0;
    mov.u64 %rd13, s_warp; cvt.u64.u32 %rd14, %r4; shl.b64 %rd14, %rd14, 2; add.u64 %rd13, %rd13, %rd14;
    @%p6 st.shared.f32 [%rd13], %f4;
    bar.sync 0;
    ld.shared.f32 %f4, [s_warp];     ld.shared.f32 %f5, [s_warp + 4];
    ld.shared.f32 %f6, [s_warp + 8]; ld.shared.f32 %f7, [s_warp + 12];
    add.rn.f32 %f4, %f4, %f5; add.rn.f32 %f6, %f6, %f7; add.rn.f32 %f4, %f4, %f6;
    mul.rn.f32 %f4, %f4, 0f3C000000; add.rn.f32 %f4, %f4, %f14; rsqrt.approx.f32 %f4, %f4;

    mul.rn.f32 %f0, %f0, %f4; mul.rn.f32 %f0, %f0, %f15;
    cvt.rn.bf16.f32 %h0, %f0; cvt.f32.bf16 %f0, %h0;

    st.shared.f32 [%rd15], %f0;
    bar.sync 0;

    shr.u32 %r6, %r7, 2;           // b = cur_pos >> 2
    shl.b32 %r10, %r6, 2;          // blk_tok_start = 4 * b
    setp.ge.u32 %p7, %r3, 32;
    @%p7 bra L_QVK_K_ROPE_DONE;
    shl.b32 %r14, %r10, 5; add.u32 %r14, %r14, %r3;
    cvt.u64.u32 %rd14, %r14; shl.b64 %rd14, %rd14, 2;
    add.u64 %rd16, %rd4, %rd14; ld.global.nc.f32 %f8, [%rd16];
    add.u64 %rd16, %rd5, %rd14; ld.global.nc.f32 %f9, [%rd16];
    ld.shared.f32 %f10, [%rd15]; ld.shared.f32 %f11, [%rd15 + 128];
    mul.rn.f32 %f12, %f10, %f8; neg.f32 %f13, %f11; fma.rn.f32 %f12, %f13, %f9, %f12;
    mul.rn.f32 %f13, %f11, %f8; fma.rn.f32 %f13, %f10, %f9, %f13;
    st.shared.f32 [%rd15],       %f12;
    st.shared.f32 [%rd15 + 128], %f13;

L_QVK_K_ROPE_DONE:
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

L_QVK_K_SNAP:
    // If s < k and snap_tail_ring != 0: store current tail (%ft0..%ft3) into snap_tail_ring[(s * max_b + bi)]
    setp.eq.u32 %p6, %r25, 0;
    setp.ne.u64 %p7, %rd18, 0;
    and.pred %p6, %p6, %p7;
    @!%p6 bra L_QVK_K_NEXT;

    mad.lo.u32 %r27, %r25, %r22, %r2; // s * max_b + bi
    cvt.u64.u32 %rd21, %r27; shl.b64 %rd21, %rd21, 11; // * 2048 bytes
    add.u64 %rd21, %rd18, %rd21;
    add.u64 %rd21, %rd21, %rd19;
    st.global.f32 [%rd21 +    0], %ft0;
    st.global.f32 [%rd21 +  512], %ft1;
    st.global.f32 [%rd21 + 1024], %ft2;
    st.global.f32 [%rd21 + 1536], %ft3;

L_QVK_K_NEXT:
    setp.eq.u32 %p8, %r25, %r23;
    @%p8 bra L_QVK_K_STORE_FINAL;
    add.u32 %r25, %r25, 1;
    bra L_QVK_K_STEP;

L_QVK_K_STORE_FINAL:
    st.global.f32 [%rd20 +    0], %ft0;
    st.global.f32 [%rd20 +  512], %ft1;
    st.global.f32 [%rd20 + 1024], %ft2;
    st.global.f32 [%rd20 + 1536], %ft3;

L_QVK_EXIT:
    ret;
}

// -----------------------------------------------------------------------------
// 14. dflash2_gdn_verify_k_bf16s
// Fused K+1-step register-resident BF16-state GDN speculative verify + step-ring
// snapshot. Vectorized 2-column (128B-coalesced ld/st.global.b32) layout matching
// q38_gdn_step_batched_pdl_bf16s instruction-for-instruction (0-ULP bit-identical!).
// Loads 64 BF16 state elements per thread ONCE from HBM, runs s = 0..=k entirely
// in registers with exact per-step BF16 round-trip, writes each s < k snapshot
// straight from registers to p_snap_ring[(s * max_b + bi)], and writes final s == k
// state ONCE back to p_states_base[sid].
// Grid: (nv, 2, B), Block: (128, 1, 1).
// -----------------------------------------------------------------------------
.visible .entry sm120_dflash2_gdn_verify_k_s0_bf16s(
    .param .u64 p_qkv,
    .param .u64 p_a,
    .param .u64 p_b,
    .param .u64 p_w0,
    .param .u64 p_w1,
    .param .u64 p_states_base,
    .param .u64 p_snap_ring,
    .param .u64 p_out,
    .param .u64 p_slot_ids,
    .param .u32 p_nk,
    .param .u32 p_nv,
    .param .u64 p_slot_stride_bytes,
    .param .u32 p_batch_b,
    .param .u32 p_max_b,
    .param .u32 p_k
) {
    .shared .align 16 .f32 s_q[128];
    .shared .align 16 .f32 s_k[128];
    .shared .align 16 .f32 s_v[64];
    .shared .align 16 .f32 s_red[256];
    .shared .align 16 .f32 s_red2[256];
    .shared .align 16 .f32 s_wsum[8];
    .shared .align 16 .f32 s_meta[4];

    .reg .pred %p<10>;
    .reg .b32  %pk<2>;
    .reg .u32  %r<36>;
    .reg .u64  %rd<28>;
    .reg .f32  %f<20>;
    .reg .f32  %fa<32>, %fb<32>;

    ld.param.u64 %rd0,  [p_qkv];
    ld.param.u64 %rd1,  [p_a];
    ld.param.u64 %rd2,  [p_b];
    ld.param.u64 %rd3,  [p_w0];
    ld.param.u64 %rd4,  [p_w1];
    ld.param.u64 %rd5,  [p_states_base];
    ld.param.u64 %rd22, [p_snap_ring];
    ld.param.u64 %rd6,  [p_out];
    ld.param.u64 %rd18, [p_slot_ids];
    ld.param.u32 %r20,  [p_nk];
    ld.param.u32 %r21,  [p_nv];
    ld.param.u64 %rd19, [p_slot_stride_bytes];
    ld.param.u32 %r30,  [p_batch_b];
    ld.param.u32 %r31,  [p_max_b];
    ld.param.u32 %r32,  [p_k];

    mov.u32 %r1,  %ctaid.x;
    mov.u32 %r2,  %ctaid.y;
    mov.u32 %r13, %ctaid.z;
    mov.u32 %r4,  %tid.x;
    shr.u32 %r5,  %r4, 5;
    and.b32 %r6,  %r4, 31;
    shl.b32 %r28, %r6, 1;
    shl.b32 %r7,  %r2, 6;
    add.u32 %r7,  %r7, %r28;
    shl.b32 %r8,  %r5, 5;
    div.u32 %r22, %r21, %r20;
    div.u32 %r3,  %r1, %r22;
    shl.b32 %r22, %r20, 7;
    shl.b32 %r23, %r21, 7;
    shl.b32 %r24, %r22, 1;
    add.u32 %r24, %r24, %r23;

    // Preload immutable A_log[vh] and dt_bias[vh] ONCE across all k+1 steps
    cvt.u64.u32 %rd7, %r1; shl.b64 %rd7, %rd7, 1;
    add.u64 %rd8, %rd3, %rd7; ld.global.nc.u16 %r9, [%rd8]; shl.b32 %r9, %r9, 16; mov.b32 %f12, %r9;
    mul.rn.f32 %f12, %f12, 0f3FB8AA3B; ex2.approx.f32 %f12, %f12; neg.f32 %f12, %f12;
    add.u64 %rd8, %rd4, %rd7; ld.global.nc.u16 %r9, [%rd8]; shl.b32 %r9, %r9, 16; mov.b32 %f13, %r9;

    setp.eq.u32 %p1, %r6, 0;
    setp.eq.u32 %p2, %r5, 0;
    setp.ne.u64 %p6, %rd22, 0;

    cvt.u64.u32 %rd20, %r13; shl.b64 %rd20, %rd20, 2; add.u64 %rd20, %rd18, %rd20;
    ld.global.u32 %r19, [%rd20];
    cvt.u64.u32 %rd20, %r19;
    mul.lo.u64 %rd20, %rd20, %rd19;
    add.u64 %rd21, %rd5, %rd20;

    // Tile byte offset within one slot's BF16 GDN state (%rd25)
    shl.b32 %r9, %r1, 14;
    shl.b32 %r10, %r8, 7;
    add.u32 %r9, %r9, %r10;
    add.u32 %r9, %r9, %r7;
    cvt.u64.u32 %rd25, %r9; shl.b64 %rd25, %rd25, 1;
    add.u64 %rd9, %rd21, %rd25;

    // Precompute snapshot ring base for (s=0, bi) and step stride (%rd23 = max_b * slot_stride_bytes)
    cvt.u64.u32 %rd23, %r31; mul.lo.u64 %rd23, %rd23, %rd19;
    cvt.u64.u32 %rd24, %r13; mul.lo.u64 %rd24, %rd24, %rd19;
    add.u64 %rd24, %rd24, %rd25;
    add.u64 %rd24, %rd22, %rd24;

    // Load 64 BF16 state elements ONCE into %fa0..%fa31, %fb0..%fb31
    ld.global.b32 %pk0, [%rd9 +    0]; shl.b32 %pk1, %pk0, 16; mov.b32 %fa0,  %pk1; and.b32 %pk1, %pk0, 0xFFFF0000; mov.b32 %fb0,  %pk1;
    ld.global.b32 %pk0, [%rd9 +  256]; shl.b32 %pk1, %pk0, 16; mov.b32 %fa1,  %pk1; and.b32 %pk1, %pk0, 0xFFFF0000; mov.b32 %fb1,  %pk1;
    ld.global.b32 %pk0, [%rd9 +  512]; shl.b32 %pk1, %pk0, 16; mov.b32 %fa2,  %pk1; and.b32 %pk1, %pk0, 0xFFFF0000; mov.b32 %fb2,  %pk1;
    ld.global.b32 %pk0, [%rd9 +  768]; shl.b32 %pk1, %pk0, 16; mov.b32 %fa3,  %pk1; and.b32 %pk1, %pk0, 0xFFFF0000; mov.b32 %fb3,  %pk1;
    ld.global.b32 %pk0, [%rd9 + 1024]; shl.b32 %pk1, %pk0, 16; mov.b32 %fa4,  %pk1; and.b32 %pk1, %pk0, 0xFFFF0000; mov.b32 %fb4,  %pk1;
    ld.global.b32 %pk0, [%rd9 + 1280]; shl.b32 %pk1, %pk0, 16; mov.b32 %fa5,  %pk1; and.b32 %pk1, %pk0, 0xFFFF0000; mov.b32 %fb5,  %pk1;
    ld.global.b32 %pk0, [%rd9 + 1536]; shl.b32 %pk1, %pk0, 16; mov.b32 %fa6,  %pk1; and.b32 %pk1, %pk0, 0xFFFF0000; mov.b32 %fb6,  %pk1;
    ld.global.b32 %pk0, [%rd9 + 1792]; shl.b32 %pk1, %pk0, 16; mov.b32 %fa7,  %pk1; and.b32 %pk1, %pk0, 0xFFFF0000; mov.b32 %fb7,  %pk1;
    ld.global.b32 %pk0, [%rd9 + 2048]; shl.b32 %pk1, %pk0, 16; mov.b32 %fa8,  %pk1; and.b32 %pk1, %pk0, 0xFFFF0000; mov.b32 %fb8,  %pk1;
    ld.global.b32 %pk0, [%rd9 + 2304]; shl.b32 %pk1, %pk0, 16; mov.b32 %fa9,  %pk1; and.b32 %pk1, %pk0, 0xFFFF0000; mov.b32 %fb9,  %pk1;
    ld.global.b32 %pk0, [%rd9 + 2560]; shl.b32 %pk1, %pk0, 16; mov.b32 %fa10, %pk1; and.b32 %pk1, %pk0, 0xFFFF0000; mov.b32 %fb10, %pk1;
    ld.global.b32 %pk0, [%rd9 + 2816]; shl.b32 %pk1, %pk0, 16; mov.b32 %fa11, %pk1; and.b32 %pk1, %pk0, 0xFFFF0000; mov.b32 %fb11, %pk1;
    ld.global.b32 %pk0, [%rd9 + 3072]; shl.b32 %pk1, %pk0, 16; mov.b32 %fa12, %pk1; and.b32 %pk1, %pk0, 0xFFFF0000; mov.b32 %fb12, %pk1;
    ld.global.b32 %pk0, [%rd9 + 3328]; shl.b32 %pk1, %pk0, 16; mov.b32 %fa13, %pk1; and.b32 %pk1, %pk0, 0xFFFF0000; mov.b32 %fb13, %pk1;
    ld.global.b32 %pk0, [%rd9 + 3584]; shl.b32 %pk1, %pk0, 16; mov.b32 %fa14, %pk1; and.b32 %pk1, %pk0, 0xFFFF0000; mov.b32 %fb14, %pk1;
    ld.global.b32 %pk0, [%rd9 + 3840]; shl.b32 %pk1, %pk0, 16; mov.b32 %fa15, %pk1; and.b32 %pk1, %pk0, 0xFFFF0000; mov.b32 %fb15, %pk1;
    ld.global.b32 %pk0, [%rd9 + 4096]; shl.b32 %pk1, %pk0, 16; mov.b32 %fa16, %pk1; and.b32 %pk1, %pk0, 0xFFFF0000; mov.b32 %fb16, %pk1;
    ld.global.b32 %pk0, [%rd9 + 4352]; shl.b32 %pk1, %pk0, 16; mov.b32 %fa17, %pk1; and.b32 %pk1, %pk0, 0xFFFF0000; mov.b32 %fb17, %pk1;
    ld.global.b32 %pk0, [%rd9 + 4608]; shl.b32 %pk1, %pk0, 16; mov.b32 %fa18, %pk1; and.b32 %pk1, %pk0, 0xFFFF0000; mov.b32 %fb18, %pk1;
    ld.global.b32 %pk0, [%rd9 + 4864]; shl.b32 %pk1, %pk0, 16; mov.b32 %fa19, %pk1; and.b32 %pk1, %pk0, 0xFFFF0000; mov.b32 %fb19, %pk1;
    ld.global.b32 %pk0, [%rd9 + 5120]; shl.b32 %pk1, %pk0, 16; mov.b32 %fa20, %pk1; and.b32 %pk1, %pk0, 0xFFFF0000; mov.b32 %fb20, %pk1;
    ld.global.b32 %pk0, [%rd9 + 5376]; shl.b32 %pk1, %pk0, 16; mov.b32 %fa21, %pk1; and.b32 %pk1, %pk0, 0xFFFF0000; mov.b32 %fb21, %pk1;
    ld.global.b32 %pk0, [%rd9 + 5632]; shl.b32 %pk1, %pk0, 16; mov.b32 %fa22, %pk1; and.b32 %pk1, %pk0, 0xFFFF0000; mov.b32 %fb22, %pk1;
    ld.global.b32 %pk0, [%rd9 + 5888]; shl.b32 %pk1, %pk0, 16; mov.b32 %fa23, %pk1; and.b32 %pk1, %pk0, 0xFFFF0000; mov.b32 %fb23, %pk1;
    ld.global.b32 %pk0, [%rd9 + 6144]; shl.b32 %pk1, %pk0, 16; mov.b32 %fa24, %pk1; and.b32 %pk1, %pk0, 0xFFFF0000; mov.b32 %fb24, %pk1;
    ld.global.b32 %pk0, [%rd9 + 6400]; shl.b32 %pk1, %pk0, 16; mov.b32 %fa25, %pk1; and.b32 %pk1, %pk0, 0xFFFF0000; mov.b32 %fb25, %pk1;
    ld.global.b32 %pk0, [%rd9 + 6656]; shl.b32 %pk1, %pk0, 16; mov.b32 %fa26, %pk1; and.b32 %pk1, %pk0, 0xFFFF0000; mov.b32 %fb26, %pk1;
    ld.global.b32 %pk0, [%rd9 + 6912]; shl.b32 %pk1, %pk0, 16; mov.b32 %fa27, %pk1; and.b32 %pk1, %pk0, 0xFFFF0000; mov.b32 %fb27, %pk1;
    ld.global.b32 %pk0, [%rd9 + 7168]; shl.b32 %pk1, %pk0, 16; mov.b32 %fa28, %pk1; and.b32 %pk1, %pk0, 0xFFFF0000; mov.b32 %fb28, %pk1;
    ld.global.b32 %pk0, [%rd9 + 7424]; shl.b32 %pk1, %pk0, 16; mov.b32 %fa29, %pk1; and.b32 %pk1, %pk0, 0xFFFF0000; mov.b32 %fb29, %pk1;
    ld.global.b32 %pk0, [%rd9 + 7680]; shl.b32 %pk1, %pk0, 16; mov.b32 %fa30, %pk1; and.b32 %pk1, %pk0, 0xFFFF0000; mov.b32 %fb30, %pk1;
    ld.global.b32 %pk0, [%rd9 + 7936]; shl.b32 %pk1, %pk0, 16; mov.b32 %fa31, %pk1; and.b32 %pk1, %pk0, 0xFFFF0000; mov.b32 %fb31, %pk1;

    mov.u32 %r33, 0;
L_GBVK_LOOP:
    mad.lo.u32 %r34, %r33, %r30, %r13;
    mul.lo.u32 %r14, %r34, %r24;
    shl.b32 %r15, %r3, 7; add.u32 %r15, %r14, %r15; add.u32 %r15, %r15, %r4;
    cvt.u64.u32 %rd10, %r15; shl.b64 %rd10, %rd10, 2; add.u64 %rd10, %rd0, %rd10;
    ld.global.f32 %f0, [%rd10];
    cvt.u64.u32 %rd11, %r22; shl.b64 %rd11, %rd11, 2; add.u64 %rd11, %rd10, %rd11;
    ld.global.f32 %f1, [%rd11];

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

    setp.lt.u32 %p4, %r4, 64;
    @!%p4 bra L_GBVK_META;
    shl.b32 %r25, %r22, 1; add.u32 %r16, %r14, %r25;
    shl.b32 %r17, %r1, 7; add.u32 %r16, %r16, %r17;
    shl.b32 %r29, %r2, 6; add.u32 %r16, %r16, %r29;
    add.u32 %r16, %r16, %r4;
    cvt.u64.u32 %rd13, %r16; shl.b64 %rd13, %rd13, 2; add.u64 %rd13, %rd0, %rd13;
    ld.global.f32 %f6, [%rd13];
    mov.u64 %rd14, s_v; cvt.u64.u32 %rd15, %r4; shl.b64 %rd15, %rd15, 2; add.u64 %rd14, %rd14, %rd15;
    st.shared.f32 [%rd14], %f6;

L_GBVK_META:
    setp.ne.u32 %p3, %r4, 0;
    @%p3 bra L_GBVK_SYNC1;
    mul.lo.u32 %r18, %r34, %r21; add.u32 %r18, %r18, %r1;
    cvt.u64.u32 %rd13, %r18; shl.b64 %rd13, %rd13, 2;
    add.u64 %rd14, %rd1, %rd13; ld.global.f32 %f6, [%rd14];
    add.u64 %rd14, %rd2, %rd13; ld.global.f32 %f7, [%rd14];
    mul.rn.f32 %f8, %f7, 0fBFB8AA3B; ex2.approx.f32 %f8, %f8; add.rn.f32 %f8, %f8, 1.0; rcp.approx.f32 %f8, %f8;
    add.rn.f32 %f9, %f6, %f13;
    setp.gt.f32 %p4, %f9, 20.0;
    @%p4 bra L_GBVK_SP_DONE;
    mul.rn.f32 %f10, %f9, 0f3FB8AA3B; ex2.approx.f32 %f10, %f10; add.rn.f32 %f10, %f10, 1.0;
    lg2.approx.f32 %f10, %f10; mul.rn.f32 %f9, %f10, 0f3F317218;
L_GBVK_SP_DONE:
    mul.rn.f32 %f9, %f12, %f9; mul.rn.f32 %f9, %f9, 0f3FB8AA3B; ex2.approx.f32 %f9, %f9;
    st.shared.f32 [s_meta],     %f9;
    st.shared.f32 [s_meta + 4], %f8;

L_GBVK_SYNC1:
    bar.sync 0;

    ld.shared.f32 %f2, [s_wsum]; ld.shared.f32 %f3, [s_wsum+4]; ld.shared.f32 %f4, [s_wsum+8]; ld.shared.f32 %f5, [s_wsum+12];
    add.rn.f32 %f2, %f2, %f3; add.rn.f32 %f4, %f4, %f5; add.rn.f32 %f2, %f2, %f4;
    add.rn.f32 %f2, %f2, 0f358637BD; rsqrt.approx.f32 %f2, %f2;
    mul.rn.f32 %f2, %f2, 0f3DB504F3; mul.rn.f32 %f0, %f0, %f2;
    mov.u64 %rd11, s_q; cvt.u64.u32 %rd12, %r4; shl.b64 %rd12, %rd12, 2; add.u64 %rd11, %rd11, %rd12;
    st.shared.f32 [%rd11], %f0;

    ld.shared.f32 %f2, [s_wsum+16]; ld.shared.f32 %f3, [s_wsum+20]; ld.shared.f32 %f4, [s_wsum+24]; ld.shared.f32 %f5, [s_wsum+28];
    add.rn.f32 %f2, %f2, %f3; add.rn.f32 %f4, %f4, %f5; add.rn.f32 %f2, %f2, %f4;
    add.rn.f32 %f2, %f2, 0f358637BD; rsqrt.approx.f32 %f2, %f2;
    mul.rn.f32 %f1, %f1, %f2;
    mov.u64 %rd11, s_k; add.u64 %rd11, %rd11, %rd12;
    st.shared.f32 [%rd11], %f1;

    ld.shared.f32 %f14, [s_meta];
    ld.shared.f32 %f15, [s_meta + 4];
    bar.sync 0;

    // Pass 1: decay S and compute pred = S^T @ k for both columns j0 (%f0) and j1 (%f16)
    mov.u64 %rd11, s_k; cvt.u64.u32 %rd12, %r8; shl.b64 %rd12, %rd12, 2; add.u64 %rd11, %rd11, %rd12;
    mov.f32 %f0,  0.0;
    mov.f32 %f16, 0.0;
    mul.rn.f32 %fa0,  %fa0,  %f14; mul.rn.f32 %fb0,  %fb0,  %f14; ld.shared.f32 %f1, [%rd11 +   0]; fma.rn.f32 %f0, %fa0,  %f1, %f0; fma.rn.f32 %f16, %fb0,  %f1, %f16;
    mul.rn.f32 %fa1,  %fa1,  %f14; mul.rn.f32 %fb1,  %fb1,  %f14; ld.shared.f32 %f1, [%rd11 +   4]; fma.rn.f32 %f0, %fa1,  %f1, %f0; fma.rn.f32 %f16, %fb1,  %f1, %f16;
    mul.rn.f32 %fa2,  %fa2,  %f14; mul.rn.f32 %fb2,  %fb2,  %f14; ld.shared.f32 %f1, [%rd11 +   8]; fma.rn.f32 %f0, %fa2,  %f1, %f0; fma.rn.f32 %f16, %fb2,  %f1, %f16;
    mul.rn.f32 %fa3,  %fa3,  %f14; mul.rn.f32 %fb3,  %fb3,  %f14; ld.shared.f32 %f1, [%rd11 +  12]; fma.rn.f32 %f0, %fa3,  %f1, %f0; fma.rn.f32 %f16, %fb3,  %f1, %f16;
    mul.rn.f32 %fa4,  %fa4,  %f14; mul.rn.f32 %fb4,  %fb4,  %f14; ld.shared.f32 %f1, [%rd11 +  16]; fma.rn.f32 %f0, %fa4,  %f1, %f0; fma.rn.f32 %f16, %fb4,  %f1, %f16;
    mul.rn.f32 %fa5,  %fa5,  %f14; mul.rn.f32 %fb5,  %fb5,  %f14; ld.shared.f32 %f1, [%rd11 +  20]; fma.rn.f32 %f0, %fa5,  %f1, %f0; fma.rn.f32 %f16, %fb5,  %f1, %f16;
    mul.rn.f32 %fa6,  %fa6,  %f14; mul.rn.f32 %fb6,  %fb6,  %f14; ld.shared.f32 %f1, [%rd11 +  24]; fma.rn.f32 %f0, %fa6,  %f1, %f0; fma.rn.f32 %f16, %fb6,  %f1, %f16;
    mul.rn.f32 %fa7,  %fa7,  %f14; mul.rn.f32 %fb7,  %fb7,  %f14; ld.shared.f32 %f1, [%rd11 +  28]; fma.rn.f32 %f0, %fa7,  %f1, %f0; fma.rn.f32 %f16, %fb7,  %f1, %f16;
    mul.rn.f32 %fa8,  %fa8,  %f14; mul.rn.f32 %fb8,  %fb8,  %f14; ld.shared.f32 %f1, [%rd11 +  32]; fma.rn.f32 %f0, %fa8,  %f1, %f0; fma.rn.f32 %f16, %fb8,  %f1, %f16;
    mul.rn.f32 %fa9,  %fa9,  %f14; mul.rn.f32 %fb9,  %fb9,  %f14; ld.shared.f32 %f1, [%rd11 +  36]; fma.rn.f32 %f0, %fa9,  %f1, %f0; fma.rn.f32 %f16, %fb9,  %f1, %f16;
    mul.rn.f32 %fa10, %fa10, %f14; mul.rn.f32 %fb10, %fb10, %f14; ld.shared.f32 %f1, [%rd11 +  40]; fma.rn.f32 %f0, %fa10, %f1, %f0; fma.rn.f32 %f16, %fb10, %f1, %f16;
    mul.rn.f32 %fa11, %fa11, %f14; mul.rn.f32 %fb11, %fb11, %f14; ld.shared.f32 %f1, [%rd11 +  44]; fma.rn.f32 %f0, %fa11, %f1, %f0; fma.rn.f32 %f16, %fb11, %f1, %f16;
    mul.rn.f32 %fa12, %fa12, %f14; mul.rn.f32 %fb12, %fb12, %f14; ld.shared.f32 %f1, [%rd11 +  48]; fma.rn.f32 %f0, %fa12, %f1, %f0; fma.rn.f32 %f16, %fb12, %f1, %f16;
    mul.rn.f32 %fa13, %fa13, %f14; mul.rn.f32 %fb13, %fb13, %f14; ld.shared.f32 %f1, [%rd11 +  52]; fma.rn.f32 %f0, %fa13, %f1, %f0; fma.rn.f32 %f16, %fb13, %f1, %f16;
    mul.rn.f32 %fa14, %fa14, %f14; mul.rn.f32 %fb14, %fb14, %f14; ld.shared.f32 %f1, [%rd11 +  56]; fma.rn.f32 %f0, %fa14, %f1, %f0; fma.rn.f32 %f16, %fb14, %f1, %f16;
    mul.rn.f32 %fa15, %fa15, %f14; mul.rn.f32 %fb15, %fb15, %f14; ld.shared.f32 %f1, [%rd11 +  60]; fma.rn.f32 %f0, %fa15, %f1, %f0; fma.rn.f32 %f16, %fb15, %f1, %f16;
    mul.rn.f32 %fa16, %fa16, %f14; mul.rn.f32 %fb16, %fb16, %f14; ld.shared.f32 %f1, [%rd11 +  64]; fma.rn.f32 %f0, %fa16, %f1, %f0; fma.rn.f32 %f16, %fb16, %f1, %f16;
    mul.rn.f32 %fa17, %fa17, %f14; mul.rn.f32 %fb17, %fb17, %f14; ld.shared.f32 %f1, [%rd11 +  68]; fma.rn.f32 %f0, %fa17, %f1, %f0; fma.rn.f32 %f16, %fb17, %f1, %f16;
    mul.rn.f32 %fa18, %fa18, %f14; mul.rn.f32 %fb18, %fb18, %f14; ld.shared.f32 %f1, [%rd11 +  72]; fma.rn.f32 %f0, %fa18, %f1, %f0; fma.rn.f32 %f16, %fb18, %f1, %f16;
    mul.rn.f32 %fa19, %fa19, %f14; mul.rn.f32 %fb19, %fb19, %f14; ld.shared.f32 %f1, [%rd11 +  76]; fma.rn.f32 %f0, %fa19, %f1, %f0; fma.rn.f32 %f16, %fb19, %f1, %f16;
    mul.rn.f32 %fa20, %fa20, %f14; mul.rn.f32 %fb20, %fb20, %f14; ld.shared.f32 %f1, [%rd11 +  80]; fma.rn.f32 %f0, %fa20, %f1, %f0; fma.rn.f32 %f16, %fb20, %f1, %f16;
    mul.rn.f32 %fa21, %fa21, %f14; mul.rn.f32 %fb21, %fb21, %f14; ld.shared.f32 %f1, [%rd11 +  84]; fma.rn.f32 %f0, %fa21, %f1, %f0; fma.rn.f32 %f16, %fb21, %f1, %f16;
    mul.rn.f32 %fa22, %fa22, %f14; mul.rn.f32 %fb22, %fb22, %f14; ld.shared.f32 %f1, [%rd11 +  88]; fma.rn.f32 %f0, %fa22, %f1, %f0; fma.rn.f32 %f16, %fb22, %f1, %f16;
    mul.rn.f32 %fa23, %fa23, %f14; mul.rn.f32 %fb23, %fb23, %f14; ld.shared.f32 %f1, [%rd11 +  92]; fma.rn.f32 %f0, %fa23, %f1, %f0; fma.rn.f32 %f16, %fb23, %f1, %f16;
    mul.rn.f32 %fa24, %fa24, %f14; mul.rn.f32 %fb24, %fb24, %f14; ld.shared.f32 %f1, [%rd11 +  96]; fma.rn.f32 %f0, %fa24, %f1, %f0; fma.rn.f32 %f16, %fb24, %f1, %f16;
    mul.rn.f32 %fa25, %fa25, %f14; mul.rn.f32 %fb25, %fb25, %f14; ld.shared.f32 %f1, [%rd11 + 100]; fma.rn.f32 %f0, %fa25, %f1, %f0; fma.rn.f32 %f16, %fb25, %f1, %f16;
    mul.rn.f32 %fa26, %fa26, %f14; mul.rn.f32 %fb26, %fb26, %f14; ld.shared.f32 %f1, [%rd11 + 104]; fma.rn.f32 %f0, %fa26, %f1, %f0; fma.rn.f32 %f16, %fb26, %f1, %f16;
    mul.rn.f32 %fa27, %fa27, %f14; mul.rn.f32 %fb27, %fb27, %f14; ld.shared.f32 %f1, [%rd11 + 108]; fma.rn.f32 %f0, %fa27, %f1, %f0; fma.rn.f32 %f16, %fb27, %f1, %f16;
    mul.rn.f32 %fa28, %fa28, %f14; mul.rn.f32 %fb28, %fb28, %f14; ld.shared.f32 %f1, [%rd11 + 112]; fma.rn.f32 %f0, %fa28, %f1, %f0; fma.rn.f32 %f16, %fb28, %f1, %f16;
    mul.rn.f32 %fa29, %fa29, %f14; mul.rn.f32 %fb29, %fb29, %f14; ld.shared.f32 %f1, [%rd11 + 116]; fma.rn.f32 %f0, %fa29, %f1, %f0; fma.rn.f32 %f16, %fb29, %f1, %f16;
    mul.rn.f32 %fa30, %fa30, %f14; mul.rn.f32 %fb30, %fb30, %f14; ld.shared.f32 %f1, [%rd11 + 120]; fma.rn.f32 %f0, %fa30, %f1, %f0; fma.rn.f32 %f16, %fb30, %f1, %f16;
    mul.rn.f32 %fa31, %fa31, %f14; mul.rn.f32 %fb31, %fb31, %f14; ld.shared.f32 %f1, [%rd11 + 124]; fma.rn.f32 %f0, %fa31, %f1, %f0; fma.rn.f32 %f16, %fb31, %f1, %f16;

    mov.u64 %rd13, s_red; cvt.u64.u32 %rd14, %r4; shl.b64 %rd14, %rd14, 3; add.u64 %rd13, %rd13, %rd14;
    st.shared.v2.f32 [%rd13], {%f0, %f16};
    bar.sync 0;
    mov.u64 %rd13, s_red; cvt.u64.u32 %rd14, %r6; shl.b64 %rd14, %rd14, 3; add.u64 %rd13, %rd13, %rd14;
    ld.shared.v2.f32 {%f2, %f3}, [%rd13 +   0]; ld.shared.v2.f32 {%f4, %f5}, [%rd13 + 256];
    ld.shared.v2.f32 {%f6, %f7}, [%rd13 + 512]; ld.shared.v2.f32 {%f8, %f9}, [%rd13 + 768];
    add.rn.f32 %f2, %f2, %f4; add.rn.f32 %f6, %f6, %f8; add.rn.f32 %f2, %f2, %f6;
    add.rn.f32 %f3, %f3, %f5; add.rn.f32 %f7, %f7, %f9; add.rn.f32 %f3, %f3, %f7;

    mov.u64 %rd14, s_v; cvt.u64.u32 %rd15, %r6; shl.b64 %rd15, %rd15, 3; add.u64 %rd14, %rd14, %rd15;
    ld.shared.v2.f32 {%f6, %f7}, [%rd14];
    sub.rn.f32 %f6, %f6, %f2; mul.rn.f32 %f6, %f6, %f15;
    sub.rn.f32 %f7, %f7, %f3; mul.rn.f32 %f7, %f7, %f15;

    // Pass 2: rank-1 delta update + output dot with Q for both j0 (%f0) and j1 (%f16)
    mov.u64 %rd14, s_q; cvt.u64.u32 %rd15, %r8; shl.b64 %rd15, %rd15, 2; add.u64 %rd14, %rd14, %rd15;
    mov.f32 %f0,  0.0;
    mov.f32 %f16, 0.0;
    ld.shared.f32 %f1, [%rd11 +   0]; ld.shared.f32 %f2, [%rd14 +   0]; fma.rn.f32 %fa0,  %f1, %f6, %fa0;  fma.rn.f32 %f0, %fa0,  %f2, %f0; fma.rn.f32 %fb0,  %f1, %f7, %fb0;  fma.rn.f32 %f16, %fb0,  %f2, %f16;
    ld.shared.f32 %f1, [%rd11 +   4]; ld.shared.f32 %f2, [%rd14 +   4]; fma.rn.f32 %fa1,  %f1, %f6, %fa1;  fma.rn.f32 %f0, %fa1,  %f2, %f0; fma.rn.f32 %fb1,  %f1, %f7, %fb1;  fma.rn.f32 %f16, %fb1,  %f2, %f16;
    ld.shared.f32 %f1, [%rd11 +   8]; ld.shared.f32 %f2, [%rd14 +   8]; fma.rn.f32 %fa2,  %f1, %f6, %fa2;  fma.rn.f32 %f0, %fa2,  %f2, %f0; fma.rn.f32 %fb2,  %f1, %f7, %fb2;  fma.rn.f32 %f16, %fb2,  %f2, %f16;
    ld.shared.f32 %f1, [%rd11 +  12]; ld.shared.f32 %f2, [%rd14 +  12]; fma.rn.f32 %fa3,  %f1, %f6, %fa3;  fma.rn.f32 %f0, %fa3,  %f2, %f0; fma.rn.f32 %fb3,  %f1, %f7, %fb3;  fma.rn.f32 %f16, %fb3,  %f2, %f16;
    ld.shared.f32 %f1, [%rd11 +  16]; ld.shared.f32 %f2, [%rd14 +  16]; fma.rn.f32 %fa4,  %f1, %f6, %fa4;  fma.rn.f32 %f0, %fa4,  %f2, %f0; fma.rn.f32 %fb4,  %f1, %f7, %fb4;  fma.rn.f32 %f16, %fb4,  %f2, %f16;
    ld.shared.f32 %f1, [%rd11 +  20]; ld.shared.f32 %f2, [%rd14 +  20]; fma.rn.f32 %fa5,  %f1, %f6, %fa5;  fma.rn.f32 %f0, %fa5,  %f2, %f0; fma.rn.f32 %fb5,  %f1, %f7, %fb5;  fma.rn.f32 %f16, %fb5,  %f2, %f16;
    ld.shared.f32 %f1, [%rd11 +  24]; ld.shared.f32 %f2, [%rd14 +  24]; fma.rn.f32 %fa6,  %f1, %f6, %fa6;  fma.rn.f32 %f0, %fa6,  %f2, %f0; fma.rn.f32 %fb6,  %f1, %f7, %fb6;  fma.rn.f32 %f16, %fb6,  %f2, %f16;
    ld.shared.f32 %f1, [%rd11 +  28]; ld.shared.f32 %f2, [%rd14 +  28]; fma.rn.f32 %fa7,  %f1, %f6, %fa7;  fma.rn.f32 %f0, %fa7,  %f2, %f0; fma.rn.f32 %fb7,  %f1, %f7, %fb7;  fma.rn.f32 %f16, %fb7,  %f2, %f16;
    ld.shared.f32 %f1, [%rd11 +  32]; ld.shared.f32 %f2, [%rd14 +  32]; fma.rn.f32 %fa8,  %f1, %f6, %fa8;  fma.rn.f32 %f0, %fa8,  %f2, %f0; fma.rn.f32 %fb8,  %f1, %f7, %fb8;  fma.rn.f32 %f16, %fb8,  %f2, %f16;
    ld.shared.f32 %f1, [%rd11 +  36]; ld.shared.f32 %f2, [%rd14 +  36]; fma.rn.f32 %fa9,  %f1, %f6, %fa9;  fma.rn.f32 %f0, %fa9,  %f2, %f0; fma.rn.f32 %fb9,  %f1, %f7, %fb9;  fma.rn.f32 %f16, %fb9,  %f2, %f16;
    ld.shared.f32 %f1, [%rd11 +  40]; ld.shared.f32 %f2, [%rd14 +  40]; fma.rn.f32 %fa10, %f1, %f6, %fa10; fma.rn.f32 %f0, %fa10, %f2, %f0; fma.rn.f32 %fb10, %f1, %f7, %fb10; fma.rn.f32 %f16, %fb10, %f2, %f16;
    ld.shared.f32 %f1, [%rd11 +  44]; ld.shared.f32 %f2, [%rd14 +  44]; fma.rn.f32 %fa11, %f1, %f6, %fa11; fma.rn.f32 %f0, %fa11, %f2, %f0; fma.rn.f32 %fb11, %f1, %f7, %fb11; fma.rn.f32 %f16, %fb11, %f2, %f16;
    ld.shared.f32 %f1, [%rd11 +  48]; ld.shared.f32 %f2, [%rd14 +  48]; fma.rn.f32 %fa12, %f1, %f6, %fa12; fma.rn.f32 %f0, %fa12, %f2, %f0; fma.rn.f32 %fb12, %f1, %f7, %fb12; fma.rn.f32 %f16, %fb12, %f2, %f16;
    ld.shared.f32 %f1, [%rd11 +  52]; ld.shared.f32 %f2, [%rd14 +  52]; fma.rn.f32 %fa13, %f1, %f6, %fa13; fma.rn.f32 %f0, %fa13, %f2, %f0; fma.rn.f32 %fb13, %f1, %f7, %fb13; fma.rn.f32 %f16, %fb13, %f2, %f16;
    ld.shared.f32 %f1, [%rd11 +  56]; ld.shared.f32 %f2, [%rd14 +  56]; fma.rn.f32 %fa14, %f1, %f6, %fa14; fma.rn.f32 %f0, %fa14, %f2, %f0; fma.rn.f32 %fb14, %f1, %f7, %fb14; fma.rn.f32 %f16, %fb14, %f2, %f16;
    ld.shared.f32 %f1, [%rd11 +  60]; ld.shared.f32 %f2, [%rd14 +  60]; fma.rn.f32 %fa15, %f1, %f6, %fa15; fma.rn.f32 %f0, %fa15, %f2, %f0; fma.rn.f32 %fb15, %f1, %f7, %fb15; fma.rn.f32 %f16, %fb15, %f2, %f16;
    ld.shared.f32 %f1, [%rd11 +  64]; ld.shared.f32 %f2, [%rd14 +  64]; fma.rn.f32 %fa16, %f1, %f6, %fa16; fma.rn.f32 %f0, %fa16, %f2, %f0; fma.rn.f32 %fb16, %f1, %f7, %fb16; fma.rn.f32 %f16, %fb16, %f2, %f16;
    ld.shared.f32 %f1, [%rd11 +  68]; ld.shared.f32 %f2, [%rd14 +  68]; fma.rn.f32 %fa17, %f1, %f6, %fa17; fma.rn.f32 %f0, %fa17, %f2, %f0; fma.rn.f32 %fb17, %f1, %f7, %fb17; fma.rn.f32 %f16, %fb17, %f2, %f16;
    ld.shared.f32 %f1, [%rd11 +  72]; ld.shared.f32 %f2, [%rd14 +  72]; fma.rn.f32 %fa18, %f1, %f6, %fa18; fma.rn.f32 %f0, %fa18, %f2, %f0; fma.rn.f32 %fb18, %f1, %f7, %fb18; fma.rn.f32 %f16, %fb18, %f2, %f16;
    ld.shared.f32 %f1, [%rd11 +  76]; ld.shared.f32 %f2, [%rd14 +  76]; fma.rn.f32 %fa19, %f1, %f6, %fa19; fma.rn.f32 %f0, %fa19, %f2, %f0; fma.rn.f32 %fb19, %f1, %f7, %fb19; fma.rn.f32 %f16, %fb19, %f2, %f16;
    ld.shared.f32 %f1, [%rd11 +  80]; ld.shared.f32 %f2, [%rd14 +  80]; fma.rn.f32 %fa20, %f1, %f6, %fa20; fma.rn.f32 %f0, %fa20, %f2, %f0; fma.rn.f32 %fb20, %f1, %f7, %fb20; fma.rn.f32 %f16, %fb20, %f2, %f16;
    ld.shared.f32 %f1, [%rd11 +  84]; ld.shared.f32 %f2, [%rd14 +  84]; fma.rn.f32 %fa21, %f1, %f6, %fa21; fma.rn.f32 %f0, %fa21, %f2, %f0; fma.rn.f32 %fb21, %f1, %f7, %fb21; fma.rn.f32 %f16, %fb21, %f2, %f16;
    ld.shared.f32 %f1, [%rd11 +  88]; ld.shared.f32 %f2, [%rd14 +  88]; fma.rn.f32 %fa22, %f1, %f6, %fa22; fma.rn.f32 %f0, %fa22, %f2, %f0; fma.rn.f32 %fb22, %f1, %f7, %fb22; fma.rn.f32 %f16, %fb22, %f2, %f16;
    ld.shared.f32 %f1, [%rd11 +  92]; ld.shared.f32 %f2, [%rd14 +  92]; fma.rn.f32 %fa23, %f1, %f6, %fa23; fma.rn.f32 %f0, %fa23, %f2, %f0; fma.rn.f32 %fb23, %f1, %f7, %fb23; fma.rn.f32 %f16, %fb23, %f2, %f16;
    ld.shared.f32 %f1, [%rd11 +  96]; ld.shared.f32 %f2, [%rd14 +  96]; fma.rn.f32 %fa24, %f1, %f6, %fa24; fma.rn.f32 %f0, %fa24, %f2, %f0; fma.rn.f32 %fb24, %f1, %f7, %fb24; fma.rn.f32 %f16, %fb24, %f2, %f16;
    ld.shared.f32 %f1, [%rd11 + 100]; ld.shared.f32 %f2, [%rd14 + 100]; fma.rn.f32 %fa25, %f1, %f6, %fa25; fma.rn.f32 %f0, %fa25, %f2, %f0; fma.rn.f32 %fb25, %f1, %f7, %fb25; fma.rn.f32 %f16, %fb25, %f2, %f16;
    ld.shared.f32 %f1, [%rd11 + 104]; ld.shared.f32 %f2, [%rd14 + 104]; fma.rn.f32 %fa26, %f1, %f6, %fa26; fma.rn.f32 %f0, %fa26, %f2, %f0; fma.rn.f32 %fb26, %f1, %f7, %fb26; fma.rn.f32 %f16, %fb26, %f2, %f16;
    ld.shared.f32 %f1, [%rd11 + 108]; ld.shared.f32 %f2, [%rd14 + 108]; fma.rn.f32 %fa27, %f1, %f6, %fa27; fma.rn.f32 %f0, %fa27, %f2, %f0; fma.rn.f32 %fb27, %f1, %f7, %fb27; fma.rn.f32 %f16, %fb27, %f2, %f16;
    ld.shared.f32 %f1, [%rd11 + 112]; ld.shared.f32 %f2, [%rd14 + 112]; fma.rn.f32 %fa28, %f1, %f6, %fa28; fma.rn.f32 %f0, %fa28, %f2, %f0; fma.rn.f32 %fb28, %f1, %f7, %fb28; fma.rn.f32 %f16, %fb28, %f2, %f16;
    ld.shared.f32 %f1, [%rd11 + 116]; ld.shared.f32 %f2, [%rd14 + 116]; fma.rn.f32 %fa29, %f1, %f6, %fa29; fma.rn.f32 %f0, %fa29, %f2, %f0; fma.rn.f32 %fb29, %f1, %f7, %fb29; fma.rn.f32 %f16, %fb29, %f2, %f16;
    ld.shared.f32 %f1, [%rd11 + 120]; ld.shared.f32 %f2, [%rd14 + 120]; fma.rn.f32 %fa30, %f1, %f6, %fa30; fma.rn.f32 %f0, %fa30, %f2, %f0; fma.rn.f32 %fb30, %f1, %f7, %fb30; fma.rn.f32 %f16, %fb30, %f2, %f16;
    ld.shared.f32 %f1, [%rd11 + 124]; ld.shared.f32 %f2, [%rd14 + 124]; fma.rn.f32 %fa31, %f1, %f6, %fa31; fma.rn.f32 %f0, %fa31, %f2, %f0; fma.rn.f32 %fb31, %f1, %f7, %fb31; fma.rn.f32 %f16, %fb31, %f2, %f16;

    mov.u64 %rd13, s_red2; cvt.u64.u32 %rd14, %r4; shl.b64 %rd14, %rd14, 3; add.u64 %rd13, %rd13, %rd14;
    st.shared.v2.f32 [%rd13], {%f0, %f16};
    bar.sync 0;

    @!%p2 bra L_GBVK_SNAP;
    mov.u64 %rd13, s_red2; cvt.u64.u32 %rd14, %r6; shl.b64 %rd14, %rd14, 3; add.u64 %rd13, %rd13, %rd14;
    ld.shared.v2.f32 {%f2, %f3}, [%rd13 +   0]; ld.shared.v2.f32 {%f4, %f5}, [%rd13 + 256];
    ld.shared.v2.f32 {%f6, %f7}, [%rd13 + 512]; ld.shared.v2.f32 {%f8, %f9}, [%rd13 + 768];
    add.rn.f32 %f2, %f2, %f4; add.rn.f32 %f6, %f6, %f8; add.rn.f32 %f2, %f2, %f6;
    add.rn.f32 %f3, %f3, %f5; add.rn.f32 %f7, %f7, %f9; add.rn.f32 %f3, %f3, %f7;
    mul.lo.u32 %r16, %r34, %r23;
    shl.b32 %r17, %r1, 7; add.u32 %r16, %r16, %r17; add.u32 %r16, %r16, %r7;
    cvt.u64.u32 %rd15, %r16; shl.b64 %rd15, %rd15, 2; add.u64 %rd15, %rd6, %rd15;
    st.global.v2.f32 [%rd15], {%f2, %f3};

L_GBVK_SNAP:
    setp.lt.u32 %p7, %r33, %r32;
    @!%p7 bra L_GBVK_FINAL;

    // Exact BF16 round-trip in registers (0-ULP vs HBM reload) + optional step-ring snapshot store
    setp.eq.u32 %p8, %r33, 0;
    and.pred %p8, %p8, %p6;
    cvt.u64.u32 %rd26, %r33;
    mad.lo.u64 %rd27, %rd26, %rd23, %rd24;
    cvt.rn.bf16x2.f32 %pk0, %fb0,  %fa0;  @%p8 st.global.b32 [%rd27 +    0], %pk0; shl.b32 %pk1, %pk0, 16; mov.b32 %fa0,  %pk1; and.b32 %pk1, %pk0, 0xFFFF0000; mov.b32 %fb0,  %pk1;
    cvt.rn.bf16x2.f32 %pk0, %fb1,  %fa1;  @%p8 st.global.b32 [%rd27 +  256], %pk0; shl.b32 %pk1, %pk0, 16; mov.b32 %fa1,  %pk1; and.b32 %pk1, %pk0, 0xFFFF0000; mov.b32 %fb1,  %pk1;
    cvt.rn.bf16x2.f32 %pk0, %fb2,  %fa2;  @%p8 st.global.b32 [%rd27 +  512], %pk0; shl.b32 %pk1, %pk0, 16; mov.b32 %fa2,  %pk1; and.b32 %pk1, %pk0, 0xFFFF0000; mov.b32 %fb2,  %pk1;
    cvt.rn.bf16x2.f32 %pk0, %fb3,  %fa3;  @%p8 st.global.b32 [%rd27 +  768], %pk0; shl.b32 %pk1, %pk0, 16; mov.b32 %fa3,  %pk1; and.b32 %pk1, %pk0, 0xFFFF0000; mov.b32 %fb3,  %pk1;
    cvt.rn.bf16x2.f32 %pk0, %fb4,  %fa4;  @%p8 st.global.b32 [%rd27 + 1024], %pk0; shl.b32 %pk1, %pk0, 16; mov.b32 %fa4,  %pk1; and.b32 %pk1, %pk0, 0xFFFF0000; mov.b32 %fb4,  %pk1;
    cvt.rn.bf16x2.f32 %pk0, %fb5,  %fa5;  @%p8 st.global.b32 [%rd27 + 1280], %pk0; shl.b32 %pk1, %pk0, 16; mov.b32 %fa5,  %pk1; and.b32 %pk1, %pk0, 0xFFFF0000; mov.b32 %fb5,  %pk1;
    cvt.rn.bf16x2.f32 %pk0, %fb6,  %fa6;  @%p8 st.global.b32 [%rd27 + 1536], %pk0; shl.b32 %pk1, %pk0, 16; mov.b32 %fa6,  %pk1; and.b32 %pk1, %pk0, 0xFFFF0000; mov.b32 %fb6,  %pk1;
    cvt.rn.bf16x2.f32 %pk0, %fb7,  %fa7;  @%p8 st.global.b32 [%rd27 + 1792], %pk0; shl.b32 %pk1, %pk0, 16; mov.b32 %fa7,  %pk1; and.b32 %pk1, %pk0, 0xFFFF0000; mov.b32 %fb7,  %pk1;
    cvt.rn.bf16x2.f32 %pk0, %fb8,  %fa8;  @%p8 st.global.b32 [%rd27 + 2048], %pk0; shl.b32 %pk1, %pk0, 16; mov.b32 %fa8,  %pk1; and.b32 %pk1, %pk0, 0xFFFF0000; mov.b32 %fb8,  %pk1;
    cvt.rn.bf16x2.f32 %pk0, %fb9,  %fa9;  @%p8 st.global.b32 [%rd27 + 2304], %pk0; shl.b32 %pk1, %pk0, 16; mov.b32 %fa9,  %pk1; and.b32 %pk1, %pk0, 0xFFFF0000; mov.b32 %fb9,  %pk1;
    cvt.rn.bf16x2.f32 %pk0, %fb10, %fa10; @%p8 st.global.b32 [%rd27 + 2560], %pk0; shl.b32 %pk1, %pk0, 16; mov.b32 %fa10, %pk1; and.b32 %pk1, %pk0, 0xFFFF0000; mov.b32 %fb10, %pk1;
    cvt.rn.bf16x2.f32 %pk0, %fb11, %fa11; @%p8 st.global.b32 [%rd27 + 2816], %pk0; shl.b32 %pk1, %pk0, 16; mov.b32 %fa11, %pk1; and.b32 %pk1, %pk0, 0xFFFF0000; mov.b32 %fb11, %pk1;
    cvt.rn.bf16x2.f32 %pk0, %fb12, %fa12; @%p8 st.global.b32 [%rd27 + 3072], %pk0; shl.b32 %pk1, %pk0, 16; mov.b32 %fa12, %pk1; and.b32 %pk1, %pk0, 0xFFFF0000; mov.b32 %fb12, %pk1;
    cvt.rn.bf16x2.f32 %pk0, %fb13, %fa13; @%p8 st.global.b32 [%rd27 + 3328], %pk0; shl.b32 %pk1, %pk0, 16; mov.b32 %fa13, %pk1; and.b32 %pk1, %pk0, 0xFFFF0000; mov.b32 %fb13, %pk1;
    cvt.rn.bf16x2.f32 %pk0, %fb14, %fa14; @%p8 st.global.b32 [%rd27 + 3584], %pk0; shl.b32 %pk1, %pk0, 16; mov.b32 %fa14, %pk1; and.b32 %pk1, %pk0, 0xFFFF0000; mov.b32 %fb14, %pk1;
    cvt.rn.bf16x2.f32 %pk0, %fb15, %fa15; @%p8 st.global.b32 [%rd27 + 3840], %pk0; shl.b32 %pk1, %pk0, 16; mov.b32 %fa15, %pk1; and.b32 %pk1, %pk0, 0xFFFF0000; mov.b32 %fb15, %pk1;
    cvt.rn.bf16x2.f32 %pk0, %fb16, %fa16; @%p8 st.global.b32 [%rd27 + 4096], %pk0; shl.b32 %pk1, %pk0, 16; mov.b32 %fa16, %pk1; and.b32 %pk1, %pk0, 0xFFFF0000; mov.b32 %fb16, %pk1;
    cvt.rn.bf16x2.f32 %pk0, %fb17, %fa17; @%p8 st.global.b32 [%rd27 + 4352], %pk0; shl.b32 %pk1, %pk0, 16; mov.b32 %fa17, %pk1; and.b32 %pk1, %pk0, 0xFFFF0000; mov.b32 %fb17, %pk1;
    cvt.rn.bf16x2.f32 %pk0, %fb18, %fa18; @%p8 st.global.b32 [%rd27 + 4608], %pk0; shl.b32 %pk1, %pk0, 16; mov.b32 %fa18, %pk1; and.b32 %pk1, %pk0, 0xFFFF0000; mov.b32 %fb18, %pk1;
    cvt.rn.bf16x2.f32 %pk0, %fb19, %fa19; @%p8 st.global.b32 [%rd27 + 4864], %pk0; shl.b32 %pk1, %pk0, 16; mov.b32 %fa19, %pk1; and.b32 %pk1, %pk0, 0xFFFF0000; mov.b32 %fb19, %pk1;
    cvt.rn.bf16x2.f32 %pk0, %fb20, %fa20; @%p8 st.global.b32 [%rd27 + 5120], %pk0; shl.b32 %pk1, %pk0, 16; mov.b32 %fa20, %pk1; and.b32 %pk1, %pk0, 0xFFFF0000; mov.b32 %fb20, %pk1;
    cvt.rn.bf16x2.f32 %pk0, %fb21, %fa21; @%p8 st.global.b32 [%rd27 + 5376], %pk0; shl.b32 %pk1, %pk0, 16; mov.b32 %fa21, %pk1; and.b32 %pk1, %pk0, 0xFFFF0000; mov.b32 %fb21, %pk1;
    cvt.rn.bf16x2.f32 %pk0, %fb22, %fa22; @%p8 st.global.b32 [%rd27 + 5632], %pk0; shl.b32 %pk1, %pk0, 16; mov.b32 %fa22, %pk1; and.b32 %pk1, %pk0, 0xFFFF0000; mov.b32 %fb22, %pk1;
    cvt.rn.bf16x2.f32 %pk0, %fb23, %fa23; @%p8 st.global.b32 [%rd27 + 5888], %pk0; shl.b32 %pk1, %pk0, 16; mov.b32 %fa23, %pk1; and.b32 %pk1, %pk0, 0xFFFF0000; mov.b32 %fb23, %pk1;
    cvt.rn.bf16x2.f32 %pk0, %fb24, %fa24; @%p8 st.global.b32 [%rd27 + 6144], %pk0; shl.b32 %pk1, %pk0, 16; mov.b32 %fa24, %pk1; and.b32 %pk1, %pk0, 0xFFFF0000; mov.b32 %fb24, %pk1;
    cvt.rn.bf16x2.f32 %pk0, %fb25, %fa25; @%p8 st.global.b32 [%rd27 + 6400], %pk0; shl.b32 %pk1, %pk0, 16; mov.b32 %fa25, %pk1; and.b32 %pk1, %pk0, 0xFFFF0000; mov.b32 %fb25, %pk1;
    cvt.rn.bf16x2.f32 %pk0, %fb26, %fa26; @%p8 st.global.b32 [%rd27 + 6656], %pk0; shl.b32 %pk1, %pk0, 16; mov.b32 %fa26, %pk1; and.b32 %pk1, %pk0, 0xFFFF0000; mov.b32 %fb26, %pk1;
    cvt.rn.bf16x2.f32 %pk0, %fb27, %fa27; @%p8 st.global.b32 [%rd27 + 6912], %pk0; shl.b32 %pk1, %pk0, 16; mov.b32 %fa27, %pk1; and.b32 %pk1, %pk0, 0xFFFF0000; mov.b32 %fb27, %pk1;
    cvt.rn.bf16x2.f32 %pk0, %fb28, %fa28; @%p8 st.global.b32 [%rd27 + 7168], %pk0; shl.b32 %pk1, %pk0, 16; mov.b32 %fa28, %pk1; and.b32 %pk1, %pk0, 0xFFFF0000; mov.b32 %fb28, %pk1;
    cvt.rn.bf16x2.f32 %pk0, %fb29, %fa29; @%p8 st.global.b32 [%rd27 + 7424], %pk0; shl.b32 %pk1, %pk0, 16; mov.b32 %fa29, %pk1; and.b32 %pk1, %pk0, 0xFFFF0000; mov.b32 %fb29, %pk1;
    cvt.rn.bf16x2.f32 %pk0, %fb30, %fa30; @%p8 st.global.b32 [%rd27 + 7680], %pk0; shl.b32 %pk1, %pk0, 16; mov.b32 %fa30, %pk1; and.b32 %pk1, %pk0, 0xFFFF0000; mov.b32 %fb30, %pk1;
    cvt.rn.bf16x2.f32 %pk0, %fb31, %fa31; @%p8 st.global.b32 [%rd27 + 7936], %pk0; shl.b32 %pk1, %pk0, 16; mov.b32 %fa31, %pk1; and.b32 %pk1, %pk0, 0xFFFF0000; mov.b32 %fb31, %pk1;

    bar.sync 0;
    add.u32 %r33, %r33, 1;
    bra L_GBVK_LOOP;

L_GBVK_FINAL:
    cvt.rn.bf16x2.f32 %pk0, %fb0,  %fa0;  st.global.b32 [%rd9 +    0], %pk0;
    cvt.rn.bf16x2.f32 %pk0, %fb1,  %fa1;  st.global.b32 [%rd9 +  256], %pk0;
    cvt.rn.bf16x2.f32 %pk0, %fb2,  %fa2;  st.global.b32 [%rd9 +  512], %pk0;
    cvt.rn.bf16x2.f32 %pk0, %fb3,  %fa3;  st.global.b32 [%rd9 +  768], %pk0;
    cvt.rn.bf16x2.f32 %pk0, %fb4,  %fa4;  st.global.b32 [%rd9 + 1024], %pk0;
    cvt.rn.bf16x2.f32 %pk0, %fb5,  %fa5;  st.global.b32 [%rd9 + 1280], %pk0;
    cvt.rn.bf16x2.f32 %pk0, %fb6,  %fa6;  st.global.b32 [%rd9 + 1536], %pk0;
    cvt.rn.bf16x2.f32 %pk0, %fb7,  %fa7;  st.global.b32 [%rd9 + 1792], %pk0;
    cvt.rn.bf16x2.f32 %pk0, %fb8,  %fa8;  st.global.b32 [%rd9 + 2048], %pk0;
    cvt.rn.bf16x2.f32 %pk0, %fb9,  %fa9;  st.global.b32 [%rd9 + 2304], %pk0;
    cvt.rn.bf16x2.f32 %pk0, %fb10, %fa10; st.global.b32 [%rd9 + 2560], %pk0;
    cvt.rn.bf16x2.f32 %pk0, %fb11, %fa11; st.global.b32 [%rd9 + 2816], %pk0;
    cvt.rn.bf16x2.f32 %pk0, %fb12, %fa12; st.global.b32 [%rd9 + 3072], %pk0;
    cvt.rn.bf16x2.f32 %pk0, %fb13, %fa13; st.global.b32 [%rd9 + 3328], %pk0;
    cvt.rn.bf16x2.f32 %pk0, %fb14, %fa14; st.global.b32 [%rd9 + 3584], %pk0;
    cvt.rn.bf16x2.f32 %pk0, %fb15, %fa15; st.global.b32 [%rd9 + 3840], %pk0;
    cvt.rn.bf16x2.f32 %pk0, %fb16, %fa16; st.global.b32 [%rd9 + 4096], %pk0;
    cvt.rn.bf16x2.f32 %pk0, %fb17, %fa17; st.global.b32 [%rd9 + 4352], %pk0;
    cvt.rn.bf16x2.f32 %pk0, %fb18, %fa18; st.global.b32 [%rd9 + 4608], %pk0;
    cvt.rn.bf16x2.f32 %pk0, %fb19, %fa19; st.global.b32 [%rd9 + 4864], %pk0;
    cvt.rn.bf16x2.f32 %pk0, %fb20, %fa20; st.global.b32 [%rd9 + 5120], %pk0;
    cvt.rn.bf16x2.f32 %pk0, %fb21, %fa21; st.global.b32 [%rd9 + 5376], %pk0;
    cvt.rn.bf16x2.f32 %pk0, %fb22, %fa22; st.global.b32 [%rd9 + 5632], %pk0;
    cvt.rn.bf16x2.f32 %pk0, %fb23, %fa23; st.global.b32 [%rd9 + 5888], %pk0;
    cvt.rn.bf16x2.f32 %pk0, %fb24, %fa24; st.global.b32 [%rd9 + 6144], %pk0;
    cvt.rn.bf16x2.f32 %pk0, %fb25, %fa25; st.global.b32 [%rd9 + 6400], %pk0;
    cvt.rn.bf16x2.f32 %pk0, %fb26, %fa26; st.global.b32 [%rd9 + 6656], %pk0;
    cvt.rn.bf16x2.f32 %pk0, %fb27, %fa27; st.global.b32 [%rd9 + 6912], %pk0;
    cvt.rn.bf16x2.f32 %pk0, %fb28, %fa28; st.global.b32 [%rd9 + 7168], %pk0;
    cvt.rn.bf16x2.f32 %pk0, %fb29, %fa29; st.global.b32 [%rd9 + 7424], %pk0;
    cvt.rn.bf16x2.f32 %pk0, %fb30, %fa30; st.global.b32 [%rd9 + 7680], %pk0;
    cvt.rn.bf16x2.f32 %pk0, %fb31, %fa31; st.global.b32 [%rd9 + 7936], %pk0;
    ret;
}
"#;

/// Convert `f16x2` register `src` into `bf16x2` register `dst` using scratch `%hs0, %hs1, %ft0, %ft1`.
fn emit_f16x2_to_bf16x2(out: &mut String, dst: &str, src: &str) {
    let _ = writeln!(
        out,
        "    mov.b32 {{%hs0, %hs1}}, {src}; cvt.f32.f16 %ft0, %hs0; cvt.f32.f16 %ft1, %hs1; cvt.rn.bf16x2.f32 {dst}, %ft1, %ft0;"
    );
}

/// Emit deterministic 4-warp binary tree reduction `((w0+w1)+(w2+w3))` on `v2.f32` from
/// `[ptr + 0, 256, 512, 768]` into `d0, d1`.
fn emit_sk4_tree_reduce_v2(out: &mut String, ptr: &str, d0: &str, d1: &str) {
    let _ = writeln!(
        out,
        "    ld.shared.v2.f32 {{{d0}, {d1}}}, [{ptr} +   0];\n\
         \x20   ld.shared.v2.f32 {{%fx0, %fx1}}, [{ptr} + 256];\n\
         \x20   add.rn.f32 {d0}, {d0}, %fx0; add.rn.f32 {d1}, {d1}, %fx1;\n\
         \x20   ld.shared.v2.f32 {{%fx0, %fx1}}, [{ptr} + 512];\n\
         \x20   ld.shared.v2.f32 {{%fx2, %fx3}}, [{ptr} + 768];\n\
         \x20   add.rn.f32 %fx0, %fx0, %fx2; add.rn.f32 %fx1, %fx1, %fx3;\n\
         \x20   add.rn.f32 {d0}, {d0}, %fx0; add.rn.f32 {d1}, {d1}, %fx1;"
    );
}

/// Emit deterministic 32-lane warp butterfly sum into `reg`.
fn emit_warp_reduce_f32(out: &mut String, reg: &str) {
    for d in [16u32, 8, 4, 2, 1] {
        let _ = writeln!(
            out,
            "    shfl.sync.bfly.b32 %ft0, {reg}, {d}, 0x1f, 0xffffffff; add.rn.f32 {reg}, {reg}, %ft0;"
        );
    }
}

/// Emit 8 zero-shuffle BN=8 `m16n8k16.f32.f16.f16.f32` substeps streaming `X` directly from L1/L2 (0-ULP == fast13).
fn emit_zstc_bn8_f16_substeps(out: &mut String, acc: &str) {
    for sub in 0..8usize {
        let w_idx = sub >> 1;
        let is_hi = (sub & 1) != 0;
        let wa = format!("%rw{w_idx}");
        let sca = if sub < 4 { "%sca0" } else { "%sca1" };
        let x_off = sub * 16;
        let _ = writeln!(
            out,
            "    mov.b32 %mb0, 0; mov.b32 %mb1, 0;\n\
             \x20   @%pr0 ld.global.nc.v4.f32 {{%fx0, %fx1, %fx2, %fx3}}, [%rd24 + {x_off}];\n\
             \x20   @%pr0 cvt.rn.f16x2.f32 %mb0, %fx1, %fx0;\n\
             \x20   @%pr0 cvt.rn.f16x2.f32 %mb1, %fx3, %fx2;"
        );
        if is_hi {
            let _ = writeln!(
                out,
                "    shr.u32 %r36, {wa}, 16;\n\
                 \x20   // @SM120_E2M1X4_F16X2 %r36 %ma0 %ma2\n\
                 \x20   mul.rn.f16x2 %ma0, %ma0, {sca}; mul.rn.f16x2 %ma2, %ma2, {sca};\n\
                 \x20   mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {acc}, {{%ma0, %ma1, %ma2, %ma3}}, {{%mb0, %mb1}}, {acc};"
            );
        } else {
            let _ = writeln!(
                out,
                "    // @SM120_E2M1X4_F16X2 {wa} %ma0 %ma2\n\
                 \x20   mul.rn.f16x2 %ma0, %ma0, {sca}; mul.rn.f16x2 %ma2, %ma2, {sca};\n\
                 \x20   mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {acc}, {{%ma0, %ma1, %ma2, %ma3}}, {{%mb0, %mb1}}, {acc};"
            );
        }
    }
}

fn build_body() -> String {
    let mut out = String::with_capacity(96_000);
    out.push_str(PTX_VERIFY_S0_BODY);
    out.push('\n');

    // ========================================================================
    // 5. sm120_q4_router_topk_bucket_par8_f32
    //    8-warp parallel-M fused softmax + top-8 + bucket + active list (M=1..64).
    //    2 barriers per 8 tokens (vs 160 in m64), 0-ULP bit-identical to m64!
    //    Grid: (1, 1, 1), Block: (256, 1, 1).
    // ========================================================================
    out.push_str(
        ".visible .entry sm120_q4_router_topk_bucket_par8_f32(\n\
             .param .u64 p_logits,\n\
             .param .u64 p_eids,\n\
             .param .u64 p_weights,\n\
             .param .u64 p_bucket_pairs,\n\
             .param .u64 p_bucket_wts,\n\
             .param .u64 p_bucket_cnt,\n\
             .param .u32 p_M,\n\
             .param .u32 p_max_m,\n\
             .param .u32 p_norm_topk\n\
         )\n\
         {\n\
             .shared .align 4 .u32 s_tope[64];\n\
             .shared .align 4 .f32 s_topw[64];\n\
             .shared .align 4 .u32 s_act[264];\n\
             .reg .pred %p<10>;\n\
             .reg .u32 %r<32>;\n\
             .reg .u64 %rd<22>;\n\
             .reg .f32 %f<12>, %fv<8>;\n\
             ld.param.u64 %rd0,  [p_logits];\n\
             ld.param.u64 %rd14, [p_eids];\n\
             ld.param.u64 %rd15, [p_weights];\n\
             ld.param.u64 %rd1,  [p_bucket_pairs];\n\
             ld.param.u64 %rd2,  [p_bucket_wts];\n\
             ld.param.u64 %rd3,  [p_bucket_cnt];\n\
             ld.param.u32 %r14,  [p_M];\n\
             ld.param.u32 %r15,  [p_max_m];\n\
             ld.param.u32 %r0,   [p_norm_topk];\n\
             mov.u32 %r2, %tid.x; shr.u32 %r3, %r2, 5; and.b32 %r4, %r2, 31;\n\
             setp.eq.u32 %p0, %r4, 0;\n\
             cvt.u64.u32 %rd5, %r3; shl.b64 %rd5, %rd5, 2;\n\
             mul.wide.u32 %rd10, %r2, %r15; shl.b64 %rd10, %rd10, 2;\n\
             add.u64 %rd11, %rd1, %rd10;\n\
             add.u64 %rd12, %rd2, %rd10;\n\
             mov.u32 %r16, 0;\n\
             mov.u32 %r1, 0;\n\
         L_RP8_CHUNK:\n\
             setp.ge.u32 %p1, %r1, %r14; @%p1 bra L_RP8_FIN;\n\
             sub.u32 %r24, %r14, %r1; min.u32 %r24, %r24, 8;\n\
             setp.ge.u32 %p1, %r3, %r24; @%p1 bra L_RP8_SYNC1;\n\
             add.u32 %r25, %r1, %r3;\n\
             shl.b32 %r5, %r25, 8; add.u32 %r5, %r5, %r4;\n\
             cvt.u64.u32 %rd8, %r5; shl.b64 %rd8, %rd8, 2; add.u64 %rd8, %rd0, %rd8;\n",
    );
    for g in 0..8usize {
        let off = g * 128;
        let _ = writeln!(out, "    ld.global.nc.f32 %fv{g}, [%rd8 + {off}];");
    }
    out.push_str("    mov.f32 %f0, %fv0;\n");
    for g in 1..8usize {
        let _ = writeln!(out, "    max.f32 %f0, %f0, %fv{g};");
    }
    for d in [16u32, 8, 4, 2, 1] {
        let _ = writeln!(
            out,
            "    shfl.sync.bfly.b32 %f2, %f0, {d}, 0x1f, 0xffffffff; max.f32 %f0, %f0, %f2;"
        );
    }
    // Exact 0-ULP group-order softmax sum (matches m64 warp-0..7 sequential sum!)
    for g in 0..8usize {
        let _ = writeln!(
            out,
            "    sub.f32 %fv{g}, %fv{g}, %f0; mul.f32 %fv{g}, %fv{g}, 0f3FB8AA3B; ex2.approx.f32 %fv{g}, %fv{g};\n\
             \x20   mov.f32 %f1, %fv{g};"
        );
        for d in [16u32, 8, 4, 2, 1] {
            let _ = writeln!(
                out,
                "    shfl.sync.bfly.b32 %f2, %f1, {d}, 0x1f, 0xffffffff; add.f32 %f1, %f1, %f2;"
            );
        }
        if g == 0 {
            out.push_str("    mov.f32 %f3, %f1;\n");
        } else {
            out.push_str("    add.f32 %f3, %f3, %f1;\n");
        }
    }
    for g in 0..8usize {
        let _ = writeln!(out, "    div.rn.f32 %fv{g}, %fv{g}, %f3;");
    }
    // Warp-local s_tope / s_topw base: s_tope + w * 32 bytes
    out.push_str(
        "    shl.b32 %r26, %r3, 5; cvt.u64.u32 %rd18, %r26;\n\
             mov.u64 %rd19, s_tope; add.u64 %rd19, %rd19, %rd18;\n\
             mov.u64 %rd20, s_topw; add.u64 %rd20, %rd20, %rd18;\n",
    );
    // 8 unrolled register top-8 passes (ZERO SMEM for s_val, ZERO bar.sync!)
    for k in 0..8usize {
        let ko = k * 4;
        out.push_str("    mov.f32 %f4, %fv0; mov.u32 %r7, %r4;\n");
        for g in 1..8usize {
            let go = g * 32;
            let _ = writeln!(
                out,
                "    add.u32 %r8, %r4, {go}; setp.gt.f32 %p2, %fv{g}, %f4;\n\
                 \x20   selp.f32 %f4, %fv{g}, %f4, %p2; selp.u32 %r7, %r8, %r7, %p2;"
            );
        }
        for d in [16u32, 8, 4, 2, 1] {
            let _ = writeln!(
                out,
                "    shfl.sync.bfly.b32 %f5, %f4, {d}, 0x1f, 0xffffffff; shfl.sync.bfly.b32 %r8, %r7, {d}, 0x1f, 0xffffffff;\n\
                 \x20   setp.gt.f32 %p2, %f5, %f4; setp.eq.f32 %p3, %f5, %f4; setp.lt.u32 %p4, %r8, %r7; and.pred %p3, %p3, %p4; or.pred %p2, %p2, %p3;\n\
                 \x20   selp.f32 %f4, %f5, %f4, %p2; selp.u32 %r7, %r8, %r7, %p2;"
            );
        }
        for g in 0..8usize {
            let go = g * 32;
            let _ = writeln!(
                out,
                "    add.u32 %r8, %r4, {go}; setp.eq.u32 %p2, %r8, %r7; selp.f32 %fv{g}, -1.0, %fv{g}, %p2;"
            );
        }
        let _ = writeln!(
            out,
            "    @%p0 st.shared.u32 [%rd19 + {ko}], %r7; @%p0 st.shared.f32 [%rd20 + {ko}], %f4;"
        );
    }
    // Lane 0 normalizes top-8 weights in exact sequential order & writes optional eids/weights
    out.push_str(
        "    @!%p0 bra L_RP8_SYNC1;\n\
             ld.shared.f32 %fv0, [%rd20 +  0]; ld.shared.f32 %fv1, [%rd20 +  4];\n\
             ld.shared.f32 %fv2, [%rd20 +  8]; ld.shared.f32 %fv3, [%rd20 + 12];\n\
             ld.shared.f32 %fv4, [%rd20 + 16]; ld.shared.f32 %fv5, [%rd20 + 20];\n\
             ld.shared.f32 %fv6, [%rd20 + 24]; ld.shared.f32 %fv7, [%rd20 + 28];\n\
             setp.eq.u32 %p2, %r0, 0; @%p2 bra L_RP8_WRT;\n\
             add.f32 %f7, %fv0, %fv1; add.f32 %f7, %f7, %fv2; add.f32 %f7, %f7, %fv3;\n\
             add.f32 %f7, %f7, %fv4; add.f32 %f7, %f7, %fv5; add.f32 %f7, %f7, %fv6; add.f32 %f7, %f7, %fv7;\n",
    );
    for k in 0..8usize {
        let ko = k * 4;
        let _ = writeln!(
            out,
            "    div.rn.f32 %fv{k}, %fv{k}, %f7; st.shared.f32 [%rd20 + {ko}], %fv{k};"
        );
    }
    out.push_str(
        "L_RP8_WRT:\n\
             setp.eq.u64 %p3, %rd14, 0; @%p3 bra L_RP8_SYNC1;\n\
             shl.b32 %r27, %r25, 3; cvt.u64.u32 %rd8, %r27; shl.b64 %rd8, %rd8, 2;\n\
             add.u64 %rd9, %rd14, %rd8; add.u64 %rd21, %rd15, %rd8;\n",
    );
    for k in 0..8usize {
        let ko = k * 4;
        let _ = writeln!(
            out,
            "    ld.shared.u32 %r12, [%rd19 + {ko}]; st.global.u32 [%rd9 + {ko}], %r12; st.global.f32 [%rd21 + {ko}], %fv{k};"
        );
    }
    out.push_str(
        "L_RP8_SYNC1:\n\
             bar.sync 0;\n\
             shl.b32 %r28, %r24, 3;\n\
             shl.b32 %r29, %r1, 3;\n\
             mov.u32 %r17, 0;\n\
         L_RP8_SC:\n\
             setp.ge.u32 %p1, %r17, %r28; @%p1 bra L_RP8_NEXT;\n\
             cvt.u64.u32 %rd9, %r17; shl.b64 %rd9, %rd9, 2;\n\
             mov.u64 %rd8, s_tope; add.u64 %rd8, %rd8, %rd9; ld.shared.u32 %r18, [%rd8];\n\
             setp.ne.u32 %p2, %r18, %r2; @%p2 bra L_RP8_SCN;\n\
             mov.u64 %rd8, s_topw; add.u64 %rd8, %rd8, %rd9; ld.shared.f32 %f9, [%rd8];\n\
             add.u32 %r19, %r29, %r17;\n\
             st.global.u32 [%rd11], %r19; st.global.f32 [%rd12], %f9;\n\
             add.u64 %rd11, %rd11, 4; add.u64 %rd12, %rd12, 4;\n\
             add.u32 %r16, %r16, 1;\n\
         L_RP8_SCN:\n\
             add.u32 %r17, %r17, 1; bra L_RP8_SC;\n\
         L_RP8_NEXT:\n\
             bar.sync 0; add.u32 %r1, %r1, 8; bra L_RP8_CHUNK;\n\
         L_RP8_FIN:\n\
             cvt.u64.u32 %rd13, %r2; shl.b64 %rd13, %rd13, 2; add.u64 %rd13, %rd3, %rd13;\n\
             st.global.u32 [%rd13], %r16;\n\
             mov.u64 %rd8, s_act; cvt.u64.u32 %rd9, %r2; shl.b64 %rd9, %rd9, 2; add.u64 %rd9, %rd8, %rd9;\n\
             mov.u32 %r20, 0xffffffff; st.shared.u32 [%rd9], %r20;\n\
             setp.gt.u32 %p1, %r16, 0;\n\
             vote.sync.ballot.b32 %r20, %p1, 0xffffffff;\n\
             popc.b32 %r21, %r20;\n\
             mov.u32 %r22, 1; shl.b32 %r22, %r22, %r4; sub.u32 %r22, %r22, 1;\n\
             and.b32 %r22, %r20, %r22; popc.b32 %r22, %r22;\n\
             add.u64 %rd16, %rd8, 1024; add.u64 %rd16, %rd16, %rd5;\n\
             @%p0 st.shared.u32 [%rd16], %r21;\n\
             bar.sync 0;\n\
             mov.u32 %r23, 0; mov.u32 %r17, 0;\n\
         L_RP8_WS:\n\
             setp.ge.u32 %p2, %r17, %r3; @%p2 bra L_RP8_SCAT;\n\
             add.u64 %rd16, %rd8, 1024; cvt.u64.u32 %rd17, %r17; shl.b64 %rd17, %rd17, 2; add.u64 %rd16, %rd16, %rd17;\n\
             ld.shared.u32 %r18, [%rd16]; add.u32 %r23, %r23, %r18;\n\
             add.u32 %r17, %r17, 1; bra L_RP8_WS;\n\
         L_RP8_SCAT:\n\
             add.u32 %r23, %r23, %r22;\n\
             @!%p1 bra L_RP8_WRA;\n\
             cvt.u64.u32 %rd17, %r23; shl.b64 %rd17, %rd17, 2; add.u64 %rd17, %rd8, %rd17;\n\
             st.shared.u32 [%rd17], %r2;\n\
         L_RP8_WRA:\n\
             bar.sync 0;\n\
             ld.shared.u32 %r18, [%rd9];\n\
             st.global.u32 [%rd13 + 1024], %r18;\n\
             ret;\n}\n\n",
    );

    // ========================================================================
    // 6. sm120_nvfp4_hc_down_inj_zstc_bm8_f32
    //    0-bank-conflict BF16 SMEM s_x + m16n8k16.f32.bf16.bf16.f32 Tensor Core
    //    NVFP4 hc.down (+SiLU) & BF16 hc.inject (+2*sig). 0-ULP BI64!
    //    Grid: (N/8 + (n_inj>0?1:0), ceil(M/8), 1), Block: 128, K % 512 == 0, N % 8 == 0.
    // ========================================================================
    out.push_str(
        ".visible .entry sm120_nvfp4_hc_down_inj_zstc_bm8_f32(\n\
             .param .u64 p_x,\n\
             .param .u64 p_w_u8,\n\
             .param .u64 p_s_e4m3,\n\
             .param .f32 p_scale2,\n\
             .param .u64 p_out,\n\
             .param .u64 p_w_inj_bf16,\n\
             .param .u64 p_out_inj,\n\
             .param .u32 p_M,\n\
             .param .u32 p_N,\n\
             .param .u32 p_K,\n\
             .param .f32 p_inv_hc\n\
         )\n\
         {\n\
             .shared .align 16 .b8 s_x[8192];\n\
             .shared .align 16 .b8 s_red[1024];\n\
             .reg .pred %p<12>, %p_inj, %p_ld;\n\
             .reg .b16  %hsa, %hs<2>;\n\
             .reg .b32  %ma<4>, %mb<2>, %sca, %sca0, %sca1;\n\
             .reg .u32  %r<40>, %rw<8>, %rt<3>, %r_swz;\n\
             .reg .u64  %rd<28>, %rd_xld, %rd_sxs0, %rd_sxs1, %rd_sx0;\n\
             .reg .f32  %fa<4>, %fx<4>, %ft<2>, %fsc2, %finv;\n\
             ld.param.u64 %rd0, [p_x];\n\
             ld.param.u64 %rd1, [p_w_u8];\n\
             ld.param.u64 %rd2, [p_s_e4m3];\n\
             ld.param.f32 %fsc2, [p_scale2];\n\
             ld.param.u64 %rd3, [p_out];\n\
             ld.param.u64 %rd4, [p_w_inj_bf16];\n\
             ld.param.u64 %rd5, [p_out_inj];\n\
             ld.param.u32 %r10, [p_M];\n\
             ld.param.u32 %r11, [p_N];\n\
             ld.param.u32 %r12, [p_K];\n\
             ld.param.f32 %finv, [p_inv_hc];\n\
             mov.u32 %r0, %tid.x; shr.u32 %r1, %r0, 5; and.b32 %r2, %r0, 31;\n\
             shr.u32 %r3, %r2, 2; and.b32 %r4, %r2, 3;\n\
             mov.u32 %r6, %ctaid.y; shl.b32 %r6, %r6, 3;\n\
             setp.ge.u32 %p0, %r6, %r10; @%p0 bra L_HCD14_EXIT;\n\
             sub.u32 %r24, %r10, %r6; min.u32 %r24, %r24, 8;\n\
             mov.u32 %r5, %ctaid.x; shl.b32 %r5, %r5, 3;\n\
             setp.ge.u32 %p_inj, %r5, %r11;\n\
             // 0-bank-conflict SMEM s_x setup (8 rows x 512 bf16 = 8192 B)\n\
             shr.u32 %r34, %r0, 4; and.b32 %r35, %r0, 15;\n\
             setp.lt.u32 %p_ld, %r34, %r24;\n\
             add.u32 %r36, %r6, %r34;\n\
             mul.wide.u32 %rd_xld, %r36, %r12; shl.b32 %r36, %r35, 2; cvt.u64.u32 %rd26, %r36;\n\
             add.u64 %rd_xld, %rd_xld, %rd26; shl.b64 %rd_xld, %rd_xld, 2; add.u64 %rd_xld, %rd0, %rd_xld;\n\
             and.b32 %r36, %r34, 3; shl.b32 %r36, %r36, 1; xor.b32 %r36, %r35, %r36;\n\
             shl.b32 %r34, %r34, 10;\n\
             mov.u64 %rd26, s_x;\n\
             shl.b32 %r35, %r36, 3; add.u32 %r35, %r34, %r35; cvt.u64.u32 %rd27, %r35; add.u64 %rd_sxs0, %rd26, %rd27;\n\
             xor.b32 %r36, %r36, 1; shl.b32 %r35, %r36, 3; add.u32 %r35, %r34, %r35; cvt.u64.u32 %rd27, %r35; add.u64 %rd_sxs1, %rd26, %rd27;\n\
             shl.b32 %r34, %r3, 10; shl.b32 %r35, %r1, 8; add.u32 %r34, %r34, %r35;\n\
             shl.b32 %r35, %r4, 6; add.u32 %r34, %r34, %r35;\n\
             cvt.u64.u32 %rd27, %r34; add.u64 %rd_sx0, %rd26, %rd27;\n\
             and.b32 %r35, %r3, 3; shl.b32 %r35, %r35, 1; shr.u32 %r36, %r4, 1; xor.b32 %r_swz, %r35, %r36;\n\
             mov.b32 %ma1, 0; mov.b32 %ma3, 0;\n\
             mov.f32 %fa0, 0.0; mov.f32 %fa1, 0.0; mov.f32 %fa2, 0.0; mov.f32 %fa3, 0.0;\n\
             shr.u32 %r15, %r12, 9;\n\
             @%p_inj bra L_HCD14_INJ_SETUP;\n\
             add.u32 %r7, %r5, %r3; setp.lt.u32 %p9, %r7, %r11;\n\
             shr.u32 %r14, %r12, 1; shl.b32 %r9, %r1, 6; shl.b32 %r16, %r4, 4; add.u32 %r9, %r9, %r16;\n\
             mul.wide.u32 %rd6, %r7, %r14; cvt.u64.u32 %rd8, %r9; add.u64 %rd6, %rd6, %rd8; add.u64 %rd6, %rd1, %rd6;\n\
             shr.u32 %r13, %r12, 4; shl.b32 %r16, %r1, 3; shl.b32 %r17, %r4, 1; add.u32 %r16, %r16, %r17;\n\
             mul.wide.u32 %rd7, %r7, %r13; cvt.u64.u32 %rd8, %r16; add.u64 %rd7, %rd7, %rd8; add.u64 %rd7, %rd2, %rd7;\n\
             mov.u32 %r25, 0;\n\
         L_HCD14_NV_KB:\n\
             setp.ge.u32 %p1, %r25, %r15; @%p1 bra L_HCD14_RED;\n\
             cvt.u64.u32 %rd24, %r25; shl.b64 %rd24, %rd24, 11; add.u64 %rd24, %rd_xld, %rd24;\n",
    );
    // Cooperative load 8 x 512 f32 -> f16x2 into s_x (10-bit mantissa, zero f16->bf16 overhead!)
    for s in 0..8usize {
        let g_off = s * 256;
        let s_off = s * 128;
        let sptr = if (s & 1) == 0 { "%rd_sxs0" } else { "%rd_sxs1" };
        let _ = writeln!(
            out,
            "    mov.b32 %mb0, 0; mov.b32 %mb1, 0;\n\
             \x20   @%p_ld ld.global.nc.v4.f32 {{%fx0, %fx1, %fx2, %fx3}}, [%rd24 + {g_off}];\n\
             \x20   @%p_ld cvt.rn.f16x2.f32 %mb0, %fx1, %fx0;\n\
             \x20   @%p_ld cvt.rn.f16x2.f32 %mb1, %fx3, %fx2;\n\
             \x20   st.shared.v2.b32 [{sptr} + {s_off}], {{%mb0, %mb1}};"
        );
    }
    out.push_str(
        "    bar.sync 0;\n\
             shl.b32 %r28, %r25, 8; cvt.u64.u32 %rd20, %r28; add.u64 %rd20, %rd6, %rd20;\n\
             mov.u32 %rw0, 0; mov.u32 %rw1, 0; mov.u32 %rw2, 0; mov.u32 %rw3, 0;\n\
             @%p9 ld.global.nc.v4.u32 {%rw0, %rw1, %rw2, %rw3}, [%rd20];\n\
             shl.b32 %r28, %r25, 5; cvt.u64.u32 %rd19, %r28; add.u64 %rd19, %rd7, %rd19;\n\
             mov.b16 %hsa, 0;\n\
             @%p9 ld.global.nc.b16 %hsa, [%rd19];\n\
             // @E4M3X2_F16X2 %hsa %sca\n\
             prmt.b32 %sca0, %sca, 0, 0x1010; prmt.b32 %sca1, %sca, 0, 0x3232;\n",
    );
    for sub in 0..8usize {
        let w_idx = sub >> 1;
        let is_hi = (sub & 1) != 0;
        let wa = format!("%rw{w_idx}");
        let sca = if sub < 4 { "%sca0" } else { "%sca1" };
        if is_hi {
            let _ = writeln!(
                out,
                "    shr.u32 %r36, {wa}, 16;\n\
                 \x20   // @SM120_E2M1X4_F16X2 %r36 %ma0 %ma2\n\
                 \x20   mul.rn.f16x2 %ma0, %ma0, {sca}; mul.rn.f16x2 %ma2, %ma2, {sca};"
            );
        } else {
            let _ = writeln!(
                out,
                "    // @SM120_E2M1X4_F16X2 {wa} %ma0 %ma2\n\
                 \x20   mul.rn.f16x2 %ma0, %ma0, {sca}; mul.rn.f16x2 %ma2, %ma2, {sca};"
            );
        }
        let _ = writeln!(
            out,
            "    xor.b32 %r36, %r_swz, {sub}; shl.b32 %r36, %r36, 3; cvt.u64.u32 %rd26, %r36; add.u64 %rd26, %rd_sx0, %rd26;\n\
             \x20   ld.shared.v2.b32 {{%mb0, %mb1}}, [%rd26];\n\
             \x20   mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {{%fa0, %fa1, %fa2, %fa3}}, {{%ma0, %ma1, %ma2, %ma3}}, {{%mb0, %mb1}}, {{%fa0, %fa1, %fa2, %fa3}};"
        );
    }
    out.push_str(
        "    bar.sync 0; add.u32 %r25, %r25, 1; bra L_HCD14_NV_KB;\n\
         L_HCD14_INJ_SETUP:\n\
             setp.lt.u32 %p9, %r3, 4;\n\
             shl.b32 %r9, %r1, 8; shl.b32 %r16, %r4, 6; add.u32 %r9, %r9, %r16;\n\
             mul.wide.u32 %rd6, %r3, %r12; shl.b64 %rd6, %rd6, 1; cvt.u64.u32 %rd8, %r9; add.u64 %rd6, %rd6, %rd8; add.u64 %rd6, %rd4, %rd6;\n\
             mov.u32 %r25, 0;\n\
         L_HCD14_BF_KB:\n\
             setp.ge.u32 %p1, %r25, %r15; @%p1 bra L_HCD14_RED;\n\
             cvt.u64.u32 %rd24, %r25; shl.b64 %rd24, %rd24, 11; add.u64 %rd24, %rd_xld, %rd24;\n",
    );
    for s in 0..8usize {
        let g_off = s * 256;
        let s_off = s * 128;
        let sptr = if (s & 1) == 0 { "%rd_sxs0" } else { "%rd_sxs1" };
        let _ = writeln!(
            out,
            "    mov.b32 %mb0, 0; mov.b32 %mb1, 0;\n\
             \x20   @%p_ld ld.global.nc.v4.f32 {{%fx0, %fx1, %fx2, %fx3}}, [%rd24 + {g_off}];\n\
             \x20   @%p_ld cvt.rn.bf16x2.f32 %mb0, %fx1, %fx0;\n\
             \x20   @%p_ld cvt.rn.bf16x2.f32 %mb1, %fx3, %fx2;\n\
             \x20   st.shared.v2.b32 [{sptr} + {s_off}], {{%mb0, %mb1}};"
        );
    }
    out.push_str(
        "    bar.sync 0;\n\
             shl.b32 %r28, %r25, 10; cvt.u64.u32 %rd20, %r28; add.u64 %rd20, %rd6, %rd20;\n",
    );
    for half in 0..2usize {
        let bo0 = half * 32;
        let bo1 = bo0 + 16;
        let _ = writeln!(
            out,
            "    mov.u32 %rw0, 0; mov.u32 %rw1, 0; mov.u32 %rw2, 0; mov.u32 %rw3, 0;\n\
             \x20   mov.u32 %rw4, 0; mov.u32 %rw5, 0; mov.u32 %rw6, 0; mov.u32 %rw7, 0;\n\
             \x20   @%p9 ld.global.nc.v4.u32 {{%rw0, %rw1, %rw2, %rw3}}, [%rd20 + {bo0}];\n\
             \x20   @%p9 ld.global.nc.v4.u32 {{%rw4, %rw5, %rw6, %rw7}}, [%rd20 + {bo1}];"
        );
        for loc in 0..4usize {
            let sub = half * 4 + loc;
            let r_lo = loc * 2;
            let r_hi = r_lo + 1;
            let _ = writeln!(
                out,
                "    xor.b32 %r36, %r_swz, {sub}; shl.b32 %r36, %r36, 3; cvt.u64.u32 %rd26, %r36; add.u64 %rd26, %rd_sx0, %rd26;\n\
                 \x20   ld.shared.v2.b32 {{%mb0, %mb1}}, [%rd26];\n\
                 \x20   mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {{%fa0, %fa1, %fa2, %fa3}}, {{%rw{r_lo}, %ma1, %rw{r_hi}, %ma3}}, {{%mb0, %mb1}}, {{%fa0, %fa1, %fa2, %fa3}};"
            );
        }
    }
    out.push_str(
        "    bar.sync 0; add.u32 %r25, %r25, 1; bra L_HCD14_BF_KB;\n\
         L_HCD14_RED:\n\
             mov.u64 %rd8, s_red;\n\
             shl.b32 %r26, %r1, 8; shl.b32 %r27, %r2, 3; add.u32 %r26, %r26, %r27;\n\
             cvt.u64.u32 %rd9, %r26; add.u64 %rd9, %rd8, %rd9;\n\
             st.shared.v2.f32 [%rd9], {%fa0, %fa1};\n\
             bar.sync 0;\n\
             setp.ne.u32 %p2, %r1, 0; @%p2 bra L_HCD14_EXIT;\n\
             cvt.u64.u32 %rd10, %r27; add.u64 %rd10, %rd8, %rd10;\n",
    );
    emit_sk4_tree_reduce_v2(&mut out, "%rd10", "%fa0", "%fa1");
    out.push_str(
        "    @%p_inj bra L_HCD14_WR_INJ;\n\
             mul.rn.f32 %fa0, %fa0, %fsc2; mul.rn.f32 %fa1, %fa1, %fsc2;\n\
             setp.gt.f32 %p4, %finv, 0.0; @!%p4 bra L_HCD14_ST_D;\n\
             mul.rn.f32 %fa0, %fa0, %finv;\n\
             mul.rn.f32 %ft0, %fa0, 0fBFB8AA3B; ex2.approx.f32 %ft0, %ft0; add.rn.f32 %ft0, %ft0, 1.0; rcp.rn.f32 %ft0, %ft0;\n\
             mul.rn.f32 %fa0, %fa0, %ft0;\n\
             mul.rn.f32 %fa1, %fa1, %finv;\n\
             mul.rn.f32 %ft1, %fa1, 0fBFB8AA3B; ex2.approx.f32 %ft1, %ft1; add.rn.f32 %ft1, %ft1, 1.0; rcp.rn.f32 %ft1, %ft1;\n\
             mul.rn.f32 %fa1, %fa1, %ft1;\n\
         L_HCD14_ST_D:\n\
             shl.b32 %r28, %r4, 1;\n\
             setp.lt.u32 %p3, %r28, %r24; @!%p3 bra L_HCD14_EXIT;\n\
             add.u32 %r29, %r6, %r28;\n\
             mul.wide.u32 %rd11, %r29, %r11; cvt.u64.u32 %rd12, %r7; add.u64 %rd11, %rd11, %rd12;\n\
             shl.b64 %rd11, %rd11, 2; add.u64 %rd11, %rd3, %rd11;\n\
             @%p9 st.global.f32 [%rd11], %fa0;\n\
             add.u32 %r28, %r28, 1;\n\
             setp.lt.u32 %p4, %r28, %r24; @!%p4 bra L_HCD14_EXIT;\n\
             add.u32 %r29, %r6, %r28;\n\
             mul.wide.u32 %rd11, %r29, %r11; cvt.u64.u32 %rd12, %r7; add.u64 %rd11, %rd11, %rd12;\n\
             shl.b64 %rd11, %rd11, 2; add.u64 %rd11, %rd3, %rd11;\n\
             @%p9 st.global.f32 [%rd11], %fa1;\n\
             ret;\n\
         L_HCD14_WR_INJ:\n\
             mul.rn.f32 %fa0, %fa0, %finv;\n\
             mul.rn.f32 %ft0, %fa0, 0fBFB8AA3B; ex2.approx.f32 %ft0, %ft0; add.rn.f32 %ft0, %ft0, 1.0; rcp.rn.f32 %ft0, %ft0;\n\
             add.rn.f32 %fa0, %ft0, %ft0;\n\
             mul.rn.f32 %fa1, %fa1, %finv;\n\
             mul.rn.f32 %ft1, %fa1, 0fBFB8AA3B; ex2.approx.f32 %ft1, %ft1; add.rn.f32 %ft1, %ft1, 1.0; rcp.rn.f32 %ft1, %ft1;\n\
             add.rn.f32 %fa1, %ft1, %ft1;\n\
             shl.b32 %r28, %r4, 1;\n\
             setp.lt.u32 %p3, %r28, %r24; @!%p3 bra L_HCD14_EXIT;\n\
             add.u32 %r29, %r6, %r28; shl.b32 %r30, %r29, 2; add.u32 %r30, %r30, %r3;\n\
             cvt.u64.u32 %rd11, %r30; shl.b64 %rd11, %rd11, 2; add.u64 %rd11, %rd5, %rd11;\n\
             @%p9 st.global.f32 [%rd11], %fa0;\n\
             add.u32 %r28, %r28, 1;\n\
             setp.lt.u32 %p4, %r28, %r24; @!%p4 bra L_HCD14_EXIT;\n\
             add.u32 %r29, %r6, %r28; shl.b32 %r30, %r29, 2; add.u32 %r30, %r30, %r3;\n\
             cvt.u64.u32 %rd11, %r30; shl.b64 %rd11, %rd11, 2; add.u64 %rd11, %rd5, %rd11;\n\
             @%p9 st.global.f32 [%rd11], %fa1;\n\
         L_HCD14_EXIT:\n\
             ret;\n}\n\n",
    );

    // ========================================================================
    // 7. sm120_nvfp4_hc_up_gate_mix_zstc_bm8_f32
    //    4-warp parallel-stream (c=0..3) m16n8k16.f32.bf16.bf16.f32 Tensor Core
    //    NVFP4 hc.up (lr=256) + sigmoid + mean_c(g * xn). Zero c-loop, 0-bank-conflict s_d!
    //    Grid: (ceil(H/8), ceil(M/8), 1), Block: 128, hc_count == 4, M=1..64 BI64!
    // ========================================================================
    out.push_str(
        ".visible .entry sm120_nvfp4_hc_up_gate_mix_zstc_bm8_f32(\n\
             .param .u64 p_d,\n\
             .param .u64 p_w_u8,\n\
             .param .u64 p_s_e4m3,\n\
             .param .f32 p_scale2,\n\
             .param .u64 p_xn,\n\
             .param .u64 p_out,\n\
             .param .u32 p_M,\n\
             .param .u32 p_H,\n\
             .param .u32 p_hc_count\n\
         )\n\
         {\n\
             .shared .align 16 .b8 s_d[4096];\n\
             .shared .align 16 .b8 s_mix[1024];\n\
             .reg .pred %p<12>, %p_v;\n\
             .reg .b16  %hsa, %hs<2>;\n\
             .reg .b32  %ma<4>, %mb<2>, %sca, %sca0, %sca1;\n\
             .reg .u32  %r<38>, %rw<4>, %rt<3>;\n\
             .reg .u64  %rd<26>, %rd_sd0;\n\
             .reg .f32  %fa<4>, %fx<4>, %ft<2>, %fsc2, %fxv;\n\
             ld.param.u64 %rd0, [p_d];\n\
             ld.param.u64 %rd1, [p_w_u8];\n\
             ld.param.u64 %rd2, [p_s_e4m3];\n\
             ld.param.f32 %fsc2, [p_scale2];\n\
             ld.param.u64 %rd3, [p_xn];\n\
             ld.param.u64 %rd4, [p_out];\n\
             ld.param.u32 %r10, [p_M];\n\
             ld.param.u32 %r11, [p_H];\n\
             ld.param.u32 %r12, [p_hc_count];\n\
             mov.u32 %r6, %ctaid.y; shl.b32 %r6, %r6, 3;\n\
             setp.ge.u32 %p0, %r6, %r10; @%p0 bra L_HCU14_EXIT;\n\
             sub.u32 %r24, %r10, %r6; min.u32 %r24, %r24, 8;\n\
             mov.u32 %r0, %tid.x;\n\
             // Cooperative load d[0..take, 0..256] f32 -> bf16x2 into s_d[8][64 x 8B] with XOR swizzle slot^r\n\
             shl.b32 %r14, %r6, 8; add.u32 %r14, %r14, %r0; add.u32 %r14, %r14, %r0;\n\
             cvt.u64.u32 %rd5, %r14; shl.b64 %rd5, %rd5, 2; add.u64 %rd5, %rd0, %rd5;\n\
             shr.u32 %r15, %r0, 1; and.b32 %r16, %r0, 1; shl.b32 %r16, %r16, 2;\n\
             mov.u64 %rd6, s_d;\n",
    );
    for r in 0..8usize {
        let g_off = r * 1024;
        let row_off = r * 512;
        let _ = writeln!(
            out,
            "    setp.lt.u32 %p1, {r}, %r24; mov.b32 %mb0, 0;\n\
             \x20   @%p1 ld.global.nc.v2.f32 {{%fx0, %fx1}}, [%rd5 + {g_off}];\n\
             \x20   @%p1 cvt.rn.f16x2.f32 %mb0, %fx1, %fx0;\n\
             \x20   xor.b32 %r17, %r15, {r}; shl.b32 %r17, %r17, 3; add.u32 %r17, %r17, %r16; add.u32 %r17, %r17, {row_off};\n\
             \x20   cvt.u64.u32 %rd7, %r17; add.u64 %rd7, %rd6, %rd7; st.shared.b32 [%rd7], %mb0;"
        );
    }
    out.push_str(
        "    bar.sync 0;\n\
             shr.u32 %r1, %r0, 5; and.b32 %r2, %r0, 31;\n\
             shr.u32 %r3, %r2, 2; and.b32 %r4, %r2, 3;\n\
             mov.u32 %r5, %ctaid.x; shl.b32 %r5, %r5, 3; add.u32 %r7, %r5, %r3;\n\
             setp.lt.u32 %p_v, %r7, %r11;\n\
             // Warp r1 owns stream c = r1 (0..3)! Row in w_up = c * H + col\n\
             mul.lo.u32 %r18, %r1, %r11; add.u32 %r18, %r18, %r7;\n\
             shl.b32 %r19, %r4, 4;\n\
             cvt.u64.u32 %rd8, %r18; shl.b64 %rd8, %rd8, 7; cvt.u64.u32 %rd9, %r19; add.u64 %rd8, %rd1, %rd8; add.u64 %rd8, %rd8, %rd9;\n\
             shl.b32 %r20, %r4, 1;\n\
             cvt.u64.u32 %rd10, %r18; shl.b64 %rd10, %rd10, 4; cvt.u64.u32 %rd9, %r20; add.u64 %rd10, %rd2, %rd10; add.u64 %rd10, %rd10, %rd9;\n\
             // s_d row base for tok = g (%r3): s_d + g * 512\n\
             shl.b32 %r21, %r3, 9; cvt.u64.u32 %rd_sd0, %r21; add.u64 %rd_sd0, %rd6, %rd_sd0;\n\
             shl.b32 %r22, %r4, 3;\n\
             mov.b32 %ma1, 0; mov.b32 %ma3, 0;\n\
             mov.f32 %fa0, 0.0; mov.f32 %fa1, 0.0; mov.f32 %fa2, 0.0; mov.f32 %fa3, 0.0;\n",
    );
    // 2 chunks of K=128 (total K=256 = 16 MMA instructions, ZERO loop overhead!)
    for ch in 0..2usize {
        let w_off = ch * 64;
        let s_off = ch * 8;
        let sl_base = ch * 32;
        let _ = writeln!(
            out,
            "    mov.u32 %rw0, 0; mov.u32 %rw1, 0; mov.u32 %rw2, 0; mov.u32 %rw3, 0;\n\
             \x20   @%p_v ld.global.nc.v4.u32 {{%rw0, %rw1, %rw2, %rw3}}, [%rd8 + {w_off}];\n\
             \x20   mov.b16 %hsa, 0;\n\
             \x20   @%p_v ld.global.nc.b16 %hsa, [%rd10 + {s_off}];\n\
             \x20   // @E4M3X2_F16X2 %hsa %sca\n\
             \x20   prmt.b32 %sca0, %sca, 0, 0x1010; prmt.b32 %sca1, %sca, 0, 0x3232;"
        );
        for sub in 0..8usize {
            let w_idx = sub >> 1;
            let is_hi = (sub & 1) != 0;
            let wa = format!("%rw{w_idx}");
            let sca = if sub < 4 { "%sca0" } else { "%sca1" };
            let sl_c = sl_base + sub;
            if is_hi {
                let _ = writeln!(
                    out,
                    "    shr.u32 %r36, {wa}, 16;\n\
                     \x20   // @SM120_E2M1X4_F16X2 %r36 %ma0 %ma2\n\
                     \x20   mul.rn.f16x2 %ma0, %ma0, {sca}; mul.rn.f16x2 %ma2, %ma2, {sca};"
                );
            } else {
                let _ = writeln!(
                    out,
                    "    // @SM120_E2M1X4_F16X2 {wa} %ma0 %ma2\n\
                     \x20   mul.rn.f16x2 %ma0, %ma0, {sca}; mul.rn.f16x2 %ma2, %ma2, {sca};"
                );
            }
            let _ = writeln!(
                out,
                "    add.u32 %r36, %r22, {sl_c}; xor.b32 %r36, %r36, %r3; shl.b32 %r36, %r36, 3;\n\
                 \x20   cvt.u64.u32 %rd12, %r36; add.u64 %rd12, %rd_sd0, %rd12;\n\
                 \x20   ld.shared.v2.b32 {{%mb0, %mb1}}, [%rd12];\n\
                 \x20   mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {{%fa0, %fa1, %fa2, %fa3}}, {{%ma0, %ma1, %ma2, %ma3}}, {{%mb0, %mb1}}, {{%fa0, %fa1, %fa2, %fa3}};"
            );
        }
    }
    out.push_str(
        "    // Sigmoid(dot * scale2) * xn[tok, c, col] for tok0 = 2*t, tok1 = 2*t + 1\n\
             shl.b32 %r28, %r4, 1;\n\
             setp.lt.u32 %p2, %r28, %r24; and.pred %p2, %p2, %p_v;\n\
             shl.b32 %r25, %r11, 2; // 4 * H\n\
             mul.rn.f32 %fa0, %fa0, %fsc2;\n\
             mul.rn.f32 %ft0, %fa0, 0fBFB8AA3B; ex2.approx.f32 %ft0, %ft0; add.rn.f32 %ft0, %ft0, 1.0; rcp.rn.f32 %ft0, %ft0;\n\
             add.u32 %r29, %r6, %r28;\n\
             mul.wide.u32 %rd14, %r29, %r25; cvt.u64.u32 %rd15, %r18; add.u64 %rd14, %rd14, %rd15;\n\
             shl.b64 %rd14, %rd14, 2; add.u64 %rd14, %rd3, %rd14;\n\
             mov.f32 %fxv, 0.0; @%p2 ld.global.nc.f32 %fxv, [%rd14];\n\
             mul.rn.f32 %fa0, %ft0, %fxv;\n\
             add.u32 %r28, %r28, 1;\n\
             setp.lt.u32 %p3, %r28, %r24; and.pred %p3, %p3, %p_v;\n\
             mul.rn.f32 %fa1, %fa1, %fsc2;\n\
             mul.rn.f32 %ft1, %fa1, 0fBFB8AA3B; ex2.approx.f32 %ft1, %ft1; add.rn.f32 %ft1, %ft1, 1.0; rcp.rn.f32 %ft1, %ft1;\n\
             cvt.u64.u32 %rd16, %r25; shl.b64 %rd16, %rd16, 2; add.u64 %rd14, %rd14, %rd16;\n\
             mov.f32 %fxv, 0.0; @%p3 ld.global.nc.f32 %fxv, [%rd14];\n\
             mul.rn.f32 %fa1, %ft1, %fxv;\n\
             // Reduce across 4 warps (streams c=0..3) in s_mix[4][32 x 8B]\n\
             mov.u64 %rd18, s_mix;\n\
             shl.b32 %r26, %r1, 8; shl.b32 %r27, %r2, 3; add.u32 %r26, %r26, %r27;\n\
             cvt.u64.u32 %rd19, %r26; add.u64 %rd19, %rd18, %rd19;\n\
             st.shared.v2.f32 [%rd19], {%fa0, %fa1};\n\
             bar.sync 0;\n\
             setp.ne.u32 %p4, %r1, 0; @%p4 bra L_HCU14_EXIT;\n\
             cvt.u64.u32 %rd20, %r27; add.u64 %rd20, %rd18, %rd20;\n",
    );
    emit_sk4_tree_reduce_v2(&mut out, "%rd20", "%fa0", "%fa1");
    out.push_str(
        "    mul.rn.f32 %fa0, %fa0, 0.25; mul.rn.f32 %fa1, %fa1, 0.25;\n\
             shl.b32 %r28, %r4, 1;\n\
             setp.lt.u32 %p2, %r28, %r24; @!%p2 bra L_HCU14_EXIT;\n\
             add.u32 %r29, %r6, %r28;\n\
             mul.wide.u32 %rd21, %r29, %r11; cvt.u64.u32 %rd22, %r7; add.u64 %rd21, %rd21, %rd22;\n\
             shl.b64 %rd21, %rd21, 2; add.u64 %rd21, %rd4, %rd21;\n\
             @%p_v st.global.f32 [%rd21], %fa0;\n\
             add.u32 %r28, %r28, 1;\n\
             setp.lt.u32 %p3, %r28, %r24; @!%p3 bra L_HCU14_EXIT;\n\
             add.u32 %r29, %r6, %r28;\n\
             mul.wide.u32 %rd21, %r29, %r11; cvt.u64.u32 %rd22, %r7; add.u64 %rd21, %rd21, %rd22;\n\
             shl.b64 %rd21, %rd21, 2; add.u64 %rd21, %rd4, %rd21;\n\
             @%p_v st.global.f32 [%rd21], %fa1;\n\
         L_HCU14_EXIT:\n\
             ret;\n}\n\n",
    );

    // ========================================================================
    // 8. sm120_fp8_rtr_nvfp4_shgu_shs_bm8_bn8_sk4_f32
    //    1-launch fused FP8 block-128 Router (BF16 TC W8A16) + NVFP4 Shared GU+SwiGLU +
    //    BF16 Shared Scalar. Eliminates sm120_quant_f32_to_fp8_b128 + separate router!
    //    Grid: (nr/8 + ish/8 + 1, ceil(M/8), 1), Block: 128, K % 128 == 0, nr/ish % 8 == 0.
    // ========================================================================
    out.push_str(
        ".visible .entry sm120_fp8_rtr_nvfp4_shgu_shs_bm8_bn8_sk4_f32(\n\
             .param .u64 p_x,\n\
             .param .u64 p_wr_fp8,\n\
             .param .u64 p_sr_f32,\n\
             .param .u64 p_outr,\n\
             .param .u32 p_nr,\n\
             .param .u64 p_wg,\n\
             .param .u64 p_sg,\n\
             .param .f32 p_s2g,\n\
             .param .u64 p_wu,\n\
             .param .u64 p_su,\n\
             .param .f32 p_s2u,\n\
             .param .u64 p_outsh,\n\
             .param .u32 p_ish,\n\
             .param .u64 p_wsc_bf16,\n\
             .param .u64 p_outsc,\n\
             .param .u32 p_M,\n\
             .param .u32 p_K\n\
         )\n\
         {\n\
             .shared .align 16 .b8 s_red[2048];\n\
             .reg .pred %p<12>, %pr0;\n\
             .reg .b16  %hsa, %hs<2>, %he0, %he1;\n\
             .reg .b32  %ma<4>, %mb<2>, %sca, %sca0, %sca1;\n\
             .reg .u32  %r<42>, %rw<8>, %rt<3>;\n\
             .reg .u64  %rd<28>;\n\
             .reg .f32  %fg<4>, %fu<4>, %tb<4>, %fs<8>, %fw<8>, %fx<8>, %ft<2>, %fsg, %fsu, %fsc_b;\n\
             ld.param.u64 %rd0, [p_x];\n\
             ld.param.u32 %r10, [p_M]; ld.param.u32 %r12, [p_K];\n\
             ld.param.u32 %r30, [p_nr]; ld.param.u32 %r31, [p_ish];\n\
             mov.u32 %r0, %tid.x;\n\
             shr.u32 %r1, %r0, 5; and.b32 %r2, %r0, 31;\n\
             shr.u32 %r3, %r2, 2; and.b32 %r4, %r2, 3;\n\
             mov.u32 %r6, %ctaid.y; shl.b32 %r6, %r6, 3;\n\
             setp.ge.u32 %p0, %r6, %r10; @%p0 bra L_RS14_EXIT;\n\
             sub.u32 %r24, %r10, %r6; min.u32 %r24, %r24, 8;\n\
             mov.u32 %r32, %ctaid.x;\n\
             shr.u32 %r33, %r30, 3;\n\
             shr.u32 %r34, %r31, 3;\n\
             add.u32 %r35, %r33, %r34;\n\
             setp.lt.u32 %p1, %r32, %r33; @%p1 bra L_RS14_RTR_FP8;\n\
             setp.lt.u32 %p2, %r32, %r35; @%p2 bra L_RS14_SHGU;\n\
             bra L_RS14_SCALAR;\n\
         \n\
         L_RS14_RTR_FP8:\n\
             ld.param.u64 %rd1, [p_wr_fp8]; ld.param.u64 %rd2, [p_sr_f32];\n\
             ld.param.u64 %rd3, [p_outr];\n\
             mov.u32 %r11, %r30;\n\
             shl.b32 %r5, %r32, 3; add.u32 %r7, %r5, %r3;\n\
             setp.lt.u32 %p9, %r7, %r11;\n\
             // FP8 weight base for row r7, lane t*32 bytes\n\
             shl.b32 %r9, %r4, 5;\n\
             mul.wide.u32 %rd5, %r7, %r12; cvt.u64.u32 %rd6, %r9; add.u64 %rd5, %rd5, %rd6; add.u64 %rd5, %rd1, %rd5;\n\
             // Block-128 scale row base: d_s[(r7 >> 7) * (K >> 7) + r25]\n\
             shr.u32 %r15, %r12, 7; shr.u32 %r13, %r7, 7;\n\
             mul.wide.u32 %rd6, %r13, %r15; shl.b64 %rd6, %rd6, 2; add.u64 %rd6, %rd2, %rd6;\n\
             setp.lt.u32 %pr0, %r3, %r24;\n\
             add.u32 %r18, %r6, %r3;\n\
             mul.wide.u32 %rd7, %r18, %r12; shl.b32 %r19, %r4, 5; cvt.u64.u32 %rd8, %r19; add.u64 %rd7, %rd7, %rd8;\n\
             shl.b64 %rd7, %rd7, 2; add.u64 %rd7, %rd0, %rd7;\n\
             mov.b32 %ma1, 0; mov.b32 %ma3, 0;\n\
             mov.f32 %fg0, 0.0; mov.f32 %fg1, 0.0;\n\
             mov.u32 %r25, %r1;\n\
         L_RS14_RKB:\n\
             setp.ge.u32 %p1, %r25, %r15; @%p1 bra L_RS14_RRED;\n\
             cvt.u64.u32 %rd24, %r25; shl.b64 %rd24, %rd24, 9; add.u64 %rd24, %rd7, %rd24;\n\
             shl.b32 %r28, %r25, 7; cvt.u64.u32 %rd20, %r28; add.u64 %rd20, %rd5, %rd20;\n\
             mov.u32 %rw0, 0; mov.u32 %rw1, 0; mov.u32 %rw2, 0; mov.u32 %rw3, 0;\n\
             mov.u32 %rw4, 0; mov.u32 %rw5, 0; mov.u32 %rw6, 0; mov.u32 %rw7, 0;\n\
             @%p9 ld.global.nc.v4.u32 {%rw0, %rw1, %rw2, %rw3}, [%rd20 +  0];\n\
             @%p9 ld.global.nc.v4.u32 {%rw4, %rw5, %rw6, %rw7}, [%rd20 + 16];\n\
             cvt.u64.u32 %rd19, %r25; shl.b64 %rd19, %rd19, 2; add.u64 %rd19, %rd6, %rd19;\n\
             mov.f32 %fsc_b, 0.0; @%p9 ld.global.nc.f32 %fsc_b, [%rd19];\n\
             mov.f32 %tb0, 0.0; mov.f32 %tb1, 0.0; mov.f32 %tb2, 0.0; mov.f32 %tb3, 0.0;\n",
    );
    for sub in 0..8usize {
        let x_off = sub * 16;
        let _ = writeln!(
            out,
            "    mov.b32 %mb0, 0; mov.b32 %mb1, 0;\n\
             \x20   @%pr0 ld.global.nc.v4.f32 {{%fx0, %fx1, %fx2, %fx3}}, [%rd24 + {x_off}];\n\
             \x20   @%pr0 cvt.rn.bf16x2.f32 %mb0, %fx1, %fx0;\n\
             \x20   @%pr0 cvt.rn.bf16x2.f32 %mb1, %fx3, %fx2;\n\
             \x20   mov.b32 {{%he0, %he1}}, %rw{sub};\n\
             \x20   // @E4M3X2_F16X2 %he0 %ma0\n\
             \x20   // @E4M3X2_F16X2 %he1 %ma2"
        );
        emit_f16x2_to_bf16x2(&mut out, "%ma0", "%ma0");
        emit_f16x2_to_bf16x2(&mut out, "%ma2", "%ma2");
        out.push_str(
            "    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%tb0, %tb1, %tb2, %tb3}, {%ma0, %ma1, %ma2, %ma3}, {%mb0, %mb1}, {%tb0, %tb1, %tb2, %tb3};\n",
        );
    }
    out.push_str(
        "    fma.rn.f32 %fg0, %tb0, %fsc_b, %fg0;\n\
             fma.rn.f32 %fg1, %tb1, %fsc_b, %fg1;\n\
             add.u32 %r25, %r25, 4; bra L_RS14_RKB;\n\
         L_RS14_RRED:\n\
             mov.u64 %rd8, s_red;\n\
             shl.b32 %r26, %r1, 8; shl.b32 %r27, %r2, 3; add.u32 %r26, %r26, %r27;\n\
             cvt.u64.u32 %rd9, %r26; add.u64 %rd9, %rd8, %rd9;\n\
             st.shared.v2.f32 [%rd9], {%fg0, %fg1};\n\
             bar.sync 0;\n\
             setp.ne.u32 %p2, %r1, 0; @%p2 bra L_RS14_EXIT;\n\
             cvt.u64.u32 %rd10, %r27; add.u64 %rd10, %rd8, %rd10;\n",
    );
    emit_sk4_tree_reduce_v2(&mut out, "%rd10", "%fg0", "%fg1");
    out.push_str(
        "    shl.b32 %r28, %r4, 1;\n\
             setp.lt.u32 %p3, %r28, %r24; @!%p3 bra L_RS14_EXIT;\n\
             add.u32 %r29, %r6, %r28;\n\
             mul.wide.u32 %rd11, %r29, %r11; cvt.u64.u32 %rd12, %r7; add.u64 %rd11, %rd11, %rd12;\n\
             shl.b64 %rd11, %rd11, 2; add.u64 %rd11, %rd3, %rd11;\n\
             @%p9 st.global.f32 [%rd11], %fg0;\n\
             add.u32 %r28, %r28, 1;\n\
             setp.lt.u32 %p4, %r28, %r24; @!%p4 bra L_RS14_EXIT;\n\
             add.u32 %r29, %r6, %r28;\n\
             mul.wide.u32 %rd11, %r29, %r11; cvt.u64.u32 %rd12, %r7; add.u64 %rd11, %rd11, %rd12;\n\
             shl.b64 %rd11, %rd11, 2; add.u64 %rd11, %rd3, %rd11;\n\
             @%p9 st.global.f32 [%rd11], %fg1;\n\
             ret;\n\
         \n\
         L_RS14_SHGU:\n\
             ld.param.u64 %rd1, [p_wg]; ld.param.u64 %rd2, [p_sg]; ld.param.f32 %fsg, [p_s2g];\n\
             ld.param.u64 %rd21, [p_wu]; ld.param.u64 %rd22, [p_su]; ld.param.f32 %fsu, [p_s2u];\n\
             ld.param.u64 %rd3, [p_outsh];\n\
             mov.u32 %r11, %r31;\n\
             sub.u32 %r5, %r32, %r33; shl.b32 %r5, %r5, 3;\n\
             add.u32 %r7, %r5, %r3;\n\
             setp.lt.u32 %p9, %r7, %r11;\n\
             shr.u32 %r14, %r12, 1; shl.b32 %r9, %r4, 4;\n\
             mul.wide.u32 %rd14, %r7, %r14; cvt.u64.u32 %rd8, %r9; add.u64 %rd14, %rd14, %rd8;\n\
             add.u64 %rd5, %rd1, %rd14; add.u64 %rd25, %rd21, %rd14;\n\
             shr.u32 %r13, %r12, 4; shl.b32 %r16, %r4, 1;\n\
             mul.wide.u32 %rd15, %r7, %r13; cvt.u64.u32 %rd8, %r16; add.u64 %rd15, %rd15, %rd8;\n\
             add.u64 %rd6, %rd2, %rd15; add.u64 %rd26, %rd22, %rd15;\n\
             setp.lt.u32 %pr0, %r3, %r24;\n\
             add.u32 %r18, %r6, %r3;\n\
             mul.wide.u32 %rd7, %r18, %r12; shl.b32 %r19, %r4, 5; cvt.u64.u32 %rd8, %r19; add.u64 %rd7, %rd7, %rd8;\n\
             shl.b64 %rd7, %rd7, 2; add.u64 %rd7, %rd0, %rd7;\n\
             shr.u32 %r15, %r12, 7;\n\
             mov.b32 %ma1, 0; mov.b32 %ma3, 0;\n\
             mov.f32 %fg0, 0.0; mov.f32 %fg1, 0.0; mov.f32 %fg2, 0.0; mov.f32 %fg3, 0.0;\n\
             mov.f32 %fu0, 0.0; mov.f32 %fu1, 0.0; mov.f32 %fu2, 0.0; mov.f32 %fu3, 0.0;\n\
             mov.u32 %r25, %r1;\n\
         L_RS14_SKB:\n\
             setp.ge.u32 %p1, %r25, %r15; @%p1 bra L_RS14_SRED;\n\
             cvt.u64.u32 %rd24, %r25; shl.b64 %rd24, %rd24, 9; add.u64 %rd24, %rd7, %rd24;\n\
             shl.b32 %r28, %r25, 6; cvt.u64.u32 %rd20, %r28; add.u64 %rd20, %rd5, %rd20;\n\
             mov.u32 %rw0, 0; mov.u32 %rw1, 0; mov.u32 %rw2, 0; mov.u32 %rw3, 0;\n\
             @%p9 ld.global.nc.v4.u32 {%rw0, %rw1, %rw2, %rw3}, [%rd20];\n\
             shl.b32 %r28, %r25, 3; cvt.u64.u32 %rd19, %r28; add.u64 %rd19, %rd6, %rd19;\n\
             mov.b16 %hsa, 0;\n\
             @%p9 ld.global.nc.b16 %hsa, [%rd19];\n\
             // @E4M3X2_F16X2 %hsa %sca\n\
             prmt.b32 %sca0, %sca, 0, 0x1010; prmt.b32 %sca1, %sca, 0, 0x3232;\n",
    );
    emit_zstc_bn8_f16_substeps(&mut out, "{%fg0, %fg1, %fg2, %fg3}");
    out.push_str(
        "    shl.b32 %r28, %r25, 6; cvt.u64.u32 %rd20, %r28; add.u64 %rd20, %rd25, %rd20;\n\
             mov.u32 %rw0, 0; mov.u32 %rw1, 0; mov.u32 %rw2, 0; mov.u32 %rw3, 0;\n\
             @%p9 ld.global.nc.v4.u32 {%rw0, %rw1, %rw2, %rw3}, [%rd20];\n\
             shl.b32 %r28, %r25, 3; cvt.u64.u32 %rd19, %r28; add.u64 %rd19, %rd26, %rd19;\n\
             mov.b16 %hsa, 0;\n\
             @%p9 ld.global.nc.b16 %hsa, [%rd19];\n\
             // @E4M3X2_F16X2 %hsa %sca\n\
             prmt.b32 %sca0, %sca, 0, 0x1010; prmt.b32 %sca1, %sca, 0, 0x3232;\n",
    );
    emit_zstc_bn8_f16_substeps(&mut out, "{%fu0, %fu1, %fu2, %fu3}");
    out.push_str(
        "    add.u32 %r25, %r25, 4; bra L_RS14_SKB;\n\
         L_RS14_SRED:\n\
             mov.u64 %rd8, s_red;\n\
             shl.b32 %r26, %r1, 8; shl.b32 %r27, %r2, 3; add.u32 %r26, %r26, %r27;\n\
             cvt.u64.u32 %rd9, %r26; add.u64 %rd9, %rd8, %rd9;\n\
             st.shared.v2.f32 [%rd9 +    0], {%fg0, %fg1};\n\
             st.shared.v2.f32 [%rd9 + 1024], {%fu0, %fu1};\n\
             bar.sync 0;\n\
             setp.ne.u32 %p2, %r1, 0; @%p2 bra L_RS14_EXIT;\n\
             cvt.u64.u32 %rd10, %r27; add.u64 %rd10, %rd8, %rd10;\n",
    );
    emit_sk4_tree_reduce_v2(&mut out, "%rd10", "%fg0", "%fg1");
    out.push_str(
        "    mul.rn.f32 %fg0, %fg0, %fsg; mul.rn.f32 %fg1, %fg1, %fsg;\n\
             add.u64 %rd10, %rd10, 1024;\n",
    );
    emit_sk4_tree_reduce_v2(&mut out, "%rd10", "%fu0", "%fu1");
    out.push_str(
        "    mul.rn.f32 %fu0, %fu0, %fsu; mul.rn.f32 %fu1, %fu1, %fsu;\n\
             mul.rn.f32 %ft0, %fg0, 0fBFB8AA3B; ex2.approx.f32 %ft0, %ft0; add.rn.f32 %ft0, %ft0, 1.0; rcp.approx.f32 %ft0, %ft0; mul.rn.f32 %fg0, %fg0, %ft0; mul.rn.f32 %fg0, %fg0, %fu0;\n\
             mul.rn.f32 %ft1, %fg1, 0fBFB8AA3B; ex2.approx.f32 %ft1, %ft1; add.rn.f32 %ft1, %ft1, 1.0; rcp.approx.f32 %ft1, %ft1; mul.rn.f32 %fg1, %fg1, %ft1; mul.rn.f32 %fg1, %fg1, %fu1;\n\
             shl.b32 %r28, %r4, 1;\n\
             setp.lt.u32 %p3, %r28, %r24; @!%p3 bra L_RS14_EXIT;\n\
             add.u32 %r29, %r6, %r28;\n\
             mul.wide.u32 %rd11, %r29, %r11; cvt.u64.u32 %rd12, %r7; add.u64 %rd11, %rd11, %rd12;\n\
             shl.b64 %rd11, %rd11, 2; add.u64 %rd11, %rd3, %rd11;\n\
             @%p9 st.global.f32 [%rd11], %fg0;\n\
             add.u32 %r28, %r28, 1;\n\
             setp.lt.u32 %p4, %r28, %r24; @!%p4 bra L_RS14_EXIT;\n\
             add.u32 %r29, %r6, %r28;\n\
             mul.wide.u32 %rd11, %r29, %r11; cvt.u64.u32 %rd12, %r7; add.u64 %rd11, %rd11, %rd12;\n\
             shl.b64 %rd11, %rd11, 2; add.u64 %rd11, %rd3, %rd11;\n\
             @%p9 st.global.f32 [%rd11], %fg1;\n\
             ret;\n\
         \n\
         L_RS14_SCALAR:\n\
             ld.param.u64 %rd4, [p_wsc_bf16];\n\
             ld.param.u64 %rd5, [p_outsc];\n\
             setp.eq.u64 %p0, %rd4, 0; @%p0 bra L_RS14_EXIT;\n\
             cvt.u64.u32 %rd16, %r12; shl.b64 %rd16, %rd16, 2;\n",
    );
    for r in 0..8 {
        let _ = writeln!(out, "    mov.f32 %fs{r}, 0.0;");
    }
    out.push_str(
        "    shl.b32 %r18, %r0, 3;\n\
             mul.wide.u32 %rd7, %r6, %r12; shl.b64 %rd7, %rd7, 2; add.u64 %rd7, %rd0, %rd7;\n\
         L_RS14_SCL:\n\
             setp.ge.u32 %p1, %r18, %r12; @%p1 bra L_RS14_SCRED;\n\
             cvt.u64.u32 %rd14, %r18; shl.b64 %rd15, %rd14, 1; add.u64 %rd15, %rd4, %rd15;\n\
             ld.global.nc.v4.u32 {%rw0, %rw1, %rw2, %rw3}, [%rd15];\n\
             shl.b32 %r25, %rw0, 16; mov.b32 %fw0, %r25; and.b32 %r25, %rw0, 0xFFFF0000; mov.b32 %fw1, %r25;\n\
             shl.b32 %r25, %rw1, 16; mov.b32 %fw2, %r25; and.b32 %r25, %rw1, 0xFFFF0000; mov.b32 %fw3, %r25;\n\
             shl.b32 %r25, %rw2, 16; mov.b32 %fw4, %r25; and.b32 %r25, %rw2, 0xFFFF0000; mov.b32 %fw5, %r25;\n\
             shl.b32 %r25, %rw3, 16; mov.b32 %fw6, %r25; and.b32 %r25, %rw3, 0xFFFF0000; mov.b32 %fw7, %r25;\n\
             shl.b64 %rd17, %rd14, 2; add.u64 %rd17, %rd7, %rd17;\n",
    );
    for r in 0..8 {
        if r > 0 {
            let _ = writeln!(out, "    setp.lt.u32 %p2, {r}, %r24; @!%p2 bra L_RS14_SCN;");
            out.push_str("    add.u64 %rd17, %rd17, %rd16;\n");
        }
        let _ = writeln!(
            out,
            "    ld.global.nc.v4.f32 {{%fx0, %fx1, %fx2, %fx3}}, [%rd17 +  0];\n\
             \x20   ld.global.nc.v4.f32 {{%fx4, %fx5, %fx6, %fx7}}, [%rd17 + 16];\n\
             \x20   fma.rn.f32 %fs{r}, %fw0, %fx0, %fs{r}; fma.rn.f32 %fs{r}, %fw1, %fx1, %fs{r};\n\
             \x20   fma.rn.f32 %fs{r}, %fw2, %fx2, %fs{r}; fma.rn.f32 %fs{r}, %fw3, %fx3, %fs{r};\n\
             \x20   fma.rn.f32 %fs{r}, %fw4, %fx4, %fs{r}; fma.rn.f32 %fs{r}, %fw5, %fx5, %fs{r};\n\
             \x20   fma.rn.f32 %fs{r}, %fw6, %fx6, %fs{r}; fma.rn.f32 %fs{r}, %fw7, %fx7, %fs{r};"
        );
    }
    out.push_str(
        "L_RS14_SCN:\n\
             add.u32 %r18, %r18, 1024; bra L_RS14_SCL;\n\
         L_RS14_SCRED:\n\
             mov.u64 %rd8, s_red; setp.eq.u32 %p3, %r2, 0;\n",
    );
    for r in 0..8 {
        if r > 0 {
            let _ = writeln!(out, "    setp.lt.u32 %p2, {r}, %r24; @!%p2 bra L_RS14_SCSYNC;");
        }
        emit_warp_reduce_f32(&mut out, &format!("%fs{r}"));
        let base = r * 4;
        let _ = writeln!(
            out,
            "    add.u32 %r26, %r1, {base}; cvt.u64.u32 %rd9, %r26; shl.b64 %rd9, %rd9, 2; add.u64 %rd9, %rd8, %rd9;\n\
             \x20   @%p3 st.shared.f32 [%rd9], %fs{r};"
        );
    }
    out.push_str(
        "L_RS14_SCSYNC:\n\
             bar.sync 0;\n\
             setp.ge.u32 %p4, %r0, %r24; @%p4 bra L_RS14_EXIT;\n\
             shl.b32 %r26, %r0, 4; cvt.u64.u32 %rd9, %r26; add.u64 %rd9, %rd8, %rd9;\n\
             ld.shared.v4.f32 {%fx0, %fx1, %fx2, %fx3}, [%rd9];\n\
             add.rn.f32 %fx0, %fx0, %fx1; add.rn.f32 %fx2, %fx2, %fx3; add.rn.f32 %fx0, %fx0, %fx2;\n\
             mul.rn.f32 %ft0, %fx0, 0fBFB8AA3B; ex2.approx.f32 %ft0, %ft0; add.rn.f32 %ft0, %ft0, 1.0; rcp.approx.f32 %ft0, %ft0;\n\
             add.u32 %r29, %r6, %r0; cvt.u64.u32 %rd11, %r29; shl.b64 %rd11, %rd11, 2; add.u64 %rd11, %rd5, %rd11;\n\
             st.global.f32 [%rd11], %ft0;\n\
         L_RS14_EXIT:\n\
             ret;\n}\n\n",
    );

    // ========================================================================
    // 9. sm120_nvfp4_smem_zstc_dec_bm8_bn8_sk4_f32
    //    0-bank-conflict 8 KiB SMEM s_x + hoisted HBM W/S prefetch + BN=8 m16n8k16 TC decode.
    //    Grid: (ceil(N/8), ceil(M/8), 1), Block: 128, K % 512 == 0.
    //    0-ULP bit-identical to fast13 bn8_sk4, fast12 smem_zstc_dec, and fast9 across M=1..64!
    // ========================================================================
    out.push_str(
        ".visible .entry sm120_nvfp4_smem_zstc_dec_bm8_bn8_sk4_f32(\n\
             .param .u64 p_x,\n\
             .param .u64 p_w,\n\
             .param .u64 p_s,\n\
             .param .f32 p_scale2,\n\
             .param .u64 p_out,\n\
             .param .u64 p_accum_scale,\n\
             .param .u32 p_M,\n\
             .param .u32 p_N,\n\
             .param .u32 p_K\n\
         )\n\
         {\n\
             .shared .align 16 .b8 s_x[8192];\n\
             .shared .align 16 .b8 s_red[1024];\n\
             .reg .pred %p<12>, %p_ld;\n\
             .reg .b16  %hsa;\n\
             .reg .b32  %ma<4>, %mb<2>, %sca, %sca0, %sca1;\n\
             .reg .u32  %r<40>, %rw<4>, %rt<3>, %r_swz;\n\
             .reg .u64  %rd<28>, %rd_xld, %rd_sxs0, %rd_sxs1, %rd_sx0;\n\
             .reg .f32  %fa<4>, %fx<4>, %fsc2;\n\
             ld.param.u64 %rd0, [p_x];\n\
             ld.param.u64 %rd1, [p_w];\n\
             ld.param.u64 %rd2, [p_s];\n\
             ld.param.f32 %fsc2, [p_scale2];\n\
             ld.param.u64 %rd3, [p_out];\n\
             ld.param.u64 %rd4, [p_accum_scale];\n\
             ld.param.u32 %r10, [p_M]; ld.param.u32 %r11, [p_N]; ld.param.u32 %r12, [p_K];\n\
             mov.u32 %r0, %tid.x;\n\
             shr.u32 %r1, %r0, 5; and.b32 %r2, %r0, 31;\n\
             shr.u32 %r3, %r2, 2; and.b32 %r4, %r2, 3;\n\
             mov.u32 %r5, %ctaid.x; shl.b32 %r5, %r5, 3;\n\
             mov.u32 %r6, %ctaid.y; shl.b32 %r6, %r6, 3;\n\
             setp.ge.u32 %p0, %r6, %r10; @%p0 bra L_SD14_EXIT;\n\
             sub.u32 %r24, %r10, %r6; min.u32 %r24, %r24, 8;\n\
             add.u32 %r7, %r5, %r3;\n\
             setp.lt.u32 %p9, %r7, %r11;\n\
             shr.u32 %r14, %r12, 1; shl.b32 %r9, %r1, 6; shl.b32 %r16, %r4, 4; add.u32 %r9, %r9, %r16;\n\
             mul.wide.u32 %rd5, %r7, %r14; cvt.u64.u32 %rd8, %r9; add.u64 %rd5, %rd5, %rd8; add.u64 %rd5, %rd1, %rd5;\n\
             shr.u32 %r13, %r12, 4; shl.b32 %r16, %r1, 3; shl.b32 %r17, %r4, 1; add.u32 %r16, %r16, %r17;\n\
             mul.wide.u32 %rd6, %r7, %r13; cvt.u64.u32 %rd8, %r16; add.u64 %rd6, %rd6, %rd8; add.u64 %rd6, %rd2, %rd6;\n\
             // Exact 0-bank-conflict SMEM s_x setup (8 rows x 512 f16 = 8192 B)\n\
             shr.u32 %r34, %r0, 4; and.b32 %r35, %r0, 15;\n\
             setp.lt.u32 %p_ld, %r34, %r24;\n\
             add.u32 %r36, %r6, %r34;\n\
             mul.wide.u32 %rd_xld, %r36, %r12; shl.b32 %r36, %r35, 2; cvt.u64.u32 %rd26, %r36;\n\
             add.u64 %rd_xld, %rd_xld, %rd26; shl.b64 %rd_xld, %rd_xld, 2; add.u64 %rd_xld, %rd0, %rd_xld;\n\
             and.b32 %r36, %r34, 3; shl.b32 %r36, %r36, 1; xor.b32 %r36, %r35, %r36;\n\
             shl.b32 %r34, %r34, 10;\n\
             mov.u64 %rd26, s_x;\n\
             shl.b32 %r35, %r36, 3; add.u32 %r35, %r34, %r35; cvt.u64.u32 %rd27, %r35; add.u64 %rd_sxs0, %rd26, %rd27;\n\
             xor.b32 %r36, %r36, 1; shl.b32 %r35, %r36, 3; add.u32 %r35, %r34, %r35; cvt.u64.u32 %rd27, %r35; add.u64 %rd_sxs1, %rd26, %rd27;\n\
             shl.b32 %r34, %r3, 10; shl.b32 %r35, %r1, 8; add.u32 %r34, %r34, %r35;\n\
             shl.b32 %r35, %r4, 6; add.u32 %r34, %r34, %r35;\n\
             cvt.u64.u32 %rd27, %r34; add.u64 %rd_sx0, %rd26, %rd27;\n\
             and.b32 %r35, %r3, 3; shl.b32 %r35, %r35, 1; shr.u32 %r36, %r4, 1; xor.b32 %r_swz, %r35, %r36;\n\
             mov.b32 %ma1, 0; mov.b32 %ma3, 0;\n\
             mov.f32 %fa0, 0.0; mov.f32 %fa1, 0.0; mov.f32 %fa2, 0.0; mov.f32 %fa3, 0.0;\n\
             shr.u32 %r15, %r12, 9;\n\
             mov.u32 %r25, 0;\n\
         L_SD14_KB:\n\
             setp.ge.u32 %p1, %r25, %r15; @%p1 bra L_SD14_RED;\n\
             // Hoist HBM weight + scale loads BEFORE s_x staging and barrier to hide DRAM latency!\n\
             shl.b32 %r28, %r25, 8; cvt.u64.u32 %rd20, %r28; add.u64 %rd20, %rd5, %rd20;\n\
             mov.u32 %rw0, 0; mov.u32 %rw1, 0; mov.u32 %rw2, 0; mov.u32 %rw3, 0;\n\
             @%p9 ld.global.nc.v4.u32 {%rw0, %rw1, %rw2, %rw3}, [%rd20];\n\
             shl.b32 %r28, %r25, 5; cvt.u64.u32 %rd19, %r28; add.u64 %rd19, %rd6, %rd19;\n\
             mov.b16 %hsa, 0;\n\
             @%p9 ld.global.nc.b16 %hsa, [%rd19];\n\
             cvt.u64.u32 %rd24, %r25; shl.b64 %rd24, %rd24, 11; add.u64 %rd24, %rd_xld, %rd24;\n",
    );
    for s in 0..8usize {
        let g_off = s * 256;
        let s_off = s * 128;
        let sptr = if (s & 1) == 0 { "%rd_sxs0" } else { "%rd_sxs1" };
        let _ = writeln!(
            out,
            "    mov.b32 %mb0, 0; mov.b32 %mb1, 0;\n\
             \x20   @%p_ld ld.global.nc.v4.f32 {{%fx0, %fx1, %fx2, %fx3}}, [%rd24 + {g_off}];\n\
             \x20   @%p_ld cvt.rn.f16x2.f32 %mb0, %fx1, %fx0;\n\
             \x20   @%p_ld cvt.rn.f16x2.f32 %mb1, %fx3, %fx2;\n\
             \x20   st.shared.v2.b32 [{sptr} + {s_off}], {{%mb0, %mb1}};"
        );
    }
    out.push_str(
        "    bar.sync 0;\n\
             // @E4M3X2_F16X2 %hsa %sca\n\
             prmt.b32 %sca0, %sca, 0, 0x1010; prmt.b32 %sca1, %sca, 0, 0x3232;\n",
    );
    for sub in 0..8usize {
        let w_idx = sub >> 1;
        let is_hi = (sub & 1) != 0;
        let wa = format!("%rw{w_idx}");
        let sca = if sub < 4 { "%sca0" } else { "%sca1" };
        if is_hi {
            let _ = writeln!(
                out,
                "    shr.u32 %r36, {wa}, 16;\n\
                 \x20   // @SM120_E2M1X4_F16X2 %r36 %ma0 %ma2\n\
                 \x20   mul.rn.f16x2 %ma0, %ma0, {sca}; mul.rn.f16x2 %ma2, %ma2, {sca};"
            );
        } else {
            let _ = writeln!(
                out,
                "    // @SM120_E2M1X4_F16X2 {wa} %ma0 %ma2\n\
                 \x20   mul.rn.f16x2 %ma0, %ma0, {sca}; mul.rn.f16x2 %ma2, %ma2, {sca};"
            );
        }
        let _ = writeln!(
            out,
            "    xor.b32 %r36, %r_swz, {sub}; shl.b32 %r36, %r36, 3; cvt.u64.u32 %rd26, %r36; add.u64 %rd26, %rd_sx0, %rd26;\n\
             \x20   ld.shared.v2.b32 {{%mb0, %mb1}}, [%rd26];\n\
             \x20   mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {{%fa0, %fa1, %fa2, %fa3}}, {{%ma0, %ma1, %ma2, %ma3}}, {{%mb0, %mb1}}, {{%fa0, %fa1, %fa2, %fa3}};"
        );
    }
    out.push_str(
        "    bar.sync 0; add.u32 %r25, %r25, 1; bra L_SD14_KB;\n\
         L_SD14_RED:\n\
             mov.u64 %rd8, s_red;\n\
             shl.b32 %r26, %r1, 8; shl.b32 %r27, %r2, 3; add.u32 %r26, %r26, %r27;\n\
             cvt.u64.u32 %rd9, %r26; add.u64 %rd9, %rd8, %rd9;\n\
             st.shared.v2.f32 [%rd9], {%fa0, %fa1};\n\
             bar.sync 0;\n\
             setp.ne.u32 %p2, %r1, 0; @%p2 bra L_SD14_EXIT;\n\
             cvt.u64.u32 %rd10, %r27; add.u64 %rd10, %rd8, %rd10;\n",
    );
    emit_sk4_tree_reduce_v2(&mut out, "%rd10", "%fa0", "%fa1");
    out.push_str(
        "    mul.rn.f32 %fa0, %fa0, %fsc2; mul.rn.f32 %fa1, %fa1, %fsc2;\n\
             setp.ne.u64 %p5, %rd4, 0;\n\
             shl.b32 %r28, %r4, 1;\n\
             setp.lt.u32 %p3, %r28, %r24; @!%p3 bra L_SD14_EXIT;\n\
             add.u32 %r29, %r6, %r28;\n\
             mul.wide.u32 %rd11, %r29, %r11; cvt.u64.u32 %rd12, %r7; add.u64 %rd11, %rd11, %rd12;\n\
             shl.b64 %rd11, %rd11, 2; add.u64 %rd11, %rd3, %rd11;\n\
             @!%p5 bra L_SD14_S0;\n\
             cvt.u64.u32 %rd13, %r29; shl.b64 %rd13, %rd13, 2; add.u64 %rd13, %rd4, %rd13; ld.global.nc.f32 %fx0, [%rd13];\n\
             @%p9 ld.global.f32 %fx1, [%rd11]; @%p9 fma.rn.f32 %fa0, %fa0, %fx0, %fx1;\n\
         L_SD14_S0:\n\
             @%p9 st.global.f32 [%rd11], %fa0;\n\
             add.u32 %r28, %r28, 1;\n\
             setp.lt.u32 %p4, %r28, %r24; @!%p4 bra L_SD14_EXIT;\n\
             add.u32 %r29, %r6, %r28;\n\
             mul.wide.u32 %rd11, %r29, %r11; cvt.u64.u32 %rd12, %r7; add.u64 %rd11, %rd11, %rd12;\n\
             shl.b64 %rd11, %rd11, 2; add.u64 %rd11, %rd3, %rd11;\n\
             @!%p5 bra L_SD14_S1;\n\
             cvt.u64.u32 %rd13, %r29; shl.b64 %rd13, %rd13, 2; add.u64 %rd13, %rd4, %rd13; ld.global.nc.f32 %fx0, [%rd13];\n\
             @%p9 ld.global.f32 %fx1, [%rd11]; @%p9 fma.rn.f32 %fa1, %fa1, %fx0, %fx1;\n\
         L_SD14_S1:\n\
             @%p9 st.global.f32 [%rd11], %fa1;\n\
         L_SD14_EXIT:\n\
             ret;\n}\n\n",
    );

    // ========================================================================
    // 10. sm120_nvfp4_hc_down_inj_zstc_bm8_sk8_f32
    //     8-way Split-K (264 CTAs on Qwen4) F16/BF16 Tensor Core NVFP4 hc.down + BF16 hc.inject
    //     with hoisted HBM weight prefetch and deterministic L2-resident partial write.
    //     Grid: (N/8 + (N_inj>0?1:0), ceil(M/8), 8), Block: 128, K % 4096 == 0, N % 8 == 0.
    //     Partial layout: p_part[((tok * (N + N_inj) + col) << 3) + sk]. 0-ULP BI64!
    // ========================================================================
    out.push_str(
        ".visible .entry sm120_nvfp4_hc_down_inj_zstc_bm8_sk8_f32(\n\
             .param .u64 p_x,\n\
             .param .u64 p_w_u8,\n\
             .param .u64 p_s_e4m3,\n\
             .param .u64 p_w_inj_bf16,\n\
             .param .u64 p_part,\n\
             .param .u32 p_M,\n\
             .param .u32 p_N,\n\
             .param .u32 p_N_inj,\n\
             .param .u32 p_K\n\
         )\n\
         {\n\
             .shared .align 16 .b8 s_x[8192];\n\
             .shared .align 16 .b8 s_red[1024];\n\
             .reg .pred %p<12>, %p_inj, %p_ld;\n\
             .reg .b16  %hsa;\n\
             .reg .b32  %ma<4>, %mb<2>, %sca, %sca0, %sca1;\n\
             .reg .u32  %r<40>, %rw<8>, %rt<3>, %r_swz;\n\
             .reg .u64  %rd<28>, %rd_xld, %rd_sxs0, %rd_sxs1, %rd_sx0;\n\
             .reg .f32  %fa<4>, %fx<4>;\n\
             ld.param.u64 %rd0, [p_x];\n\
             ld.param.u64 %rd1, [p_w_u8];\n\
             ld.param.u64 %rd2, [p_s_e4m3];\n\
             ld.param.u64 %rd4, [p_w_inj_bf16];\n\
             ld.param.u64 %rd3, [p_part];\n\
             ld.param.u32 %r10, [p_M];\n\
             ld.param.u32 %r11, [p_N];\n\
             ld.param.u32 %r30, [p_N_inj];\n\
             ld.param.u32 %r12, [p_K];\n\
             mov.u32 %r0, %tid.x; shr.u32 %r1, %r0, 5; and.b32 %r2, %r0, 31;\n\
             shr.u32 %r3, %r2, 2; and.b32 %r4, %r2, 3;\n\
             mov.u32 %r6, %ctaid.y; shl.b32 %r6, %r6, 3;\n\
             setp.ge.u32 %p0, %r6, %r10; @%p0 bra L_HCD14S_EXIT;\n\
             sub.u32 %r24, %r10, %r6; min.u32 %r24, %r24, 8;\n\
             mov.u32 %r5, %ctaid.x; shl.b32 %r5, %r5, 3;\n\
             setp.ge.u32 %p_inj, %r5, %r11;\n\
             mov.u32 %r31, %ctaid.z;\n\
             shr.u32 %r15, %r12, 12;\n\
             mul.lo.u32 %r25, %r31, %r15;\n\
             add.u32 %r32, %r25, %r15;\n\
             add.u32 %r33, %r11, %r30;\n\
             // 0-bank-conflict SMEM s_x setup (8 rows x 512 f16/bf16 = 8192 B)\n\
             shr.u32 %r34, %r0, 4; and.b32 %r35, %r0, 15;\n\
             setp.lt.u32 %p_ld, %r34, %r24;\n\
             add.u32 %r36, %r6, %r34;\n\
             mul.wide.u32 %rd_xld, %r36, %r12; shl.b32 %r36, %r35, 2; cvt.u64.u32 %rd26, %r36;\n\
             add.u64 %rd_xld, %rd_xld, %rd26; shl.b64 %rd_xld, %rd_xld, 2; add.u64 %rd_xld, %rd0, %rd_xld;\n\
             and.b32 %r36, %r34, 3; shl.b32 %r36, %r36, 1; xor.b32 %r36, %r35, %r36;\n\
             shl.b32 %r34, %r34, 10;\n\
             mov.u64 %rd26, s_x;\n\
             shl.b32 %r35, %r36, 3; add.u32 %r35, %r34, %r35; cvt.u64.u32 %rd27, %r35; add.u64 %rd_sxs0, %rd26, %rd27;\n\
             xor.b32 %r36, %r36, 1; shl.b32 %r35, %r36, 3; add.u32 %r35, %r34, %r35; cvt.u64.u32 %rd27, %r35; add.u64 %rd_sxs1, %rd26, %rd27;\n\
             shl.b32 %r34, %r3, 10; shl.b32 %r35, %r1, 8; add.u32 %r34, %r34, %r35;\n\
             shl.b32 %r35, %r4, 6; add.u32 %r34, %r34, %r35;\n\
             cvt.u64.u32 %rd27, %r34; add.u64 %rd_sx0, %rd26, %rd27;\n\
             and.b32 %r35, %r3, 3; shl.b32 %r35, %r35, 1; shr.u32 %r36, %r4, 1; xor.b32 %r_swz, %r35, %r36;\n\
             mov.b32 %ma1, 0; mov.b32 %ma3, 0;\n\
             mov.f32 %fa0, 0.0; mov.f32 %fa1, 0.0; mov.f32 %fa2, 0.0; mov.f32 %fa3, 0.0;\n\
             @%p_inj bra L_HCD14S_INJ_SETUP;\n\
             add.u32 %r7, %r5, %r3; setp.lt.u32 %p9, %r7, %r11;\n\
             shr.u32 %r14, %r12, 1; shl.b32 %r9, %r1, 6; shl.b32 %r16, %r4, 4; add.u32 %r9, %r9, %r16;\n\
             mul.wide.u32 %rd6, %r7, %r14; cvt.u64.u32 %rd8, %r9; add.u64 %rd6, %rd6, %rd8; add.u64 %rd6, %rd1, %rd6;\n\
             shr.u32 %r13, %r12, 4; shl.b32 %r16, %r1, 3; shl.b32 %r17, %r4, 1; add.u32 %r16, %r16, %r17;\n\
             mul.wide.u32 %rd7, %r7, %r13; cvt.u64.u32 %rd8, %r16; add.u64 %rd7, %rd7, %rd8; add.u64 %rd7, %rd2, %rd7;\n\
         L_HCD14S_NV_KB:\n\
             setp.ge.u32 %p1, %r25, %r32; @%p1 bra L_HCD14S_RED;\n\
             shl.b32 %r28, %r25, 8; cvt.u64.u32 %rd20, %r28; add.u64 %rd20, %rd6, %rd20;\n\
             mov.u32 %rw0, 0; mov.u32 %rw1, 0; mov.u32 %rw2, 0; mov.u32 %rw3, 0;\n\
             @%p9 ld.global.nc.v4.u32 {%rw0, %rw1, %rw2, %rw3}, [%rd20];\n\
             shl.b32 %r28, %r25, 5; cvt.u64.u32 %rd19, %r28; add.u64 %rd19, %rd7, %rd19;\n\
             mov.b16 %hsa, 0;\n\
             @%p9 ld.global.nc.b16 %hsa, [%rd19];\n\
             cvt.u64.u32 %rd24, %r25; shl.b64 %rd24, %rd24, 11; add.u64 %rd24, %rd_xld, %rd24;\n",
    );
    for s in 0..8usize {
        let g_off = s * 256;
        let s_off = s * 128;
        let sptr = if (s & 1) == 0 { "%rd_sxs0" } else { "%rd_sxs1" };
        let _ = writeln!(
            out,
            "    mov.b32 %mb0, 0; mov.b32 %mb1, 0;\n\
             \x20   @%p_ld ld.global.nc.v4.f32 {{%fx0, %fx1, %fx2, %fx3}}, [%rd24 + {g_off}];\n\
             \x20   @%p_ld cvt.rn.f16x2.f32 %mb0, %fx1, %fx0;\n\
             \x20   @%p_ld cvt.rn.f16x2.f32 %mb1, %fx3, %fx2;\n\
             \x20   st.shared.v2.b32 [{sptr} + {s_off}], {{%mb0, %mb1}};"
        );
    }
    out.push_str(
        "    bar.sync 0;\n\
             // @E4M3X2_F16X2 %hsa %sca\n\
             prmt.b32 %sca0, %sca, 0, 0x1010; prmt.b32 %sca1, %sca, 0, 0x3232;\n",
    );
    for sub in 0..8usize {
        let w_idx = sub >> 1;
        let is_hi = (sub & 1) != 0;
        let wa = format!("%rw{w_idx}");
        let sca = if sub < 4 { "%sca0" } else { "%sca1" };
        if is_hi {
            let _ = writeln!(
                out,
                "    shr.u32 %r36, {wa}, 16;\n\
                 \x20   // @SM120_E2M1X4_F16X2 %r36 %ma0 %ma2\n\
                 \x20   mul.rn.f16x2 %ma0, %ma0, {sca}; mul.rn.f16x2 %ma2, %ma2, {sca};"
            );
        } else {
            let _ = writeln!(
                out,
                "    // @SM120_E2M1X4_F16X2 {wa} %ma0 %ma2\n\
                 \x20   mul.rn.f16x2 %ma0, %ma0, {sca}; mul.rn.f16x2 %ma2, %ma2, {sca};"
            );
        }
        let _ = writeln!(
            out,
            "    xor.b32 %r36, %r_swz, {sub}; shl.b32 %r36, %r36, 3; cvt.u64.u32 %rd26, %r36; add.u64 %rd26, %rd_sx0, %rd26;\n\
             \x20   ld.shared.v2.b32 {{%mb0, %mb1}}, [%rd26];\n\
             \x20   mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {{%fa0, %fa1, %fa2, %fa3}}, {{%ma0, %ma1, %ma2, %ma3}}, {{%mb0, %mb1}}, {{%fa0, %fa1, %fa2, %fa3}};"
        );
    }
    out.push_str(
        "    bar.sync 0; add.u32 %r25, %r25, 1; bra L_HCD14S_NV_KB;\n\
         L_HCD14S_INJ_SETUP:\n\
             add.u32 %r7, %r11, %r3;\n\
             setp.lt.u32 %p9, %r3, %r30;\n\
             shl.b32 %r9, %r1, 8; shl.b32 %r16, %r4, 6; add.u32 %r9, %r9, %r16;\n\
             mul.wide.u32 %rd6, %r3, %r12; shl.b64 %rd6, %rd6, 1; cvt.u64.u32 %rd8, %r9; add.u64 %rd6, %rd6, %rd8; add.u64 %rd6, %rd4, %rd6;\n\
         L_HCD14S_BF_KB:\n\
             setp.ge.u32 %p1, %r25, %r32; @%p1 bra L_HCD14S_RED;\n\
             shl.b32 %r28, %r25, 10; cvt.u64.u32 %rd20, %r28; add.u64 %rd20, %rd6, %rd20;\n\
             mov.u32 %rw0, 0; mov.u32 %rw1, 0; mov.u32 %rw2, 0; mov.u32 %rw3, 0;\n\
             mov.u32 %rw4, 0; mov.u32 %rw5, 0; mov.u32 %rw6, 0; mov.u32 %rw7, 0;\n\
             @%p9 ld.global.nc.v4.u32 {%rw0, %rw1, %rw2, %rw3}, [%rd20 +  0];\n\
             @%p9 ld.global.nc.v4.u32 {%rw4, %rw5, %rw6, %rw7}, [%rd20 + 16];\n\
             cvt.u64.u32 %rd24, %r25; shl.b64 %rd24, %rd24, 11; add.u64 %rd24, %rd_xld, %rd24;\n",
    );
    for s in 0..8usize {
        let g_off = s * 256;
        let s_off = s * 128;
        let sptr = if (s & 1) == 0 { "%rd_sxs0" } else { "%rd_sxs1" };
        let _ = writeln!(
            out,
            "    mov.b32 %mb0, 0; mov.b32 %mb1, 0;\n\
             \x20   @%p_ld ld.global.nc.v4.f32 {{%fx0, %fx1, %fx2, %fx3}}, [%rd24 + {g_off}];\n\
             \x20   @%p_ld cvt.rn.bf16x2.f32 %mb0, %fx1, %fx0;\n\
             \x20   @%p_ld cvt.rn.bf16x2.f32 %mb1, %fx3, %fx2;\n\
             \x20   st.shared.v2.b32 [{sptr} + {s_off}], {{%mb0, %mb1}};"
        );
    }
    out.push_str("    bar.sync 0;\n");
    for loc in 0..4usize {
        let r_lo = loc * 2;
        let r_hi = r_lo + 1;
        let _ = writeln!(
            out,
            "    xor.b32 %r36, %r_swz, {loc}; shl.b32 %r36, %r36, 3; cvt.u64.u32 %rd26, %r36; add.u64 %rd26, %rd_sx0, %rd26;\n\
             \x20   ld.shared.v2.b32 {{%mb0, %mb1}}, [%rd26];\n\
             \x20   mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {{%fa0, %fa1, %fa2, %fa3}}, {{%rw{r_lo}, %ma1, %rw{r_hi}, %ma3}}, {{%mb0, %mb1}}, {{%fa0, %fa1, %fa2, %fa3}};"
        );
    }
    out.push_str(
        "    mov.u32 %rw0, 0; mov.u32 %rw1, 0; mov.u32 %rw2, 0; mov.u32 %rw3, 0;\n\
             mov.u32 %rw4, 0; mov.u32 %rw5, 0; mov.u32 %rw6, 0; mov.u32 %rw7, 0;\n\
             @%p9 ld.global.nc.v4.u32 {%rw0, %rw1, %rw2, %rw3}, [%rd20 + 32];\n\
             @%p9 ld.global.nc.v4.u32 {%rw4, %rw5, %rw6, %rw7}, [%rd20 + 48];\n",
    );
    for loc in 0..4usize {
        let sub = 4 + loc;
        let r_lo = loc * 2;
        let r_hi = r_lo + 1;
        let _ = writeln!(
            out,
            "    xor.b32 %r36, %r_swz, {sub}; shl.b32 %r36, %r36, 3; cvt.u64.u32 %rd26, %r36; add.u64 %rd26, %rd_sx0, %rd26;\n\
             \x20   ld.shared.v2.b32 {{%mb0, %mb1}}, [%rd26];\n\
             \x20   mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {{%fa0, %fa1, %fa2, %fa3}}, {{%rw{r_lo}, %ma1, %rw{r_hi}, %ma3}}, {{%mb0, %mb1}}, {{%fa0, %fa1, %fa2, %fa3}};"
        );
    }
    out.push_str(
        "    bar.sync 0; add.u32 %r25, %r25, 1; bra L_HCD14S_BF_KB;\n\
         L_HCD14S_RED:\n\
             mov.u64 %rd8, s_red;\n\
             shl.b32 %r26, %r1, 8; shl.b32 %r27, %r2, 3; add.u32 %r26, %r26, %r27;\n\
             cvt.u64.u32 %rd9, %r26; add.u64 %rd9, %rd8, %rd9;\n\
             st.shared.v2.f32 [%rd9], {%fa0, %fa1};\n\
             bar.sync 0;\n\
             setp.ne.u32 %p2, %r1, 0; @%p2 bra L_HCD14S_EXIT;\n\
             cvt.u64.u32 %rd10, %r27; add.u64 %rd10, %rd8, %rd10;\n",
    );
    emit_sk4_tree_reduce_v2(&mut out, "%rd10", "%fa0", "%fa1");
    out.push_str(
        "    shl.b32 %r28, %r4, 1;\n\
             setp.lt.u32 %p3, %r28, %r24; @!%p3 bra L_HCD14S_EXIT;\n\
             add.u32 %r29, %r6, %r28;\n\
             mul.wide.u32 %rd11, %r29, %r33; cvt.u64.u32 %rd12, %r7; add.u64 %rd11, %rd11, %rd12;\n\
             shl.b64 %rd11, %rd11, 3; cvt.u64.u32 %rd12, %r31; add.u64 %rd11, %rd11, %rd12;\n\
             shl.b64 %rd11, %rd11, 2; add.u64 %rd11, %rd3, %rd11;\n\
             @%p9 st.global.f32 [%rd11], %fa0;\n\
             add.u32 %r28, %r28, 1;\n\
             setp.lt.u32 %p4, %r28, %r24; @!%p4 bra L_HCD14S_EXIT;\n\
             add.u32 %r29, %r6, %r28;\n\
             mul.wide.u32 %rd11, %r29, %r33; cvt.u64.u32 %rd12, %r7; add.u64 %rd11, %rd11, %rd12;\n\
             shl.b64 %rd11, %rd11, 3; cvt.u64.u32 %rd12, %r31; add.u64 %rd11, %rd11, %rd12;\n\
             shl.b64 %rd11, %rd11, 2; add.u64 %rd11, %rd3, %rd11;\n\
             @%p9 st.global.f32 [%rd11], %fa1;\n\
         L_HCD14S_EXIT:\n\
             ret;\n}\n\n",
    );

    // ========================================================================
    // 11. sm120_hc_down_inj_sk8_reduce_post_f32
    //     L2-resident deterministic 8-way binary tree reduce + fused SiLU / 2*sigmoid epilogue.
    //     Grid: (ceil((N + N_inj) / 128), M, 1), Block: 128. 0-ULP BI64!
    // ========================================================================
    out.push_str(
        ".visible .entry sm120_hc_down_inj_sk8_reduce_post_f32(\n\
             .param .u64 p_part,\n\
             .param .f32 p_scale2,\n\
             .param .u64 p_out,\n\
             .param .u64 p_out_inj,\n\
             .param .u32 p_M,\n\
             .param .u32 p_N,\n\
             .param .u32 p_N_inj,\n\
             .param .f32 p_inv_hc\n\
         )\n\
         {\n\
             .reg .pred %p<6>;\n\
             .reg .u32  %r<12>;\n\
             .reg .u64  %rd<10>;\n\
             .reg .f32  %f<10>, %fsc2, %finv, %ft0;\n\
             ld.param.u64 %rd0, [p_part];\n\
             ld.param.f32 %fsc2, [p_scale2];\n\
             ld.param.u64 %rd1, [p_out];\n\
             ld.param.u64 %rd2, [p_out_inj];\n\
             ld.param.u32 %r0, [p_M];\n\
             ld.param.u32 %r1, [p_N];\n\
             ld.param.u32 %r2, [p_N_inj];\n\
             ld.param.f32 %finv, [p_inv_hc];\n\
             mov.u32 %r3, %ctaid.y;\n\
             setp.ge.u32 %p0, %r3, %r0; @%p0 bra L_HCSR_EXIT;\n\
             mov.u32 %r4, %ctaid.x; shl.b32 %r4, %r4, 7; mov.u32 %r5, %tid.x; add.u32 %r4, %r4, %r5;\n\
             add.u32 %r6, %r1, %r2;\n\
             setp.ge.u32 %p1, %r4, %r6; @%p1 bra L_HCSR_EXIT;\n\
             mul.wide.u32 %rd3, %r3, %r6; cvt.u64.u32 %rd4, %r4; add.u64 %rd3, %rd3, %rd4;\n\
             shl.b64 %rd3, %rd3, 5; add.u64 %rd3, %rd0, %rd3;\n\
             ld.global.v4.f32 {%f0, %f1, %f2, %f3}, [%rd3 +  0];\n\
             ld.global.v4.f32 {%f4, %f5, %f6, %f7}, [%rd3 + 16];\n\
             add.rn.f32 %f0, %f0, %f1; add.rn.f32 %f2, %f2, %f3;\n\
             add.rn.f32 %f4, %f4, %f5; add.rn.f32 %f6, %f6, %f7;\n\
             add.rn.f32 %f0, %f0, %f2; add.rn.f32 %f4, %f4, %f6;\n\
             add.rn.f32 %f0, %f0, %f4;\n\
             setp.ge.u32 %p2, %r4, %r1; @%p2 bra L_HCSR_INJ;\n\
             mul.rn.f32 %f0, %f0, %fsc2;\n\
             setp.gt.f32 %p3, %finv, 0.0; @!%p3 bra L_HCSR_STD;\n\
             mul.rn.f32 %f0, %f0, %finv;\n\
             mul.rn.f32 %ft0, %f0, 0fBFB8AA3B; ex2.approx.f32 %ft0, %ft0; add.rn.f32 %ft0, %ft0, 1.0; rcp.rn.f32 %ft0, %ft0;\n\
             mul.rn.f32 %f0, %f0, %ft0;\n\
         L_HCSR_STD:\n\
             mul.wide.u32 %rd5, %r3, %r1; cvt.u64.u32 %rd6, %r4; add.u64 %rd5, %rd5, %rd6;\n\
             shl.b64 %rd5, %rd5, 2; add.u64 %rd5, %rd1, %rd5;\n\
             st.global.f32 [%rd5], %f0;\n\
             ret;\n\
         L_HCSR_INJ:\n\
             sub.u32 %r7, %r4, %r1;\n\
             mul.rn.f32 %f0, %f0, %finv;\n\
             mul.rn.f32 %ft0, %f0, 0fBFB8AA3B; ex2.approx.f32 %ft0, %ft0; add.rn.f32 %ft0, %ft0, 1.0; rcp.rn.f32 %ft0, %ft0;\n\
             add.rn.f32 %f0, %ft0, %ft0;\n\
             mul.wide.u32 %rd5, %r3, %r2; cvt.u64.u32 %rd6, %r7; add.u64 %rd5, %rd5, %rd6;\n\
             shl.b64 %rd5, %rd5, 2; add.u64 %rd5, %rd2, %rd5;\n\
             st.global.f32 [%rd5], %f0;\n\
         L_HCSR_EXIT:\n\
             ret;\n}\n\n",
    );

    out
}

/// Build Blackwell-only (sm_120a / sm_121a, PTX 8.7) 2-stage double-buffered MXF4 MoE prefill kernels
/// (0-ULP bit-identical to `fast5` `mxf4_gu` / `mxf4_down` with 2x wider N-tiles and 1 barrier/K-step).
fn build_mxf4_moe_2s_body() -> String {
    let mut out = String::with_capacity(24 * 1024);

    // ========================================================================
    // 12. sm120_nvfp4_moe_ptrtbl_mxf4_gu_bn64_2s_f32
    //     Grid: (ceil(I/64), active_cap, 1), Block: (256, 1, 1)
    //     2-stage double-buffered SMEM (14 KiB), 1 bar.sync per K=64 step!
    // ========================================================================
    out.push_str(
        "\n// ============================================================================\n\
         // 12. sm120_nvfp4_moe_ptrtbl_mxf4_gu_bn64_2s_f32 (2-stage BN=64, 0-ULP==fast5)\n\
         // ============================================================================\n\
         .visible .entry sm120_nvfp4_moe_ptrtbl_mxf4_gu_bn64_2s_f32(\n\
             .param .u64 p_xb,\n\
             .param .u64 p_xs,\n\
             .param .u64 p_slab,\n\
             .param .u64 p_ptrs,\n\
             .param .u64 p_scale2,\n\
             .param .u64 p_pairs,\n\
             .param .u64 p_cnt,\n\
             .param .u64 p_act,\n\
             .param .u64 p_stride,\n\
             .param .u32 p_off_gw,\n\
             .param .u32 p_off_gs,\n\
             .param .u32 p_off_uw,\n\
             .param .u32 p_off_us,\n\
             .param .u32 p_H,\n\
             .param .u32 p_I,\n\
             .param .u32 p_max_m,\n\
             .param .f32 p_inv_boost\n\
         )\n\
         {\n\
             .shared .align 16 .b8  s_x[4096];\n\
             .shared .align 16 .b8  s_wg[4096];\n\
             .shared .align 16 .b8  s_wu[4096];\n\
             .shared .align 16 .u32 s_xs[128];\n\
             .shared .align 16 .u32 s_wgs[128];\n\
             .shared .align 16 .u32 s_wus[128];\n\
             .shared .align 16 .u32 s_m[64];\n\
             .shared .align 16 .u32 s_orow[64];\n\
             .reg .pred %p<16>, %p_lx, %p_lxs, %p_lw, %p_lws, %p_is_u, %p_do_xs, %p_do_ws, %p_t0, %p_hn, %p_gx, %p_gw, %p_gxs, %p_gws;\n\
             .reg .b32  %a<4>, %b<8>, %sfa, %sfb<4>;\n\
             .reg .u32  %r<48>, %vx<4>, %vw<4>, %vxs, %vws, %r_st, %r_nk;\n\
             .reg .u64  %rd<44>, %rd_bo, %rd_so, %rd_c;\n\
             .reg .f32  %cg<16>, %cu<16>, %fs2g, %fs2u, %finvb, %ft;\n\
             ld.param.u64 %rd5, [p_cnt];\n\
             mov.u32 %r35, %ctaid.y;\n\
             add.u32 %r36, %r35, 256; cvt.u64.u32 %rd30, %r36; shl.b64 %rd30, %rd30, 2; add.u64 %rd30, %rd5, %rd30;\n\
             ld.global.nc.u32 %r37, [%rd30];\n\
             setp.ge.u32 %p0, %r37, 256; @%p0 bra L_GU2S_EXIT;\n\
             cvt.u64.u32 %rd30, %r37; shl.b64 %rd30, %rd30, 2; add.u64 %rd30, %rd5, %rd30;\n\
             ld.global.nc.u32 %r38, [%rd30];\n\
             setp.eq.u32 %p0, %r38, 0; @%p0 bra L_GU2S_EXIT;\n\
             ld.param.u64 %rd0, [p_xb];\n\
             ld.param.u64 %rd1, [p_xs];\n\
             ld.param.u64 %rd31, [p_slab];\n\
             ld.param.u64 %rd34, [p_ptrs];\n\
             ld.param.u64 %rd32, [p_scale2];\n\
             ld.param.u64 %rd33, [p_pairs];\n\
             ld.param.u64 %rd6, [p_act];\n\
             ld.param.u64 %rd29, [p_stride];\n\
             ld.param.u32 %r12, [p_H];\n\
             ld.param.u32 %r11, [p_I];\n\
             ld.param.u32 %r39, [p_max_m];\n\
             ld.param.f32 %finvb, [p_inv_boost];\n\
             setp.ne.u64 %p0, %rd34, 0;\n\
             @%p0 bra L_GU2S_PTRS;\n\
             cvt.u64.u32 %rd30, %r37; mul.lo.u64 %rd30, %rd30, %rd29; add.u64 %rd31, %rd31, %rd30;\n\
             bra L_GU2S_BOK;\n\
         L_GU2S_PTRS:\n\
             cvt.u64.u32 %rd30, %r37; shl.b64 %rd30, %rd30, 3; add.u64 %rd30, %rd34, %rd30;\n\
             ld.global.nc.u64 %rd31, [%rd30];\n\
         L_GU2S_BOK:\n\
             mul.lo.u32 %r40, %r37, 3; cvt.u64.u32 %rd30, %r40; shl.b64 %rd30, %rd30, 2; add.u64 %rd30, %rd32, %rd30;\n\
             ld.global.nc.f32 %fs2g, [%rd30 + 0]; mul.rn.f32 %fs2g, %fs2g, %finvb;\n\
             ld.global.nc.f32 %fs2u, [%rd30 + 4]; mul.rn.f32 %fs2u, %fs2u, %finvb;\n\
             ld.param.u32 %r40, [p_off_gw]; cvt.u64.u32 %rd2, %r40; add.u64 %rd2, %rd31, %rd2;\n\
             ld.param.u32 %r40, [p_off_gs]; cvt.u64.u32 %rd3, %r40; add.u64 %rd3, %rd31, %rd3;\n\
             ld.param.u32 %r40, [p_off_uw]; cvt.u64.u32 %rd4, %r40; add.u64 %rd4, %rd31, %rd4;\n\
             ld.param.u32 %r40, [p_off_us]; cvt.u64.u32 %rd5, %r40; add.u64 %rd5, %rd31, %rd5;\n\
             mul.wide.u32 %rd30, %r37, %r39; shl.b64 %rd30, %rd30, 2; add.u64 %rd33, %rd33, %rd30;\n\
             mov.u32 %r0, %tid.x;\n\
             shr.u32 %r1, %r0, 5;\n\
             and.b32 %r2, %r0, 31;\n\
             shr.u32 %r3, %r2, 2;\n\
             and.b32 %r4, %r2, 3;\n\
             setp.eq.u32 %p_t0, %r4, 0;\n\
             mov.u32 %r5, %ctaid.x; shl.b32 %r5, %r5, 6;\n\
             shr.u32 %r7, %r1, 1; shl.b32 %r7, %r7, 4;\n\
             and.b32 %r8, %r1, 1; shl.b32 %r8, %r8, 5;\n\
             shr.u32 %r13, %r12, 1; shr.u32 %r14, %r12, 4; shr.u32 %r15, %r12, 6;\n\
             setp.ge.u32 %p_is_u, %r0, 128;\n\
             and.b32 %r20, %r0, 127;\n\
             shr.u32 %r22, %r20, 1; and.b32 %r23, %r20, 1; shl.b32 %r23, %r23, 4;\n\
             add.u32 %r18, %r5, %r22; setp.lt.u32 %p_lw, %r18, %r11;\n\
             selp.u64 %rd10, %rd4, %rd2, %p_is_u;\n\
             mul.wide.u32 %rd11, %r18, %r13; cvt.u64.u32 %rd12, %r23; add.u64 %rd11, %rd11, %rd12; add.u64 %rd10, %rd10, %rd11;\n\
             setp.lt.u32 %p2, %r0, 64; setp.ge.u32 %p3, %r0, 192; or.pred %p_do_ws, %p2, %p3;\n\
             and.b32 %r44, %r0, 63;\n\
             add.u32 %r24, %r5, %r44; setp.lt.u32 %p3, %r24, %r11; and.pred %p_lws, %p_do_ws, %p3;\n\
             selp.u64 %rd11, %rd5, %rd3, %p_is_u;\n\
             mul.wide.u32 %rd12, %r24, %r14; add.u64 %rd11, %rd11, %rd12;\n\
             setp.ge.u32 %p2, %r0, 128; setp.lt.u32 %p3, %r0, 192; and.pred %p_do_xs, %p2, %p3;\n\
             mov.u64 %rd13, s_x;  shl.b32 %r25, %r20, 4; cvt.u64.u32 %rd14, %r25; add.u64 %rd14, %rd13, %rd14;\n\
             mov.u64 %rd15, s_xs; shl.b32 %r25, %r44, 2; cvt.u64.u32 %rd16, %r25; add.u64 %rd16, %rd15, %rd16;\n\
             mov.u64 %rd17, s_wg; mov.u64 %rd18, s_wu; selp.u64 %rd19, %rd18, %rd17, %p_is_u;\n\
             shl.b32 %r25, %r20, 4; cvt.u64.u32 %rd12, %r25; add.u64 %rd19, %rd19, %rd12;\n\
             mov.u64 %rd20, s_wgs; mov.u64 %rd21, s_wus; selp.u64 %rd22, %rd21, %rd20, %p_is_u;\n\
             shl.b32 %r25, %r44, 2; cvt.u64.u32 %rd12, %r25; add.u64 %rd22, %rd22, %rd12;\n\
             add.u32 %r24, %r8, %r3; shl.b32 %r25, %r24, 5; shl.b32 %r26, %r4, 2; add.u32 %r25, %r25, %r26;\n\
             cvt.u64.u32 %rd23, %r25; add.u64 %rd23, %rd13, %rd23;\n\
             shl.b32 %r27, %r24, 2; cvt.u64.u32 %rd24, %r27; add.u64 %rd24, %rd15, %rd24;\n\
             add.u32 %r28, %r7, %r3; shl.b32 %r29, %r28, 5; add.u32 %r29, %r29, %r26;\n\
             cvt.u64.u32 %rd25, %r29; add.u64 %rd26, %rd18, %rd25; add.u64 %rd25, %rd17, %rd25;\n\
             add.u32 %r30, %r28, 8; selp.u32 %r31, %r28, %r30, %p_t0; shl.b32 %r31, %r31, 2;\n\
             cvt.u64.u32 %rd27, %r31; add.u64 %rd28, %rd21, %rd27; add.u64 %rd27, %rd20, %rd27;\n\
             mov.u32 %r6, 0;\n\
         L_GU2S_TILE:\n\
             setp.ge.u32 %p0, %r6, %r38; @%p0 bra L_GU2S_EXIT;\n\
             sub.u32 %r10, %r38, %r6; min.u32 %r10, %r10, 64;\n\
             setp.lt.u32 %p0, %r0, %r10;\n\
             @!%p0 bra L_GU2S_META_SYNC;\n\
             add.u32 %r41, %r6, %r0; cvt.u64.u32 %rd30, %r41; shl.b64 %rd30, %rd30, 2; add.u64 %rd30, %rd33, %rd30;\n\
             ld.global.nc.u32 %r42, [%rd30];\n\
             shr.u32 %r43, %r42, 3;\n\
             mov.u64 %rd30, s_m;    cvt.u64.u32 %rd31, %r0; shl.b64 %rd31, %rd31, 2; add.u64 %rd30, %rd30, %rd31; st.shared.u32 [%rd30], %r43;\n\
             mov.u64 %rd30, s_orow; add.u64 %rd30, %rd30, %rd31; st.shared.u32 [%rd30], %r42;\n\
         L_GU2S_META_SYNC:\n\
             bar.sync 0;\n\
             setp.lt.u32 %p2, %r22, %r10; not.pred %p3, %p_is_u; and.pred %p_lx, %p2, %p3;\n\
             mov.u32 %r19, 0;\n\
             mov.u64 %rd30, s_m; cvt.u64.u32 %rd31, %r22; shl.b64 %rd31, %rd31, 2; add.u64 %rd30, %rd30, %rd31;\n\
             @%p_lx ld.shared.u32 %r19, [%rd30];\n\
             mul.wide.u32 %rd7, %r19, %r13; cvt.u64.u32 %rd8, %r23; add.u64 %rd7, %rd7, %rd8; add.u64 %rd7, %rd0, %rd7;\n\
             setp.lt.u32 %p2, %r44, %r10; and.pred %p_lxs, %p_do_xs, %p2;\n\
             mov.u32 %r21, 0;\n\
             mov.u64 %rd30, s_m; cvt.u64.u32 %rd31, %r44; shl.b64 %rd31, %rd31, 2; add.u64 %rd30, %rd30, %rd31;\n\
             @%p_lxs ld.shared.u32 %r21, [%rd30];\n\
             mul.wide.u32 %rd9, %r21, %r14; add.u64 %rd9, %rd1, %rd9;\n",
    );
    for i in 0..16 {
        let _ = writeln!(out, "    mov.f32 %cg{i}, 0.0; mov.f32 %cu{i}, 0.0;");
    }
    out.push_str(
        "    // Prologue: load kb=0 into stage 0\n\
             mov.u32 %vx0, 0; mov.u32 %vx1, 0; mov.u32 %vx2, 0; mov.u32 %vx3, 0;\n\
             @%p_lx ld.global.nc.v4.u32 {%vx0, %vx1, %vx2, %vx3}, [%rd7];\n\
             @!%p_is_u st.shared.v4.u32 [%rd14], {%vx0, %vx1, %vx2, %vx3};\n\
             mov.u32 %vw0, 0; mov.u32 %vw1, 0; mov.u32 %vw2, 0; mov.u32 %vw3, 0;\n\
             @%p_lw ld.global.nc.v4.u32 {%vw0, %vw1, %vw2, %vw3}, [%rd10];\n\
             st.shared.v4.u32 [%rd19], {%vw0, %vw1, %vw2, %vw3};\n\
             mov.u32 %vxs, 0; @%p_lxs ld.global.nc.u32 %vxs, [%rd9];\n\
             @%p_do_xs st.shared.u32 [%rd16], %vxs;\n\
             mov.u32 %vws, 0; @%p_lws ld.global.nc.u32 %vws, [%rd11];\n\
             @%p_do_ws st.shared.u32 [%rd22], %vws;\n\
             bar.sync 0;\n\
             mov.u32 %r32, 0;\n\
             mov.u32 %r_st, 0;\n\
         L_GU2S_KB:\n\
             add.u32 %r_nk, %r32, 1;\n\
             setp.lt.u32 %p_hn, %r_nk, %r15;\n\
             shl.b32 %r33, %r_nk, 5; cvt.u64.u32 %rd12, %r33;\n\
             shl.b32 %r34, %r_nk, 2; cvt.u64.u32 %rd29, %r34;\n\
             and.pred %p_gx, %p_hn, %p_lx;\n\
             and.pred %p_gw, %p_hn, %p_lw;\n\
             and.pred %p_gxs, %p_hn, %p_lxs;\n\
             and.pred %p_gws, %p_hn, %p_lws;\n\
             mov.u32 %vx0, 0; mov.u32 %vx1, 0; mov.u32 %vx2, 0; mov.u32 %vx3, 0;\n\
             add.u64 %rd8, %rd7, %rd12; @%p_gx ld.global.nc.v4.u32 {%vx0, %vx1, %vx2, %vx3}, [%rd8];\n\
             mov.u32 %vw0, 0; mov.u32 %vw1, 0; mov.u32 %vw2, 0; mov.u32 %vw3, 0;\n\
             add.u64 %rd8, %rd10, %rd12; @%p_gw ld.global.nc.v4.u32 {%vw0, %vw1, %vw2, %vw3}, [%rd8];\n\
             mov.u32 %vxs, 0; add.u64 %rd8, %rd9, %rd29; @%p_gxs ld.global.nc.u32 %vxs, [%rd8];\n\
             mov.u32 %vws, 0; add.u64 %rd8, %rd11, %rd29; @%p_gws ld.global.nc.u32 %vws, [%rd8];\n\
             cvt.u64.u32 %rd_bo, %r_st; shl.b64 %rd_bo, %rd_bo, 11;\n\
             cvt.u64.u32 %rd_so, %r_st; shl.b64 %rd_so, %rd_so, 8;\n\
             add.u64 %rd_c, %rd23, %rd_bo;\n\
             add.u64 %rd8,  %rd24, %rd_so;\n",
    );
    for bm in 0..4usize {
        let off_b = bm * 256;
        let off_s = bm * 32;
        let b0 = bm * 2;
        let b1 = b0 + 1;
        let _ = writeln!(
            out,
            "    ld.shared.b32 %b{b0}, [%rd_c + {}]; ld.shared.b32 %b{b1}, [%rd_c + {}];\n\
             \x20   ld.shared.b32 %sfb{bm}, [%rd8 + {off_s}];",
            off_b, off_b + 16
        );
    }
    out.push_str(
        "    add.u64 %rd_c, %rd25, %rd_bo;\n\
             add.u64 %rd8,  %rd27, %rd_so;\n\
             ld.shared.b32 %a0, [%rd_c +   0]; ld.shared.b32 %a2, [%rd_c +  16];\n\
             ld.shared.b32 %a1, [%rd_c + 256]; ld.shared.b32 %a3, [%rd_c + 272];\n\
             ld.shared.b32 %sfa, [%rd8];\n",
    );
    for bm in 0..4usize {
        let c = bm * 4;
        let b0 = bm * 2;
        let b1 = b0 + 1;
        let _ = writeln!(
            out,
            "    mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3\n\
             \x20       {{%cg{}, %cg{}, %cg{}, %cg{}}}, {{%a0, %a1, %a2, %a3}}, {{%b{b0}, %b{b1}}}, {{%cg{}, %cg{}, %cg{}, %cg{}}}, %sfa, {{0, 0}}, %sfb{bm}, {{0, 0}};",
            c, c + 1, c + 2, c + 3, c, c + 1, c + 2, c + 3
        );
    }
    out.push_str(
        "    add.u64 %rd_c, %rd26, %rd_bo;\n\
             add.u64 %rd8,  %rd28, %rd_so;\n\
             ld.shared.b32 %a0, [%rd_c +   0]; ld.shared.b32 %a2, [%rd_c +  16];\n\
             ld.shared.b32 %a1, [%rd_c + 256]; ld.shared.b32 %a3, [%rd_c + 272];\n\
             ld.shared.b32 %sfa, [%rd8];\n",
    );
    for bm in 0..4usize {
        let c = bm * 4;
        let b0 = bm * 2;
        let b1 = b0 + 1;
        let _ = writeln!(
            out,
            "    mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3\n\
             \x20       {{%cu{}, %cu{}, %cu{}, %cu{}}}, {{%a0, %a1, %a2, %a3}}, {{%b{b0}, %b{b1}}}, {{%cu{}, %cu{}, %cu{}, %cu{}}}, %sfa, {{0, 0}}, %sfb{bm}, {{0, 0}};",
            c, c + 1, c + 2, c + 3, c, c + 1, c + 2, c + 3
        );
    }
    out.push_str(
        "    @!%p_hn bra L_GU2S_EPI;\n\
             xor.b32 %r_st, %r_st, 1;\n\
             cvt.u64.u32 %rd_bo, %r_st; shl.b64 %rd_bo, %rd_bo, 11;\n\
             cvt.u64.u32 %rd_so, %r_st; shl.b64 %rd_so, %rd_so, 8;\n\
             add.u64 %rd8, %rd14, %rd_bo; @!%p_is_u st.shared.v4.u32 [%rd8], {%vx0, %vx1, %vx2, %vx3};\n\
             add.u64 %rd8, %rd19, %rd_bo; st.shared.v4.u32 [%rd8], {%vw0, %vw1, %vw2, %vw3};\n\
             add.u64 %rd8, %rd16, %rd_so; @%p_do_xs st.shared.u32 [%rd8], %vxs;\n\
             add.u64 %rd8, %rd22, %rd_so; @%p_do_ws st.shared.u32 [%rd8], %vws;\n\
             bar.sync 0;\n\
             mov.u32 %r32, %r_nk;\n\
             bra L_GU2S_KB;\n\
         L_GU2S_EPI:\n\
             add.u32 %r28, %r5, %r7; add.u32 %r28, %r28, %r3;\n\
             add.u32 %r29, %r28, 8;\n\
             setp.lt.u32 %p4, %r28, %r11;\n\
             setp.lt.u32 %p5, %r29, %r11;\n",
    );
    for bm in 0..4usize {
        let c = bm * 4;
        let m_off = bm * 8;
        for k in 0..4usize {
            let i = c + k;
            let _ = writeln!(
                out,
                "    mul.rn.f32 %cg{i}, %cg{i}, %fs2g; mul.rn.f32 %cu{i}, %cu{i}, %fs2u;\n\
                 \x20   mul.rn.f32 %ft, %cg{i}, 0fBFB8AA3B; ex2.approx.f32 %ft, %ft; add.rn.f32 %ft, %ft, 1.0; rcp.rn.f32 %ft, %ft;\n\
                 \x20   mul.rn.f32 %cg{i}, %cg{i}, %ft; mul.rn.f32 %cg{i}, %cg{i}, %cu{i};"
            );
        }
        let _ = writeln!(
            out,
            "    shl.b32 %r30, %r4, 1; add.u32 %r30, %r30, %r8; add.u32 %r30, %r30, {m_off};\n\
             \x20   setp.lt.u32 %p6, %r30, %r10; @!%p6 bra L_GU2S_E{bm}_R1;\n\
             \x20   mov.u64 %rd30, s_orow; cvt.u64.u32 %rd31, %r30; shl.b64 %rd31, %rd31, 2; add.u64 %rd30, %rd30, %rd31;\n\
             \x20   ld.shared.u32 %r41, [%rd30];\n\
             \x20   mul.wide.u32 %rd30, %r41, %r11; cvt.u64.u32 %rd31, %r28; add.u64 %rd30, %rd30, %rd31;\n\
             \x20   shl.b64 %rd30, %rd30, 2; add.u64 %rd30, %rd6, %rd30;\n\
             \x20   @%p4 st.global.f32 [%rd30 +  0], %cg{c0};\n\
             \x20   @%p5 st.global.f32 [%rd30 + 32], %cg{c2};\n\
             L_GU2S_E{bm}_R1:\n\
             \x20   add.u32 %r30, %r30, 1;\n\
             \x20   setp.lt.u32 %p7, %r30, %r10; @!%p7 bra L_GU2S_E{bm}_DN;\n\
             \x20   mov.u64 %rd30, s_orow; cvt.u64.u32 %rd31, %r30; shl.b64 %rd31, %rd31, 2; add.u64 %rd30, %rd30, %rd31;\n\
             \x20   ld.shared.u32 %r41, [%rd30];\n\
             \x20   mul.wide.u32 %rd30, %r41, %r11; cvt.u64.u32 %rd31, %r28; add.u64 %rd30, %rd30, %rd31;\n\
             \x20   shl.b64 %rd30, %rd30, 2; add.u64 %rd30, %rd6, %rd30;\n\
             \x20   @%p4 st.global.f32 [%rd30 +  0], %cg{c1};\n\
             \x20   @%p5 st.global.f32 [%rd30 + 32], %cg{c3};\n\
             L_GU2S_E{bm}_DN:",
            c0 = c, c1 = c + 1, c2 = c + 2, c3 = c + 3
        );
    }
    out.push_str(
        "    bar.sync 0;\n\
             add.u32 %r6, %r6, 64;\n\
             bra L_GU2S_TILE;\n\
         L_GU2S_EXIT:\n\
             ret;\n\
         }\n",
    );

    // ========================================================================
    // 13. sm120_nvfp4_moe_ptrtbl_mxf4_down_bn128_2s_f32
    //     Grid: (ceil(H/128), active_cap, 1), Block: (256, 1, 1)
    //     2-stage double-buffered SMEM (14 KiB), 1 bar.sync per K=64 step!
    // ========================================================================
    out.push_str(
        "\n// ============================================================================\n\
         // 13. sm120_nvfp4_moe_ptrtbl_mxf4_down_bn128_2s_f32 (2-stage BN=128, 0-ULP==fast5)\n\
         // ============================================================================\n\
         .visible .entry sm120_nvfp4_moe_ptrtbl_mxf4_down_bn128_2s_f32(\n\
             .param .u64 p_ab,\n\
             .param .u64 p_as,\n\
             .param .u64 p_slab,\n\
             .param .u64 p_ptrs,\n\
             .param .u64 p_scale2,\n\
             .param .u64 p_pairs,\n\
             .param .u64 p_wts,\n\
             .param .u64 p_cnt,\n\
             .param .u64 p_tmp,\n\
             .param .u64 p_stride,\n\
             .param .u32 p_off_dw,\n\
             .param .u32 p_off_ds,\n\
             .param .u32 p_H,\n\
             .param .u32 p_I,\n\
             .param .u32 p_max_m,\n\
             .param .f32 p_inv_boost\n\
         )\n\
         {\n\
             .shared .align 16 .b8  s_x[4096];\n\
             .shared .align 16 .b8  s_w[8192];\n\
             .shared .align 16 .u32 s_xs[128];\n\
             .shared .align 16 .u32 s_ws[256];\n\
             .shared .align 16 .u32 s_orow[64];\n\
             .shared .align 16 .f32 s_wt[64];\n\
             .reg .pred %p<16>, %p_lx, %p_lxs, %p_lw, %p_lws, %p_lo, %p_do_xs, %p_t0, %p_hn, %p_gx, %p_gw, %p_gxs, %p_gws;\n\
             .reg .b32  %a<4>, %b<8>, %sfa, %sfb<4>;\n\
             .reg .u32  %r<48>, %vx<4>, %vw<4>, %vxs, %vws, %r_st, %r_nk;\n\
             .reg .u64  %rd<44>, %rd_bx, %rd_bw, %rd_sx, %rd_sw, %rd_c;\n\
             .reg .f32  %c<32>, %fsc2, %finvb, %fwt;\n\
             ld.param.u64 %rd5, [p_cnt];\n\
             mov.u32 %r35, %ctaid.y;\n\
             add.u32 %r36, %r35, 256; cvt.u64.u32 %rd30, %r36; shl.b64 %rd30, %rd30, 2; add.u64 %rd30, %rd5, %rd30;\n\
             ld.global.nc.u32 %r37, [%rd30];\n\
             setp.ge.u32 %p0, %r37, 256; @%p0 bra L_DN2S_EXIT;\n\
             cvt.u64.u32 %rd30, %r37; shl.b64 %rd30, %rd30, 2; add.u64 %rd30, %rd5, %rd30;\n\
             ld.global.nc.u32 %r38, [%rd30];\n\
             setp.eq.u32 %p0, %r38, 0; @%p0 bra L_DN2S_EXIT;\n\
             ld.param.u64 %rd0, [p_ab];\n\
             ld.param.u64 %rd1, [p_as];\n\
             ld.param.u64 %rd31, [p_slab];\n\
             ld.param.u64 %rd34, [p_ptrs];\n\
             ld.param.u64 %rd32, [p_scale2];\n\
             ld.param.u64 %rd33, [p_pairs];\n\
             ld.param.u64 %rd28, [p_wts];\n\
             ld.param.u64 %rd4, [p_tmp];\n\
             ld.param.u64 %rd29, [p_stride];\n\
             ld.param.u32 %r11, [p_H];\n\
             ld.param.u32 %r12, [p_I];\n\
             ld.param.u32 %r39, [p_max_m];\n\
             ld.param.f32 %finvb, [p_inv_boost];\n\
             setp.ne.u64 %p0, %rd34, 0;\n\
             @%p0 bra L_DN2S_PTRS;\n\
             cvt.u64.u32 %rd30, %r37; mul.lo.u64 %rd30, %rd30, %rd29; add.u64 %rd31, %rd31, %rd30;\n\
             bra L_DN2S_BOK;\n\
         L_DN2S_PTRS:\n\
             cvt.u64.u32 %rd30, %r37; shl.b64 %rd30, %rd30, 3; add.u64 %rd30, %rd34, %rd30;\n\
             ld.global.nc.u64 %rd31, [%rd30];\n\
         L_DN2S_BOK:\n\
             mul.lo.u32 %r40, %r37, 3; cvt.u64.u32 %rd30, %r40; shl.b64 %rd30, %rd30, 2; add.u64 %rd30, %rd32, %rd30;\n\
             ld.global.nc.f32 %fsc2, [%rd30 + 8]; mul.rn.f32 %fsc2, %fsc2, %finvb;\n\
             ld.param.u32 %r40, [p_off_dw]; cvt.u64.u32 %rd2, %r40; add.u64 %rd2, %rd31, %rd2;\n\
             ld.param.u32 %r40, [p_off_ds]; cvt.u64.u32 %rd3, %r40; add.u64 %rd3, %rd31, %rd3;\n\
             mul.wide.u32 %rd30, %r37, %r39; shl.b64 %rd30, %rd30, 2;\n\
             add.u64 %rd33, %rd33, %rd30;\n\
             add.u64 %rd28, %rd28, %rd30;\n\
             mov.u32 %r0, %tid.x;\n\
             shr.u32 %r1, %r0, 5;\n\
             and.b32 %r2, %r0, 31;\n\
             shr.u32 %r3, %r2, 2;\n\
             and.b32 %r4, %r2, 3;\n\
             setp.eq.u32 %p_t0, %r4, 0;\n\
             mov.u32 %r5, %ctaid.x; shl.b32 %r5, %r5, 7;\n\
             shr.u32 %r7, %r1, 1; shl.b32 %r7, %r7, 5;\n\
             and.b32 %r8, %r1, 1; shl.b32 %r8, %r8, 5;\n\
             shr.u32 %r13, %r12, 1; shr.u32 %r14, %r12, 4; shr.u32 %r15, %r12, 6;\n\
             shr.u32 %r16, %r0, 1; and.b32 %r17, %r0, 1; shl.b32 %r17, %r17, 4;\n\
             add.u32 %r18, %r5, %r16; setp.lt.u32 %p_lw, %r18, %r11;\n\
             mul.wide.u32 %rd10, %r18, %r13; cvt.u64.u32 %rd12, %r17; add.u64 %rd10, %rd10, %rd12; add.u64 %rd10, %rd2, %rd10;\n\
             setp.lt.u32 %p_lo, %r0, 128;\n\
             add.u32 %r20, %r5, %r0; setp.lt.u32 %p1, %r20, %r11; and.pred %p_lws, %p_lo, %p1;\n\
             mul.wide.u32 %rd11, %r20, %r14; add.u64 %rd11, %rd3, %rd11;\n\
             setp.ge.u32 %p2, %r0, 128; setp.lt.u32 %p3, %r0, 192; and.pred %p_do_xs, %p2, %p3;\n\
             and.b32 %r44, %r0, 63;\n\
             mov.u64 %rd13, s_x;  shl.b32 %r25, %r0, 4; cvt.u64.u32 %rd14, %r25; add.u64 %rd14, %rd13, %rd14;\n\
             mov.u64 %rd15, s_xs; shl.b32 %r25, %r44, 2; cvt.u64.u32 %rd16, %r25; add.u64 %rd16, %rd15, %rd16;\n\
             mov.u64 %rd17, s_w;  shl.b32 %r25, %r0, 4; cvt.u64.u32 %rd18, %r25; add.u64 %rd18, %rd17, %rd18;\n\
             mov.u64 %rd19, s_ws; shl.b32 %r25, %r0, 2; cvt.u64.u32 %rd20, %r25; add.u64 %rd20, %rd19, %rd20;\n\
             add.u32 %r24, %r8, %r3; shl.b32 %r25, %r24, 5; shl.b32 %r26, %r4, 2; add.u32 %r25, %r25, %r26;\n\
             cvt.u64.u32 %rd21, %r25; add.u64 %rd21, %rd13, %rd21;\n\
             shl.b32 %r27, %r24, 2; cvt.u64.u32 %rd22, %r27; add.u64 %rd22, %rd15, %rd22;\n\
             add.u32 %r28, %r7, %r3; shl.b32 %r29, %r28, 5; add.u32 %r29, %r29, %r26;\n\
             cvt.u64.u32 %rd23, %r29; add.u64 %rd23, %rd17, %rd23;\n\
             add.u32 %r30, %r28, 8; selp.u32 %r31, %r28, %r30, %p_t0; shl.b32 %r31, %r31, 2;\n\
             cvt.u64.u32 %rd24, %r31; add.u64 %rd24, %rd19, %rd24;\n\
             mov.u32 %r6, 0;\n\
         L_DN2S_TILE:\n\
             setp.ge.u32 %p0, %r6, %r38; @%p0 bra L_DN2S_EXIT;\n\
             sub.u32 %r10, %r38, %r6; min.u32 %r10, %r10, 64;\n\
             setp.lt.u32 %p0, %r0, %r10; @!%p0 bra L_DN2S_META_SYNC;\n\
             add.u32 %r41, %r6, %r0; cvt.u64.u32 %rd30, %r41; shl.b64 %rd30, %rd30, 2;\n\
             add.u64 %rd31, %rd33, %rd30; ld.global.nc.u32 %r42, [%rd31];\n\
             add.u64 %rd31, %rd28, %rd30; ld.global.nc.f32 %fwt, [%rd31];\n\
             cvt.u64.u32 %rd31, %r0; shl.b64 %rd31, %rd31, 2;\n\
             mov.u64 %rd30, s_orow; add.u64 %rd30, %rd30, %rd31; st.shared.u32 [%rd30], %r42;\n\
             mov.u64 %rd30, s_wt;   add.u64 %rd30, %rd30, %rd31; st.shared.f32 [%rd30], %fwt;\n\
         L_DN2S_META_SYNC:\n\
             bar.sync 0;\n\
             setp.lt.u32 %p2, %r16, %r10; and.pred %p_lx, %p_lo, %p2;\n\
             mov.u32 %r19, 0;\n\
             mov.u64 %rd30, s_orow; cvt.u64.u32 %rd31, %r16; shl.b64 %rd31, %rd31, 2; add.u64 %rd30, %rd30, %rd31;\n\
             @%p_lx ld.shared.u32 %r19, [%rd30];\n\
             mul.wide.u32 %rd7, %r19, %r13; cvt.u64.u32 %rd8, %r17; add.u64 %rd7, %rd7, %rd8; add.u64 %rd7, %rd0, %rd7;\n\
             setp.lt.u32 %p2, %r44, %r10; and.pred %p_lxs, %p_do_xs, %p2;\n\
             mov.u32 %r21, 0;\n\
             mov.u64 %rd30, s_orow; cvt.u64.u32 %rd31, %r44; shl.b64 %rd31, %rd31, 2; add.u64 %rd30, %rd30, %rd31;\n\
             @%p_lxs ld.shared.u32 %r21, [%rd30];\n\
             mul.wide.u32 %rd9, %r21, %r14; add.u64 %rd9, %rd1, %rd9;\n",
    );
    for i in 0..32 {
        let _ = writeln!(out, "    mov.f32 %c{i}, 0.0;");
    }
    out.push_str(
        "    // Prologue: load kb=0 into stage 0\n\
             mov.u32 %vx0, 0; mov.u32 %vx1, 0; mov.u32 %vx2, 0; mov.u32 %vx3, 0;\n\
             @%p_lx ld.global.nc.v4.u32 {%vx0, %vx1, %vx2, %vx3}, [%rd7];\n\
             @%p_lo st.shared.v4.u32 [%rd14], {%vx0, %vx1, %vx2, %vx3};\n\
             mov.u32 %vw0, 0; mov.u32 %vw1, 0; mov.u32 %vw2, 0; mov.u32 %vw3, 0;\n\
             @%p_lw ld.global.nc.v4.u32 {%vw0, %vw1, %vw2, %vw3}, [%rd10];\n\
             st.shared.v4.u32 [%rd18], {%vw0, %vw1, %vw2, %vw3};\n\
             mov.u32 %vxs, 0; @%p_lxs ld.global.nc.u32 %vxs, [%rd9];\n\
             @%p_do_xs st.shared.u32 [%rd16], %vxs;\n\
             mov.u32 %vws, 0; @%p_lws ld.global.nc.u32 %vws, [%rd11];\n\
             @%p_lo st.shared.u32 [%rd20], %vws;\n\
             bar.sync 0;\n\
             mov.u32 %r32, 0;\n\
             mov.u32 %r_st, 0;\n\
         L_DN2S_KB:\n\
             add.u32 %r_nk, %r32, 1;\n\
             setp.lt.u32 %p_hn, %r_nk, %r15;\n\
             shl.b32 %r33, %r_nk, 5; cvt.u64.u32 %rd12, %r33;\n\
             shl.b32 %r34, %r_nk, 2; cvt.u64.u32 %rd29, %r34;\n\
             and.pred %p_gx, %p_hn, %p_lx;\n\
             and.pred %p_gw, %p_hn, %p_lw;\n\
             and.pred %p_gxs, %p_hn, %p_lxs;\n\
             and.pred %p_gws, %p_hn, %p_lws;\n\
             mov.u32 %vx0, 0; mov.u32 %vx1, 0; mov.u32 %vx2, 0; mov.u32 %vx3, 0;\n\
             add.u64 %rd8, %rd7, %rd12; @%p_gx ld.global.nc.v4.u32 {%vx0, %vx1, %vx2, %vx3}, [%rd8];\n\
             mov.u32 %vw0, 0; mov.u32 %vw1, 0; mov.u32 %vw2, 0; mov.u32 %vw3, 0;\n\
             add.u64 %rd8, %rd10, %rd12; @%p_gw ld.global.nc.v4.u32 {%vw0, %vw1, %vw2, %vw3}, [%rd8];\n\
             mov.u32 %vxs, 0; add.u64 %rd8, %rd9, %rd29; @%p_gxs ld.global.nc.u32 %vxs, [%rd8];\n\
             mov.u32 %vws, 0; add.u64 %rd8, %rd11, %rd29; @%p_gws ld.global.nc.u32 %vws, [%rd8];\n\
             cvt.u64.u32 %rd_bx, %r_st; shl.b64 %rd_bx, %rd_bx, 11;\n\
             cvt.u64.u32 %rd_bw, %r_st; shl.b64 %rd_bw, %rd_bw, 12;\n\
             cvt.u64.u32 %rd_sx, %r_st; shl.b64 %rd_sx, %rd_sx, 8;\n\
             cvt.u64.u32 %rd_sw, %r_st; shl.b64 %rd_sw, %rd_sw, 9;\n\
             add.u64 %rd_c, %rd21, %rd_bx;\n\
             add.u64 %rd8,  %rd22, %rd_sx;\n",
    );
    for bm in 0..4usize {
        let off_b = bm * 256;
        let off_s = bm * 32;
        let b0 = bm * 2;
        let b1 = b0 + 1;
        let _ = writeln!(
            out,
            "    ld.shared.b32 %b{b0}, [%rd_c + {}]; ld.shared.b32 %b{b1}, [%rd_c + {}];\n\
             \x20   ld.shared.b32 %sfb{bm}, [%rd8 + {off_s}];",
            off_b, off_b + 16
        );
    }
    out.push_str(
        "    add.u64 %rd_c, %rd23, %rd_bw;\n\
             add.u64 %rd8,  %rd24, %rd_sw;\n",
    );
    for an in 0..2usize {
        let off_a0 = an * 512;
        let off_a1 = off_a0 + 256;
        let off_sa = an * 64;
        let _ = writeln!(
            out,
            "    ld.shared.b32 %a0, [%rd_c + {}]; ld.shared.b32 %a2, [%rd_c + {}];\n\
             \x20   ld.shared.b32 %a1, [%rd_c + {}]; ld.shared.b32 %a3, [%rd_c + {}];\n\
             \x20   ld.shared.b32 %sfa, [%rd8 + {off_sa}];",
            off_a0, off_a0 + 16, off_a1, off_a1 + 16
        );
        for bm in 0..4usize {
            let c = (an * 4 + bm) * 4;
            let b0 = bm * 2;
            let b1 = b0 + 1;
            let _ = writeln!(
                out,
                "    mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3\n\
                 \x20       {{%c{}, %c{}, %c{}, %c{}}}, {{%a0, %a1, %a2, %a3}}, {{%b{b0}, %b{b1}}}, {{%c{}, %c{}, %c{}, %c{}}}, %sfa, {{0, 0}}, %sfb{bm}, {{0, 0}};",
                c, c + 1, c + 2, c + 3, c, c + 1, c + 2, c + 3
            );
        }
    }
    out.push_str(
        "    @!%p_hn bra L_DN2S_EPI;\n\
             xor.b32 %r_st, %r_st, 1;\n\
             cvt.u64.u32 %rd_bx, %r_st; shl.b64 %rd_bx, %rd_bx, 11;\n\
             cvt.u64.u32 %rd_bw, %r_st; shl.b64 %rd_bw, %rd_bw, 12;\n\
             cvt.u64.u32 %rd_sx, %r_st; shl.b64 %rd_sx, %rd_sx, 8;\n\
             cvt.u64.u32 %rd_sw, %r_st; shl.b64 %rd_sw, %rd_sw, 9;\n\
             add.u64 %rd8, %rd14, %rd_bx; @%p_lo st.shared.v4.u32 [%rd8], {%vx0, %vx1, %vx2, %vx3};\n\
             add.u64 %rd8, %rd18, %rd_bw; st.shared.v4.u32 [%rd8], {%vw0, %vw1, %vw2, %vw3};\n\
             add.u64 %rd8, %rd16, %rd_sx; @%p_do_xs st.shared.u32 [%rd8], %vxs;\n\
             add.u64 %rd8, %rd20, %rd_sw; @%p_lo st.shared.u32 [%rd8], %vws;\n\
             bar.sync 0;\n\
             mov.u32 %r32, %r_nk;\n\
             bra L_DN2S_KB;\n\
         L_DN2S_EPI:\n",
    );
    for an in 0..2usize {
        let n_off = an * 16;
        let _ = writeln!(
            out,
            "    add.u32 %r28, %r5, %r7; add.u32 %r28, %r28, %r3; add.u32 %r28, %r28, {n_off};\n\
             \x20   add.u32 %r29, %r28, 8;\n\
             \x20   setp.lt.u32 %p4, %r28, %r11;\n\
             \x20   setp.lt.u32 %p5, %r29, %r11;"
        );
        for bm in 0..4usize {
            let c = (an * 4 + bm) * 4;
            let m_off = bm * 8;
            let lbl = format!("DN2S_{an}_{bm}");
            let _ = writeln!(
                out,
                "    shl.b32 %r30, %r4, 1; add.u32 %r30, %r30, %r8; add.u32 %r30, %r30, {m_off};\n\
                 \x20   setp.lt.u32 %p6, %r30, %r10; @!%p6 bra L_{lbl}_R1;\n\
                 \x20   cvt.u64.u32 %rd31, %r30; shl.b64 %rd31, %rd31, 2;\n\
                 \x20   mov.u64 %rd30, s_orow; add.u64 %rd30, %rd30, %rd31; ld.shared.u32 %r41, [%rd30];\n\
                 \x20   mov.u64 %rd30, s_wt;   add.u64 %rd30, %rd30, %rd31; ld.shared.f32 %fwt, [%rd30];\n\
                 \x20   mul.rn.f32 %fwt, %fwt, %fsc2;\n\
                 \x20   mul.rn.f32 %c{c0}, %c{c0}, %fwt; mul.rn.f32 %c{c2}, %c{c2}, %fwt;\n\
                 \x20   mul.wide.u32 %rd30, %r41, %r11; cvt.u64.u32 %rd31, %r28; add.u64 %rd30, %rd30, %rd31;\n\
                 \x20   shl.b64 %rd30, %rd30, 2; add.u64 %rd30, %rd4, %rd30;\n\
                 \x20   @%p4 st.global.f32 [%rd30 +  0], %c{c0};\n\
                 \x20   @%p5 st.global.f32 [%rd30 + 32], %c{c2};\n\
                 L_{lbl}_R1:\n\
                 \x20   add.u32 %r30, %r30, 1;\n\
                 \x20   setp.lt.u32 %p7, %r30, %r10; @!%p7 bra L_{lbl}_DN;\n\
                 \x20   cvt.u64.u32 %rd31, %r30; shl.b64 %rd31, %rd31, 2;\n\
                 \x20   mov.u64 %rd30, s_orow; add.u64 %rd30, %rd30, %rd31; ld.shared.u32 %r41, [%rd30];\n\
                 \x20   mov.u64 %rd30, s_wt;   add.u64 %rd30, %rd30, %rd31; ld.shared.f32 %fwt, [%rd30];\n\
                 \x20   mul.rn.f32 %fwt, %fwt, %fsc2;\n\
                 \x20   mul.rn.f32 %c{c1}, %c{c1}, %fwt; mul.rn.f32 %c{c3}, %c{c3}, %fwt;\n\
                 \x20   mul.wide.u32 %rd30, %r41, %r11; cvt.u64.u32 %rd31, %r28; add.u64 %rd30, %rd30, %rd31;\n\
                 \x20   shl.b64 %rd30, %rd30, 2; add.u64 %rd30, %rd4, %rd30;\n\
                 \x20   @%p4 st.global.f32 [%rd30 +  0], %c{c1};\n\
                 \x20   @%p5 st.global.f32 [%rd30 + 32], %c{c3};\n\
                 L_{lbl}_DN:",
                c0 = c, c1 = c + 1, c2 = c + 2, c3 = c + 3
            );
        }
    }
    out.push_str(
        "    bar.sync 0;\n\
             add.u32 %r6, %r6, 64;\n\
             bra L_DN2S_TILE;\n\
         L_DN2S_EXIT:\n\
             ret;\n\
         }\n",
    );

    // ========================================================================
    // 14 & 15. Compact-tiled zero-straggler variants of Kernels 12 & 13
    //     Reads p_cnt[768] = total_tiles, p_cnt[1024 + ctaid.y] = (e << 16) | tile_idx.
    //     Each CTA executes exactly one M=64 tile (0-ULP identical to Kernels 12 & 13 / fast5!).
    // ========================================================================
    let tiled_body = out
        .replace(
            "sm120_nvfp4_moe_ptrtbl_mxf4_gu_bn64_2s_f32",
            "sm120_nvfp4_moe_ptrtbl_mxf4_gu_bn64_2s_tiled_f32",
        )
        .replace(
            "sm120_nvfp4_moe_ptrtbl_mxf4_down_bn128_2s_f32",
            "sm120_nvfp4_moe_ptrtbl_mxf4_down_bn128_2s_tiled_f32",
        )
        .replace(
            "add.u32 %r36, %r35, 256; cvt.u64.u32 %rd30, %r36; shl.b64 %rd30, %rd30, 2; add.u64 %rd30, %rd5, %rd30;\n\
             ld.global.nc.u32 %r37, [%rd30];\n\
             setp.ge.u32 %p0, %r37, 256; @%p0 bra L_GU2S_EXIT;\n\
             cvt.u64.u32 %rd30, %r37; shl.b64 %rd30, %rd30, 2; add.u64 %rd30, %rd5, %rd30;\n\
             ld.global.nc.u32 %r38, [%rd30];\n\
             setp.eq.u32 %p0, %r38, 0; @%p0 bra L_GU2S_EXIT;",
            "ld.global.nc.u32 %r36, [%rd5 + 3072];\n\
             setp.ge.u32 %p0, %r35, %r36; @%p0 bra L_GU2S_EXIT;\n\
             add.u32 %r36, %r35, 1024; cvt.u64.u32 %rd30, %r36; shl.b64 %rd30, %rd30, 2; add.u64 %rd30, %rd5, %rd30;\n\
             ld.global.nc.u32 %r36, [%rd30];\n\
             shr.u32 %r37, %r36, 16;\n\
             and.b32 %r6, %r36, 65535; shl.b32 %r6, %r6, 6;\n\
             cvt.u64.u32 %rd30, %r37; shl.b64 %rd30, %rd30, 2; add.u64 %rd30, %rd5, %rd30;\n\
             ld.global.nc.u32 %r38, [%rd30];\n\
             setp.ge.u32 %p0, %r6, %r38; @%p0 bra L_GU2S_EXIT;",
        )
        .replace(
            "add.u32 %r36, %r35, 256; cvt.u64.u32 %rd30, %r36; shl.b64 %rd30, %rd30, 2; add.u64 %rd30, %rd5, %rd30;\n\
             ld.global.nc.u32 %r37, [%rd30];\n\
             setp.ge.u32 %p0, %r37, 256; @%p0 bra L_DN2S_EXIT;\n\
             cvt.u64.u32 %rd30, %r37; shl.b64 %rd30, %rd30, 2; add.u64 %rd30, %rd5, %rd30;\n\
             ld.global.nc.u32 %r38, [%rd30];\n\
             setp.eq.u32 %p0, %r38, 0; @%p0 bra L_DN2S_EXIT;",
            "ld.global.nc.u32 %r36, [%rd5 + 3072];\n\
             setp.ge.u32 %p0, %r35, %r36; @%p0 bra L_DN2S_EXIT;\n\
             add.u32 %r36, %r35, 1024; cvt.u64.u32 %rd30, %r36; shl.b64 %rd30, %rd30, 2; add.u64 %rd30, %rd5, %rd30;\n\
             ld.global.nc.u32 %r36, [%rd30];\n\
             shr.u32 %r37, %r36, 16;\n\
             and.b32 %r6, %r36, 65535; shl.b32 %r6, %r6, 6;\n\
             cvt.u64.u32 %rd30, %r37; shl.b64 %rd30, %rd30, 2; add.u64 %rd30, %rd5, %rd30;\n\
             ld.global.nc.u32 %r38, [%rd30];\n\
             setp.ge.u32 %p0, %r6, %r38; @%p0 bra L_DN2S_EXIT;",
        )
        .replace("mov.u32 %r6, 0;\nL_GU2S_TILE:", "L_GU2S_TILE:")
        .replace("mov.u32 %r6, 0;\nL_DN2S_TILE:", "L_DN2S_TILE:")
        .replace("    bar.sync 0;\nadd.u32 %r6, %r6, 64;\nbra L_GU2S_TILE;", "")
        .replace("    bar.sync 0;\nadd.u32 %r6, %r6, 64;\nbra L_DN2S_TILE;", "")
        .replace("L_GU2S_", "L_GU2ST_")
        .replace("L_DN2S_", "L_DN2ST_");
    debug_assert!(tiled_body.contains("sm120_nvfp4_moe_ptrtbl_mxf4_gu_bn64_2s_tiled_f32"));
    debug_assert!(tiled_body.contains("sm120_nvfp4_moe_ptrtbl_mxf4_down_bn128_2s_tiled_f32"));
    debug_assert!(tiled_body.contains("[%rd5 + 3072]"));
    debug_assert!(!tiled_body.contains("bra L_GU2ST_TILE"));
    debug_assert!(!tiled_body.contains("bra L_DN2ST_TILE"));
    out.push_str(&tiled_body);

    out
}

/// Build SM89+ / SM120a / SM121a 8-warp cooperative-SMEM BQ=8 BKV=16 dense causal FP8-KV FlashAttention.
/// 0-ULP identical per query to `q4_hmma_qsa_gqa_prefill_bq1_bkv16_fp8kv` for pos < 2048,
/// with 8x fewer KV global/L2 loads and 8x fewer FP8->FP16 V conversions!
fn build_sm89_bq8_fp8kv_body() -> String {
    let mut out = String::with_capacity(28 * 1024);
    out.push_str(
        "\n// ============================================================================\n\
         // 16. sm120_hmma_gqa_flash_prefill_bq8_bkv16_fp8kv (8-warp BQ=8, 0-ULP==bq1)\n\
         //     Grid: (ceil(M/8), 2, 1), Block: (256, 1, 1), Static SMEM: 16,768 B.\n\
         // ============================================================================\n\
         .visible .entry sm120_hmma_gqa_flash_prefill_bq8_bkv16_fp8kv(\n\
             .param .u64 p_q,\n\
             .param .u64 p_gate,\n\
             .param .u64 p_k_cache_fp8,\n\
             .param .u64 p_v_cache_fp8,\n\
             .param .u64 p_k_scale,\n\
             .param .u64 p_v_scale,\n\
             .param .u64 p_out,\n\
             .param .u64 p_pos_ptr,\n\
             .param .u32 p_m,\n\
             .param .u64 p_slot_bt\n\
         )\n\
         {\n\
             .shared .align 16 .b8  s_k[4096];\n\
             .shared .align 16 .b8  s_vt[10240];\n\
             .shared .align 16 .b8  s_p[2048];\n\
             .shared .align 16 .f32 s_ks[16];\n\
             .shared .align 16 .f32 s_vs[16];\n\
             .shared .align 16 .f32 s_qs[64];\n\
             .reg .pred %p<12>, %p_pg, %p_gate, %p_act, %p_vc0, %p_kvv;\n\
             .reg .b16  %he<4>;\n\
             .reg .b32  %qb<16>, %ka<4>, %pb<2>, %hb<8>;\n\
             .reg .u32  %r<36>, %r_tid, %r_w, %r_m, %r_seq, %r_maxkv, %r_kvb, %r_nval, %r_vr, %r_vc;\n\
             .reg .u32  %r_lk0, %r_lk1, %r_lk2, %r_lk3;\n\
             .reg .u64  %rd<20>, %rd_bt, %rd_kbase, %rd_vbase, %rd_ks, %rd_vs, %rd_out, %rd_gate;\n\
             .reg .u64  %rd_sk_w, %rd_svt_wr, %rd_sp_wr, %rd_sp_rd, %rd_svt_rd0, %rd_svt_rd1;\n\
             .reg .f32  %fo<64>, %fs<4>, %fx<8>, %fa<2>, %fm0, %fm1, %fl0, %fl1, %fqs0, %fqs1;\n\
             ld.param.u64 %rd0,     [p_q];\n\
             ld.param.u64 %rd_gate, [p_gate];\n\
             ld.param.u64 %rd2,     [p_k_cache_fp8];\n\
             ld.param.u64 %rd3,     [p_v_cache_fp8];\n\
             ld.param.u64 %rd_ks,   [p_k_scale];\n\
             ld.param.u64 %rd_vs,   [p_v_scale];\n\
             ld.param.u64 %rd_out,  [p_out];\n\
             ld.param.u64 %rd6,     [p_pos_ptr];\n\
             ld.param.u32 %r_m,     [p_m];\n\
             ld.param.u64 %rd_bt,   [p_slot_bt];\n\
             setp.ne.u64 %p_pg,   %rd_bt,   0;\n\
             setp.ne.u64 %p_gate, %rd_gate, 0;\n\
             mov.u32 %r_tid, %tid.x;\n\
             shr.u32 %r_w, %r_tid, 5;\n\
             and.b32 %r0,  %r_tid, 31;\n\
             shr.u32 %r1,  %r0, 2;\n\
             and.b32 %r2,  %r0, 3;\n\
             and.b32 %r3,  %r0, 7;\n\
             shr.u32 %r4,  %r0, 3;\n\
             shr.u32 %r_vr, %r_tid, 4;\n\
             and.b32 %r_vc, %r_tid, 15;\n\
             setp.eq.u32 %p_vc0, %r_vc, 0;\n\
             mov.u32 %r5, %ctaid.x; shl.b32 %r5, %r5, 3;\n\
             mov.u32 %r6, %ctaid.y;\n\
             add.u32 %r7, %r5, %r_w;\n\
             setp.lt.u32 %p_act, %r7, %r_m;\n\
             ld.global.u32 %r8, [%rd6];\n\
             add.u32 %r_seq, %r8, %r7; add.u32 %r_seq, %r_seq, 1;\n\
             add.u32 %r9, %r5, 7; sub.u32 %r10, %r_m, 1; min.u32 %r9, %r9, %r10;\n\
             add.u32 %r_maxkv, %r8, %r9; add.u32 %r_maxkv, %r_maxkv, 1;\n\
             // 1. Load & quantize Q[8 heads, 256 dims] per active warp into %qb0..15 + s_qs[w*8..+7]\n\
             @!%p_act bra L_BQ8_Q_DONE;\n\
             shl.b32 %r14, %r6, 3; add.u32 %r14, %r14, %r1;\n\
             shl.b32 %r15, %r7, 12; shl.b32 %r14, %r14, 8; add.u32 %r15, %r15, %r14;\n\
             shl.b32 %r16, %r2, 2; add.u32 %r15, %r15, %r16;\n\
             cvt.u64.u32 %rd8, %r15; shl.b64 %rd8, %rd8, 2; add.u64 %rd8, %rd0, %rd8;\n\
             mov.f32 %fa0, 0.0; mov.u32 %r17, 0; mov.u64 %rd9, %rd8;\n\
         L_BQ8_QAMAX:\n\
             ld.global.v4.f32 {%fx0,%fx1,%fx2,%fx3}, [%rd9];\n\
             abs.f32 %fx0,%fx0; abs.f32 %fx1,%fx1; abs.f32 %fx2,%fx2; abs.f32 %fx3,%fx3;\n\
             max.f32 %fx0,%fx0,%fx1; max.f32 %fx2,%fx2,%fx3; max.f32 %fx0,%fx0,%fx2;\n\
             max.f32 %fa0,%fa0,%fx0;\n\
             add.u64 %rd9, %rd9, 64; add.u32 %r17, %r17, 1; setp.lt.u32 %p0, %r17, 16; @%p0 bra L_BQ8_QAMAX;\n\
             shfl.sync.bfly.b32 %fa1, %fa0, 2, 0x1f, 0xffffffff; max.f32 %fa0, %fa0, %fa1;\n\
             shfl.sync.bfly.b32 %fa1, %fa0, 1, 0x1f, 0xffffffff; max.f32 %fa0, %fa0, %fa1;\n\
             mul.rn.f32 %fa1, %fa0, 0f3B124925; mul.rn.f32 %fa1, %fa1, 0f3D800000;\n\
             mov.u64 %rd10, s_qs; shl.b32 %r18, %r_w, 5; cvt.u64.u32 %rd11, %r18; add.u64 %rd10, %rd10, %rd11;\n\
             setp.eq.u32 %p0, %r2, 0;\n\
             @%p0 cvt.u64.u32 %rd11, %r1; @%p0 shl.b64 %rd11, %rd11, 2; @%p0 add.u64 %rd11, %rd10, %rd11; @%p0 st.shared.f32 [%rd11], %fa1;\n\
             setp.gt.f32 %p0, %fa0, 0.0; div.rn.f32 %fa1, 0f43E00000, %fa0; selp.f32 %fa1, %fa1, 0.0, %p0;\n",
    );
    for q in 0..16usize {
        let off = q * 64;
        let _ = writeln!(
            out,
            "    ld.global.v4.f32 {{%fx0,%fx1,%fx2,%fx3}}, [%rd8 + {off}]; mul.rn.f32 %fx0,%fx0,%fa1; mul.rn.f32 %fx1,%fx1,%fa1; mul.rn.f32 %fx2,%fx2,%fa1; mul.rn.f32 %fx3,%fx3,%fa1; cvt.rn.satfinite.e4m3x2.f32 %he0,%fx1,%fx0; cvt.rn.satfinite.e4m3x2.f32 %he1,%fx3,%fx2; mov.b32 %qb{q}, {{%he0,%he1}};"
        );
    }
    out.push_str(
        "    bar.warp.sync 0xffffffff;\n\
             shl.b32 %r14, %r2, 3; cvt.u64.u32 %rd11, %r14; add.u64 %rd11, %rd10, %rd11;\n\
             ld.shared.f32 %fqs0, [%rd11 + 0];\n\
             ld.shared.f32 %fqs1, [%rd11 + 4];\n\
         L_BQ8_Q_DONE:\n\
             // 2. Precompute cooperative KV loader pointers & per-warp SMEM offsets\n\
             shl.b32 %r14, %r6, 8; shl.b32 %r15, %r_vc, 4; add.u32 %r14, %r14, %r15;\n\
             cvt.u64.u32 %rd10, %r14;\n\
             add.u64 %rd_kbase, %rd2, %rd10;\n\
             add.u64 %rd_vbase, %rd3, %rd10;\n\
             // s_k swizzled write offset: (half_k<<11) + (vr_hi<<10) + (vr_lo<<7) + ((c8_k ^ vr_lo)<<4)\n\
             shr.u32 %r14, %r_vc, 3; shl.b32 %r14, %r14, 11;\n\
             shr.u32 %r15, %r_vr, 3; shl.b32 %r15, %r15, 10; add.u32 %r14, %r14, %r15;\n\
             and.b32 %r16, %r_vr, 7; shl.b32 %r17, %r16, 7; add.u32 %r14, %r14, %r17;\n\
             and.b32 %r18, %r_vc, 7; xor.b32 %r18, %r18, %r16; shl.b32 %r18, %r18, 4; add.u32 %r14, %r14, %r18;\n\
             mov.u64 %rd_sk_w, s_k; cvt.u64.u32 %rd10, %r14; add.u64 %rd_sk_w, %rd_sk_w, %rd10;\n\
             // s_vt write offset: chunk*1280 + vr*80 + half*32\n\
             shr.u32 %r14, %r_vc, 1; mul.lo.u32 %r14, %r14, 1280;\n\
             mul.lo.u32 %r15, %r_vr, 80; add.u32 %r14, %r14, %r15;\n\
             and.b32 %r16, %r_vc, 1; shl.b32 %r16, %r16, 5; add.u32 %r14, %r14, %r16;\n\
             mov.u64 %rd_svt_wr, s_vt; cvt.u64.u32 %rd10, %r14; add.u64 %rd_svt_wr, %rd_svt_wr, %rd10;\n\
             // ldmatrix.x4 K read offsets %r_lk0..3 (identical to bq1)\n\
             and.b32 %r14, %r4, 1; shl.b32 %r14, %r14, 3; or.b32 %r14, %r14, %r3;\n\
             shl.b32 %r15, %r14, 7; shr.u32 %r16, %r4, 1;\n\
             xor.b32 %r17, %r16, %r3; shl.b32 %r17, %r17, 4; add.u32 %r_lk0, %r15, %r17;\n\
             or.b32  %r18, %r16, 2; xor.b32 %r17, %r18, %r3; shl.b32 %r17, %r17, 4; add.u32 %r_lk1, %r15, %r17;\n\
             or.b32  %r18, %r16, 4; xor.b32 %r17, %r18, %r3; shl.b32 %r17, %r17, 4; add.u32 %r_lk2, %r15, %r17;\n\
             or.b32  %r18, %r16, 6; xor.b32 %r17, %r18, %r3; shl.b32 %r17, %r17, 4; add.u32 %r_lk3, %r15, %r17;\n\
             // Per-warp s_p[w * 256]\n\
             mov.u64 %rd10, s_p; shl.b32 %r14, %r_w, 8; cvt.u64.u32 %rd11, %r14; add.u64 %rd10, %rd10, %rd11;\n\
             shl.b32 %r14, %r1, 4; shl.b32 %r15, %r2, 2; add.u32 %r14, %r14, %r15;\n\
             cvt.u64.u32 %rd11, %r14; add.u64 %rd_sp_wr, %rd10, %rd11;\n\
             and.b32 %r14, %r0, 15; shl.b32 %r14, %r14, 4;\n\
             cvt.u64.u32 %rd11, %r14; add.u64 %rd_sp_rd, %rd10, %rd11;\n\
             // ldmatrix.x4.trans V read base offsets within each 1280 B chunk\n\
             mov.u64 %rd10, s_vt;\n\
             shr.u32 %r16, %r4, 1; shl.b32 %r16, %r16, 3; or.b32 %r16, %r16, %r3;\n\
             and.b32 %r17, %r4, 1; shl.b32 %r17, %r17, 4;\n\
             mul.lo.u32 %r16, %r16, 80; add.u32 %r16, %r16, %r17;\n\
             cvt.u64.u32 %rd11, %r16; add.u64 %rd_svt_rd0, %rd10, %rd11;\n\
             add.u64 %rd_svt_rd1, %rd_svt_rd0, 32;\n\
             mov.f32 %fm0, 0fF149F2CA; mov.f32 %fm1, 0fF149F2CA;\n\
             mov.f32 %fl0, 0.0;        mov.f32 %fl1, 0.0;\n",
    );
    for i in 0..64usize {
        let _ = writeln!(out, "    mov.f32 %fo{i}, 0.0;");
    }
    out.push_str(
        "    mov.u32 %r_kvb, 0;\n\
         L_BQ8_LOOP:\n\
             setp.ge.u32 %p0, %r_kvb, %r_maxkv; @%p0 bra L_BQ8_EPILOGUE;\n\
             // Cooperative 256-thread load of K[16,256] + V[16,256]->FP16 s_vt + ks/vs[16]\n\
             // All 16 keys of kv_base..kv_base+15 share one 64-token KV page!\n\
             mov.u32 %r20, %r_kvb;\n\
             @!%p_pg bra L_BQ8_PB_OK;\n\
             shr.u32 %r21, %r_kvb, 6; and.b32 %r22, %r_kvb, 63;\n\
             cvt.u64.u32 %rd10, %r21; shl.b64 %rd10, %rd10, 2; add.u64 %rd10, %rd_bt, %rd10;\n\
             ld.global.nc.u32 %r21, [%rd10];\n\
             shl.b32 %r21, %r21, 6; add.u32 %r20, %r21, %r22;\n\
         L_BQ8_PB_OK:\n\
             add.u32 %r23, %r_kvb, %r_vr;\n\
             setp.lt.u32 %p_kvv, %r23, %r_maxkv;\n\
             add.u32 %r24, %r20, %r_vr; selp.u32 %r24, %r24, 0, %p_kvv;\n\
             cvt.u64.u32 %rd10, %r24; shl.b64 %rd10, %rd10, 9;\n\
             add.u64 %rd11, %rd_kbase, %rd10;\n\
             add.u64 %rd12, %rd_vbase, %rd10;\n\
             mov.u32 %ka0, 0; mov.u32 %ka1, 0; mov.u32 %ka2, 0; mov.u32 %ka3, 0;\n\
             @%p_kvv ld.global.nc.v4.b32 {%ka0,%ka1,%ka2,%ka3}, [%rd11];\n\
             st.shared.v4.b32 [%rd_sk_w], {%ka0,%ka1,%ka2,%ka3};\n\
             mov.u32 %ka0, 0; mov.u32 %ka1, 0; mov.u32 %ka2, 0; mov.u32 %ka3, 0;\n\
             @%p_kvv ld.global.nc.v4.b32 {%ka0,%ka1,%ka2,%ka3}, [%rd12];\n\
             mov.b32 {%he0,%he1}, %ka0; cvt.rn.f16x2.e4m3x2 %hb0, %he0; cvt.rn.f16x2.e4m3x2 %hb1, %he1;\n\
             mov.b32 {%he0,%he1}, %ka1; cvt.rn.f16x2.e4m3x2 %hb2, %he0; cvt.rn.f16x2.e4m3x2 %hb3, %he1;\n\
             mov.b32 {%he0,%he1}, %ka2; cvt.rn.f16x2.e4m3x2 %hb4, %he0; cvt.rn.f16x2.e4m3x2 %hb5, %he1;\n\
             mov.b32 {%he0,%he1}, %ka3; cvt.rn.f16x2.e4m3x2 %hb6, %he0; cvt.rn.f16x2.e4m3x2 %hb7, %he1;\n\
             st.shared.v4.b32 [%rd_svt_wr +  0], {%hb0,%hb1,%hb2,%hb3};\n\
             st.shared.v4.b32 [%rd_svt_wr + 16], {%hb4,%hb5,%hb6,%hb7};\n\
             @!%p_vc0 bra L_BQ8_SC_DONE;\n\
             mov.f32 %fx0, 0.0; mov.f32 %fx1, 0.0;\n\
             shl.b32 %r25, %r24, 1; add.u32 %r25, %r25, %r6;\n\
             cvt.u64.u32 %rd13, %r25; shl.b64 %rd13, %rd13, 2;\n\
             add.u64 %rd14, %rd_ks, %rd13; @%p_kvv ld.global.nc.f32 %fx0, [%rd14];\n\
             add.u64 %rd15, %rd_vs, %rd13; @%p_kvv ld.global.nc.f32 %fx1, [%rd15];\n\
             cvt.u64.u32 %rd13, %r_vr; shl.b64 %rd13, %rd13, 2;\n\
             mov.u64 %rd14, s_ks; add.u64 %rd14, %rd14, %rd13; st.shared.f32 [%rd14], %fx0;\n\
             mov.u64 %rd15, s_vs; add.u64 %rd15, %rd15, %rd13; st.shared.f32 [%rd15], %fx1;\n\
         L_BQ8_SC_DONE:\n\
             bar.sync 0;\n\
             // Per-warp compute (uniform across all 32 lanes of warp w)\n\
             @!%p_act bra L_BQ8_NEXT;\n\
             setp.ge.u32 %p0, %r_kvb, %r_seq; @%p0 bra L_BQ8_NEXT;\n\
             sub.u32 %r_nval, %r_seq, %r_kvb; min.u32 %r_nval, %r_nval, 16;\n\
             mov.u64 %rd12, s_k;\n\
             mov.f32 %fs0, 0.0; mov.f32 %fs1, 0.0; mov.f32 %fs2, 0.0; mov.f32 %fs3, 0.0;\n\
             cvt.u64.u32 %rd10, %r_lk0; add.u64 %rd10, %rd12, %rd10;\n\
             ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%ka0,%ka1,%ka2,%ka3}, [%rd10 +    0];\n\
             mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%fs0,%fs1,%fs2,%fs3}, {%ka0,%ka1,%ka2,%ka3}, {%qb0,  %qb1},  {%fs0,%fs1,%fs2,%fs3};\n\
             ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%ka0,%ka1,%ka2,%ka3}, [%rd10 + 2048];\n\
             mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%fs0,%fs1,%fs2,%fs3}, {%ka0,%ka1,%ka2,%ka3}, {%qb8,  %qb9},  {%fs0,%fs1,%fs2,%fs3};\n\
             cvt.u64.u32 %rd10, %r_lk1; add.u64 %rd10, %rd12, %rd10;\n\
             ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%ka0,%ka1,%ka2,%ka3}, [%rd10 +    0];\n\
             mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%fs0,%fs1,%fs2,%fs3}, {%ka0,%ka1,%ka2,%ka3}, {%qb2,  %qb3},  {%fs0,%fs1,%fs2,%fs3};\n\
             ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%ka0,%ka1,%ka2,%ka3}, [%rd10 + 2048];\n\
             mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%fs0,%fs1,%fs2,%fs3}, {%ka0,%ka1,%ka2,%ka3}, {%qb10, %qb11}, {%fs0,%fs1,%fs2,%fs3};\n\
             cvt.u64.u32 %rd10, %r_lk2; add.u64 %rd10, %rd12, %rd10;\n\
             ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%ka0,%ka1,%ka2,%ka3}, [%rd10 +    0];\n\
             mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%fs0,%fs1,%fs2,%fs3}, {%ka0,%ka1,%ka2,%ka3}, {%qb4,  %qb5},  {%fs0,%fs1,%fs2,%fs3};\n\
             ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%ka0,%ka1,%ka2,%ka3}, [%rd10 + 2048];\n\
             mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%fs0,%fs1,%fs2,%fs3}, {%ka0,%ka1,%ka2,%ka3}, {%qb12, %qb13}, {%fs0,%fs1,%fs2,%fs3};\n\
             cvt.u64.u32 %rd10, %r_lk3; add.u64 %rd10, %rd12, %rd10;\n\
             ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%ka0,%ka1,%ka2,%ka3}, [%rd10 +    0];\n\
             mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%fs0,%fs1,%fs2,%fs3}, {%ka0,%ka1,%ka2,%ka3}, {%qb6,  %qb7},  {%fs0,%fs1,%fs2,%fs3};\n\
             ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%ka0,%ka1,%ka2,%ka3}, [%rd10 + 2048];\n\
             mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%fs0,%fs1,%fs2,%fs3}, {%ka0,%ka1,%ka2,%ka3}, {%qb14, %qb15}, {%fs0,%fs1,%fs2,%fs3};\n\
             shl.b32 %r14, %r1, 2; cvt.u64.u32 %rd10, %r14;\n\
             mov.u64 %rd15, s_ks; add.u64 %rd11, %rd15, %rd10;\n\
             ld.shared.f32 %fx0, [%rd11 +  0]; ld.shared.f32 %fx1, [%rd11 + 32];\n\
             mul.rn.f32 %fx2, %fqs0, %fx0; mul.rn.f32 %fx3, %fqs1, %fx0;\n\
             mul.rn.f32 %fs0, %fs0, %fx2;  mul.rn.f32 %fs1, %fs1, %fx3;\n\
             mul.rn.f32 %fx2, %fqs0, %fx1; mul.rn.f32 %fx3, %fqs1, %fx1;\n\
             mul.rn.f32 %fs2, %fs2, %fx2;  mul.rn.f32 %fs3, %fs3, %fx3;\n\
             setp.lt.u32 %p2, %r1, %r_nval; add.u32 %r15, %r1, 8; setp.lt.u32 %p3, %r15, %r_nval;\n\
             mov.f32 %fx7, 0fF149F2CA;\n\
             selp.f32 %fs0, %fs0, %fx7, %p2; selp.f32 %fs1, %fs1, %fx7, %p2;\n\
             selp.f32 %fs2, %fs2, %fx7, %p3; selp.f32 %fs3, %fs3, %fx7, %p3;\n\
             max.f32 %fx0, %fs0, %fs2;\n\
             shfl.sync.bfly.b32 %fx1, %fx0, 16, 0x1f, 0xffffffff; max.f32 %fx0, %fx0, %fx1;\n\
             shfl.sync.bfly.b32 %fx1, %fx0,  8, 0x1f, 0xffffffff; max.f32 %fx0, %fx0, %fx1;\n\
             shfl.sync.bfly.b32 %fx1, %fx0,  4, 0x1f, 0xffffffff; max.f32 %fx0, %fx0, %fx1;\n\
             max.f32 %fx2, %fm0, %fx0; setp.le.f32 %p4, %fx2, 0fEF9A209B;\n\
             sub.rn.f32 %fx4, %fm0, %fx2; mul.rn.f32 %fx4, %fx4, 0f3FB8AA3B; ex2.approx.f32 %fx4, %fx4; selp.f32 %fx4, 1.0, %fx4, %p4; mov.f32 %fm0, %fx2;\n\
             max.f32 %fx0, %fs1, %fs3;\n\
             shfl.sync.bfly.b32 %fx1, %fx0, 16, 0x1f, 0xffffffff; max.f32 %fx0, %fx0, %fx1;\n\
             shfl.sync.bfly.b32 %fx1, %fx0,  8, 0x1f, 0xffffffff; max.f32 %fx0, %fx0, %fx1;\n\
             shfl.sync.bfly.b32 %fx1, %fx0,  4, 0x1f, 0xffffffff; max.f32 %fx0, %fx0, %fx1;\n\
             max.f32 %fx3, %fm1, %fx0; setp.le.f32 %p5, %fx3, 0fEF9A209B;\n\
             sub.rn.f32 %fx5, %fm1, %fx3; mul.rn.f32 %fx5, %fx5, 0f3FB8AA3B; ex2.approx.f32 %fx5, %fx5; selp.f32 %fx5, 1.0, %fx5, %p5; mov.f32 %fm1, %fx3;\n\
             sub.rn.f32 %fs0, %fs0, %fm0; mul.rn.f32 %fs0, %fs0, 0f3FB8AA3B; ex2.approx.f32 %fs0, %fs0; selp.f32 %fs0, %fs0, 0.0, %p2; selp.f32 %fs0, 0.0, %fs0, %p4;\n\
             sub.rn.f32 %fs2, %fs2, %fm0; mul.rn.f32 %fs2, %fs2, 0f3FB8AA3B; ex2.approx.f32 %fs2, %fs2; selp.f32 %fs2, %fs2, 0.0, %p3; selp.f32 %fs2, 0.0, %fs2, %p4;\n\
             sub.rn.f32 %fs1, %fs1, %fm1; mul.rn.f32 %fs1, %fs1, 0f3FB8AA3B; ex2.approx.f32 %fs1, %fs1; selp.f32 %fs1, %fs1, 0.0, %p2; selp.f32 %fs1, 0.0, %fs1, %p5;\n\
             sub.rn.f32 %fs3, %fs3, %fm1; mul.rn.f32 %fs3, %fs3, 0f3FB8AA3B; ex2.approx.f32 %fs3, %fs3; selp.f32 %fs3, %fs3, 0.0, %p3; selp.f32 %fs3, 0.0, %fs3, %p5;\n\
             add.rn.f32 %fx0, %fs0, %fs2;\n\
             shfl.sync.bfly.b32 %fx1, %fx0, 16, 0x1f, 0xffffffff; add.rn.f32 %fx0, %fx0, %fx1;\n\
             shfl.sync.bfly.b32 %fx1, %fx0,  8, 0x1f, 0xffffffff; add.rn.f32 %fx0, %fx0, %fx1;\n\
             shfl.sync.bfly.b32 %fx1, %fx0,  4, 0x1f, 0xffffffff; add.rn.f32 %fx0, %fx0, %fx1;\n\
             fma.rn.f32 %fl0, %fl0, %fx4, %fx0;\n\
             add.rn.f32 %fx0, %fs1, %fs3;\n\
             shfl.sync.bfly.b32 %fx1, %fx0, 16, 0x1f, 0xffffffff; add.rn.f32 %fx0, %fx0, %fx1;\n\
             shfl.sync.bfly.b32 %fx1, %fx0,  8, 0x1f, 0xffffffff; add.rn.f32 %fx0, %fx0, %fx1;\n\
             shfl.sync.bfly.b32 %fx1, %fx0,  4, 0x1f, 0xffffffff; add.rn.f32 %fx0, %fx0, %fx1;\n\
             fma.rn.f32 %fl1, %fl1, %fx5, %fx0;\n\
             mov.u64 %rd16, s_vs; add.u64 %rd11, %rd16, %rd10;\n\
             ld.shared.f32 %fx0, [%rd11 +  0]; mul.rn.f32 %fx0, %fx0, 0f42800000;\n\
             ld.shared.f32 %fx1, [%rd11 + 32]; mul.rn.f32 %fx1, %fx1, 0f42800000;\n\
             mul.rn.f32 %fs0, %fs0, %fx0; mul.rn.f32 %fs1, %fs1, %fx0; cvt.rn.f16x2.f32 %hb0, %fs1, %fs0;\n\
             mul.rn.f32 %fs2, %fs2, %fx1; mul.rn.f32 %fs3, %fs3, %fx1; cvt.rn.f16x2.f32 %hb1, %fs3, %fs2;\n\
             st.shared.b32 [%rd_sp_wr +   0], %hb0;\n\
             st.shared.b32 [%rd_sp_wr + 128], %hb1;\n\
             bar.warp.sync 0xffffffff;\n\
             ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%pb0, %pb1}, [%rd_sp_rd];\n\
             setp.eq.f32 %p0, %fx4, 1.0; vote.sync.all.pred %p0, %p0, 0xffffffff; @%p0 bra L_BQ8_SKO0;\n",
    );
    for i in (0..64usize).step_by(2) {
        let _ = writeln!(out, "    mul.rn.f32 %fo{i}, %fo{i}, %fx4;");
    }
    out.push_str(
        "L_BQ8_SKO0:\n\
             setp.eq.f32 %p1, %fx5, 1.0; vote.sync.all.pred %p1, %p1, 0xffffffff; @%p1 bra L_BQ8_SKO1;\n",
    );
    for i in (1..64usize).step_by(2) {
        let _ = writeln!(out, "    mul.rn.f32 %fo{i}, %fo{i}, %fx5;");
    }
    out.push_str("L_BQ8_SKO1:\n");
    for ch in 0..8usize {
        let off = ch * 1280;
        let f = ch * 8;
        let _ = writeln!(
            out,
            "    ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {{%ka0,%ka1,%ka2,%ka3}}, [%rd_svt_rd0 + {off}];\n\
             \x20   mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {{%fo{},%fo{},%fo{},%fo{}}}, {{%ka0,%ka1,%ka2,%ka3}}, {{%pb0,%pb1}}, {{%fo{},%fo{},%fo{},%fo{}}};\n\
             \x20   ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {{%ka0,%ka1,%ka2,%ka3}}, [%rd_svt_rd1 + {off}];\n\
             \x20   mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {{%fo{},%fo{},%fo{},%fo{}}}, {{%ka0,%ka1,%ka2,%ka3}}, {{%pb0,%pb1}}, {{%fo{},%fo{},%fo{},%fo{}}};",
            f, f+1, f+2, f+3, f, f+1, f+2, f+3,
            f+4, f+5, f+6, f+7, f+4, f+5, f+6, f+7
        );
    }
    out.push_str(
        "L_BQ8_NEXT:\n\
             bar.sync 0;\n\
             add.u32 %r_kvb, %r_kvb, 16;\n\
             bra L_BQ8_LOOP;\n\
         L_BQ8_EPILOGUE:\n\
             @!%p_act bra L_BQ8_EXIT;\n\
             rcp.approx.f32 %fx0, %fl0; mul.rn.f32 %fx0, %fx0, 0f3C800000;\n\
             rcp.approx.f32 %fx1, %fl1; mul.rn.f32 %fx1, %fx1, 0f3C800000;\n\
             shl.b32 %r14, %r6, 3; shl.b32 %r15, %r2, 1; add.u32 %r14, %r14, %r15;\n\
             shl.b32 %r15, %r7, 12; shl.b32 %r14, %r14, 8; add.u32 %r15, %r15, %r14; add.u32 %r15, %r15, %r1;\n\
             cvt.u64.u32 %rd10, %r15; shl.b64 %rd10, %rd10, 2;\n\
             add.u64 %rd11, %rd_out,  %rd10;\n\
             add.u64 %rd12, %rd_gate, %rd10;\n\
             @!%p_gate bra L_BQ8_PLAIN;\n",
    );
    for tile in 0..16usize {
        let f = tile * 4;
        let b0 = tile * 64;
        let b2 = b0 + 32;
        let _ = writeln!(
            out,
            "    ld.global.f32 %fx2, [%rd12 + {}]; mul.rn.f32 %fx2,%fx2,0fBFB8AA3B; ex2.approx.f32 %fx2,%fx2; add.rn.f32 %fx2,%fx2,1.0; rcp.approx.f32 %fx2,%fx2; mul.rn.f32 %fo{},%fo{},%fx0; mul.rn.f32 %fo{},%fo{},%fx2; st.global.f32 [%rd11 + {}], %fo{};\n\
             \x20   ld.global.f32 %fx2, [%rd12 + {}]; mul.rn.f32 %fx2,%fx2,0fBFB8AA3B; ex2.approx.f32 %fx2,%fx2; add.rn.f32 %fx2,%fx2,1.0; rcp.approx.f32 %fx2,%fx2; mul.rn.f32 %fo{},%fo{},%fx1; mul.rn.f32 %fo{},%fo{},%fx2; st.global.f32 [%rd11 + {}], %fo{};\n\
             \x20   ld.global.f32 %fx2, [%rd12 + {}]; mul.rn.f32 %fx2,%fx2,0fBFB8AA3B; ex2.approx.f32 %fx2,%fx2; add.rn.f32 %fx2,%fx2,1.0; rcp.approx.f32 %fx2,%fx2; mul.rn.f32 %fo{},%fo{},%fx0; mul.rn.f32 %fo{},%fo{},%fx2; st.global.f32 [%rd11 + {}], %fo{};\n\
             \x20   ld.global.f32 %fx2, [%rd12 + {}]; mul.rn.f32 %fx2,%fx2,0fBFB8AA3B; ex2.approx.f32 %fx2,%fx2; add.rn.f32 %fx2,%fx2,1.0; rcp.approx.f32 %fx2,%fx2; mul.rn.f32 %fo{},%fo{},%fx1; mul.rn.f32 %fo{},%fo{},%fx2; st.global.f32 [%rd11 + {}], %fo{};",
            b0, f, f, f, f, b0, f,
            b0 + 1024, f+1, f+1, f+1, f+1, b0 + 1024, f+1,
            b2, f+2, f+2, f+2, f+2, b2, f+2,
            b2 + 1024, f+3, f+3, f+3, f+3, b2 + 1024, f+3
        );
    }
    out.push_str("    bra L_BQ8_EXIT;\nL_BQ8_PLAIN:\n");
    for tile in 0..16usize {
        let f = tile * 4;
        let b0 = tile * 64;
        let b2 = b0 + 32;
        let _ = writeln!(
            out,
            "    mul.rn.f32 %fo{},%fo{},%fx0; st.global.f32 [%rd11 + {}], %fo{};\n\
             \x20   mul.rn.f32 %fo{},%fo{},%fx1; st.global.f32 [%rd11 + {}], %fo{};\n\
             \x20   mul.rn.f32 %fo{},%fo{},%fx0; st.global.f32 [%rd11 + {}], %fo{};\n\
             \x20   mul.rn.f32 %fo{},%fo{},%fx1; st.global.f32 [%rd11 + {}], %fo{};",
            f, f, b0, f,
            f+1, f+1, b0 + 1024, f+1,
            f+2, f+2, b2, f+2,
            f+3, f+3, b2 + 1024, f+3
        );
    }
    out.push_str("L_BQ8_EXIT:\n    ret;\n}\n");
    out
}

/// Build standalone SM89+ (`sm_89` Ada / `sm_120` Blackwell) PTX for BQ=8 dense FP8-KV FlashAttention.
pub fn build_sm89_fp8kv_ptx() -> String {
    let body = build_sm89_bq8_fp8kv_body();
    let mut out = String::with_capacity(body.len() + 128);
    out.push_str(".version 8.4\n.target sm_89\n.address_size 64\n\n");
    out.push_str(&body);
    out
}

/// Build native Blackwell (`sm_120a` / `sm_121a`, PTX 8.7) PTX using hardware `cvt.rn.f16x2.e2m1x2` & `e4m3x2`.
pub fn build_native_blackwell_ptx(target_arch: &str) -> String {
    let raw = build_body();
    let mxf4_moe = build_mxf4_moe_2s_body();
    let bq8_fp8kv = build_sm89_bq8_fp8kv_body();
    let mut out = String::with_capacity(raw.len() + mxf4_moe.len() + bq8_fp8kv.len() + 8192);
    let _ = writeln!(out, ".version 8.7\n.target {target_arch}\n.address_size 64\n");
    for line in raw.lines() {
        let trim = line.trim();
        if let Some(rest) = trim.strip_prefix("// @E4M3X2_F16X2 ") {
            let t: Vec<&str> = rest.split_whitespace().collect();
            debug_assert_eq!(t.len(), 2);
            let _ = writeln!(out, "    cvt.rn.f16x2.e4m3x2 {}, {};", t[1], t[0]);
            continue;
        }
        if let Some(rest) = trim.strip_prefix("// @SM120_E2M1X4_F16X2 ") {
            let t: Vec<&str> = rest.split_whitespace().collect();
            debug_assert_eq!(t.len(), 3);
            let (src, dlo, dhi) = (t[0], t[1], t[2]);
            let _ = writeln!(
                out,
                "    {{\n\
                 \x20       .reg .b8 %_b0, %_b1, %_b2, %_b3;\n\
                 \x20       mov.b32 {{%_b0, %_b1, %_b2, %_b3}}, {src};\n\
                 \x20       cvt.rn.f16x2.e2m1x2 {dlo}, %_b0;\n\
                 \x20       cvt.rn.f16x2.e2m1x2 {dhi}, %_b1;\n\
                 \x20   }}"
            );
            continue;
        }
        out.push_str(line);
        out.push('\n');
    }
    out.push_str(&mxf4_moe);
    out.push_str(&bq8_fp8kv);
    out
}

/// Build portable SM80+ (`sm_80`/`sm_86`/`sm_89`/`sm_90`/`sm_120`) PTX using fast bitwise `prmt` FP4/E4M3 unpack.
pub fn build_portable_ptx(cc_major: u32, cc_minor: u32) -> String {
    let raw = build_body();
    let mut pre = String::with_capacity(raw.len() + 8192);
    pre.push_str(".version 8.0\n.target sm_80\n.address_size 64\n\n");
    for line in raw.lines() {
        let trim = line.trim();
        if let Some(rest) = trim.strip_prefix("// @SM120_E2M1X4_F16X2 ") {
            let t: Vec<&str> = rest.split_whitespace().collect();
            debug_assert_eq!(t.len(), 3);
            let _ = writeln!(
                pre,
                "    // @E2M1X4_F16X2 {} {} {} %rt0 %rt1 %rt2",
                t[0], t[1], t[2]
            );
            continue;
        }
        pre.push_str(line);
        pre.push('\n');
    }
    crate::build_sm80_safe_fp8_fp4_ptx(&pre, cc_major, cc_minor)
}
