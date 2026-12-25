//! Hand-crafted NVIDIA PTX 8.0 Kernels for **ExLlamaV3 `mul1` (`0x83DCD12D`)** & **DeepSeek-V4.1-Flash-1017**
//! (`ptx_exl3.rs`) - Zero `nvcc`, Zero CUDA SDK, Native Blackwell SM120 / Hopper / Ada / Ampere JIT!
//!
//! Kernels included:
//! 1. `exl3_had128_scale_f32`       - Warp-level 128-pt Fast Walsh-Hadamard Transform (`H_128 / sqrt(128)`)
//!                                    with fused FP16 pre-scale (`suh`) or post-scale (`svh`).
//! 2. `exl3_mul1_gemv_k1_f32`       - Direct register-fused `mul1` (`0x83DCD12D` + `dp4a.u32.u32` + `fma.rn.f16`)
//!                                    16x16 trellis GEMV (`M = 1`) for ALL integer `1..8` & half-integer `1.5/2.5/3.5` bpw!
//! 3. `exl3_mul1_gemm_batch_f32`    - Direct register-fused `mul1` batched GEMM (`M = 1..=8`, weight-reuse across M!).
//! 4. `dsv41_mhc_collapse_rmsnorm_f32` - 4-stream mHC collapse + RMSNorm (`eps = 1e-20`).
//! 5. `dsv41_mhc_post_f32`          - 4-stream mHC doubly-stochastic Sinkhorn post-update.
//! 6. `dsv41_rope_tail_f32`         - Adjacent-pair forward & inverse RoPE on the last `rd=64` dims of `[M, H, hd]`.
//! 7. `dsv41_mqa_sparse_attn_f32`   - 64-head / 1-KV (`K=V`, `hd=512`) online-softmax attention with learned `attn_sink`,
//!                                    sliding-window ring + selected `CSA2` compressed keys!
//! 8. `dsv41_swiglu_clamped_f32`    - Clamped SwiGLU (`min(g, limit) * sigmoid(min(g, limit)) * clamp(u, -limit, limit)`).
//! 9. `dsv41_engram_gate_f32`       - 4-stream Engram RMS-normalized dot-product gate (`sigmoid(sign(d)*sqrt(|d|))`).
//! 10. `f16_gemv_f32` & `f32_gemv_f32` - Fast coalesced GEMVs for `gate.weight`, `hc_*_fn`, `idx_proj`, `markov_head`.

pub const COCOON_NV_EXL3_PTX: &str = r#"
.version 8.0
.target sm_80
.address_size 64

// ============================================================================
// 1. exl3_had128_scale_f32: grid_x = batch_m * (dim / 128), block_x = 32
//    mode == 0: out = H_128(scale_f16 * in) / sqrt(128)
//    mode == 1: out = scale_f16 * (H_128(in) / sqrt(128))
// ============================================================================
.visible .entry exl3_had128_scale_f32(
    .param .u64 p_in,
    .param .u64 p_out,
    .param .u64 p_scale_f16,
    .param .u32 p_chunks_per_row,
    .param .u32 p_mode
)
{
    .reg .pred %p<4>;
    .reg .u16 %rs<4>;
    .reg .f16 %h<4>;
    .reg .u32 %r<16>;
    .reg .u64 %rd<10>;
    .reg .f32 %f<24>;

    ld.param.u64 %rd0, [p_in];
    ld.param.u64 %rd1, [p_out];
    ld.param.u64 %rd2, [p_scale_f16];
    ld.param.u32 %r0, [p_chunks_per_row];
    ld.param.u32 %r1, [p_mode];

    mov.u32 %r2, %ctaid.x;
    mov.u32 %r3, %tid.x;          // lane 0..31
    div.u32 %r4, %r2, %r0;        // row = cta / chunks_per_row
    rem.u32 %r5, %r2, %r0;        // chunk = cta % chunks_per_row

    // col_base = chunk * 128 + lane * 4
    shl.b32 %r6, %r5, 7;
    shl.b32 %r7, %r3, 2;
    add.u32 %r8, %r6, %r7;        // col_base

    // global float offset = (row * chunks_per_row * 128 + col_base) * 4
    mul.lo.u32 %r9, %r4, %r0;
    shl.b32 %r9, %r9, 7;
    add.u32 %r9, %r9, %r8;
    cvt.u64.u32 %rd3, %r9;
    shl.b64 %rd3, %rd3, 2;
    add.u64 %rd4, %rd0, %rd3;     // in_ptr
    add.u64 %rd5, %rd1, %rd3;     // out_ptr

    // scale_f16 offset = col_base * 2
    cvt.u64.u32 %rd6, %r8;
    shl.b64 %rd6, %rd6, 1;
    add.u64 %rd7, %rd2, %rd6;

    ld.global.nc.v4.f32 {%f0, %f1, %f2, %f3}, [%rd4];
    ld.global.nc.v2.u32 {%r10, %r11}, [%rd7];

    cvt.u16.u32 %rs0, %r10;
    shr.u32 %r12, %r10, 16; cvt.u16.u32 %rs1, %r12;
    cvt.u16.u32 %rs2, %r11;
    shr.u32 %r13, %r11, 16; cvt.u16.u32 %rs3, %r13;
    mov.b16 %h0, %rs0; cvt.f32.f16 %f4, %h0;
    mov.b16 %h1, %rs1; cvt.f32.f16 %f5, %h1;
    mov.b16 %h2, %rs2; cvt.f32.f16 %f6, %h2;
    mov.b16 %h3, %rs3; cvt.f32.f16 %f7, %h3;

    setp.eq.u32 %p0, %r1, 0;
    @!%p0 bra L_HAD_NO_PRE;
    mul.f32 %f0, %f0, %f4;
    mul.f32 %f1, %f1, %f5;
    mul.f32 %f2, %f2, %f6;
    mul.f32 %f3, %f3, %f7;

L_HAD_NO_PRE:
    // 4-element Sylvester butterfly
    add.f32 %f8, %f0, %f1;
    sub.f32 %f9, %f0, %f1;
    add.f32 %f10, %f2, %f3;
    sub.f32 %f11, %f2, %f3;
    add.f32 %f0, %f8, %f10;
    add.f32 %f1, %f9, %f11;
    sub.f32 %f2, %f8, %f10;
    sub.f32 %f3, %f9, %f11;

    // 32-element warp-shuffle Hadamard (strides 1, 2, 4, 8, 16)
    // Stride 1
    shfl.sync.bfly.b32 %f12, %f0, 1, 0x1f, 0xffffffff;
    shfl.sync.bfly.b32 %f13, %f1, 1, 0x1f, 0xffffffff;
    shfl.sync.bfly.b32 %f14, %f2, 1, 0x1f, 0xffffffff;
    shfl.sync.bfly.b32 %f15, %f3, 1, 0x1f, 0xffffffff;
    and.b32 %r14, %r3, 1; setp.ne.u32 %p1, %r14, 0;
    @%p1 neg.f32 %f0, %f0; @%p1 neg.f32 %f1, %f1; @%p1 neg.f32 %f2, %f2; @%p1 neg.f32 %f3, %f3;
    add.f32 %f0, %f0, %f12; add.f32 %f1, %f1, %f13; add.f32 %f2, %f2, %f14; add.f32 %f3, %f3, %f15;

    // Stride 2
    shfl.sync.bfly.b32 %f12, %f0, 2, 0x1f, 0xffffffff;
    shfl.sync.bfly.b32 %f13, %f1, 2, 0x1f, 0xffffffff;
    shfl.sync.bfly.b32 %f14, %f2, 2, 0x1f, 0xffffffff;
    shfl.sync.bfly.b32 %f15, %f3, 2, 0x1f, 0xffffffff;
    and.b32 %r14, %r3, 2; setp.ne.u32 %p1, %r14, 0;
    @%p1 neg.f32 %f0, %f0; @%p1 neg.f32 %f1, %f1; @%p1 neg.f32 %f2, %f2; @%p1 neg.f32 %f3, %f3;
    add.f32 %f0, %f0, %f12; add.f32 %f1, %f1, %f13; add.f32 %f2, %f2, %f14; add.f32 %f3, %f3, %f15;

    // Stride 4
    shfl.sync.bfly.b32 %f12, %f0, 4, 0x1f, 0xffffffff;
    shfl.sync.bfly.b32 %f13, %f1, 4, 0x1f, 0xffffffff;
    shfl.sync.bfly.b32 %f14, %f2, 4, 0x1f, 0xffffffff;
    shfl.sync.bfly.b32 %f15, %f3, 4, 0x1f, 0xffffffff;
    and.b32 %r14, %r3, 4; setp.ne.u32 %p1, %r14, 0;
    @%p1 neg.f32 %f0, %f0; @%p1 neg.f32 %f1, %f1; @%p1 neg.f32 %f2, %f2; @%p1 neg.f32 %f3, %f3;
    add.f32 %f0, %f0, %f12; add.f32 %f1, %f1, %f13; add.f32 %f2, %f2, %f14; add.f32 %f3, %f3, %f15;

    // Stride 8
    shfl.sync.bfly.b32 %f12, %f0, 8, 0x1f, 0xffffffff;
    shfl.sync.bfly.b32 %f13, %f1, 8, 0x1f, 0xffffffff;
    shfl.sync.bfly.b32 %f14, %f2, 8, 0x1f, 0xffffffff;
    shfl.sync.bfly.b32 %f15, %f3, 8, 0x1f, 0xffffffff;
    and.b32 %r14, %r3, 8; setp.ne.u32 %p1, %r14, 0;
    @%p1 neg.f32 %f0, %f0; @%p1 neg.f32 %f1, %f1; @%p1 neg.f32 %f2, %f2; @%p1 neg.f32 %f3, %f3;
    add.f32 %f0, %f0, %f12; add.f32 %f1, %f1, %f13; add.f32 %f2, %f2, %f14; add.f32 %f3, %f3, %f15;

    // Stride 16
    shfl.sync.bfly.b32 %f12, %f0, 16, 0x1f, 0xffffffff;
    shfl.sync.bfly.b32 %f13, %f1, 16, 0x1f, 0xffffffff;
    shfl.sync.bfly.b32 %f14, %f2, 16, 0x1f, 0xffffffff;
    shfl.sync.bfly.b32 %f15, %f3, 16, 0x1f, 0xffffffff;
    and.b32 %r14, %r3, 16; setp.ne.u32 %p1, %r14, 0;
    @%p1 neg.f32 %f0, %f0; @%p1 neg.f32 %f1, %f1; @%p1 neg.f32 %f2, %f2; @%p1 neg.f32 %f3, %f3;
    add.f32 %f0, %f0, %f12; add.f32 %f1, %f1, %f13; add.f32 %f2, %f2, %f14; add.f32 %f3, %f3, %f15;

    // Scale by 1 / sqrt(128) = 0.08838834764831845 (0x3db504f3)
    mul.f32 %f0, %f0, 0f3DB504F3;
    mul.f32 %f1, %f1, 0f3DB504F3;
    mul.f32 %f2, %f2, 0f3DB504F3;
    mul.f32 %f3, %f3, 0f3DB504F3;

    setp.eq.u32 %p2, %r1, 1;
    @!%p2 bra L_HAD_STORE;
    mul.f32 %f0, %f0, %f4;
    mul.f32 %f1, %f1, %f5;
    mul.f32 %f2, %f2, %f6;
    mul.f32 %f3, %f3, %f7;

L_HAD_STORE:
    st.global.v4.f32 [%rd5], {%f0, %f1, %f2, %f3};
    ret;
}

// ============================================================================
// 2. exl3_mul1_gemv_k1_f32: High-Throughput Register-Fused EXL3 `mul1` GEMV (M=1)
//    y_rot[nb*16 + c] = sum_{kb} sum_{r=0..15} x_rot[kb*16 + r] * W_hat[kb, nb, r, c]
//    grid_x = n_blocks (N/16), block_x = 256 (8 warps split k_blocks!)
//    - Zero runtime rem.u32 divisions (precomputed bank-conflict-free s_lut + hoisted regs)
//    - Single-instruction 128-bit coalesced ld.global.nc.v4.u32 tile loads
//    - Fully unrolled 8-weight inner loop with direct register FMA (zero selp/branch)
//    Supports ALL integer K=1..8 (packed_u16 = 16*K) AND half-integer 1.5/2.5/3.5 (16*K + 8)!
// ============================================================================
.visible .entry exl3_mul1_gemv_k1_f32(
    .param .u64 p_trellis,
    .param .u64 p_x_rot,
    .param .u64 p_y_rot,
    .param .u32 p_k_blocks,
    .param .u32 p_n_blocks,
    .param .u32 p_packed_u16
)
{
    .shared .align 16 .u32 s_tile[512];   // 8 warps * 64 u32s (2048 B)
    .shared .align 16 .u32 s_lut[256];    // 8 q * 32 lanes precomputed bit-extract LUT (1024 B)
    .shared .align 16 .f32 s_red[128];    // 8 warps * 16 output cols (512 B)
    .reg .pred %p<5>;
    .reg .u16 %rs<4>;
    .reg .f16 %h<4>;
    .reg .u32 %r<36>;
    .reg .u32 %pf<4>;
    .reg .u32 %l<8>;
    .reg .u64 %rd<16>;
    .reg .f32 %f<16>;
    .reg .f32 %nx<4>;

    ld.param.u64 %rd0, [p_trellis];
    ld.param.u64 %rd1, [p_x_rot];
    ld.param.u64 %rd2, [p_y_rot];
    ld.param.u32 %r0, [p_k_blocks];
    ld.param.u32 %r1, [p_n_blocks];
    ld.param.u32 %r2, [p_packed_u16];

    mov.u32 %r3, %ctaid.x;        // nb (0..n_blocks-1)
    mov.u32 %r4, %tid.x;          // 0..255
    shr.u32 %r5, %r4, 5;          // warp_id 0..7 (also q during LUT init!)
    and.b32 %r6, %r4, 31;         // lane 0..31

    // words = packed_u16 / 2, words_v4 = words / 4, bits = packed_u16 / 16
    shr.u32 %r7, %r2, 1;          // words (8..64)
    shr.u32 %r34, %r7, 2;         // words_v4 (2..16)
    shr.u32 %r8, %r2, 4;          // bits K (1..8)
    and.b32 %r9, %r2, 15;
    setp.eq.u32 %p4, %r9, 8;      // p4 = is_half (1.5/2.5/3.5 bpw)

    // Parallel one-shot init of s_lut[tid] for (q = warp_id, lane = tid & 31):
    // t_off = lane * 8 + q, ZERO rem.u32 divisions!
    shl.b32 %r12, %r6, 3;
    add.u32 %r19, %r12, %r5;      // t_off
    @%p4 bra L_INIT_HALF;
    add.u32 %r20, %r19, 1;
    mul.lo.u32 %r21, %r20, %r8;   // b1_mod = (t_off + 1) * bits
    bra L_INIT_PACK;
L_INIT_HALF:
    shl.b32 %r22, %r8, 1;
    add.u32 %r22, %r22, 1;        // bits2 = 2*K + 1
    shr.u32 %r20, %r19, 1;
    mul.lo.u32 %r21, %r20, %r22;
    and.b32 %r23, %r19, 1;
    setp.ne.u32 %p1, %r23, 0;
    selp.u32 %r24, %r22, %r8, %p1;
    add.u32 %r21, %r21, %r24;     // b1_mod
L_INIT_PACK:
    sub.u32 %r25, %r21, 1;
    shr.u32 %r25, %r25, 5;        // i1 = (b1_mod - 1) >> 5
    setp.ge.u32 %p1, %r21, 16;
    sub.u32 %r26, %r21, 16;
    shr.u32 %r26, %r26, 5;
    sub.u32 %r27, %r7, 1;         // words - 1
    selp.u32 %r26, %r26, %r27, %p1; // i0
    neg.s32 %r28, %r21;
    and.b32 %r28, %r28, 31;       // s0 = (-b1_mod) & 31
    shl.b32 %r26, %r26, 2;        // off0 = i0 * 4 (bits 0..7)
    shl.b32 %r25, %r25, 10;       // off1 = (i1 * 4) << 8 (bits 8..15)
    shl.b32 %r28, %r28, 16;       // s0 << 16 (bits 16..20)
    or.b32 %r26, %r26, %r25;
    or.b32 %r26, %r26, %r28;
    mov.u64 %rd10, s_lut;
    cvt.u64.u32 %rd11, %r4;
    shl.b64 %rd11, %rd11, 2;
    add.u64 %rd10, %rd10, %rd11;
    st.shared.u32 [%rd10], %r26;
    bar.sync 0;

    // Load this lane's 8 precomputed bit-extract descriptors into registers %l0..%l7 ONCE!
    mov.u64 %rd10, s_lut;
    cvt.u64.u32 %rd11, %r6;
    shl.b64 %rd11, %rd11, 2;
    add.u64 %rd10, %rd10, %rd11;
    ld.shared.u32 %l0, [%rd10 +   0];
    ld.shared.u32 %l1, [%rd10 + 128];
    ld.shared.u32 %l2, [%rd10 + 256];
    ld.shared.u32 %l3, [%rd10 + 384];
    ld.shared.u32 %l4, [%rd10 + 512];
    ld.shared.u32 %l5, [%rd10 + 640];
    ld.shared.u32 %l6, [%rd10 + 768];
    ld.shared.u32 %l7, [%rd10 + 896];

    // Precompute FP16 mul1 constants: k_inv = 0x1eee, k_bias = 0xc931
    mov.u16 %rs2, 0x1eee;
    mov.u16 %rs3, 0xc931;
    mov.b16 %h2, %rs2;
    mov.b16 %h3, %rs3;

    // Shared tile pointer for this warp: s_tile + warp_id * 256 bytes
    mov.u64 %rd3, s_tile;
    shl.b32 %r10, %r5, 8;
    cvt.u64.u32 %rd4, %r10;
    add.u64 %rd3, %rd3, %rd4;     // warp_s_tile_base

    // Precompute lane's shared store ptr & lane's 128-bit global load offset
    setp.lt.u32 %p2, %r6, %r34;   // p2 = (lane < words_v4)
    cvt.u64.u32 %rd15, %r6;
    shl.b64 %rd15, %rd15, 4;      // lane * 16 bytes
    add.u64 %rd8, %rd3, %rd15;    // warp_s_tile_base + lane * 16

    // Precompute initial g_tile_ptr for kb = warp_id, plus stride for kb += 8
    mad.lo.u32 %r14, %r5, %r1, %r3;
    mul.wide.u32 %rd5, %r14, %r2;
    shl.b64 %rd5, %rd5, 1;
    add.u64 %rd5, %rd0, %rd5;
    add.u64 %rd5, %rd5, %rd15;    // g_tile_ptr + lane * 16

    mul.wide.u32 %rd14, %r1, %r2;
    shl.b64 %rd14, %rd14, 4;      // 8 * n_blocks * packed_u16 * 2 bytes

    // Precompute x_ptr for kb = warp_id: x_rot + (warp_id * 16 + r0) * 4
    and.b32 %r11, %r6, 3;
    shl.b32 %r11, %r11, 1;        // r0 (0, 2, 4, 6)
    shl.b32 %r17, %r5, 4;
    add.u32 %r17, %r17, %r11;
    cvt.u64.u32 %rd9, %r17;
    shl.b64 %rd9, %rd9, 2;
    add.u64 %rd9, %rd1, %rd9;     // x_ptr (advances by +512 bytes each iter!)

    mov.f32 %f0, 0.0;             // acc_lo
    mov.f32 %f1, 0.0;             // acc_hi

    mov.u32 %r13, %r5;            // kb = warp_id
    setp.lt.u32 %p0, %r13, %r0;
    @!%p0 bra L_K_DONE;

    // Prologue: software-pipeline prefetch of tile 0 + x_rot 0
    @%p2 ld.global.nc.v4.u32 {%pf0, %pf1, %pf2, %pf3}, [%rd5];
    ld.global.nc.v2.f32 {%nx0, %nx1}, [%rd9];
    ld.global.nc.v2.f32 {%nx2, %nx3}, [%rd9 + 32];

L_K_LOOP:
    // 1. Commit prefetched tile into s_tile (BAR before & after guarantees WAR/RAW safety on SM120!)
    bar.warp.sync 0xffffffff;
    @%p2 st.shared.v4.u32 [%rd8], {%pf0, %pf1, %pf2, %pf3};
    mov.f32 %f2, %nx0;
    mov.f32 %f3, %nx1;
    mov.f32 %f4, %nx2;
    mov.f32 %f5, %nx3;
    bar.warp.sync 0xffffffff;

    // 2. Issue non-blocking GDDR7 prefetch for NEXT tile (kb + 8) BEFORE decoding current tile!
    add.u32 %r13, %r13, 8;
    setp.lt.u32 %p0, %r13, %r0;
    @!%p0 bra L_COMPUTE_CUR;
    add.u64 %rd5, %rd5, %rd14;
    add.u64 %rd9, %rd9, 512;
    @%p2 ld.global.nc.v4.u32 {%pf0, %pf1, %pf2, %pf3}, [%rd5];
    ld.global.nc.v2.f32 {%nx0, %nx1}, [%rd9];
    ld.global.nc.v2.f32 {%nx2, %nx3}, [%rd9 + 32];

L_COMPUTE_CUR:
    // 3. Fully unrolled q = 0..7 mul1 decode + direct FMA overlapped with next-tile GDDR7 prefetch!
    // --- q = 0 -> acc_lo += w * f2 ---
    and.b32 %r25, %l0, 0xff; bfe.u32 %r26, %l0, 8, 8; shr.u32 %r27, %l0, 16;
    cvt.u64.u32 %rd10, %r25; add.u64 %rd10, %rd3, %rd10; ld.shared.u32 %r28, [%rd10];
    cvt.u64.u32 %rd11, %r26; add.u64 %rd11, %rd3, %rd11; ld.shared.u32 %r29, [%rd11];
    shf.r.clamp.b32 %r30, %r29, %r28, %r27; and.b32 %r30, %r30, 0xffff;
    mul.lo.u32 %r31, %r30, 0x83DCD12D; dp4a.u32.u32 %r32, %r31, 0x01010101, 0x6400;
    cvt.u16.u32 %rs0, %r32; mov.b16 %h0, %rs0; fma.rn.f16 %h1, %h0, %h2, %h3; cvt.f32.f16 %f6, %h1;
    fma.rn.f32 %f0, %f6, %f2, %f0;

    // --- q = 1 -> acc_lo += w * f3 ---
    and.b32 %r25, %l1, 0xff; bfe.u32 %r26, %l1, 8, 8; shr.u32 %r27, %l1, 16;
    cvt.u64.u32 %rd10, %r25; add.u64 %rd10, %rd3, %rd10; ld.shared.u32 %r28, [%rd10];
    cvt.u64.u32 %rd11, %r26; add.u64 %rd11, %rd3, %rd11; ld.shared.u32 %r29, [%rd11];
    shf.r.clamp.b32 %r30, %r29, %r28, %r27; and.b32 %r30, %r30, 0xffff;
    mul.lo.u32 %r31, %r30, 0x83DCD12D; dp4a.u32.u32 %r32, %r31, 0x01010101, 0x6400;
    cvt.u16.u32 %rs0, %r32; mov.b16 %h0, %rs0; fma.rn.f16 %h1, %h0, %h2, %h3; cvt.f32.f16 %f6, %h1;
    fma.rn.f32 %f0, %f6, %f3, %f0;

    // --- q = 2 -> acc_lo += w * f4 ---
    and.b32 %r25, %l2, 0xff; bfe.u32 %r26, %l2, 8, 8; shr.u32 %r27, %l2, 16;
    cvt.u64.u32 %rd10, %r25; add.u64 %rd10, %rd3, %rd10; ld.shared.u32 %r28, [%rd10];
    cvt.u64.u32 %rd11, %r26; add.u64 %rd11, %rd3, %rd11; ld.shared.u32 %r29, [%rd11];
    shf.r.clamp.b32 %r30, %r29, %r28, %r27; and.b32 %r30, %r30, 0xffff;
    mul.lo.u32 %r31, %r30, 0x83DCD12D; dp4a.u32.u32 %r32, %r31, 0x01010101, 0x6400;
    cvt.u16.u32 %rs0, %r32; mov.b16 %h0, %rs0; fma.rn.f16 %h1, %h0, %h2, %h3; cvt.f32.f16 %f6, %h1;
    fma.rn.f32 %f0, %f6, %f4, %f0;

    // --- q = 3 -> acc_lo += w * f5 ---
    and.b32 %r25, %l3, 0xff; bfe.u32 %r26, %l3, 8, 8; shr.u32 %r27, %l3, 16;
    cvt.u64.u32 %rd10, %r25; add.u64 %rd10, %rd3, %rd10; ld.shared.u32 %r28, [%rd10];
    cvt.u64.u32 %rd11, %r26; add.u64 %rd11, %rd3, %rd11; ld.shared.u32 %r29, [%rd11];
    shf.r.clamp.b32 %r30, %r29, %r28, %r27; and.b32 %r30, %r30, 0xffff;
    mul.lo.u32 %r31, %r30, 0x83DCD12D; dp4a.u32.u32 %r32, %r31, 0x01010101, 0x6400;
    cvt.u16.u32 %rs0, %r32; mov.b16 %h0, %rs0; fma.rn.f16 %h1, %h0, %h2, %h3; cvt.f32.f16 %f6, %h1;
    fma.rn.f32 %f0, %f6, %f5, %f0;

    // --- q = 4 -> acc_hi += w * f2 ---
    and.b32 %r25, %l4, 0xff; bfe.u32 %r26, %l4, 8, 8; shr.u32 %r27, %l4, 16;
    cvt.u64.u32 %rd10, %r25; add.u64 %rd10, %rd3, %rd10; ld.shared.u32 %r28, [%rd10];
    cvt.u64.u32 %rd11, %r26; add.u64 %rd11, %rd3, %rd11; ld.shared.u32 %r29, [%rd11];
    shf.r.clamp.b32 %r30, %r29, %r28, %r27; and.b32 %r30, %r30, 0xffff;
    mul.lo.u32 %r31, %r30, 0x83DCD12D; dp4a.u32.u32 %r32, %r31, 0x01010101, 0x6400;
    cvt.u16.u32 %rs0, %r32; mov.b16 %h0, %rs0; fma.rn.f16 %h1, %h0, %h2, %h3; cvt.f32.f16 %f6, %h1;
    fma.rn.f32 %f1, %f6, %f2, %f1;

    // --- q = 5 -> acc_hi += w * f3 ---
    and.b32 %r25, %l5, 0xff; bfe.u32 %r26, %l5, 8, 8; shr.u32 %r27, %l5, 16;
    cvt.u64.u32 %rd10, %r25; add.u64 %rd10, %rd3, %rd10; ld.shared.u32 %r28, [%rd10];
    cvt.u64.u32 %rd11, %r26; add.u64 %rd11, %rd3, %rd11; ld.shared.u32 %r29, [%rd11];
    shf.r.clamp.b32 %r30, %r29, %r28, %r27; and.b32 %r30, %r30, 0xffff;
    mul.lo.u32 %r31, %r30, 0x83DCD12D; dp4a.u32.u32 %r32, %r31, 0x01010101, 0x6400;
    cvt.u16.u32 %rs0, %r32; mov.b16 %h0, %rs0; fma.rn.f16 %h1, %h0, %h2, %h3; cvt.f32.f16 %f6, %h1;
    fma.rn.f32 %f1, %f6, %f3, %f1;

    // --- q = 6 -> acc_hi += w * f4 ---
    and.b32 %r25, %l6, 0xff; bfe.u32 %r26, %l6, 8, 8; shr.u32 %r27, %l6, 16;
    cvt.u64.u32 %rd10, %r25; add.u64 %rd10, %rd3, %rd10; ld.shared.u32 %r28, [%rd10];
    cvt.u64.u32 %rd11, %r26; add.u64 %rd11, %rd3, %rd11; ld.shared.u32 %r29, [%rd11];
    shf.r.clamp.b32 %r30, %r29, %r28, %r27; and.b32 %r30, %r30, 0xffff;
    mul.lo.u32 %r31, %r30, 0x83DCD12D; dp4a.u32.u32 %r32, %r31, 0x01010101, 0x6400;
    cvt.u16.u32 %rs0, %r32; mov.b16 %h0, %rs0; fma.rn.f16 %h1, %h0, %h2, %h3; cvt.f32.f16 %f6, %h1;
    fma.rn.f32 %f1, %f6, %f4, %f1;

    // --- q = 7 -> acc_hi += w * f5 ---
    and.b32 %r25, %l7, 0xff; bfe.u32 %r26, %l7, 8, 8; shr.u32 %r27, %l7, 16;
    cvt.u64.u32 %rd10, %r25; add.u64 %rd10, %rd3, %rd10; ld.shared.u32 %r28, [%rd10];
    cvt.u64.u32 %rd11, %r26; add.u64 %rd11, %rd3, %rd11; ld.shared.u32 %r29, [%rd11];
    shf.r.clamp.b32 %r30, %r29, %r28, %r27; and.b32 %r30, %r30, 0xffff;
    mul.lo.u32 %r31, %r30, 0x83DCD12D; dp4a.u32.u32 %r32, %r31, 0x01010101, 0x6400;
    cvt.u16.u32 %rs0, %r32; mov.b16 %h0, %rs0; fma.rn.f16 %h1, %h0, %h2, %h3; cvt.f32.f16 %f6, %h1;
    fma.rn.f32 %f1, %f6, %f5, %f1;

    @%p0 bra L_K_LOOP;

L_K_DONE:
    // Reduce across the 4 lanes (lane & 3 == 0..3) that share the exact same (c_lo, c_hi)!
    shfl.sync.bfly.b32 %f9, %f0, 1, 0x1f, 0xffffffff; add.f32 %f0, %f0, %f9;
    shfl.sync.bfly.b32 %f9, %f0, 2, 0x1f, 0xffffffff; add.f32 %f0, %f0, %f9;
    shfl.sync.bfly.b32 %f9, %f1, 1, 0x1f, 0xffffffff; add.f32 %f1, %f1, %f9;
    shfl.sync.bfly.b32 %f9, %f1, 2, 0x1f, 0xffffffff; add.f32 %f1, %f1, %f9;

    and.b32 %r25, %r6, 3;
    setp.ne.u32 %p0, %r25, 0;
    @%p0 bra L_RED_SYNC;

    shr.u32 %r26, %r6, 3; shl.b32 %r26, %r26, 1;
    shr.u32 %r27, %r6, 2; and.b32 %r27, %r27, 1;
    add.u32 %r26, %r26, %r27;     // c_lo in 0..7
    shl.b32 %r28, %r5, 4;
    add.u32 %r28, %r28, %r26;     // warp_id * 16 + c_lo
    mov.u64 %rd12, s_red;
    cvt.u64.u32 %rd13, %r28;
    shl.b64 %rd13, %rd13, 2;
    add.u64 %rd12, %rd12, %rd13;
    st.shared.f32 [%rd12], %f0;
    st.shared.f32 [%rd12 + 32], %f1;

L_RED_SYNC:
    bar.sync 0;
    // First 16 threads of CTA sum across all 8 warps and write y_rot[nb*16 + tid]
    setp.ge.u32 %p1, %r4, 16;
    @%p1 bra L_EXIT;
    mov.u64 %rd12, s_red;
    cvt.u64.u32 %rd13, %r4;
    shl.b64 %rd13, %rd13, 2;
    add.u64 %rd12, %rd12, %rd13;
    ld.shared.f32 %f10, [%rd12 +   0];
    ld.shared.f32 %f11, [%rd12 +  64];
    ld.shared.f32 %f12, [%rd12 + 128];
    ld.shared.f32 %f13, [%rd12 + 192];
    add.f32 %f10, %f10, %f11;
    add.f32 %f12, %f12, %f13;
    add.f32 %f10, %f10, %f12;
    ld.shared.f32 %f11, [%rd12 + 256];
    ld.shared.f32 %f12, [%rd12 + 320];
    ld.shared.f32 %f13, [%rd12 + 384];
    ld.shared.f32 %f14, [%rd12 + 448];
    add.f32 %f11, %f11, %f12;
    add.f32 %f13, %f13, %f14;
    add.f32 %f11, %f11, %f13;
    add.f32 %f10, %f10, %f11;

    shl.b32 %r26, %r3, 4;
    add.u32 %r26, %r26, %r4;
    cvt.u64.u32 %rd14, %r26;
    shl.b64 %rd14, %rd14, 2;
    add.u64 %rd15, %rd2, %rd14;
    st.global.f32 [%rd15], %f10;

L_EXIT:
    ret;
}

// ============================================================================
// 3. exl3_mul1_gemm_batch_f32: High-Throughput Batched EXL3 `mul1` GEMM (`1 <= M <= 8`)
//    Decodes every compressed weight ONCE and multiplies across ALL `M` tokens!
//    grid_x = n_blocks (N/16), block_x = 256 (8 warps split k_blocks)
//    - Zero runtime rem.u32 divisions (parallel s_lut[256] init)
//    - Single-instruction 128-bit coalesced ld.global.nc.v4.u32 tile loads
// ============================================================================
.visible .entry exl3_mul1_gemm_batch_f32(
    .param .u64 p_trellis,
    .param .u64 p_x_rot,
    .param .u64 p_y_rot,
    .param .u32 p_k_blocks,
    .param .u32 p_n_blocks,
    .param .u32 p_packed_u16,
    .param .u32 p_batch_m
)
{
    .shared .align 16 .u32 s_tile[512];      // 8 warps * 64 u32s (2048 B)
    .shared .align 16 .u32 s_lut[256];       // 8 q * 32 lanes precomputed LUT (1024 B)
    .shared .align 16 .f32 s_red[1024];      // 8 warps * 8 batch * 16 cols (4096 B)
    .reg .pred %p<7>;
    .reg .u16 %rs<4>;
    .reg .f16 %h<4>;
    .reg .u32 %r<42>;
    .reg .u32 %pf<4>;
    .reg .u32 %l<8>;
    .reg .u64 %rd<20>;
    .reg .f32 %f<18>;
    .reg .f32 %al<8>;
    .reg .f32 %ah<8>;

    ld.param.u64 %rd0, [p_trellis];
    ld.param.u64 %rd1, [p_x_rot];
    ld.param.u64 %rd2, [p_y_rot];
    ld.param.u32 %r0, [p_k_blocks];
    ld.param.u32 %r1, [p_n_blocks];
    ld.param.u32 %r2, [p_packed_u16];
    ld.param.u32 %r40, [p_batch_m];

    mov.u32 %r3, %ctaid.x;        // nb
    mov.u32 %r4, %tid.x;          // 0..255
    shr.u32 %r5, %r4, 5;          // warp_id 0..7
    and.b32 %r6, %r4, 31;         // lane 0..31

    shr.u32 %r7, %r2, 1;          // words
    shr.u32 %r36, %r7, 2;         // words_v4 (2..16)
    shr.u32 %r8, %r2, 4;          // bits K
    and.b32 %r9, %r2, 15;
    setp.eq.u32 %p5, %r9, 8;      // half-integer flag

    // Parallel one-shot init of s_lut[tid] (zero rem.u32!)
    shl.b32 %r12, %r6, 3;
    add.u32 %r19, %r12, %r5;      // t_off = lane * 8 + q
    @%p5 bra L_BINIT_HALF;
    add.u32 %r20, %r19, 1;
    mul.lo.u32 %r21, %r20, %r8;
    bra L_BINIT_PACK;
L_BINIT_HALF:
    shl.b32 %r22, %r8, 1;
    add.u32 %r22, %r22, 1;
    shr.u32 %r20, %r19, 1;
    mul.lo.u32 %r21, %r20, %r22;
    and.b32 %r23, %r19, 1;
    setp.ne.u32 %p1, %r23, 0;
    selp.u32 %r24, %r22, %r8, %p1;
    add.u32 %r21, %r21, %r24;
L_BINIT_PACK:
    sub.u32 %r25, %r21, 1;
    shr.u32 %r25, %r25, 5;
    setp.ge.u32 %p1, %r21, 16;
    sub.u32 %r26, %r21, 16;
    shr.u32 %r26, %r26, 5;
    sub.u32 %r27, %r7, 1;
    selp.u32 %r26, %r26, %r27, %p1;
    neg.s32 %r28, %r21;
    and.b32 %r28, %r28, 31;
    shl.b32 %r26, %r26, 2;
    shl.b32 %r25, %r25, 10;
    shl.b32 %r28, %r28, 16;
    or.b32 %r26, %r26, %r25;
    or.b32 %r26, %r26, %r28;
    mov.u64 %rd10, s_lut;
    cvt.u64.u32 %rd11, %r4;
    shl.b64 %rd11, %rd11, 2;
    add.u64 %rd10, %rd10, %rd11;
    st.shared.u32 [%rd10], %r26;
    bar.sync 0;

    // Hoist this lane's 8 precomputed bit-extract descriptors into registers %l0..%l7 ONCE!
    mov.u64 %rd18, s_lut;
    cvt.u64.u32 %rd11, %r6;
    shl.b64 %rd11, %rd11, 2;
    add.u64 %rd18, %rd18, %rd11;
    ld.shared.u32 %l0, [%rd18 +   0];
    ld.shared.u32 %l1, [%rd18 + 128];
    ld.shared.u32 %l2, [%rd18 + 256];
    ld.shared.u32 %l3, [%rd18 + 384];
    ld.shared.u32 %l4, [%rd18 + 512];
    ld.shared.u32 %l5, [%rd18 + 640];
    ld.shared.u32 %l6, [%rd18 + 768];
    ld.shared.u32 %l7, [%rd18 + 896];

    mov.u16 %rs2, 0x1eee;
    mov.u16 %rs3, 0xc931;
    mov.b16 %h2, %rs2;
    mov.b16 %h3, %rs3;

    mov.u64 %rd3, s_tile;
    shl.b32 %r10, %r5, 8;
    cvt.u64.u32 %rd4, %r10;
    add.u64 %rd3, %rd3, %rd4;

    setp.lt.u32 %p1, %r6, %r36;   // lane < words_v4
    cvt.u64.u32 %rd15, %r6;
    shl.b64 %rd15, %rd15, 4;
    add.u64 %rd8, %rd3, %rd15;

    // Precompute g_tile_ptr for kb = warp_id and k-stride for kb += 8
    mad.lo.u32 %r14, %r5, %r1, %r3;
    mul.wide.u32 %rd5, %r14, %r2;
    shl.b64 %rd5, %rd5, 1;
    add.u64 %rd5, %rd0, %rd5;
    add.u64 %rd5, %rd5, %rd15;

    mul.wide.u32 %rd19, %r1, %r2;
    shl.b64 %rd19, %rd19, 4;      // 8 * n_blocks * packed_u16 * 2 bytes

    // Precompute x_ptr for batch 0 at kb = warp_id
    and.b32 %r11, %r6, 3;
    shl.b32 %r11, %r11, 1;        // r0
    shl.b32 %r17, %r5, 4;
    add.u32 %r17, %r17, %r11;
    cvt.u64.u32 %rd9, %r17;
    shl.b64 %rd9, %rd9, 2;
    add.u64 %rd9, %rd1, %rd9;     // x_ptr for batch 0 (advances by +512 bytes each iter)

    // in_stride_bytes = k_blocks * 64, out_stride_bytes = n_blocks * 64
    cvt.u64.u32 %rd16, %r0; shl.b64 %rd16, %rd16, 6;
    cvt.u64.u32 %rd17, %r1; shl.b64 %rd17, %rd17, 6;

    mov.f32 %al0, 0.0; mov.f32 %al1, 0.0; mov.f32 %al2, 0.0; mov.f32 %al3, 0.0;
    mov.f32 %al4, 0.0; mov.f32 %al5, 0.0; mov.f32 %al6, 0.0; mov.f32 %al7, 0.0;
    mov.f32 %ah0, 0.0; mov.f32 %ah1, 0.0; mov.f32 %ah2, 0.0; mov.f32 %ah3, 0.0;
    mov.f32 %ah4, 0.0; mov.f32 %ah5, 0.0; mov.f32 %ah6, 0.0; mov.f32 %ah7, 0.0;

    mov.u32 %r13, %r5;            // kb = warp_id
    setp.lt.u32 %p0, %r13, %r0;
    @!%p0 bra L_BK_DONE;

    // Prologue: software-pipeline prefetch of tile 0
    @%p1 ld.global.nc.v4.u32 {%pf0, %pf1, %pf2, %pf3}, [%rd5];

L_BK_LOOP:
    bar.warp.sync 0xffffffff;
    @%p1 st.shared.v4.u32 [%rd8], {%pf0, %pf1, %pf2, %pf3};
    bar.warp.sync 0xffffffff;

    // Issue non-blocking GDDR7 prefetch for NEXT tile (kb + 8) BEFORE decoding current tile!
    add.u32 %r13, %r13, 8;
    setp.lt.u32 %p0, %r13, %r0;
    @!%p0 bra L_BCOMPUTE_CUR;
    add.u64 %rd5, %rd5, %rd19;
    @%p1 ld.global.nc.v4.u32 {%pf0, %pf1, %pf2, %pf3}, [%rd5];

L_BCOMPUTE_CUR:
    // Half A: decode weights q = 0, 1, 4, 5 ONCE into %f0, %f1, %f2, %f3 using hoisted %l0/%l1/%l4/%l5!
    and.b32 %r25, %l0, 0xff; bfe.u32 %r26, %l0, 8, 8; shr.u32 %r27, %l0, 16;
    cvt.u64.u32 %rd10, %r25; add.u64 %rd10, %rd3, %rd10; ld.shared.u32 %r28, [%rd10];
    cvt.u64.u32 %rd11, %r26; add.u64 %rd11, %rd3, %rd11; ld.shared.u32 %r29, [%rd11];
    shf.r.clamp.b32 %r30, %r29, %r28, %r27; and.b32 %r30, %r30, 0xffff;
    mul.lo.u32 %r31, %r30, 0x83DCD12D; dp4a.u32.u32 %r32, %r31, 0x01010101, 0x6400;
    cvt.u16.u32 %rs0, %r32; mov.b16 %h0, %rs0; fma.rn.f16 %h1, %h0, %h2, %h3; cvt.f32.f16 %f0, %h1;

    and.b32 %r25, %l1, 0xff; bfe.u32 %r26, %l1, 8, 8; shr.u32 %r27, %l1, 16;
    cvt.u64.u32 %rd10, %r25; add.u64 %rd10, %rd3, %rd10; ld.shared.u32 %r28, [%rd10];
    cvt.u64.u32 %rd11, %r26; add.u64 %rd11, %rd3, %rd11; ld.shared.u32 %r29, [%rd11];
    shf.r.clamp.b32 %r30, %r29, %r28, %r27; and.b32 %r30, %r30, 0xffff;
    mul.lo.u32 %r31, %r30, 0x83DCD12D; dp4a.u32.u32 %r32, %r31, 0x01010101, 0x6400;
    cvt.u16.u32 %rs0, %r32; mov.b16 %h0, %rs0; fma.rn.f16 %h1, %h0, %h2, %h3; cvt.f32.f16 %f1, %h1;

    and.b32 %r25, %l4, 0xff; bfe.u32 %r26, %l4, 8, 8; shr.u32 %r27, %l4, 16;
    cvt.u64.u32 %rd10, %r25; add.u64 %rd10, %rd3, %rd10; ld.shared.u32 %r28, [%rd10];
    cvt.u64.u32 %rd11, %r26; add.u64 %rd11, %rd3, %rd11; ld.shared.u32 %r29, [%rd11];
    shf.r.clamp.b32 %r30, %r29, %r28, %r27; and.b32 %r30, %r30, 0xffff;
    mul.lo.u32 %r31, %r30, 0x83DCD12D; dp4a.u32.u32 %r32, %r31, 0x01010101, 0x6400;
    cvt.u16.u32 %rs0, %r32; mov.b16 %h0, %rs0; fma.rn.f16 %h1, %h0, %h2, %h3; cvt.f32.f16 %f2, %h1;

    and.b32 %r25, %l5, 0xff; bfe.u32 %r26, %l5, 8, 8; shr.u32 %r27, %l5, 16;
    cvt.u64.u32 %rd10, %r25; add.u64 %rd10, %rd3, %rd10; ld.shared.u32 %r28, [%rd10];
    cvt.u64.u32 %rd11, %r26; add.u64 %rd11, %rd3, %rd11; ld.shared.u32 %r29, [%rd11];
    shf.r.clamp.b32 %r30, %r29, %r28, %r27; and.b32 %r30, %r30, 0xffff;
    mul.lo.u32 %r31, %r30, 0x83DCD12D; dp4a.u32.u32 %r32, %r31, 0x01010101, 0x6400;
    cvt.u16.u32 %rs0, %r32; mov.b16 %h0, %rs0; fma.rn.f16 %h1, %h0, %h2, %h3; cvt.f32.f16 %f3, %h1;

    mov.u64 %rd12, %rd9;
    ld.global.nc.v2.f32 {%f6, %f7}, [%rd12];
    fma.rn.f32 %al0, %f0, %f6, %al0; fma.rn.f32 %al0, %f1, %f7, %al0;
    fma.rn.f32 %ah0, %f2, %f6, %ah0; fma.rn.f32 %ah0, %f3, %f7, %ah0;

    setp.le.u32 %p6, %r40, 1; @%p6 bra L_BHALF_B;
    add.u64 %rd12, %rd12, %rd16; ld.global.nc.v2.f32 {%f6, %f7}, [%rd12];
    fma.rn.f32 %al1, %f0, %f6, %al1; fma.rn.f32 %al1, %f1, %f7, %al1;
    fma.rn.f32 %ah1, %f2, %f6, %ah1; fma.rn.f32 %ah1, %f3, %f7, %ah1;

    setp.le.u32 %p6, %r40, 2; @%p6 bra L_BHALF_B;
    add.u64 %rd12, %rd12, %rd16; ld.global.nc.v2.f32 {%f6, %f7}, [%rd12];
    fma.rn.f32 %al2, %f0, %f6, %al2; fma.rn.f32 %al2, %f1, %f7, %al2;
    fma.rn.f32 %ah2, %f2, %f6, %ah2; fma.rn.f32 %ah2, %f3, %f7, %ah2;

    setp.le.u32 %p6, %r40, 3; @%p6 bra L_BHALF_B;
    add.u64 %rd12, %rd12, %rd16; ld.global.nc.v2.f32 {%f6, %f7}, [%rd12];
    fma.rn.f32 %al3, %f0, %f6, %al3; fma.rn.f32 %al3, %f1, %f7, %al3;
    fma.rn.f32 %ah3, %f2, %f6, %ah3; fma.rn.f32 %ah3, %f3, %f7, %ah3;

    setp.le.u32 %p6, %r40, 4; @%p6 bra L_BHALF_B;
    add.u64 %rd12, %rd12, %rd16; ld.global.nc.v2.f32 {%f6, %f7}, [%rd12];
    fma.rn.f32 %al4, %f0, %f6, %al4; fma.rn.f32 %al4, %f1, %f7, %al4;
    fma.rn.f32 %ah4, %f2, %f6, %ah4; fma.rn.f32 %ah4, %f3, %f7, %ah4;

    setp.le.u32 %p6, %r40, 5; @%p6 bra L_BHALF_B;
    add.u64 %rd12, %rd12, %rd16; ld.global.nc.v2.f32 {%f6, %f7}, [%rd12];
    fma.rn.f32 %al5, %f0, %f6, %al5; fma.rn.f32 %al5, %f1, %f7, %al5;
    fma.rn.f32 %ah5, %f2, %f6, %ah5; fma.rn.f32 %ah5, %f3, %f7, %ah5;

    setp.le.u32 %p6, %r40, 6; @%p6 bra L_BHALF_B;
    add.u64 %rd12, %rd12, %rd16; ld.global.nc.v2.f32 {%f6, %f7}, [%rd12];
    fma.rn.f32 %al6, %f0, %f6, %al6; fma.rn.f32 %al6, %f1, %f7, %al6;
    fma.rn.f32 %ah6, %f2, %f6, %ah6; fma.rn.f32 %ah6, %f3, %f7, %ah6;

    setp.le.u32 %p6, %r40, 7; @%p6 bra L_BHALF_B;
    add.u64 %rd12, %rd12, %rd16; ld.global.nc.v2.f32 {%f6, %f7}, [%rd12];
    fma.rn.f32 %al7, %f0, %f6, %al7; fma.rn.f32 %al7, %f1, %f7, %al7;
    fma.rn.f32 %ah7, %f2, %f6, %ah7; fma.rn.f32 %ah7, %f3, %f7, %ah7;

L_BHALF_B:
    // Half B: decode weights q = 2, 3, 6, 7 ONCE into %f0, %f1, %f2, %f3 using hoisted %l2/%l3/%l6/%l7!
    and.b32 %r25, %l2, 0xff; bfe.u32 %r26, %l2, 8, 8; shr.u32 %r27, %l2, 16;
    cvt.u64.u32 %rd10, %r25; add.u64 %rd10, %rd3, %rd10; ld.shared.u32 %r28, [%rd10];
    cvt.u64.u32 %rd11, %r26; add.u64 %rd11, %rd3, %rd11; ld.shared.u32 %r29, [%rd11];
    shf.r.clamp.b32 %r30, %r29, %r28, %r27; and.b32 %r30, %r30, 0xffff;
    mul.lo.u32 %r31, %r30, 0x83DCD12D; dp4a.u32.u32 %r32, %r31, 0x01010101, 0x6400;
    cvt.u16.u32 %rs0, %r32; mov.b16 %h0, %rs0; fma.rn.f16 %h1, %h0, %h2, %h3; cvt.f32.f16 %f0, %h1;

    and.b32 %r25, %l3, 0xff; bfe.u32 %r26, %l3, 8, 8; shr.u32 %r27, %l3, 16;
    cvt.u64.u32 %rd10, %r25; add.u64 %rd10, %rd3, %rd10; ld.shared.u32 %r28, [%rd10];
    cvt.u64.u32 %rd11, %r26; add.u64 %rd11, %rd3, %rd11; ld.shared.u32 %r29, [%rd11];
    shf.r.clamp.b32 %r30, %r29, %r28, %r27; and.b32 %r30, %r30, 0xffff;
    mul.lo.u32 %r31, %r30, 0x83DCD12D; dp4a.u32.u32 %r32, %r31, 0x01010101, 0x6400;
    cvt.u16.u32 %rs0, %r32; mov.b16 %h0, %rs0; fma.rn.f16 %h1, %h0, %h2, %h3; cvt.f32.f16 %f1, %h1;

    and.b32 %r25, %l6, 0xff; bfe.u32 %r26, %l6, 8, 8; shr.u32 %r27, %l6, 16;
    cvt.u64.u32 %rd10, %r25; add.u64 %rd10, %rd3, %rd10; ld.shared.u32 %r28, [%rd10];
    cvt.u64.u32 %rd11, %r26; add.u64 %rd11, %rd3, %rd11; ld.shared.u32 %r29, [%rd11];
    shf.r.clamp.b32 %r30, %r29, %r28, %r27; and.b32 %r30, %r30, 0xffff;
    mul.lo.u32 %r31, %r30, 0x83DCD12D; dp4a.u32.u32 %r32, %r31, 0x01010101, 0x6400;
    cvt.u16.u32 %rs0, %r32; mov.b16 %h0, %rs0; fma.rn.f16 %h1, %h0, %h2, %h3; cvt.f32.f16 %f2, %h1;

    and.b32 %r25, %l7, 0xff; bfe.u32 %r26, %l7, 8, 8; shr.u32 %r27, %l7, 16;
    cvt.u64.u32 %rd10, %r25; add.u64 %rd10, %rd3, %rd10; ld.shared.u32 %r28, [%rd10];
    cvt.u64.u32 %rd11, %r26; add.u64 %rd11, %rd3, %rd11; ld.shared.u32 %r29, [%rd11];
    shf.r.clamp.b32 %r30, %r29, %r28, %r27; and.b32 %r30, %r30, 0xffff;
    mul.lo.u32 %r31, %r30, 0x83DCD12D; dp4a.u32.u32 %r32, %r31, 0x01010101, 0x6400;
    cvt.u16.u32 %rs0, %r32; mov.b16 %h0, %rs0; fma.rn.f16 %h1, %h0, %h2, %h3; cvt.f32.f16 %f3, %h1;

    add.u64 %rd12, %rd9, 32;
    ld.global.nc.v2.f32 {%f6, %f7}, [%rd12];
    fma.rn.f32 %al0, %f0, %f6, %al0; fma.rn.f32 %al0, %f1, %f7, %al0;
    fma.rn.f32 %ah0, %f2, %f6, %ah0; fma.rn.f32 %ah0, %f3, %f7, %ah0;

    setp.le.u32 %p6, %r40, 1; @%p6 bra L_BQ_DONE;
    add.u64 %rd12, %rd12, %rd16; ld.global.nc.v2.f32 {%f6, %f7}, [%rd12];
    fma.rn.f32 %al1, %f0, %f6, %al1; fma.rn.f32 %al1, %f1, %f7, %al1;
    fma.rn.f32 %ah1, %f2, %f6, %ah1; fma.rn.f32 %ah1, %f3, %f7, %ah1;

    setp.le.u32 %p6, %r40, 2; @%p6 bra L_BQ_DONE;
    add.u64 %rd12, %rd12, %rd16; ld.global.nc.v2.f32 {%f6, %f7}, [%rd12];
    fma.rn.f32 %al2, %f0, %f6, %al2; fma.rn.f32 %al2, %f1, %f7, %al2;
    fma.rn.f32 %ah2, %f2, %f6, %ah2; fma.rn.f32 %ah2, %f3, %f7, %ah2;

    setp.le.u32 %p6, %r40, 3; @%p6 bra L_BQ_DONE;
    add.u64 %rd12, %rd12, %rd16; ld.global.nc.v2.f32 {%f6, %f7}, [%rd12];
    fma.rn.f32 %al3, %f0, %f6, %al3; fma.rn.f32 %al3, %f1, %f7, %al3;
    fma.rn.f32 %ah3, %f2, %f6, %ah3; fma.rn.f32 %ah3, %f3, %f7, %ah3;

    setp.le.u32 %p6, %r40, 4; @%p6 bra L_BQ_DONE;
    add.u64 %rd12, %rd12, %rd16; ld.global.nc.v2.f32 {%f6, %f7}, [%rd12];
    fma.rn.f32 %al4, %f0, %f6, %al4; fma.rn.f32 %al4, %f1, %f7, %al4;
    fma.rn.f32 %ah4, %f2, %f6, %ah4; fma.rn.f32 %ah4, %f3, %f7, %ah4;

    setp.le.u32 %p6, %r40, 5; @%p6 bra L_BQ_DONE;
    add.u64 %rd12, %rd12, %rd16; ld.global.nc.v2.f32 {%f6, %f7}, [%rd12];
    fma.rn.f32 %al5, %f0, %f6, %al5; fma.rn.f32 %al5, %f1, %f7, %al5;
    fma.rn.f32 %ah5, %f2, %f6, %ah5; fma.rn.f32 %ah5, %f3, %f7, %ah5;

    setp.le.u32 %p6, %r40, 6; @%p6 bra L_BQ_DONE;
    add.u64 %rd12, %rd12, %rd16; ld.global.nc.v2.f32 {%f6, %f7}, [%rd12];
    fma.rn.f32 %al6, %f0, %f6, %al6; fma.rn.f32 %al6, %f1, %f7, %al6;
    fma.rn.f32 %ah6, %f2, %f6, %ah6; fma.rn.f32 %ah6, %f3, %f7, %ah6;

    setp.le.u32 %p6, %r40, 7; @%p6 bra L_BQ_DONE;
    add.u64 %rd12, %rd12, %rd16; ld.global.nc.v2.f32 {%f6, %f7}, [%rd12];
    fma.rn.f32 %al7, %f0, %f6, %al7; fma.rn.f32 %al7, %f1, %f7, %al7;
    fma.rn.f32 %ah7, %f2, %f6, %ah7; fma.rn.f32 %ah7, %f3, %f7, %ah7;

L_BQ_DONE:
    add.u64 %rd9, %rd9, 512;
    @%p0 bra L_BK_LOOP;

L_BK_DONE:
    // Reduce all 8 batch slots across the 4-lane sub-group
    shfl.sync.bfly.b32 %f9, %al0, 1, 0x1f, 0xffffffff; add.f32 %al0, %al0, %f9;
    shfl.sync.bfly.b32 %f9, %al0, 2, 0x1f, 0xffffffff; add.f32 %al0, %al0, %f9;
    shfl.sync.bfly.b32 %f9, %ah0, 1, 0x1f, 0xffffffff; add.f32 %ah0, %ah0, %f9;
    shfl.sync.bfly.b32 %f9, %ah0, 2, 0x1f, 0xffffffff; add.f32 %ah0, %ah0, %f9;

    shfl.sync.bfly.b32 %f9, %al1, 1, 0x1f, 0xffffffff; add.f32 %al1, %al1, %f9;
    shfl.sync.bfly.b32 %f9, %al1, 2, 0x1f, 0xffffffff; add.f32 %al1, %al1, %f9;
    shfl.sync.bfly.b32 %f9, %ah1, 1, 0x1f, 0xffffffff; add.f32 %ah1, %ah1, %f9;
    shfl.sync.bfly.b32 %f9, %ah1, 2, 0x1f, 0xffffffff; add.f32 %ah1, %ah1, %f9;

    shfl.sync.bfly.b32 %f9, %al2, 1, 0x1f, 0xffffffff; add.f32 %al2, %al2, %f9;
    shfl.sync.bfly.b32 %f9, %al2, 2, 0x1f, 0xffffffff; add.f32 %al2, %al2, %f9;
    shfl.sync.bfly.b32 %f9, %ah2, 1, 0x1f, 0xffffffff; add.f32 %ah2, %ah2, %f9;
    shfl.sync.bfly.b32 %f9, %ah2, 2, 0x1f, 0xffffffff; add.f32 %ah2, %ah2, %f9;

    shfl.sync.bfly.b32 %f9, %al3, 1, 0x1f, 0xffffffff; add.f32 %al3, %al3, %f9;
    shfl.sync.bfly.b32 %f9, %al3, 2, 0x1f, 0xffffffff; add.f32 %al3, %al3, %f9;
    shfl.sync.bfly.b32 %f9, %ah3, 1, 0x1f, 0xffffffff; add.f32 %ah3, %ah3, %f9;
    shfl.sync.bfly.b32 %f9, %ah3, 2, 0x1f, 0xffffffff; add.f32 %ah3, %ah3, %f9;

    shfl.sync.bfly.b32 %f9, %al4, 1, 0x1f, 0xffffffff; add.f32 %al4, %al4, %f9;
    shfl.sync.bfly.b32 %f9, %al4, 2, 0x1f, 0xffffffff; add.f32 %al4, %al4, %f9;
    shfl.sync.bfly.b32 %f9, %ah4, 1, 0x1f, 0xffffffff; add.f32 %ah4, %ah4, %f9;
    shfl.sync.bfly.b32 %f9, %ah4, 2, 0x1f, 0xffffffff; add.f32 %ah4, %ah4, %f9;

    shfl.sync.bfly.b32 %f9, %al5, 1, 0x1f, 0xffffffff; add.f32 %al5, %al5, %f9;
    shfl.sync.bfly.b32 %f9, %al5, 2, 0x1f, 0xffffffff; add.f32 %al5, %al5, %f9;
    shfl.sync.bfly.b32 %f9, %ah5, 1, 0x1f, 0xffffffff; add.f32 %ah5, %ah5, %f9;
    shfl.sync.bfly.b32 %f9, %ah5, 2, 0x1f, 0xffffffff; add.f32 %ah5, %ah5, %f9;

    shfl.sync.bfly.b32 %f9, %al6, 1, 0x1f, 0xffffffff; add.f32 %al6, %al6, %f9;
    shfl.sync.bfly.b32 %f9, %al6, 2, 0x1f, 0xffffffff; add.f32 %al6, %al6, %f9;
    shfl.sync.bfly.b32 %f9, %ah6, 1, 0x1f, 0xffffffff; add.f32 %ah6, %ah6, %f9;
    shfl.sync.bfly.b32 %f9, %ah6, 2, 0x1f, 0xffffffff; add.f32 %ah6, %ah6, %f9;

    shfl.sync.bfly.b32 %f9, %al7, 1, 0x1f, 0xffffffff; add.f32 %al7, %al7, %f9;
    shfl.sync.bfly.b32 %f9, %al7, 2, 0x1f, 0xffffffff; add.f32 %al7, %al7, %f9;
    shfl.sync.bfly.b32 %f9, %ah7, 1, 0x1f, 0xffffffff; add.f32 %ah7, %ah7, %f9;
    shfl.sync.bfly.b32 %f9, %ah7, 2, 0x1f, 0xffffffff; add.f32 %ah7, %ah7, %f9;

    and.b32 %r34, %r6, 3;
    setp.ne.u32 %p0, %r34, 0;
    @%p0 bra L_BRED_SYNC;

    // Store to s_red[(warp_id * 8 + m) * 16 + c]
    shr.u32 %r35, %r6, 3; shl.b32 %r35, %r35, 1;
    shr.u32 %r38, %r6, 2; and.b32 %r38, %r38, 1;
    add.u32 %r35, %r35, %r38;     // c_lo in 0..7
    shl.b32 %r39, %r5, 7;         // warp_id * 128 floats
    add.u32 %r39, %r39, %r35;
    mov.u64 %rd12, s_red;
    cvt.u64.u32 %rd13, %r39; shl.b64 %rd13, %rd13, 2;
    add.u64 %rd12, %rd12, %rd13;

    st.shared.f32 [%rd12 +   0], %al0; st.shared.f32 [%rd12 +  32], %ah0;
    st.shared.f32 [%rd12 +  64], %al1; st.shared.f32 [%rd12 +  96], %ah1;
    st.shared.f32 [%rd12 + 128], %al2; st.shared.f32 [%rd12 + 160], %ah2;
    st.shared.f32 [%rd12 + 192], %al3; st.shared.f32 [%rd12 + 224], %ah3;
    st.shared.f32 [%rd12 + 256], %al4; st.shared.f32 [%rd12 + 288], %ah4;
    st.shared.f32 [%rd12 + 320], %al5; st.shared.f32 [%rd12 + 352], %ah5;
    st.shared.f32 [%rd12 + 384], %al6; st.shared.f32 [%rd12 + 416], %ah6;
    st.shared.f32 [%rd12 + 448], %al7; st.shared.f32 [%rd12 + 480], %ah7;

L_BRED_SYNC:
    bar.sync 0;
    // First 128 threads map 1-to-1 to (m = tid >> 4 in 0..7, c = tid & 15 in 0..15) and sum 8 warps!
    setp.ge.u32 %p1, %r4, 128;
    @%p1 bra L_BEXIT;
    shr.u32 %r35, %r4, 4;         // m
    and.b32 %r38, %r4, 15;        // c
    setp.ge.u32 %p1, %r35, %r40;
    @%p1 bra L_BEXIT;

    shl.b32 %r39, %r35, 4;
    add.u32 %r39, %r39, %r38;     // m * 16 + c
    mov.u64 %rd12, s_red;
    cvt.u64.u32 %rd13, %r39; shl.b64 %rd13, %rd13, 2;
    add.u64 %rd12, %rd12, %rd13;
    ld.shared.f32 %f10, [%rd12 +    0];
    ld.shared.f32 %f11, [%rd12 +  512];
    ld.shared.f32 %f12, [%rd12 + 1024];
    ld.shared.f32 %f13, [%rd12 + 1536];
    add.f32 %f10, %f10, %f11;
    add.f32 %f12, %f12, %f13;
    add.f32 %f10, %f10, %f12;
    ld.shared.f32 %f11, [%rd12 + 2048];
    ld.shared.f32 %f12, [%rd12 + 2560];
    ld.shared.f32 %f13, [%rd12 + 3072];
    ld.shared.f32 %f14, [%rd12 + 3584];
    add.f32 %f11, %f11, %f12;
    add.f32 %f13, %f13, %f14;
    add.f32 %f11, %f11, %f13;
    add.f32 %f10, %f10, %f11;

    // y_rot[m * N + nb*16 + c]
    cvt.u64.u32 %rd14, %r35;
    mul.lo.u64 %rd14, %rd14, %rd17;
    shl.b32 %r39, %r3, 4;
    add.u32 %r39, %r39, %r38;
    cvt.u64.u32 %rd15, %r39; shl.b64 %rd15, %rd15, 2;
    add.u64 %rd14, %rd14, %rd15;
    add.u64 %rd14, %rd2, %rd14;
    st.global.f32 [%rd14], %f10;

L_BEXIT:
    ret;
}

// ============================================================================
// 4. dsv41_mhc_collapse_rmsnorm_f32: grid_x = batch_m, block_x = 128 (4 warps)
//    x_col[m, d] = sum_{s=0..3} pre[m, s] * h[m, s, d]
//    out[m, d]   = x_col[m, d] * rsqrt(mean(x_col[m]^2) + eps) * w[d]
// ============================================================================
.visible .entry dsv41_mhc_collapse_rmsnorm_f32(
    .param .u64 p_h,
    .param .u64 p_pre,
    .param .u64 p_w,
    .param .u64 p_out,
    .param .u32 p_dim,
    .param .f32 p_eps
)
{
    .shared .align 4 .f32 s_warp[4];
    .reg .pred %p<3>;
    .reg .u32 %r<10>;
    .reg .u64 %rd<16>;
    .reg .f32 %f<14>;

    ld.param.u64 %rd0, [p_h];
    ld.param.u64 %rd1, [p_pre];
    ld.param.u64 %rd2, [p_w];
    ld.param.u64 %rd3, [p_out];
    ld.param.u32 %r0, [p_dim];
    ld.param.f32 %f13, [p_eps];

    mov.u32 %r1, %ctaid.x;        // m
    mov.u32 %r2, %tid.x;          // 0..127
    shr.u32 %r3, %r2, 5;          // warp 0..3
    and.b32 %r4, %r2, 31;         // lane 0..31

    // Load pre[m, 0..3]
    cvt.u64.u32 %rd4, %r1; shl.b64 %rd4, %rd4, 4; add.u64 %rd4, %rd1, %rd4;
    ld.global.nc.v4.f32 {%f0, %f1, %f2, %f3}, [%rd4];

    // Stream stride = dim * 4 bytes; h_base = h + m * 4 * dim * 4
    cvt.u64.u32 %rd5, %r0; shl.b64 %rd5, %rd5, 2;        // dim_bytes
    mul.wide.u32 %rd6, %r1, %r0; shl.b64 %rd6, %rd6, 4;  // m * 4 * dim * 4
    add.u64 %rd7, %rd0, %rd6;                             // h_m_s0
    mul.wide.u32 %rd8, %r1, %r0; shl.b64 %rd8, %rd8, 2;
    add.u64 %rd8, %rd3, %rd8;                             // out_m

    mov.f32 %f4, 0.0;             // sum_sq
    mov.u32 %r5, %r2;
L_MHC_SUM:
    setp.ge.u32 %p0, %r5, %r0;
    @%p0 bra L_MHC_RED;
    cvt.u64.u32 %rd9, %r5; shl.b64 %rd9, %rd9, 2;
    add.u64 %rd10, %rd7, %rd9;
    ld.global.nc.f32 %f5, [%rd10];
    add.u64 %rd10, %rd10, %rd5; ld.global.nc.f32 %f6, [%rd10];
    add.u64 %rd10, %rd10, %rd5; ld.global.nc.f32 %f7, [%rd10];
    add.u64 %rd10, %rd10, %rd5; ld.global.nc.f32 %f8, [%rd10];
    mul.f32 %f9, %f5, %f0;
    fma.rn.f32 %f9, %f6, %f1, %f9;
    fma.rn.f32 %f9, %f7, %f2, %f9;
    fma.rn.f32 %f9, %f8, %f3, %f9;
    fma.rn.f32 %f4, %f9, %f9, %f4;
    add.u32 %r5, %r5, 128;
    bra L_MHC_SUM;

L_MHC_RED:
    shfl.sync.bfly.b32 %f10, %f4, 16, 0x1f, 0xffffffff; add.f32 %f4, %f4, %f10;
    shfl.sync.bfly.b32 %f10, %f4,  8, 0x1f, 0xffffffff; add.f32 %f4, %f4, %f10;
    shfl.sync.bfly.b32 %f10, %f4,  4, 0x1f, 0xffffffff; add.f32 %f4, %f4, %f10;
    shfl.sync.bfly.b32 %f10, %f4,  2, 0x1f, 0xffffffff; add.f32 %f4, %f4, %f10;
    shfl.sync.bfly.b32 %f10, %f4,  1, 0x1f, 0xffffffff; add.f32 %f4, %f4, %f10;
    setp.ne.u32 %p1, %r4, 0;
    @%p1 bra L_MHC_SYNC;
    mov.u64 %rd11, s_warp; cvt.u64.u32 %rd12, %r3; shl.b64 %rd12, %rd12, 2; add.u64 %rd11, %rd11, %rd12;
    st.shared.f32 [%rd11], %f4;
L_MHC_SYNC:
    bar.sync 0;
    ld.shared.f32 %f5, [s_warp];
    ld.shared.f32 %f6, [s_warp + 4];
    ld.shared.f32 %f7, [s_warp + 8];
    ld.shared.f32 %f8, [s_warp + 12];
    add.f32 %f5, %f5, %f6; add.f32 %f7, %f7, %f8; add.f32 %f5, %f5, %f7;
    cvt.rn.f32.u32 %f10, %r0;
    rcp.approx.f32 %f10, %f10;
    fma.rn.f32 %f11, %f5, %f10, %f13;
    rsqrt.approx.f32 %f11, %f11;  // inv_rms

    mov.u32 %r5, %r2;
L_MHC_WR:
    setp.ge.u32 %p2, %r5, %r0;
    @%p2 bra L_MHC_EX;
    cvt.u64.u32 %rd9, %r5; shl.b64 %rd9, %rd9, 2;
    add.u64 %rd10, %rd7, %rd9;
    ld.global.nc.f32 %f5, [%rd10];
    add.u64 %rd10, %rd10, %rd5; ld.global.nc.f32 %f6, [%rd10];
    add.u64 %rd10, %rd10, %rd5; ld.global.nc.f32 %f7, [%rd10];
    add.u64 %rd10, %rd10, %rd5; ld.global.nc.f32 %f8, [%rd10];
    mul.f32 %f9, %f5, %f0;
    fma.rn.f32 %f9, %f6, %f1, %f9;
    fma.rn.f32 %f9, %f7, %f2, %f9;
    fma.rn.f32 %f9, %f8, %f3, %f9;
    add.u64 %rd13, %rd2, %rd9;
    ld.global.nc.f32 %f12, [%rd13];
    mul.f32 %f9, %f9, %f11;
    mul.f32 %f9, %f9, %f12;
    add.u64 %rd14, %rd8, %rd9;
    st.global.f32 [%rd14], %f9;
    add.u32 %r5, %r5, 128;
    bra L_MHC_WR;
L_MHC_EX:
    ret;
}

// ============================================================================
// 5. dsv41_mhc_post_f32: grid_x = ceil(dim/256), grid_y = batch_m, block_x = 256
//    h_out[m, k, d] = post[m, k] * y[m, d] + sum_{j=0..3} comb[m, j*4 + k] * h_in[m, j, d]
// ============================================================================
.visible .entry dsv41_mhc_post_f32(
    .param .u64 p_h_in,
    .param .u64 p_y,
    .param .u64 p_post,
    .param .u64 p_comb,
    .param .u64 p_h_out,
    .param .u32 p_dim
)
{
    .reg .pred %p0;
    .reg .u32 %r<6>;
    .reg .u64 %rd<16>;
    .reg .f32 %f<16>;

    ld.param.u64 %rd0, [p_h_in];
    ld.param.u64 %rd1, [p_y];
    ld.param.u64 %rd2, [p_post];
    ld.param.u64 %rd3, [p_comb];
    ld.param.u64 %rd4, [p_h_out];
    ld.param.u32 %r0, [p_dim];

    mov.u32 %r1, %ctaid.y;        // m
    mov.u32 %r2, %ctaid.x;
    mov.u32 %r3, %ntid.x;
    mov.u32 %r4, %tid.x;
    mad.lo.u32 %r2, %r2, %r3, %r4; // d
    setp.ge.u32 %p0, %r2, %r0;
    @%p0 bra L_MP_EX;

    cvt.u64.u32 %rd5, %r0; shl.b64 %rd5, %rd5, 2;        // dim_bytes
    mul.wide.u32 %rd6, %r1, %r0; shl.b64 %rd6, %rd6, 4;  // m * 4 * dim * 4
    cvt.u64.u32 %rd7, %r2; shl.b64 %rd7, %rd7, 2;        // d * 4
    add.u64 %rd8, %rd0, %rd6; add.u64 %rd8, %rd8, %rd7;  // h_in[m, 0, d]
    add.u64 %rd9, %rd4, %rd6; add.u64 %rd9, %rd9, %rd7;  // h_out[m, 0, d]

    mul.wide.u32 %rd10, %r1, %r0; shl.b64 %rd10, %rd10, 2;
    add.u64 %rd10, %rd1, %rd10; add.u64 %rd10, %rd10, %rd7;
    ld.global.nc.f32 %f0, [%rd10];                       // y[m, d]

    ld.global.nc.f32 %f1, [%rd8];
    add.u64 %rd8, %rd8, %rd5; ld.global.nc.f32 %f2, [%rd8];
    add.u64 %rd8, %rd8, %rd5; ld.global.nc.f32 %f3, [%rd8];
    add.u64 %rd8, %rd8, %rd5; ld.global.nc.f32 %f4, [%rd8];

    cvt.u64.u32 %rd11, %r1; shl.b64 %rd11, %rd11, 4; add.u64 %rd11, %rd2, %rd11; // post[m]
    ld.global.nc.v4.f32 {%f5, %f6, %f7, %f8}, [%rd11];
    cvt.u64.u32 %rd12, %r1; shl.b64 %rd12, %rd12, 6; add.u64 %rd12, %rd3, %rd12; // comb[m, 0..15]

    // k = 0: comb[0, 4, 8, 12]
    ld.global.nc.f32 %f9,  [%rd12 +  0];
    ld.global.nc.f32 %f10, [%rd12 + 16];
    ld.global.nc.f32 %f11, [%rd12 + 32];
    ld.global.nc.f32 %f12, [%rd12 + 48];
    mul.f32 %f13, %f5, %f0;
    fma.rn.f32 %f13, %f9,  %f1, %f13;
    fma.rn.f32 %f13, %f10, %f2, %f13;
    fma.rn.f32 %f13, %f11, %f3, %f13;
    fma.rn.f32 %f13, %f12, %f4, %f13;
    st.global.f32 [%rd9], %f13;

    // k = 1: comb[1, 5, 9, 13]
    add.u64 %rd9, %rd9, %rd5;
    ld.global.nc.f32 %f9,  [%rd12 +  4];
    ld.global.nc.f32 %f10, [%rd12 + 20];
    ld.global.nc.f32 %f11, [%rd12 + 36];
    ld.global.nc.f32 %f12, [%rd12 + 52];
    mul.f32 %f13, %f6, %f0;
    fma.rn.f32 %f13, %f9,  %f1, %f13;
    fma.rn.f32 %f13, %f10, %f2, %f13;
    fma.rn.f32 %f13, %f11, %f3, %f13;
    fma.rn.f32 %f13, %f12, %f4, %f13;
    st.global.f32 [%rd9], %f13;

    // k = 2: comb[2, 6, 10, 14]
    add.u64 %rd9, %rd9, %rd5;
    ld.global.nc.f32 %f9,  [%rd12 +  8];
    ld.global.nc.f32 %f10, [%rd12 + 24];
    ld.global.nc.f32 %f11, [%rd12 + 40];
    ld.global.nc.f32 %f12, [%rd12 + 56];
    mul.f32 %f13, %f7, %f0;
    fma.rn.f32 %f13, %f9,  %f1, %f13;
    fma.rn.f32 %f13, %f10, %f2, %f13;
    fma.rn.f32 %f13, %f11, %f3, %f13;
    fma.rn.f32 %f13, %f12, %f4, %f13;
    st.global.f32 [%rd9], %f13;

    // k = 3: comb[3, 7, 11, 15]
    add.u64 %rd9, %rd9, %rd5;
    ld.global.nc.f32 %f9,  [%rd12 + 12];
    ld.global.nc.f32 %f10, [%rd12 + 28];
    ld.global.nc.f32 %f11, [%rd12 + 44];
    ld.global.nc.f32 %f12, [%rd12 + 60];
    mul.f32 %f13, %f8, %f0;
    fma.rn.f32 %f13, %f9,  %f1, %f13;
    fma.rn.f32 %f13, %f10, %f2, %f13;
    fma.rn.f32 %f13, %f11, %f3, %f13;
    fma.rn.f32 %f13, %f12, %f4, %f13;
    st.global.f32 [%rd9], %f13;

L_MP_EX:
    ret;
}

// ============================================================================
// 6. dsv41_rope_tail_f32: Adjacent-pair RoPE (forward/inverse) on LAST `rd` dims
//    of vec[m, h, hd]. grid_x = M * H, block_x = rd / 2 (e.g. 32 for rd=64)
// ============================================================================
.visible .entry dsv41_rope_tail_f32(
    .param .u64 p_vec,
    .param .u64 p_cos,
    .param .u64 p_sin,
    .param .u32 p_base_pos,
    .param .u32 p_num_heads,
    .param .u32 p_head_dim,
    .param .u32 p_rope_dim,
    .param .u32 p_inverse,
    .param .u64 p_ubo
)
{
    .reg .pred %p<3>;
    .reg .u32 %r<12>;
    .reg .u64 %rd<10>;
    .reg .f32 %f<8>;

    ld.param.u64 %rd0, [p_vec];
    ld.param.u64 %rd1, [p_cos];
    ld.param.u64 %rd2, [p_sin];
    ld.param.u32 %r0, [p_base_pos];
    ld.param.u32 %r1, [p_num_heads];
    ld.param.u32 %r2, [p_head_dim];
    ld.param.u32 %r3, [p_rope_dim];
    ld.param.u32 %r4, [p_inverse];
    ld.param.u64 %rd8, [p_ubo];
    setp.ne.u64 %p2, %rd8, 0;
    @%p2 ld.global.nc.u32 %r0, [%rd8];

    mov.u32 %r5, %ctaid.x;        // m * H + h
    mov.u32 %r6, %tid.x;          // pair j in 0..(rd/2 - 1)
    shr.u32 %r7, %r3, 1;          // half = rd / 2
    setp.ge.u32 %p0, %r6, %r7;
    @%p0 bra L_RT_EX;

    div.u32 %r8, %r5, %r1;        // m
    add.u32 %r9, %r0, %r8;        // pos = base_pos + m

    // cos/sin offset = (pos * half + j) * 4
    mad.lo.u32 %r10, %r9, %r7, %r6;
    cvt.u64.u32 %rd3, %r10; shl.b64 %rd3, %rd3, 2;
    add.u64 %rd4, %rd1, %rd3;
    add.u64 %rd5, %rd2, %rd3;
    ld.global.nc.f32 %f0, [%rd4]; // cos
    ld.global.nc.f32 %f1, [%rd5]; // sin
    setp.ne.u32 %p1, %r4, 0;
    @%p1 neg.f32 %f1, %f1;        // conjugate for inverse RoPE!

    // elem offset = (m*H + h) * hd + (hd - rd) + 2*j
    sub.u32 %r10, %r2, %r3;
    shl.b32 %r11, %r6, 1;
    add.u32 %r10, %r10, %r11;
    mad.lo.u32 %r11, %r5, %r2, %r10;
    cvt.u64.u32 %rd6, %r11; shl.b64 %rd6, %rd6, 2;
    add.u64 %rd7, %rd0, %rd6;

    ld.global.f32 %f2, [%rd7];     // x0
    ld.global.f32 %f3, [%rd7 + 4]; // x1
    mul.f32 %f4, %f2, %f0;
    mul.f32 %f5, %f3, %f1;
    sub.f32 %f4, %f4, %f5;         // x0*c - x1*s
    mul.f32 %f6, %f2, %f1;
    fma.rn.f32 %f6, %f3, %f0, %f6; // x0*s + x1*c
    st.global.f32 [%rd7], %f4;
    st.global.f32 [%rd7 + 4], %f6;

L_RT_EX:
    ret;
}

// ============================================================================
// 7. dsv41_mqa_sparse_attn_f32: 64-Head / 1-KV (K = V, hd = 512) Attention with Sink!
//    grid_x = num_heads (64), block_x = 32 (1 warp/head, 16 elems/lane for hd=512!)
//    Attends to:
//      (a) sliding-window keys `p_w_ring` at positions `[w_lo .. pos]` (`ring_size` wrap)
//      (b) optional `CSA2` compressed keys `p_comp[c_idx[j]]` for `j in 0..n_comp` (skipping < 0)
//    Includes learned `attn_sink[head]` in softmax denominator (`exp(sink - m)`).
// ============================================================================
.visible .entry dsv41_mqa_sparse_attn_f32(
    .param .u64 p_q,
    .param .u64 p_w_ring,
    .param .u64 p_comp,
    .param .u64 p_c_idx,
    .param .u64 p_sink,
    .param .u64 p_out,
    .param .u32 p_w_lo,
    .param .u32 p_w_hi_excl,
    .param .u32 p_ring_size,
    .param .u32 p_n_comp,
    .param .u32 p_head_dim
)
{
    .reg .pred %p<5>;
    .reg .u32 %r<16>;
    .reg .u64 %rd<16>;
    .reg .f32 %q<16>;
    .reg .f32 %o<16>;
    .reg .f32 %f<12>;

    ld.param.u64 %rd0, [p_q];
    ld.param.u64 %rd1, [p_w_ring];
    ld.param.u64 %rd2, [p_comp];
    ld.param.u64 %rd3, [p_c_idx];
    ld.param.u64 %rd4, [p_sink];
    ld.param.u64 %rd5, [p_out];
    ld.param.u32 %r0, [p_w_lo];
    ld.param.u32 %r1, [p_w_hi_excl];
    ld.param.u32 %r2, [p_ring_size];
    ld.param.u32 %r3, [p_n_comp];
    ld.param.u32 %r4, [p_head_dim];

    mov.u32 %r5, %ctaid.x;        // head h
    mov.u32 %r6, %tid.x;          // lane 0..31 (stride 32 across head_dim=512 -> 16 regs!)

    // Load Q[h, lane + 32*i] for i=0..15 (supports head_dim == 512!)
    mul.wide.u32 %rd6, %r5, %r4;
    cvt.u64.u32 %rd7, %r6;
    add.u64 %rd6, %rd6, %rd7;
    shl.b64 %rd6, %rd6, 2;
    add.u64 %rd7, %rd0, %rd6;     // q_ptr
    add.u64 %rd8, %rd5, %rd6;     // out_ptr

    ld.global.nc.f32 %q0,  [%rd7 +    0]; ld.global.nc.f32 %q1,  [%rd7 +  128];
    ld.global.nc.f32 %q2,  [%rd7 +  256]; ld.global.nc.f32 %q3,  [%rd7 +  384];
    ld.global.nc.f32 %q4,  [%rd7 +  512]; ld.global.nc.f32 %q5,  [%rd7 +  640];
    ld.global.nc.f32 %q6,  [%rd7 +  768]; ld.global.nc.f32 %q7,  [%rd7 +  896];
    ld.global.nc.f32 %q8,  [%rd7 + 1024]; ld.global.nc.f32 %q9,  [%rd7 + 1152];
    ld.global.nc.f32 %q10, [%rd7 + 1280]; ld.global.nc.f32 %q11, [%rd7 + 1408];
    ld.global.nc.f32 %q12, [%rd7 + 1536]; ld.global.nc.f32 %q13, [%rd7 + 1664];
    ld.global.nc.f32 %q14, [%rd7 + 1792]; ld.global.nc.f32 %q15, [%rd7 + 1920];

    // Load attn_sink[h], initialize online softmax with sink already included!
    // m_cur = sink[h], l_cur = 1.0 (since exp(sink - sink) = 1.0!), o[0..15] = 0.0!
    cvt.u64.u32 %rd9, %r5; shl.b64 %rd9, %rd9, 2; add.u64 %rd9, %rd4, %rd9;
    ld.global.nc.f32 %f0, [%rd9]; // m_cur = sink[h]
    mov.f32 %f1, 1.0;             // l_cur = exp(sink - m_cur) = 1.0

    // scale = 1 / sqrt(head_dim)
    cvt.rn.f32.u32 %f2, %r4;
    rsqrt.approx.f32 %f2, %f2;    // scale

    mov.f32 %o0,  0.0; mov.f32 %o1,  0.0; mov.f32 %o2,  0.0; mov.f32 %o3,  0.0;
    mov.f32 %o4,  0.0; mov.f32 %o5,  0.0; mov.f32 %o6,  0.0; mov.f32 %o7,  0.0;
    mov.f32 %o8,  0.0; mov.f32 %o9,  0.0; mov.f32 %o10, 0.0; mov.f32 %o11, 0.0;
    mov.f32 %o12, 0.0; mov.f32 %o13, 0.0; mov.f32 %o14, 0.0; mov.f32 %o15, 0.0;

    // Phase A: Sliding window keys t in [w_lo .. w_hi_excl)
    mov.u32 %r7, %r0;
L_WIN_LOOP:
    setp.ge.u32 %p0, %r7, %r1;
    @%p0 bra L_COMP_INIT;

    rem.u32 %r8, %r7, %r2;        // slot = t % ring_size
    mul.wide.u32 %rd10, %r8, %r4;
    cvt.u64.u32 %rd11, %r6;
    add.u64 %rd10, %rd10, %rd11;
    shl.b64 %rd10, %rd10, 2;
    add.u64 %rd10, %rd1, %rd10;   // kv_ptr

    mov.f32 %f3, 0.0;
    ld.global.nc.f32 %f4, [%rd10 +    0]; fma.rn.f32 %f3, %q0,  %f4, %f3;
    ld.global.nc.f32 %f4, [%rd10 +  128]; fma.rn.f32 %f3, %q1,  %f4, %f3;
    ld.global.nc.f32 %f4, [%rd10 +  256]; fma.rn.f32 %f3, %q2,  %f4, %f3;
    ld.global.nc.f32 %f4, [%rd10 +  384]; fma.rn.f32 %f3, %q3,  %f4, %f3;
    ld.global.nc.f32 %f4, [%rd10 +  512]; fma.rn.f32 %f3, %q4,  %f4, %f3;
    ld.global.nc.f32 %f4, [%rd10 +  640]; fma.rn.f32 %f3, %q5,  %f4, %f3;
    ld.global.nc.f32 %f4, [%rd10 +  768]; fma.rn.f32 %f3, %q6,  %f4, %f3;
    ld.global.nc.f32 %f4, [%rd10 +  896]; fma.rn.f32 %f3, %q7,  %f4, %f3;
    ld.global.nc.f32 %f4, [%rd10 + 1024]; fma.rn.f32 %f3, %q8,  %f4, %f3;
    ld.global.nc.f32 %f4, [%rd10 + 1152]; fma.rn.f32 %f3, %q9,  %f4, %f3;
    ld.global.nc.f32 %f4, [%rd10 + 1280]; fma.rn.f32 %f3, %q10, %f4, %f3;
    ld.global.nc.f32 %f4, [%rd10 + 1408]; fma.rn.f32 %f3, %q11, %f4, %f3;
    ld.global.nc.f32 %f4, [%rd10 + 1536]; fma.rn.f32 %f3, %q12, %f4, %f3;
    ld.global.nc.f32 %f4, [%rd10 + 1664]; fma.rn.f32 %f3, %q13, %f4, %f3;
    ld.global.nc.f32 %f4, [%rd10 + 1792]; fma.rn.f32 %f3, %q14, %f4, %f3;
    ld.global.nc.f32 %f4, [%rd10 + 1920]; fma.rn.f32 %f3, %q15, %f4, %f3;

    shfl.sync.bfly.b32 %f5, %f3, 16, 0x1f, 0xffffffff; add.f32 %f3, %f3, %f5;
    shfl.sync.bfly.b32 %f5, %f3,  8, 0x1f, 0xffffffff; add.f32 %f3, %f3, %f5;
    shfl.sync.bfly.b32 %f5, %f3,  4, 0x1f, 0xffffffff; add.f32 %f3, %f3, %f5;
    shfl.sync.bfly.b32 %f5, %f3,  2, 0x1f, 0xffffffff; add.f32 %f3, %f3, %f5;
    shfl.sync.bfly.b32 %f5, %f3,  1, 0x1f, 0xffffffff; add.f32 %f3, %f3, %f5;
    mul.f32 %f3, %f3, %f2;        // score

    max.f32 %f6, %f0, %f3;        // m_new
    sub.f32 %f7, %f0, %f6; mul.f32 %f7, %f7, 0f3FB8AA3B; ex2.approx.f32 %f7, %f7; // alpha = exp(m_old - m_new)
    sub.f32 %f8, %f3, %f6; mul.f32 %f8, %f8, 0f3FB8AA3B; ex2.approx.f32 %f8, %f8; // beta = exp(score - m_new)
    fma.rn.f32 %f1, %f1, %f7, %f8;
    mov.f32 %f0, %f6;

    // Rescale o and accumulate beta * kv (K == V!)
    mul.f32 %o0,  %o0,  %f7; ld.global.nc.f32 %f4, [%rd10 +    0]; fma.rn.f32 %o0,  %f8, %f4, %o0;
    mul.f32 %o1,  %o1,  %f7; ld.global.nc.f32 %f4, [%rd10 +  128]; fma.rn.f32 %o1,  %f8, %f4, %o1;
    mul.f32 %o2,  %o2,  %f7; ld.global.nc.f32 %f4, [%rd10 +  256]; fma.rn.f32 %o2,  %f8, %f4, %o2;
    mul.f32 %o3,  %o3,  %f7; ld.global.nc.f32 %f4, [%rd10 +  384]; fma.rn.f32 %o3,  %f8, %f4, %o3;
    mul.f32 %o4,  %o4,  %f7; ld.global.nc.f32 %f4, [%rd10 +  512]; fma.rn.f32 %o4,  %f8, %f4, %o4;
    mul.f32 %o5,  %o5,  %f7; ld.global.nc.f32 %f4, [%rd10 +  640]; fma.rn.f32 %o5,  %f8, %f4, %o5;
    mul.f32 %o6,  %o6,  %f7; ld.global.nc.f32 %f4, [%rd10 +  768]; fma.rn.f32 %o6,  %f8, %f4, %o6;
    mul.f32 %o7,  %o7,  %f7; ld.global.nc.f32 %f4, [%rd10 +  896]; fma.rn.f32 %o7,  %f8, %f4, %o7;
    mul.f32 %o8,  %o8,  %f7; ld.global.nc.f32 %f4, [%rd10 + 1024]; fma.rn.f32 %o8,  %f8, %f4, %o8;
    mul.f32 %o9,  %o9,  %f7; ld.global.nc.f32 %f4, [%rd10 + 1152]; fma.rn.f32 %o9,  %f8, %f4, %o9;
    mul.f32 %o10, %o10, %f7; ld.global.nc.f32 %f4, [%rd10 + 1280]; fma.rn.f32 %o10, %f8, %f4, %o10;
    mul.f32 %o11, %o11, %f7; ld.global.nc.f32 %f4, [%rd10 + 1408]; fma.rn.f32 %o11, %f8, %f4, %o11;
    mul.f32 %o12, %o12, %f7; ld.global.nc.f32 %f4, [%rd10 + 1536]; fma.rn.f32 %o12, %f8, %f4, %o12;
    mul.f32 %o13, %o13, %f7; ld.global.nc.f32 %f4, [%rd10 + 1664]; fma.rn.f32 %o13, %f8, %f4, %o13;
    mul.f32 %o14, %o14, %f7; ld.global.nc.f32 %f4, [%rd10 + 1792]; fma.rn.f32 %o14, %f8, %f4, %o14;
    mul.f32 %o15, %o15, %f7; ld.global.nc.f32 %f4, [%rd10 + 1920]; fma.rn.f32 %o15, %f8, %f4, %o15;

    add.u32 %r7, %r7, 1;
    bra L_WIN_LOOP;

    // Phase B: Selected CSA2 compressed keys c_idx[0..n_comp)
L_COMP_INIT:
    mov.u32 %r7, 0;
L_COMP_LOOP:
    setp.ge.u32 %p1, %r7, %r3;
    @%p1 bra L_ATTN_STORE;

    cvt.u64.u32 %rd12, %r7; shl.b64 %rd12, %rd12, 2; add.u64 %rd12, %rd3, %rd12;
    ld.global.nc.s32 %r9, [%rd12];
    setp.lt.s32 %p2, %r9, 0;
    @%p2 bra L_COMP_NEXT;

    mul.wide.u32 %rd10, %r9, %r4;
    cvt.u64.u32 %rd11, %r6;
    add.u64 %rd10, %rd10, %rd11;
    shl.b64 %rd10, %rd10, 2;
    add.u64 %rd10, %rd2, %rd10;

    mov.f32 %f3, 0.0;
    ld.global.nc.f32 %f4, [%rd10 +    0]; fma.rn.f32 %f3, %q0,  %f4, %f3;
    ld.global.nc.f32 %f4, [%rd10 +  128]; fma.rn.f32 %f3, %q1,  %f4, %f3;
    ld.global.nc.f32 %f4, [%rd10 +  256]; fma.rn.f32 %f3, %q2,  %f4, %f3;
    ld.global.nc.f32 %f4, [%rd10 +  384]; fma.rn.f32 %f3, %q3,  %f4, %f3;
    ld.global.nc.f32 %f4, [%rd10 +  512]; fma.rn.f32 %f3, %q4,  %f4, %f3;
    ld.global.nc.f32 %f4, [%rd10 +  640]; fma.rn.f32 %f3, %q5,  %f4, %f3;
    ld.global.nc.f32 %f4, [%rd10 +  768]; fma.rn.f32 %f3, %q6,  %f4, %f3;
    ld.global.nc.f32 %f4, [%rd10 +  896]; fma.rn.f32 %f3, %q7,  %f4, %f3;
    ld.global.nc.f32 %f4, [%rd10 + 1024]; fma.rn.f32 %f3, %q8,  %f4, %f3;
    ld.global.nc.f32 %f4, [%rd10 + 1152]; fma.rn.f32 %f3, %q9,  %f4, %f3;
    ld.global.nc.f32 %f4, [%rd10 + 1280]; fma.rn.f32 %f3, %q10, %f4, %f3;
    ld.global.nc.f32 %f4, [%rd10 + 1408]; fma.rn.f32 %f3, %q11, %f4, %f3;
    ld.global.nc.f32 %f4, [%rd10 + 1536]; fma.rn.f32 %f3, %q12, %f4, %f3;
    ld.global.nc.f32 %f4, [%rd10 + 1664]; fma.rn.f32 %f3, %q13, %f4, %f3;
    ld.global.nc.f32 %f4, [%rd10 + 1792]; fma.rn.f32 %f3, %q14, %f4, %f3;
    ld.global.nc.f32 %f4, [%rd10 + 1920]; fma.rn.f32 %f3, %q15, %f4, %f3;

    shfl.sync.bfly.b32 %f5, %f3, 16, 0x1f, 0xffffffff; add.f32 %f3, %f3, %f5;
    shfl.sync.bfly.b32 %f5, %f3,  8, 0x1f, 0xffffffff; add.f32 %f3, %f3, %f5;
    shfl.sync.bfly.b32 %f5, %f3,  4, 0x1f, 0xffffffff; add.f32 %f3, %f3, %f5;
    shfl.sync.bfly.b32 %f5, %f3,  2, 0x1f, 0xffffffff; add.f32 %f3, %f3, %f5;
    shfl.sync.bfly.b32 %f5, %f3,  1, 0x1f, 0xffffffff; add.f32 %f3, %f3, %f5;
    mul.f32 %f3, %f3, %f2;

    max.f32 %f6, %f0, %f3;
    sub.f32 %f7, %f0, %f6; mul.f32 %f7, %f7, 0f3FB8AA3B; ex2.approx.f32 %f7, %f7;
    sub.f32 %f8, %f3, %f6; mul.f32 %f8, %f8, 0f3FB8AA3B; ex2.approx.f32 %f8, %f8;
    fma.rn.f32 %f1, %f1, %f7, %f8;
    mov.f32 %f0, %f6;

    mul.f32 %o0,  %o0,  %f7; ld.global.nc.f32 %f4, [%rd10 +    0]; fma.rn.f32 %o0,  %f8, %f4, %o0;
    mul.f32 %o1,  %o1,  %f7; ld.global.nc.f32 %f4, [%rd10 +  128]; fma.rn.f32 %o1,  %f8, %f4, %o1;
    mul.f32 %o2,  %o2,  %f7; ld.global.nc.f32 %f4, [%rd10 +  256]; fma.rn.f32 %o2,  %f8, %f4, %o2;
    mul.f32 %o3,  %o3,  %f7; ld.global.nc.f32 %f4, [%rd10 +  384]; fma.rn.f32 %o3,  %f8, %f4, %o3;
    mul.f32 %o4,  %o4,  %f7; ld.global.nc.f32 %f4, [%rd10 +  512]; fma.rn.f32 %o4,  %f8, %f4, %o4;
    mul.f32 %o5,  %o5,  %f7; ld.global.nc.f32 %f4, [%rd10 +  640]; fma.rn.f32 %o5,  %f8, %f4, %o5;
    mul.f32 %o6,  %o6,  %f7; ld.global.nc.f32 %f4, [%rd10 +  768]; fma.rn.f32 %o6,  %f8, %f4, %o6;
    mul.f32 %o7,  %o7,  %f7; ld.global.nc.f32 %f4, [%rd10 +  896]; fma.rn.f32 %o7,  %f8, %f4, %o7;
    mul.f32 %o8,  %o8,  %f7; ld.global.nc.f32 %f4, [%rd10 + 1024]; fma.rn.f32 %o8,  %f8, %f4, %o8;
    mul.f32 %o9,  %o9,  %f7; ld.global.nc.f32 %f4, [%rd10 + 1152]; fma.rn.f32 %o9,  %f8, %f4, %o9;
    mul.f32 %o10, %o10, %f7; ld.global.nc.f32 %f4, [%rd10 + 1280]; fma.rn.f32 %o10, %f8, %f4, %o10;
    mul.f32 %o11, %o11, %f7; ld.global.nc.f32 %f4, [%rd10 + 1408]; fma.rn.f32 %o11, %f8, %f4, %o11;
    mul.f32 %o12, %o12, %f7; ld.global.nc.f32 %f4, [%rd10 + 1536]; fma.rn.f32 %o12, %f8, %f4, %o12;
    mul.f32 %o13, %o13, %f7; ld.global.nc.f32 %f4, [%rd10 + 1664]; fma.rn.f32 %o13, %f8, %f4, %o13;
    mul.f32 %o14, %o14, %f7; ld.global.nc.f32 %f4, [%rd10 + 1792]; fma.rn.f32 %o14, %f8, %f4, %o14;
    mul.f32 %o15, %o15, %f7; ld.global.nc.f32 %f4, [%rd10 + 1920]; fma.rn.f32 %o15, %f8, %f4, %o15;

L_COMP_NEXT:
    add.u32 %r7, %r7, 1;
    bra L_COMP_LOOP;

L_ATTN_STORE:
    rcp.approx.f32 %f9, %f1;
    mul.f32 %o0,  %o0,  %f9; st.global.f32 [%rd8 +    0], %o0;
    mul.f32 %o1,  %o1,  %f9; st.global.f32 [%rd8 +  128], %o1;
    mul.f32 %o2,  %o2,  %f9; st.global.f32 [%rd8 +  256], %o2;
    mul.f32 %o3,  %o3,  %f9; st.global.f32 [%rd8 +  384], %o3;
    mul.f32 %o4,  %o4,  %f9; st.global.f32 [%rd8 +  512], %o4;
    mul.f32 %o5,  %o5,  %f9; st.global.f32 [%rd8 +  640], %o5;
    mul.f32 %o6,  %o6,  %f9; st.global.f32 [%rd8 +  768], %o6;
    mul.f32 %o7,  %o7,  %f9; st.global.f32 [%rd8 +  896], %o7;
    mul.f32 %o8,  %o8,  %f9; st.global.f32 [%rd8 + 1024], %o8;
    mul.f32 %o9,  %o9,  %f9; st.global.f32 [%rd8 + 1152], %o9;
    mul.f32 %o10, %o10, %f9; st.global.f32 [%rd8 + 1280], %o10;
    mul.f32 %o11, %o11, %f9; st.global.f32 [%rd8 + 1408], %o11;
    mul.f32 %o12, %o12, %f9; st.global.f32 [%rd8 + 1536], %o12;
    mul.f32 %o13, %o13, %f9; st.global.f32 [%rd8 + 1664], %o13;
    mul.f32 %o14, %o14, %f9; st.global.f32 [%rd8 + 1792], %o14;
    mul.f32 %o15, %o15, %f9; st.global.f32 [%rd8 + 1920], %o15;
    ret;
}

// ============================================================================
// 8. dsv41_swiglu_clamped_f32: g = min(g, limit), u = clamp(u, -limit, limit)
//    out = (g / (1 + exp(-g))) * u
// ============================================================================
.visible .entry dsv41_swiglu_clamped_f32(
    .param .u64 p_gate,
    .param .u64 p_up,
    .param .u64 p_out,
    .param .u32 p_n,
    .param .f32 p_limit
)
{
    .reg .pred %p0;
    .reg .u32 %r<4>;
    .reg .u64 %rd<8>;
    .reg .f32 %f<10>;

    ld.param.u64 %rd0, [p_gate];
    ld.param.u64 %rd1, [p_up];
    ld.param.u64 %rd2, [p_out];
    ld.param.u32 %r0, [p_n];
    ld.param.f32 %f8, [p_limit];
    neg.f32 %f9, %f8;

    mov.u32 %r1, %ctaid.x;
    mov.u32 %r2, %ntid.x;
    mov.u32 %r3, %tid.x;
    mad.lo.u32 %r1, %r1, %r2, %r3;
    setp.ge.u32 %p0, %r1, %r0;
    @%p0 bra L_SC_EX;

    cvt.u64.u32 %rd3, %r1; shl.b64 %rd3, %rd3, 2;
    add.u64 %rd4, %rd0, %rd3;
    add.u64 %rd5, %rd1, %rd3;
    add.u64 %rd6, %rd2, %rd3;

    ld.global.nc.f32 %f0, [%rd4];
    ld.global.nc.f32 %f1, [%rd5];
    min.f32 %f0, %f0, %f8;        // g = min(g, limit)
    min.f32 %f1, %f1, %f8;
    max.f32 %f1, %f1, %f9;        // u = clamp(u, -limit, limit)

    mul.f32 %f2, %f0, 0fBFB8AA3B; // -g * log2(e)
    ex2.approx.f32 %f3, %f2;
    add.f32 %f3, %f3, 1.0;
    rcp.approx.f32 %f4, %f3;
    mul.f32 %f5, %f0, %f4;
    mul.f32 %f6, %f5, %f1;
    st.global.f32 [%rd6], %f6;

L_SC_EX:
    ret;
}

// ============================================================================
// 9. dsv41_engram_gate_f32: grid_x = batch_m * 4 (one block per (m, stream)), block_x = 128
//    kv[m] = [key (4*D), value (D)]
//    dot = sum(h * qk * key) * rsqrt(mean(h^2)+eps) * rsqrt(mean(key^2)+eps) / sqrt(D)
//    gate = sigmoid(copysign(sqrt(max(|dot|, 1e-6)), dot))
//    h[m, s, d] += gate * value[m, d]
// ============================================================================
.visible .entry dsv41_engram_gate_f32(
    .param .u64 p_h,
    .param .u64 p_kv,
    .param .u64 p_qk,
    .param .u32 p_dim,
    .param .f32 p_eps
)
{
    .shared .align 4 .f32 s_h2[4];
    .shared .align 4 .f32 s_k2[4];
    .shared .align 4 .f32 s_dot[4];
    .reg .pred %p<4>;
    .reg .u32 %r<10>;
    .reg .u64 %rd<14>;
    .reg .f32 %f<18>;

    ld.param.u64 %rd0, [p_h];
    ld.param.u64 %rd1, [p_kv];
    ld.param.u64 %rd2, [p_qk];
    ld.param.u32 %r0, [p_dim];
    ld.param.f32 %f15, [p_eps];

    mov.u32 %r1, %ctaid.x;        // m * 4 + s
    mov.u32 %r2, %tid.x;          // 0..127
    shr.u32 %r3, %r2, 5;          // warp 0..3
    and.b32 %r4, %r2, 31;         // lane 0..31

    shr.u32 %r5, %r1, 2;          // m
    and.b32 %r6, %r1, 3;          // s in 0..3

    // h_ptr = h + (m*4 + s) * D * 4
    mul.wide.u32 %rd3, %r1, %r0; shl.b64 %rd3, %rd3, 2; add.u64 %rd3, %rd0, %rd3;
    // kv_row = kv + m * (5*D) * 4; key_ptr = kv_row + s*D*4; val_ptr = kv_row + 4*D*4
    mul.lo.u32 %r7, %r5, 5;
    add.u32 %r8, %r7, %r6;
    mul.wide.u32 %rd4, %r8, %r0; shl.b64 %rd4, %rd4, 2; add.u64 %rd4, %rd1, %rd4; // key_ptr
    add.u32 %r8, %r7, 4;
    mul.wide.u32 %rd5, %r8, %r0; shl.b64 %rd5, %rd5, 2; add.u64 %rd5, %rd1, %rd5; // val_ptr
    // qk_ptr = qk + s * D * 4
    mul.wide.u32 %rd6, %r6, %r0; shl.b64 %rd6, %rd6, 2; add.u64 %rd6, %rd2, %rd6;

    mov.f32 %f0, 0.0;             // sum_h2
    mov.f32 %f1, 0.0;             // sum_k2
    mov.f32 %f2, 0.0;             // sum_dot
    mov.u32 %r9, %r2;
L_EG_SUM:
    setp.ge.u32 %p0, %r9, %r0;
    @%p0 bra L_EG_RED;
    cvt.u64.u32 %rd7, %r9; shl.b64 %rd7, %rd7, 2;
    add.u64 %rd8,  %rd3, %rd7; ld.global.nc.f32 %f3, [%rd8];
    add.u64 %rd9,  %rd4, %rd7; ld.global.nc.f32 %f4, [%rd9];
    add.u64 %rd10, %rd6, %rd7; ld.global.nc.f32 %f5, [%rd10];
    fma.rn.f32 %f0, %f3, %f3, %f0;
    fma.rn.f32 %f1, %f4, %f4, %f1;
    mul.f32 %f6, %f3, %f5;
    fma.rn.f32 %f2, %f6, %f4, %f2;
    add.u32 %r9, %r9, 128;
    bra L_EG_SUM;

L_EG_RED:
    shfl.sync.bfly.b32 %f7, %f0, 16, 0x1f, 0xffffffff; add.f32 %f0, %f0, %f7;
    shfl.sync.bfly.b32 %f7, %f0,  8, 0x1f, 0xffffffff; add.f32 %f0, %f0, %f7;
    shfl.sync.bfly.b32 %f7, %f0,  4, 0x1f, 0xffffffff; add.f32 %f0, %f0, %f7;
    shfl.sync.bfly.b32 %f7, %f0,  2, 0x1f, 0xffffffff; add.f32 %f0, %f0, %f7;
    shfl.sync.bfly.b32 %f7, %f0,  1, 0x1f, 0xffffffff; add.f32 %f0, %f0, %f7;

    shfl.sync.bfly.b32 %f7, %f1, 16, 0x1f, 0xffffffff; add.f32 %f1, %f1, %f7;
    shfl.sync.bfly.b32 %f7, %f1,  8, 0x1f, 0xffffffff; add.f32 %f1, %f1, %f7;
    shfl.sync.bfly.b32 %f7, %f1,  4, 0x1f, 0xffffffff; add.f32 %f1, %f1, %f7;
    shfl.sync.bfly.b32 %f7, %f1,  2, 0x1f, 0xffffffff; add.f32 %f1, %f1, %f7;
    shfl.sync.bfly.b32 %f7, %f1,  1, 0x1f, 0xffffffff; add.f32 %f1, %f1, %f7;

    shfl.sync.bfly.b32 %f7, %f2, 16, 0x1f, 0xffffffff; add.f32 %f2, %f2, %f7;
    shfl.sync.bfly.b32 %f7, %f2,  8, 0x1f, 0xffffffff; add.f32 %f2, %f2, %f7;
    shfl.sync.bfly.b32 %f7, %f2,  4, 0x1f, 0xffffffff; add.f32 %f2, %f2, %f7;
    shfl.sync.bfly.b32 %f7, %f2,  2, 0x1f, 0xffffffff; add.f32 %f2, %f2, %f7;
    shfl.sync.bfly.b32 %f7, %f2,  1, 0x1f, 0xffffffff; add.f32 %f2, %f2, %f7;

    setp.ne.u32 %p1, %r4, 0;
    @%p1 bra L_EG_SYNC;
    cvt.u64.u32 %rd11, %r3; shl.b64 %rd11, %rd11, 2;
    mov.u64 %rd12, s_h2;  add.u64 %rd12, %rd12, %rd11; st.shared.f32 [%rd12], %f0;
    mov.u64 %rd12, s_k2;  add.u64 %rd12, %rd12, %rd11; st.shared.f32 [%rd12], %f1;
    mov.u64 %rd12, s_dot; add.u64 %rd12, %rd12, %rd11; st.shared.f32 [%rd12], %f2;

L_EG_SYNC:
    bar.sync 0;
    ld.shared.f32 %f0, [s_h2]; ld.shared.f32 %f3, [s_h2 + 4]; add.f32 %f0, %f0, %f3;
    ld.shared.f32 %f3, [s_h2 + 8]; ld.shared.f32 %f4, [s_h2 + 12]; add.f32 %f3, %f3, %f4; add.f32 %f0, %f0, %f3;
    ld.shared.f32 %f1, [s_k2]; ld.shared.f32 %f3, [s_k2 + 4]; add.f32 %f1, %f1, %f3;
    ld.shared.f32 %f3, [s_k2 + 8]; ld.shared.f32 %f4, [s_k2 + 12]; add.f32 %f3, %f3, %f4; add.f32 %f1, %f1, %f3;
    ld.shared.f32 %f2, [s_dot]; ld.shared.f32 %f3, [s_dot + 4]; add.f32 %f2, %f2, %f3;
    ld.shared.f32 %f3, [s_dot + 8]; ld.shared.f32 %f4, [s_dot + 12]; add.f32 %f3, %f3, %f4; add.f32 %f2, %f2, %f3;

    cvt.rn.f32.u32 %f8, %r0;
    rcp.approx.f32 %f9, %f8;      // 1/D
    fma.rn.f32 %f0, %f0, %f9, %f15; rsqrt.approx.f32 %f0, %f0;
    fma.rn.f32 %f1, %f1, %f9, %f15; rsqrt.approx.f32 %f1, %f1;
    rsqrt.approx.f32 %f10, %f8;   // 1/sqrt(D)
    mul.f32 %f11, %f2, %f0;
    mul.f32 %f11, %f11, %f1;
    mul.f32 %f11, %f11, %f10;     // dot

    abs.f32 %f12, %f11;
    max.f32 %f12, %f12, 0f358637BD; // max(|dot|, 1e-6)
    sqrt.approx.f32 %f12, %f12;
    setp.lt.f32 %p2, %f11, 0.0;
    @%p2 neg.f32 %f12, %f12;      // copysign(sqrt(...), dot)

    mul.f32 %f13, %f12, 0fBFB8AA3B;
    ex2.approx.f32 %f13, %f13;
    add.f32 %f13, %f13, 1.0;
    rcp.approx.f32 %f14, %f13;    // gate = sigmoid(...)

    mov.u32 %r9, %r2;
L_EG_WR:
    setp.ge.u32 %p3, %r9, %r0;
    @%p3 bra L_EG_EX;
    cvt.u64.u32 %rd7, %r9; shl.b64 %rd7, %rd7, 2;
    add.u64 %rd8, %rd3, %rd7;
    add.u64 %rd9, %rd5, %rd7;
    ld.global.f32 %f16, [%rd8];
    ld.global.nc.f32 %f17, [%rd9];
    fma.rn.f32 %f16, %f14, %f17, %f16;
    st.global.f32 [%rd8], %f16;
    add.u32 %r9, %r9, 128;
    bra L_EG_WR;
L_EG_EX:
    ret;
}

// ============================================================================
// 10. f16_gemv_f32: y[row] = sum_k f16(W[row, k]) * x[k]  (grid = ceil(rows/4), block = 128)
//     f32_gemv_f32: y[row] = sum_k W[row, k] * x[k]       (grid = ceil(rows/4), block = 128)
// ============================================================================
.visible .entry f16_gemv_f32(
    .param .u64 p_w_f16,
    .param .u64 p_x_f32,
    .param .u64 p_y_f32,
    .param .u32 p_rows,
    .param .u32 p_cols
)
{
    .reg .pred %p<2>;
    .reg .u16 %rs0;
    .reg .f16 %h0;
    .reg .u32 %r<12>;
    .reg .u64 %rd<10>;
    .reg .f32 %f<6>;

    ld.param.u64 %rd0, [p_w_f16];
    ld.param.u64 %rd1, [p_x_f32];
    ld.param.u64 %rd2, [p_y_f32];
    ld.param.u32 %r0, [p_rows];
    ld.param.u32 %r1, [p_cols];

    mov.u32 %r2, %ctaid.x;
    mov.u32 %r3, %tid.x;
    shr.u32 %r4, %r3, 5;
    and.b32 %r5, %r3, 31;
    shl.b32 %r6, %r2, 2;
    add.u32 %r7, %r6, %r4;        // row
    setp.ge.u32 %p0, %r7, %r0;
    @%p0 bra L_F16_EX;

    mul.wide.u32 %rd3, %r7, %r1;
    shl.b64 %rd3, %rd3, 1;
    add.u64 %rd4, %rd0, %rd3;     // w_row

    mov.f32 %f0, 0.0;
    mov.u32 %r8, %r5;
L_F16_LOOP:
    setp.ge.u32 %p1, %r8, %r1;
    @%p1 bra L_F16_RED;
    cvt.u64.u32 %rd5, %r8;
    shl.b64 %rd6, %rd5, 1; add.u64 %rd6, %rd4, %rd6;
    shl.b64 %rd7, %rd5, 2; add.u64 %rd7, %rd1, %rd7;
    ld.global.nc.u16 %rs0, [%rd6];
    mov.b16 %h0, %rs0;
    cvt.f32.f16 %f1, %h0;
    ld.global.nc.f32 %f2, [%rd7];
    fma.rn.f32 %f0, %f1, %f2, %f0;
    add.u32 %r8, %r8, 32;
    bra L_F16_LOOP;

L_F16_RED:
    shfl.sync.bfly.b32 %f3, %f0, 16, 0x1f, 0xffffffff; add.f32 %f0, %f0, %f3;
    shfl.sync.bfly.b32 %f3, %f0,  8, 0x1f, 0xffffffff; add.f32 %f0, %f0, %f3;
    shfl.sync.bfly.b32 %f3, %f0,  4, 0x1f, 0xffffffff; add.f32 %f0, %f0, %f3;
    shfl.sync.bfly.b32 %f3, %f0,  2, 0x1f, 0xffffffff; add.f32 %f0, %f0, %f3;
    shfl.sync.bfly.b32 %f3, %f0,  1, 0x1f, 0xffffffff; add.f32 %f0, %f0, %f3;
    setp.ne.u32 %p1, %r5, 0;
    @%p1 bra L_F16_EX;
    cvt.u64.u32 %rd8, %r7; shl.b64 %rd8, %rd8, 2; add.u64 %rd9, %rd2, %rd8;
    st.global.f32 [%rd9], %f0;
L_F16_EX:
    ret;
}

.visible .entry f32_gemv_f32(
    .param .u64 p_w_f32,
    .param .u64 p_x_f32,
    .param .u64 p_y_f32,
    .param .u32 p_rows,
    .param .u32 p_cols
)
{
    .reg .pred %p<2>;
    .reg .u32 %r<12>;
    .reg .u64 %rd<10>;
    .reg .f32 %f<6>;

    ld.param.u64 %rd0, [p_w_f32];
    ld.param.u64 %rd1, [p_x_f32];
    ld.param.u64 %rd2, [p_y_f32];
    ld.param.u32 %r0, [p_rows];
    ld.param.u32 %r1, [p_cols];

    mov.u32 %r2, %ctaid.x;
    mov.u32 %r3, %tid.x;
    shr.u32 %r4, %r3, 5;
    and.b32 %r5, %r3, 31;
    shl.b32 %r6, %r2, 2;
    add.u32 %r7, %r6, %r4;
    setp.ge.u32 %p0, %r7, %r0;
    @%p0 bra L_F32_EX;

    mul.wide.u32 %rd3, %r7, %r1;
    shl.b64 %rd3, %rd3, 2;
    add.u64 %rd4, %rd0, %rd3;

    mov.f32 %f0, 0.0;
    mov.u32 %r8, %r5;
L_F32_LOOP:
    setp.ge.u32 %p1, %r8, %r1;
    @%p1 bra L_F32_RED;
    cvt.u64.u32 %rd5, %r8; shl.b64 %rd5, %rd5, 2;
    add.u64 %rd6, %rd4, %rd5;
    add.u64 %rd7, %rd1, %rd5;
    ld.global.nc.f32 %f1, [%rd6];
    ld.global.nc.f32 %f2, [%rd7];
    fma.rn.f32 %f0, %f1, %f2, %f0;
    add.u32 %r8, %r8, 32;
    bra L_F32_LOOP;

L_F32_RED:
    shfl.sync.bfly.b32 %f3, %f0, 16, 0x1f, 0xffffffff; add.f32 %f0, %f0, %f3;
    shfl.sync.bfly.b32 %f3, %f0,  8, 0x1f, 0xffffffff; add.f32 %f0, %f0, %f3;
    shfl.sync.bfly.b32 %f3, %f0,  4, 0x1f, 0xffffffff; add.f32 %f0, %f0, %f3;
    shfl.sync.bfly.b32 %f3, %f0,  2, 0x1f, 0xffffffff; add.f32 %f0, %f0, %f3;
    shfl.sync.bfly.b32 %f3, %f0,  1, 0x1f, 0xffffffff; add.f32 %f0, %f0, %f3;
    setp.ne.u32 %p1, %r5, 0;
    @%p1 bra L_F32_EX;
    cvt.u64.u32 %rd8, %r7; shl.b64 %rd8, %rd8, 2; add.u64 %rd9, %rd2, %rd8;
    st.global.f32 [%rd9], %f0;
L_F32_EX:
    ret;
}

// ============================================================================
// 11. dsv41_mhc_sinkhorn_f32: Zero-Sync On-GPU mHC RMS + 20-iter Sinkhorn-Knopp!
//     Eliminates all 240 CPU<->GPU sync stalls per token!
//     grid_x = batch_m, block_x = 128 (4 warps compute mean_sq; tid 0 runs Sinkhorn)
//     p_sb: packed 27 floats [scale0, scale1, scale2, base0..base23]
// ============================================================================
.visible .entry dsv41_mhc_sinkhorn_f32(
    .param .u64 p_h,
    .param .u64 p_raw_mix,
    .param .u64 p_sb,
    .param .u64 p_pre_out,
    .param .u64 p_post_out,
    .param .u64 p_comb_out,
    .param .u32 p_wide,
    .param .f32 p_eps,
    .param .f32 p_hc_eps,
    .param .u32 p_iters
)
{
    .shared .align 4 .f32 s_warp[4];
    .shared .align 4 .f32 s_comb[16];
    .reg .pred %p<4>;
    .reg .u32 %r<16>;
    .reg .u64 %rd<18>;
    .reg .f32 %f<20>;

    ld.param.u64 %rd0, [p_h];
    ld.param.u64 %rd1, [p_raw_mix];
    ld.param.u64 %rd2, [p_sb];
    ld.param.u64 %rd3, [p_pre_out];
    ld.param.u64 %rd4, [p_post_out];
    ld.param.u64 %rd5, [p_comb_out];
    ld.param.u32 %r0, [p_wide];
    ld.param.f32 %f14, [p_eps];
    ld.param.f32 %f15, [p_hc_eps];
    ld.param.u32 %r1, [p_iters];

    mov.u32 %r2, %ctaid.x;        // m
    mov.u32 %r3, %tid.x;          // 0..127
    shr.u32 %r4, %r3, 5;          // warp 0..3
    and.b32 %r5, %r3, 31;         // lane 0..31

    // h_m = p_h + m * wide * 4
    mul.wide.u32 %rd6, %r2, %r0;
    shl.b64 %rd6, %rd6, 2;
    add.u64 %rd6, %rd0, %rd6;

    mov.f32 %f0, 0.0;
    mov.u32 %r6, %r3;
L_SK_SQ:
    setp.ge.u32 %p0, %r6, %r0;
    @%p0 bra L_SK_SQ_DONE;
    cvt.u64.u32 %rd7, %r6; shl.b64 %rd7, %rd7, 2;
    add.u64 %rd7, %rd6, %rd7;
    ld.global.nc.f32 %f1, [%rd7];
    fma.rn.f32 %f0, %f1, %f1, %f0;
    add.u32 %r6, %r6, 128;
    bra L_SK_SQ;
L_SK_SQ_DONE:
    shfl.sync.bfly.b32 %f1, %f0, 16, 0x1f, 0xffffffff; add.f32 %f0, %f0, %f1;
    shfl.sync.bfly.b32 %f1, %f0,  8, 0x1f, 0xffffffff; add.f32 %f0, %f0, %f1;
    shfl.sync.bfly.b32 %f1, %f0,  4, 0x1f, 0xffffffff; add.f32 %f0, %f0, %f1;
    shfl.sync.bfly.b32 %f1, %f0,  2, 0x1f, 0xffffffff; add.f32 %f0, %f0, %f1;
    shfl.sync.bfly.b32 %f1, %f0,  1, 0x1f, 0xffffffff; add.f32 %f0, %f0, %f1;

    setp.ne.u32 %p0, %r5, 0;
    @%p0 bra L_SK_BAR;
    mov.u64 %rd8, s_warp;
    cvt.u64.u32 %rd9, %r4; shl.b64 %rd9, %rd9, 2;
    add.u64 %rd8, %rd8, %rd9;
    st.shared.f32 [%rd8], %f0;
L_SK_BAR:
    bar.sync 0;

    setp.ne.u32 %p0, %r3, 0;
    @%p0 bra L_SK_EX;

    // Thread 0 computes rs = rsqrt(sum_sq / wide + eps)
    mov.u64 %rd8, s_warp;
    ld.shared.f32 %f0, [%rd8 + 0];
    ld.shared.f32 %f1, [%rd8 + 4];
    ld.shared.f32 %f2, [%rd8 + 8];
    ld.shared.f32 %f3, [%rd8 + 12];
    add.f32 %f0, %f0, %f1;
    add.f32 %f2, %f2, %f3;
    add.f32 %f0, %f0, %f2;
    cvt.rn.f32.u32 %f1, %r0;
    div.rn.f32 %f0, %f0, %f1;
    add.f32 %f0, %f0, %f14;
    sqrt.rn.f32 %f0, %f0;
    rcp.rn.f32 %f16, %f0;         // %f16 = rs!

    // Load scales sc0, sc1, sc2 from p_sb[0..3], base_ptr = p_sb + 12
    ld.global.nc.f32 %f17, [%rd2 + 0];
    ld.global.nc.f32 %f18, [%rd2 + 4];
    ld.global.nc.f32 %f19, [%rd2 + 8];
    add.u64 %rd10, %rd2, 12;      // base[0..24]

    // mix_m = p_raw_mix + m * 24 * 4
    mul.wide.u32 %rd11, %r2, 96;
    add.u64 %rd11, %rd1, %rd11;

    // pre_m = p_pre_out + m * 16, post_m = p_post_out + m * 16, comb_m = p_comb_out + m * 64
    mul.wide.u32 %rd12, %r2, 16;
    add.u64 %rd13, %rd3, %rd12;   // pre_m
    add.u64 %rd14, %rd4, %rd12;   // post_m
    mul.wide.u32 %rd15, %r2, 64;
    add.u64 %rd15, %rd5, %rd15;   // comb_m

    // pre[0..4] & post[0..4]
    mov.u32 %r6, 0;
L_SK_PP:
    setp.ge.u32 %p1, %r6, 4;
    @%p1 bra L_SK_COMB_INIT;
    cvt.u64.u32 %rd7, %r6; shl.b64 %rd7, %rd7, 2;
    add.u64 %rd8, %rd11, %rd7; ld.global.nc.f32 %f1, [%rd8];
    add.u64 %rd9, %rd10, %rd7; ld.global.nc.f32 %f2, [%rd9];
    mul.f32 %f1, %f1, %f16;
    fma.rn.f32 %f1, %f1, %f17, %f2;
    mul.f32 %f1, %f1, 0fBFB8AA3B; // -log2(e)
    ex2.approx.f32 %f1, %f1;
    add.f32 %f1, %f1, 1.0;
    rcp.rn.f32 %f1, %f1;
    add.f32 %f1, %f1, %f15;       // sigmoid(...) + hc_eps
    add.u64 %rd8, %rd13, %rd7; st.global.f32 [%rd8], %f1;

    add.u64 %rd8, %rd11, %rd7; ld.global.nc.f32 %f1, [%rd8 + 16];
    add.u64 %rd9, %rd10, %rd7; ld.global.nc.f32 %f2, [%rd9 + 16];
    mul.f32 %f1, %f1, %f16;
    fma.rn.f32 %f1, %f1, %f18, %f2;
    mul.f32 %f1, %f1, 0fBFB8AA3B;
    ex2.approx.f32 %f1, %f1;
    add.f32 %f1, %f1, 1.0;
    rcp.rn.f32 %f1, %f1;
    add.f32 %f1, %f1, %f1;        // 2.0 * sigmoid(...)
    add.u64 %rd8, %rd14, %rd7; st.global.f32 [%rd8], %f1;

    add.u32 %r6, %r6, 1;
    bra L_SK_PP;

L_SK_COMB_INIT:
    // Row softmax + hc_eps into s_comb[0..16]
    mov.u64 %rd16, s_comb;
    mov.u32 %r6, 0;               // r = 0..3
L_SK_R0:
    setp.ge.u32 %p1, %r6, 4;
    @%p1 bra L_SK_C0;
    shl.b32 %r7, %r6, 2;          // r * 4
    cvt.u64.u32 %rd7, %r7; shl.b64 %rd7, %rd7, 2;
    add.u64 %rd8, %rd11, %rd7; add.u64 %rd8, %rd8, 32;  // mix[8 + r*4]
    add.u64 %rd9, %rd10, %rd7; add.u64 %rd9, %rd9, 32;  // base[8 + r*4]
    ld.global.nc.f32 %f1, [%rd8 +  0]; ld.global.nc.f32 %f5, [%rd9 +  0]; mul.f32 %f1, %f1, %f16; fma.rn.f32 %f1, %f1, %f19, %f5;
    ld.global.nc.f32 %f2, [%rd8 +  4]; ld.global.nc.f32 %f5, [%rd9 +  4]; mul.f32 %f2, %f2, %f16; fma.rn.f32 %f2, %f2, %f19, %f5;
    ld.global.nc.f32 %f3, [%rd8 +  8]; ld.global.nc.f32 %f5, [%rd9 +  8]; mul.f32 %f3, %f3, %f16; fma.rn.f32 %f3, %f3, %f19, %f5;
    ld.global.nc.f32 %f4, [%rd8 + 12]; ld.global.nc.f32 %f5, [%rd9 + 12]; mul.f32 %f4, %f4, %f16; fma.rn.f32 %f4, %f4, %f19, %f5;
    max.f32 %f5, %f1, %f2; max.f32 %f6, %f3, %f4; max.f32 %f5, %f5, %f6;
    sub.f32 %f1, %f1, %f5; mul.f32 %f1, %f1, 0f3FB8AA3B; ex2.approx.f32 %f1, %f1;
    sub.f32 %f2, %f2, %f5; mul.f32 %f2, %f2, 0f3FB8AA3B; ex2.approx.f32 %f2, %f2;
    sub.f32 %f3, %f3, %f5; mul.f32 %f3, %f3, 0f3FB8AA3B; ex2.approx.f32 %f3, %f3;
    sub.f32 %f4, %f4, %f5; mul.f32 %f4, %f4, 0f3FB8AA3B; ex2.approx.f32 %f4, %f4;
    add.f32 %f6, %f1, %f2; add.f32 %f7, %f3, %f4; add.f32 %f6, %f6, %f7;
    max.f32 %f6, %f6, 0f1E3CE508; // max(sum, 1e-20)
    rcp.rn.f32 %f6, %f6;
    fma.rn.f32 %f1, %f1, %f6, %f15;
    fma.rn.f32 %f2, %f2, %f6, %f15;
    fma.rn.f32 %f3, %f3, %f6, %f15;
    fma.rn.f32 %f4, %f4, %f6, %f15;
    add.u64 %rd17, %rd16, %rd7;
    st.shared.f32 [%rd17 +  0], %f1;
    st.shared.f32 [%rd17 +  4], %f2;
    st.shared.f32 [%rd17 +  8], %f3;
    st.shared.f32 [%rd17 + 12], %f4;
    add.u32 %r6, %r6, 1;
    bra L_SK_R0;

L_SK_C0:
    // First col norm
    mov.u32 %r6, 0;
L_SK_C0L:
    setp.ge.u32 %p1, %r6, 4;
    @%p1 bra L_SK_ITER_INIT;
    cvt.u64.u32 %rd7, %r6; shl.b64 %rd7, %rd7, 2; add.u64 %rd17, %rd16, %rd7;
    ld.shared.f32 %f1, [%rd17 +  0];
    ld.shared.f32 %f2, [%rd17 + 16];
    ld.shared.f32 %f3, [%rd17 + 32];
    ld.shared.f32 %f4, [%rd17 + 48];
    add.f32 %f5, %f1, %f2; add.f32 %f6, %f3, %f4; add.f32 %f5, %f5, %f6; add.f32 %f5, %f5, %f15;
    rcp.rn.f32 %f5, %f5;
    mul.f32 %f1, %f1, %f5; st.shared.f32 [%rd17 +  0], %f1;
    mul.f32 %f2, %f2, %f5; st.shared.f32 [%rd17 + 16], %f2;
    mul.f32 %f3, %f3, %f5; st.shared.f32 [%rd17 + 32], %f3;
    mul.f32 %f4, %f4, %f5; st.shared.f32 [%rd17 + 48], %f4;
    add.u32 %r6, %r6, 1;
    bra L_SK_C0L;

L_SK_ITER_INIT:
    mov.u32 %r8, 1;               // iter = 1..iters-1
L_SK_ITER:
    setp.ge.u32 %p2, %r8, %r1;
    @%p2 bra L_SK_WRITE_COMB;
    // Row norm
    mov.u32 %r6, 0;
L_SK_RN:
    setp.ge.u32 %p1, %r6, 4;
    @%p1 bra L_SK_CN_INIT;
    shl.b32 %r7, %r6, 4; cvt.u64.u32 %rd7, %r7; add.u64 %rd17, %rd16, %rd7;
    ld.shared.f32 %f1, [%rd17 +  0];
    ld.shared.f32 %f2, [%rd17 +  4];
    ld.shared.f32 %f3, [%rd17 +  8];
    ld.shared.f32 %f4, [%rd17 + 12];
    add.f32 %f5, %f1, %f2; add.f32 %f6, %f3, %f4; add.f32 %f5, %f5, %f6; add.f32 %f5, %f5, %f15;
    rcp.rn.f32 %f5, %f5;
    mul.f32 %f1, %f1, %f5; st.shared.f32 [%rd17 +  0], %f1;
    mul.f32 %f2, %f2, %f5; st.shared.f32 [%rd17 +  4], %f2;
    mul.f32 %f3, %f3, %f5; st.shared.f32 [%rd17 +  8], %f3;
    mul.f32 %f4, %f4, %f5; st.shared.f32 [%rd17 + 12], %f4;
    add.u32 %r6, %r6, 1;
    bra L_SK_RN;
L_SK_CN_INIT:
    mov.u32 %r6, 0;
L_SK_CN:
    setp.ge.u32 %p1, %r6, 4;
    @%p1 bra L_SK_ITER_NEXT;
    cvt.u64.u32 %rd7, %r6; shl.b64 %rd7, %rd7, 2; add.u64 %rd17, %rd16, %rd7;
    ld.shared.f32 %f1, [%rd17 +  0];
    ld.shared.f32 %f2, [%rd17 + 16];
    ld.shared.f32 %f3, [%rd17 + 32];
    ld.shared.f32 %f4, [%rd17 + 48];
    add.f32 %f5, %f1, %f2; add.f32 %f6, %f3, %f4; add.f32 %f5, %f5, %f6; add.f32 %f5, %f5, %f15;
    rcp.rn.f32 %f5, %f5;
    mul.f32 %f1, %f1, %f5; st.shared.f32 [%rd17 +  0], %f1;
    mul.f32 %f2, %f2, %f5; st.shared.f32 [%rd17 + 16], %f2;
    mul.f32 %f3, %f3, %f5; st.shared.f32 [%rd17 + 32], %f3;
    mul.f32 %f4, %f4, %f5; st.shared.f32 [%rd17 + 48], %f4;
    add.u32 %r6, %r6, 1;
    bra L_SK_CN;
L_SK_ITER_NEXT:
    add.u32 %r8, %r8, 1;
    bra L_SK_ITER;

L_SK_WRITE_COMB:
    mov.u32 %r6, 0;
L_SK_WC:
    setp.ge.u32 %p1, %r6, 16;
    @%p1 bra L_SK_EX;
    cvt.u64.u32 %rd7, %r6; shl.b64 %rd7, %rd7, 2;
    add.u64 %rd8, %rd16, %rd7; ld.shared.f32 %f1, [%rd8];
    add.u64 %rd9, %rd15, %rd7; st.global.f32 [%rd9], %f1;
    add.u32 %r6, %r6, 1;
    bra L_SK_WC;
L_SK_EX:
    ret;
}

// ============================================================================
// 12. dsv41_mean_streams_f32: DSpark target tap capture (mean over 4 mHC streams)
//     grid_x = ceil(dim/256), grid_y = batch_m, block_x = 256
//     taps[m * 3 * dim + tap_slot * dim + d] = 0.25 * sum_{s=0..3} h[m, s, d]
// ============================================================================
.visible .entry dsv41_mean_streams_f32(
    .param .u64 p_h,
    .param .u64 p_taps,
    .param .u32 p_dim,
    .param .u32 p_tap_slot
)
{
    .reg .pred %p0;
    .reg .u32 %r<8>;
    .reg .u64 %rd<10>;
    .reg .f32 %f<6>;

    ld.param.u64 %rd0, [p_h];
    ld.param.u64 %rd1, [p_taps];
    ld.param.u32 %r0, [p_dim];
    ld.param.u32 %r1, [p_tap_slot];

    mov.u32 %r2, %ctaid.x;
    mov.u32 %r3, %tid.x;
    mad.lo.u32 %r4, %r2, 256, %r3; // d
    setp.ge.u32 %p0, %r4, %r0;
    @%p0 bra L_MS_EX;

    mov.u32 %r5, %ctaid.y;         // m
    // h base = (m * 4 * dim + d) * 4, stride = dim * 4
    mul.lo.u32 %r6, %r5, %r0;
    shl.b32 %r6, %r6, 2;
    add.u32 %r6, %r6, %r4;
    cvt.u64.u32 %rd2, %r6; shl.b64 %rd2, %rd2, 2;
    add.u64 %rd2, %rd0, %rd2;
    cvt.u64.u32 %rd3, %r0; shl.b64 %rd3, %rd3, 2;

    ld.global.nc.f32 %f0, [%rd2]; add.u64 %rd2, %rd2, %rd3;
    ld.global.nc.f32 %f1, [%rd2]; add.u64 %rd2, %rd2, %rd3;
    ld.global.nc.f32 %f2, [%rd2]; add.u64 %rd2, %rd2, %rd3;
    ld.global.nc.f32 %f3, [%rd2];
    add.f32 %f0, %f0, %f1;
    add.f32 %f2, %f2, %f3;
    add.f32 %f0, %f0, %f2;
    mul.f32 %f0, %f0, 0f3E800000; // * 0.25

    // out_idx = (m * 3 + tap_slot) * dim + d
    mul.lo.u32 %r7, %r5, 3;
    add.u32 %r7, %r7, %r1;
    mad.lo.u32 %r7, %r7, %r0, %r4;
    cvt.u64.u32 %rd4, %r7; shl.b64 %rd4, %rd4, 2;
    add.u64 %rd4, %rd1, %rd4;
    st.global.f32 [%rd4], %f0;
L_MS_EX:
    ret;
}

// ============================================================================
// 13. dsv41_mhc_collapse_f32: Plain 4-stream collapse without RMSNorm (for DSpark xc)
//     grid_x = ceil(dim/256), grid_y = batch_m, block_x = 256
// ============================================================================
.visible .entry dsv41_mhc_collapse_f32(
    .param .u64 p_h,
    .param .u64 p_pre,
    .param .u64 p_out,
    .param .u32 p_dim
)
{
    .reg .pred %p0;
    .reg .u32 %r<8>;
    .reg .u64 %rd<10>;
    .reg .f32 %f<10>;

    ld.param.u64 %rd0, [p_h];
    ld.param.u64 %rd1, [p_pre];
    ld.param.u64 %rd2, [p_out];
    ld.param.u32 %r0, [p_dim];

    mov.u32 %r1, %ctaid.x;
    mov.u32 %r2, %tid.x;
    mad.lo.u32 %r3, %r1, 256, %r2;
    setp.ge.u32 %p0, %r3, %r0;
    @%p0 bra L_CO_EX;

    mov.u32 %r4, %ctaid.y;        // m
    mul.wide.u32 %rd3, %r4, 16;
    add.u64 %rd3, %rd1, %rd3;
    ld.global.nc.f32 %f0, [%rd3 +  0];
    ld.global.nc.f32 %f1, [%rd3 +  4];
    ld.global.nc.f32 %f2, [%rd3 +  8];
    ld.global.nc.f32 %f3, [%rd3 + 12];

    mul.lo.u32 %r5, %r4, %r0;
    shl.b32 %r5, %r5, 2;
    add.u32 %r5, %r5, %r3;
    cvt.u64.u32 %rd4, %r5; shl.b64 %rd4, %rd4, 2;
    add.u64 %rd4, %rd0, %rd4;
    cvt.u64.u32 %rd5, %r0; shl.b64 %rd5, %rd5, 2;

    ld.global.nc.f32 %f4, [%rd4]; add.u64 %rd4, %rd4, %rd5;
    ld.global.nc.f32 %f5, [%rd4]; add.u64 %rd4, %rd4, %rd5;
    ld.global.nc.f32 %f6, [%rd4]; add.u64 %rd4, %rd4, %rd5;
    ld.global.nc.f32 %f7, [%rd4];
    mul.f32 %f8, %f0, %f4;
    fma.rn.f32 %f8, %f1, %f5, %f8;
    fma.rn.f32 %f8, %f2, %f6, %f8;
    fma.rn.f32 %f8, %f3, %f7, %f8;

    mad.lo.u32 %r6, %r4, %r0, %r3;
    cvt.u64.u32 %rd6, %r6; shl.b64 %rd6, %rd6, 2;
    add.u64 %rd6, %rd2, %rd6;
    st.global.f32 [%rd6], %f8;
L_CO_EX:
    ret;
}

// ============================================================================
// 14. dsv41_csa2_ratio2_merge_f32: Zero-sync on-GPU softmax-weighted 2-token
//     CSA2 compression! grid_x = ceil(hd/256), grid_y = full_groups, block_x = 256
//     out[fg, d] = (e0 * kv[2*fg, d] + e1 * kv[2*fg+1, d]) / max(e0 + e1, 1e-20)
// ============================================================================
.visible .entry dsv41_csa2_ratio2_merge_f32(
    .param .u64 p_raw_kv,
    .param .u64 p_raw_g,
    .param .u64 p_out,
    .param .u32 p_hd
)
{
    .reg .pred %p0;
    .reg .u32 %r<8>;
    .reg .u64 %rd<10>;
    .reg .f32 %f<11>;

    ld.param.u64 %rd0, [p_raw_kv];
    ld.param.u64 %rd1, [p_raw_g];
    ld.param.u64 %rd2, [p_out];
    ld.param.u32 %r0, [p_hd];

    mov.u32 %r1, %ctaid.x;
    mov.u32 %r2, %tid.x;
    mad.lo.u32 %r3, %r1, 256, %r2;  // d
    setp.ge.u32 %p0, %r3, %r0;
    @%p0 bra L_CM_EX;

    mov.u32 %r4, %ctaid.y;          // fg
    shl.b32 %r5, %r4, 1;            // 2 * fg
    mad.lo.u32 %r6, %r5, %r0, %r3;  // (2*fg)*hd + d
    cvt.u64.u32 %rd3, %r6; shl.b64 %rd3, %rd3, 2;
    cvt.u64.u32 %rd4, %r0; shl.b64 %rd4, %rd4, 2; // hd * 4

    add.u64 %rd5, %rd0, %rd3;
    ld.global.nc.f32 %f0, [%rd5];                 // k0
    add.u64 %rd5, %rd5, %rd4;
    ld.global.nc.f32 %f1, [%rd5];                 // k1

    add.u64 %rd6, %rd1, %rd3;
    ld.global.nc.f32 %f2, [%rd6];                 // s0
    add.u64 %rd6, %rd6, %rd4;
    ld.global.nc.f32 %f3, [%rd6];                 // s1

    max.f32 %f4, %f2, %f3;                        // mx
    sub.f32 %f5, %f2, %f4; mul.f32 %f5, %f5, 0f3FB8AA3B; ex2.approx.f32 %f5, %f5; // e0
    sub.f32 %f6, %f3, %f4; mul.f32 %f6, %f6, 0f3FB8AA3B; ex2.approx.f32 %f6, %f6; // e1
    add.f32 %f7, %f5, %f6;
    max.f32 %f7, %f7, 0f1E6CE3EE;                 // max(e0+e1, 1e-20)
    mul.f32 %f8, %f5, %f0;
    fma.rn.f32 %f8, %f6, %f1, %f8;
    div.rn.f32 %f9, %f8, %f7;

    mad.lo.u32 %r7, %r4, %r0, %r3;                // fg*hd + d
    cvt.u64.u32 %rd7, %r7; shl.b64 %rd7, %rd7, 2;
    add.u64 %rd7, %rd2, %rd7;
    st.global.f32 [%rd7], %f9;
L_CM_EX:
    ret;
}

// ============================================================================
// 15. dsv41_transpose_2d_f32: [A, B, D] -> [B, A, D] (replaces 3,840 DtoD copies in wo_a!)
//     grid_x = ceil(D / 256), grid_y = A * B, block_x = 256
// ============================================================================
.visible .entry dsv41_transpose_2d_f32(
    .param .u64 p_src,
    .param .u64 p_dst,
    .param .u32 p_dim_a,
    .param .u32 p_dim_b,
    .param .u32 p_inner_dim
)
{
    .reg .pred %p0;
    .reg .u32 %r<10>;
    .reg .u64 %rd<6>;
    .reg .f32 %f0;

    ld.param.u64 %rd0, [p_src];
    ld.param.u64 %rd1, [p_dst];
    ld.param.u32 %r0, [p_dim_a];
    ld.param.u32 %r1, [p_dim_b];
    ld.param.u32 %r2, [p_inner_dim];

    mov.u32 %r3, %ctaid.x;
    mov.u32 %r4, %tid.x;
    mad.lo.u32 %r3, %r3, 256, %r4;   // d
    setp.ge.u32 %p0, %r3, %r2;
    @%p0 bra L_TR2D_EX;

    mov.u32 %r5, %ctaid.y;           // ab = a * B + b
    div.u32 %r6, %r5, %r1;           // a
    rem.u32 %r7, %r5, %r1;           // b

    mad.lo.u32 %r8, %r5, %r2, %r3;   // (a * B + b) * D + d
    mad.lo.u32 %r9, %r7, %r0, %r6;   // b * A + a
    mad.lo.u32 %r9, %r9, %r2, %r3;   // (b * A + a) * D + d

    cvt.u64.u32 %rd2, %r8; shl.b64 %rd2, %rd2, 2; add.u64 %rd2, %rd0, %rd2;
    cvt.u64.u32 %rd3, %r9; shl.b64 %rd3, %rd3, 2; add.u64 %rd3, %rd1, %rd3;
    ld.global.nc.f32 %f0, [%rd2];
    st.global.f32 [%rd3], %f0;
L_TR2D_EX:
    ret;
}

// ============================================================================
// 16. f16_gemm_batch_f32: Vectorized 4-wide batched FP16 GEMM (1 <= M <= 8, cols % 4 == 0)
//     Reads W_f16 ONCE with ld.global.nc.v2.u32 and reuses across ALL M tokens!
//     grid_x = ceil(rows / 4), block_x = 128 (4 warps = 4 rows/CTA)
// ============================================================================
.visible .entry f16_gemm_batch_f32(
    .param .u64 p_w_f16,
    .param .u64 p_x_f32,
    .param .u64 p_y_f32,
    .param .u32 p_rows,
    .param .u32 p_cols,
    .param .u32 p_batch_m
)
{
    .reg .pred %p<4>;
    .reg .u16 %rs<4>;
    .reg .f16 %h<4>;
    .reg .u32 %r<16>;
    .reg .u64 %rd<14>;
    .reg .f32 %f<10>;
    .reg .f32 %a<8>;

    ld.param.u64 %rd0, [p_w_f16];
    ld.param.u64 %rd1, [p_x_f32];
    ld.param.u64 %rd2, [p_y_f32];
    ld.param.u32 %r0, [p_rows];
    ld.param.u32 %r1, [p_cols];
    ld.param.u32 %r2, [p_batch_m];

    mov.u32 %r3, %ctaid.x;
    mov.u32 %r4, %tid.x;
    shr.u32 %r5, %r4, 5;             // warp 0..3
    and.b32 %r6, %r4, 31;            // lane 0..31
    shl.b32 %r7, %r3, 2;
    add.u32 %r7, %r7, %r5;           // row
    setp.ge.u32 %p0, %r7, %r0;
    @%p0 bra L_F16B_EX;

    mul.wide.u32 %rd3, %r7, %r1;
    shl.b64 %rd3, %rd3, 1;
    add.u64 %rd4, %rd0, %rd3;        // w_row
    cvt.u64.u32 %rd10, %r1; shl.b64 %rd10, %rd10, 2; // x_stride = cols * 4
    cvt.u64.u32 %rd11, %r0; shl.b64 %rd11, %rd11, 2; // y_stride = rows * 4

    mov.f32 %a0, 0.0; mov.f32 %a1, 0.0; mov.f32 %a2, 0.0; mov.f32 %a3, 0.0;
    mov.f32 %a4, 0.0; mov.f32 %a5, 0.0; mov.f32 %a6, 0.0; mov.f32 %a7, 0.0;

    shl.b32 %r8, %r6, 2;             // k = lane * 4
L_F16B_LOOP:
    setp.ge.u32 %p1, %r8, %r1;
    @%p1 bra L_F16B_RED;
    cvt.u64.u32 %rd5, %r8;
    shl.b64 %rd6, %rd5, 1; add.u64 %rd6, %rd4, %rd6;
    ld.global.nc.v2.u32 {%r10, %r11}, [%rd6];

    cvt.u16.u32 %rs0, %r10; mov.b16 %h0, %rs0; cvt.f32.f16 %f0, %h0;
    shr.u32 %r12, %r10, 16; cvt.u16.u32 %rs1, %r12; mov.b16 %h1, %rs1; cvt.f32.f16 %f1, %h1;
    cvt.u16.u32 %rs2, %r11; mov.b16 %h2, %rs2; cvt.f32.f16 %f2, %h2;
    shr.u32 %r13, %r11, 16; cvt.u16.u32 %rs3, %r13; mov.b16 %h3, %rs3; cvt.f32.f16 %f3, %h3;

    shl.b64 %rd7, %rd5, 2; add.u64 %rd7, %rd1, %rd7;
    ld.global.nc.v4.f32 {%f4, %f5, %f6, %f7}, [%rd7];
    fma.rn.f32 %a0, %f0, %f4, %a0; fma.rn.f32 %a0, %f1, %f5, %a0;
    fma.rn.f32 %a0, %f2, %f6, %a0; fma.rn.f32 %a0, %f3, %f7, %a0;

    setp.le.u32 %p2, %r2, 1; @%p2 bra L_F16B_NEXT;
    add.u64 %rd7, %rd7, %rd10; ld.global.nc.v4.f32 {%f4, %f5, %f6, %f7}, [%rd7];
    fma.rn.f32 %a1, %f0, %f4, %a1; fma.rn.f32 %a1, %f1, %f5, %a1;
    fma.rn.f32 %a1, %f2, %f6, %a1; fma.rn.f32 %a1, %f3, %f7, %a1;

    setp.le.u32 %p2, %r2, 2; @%p2 bra L_F16B_NEXT;
    add.u64 %rd7, %rd7, %rd10; ld.global.nc.v4.f32 {%f4, %f5, %f6, %f7}, [%rd7];
    fma.rn.f32 %a2, %f0, %f4, %a2; fma.rn.f32 %a2, %f1, %f5, %a2;
    fma.rn.f32 %a2, %f2, %f6, %a2; fma.rn.f32 %a2, %f3, %f7, %a2;

    setp.le.u32 %p2, %r2, 3; @%p2 bra L_F16B_NEXT;
    add.u64 %rd7, %rd7, %rd10; ld.global.nc.v4.f32 {%f4, %f5, %f6, %f7}, [%rd7];
    fma.rn.f32 %a3, %f0, %f4, %a3; fma.rn.f32 %a3, %f1, %f5, %a3;
    fma.rn.f32 %a3, %f2, %f6, %a3; fma.rn.f32 %a3, %f3, %f7, %a3;

    setp.le.u32 %p2, %r2, 4; @%p2 bra L_F16B_NEXT;
    add.u64 %rd7, %rd7, %rd10; ld.global.nc.v4.f32 {%f4, %f5, %f6, %f7}, [%rd7];
    fma.rn.f32 %a4, %f0, %f4, %a4; fma.rn.f32 %a4, %f1, %f5, %a4;
    fma.rn.f32 %a4, %f2, %f6, %a4; fma.rn.f32 %a4, %f3, %f7, %a4;

    setp.le.u32 %p2, %r2, 5; @%p2 bra L_F16B_NEXT;
    add.u64 %rd7, %rd7, %rd10; ld.global.nc.v4.f32 {%f4, %f5, %f6, %f7}, [%rd7];
    fma.rn.f32 %a5, %f0, %f4, %a5; fma.rn.f32 %a5, %f1, %f5, %a5;
    fma.rn.f32 %a5, %f2, %f6, %a5; fma.rn.f32 %a5, %f3, %f7, %a5;

    setp.le.u32 %p2, %r2, 6; @%p2 bra L_F16B_NEXT;
    add.u64 %rd7, %rd7, %rd10; ld.global.nc.v4.f32 {%f4, %f5, %f6, %f7}, [%rd7];
    fma.rn.f32 %a6, %f0, %f4, %a6; fma.rn.f32 %a6, %f1, %f5, %a6;
    fma.rn.f32 %a6, %f2, %f6, %a6; fma.rn.f32 %a6, %f3, %f7, %a6;

    setp.le.u32 %p2, %r2, 7; @%p2 bra L_F16B_NEXT;
    add.u64 %rd7, %rd7, %rd10; ld.global.nc.v4.f32 {%f4, %f5, %f6, %f7}, [%rd7];
    fma.rn.f32 %a7, %f0, %f4, %a7; fma.rn.f32 %a7, %f1, %f5, %a7;
    fma.rn.f32 %a7, %f2, %f6, %a7; fma.rn.f32 %a7, %f3, %f7, %a7;

L_F16B_NEXT:
    add.u32 %r8, %r8, 128;
    bra L_F16B_LOOP;

L_F16B_RED:
    cvt.u64.u32 %rd8, %r7; shl.b64 %rd8, %rd8, 2; add.u64 %rd9, %rd2, %rd8;
    setp.eq.u32 %p3, %r6, 0;

    shfl.sync.bfly.b32 %f8, %a0, 16, 0x1f, 0xffffffff; add.f32 %a0, %a0, %f8;
    shfl.sync.bfly.b32 %f8, %a0,  8, 0x1f, 0xffffffff; add.f32 %a0, %a0, %f8;
    shfl.sync.bfly.b32 %f8, %a0,  4, 0x1f, 0xffffffff; add.f32 %a0, %a0, %f8;
    shfl.sync.bfly.b32 %f8, %a0,  2, 0x1f, 0xffffffff; add.f32 %a0, %a0, %f8;
    shfl.sync.bfly.b32 %f8, %a0,  1, 0x1f, 0xffffffff; add.f32 %a0, %a0, %f8;
    @%p3 st.global.f32 [%rd9], %a0;

    setp.le.u32 %p2, %r2, 1; @%p2 bra L_F16B_EX;
    add.u64 %rd9, %rd9, %rd11;
    shfl.sync.bfly.b32 %f8, %a1, 16, 0x1f, 0xffffffff; add.f32 %a1, %a1, %f8;
    shfl.sync.bfly.b32 %f8, %a1,  8, 0x1f, 0xffffffff; add.f32 %a1, %a1, %f8;
    shfl.sync.bfly.b32 %f8, %a1,  4, 0x1f, 0xffffffff; add.f32 %a1, %a1, %f8;
    shfl.sync.bfly.b32 %f8, %a1,  2, 0x1f, 0xffffffff; add.f32 %a1, %a1, %f8;
    shfl.sync.bfly.b32 %f8, %a1,  1, 0x1f, 0xffffffff; add.f32 %a1, %a1, %f8;
    @%p3 st.global.f32 [%rd9], %a1;

    setp.le.u32 %p2, %r2, 2; @%p2 bra L_F16B_EX;
    add.u64 %rd9, %rd9, %rd11;
    shfl.sync.bfly.b32 %f8, %a2, 16, 0x1f, 0xffffffff; add.f32 %a2, %a2, %f8;
    shfl.sync.bfly.b32 %f8, %a2,  8, 0x1f, 0xffffffff; add.f32 %a2, %a2, %f8;
    shfl.sync.bfly.b32 %f8, %a2,  4, 0x1f, 0xffffffff; add.f32 %a2, %a2, %f8;
    shfl.sync.bfly.b32 %f8, %a2,  2, 0x1f, 0xffffffff; add.f32 %a2, %a2, %f8;
    shfl.sync.bfly.b32 %f8, %a2,  1, 0x1f, 0xffffffff; add.f32 %a2, %a2, %f8;
    @%p3 st.global.f32 [%rd9], %a2;

    setp.le.u32 %p2, %r2, 3; @%p2 bra L_F16B_EX;
    add.u64 %rd9, %rd9, %rd11;
    shfl.sync.bfly.b32 %f8, %a3, 16, 0x1f, 0xffffffff; add.f32 %a3, %a3, %f8;
    shfl.sync.bfly.b32 %f8, %a3,  8, 0x1f, 0xffffffff; add.f32 %a3, %a3, %f8;
    shfl.sync.bfly.b32 %f8, %a3,  4, 0x1f, 0xffffffff; add.f32 %a3, %a3, %f8;
    shfl.sync.bfly.b32 %f8, %a3,  2, 0x1f, 0xffffffff; add.f32 %a3, %a3, %f8;
    shfl.sync.bfly.b32 %f8, %a3,  1, 0x1f, 0xffffffff; add.f32 %a3, %a3, %f8;
    @%p3 st.global.f32 [%rd9], %a3;

    setp.le.u32 %p2, %r2, 4; @%p2 bra L_F16B_EX;
    add.u64 %rd9, %rd9, %rd11;
    shfl.sync.bfly.b32 %f8, %a4, 16, 0x1f, 0xffffffff; add.f32 %a4, %a4, %f8;
    shfl.sync.bfly.b32 %f8, %a4,  8, 0x1f, 0xffffffff; add.f32 %a4, %a4, %f8;
    shfl.sync.bfly.b32 %f8, %a4,  4, 0x1f, 0xffffffff; add.f32 %a4, %a4, %f8;
    shfl.sync.bfly.b32 %f8, %a4,  2, 0x1f, 0xffffffff; add.f32 %a4, %a4, %f8;
    shfl.sync.bfly.b32 %f8, %a4,  1, 0x1f, 0xffffffff; add.f32 %a4, %a4, %f8;
    @%p3 st.global.f32 [%rd9], %a4;

    setp.le.u32 %p2, %r2, 5; @%p2 bra L_F16B_EX;
    add.u64 %rd9, %rd9, %rd11;
    shfl.sync.bfly.b32 %f8, %a5, 16, 0x1f, 0xffffffff; add.f32 %a5, %a5, %f8;
    shfl.sync.bfly.b32 %f8, %a5,  8, 0x1f, 0xffffffff; add.f32 %a5, %a5, %f8;
    shfl.sync.bfly.b32 %f8, %a5,  4, 0x1f, 0xffffffff; add.f32 %a5, %a5, %f8;
    shfl.sync.bfly.b32 %f8, %a5,  2, 0x1f, 0xffffffff; add.f32 %a5, %a5, %f8;
    shfl.sync.bfly.b32 %f8, %a5,  1, 0x1f, 0xffffffff; add.f32 %a5, %a5, %f8;
    @%p3 st.global.f32 [%rd9], %a5;

    setp.le.u32 %p2, %r2, 6; @%p2 bra L_F16B_EX;
    add.u64 %rd9, %rd9, %rd11;
    shfl.sync.bfly.b32 %f8, %a6, 16, 0x1f, 0xffffffff; add.f32 %a6, %a6, %f8;
    shfl.sync.bfly.b32 %f8, %a6,  8, 0x1f, 0xffffffff; add.f32 %a6, %a6, %f8;
    shfl.sync.bfly.b32 %f8, %a6,  4, 0x1f, 0xffffffff; add.f32 %a6, %a6, %f8;
    shfl.sync.bfly.b32 %f8, %a6,  2, 0x1f, 0xffffffff; add.f32 %a6, %a6, %f8;
    shfl.sync.bfly.b32 %f8, %a6,  1, 0x1f, 0xffffffff; add.f32 %a6, %a6, %f8;
    @%p3 st.global.f32 [%rd9], %a6;

    setp.le.u32 %p2, %r2, 7; @%p2 bra L_F16B_EX;
    add.u64 %rd9, %rd9, %rd11;
    shfl.sync.bfly.b32 %f8, %a7, 16, 0x1f, 0xffffffff; add.f32 %a7, %a7, %f8;
    shfl.sync.bfly.b32 %f8, %a7,  8, 0x1f, 0xffffffff; add.f32 %a7, %a7, %f8;
    shfl.sync.bfly.b32 %f8, %a7,  4, 0x1f, 0xffffffff; add.f32 %a7, %a7, %f8;
    shfl.sync.bfly.b32 %f8, %a7,  2, 0x1f, 0xffffffff; add.f32 %a7, %a7, %f8;
    shfl.sync.bfly.b32 %f8, %a7,  1, 0x1f, 0xffffffff; add.f32 %a7, %a7, %f8;
    @%p3 st.global.f32 [%rd9], %a7;

L_F16B_EX:
    ret;
}

// ============================================================================
// 17. f32_gemm_batch_f32: High-Occupancy 128-bit Vectorized Batched FP32 GEMM
//     (1 <= M <= 8, cols % 4 == 0). Designed for mHC `hc_mixes` (24 x 20480)!
//     grid_x = rows (24 CTAs vs 6!), block_x = 256 (8 warps/row, 4-wide v4.f32!)
// ============================================================================
.visible .entry f32_gemm_batch_f32(
    .param .u64 p_w_f32,
    .param .u64 p_x_f32,
    .param .u64 p_y_f32,
    .param .u32 p_rows,
    .param .u32 p_cols,
    .param .u32 p_batch_m
)
{
    .shared .align 16 .f32 s_red[64]; // 8 warps * 8 batch
    .reg .pred %p<4>;
    .reg .u32 %r<12>;
    .reg .u64 %rd<14>;
    .reg .f32 %f<16>;
    .reg .f32 %a<8>;

    ld.param.u64 %rd0, [p_w_f32];
    ld.param.u64 %rd1, [p_x_f32];
    ld.param.u64 %rd2, [p_y_f32];
    ld.param.u32 %r0, [p_rows];
    ld.param.u32 %r1, [p_cols];
    ld.param.u32 %r2, [p_batch_m];

    mov.u32 %r3, %ctaid.x;           // row
    setp.ge.u32 %p0, %r3, %r0;
    @%p0 bra L_F32B_EX;
    mov.u32 %r4, %tid.x;             // 0..255
    shr.u32 %r5, %r4, 5;             // warp 0..7
    and.b32 %r6, %r4, 31;            // lane 0..31

    mul.wide.u32 %rd3, %r3, %r1;
    shl.b64 %rd3, %rd3, 2;
    add.u64 %rd4, %rd0, %rd3;        // w_row
    cvt.u64.u32 %rd10, %r1; shl.b64 %rd10, %rd10, 2; // x_stride = cols * 4

    mov.f32 %a0, 0.0; mov.f32 %a1, 0.0; mov.f32 %a2, 0.0; mov.f32 %a3, 0.0;
    mov.f32 %a4, 0.0; mov.f32 %a5, 0.0; mov.f32 %a6, 0.0; mov.f32 %a7, 0.0;

    shl.b32 %r8, %r4, 2;             // k = tid * 4
L_F32B_LOOP:
    setp.ge.u32 %p1, %r8, %r1;
    @%p1 bra L_F32B_RED;
    cvt.u64.u32 %rd5, %r8; shl.b64 %rd5, %rd5, 2;
    add.u64 %rd6, %rd4, %rd5;
    ld.global.nc.v4.f32 {%f0, %f1, %f2, %f3}, [%rd6];

    add.u64 %rd7, %rd1, %rd5;
    ld.global.nc.v4.f32 {%f4, %f5, %f6, %f7}, [%rd7];
    fma.rn.f32 %a0, %f0, %f4, %a0; fma.rn.f32 %a0, %f1, %f5, %a0;
    fma.rn.f32 %a0, %f2, %f6, %a0; fma.rn.f32 %a0, %f3, %f7, %a0;

    setp.le.u32 %p2, %r2, 1; @%p2 bra L_F32B_NEXT;
    add.u64 %rd7, %rd7, %rd10; ld.global.nc.v4.f32 {%f4, %f5, %f6, %f7}, [%rd7];
    fma.rn.f32 %a1, %f0, %f4, %a1; fma.rn.f32 %a1, %f1, %f5, %a1;
    fma.rn.f32 %a1, %f2, %f6, %a1; fma.rn.f32 %a1, %f3, %f7, %a1;

    setp.le.u32 %p2, %r2, 2; @%p2 bra L_F32B_NEXT;
    add.u64 %rd7, %rd7, %rd10; ld.global.nc.v4.f32 {%f4, %f5, %f6, %f7}, [%rd7];
    fma.rn.f32 %a2, %f0, %f4, %a2; fma.rn.f32 %a2, %f1, %f5, %a2;
    fma.rn.f32 %a2, %f2, %f6, %a2; fma.rn.f32 %a2, %f3, %f7, %a2;

    setp.le.u32 %p2, %r2, 3; @%p2 bra L_F32B_NEXT;
    add.u64 %rd7, %rd7, %rd10; ld.global.nc.v4.f32 {%f4, %f5, %f6, %f7}, [%rd7];
    fma.rn.f32 %a3, %f0, %f4, %a3; fma.rn.f32 %a3, %f1, %f5, %a3;
    fma.rn.f32 %a3, %f2, %f6, %a3; fma.rn.f32 %a3, %f3, %f7, %a3;

    setp.le.u32 %p2, %r2, 4; @%p2 bra L_F32B_NEXT;
    add.u64 %rd7, %rd7, %rd10; ld.global.nc.v4.f32 {%f4, %f5, %f6, %f7}, [%rd7];
    fma.rn.f32 %a4, %f0, %f4, %a4; fma.rn.f32 %a4, %f1, %f5, %a4;
    fma.rn.f32 %a4, %f2, %f6, %a4; fma.rn.f32 %a4, %f3, %f7, %a4;

    setp.le.u32 %p2, %r2, 5; @%p2 bra L_F32B_NEXT;
    add.u64 %rd7, %rd7, %rd10; ld.global.nc.v4.f32 {%f4, %f5, %f6, %f7}, [%rd7];
    fma.rn.f32 %a5, %f0, %f4, %a5; fma.rn.f32 %a5, %f1, %f5, %a5;
    fma.rn.f32 %a5, %f2, %f6, %a5; fma.rn.f32 %a5, %f3, %f7, %a5;

    setp.le.u32 %p2, %r2, 6; @%p2 bra L_F32B_NEXT;
    add.u64 %rd7, %rd7, %rd10; ld.global.nc.v4.f32 {%f4, %f5, %f6, %f7}, [%rd7];
    fma.rn.f32 %a6, %f0, %f4, %a6; fma.rn.f32 %a6, %f1, %f5, %a6;
    fma.rn.f32 %a6, %f2, %f6, %a6; fma.rn.f32 %a6, %f3, %f7, %a6;

    setp.le.u32 %p2, %r2, 7; @%p2 bra L_F32B_NEXT;
    add.u64 %rd7, %rd7, %rd10; ld.global.nc.v4.f32 {%f4, %f5, %f6, %f7}, [%rd7];
    fma.rn.f32 %a7, %f0, %f4, %a7; fma.rn.f32 %a7, %f1, %f5, %a7;
    fma.rn.f32 %a7, %f2, %f6, %a7; fma.rn.f32 %a7, %f3, %f7, %a7;

L_F32B_NEXT:
    add.u32 %r8, %r8, 1024;
    bra L_F32B_LOOP;

L_F32B_RED:
    mov.u64 %rd8, s_red;
    shl.b32 %r9, %r5, 5;             // warp * 32 bytes
    cvt.u64.u32 %rd9, %r9;
    add.u64 %rd8, %rd8, %rd9;
    setp.eq.u32 %p3, %r6, 0;

    shfl.sync.bfly.b32 %f8, %a0, 16, 0x1f, 0xffffffff; add.f32 %a0, %a0, %f8;
    shfl.sync.bfly.b32 %f8, %a0,  8, 0x1f, 0xffffffff; add.f32 %a0, %a0, %f8;
    shfl.sync.bfly.b32 %f8, %a0,  4, 0x1f, 0xffffffff; add.f32 %a0, %a0, %f8;
    shfl.sync.bfly.b32 %f8, %a0,  2, 0x1f, 0xffffffff; add.f32 %a0, %a0, %f8;
    shfl.sync.bfly.b32 %f8, %a0,  1, 0x1f, 0xffffffff; add.f32 %a0, %a0, %f8;
    @%p3 st.shared.f32 [%rd8 + 0], %a0;

    setp.le.u32 %p2, %r2, 1; @%p2 bra L_F32B_SYNC;
    shfl.sync.bfly.b32 %f8, %a1, 16, 0x1f, 0xffffffff; add.f32 %a1, %a1, %f8;
    shfl.sync.bfly.b32 %f8, %a1,  8, 0x1f, 0xffffffff; add.f32 %a1, %a1, %f8;
    shfl.sync.bfly.b32 %f8, %a1,  4, 0x1f, 0xffffffff; add.f32 %a1, %a1, %f8;
    shfl.sync.bfly.b32 %f8, %a1,  2, 0x1f, 0xffffffff; add.f32 %a1, %a1, %f8;
    shfl.sync.bfly.b32 %f8, %a1,  1, 0x1f, 0xffffffff; add.f32 %a1, %a1, %f8;
    @%p3 st.shared.f32 [%rd8 + 4], %a1;

    setp.le.u32 %p2, %r2, 2; @%p2 bra L_F32B_SYNC;
    shfl.sync.bfly.b32 %f8, %a2, 16, 0x1f, 0xffffffff; add.f32 %a2, %a2, %f8;
    shfl.sync.bfly.b32 %f8, %a2,  8, 0x1f, 0xffffffff; add.f32 %a2, %a2, %f8;
    shfl.sync.bfly.b32 %f8, %a2,  4, 0x1f, 0xffffffff; add.f32 %a2, %a2, %f8;
    shfl.sync.bfly.b32 %f8, %a2,  2, 0x1f, 0xffffffff; add.f32 %a2, %a2, %f8;
    shfl.sync.bfly.b32 %f8, %a2,  1, 0x1f, 0xffffffff; add.f32 %a2, %a2, %f8;
    @%p3 st.shared.f32 [%rd8 + 8], %a2;

    setp.le.u32 %p2, %r2, 3; @%p2 bra L_F32B_SYNC;
    shfl.sync.bfly.b32 %f8, %a3, 16, 0x1f, 0xffffffff; add.f32 %a3, %a3, %f8;
    shfl.sync.bfly.b32 %f8, %a3,  8, 0x1f, 0xffffffff; add.f32 %a3, %a3, %f8;
    shfl.sync.bfly.b32 %f8, %a3,  4, 0x1f, 0xffffffff; add.f32 %a3, %a3, %f8;
    shfl.sync.bfly.b32 %f8, %a3,  2, 0x1f, 0xffffffff; add.f32 %a3, %a3, %f8;
    shfl.sync.bfly.b32 %f8, %a3,  1, 0x1f, 0xffffffff; add.f32 %a3, %a3, %f8;
    @%p3 st.shared.f32 [%rd8 + 12], %a3;

    setp.le.u32 %p2, %r2, 4; @%p2 bra L_F32B_SYNC;
    shfl.sync.bfly.b32 %f8, %a4, 16, 0x1f, 0xffffffff; add.f32 %a4, %a4, %f8;
    shfl.sync.bfly.b32 %f8, %a4,  8, 0x1f, 0xffffffff; add.f32 %a4, %a4, %f8;
    shfl.sync.bfly.b32 %f8, %a4,  4, 0x1f, 0xffffffff; add.f32 %a4, %a4, %f8;
    shfl.sync.bfly.b32 %f8, %a4,  2, 0x1f, 0xffffffff; add.f32 %a4, %a4, %f8;
    shfl.sync.bfly.b32 %f8, %a4,  1, 0x1f, 0xffffffff; add.f32 %a4, %a4, %f8;
    @%p3 st.shared.f32 [%rd8 + 16], %a4;

    setp.le.u32 %p2, %r2, 5; @%p2 bra L_F32B_SYNC;
    shfl.sync.bfly.b32 %f8, %a5, 16, 0x1f, 0xffffffff; add.f32 %a5, %a5, %f8;
    shfl.sync.bfly.b32 %f8, %a5,  8, 0x1f, 0xffffffff; add.f32 %a5, %a5, %f8;
    shfl.sync.bfly.b32 %f8, %a5,  4, 0x1f, 0xffffffff; add.f32 %a5, %a5, %f8;
    shfl.sync.bfly.b32 %f8, %a5,  2, 0x1f, 0xffffffff; add.f32 %a5, %a5, %f8;
    shfl.sync.bfly.b32 %f8, %a5,  1, 0x1f, 0xffffffff; add.f32 %a5, %a5, %f8;
    @%p3 st.shared.f32 [%rd8 + 20], %a5;

    setp.le.u32 %p2, %r2, 6; @%p2 bra L_F32B_SYNC;
    shfl.sync.bfly.b32 %f8, %a6, 16, 0x1f, 0xffffffff; add.f32 %a6, %a6, %f8;
    shfl.sync.bfly.b32 %f8, %a6,  8, 0x1f, 0xffffffff; add.f32 %a6, %a6, %f8;
    shfl.sync.bfly.b32 %f8, %a6,  4, 0x1f, 0xffffffff; add.f32 %a6, %a6, %f8;
    shfl.sync.bfly.b32 %f8, %a6,  2, 0x1f, 0xffffffff; add.f32 %a6, %a6, %f8;
    shfl.sync.bfly.b32 %f8, %a6,  1, 0x1f, 0xffffffff; add.f32 %a6, %a6, %f8;
    @%p3 st.shared.f32 [%rd8 + 24], %a6;

    setp.le.u32 %p2, %r2, 7; @%p2 bra L_F32B_SYNC;
    shfl.sync.bfly.b32 %f8, %a7, 16, 0x1f, 0xffffffff; add.f32 %a7, %a7, %f8;
    shfl.sync.bfly.b32 %f8, %a7,  8, 0x1f, 0xffffffff; add.f32 %a7, %a7, %f8;
    shfl.sync.bfly.b32 %f8, %a7,  4, 0x1f, 0xffffffff; add.f32 %a7, %a7, %f8;
    shfl.sync.bfly.b32 %f8, %a7,  2, 0x1f, 0xffffffff; add.f32 %a7, %a7, %f8;
    shfl.sync.bfly.b32 %f8, %a7,  1, 0x1f, 0xffffffff; add.f32 %a7, %a7, %f8;
    @%p3 st.shared.f32 [%rd8 + 28], %a7;

L_F32B_SYNC:
    bar.sync 0;
    setp.ge.u32 %p1, %r4, %r2;       // tid < batch_m
    @%p1 bra L_F32B_EX;

    mov.u64 %rd8, s_red;
    cvt.u64.u32 %rd9, %r4; shl.b64 %rd9, %rd9, 2;
    add.u64 %rd8, %rd8, %rd9;
    ld.shared.f32 %f8,  [%rd8 +   0];
    ld.shared.f32 %f9,  [%rd8 +  32];
    ld.shared.f32 %f10, [%rd8 +  64];
    ld.shared.f32 %f11, [%rd8 +  96];
    add.f32 %f8, %f8, %f9;
    add.f32 %f10, %f10, %f11;
    add.f32 %f8, %f8, %f10;
    ld.shared.f32 %f12, [%rd8 + 128];
    ld.shared.f32 %f13, [%rd8 + 160];
    ld.shared.f32 %f14, [%rd8 + 192];
    ld.shared.f32 %f15, [%rd8 + 224];
    add.f32 %f12, %f12, %f13;
    add.f32 %f14, %f14, %f15;
    add.f32 %f12, %f12, %f14;
    add.f32 %f8, %f8, %f12;

    mad.lo.u32 %r10, %r4, %r0, %r3;  // m * rows + row
    cvt.u64.u32 %rd12, %r10; shl.b64 %rd12, %rd12, 2;
    add.u64 %rd12, %rd2, %rd12;
    st.global.f32 [%rd12], %f8;
L_F32B_EX:
    ret;
}

// ============================================================================
// 18. exl3_mul1_gemv_k1_int_f32: 3-Word Register-Window Fast EXL3 `mul1` GEMV (M=1, K in 1..=6)
//     99.99% of DeepSeek-V4.1 tensors (100% of all 47,232 routed experts: 2/3/4 bpw + 5/6 bpw attn/head)!
//     - ZERO `s_lut` shared memory, ZERO `bar.sync 0` init, ZERO 64-bit pointer math in inner loop!
//     - Loads ONLY 3 `u32` words ONCE per tile (vs 16!), shifts 64-bit window in registers via `shf.l`!
//     - Eliminates ~64 ALU + shared-memory instructions per tile (~45% smaller inner loop)!
// ============================================================================
.visible .entry exl3_mul1_gemv_k1_int_f32(
    .param .u64 p_trellis,
    .param .u64 p_x_rot,
    .param .u64 p_y_rot,
    .param .u32 p_k_blocks,
    .param .u32 p_n_blocks,
    .param .u32 p_packed_u16
)
{
    .shared .align 16 .u32 s_tile[512];   // 8 warps * 64 u32s (2048 B)
    .shared .align 16 .f32 s_red[128];    // 8 warps * 16 cols (512 B)
    .reg .pred %p<4>;
    .reg .u16 %rs<4>;
    .reg .f16 %h<4>;
    .reg .u32 %r<36>;
    .reg .u32 %pf<4>;
    .reg .u64 %rd<18>;
    .reg .f32 %f<16>;
    .reg .f32 %nx<4>;

    ld.param.u64 %rd0, [p_trellis];
    ld.param.u64 %rd1, [p_x_rot];
    ld.param.u64 %rd2, [p_y_rot];
    ld.param.u32 %r0, [p_k_blocks];
    ld.param.u32 %r1, [p_n_blocks];
    ld.param.u32 %r2, [p_packed_u16];

    mov.u32 %r3, %ctaid.x;        // nb
    mov.u32 %r4, %tid.x;          // 0..255
    shr.u32 %r5, %r4, 5;          // warp_id 0..7
    and.b32 %r6, %r4, 31;         // lane 0..31

    shr.u32 %r7, %r2, 1;          // words = 8 * K
    shr.u32 %r34, %r7, 2;         // words_v4 = 2 * K
    shr.u32 %r8, %r2, 4;          // bits K in 1..=6

    // Shared tile pointer for this warp: s_tile + warp_id * 256 bytes
    mov.u64 %rd3, s_tile;
    shl.b32 %r10, %r5, 8;
    cvt.u64.u32 %rd4, %r10;
    add.u64 %rd3, %rd3, %rd4;     // warp_s_tile_base

    // Precompute this lane's 3 contiguous big-endian word pointers (%rd10, %rd11, %rd12) & bit_off (%r21) ONCE!
    // b0 = (lane * 8 + 257) * K - 16 (>= 241, < 2 * 256 * K)
    shl.b32 %r19, %r6, 3;
    add.u32 %r19, %r19, 257;
    mul.lo.u32 %r20, %r19, %r8;
    sub.u32 %r20, %r20, 16;
    and.b32 %r21, %r20, 31;       // bit_off in 0..31
    shr.u32 %r22, %r20, 5;        // raw_w0 < 2 * words
    setp.ge.u32 %p1, %r22, %r7;
    sub.u32 %r23, %r22, %r7;
    selp.u32 %r22, %r23, %r22, %p1; // w0_idx
    add.u32 %r23, %r22, 1;
    setp.ge.u32 %p1, %r23, %r7;
    selp.u32 %r23, 0, %r23, %p1;  // w1_idx
    add.u32 %r24, %r23, 1;
    setp.ge.u32 %p1, %r24, %r7;
    selp.u32 %r24, 0, %r24, %p1;  // w2_idx

    cvt.u64.u32 %rd10, %r22; shl.b64 %rd10, %rd10, 2; add.u64 %rd10, %rd3, %rd10; // ptr_w0
    cvt.u64.u32 %rd11, %r23; shl.b64 %rd11, %rd11, 2; add.u64 %rd11, %rd3, %rd11; // ptr_w1
    cvt.u64.u32 %rd12, %r24; shl.b64 %rd12, %rd12, 2; add.u64 %rd12, %rd3, %rd12; // ptr_w2

    // Precompute FP16 mul1 constants: k_inv = 0x1eee, k_bias = 0xc931
    mov.u16 %rs2, 0x1eee;
    mov.u16 %rs3, 0xc931;
    mov.b16 %h2, %rs2;
    mov.b16 %h3, %rs3;

    // Lane's 128-bit shared store ptr & global tile ptr
    setp.lt.u32 %p2, %r6, %r34;
    cvt.u64.u32 %rd15, %r6;
    shl.b64 %rd15, %rd15, 4;
    add.u64 %rd8, %rd3, %rd15;

    mad.lo.u32 %r14, %r5, %r1, %r3;
    mul.wide.u32 %rd5, %r14, %r2;
    shl.b64 %rd5, %rd5, 1;
    add.u64 %rd5, %rd0, %rd5;
    add.u64 %rd5, %rd5, %rd15;

    mul.wide.u32 %rd14, %r1, %r2;
    shl.b64 %rd14, %rd14, 4;      // 8 * n_blocks * packed_u16 * 2 bytes

    // x_ptr for kb = warp_id
    and.b32 %r11, %r6, 3;
    shl.b32 %r11, %r11, 1;
    shl.b32 %r17, %r5, 4;
    add.u32 %r17, %r17, %r11;
    cvt.u64.u32 %rd9, %r17;
    shl.b64 %rd9, %rd9, 2;
    add.u64 %rd9, %rd1, %rd9;

    mov.f32 %f0, 0.0;             // acc_lo
    mov.f32 %f1, 0.0;             // acc_hi

    mov.u32 %r13, %r5;            // kb = warp_id
    setp.lt.u32 %p0, %r13, %r0;
    @!%p0 bra L_KI_DONE;

    @%p2 ld.global.nc.v4.u32 {%pf0, %pf1, %pf2, %pf3}, [%rd5];
    ld.global.nc.v2.f32 {%nx0, %nx1}, [%rd9];
    ld.global.nc.v2.f32 {%nx2, %nx3}, [%rd9 + 32];

L_KI_LOOP:
    bar.warp.sync 0xffffffff;
    @%p2 st.shared.v4.u32 [%rd8], {%pf0, %pf1, %pf2, %pf3};
    mov.f32 %f2, %nx0;
    mov.f32 %f3, %nx1;
    mov.f32 %f4, %nx2;
    mov.f32 %f5, %nx3;
    bar.warp.sync 0xffffffff;

    add.u32 %r13, %r13, 8;
    setp.lt.u32 %p0, %r13, %r0;
    @!%p0 bra L_KI_COMP;
    add.u64 %rd5, %rd5, %rd14;
    add.u64 %rd9, %rd9, 512;
    @%p2 ld.global.nc.v4.u32 {%pf0, %pf1, %pf2, %pf3}, [%rd5];
    ld.global.nc.v2.f32 {%nx0, %nx1}, [%rd9];
    ld.global.nc.v2.f32 {%nx2, %nx3}, [%rd9 + 32];

L_KI_COMP:
    // Load 3 u32 words ONCE and normalize 64-bit register window (%r28 : %r29)!
    ld.shared.u32 %r25, [%rd10];
    ld.shared.u32 %r26, [%rd11];
    ld.shared.u32 %r27, [%rd12];
    shf.l.clamp.b32 %r28, %r26, %r25, %r21;
    shf.l.clamp.b32 %r29, %r27, %r26, %r21;

    // q = 0 -> acc_lo += w * f2
    shr.u32 %r30, %r28, 16;
    mul.lo.u32 %r31, %r30, 0x83DCD12D; dp4a.u32.u32 %r32, %r31, 0x01010101, 0x6400;
    cvt.u16.u32 %rs0, %r32; mov.b16 %h0, %rs0; fma.rn.f16 %h1, %h0, %h2, %h3; cvt.f32.f16 %f6, %h1;
    fma.rn.f32 %f0, %f6, %f2, %f0;

    // q = 1 -> acc_lo += w * f3
    shf.l.clamp.b32 %r28, %r29, %r28, %r8; shl.b32 %r29, %r29, %r8;
    shr.u32 %r30, %r28, 16;
    mul.lo.u32 %r31, %r30, 0x83DCD12D; dp4a.u32.u32 %r32, %r31, 0x01010101, 0x6400;
    cvt.u16.u32 %rs0, %r32; mov.b16 %h0, %rs0; fma.rn.f16 %h1, %h0, %h2, %h3; cvt.f32.f16 %f6, %h1;
    fma.rn.f32 %f0, %f6, %f3, %f0;

    // q = 2 -> acc_lo += w * f4
    shf.l.clamp.b32 %r28, %r29, %r28, %r8; shl.b32 %r29, %r29, %r8;
    shr.u32 %r30, %r28, 16;
    mul.lo.u32 %r31, %r30, 0x83DCD12D; dp4a.u32.u32 %r32, %r31, 0x01010101, 0x6400;
    cvt.u16.u32 %rs0, %r32; mov.b16 %h0, %rs0; fma.rn.f16 %h1, %h0, %h2, %h3; cvt.f32.f16 %f6, %h1;
    fma.rn.f32 %f0, %f6, %f4, %f0;

    // q = 3 -> acc_lo += w * f5
    shf.l.clamp.b32 %r28, %r29, %r28, %r8; shl.b32 %r29, %r29, %r8;
    shr.u32 %r30, %r28, 16;
    mul.lo.u32 %r31, %r30, 0x83DCD12D; dp4a.u32.u32 %r32, %r31, 0x01010101, 0x6400;
    cvt.u16.u32 %rs0, %r32; mov.b16 %h0, %rs0; fma.rn.f16 %h1, %h0, %h2, %h3; cvt.f32.f16 %f6, %h1;
    fma.rn.f32 %f0, %f6, %f5, %f0;

    // q = 4 -> acc_hi += w * f2
    shf.l.clamp.b32 %r28, %r29, %r28, %r8; shl.b32 %r29, %r29, %r8;
    shr.u32 %r30, %r28, 16;
    mul.lo.u32 %r31, %r30, 0x83DCD12D; dp4a.u32.u32 %r32, %r31, 0x01010101, 0x6400;
    cvt.u16.u32 %rs0, %r32; mov.b16 %h0, %rs0; fma.rn.f16 %h1, %h0, %h2, %h3; cvt.f32.f16 %f6, %h1;
    fma.rn.f32 %f1, %f6, %f2, %f1;

    // q = 5 -> acc_hi += w * f3
    shf.l.clamp.b32 %r28, %r29, %r28, %r8; shl.b32 %r29, %r29, %r8;
    shr.u32 %r30, %r28, 16;
    mul.lo.u32 %r31, %r30, 0x83DCD12D; dp4a.u32.u32 %r32, %r31, 0x01010101, 0x6400;
    cvt.u16.u32 %rs0, %r32; mov.b16 %h0, %rs0; fma.rn.f16 %h1, %h0, %h2, %h3; cvt.f32.f16 %f6, %h1;
    fma.rn.f32 %f1, %f6, %f3, %f1;

    // q = 6 -> acc_hi += w * f4
    shf.l.clamp.b32 %r28, %r29, %r28, %r8; shl.b32 %r29, %r29, %r8;
    shr.u32 %r30, %r28, 16;
    mul.lo.u32 %r31, %r30, 0x83DCD12D; dp4a.u32.u32 %r32, %r31, 0x01010101, 0x6400;
    cvt.u16.u32 %rs0, %r32; mov.b16 %h0, %rs0; fma.rn.f16 %h1, %h0, %h2, %h3; cvt.f32.f16 %f6, %h1;
    fma.rn.f32 %f1, %f6, %f4, %f1;

    // q = 7 -> acc_hi += w * f5
    shf.l.clamp.b32 %r28, %r29, %r28, %r8;
    shr.u32 %r30, %r28, 16;
    mul.lo.u32 %r31, %r30, 0x83DCD12D; dp4a.u32.u32 %r32, %r31, 0x01010101, 0x6400;
    cvt.u16.u32 %rs0, %r32; mov.b16 %h0, %rs0; fma.rn.f16 %h1, %h0, %h2, %h3; cvt.f32.f16 %f6, %h1;
    fma.rn.f32 %f1, %f6, %f5, %f1;

    @%p0 bra L_KI_LOOP;

L_KI_DONE:
    shfl.sync.bfly.b32 %f9, %f0, 1, 0x1f, 0xffffffff; add.f32 %f0, %f0, %f9;
    shfl.sync.bfly.b32 %f9, %f0, 2, 0x1f, 0xffffffff; add.f32 %f0, %f0, %f9;
    shfl.sync.bfly.b32 %f9, %f1, 1, 0x1f, 0xffffffff; add.f32 %f1, %f1, %f9;
    shfl.sync.bfly.b32 %f9, %f1, 2, 0x1f, 0xffffffff; add.f32 %f1, %f1, %f9;

    and.b32 %r25, %r6, 3;
    setp.ne.u32 %p0, %r25, 0;
    @%p0 bra L_KI_SYNC;

    shr.u32 %r26, %r6, 3; shl.b32 %r26, %r26, 1;
    shr.u32 %r27, %r6, 2; and.b32 %r27, %r27, 1;
    add.u32 %r26, %r26, %r27;
    shl.b32 %r28, %r5, 4;
    add.u32 %r28, %r28, %r26;
    mov.u64 %rd13, s_red;
    cvt.u64.u32 %rd16, %r28;
    shl.b64 %rd16, %rd16, 2;
    add.u64 %rd13, %rd13, %rd16;
    st.shared.f32 [%rd13], %f0;
    st.shared.f32 [%rd13 + 32], %f1;

L_KI_SYNC:
    bar.sync 0;
    setp.ge.u32 %p1, %r4, 16;
    @%p1 bra L_KI_EX;
    mov.u64 %rd13, s_red;
    cvt.u64.u32 %rd16, %r4;
    shl.b64 %rd16, %rd16, 2;
    add.u64 %rd13, %rd13, %rd16;
    ld.shared.f32 %f10, [%rd13 +   0];
    ld.shared.f32 %f11, [%rd13 +  64];
    ld.shared.f32 %f12, [%rd13 + 128];
    ld.shared.f32 %f13, [%rd13 + 192];
    add.f32 %f10, %f10, %f11;
    add.f32 %f12, %f12, %f13;
    add.f32 %f10, %f10, %f12;
    ld.shared.f32 %f11, [%rd13 + 256];
    ld.shared.f32 %f12, [%rd13 + 320];
    ld.shared.f32 %f13, [%rd13 + 384];
    ld.shared.f32 %f14, [%rd13 + 448];
    add.f32 %f11, %f11, %f12;
    add.f32 %f13, %f13, %f14;
    add.f32 %f11, %f11, %f13;
    add.f32 %f10, %f10, %f11;

    shl.b32 %r26, %r3, 4;
    add.u32 %r26, %r26, %r4;
    cvt.u64.u32 %rd16, %r26;
    shl.b64 %rd16, %rd16, 2;
    add.u64 %rd17, %rd2, %rd16;
    st.global.f32 [%rd17], %f10;

L_KI_EX:
    ret;
}

// ============================================================================
// 19. exl3_mul1_gemm_batch_int_f32: 3-Word Register-Window Fast Batched EXL3 GEMM (M=2..8, K in 1..=6)
//     Decodes all 8 weights ONCE via 3 `ld.shared.u32` + `shf.l`, then runs ONE unified batch loop!
// ============================================================================
.visible .entry exl3_mul1_gemm_batch_int_f32(
    .param .u64 p_trellis,
    .param .u64 p_x_rot,
    .param .u64 p_y_rot,
    .param .u32 p_k_blocks,
    .param .u32 p_n_blocks,
    .param .u32 p_packed_u16,
    .param .u32 p_batch_m
)
{
    .shared .align 16 .u32 s_tile[512];
    .shared .align 16 .f32 s_red[1024];
    .reg .pred %p<7>;
    .reg .u16 %rs<4>;
    .reg .f16 %h<4>;
    .reg .u32 %r<42>;
    .reg .u32 %pf<4>;
    .reg .u64 %rd<22>;
    .reg .f32 %f<16>;
    .reg .f32 %w<8>;
    .reg .f32 %al<8>;
    .reg .f32 %ah<8>;

    ld.param.u64 %rd0, [p_trellis];
    ld.param.u64 %rd1, [p_x_rot];
    ld.param.u64 %rd2, [p_y_rot];
    ld.param.u32 %r0, [p_k_blocks];
    ld.param.u32 %r1, [p_n_blocks];
    ld.param.u32 %r2, [p_packed_u16];
    ld.param.u32 %r40, [p_batch_m];

    mov.u32 %r3, %ctaid.x;        // nb
    mov.u32 %r4, %tid.x;          // 0..255
    shr.u32 %r5, %r4, 5;          // warp_id 0..7
    and.b32 %r6, %r4, 31;         // lane 0..31

    shr.u32 %r7, %r2, 1;          // words = 8 * K
    shr.u32 %r36, %r7, 2;         // words_v4 = 2 * K
    shr.u32 %r8, %r2, 4;          // bits K in 1..=6

    mov.u64 %rd3, s_tile;
    shl.b32 %r10, %r5, 8;
    cvt.u64.u32 %rd4, %r10;
    add.u64 %rd3, %rd3, %rd4;     // warp_s_tile_base

    // Precompute lane's 3 contiguous big-endian word pointers & bit_off ONCE!
    shl.b32 %r19, %r6, 3;
    add.u32 %r19, %r19, 257;
    mul.lo.u32 %r20, %r19, %r8;
    sub.u32 %r20, %r20, 16;
    and.b32 %r21, %r20, 31;       // bit_off
    shr.u32 %r22, %r20, 5;
    setp.ge.u32 %p1, %r22, %r7;
    sub.u32 %r23, %r22, %r7;
    selp.u32 %r22, %r23, %r22, %p1;
    add.u32 %r23, %r22, 1;
    setp.ge.u32 %p1, %r23, %r7;
    selp.u32 %r23, 0, %r23, %p1;
    add.u32 %r24, %r23, 1;
    setp.ge.u32 %p1, %r24, %r7;
    selp.u32 %r24, 0, %r24, %p1;

    cvt.u64.u32 %rd10, %r22; shl.b64 %rd10, %rd10, 2; add.u64 %rd10, %rd3, %rd10;
    cvt.u64.u32 %rd11, %r23; shl.b64 %rd11, %rd11, 2; add.u64 %rd11, %rd3, %rd11;
    cvt.u64.u32 %rd12, %r24; shl.b64 %rd12, %rd12, 2; add.u64 %rd12, %rd3, %rd12;

    mov.u16 %rs2, 0x1eee;
    mov.u16 %rs3, 0xc931;
    mov.b16 %h2, %rs2;
    mov.b16 %h3, %rs3;

    setp.lt.u32 %p1, %r6, %r36;
    cvt.u64.u32 %rd15, %r6;
    shl.b64 %rd15, %rd15, 4;
    add.u64 %rd8, %rd3, %rd15;

    mad.lo.u32 %r14, %r5, %r1, %r3;
    mul.wide.u32 %rd5, %r14, %r2;
    shl.b64 %rd5, %rd5, 1;
    add.u64 %rd5, %rd0, %rd5;
    add.u64 %rd5, %rd5, %rd15;

    mul.wide.u32 %rd19, %r1, %r2;
    shl.b64 %rd19, %rd19, 4;

    and.b32 %r11, %r6, 3;
    shl.b32 %r11, %r11, 1;
    shl.b32 %r17, %r5, 4;
    add.u32 %r17, %r17, %r11;
    cvt.u64.u32 %rd9, %r17;
    shl.b64 %rd9, %rd9, 2;
    add.u64 %rd9, %rd1, %rd9;

    cvt.u64.u32 %rd16, %r0; shl.b64 %rd16, %rd16, 6; // in_stride_bytes
    cvt.u64.u32 %rd17, %r1; shl.b64 %rd17, %rd17, 6; // out_stride_bytes

    mov.f32 %al0, 0.0; mov.f32 %al1, 0.0; mov.f32 %al2, 0.0; mov.f32 %al3, 0.0;
    mov.f32 %al4, 0.0; mov.f32 %al5, 0.0; mov.f32 %al6, 0.0; mov.f32 %al7, 0.0;
    mov.f32 %ah0, 0.0; mov.f32 %ah1, 0.0; mov.f32 %ah2, 0.0; mov.f32 %ah3, 0.0;
    mov.f32 %ah4, 0.0; mov.f32 %ah5, 0.0; mov.f32 %ah6, 0.0; mov.f32 %ah7, 0.0;

    mov.u32 %r13, %r5;
    setp.lt.u32 %p0, %r13, %r0;
    @!%p0 bra L_BI_DONE;

    @%p1 ld.global.nc.v4.u32 {%pf0, %pf1, %pf2, %pf3}, [%rd5];

L_BI_LOOP:
    bar.warp.sync 0xffffffff;
    @%p1 st.shared.v4.u32 [%rd8], {%pf0, %pf1, %pf2, %pf3};
    bar.warp.sync 0xffffffff;

    add.u32 %r13, %r13, 8;
    setp.lt.u32 %p0, %r13, %r0;
    @!%p0 bra L_BI_COMP;
    add.u64 %rd5, %rd5, %rd19;
    @%p1 ld.global.nc.v4.u32 {%pf0, %pf1, %pf2, %pf3}, [%rd5];

L_BI_COMP:
    ld.shared.u32 %r25, [%rd10];
    ld.shared.u32 %r26, [%rd11];
    ld.shared.u32 %r27, [%rd12];
    shf.l.clamp.b32 %r28, %r26, %r25, %r21;
    shf.l.clamp.b32 %r29, %r27, %r26, %r21;

    // Decode all 8 weights ONCE into %w0..%w7 via register-window shifter!
    shr.u32 %r30, %r28, 16; mul.lo.u32 %r31, %r30, 0x83DCD12D; dp4a.u32.u32 %r32, %r31, 0x01010101, 0x6400;
    cvt.u16.u32 %rs0, %r32; mov.b16 %h0, %rs0; fma.rn.f16 %h1, %h0, %h2, %h3; cvt.f32.f16 %w0, %h1;

    shf.l.clamp.b32 %r28, %r29, %r28, %r8; shl.b32 %r29, %r29, %r8;
    shr.u32 %r30, %r28, 16; mul.lo.u32 %r31, %r30, 0x83DCD12D; dp4a.u32.u32 %r32, %r31, 0x01010101, 0x6400;
    cvt.u16.u32 %rs0, %r32; mov.b16 %h0, %rs0; fma.rn.f16 %h1, %h0, %h2, %h3; cvt.f32.f16 %w1, %h1;

    shf.l.clamp.b32 %r28, %r29, %r28, %r8; shl.b32 %r29, %r29, %r8;
    shr.u32 %r30, %r28, 16; mul.lo.u32 %r31, %r30, 0x83DCD12D; dp4a.u32.u32 %r32, %r31, 0x01010101, 0x6400;
    cvt.u16.u32 %rs0, %r32; mov.b16 %h0, %rs0; fma.rn.f16 %h1, %h0, %h2, %h3; cvt.f32.f16 %w2, %h1;

    shf.l.clamp.b32 %r28, %r29, %r28, %r8; shl.b32 %r29, %r29, %r8;
    shr.u32 %r30, %r28, 16; mul.lo.u32 %r31, %r30, 0x83DCD12D; dp4a.u32.u32 %r32, %r31, 0x01010101, 0x6400;
    cvt.u16.u32 %rs0, %r32; mov.b16 %h0, %rs0; fma.rn.f16 %h1, %h0, %h2, %h3; cvt.f32.f16 %w3, %h1;

    shf.l.clamp.b32 %r28, %r29, %r28, %r8; shl.b32 %r29, %r29, %r8;
    shr.u32 %r30, %r28, 16; mul.lo.u32 %r31, %r30, 0x83DCD12D; dp4a.u32.u32 %r32, %r31, 0x01010101, 0x6400;
    cvt.u16.u32 %rs0, %r32; mov.b16 %h0, %rs0; fma.rn.f16 %h1, %h0, %h2, %h3; cvt.f32.f16 %w4, %h1;

    shf.l.clamp.b32 %r28, %r29, %r28, %r8; shl.b32 %r29, %r29, %r8;
    shr.u32 %r30, %r28, 16; mul.lo.u32 %r31, %r30, 0x83DCD12D; dp4a.u32.u32 %r32, %r31, 0x01010101, 0x6400;
    cvt.u16.u32 %rs0, %r32; mov.b16 %h0, %rs0; fma.rn.f16 %h1, %h0, %h2, %h3; cvt.f32.f16 %w5, %h1;

    shf.l.clamp.b32 %r28, %r29, %r28, %r8; shl.b32 %r29, %r29, %r8;
    shr.u32 %r30, %r28, 16; mul.lo.u32 %r31, %r30, 0x83DCD12D; dp4a.u32.u32 %r32, %r31, 0x01010101, 0x6400;
    cvt.u16.u32 %rs0, %r32; mov.b16 %h0, %rs0; fma.rn.f16 %h1, %h0, %h2, %h3; cvt.f32.f16 %w6, %h1;

    shf.l.clamp.b32 %r28, %r29, %r28, %r8;
    shr.u32 %r30, %r28, 16; mul.lo.u32 %r31, %r30, 0x83DCD12D; dp4a.u32.u32 %r32, %r31, 0x01010101, 0x6400;
    cvt.u16.u32 %rs0, %r32; mov.b16 %h0, %rs0; fma.rn.f16 %h1, %h0, %h2, %h3; cvt.f32.f16 %w7, %h1;

    // Single unified pass over m = 0..batch_m (HALF as many branches!)
    mov.u64 %rd13, %rd9;
    ld.global.nc.v2.f32 {%f0, %f1}, [%rd13];
    ld.global.nc.v2.f32 {%f2, %f3}, [%rd13 + 32];
    fma.rn.f32 %al0, %w0, %f0, %al0; fma.rn.f32 %al0, %w1, %f1, %al0;
    fma.rn.f32 %al0, %w2, %f2, %al0; fma.rn.f32 %al0, %w3, %f3, %al0;
    fma.rn.f32 %ah0, %w4, %f0, %ah0; fma.rn.f32 %ah0, %w5, %f1, %ah0;
    fma.rn.f32 %ah0, %w6, %f2, %ah0; fma.rn.f32 %ah0, %w7, %f3, %ah0;

    setp.le.u32 %p6, %r40, 1; @%p6 bra L_BI_NEXT;
    add.u64 %rd13, %rd13, %rd16;
    ld.global.nc.v2.f32 {%f0, %f1}, [%rd13];
    ld.global.nc.v2.f32 {%f2, %f3}, [%rd13 + 32];
    fma.rn.f32 %al1, %w0, %f0, %al1; fma.rn.f32 %al1, %w1, %f1, %al1;
    fma.rn.f32 %al1, %w2, %f2, %al1; fma.rn.f32 %al1, %w3, %f3, %al1;
    fma.rn.f32 %ah1, %w4, %f0, %ah1; fma.rn.f32 %ah1, %w5, %f1, %ah1;
    fma.rn.f32 %ah1, %w6, %f2, %ah1; fma.rn.f32 %ah1, %w7, %f3, %ah1;

    setp.le.u32 %p6, %r40, 2; @%p6 bra L_BI_NEXT;
    add.u64 %rd13, %rd13, %rd16;
    ld.global.nc.v2.f32 {%f0, %f1}, [%rd13];
    ld.global.nc.v2.f32 {%f2, %f3}, [%rd13 + 32];
    fma.rn.f32 %al2, %w0, %f0, %al2; fma.rn.f32 %al2, %w1, %f1, %al2;
    fma.rn.f32 %al2, %w2, %f2, %al2; fma.rn.f32 %al2, %w3, %f3, %al2;
    fma.rn.f32 %ah2, %w4, %f0, %ah2; fma.rn.f32 %ah2, %w5, %f1, %ah2;
    fma.rn.f32 %ah2, %w6, %f2, %ah2; fma.rn.f32 %ah2, %w7, %f3, %ah2;

    setp.le.u32 %p6, %r40, 3; @%p6 bra L_BI_NEXT;
    add.u64 %rd13, %rd13, %rd16;
    ld.global.nc.v2.f32 {%f0, %f1}, [%rd13];
    ld.global.nc.v2.f32 {%f2, %f3}, [%rd13 + 32];
    fma.rn.f32 %al3, %w0, %f0, %al3; fma.rn.f32 %al3, %w1, %f1, %al3;
    fma.rn.f32 %al3, %w2, %f2, %al3; fma.rn.f32 %al3, %w3, %f3, %al3;
    fma.rn.f32 %ah3, %w4, %f0, %ah3; fma.rn.f32 %ah3, %w5, %f1, %ah3;
    fma.rn.f32 %ah3, %w6, %f2, %ah3; fma.rn.f32 %ah3, %w7, %f3, %ah3;

    setp.le.u32 %p6, %r40, 4; @%p6 bra L_BI_NEXT;
    add.u64 %rd13, %rd13, %rd16;
    ld.global.nc.v2.f32 {%f0, %f1}, [%rd13];
    ld.global.nc.v2.f32 {%f2, %f3}, [%rd13 + 32];
    fma.rn.f32 %al4, %w0, %f0, %al4; fma.rn.f32 %al4, %w1, %f1, %al4;
    fma.rn.f32 %al4, %w2, %f2, %al4; fma.rn.f32 %al4, %w3, %f3, %al4;
    fma.rn.f32 %ah4, %w4, %f0, %ah4; fma.rn.f32 %ah4, %w5, %f1, %ah4;
    fma.rn.f32 %ah4, %w6, %f2, %ah4; fma.rn.f32 %ah4, %w7, %f3, %ah4;

    setp.le.u32 %p6, %r40, 5; @%p6 bra L_BI_NEXT;
    add.u64 %rd13, %rd13, %rd16;
    ld.global.nc.v2.f32 {%f0, %f1}, [%rd13];
    ld.global.nc.v2.f32 {%f2, %f3}, [%rd13 + 32];
    fma.rn.f32 %al5, %w0, %f0, %al5; fma.rn.f32 %al5, %w1, %f1, %al5;
    fma.rn.f32 %al5, %w2, %f2, %al5; fma.rn.f32 %al5, %w3, %f3, %al5;
    fma.rn.f32 %ah5, %w4, %f0, %ah5; fma.rn.f32 %ah5, %w5, %f1, %ah5;
    fma.rn.f32 %ah5, %w6, %f2, %ah5; fma.rn.f32 %ah5, %w7, %f3, %ah5;

    setp.le.u32 %p6, %r40, 6; @%p6 bra L_BI_NEXT;
    add.u64 %rd13, %rd13, %rd16;
    ld.global.nc.v2.f32 {%f0, %f1}, [%rd13];
    ld.global.nc.v2.f32 {%f2, %f3}, [%rd13 + 32];
    fma.rn.f32 %al6, %w0, %f0, %al6; fma.rn.f32 %al6, %w1, %f1, %al6;
    fma.rn.f32 %al6, %w2, %f2, %al6; fma.rn.f32 %al6, %w3, %f3, %al6;
    fma.rn.f32 %ah6, %w4, %f0, %ah6; fma.rn.f32 %ah6, %w5, %f1, %ah6;
    fma.rn.f32 %ah6, %w6, %f2, %ah6; fma.rn.f32 %ah6, %w7, %f3, %ah6;

    setp.le.u32 %p6, %r40, 7; @%p6 bra L_BI_NEXT;
    add.u64 %rd13, %rd13, %rd16;
    ld.global.nc.v2.f32 {%f0, %f1}, [%rd13];
    ld.global.nc.v2.f32 {%f2, %f3}, [%rd13 + 32];
    fma.rn.f32 %al7, %w0, %f0, %al7; fma.rn.f32 %al7, %w1, %f1, %al7;
    fma.rn.f32 %al7, %w2, %f2, %al7; fma.rn.f32 %al7, %w3, %f3, %al7;
    fma.rn.f32 %ah7, %w4, %f0, %ah7; fma.rn.f32 %ah7, %w5, %f1, %ah7;
    fma.rn.f32 %ah7, %w6, %f2, %ah7; fma.rn.f32 %ah7, %w7, %f3, %ah7;

L_BI_NEXT:
    add.u64 %rd9, %rd9, 512;
    @%p0 bra L_BI_LOOP;

L_BI_DONE:
    shfl.sync.bfly.b32 %f9, %al0, 1, 0x1f, 0xffffffff; add.f32 %al0, %al0, %f9;
    shfl.sync.bfly.b32 %f9, %al0, 2, 0x1f, 0xffffffff; add.f32 %al0, %al0, %f9;
    shfl.sync.bfly.b32 %f9, %ah0, 1, 0x1f, 0xffffffff; add.f32 %ah0, %ah0, %f9;
    shfl.sync.bfly.b32 %f9, %ah0, 2, 0x1f, 0xffffffff; add.f32 %ah0, %ah0, %f9;

    setp.le.u32 %p6, %r40, 1; @%p6 bra L_BI_ST;
    shfl.sync.bfly.b32 %f9, %al1, 1, 0x1f, 0xffffffff; add.f32 %al1, %al1, %f9;
    shfl.sync.bfly.b32 %f9, %al1, 2, 0x1f, 0xffffffff; add.f32 %al1, %al1, %f9;
    shfl.sync.bfly.b32 %f9, %ah1, 1, 0x1f, 0xffffffff; add.f32 %ah1, %ah1, %f9;
    shfl.sync.bfly.b32 %f9, %ah1, 2, 0x1f, 0xffffffff; add.f32 %ah1, %ah1, %f9;

    setp.le.u32 %p6, %r40, 2; @%p6 bra L_BI_ST;
    shfl.sync.bfly.b32 %f9, %al2, 1, 0x1f, 0xffffffff; add.f32 %al2, %al2, %f9;
    shfl.sync.bfly.b32 %f9, %al2, 2, 0x1f, 0xffffffff; add.f32 %al2, %al2, %f9;
    shfl.sync.bfly.b32 %f9, %ah2, 1, 0x1f, 0xffffffff; add.f32 %ah2, %ah2, %f9;
    shfl.sync.bfly.b32 %f9, %ah2, 2, 0x1f, 0xffffffff; add.f32 %ah2, %ah2, %f9;

    setp.le.u32 %p6, %r40, 3; @%p6 bra L_BI_ST;
    shfl.sync.bfly.b32 %f9, %al3, 1, 0x1f, 0xffffffff; add.f32 %al3, %al3, %f9;
    shfl.sync.bfly.b32 %f9, %al3, 2, 0x1f, 0xffffffff; add.f32 %al3, %al3, %f9;
    shfl.sync.bfly.b32 %f9, %ah3, 1, 0x1f, 0xffffffff; add.f32 %ah3, %ah3, %f9;
    shfl.sync.bfly.b32 %f9, %ah3, 2, 0x1f, 0xffffffff; add.f32 %ah3, %ah3, %f9;

    setp.le.u32 %p6, %r40, 4; @%p6 bra L_BI_ST;
    shfl.sync.bfly.b32 %f9, %al4, 1, 0x1f, 0xffffffff; add.f32 %al4, %al4, %f9;
    shfl.sync.bfly.b32 %f9, %al4, 2, 0x1f, 0xffffffff; add.f32 %al4, %al4, %f9;
    shfl.sync.bfly.b32 %f9, %ah4, 1, 0x1f, 0xffffffff; add.f32 %ah4, %ah4, %f9;
    shfl.sync.bfly.b32 %f9, %ah4, 2, 0x1f, 0xffffffff; add.f32 %ah4, %ah4, %f9;

    setp.le.u32 %p6, %r40, 5; @%p6 bra L_BI_ST;
    shfl.sync.bfly.b32 %f9, %al5, 1, 0x1f, 0xffffffff; add.f32 %al5, %al5, %f9;
    shfl.sync.bfly.b32 %f9, %al5, 2, 0x1f, 0xffffffff; add.f32 %al5, %al5, %f9;
    shfl.sync.bfly.b32 %f9, %ah5, 1, 0x1f, 0xffffffff; add.f32 %ah5, %ah5, %f9;
    shfl.sync.bfly.b32 %f9, %ah5, 2, 0x1f, 0xffffffff; add.f32 %ah5, %ah5, %f9;

    setp.le.u32 %p6, %r40, 6; @%p6 bra L_BI_ST;
    shfl.sync.bfly.b32 %f9, %al6, 1, 0x1f, 0xffffffff; add.f32 %al6, %al6, %f9;
    shfl.sync.bfly.b32 %f9, %al6, 2, 0x1f, 0xffffffff; add.f32 %al6, %al6, %f9;
    shfl.sync.bfly.b32 %f9, %ah6, 1, 0x1f, 0xffffffff; add.f32 %ah6, %ah6, %f9;
    shfl.sync.bfly.b32 %f9, %ah6, 2, 0x1f, 0xffffffff; add.f32 %ah6, %ah6, %f9;

    setp.le.u32 %p6, %r40, 7; @%p6 bra L_BI_ST;
    shfl.sync.bfly.b32 %f9, %al7, 1, 0x1f, 0xffffffff; add.f32 %al7, %al7, %f9;
    shfl.sync.bfly.b32 %f9, %al7, 2, 0x1f, 0xffffffff; add.f32 %al7, %al7, %f9;
    shfl.sync.bfly.b32 %f9, %ah7, 1, 0x1f, 0xffffffff; add.f32 %ah7, %ah7, %f9;
    shfl.sync.bfly.b32 %f9, %ah7, 2, 0x1f, 0xffffffff; add.f32 %ah7, %ah7, %f9;

L_BI_ST:
    and.b32 %r34, %r6, 3;
    setp.ne.u32 %p0, %r34, 0;
    @%p0 bra L_BI_SYNC;

    shr.u32 %r35, %r6, 3; shl.b32 %r35, %r35, 1;
    shr.u32 %r38, %r6, 2; and.b32 %r38, %r38, 1;
    add.u32 %r35, %r35, %r38;
    shl.b32 %r39, %r5, 7;
    add.u32 %r39, %r39, %r35;
    mov.u64 %rd14, s_red;
    cvt.u64.u32 %rd18, %r39; shl.b64 %rd18, %rd18, 2;
    add.u64 %rd14, %rd14, %rd18;

    st.shared.f32 [%rd14 +   0], %al0; st.shared.f32 [%rd14 +  32], %ah0;
    st.shared.f32 [%rd14 +  64], %al1; st.shared.f32 [%rd14 +  96], %ah1;
    st.shared.f32 [%rd14 + 128], %al2; st.shared.f32 [%rd14 + 160], %ah2;
    st.shared.f32 [%rd14 + 192], %al3; st.shared.f32 [%rd14 + 224], %ah3;
    st.shared.f32 [%rd14 + 256], %al4; st.shared.f32 [%rd14 + 288], %ah4;
    st.shared.f32 [%rd14 + 320], %al5; st.shared.f32 [%rd14 + 352], %ah5;
    st.shared.f32 [%rd14 + 384], %al6; st.shared.f32 [%rd14 + 416], %ah6;
    st.shared.f32 [%rd14 + 448], %al7; st.shared.f32 [%rd14 + 480], %ah7;

L_BI_SYNC:
    bar.sync 0;
    setp.ge.u32 %p1, %r4, 128;
    @%p1 bra L_BI_EX;
    shr.u32 %r35, %r4, 4;
    and.b32 %r38, %r4, 15;
    setp.ge.u32 %p1, %r35, %r40;
    @%p1 bra L_BI_EX;

    shl.b32 %r39, %r35, 4;
    add.u32 %r39, %r39, %r38;
    mov.u64 %rd14, s_red;
    cvt.u64.u32 %rd18, %r39; shl.b64 %rd18, %rd18, 2;
    add.u64 %rd14, %rd14, %rd18;
    ld.shared.f32 %f10, [%rd14 +    0];
    ld.shared.f32 %f11, [%rd14 +  512];
    ld.shared.f32 %f12, [%rd14 + 1024];
    ld.shared.f32 %f13, [%rd14 + 1536];
    add.f32 %f10, %f10, %f11;
    add.f32 %f12, %f12, %f13;
    add.f32 %f10, %f10, %f12;
    ld.shared.f32 %f11, [%rd14 + 2048];
    ld.shared.f32 %f12, [%rd14 + 2560];
    ld.shared.f32 %f13, [%rd14 + 3072];
    ld.shared.f32 %f14, [%rd14 + 3584];
    add.f32 %f11, %f11, %f12;
    add.f32 %f13, %f13, %f14;
    add.f32 %f11, %f11, %f13;
    add.f32 %f10, %f10, %f11;

    cvt.u64.u32 %rd20, %r35;
    mul.lo.u64 %rd20, %rd20, %rd17;
    shl.b32 %r39, %r3, 4;
    add.u32 %r39, %r39, %r38;
    cvt.u64.u32 %rd21, %r39; shl.b64 %rd21, %rd21, 2;
    add.u64 %rd20, %rd20, %rd21;
    add.u64 %rd20, %rd2, %rd20;
    st.global.f32 [%rd20], %f10;

L_BI_EX:
    ret;
}

// ============================================================================
// 20. dsv41_argmax_add_part64_f32: Exact deterministic on-GPU argmax_v (a[v] + (b ? b[v] : 0))!
//     Eliminates multi-MB DtoH logit downloads + CPU vocab loops (downloads only 512 B!).
//     grid_x = 64, block_x = 256 -> writes 64 partial (val, idx) winners.
// ============================================================================
.visible .entry dsv41_argmax_add_part64_f32(
    .param .u64 p_a,
    .param .u64 p_b,
    .param .u64 p_out_val,
    .param .u64 p_out_idx,
    .param .u32 p_n
)
{
    .shared .align 4 .f32 s_val[8];
    .shared .align 4 .u32 s_idx[8];
    .reg .pred %p<5>;
    .reg .u32 %r<12>;
    .reg .u64 %rd<10>;
    .reg .f32 %f<6>;

    ld.param.u64 %rd0, [p_a];
    ld.param.u64 %rd1, [p_b];
    ld.param.u64 %rd2, [p_out_val];
    ld.param.u64 %rd3, [p_out_idx];
    ld.param.u32 %r0, [p_n];

    mov.u32 %r1, %ctaid.x;           // 0..63
    mov.u32 %r2, %tid.x;             // 0..255
    shr.u32 %r3, %r2, 5;             // warp 0..7
    and.b32 %r4, %r2, 31;            // lane 0..31
    setp.ne.u64 %p4, %rd1, 0;        // optional b vector (NULL => 0.0)

    mov.f32 %f0, 0fFF800000;         // -INFINITY
    mov.u32 %r5, 0xFFFFFFFF;         // sentinel index (loses all ties!)
    mad.lo.u32 %r6, %r1, 256, %r2;   // idx
L_AM_LOOP:
    setp.ge.u32 %p0, %r6, %r0;
    @%p0 bra L_AM_WRED;
    cvt.u64.u32 %rd4, %r6; shl.b64 %rd4, %rd4, 2;
    add.u64 %rd5, %rd0, %rd4; ld.global.nc.f32 %f1, [%rd5];
    mov.f32 %f2, 0.0;
    add.u64 %rd6, %rd1, %rd4;
    @%p4 ld.global.nc.f32 %f2, [%rd6];
    add.f32 %f1, %f1, %f2;
    setp.gt.f32 %p1, %f1, %f0;
    selp.f32 %f0, %f1, %f0, %p1;
    selp.u32 %r5, %r6, %r5, %p1;
    add.u32 %r6, %r6, 16384;
    bra L_AM_LOOP;

L_AM_WRED:
    // 5-stage deterministic warp butterfly max (tie-break: smaller index wins!)
    shfl.sync.bfly.b32 %f3, %f0, 16, 0x1f, 0xffffffff; shfl.sync.bfly.b32 %r7, %r5, 16, 0x1f, 0xffffffff;
    setp.gt.f32 %p1, %f3, %f0; setp.eq.f32 %p2, %f3, %f0; setp.lt.u32 %p3, %r7, %r5; and.pred %p2, %p2, %p3; or.pred %p1, %p1, %p2;
    selp.f32 %f0, %f3, %f0, %p1; selp.u32 %r5, %r7, %r5, %p1;

    shfl.sync.bfly.b32 %f3, %f0, 8, 0x1f, 0xffffffff; shfl.sync.bfly.b32 %r7, %r5, 8, 0x1f, 0xffffffff;
    setp.gt.f32 %p1, %f3, %f0; setp.eq.f32 %p2, %f3, %f0; setp.lt.u32 %p3, %r7, %r5; and.pred %p2, %p2, %p3; or.pred %p1, %p1, %p2;
    selp.f32 %f0, %f3, %f0, %p1; selp.u32 %r5, %r7, %r5, %p1;

    shfl.sync.bfly.b32 %f3, %f0, 4, 0x1f, 0xffffffff; shfl.sync.bfly.b32 %r7, %r5, 4, 0x1f, 0xffffffff;
    setp.gt.f32 %p1, %f3, %f0; setp.eq.f32 %p2, %f3, %f0; setp.lt.u32 %p3, %r7, %r5; and.pred %p2, %p2, %p3; or.pred %p1, %p1, %p2;
    selp.f32 %f0, %f3, %f0, %p1; selp.u32 %r5, %r7, %r5, %p1;

    shfl.sync.bfly.b32 %f3, %f0, 2, 0x1f, 0xffffffff; shfl.sync.bfly.b32 %r7, %r5, 2, 0x1f, 0xffffffff;
    setp.gt.f32 %p1, %f3, %f0; setp.eq.f32 %p2, %f3, %f0; setp.lt.u32 %p3, %r7, %r5; and.pred %p2, %p2, %p3; or.pred %p1, %p1, %p2;
    selp.f32 %f0, %f3, %f0, %p1; selp.u32 %r5, %r7, %r5, %p1;

    shfl.sync.bfly.b32 %f3, %f0, 1, 0x1f, 0xffffffff; shfl.sync.bfly.b32 %r7, %r5, 1, 0x1f, 0xffffffff;
    setp.gt.f32 %p1, %f3, %f0; setp.eq.f32 %p2, %f3, %f0; setp.lt.u32 %p3, %r7, %r5; and.pred %p2, %p2, %p3; or.pred %p1, %p1, %p2;
    selp.f32 %f0, %f3, %f0, %p1; selp.u32 %r5, %r7, %r5, %p1;

    setp.ne.u32 %p0, %r4, 0;
    @%p0 bra L_AM_SYNC;
    cvt.u64.u32 %rd4, %r3; shl.b64 %rd4, %rd4, 2;
    mov.u64 %rd5, s_val; add.u64 %rd5, %rd5, %rd4; st.shared.f32 [%rd5], %f0;
    mov.u64 %rd6, s_idx; add.u64 %rd6, %rd6, %rd4; st.shared.u32 [%rd6], %r5;

L_AM_SYNC:
    bar.sync 0;
    setp.ne.u32 %p0, %r2, 0;
    @%p0 bra L_AM_EX;

    mov.u64 %rd5, s_val;
    mov.u64 %rd6, s_idx;
    ld.shared.f32 %f0, [%rd5 + 0];
    ld.shared.u32 %r5, [%rd6 + 0];
    mov.u32 %r8, 1;
L_AM_BRED:
    setp.ge.u32 %p0, %r8, 8;
    @%p0 bra L_AM_WR;
    cvt.u64.u32 %rd4, %r8; shl.b64 %rd4, %rd4, 2;
    add.u64 %rd7, %rd5, %rd4; ld.shared.f32 %f3, [%rd7];
    add.u64 %rd8, %rd6, %rd4; ld.shared.u32 %r7, [%rd8];
    setp.gt.f32 %p1, %f3, %f0; setp.eq.f32 %p2, %f3, %f0; setp.lt.u32 %p3, %r7, %r5; and.pred %p2, %p2, %p3; or.pred %p1, %p1, %p2;
    selp.f32 %f0, %f3, %f0, %p1; selp.u32 %r5, %r7, %r5, %p1;
    add.u32 %r8, %r8, 1;
    bra L_AM_BRED;

L_AM_WR:
    cvt.u64.u32 %rd4, %r1; shl.b64 %rd4, %rd4, 2;
    add.u64 %rd7, %rd2, %rd4; st.global.f32 [%rd7], %f0;
    add.u64 %rd8, %rd3, %rd4; st.global.u32 [%rd8], %r5;
L_AM_EX:
    ret;
}

// ============================================================================
// 21. exl3_mul1_gemm_tc_int_f32: Native Tensor Core `mma.sync.aligned.m16n8k16` EXL3 GEMM!
//     (M = 1..=8, integer K in 1..=6 bpw; works on SM80/SM86/SM89/SM90/SM120/SM121!)
//     EXL3's 8 per-lane decoded f16 weights match `mma.sync.m16n8k16` Fragment A BIT-FOR-BIT
//     with ZERO warp shuffle, ZERO f16->f32 weight conversion, and 1 single Tensor Core op!
// ============================================================================
.visible .entry exl3_mul1_gemm_tc_int_f32(
    .param .u64 p_trellis,
    .param .u64 p_x_rot,
    .param .u64 p_y_rot,
    .param .u32 p_k_blocks,
    .param .u32 p_n_blocks,
    .param .u32 p_packed_u16,
    .param .u32 p_batch_m
)
{
    .shared .align 16 .u32 s_tile[512];
    .shared .align 16 .f32 s_red[1024];
    .reg .pred %p<6>;
    .reg .u32 %r<44>;
    .reg .u32 %pf<4>;
    .reg .b32 %ma<4>;
    .reg .b32 %mb<2>;
    .reg .b32 %hc<2>;
    .reg .b32 %tp<2>;
    .reg .u64 %rd<22>;
    .reg .f32 %f<16>;
    .reg .f32 %d<4>;

    ld.param.u64 %rd0, [p_trellis];
    ld.param.u64 %rd1, [p_x_rot];
    ld.param.u64 %rd2, [p_y_rot];
    ld.param.u32 %r0, [p_k_blocks];
    ld.param.u32 %r1, [p_n_blocks];
    ld.param.u32 %r2, [p_packed_u16];
    ld.param.u32 %r40, [p_batch_m];

    mov.u32 %r3, %ctaid.x;        // nb
    mov.u32 %r4, %tid.x;          // 0..255
    shr.u32 %r5, %r4, 5;          // warp_id 0..7
    and.b32 %r6, %r4, 31;         // lane 0..31

    shr.u32 %r7, %r2, 1;          // words = 8 * K
    shr.u32 %r36, %r7, 2;         // words_v4 = 2 * K
    shr.u32 %r8, %r2, 4;          // bits K in 1..=6

    mov.u64 %rd3, s_tile;
    shl.b32 %r10, %r5, 8;
    cvt.u64.u32 %rd4, %r10;
    add.u64 %rd3, %rd3, %rd4;     // warp_s_tile_base

    // Precompute lane's 3 contiguous big-endian word pointers & bit_off ONCE!
    shl.b32 %r19, %r6, 3;
    add.u32 %r19, %r19, 257;
    mul.lo.u32 %r20, %r19, %r8;
    sub.u32 %r20, %r20, 16;
    and.b32 %r21, %r20, 31;       // bit_off
    shr.u32 %r22, %r20, 5;
    setp.ge.u32 %p1, %r22, %r7;
    sub.u32 %r23, %r22, %r7;
    selp.u32 %r22, %r23, %r22, %p1;
    add.u32 %r23, %r22, 1;
    setp.ge.u32 %p1, %r23, %r7;
    selp.u32 %r23, 0, %r23, %p1;
    add.u32 %r24, %r23, 1;
    setp.ge.u32 %p1, %r24, %r7;
    selp.u32 %r24, 0, %r24, %p1;

    cvt.u64.u32 %rd10, %r22; shl.b64 %rd10, %rd10, 2; add.u64 %rd10, %rd3, %rd10;
    cvt.u64.u32 %rd11, %r23; shl.b64 %rd11, %rd11, 2; add.u64 %rd11, %rd3, %rd11;
    cvt.u64.u32 %rd12, %r24; shl.b64 %rd12, %rd12, 2; add.u64 %rd12, %rd3, %rd12;

    mov.b32 %hc0, 0x1eee1eee;     // packed f16x2(1/256 * scale)
    mov.b32 %hc1, 0xc931c931;     // packed f16x2(bias)

    setp.lt.u32 %p1, %r6, %r36;
    cvt.u64.u32 %rd15, %r6;
    shl.b64 %rd15, %rd15, 4;
    add.u64 %rd8, %rd3, %rd15;

    mad.lo.u32 %r14, %r5, %r1, %r3;
    mul.wide.u32 %rd5, %r14, %r2;
    shl.b64 %rd5, %rd5, 1;
    add.u64 %rd5, %rd0, %rd5;
    add.u64 %rd5, %rd5, %rd15;

    mul.wide.u32 %rd19, %r1, %r2;
    shl.b64 %rd19, %rd19, 4;

    cvt.u64.u32 %rd16, %r0; shl.b64 %rd16, %rd16, 6; // in_stride_bytes = k_blocks * 16 * 4
    cvt.u64.u32 %rd17, %r1; shl.b64 %rd17, %rd17, 6; // out_stride_bytes = n_blocks * 16 * 4

    // Fragment B pointer: col = groupID = lane >> 2 (token m in 0..7!), k = warp*16 + (lane&3)*2
    shr.u32 %r18, %r6, 2;         // groupID = token m (0..7)
    setp.lt.u32 %p5, %r18, %r40;  // active token lane?
    and.b32 %r11, %r6, 3;
    shl.b32 %r11, %r11, 1;        // 2 * tid_in_group (0, 2, 4, 6)
    shl.b32 %r17, %r5, 4;
    add.u32 %r17, %r17, %r11;     // warp_id * 16 + 2*t
    cvt.u64.u32 %rd9, %r17;
    shl.b64 %rd9, %rd9, 2;
    cvt.u64.u32 %rd13, %r18;
    mul.lo.u64 %rd13, %rd13, %rd16;
    add.u64 %rd9, %rd9, %rd13;
    add.u64 %rd9, %rd1, %rd9;     // &x_rot[groupID, warp*16 + 2*t]

    mov.f32 %d0, 0.0;
    mov.f32 %d1, 0.0;
    mov.f32 %d2, 0.0;
    mov.f32 %d3, 0.0;

    mov.u32 %r13, %r5;
    setp.lt.u32 %p0, %r13, %r0;
    @!%p0 bra L_TC_DONE;

    @%p1 ld.global.nc.v4.u32 {%pf0, %pf1, %pf2, %pf3}, [%rd5];

L_TC_LOOP:
    bar.warp.sync 0xffffffff;
    @%p1 st.shared.v4.u32 [%rd8], {%pf0, %pf1, %pf2, %pf3};
    bar.warp.sync 0xffffffff;

    add.u32 %r13, %r13, 8;
    setp.lt.u32 %p0, %r13, %r0;
    @!%p0 bra L_TC_COMP;
    add.u64 %rd5, %rd5, %rd19;
    @%p1 ld.global.nc.v4.u32 {%pf0, %pf1, %pf2, %pf3}, [%rd5];

L_TC_COMP:
    // Load Fragment B (ONLY 2 v2.f32 loads on active token lanes!)
    mov.b32 %mb0, 0;
    mov.b32 %mb1, 0;
    @%p5 ld.global.nc.v2.f32 {%f0, %f1}, [%rd9];
    @%p5 ld.global.nc.v2.f32 {%f2, %f3}, [%rd9 + 32];

    ld.shared.u32 %r25, [%rd10];
    ld.shared.u32 %r26, [%rd11];
    ld.shared.u32 %r27, [%rd12];
    shf.l.clamp.b32 %r28, %r26, %r25, %r21;
    shf.l.clamp.b32 %r29, %r27, %r26, %r21;

    // Decode 8 EXL3 `mul1` weights in 4 vectorized `prmt.b32` + `fma.rn.f16x2` pairs straight into `%ma0..%ma3`!
    // (-32 instructions/tile: 0 cvt.u16, 0 mov.b16, 0 scalar fma.f16, 0 fragment packing!)
    shr.u32 %r30, %r28, 16; mul.lo.u32 %r31, %r30, 0x83DCD12D; dp4a.u32.u32 %r32, %r31, 0x01010101, 0x6400;
    shf.l.clamp.b32 %r28, %r29, %r28, %r8; shl.b32 %r29, %r29, %r8;
    shr.u32 %r30, %r28, 16; mul.lo.u32 %r31, %r30, 0x83DCD12D; dp4a.u32.u32 %r33, %r31, 0x01010101, 0x6400;
    prmt.b32 %tp0, %r32, %r33, 0x5410;
    fma.rn.f16x2 %ma0, %tp0, %hc0, %hc1;   // (row = groupID,     k = 2t,   2t+1)

    shf.l.clamp.b32 %r28, %r29, %r28, %r8; shl.b32 %r29, %r29, %r8;
    shr.u32 %r30, %r28, 16; mul.lo.u32 %r31, %r30, 0x83DCD12D; dp4a.u32.u32 %r32, %r31, 0x01010101, 0x6400;
    shf.l.clamp.b32 %r28, %r29, %r28, %r8; shl.b32 %r29, %r29, %r8;
    shr.u32 %r30, %r28, 16; mul.lo.u32 %r31, %r30, 0x83DCD12D; dp4a.u32.u32 %r33, %r31, 0x01010101, 0x6400;
    prmt.b32 %tp1, %r32, %r33, 0x5410;
    fma.rn.f16x2 %ma2, %tp1, %hc0, %hc1;   // (row = groupID,     k = 2t+8, 2t+9)

    shf.l.clamp.b32 %r28, %r29, %r28, %r8; shl.b32 %r29, %r29, %r8;
    shr.u32 %r30, %r28, 16; mul.lo.u32 %r31, %r30, 0x83DCD12D; dp4a.u32.u32 %r32, %r31, 0x01010101, 0x6400;
    shf.l.clamp.b32 %r28, %r29, %r28, %r8; shl.b32 %r29, %r29, %r8;
    shr.u32 %r30, %r28, 16; mul.lo.u32 %r31, %r30, 0x83DCD12D; dp4a.u32.u32 %r33, %r31, 0x01010101, 0x6400;
    prmt.b32 %tp0, %r32, %r33, 0x5410;
    fma.rn.f16x2 %ma1, %tp0, %hc0, %hc1;   // (row = groupID + 8, k = 2t,   2t+1)

    shf.l.clamp.b32 %r28, %r29, %r28, %r8; shl.b32 %r29, %r29, %r8;
    shr.u32 %r30, %r28, 16; mul.lo.u32 %r31, %r30, 0x83DCD12D; dp4a.u32.u32 %r32, %r31, 0x01010101, 0x6400;
    shf.l.clamp.b32 %r28, %r29, %r28, %r8;
    shr.u32 %r30, %r28, 16; mul.lo.u32 %r31, %r30, 0x83DCD12D; dp4a.u32.u32 %r33, %r31, 0x01010101, 0x6400;
    prmt.b32 %tp1, %r32, %r33, 0x5410;
    fma.rn.f16x2 %ma3, %tp1, %hc0, %hc1;   // (row = groupID + 8, k = 2t+8, 2t+9)

    @%p5 cvt.rn.f16x2.f32 %mb0, %f1, %f0;
    @%p5 cvt.rn.f16x2.f32 %mb1, %f3, %f2;

    // ONE single Tensor Core instruction computes the entire 16x16 x 16x8 tile across ALL M<=8 tokens!
    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32
        {%d0, %d1, %d2, %d3},
        {%ma0, %ma1, %ma2, %ma3},
        {%mb0, %mb1},
        {%d0, %d1, %d2, %d3};

    add.u64 %rd9, %rd9, 512;
    @%p0 bra L_TC_LOOP;

L_TC_DONE:
    // Store warp's 16x8 accumulator tile directly into s_red[warp_id][m][c] (ZERO warp shuffle!)
    shl.b32 %r39, %r5, 7;         // warp_id * 128
    shl.b32 %r35, %r11, 4;        // (2 * tid_in_group) * 16
    add.u32 %r39, %r39, %r35;
    add.u32 %r39, %r39, %r18;     // + groupID
    mov.u64 %rd14, s_red;
    cvt.u64.u32 %rd18, %r39; shl.b64 %rd18, %rd18, 2;
    add.u64 %rd14, %rd14, %rd18;

    st.shared.f32 [%rd14 +  0], %d0;  // m = 2*t,     c = groupID
    st.shared.f32 [%rd14 + 32], %d2;  // m = 2*t,     c = groupID + 8
    st.shared.f32 [%rd14 + 64], %d1;  // m = 2*t + 1, c = groupID
    st.shared.f32 [%rd14 + 96], %d3;  // m = 2*t + 1, c = groupID + 8

    bar.sync 0;
    setp.ge.u32 %p1, %r4, 128;
    @%p1 bra L_TC_EX;
    shr.u32 %r35, %r4, 4;         // m = 0..7
    and.b32 %r38, %r4, 15;        // c = 0..15
    setp.ge.u32 %p1, %r35, %r40;
    @%p1 bra L_TC_EX;

    shl.b32 %r39, %r35, 4;
    add.u32 %r39, %r39, %r38;
    mov.u64 %rd14, s_red;
    cvt.u64.u32 %rd18, %r39; shl.b64 %rd18, %rd18, 2;
    add.u64 %rd14, %rd14, %rd18;
    ld.shared.f32 %f10, [%rd14 +    0];
    ld.shared.f32 %f11, [%rd14 +  512];
    ld.shared.f32 %f12, [%rd14 + 1024];
    ld.shared.f32 %f13, [%rd14 + 1536];
    add.f32 %f10, %f10, %f11;
    add.f32 %f12, %f12, %f13;
    add.f32 %f10, %f10, %f12;
    ld.shared.f32 %f11, [%rd14 + 2048];
    ld.shared.f32 %f12, [%rd14 + 2560];
    ld.shared.f32 %f13, [%rd14 + 3072];
    ld.shared.f32 %f14, [%rd14 + 3584];
    add.f32 %f11, %f11, %f12;
    add.f32 %f13, %f13, %f14;
    add.f32 %f11, %f11, %f13;
    add.f32 %f10, %f10, %f11;

    cvt.u64.u32 %rd20, %r35;
    mul.lo.u64 %rd20, %rd20, %rd17;
    shl.b32 %r39, %r3, 4;
    add.u32 %r39, %r39, %r38;
    cvt.u64.u32 %rd21, %r39; shl.b64 %rd21, %rd21, 2;
    add.u64 %rd20, %rd20, %rd21;
    add.u64 %rd20, %rd2, %rd20;
    st.global.f32 [%rd20], %f10;

L_TC_EX:
    ret;
}

// ============================================================================
// 22. exl3_had128_gather_pre_f32: Fused Sparse-Row Gather + suh_f16 + H_128 / sqrt(128)!
//     Eliminates all `d_x_pack` DtoD copies in active-token routed expert sub-batching!
//     src_m = (p_slots >> (row * 4)) & 0xF; grid_x = active_m * chunks_per_row, block_x = 32.
// ============================================================================
.visible .entry exl3_had128_gather_pre_f32(
    .param .u64 p_in,
    .param .u64 p_out,
    .param .u64 p_scale_f16,
    .param .u32 p_chunks_per_row,
    .param .u32 p_slots
)
{
    .reg .pred %p<4>;
    .reg .u16 %rs<4>;
    .reg .f16 %h<4>;
    .reg .u32 %r<18>;
    .reg .u64 %rd<10>;
    .reg .f32 %f<20>;

    ld.param.u64 %rd0, [p_in];
    ld.param.u64 %rd1, [p_out];
    ld.param.u64 %rd2, [p_scale_f16];
    ld.param.u32 %r0, [p_chunks_per_row];
    ld.param.u32 %r15, [p_slots];

    mov.u32 %r2, %ctaid.x;
    mov.u32 %r3, %tid.x;
    div.u32 %r4, %r2, %r0;        // dst_row = ai (0..active_m-1)
    rem.u32 %r5, %r2, %r0;        // chunk
    shl.b32 %r16, %r4, 2;         // ai * 4
    shr.u32 %r17, %r15, %r16;
    and.b32 %r17, %r17, 15;       // src_m = (p_slots >> (ai*4)) & 0xF

    shl.b32 %r6, %r5, 7;
    shl.b32 %r7, %r3, 2;
    add.u32 %r8, %r6, %r7;        // col_base

    // src offset = (src_m * chunks * 128 + col_base) * 4
    mul.lo.u32 %r9, %r17, %r0; shl.b32 %r9, %r9, 7; add.u32 %r9, %r9, %r8;
    cvt.u64.u32 %rd3, %r9; shl.b64 %rd3, %rd3, 2;
    add.u64 %rd4, %rd0, %rd3;

    // dst offset = (dst_row * chunks * 128 + col_base) * 4
    mul.lo.u32 %r1, %r4, %r0; shl.b32 %r1, %r1, 7; add.u32 %r1, %r1, %r8;
    cvt.u64.u32 %rd8, %r1; shl.b64 %rd8, %rd8, 2;
    add.u64 %rd5, %rd1, %rd8;

    cvt.u64.u32 %rd6, %r8; shl.b64 %rd6, %rd6, 1;
    add.u64 %rd7, %rd2, %rd6;

    ld.global.nc.v4.f32 {%f0, %f1, %f2, %f3}, [%rd4];
    ld.global.nc.v2.u32 {%r10, %r11}, [%rd7];

    cvt.u16.u32 %rs0, %r10; shr.u32 %r12, %r10, 16; cvt.u16.u32 %rs1, %r12;
    cvt.u16.u32 %rs2, %r11; shr.u32 %r13, %r11, 16; cvt.u16.u32 %rs3, %r13;
    mov.b16 %h0, %rs0; cvt.f32.f16 %f4, %h0;
    mov.b16 %h1, %rs1; cvt.f32.f16 %f5, %h1;
    mov.b16 %h2, %rs2; cvt.f32.f16 %f6, %h2;
    mov.b16 %h3, %rs3; cvt.f32.f16 %f7, %h3;

    mul.f32 %f0, %f0, %f4; mul.f32 %f1, %f1, %f5;
    mul.f32 %f2, %f2, %f6; mul.f32 %f3, %f3, %f7;

    add.f32 %f8, %f0, %f1; sub.f32 %f9, %f0, %f1;
    add.f32 %f10, %f2, %f3; sub.f32 %f11, %f2, %f3;
    add.f32 %f0, %f8, %f10; add.f32 %f1, %f9, %f11;
    sub.f32 %f2, %f8, %f10; sub.f32 %f3, %f9, %f11;

    shfl.sync.bfly.b32 %f12, %f0, 1, 0x1f, 0xffffffff; shfl.sync.bfly.b32 %f13, %f1, 1, 0x1f, 0xffffffff;
    shfl.sync.bfly.b32 %f14, %f2, 1, 0x1f, 0xffffffff; shfl.sync.bfly.b32 %f15, %f3, 1, 0x1f, 0xffffffff;
    and.b32 %r14, %r3, 1; setp.ne.u32 %p1, %r14, 0;
    @%p1 neg.f32 %f0, %f0; @%p1 neg.f32 %f1, %f1; @%p1 neg.f32 %f2, %f2; @%p1 neg.f32 %f3, %f3;
    add.f32 %f0, %f0, %f12; add.f32 %f1, %f1, %f13; add.f32 %f2, %f2, %f14; add.f32 %f3, %f3, %f15;

    shfl.sync.bfly.b32 %f12, %f0, 2, 0x1f, 0xffffffff; shfl.sync.bfly.b32 %f13, %f1, 2, 0x1f, 0xffffffff;
    shfl.sync.bfly.b32 %f14, %f2, 2, 0x1f, 0xffffffff; shfl.sync.bfly.b32 %f15, %f3, 2, 0x1f, 0xffffffff;
    and.b32 %r14, %r3, 2; setp.ne.u32 %p1, %r14, 0;
    @%p1 neg.f32 %f0, %f0; @%p1 neg.f32 %f1, %f1; @%p1 neg.f32 %f2, %f2; @%p1 neg.f32 %f3, %f3;
    add.f32 %f0, %f0, %f12; add.f32 %f1, %f1, %f13; add.f32 %f2, %f2, %f14; add.f32 %f3, %f3, %f15;

    shfl.sync.bfly.b32 %f12, %f0, 4, 0x1f, 0xffffffff; shfl.sync.bfly.b32 %f13, %f1, 4, 0x1f, 0xffffffff;
    shfl.sync.bfly.b32 %f14, %f2, 4, 0x1f, 0xffffffff; shfl.sync.bfly.b32 %f15, %f3, 4, 0x1f, 0xffffffff;
    and.b32 %r14, %r3, 4; setp.ne.u32 %p1, %r14, 0;
    @%p1 neg.f32 %f0, %f0; @%p1 neg.f32 %f1, %f1; @%p1 neg.f32 %f2, %f2; @%p1 neg.f32 %f3, %f3;
    add.f32 %f0, %f0, %f12; add.f32 %f1, %f1, %f13; add.f32 %f2, %f2, %f14; add.f32 %f3, %f3, %f15;

    shfl.sync.bfly.b32 %f12, %f0, 8, 0x1f, 0xffffffff; shfl.sync.bfly.b32 %f13, %f1, 8, 0x1f, 0xffffffff;
    shfl.sync.bfly.b32 %f14, %f2, 8, 0x1f, 0xffffffff; shfl.sync.bfly.b32 %f15, %f3, 8, 0x1f, 0xffffffff;
    and.b32 %r14, %r3, 8; setp.ne.u32 %p1, %r14, 0;
    @%p1 neg.f32 %f0, %f0; @%p1 neg.f32 %f1, %f1; @%p1 neg.f32 %f2, %f2; @%p1 neg.f32 %f3, %f3;
    add.f32 %f0, %f0, %f12; add.f32 %f1, %f1, %f13; add.f32 %f2, %f2, %f14; add.f32 %f3, %f3, %f15;

    shfl.sync.bfly.b32 %f12, %f0, 16, 0x1f, 0xffffffff; shfl.sync.bfly.b32 %f13, %f1, 16, 0x1f, 0xffffffff;
    shfl.sync.bfly.b32 %f14, %f2, 16, 0x1f, 0xffffffff; shfl.sync.bfly.b32 %f15, %f3, 16, 0x1f, 0xffffffff;
    and.b32 %r14, %r3, 16; setp.ne.u32 %p1, %r14, 0;
    @%p1 neg.f32 %f0, %f0; @%p1 neg.f32 %f1, %f1; @%p1 neg.f32 %f2, %f2; @%p1 neg.f32 %f3, %f3;
    add.f32 %f0, %f0, %f12; add.f32 %f1, %f1, %f13; add.f32 %f2, %f2, %f14; add.f32 %f3, %f3, %f15;

    mul.f32 %f0, %f0, 0f3DB504F3; mul.f32 %f1, %f1, 0f3DB504F3;
    mul.f32 %f2, %f2, 0f3DB504F3; mul.f32 %f3, %f3, 0f3DB504F3;
    st.global.v4.f32 [%rd5], {%f0, %f1, %f2, %f3};
    ret;
}

// ============================================================================
// 23. dsv41_swiglu_had128_pre_f32: Fused Clamped SwiGLU + w2.suh_f16 + H_128 / sqrt(128)!
//     Eliminates `d_act` VRAM write+read AND 1 kernel launch on EVERY shared & routed expert!
//     grid_x = batch_m * (inter / 128), block_x = 32.
// ============================================================================
.visible .entry dsv41_swiglu_had128_pre_f32(
    .param .u64 p_gate,
    .param .u64 p_up,
    .param .u64 p_out_rot,
    .param .u64 p_suh_f16,
    .param .u32 p_chunks_per_row,
    .param .f32 p_limit
)
{
    .reg .pred %p<2>;
    .reg .u16 %rs<4>;
    .reg .f16 %h<4>;
    .reg .u32 %r<16>;
    .reg .u64 %rd<12>;
    .reg .f32 %f<24>;
    .reg .f32 %u<4>;
    .reg .f32 %lim, %nlim, %t0, %t1;

    ld.param.u64 %rd0, [p_gate];
    ld.param.u64 %rd1, [p_up];
    ld.param.u64 %rd2, [p_out_rot];
    ld.param.u64 %rd10, [p_suh_f16];
    ld.param.u32 %r0, [p_chunks_per_row];
    ld.param.f32 %lim, [p_limit];
    neg.f32 %nlim, %lim;

    mov.u32 %r2, %ctaid.x;
    mov.u32 %r3, %tid.x;
    div.u32 %r4, %r2, %r0;
    rem.u32 %r5, %r2, %r0;

    shl.b32 %r6, %r5, 7;
    shl.b32 %r7, %r3, 2;
    add.u32 %r8, %r6, %r7;

    mul.lo.u32 %r9, %r4, %r0; shl.b32 %r9, %r9, 7; add.u32 %r9, %r9, %r8;
    cvt.u64.u32 %rd3, %r9; shl.b64 %rd3, %rd3, 2;
    add.u64 %rd4, %rd0, %rd3;     // gate
    add.u64 %rd5, %rd1, %rd3;     // up
    add.u64 %rd6, %rd2, %rd3;     // out_rot

    cvt.u64.u32 %rd7, %r8; shl.b64 %rd7, %rd7, 1;
    add.u64 %rd8, %rd10, %rd7;    // suh_f16

    ld.global.nc.v4.f32 {%f0, %f1, %f2, %f3}, [%rd4];
    ld.global.nc.v4.f32 {%u0, %u1, %u2, %u3}, [%rd5];
    ld.global.nc.v2.u32 {%r10, %r11}, [%rd8];

    cvt.u16.u32 %rs0, %r10; shr.u32 %r12, %r10, 16; cvt.u16.u32 %rs1, %r12;
    cvt.u16.u32 %rs2, %r11; shr.u32 %r13, %r11, 16; cvt.u16.u32 %rs3, %r13;
    mov.b16 %h0, %rs0; cvt.f32.f16 %f4, %h0;
    mov.b16 %h1, %rs1; cvt.f32.f16 %f5, %h1;
    mov.b16 %h2, %rs2; cvt.f32.f16 %f6, %h2;
    mov.b16 %h3, %rs3; cvt.f32.f16 %f7, %h3;

    // Clamped SwiGLU * w2.suh on all 4 elements in registers!
    min.f32 %f0, %f0, %lim; min.f32 %u0, %u0, %lim; max.f32 %u0, %u0, %nlim;
    mul.f32 %t0, %f0, 0fBFB8AA3B; ex2.approx.f32 %t1, %t0; add.f32 %t1, %t1, 1.0; rcp.approx.f32 %t1, %t1;
    mul.f32 %f0, %f0, %t1; mul.f32 %f0, %f0, %u0; mul.f32 %f0, %f0, %f4;

    min.f32 %f1, %f1, %lim; min.f32 %u1, %u1, %lim; max.f32 %u1, %u1, %nlim;
    mul.f32 %t0, %f1, 0fBFB8AA3B; ex2.approx.f32 %t1, %t0; add.f32 %t1, %t1, 1.0; rcp.approx.f32 %t1, %t1;
    mul.f32 %f1, %f1, %t1; mul.f32 %f1, %f1, %u1; mul.f32 %f1, %f1, %f5;

    min.f32 %f2, %f2, %lim; min.f32 %u2, %u2, %lim; max.f32 %u2, %u2, %nlim;
    mul.f32 %t0, %f2, 0fBFB8AA3B; ex2.approx.f32 %t1, %t0; add.f32 %t1, %t1, 1.0; rcp.approx.f32 %t1, %t1;
    mul.f32 %f2, %f2, %t1; mul.f32 %f2, %f2, %u2; mul.f32 %f2, %f2, %f6;

    min.f32 %f3, %f3, %lim; min.f32 %u3, %u3, %lim; max.f32 %u3, %u3, %nlim;
    mul.f32 %t0, %f3, 0fBFB8AA3B; ex2.approx.f32 %t1, %t0; add.f32 %t1, %t1, 1.0; rcp.approx.f32 %t1, %t1;
    mul.f32 %f3, %f3, %t1; mul.f32 %f3, %f3, %u3; mul.f32 %f3, %f3, %f7;

    // 128-pt Sylvester Hadamard
    add.f32 %f8, %f0, %f1; sub.f32 %f9, %f0, %f1;
    add.f32 %f10, %f2, %f3; sub.f32 %f11, %f2, %f3;
    add.f32 %f0, %f8, %f10; add.f32 %f1, %f9, %f11;
    sub.f32 %f2, %f8, %f10; sub.f32 %f3, %f9, %f11;

    shfl.sync.bfly.b32 %f12, %f0, 1, 0x1f, 0xffffffff; shfl.sync.bfly.b32 %f13, %f1, 1, 0x1f, 0xffffffff;
    shfl.sync.bfly.b32 %f14, %f2, 1, 0x1f, 0xffffffff; shfl.sync.bfly.b32 %f15, %f3, 1, 0x1f, 0xffffffff;
    and.b32 %r14, %r3, 1; setp.ne.u32 %p1, %r14, 0;
    @%p1 neg.f32 %f0, %f0; @%p1 neg.f32 %f1, %f1; @%p1 neg.f32 %f2, %f2; @%p1 neg.f32 %f3, %f3;
    add.f32 %f0, %f0, %f12; add.f32 %f1, %f1, %f13; add.f32 %f2, %f2, %f14; add.f32 %f3, %f3, %f15;

    shfl.sync.bfly.b32 %f12, %f0, 2, 0x1f, 0xffffffff; shfl.sync.bfly.b32 %f13, %f1, 2, 0x1f, 0xffffffff;
    shfl.sync.bfly.b32 %f14, %f2, 2, 0x1f, 0xffffffff; shfl.sync.bfly.b32 %f15, %f3, 2, 0x1f, 0xffffffff;
    and.b32 %r14, %r3, 2; setp.ne.u32 %p1, %r14, 0;
    @%p1 neg.f32 %f0, %f0; @%p1 neg.f32 %f1, %f1; @%p1 neg.f32 %f2, %f2; @%p1 neg.f32 %f3, %f3;
    add.f32 %f0, %f0, %f12; add.f32 %f1, %f1, %f13; add.f32 %f2, %f2, %f14; add.f32 %f3, %f3, %f15;

    shfl.sync.bfly.b32 %f12, %f0, 4, 0x1f, 0xffffffff; shfl.sync.bfly.b32 %f13, %f1, 4, 0x1f, 0xffffffff;
    shfl.sync.bfly.b32 %f14, %f2, 4, 0x1f, 0xffffffff; shfl.sync.bfly.b32 %f15, %f3, 4, 0x1f, 0xffffffff;
    and.b32 %r14, %r3, 4; setp.ne.u32 %p1, %r14, 0;
    @%p1 neg.f32 %f0, %f0; @%p1 neg.f32 %f1, %f1; @%p1 neg.f32 %f2, %f2; @%p1 neg.f32 %f3, %f3;
    add.f32 %f0, %f0, %f12; add.f32 %f1, %f1, %f13; add.f32 %f2, %f2, %f14; add.f32 %f3, %f3, %f15;

    shfl.sync.bfly.b32 %f12, %f0, 8, 0x1f, 0xffffffff; shfl.sync.bfly.b32 %f13, %f1, 8, 0x1f, 0xffffffff;
    shfl.sync.bfly.b32 %f14, %f2, 8, 0x1f, 0xffffffff; shfl.sync.bfly.b32 %f15, %f3, 8, 0x1f, 0xffffffff;
    and.b32 %r14, %r3, 8; setp.ne.u32 %p1, %r14, 0;
    @%p1 neg.f32 %f0, %f0; @%p1 neg.f32 %f1, %f1; @%p1 neg.f32 %f2, %f2; @%p1 neg.f32 %f3, %f3;
    add.f32 %f0, %f0, %f12; add.f32 %f1, %f1, %f13; add.f32 %f2, %f2, %f14; add.f32 %f3, %f3, %f15;

    shfl.sync.bfly.b32 %f12, %f0, 16, 0x1f, 0xffffffff; shfl.sync.bfly.b32 %f13, %f1, 16, 0x1f, 0xffffffff;
    shfl.sync.bfly.b32 %f14, %f2, 16, 0x1f, 0xffffffff; shfl.sync.bfly.b32 %f15, %f3, 16, 0x1f, 0xffffffff;
    and.b32 %r14, %r3, 16; setp.ne.u32 %p1, %r14, 0;
    @%p1 neg.f32 %f0, %f0; @%p1 neg.f32 %f1, %f1; @%p1 neg.f32 %f2, %f2; @%p1 neg.f32 %f3, %f3;
    add.f32 %f0, %f0, %f12; add.f32 %f1, %f1, %f13; add.f32 %f2, %f2, %f14; add.f32 %f3, %f3, %f15;

    mul.f32 %f0, %f0, 0f3DB504F3; mul.f32 %f1, %f1, 0f3DB504F3;
    mul.f32 %f2, %f2, 0f3DB504F3; mul.f32 %f3, %f3, 0f3DB504F3;
    st.global.v4.f32 [%rd6], {%f0, %f1, %f2, %f3};
    ret;
}

// ============================================================================
// 24. exl3_had128_scatter_accum_f32: Fused H_128 / sqrt(128) * svh_f16 + Scattered Weighted Accum!
//     Eliminates `d_down` VRAM write+read AND collapses 2..7 launches into 1 per routed expert!
//     dst_m = (p_slots >> (ai * 4)) & 0xF; d_sub_y[dst_m, :] += w[ai] * svh * H_128(y_rot[ai, :])
// ============================================================================
.visible .entry exl3_had128_scatter_accum_f32(
    .param .u64 p_in_rot,
    .param .u64 p_sub_y,
    .param .u64 p_svh_f16,
    .param .u32 p_chunks_per_row,
    .param .u32 p_slots,
    .param .f32 p_w0,
    .param .f32 p_w1,
    .param .f32 p_w2,
    .param .f32 p_w3,
    .param .f32 p_w4,
    .param .f32 p_w5,
    .param .f32 p_w6,
    .param .f32 p_w7
)
{
    .reg .pred %p<4>;
    .reg .u16 %rs<4>;
    .reg .f16 %h<4>;
    .reg .u32 %r<18>;
    .reg .u64 %rd<10>;
    .reg .f32 %f<22>;
    .reg .f32 %y<4>;
    .reg .f32 %rw, %wt;

    ld.param.u64 %rd0, [p_in_rot];
    ld.param.u64 %rd1, [p_sub_y];
    ld.param.u64 %rd2, [p_svh_f16];
    ld.param.u32 %r0, [p_chunks_per_row];
    ld.param.u32 %r15, [p_slots];

    mov.u32 %r2, %ctaid.x;
    mov.u32 %r3, %tid.x;
    div.u32 %r4, %r2, %r0;        // src_row = ai (0..active_m-1)
    rem.u32 %r5, %r2, %r0;        // chunk
    shl.b32 %r16, %r4, 2;
    shr.u32 %r17, %r15, %r16;
    and.b32 %r17, %r17, 15;       // dst_m = (p_slots >> (ai*4)) & 0xF

    // Select router weight %rw for row ai (0..7) branchlessly!
    ld.param.f32 %rw, [p_w0];
    ld.param.f32 %wt, [p_w1]; setp.eq.u32 %p2, %r4, 1; selp.f32 %rw, %wt, %rw, %p2;
    ld.param.f32 %wt, [p_w2]; setp.eq.u32 %p2, %r4, 2; selp.f32 %rw, %wt, %rw, %p2;
    ld.param.f32 %wt, [p_w3]; setp.eq.u32 %p2, %r4, 3; selp.f32 %rw, %wt, %rw, %p2;
    ld.param.f32 %wt, [p_w4]; setp.eq.u32 %p2, %r4, 4; selp.f32 %rw, %wt, %rw, %p2;
    ld.param.f32 %wt, [p_w5]; setp.eq.u32 %p2, %r4, 5; selp.f32 %rw, %wt, %rw, %p2;
    ld.param.f32 %wt, [p_w6]; setp.eq.u32 %p2, %r4, 6; selp.f32 %rw, %wt, %rw, %p2;
    ld.param.f32 %wt, [p_w7]; setp.eq.u32 %p2, %r4, 7; selp.f32 %rw, %wt, %rw, %p2;

    shl.b32 %r6, %r5, 7;
    shl.b32 %r7, %r3, 2;
    add.u32 %r8, %r6, %r7;

    mul.lo.u32 %r9, %r4, %r0; shl.b32 %r9, %r9, 7; add.u32 %r9, %r9, %r8;
    cvt.u64.u32 %rd3, %r9; shl.b64 %rd3, %rd3, 2;
    add.u64 %rd4, %rd0, %rd3;     // in_rot[ai]

    mul.lo.u32 %r1, %r17, %r0; shl.b32 %r1, %r1, 7; add.u32 %r1, %r1, %r8;
    cvt.u64.u32 %rd8, %r1; shl.b64 %rd8, %rd8, 2;
    add.u64 %rd5, %rd1, %rd8;     // sub_y[dst_m]

    cvt.u64.u32 %rd6, %r8; shl.b64 %rd6, %rd6, 1;
    add.u64 %rd7, %rd2, %rd6;     // svh_f16

    ld.global.nc.v4.f32 {%f0, %f1, %f2, %f3}, [%rd4];
    ld.global.nc.v2.u32 {%r10, %r11}, [%rd7];

    // 128-pt Sylvester Hadamard
    add.f32 %f8, %f0, %f1; sub.f32 %f9, %f0, %f1;
    add.f32 %f10, %f2, %f3; sub.f32 %f11, %f2, %f3;
    add.f32 %f0, %f8, %f10; add.f32 %f1, %f9, %f11;
    sub.f32 %f2, %f8, %f10; sub.f32 %f3, %f9, %f11;

    shfl.sync.bfly.b32 %f12, %f0, 1, 0x1f, 0xffffffff; shfl.sync.bfly.b32 %f13, %f1, 1, 0x1f, 0xffffffff;
    shfl.sync.bfly.b32 %f14, %f2, 1, 0x1f, 0xffffffff; shfl.sync.bfly.b32 %f15, %f3, 1, 0x1f, 0xffffffff;
    and.b32 %r14, %r3, 1; setp.ne.u32 %p1, %r14, 0;
    @%p1 neg.f32 %f0, %f0; @%p1 neg.f32 %f1, %f1; @%p1 neg.f32 %f2, %f2; @%p1 neg.f32 %f3, %f3;
    add.f32 %f0, %f0, %f12; add.f32 %f1, %f1, %f13; add.f32 %f2, %f2, %f14; add.f32 %f3, %f3, %f15;

    shfl.sync.bfly.b32 %f12, %f0, 2, 0x1f, 0xffffffff; shfl.sync.bfly.b32 %f13, %f1, 2, 0x1f, 0xffffffff;
    shfl.sync.bfly.b32 %f14, %f2, 2, 0x1f, 0xffffffff; shfl.sync.bfly.b32 %f15, %f3, 2, 0x1f, 0xffffffff;
    and.b32 %r14, %r3, 2; setp.ne.u32 %p1, %r14, 0;
    @%p1 neg.f32 %f0, %f0; @%p1 neg.f32 %f1, %f1; @%p1 neg.f32 %f2, %f2; @%p1 neg.f32 %f3, %f3;
    add.f32 %f0, %f0, %f12; add.f32 %f1, %f1, %f13; add.f32 %f2, %f2, %f14; add.f32 %f3, %f3, %f15;

    shfl.sync.bfly.b32 %f12, %f0, 4, 0x1f, 0xffffffff; shfl.sync.bfly.b32 %f13, %f1, 4, 0x1f, 0xffffffff;
    shfl.sync.bfly.b32 %f14, %f2, 4, 0x1f, 0xffffffff; shfl.sync.bfly.b32 %f15, %f3, 4, 0x1f, 0xffffffff;
    and.b32 %r14, %r3, 4; setp.ne.u32 %p1, %r14, 0;
    @%p1 neg.f32 %f0, %f0; @%p1 neg.f32 %f1, %f1; @%p1 neg.f32 %f2, %f2; @%p1 neg.f32 %f3, %f3;
    add.f32 %f0, %f0, %f12; add.f32 %f1, %f1, %f13; add.f32 %f2, %f2, %f14; add.f32 %f3, %f3, %f15;

    shfl.sync.bfly.b32 %f12, %f0, 8, 0x1f, 0xffffffff; shfl.sync.bfly.b32 %f13, %f1, 8, 0x1f, 0xffffffff;
    shfl.sync.bfly.b32 %f14, %f2, 8, 0x1f, 0xffffffff; shfl.sync.bfly.b32 %f15, %f3, 8, 0x1f, 0xffffffff;
    and.b32 %r14, %r3, 8; setp.ne.u32 %p1, %r14, 0;
    @%p1 neg.f32 %f0, %f0; @%p1 neg.f32 %f1, %f1; @%p1 neg.f32 %f2, %f2; @%p1 neg.f32 %f3, %f3;
    add.f32 %f0, %f0, %f12; add.f32 %f1, %f1, %f13; add.f32 %f2, %f2, %f14; add.f32 %f3, %f3, %f15;

    shfl.sync.bfly.b32 %f12, %f0, 16, 0x1f, 0xffffffff; shfl.sync.bfly.b32 %f13, %f1, 16, 0x1f, 0xffffffff;
    shfl.sync.bfly.b32 %f14, %f2, 16, 0x1f, 0xffffffff; shfl.sync.bfly.b32 %f15, %f3, 16, 0x1f, 0xffffffff;
    and.b32 %r14, %r3, 16; setp.ne.u32 %p1, %r14, 0;
    @%p1 neg.f32 %f0, %f0; @%p1 neg.f32 %f1, %f1; @%p1 neg.f32 %f2, %f2; @%p1 neg.f32 %f3, %f3;
    add.f32 %f0, %f0, %f12; add.f32 %f1, %f1, %f13; add.f32 %f2, %f2, %f14; add.f32 %f3, %f3, %f15;

    cvt.u16.u32 %rs0, %r10; shr.u32 %r12, %r10, 16; cvt.u16.u32 %rs1, %r12;
    cvt.u16.u32 %rs2, %r11; shr.u32 %r13, %r11, 16; cvt.u16.u32 %rs3, %r13;
    mov.b16 %h0, %rs0; cvt.f32.f16 %f4, %h0;
    mov.b16 %h1, %rs1; cvt.f32.f16 %f5, %h1;
    mov.b16 %h2, %rs2; cvt.f32.f16 %f6, %h2;
    mov.b16 %h3, %rs3; cvt.f32.f16 %f7, %h3;

    // Multiply by (1 / sqrt(128)) * svh * router_weight and accumulate into d_sub_y[dst_m]!
    mul.f32 %f16, %rw, 0f3DB504F3;
    mul.f32 %f4, %f4, %f16; mul.f32 %f5, %f5, %f16;
    mul.f32 %f6, %f6, %f16; mul.f32 %f7, %f7, %f16;

    ld.global.v4.f32 {%y0, %y1, %y2, %y3}, [%rd5];
    fma.rn.f32 %y0, %f0, %f4, %y0;
    fma.rn.f32 %y1, %f1, %f5, %y1;
    fma.rn.f32 %y2, %f2, %f6, %y2;
    fma.rn.f32 %y3, %f3, %f7, %y3;
    st.global.v4.f32 [%rd5], {%y0, %y1, %y2, %y3};
    ret;
}

// ============================================================================
// 25. exl3_had128_gather_pre2_f32: Dual-`suh` Sparse-Row Gather + Pre-Hadamard!
//     Reads `d_x[src_m]` ONCE and writes BOTH `H_128(x * suh1)` and `H_128(x * suh2)`!
//     Replaces 2 pre-Hadamard launches for (w1, w3) and (wq_a, wkv) with 1!
//     grid_x = active_m * chunks_per_row, block_x = 32.
// ============================================================================
.visible .entry exl3_had128_gather_pre2_f32(
    .param .u64 p_in,
    .param .u64 p_out1,
    .param .u64 p_out2,
    .param .u64 p_suh1,
    .param .u64 p_suh2,
    .param .u32 p_chunks_per_row,
    .param .u32 p_slots
)
{
    .reg .pred %p<2>;
    .reg .u16 %rs<4>;
    .reg .f16 %h<4>;
    .reg .u32 %r<18>;
    .reg .u64 %rd<14>;
    .reg .f32 %f<18>;
    .reg .f32 %x<4>;

    ld.param.u64 %rd0, [p_in];
    ld.param.u64 %rd1, [p_out1];
    ld.param.u64 %rd2, [p_out2];
    ld.param.u64 %rd11, [p_suh1];
    ld.param.u64 %rd12, [p_suh2];
    ld.param.u32 %r0, [p_chunks_per_row];
    ld.param.u32 %r15, [p_slots];

    mov.u32 %r2, %ctaid.x;
    mov.u32 %r3, %tid.x;
    div.u32 %r4, %r2, %r0;        // dst_row = ai
    rem.u32 %r5, %r2, %r0;        // chunk
    shl.b32 %r16, %r4, 2;
    shr.u32 %r17, %r15, %r16;
    and.b32 %r17, %r17, 15;       // src_m = (p_slots >> (ai*4)) & 0xF

    shl.b32 %r6, %r5, 7;
    shl.b32 %r7, %r3, 2;
    add.u32 %r8, %r6, %r7;        // col_base

    mul.lo.u32 %r9, %r17, %r0; shl.b32 %r9, %r9, 7; add.u32 %r9, %r9, %r8;
    cvt.u64.u32 %rd3, %r9; shl.b64 %rd3, %rd3, 2;
    add.u64 %rd4, %rd0, %rd3;     // src_ptr

    mul.lo.u32 %r1, %r4, %r0; shl.b32 %r1, %r1, 7; add.u32 %r1, %r1, %r8;
    cvt.u64.u32 %rd8, %r1; shl.b64 %rd8, %rd8, 2;
    add.u64 %rd5, %rd1, %rd8;     // out1_ptr
    add.u64 %rd9, %rd2, %rd8;     // out2_ptr

    cvt.u64.u32 %rd6, %r8; shl.b64 %rd6, %rd6, 1;
    add.u64 %rd7, %rd11, %rd6;    // suh1_ptr
    add.u64 %rd10, %rd12, %rd6;   // suh2_ptr

    ld.global.nc.v4.f32 {%x0, %x1, %x2, %x3}, [%rd4];

    // --- Pass 1: H_128(x * suh1) / sqrt(128) -> out1 ---
    ld.global.nc.v2.u32 {%r10, %r11}, [%rd7];
    cvt.u16.u32 %rs0, %r10; shr.u32 %r12, %r10, 16; cvt.u16.u32 %rs1, %r12;
    cvt.u16.u32 %rs2, %r11; shr.u32 %r13, %r11, 16; cvt.u16.u32 %rs3, %r13;
    mov.b16 %h0, %rs0; cvt.f32.f16 %f4, %h0;
    mov.b16 %h1, %rs1; cvt.f32.f16 %f5, %h1;
    mov.b16 %h2, %rs2; cvt.f32.f16 %f6, %h2;
    mov.b16 %h3, %rs3; cvt.f32.f16 %f7, %h3;
    mul.f32 %f0, %x0, %f4; mul.f32 %f1, %x1, %f5;
    mul.f32 %f2, %x2, %f6; mul.f32 %f3, %x3, %f7;

    add.f32 %f8, %f0, %f1; sub.f32 %f9, %f0, %f1;
    add.f32 %f10, %f2, %f3; sub.f32 %f11, %f2, %f3;
    add.f32 %f0, %f8, %f10; add.f32 %f1, %f9, %f11;
    sub.f32 %f2, %f8, %f10; sub.f32 %f3, %f9, %f11;

    shfl.sync.bfly.b32 %f12, %f0, 1, 0x1f, 0xffffffff; shfl.sync.bfly.b32 %f13, %f1, 1, 0x1f, 0xffffffff;
    shfl.sync.bfly.b32 %f14, %f2, 1, 0x1f, 0xffffffff; shfl.sync.bfly.b32 %f15, %f3, 1, 0x1f, 0xffffffff;
    and.b32 %r14, %r3, 1; setp.ne.u32 %p1, %r14, 0;
    @%p1 neg.f32 %f0, %f0; @%p1 neg.f32 %f1, %f1; @%p1 neg.f32 %f2, %f2; @%p1 neg.f32 %f3, %f3;
    add.f32 %f0, %f0, %f12; add.f32 %f1, %f1, %f13; add.f32 %f2, %f2, %f14; add.f32 %f3, %f3, %f15;

    shfl.sync.bfly.b32 %f12, %f0, 2, 0x1f, 0xffffffff; shfl.sync.bfly.b32 %f13, %f1, 2, 0x1f, 0xffffffff;
    shfl.sync.bfly.b32 %f14, %f2, 2, 0x1f, 0xffffffff; shfl.sync.bfly.b32 %f15, %f3, 2, 0x1f, 0xffffffff;
    and.b32 %r14, %r3, 2; setp.ne.u32 %p1, %r14, 0;
    @%p1 neg.f32 %f0, %f0; @%p1 neg.f32 %f1, %f1; @%p1 neg.f32 %f2, %f2; @%p1 neg.f32 %f3, %f3;
    add.f32 %f0, %f0, %f12; add.f32 %f1, %f1, %f13; add.f32 %f2, %f2, %f14; add.f32 %f3, %f3, %f15;

    shfl.sync.bfly.b32 %f12, %f0, 4, 0x1f, 0xffffffff; shfl.sync.bfly.b32 %f13, %f1, 4, 0x1f, 0xffffffff;
    shfl.sync.bfly.b32 %f14, %f2, 4, 0x1f, 0xffffffff; shfl.sync.bfly.b32 %f15, %f3, 4, 0x1f, 0xffffffff;
    and.b32 %r14, %r3, 4; setp.ne.u32 %p1, %r14, 0;
    @%p1 neg.f32 %f0, %f0; @%p1 neg.f32 %f1, %f1; @%p1 neg.f32 %f2, %f2; @%p1 neg.f32 %f3, %f3;
    add.f32 %f0, %f0, %f12; add.f32 %f1, %f1, %f13; add.f32 %f2, %f2, %f14; add.f32 %f3, %f3, %f15;

    shfl.sync.bfly.b32 %f12, %f0, 8, 0x1f, 0xffffffff; shfl.sync.bfly.b32 %f13, %f1, 8, 0x1f, 0xffffffff;
    shfl.sync.bfly.b32 %f14, %f2, 8, 0x1f, 0xffffffff; shfl.sync.bfly.b32 %f15, %f3, 8, 0x1f, 0xffffffff;
    and.b32 %r14, %r3, 8; setp.ne.u32 %p1, %r14, 0;
    @%p1 neg.f32 %f0, %f0; @%p1 neg.f32 %f1, %f1; @%p1 neg.f32 %f2, %f2; @%p1 neg.f32 %f3, %f3;
    add.f32 %f0, %f0, %f12; add.f32 %f1, %f1, %f13; add.f32 %f2, %f2, %f14; add.f32 %f3, %f3, %f15;

    shfl.sync.bfly.b32 %f12, %f0, 16, 0x1f, 0xffffffff; shfl.sync.bfly.b32 %f13, %f1, 16, 0x1f, 0xffffffff;
    shfl.sync.bfly.b32 %f14, %f2, 16, 0x1f, 0xffffffff; shfl.sync.bfly.b32 %f15, %f3, 16, 0x1f, 0xffffffff;
    and.b32 %r14, %r3, 16; setp.ne.u32 %p1, %r14, 0;
    @%p1 neg.f32 %f0, %f0; @%p1 neg.f32 %f1, %f1; @%p1 neg.f32 %f2, %f2; @%p1 neg.f32 %f3, %f3;
    add.f32 %f0, %f0, %f12; add.f32 %f1, %f1, %f13; add.f32 %f2, %f2, %f14; add.f32 %f3, %f3, %f15;

    mul.f32 %f0, %f0, 0f3DB504F3; mul.f32 %f1, %f1, 0f3DB504F3;
    mul.f32 %f2, %f2, 0f3DB504F3; mul.f32 %f3, %f3, 0f3DB504F3;
    st.global.v4.f32 [%rd5], {%f0, %f1, %f2, %f3};

    // --- Pass 2: H_128(x * suh2) / sqrt(128) -> out2 ---
    ld.global.nc.v2.u32 {%r10, %r11}, [%rd10];
    cvt.u16.u32 %rs0, %r10; shr.u32 %r12, %r10, 16; cvt.u16.u32 %rs1, %r12;
    cvt.u16.u32 %rs2, %r11; shr.u32 %r13, %r11, 16; cvt.u16.u32 %rs3, %r13;
    mov.b16 %h0, %rs0; cvt.f32.f16 %f4, %h0;
    mov.b16 %h1, %rs1; cvt.f32.f16 %f5, %h1;
    mov.b16 %h2, %rs2; cvt.f32.f16 %f6, %h2;
    mov.b16 %h3, %rs3; cvt.f32.f16 %f7, %h3;
    mul.f32 %f0, %x0, %f4; mul.f32 %f1, %x1, %f5;
    mul.f32 %f2, %x2, %f6; mul.f32 %f3, %x3, %f7;

    add.f32 %f8, %f0, %f1; sub.f32 %f9, %f0, %f1;
    add.f32 %f10, %f2, %f3; sub.f32 %f11, %f2, %f3;
    add.f32 %f0, %f8, %f10; add.f32 %f1, %f9, %f11;
    sub.f32 %f2, %f8, %f10; sub.f32 %f3, %f9, %f11;

    shfl.sync.bfly.b32 %f12, %f0, 1, 0x1f, 0xffffffff; shfl.sync.bfly.b32 %f13, %f1, 1, 0x1f, 0xffffffff;
    shfl.sync.bfly.b32 %f14, %f2, 1, 0x1f, 0xffffffff; shfl.sync.bfly.b32 %f15, %f3, 1, 0x1f, 0xffffffff;
    and.b32 %r14, %r3, 1; setp.ne.u32 %p1, %r14, 0;
    @%p1 neg.f32 %f0, %f0; @%p1 neg.f32 %f1, %f1; @%p1 neg.f32 %f2, %f2; @%p1 neg.f32 %f3, %f3;
    add.f32 %f0, %f0, %f12; add.f32 %f1, %f1, %f13; add.f32 %f2, %f2, %f14; add.f32 %f3, %f3, %f15;

    shfl.sync.bfly.b32 %f12, %f0, 2, 0x1f, 0xffffffff; shfl.sync.bfly.b32 %f13, %f1, 2, 0x1f, 0xffffffff;
    shfl.sync.bfly.b32 %f14, %f2, 2, 0x1f, 0xffffffff; shfl.sync.bfly.b32 %f15, %f3, 2, 0x1f, 0xffffffff;
    and.b32 %r14, %r3, 2; setp.ne.u32 %p1, %r14, 0;
    @%p1 neg.f32 %f0, %f0; @%p1 neg.f32 %f1, %f1; @%p1 neg.f32 %f2, %f2; @%p1 neg.f32 %f3, %f3;
    add.f32 %f0, %f0, %f12; add.f32 %f1, %f1, %f13; add.f32 %f2, %f2, %f14; add.f32 %f3, %f3, %f15;

    shfl.sync.bfly.b32 %f12, %f0, 4, 0x1f, 0xffffffff; shfl.sync.bfly.b32 %f13, %f1, 4, 0x1f, 0xffffffff;
    shfl.sync.bfly.b32 %f14, %f2, 4, 0x1f, 0xffffffff; shfl.sync.bfly.b32 %f15, %f3, 4, 0x1f, 0xffffffff;
    and.b32 %r14, %r3, 4; setp.ne.u32 %p1, %r14, 0;
    @%p1 neg.f32 %f0, %f0; @%p1 neg.f32 %f1, %f1; @%p1 neg.f32 %f2, %f2; @%p1 neg.f32 %f3, %f3;
    add.f32 %f0, %f0, %f12; add.f32 %f1, %f1, %f13; add.f32 %f2, %f2, %f14; add.f32 %f3, %f3, %f15;

    shfl.sync.bfly.b32 %f12, %f0, 8, 0x1f, 0xffffffff; shfl.sync.bfly.b32 %f13, %f1, 8, 0x1f, 0xffffffff;
    shfl.sync.bfly.b32 %f14, %f2, 8, 0x1f, 0xffffffff; shfl.sync.bfly.b32 %f15, %f3, 8, 0x1f, 0xffffffff;
    and.b32 %r14, %r3, 8; setp.ne.u32 %p1, %r14, 0;
    @%p1 neg.f32 %f0, %f0; @%p1 neg.f32 %f1, %f1; @%p1 neg.f32 %f2, %f2; @%p1 neg.f32 %f3, %f3;
    add.f32 %f0, %f0, %f12; add.f32 %f1, %f1, %f13; add.f32 %f2, %f2, %f14; add.f32 %f3, %f3, %f15;

    shfl.sync.bfly.b32 %f12, %f0, 16, 0x1f, 0xffffffff; shfl.sync.bfly.b32 %f13, %f1, 16, 0x1f, 0xffffffff;
    shfl.sync.bfly.b32 %f14, %f2, 16, 0x1f, 0xffffffff; shfl.sync.bfly.b32 %f15, %f3, 16, 0x1f, 0xffffffff;
    and.b32 %r14, %r3, 16; setp.ne.u32 %p1, %r14, 0;
    @%p1 neg.f32 %f0, %f0; @%p1 neg.f32 %f1, %f1; @%p1 neg.f32 %f2, %f2; @%p1 neg.f32 %f3, %f3;
    add.f32 %f0, %f0, %f12; add.f32 %f1, %f1, %f13; add.f32 %f2, %f2, %f14; add.f32 %f3, %f3, %f15;

    mul.f32 %f0, %f0, 0f3DB504F3; mul.f32 %f1, %f1, 0f3DB504F3;
    mul.f32 %f2, %f2, 0f3DB504F3; mul.f32 %f3, %f3, 0f3DB504F3;
    st.global.v4.f32 [%rd9], {%f0, %f1, %f2, %f3};
    ret;
}

// ============================================================================
// 26. exl3_mul1_dual_gemm_tc_int_f32: Dual Tensor Core `mma.sync.m16n8k16` GEMM!
//     Launches BOTH (w1, w3) OR (wq_a, wkv) in ONE single grid `(max(n0,n1), 2, 1)`!
//     Supports mixed EXL3 bit-widths (K0 != K1) AND mixed out_dims (n0 != n1)!
// ============================================================================
.visible .entry exl3_mul1_dual_gemm_tc_int_f32(
    .param .u64 p_tr0,
    .param .u64 p_tr1,
    .param .u64 p_x0,
    .param .u64 p_x1,
    .param .u64 p_y0,
    .param .u64 p_y1,
    .param .u32 p_k_blocks,
    .param .u32 p_n0,
    .param .u32 p_n1,
    .param .u32 p_packed0,
    .param .u32 p_packed1,
    .param .u32 p_batch_m
)
{
    .shared .align 16 .u32 s_tile[512];
    .shared .align 16 .f32 s_red[1024];
    .reg .pred %p<6>;
    .reg .u32 %r<46>;
    .reg .u32 %pf<4>;
    .reg .b32 %ma<4>;
    .reg .b32 %mb<2>;
    .reg .b32 %hc<2>;
    .reg .b32 %tp<2>;
    .reg .u64 %rd<26>;
    .reg .f32 %f<16>;
    .reg .f32 %d<4>;

    mov.u32 %r41, %ctaid.y;
    setp.eq.u32 %p0, %r41, 0;
    ld.param.u64 %rd22, [p_tr0]; ld.param.u64 %rd23, [p_tr1]; selp.u64 %rd0, %rd22, %rd23, %p0;
    ld.param.u64 %rd22, [p_x0];  ld.param.u64 %rd23, [p_x1];  selp.u64 %rd1, %rd22, %rd23, %p0;
    ld.param.u64 %rd22, [p_y0];  ld.param.u64 %rd23, [p_y1];  selp.u64 %rd2, %rd22, %rd23, %p0;
    ld.param.u32 %r0, [p_k_blocks];
    ld.param.u32 %r42, [p_n0];      ld.param.u32 %r43, [p_n1];      selp.u32 %r1, %r42, %r43, %p0;
    ld.param.u32 %r42, [p_packed0]; ld.param.u32 %r43, [p_packed1]; selp.u32 %r2, %r42, %r43, %p0;
    ld.param.u32 %r40, [p_batch_m];

    mov.u32 %r3, %ctaid.x;        // nb
    setp.ge.u32 %p0, %r3, %r1;
    @%p0 bra L_DTC_EX;

    mov.u32 %r4, %tid.x;          // 0..255
    shr.u32 %r5, %r4, 5;          // warp_id 0..7
    and.b32 %r6, %r4, 31;         // lane 0..31

    shr.u32 %r7, %r2, 1;          // words = 8 * K
    shr.u32 %r36, %r7, 2;         // words_v4 = 2 * K
    shr.u32 %r8, %r2, 4;          // bits K in 1..=6

    mov.u64 %rd3, s_tile;
    shl.b32 %r10, %r5, 8;
    cvt.u64.u32 %rd4, %r10;
    add.u64 %rd3, %rd3, %rd4;

    shl.b32 %r19, %r6, 3;
    add.u32 %r19, %r19, 257;
    mul.lo.u32 %r20, %r19, %r8;
    sub.u32 %r20, %r20, 16;
    and.b32 %r21, %r20, 31;
    shr.u32 %r22, %r20, 5;
    setp.ge.u32 %p1, %r22, %r7;
    sub.u32 %r23, %r22, %r7;
    selp.u32 %r22, %r23, %r22, %p1;
    add.u32 %r23, %r22, 1;
    setp.ge.u32 %p1, %r23, %r7;
    selp.u32 %r23, 0, %r23, %p1;
    add.u32 %r24, %r23, 1;
    setp.ge.u32 %p1, %r24, %r7;
    selp.u32 %r24, 0, %r24, %p1;

    cvt.u64.u32 %rd10, %r22; shl.b64 %rd10, %rd10, 2; add.u64 %rd10, %rd3, %rd10;
    cvt.u64.u32 %rd11, %r23; shl.b64 %rd11, %rd11, 2; add.u64 %rd11, %rd3, %rd11;
    cvt.u64.u32 %rd12, %r24; shl.b64 %rd12, %rd12, 2; add.u64 %rd12, %rd3, %rd12;

    mov.b32 %hc0, 0x1eee1eee;
    mov.b32 %hc1, 0xc931c931;

    setp.lt.u32 %p1, %r6, %r36;
    cvt.u64.u32 %rd15, %r6;
    shl.b64 %rd15, %rd15, 4;
    add.u64 %rd8, %rd3, %rd15;

    mad.lo.u32 %r14, %r5, %r1, %r3;
    mul.wide.u32 %rd5, %r14, %r2;
    shl.b64 %rd5, %rd5, 1;
    add.u64 %rd5, %rd0, %rd5;
    add.u64 %rd5, %rd5, %rd15;

    mul.wide.u32 %rd19, %r1, %r2;
    shl.b64 %rd19, %rd19, 4;

    cvt.u64.u32 %rd16, %r0; shl.b64 %rd16, %rd16, 6;
    cvt.u64.u32 %rd17, %r1; shl.b64 %rd17, %rd17, 6;

    shr.u32 %r18, %r6, 2;
    setp.lt.u32 %p5, %r18, %r40;
    and.b32 %r11, %r6, 3;
    shl.b32 %r11, %r11, 1;
    shl.b32 %r17, %r5, 4;
    add.u32 %r17, %r17, %r11;
    cvt.u64.u32 %rd9, %r17;
    shl.b64 %rd9, %rd9, 2;
    cvt.u64.u32 %rd13, %r18;
    mul.lo.u64 %rd13, %rd13, %rd16;
    add.u64 %rd9, %rd9, %rd13;
    add.u64 %rd9, %rd1, %rd9;

    mov.f32 %d0, 0.0; mov.f32 %d1, 0.0; mov.f32 %d2, 0.0; mov.f32 %d3, 0.0;

    mov.u32 %r13, %r5;
    setp.lt.u32 %p0, %r13, %r0;
    @!%p0 bra L_DTC_DONE;

    @%p1 ld.global.nc.v4.u32 {%pf0, %pf1, %pf2, %pf3}, [%rd5];

L_DTC_LOOP:
    bar.warp.sync 0xffffffff;
    @%p1 st.shared.v4.u32 [%rd8], {%pf0, %pf1, %pf2, %pf3};
    bar.warp.sync 0xffffffff;

    add.u32 %r13, %r13, 8;
    setp.lt.u32 %p0, %r13, %r0;
    @!%p0 bra L_DTC_COMP;
    add.u64 %rd5, %rd5, %rd19;
    @%p1 ld.global.nc.v4.u32 {%pf0, %pf1, %pf2, %pf3}, [%rd5];

L_DTC_COMP:
    mov.b32 %mb0, 0;
    mov.b32 %mb1, 0;
    @%p5 ld.global.nc.v2.f32 {%f0, %f1}, [%rd9];
    @%p5 ld.global.nc.v2.f32 {%f2, %f3}, [%rd9 + 32];

    ld.shared.u32 %r25, [%rd10];
    ld.shared.u32 %r26, [%rd11];
    ld.shared.u32 %r27, [%rd12];
    shf.l.clamp.b32 %r28, %r26, %r25, %r21;
    shf.l.clamp.b32 %r29, %r27, %r26, %r21;

    shr.u32 %r30, %r28, 16; mul.lo.u32 %r31, %r30, 0x83DCD12D; dp4a.u32.u32 %r32, %r31, 0x01010101, 0x6400;
    shf.l.clamp.b32 %r28, %r29, %r28, %r8; shl.b32 %r29, %r29, %r8;
    shr.u32 %r30, %r28, 16; mul.lo.u32 %r31, %r30, 0x83DCD12D; dp4a.u32.u32 %r33, %r31, 0x01010101, 0x6400;
    prmt.b32 %tp0, %r32, %r33, 0x5410;
    fma.rn.f16x2 %ma0, %tp0, %hc0, %hc1;

    shf.l.clamp.b32 %r28, %r29, %r28, %r8; shl.b32 %r29, %r29, %r8;
    shr.u32 %r30, %r28, 16; mul.lo.u32 %r31, %r30, 0x83DCD12D; dp4a.u32.u32 %r32, %r31, 0x01010101, 0x6400;
    shf.l.clamp.b32 %r28, %r29, %r28, %r8; shl.b32 %r29, %r29, %r8;
    shr.u32 %r30, %r28, 16; mul.lo.u32 %r31, %r30, 0x83DCD12D; dp4a.u32.u32 %r33, %r31, 0x01010101, 0x6400;
    prmt.b32 %tp1, %r32, %r33, 0x5410;
    fma.rn.f16x2 %ma2, %tp1, %hc0, %hc1;

    shf.l.clamp.b32 %r28, %r29, %r28, %r8; shl.b32 %r29, %r29, %r8;
    shr.u32 %r30, %r28, 16; mul.lo.u32 %r31, %r30, 0x83DCD12D; dp4a.u32.u32 %r32, %r31, 0x01010101, 0x6400;
    shf.l.clamp.b32 %r28, %r29, %r28, %r8; shl.b32 %r29, %r29, %r8;
    shr.u32 %r30, %r28, 16; mul.lo.u32 %r31, %r30, 0x83DCD12D; dp4a.u32.u32 %r33, %r31, 0x01010101, 0x6400;
    prmt.b32 %tp0, %r32, %r33, 0x5410;
    fma.rn.f16x2 %ma1, %tp0, %hc0, %hc1;

    shf.l.clamp.b32 %r28, %r29, %r28, %r8; shl.b32 %r29, %r29, %r8;
    shr.u32 %r30, %r28, 16; mul.lo.u32 %r31, %r30, 0x83DCD12D; dp4a.u32.u32 %r32, %r31, 0x01010101, 0x6400;
    shf.l.clamp.b32 %r28, %r29, %r28, %r8;
    shr.u32 %r30, %r28, 16; mul.lo.u32 %r31, %r30, 0x83DCD12D; dp4a.u32.u32 %r33, %r31, 0x01010101, 0x6400;
    prmt.b32 %tp1, %r32, %r33, 0x5410;
    fma.rn.f16x2 %ma3, %tp1, %hc0, %hc1;

    @%p5 cvt.rn.f16x2.f32 %mb0, %f1, %f0;
    @%p5 cvt.rn.f16x2.f32 %mb1, %f3, %f2;

    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32
        {%d0, %d1, %d2, %d3},
        {%ma0, %ma1, %ma2, %ma3},
        {%mb0, %mb1},
        {%d0, %d1, %d2, %d3};

    add.u64 %rd9, %rd9, 512;
    @%p0 bra L_DTC_LOOP;

L_DTC_DONE:
    shl.b32 %r39, %r5, 7;
    shl.b32 %r35, %r11, 4;
    add.u32 %r39, %r39, %r35;
    add.u32 %r39, %r39, %r18;
    mov.u64 %rd14, s_red;
    cvt.u64.u32 %rd18, %r39; shl.b64 %rd18, %rd18, 2;
    add.u64 %rd14, %rd14, %rd18;

    st.shared.f32 [%rd14 +  0], %d0;
    st.shared.f32 [%rd14 + 32], %d2;
    st.shared.f32 [%rd14 + 64], %d1;
    st.shared.f32 [%rd14 + 96], %d3;

    bar.sync 0;
    setp.ge.u32 %p1, %r4, 128;
    @%p1 bra L_DTC_EX;
    shr.u32 %r35, %r4, 4;
    and.b32 %r38, %r4, 15;
    setp.ge.u32 %p1, %r35, %r40;
    @%p1 bra L_DTC_EX;

    shl.b32 %r39, %r35, 4;
    add.u32 %r39, %r39, %r38;
    mov.u64 %rd14, s_red;
    cvt.u64.u32 %rd18, %r39; shl.b64 %rd18, %rd18, 2;
    add.u64 %rd14, %rd14, %rd18;
    ld.shared.f32 %f10, [%rd14 +    0];
    ld.shared.f32 %f11, [%rd14 +  512];
    ld.shared.f32 %f12, [%rd14 + 1024];
    ld.shared.f32 %f13, [%rd14 + 1536];
    add.f32 %f10, %f10, %f11;
    add.f32 %f12, %f12, %f13;
    add.f32 %f10, %f10, %f12;
    ld.shared.f32 %f11, [%rd14 + 2048];
    ld.shared.f32 %f12, [%rd14 + 2560];
    ld.shared.f32 %f13, [%rd14 + 3072];
    ld.shared.f32 %f14, [%rd14 + 3584];
    add.f32 %f11, %f11, %f12;
    add.f32 %f13, %f13, %f14;
    add.f32 %f11, %f11, %f13;
    add.f32 %f10, %f10, %f11;

    cvt.u64.u32 %rd20, %r35;
    mul.lo.u64 %rd20, %rd20, %rd17;
    shl.b32 %r39, %r3, 4;
    add.u32 %r39, %r39, %r38;
    cvt.u64.u32 %rd21, %r39; shl.b64 %rd21, %rd21, 2;
    add.u64 %rd20, %rd20, %rd21;
    add.u64 %rd20, %rd2, %rd20;
    st.global.f32 [%rd20], %f10;

L_DTC_EX:
    ret;
}

// ============================================================================
// 27. dsv41_had128_post_swiglu_had128_pre_f32: TRIPLE-FUSED MoE Middle Kernel!
//     Fuses `H_128(gate_rot)*svh1` + `H_128(up_rot)*svh3` + `ClampedSwiGLU` + `suh2` + `H_128`!
//     Eliminates BOTH w1/w3 post-Hadamard launches AND BOTH [M, 2304] VRAM round-trips!
//     grid_x = batch_m * (inter / 128), block_x = 32.
// ============================================================================
.visible .entry dsv41_had128_post_swiglu_had128_pre_f32(
    .param .u64 p_gate_rot,
    .param .u64 p_up_rot,
    .param .u64 p_out_rot,
    .param .u64 p_svh1_f16,
    .param .u64 p_svh3_f16,
    .param .u64 p_suh2_f16,
    .param .u32 p_chunks_per_row,
    .param .f32 p_limit
)
{
    .reg .pred %p<2>;
    .reg .u16 %rs<4>;
    .reg .f16 %h<4>;
    .reg .u32 %r<16>;
    .reg .u64 %rd<16>;
    .reg .f32 %f<18>;
    .reg .f32 %g<4>;
    .reg .f32 %u<4>;
    .reg .f32 %lim, %nlim, %t0, %t1;

    ld.param.u64 %rd0, [p_gate_rot];
    ld.param.u64 %rd1, [p_up_rot];
    ld.param.u64 %rd2, [p_out_rot];
    ld.param.u64 %rd11, [p_svh1_f16];
    ld.param.u64 %rd12, [p_svh3_f16];
    ld.param.u64 %rd13, [p_suh2_f16];
    ld.param.u32 %r0, [p_chunks_per_row];
    ld.param.f32 %lim, [p_limit];
    neg.f32 %nlim, %lim;

    mov.u32 %r2, %ctaid.x;
    mov.u32 %r3, %tid.x;
    div.u32 %r4, %r2, %r0;
    rem.u32 %r5, %r2, %r0;

    shl.b32 %r6, %r5, 7;
    shl.b32 %r7, %r3, 2;
    add.u32 %r8, %r6, %r7;

    mul.lo.u32 %r9, %r4, %r0; shl.b32 %r9, %r9, 7; add.u32 %r9, %r9, %r8;
    cvt.u64.u32 %rd3, %r9; shl.b64 %rd3, %rd3, 2;
    add.u64 %rd4, %rd0, %rd3;     // gate_rot
    add.u64 %rd5, %rd1, %rd3;     // up_rot
    add.u64 %rd6, %rd2, %rd3;     // out_rot

    cvt.u64.u32 %rd7, %r8; shl.b64 %rd7, %rd7, 1;
    add.u64 %rd8,  %rd11, %rd7;   // svh1
    add.u64 %rd9,  %rd12, %rd7;   // svh3
    add.u64 %rd10, %rd13, %rd7;   // suh2

    // --- 1. Post-Hadamard(gate_rot) * svh1 -> %g0..%g3 ---
    ld.global.nc.v4.f32 {%f0, %f1, %f2, %f3}, [%rd4];
    ld.global.nc.v2.u32 {%r10, %r11}, [%rd8];
    add.f32 %f8, %f0, %f1; sub.f32 %f9, %f0, %f1;
    add.f32 %f10, %f2, %f3; sub.f32 %f11, %f2, %f3;
    add.f32 %f0, %f8, %f10; add.f32 %f1, %f9, %f11;
    sub.f32 %f2, %f8, %f10; sub.f32 %f3, %f9, %f11;
    shfl.sync.bfly.b32 %f12, %f0, 1, 0x1f, 0xffffffff; shfl.sync.bfly.b32 %f13, %f1, 1, 0x1f, 0xffffffff;
    shfl.sync.bfly.b32 %f14, %f2, 1, 0x1f, 0xffffffff; shfl.sync.bfly.b32 %f15, %f3, 1, 0x1f, 0xffffffff;
    and.b32 %r14, %r3, 1; setp.ne.u32 %p1, %r14, 0;
    @%p1 neg.f32 %f0, %f0; @%p1 neg.f32 %f1, %f1; @%p1 neg.f32 %f2, %f2; @%p1 neg.f32 %f3, %f3;
    add.f32 %f0, %f0, %f12; add.f32 %f1, %f1, %f13; add.f32 %f2, %f2, %f14; add.f32 %f3, %f3, %f15;
    shfl.sync.bfly.b32 %f12, %f0, 2, 0x1f, 0xffffffff; shfl.sync.bfly.b32 %f13, %f1, 2, 0x1f, 0xffffffff;
    shfl.sync.bfly.b32 %f14, %f2, 2, 0x1f, 0xffffffff; shfl.sync.bfly.b32 %f15, %f3, 2, 0x1f, 0xffffffff;
    and.b32 %r14, %r3, 2; setp.ne.u32 %p1, %r14, 0;
    @%p1 neg.f32 %f0, %f0; @%p1 neg.f32 %f1, %f1; @%p1 neg.f32 %f2, %f2; @%p1 neg.f32 %f3, %f3;
    add.f32 %f0, %f0, %f12; add.f32 %f1, %f1, %f13; add.f32 %f2, %f2, %f14; add.f32 %f3, %f3, %f15;
    shfl.sync.bfly.b32 %f12, %f0, 4, 0x1f, 0xffffffff; shfl.sync.bfly.b32 %f13, %f1, 4, 0x1f, 0xffffffff;
    shfl.sync.bfly.b32 %f14, %f2, 4, 0x1f, 0xffffffff; shfl.sync.bfly.b32 %f15, %f3, 4, 0x1f, 0xffffffff;
    and.b32 %r14, %r3, 4; setp.ne.u32 %p1, %r14, 0;
    @%p1 neg.f32 %f0, %f0; @%p1 neg.f32 %f1, %f1; @%p1 neg.f32 %f2, %f2; @%p1 neg.f32 %f3, %f3;
    add.f32 %f0, %f0, %f12; add.f32 %f1, %f1, %f13; add.f32 %f2, %f2, %f14; add.f32 %f3, %f3, %f15;
    shfl.sync.bfly.b32 %f12, %f0, 8, 0x1f, 0xffffffff; shfl.sync.bfly.b32 %f13, %f1, 8, 0x1f, 0xffffffff;
    shfl.sync.bfly.b32 %f14, %f2, 8, 0x1f, 0xffffffff; shfl.sync.bfly.b32 %f15, %f3, 8, 0x1f, 0xffffffff;
    and.b32 %r14, %r3, 8; setp.ne.u32 %p1, %r14, 0;
    @%p1 neg.f32 %f0, %f0; @%p1 neg.f32 %f1, %f1; @%p1 neg.f32 %f2, %f2; @%p1 neg.f32 %f3, %f3;
    add.f32 %f0, %f0, %f12; add.f32 %f1, %f1, %f13; add.f32 %f2, %f2, %f14; add.f32 %f3, %f3, %f15;
    shfl.sync.bfly.b32 %f12, %f0, 16, 0x1f, 0xffffffff; shfl.sync.bfly.b32 %f13, %f1, 16, 0x1f, 0xffffffff;
    shfl.sync.bfly.b32 %f14, %f2, 16, 0x1f, 0xffffffff; shfl.sync.bfly.b32 %f15, %f3, 16, 0x1f, 0xffffffff;
    and.b32 %r14, %r3, 16; setp.ne.u32 %p1, %r14, 0;
    @%p1 neg.f32 %f0, %f0; @%p1 neg.f32 %f1, %f1; @%p1 neg.f32 %f2, %f2; @%p1 neg.f32 %f3, %f3;
    add.f32 %f0, %f0, %f12; add.f32 %f1, %f1, %f13; add.f32 %f2, %f2, %f14; add.f32 %f3, %f3, %f15;
    cvt.u16.u32 %rs0, %r10; shr.u32 %r12, %r10, 16; cvt.u16.u32 %rs1, %r12;
    cvt.u16.u32 %rs2, %r11; shr.u32 %r13, %r11, 16; cvt.u16.u32 %rs3, %r13;
    mov.b16 %h0, %rs0; cvt.f32.f16 %f4, %h0;
    mov.b16 %h1, %rs1; cvt.f32.f16 %f5, %h1;
    mov.b16 %h2, %rs2; cvt.f32.f16 %f6, %h2;
    mov.b16 %h3, %rs3; cvt.f32.f16 %f7, %h3;
    mul.f32 %f0, %f0, 0f3DB504F3; mul.f32 %g0, %f0, %f4;
    mul.f32 %f1, %f1, 0f3DB504F3; mul.f32 %g1, %f1, %f5;
    mul.f32 %f2, %f2, 0f3DB504F3; mul.f32 %g2, %f2, %f6;
    mul.f32 %f3, %f3, 0f3DB504F3; mul.f32 %g3, %f3, %f7;

    // --- 2. Post-Hadamard(up_rot) * svh3 -> %u0..%u3 ---
    ld.global.nc.v4.f32 {%f0, %f1, %f2, %f3}, [%rd5];
    ld.global.nc.v2.u32 {%r10, %r11}, [%rd9];
    add.f32 %f8, %f0, %f1; sub.f32 %f9, %f0, %f1;
    add.f32 %f10, %f2, %f3; sub.f32 %f11, %f2, %f3;
    add.f32 %f0, %f8, %f10; add.f32 %f1, %f9, %f11;
    sub.f32 %f2, %f8, %f10; sub.f32 %f3, %f9, %f11;
    shfl.sync.bfly.b32 %f12, %f0, 1, 0x1f, 0xffffffff; shfl.sync.bfly.b32 %f13, %f1, 1, 0x1f, 0xffffffff;
    shfl.sync.bfly.b32 %f14, %f2, 1, 0x1f, 0xffffffff; shfl.sync.bfly.b32 %f15, %f3, 1, 0x1f, 0xffffffff;
    and.b32 %r14, %r3, 1; setp.ne.u32 %p1, %r14, 0;
    @%p1 neg.f32 %f0, %f0; @%p1 neg.f32 %f1, %f1; @%p1 neg.f32 %f2, %f2; @%p1 neg.f32 %f3, %f3;
    add.f32 %f0, %f0, %f12; add.f32 %f1, %f1, %f13; add.f32 %f2, %f2, %f14; add.f32 %f3, %f3, %f15;
    shfl.sync.bfly.b32 %f12, %f0, 2, 0x1f, 0xffffffff; shfl.sync.bfly.b32 %f13, %f1, 2, 0x1f, 0xffffffff;
    shfl.sync.bfly.b32 %f14, %f2, 2, 0x1f, 0xffffffff; shfl.sync.bfly.b32 %f15, %f3, 2, 0x1f, 0xffffffff;
    and.b32 %r14, %r3, 2; setp.ne.u32 %p1, %r14, 0;
    @%p1 neg.f32 %f0, %f0; @%p1 neg.f32 %f1, %f1; @%p1 neg.f32 %f2, %f2; @%p1 neg.f32 %f3, %f3;
    add.f32 %f0, %f0, %f12; add.f32 %f1, %f1, %f13; add.f32 %f2, %f2, %f14; add.f32 %f3, %f3, %f15;
    shfl.sync.bfly.b32 %f12, %f0, 4, 0x1f, 0xffffffff; shfl.sync.bfly.b32 %f13, %f1, 4, 0x1f, 0xffffffff;
    shfl.sync.bfly.b32 %f14, %f2, 4, 0x1f, 0xffffffff; shfl.sync.bfly.b32 %f15, %f3, 4, 0x1f, 0xffffffff;
    and.b32 %r14, %r3, 4; setp.ne.u32 %p1, %r14, 0;
    @%p1 neg.f32 %f0, %f0; @%p1 neg.f32 %f1, %f1; @%p1 neg.f32 %f2, %f2; @%p1 neg.f32 %f3, %f3;
    add.f32 %f0, %f0, %f12; add.f32 %f1, %f1, %f13; add.f32 %f2, %f2, %f14; add.f32 %f3, %f3, %f15;
    shfl.sync.bfly.b32 %f12, %f0, 8, 0x1f, 0xffffffff; shfl.sync.bfly.b32 %f13, %f1, 8, 0x1f, 0xffffffff;
    shfl.sync.bfly.b32 %f14, %f2, 8, 0x1f, 0xffffffff; shfl.sync.bfly.b32 %f15, %f3, 8, 0x1f, 0xffffffff;
    and.b32 %r14, %r3, 8; setp.ne.u32 %p1, %r14, 0;
    @%p1 neg.f32 %f0, %f0; @%p1 neg.f32 %f1, %f1; @%p1 neg.f32 %f2, %f2; @%p1 neg.f32 %f3, %f3;
    add.f32 %f0, %f0, %f12; add.f32 %f1, %f1, %f13; add.f32 %f2, %f2, %f14; add.f32 %f3, %f3, %f15;
    shfl.sync.bfly.b32 %f12, %f0, 16, 0x1f, 0xffffffff; shfl.sync.bfly.b32 %f13, %f1, 16, 0x1f, 0xffffffff;
    shfl.sync.bfly.b32 %f14, %f2, 16, 0x1f, 0xffffffff; shfl.sync.bfly.b32 %f15, %f3, 16, 0x1f, 0xffffffff;
    and.b32 %r14, %r3, 16; setp.ne.u32 %p1, %r14, 0;
    @%p1 neg.f32 %f0, %f0; @%p1 neg.f32 %f1, %f1; @%p1 neg.f32 %f2, %f2; @%p1 neg.f32 %f3, %f3;
    add.f32 %f0, %f0, %f12; add.f32 %f1, %f1, %f13; add.f32 %f2, %f2, %f14; add.f32 %f3, %f3, %f15;
    cvt.u16.u32 %rs0, %r10; shr.u32 %r12, %r10, 16; cvt.u16.u32 %rs1, %r12;
    cvt.u16.u32 %rs2, %r11; shr.u32 %r13, %r11, 16; cvt.u16.u32 %rs3, %r13;
    mov.b16 %h0, %rs0; cvt.f32.f16 %f4, %h0;
    mov.b16 %h1, %rs1; cvt.f32.f16 %f5, %h1;
    mov.b16 %h2, %rs2; cvt.f32.f16 %f6, %h2;
    mov.b16 %h3, %rs3; cvt.f32.f16 %f7, %h3;
    mul.f32 %f0, %f0, 0f3DB504F3; mul.f32 %u0, %f0, %f4;
    mul.f32 %f1, %f1, 0f3DB504F3; mul.f32 %u1, %f1, %f5;
    mul.f32 %f2, %f2, 0f3DB504F3; mul.f32 %u2, %f2, %f6;
    mul.f32 %f3, %f3, 0f3DB504F3; mul.f32 %u3, %f3, %f7;

    // --- 3. Clamped SwiGLU(%g, %u) * w2.suh -> Pre-Hadamard -> out_rot ---
    ld.global.nc.v2.u32 {%r10, %r11}, [%rd10];
    cvt.u16.u32 %rs0, %r10; shr.u32 %r12, %r10, 16; cvt.u16.u32 %rs1, %r12;
    cvt.u16.u32 %rs2, %r11; shr.u32 %r13, %r11, 16; cvt.u16.u32 %rs3, %r13;
    mov.b16 %h0, %rs0; cvt.f32.f16 %f4, %h0;
    mov.b16 %h1, %rs1; cvt.f32.f16 %f5, %h1;
    mov.b16 %h2, %rs2; cvt.f32.f16 %f6, %h2;
    mov.b16 %h3, %rs3; cvt.f32.f16 %f7, %h3;

    min.f32 %g0, %g0, %lim; min.f32 %u0, %u0, %lim; max.f32 %u0, %u0, %nlim;
    mul.f32 %t0, %g0, 0fBFB8AA3B; ex2.approx.f32 %t1, %t0; add.f32 %t1, %t1, 1.0; rcp.approx.f32 %t1, %t1;
    mul.f32 %f0, %g0, %t1; mul.f32 %f0, %f0, %u0; mul.f32 %f0, %f0, %f4;

    min.f32 %g1, %g1, %lim; min.f32 %u1, %u1, %lim; max.f32 %u1, %u1, %nlim;
    mul.f32 %t0, %g1, 0fBFB8AA3B; ex2.approx.f32 %t1, %t0; add.f32 %t1, %t1, 1.0; rcp.approx.f32 %t1, %t1;
    mul.f32 %f1, %g1, %t1; mul.f32 %f1, %f1, %u1; mul.f32 %f1, %f1, %f5;

    min.f32 %g2, %g2, %lim; min.f32 %u2, %u2, %lim; max.f32 %u2, %u2, %nlim;
    mul.f32 %t0, %g2, 0fBFB8AA3B; ex2.approx.f32 %t1, %t0; add.f32 %t1, %t1, 1.0; rcp.approx.f32 %t1, %t1;
    mul.f32 %f2, %g2, %t1; mul.f32 %f2, %f2, %u2; mul.f32 %f2, %f2, %f6;

    min.f32 %g3, %g3, %lim; min.f32 %u3, %u3, %lim; max.f32 %u3, %u3, %nlim;
    mul.f32 %t0, %g3, 0fBFB8AA3B; ex2.approx.f32 %t1, %t0; add.f32 %t1, %t1, 1.0; rcp.approx.f32 %t1, %t1;
    mul.f32 %f3, %g3, %t1; mul.f32 %f3, %f3, %u3; mul.f32 %f3, %f3, %f7;

    add.f32 %f8, %f0, %f1; sub.f32 %f9, %f0, %f1;
    add.f32 %f10, %f2, %f3; sub.f32 %f11, %f2, %f3;
    add.f32 %f0, %f8, %f10; add.f32 %f1, %f9, %f11;
    sub.f32 %f2, %f8, %f10; sub.f32 %f3, %f9, %f11;
    shfl.sync.bfly.b32 %f12, %f0, 1, 0x1f, 0xffffffff; shfl.sync.bfly.b32 %f13, %f1, 1, 0x1f, 0xffffffff;
    shfl.sync.bfly.b32 %f14, %f2, 1, 0x1f, 0xffffffff; shfl.sync.bfly.b32 %f15, %f3, 1, 0x1f, 0xffffffff;
    and.b32 %r14, %r3, 1; setp.ne.u32 %p1, %r14, 0;
    @%p1 neg.f32 %f0, %f0; @%p1 neg.f32 %f1, %f1; @%p1 neg.f32 %f2, %f2; @%p1 neg.f32 %f3, %f3;
    add.f32 %f0, %f0, %f12; add.f32 %f1, %f1, %f13; add.f32 %f2, %f2, %f14; add.f32 %f3, %f3, %f15;
    shfl.sync.bfly.b32 %f12, %f0, 2, 0x1f, 0xffffffff; shfl.sync.bfly.b32 %f13, %f1, 2, 0x1f, 0xffffffff;
    shfl.sync.bfly.b32 %f14, %f2, 2, 0x1f, 0xffffffff; shfl.sync.bfly.b32 %f15, %f3, 2, 0x1f, 0xffffffff;
    and.b32 %r14, %r3, 2; setp.ne.u32 %p1, %r14, 0;
    @%p1 neg.f32 %f0, %f0; @%p1 neg.f32 %f1, %f1; @%p1 neg.f32 %f2, %f2; @%p1 neg.f32 %f3, %f3;
    add.f32 %f0, %f0, %f12; add.f32 %f1, %f1, %f13; add.f32 %f2, %f2, %f14; add.f32 %f3, %f3, %f15;
    shfl.sync.bfly.b32 %f12, %f0, 4, 0x1f, 0xffffffff; shfl.sync.bfly.b32 %f13, %f1, 4, 0x1f, 0xffffffff;
    shfl.sync.bfly.b32 %f14, %f2, 4, 0x1f, 0xffffffff; shfl.sync.bfly.b32 %f15, %f3, 4, 0x1f, 0xffffffff;
    and.b32 %r14, %r3, 4; setp.ne.u32 %p1, %r14, 0;
    @%p1 neg.f32 %f0, %f0; @%p1 neg.f32 %f1, %f1; @%p1 neg.f32 %f2, %f2; @%p1 neg.f32 %f3, %f3;
    add.f32 %f0, %f0, %f12; add.f32 %f1, %f1, %f13; add.f32 %f2, %f2, %f14; add.f32 %f3, %f3, %f15;
    shfl.sync.bfly.b32 %f12, %f0, 8, 0x1f, 0xffffffff; shfl.sync.bfly.b32 %f13, %f1, 8, 0x1f, 0xffffffff;
    shfl.sync.bfly.b32 %f14, %f2, 8, 0x1f, 0xffffffff; shfl.sync.bfly.b32 %f15, %f3, 8, 0x1f, 0xffffffff;
    and.b32 %r14, %r3, 8; setp.ne.u32 %p1, %r14, 0;
    @%p1 neg.f32 %f0, %f0; @%p1 neg.f32 %f1, %f1; @%p1 neg.f32 %f2, %f2; @%p1 neg.f32 %f3, %f3;
    add.f32 %f0, %f0, %f12; add.f32 %f1, %f1, %f13; add.f32 %f2, %f2, %f14; add.f32 %f3, %f3, %f15;
    shfl.sync.bfly.b32 %f12, %f0, 16, 0x1f, 0xffffffff; shfl.sync.bfly.b32 %f13, %f1, 16, 0x1f, 0xffffffff;
    shfl.sync.bfly.b32 %f14, %f2, 16, 0x1f, 0xffffffff; shfl.sync.bfly.b32 %f15, %f3, 16, 0x1f, 0xffffffff;
    and.b32 %r14, %r3, 16; setp.ne.u32 %p1, %r14, 0;
    @%p1 neg.f32 %f0, %f0; @%p1 neg.f32 %f1, %f1; @%p1 neg.f32 %f2, %f2; @%p1 neg.f32 %f3, %f3;
    add.f32 %f0, %f0, %f12; add.f32 %f1, %f1, %f13; add.f32 %f2, %f2, %f14; add.f32 %f3, %f3, %f15;

    mul.f32 %f0, %f0, 0f3DB504F3; mul.f32 %f1, %f1, 0f3DB504F3;
    mul.f32 %f2, %f2, 0f3DB504F3; mul.f32 %f3, %f3, 0f3DB504F3;
    st.global.v4.f32 [%rd6], {%f0, %f1, %f2, %f3};
    ret;
}

// ============================================================================
// 28. exl3_had128_grouped_strided_f32: Fused Transpose + Grouped Hadamard for `wo_a[0..G]`!
//     mode == 0 (pre):  [M, G, D] * suh[G, D] -> H_128 / sqrt(128) -> [G, M, D]
//     mode == 1 (post): [G, M, D] -> H_128 / sqrt(128) * svh[G, D] -> [M, G, D]
//     grid_x = batch_m * o_groups * chunks_per_slice, block_x = 32.
// ============================================================================
.visible .entry exl3_had128_grouped_strided_f32(
    .param .u64 p_in,
    .param .u64 p_out,
    .param .u64 p_scale_all_f16,
    .param .u32 p_o_groups,
    .param .u32 p_chunks_per_slice,
    .param .u32 p_batch_m,
    .param .u32 p_mode
)
{
    .reg .pred %p<3>;
    .reg .u16 %rs<4>;
    .reg .f16 %h<4>;
    .reg .u32 %r<22>;
    .reg .u64 %rd<10>;
    .reg .f32 %f<18>;

    ld.param.u64 %rd0, [p_in];
    ld.param.u64 %rd1, [p_out];
    ld.param.u64 %rd2, [p_scale_all_f16];
    ld.param.u32 %r0, [p_o_groups];
    ld.param.u32 %r1, [p_chunks_per_slice];
    ld.param.u32 %r15, [p_batch_m];
    ld.param.u32 %r16, [p_mode];

    mov.u32 %r2, %ctaid.x;
    mov.u32 %r3, %tid.x;
    div.u32 %r4, %r2, %r1;        // tmp = m * G + g
    rem.u32 %r5, %r2, %r1;        // chunk
    div.u32 %r6, %r4, %r0;        // m
    rem.u32 %r7, %r4, %r0;        // g

    shl.b32 %r8, %r5, 7;
    shl.b32 %r9, %r3, 2;
    add.u32 %r8, %r8, %r9;        // col_base = chunk*128 + tid*4

    // elem_mg = (m * G + g) * C * 128 + col_base
    mul.lo.u32 %r9, %r4, %r1; shl.b32 %r9, %r9, 7; add.u32 %r9, %r9, %r8;
    // elem_gm = (g * M + m) * C * 128 + col_base
    mad.lo.u32 %r14, %r7, %r15, %r6;
    mul.lo.u32 %r14, %r14, %r1; shl.b32 %r14, %r14, 7; add.u32 %r14, %r14, %r8;

    setp.eq.u32 %p0, %r16, 0;     // pre mode?
    selp.u32 %r17, %r9, %r14, %p0;
    selp.u32 %r18, %r14, %r9, %p0;

    // scale_elem = g * C * 128 + col_base
    mul.lo.u32 %r19, %r7, %r1; shl.b32 %r19, %r19, 7; add.u32 %r19, %r19, %r8;

    cvt.u64.u32 %rd3, %r17; shl.b64 %rd3, %rd3, 2; add.u64 %rd4, %rd0, %rd3;
    cvt.u64.u32 %rd5, %r18; shl.b64 %rd5, %rd5, 2; add.u64 %rd5, %rd1, %rd5;
    cvt.u64.u32 %rd6, %r19; shl.b64 %rd6, %rd6, 1; add.u64 %rd7, %rd2, %rd6;

    ld.global.nc.v4.f32 {%f0, %f1, %f2, %f3}, [%rd4];
    ld.global.nc.v2.u32 {%r10, %r11}, [%rd7];

    cvt.u16.u32 %rs0, %r10; shr.u32 %r12, %r10, 16; cvt.u16.u32 %rs1, %r12;
    cvt.u16.u32 %rs2, %r11; shr.u32 %r13, %r11, 16; cvt.u16.u32 %rs3, %r13;
    mov.b16 %h0, %rs0; cvt.f32.f16 %f4, %h0;
    mov.b16 %h1, %rs1; cvt.f32.f16 %f5, %h1;
    mov.b16 %h2, %rs2; cvt.f32.f16 %f6, %h2;
    mov.b16 %h3, %rs3; cvt.f32.f16 %f7, %h3;

    @%p0 mul.f32 %f0, %f0, %f4;
    @%p0 mul.f32 %f1, %f1, %f5;
    @%p0 mul.f32 %f2, %f2, %f6;
    @%p0 mul.f32 %f3, %f3, %f7;

    add.f32 %f8, %f0, %f1; sub.f32 %f9, %f0, %f1;
    add.f32 %f10, %f2, %f3; sub.f32 %f11, %f2, %f3;
    add.f32 %f0, %f8, %f10; add.f32 %f1, %f9, %f11;
    sub.f32 %f2, %f8, %f10; sub.f32 %f3, %f9, %f11;

    shfl.sync.bfly.b32 %f12, %f0, 1, 0x1f, 0xffffffff; shfl.sync.bfly.b32 %f13, %f1, 1, 0x1f, 0xffffffff;
    shfl.sync.bfly.b32 %f14, %f2, 1, 0x1f, 0xffffffff; shfl.sync.bfly.b32 %f15, %f3, 1, 0x1f, 0xffffffff;
    and.b32 %r20, %r3, 1; setp.ne.u32 %p1, %r20, 0;
    @%p1 neg.f32 %f0, %f0; @%p1 neg.f32 %f1, %f1; @%p1 neg.f32 %f2, %f2; @%p1 neg.f32 %f3, %f3;
    add.f32 %f0, %f0, %f12; add.f32 %f1, %f1, %f13; add.f32 %f2, %f2, %f14; add.f32 %f3, %f3, %f15;

    shfl.sync.bfly.b32 %f12, %f0, 2, 0x1f, 0xffffffff; shfl.sync.bfly.b32 %f13, %f1, 2, 0x1f, 0xffffffff;
    shfl.sync.bfly.b32 %f14, %f2, 2, 0x1f, 0xffffffff; shfl.sync.bfly.b32 %f15, %f3, 2, 0x1f, 0xffffffff;
    and.b32 %r20, %r3, 2; setp.ne.u32 %p1, %r20, 0;
    @%p1 neg.f32 %f0, %f0; @%p1 neg.f32 %f1, %f1; @%p1 neg.f32 %f2, %f2; @%p1 neg.f32 %f3, %f3;
    add.f32 %f0, %f0, %f12; add.f32 %f1, %f1, %f13; add.f32 %f2, %f2, %f14; add.f32 %f3, %f3, %f15;

    shfl.sync.bfly.b32 %f12, %f0, 4, 0x1f, 0xffffffff; shfl.sync.bfly.b32 %f13, %f1, 4, 0x1f, 0xffffffff;
    shfl.sync.bfly.b32 %f14, %f2, 4, 0x1f, 0xffffffff; shfl.sync.bfly.b32 %f15, %f3, 4, 0x1f, 0xffffffff;
    and.b32 %r20, %r3, 4; setp.ne.u32 %p1, %r20, 0;
    @%p1 neg.f32 %f0, %f0; @%p1 neg.f32 %f1, %f1; @%p1 neg.f32 %f2, %f2; @%p1 neg.f32 %f3, %f3;
    add.f32 %f0, %f0, %f12; add.f32 %f1, %f1, %f13; add.f32 %f2, %f2, %f14; add.f32 %f3, %f3, %f15;

    shfl.sync.bfly.b32 %f12, %f0, 8, 0x1f, 0xffffffff; shfl.sync.bfly.b32 %f13, %f1, 8, 0x1f, 0xffffffff;
    shfl.sync.bfly.b32 %f14, %f2, 8, 0x1f, 0xffffffff; shfl.sync.bfly.b32 %f15, %f3, 8, 0x1f, 0xffffffff;
    and.b32 %r20, %r3, 8; setp.ne.u32 %p1, %r20, 0;
    @%p1 neg.f32 %f0, %f0; @%p1 neg.f32 %f1, %f1; @%p1 neg.f32 %f2, %f2; @%p1 neg.f32 %f3, %f3;
    add.f32 %f0, %f0, %f12; add.f32 %f1, %f1, %f13; add.f32 %f2, %f2, %f14; add.f32 %f3, %f3, %f15;

    shfl.sync.bfly.b32 %f12, %f0, 16, 0x1f, 0xffffffff; shfl.sync.bfly.b32 %f13, %f1, 16, 0x1f, 0xffffffff;
    shfl.sync.bfly.b32 %f14, %f2, 16, 0x1f, 0xffffffff; shfl.sync.bfly.b32 %f15, %f3, 16, 0x1f, 0xffffffff;
    and.b32 %r20, %r3, 16; setp.ne.u32 %p1, %r20, 0;
    @%p1 neg.f32 %f0, %f0; @%p1 neg.f32 %f1, %f1; @%p1 neg.f32 %f2, %f2; @%p1 neg.f32 %f3, %f3;
    add.f32 %f0, %f0, %f12; add.f32 %f1, %f1, %f13; add.f32 %f2, %f2, %f14; add.f32 %f3, %f3, %f15;

    mul.f32 %f0, %f0, 0f3DB504F3; mul.f32 %f1, %f1, 0f3DB504F3;
    mul.f32 %f2, %f2, 0f3DB504F3; mul.f32 %f3, %f3, 0f3DB504F3;

    @!%p0 mul.f32 %f0, %f0, %f4;
    @!%p0 mul.f32 %f1, %f1, %f5;
    @!%p0 mul.f32 %f2, %f2, %f6;
    @!%p0 mul.f32 %f3, %f3, %f7;

    st.global.v4.f32 [%rd5], {%f0, %f1, %f2, %f3};
    ret;
}

// ============================================================================
// 29. exl3_mul1_grouped_gemm_tc_int_f32: Grouped Tensor Core EXL3 GEMM for `wo_a[0..G]`!
//     Launches ALL 8 `wo_a` slices in 1 single 512-CTA Tensor Core launch (8x SM occupancy!)
//     `p_slice_meta[2*g]` = trellis_byte_off, `p_slice_meta[2*g+1]` = packed_u16.
//     grid = (n_blocks, o_groups, 1), block = (256, 1, 1).
// ============================================================================
.visible .entry exl3_mul1_grouped_gemm_tc_int_f32(
    .param .u64 p_tr_base,
    .param .u64 p_slice_meta,
    .param .u64 p_x_all,
    .param .u64 p_y_all,
    .param .u32 p_k_blocks,
    .param .u32 p_n_blocks,
    .param .u32 p_batch_m
)
{
    .shared .align 16 .u32 s_tile[512];
    .shared .align 16 .f32 s_red[1024];
    .reg .pred %p<6>;
    .reg .u32 %r<44>;
    .reg .u32 %pf<4>;
    .reg .b32 %ma<4>;
    .reg .b32 %mb<2>;
    .reg .b32 %hc<2>;
    .reg .b32 %tp<2>;
    .reg .u64 %rd<26>;
    .reg .f32 %f<16>;
    .reg .f32 %d<4>;

    ld.param.u64 %rd0, [p_tr_base];
    ld.param.u64 %rd22, [p_slice_meta];
    ld.param.u64 %rd1, [p_x_all];
    ld.param.u64 %rd2, [p_y_all];
    ld.param.u32 %r0, [p_k_blocks];
    ld.param.u32 %r1, [p_n_blocks];
    ld.param.u32 %r40, [p_batch_m];

    mov.u32 %r3, %ctaid.x;        // nb
    mov.u32 %r41, %ctaid.y;       // group g (0..o_groups-1)
    mov.u32 %r4, %tid.x;          // 0..255
    shr.u32 %r5, %r4, 5;          // warp_id 0..7
    and.b32 %r6, %r4, 31;         // lane 0..31

    // Load group g's trellis byte offset and packed_u16 from p_slice_meta[2*g..2*g+1]
    cvt.u64.u32 %rd23, %r41; shl.b64 %rd23, %rd23, 4;
    add.u64 %rd23, %rd22, %rd23;
    ld.global.nc.u64 %rd24, [%rd23 + 0];
    ld.global.nc.u64 %rd25, [%rd23 + 8];
    add.u64 %rd0, %rd0, %rd24;
    cvt.u32.u64 %r2, %rd25;       // packed_u16 for slice g

    cvt.u64.u32 %rd16, %r0; shl.b64 %rd16, %rd16, 6; // in_stride_bytes = k_blocks * 64
    cvt.u64.u32 %rd17, %r1; shl.b64 %rd17, %rd17, 6; // out_stride_bytes = n_blocks * 64

    mul.wide.u32 %rd24, %r41, %r40;                  // g * batch_m
    mul.lo.u64 %rd25, %rd24, %rd16; add.u64 %rd1, %rd1, %rd25;
    mul.lo.u64 %rd25, %rd24, %rd17; add.u64 %rd2, %rd2, %rd25;

    shr.u32 %r7, %r2, 1;
    shr.u32 %r36, %r7, 2;
    shr.u32 %r8, %r2, 4;

    mov.u64 %rd3, s_tile;
    shl.b32 %r10, %r5, 8;
    cvt.u64.u32 %rd4, %r10;
    add.u64 %rd3, %rd3, %rd4;

    shl.b32 %r19, %r6, 3;
    add.u32 %r19, %r19, 257;
    mul.lo.u32 %r20, %r19, %r8;
    sub.u32 %r20, %r20, 16;
    and.b32 %r21, %r20, 31;
    shr.u32 %r22, %r20, 5;
    setp.ge.u32 %p1, %r22, %r7;
    sub.u32 %r23, %r22, %r7;
    selp.u32 %r22, %r23, %r22, %p1;
    add.u32 %r23, %r22, 1;
    setp.ge.u32 %p1, %r23, %r7;
    selp.u32 %r23, 0, %r23, %p1;
    add.u32 %r24, %r23, 1;
    setp.ge.u32 %p1, %r24, %r7;
    selp.u32 %r24, 0, %r24, %p1;

    cvt.u64.u32 %rd10, %r22; shl.b64 %rd10, %rd10, 2; add.u64 %rd10, %rd3, %rd10;
    cvt.u64.u32 %rd11, %r23; shl.b64 %rd11, %rd11, 2; add.u64 %rd11, %rd3, %rd11;
    cvt.u64.u32 %rd12, %r24; shl.b64 %rd12, %rd12, 2; add.u64 %rd12, %rd3, %rd12;

    mov.b32 %hc0, 0x1eee1eee;
    mov.b32 %hc1, 0xc931c931;

    setp.lt.u32 %p1, %r6, %r36;
    cvt.u64.u32 %rd15, %r6;
    shl.b64 %rd15, %rd15, 4;
    add.u64 %rd8, %rd3, %rd15;

    mad.lo.u32 %r14, %r5, %r1, %r3;
    mul.wide.u32 %rd5, %r14, %r2;
    shl.b64 %rd5, %rd5, 1;
    add.u64 %rd5, %rd0, %rd5;
    add.u64 %rd5, %rd5, %rd15;

    mul.wide.u32 %rd19, %r1, %r2;
    shl.b64 %rd19, %rd19, 4;

    shr.u32 %r18, %r6, 2;
    setp.lt.u32 %p5, %r18, %r40;
    and.b32 %r11, %r6, 3;
    shl.b32 %r11, %r11, 1;
    shl.b32 %r17, %r5, 4;
    add.u32 %r17, %r17, %r11;
    cvt.u64.u32 %rd9, %r17;
    shl.b64 %rd9, %rd9, 2;
    cvt.u64.u32 %rd13, %r18;
    mul.lo.u64 %rd13, %rd13, %rd16;
    add.u64 %rd9, %rd9, %rd13;
    add.u64 %rd9, %rd1, %rd9;

    mov.f32 %d0, 0.0; mov.f32 %d1, 0.0; mov.f32 %d2, 0.0; mov.f32 %d3, 0.0;

    mov.u32 %r13, %r5;
    setp.lt.u32 %p0, %r13, %r0;
    @!%p0 bra L_GTC_DONE;

    @%p1 ld.global.nc.v4.u32 {%pf0, %pf1, %pf2, %pf3}, [%rd5];

L_GTC_LOOP:
    bar.warp.sync 0xffffffff;
    @%p1 st.shared.v4.u32 [%rd8], {%pf0, %pf1, %pf2, %pf3};
    bar.warp.sync 0xffffffff;

    add.u32 %r13, %r13, 8;
    setp.lt.u32 %p0, %r13, %r0;
    @!%p0 bra L_GTC_COMP;
    add.u64 %rd5, %rd5, %rd19;
    @%p1 ld.global.nc.v4.u32 {%pf0, %pf1, %pf2, %pf3}, [%rd5];

L_GTC_COMP:
    mov.b32 %mb0, 0;
    mov.b32 %mb1, 0;
    @%p5 ld.global.nc.v2.f32 {%f0, %f1}, [%rd9];
    @%p5 ld.global.nc.v2.f32 {%f2, %f3}, [%rd9 + 32];

    ld.shared.u32 %r25, [%rd10];
    ld.shared.u32 %r26, [%rd11];
    ld.shared.u32 %r27, [%rd12];
    shf.l.clamp.b32 %r28, %r26, %r25, %r21;
    shf.l.clamp.b32 %r29, %r27, %r26, %r21;

    shr.u32 %r30, %r28, 16; mul.lo.u32 %r31, %r30, 0x83DCD12D; dp4a.u32.u32 %r32, %r31, 0x01010101, 0x6400;
    shf.l.clamp.b32 %r28, %r29, %r28, %r8; shl.b32 %r29, %r29, %r8;
    shr.u32 %r30, %r28, 16; mul.lo.u32 %r31, %r30, 0x83DCD12D; dp4a.u32.u32 %r33, %r31, 0x01010101, 0x6400;
    prmt.b32 %tp0, %r32, %r33, 0x5410;
    fma.rn.f16x2 %ma0, %tp0, %hc0, %hc1;

    shf.l.clamp.b32 %r28, %r29, %r28, %r8; shl.b32 %r29, %r29, %r8;
    shr.u32 %r30, %r28, 16; mul.lo.u32 %r31, %r30, 0x83DCD12D; dp4a.u32.u32 %r32, %r31, 0x01010101, 0x6400;
    shf.l.clamp.b32 %r28, %r29, %r28, %r8; shl.b32 %r29, %r29, %r8;
    shr.u32 %r30, %r28, 16; mul.lo.u32 %r31, %r30, 0x83DCD12D; dp4a.u32.u32 %r33, %r31, 0x01010101, 0x6400;
    prmt.b32 %tp1, %r32, %r33, 0x5410;
    fma.rn.f16x2 %ma2, %tp1, %hc0, %hc1;

    shf.l.clamp.b32 %r28, %r29, %r28, %r8; shl.b32 %r29, %r29, %r8;
    shr.u32 %r30, %r28, 16; mul.lo.u32 %r31, %r30, 0x83DCD12D; dp4a.u32.u32 %r32, %r31, 0x01010101, 0x6400;
    shf.l.clamp.b32 %r28, %r29, %r28, %r8; shl.b32 %r29, %r29, %r8;
    shr.u32 %r30, %r28, 16; mul.lo.u32 %r31, %r30, 0x83DCD12D; dp4a.u32.u32 %r33, %r31, 0x01010101, 0x6400;
    prmt.b32 %tp0, %r32, %r33, 0x5410;
    fma.rn.f16x2 %ma1, %tp0, %hc0, %hc1;

    shf.l.clamp.b32 %r28, %r29, %r28, %r8; shl.b32 %r29, %r29, %r8;
    shr.u32 %r30, %r28, 16; mul.lo.u32 %r31, %r30, 0x83DCD12D; dp4a.u32.u32 %r32, %r31, 0x01010101, 0x6400;
    shf.l.clamp.b32 %r28, %r29, %r28, %r8;
    shr.u32 %r30, %r28, 16; mul.lo.u32 %r31, %r30, 0x83DCD12D; dp4a.u32.u32 %r33, %r31, 0x01010101, 0x6400;
    prmt.b32 %tp1, %r32, %r33, 0x5410;
    fma.rn.f16x2 %ma3, %tp1, %hc0, %hc1;

    @%p5 cvt.rn.f16x2.f32 %mb0, %f1, %f0;
    @%p5 cvt.rn.f16x2.f32 %mb1, %f3, %f2;

    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32
        {%d0, %d1, %d2, %d3},
        {%ma0, %ma1, %ma2, %ma3},
        {%mb0, %mb1},
        {%d0, %d1, %d2, %d3};

    add.u64 %rd9, %rd9, 512;
    @%p0 bra L_GTC_LOOP;

L_GTC_DONE:
    shl.b32 %r39, %r5, 7;
    shl.b32 %r35, %r11, 4;
    add.u32 %r39, %r39, %r35;
    add.u32 %r39, %r39, %r18;
    mov.u64 %rd14, s_red;
    cvt.u64.u32 %rd18, %r39; shl.b64 %rd18, %rd18, 2;
    add.u64 %rd14, %rd14, %rd18;

    st.shared.f32 [%rd14 +  0], %d0;
    st.shared.f32 [%rd14 + 32], %d2;
    st.shared.f32 [%rd14 + 64], %d1;
    st.shared.f32 [%rd14 + 96], %d3;

    bar.sync 0;
    setp.ge.u32 %p1, %r4, 128;
    @%p1 bra L_GTC_EX;
    shr.u32 %r35, %r4, 4;
    and.b32 %r38, %r4, 15;
    setp.ge.u32 %p1, %r35, %r40;
    @%p1 bra L_GTC_EX;

    shl.b32 %r39, %r35, 4;
    add.u32 %r39, %r39, %r38;
    mov.u64 %rd14, s_red;
    cvt.u64.u32 %rd18, %r39; shl.b64 %rd18, %rd18, 2;
    add.u64 %rd14, %rd14, %rd18;
    ld.shared.f32 %f10, [%rd14 +    0];
    ld.shared.f32 %f11, [%rd14 +  512];
    ld.shared.f32 %f12, [%rd14 + 1024];
    ld.shared.f32 %f13, [%rd14 + 1536];
    add.f32 %f10, %f10, %f11;
    add.f32 %f12, %f12, %f13;
    add.f32 %f10, %f10, %f12;
    ld.shared.f32 %f11, [%rd14 + 2048];
    ld.shared.f32 %f12, [%rd14 + 2560];
    ld.shared.f32 %f13, [%rd14 + 3072];
    ld.shared.f32 %f14, [%rd14 + 3584];
    add.f32 %f11, %f11, %f12;
    add.f32 %f13, %f13, %f14;
    add.f32 %f11, %f11, %f13;
    add.f32 %f10, %f10, %f11;

    cvt.u64.u32 %rd20, %r35;
    mul.lo.u64 %rd20, %rd20, %rd17;
    shl.b32 %r39, %r3, 4;
    add.u32 %r39, %r39, %r38;
    cvt.u64.u32 %rd21, %r39; shl.b64 %rd21, %rd21, 2;
    add.u64 %rd20, %rd20, %rd21;
    add.u64 %rd20, %rd2, %rd20;
    st.global.f32 [%rd20], %f10;

L_GTC_EX:
    ret;
}

// ============================================================================
// 30. dsv41_mqa_sparse_attn_batch_f32: Batched MQA 64/1 Sparse Attention (`1 <= M <= 8`)
//     with register-cached K==V (`%k0..%k15` -> HALF the KV memory reads!)!
//     Replaces 6 launches/layer with 1 single launch across main causal & DSpark bidir!
//     grid = (num_heads, batch_m, 1), block = (32, 1, 1).
// ============================================================================
.visible .entry dsv41_mqa_sparse_attn_batch_f32(
    .param .u64 p_q_all,
    .param .u64 p_w_ring,
    .param .u64 p_comp,
    .param .u64 p_c_idx_base,
    .param .u64 p_sink,
    .param .u64 p_out_all,
    .param .u32 p_base_pos,
    .param .u32 p_sliding_window,
    .param .u32 p_ring_size,
    .param .u32 p_idx_stride_elems,
    .param .u64 p_n_comp_lo,
    .param .u64 p_n_comp_hi,
    .param .u32 p_num_heads,
    .param .u32 p_head_dim,
    .param .u32 p_pos_step,
    .param .u64 p_inv_cos,
    .param .u64 p_inv_sin,
    .param .u64 p_ubo,
    .param .u32 p_ubo_ncomp_off
)
{
    .reg .pred %p<8>;
    .reg .u32 %r<22>;
    .reg .u64 %rd<24>;
    .reg .f32 %q<16>;
    .reg .f32 %k<16>;
    .reg .f32 %o<16>;
    .reg .f32 %f<16>;

    ld.param.u64 %rd0, [p_q_all];
    ld.param.u64 %rd1, [p_w_ring];
    ld.param.u64 %rd2, [p_comp];
    ld.param.u64 %rd3, [p_c_idx_base];
    ld.param.u64 %rd4, [p_sink];
    ld.param.u64 %rd5, [p_out_all];
    ld.param.u32 %r10, [p_base_pos];
    ld.param.u32 %r11, [p_sliding_window];
    ld.param.u32 %r2,  [p_ring_size];
    ld.param.u32 %r12, [p_idx_stride_elems];
    ld.param.u64 %rd14, [p_n_comp_lo];
    ld.param.u64 %rd15, [p_n_comp_hi];
    ld.param.u32 %r13, [p_num_heads];
    ld.param.u32 %r4,  [p_head_dim];
    ld.param.u32 %r14, [p_pos_step];
    ld.param.u64 %rd18, [p_inv_cos];
    ld.param.u64 %rd19, [p_inv_sin];
    ld.param.u64 %rd20, [p_ubo];
    ld.param.u32 %r18,  [p_ubo_ncomp_off];

    setp.ne.u64 %p6, %rd20, 0;
    @%p6 ld.global.nc.u32 %r10, [%rd20];

    mov.u32 %r5, %ctaid.x;        // head h
    mov.u32 %r15, %ctaid.y;       // token m (0..batch_m-1)
    mov.u32 %r6, %tid.x;          // lane 0..31

    // Compute per-token sliding window [r0 = w_lo, r1 = w_hi)
    setp.eq.u32 %p4, %r14, 0;
    @%p4 bra L_MB_BIDIR;
    add.u32 %r16, %r10, %r15;     // pos = base_pos + m
    sub.u32 %r17, %r11, 1;        // win - 1
    setp.gt.u32 %p5, %r16, %r17;
    sub.u32 %r0, %r16, %r17;
    selp.u32 %r0, %r0, 0, %p5;    // w_lo = pos.saturating_sub(win - 1)
    add.u32 %r1, %r16, 1;         // w_hi = pos + 1
    bra L_MB_NCOMP;
L_MB_BIDIR:
    setp.gt.u32 %p5, %r10, %r11;
    sub.u32 %r0, %r10, %r11;
    selp.u32 %r0, %r0, 0, %p5;    // w_lo = q0.saturating_sub(win)
    mov.u32 %r1, %r10;            // w_hi = q0

L_MB_NCOMP:
    setp.ne.u64 %p6, %rd20, 0;
    setp.ne.u32 %p7, %r18, 0;
    and.pred %p6, %p6, %p7;
    @!%p6 bra L_MB_NCOMP_IMM;
    shl.b32 %r19, %r15, 2;
    add.u32 %r19, %r19, %r18;
    cvt.u64.u32 %rd21, %r19;
    add.u64 %rd21, %rd20, %rd21;
    ld.global.nc.u32 %r3, [%rd21];
    bra L_MB_NCOMP_DONE;
L_MB_NCOMP_IMM:
    setp.lt.u32 %p3, %r15, 4;
    selp.u64 %rd16, %rd14, %rd15, %p3;
    and.b32 %r16, %r15, 3;
    shl.b32 %r16, %r16, 4;
    shr.u64 %rd16, %rd16, %r16;
    cvt.u32.u64 %r3, %rd16;
    and.b32 %r3, %r3, 0xFFFF;     // n_comp[m]
L_MB_NCOMP_DONE:

    // c_idx_ptr = p_c_idx_base + m * idx_stride_elems * 4
    mul.wide.u32 %rd17, %r15, %r12;
    shl.b64 %rd17, %rd17, 2;
    add.u64 %rd3, %rd3, %rd17;

    // Load Q[(m * num_heads + h), lane + 32*i]
    mad.lo.u32 %r16, %r15, %r13, %r5;
    mul.wide.u32 %rd6, %r16, %r4;
    cvt.u64.u32 %rd7, %r6;
    add.u64 %rd6, %rd6, %rd7;
    shl.b64 %rd6, %rd6, 2;
    add.u64 %rd7, %rd0, %rd6;     // q_ptr
    add.u64 %rd8, %rd5, %rd6;     // out_ptr

    ld.global.nc.f32 %q0,  [%rd7 +    0]; ld.global.nc.f32 %q1,  [%rd7 +  128];
    ld.global.nc.f32 %q2,  [%rd7 +  256]; ld.global.nc.f32 %q3,  [%rd7 +  384];
    ld.global.nc.f32 %q4,  [%rd7 +  512]; ld.global.nc.f32 %q5,  [%rd7 +  640];
    ld.global.nc.f32 %q6,  [%rd7 +  768]; ld.global.nc.f32 %q7,  [%rd7 +  896];
    ld.global.nc.f32 %q8,  [%rd7 + 1024]; ld.global.nc.f32 %q9,  [%rd7 + 1152];
    ld.global.nc.f32 %q10, [%rd7 + 1280]; ld.global.nc.f32 %q11, [%rd7 + 1408];
    ld.global.nc.f32 %q12, [%rd7 + 1536]; ld.global.nc.f32 %q13, [%rd7 + 1664];
    ld.global.nc.f32 %q14, [%rd7 + 1792]; ld.global.nc.f32 %q15, [%rd7 + 1920];

    cvt.u64.u32 %rd9, %r5; shl.b64 %rd9, %rd9, 2; add.u64 %rd9, %rd4, %rd9;
    ld.global.nc.f32 %f0, [%rd9]; // m_cur = sink[h]
    mov.f32 %f1, 1.0;

    cvt.rn.f32.u32 %f2, %r4;
    rsqrt.approx.f32 %f2, %f2;

    mov.f32 %o0,  0.0; mov.f32 %o1,  0.0; mov.f32 %o2,  0.0; mov.f32 %o3,  0.0;
    mov.f32 %o4,  0.0; mov.f32 %o5,  0.0; mov.f32 %o6,  0.0; mov.f32 %o7,  0.0;
    mov.f32 %o8,  0.0; mov.f32 %o9,  0.0; mov.f32 %o10, 0.0; mov.f32 %o11, 0.0;
    mov.f32 %o12, 0.0; mov.f32 %o13, 0.0; mov.f32 %o14, 0.0; mov.f32 %o15, 0.0;

    // Phase A: Sliding window keys [w_lo .. w_hi) -- register-cached K==V (1 load per key!)
    mov.u32 %r7, %r0;
L_MB_WIN_LOOP:
    setp.ge.u32 %p0, %r7, %r1;
    @%p0 bra L_MB_COMP_INIT;

    rem.u32 %r8, %r7, %r2;
    mul.wide.u32 %rd10, %r8, %r4;
    cvt.u64.u32 %rd11, %r6;
    add.u64 %rd10, %rd10, %rd11;
    shl.b64 %rd10, %rd10, 2;
    add.u64 %rd10, %rd1, %rd10;

    mov.f32 %f3, 0.0;
    ld.global.nc.f32 %k0,  [%rd10 +    0]; fma.rn.f32 %f3, %q0,  %k0,  %f3;
    ld.global.nc.f32 %k1,  [%rd10 +  128]; fma.rn.f32 %f3, %q1,  %k1,  %f3;
    ld.global.nc.f32 %k2,  [%rd10 +  256]; fma.rn.f32 %f3, %q2,  %k2,  %f3;
    ld.global.nc.f32 %k3,  [%rd10 +  384]; fma.rn.f32 %f3, %q3,  %k3,  %f3;
    ld.global.nc.f32 %k4,  [%rd10 +  512]; fma.rn.f32 %f3, %q4,  %k4,  %f3;
    ld.global.nc.f32 %k5,  [%rd10 +  640]; fma.rn.f32 %f3, %q5,  %k5,  %f3;
    ld.global.nc.f32 %k6,  [%rd10 +  768]; fma.rn.f32 %f3, %q6,  %k6,  %f3;
    ld.global.nc.f32 %k7,  [%rd10 +  896]; fma.rn.f32 %f3, %q7,  %k7,  %f3;
    ld.global.nc.f32 %k8,  [%rd10 + 1024]; fma.rn.f32 %f3, %q8,  %k8,  %f3;
    ld.global.nc.f32 %k9,  [%rd10 + 1152]; fma.rn.f32 %f3, %q9,  %k9,  %f3;
    ld.global.nc.f32 %k10, [%rd10 + 1280]; fma.rn.f32 %f3, %q10, %k10, %f3;
    ld.global.nc.f32 %k11, [%rd10 + 1408]; fma.rn.f32 %f3, %q11, %k11, %f3;
    ld.global.nc.f32 %k12, [%rd10 + 1536]; fma.rn.f32 %f3, %q12, %k12, %f3;
    ld.global.nc.f32 %k13, [%rd10 + 1664]; fma.rn.f32 %f3, %q13, %k13, %f3;
    ld.global.nc.f32 %k14, [%rd10 + 1792]; fma.rn.f32 %f3, %q14, %k14, %f3;
    ld.global.nc.f32 %k15, [%rd10 + 1920]; fma.rn.f32 %f3, %q15, %k15, %f3;

    shfl.sync.bfly.b32 %f5, %f3, 16, 0x1f, 0xffffffff; add.f32 %f3, %f3, %f5;
    shfl.sync.bfly.b32 %f5, %f3,  8, 0x1f, 0xffffffff; add.f32 %f3, %f3, %f5;
    shfl.sync.bfly.b32 %f5, %f3,  4, 0x1f, 0xffffffff; add.f32 %f3, %f3, %f5;
    shfl.sync.bfly.b32 %f5, %f3,  2, 0x1f, 0xffffffff; add.f32 %f3, %f3, %f5;
    shfl.sync.bfly.b32 %f5, %f3,  1, 0x1f, 0xffffffff; add.f32 %f3, %f3, %f5;
    mul.f32 %f3, %f3, %f2;

    max.f32 %f6, %f0, %f3;
    sub.f32 %f7, %f0, %f6; mul.f32 %f7, %f7, 0f3FB8AA3B; ex2.approx.f32 %f7, %f7;
    sub.f32 %f8, %f3, %f6; mul.f32 %f8, %f8, 0f3FB8AA3B; ex2.approx.f32 %f8, %f8;
    fma.rn.f32 %f1, %f1, %f7, %f8;
    mov.f32 %f0, %f6;

    mul.f32 %o0,  %o0,  %f7; fma.rn.f32 %o0,  %f8, %k0,  %o0;
    mul.f32 %o1,  %o1,  %f7; fma.rn.f32 %o1,  %f8, %k1,  %o1;
    mul.f32 %o2,  %o2,  %f7; fma.rn.f32 %o2,  %f8, %k2,  %o2;
    mul.f32 %o3,  %o3,  %f7; fma.rn.f32 %o3,  %f8, %k3,  %o3;
    mul.f32 %o4,  %o4,  %f7; fma.rn.f32 %o4,  %f8, %k4,  %o4;
    mul.f32 %o5,  %o5,  %f7; fma.rn.f32 %o5,  %f8, %k5,  %o5;
    mul.f32 %o6,  %o6,  %f7; fma.rn.f32 %o6,  %f8, %k6,  %o6;
    mul.f32 %o7,  %o7,  %f7; fma.rn.f32 %o7,  %f8, %k7,  %o7;
    mul.f32 %o8,  %o8,  %f7; fma.rn.f32 %o8,  %f8, %k8,  %o8;
    mul.f32 %o9,  %o9,  %f7; fma.rn.f32 %o9,  %f8, %k9,  %o9;
    mul.f32 %o10, %o10, %f7; fma.rn.f32 %o10, %f8, %k10, %o10;
    mul.f32 %o11, %o11, %f7; fma.rn.f32 %o11, %f8, %k11, %o11;
    mul.f32 %o12, %o12, %f7; fma.rn.f32 %o12, %f8, %k12, %o12;
    mul.f32 %o13, %o13, %f7; fma.rn.f32 %o13, %f8, %k13, %o13;
    mul.f32 %o14, %o14, %f7; fma.rn.f32 %o14, %f8, %k14, %o14;
    mul.f32 %o15, %o15, %f7; fma.rn.f32 %o15, %f8, %k15, %o15;

    add.u32 %r7, %r7, 1;
    bra L_MB_WIN_LOOP;

    // Phase B: Selected CSA2 compressed keys / DSpark bidirectional block keys
L_MB_COMP_INIT:
    mov.u32 %r7, 0;
L_MB_COMP_LOOP:
    setp.ge.u32 %p1, %r7, %r3;
    @%p1 bra L_MB_STORE;

    cvt.u64.u32 %rd12, %r7; shl.b64 %rd12, %rd12, 2; add.u64 %rd12, %rd3, %rd12;
    ld.global.nc.s32 %r9, [%rd12];
    setp.lt.s32 %p2, %r9, 0;
    @%p2 bra L_MB_COMP_NEXT;

    mul.wide.u32 %rd10, %r9, %r4;
    cvt.u64.u32 %rd11, %r6;
    add.u64 %rd10, %rd10, %rd11;
    shl.b64 %rd10, %rd10, 2;
    add.u64 %rd10, %rd2, %rd10;

    mov.f32 %f3, 0.0;
    ld.global.nc.f32 %k0,  [%rd10 +    0]; fma.rn.f32 %f3, %q0,  %k0,  %f3;
    ld.global.nc.f32 %k1,  [%rd10 +  128]; fma.rn.f32 %f3, %q1,  %k1,  %f3;
    ld.global.nc.f32 %k2,  [%rd10 +  256]; fma.rn.f32 %f3, %q2,  %k2,  %f3;
    ld.global.nc.f32 %k3,  [%rd10 +  384]; fma.rn.f32 %f3, %q3,  %k3,  %f3;
    ld.global.nc.f32 %k4,  [%rd10 +  512]; fma.rn.f32 %f3, %q4,  %k4,  %f3;
    ld.global.nc.f32 %k5,  [%rd10 +  640]; fma.rn.f32 %f3, %q5,  %k5,  %f3;
    ld.global.nc.f32 %k6,  [%rd10 +  768]; fma.rn.f32 %f3, %q6,  %k6,  %f3;
    ld.global.nc.f32 %k7,  [%rd10 +  896]; fma.rn.f32 %f3, %q7,  %k7,  %f3;
    ld.global.nc.f32 %k8,  [%rd10 + 1024]; fma.rn.f32 %f3, %q8,  %k8,  %f3;
    ld.global.nc.f32 %k9,  [%rd10 + 1152]; fma.rn.f32 %f3, %q9,  %k9,  %f3;
    ld.global.nc.f32 %k10, [%rd10 + 1280]; fma.rn.f32 %f3, %q10, %k10, %f3;
    ld.global.nc.f32 %k11, [%rd10 + 1408]; fma.rn.f32 %f3, %q11, %k11, %f3;
    ld.global.nc.f32 %k12, [%rd10 + 1536]; fma.rn.f32 %f3, %q12, %k12, %f3;
    ld.global.nc.f32 %k13, [%rd10 + 1664]; fma.rn.f32 %f3, %q13, %k13, %f3;
    ld.global.nc.f32 %k14, [%rd10 + 1792]; fma.rn.f32 %f3, %q14, %k14, %f3;
    ld.global.nc.f32 %k15, [%rd10 + 1920]; fma.rn.f32 %f3, %q15, %k15, %f3;

    shfl.sync.bfly.b32 %f5, %f3, 16, 0x1f, 0xffffffff; add.f32 %f3, %f3, %f5;
    shfl.sync.bfly.b32 %f5, %f3,  8, 0x1f, 0xffffffff; add.f32 %f3, %f3, %f5;
    shfl.sync.bfly.b32 %f5, %f3,  4, 0x1f, 0xffffffff; add.f32 %f3, %f3, %f5;
    shfl.sync.bfly.b32 %f5, %f3,  2, 0x1f, 0xffffffff; add.f32 %f3, %f3, %f5;
    shfl.sync.bfly.b32 %f5, %f3,  1, 0x1f, 0xffffffff; add.f32 %f3, %f3, %f5;
    mul.f32 %f3, %f3, %f2;

    max.f32 %f6, %f0, %f3;
    sub.f32 %f7, %f0, %f6; mul.f32 %f7, %f7, 0f3FB8AA3B; ex2.approx.f32 %f7, %f7;
    sub.f32 %f8, %f3, %f6; mul.f32 %f8, %f8, 0f3FB8AA3B; ex2.approx.f32 %f8, %f8;
    fma.rn.f32 %f1, %f1, %f7, %f8;
    mov.f32 %f0, %f6;

    mul.f32 %o0,  %o0,  %f7; fma.rn.f32 %o0,  %f8, %k0,  %o0;
    mul.f32 %o1,  %o1,  %f7; fma.rn.f32 %o1,  %f8, %k1,  %o1;
    mul.f32 %o2,  %o2,  %f7; fma.rn.f32 %o2,  %f8, %k2,  %o2;
    mul.f32 %o3,  %o3,  %f7; fma.rn.f32 %o3,  %f8, %k3,  %o3;
    mul.f32 %o4,  %o4,  %f7; fma.rn.f32 %o4,  %f8, %k4,  %o4;
    mul.f32 %o5,  %o5,  %f7; fma.rn.f32 %o5,  %f8, %k5,  %o5;
    mul.f32 %o6,  %o6,  %f7; fma.rn.f32 %o6,  %f8, %k6,  %o6;
    mul.f32 %o7,  %o7,  %f7; fma.rn.f32 %o7,  %f8, %k7,  %o7;
    mul.f32 %o8,  %o8,  %f7; fma.rn.f32 %o8,  %f8, %k8,  %o8;
    mul.f32 %o9,  %o9,  %f7; fma.rn.f32 %o9,  %f8, %k9,  %o9;
    mul.f32 %o10, %o10, %f7; fma.rn.f32 %o10, %f8, %k10, %o10;
    mul.f32 %o11, %o11, %f7; fma.rn.f32 %o11, %f8, %k11, %o11;
    mul.f32 %o12, %o12, %f7; fma.rn.f32 %o12, %f8, %k12, %o12;
    mul.f32 %o13, %o13, %f7; fma.rn.f32 %o13, %f8, %k13, %o13;
    mul.f32 %o14, %o14, %f7; fma.rn.f32 %o14, %f8, %k14, %o14;
    mul.f32 %o15, %o15, %f7; fma.rn.f32 %o15, %f8, %k15, %o15;

L_MB_COMP_NEXT:
    add.u32 %r7, %r7, 1;
    bra L_MB_COMP_LOOP;

L_MB_STORE:
    rcp.approx.f32 %f9, %f1;
    mul.f32 %o0,  %o0,  %f9; st.global.f32 [%rd8 +    0], %o0;
    mul.f32 %o1,  %o1,  %f9; st.global.f32 [%rd8 +  128], %o1;
    mul.f32 %o2,  %o2,  %f9; st.global.f32 [%rd8 +  256], %o2;
    mul.f32 %o3,  %o3,  %f9; st.global.f32 [%rd8 +  384], %o3;
    mul.f32 %o4,  %o4,  %f9; st.global.f32 [%rd8 +  512], %o4;
    mul.f32 %o5,  %o5,  %f9; st.global.f32 [%rd8 +  640], %o5;
    mul.f32 %o6,  %o6,  %f9; st.global.f32 [%rd8 +  768], %o6;
    mul.f32 %o7,  %o7,  %f9; st.global.f32 [%rd8 +  896], %o7;
    mul.f32 %o8,  %o8,  %f9; st.global.f32 [%rd8 + 1024], %o8;
    mul.f32 %o9,  %o9,  %f9; st.global.f32 [%rd8 + 1152], %o9;
    mul.f32 %o10, %o10, %f9; st.global.f32 [%rd8 + 1280], %o10;
    mul.f32 %o11, %o11, %f9; st.global.f32 [%rd8 + 1408], %o11;
    mul.f32 %o12, %o12, %f9; st.global.f32 [%rd8 + 1536], %o12;
    mul.f32 %o13, %o13, %f9; st.global.f32 [%rd8 + 1664], %o13;
    mul.f32 %o14, %o14, %f9;
    mul.f32 %o15, %o15, %f9;

    // v8.6 Inline 1-Cycle Warp-Shuffle Inverse RoPE on tail 64 dims (%o14=448..479, %o15=480..511)!
    setp.eq.u64 %p6, %rd18, 0;
    @%p6 bra L_MB_STORE_TAIL;
    add.u32 %r19, %r10, %r15;        // pos = base_pos + m
    shl.b32 %r19, %r19, 5;           // pos * 32
    shr.u32 %r20, %r6, 1;            // j0 = lane >> 1 (0..15)
    add.u32 %r19, %r19, %r20;
    cvt.u64.u32 %rd21, %r19; shl.b64 %rd21, %rd21, 2;
    add.u64 %rd22, %rd18, %rd21;     // &cos[pos, j0]
    add.u64 %rd23, %rd19, %rd21;     // &sin[pos, j0]
    and.b32 %r21, %r6, 1;
    setp.ne.u32 %p7, %r21, 0;

    ld.global.nc.f32 %f10, [%rd22];
    ld.global.nc.f32 %f11, [%rd23];
    @%p7 neg.f32 %f11, %f11;
    shfl.sync.bfly.b32 %f12, %o14, 1, 0x1f, 0xffffffff;
    mul.f32 %o14, %o14, %f10;
    fma.rn.f32 %o14, %f12, %f11, %o14;

    ld.global.nc.f32 %f10, [%rd22 + 64];
    ld.global.nc.f32 %f11, [%rd23 + 64];
    @%p7 neg.f32 %f11, %f11;
    shfl.sync.bfly.b32 %f12, %o15, 1, 0x1f, 0xffffffff;
    mul.f32 %o15, %o15, %f10;
    fma.rn.f32 %o15, %f12, %f11, %o15;

L_MB_STORE_TAIL:
    st.global.f32 [%rd8 + 1792], %o14;
    st.global.f32 [%rd8 + 1920], %o15;
    ret;
}

// ============================================================================
// 31. f16_gemm_batch_wide_f32: High-Occupancy 256-thread (8-warp/row) Batched FP16 GEMM!
//     Designed for mHC `hc_mixes` (24 x 20480 FP16): HALF the VRAM (-84.5 MB!) & 2x faster
//     than f32_gemm_batch_f32 while keeping full 24-CTA x 8-warp occupancy!
//     grid_x = rows, block_x = 256 (cols % 4 == 0, 1 <= M <= 8)
// ============================================================================
.visible .entry f16_gemm_batch_wide_f32(
    .param .u64 p_w_f16,
    .param .u64 p_x_f32,
    .param .u64 p_y_f32,
    .param .u32 p_rows,
    .param .u32 p_cols,
    .param .u32 p_batch_m
)
{
    .shared .align 16 .f32 s_red[64]; // 8 warps * 8 batch
    .reg .pred %p<4>;
    .reg .u16 %rs<4>;
    .reg .f16 %h<4>;
    .reg .u32 %r<16>;
    .reg .u64 %rd<14>;
    .reg .f32 %f<16>;
    .reg .f32 %a<8>;

    ld.param.u64 %rd0, [p_w_f16];
    ld.param.u64 %rd1, [p_x_f32];
    ld.param.u64 %rd2, [p_y_f32];
    ld.param.u32 %r0, [p_rows];
    ld.param.u32 %r1, [p_cols];
    ld.param.u32 %r2, [p_batch_m];

    mov.u32 %r3, %ctaid.x;           // row
    setp.ge.u32 %p0, %r3, %r0;
    @%p0 bra L_F16W_EX;
    mov.u32 %r4, %tid.x;             // 0..255
    shr.u32 %r5, %r4, 5;             // warp 0..7
    and.b32 %r6, %r4, 31;            // lane 0..31

    mul.wide.u32 %rd3, %r3, %r1;
    shl.b64 %rd3, %rd3, 1;
    add.u64 %rd4, %rd0, %rd3;        // w_row (FP16)
    cvt.u64.u32 %rd10, %r1; shl.b64 %rd10, %rd10, 2; // x_stride = cols * 4

    mov.f32 %a0, 0.0; mov.f32 %a1, 0.0; mov.f32 %a2, 0.0; mov.f32 %a3, 0.0;
    mov.f32 %a4, 0.0; mov.f32 %a5, 0.0; mov.f32 %a6, 0.0; mov.f32 %a7, 0.0;

    shl.b32 %r8, %r4, 2;             // k = tid * 4
L_F16W_LOOP:
    setp.ge.u32 %p1, %r8, %r1;
    @%p1 bra L_F16W_RED;
    cvt.u64.u32 %rd5, %r8;
    shl.b64 %rd6, %rd5, 1; add.u64 %rd6, %rd4, %rd6;
    ld.global.nc.v2.u32 {%r11, %r12}, [%rd6];

    cvt.u16.u32 %rs0, %r11; mov.b16 %h0, %rs0; cvt.f32.f16 %f0, %h0;
    shr.u32 %r13, %r11, 16; cvt.u16.u32 %rs1, %r13; mov.b16 %h1, %rs1; cvt.f32.f16 %f1, %h1;
    cvt.u16.u32 %rs2, %r12; mov.b16 %h2, %rs2; cvt.f32.f16 %f2, %h2;
    shr.u32 %r14, %r12, 16; cvt.u16.u32 %rs3, %r14; mov.b16 %h3, %rs3; cvt.f32.f16 %f3, %h3;

    shl.b64 %rd7, %rd5, 2; add.u64 %rd7, %rd1, %rd7;
    ld.global.nc.v4.f32 {%f4, %f5, %f6, %f7}, [%rd7];
    fma.rn.f32 %a0, %f0, %f4, %a0; fma.rn.f32 %a0, %f1, %f5, %a0;
    fma.rn.f32 %a0, %f2, %f6, %a0; fma.rn.f32 %a0, %f3, %f7, %a0;

    setp.le.u32 %p2, %r2, 1; @%p2 bra L_F16W_NEXT;
    add.u64 %rd7, %rd7, %rd10; ld.global.nc.v4.f32 {%f4, %f5, %f6, %f7}, [%rd7];
    fma.rn.f32 %a1, %f0, %f4, %a1; fma.rn.f32 %a1, %f1, %f5, %a1;
    fma.rn.f32 %a1, %f2, %f6, %a1; fma.rn.f32 %a1, %f3, %f7, %a1;

    setp.le.u32 %p2, %r2, 2; @%p2 bra L_F16W_NEXT;
    add.u64 %rd7, %rd7, %rd10; ld.global.nc.v4.f32 {%f4, %f5, %f6, %f7}, [%rd7];
    fma.rn.f32 %a2, %f0, %f4, %a2; fma.rn.f32 %a2, %f1, %f5, %a2;
    fma.rn.f32 %a2, %f2, %f6, %a2; fma.rn.f32 %a2, %f3, %f7, %a2;

    setp.le.u32 %p2, %r2, 3; @%p2 bra L_F16W_NEXT;
    add.u64 %rd7, %rd7, %rd10; ld.global.nc.v4.f32 {%f4, %f5, %f6, %f7}, [%rd7];
    fma.rn.f32 %a3, %f0, %f4, %a3; fma.rn.f32 %a3, %f1, %f5, %a3;
    fma.rn.f32 %a3, %f2, %f6, %a3; fma.rn.f32 %a3, %f3, %f7, %a3;

    setp.le.u32 %p2, %r2, 4; @%p2 bra L_F16W_NEXT;
    add.u64 %rd7, %rd7, %rd10; ld.global.nc.v4.f32 {%f4, %f5, %f6, %f7}, [%rd7];
    fma.rn.f32 %a4, %f0, %f4, %a4; fma.rn.f32 %a4, %f1, %f5, %a4;
    fma.rn.f32 %a4, %f2, %f6, %a4; fma.rn.f32 %a4, %f3, %f7, %a4;

    setp.le.u32 %p2, %r2, 5; @%p2 bra L_F16W_NEXT;
    add.u64 %rd7, %rd7, %rd10; ld.global.nc.v4.f32 {%f4, %f5, %f6, %f7}, [%rd7];
    fma.rn.f32 %a5, %f0, %f4, %a5; fma.rn.f32 %a5, %f1, %f5, %a5;
    fma.rn.f32 %a5, %f2, %f6, %a5; fma.rn.f32 %a5, %f3, %f7, %a5;

    setp.le.u32 %p2, %r2, 6; @%p2 bra L_F16W_NEXT;
    add.u64 %rd7, %rd7, %rd10; ld.global.nc.v4.f32 {%f4, %f5, %f6, %f7}, [%rd7];
    fma.rn.f32 %a6, %f0, %f4, %a6; fma.rn.f32 %a6, %f1, %f5, %a6;
    fma.rn.f32 %a6, %f2, %f6, %a6; fma.rn.f32 %a6, %f3, %f7, %a6;

    setp.le.u32 %p2, %r2, 7; @%p2 bra L_F16W_NEXT;
    add.u64 %rd7, %rd7, %rd10; ld.global.nc.v4.f32 {%f4, %f5, %f6, %f7}, [%rd7];
    fma.rn.f32 %a7, %f0, %f4, %a7; fma.rn.f32 %a7, %f1, %f5, %a7;
    fma.rn.f32 %a7, %f2, %f6, %a7; fma.rn.f32 %a7, %f3, %f7, %a7;

L_F16W_NEXT:
    add.u32 %r8, %r8, 1024;
    bra L_F16W_LOOP;

L_F16W_RED:
    mov.u64 %rd8, s_red;
    shl.b32 %r9, %r5, 5;             // warp * 32 bytes
    cvt.u64.u32 %rd9, %r9;
    add.u64 %rd8, %rd8, %rd9;
    setp.eq.u32 %p3, %r6, 0;

    shfl.sync.bfly.b32 %f8, %a0, 16, 0x1f, 0xffffffff; add.f32 %a0, %a0, %f8;
    shfl.sync.bfly.b32 %f8, %a0,  8, 0x1f, 0xffffffff; add.f32 %a0, %a0, %f8;
    shfl.sync.bfly.b32 %f8, %a0,  4, 0x1f, 0xffffffff; add.f32 %a0, %a0, %f8;
    shfl.sync.bfly.b32 %f8, %a0,  2, 0x1f, 0xffffffff; add.f32 %a0, %a0, %f8;
    shfl.sync.bfly.b32 %f8, %a0,  1, 0x1f, 0xffffffff; add.f32 %a0, %a0, %f8;
    @%p3 st.shared.f32 [%rd8 + 0], %a0;

    setp.le.u32 %p2, %r2, 1; @%p2 bra L_F16W_SYNC;
    shfl.sync.bfly.b32 %f8, %a1, 16, 0x1f, 0xffffffff; add.f32 %a1, %a1, %f8;
    shfl.sync.bfly.b32 %f8, %a1,  8, 0x1f, 0xffffffff; add.f32 %a1, %a1, %f8;
    shfl.sync.bfly.b32 %f8, %a1,  4, 0x1f, 0xffffffff; add.f32 %a1, %a1, %f8;
    shfl.sync.bfly.b32 %f8, %a1,  2, 0x1f, 0xffffffff; add.f32 %a1, %a1, %f8;
    shfl.sync.bfly.b32 %f8, %a1,  1, 0x1f, 0xffffffff; add.f32 %a1, %a1, %f8;
    @%p3 st.shared.f32 [%rd8 + 4], %a1;

    setp.le.u32 %p2, %r2, 2; @%p2 bra L_F16W_SYNC;
    shfl.sync.bfly.b32 %f8, %a2, 16, 0x1f, 0xffffffff; add.f32 %a2, %a2, %f8;
    shfl.sync.bfly.b32 %f8, %a2,  8, 0x1f, 0xffffffff; add.f32 %a2, %a2, %f8;
    shfl.sync.bfly.b32 %f8, %a2,  4, 0x1f, 0xffffffff; add.f32 %a2, %a2, %f8;
    shfl.sync.bfly.b32 %f8, %a2,  2, 0x1f, 0xffffffff; add.f32 %a2, %a2, %f8;
    shfl.sync.bfly.b32 %f8, %a2,  1, 0x1f, 0xffffffff; add.f32 %a2, %a2, %f8;
    @%p3 st.shared.f32 [%rd8 + 8], %a2;

    setp.le.u32 %p2, %r2, 3; @%p2 bra L_F16W_SYNC;
    shfl.sync.bfly.b32 %f8, %a3, 16, 0x1f, 0xffffffff; add.f32 %a3, %a3, %f8;
    shfl.sync.bfly.b32 %f8, %a3,  8, 0x1f, 0xffffffff; add.f32 %a3, %a3, %f8;
    shfl.sync.bfly.b32 %f8, %a3,  4, 0x1f, 0xffffffff; add.f32 %a3, %a3, %f8;
    shfl.sync.bfly.b32 %f8, %a3,  2, 0x1f, 0xffffffff; add.f32 %a3, %a3, %f8;
    shfl.sync.bfly.b32 %f8, %a3,  1, 0x1f, 0xffffffff; add.f32 %a3, %a3, %f8;
    @%p3 st.shared.f32 [%rd8 + 12], %a3;

    setp.le.u32 %p2, %r2, 4; @%p2 bra L_F16W_SYNC;
    shfl.sync.bfly.b32 %f8, %a4, 16, 0x1f, 0xffffffff; add.f32 %a4, %a4, %f8;
    shfl.sync.bfly.b32 %f8, %a4,  8, 0x1f, 0xffffffff; add.f32 %a4, %a4, %f8;
    shfl.sync.bfly.b32 %f8, %a4,  4, 0x1f, 0xffffffff; add.f32 %a4, %a4, %f8;
    shfl.sync.bfly.b32 %f8, %a4,  2, 0x1f, 0xffffffff; add.f32 %a4, %a4, %f8;
    shfl.sync.bfly.b32 %f8, %a4,  1, 0x1f, 0xffffffff; add.f32 %a4, %a4, %f8;
    @%p3 st.shared.f32 [%rd8 + 16], %a4;

    setp.le.u32 %p2, %r2, 5; @%p2 bra L_F16W_SYNC;
    shfl.sync.bfly.b32 %f8, %a5, 16, 0x1f, 0xffffffff; add.f32 %a5, %a5, %f8;
    shfl.sync.bfly.b32 %f8, %a5,  8, 0x1f, 0xffffffff; add.f32 %a5, %a5, %f8;
    shfl.sync.bfly.b32 %f8, %a5,  4, 0x1f, 0xffffffff; add.f32 %a5, %a5, %f8;
    shfl.sync.bfly.b32 %f8, %a5,  2, 0x1f, 0xffffffff; add.f32 %a5, %a5, %f8;
    shfl.sync.bfly.b32 %f8, %a5,  1, 0x1f, 0xffffffff; add.f32 %a5, %a5, %f8;
    @%p3 st.shared.f32 [%rd8 + 20], %a5;

    setp.le.u32 %p2, %r2, 6; @%p2 bra L_F16W_SYNC;
    shfl.sync.bfly.b32 %f8, %a6, 16, 0x1f, 0xffffffff; add.f32 %a6, %a6, %f8;
    shfl.sync.bfly.b32 %f8, %a6,  8, 0x1f, 0xffffffff; add.f32 %a6, %a6, %f8;
    shfl.sync.bfly.b32 %f8, %a6,  4, 0x1f, 0xffffffff; add.f32 %a6, %a6, %f8;
    shfl.sync.bfly.b32 %f8, %a6,  2, 0x1f, 0xffffffff; add.f32 %a6, %a6, %f8;
    shfl.sync.bfly.b32 %f8, %a6,  1, 0x1f, 0xffffffff; add.f32 %a6, %a6, %f8;
    @%p3 st.shared.f32 [%rd8 + 24], %a6;

    setp.le.u32 %p2, %r2, 7; @%p2 bra L_F16W_SYNC;
    shfl.sync.bfly.b32 %f8, %a7, 16, 0x1f, 0xffffffff; add.f32 %a7, %a7, %f8;
    shfl.sync.bfly.b32 %f8, %a7,  8, 0x1f, 0xffffffff; add.f32 %a7, %a7, %f8;
    shfl.sync.bfly.b32 %f8, %a7,  4, 0x1f, 0xffffffff; add.f32 %a7, %a7, %f8;
    shfl.sync.bfly.b32 %f8, %a7,  2, 0x1f, 0xffffffff; add.f32 %a7, %a7, %f8;
    shfl.sync.bfly.b32 %f8, %a7,  1, 0x1f, 0xffffffff; add.f32 %a7, %a7, %f8;
    @%p3 st.shared.f32 [%rd8 + 28], %a7;

L_F16W_SYNC:
    bar.sync 0;
    setp.ge.u32 %p1, %r4, %r2;       // tid < batch_m
    @%p1 bra L_F16W_EX;

    mov.u64 %rd8, s_red;
    cvt.u64.u32 %rd9, %r4; shl.b64 %rd9, %rd9, 2;
    add.u64 %rd8, %rd8, %rd9;
    ld.shared.f32 %f8,  [%rd8 +   0];
    ld.shared.f32 %f9,  [%rd8 +  32];
    ld.shared.f32 %f10, [%rd8 +  64];
    ld.shared.f32 %f11, [%rd8 +  96];
    add.f32 %f8, %f8, %f9;
    add.f32 %f10, %f10, %f11;
    add.f32 %f8, %f8, %f10;
    ld.shared.f32 %f12, [%rd8 + 128];
    ld.shared.f32 %f13, [%rd8 + 160];
    ld.shared.f32 %f14, [%rd8 + 192];
    ld.shared.f32 %f15, [%rd8 + 224];
    add.f32 %f12, %f12, %f13;
    add.f32 %f14, %f14, %f15;
    add.f32 %f12, %f12, %f14;
    add.f32 %f8, %f8, %f12;

    mad.lo.u32 %r10, %r4, %r0, %r3;  // m * rows + row
    cvt.u64.u32 %rd12, %r10; shl.b64 %rd12, %rd12, 2;
    add.u64 %rd12, %rd2, %rd12;
    st.global.f32 [%rd12], %f8;
L_F16W_EX:
    ret;
}

// ============================================================================
// 32. q8_gemm_batch_f32: Per-Row Symmetric INT8 Quantized Batched GEMM!
//     y[m, row] = scale[row] * sum_k int8(W[row, k]) * x[m, k]
//     Cuts router `gate_w` (43 layers) & `markov_head` VRAM in HALF (-114 MB!)
//     and doubles DRAM throughput! grid_x = ceil(rows/4), block_x = 128, cols % 4 == 0, 1 <= M <= 8
// ============================================================================
.visible .entry q8_gemm_batch_f32(
    .param .u64 p_w_i8,
    .param .u64 p_scale_f32,
    .param .u64 p_x_f32,
    .param .u64 p_y_f32,
    .param .u32 p_rows,
    .param .u32 p_cols,
    .param .u32 p_batch_m
)
{
    .reg .pred %p<4>;
    .reg .s32 %s<4>;
    .reg .u32 %r<16>;
    .reg .u64 %rd<16>;
    .reg .f32 %f<12>;
    .reg .f32 %a<8>;

    ld.param.u64 %rd0, [p_w_i8];
    ld.param.u64 %rd1, [p_scale_f32];
    ld.param.u64 %rd2, [p_x_f32];
    ld.param.u64 %rd3, [p_y_f32];
    ld.param.u32 %r0, [p_rows];
    ld.param.u32 %r1, [p_cols];
    ld.param.u32 %r2, [p_batch_m];

    mov.u32 %r3, %ctaid.x;
    mov.u32 %r4, %tid.x;
    shr.u32 %r5, %r4, 5;             // warp 0..3
    and.b32 %r6, %r4, 31;            // lane 0..31
    shl.b32 %r7, %r3, 2;
    add.u32 %r7, %r7, %r5;           // row = cta*4 + warp
    setp.ge.u32 %p0, %r7, %r0;
    @%p0 bra L_Q8B_EX;

    mul.wide.u32 %rd4, %r7, %r1;
    add.u64 %rd4, %rd0, %rd4;        // w_row (i8 byte ptr)
    cvt.u64.u32 %rd10, %r1; shl.b64 %rd10, %rd10, 2; // x_stride = cols * 4

    mov.f32 %a0, 0.0; mov.f32 %a1, 0.0; mov.f32 %a2, 0.0; mov.f32 %a3, 0.0;
    mov.f32 %a4, 0.0; mov.f32 %a5, 0.0; mov.f32 %a6, 0.0; mov.f32 %a7, 0.0;

    shl.b32 %r8, %r6, 2;             // k = lane * 4
L_Q8B_LOOP:
    setp.ge.u32 %p1, %r8, %r1;
    @%p1 bra L_Q8B_RED;
    cvt.u64.u32 %rd5, %r8;
    add.u64 %rd6, %rd4, %rd5;
    ld.global.nc.u32 %r11, [%rd6];

    bfe.s32 %s0, %r11,  0, 8; cvt.rn.f32.s32 %f0, %s0;
    bfe.s32 %s1, %r11,  8, 8; cvt.rn.f32.s32 %f1, %s1;
    bfe.s32 %s2, %r11, 16, 8; cvt.rn.f32.s32 %f2, %s2;
    bfe.s32 %s3, %r11, 24, 8; cvt.rn.f32.s32 %f3, %s3;

    shl.b64 %rd7, %rd5, 2; add.u64 %rd7, %rd2, %rd7;
    ld.global.nc.v4.f32 {%f4, %f5, %f6, %f7}, [%rd7];
    fma.rn.f32 %a0, %f0, %f4, %a0; fma.rn.f32 %a0, %f1, %f5, %a0;
    fma.rn.f32 %a0, %f2, %f6, %a0; fma.rn.f32 %a0, %f3, %f7, %a0;

    setp.le.u32 %p2, %r2, 1; @%p2 bra L_Q8B_NEXT;
    add.u64 %rd7, %rd7, %rd10; ld.global.nc.v4.f32 {%f4, %f5, %f6, %f7}, [%rd7];
    fma.rn.f32 %a1, %f0, %f4, %a1; fma.rn.f32 %a1, %f1, %f5, %a1;
    fma.rn.f32 %a1, %f2, %f6, %a1; fma.rn.f32 %a1, %f3, %f7, %a1;

    setp.le.u32 %p2, %r2, 2; @%p2 bra L_Q8B_NEXT;
    add.u64 %rd7, %rd7, %rd10; ld.global.nc.v4.f32 {%f4, %f5, %f6, %f7}, [%rd7];
    fma.rn.f32 %a2, %f0, %f4, %a2; fma.rn.f32 %a2, %f1, %f5, %a2;
    fma.rn.f32 %a2, %f2, %f6, %a2; fma.rn.f32 %a2, %f3, %f7, %a2;

    setp.le.u32 %p2, %r2, 3; @%p2 bra L_Q8B_NEXT;
    add.u64 %rd7, %rd7, %rd10; ld.global.nc.v4.f32 {%f4, %f5, %f6, %f7}, [%rd7];
    fma.rn.f32 %a3, %f0, %f4, %a3; fma.rn.f32 %a3, %f1, %f5, %a3;
    fma.rn.f32 %a3, %f2, %f6, %a3; fma.rn.f32 %a3, %f3, %f7, %a3;

    setp.le.u32 %p2, %r2, 4; @%p2 bra L_Q8B_NEXT;
    add.u64 %rd7, %rd7, %rd10; ld.global.nc.v4.f32 {%f4, %f5, %f6, %f7}, [%rd7];
    fma.rn.f32 %a4, %f0, %f4, %a4; fma.rn.f32 %a4, %f1, %f5, %a4;
    fma.rn.f32 %a4, %f2, %f6, %a4; fma.rn.f32 %a4, %f3, %f7, %a4;

    setp.le.u32 %p2, %r2, 5; @%p2 bra L_Q8B_NEXT;
    add.u64 %rd7, %rd7, %rd10; ld.global.nc.v4.f32 {%f4, %f5, %f6, %f7}, [%rd7];
    fma.rn.f32 %a5, %f0, %f4, %a5; fma.rn.f32 %a5, %f1, %f5, %a5;
    fma.rn.f32 %a5, %f2, %f6, %a5; fma.rn.f32 %a5, %f3, %f7, %a5;

    setp.le.u32 %p2, %r2, 6; @%p2 bra L_Q8B_NEXT;
    add.u64 %rd7, %rd7, %rd10; ld.global.nc.v4.f32 {%f4, %f5, %f6, %f7}, [%rd7];
    fma.rn.f32 %a6, %f0, %f4, %a6; fma.rn.f32 %a6, %f1, %f5, %a6;
    fma.rn.f32 %a6, %f2, %f6, %a6; fma.rn.f32 %a6, %f3, %f7, %a6;

    setp.le.u32 %p2, %r2, 7; @%p2 bra L_Q8B_NEXT;
    add.u64 %rd7, %rd7, %rd10; ld.global.nc.v4.f32 {%f4, %f5, %f6, %f7}, [%rd7];
    fma.rn.f32 %a7, %f0, %f4, %a7; fma.rn.f32 %a7, %f1, %f5, %a7;
    fma.rn.f32 %a7, %f2, %f6, %a7; fma.rn.f32 %a7, %f3, %f7, %a7;

L_Q8B_NEXT:
    add.u32 %r8, %r8, 128;
    bra L_Q8B_LOOP;

L_Q8B_RED:
    cvt.u64.u32 %rd8, %r7; shl.b64 %rd8, %rd8, 2;
    add.u64 %rd9, %rd1, %rd8;
    ld.global.nc.f32 %f9, [%rd9];    // scale[row]
    cvt.u64.u32 %rd11, %r0; shl.b64 %rd11, %rd11, 2; // y_stride = rows * 4
    add.u64 %rd12, %rd3, %rd8;       // &y[0, row]
    setp.eq.u32 %p3, %r6, 0;

    shfl.sync.bfly.b32 %f8, %a0, 16, 0x1f, 0xffffffff; add.f32 %a0, %a0, %f8;
    shfl.sync.bfly.b32 %f8, %a0,  8, 0x1f, 0xffffffff; add.f32 %a0, %a0, %f8;
    shfl.sync.bfly.b32 %f8, %a0,  4, 0x1f, 0xffffffff; add.f32 %a0, %a0, %f8;
    shfl.sync.bfly.b32 %f8, %a0,  2, 0x1f, 0xffffffff; add.f32 %a0, %a0, %f8;
    shfl.sync.bfly.b32 %f8, %a0,  1, 0x1f, 0xffffffff; add.f32 %a0, %a0, %f8;
    mul.f32 %a0, %a0, %f9;
    @%p3 st.global.f32 [%rd12], %a0;

    setp.le.u32 %p2, %r2, 1; @%p2 bra L_Q8B_EX;
    shfl.sync.bfly.b32 %f8, %a1, 16, 0x1f, 0xffffffff; add.f32 %a1, %a1, %f8;
    shfl.sync.bfly.b32 %f8, %a1,  8, 0x1f, 0xffffffff; add.f32 %a1, %a1, %f8;
    shfl.sync.bfly.b32 %f8, %a1,  4, 0x1f, 0xffffffff; add.f32 %a1, %a1, %f8;
    shfl.sync.bfly.b32 %f8, %a1,  2, 0x1f, 0xffffffff; add.f32 %a1, %a1, %f8;
    shfl.sync.bfly.b32 %f8, %a1,  1, 0x1f, 0xffffffff; add.f32 %a1, %a1, %f8;
    mul.f32 %a1, %a1, %f9; add.u64 %rd12, %rd12, %rd11;
    @%p3 st.global.f32 [%rd12], %a1;

    setp.le.u32 %p2, %r2, 2; @%p2 bra L_Q8B_EX;
    shfl.sync.bfly.b32 %f8, %a2, 16, 0x1f, 0xffffffff; add.f32 %a2, %a2, %f8;
    shfl.sync.bfly.b32 %f8, %a2,  8, 0x1f, 0xffffffff; add.f32 %a2, %a2, %f8;
    shfl.sync.bfly.b32 %f8, %a2,  4, 0x1f, 0xffffffff; add.f32 %a2, %a2, %f8;
    shfl.sync.bfly.b32 %f8, %a2,  2, 0x1f, 0xffffffff; add.f32 %a2, %a2, %f8;
    shfl.sync.bfly.b32 %f8, %a2,  1, 0x1f, 0xffffffff; add.f32 %a2, %a2, %f8;
    mul.f32 %a2, %a2, %f9; add.u64 %rd12, %rd12, %rd11;
    @%p3 st.global.f32 [%rd12], %a2;

    setp.le.u32 %p2, %r2, 3; @%p2 bra L_Q8B_EX;
    shfl.sync.bfly.b32 %f8, %a3, 16, 0x1f, 0xffffffff; add.f32 %a3, %a3, %f8;
    shfl.sync.bfly.b32 %f8, %a3,  8, 0x1f, 0xffffffff; add.f32 %a3, %a3, %f8;
    shfl.sync.bfly.b32 %f8, %a3,  4, 0x1f, 0xffffffff; add.f32 %a3, %a3, %f8;
    shfl.sync.bfly.b32 %f8, %a3,  2, 0x1f, 0xffffffff; add.f32 %a3, %a3, %f8;
    shfl.sync.bfly.b32 %f8, %a3,  1, 0x1f, 0xffffffff; add.f32 %a3, %a3, %f8;
    mul.f32 %a3, %a3, %f9; add.u64 %rd12, %rd12, %rd11;
    @%p3 st.global.f32 [%rd12], %a3;

    setp.le.u32 %p2, %r2, 4; @%p2 bra L_Q8B_EX;
    shfl.sync.bfly.b32 %f8, %a4, 16, 0x1f, 0xffffffff; add.f32 %a4, %a4, %f8;
    shfl.sync.bfly.b32 %f8, %a4,  8, 0x1f, 0xffffffff; add.f32 %a4, %a4, %f8;
    shfl.sync.bfly.b32 %f8, %a4,  4, 0x1f, 0xffffffff; add.f32 %a4, %a4, %f8;
    shfl.sync.bfly.b32 %f8, %a4,  2, 0x1f, 0xffffffff; add.f32 %a4, %a4, %f8;
    shfl.sync.bfly.b32 %f8, %a4,  1, 0x1f, 0xffffffff; add.f32 %a4, %a4, %f8;
    mul.f32 %a4, %a4, %f9; add.u64 %rd12, %rd12, %rd11;
    @%p3 st.global.f32 [%rd12], %a4;

    setp.le.u32 %p2, %r2, 5; @%p2 bra L_Q8B_EX;
    shfl.sync.bfly.b32 %f8, %a5, 16, 0x1f, 0xffffffff; add.f32 %a5, %a5, %f8;
    shfl.sync.bfly.b32 %f8, %a5,  8, 0x1f, 0xffffffff; add.f32 %a5, %a5, %f8;
    shfl.sync.bfly.b32 %f8, %a5,  4, 0x1f, 0xffffffff; add.f32 %a5, %a5, %f8;
    shfl.sync.bfly.b32 %f8, %a5,  2, 0x1f, 0xffffffff; add.f32 %a5, %a5, %f8;
    shfl.sync.bfly.b32 %f8, %a5,  1, 0x1f, 0xffffffff; add.f32 %a5, %a5, %f8;
    mul.f32 %a5, %a5, %f9; add.u64 %rd12, %rd12, %rd11;
    @%p3 st.global.f32 [%rd12], %a5;

    setp.le.u32 %p2, %r2, 6; @%p2 bra L_Q8B_EX;
    shfl.sync.bfly.b32 %f8, %a6, 16, 0x1f, 0xffffffff; add.f32 %a6, %a6, %f8;
    shfl.sync.bfly.b32 %f8, %a6,  8, 0x1f, 0xffffffff; add.f32 %a6, %a6, %f8;
    shfl.sync.bfly.b32 %f8, %a6,  4, 0x1f, 0xffffffff; add.f32 %a6, %a6, %f8;
    shfl.sync.bfly.b32 %f8, %a6,  2, 0x1f, 0xffffffff; add.f32 %a6, %a6, %f8;
    shfl.sync.bfly.b32 %f8, %a6,  1, 0x1f, 0xffffffff; add.f32 %a6, %a6, %f8;
    mul.f32 %a6, %a6, %f9; add.u64 %rd12, %rd12, %rd11;
    @%p3 st.global.f32 [%rd12], %a6;

    setp.le.u32 %p2, %r2, 7; @%p2 bra L_Q8B_EX;
    shfl.sync.bfly.b32 %f8, %a7, 16, 0x1f, 0xffffffff; add.f32 %a7, %a7, %f8;
    shfl.sync.bfly.b32 %f8, %a7,  8, 0x1f, 0xffffffff; add.f32 %a7, %a7, %f8;
    shfl.sync.bfly.b32 %f8, %a7,  4, 0x1f, 0xffffffff; add.f32 %a7, %a7, %f8;
    shfl.sync.bfly.b32 %f8, %a7,  2, 0x1f, 0xffffffff; add.f32 %a7, %a7, %f8;
    shfl.sync.bfly.b32 %f8, %a7,  1, 0x1f, 0xffffffff; add.f32 %a7, %a7, %f8;
    mul.f32 %a7, %a7, %f9; add.u64 %rd12, %rd12, %rd11;
    @%p3 st.global.f32 [%rd12], %a7;

L_Q8B_EX:
    ret;
}

// ============================================================================
// 33. dsv41_kv_had128_rmsnorm_rope_store_f32: QUAD-FUSED `wkv` Epilogue!
//     Fuses: H_128(y_rot)*svh + RMSNorm(kv_norm) + Forward RoPE(last 64) + Ring KV Scatter Store!
//     Replaces 4 separate launches + 1 DtoD copy across all 43 layers (-172 launches/pass!)
//     grid_x = batch_m, block_x = 128 (4 warps x 32 lanes x 4 floats = 512 head_dim!)
// ============================================================================
.visible .entry dsv41_kv_had128_rmsnorm_rope_store_f32(
    .param .u64 p_in_rot,
    .param .u64 p_svh_f16,
    .param .u64 p_norm_w,
    .param .u64 p_kv_out,
    .param .u64 p_ring_kv,
    .param .u64 p_cos,
    .param .u64 p_sin,
    .param .u64 p_ubo,
    .param .u32 p_base_pos,
    .param .u32 p_ring_size,
    .param .f32 p_eps
)
{
    .shared .align 4 .f32 s_warp[4];
    .reg .pred %p<5>;
    .reg .u16 %rs<4>;
    .reg .f16 %h<4>;
    .reg .u32 %r<16>;
    .reg .u64 %rd<18>;
    .reg .f32 %f<20>;

    ld.param.u64 %rd0, [p_in_rot];
    ld.param.u64 %rd1, [p_svh_f16];
    ld.param.u64 %rd2, [p_norm_w];
    ld.param.u64 %rd3, [p_kv_out];
    ld.param.u64 %rd4, [p_ring_kv];
    ld.param.u64 %rd5, [p_cos];
    ld.param.u64 %rd6, [p_sin];
    ld.param.u64 %rd7, [p_ubo];
    ld.param.u32 %r0,  [p_base_pos];
    ld.param.u32 %r1,  [p_ring_size];
    ld.param.f32 %f19, [p_eps];

    setp.ne.u64 %p0, %rd7, 0;
    @%p0 ld.global.nc.u32 %r0, [%rd7];

    mov.u32 %r2, %ctaid.x;           // m
    mov.u32 %r3, %tid.x;             // 0..127
    shr.u32 %r4, %r3, 5;             // warp 0..3
    and.b32 %r5, %r3, 31;            // lane 0..31
    shl.b32 %r6, %r3, 2;             // d = tid * 4 (0..508)

    // elem = m * 512 + d
    shl.b32 %r7, %r2, 9;
    add.u32 %r7, %r7, %r6;
    cvt.u64.u32 %rd8, %r7; shl.b64 %rd8, %rd8, 2;
    add.u64 %rd9,  %rd0, %rd8;       // &in_rot[m, d]
    add.u64 %rd10, %rd3, %rd8;       // &kv_out[m, d]

    cvt.u64.u32 %rd11, %r6; shl.b64 %rd12, %rd11, 1; add.u64 %rd12, %rd1, %rd12; // &svh[d]
    shl.b64 %rd13, %rd11, 2; add.u64 %rd13, %rd2, %rd13;                         // &norm_w[d]

    ld.global.nc.v4.f32 {%f0, %f1, %f2, %f3}, [%rd9];
    ld.global.nc.v2.u32 {%r8, %r9}, [%rd12];

    // 7-stage H_128 within each 32-lane warp
    add.f32 %f8,  %f0, %f1; sub.f32 %f9,  %f0, %f1;
    add.f32 %f10, %f2, %f3; sub.f32 %f11, %f2, %f3;
    add.f32 %f0, %f8, %f10; add.f32 %f1, %f9, %f11;
    sub.f32 %f2, %f8, %f10; sub.f32 %f3, %f9, %f11;

    shfl.sync.bfly.b32 %f12, %f0,  1, 0x1f, 0xffffffff; shfl.sync.bfly.b32 %f13, %f1,  1, 0x1f, 0xffffffff;
    shfl.sync.bfly.b32 %f14, %f2,  1, 0x1f, 0xffffffff; shfl.sync.bfly.b32 %f15, %f3,  1, 0x1f, 0xffffffff;
    and.b32 %r10, %r5, 1; setp.ne.u32 %p1, %r10, 0;
    @%p1 neg.f32 %f0, %f0; @%p1 neg.f32 %f1, %f1; @%p1 neg.f32 %f2, %f2; @%p1 neg.f32 %f3, %f3;
    add.f32 %f0, %f0, %f12; add.f32 %f1, %f1, %f13; add.f32 %f2, %f2, %f14; add.f32 %f3, %f3, %f15;

    shfl.sync.bfly.b32 %f12, %f0,  2, 0x1f, 0xffffffff; shfl.sync.bfly.b32 %f13, %f1,  2, 0x1f, 0xffffffff;
    shfl.sync.bfly.b32 %f14, %f2,  2, 0x1f, 0xffffffff; shfl.sync.bfly.b32 %f15, %f3,  2, 0x1f, 0xffffffff;
    and.b32 %r10, %r5, 2; setp.ne.u32 %p1, %r10, 0;
    @%p1 neg.f32 %f0, %f0; @%p1 neg.f32 %f1, %f1; @%p1 neg.f32 %f2, %f2; @%p1 neg.f32 %f3, %f3;
    add.f32 %f0, %f0, %f12; add.f32 %f1, %f1, %f13; add.f32 %f2, %f2, %f14; add.f32 %f3, %f3, %f15;

    shfl.sync.bfly.b32 %f12, %f0,  4, 0x1f, 0xffffffff; shfl.sync.bfly.b32 %f13, %f1,  4, 0x1f, 0xffffffff;
    shfl.sync.bfly.b32 %f14, %f2,  4, 0x1f, 0xffffffff; shfl.sync.bfly.b32 %f15, %f3,  4, 0x1f, 0xffffffff;
    and.b32 %r10, %r5, 4; setp.ne.u32 %p1, %r10, 0;
    @%p1 neg.f32 %f0, %f0; @%p1 neg.f32 %f1, %f1; @%p1 neg.f32 %f2, %f2; @%p1 neg.f32 %f3, %f3;
    add.f32 %f0, %f0, %f12; add.f32 %f1, %f1, %f13; add.f32 %f2, %f2, %f14; add.f32 %f3, %f3, %f15;

    shfl.sync.bfly.b32 %f12, %f0,  8, 0x1f, 0xffffffff; shfl.sync.bfly.b32 %f13, %f1,  8, 0x1f, 0xffffffff;
    shfl.sync.bfly.b32 %f14, %f2,  8, 0x1f, 0xffffffff; shfl.sync.bfly.b32 %f15, %f3,  8, 0x1f, 0xffffffff;
    and.b32 %r10, %r5, 8; setp.ne.u32 %p1, %r10, 0;
    @%p1 neg.f32 %f0, %f0; @%p1 neg.f32 %f1, %f1; @%p1 neg.f32 %f2, %f2; @%p1 neg.f32 %f3, %f3;
    add.f32 %f0, %f0, %f12; add.f32 %f1, %f1, %f13; add.f32 %f2, %f2, %f14; add.f32 %f3, %f3, %f15;

    shfl.sync.bfly.b32 %f12, %f0, 16, 0x1f, 0xffffffff; shfl.sync.bfly.b32 %f13, %f1, 16, 0x1f, 0xffffffff;
    shfl.sync.bfly.b32 %f14, %f2, 16, 0x1f, 0xffffffff; shfl.sync.bfly.b32 %f15, %f3, 16, 0x1f, 0xffffffff;
    and.b32 %r10, %r5, 16; setp.ne.u32 %p1, %r10, 0;
    @%p1 neg.f32 %f0, %f0; @%p1 neg.f32 %f1, %f1; @%p1 neg.f32 %f2, %f2; @%p1 neg.f32 %f3, %f3;
    add.f32 %f0, %f0, %f12; add.f32 %f1, %f1, %f13; add.f32 %f2, %f2, %f14; add.f32 %f3, %f3, %f15;

    cvt.u16.u32 %rs0, %r8; shr.u32 %r11, %r8, 16; cvt.u16.u32 %rs1, %r11;
    cvt.u16.u32 %rs2, %r9; shr.u32 %r12, %r9, 16; cvt.u16.u32 %rs3, %r12;
    mov.b16 %h0, %rs0; cvt.f32.f16 %f4, %h0;
    mov.b16 %h1, %rs1; cvt.f32.f16 %f5, %h1;
    mov.b16 %h2, %rs2; cvt.f32.f16 %f6, %h2;
    mov.b16 %h3, %rs3; cvt.f32.f16 %f7, %h3;
    mul.f32 %f0, %f0, 0f3DB504F3; mul.f32 %f0, %f0, %f4;
    mul.f32 %f1, %f1, 0f3DB504F3; mul.f32 %f1, %f1, %f5;
    mul.f32 %f2, %f2, 0f3DB504F3; mul.f32 %f2, %f2, %f6;
    mul.f32 %f3, %f3, 0f3DB504F3; mul.f32 %f3, %f3, %f7;

    // RMSNorm across all 512 dims (4 warps)
    mul.f32 %f16, %f0, %f0;
    fma.rn.f32 %f16, %f1, %f1, %f16;
    fma.rn.f32 %f16, %f2, %f2, %f16;
    fma.rn.f32 %f16, %f3, %f3, %f16;
    shfl.sync.bfly.b32 %f17, %f16, 16, 0x1f, 0xffffffff; add.f32 %f16, %f16, %f17;
    shfl.sync.bfly.b32 %f17, %f16,  8, 0x1f, 0xffffffff; add.f32 %f16, %f16, %f17;
    shfl.sync.bfly.b32 %f17, %f16,  4, 0x1f, 0xffffffff; add.f32 %f16, %f16, %f17;
    shfl.sync.bfly.b32 %f17, %f16,  2, 0x1f, 0xffffffff; add.f32 %f16, %f16, %f17;
    shfl.sync.bfly.b32 %f17, %f16,  1, 0x1f, 0xffffffff; add.f32 %f16, %f16, %f17;
    setp.eq.u32 %p2, %r5, 0;
    mov.u64 %rd14, s_warp; cvt.u64.u32 %rd15, %r4; shl.b64 %rd15, %rd15, 2; add.u64 %rd14, %rd14, %rd15;
    @%p2 st.shared.f32 [%rd14], %f16;
    bar.sync 0;

    ld.shared.f32 %f16, [s_warp +  0];
    ld.shared.f32 %f17, [s_warp +  4]; add.f32 %f16, %f16, %f17;
    ld.shared.f32 %f17, [s_warp +  8]; add.f32 %f16, %f16, %f17;
    ld.shared.f32 %f17, [s_warp + 12]; add.f32 %f16, %f16, %f17;
    fma.rn.f32 %f16, %f16, 0f3B000000, %f19; // sum_sq * (1/512) + eps
    rsqrt.approx.f32 %f16, %f16;

    ld.global.nc.v4.f32 {%f4, %f5, %f6, %f7}, [%rd13];
    mul.f32 %f0, %f0, %f16; mul.f32 %f0, %f0, %f4;
    mul.f32 %f1, %f1, %f16; mul.f32 %f1, %f1, %f5;
    mul.f32 %f2, %f2, %f16; mul.f32 %f2, %f2, %f6;
    mul.f32 %f3, %f3, %f16; mul.f32 %f3, %f3, %f7;

    // Forward RoPE on tail 64 dims: tid >= 112 owns dims 448..511 (2 adjacent pairs per thread!)
    setp.ne.u64 %p3, %rd5, 0;
    setp.ge.u32 %p4, %r3, 112;
    and.pred %p3, %p3, %p4;
    @!%p3 bra L_KVF_STORE;

    add.u32 %r13, %r0, %r2;          // pos = base_pos + m
    shl.b32 %r13, %r13, 5;           // pos * 32
    sub.u32 %r14, %r3, 112;
    shl.b32 %r14, %r14, 1;           // j0 = (tid - 112) * 2
    add.u32 %r13, %r13, %r14;
    cvt.u64.u32 %rd15, %r13; shl.b64 %rd15, %rd15, 2;
    add.u64 %rd16, %rd5, %rd15;
    add.u64 %rd17, %rd6, %rd15;
    ld.global.nc.v2.f32 {%f8,  %f9},  [%rd16]; // c0, c1
    ld.global.nc.v2.f32 {%f10, %f11}, [%rd17]; // s0, s1

    mul.f32 %f12, %f0, %f8;  mul.f32 %f13, %f1, %f10; sub.f32 %f12, %f12, %f13;
    mul.f32 %f14, %f0, %f10; fma.rn.f32 %f14, %f1, %f8, %f14;
    mov.f32 %f0, %f12; mov.f32 %f1, %f14;

    mul.f32 %f12, %f2, %f9;  mul.f32 %f13, %f3, %f11; sub.f32 %f12, %f12, %f13;
    mul.f32 %f14, %f2, %f11; fma.rn.f32 %f14, %f3, %f9, %f14;
    mov.f32 %f2, %f12; mov.f32 %f3, %f14;

L_KVF_STORE:
    st.global.v4.f32 [%rd10], {%f0, %f1, %f2, %f3};
    setp.eq.u64 %p3, %rd4, 0;
    @%p3 bra L_KVF_EX;
    add.u32 %r13, %r0, %r2;          // pos = base_pos + m
    rem.u32 %r14, %r13, %r1;         // slot = pos % ring_size
    shl.b32 %r15, %r14, 9;           // slot * 512
    add.u32 %r15, %r15, %r6;         // slot * 512 + d
    cvt.u64.u32 %rd16, %r15; shl.b64 %rd16, %rd16, 2;
    add.u64 %rd16, %rd4, %rd16;
    st.global.v4.f32 [%rd16], {%f0, %f1, %f2, %f3};

L_KVF_EX:
    ret;
}

// ============================================================================
// 34. exl3_had128_post_rmsnorm_f32: Fused Post-Hadamard + RMSNorm for `wq_a` (`1536` = 12 warps)!
//     Supports ANY `dim = 128 * W` where `1 <= W <= 32` (dim <= 4096).
//     grid_x = batch_m, block_x = (dim / 128) * 32.
// ============================================================================
.visible .entry exl3_had128_post_rmsnorm_f32(
    .param .u64 p_in_rot,
    .param .u64 p_svh_f16,
    .param .u64 p_norm_w,
    .param .u64 p_out,
    .param .u32 p_dim,
    .param .f32 p_eps
)
{
    .shared .align 4 .f32 s_warp[32];
    .reg .pred %p<3>;
    .reg .u16 %rs<4>;
    .reg .f16 %h<4>;
    .reg .u32 %r<16>;
    .reg .u64 %rd<16>;
    .reg .f32 %f<20>;

    ld.param.u64 %rd0, [p_in_rot];
    ld.param.u64 %rd1, [p_svh_f16];
    ld.param.u64 %rd2, [p_norm_w];
    ld.param.u64 %rd3, [p_out];
    ld.param.u32 %r0,  [p_dim];
    ld.param.f32 %f19, [p_eps];

    mov.u32 %r1, %ctaid.x;           // m
    mov.u32 %r2, %tid.x;
    shr.u32 %r3, %r2, 5;             // warp
    and.b32 %r4, %r2, 31;            // lane
    shr.u32 %r5, %r0, 7;             // num_warps = dim / 128
    shl.b32 %r6, %r2, 2;             // d = tid * 4

    mad.lo.u32 %r7, %r1, %r0, %r6;
    cvt.u64.u32 %rd4, %r7; shl.b64 %rd4, %rd4, 2;
    add.u64 %rd5, %rd0, %rd4;
    add.u64 %rd6, %rd3, %rd4;
    cvt.u64.u32 %rd7, %r6;
    shl.b64 %rd8, %rd7, 1; add.u64 %rd8, %rd1, %rd8;
    shl.b64 %rd9, %rd7, 2; add.u64 %rd9, %rd2, %rd9;

    ld.global.nc.v4.f32 {%f0, %f1, %f2, %f3}, [%rd5];
    ld.global.nc.v2.u32 {%r8, %r9}, [%rd8];

    add.f32 %f8,  %f0, %f1; sub.f32 %f9,  %f0, %f1;
    add.f32 %f10, %f2, %f3; sub.f32 %f11, %f2, %f3;
    add.f32 %f0, %f8, %f10; add.f32 %f1, %f9, %f11;
    sub.f32 %f2, %f8, %f10; sub.f32 %f3, %f9, %f11;

    shfl.sync.bfly.b32 %f12, %f0,  1, 0x1f, 0xffffffff; shfl.sync.bfly.b32 %f13, %f1,  1, 0x1f, 0xffffffff;
    shfl.sync.bfly.b32 %f14, %f2,  1, 0x1f, 0xffffffff; shfl.sync.bfly.b32 %f15, %f3,  1, 0x1f, 0xffffffff;
    and.b32 %r10, %r4, 1; setp.ne.u32 %p0, %r10, 0;
    @%p0 neg.f32 %f0, %f0; @%p0 neg.f32 %f1, %f1; @%p0 neg.f32 %f2, %f2; @%p0 neg.f32 %f3, %f3;
    add.f32 %f0, %f0, %f12; add.f32 %f1, %f1, %f13; add.f32 %f2, %f2, %f14; add.f32 %f3, %f3, %f15;

    shfl.sync.bfly.b32 %f12, %f0,  2, 0x1f, 0xffffffff; shfl.sync.bfly.b32 %f13, %f1,  2, 0x1f, 0xffffffff;
    shfl.sync.bfly.b32 %f14, %f2,  2, 0x1f, 0xffffffff; shfl.sync.bfly.b32 %f15, %f3,  2, 0x1f, 0xffffffff;
    and.b32 %r10, %r4, 2; setp.ne.u32 %p0, %r10, 0;
    @%p0 neg.f32 %f0, %f0; @%p0 neg.f32 %f1, %f1; @%p0 neg.f32 %f2, %f2; @%p0 neg.f32 %f3, %f3;
    add.f32 %f0, %f0, %f12; add.f32 %f1, %f1, %f13; add.f32 %f2, %f2, %f14; add.f32 %f3, %f3, %f15;

    shfl.sync.bfly.b32 %f12, %f0,  4, 0x1f, 0xffffffff; shfl.sync.bfly.b32 %f13, %f1,  4, 0x1f, 0xffffffff;
    shfl.sync.bfly.b32 %f14, %f2,  4, 0x1f, 0xffffffff; shfl.sync.bfly.b32 %f15, %f3,  4, 0x1f, 0xffffffff;
    and.b32 %r10, %r4, 4; setp.ne.u32 %p0, %r10, 0;
    @%p0 neg.f32 %f0, %f0; @%p0 neg.f32 %f1, %f1; @%p0 neg.f32 %f2, %f2; @%p0 neg.f32 %f3, %f3;
    add.f32 %f0, %f0, %f12; add.f32 %f1, %f1, %f13; add.f32 %f2, %f2, %f14; add.f32 %f3, %f3, %f15;

    shfl.sync.bfly.b32 %f12, %f0,  8, 0x1f, 0xffffffff; shfl.sync.bfly.b32 %f13, %f1,  8, 0x1f, 0xffffffff;
    shfl.sync.bfly.b32 %f14, %f2,  8, 0x1f, 0xffffffff; shfl.sync.bfly.b32 %f15, %f3,  8, 0x1f, 0xffffffff;
    and.b32 %r10, %r4, 8; setp.ne.u32 %p0, %r10, 0;
    @%p0 neg.f32 %f0, %f0; @%p0 neg.f32 %f1, %f1; @%p0 neg.f32 %f2, %f2; @%p0 neg.f32 %f3, %f3;
    add.f32 %f0, %f0, %f12; add.f32 %f1, %f1, %f13; add.f32 %f2, %f2, %f14; add.f32 %f3, %f3, %f15;

    shfl.sync.bfly.b32 %f12, %f0, 16, 0x1f, 0xffffffff; shfl.sync.bfly.b32 %f13, %f1, 16, 0x1f, 0xffffffff;
    shfl.sync.bfly.b32 %f14, %f2, 16, 0x1f, 0xffffffff; shfl.sync.bfly.b32 %f15, %f3, 16, 0x1f, 0xffffffff;
    and.b32 %r10, %r4, 16; setp.ne.u32 %p0, %r10, 0;
    @%p0 neg.f32 %f0, %f0; @%p0 neg.f32 %f1, %f1; @%p0 neg.f32 %f2, %f2; @%p0 neg.f32 %f3, %f3;
    add.f32 %f0, %f0, %f12; add.f32 %f1, %f1, %f13; add.f32 %f2, %f2, %f14; add.f32 %f3, %f3, %f15;

    cvt.u16.u32 %rs0, %r8; shr.u32 %r11, %r8, 16; cvt.u16.u32 %rs1, %r11;
    cvt.u16.u32 %rs2, %r9; shr.u32 %r12, %r9, 16; cvt.u16.u32 %rs3, %r12;
    mov.b16 %h0, %rs0; cvt.f32.f16 %f4, %h0;
    mov.b16 %h1, %rs1; cvt.f32.f16 %f5, %h1;
    mov.b16 %h2, %rs2; cvt.f32.f16 %f6, %h2;
    mov.b16 %h3, %rs3; cvt.f32.f16 %f7, %h3;
    mul.f32 %f0, %f0, 0f3DB504F3; mul.f32 %f0, %f0, %f4;
    mul.f32 %f1, %f1, 0f3DB504F3; mul.f32 %f1, %f1, %f5;
    mul.f32 %f2, %f2, 0f3DB504F3; mul.f32 %f2, %f2, %f6;
    mul.f32 %f3, %f3, 0f3DB504F3; mul.f32 %f3, %f3, %f7;

    mul.f32 %f16, %f0, %f0;
    fma.rn.f32 %f16, %f1, %f1, %f16;
    fma.rn.f32 %f16, %f2, %f2, %f16;
    fma.rn.f32 %f16, %f3, %f3, %f16;
    shfl.sync.bfly.b32 %f17, %f16, 16, 0x1f, 0xffffffff; add.f32 %f16, %f16, %f17;
    shfl.sync.bfly.b32 %f17, %f16,  8, 0x1f, 0xffffffff; add.f32 %f16, %f16, %f17;
    shfl.sync.bfly.b32 %f17, %f16,  4, 0x1f, 0xffffffff; add.f32 %f16, %f16, %f17;
    shfl.sync.bfly.b32 %f17, %f16,  2, 0x1f, 0xffffffff; add.f32 %f16, %f16, %f17;
    shfl.sync.bfly.b32 %f17, %f16,  1, 0x1f, 0xffffffff; add.f32 %f16, %f16, %f17;
    setp.eq.u32 %p1, %r4, 0;
    mov.u64 %rd10, s_warp; cvt.u64.u32 %rd11, %r3; shl.b64 %rd11, %rd11, 2; add.u64 %rd10, %rd10, %rd11;
    @%p1 st.shared.f32 [%rd10], %f16;
    bar.sync 0;

    mov.f32 %f16, 0.0;
    mov.u32 %r13, 0;
    mov.u64 %rd12, s_warp;
L_HR_SUM:
    setp.ge.u32 %p2, %r13, %r5;
    @%p2 bra L_HR_DONE;
    ld.shared.f32 %f17, [%rd12];
    add.f32 %f16, %f16, %f17;
    add.u64 %rd12, %rd12, 4;
    add.u32 %r13, %r13, 1;
    bra L_HR_SUM;
L_HR_DONE:
    cvt.rn.f32.u32 %f18, %r0;
    rcp.approx.f32 %f18, %f18;
    fma.rn.f32 %f16, %f16, %f18, %f19;
    rsqrt.approx.f32 %f16, %f16;

    ld.global.nc.v4.f32 {%f4, %f5, %f6, %f7}, [%rd9];
    mul.f32 %f0, %f0, %f16; mul.f32 %f0, %f0, %f4;
    mul.f32 %f1, %f1, %f16; mul.f32 %f1, %f1, %f5;
    mul.f32 %f2, %f2, %f16; mul.f32 %f2, %f2, %f6;
    mul.f32 %f3, %f3, %f16; mul.f32 %f3, %f3, %f7;
    st.global.v4.f32 [%rd6], {%f0, %f1, %f2, %f3};
    ret;
}

// ============================================================================
// 35. dsv41_had128_post_mhc_post_f32: Fused `wo_b` Post-Hadamard + 4-Wide mHC Post!
//     Eliminates `wo_b` post-had128 launch AND `d_sub_y` round-trip across all 43 layers!
//     grid_x = batch_m * (dim / 128), block_x = 32 (1 warp = 128 dims, 4 floats/lane!)
// ============================================================================
.visible .entry dsv41_had128_post_mhc_post_f32(
    .param .u64 p_y_rot,
    .param .u64 p_svh_f16,
    .param .u64 p_h_in,
    .param .u64 p_post,
    .param .u64 p_comb,
    .param .u64 p_h_out,
    .param .u32 p_chunks_per_row
)
{
    .reg .pred %p<2>;
    .reg .u16 %rs<4>;
    .reg .f16 %h<4>;
    .reg .u32 %r<16>;
    .reg .u64 %rd<16>;
    .reg .f32 %f<18>;
    .reg .f32 %a<4>;
    .reg .f32 %b<4>;
    .reg .f32 %c<4>;
    .reg .f32 %e<4>;
    .reg .f32 %ps<4>;
    .reg .f32 %cm<4>;
    .reg .f32 %o<4>;

    ld.param.u64 %rd0, [p_y_rot];
    ld.param.u64 %rd1, [p_svh_f16];
    ld.param.u64 %rd2, [p_h_in];
    ld.param.u64 %rd3, [p_post];
    ld.param.u64 %rd4, [p_comb];
    ld.param.u64 %rd5, [p_h_out];
    ld.param.u32 %r0,  [p_chunks_per_row];

    mov.u32 %r1, %ctaid.x;
    mov.u32 %r2, %tid.x;             // lane 0..31
    div.u32 %r3, %r1, %r0;           // m
    rem.u32 %r4, %r1, %r0;           // chunk
    shl.b32 %r5, %r0, 7;             // dim = chunks * 128
    shl.b32 %r6, %r4, 7;
    shl.b32 %r7, %r2, 2;
    add.u32 %r6, %r6, %r7;           // col = chunk*128 + lane*4

    mad.lo.u32 %r8, %r3, %r5, %r6;   // m * dim + col
    cvt.u64.u32 %rd6, %r8; shl.b64 %rd6, %rd6, 2; add.u64 %rd6, %rd0, %rd6; // &y_rot
    cvt.u64.u32 %rd7, %r6; shl.b64 %rd7, %rd7, 1; add.u64 %rd7, %rd1, %rd7; // &svh

    ld.global.nc.v4.f32 {%f0, %f1, %f2, %f3}, [%rd6];
    ld.global.nc.v2.u32 {%r9, %r10}, [%rd7];

    // H_128 + * svh -> %f0..%f3 = y[m, col..col+3]
    add.f32 %f8,  %f0, %f1; sub.f32 %f9,  %f0, %f1;
    add.f32 %f10, %f2, %f3; sub.f32 %f11, %f2, %f3;
    add.f32 %f0, %f8, %f10; add.f32 %f1, %f9, %f11;
    sub.f32 %f2, %f8, %f10; sub.f32 %f3, %f9, %f11;

    shfl.sync.bfly.b32 %f12, %f0,  1, 0x1f, 0xffffffff; shfl.sync.bfly.b32 %f13, %f1,  1, 0x1f, 0xffffffff;
    shfl.sync.bfly.b32 %f14, %f2,  1, 0x1f, 0xffffffff; shfl.sync.bfly.b32 %f15, %f3,  1, 0x1f, 0xffffffff;
    and.b32 %r11, %r2, 1; setp.ne.u32 %p0, %r11, 0;
    @%p0 neg.f32 %f0, %f0; @%p0 neg.f32 %f1, %f1; @%p0 neg.f32 %f2, %f2; @%p0 neg.f32 %f3, %f3;
    add.f32 %f0, %f0, %f12; add.f32 %f1, %f1, %f13; add.f32 %f2, %f2, %f14; add.f32 %f3, %f3, %f15;

    shfl.sync.bfly.b32 %f12, %f0,  2, 0x1f, 0xffffffff; shfl.sync.bfly.b32 %f13, %f1,  2, 0x1f, 0xffffffff;
    shfl.sync.bfly.b32 %f14, %f2,  2, 0x1f, 0xffffffff; shfl.sync.bfly.b32 %f15, %f3,  2, 0x1f, 0xffffffff;
    and.b32 %r11, %r2, 2; setp.ne.u32 %p0, %r11, 0;
    @%p0 neg.f32 %f0, %f0; @%p0 neg.f32 %f1, %f1; @%p0 neg.f32 %f2, %f2; @%p0 neg.f32 %f3, %f3;
    add.f32 %f0, %f0, %f12; add.f32 %f1, %f1, %f13; add.f32 %f2, %f2, %f14; add.f32 %f3, %f3, %f15;

    shfl.sync.bfly.b32 %f12, %f0,  4, 0x1f, 0xffffffff; shfl.sync.bfly.b32 %f13, %f1,  4, 0x1f, 0xffffffff;
    shfl.sync.bfly.b32 %f14, %f2,  4, 0x1f, 0xffffffff; shfl.sync.bfly.b32 %f15, %f3,  4, 0x1f, 0xffffffff;
    and.b32 %r11, %r2, 4; setp.ne.u32 %p0, %r11, 0;
    @%p0 neg.f32 %f0, %f0; @%p0 neg.f32 %f1, %f1; @%p0 neg.f32 %f2, %f2; @%p0 neg.f32 %f3, %f3;
    add.f32 %f0, %f0, %f12; add.f32 %f1, %f1, %f13; add.f32 %f2, %f2, %f14; add.f32 %f3, %f3, %f15;

    shfl.sync.bfly.b32 %f12, %f0,  8, 0x1f, 0xffffffff; shfl.sync.bfly.b32 %f13, %f1,  8, 0x1f, 0xffffffff;
    shfl.sync.bfly.b32 %f14, %f2,  8, 0x1f, 0xffffffff; shfl.sync.bfly.b32 %f15, %f3,  8, 0x1f, 0xffffffff;
    and.b32 %r11, %r2, 8; setp.ne.u32 %p0, %r11, 0;
    @%p0 neg.f32 %f0, %f0; @%p0 neg.f32 %f1, %f1; @%p0 neg.f32 %f2, %f2; @%p0 neg.f32 %f3, %f3;
    add.f32 %f0, %f0, %f12; add.f32 %f1, %f1, %f13; add.f32 %f2, %f2, %f14; add.f32 %f3, %f3, %f15;

    shfl.sync.bfly.b32 %f12, %f0, 16, 0x1f, 0xffffffff; shfl.sync.bfly.b32 %f13, %f1, 16, 0x1f, 0xffffffff;
    shfl.sync.bfly.b32 %f14, %f2, 16, 0x1f, 0xffffffff; shfl.sync.bfly.b32 %f15, %f3, 16, 0x1f, 0xffffffff;
    and.b32 %r11, %r2, 16; setp.ne.u32 %p0, %r11, 0;
    @%p0 neg.f32 %f0, %f0; @%p0 neg.f32 %f1, %f1; @%p0 neg.f32 %f2, %f2; @%p0 neg.f32 %f3, %f3;
    add.f32 %f0, %f0, %f12; add.f32 %f1, %f1, %f13; add.f32 %f2, %f2, %f14; add.f32 %f3, %f3, %f15;

    cvt.u16.u32 %rs0, %r9;  shr.u32 %r12, %r9,  16; cvt.u16.u32 %rs1, %r12;
    cvt.u16.u32 %rs2, %r10; shr.u32 %r13, %r10, 16; cvt.u16.u32 %rs3, %r13;
    mov.b16 %h0, %rs0; cvt.f32.f16 %f4, %h0;
    mov.b16 %h1, %rs1; cvt.f32.f16 %f5, %h1;
    mov.b16 %h2, %rs2; cvt.f32.f16 %f6, %h2;
    mov.b16 %h3, %rs3; cvt.f32.f16 %f7, %h3;
    mul.f32 %f0, %f0, 0f3DB504F3; mul.f32 %f0, %f0, %f4;
    mul.f32 %f1, %f1, 0f3DB504F3; mul.f32 %f1, %f1, %f5;
    mul.f32 %f2, %f2, 0f3DB504F3; mul.f32 %f2, %f2, %f6;
    mul.f32 %f3, %f3, 0f3DB504F3; mul.f32 %f3, %f3, %f7;

    // Load 4-stream h_in[m, 0..3, col..col+3], post[m], comb[m]
    cvt.u64.u32 %rd8, %r5; shl.b64 %rd8, %rd8, 2;          // dim_bytes
    mul.wide.u32 %rd9, %r3, %r5; shl.b64 %rd9, %rd9, 4;    // m * 4 * dim * 4
    cvt.u64.u32 %rd10, %r6; shl.b64 %rd10, %rd10, 2;       // col * 4
    add.u64 %rd11, %rd2, %rd9; add.u64 %rd11, %rd11, %rd10; // h_in[m, 0, col]
    add.u64 %rd12, %rd5, %rd9; add.u64 %rd12, %rd12, %rd10; // h_out[m, 0, col]

    ld.global.nc.v4.f32 {%a0, %a1, %a2, %a3}, [%rd11]; add.u64 %rd11, %rd11, %rd8;
    ld.global.nc.v4.f32 {%b0, %b1, %b2, %b3}, [%rd11]; add.u64 %rd11, %rd11, %rd8;
    ld.global.nc.v4.f32 {%c0, %c1, %c2, %c3}, [%rd11]; add.u64 %rd11, %rd11, %rd8;
    ld.global.nc.v4.f32 {%e0, %e1, %e2, %e3}, [%rd11];

    cvt.u64.u32 %rd13, %r3; shl.b64 %rd13, %rd13, 4; add.u64 %rd13, %rd3, %rd13;
    ld.global.nc.v4.f32 {%ps0, %ps1, %ps2, %ps3}, [%rd13];
    cvt.u64.u32 %rd14, %r3; shl.b64 %rd14, %rd14, 6; add.u64 %rd14, %rd4, %rd14;

    // k = 0
    ld.global.nc.f32 %cm0, [%rd14 +  0]; ld.global.nc.f32 %cm1, [%rd14 + 16];
    ld.global.nc.f32 %cm2, [%rd14 + 32]; ld.global.nc.f32 %cm3, [%rd14 + 48];
    mul.f32 %o0, %ps0, %f0; fma.rn.f32 %o0, %cm0, %a0, %o0; fma.rn.f32 %o0, %cm1, %b0, %o0; fma.rn.f32 %o0, %cm2, %c0, %o0; fma.rn.f32 %o0, %cm3, %e0, %o0;
    mul.f32 %o1, %ps0, %f1; fma.rn.f32 %o1, %cm0, %a1, %o1; fma.rn.f32 %o1, %cm1, %b1, %o1; fma.rn.f32 %o1, %cm2, %c1, %o1; fma.rn.f32 %o1, %cm3, %e1, %o1;
    mul.f32 %o2, %ps0, %f2; fma.rn.f32 %o2, %cm0, %a2, %o2; fma.rn.f32 %o2, %cm1, %b2, %o2; fma.rn.f32 %o2, %cm2, %c2, %o2; fma.rn.f32 %o2, %cm3, %e2, %o2;
    mul.f32 %o3, %ps0, %f3; fma.rn.f32 %o3, %cm0, %a3, %o3; fma.rn.f32 %o3, %cm1, %b3, %o3; fma.rn.f32 %o3, %cm2, %c3, %o3; fma.rn.f32 %o3, %cm3, %e3, %o3;
    st.global.v4.f32 [%rd12], {%o0, %o1, %o2, %o3};

    // k = 1
    add.u64 %rd12, %rd12, %rd8;
    ld.global.nc.f32 %cm0, [%rd14 +  4]; ld.global.nc.f32 %cm1, [%rd14 + 20];
    ld.global.nc.f32 %cm2, [%rd14 + 36]; ld.global.nc.f32 %cm3, [%rd14 + 52];
    mul.f32 %o0, %ps1, %f0; fma.rn.f32 %o0, %cm0, %a0, %o0; fma.rn.f32 %o0, %cm1, %b0, %o0; fma.rn.f32 %o0, %cm2, %c0, %o0; fma.rn.f32 %o0, %cm3, %e0, %o0;
    mul.f32 %o1, %ps1, %f1; fma.rn.f32 %o1, %cm0, %a1, %o1; fma.rn.f32 %o1, %cm1, %b1, %o1; fma.rn.f32 %o1, %cm2, %c1, %o1; fma.rn.f32 %o1, %cm3, %e1, %o1;
    mul.f32 %o2, %ps1, %f2; fma.rn.f32 %o2, %cm0, %a2, %o2; fma.rn.f32 %o2, %cm1, %b2, %o2; fma.rn.f32 %o2, %cm2, %c2, %o2; fma.rn.f32 %o2, %cm3, %e2, %o2;
    mul.f32 %o3, %ps1, %f3; fma.rn.f32 %o3, %cm0, %a3, %o3; fma.rn.f32 %o3, %cm1, %b3, %o3; fma.rn.f32 %o3, %cm2, %c3, %o3; fma.rn.f32 %o3, %cm3, %e3, %o3;
    st.global.v4.f32 [%rd12], {%o0, %o1, %o2, %o3};

    // k = 2
    add.u64 %rd12, %rd12, %rd8;
    ld.global.nc.f32 %cm0, [%rd14 +  8]; ld.global.nc.f32 %cm1, [%rd14 + 24];
    ld.global.nc.f32 %cm2, [%rd14 + 40]; ld.global.nc.f32 %cm3, [%rd14 + 56];
    mul.f32 %o0, %ps2, %f0; fma.rn.f32 %o0, %cm0, %a0, %o0; fma.rn.f32 %o0, %cm1, %b0, %o0; fma.rn.f32 %o0, %cm2, %c0, %o0; fma.rn.f32 %o0, %cm3, %e0, %o0;
    mul.f32 %o1, %ps2, %f1; fma.rn.f32 %o1, %cm0, %a1, %o1; fma.rn.f32 %o1, %cm1, %b1, %o1; fma.rn.f32 %o1, %cm2, %c1, %o1; fma.rn.f32 %o1, %cm3, %e1, %o1;
    mul.f32 %o2, %ps2, %f2; fma.rn.f32 %o2, %cm0, %a2, %o2; fma.rn.f32 %o2, %cm1, %b2, %o2; fma.rn.f32 %o2, %cm2, %c2, %o2; fma.rn.f32 %o2, %cm3, %e2, %o2;
    mul.f32 %o3, %ps2, %f3; fma.rn.f32 %o3, %cm0, %a3, %o3; fma.rn.f32 %o3, %cm1, %b3, %o3; fma.rn.f32 %o3, %cm2, %c3, %o3; fma.rn.f32 %o3, %cm3, %e3, %o3;
    st.global.v4.f32 [%rd12], {%o0, %o1, %o2, %o3};

    // k = 3
    add.u64 %rd12, %rd12, %rd8;
    ld.global.nc.f32 %cm0, [%rd14 + 12]; ld.global.nc.f32 %cm1, [%rd14 + 28];
    ld.global.nc.f32 %cm2, [%rd14 + 44]; ld.global.nc.f32 %cm3, [%rd14 + 60];
    mul.f32 %o0, %ps3, %f0; fma.rn.f32 %o0, %cm0, %a0, %o0; fma.rn.f32 %o0, %cm1, %b0, %o0; fma.rn.f32 %o0, %cm2, %c0, %o0; fma.rn.f32 %o0, %cm3, %e0, %o0;
    mul.f32 %o1, %ps3, %f1; fma.rn.f32 %o1, %cm0, %a1, %o1; fma.rn.f32 %o1, %cm1, %b1, %o1; fma.rn.f32 %o1, %cm2, %c1, %o1; fma.rn.f32 %o1, %cm3, %e1, %o1;
    mul.f32 %o2, %ps3, %f2; fma.rn.f32 %o2, %cm0, %a2, %o2; fma.rn.f32 %o2, %cm1, %b2, %o2; fma.rn.f32 %o2, %cm2, %c2, %o2; fma.rn.f32 %o2, %cm3, %e2, %o2;
    mul.f32 %o3, %ps3, %f3; fma.rn.f32 %o3, %cm0, %a3, %o3; fma.rn.f32 %o3, %cm1, %b3, %o3; fma.rn.f32 %o3, %cm2, %c3, %o3; fma.rn.f32 %o3, %cm3, %e3, %o3;
    st.global.v4.f32 [%rd12], {%o0, %o1, %o2, %o3};
    ret;
}

// ============================================================================
// 36. q8_dual_gemm_batch_f32: Fused Dual Q8 Router (`gate[l]` + `gate[l+1]` in 1 launch!)
//     grid_x = ceil(rows/4), grid_y = 2, block_x = 128. Shares `d_x` in L2 cache!
// ============================================================================
.visible .entry q8_dual_gemm_batch_f32(
    .param .u64 p_w0_i8,
    .param .u64 p_s0_f32,
    .param .u64 p_w1_i8,
    .param .u64 p_s1_f32,
    .param .u64 p_x_f32,
    .param .u64 p_y0_f32,
    .param .u64 p_y1_f32,
    .param .u32 p_rows,
    .param .u32 p_cols,
    .param .u32 p_batch_m
)
{
    .reg .pred %p<5>;
    .reg .s32 %s<4>;
    .reg .u32 %r<16>;
    .reg .u64 %rd<18>;
    .reg .f32 %f<12>;
    .reg .f32 %a<8>;

    mov.u32 %r9, %ctaid.y;
    setp.eq.u32 %p4, %r9, 0;
    ld.param.u64 %rd13, [p_w0_i8];  ld.param.u64 %rd14, [p_w1_i8];  selp.u64 %rd0, %rd13, %rd14, %p4;
    ld.param.u64 %rd13, [p_s0_f32]; ld.param.u64 %rd14, [p_s1_f32]; selp.u64 %rd1, %rd13, %rd14, %p4;
    ld.param.u64 %rd2,  [p_x_f32];
    ld.param.u64 %rd13, [p_y0_f32]; ld.param.u64 %rd14, [p_y1_f32]; selp.u64 %rd3, %rd13, %rd14, %p4;
    ld.param.u32 %r0, [p_rows];
    ld.param.u32 %r1, [p_cols];
    ld.param.u32 %r2, [p_batch_m];

    mov.u32 %r3, %ctaid.x;
    mov.u32 %r4, %tid.x;
    shr.u32 %r5, %r4, 5;
    and.b32 %r6, %r4, 31;
    shl.b32 %r7, %r3, 2;
    add.u32 %r7, %r7, %r5;
    setp.ge.u32 %p0, %r7, %r0;
    @%p0 bra L_Q8D_EX;

    mul.wide.u32 %rd4, %r7, %r1;
    add.u64 %rd4, %rd0, %rd4;
    cvt.u64.u32 %rd10, %r1; shl.b64 %rd10, %rd10, 2;

    mov.f32 %a0, 0.0; mov.f32 %a1, 0.0; mov.f32 %a2, 0.0; mov.f32 %a3, 0.0;
    mov.f32 %a4, 0.0; mov.f32 %a5, 0.0; mov.f32 %a6, 0.0; mov.f32 %a7, 0.0;

    shl.b32 %r8, %r6, 2;
L_Q8D_LOOP:
    setp.ge.u32 %p1, %r8, %r1;
    @%p1 bra L_Q8D_RED;
    cvt.u64.u32 %rd5, %r8;
    add.u64 %rd6, %rd4, %rd5;
    ld.global.nc.u32 %r11, [%rd6];

    bfe.s32 %s0, %r11,  0, 8; cvt.rn.f32.s32 %f0, %s0;
    bfe.s32 %s1, %r11,  8, 8; cvt.rn.f32.s32 %f1, %s1;
    bfe.s32 %s2, %r11, 16, 8; cvt.rn.f32.s32 %f2, %s2;
    bfe.s32 %s3, %r11, 24, 8; cvt.rn.f32.s32 %f3, %s3;

    shl.b64 %rd7, %rd5, 2; add.u64 %rd7, %rd2, %rd7;
    ld.global.nc.v4.f32 {%f4, %f5, %f6, %f7}, [%rd7];
    fma.rn.f32 %a0, %f0, %f4, %a0; fma.rn.f32 %a0, %f1, %f5, %a0;
    fma.rn.f32 %a0, %f2, %f6, %a0; fma.rn.f32 %a0, %f3, %f7, %a0;

    setp.le.u32 %p2, %r2, 1; @%p2 bra L_Q8D_NEXT;
    add.u64 %rd7, %rd7, %rd10; ld.global.nc.v4.f32 {%f4, %f5, %f6, %f7}, [%rd7];
    fma.rn.f32 %a1, %f0, %f4, %a1; fma.rn.f32 %a1, %f1, %f5, %a1;
    fma.rn.f32 %a1, %f2, %f6, %a1; fma.rn.f32 %a1, %f3, %f7, %a1;

    setp.le.u32 %p2, %r2, 2; @%p2 bra L_Q8D_NEXT;
    add.u64 %rd7, %rd7, %rd10; ld.global.nc.v4.f32 {%f4, %f5, %f6, %f7}, [%rd7];
    fma.rn.f32 %a2, %f0, %f4, %a2; fma.rn.f32 %a2, %f1, %f5, %a2;
    fma.rn.f32 %a2, %f2, %f6, %a2; fma.rn.f32 %a2, %f3, %f7, %a2;

    setp.le.u32 %p2, %r2, 3; @%p2 bra L_Q8D_NEXT;
    add.u64 %rd7, %rd7, %rd10; ld.global.nc.v4.f32 {%f4, %f5, %f6, %f7}, [%rd7];
    fma.rn.f32 %a3, %f0, %f4, %a3; fma.rn.f32 %a3, %f1, %f5, %a3;
    fma.rn.f32 %a3, %f2, %f6, %a3; fma.rn.f32 %a3, %f3, %f7, %a3;

    setp.le.u32 %p2, %r2, 4; @%p2 bra L_Q8D_NEXT;
    add.u64 %rd7, %rd7, %rd10; ld.global.nc.v4.f32 {%f4, %f5, %f6, %f7}, [%rd7];
    fma.rn.f32 %a4, %f0, %f4, %a4; fma.rn.f32 %a4, %f1, %f5, %a4;
    fma.rn.f32 %a4, %f2, %f6, %a4; fma.rn.f32 %a4, %f3, %f7, %a4;

    setp.le.u32 %p2, %r2, 5; @%p2 bra L_Q8D_NEXT;
    add.u64 %rd7, %rd7, %rd10; ld.global.nc.v4.f32 {%f4, %f5, %f6, %f7}, [%rd7];
    fma.rn.f32 %a5, %f0, %f4, %a5; fma.rn.f32 %a5, %f1, %f5, %a5;
    fma.rn.f32 %a5, %f2, %f6, %a5; fma.rn.f32 %a5, %f3, %f7, %a5;

    setp.le.u32 %p2, %r2, 6; @%p2 bra L_Q8D_NEXT;
    add.u64 %rd7, %rd7, %rd10; ld.global.nc.v4.f32 {%f4, %f5, %f6, %f7}, [%rd7];
    fma.rn.f32 %a6, %f0, %f4, %a6; fma.rn.f32 %a6, %f1, %f5, %a6;
    fma.rn.f32 %a6, %f2, %f6, %a6; fma.rn.f32 %a6, %f3, %f7, %a6;

    setp.le.u32 %p2, %r2, 7; @%p2 bra L_Q8D_NEXT;
    add.u64 %rd7, %rd7, %rd10; ld.global.nc.v4.f32 {%f4, %f5, %f6, %f7}, [%rd7];
    fma.rn.f32 %a7, %f0, %f4, %a7; fma.rn.f32 %a7, %f1, %f5, %a7;
    fma.rn.f32 %a7, %f2, %f6, %a7; fma.rn.f32 %a7, %f3, %f7, %a7;

L_Q8D_NEXT:
    add.u32 %r8, %r8, 128;
    bra L_Q8D_LOOP;

L_Q8D_RED:
    cvt.u64.u32 %rd8, %r7; shl.b64 %rd8, %rd8, 2;
    add.u64 %rd9, %rd1, %rd8;
    ld.global.nc.f32 %f9, [%rd9];
    cvt.u64.u32 %rd11, %r0; shl.b64 %rd11, %rd11, 2;
    add.u64 %rd12, %rd3, %rd8;
    setp.eq.u32 %p3, %r6, 0;

    shfl.sync.bfly.b32 %f8, %a0, 16, 0x1f, 0xffffffff; add.f32 %a0, %a0, %f8;
    shfl.sync.bfly.b32 %f8, %a0,  8, 0x1f, 0xffffffff; add.f32 %a0, %a0, %f8;
    shfl.sync.bfly.b32 %f8, %a0,  4, 0x1f, 0xffffffff; add.f32 %a0, %a0, %f8;
    shfl.sync.bfly.b32 %f8, %a0,  2, 0x1f, 0xffffffff; add.f32 %a0, %a0, %f8;
    shfl.sync.bfly.b32 %f8, %a0,  1, 0x1f, 0xffffffff; add.f32 %a0, %a0, %f8;
    mul.f32 %a0, %a0, %f9;
    @%p3 st.global.f32 [%rd12], %a0;

    setp.le.u32 %p2, %r2, 1; @%p2 bra L_Q8D_EX;
    shfl.sync.bfly.b32 %f8, %a1, 16, 0x1f, 0xffffffff; add.f32 %a1, %a1, %f8;
    shfl.sync.bfly.b32 %f8, %a1,  8, 0x1f, 0xffffffff; add.f32 %a1, %a1, %f8;
    shfl.sync.bfly.b32 %f8, %a1,  4, 0x1f, 0xffffffff; add.f32 %a1, %a1, %f8;
    shfl.sync.bfly.b32 %f8, %a1,  2, 0x1f, 0xffffffff; add.f32 %a1, %a1, %f8;
    shfl.sync.bfly.b32 %f8, %a1,  1, 0x1f, 0xffffffff; add.f32 %a1, %a1, %f8;
    mul.f32 %a1, %a1, %f9; add.u64 %rd12, %rd12, %rd11;
    @%p3 st.global.f32 [%rd12], %a1;

    setp.le.u32 %p2, %r2, 2; @%p2 bra L_Q8D_EX;
    shfl.sync.bfly.b32 %f8, %a2, 16, 0x1f, 0xffffffff; add.f32 %a2, %a2, %f8;
    shfl.sync.bfly.b32 %f8, %a2,  8, 0x1f, 0xffffffff; add.f32 %a2, %a2, %f8;
    shfl.sync.bfly.b32 %f8, %a2,  4, 0x1f, 0xffffffff; add.f32 %a2, %a2, %f8;
    shfl.sync.bfly.b32 %f8, %a2,  2, 0x1f, 0xffffffff; add.f32 %a2, %a2, %f8;
    shfl.sync.bfly.b32 %f8, %a2,  1, 0x1f, 0xffffffff; add.f32 %a2, %a2, %f8;
    mul.f32 %a2, %a2, %f9; add.u64 %rd12, %rd12, %rd11;
    @%p3 st.global.f32 [%rd12], %a2;

    setp.le.u32 %p2, %r2, 3; @%p2 bra L_Q8D_EX;
    shfl.sync.bfly.b32 %f8, %a3, 16, 0x1f, 0xffffffff; add.f32 %a3, %a3, %f8;
    shfl.sync.bfly.b32 %f8, %a3,  8, 0x1f, 0xffffffff; add.f32 %a3, %a3, %f8;
    shfl.sync.bfly.b32 %f8, %a3,  4, 0x1f, 0xffffffff; add.f32 %a3, %a3, %f8;
    shfl.sync.bfly.b32 %f8, %a3,  2, 0x1f, 0xffffffff; add.f32 %a3, %a3, %f8;
    shfl.sync.bfly.b32 %f8, %a3,  1, 0x1f, 0xffffffff; add.f32 %a3, %a3, %f8;
    mul.f32 %a3, %a3, %f9; add.u64 %rd12, %rd12, %rd11;
    @%p3 st.global.f32 [%rd12], %a3;

    setp.le.u32 %p2, %r2, 4; @%p2 bra L_Q8D_EX;
    shfl.sync.bfly.b32 %f8, %a4, 16, 0x1f, 0xffffffff; add.f32 %a4, %a4, %f8;
    shfl.sync.bfly.b32 %f8, %a4,  8, 0x1f, 0xffffffff; add.f32 %a4, %a4, %f8;
    shfl.sync.bfly.b32 %f8, %a4,  4, 0x1f, 0xffffffff; add.f32 %a4, %a4, %f8;
    shfl.sync.bfly.b32 %f8, %a4,  2, 0x1f, 0xffffffff; add.f32 %a4, %a4, %f8;
    shfl.sync.bfly.b32 %f8, %a4,  1, 0x1f, 0xffffffff; add.f32 %a4, %a4, %f8;
    mul.f32 %a4, %a4, %f9; add.u64 %rd12, %rd12, %rd11;
    @%p3 st.global.f32 [%rd12], %a4;

    setp.le.u32 %p2, %r2, 5; @%p2 bra L_Q8D_EX;
    shfl.sync.bfly.b32 %f8, %a5, 16, 0x1f, 0xffffffff; add.f32 %a5, %a5, %f8;
    shfl.sync.bfly.b32 %f8, %a5,  8, 0x1f, 0xffffffff; add.f32 %a5, %a5, %f8;
    shfl.sync.bfly.b32 %f8, %a5,  4, 0x1f, 0xffffffff; add.f32 %a5, %a5, %f8;
    shfl.sync.bfly.b32 %f8, %a5,  2, 0x1f, 0xffffffff; add.f32 %a5, %a5, %f8;
    shfl.sync.bfly.b32 %f8, %a5,  1, 0x1f, 0xffffffff; add.f32 %a5, %a5, %f8;
    mul.f32 %a5, %a5, %f9; add.u64 %rd12, %rd12, %rd11;
    @%p3 st.global.f32 [%rd12], %a5;

    setp.le.u32 %p2, %r2, 6; @%p2 bra L_Q8D_EX;
    shfl.sync.bfly.b32 %f8, %a6, 16, 0x1f, 0xffffffff; add.f32 %a6, %a6, %f8;
    shfl.sync.bfly.b32 %f8, %a6,  8, 0x1f, 0xffffffff; add.f32 %a6, %a6, %f8;
    shfl.sync.bfly.b32 %f8, %a6,  4, 0x1f, 0xffffffff; add.f32 %a6, %a6, %f8;
    shfl.sync.bfly.b32 %f8, %a6,  2, 0x1f, 0xffffffff; add.f32 %a6, %a6, %f8;
    shfl.sync.bfly.b32 %f8, %a6,  1, 0x1f, 0xffffffff; add.f32 %a6, %a6, %f8;
    mul.f32 %a6, %a6, %f9; add.u64 %rd12, %rd12, %rd11;
    @%p3 st.global.f32 [%rd12], %a6;

    setp.le.u32 %p2, %r2, 7; @%p2 bra L_Q8D_EX;
    shfl.sync.bfly.b32 %f8, %a7, 16, 0x1f, 0xffffffff; add.f32 %a7, %a7, %f8;
    shfl.sync.bfly.b32 %f8, %a7,  8, 0x1f, 0xffffffff; add.f32 %a7, %a7, %f8;
    shfl.sync.bfly.b32 %f8, %a7,  4, 0x1f, 0xffffffff; add.f32 %a7, %a7, %f8;
    shfl.sync.bfly.b32 %f8, %a7,  2, 0x1f, 0xffffffff; add.f32 %a7, %a7, %f8;
    shfl.sync.bfly.b32 %f8, %a7,  1, 0x1f, 0xffffffff; add.f32 %a7, %a7, %f8;
    mul.f32 %a7, %a7, %f9; add.u64 %rd12, %rd12, %rd11;
    @%p3 st.global.f32 [%rd12], %a7;

L_Q8D_EX:
    ret;
}

// ============================================================================
// 37. q8_gemm_batch_wide_f32: High-Occupancy 256-thread (8-warp/row) Q8 Wide GEMM!
//     Cuts mHC `hc_mixes` (`86 x 24 x 20480`) VRAM in HALF again (-42.3 MB = +3 VRAM slots!)
//     and doubles bandwidth across all 86 mHC mixes/pass! grid_x = rows, block_x = 256.
// ============================================================================
.visible .entry q8_gemm_batch_wide_f32(
    .param .u64 p_w_i8,
    .param .u64 p_scale_f32,
    .param .u64 p_x_f32,
    .param .u64 p_y_f32,
    .param .u32 p_rows,
    .param .u32 p_cols,
    .param .u32 p_batch_m
)
{
    .shared .align 16 .f32 s_red[64];
    .reg .pred %p<4>;
    .reg .s32 %s<4>;
    .reg .u32 %r<16>;
    .reg .u64 %rd<16>;
    .reg .f32 %f<18>;
    .reg .f32 %a<8>;

    ld.param.u64 %rd0, [p_w_i8];
    ld.param.u64 %rd1, [p_scale_f32];
    ld.param.u64 %rd2, [p_x_f32];
    ld.param.u64 %rd3, [p_y_f32];
    ld.param.u32 %r0,  [p_rows];
    ld.param.u32 %r1,  [p_cols];
    ld.param.u32 %r2,  [p_batch_m];

    mov.u32 %r3, %ctaid.x;
    setp.ge.u32 %p0, %r3, %r0;
    @%p0 bra L_Q8W_EX;
    mov.u32 %r4, %tid.x;
    shr.u32 %r5, %r4, 5;
    and.b32 %r6, %r4, 31;

    mul.wide.u32 %rd4, %r3, %r1;
    add.u64 %rd4, %rd0, %rd4;
    cvt.u64.u32 %rd10, %r1; shl.b64 %rd10, %rd10, 2;

    mov.f32 %a0, 0.0; mov.f32 %a1, 0.0; mov.f32 %a2, 0.0; mov.f32 %a3, 0.0;
    mov.f32 %a4, 0.0; mov.f32 %a5, 0.0; mov.f32 %a6, 0.0; mov.f32 %a7, 0.0;

    shl.b32 %r8, %r4, 2;
L_Q8W_LOOP:
    setp.ge.u32 %p1, %r8, %r1;
    @%p1 bra L_Q8W_RED;
    cvt.u64.u32 %rd5, %r8;
    add.u64 %rd6, %rd4, %rd5;
    ld.global.nc.u32 %r11, [%rd6];

    bfe.s32 %s0, %r11,  0, 8; cvt.rn.f32.s32 %f0, %s0;
    bfe.s32 %s1, %r11,  8, 8; cvt.rn.f32.s32 %f1, %s1;
    bfe.s32 %s2, %r11, 16, 8; cvt.rn.f32.s32 %f2, %s2;
    bfe.s32 %s3, %r11, 24, 8; cvt.rn.f32.s32 %f3, %s3;

    shl.b64 %rd7, %rd5, 2; add.u64 %rd7, %rd2, %rd7;
    ld.global.nc.v4.f32 {%f4, %f5, %f6, %f7}, [%rd7];
    fma.rn.f32 %a0, %f0, %f4, %a0; fma.rn.f32 %a0, %f1, %f5, %a0;
    fma.rn.f32 %a0, %f2, %f6, %a0; fma.rn.f32 %a0, %f3, %f7, %a0;

    setp.le.u32 %p2, %r2, 1; @%p2 bra L_Q8W_NEXT;
    add.u64 %rd7, %rd7, %rd10; ld.global.nc.v4.f32 {%f4, %f5, %f6, %f7}, [%rd7];
    fma.rn.f32 %a1, %f0, %f4, %a1; fma.rn.f32 %a1, %f1, %f5, %a1;
    fma.rn.f32 %a1, %f2, %f6, %a1; fma.rn.f32 %a1, %f3, %f7, %a1;

    setp.le.u32 %p2, %r2, 2; @%p2 bra L_Q8W_NEXT;
    add.u64 %rd7, %rd7, %rd10; ld.global.nc.v4.f32 {%f4, %f5, %f6, %f7}, [%rd7];
    fma.rn.f32 %a2, %f0, %f4, %a2; fma.rn.f32 %a2, %f1, %f5, %a2;
    fma.rn.f32 %a2, %f2, %f6, %a2; fma.rn.f32 %a2, %f3, %f7, %a2;

    setp.le.u32 %p2, %r2, 3; @%p2 bra L_Q8W_NEXT;
    add.u64 %rd7, %rd7, %rd10; ld.global.nc.v4.f32 {%f4, %f5, %f6, %f7}, [%rd7];
    fma.rn.f32 %a3, %f0, %f4, %a3; fma.rn.f32 %a3, %f1, %f5, %a3;
    fma.rn.f32 %a3, %f2, %f6, %a3; fma.rn.f32 %a3, %f3, %f7, %a3;

    setp.le.u32 %p2, %r2, 4; @%p2 bra L_Q8W_NEXT;
    add.u64 %rd7, %rd7, %rd10; ld.global.nc.v4.f32 {%f4, %f5, %f6, %f7}, [%rd7];
    fma.rn.f32 %a4, %f0, %f4, %a4; fma.rn.f32 %a4, %f1, %f5, %a4;
    fma.rn.f32 %a4, %f2, %f6, %a4; fma.rn.f32 %a4, %f3, %f7, %a4;

    setp.le.u32 %p2, %r2, 5; @%p2 bra L_Q8W_NEXT;
    add.u64 %rd7, %rd7, %rd10; ld.global.nc.v4.f32 {%f4, %f5, %f6, %f7}, [%rd7];
    fma.rn.f32 %a5, %f0, %f4, %a5; fma.rn.f32 %a5, %f1, %f5, %a5;
    fma.rn.f32 %a5, %f2, %f6, %a5; fma.rn.f32 %a5, %f3, %f7, %a5;

    setp.le.u32 %p2, %r2, 6; @%p2 bra L_Q8W_NEXT;
    add.u64 %rd7, %rd7, %rd10; ld.global.nc.v4.f32 {%f4, %f5, %f6, %f7}, [%rd7];
    fma.rn.f32 %a6, %f0, %f4, %a6; fma.rn.f32 %a6, %f1, %f5, %a6;
    fma.rn.f32 %a6, %f2, %f6, %a6; fma.rn.f32 %a6, %f3, %f7, %a6;

    setp.le.u32 %p2, %r2, 7; @%p2 bra L_Q8W_NEXT;
    add.u64 %rd7, %rd7, %rd10; ld.global.nc.v4.f32 {%f4, %f5, %f6, %f7}, [%rd7];
    fma.rn.f32 %a7, %f0, %f4, %a7; fma.rn.f32 %a7, %f1, %f5, %a7;
    fma.rn.f32 %a7, %f2, %f6, %a7; fma.rn.f32 %a7, %f3, %f7, %a7;

L_Q8W_NEXT:
    add.u32 %r8, %r8, 1024;
    bra L_Q8W_LOOP;

L_Q8W_RED:
    mov.u64 %rd8, s_red;
    shl.b32 %r9, %r5, 5;
    cvt.u64.u32 %rd9, %r9;
    add.u64 %rd8, %rd8, %rd9;
    setp.eq.u32 %p3, %r6, 0;

    shfl.sync.bfly.b32 %f8, %a0, 16, 0x1f, 0xffffffff; add.f32 %a0, %a0, %f8;
    shfl.sync.bfly.b32 %f8, %a0,  8, 0x1f, 0xffffffff; add.f32 %a0, %a0, %f8;
    shfl.sync.bfly.b32 %f8, %a0,  4, 0x1f, 0xffffffff; add.f32 %a0, %a0, %f8;
    shfl.sync.bfly.b32 %f8, %a0,  2, 0x1f, 0xffffffff; add.f32 %a0, %a0, %f8;
    shfl.sync.bfly.b32 %f8, %a0,  1, 0x1f, 0xffffffff; add.f32 %a0, %a0, %f8;
    @%p3 st.shared.f32 [%rd8 + 0], %a0;

    setp.le.u32 %p2, %r2, 1; @%p2 bra L_Q8W_SYNC;
    shfl.sync.bfly.b32 %f8, %a1, 16, 0x1f, 0xffffffff; add.f32 %a1, %a1, %f8;
    shfl.sync.bfly.b32 %f8, %a1,  8, 0x1f, 0xffffffff; add.f32 %a1, %a1, %f8;
    shfl.sync.bfly.b32 %f8, %a1,  4, 0x1f, 0xffffffff; add.f32 %a1, %a1, %f8;
    shfl.sync.bfly.b32 %f8, %a1,  2, 0x1f, 0xffffffff; add.f32 %a1, %a1, %f8;
    shfl.sync.bfly.b32 %f8, %a1,  1, 0x1f, 0xffffffff; add.f32 %a1, %a1, %f8;
    @%p3 st.shared.f32 [%rd8 + 4], %a1;

    setp.le.u32 %p2, %r2, 2; @%p2 bra L_Q8W_SYNC;
    shfl.sync.bfly.b32 %f8, %a2, 16, 0x1f, 0xffffffff; add.f32 %a2, %a2, %f8;
    shfl.sync.bfly.b32 %f8, %a2,  8, 0x1f, 0xffffffff; add.f32 %a2, %a2, %f8;
    shfl.sync.bfly.b32 %f8, %a2,  4, 0x1f, 0xffffffff; add.f32 %a2, %a2, %f8;
    shfl.sync.bfly.b32 %f8, %a2,  2, 0x1f, 0xffffffff; add.f32 %a2, %a2, %f8;
    shfl.sync.bfly.b32 %f8, %a2,  1, 0x1f, 0xffffffff; add.f32 %a2, %a2, %f8;
    @%p3 st.shared.f32 [%rd8 + 8], %a2;

    setp.le.u32 %p2, %r2, 3; @%p2 bra L_Q8W_SYNC;
    shfl.sync.bfly.b32 %f8, %a3, 16, 0x1f, 0xffffffff; add.f32 %a3, %a3, %f8;
    shfl.sync.bfly.b32 %f8, %a3,  8, 0x1f, 0xffffffff; add.f32 %a3, %a3, %f8;
    shfl.sync.bfly.b32 %f8, %a3,  4, 0x1f, 0xffffffff; add.f32 %a3, %a3, %f8;
    shfl.sync.bfly.b32 %f8, %a3,  2, 0x1f, 0xffffffff; add.f32 %a3, %a3, %f8;
    shfl.sync.bfly.b32 %f8, %a3,  1, 0x1f, 0xffffffff; add.f32 %a3, %a3, %f8;
    @%p3 st.shared.f32 [%rd8 + 12], %a3;

    setp.le.u32 %p2, %r2, 4; @%p2 bra L_Q8W_SYNC;
    shfl.sync.bfly.b32 %f8, %a4, 16, 0x1f, 0xffffffff; add.f32 %a4, %a4, %f8;
    shfl.sync.bfly.b32 %f8, %a4,  8, 0x1f, 0xffffffff; add.f32 %a4, %a4, %f8;
    shfl.sync.bfly.b32 %f8, %a4,  4, 0x1f, 0xffffffff; add.f32 %a4, %a4, %f8;
    shfl.sync.bfly.b32 %f8, %a4,  2, 0x1f, 0xffffffff; add.f32 %a4, %a4, %f8;
    shfl.sync.bfly.b32 %f8, %a4,  1, 0x1f, 0xffffffff; add.f32 %a4, %a4, %f8;
    @%p3 st.shared.f32 [%rd8 + 16], %a4;

    setp.le.u32 %p2, %r2, 5; @%p2 bra L_Q8W_SYNC;
    shfl.sync.bfly.b32 %f8, %a5, 16, 0x1f, 0xffffffff; add.f32 %a5, %a5, %f8;
    shfl.sync.bfly.b32 %f8, %a5,  8, 0x1f, 0xffffffff; add.f32 %a5, %a5, %f8;
    shfl.sync.bfly.b32 %f8, %a5,  4, 0x1f, 0xffffffff; add.f32 %a5, %a5, %f8;
    shfl.sync.bfly.b32 %f8, %a5,  2, 0x1f, 0xffffffff; add.f32 %a5, %a5, %f8;
    shfl.sync.bfly.b32 %f8, %a5,  1, 0x1f, 0xffffffff; add.f32 %a5, %a5, %f8;
    @%p3 st.shared.f32 [%rd8 + 20], %a5;

    setp.le.u32 %p2, %r2, 6; @%p2 bra L_Q8W_SYNC;
    shfl.sync.bfly.b32 %f8, %a6, 16, 0x1f, 0xffffffff; add.f32 %a6, %a6, %f8;
    shfl.sync.bfly.b32 %f8, %a6,  8, 0x1f, 0xffffffff; add.f32 %a6, %a6, %f8;
    shfl.sync.bfly.b32 %f8, %a6,  4, 0x1f, 0xffffffff; add.f32 %a6, %a6, %f8;
    shfl.sync.bfly.b32 %f8, %a6,  2, 0x1f, 0xffffffff; add.f32 %a6, %a6, %f8;
    shfl.sync.bfly.b32 %f8, %a6,  1, 0x1f, 0xffffffff; add.f32 %a6, %a6, %f8;
    @%p3 st.shared.f32 [%rd8 + 24], %a6;

    setp.le.u32 %p2, %r2, 7; @%p2 bra L_Q8W_SYNC;
    shfl.sync.bfly.b32 %f8, %a7, 16, 0x1f, 0xffffffff; add.f32 %a7, %a7, %f8;
    shfl.sync.bfly.b32 %f8, %a7,  8, 0x1f, 0xffffffff; add.f32 %a7, %a7, %f8;
    shfl.sync.bfly.b32 %f8, %a7,  4, 0x1f, 0xffffffff; add.f32 %a7, %a7, %f8;
    shfl.sync.bfly.b32 %f8, %a7,  2, 0x1f, 0xffffffff; add.f32 %a7, %a7, %f8;
    shfl.sync.bfly.b32 %f8, %a7,  1, 0x1f, 0xffffffff; add.f32 %a7, %a7, %f8;
    @%p3 st.shared.f32 [%rd8 + 28], %a7;

L_Q8W_SYNC:
    bar.sync 0;
    setp.ge.u32 %p1, %r4, %r2;
    @%p1 bra L_Q8W_EX;

    mov.u64 %rd8, s_red;
    cvt.u64.u32 %rd9, %r4; shl.b64 %rd9, %rd9, 2;
    add.u64 %rd8, %rd8, %rd9;
    ld.shared.f32 %f8,  [%rd8 +   0];
    ld.shared.f32 %f9,  [%rd8 +  32];
    ld.shared.f32 %f10, [%rd8 +  64];
    ld.shared.f32 %f11, [%rd8 +  96];
    add.f32 %f8, %f8, %f9;
    add.f32 %f10, %f10, %f11;
    add.f32 %f8, %f8, %f10;
    ld.shared.f32 %f12, [%rd8 + 128];
    ld.shared.f32 %f13, [%rd8 + 160];
    ld.shared.f32 %f14, [%rd8 + 192];
    ld.shared.f32 %f15, [%rd8 + 224];
    add.f32 %f12, %f12, %f13;
    add.f32 %f14, %f14, %f15;
    add.f32 %f12, %f12, %f14;
    add.f32 %f8, %f8, %f12;

    cvt.u64.u32 %rd11, %r3; shl.b64 %rd11, %rd11, 2;
    add.u64 %rd11, %rd1, %rd11;
    ld.global.nc.f32 %f16, [%rd11];
    mul.f32 %f8, %f8, %f16;

    mad.lo.u32 %r10, %r4, %r0, %r3;
    cvt.u64.u32 %rd12, %r10; shl.b64 %rd12, %rd12, 2;
    add.u64 %rd12, %rd3, %rd12;
    st.global.f32 [%rd12], %f8;
L_Q8W_EX:
    ret;
}

// ============================================================================
// 38. exl3_mul1_w2_had128_scatter_tc_int_f32:
//     v8.7 Fused EXL3 Tensor Core GEMM + Post-Hadamard H_128 + svh + Optional
//     Sparse-Row Scatter-Accumulate (eliminates `d_y_rot` GDDR7 round-trip AND
//     cuts routed experts 5 -> 4 launches, `shared_w2` 5 -> 4, `wq_b`/`head` 3 -> 2!).
//     grid_x = n_blocks / 8 (out_dim / 128), block_x = 256 (8 warps).
//     Phase 1: Warp w (0..7) computes N=16 tile `nb = cta*8 + w` across all K-tiles
//              using `mma.sync.aligned.m16n8k16` (8x L1/L2 broadcast of `x_rot`,
//              ZERO cross-warp K-reduction!).
//     Phase 2: Stores 16x8 accumulators directly into `s_had[m][w*16 + c]` (4 KB SMEM).
//     Phase 3: Warp m = warp_id (< batch_m) loads 4 contiguous floats per lane,
//              runs 7-stage H_128 butterfly in registers (`shfl.sync.bfly.b32`),
//              applies `svh * (1/sqrt(128))`, and either direct-stores (`p_mode==0`)
//              or scatter-accumulates `+= * w[m]` into `p_out[slot[m]]` (`p_mode!=0`).
// ============================================================================
.visible .entry exl3_mul1_w2_had128_scatter_tc_int_f32(
    .param .u64 p_trellis,
    .param .u64 p_x_rot,
    .param .u64 p_svh_f16,
    .param .u64 p_out,
    .param .u32 p_k_blocks,
    .param .u32 p_n_blocks,
    .param .u32 p_packed_u16,
    .param .u32 p_batch_m,
    .param .u32 p_mode,
    .param .u32 p_slots,
    .param .f32 p_w0,
    .param .f32 p_w1,
    .param .f32 p_w2,
    .param .f32 p_w3,
    .param .f32 p_w4,
    .param .f32 p_w5,
    .param .f32 p_w6,
    .param .f32 p_w7
)
{
    .shared .align 16 .u32 s_tile[512];
    .shared .align 16 .f32 s_had[1024];
    .reg .pred %p<6>;
    .reg .u16 %rs<4>;
    .reg .f16 %h<4>;
    .reg .u32 %r<44>;
    .reg .u32 %pf<4>;
    .reg .b32 %ma<4>;
    .reg .b32 %mb<2>;
    .reg .b32 %hc<2>;
    .reg .b32 %tp<2>;
    .reg .u64 %rd<22>;
    .reg .f32 %f<20>;
    .reg .f32 %d<4>;
    .reg .f32 %y<4>;
    .reg .f32 %rw, %wt;

    ld.param.u64 %rd0, [p_trellis];
    ld.param.u64 %rd1, [p_x_rot];
    ld.param.u64 %rd2, [p_svh_f16];
    ld.param.u64 %rd20, [p_out];
    ld.param.u32 %r0, [p_k_blocks];
    ld.param.u32 %r1, [p_n_blocks];
    ld.param.u32 %r2, [p_packed_u16];
    ld.param.u32 %r40, [p_batch_m];

    mov.u32 %r3, %ctaid.x;        // chunk = 0 .. (n_blocks/8 - 1)
    mov.u32 %r4, %tid.x;          // 0..255
    shr.u32 %r5, %r4, 5;          // warp_id 0..7
    and.b32 %r6, %r4, 31;         // lane 0..31

    shr.u32 %r7, %r2, 1;          // words = 8 * K
    shr.u32 %r36, %r7, 2;         // words_v4 = 2 * K
    shr.u32 %r8, %r2, 4;          // bits K in 1..=6

    mov.u64 %rd3, s_tile;
    shl.b32 %r10, %r5, 8;
    cvt.u64.u32 %rd4, %r10;
    add.u64 %rd3, %rd3, %rd4;     // warp_s_tile_base (256 B/warp)

    // Precompute lane's 3 contiguous big-endian word pointers & bit_off ONCE!
    shl.b32 %r19, %r6, 3;
    add.u32 %r19, %r19, 257;
    mul.lo.u32 %r20, %r19, %r8;
    sub.u32 %r20, %r20, 16;
    and.b32 %r21, %r20, 31;       // bit_off
    shr.u32 %r22, %r20, 5;
    setp.ge.u32 %p1, %r22, %r7;
    sub.u32 %r23, %r22, %r7;
    selp.u32 %r22, %r23, %r22, %p1;
    add.u32 %r23, %r22, 1;
    setp.ge.u32 %p1, %r23, %r7;
    selp.u32 %r23, 0, %r23, %p1;
    add.u32 %r24, %r23, 1;
    setp.ge.u32 %p1, %r24, %r7;
    selp.u32 %r24, 0, %r24, %p1;

    cvt.u64.u32 %rd10, %r22; shl.b64 %rd10, %rd10, 2; add.u64 %rd10, %rd3, %rd10;
    cvt.u64.u32 %rd11, %r23; shl.b64 %rd11, %rd11, 2; add.u64 %rd11, %rd3, %rd11;
    cvt.u64.u32 %rd12, %r24; shl.b64 %rd12, %rd12, 2; add.u64 %rd12, %rd3, %rd12;

    mov.b32 %hc0, 0x1eee1eee;
    mov.b32 %hc1, 0xc931c931;

    setp.lt.u32 %p1, %r6, %r36;
    cvt.u64.u32 %rd15, %r6;
    shl.b64 %rd15, %rd15, 4;
    add.u64 %rd8, %rd3, %rd15;

    // nb = chunk * 8 + warp_id; trellis_ptr(k=0, nb) = p_trellis + nb * packed_u16 * 2 + lane * 16
    shl.b32 %r14, %r3, 3;
    add.u32 %r14, %r14, %r5;
    mul.wide.u32 %rd5, %r14, %r2;
    shl.b64 %rd5, %rd5, 1;
    add.u64 %rd5, %rd0, %rd5;
    add.u64 %rd5, %rd5, %rd15;

    // trellis_step(k += 1) = n_blocks * packed_u16 * 2
    mul.wide.u32 %rd19, %r1, %r2;
    shl.b64 %rd19, %rd19, 1;

    cvt.u64.u32 %rd16, %r0; shl.b64 %rd16, %rd16, 6; // in_stride_bytes = k_blocks * 16 * 4
    cvt.u64.u32 %rd17, %r1; shl.b64 %rd17, %rd17, 6; // out_stride_bytes = n_blocks * 16 * 4

    // Fragment B pointer: col = groupID = lane >> 2 (token m in 0..7!), k = (lane&3)*2
    shr.u32 %r18, %r6, 2;         // groupID (0..7)
    setp.lt.u32 %p5, %r18, %r40;
    and.b32 %r11, %r6, 3;
    shl.b32 %r11, %r11, 1;        // 2 * tid_in_group (0, 2, 4, 6)
    cvt.u64.u32 %rd9, %r11;
    shl.b64 %rd9, %rd9, 2;
    cvt.u64.u32 %rd13, %r18;
    mul.lo.u64 %rd13, %rd13, %rd16;
    add.u64 %rd9, %rd9, %rd13;
    add.u64 %rd9, %rd1, %rd9;     // &x_rot[groupID, 2*t]

    mov.f32 %d0, 0.0;
    mov.f32 %d1, 0.0;
    mov.f32 %d2, 0.0;
    mov.f32 %d3, 0.0;

    mov.u32 %r13, 0;
    setp.lt.u32 %p0, %r13, %r0;
    @!%p0 bra L_W2_DONE;

    @%p1 ld.global.nc.v4.u32 {%pf0, %pf1, %pf2, %pf3}, [%rd5];

L_W2_LOOP:
    bar.warp.sync 0xffffffff;
    @%p1 st.shared.v4.u32 [%rd8], {%pf0, %pf1, %pf2, %pf3};
    bar.warp.sync 0xffffffff;

    add.u32 %r13, %r13, 1;
    setp.lt.u32 %p0, %r13, %r0;
    @!%p0 bra L_W2_COMP;
    add.u64 %rd5, %rd5, %rd19;
    @%p1 ld.global.nc.v4.u32 {%pf0, %pf1, %pf2, %pf3}, [%rd5];

L_W2_COMP:
    mov.b32 %mb0, 0;
    mov.b32 %mb1, 0;
    @%p5 ld.global.nc.v2.f32 {%f0, %f1}, [%rd9];
    @%p5 ld.global.nc.v2.f32 {%f2, %f3}, [%rd9 + 32];

    ld.shared.u32 %r25, [%rd10];
    ld.shared.u32 %r26, [%rd11];
    ld.shared.u32 %r27, [%rd12];
    shf.l.clamp.b32 %r28, %r26, %r25, %r21;
    shf.l.clamp.b32 %r29, %r27, %r26, %r21;

    shr.u32 %r30, %r28, 16; mul.lo.u32 %r31, %r30, 0x83DCD12D; dp4a.u32.u32 %r32, %r31, 0x01010101, 0x6400;
    shf.l.clamp.b32 %r28, %r29, %r28, %r8; shl.b32 %r29, %r29, %r8;
    shr.u32 %r30, %r28, 16; mul.lo.u32 %r31, %r30, 0x83DCD12D; dp4a.u32.u32 %r33, %r31, 0x01010101, 0x6400;
    prmt.b32 %tp0, %r32, %r33, 0x5410;
    fma.rn.f16x2 %ma0, %tp0, %hc0, %hc1;

    shf.l.clamp.b32 %r28, %r29, %r28, %r8; shl.b32 %r29, %r29, %r8;
    shr.u32 %r30, %r28, 16; mul.lo.u32 %r31, %r30, 0x83DCD12D; dp4a.u32.u32 %r32, %r31, 0x01010101, 0x6400;
    shf.l.clamp.b32 %r28, %r29, %r28, %r8; shl.b32 %r29, %r29, %r8;
    shr.u32 %r30, %r28, 16; mul.lo.u32 %r31, %r30, 0x83DCD12D; dp4a.u32.u32 %r33, %r31, 0x01010101, 0x6400;
    prmt.b32 %tp1, %r32, %r33, 0x5410;
    fma.rn.f16x2 %ma2, %tp1, %hc0, %hc1;

    shf.l.clamp.b32 %r28, %r29, %r28, %r8; shl.b32 %r29, %r29, %r8;
    shr.u32 %r30, %r28, 16; mul.lo.u32 %r31, %r30, 0x83DCD12D; dp4a.u32.u32 %r32, %r31, 0x01010101, 0x6400;
    shf.l.clamp.b32 %r28, %r29, %r28, %r8; shl.b32 %r29, %r29, %r8;
    shr.u32 %r30, %r28, 16; mul.lo.u32 %r31, %r30, 0x83DCD12D; dp4a.u32.u32 %r33, %r31, 0x01010101, 0x6400;
    prmt.b32 %tp0, %r32, %r33, 0x5410;
    fma.rn.f16x2 %ma1, %tp0, %hc0, %hc1;

    shf.l.clamp.b32 %r28, %r29, %r28, %r8; shl.b32 %r29, %r29, %r8;
    shr.u32 %r30, %r28, 16; mul.lo.u32 %r31, %r30, 0x83DCD12D; dp4a.u32.u32 %r32, %r31, 0x01010101, 0x6400;
    shf.l.clamp.b32 %r28, %r29, %r28, %r8;
    shr.u32 %r30, %r28, 16; mul.lo.u32 %r31, %r30, 0x83DCD12D; dp4a.u32.u32 %r33, %r31, 0x01010101, 0x6400;
    prmt.b32 %tp1, %r32, %r33, 0x5410;
    fma.rn.f16x2 %ma3, %tp1, %hc0, %hc1;

    @%p5 cvt.rn.f16x2.f32 %mb0, %f1, %f0;
    @%p5 cvt.rn.f16x2.f32 %mb1, %f3, %f2;

    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32
        {%d0, %d1, %d2, %d3},
        {%ma0, %ma1, %ma2, %ma3},
        {%mb0, %mb1},
        {%d0, %d1, %d2, %d3};

    add.u64 %rd9, %rd9, 64;
    @%p0 bra L_W2_LOOP;

L_W2_DONE:
    // Phase 2: Store warp w's 16x8 accumulator tile directly into s_had[m][w*16 + c] (0 races!)
    shl.b32 %r35, %r11, 7;        // (2*t) * 128
    shl.b32 %r39, %r5, 4;         // w * 16
    add.u32 %r39, %r39, %r35;
    add.u32 %r39, %r39, %r18;     // + groupID
    mov.u64 %rd14, s_had;
    cvt.u64.u32 %rd18, %r39; shl.b64 %rd18, %rd18, 2;
    add.u64 %rd14, %rd14, %rd18;

    st.shared.f32 [%rd14 +   0], %d0;  // m = 2*t,     col = w*16 + groupID
    st.shared.f32 [%rd14 +  32], %d2;  // m = 2*t,     col = w*16 + groupID + 8
    st.shared.f32 [%rd14 + 512], %d1;  // m = 2*t + 1, col = w*16 + groupID
    st.shared.f32 [%rd14 + 544], %d3;  // m = 2*t + 1, col = w*16 + groupID + 8

    bar.sync 0;

    // Phase 3: Warp m = warp_id (< batch_m) runs 128-pt Hadamard in registers + svh + store/scatter!
    setp.ge.u32 %p1, %r5, %r40;
    @%p1 bra L_W2_EX;

    shl.b32 %r35, %r5, 7;         // m * 128
    shl.b32 %r38, %r6, 2;         // lane * 4
    add.u32 %r39, %r35, %r38;
    mov.u64 %rd14, s_had;
    cvt.u64.u32 %rd18, %r39; shl.b64 %rd18, %rd18, 2;
    add.u64 %rd14, %rd14, %rd18;
    ld.shared.v4.f32 {%f0, %f1, %f2, %f3}, [%rd14];

    // Pre-issue svh_f16 load at col = chunk * 128 + lane * 4
    shl.b32 %r37, %r3, 7;
    add.u32 %r37, %r37, %r38;     // col
    cvt.u64.u32 %rd6, %r37; shl.b64 %rd6, %rd6, 1;
    add.u64 %rd7, %rd2, %rd6;
    ld.global.nc.v2.u32 {%r10, %r11}, [%rd7];

    // 128-pt Sylvester Hadamard (4-pt local + 5 warp-shuffle butterfly stages!)
    add.f32 %f8, %f0, %f1; sub.f32 %f9, %f0, %f1;
    add.f32 %f10, %f2, %f3; sub.f32 %f11, %f2, %f3;
    add.f32 %f0, %f8, %f10; add.f32 %f1, %f9, %f11;
    sub.f32 %f2, %f8, %f10; sub.f32 %f3, %f9, %f11;

    shfl.sync.bfly.b32 %f12, %f0, 1, 0x1f, 0xffffffff; shfl.sync.bfly.b32 %f13, %f1, 1, 0x1f, 0xffffffff;
    shfl.sync.bfly.b32 %f14, %f2, 1, 0x1f, 0xffffffff; shfl.sync.bfly.b32 %f15, %f3, 1, 0x1f, 0xffffffff;
    and.b32 %r14, %r6, 1; setp.ne.u32 %p1, %r14, 0;
    @%p1 neg.f32 %f0, %f0; @%p1 neg.f32 %f1, %f1; @%p1 neg.f32 %f2, %f2; @%p1 neg.f32 %f3, %f3;
    add.f32 %f0, %f0, %f12; add.f32 %f1, %f1, %f13; add.f32 %f2, %f2, %f14; add.f32 %f3, %f3, %f15;

    shfl.sync.bfly.b32 %f12, %f0, 2, 0x1f, 0xffffffff; shfl.sync.bfly.b32 %f13, %f1, 2, 0x1f, 0xffffffff;
    shfl.sync.bfly.b32 %f14, %f2, 2, 0x1f, 0xffffffff; shfl.sync.bfly.b32 %f15, %f3, 2, 0x1f, 0xffffffff;
    and.b32 %r14, %r6, 2; setp.ne.u32 %p1, %r14, 0;
    @%p1 neg.f32 %f0, %f0; @%p1 neg.f32 %f1, %f1; @%p1 neg.f32 %f2, %f2; @%p1 neg.f32 %f3, %f3;
    add.f32 %f0, %f0, %f12; add.f32 %f1, %f1, %f13; add.f32 %f2, %f2, %f14; add.f32 %f3, %f3, %f15;

    shfl.sync.bfly.b32 %f12, %f0, 4, 0x1f, 0xffffffff; shfl.sync.bfly.b32 %f13, %f1, 4, 0x1f, 0xffffffff;
    shfl.sync.bfly.b32 %f14, %f2, 4, 0x1f, 0xffffffff; shfl.sync.bfly.b32 %f15, %f3, 4, 0x1f, 0xffffffff;
    and.b32 %r14, %r6, 4; setp.ne.u32 %p1, %r14, 0;
    @%p1 neg.f32 %f0, %f0; @%p1 neg.f32 %f1, %f1; @%p1 neg.f32 %f2, %f2; @%p1 neg.f32 %f3, %f3;
    add.f32 %f0, %f0, %f12; add.f32 %f1, %f1, %f13; add.f32 %f2, %f2, %f14; add.f32 %f3, %f3, %f15;

    shfl.sync.bfly.b32 %f12, %f0, 8, 0x1f, 0xffffffff; shfl.sync.bfly.b32 %f13, %f1, 8, 0x1f, 0xffffffff;
    shfl.sync.bfly.b32 %f14, %f2, 8, 0x1f, 0xffffffff; shfl.sync.bfly.b32 %f15, %f3, 8, 0x1f, 0xffffffff;
    and.b32 %r14, %r6, 8; setp.ne.u32 %p1, %r14, 0;
    @%p1 neg.f32 %f0, %f0; @%p1 neg.f32 %f1, %f1; @%p1 neg.f32 %f2, %f2; @%p1 neg.f32 %f3, %f3;
    add.f32 %f0, %f0, %f12; add.f32 %f1, %f1, %f13; add.f32 %f2, %f2, %f14; add.f32 %f3, %f3, %f15;

    shfl.sync.bfly.b32 %f12, %f0, 16, 0x1f, 0xffffffff; shfl.sync.bfly.b32 %f13, %f1, 16, 0x1f, 0xffffffff;
    shfl.sync.bfly.b32 %f14, %f2, 16, 0x1f, 0xffffffff; shfl.sync.bfly.b32 %f15, %f3, 16, 0x1f, 0xffffffff;
    and.b32 %r14, %r6, 16; setp.ne.u32 %p1, %r14, 0;
    @%p1 neg.f32 %f0, %f0; @%p1 neg.f32 %f1, %f1; @%p1 neg.f32 %f2, %f2; @%p1 neg.f32 %f3, %f3;
    add.f32 %f0, %f0, %f12; add.f32 %f1, %f1, %f13; add.f32 %f2, %f2, %f14; add.f32 %f3, %f3, %f15;

    cvt.u16.u32 %rs0, %r10; shr.u32 %r12, %r10, 16; cvt.u16.u32 %rs1, %r12;
    cvt.u16.u32 %rs2, %r11; shr.u32 %r13, %r11, 16; cvt.u16.u32 %rs3, %r13;
    mov.b16 %h0, %rs0; cvt.f32.f16 %f4, %h0;
    mov.b16 %h1, %rs1; cvt.f32.f16 %f5, %h1;
    mov.b16 %h2, %rs2; cvt.f32.f16 %f6, %h2;
    mov.b16 %h3, %rs3; cvt.f32.f16 %f7, %h3;

    ld.param.u32 %r41, [p_mode];
    setp.ne.u32 %p2, %r41, 0;
    @%p2 bra L_W2_SCATTER;

    // Mode 0: Direct store `p_out[m * out_dim + col] = H_128(y) * svh * (1/sqrt(128))`
    mov.f32 %f16, 0f3DB504F3;
    mul.f32 %f4, %f4, %f16; mul.f32 %f5, %f5, %f16;
    mul.f32 %f6, %f6, %f16; mul.f32 %f7, %f7, %f16;
    mul.f32 %f0, %f0, %f4;  mul.f32 %f1, %f1, %f5;
    mul.f32 %f2, %f2, %f6;  mul.f32 %f3, %f3, %f7;

    cvt.u64.u32 %rd21, %r5;
    mul.lo.u64 %rd21, %rd21, %rd17;
    cvt.u64.u32 %rd18, %r37; shl.b64 %rd18, %rd18, 2;
    add.u64 %rd21, %rd21, %rd18;
    add.u64 %rd21, %rd20, %rd21;
    st.global.v4.f32 [%rd21], {%f0, %f1, %f2, %f3};
    ret;

L_W2_SCATTER:
    // Mode 1: Scatter-accumulate `p_out[slot[m] * out_dim + col] += H_128(y) * svh * (1/sqrt(128)) * w[m]`
    ld.param.u32 %r42, [p_slots];
    shl.b32 %r43, %r5, 2;
    shr.u32 %r42, %r42, %r43;
    and.b32 %r42, %r42, 15;       // dst_m

    ld.param.f32 %rw, [p_w0];
    ld.param.f32 %wt, [p_w1]; setp.eq.u32 %p3, %r5, 1; selp.f32 %rw, %wt, %rw, %p3;
    ld.param.f32 %wt, [p_w2]; setp.eq.u32 %p3, %r5, 2; selp.f32 %rw, %wt, %rw, %p3;
    ld.param.f32 %wt, [p_w3]; setp.eq.u32 %p3, %r5, 3; selp.f32 %rw, %wt, %rw, %p3;
    ld.param.f32 %wt, [p_w4]; setp.eq.u32 %p3, %r5, 4; selp.f32 %rw, %wt, %rw, %p3;
    ld.param.f32 %wt, [p_w5]; setp.eq.u32 %p3, %r5, 5; selp.f32 %rw, %wt, %rw, %p3;
    ld.param.f32 %wt, [p_w6]; setp.eq.u32 %p3, %r5, 6; selp.f32 %rw, %wt, %rw, %p3;
    ld.param.f32 %wt, [p_w7]; setp.eq.u32 %p3, %r5, 7; selp.f32 %rw, %wt, %rw, %p3;

    mul.f32 %f16, %rw, 0f3DB504F3;
    mul.f32 %f4, %f4, %f16; mul.f32 %f5, %f5, %f16;
    mul.f32 %f6, %f6, %f16; mul.f32 %f7, %f7, %f16;

    cvt.u64.u32 %rd21, %r42;
    mul.lo.u64 %rd21, %rd21, %rd17;
    cvt.u64.u32 %rd18, %r37; shl.b64 %rd18, %rd18, 2;
    add.u64 %rd21, %rd21, %rd18;
    add.u64 %rd21, %rd20, %rd21;

    ld.global.v4.f32 {%y0, %y1, %y2, %y3}, [%rd21];
    fma.rn.f32 %y0, %f0, %f4, %y0;
    fma.rn.f32 %y1, %f1, %f5, %y1;
    fma.rn.f32 %y2, %f2, %f6, %y2;
    fma.rn.f32 %y3, %f3, %f7, %y3;
    st.global.v4.f32 [%rd21], {%y0, %y1, %y2, %y3};

L_W2_EX:
    ret;
}

// ============================================================================
// 39. q8_triple_gemm_batch_f32: Triple Q8 Batched Router GEMM in 1 launch!
//     Computes `gate[l]`, `gate[l+1]`, AND `gate[l+2]` on the same `d_x [M<=8, D]`
//     in 1 single launch (`grid_x = ceil(rows/4), grid_y = 3, block_x = 128`),
//     powering BOTH `PredDMA` (`l+1` RAM-hit pre-DMA) AND 2-layer-ahead `PredA2`
//     (`l+2` NVMe prefetch with 2x lead time = 0 ms pf_wait!).
// ============================================================================
.visible .entry q8_triple_gemm_batch_f32(
    .param .u64 p_w0_i8,
    .param .u64 p_s0_f32,
    .param .u64 p_w1_i8,
    .param .u64 p_s1_f32,
    .param .u64 p_w2_i8,
    .param .u64 p_s2_f32,
    .param .u64 p_x_f32,
    .param .u64 p_y0_f32,
    .param .u64 p_y1_f32,
    .param .u64 p_y2_f32,
    .param .u32 p_rows,
    .param .u32 p_cols,
    .param .u32 p_batch_m
)
{
    .reg .pred %p<6>;
    .reg .s32 %s<4>;
    .reg .u32 %r<16>;
    .reg .u64 %rd<18>;
    .reg .f32 %f<12>;
    .reg .f32 %a<8>;

    mov.u32 %r9, %ctaid.y;
    setp.eq.u32 %p4, %r9, 0;
    setp.eq.u32 %p5, %r9, 1;
    ld.param.u64 %rd13, [p_w0_i8];  ld.param.u64 %rd14, [p_w1_i8];  ld.param.u64 %rd15, [p_w2_i8];
    selp.u64 %rd0, %rd14, %rd15, %p5; selp.u64 %rd0, %rd13, %rd0, %p4;
    ld.param.u64 %rd13, [p_s0_f32]; ld.param.u64 %rd14, [p_s1_f32]; ld.param.u64 %rd15, [p_s2_f32];
    selp.u64 %rd1, %rd14, %rd15, %p5; selp.u64 %rd1, %rd13, %rd1, %p4;
    ld.param.u64 %rd2,  [p_x_f32];
    ld.param.u64 %rd13, [p_y0_f32]; ld.param.u64 %rd14, [p_y1_f32]; ld.param.u64 %rd15, [p_y2_f32];
    selp.u64 %rd3, %rd14, %rd15, %p5; selp.u64 %rd3, %rd13, %rd3, %p4;
    ld.param.u32 %r0, [p_rows];
    ld.param.u32 %r1, [p_cols];
    ld.param.u32 %r2, [p_batch_m];

    mov.u32 %r3, %ctaid.x;
    mov.u32 %r4, %tid.x;
    shr.u32 %r5, %r4, 5;
    and.b32 %r6, %r4, 31;
    shl.b32 %r7, %r3, 2;
    add.u32 %r7, %r7, %r5;
    setp.ge.u32 %p0, %r7, %r0;
    @%p0 bra L_Q8T_EX;

    mul.wide.u32 %rd4, %r7, %r1;
    add.u64 %rd4, %rd0, %rd4;
    cvt.u64.u32 %rd10, %r1; shl.b64 %rd10, %rd10, 2;

    mov.f32 %a0, 0.0; mov.f32 %a1, 0.0; mov.f32 %a2, 0.0; mov.f32 %a3, 0.0;
    mov.f32 %a4, 0.0; mov.f32 %a5, 0.0; mov.f32 %a6, 0.0; mov.f32 %a7, 0.0;

    shl.b32 %r8, %r6, 2;
L_Q8T_LOOP:
    setp.ge.u32 %p1, %r8, %r1;
    @%p1 bra L_Q8T_RED;
    cvt.u64.u32 %rd5, %r8;
    add.u64 %rd6, %rd4, %rd5;
    ld.global.nc.u32 %r11, [%rd6];

    bfe.s32 %s0, %r11,  0, 8; cvt.rn.f32.s32 %f0, %s0;
    bfe.s32 %s1, %r11,  8, 8; cvt.rn.f32.s32 %f1, %s1;
    bfe.s32 %s2, %r11, 16, 8; cvt.rn.f32.s32 %f2, %s2;
    bfe.s32 %s3, %r11, 24, 8; cvt.rn.f32.s32 %f3, %s3;

    shl.b64 %rd7, %rd5, 2; add.u64 %rd7, %rd2, %rd7;
    ld.global.nc.v4.f32 {%f4, %f5, %f6, %f7}, [%rd7];
    fma.rn.f32 %a0, %f0, %f4, %a0; fma.rn.f32 %a0, %f1, %f5, %a0;
    fma.rn.f32 %a0, %f2, %f6, %a0; fma.rn.f32 %a0, %f3, %f7, %a0;

    setp.le.u32 %p2, %r2, 1; @%p2 bra L_Q8T_NEXT;
    add.u64 %rd7, %rd7, %rd10; ld.global.nc.v4.f32 {%f4, %f5, %f6, %f7}, [%rd7];
    fma.rn.f32 %a1, %f0, %f4, %a1; fma.rn.f32 %a1, %f1, %f5, %a1;
    fma.rn.f32 %a1, %f2, %f6, %a1; fma.rn.f32 %a1, %f3, %f7, %a1;

    setp.le.u32 %p2, %r2, 2; @%p2 bra L_Q8T_NEXT;
    add.u64 %rd7, %rd7, %rd10; ld.global.nc.v4.f32 {%f4, %f5, %f6, %f7}, [%rd7];
    fma.rn.f32 %a2, %f0, %f4, %a2; fma.rn.f32 %a2, %f1, %f5, %a2;
    fma.rn.f32 %a2, %f2, %f6, %a2; fma.rn.f32 %a2, %f3, %f7, %a2;

    setp.le.u32 %p2, %r2, 3; @%p2 bra L_Q8T_NEXT;
    add.u64 %rd7, %rd7, %rd10; ld.global.nc.v4.f32 {%f4, %f5, %f6, %f7}, [%rd7];
    fma.rn.f32 %a3, %f0, %f4, %a3; fma.rn.f32 %a3, %f1, %f5, %a3;
    fma.rn.f32 %a3, %f2, %f6, %a3; fma.rn.f32 %a3, %f3, %f7, %a3;

    setp.le.u32 %p2, %r2, 4; @%p2 bra L_Q8T_NEXT;
    add.u64 %rd7, %rd7, %rd10; ld.global.nc.v4.f32 {%f4, %f5, %f6, %f7}, [%rd7];
    fma.rn.f32 %a4, %f0, %f4, %a4; fma.rn.f32 %a4, %f1, %f5, %a4;
    fma.rn.f32 %a4, %f2, %f6, %a4; fma.rn.f32 %a4, %f3, %f7, %a4;

    setp.le.u32 %p2, %r2, 5; @%p2 bra L_Q8T_NEXT;
    add.u64 %rd7, %rd7, %rd10; ld.global.nc.v4.f32 {%f4, %f5, %f6, %f7}, [%rd7];
    fma.rn.f32 %a5, %f0, %f4, %a5; fma.rn.f32 %a5, %f1, %f5, %a5;
    fma.rn.f32 %a5, %f2, %f6, %a5; fma.rn.f32 %a5, %f3, %f7, %a5;

    setp.le.u32 %p2, %r2, 6; @%p2 bra L_Q8T_NEXT;
    add.u64 %rd7, %rd7, %rd10; ld.global.nc.v4.f32 {%f4, %f5, %f6, %f7}, [%rd7];
    fma.rn.f32 %a6, %f0, %f4, %a6; fma.rn.f32 %a6, %f1, %f5, %a6;
    fma.rn.f32 %a6, %f2, %f6, %a6; fma.rn.f32 %a6, %f3, %f7, %a6;

    setp.le.u32 %p2, %r2, 7; @%p2 bra L_Q8T_NEXT;
    add.u64 %rd7, %rd7, %rd10; ld.global.nc.v4.f32 {%f4, %f5, %f6, %f7}, [%rd7];
    fma.rn.f32 %a7, %f0, %f4, %a7; fma.rn.f32 %a7, %f1, %f5, %a7;
    fma.rn.f32 %a7, %f2, %f6, %a7; fma.rn.f32 %a7, %f3, %f7, %a7;

L_Q8T_NEXT:
    add.u32 %r8, %r8, 128;
    bra L_Q8T_LOOP;

L_Q8T_RED:
    cvt.u64.u32 %rd8, %r7; shl.b64 %rd8, %rd8, 2;
    add.u64 %rd9, %rd1, %rd8;
    ld.global.nc.f32 %f9, [%rd9];
    cvt.u64.u32 %rd11, %r0; shl.b64 %rd11, %rd11, 2;
    add.u64 %rd12, %rd3, %rd8;
    setp.eq.u32 %p3, %r6, 0;

    shfl.sync.bfly.b32 %f8, %a0, 16, 0x1f, 0xffffffff; add.f32 %a0, %a0, %f8;
    shfl.sync.bfly.b32 %f8, %a0,  8, 0x1f, 0xffffffff; add.f32 %a0, %a0, %f8;
    shfl.sync.bfly.b32 %f8, %a0,  4, 0x1f, 0xffffffff; add.f32 %a0, %a0, %f8;
    shfl.sync.bfly.b32 %f8, %a0,  2, 0x1f, 0xffffffff; add.f32 %a0, %a0, %f8;
    shfl.sync.bfly.b32 %f8, %a0,  1, 0x1f, 0xffffffff; add.f32 %a0, %a0, %f8;
    mul.f32 %a0, %a0, %f9;
    @%p3 st.global.f32 [%rd12], %a0;

    setp.le.u32 %p2, %r2, 1; @%p2 bra L_Q8T_EX;
    shfl.sync.bfly.b32 %f8, %a1, 16, 0x1f, 0xffffffff; add.f32 %a1, %a1, %f8;
    shfl.sync.bfly.b32 %f8, %a1,  8, 0x1f, 0xffffffff; add.f32 %a1, %a1, %f8;
    shfl.sync.bfly.b32 %f8, %a1,  4, 0x1f, 0xffffffff; add.f32 %a1, %a1, %f8;
    shfl.sync.bfly.b32 %f8, %a1,  2, 0x1f, 0xffffffff; add.f32 %a1, %a1, %f8;
    shfl.sync.bfly.b32 %f8, %a1,  1, 0x1f, 0xffffffff; add.f32 %a1, %a1, %f8;
    mul.f32 %a1, %a1, %f9; add.u64 %rd12, %rd12, %rd11;
    @%p3 st.global.f32 [%rd12], %a1;

    setp.le.u32 %p2, %r2, 2; @%p2 bra L_Q8T_EX;
    shfl.sync.bfly.b32 %f8, %a2, 16, 0x1f, 0xffffffff; add.f32 %a2, %a2, %f8;
    shfl.sync.bfly.b32 %f8, %a2,  8, 0x1f, 0xffffffff; add.f32 %a2, %a2, %f8;
    shfl.sync.bfly.b32 %f8, %a2,  4, 0x1f, 0xffffffff; add.f32 %a2, %a2, %f8;
    shfl.sync.bfly.b32 %f8, %a2,  2, 0x1f, 0xffffffff; add.f32 %a2, %a2, %f8;
    shfl.sync.bfly.b32 %f8, %a2,  1, 0x1f, 0xffffffff; add.f32 %a2, %a2, %f8;
    mul.f32 %a2, %a2, %f9; add.u64 %rd12, %rd12, %rd11;
    @%p3 st.global.f32 [%rd12], %a2;

    setp.le.u32 %p2, %r2, 3; @%p2 bra L_Q8T_EX;
    shfl.sync.bfly.b32 %f8, %a3, 16, 0x1f, 0xffffffff; add.f32 %a3, %a3, %f8;
    shfl.sync.bfly.b32 %f8, %a3,  8, 0x1f, 0xffffffff; add.f32 %a3, %a3, %f8;
    shfl.sync.bfly.b32 %f8, %a3,  4, 0x1f, 0xffffffff; add.f32 %a3, %a3, %f8;
    shfl.sync.bfly.b32 %f8, %a3,  2, 0x1f, 0xffffffff; add.f32 %a3, %a3, %f8;
    shfl.sync.bfly.b32 %f8, %a3,  1, 0x1f, 0xffffffff; add.f32 %a3, %a3, %f8;
    mul.f32 %a3, %a3, %f9; add.u64 %rd12, %rd12, %rd11;
    @%p3 st.global.f32 [%rd12], %a3;

    setp.le.u32 %p2, %r2, 4; @%p2 bra L_Q8T_EX;
    shfl.sync.bfly.b32 %f8, %a4, 16, 0x1f, 0xffffffff; add.f32 %a4, %a4, %f8;
    shfl.sync.bfly.b32 %f8, %a4,  8, 0x1f, 0xffffffff; add.f32 %a4, %a4, %f8;
    shfl.sync.bfly.b32 %f8, %a4,  4, 0x1f, 0xffffffff; add.f32 %a4, %a4, %f8;
    shfl.sync.bfly.b32 %f8, %a4,  2, 0x1f, 0xffffffff; add.f32 %a4, %a4, %f8;
    shfl.sync.bfly.b32 %f8, %a4,  1, 0x1f, 0xffffffff; add.f32 %a4, %a4, %f8;
    mul.f32 %a4, %a4, %f9; add.u64 %rd12, %rd12, %rd11;
    @%p3 st.global.f32 [%rd12], %a4;

    setp.le.u32 %p2, %r2, 5; @%p2 bra L_Q8T_EX;
    shfl.sync.bfly.b32 %f8, %a5, 16, 0x1f, 0xffffffff; add.f32 %a5, %a5, %f8;
    shfl.sync.bfly.b32 %f8, %a5,  8, 0x1f, 0xffffffff; add.f32 %a5, %a5, %f8;
    shfl.sync.bfly.b32 %f8, %a5,  4, 0x1f, 0xffffffff; add.f32 %a5, %a5, %f8;
    shfl.sync.bfly.b32 %f8, %a5,  2, 0x1f, 0xffffffff; add.f32 %a5, %a5, %f8;
    shfl.sync.bfly.b32 %f8, %a5,  1, 0x1f, 0xffffffff; add.f32 %a5, %a5, %f8;
    mul.f32 %a5, %a5, %f9; add.u64 %rd12, %rd12, %rd11;
    @%p3 st.global.f32 [%rd12], %a5;

    setp.le.u32 %p2, %r2, 6; @%p2 bra L_Q8T_EX;
    shfl.sync.bfly.b32 %f8, %a6, 16, 0x1f, 0xffffffff; add.f32 %a6, %a6, %f8;
    shfl.sync.bfly.b32 %f8, %a6,  8, 0x1f, 0xffffffff; add.f32 %a6, %a6, %f8;
    shfl.sync.bfly.b32 %f8, %a6,  4, 0x1f, 0xffffffff; add.f32 %a6, %a6, %f8;
    shfl.sync.bfly.b32 %f8, %a6,  2, 0x1f, 0xffffffff; add.f32 %a6, %a6, %f8;
    shfl.sync.bfly.b32 %f8, %a6,  1, 0x1f, 0xffffffff; add.f32 %a6, %a6, %f8;
    mul.f32 %a6, %a6, %f9; add.u64 %rd12, %rd12, %rd11;
    @%p3 st.global.f32 [%rd12], %a6;

    setp.le.u32 %p2, %r2, 7; @%p2 bra L_Q8T_EX;
    shfl.sync.bfly.b32 %f8, %a7, 16, 0x1f, 0xffffffff; add.f32 %a7, %a7, %f8;
    shfl.sync.bfly.b32 %f8, %a7,  8, 0x1f, 0xffffffff; add.f32 %a7, %a7, %f8;
    shfl.sync.bfly.b32 %f8, %a7,  4, 0x1f, 0xffffffff; add.f32 %a7, %a7, %f8;
    shfl.sync.bfly.b32 %f8, %a7,  2, 0x1f, 0xffffffff; add.f32 %a7, %a7, %f8;
    shfl.sync.bfly.b32 %f8, %a7,  1, 0x1f, 0xffffffff; add.f32 %a7, %a7, %f8;
    mul.f32 %a7, %a7, %f9; add.u64 %rd12, %rd12, %rd11;
    @%p3 st.global.f32 [%rd12], %a7;

L_Q8T_EX:
    ret;
}

// ============================================================================
// 40. exl3_to_q4_tc_g64: On-GPU Boot-Time EXL3 (5/6-bpw) -> Q4_TC (4.25-bpw)
//     Hadamard-Basis Tensor-Core Compressor!
//     - Converts one 16x64 super-tile (kg in 0..k_blocks/4, nb in 0..n_blocks)
//       per warp (grid_x = n_blocks, grid_y = k_blocks/4, block_x = 32).
//     - Weights ALREADY live in EXL3's Hadamard-rotated Gaussian basis (suh/svh
//       untouched, 0 channel outliers -> >24.5 dB SQNR!).
//     - Stores 8 symmetric 4-bit weights (-7..+7 biased by +8 -> 1..15) per lane
//       in EXACT mma.sync.m16n8k16 Fragment-A bit-interleaved layout:
//         bits  0.. 3: q0 (%ma0.lo)   bits 16..19: q1 (%ma0.hi)
//         bits  4.. 7: q2 (%ma2.lo)   bits 20..23: q3 (%ma2.hi)
//         bits  8..11: q4 (%ma1.lo)   bits 24..27: q5 (%ma1.hi)
//         bits 12..15: q6 (%ma3.lo)   bits 28..31: q7 (%ma3.hi)
//     - Layout:
//         d_q4     : [k_groups, n_blocks, 4, 32] u32 (512 B contiguous per super-tile)
//         d_scales : [k_groups, n_blocks, 8]     u32 (packed f16x2(s_lo, s_hi))
// ============================================================================
.visible .entry exl3_to_q4_tc_g64(
    .param .u64 p_trellis,
    .param .u64 p_q4,
    .param .u64 p_scales,
    .param .u32 p_k_blocks,
    .param .u32 p_n_blocks,
    .param .u32 p_packed_u16
)
{
    .shared .align 16 .u32 s_tile[64];     // 256 B EXL3 16x16 tile
    .shared .align 16 .f32 s_w[1024];      // 4 sub-tiles * 32 lanes * 8 f32 weights (4096 B)
    .reg .pred %p<4>;
    .reg .u16 %rs<4>;
    .reg .f16 %h<4>;
    .reg .u32 %r<42>;
    .reg .u64 %rd<18>;
    .reg .f32 %f<16>;
    .reg .f32 %w<8>;

    ld.param.u64 %rd0, [p_trellis];
    ld.param.u64 %rd1, [p_q4];
    ld.param.u64 %rd2, [p_scales];
    ld.param.u32 %r0, [p_k_blocks];
    ld.param.u32 %r1, [p_n_blocks];
    ld.param.u32 %r2, [p_packed_u16];

    mov.u32 %r3, %ctaid.x;        // nb
    mov.u32 %r4, %ctaid.y;        // kg (0..k_blocks/4 - 1)
    mov.u32 %r6, %tid.x;          // lane 0..31
    shr.u32 %r18, %r6, 2;         // groupID 0..7
    and.b32 %r11, %r6, 3;         // t 0..3

    shr.u32 %r7, %r2, 1;          // words = 8 * K
    shr.u32 %r36, %r7, 2;         // words_v4 = 2 * K
    shr.u32 %r8, %r2, 4;          // bits K in 1..=6

    mov.u64 %rd3, s_tile;
    shl.b32 %r19, %r6, 3;
    add.u32 %r19, %r19, 257;
    mul.lo.u32 %r20, %r19, %r8;
    sub.u32 %r20, %r20, 16;
    and.b32 %r21, %r20, 31;       // bit_off
    shr.u32 %r22, %r20, 5;
    setp.ge.u32 %p1, %r22, %r7;
    sub.u32 %r23, %r22, %r7;
    selp.u32 %r22, %r23, %r22, %p1;
    add.u32 %r23, %r22, 1;
    setp.ge.u32 %p1, %r23, %r7;
    selp.u32 %r23, 0, %r23, %p1;
    add.u32 %r24, %r23, 1;
    setp.ge.u32 %p1, %r24, %r7;
    selp.u32 %r24, 0, %r24, %p1;

    cvt.u64.u32 %rd10, %r22; shl.b64 %rd10, %rd10, 2; add.u64 %rd10, %rd3, %rd10;
    cvt.u64.u32 %rd11, %r23; shl.b64 %rd11, %rd11, 2; add.u64 %rd11, %rd3, %rd11;
    cvt.u64.u32 %rd12, %r24; shl.b64 %rd12, %rd12, 2; add.u64 %rd12, %rd3, %rd12;

    mov.u16 %rs2, 0x1eee;
    mov.u16 %rs3, 0xc931;
    mov.b16 %h2, %rs2;
    mov.b16 %h3, %rs3;

    setp.lt.u32 %p1, %r6, %r36;
    cvt.u64.u32 %rd15, %r6; shl.b64 %rd15, %rd15, 4;
    add.u64 %rd8, %rd3, %rd15;    // s_tile + lane * 16

    // Global trellis pointer for kb0 = kg * 4, nb
    shl.b32 %r14, %r4, 2;         // kb0 = kg * 4
    mad.lo.u32 %r15, %r14, %r1, %r3;
    mul.wide.u32 %rd5, %r15, %r2;
    shl.b64 %rd5, %rd5, 1;
    add.u64 %rd5, %rd0, %rd5;
    add.u64 %rd5, %rd5, %rd15;

    mul.wide.u32 %rd14, %r1, %r2;
    shl.b64 %rd14, %rd14, 1;      // stride between consecutive kb tiles (bytes)

    mov.f32 %f0, 0.0;             // amax_lo (row = groupID)
    mov.f32 %f1, 0.0;             // amax_hi (row = groupID + 8)

    mov.u64 %rd9, s_w;
    cvt.u64.u32 %rd16, %r6; shl.b64 %rd16, %rd16, 5; // lane * 8 * 4 = lane * 32 B
    add.u64 %rd9, %rd9, %rd16;

    mov.u32 %r13, 0;              // sub = 0..3
L_Q4C_DEC:
    bar.warp.sync 0xffffffff;
    @%p1 ld.global.nc.v4.u32 {%r34, %r35, %r37, %r38}, [%rd5];
    @%p1 st.shared.v4.u32 [%rd8], {%r34, %r35, %r37, %r38};
    bar.warp.sync 0xffffffff;

    ld.shared.u32 %r25, [%rd10];
    ld.shared.u32 %r26, [%rd11];
    ld.shared.u32 %r27, [%rd12];
    shf.l.clamp.b32 %r28, %r26, %r25, %r21;
    shf.l.clamp.b32 %r29, %r27, %r26, %r21;

    shr.u32 %r30, %r28, 16; mul.lo.u32 %r31, %r30, 0x83DCD12D; dp4a.u32.u32 %r32, %r31, 0x01010101, 0x6400;
    cvt.u16.u32 %rs0, %r32; mov.b16 %h0, %rs0; fma.rn.f16 %h1, %h0, %h2, %h3; cvt.f32.f16 %w0, %h1;
    abs.f32 %f2, %w0; max.f32 %f0, %f0, %f2;

    shf.l.clamp.b32 %r28, %r29, %r28, %r8; shl.b32 %r29, %r29, %r8;
    shr.u32 %r30, %r28, 16; mul.lo.u32 %r31, %r30, 0x83DCD12D; dp4a.u32.u32 %r32, %r31, 0x01010101, 0x6400;
    cvt.u16.u32 %rs0, %r32; mov.b16 %h0, %rs0; fma.rn.f16 %h1, %h0, %h2, %h3; cvt.f32.f16 %w1, %h1;
    abs.f32 %f2, %w1; max.f32 %f0, %f0, %f2;

    shf.l.clamp.b32 %r28, %r29, %r28, %r8; shl.b32 %r29, %r29, %r8;
    shr.u32 %r30, %r28, 16; mul.lo.u32 %r31, %r30, 0x83DCD12D; dp4a.u32.u32 %r32, %r31, 0x01010101, 0x6400;
    cvt.u16.u32 %rs0, %r32; mov.b16 %h0, %rs0; fma.rn.f16 %h1, %h0, %h2, %h3; cvt.f32.f16 %w2, %h1;
    abs.f32 %f2, %w2; max.f32 %f0, %f0, %f2;

    shf.l.clamp.b32 %r28, %r29, %r28, %r8; shl.b32 %r29, %r29, %r8;
    shr.u32 %r30, %r28, 16; mul.lo.u32 %r31, %r30, 0x83DCD12D; dp4a.u32.u32 %r32, %r31, 0x01010101, 0x6400;
    cvt.u16.u32 %rs0, %r32; mov.b16 %h0, %rs0; fma.rn.f16 %h1, %h0, %h2, %h3; cvt.f32.f16 %w3, %h1;
    abs.f32 %f2, %w3; max.f32 %f0, %f0, %f2;

    shf.l.clamp.b32 %r28, %r29, %r28, %r8; shl.b32 %r29, %r29, %r8;
    shr.u32 %r30, %r28, 16; mul.lo.u32 %r31, %r30, 0x83DCD12D; dp4a.u32.u32 %r32, %r31, 0x01010101, 0x6400;
    cvt.u16.u32 %rs0, %r32; mov.b16 %h0, %rs0; fma.rn.f16 %h1, %h0, %h2, %h3; cvt.f32.f16 %w4, %h1;
    abs.f32 %f2, %w4; max.f32 %f1, %f1, %f2;

    shf.l.clamp.b32 %r28, %r29, %r28, %r8; shl.b32 %r29, %r29, %r8;
    shr.u32 %r30, %r28, 16; mul.lo.u32 %r31, %r30, 0x83DCD12D; dp4a.u32.u32 %r32, %r31, 0x01010101, 0x6400;
    cvt.u16.u32 %rs0, %r32; mov.b16 %h0, %rs0; fma.rn.f16 %h1, %h0, %h2, %h3; cvt.f32.f16 %w5, %h1;
    abs.f32 %f2, %w5; max.f32 %f1, %f1, %f2;

    shf.l.clamp.b32 %r28, %r29, %r28, %r8; shl.b32 %r29, %r29, %r8;
    shr.u32 %r30, %r28, 16; mul.lo.u32 %r31, %r30, 0x83DCD12D; dp4a.u32.u32 %r32, %r31, 0x01010101, 0x6400;
    cvt.u16.u32 %rs0, %r32; mov.b16 %h0, %rs0; fma.rn.f16 %h1, %h0, %h2, %h3; cvt.f32.f16 %w6, %h1;
    abs.f32 %f2, %w6; max.f32 %f1, %f1, %f2;

    shf.l.clamp.b32 %r28, %r29, %r28, %r8;
    shr.u32 %r30, %r28, 16; mul.lo.u32 %r31, %r30, 0x83DCD12D; dp4a.u32.u32 %r32, %r31, 0x01010101, 0x6400;
    cvt.u16.u32 %rs0, %r32; mov.b16 %h0, %rs0; fma.rn.f16 %h1, %h0, %h2, %h3; cvt.f32.f16 %w7, %h1;
    abs.f32 %f2, %w7; max.f32 %f1, %f1, %f2;

    st.shared.v4.f32 [%rd9 +  0], {%w0, %w1, %w2, %w3};
    st.shared.v4.f32 [%rd9 + 16], {%w4, %w5, %w6, %w7};

    add.u64 %rd5, %rd5, %rd14;
    add.u64 %rd9, %rd9, 1024;     // 32 lanes * 32 B = 1024 B per sub-tile
    add.u32 %r13, %r13, 1;
    setp.lt.u32 %p0, %r13, 4;
    @%p0 bra L_Q4C_DEC;

    // Reduce amax across the 4 t-lanes sharing each row (t=0..3, mask 1 & 2) -> exact 64-weight group max!
    shfl.sync.bfly.b32 %f2, %f0, 1, 0x1f, 0xffffffff; max.f32 %f0, %f0, %f2;
    shfl.sync.bfly.b32 %f2, %f0, 2, 0x1f, 0xffffffff; max.f32 %f0, %f0, %f2;
    shfl.sync.bfly.b32 %f2, %f1, 1, 0x1f, 0xffffffff; max.f32 %f1, %f1, %f2;
    shfl.sync.bfly.b32 %f2, %f1, 2, 0x1f, 0xffffffff; max.f32 %f1, %f1, %f2;

    // v9.7 Optimal Gaussian Mid-Riser Q4_TC (-7.5..+7.5, 16 full levels, div=8.2 -> +1.0 dB SQNR!):
    // Stored f16 scale is `s_half = 0.5 * (amax / 8.2) = amax / 16.4` so `(2*q - 15) * s_half = (q - 7.5) * scale`!
    mul.f32 %f0, %f0, 0f3D79E79E; // 1.0 / 16.4
    mul.f32 %f1, %f1, 0f3D79E79E;
    cvt.rn.f16.f32 %h0, %f0; mov.b16 %rs0, %h0; cvt.f32.f16 %f0, %h0;
    cvt.rn.f16.f32 %h1, %f1; mov.b16 %rs1, %h1; cvt.f32.f16 %f1, %h1;

    // Write packed f16x2(s_lo_half, s_hi_half) to d_scales[(kg * n_blocks + nb) * 8 + groupID]
    mad.lo.u32 %r39, %r4, %r1, %r3; // kg * n_blocks + nb
    cvt.u64.u32 %rd6, %r39;
    shl.b64 %rd7, %rd6, 5;        // * 32 B
    cvt.u64.u32 %rd13, %r18; shl.b64 %rd13, %rd13, 2;
    add.u64 %rd7, %rd7, %rd13;
    add.u64 %rd7, %rd2, %rd7;
    cvt.u32.u16 %r34, %rs0;
    cvt.u32.u16 %r35, %rs1;
    shl.b32 %r35, %r35, 16;
    or.b32 %r34, %r34, %r35;
    setp.eq.u32 %p2, %r11, 0;
    @%p2 st.global.u32 [%rd7], %r34;

    // Exact inverse full step `1.0 / (2.0 * s_half)` (0.0 when scale == 0.0)
    add.f32 %f2, %f0, %f0;
    setp.gt.f32 %p2, %f2, 0.0;
    rcp.rn.f32 %f4, %f2;
    selp.f32 %f4, %f4, 0.0, %p2;  // inv_lo
    add.f32 %f3, %f1, %f1;
    setp.gt.f32 %p2, %f3, 0.0;
    rcp.rn.f32 %f5, %f3;
    selp.f32 %f5, %f5, 0.0, %p2;  // inv_hi

    // Base output pointer in d_q4: ((kg * n_blocks + nb) * 4 * 32 + lane) * 4
    shl.b64 %rd17, %rd6, 9;       // * 512 B
    cvt.u64.u32 %rd13, %r6; shl.b64 %rd13, %rd13, 2;
    add.u64 %rd17, %rd17, %rd13;
    add.u64 %rd17, %rd1, %rd17;

    mov.u64 %rd9, s_w;
    add.u64 %rd9, %rd9, %rd16;
    mov.u32 %r13, 0;
L_Q4C_ENC:
    ld.shared.v4.f32 {%w0, %w1, %w2, %w3}, [%rd9 +  0];
    ld.shared.v4.f32 {%w4, %w5, %w6, %w7}, [%rd9 + 16];

    // Mid-riser quantize: q = clamp(floor(w * inv + 8.0), 0, 15) = rni(w * inv + 7.5)
    fma.rn.f32 %f6, %w0, %f4, 7.5; max.f32 %f6, %f6, 0.0; min.f32 %f6, %f6, 15.0; cvt.rni.u32.f32 %r20, %f6;
    fma.rn.f32 %f6, %w2, %f4, 7.5; max.f32 %f6, %f6, 0.0; min.f32 %f6, %f6, 15.0; cvt.rni.u32.f32 %r21, %f6; shl.b32 %r21, %r21,  4; or.b32 %r20, %r20, %r21;
    fma.rn.f32 %f6, %w4, %f5, 7.5; max.f32 %f6, %f6, 0.0; min.f32 %f6, %f6, 15.0; cvt.rni.u32.f32 %r21, %f6; shl.b32 %r21, %r21,  8; or.b32 %r20, %r20, %r21;
    fma.rn.f32 %f6, %w6, %f5, 7.5; max.f32 %f6, %f6, 0.0; min.f32 %f6, %f6, 15.0; cvt.rni.u32.f32 %r21, %f6; shl.b32 %r21, %r21, 12; or.b32 %r20, %r20, %r21;
    fma.rn.f32 %f6, %w1, %f4, 7.5; max.f32 %f6, %f6, 0.0; min.f32 %f6, %f6, 15.0; cvt.rni.u32.f32 %r21, %f6; shl.b32 %r21, %r21, 16; or.b32 %r20, %r20, %r21;
    fma.rn.f32 %f6, %w3, %f4, 7.5; max.f32 %f6, %f6, 0.0; min.f32 %f6, %f6, 15.0; cvt.rni.u32.f32 %r21, %f6; shl.b32 %r21, %r21, 20; or.b32 %r20, %r20, %r21;
    fma.rn.f32 %f6, %w5, %f5, 7.5; max.f32 %f6, %f6, 0.0; min.f32 %f6, %f6, 15.0; cvt.rni.u32.f32 %r21, %f6; shl.b32 %r21, %r21, 24; or.b32 %r20, %r20, %r21;
    fma.rn.f32 %f6, %w7, %f5, 7.5; max.f32 %f6, %f6, 0.0; min.f32 %f6, %f6, 15.0; cvt.rni.u32.f32 %r21, %f6; shl.b32 %r21, %r21, 28; or.b32 %r20, %r20, %r21;

    st.global.u32 [%rd17], %r20;
    add.u64 %rd17, %rd17, 128;    // next sub-tile (32 lanes * 4 B = 128 B contiguous!)
    add.u64 %rd9, %rd9, 1024;
    add.u32 %r13, %r13, 1;
    setp.lt.u32 %p0, %r13, 4;
    @%p0 bra L_Q4C_ENC;

    ret;
}

// ============================================================================
// 41. q4_tc_gemm_batch_f32: Zero-Shared-Tile Native Tensor Core Q4_TC GEMM!
//     (M = 1..=8, 4.25 bpw, ZERO s_tile, ZERO bar.warp.sync, ZERO 0x83DCD12D!)
//     - grid_x = n_blocks (out_dim / 16), block_x = 256 (8 warps).
//     - Each warp processes super-tiles kg = warp_id, warp_id + 8, ...
//     - Per super-tile: 1 u32 scale load + 4 contiguous 128-B warp loads +
//       16-inst IEEE-754 f16x2 bit-unpack + 4 mma.sync.m16n8k16 Tensor Core ops!
// ============================================================================
.visible .entry q4_tc_gemm_batch_f32(
    .param .u64 p_q4,
    .param .u64 p_scales,
    .param .u64 p_x_rot,
    .param .u64 p_y_rot,
    .param .u32 p_k_blocks,
    .param .u32 p_n_blocks,
    .param .u32 p_batch_m
)
{
    .shared .align 16 .f32 s_red[1024];
    .reg .pred %p<4>;
    .reg .u32 %r<24>;
    .reg .b32 %bq<4>;
    .reg .b32 %bt<4>;
    .reg .b32 %bs<4>;
    .reg .b32 %ma<4>;
    .reg .b32 %mb<2>;
    .reg .u64 %rd<22>;
    .reg .f32 %f<16>;
    .reg .f32 %d<4>;

    ld.param.u64 %rd0, [p_q4];
    ld.param.u64 %rd1, [p_scales];
    ld.param.u64 %rd2, [p_x_rot];
    ld.param.u64 %rd3, [p_y_rot];
    ld.param.u32 %r0, [p_k_blocks];
    ld.param.u32 %r1, [p_n_blocks];
    ld.param.u32 %r2, [p_batch_m];

    mov.u32 %r3, %ctaid.x;        // nb
    mov.u32 %r4, %tid.x;          // 0..255
    shr.u32 %r5, %r4, 5;          // warp_id 0..7
    and.b32 %r6, %r4, 31;         // lane 0..31
    shr.u32 %r7, %r0, 2;          // k_groups = k_blocks / 4

    shr.u32 %r8, %r6, 2;          // groupID = token m (0..7)
    setp.lt.u32 %p1, %r8, %r2;    // active token lane for Fragment B?
    and.b32 %r9, %r6, 3;
    shl.b32 %r9, %r9, 1;          // 2 * t (0, 2, 4, 6)

    cvt.u64.u32 %rd16, %r0; shl.b64 %rd16, %rd16, 6; // x in_stride_bytes = k_blocks * 64
    cvt.u64.u32 %rd17, %r1; shl.b64 %rd17, %rd17, 6; // y out_stride_bytes = n_blocks * 64

    // Initial super-tile index for kg = warp_id: idx0 = warp_id * n_blocks + nb
    mad.lo.u32 %r10, %r5, %r1, %r3;
    cvt.u64.u32 %rd4, %r10;
    // d_q4 ptr = d_q4 + idx0 * 512 + lane * 4
    shl.b64 %rd5, %rd4, 9;
    cvt.u64.u32 %rd6, %r6; shl.b64 %rd6, %rd6, 2;
    add.u64 %rd5, %rd5, %rd6;
    add.u64 %rd5, %rd0, %rd5;
    // d_scales ptr = d_scales + idx0 * 32 + groupID * 4
    shl.b64 %rd7, %rd4, 5;
    cvt.u64.u32 %rd8, %r8; shl.b64 %rd8, %rd8, 2;
    add.u64 %rd7, %rd7, %rd8;
    add.u64 %rd7, %rd1, %rd7;

    // Strides for kg += 8:
    cvt.u64.u32 %rd10, %r1;
    shl.b64 %rd11, %rd10, 12;     // d_q4 stride = 8 * n_blocks * 512 B
    shl.b64 %rd12, %rd10, 8;      // d_scales stride = 8 * n_blocks * 32 B

    // x_rot ptr = x_rot + groupID * in_stride + (warp_id * 64 + 2*t) * 4
    shl.b32 %r11, %r5, 6;
    add.u32 %r11, %r11, %r9;
    cvt.u64.u32 %rd9, %r11; shl.b64 %rd9, %rd9, 2;
    cvt.u64.u32 %rd13, %r8; mul.lo.u64 %rd13, %rd13, %rd16;
    add.u64 %rd9, %rd9, %rd13;
    add.u64 %rd9, %rd2, %rd9;

    mov.b32 %bs2, 0x640F640F;     // f16x2(1039.0, 1039.0) -> (1024 + 2*q) - 1039 = 2*q - 15 in {-15,-13..+15}!
    mov.f32 %d0, 0.0; mov.f32 %d1, 0.0; mov.f32 %d2, 0.0; mov.f32 %d3, 0.0;

    mov.u32 %r12, %r5;            // kg = warp_id
L_Q4G_LOOP:
    setp.ge.u32 %p0, %r12, %r7;
    @%p0 bra L_Q4G_DONE;

    // Load 4 contiguous sub-tiles (512 B burst!) + 1 packed f16x2(s_lo_half, s_hi_half) scale!
    ld.global.nc.u32 %bs3, [%rd7];
    ld.global.nc.u32 %bq0, [%rd5 +   0];
    ld.global.nc.u32 %bq1, [%rd5 + 128];
    ld.global.nc.u32 %bq2, [%rd5 + 256];
    ld.global.nc.u32 %bq3, [%rd5 + 384];
    prmt.b32 %bs0, %bs3, %bs3, 0x1010; // f16x2(s_lo_half, s_lo_half)
    prmt.b32 %bs1, %bs3, %bs3, 0x3232; // f16x2(s_hi_half, s_hi_half)

    // --- sub = 0 (k_off = 0) ---
    mov.b32 %mb0, 0; mov.b32 %mb1, 0;
    @%p1 ld.global.nc.v2.f32 {%f0, %f1}, [%rd9 +   0];
    @%p1 ld.global.nc.v2.f32 {%f2, %f3}, [%rd9 +  32];
    shl.b32 %bt0, %bq0, 1;  and.b32 %bt0, %bt0, 0x001E001E; or.b32 %bt0, %bt0, 0x64006400; sub.rn.f16x2 %bt0, %bt0, %bs2; mul.rn.f16x2 %ma0, %bt0, %bs0;
    shr.b32 %bt1, %bq0, 3;  and.b32 %bt1, %bt1, 0x001E001E; or.b32 %bt1, %bt1, 0x64006400; sub.rn.f16x2 %bt1, %bt1, %bs2; mul.rn.f16x2 %ma2, %bt1, %bs0;
    shr.b32 %bt2, %bq0, 7;  and.b32 %bt2, %bt2, 0x001E001E; or.b32 %bt2, %bt2, 0x64006400; sub.rn.f16x2 %bt2, %bt2, %bs2; mul.rn.f16x2 %ma1, %bt2, %bs1;
    shr.b32 %bt3, %bq0, 11; and.b32 %bt3, %bt3, 0x001E001E; or.b32 %bt3, %bt3, 0x64006400; sub.rn.f16x2 %bt3, %bt3, %bs2; mul.rn.f16x2 %ma3, %bt3, %bs1;
    @%p1 cvt.rn.f16x2.f32 %mb0, %f1, %f0;
    @%p1 cvt.rn.f16x2.f32 %mb1, %f3, %f2;
    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%d0, %d1, %d2, %d3}, {%ma0, %ma1, %ma2, %ma3}, {%mb0, %mb1}, {%d0, %d1, %d2, %d3};

    // --- sub = 1 (k_off = 16 -> +64 B) ---
    mov.b32 %mb0, 0; mov.b32 %mb1, 0;
    @%p1 ld.global.nc.v2.f32 {%f0, %f1}, [%rd9 +  64];
    @%p1 ld.global.nc.v2.f32 {%f2, %f3}, [%rd9 +  96];
    shl.b32 %bt0, %bq1, 1;  and.b32 %bt0, %bt0, 0x001E001E; or.b32 %bt0, %bt0, 0x64006400; sub.rn.f16x2 %bt0, %bt0, %bs2; mul.rn.f16x2 %ma0, %bt0, %bs0;
    shr.b32 %bt1, %bq1, 3;  and.b32 %bt1, %bt1, 0x001E001E; or.b32 %bt1, %bt1, 0x64006400; sub.rn.f16x2 %bt1, %bt1, %bs2; mul.rn.f16x2 %ma2, %bt1, %bs0;
    shr.b32 %bt2, %bq1, 7;  and.b32 %bt2, %bt2, 0x001E001E; or.b32 %bt2, %bt2, 0x64006400; sub.rn.f16x2 %bt2, %bt2, %bs2; mul.rn.f16x2 %ma1, %bt2, %bs1;
    shr.b32 %bt3, %bq1, 11; and.b32 %bt3, %bt3, 0x001E001E; or.b32 %bt3, %bt3, 0x64006400; sub.rn.f16x2 %bt3, %bt3, %bs2; mul.rn.f16x2 %ma3, %bt3, %bs1;
    @%p1 cvt.rn.f16x2.f32 %mb0, %f1, %f0;
    @%p1 cvt.rn.f16x2.f32 %mb1, %f3, %f2;
    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%d0, %d1, %d2, %d3}, {%ma0, %ma1, %ma2, %ma3}, {%mb0, %mb1}, {%d0, %d1, %d2, %d3};

    // --- sub = 2 (k_off = 32 -> +128 B) ---
    mov.b32 %mb0, 0; mov.b32 %mb1, 0;
    @%p1 ld.global.nc.v2.f32 {%f0, %f1}, [%rd9 + 128];
    @%p1 ld.global.nc.v2.f32 {%f2, %f3}, [%rd9 + 160];
    shl.b32 %bt0, %bq2, 1;  and.b32 %bt0, %bt0, 0x001E001E; or.b32 %bt0, %bt0, 0x64006400; sub.rn.f16x2 %bt0, %bt0, %bs2; mul.rn.f16x2 %ma0, %bt0, %bs0;
    shr.b32 %bt1, %bq2, 3;  and.b32 %bt1, %bt1, 0x001E001E; or.b32 %bt1, %bt1, 0x64006400; sub.rn.f16x2 %bt1, %bt1, %bs2; mul.rn.f16x2 %ma2, %bt1, %bs0;
    shr.b32 %bt2, %bq2, 7;  and.b32 %bt2, %bt2, 0x001E001E; or.b32 %bt2, %bt2, 0x64006400; sub.rn.f16x2 %bt2, %bt2, %bs2; mul.rn.f16x2 %ma1, %bt2, %bs1;
    shr.b32 %bt3, %bq2, 11; and.b32 %bt3, %bt3, 0x001E001E; or.b32 %bt3, %bt3, 0x64006400; sub.rn.f16x2 %bt3, %bt3, %bs2; mul.rn.f16x2 %ma3, %bt3, %bs1;
    @%p1 cvt.rn.f16x2.f32 %mb0, %f1, %f0;
    @%p1 cvt.rn.f16x2.f32 %mb1, %f3, %f2;
    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%d0, %d1, %d2, %d3}, {%ma0, %ma1, %ma2, %ma3}, {%mb0, %mb1}, {%d0, %d1, %d2, %d3};

    // --- sub = 3 (k_off = 48 -> +192 B) ---
    mov.b32 %mb0, 0; mov.b32 %mb1, 0;
    @%p1 ld.global.nc.v2.f32 {%f0, %f1}, [%rd9 + 192];
    @%p1 ld.global.nc.v2.f32 {%f2, %f3}, [%rd9 + 224];
    shl.b32 %bt0, %bq3, 1;  and.b32 %bt0, %bt0, 0x001E001E; or.b32 %bt0, %bt0, 0x64006400; sub.rn.f16x2 %bt0, %bt0, %bs2; mul.rn.f16x2 %ma0, %bt0, %bs0;
    shr.b32 %bt1, %bq3, 3;  and.b32 %bt1, %bt1, 0x001E001E; or.b32 %bt1, %bt1, 0x64006400; sub.rn.f16x2 %bt1, %bt1, %bs2; mul.rn.f16x2 %ma2, %bt1, %bs0;
    shr.b32 %bt2, %bq3, 7;  and.b32 %bt2, %bt2, 0x001E001E; or.b32 %bt2, %bt2, 0x64006400; sub.rn.f16x2 %bt2, %bt2, %bs2; mul.rn.f16x2 %ma1, %bt2, %bs1;
    shr.b32 %bt3, %bq3, 11; and.b32 %bt3, %bt3, 0x001E001E; or.b32 %bt3, %bt3, 0x64006400; sub.rn.f16x2 %bt3, %bt3, %bs2; mul.rn.f16x2 %ma3, %bt3, %bs1;
    @%p1 cvt.rn.f16x2.f32 %mb0, %f1, %f0;
    @%p1 cvt.rn.f16x2.f32 %mb1, %f3, %f2;
    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%d0, %d1, %d2, %d3}, {%ma0, %ma1, %ma2, %ma3}, {%mb0, %mb1}, {%d0, %d1, %d2, %d3};

    add.u64 %rd5, %rd5, %rd11;
    add.u64 %rd7, %rd7, %rd12;
    add.u64 %rd9, %rd9, 2048;     // 8 * 64 floats = 2048 B
    add.u32 %r12, %r12, 8;
    bra L_Q4G_LOOP;

L_Q4G_DONE:
    shl.b32 %r14, %r5, 7;         // warp_id * 128
    shl.b32 %r15, %r9, 4;         // (2 * t) * 16
    add.u32 %r14, %r14, %r15;
    add.u32 %r14, %r14, %r8;      // + groupID
    mov.u64 %rd14, s_red;
    cvt.u64.u32 %rd18, %r14; shl.b64 %rd18, %rd18, 2;
    add.u64 %rd14, %rd14, %rd18;

    st.shared.f32 [%rd14 +  0], %d0;
    st.shared.f32 [%rd14 + 32], %d2;
    st.shared.f32 [%rd14 + 64], %d1;
    st.shared.f32 [%rd14 + 96], %d3;

    bar.sync 0;
    setp.ge.u32 %p2, %r4, 128;
    @%p2 bra L_Q4G_EX;
    shr.u32 %r15, %r4, 4;         // m = 0..7
    and.b32 %r16, %r4, 15;        // c = 0..15
    setp.ge.u32 %p2, %r15, %r2;
    @%p2 bra L_Q4G_EX;

    shl.b32 %r14, %r15, 4;
    add.u32 %r14, %r14, %r16;
    mov.u64 %rd14, s_red;
    cvt.u64.u32 %rd18, %r14; shl.b64 %rd18, %rd18, 2;
    add.u64 %rd14, %rd14, %rd18;

    ld.shared.f32 %f8,  [%rd14 +    0];
    ld.shared.f32 %f9,  [%rd14 +  512];
    ld.shared.f32 %f10, [%rd14 + 1024];
    ld.shared.f32 %f11, [%rd14 + 1536];
    add.f32 %f8, %f8, %f9;
    add.f32 %f10, %f10, %f11;
    add.f32 %f8, %f8, %f10;
    ld.shared.f32 %f12, [%rd14 + 2048];
    ld.shared.f32 %f13, [%rd14 + 2560];
    ld.shared.f32 %f14, [%rd14 + 3072];
    ld.shared.f32 %f15, [%rd14 + 3584];
    add.f32 %f12, %f12, %f13;
    add.f32 %f14, %f14, %f15;
    add.f32 %f12, %f12, %f14;
    add.f32 %f8, %f8, %f12;

    cvt.u64.u32 %rd20, %r15;
    mul.lo.u64 %rd20, %rd20, %rd17;
    shl.b32 %r17, %r3, 4;
    add.u32 %r17, %r17, %r16;
    cvt.u64.u32 %rd21, %r17; shl.b64 %rd21, %rd21, 2;
    add.u64 %rd20, %rd20, %rd21;
    add.u64 %rd20, %rd3, %rd20;
    st.global.f32 [%rd20], %f8;

L_Q4G_EX:
    ret;
}

// ============================================================================
// 42. dsv41_csa2_indexer_scores_f32: On-GPU CSA2 Sparse Indexer Relevance Scoring!
//     Eliminates the 1,557 ms CPU sync + 86M-FMA scalar loop at `seq > index_topk`!
//     Computes `scores[m, j] = sum_{h=0..ih-1} max(0, dot(iq[m,h,:], ik[j,:])) * iw[m,h] * w_scale`
//     for `idim == 128`.
//     grid = ((n_comp_end + 3) / 4, n, 1), block = (128, 1, 1) (4 warps/CTA, 1 warp per (j, m)).
// ============================================================================
.visible .entry dsv41_csa2_indexer_scores_f32(
    .param .u64 p_iq,
    .param .u64 p_iw,
    .param .u64 p_ik,
    .param .u64 p_scores,
    .param .u32 p_base_pos,
    .param .u32 p_ratio,
    .param .u32 p_n_comp_end,
    .param .u32 p_ih,
    .param .f32 p_w_scale
)
{
    .reg .pred %p<5>;
    .reg .u32 %r<14>;
    .reg .u64 %rd<12>;
    .reg .f32 %k<4>;
    .reg .f32 %q<4>;
    .reg .f32 %f<8>;

    ld.param.u64 %rd0, [p_iq];
    ld.param.u64 %rd1, [p_iw];
    ld.param.u64 %rd2, [p_ik];
    ld.param.u64 %rd3, [p_scores];
    ld.param.u32 %r0, [p_base_pos];
    ld.param.u32 %r1, [p_ratio];
    ld.param.u32 %r2, [p_n_comp_end];
    ld.param.u32 %r3, [p_ih];
    ld.param.f32 %f6, [p_w_scale];

    mov.u32 %r4, %tid.x;
    shr.u32 %r5, %r4, 5;          // warp 0..3
    and.b32 %r6, %r4, 31;         // lane 0..31
    mov.u32 %r7, %ctaid.x;
    shl.b32 %r7, %r7, 2;
    add.u32 %r7, %r7, %r5;        // j = ctaid.x * 4 + warp
    setp.ge.u32 %p0, %r7, %r2;
    @%p0 bra L_CS_EX;

    mov.u32 %r8, %ctaid.y;        // m = 0..n-1
    // scores_ptr = p_scores + (m * n_comp_end + j) * 4
    mad.lo.u32 %r9, %r8, %r2, %r7;
    cvt.u64.u32 %rd4, %r9; shl.b64 %rd4, %rd4, 2;
    add.u64 %rd4, %rd3, %rd4;

    // Causal visibility: vis = (base_pos + m + 1) / ratio
    add.u32 %r10, %r0, %r8;
    add.u32 %r10, %r10, 1;
    div.u32 %r10, %r10, %r1;
    setp.ge.u32 %p1, %r7, %r10;
    @!%p1 bra L_CS_VIS;
    setp.eq.u32 %p2, %r6, 0;
    @%p2 st.global.f32 [%rd4], 0fFF800000;
    bra L_CS_EX;

L_CS_VIS:
    // Load ik[j, lane*4 .. lane*4+3] ONCE into %k0..%k3!
    shl.b32 %r11, %r7, 7;         // j * 128
    shl.b32 %r12, %r6, 2;         // lane * 4
    add.u32 %r11, %r11, %r12;
    cvt.u64.u32 %rd5, %r11; shl.b64 %rd5, %rd5, 2;
    add.u64 %rd5, %rd2, %rd5;
    ld.global.nc.v4.f32 {%k0, %k1, %k2, %k3}, [%rd5];

    // Base pointers for q[m, 0, lane*4] and w[m, 0]
    mul.lo.u32 %r11, %r8, %r3;    // m * ih
    cvt.u64.u32 %rd6, %r11; shl.b64 %rd6, %rd6, 2;
    add.u64 %rd6, %rd1, %rd6;     // iw[m, 0]
    shl.b32 %r11, %r11, 7;        // m * ih * 128
    add.u32 %r11, %r11, %r12;
    cvt.u64.u32 %rd7, %r11; shl.b64 %rd7, %rd7, 2;
    add.u64 %rd7, %rd0, %rd7;     // iq[m, 0, lane*4]

    mov.f32 %f0, 0.0;             // sc accumulator
    mov.u32 %r13, 0;              // h = 0..ih-1
L_CS_HLOOP:
    setp.ge.u32 %p3, %r13, %r3;
    @%p3 bra L_CS_DONE;

    ld.global.nc.v4.f32 {%q0, %q1, %q2, %q3}, [%rd7];
    mul.f32 %f1, %q0, %k0;
    fma.rn.f32 %f1, %q1, %k1, %f1;
    fma.rn.f32 %f1, %q2, %k2, %f1;
    fma.rn.f32 %f1, %q3, %k3, %f1;

    shfl.sync.bfly.b32 %f2, %f1, 16, 0x1f, 0xffffffff; add.f32 %f1, %f1, %f2;
    shfl.sync.bfly.b32 %f2, %f1, 8,  0x1f, 0xffffffff; add.f32 %f1, %f1, %f2;
    shfl.sync.bfly.b32 %f2, %f1, 4,  0x1f, 0xffffffff; add.f32 %f1, %f1, %f2;
    shfl.sync.bfly.b32 %f2, %f1, 2,  0x1f, 0xffffffff; add.f32 %f1, %f1, %f2;
    shfl.sync.bfly.b32 %f2, %f1, 1,  0x1f, 0xffffffff; add.f32 %f1, %f1, %f2;

    setp.gt.f32 %p4, %f1, 0.0;
    @!%p4 bra L_CS_SKIPH;
    ld.global.nc.f32 %f3, [%rd6];
    mul.f32 %f4, %f1, %f3;
    fma.rn.f32 %f0, %f4, %f6, %f0;

L_CS_SKIPH:
    add.u64 %rd7, %rd7, 512;      // +128 f32
    add.u64 %rd6, %rd6, 4;        // +1 f32
    add.u32 %r13, %r13, 1;
    bra L_CS_HLOOP;

L_CS_DONE:
    setp.eq.u32 %p2, %r6, 0;
    @%p2 st.global.f32 [%rd4], %f0;

L_CS_EX:
    ret;
}

// ============================================================================
// 43. dsv41_csa2_topk_radix_f32: Zero-Sync On-GPU Exact Top-K Selection in Ascending Order!
//     Uses 32-step order-preserving IEEE-754 float-bit radix binary search + warp ballot scan.
//     Zero sorting, zero atomicAdd, zero CPU sync, 64B shared memory!
//     grid = (n, 1, 1), block = (256, 1, 1).
// ============================================================================
.visible .entry dsv41_csa2_topk_radix_f32(
    .param .u64 p_scores,
    .param .u64 p_out_idx,
    .param .u32 p_n_comp_end,
    .param .u32 p_base_pos,
    .param .u32 p_ratio,
    .param .u32 p_topk,
    .param .u32 p_k_stride
)
{
    .shared .align 16 .u32 s_w0[8];
    .shared .align 16 .u32 s_w1[8];
    .reg .pred %p<8>;
    .reg .u32 %r<36>;
    .reg .s32 %rs<2>;
    .reg .u64 %rd<8>;

    ld.param.u64 %rd0, [p_scores];
    ld.param.u64 %rd1, [p_out_idx];
    ld.param.u32 %r0, [p_n_comp_end];
    ld.param.u32 %r1, [p_base_pos];
    ld.param.u32 %r2, [p_ratio];
    ld.param.u32 %r3, [p_topk];
    ld.param.u32 %r4, [p_k_stride];

    mov.u32 %r5, %ctaid.x;        // m
    mov.u32 %r6, %tid.x;          // 0..255
    shr.u32 %r7, %r6, 5;          // warp 0..7
    and.b32 %r8, %r6, 31;         // lane 0..31

    // vis = min((base_pos + m + 1) / ratio, n_comp_end)
    add.u32 %r9, %r1, %r5;
    add.u32 %r9, %r9, 1;
    div.u32 %r9, %r9, %r2;
    min.u32 %r9, %r9, %r0;        // vis
    min.u32 %r10, %r3, %r9;       // kk = min(topk, vis)
    setp.eq.u32 %p0, %r10, 0;
    @%p0 bra L_TK_EX;

    // row_scores = p_scores + m * n_comp_end * 4
    mul.lo.u32 %r11, %r5, %r0;
    cvt.u64.u32 %rd2, %r11; shl.b64 %rd2, %rd2, 2;
    add.u64 %rd2, %rd0, %rd2;
    // row_out = p_out_idx + m * k_stride * 4
    mul.lo.u32 %r11, %r5, %r4;
    cvt.u64.u32 %rd3, %r11; shl.b64 %rd3, %rd3, 2;
    add.u64 %rd3, %rd1, %rd3;

    mov.u64 %rd4, s_w0;
    cvt.u64.u32 %rd5, %r7; shl.b64 %rd5, %rd5, 2;
    add.u64 %rd5, %rd4, %rd5;     // &s_w0[warp]
    mov.u64 %rd6, s_w1;
    cvt.u64.u32 %rd7, %r7; shl.b64 %rd7, %rd7, 2;
    add.u64 %rd7, %rd6, %rd7;     // &s_w1[warp]

    // 1. 32-step binary search for exact k-th largest order-preserving u32 key `thresh` (%r12)
    mov.u32 %r12, 0;              // thresh = 0
    mov.u32 %r13, 0x80000000;     // bit_mask = 1 << 31
L_TK_BS:
    or.b32 %r14, %r12, %r13;      // cand = thresh | bit_mask
    mov.u32 %r15, 0;              // local count
    mov.u32 %r16, %r6;            // j = tid
L_TK_BS_SCAN:
    setp.ge.u32 %p1, %r16, %r9;
    @%p1 bra L_TK_BS_RED;
    cvt.u64.u32 %rd0, %r16; shl.b64 %rd0, %rd0, 2; add.u64 %rd0, %rd2, %rd0;
    ld.global.nc.u32 %r17, [%rd0];
    // Order-preserving float->u32 key: neg -> ~u, pos -> u ^ 0x80000000
    mov.b32 %rs0, %r17;
    shr.s32 %rs1, %rs0, 31;
    mov.b32 %r18, %rs1;
    or.b32 %r18, %r18, 0x80000000;
    xor.b32 %r17, %r17, %r18;
    setp.gt.u32 %p2, %r17, 0x007FFFFF;
    setp.ge.u32 %p3, %r17, %r14;
    and.pred %p2, %p2, %p3;
    @%p2 add.u32 %r15, %r15, 1;
    add.u32 %r16, %r16, 256;
    bra L_TK_BS_SCAN;

L_TK_BS_RED:
    shfl.sync.bfly.b32 %r19, %r15, 16, 0x1f, 0xffffffff; add.u32 %r15, %r15, %r19;
    shfl.sync.bfly.b32 %r19, %r15, 8,  0x1f, 0xffffffff; add.u32 %r15, %r15, %r19;
    shfl.sync.bfly.b32 %r19, %r15, 4,  0x1f, 0xffffffff; add.u32 %r15, %r15, %r19;
    shfl.sync.bfly.b32 %r19, %r15, 2,  0x1f, 0xffffffff; add.u32 %r15, %r15, %r19;
    shfl.sync.bfly.b32 %r19, %r15, 1,  0x1f, 0xffffffff; add.u32 %r15, %r15, %r19;
    setp.eq.u32 %p1, %r8, 0;
    @%p1 st.shared.u32 [%rd5], %r15;
    bar.sync 0;

    ld.shared.u32 %r20, [%rd4 +  0]; ld.shared.u32 %r21, [%rd4 +  4]; add.u32 %r20, %r20, %r21;
    ld.shared.u32 %r21, [%rd4 +  8]; add.u32 %r20, %r20, %r21;
    ld.shared.u32 %r21, [%rd4 + 12]; add.u32 %r20, %r20, %r21;
    ld.shared.u32 %r21, [%rd4 + 16]; add.u32 %r20, %r20, %r21;
    ld.shared.u32 %r21, [%rd4 + 20]; add.u32 %r20, %r20, %r21;
    ld.shared.u32 %r21, [%rd4 + 24]; add.u32 %r20, %r20, %r21;
    ld.shared.u32 %r21, [%rd4 + 28]; add.u32 %r20, %r20, %r21;
    setp.ge.u32 %p2, %r20, %r10;
    selp.u32 %r12, %r14, %r12, %p2;
    bar.sync 0;
    shr.u32 %r13, %r13, 1;
    setp.ne.u32 %p1, %r13, 0;
    @%p1 bra L_TK_BS;

    // 2. Count strictly-greater elements `gt_cnt` -> `eq_allow = kk.saturating_sub(gt_cnt)` (%r22)
    mov.u32 %r15, 0;
    mov.u32 %r16, %r6;
L_TK_GT_SCAN:
    setp.ge.u32 %p1, %r16, %r9;
    @%p1 bra L_TK_GT_RED;
    cvt.u64.u32 %rd0, %r16; shl.b64 %rd0, %rd0, 2; add.u64 %rd0, %rd2, %rd0;
    ld.global.nc.u32 %r17, [%rd0];
    mov.b32 %rs0, %r17; shr.s32 %rs1, %rs0, 31; mov.b32 %r18, %rs1;
    or.b32 %r18, %r18, 0x80000000; xor.b32 %r17, %r17, %r18;
    setp.gt.u32 %p2, %r17, 0x007FFFFF;
    setp.gt.u32 %p3, %r17, %r12;
    and.pred %p2, %p2, %p3;
    @%p2 add.u32 %r15, %r15, 1;
    add.u32 %r16, %r16, 256;
    bra L_TK_GT_SCAN;

L_TK_GT_RED:
    shfl.sync.bfly.b32 %r19, %r15, 16, 0x1f, 0xffffffff; add.u32 %r15, %r15, %r19;
    shfl.sync.bfly.b32 %r19, %r15, 8,  0x1f, 0xffffffff; add.u32 %r15, %r15, %r19;
    shfl.sync.bfly.b32 %r19, %r15, 4,  0x1f, 0xffffffff; add.u32 %r15, %r15, %r19;
    shfl.sync.bfly.b32 %r19, %r15, 2,  0x1f, 0xffffffff; add.u32 %r15, %r15, %r19;
    shfl.sync.bfly.b32 %r19, %r15, 1,  0x1f, 0xffffffff; add.u32 %r15, %r15, %r19;
    setp.eq.u32 %p1, %r8, 0;
    @%p1 st.shared.u32 [%rd5], %r15;
    bar.sync 0;

    ld.shared.u32 %r20, [%rd4 +  0]; ld.shared.u32 %r21, [%rd4 +  4]; add.u32 %r20, %r20, %r21;
    ld.shared.u32 %r21, [%rd4 +  8]; add.u32 %r20, %r20, %r21;
    ld.shared.u32 %r21, [%rd4 + 12]; add.u32 %r20, %r20, %r21;
    ld.shared.u32 %r21, [%rd4 + 16]; add.u32 %r20, %r20, %r21;
    ld.shared.u32 %r21, [%rd4 + 20]; add.u32 %r20, %r20, %r21;
    ld.shared.u32 %r21, [%rd4 + 24]; add.u32 %r20, %r20, %r21;
    ld.shared.u32 %r21, [%rd4 + 28]; add.u32 %r20, %r20, %r21;
    setp.gt.u32 %p2, %r10, %r20;
    sub.u32 %r22, %r10, %r20;
    selp.u32 %r22, %r22, 0, %p2;  // eq_allow
    bar.sync 0;

    // 3. Chunked 256-element warp-ballot scan: emits exact top-kk indices in ASCENDING order!
    mov.u32 %r23, %lanemask_lt;
    mov.u32 %r24, 0;              // emitted_so_far
    mov.u32 %r25, 0;              // eq_taken_so_far
    mov.u32 %r26, 0;              // base = 0, 256, ...
L_TK_EMIT:
    setp.ge.u32 %p1, %r26, %r9;
    @%p1 bra L_TK_EX;

    add.u32 %r16, %r26, %r6;      // j = base + tid
    setp.lt.u32 %p2, %r16, %r9;
    mov.u32 %r17, 0;
    @%p2 cvt.u64.u32 %rd0, %r16;
    @%p2 shl.b64 %rd0, %rd0, 2;
    @%p2 add.u64 %rd0, %rd2, %rd0;
    @%p2 ld.global.nc.u32 %r17, [%rd0];
    mov.b32 %rs0, %r17; shr.s32 %rs1, %rs0, 31; mov.b32 %r18, %rs1;
    or.b32 %r18, %r18, 0x80000000; xor.b32 %r17, %r17, %r18;

    setp.gt.u32 %p3, %r17, 0x007FFFFF;
    and.pred %p2, %p2, %p3;       // valid finite & j < vis
    setp.gt.u32 %p4, %r17, %r12;
    and.pred %p4, %p4, %p2;       // is_gt
    setp.eq.u32 %p5, %r17, %r12;
    and.pred %p5, %p5, %p2;       // is_eq

    // Count eq across 8 warps to determine exact tie rank
    vote.sync.ballot.b32 %r27, %p5, 0xffffffff;
    popc.b32 %r28, %r27;
    setp.eq.u32 %p1, %r8, 0;
    @%p1 st.shared.u32 [%rd7], %r28;
    bar.sync 0;

    // Warp prefix sum of s_w1[0..warp-1] -> %r29, total chunk eq -> %r30
    mov.u32 %r29, 0;
    mov.u32 %r30, 0;
    mov.u32 %r31, 0;
L_TK_W1:
    setp.ge.u32 %p1, %r31, 8;
    @%p1 bra L_TK_W1_DONE;
    cvt.u64.u32 %rd0, %r31; shl.b64 %rd0, %rd0, 2; add.u64 %rd0, %rd6, %rd0;
    ld.shared.u32 %r32, [%rd0];
    setp.lt.u32 %p3, %r31, %r7;
    @%p3 add.u32 %r29, %r29, %r32;
    add.u32 %r30, %r30, %r32;
    add.u32 %r31, %r31, 1;
    bra L_TK_W1;

L_TK_W1_DONE:
    and.b32 %r32, %r27, %r23;
    popc.b32 %r32, %r32;          // intra-warp eq rank
    add.u32 %r33, %r25, %r29;
    add.u32 %r33, %r33, %r32;     // global eq rank
    setp.lt.u32 %p6, %r33, %r22;
    and.pred %p6, %p5, %p6;       // eq_selected
    or.pred %p7, %p4, %p6;        // sel = is_gt | eq_selected

    // Warp ballot + prefix sum of `sel` -> exact ascending output slot!
    vote.sync.ballot.b32 %r27, %p7, 0xffffffff;
    popc.b32 %r28, %r27;
    bar.sync 0;
    setp.eq.u32 %p1, %r8, 0;
    @%p1 st.shared.u32 [%rd5], %r28;
    bar.sync 0;

    mov.u32 %r29, 0;
    mov.u32 %r34, 0;
    mov.u32 %r31, 0;
L_TK_W0:
    setp.ge.u32 %p1, %r31, 8;
    @%p1 bra L_TK_W0_DONE;
    cvt.u64.u32 %rd0, %r31; shl.b64 %rd0, %rd0, 2; add.u64 %rd0, %rd4, %rd0;
    ld.shared.u32 %r32, [%rd0];
    setp.lt.u32 %p3, %r31, %r7;
    @%p3 add.u32 %r29, %r29, %r32;
    add.u32 %r34, %r34, %r32;
    add.u32 %r31, %r31, 1;
    bra L_TK_W0;

L_TK_W0_DONE:
    and.b32 %r32, %r27, %r23;
    popc.b32 %r32, %r32;          // intra-warp sel rank
    add.u32 %r35, %r24, %r29;
    add.u32 %r35, %r35, %r32;     // out_pos
    setp.lt.u32 %p3, %r35, %r10;
    and.pred %p7, %p7, %p3;
    @%p7 cvt.u64.u32 %rd0, %r35;
    @%p7 shl.b64 %rd0, %rd0, 2;
    @%p7 add.u64 %rd0, %rd3, %rd0;
    @%p7 st.global.u32 [%rd0], %r16;

    add.u32 %r24, %r24, %r34;     // emitted_so_far += chunk_sel_total
    add.u32 %r25, %r25, %r30;     // eq_taken_so_far += chunk_eq_total
    add.u32 %r26, %r26, 256;
    bar.sync 0;
    bra L_TK_EMIT;

L_TK_EX:
    ret;
}

// ============================================================================
// 44. exl3_had128_gather_pre2_grouped_f32: Packed-Row Grouped Dual-suh Pre-Hadamard!
//     Launches ALL `E_act` VRAM experts in 1 single 3D grid `(in_chunks, 8, E_act)`, block=32!
//     Descriptor layout (`GroupedExpertDesc`, 128B aligned, stride = 1 << 7):
//       +0: w1_tr, +8: w1_suh, +16: w1_svh, +24: w3_tr, +32: w3_suh, +40: w3_svh,
//       +48: w2_tr, +56: w2_suh, +64: w2_svh, +72: p0, +76: p1, +80: p2,
//       +84: row_off, +88: run_m, +92: slots_u32, +96..+128: w[0..8].
// ============================================================================
.visible .entry exl3_had128_gather_pre2_grouped_f32(
    .param .u64 p_desc,
    .param .u64 p_in,
    .param .u64 p_out1,
    .param .u64 p_out2,
    .param .u32 p_chunks_per_row
)
{
    .reg .pred %p<3>;
    .reg .u16 %rs<4>;
    .reg .f16 %h<4>;
    .reg .u32 %r<20>;
    .reg .u64 %rd<16>;
    .reg .f32 %f<18>;
    .reg .f32 %x<4>;

    ld.param.u64 %rd13, [p_desc];
    mov.u32 %r18, %ctaid.z;       // expert idx e
    cvt.u64.u32 %rd14, %r18;
    shl.b64 %rd14, %rd14, 7;      // e * 128
    add.u64 %rd14, %rd13, %rd14;

    mov.u32 %r4, %ctaid.y;        // ai = 0..7
    ld.global.nc.u32 %r19, [%rd14 + 88]; // run_m
    setp.ge.u32 %p0, %r4, %r19;
    @%p0 bra L_GGP_EX;

    ld.param.u64 %rd0, [p_in];
    ld.param.u64 %rd1, [p_out1];
    ld.param.u64 %rd2, [p_out2];
    ld.param.u32 %r0, [p_chunks_per_row];
    ld.global.nc.u64 %rd11, [%rd14 + 8];  // w1_suh
    ld.global.nc.u64 %rd12, [%rd14 + 32]; // w3_suh
    ld.global.nc.u32 %r1,   [%rd14 + 84]; // row_off
    ld.global.nc.u32 %r15,  [%rd14 + 92]; // slots_u32

    mov.u32 %r5, %ctaid.x;        // chunk
    mov.u32 %r3, %tid.x;          // lane 0..31
    shl.b32 %r16, %r4, 2;
    shr.u32 %r17, %r15, %r16;
    and.b32 %r17, %r17, 15;       // src_m
    add.u32 %r2, %r1, %r4;        // dst_row = row_off + ai

    shl.b32 %r6, %r5, 7;
    shl.b32 %r7, %r3, 2;
    add.u32 %r8, %r6, %r7;

    mul.lo.u32 %r9, %r17, %r0; shl.b32 %r9, %r9, 7; add.u32 %r9, %r9, %r8;
    cvt.u64.u32 %rd3, %r9; shl.b64 %rd3, %rd3, 2;
    add.u64 %rd4, %rd0, %rd3;

    mul.lo.u32 %r1, %r2, %r0; shl.b32 %r1, %r1, 7; add.u32 %r1, %r1, %r8;
    cvt.u64.u32 %rd8, %r1; shl.b64 %rd8, %rd8, 2;
    add.u64 %rd5, %rd1, %rd8;
    add.u64 %rd9, %rd2, %rd8;

    cvt.u64.u32 %rd6, %r8; shl.b64 %rd6, %rd6, 1;
    add.u64 %rd7, %rd11, %rd6;
    add.u64 %rd10, %rd12, %rd6;

    ld.global.nc.v4.f32 {%x0, %x1, %x2, %x3}, [%rd4];

    // Pass 1: H_128(x * w1_suh) / sqrt(128) -> out1
    ld.global.nc.v2.u32 {%r10, %r11}, [%rd7];
    cvt.u16.u32 %rs0, %r10; shr.u32 %r12, %r10, 16; cvt.u16.u32 %rs1, %r12;
    cvt.u16.u32 %rs2, %r11; shr.u32 %r13, %r11, 16; cvt.u16.u32 %rs3, %r13;
    mov.b16 %h0, %rs0; cvt.f32.f16 %f4, %h0;
    mov.b16 %h1, %rs1; cvt.f32.f16 %f5, %h1;
    mov.b16 %h2, %rs2; cvt.f32.f16 %f6, %h2;
    mov.b16 %h3, %rs3; cvt.f32.f16 %f7, %h3;
    mul.f32 %f0, %x0, %f4; mul.f32 %f1, %x1, %f5;
    mul.f32 %f2, %x2, %f6; mul.f32 %f3, %x3, %f7;

    add.f32 %f8, %f0, %f1; sub.f32 %f9, %f0, %f1;
    add.f32 %f10, %f2, %f3; sub.f32 %f11, %f2, %f3;
    add.f32 %f0, %f8, %f10; add.f32 %f1, %f9, %f11;
    sub.f32 %f2, %f8, %f10; sub.f32 %f3, %f9, %f11;
    shfl.sync.bfly.b32 %f12, %f0, 1, 0x1f, 0xffffffff; shfl.sync.bfly.b32 %f13, %f1, 1, 0x1f, 0xffffffff;
    shfl.sync.bfly.b32 %f14, %f2, 1, 0x1f, 0xffffffff; shfl.sync.bfly.b32 %f15, %f3, 1, 0x1f, 0xffffffff;
    and.b32 %r14, %r3, 1; setp.ne.u32 %p1, %r14, 0;
    @%p1 neg.f32 %f0, %f0; @%p1 neg.f32 %f1, %f1; @%p1 neg.f32 %f2, %f2; @%p1 neg.f32 %f3, %f3;
    add.f32 %f0, %f0, %f12; add.f32 %f1, %f1, %f13; add.f32 %f2, %f2, %f14; add.f32 %f3, %f3, %f15;
    shfl.sync.bfly.b32 %f12, %f0, 2, 0x1f, 0xffffffff; shfl.sync.bfly.b32 %f13, %f1, 2, 0x1f, 0xffffffff;
    shfl.sync.bfly.b32 %f14, %f2, 2, 0x1f, 0xffffffff; shfl.sync.bfly.b32 %f15, %f3, 2, 0x1f, 0xffffffff;
    and.b32 %r14, %r3, 2; setp.ne.u32 %p1, %r14, 0;
    @%p1 neg.f32 %f0, %f0; @%p1 neg.f32 %f1, %f1; @%p1 neg.f32 %f2, %f2; @%p1 neg.f32 %f3, %f3;
    add.f32 %f0, %f0, %f12; add.f32 %f1, %f1, %f13; add.f32 %f2, %f2, %f14; add.f32 %f3, %f3, %f15;
    shfl.sync.bfly.b32 %f12, %f0, 4, 0x1f, 0xffffffff; shfl.sync.bfly.b32 %f13, %f1, 4, 0x1f, 0xffffffff;
    shfl.sync.bfly.b32 %f14, %f2, 4, 0x1f, 0xffffffff; shfl.sync.bfly.b32 %f15, %f3, 4, 0x1f, 0xffffffff;
    and.b32 %r14, %r3, 4; setp.ne.u32 %p1, %r14, 0;
    @%p1 neg.f32 %f0, %f0; @%p1 neg.f32 %f1, %f1; @%p1 neg.f32 %f2, %f2; @%p1 neg.f32 %f3, %f3;
    add.f32 %f0, %f0, %f12; add.f32 %f1, %f1, %f13; add.f32 %f2, %f2, %f14; add.f32 %f3, %f3, %f15;
    shfl.sync.bfly.b32 %f12, %f0, 8, 0x1f, 0xffffffff; shfl.sync.bfly.b32 %f13, %f1, 8, 0x1f, 0xffffffff;
    shfl.sync.bfly.b32 %f14, %f2, 8, 0x1f, 0xffffffff; shfl.sync.bfly.b32 %f15, %f3, 8, 0x1f, 0xffffffff;
    and.b32 %r14, %r3, 8; setp.ne.u32 %p1, %r14, 0;
    @%p1 neg.f32 %f0, %f0; @%p1 neg.f32 %f1, %f1; @%p1 neg.f32 %f2, %f2; @%p1 neg.f32 %f3, %f3;
    add.f32 %f0, %f0, %f12; add.f32 %f1, %f1, %f13; add.f32 %f2, %f2, %f14; add.f32 %f3, %f3, %f15;
    shfl.sync.bfly.b32 %f12, %f0, 16, 0x1f, 0xffffffff; shfl.sync.bfly.b32 %f13, %f1, 16, 0x1f, 0xffffffff;
    shfl.sync.bfly.b32 %f14, %f2, 16, 0x1f, 0xffffffff; shfl.sync.bfly.b32 %f15, %f3, 16, 0x1f, 0xffffffff;
    and.b32 %r14, %r3, 16; setp.ne.u32 %p1, %r14, 0;
    @%p1 neg.f32 %f0, %f0; @%p1 neg.f32 %f1, %f1; @%p1 neg.f32 %f2, %f2; @%p1 neg.f32 %f3, %f3;
    add.f32 %f0, %f0, %f12; add.f32 %f1, %f1, %f13; add.f32 %f2, %f2, %f14; add.f32 %f3, %f3, %f15;
    mul.f32 %f0, %f0, 0f3DB504F3; mul.f32 %f1, %f1, 0f3DB504F3;
    mul.f32 %f2, %f2, 0f3DB504F3; mul.f32 %f3, %f3, 0f3DB504F3;
    st.global.v4.f32 [%rd5], {%f0, %f1, %f2, %f3};

    // Pass 2: H_128(x * w3_suh) / sqrt(128) -> out2
    ld.global.nc.v2.u32 {%r10, %r11}, [%rd10];
    cvt.u16.u32 %rs0, %r10; shr.u32 %r12, %r10, 16; cvt.u16.u32 %rs1, %r12;
    cvt.u16.u32 %rs2, %r11; shr.u32 %r13, %r11, 16; cvt.u16.u32 %rs3, %r13;
    mov.b16 %h0, %rs0; cvt.f32.f16 %f4, %h0;
    mov.b16 %h1, %rs1; cvt.f32.f16 %f5, %h1;
    mov.b16 %h2, %rs2; cvt.f32.f16 %f6, %h2;
    mov.b16 %h3, %rs3; cvt.f32.f16 %f7, %h3;
    mul.f32 %f0, %x0, %f4; mul.f32 %f1, %x1, %f5;
    mul.f32 %f2, %x2, %f6; mul.f32 %f3, %x3, %f7;

    add.f32 %f8, %f0, %f1; sub.f32 %f9, %f0, %f1;
    add.f32 %f10, %f2, %f3; sub.f32 %f11, %f2, %f3;
    add.f32 %f0, %f8, %f10; add.f32 %f1, %f9, %f11;
    sub.f32 %f2, %f8, %f10; sub.f32 %f3, %f9, %f11;
    shfl.sync.bfly.b32 %f12, %f0, 1, 0x1f, 0xffffffff; shfl.sync.bfly.b32 %f13, %f1, 1, 0x1f, 0xffffffff;
    shfl.sync.bfly.b32 %f14, %f2, 1, 0x1f, 0xffffffff; shfl.sync.bfly.b32 %f15, %f3, 1, 0x1f, 0xffffffff;
    and.b32 %r14, %r3, 1; setp.ne.u32 %p1, %r14, 0;
    @%p1 neg.f32 %f0, %f0; @%p1 neg.f32 %f1, %f1; @%p1 neg.f32 %f2, %f2; @%p1 neg.f32 %f3, %f3;
    add.f32 %f0, %f0, %f12; add.f32 %f1, %f1, %f13; add.f32 %f2, %f2, %f14; add.f32 %f3, %f3, %f15;
    shfl.sync.bfly.b32 %f12, %f0, 2, 0x1f, 0xffffffff; shfl.sync.bfly.b32 %f13, %f1, 2, 0x1f, 0xffffffff;
    shfl.sync.bfly.b32 %f14, %f2, 2, 0x1f, 0xffffffff; shfl.sync.bfly.b32 %f15, %f3, 2, 0x1f, 0xffffffff;
    and.b32 %r14, %r3, 2; setp.ne.u32 %p1, %r14, 0;
    @%p1 neg.f32 %f0, %f0; @%p1 neg.f32 %f1, %f1; @%p1 neg.f32 %f2, %f2; @%p1 neg.f32 %f3, %f3;
    add.f32 %f0, %f0, %f12; add.f32 %f1, %f1, %f13; add.f32 %f2, %f2, %f14; add.f32 %f3, %f3, %f15;
    shfl.sync.bfly.b32 %f12, %f0, 4, 0x1f, 0xffffffff; shfl.sync.bfly.b32 %f13, %f1, 4, 0x1f, 0xffffffff;
    shfl.sync.bfly.b32 %f14, %f2, 4, 0x1f, 0xffffffff; shfl.sync.bfly.b32 %f15, %f3, 4, 0x1f, 0xffffffff;
    and.b32 %r14, %r3, 4; setp.ne.u32 %p1, %r14, 0;
    @%p1 neg.f32 %f0, %f0; @%p1 neg.f32 %f1, %f1; @%p1 neg.f32 %f2, %f2; @%p1 neg.f32 %f3, %f3;
    add.f32 %f0, %f0, %f12; add.f32 %f1, %f1, %f13; add.f32 %f2, %f2, %f14; add.f32 %f3, %f3, %f15;
    shfl.sync.bfly.b32 %f12, %f0, 8, 0x1f, 0xffffffff; shfl.sync.bfly.b32 %f13, %f1, 8, 0x1f, 0xffffffff;
    shfl.sync.bfly.b32 %f14, %f2, 8, 0x1f, 0xffffffff; shfl.sync.bfly.b32 %f15, %f3, 8, 0x1f, 0xffffffff;
    and.b32 %r14, %r3, 8; setp.ne.u32 %p1, %r14, 0;
    @%p1 neg.f32 %f0, %f0; @%p1 neg.f32 %f1, %f1; @%p1 neg.f32 %f2, %f2; @%p1 neg.f32 %f3, %f3;
    add.f32 %f0, %f0, %f12; add.f32 %f1, %f1, %f13; add.f32 %f2, %f2, %f14; add.f32 %f3, %f3, %f15;
    shfl.sync.bfly.b32 %f12, %f0, 16, 0x1f, 0xffffffff; shfl.sync.bfly.b32 %f13, %f1, 16, 0x1f, 0xffffffff;
    shfl.sync.bfly.b32 %f14, %f2, 16, 0x1f, 0xffffffff; shfl.sync.bfly.b32 %f15, %f3, 16, 0x1f, 0xffffffff;
    and.b32 %r14, %r3, 16; setp.ne.u32 %p1, %r14, 0;
    @%p1 neg.f32 %f0, %f0; @%p1 neg.f32 %f1, %f1; @%p1 neg.f32 %f2, %f2; @%p1 neg.f32 %f3, %f3;
    add.f32 %f0, %f0, %f12; add.f32 %f1, %f1, %f13; add.f32 %f2, %f2, %f14; add.f32 %f3, %f3, %f15;
    mul.f32 %f0, %f0, 0f3DB504F3; mul.f32 %f1, %f1, 0f3DB504F3;
    mul.f32 %f2, %f2, 0f3DB504F3; mul.f32 %f3, %f3, 0f3DB504F3;
    st.global.v4.f32 [%rd9], {%f0, %f1, %f2, %f3};

L_GGP_EX:
    ret;
}

// ============================================================================
// 45. exl3_mul1_dual_gemm_tc_grouped_f32: Packed-Row Grouped Multi-Expert Dual TC GEMM (w1+w3)!
//     Launches ALL `E_act` experts' w1 & w3 in 1 single 3D grid `(n_blocks, 2, E_act)`, block=256!
//     Supports mixed EAQ bit-widths per expert (`packed0`, `packed1`) with 0 inter-expert barriers!
// ============================================================================
.visible .entry exl3_mul1_dual_gemm_tc_grouped_f32(
    .param .u64 p_desc,
    .param .u64 p_x0_base,
    .param .u64 p_x1_base,
    .param .u64 p_y0_base,
    .param .u64 p_y1_base,
    .param .u32 p_k_blocks,
    .param .u32 p_n_blocks
)
{
    .shared .align 16 .u32 s_tile[512];
    .shared .align 16 .f32 s_red[1024];
    .reg .pred %p<6>;
    .reg .u32 %r<46>;
    .reg .u32 %pf<4>;
    .reg .b32 %ma<4>;
    .reg .b32 %mb<2>;
    .reg .b32 %hc<2>;
    .reg .b32 %tp<2>;
    .reg .u64 %rd<26>;
    .reg .f32 %f<16>;
    .reg .f32 %d<4>;

    ld.param.u64 %rd24, [p_desc];
    mov.u32 %r44, %ctaid.z;       // expert idx e
    cvt.u64.u32 %rd25, %r44;
    shl.b64 %rd25, %rd25, 7;
    add.u64 %rd25, %rd24, %rd25;  // &desc[e]

    ld.param.u32 %r0, [p_k_blocks];
    ld.param.u32 %r1, [p_n_blocks];
    ld.global.nc.u32 %r45, [%rd25 + 84]; // row_off
    ld.global.nc.u32 %r40, [%rd25 + 88]; // run_m (batch_m)

    mov.u32 %r41, %ctaid.y;       // 0 = w1, 1 = w3
    setp.eq.u32 %p0, %r41, 0;
    ld.global.nc.u64 %rd22, [%rd25 +  0]; ld.global.nc.u64 %rd23, [%rd25 + 24]; selp.u64 %rd0, %rd22, %rd23, %p0;
    ld.global.nc.u32 %r42,  [%rd25 + 72]; ld.global.nc.u32 %r43,  [%rd25 + 76]; selp.u32 %r2,  %r42,  %r43,  %p0;
    ld.param.u64 %rd22, [p_x0_base]; ld.param.u64 %rd23, [p_x1_base]; selp.u64 %rd1, %rd22, %rd23, %p0;
    ld.param.u64 %rd22, [p_y0_base]; ld.param.u64 %rd23, [p_y1_base]; selp.u64 %rd2, %rd22, %rd23, %p0;

    // Offset x and y by `row_off` rows (`in_bytes = k_blocks * 64`, `out_bytes = n_blocks * 64`)
    cvt.u64.u32 %rd16, %r0; shl.b64 %rd16, %rd16, 6;
    cvt.u64.u32 %rd17, %r1; shl.b64 %rd17, %rd17, 6;
    cvt.u64.u32 %rd22, %r45;
    mul.lo.u64 %rd23, %rd22, %rd16; add.u64 %rd1, %rd1, %rd23;
    mul.lo.u64 %rd23, %rd22, %rd17; add.u64 %rd2, %rd2, %rd23;

    mov.u32 %r3, %ctaid.x;        // nb
    setp.ge.u32 %p0, %r3, %r1;
    @%p0 bra L_GDTC_EX;

    mov.u32 %r4, %tid.x;
    shr.u32 %r5, %r4, 5;
    and.b32 %r6, %r4, 31;

    shr.u32 %r7, %r2, 1;
    shr.u32 %r36, %r7, 2;
    shr.u32 %r8, %r2, 4;

    mov.u64 %rd3, s_tile;
    shl.b32 %r10, %r5, 8;
    cvt.u64.u32 %rd4, %r10;
    add.u64 %rd3, %rd3, %rd4;

    shl.b32 %r19, %r6, 3;
    add.u32 %r19, %r19, 257;
    mul.lo.u32 %r20, %r19, %r8;
    sub.u32 %r20, %r20, 16;
    and.b32 %r21, %r20, 31;
    shr.u32 %r22, %r20, 5;
    setp.ge.u32 %p1, %r22, %r7;
    sub.u32 %r23, %r22, %r7;
    selp.u32 %r22, %r23, %r22, %p1;
    add.u32 %r23, %r22, 1;
    setp.ge.u32 %p1, %r23, %r7;
    selp.u32 %r23, 0, %r23, %p1;
    add.u32 %r24, %r23, 1;
    setp.ge.u32 %p1, %r24, %r7;
    selp.u32 %r24, 0, %r24, %p1;

    cvt.u64.u32 %rd10, %r22; shl.b64 %rd10, %rd10, 2; add.u64 %rd10, %rd3, %rd10;
    cvt.u64.u32 %rd11, %r23; shl.b64 %rd11, %rd11, 2; add.u64 %rd11, %rd3, %rd11;
    cvt.u64.u32 %rd12, %r24; shl.b64 %rd12, %rd12, 2; add.u64 %rd12, %rd3, %rd12;

    mov.b32 %hc0, 0x1eee1eee;
    mov.b32 %hc1, 0xc931c931;

    setp.lt.u32 %p1, %r6, %r36;
    cvt.u64.u32 %rd15, %r6;
    shl.b64 %rd15, %rd15, 4;
    add.u64 %rd8, %rd3, %rd15;

    mad.lo.u32 %r14, %r5, %r1, %r3;
    mul.wide.u32 %rd5, %r14, %r2;
    shl.b64 %rd5, %rd5, 1;
    add.u64 %rd5, %rd0, %rd5;
    add.u64 %rd5, %rd5, %rd15;

    mul.wide.u32 %rd19, %r1, %r2;
    shl.b64 %rd19, %rd19, 4;

    shr.u32 %r18, %r6, 2;
    setp.lt.u32 %p5, %r18, %r40;
    and.b32 %r11, %r6, 3;
    shl.b32 %r11, %r11, 1;
    shl.b32 %r17, %r5, 4;
    add.u32 %r17, %r17, %r11;
    cvt.u64.u32 %rd9, %r17;
    shl.b64 %rd9, %rd9, 2;
    cvt.u64.u32 %rd13, %r18;
    mul.lo.u64 %rd13, %rd13, %rd16;
    add.u64 %rd9, %rd9, %rd13;
    add.u64 %rd9, %rd1, %rd9;

    mov.f32 %d0, 0.0; mov.f32 %d1, 0.0; mov.f32 %d2, 0.0; mov.f32 %d3, 0.0;

    mov.u32 %r13, %r5;
    setp.lt.u32 %p0, %r13, %r0;
    @!%p0 bra L_GDTC_DONE;

    @%p1 ld.global.nc.v4.u32 {%pf0, %pf1, %pf2, %pf3}, [%rd5];

L_GDTC_LOOP:
    bar.warp.sync 0xffffffff;
    @%p1 st.shared.v4.u32 [%rd8], {%pf0, %pf1, %pf2, %pf3};
    bar.warp.sync 0xffffffff;

    add.u32 %r13, %r13, 8;
    setp.lt.u32 %p0, %r13, %r0;
    @!%p0 bra L_GDTC_COMP;
    add.u64 %rd5, %rd5, %rd19;
    @%p1 ld.global.nc.v4.u32 {%pf0, %pf1, %pf2, %pf3}, [%rd5];

L_GDTC_COMP:
    mov.b32 %mb0, 0;
    mov.b32 %mb1, 0;
    @%p5 ld.global.nc.v2.f32 {%f0, %f1}, [%rd9];
    @%p5 ld.global.nc.v2.f32 {%f2, %f3}, [%rd9 + 32];

    ld.shared.u32 %r25, [%rd10];
    ld.shared.u32 %r26, [%rd11];
    ld.shared.u32 %r27, [%rd12];
    shf.l.clamp.b32 %r28, %r26, %r25, %r21;
    shf.l.clamp.b32 %r29, %r27, %r26, %r21;

    shr.u32 %r30, %r28, 16; mul.lo.u32 %r31, %r30, 0x83DCD12D; dp4a.u32.u32 %r32, %r31, 0x01010101, 0x6400;
    shf.l.clamp.b32 %r28, %r29, %r28, %r8; shl.b32 %r29, %r29, %r8;
    shr.u32 %r30, %r28, 16; mul.lo.u32 %r31, %r30, 0x83DCD12D; dp4a.u32.u32 %r33, %r31, 0x01010101, 0x6400;
    prmt.b32 %tp0, %r32, %r33, 0x5410;
    fma.rn.f16x2 %ma0, %tp0, %hc0, %hc1;

    shf.l.clamp.b32 %r28, %r29, %r28, %r8; shl.b32 %r29, %r29, %r8;
    shr.u32 %r30, %r28, 16; mul.lo.u32 %r31, %r30, 0x83DCD12D; dp4a.u32.u32 %r32, %r31, 0x01010101, 0x6400;
    shf.l.clamp.b32 %r28, %r29, %r28, %r8; shl.b32 %r29, %r29, %r8;
    shr.u32 %r30, %r28, 16; mul.lo.u32 %r31, %r30, 0x83DCD12D; dp4a.u32.u32 %r33, %r31, 0x01010101, 0x6400;
    prmt.b32 %tp1, %r32, %r33, 0x5410;
    fma.rn.f16x2 %ma2, %tp1, %hc0, %hc1;

    shf.l.clamp.b32 %r28, %r29, %r28, %r8; shl.b32 %r29, %r29, %r8;
    shr.u32 %r30, %r28, 16; mul.lo.u32 %r31, %r30, 0x83DCD12D; dp4a.u32.u32 %r32, %r31, 0x01010101, 0x6400;
    shf.l.clamp.b32 %r28, %r29, %r28, %r8; shl.b32 %r29, %r29, %r8;
    shr.u32 %r30, %r28, 16; mul.lo.u32 %r31, %r30, 0x83DCD12D; dp4a.u32.u32 %r33, %r31, 0x01010101, 0x6400;
    prmt.b32 %tp0, %r32, %r33, 0x5410;
    fma.rn.f16x2 %ma1, %tp0, %hc0, %hc1;

    shf.l.clamp.b32 %r28, %r29, %r28, %r8; shl.b32 %r29, %r29, %r8;
    shr.u32 %r30, %r28, 16; mul.lo.u32 %r31, %r30, 0x83DCD12D; dp4a.u32.u32 %r32, %r31, 0x01010101, 0x6400;
    shf.l.clamp.b32 %r28, %r29, %r28, %r8;
    shr.u32 %r30, %r28, 16; mul.lo.u32 %r31, %r30, 0x83DCD12D; dp4a.u32.u32 %r33, %r31, 0x01010101, 0x6400;
    prmt.b32 %tp1, %r32, %r33, 0x5410;
    fma.rn.f16x2 %ma3, %tp1, %hc0, %hc1;

    @%p5 cvt.rn.f16x2.f32 %mb0, %f1, %f0;
    @%p5 cvt.rn.f16x2.f32 %mb1, %f3, %f2;

    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32
        {%d0, %d1, %d2, %d3},
        {%ma0, %ma1, %ma2, %ma3},
        {%mb0, %mb1},
        {%d0, %d1, %d2, %d3};

    add.u64 %rd9, %rd9, 512;
    @%p0 bra L_GDTC_LOOP;

L_GDTC_DONE:
    shl.b32 %r39, %r5, 7;
    shl.b32 %r35, %r11, 4;
    add.u32 %r39, %r39, %r35;
    add.u32 %r39, %r39, %r18;
    mov.u64 %rd14, s_red;
    cvt.u64.u32 %rd18, %r39; shl.b64 %rd18, %rd18, 2;
    add.u64 %rd14, %rd14, %rd18;

    st.shared.f32 [%rd14 +  0], %d0;
    st.shared.f32 [%rd14 + 32], %d2;
    st.shared.f32 [%rd14 + 64], %d1;
    st.shared.f32 [%rd14 + 96], %d3;

    bar.sync 0;
    setp.ge.u32 %p1, %r4, 128;
    @%p1 bra L_GDTC_EX;
    shr.u32 %r35, %r4, 4;
    and.b32 %r38, %r4, 15;
    setp.ge.u32 %p1, %r35, %r40;
    @%p1 bra L_GDTC_EX;

    shl.b32 %r39, %r35, 4;
    add.u32 %r39, %r39, %r38;
    mov.u64 %rd14, s_red;
    cvt.u64.u32 %rd18, %r39; shl.b64 %rd18, %rd18, 2;
    add.u64 %rd14, %rd14, %rd18;
    ld.shared.f32 %f10, [%rd14 +    0];
    ld.shared.f32 %f11, [%rd14 +  512];
    ld.shared.f32 %f12, [%rd14 + 1024];
    ld.shared.f32 %f13, [%rd14 + 1536];
    add.f32 %f10, %f10, %f11;
    add.f32 %f12, %f12, %f13;
    add.f32 %f10, %f10, %f12;
    ld.shared.f32 %f11, [%rd14 + 2048];
    ld.shared.f32 %f12, [%rd14 + 2560];
    ld.shared.f32 %f13, [%rd14 + 3072];
    ld.shared.f32 %f14, [%rd14 + 3584];
    add.f32 %f11, %f11, %f12;
    add.f32 %f13, %f13, %f14;
    add.f32 %f11, %f11, %f13;
    add.f32 %f10, %f10, %f11;

    cvt.u64.u32 %rd20, %r35;
    mul.lo.u64 %rd20, %rd20, %rd17;
    shl.b32 %r39, %r3, 4;
    add.u32 %r39, %r39, %r38;
    cvt.u64.u32 %rd21, %r39; shl.b64 %rd21, %rd21, 2;
    add.u64 %rd20, %rd20, %rd21;
    add.u64 %rd20, %rd2, %rd20;
    st.global.f32 [%rd20], %f10;

L_GDTC_EX:
    ret;
}

// ============================================================================
// 46. dsv41_had128_post_swiglu_pre_grouped_f32: Packed-Row Grouped Triple-Fused SwiGLU!
//     Launches ALL `E_act` experts in 1 single 3D grid `(inter_chunks, 8, E_act)`, block=32!
// ============================================================================
.visible .entry dsv41_had128_post_swiglu_pre_grouped_f32(
    .param .u64 p_desc,
    .param .u64 p_gate_rot,
    .param .u64 p_up_rot,
    .param .u64 p_out_rot,
    .param .u32 p_chunks_per_row,
    .param .f32 p_limit
)
{
    .reg .pred %p<3>;
    .reg .u16 %rs<4>;
    .reg .f16 %h<4>;
    .reg .u32 %r<20>;
    .reg .u64 %rd<18>;
    .reg .f32 %f<18>;
    .reg .f32 %g<4>;
    .reg .f32 %u<4>;
    .reg .f32 %lim, %nlim, %t0, %t1;

    ld.param.u64 %rd14, [p_desc];
    mov.u32 %r16, %ctaid.z;       // expert idx e
    cvt.u64.u32 %rd15, %r16;
    shl.b64 %rd15, %rd15, 7;
    add.u64 %rd15, %rd14, %rd15;

    mov.u32 %r17, %ctaid.y;       // ai = 0..7
    ld.global.nc.u32 %r18, [%rd15 + 88]; // run_m
    setp.ge.u32 %p0, %r17, %r18;
    @%p0 bra L_GSW_EX;

    ld.param.u64 %rd0, [p_gate_rot];
    ld.param.u64 %rd1, [p_up_rot];
    ld.param.u64 %rd2, [p_out_rot];
    ld.global.nc.u64 %rd11, [%rd15 + 16]; // w1_svh
    ld.global.nc.u64 %rd12, [%rd15 + 40]; // w3_svh
    ld.global.nc.u64 %rd13, [%rd15 + 56]; // w2_suh
    ld.global.nc.u32 %r19,  [%rd15 + 84]; // row_off
    ld.param.u32 %r0, [p_chunks_per_row];
    ld.param.f32 %lim, [p_limit];
    neg.f32 %nlim, %lim;

    add.u32 %r4, %r19, %r17;      // row = row_off + ai
    mov.u32 %r5, %ctaid.x;        // chunk
    mov.u32 %r3, %tid.x;          // lane 0..31

    shl.b32 %r6, %r5, 7;
    shl.b32 %r7, %r3, 2;
    add.u32 %r8, %r6, %r7;

    mul.lo.u32 %r9, %r4, %r0; shl.b32 %r9, %r9, 7; add.u32 %r9, %r9, %r8;
    cvt.u64.u32 %rd3, %r9; shl.b64 %rd3, %rd3, 2;
    add.u64 %rd4, %rd0, %rd3;
    add.u64 %rd5, %rd1, %rd3;
    add.u64 %rd6, %rd2, %rd3;

    cvt.u64.u32 %rd7, %r8; shl.b64 %rd7, %rd7, 1;
    add.u64 %rd8,  %rd11, %rd7;
    add.u64 %rd9,  %rd12, %rd7;
    add.u64 %rd10, %rd13, %rd7;

    // 1. Post-Hadamard(gate_rot) * svh1 -> %g0..%g3
    ld.global.nc.v4.f32 {%f0, %f1, %f2, %f3}, [%rd4];
    ld.global.nc.v2.u32 {%r10, %r11}, [%rd8];
    add.f32 %f8, %f0, %f1; sub.f32 %f9, %f0, %f1;
    add.f32 %f10, %f2, %f3; sub.f32 %f11, %f2, %f3;
    add.f32 %f0, %f8, %f10; add.f32 %f1, %f9, %f11;
    sub.f32 %f2, %f8, %f10; sub.f32 %f3, %f9, %f11;
    shfl.sync.bfly.b32 %f12, %f0, 1, 0x1f, 0xffffffff; shfl.sync.bfly.b32 %f13, %f1, 1, 0x1f, 0xffffffff;
    shfl.sync.bfly.b32 %f14, %f2, 1, 0x1f, 0xffffffff; shfl.sync.bfly.b32 %f15, %f3, 1, 0x1f, 0xffffffff;
    and.b32 %r14, %r3, 1; setp.ne.u32 %p1, %r14, 0;
    @%p1 neg.f32 %f0, %f0; @%p1 neg.f32 %f1, %f1; @%p1 neg.f32 %f2, %f2; @%p1 neg.f32 %f3, %f3;
    add.f32 %f0, %f0, %f12; add.f32 %f1, %f1, %f13; add.f32 %f2, %f2, %f14; add.f32 %f3, %f3, %f15;
    shfl.sync.bfly.b32 %f12, %f0, 2, 0x1f, 0xffffffff; shfl.sync.bfly.b32 %f13, %f1, 2, 0x1f, 0xffffffff;
    shfl.sync.bfly.b32 %f14, %f2, 2, 0x1f, 0xffffffff; shfl.sync.bfly.b32 %f15, %f3, 2, 0x1f, 0xffffffff;
    and.b32 %r14, %r3, 2; setp.ne.u32 %p1, %r14, 0;
    @%p1 neg.f32 %f0, %f0; @%p1 neg.f32 %f1, %f1; @%p1 neg.f32 %f2, %f2; @%p1 neg.f32 %f3, %f3;
    add.f32 %f0, %f0, %f12; add.f32 %f1, %f1, %f13; add.f32 %f2, %f2, %f14; add.f32 %f3, %f3, %f15;
    shfl.sync.bfly.b32 %f12, %f0, 4, 0x1f, 0xffffffff; shfl.sync.bfly.b32 %f13, %f1, 4, 0x1f, 0xffffffff;
    shfl.sync.bfly.b32 %f14, %f2, 4, 0x1f, 0xffffffff; shfl.sync.bfly.b32 %f15, %f3, 4, 0x1f, 0xffffffff;
    and.b32 %r14, %r3, 4; setp.ne.u32 %p1, %r14, 0;
    @%p1 neg.f32 %f0, %f0; @%p1 neg.f32 %f1, %f1; @%p1 neg.f32 %f2, %f2; @%p1 neg.f32 %f3, %f3;
    add.f32 %f0, %f0, %f12; add.f32 %f1, %f1, %f13; add.f32 %f2, %f2, %f14; add.f32 %f3, %f3, %f15;
    shfl.sync.bfly.b32 %f12, %f0, 8, 0x1f, 0xffffffff; shfl.sync.bfly.b32 %f13, %f1, 8, 0x1f, 0xffffffff;
    shfl.sync.bfly.b32 %f14, %f2, 8, 0x1f, 0xffffffff; shfl.sync.bfly.b32 %f15, %f3, 8, 0x1f, 0xffffffff;
    and.b32 %r14, %r3, 8; setp.ne.u32 %p1, %r14, 0;
    @%p1 neg.f32 %f0, %f0; @%p1 neg.f32 %f1, %f1; @%p1 neg.f32 %f2, %f2; @%p1 neg.f32 %f3, %f3;
    add.f32 %f0, %f0, %f12; add.f32 %f1, %f1, %f13; add.f32 %f2, %f2, %f14; add.f32 %f3, %f3, %f15;
    shfl.sync.bfly.b32 %f12, %f0, 16, 0x1f, 0xffffffff; shfl.sync.bfly.b32 %f13, %f1, 16, 0x1f, 0xffffffff;
    shfl.sync.bfly.b32 %f14, %f2, 16, 0x1f, 0xffffffff; shfl.sync.bfly.b32 %f15, %f3, 16, 0x1f, 0xffffffff;
    and.b32 %r14, %r3, 16; setp.ne.u32 %p1, %r14, 0;
    @%p1 neg.f32 %f0, %f0; @%p1 neg.f32 %f1, %f1; @%p1 neg.f32 %f2, %f2; @%p1 neg.f32 %f3, %f3;
    add.f32 %f0, %f0, %f12; add.f32 %f1, %f1, %f13; add.f32 %f2, %f2, %f14; add.f32 %f3, %f3, %f15;
    cvt.u16.u32 %rs0, %r10; shr.u32 %r12, %r10, 16; cvt.u16.u32 %rs1, %r12;
    cvt.u16.u32 %rs2, %r11; shr.u32 %r13, %r11, 16; cvt.u16.u32 %rs3, %r13;
    mov.b16 %h0, %rs0; cvt.f32.f16 %f4, %h0;
    mov.b16 %h1, %rs1; cvt.f32.f16 %f5, %h1;
    mov.b16 %h2, %rs2; cvt.f32.f16 %f6, %h2;
    mov.b16 %h3, %rs3; cvt.f32.f16 %f7, %h3;
    mul.f32 %f0, %f0, 0f3DB504F3; mul.f32 %g0, %f0, %f4;
    mul.f32 %f1, %f1, 0f3DB504F3; mul.f32 %g1, %f1, %f5;
    mul.f32 %f2, %f2, 0f3DB504F3; mul.f32 %g2, %f2, %f6;
    mul.f32 %f3, %f3, 0f3DB504F3; mul.f32 %g3, %f3, %f7;

    // 2. Post-Hadamard(up_rot) * svh3 -> %u0..%u3
    ld.global.nc.v4.f32 {%f0, %f1, %f2, %f3}, [%rd5];
    ld.global.nc.v2.u32 {%r10, %r11}, [%rd9];
    add.f32 %f8, %f0, %f1; sub.f32 %f9, %f0, %f1;
    add.f32 %f10, %f2, %f3; sub.f32 %f11, %f2, %f3;
    add.f32 %f0, %f8, %f10; add.f32 %f1, %f9, %f11;
    sub.f32 %f2, %f8, %f10; sub.f32 %f3, %f9, %f11;
    shfl.sync.bfly.b32 %f12, %f0, 1, 0x1f, 0xffffffff; shfl.sync.bfly.b32 %f13, %f1, 1, 0x1f, 0xffffffff;
    shfl.sync.bfly.b32 %f14, %f2, 1, 0x1f, 0xffffffff; shfl.sync.bfly.b32 %f15, %f3, 1, 0x1f, 0xffffffff;
    and.b32 %r14, %r3, 1; setp.ne.u32 %p1, %r14, 0;
    @%p1 neg.f32 %f0, %f0; @%p1 neg.f32 %f1, %f1; @%p1 neg.f32 %f2, %f2; @%p1 neg.f32 %f3, %f3;
    add.f32 %f0, %f0, %f12; add.f32 %f1, %f1, %f13; add.f32 %f2, %f2, %f14; add.f32 %f3, %f3, %f15;
    shfl.sync.bfly.b32 %f12, %f0, 2, 0x1f, 0xffffffff; shfl.sync.bfly.b32 %f13, %f1, 2, 0x1f, 0xffffffff;
    shfl.sync.bfly.b32 %f14, %f2, 2, 0x1f, 0xffffffff; shfl.sync.bfly.b32 %f15, %f3, 2, 0x1f, 0xffffffff;
    and.b32 %r14, %r3, 2; setp.ne.u32 %p1, %r14, 0;
    @%p1 neg.f32 %f0, %f0; @%p1 neg.f32 %f1, %f1; @%p1 neg.f32 %f2, %f2; @%p1 neg.f32 %f3, %f3;
    add.f32 %f0, %f0, %f12; add.f32 %f1, %f1, %f13; add.f32 %f2, %f2, %f14; add.f32 %f3, %f3, %f15;
    shfl.sync.bfly.b32 %f12, %f0, 4, 0x1f, 0xffffffff; shfl.sync.bfly.b32 %f13, %f1, 4, 0x1f, 0xffffffff;
    shfl.sync.bfly.b32 %f14, %f2, 4, 0x1f, 0xffffffff; shfl.sync.bfly.b32 %f15, %f3, 4, 0x1f, 0xffffffff;
    and.b32 %r14, %r3, 4; setp.ne.u32 %p1, %r14, 0;
    @%p1 neg.f32 %f0, %f0; @%p1 neg.f32 %f1, %f1; @%p1 neg.f32 %f2, %f2; @%p1 neg.f32 %f3, %f3;
    add.f32 %f0, %f0, %f12; add.f32 %f1, %f1, %f13; add.f32 %f2, %f2, %f14; add.f32 %f3, %f3, %f15;
    shfl.sync.bfly.b32 %f12, %f0, 8, 0x1f, 0xffffffff; shfl.sync.bfly.b32 %f13, %f1, 8, 0x1f, 0xffffffff;
    shfl.sync.bfly.b32 %f14, %f2, 8, 0x1f, 0xffffffff; shfl.sync.bfly.b32 %f15, %f3, 8, 0x1f, 0xffffffff;
    and.b32 %r14, %r3, 8; setp.ne.u32 %p1, %r14, 0;
    @%p1 neg.f32 %f0, %f0; @%p1 neg.f32 %f1, %f1; @%p1 neg.f32 %f2, %f2; @%p1 neg.f32 %f3, %f3;
    add.f32 %f0, %f0, %f12; add.f32 %f1, %f1, %f13; add.f32 %f2, %f2, %f14; add.f32 %f3, %f3, %f15;
    shfl.sync.bfly.b32 %f12, %f0, 16, 0x1f, 0xffffffff; shfl.sync.bfly.b32 %f13, %f1, 16, 0x1f, 0xffffffff;
    shfl.sync.bfly.b32 %f14, %f2, 16, 0x1f, 0xffffffff; shfl.sync.bfly.b32 %f15, %f3, 16, 0x1f, 0xffffffff;
    and.b32 %r14, %r3, 16; setp.ne.u32 %p1, %r14, 0;
    @%p1 neg.f32 %f0, %f0; @%p1 neg.f32 %f1, %f1; @%p1 neg.f32 %f2, %f2; @%p1 neg.f32 %f3, %f3;
    add.f32 %f0, %f0, %f12; add.f32 %f1, %f1, %f13; add.f32 %f2, %f2, %f14; add.f32 %f3, %f3, %f15;
    cvt.u16.u32 %rs0, %r10; shr.u32 %r12, %r10, 16; cvt.u16.u32 %rs1, %r12;
    cvt.u16.u32 %rs2, %r11; shr.u32 %r13, %r11, 16; cvt.u16.u32 %rs3, %r13;
    mov.b16 %h0, %rs0; cvt.f32.f16 %f4, %h0;
    mov.b16 %h1, %rs1; cvt.f32.f16 %f5, %h1;
    mov.b16 %h2, %rs2; cvt.f32.f16 %f6, %h2;
    mov.b16 %h3, %rs3; cvt.f32.f16 %f7, %h3;
    mul.f32 %f0, %f0, 0f3DB504F3; mul.f32 %u0, %f0, %f4;
    mul.f32 %f1, %f1, 0f3DB504F3; mul.f32 %u1, %f1, %f5;
    mul.f32 %f2, %f2, 0f3DB504F3; mul.f32 %u2, %f2, %f6;
    mul.f32 %f3, %f3, 0f3DB504F3; mul.f32 %u3, %f3, %f7;

    // 3. Clamped SwiGLU(%g, %u) * w2_suh -> Pre-Hadamard -> out_rot
    ld.global.nc.v2.u32 {%r10, %r11}, [%rd10];
    cvt.u16.u32 %rs0, %r10; shr.u32 %r12, %r10, 16; cvt.u16.u32 %rs1, %r12;
    cvt.u16.u32 %rs2, %r11; shr.u32 %r13, %r11, 16; cvt.u16.u32 %rs3, %r13;
    mov.b16 %h0, %rs0; cvt.f32.f16 %f4, %h0;
    mov.b16 %h1, %rs1; cvt.f32.f16 %f5, %h1;
    mov.b16 %h2, %rs2; cvt.f32.f16 %f6, %h2;
    mov.b16 %h3, %rs3; cvt.f32.f16 %f7, %h3;

    min.f32 %g0, %g0, %lim; min.f32 %u0, %u0, %lim; max.f32 %u0, %u0, %nlim;
    mul.f32 %t0, %g0, 0fBFB8AA3B; ex2.approx.f32 %t1, %t0; add.f32 %t1, %t1, 1.0; rcp.approx.f32 %t1, %t1;
    mul.f32 %f0, %g0, %t1; mul.f32 %f0, %f0, %u0; mul.f32 %f0, %f0, %f4;

    min.f32 %g1, %g1, %lim; min.f32 %u1, %u1, %lim; max.f32 %u1, %u1, %nlim;
    mul.f32 %t0, %g1, 0fBFB8AA3B; ex2.approx.f32 %t1, %t0; add.f32 %t1, %t1, 1.0; rcp.approx.f32 %t1, %t1;
    mul.f32 %f1, %g1, %t1; mul.f32 %f1, %f1, %u1; mul.f32 %f1, %f1, %f5;

    min.f32 %g2, %g2, %lim; min.f32 %u2, %u2, %lim; max.f32 %u2, %u2, %nlim;
    mul.f32 %t0, %g2, 0fBFB8AA3B; ex2.approx.f32 %t1, %t0; add.f32 %t1, %t1, 1.0; rcp.approx.f32 %t1, %t1;
    mul.f32 %f2, %g2, %t1; mul.f32 %f2, %f2, %u2; mul.f32 %f2, %f2, %f6;

    min.f32 %g3, %g3, %lim; min.f32 %u3, %u3, %lim; max.f32 %u3, %u3, %nlim;
    mul.f32 %t0, %g3, 0fBFB8AA3B; ex2.approx.f32 %t1, %t0; add.f32 %t1, %t1, 1.0; rcp.approx.f32 %t1, %t1;
    mul.f32 %f3, %g3, %t1; mul.f32 %f3, %f3, %u3; mul.f32 %f3, %f3, %f7;

    add.f32 %f8, %f0, %f1; sub.f32 %f9, %f0, %f1;
    add.f32 %f10, %f2, %f3; sub.f32 %f11, %f2, %f3;
    add.f32 %f0, %f8, %f10; add.f32 %f1, %f9, %f11;
    sub.f32 %f2, %f8, %f10; sub.f32 %f3, %f9, %f11;
    shfl.sync.bfly.b32 %f12, %f0, 1, 0x1f, 0xffffffff; shfl.sync.bfly.b32 %f13, %f1, 1, 0x1f, 0xffffffff;
    shfl.sync.bfly.b32 %f14, %f2, 1, 0x1f, 0xffffffff; shfl.sync.bfly.b32 %f15, %f3, 1, 0x1f, 0xffffffff;
    and.b32 %r14, %r3, 1; setp.ne.u32 %p1, %r14, 0;
    @%p1 neg.f32 %f0, %f0; @%p1 neg.f32 %f1, %f1; @%p1 neg.f32 %f2, %f2; @%p1 neg.f32 %f3, %f3;
    add.f32 %f0, %f0, %f12; add.f32 %f1, %f1, %f13; add.f32 %f2, %f2, %f14; add.f32 %f3, %f3, %f15;
    shfl.sync.bfly.b32 %f12, %f0, 2, 0x1f, 0xffffffff; shfl.sync.bfly.b32 %f13, %f1, 2, 0x1f, 0xffffffff;
    shfl.sync.bfly.b32 %f14, %f2, 2, 0x1f, 0xffffffff; shfl.sync.bfly.b32 %f15, %f3, 2, 0x1f, 0xffffffff;
    and.b32 %r14, %r3, 2; setp.ne.u32 %p1, %r14, 0;
    @%p1 neg.f32 %f0, %f0; @%p1 neg.f32 %f1, %f1; @%p1 neg.f32 %f2, %f2; @%p1 neg.f32 %f3, %f3;
    add.f32 %f0, %f0, %f12; add.f32 %f1, %f1, %f13; add.f32 %f2, %f2, %f14; add.f32 %f3, %f3, %f15;
    shfl.sync.bfly.b32 %f12, %f0, 4, 0x1f, 0xffffffff; shfl.sync.bfly.b32 %f13, %f1, 4, 0x1f, 0xffffffff;
    shfl.sync.bfly.b32 %f14, %f2, 4, 0x1f, 0xffffffff; shfl.sync.bfly.b32 %f15, %f3, 4, 0x1f, 0xffffffff;
    and.b32 %r14, %r3, 4; setp.ne.u32 %p1, %r14, 0;
    @%p1 neg.f32 %f0, %f0; @%p1 neg.f32 %f1, %f1; @%p1 neg.f32 %f2, %f2; @%p1 neg.f32 %f3, %f3;
    add.f32 %f0, %f0, %f12; add.f32 %f1, %f1, %f13; add.f32 %f2, %f2, %f14; add.f32 %f3, %f3, %f15;
    shfl.sync.bfly.b32 %f12, %f0, 8, 0x1f, 0xffffffff; shfl.sync.bfly.b32 %f13, %f1, 8, 0x1f, 0xffffffff;
    shfl.sync.bfly.b32 %f14, %f2, 8, 0x1f, 0xffffffff; shfl.sync.bfly.b32 %f15, %f3, 8, 0x1f, 0xffffffff;
    and.b32 %r14, %r3, 8; setp.ne.u32 %p1, %r14, 0;
    @%p1 neg.f32 %f0, %f0; @%p1 neg.f32 %f1, %f1; @%p1 neg.f32 %f2, %f2; @%p1 neg.f32 %f3, %f3;
    add.f32 %f0, %f0, %f12; add.f32 %f1, %f1, %f13; add.f32 %f2, %f2, %f14; add.f32 %f3, %f3, %f15;
    shfl.sync.bfly.b32 %f12, %f0, 16, 0x1f, 0xffffffff; shfl.sync.bfly.b32 %f13, %f1, 16, 0x1f, 0xffffffff;
    shfl.sync.bfly.b32 %f14, %f2, 16, 0x1f, 0xffffffff; shfl.sync.bfly.b32 %f15, %f3, 16, 0x1f, 0xffffffff;
    and.b32 %r14, %r3, 16; setp.ne.u32 %p1, %r14, 0;
    @%p1 neg.f32 %f0, %f0; @%p1 neg.f32 %f1, %f1; @%p1 neg.f32 %f2, %f2; @%p1 neg.f32 %f3, %f3;
    add.f32 %f0, %f0, %f12; add.f32 %f1, %f1, %f13; add.f32 %f2, %f2, %f14; add.f32 %f3, %f3, %f15;
    mul.f32 %f0, %f0, 0f3DB504F3; mul.f32 %f1, %f1, 0f3DB504F3;
    mul.f32 %f2, %f2, 0f3DB504F3; mul.f32 %f3, %f3, 0f3DB504F3;
    st.global.v4.f32 [%rd6], {%f0, %f1, %f2, %f3};

L_GSW_EX:
    ret;
}

// ============================================================================
// 47. exl3_mul1_gemm_tc_grouped_f32: Packed-Row Grouped Multi-Expert Down-Proj TC GEMM (w2)!
//     Launches ALL `E_act` experts' w2 in 1 single 3D grid `(n_blocks, 1, E_act)`, block=256!
// ============================================================================
.visible .entry exl3_mul1_gemm_tc_grouped_f32(
    .param .u64 p_desc,
    .param .u64 p_x_base,
    .param .u64 p_y_base,
    .param .u32 p_k_blocks,
    .param .u32 p_n_blocks
)
{
    .shared .align 16 .u32 s_tile[512];
    .shared .align 16 .f32 s_red[1024];
    .reg .pred %p<6>;
    .reg .u32 %r<46>;
    .reg .u32 %pf<4>;
    .reg .b32 %ma<4>;
    .reg .b32 %mb<2>;
    .reg .b32 %hc<2>;
    .reg .b32 %tp<2>;
    .reg .u64 %rd<26>;
    .reg .f32 %f<16>;
    .reg .f32 %d<4>;

    ld.param.u64 %rd24, [p_desc];
    mov.u32 %r44, %ctaid.z;       // expert idx e
    cvt.u64.u32 %rd25, %r44;
    shl.b64 %rd25, %rd25, 7;
    add.u64 %rd25, %rd24, %rd25;

    ld.param.u32 %r0, [p_k_blocks];
    ld.param.u32 %r1, [p_n_blocks];
    ld.global.nc.u64 %rd0, [%rd25 + 48]; // w2_tr
    ld.global.nc.u32 %r2,  [%rd25 + 80]; // packed2
    ld.global.nc.u32 %r45, [%rd25 + 84]; // row_off
    ld.global.nc.u32 %r40, [%rd25 + 88]; // run_m

    ld.param.u64 %rd1, [p_x_base];
    ld.param.u64 %rd2, [p_y_base];
    cvt.u64.u32 %rd16, %r0; shl.b64 %rd16, %rd16, 6;
    cvt.u64.u32 %rd17, %r1; shl.b64 %rd17, %rd17, 6;
    cvt.u64.u32 %rd22, %r45;
    mul.lo.u64 %rd23, %rd22, %rd16; add.u64 %rd1, %rd1, %rd23;
    mul.lo.u64 %rd23, %rd22, %rd17; add.u64 %rd2, %rd2, %rd23;

    mov.u32 %r3, %ctaid.x;
    setp.ge.u32 %p0, %r3, %r1;
    @%p0 bra L_GW2_EX;

    mov.u32 %r4, %tid.x;
    shr.u32 %r5, %r4, 5;
    and.b32 %r6, %r4, 31;

    shr.u32 %r7, %r2, 1;
    shr.u32 %r36, %r7, 2;
    shr.u32 %r8, %r2, 4;

    mov.u64 %rd3, s_tile;
    shl.b32 %r10, %r5, 8;
    cvt.u64.u32 %rd4, %r10;
    add.u64 %rd3, %rd3, %rd4;

    shl.b32 %r19, %r6, 3;
    add.u32 %r19, %r19, 257;
    mul.lo.u32 %r20, %r19, %r8;
    sub.u32 %r20, %r20, 16;
    and.b32 %r21, %r20, 31;
    shr.u32 %r22, %r20, 5;
    setp.ge.u32 %p1, %r22, %r7;
    sub.u32 %r23, %r22, %r7;
    selp.u32 %r22, %r23, %r22, %p1;
    add.u32 %r23, %r22, 1;
    setp.ge.u32 %p1, %r23, %r7;
    selp.u32 %r23, 0, %r23, %p1;
    add.u32 %r24, %r23, 1;
    setp.ge.u32 %p1, %r24, %r7;
    selp.u32 %r24, 0, %r24, %p1;

    cvt.u64.u32 %rd10, %r22; shl.b64 %rd10, %rd10, 2; add.u64 %rd10, %rd3, %rd10;
    cvt.u64.u32 %rd11, %r23; shl.b64 %rd11, %rd11, 2; add.u64 %rd11, %rd3, %rd11;
    cvt.u64.u32 %rd12, %r24; shl.b64 %rd12, %rd12, 2; add.u64 %rd12, %rd3, %rd12;

    mov.b32 %hc0, 0x1eee1eee;
    mov.b32 %hc1, 0xc931c931;

    setp.lt.u32 %p1, %r6, %r36;
    cvt.u64.u32 %rd15, %r6;
    shl.b64 %rd15, %rd15, 4;
    add.u64 %rd8, %rd3, %rd15;

    mad.lo.u32 %r14, %r5, %r1, %r3;
    mul.wide.u32 %rd5, %r14, %r2;
    shl.b64 %rd5, %rd5, 1;
    add.u64 %rd5, %rd0, %rd5;
    add.u64 %rd5, %rd5, %rd15;

    mul.wide.u32 %rd19, %r1, %r2;
    shl.b64 %rd19, %rd19, 4;

    shr.u32 %r18, %r6, 2;
    setp.lt.u32 %p5, %r18, %r40;
    and.b32 %r11, %r6, 3;
    shl.b32 %r11, %r11, 1;
    shl.b32 %r17, %r5, 4;
    add.u32 %r17, %r17, %r11;
    cvt.u64.u32 %rd9, %r17;
    shl.b64 %rd9, %rd9, 2;
    cvt.u64.u32 %rd13, %r18;
    mul.lo.u64 %rd13, %rd13, %rd16;
    add.u64 %rd9, %rd9, %rd13;
    add.u64 %rd9, %rd1, %rd9;

    mov.f32 %d0, 0.0; mov.f32 %d1, 0.0; mov.f32 %d2, 0.0; mov.f32 %d3, 0.0;

    mov.u32 %r13, %r5;
    setp.lt.u32 %p0, %r13, %r0;
    @!%p0 bra L_GW2_DONE;

    @%p1 ld.global.nc.v4.u32 {%pf0, %pf1, %pf2, %pf3}, [%rd5];

L_GW2_LOOP:
    bar.warp.sync 0xffffffff;
    @%p1 st.shared.v4.u32 [%rd8], {%pf0, %pf1, %pf2, %pf3};
    bar.warp.sync 0xffffffff;

    add.u32 %r13, %r13, 8;
    setp.lt.u32 %p0, %r13, %r0;
    @!%p0 bra L_GW2_COMP;
    add.u64 %rd5, %rd5, %rd19;
    @%p1 ld.global.nc.v4.u32 {%pf0, %pf1, %pf2, %pf3}, [%rd5];

L_GW2_COMP:
    mov.b32 %mb0, 0;
    mov.b32 %mb1, 0;
    @%p5 ld.global.nc.v2.f32 {%f0, %f1}, [%rd9];
    @%p5 ld.global.nc.v2.f32 {%f2, %f3}, [%rd9 + 32];

    ld.shared.u32 %r25, [%rd10];
    ld.shared.u32 %r26, [%rd11];
    ld.shared.u32 %r27, [%rd12];
    shf.l.clamp.b32 %r28, %r26, %r25, %r21;
    shf.l.clamp.b32 %r29, %r27, %r26, %r21;

    shr.u32 %r30, %r28, 16; mul.lo.u32 %r31, %r30, 0x83DCD12D; dp4a.u32.u32 %r32, %r31, 0x01010101, 0x6400;
    shf.l.clamp.b32 %r28, %r29, %r28, %r8; shl.b32 %r29, %r29, %r8;
    shr.u32 %r30, %r28, 16; mul.lo.u32 %r31, %r30, 0x83DCD12D; dp4a.u32.u32 %r33, %r31, 0x01010101, 0x6400;
    prmt.b32 %tp0, %r32, %r33, 0x5410;
    fma.rn.f16x2 %ma0, %tp0, %hc0, %hc1;

    shf.l.clamp.b32 %r28, %r29, %r28, %r8; shl.b32 %r29, %r29, %r8;
    shr.u32 %r30, %r28, 16; mul.lo.u32 %r31, %r30, 0x83DCD12D; dp4a.u32.u32 %r32, %r31, 0x01010101, 0x6400;
    shf.l.clamp.b32 %r28, %r29, %r28, %r8; shl.b32 %r29, %r29, %r8;
    shr.u32 %r30, %r28, 16; mul.lo.u32 %r31, %r30, 0x83DCD12D; dp4a.u32.u32 %r33, %r31, 0x01010101, 0x6400;
    prmt.b32 %tp1, %r32, %r33, 0x5410;
    fma.rn.f16x2 %ma2, %tp1, %hc0, %hc1;

    shf.l.clamp.b32 %r28, %r29, %r28, %r8; shl.b32 %r29, %r29, %r8;
    shr.u32 %r30, %r28, 16; mul.lo.u32 %r31, %r30, 0x83DCD12D; dp4a.u32.u32 %r32, %r31, 0x01010101, 0x6400;
    shf.l.clamp.b32 %r28, %r29, %r28, %r8; shl.b32 %r29, %r29, %r8;
    shr.u32 %r30, %r28, 16; mul.lo.u32 %r31, %r30, 0x83DCD12D; dp4a.u32.u32 %r33, %r31, 0x01010101, 0x6400;
    prmt.b32 %tp0, %r32, %r33, 0x5410;
    fma.rn.f16x2 %ma1, %tp0, %hc0, %hc1;

    shf.l.clamp.b32 %r28, %r29, %r28, %r8; shl.b32 %r29, %r29, %r8;
    shr.u32 %r30, %r28, 16; mul.lo.u32 %r31, %r30, 0x83DCD12D; dp4a.u32.u32 %r32, %r31, 0x01010101, 0x6400;
    shf.l.clamp.b32 %r28, %r29, %r28, %r8;
    shr.u32 %r30, %r28, 16; mul.lo.u32 %r31, %r30, 0x83DCD12D; dp4a.u32.u32 %r33, %r31, 0x01010101, 0x6400;
    prmt.b32 %tp1, %r32, %r33, 0x5410;
    fma.rn.f16x2 %ma3, %tp1, %hc0, %hc1;

    @%p5 cvt.rn.f16x2.f32 %mb0, %f1, %f0;
    @%p5 cvt.rn.f16x2.f32 %mb1, %f3, %f2;

    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32
        {%d0, %d1, %d2, %d3},
        {%ma0, %ma1, %ma2, %ma3},
        {%mb0, %mb1},
        {%d0, %d1, %d2, %d3};

    add.u64 %rd9, %rd9, 512;
    @%p0 bra L_GW2_LOOP;

L_GW2_DONE:
    shl.b32 %r39, %r5, 7;
    shl.b32 %r35, %r11, 4;
    add.u32 %r39, %r39, %r35;
    add.u32 %r39, %r39, %r18;
    mov.u64 %rd14, s_red;
    cvt.u64.u32 %rd18, %r39; shl.b64 %rd18, %rd18, 2;
    add.u64 %rd14, %rd14, %rd18;

    st.shared.f32 [%rd14 +  0], %d0;
    st.shared.f32 [%rd14 + 32], %d2;
    st.shared.f32 [%rd14 + 64], %d1;
    st.shared.f32 [%rd14 + 96], %d3;

    bar.sync 0;
    setp.ge.u32 %p1, %r4, 128;
    @%p1 bra L_GW2_EX;
    shr.u32 %r35, %r4, 4;
    and.b32 %r38, %r4, 15;
    setp.ge.u32 %p1, %r35, %r40;
    @%p1 bra L_GW2_EX;

    shl.b32 %r39, %r35, 4;
    add.u32 %r39, %r39, %r38;
    mov.u64 %rd14, s_red;
    cvt.u64.u32 %rd18, %r39; shl.b64 %rd18, %rd18, 2;
    add.u64 %rd14, %rd14, %rd18;
    ld.shared.f32 %f10, [%rd14 +    0];
    ld.shared.f32 %f11, [%rd14 +  512];
    ld.shared.f32 %f12, [%rd14 + 1024];
    ld.shared.f32 %f13, [%rd14 + 1536];
    add.f32 %f10, %f10, %f11;
    add.f32 %f12, %f12, %f13;
    add.f32 %f10, %f10, %f12;
    ld.shared.f32 %f11, [%rd14 + 2048];
    ld.shared.f32 %f12, [%rd14 + 2560];
    ld.shared.f32 %f13, [%rd14 + 3072];
    ld.shared.f32 %f14, [%rd14 + 3584];
    add.f32 %f11, %f11, %f12;
    add.f32 %f13, %f13, %f14;
    add.f32 %f11, %f11, %f13;
    add.f32 %f10, %f10, %f11;

    cvt.u64.u32 %rd20, %r35;
    mul.lo.u64 %rd20, %rd20, %rd17;
    shl.b32 %r39, %r3, 4;
    add.u32 %r39, %r39, %r38;
    cvt.u64.u32 %rd21, %r39; shl.b64 %rd21, %rd21, 2;
    add.u64 %rd20, %rd20, %rd21;
    add.u64 %rd20, %rd2, %rd20;
    st.global.f32 [%rd20], %f10;

L_GW2_EX:
    ret;
}

// ============================================================================
// 48. exl3_had128_scatter_accum_grouped_f32: Zero-Atomic Deterministic Grouped Accum!
//     Each warp owns ONE `(chunk, dst_m)` of `d_sub_y`, loads it ONCE, accumulates ALL
//     matching experts `e = 0..num_experts-1` in exact deterministic order, and stores ONCE!
//     grid = (dim_chunks, batch_m, 1), block = (32, 1, 1).
// ============================================================================
.visible .entry exl3_had128_scatter_accum_grouped_f32(
    .param .u64 p_desc,
    .param .u64 p_in_rot,
    .param .u64 p_sub_y,
    .param .u32 p_chunks_per_row,
    .param .u32 p_num_experts
)
{
    .reg .pred %p<5>;
    .reg .u16 %rs<4>;
    .reg .f16 %h<4>;
    .reg .u32 %r<24>;
    .reg .u64 %rd<14>;
    .reg .f32 %f<20>;
    .reg .f32 %y<4>;
    .reg .f32 %rw;

    ld.param.u64 %rd10, [p_desc];
    ld.param.u64 %rd0,  [p_in_rot];
    ld.param.u64 %rd1,  [p_sub_y];
    ld.param.u32 %r0,   [p_chunks_per_row];
    ld.param.u32 %r18,  [p_num_experts];

    mov.u32 %r5,  %ctaid.x;       // chunk
    mov.u32 %r17, %ctaid.y;       // dst_m
    mov.u32 %r3,  %tid.x;         // lane 0..31

    shl.b32 %r6, %r5, 7;
    shl.b32 %r7, %r3, 2;
    add.u32 %r8, %r6, %r7;        // col_base
    cvt.u64.u32 %rd6, %r8; shl.b64 %rd6, %rd6, 1; // svh byte offset

    mul.lo.u32 %r1, %r17, %r0; shl.b32 %r1, %r1, 7; add.u32 %r1, %r1, %r8;
    cvt.u64.u32 %rd8, %r1; shl.b64 %rd8, %rd8, 2;
    add.u64 %rd5, %rd1, %rd8;     // &sub_y[dst_m, col_base]
    ld.global.v4.f32 {%y0, %y1, %y2, %y3}, [%rd5];

    mov.u32 %r19, 0;              // e = 0..num_experts-1
L_GSA_ELOOP:
    setp.ge.u32 %p0, %r19, %r18;
    @%p0 bra L_GSA_DONE;

    cvt.u64.u32 %rd11, %r19; shl.b64 %rd11, %rd11, 7;
    add.u64 %rd11, %rd10, %rd11;  // &desc[e]
    ld.global.nc.u32 %r20, [%rd11 + 88]; // run_m
    ld.global.nc.u32 %r15, [%rd11 + 92]; // slots_u32

    mov.u32 %r4, 0;               // ai = 0..run_m-1
L_GSA_SCAN:
    setp.ge.u32 %p2, %r4, %r20;
    @%p2 bra L_GSA_NEXTE;
    shl.b32 %r16, %r4, 2;
    shr.u32 %r21, %r15, %r16;
    and.b32 %r21, %r21, 15;
    setp.eq.u32 %p3, %r21, %r17;
    @%p3 bra L_GSA_HIT;
    add.u32 %r4, %r4, 1;
    bra L_GSA_SCAN;

L_GSA_HIT:
    ld.global.nc.u32 %r22, [%rd11 + 84]; // row_off
    add.u32 %r22, %r22, %r4;             // src_row = row_off + ai
    ld.global.nc.u64 %rd2, [%rd11 + 64]; // w2_svh
    cvt.u64.u32 %rd12, %r4; shl.b64 %rd12, %rd12, 2;
    add.u64 %rd12, %rd11, %rd12;
    ld.global.nc.f32 %rw, [%rd12 + 96];  // desc[e].w[ai]

    mul.lo.u32 %r9, %r22, %r0; shl.b32 %r9, %r9, 7; add.u32 %r9, %r9, %r8;
    cvt.u64.u32 %rd3, %r9; shl.b64 %rd3, %rd3, 2;
    add.u64 %rd4, %rd0, %rd3;
    add.u64 %rd7, %rd2, %rd6;

    ld.global.nc.v4.f32 {%f0, %f1, %f2, %f3}, [%rd4];
    ld.global.nc.v2.u32 {%r10, %r11}, [%rd7];

    add.f32 %f8, %f0, %f1; sub.f32 %f9, %f0, %f1;
    add.f32 %f10, %f2, %f3; sub.f32 %f11, %f2, %f3;
    add.f32 %f0, %f8, %f10; add.f32 %f1, %f9, %f11;
    sub.f32 %f2, %f8, %f10; sub.f32 %f3, %f9, %f11;
    shfl.sync.bfly.b32 %f12, %f0, 1, 0x1f, 0xffffffff; shfl.sync.bfly.b32 %f13, %f1, 1, 0x1f, 0xffffffff;
    shfl.sync.bfly.b32 %f14, %f2, 1, 0x1f, 0xffffffff; shfl.sync.bfly.b32 %f15, %f3, 1, 0x1f, 0xffffffff;
    and.b32 %r14, %r3, 1; setp.ne.u32 %p1, %r14, 0;
    @%p1 neg.f32 %f0, %f0; @%p1 neg.f32 %f1, %f1; @%p1 neg.f32 %f2, %f2; @%p1 neg.f32 %f3, %f3;
    add.f32 %f0, %f0, %f12; add.f32 %f1, %f1, %f13; add.f32 %f2, %f2, %f14; add.f32 %f3, %f3, %f15;
    shfl.sync.bfly.b32 %f12, %f0, 2, 0x1f, 0xffffffff; shfl.sync.bfly.b32 %f13, %f1, 2, 0x1f, 0xffffffff;
    shfl.sync.bfly.b32 %f14, %f2, 2, 0x1f, 0xffffffff; shfl.sync.bfly.b32 %f15, %f3, 2, 0x1f, 0xffffffff;
    and.b32 %r14, %r3, 2; setp.ne.u32 %p1, %r14, 0;
    @%p1 neg.f32 %f0, %f0; @%p1 neg.f32 %f1, %f1; @%p1 neg.f32 %f2, %f2; @%p1 neg.f32 %f3, %f3;
    add.f32 %f0, %f0, %f12; add.f32 %f1, %f1, %f13; add.f32 %f2, %f2, %f14; add.f32 %f3, %f3, %f15;
    shfl.sync.bfly.b32 %f12, %f0, 4, 0x1f, 0xffffffff; shfl.sync.bfly.b32 %f13, %f1, 4, 0x1f, 0xffffffff;
    shfl.sync.bfly.b32 %f14, %f2, 4, 0x1f, 0xffffffff; shfl.sync.bfly.b32 %f15, %f3, 4, 0x1f, 0xffffffff;
    and.b32 %r14, %r3, 4; setp.ne.u32 %p1, %r14, 0;
    @%p1 neg.f32 %f0, %f0; @%p1 neg.f32 %f1, %f1; @%p1 neg.f32 %f2, %f2; @%p1 neg.f32 %f3, %f3;
    add.f32 %f0, %f0, %f12; add.f32 %f1, %f1, %f13; add.f32 %f2, %f2, %f14; add.f32 %f3, %f3, %f15;
    shfl.sync.bfly.b32 %f12, %f0, 8, 0x1f, 0xffffffff; shfl.sync.bfly.b32 %f13, %f1, 8, 0x1f, 0xffffffff;
    shfl.sync.bfly.b32 %f14, %f2, 8, 0x1f, 0xffffffff; shfl.sync.bfly.b32 %f15, %f3, 8, 0x1f, 0xffffffff;
    and.b32 %r14, %r3, 8; setp.ne.u32 %p1, %r14, 0;
    @%p1 neg.f32 %f0, %f0; @%p1 neg.f32 %f1, %f1; @%p1 neg.f32 %f2, %f2; @%p1 neg.f32 %f3, %f3;
    add.f32 %f0, %f0, %f12; add.f32 %f1, %f1, %f13; add.f32 %f2, %f2, %f14; add.f32 %f3, %f3, %f15;
    shfl.sync.bfly.b32 %f12, %f0, 16, 0x1f, 0xffffffff; shfl.sync.bfly.b32 %f13, %f1, 16, 0x1f, 0xffffffff;
    shfl.sync.bfly.b32 %f14, %f2, 16, 0x1f, 0xffffffff; shfl.sync.bfly.b32 %f15, %f3, 16, 0x1f, 0xffffffff;
    and.b32 %r14, %r3, 16; setp.ne.u32 %p1, %r14, 0;
    @%p1 neg.f32 %f0, %f0; @%p1 neg.f32 %f1, %f1; @%p1 neg.f32 %f2, %f2; @%p1 neg.f32 %f3, %f3;
    add.f32 %f0, %f0, %f12; add.f32 %f1, %f1, %f13; add.f32 %f2, %f2, %f14; add.f32 %f3, %f3, %f15;

    cvt.u16.u32 %rs0, %r10; shr.u32 %r12, %r10, 16; cvt.u16.u32 %rs1, %r12;
    cvt.u16.u32 %rs2, %r11; shr.u32 %r13, %r11, 16; cvt.u16.u32 %rs3, %r13;
    mov.b16 %h0, %rs0; cvt.f32.f16 %f4, %h0;
    mov.b16 %h1, %rs1; cvt.f32.f16 %f5, %h1;
    mov.b16 %h2, %rs2; cvt.f32.f16 %f6, %h2;
    mov.b16 %h3, %rs3; cvt.f32.f16 %f7, %h3;

    mul.f32 %f16, %rw, 0f3DB504F3;
    mul.f32 %f4, %f4, %f16; mul.f32 %f5, %f5, %f16;
    mul.f32 %f6, %f6, %f16; mul.f32 %f7, %f7, %f16;

    fma.rn.f32 %y0, %f0, %f4, %y0;
    fma.rn.f32 %y1, %f1, %f5, %y1;
    fma.rn.f32 %y2, %f2, %f6, %y2;
    fma.rn.f32 %y3, %f3, %f7, %y3;

L_GSA_NEXTE:
    add.u32 %r19, %r19, 1;
    bra L_GSA_ELOOP;

L_GSA_DONE:
    st.global.v4.f32 [%rd5], {%y0, %y1, %y2, %y3};
    ret;
}

// ============================================================================
// 49. exl3_mul1_dual_gemm_tc_8nb_grouped_f32:
//     v12.0 Zero-Cache-Line-Waste 8-Contiguous-nb Grouped Dual TC GEMM (w1+w3)!
//     Each CTA processes 8 CONTIGUOUS `nb` tiles (`nb = chunk*8 + warp_id`, 128 outputs):
//       - 2 bpw: 8*64B  =  512 B ( 4 exact 128B cache lines -> 0% waste!)
//       - 3 bpw: 8*96B  =  768 B ( 6 exact 128B cache lines -> 0% waste!)
//       - 4 bpw: 8*128B = 1024 B ( 8 exact 128B cache lines -> 0% waste!)
//       - 5 bpw: 8*160B = 1280 B (10 exact 128B cache lines -> 0% waste!)
//       - 6 bpw: 8*192B = 1536 B (12 exact 128B cache lines -> 0% waste!)
//     ZERO `s_red` (2 KB SMEM total -> max occupancy!), ZERO `bar.sync 0`,
//     8x L1 broadcast of `x_rot`, and double-buffered global prefetch!
//     grid = (n_blocks / 8, 2, num_experts), block = 256.
// ============================================================================
.visible .entry exl3_mul1_dual_gemm_tc_8nb_grouped_f32(
    .param .u64 p_desc,
    .param .u64 p_x0_base,
    .param .u64 p_x1_base,
    .param .u64 p_y0_base,
    .param .u64 p_y1_base,
    .param .u32 p_k_blocks,
    .param .u32 p_n_blocks
)
{
    .shared .align 16 .u32 s_tile[512];
    .reg .pred %p<6>;
    .reg .u32 %r<46>;
    .reg .u32 %pf<4>;
    .reg .b32 %ma<4>;
    .reg .b32 %mb<2>;
    .reg .b32 %hc<2>;
    .reg .b32 %tp<2>;
    .reg .u64 %rd<26>;
    .reg .f32 %f<8>;
    .reg .f32 %d<4>;

    ld.param.u64 %rd24, [p_desc];
    mov.u32 %r44, %ctaid.z;       // expert idx e
    cvt.u64.u32 %rd25, %r44;
    shl.b64 %rd25, %rd25, 7;
    add.u64 %rd25, %rd24, %rd25;  // &desc[e]

    ld.param.u32 %r0, [p_k_blocks];
    ld.param.u32 %r1, [p_n_blocks];
    ld.global.nc.u32 %r45, [%rd25 + 84]; // row_off
    ld.global.nc.u32 %r40, [%rd25 + 88]; // run_m

    mov.u32 %r41, %ctaid.y;       // 0 = w1, 1 = w3
    setp.eq.u32 %p0, %r41, 0;
    ld.global.nc.u64 %rd22, [%rd25 +  0]; ld.global.nc.u64 %rd23, [%rd25 + 24]; selp.u64 %rd0, %rd22, %rd23, %p0;
    ld.global.nc.u32 %r42,  [%rd25 + 72]; ld.global.nc.u32 %r43,  [%rd25 + 76]; selp.u32 %r2,  %r42,  %r43,  %p0;
    ld.param.u64 %rd22, [p_x0_base]; ld.param.u64 %rd23, [p_x1_base]; selp.u64 %rd1, %rd22, %rd23, %p0;
    ld.param.u64 %rd22, [p_y0_base]; ld.param.u64 %rd23, [p_y1_base]; selp.u64 %rd2, %rd22, %rd23, %p0;

    cvt.u64.u32 %rd16, %r0; shl.b64 %rd16, %rd16, 6; // in_stride_bytes  = k_blocks * 64
    cvt.u64.u32 %rd17, %r1; shl.b64 %rd17, %rd17, 6; // out_stride_bytes = n_blocks * 64
    cvt.u64.u32 %rd22, %r45;
    mul.lo.u64 %rd23, %rd22, %rd16; add.u64 %rd1, %rd1, %rd23;
    mul.lo.u64 %rd23, %rd22, %rd17; add.u64 %rd2, %rd2, %rd23;

    mov.u32 %r3, %ctaid.x;        // chunk = 0 .. n_blocks/8 - 1
    mov.u32 %r4, %tid.x;
    shr.u32 %r5, %r4, 5;          // warp_id 0..7
    and.b32 %r6, %r4, 31;         // lane 0..31

    shl.b32 %r14, %r3, 3;
    add.u32 %r14, %r14, %r5;      // nb = chunk * 8 + warp_id
    setp.ge.u32 %p0, %r14, %r1;
    @%p0 bra L_G8D_EX;

    shr.u32 %r7, %r2, 1;
    shr.u32 %r36, %r7, 2;
    shr.u32 %r8, %r2, 4;

    mov.u64 %rd3, s_tile;
    shl.b32 %r10, %r5, 8;
    cvt.u64.u32 %rd4, %r10;
    add.u64 %rd3, %rd3, %rd4;

    shl.b32 %r19, %r6, 3;
    add.u32 %r19, %r19, 257;
    mul.lo.u32 %r20, %r19, %r8;
    sub.u32 %r20, %r20, 16;
    and.b32 %r21, %r20, 31;
    shr.u32 %r22, %r20, 5;
    setp.ge.u32 %p1, %r22, %r7;
    sub.u32 %r23, %r22, %r7;
    selp.u32 %r22, %r23, %r22, %p1;
    add.u32 %r23, %r22, 1;
    setp.ge.u32 %p1, %r23, %r7;
    selp.u32 %r23, 0, %r23, %p1;
    add.u32 %r24, %r23, 1;
    setp.ge.u32 %p1, %r24, %r7;
    selp.u32 %r24, 0, %r24, %p1;

    cvt.u64.u32 %rd10, %r22; shl.b64 %rd10, %rd10, 2; add.u64 %rd10, %rd3, %rd10;
    cvt.u64.u32 %rd11, %r23; shl.b64 %rd11, %rd11, 2; add.u64 %rd11, %rd3, %rd11;
    cvt.u64.u32 %rd12, %r24; shl.b64 %rd12, %rd12, 2; add.u64 %rd12, %rd3, %rd12;

    mov.b32 %hc0, 0x1eee1eee;
    mov.b32 %hc1, 0xc931c931;

    setp.lt.u32 %p1, %r6, %r36;
    cvt.u64.u32 %rd15, %r6;
    shl.b64 %rd15, %rd15, 4;
    add.u64 %rd8, %rd3, %rd15;

    // Trellis pointer at kb=0 for nb = chunk*8 + warp_id (8 contiguous tiles!)
    mul.wide.u32 %rd5, %r14, %r2;
    shl.b64 %rd5, %rd5, 1;
    add.u64 %rd5, %rd0, %rd5;
    add.u64 %rd5, %rd5, %rd15;

    // Trellis step for kb += 1
    mul.wide.u32 %rd19, %r1, %r2;
    shl.b64 %rd19, %rd19, 1;

    shr.u32 %r18, %r6, 2;         // groupID 0..7
    setp.lt.u32 %p5, %r18, %r40;
    and.b32 %r11, %r6, 3;
    shl.b32 %r11, %r11, 1;        // 2*t in {0, 2, 4, 6}
    cvt.u64.u32 %rd9, %r11;
    shl.b64 %rd9, %rd9, 2;
    cvt.u64.u32 %rd13, %r18;
    mul.lo.u64 %rd13, %rd13, %rd16;
    add.u64 %rd9, %rd9, %rd13;
    add.u64 %rd9, %rd1, %rd9;

    mov.f32 %d0, 0.0; mov.f32 %d1, 0.0; mov.f32 %d2, 0.0; mov.f32 %d3, 0.0;

    mov.u32 %r13, 0;
    setp.lt.u32 %p0, %r13, %r0;
    @!%p0 bra L_G8D_DONE;

    @%p1 ld.global.nc.v4.u32 {%pf0, %pf1, %pf2, %pf3}, [%rd5];

L_G8D_LOOP:
    bar.warp.sync 0xffffffff;
    @%p1 st.shared.v4.u32 [%rd8], {%pf0, %pf1, %pf2, %pf3};
    bar.warp.sync 0xffffffff;

    add.u32 %r13, %r13, 1;
    setp.lt.u32 %p0, %r13, %r0;
    @!%p0 bra L_G8D_COMP;
    add.u64 %rd5, %rd5, %rd19;
    @%p1 ld.global.nc.v4.u32 {%pf0, %pf1, %pf2, %pf3}, [%rd5];

L_G8D_COMP:
    mov.b32 %mb0, 0;
    mov.b32 %mb1, 0;
    @%p5 ld.global.nc.v2.f32 {%f0, %f1}, [%rd9];
    @%p5 ld.global.nc.v2.f32 {%f2, %f3}, [%rd9 + 32];

    ld.shared.u32 %r25, [%rd10];
    ld.shared.u32 %r26, [%rd11];
    ld.shared.u32 %r27, [%rd12];
    shf.l.clamp.b32 %r28, %r26, %r25, %r21;
    shf.l.clamp.b32 %r29, %r27, %r26, %r21;

    shr.u32 %r30, %r28, 16; mul.lo.u32 %r31, %r30, 0x83DCD12D; dp4a.u32.u32 %r32, %r31, 0x01010101, 0x6400;
    shf.l.clamp.b32 %r28, %r29, %r28, %r8; shl.b32 %r29, %r29, %r8;
    shr.u32 %r30, %r28, 16; mul.lo.u32 %r31, %r30, 0x83DCD12D; dp4a.u32.u32 %r33, %r31, 0x01010101, 0x6400;
    prmt.b32 %tp0, %r32, %r33, 0x5410;
    fma.rn.f16x2 %ma0, %tp0, %hc0, %hc1;

    shf.l.clamp.b32 %r28, %r29, %r28, %r8; shl.b32 %r29, %r29, %r8;
    shr.u32 %r30, %r28, 16; mul.lo.u32 %r31, %r30, 0x83DCD12D; dp4a.u32.u32 %r32, %r31, 0x01010101, 0x6400;
    shf.l.clamp.b32 %r28, %r29, %r28, %r8; shl.b32 %r29, %r29, %r8;
    shr.u32 %r30, %r28, 16; mul.lo.u32 %r31, %r30, 0x83DCD12D; dp4a.u32.u32 %r33, %r31, 0x01010101, 0x6400;
    prmt.b32 %tp1, %r32, %r33, 0x5410;
    fma.rn.f16x2 %ma2, %tp1, %hc0, %hc1;

    shf.l.clamp.b32 %r28, %r29, %r28, %r8; shl.b32 %r29, %r29, %r8;
    shr.u32 %r30, %r28, 16; mul.lo.u32 %r31, %r30, 0x83DCD12D; dp4a.u32.u32 %r32, %r31, 0x01010101, 0x6400;
    shf.l.clamp.b32 %r28, %r29, %r28, %r8; shl.b32 %r29, %r29, %r8;
    shr.u32 %r30, %r28, 16; mul.lo.u32 %r31, %r30, 0x83DCD12D; dp4a.u32.u32 %r33, %r31, 0x01010101, 0x6400;
    prmt.b32 %tp0, %r32, %r33, 0x5410;
    fma.rn.f16x2 %ma1, %tp0, %hc0, %hc1;

    shf.l.clamp.b32 %r28, %r29, %r28, %r8; shl.b32 %r29, %r29, %r8;
    shr.u32 %r30, %r28, 16; mul.lo.u32 %r31, %r30, 0x83DCD12D; dp4a.u32.u32 %r32, %r31, 0x01010101, 0x6400;
    shf.l.clamp.b32 %r28, %r29, %r28, %r8;
    shr.u32 %r30, %r28, 16; mul.lo.u32 %r31, %r30, 0x83DCD12D; dp4a.u32.u32 %r33, %r31, 0x01010101, 0x6400;
    prmt.b32 %tp1, %r32, %r33, 0x5410;
    fma.rn.f16x2 %ma3, %tp1, %hc0, %hc1;

    @%p5 cvt.rn.f16x2.f32 %mb0, %f1, %f0;
    @%p5 cvt.rn.f16x2.f32 %mb1, %f3, %f2;

    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32
        {%d0, %d1, %d2, %d3},
        {%ma0, %ma1, %ma2, %ma3},
        {%mb0, %mb1},
        {%d0, %d1, %d2, %d3};

    add.u64 %rd9, %rd9, 64;
    @%p0 bra L_G8D_LOOP;

L_G8D_DONE:
    // Direct warp store (ZERO s_red, ZERO bar.sync 0!)
    shl.b32 %r35, %r14, 4;
    add.u32 %r35, %r35, %r18;     // col0 = nb*16 + groupID
    cvt.u64.u32 %rd20, %r35; shl.b64 %rd20, %rd20, 2;
    cvt.u64.u32 %rd21, %r11; mul.lo.u64 %rd21, %rd21, %rd17;
    add.u64 %rd20, %rd20, %rd21;
    add.u64 %rd20, %rd2, %rd20;

    setp.lt.u32 %p1, %r11, %r40;
    @%p1 st.global.f32 [%rd20 +  0], %d0;
    @%p1 st.global.f32 [%rd20 + 32], %d2;

    add.u32 %r38, %r11, 1;
    setp.lt.u32 %p2, %r38, %r40;
    add.u64 %rd20, %rd20, %rd17;
    @%p2 st.global.f32 [%rd20 +  0], %d1;
    @%p2 st.global.f32 [%rd20 + 32], %d3;

L_G8D_EX:
    ret;
}

// ============================================================================
// 50. exl3_mul1_gemm_tc_8nb_grouped_f32:
//     v12.0 Zero-Cache-Line-Waste 8-Contiguous-nb Grouped Down-Proj TC GEMM (w2)!
//     100% BIT-EXACT K-accumulation order with Kernel #38 (`exl3_mul1_w2_had128_scatter_tc`)!
//     ZERO `s_red`, ZERO `bar.sync 0`, 8x L1 broadcast of `x_rot`!
//     grid = (n_blocks / 8, 1, num_experts), block = 256.
// ============================================================================
.visible .entry exl3_mul1_gemm_tc_8nb_grouped_f32(
    .param .u64 p_desc,
    .param .u64 p_x_base,
    .param .u64 p_y_base,
    .param .u32 p_k_blocks,
    .param .u32 p_n_blocks
)
{
    .shared .align 16 .u32 s_tile[512];
    .reg .pred %p<6>;
    .reg .u32 %r<46>;
    .reg .u32 %pf<4>;
    .reg .b32 %ma<4>;
    .reg .b32 %mb<2>;
    .reg .b32 %hc<2>;
    .reg .b32 %tp<2>;
    .reg .u64 %rd<26>;
    .reg .f32 %f<8>;
    .reg .f32 %d<4>;

    ld.param.u64 %rd24, [p_desc];
    mov.u32 %r44, %ctaid.z;       // expert idx e
    cvt.u64.u32 %rd25, %r44;
    shl.b64 %rd25, %rd25, 7;
    add.u64 %rd25, %rd24, %rd25;

    ld.param.u32 %r0, [p_k_blocks];
    ld.param.u32 %r1, [p_n_blocks];
    ld.global.nc.u64 %rd0, [%rd25 + 48]; // w2_tr
    ld.global.nc.u32 %r2,  [%rd25 + 80]; // packed2
    ld.global.nc.u32 %r45, [%rd25 + 84]; // row_off
    ld.global.nc.u32 %r40, [%rd25 + 88]; // run_m

    ld.param.u64 %rd1, [p_x_base];
    ld.param.u64 %rd2, [p_y_base];
    cvt.u64.u32 %rd16, %r0; shl.b64 %rd16, %rd16, 6;
    cvt.u64.u32 %rd17, %r1; shl.b64 %rd17, %rd17, 6;
    cvt.u64.u32 %rd22, %r45;
    mul.lo.u64 %rd23, %rd22, %rd16; add.u64 %rd1, %rd1, %rd23;
    mul.lo.u64 %rd23, %rd22, %rd17; add.u64 %rd2, %rd2, %rd23;

    mov.u32 %r3, %ctaid.x;        // chunk = 0 .. n_blocks/8 - 1
    mov.u32 %r4, %tid.x;
    shr.u32 %r5, %r4, 5;          // warp_id 0..7
    and.b32 %r6, %r4, 31;         // lane 0..31

    shl.b32 %r14, %r3, 3;
    add.u32 %r14, %r14, %r5;      // nb = chunk * 8 + warp_id
    setp.ge.u32 %p0, %r14, %r1;
    @%p0 bra L_G8W_EX;

    shr.u32 %r7, %r2, 1;
    shr.u32 %r36, %r7, 2;
    shr.u32 %r8, %r2, 4;

    mov.u64 %rd3, s_tile;
    shl.b32 %r10, %r5, 8;
    cvt.u64.u32 %rd4, %r10;
    add.u64 %rd3, %rd3, %rd4;

    shl.b32 %r19, %r6, 3;
    add.u32 %r19, %r19, 257;
    mul.lo.u32 %r20, %r19, %r8;
    sub.u32 %r20, %r20, 16;
    and.b32 %r21, %r20, 31;
    shr.u32 %r22, %r20, 5;
    setp.ge.u32 %p1, %r22, %r7;
    sub.u32 %r23, %r22, %r7;
    selp.u32 %r22, %r23, %r22, %p1;
    add.u32 %r23, %r22, 1;
    setp.ge.u32 %p1, %r23, %r7;
    selp.u32 %r23, 0, %r23, %p1;
    add.u32 %r24, %r23, 1;
    setp.ge.u32 %p1, %r24, %r7;
    selp.u32 %r24, 0, %r24, %p1;

    cvt.u64.u32 %rd10, %r22; shl.b64 %rd10, %rd10, 2; add.u64 %rd10, %rd3, %rd10;
    cvt.u64.u32 %rd11, %r23; shl.b64 %rd11, %rd11, 2; add.u64 %rd11, %rd3, %rd11;
    cvt.u64.u32 %rd12, %r24; shl.b64 %rd12, %rd12, 2; add.u64 %rd12, %rd3, %rd12;

    mov.b32 %hc0, 0x1eee1eee;
    mov.b32 %hc1, 0xc931c931;

    setp.lt.u32 %p1, %r6, %r36;
    cvt.u64.u32 %rd15, %r6;
    shl.b64 %rd15, %rd15, 4;
    add.u64 %rd8, %rd3, %rd15;

    mul.wide.u32 %rd5, %r14, %r2;
    shl.b64 %rd5, %rd5, 1;
    add.u64 %rd5, %rd0, %rd5;
    add.u64 %rd5, %rd5, %rd15;

    mul.wide.u32 %rd19, %r1, %r2;
    shl.b64 %rd19, %rd19, 1;

    shr.u32 %r18, %r6, 2;
    setp.lt.u32 %p5, %r18, %r40;
    and.b32 %r11, %r6, 3;
    shl.b32 %r11, %r11, 1;
    cvt.u64.u32 %rd9, %r11;
    shl.b64 %rd9, %rd9, 2;
    cvt.u64.u32 %rd13, %r18;
    mul.lo.u64 %rd13, %rd13, %rd16;
    add.u64 %rd9, %rd9, %rd13;
    add.u64 %rd9, %rd1, %rd9;

    mov.f32 %d0, 0.0; mov.f32 %d1, 0.0; mov.f32 %d2, 0.0; mov.f32 %d3, 0.0;

    mov.u32 %r13, 0;
    setp.lt.u32 %p0, %r13, %r0;
    @!%p0 bra L_G8W_DONE;

    @%p1 ld.global.nc.v4.u32 {%pf0, %pf1, %pf2, %pf3}, [%rd5];

L_G8W_LOOP:
    bar.warp.sync 0xffffffff;
    @%p1 st.shared.v4.u32 [%rd8], {%pf0, %pf1, %pf2, %pf3};
    bar.warp.sync 0xffffffff;

    add.u32 %r13, %r13, 1;
    setp.lt.u32 %p0, %r13, %r0;
    @!%p0 bra L_G8W_COMP;
    add.u64 %rd5, %rd5, %rd19;
    @%p1 ld.global.nc.v4.u32 {%pf0, %pf1, %pf2, %pf3}, [%rd5];

L_G8W_COMP:
    mov.b32 %mb0, 0;
    mov.b32 %mb1, 0;
    @%p5 ld.global.nc.v2.f32 {%f0, %f1}, [%rd9];
    @%p5 ld.global.nc.v2.f32 {%f2, %f3}, [%rd9 + 32];

    ld.shared.u32 %r25, [%rd10];
    ld.shared.u32 %r26, [%rd11];
    ld.shared.u32 %r27, [%rd12];
    shf.l.clamp.b32 %r28, %r26, %r25, %r21;
    shf.l.clamp.b32 %r29, %r27, %r26, %r21;

    shr.u32 %r30, %r28, 16; mul.lo.u32 %r31, %r30, 0x83DCD12D; dp4a.u32.u32 %r32, %r31, 0x01010101, 0x6400;
    shf.l.clamp.b32 %r28, %r29, %r28, %r8; shl.b32 %r29, %r29, %r8;
    shr.u32 %r30, %r28, 16; mul.lo.u32 %r31, %r30, 0x83DCD12D; dp4a.u32.u32 %r33, %r31, 0x01010101, 0x6400;
    prmt.b32 %tp0, %r32, %r33, 0x5410;
    fma.rn.f16x2 %ma0, %tp0, %hc0, %hc1;

    shf.l.clamp.b32 %r28, %r29, %r28, %r8; shl.b32 %r29, %r29, %r8;
    shr.u32 %r30, %r28, 16; mul.lo.u32 %r31, %r30, 0x83DCD12D; dp4a.u32.u32 %r32, %r31, 0x01010101, 0x6400;
    shf.l.clamp.b32 %r28, %r29, %r28, %r8; shl.b32 %r29, %r29, %r8;
    shr.u32 %r30, %r28, 16; mul.lo.u32 %r31, %r30, 0x83DCD12D; dp4a.u32.u32 %r33, %r31, 0x01010101, 0x6400;
    prmt.b32 %tp1, %r32, %r33, 0x5410;
    fma.rn.f16x2 %ma2, %tp1, %hc0, %hc1;

    shf.l.clamp.b32 %r28, %r29, %r28, %r8; shl.b32 %r29, %r29, %r8;
    shr.u32 %r30, %r28, 16; mul.lo.u32 %r31, %r30, 0x83DCD12D; dp4a.u32.u32 %r32, %r31, 0x01010101, 0x6400;
    shf.l.clamp.b32 %r28, %r29, %r28, %r8; shl.b32 %r29, %r29, %r8;
    shr.u32 %r30, %r28, 16; mul.lo.u32 %r31, %r30, 0x83DCD12D; dp4a.u32.u32 %r33, %r31, 0x01010101, 0x6400;
    prmt.b32 %tp0, %r32, %r33, 0x5410;
    fma.rn.f16x2 %ma1, %tp0, %hc0, %hc1;

    shf.l.clamp.b32 %r28, %r29, %r28, %r8; shl.b32 %r29, %r29, %r8;
    shr.u32 %r30, %r28, 16; mul.lo.u32 %r31, %r30, 0x83DCD12D; dp4a.u32.u32 %r32, %r31, 0x01010101, 0x6400;
    shf.l.clamp.b32 %r28, %r29, %r28, %r8;
    shr.u32 %r30, %r28, 16; mul.lo.u32 %r31, %r30, 0x83DCD12D; dp4a.u32.u32 %r33, %r31, 0x01010101, 0x6400;
    prmt.b32 %tp1, %r32, %r33, 0x5410;
    fma.rn.f16x2 %ma3, %tp1, %hc0, %hc1;

    @%p5 cvt.rn.f16x2.f32 %mb0, %f1, %f0;
    @%p5 cvt.rn.f16x2.f32 %mb1, %f3, %f2;

    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32
        {%d0, %d1, %d2, %d3},
        {%ma0, %ma1, %ma2, %ma3},
        {%mb0, %mb1},
        {%d0, %d1, %d2, %d3};

    add.u64 %rd9, %rd9, 64;
    @%p0 bra L_G8W_LOOP;

L_G8W_DONE:
    shl.b32 %r35, %r14, 4;
    add.u32 %r35, %r35, %r18;
    cvt.u64.u32 %rd20, %r35; shl.b64 %rd20, %rd20, 2;
    cvt.u64.u32 %rd21, %r11; mul.lo.u64 %rd21, %rd21, %rd17;
    add.u64 %rd20, %rd20, %rd21;
    add.u64 %rd20, %rd2, %rd20;

    setp.lt.u32 %p1, %r11, %r40;
    @%p1 st.global.f32 [%rd20 +  0], %d0;
    @%p1 st.global.f32 [%rd20 + 32], %d2;

    add.u32 %r38, %r11, 1;
    setp.lt.u32 %p2, %r38, %r40;
    add.u64 %rd20, %rd20, %rd17;
    @%p2 st.global.f32 [%rd20 +  0], %d1;
    @%p2 st.global.f32 [%rd20 + 32], %d3;

L_G8W_EX:
    ret;
}

// ============================================================================
// 51. dsv41_mqa_sparse_attn_batch_v2_f32:
//     v12.0 Cooperative Shared-KV Multi-Head Block-Softmax MQA Attention (hd=512)!
//     - 4 Q-heads per CTA (128 threads = 4 warps) share 1 cooperative `v4.f32` load
//       of 4 KV vectors (`s_k[2048]`, 8 KB SMEM) -> 4x less KV L1/L2 traffic & 16x fewer
//       global load instructions!
//     - Power-of-2 ring bitmask (`and.b32`, 1 cycle!) eliminates 20-cycle `rem.u32`!
//     - 4-key Block Online Softmax rescales `%o0..%o15` ONCE per 4 keys (4x fewer muls)!
//     - Contiguous `v4.f32` layout puts RoPE pairs `(even, odd)` inside the SAME lane
//       (`lane >= 16`) -> ZERO-shuffle inline Inverse RoPE + 4x `st.global.v4.f32`!
//     Requires: `head_dim == 512`, `num_heads % 4 == 0`, `ring_size.is_power_of_two()`.
//     grid = (num_heads / 4, batch_m), block = 128.
// ============================================================================
.visible .entry dsv41_mqa_sparse_attn_batch_v2_f32(
    .param .u64 p_q_all,
    .param .u64 p_w_ring,
    .param .u64 p_comp,
    .param .u64 p_c_idx_base,
    .param .u64 p_sink,
    .param .u64 p_out_all,
    .param .u32 p_base_pos,
    .param .u32 p_sliding_window,
    .param .u32 p_ring_size,
    .param .u32 p_idx_stride_elems,
    .param .u64 p_n_comp_lo,
    .param .u64 p_n_comp_hi,
    .param .u32 p_num_heads,
    .param .u32 p_head_dim,
    .param .u32 p_pos_step,
    .param .u64 p_inv_cos,
    .param .u64 p_inv_sin,
    .param .u64 p_ubo,
    .param .u32 p_ubo_ncomp_off
)
{
    .shared .align 16 .f32 s_k[2048];
    .shared .align 4  .s32 s_idx[4];
    .reg .pred %p<10>;
    .reg .u32 %r<32>;
    .reg .s32 %si<4>;
    .reg .u64 %rd<28>;
    .reg .f32 %q<16>;
    .reg .f32 %o<16>;
    .reg .f32 %k<4>;
    .reg .f32 %t<16>;
    .reg .f32 %s<4>;
    .reg .f32 %w<4>;
    .reg .f32 %mc, %lc, %invd, %mn, %al, %tmp;

    ld.param.u64 %rd0,  [p_q_all];
    ld.param.u64 %rd1,  [p_w_ring];
    ld.param.u64 %rd2,  [p_comp];
    ld.param.u64 %rd3,  [p_c_idx_base];
    ld.param.u64 %rd4,  [p_sink];
    ld.param.u64 %rd5,  [p_out_all];
    ld.param.u32 %r10,  [p_base_pos];
    ld.param.u32 %r11,  [p_sliding_window];
    ld.param.u32 %r2,   [p_ring_size];
    ld.param.u32 %r12,  [p_idx_stride_elems];
    ld.param.u64 %rd14, [p_n_comp_lo];
    ld.param.u64 %rd15, [p_n_comp_hi];
    ld.param.u32 %r13,  [p_num_heads];
    ld.param.u32 %r14,  [p_pos_step];
    ld.param.u64 %rd18, [p_inv_cos];
    ld.param.u64 %rd19, [p_inv_sin];
    ld.param.u64 %rd20, [p_ubo];
    ld.param.u32 %r18,  [p_ubo_ncomp_off];

    setp.ne.u64 %p6, %rd20, 0;
    @%p6 ld.global.nc.u32 %r10, [%rd20];

    sub.u32 %r22, %r2, 1;         // ring_mask = ring_size - 1 (power-of-2!)

    mov.u32 %r23, %tid.x;         // 0..127
    shr.u32 %r24, %r23, 5;        // warp_id 0..3
    and.b32 %r6,  %r23, 31;       // lane 0..31
    mov.u32 %r5,  %ctaid.x;
    shl.b32 %r5,  %r5, 2;
    add.u32 %r5,  %r5, %r24;      // head h = ctaid.x * 4 + warp_id
    mov.u32 %r15, %ctaid.y;       // token m

    // Per-token sliding window [r0 = w_lo, r1 = w_hi)
    setp.eq.u32 %p4, %r14, 0;
    @%p4 bra L_MV2_BIDIR;
    add.u32 %r16, %r10, %r15;
    sub.u32 %r17, %r11, 1;
    setp.gt.u32 %p5, %r16, %r17;
    sub.u32 %r0, %r16, %r17;
    selp.u32 %r0, %r0, 0, %p5;
    add.u32 %r1, %r16, 1;
    bra L_MV2_NCOMP;
L_MV2_BIDIR:
    setp.gt.u32 %p5, %r10, %r11;
    sub.u32 %r0, %r10, %r11;
    selp.u32 %r0, %r0, 0, %p5;
    mov.u32 %r1, %r10;

L_MV2_NCOMP:
    setp.ne.u64 %p6, %rd20, 0;
    setp.ne.u32 %p7, %r18, 0;
    and.pred %p6, %p6, %p7;
    @!%p6 bra L_MV2_NCOMP_IMM;
    shl.b32 %r19, %r15, 2;
    add.u32 %r19, %r19, %r18;
    cvt.u64.u32 %rd21, %r19;
    add.u64 %rd21, %rd20, %rd21;
    ld.global.nc.u32 %r3, [%rd21];
    bra L_MV2_NCOMP_DONE;
L_MV2_NCOMP_IMM:
    setp.lt.u32 %p3, %r15, 4;
    selp.u64 %rd16, %rd14, %rd15, %p3;
    and.b32 %r16, %r15, 3;
    shl.b32 %r16, %r16, 4;
    shr.u64 %rd16, %rd16, %r16;
    cvt.u32.u64 %r3, %rd16;
    and.b32 %r3, %r3, 0xFFFF;
L_MV2_NCOMP_DONE:

    mul.wide.u32 %rd17, %r15, %r12;
    shl.b64 %rd17, %rd17, 2;
    add.u64 %rd3, %rd3, %rd17;

    // Load Q[(m * num_heads + h), lane*4 + {0, 128, 256, 384}] via 4x v4.f32!
    mad.lo.u32 %r16, %r15, %r13, %r5;
    cvt.u64.u32 %rd6, %r16;
    shl.b64 %rd6, %rd6, 11;       // * 512 * 4 = * 2048 B
    cvt.u64.u32 %rd7, %r6;
    shl.b64 %rd7, %rd7, 4;        // lane * 16 B
    add.u64 %rd6, %rd6, %rd7;
    add.u64 %rd7, %rd0, %rd6;     // q_ptr
    add.u64 %rd8, %rd5, %rd6;     // out_ptr

    ld.global.nc.v4.f32 {%q0,  %q1,  %q2,  %q3},  [%rd7 +    0];
    ld.global.nc.v4.f32 {%q4,  %q5,  %q6,  %q7},  [%rd7 +  512];
    ld.global.nc.v4.f32 {%q8,  %q9,  %q10, %q11}, [%rd7 + 1024];
    ld.global.nc.v4.f32 {%q12, %q13, %q14, %q15}, [%rd7 + 1536];

    cvt.u64.u32 %rd9, %r5; shl.b64 %rd9, %rd9, 2; add.u64 %rd9, %rd4, %rd9;
    ld.global.nc.f32 %mc, [%rd9]; // m_cur = sink[h]
    mov.f32 %lc, 1.0;
    mov.f32 %invd, 0f3D3504F3;    // 1.0 / sqrt(512.0) = 0.0441941738

    mov.f32 %o0,  0.0; mov.f32 %o1,  0.0; mov.f32 %o2,  0.0; mov.f32 %o3,  0.0;
    mov.f32 %o4,  0.0; mov.f32 %o5,  0.0; mov.f32 %o6,  0.0; mov.f32 %o7,  0.0;
    mov.f32 %o8,  0.0; mov.f32 %o9,  0.0; mov.f32 %o10, 0.0; mov.f32 %o11, 0.0;
    mov.f32 %o12, 0.0; mov.f32 %o13, 0.0; mov.f32 %o14, 0.0; mov.f32 %o15, 0.0;

    // Precompute SMEM cooperative-store pointer (`s_k + tid*16`) & warp-read pointer (`s_k + lane*16`)
    mov.u64 %rd24, s_k;
    cvt.u64.u32 %rd25, %r23; shl.b64 %rd25, %rd25, 4; // tid * 16 B (0..2032)
    add.u64 %rd26, %rd24, %rd25;                      // s_wr_base
    cvt.u64.u32 %rd27, %r6;  shl.b64 %rd27, %rd27, 4; // lane * 16 B (0..496)
    add.u64 %rd27, %rd24, %rd27;                      // s_rd_base

    // ==================== PHASE A: Sliding Window [w_lo .. w_hi), TILE_K = 4 ====================
    mov.u32 %r7, %r0;
L_MV2_WIN:
    setp.ge.u32 %p0, %r7, %r1;
    @%p0 bra L_MV2_COMP_INIT;

    sub.u32 %r25, %r1, %r7;       // rem = w_hi - k_cur (>= 1)
    setp.gt.u32 %p1, %r25, 1;
    setp.gt.u32 %p2, %r25, 2;
    setp.gt.u32 %p3, %r25, 3;

    // Issue up to 4 back-to-back coalesced v4.f32 global loads across 128 threads!
    and.b32 %r8, %r7, %r22;
    cvt.u64.u32 %rd10, %r8; shl.b64 %rd10, %rd10, 11; add.u64 %rd10, %rd10, %rd25; add.u64 %rd10, %rd1, %rd10;
    ld.global.nc.v4.f32 {%t0, %t1, %t2, %t3}, [%rd10];

    add.u32 %r26, %r7, 1; and.b32 %r8, %r26, %r22;
    cvt.u64.u32 %rd10, %r8; shl.b64 %rd10, %rd10, 11; add.u64 %rd10, %rd10, %rd25; add.u64 %rd10, %rd1, %rd10;
    @%p1 ld.global.nc.v4.f32 {%t4, %t5, %t6, %t7}, [%rd10];

    add.u32 %r26, %r7, 2; and.b32 %r8, %r26, %r22;
    cvt.u64.u32 %rd10, %r8; shl.b64 %rd10, %rd10, 11; add.u64 %rd10, %rd10, %rd25; add.u64 %rd10, %rd1, %rd10;
    @%p2 ld.global.nc.v4.f32 {%t8, %t9, %t10, %t11}, [%rd10];

    add.u32 %r26, %r7, 3; and.b32 %r8, %r26, %r22;
    cvt.u64.u32 %rd10, %r8; shl.b64 %rd10, %rd10, 11; add.u64 %rd10, %rd10, %rd25; add.u64 %rd10, %rd1, %rd10;
    @%p3 ld.global.nc.v4.f32 {%t12, %t13, %t14, %t15}, [%rd10];

    st.shared.v4.f32 [%rd26 +    0], {%t0, %t1, %t2, %t3};
    @%p1 st.shared.v4.f32 [%rd26 + 2048], {%t4, %t5, %t6, %t7};
    @%p2 st.shared.v4.f32 [%rd26 + 4096], {%t8, %t9, %t10, %t11};
    @%p3 st.shared.v4.f32 [%rd26 + 6144], {%t12, %t13, %t14, %t15};
    bar.sync 0;

    // Dot 0
    ld.shared.v4.f32 {%k0, %k1, %k2, %k3}, [%rd27 +    0];
    mul.f32 %t0, %q0, %k0; mul.f32 %t1, %q1, %k1; mul.f32 %t2, %q2, %k2; mul.f32 %t3, %q3, %k3;
    ld.shared.v4.f32 {%k0, %k1, %k2, %k3}, [%rd27 +  512];
    fma.rn.f32 %t0, %q4, %k0, %t0; fma.rn.f32 %t1, %q5, %k1, %t1; fma.rn.f32 %t2, %q6, %k2, %t2; fma.rn.f32 %t3, %q7, %k3, %t3;
    ld.shared.v4.f32 {%k0, %k1, %k2, %k3}, [%rd27 + 1024];
    fma.rn.f32 %t0, %q8, %k0, %t0; fma.rn.f32 %t1, %q9, %k1, %t1; fma.rn.f32 %t2, %q10, %k2, %t2; fma.rn.f32 %t3, %q11, %k3, %t3;
    ld.shared.v4.f32 {%k0, %k1, %k2, %k3}, [%rd27 + 1536];
    fma.rn.f32 %t0, %q12, %k0, %t0; fma.rn.f32 %t1, %q13, %k1, %t1; fma.rn.f32 %t2, %q14, %k2, %t2; fma.rn.f32 %t3, %q15, %k3, %t3;
    add.f32 %t0, %t0, %t1; add.f32 %t2, %t2, %t3; add.f32 %s0, %t0, %t2;
    shfl.sync.bfly.b32 %tmp, %s0, 16, 0x1f, 0xffffffff; add.f32 %s0, %s0, %tmp;
    shfl.sync.bfly.b32 %tmp, %s0,  8, 0x1f, 0xffffffff; add.f32 %s0, %s0, %tmp;
    shfl.sync.bfly.b32 %tmp, %s0,  4, 0x1f, 0xffffffff; add.f32 %s0, %s0, %tmp;
    shfl.sync.bfly.b32 %tmp, %s0,  2, 0x1f, 0xffffffff; add.f32 %s0, %s0, %tmp;
    shfl.sync.bfly.b32 %tmp, %s0,  1, 0x1f, 0xffffffff; add.f32 %s0, %s0, %tmp;
    mul.f32 %s0, %s0, %invd;
    max.f32 %mn, %mc, %s0;

    // Dot 1
    @!%p1 bra L_MV2_W_S1_SKIP;
    ld.shared.v4.f32 {%k0, %k1, %k2, %k3}, [%rd27 + 2048];
    mul.f32 %t0, %q0, %k0; mul.f32 %t1, %q1, %k1; mul.f32 %t2, %q2, %k2; mul.f32 %t3, %q3, %k3;
    ld.shared.v4.f32 {%k0, %k1, %k2, %k3}, [%rd27 + 2560];
    fma.rn.f32 %t0, %q4, %k0, %t0; fma.rn.f32 %t1, %q5, %k1, %t1; fma.rn.f32 %t2, %q6, %k2, %t2; fma.rn.f32 %t3, %q7, %k3, %t3;
    ld.shared.v4.f32 {%k0, %k1, %k2, %k3}, [%rd27 + 3072];
    fma.rn.f32 %t0, %q8, %k0, %t0; fma.rn.f32 %t1, %q9, %k1, %t1; fma.rn.f32 %t2, %q10, %k2, %t2; fma.rn.f32 %t3, %q11, %k3, %t3;
    ld.shared.v4.f32 {%k0, %k1, %k2, %k3}, [%rd27 + 3584];
    fma.rn.f32 %t0, %q12, %k0, %t0; fma.rn.f32 %t1, %q13, %k1, %t1; fma.rn.f32 %t2, %q14, %k2, %t2; fma.rn.f32 %t3, %q15, %k3, %t3;
    add.f32 %t0, %t0, %t1; add.f32 %t2, %t2, %t3; add.f32 %s1, %t0, %t2;
    shfl.sync.bfly.b32 %tmp, %s1, 16, 0x1f, 0xffffffff; add.f32 %s1, %s1, %tmp;
    shfl.sync.bfly.b32 %tmp, %s1,  8, 0x1f, 0xffffffff; add.f32 %s1, %s1, %tmp;
    shfl.sync.bfly.b32 %tmp, %s1,  4, 0x1f, 0xffffffff; add.f32 %s1, %s1, %tmp;
    shfl.sync.bfly.b32 %tmp, %s1,  2, 0x1f, 0xffffffff; add.f32 %s1, %s1, %tmp;
    shfl.sync.bfly.b32 %tmp, %s1,  1, 0x1f, 0xffffffff; add.f32 %s1, %s1, %tmp;
    mul.f32 %s1, %s1, %invd;
    max.f32 %mn, %mn, %s1;
L_MV2_W_S1_SKIP:

    // Dot 2
    @!%p2 bra L_MV2_W_S2_SKIP;
    ld.shared.v4.f32 {%k0, %k1, %k2, %k3}, [%rd27 + 4096];
    mul.f32 %t0, %q0, %k0; mul.f32 %t1, %q1, %k1; mul.f32 %t2, %q2, %k2; mul.f32 %t3, %q3, %k3;
    ld.shared.v4.f32 {%k0, %k1, %k2, %k3}, [%rd27 + 4608];
    fma.rn.f32 %t0, %q4, %k0, %t0; fma.rn.f32 %t1, %q5, %k1, %t1; fma.rn.f32 %t2, %q6, %k2, %t2; fma.rn.f32 %t3, %q7, %k3, %t3;
    ld.shared.v4.f32 {%k0, %k1, %k2, %k3}, [%rd27 + 5120];
    fma.rn.f32 %t0, %q8, %k0, %t0; fma.rn.f32 %t1, %q9, %k1, %t1; fma.rn.f32 %t2, %q10, %k2, %t2; fma.rn.f32 %t3, %q11, %k3, %t3;
    ld.shared.v4.f32 {%k0, %k1, %k2, %k3}, [%rd27 + 5632];
    fma.rn.f32 %t0, %q12, %k0, %t0; fma.rn.f32 %t1, %q13, %k1, %t1; fma.rn.f32 %t2, %q14, %k2, %t2; fma.rn.f32 %t3, %q15, %k3, %t3;
    add.f32 %t0, %t0, %t1; add.f32 %t2, %t2, %t3; add.f32 %s2, %t0, %t2;
    shfl.sync.bfly.b32 %tmp, %s2, 16, 0x1f, 0xffffffff; add.f32 %s2, %s2, %tmp;
    shfl.sync.bfly.b32 %tmp, %s2,  8, 0x1f, 0xffffffff; add.f32 %s2, %s2, %tmp;
    shfl.sync.bfly.b32 %tmp, %s2,  4, 0x1f, 0xffffffff; add.f32 %s2, %s2, %tmp;
    shfl.sync.bfly.b32 %tmp, %s2,  2, 0x1f, 0xffffffff; add.f32 %s2, %s2, %tmp;
    shfl.sync.bfly.b32 %tmp, %s2,  1, 0x1f, 0xffffffff; add.f32 %s2, %s2, %tmp;
    mul.f32 %s2, %s2, %invd;
    max.f32 %mn, %mn, %s2;
L_MV2_W_S2_SKIP:

    // Dot 3
    @!%p3 bra L_MV2_W_S3_SKIP;
    ld.shared.v4.f32 {%k0, %k1, %k2, %k3}, [%rd27 + 6144];
    mul.f32 %t0, %q0, %k0; mul.f32 %t1, %q1, %k1; mul.f32 %t2, %q2, %k2; mul.f32 %t3, %q3, %k3;
    ld.shared.v4.f32 {%k0, %k1, %k2, %k3}, [%rd27 + 6656];
    fma.rn.f32 %t0, %q4, %k0, %t0; fma.rn.f32 %t1, %q5, %k1, %t1; fma.rn.f32 %t2, %q6, %k2, %t2; fma.rn.f32 %t3, %q7, %k3, %t3;
    ld.shared.v4.f32 {%k0, %k1, %k2, %k3}, [%rd27 + 7168];
    fma.rn.f32 %t0, %q8, %k0, %t0; fma.rn.f32 %t1, %q9, %k1, %t1; fma.rn.f32 %t2, %q10, %k2, %t2; fma.rn.f32 %t3, %q11, %k3, %t3;
    ld.shared.v4.f32 {%k0, %k1, %k2, %k3}, [%rd27 + 7680];
    fma.rn.f32 %t0, %q12, %k0, %t0; fma.rn.f32 %t1, %q13, %k1, %t1; fma.rn.f32 %t2, %q14, %k2, %t2; fma.rn.f32 %t3, %q15, %k3, %t3;
    add.f32 %t0, %t0, %t1; add.f32 %t2, %t2, %t3; add.f32 %s3, %t0, %t2;
    shfl.sync.bfly.b32 %tmp, %s3, 16, 0x1f, 0xffffffff; add.f32 %s3, %s3, %tmp;
    shfl.sync.bfly.b32 %tmp, %s3,  8, 0x1f, 0xffffffff; add.f32 %s3, %s3, %tmp;
    shfl.sync.bfly.b32 %tmp, %s3,  4, 0x1f, 0xffffffff; add.f32 %s3, %s3, %tmp;
    shfl.sync.bfly.b32 %tmp, %s3,  2, 0x1f, 0xffffffff; add.f32 %s3, %s3, %tmp;
    shfl.sync.bfly.b32 %tmp, %s3,  1, 0x1f, 0xffffffff; add.f32 %s3, %s3, %tmp;
    mul.f32 %s3, %s3, %invd;
    max.f32 %mn, %mn, %s3;
L_MV2_W_S3_SKIP:

    // Block Online Softmax (ONCE per 4 keys!)
    sub.f32 %al, %mc, %mn; mul.f32 %al, %al, 0f3FB8AA3B; ex2.approx.f32 %al, %al;
    sub.f32 %w0, %s0, %mn; mul.f32 %w0, %w0, 0f3FB8AA3B; ex2.approx.f32 %w0, %w0;
    mov.f32 %w1, 0.0; mov.f32 %w2, 0.0; mov.f32 %w3, 0.0;
    @%p1 sub.f32 %w1, %s1, %mn; @%p1 mul.f32 %w1, %w1, 0f3FB8AA3B; @%p1 ex2.approx.f32 %w1, %w1;
    @%p2 sub.f32 %w2, %s2, %mn; @%p2 mul.f32 %w2, %w2, 0f3FB8AA3B; @%p2 ex2.approx.f32 %w2, %w2;
    @%p3 sub.f32 %w3, %s3, %mn; @%p3 mul.f32 %w3, %w3, 0f3FB8AA3B; @%p3 ex2.approx.f32 %w3, %w3;

    add.f32 %tmp, %w0, %w1; add.f32 %tmp, %tmp, %w2; add.f32 %tmp, %tmp, %w3;
    fma.rn.f32 %lc, %lc, %al, %tmp;
    mov.f32 %mc, %mn;

    // Rescale %o0..%o15 ONCE + accumulate 4 keys from SMEM!
    mul.f32 %o0,  %o0,  %al; mul.f32 %o1,  %o1,  %al; mul.f32 %o2,  %o2,  %al; mul.f32 %o3,  %o3,  %al;
    mul.f32 %o4,  %o4,  %al; mul.f32 %o5,  %o5,  %al; mul.f32 %o6,  %o6,  %al; mul.f32 %o7,  %o7,  %al;
    mul.f32 %o8,  %o8,  %al; mul.f32 %o9,  %o9,  %al; mul.f32 %o10, %o10, %al; mul.f32 %o11, %o11, %al;
    mul.f32 %o12, %o12, %al; mul.f32 %o13, %o13, %al; mul.f32 %o14, %o14, %al; mul.f32 %o15, %o15, %al;

    ld.shared.v4.f32 {%k0, %k1, %k2, %k3}, [%rd27 +    0];
    fma.rn.f32 %o0,  %w0, %k0, %o0;  fma.rn.f32 %o1,  %w0, %k1, %o1;  fma.rn.f32 %o2,  %w0, %k2, %o2;  fma.rn.f32 %o3,  %w0, %k3, %o3;
    ld.shared.v4.f32 {%k0, %k1, %k2, %k3}, [%rd27 +  512];
    fma.rn.f32 %o4,  %w0, %k0, %o4;  fma.rn.f32 %o5,  %w0, %k1, %o5;  fma.rn.f32 %o6,  %w0, %k2, %o6;  fma.rn.f32 %o7,  %w0, %k3, %o7;
    ld.shared.v4.f32 {%k0, %k1, %k2, %k3}, [%rd27 + 1024];
    fma.rn.f32 %o8,  %w0, %k0, %o8;  fma.rn.f32 %o9,  %w0, %k1, %o9;  fma.rn.f32 %o10, %w0, %k2, %o10; fma.rn.f32 %o11, %w0, %k3, %o11;
    ld.shared.v4.f32 {%k0, %k1, %k2, %k3}, [%rd27 + 1536];
    fma.rn.f32 %o12, %w0, %k0, %o12; fma.rn.f32 %o13, %w0, %k1, %o13; fma.rn.f32 %o14, %w0, %k2, %o14; fma.rn.f32 %o15, %w0, %k3, %o15;

    @!%p1 bra L_MV2_W_NEXT;
    ld.shared.v4.f32 {%k0, %k1, %k2, %k3}, [%rd27 + 2048];
    fma.rn.f32 %o0,  %w1, %k0, %o0;  fma.rn.f32 %o1,  %w1, %k1, %o1;  fma.rn.f32 %o2,  %w1, %k2, %o2;  fma.rn.f32 %o3,  %w1, %k3, %o3;
    ld.shared.v4.f32 {%k0, %k1, %k2, %k3}, [%rd27 + 2560];
    fma.rn.f32 %o4,  %w1, %k0, %o4;  fma.rn.f32 %o5,  %w1, %k1, %o5;  fma.rn.f32 %o6,  %w1, %k2, %o6;  fma.rn.f32 %o7,  %w1, %k3, %o7;
    ld.shared.v4.f32 {%k0, %k1, %k2, %k3}, [%rd27 + 3072];
    fma.rn.f32 %o8,  %w1, %k0, %o8;  fma.rn.f32 %o9,  %w1, %k1, %o9;  fma.rn.f32 %o10, %w1, %k2, %o10; fma.rn.f32 %o11, %w1, %k3, %o11;
    ld.shared.v4.f32 {%k0, %k1, %k2, %k3}, [%rd27 + 3584];
    fma.rn.f32 %o12, %w1, %k0, %o12; fma.rn.f32 %o13, %w1, %k1, %o13; fma.rn.f32 %o14, %w1, %k2, %o14; fma.rn.f32 %o15, %w1, %k3, %o15;

    @!%p2 bra L_MV2_W_NEXT;
    ld.shared.v4.f32 {%k0, %k1, %k2, %k3}, [%rd27 + 4096];
    fma.rn.f32 %o0,  %w2, %k0, %o0;  fma.rn.f32 %o1,  %w2, %k1, %o1;  fma.rn.f32 %o2,  %w2, %k2, %o2;  fma.rn.f32 %o3,  %w2, %k3, %o3;
    ld.shared.v4.f32 {%k0, %k1, %k2, %k3}, [%rd27 + 4608];
    fma.rn.f32 %o4,  %w2, %k0, %o4;  fma.rn.f32 %o5,  %w2, %k1, %o5;  fma.rn.f32 %o6,  %w2, %k2, %o6;  fma.rn.f32 %o7,  %w2, %k3, %o7;
    ld.shared.v4.f32 {%k0, %k1, %k2, %k3}, [%rd27 + 5120];
    fma.rn.f32 %o8,  %w2, %k0, %o8;  fma.rn.f32 %o9,  %w2, %k1, %o9;  fma.rn.f32 %o10, %w2, %k2, %o10; fma.rn.f32 %o11, %w2, %k3, %o11;
    ld.shared.v4.f32 {%k0, %k1, %k2, %k3}, [%rd27 + 5632];
    fma.rn.f32 %o12, %w2, %k0, %o12; fma.rn.f32 %o13, %w2, %k1, %o13; fma.rn.f32 %o14, %w2, %k2, %o14; fma.rn.f32 %o15, %w2, %k3, %o15;

    @!%p3 bra L_MV2_W_NEXT;
    ld.shared.v4.f32 {%k0, %k1, %k2, %k3}, [%rd27 + 6144];
    fma.rn.f32 %o0,  %w3, %k0, %o0;  fma.rn.f32 %o1,  %w3, %k1, %o1;  fma.rn.f32 %o2,  %w3, %k2, %o2;  fma.rn.f32 %o3,  %w3, %k3, %o3;
    ld.shared.v4.f32 {%k0, %k1, %k2, %k3}, [%rd27 + 6656];
    fma.rn.f32 %o4,  %w3, %k0, %o4;  fma.rn.f32 %o5,  %w3, %k1, %o5;  fma.rn.f32 %o6,  %w3, %k2, %o6;  fma.rn.f32 %o7,  %w3, %k3, %o7;
    ld.shared.v4.f32 {%k0, %k1, %k2, %k3}, [%rd27 + 7168];
    fma.rn.f32 %o8,  %w3, %k0, %o8;  fma.rn.f32 %o9,  %w3, %k1, %o9;  fma.rn.f32 %o10, %w3, %k2, %o10; fma.rn.f32 %o11, %w3, %k3, %o11;
    ld.shared.v4.f32 {%k0, %k1, %k2, %k3}, [%rd27 + 7680];
    fma.rn.f32 %o12, %w3, %k0, %o12; fma.rn.f32 %o13, %w3, %k1, %o13; fma.rn.f32 %o14, %w3, %k2, %o14; fma.rn.f32 %o15, %w3, %k3, %o15;

L_MV2_W_NEXT:
    bar.sync 0;
    add.u32 %r7, %r7, 4;
    bra L_MV2_WIN;

    // ==================== PHASE B: Selected CSA2 Compressed Keys, TILE_K = 4 ====================
L_MV2_COMP_INIT:
    mov.u32 %r7, 0;
L_MV2_COMP:
    setp.ge.u32 %p0, %r7, %r3;
    @%p0 bra L_MV2_STORE;

    // Threads 0..3 load 4 indices into s_idx[0..3]
    setp.lt.u32 %p8, %r23, 4;
    @!%p8 bra L_MV2_CIDX_SYNC;
    add.u32 %r26, %r7, %r23;
    setp.lt.u32 %p9, %r26, %r3;
    mov.s32 %si0, -1;
    cvt.u64.u32 %rd12, %r26; shl.b64 %rd12, %rd12, 2; add.u64 %rd12, %rd3, %rd12;
    @%p9 ld.global.nc.s32 %si0, [%rd12];
    mov.u64 %rd13, s_idx;
    cvt.u64.u32 %rd12, %r23; shl.b64 %rd12, %rd12, 2; add.u64 %rd13, %rd13, %rd12;
    st.shared.s32 [%rd13], %si0;
L_MV2_CIDX_SYNC:
    bar.sync 0;

    mov.u64 %rd13, s_idx;
    ld.shared.s32 %si0, [%rd13 +  0];
    ld.shared.s32 %si1, [%rd13 +  4];
    ld.shared.s32 %si2, [%rd13 +  8];
    ld.shared.s32 %si3, [%rd13 + 12];
    setp.ge.s32 %p0, %si0, 0;
    setp.ge.s32 %p1, %si1, 0;
    setp.ge.s32 %p2, %si2, 0;
    setp.ge.s32 %p3, %si3, 0;
    or.pred %p8, %p0, %p1;
    or.pred %p9, %p2, %p3;
    or.pred %p8, %p8, %p9;
    @!%p8 bra L_MV2_C_NEXT;

    cvt.u64.s32 %rd10, %si0; shl.b64 %rd10, %rd10, 11; add.u64 %rd10, %rd10, %rd25; add.u64 %rd10, %rd2, %rd10;
    @%p0 ld.global.nc.v4.f32 {%t0, %t1, %t2, %t3}, [%rd10];

    cvt.u64.s32 %rd10, %si1; shl.b64 %rd10, %rd10, 11; add.u64 %rd10, %rd10, %rd25; add.u64 %rd10, %rd2, %rd10;
    @%p1 ld.global.nc.v4.f32 {%t4, %t5, %t6, %t7}, [%rd10];

    cvt.u64.s32 %rd10, %si2; shl.b64 %rd10, %rd10, 11; add.u64 %rd10, %rd10, %rd25; add.u64 %rd10, %rd2, %rd10;
    @%p2 ld.global.nc.v4.f32 {%t8, %t9, %t10, %t11}, [%rd10];

    cvt.u64.s32 %rd10, %si3; shl.b64 %rd10, %rd10, 11; add.u64 %rd10, %rd10, %rd25; add.u64 %rd10, %rd2, %rd10;
    @%p3 ld.global.nc.v4.f32 {%t12, %t13, %t14, %t15}, [%rd10];

    @%p0 st.shared.v4.f32 [%rd26 +    0], {%t0, %t1, %t2, %t3};
    @%p1 st.shared.v4.f32 [%rd26 + 2048], {%t4, %t5, %t6, %t7};
    @%p2 st.shared.v4.f32 [%rd26 + 4096], {%t8, %t9, %t10, %t11};
    @%p3 st.shared.v4.f32 [%rd26 + 6144], {%t12, %t13, %t14, %t15};
    bar.sync 0;

    mov.f32 %mn, %mc;

    @!%p0 bra L_MV2_C_S0_SKIP;
    ld.shared.v4.f32 {%k0, %k1, %k2, %k3}, [%rd27 +    0];
    mul.f32 %t0, %q0, %k0; mul.f32 %t1, %q1, %k1; mul.f32 %t2, %q2, %k2; mul.f32 %t3, %q3, %k3;
    ld.shared.v4.f32 {%k0, %k1, %k2, %k3}, [%rd27 +  512];
    fma.rn.f32 %t0, %q4, %k0, %t0; fma.rn.f32 %t1, %q5, %k1, %t1; fma.rn.f32 %t2, %q6, %k2, %t2; fma.rn.f32 %t3, %q7, %k3, %t3;
    ld.shared.v4.f32 {%k0, %k1, %k2, %k3}, [%rd27 + 1024];
    fma.rn.f32 %t0, %q8, %k0, %t0; fma.rn.f32 %t1, %q9, %k1, %t1; fma.rn.f32 %t2, %q10, %k2, %t2; fma.rn.f32 %t3, %q11, %k3, %t3;
    ld.shared.v4.f32 {%k0, %k1, %k2, %k3}, [%rd27 + 1536];
    fma.rn.f32 %t0, %q12, %k0, %t0; fma.rn.f32 %t1, %q13, %k1, %t1; fma.rn.f32 %t2, %q14, %k2, %t2; fma.rn.f32 %t3, %q15, %k3, %t3;
    add.f32 %t0, %t0, %t1; add.f32 %t2, %t2, %t3; add.f32 %s0, %t0, %t2;
    shfl.sync.bfly.b32 %tmp, %s0, 16, 0x1f, 0xffffffff; add.f32 %s0, %s0, %tmp;
    shfl.sync.bfly.b32 %tmp, %s0,  8, 0x1f, 0xffffffff; add.f32 %s0, %s0, %tmp;
    shfl.sync.bfly.b32 %tmp, %s0,  4, 0x1f, 0xffffffff; add.f32 %s0, %s0, %tmp;
    shfl.sync.bfly.b32 %tmp, %s0,  2, 0x1f, 0xffffffff; add.f32 %s0, %s0, %tmp;
    shfl.sync.bfly.b32 %tmp, %s0,  1, 0x1f, 0xffffffff; add.f32 %s0, %s0, %tmp;
    mul.f32 %s0, %s0, %invd;
    max.f32 %mn, %mn, %s0;
L_MV2_C_S0_SKIP:

    @!%p1 bra L_MV2_C_S1_SKIP;
    ld.shared.v4.f32 {%k0, %k1, %k2, %k3}, [%rd27 + 2048];
    mul.f32 %t0, %q0, %k0; mul.f32 %t1, %q1, %k1; mul.f32 %t2, %q2, %k2; mul.f32 %t3, %q3, %k3;
    ld.shared.v4.f32 {%k0, %k1, %k2, %k3}, [%rd27 + 2560];
    fma.rn.f32 %t0, %q4, %k0, %t0; fma.rn.f32 %t1, %q5, %k1, %t1; fma.rn.f32 %t2, %q6, %k2, %t2; fma.rn.f32 %t3, %q7, %k3, %t3;
    ld.shared.v4.f32 {%k0, %k1, %k2, %k3}, [%rd27 + 3072];
    fma.rn.f32 %t0, %q8, %k0, %t0; fma.rn.f32 %t1, %q9, %k1, %t1; fma.rn.f32 %t2, %q10, %k2, %t2; fma.rn.f32 %t3, %q11, %k3, %t3;
    ld.shared.v4.f32 {%k0, %k1, %k2, %k3}, [%rd27 + 3584];
    fma.rn.f32 %t0, %q12, %k0, %t0; fma.rn.f32 %t1, %q13, %k1, %t1; fma.rn.f32 %t2, %q14, %k2, %t2; fma.rn.f32 %t3, %q15, %k3, %t3;
    add.f32 %t0, %t0, %t1; add.f32 %t2, %t2, %t3; add.f32 %s1, %t0, %t2;
    shfl.sync.bfly.b32 %tmp, %s1, 16, 0x1f, 0xffffffff; add.f32 %s1, %s1, %tmp;
    shfl.sync.bfly.b32 %tmp, %s1,  8, 0x1f, 0xffffffff; add.f32 %s1, %s1, %tmp;
    shfl.sync.bfly.b32 %tmp, %s1,  4, 0x1f, 0xffffffff; add.f32 %s1, %s1, %tmp;
    shfl.sync.bfly.b32 %tmp, %s1,  2, 0x1f, 0xffffffff; add.f32 %s1, %s1, %tmp;
    shfl.sync.bfly.b32 %tmp, %s1,  1, 0x1f, 0xffffffff; add.f32 %s1, %s1, %tmp;
    mul.f32 %s1, %s1, %invd;
    max.f32 %mn, %mn, %s1;
L_MV2_C_S1_SKIP:

    @!%p2 bra L_MV2_C_S2_SKIP;
    ld.shared.v4.f32 {%k0, %k1, %k2, %k3}, [%rd27 + 4096];
    mul.f32 %t0, %q0, %k0; mul.f32 %t1, %q1, %k1; mul.f32 %t2, %q2, %k2; mul.f32 %t3, %q3, %k3;
    ld.shared.v4.f32 {%k0, %k1, %k2, %k3}, [%rd27 + 4608];
    fma.rn.f32 %t0, %q4, %k0, %t0; fma.rn.f32 %t1, %q5, %k1, %t1; fma.rn.f32 %t2, %q6, %k2, %t2; fma.rn.f32 %t3, %q7, %k3, %t3;
    ld.shared.v4.f32 {%k0, %k1, %k2, %k3}, [%rd27 + 5120];
    fma.rn.f32 %t0, %q8, %k0, %t0; fma.rn.f32 %t1, %q9, %k1, %t1; fma.rn.f32 %t2, %q10, %k2, %t2; fma.rn.f32 %t3, %q11, %k3, %t3;
    ld.shared.v4.f32 {%k0, %k1, %k2, %k3}, [%rd27 + 5632];
    fma.rn.f32 %t0, %q12, %k0, %t0; fma.rn.f32 %t1, %q13, %k1, %t1; fma.rn.f32 %t2, %q14, %k2, %t2; fma.rn.f32 %t3, %q15, %k3, %t3;
    add.f32 %t0, %t0, %t1; add.f32 %t2, %t2, %t3; add.f32 %s2, %t0, %t2;
    shfl.sync.bfly.b32 %tmp, %s2, 16, 0x1f, 0xffffffff; add.f32 %s2, %s2, %tmp;
    shfl.sync.bfly.b32 %tmp, %s2,  8, 0x1f, 0xffffffff; add.f32 %s2, %s2, %tmp;
    shfl.sync.bfly.b32 %tmp, %s2,  4, 0x1f, 0xffffffff; add.f32 %s2, %s2, %tmp;
    shfl.sync.bfly.b32 %tmp, %s2,  2, 0x1f, 0xffffffff; add.f32 %s2, %s2, %tmp;
    shfl.sync.bfly.b32 %tmp, %s2,  1, 0x1f, 0xffffffff; add.f32 %s2, %s2, %tmp;
    mul.f32 %s2, %s2, %invd;
    max.f32 %mn, %mn, %s2;
L_MV2_C_S2_SKIP:

    @!%p3 bra L_MV2_C_S3_SKIP;
    ld.shared.v4.f32 {%k0, %k1, %k2, %k3}, [%rd27 + 6144];
    mul.f32 %t0, %q0, %k0; mul.f32 %t1, %q1, %k1; mul.f32 %t2, %q2, %k2; mul.f32 %t3, %q3, %k3;
    ld.shared.v4.f32 {%k0, %k1, %k2, %k3}, [%rd27 + 6656];
    fma.rn.f32 %t0, %q4, %k0, %t0; fma.rn.f32 %t1, %q5, %k1, %t1; fma.rn.f32 %t2, %q6, %k2, %t2; fma.rn.f32 %t3, %q7, %k3, %t3;
    ld.shared.v4.f32 {%k0, %k1, %k2, %k3}, [%rd27 + 7168];
    fma.rn.f32 %t0, %q8, %k0, %t0; fma.rn.f32 %t1, %q9, %k1, %t1; fma.rn.f32 %t2, %q10, %k2, %t2; fma.rn.f32 %t3, %q11, %k3, %t3;
    ld.shared.v4.f32 {%k0, %k1, %k2, %k3}, [%rd27 + 7680];
    fma.rn.f32 %t0, %q12, %k0, %t0; fma.rn.f32 %t1, %q13, %k1, %t1; fma.rn.f32 %t2, %q14, %k2, %t2; fma.rn.f32 %t3, %q15, %k3, %t3;
    add.f32 %t0, %t0, %t1; add.f32 %t2, %t2, %t3; add.f32 %s3, %t0, %t2;
    shfl.sync.bfly.b32 %tmp, %s3, 16, 0x1f, 0xffffffff; add.f32 %s3, %s3, %tmp;
    shfl.sync.bfly.b32 %tmp, %s3,  8, 0x1f, 0xffffffff; add.f32 %s3, %s3, %tmp;
    shfl.sync.bfly.b32 %tmp, %s3,  4, 0x1f, 0xffffffff; add.f32 %s3, %s3, %tmp;
    shfl.sync.bfly.b32 %tmp, %s3,  2, 0x1f, 0xffffffff; add.f32 %s3, %s3, %tmp;
    shfl.sync.bfly.b32 %tmp, %s3,  1, 0x1f, 0xffffffff; add.f32 %s3, %s3, %tmp;
    mul.f32 %s3, %s3, %invd;
    max.f32 %mn, %mn, %s3;
L_MV2_C_S3_SKIP:

    sub.f32 %al, %mc, %mn; mul.f32 %al, %al, 0f3FB8AA3B; ex2.approx.f32 %al, %al;
    mov.f32 %w0, 0.0; mov.f32 %w1, 0.0; mov.f32 %w2, 0.0; mov.f32 %w3, 0.0;
    @%p0 sub.f32 %w0, %s0, %mn; @%p0 mul.f32 %w0, %w0, 0f3FB8AA3B; @%p0 ex2.approx.f32 %w0, %w0;
    @%p1 sub.f32 %w1, %s1, %mn; @%p1 mul.f32 %w1, %w1, 0f3FB8AA3B; @%p1 ex2.approx.f32 %w1, %w1;
    @%p2 sub.f32 %w2, %s2, %mn; @%p2 mul.f32 %w2, %w2, 0f3FB8AA3B; @%p2 ex2.approx.f32 %w2, %w2;
    @%p3 sub.f32 %w3, %s3, %mn; @%p3 mul.f32 %w3, %w3, 0f3FB8AA3B; @%p3 ex2.approx.f32 %w3, %w3;

    add.f32 %tmp, %w0, %w1; add.f32 %tmp, %tmp, %w2; add.f32 %tmp, %tmp, %w3;
    fma.rn.f32 %lc, %lc, %al, %tmp;
    mov.f32 %mc, %mn;

    mul.f32 %o0,  %o0,  %al; mul.f32 %o1,  %o1,  %al; mul.f32 %o2,  %o2,  %al; mul.f32 %o3,  %o3,  %al;
    mul.f32 %o4,  %o4,  %al; mul.f32 %o5,  %o5,  %al; mul.f32 %o6,  %o6,  %al; mul.f32 %o7,  %o7,  %al;
    mul.f32 %o8,  %o8,  %al; mul.f32 %o9,  %o9,  %al; mul.f32 %o10, %o10, %al; mul.f32 %o11, %o11, %al;
    mul.f32 %o12, %o12, %al; mul.f32 %o13, %o13, %al; mul.f32 %o14, %o14, %al; mul.f32 %o15, %o15, %al;

    @!%p0 bra L_MV2_C_A1;
    ld.shared.v4.f32 {%k0, %k1, %k2, %k3}, [%rd27 +    0];
    fma.rn.f32 %o0,  %w0, %k0, %o0;  fma.rn.f32 %o1,  %w0, %k1, %o1;  fma.rn.f32 %o2,  %w0, %k2, %o2;  fma.rn.f32 %o3,  %w0, %k3, %o3;
    ld.shared.v4.f32 {%k0, %k1, %k2, %k3}, [%rd27 +  512];
    fma.rn.f32 %o4,  %w0, %k0, %o4;  fma.rn.f32 %o5,  %w0, %k1, %o5;  fma.rn.f32 %o6,  %w0, %k2, %o6;  fma.rn.f32 %o7,  %w0, %k3, %o7;
    ld.shared.v4.f32 {%k0, %k1, %k2, %k3}, [%rd27 + 1024];
    fma.rn.f32 %o8,  %w0, %k0, %o8;  fma.rn.f32 %o9,  %w0, %k1, %o9;  fma.rn.f32 %o10, %w0, %k2, %o10; fma.rn.f32 %o11, %w0, %k3, %o11;
    ld.shared.v4.f32 {%k0, %k1, %k2, %k3}, [%rd27 + 1536];
    fma.rn.f32 %o12, %w0, %k0, %o12; fma.rn.f32 %o13, %w0, %k1, %o13; fma.rn.f32 %o14, %w0, %k2, %o14; fma.rn.f32 %o15, %w0, %k3, %o15;

L_MV2_C_A1:
    @!%p1 bra L_MV2_C_A2;
    ld.shared.v4.f32 {%k0, %k1, %k2, %k3}, [%rd27 + 2048];
    fma.rn.f32 %o0,  %w1, %k0, %o0;  fma.rn.f32 %o1,  %w1, %k1, %o1;  fma.rn.f32 %o2,  %w1, %k2, %o2;  fma.rn.f32 %o3,  %w1, %k3, %o3;
    ld.shared.v4.f32 {%k0, %k1, %k2, %k3}, [%rd27 + 2560];
    fma.rn.f32 %o4,  %w1, %k0, %o4;  fma.rn.f32 %o5,  %w1, %k1, %o5;  fma.rn.f32 %o6,  %w1, %k2, %o6;  fma.rn.f32 %o7,  %w1, %k3, %o7;
    ld.shared.v4.f32 {%k0, %k1, %k2, %k3}, [%rd27 + 3072];
    fma.rn.f32 %o8,  %w1, %k0, %o8;  fma.rn.f32 %o9,  %w1, %k1, %o9;  fma.rn.f32 %o10, %w1, %k2, %o10; fma.rn.f32 %o11, %w1, %k3, %o11;
    ld.shared.v4.f32 {%k0, %k1, %k2, %k3}, [%rd27 + 3584];
    fma.rn.f32 %o12, %w1, %k0, %o12; fma.rn.f32 %o13, %w1, %k1, %o13; fma.rn.f32 %o14, %w1, %k2, %o14; fma.rn.f32 %o15, %w1, %k3, %o15;

L_MV2_C_A2:
    @!%p2 bra L_MV2_C_A3;
    ld.shared.v4.f32 {%k0, %k1, %k2, %k3}, [%rd27 + 4096];
    fma.rn.f32 %o0,  %w2, %k0, %o0;  fma.rn.f32 %o1,  %w2, %k1, %o1;  fma.rn.f32 %o2,  %w2, %k2, %o2;  fma.rn.f32 %o3,  %w2, %k3, %o3;
    ld.shared.v4.f32 {%k0, %k1, %k2, %k3}, [%rd27 + 4608];
    fma.rn.f32 %o4,  %w2, %k0, %o4;  fma.rn.f32 %o5,  %w2, %k1, %o5;  fma.rn.f32 %o6,  %w2, %k2, %o6;  fma.rn.f32 %o7,  %w2, %k3, %o7;
    ld.shared.v4.f32 {%k0, %k1, %k2, %k3}, [%rd27 + 5120];
    fma.rn.f32 %o8,  %w2, %k0, %o8;  fma.rn.f32 %o9,  %w2, %k1, %o9;  fma.rn.f32 %o10, %w2, %k2, %o10; fma.rn.f32 %o11, %w2, %k3, %o11;
    ld.shared.v4.f32 {%k0, %k1, %k2, %k3}, [%rd27 + 5632];
    fma.rn.f32 %o12, %w2, %k0, %o12; fma.rn.f32 %o13, %w2, %k1, %o13; fma.rn.f32 %o14, %w2, %k2, %o14; fma.rn.f32 %o15, %w2, %k3, %o15;

L_MV2_C_A3:
    @!%p3 bra L_MV2_C_NEXT;
    ld.shared.v4.f32 {%k0, %k1, %k2, %k3}, [%rd27 + 6144];
    fma.rn.f32 %o0,  %w3, %k0, %o0;  fma.rn.f32 %o1,  %w3, %k1, %o1;  fma.rn.f32 %o2,  %w3, %k2, %o2;  fma.rn.f32 %o3,  %w3, %k3, %o3;
    ld.shared.v4.f32 {%k0, %k1, %k2, %k3}, [%rd27 + 6656];
    fma.rn.f32 %o4,  %w3, %k0, %o4;  fma.rn.f32 %o5,  %w3, %k1, %o5;  fma.rn.f32 %o6,  %w3, %k2, %o6;  fma.rn.f32 %o7,  %w3, %k3, %o7;
    ld.shared.v4.f32 {%k0, %k1, %k2, %k3}, [%rd27 + 7168];
    fma.rn.f32 %o8,  %w3, %k0, %o8;  fma.rn.f32 %o9,  %w3, %k1, %o9;  fma.rn.f32 %o10, %w3, %k2, %o10; fma.rn.f32 %o11, %w3, %k3, %o11;
    ld.shared.v4.f32 {%k0, %k1, %k2, %k3}, [%rd27 + 7680];
    fma.rn.f32 %o12, %w3, %k0, %o12; fma.rn.f32 %o13, %w3, %k1, %o13; fma.rn.f32 %o14, %w3, %k2, %o14; fma.rn.f32 %o15, %w3, %k3, %o15;

L_MV2_C_NEXT:
    bar.sync 0;
    add.u32 %r7, %r7, 4;
    bra L_MV2_COMP;

L_MV2_STORE:
    rcp.approx.f32 %tmp, %lc;
    mul.f32 %o0,  %o0,  %tmp; mul.f32 %o1,  %o1,  %tmp; mul.f32 %o2,  %o2,  %tmp; mul.f32 %o3,  %o3,  %tmp;
    mul.f32 %o4,  %o4,  %tmp; mul.f32 %o5,  %o5,  %tmp; mul.f32 %o6,  %o6,  %tmp; mul.f32 %o7,  %o7,  %tmp;
    mul.f32 %o8,  %o8,  %tmp; mul.f32 %o9,  %o9,  %tmp; mul.f32 %o10, %o10, %tmp; mul.f32 %o11, %o11, %tmp;
    mul.f32 %o12, %o12, %tmp; mul.f32 %o13, %o13, %tmp; mul.f32 %o14, %o14, %tmp; mul.f32 %o15, %o15, %tmp;

    st.global.v4.f32 [%rd8 +    0], {%o0, %o1, %o2, %o3};
    st.global.v4.f32 [%rd8 +  512], {%o4, %o5, %o6, %o7};
    st.global.v4.f32 [%rd8 + 1024], {%o8, %o9, %o10, %o11};

    // Zero-Shuffle Inline Inverse RoPE on tail 64 dims (lane >= 16 holds 2 full pairs in %o12..%o15!)
    setp.ne.u64 %p6, %rd18, 0;
    setp.ge.u32 %p7, %r6, 16;
    and.pred %p6, %p6, %p7;
    @!%p6 bra L_MV2_STORE_TAIL;

    add.u32 %r19, %r10, %r15;     // pos = base_pos + m
    shl.b32 %r19, %r19, 5;        // pos * 32
    sub.u32 %r20, %r6, 16;        // k = lane - 16 (0..15)
    shl.b32 %r20, %r20, 1;        // j0 = 2*k (0, 2, ..., 30)
    add.u32 %r19, %r19, %r20;
    cvt.u64.u32 %rd21, %r19; shl.b64 %rd21, %rd21, 2;
    add.u64 %rd22, %rd18, %rd21;  // &cos[pos, j0]
    add.u64 %rd23, %rd19, %rd21;  // &sin[pos, j0]
    ld.global.nc.v2.f32 {%t0, %t1}, [%rd22]; // cos0, cos1
    ld.global.nc.v2.f32 {%t2, %t3}, [%rd23]; // sin0, sin1

    mul.f32 %t4, %o12, %t0; fma.rn.f32 %t4, %o13, %t2, %t4; // o12' =  o12*c0 + o13*s0
    neg.f32 %t6, %t2;
    mul.f32 %t5, %o13, %t0; fma.rn.f32 %t5, %o12, %t6, %t5; // o13' =  o13*c0 - o12*s0
    mov.f32 %o12, %t4; mov.f32 %o13, %t5;

    mul.f32 %t4, %o14, %t1; fma.rn.f32 %t4, %o15, %t3, %t4; // o14' =  o14*c1 + o15*s1
    neg.f32 %t6, %t3;
    mul.f32 %t5, %o15, %t1; fma.rn.f32 %t5, %o14, %t6, %t5; // o15' =  o15*c1 - o14*s1
    mov.f32 %o14, %t4; mov.f32 %o15, %t5;

L_MV2_STORE_TAIL:
    st.global.v4.f32 [%rd8 + 1536], {%o12, %o13, %o14, %o15};
    ret;
}

// ============================================================================
// 52. dsv41_mqa_sparse_attn_tc_f32:
//     v12.0 Blackwell/Hopper/Ampere Tensor Core Flash-MQA Attention (hd=512)!
//     - 1 CTA = 16 Q-heads (4 warps, each warp owns 128 of 512 dims permanently in regs!)
//     - Cooperatively loads 16 shared KV vectors (`K==V`) into 16.25 KB padded FP16 SMEM
//       (`stride = 1040 B` -> 0 bank conflicts!), reused across all 16 Q-heads!
//     - Computes Q*K^T (`16x16` scores) AND P*V (`16x128` output per warp) on NATIVE
//       TENSOR CORES (`mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32`)!
//     - Fragment-D of Q*K^T matches Fragment-A of P*V directly -> ZERO transpose!
//     - 16-key Block Online Softmax rescales O ONCE per 16 keys via 2 warp shuffles!
//     - Zero-shuffle inline Inverse RoPE on tail 64 dims (`warp==3, nj=8..15`)!
//     Requires: `head_dim == 512`, `num_heads % 16 == 0`, `ring_size.is_power_of_two()`.
//     grid = (num_heads / 16, batch_m), block = 128.
// ============================================================================
.visible .entry dsv41_mqa_sparse_attn_tc_f32(
    .param .u64 p_q_all,
    .param .u64 p_w_ring,
    .param .u64 p_comp,
    .param .u64 p_c_idx_base,
    .param .u64 p_sink,
    .param .u64 p_out_all,
    .param .u32 p_base_pos,
    .param .u32 p_sliding_window,
    .param .u32 p_ring_size,
    .param .u32 p_idx_stride_elems,
    .param .u64 p_n_comp_lo,
    .param .u64 p_n_comp_hi,
    .param .u32 p_num_heads,
    .param .u32 p_head_dim,
    .param .u32 p_pos_step,
    .param .u64 p_inv_cos,
    .param .u64 p_inv_sin,
    .param .u64 p_ubo,
    .param .u32 p_ubo_ncomp_off
)
{
    .shared .align 16 .u16 s_k[8320];   // 16 keys * 520 f16 (stride = 1040 B -> 0 bank conflicts!)
    .shared .align 16 .f32 s_red[1024]; // 4 warps * 32 lanes * 8 f32 scores (4 KB)
    .shared .align 4  .s32 s_idx[16];   // 16 compressed key indices
    .reg .pred %p<12>;
    .reg .u16 %hu<4>;
    .reg .u32 %r<44>;
    .reg .s32 %si<4>;
    .reg .u64 %rd<30>;
    .reg .b32 %qa<32>;
    .reg .b32 %mb<2>;
    .reg .b32 %pa<4>;
    .reg .f32 %o<64>;
    .reg .f32 %d<4>;
    .reg .f32 %e<4>;
    .reg .f32 %f<16>;
    .reg .f32 %mc0, %mc1, %lc0, %lc1, %mn0, %mn1, %al0, %al1, %invd;

    ld.param.u64 %rd0,  [p_q_all];
    ld.param.u64 %rd1,  [p_w_ring];
    ld.param.u64 %rd2,  [p_comp];
    ld.param.u64 %rd3,  [p_c_idx_base];
    ld.param.u64 %rd4,  [p_sink];
    ld.param.u64 %rd5,  [p_out_all];
    ld.param.u32 %r10,  [p_base_pos];
    ld.param.u32 %r11,  [p_sliding_window];
    ld.param.u32 %r2,   [p_ring_size];
    ld.param.u32 %r12,  [p_idx_stride_elems];
    ld.param.u64 %rd14, [p_n_comp_lo];
    ld.param.u64 %rd15, [p_n_comp_hi];
    ld.param.u32 %r13,  [p_num_heads];
    ld.param.u32 %r14,  [p_pos_step];
    ld.param.u64 %rd18, [p_inv_cos];
    ld.param.u64 %rd19, [p_inv_sin];
    ld.param.u64 %rd20, [p_ubo];
    ld.param.u32 %r18,  [p_ubo_ncomp_off];

    setp.ne.u64 %p6, %rd20, 0;
    @%p6 ld.global.nc.u32 %r10, [%rd20];

    sub.u32 %r22, %r2, 1;         // ring_mask = ring_size - 1
    mov.u32 %r23, %tid.x;         // 0..127
    shr.u32 %r24, %r23, 5;        // warp_id 0..3 (owns dims warp*128 .. +127)
    and.b32 %r6,  %r23, 31;       // lane 0..31
    shr.u32 %r25, %r6, 2;         // groupID 0..7
    and.b32 %r26, %r6, 3;         // t 0..3
    shl.b32 %r27, %r26, 1;        // 2*t in {0, 2, 4, 6}

    mov.u32 %r5,  %ctaid.x;
    shl.b32 %r5,  %r5, 4;         // head_base = ctaid.x * 16
    mov.u32 %r15, %ctaid.y;       // token m

    // Per-token sliding window [r0 = w_lo, r1 = w_hi)
    setp.eq.u32 %p4, %r14, 0;
    @%p4 bra L_MTC_BIDIR;
    add.u32 %r16, %r10, %r15;
    sub.u32 %r17, %r11, 1;
    setp.gt.u32 %p5, %r16, %r17;
    sub.u32 %r0, %r16, %r17;
    selp.u32 %r0, %r0, 0, %p5;
    add.u32 %r1, %r16, 1;
    bra L_MTC_NCOMP;
L_MTC_BIDIR:
    setp.gt.u32 %p5, %r10, %r11;
    sub.u32 %r0, %r10, %r11;
    selp.u32 %r0, %r0, 0, %p5;
    mov.u32 %r1, %r10;

L_MTC_NCOMP:
    setp.ne.u64 %p6, %rd20, 0;
    setp.ne.u32 %p7, %r18, 0;
    and.pred %p6, %p6, %p7;
    @!%p6 bra L_MTC_NCOMP_IMM;
    shl.b32 %r19, %r15, 2;
    add.u32 %r19, %r19, %r18;
    cvt.u64.u32 %rd21, %r19;
    add.u64 %rd21, %rd20, %rd21;
    ld.global.nc.u32 %r3, [%rd21];
    bra L_MTC_NCOMP_DONE;
L_MTC_NCOMP_IMM:
    setp.lt.u32 %p3, %r15, 4;
    selp.u64 %rd16, %rd14, %rd15, %p3;
    and.b32 %r16, %r15, 3;
    shl.b32 %r16, %r16, 4;
    shr.u64 %rd16, %rd16, %r16;
    cvt.u32.u64 %r3, %rd16;
    and.b32 %r3, %r3, 0xFFFF;
L_MTC_NCOMP_DONE:

    mul.wide.u32 %rd17, %r15, %r12;
    shl.b64 %rd17, %rd17, 2;
    add.u64 %rd3, %rd3, %rd17;    // c_idx_ptr for token m

    // Preload Q[h0 = head_base + groupID, w*128 .. +127] and Q[h1 = h0 + 8, ...] into %qa0..%qa31 (FP16)!
    add.u32 %r28, %r5, %r25;      // h0 = head_base + groupID
    mad.lo.u32 %r16, %r15, %r13, %r28;
    cvt.u64.u32 %rd6, %r16; shl.b64 %rd6, %rd6, 11; // * 2048 B
    shl.b32 %r19, %r24, 9;        // w * 128 * 4 = w * 512 B
    shl.b32 %r20, %r27, 2;        // (2*t) * 4 = t * 8 B
    add.u32 %r19, %r19, %r20;
    cvt.u64.u32 %rd7, %r19;
    add.u64 %rd6, %rd6, %rd7;
    add.u64 %rd7, %rd0, %rd6;     // q_h0_ptr
    add.u64 %rd8, %rd5, %rd6;     // out_h0_ptr (exact match for P*V output store!)
    add.u64 %rd9, %rd7, 16384;    // q_h1_ptr = q_h0 + 8 * 2048 B

    ld.global.nc.v2.f32 {%f0, %f1}, [%rd7 +   0]; cvt.rn.f16x2.f32 %qa0, %f1, %f0;
    ld.global.nc.v2.f32 {%f2, %f3}, [%rd9 +   0]; cvt.rn.f16x2.f32 %qa1, %f3, %f2;
    ld.global.nc.v2.f32 {%f4, %f5}, [%rd7 +  32]; cvt.rn.f16x2.f32 %qa2, %f5, %f4;
    ld.global.nc.v2.f32 {%f6, %f7}, [%rd9 +  32]; cvt.rn.f16x2.f32 %qa3, %f7, %f6;
    ld.global.nc.v2.f32 {%f0, %f1}, [%rd7 +  64]; cvt.rn.f16x2.f32 %qa4, %f1, %f0;
    ld.global.nc.v2.f32 {%f2, %f3}, [%rd9 +  64]; cvt.rn.f16x2.f32 %qa5, %f3, %f2;
    ld.global.nc.v2.f32 {%f4, %f5}, [%rd7 +  96]; cvt.rn.f16x2.f32 %qa6, %f5, %f4;
    ld.global.nc.v2.f32 {%f6, %f7}, [%rd9 +  96]; cvt.rn.f16x2.f32 %qa7, %f7, %f6;
    ld.global.nc.v2.f32 {%f0, %f1}, [%rd7 + 128]; cvt.rn.f16x2.f32 %qa8, %f1, %f0;
    ld.global.nc.v2.f32 {%f2, %f3}, [%rd9 + 128]; cvt.rn.f16x2.f32 %qa9, %f3, %f2;
    ld.global.nc.v2.f32 {%f4, %f5}, [%rd7 + 160]; cvt.rn.f16x2.f32 %qa10, %f5, %f4;
    ld.global.nc.v2.f32 {%f6, %f7}, [%rd9 + 160]; cvt.rn.f16x2.f32 %qa11, %f7, %f6;
    ld.global.nc.v2.f32 {%f0, %f1}, [%rd7 + 192]; cvt.rn.f16x2.f32 %qa12, %f1, %f0;
    ld.global.nc.v2.f32 {%f2, %f3}, [%rd9 + 192]; cvt.rn.f16x2.f32 %qa13, %f3, %f2;
    ld.global.nc.v2.f32 {%f4, %f5}, [%rd7 + 224]; cvt.rn.f16x2.f32 %qa14, %f5, %f4;
    ld.global.nc.v2.f32 {%f6, %f7}, [%rd9 + 224]; cvt.rn.f16x2.f32 %qa15, %f7, %f6;
    ld.global.nc.v2.f32 {%f0, %f1}, [%rd7 + 256]; cvt.rn.f16x2.f32 %qa16, %f1, %f0;
    ld.global.nc.v2.f32 {%f2, %f3}, [%rd9 + 256]; cvt.rn.f16x2.f32 %qa17, %f3, %f2;
    ld.global.nc.v2.f32 {%f4, %f5}, [%rd7 + 288]; cvt.rn.f16x2.f32 %qa18, %f5, %f4;
    ld.global.nc.v2.f32 {%f6, %f7}, [%rd9 + 288]; cvt.rn.f16x2.f32 %qa19, %f7, %f6;
    ld.global.nc.v2.f32 {%f0, %f1}, [%rd7 + 320]; cvt.rn.f16x2.f32 %qa20, %f1, %f0;
    ld.global.nc.v2.f32 {%f2, %f3}, [%rd9 + 320]; cvt.rn.f16x2.f32 %qa21, %f3, %f2;
    ld.global.nc.v2.f32 {%f4, %f5}, [%rd7 + 352]; cvt.rn.f16x2.f32 %qa22, %f5, %f4;
    ld.global.nc.v2.f32 {%f6, %f7}, [%rd9 + 352]; cvt.rn.f16x2.f32 %qa23, %f7, %f6;
    ld.global.nc.v2.f32 {%f0, %f1}, [%rd7 + 384]; cvt.rn.f16x2.f32 %qa24, %f1, %f0;
    ld.global.nc.v2.f32 {%f2, %f3}, [%rd9 + 384]; cvt.rn.f16x2.f32 %qa25, %f3, %f2;
    ld.global.nc.v2.f32 {%f4, %f5}, [%rd7 + 416]; cvt.rn.f16x2.f32 %qa26, %f5, %f4;
    ld.global.nc.v2.f32 {%f6, %f7}, [%rd9 + 416]; cvt.rn.f16x2.f32 %qa27, %f7, %f6;
    ld.global.nc.v2.f32 {%f0, %f1}, [%rd7 + 448]; cvt.rn.f16x2.f32 %qa28, %f1, %f0;
    ld.global.nc.v2.f32 {%f2, %f3}, [%rd9 + 448]; cvt.rn.f16x2.f32 %qa29, %f3, %f2;
    ld.global.nc.v2.f32 {%f4, %f5}, [%rd7 + 480]; cvt.rn.f16x2.f32 %qa30, %f5, %f4;
    ld.global.nc.v2.f32 {%f6, %f7}, [%rd9 + 480]; cvt.rn.f16x2.f32 %qa31, %f7, %f6;

    // Init sink softmax state for head h0 (`mc0, lc0`) and head h1 (`mc1, lc1`)
    cvt.u64.u32 %rd10, %r28; shl.b64 %rd10, %rd10, 2; add.u64 %rd10, %rd4, %rd10;
    ld.global.nc.f32 %mc0, [%rd10 +  0];
    ld.global.nc.f32 %mc1, [%rd10 + 32];
    mov.f32 %lc0, 1.0;
    mov.f32 %lc1, 1.0;
    mov.f32 %invd, 0f3D3504F3;    // 1.0 / sqrt(512.0)

    mov.f32 %o0, 0.0; mov.f32 %o1, 0.0; mov.f32 %o2, 0.0; mov.f32 %o3, 0.0;
    mov.f32 %o4, 0.0; mov.f32 %o5, 0.0; mov.f32 %o6, 0.0; mov.f32 %o7, 0.0;
    mov.f32 %o8, 0.0; mov.f32 %o9, 0.0; mov.f32 %o10, 0.0; mov.f32 %o11, 0.0;
    mov.f32 %o12, 0.0; mov.f32 %o13, 0.0; mov.f32 %o14, 0.0; mov.f32 %o15, 0.0;
    mov.f32 %o16, 0.0; mov.f32 %o17, 0.0; mov.f32 %o18, 0.0; mov.f32 %o19, 0.0;
    mov.f32 %o20, 0.0; mov.f32 %o21, 0.0; mov.f32 %o22, 0.0; mov.f32 %o23, 0.0;
    mov.f32 %o24, 0.0; mov.f32 %o25, 0.0; mov.f32 %o26, 0.0; mov.f32 %o27, 0.0;
    mov.f32 %o28, 0.0; mov.f32 %o29, 0.0; mov.f32 %o30, 0.0; mov.f32 %o31, 0.0;
    mov.f32 %o32, 0.0; mov.f32 %o33, 0.0; mov.f32 %o34, 0.0; mov.f32 %o35, 0.0;
    mov.f32 %o36, 0.0; mov.f32 %o37, 0.0; mov.f32 %o38, 0.0; mov.f32 %o39, 0.0;
    mov.f32 %o40, 0.0; mov.f32 %o41, 0.0; mov.f32 %o42, 0.0; mov.f32 %o43, 0.0;
    mov.f32 %o44, 0.0; mov.f32 %o45, 0.0; mov.f32 %o46, 0.0; mov.f32 %o47, 0.0;
    mov.f32 %o48, 0.0; mov.f32 %o49, 0.0; mov.f32 %o50, 0.0; mov.f32 %o51, 0.0;
    mov.f32 %o52, 0.0; mov.f32 %o53, 0.0; mov.f32 %o54, 0.0; mov.f32 %o55, 0.0;
    mov.f32 %o56, 0.0; mov.f32 %o57, 0.0; mov.f32 %o58, 0.0; mov.f32 %o59, 0.0;
    mov.f32 %o60, 0.0; mov.f32 %o61, 0.0; mov.f32 %o62, 0.0; mov.f32 %o63, 0.0;

    // Precompute SMEM base pointers:
    //   %rd24 = s_k + tid*8           (cooperative load target for key k: + k*1040)
    //   %rd25 = tid * 16              (global byte offset for thread's 4 floats within a key)
    //   %rd26 = s_k + groupID*1040 + w*256 + t*4   (Q*K^T Fragment B base for strip 0; +8320 for strip 1)
    //   %rd27 = s_k + (2*t)*1040 + (w*128 + groupID)*2  (P*V Fragment B base for nj=0; +16 per nj!)
    //   %rd28 = s_red + warp*1024 + lane*32        (warp partial score store)
    //   %rd29 = s_red + lane*32                    (4-warp score sum base)
    mov.u64 %rd21, s_k;
    cvt.u64.u32 %rd22, %r23; shl.b64 %rd22, %rd22, 3; add.u64 %rd24, %rd21, %rd22;
    cvt.u64.u32 %rd25, %r23; shl.b64 %rd25, %rd25, 4;

    mul.lo.u32 %r29, %r25, 1040;
    shl.b32 %r30, %r24, 8;        // w * 256 B (128 f16)
    shl.b32 %r31, %r26, 2;        // t * 4 B (2 f16)
    add.u32 %r29, %r29, %r30; add.u32 %r29, %r29, %r31;
    cvt.u64.u32 %rd26, %r29; add.u64 %rd26, %rd21, %rd26;

    // P*V ldmatrix.m8n8.x2.trans base: lane_mod16 * 1040 + w * 256 (16B aligned!)
    and.b32 %r31, %r6, 15;
    mul.lo.u32 %r29, %r31, 1040;
    add.u32 %r29, %r29, %r30;
    cvt.u64.u32 %rd27, %r29; add.u64 %rd27, %rd21, %rd27;

    mov.u64 %rd22, s_red;
    shl.b32 %r29, %r6, 5;         // lane * 32 B
    cvt.u64.u32 %rd23, %r29; add.u64 %rd29, %rd22, %rd23;
    shl.b32 %r30, %r24, 10;       // warp * 1024 B
    cvt.u64.u32 %rd23, %r30; add.u64 %rd28, %rd29, %rd23;

    // Unified 2-phase outer loop: %r43 = phase (0 = sliding window, 1 = compressed keys)
    mov.u32 %r43, 0;
    mov.u32 %r7, %r0;             // k_cur = w_lo
L_MTC_PHASE_CHECK:
    setp.eq.u32 %p0, %r43, 0;
    @%p0 bra L_MTC_WIN_HEAD;
    setp.ge.u32 %p0, %r7, %r3;
    @%p0 bra L_MTC_STORE;
    bra L_MTC_LOAD_COMP;

L_MTC_WIN_HEAD:
    setp.ge.u32 %p0, %r7, %r1;
    @!%p0 bra L_MTC_LOAD_WIN;
    mov.u32 %r43, 1;
    mov.u32 %r7, 0;
    setp.ge.u32 %p0, %r7, %r3;
    @%p0 bra L_MTC_STORE;
    bra L_MTC_LOAD_COMP;

L_MTC_LOAD_WIN:
    sub.u32 %r32, %r1, %r7;       // rem = w_hi - k_cur (>= 1)
    min.u32 %r32, %r32, 16;       // cnt in 1..16
    mov.u32 %r33, 1;
    shl.b32 %r34, %r33, %r32;
    sub.u32 %r40, %r34, 1;        // valid_mask = (1 << cnt) - 1
    mov.u32 %r35, 0;              // k = 0, 4, 8, 12 (4-way MLP back-to-back v4.f32!)
    mov.u64 %rd11, %rd24;
L_MTC_W_KLOOP:
    add.u32 %r36, %r35, 0; setp.lt.u32 %p1, %r36, %r32;
    add.u32 %r36, %r35, 1; setp.lt.u32 %p2, %r36, %r32;
    add.u32 %r36, %r35, 2; setp.lt.u32 %p3, %r36, %r32;
    add.u32 %r36, %r35, 3; setp.lt.u32 %p8, %r36, %r32;

    mov.f32 %f0,  0.0; mov.f32 %f1,  0.0; mov.f32 %f2,  0.0; mov.f32 %f3,  0.0;
    mov.f32 %f4,  0.0; mov.f32 %f5,  0.0; mov.f32 %f6,  0.0; mov.f32 %f7,  0.0;
    mov.f32 %f8,  0.0; mov.f32 %f9,  0.0; mov.f32 %f10, 0.0; mov.f32 %f11, 0.0;
    mov.f32 %f12, 0.0; mov.f32 %f13, 0.0; mov.f32 %f14, 0.0; mov.f32 %f15, 0.0;

    add.u32 %r36, %r7, %r35; and.b32 %r37, %r36, %r22;
    cvt.u64.u32 %rd10, %r37; shl.b64 %rd10, %rd10, 11; add.u64 %rd10, %rd10, %rd25; add.u64 %rd10, %rd1, %rd10;
    @%p1 ld.global.nc.v4.f32 {%f0, %f1, %f2, %f3}, [%rd10];

    add.u32 %r36, %r36, 1; and.b32 %r37, %r36, %r22;
    cvt.u64.u32 %rd10, %r37; shl.b64 %rd10, %rd10, 11; add.u64 %rd10, %rd10, %rd25; add.u64 %rd10, %rd1, %rd10;
    @%p2 ld.global.nc.v4.f32 {%f4, %f5, %f6, %f7}, [%rd10];

    add.u32 %r36, %r36, 1; and.b32 %r37, %r36, %r22;
    cvt.u64.u32 %rd10, %r37; shl.b64 %rd10, %rd10, 11; add.u64 %rd10, %rd10, %rd25; add.u64 %rd10, %rd1, %rd10;
    @%p3 ld.global.nc.v4.f32 {%f8, %f9, %f10, %f11}, [%rd10];

    add.u32 %r36, %r36, 1; and.b32 %r37, %r36, %r22;
    cvt.u64.u32 %rd10, %r37; shl.b64 %rd10, %rd10, 11; add.u64 %rd10, %rd10, %rd25; add.u64 %rd10, %rd1, %rd10;
    @%p8 ld.global.nc.v4.f32 {%f12, %f13, %f14, %f15}, [%rd10];

    cvt.rn.f16x2.f32 %mb0, %f1,  %f0;  cvt.rn.f16x2.f32 %mb1, %f3,  %f2;  st.shared.v2.b32 [%rd11 +    0], {%mb0, %mb1};
    cvt.rn.f16x2.f32 %mb0, %f5,  %f4;  cvt.rn.f16x2.f32 %mb1, %f7,  %f6;  st.shared.v2.b32 [%rd11 + 1040], {%mb0, %mb1};
    cvt.rn.f16x2.f32 %mb0, %f9,  %f8;  cvt.rn.f16x2.f32 %mb1, %f11, %f10; st.shared.v2.b32 [%rd11 + 2080], {%mb0, %mb1};
    cvt.rn.f16x2.f32 %mb0, %f13, %f12; cvt.rn.f16x2.f32 %mb1, %f15, %f14; st.shared.v2.b32 [%rd11 + 3120], {%mb0, %mb1};

    add.u64 %rd11, %rd11, 4160;
    add.u32 %r35, %r35, 4;
    setp.lt.u32 %p1, %r35, 16;
    @%p1 bra L_MTC_W_KLOOP;
    bar.sync 0;
    bra L_MTC_COMPUTE_TILE;

L_MTC_LOAD_COMP:
    setp.lt.u32 %p8, %r23, 16;
    @!%p8 bra L_MTC_C_IDXSYNC;
    add.u32 %r36, %r7, %r23;
    setp.lt.u32 %p9, %r36, %r3;
    mov.s32 %si0, -1;
    cvt.u64.u32 %rd12, %r36; shl.b64 %rd12, %rd12, 2; add.u64 %rd12, %rd3, %rd12;
    @%p9 ld.global.nc.s32 %si0, [%rd12];
    mov.u64 %rd13, s_idx;
    cvt.u64.u32 %rd12, %r23; shl.b64 %rd12, %rd12, 2; add.u64 %rd13, %rd13, %rd12;
    st.shared.s32 [%rd13], %si0;
L_MTC_C_IDXSYNC:
    bar.sync 0;

    mov.u32 %r40, 0;              // valid_mask
    mov.u32 %r35, 0;
    mov.u64 %rd11, %rd24;
    mov.u64 %rd13, s_idx;
L_MTC_C_KLOOP:
    ld.shared.s32 %si0, [%rd13 +  0]; setp.ge.s32 %p1, %si0, 0;
    ld.shared.s32 %si1, [%rd13 +  4]; setp.ge.s32 %p2, %si1, 0;
    ld.shared.s32 %si2, [%rd13 +  8]; setp.ge.s32 %p3, %si2, 0;
    ld.shared.s32 %si3, [%rd13 + 12]; setp.ge.s32 %p8, %si3, 0;

    mov.u32 %r33, 0;
    @%p1 or.b32 %r33, %r33, 1;
    @%p2 or.b32 %r33, %r33, 2;
    @%p3 or.b32 %r33, %r33, 4;
    @%p8 or.b32 %r33, %r33, 8;
    shl.b32 %r33, %r33, %r35;
    or.b32 %r40, %r40, %r33;

    mov.f32 %f0,  0.0; mov.f32 %f1,  0.0; mov.f32 %f2,  0.0; mov.f32 %f3,  0.0;
    mov.f32 %f4,  0.0; mov.f32 %f5,  0.0; mov.f32 %f6,  0.0; mov.f32 %f7,  0.0;
    mov.f32 %f8,  0.0; mov.f32 %f9,  0.0; mov.f32 %f10, 0.0; mov.f32 %f11, 0.0;
    mov.f32 %f12, 0.0; mov.f32 %f13, 0.0; mov.f32 %f14, 0.0; mov.f32 %f15, 0.0;

    cvt.u64.s32 %rd10, %si0; shl.b64 %rd10, %rd10, 11; add.u64 %rd10, %rd10, %rd25; add.u64 %rd10, %rd2, %rd10;
    @%p1 ld.global.nc.v4.f32 {%f0, %f1, %f2, %f3}, [%rd10];

    cvt.u64.s32 %rd10, %si1; shl.b64 %rd10, %rd10, 11; add.u64 %rd10, %rd10, %rd25; add.u64 %rd10, %rd2, %rd10;
    @%p2 ld.global.nc.v4.f32 {%f4, %f5, %f6, %f7}, [%rd10];

    cvt.u64.s32 %rd10, %si2; shl.b64 %rd10, %rd10, 11; add.u64 %rd10, %rd10, %rd25; add.u64 %rd10, %rd2, %rd10;
    @%p3 ld.global.nc.v4.f32 {%f8, %f9, %f10, %f11}, [%rd10];

    cvt.u64.s32 %rd10, %si3; shl.b64 %rd10, %rd10, 11; add.u64 %rd10, %rd10, %rd25; add.u64 %rd10, %rd2, %rd10;
    @%p8 ld.global.nc.v4.f32 {%f12, %f13, %f14, %f15}, [%rd10];

    cvt.rn.f16x2.f32 %mb0, %f1,  %f0;  cvt.rn.f16x2.f32 %mb1, %f3,  %f2;  st.shared.v2.b32 [%rd11 +    0], {%mb0, %mb1};
    cvt.rn.f16x2.f32 %mb0, %f5,  %f4;  cvt.rn.f16x2.f32 %mb1, %f7,  %f6;  st.shared.v2.b32 [%rd11 + 1040], {%mb0, %mb1};
    cvt.rn.f16x2.f32 %mb0, %f9,  %f8;  cvt.rn.f16x2.f32 %mb1, %f11, %f10; st.shared.v2.b32 [%rd11 + 2080], {%mb0, %mb1};
    cvt.rn.f16x2.f32 %mb0, %f13, %f12; cvt.rn.f16x2.f32 %mb1, %f15, %f14; st.shared.v2.b32 [%rd11 + 3120], {%mb0, %mb1};

    add.u64 %rd11, %rd11, 4160;
    add.u64 %rd13, %rd13, 16;
    add.u32 %r35, %r35, 4;
    setp.lt.u32 %p1, %r35, 16;
    @%p1 bra L_MTC_C_KLOOP;
    setp.eq.u32 %p1, %r40, 0;
    @%p1 bra L_MTC_TILE_NEXT;
    bar.sync 0;

    // ==================== CORE TENSOR CORE TILE COMPUTE (16 heads x 16 keys!) ====================
L_MTC_COMPUTE_TILE:
    // 1. Q * K^T on Tensor Cores (8 mma for keys 0..7 -> %d0..%d3, 8 mma for keys 8..15 -> %e0..%e3)
    mov.f32 %d0, 0.0; mov.f32 %d1, 0.0; mov.f32 %d2, 0.0; mov.f32 %d3, 0.0;
    mov.f32 %e0, 0.0; mov.f32 %e1, 0.0; mov.f32 %e2, 0.0; mov.f32 %e3, 0.0;

    ld.shared.b32 %mb0, [%rd26 +    0]; ld.shared.b32 %mb1, [%rd26 +   16];
    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%d0, %d1, %d2, %d3}, {%qa0, %qa1, %qa2, %qa3}, {%mb0, %mb1}, {%d0, %d1, %d2, %d3};
    ld.shared.b32 %mb0, [%rd26 + 8320]; ld.shared.b32 %mb1, [%rd26 + 8336];
    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%e0, %e1, %e2, %e3}, {%qa0, %qa1, %qa2, %qa3}, {%mb0, %mb1}, {%e0, %e1, %e2, %e3};
    ld.shared.b32 %mb0, [%rd26 +   32]; ld.shared.b32 %mb1, [%rd26 +   48];
    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%d0, %d1, %d2, %d3}, {%qa4, %qa5, %qa6, %qa7}, {%mb0, %mb1}, {%d0, %d1, %d2, %d3};
    ld.shared.b32 %mb0, [%rd26 + 8352]; ld.shared.b32 %mb1, [%rd26 + 8368];
    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%e0, %e1, %e2, %e3}, {%qa4, %qa5, %qa6, %qa7}, {%mb0, %mb1}, {%e0, %e1, %e2, %e3};
    ld.shared.b32 %mb0, [%rd26 +   64]; ld.shared.b32 %mb1, [%rd26 +   80];
    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%d0, %d1, %d2, %d3}, {%qa8, %qa9, %qa10, %qa11}, {%mb0, %mb1}, {%d0, %d1, %d2, %d3};
    ld.shared.b32 %mb0, [%rd26 + 8384]; ld.shared.b32 %mb1, [%rd26 + 8400];
    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%e0, %e1, %e2, %e3}, {%qa8, %qa9, %qa10, %qa11}, {%mb0, %mb1}, {%e0, %e1, %e2, %e3};
    ld.shared.b32 %mb0, [%rd26 +   96]; ld.shared.b32 %mb1, [%rd26 +  112];
    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%d0, %d1, %d2, %d3}, {%qa12, %qa13, %qa14, %qa15}, {%mb0, %mb1}, {%d0, %d1, %d2, %d3};
    ld.shared.b32 %mb0, [%rd26 + 8416]; ld.shared.b32 %mb1, [%rd26 + 8432];
    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%e0, %e1, %e2, %e3}, {%qa12, %qa13, %qa14, %qa15}, {%mb0, %mb1}, {%e0, %e1, %e2, %e3};
    ld.shared.b32 %mb0, [%rd26 +  128]; ld.shared.b32 %mb1, [%rd26 +  144];
    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%d0, %d1, %d2, %d3}, {%qa16, %qa17, %qa18, %qa19}, {%mb0, %mb1}, {%d0, %d1, %d2, %d3};
    ld.shared.b32 %mb0, [%rd26 + 8448]; ld.shared.b32 %mb1, [%rd26 + 8464];
    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%e0, %e1, %e2, %e3}, {%qa16, %qa17, %qa18, %qa19}, {%mb0, %mb1}, {%e0, %e1, %e2, %e3};
    ld.shared.b32 %mb0, [%rd26 +  160]; ld.shared.b32 %mb1, [%rd26 +  176];
    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%d0, %d1, %d2, %d3}, {%qa20, %qa21, %qa22, %qa23}, {%mb0, %mb1}, {%d0, %d1, %d2, %d3};
    ld.shared.b32 %mb0, [%rd26 + 8480]; ld.shared.b32 %mb1, [%rd26 + 8496];
    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%e0, %e1, %e2, %e3}, {%qa20, %qa21, %qa22, %qa23}, {%mb0, %mb1}, {%e0, %e1, %e2, %e3};
    ld.shared.b32 %mb0, [%rd26 +  192]; ld.shared.b32 %mb1, [%rd26 +  208];
    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%d0, %d1, %d2, %d3}, {%qa24, %qa25, %qa26, %qa27}, {%mb0, %mb1}, {%d0, %d1, %d2, %d3};
    ld.shared.b32 %mb0, [%rd26 + 8512]; ld.shared.b32 %mb1, [%rd26 + 8528];
    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%e0, %e1, %e2, %e3}, {%qa24, %qa25, %qa26, %qa27}, {%mb0, %mb1}, {%e0, %e1, %e2, %e3};
    ld.shared.b32 %mb0, [%rd26 +  224]; ld.shared.b32 %mb1, [%rd26 +  240];
    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%d0, %d1, %d2, %d3}, {%qa28, %qa29, %qa30, %qa31}, {%mb0, %mb1}, {%d0, %d1, %d2, %d3};
    ld.shared.b32 %mb0, [%rd26 + 8544]; ld.shared.b32 %mb1, [%rd26 + 8560];
    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%e0, %e1, %e2, %e3}, {%qa28, %qa29, %qa30, %qa31}, {%mb0, %mb1}, {%e0, %e1, %e2, %e3};

    // Reduce partial Q*K^T across all 4 warps via s_red (4 KB SMEM, 0 bank conflicts!)
    st.shared.v4.f32 [%rd28 +  0], {%d0, %d1, %d2, %d3};
    st.shared.v4.f32 [%rd28 + 16], {%e0, %e1, %e2, %e3};
    bar.sync 0;

    ld.shared.v4.f32 {%d0, %d1, %d2, %d3}, [%rd29 +    0];
    ld.shared.v4.f32 {%f0, %f1, %f2, %f3}, [%rd29 + 1024];
    add.f32 %d0, %d0, %f0; add.f32 %d1, %d1, %f1; add.f32 %d2, %d2, %f2; add.f32 %d3, %d3, %f3;
    ld.shared.v4.f32 {%f0, %f1, %f2, %f3}, [%rd29 + 2048];
    add.f32 %d0, %d0, %f0; add.f32 %d1, %d1, %f1; add.f32 %d2, %d2, %f2; add.f32 %d3, %d3, %f3;
    ld.shared.v4.f32 {%f0, %f1, %f2, %f3}, [%rd29 + 3072];
    add.f32 %d0, %d0, %f0; add.f32 %d1, %d1, %f1; add.f32 %d2, %d2, %f2; add.f32 %d3, %d3, %f3;

    ld.shared.v4.f32 {%e0, %e1, %e2, %e3}, [%rd29 +   16];
    ld.shared.v4.f32 {%f0, %f1, %f2, %f3}, [%rd29 + 1040];
    add.f32 %e0, %e0, %f0; add.f32 %e1, %e1, %f1; add.f32 %e2, %e2, %f2; add.f32 %e3, %e3, %f3;
    ld.shared.v4.f32 {%f0, %f1, %f2, %f3}, [%rd29 + 2064];
    add.f32 %e0, %e0, %f0; add.f32 %e1, %e1, %f1; add.f32 %e2, %e2, %f2; add.f32 %e3, %e3, %f3;
    ld.shared.v4.f32 {%f0, %f1, %f2, %f3}, [%rd29 + 3088];
    add.f32 %e0, %e0, %f0; add.f32 %e1, %e1, %f1; add.f32 %e2, %e2, %f2; add.f32 %e3, %e3, %f3;

    // Scale by 1/sqrt(512) & mask invalid key slots to -1e38
    mul.f32 %d0, %d0, %invd; mul.f32 %d1, %d1, %invd; mul.f32 %d2, %d2, %invd; mul.f32 %d3, %d3, %invd;
    mul.f32 %e0, %e0, %invd; mul.f32 %e1, %e1, %invd; mul.f32 %e2, %e2, %invd; mul.f32 %e3, %e3, %invd;

    shr.u32 %r36, %r40, %r27;
    and.b32 %r37, %r36, 1; setp.ne.u32 %p4, %r37, 0;
    and.b32 %r37, %r36, 2; setp.ne.u32 %p5, %r37, 0;
    shr.u32 %r36, %r36, 8;
    and.b32 %r37, %r36, 1; setp.ne.u32 %p6, %r37, 0;
    and.b32 %r37, %r36, 2; setp.ne.u32 %p7, %r37, 0;

    @!%p4 mov.f32 %d0, 0fFF7FFFFF; @!%p4 mov.f32 %d2, 0fFF7FFFFF;
    @!%p5 mov.f32 %d1, 0fFF7FFFFF; @!%p5 mov.f32 %d3, 0fFF7FFFFF;
    @!%p6 mov.f32 %e0, 0fFF7FFFFF; @!%p6 mov.f32 %e2, 0fFF7FFFFF;
    @!%p7 mov.f32 %e1, 0fFF7FFFFF; @!%p7 mov.f32 %e3, 0fFF7FFFFF;

    // 2. 16-Key Block Online Softmax (only 2 warp shuffles: bfly 1 & bfly 2!)
    max.f32 %f0, %d0, %d1; max.f32 %f1, %e0, %e1; max.f32 %mn0, %f0, %f1;
    shfl.sync.bfly.b32 %f2, %mn0, 1, 0x1f, 0xffffffff; max.f32 %mn0, %mn0, %f2;
    shfl.sync.bfly.b32 %f2, %mn0, 2, 0x1f, 0xffffffff; max.f32 %mn0, %mn0, %f2;
    max.f32 %mn0, %mc0, %mn0;

    max.f32 %f0, %d2, %d3; max.f32 %f1, %e2, %e3; max.f32 %mn1, %f0, %f1;
    shfl.sync.bfly.b32 %f2, %mn1, 1, 0x1f, 0xffffffff; max.f32 %mn1, %mn1, %f2;
    shfl.sync.bfly.b32 %f2, %mn1, 2, 0x1f, 0xffffffff; max.f32 %mn1, %mn1, %f2;
    max.f32 %mn1, %mc1, %mn1;

    sub.f32 %al0, %mc0, %mn0; mul.f32 %al0, %al0, 0f3FB8AA3B; ex2.approx.f32 %al0, %al0;
    sub.f32 %al1, %mc1, %mn1; mul.f32 %al1, %al1, 0f3FB8AA3B; ex2.approx.f32 %al1, %al1;

    sub.f32 %d0, %d0, %mn0; mul.f32 %d0, %d0, 0f3FB8AA3B; ex2.approx.f32 %d0, %d0; @!%p4 mov.f32 %d0, 0.0;
    sub.f32 %d1, %d1, %mn0; mul.f32 %d1, %d1, 0f3FB8AA3B; ex2.approx.f32 %d1, %d1; @!%p5 mov.f32 %d1, 0.0;
    sub.f32 %e0, %e0, %mn0; mul.f32 %e0, %e0, 0f3FB8AA3B; ex2.approx.f32 %e0, %e0; @!%p6 mov.f32 %e0, 0.0;
    sub.f32 %e1, %e1, %mn0; mul.f32 %e1, %e1, 0f3FB8AA3B; ex2.approx.f32 %e1, %e1; @!%p7 mov.f32 %e1, 0.0;

    sub.f32 %d2, %d2, %mn1; mul.f32 %d2, %d2, 0f3FB8AA3B; ex2.approx.f32 %d2, %d2; @!%p4 mov.f32 %d2, 0.0;
    sub.f32 %d3, %d3, %mn1; mul.f32 %d3, %d3, 0f3FB8AA3B; ex2.approx.f32 %d3, %d3; @!%p5 mov.f32 %d3, 0.0;
    sub.f32 %e2, %e2, %mn1; mul.f32 %e2, %e2, 0f3FB8AA3B; ex2.approx.f32 %e2, %e2; @!%p6 mov.f32 %e2, 0.0;
    sub.f32 %e3, %e3, %mn1; mul.f32 %e3, %e3, 0f3FB8AA3B; ex2.approx.f32 %e3, %e3; @!%p7 mov.f32 %e3, 0.0;

    add.f32 %f0, %d0, %d1; add.f32 %f1, %e0, %e1; add.f32 %f0, %f0, %f1;
    shfl.sync.bfly.b32 %f2, %f0, 1, 0x1f, 0xffffffff; add.f32 %f0, %f0, %f2;
    shfl.sync.bfly.b32 %f2, %f0, 2, 0x1f, 0xffffffff; add.f32 %f0, %f0, %f2;
    fma.rn.f32 %lc0, %lc0, %al0, %f0;
    mov.f32 %mc0, %mn0;

    add.f32 %f0, %d2, %d3; add.f32 %f1, %e2, %e3; add.f32 %f0, %f0, %f1;
    shfl.sync.bfly.b32 %f2, %f0, 1, 0x1f, 0xffffffff; add.f32 %f0, %f0, %f2;
    shfl.sync.bfly.b32 %f2, %f0, 2, 0x1f, 0xffffffff; add.f32 %f0, %f0, %f2;
    fma.rn.f32 %lc1, %lc1, %al1, %f0;
    mov.f32 %mc1, %mn1;

    // Pack P directly into Fragment-A of P*V (ZERO transpose!)
    cvt.rn.f16x2.f32 %pa0, %d1, %d0;
    cvt.rn.f16x2.f32 %pa1, %d3, %d2;
    cvt.rn.f16x2.f32 %pa2, %e1, %e0;
    cvt.rn.f16x2.f32 %pa3, %e3, %e2;

    // 3. Rescale O ONCE per 16 keys + P*V on Tensor Cores (16 mma covering all 128 dims!)

    mul.f32 %o0, %o0, %al0; mul.f32 %o1, %o1, %al0; mul.f32 %o2, %o2, %al1; mul.f32 %o3, %o3, %al1;
    ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%mb0, %mb1}, [%rd27 +    0];
    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%o0, %o1, %o2, %o3}, {%pa0, %pa1, %pa2, %pa3}, {%mb0, %mb1}, {%o0, %o1, %o2, %o3};
    mul.f32 %o4, %o4, %al0; mul.f32 %o5, %o5, %al0; mul.f32 %o6, %o6, %al1; mul.f32 %o7, %o7, %al1;
    ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%mb0, %mb1}, [%rd27 +   16];
    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%o4, %o5, %o6, %o7}, {%pa0, %pa1, %pa2, %pa3}, {%mb0, %mb1}, {%o4, %o5, %o6, %o7};
    mul.f32 %o8, %o8, %al0; mul.f32 %o9, %o9, %al0; mul.f32 %o10, %o10, %al1; mul.f32 %o11, %o11, %al1;
    ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%mb0, %mb1}, [%rd27 +   32];
    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%o8, %o9, %o10, %o11}, {%pa0, %pa1, %pa2, %pa3}, {%mb0, %mb1}, {%o8, %o9, %o10, %o11};
    mul.f32 %o12, %o12, %al0; mul.f32 %o13, %o13, %al0; mul.f32 %o14, %o14, %al1; mul.f32 %o15, %o15, %al1;
    ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%mb0, %mb1}, [%rd27 +   48];
    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%o12, %o13, %o14, %o15}, {%pa0, %pa1, %pa2, %pa3}, {%mb0, %mb1}, {%o12, %o13, %o14, %o15};
    mul.f32 %o16, %o16, %al0; mul.f32 %o17, %o17, %al0; mul.f32 %o18, %o18, %al1; mul.f32 %o19, %o19, %al1;
    ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%mb0, %mb1}, [%rd27 +   64];
    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%o16, %o17, %o18, %o19}, {%pa0, %pa1, %pa2, %pa3}, {%mb0, %mb1}, {%o16, %o17, %o18, %o19};
    mul.f32 %o20, %o20, %al0; mul.f32 %o21, %o21, %al0; mul.f32 %o22, %o22, %al1; mul.f32 %o23, %o23, %al1;
    ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%mb0, %mb1}, [%rd27 +   80];
    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%o20, %o21, %o22, %o23}, {%pa0, %pa1, %pa2, %pa3}, {%mb0, %mb1}, {%o20, %o21, %o22, %o23};
    mul.f32 %o24, %o24, %al0; mul.f32 %o25, %o25, %al0; mul.f32 %o26, %o26, %al1; mul.f32 %o27, %o27, %al1;
    ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%mb0, %mb1}, [%rd27 +   96];
    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%o24, %o25, %o26, %o27}, {%pa0, %pa1, %pa2, %pa3}, {%mb0, %mb1}, {%o24, %o25, %o26, %o27};
    mul.f32 %o28, %o28, %al0; mul.f32 %o29, %o29, %al0; mul.f32 %o30, %o30, %al1; mul.f32 %o31, %o31, %al1;
    ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%mb0, %mb1}, [%rd27 +  112];
    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%o28, %o29, %o30, %o31}, {%pa0, %pa1, %pa2, %pa3}, {%mb0, %mb1}, {%o28, %o29, %o30, %o31};
    mul.f32 %o32, %o32, %al0; mul.f32 %o33, %o33, %al0; mul.f32 %o34, %o34, %al1; mul.f32 %o35, %o35, %al1;
    ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%mb0, %mb1}, [%rd27 +  128];
    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%o32, %o33, %o34, %o35}, {%pa0, %pa1, %pa2, %pa3}, {%mb0, %mb1}, {%o32, %o33, %o34, %o35};
    mul.f32 %o36, %o36, %al0; mul.f32 %o37, %o37, %al0; mul.f32 %o38, %o38, %al1; mul.f32 %o39, %o39, %al1;
    ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%mb0, %mb1}, [%rd27 +  144];
    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%o36, %o37, %o38, %o39}, {%pa0, %pa1, %pa2, %pa3}, {%mb0, %mb1}, {%o36, %o37, %o38, %o39};
    mul.f32 %o40, %o40, %al0; mul.f32 %o41, %o41, %al0; mul.f32 %o42, %o42, %al1; mul.f32 %o43, %o43, %al1;
    ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%mb0, %mb1}, [%rd27 +  160];
    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%o40, %o41, %o42, %o43}, {%pa0, %pa1, %pa2, %pa3}, {%mb0, %mb1}, {%o40, %o41, %o42, %o43};
    mul.f32 %o44, %o44, %al0; mul.f32 %o45, %o45, %al0; mul.f32 %o46, %o46, %al1; mul.f32 %o47, %o47, %al1;
    ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%mb0, %mb1}, [%rd27 +  176];
    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%o44, %o45, %o46, %o47}, {%pa0, %pa1, %pa2, %pa3}, {%mb0, %mb1}, {%o44, %o45, %o46, %o47};
    mul.f32 %o48, %o48, %al0; mul.f32 %o49, %o49, %al0; mul.f32 %o50, %o50, %al1; mul.f32 %o51, %o51, %al1;
    ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%mb0, %mb1}, [%rd27 +  192];
    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%o48, %o49, %o50, %o51}, {%pa0, %pa1, %pa2, %pa3}, {%mb0, %mb1}, {%o48, %o49, %o50, %o51};
    mul.f32 %o52, %o52, %al0; mul.f32 %o53, %o53, %al0; mul.f32 %o54, %o54, %al1; mul.f32 %o55, %o55, %al1;
    ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%mb0, %mb1}, [%rd27 +  208];
    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%o52, %o53, %o54, %o55}, {%pa0, %pa1, %pa2, %pa3}, {%mb0, %mb1}, {%o52, %o53, %o54, %o55};
    mul.f32 %o56, %o56, %al0; mul.f32 %o57, %o57, %al0; mul.f32 %o58, %o58, %al1; mul.f32 %o59, %o59, %al1;
    ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%mb0, %mb1}, [%rd27 +  224];
    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%o56, %o57, %o58, %o59}, {%pa0, %pa1, %pa2, %pa3}, {%mb0, %mb1}, {%o56, %o57, %o58, %o59};
    mul.f32 %o60, %o60, %al0; mul.f32 %o61, %o61, %al0; mul.f32 %o62, %o62, %al1; mul.f32 %o63, %o63, %al1;
    ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%mb0, %mb1}, [%rd27 +  240];
    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%o60, %o61, %o62, %o63}, {%pa0, %pa1, %pa2, %pa3}, {%mb0, %mb1}, {%o60, %o61, %o62, %o63};

L_MTC_TILE_NEXT:
    bar.sync 0;
    add.u32 %r7, %r7, 16;
    bra L_MTC_PHASE_CHECK;

    // ==================== FINAL NORMALIZE + ZERO-SHUFFLE INVERSE RoPE + STORE ====================
L_MTC_STORE:
    rcp.approx.f32 %al0, %lc0;
    rcp.approx.f32 %al1, %lc1;
    add.u64 %rd9, %rd8, 16384;    // out_h1_ptr = out_h0 + 8 * 2048 B

    mul.f32 %o0, %o0, %al0; mul.f32 %o1, %o1, %al0; st.global.v2.f32 [%rd8 +   0], {%o0, %o1};
    mul.f32 %o2, %o2, %al1; mul.f32 %o3, %o3, %al1; st.global.v2.f32 [%rd9 +   0], {%o2, %o3};
    mul.f32 %o4, %o4, %al0; mul.f32 %o5, %o5, %al0; st.global.v2.f32 [%rd8 +  32], {%o4, %o5};
    mul.f32 %o6, %o6, %al1; mul.f32 %o7, %o7, %al1; st.global.v2.f32 [%rd9 +  32], {%o6, %o7};
    mul.f32 %o8, %o8, %al0; mul.f32 %o9, %o9, %al0; st.global.v2.f32 [%rd8 +  64], {%o8, %o9};
    mul.f32 %o10, %o10, %al1; mul.f32 %o11, %o11, %al1; st.global.v2.f32 [%rd9 +  64], {%o10, %o11};
    mul.f32 %o12, %o12, %al0; mul.f32 %o13, %o13, %al0; st.global.v2.f32 [%rd8 +  96], {%o12, %o13};
    mul.f32 %o14, %o14, %al1; mul.f32 %o15, %o15, %al1; st.global.v2.f32 [%rd9 +  96], {%o14, %o15};
    mul.f32 %o16, %o16, %al0; mul.f32 %o17, %o17, %al0; st.global.v2.f32 [%rd8 + 128], {%o16, %o17};
    mul.f32 %o18, %o18, %al1; mul.f32 %o19, %o19, %al1; st.global.v2.f32 [%rd9 + 128], {%o18, %o19};
    mul.f32 %o20, %o20, %al0; mul.f32 %o21, %o21, %al0; st.global.v2.f32 [%rd8 + 160], {%o20, %o21};
    mul.f32 %o22, %o22, %al1; mul.f32 %o23, %o23, %al1; st.global.v2.f32 [%rd9 + 160], {%o22, %o23};
    mul.f32 %o24, %o24, %al0; mul.f32 %o25, %o25, %al0; st.global.v2.f32 [%rd8 + 192], {%o24, %o25};
    mul.f32 %o26, %o26, %al1; mul.f32 %o27, %o27, %al1; st.global.v2.f32 [%rd9 + 192], {%o26, %o27};
    mul.f32 %o28, %o28, %al0; mul.f32 %o29, %o29, %al0; st.global.v2.f32 [%rd8 + 224], {%o28, %o29};
    mul.f32 %o30, %o30, %al1; mul.f32 %o31, %o31, %al1; st.global.v2.f32 [%rd9 + 224], {%o30, %o31};

    // Last 8 output tiles (nj = 8..15): normalize first

    mul.f32 %o32, %o32, %al0; mul.f32 %o33, %o33, %al0; mul.f32 %o34, %o34, %al1; mul.f32 %o35, %o35, %al1;
    mul.f32 %o36, %o36, %al0; mul.f32 %o37, %o37, %al0; mul.f32 %o38, %o38, %al1; mul.f32 %o39, %o39, %al1;
    mul.f32 %o40, %o40, %al0; mul.f32 %o41, %o41, %al0; mul.f32 %o42, %o42, %al1; mul.f32 %o43, %o43, %al1;
    mul.f32 %o44, %o44, %al0; mul.f32 %o45, %o45, %al0; mul.f32 %o46, %o46, %al1; mul.f32 %o47, %o47, %al1;
    mul.f32 %o48, %o48, %al0; mul.f32 %o49, %o49, %al0; mul.f32 %o50, %o50, %al1; mul.f32 %o51, %o51, %al1;
    mul.f32 %o52, %o52, %al0; mul.f32 %o53, %o53, %al0; mul.f32 %o54, %o54, %al1; mul.f32 %o55, %o55, %al1;
    mul.f32 %o56, %o56, %al0; mul.f32 %o57, %o57, %al0; mul.f32 %o58, %o58, %al1; mul.f32 %o59, %o59, %al1;
    mul.f32 %o60, %o60, %al0; mul.f32 %o61, %o61, %al0; mul.f32 %o62, %o62, %al1; mul.f32 %o63, %o63, %al1;

    // Zero-shuffle Inline Inverse RoPE ONLY when warp == 3 (dims 448..511) AND d_inv_cos != 0!
    setp.eq.u32 %p6, %r24, 3;
    setp.ne.u64 %p7, %rd18, 0;
    and.pred %p6, %p6, %p7;
    @!%p6 bra L_MTC_STORE_TAIL;

    add.u32 %r19, %r10, %r15;     // pos = base_pos + m
    shl.b32 %r19, %r19, 5;        // pos * 32
    add.u32 %r19, %r19, %r26;     // pos * 32 + t
    cvt.u64.u32 %rd21, %r19; shl.b64 %rd21, %rd21, 2;
    add.u64 %rd22, %rd18, %rd21;  // &cos[pos, t]
    add.u64 %rd23, %rd19, %rd21;  // &sin[pos, t]

    ld.global.nc.f32 %f0, [%rd22 +   0]; ld.global.nc.f32 %f1, [%rd23 +   0]; neg.f32 %f2, %f1;
    mul.f32 %f4, %o32, %f0; fma.rn.f32 %f4, %o33, %f1, %f4; mul.f32 %f5, %o33, %f0; fma.rn.f32 %f5, %o32, %f2, %f5; mov.f32 %o32, %f4; mov.f32 %o33, %f5;
    mul.f32 %f4, %o34, %f0; fma.rn.f32 %f4, %o35, %f1, %f4; mul.f32 %f5, %o35, %f0; fma.rn.f32 %f5, %o34, %f2, %f5; mov.f32 %o34, %f4; mov.f32 %o35, %f5;
    ld.global.nc.f32 %f0, [%rd22 +  16]; ld.global.nc.f32 %f1, [%rd23 +  16]; neg.f32 %f2, %f1;
    mul.f32 %f4, %o36, %f0; fma.rn.f32 %f4, %o37, %f1, %f4; mul.f32 %f5, %o37, %f0; fma.rn.f32 %f5, %o36, %f2, %f5; mov.f32 %o36, %f4; mov.f32 %o37, %f5;
    mul.f32 %f4, %o38, %f0; fma.rn.f32 %f4, %o39, %f1, %f4; mul.f32 %f5, %o39, %f0; fma.rn.f32 %f5, %o38, %f2, %f5; mov.f32 %o38, %f4; mov.f32 %o39, %f5;
    ld.global.nc.f32 %f0, [%rd22 +  32]; ld.global.nc.f32 %f1, [%rd23 +  32]; neg.f32 %f2, %f1;
    mul.f32 %f4, %o40, %f0; fma.rn.f32 %f4, %o41, %f1, %f4; mul.f32 %f5, %o41, %f0; fma.rn.f32 %f5, %o40, %f2, %f5; mov.f32 %o40, %f4; mov.f32 %o41, %f5;
    mul.f32 %f4, %o42, %f0; fma.rn.f32 %f4, %o43, %f1, %f4; mul.f32 %f5, %o43, %f0; fma.rn.f32 %f5, %o42, %f2, %f5; mov.f32 %o42, %f4; mov.f32 %o43, %f5;
    ld.global.nc.f32 %f0, [%rd22 +  48]; ld.global.nc.f32 %f1, [%rd23 +  48]; neg.f32 %f2, %f1;
    mul.f32 %f4, %o44, %f0; fma.rn.f32 %f4, %o45, %f1, %f4; mul.f32 %f5, %o45, %f0; fma.rn.f32 %f5, %o44, %f2, %f5; mov.f32 %o44, %f4; mov.f32 %o45, %f5;
    mul.f32 %f4, %o46, %f0; fma.rn.f32 %f4, %o47, %f1, %f4; mul.f32 %f5, %o47, %f0; fma.rn.f32 %f5, %o46, %f2, %f5; mov.f32 %o46, %f4; mov.f32 %o47, %f5;
    ld.global.nc.f32 %f0, [%rd22 +  64]; ld.global.nc.f32 %f1, [%rd23 +  64]; neg.f32 %f2, %f1;
    mul.f32 %f4, %o48, %f0; fma.rn.f32 %f4, %o49, %f1, %f4; mul.f32 %f5, %o49, %f0; fma.rn.f32 %f5, %o48, %f2, %f5; mov.f32 %o48, %f4; mov.f32 %o49, %f5;
    mul.f32 %f4, %o50, %f0; fma.rn.f32 %f4, %o51, %f1, %f4; mul.f32 %f5, %o51, %f0; fma.rn.f32 %f5, %o50, %f2, %f5; mov.f32 %o50, %f4; mov.f32 %o51, %f5;
    ld.global.nc.f32 %f0, [%rd22 +  80]; ld.global.nc.f32 %f1, [%rd23 +  80]; neg.f32 %f2, %f1;
    mul.f32 %f4, %o52, %f0; fma.rn.f32 %f4, %o53, %f1, %f4; mul.f32 %f5, %o53, %f0; fma.rn.f32 %f5, %o52, %f2, %f5; mov.f32 %o52, %f4; mov.f32 %o53, %f5;
    mul.f32 %f4, %o54, %f0; fma.rn.f32 %f4, %o55, %f1, %f4; mul.f32 %f5, %o55, %f0; fma.rn.f32 %f5, %o54, %f2, %f5; mov.f32 %o54, %f4; mov.f32 %o55, %f5;
    ld.global.nc.f32 %f0, [%rd22 +  96]; ld.global.nc.f32 %f1, [%rd23 +  96]; neg.f32 %f2, %f1;
    mul.f32 %f4, %o56, %f0; fma.rn.f32 %f4, %o57, %f1, %f4; mul.f32 %f5, %o57, %f0; fma.rn.f32 %f5, %o56, %f2, %f5; mov.f32 %o56, %f4; mov.f32 %o57, %f5;
    mul.f32 %f4, %o58, %f0; fma.rn.f32 %f4, %o59, %f1, %f4; mul.f32 %f5, %o59, %f0; fma.rn.f32 %f5, %o58, %f2, %f5; mov.f32 %o58, %f4; mov.f32 %o59, %f5;
    ld.global.nc.f32 %f0, [%rd22 + 112]; ld.global.nc.f32 %f1, [%rd23 + 112]; neg.f32 %f2, %f1;
    mul.f32 %f4, %o60, %f0; fma.rn.f32 %f4, %o61, %f1, %f4; mul.f32 %f5, %o61, %f0; fma.rn.f32 %f5, %o60, %f2, %f5; mov.f32 %o60, %f4; mov.f32 %o61, %f5;
    mul.f32 %f4, %o62, %f0; fma.rn.f32 %f4, %o63, %f1, %f4; mul.f32 %f5, %o63, %f0; fma.rn.f32 %f5, %o62, %f2, %f5; mov.f32 %o62, %f4; mov.f32 %o63, %f5;

L_MTC_STORE_TAIL:

    st.global.v2.f32 [%rd8 + 256], {%o32, %o33};
    st.global.v2.f32 [%rd9 + 256], {%o34, %o35};
    st.global.v2.f32 [%rd8 + 288], {%o36, %o37};
    st.global.v2.f32 [%rd9 + 288], {%o38, %o39};
    st.global.v2.f32 [%rd8 + 320], {%o40, %o41};
    st.global.v2.f32 [%rd9 + 320], {%o42, %o43};
    st.global.v2.f32 [%rd8 + 352], {%o44, %o45};
    st.global.v2.f32 [%rd9 + 352], {%o46, %o47};
    st.global.v2.f32 [%rd8 + 384], {%o48, %o49};
    st.global.v2.f32 [%rd9 + 384], {%o50, %o51};
    st.global.v2.f32 [%rd8 + 416], {%o52, %o53};
    st.global.v2.f32 [%rd9 + 416], {%o54, %o55};
    st.global.v2.f32 [%rd8 + 448], {%o56, %o57};
    st.global.v2.f32 [%rd9 + 448], {%o58, %o59};
    st.global.v2.f32 [%rd8 + 480], {%o60, %o61};
    st.global.v2.f32 [%rd9 + 480], {%o62, %o63};
    ret;
}

// ============================================================================
// 53. exl3_mul1_gemm_tc_4nb_f32:
//     v12.1 Zero-Cache-Line-Waste 4-Contiguous-nb Standalone TC GEMM!
//     - 4 warps = 128 threads/CTA (1 KB SMEM, ZERO `s_red`, ZERO `bar.sync 0`!)
//     - 4 contiguous `nb` = EXACT multiple of 128 B cache line for EVERY integer
//       bpw (2=256B, 3=384B, 4=512B, 5=640B, 6=768B) -> 100.0% DRAM efficiency!
//     - 2x CTA count vs 8-nb (`80` CTAs on `out_dim=5120`) -> fills ALL 48 GB10
//       SMs & ALL 36 RTX 5070 SMs with 4x L1 broadcast of `x_rot`!
//     grid = (n_blocks / 4), block = 128.
// ============================================================================
.visible .entry exl3_mul1_gemm_tc_4nb_f32(
    .param .u64 p_trellis,
    .param .u64 p_x_rot,
    .param .u64 p_y_rot,
    .param .u32 p_k_blocks,
    .param .u32 p_n_blocks,
    .param .u32 p_packed_u16,
    .param .u32 p_batch_m
)
{
    .shared .align 16 .u32 s_tile[256];
    .reg .pred %p<6>;
    .reg .u32 %r<48>;
    .reg .u32 %pf<4>;
    .reg .b32 %ma<4>;
    .reg .b32 %mb<2>;
    .reg .b32 %hc<2>;
    .reg .b32 %tp<2>;
    .reg .u64 %rd<24>;
    .reg .f32 %f<8>;
    .reg .f32 %d<4>;

    ld.param.u64 %rd0, [p_trellis];
    ld.param.u64 %rd1, [p_x_rot];
    ld.param.u64 %rd2, [p_y_rot];
    ld.param.u32 %r0,  [p_k_blocks];
    ld.param.u32 %r1,  [p_n_blocks];
    ld.param.u32 %r2,  [p_packed_u16];
    ld.param.u32 %r40, [p_batch_m];

    mov.u32 %r3,  %ctaid.x;       // chunk = 0 .. n_blocks/4 - 1
    mov.u32 %r41, %ctaid.y;       // split_idx = 0 .. split_k - 1
    mov.u32 %r42, %nctaid.y;      // split_k (1, 4, or 8)
    mov.u32 %r4,  %tid.x;
    shr.u32 %r5,  %r4, 5;         // warp_id 0..3
    and.b32 %r6,  %r4, 31;        // lane 0..31

    shl.b32 %r14, %r3, 2;
    add.u32 %r14, %r14, %r5;      // nb = chunk * 4 + warp_id
    setp.ge.u32 %p0, %r14, %r1;
    @%p0 bra L_S4N_EX;

    // Contiguous K-slice [r44 = k_start, r45 = k_end) for this split_idx
    div.u32 %r43, %r0, %r42;      // k_per = k_blocks / split_k
    mul.lo.u32 %r44, %r41, %r43;  // k_start = split_idx * k_per
    add.u32 %r46, %r41, 1;
    setp.eq.u32 %p0, %r46, %r42;
    add.u32 %r45, %r44, %r43;
    selp.u32 %r45, %r0, %r45, %p0;// k_end = (last ? k_blocks : k_start + k_per)

    cvt.u64.u32 %rd16, %r0; shl.b64 %rd16, %rd16, 6; // in_dim * 4
    cvt.u64.u32 %rd17, %r1; shl.b64 %rd17, %rd17, 6; // out_dim * 4

    shr.u32 %r7, %r2, 1;
    shr.u32 %r36, %r7, 2;
    shr.u32 %r8, %r2, 4;

    mov.u64 %rd3, s_tile;
    shl.b32 %r10, %r5, 8;
    cvt.u64.u32 %rd4, %r10;
    add.u64 %rd3, %rd3, %rd4;

    shl.b32 %r19, %r6, 3;
    add.u32 %r19, %r19, 257;
    mul.lo.u32 %r20, %r19, %r8;
    sub.u32 %r20, %r20, 16;
    and.b32 %r21, %r20, 31;
    shr.u32 %r22, %r20, 5;
    setp.ge.u32 %p1, %r22, %r7;
    sub.u32 %r23, %r22, %r7;
    selp.u32 %r22, %r23, %r22, %p1;
    add.u32 %r23, %r22, 1;
    setp.ge.u32 %p1, %r23, %r7;
    selp.u32 %r23, 0, %r23, %p1;
    add.u32 %r24, %r23, 1;
    setp.ge.u32 %p1, %r24, %r7;
    selp.u32 %r24, 0, %r24, %p1;

    cvt.u64.u32 %rd10, %r22; shl.b64 %rd10, %rd10, 2; add.u64 %rd10, %rd3, %rd10;
    cvt.u64.u32 %rd11, %r23; shl.b64 %rd11, %rd11, 2; add.u64 %rd11, %rd3, %rd11;
    cvt.u64.u32 %rd12, %r24; shl.b64 %rd12, %rd12, 2; add.u64 %rd12, %rd3, %rd12;

    mov.b32 %hc0, 0x1eee1eee;
    mov.b32 %hc1, 0xc931c931;

    setp.lt.u32 %p1, %r6, %r36;
    cvt.u64.u32 %rd15, %r6;
    shl.b64 %rd15, %rd15, 4;
    add.u64 %rd8, %rd3, %rd15;

    mul.wide.u32 %rd19, %r1, %r2;
    shl.b64 %rd19, %rd19, 1;      // row_bytes = n_blocks * packed_u16 * 2

    mul.wide.u32 %rd5, %r14, %r2;
    shl.b64 %rd5, %rd5, 1;
    cvt.u64.u32 %rd22, %r44;
    mul.lo.u64 %rd22, %rd22, %rd19;
    add.u64 %rd5, %rd5, %rd22;
    add.u64 %rd5, %rd0, %rd5;
    add.u64 %rd5, %rd5, %rd15;

    shr.u32 %r18, %r6, 2;
    setp.lt.u32 %p5, %r18, %r40;
    and.b32 %r11, %r6, 3;
    shl.b32 %r11, %r11, 1;
    cvt.u64.u32 %rd9, %r11;
    shl.b64 %rd9, %rd9, 2;
    cvt.u64.u32 %rd22, %r44;
    shl.b64 %rd22, %rd22, 6;      // k_start * 16 * 4 = k_start * 64 B
    add.u64 %rd9, %rd9, %rd22;
    cvt.u64.u32 %rd13, %r18;
    mul.lo.u64 %rd13, %rd13, %rd16;
    add.u64 %rd9, %rd9, %rd13;
    add.u64 %rd9, %rd1, %rd9;

    mov.f32 %d0, 0.0; mov.f32 %d1, 0.0; mov.f32 %d2, 0.0; mov.f32 %d3, 0.0;

    mov.u32 %r13, %r44;
    setp.lt.u32 %p0, %r13, %r45;
    @!%p0 bra L_S4N_DONE;

    @%p1 ld.global.nc.v4.u32 {%pf0, %pf1, %pf2, %pf3}, [%rd5];

L_S4N_LOOP:
    bar.warp.sync 0xffffffff;
    @%p1 st.shared.v4.u32 [%rd8], {%pf0, %pf1, %pf2, %pf3};
    bar.warp.sync 0xffffffff;

    add.u32 %r13, %r13, 1;
    setp.lt.u32 %p0, %r13, %r45;
    @!%p0 bra L_S4N_COMP;
    add.u64 %rd5, %rd5, %rd19;
    @%p1 ld.global.nc.v4.u32 {%pf0, %pf1, %pf2, %pf3}, [%rd5];

L_S4N_COMP:
    mov.b32 %mb0, 0;
    mov.b32 %mb1, 0;
    @%p5 ld.global.nc.v2.f32 {%f0, %f1}, [%rd9];
    @%p5 ld.global.nc.v2.f32 {%f2, %f3}, [%rd9 + 32];

    ld.shared.u32 %r25, [%rd10];
    ld.shared.u32 %r26, [%rd11];
    ld.shared.u32 %r27, [%rd12];
    shf.l.clamp.b32 %r28, %r26, %r25, %r21;
    shf.l.clamp.b32 %r29, %r27, %r26, %r21;

    shr.u32 %r30, %r28, 16; mul.lo.u32 %r31, %r30, 0x83DCD12D; dp4a.u32.u32 %r32, %r31, 0x01010101, 0x6400;
    shf.l.clamp.b32 %r28, %r29, %r28, %r8; shl.b32 %r29, %r29, %r8;
    shr.u32 %r30, %r28, 16; mul.lo.u32 %r31, %r30, 0x83DCD12D; dp4a.u32.u32 %r33, %r31, 0x01010101, 0x6400;
    prmt.b32 %tp0, %r32, %r33, 0x5410;
    fma.rn.f16x2 %ma0, %tp0, %hc0, %hc1;

    shf.l.clamp.b32 %r28, %r29, %r28, %r8; shl.b32 %r29, %r29, %r8;
    shr.u32 %r30, %r28, 16; mul.lo.u32 %r31, %r30, 0x83DCD12D; dp4a.u32.u32 %r32, %r31, 0x01010101, 0x6400;
    shf.l.clamp.b32 %r28, %r29, %r28, %r8; shl.b32 %r29, %r29, %r8;
    shr.u32 %r30, %r28, 16; mul.lo.u32 %r31, %r30, 0x83DCD12D; dp4a.u32.u32 %r33, %r31, 0x01010101, 0x6400;
    prmt.b32 %tp1, %r32, %r33, 0x5410;
    fma.rn.f16x2 %ma2, %tp1, %hc0, %hc1;

    shf.l.clamp.b32 %r28, %r29, %r28, %r8; shl.b32 %r29, %r29, %r8;
    shr.u32 %r30, %r28, 16; mul.lo.u32 %r31, %r30, 0x83DCD12D; dp4a.u32.u32 %r32, %r31, 0x01010101, 0x6400;
    shf.l.clamp.b32 %r28, %r29, %r28, %r8; shl.b32 %r29, %r29, %r8;
    shr.u32 %r30, %r28, 16; mul.lo.u32 %r31, %r30, 0x83DCD12D; dp4a.u32.u32 %r33, %r31, 0x01010101, 0x6400;
    prmt.b32 %tp0, %r32, %r33, 0x5410;
    fma.rn.f16x2 %ma1, %tp0, %hc0, %hc1;

    shf.l.clamp.b32 %r28, %r29, %r28, %r8; shl.b32 %r29, %r29, %r8;
    shr.u32 %r30, %r28, 16; mul.lo.u32 %r31, %r30, 0x83DCD12D; dp4a.u32.u32 %r32, %r31, 0x01010101, 0x6400;
    shf.l.clamp.b32 %r28, %r29, %r28, %r8;
    shr.u32 %r30, %r28, 16; mul.lo.u32 %r31, %r30, 0x83DCD12D; dp4a.u32.u32 %r33, %r31, 0x01010101, 0x6400;
    prmt.b32 %tp1, %r32, %r33, 0x5410;
    fma.rn.f16x2 %ma3, %tp1, %hc0, %hc1;

    @%p5 cvt.rn.f16x2.f32 %mb0, %f1, %f0;
    @%p5 cvt.rn.f16x2.f32 %mb1, %f3, %f2;

    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32
        {%d0, %d1, %d2, %d3},
        {%ma0, %ma1, %ma2, %ma3},
        {%mb0, %mb1},
        {%d0, %d1, %d2, %d3};

    add.u64 %rd9, %rd9, 64;
    @%p0 bra L_S4N_LOOP;

L_S4N_DONE:
    shl.b32 %r35, %r14, 4;
    add.u32 %r35, %r35, %r18;
    cvt.u64.u32 %rd20, %r35; shl.b64 %rd20, %rd20, 2;
    cvt.u64.u32 %rd21, %r11; mul.lo.u64 %rd21, %rd21, %rd17;
    add.u64 %rd20, %rd20, %rd21;
    // Split-K output slice offset: split_idx * (batch_m * out_dim * 4)
    mul.wide.u32 %rd22, %r41, %r40;
    mul.lo.u64 %rd22, %rd22, %rd17;
    add.u64 %rd20, %rd20, %rd22;
    add.u64 %rd20, %rd2, %rd20;

    setp.lt.u32 %p1, %r11, %r40;
    @%p1 st.global.f32 [%rd20 +  0], %d0;
    @%p1 st.global.f32 [%rd20 + 32], %d2;

    add.u32 %r38, %r11, 1;
    setp.lt.u32 %p2, %r38, %r40;
    add.u64 %rd20, %rd20, %rd17;
    @%p2 st.global.f32 [%rd20 +  0], %d1;
    @%p2 st.global.f32 [%rd20 + 32], %d3;

L_S4N_EX:
    ret;
}

// ============================================================================
// 54. reduce_splitk_inplace_f32:
//     v12.1 Zero-Atomic Deterministic Split-K Reduction (`split_k` slices of
//     `n_elems` floats stored contiguously in `d_buf`, summed in-place into
//     slice 0 via vectorized `v4.f32` loads/stores!).
//     grid = (n_elems / 4 + 255) / 256, block = 256.
// ============================================================================
.visible .entry reduce_splitk_inplace_f32(
    .param .u64 p_buf,
    .param .u32 p_n_elems,
    .param .u32 p_split_k
)
{
    .reg .pred %p<2>;
    .reg .u32 %r<6>;
    .reg .u64 %rd<5>;
    .reg .f32 %f<8>;

    ld.param.u64 %rd0, [p_buf];
    ld.param.u32 %r0,  [p_n_elems];
    ld.param.u32 %r1,  [p_split_k];

    mov.u32 %r2, %ctaid.x;
    mov.u32 %r3, %tid.x;
    mad.lo.u32 %r2, %r2, 256, %r3;
    shl.b32 %r2, %r2, 2;          // elem = idx * 4
    setp.ge.u32 %p0, %r2, %r0;
    @%p0 bra L_RSK_EX;

    cvt.u64.u32 %rd1, %r2; shl.b64 %rd1, %rd1, 2;
    add.u64 %rd2, %rd0, %rd1;     // dst = buf + elem*4
    cvt.u64.u32 %rd3, %r0; shl.b64 %rd3, %rd3, 2; // slice_bytes = n_elems * 4

    ld.global.v4.f32 {%f0, %f1, %f2, %f3}, [%rd2];
    mov.u32 %r4, 1;
    add.u64 %rd4, %rd2, %rd3;
L_RSK_LOOP:
    setp.ge.u32 %p0, %r4, %r1;
    @%p0 bra L_RSK_DONE;
    ld.global.nc.v4.f32 {%f4, %f5, %f6, %f7}, [%rd4];
    add.f32 %f0, %f0, %f4;
    add.f32 %f1, %f1, %f5;
    add.f32 %f2, %f2, %f6;
    add.f32 %f3, %f3, %f7;
    add.u64 %rd4, %rd4, %rd3;
    add.u32 %r4, %r4, 1;
    bra L_RSK_LOOP;
L_RSK_DONE:
    st.global.v4.f32 [%rd2], {%f0, %f1, %f2, %f3};
L_RSK_EX:
    ret;
}

// ============================================================================
// 55. vec_add_inplace_f32:
//     v13.0 Vectorized FP32 In-Place Accumulate (`dst[i] += src[i]`, v4.f32)
//     for 2x DGX Spark EP=2 remote partial-sum merge (~2 us for 120 KB!).
//     grid = (n_elems / 4 + 255) / 256, block = 256.
// ============================================================================
.visible .entry vec_add_inplace_f32(
    .param .u64 p_dst,
    .param .u64 p_src,
    .param .u32 p_n_elems
)
{
    .reg .pred %p<2>;
    .reg .u32 %r<4>;
    .reg .u64 %rd<5>;
    .reg .f32 %f<8>;

    ld.param.u64 %rd0, [p_dst];
    ld.param.u64 %rd1, [p_src];
    ld.param.u32 %r0,  [p_n_elems];

    mov.u32 %r1, %ctaid.x;
    mov.u32 %r2, %tid.x;
    mad.lo.u32 %r1, %r1, 256, %r2;
    shl.b32 %r1, %r1, 2;
    setp.ge.u32 %p0, %r1, %r0;
    @%p0 bra L_VAI_EX;

    cvt.u64.u32 %rd2, %r1; shl.b64 %rd2, %rd2, 2;
    add.u64 %rd3, %rd0, %rd2;
    add.u64 %rd4, %rd1, %rd2;
    ld.global.v4.f32    {%f0, %f1, %f2, %f3}, [%rd3];
    ld.global.nc.v4.f32 {%f4, %f5, %f6, %f7}, [%rd4];
    add.f32 %f0, %f0, %f4;
    add.f32 %f1, %f1, %f5;
    add.f32 %f2, %f2, %f6;
    add.f32 %f3, %f3, %f7;
    st.global.v4.f32 [%rd3], {%f0, %f1, %f2, %f3};
L_VAI_EX:
    ret;
}
"#;
