//! High-Bandwidth Portable `sm_80+` Native GGUF v2 PTX 8.0 Kernels for
//! `Qwen4Engine` / `Egzakta/Kvark-Sparkle-2.2-35B-A3B-GGUF` (`v1.13.0`).
//!
//! Pure ASCII PTX 8.0 (`.target sm_80` portable across Ampere/Ada/Hopper/Blackwell `sm_80..sm_121`,
//! `0` bare f32 ops, `<= 5,184 B` static SMEM, `0 B` dynamic SMEM, `0` global atomics, `0` register
//! spills, 100% CUDA-Graph capturable, `0-ULP` batch-invariant `M=1 == M=4 == M=8 == M=64`, and
//! `0-ULP` placement-invariant `d_slab == d_exp_ptrs`):
//! 1. `q4_gguf_quantize_x_q8_1_f32`         - Per-token `Q8_1` SoA quantizer (`qx[m, K]` i8 + `meta[m, K/32]` f32x2)
//! 2. `q4_gguf_gemm_q8_0_soa_m1_dp4a_f32`   - Ultra-lean `M=1` Split-`Q8_0` `v4.u32` + `dp4a.s32.s32` + Split-K
//! 3. `q4_gguf_gemm_q8_0_soa_m4_dp4a_f32`   - `M_TILE=4` Split-`Q8_0` `v4.u32` + `dp4a.s32.s32` + Split-K (`0-ULP` == `m1`)
//! 4. `q4_gguf_sk_reduce_f32`               - Canonical ascending `sk=0..SK-1` Split-K reduction + scale/accum
//! 5. `q4_gguf_moe_up_swiglu_v2_dp4a_f32`   - 4-row/CTA (`1,024` CTAs) SMEM `x_q8` fused `gate`/`up` + SwiGLU (`Q8_0_SOA`/`Q4_K`/`Q5_K`/`Q6_K`)
//! 6. `q4_gguf_moe_down_reduce_v2_dp4a_f32` - 8-warp parallel-expert (`1,024` CTAs) `down_proj` + canonical `0..7` SMEM reduction
//! 7. `q4_gguf_gemm_kquant_dp4a_f32`        - Dense `Q4_K`/`Q5_K`/`Q6_K` `dp4a` + SMEM `x_q8` + Split-K (accelerates `blk.40` MTP `Q5_K`!)
//!
//! Formally verified in `proofs/qwen4_sparkle22_gguf_v2_roofline_and_0ulp.lean`.

pub fn source_lf_bytes() -> Vec<u8> {
    PTX_QWEN4_GGUF_V2
        .as_bytes()
        .iter()
        .copied()
        .filter(|&b| b != b'\r')
        .collect()
}

pub const PTX_QWEN4_GGUF_V2: &str = r#"
.version 8.0
.target sm_80
.address_size 64

// ============================================================================
// 1. q4_gguf_quantize_x_q8_1_f32
//    Grid: (k / 32, m, 1), Block: (32, 1, 1)
//    Token-independent Q8_1 SoA quantization:
//      qx[t, b*32 + l] = clamp(rni(x * 127 / amax), -127, 127) (packed u32)
//      meta[t, b]      = (dx = amax / 127.0, sum_x = dx * sum(qx))
//    0 B SMEM, 0-ULP M=1 == M=64!
// ============================================================================
.visible .entry q4_gguf_quantize_x_q8_1_f32(
    .param .u64 p_x,
    .param .u64 p_qx,
    .param .u64 p_meta,
    .param .u32 p_m,
    .param .u32 p_k
) {
    .reg .pred %p<4>;
    .reg .s32 %rs<4>;
    .reg .u32 %r<16>;
    .reg .u64 %rd<10>;
    .reg .f32 %f<10>;

    ld.param.u64 %rd0, [p_x];
    ld.param.u64 %rd1, [p_qx];
    ld.param.u64 %rd2, [p_meta];
    ld.param.u32 %r0, [p_m];
    ld.param.u32 %r1, [p_k];

    mov.u32 %r2, %ctaid.y;          // t
    setp.ge.u32 %p0, %r2, %r0;
    @%p0 bra L_QX_EXIT;

    mov.u32 %r3, %ctaid.x;          // b in 0..nb-1
    shr.u32 %r4, %r1, 5;            // nb = k / 32
    setp.ge.u32 %p1, %r3, %r4;
    @%p1 bra L_QX_EXIT;

    mov.u32 %r5, %tid.x;            // lane 0..31
    mul.lo.u32 %r6, %r2, %r1;       // t * k
    shl.b32 %r7, %r3, 5;            // b * 32
    add.u32 %r6, %r6, %r7;
    add.u32 %r8, %r6, %r5;          // t * k + b * 32 + lane

    cvt.u64.u32 %rd3, %r8;
    shl.b64 %rd4, %rd3, 2;
    add.u64 %rd4, %rd0, %rd4;
    ld.global.nc.f32 %f0, [%rd4];   // v

    abs.f32 %f1, %f0;
    shfl.sync.bfly.b32 %f2, %f1, 16, 0x1f, 0xffffffff; max.f32 %f1, %f1, %f2;
    shfl.sync.bfly.b32 %f2, %f1,  8, 0x1f, 0xffffffff; max.f32 %f1, %f1, %f2;
    shfl.sync.bfly.b32 %f2, %f1,  4, 0x1f, 0xffffffff; max.f32 %f1, %f1, %f2;
    shfl.sync.bfly.b32 %f2, %f1,  2, 0x1f, 0xffffffff; max.f32 %f1, %f1, %f2;
    shfl.sync.bfly.b32 %f2, %f1,  1, 0x1f, 0xffffffff; max.f32 %f1, %f1, %f2; // amax

    div.rn.f32 %f3, %f1, 0f42FE0000;            // dx = amax / 127.0
    setp.gt.f32 %p2, %f1, 0f00000000;
    div.rn.f32 %f4, 0f42FE0000, %f1;
    selp.f32 %f4, %f4, 0f00000000, %p2;         // inv_dx

    mul.rn.f32 %f5, %f0, %f4;
    cvt.rni.s32.f32 %rs0, %f5;
    min.s32 %rs0, %rs0, 127;
    max.s32 %rs0, %rs0, -127;                   // qi in [-127, 127]

    // Sum qi across warp for sum_x = dx * sum(qi)
    mov.s32 %rs1, %rs0;
    shfl.sync.bfly.b32 %rs2, %rs1, 16, 0x1f, 0xffffffff; add.s32 %rs1, %rs1, %rs2;
    shfl.sync.bfly.b32 %rs2, %rs1,  8, 0x1f, 0xffffffff; add.s32 %rs1, %rs1, %rs2;
    shfl.sync.bfly.b32 %rs2, %rs1,  4, 0x1f, 0xffffffff; add.s32 %rs1, %rs1, %rs2;
    shfl.sync.bfly.b32 %rs2, %rs1,  2, 0x1f, 0xffffffff; add.s32 %rs1, %rs1, %rs2;
    shfl.sync.bfly.b32 %rs2, %rs1,  1, 0x1f, 0xffffffff; add.s32 %rs1, %rs1, %rs2;

    // Pack 4 adjacent i8 lanes into 1 coalesced u32 store
    and.b32 %r9, %rs0, 255;
    shfl.sync.down.b32 %r10, %r9, 1, 0x1f, 0xffffffff;
    shfl.sync.down.b32 %r11, %r9, 2, 0x1f, 0xffffffff;
    shfl.sync.down.b32 %r12, %r9, 3, 0x1f, 0xffffffff;
    and.b32 %r13, %r5, 3;
    setp.eq.u32 %p3, %r13, 0;
    @!%p3 bra L_QX_META;
    shl.b32 %r10, %r10, 8;
    shl.b32 %r11, %r11, 16;
    shl.b32 %r12, %r12, 24;
    or.b32 %r14, %r9, %r10;
    or.b32 %r14, %r14, %r11;
    or.b32 %r14, %r14, %r12;
    add.u64 %rd5, %rd1, %rd3;                   // &qx[t*k + b*32 + lane] (4B aligned!)
    st.global.u32 [%rd5], %r14;

L_QX_META:
    setp.ne.u32 %p3, %r5, 0;
    @%p3 bra L_QX_EXIT;
    cvt.rn.f32.s32 %f6, %rs1;
    mul.rn.f32 %f7, %f3, %f6;                   // sum_x = dx * sum(qi)
    mul.lo.u32 %r15, %r2, %r4;
    add.u32 %r15, %r15, %r3;                    // t * nb + b
    mul.wide.u32 %rd6, %r15, 8;
    add.u64 %rd6, %rd2, %rd6;
    st.global.v2.f32 [%rd6], {%f3, %f7};

L_QX_EXIT:
    ret;
}

// ============================================================================
// 2. q4_gguf_gemm_q8_0_soa_m1_dp4a_f32
//    Grid: (ceil(n / 4), 1, sk), Block: (128, 1, 1)
//    Ultra-lean M=1 Q8_0_SOA GEMV with 128-bit ld.global.nc.v4.u32 + dp4a.s32.s32,
//    576 B static SMEM, canonical Split-K (sk in {1,2,4,8}), 0-ULP identical to m4!
//    W layout: qs[n, k] (i8) followed immediately by d[n, k/32] (f16).
// ============================================================================
.visible .entry q4_gguf_gemm_q8_0_soa_m1_dp4a_f32(
    .param .u64 p_qx,
    .param .u64 p_meta,
    .param .u64 p_w_soa,
    .param .u64 p_out,
    .param .u64 p_d_scale,
    .param .u32 p_n,
    .param .u32 p_k,
    .param .u32 p_sk,
    .param .u32 p_accum
) {
    .shared .align 16 .u32 s_qx[128];
    .shared .align 16 .f32 s_dx[16];

    .reg .pred %p<8>;
    .reg .b16 %h<2>;
    .reg .s32 %rs<2>;
    .reg .u32 %r<26>;
    .reg .u64 %rd<18>;
    .reg .f32 %f<10>;

    ld.param.u64 %rd0, [p_qx];
    ld.param.u64 %rd1, [p_meta];
    ld.param.u64 %rd2, [p_w_soa];
    ld.param.u64 %rd3, [p_out];
    ld.param.u64 %rd4, [p_d_scale];
    ld.param.u32 %r0, [p_n];
    ld.param.u32 %r1, [p_k];
    ld.param.u32 %r2, [p_sk];
    ld.param.u32 %r3, [p_accum];

    mov.u32 %r4, %tid.x;
    shr.u32 %r5, %r4, 5;            // warp 0..3
    and.b32 %r6, %r4, 31;           // lane 0..31
    mov.u32 %r7, %ctaid.x;
    shl.b32 %r7, %r7, 2;
    add.u32 %r7, %r7, %r5;          // row
    setp.lt.u32 %p0, %r7, %r0;      // row_valid (never early-exit before bar.sync!)

    mov.u32 %r8, %ctaid.z;          // sk_id
    div.u32 %r9, %r1, %r2;          // k_per_split
    mul.lo.u32 %r10, %r8, %r9;      // k_start
    add.u32 %r11, %r10, %r9;        // k_end

    // Base pointers for this warp's row in W_soa:
    //   w_qs = p_w_soa + row * k + k_start + lane * 16
    //   w_d  = p_w_soa + n * k + (row * (k/32) + (k_start/32) + (lane>>1)) * 2
    mul.wide.u32 %rd5, %r0, %r1;
    add.u64 %rd6, %rd2, %rd5;       // d_base = p_w_soa + n * k
    shr.u32 %r12, %r1, 5;           // nb = k / 32
    shr.u32 %r13, %r6, 1;           // blk_local = lane >> 1 (0..15)
    shl.b32 %r14, %r6, 4;           // lane * 16

    mul.wide.u32 %rd7, %r7, %r1;
    cvt.u64.u32 %rd8, %r10;
    add.u64 %rd7, %rd7, %rd8;
    cvt.u64.u32 %rd9, %r14;
    add.u64 %rd7, %rd7, %rd9;
    add.u64 %rd7, %rd2, %rd7;       // rd7 = w_qs_ptr

    mul.lo.u32 %r15, %r7, %r12;
    shr.u32 %r16, %r10, 5;
    add.u32 %r15, %r15, %r16;
    add.u32 %r15, %r15, %r13;
    mul.wide.u32 %rd8, %r15, 2;
    add.u64 %rd8, %rd6, %rd8;       // rd8 = w_d_ptr

    // SMEM read addresses for this lane
    mov.u64 %rd10, s_qx;
    add.u64 %rd10, %rd10, %rd9;     // &s_qx[lane * 4] (16B aligned)
    mov.u64 %rd11, s_dx;
    mul.wide.u32 %rd12, %r13, 4;
    add.u64 %rd11, %rd11, %rd12;    // &s_dx[blk_local]

    // SMEM write addresses for cooperative load
    mov.u64 %rd13, s_qx;
    mul.wide.u32 %rd14, %r4, 4;
    add.u64 %rd13, %rd13, %rd14;    // &s_qx[tid]
    mov.u64 %rd15, s_dx;
    add.u64 %rd15, %rd15, %rd14;    // &s_dx[tid]

    mov.f32 %f0, 0f00000000;
    mov.u32 %r17, %r10;             // k_off = k_start

L_M1_LOOP:
    setp.ge.u32 %p1, %r17, %r11;
    @%p1 bra L_M1_REDUCE;

    // Cooperative load 512B of qx[k_off..k_off+512] into s_qx (1 u32/thread)
    shl.b32 %r18, %r4, 2;
    add.u32 %r18, %r17, %r18;
    setp.lt.u32 %p2, %r18, %r11;
    mov.u32 %r19, 0;
    @%p2 cvt.u64.u32 %rd16, %r18;
    @%p2 add.u64 %rd16, %rd0, %rd16;
    @%p2 ld.global.nc.u32 %r19, [%rd16];
    st.shared.u32 [%rd13], %r19;

    // Cooperative load 16 dx floats into s_dx (threads 0..15)
    setp.lt.u32 %p3, %r4, 16;
    @!%p3 bra L_M1_SYNC;
    shr.u32 %r20, %r17, 5;
    add.u32 %r20, %r20, %r4;
    shr.u32 %r21, %r11, 5;
    setp.lt.u32 %p4, %r20, %r21;
    mov.f32 %f1, 0f00000000;
    @%p4 mul.wide.u32 %rd16, %r20, 8;
    @%p4 add.u64 %rd16, %rd1, %rd16;
    @%p4 ld.global.nc.f32 %f1, [%rd16];
    st.shared.f32 [%rd15], %f1;

L_M1_SYNC:
    bar.sync 0;

    add.u32 %r22, %r17, %r14;       // k_off + lane * 16
    setp.lt.u32 %p5, %r22, %r11;
    and.pred %p5, %p5, %p0;
    @!%p5 bra L_M1_NEXT;

    ld.global.nc.v4.u32 {%r20, %r21, %r22, %r23}, [%rd7];
    ld.global.nc.b16 %h0, [%rd8];
    cvt.f32.f16 %f2, %h0;
    ld.shared.v4.u32 {%r18, %r19, %r24, %r25}, [%rd10];
    ld.shared.f32 %f3, [%rd11];

    mov.s32 %rs0, 0;
    dp4a.s32.s32 %rs0, %r20, %r18, %rs0;
    dp4a.s32.s32 %rs0, %r21, %r19, %rs0;
    dp4a.s32.s32 %rs0, %r22, %r24, %rs0;
    dp4a.s32.s32 %rs0, %r23, %r25, %rs0;
    mul.rn.f32 %f4, %f2, %f3;
    cvt.rn.f32.s32 %f5, %rs0;
    fma.rn.f32 %f0, %f4, %f5, %f0;

L_M1_NEXT:
    bar.sync 0;
    add.u64 %rd7, %rd7, 512;
    add.u64 %rd8, %rd8, 32;
    add.u32 %r17, %r17, 512;
    bra L_M1_LOOP;

L_M1_REDUCE:
    @!%p0 bra L_M1_EXIT;
    shfl.sync.bfly.b32 %f6, %f0, 16, 0x1f, 0xffffffff; add.rn.f32 %f0, %f0, %f6;
    shfl.sync.bfly.b32 %f6, %f0,  8, 0x1f, 0xffffffff; add.rn.f32 %f0, %f0, %f6;
    shfl.sync.bfly.b32 %f6, %f0,  4, 0x1f, 0xffffffff; add.rn.f32 %f0, %f0, %f6;
    shfl.sync.bfly.b32 %f6, %f0,  2, 0x1f, 0xffffffff; add.rn.f32 %f0, %f0, %f6;
    shfl.sync.bfly.b32 %f6, %f0,  1, 0x1f, 0xffffffff; add.rn.f32 %f0, %f0, %f6;

    setp.ne.u32 %p6, %r6, 0;
    @%p6 bra L_M1_EXIT;

    setp.gt.u32 %p7, %r2, 1;
    @!%p7 bra L_M1_DIRECT;
    // Split-K partial store: out[sk_id * n + row]
    mul.lo.u32 %r18, %r8, %r0;
    add.u32 %r18, %r18, %r7;
    mul.wide.u32 %rd17, %r18, 4;
    add.u64 %rd17, %rd3, %rd17;
    st.global.f32 [%rd17], %f0;
    bra L_M1_EXIT;

L_M1_DIRECT:
    mul.wide.u32 %rd17, %r7, 4;
    add.u64 %rd17, %rd3, %rd17;
    setp.ne.u64 %p6, %rd4, 0;
    @!%p6 bra L_M1_NO_SC;
    ld.global.nc.f32 %f7, [%rd4];
    mul.rn.f32 %f0, %f0, %f7;
L_M1_NO_SC:
    setp.ne.u32 %p7, %r3, 0;
    @!%p7 bra L_M1_ST;
    ld.global.f32 %f8, [%rd17];
    add.rn.f32 %f0, %f0, %f8;
L_M1_ST:
    st.global.f32 [%rd17], %f0;

L_M1_EXIT:
    ret;
}

// ============================================================================
// 3. q4_gguf_gemm_q8_0_soa_m4_dp4a_f32
//    Grid: (ceil(n / 4), ceil(m / 4), sk), Block: (128, 1, 1)
//    M_TILE=4 register-blocked Q8_0_SOA dp4a GEMM with 2,304 B SMEM & Split-K.
//    Executes exact same per-token dp4a/fma/shfl tree as m1 -> 0-ULP M=1==M=64!
// ============================================================================
.visible .entry q4_gguf_gemm_q8_0_soa_m4_dp4a_f32(
    .param .u64 p_qx,
    .param .u64 p_meta,
    .param .u64 p_w_soa,
    .param .u64 p_out,
    .param .u64 p_d_scale,
    .param .u32 p_m,
    .param .u32 p_n,
    .param .u32 p_k,
    .param .u32 p_sk,
    .param .u32 p_accum
) {
    .shared .align 16 .u32 s_qx[512];   // 4 * 128 u32 = 2048 B
    .shared .align 16 .f32 s_dx[64];    // 4 * 16 f32  = 256 B

    .reg .pred %p<12>;
    .reg .b16 %h<2>;
    .reg .s32 %rs<2>;
    .reg .u32 %r<32>;
    .reg .u64 %rd<22>;
    .reg .f32 %f<16>;

    ld.param.u64 %rd0, [p_qx];
    ld.param.u64 %rd1, [p_meta];
    ld.param.u64 %rd2, [p_w_soa];
    ld.param.u64 %rd3, [p_out];
    ld.param.u64 %rd4, [p_d_scale];
    ld.param.u32 %r0, [p_m];
    ld.param.u32 %r1, [p_n];
    ld.param.u32 %r2, [p_k];
    ld.param.u32 %r3, [p_sk];

    mov.u32 %r4, %tid.x;
    shr.u32 %r5, %r4, 5;            // warp 0..3
    and.b32 %r6, %r4, 31;           // lane 0..31
    mov.u32 %r7, %ctaid.x;
    shl.b32 %r7, %r7, 2;
    add.u32 %r7, %r7, %r5;          // row
    setp.lt.u32 %p0, %r7, %r1;      // row_valid

    mov.u32 %r8, %ctaid.y;
    shl.b32 %r8, %r8, 2;            // t0 = ctaid.y * 4
    setp.ge.u32 %p1, %r8, %r0;
    @%p1 bra L_M4_EXIT;             // CTA-uniform exit!

    add.u32 %r9,  %r8, 1;
    add.u32 %r10, %r8, 2;
    add.u32 %r11, %r8, 3;
    setp.lt.u32 %p2, %r9,  %r0;     // valid t1
    setp.lt.u32 %p3, %r10, %r0;     // valid t2
    setp.lt.u32 %p4, %r11, %r0;     // valid t3

    mov.u32 %r12, %ctaid.z;         // sk_id
    div.u32 %r13, %r2, %r3;         // k_per_split
    mul.lo.u32 %r14, %r12, %r13;    // k_start
    add.u32 %r15, %r14, %r13;       // k_end

    shr.u32 %r16, %r2, 5;           // nb = k / 32
    shr.u32 %r17, %r6, 1;           // blk_local = lane >> 1
    shl.b32 %r18, %r6, 4;           // lane * 16

    // W pointers
    mul.wide.u32 %rd5, %r1, %r2;
    add.u64 %rd6, %rd2, %rd5;       // d_base = p_w_soa + n * k
    mul.wide.u32 %rd7, %r7, %r2;
    cvt.u64.u32 %rd8, %r14;
    add.u64 %rd7, %rd7, %rd8;
    cvt.u64.u32 %rd9, %r18;
    add.u64 %rd7, %rd7, %rd9;
    add.u64 %rd7, %rd2, %rd7;       // w_qs_ptr

    mul.lo.u32 %r19, %r7, %r16;
    shr.u32 %r20, %r14, 5;
    add.u32 %r19, %r19, %r20;
    add.u32 %r19, %r19, %r17;
    mul.wide.u32 %rd8, %r19, 2;
    add.u64 %rd8, %rd6, %rd8;       // w_d_ptr

    // Global qx / meta row strides & t0 base
    cvt.u64.u32 %rd10, %r2;         // k_bytes for qx
    mul.wide.u32 %rd11, %r16, 8;    // nb * 8 bytes for meta
    mul.wide.u32 %rd12, %r8, %r2;
    add.u64 %rd12, %rd0, %rd12;     // qx_t0_base
    mul.wide.u32 %rd13, %r8, %r16;
    shl.b64 %rd13, %rd13, 3;
    add.u64 %rd13, %rd1, %rd13;     // meta_t0_base

    // SMEM pointers
    mov.u64 %rd14, s_qx;
    add.u64 %rd14, %rd14, %rd9;     // &s_qx[lane*4]
    mov.u64 %rd15, s_dx;
    mul.wide.u32 %rd16, %r17, 4;
    add.u64 %rd15, %rd15, %rd16;    // &s_dx[blk_local]

    mov.u64 %rd17, s_qx;
    mul.wide.u32 %rd18, %r4, 4;
    add.u64 %rd17, %rd17, %rd18;    // &s_qx[tid]
    mov.u64 %rd19, s_dx;
    add.u64 %rd19, %rd19, %rd18;    // &s_dx[tid]

    mov.f32 %f0, 0f00000000;        // acc0
    mov.f32 %f1, 0f00000000;        // acc1
    mov.f32 %f2, 0f00000000;        // acc2
    mov.f32 %f3, 0f00000000;        // acc3
    mov.u32 %r21, %r14;             // k_off = k_start

L_M4_LOOP:
    setp.ge.u32 %p5, %r21, %r15;
    @%p5 bra L_M4_REDUCE;

    // Cooperative SMEM load of qx[t0..t3, k_off..k_off+512]
    shl.b32 %r22, %r4, 2;
    add.u32 %r22, %r21, %r22;
    setp.lt.u32 %p6, %r22, %r15;
    cvt.u64.u32 %rd20, %r22;
    add.u64 %rd20, %rd12, %rd20;    // &qx[t0, k_off + tid*4]

    mov.u32 %r23, 0;
    @%p6 ld.global.nc.u32 %r23, [%rd20];
    st.shared.u32 [%rd17], %r23;

    add.u64 %rd20, %rd20, %rd10;
    and.pred %p7, %p6, %p2;
    mov.u32 %r23, 0;
    @%p7 ld.global.nc.u32 %r23, [%rd20];
    st.shared.u32 [%rd17+512], %r23;

    add.u64 %rd20, %rd20, %rd10;
    and.pred %p7, %p6, %p3;
    mov.u32 %r23, 0;
    @%p7 ld.global.nc.u32 %r23, [%rd20];
    st.shared.u32 [%rd17+1024], %r23;

    add.u64 %rd20, %rd20, %rd10;
    and.pred %p7, %p6, %p4;
    mov.u32 %r23, 0;
    @%p7 ld.global.nc.u32 %r23, [%rd20];
    st.shared.u32 [%rd17+1536], %r23;

    // Cooperative load of dx[t0..t3, b0..b15]
    setp.lt.u32 %p8, %r4, 16;
    @!%p8 bra L_M4_SYNC;
    shr.u32 %r24, %r21, 5;
    add.u32 %r24, %r24, %r4;
    shr.u32 %r25, %r15, 5;
    setp.lt.u32 %p9, %r24, %r25;
    mul.wide.u32 %rd20, %r24, 8;
    add.u64 %rd20, %rd13, %rd20;

    mov.f32 %f4, 0f00000000;
    @%p9 ld.global.nc.f32 %f4, [%rd20];
    st.shared.f32 [%rd19], %f4;

    add.u64 %rd20, %rd20, %rd11;
    and.pred %p7, %p9, %p2;
    mov.f32 %f4, 0f00000000;
    @%p7 ld.global.nc.f32 %f4, [%rd20];
    st.shared.f32 [%rd19+64], %f4;

    add.u64 %rd20, %rd20, %rd11;
    and.pred %p7, %p9, %p3;
    mov.f32 %f4, 0f00000000;
    @%p7 ld.global.nc.f32 %f4, [%rd20];
    st.shared.f32 [%rd19+128], %f4;

    add.u64 %rd20, %rd20, %rd11;
    and.pred %p7, %p9, %p4;
    mov.f32 %f4, 0f00000000;
    @%p7 ld.global.nc.f32 %f4, [%rd20];
    st.shared.f32 [%rd19+192], %f4;

L_M4_SYNC:
    bar.sync 0;

    add.u32 %r22, %r21, %r18;       // k_off + lane*16
    setp.lt.u32 %p6, %r22, %r15;
    and.pred %p6, %p6, %p0;
    @!%p6 bra L_M4_NEXT;

    ld.global.nc.v4.u32 {%r24, %r25, %r26, %r27}, [%rd7];
    ld.global.nc.b16 %h0, [%rd8];
    cvt.f32.f16 %f5, %h0;           // d_w

    // t0
    ld.shared.v4.u32 {%r28, %r29, %r30, %r31}, [%rd14];
    ld.shared.f32 %f6, [%rd15];
    mov.s32 %rs0, 0;
    dp4a.s32.s32 %rs0, %r24, %r28, %rs0;
    dp4a.s32.s32 %rs0, %r25, %r29, %rs0;
    dp4a.s32.s32 %rs0, %r26, %r30, %rs0;
    dp4a.s32.s32 %rs0, %r27, %r31, %rs0;
    mul.rn.f32 %f7, %f5, %f6; cvt.rn.f32.s32 %f8, %rs0; fma.rn.f32 %f0, %f7, %f8, %f0;

    // t1
    @!%p2 bra L_M4_NEXT;
    ld.shared.v4.u32 {%r28, %r29, %r30, %r31}, [%rd14+512];
    ld.shared.f32 %f6, [%rd15+64];
    mov.s32 %rs0, 0;
    dp4a.s32.s32 %rs0, %r24, %r28, %rs0;
    dp4a.s32.s32 %rs0, %r25, %r29, %rs0;
    dp4a.s32.s32 %rs0, %r26, %r30, %rs0;
    dp4a.s32.s32 %rs0, %r27, %r31, %rs0;
    mul.rn.f32 %f7, %f5, %f6; cvt.rn.f32.s32 %f8, %rs0; fma.rn.f32 %f1, %f7, %f8, %f1;

    // t2
    @!%p3 bra L_M4_NEXT;
    ld.shared.v4.u32 {%r28, %r29, %r30, %r31}, [%rd14+1024];
    ld.shared.f32 %f6, [%rd15+128];
    mov.s32 %rs0, 0;
    dp4a.s32.s32 %rs0, %r24, %r28, %rs0;
    dp4a.s32.s32 %rs0, %r25, %r29, %rs0;
    dp4a.s32.s32 %rs0, %r26, %r30, %rs0;
    dp4a.s32.s32 %rs0, %r27, %r31, %rs0;
    mul.rn.f32 %f7, %f5, %f6; cvt.rn.f32.s32 %f8, %rs0; fma.rn.f32 %f2, %f7, %f8, %f2;

    // t3
    @!%p4 bra L_M4_NEXT;
    ld.shared.v4.u32 {%r28, %r29, %r30, %r31}, [%rd14+1536];
    ld.shared.f32 %f6, [%rd15+192];
    mov.s32 %rs0, 0;
    dp4a.s32.s32 %rs0, %r24, %r28, %rs0;
    dp4a.s32.s32 %rs0, %r25, %r29, %rs0;
    dp4a.s32.s32 %rs0, %r26, %r30, %rs0;
    dp4a.s32.s32 %rs0, %r27, %r31, %rs0;
    mul.rn.f32 %f7, %f5, %f6; cvt.rn.f32.s32 %f8, %rs0; fma.rn.f32 %f3, %f7, %f8, %f3;

L_M4_NEXT:
    bar.sync 0;
    add.u64 %rd7, %rd7, 512;
    add.u64 %rd8, %rd8, 32;
    add.u32 %r21, %r21, 512;
    bra L_M4_LOOP;

L_M4_REDUCE:
    @!%p0 bra L_M4_EXIT;
    shfl.sync.bfly.b32 %f9, %f0, 16, 0x1f, 0xffffffff; add.rn.f32 %f0, %f0, %f9;
    shfl.sync.bfly.b32 %f9, %f0,  8, 0x1f, 0xffffffff; add.rn.f32 %f0, %f0, %f9;
    shfl.sync.bfly.b32 %f9, %f0,  4, 0x1f, 0xffffffff; add.rn.f32 %f0, %f0, %f9;
    shfl.sync.bfly.b32 %f9, %f0,  2, 0x1f, 0xffffffff; add.rn.f32 %f0, %f0, %f9;
    shfl.sync.bfly.b32 %f9, %f0,  1, 0x1f, 0xffffffff; add.rn.f32 %f0, %f0, %f9;

    shfl.sync.bfly.b32 %f9, %f1, 16, 0x1f, 0xffffffff; add.rn.f32 %f1, %f1, %f9;
    shfl.sync.bfly.b32 %f9, %f1,  8, 0x1f, 0xffffffff; add.rn.f32 %f1, %f1, %f9;
    shfl.sync.bfly.b32 %f9, %f1,  4, 0x1f, 0xffffffff; add.rn.f32 %f1, %f1, %f9;
    shfl.sync.bfly.b32 %f9, %f1,  2, 0x1f, 0xffffffff; add.rn.f32 %f1, %f1, %f9;
    shfl.sync.bfly.b32 %f9, %f1,  1, 0x1f, 0xffffffff; add.rn.f32 %f1, %f1, %f9;

    shfl.sync.bfly.b32 %f9, %f2, 16, 0x1f, 0xffffffff; add.rn.f32 %f2, %f2, %f9;
    shfl.sync.bfly.b32 %f9, %f2,  8, 0x1f, 0xffffffff; add.rn.f32 %f2, %f2, %f9;
    shfl.sync.bfly.b32 %f9, %f2,  4, 0x1f, 0xffffffff; add.rn.f32 %f2, %f2, %f9;
    shfl.sync.bfly.b32 %f9, %f2,  2, 0x1f, 0xffffffff; add.rn.f32 %f2, %f2, %f9;
    shfl.sync.bfly.b32 %f9, %f2,  1, 0x1f, 0xffffffff; add.rn.f32 %f2, %f2, %f9;

    shfl.sync.bfly.b32 %f9, %f3, 16, 0x1f, 0xffffffff; add.rn.f32 %f3, %f3, %f9;
    shfl.sync.bfly.b32 %f9, %f3,  8, 0x1f, 0xffffffff; add.rn.f32 %f3, %f3, %f9;
    shfl.sync.bfly.b32 %f9, %f3,  4, 0x1f, 0xffffffff; add.rn.f32 %f3, %f3, %f9;
    shfl.sync.bfly.b32 %f9, %f3,  2, 0x1f, 0xffffffff; add.rn.f32 %f3, %f3, %f9;
    shfl.sync.bfly.b32 %f9, %f3,  1, 0x1f, 0xffffffff; add.rn.f32 %f3, %f3, %f9;

    setp.ne.u32 %p6, %r6, 0;
    @%p6 bra L_M4_EXIT;

    mul.wide.u32 %rd18, %r1, 4;     // n_bytes
    setp.gt.u32 %p7, %r3, 1;
    @!%p7 bra L_M4_DIRECT;

    // Split-K partial store: out[(sk_id * m + ti) * n + row]
    mul.lo.u32 %r22, %r12, %r0;
    add.u32 %r22, %r22, %r8;
    mul.wide.u32 %rd19, %r22, %r1;
    cvt.u64.u32 %rd20, %r7;
    add.u64 %rd19, %rd19, %rd20;
    shl.b64 %rd19, %rd19, 2;
    add.u64 %rd19, %rd3, %rd19;
    st.global.f32 [%rd19], %f0;
    @!%p2 bra L_M4_EXIT;
    add.u64 %rd19, %rd19, %rd18; st.global.f32 [%rd19], %f1;
    @!%p3 bra L_M4_EXIT;
    add.u64 %rd19, %rd19, %rd18; st.global.f32 [%rd19], %f2;
    @!%p4 bra L_M4_EXIT;
    add.u64 %rd19, %rd19, %rd18; st.global.f32 [%rd19], %f3;
    bra L_M4_EXIT;

L_M4_DIRECT:
    ld.param.u32 %r23, [p_accum];
    setp.ne.u64 %p8, %rd4, 0;
    setp.ne.u32 %p9, %r23, 0;
    mul.wide.u32 %rd19, %r8, %r1;
    cvt.u64.u32 %rd20, %r7;
    add.u64 %rd19, %rd19, %rd20;
    shl.b64 %rd19, %rd19, 2;
    add.u64 %rd19, %rd3, %rd19;

    @!%p8 bra L_M4_S0;
    mul.wide.u32 %rd21, %r8, 4; add.u64 %rd21, %rd4, %rd21; ld.global.nc.f32 %f10, [%rd21]; mul.rn.f32 %f0, %f0, %f10;
L_M4_S0:
    @!%p9 bra L_M4_W0;
    ld.global.f32 %f11, [%rd19]; add.rn.f32 %f0, %f0, %f11;
L_M4_W0:
    st.global.f32 [%rd19], %f0;

    @!%p2 bra L_M4_EXIT;
    add.u64 %rd19, %rd19, %rd18;
    @!%p8 bra L_M4_S1;
    mul.wide.u32 %rd21, %r9, 4; add.u64 %rd21, %rd4, %rd21; ld.global.nc.f32 %f10, [%rd21]; mul.rn.f32 %f1, %f1, %f10;
L_M4_S1:
    @!%p9 bra L_M4_W1;
    ld.global.f32 %f11, [%rd19]; add.rn.f32 %f1, %f1, %f11;
L_M4_W1:
    st.global.f32 [%rd19], %f1;

    @!%p3 bra L_M4_EXIT;
    add.u64 %rd19, %rd19, %rd18;
    @!%p8 bra L_M4_S2;
    mul.wide.u32 %rd21, %r10, 4; add.u64 %rd21, %rd4, %rd21; ld.global.nc.f32 %f10, [%rd21]; mul.rn.f32 %f2, %f2, %f10;
L_M4_S2:
    @!%p9 bra L_M4_W2;
    ld.global.f32 %f11, [%rd19]; add.rn.f32 %f2, %f2, %f11;
L_M4_W2:
    st.global.f32 [%rd19], %f2;

    @!%p4 bra L_M4_EXIT;
    add.u64 %rd19, %rd19, %rd18;
    @!%p8 bra L_M4_S3;
    mul.wide.u32 %rd21, %r11, 4; add.u64 %rd21, %rd4, %rd21; ld.global.nc.f32 %f10, [%rd21]; mul.rn.f32 %f3, %f3, %f10;
L_M4_S3:
    @!%p9 bra L_M4_W3;
    ld.global.f32 %f11, [%rd19]; add.rn.f32 %f3, %f3, %f11;
L_M4_W3:
    st.global.f32 [%rd19], %f3;

L_M4_EXIT:
    ret;
}

// ============================================================================
// 4. q4_gguf_sk_reduce_f32
//    Grid: (ceil(n / 256), m, 1), Block: (256, 1, 1)
//    Canonical ascending sk = 0..p_sk-1 reduction + optional scale & accum.
// ============================================================================
.visible .entry q4_gguf_sk_reduce_f32(
    .param .u64 p_part,
    .param .u64 p_out,
    .param .u64 p_d_scale,
    .param .u32 p_m,
    .param .u32 p_n,
    .param .u32 p_sk,
    .param .u32 p_accum
) {
    .reg .pred %p<6>;
    .reg .u32 %r<10>;
    .reg .u64 %rd<10>;
    .reg .f32 %f<5>;

    ld.param.u64 %rd0, [p_part];
    ld.param.u64 %rd1, [p_out];
    ld.param.u64 %rd2, [p_d_scale];
    ld.param.u32 %r0, [p_m];
    ld.param.u32 %r1, [p_n];
    ld.param.u32 %r2, [p_sk];
    ld.param.u32 %r3, [p_accum];

    mov.u32 %r4, %ctaid.x;
    shl.b32 %r4, %r4, 8;
    mov.u32 %r5, %tid.x;
    add.u32 %r4, %r4, %r5;          // col
    setp.ge.u32 %p0, %r4, %r1;
    @%p0 bra L_SKR_EXIT;

    mov.u32 %r6, %ctaid.y;          // t
    setp.ge.u32 %p1, %r6, %r0;
    @%p1 bra L_SKR_EXIT;

    mul.wide.u32 %rd3, %r0, %r1;
    shl.b64 %rd3, %rd3, 2;          // split_stride = m * n * 4
    mul.wide.u32 %rd4, %r6, %r1;
    cvt.u64.u32 %rd5, %r4;
    add.u64 %rd4, %rd4, %rd5;
    shl.b64 %rd4, %rd4, 2;          // (t * n + col) * 4
    add.u64 %rd6, %rd0, %rd4;       // part ptr

    mov.f32 %f0, 0f00000000;
    mov.u32 %r7, 0;
L_SKR_LOOP:
    setp.ge.u32 %p2, %r7, %r2;
    @%p2 bra L_SKR_STORE;
    ld.global.nc.f32 %f1, [%rd6];
    add.rn.f32 %f0, %f0, %f1;
    add.u64 %rd6, %rd6, %rd3;
    add.u32 %r7, %r7, 1;
    bra L_SKR_LOOP;

L_SKR_STORE:
    add.u64 %rd7, %rd1, %rd4;
    setp.ne.u64 %p3, %rd2, 0;
    @!%p3 bra L_SKR_NOSC;
    mul.wide.u32 %rd8, %r6, 4;
    add.u64 %rd8, %rd2, %rd8;
    ld.global.nc.f32 %f2, [%rd8];
    mul.rn.f32 %f0, %f0, %f2;
L_SKR_NOSC:
    setp.ne.u32 %p4, %r3, 0;
    @!%p4 bra L_SKR_WR;
    ld.global.f32 %f3, [%rd7];
    add.rn.f32 %f0, %f0, %f3;
L_SKR_WR:
    st.global.f32 [%rd7], %f0;

L_SKR_EXIT:
    ret;
}

// ============================================================================
// 5. q4_gguf_moe_up_swiglu_v2_dp4a_f32
//    Grid: (ceil(i_dim / 4), m * top_k, 1), Block: (128, 1, 1)
//    Loads x_q8[t, 0..h] (h <= 2048) ONCE into 2,560 B SMEM, runs fused gate+up
//    with vectorized dp4a over Q8_0_SOA (8), Q4_K (12), Q5_K (13), Q6_K (14),
//    followed by overflow-free silu(g) * u. 0-ULP BI & d_slab == d_exp_ptrs!
// ============================================================================
.visible .entry q4_gguf_moe_up_swiglu_v2_dp4a_f32(
    .param .u64 p_qx,
    .param .u64 p_meta,
    .param .u64 p_slab,
    .param .u64 p_exp_ptrs,
    .param .u64 p_top_eids,
    .param .u64 p_out_act,
    .param .u32 p_m,
    .param .u32 p_h,
    .param .u32 p_i,
    .param .u32 p_k,
    .param .u64 p_stride,
    .param .u64 p_off_gate,
    .param .u64 p_off_up,
    .param .u32 p_ty_gate,
    .param .u32 p_ty_up
) {
    .shared .align 16 .u32 s_qx[512];    // 2048 B
    .shared .align 16 .f32 s_meta[128];  // 64 * (dx, sum_x) = 512 B

    .reg .pred %p<14>;
    .reg .b16 %h<2>;
    .reg .s32 %rs<6>;
    .reg .u32 %r<44>;
    .reg .u64 %rd<22>;
    .reg .f32 %f<18>;

    ld.param.u64 %rd0, [p_qx];
    ld.param.u64 %rd1, [p_meta];
    ld.param.u64 %rd2, [p_slab];
    ld.param.u64 %rd3, [p_exp_ptrs];
    ld.param.u64 %rd4, [p_top_eids];
    ld.param.u64 %rd5, [p_out_act];
    ld.param.u32 %r0, [p_m];
    ld.param.u32 %r1, [p_h];
    ld.param.u32 %r2, [p_i];
    ld.param.u32 %r3, [p_k];
    ld.param.u64 %rd6, [p_stride];
    ld.param.u64 %rd7, [p_off_gate];
    ld.param.u64 %rd8, [p_off_up];

    mov.u32 %r4, %tid.x;
    shr.u32 %r5, %r4, 5;            // warp 0..3
    and.b32 %r6, %r4, 31;           // lane 0..31
    mov.u32 %r7, %ctaid.x;
    shl.b32 %r7, %r7, 2;
    add.u32 %r7, %r7, %r5;          // row in 0..i_dim-1
    setp.lt.u32 %p0, %r7, %r2;      // row_valid

    mov.u32 %r8, %ctaid.y;          // slot = t * k + ki
    mul.lo.u32 %r9, %r0, %r3;
    setp.ge.u32 %p1, %r8, %r9;
    @%p1 bra L_MUV2_EXIT;           // CTA-uniform

    div.u32 %r10, %r8, %r3;         // t
    mul.wide.u32 %rd9, %r8, 4;
    add.u64 %rd9, %rd4, %rd9;
    ld.global.nc.u32 %r11, [%rd9];  // eid

    // Resolve expert base ptr (CTA-uniform)
    setp.ne.u64 %p2, %rd3, 0;
    @!%p2 bra L_MUV2_SLAB;
    mul.wide.u32 %rd10, %r11, 8;
    add.u64 %rd10, %rd3, %rd10;
    ld.global.nc.u64 %rd11, [%rd10];
    bra L_MUV2_BASE;
L_MUV2_SLAB:
    cvt.u64.u32 %rd10, %r11;
    mul.lo.u64 %rd10, %rd10, %rd6;
    add.u64 %rd11, %rd2, %rd10;
L_MUV2_BASE:
    setp.eq.u64 %p3, %rd11, 0;
    @!%p3 bra L_MUV2_LOADX;
    // Null expert pointer -> write 0.0 safely
    and.pred %p4, %p0, %p3;
    setp.eq.u32 %p5, %r6, 0;
    and.pred %p4, %p4, %p5;
    @!%p4 bra L_MUV2_EXIT;
    mul.wide.u32 %rd12, %r8, %r2;
    cvt.u64.u32 %rd13, %r7;
    add.u64 %rd12, %rd12, %rd13;
    shl.b64 %rd12, %rd12, 2;
    add.u64 %rd12, %rd5, %rd12;
    st.global.f32 [%rd12], 0f00000000;
    bra L_MUV2_EXIT;

L_MUV2_LOADX:
    // Cooperative load of x_q8[t, 0..h] into s_qx (128 threads x 16B = 2048B)
    mul.wide.u32 %rd12, %r10, %r1;
    add.u64 %rd12, %rd0, %rd12;     // qx[t, 0]
    shl.b32 %r12, %r4, 4;           // tid * 16
    setp.lt.u32 %p4, %r12, %r1;
    @!%p4 bra L_MUV2_LDMETA;
    cvt.u64.u32 %rd13, %r12;
    add.u64 %rd14, %rd12, %rd13;
    ld.global.nc.v4.u32 {%r13, %r14, %r15, %r16}, [%rd14];
    mov.u64 %rd15, s_qx;
    add.u64 %rd15, %rd15, %rd13;
    st.shared.v4.u32 [%rd15], {%r13, %r14, %r15, %r16};

L_MUV2_LDMETA:
    shr.u32 %r17, %r1, 5;           // nb_q8 = h / 32 (<= 64)
    setp.lt.u32 %p5, %r4, %r17;
    @!%p5 bra L_MUV2_SYNC;
    mul.lo.u32 %r18, %r10, %r17;
    add.u32 %r18, %r18, %r4;
    mul.wide.u32 %rd13, %r18, 8;
    add.u64 %rd13, %rd1, %rd13;
    ld.global.nc.v2.f32 {%f1, %f2}, [%rd13];
    mov.u64 %rd14, s_meta;
    mul.wide.u32 %rd15, %r4, 8;
    add.u64 %rd14, %rd14, %rd15;
    st.shared.v2.f32 [%rd14], {%f1, %f2};

L_MUV2_SYNC:
    bar.sync 0;
    @!%p0 bra L_MUV2_EXIT;

    mov.u32 %r19, 0;                // pass = 0 (gate), 1 (up)
    mov.f32 %f14, 0f00000000;       // saved gate dot

L_MUV2_PASS:
    setp.eq.u32 %p6, %r19, 0;
    @%p6 ld.param.u32 %r20, [p_ty_gate];
    @!%p6 ld.param.u32 %r20, [p_ty_up];
    selp.u64 %rd12, %rd7, %rd8, %p6;
    add.u64 %rd12, %rd11, %rd12;    // weight matrix base
    mov.f32 %f0, 0f00000000;

    setp.eq.u32 %p7, %r20, 8;
    @%p7 bra L_MUV2_Q8;
    setp.eq.u32 %p8, %r20, 12;
    @%p8 bra L_MUV2_Q4K;
    setp.eq.u32 %p9, %r20, 13;
    @%p9 bra L_MUV2_Q5K;
    setp.eq.u32 %p10, %r20, 14;
    @%p10 bra L_MUV2_Q6K;
    bra L_MUV2_RED;

// --- Q8_0_SOA (qs[i, h] + d[i, h/32]) ---
L_MUV2_Q8:
    mul.wide.u32 %rd13, %r2, %r1;
    add.u64 %rd14, %rd12, %rd13;    // d_base
    shr.u32 %r21, %r6, 1;           // blk_local = lane >> 1
    shl.b32 %r22, %r6, 4;           // lane * 16
    mul.wide.u32 %rd15, %r7, %r1;
    cvt.u64.u32 %rd16, %r22;
    add.u64 %rd15, %rd15, %rd16;
    add.u64 %rd15, %rd12, %rd15;    // w_qs
    mul.lo.u32 %r23, %r7, %r17;
    add.u32 %r23, %r23, %r21;
    mul.wide.u32 %rd17, %r23, 2;
    add.u64 %rd17, %rd14, %rd17;    // w_d
    mov.u64 %rd18, s_qx;
    add.u64 %rd18, %rd18, %rd16;    // &s_qx[lane*4]
    mov.u64 %rd19, s_meta;
    mul.wide.u32 %rd20, %r21, 8;
    add.u64 %rd19, %rd19, %rd20;    // &s_meta[blk_local].dx
    mov.u32 %r24, 0;
L_MUV2_Q8_L:
    setp.ge.u32 %p11, %r24, %r1;
    @%p11 bra L_MUV2_RED;
    add.u32 %r25, %r24, %r22;
    setp.ge.u32 %p12, %r25, %r1;
    @%p12 bra L_MUV2_RED;
    ld.global.nc.v4.u32 {%r26, %r27, %r28, %r29}, [%rd15];
    ld.global.nc.b16 %h0, [%rd17]; cvt.f32.f16 %f1, %h0;
    ld.shared.v4.u32 {%r30, %r31, %r32, %r33}, [%rd18];
    ld.shared.f32 %f2, [%rd19];
    mov.s32 %rs0, 0;
    dp4a.s32.s32 %rs0, %r26, %r30, %rs0;
    dp4a.s32.s32 %rs0, %r27, %r31, %rs0;
    dp4a.s32.s32 %rs0, %r28, %r32, %rs0;
    dp4a.s32.s32 %rs0, %r29, %r33, %rs0;
    mul.rn.f32 %f3, %f1, %f2; cvt.rn.f32.s32 %f4, %rs0; fma.rn.f32 %f0, %f3, %f4, %f0;
    add.u64 %rd15, %rd15, 512;
    add.u64 %rd17, %rd17, 32;
    add.u64 %rd18, %rd18, 512;
    add.u64 %rd19, %rd19, 128;
    add.u32 %r24, %r24, 512;
    bra L_MUV2_Q8_L;

// --- Q4_K dp4a (1 warp = 1 superblock of 256 elems!) ---
L_MUV2_Q4K:
    shr.u32 %r21, %r1, 8;           // nb_k = h / 256
    mul.lo.u32 %r22, %r21, 144;
    mul.wide.u32 %rd13, %r7, %r22;
    add.u64 %rd13, %rd12, %rd13;    // blk_ptr
    shr.u32 %r23, %r6, 2;           // j = lane >> 2 (0..7)
    and.b32 %r24, %r6, 3;           // q = lane & 3 (0..3)
    shr.u32 %r25, %r23, 1;          // c = j >> 1 (0..3)
    and.b32 %r26, %r23, 1;          // sub = j & 1
    shl.b32 %r27, %r25, 5;
    shl.b32 %r28, %r24, 3;
    add.u32 %r27, %r27, %r28;
    add.u32 %r27, %r27, 16;         // qs_off = 16 + c*32 + q*8
    cvt.u64.u32 %rd14, %r27;
    // SMEM pointers for this lane inside superblock:
    // xq_off = (j*32 + q*8) = lane * 8!
    shl.b32 %r28, %r6, 3;
    mov.u64 %rd15, s_qx; cvt.u64.u32 %rd16, %r28; add.u64 %rd15, %rd15, %rd16;
    mov.u64 %rd16, s_meta; mul.wide.u32 %rd17, %r23, 8; add.u64 %rd16, %rd16, %rd17;
    setp.lt.u32 %p11, %r23, 4;      // j < 4
    setp.eq.u32 %p12, %r26, 0;      // sub == 0
    setp.eq.u32 %p13, %r24, 0;      // q == 0 (adds -dmin*mn*sum_x once per sub-block!)
    and.b32 %r29, %r23, 3; shl.b32 %r29, %r29, 3; // shift = (j & 3) * 8
    mov.u32 %r30, 0;                // b = 0..nb_k-1
L_MUV2_Q4K_B:
    setp.ge.u32 %p7, %r30, %r21;
    @%p7 bra L_MUV2_RED;
    ld.global.nc.b16 %h0, [%rd13];   cvt.f32.f16 %f1, %h0; // d
    ld.global.nc.b16 %h1, [%rd13+2]; cvt.f32.f16 %f2, %h1; // dmin
    ld.global.nc.u32 %r31, [%rd13+4];  // s0
    ld.global.nc.u32 %r32, [%rd13+8];  // s1
    ld.global.nc.u32 %r33, [%rd13+12]; // s2
    shr.u32 %r34, %r31, %r29;
    shr.u32 %r35, %r32, %r29;
    @!%p11 bra L_MUV2_Q4K_HI;
    and.b32 %r36, %r34, 63;         // sc
    and.b32 %r37, %r35, 63;         // mn
    bra L_MUV2_Q4K_DO;
L_MUV2_Q4K_HI:
    shr.u32 %r38, %r33, %r29;
    and.b32 %r36, %r38, 15;
    and.b32 %r39, %r34, 192; shr.u32 %r39, %r39, 2; or.b32 %r36, %r36, %r39; // sc
    and.b32 %r37, %r38, 240; shr.u32 %r37, %r37, 4;
    and.b32 %r39, %r35, 192; shr.u32 %r39, %r39, 2; or.b32 %r37, %r37, %r39; // mn
L_MUV2_Q4K_DO:
    add.u64 %rd18, %rd13, %rd14;
    ld.global.nc.v2.u32 {%r38, %r39}, [%rd18];
    @!%p12 shr.u32 %r38, %r38, 4;
    @!%p12 shr.u32 %r39, %r39, 4;
    and.b32 %r38, %r38, 0x0F0F0F0F;
    and.b32 %r39, %r39, 0x0F0F0F0F;
    ld.shared.v2.u32 {%r40, %r41}, [%rd15];
    ld.shared.v2.f32 {%f3, %f4}, [%rd16]; // dx, sum_x
    mov.s32 %rs0, 0;
    dp4a.u32.s32 %rs0, %r38, %r40, %rs0;
    dp4a.u32.s32 %rs0, %r39, %r41, %rs0;
    cvt.rn.f32.u32 %f5, %r36; mul.rn.f32 %f5, %f1, %f5; mul.rn.f32 %f5, %f5, %f3; // d*sc*dx
    cvt.rn.f32.s32 %f6, %rs0;
    fma.rn.f32 %f0, %f5, %f6, %f0;
    @%p13 cvt.rn.f32.u32 %f7, %r37;
    @%p13 mul.rn.f32 %f7, %f2, %f7;
    @%p13 neg.f32 %f7, %f7;
    @%p13 fma.rn.f32 %f0, %f7, %f4, %f0;
    add.u64 %rd13, %rd13, 144;
    add.u64 %rd15, %rd15, 256;
    add.u64 %rd16, %rd16, 64;
    add.u32 %r30, %r30, 1;
    bra L_MUV2_Q4K_B;

// --- Q5_K dp4a (1 warp = 1 superblock of 256 elems!) ---
L_MUV2_Q5K:
    shr.u32 %r21, %r1, 8;
    mul.lo.u32 %r22, %r21, 176;
    mul.wide.u32 %rd13, %r7, %r22;
    add.u64 %rd13, %rd12, %rd13;
    shr.u32 %r23, %r6, 2;           // j = 0..7
    and.b32 %r24, %r6, 3;           // q = 0..3
    shr.u32 %r25, %r23, 1;          // c = 0..3
    and.b32 %r26, %r23, 1;          // sub = 0..1
    shl.b32 %r28, %r24, 3;          // q*8
    add.u32 %r27, %r28, 16;         // qh_off = 16 + q*8
    cvt.u64.u32 %rd19, %r27;
    shl.b32 %r27, %r25, 5; add.u32 %r27, %r27, %r28; add.u32 %r27, %r27, 48; // qs_off = 48 + c*32 + q*8
    cvt.u64.u32 %rd14, %r27;
    shl.b32 %r28, %r6, 3;
    mov.u64 %rd15, s_qx; cvt.u64.u32 %rd16, %r28; add.u64 %rd15, %rd15, %rd16;
    mov.u64 %rd16, s_meta; mul.wide.u32 %rd17, %r23, 8; add.u64 %rd16, %rd16, %rd17;
    setp.lt.u32 %p11, %r23, 4;
    setp.eq.u32 %p12, %r26, 0;
    setp.eq.u32 %p13, %r24, 0;
    and.b32 %r29, %r23, 3; shl.b32 %r29, %r29, 3;
    mov.u32 %r30, 0;
L_MUV2_Q5K_B:
    setp.ge.u32 %p7, %r30, %r21;
    @%p7 bra L_MUV2_RED;
    ld.global.nc.b16 %h0, [%rd13];   cvt.f32.f16 %f1, %h0;
    ld.global.nc.b16 %h1, [%rd13+2]; cvt.f32.f16 %f2, %h1;
    ld.global.nc.u32 %r31, [%rd13+4];
    ld.global.nc.u32 %r32, [%rd13+8];
    ld.global.nc.u32 %r33, [%rd13+12];
    shr.u32 %r34, %r31, %r29;
    shr.u32 %r35, %r32, %r29;
    @!%p11 bra L_MUV2_Q5K_HI;
    and.b32 %r36, %r34, 63;
    and.b32 %r37, %r35, 63;
    bra L_MUV2_Q5K_DO;
L_MUV2_Q5K_HI:
    shr.u32 %r38, %r33, %r29;
    and.b32 %r36, %r38, 15;
    and.b32 %r39, %r34, 192; shr.u32 %r39, %r39, 2; or.b32 %r36, %r36, %r39;
    and.b32 %r37, %r38, 240; shr.u32 %r37, %r37, 4;
    and.b32 %r39, %r35, 192; shr.u32 %r39, %r39, 2; or.b32 %r37, %r37, %r39;
L_MUV2_Q5K_DO:
    add.u64 %rd18, %rd13, %rd14;
    ld.global.nc.v2.u32 {%r38, %r39}, [%rd18]; // qs
    @!%p12 shr.u32 %r38, %r38, 4;
    @!%p12 shr.u32 %r39, %r39, 4;
    and.b32 %r38, %r38, 0x0F0F0F0F;
    and.b32 %r39, %r39, 0x0F0F0F0F;
    add.u64 %rd20, %rd13, %rd19;
    ld.global.nc.v2.u32 {%r42, %r43}, [%rd20]; // qh
    shr.u32 %r42, %r42, %r23; and.b32 %r42, %r42, 0x01010101; shl.b32 %r42, %r42, 4; or.b32 %r38, %r38, %r42;
    shr.u32 %r43, %r43, %r23; and.b32 %r43, %r43, 0x01010101; shl.b32 %r43, %r43, 4; or.b32 %r39, %r39, %r43;
    ld.shared.v2.u32 {%r40, %r41}, [%rd15];
    ld.shared.v2.f32 {%f3, %f4}, [%rd16];
    mov.s32 %rs0, 0;
    dp4a.u32.s32 %rs0, %r38, %r40, %rs0;
    dp4a.u32.s32 %rs0, %r39, %r41, %rs0;
    cvt.rn.f32.u32 %f5, %r36; mul.rn.f32 %f5, %f1, %f5; mul.rn.f32 %f5, %f5, %f3;
    cvt.rn.f32.s32 %f6, %rs0;
    fma.rn.f32 %f0, %f5, %f6, %f0;
    @%p13 cvt.rn.f32.u32 %f7, %r37;
    @%p13 mul.rn.f32 %f7, %f2, %f7;
    @%p13 neg.f32 %f7, %f7;
    @%p13 fma.rn.f32 %f0, %f7, %f4, %f0;
    add.u64 %rd13, %rd13, 176;
    add.u64 %rd15, %rd15, 256;
    add.u64 %rd16, %rd16, 64;
    add.u32 %r30, %r30, 1;
    bra L_MUV2_Q5K_B;

// --- Q6_K dp4a (1 warp = 1 superblock of 256 elems, safe 4B-aligned load!) ---
L_MUV2_Q6K:
    shr.u32 %r21, %r1, 8;
    mul.lo.u32 %r22, %r21, 210;
    mul.wide.u32 %rd13, %r7, %r22;
    add.u64 %rd13, %rd12, %rd13;    // blk_ptr
    shr.u32 %r23, %r6, 1;           // sub = lane >> 1 (0..15)
    and.b32 %r24, %r6, 1;           // p = lane & 1
    shr.u32 %r25, %r23, 3;          // half = 0..1
    shr.u32 %r26, %r23, 1; and.b32 %r26, %r26, 3; // qgrp = 0..3
    and.b32 %r27, %r23, 1;          // is = 0..1
    shl.b32 %r28, %r27, 4; shl.b32 %r29, %r24, 3; add.u32 %r28, %r28, %r29; // l0 = is*16 + p*8
    // ql_off = half*64 + (qgrp&1)*32 + l0
    shl.b32 %r29, %r25, 6; and.b32 %r30, %r26, 1; shl.b32 %r30, %r30, 5; add.u32 %r29, %r29, %r30; add.u32 %r29, %r29, %r28;
    cvt.u64.u32 %rd14, %r29;        // ql_off
    // qh_off = 128 + half*32 + l0
    shl.b32 %r29, %r25, 5; add.u32 %r29, %r29, %r28; add.u32 %r29, %r29, 128;
    cvt.u64.u32 %rd19, %r29;        // qh_off
    // sc_off = 192 + half*8 + is + qgrp*2
    shl.b32 %r29, %r25, 3; add.u32 %r29, %r29, %r27; shl.b32 %r30, %r26, 1; add.u32 %r29, %r29, %r30; add.u32 %r29, %r29, 192;
    cvt.u64.u32 %rd20, %r29;        // sc_off
    // x_off = half*128 + qgrp*32 + l0 = lane * 8!
    shl.b32 %r29, %r6, 3;
    mov.u64 %rd15, s_qx; cvt.u64.u32 %rd16, %r29; add.u64 %rd15, %rd15, %rd16;
    shr.u32 %r29, %r23, 1;          // sub >> 1 (0..7)
    mov.u64 %rd16, s_meta; mul.wide.u32 %rd17, %r29, 8; add.u64 %rd16, %rd16, %rd17;
    setp.lt.u32 %p11, %r26, 2;      // qgrp < 2
    shl.b32 %r31, %r26, 1;          // sh = 2 * qgrp
    mov.u32 %r30, 0;
L_MUV2_Q6K_B:
    setp.ge.u32 %p7, %r30, %r21;
    @%p7 bra L_MUV2_RED;
    ld.global.nc.b16 %h0, [%rd13+208]; cvt.f32.f16 %f1, %h0; // d
    add.u64 %rd18, %rd13, %rd20;
    ld.global.nc.s8 %rs1, [%rd18]; cvt.rn.f32.s32 %f2, %rs1; // sc

    // Safe 4B-aligned load of ql[0..7]
    add.u64 %rd18, %rd13, %rd14;
    and.b64 %rd21, %rd18, 2; setp.ne.u64 %p12, %rd21, 0;
    and.b64 %rd18, %rd18, 0xfffffffffffffffc;
    ld.global.nc.u32 %r32, [%rd18];
    ld.global.nc.u32 %r33, [%rd18+4];
    @%p12 ld.global.nc.u32 %r34, [%rd18+8];
    @%p12 shf.r.wrap.b32 %r32, %r32, %r33, 16;
    @%p12 shf.r.wrap.b32 %r33, %r33, %r34, 16;
    @!%p11 shr.u32 %r32, %r32, 4;
    @!%p11 shr.u32 %r33, %r33, 4;
    and.b32 %r32, %r32, 0x0F0F0F0F;
    and.b32 %r33, %r33, 0x0F0F0F0F;

    // Safe 4B-aligned load of qh[0..7]
    add.u64 %rd18, %rd13, %rd19;
    and.b64 %rd18, %rd18, 0xfffffffffffffffc;
    ld.global.nc.u32 %r35, [%rd18];
    ld.global.nc.u32 %r36, [%rd18+4];
    @%p12 ld.global.nc.u32 %r37, [%rd18+8];
    @%p12 shf.r.wrap.b32 %r35, %r35, %r36, 16;
    @%p12 shf.r.wrap.b32 %r36, %r36, %r37, 16;
    shr.u32 %r35, %r35, %r31; and.b32 %r35, %r35, 0x03030303; shl.b32 %r35, %r35, 4; or.b32 %r32, %r32, %r35;
    shr.u32 %r36, %r36, %r31; and.b32 %r36, %r36, 0x03030303; shl.b32 %r36, %r36, 4; or.b32 %r33, %r33, %r36;

    ld.shared.v2.u32 {%r38, %r39}, [%rd15];
    ld.shared.f32 %f3, [%rd16];     // dx
    mov.s32 %rs0, 0;
    dp4a.u32.s32 %rs0, %r32, %r38, %rs0;
    dp4a.u32.s32 %rs0, %r33, %r39, %rs0;
    mov.s32 %rs2, 0;
    dp4a.u32.s32 %rs2, 0x01010101, %r38, %rs2;
    dp4a.u32.s32 %rs2, 0x01010101, %r39, %rs2;
    mad.lo.s32 %rs0, %rs2, -32, %rs0;
    mul.rn.f32 %f4, %f1, %f2; mul.rn.f32 %f4, %f4, %f3; // d*sc*dx
    cvt.rn.f32.s32 %f5, %rs0;
    fma.rn.f32 %f0, %f4, %f5, %f0;

    add.u64 %rd13, %rd13, 210;
    add.u64 %rd15, %rd15, 256;
    add.u64 %rd16, %rd16, 64;
    add.u32 %r30, %r30, 1;
    bra L_MUV2_Q6K_B;

L_MUV2_RED:
    shfl.sync.bfly.b32 %f11, %f0, 16, 0x1f, 0xffffffff; add.rn.f32 %f0, %f0, %f11;
    shfl.sync.bfly.b32 %f11, %f0,  8, 0x1f, 0xffffffff; add.rn.f32 %f0, %f0, %f11;
    shfl.sync.bfly.b32 %f11, %f0,  4, 0x1f, 0xffffffff; add.rn.f32 %f0, %f0, %f11;
    shfl.sync.bfly.b32 %f11, %f0,  2, 0x1f, 0xffffffff; add.rn.f32 %f0, %f0, %f11;
    shfl.sync.bfly.b32 %f11, %f0,  1, 0x1f, 0xffffffff; add.rn.f32 %f0, %f0, %f11;

    setp.eq.u32 %p11, %r19, 0;
    @%p11 mov.f32 %f14, %f0;
    add.u32 %r19, %r19, 1;
    setp.lt.u32 %p11, %r19, 2;
    @%p11 bra L_MUV2_PASS;

    setp.ne.u32 %p11, %r6, 0;
    @%p11 bra L_MUV2_EXIT;
    abs.f32 %f12, %f14;
    mul.rn.f32 %f12, %f12, 0fBFB8AA3B;
    ex2.approx.f32 %f12, %f12;
    add.rn.f32 %f13, 0f3F800000, %f12;
    setp.ge.f32 %p11, %f14, 0f00000000;
    selp.f32 %f15, 0f3F800000, %f12, %p11;
    div.rn.f32 %f15, %f15, %f13;
    mul.rn.f32 %f16, %f14, %f15;
    mul.rn.f32 %f17, %f16, %f0;

    mul.wide.u32 %rd17, %r8, %r2;
    cvt.u64.u32 %rd16, %r7;
    add.u64 %rd17, %rd17, %rd16;
    shl.b64 %rd17, %rd17, 2;
    add.u64 %rd17, %rd5, %rd17;
    st.global.f32 [%rd17], %f17;

L_MUV2_EXIT:
    ret;
}

// ============================================================================
// 6. q4_gguf_moe_down_reduce_v2_dp4a_f32
//    Grid: (ceil(h / 2), m, 1), Block: (256, 1, 1)
//    8 warps/CTA = 1 warp per active expert ki = 0..7 IN PARALLEL!
//    Computes 2 output rows/CTA (`1,024` CTAs on H=2048 -> 100% SM saturation!),
//    loads act_q8[t*8+ki, 0..i_dim] (i_dim <= 512) into 5,184 B SMEM, runs dp4a
//    over Q8_0_SOA/Q4_K/Q5_K/Q6_K, then reduces ki = 0..7 in EXACT canonical
//    ascending order -> 0-ULP M=1 == M=64 and d_slab == d_exp_ptrs!
// ============================================================================
.visible .entry q4_gguf_moe_down_reduce_v2_dp4a_f32(
    .param .u64 p_qx_act,
    .param .u64 p_meta_act,
    .param .u64 p_slab,
    .param .u64 p_exp_ptrs,
    .param .u64 p_top_eids,
    .param .u64 p_top_wts,
    .param .u64 p_out,
    .param .u32 p_m,
    .param .u32 p_h,
    .param .u32 p_i,
    .param .u32 p_k,
    .param .u64 p_stride,
    .param .u64 p_off_down,
    .param .u32 p_ty_down,
    .param .u32 p_accum
) {
    .shared .align 16 .u32 s_qx[1024];   // 8 warps * 512 B = 4096 B
    .shared .align 16 .f32 s_meta[256];  // 8 warps * 16 * 2 f32 = 1024 B
    .shared .align 16 .f32 s_part[16];   // 2 rows * 8 experts = 64 B

    .reg .pred %p<14>;
    .reg .b16 %h<2>;
    .reg .s32 %rs<6>;
    .reg .u32 %r<44>;
    .reg .u64 %rd<22>;
    .reg .f32 %f<16>;

    ld.param.u64 %rd0, [p_qx_act];
    ld.param.u64 %rd1, [p_meta_act];
    ld.param.u64 %rd2, [p_slab];
    ld.param.u64 %rd3, [p_exp_ptrs];
    ld.param.u64 %rd4, [p_top_eids];
    ld.param.u64 %rd5, [p_top_wts];
    ld.param.u64 %rd6, [p_out];
    ld.param.u32 %r0, [p_m];
    ld.param.u32 %r1, [p_h];
    ld.param.u32 %r2, [p_i];
    ld.param.u32 %r3, [p_k];
    ld.param.u64 %rd7, [p_stride];
    ld.param.u64 %rd8, [p_off_down];
    ld.param.u32 %r13, [p_ty_down];

    mov.u32 %r4, %tid.x;
    shr.u32 %r5, %r4, 5;            // warp = ki (0..7)
    and.b32 %r6, %r4, 31;           // lane (0..31)
    mov.u32 %r7, %ctaid.x;
    shl.b32 %r7, %r7, 1;            // row0 = ctaid.x * 2
    mov.u32 %r8, %ctaid.y;          // t in 0..m-1
    setp.ge.u32 %p0, %r8, %r0;
    @%p0 bra L_MDV2_EXIT;           // CTA-uniform
    setp.ge.u32 %p1, %r7, %r1;
    @%p1 bra L_MDV2_EXIT;           // CTA-uniform

    add.u32 %r9, %r7, 1;            // row1
    setp.lt.u32 %p2, %r9, %r1;      // row1_valid

    // Default this warp's partial outputs to 0.0
    mov.f32 %f14, 0f00000000;       // out row0
    mov.f32 %f15, 0f00000000;       // out row1

    setp.ge.u32 %p3, %r5, %r3;      // if ki >= top_k, skip to store 0
    @%p3 bra L_MDV2_STPART;

    mul.lo.u32 %r10, %r8, %r3;
    add.u32 %r10, %r10, %r5;        // slot = t * k + ki
    mul.wide.u32 %rd9, %r10, 4;
    add.u64 %rd10, %rd4, %rd9;
    ld.global.nc.u32 %r11, [%rd10]; // eid
    add.u64 %rd10, %rd5, %rd9;
    ld.global.nc.f32 %f13, [%rd10]; // wt

    setp.ne.u64 %p4, %rd3, 0;
    @!%p4 bra L_MDV2_SLAB;
    mul.wide.u32 %rd10, %r11, 8;
    add.u64 %rd10, %rd3, %rd10;
    ld.global.nc.u64 %rd11, [%rd10];
    bra L_MDV2_BASE;
L_MDV2_SLAB:
    cvt.u64.u32 %rd10, %r11;
    mul.lo.u64 %rd10, %rd10, %rd7;
    add.u64 %rd11, %rd2, %rd10;
L_MDV2_BASE:
    setp.eq.u64 %p4, %rd11, 0;
    @%p4 bra L_MDV2_STPART;
    add.u64 %rd11, %rd11, %rd8;     // down_w base for this expert

    // Load act_q8[slot, 0..i_dim] into this warp's private SMEM slice (no bar.sync needed!)
    shl.b32 %r12, %r5, 9;           // warp * 512 B
    mov.u64 %rd12, s_qx; cvt.u64.u32 %rd13, %r12; add.u64 %rd12, %rd12, %rd13; // w_sqx
    shl.b32 %r14, %r5, 7;           // warp * 128 B
    mov.u64 %rd13, s_meta; cvt.u64.u32 %rd14, %r14; add.u64 %rd13, %rd13, %rd14; // w_smeta

    shl.b32 %r15, %r6, 4;           // lane * 16 B
    setp.lt.u32 %p5, %r15, %r2;
    @!%p5 bra L_MDV2_LDM;
    mul.wide.u32 %rd14, %r10, %r2;
    cvt.u64.u32 %rd15, %r15;
    add.u64 %rd14, %rd14, %rd15;
    add.u64 %rd14, %rd0, %rd14;
    ld.global.nc.v4.u32 {%r16, %r17, %r18, %r19}, [%rd14];
    add.u64 %rd16, %rd12, %rd15;
    st.shared.v4.u32 [%rd16], {%r16, %r17, %r18, %r19};

L_MDV2_LDM:
    shr.u32 %r20, %r2, 5;           // nb_q8 = i_dim / 32 (<= 16)
    setp.lt.u32 %p5, %r6, %r20;
    @!%p5 bra L_MDV2_WSYNC;
    mul.lo.u32 %r21, %r10, %r20;
    add.u32 %r21, %r21, %r6;
    mul.wide.u32 %rd14, %r21, 8;
    add.u64 %rd14, %rd1, %rd14;
    ld.global.nc.v2.f32 {%f1, %f2}, [%rd14];
    mul.wide.u32 %rd15, %r6, 8;
    add.u64 %rd15, %rd13, %rd15;
    st.shared.v2.f32 [%rd15], {%f1, %f2};

L_MDV2_WSYNC:
    bar.warp.sync 0xffffffff;

    // Loop ri = 0..1 (row0, row1)
    mov.u32 %r22, 0;
L_MDV2_ROWLOOP:
    setp.eq.u32 %p6, %r22, 0;
    selp.u32 %r23, %r7, %r9, %p6;   // cur_row
    setp.ge.u32 %p7, %r23, %r1;
    @%p7 bra L_MDV2_ROWNEXT;
    mov.f32 %f0, 0f00000000;

    setp.eq.u32 %p8, %r13, 8;
    @%p8 bra L_MDV2_Q8;
    setp.eq.u32 %p9, %r13, 12;
    @%p9 bra L_MDV2_Q4K;
    setp.eq.u32 %p10, %r13, 13;
    @%p10 bra L_MDV2_Q5K;
    setp.eq.u32 %p11, %r13, 14;
    @%p11 bra L_MDV2_Q6K;
    bra L_MDV2_WRED;

L_MDV2_Q8:
    mul.wide.u32 %rd14, %r1, %r2;
    add.u64 %rd15, %rd11, %rd14;    // d_base = down_w + h * i
    shr.u32 %r24, %r6, 1;           // blk_local
    setp.ge.u32 %p12, %r15, %r2;
    @%p12 bra L_MDV2_WRED;
    mul.wide.u32 %rd16, %r23, %r2;
    cvt.u64.u32 %rd17, %r15;
    add.u64 %rd16, %rd16, %rd17;
    add.u64 %rd16, %rd11, %rd16;    // w_qs
    mul.lo.u32 %r25, %r23, %r20;
    add.u32 %r25, %r25, %r24;
    mul.wide.u32 %rd18, %r25, 2;
    add.u64 %rd18, %rd15, %rd18;    // w_d
    add.u64 %rd19, %rd12, %rd17;    // &w_sqx[lane*16]
    mul.wide.u32 %rd20, %r24, 8;
    add.u64 %rd20, %rd13, %rd20;    // &w_smeta[blk_local].dx
    ld.global.nc.v4.u32 {%r26, %r27, %r28, %r29}, [%rd16];
    ld.global.nc.b16 %h0, [%rd18]; cvt.f32.f16 %f1, %h0;
    ld.shared.v4.u32 {%r30, %r31, %r32, %r33}, [%rd19];
    ld.shared.f32 %f2, [%rd20];
    mov.s32 %rs0, 0;
    dp4a.s32.s32 %rs0, %r26, %r30, %rs0;
    dp4a.s32.s32 %rs0, %r27, %r31, %rs0;
    dp4a.s32.s32 %rs0, %r28, %r32, %rs0;
    dp4a.s32.s32 %rs0, %r29, %r33, %rs0;
    mul.rn.f32 %f3, %f1, %f2; cvt.rn.f32.s32 %f4, %rs0; fma.rn.f32 %f0, %f3, %f4, %f0;
    bra L_MDV2_WRED;

L_MDV2_Q4K:
    shr.u32 %r24, %r2, 8;
    mul.lo.u32 %r25, %r24, 144;
    mul.wide.u32 %rd14, %r23, %r25;
    add.u64 %rd14, %rd11, %rd14;
    shr.u32 %r26, %r6, 2;           // j
    and.b32 %r27, %r6, 3;           // q
    shr.u32 %r28, %r26, 1;          // c
    and.b32 %r29, %r26, 1;          // sub
    shl.b32 %r30, %r28, 5; shl.b32 %r31, %r27, 3; add.u32 %r30, %r30, %r31; add.u32 %r30, %r30, 16;
    cvt.u64.u32 %rd15, %r30;        // qs_off
    shl.b32 %r31, %r6, 3; cvt.u64.u32 %rd16, %r31; add.u64 %rd16, %rd12, %rd16; // sqx
    mul.wide.u32 %rd17, %r26, 8; add.u64 %rd17, %rd13, %rd17; // smeta
    setp.lt.u32 %p11, %r26, 4;
    setp.eq.u32 %p12, %r29, 0;
    setp.eq.u32 %p13, %r27, 0;
    and.b32 %r32, %r26, 3; shl.b32 %r32, %r32, 3;
    mov.u32 %r33, 0;
L_MDV2_Q4K_B:
    setp.ge.u32 %p8, %r33, %r24;
    @%p8 bra L_MDV2_WRED;
    ld.global.nc.b16 %h0, [%rd14];   cvt.f32.f16 %f1, %h0;
    ld.global.nc.b16 %h1, [%rd14+2]; cvt.f32.f16 %f2, %h1;
    ld.global.nc.u32 %r34, [%rd14+4];
    ld.global.nc.u32 %r35, [%rd14+8];
    ld.global.nc.u32 %r36, [%rd14+12];
    shr.u32 %r37, %r34, %r32;
    shr.u32 %r38, %r35, %r32;
    @!%p11 bra L_MDV2_Q4K_HI;
    and.b32 %r39, %r37, 63;
    and.b32 %r40, %r38, 63;
    bra L_MDV2_Q4K_DO;
L_MDV2_Q4K_HI:
    shr.u32 %r41, %r36, %r32;
    and.b32 %r39, %r41, 15; and.b32 %r42, %r37, 192; shr.u32 %r42, %r42, 2; or.b32 %r39, %r39, %r42;
    and.b32 %r40, %r41, 240; shr.u32 %r40, %r40, 4; and.b32 %r42, %r38, 192; shr.u32 %r42, %r42, 2; or.b32 %r40, %r40, %r42;
L_MDV2_Q4K_DO:
    add.u64 %rd18, %rd14, %rd15;
    ld.global.nc.v2.u32 {%r41, %r42}, [%rd18];
    @!%p12 shr.u32 %r41, %r41, 4;
    @!%p12 shr.u32 %r42, %r42, 4;
    and.b32 %r41, %r41, 0x0F0F0F0F;
    and.b32 %r42, %r42, 0x0F0F0F0F;
    ld.shared.v2.u32 {%r37, %r38}, [%rd16];
    ld.shared.v2.f32 {%f3, %f4}, [%rd17];
    mov.s32 %rs0, 0;
    dp4a.u32.s32 %rs0, %r41, %r37, %rs0;
    dp4a.u32.s32 %rs0, %r42, %r38, %rs0;
    cvt.rn.f32.u32 %f5, %r39; mul.rn.f32 %f5, %f1, %f5; mul.rn.f32 %f5, %f5, %f3;
    cvt.rn.f32.s32 %f6, %rs0;
    fma.rn.f32 %f0, %f5, %f6, %f0;
    @%p13 cvt.rn.f32.u32 %f7, %r40;
    @%p13 mul.rn.f32 %f7, %f2, %f7;
    @%p13 neg.f32 %f7, %f7;
    @%p13 fma.rn.f32 %f0, %f7, %f4, %f0;
    add.u64 %rd14, %rd14, 144;
    add.u64 %rd16, %rd16, 256;
    add.u64 %rd17, %rd17, 64;
    add.u32 %r33, %r33, 1;
    bra L_MDV2_Q4K_B;

L_MDV2_Q5K:
    shr.u32 %r24, %r2, 8;
    mul.lo.u32 %r25, %r24, 176;
    mul.wide.u32 %rd14, %r23, %r25;
    add.u64 %rd14, %rd11, %rd14;
    shr.u32 %r26, %r6, 2;
    and.b32 %r27, %r6, 3;
    shr.u32 %r28, %r26, 1;
    and.b32 %r29, %r26, 1;
    shl.b32 %r31, %r27, 3; add.u32 %r30, %r31, 16; cvt.u64.u32 %rd19, %r30; // qh_off
    shl.b32 %r30, %r28, 5; add.u32 %r30, %r30, %r31; add.u32 %r30, %r30, 48; cvt.u64.u32 %rd15, %r30; // qs_off
    shl.b32 %r31, %r6, 3; cvt.u64.u32 %rd16, %r31; add.u64 %rd16, %rd12, %rd16;
    mul.wide.u32 %rd17, %r26, 8; add.u64 %rd17, %rd13, %rd17;
    setp.lt.u32 %p11, %r26, 4;
    setp.eq.u32 %p12, %r29, 0;
    setp.eq.u32 %p13, %r27, 0;
    and.b32 %r32, %r26, 3; shl.b32 %r32, %r32, 3;
    mov.u32 %r33, 0;
L_MDV2_Q5K_B:
    setp.ge.u32 %p8, %r33, %r24;
    @%p8 bra L_MDV2_WRED;
    ld.global.nc.b16 %h0, [%rd14];   cvt.f32.f16 %f1, %h0;
    ld.global.nc.b16 %h1, [%rd14+2]; cvt.f32.f16 %f2, %h1;
    ld.global.nc.u32 %r34, [%rd14+4];
    ld.global.nc.u32 %r35, [%rd14+8];
    ld.global.nc.u32 %r36, [%rd14+12];
    shr.u32 %r37, %r34, %r32;
    shr.u32 %r38, %r35, %r32;
    @!%p11 bra L_MDV2_Q5K_HI;
    and.b32 %r39, %r37, 63;
    and.b32 %r40, %r38, 63;
    bra L_MDV2_Q5K_DO;
L_MDV2_Q5K_HI:
    shr.u32 %r41, %r36, %r32;
    and.b32 %r39, %r41, 15; and.b32 %r42, %r37, 192; shr.u32 %r42, %r42, 2; or.b32 %r39, %r39, %r42;
    and.b32 %r40, %r41, 240; shr.u32 %r40, %r40, 4; and.b32 %r42, %r38, 192; shr.u32 %r42, %r42, 2; or.b32 %r40, %r40, %r42;
L_MDV2_Q5K_DO:
    add.u64 %rd18, %rd14, %rd15;
    ld.global.nc.v2.u32 {%r41, %r42}, [%rd18];
    @!%p12 shr.u32 %r41, %r41, 4;
    @!%p12 shr.u32 %r42, %r42, 4;
    and.b32 %r41, %r41, 0x0F0F0F0F;
    and.b32 %r42, %r42, 0x0F0F0F0F;
    add.u64 %rd20, %rd14, %rd19;
    ld.global.nc.v2.u32 {%r37, %r38}, [%rd20];
    shr.u32 %r37, %r37, %r26; and.b32 %r37, %r37, 0x01010101; shl.b32 %r37, %r37, 4; or.b32 %r41, %r41, %r37;
    shr.u32 %r38, %r38, %r26; and.b32 %r38, %r38, 0x01010101; shl.b32 %r38, %r38, 4; or.b32 %r42, %r42, %r38;
    ld.shared.v2.u32 {%r37, %r38}, [%rd16];
    ld.shared.v2.f32 {%f3, %f4}, [%rd17];
    mov.s32 %rs0, 0;
    dp4a.u32.s32 %rs0, %r41, %r37, %rs0;
    dp4a.u32.s32 %rs0, %r42, %r38, %rs0;
    cvt.rn.f32.u32 %f5, %r39; mul.rn.f32 %f5, %f1, %f5; mul.rn.f32 %f5, %f5, %f3;
    cvt.rn.f32.s32 %f6, %rs0;
    fma.rn.f32 %f0, %f5, %f6, %f0;
    @%p13 cvt.rn.f32.u32 %f7, %r40;
    @%p13 mul.rn.f32 %f7, %f2, %f7;
    @%p13 neg.f32 %f7, %f7;
    @%p13 fma.rn.f32 %f0, %f7, %f4, %f0;
    add.u64 %rd14, %rd14, 176;
    add.u64 %rd16, %rd16, 256;
    add.u64 %rd17, %rd17, 64;
    add.u32 %r33, %r33, 1;
    bra L_MDV2_Q5K_B;

L_MDV2_Q6K:
    shr.u32 %r24, %r2, 8;
    mul.lo.u32 %r25, %r24, 210;
    mul.wide.u32 %rd14, %r23, %r25;
    add.u64 %rd14, %rd11, %rd14;
    shr.u32 %r26, %r6, 1;           // sub = 0..15
    and.b32 %r27, %r6, 1;           // p = 0..1
    shr.u32 %r28, %r26, 3;          // half
    shr.u32 %r29, %r26, 1; and.b32 %r29, %r29, 3; // qgrp
    and.b32 %r30, %r26, 1;          // is
    shl.b32 %r31, %r30, 4; shl.b32 %r32, %r27, 3; add.u32 %r31, %r31, %r32; // l0
    shl.b32 %r32, %r28, 6; and.b32 %r33, %r29, 1; shl.b32 %r33, %r33, 5; add.u32 %r32, %r32, %r33; add.u32 %r32, %r32, %r31;
    cvt.u64.u32 %rd15, %r32;        // ql_off
    shl.b32 %r32, %r28, 5; add.u32 %r32, %r32, %r31; add.u32 %r32, %r32, 128;
    cvt.u64.u32 %rd19, %r32;        // qh_off
    shl.b32 %r32, %r28, 3; add.u32 %r32, %r32, %r30; shl.b32 %r33, %r29, 1; add.u32 %r32, %r32, %r33; add.u32 %r32, %r32, 192;
    cvt.u64.u32 %rd20, %r32;        // sc_off
    shl.b32 %r32, %r6, 3; cvt.u64.u32 %rd16, %r32; add.u64 %rd16, %rd12, %rd16;
    shr.u32 %r32, %r26, 1; mul.wide.u32 %rd17, %r32, 8; add.u64 %rd17, %rd13, %rd17;
    setp.lt.u32 %p11, %r29, 2;
    shl.b32 %r34, %r29, 1;          // sh = 2*qgrp
    mov.u32 %r33, 0;
L_MDV2_Q6K_B:
    setp.ge.u32 %p8, %r33, %r24;
    @%p8 bra L_MDV2_WRED;
    ld.global.nc.b16 %h0, [%rd14+208]; cvt.f32.f16 %f1, %h0;
    add.u64 %rd18, %rd14, %rd20;
    ld.global.nc.s8 %rs1, [%rd18]; cvt.rn.f32.s32 %f2, %rs1;

    add.u64 %rd18, %rd14, %rd15;
    and.b64 %rd21, %rd18, 2; setp.ne.u64 %p12, %rd21, 0;
    and.b64 %rd18, %rd18, 0xfffffffffffffffc;
    ld.global.nc.u32 %r35, [%rd18];
    ld.global.nc.u32 %r36, [%rd18+4];
    @%p12 ld.global.nc.u32 %r37, [%rd18+8];
    @%p12 shf.r.wrap.b32 %r35, %r35, %r36, 16;
    @%p12 shf.r.wrap.b32 %r36, %r36, %r37, 16;
    @!%p11 shr.u32 %r35, %r35, 4;
    @!%p11 shr.u32 %r36, %r36, 4;
    and.b32 %r35, %r35, 0x0F0F0F0F;
    and.b32 %r36, %r36, 0x0F0F0F0F;

    add.u64 %rd18, %rd14, %rd19;
    and.b64 %rd18, %rd18, 0xfffffffffffffffc;
    ld.global.nc.u32 %r38, [%rd18];
    ld.global.nc.u32 %r39, [%rd18+4];
    @%p12 ld.global.nc.u32 %r40, [%rd18+8];
    @%p12 shf.r.wrap.b32 %r38, %r38, %r39, 16;
    @%p12 shf.r.wrap.b32 %r39, %r39, %r40, 16;
    shr.u32 %r38, %r38, %r34; and.b32 %r38, %r38, 0x03030303; shl.b32 %r38, %r38, 4; or.b32 %r35, %r35, %r38;
    shr.u32 %r39, %r39, %r34; and.b32 %r39, %r39, 0x03030303; shl.b32 %r39, %r39, 4; or.b32 %r36, %r36, %r39;

    ld.shared.v2.u32 {%r41, %r42}, [%rd16];
    ld.shared.f32 %f3, [%rd17];
    mov.s32 %rs0, 0;
    dp4a.u32.s32 %rs0, %r35, %r41, %rs0;
    dp4a.u32.s32 %rs0, %r36, %r42, %rs0;
    mov.s32 %rs2, 0;
    dp4a.u32.s32 %rs2, 0x01010101, %r41, %rs2;
    dp4a.u32.s32 %rs2, 0x01010101, %r42, %rs2;
    mad.lo.s32 %rs0, %rs2, -32, %rs0;
    mul.rn.f32 %f4, %f1, %f2; mul.rn.f32 %f4, %f4, %f3;
    cvt.rn.f32.s32 %f5, %rs0;
    fma.rn.f32 %f0, %f4, %f5, %f0;

    add.u64 %rd14, %rd14, 210;
    add.u64 %rd16, %rd16, 256;
    add.u64 %rd17, %rd17, 64;
    add.u32 %r33, %r33, 1;
    bra L_MDV2_Q6K_B;

L_MDV2_WRED:
    shfl.sync.bfly.b32 %f6, %f0, 16, 0x1f, 0xffffffff; add.rn.f32 %f0, %f0, %f6;
    shfl.sync.bfly.b32 %f6, %f0,  8, 0x1f, 0xffffffff; add.rn.f32 %f0, %f0, %f6;
    shfl.sync.bfly.b32 %f6, %f0,  4, 0x1f, 0xffffffff; add.rn.f32 %f0, %f0, %f6;
    shfl.sync.bfly.b32 %f6, %f0,  2, 0x1f, 0xffffffff; add.rn.f32 %f0, %f0, %f6;
    shfl.sync.bfly.b32 %f6, %f0,  1, 0x1f, 0xffffffff; add.rn.f32 %f0, %f0, %f6;
    mul.rn.f32 %f0, %f0, %f13;      // wt * dot
    @%p6 mov.f32 %f14, %f0;
    @!%p6 mov.f32 %f15, %f0;

L_MDV2_ROWNEXT:
    add.u32 %r22, %r22, 1;
    setp.lt.u32 %p6, %r22, 2;
    @%p6 bra L_MDV2_ROWLOOP;

L_MDV2_STPART:
    setp.eq.u32 %p6, %r6, 0;
    @!%p6 bra L_MDV2_SYNC;
    mov.u64 %rd18, s_part;
    mul.wide.u32 %rd19, %r5, 4;
    add.u64 %rd18, %rd18, %rd19;
    st.shared.f32 [%rd18], %f14;
    st.shared.f32 [%rd18+32], %f15;

L_MDV2_SYNC:
    bar.sync 0;

    // Warp 0, lanes 0..1 reduce row0 & row1 in EXACT canonical ascending order ki = 0..7!
    setp.lt.u32 %p7, %r4, 2;
    @!%p7 bra L_MDV2_EXIT;
    add.u32 %r24, %r7, %r4;         // target row = row0 + tid
    setp.ge.u32 %p8, %r24, %r1;
    @%p8 bra L_MDV2_EXIT;

    mov.u64 %rd18, s_part;
    mul.wide.u32 %rd19, %r4, 32;    // 0 or 32 B
    add.u64 %rd18, %rd18, %rd19;
    ld.shared.f32 %f0, [%rd18+0];
    ld.shared.f32 %f1, [%rd18+4];  add.rn.f32 %f0, %f0, %f1;
    ld.shared.f32 %f1, [%rd18+8];  add.rn.f32 %f0, %f0, %f1;
    ld.shared.f32 %f1, [%rd18+12]; add.rn.f32 %f0, %f0, %f1;
    ld.shared.f32 %f1, [%rd18+16]; add.rn.f32 %f0, %f0, %f1;
    ld.shared.f32 %f1, [%rd18+20]; add.rn.f32 %f0, %f0, %f1;
    ld.shared.f32 %f1, [%rd18+24]; add.rn.f32 %f0, %f0, %f1;
    ld.shared.f32 %f1, [%rd18+28]; add.rn.f32 %f0, %f0, %f1;

    ld.param.u32 %r25, [p_accum];
    mul.wide.u32 %rd20, %r8, %r1;
    cvt.u64.u32 %rd21, %r24;
    add.u64 %rd20, %rd20, %rd21;
    shl.b64 %rd20, %rd20, 2;
    add.u64 %rd20, %rd6, %rd20;
    setp.ne.u32 %p9, %r25, 0;
    @!%p9 bra L_MDV2_ST;
    ld.global.f32 %f2, [%rd20];
    add.rn.f32 %f0, %f0, %f2;
L_MDV2_ST:
    st.global.f32 [%rd20], %f0;

L_MDV2_EXIT:
    ret;
}

// ============================================================================
// 7. q4_gguf_gemm_kquant_dp4a_f32
//    Grid: (ceil(n / 4), m, sk), Block: (128, 1, 1)
//    Dense Q4_K (12), Q5_K (13), Q6_K (14) dp4a GEMM with 640 B SMEM x_q8 tile
//    (512 elems/tile = 2 superblocks) and canonical Split-K (k_per_split % 256 == 0).
//    Accelerates blk.40 MTP Q5_K dense projections & arbitrary K-quant dense weights!
//    Exact 0-ULP BI M=1 == M=64 (independent per token t = ctaid.y).
// ============================================================================
.visible .entry q4_gguf_gemm_kquant_dp4a_f32(
    .param .u64 p_qx,
    .param .u64 p_meta,
    .param .u64 p_w,
    .param .u64 p_out,
    .param .u64 p_d_scale,
    .param .u32 p_m,
    .param .u32 p_n,
    .param .u32 p_k,
    .param .u32 p_ty,
    .param .u32 p_sk,
    .param .u32 p_accum
) {
    .shared .align 16 .u32 s_qx[128];    // 512 B
    .shared .align 16 .f32 s_meta[32];   // 16 * (dx, sum_x) = 128 B

    .reg .pred %p<14>;
    .reg .b16 %h<2>;
    .reg .s32 %rs<4>;
    .reg .u32 %r<44>;
    .reg .u64 %rd<22>;
    .reg .f32 %f<12>;

    ld.param.u64 %rd0, [p_qx];
    ld.param.u64 %rd1, [p_meta];
    ld.param.u64 %rd2, [p_w];
    ld.param.u64 %rd3, [p_out];
    ld.param.u64 %rd4, [p_d_scale];
    ld.param.u32 %r0, [p_m];
    ld.param.u32 %r1, [p_n];
    ld.param.u32 %r2, [p_k];
    ld.param.u32 %r3, [p_ty];
    ld.param.u32 %r13, [p_sk];

    mov.u32 %r4, %tid.x;
    shr.u32 %r5, %r4, 5;            // warp 0..3
    and.b32 %r6, %r4, 31;           // lane 0..31
    mov.u32 %r7, %ctaid.x;
    shl.b32 %r7, %r7, 2;
    add.u32 %r7, %r7, %r5;          // row
    setp.lt.u32 %p0, %r7, %r1;      // row_valid

    mov.u32 %r8, %ctaid.y;          // t
    setp.ge.u32 %p1, %r8, %r0;
    @%p1 bra L_KG_EXIT;             // CTA-uniform

    mov.u32 %r9, %ctaid.z;          // sk_id
    div.u32 %r10, %r2, %r13;        // k_per_split (multiple of 256)
    mul.lo.u32 %r11, %r9, %r10;     // k_start
    add.u32 %r12, %r11, %r10;       // k_end

    shr.u32 %r14, %r2, 5;           // nb_q8 = k / 32
    shr.u32 %r15, %r2, 8;           // nb_k_total = k / 256
    shr.u32 %r16, %r11, 8;          // sb_start = k_start / 256

    // Global x base for token t
    mul.wide.u32 %rd5, %r8, %r2;
    add.u64 %rd5, %rd0, %rd5;       // qx[t, 0]
    mul.wide.u32 %rd6, %r8, %r14;
    shl.b64 %rd6, %rd6, 3;
    add.u64 %rd6, %rd1, %rd6;       // meta[t, 0]

    // Cooperative SMEM write addresses
    mov.u64 %rd7, s_qx;
    mul.wide.u32 %rd8, %r4, 4;
    add.u64 %rd7, %rd7, %rd8;       // &s_qx[tid]
    mov.u64 %rd9, s_meta;
    mul.wide.u32 %rd10, %r4, 8;
    add.u64 %rd9, %rd9, %rd10;      // &s_meta[tid]

    // Type-dependent block bytes (144, 176, 210)
    setp.eq.u32 %p2, %r3, 12;
    setp.eq.u32 %p3, %r3, 13;
    selp.u32 %r17, 176, 210, %p3;
    selp.u32 %r17, 144, %r17, %p2;  // blk_bytes
    mul.lo.u32 %r18, %r15, %r17;    // row_bytes
    mul.wide.u32 %rd11, %r7, %r18;
    mul.wide.u32 %rd12, %r16, %r17;
    add.u64 %rd11, %rd11, %rd12;
    add.u64 %rd11, %rd2, %rd11;     // blk_ptr = w + row * row_bytes + sb_start * blk_bytes

    mov.f32 %f0, 0f00000000;
    mov.u32 %r19, %r11;             // k_off = k_start

L_KG_TILE:
    setp.ge.u32 %p4, %r19, %r12;
    @%p4 bra L_KG_REDUCE;

    // Load 512 B of qx[t, k_off..k_off+512] into s_qx
    shl.b32 %r20, %r4, 2;
    add.u32 %r20, %r19, %r20;
    setp.lt.u32 %p5, %r20, %r12;
    mov.u32 %r21, 0;
    @%p5 cvt.u64.u32 %rd13, %r20;
    @%p5 add.u64 %rd13, %rd5, %rd13;
    @%p5 ld.global.nc.u32 %r21, [%rd13];
    st.shared.u32 [%rd7], %r21;

    // Load 16 (dx, sum_x) into s_meta
    setp.lt.u32 %p5, %r4, 16;
    @!%p5 bra L_KG_SYNC;
    shr.u32 %r20, %r19, 5;
    add.u32 %r20, %r20, %r4;
    shr.u32 %r21, %r12, 5;
    setp.lt.u32 %p6, %r20, %r21;
    mov.f32 %f1, 0f00000000;
    mov.f32 %f2, 0f00000000;
    @%p6 mul.wide.u32 %rd13, %r20, 8;
    @%p6 add.u64 %rd13, %rd6, %rd13;
    @%p6 ld.global.nc.v2.f32 {%f1, %f2}, [%rd13];
    st.shared.v2.f32 [%rd9], {%f1, %f2};

L_KG_SYNC:
    bar.sync 0;

    @!%p0 bra L_KG_NEXT;
    // Process up to 2 superblocks (sb_i = 0, 1) inside this 512-elem tile
    mov.u32 %r22, 0;
L_KG_SBLOOP:
    shl.b32 %r23, %r22, 8;
    add.u32 %r23, %r19, %r23;
    setp.ge.u32 %p5, %r23, %r12;
    @%p5 bra L_KG_NEXT;

    // SMEM pointers for sb_i: s_qx + sb_i*256 + lane*8
    shl.b32 %r24, %r22, 8;
    shl.b32 %r25, %r6, 3;
    add.u32 %r24, %r24, %r25;
    mov.u64 %rd14, s_qx; cvt.u64.u32 %rd15, %r24; add.u64 %rd14, %rd14, %rd15;

    setp.eq.u32 %p6, %r3, 12;
    @%p6 bra L_KG_Q4K;
    setp.eq.u32 %p6, %r3, 13;
    @%p6 bra L_KG_Q5K;
    bra L_KG_Q6K;

L_KG_Q4K:
    shr.u32 %r26, %r6, 2;           // j = 0..7
    and.b32 %r27, %r6, 3;           // q = 0..3
    shr.u32 %r28, %r26, 1;          // c = 0..3
    and.b32 %r29, %r26, 1;          // sub = 0..1
    shl.b32 %r30, %r28, 5; shl.b32 %r31, %r27, 3; add.u32 %r30, %r30, %r31; add.u32 %r30, %r30, 16;
    cvt.u64.u32 %rd15, %r30;
    shl.b32 %r31, %r22, 3; add.u32 %r31, %r31, %r26;
    mov.u64 %rd16, s_meta; mul.wide.u32 %rd17, %r31, 8; add.u64 %rd16, %rd16, %rd17;
    setp.lt.u32 %p7, %r26, 4;
    setp.eq.u32 %p8, %r29, 0;
    setp.eq.u32 %p9, %r27, 0;
    and.b32 %r32, %r26, 3; shl.b32 %r32, %r32, 3;
    ld.global.nc.b16 %h0, [%rd11];   cvt.f32.f16 %f1, %h0;
    ld.global.nc.b16 %h1, [%rd11+2]; cvt.f32.f16 %f2, %h1;
    ld.global.nc.u32 %r33, [%rd11+4];
    ld.global.nc.u32 %r34, [%rd11+8];
    ld.global.nc.u32 %r35, [%rd11+12];
    shr.u32 %r36, %r33, %r32;
    shr.u32 %r37, %r34, %r32;
    @!%p7 bra L_KG_Q4K_HI;
    and.b32 %r38, %r36, 63;
    and.b32 %r39, %r37, 63;
    bra L_KG_Q4K_DO;
L_KG_Q4K_HI:
    shr.u32 %r40, %r35, %r32;
    and.b32 %r38, %r40, 15; and.b32 %r41, %r36, 192; shr.u32 %r41, %r41, 2; or.b32 %r38, %r38, %r41;
    and.b32 %r39, %r40, 240; shr.u32 %r39, %r39, 4; and.b32 %r41, %r37, 192; shr.u32 %r41, %r41, 2; or.b32 %r39, %r39, %r41;
L_KG_Q4K_DO:
    add.u64 %rd18, %rd11, %rd15;
    ld.global.nc.v2.u32 {%r40, %r41}, [%rd18];
    @!%p8 shr.u32 %r40, %r40, 4;
    @!%p8 shr.u32 %r41, %r41, 4;
    and.b32 %r40, %r40, 0x0F0F0F0F;
    and.b32 %r41, %r41, 0x0F0F0F0F;
    ld.shared.v2.u32 {%r42, %r43}, [%rd14];
    ld.shared.v2.f32 {%f3, %f4}, [%rd16];
    mov.s32 %rs0, 0;
    dp4a.u32.s32 %rs0, %r40, %r42, %rs0;
    dp4a.u32.s32 %rs0, %r41, %r43, %rs0;
    cvt.rn.f32.u32 %f5, %r38; mul.rn.f32 %f5, %f1, %f5; mul.rn.f32 %f5, %f5, %f3;
    cvt.rn.f32.s32 %f6, %rs0;
    fma.rn.f32 %f0, %f5, %f6, %f0;
    @%p9 cvt.rn.f32.u32 %f7, %r39;
    @%p9 mul.rn.f32 %f7, %f2, %f7;
    @%p9 neg.f32 %f7, %f7;
    @%p9 fma.rn.f32 %f0, %f7, %f4, %f0;
    add.u64 %rd11, %rd11, 144;
    bra L_KG_SBNEXT;

L_KG_Q5K:
    shr.u32 %r26, %r6, 2;
    and.b32 %r27, %r6, 3;
    shr.u32 %r28, %r26, 1;
    and.b32 %r29, %r26, 1;
    shl.b32 %r31, %r27, 3; add.u32 %r30, %r31, 16; cvt.u64.u32 %rd19, %r30;
    shl.b32 %r30, %r28, 5; add.u32 %r30, %r30, %r31; add.u32 %r30, %r30, 48; cvt.u64.u32 %rd15, %r30;
    shl.b32 %r31, %r22, 3; add.u32 %r31, %r31, %r26;
    mov.u64 %rd16, s_meta; mul.wide.u32 %rd17, %r31, 8; add.u64 %rd16, %rd16, %rd17;
    setp.lt.u32 %p7, %r26, 4;
    setp.eq.u32 %p8, %r29, 0;
    setp.eq.u32 %p9, %r27, 0;
    and.b32 %r32, %r26, 3; shl.b32 %r32, %r32, 3;
    ld.global.nc.b16 %h0, [%rd11];   cvt.f32.f16 %f1, %h0;
    ld.global.nc.b16 %h1, [%rd11+2]; cvt.f32.f16 %f2, %h1;
    ld.global.nc.u32 %r33, [%rd11+4];
    ld.global.nc.u32 %r34, [%rd11+8];
    ld.global.nc.u32 %r35, [%rd11+12];
    shr.u32 %r36, %r33, %r32;
    shr.u32 %r37, %r34, %r32;
    @!%p7 bra L_KG_Q5K_HI;
    and.b32 %r38, %r36, 63;
    and.b32 %r39, %r37, 63;
    bra L_KG_Q5K_DO;
L_KG_Q5K_HI:
    shr.u32 %r40, %r35, %r32;
    and.b32 %r38, %r40, 15; and.b32 %r41, %r36, 192; shr.u32 %r41, %r41, 2; or.b32 %r38, %r38, %r41;
    and.b32 %r39, %r40, 240; shr.u32 %r39, %r39, 4; and.b32 %r41, %r37, 192; shr.u32 %r41, %r41, 2; or.b32 %r39, %r39, %r41;
L_KG_Q5K_DO:
    add.u64 %rd18, %rd11, %rd15;
    ld.global.nc.v2.u32 {%r40, %r41}, [%rd18];
    @!%p8 shr.u32 %r40, %r40, 4;
    @!%p8 shr.u32 %r41, %r41, 4;
    and.b32 %r40, %r40, 0x0F0F0F0F;
    and.b32 %r41, %r41, 0x0F0F0F0F;
    add.u64 %rd20, %rd11, %rd19;
    ld.global.nc.v2.u32 {%r36, %r37}, [%rd20];
    shr.u32 %r36, %r36, %r26; and.b32 %r36, %r36, 0x01010101; shl.b32 %r36, %r36, 4; or.b32 %r40, %r40, %r36;
    shr.u32 %r37, %r37, %r26; and.b32 %r37, %r37, 0x01010101; shl.b32 %r37, %r37, 4; or.b32 %r41, %r41, %r37;
    ld.shared.v2.u32 {%r42, %r43}, [%rd14];
    ld.shared.v2.f32 {%f3, %f4}, [%rd16];
    mov.s32 %rs0, 0;
    dp4a.u32.s32 %rs0, %r40, %r42, %rs0;
    dp4a.u32.s32 %rs0, %r41, %r43, %rs0;
    cvt.rn.f32.u32 %f5, %r38; mul.rn.f32 %f5, %f1, %f5; mul.rn.f32 %f5, %f5, %f3;
    cvt.rn.f32.s32 %f6, %rs0;
    fma.rn.f32 %f0, %f5, %f6, %f0;
    @%p9 cvt.rn.f32.u32 %f7, %r39;
    @%p9 mul.rn.f32 %f7, %f2, %f7;
    @%p9 neg.f32 %f7, %f7;
    @%p9 fma.rn.f32 %f0, %f7, %f4, %f0;
    add.u64 %rd11, %rd11, 176;
    bra L_KG_SBNEXT;

L_KG_Q6K:
    shr.u32 %r26, %r6, 1;           // sub = 0..15
    and.b32 %r27, %r6, 1;           // p = 0..1
    shr.u32 %r28, %r26, 3;          // half
    shr.u32 %r29, %r26, 1; and.b32 %r29, %r29, 3; // qgrp
    and.b32 %r30, %r26, 1;          // is
    shl.b32 %r31, %r30, 4; shl.b32 %r32, %r27, 3; add.u32 %r31, %r31, %r32; // l0
    shl.b32 %r32, %r28, 6; and.b32 %r33, %r29, 1; shl.b32 %r33, %r33, 5; add.u32 %r32, %r32, %r33; add.u32 %r32, %r32, %r31;
    cvt.u64.u32 %rd15, %r32;        // ql_off
    shl.b32 %r32, %r28, 5; add.u32 %r32, %r32, %r31; add.u32 %r32, %r32, 128;
    cvt.u64.u32 %rd19, %r32;        // qh_off
    shl.b32 %r32, %r28, 3; add.u32 %r32, %r32, %r30; shl.b32 %r33, %r29, 1; add.u32 %r32, %r32, %r33; add.u32 %r32, %r32, 192;
    cvt.u64.u32 %rd20, %r32;        // sc_off
    shl.b32 %r31, %r22, 3; shr.u32 %r32, %r26, 1; add.u32 %r31, %r31, %r32;
    mov.u64 %rd16, s_meta; mul.wide.u32 %rd17, %r31, 8; add.u64 %rd16, %rd16, %rd17;
    setp.lt.u32 %p7, %r29, 2;
    shl.b32 %r34, %r29, 1;          // sh = 2*qgrp

    ld.global.nc.b16 %h0, [%rd11+208]; cvt.f32.f16 %f1, %h0;
    add.u64 %rd18, %rd11, %rd20;
    ld.global.nc.s8 %rs1, [%rd18]; cvt.rn.f32.s32 %f2, %rs1;

    add.u64 %rd18, %rd11, %rd15;
    and.b64 %rd21, %rd18, 2; setp.ne.u64 %p8, %rd21, 0;
    and.b64 %rd18, %rd18, 0xfffffffffffffffc;
    ld.global.nc.u32 %r35, [%rd18];
    ld.global.nc.u32 %r36, [%rd18+4];
    @%p8 ld.global.nc.u32 %r37, [%rd18+8];
    @%p8 shf.r.wrap.b32 %r35, %r35, %r36, 16;
    @%p8 shf.r.wrap.b32 %r36, %r36, %r37, 16;
    @!%p7 shr.u32 %r35, %r35, 4;
    @!%p7 shr.u32 %r36, %r36, 4;
    and.b32 %r35, %r35, 0x0F0F0F0F;
    and.b32 %r36, %r36, 0x0F0F0F0F;

    add.u64 %rd18, %rd11, %rd19;
    and.b64 %rd18, %rd18, 0xfffffffffffffffc;
    ld.global.nc.u32 %r38, [%rd18];
    ld.global.nc.u32 %r39, [%rd18+4];
    @%p8 ld.global.nc.u32 %r40, [%rd18+8];
    @%p8 shf.r.wrap.b32 %r38, %r38, %r39, 16;
    @%p8 shf.r.wrap.b32 %r39, %r39, %r40, 16;
    shr.u32 %r38, %r38, %r34; and.b32 %r38, %r38, 0x03030303; shl.b32 %r38, %r38, 4; or.b32 %r35, %r35, %r38;
    shr.u32 %r39, %r39, %r34; and.b32 %r39, %r39, 0x03030303; shl.b32 %r39, %r39, 4; or.b32 %r36, %r36, %r39;

    ld.shared.v2.u32 {%r41, %r42}, [%rd14];
    ld.shared.f32 %f3, [%rd16];
    mov.s32 %rs0, 0;
    dp4a.u32.s32 %rs0, %r35, %r41, %rs0;
    dp4a.u32.s32 %rs0, %r36, %r42, %rs0;
    mov.s32 %rs2, 0;
    dp4a.u32.s32 %rs2, 0x01010101, %r41, %rs2;
    dp4a.u32.s32 %rs2, 0x01010101, %r42, %rs2;
    mad.lo.s32 %rs0, %rs2, -32, %rs0;
    mul.rn.f32 %f4, %f1, %f2; mul.rn.f32 %f4, %f4, %f3;
    cvt.rn.f32.s32 %f5, %rs0;
    fma.rn.f32 %f0, %f4, %f5, %f0;
    add.u64 %rd11, %rd11, 210;

L_KG_SBNEXT:
    add.u32 %r22, %r22, 1;
    setp.lt.u32 %p5, %r22, 2;
    @%p5 bra L_KG_SBLOOP;

L_KG_NEXT:
    bar.sync 0;
    add.u32 %r19, %r19, 512;
    bra L_KG_TILE;

L_KG_REDUCE:
    @!%p0 bra L_KG_EXIT;
    shfl.sync.bfly.b32 %f8, %f0, 16, 0x1f, 0xffffffff; add.rn.f32 %f0, %f0, %f8;
    shfl.sync.bfly.b32 %f8, %f0,  8, 0x1f, 0xffffffff; add.rn.f32 %f0, %f0, %f8;
    shfl.sync.bfly.b32 %f8, %f0,  4, 0x1f, 0xffffffff; add.rn.f32 %f0, %f0, %f8;
    shfl.sync.bfly.b32 %f8, %f0,  2, 0x1f, 0xffffffff; add.rn.f32 %f0, %f0, %f8;
    shfl.sync.bfly.b32 %f8, %f0,  1, 0x1f, 0xffffffff; add.rn.f32 %f0, %f0, %f8;

    setp.ne.u32 %p10, %r6, 0;
    @%p10 bra L_KG_EXIT;

    setp.gt.u32 %p11, %r13, 1;
    @!%p11 bra L_KG_DIRECT;
    mul.lo.u32 %r20, %r9, %r0;
    add.u32 %r20, %r20, %r8;
    mul.wide.u32 %rd18, %r20, %r1;
    cvt.u64.u32 %rd19, %r7;
    add.u64 %rd18, %rd18, %rd19;
    shl.b64 %rd18, %rd18, 2;
    add.u64 %rd18, %rd3, %rd18;
    st.global.f32 [%rd18], %f0;
    bra L_KG_EXIT;

L_KG_DIRECT:
    ld.param.u32 %r21, [p_accum];
    mul.wide.u32 %rd18, %r8, %r1;
    cvt.u64.u32 %rd19, %r7;
    add.u64 %rd18, %rd18, %rd19;
    shl.b64 %rd18, %rd18, 2;
    add.u64 %rd18, %rd3, %rd18;
    setp.ne.u64 %p12, %rd4, 0;
    @!%p12 bra L_KG_NOSC;
    mul.wide.u32 %rd20, %r8, 4;
    add.u64 %rd20, %rd4, %rd20;
    ld.global.nc.f32 %f9, [%rd20];
    mul.rn.f32 %f0, %f0, %f9;
L_KG_NOSC:
    setp.ne.u32 %p13, %r21, 0;
    @!%p13 bra L_KG_ST;
    ld.global.f32 %f10, [%rd18];
    add.rn.f32 %f0, %f0, %f10;
L_KG_ST:
    st.global.f32 [%rd18], %f0;

L_KG_EXIT:
    ret;
}

// ============================================================================
// 8. q4_gguf_hc_down_inj_post_q8_0_soa_f32
//    Grid: (lr + n_inj, m, 1), Block: (256, 1, 1) (8 warps = 1 warp per K/8 chunk!)
//    Fuses hc.down (Q8_0_SOA dp4a, 8-warp canonical ascending reduction + SiLU(v*inv_hc))
//    AND hc.inject (BF16 dot, 8-warp canonical ascending reduction + 2*sigmoid(v*inv_hc))
//    in ONE single launch (`32 B` SMEM, `0` spills, `0-ULP` BI across all `m >= 1`)!
//    Requires `hc_h % 256 == 0`.
// ============================================================================
.visible .entry q4_gguf_hc_down_inj_post_q8_0_soa_f32(
    .param .u64 p_qx,
    .param .u64 p_meta,
    .param .u64 p_xn,
    .param .u64 p_w_down_soa,
    .param .u64 p_d_down_out,
    .param .u64 p_w_inj_bf16,
    .param .u64 p_d_inj_out,
    .param .u32 p_m,
    .param .u32 p_lr,
    .param .u32 p_n_inj,
    .param .u32 p_hc_h,
    .param .f32 p_inv_hc
) {
    .shared .align 16 .f32 s_w[8];

    .reg .pred %p<8>;
    .reg .b16 %h<2>;
    .reg .s32 %rs<2>;
    .reg .u32 %r<36>;
    .reg .u64 %rd<20>;
    .reg .f32 %f<18>;

    ld.param.u64 %rd0, [p_qx];
    ld.param.u64 %rd1, [p_meta];
    ld.param.u64 %rd2, [p_xn];
    ld.param.u64 %rd3, [p_w_down_soa];
    ld.param.u64 %rd4, [p_d_down_out];
    ld.param.u64 %rd5, [p_w_inj_bf16];
    ld.param.u64 %rd6, [p_d_inj_out];
    ld.param.u32 %r0, [p_m];
    ld.param.u32 %r1, [p_lr];
    ld.param.u32 %r2, [p_n_inj];
    ld.param.u32 %r3, [p_hc_h];
    ld.param.f32 %f15, [p_inv_hc];

    mov.u32 %r4, %ctaid.y;          // t
    setp.ge.u32 %p0, %r4, %r0;
    @%p0 bra L_HCD_EXIT;            // CTA-uniform

    mov.u32 %r5, %ctaid.x;          // cid
    add.u32 %r6, %r1, %r2;          // lr + n_inj
    setp.ge.u32 %p1, %r5, %r6;
    @%p1 bra L_HCD_EXIT;            // CTA-uniform

    mov.u32 %r7, %tid.x;
    shr.u32 %r8, %r7, 5;            // warp = 0..7
    and.b32 %r9, %r7, 31;           // lane = 0..31

    mov.f32 %f0, 0f00000000;
    setp.ge.u32 %p2, %r5, %r1;      // CTA-uniform: inject branch?
    @%p2 bra L_HCD_INJ;

    // --- Branch A: hc.down Q8_0_SOA dp4a (row = cid < lr) ---
    shr.u32 %r10, %r3, 5;           // nb = hc_h / 32
    shr.u32 %r11, %r10, 3;          // nb_per_w = nb / 8
    mul.lo.u32 %r12, %r8, %r11;     // b_start = warp * nb_per_w
    add.u32 %r13, %r12, %r11;       // b_end
    add.u32 %r14, %r12, %r9;        // b = b_start + lane

    mul.wide.u32 %rd7, %r1, %r3;
    add.u64 %rd7, %rd3, %rd7;       // d_base = w_down + lr * hc_h
    mul.wide.u32 %rd8, %r5, %r3;
    add.u64 %rd8, %rd3, %rd8;       // w_qs_row
    mul.wide.u32 %rd9, %r5, %r10;
    shl.b64 %rd9, %rd9, 1;
    add.u64 %rd9, %rd7, %rd9;       // w_d_row
    mul.wide.u32 %rd10, %r4, %r3;
    add.u64 %rd10, %rd0, %rd10;     // qx_row
    mul.wide.u32 %rd11, %r4, %r10;
    shl.b64 %rd11, %rd11, 3;
    add.u64 %rd11, %rd1, %rd11;     // meta_row

L_HCD_DLOOP:
    setp.ge.u32 %p3, %r14, %r13;
    @%p3 bra L_HCD_RED;
    cvt.u64.u32 %rd12, %r14;
    shl.b64 %rd13, %rd12, 5;        // b * 32
    add.u64 %rd14, %rd8, %rd13;
    ld.global.nc.v4.u32 {%r16, %r17, %r18, %r19}, [%rd14];
    ld.global.nc.v4.u32 {%r20, %r21, %r22, %r23}, [%rd14+16];
    add.u64 %rd15, %rd10, %rd13;
    ld.global.nc.v4.u32 {%r24, %r25, %r26, %r27}, [%rd15];
    ld.global.nc.v4.u32 {%r28, %r29, %r30, %r31}, [%rd15+16];
    shl.b64 %rd16, %rd12, 1;        // b * 2
    add.u64 %rd16, %rd9, %rd16;
    ld.global.nc.b16 %h0, [%rd16]; cvt.f32.f16 %f1, %h0;
    shl.b64 %rd17, %rd12, 3;        // b * 8
    add.u64 %rd17, %rd11, %rd17;
    ld.global.nc.f32 %f2, [%rd17];  // dx
    mov.s32 %rs0, 0;
    dp4a.s32.s32 %rs0, %r16, %r24, %rs0;
    dp4a.s32.s32 %rs0, %r17, %r25, %rs0;
    dp4a.s32.s32 %rs0, %r18, %r26, %rs0;
    dp4a.s32.s32 %rs0, %r19, %r27, %rs0;
    dp4a.s32.s32 %rs0, %r20, %r28, %rs0;
    dp4a.s32.s32 %rs0, %r21, %r29, %rs0;
    dp4a.s32.s32 %rs0, %r22, %r30, %rs0;
    dp4a.s32.s32 %rs0, %r23, %r31, %rs0;
    mul.rn.f32 %f3, %f1, %f2;
    cvt.rn.f32.s32 %f4, %rs0;
    fma.rn.f32 %f0, %f3, %f4, %f0;
    add.u32 %r14, %r14, 32;
    bra L_HCD_DLOOP;

    // --- Branch B: hc.inject BF16 dot (inj_row = cid - lr < n_inj) ---
L_HCD_INJ:
    setp.eq.u64 %p3, %rd5, 0;
    @%p3 bra L_HCD_EXIT;
    setp.eq.u64 %p3, %rd6, 0;
    @%p3 bra L_HCD_EXIT;
    sub.u32 %r15, %r5, %r1;         // inj_row
    shr.u32 %r11, %r3, 3;           // k_per_w = hc_h / 8
    mul.lo.u32 %r12, %r8, %r11;     // k_start
    add.u32 %r13, %r12, %r11;       // k_end
    shl.b32 %r14, %r9, 2;
    add.u32 %r14, %r12, %r14;       // k = k_start + lane * 4
    mul.wide.u32 %rd8, %r15, %r3;
    shl.b64 %rd8, %rd8, 1;
    add.u64 %rd8, %rd5, %rd8;       // w_inj_row
    mul.wide.u32 %rd10, %r4, %r3;
    shl.b64 %rd10, %rd10, 2;
    add.u64 %rd10, %rd2, %rd10;     // xn_row

L_HCD_ILOOP:
    setp.ge.u32 %p3, %r14, %r13;
    @%p3 bra L_HCD_RED;
    cvt.u64.u32 %rd12, %r14;
    shl.b64 %rd13, %rd12, 1;
    add.u64 %rd14, %rd8, %rd13;
    ld.global.nc.v2.u32 {%r16, %r17}, [%rd14]; // 4 BF16 weights
    shl.b64 %rd15, %rd12, 2;
    add.u64 %rd15, %rd10, %rd15;
    ld.global.nc.v4.f32 {%f1, %f2, %f3, %f4}, [%rd15];
    shl.b32 %r18, %r16, 16; mov.b32 %f5, %r18; fma.rn.f32 %f0, %f5, %f1, %f0;
    and.b32 %r18, %r16, 0xFFFF0000; mov.b32 %f5, %r18; fma.rn.f32 %f0, %f5, %f2, %f0;
    shl.b32 %r18, %r17, 16; mov.b32 %f5, %r18; fma.rn.f32 %f0, %f5, %f3, %f0;
    and.b32 %r18, %r17, 0xFFFF0000; mov.b32 %f5, %r18; fma.rn.f32 %f0, %f5, %f4, %f0;
    add.u32 %r14, %r14, 128;
    bra L_HCD_ILOOP;

L_HCD_RED:
    shfl.sync.bfly.b32 %f6, %f0, 16, 0x1f, 0xffffffff; add.rn.f32 %f0, %f0, %f6;
    shfl.sync.bfly.b32 %f6, %f0,  8, 0x1f, 0xffffffff; add.rn.f32 %f0, %f0, %f6;
    shfl.sync.bfly.b32 %f6, %f0,  4, 0x1f, 0xffffffff; add.rn.f32 %f0, %f0, %f6;
    shfl.sync.bfly.b32 %f6, %f0,  2, 0x1f, 0xffffffff; add.rn.f32 %f0, %f0, %f6;
    shfl.sync.bfly.b32 %f6, %f0,  1, 0x1f, 0xffffffff; add.rn.f32 %f0, %f0, %f6;

    setp.eq.u32 %p4, %r9, 0;
    @!%p4 bra L_HCD_SYNC;
    mov.u64 %rd18, s_w;
    mul.wide.u32 %rd19, %r8, 4;
    add.u64 %rd18, %rd18, %rd19;
    st.shared.f32 [%rd18], %f0;
L_HCD_SYNC:
    bar.sync 0;

    setp.ne.u32 %p5, %r7, 0;
    @%p5 bra L_HCD_EXIT;
    mov.u64 %rd18, s_w;
    ld.shared.f32 %f7, [%rd18];
    ld.shared.f32 %f8, [%rd18+4];  add.rn.f32 %f7, %f7, %f8;
    ld.shared.f32 %f8, [%rd18+8];  add.rn.f32 %f7, %f7, %f8;
    ld.shared.f32 %f8, [%rd18+12]; add.rn.f32 %f7, %f7, %f8;
    ld.shared.f32 %f8, [%rd18+16]; add.rn.f32 %f7, %f7, %f8;
    ld.shared.f32 %f8, [%rd18+20]; add.rn.f32 %f7, %f7, %f8;
    ld.shared.f32 %f8, [%rd18+24]; add.rn.f32 %f7, %f7, %f8;
    ld.shared.f32 %f8, [%rd18+28]; add.rn.f32 %f7, %f7, %f8;

    // v = sum * inv_hc; overflow-free sigmoid(v)
    mul.rn.f32 %f9, %f7, %f15;
    abs.f32 %f10, %f9;
    mul.rn.f32 %f10, %f10, 0fBFB8AA3B;
    ex2.approx.f32 %f10, %f10;
    add.rn.f32 %f11, 0f3F800000, %f10;
    setp.ge.f32 %p6, %f9, 0f00000000;
    selp.f32 %f12, 0f3F800000, %f10, %p6;
    div.rn.f32 %f12, %f12, %f11;    // sigmoid(v)

    @%p2 bra L_HCD_ST_INJ;
    mul.rn.f32 %f13, %f9, %f12;     // SiLU(v)
    mul.wide.u32 %rd19, %r4, %r1;
    cvt.u64.u32 %rd18, %r5;
    add.u64 %rd19, %rd19, %rd18;
    shl.b64 %rd19, %rd19, 2;
    add.u64 %rd19, %rd4, %rd19;
    st.global.f32 [%rd19], %f13;
    bra L_HCD_EXIT;

L_HCD_ST_INJ:
    add.rn.f32 %f13, %f12, %f12;    // 2.0 * sigmoid(v)
    sub.u32 %r15, %r5, %r1;
    mul.wide.u32 %rd19, %r4, %r2;
    cvt.u64.u32 %rd18, %r15;
    add.u64 %rd19, %rd19, %rd18;
    shl.b64 %rd19, %rd19, 2;
    add.u64 %rd19, %rd6, %rd19;
    st.global.f32 [%rd19], %f13;

L_HCD_EXIT:
    ret;
}

// ============================================================================
// 9. q4_gguf_hc_up_gate_mix_q8_0_soa_f32
//    Grid: (ceil(h / 8), m, 1), Block: (128, 1, 1) (8 half-warps of 16 lanes!)
//    Inline-quantizes `d_hc_down[t, 0..256]` into 288 B SMEM (ZERO quant launch!),
//    computes all `c = 0..hc_c-1` Q8_0_SOA dp4a dots + sigmoid(up) * xn + mean_c
//    with ZERO `d_hc_up` DRAM traffic (`0-ULP` BI across all `m >= 1`)!
//    Requires `lr == 256`.
// ============================================================================
.visible .entry q4_gguf_hc_up_gate_mix_q8_0_soa_f32(
    .param .u64 p_d_down,
    .param .u64 p_w_up_soa,
    .param .u64 p_xn,
    .param .u64 p_out,
    .param .u32 p_m,
    .param .u32 p_h,
    .param .u32 p_hc_c
) {
    .shared .align 16 .u32 s_qx[64]; // 256 B
    .shared .align 16 .f32 s_dx[8];  // 32 B

    .reg .pred %p<6>;
    .reg .b16 %h<2>;
    .reg .s32 %rs<4>;
    .reg .u32 %r<28>;
    .reg .u64 %rd<18>;
    .reg .f32 %f<18>;

    ld.param.u64 %rd0, [p_d_down];
    ld.param.u64 %rd1, [p_w_up_soa];
    ld.param.u64 %rd2, [p_xn];
    ld.param.u64 %rd3, [p_out];
    ld.param.u32 %r0, [p_m];
    ld.param.u32 %r1, [p_h];
    ld.param.u32 %r2, [p_hc_c];

    mov.u32 %r3, %ctaid.y;          // t
    setp.ge.u32 %p0, %r3, %r0;
    @%p0 bra L_HCU_EXIT;            // CTA-uniform

    mov.u32 %r4, %tid.x;
    shr.u32 %r5, %r4, 4;            // hw = 0..7 (both block idx in Phase 1 AND col offset in Phase 2)
    and.b32 %r6, %r4, 15;           // l16 = 0..15

    // --- Phase 1: Inline Q8_1 quantization of d_down[t, 0..256] ---
    shl.b32 %r7, %r3, 8;            // t * 256
    shl.b32 %r8, %r5, 5;            // hw * 32
    add.u32 %r9, %r7, %r8;
    add.u32 %r9, %r9, %r6;          // idx0 = t*256 + hw*32 + l16
    cvt.u64.u32 %rd4, %r9;
    shl.b64 %rd4, %rd4, 2;
    add.u64 %rd4, %rd0, %rd4;
    ld.global.nc.f32 %f0, [%rd4];
    ld.global.nc.f32 %f1, [%rd4+64]; // +16 floats = +64 B
    abs.f32 %f2, %f0;
    abs.f32 %f3, %f1;
    max.f32 %f2, %f2, %f3;
    shfl.sync.bfly.b32 %f3, %f2, 8, 0x1f, 0xffffffff; max.f32 %f2, %f2, %f3;
    shfl.sync.bfly.b32 %f3, %f2, 4, 0x1f, 0xffffffff; max.f32 %f2, %f2, %f3;
    shfl.sync.bfly.b32 %f3, %f2, 2, 0x1f, 0xffffffff; max.f32 %f2, %f2, %f3;
    shfl.sync.bfly.b32 %f3, %f2, 1, 0x1f, 0xffffffff; max.f32 %f2, %f2, %f3;

    div.rn.f32 %f4, %f2, 0f42FE0000; // d = amax / 127.0
    setp.gt.f32 %p1, %f2, 0f00000000;
    mov.f32 %f5, 0f00000000;
    @%p1 div.rn.f32 %f5, 0f42FE0000, %f2; // inv_d = 127.0 / amax

    mul.rn.f32 %f6, %f0, %f5; cvt.rni.s32.f32 %rs0, %f6; min.s32 %rs0, %rs0, 127; max.s32 %rs0, %rs0, -127;
    mul.rn.f32 %f7, %f1, %f5; cvt.rni.s32.f32 %rs1, %f7; min.s32 %rs1, %rs1, 127; max.s32 %rs1, %rs1, -127;
    add.u32 %r10, %r8, %r6;         // hw*32 + l16
    mov.u64 %rd5, s_qx; cvt.u64.u32 %rd6, %r10; add.u64 %rd5, %rd5, %rd6;
    st.shared.u8 [%rd5], %rs0;
    st.shared.u8 [%rd5+16], %rs1;

    setp.eq.u32 %p2, %r6, 0;
    @!%p2 bra L_HCU_SYNC;
    mov.u64 %rd5, s_dx; mul.wide.u32 %rd6, %r5, 4; add.u64 %rd5, %rd5, %rd6;
    st.shared.f32 [%rd5], %f4;

L_HCU_SYNC:
    bar.sync 0;

    // --- Phase 2: Fused hc.up (Q8_0_SOA, k=256) + sigmoid + mean_c(g * xn) ---
    mov.u32 %r11, %ctaid.x;
    shl.b32 %r11, %r11, 3;
    add.u32 %r11, %r11, %r5;        // col = ctaid.x * 8 + hw
    setp.ge.u32 %p3, %r11, %r1;
    @%p3 bra L_HCU_EXIT;

    // Preload s_qx[l16*16..+16] and s_dx[l16>>1] ONCE across all c = 0..hc_c-1
    shl.b32 %r12, %r6, 4;           // l16 * 16
    mov.u64 %rd5, s_qx; cvt.u64.u32 %rd6, %r12; add.u64 %rd5, %rd5, %rd6;
    ld.shared.v4.u32 {%r16, %r17, %r18, %r19}, [%rd5];
    shr.u32 %r13, %r6, 1;           // blk = l16 >> 1 (0..7)
    mov.u64 %rd5, s_dx; mul.wide.u32 %rd6, %r13, 4; add.u64 %rd5, %rd5, %rd6;
    ld.shared.f32 %f8, [%rd5];      // dx

    mul.lo.u32 %r14, %r2, %r1;      // n_tot = hc_c * h
    mul.wide.u32 %rd7, %r14, 256;
    add.u64 %rd7, %rd1, %rd7;       // d_base = w_up + hc_c * h * 256
    mul.lo.u32 %r15, %r3, %r14;     // t * hc_c * h

    mov.f32 %f14, 0f00000000;       // mix accumulator
    mov.u32 %r20, 0;                // c = 0..hc_c-1
L_HCU_CLOOP:
    setp.ge.u32 %p4, %r20, %r2;
    @%p4 bra L_HCU_STORE;
    mad.lo.u32 %r21, %r20, %r1, %r11; // w_row = c * h + col
    mul.wide.u32 %rd8, %r21, 256;
    cvt.u64.u32 %rd9, %r12;
    add.u64 %rd8, %rd8, %rd9;
    add.u64 %rd8, %rd1, %rd8;       // w_qs ptr
    ld.global.nc.v4.u32 {%r22, %r23, %r24, %r25}, [%rd8];

    shl.b32 %r26, %r21, 3;          // w_row * 8
    add.u32 %r26, %r26, %r13;
    mul.wide.u32 %rd10, %r26, 2;
    add.u64 %rd10, %rd7, %rd10;     // w_d ptr
    ld.global.nc.b16 %h0, [%rd10]; cvt.f32.f16 %f9, %h0;

    mov.s32 %rs2, 0;
    dp4a.s32.s32 %rs2, %r22, %r16, %rs2;
    dp4a.s32.s32 %rs2, %r23, %r17, %rs2;
    dp4a.s32.s32 %rs2, %r24, %r18, %rs2;
    dp4a.s32.s32 %rs2, %r25, %r19, %rs2;
    mul.rn.f32 %f10, %f9, %f8;
    cvt.rn.f32.s32 %f11, %rs2;
    mul.rn.f32 %f10, %f10, %f11;

    shfl.sync.bfly.b32 %f11, %f10, 8, 0x1f, 0xffffffff; add.rn.f32 %f10, %f10, %f11;
    shfl.sync.bfly.b32 %f11, %f10, 4, 0x1f, 0xffffffff; add.rn.f32 %f10, %f10, %f11;
    shfl.sync.bfly.b32 %f11, %f10, 2, 0x1f, 0xffffffff; add.rn.f32 %f10, %f10, %f11;
    shfl.sync.bfly.b32 %f11, %f10, 1, 0x1f, 0xffffffff; add.rn.f32 %f10, %f10, %f11;

    @!%p2 bra L_HCU_CNEXT;
    // sigmoid(up) * xn[t, c, col]
    abs.f32 %f12, %f10;
    mul.rn.f32 %f12, %f12, 0fBFB8AA3B;
    ex2.approx.f32 %f12, %f12;
    add.rn.f32 %f13, 0f3F800000, %f12;
    setp.ge.f32 %p5, %f10, 0f00000000;
    selp.f32 %f15, 0f3F800000, %f12, %p5;
    div.rn.f32 %f15, %f15, %f13;    // g = sigmoid(up)
    add.u32 %r27, %r15, %r21;
    mul.wide.u32 %rd11, %r27, 4;
    add.u64 %rd11, %rd2, %rd11;
    ld.global.nc.f32 %f16, [%rd11]; // xn
    fma.rn.f32 %f14, %f15, %f16, %f14;

L_HCU_CNEXT:
    add.u32 %r20, %r20, 1;
    bra L_HCU_CLOOP;

L_HCU_STORE:
    @!%p2 bra L_HCU_EXIT;
    cvt.rn.f32.u32 %f17, %r2;
    div.rn.f32 %f14, %f14, %f17;
    mul.wide.u32 %rd12, %r3, %r1;
    cvt.u64.u32 %rd13, %r11;
    add.u64 %rd12, %rd12, %rd13;
    shl.b64 %rd12, %rd12, 2;
    add.u64 %rd12, %rd3, %rd12;
    st.global.f32 [%rd12], %f14;

L_HCU_EXIT:
    ret;
}

// ============================================================================
// 10. q4_gguf_shared_gu_swiglu_q8_0_soa_f32
//     Grid: (ceil(sh_id / 4) + 1, m, 1), Block: (128, 1, 1) (4 warps)
//     Fuses shared_gate + shared_up + SwiGLU (Q8_0_SOA dp4a, 2,304 B SMEM shared
//     across both gate & up AND all 4 warps!) + shared_expert_gate scalar BF16 dot
//     + sigmoid in ONE launch (`0-ULP` BI across all `m >= 1`, requires `h <= 2048`).
// ============================================================================
.visible .entry q4_gguf_shared_gu_swiglu_q8_0_soa_f32(
    .param .u64 p_qx,
    .param .u64 p_meta,
    .param .u64 p_x_f32,
    .param .u64 p_gw_soa,
    .param .u64 p_uw_soa,
    .param .u64 p_out_act,
    .param .u64 p_w_scalar_bf16,
    .param .u64 p_out_scalar,
    .param .u32 p_m,
    .param .u32 p_sh_id,
    .param .u32 p_h
) {
    .shared .align 16 .u32 s_qx[512]; // 2048 B
    .shared .align 16 .f32 s_dx[64];  // 256 B

    .reg .pred %p<8>;
    .reg .b16 %h<2>;
    .reg .s32 %rs<2>;
    .reg .u32 %r<34>;
    .reg .u64 %rd<22>;
    .reg .f32 %f<18>;

    ld.param.u64 %rd0, [p_qx];
    ld.param.u64 %rd1, [p_meta];
    ld.param.u64 %rd2, [p_x_f32];
    ld.param.u64 %rd3, [p_gw_soa];
    ld.param.u64 %rd4, [p_uw_soa];
    ld.param.u64 %rd5, [p_out_act];
    ld.param.u64 %rd6, [p_w_scalar_bf16];
    ld.param.u64 %rd7, [p_out_scalar];
    ld.param.u32 %r0, [p_m];
    ld.param.u32 %r1, [p_sh_id];
    ld.param.u32 %r2, [p_h];

    mov.u32 %r3, %ctaid.y;          // t
    setp.ge.u32 %p0, %r3, %r0;
    @%p0 bra L_SGU_EXIT;            // CTA-uniform

    mov.u32 %r4, %tid.x;
    shr.u32 %r5, %r4, 5;            // warp = 0..3
    and.b32 %r6, %r4, 31;           // lane = 0..31

    add.u32 %r7, %r1, 3;
    shr.u32 %r7, %r7, 2;            // n_gu_ctas = ceil(sh_id / 4)
    mov.u32 %r8, %ctaid.x;
    setp.ge.u32 %p1, %r8, %r7;      // CTA-uniform scalar branch?
    @%p1 bra L_SGU_SCALAR;

    // --- Normal CTAs: cooperative load of qx[t, 0..h] + dx[t, 0..h/32] into SMEM ---
    shl.b32 %r9, %r4, 4;            // tid * 16
    setp.lt.u32 %p2, %r9, %r2;
    @!%p2 bra L_SGU_LDDX;
    mul.wide.u32 %rd8, %r3, %r2;
    cvt.u64.u32 %rd9, %r9;
    add.u64 %rd8, %rd8, %rd9;
    add.u64 %rd8, %rd0, %rd8;
    ld.global.nc.v4.u32 {%r16, %r17, %r18, %r19}, [%rd8];
    mov.u64 %rd10, s_qx; add.u64 %rd10, %rd10, %rd9;
    st.shared.v4.u32 [%rd10], {%r16, %r17, %r18, %r19};

L_SGU_LDDX:
    shr.u32 %r10, %r2, 5;           // nb = h / 32 (<= 64)
    setp.lt.u32 %p2, %r4, %r10;
    @!%p2 bra L_SGU_SYNC;
    mul.lo.u32 %r11, %r3, %r10;
    add.u32 %r11, %r11, %r4;
    mul.wide.u32 %rd8, %r11, 8;
    add.u64 %rd8, %rd1, %rd8;
    ld.global.nc.f32 %f0, [%rd8];
    mov.u64 %rd10, s_dx; mul.wide.u32 %rd9, %r4, 4; add.u64 %rd10, %rd10, %rd9;
    st.shared.f32 [%rd10], %f0;

L_SGU_SYNC:
    bar.sync 0;

    shl.b32 %r12, %r8, 2;
    add.u32 %r12, %r12, %r5;        // row = ctaid.x * 4 + warp
    setp.ge.u32 %p3, %r12, %r1;
    @%p3 bra L_SGU_EXIT;

    // Single-pass gate + up dot sharing SMEM s_qx & s_dx
    mul.wide.u32 %rd8, %r1, %r2;    // sh_id * h
    add.u64 %rd9, %rd3, %rd8;       // gw_d_base
    add.u64 %rd10, %rd4, %rd8;      // uw_d_base
    shr.u32 %r13, %r6, 1;           // blk_local = lane >> 1
    shl.b32 %r14, %r6, 4;           // lane * 16
    mul.wide.u32 %rd11, %r12, %r2;
    cvt.u64.u32 %rd12, %r14;
    add.u64 %rd11, %rd11, %rd12;
    add.u64 %rd13, %rd3, %rd11;     // gw_qs
    add.u64 %rd14, %rd4, %rd11;     // uw_qs
    mul.lo.u32 %r15, %r12, %r10;
    add.u32 %r15, %r15, %r13;
    mul.wide.u32 %rd15, %r15, 2;
    add.u64 %rd16, %rd9, %rd15;     // gw_d
    add.u64 %rd17, %rd10, %rd15;    // uw_d
    mov.u64 %rd18, s_qx; add.u64 %rd18, %rd18, %rd12;
    mov.u64 %rd19, s_dx; mul.wide.u32 %rd20, %r13, 4; add.u64 %rd19, %rd19, %rd20;

    mov.f32 %f0, 0f00000000;        // g_acc
    mov.f32 %f1, 0f00000000;        // u_acc
    mov.u32 %r20, 0;
L_SGU_LOOP:
    setp.ge.u32 %p4, %r20, %r2;
    @%p4 bra L_SGU_RED;
    add.u32 %r21, %r20, %r14;
    setp.ge.u32 %p5, %r21, %r2;
    @%p5 bra L_SGU_RED;
    ld.shared.v4.u32 {%r22, %r23, %r24, %r25}, [%rd18];
    ld.shared.f32 %f2, [%rd19];     // dx

    ld.global.nc.v4.u32 {%r26, %r27, %r28, %r29}, [%rd13];
    ld.global.nc.b16 %h0, [%rd16]; cvt.f32.f16 %f3, %h0;
    mov.s32 %rs0, 0;
    dp4a.s32.s32 %rs0, %r26, %r22, %rs0;
    dp4a.s32.s32 %rs0, %r27, %r23, %rs0;
    dp4a.s32.s32 %rs0, %r28, %r24, %rs0;
    dp4a.s32.s32 %rs0, %r29, %r25, %rs0;
    mul.rn.f32 %f4, %f3, %f2; cvt.rn.f32.s32 %f5, %rs0; fma.rn.f32 %f0, %f4, %f5, %f0;

    ld.global.nc.v4.u32 {%r26, %r27, %r28, %r29}, [%rd14];
    ld.global.nc.b16 %h1, [%rd17]; cvt.f32.f16 %f3, %h1;
    mov.s32 %rs1, 0;
    dp4a.s32.s32 %rs1, %r26, %r22, %rs1;
    dp4a.s32.s32 %rs1, %r27, %r23, %rs1;
    dp4a.s32.s32 %rs1, %r28, %r24, %rs1;
    dp4a.s32.s32 %rs1, %r29, %r25, %rs1;
    mul.rn.f32 %f4, %f3, %f2; cvt.rn.f32.s32 %f5, %rs1; fma.rn.f32 %f1, %f4, %f5, %f1;

    add.u64 %rd13, %rd13, 512;
    add.u64 %rd14, %rd14, 512;
    add.u64 %rd16, %rd16, 32;
    add.u64 %rd17, %rd17, 32;
    add.u64 %rd18, %rd18, 512;
    add.u64 %rd19, %rd19, 64;
    add.u32 %r20, %r20, 512;
    bra L_SGU_LOOP;

L_SGU_RED:
    shfl.sync.bfly.b32 %f6, %f0, 16, 0x1f, 0xffffffff; add.rn.f32 %f0, %f0, %f6;
    shfl.sync.bfly.b32 %f6, %f0,  8, 0x1f, 0xffffffff; add.rn.f32 %f0, %f0, %f6;
    shfl.sync.bfly.b32 %f6, %f0,  4, 0x1f, 0xffffffff; add.rn.f32 %f0, %f0, %f6;
    shfl.sync.bfly.b32 %f6, %f0,  2, 0x1f, 0xffffffff; add.rn.f32 %f0, %f0, %f6;
    shfl.sync.bfly.b32 %f6, %f0,  1, 0x1f, 0xffffffff; add.rn.f32 %f0, %f0, %f6;

    shfl.sync.bfly.b32 %f6, %f1, 16, 0x1f, 0xffffffff; add.rn.f32 %f1, %f1, %f6;
    shfl.sync.bfly.b32 %f6, %f1,  8, 0x1f, 0xffffffff; add.rn.f32 %f1, %f1, %f6;
    shfl.sync.bfly.b32 %f6, %f1,  4, 0x1f, 0xffffffff; add.rn.f32 %f1, %f1, %f6;
    shfl.sync.bfly.b32 %f6, %f1,  2, 0x1f, 0xffffffff; add.rn.f32 %f1, %f1, %f6;
    shfl.sync.bfly.b32 %f6, %f1,  1, 0x1f, 0xffffffff; add.rn.f32 %f1, %f1, %f6;

    setp.ne.u32 %p6, %r6, 0;
    @%p6 bra L_SGU_EXIT;
    abs.f32 %f7, %f0;
    mul.rn.f32 %f7, %f7, 0fBFB8AA3B;
    ex2.approx.f32 %f7, %f7;
    add.rn.f32 %f8, 0f3F800000, %f7;
    setp.ge.f32 %p7, %f0, 0f00000000;
    selp.f32 %f9, 0f3F800000, %f7, %p7;
    div.rn.f32 %f9, %f9, %f8;
    mul.rn.f32 %f10, %f0, %f9;      // SiLU(g)
    mul.rn.f32 %f10, %f10, %f1;     // SiLU(g) * u
    mul.wide.u32 %rd21, %r3, %r1;
    cvt.u64.u32 %rd20, %r12;
    add.u64 %rd21, %rd21, %rd20;
    shl.b64 %rd21, %rd21, 2;
    add.u64 %rd21, %rd5, %rd21;
    st.global.f32 [%rd21], %f10;
    bra L_SGU_EXIT;

    // --- Scalar Gate CTA: BF16 dot(w_scalar, x_f32[t]) -> sigmoid(dot) ---
L_SGU_SCALAR:
    setp.eq.u64 %p2, %rd6, 0;
    @%p2 bra L_SGU_EXIT;
    setp.eq.u64 %p2, %rd7, 0;
    @%p2 bra L_SGU_EXIT;
    shr.u32 %r10, %r2, 2;           // k_per_w = h / 4
    mul.lo.u32 %r11, %r5, %r10;     // k_start
    add.u32 %r12, %r11, %r10;       // k_end
    shl.b32 %r13, %r6, 2;
    add.u32 %r13, %r11, %r13;       // k = k_start + lane * 4
    mul.wide.u32 %rd8, %r3, %r2;
    shl.b64 %rd8, %rd8, 2;
    add.u64 %rd8, %rd2, %rd8;       // x_row
    mov.f32 %f0, 0f00000000;
L_SGU_SLOOP:
    setp.ge.u32 %p3, %r13, %r12;
    @%p3 bra L_SGU_SRED;
    cvt.u64.u32 %rd9, %r13;
    shl.b64 %rd10, %rd9, 1;
    add.u64 %rd10, %rd6, %rd10;
    ld.global.nc.v2.u32 {%r16, %r17}, [%rd10];
    shl.b64 %rd11, %rd9, 2;
    add.u64 %rd11, %rd8, %rd11;
    ld.global.nc.v4.f32 {%f1, %f2, %f3, %f4}, [%rd11];
    shl.b32 %r18, %r16, 16; mov.b32 %f5, %r18; fma.rn.f32 %f0, %f5, %f1, %f0;
    and.b32 %r18, %r16, 0xFFFF0000; mov.b32 %f5, %r18; fma.rn.f32 %f0, %f5, %f2, %f0;
    shl.b32 %r18, %r17, 16; mov.b32 %f5, %r18; fma.rn.f32 %f0, %f5, %f3, %f0;
    and.b32 %r18, %r17, 0xFFFF0000; mov.b32 %f5, %r18; fma.rn.f32 %f0, %f5, %f4, %f0;
    add.u32 %r13, %r13, 128;
    bra L_SGU_SLOOP;
L_SGU_SRED:
    shfl.sync.bfly.b32 %f6, %f0, 16, 0x1f, 0xffffffff; add.rn.f32 %f0, %f0, %f6;
    shfl.sync.bfly.b32 %f6, %f0,  8, 0x1f, 0xffffffff; add.rn.f32 %f0, %f0, %f6;
    shfl.sync.bfly.b32 %f6, %f0,  4, 0x1f, 0xffffffff; add.rn.f32 %f0, %f0, %f6;
    shfl.sync.bfly.b32 %f6, %f0,  2, 0x1f, 0xffffffff; add.rn.f32 %f0, %f0, %f6;
    shfl.sync.bfly.b32 %f6, %f0,  1, 0x1f, 0xffffffff; add.rn.f32 %f0, %f0, %f6;
    setp.eq.u32 %p4, %r6, 0;
    @!%p4 bra L_SGU_SSYNC;
    mov.u64 %rd12, s_dx; mul.wide.u32 %rd13, %r5, 4; add.u64 %rd12, %rd12, %rd13;
    st.shared.f32 [%rd12], %f0;
L_SGU_SSYNC:
    bar.sync 0;
    setp.ne.u32 %p5, %r4, 0;
    @%p5 bra L_SGU_EXIT;
    mov.u64 %rd12, s_dx;
    ld.shared.f32 %f7, [%rd12];
    ld.shared.f32 %f8, [%rd12+4];  add.rn.f32 %f7, %f7, %f8;
    ld.shared.f32 %f8, [%rd12+8];  add.rn.f32 %f7, %f7, %f8;
    ld.shared.f32 %f8, [%rd12+12]; add.rn.f32 %f7, %f7, %f8;
    abs.f32 %f9, %f7;
    mul.rn.f32 %f9, %f9, 0fBFB8AA3B;
    ex2.approx.f32 %f9, %f9;
    add.rn.f32 %f10, 0f3F800000, %f9;
    setp.ge.f32 %p6, %f7, 0f00000000;
    selp.f32 %f11, 0f3F800000, %f9, %p6;
    div.rn.f32 %f11, %f11, %f10;    // sigmoid(dot)
    mul.wide.u32 %rd14, %r3, 4;
    add.u64 %rd14, %rd7, %rd14;
    st.global.f32 [%rd14], %f11;

L_SGU_EXIT:
    ret;
}
"#;
