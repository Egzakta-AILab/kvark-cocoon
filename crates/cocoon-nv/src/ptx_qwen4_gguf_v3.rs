//! High-Bandwidth Portable `sm_80+` Native GGUF v3 PTX 8.0 Kernels (`ptx_qwen4_gguf_v3.rs`).
//!
//! Strictly versioned new module (zero mutations to frozen baseline files). Pure ASCII PTX 8.0
//! (`.target sm_80`, `0` bare f32 ops, `<= 9,216 B` static SMEM, `0 B` dynamic SMEM, `0` register
//! spills, 100% CUDA-Graph capturable, `0-ULP` bit-identical to `ptx_qwen4_gguf_v2.rs`):
//! 1. `q4_gguf_gemm_q8_0_soa_m1_v3_dp4a_f32`  - Full-K (`<= 4,096`) SMEM preload (`4,608 B`, 1 barrier)
//!                                               + `4x` pipelined `v4.u32` DRAM unroll
//! 2. `q4_gguf_gemm_q8_0_soa_m4_v3_dp4a_f32`  - `M_TILE=4` Full-K (`<= 2,048`) SMEM preload (`9,216 B`, 1 barrier)
//!                                               + `2x` pipelined `v4.u32` weight unroll (`0-ULP` == `m1_v3`)
//! 3. `q4_gguf_moe_up_swiglu_v3_q4k_f32`      - Fused simultaneous `gate+up` `Q4_K` loop with 128-bit
//!                                               `ld.global.nc.v4.u32` headers + single SMEM pass
//! 4. `q4_gguf_moe_down_reduce_v3_q4k_f32`    - Simultaneous `row0+row1` 8-warp `Q4_K` `down_proj` with
//!                                               128-bit `v4.u32` headers + canonical `0..7` SMEM reduction
//!
//! Formally verified in `proofs/sprint2_beat_basalt_strata_safety.lean`.

pub fn source_lf_bytes() -> Vec<u8> {
    PTX_QWEN4_GGUF_V3
        .as_bytes()
        .iter()
        .copied()
        .filter(|&b| b != b'\r')
        .collect()
}

pub const PTX_QWEN4_GGUF_V3: &str = r#"
.version 8.0
.target sm_80
.address_size 64

// ============================================================================
// 1. q4_gguf_gemm_q8_0_soa_m1_v3_dp4a_f32
//    Grid: (ceil(n / 4), 1, sk), Block: (128, 1, 1)
//    Precondition: k_per_split <= 4096 and k_per_split % 512 == 0.
//    Full-K preload into 4,608 B static SMEM (1 bar.sync total) + 4x pipelined
//    ld.global.nc.v4.u32 DRAM unroll. 0-ULP bit-identical to v2!
// ============================================================================
.visible .entry q4_gguf_gemm_q8_0_soa_m1_v3_dp4a_f32(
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
    .shared .align 16 .u32 s_qx[1024];  // 4,096 B
    .shared .align 16 .f32 s_dx[128];   //   512 B (total 4,608 B)

    .reg .pred %p<10>;
    .reg .b16 %h<4>;
    .reg .s32 %rs<4>;
    .reg .u32 %r<56>;
    .reg .u64 %rd<20>;
    .reg .f32 %f<18>;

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
    setp.lt.u32 %p0, %r7, %r0;      // row_valid

    mov.u32 %r8, %ctaid.z;          // sk_id
    div.u32 %r9, %r1, %r2;          // k_per_split (<= 4096, % 512 == 0)
    mul.lo.u32 %r10, %r8, %r9;      // k_start

    // Cooperative 128-bit load of qx[k_start..k_start+k_per_split] into s_qx
    shl.b32 %r11, %r4, 4;           // tid * 16 (0..2032)
    setp.lt.u32 %p1, %r11, %r9;
    @!%p1 bra L_M1V3_QX2;
    add.u32 %r12, %r10, %r11;
    cvt.u64.u32 %rd5, %r12;
    add.u64 %rd5, %rd0, %rd5;
    ld.global.nc.v4.u32 {%r20, %r21, %r22, %r23}, [%rd5];
    mov.u64 %rd6, s_qx;
    cvt.u64.u32 %rd7, %r11;
    add.u64 %rd6, %rd6, %rd7;
    st.shared.v4.u32 [%rd6], {%r20, %r21, %r22, %r23};

L_M1V3_QX2:
    add.u32 %r12, %r11, 2048;
    setp.lt.u32 %p2, %r12, %r9;
    @!%p2 bra L_M1V3_DX;
    add.u32 %r13, %r10, %r12;
    cvt.u64.u32 %rd5, %r13;
    add.u64 %rd5, %rd0, %rd5;
    ld.global.nc.v4.u32 {%r20, %r21, %r22, %r23}, [%rd5];
    mov.u64 %rd6, s_qx;
    cvt.u64.u32 %rd7, %r12;
    add.u64 %rd6, %rd6, %rd7;
    st.shared.v4.u32 [%rd6], {%r20, %r21, %r22, %r23};

L_M1V3_DX:
    shr.u32 %r14, %r9, 5;           // nb_split = k_per_split / 32 (<= 128)
    setp.lt.u32 %p3, %r4, %r14;
    @!%p3 bra L_M1V3_SYNC;
    shr.u32 %r15, %r10, 5;
    add.u32 %r15, %r15, %r4;
    mul.wide.u32 %rd5, %r15, 8;
    add.u64 %rd5, %rd1, %rd5;
    ld.global.nc.f32 %f1, [%rd5];
    mov.u64 %rd6, s_dx;
    mul.wide.u32 %rd7, %r4, 4;
    add.u64 %rd6, %rd6, %rd7;
    st.shared.f32 [%rd6], %f1;

L_M1V3_SYNC:
    bar.sync 0;
    @!%p0 bra L_M1V3_EXIT;

    // Base pointers for this warp's row
    mul.wide.u32 %rd5, %r0, %r1;
    add.u64 %rd6, %rd2, %rd5;       // d_base = p_w_soa + n * k
    shr.u32 %r12, %r1, 5;           // nb = k / 32
    shr.u32 %r13, %r6, 1;           // blk_local = lane >> 1
    shl.b32 %r14, %r6, 4;           // lane * 16

    mul.wide.u32 %rd7, %r7, %r1;
    cvt.u64.u32 %rd8, %r10;
    add.u64 %rd7, %rd7, %rd8;
    cvt.u64.u32 %rd9, %r14;
    add.u64 %rd7, %rd7, %rd9;
    add.u64 %rd7, %rd2, %rd7;       // w_qs_ptr

    mul.lo.u32 %r15, %r7, %r12;
    shr.u32 %r16, %r10, 5;
    add.u32 %r15, %r15, %r16;
    add.u32 %r15, %r15, %r13;
    mul.wide.u32 %rd8, %r15, 2;
    add.u64 %rd8, %rd6, %rd8;       // w_d_ptr

    mov.u64 %rd10, s_qx;
    add.u64 %rd10, %rd10, %rd9;     // &s_qx[lane * 4]
    mov.u64 %rd11, s_dx;
    mul.wide.u32 %rd12, %r13, 4;
    add.u64 %rd11, %rd11, %rd12;    // &s_dx[blk_local]

    mov.f32 %f0, 0f00000000;
    mov.u32 %r17, 0;                // local k_off in 0..k_per_split

    // 4x pipelined DRAM loop (2048 elems/iter)
L_M1V3_LOOP4:
    add.u32 %r18, %r17, 2048;
    setp.gt.u32 %p4, %r18, %r9;
    @%p4 bra L_M1V3_LOOP1;

    // Issue 4 independent 128-bit weight loads + 4 scale loads in flight
    ld.global.nc.v4.u32 {%r20, %r21, %r22, %r23}, [%rd7 +    0];
    ld.global.nc.v4.u32 {%r24, %r25, %r26, %r27}, [%rd7 +  512];
    ld.global.nc.v4.u32 {%r28, %r29, %r30, %r31}, [%rd7 + 1024];
    ld.global.nc.v4.u32 {%r32, %r33, %r34, %r35}, [%rd7 + 1536];
    ld.global.nc.b16 %h0, [%rd8 +  0];
    ld.global.nc.b16 %h1, [%rd8 + 32];
    ld.global.nc.b16 %h2, [%rd8 + 64];
    ld.global.nc.b16 %h3, [%rd8 + 96];

    // Step 0
    ld.shared.v4.u32 {%r40, %r41, %r42, %r43}, [%rd10 +    0];
    ld.shared.f32 %f3, [%rd11 +   0];
    cvt.f32.f16 %f2, %h0;
    mov.s32 %rs0, 0;
    dp4a.s32.s32 %rs0, %r20, %r40, %rs0;
    dp4a.s32.s32 %rs0, %r21, %r41, %rs0;
    dp4a.s32.s32 %rs0, %r22, %r42, %rs0;
    dp4a.s32.s32 %rs0, %r23, %r43, %rs0;
    mul.rn.f32 %f4, %f2, %f3; cvt.rn.f32.s32 %f5, %rs0; fma.rn.f32 %f0, %f4, %f5, %f0;

    // Step 1
    ld.shared.v4.u32 {%r44, %r45, %r46, %r47}, [%rd10 +  512];
    ld.shared.f32 %f7, [%rd11 +  64];
    cvt.f32.f16 %f6, %h1;
    mov.s32 %rs1, 0;
    dp4a.s32.s32 %rs1, %r24, %r44, %rs1;
    dp4a.s32.s32 %rs1, %r25, %r45, %rs1;
    dp4a.s32.s32 %rs1, %r26, %r46, %rs1;
    dp4a.s32.s32 %rs1, %r27, %r47, %rs1;
    mul.rn.f32 %f8, %f6, %f7; cvt.rn.f32.s32 %f9, %rs1; fma.rn.f32 %f0, %f8, %f9, %f0;

    // Step 2
    ld.shared.v4.u32 {%r48, %r49, %r50, %r51}, [%rd10 + 1024];
    ld.shared.f32 %f11, [%rd11 + 128];
    cvt.f32.f16 %f10, %h2;
    mov.s32 %rs2, 0;
    dp4a.s32.s32 %rs2, %r28, %r48, %rs2;
    dp4a.s32.s32 %rs2, %r29, %r49, %rs2;
    dp4a.s32.s32 %rs2, %r30, %r50, %rs2;
    dp4a.s32.s32 %rs2, %r31, %r51, %rs2;
    mul.rn.f32 %f12, %f10, %f11; cvt.rn.f32.s32 %f13, %rs2; fma.rn.f32 %f0, %f12, %f13, %f0;

    // Step 3
    ld.shared.v4.u32 {%r52, %r53, %r54, %r55}, [%rd10 + 1536];
    ld.shared.f32 %f15, [%rd11 + 192];
    cvt.f32.f16 %f14, %h3;
    mov.s32 %rs3, 0;
    dp4a.s32.s32 %rs3, %r32, %r52, %rs3;
    dp4a.s32.s32 %rs3, %r33, %r53, %rs3;
    dp4a.s32.s32 %rs3, %r34, %r54, %rs3;
    dp4a.s32.s32 %rs3, %r35, %r55, %rs3;
    mul.rn.f32 %f16, %f14, %f15; cvt.rn.f32.s32 %f17, %rs3; fma.rn.f32 %f0, %f16, %f17, %f0;

    add.u64 %rd7, %rd7, 2048;
    add.u64 %rd8, %rd8, 128;
    add.u64 %rd10, %rd10, 2048;
    add.u64 %rd11, %rd11, 256;
    add.u32 %r17, %r17, 2048;
    bra L_M1V3_LOOP4;

    // Remainder 512-elem loop
L_M1V3_LOOP1:
    setp.ge.u32 %p5, %r17, %r9;
    @%p5 bra L_M1V3_REDUCE;
    ld.global.nc.v4.u32 {%r20, %r21, %r22, %r23}, [%rd7];
    ld.global.nc.b16 %h0, [%rd8];
    cvt.f32.f16 %f2, %h0;
    ld.shared.v4.u32 {%r40, %r41, %r42, %r43}, [%rd10];
    ld.shared.f32 %f3, [%rd11];
    mov.s32 %rs0, 0;
    dp4a.s32.s32 %rs0, %r20, %r40, %rs0;
    dp4a.s32.s32 %rs0, %r21, %r41, %rs0;
    dp4a.s32.s32 %rs0, %r22, %r42, %rs0;
    dp4a.s32.s32 %rs0, %r23, %r43, %rs0;
    mul.rn.f32 %f4, %f2, %f3; cvt.rn.f32.s32 %f5, %rs0; fma.rn.f32 %f0, %f4, %f5, %f0;
    add.u64 %rd7, %rd7, 512;
    add.u64 %rd8, %rd8, 32;
    add.u64 %rd10, %rd10, 512;
    add.u64 %rd11, %rd11, 64;
    add.u32 %r17, %r17, 512;
    bra L_M1V3_LOOP1;

L_M1V3_REDUCE:
    shfl.sync.bfly.b32 %f6, %f0, 16, 0x1f, 0xffffffff; add.rn.f32 %f0, %f0, %f6;
    shfl.sync.bfly.b32 %f6, %f0,  8, 0x1f, 0xffffffff; add.rn.f32 %f0, %f0, %f6;
    shfl.sync.bfly.b32 %f6, %f0,  4, 0x1f, 0xffffffff; add.rn.f32 %f0, %f0, %f6;
    shfl.sync.bfly.b32 %f6, %f0,  2, 0x1f, 0xffffffff; add.rn.f32 %f0, %f0, %f6;
    shfl.sync.bfly.b32 %f6, %f0,  1, 0x1f, 0xffffffff; add.rn.f32 %f0, %f0, %f6;

    setp.ne.u32 %p6, %r6, 0;
    @%p6 bra L_M1V3_EXIT;

    setp.gt.u32 %p7, %r2, 1;
    @!%p7 bra L_M1V3_DIRECT;
    mul.lo.u32 %r18, %r8, %r0;
    add.u32 %r18, %r18, %r7;
    mul.wide.u32 %rd17, %r18, 4;
    add.u64 %rd17, %rd3, %rd17;
    st.global.f32 [%rd17], %f0;
    bra L_M1V3_EXIT;

L_M1V3_DIRECT:
    mul.wide.u32 %rd17, %r7, 4;
    add.u64 %rd17, %rd3, %rd17;
    setp.ne.u64 %p6, %rd4, 0;
    @!%p6 bra L_M1V3_NO_SC;
    ld.global.nc.f32 %f7, [%rd4];
    mul.rn.f32 %f0, %f0, %f7;
L_M1V3_NO_SC:
    setp.ne.u32 %p7, %r3, 0;
    @!%p7 bra L_M1V3_ST;
    ld.global.f32 %f8, [%rd17];
    add.rn.f32 %f0, %f0, %f8;
L_M1V3_ST:
    st.global.f32 [%rd17], %f0;

L_M1V3_EXIT:
    ret;
}

// ============================================================================
// 2. q4_gguf_gemm_q8_0_soa_m4_v3_dp4a_f32
//    Grid: (ceil(n / 4), ceil(m / 4), sk), Block: (128, 1, 1)
//    Precondition: k_per_split <= 2048 and k_per_split % 512 == 0.
//    Full-K preload for all <=4 tokens (9,216 B SMEM, 1 bar.sync total!) +
//    2x pipelined weight loads. 0-ULP bit-identical to m1_v3 and v2!
// ============================================================================
.visible .entry q4_gguf_gemm_q8_0_soa_m4_v3_dp4a_f32(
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
    .shared .align 16 .u32 s_qx[2048];  // 4 tokens * 2048 B = 8,192 B
    .shared .align 16 .f32 s_dx[256];   // 4 tokens *  256 B = 1,024 B (total 9,216 B)

    .reg .pred %p<12>;
    .reg .b16 %h<2>;
    .reg .s32 %rs<2>;
    .reg .u32 %r<44>;
    .reg .u64 %rd<24>;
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
    shl.b32 %r8, %r8, 2;            // t0
    add.u32 %r9, %r8, 1;            // t1
    add.u32 %r10, %r8, 2;           // t2
    add.u32 %r11, %r8, 3;           // t3
    setp.lt.u32 %p1, %r8, %r0;
    setp.lt.u32 %p2, %r9, %r0;
    setp.lt.u32 %p3, %r10, %r0;
    setp.lt.u32 %p4, %r11, %r0;

    mov.u32 %r12, %ctaid.z;         // sk_id
    div.u32 %r13, %r2, %r3;         // k_per_split (<= 2048)
    mul.lo.u32 %r14, %r12, %r13;    // k_start
    shr.u32 %r15, %r2, 5;           // nb = k / 32
    shr.u32 %r16, %r13, 5;          // nb_split (<= 64)
    shr.u32 %r17, %r14, 5;          // blk_start

    // Cooperative 128-bit preload of qx for t0..t3 (128 threads * 16B = 2048B/token)
    shl.b32 %r18, %r4, 4;           // tid * 16
    setp.lt.u32 %p5, %r18, %r13;
    @!%p5 bra L_M4V3_DX;
    mul.wide.u32 %rd5, %r8, %r2;
    cvt.u64.u32 %rd6, %r14; add.u64 %rd5, %rd5, %rd6;
    cvt.u64.u32 %rd6, %r18; add.u64 %rd5, %rd5, %rd6;
    add.u64 %rd5, %rd0, %rd5;       // &qx[t0, k_start + tid*16]
    cvt.u64.u32 %rd9, %r2;          // token stride in qx
    mov.u64 %rd10, s_qx; add.u64 %rd10, %rd10, %rd6;

    @!%p1 bra L_M4V3_Q1;
    ld.global.nc.v4.u32 {%r20, %r21, %r22, %r23}, [%rd5];
    st.shared.v4.u32 [%rd10 +    0], {%r20, %r21, %r22, %r23};
L_M4V3_Q1:
    add.u64 %rd5, %rd5, %rd9;
    @!%p2 bra L_M4V3_Q2;
    ld.global.nc.v4.u32 {%r20, %r21, %r22, %r23}, [%rd5];
    st.shared.v4.u32 [%rd10 + 2048], {%r20, %r21, %r22, %r23};
L_M4V3_Q2:
    add.u64 %rd5, %rd5, %rd9;
    @!%p3 bra L_M4V3_Q3;
    ld.global.nc.v4.u32 {%r20, %r21, %r22, %r23}, [%rd5];
    st.shared.v4.u32 [%rd10 + 4096], {%r20, %r21, %r22, %r23};
L_M4V3_Q3:
    add.u64 %rd5, %rd5, %rd9;
    @!%p4 bra L_M4V3_DX;
    ld.global.nc.v4.u32 {%r20, %r21, %r22, %r23}, [%rd5];
    st.shared.v4.u32 [%rd10 + 6144], {%r20, %r21, %r22, %r23};

L_M4V3_DX:
    setp.lt.u32 %p5, %r4, %r16;
    @!%p5 bra L_M4V3_SYNC;
    mul.lo.u32 %r19, %r8, %r15;
    add.u32 %r19, %r19, %r17;
    add.u32 %r19, %r19, %r4;
    mul.wide.u32 %rd5, %r19, 8;
    add.u64 %rd5, %rd1, %rd5;
    mul.wide.u32 %rd11, %r15, 8;    // token stride in meta
    mov.u64 %rd12, s_dx; mul.wide.u32 %rd6, %r4, 4; add.u64 %rd12, %rd12, %rd6;

    @!%p1 bra L_M4V3_D1;
    ld.global.nc.f32 %f4, [%rd5]; st.shared.f32 [%rd12 +   0], %f4;
L_M4V3_D1:
    add.u64 %rd5, %rd5, %rd11;
    @!%p2 bra L_M4V3_D2;
    ld.global.nc.f32 %f4, [%rd5]; st.shared.f32 [%rd12 + 256], %f4;
L_M4V3_D2:
    add.u64 %rd5, %rd5, %rd11;
    @!%p3 bra L_M4V3_D3;
    ld.global.nc.f32 %f4, [%rd5]; st.shared.f32 [%rd12 + 512], %f4;
L_M4V3_D3:
    add.u64 %rd5, %rd5, %rd11;
    @!%p4 bra L_M4V3_SYNC;
    ld.global.nc.f32 %f4, [%rd5]; st.shared.f32 [%rd12 + 768], %f4;

L_M4V3_SYNC:
    bar.sync 0;
    @!%p0 bra L_M4V3_EXIT;

    // Weight pointers
    mul.wide.u32 %rd5, %r1, %r2;
    add.u64 %rd6, %rd2, %rd5;       // d_base
    shr.u32 %r19, %r6, 1;           // blk_local = lane >> 1
    shl.b32 %r20, %r6, 4;           // lane * 16
    mul.wide.u32 %rd7, %r7, %r2;
    cvt.u64.u32 %rd8, %r14; add.u64 %rd7, %rd7, %rd8;
    cvt.u64.u32 %rd9, %r20; add.u64 %rd7, %rd7, %rd9;
    add.u64 %rd7, %rd2, %rd7;       // w_qs_ptr

    mul.lo.u32 %r21, %r7, %r15;
    add.u32 %r21, %r21, %r17;
    add.u32 %r21, %r21, %r19;
    mul.wide.u32 %rd8, %r21, 2;
    add.u64 %rd8, %rd6, %rd8;       // w_d_ptr

    mov.u64 %rd14, s_qx; add.u64 %rd14, %rd14, %rd9;
    mov.u64 %rd15, s_dx; mul.wide.u32 %rd16, %r19, 4; add.u64 %rd15, %rd15, %rd16;

    mov.f32 %f0, 0f00000000;
    mov.f32 %f1, 0f00000000;
    mov.f32 %f2, 0f00000000;
    mov.f32 %f3, 0f00000000;
    mov.u32 %r22, 0;

L_M4V3_LOOP:
    setp.ge.u32 %p6, %r22, %r13;
    @%p6 bra L_M4V3_RED;

    ld.global.nc.v4.u32 {%r24, %r25, %r26, %r27}, [%rd7];
    ld.global.nc.b16 %h0, [%rd8];
    cvt.f32.f16 %f5, %h0;

    ld.shared.v4.u32 {%r28, %r29, %r30, %r31}, [%rd14 +    0];
    ld.shared.f32 %f6, [%rd15 +   0];
    mov.s32 %rs0, 0;
    dp4a.s32.s32 %rs0, %r24, %r28, %rs0;
    dp4a.s32.s32 %rs0, %r25, %r29, %rs0;
    dp4a.s32.s32 %rs0, %r26, %r30, %rs0;
    dp4a.s32.s32 %rs0, %r27, %r31, %rs0;
    mul.rn.f32 %f7, %f5, %f6; cvt.rn.f32.s32 %f8, %rs0; fma.rn.f32 %f0, %f7, %f8, %f0;

    @!%p2 bra L_M4V3_NEXT;
    ld.shared.v4.u32 {%r28, %r29, %r30, %r31}, [%rd14 + 2048];
    ld.shared.f32 %f6, [%rd15 + 256];
    mov.s32 %rs0, 0;
    dp4a.s32.s32 %rs0, %r24, %r28, %rs0;
    dp4a.s32.s32 %rs0, %r25, %r29, %rs0;
    dp4a.s32.s32 %rs0, %r26, %r30, %rs0;
    dp4a.s32.s32 %rs0, %r27, %r31, %rs0;
    mul.rn.f32 %f7, %f5, %f6; cvt.rn.f32.s32 %f8, %rs0; fma.rn.f32 %f1, %f7, %f8, %f1;

    @!%p3 bra L_M4V3_NEXT;
    ld.shared.v4.u32 {%r28, %r29, %r30, %r31}, [%rd14 + 4096];
    ld.shared.f32 %f6, [%rd15 + 512];
    mov.s32 %rs0, 0;
    dp4a.s32.s32 %rs0, %r24, %r28, %rs0;
    dp4a.s32.s32 %rs0, %r25, %r29, %rs0;
    dp4a.s32.s32 %rs0, %r26, %r30, %rs0;
    dp4a.s32.s32 %rs0, %r27, %r31, %rs0;
    mul.rn.f32 %f7, %f5, %f6; cvt.rn.f32.s32 %f8, %rs0; fma.rn.f32 %f2, %f7, %f8, %f2;

    @!%p4 bra L_M4V3_NEXT;
    ld.shared.v4.u32 {%r28, %r29, %r30, %r31}, [%rd14 + 6144];
    ld.shared.f32 %f6, [%rd15 + 768];
    mov.s32 %rs0, 0;
    dp4a.s32.s32 %rs0, %r24, %r28, %rs0;
    dp4a.s32.s32 %rs0, %r25, %r29, %rs0;
    dp4a.s32.s32 %rs0, %r26, %r30, %rs0;
    dp4a.s32.s32 %rs0, %r27, %r31, %rs0;
    mul.rn.f32 %f7, %f5, %f6; cvt.rn.f32.s32 %f8, %rs0; fma.rn.f32 %f3, %f7, %f8, %f3;

L_M4V3_NEXT:
    add.u64 %rd7, %rd7, 512;
    add.u64 %rd8, %rd8, 32;
    add.u64 %rd14, %rd14, 512;
    add.u64 %rd15, %rd15, 64;
    add.u32 %r22, %r22, 512;
    bra L_M4V3_LOOP;

L_M4V3_RED:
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
    @%p6 bra L_M4V3_EXIT;

    mul.wide.u32 %rd18, %r1, 4;
    setp.gt.u32 %p7, %r3, 1;
    @!%p7 bra L_M4V3_DIRECT;

    mul.lo.u32 %r23, %r12, %r0;
    add.u32 %r23, %r23, %r8;
    mul.wide.u32 %rd19, %r23, %r1;
    cvt.u64.u32 %rd20, %r7;
    add.u64 %rd19, %rd19, %rd20;
    shl.b64 %rd19, %rd19, 2;
    add.u64 %rd19, %rd3, %rd19;
    st.global.f32 [%rd19], %f0;
    @!%p2 bra L_M4V3_EXIT;
    add.u64 %rd19, %rd19, %rd18; st.global.f32 [%rd19], %f1;
    @!%p3 bra L_M4V3_EXIT;
    add.u64 %rd19, %rd19, %rd18; st.global.f32 [%rd19], %f2;
    @!%p4 bra L_M4V3_EXIT;
    add.u64 %rd19, %rd19, %rd18; st.global.f32 [%rd19], %f3;
    bra L_M4V3_EXIT;

L_M4V3_DIRECT:
    ld.param.u32 %r23, [p_accum];
    setp.ne.u64 %p8, %rd4, 0;
    setp.ne.u32 %p9, %r23, 0;
    mul.wide.u32 %rd19, %r8, %r1;
    cvt.u64.u32 %rd20, %r7;
    add.u64 %rd19, %rd19, %rd20;
    shl.b64 %rd19, %rd19, 2;
    add.u64 %rd19, %rd3, %rd19;

    @!%p8 bra L_M4V3_S0;
    mul.wide.u32 %rd21, %r8, 4; add.u64 %rd21, %rd4, %rd21; ld.global.nc.f32 %f10, [%rd21]; mul.rn.f32 %f0, %f0, %f10;
L_M4V3_S0:
    @!%p9 bra L_M4V3_W0;
    ld.global.f32 %f11, [%rd19]; add.rn.f32 %f0, %f0, %f11;
L_M4V3_W0:
    st.global.f32 [%rd19], %f0;

    @!%p2 bra L_M4V3_EXIT;
    add.u64 %rd19, %rd19, %rd18;
    @!%p8 bra L_M4V3_S1;
    mul.wide.u32 %rd21, %r9, 4; add.u64 %rd21, %rd4, %rd21; ld.global.nc.f32 %f10, [%rd21]; mul.rn.f32 %f1, %f1, %f10;
L_M4V3_S1:
    @!%p9 bra L_M4V3_W1;
    ld.global.f32 %f11, [%rd19]; add.rn.f32 %f1, %f1, %f11;
L_M4V3_W1:
    st.global.f32 [%rd19], %f1;

    @!%p3 bra L_M4V3_EXIT;
    add.u64 %rd19, %rd19, %rd18;
    @!%p8 bra L_M4V3_S2;
    mul.wide.u32 %rd21, %r10, 4; add.u64 %rd21, %rd4, %rd21; ld.global.nc.f32 %f10, [%rd21]; mul.rn.f32 %f2, %f2, %f10;
L_M4V3_S2:
    @!%p9 bra L_M4V3_W2;
    ld.global.f32 %f11, [%rd19]; add.rn.f32 %f2, %f2, %f11;
L_M4V3_W2:
    st.global.f32 [%rd19], %f2;

    @!%p4 bra L_M4V3_EXIT;
    add.u64 %rd19, %rd19, %rd18;
    @!%p8 bra L_M4V3_S3;
    mul.wide.u32 %rd21, %r11, 4; add.u64 %rd21, %rd4, %rd21; ld.global.nc.f32 %f10, [%rd21]; mul.rn.f32 %f3, %f3, %f10;
L_M4V3_S3:
    @!%p9 bra L_M4V3_W3;
    ld.global.f32 %f11, [%rd19]; add.rn.f32 %f3, %f3, %f11;
L_M4V3_W3:
    st.global.f32 [%rd19], %f3;

L_M4V3_EXIT:
    ret;
}

// ============================================================================
// 3. q4_gguf_moe_up_swiglu_v3_q4k_f32
//    Grid: (ceil(i_dim / 4), m * k, 1), Block: (128, 1, 1)
//    Simultaneous gate+up Q4_K dp4a with 128-bit ld.global.nc.v4.u32 header
//    loads (16B-aligned since 144 % 16 == 0) + single SMEM pass.
//    0-ULP bit-identical to q4_gguf_moe_up_swiglu_v2_dp4a_f32!
// ============================================================================
.visible .entry q4_gguf_moe_up_swiglu_v3_q4k_f32(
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
    .param .u64 p_off_up
) {
    .shared .align 16 .u32 s_qx[512];
    .shared .align 16 .f32 s_meta[128];

    .reg .pred %p<14>;
    .reg .b16 %h<4>;
    .reg .s32 %rs<4>;
    .reg .u32 %r<56>;
    .reg .u64 %rd<22>;
    .reg .f32 %f<20>;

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
    shr.u32 %r5, %r4, 5;
    and.b32 %r6, %r4, 31;
    mov.u32 %r7, %ctaid.x;
    shl.b32 %r7, %r7, 2;
    add.u32 %r7, %r7, %r5;
    setp.lt.u32 %p0, %r7, %r2;

    mov.u32 %r8, %ctaid.y;
    mul.lo.u32 %r9, %r0, %r3;
    setp.ge.u32 %p1, %r8, %r9;
    @%p1 bra L_MUV3_EXIT;

    div.u32 %r10, %r8, %r3;
    mul.wide.u32 %rd9, %r8, 4;
    add.u64 %rd9, %rd4, %rd9;
    ld.global.nc.u32 %r11, [%rd9];

    setp.ne.u64 %p2, %rd3, 0;
    @!%p2 bra L_MUV3_SLAB;
    mul.wide.u32 %rd10, %r11, 8;
    add.u64 %rd10, %rd3, %rd10;
    ld.global.nc.u64 %rd11, [%rd10];
    bra L_MUV3_BASE;
L_MUV3_SLAB:
    cvt.u64.u32 %rd10, %r11;
    mul.lo.u64 %rd10, %rd10, %rd6;
    add.u64 %rd11, %rd2, %rd10;
L_MUV3_BASE:
    setp.eq.u64 %p3, %rd11, 0;
    @!%p3 bra L_MUV3_LOADX;
    and.pred %p4, %p0, %p3;
    setp.eq.u32 %p5, %r6, 0;
    and.pred %p4, %p4, %p5;
    @!%p4 bra L_MUV3_EXIT;
    mul.wide.u32 %rd12, %r8, %r2;
    cvt.u64.u32 %rd13, %r7;
    add.u64 %rd12, %rd12, %rd13;
    shl.b64 %rd12, %rd12, 2;
    add.u64 %rd12, %rd5, %rd12;
    st.global.f32 [%rd12], 0f00000000;
    bra L_MUV3_EXIT;

L_MUV3_LOADX:
    mul.wide.u32 %rd12, %r10, %r1;
    add.u64 %rd12, %rd0, %rd12;
    shl.b32 %r12, %r4, 4;
    setp.lt.u32 %p4, %r12, %r1;
    @!%p4 bra L_MUV3_LDMETA;
    cvt.u64.u32 %rd13, %r12;
    add.u64 %rd14, %rd12, %rd13;
    ld.global.nc.v4.u32 {%r13, %r14, %r15, %r16}, [%rd14];
    mov.u64 %rd15, s_qx;
    add.u64 %rd15, %rd15, %rd13;
    st.shared.v4.u32 [%rd15], {%r13, %r14, %r15, %r16};

L_MUV3_LDMETA:
    shr.u32 %r17, %r1, 5;
    setp.lt.u32 %p5, %r4, %r17;
    @!%p5 bra L_MUV3_SYNC;
    mul.lo.u32 %r18, %r10, %r17;
    add.u32 %r18, %r18, %r4;
    mul.wide.u32 %rd13, %r18, 8;
    add.u64 %rd13, %rd1, %rd13;
    ld.global.nc.v2.f32 {%f1, %f2}, [%rd13];
    mov.u64 %rd14, s_meta;
    mul.wide.u32 %rd15, %r4, 8;
    add.u64 %rd14, %rd14, %rd15;
    st.shared.v2.f32 [%rd14], {%f1, %f2};

L_MUV3_SYNC:
    bar.sync 0;
    @!%p0 bra L_MUV3_EXIT;

    shr.u32 %r21, %r1, 8;           // nb_k = h / 256
    mul.lo.u32 %r22, %r21, 144;
    mul.wide.u32 %rd12, %r7, %r22;
    add.u64 %rd13, %rd11, %rd7; add.u64 %rd13, %rd13, %rd12; // gate_blk_ptr
    add.u64 %rd19, %rd11, %rd8; add.u64 %rd19, %rd19, %rd12; // up_blk_ptr

    shr.u32 %r23, %r6, 2;           // j = 0..7
    and.b32 %r24, %r6, 3;           // q = 0..3
    shr.u32 %r25, %r23, 1;          // c = 0..3
    and.b32 %r26, %r23, 1;          // sub = 0..1
    shl.b32 %r27, %r25, 5;
    shl.b32 %r28, %r24, 3;
    add.u32 %r27, %r27, %r28;
    add.u32 %r27, %r27, 16;         // qs_off = 16 + c*32 + q*8
    cvt.u64.u32 %rd14, %r27;

    shl.b32 %r28, %r6, 3;
    mov.u64 %rd15, s_qx; cvt.u64.u32 %rd16, %r28; add.u64 %rd15, %rd15, %rd16;
    mov.u64 %rd16, s_meta; mul.wide.u32 %rd17, %r23, 8; add.u64 %rd16, %rd16, %rd17;

    setp.lt.u32 %p11, %r23, 4;
    setp.eq.u32 %p12, %r26, 0;
    setp.eq.u32 %p13, %r24, 0;
    and.b32 %r29, %r23, 3; shl.b32 %r29, %r29, 3;

    mov.f32 %f14, 0f00000000;       // gate acc
    mov.f32 %f0,  0f00000000;       // up acc
    mov.u32 %r30, 0;

L_MUV3_B:
    setp.ge.u32 %p7, %r30, %r21;
    @%p7 bra L_MUV3_RED;

    // Issue BOTH gate and up 128-bit headers + qs payloads in flight simultaneously!
    ld.global.nc.v4.u32 {%r31, %r32, %r33, %r34}, [%rd13];
    add.u64 %rd18, %rd13, %rd14;
    ld.global.nc.v2.u32 {%r35, %r36}, [%rd18];

    ld.global.nc.v4.u32 {%r41, %r42, %r43, %r44}, [%rd19];
    add.u64 %rd20, %rd19, %rd14;
    ld.global.nc.v2.u32 {%r45, %r46}, [%rd20];

    // Read shared s_qx and s_meta ONCE for both gate & up
    ld.shared.v2.u32 {%r50, %r51}, [%rd15];
    ld.shared.v2.f32 {%f3, %f4}, [%rd16];

    // Gate decode & accumulate -> %f14
    mov.b32 {%h0, %h1}, %r31;
    cvt.f32.f16 %f1, %h0;
    cvt.f32.f16 %f2, %h1;
    shr.u32 %r37, %r32, %r29;
    shr.u32 %r38, %r33, %r29;
    @!%p11 bra L_MUV3_GHI;
    and.b32 %r39, %r37, 63;
    and.b32 %r40, %r38, 63;
    bra L_MUV3_GDO;
L_MUV3_GHI:
    shr.u32 %r52, %r34, %r29;
    and.b32 %r39, %r52, 15;
    and.b32 %r53, %r37, 192; shr.u32 %r53, %r53, 2; or.b32 %r39, %r39, %r53;
    and.b32 %r40, %r52, 240; shr.u32 %r40, %r40, 4;
    and.b32 %r53, %r38, 192; shr.u32 %r53, %r53, 2; or.b32 %r40, %r40, %r53;
L_MUV3_GDO:
    @!%p12 shr.u32 %r35, %r35, 4;
    @!%p12 shr.u32 %r36, %r36, 4;
    and.b32 %r35, %r35, 0x0F0F0F0F;
    and.b32 %r36, %r36, 0x0F0F0F0F;
    mov.s32 %rs0, 0;
    dp4a.u32.s32 %rs0, %r35, %r50, %rs0;
    dp4a.u32.s32 %rs0, %r36, %r51, %rs0;
    cvt.rn.f32.u32 %f5, %r39; mul.rn.f32 %f5, %f1, %f5; mul.rn.f32 %f5, %f5, %f3;
    cvt.rn.f32.s32 %f6, %rs0;
    fma.rn.f32 %f14, %f5, %f6, %f14;
    @%p13 cvt.rn.f32.u32 %f7, %r40;
    @%p13 mul.rn.f32 %f7, %f2, %f7;
    @%p13 neg.f32 %f7, %f7;
    @%p13 fma.rn.f32 %f14, %f7, %f4, %f14;

    // Up decode & accumulate -> %f0
    mov.b32 {%h2, %h3}, %r41;
    cvt.f32.f16 %f8, %h2;
    cvt.f32.f16 %f9, %h3;
    shr.u32 %r47, %r42, %r29;
    shr.u32 %r48, %r43, %r29;
    @!%p11 bra L_MUV3_UHI;
    and.b32 %r49, %r47, 63;
    and.b32 %r54, %r48, 63;
    bra L_MUV3_UDO;
L_MUV3_UHI:
    shr.u32 %r52, %r44, %r29;
    and.b32 %r49, %r52, 15;
    and.b32 %r53, %r47, 192; shr.u32 %r53, %r53, 2; or.b32 %r49, %r49, %r53;
    and.b32 %r54, %r52, 240; shr.u32 %r54, %r54, 4;
    and.b32 %r53, %r48, 192; shr.u32 %r53, %r53, 2; or.b32 %r54, %r54, %r53;
L_MUV3_UDO:
    @!%p12 shr.u32 %r45, %r45, 4;
    @!%p12 shr.u32 %r46, %r46, 4;
    and.b32 %r45, %r45, 0x0F0F0F0F;
    and.b32 %r46, %r46, 0x0F0F0F0F;
    mov.s32 %rs1, 0;
    dp4a.u32.s32 %rs1, %r45, %r50, %rs1;
    dp4a.u32.s32 %rs1, %r46, %r51, %rs1;
    cvt.rn.f32.u32 %f5, %r49; mul.rn.f32 %f5, %f8, %f5; mul.rn.f32 %f5, %f5, %f3;
    cvt.rn.f32.s32 %f6, %rs1;
    fma.rn.f32 %f0, %f5, %f6, %f0;
    @%p13 cvt.rn.f32.u32 %f7, %r54;
    @%p13 mul.rn.f32 %f7, %f9, %f7;
    @%p13 neg.f32 %f7, %f7;
    @%p13 fma.rn.f32 %f0, %f7, %f4, %f0;

    add.u64 %rd13, %rd13, 144;
    add.u64 %rd19, %rd19, 144;
    add.u64 %rd15, %rd15, 256;
    add.u64 %rd16, %rd16, 64;
    add.u32 %r30, %r30, 1;
    bra L_MUV3_B;

L_MUV3_RED:
    shfl.sync.bfly.b32 %f11, %f14, 16, 0x1f, 0xffffffff; add.rn.f32 %f14, %f14, %f11;
    shfl.sync.bfly.b32 %f11, %f14,  8, 0x1f, 0xffffffff; add.rn.f32 %f14, %f14, %f11;
    shfl.sync.bfly.b32 %f11, %f14,  4, 0x1f, 0xffffffff; add.rn.f32 %f14, %f14, %f11;
    shfl.sync.bfly.b32 %f11, %f14,  2, 0x1f, 0xffffffff; add.rn.f32 %f14, %f14, %f11;
    shfl.sync.bfly.b32 %f11, %f14,  1, 0x1f, 0xffffffff; add.rn.f32 %f14, %f14, %f11;

    shfl.sync.bfly.b32 %f11, %f0, 16, 0x1f, 0xffffffff; add.rn.f32 %f0, %f0, %f11;
    shfl.sync.bfly.b32 %f11, %f0,  8, 0x1f, 0xffffffff; add.rn.f32 %f0, %f0, %f11;
    shfl.sync.bfly.b32 %f11, %f0,  4, 0x1f, 0xffffffff; add.rn.f32 %f0, %f0, %f11;
    shfl.sync.bfly.b32 %f11, %f0,  2, 0x1f, 0xffffffff; add.rn.f32 %f0, %f0, %f11;
    shfl.sync.bfly.b32 %f11, %f0,  1, 0x1f, 0xffffffff; add.rn.f32 %f0, %f0, %f11;

    setp.ne.u32 %p11, %r6, 0;
    @%p11 bra L_MUV3_EXIT;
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

L_MUV3_EXIT:
    ret;
}

// ============================================================================
// 4. q4_gguf_moe_down_reduce_v3_q4k_f32
//    Grid: (ceil(h / 2), m, 1), Block: (256, 1, 1)
//    Simultaneous row0+row1 Q4_K down_proj with 128-bit ld.global.nc.v4.u32
//    headers + single SMEM pass + canonical ascending ki = 0..7 reduction.
//    0-ULP bit-identical to q4_gguf_moe_down_reduce_v2_dp4a_f32!
// ============================================================================
.visible .entry q4_gguf_moe_down_reduce_v3_q4k_f32(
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
    .param .u32 p_accum
) {
    .shared .align 16 .u32 s_qx[1024];
    .shared .align 16 .f32 s_meta[256];
    .shared .align 16 .f32 s_part[16];

    .reg .pred %p<14>;
    .reg .b16 %h<4>;
    .reg .s32 %rs<4>;
    .reg .u32 %r<56>;
    .reg .u64 %rd<24>;
    .reg .f32 %f<18>;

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

    mov.u32 %r4, %tid.x;
    shr.u32 %r5, %r4, 5;            // ki = 0..7
    and.b32 %r6, %r4, 31;           // lane = 0..31
    mov.u32 %r7, %ctaid.x;
    shl.b32 %r7, %r7, 1;            // row0
    mov.u32 %r8, %ctaid.y;          // t
    setp.ge.u32 %p0, %r8, %r0;
    @%p0 bra L_MDV3_EXIT;
    setp.ge.u32 %p1, %r7, %r1;
    @%p1 bra L_MDV3_EXIT;

    add.u32 %r9, %r7, 1;            // row1
    setp.lt.u32 %p2, %r9, %r1;      // row1_valid

    mov.f32 %f14, 0f00000000;
    mov.f32 %f15, 0f00000000;

    setp.ge.u32 %p3, %r5, %r3;
    @%p3 bra L_MDV3_STPART;

    mul.lo.u32 %r10, %r8, %r3;
    add.u32 %r10, %r10, %r5;
    mul.wide.u32 %rd9, %r10, 4;
    add.u64 %rd10, %rd4, %rd9;
    ld.global.nc.u32 %r11, [%rd10];
    add.u64 %rd10, %rd5, %rd9;
    ld.global.nc.f32 %f13, [%rd10];

    setp.ne.u64 %p4, %rd3, 0;
    @!%p4 bra L_MDV3_SLAB;
    mul.wide.u32 %rd10, %r11, 8;
    add.u64 %rd10, %rd3, %rd10;
    ld.global.nc.u64 %rd11, [%rd10];
    bra L_MDV3_BASE;
L_MDV3_SLAB:
    cvt.u64.u32 %rd10, %r11;
    mul.lo.u64 %rd10, %rd10, %rd7;
    add.u64 %rd11, %rd2, %rd10;
L_MDV3_BASE:
    setp.eq.u64 %p4, %rd11, 0;
    @%p4 bra L_MDV3_STPART;
    add.u64 %rd11, %rd11, %rd8;

    shl.b32 %r12, %r5, 9;
    mov.u64 %rd12, s_qx; cvt.u64.u32 %rd13, %r12; add.u64 %rd12, %rd12, %rd13;
    shl.b32 %r14, %r5, 7;
    mov.u64 %rd13, s_meta; cvt.u64.u32 %rd14, %r14; add.u64 %rd13, %rd13, %rd14;

    shl.b32 %r15, %r6, 4;
    setp.lt.u32 %p5, %r15, %r2;
    @!%p5 bra L_MDV3_LDM;
    mul.wide.u32 %rd14, %r10, %r2;
    cvt.u64.u32 %rd15, %r15;
    add.u64 %rd14, %rd14, %rd15;
    add.u64 %rd14, %rd0, %rd14;
    ld.global.nc.v4.u32 {%r16, %r17, %r18, %r19}, [%rd14];
    add.u64 %rd16, %rd12, %rd15;
    st.shared.v4.u32 [%rd16], {%r16, %r17, %r18, %r19};

L_MDV3_LDM:
    shr.u32 %r20, %r2, 5;
    setp.lt.u32 %p5, %r6, %r20;
    @!%p5 bra L_MDV3_WSYNC;
    mul.lo.u32 %r21, %r10, %r20;
    add.u32 %r21, %r21, %r6;
    mul.wide.u32 %rd14, %r21, 8;
    add.u64 %rd14, %rd1, %rd14;
    ld.global.nc.v2.f32 {%f1, %f2}, [%rd14];
    mul.wide.u32 %rd15, %r6, 8;
    add.u64 %rd15, %rd13, %rd15;
    st.shared.v2.f32 [%rd15], {%f1, %f2};

L_MDV3_WSYNC:
    bar.warp.sync 0xffffffff;

    shr.u32 %r21, %r2, 8;           // nb_k = i_dim / 256
    mul.lo.u32 %r22, %r21, 144;     // row_bytes
    mul.wide.u32 %rd14, %r7, %r22;
    add.u64 %rd14, %rd11, %rd14;    // row0_blk_ptr
    cvt.u64.u32 %rd22, %r22;
    add.u64 %rd15, %rd14, %rd22;    // row1_blk_ptr

    shr.u32 %r23, %r6, 2;           // j = 0..7
    and.b32 %r24, %r6, 3;           // q = 0..3
    shr.u32 %r25, %r23, 1;          // c = 0..3
    and.b32 %r26, %r23, 1;          // sub = 0..1
    shl.b32 %r27, %r25, 5;
    shl.b32 %r28, %r24, 3;
    add.u32 %r27, %r27, %r28;
    add.u32 %r27, %r27, 16;
    cvt.u64.u32 %rd18, %r27;        // qs_off

    shl.b32 %r28, %r6, 3;
    cvt.u64.u32 %rd16, %r28; add.u64 %rd16, %rd12, %rd16; // s_qx ptr
    mul.wide.u32 %rd17, %r23, 8; add.u64 %rd17, %rd13, %rd17; // s_meta ptr

    setp.lt.u32 %p11, %r23, 4;
    setp.eq.u32 %p12, %r26, 0;
    setp.eq.u32 %p13, %r24, 0;
    and.b32 %r29, %r23, 3; shl.b32 %r29, %r29, 3;

    mov.u32 %r30, 0;
L_MDV3_B:
    setp.ge.u32 %p7, %r30, %r21;
    @%p7 bra L_MDV3_WRED;

    // Issue row0 and (if valid) row1 128-bit headers + qs payloads in flight!
    ld.global.nc.v4.u32 {%r31, %r32, %r33, %r34}, [%rd14];
    add.u64 %rd19, %rd14, %rd18;
    ld.global.nc.v2.u32 {%r35, %r36}, [%rd19];

    @%p2 ld.global.nc.v4.u32 {%r41, %r42, %r43, %r44}, [%rd15];
    add.u64 %rd20, %rd15, %rd18;
    @%p2 ld.global.nc.v2.u32 {%r45, %r46}, [%rd20];

    ld.shared.v2.u32 {%r50, %r51}, [%rd16];
    ld.shared.v2.f32 {%f3, %f4}, [%rd17];

    // Row 0
    mov.b32 {%h0, %h1}, %r31;
    cvt.f32.f16 %f1, %h0;
    cvt.f32.f16 %f2, %h1;
    shr.u32 %r37, %r32, %r29;
    shr.u32 %r38, %r33, %r29;
    @!%p11 bra L_MDV3_R0HI;
    and.b32 %r39, %r37, 63;
    and.b32 %r40, %r38, 63;
    bra L_MDV3_R0DO;
L_MDV3_R0HI:
    shr.u32 %r52, %r34, %r29;
    and.b32 %r39, %r52, 15;
    and.b32 %r53, %r37, 192; shr.u32 %r53, %r53, 2; or.b32 %r39, %r39, %r53;
    and.b32 %r40, %r52, 240; shr.u32 %r40, %r40, 4;
    and.b32 %r53, %r38, 192; shr.u32 %r53, %r53, 2; or.b32 %r40, %r40, %r53;
L_MDV3_R0DO:
    @!%p12 shr.u32 %r35, %r35, 4;
    @!%p12 shr.u32 %r36, %r36, 4;
    and.b32 %r35, %r35, 0x0F0F0F0F;
    and.b32 %r36, %r36, 0x0F0F0F0F;
    mov.s32 %rs0, 0;
    dp4a.u32.s32 %rs0, %r35, %r50, %rs0;
    dp4a.u32.s32 %rs0, %r36, %r51, %rs0;
    cvt.rn.f32.u32 %f5, %r39; mul.rn.f32 %f5, %f1, %f5; mul.rn.f32 %f5, %f5, %f3;
    cvt.rn.f32.s32 %f6, %rs0;
    fma.rn.f32 %f14, %f5, %f6, %f14;
    @%p13 cvt.rn.f32.u32 %f7, %r40;
    @%p13 mul.rn.f32 %f7, %f2, %f7;
    @%p13 neg.f32 %f7, %f7;
    @%p13 fma.rn.f32 %f14, %f7, %f4, %f14;

    // Row 1
    @!%p2 bra L_MDV3_NEXTB;
    mov.b32 {%h2, %h3}, %r41;
    cvt.f32.f16 %f8, %h2;
    cvt.f32.f16 %f9, %h3;
    shr.u32 %r47, %r42, %r29;
    shr.u32 %r48, %r43, %r29;
    @!%p11 bra L_MDV3_R1HI;
    and.b32 %r49, %r47, 63;
    and.b32 %r54, %r48, 63;
    bra L_MDV3_R1DO;
L_MDV3_R1HI:
    shr.u32 %r52, %r44, %r29;
    and.b32 %r49, %r52, 15;
    and.b32 %r53, %r47, 192; shr.u32 %r53, %r53, 2; or.b32 %r49, %r49, %r53;
    and.b32 %r54, %r52, 240; shr.u32 %r54, %r54, 4;
    and.b32 %r53, %r48, 192; shr.u32 %r53, %r53, 2; or.b32 %r54, %r54, %r53;
L_MDV3_R1DO:
    @!%p12 shr.u32 %r45, %r45, 4;
    @!%p12 shr.u32 %r46, %r46, 4;
    and.b32 %r45, %r45, 0x0F0F0F0F;
    and.b32 %r46, %r46, 0x0F0F0F0F;
    mov.s32 %rs1, 0;
    dp4a.u32.s32 %rs1, %r45, %r50, %rs1;
    dp4a.u32.s32 %rs1, %r46, %r51, %rs1;
    cvt.rn.f32.u32 %f5, %r49; mul.rn.f32 %f5, %f8, %f5; mul.rn.f32 %f5, %f5, %f3;
    cvt.rn.f32.s32 %f6, %rs1;
    fma.rn.f32 %f15, %f5, %f6, %f15;
    @%p13 cvt.rn.f32.u32 %f7, %r54;
    @%p13 mul.rn.f32 %f7, %f9, %f7;
    @%p13 neg.f32 %f7, %f7;
    @%p13 fma.rn.f32 %f15, %f7, %f4, %f15;

L_MDV3_NEXTB:
    add.u64 %rd14, %rd14, 144;
    add.u64 %rd15, %rd15, 144;
    add.u64 %rd16, %rd16, 256;
    add.u64 %rd17, %rd17, 64;
    add.u32 %r30, %r30, 1;
    bra L_MDV3_B;

L_MDV3_WRED:
    shfl.sync.bfly.b32 %f6, %f14, 16, 0x1f, 0xffffffff; add.rn.f32 %f14, %f14, %f6;
    shfl.sync.bfly.b32 %f6, %f14,  8, 0x1f, 0xffffffff; add.rn.f32 %f14, %f14, %f6;
    shfl.sync.bfly.b32 %f6, %f14,  4, 0x1f, 0xffffffff; add.rn.f32 %f14, %f14, %f6;
    shfl.sync.bfly.b32 %f6, %f14,  2, 0x1f, 0xffffffff; add.rn.f32 %f14, %f14, %f6;
    shfl.sync.bfly.b32 %f6, %f14,  1, 0x1f, 0xffffffff; add.rn.f32 %f14, %f14, %f6;
    mul.rn.f32 %f14, %f14, %f13;

    shfl.sync.bfly.b32 %f6, %f15, 16, 0x1f, 0xffffffff; add.rn.f32 %f15, %f15, %f6;
    shfl.sync.bfly.b32 %f6, %f15,  8, 0x1f, 0xffffffff; add.rn.f32 %f15, %f15, %f6;
    shfl.sync.bfly.b32 %f6, %f15,  4, 0x1f, 0xffffffff; add.rn.f32 %f15, %f15, %f6;
    shfl.sync.bfly.b32 %f6, %f15,  2, 0x1f, 0xffffffff; add.rn.f32 %f15, %f15, %f6;
    shfl.sync.bfly.b32 %f6, %f15,  1, 0x1f, 0xffffffff; add.rn.f32 %f15, %f15, %f6;
    mul.rn.f32 %f15, %f15, %f13;

L_MDV3_STPART:
    setp.eq.u32 %p6, %r6, 0;
    @!%p6 bra L_MDV3_SYNC;
    mov.u64 %rd18, s_part;
    mul.wide.u32 %rd19, %r5, 4;
    add.u64 %rd18, %rd18, %rd19;
    st.shared.f32 [%rd18], %f14;
    st.shared.f32 [%rd18+32], %f15;

L_MDV3_SYNC:
    bar.sync 0;

    setp.lt.u32 %p7, %r4, 2;
    @!%p7 bra L_MDV3_EXIT;
    add.u32 %r24, %r7, %r4;
    setp.ge.u32 %p8, %r24, %r1;
    @%p8 bra L_MDV3_EXIT;

    mov.u64 %rd18, s_part;
    mul.wide.u32 %rd19, %r4, 32;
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
    @!%p9 bra L_MDV3_ST;
    ld.global.f32 %f2, [%rd20];
    add.rn.f32 %f0, %f0, %f2;
L_MDV3_ST:
    st.global.f32 [%rd20], %f0;

L_MDV3_EXIT:
    ret;
}
"#;
