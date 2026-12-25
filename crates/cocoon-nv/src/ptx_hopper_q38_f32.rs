//! Vectorized 128-bit `F32`-state Batched GDN Decode Kernel (`sm_80+` / Hopper / Blackwell).
//!
//! Separate PTX module so existing committed v3 PTX module hashes (`ptx_hopper_q38_fast.rs`,
//! `ptx_v115_fast.rs`, `ptx_qwen4.rs`) remain byte-identical.
//!
//! `q_blocks_gdn_step_batched_f32_v4`:
//! - Grid = `(nv, 4, B)`, Block = `(128, 1, 1)`.
//! - Each CTA owns 32 contiguous `v`-columns (`ctaid.y * 32 .. +31`) of one `(head, slot)` pair.
//! - Each thread owns 4 contiguous `v`-columns x 8 `k`-rows = 32 `f32` registers (`%fs0..%fs31`),
//!   using 8 x 128-bit coalesced `ld.global.cs.v4.f32` and 8 x `st.global.cs.v4.f32` (cache-streaming
//!   evict-first so updating multi-GiB F32 GDN state at high batch sizes does not thrash L2 weights).
//! - 0-ULP batch-invariant across all `B = 1..=64` (strictly independent per `ctaid.z` slot, fixed
//!   butterfly + 4-warp tree reduction).

pub const PTX_HOPPER_Q38_F32: &str = r#"
.version 8.0
.target sm_80
.address_size 64

.visible .entry q_blocks_gdn_step_batched_f32_v4(
    .param .u64 p_qkv,
    .param .u64 p_a,
    .param .u64 p_b,
    .param .u64 p_A_log,
    .param .u64 p_dt_bias,
    .param .u64 p_states,
    .param .u64 p_out,
    .param .u64 p_slot_ids,
    .param .u32 p_nk,
    .param .u32 p_nv,
    .param .u64 p_slot_stride
)
.maxntid 128, 1, 1
{
    .shared .align 16 .f32 s_q[128];
    .shared .align 16 .f32 s_k[128];
    .shared .align 16 .f32 s_v[32];
    .shared .align 16 .f32 s_wsum[8];
    .shared .align 16 .f32 s_meta[2];
    .shared .align 16 .f32 s_red[128];
    .shared .align 16 .f32 s_red2[128];

    .reg .pred %p0, %p1, %p2, %p3, %p4;
    .reg .u32 %r<32>;
    .reg .u64 %rd<18>;
    .reg .f32 %fs<32>, %fp<4>, %fd<4>, %f<20>;

    ld.param.u64 %rd0, [p_qkv];
    ld.param.u64 %rd1, [p_a];
    ld.param.u64 %rd2, [p_b];
    ld.param.u64 %rd3, [p_A_log];
    ld.param.u64 %rd4, [p_dt_bias];
    ld.param.u64 %rd5, [p_states];
    ld.param.u64 %rd6, [p_out];
    ld.param.u64 %rd7, [p_slot_ids];
    ld.param.u32 %r20, [p_nk];
    ld.param.u32 %r21, [p_nv];
    ld.param.u64 %rd8, [p_slot_stride];

    mov.u32 %r1, %ctaid.x;
    mov.u32 %r2, %ctaid.y;
    mov.u32 %r13, %ctaid.z;
    div.u32 %r26, %r21, %r20;
    div.u32 %r3, %r1, %r26;
    shl.b32 %r22, %r20, 7;
    shl.b32 %r23, %r21, 7;
    shl.b32 %r24, %r22, 1;
    add.u32 %r24, %r24, %r23;

    mov.u32 %r4, %tid.x;
    shr.u32 %r5, %r4, 5;
    and.b32 %r6, %r4, 31;
    shr.u32 %r7, %r6, 3;
    and.b32 %r8, %r6, 7;
    shl.b32 %r9, %r5, 2;
    add.u32 %r9, %r9, %r7;
    shl.b32 %r10, %r2, 5;
    shl.b32 %r11, %r8, 2;
    add.u32 %r10, %r10, %r11;

    setp.eq.u32 %p1, %r6, 0;
    setp.eq.u32 %p2, %r5, 0;

    // Issue all 8 x 128-bit F32 state loads upfront so latency overlaps with Q/K norm & meta.
    cvt.u64.u32 %rd9, %r13;
    shl.b64 %rd9, %rd9, 2;
    add.u64 %rd9, %rd7, %rd9;
    ld.global.nc.u32 %r12, [%rd9];
    cvt.u64.u32 %rd9, %r12;
    mul.lo.u64 %rd9, %rd9, %rd8;
    add.u64 %rd9, %rd5, %rd9;
    shl.b32 %r14, %r1, 16;
    cvt.u64.u32 %rd10, %r14;
    add.u64 %rd9, %rd9, %rd10;
    shl.b32 %r14, %r9, 9;
    shl.b32 %r15, %r10, 2;
    add.u32 %r14, %r14, %r15;
    cvt.u64.u32 %rd10, %r14;
    add.u64 %rd9, %rd9, %rd10;

    ld.global.cs.v4.f32 {%fs0,  %fs1,  %fs2,  %fs3},  [%rd9 +     0];
    ld.global.cs.v4.f32 {%fs4,  %fs5,  %fs6,  %fs7},  [%rd9 +  8192];
    ld.global.cs.v4.f32 {%fs8,  %fs9,  %fs10, %fs11}, [%rd9 + 16384];
    ld.global.cs.v4.f32 {%fs12, %fs13, %fs14, %fs15}, [%rd9 + 24576];
    ld.global.cs.v4.f32 {%fs16, %fs17, %fs18, %fs19}, [%rd9 + 32768];
    ld.global.cs.v4.f32 {%fs20, %fs21, %fs22, %fs23}, [%rd9 + 40960];
    ld.global.cs.v4.f32 {%fs24, %fs25, %fs26, %fs27}, [%rd9 + 49152];
    ld.global.cs.v4.f32 {%fs28, %fs29, %fs30, %fs31}, [%rd9 + 57344];

    // Preload A_log & dt_bias (bf16 -> f32)
    cvt.u64.u32 %rd10, %r1;
    shl.b64 %rd10, %rd10, 1;
    add.u64 %rd11, %rd3, %rd10;
    ld.global.nc.u16 %r14, [%rd11];
    shl.b32 %r14, %r14, 16;
    mov.b32 %f12, %r14;
    mul.rn.f32 %f12, %f12, 0f3FB8AA3B;
    ex2.approx.f32 %f12, %f12;
    neg.f32 %f12, %f12;
    add.u64 %rd11, %rd4, %rd10;
    ld.global.nc.u16 %r14, [%rd11];
    shl.b32 %r14, %r14, 16;
    mov.b32 %f13, %r14;

    // Load Q & K and warp-reduce L2 norms
    mul.lo.u32 %r14, %r13, %r24;
    shl.b32 %r15, %r3, 7;
    add.u32 %r15, %r14, %r15;
    add.u32 %r15, %r15, %r4;
    cvt.u64.u32 %rd10, %r15;
    shl.b64 %rd10, %rd10, 2;
    add.u64 %rd10, %rd0, %rd10;
    ld.global.nc.f32 %f0, [%rd10];
    cvt.u64.u32 %rd11, %r22;
    shl.b64 %rd11, %rd11, 2;
    add.u64 %rd11, %rd10, %rd11;
    ld.global.nc.f32 %f1, [%rd11];

    mul.rn.f32 %f2, %f0, %f0;
    shfl.sync.bfly.b32 %f3, %f2, 16, 0x1f, 0xffffffff; add.rn.f32 %f2, %f2, %f3;
    shfl.sync.bfly.b32 %f3, %f2,  8, 0x1f, 0xffffffff; add.rn.f32 %f2, %f2, %f3;
    shfl.sync.bfly.b32 %f3, %f2,  4, 0x1f, 0xffffffff; add.rn.f32 %f2, %f2, %f3;
    shfl.sync.bfly.b32 %f3, %f2,  2, 0x1f, 0xffffffff; add.rn.f32 %f2, %f2, %f3;
    shfl.sync.bfly.b32 %f3, %f2,  1, 0x1f, 0xffffffff; add.rn.f32 %f2, %f2, %f3;
    mov.u64 %rd11, s_wsum;
    cvt.u64.u32 %rd12, %r5;
    shl.b64 %rd12, %rd12, 2;
    add.u64 %rd11, %rd11, %rd12;
    @%p1 st.shared.f32 [%rd11], %f2;

    mul.rn.f32 %f16, %f1, %f1;
    shfl.sync.bfly.b32 %f17, %f16, 16, 0x1f, 0xffffffff; add.rn.f32 %f16, %f16, %f17;
    shfl.sync.bfly.b32 %f17, %f16,  8, 0x1f, 0xffffffff; add.rn.f32 %f16, %f16, %f17;
    shfl.sync.bfly.b32 %f17, %f16,  4, 0x1f, 0xffffffff; add.rn.f32 %f16, %f16, %f17;
    shfl.sync.bfly.b32 %f17, %f16,  2, 0x1f, 0xffffffff; add.rn.f32 %f16, %f16, %f17;
    shfl.sync.bfly.b32 %f17, %f16,  1, 0x1f, 0xffffffff; add.rn.f32 %f16, %f16, %f17;
    @%p1 st.shared.f32 [%rd11 + 16], %f16;

    // Warp 0 loads the 32 V columns for this tile; thread 0 computes alpha and beta.
    @!%p2 bra L_F32V4_S1;
    shl.b32 %r25, %r22, 1;
    add.u32 %r16, %r14, %r25;
    shl.b32 %r17, %r1, 7;
    add.u32 %r16, %r16, %r17;
    shl.b32 %r29, %r2, 5;
    add.u32 %r16, %r16, %r29;
    add.u32 %r16, %r16, %r6;
    cvt.u64.u32 %rd13, %r16;
    shl.b64 %rd13, %rd13, 2;
    add.u64 %rd13, %rd0, %rd13;
    ld.global.nc.f32 %f6, [%rd13];
    mov.u64 %rd14, s_v;
    cvt.u64.u32 %rd15, %r6;
    shl.b64 %rd15, %rd15, 2;
    add.u64 %rd14, %rd14, %rd15;
    st.shared.f32 [%rd14], %f6;

    setp.ne.u32 %p3, %r6, 0;
    @%p3 bra L_F32V4_S1;
    mul.lo.u32 %r18, %r13, %r21;
    add.u32 %r18, %r18, %r1;
    cvt.u64.u32 %rd13, %r18;
    shl.b64 %rd13, %rd13, 2;
    add.u64 %rd14, %rd1, %rd13; ld.global.nc.f32 %f6, [%rd14];
    add.u64 %rd14, %rd2, %rd13; ld.global.nc.f32 %f7, [%rd14];
    mul.rn.f32 %f8, %f7, 0fBFB8AA3B; ex2.approx.f32 %f8, %f8; add.rn.f32 %f8, %f8, 1.0; rcp.approx.f32 %f8, %f8;
    add.rn.f32 %f9, %f6, %f13;
    setp.gt.f32 %p4, %f9, 20.0;
    @%p4 bra L_F32V4_SP;
    mul.rn.f32 %f10, %f9, 0f3FB8AA3B; ex2.approx.f32 %f10, %f10; add.rn.f32 %f10, %f10, 1.0;
    lg2.approx.f32 %f10, %f10; mul.rn.f32 %f9, %f10, 0f3F317218;
L_F32V4_SP:
    mul.rn.f32 %f9, %f12, %f9; mul.rn.f32 %f9, %f9, 0f3FB8AA3B; ex2.approx.f32 %f9, %f9;
    st.shared.f32 [s_meta], %f9;
    st.shared.f32 [s_meta + 4], %f8;

L_F32V4_S1:
    bar.sync 0;

    // Normalize Q & K into s_q / s_k
    ld.shared.f32 %f2, [s_wsum];     ld.shared.f32 %f3, [s_wsum + 4];
    ld.shared.f32 %f4, [s_wsum + 8]; ld.shared.f32 %f5, [s_wsum + 12];
    add.rn.f32 %f2, %f2, %f3; add.rn.f32 %f4, %f4, %f5; add.rn.f32 %f2, %f2, %f4;
    add.rn.f32 %f2, %f2, 0f358637BD; rsqrt.approx.f32 %f2, %f2; mul.rn.f32 %f2, %f2, 0f3DB504F3;
    mul.rn.f32 %f0, %f0, %f2;
    mov.u64 %rd11, s_q; cvt.u64.u32 %rd12, %r4; shl.b64 %rd12, %rd12, 2; add.u64 %rd11, %rd11, %rd12;
    st.shared.f32 [%rd11], %f0;

    ld.shared.f32 %f2, [s_wsum + 16]; ld.shared.f32 %f3, [s_wsum + 20];
    ld.shared.f32 %f4, [s_wsum + 24]; ld.shared.f32 %f5, [s_wsum + 28];
    add.rn.f32 %f2, %f2, %f3; add.rn.f32 %f4, %f4, %f5; add.rn.f32 %f2, %f2, %f4;
    add.rn.f32 %f2, %f2, 0f358637BD; rsqrt.approx.f32 %f2, %f2;
    mul.rn.f32 %f1, %f1, %f2;
    mov.u64 %rd11, s_k; add.u64 %rd11, %rd11, %rd12;
    st.shared.f32 [%rd11], %f1;

    ld.shared.f32 %f14, [s_meta];
    ld.shared.f32 %f15, [s_meta + 4];
    bar.sync 0;

    // Pass 1: decay S *= alpha and accumulate pred = sum_k S[k, v] * k[k]
    mov.u64 %rd11, s_k; cvt.u64.u32 %rd12, %r9; shl.b64 %rd12, %rd12, 2; add.u64 %rd11, %rd11, %rd12;
    mov.f32 %fp0, 0.0; mov.f32 %fp1, 0.0; mov.f32 %fp2, 0.0; mov.f32 %fp3, 0.0;

    ld.shared.f32 %f1, [%rd11 + 0];
    mul.rn.f32 %fs0, %fs0, %f14; fma.rn.f32 %fp0, %fs0, %f1, %fp0;
    mul.rn.f32 %fs1, %fs1, %f14; fma.rn.f32 %fp1, %fs1, %f1, %fp1;
    mul.rn.f32 %fs2, %fs2, %f14; fma.rn.f32 %fp2, %fs2, %f1, %fp2;
    mul.rn.f32 %fs3, %fs3, %f14; fma.rn.f32 %fp3, %fs3, %f1, %fp3;

    ld.shared.f32 %f1, [%rd11 + 64];
    mul.rn.f32 %fs4, %fs4, %f14; fma.rn.f32 %fp0, %fs4, %f1, %fp0;
    mul.rn.f32 %fs5, %fs5, %f14; fma.rn.f32 %fp1, %fs5, %f1, %fp1;
    mul.rn.f32 %fs6, %fs6, %f14; fma.rn.f32 %fp2, %fs6, %f1, %fp2;
    mul.rn.f32 %fs7, %fs7, %f14; fma.rn.f32 %fp3, %fs7, %f1, %fp3;

    ld.shared.f32 %f1, [%rd11 + 128];
    mul.rn.f32 %fs8,  %fs8,  %f14; fma.rn.f32 %fp0, %fs8,  %f1, %fp0;
    mul.rn.f32 %fs9,  %fs9,  %f14; fma.rn.f32 %fp1, %fs9,  %f1, %fp1;
    mul.rn.f32 %fs10, %fs10, %f14; fma.rn.f32 %fp2, %fs10, %f1, %fp2;
    mul.rn.f32 %fs11, %fs11, %f14; fma.rn.f32 %fp3, %fs11, %f1, %fp3;

    ld.shared.f32 %f1, [%rd11 + 192];
    mul.rn.f32 %fs12, %fs12, %f14; fma.rn.f32 %fp0, %fs12, %f1, %fp0;
    mul.rn.f32 %fs13, %fs13, %f14; fma.rn.f32 %fp1, %fs13, %f1, %fp1;
    mul.rn.f32 %fs14, %fs14, %f14; fma.rn.f32 %fp2, %fs14, %f1, %fp2;
    mul.rn.f32 %fs15, %fs15, %f14; fma.rn.f32 %fp3, %fs15, %f1, %fp3;

    ld.shared.f32 %f1, [%rd11 + 256];
    mul.rn.f32 %fs16, %fs16, %f14; fma.rn.f32 %fp0, %fs16, %f1, %fp0;
    mul.rn.f32 %fs17, %fs17, %f14; fma.rn.f32 %fp1, %fs17, %f1, %fp1;
    mul.rn.f32 %fs18, %fs18, %f14; fma.rn.f32 %fp2, %fs18, %f1, %fp2;
    mul.rn.f32 %fs19, %fs19, %f14; fma.rn.f32 %fp3, %fs19, %f1, %fp3;

    ld.shared.f32 %f1, [%rd11 + 320];
    mul.rn.f32 %fs20, %fs20, %f14; fma.rn.f32 %fp0, %fs20, %f1, %fp0;
    mul.rn.f32 %fs21, %fs21, %f14; fma.rn.f32 %fp1, %fs21, %f1, %fp1;
    mul.rn.f32 %fs22, %fs22, %f14; fma.rn.f32 %fp2, %fs22, %f1, %fp2;
    mul.rn.f32 %fs23, %fs23, %f14; fma.rn.f32 %fp3, %fs23, %f1, %fp3;

    ld.shared.f32 %f1, [%rd11 + 384];
    mul.rn.f32 %fs24, %fs24, %f14; fma.rn.f32 %fp0, %fs24, %f1, %fp0;
    mul.rn.f32 %fs25, %fs25, %f14; fma.rn.f32 %fp1, %fs25, %f1, %fp1;
    mul.rn.f32 %fs26, %fs26, %f14; fma.rn.f32 %fp2, %fs26, %f1, %fp2;
    mul.rn.f32 %fs27, %fs27, %f14; fma.rn.f32 %fp3, %fs27, %f1, %fp3;

    ld.shared.f32 %f1, [%rd11 + 448];
    mul.rn.f32 %fs28, %fs28, %f14; fma.rn.f32 %fp0, %fs28, %f1, %fp0;
    mul.rn.f32 %fs29, %fs29, %f14; fma.rn.f32 %fp1, %fs29, %f1, %fp1;
    mul.rn.f32 %fs30, %fs30, %f14; fma.rn.f32 %fp2, %fs30, %f1, %fp2;
    mul.rn.f32 %fs31, %fs31, %f14; fma.rn.f32 %fp3, %fs31, %f1, %fp3;

    // Reduce pred across the 4 k-subgroups within each warp, then across 4 warps via s_red.
    shfl.sync.bfly.b32 %f2, %fp0, 16, 0x1f, 0xffffffff; add.rn.f32 %fp0, %fp0, %f2;
    shfl.sync.bfly.b32 %f2, %fp0,  8, 0x1f, 0xffffffff; add.rn.f32 %fp0, %fp0, %f2;
    shfl.sync.bfly.b32 %f2, %fp1, 16, 0x1f, 0xffffffff; add.rn.f32 %fp1, %fp1, %f2;
    shfl.sync.bfly.b32 %f2, %fp1,  8, 0x1f, 0xffffffff; add.rn.f32 %fp1, %fp1, %f2;
    shfl.sync.bfly.b32 %f2, %fp2, 16, 0x1f, 0xffffffff; add.rn.f32 %fp2, %fp2, %f2;
    shfl.sync.bfly.b32 %f2, %fp2,  8, 0x1f, 0xffffffff; add.rn.f32 %fp2, %fp2, %f2;
    shfl.sync.bfly.b32 %f2, %fp3, 16, 0x1f, 0xffffffff; add.rn.f32 %fp3, %fp3, %f2;
    shfl.sync.bfly.b32 %f2, %fp3,  8, 0x1f, 0xffffffff; add.rn.f32 %fp3, %fp3, %f2;

    setp.eq.u32 %p0, %r7, 0;
    @!%p0 bra L_F32V4_R1;
    shl.b32 %r14, %r5, 5;
    shl.b32 %r15, %r8, 2;
    add.u32 %r14, %r14, %r15;
    mov.u64 %rd13, s_red; cvt.u64.u32 %rd14, %r14; shl.b64 %rd14, %rd14, 2; add.u64 %rd13, %rd13, %rd14;
    st.shared.v4.f32 [%rd13], {%fp0, %fp1, %fp2, %fp3};
L_F32V4_R1:
    bar.sync 0;

    shl.b32 %r15, %r8, 2; cvt.u64.u32 %rd14, %r15; shl.b64 %rd14, %rd14, 2;
    mov.u64 %rd13, s_red; add.u64 %rd13, %rd13, %rd14;
    ld.shared.v4.f32 {%fp0, %fp1, %fp2, %fp3}, [%rd13 +   0];
    ld.shared.v4.f32 {%f2,  %f3,  %f4,  %f5},  [%rd13 + 128];
    add.rn.f32 %fp0, %fp0, %f2; add.rn.f32 %fp1, %fp1, %f3;
    add.rn.f32 %fp2, %fp2, %f4; add.rn.f32 %fp3, %fp3, %f5;
    ld.shared.v4.f32 {%f6,  %f7,  %f8,  %f9},  [%rd13 + 256];
    ld.shared.v4.f32 {%f2,  %f3,  %f4,  %f5},  [%rd13 + 384];
    add.rn.f32 %f6, %f6, %f2; add.rn.f32 %f7, %f7, %f3;
    add.rn.f32 %f8, %f8, %f4; add.rn.f32 %f9, %f9, %f5;
    add.rn.f32 %fp0, %fp0, %f6; add.rn.f32 %fp1, %fp1, %f7;
    add.rn.f32 %fp2, %fp2, %f8; add.rn.f32 %fp3, %fp3, %f9;

    mov.u64 %rd15, s_v; add.u64 %rd15, %rd15, %rd14;
    ld.shared.v4.f32 {%fd0, %fd1, %fd2, %fd3}, [%rd15];
    sub.rn.f32 %fd0, %fd0, %fp0; mul.rn.f32 %fd0, %fd0, %f15;
    sub.rn.f32 %fd1, %fd1, %fp1; mul.rn.f32 %fd1, %fd1, %f15;
    sub.rn.f32 %fd2, %fd2, %fp2; mul.rn.f32 %fd2, %fd2, %f15;
    sub.rn.f32 %fd3, %fd3, %fp3; mul.rn.f32 %fd3, %fd3, %f15;

    // Pass 2: rank-1 state update S += k * delta, cache-streaming v4 store, and out = sum_k S * q[k]
    mov.u64 %rd15, s_q; add.u64 %rd15, %rd15, %rd12;
    mov.f32 %fp0, 0.0; mov.f32 %fp1, 0.0; mov.f32 %fp2, 0.0; mov.f32 %fp3, 0.0;

    ld.shared.f32 %f1, [%rd11 + 0]; ld.shared.f32 %f2, [%rd15 + 0];
    fma.rn.f32 %fs0, %f1, %fd0, %fs0; fma.rn.f32 %fp0, %fs0, %f2, %fp0;
    fma.rn.f32 %fs1, %f1, %fd1, %fs1; fma.rn.f32 %fp1, %fs1, %f2, %fp1;
    fma.rn.f32 %fs2, %f1, %fd2, %fs2; fma.rn.f32 %fp2, %fs2, %f2, %fp2;
    fma.rn.f32 %fs3, %f1, %fd3, %fs3; fma.rn.f32 %fp3, %fs3, %f2, %fp3;
    st.global.cs.v4.f32 [%rd9 + 0], {%fs0, %fs1, %fs2, %fs3};

    ld.shared.f32 %f1, [%rd11 + 64]; ld.shared.f32 %f2, [%rd15 + 64];
    fma.rn.f32 %fs4, %f1, %fd0, %fs4; fma.rn.f32 %fp0, %fs4, %f2, %fp0;
    fma.rn.f32 %fs5, %f1, %fd1, %fs5; fma.rn.f32 %fp1, %fs5, %f2, %fp1;
    fma.rn.f32 %fs6, %f1, %fd2, %fs6; fma.rn.f32 %fp2, %fs6, %f2, %fp2;
    fma.rn.f32 %fs7, %f1, %fd3, %fs7; fma.rn.f32 %fp3, %fs7, %f2, %fp3;
    st.global.cs.v4.f32 [%rd9 + 8192], {%fs4, %fs5, %fs6, %fs7};

    ld.shared.f32 %f1, [%rd11 + 128]; ld.shared.f32 %f2, [%rd15 + 128];
    fma.rn.f32 %fs8,  %f1, %fd0, %fs8;  fma.rn.f32 %fp0, %fs8,  %f2, %fp0;
    fma.rn.f32 %fs9,  %f1, %fd1, %fs9;  fma.rn.f32 %fp1, %fs9,  %f2, %fp1;
    fma.rn.f32 %fs10, %f1, %fd2, %fs10; fma.rn.f32 %fp2, %fs10, %f2, %fp2;
    fma.rn.f32 %fs11, %f1, %fd3, %fs11; fma.rn.f32 %fp3, %fs11, %f2, %fp3;
    st.global.cs.v4.f32 [%rd9 + 16384], {%fs8, %fs9, %fs10, %fs11};

    ld.shared.f32 %f1, [%rd11 + 192]; ld.shared.f32 %f2, [%rd15 + 192];
    fma.rn.f32 %fs12, %f1, %fd0, %fs12; fma.rn.f32 %fp0, %fs12, %f2, %fp0;
    fma.rn.f32 %fs13, %f1, %fd1, %fs13; fma.rn.f32 %fp1, %fs13, %f2, %fp1;
    fma.rn.f32 %fs14, %f1, %fd2, %fs14; fma.rn.f32 %fp2, %fs14, %f2, %fp2;
    fma.rn.f32 %fs15, %f1, %fd3, %fs15; fma.rn.f32 %fp3, %fs15, %f2, %fp3;
    st.global.cs.v4.f32 [%rd9 + 24576], {%fs12, %fs13, %fs14, %fs15};

    ld.shared.f32 %f1, [%rd11 + 256]; ld.shared.f32 %f2, [%rd15 + 256];
    fma.rn.f32 %fs16, %f1, %fd0, %fs16; fma.rn.f32 %fp0, %fs16, %f2, %fp0;
    fma.rn.f32 %fs17, %f1, %fd1, %fs17; fma.rn.f32 %fp1, %fs17, %f2, %fp1;
    fma.rn.f32 %fs18, %f1, %fd2, %fs18; fma.rn.f32 %fp2, %fs18, %f2, %fp2;
    fma.rn.f32 %fs19, %f1, %fd3, %fs19; fma.rn.f32 %fp3, %fs19, %f2, %fp3;
    st.global.cs.v4.f32 [%rd9 + 32768], {%fs16, %fs17, %fs18, %fs19};

    ld.shared.f32 %f1, [%rd11 + 320]; ld.shared.f32 %f2, [%rd15 + 320];
    fma.rn.f32 %fs20, %f1, %fd0, %fs20; fma.rn.f32 %fp0, %fs20, %f2, %fp0;
    fma.rn.f32 %fs21, %f1, %fd1, %fs21; fma.rn.f32 %fp1, %fs21, %f2, %fp1;
    fma.rn.f32 %fs22, %f1, %fd2, %fs22; fma.rn.f32 %fp2, %fs22, %f2, %fp2;
    fma.rn.f32 %fs23, %f1, %fd3, %fs23; fma.rn.f32 %fp3, %fs23, %f2, %fp3;
    st.global.cs.v4.f32 [%rd9 + 40960], {%fs20, %fs21, %fs22, %fs23};

    ld.shared.f32 %f1, [%rd11 + 384]; ld.shared.f32 %f2, [%rd15 + 384];
    fma.rn.f32 %fs24, %f1, %fd0, %fs24; fma.rn.f32 %fp0, %fs24, %f2, %fp0;
    fma.rn.f32 %fs25, %f1, %fd1, %fs25; fma.rn.f32 %fp1, %fs25, %f2, %fp1;
    fma.rn.f32 %fs26, %f1, %fd2, %fs26; fma.rn.f32 %fp2, %fs26, %f2, %fp2;
    fma.rn.f32 %fs27, %f1, %fd3, %fs27; fma.rn.f32 %fp3, %fs27, %f2, %fp3;
    st.global.cs.v4.f32 [%rd9 + 49152], {%fs24, %fs25, %fs26, %fs27};

    ld.shared.f32 %f1, [%rd11 + 448]; ld.shared.f32 %f2, [%rd15 + 448];
    fma.rn.f32 %fs28, %f1, %fd0, %fs28; fma.rn.f32 %fp0, %fs28, %f2, %fp0;
    fma.rn.f32 %fs29, %f1, %fd1, %fs29; fma.rn.f32 %fp1, %fs29, %f2, %fp1;
    fma.rn.f32 %fs30, %f1, %fd2, %fs30; fma.rn.f32 %fp2, %fs30, %f2, %fp2;
    fma.rn.f32 %fs31, %f1, %fd3, %fs31; fma.rn.f32 %fp3, %fs31, %f2, %fp3;
    st.global.cs.v4.f32 [%rd9 + 57344], {%fs28, %fs29, %fs30, %fs31};

    // Reduce output across k-subgroups and warps, write 128-bit coalesced v4 output
    shfl.sync.bfly.b32 %f2, %fp0, 16, 0x1f, 0xffffffff; add.rn.f32 %fp0, %fp0, %f2;
    shfl.sync.bfly.b32 %f2, %fp0,  8, 0x1f, 0xffffffff; add.rn.f32 %fp0, %fp0, %f2;
    shfl.sync.bfly.b32 %f2, %fp1, 16, 0x1f, 0xffffffff; add.rn.f32 %fp1, %fp1, %f2;
    shfl.sync.bfly.b32 %f2, %fp1,  8, 0x1f, 0xffffffff; add.rn.f32 %fp1, %fp1, %f2;
    shfl.sync.bfly.b32 %f2, %fp2, 16, 0x1f, 0xffffffff; add.rn.f32 %fp2, %fp2, %f2;
    shfl.sync.bfly.b32 %f2, %fp2,  8, 0x1f, 0xffffffff; add.rn.f32 %fp2, %fp2, %f2;
    shfl.sync.bfly.b32 %f2, %fp3, 16, 0x1f, 0xffffffff; add.rn.f32 %fp3, %fp3, %f2;
    shfl.sync.bfly.b32 %f2, %fp3,  8, 0x1f, 0xffffffff; add.rn.f32 %fp3, %fp3, %f2;

    @!%p0 bra L_F32V4_R2;
    shl.b32 %r14, %r5, 5;
    shl.b32 %r15, %r8, 2;
    add.u32 %r14, %r14, %r15;
    mov.u64 %rd13, s_red2; cvt.u64.u32 %rd14, %r14; shl.b64 %rd14, %rd14, 2; add.u64 %rd13, %rd13, %rd14;
    st.shared.v4.f32 [%rd13], {%fp0, %fp1, %fp2, %fp3};
L_F32V4_R2:
    bar.sync 0;

    and.pred %p3, %p2, %p0;
    @!%p3 bra L_F32V4_DONE;
    shl.b32 %r15, %r8, 2; cvt.u64.u32 %rd14, %r15; shl.b64 %rd14, %rd14, 2;
    mov.u64 %rd13, s_red2; add.u64 %rd13, %rd13, %rd14;
    ld.shared.v4.f32 {%fp0, %fp1, %fp2, %fp3}, [%rd13 +   0];
    ld.shared.v4.f32 {%f2,  %f3,  %f4,  %f5},  [%rd13 + 128];
    add.rn.f32 %fp0, %fp0, %f2; add.rn.f32 %fp1, %fp1, %f3;
    add.rn.f32 %fp2, %fp2, %f4; add.rn.f32 %fp3, %fp3, %f5;
    ld.shared.v4.f32 {%f6,  %f7,  %f8,  %f9},  [%rd13 + 256];
    ld.shared.v4.f32 {%f2,  %f3,  %f4,  %f5},  [%rd13 + 384];
    add.rn.f32 %f6, %f6, %f2; add.rn.f32 %f7, %f7, %f3;
    add.rn.f32 %f8, %f8, %f4; add.rn.f32 %f9, %f9, %f5;
    add.rn.f32 %fp0, %fp0, %f6; add.rn.f32 %fp1, %fp1, %f7;
    add.rn.f32 %fp2, %fp2, %f8; add.rn.f32 %fp3, %fp3, %f9;

    mul.lo.u32 %r16, %r13, %r23;
    shl.b32 %r17, %r1, 7;
    add.u32 %r16, %r16, %r17;
    add.u32 %r16, %r16, %r10;
    cvt.u64.u32 %rd15, %r16;
    shl.b64 %rd15, %rd15, 2;
    add.u64 %rd15, %rd6, %rd15;
    st.global.v4.f32 [%rd15], {%fp0, %fp1, %fp2, %fp3};

L_F32V4_DONE:
    ret;
}
"#;
