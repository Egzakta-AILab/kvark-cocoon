//! Portable `sm_80+` Gemma-4 Fixed-Order Split-KV (`S=16`) Decode Attention
//! (`crates/cocoon-nv/src/ptx_gemma4_splitkv.rs`).
//!
//! Strictly additive PTX module (leaves frozen `ptx_gemma4_hopper.rs` byte-for-byte untouched
//! and is loaded only on non-Hopper `sm_80+` GPUs so Hopper `ptx_module_hashes` remain unchanged).
//!
//! Unlocks fixed-order `S=16` strided Split-KV decode attention (`hd in {256, 512}`,
//! `scaling=1.0`, causal + sliding window) on Blackwell (`RTX PRO 6000`, `RTX 5090`,
//! `RTX 5070`, `DGX Spark`), Ada (`RTX 4090`, `RTX 6000 Ada`), and Ampere (`RTX 3090`).
//! - Zero `griddepcontrol` (`sm_90`-only) instructions.
//! - Null-safe `p_out_bf16 == 0` guard for non-Hopper engines with `d_bf16_x == 0`.
//! - Strict IEEE round-to-nearest (`add.rn.f32` / `sub.rn.f32` / `mul.rn.f32`), zero bare f32 ops.
//! - Machine-checked in Lean 4 (`proofs/gemma4_splitkv_portable_safety.lean`).

/// Canonical LF-normalized PTX 8.0 source for `sm_80+` (Ampere/Ada/Blackwell).
pub const PTX_GEMMA4_SPLITKV_SRC: &str = r#".version 8.0
.target sm_80
.address_size 64

.visible .entry g4_gqa_attn_dec_splitkv_sm80_f32(
    .param .u64 p_q,
    .param .u64 p_k_cache,
    .param .u64 p_v_cache,
    .param .u64 p_part_ml,
    .param .u64 p_part_o,
    .param .u64 p_meta,
    .param .u32 p_nq,
    .param .u32 p_nkv,
    .param .u32 p_hd,
    .param .u32 p_window,
    .param .u64 p_kv_stride,
    .param .u32 p_batched,
    .param .u32 p_meta_stride_bytes
)
{
    .reg .pred %p<4>, %p_bat, %p_d512, %p_win;
    .reg .u32  %r<28>, %kraw<8>, %vraw<8>, %u<8>;
    .reg .u64  %rd<18>;
    .reg .f32  %q<16>, %acc<16>, %k<8>, %v<8>, %f<10>;
    ld.param.u64 %rd0, [p_q];
    ld.param.u64 %rd1, [p_k_cache];
    ld.param.u64 %rd2, [p_v_cache];
    ld.param.u64 %rd3, [p_part_ml];
    ld.param.u64 %rd16, [p_part_o];
    ld.param.u64 %rd4, [p_meta];
    ld.param.u32 %r0, [p_nq];
    ld.param.u32 %r1, [p_nkv];
    ld.param.u32 %r2, [p_hd];
    ld.param.u32 %r3, [p_window];
    ld.param.u64 %rd5, [p_kv_stride];
    ld.param.u32 %r4, [p_batched];
    ld.param.u32 %r25, [p_meta_stride_bytes];
    mov.u32 %r5, %tid.x;
    shr.u32 %r6, %r5, 5;
    and.b32 %r7, %r5, 31;
    mov.u32 %r9, %ctaid.x;
    mov.u32 %r10, %ctaid.y;
    mov.u32 %r26, %ctaid.z; shl.b32 %r26, %r26, 2; add.u32 %r26, %r26, %r6;
    setp.ne.u32 %p_bat, %r4, 0;
    @%p_bat bra L_SK_BAT;
    mov.u32 %r11, 0;
    ld.global.u32 %r12, [%rd4];
    add.u32 %r12, %r12, %r10;
    bra L_SK_META_OK;
L_SK_BAT:
    cvt.u64.u32 %rd6, %r10; shl.b64 %rd6, %rd6, 2; add.u64 %rd6, %rd4, %rd6;
    ld.global.u32 %r11, [%rd6];
    cvt.u64.u32 %rd7, %r25; add.u64 %rd6, %rd6, %rd7;
    ld.global.u32 %r12, [%rd6];
L_SK_META_OK:
    div.u32 %r13, %r0, %r1;
    div.u32 %r14, %r9, %r13;
    setp.eq.u32 %p_d512, %r2, 512;
    mul.lo.u32 %r15, %r0, %r2;
    mul.lo.u32 %r16, %r10, %r15;
    mad.lo.u32 %r16, %r9, %r2, %r16;
    shl.b32 %r17, %r7, 3;
    add.u32 %r16, %r16, %r17;
    mul.wide.u32 %rd6, %r16, 4; add.u64 %rd7, %rd0, %rd6;
    ld.global.v4.f32 {%q0, %q1, %q2, %q3}, [%rd7 + 0];
    ld.global.v4.f32 {%q4, %q5, %q6, %q7}, [%rd7 + 16];
    @%p_d512 ld.global.v4.f32 {%q8, %q9, %q10, %q11}, [%rd7 + 1024];
    @%p_d512 ld.global.v4.f32 {%q12, %q13, %q14, %q15}, [%rd7 + 1040];
    cvt.u64.u32 %rd9, %r11; mul.lo.u64 %rd9, %rd9, %rd5;
    mul.lo.u32 %r18, %r1, %r2; shl.b32 %r19, %r18, 1;
    mul.lo.u32 %r20, %r14, %r2; add.u32 %r20, %r20, %r17;
    mul.wide.u32 %rd10, %r20, 2;
    add.u64 %rd11, %rd1, %rd9; add.u64 %rd11, %rd11, %rd10;
    add.u64 %rd12, %rd2, %rd9; add.u64 %rd12, %rd12, %rd10;
    add.u32 %r22, %r12, 1;
    mov.u32 %r21, 0;
    setp.gt.u32 %p_win, %r3, 0;
    @!%p_win bra L_SK_NW;
    setp.gt.u32 %p0, %r22, %r3;
    @%p0 sub.u32 %r21, %r22, %r3;
L_SK_NW:
    mov.f32 %acc0, 0.0;
    mov.f32 %acc1, 0.0;
    mov.f32 %acc2, 0.0;
    mov.f32 %acc3, 0.0;
    mov.f32 %acc4, 0.0;
    mov.f32 %acc5, 0.0;
    mov.f32 %acc6, 0.0;
    mov.f32 %acc7, 0.0;
    mov.f32 %acc8, 0.0;
    mov.f32 %acc9, 0.0;
    mov.f32 %acc10, 0.0;
    mov.f32 %acc11, 0.0;
    mov.f32 %acc12, 0.0;
    mov.f32 %acc13, 0.0;
    mov.f32 %acc14, 0.0;
    mov.f32 %acc15, 0.0;
    mov.f32 %f0, 0ff149f2ca;
    mov.f32 %f1, 0.0;
    add.u32 %r23, %r21, %r26;
    cvt.u64.u32 %rd13, %r19;
    mul.wide.u32 %rd14, %r23, %r19;
    add.u64 %rd11, %rd11, %rd14;
    add.u64 %rd12, %rd12, %rd14;
    shl.b64 %rd15, %rd13, 4;
L_SK_LOOP:
    setp.ge.u32 %p0, %r23, %r22; @%p0 bra L_SK_DONE;
    ld.global.nc.v4.u32 {%kraw0, %kraw1, %kraw2, %kraw3}, [%rd11 + 0];
    ld.global.nc.v4.u32 {%vraw0, %vraw1, %vraw2, %vraw3}, [%rd12 + 0];
    mov.f32 %f2, 0.0;
    and.b32 %u0, %kraw0, 0xFFFF; shl.b32 %u0, %u0, 16; mov.b32 %k0, %u0;
    and.b32 %u1, %kraw0, 0xFFFF0000; mov.b32 %k1, %u1;
    fma.rn.f32 %f2, %q0, %k0, %f2; fma.rn.f32 %f2, %q1, %k1, %f2;
    and.b32 %u0, %kraw1, 0xFFFF; shl.b32 %u0, %u0, 16; mov.b32 %k2, %u0;
    and.b32 %u1, %kraw1, 0xFFFF0000; mov.b32 %k3, %u1;
    fma.rn.f32 %f2, %q2, %k2, %f2; fma.rn.f32 %f2, %q3, %k3, %f2;
    and.b32 %u0, %kraw2, 0xFFFF; shl.b32 %u0, %u0, 16; mov.b32 %k4, %u0;
    and.b32 %u1, %kraw2, 0xFFFF0000; mov.b32 %k5, %u1;
    fma.rn.f32 %f2, %q4, %k4, %f2; fma.rn.f32 %f2, %q5, %k5, %f2;
    and.b32 %u0, %kraw3, 0xFFFF; shl.b32 %u0, %u0, 16; mov.b32 %k6, %u0;
    and.b32 %u1, %kraw3, 0xFFFF0000; mov.b32 %k7, %u1;
    fma.rn.f32 %f2, %q6, %k6, %f2; fma.rn.f32 %f2, %q7, %k7, %f2;
    @!%p_d512 bra L_SK_REDUCE;
    ld.global.nc.v4.u32 {%kraw4, %kraw5, %kraw6, %kraw7}, [%rd11 + 512];
    ld.global.nc.v4.u32 {%vraw4, %vraw5, %vraw6, %vraw7}, [%rd12 + 512];
    and.b32 %u0, %kraw4, 0xFFFF; shl.b32 %u0, %u0, 16; mov.b32 %k0, %u0;
    and.b32 %u1, %kraw4, 0xFFFF0000; mov.b32 %k1, %u1;
    fma.rn.f32 %f2, %q8, %k0, %f2; fma.rn.f32 %f2, %q9, %k1, %f2;
    and.b32 %u0, %kraw5, 0xFFFF; shl.b32 %u0, %u0, 16; mov.b32 %k0, %u0;
    and.b32 %u1, %kraw5, 0xFFFF0000; mov.b32 %k1, %u1;
    fma.rn.f32 %f2, %q10, %k0, %f2; fma.rn.f32 %f2, %q11, %k1, %f2;
    and.b32 %u0, %kraw6, 0xFFFF; shl.b32 %u0, %u0, 16; mov.b32 %k0, %u0;
    and.b32 %u1, %kraw6, 0xFFFF0000; mov.b32 %k1, %u1;
    fma.rn.f32 %f2, %q12, %k0, %f2; fma.rn.f32 %f2, %q13, %k1, %f2;
    and.b32 %u0, %kraw7, 0xFFFF; shl.b32 %u0, %u0, 16; mov.b32 %k0, %u0;
    and.b32 %u1, %kraw7, 0xFFFF0000; mov.b32 %k1, %u1;
    fma.rn.f32 %f2, %q14, %k0, %f2; fma.rn.f32 %f2, %q15, %k1, %f2;
L_SK_REDUCE:
    shfl.sync.bfly.b32 %f3, %f2, 16, 31, 0xffffffff; add.rn.f32 %f2, %f2, %f3;
    shfl.sync.bfly.b32 %f3, %f2,  8, 31, 0xffffffff; add.rn.f32 %f2, %f2, %f3;
    shfl.sync.bfly.b32 %f3, %f2,  4, 31, 0xffffffff; add.rn.f32 %f2, %f2, %f3;
    shfl.sync.bfly.b32 %f3, %f2,  2, 31, 0xffffffff; add.rn.f32 %f2, %f2, %f3;
    shfl.sync.bfly.b32 %f3, %f2,  1, 31, 0xffffffff; add.rn.f32 %f2, %f2, %f3;
    max.f32 %f4, %f0, %f2;
    sub.rn.f32 %f5, %f0, %f4; mul.rn.f32 %f5, %f5, 0f3fb8aa3b; ex2.approx.f32 %f5, %f5;
    sub.rn.f32 %f6, %f2, %f4; mul.rn.f32 %f6, %f6, 0f3fb8aa3b; ex2.approx.f32 %f6, %f6;
    fma.rn.f32 %f1, %f1, %f5, %f6;
    mov.f32 %f0, %f4;
    and.b32 %u0, %vraw0, 0xFFFF; shl.b32 %u0, %u0, 16; mov.b32 %v0, %u0;
    and.b32 %u1, %vraw0, 0xFFFF0000; mov.b32 %v1, %u1;
    mul.rn.f32 %acc0, %acc0, %f5; fma.rn.f32 %acc0, %f6, %v0, %acc0;
    mul.rn.f32 %acc1, %acc1, %f5; fma.rn.f32 %acc1, %f6, %v1, %acc1;
    and.b32 %u0, %vraw1, 0xFFFF; shl.b32 %u0, %u0, 16; mov.b32 %v2, %u0;
    and.b32 %u1, %vraw1, 0xFFFF0000; mov.b32 %v3, %u1;
    mul.rn.f32 %acc2, %acc2, %f5; fma.rn.f32 %acc2, %f6, %v2, %acc2;
    mul.rn.f32 %acc3, %acc3, %f5; fma.rn.f32 %acc3, %f6, %v3, %acc3;
    and.b32 %u0, %vraw2, 0xFFFF; shl.b32 %u0, %u0, 16; mov.b32 %v4, %u0;
    and.b32 %u1, %vraw2, 0xFFFF0000; mov.b32 %v5, %u1;
    mul.rn.f32 %acc4, %acc4, %f5; fma.rn.f32 %acc4, %f6, %v4, %acc4;
    mul.rn.f32 %acc5, %acc5, %f5; fma.rn.f32 %acc5, %f6, %v5, %acc5;
    and.b32 %u0, %vraw3, 0xFFFF; shl.b32 %u0, %u0, 16; mov.b32 %v6, %u0;
    and.b32 %u1, %vraw3, 0xFFFF0000; mov.b32 %v7, %u1;
    mul.rn.f32 %acc6, %acc6, %f5; fma.rn.f32 %acc6, %f6, %v6, %acc6;
    mul.rn.f32 %acc7, %acc7, %f5; fma.rn.f32 %acc7, %f6, %v7, %acc7;
    @!%p_d512 bra L_SK_NEXT;
    and.b32 %u0, %vraw4, 0xFFFF; shl.b32 %u0, %u0, 16; mov.b32 %v0, %u0;
    and.b32 %u1, %vraw4, 0xFFFF0000; mov.b32 %v1, %u1;
    mul.rn.f32 %acc8, %acc8, %f5; fma.rn.f32 %acc8, %f6, %v0, %acc8;
    mul.rn.f32 %acc9, %acc9, %f5; fma.rn.f32 %acc9, %f6, %v1, %acc9;
    and.b32 %u0, %vraw5, 0xFFFF; shl.b32 %u0, %u0, 16; mov.b32 %v0, %u0;
    and.b32 %u1, %vraw5, 0xFFFF0000; mov.b32 %v1, %u1;
    mul.rn.f32 %acc10, %acc10, %f5; fma.rn.f32 %acc10, %f6, %v0, %acc10;
    mul.rn.f32 %acc11, %acc11, %f5; fma.rn.f32 %acc11, %f6, %v1, %acc11;
    and.b32 %u0, %vraw6, 0xFFFF; shl.b32 %u0, %u0, 16; mov.b32 %v0, %u0;
    and.b32 %u1, %vraw6, 0xFFFF0000; mov.b32 %v1, %u1;
    mul.rn.f32 %acc12, %acc12, %f5; fma.rn.f32 %acc12, %f6, %v0, %acc12;
    mul.rn.f32 %acc13, %acc13, %f5; fma.rn.f32 %acc13, %f6, %v1, %acc13;
    and.b32 %u0, %vraw7, 0xFFFF; shl.b32 %u0, %u0, 16; mov.b32 %v0, %u0;
    and.b32 %u1, %vraw7, 0xFFFF0000; mov.b32 %v1, %u1;
    mul.rn.f32 %acc14, %acc14, %f5; fma.rn.f32 %acc14, %f6, %v0, %acc14;
    mul.rn.f32 %acc15, %acc15, %f5; fma.rn.f32 %acc15, %f6, %v1, %acc15;
L_SK_NEXT:
    add.u64 %rd11, %rd11, %rd15;
    add.u64 %rd12, %rd12, %rd15;
    add.u32 %r23, %r23, 16;
    bra L_SK_LOOP;
L_SK_DONE:
    mad.lo.u32 %r27, %r10, %r0, %r9;
    shl.b32 %r27, %r27, 4; add.u32 %r27, %r27, %r26;
    setp.eq.u32 %p0, %r7, 0;
    @!%p0 bra L_SK_STO;
    cvt.u64.u32 %rd8, %r27; shl.b64 %rd8, %rd8, 3; add.u64 %rd8, %rd3, %rd8;
    st.global.v2.f32 [%rd8], {%f0, %f1};
L_SK_STO:
    mul.wide.u32 %rd8, %r27, %r2; cvt.u64.u32 %rd17, %r17; add.u64 %rd8, %rd8, %rd17; shl.b64 %rd8, %rd8, 2; add.u64 %rd8, %rd16, %rd8;
    st.global.v4.f32 [%rd8 +    0], {%acc0, %acc1, %acc2, %acc3};
    st.global.v4.f32 [%rd8 +   16], {%acc4, %acc5, %acc6, %acc7};
    @%p_d512 st.global.v4.f32 [%rd8 + 1024], {%acc8, %acc9, %acc10, %acc11};
    @%p_d512 st.global.v4.f32 [%rd8 + 1040], {%acc12, %acc13, %acc14, %acc15};
    ret;
}

.visible .entry g4_gqa_attn_dec_merge_sm80_f32(
    .param .u64 p_part_ml,
    .param .u64 p_part_o,
    .param .u64 p_out,
    .param .u64 p_out_bf16,
    .param .u32 p_nq,
    .param .u32 p_hd
)
{
    .shared .align 4 .f32 sm_w[17];
    .reg .pred %p<4>, %p_d512, %p_bf;
    .reg .u32  %r<12>;
    .reg .b32  %hb0, %hb1;
    .reg .u64  %rd<12>;
    .reg .f32  %m<16>, %l<16>, %w, %mall, %lall, %invl, %a0, %a1, %a2, %a3, %v0, %v1, %v2, %v3;
    ld.param.u64 %rd0, [p_part_ml];
    ld.param.u64 %rd1, [p_part_o];
    ld.param.u64 %rd2, [p_out];
    ld.param.u64 %rd3, [p_out_bf16];
    ld.param.u32 %r0, [p_nq];
    ld.param.u32 %r1, [p_hd];
    mov.u32 %r2, %tid.x;
    mov.u32 %r3, %ctaid.x;
    mov.u32 %r4, %ctaid.y;
    setp.eq.u32 %p_d512, %r1, 512;
    setp.ne.u64 %p_bf, %rd3, 0;
    mad.lo.u32 %r5, %r4, %r0, %r3;
    shl.b32 %r6, %r5, 4;
    setp.eq.u32 %p0, %r2, 0;
    @!%p0 bra L_MG_SYNC;
    cvt.u64.u32 %rd4, %r6; shl.b64 %rd4, %rd4, 3; add.u64 %rd4, %rd0, %rd4;
    mov.f32 %mall, 0ff149f2ca;
    ld.global.v2.f32 {%m0, %l0}, [%rd4 + 0];
    setp.gt.f32 %p1, %l0, 0.0; selp.f32 %v0, %m0, 0ff149f2ca, %p1; max.f32 %mall, %mall, %v0;
    ld.global.v2.f32 {%m1, %l1}, [%rd4 + 8];
    setp.gt.f32 %p1, %l1, 0.0; selp.f32 %v0, %m1, 0ff149f2ca, %p1; max.f32 %mall, %mall, %v0;
    ld.global.v2.f32 {%m2, %l2}, [%rd4 + 16];
    setp.gt.f32 %p1, %l2, 0.0; selp.f32 %v0, %m2, 0ff149f2ca, %p1; max.f32 %mall, %mall, %v0;
    ld.global.v2.f32 {%m3, %l3}, [%rd4 + 24];
    setp.gt.f32 %p1, %l3, 0.0; selp.f32 %v0, %m3, 0ff149f2ca, %p1; max.f32 %mall, %mall, %v0;
    ld.global.v2.f32 {%m4, %l4}, [%rd4 + 32];
    setp.gt.f32 %p1, %l4, 0.0; selp.f32 %v0, %m4, 0ff149f2ca, %p1; max.f32 %mall, %mall, %v0;
    ld.global.v2.f32 {%m5, %l5}, [%rd4 + 40];
    setp.gt.f32 %p1, %l5, 0.0; selp.f32 %v0, %m5, 0ff149f2ca, %p1; max.f32 %mall, %mall, %v0;
    ld.global.v2.f32 {%m6, %l6}, [%rd4 + 48];
    setp.gt.f32 %p1, %l6, 0.0; selp.f32 %v0, %m6, 0ff149f2ca, %p1; max.f32 %mall, %mall, %v0;
    ld.global.v2.f32 {%m7, %l7}, [%rd4 + 56];
    setp.gt.f32 %p1, %l7, 0.0; selp.f32 %v0, %m7, 0ff149f2ca, %p1; max.f32 %mall, %mall, %v0;
    ld.global.v2.f32 {%m8, %l8}, [%rd4 + 64];
    setp.gt.f32 %p1, %l8, 0.0; selp.f32 %v0, %m8, 0ff149f2ca, %p1; max.f32 %mall, %mall, %v0;
    ld.global.v2.f32 {%m9, %l9}, [%rd4 + 72];
    setp.gt.f32 %p1, %l9, 0.0; selp.f32 %v0, %m9, 0ff149f2ca, %p1; max.f32 %mall, %mall, %v0;
    ld.global.v2.f32 {%m10, %l10}, [%rd4 + 80];
    setp.gt.f32 %p1, %l10, 0.0; selp.f32 %v0, %m10, 0ff149f2ca, %p1; max.f32 %mall, %mall, %v0;
    ld.global.v2.f32 {%m11, %l11}, [%rd4 + 88];
    setp.gt.f32 %p1, %l11, 0.0; selp.f32 %v0, %m11, 0ff149f2ca, %p1; max.f32 %mall, %mall, %v0;
    ld.global.v2.f32 {%m12, %l12}, [%rd4 + 96];
    setp.gt.f32 %p1, %l12, 0.0; selp.f32 %v0, %m12, 0ff149f2ca, %p1; max.f32 %mall, %mall, %v0;
    ld.global.v2.f32 {%m13, %l13}, [%rd4 + 104];
    setp.gt.f32 %p1, %l13, 0.0; selp.f32 %v0, %m13, 0ff149f2ca, %p1; max.f32 %mall, %mall, %v0;
    ld.global.v2.f32 {%m14, %l14}, [%rd4 + 112];
    setp.gt.f32 %p1, %l14, 0.0; selp.f32 %v0, %m14, 0ff149f2ca, %p1; max.f32 %mall, %mall, %v0;
    ld.global.v2.f32 {%m15, %l15}, [%rd4 + 120];
    setp.gt.f32 %p1, %l15, 0.0; selp.f32 %v0, %m15, 0ff149f2ca, %p1; max.f32 %mall, %mall, %v0;
    mov.f32 %lall, 0.0;
    setp.gt.f32 %p1, %l0, 0.0; sub.rn.f32 %w, %m0, %mall; mul.rn.f32 %w, %w, 0f3fb8aa3b; ex2.approx.f32 %w, %w; selp.f32 %w, %w, 0.0, %p1;
    st.shared.f32 [sm_w + 0], %w; fma.rn.f32 %lall, %l0, %w, %lall;
    setp.gt.f32 %p1, %l1, 0.0; sub.rn.f32 %w, %m1, %mall; mul.rn.f32 %w, %w, 0f3fb8aa3b; ex2.approx.f32 %w, %w; selp.f32 %w, %w, 0.0, %p1;
    st.shared.f32 [sm_w + 4], %w; fma.rn.f32 %lall, %l1, %w, %lall;
    setp.gt.f32 %p1, %l2, 0.0; sub.rn.f32 %w, %m2, %mall; mul.rn.f32 %w, %w, 0f3fb8aa3b; ex2.approx.f32 %w, %w; selp.f32 %w, %w, 0.0, %p1;
    st.shared.f32 [sm_w + 8], %w; fma.rn.f32 %lall, %l2, %w, %lall;
    setp.gt.f32 %p1, %l3, 0.0; sub.rn.f32 %w, %m3, %mall; mul.rn.f32 %w, %w, 0f3fb8aa3b; ex2.approx.f32 %w, %w; selp.f32 %w, %w, 0.0, %p1;
    st.shared.f32 [sm_w + 12], %w; fma.rn.f32 %lall, %l3, %w, %lall;
    setp.gt.f32 %p1, %l4, 0.0; sub.rn.f32 %w, %m4, %mall; mul.rn.f32 %w, %w, 0f3fb8aa3b; ex2.approx.f32 %w, %w; selp.f32 %w, %w, 0.0, %p1;
    st.shared.f32 [sm_w + 16], %w; fma.rn.f32 %lall, %l4, %w, %lall;
    setp.gt.f32 %p1, %l5, 0.0; sub.rn.f32 %w, %m5, %mall; mul.rn.f32 %w, %w, 0f3fb8aa3b; ex2.approx.f32 %w, %w; selp.f32 %w, %w, 0.0, %p1;
    st.shared.f32 [sm_w + 20], %w; fma.rn.f32 %lall, %l5, %w, %lall;
    setp.gt.f32 %p1, %l6, 0.0; sub.rn.f32 %w, %m6, %mall; mul.rn.f32 %w, %w, 0f3fb8aa3b; ex2.approx.f32 %w, %w; selp.f32 %w, %w, 0.0, %p1;
    st.shared.f32 [sm_w + 24], %w; fma.rn.f32 %lall, %l6, %w, %lall;
    setp.gt.f32 %p1, %l7, 0.0; sub.rn.f32 %w, %m7, %mall; mul.rn.f32 %w, %w, 0f3fb8aa3b; ex2.approx.f32 %w, %w; selp.f32 %w, %w, 0.0, %p1;
    st.shared.f32 [sm_w + 28], %w; fma.rn.f32 %lall, %l7, %w, %lall;
    setp.gt.f32 %p1, %l8, 0.0; sub.rn.f32 %w, %m8, %mall; mul.rn.f32 %w, %w, 0f3fb8aa3b; ex2.approx.f32 %w, %w; selp.f32 %w, %w, 0.0, %p1;
    st.shared.f32 [sm_w + 32], %w; fma.rn.f32 %lall, %l8, %w, %lall;
    setp.gt.f32 %p1, %l9, 0.0; sub.rn.f32 %w, %m9, %mall; mul.rn.f32 %w, %w, 0f3fb8aa3b; ex2.approx.f32 %w, %w; selp.f32 %w, %w, 0.0, %p1;
    st.shared.f32 [sm_w + 36], %w; fma.rn.f32 %lall, %l9, %w, %lall;
    setp.gt.f32 %p1, %l10, 0.0; sub.rn.f32 %w, %m10, %mall; mul.rn.f32 %w, %w, 0f3fb8aa3b; ex2.approx.f32 %w, %w; selp.f32 %w, %w, 0.0, %p1;
    st.shared.f32 [sm_w + 40], %w; fma.rn.f32 %lall, %l10, %w, %lall;
    setp.gt.f32 %p1, %l11, 0.0; sub.rn.f32 %w, %m11, %mall; mul.rn.f32 %w, %w, 0f3fb8aa3b; ex2.approx.f32 %w, %w; selp.f32 %w, %w, 0.0, %p1;
    st.shared.f32 [sm_w + 44], %w; fma.rn.f32 %lall, %l11, %w, %lall;
    setp.gt.f32 %p1, %l12, 0.0; sub.rn.f32 %w, %m12, %mall; mul.rn.f32 %w, %w, 0f3fb8aa3b; ex2.approx.f32 %w, %w; selp.f32 %w, %w, 0.0, %p1;
    st.shared.f32 [sm_w + 48], %w; fma.rn.f32 %lall, %l12, %w, %lall;
    setp.gt.f32 %p1, %l13, 0.0; sub.rn.f32 %w, %m13, %mall; mul.rn.f32 %w, %w, 0f3fb8aa3b; ex2.approx.f32 %w, %w; selp.f32 %w, %w, 0.0, %p1;
    st.shared.f32 [sm_w + 52], %w; fma.rn.f32 %lall, %l13, %w, %lall;
    setp.gt.f32 %p1, %l14, 0.0; sub.rn.f32 %w, %m14, %mall; mul.rn.f32 %w, %w, 0f3fb8aa3b; ex2.approx.f32 %w, %w; selp.f32 %w, %w, 0.0, %p1;
    st.shared.f32 [sm_w + 56], %w; fma.rn.f32 %lall, %l14, %w, %lall;
    setp.gt.f32 %p1, %l15, 0.0; sub.rn.f32 %w, %m15, %mall; mul.rn.f32 %w, %w, 0f3fb8aa3b; ex2.approx.f32 %w, %w; selp.f32 %w, %w, 0.0, %p1;
    st.shared.f32 [sm_w + 60], %w; fma.rn.f32 %lall, %l15, %w, %lall;
    rcp.approx.f32 %invl, %lall;
    st.shared.f32 [sm_w + 64], %invl;
L_MG_SYNC:
    bar.sync 0;
    ld.shared.f32 %invl, [sm_w + 64];
    shl.b32 %r7, %r2, 1;
    mul.wide.u32 %rd5, %r6, %r1; cvt.u64.u32 %rd6, %r7; add.u64 %rd5, %rd5, %rd6; shl.b64 %rd5, %rd5, 2; add.u64 %rd5, %rd1, %rd5;
    cvt.u64.u32 %rd7, %r1; shl.b64 %rd7, %rd7, 2;
    mov.f32 %a0, 0.0; mov.f32 %a1, 0.0; mov.f32 %a2, 0.0; mov.f32 %a3, 0.0;
    mov.u32 %r8, 0;
    mov.u64 %rd8, sm_w;
L_MG_LOOP:
    setp.ge.u32 %p0, %r8, 16; @%p0 bra L_MG_STORE;
    ld.shared.f32 %w, [%rd8];
    setp.eq.f32 %p1, %w, 0.0; @%p1 bra L_MG_SKIP;
    ld.global.v2.f32 {%v0, %v1}, [%rd5 + 0];
    fma.rn.f32 %a0, %v0, %w, %a0; fma.rn.f32 %a1, %v1, %w, %a1;
    @!%p_d512 bra L_MG_SKIP;
    ld.global.v2.f32 {%v2, %v3}, [%rd5 + 1024];
    fma.rn.f32 %a2, %v2, %w, %a2; fma.rn.f32 %a3, %v3, %w, %a3;
L_MG_SKIP:
    add.u64 %rd5, %rd5, %rd7; add.u64 %rd8, %rd8, 4; add.u32 %r8, %r8, 1; bra L_MG_LOOP;
L_MG_STORE:
    mul.rn.f32 %a0, %a0, %invl; mul.rn.f32 %a1, %a1, %invl;
    mul.wide.u32 %rd9, %r5, %r1; add.u64 %rd9, %rd9, %rd6;
    shl.b64 %rd10, %rd9, 2; add.u64 %rd10, %rd2, %rd10;
    st.global.v2.f32 [%rd10 + 0], {%a0, %a1};
    @%p_d512 mul.rn.f32 %a2, %a2, %invl; @%p_d512 mul.rn.f32 %a3, %a3, %invl;
    @%p_d512 st.global.v2.f32 [%rd10 + 1024], {%a2, %a3};
    @!%p_bf bra L_MG_EXIT;
    shl.b64 %rd11, %rd9, 1; add.u64 %rd11, %rd3, %rd11;
    cvt.rn.bf16x2.f32 %hb0, %a1, %a0;
    st.global.b32 [%rd11 + 0], %hb0;
    @%p_d512 cvt.rn.bf16x2.f32 %hb1, %a3, %a2;
    @%p_d512 st.global.b32 [%rd11 + 512], %hb1;
L_MG_EXIT:
    ret;
}
"#;
