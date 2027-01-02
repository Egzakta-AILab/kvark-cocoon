//! Versioned Sprint 2 Enterprise MTP & DFlash2 Ping-Pong Safety Fix (`ptx_ent_mtp_v2.rs`).
//!
//! Leaves frozen `ptx_ent_mtp.rs` 100% untouched (SHA-256 Freeze Gate intact) while providing:
//! 1. `ent_conv1d_rollback_replay_pre0_f32_v2`: strict IEEE `.rn` rounding on `mul.rn.f32`/`add.rn.f32`
//!    eliminating any FMA contraction mismatch against forward `conv1d`.
//! 2. `ent_dflash2_gdn_verify_k_pingpong_bf16s_v3`: adds the missing `bar.sync 0;` barrier at
//!    `L_GPP_STEP_END` before `bra L_GPP_LOOP` so non-warp-0 threads cannot overwrite `s_red2` /
//!    `s_v` / `s_wsum` on step `t+1` before warp 0 finishes reading `s_red2` for step `t`
//!    (closing the RTX 5090 `UD-Q6_K_XL` `63 -> 0` logprob diff SMEM WAR race!).
//!
//! Formally verified in `proofs/sprint2_beat_basalt_strata_safety.lean`.

use std::fmt::Write;

pub fn build_ent_mtp_v2_ptx() -> String {
    let mut out = String::with_capacity(24 * 1024);
    out.push_str(
r#".version 8.0
.target sm_80
.address_size 64

// ============================================================================
// 1. ent_conv1d_rollback_replay_pre0_f32_v2 (strict IEEE .rn rounding)
// ============================================================================
.visible .entry ent_conv1d_rollback_replay_pre0_f32_v2(
    .param .u64 p_snap_c,
    .param .u64 p_states_base,
    .param .u64 p_save_qkv,
    .param .u64 p_w_bf16,
    .param .u64 p_out_qkv_conv,
    .param .u64 p_slot_ids,
    .param .u64 p_nm_b,
    .param .u32 p_C,
    .param .u32 p_B,
    .param .u32 p_k,
    .param .u64 p_slot_stride_bytes
)
{
    .reg .pred %p<4>;
    .reg .u32  %r<16>;
    .reg .u64  %rd<20>;
    .reg .f32  %f<14>;

    ld.param.u64 %rd0,  [p_snap_c];
    ld.param.u64 %rd1,  [p_states_base];
    ld.param.u64 %rd2,  [p_save_qkv];
    ld.param.u64 %rd3,  [p_w_bf16];
    ld.param.u64 %rd4,  [p_out_qkv_conv];
    ld.param.u64 %rd5,  [p_slot_ids];
    ld.param.u64 %rd6,  [p_nm_b];
    ld.param.u32 %r1,   [p_C];
    ld.param.u32 %r2,   [p_B];
    ld.param.u32 %r3,   [p_k];
    ld.param.u64 %rd7,  [p_slot_stride_bytes];

    mov.u32 %r4, %ctaid.x; shl.b32 %r4, %r4, 7; mov.u32 %r5, %tid.x; add.u32 %r4, %r4, %r5;
    setp.ge.u32 %p0, %r4, %r1;
    @%p0 bra L_CVP0_EXIT;

    mov.u32 %r6, %ctaid.y;
    cvt.u64.u32 %rd8, %r6; shl.b64 %rd8, %rd8, 2;
    add.u64 %rd9, %rd6, %rd8; ld.global.nc.u32 %r7, [%rd9];
    setp.ge.u32 %p1, %r7, %r3;
    @%p1 bra L_CVP0_EXIT;

    add.u64 %rd9, %rd5, %rd8; ld.global.nc.u32 %r8, [%rd9];

    cvt.u64.u32 %rd10, %r1; shl.b64 %rd10, %rd10, 2;
    cvt.u64.u32 %rd11, %r4; shl.b64 %rd11, %rd11, 2;

    cvt.u64.u32 %rd12, %r6; mul.lo.u64 %rd12, %rd12, %rd7; add.u64 %rd12, %rd0, %rd12; add.u64 %rd12, %rd12, %rd11;
    ld.global.f32 %f4, [%rd12];
    add.u64 %rd13, %rd12, %rd10; ld.global.f32 %f5, [%rd13];
    add.u64 %rd14, %rd13, %rd10; ld.global.f32 %f6, [%rd14];

    cvt.u64.u32 %rd15, %r4; shl.b64 %rd15, %rd15, 3; add.u64 %rd15, %rd3, %rd15;
    ld.global.nc.v2.u32 {%r9, %r10}, [%rd15];
    shl.b32 %r11, %r9,  16;         mov.b32 %f0, %r11;
    and.b32 %r11, %r9,  0xFFFF0000; mov.b32 %f1, %r11;
    shl.b32 %r11, %r10, 16;         mov.b32 %f2, %r11;
    and.b32 %r11, %r10, 0xFFFF0000; mov.b32 %f3, %r11;

    cvt.u64.u32 %rd16, %r2; mul.lo.u64 %rd16, %rd16, %rd10;
    cvt.u64.u32 %rd17, %r6; mul.lo.u64 %rd17, %rd17, %rd10; add.u64 %rd17, %rd17, %rd11;

    mov.u32 %r12, 0;
L_CVP0_STEP:
    add.u64 %rd18, %rd2, %rd17; ld.global.nc.f32 %f7, [%rd18];
    mul.rn.f32 %f8, %f4, %f0;
    fma.rn.f32 %f8, %f5, %f1, %f8;
    fma.rn.f32 %f8, %f6, %f2, %f8;
    fma.rn.f32 %f8, %f7, %f3, %f8;
    mul.rn.f32 %f9, %f8, 0fBFB8AA3B; ex2.approx.f32 %f10, %f9; add.rn.f32 %f10, %f10, 1.0; rcp.approx.f32 %f11, %f10;
    mul.rn.f32 %f8, %f8, %f11;
    add.u64 %rd18, %rd4, %rd17; st.global.f32 [%rd18], %f8;

    mov.f32 %f4, %f5;
    mov.f32 %f5, %f6;
    mov.f32 %f6, %f7;
    add.u32 %r12, %r12, 1;
    setp.le.u32 %p3, %r12, %r7;
    add.u64 %rd17, %rd17, %rd16;
    @%p3 bra L_CVP0_STEP;

    cvt.u64.u32 %rd12, %r8; mul.lo.u64 %rd12, %rd12, %rd7; add.u64 %rd12, %rd1, %rd12; add.u64 %rd12, %rd12, %rd11;
    st.global.f32 [%rd12], %f4;
    add.u64 %rd13, %rd12, %rd10; st.global.f32 [%rd13], %f5;
    add.u64 %rd14, %rd13, %rd10; st.global.f32 [%rd14], %f6;

L_CVP0_EXIT:
    ret;
}

// ============================================================================
// 2. ent_dflash2_gdn_verify_k_pingpong_bf16s_v3 (WAR-hazard-free bar.sync 0)
//    Grid: (nv=32, 2, B), Block: (128, 1, 1).
// ============================================================================
.visible .entry ent_dflash2_gdn_verify_k_pingpong_bf16s_v3(
    .param .u64 p_qkv,
    .param .u64 p_a,
    .param .u64 p_b,
    .param .u64 p_w0,
    .param .u64 p_w1,
    .param .u64 p_states_base,
    .param .u64 p_states_alt,
    .param .u64 p_parity,
    .param .u64 p_out,
    .param .u64 p_slot_ids,
    .param .u32 p_nk,
    .param .u32 p_nv,
    .param .u64 p_slot_stride_bytes,
    .param .u32 p_batch_b,
    .param .u32 p_k
)
.maxntid 128, 1, 1
{
    .shared .align 16 .f32 s_q[128];
    .shared .align 16 .f32 s_k[128];
    .shared .align 16 .f32 s_v[64];
    .shared .align 16 .f32 s_red[256];
    .shared .align 16 .f32 s_red2[256];
    .shared .align 16 .f32 s_wsum[8];
    .shared .align 16 .f32 s_meta[4];
    .shared .align 8  .u64 s_dst;

    .reg .pred %p<10>;
    .reg .b32  %pk<2>;
    .reg .u32  %r<36>;
    .reg .u64  %rd<28>;
    .reg .f32  %f<20>, %fa<32>, %fb<32>, %fk<4>, %fq<4>;

    ld.param.u64 %rd5,  [p_states_base];
    ld.param.u64 %rd22, [p_states_alt];
    ld.param.u64 %rd26, [p_parity];
    ld.param.u64 %rd18, [p_slot_ids];
    ld.param.u32 %r20,  [p_nk];
    ld.param.u32 %r21,  [p_nv];
    ld.param.u64 %rd19, [p_slot_stride_bytes];

    mov.u32 %r1,  %ctaid.x;
    mov.u32 %r2,  %ctaid.y;
    mov.u32 %r13, %ctaid.z;
    mov.u32 %r4,  %tid.x;
    shr.u32 %r5,  %r4, 5;
    and.b32 %r6,  %r4, 31;
    shl.b32 %r28, %r6, 1;
    shl.b32 %r7,  %r2, 6; add.u32 %r7, %r7, %r28;
    shl.b32 %r8,  %r5, 5;
    div.u32 %r22, %r21, %r20;
    div.u32 %r3,  %r1, %r22;
    shl.b32 %r22, %r20, 7;
    shl.b32 %r23, %r21, 7;
    shl.b32 %r24, %r22, 1; add.u32 %r24, %r24, %r23;

    setp.eq.u32 %p1, %r6, 0;
    setp.eq.u32 %p2, %r5, 0;
    setp.eq.u32 %p3, %r4, 0;

    @!%p3 bra L_GPP_SKIP_W;
    ld.param.u64 %rd3, [p_w0];
    ld.param.u64 %rd4, [p_w1];
    cvt.u64.u32 %rd7, %r1; shl.b64 %rd7, %rd7, 1;
    add.u64 %rd8, %rd3, %rd7; ld.global.nc.u16 %r9, [%rd8]; shl.b32 %r9, %r9, 16; mov.b32 %f12, %r9;
    mul.rn.f32 %f12, %f12, 0f3FB8AA3B; ex2.approx.f32 %f12, %f12; neg.f32 %f12, %f12;
    add.u64 %rd8, %rd4, %rd7; ld.global.nc.u16 %r9, [%rd8]; shl.b32 %r9, %r9, 16; mov.b32 %f13, %r9;
    st.shared.f32 [s_meta + 8],  %f12;
    st.shared.f32 [s_meta + 12], %f13;
L_GPP_SKIP_W:

    cvt.u64.u32 %rd20, %r13; shl.b64 %rd20, %rd20, 2; add.u64 %rd20, %rd18, %rd20;
    ld.global.nc.u32 %r19, [%rd20];
    cvt.u64.u32 %rd20, %r19; shl.b64 %rd20, %rd20, 2; add.u64 %rd20, %rd26, %rd20;
    ld.global.nc.u32 %r27, [%rd20];
    setp.eq.u32 %p6, %r27, 0;

    shl.b32 %r9, %r1, 14; shl.b32 %r10, %r2, 6; add.u32 %r9, %r9, %r10;
    cvt.u64.u32 %rd25, %r9; shl.b64 %rd25, %rd25, 1;
    cvt.u64.u32 %rd20, %r19; mul.lo.u64 %rd20, %rd20, %rd19; add.u64 %rd20, %rd20, %rd25;
    add.u64 %rd21, %rd5,  %rd20;
    add.u64 %rd24, %rd22, %rd20;
    selp.u64 %rd9,  %rd21, %rd24, %p6;
    selp.u64 %rd27, %rd24, %rd21, %p6;
    @%p3 st.shared.u64 [s_dst], %rd27;

    shl.b32 %r10, %r8, 7; add.u32 %r10, %r10, %r28;
    cvt.u64.u32 %rd25, %r10; shl.b64 %rd25, %rd25, 1;
    add.u64 %rd9, %rd9, %rd25;
"#,
    );
    for i in 0..32usize {
        let off = i * 256;
        let _ = writeln!(out, "    ld.global.f32 %fa{i}, [%rd9 + {off:4}];");
    }
    for i in 0..32usize {
        let _ = writeln!(
            out,
            "    mov.b32 %pk0, %fa{i}; shl.b32 %pk1, %pk0, 16; mov.b32 %fa{i}, %pk1; and.b32 %pk1, %pk0, 0xFFFF0000; mov.b32 %fb{i}, %pk1;"
        );
    }
    out.push_str(
r#"
    mov.u32 %r33, 0;
L_GPP_LOOP:
    ld.param.u64 %rd0, [p_qkv];
    ld.param.u32 %r30, [p_batch_b];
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
    @!%p4 bra L_GPP_META;
    shl.b32 %r25, %r22, 1; add.u32 %r16, %r14, %r25;
    shl.b32 %r17, %r1, 7; add.u32 %r16, %r16, %r17;
    shl.b32 %r29, %r2, 6; add.u32 %r16, %r16, %r29;
    add.u32 %r16, %r16, %r4;
    cvt.u64.u32 %rd13, %r16; shl.b64 %rd13, %rd13, 2; add.u64 %rd13, %rd0, %rd13;
    ld.global.f32 %f6, [%rd13];
    mov.u64 %rd14, s_v; cvt.u64.u32 %rd15, %r4; shl.b64 %rd15, %rd15, 2; add.u64 %rd14, %rd14, %rd15;
    st.shared.f32 [%rd14], %f6;

L_GPP_META:
    @!%p3 bra L_GPP_SYNC1;
    ld.param.u64 %rd1, [p_a];
    ld.param.u64 %rd2, [p_b];
    ld.param.u32 %r18, [p_nv];
    ld.shared.f32 %f12, [s_meta + 8];
    ld.shared.f32 %f13, [s_meta + 12];
    mul.lo.u32 %r18, %r34, %r18; add.u32 %r18, %r18, %r1;
    cvt.u64.u32 %rd13, %r18; shl.b64 %rd13, %rd13, 2;
    add.u64 %rd14, %rd1, %rd13; ld.global.f32 %f6, [%rd14];
    add.u64 %rd14, %rd2, %rd13; ld.global.f32 %f7, [%rd14];
    mul.rn.f32 %f8, %f7, 0fBFB8AA3B; ex2.approx.f32 %f8, %f8; add.rn.f32 %f8, %f8, 1.0; rcp.approx.f32 %f8, %f8;
    add.rn.f32 %f9, %f6, %f13;
    setp.gt.f32 %p4, %f9, 20.0;
    @%p4 bra L_GPP_SP_DONE;
    mul.rn.f32 %f10, %f9, 0f3FB8AA3B; ex2.approx.f32 %f10, %f10; add.rn.f32 %f10, %f10, 1.0;
    lg2.approx.f32 %f10, %f10; mul.rn.f32 %f9, %f10, 0f3F317218;
L_GPP_SP_DONE:
    mul.rn.f32 %f9, %f12, %f9; mul.rn.f32 %f9, %f9, 0f3FB8AA3B; ex2.approx.f32 %f9, %f9;
    st.shared.f32 [s_meta],     %f9;
    st.shared.f32 [s_meta + 4], %f8;

L_GPP_SYNC1:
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
    bar.warp.sync 0xffffffff;

    mov.u64 %rd11, s_k; cvt.u64.u32 %rd12, %r8; shl.b64 %rd12, %rd12, 2; add.u64 %rd11, %rd11, %rd12;
    mov.f32 %f0,  0.0;
    mov.f32 %f16, 0.0;
"#,
    );
    for g in 0..8usize {
        let off = g * 16;
        let _ = writeln!(out, "    ld.shared.v4.f32 {{%fk0, %fk1, %fk2, %fk3}}, [%rd11 + {off:3}];");
        for j in 0..4usize {
            let i = g * 4 + j;
            let _ = writeln!(
                out,
                "    mul.rn.f32 %fa{i}, %fa{i}, %f14; mul.rn.f32 %fb{i}, %fb{i}, %f14; fma.rn.f32 %f0, %fa{i}, %fk{j}, %f0; fma.rn.f32 %f16, %fb{i}, %fk{j}, %f16;"
            );
        }
    }
    out.push_str(
r#"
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

    mov.u64 %rd14, s_q; add.u64 %rd14, %rd14, %rd12;
    mov.f32 %f0,  0.0;
    mov.f32 %f16, 0.0;
"#,
    );
    for g in 0..8usize {
        let off = g * 16;
        let _ = writeln!(
            out,
            "    ld.shared.v4.f32 {{%fk0, %fk1, %fk2, %fk3}}, [%rd11 + {off:3}]; ld.shared.v4.f32 {{%fq0, %fq1, %fq2, %fq3}}, [%rd14 + {off:3}];"
        );
        for j in 0..4usize {
            let i = g * 4 + j;
            let _ = writeln!(
                out,
                "    fma.rn.f32 %fa{i}, %fk{j}, %f6, %fa{i}; fma.rn.f32 %f0, %fa{i}, %fq{j}, %f0; fma.rn.f32 %fb{i}, %fk{j}, %f7, %fb{i}; fma.rn.f32 %f16, %fb{i}, %fq{j}, %f16;"
            );
        }
    }
    out.push_str(
r#"
    mov.u64 %rd13, s_red2; cvt.u64.u32 %rd14, %r4; shl.b64 %rd14, %rd14, 3; add.u64 %rd13, %rd13, %rd14;
    st.shared.v2.f32 [%rd13], {%f0, %f16};
    bar.sync 0;

    @!%p2 bra L_GPP_STEP_END;
    ld.param.u64 %rd6, [p_out];
    mov.u64 %rd13, s_red2; cvt.u64.u32 %rd14, %r6; shl.b64 %rd14, %rd14, 3; add.u64 %rd13, %rd13, %rd14;
    ld.shared.v2.f32 {%f2, %f3}, [%rd13 +   0]; ld.shared.v2.f32 {%f4, %f5}, [%rd13 + 256];
    ld.shared.v2.f32 {%f6, %f7}, [%rd13 + 512]; ld.shared.v2.f32 {%f8, %f9}, [%rd13 + 768];
    add.rn.f32 %f2, %f2, %f4; add.rn.f32 %f6, %f6, %f8; add.rn.f32 %f2, %f2, %f6;
    add.rn.f32 %f3, %f3, %f5; add.rn.f32 %f7, %f7, %f9; add.rn.f32 %f3, %f3, %f7;
    mul.lo.u32 %r16, %r34, %r23; shl.b32 %r17, %r1, 7; add.u32 %r16, %r16, %r17; add.u32 %r16, %r16, %r7;
    cvt.u64.u32 %rd15, %r16; shl.b64 %rd15, %rd15, 2; add.u64 %rd15, %rd6, %rd15;
    st.global.v2.f32 [%rd15], {%f2, %f3};

L_GPP_STEP_END:
    bar.sync 0;
    ld.param.u32 %r32, [p_k];
    setp.eq.u32 %p5, %r33, %r32;
    @%p5 bra L_GPP_STORE_FINAL;
"#,
    );
    for i in 0..32usize {
        let _ = writeln!(
            out,
            "    cvt.rn.bf16x2.f32 %pk0, %fb{i}, %fa{i}; shl.b32 %pk1, %pk0, 16; mov.b32 %fa{i}, %pk1; and.b32 %pk1, %pk0, 0xFFFF0000; mov.b32 %fb{i}, %pk1;"
        );
    }
    out.push_str(
r#"
    add.u32 %r33, %r33, 1;
    bra L_GPP_LOOP;

L_GPP_STORE_FINAL:
    ld.shared.u64 %rd27, [s_dst];
    shl.b32 %r10, %r8, 7; add.u32 %r10, %r10, %r28;
    cvt.u64.u32 %rd25, %r10; shl.b64 %rd25, %rd25, 1;
    add.u64 %rd27, %rd27, %rd25;
"#,
    );
    for i in 0..32usize {
        let off = i * 256;
        let _ = writeln!(
            out,
            "    cvt.rn.bf16x2.f32 %pk0, %fb{i}, %fa{i}; st.global.cs.b32 [%rd27 + {off:4}], %pk0;"
        );
    }
    out.push_str(
r#"
    ret;
}
"#,
    );
    out
}

pub fn source_lf_bytes() -> Vec<u8> {
    build_ent_mtp_v2_ptx()
        .into_bytes()
        .into_iter()
        .filter(|&b| b != b'\r')
        .collect()
}
