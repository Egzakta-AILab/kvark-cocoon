//! Isolated Hopper SM90a Block-Library Relative-Bias Sink GQA Attention (`ptx_hopper_i2_attn`).
//!
//! 1. `q_blocks_i2_gqa_rel_sink_dec_tc_async`      - 1-warp BKV=16 2-stage cp.async.cg + mma.m16n8k16 decode
//! 2. `q_blocks_i2_gqa_rel_sink_dec_merge_sk`      - Deterministic Split-KV merge + sigmoid gate (arbitrary sk)
//! 3. `q_blocks_i2_gqa_rel_sink_prefill_wgmma_2wg` - 2-WG BQ=128 BKV=64 2-stage + WGMMA Toeplitz R@RP^T + packed
//!
//! Pure ASCII PTX 8.4 (`sm_90a`), explicit `.rn` rounding on every FP32 op.

pub const HOPPER_I2_ATTN_PTX: &str = r#"
.version 8.4
.target sm_90a
.address_size 64

.extern .shared .align 1024 .b8 s_dyn[];

// 1. q_blocks_i2_gqa_rel_sink_dec_tc_async
//    1-warp (32t) BKV=16 2-stage cp.async.cg + mma.m16n8k16 Relative-Bias Sink GQA Decode (hd=128, d_rel=16).
//    Grid: (nkv, M, sk), Block: (32, 1, 1). Static SMEM = 21.5 KiB (10 CTAs/SM). Zero bar.sync. 0-ULP BI.
.visible .entry q_blocks_i2_gqa_rel_sink_dec_tc_async(
    .param .u64 p_q, .param .u64 p_r, .param .u64 p_sinks, .param .u64 p_rel_proj_t,
    .param .u64 p_k_cache, .param .u64 p_v_cache, .param .u64 p_part, .param .u64 p_meta,
    .param .u32 p_nq, .param .u32 p_nkv, .param .u32 p_window, .param .u32 p_rel_extent,
    .param .u64 p_kv_stride, .param .u32 p_batched, .param .u32 p_pos_off, .param .u32 p_sk
)
.maxntid 32, 1, 1
{
    .shared .align 128 .b8 s_q[4096];
    .shared .align 128 .b8 s_k[8192];
    .shared .align 128 .b8 s_v[8192];
    .shared .align 128 .b8 s_rp[1024];
    .reg .pred %p<12>;
    .reg .u32 %lane, %gid, %tid4, %hkv, %m, %sk_id, %sk, %nq, %nkv, %gqa, %win, %rel_ext, %bat, %pos_off;
    .reg .u32 %sid, %pos, %kv_end, %t_start, %tot, %per, %t0, %t1, %kv_base, %nxt_base, %stg, %nstg;
    .reg .u32 %r<32>, %sq_base, %sk_base, %sv_base, %srp_base, %sptr, %s_cur, %s_nxt, %sz;
    .reg .u64 %pq, %pr, %psk, %prpt, %pkc, %pvc, %ppart, %pmeta, %kv_stride;
    .reg .u64 %slot_off, %kbase, %vbase, %kv_row_b, %addr, %off, %src0, %src1;
    .reg .b32 %ra0, %ra1, %ra2, %ra3, %a0, %a1, %a2, %a3, %b0, %b1, %b2, %b3, %pa0, %pa1, %pa2, %pa3;
    .reg .f32 %o<64>, %s0_<4>, %s1_<4>, %f<12>;
    .reg .f32 %m0, %m1, %l0, %l1, %mn0, %mn1, %al0, %al1, %df;

    ld.param.u64 %pq, [p_q]; ld.param.u64 %pr, [p_r]; ld.param.u64 %psk, [p_sinks]; ld.param.u64 %prpt, [p_rel_proj_t];
    ld.param.u64 %pkc, [p_k_cache]; ld.param.u64 %pvc, [p_v_cache]; ld.param.u64 %ppart, [p_part]; ld.param.u64 %pmeta, [p_meta];
    ld.param.u32 %nq, [p_nq]; ld.param.u32 %nkv, [p_nkv]; ld.param.u32 %win, [p_window]; ld.param.u32 %rel_ext, [p_rel_extent];
    ld.param.u64 %kv_stride, [p_kv_stride]; ld.param.u32 %bat, [p_batched]; ld.param.u32 %pos_off, [p_pos_off]; ld.param.u32 %sk, [p_sk];

    mov.u32 %lane, %tid.x; shr.u32 %gid, %lane, 2; and.b32 %tid4, %lane, 3;
    mov.u32 %hkv, %ctaid.x; mov.u32 %m, %ctaid.y; mov.u32 %sk_id, %ctaid.z;
    div.u32 %gqa, %nq, %nkv;
    setp.ne.u32 %p0, %bat, 0; @%p0 bra L_DTC_BAT;
    mov.u32 %sid, 0; ld.global.u32 %pos, [%pmeta]; add.u32 %pos, %pos, %m; bra L_DTC_META;
L_DTC_BAT:
    mul.wide.u32 %off, %m, 4; add.u64 %addr, %pmeta, %off; ld.global.nc.u32 %sid, [%addr];
    cvt.u64.u32 %off, %pos_off; add.u64 %addr, %addr, %off; ld.global.nc.u32 %pos, [%addr];
L_DTC_META:
    mov.u32 %sq_base, s_q; mov.u32 %sk_base, s_k; mov.u32 %sv_base, s_v; mov.u32 %srp_base, s_rp;

    // 1. Load Q[gqa, 128] * (1/sqrt(128)) -> s_q[2 chunks x 2048 B] (128B swizzled, zero-padded to 16 rows)
    mul.lo.u32 %r20, %hkv, %gqa; // hq_base
    shr.u32 %r0, %lane, 3; // 0..3
    and.b32 %r1, %lane, 7; // c in 0..7
    mov.u32 %r2, 0;
L_DTC_LDQ:
    add.u32 %r3, %r2, %r0; // row in 0..15
    and.b32 %r4, %r3, 7; xor.b32 %r4, %r1, %r4;
    shl.b32 %r5, %r3, 7; shl.b32 %r4, %r4, 4; add.u32 %r5, %r5, %r4; add.u32 %sptr, %sq_base, %r5;
    setp.lt.u32 %p1, %r3, %gqa;
    mov.b32 %a0, 0; mov.b32 %a1, 0; mov.b32 %a2, 0; mov.b32 %a3, 0;
    mov.b32 %b0, 0; mov.b32 %b1, 0; mov.b32 %b2, 0; mov.b32 %b3, 0;
    @!%p1 bra L_DTC_LDQ_ST;
    add.u32 %r6, %r20, %r3; mul.lo.u32 %r7, %m, %nq; add.u32 %r7, %r7, %r6;
    shl.b32 %r7, %r7, 7; shl.b32 %r8, %r1, 3; add.u32 %r7, %r7, %r8;
    mul.wide.u32 %off, %r7, 4; add.u64 %addr, %pq, %off;
    ld.global.nc.v4.f32 {%f0, %f1, %f2, %f3}, [%addr +   0];
    ld.global.nc.v4.f32 {%f4, %f5, %f6, %f7}, [%addr +  16];
    mul.rn.f32 %f0, %f0, 0f3DB504F3; mul.rn.f32 %f1, %f1, 0f3DB504F3; mul.rn.f32 %f2, %f2, 0f3DB504F3; mul.rn.f32 %f3, %f3, 0f3DB504F3;
    mul.rn.f32 %f4, %f4, 0f3DB504F3; mul.rn.f32 %f5, %f5, 0f3DB504F3; mul.rn.f32 %f6, %f6, 0f3DB504F3; mul.rn.f32 %f7, %f7, 0f3DB504F3;
    cvt.rn.bf16x2.f32 %a0, %f1, %f0; cvt.rn.bf16x2.f32 %a1, %f3, %f2; cvt.rn.bf16x2.f32 %a2, %f5, %f4; cvt.rn.bf16x2.f32 %a3, %f7, %f6;
    ld.global.nc.v4.f32 {%f0, %f1, %f2, %f3}, [%addr + 256];
    ld.global.nc.v4.f32 {%f4, %f5, %f6, %f7}, [%addr + 272];
    mul.rn.f32 %f0, %f0, 0f3DB504F3; mul.rn.f32 %f1, %f1, 0f3DB504F3; mul.rn.f32 %f2, %f2, 0f3DB504F3; mul.rn.f32 %f3, %f3, 0f3DB504F3;
    mul.rn.f32 %f4, %f4, 0f3DB504F3; mul.rn.f32 %f5, %f5, 0f3DB504F3; mul.rn.f32 %f6, %f6, 0f3DB504F3; mul.rn.f32 %f7, %f7, 0f3DB504F3;
    cvt.rn.bf16x2.f32 %b0, %f1, %f0; cvt.rn.bf16x2.f32 %b1, %f3, %f2; cvt.rn.bf16x2.f32 %b2, %f5, %f4; cvt.rn.bf16x2.f32 %b3, %f7, %f6;
L_DTC_LDQ_ST:
    st.shared.v4.b32 [%sptr +    0], {%a0, %a1, %a2, %a3};
    st.shared.v4.b32 [%sptr + 2048], {%b0, %b1, %b2, %b3};
    add.u32 %r2, %r2, 4; setp.lt.u32 %p1, %r2, 16; @%p1 bra L_DTC_LDQ;

    // 2. Load R[gqa, 16] directly into m16n8k16 A-fragment regs {ra0, ra1, ra2, ra3}
    mov.b32 %ra0, 0; mov.b32 %ra1, 0; mov.b32 %ra2, 0; mov.b32 %ra3, 0;
    shl.b32 %r6, %tid4, 1;
    setp.lt.u32 %p1, %gid, %gqa; @!%p1 bra L_DTC_R1;
    add.u32 %r7, %r20, %gid; mul.lo.u32 %r8, %m, %nq; add.u32 %r8, %r8, %r7; shl.b32 %r8, %r8, 4; add.u32 %r8, %r8, %r6;
    mul.wide.u32 %off, %r8, 4; add.u64 %addr, %pr, %off;
    ld.global.nc.v2.f32 {%f0, %f1}, [%addr +  0]; cvt.rn.bf16x2.f32 %ra0, %f1, %f0;
    ld.global.nc.v2.f32 {%f2, %f3}, [%addr + 32]; cvt.rn.bf16x2.f32 %ra2, %f3, %f2;
L_DTC_R1:
    add.u32 %r5, %gid, 8; setp.lt.u32 %p2, %r5, %gqa; @!%p2 bra L_DTC_SINK;
    add.u32 %r7, %r20, %r5; mul.lo.u32 %r8, %m, %nq; add.u32 %r8, %r8, %r7; shl.b32 %r8, %r8, 4; add.u32 %r8, %r8, %r6;
    mul.wide.u32 %off, %r8, 4; add.u64 %addr, %pr, %off;
    ld.global.nc.v2.f32 {%f0, %f1}, [%addr +  0]; cvt.rn.bf16x2.f32 %ra1, %f1, %f0;
    ld.global.nc.v2.f32 {%f2, %f3}, [%addr + 32]; cvt.rn.bf16x2.f32 %ra3, %f3, %f2;

L_DTC_SINK:
    mov.f32 %m0, 0fF149F2CA; mov.f32 %m1, 0fF149F2CA; mov.f32 %l0, 0.0; mov.f32 %l1, 0.0;
    setp.eq.u32 %p0, %sk_id, 0; @!%p0 bra L_DTC_ZERO_O;
    @!%p1 bra L_DTC_SK1;
    add.u32 %r7, %r20, %gid; mul.lo.u32 %r8, %m, %nq; add.u32 %r8, %r8, %r7; mul.wide.u32 %off, %r8, 4; add.u64 %addr, %psk, %off;
    ld.global.nc.f32 %m0, [%addr]; mov.f32 %l0, 1.0;
L_DTC_SK1:
    @!%p2 bra L_DTC_ZERO_O;
    add.u32 %r7, %r20, %r5; mul.lo.u32 %r8, %m, %nq; add.u32 %r8, %r8, %r7; mul.wide.u32 %off, %r8, 4; add.u64 %addr, %psk, %off;
    ld.global.nc.f32 %m1, [%addr]; mov.f32 %l1, 1.0;

L_DTC_ZERO_O:
    mov.f32 %o0, 0.0; mov.f32 %o1, 0.0; mov.f32 %o2, 0.0; mov.f32 %o3, 0.0; mov.f32 %o4, 0.0; mov.f32 %o5, 0.0; mov.f32 %o6, 0.0; mov.f32 %o7, 0.0;
    mov.f32 %o8, 0.0; mov.f32 %o9, 0.0; mov.f32 %o10, 0.0; mov.f32 %o11, 0.0; mov.f32 %o12, 0.0; mov.f32 %o13, 0.0; mov.f32 %o14, 0.0; mov.f32 %o15, 0.0;
    mov.f32 %o16, 0.0; mov.f32 %o17, 0.0; mov.f32 %o18, 0.0; mov.f32 %o19, 0.0; mov.f32 %o20, 0.0; mov.f32 %o21, 0.0; mov.f32 %o22, 0.0; mov.f32 %o23, 0.0;
    mov.f32 %o24, 0.0; mov.f32 %o25, 0.0; mov.f32 %o26, 0.0; mov.f32 %o27, 0.0; mov.f32 %o28, 0.0; mov.f32 %o29, 0.0; mov.f32 %o30, 0.0; mov.f32 %o31, 0.0;
    mov.f32 %o32, 0.0; mov.f32 %o33, 0.0; mov.f32 %o34, 0.0; mov.f32 %o35, 0.0; mov.f32 %o36, 0.0; mov.f32 %o37, 0.0; mov.f32 %o38, 0.0; mov.f32 %o39, 0.0;
    mov.f32 %o40, 0.0; mov.f32 %o41, 0.0; mov.f32 %o42, 0.0; mov.f32 %o43, 0.0; mov.f32 %o44, 0.0; mov.f32 %o45, 0.0; mov.f32 %o46, 0.0; mov.f32 %o47, 0.0;
    mov.f32 %o48, 0.0; mov.f32 %o49, 0.0; mov.f32 %o50, 0.0; mov.f32 %o51, 0.0; mov.f32 %o52, 0.0; mov.f32 %o53, 0.0; mov.f32 %o54, 0.0; mov.f32 %o55, 0.0;
    mov.f32 %o56, 0.0; mov.f32 %o57, 0.0; mov.f32 %o58, 0.0; mov.f32 %o59, 0.0; mov.f32 %o60, 0.0; mov.f32 %o61, 0.0; mov.f32 %o62, 0.0; mov.f32 %o63, 0.0;
    // 3. Split-KV range [t0, t1)
    mov.u32 %t_start, 0; add.u32 %kv_end, %pos, 1;
    setp.gt.u32 %p3, %win, 0; @!%p3 bra L_DTC_RNG;
    setp.gt.u32 %p4, %kv_end, %win; @%p4 sub.u32 %t_start, %kv_end, %win;
L_DTC_RNG:
    sub.u32 %tot, %kv_end, %t_start;
    add.u32 %per, %tot, %sk; sub.u32 %per, %per, 1; div.u32 %per, %per, %sk;
    mul.lo.u32 %t0, %sk_id, %per; add.u32 %t0, %t_start, %t0;
    add.u32 %t1, %t0, %per; min.u32 %t1, %t1, %kv_end;
    setp.ge.u32 %p3, %t0, %t1; @%p3 bra L_DTC_EPI;

    // Precompute KV base pointers & swizzled SMEM store/load offsets
    cvt.u64.u32 %slot_off, %sid; mul.lo.u64 %slot_off, %slot_off, %kv_stride;
    shl.b32 %r9, %hkv, 8; shl.b32 %r10, %r1, 4; add.u32 %r9, %r9, %r10; cvt.u64.u32 %off, %r9;
    add.u64 %kbase, %pkc, %slot_off; add.u64 %kbase, %kbase, %off;
    add.u64 %vbase, %pvc, %slot_off; add.u64 %vbase, %vbase, %off;
    shl.b32 %r9, %nkv, 8; cvt.u64.u32 %kv_row_b, %r9;

    // Precompute cp.async swizzled SMEM offsets for rb = 0,4,8,12 in %r12..%r15
    // r0 = lane>>3 (0..3), r1 = lane&7 (c in 0..7)
    and.b32 %r4, %r0, 7; xor.b32 %r4, %r1, %r4; shl.b32 %r12, %r0, 7; shl.b32 %r4, %r4, 4; add.u32 %r12, %r12, %r4;
    add.u32 %r3, %r0, 4; and.b32 %r4, %r3, 7; xor.b32 %r4, %r1, %r4; shl.b32 %r13, %r3, 7; shl.b32 %r4, %r4, 4; add.u32 %r13, %r13, %r4;
    add.u32 %r3, %r0, 8; and.b32 %r4, %r3, 7; xor.b32 %r4, %r1, %r4; shl.b32 %r14, %r3, 7; shl.b32 %r4, %r4, 4; add.u32 %r14, %r14, %r4;
    add.u32 %r3, %r0, 12; and.b32 %r4, %r3, 7; xor.b32 %r4, %r1, %r4; shl.b32 %r15, %r3, 7; shl.b32 %r4, %r4, 4; add.u32 %r15, %r15, %r4;
    // RP cp.async offset: r16 = rp_row (lane>>1), r17 = rp_half*16, r18 = rp_row*32 + rp_half*16
    shr.u32 %r16, %lane, 1; and.b32 %r17, %lane, 1; shl.b32 %r17, %r17, 4; shl.b32 %r18, %r16, 5; add.u32 %r18, %r18, %r17;
    // RP ldmatrix offset: r = ((lane>>4)<<3)|(lane&7), half = (lane>>3)&1
    shr.u32 %r3, %lane, 4; shl.b32 %r3, %r3, 3; and.b32 %r4, %lane, 7; or.b32 %r3, %r3, %r4;
    shr.u32 %r4, %lane, 3; and.b32 %r4, %r4, 1; shl.b32 %r19, %r3, 5; shl.b32 %r4, %r4, 4; add.u32 %r19, %r19, %r4;

    // Precompute ldmatrix offsets:
    // Q & V.trans: r = lane&15, c_sub = lane>>4 -> kt=0..3: c = kt*2 + c_sub
    // K: r = ((lane>>4)<<3)|(lane&7), c_sub = (lane>>3)&1 -> kt=0..3: c = kt*2 + c_sub
    and.b32 %r21, %lane, 15; shr.u32 %r22, %lane, 4; // qv_r, qv_csub
    mov.u32 %r23, %r3; shr.u32 %r24, %lane, 3; and.b32 %r24, %r24, 1; // k_r, k_csub
    shl.b32 %r25, %r21, 7; // qv_r * 128
    shl.b32 %r26, %r23, 7; // k_r * 128
    and.b32 %r27, %r21, 7; // qv_r & 7
    and.b32 %r28, %r23, 7; // k_r & 7
    // Prefetch stage 0 (kv_base = t0)
    mov.u32 %kv_base, %t0; mov.u32 %stg, 0; mov.u32 %r30, 0; mov.u32 %r31, 0;
    add.u32 %r3, %kv_base, %r0; add.u32 %r3, %r3, 0;
    setp.lt.u32 %p5, %r3, %t1; selp.u32 %sz, 16, 0, %p5; min.u32 %r3, %r3, %pos;
    cvt.u64.u32 %off, %r3; mul.lo.u64 %off, %off, %kv_row_b;
    add.u64 %src0, %kbase, %off; add.u64 %src1, %vbase, %off;
    add.u32 %sptr, %sk_base, %r30; add.u32 %sptr, %sptr, %r12;
    cp.async.cg.shared.global [%sptr +    0], [%src0 +   0], 16, %sz;
    cp.async.cg.shared.global [%sptr + 2048], [%src0 + 128], 16, %sz;
    add.u32 %sptr, %sv_base, %r30; add.u32 %sptr, %sptr, %r12;
    cp.async.cg.shared.global [%sptr +    0], [%src1 +   0], 16, %sz;
    cp.async.cg.shared.global [%sptr + 2048], [%src1 + 128], 16, %sz;
    add.u32 %r3, %kv_base, %r0; add.u32 %r3, %r3, 4;
    setp.lt.u32 %p5, %r3, %t1; selp.u32 %sz, 16, 0, %p5; min.u32 %r3, %r3, %pos;
    cvt.u64.u32 %off, %r3; mul.lo.u64 %off, %off, %kv_row_b;
    add.u64 %src0, %kbase, %off; add.u64 %src1, %vbase, %off;
    add.u32 %sptr, %sk_base, %r30; add.u32 %sptr, %sptr, %r13;
    cp.async.cg.shared.global [%sptr +    0], [%src0 +   0], 16, %sz;
    cp.async.cg.shared.global [%sptr + 2048], [%src0 + 128], 16, %sz;
    add.u32 %sptr, %sv_base, %r30; add.u32 %sptr, %sptr, %r13;
    cp.async.cg.shared.global [%sptr +    0], [%src1 +   0], 16, %sz;
    cp.async.cg.shared.global [%sptr + 2048], [%src1 + 128], 16, %sz;
    add.u32 %r3, %kv_base, %r0; add.u32 %r3, %r3, 8;
    setp.lt.u32 %p5, %r3, %t1; selp.u32 %sz, 16, 0, %p5; min.u32 %r3, %r3, %pos;
    cvt.u64.u32 %off, %r3; mul.lo.u64 %off, %off, %kv_row_b;
    add.u64 %src0, %kbase, %off; add.u64 %src1, %vbase, %off;
    add.u32 %sptr, %sk_base, %r30; add.u32 %sptr, %sptr, %r14;
    cp.async.cg.shared.global [%sptr +    0], [%src0 +   0], 16, %sz;
    cp.async.cg.shared.global [%sptr + 2048], [%src0 + 128], 16, %sz;
    add.u32 %sptr, %sv_base, %r30; add.u32 %sptr, %sptr, %r14;
    cp.async.cg.shared.global [%sptr +    0], [%src1 +   0], 16, %sz;
    cp.async.cg.shared.global [%sptr + 2048], [%src1 + 128], 16, %sz;
    add.u32 %r3, %kv_base, %r0; add.u32 %r3, %r3, 12;
    setp.lt.u32 %p5, %r3, %t1; selp.u32 %sz, 16, 0, %p5; min.u32 %r3, %r3, %pos;
    cvt.u64.u32 %off, %r3; mul.lo.u64 %off, %off, %kv_row_b;
    add.u64 %src0, %kbase, %off; add.u64 %src1, %vbase, %off;
    add.u32 %sptr, %sk_base, %r30; add.u32 %sptr, %sptr, %r15;
    cp.async.cg.shared.global [%sptr +    0], [%src0 +   0], 16, %sz;
    cp.async.cg.shared.global [%sptr + 2048], [%src0 + 128], 16, %sz;
    add.u32 %sptr, %sv_base, %r30; add.u32 %sptr, %sptr, %r15;
    cp.async.cg.shared.global [%sptr +    0], [%src1 +   0], 16, %sz;
    cp.async.cg.shared.global [%sptr + 2048], [%src1 + 128], 16, %sz;
    add.u32 %r3, %kv_base, %r16; setp.lt.u32 %p5, %r3, %t1; sub.u32 %r4, %pos, %r3;
    setp.lt.u32 %p6, %r4, %rel_ext; and.pred %p5, %p5, %p6;
    selp.u32 %sz, 16, 0, %p5; selp.u32 %r4, %r4, 0, %p5;
    shl.b32 %r4, %r4, 5; add.u32 %r4, %r4, %r17; cvt.u64.u32 %off, %r4; add.u64 %src0, %prpt, %off;
    add.u32 %sptr, %srp_base, %r31; add.u32 %sptr, %sptr, %r18;
    cp.async.cg.shared.global [%sptr], [%src0], 16, %sz;
    cp.async.commit_group;
L_DTC_LOOP:
    add.u32 %nxt_base, %kv_base, 16;
    setp.lt.u32 %p7, %nxt_base, %t1;
    @!%p7 bra L_DTC_W0;
    xor.b32 %nstg, %stg, 1; shl.b32 %r30, %nstg, 12; shl.b32 %r31, %nstg, 9;
    add.u32 %r3, %nxt_base, %r0; add.u32 %r3, %r3, 0;
    setp.lt.u32 %p5, %r3, %t1; selp.u32 %sz, 16, 0, %p5; min.u32 %r3, %r3, %pos;
    cvt.u64.u32 %off, %r3; mul.lo.u64 %off, %off, %kv_row_b;
    add.u64 %src0, %kbase, %off; add.u64 %src1, %vbase, %off;
    add.u32 %sptr, %sk_base, %r30; add.u32 %sptr, %sptr, %r12;
    cp.async.cg.shared.global [%sptr +    0], [%src0 +   0], 16, %sz;
    cp.async.cg.shared.global [%sptr + 2048], [%src0 + 128], 16, %sz;
    add.u32 %sptr, %sv_base, %r30; add.u32 %sptr, %sptr, %r12;
    cp.async.cg.shared.global [%sptr +    0], [%src1 +   0], 16, %sz;
    cp.async.cg.shared.global [%sptr + 2048], [%src1 + 128], 16, %sz;
    add.u32 %r3, %nxt_base, %r0; add.u32 %r3, %r3, 4;
    setp.lt.u32 %p5, %r3, %t1; selp.u32 %sz, 16, 0, %p5; min.u32 %r3, %r3, %pos;
    cvt.u64.u32 %off, %r3; mul.lo.u64 %off, %off, %kv_row_b;
    add.u64 %src0, %kbase, %off; add.u64 %src1, %vbase, %off;
    add.u32 %sptr, %sk_base, %r30; add.u32 %sptr, %sptr, %r13;
    cp.async.cg.shared.global [%sptr +    0], [%src0 +   0], 16, %sz;
    cp.async.cg.shared.global [%sptr + 2048], [%src0 + 128], 16, %sz;
    add.u32 %sptr, %sv_base, %r30; add.u32 %sptr, %sptr, %r13;
    cp.async.cg.shared.global [%sptr +    0], [%src1 +   0], 16, %sz;
    cp.async.cg.shared.global [%sptr + 2048], [%src1 + 128], 16, %sz;
    add.u32 %r3, %nxt_base, %r0; add.u32 %r3, %r3, 8;
    setp.lt.u32 %p5, %r3, %t1; selp.u32 %sz, 16, 0, %p5; min.u32 %r3, %r3, %pos;
    cvt.u64.u32 %off, %r3; mul.lo.u64 %off, %off, %kv_row_b;
    add.u64 %src0, %kbase, %off; add.u64 %src1, %vbase, %off;
    add.u32 %sptr, %sk_base, %r30; add.u32 %sptr, %sptr, %r14;
    cp.async.cg.shared.global [%sptr +    0], [%src0 +   0], 16, %sz;
    cp.async.cg.shared.global [%sptr + 2048], [%src0 + 128], 16, %sz;
    add.u32 %sptr, %sv_base, %r30; add.u32 %sptr, %sptr, %r14;
    cp.async.cg.shared.global [%sptr +    0], [%src1 +   0], 16, %sz;
    cp.async.cg.shared.global [%sptr + 2048], [%src1 + 128], 16, %sz;
    add.u32 %r3, %nxt_base, %r0; add.u32 %r3, %r3, 12;
    setp.lt.u32 %p5, %r3, %t1; selp.u32 %sz, 16, 0, %p5; min.u32 %r3, %r3, %pos;
    cvt.u64.u32 %off, %r3; mul.lo.u64 %off, %off, %kv_row_b;
    add.u64 %src0, %kbase, %off; add.u64 %src1, %vbase, %off;
    add.u32 %sptr, %sk_base, %r30; add.u32 %sptr, %sptr, %r15;
    cp.async.cg.shared.global [%sptr +    0], [%src0 +   0], 16, %sz;
    cp.async.cg.shared.global [%sptr + 2048], [%src0 + 128], 16, %sz;
    add.u32 %sptr, %sv_base, %r30; add.u32 %sptr, %sptr, %r15;
    cp.async.cg.shared.global [%sptr +    0], [%src1 +   0], 16, %sz;
    cp.async.cg.shared.global [%sptr + 2048], [%src1 + 128], 16, %sz;
    add.u32 %r3, %nxt_base, %r16; setp.lt.u32 %p5, %r3, %t1; sub.u32 %r4, %pos, %r3;
    setp.lt.u32 %p6, %r4, %rel_ext; and.pred %p5, %p5, %p6;
    selp.u32 %sz, 16, 0, %p5; selp.u32 %r4, %r4, 0, %p5;
    shl.b32 %r4, %r4, 5; add.u32 %r4, %r4, %r17; cvt.u64.u32 %off, %r4; add.u64 %src0, %prpt, %off;
    add.u32 %sptr, %srp_base, %r31; add.u32 %sptr, %sptr, %r18;
    cp.async.cg.shared.global [%sptr], [%src0], 16, %sz;
    cp.async.commit_group;
    cp.async.wait_group 1; bra L_DTC_COMP;
L_DTC_W0:
    cp.async.wait_group 0;
L_DTC_COMP:
    bar.warp.sync 0xffffffff;
    shl.b32 %s_cur, %stg, 12; shl.b32 %r29, %stg, 9;
    mov.f32 %s0_0, 0.0; mov.f32 %s0_1, 0.0; mov.f32 %s0_2, 0.0; mov.f32 %s0_3, 0.0;
    mov.f32 %s1_0, 0.0; mov.f32 %s1_1, 0.0; mov.f32 %s1_2, 0.0; mov.f32 %s1_3, 0.0;
    // Relative bias R[16,16] @ RP[16,16]^T (skip when dist_min >= rel_extent)
    add.u32 %r3, %kv_base, 15; min.u32 %r3, %r3, %pos; sub.u32 %r3, %pos, %r3;
    setp.lt.u32 %p8, %r3, %rel_ext; @!%p8 bra L_DTC_QK;
    add.u32 %sptr, %srp_base, %r29; add.u32 %sptr, %sptr, %r19;
    ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%b0, %b1, %b2, %b3}, [%sptr];
    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%s0_0,%s0_1,%s0_2,%s0_3}, {%ra0,%ra1,%ra2,%ra3}, {%b0,%b1}, {%s0_0,%s0_1,%s0_2,%s0_3};
    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%s1_0,%s1_1,%s1_2,%s1_3}, {%ra0,%ra1,%ra2,%ra3}, {%b2,%b3}, {%s1_0,%s1_1,%s1_2,%s1_3};
L_DTC_QK:
    add.u32 %r3, %r22, 0; xor.b32 %r3, %r3, %r27; shl.b32 %r3, %r3, 4; add.u32 %sptr, %sq_base, %r25; add.u32 %sptr, %sptr, %r3;
    ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%a0,%a1,%a2,%a3}, [%sptr + 0];
    add.u32 %r4, %r24, 0; xor.b32 %r4, %r4, %r28; shl.b32 %r4, %r4, 4; add.u32 %sptr, %sk_base, %s_cur; add.u32 %sptr, %sptr, %r26; add.u32 %sptr, %sptr, %r4;
    ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%b0,%b1,%b2,%b3}, [%sptr + 0];
    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%s0_0,%s0_1,%s0_2,%s0_3}, {%a0,%a1,%a2,%a3}, {%b0,%b1}, {%s0_0,%s0_1,%s0_2,%s0_3};
    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%s1_0,%s1_1,%s1_2,%s1_3}, {%a0,%a1,%a2,%a3}, {%b2,%b3}, {%s1_0,%s1_1,%s1_2,%s1_3};
    add.u32 %r3, %r22, 2; xor.b32 %r3, %r3, %r27; shl.b32 %r3, %r3, 4; add.u32 %sptr, %sq_base, %r25; add.u32 %sptr, %sptr, %r3;
    ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%a0,%a1,%a2,%a3}, [%sptr + 0];
    add.u32 %r4, %r24, 2; xor.b32 %r4, %r4, %r28; shl.b32 %r4, %r4, 4; add.u32 %sptr, %sk_base, %s_cur; add.u32 %sptr, %sptr, %r26; add.u32 %sptr, %sptr, %r4;
    ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%b0,%b1,%b2,%b3}, [%sptr + 0];
    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%s0_0,%s0_1,%s0_2,%s0_3}, {%a0,%a1,%a2,%a3}, {%b0,%b1}, {%s0_0,%s0_1,%s0_2,%s0_3};
    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%s1_0,%s1_1,%s1_2,%s1_3}, {%a0,%a1,%a2,%a3}, {%b2,%b3}, {%s1_0,%s1_1,%s1_2,%s1_3};
    add.u32 %r3, %r22, 4; xor.b32 %r3, %r3, %r27; shl.b32 %r3, %r3, 4; add.u32 %sptr, %sq_base, %r25; add.u32 %sptr, %sptr, %r3;
    ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%a0,%a1,%a2,%a3}, [%sptr + 0];
    add.u32 %r4, %r24, 4; xor.b32 %r4, %r4, %r28; shl.b32 %r4, %r4, 4; add.u32 %sptr, %sk_base, %s_cur; add.u32 %sptr, %sptr, %r26; add.u32 %sptr, %sptr, %r4;
    ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%b0,%b1,%b2,%b3}, [%sptr + 0];
    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%s0_0,%s0_1,%s0_2,%s0_3}, {%a0,%a1,%a2,%a3}, {%b0,%b1}, {%s0_0,%s0_1,%s0_2,%s0_3};
    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%s1_0,%s1_1,%s1_2,%s1_3}, {%a0,%a1,%a2,%a3}, {%b2,%b3}, {%s1_0,%s1_1,%s1_2,%s1_3};
    add.u32 %r3, %r22, 6; xor.b32 %r3, %r3, %r27; shl.b32 %r3, %r3, 4; add.u32 %sptr, %sq_base, %r25; add.u32 %sptr, %sptr, %r3;
    ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%a0,%a1,%a2,%a3}, [%sptr + 0];
    add.u32 %r4, %r24, 6; xor.b32 %r4, %r4, %r28; shl.b32 %r4, %r4, 4; add.u32 %sptr, %sk_base, %s_cur; add.u32 %sptr, %sptr, %r26; add.u32 %sptr, %sptr, %r4;
    ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%b0,%b1,%b2,%b3}, [%sptr + 0];
    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%s0_0,%s0_1,%s0_2,%s0_3}, {%a0,%a1,%a2,%a3}, {%b0,%b1}, {%s0_0,%s0_1,%s0_2,%s0_3};
    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%s1_0,%s1_1,%s1_2,%s1_3}, {%a0,%a1,%a2,%a3}, {%b2,%b3}, {%s1_0,%s1_1,%s1_2,%s1_3};
    add.u32 %r3, %r22, 0; xor.b32 %r3, %r3, %r27; shl.b32 %r3, %r3, 4; add.u32 %sptr, %sq_base, %r25; add.u32 %sptr, %sptr, %r3;
    ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%a0,%a1,%a2,%a3}, [%sptr + 2048];
    add.u32 %r4, %r24, 0; xor.b32 %r4, %r4, %r28; shl.b32 %r4, %r4, 4; add.u32 %sptr, %sk_base, %s_cur; add.u32 %sptr, %sptr, %r26; add.u32 %sptr, %sptr, %r4;
    ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%b0,%b1,%b2,%b3}, [%sptr + 2048];
    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%s0_0,%s0_1,%s0_2,%s0_3}, {%a0,%a1,%a2,%a3}, {%b0,%b1}, {%s0_0,%s0_1,%s0_2,%s0_3};
    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%s1_0,%s1_1,%s1_2,%s1_3}, {%a0,%a1,%a2,%a3}, {%b2,%b3}, {%s1_0,%s1_1,%s1_2,%s1_3};
    add.u32 %r3, %r22, 2; xor.b32 %r3, %r3, %r27; shl.b32 %r3, %r3, 4; add.u32 %sptr, %sq_base, %r25; add.u32 %sptr, %sptr, %r3;
    ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%a0,%a1,%a2,%a3}, [%sptr + 2048];
    add.u32 %r4, %r24, 2; xor.b32 %r4, %r4, %r28; shl.b32 %r4, %r4, 4; add.u32 %sptr, %sk_base, %s_cur; add.u32 %sptr, %sptr, %r26; add.u32 %sptr, %sptr, %r4;
    ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%b0,%b1,%b2,%b3}, [%sptr + 2048];
    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%s0_0,%s0_1,%s0_2,%s0_3}, {%a0,%a1,%a2,%a3}, {%b0,%b1}, {%s0_0,%s0_1,%s0_2,%s0_3};
    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%s1_0,%s1_1,%s1_2,%s1_3}, {%a0,%a1,%a2,%a3}, {%b2,%b3}, {%s1_0,%s1_1,%s1_2,%s1_3};
    add.u32 %r3, %r22, 4; xor.b32 %r3, %r3, %r27; shl.b32 %r3, %r3, 4; add.u32 %sptr, %sq_base, %r25; add.u32 %sptr, %sptr, %r3;
    ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%a0,%a1,%a2,%a3}, [%sptr + 2048];
    add.u32 %r4, %r24, 4; xor.b32 %r4, %r4, %r28; shl.b32 %r4, %r4, 4; add.u32 %sptr, %sk_base, %s_cur; add.u32 %sptr, %sptr, %r26; add.u32 %sptr, %sptr, %r4;
    ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%b0,%b1,%b2,%b3}, [%sptr + 2048];
    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%s0_0,%s0_1,%s0_2,%s0_3}, {%a0,%a1,%a2,%a3}, {%b0,%b1}, {%s0_0,%s0_1,%s0_2,%s0_3};
    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%s1_0,%s1_1,%s1_2,%s1_3}, {%a0,%a1,%a2,%a3}, {%b2,%b3}, {%s1_0,%s1_1,%s1_2,%s1_3};
    add.u32 %r3, %r22, 6; xor.b32 %r3, %r3, %r27; shl.b32 %r3, %r3, 4; add.u32 %sptr, %sq_base, %r25; add.u32 %sptr, %sptr, %r3;
    ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%a0,%a1,%a2,%a3}, [%sptr + 2048];
    add.u32 %r4, %r24, 6; xor.b32 %r4, %r4, %r28; shl.b32 %r4, %r4, 4; add.u32 %sptr, %sk_base, %s_cur; add.u32 %sptr, %sptr, %r26; add.u32 %sptr, %sptr, %r4;
    ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%b0,%b1,%b2,%b3}, [%sptr + 2048];
    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%s0_0,%s0_1,%s0_2,%s0_3}, {%a0,%a1,%a2,%a3}, {%b0,%b1}, {%s0_0,%s0_1,%s0_2,%s0_3};
    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%s1_0,%s1_1,%s1_2,%s1_3}, {%a0,%a1,%a2,%a3}, {%b2,%b3}, {%s1_0,%s1_1,%s1_2,%s1_3};
    // Mask tail cols >= t1 -> -1e30
    shl.b32 %r3, %tid4, 1; add.u32 %r3, %kv_base, %r3; mov.f32 %f8, 0fF149F2CA;
    setp.ge.u32 %p8, %r3, %t1; selp.f32 %s0_0, %f8, %s0_0, %p8; selp.f32 %s0_2, %f8, %s0_2, %p8;
    add.u32 %r4, %r3, 1; setp.ge.u32 %p8, %r4, %t1; selp.f32 %s0_1, %f8, %s0_1, %p8; selp.f32 %s0_3, %f8, %s0_3, %p8;
    add.u32 %r4, %r3, 8; setp.ge.u32 %p8, %r4, %t1; selp.f32 %s1_0, %f8, %s1_0, %p8; selp.f32 %s1_2, %f8, %s1_2, %p8;
    add.u32 %r4, %r3, 9; setp.ge.u32 %p8, %r4, %t1; selp.f32 %s1_1, %f8, %s1_1, %p8; selp.f32 %s1_3, %f8, %s1_3, %p8;
    // Online softmax: row0 (gid) & row1 (gid+8)
    max.f32 %f0, %s0_0, %s0_1; max.f32 %f1, %s1_0, %s1_1; max.f32 %f0, %f0, %f1;
    shfl.sync.bfly.b32 %f1, %f0, 2, 0x1f, 0xffffffff; max.f32 %f0, %f0, %f1;
    shfl.sync.bfly.b32 %f1, %f0, 1, 0x1f, 0xffffffff; max.f32 %f0, %f0, %f1;
    setp.eq.f32 %p8, %l0, 0.0; max.f32 %mn0, %m0, %f0; selp.f32 %mn0, %f0, %mn0, %p8;
    sub.rn.f32 %df, %m0, %mn0; mul.rn.f32 %df, %df, 0f3FB8AA3B; ex2.approx.f32 %al0, %df; selp.f32 %al0, 0.0, %al0, %p8;
    mov.f32 %m0, %mn0;
    max.f32 %f0, %s0_2, %s0_3; max.f32 %f1, %s1_2, %s1_3; max.f32 %f0, %f0, %f1;
    shfl.sync.bfly.b32 %f1, %f0, 2, 0x1f, 0xffffffff; max.f32 %f0, %f0, %f1;
    shfl.sync.bfly.b32 %f1, %f0, 1, 0x1f, 0xffffffff; max.f32 %f0, %f0, %f1;
    setp.eq.f32 %p9, %l1, 0.0; max.f32 %mn1, %m1, %f0; selp.f32 %mn1, %f0, %mn1, %p9;
    sub.rn.f32 %df, %m1, %mn1; mul.rn.f32 %df, %df, 0f3FB8AA3B; ex2.approx.f32 %al1, %df; selp.f32 %al1, 0.0, %al1, %p9;
    mov.f32 %m1, %mn1;
    setp.le.f32 %p8, %s0_0, 0fEF9A209B; sub.rn.f32 %s0_0, %s0_0, %m0; mul.rn.f32 %s0_0, %s0_0, 0f3FB8AA3B; ex2.approx.f32 %s0_0, %s0_0; selp.f32 %s0_0, 0.0, %s0_0, %p8;
    setp.le.f32 %p8, %s0_1, 0fEF9A209B; sub.rn.f32 %s0_1, %s0_1, %m0; mul.rn.f32 %s0_1, %s0_1, 0f3FB8AA3B; ex2.approx.f32 %s0_1, %s0_1; selp.f32 %s0_1, 0.0, %s0_1, %p8;
    setp.le.f32 %p8, %s1_0, 0fEF9A209B; sub.rn.f32 %s1_0, %s1_0, %m0; mul.rn.f32 %s1_0, %s1_0, 0f3FB8AA3B; ex2.approx.f32 %s1_0, %s1_0; selp.f32 %s1_0, 0.0, %s1_0, %p8;
    setp.le.f32 %p8, %s1_1, 0fEF9A209B; sub.rn.f32 %s1_1, %s1_1, %m0; mul.rn.f32 %s1_1, %s1_1, 0f3FB8AA3B; ex2.approx.f32 %s1_1, %s1_1; selp.f32 %s1_1, 0.0, %s1_1, %p8;
    setp.le.f32 %p8, %s0_2, 0fEF9A209B; sub.rn.f32 %s0_2, %s0_2, %m1; mul.rn.f32 %s0_2, %s0_2, 0f3FB8AA3B; ex2.approx.f32 %s0_2, %s0_2; selp.f32 %s0_2, 0.0, %s0_2, %p8;
    setp.le.f32 %p8, %s0_3, 0fEF9A209B; sub.rn.f32 %s0_3, %s0_3, %m1; mul.rn.f32 %s0_3, %s0_3, 0f3FB8AA3B; ex2.approx.f32 %s0_3, %s0_3; selp.f32 %s0_3, 0.0, %s0_3, %p8;
    setp.le.f32 %p8, %s1_2, 0fEF9A209B; sub.rn.f32 %s1_2, %s1_2, %m1; mul.rn.f32 %s1_2, %s1_2, 0f3FB8AA3B; ex2.approx.f32 %s1_2, %s1_2; selp.f32 %s1_2, 0.0, %s1_2, %p8;
    setp.le.f32 %p8, %s1_3, 0fEF9A209B; sub.rn.f32 %s1_3, %s1_3, %m1; mul.rn.f32 %s1_3, %s1_3, 0f3FB8AA3B; ex2.approx.f32 %s1_3, %s1_3; selp.f32 %s1_3, 0.0, %s1_3, %p8;
    add.rn.f32 %f0, %s0_0, %s0_1; add.rn.f32 %f1, %s1_0, %s1_1; add.rn.f32 %f0, %f0, %f1;
    shfl.sync.bfly.b32 %f1, %f0, 2, 0x1f, 0xffffffff; add.rn.f32 %f0, %f0, %f1;
    shfl.sync.bfly.b32 %f1, %f0, 1, 0x1f, 0xffffffff; add.rn.f32 %f0, %f0, %f1;
    fma.rn.f32 %l0, %l0, %al0, %f0;
    add.rn.f32 %f0, %s0_2, %s0_3; add.rn.f32 %f1, %s1_2, %s1_3; add.rn.f32 %f0, %f0, %f1;
    shfl.sync.bfly.b32 %f1, %f0, 2, 0x1f, 0xffffffff; add.rn.f32 %f0, %f0, %f1;
    shfl.sync.bfly.b32 %f1, %f0, 1, 0x1f, 0xffffffff; add.rn.f32 %f0, %f0, %f1;
    fma.rn.f32 %l1, %l1, %al1, %f0;
    cvt.rn.bf16x2.f32 %pa0, %s0_1, %s0_0; cvt.rn.bf16x2.f32 %pa1, %s0_3, %s0_2;
    cvt.rn.bf16x2.f32 %pa2, %s1_1, %s1_0; cvt.rn.bf16x2.f32 %pa3, %s1_3, %s1_2;
    mul.rn.f32 %o0, %o0, %al0; mul.rn.f32 %o1, %o1, %al0; mul.rn.f32 %o2, %o2, %al1; mul.rn.f32 %o3, %o3, %al1;
    mul.rn.f32 %o4, %o4, %al0; mul.rn.f32 %o5, %o5, %al0; mul.rn.f32 %o6, %o6, %al1; mul.rn.f32 %o7, %o7, %al1;
    mul.rn.f32 %o8, %o8, %al0; mul.rn.f32 %o9, %o9, %al0; mul.rn.f32 %o10, %o10, %al1; mul.rn.f32 %o11, %o11, %al1;
    mul.rn.f32 %o12, %o12, %al0; mul.rn.f32 %o13, %o13, %al0; mul.rn.f32 %o14, %o14, %al1; mul.rn.f32 %o15, %o15, %al1;
    mul.rn.f32 %o16, %o16, %al0; mul.rn.f32 %o17, %o17, %al0; mul.rn.f32 %o18, %o18, %al1; mul.rn.f32 %o19, %o19, %al1;
    mul.rn.f32 %o20, %o20, %al0; mul.rn.f32 %o21, %o21, %al0; mul.rn.f32 %o22, %o22, %al1; mul.rn.f32 %o23, %o23, %al1;
    mul.rn.f32 %o24, %o24, %al0; mul.rn.f32 %o25, %o25, %al0; mul.rn.f32 %o26, %o26, %al1; mul.rn.f32 %o27, %o27, %al1;
    mul.rn.f32 %o28, %o28, %al0; mul.rn.f32 %o29, %o29, %al0; mul.rn.f32 %o30, %o30, %al1; mul.rn.f32 %o31, %o31, %al1;
    mul.rn.f32 %o32, %o32, %al0; mul.rn.f32 %o33, %o33, %al0; mul.rn.f32 %o34, %o34, %al1; mul.rn.f32 %o35, %o35, %al1;
    mul.rn.f32 %o36, %o36, %al0; mul.rn.f32 %o37, %o37, %al0; mul.rn.f32 %o38, %o38, %al1; mul.rn.f32 %o39, %o39, %al1;
    mul.rn.f32 %o40, %o40, %al0; mul.rn.f32 %o41, %o41, %al0; mul.rn.f32 %o42, %o42, %al1; mul.rn.f32 %o43, %o43, %al1;
    mul.rn.f32 %o44, %o44, %al0; mul.rn.f32 %o45, %o45, %al0; mul.rn.f32 %o46, %o46, %al1; mul.rn.f32 %o47, %o47, %al1;
    mul.rn.f32 %o48, %o48, %al0; mul.rn.f32 %o49, %o49, %al0; mul.rn.f32 %o50, %o50, %al1; mul.rn.f32 %o51, %o51, %al1;
    mul.rn.f32 %o52, %o52, %al0; mul.rn.f32 %o53, %o53, %al0; mul.rn.f32 %o54, %o54, %al1; mul.rn.f32 %o55, %o55, %al1;
    mul.rn.f32 %o56, %o56, %al0; mul.rn.f32 %o57, %o57, %al0; mul.rn.f32 %o58, %o58, %al1; mul.rn.f32 %o59, %o59, %al1;
    mul.rn.f32 %o60, %o60, %al0; mul.rn.f32 %o61, %o61, %al0; mul.rn.f32 %o62, %o62, %al1; mul.rn.f32 %o63, %o63, %al1;
    add.u32 %r3, %r22, 0; xor.b32 %r3, %r3, %r27; shl.b32 %r3, %r3, 4; add.u32 %sptr, %sv_base, %s_cur; add.u32 %sptr, %sptr, %r25; add.u32 %sptr, %sptr, %r3;
    ldmatrix.sync.aligned.x4.trans.m8n8.shared.b16 {%b0,%b1,%b2,%b3}, [%sptr + 0];
    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%o0,%o1,%o2,%o3}, {%pa0,%pa1,%pa2,%pa3}, {%b0,%b1}, {%o0,%o1,%o2,%o3};
    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%o4,%o5,%o6,%o7}, {%pa0,%pa1,%pa2,%pa3}, {%b2,%b3}, {%o4,%o5,%o6,%o7};
    add.u32 %r3, %r22, 2; xor.b32 %r3, %r3, %r27; shl.b32 %r3, %r3, 4; add.u32 %sptr, %sv_base, %s_cur; add.u32 %sptr, %sptr, %r25; add.u32 %sptr, %sptr, %r3;
    ldmatrix.sync.aligned.x4.trans.m8n8.shared.b16 {%b0,%b1,%b2,%b3}, [%sptr + 0];
    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%o8,%o9,%o10,%o11}, {%pa0,%pa1,%pa2,%pa3}, {%b0,%b1}, {%o8,%o9,%o10,%o11};
    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%o12,%o13,%o14,%o15}, {%pa0,%pa1,%pa2,%pa3}, {%b2,%b3}, {%o12,%o13,%o14,%o15};
    add.u32 %r3, %r22, 4; xor.b32 %r3, %r3, %r27; shl.b32 %r3, %r3, 4; add.u32 %sptr, %sv_base, %s_cur; add.u32 %sptr, %sptr, %r25; add.u32 %sptr, %sptr, %r3;
    ldmatrix.sync.aligned.x4.trans.m8n8.shared.b16 {%b0,%b1,%b2,%b3}, [%sptr + 0];
    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%o16,%o17,%o18,%o19}, {%pa0,%pa1,%pa2,%pa3}, {%b0,%b1}, {%o16,%o17,%o18,%o19};
    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%o20,%o21,%o22,%o23}, {%pa0,%pa1,%pa2,%pa3}, {%b2,%b3}, {%o20,%o21,%o22,%o23};
    add.u32 %r3, %r22, 6; xor.b32 %r3, %r3, %r27; shl.b32 %r3, %r3, 4; add.u32 %sptr, %sv_base, %s_cur; add.u32 %sptr, %sptr, %r25; add.u32 %sptr, %sptr, %r3;
    ldmatrix.sync.aligned.x4.trans.m8n8.shared.b16 {%b0,%b1,%b2,%b3}, [%sptr + 0];
    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%o24,%o25,%o26,%o27}, {%pa0,%pa1,%pa2,%pa3}, {%b0,%b1}, {%o24,%o25,%o26,%o27};
    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%o28,%o29,%o30,%o31}, {%pa0,%pa1,%pa2,%pa3}, {%b2,%b3}, {%o28,%o29,%o30,%o31};
    add.u32 %r3, %r22, 0; xor.b32 %r3, %r3, %r27; shl.b32 %r3, %r3, 4; add.u32 %sptr, %sv_base, %s_cur; add.u32 %sptr, %sptr, %r25; add.u32 %sptr, %sptr, %r3;
    ldmatrix.sync.aligned.x4.trans.m8n8.shared.b16 {%b0,%b1,%b2,%b3}, [%sptr + 2048];
    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%o32,%o33,%o34,%o35}, {%pa0,%pa1,%pa2,%pa3}, {%b0,%b1}, {%o32,%o33,%o34,%o35};
    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%o36,%o37,%o38,%o39}, {%pa0,%pa1,%pa2,%pa3}, {%b2,%b3}, {%o36,%o37,%o38,%o39};
    add.u32 %r3, %r22, 2; xor.b32 %r3, %r3, %r27; shl.b32 %r3, %r3, 4; add.u32 %sptr, %sv_base, %s_cur; add.u32 %sptr, %sptr, %r25; add.u32 %sptr, %sptr, %r3;
    ldmatrix.sync.aligned.x4.trans.m8n8.shared.b16 {%b0,%b1,%b2,%b3}, [%sptr + 2048];
    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%o40,%o41,%o42,%o43}, {%pa0,%pa1,%pa2,%pa3}, {%b0,%b1}, {%o40,%o41,%o42,%o43};
    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%o44,%o45,%o46,%o47}, {%pa0,%pa1,%pa2,%pa3}, {%b2,%b3}, {%o44,%o45,%o46,%o47};
    add.u32 %r3, %r22, 4; xor.b32 %r3, %r3, %r27; shl.b32 %r3, %r3, 4; add.u32 %sptr, %sv_base, %s_cur; add.u32 %sptr, %sptr, %r25; add.u32 %sptr, %sptr, %r3;
    ldmatrix.sync.aligned.x4.trans.m8n8.shared.b16 {%b0,%b1,%b2,%b3}, [%sptr + 2048];
    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%o48,%o49,%o50,%o51}, {%pa0,%pa1,%pa2,%pa3}, {%b0,%b1}, {%o48,%o49,%o50,%o51};
    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%o52,%o53,%o54,%o55}, {%pa0,%pa1,%pa2,%pa3}, {%b2,%b3}, {%o52,%o53,%o54,%o55};
    add.u32 %r3, %r22, 6; xor.b32 %r3, %r3, %r27; shl.b32 %r3, %r3, 4; add.u32 %sptr, %sv_base, %s_cur; add.u32 %sptr, %sptr, %r25; add.u32 %sptr, %sptr, %r3;
    ldmatrix.sync.aligned.x4.trans.m8n8.shared.b16 {%b0,%b1,%b2,%b3}, [%sptr + 2048];
    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%o56,%o57,%o58,%o59}, {%pa0,%pa1,%pa2,%pa3}, {%b0,%b1}, {%o56,%o57,%o58,%o59};
    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%o60,%o61,%o62,%o63}, {%pa0,%pa1,%pa2,%pa3}, {%b2,%b3}, {%o60,%o61,%o62,%o63};
    mov.u32 %kv_base, %nxt_base; xor.b32 %stg, %stg, 1;
    @%p7 bra L_DTC_LOOP;

L_DTC_EPI:
    bar.warp.sync 0xffffffff;
    // Reuse s_k[8192] as s_out[16 x 128 F32] and s_rp[128] for (m, l)
    setp.eq.u32 %p8, %tid4, 0;
    @!%p8 bra L_DTC_ST_O;
    shl.b32 %r3, %gid, 3; add.u32 %sptr, %srp_base, %r3;
    st.shared.v2.f32 [%sptr +  0], {%m0, %l0};
    st.shared.v2.f32 [%sptr + 64], {%m1, %l1};
L_DTC_ST_O:
    shl.b32 %r3, %gid, 9; shl.b32 %r4, %tid4, 3; add.u32 %r3, %r3, %r4; add.u32 %sptr, %sk_base, %r3;
    st.shared.v2.f32 [%sptr +   0], {%o0, %o1}; st.shared.v2.f32 [%sptr + 4096], {%o2, %o3};
    st.shared.v2.f32 [%sptr +  32], {%o4, %o5}; st.shared.v2.f32 [%sptr + 4128], {%o6, %o7};
    st.shared.v2.f32 [%sptr +  64], {%o8, %o9}; st.shared.v2.f32 [%sptr + 4160], {%o10, %o11};
    st.shared.v2.f32 [%sptr +  96], {%o12, %o13}; st.shared.v2.f32 [%sptr + 4192], {%o14, %o15};
    st.shared.v2.f32 [%sptr + 128], {%o16, %o17}; st.shared.v2.f32 [%sptr + 4224], {%o18, %o19};
    st.shared.v2.f32 [%sptr + 160], {%o20, %o21}; st.shared.v2.f32 [%sptr + 4256], {%o22, %o23};
    st.shared.v2.f32 [%sptr + 192], {%o24, %o25}; st.shared.v2.f32 [%sptr + 4288], {%o26, %o27};
    st.shared.v2.f32 [%sptr + 224], {%o28, %o29}; st.shared.v2.f32 [%sptr + 4320], {%o30, %o31};
    st.shared.v2.f32 [%sptr + 256], {%o32, %o33}; st.shared.v2.f32 [%sptr + 4352], {%o34, %o35};
    st.shared.v2.f32 [%sptr + 288], {%o36, %o37}; st.shared.v2.f32 [%sptr + 4384], {%o38, %o39};
    st.shared.v2.f32 [%sptr + 320], {%o40, %o41}; st.shared.v2.f32 [%sptr + 4416], {%o42, %o43};
    st.shared.v2.f32 [%sptr + 352], {%o44, %o45}; st.shared.v2.f32 [%sptr + 4448], {%o46, %o47};
    st.shared.v2.f32 [%sptr + 384], {%o48, %o49}; st.shared.v2.f32 [%sptr + 4480], {%o50, %o51};
    st.shared.v2.f32 [%sptr + 416], {%o52, %o53}; st.shared.v2.f32 [%sptr + 4512], {%o54, %o55};
    st.shared.v2.f32 [%sptr + 448], {%o56, %o57}; st.shared.v2.f32 [%sptr + 4544], {%o58, %o59};
    st.shared.v2.f32 [%sptr + 480], {%o60, %o61}; st.shared.v2.f32 [%sptr + 4576], {%o62, %o63};
    bar.warp.sync 0xffffffff;
    // Coalesced store of gqa heads to p_part (stride 528 B)
    mov.u32 %r2, 0;
    shl.b32 %r5, %lane, 4; // lane * 16 B
    setp.eq.u32 %p9, %lane, 0;
L_DTC_OUT_G:
    setp.ge.u32 %p8, %r2, %gqa; @%p8 bra L_DTC_EXIT;
    add.u32 %r6, %r20, %r2; // hq
    mul.lo.u32 %r7, %m, %nq; add.u32 %r7, %r7, %r6; mul.lo.u32 %r7, %r7, %sk; add.u32 %r7, %r7, %sk_id;
    mul.wide.u32 %off, %r7, 528; add.u64 %addr, %ppart, %off;
    @!%p9 bra L_DTC_OUT_V;
    shl.b32 %r8, %r2, 3; add.u32 %sptr, %srp_base, %r8; ld.shared.v2.f32 {%f0, %f1}, [%sptr];
    st.global.v2.f32 [%addr], {%f0, %f1};
L_DTC_OUT_V:
    shl.b32 %r8, %r2, 9; add.u32 %r8, %r8, %r5; add.u32 %sptr, %sk_base, %r8;
    ld.shared.v4.f32 {%f0, %f1, %f2, %f3}, [%sptr];
    add.u32 %r9, %r5, 16; cvt.u64.u32 %off, %r9; add.u64 %addr, %addr, %off;
    st.global.v4.f32 [%addr], {%f0, %f1, %f2, %f3};
    add.u32 %r2, %r2, 1; bra L_DTC_OUT_G;
L_DTC_EXIT:
    ret;
}

// 2. q_blocks_i2_gqa_rel_sink_dec_merge_sk: deterministic Split-KV merge + sigmoid gate (arbitrary p_sk)
.visible .entry q_blocks_i2_gqa_rel_sink_dec_merge_sk(
    .param .u64 p_part, .param .u64 p_gate, .param .u64 p_out, .param .u32 p_nq, .param .u32 p_sk
)
.maxntid 32, 1, 1
{
    .reg .pred %p<4>;
    .reg .u32 %lane, %hq, %m, %nq, %sk, %s, %r0, %r1;
    .reg .u64 %ppart, %pg, %pout, %base, %addr, %off;
    .reg .f32 %ms, %ls, %mmax, %ltot, %w, %diff;
    .reg .f32 %a0, %a1, %a2, %a3, %t0, %t1, %t2, %t3, %g0, %g1, %g2, %g3, %o;
    ld.param.u64 %ppart, [p_part]; ld.param.u64 %pg, [p_gate]; ld.param.u64 %pout, [p_out];
    ld.param.u32 %nq, [p_nq]; ld.param.u32 %sk, [p_sk];
    mov.u32 %lane, %tid.x; mov.u32 %hq, %ctaid.x; mov.u32 %m, %ctaid.y;
    mul.lo.u32 %r0, %m, %nq; add.u32 %r0, %r0, %hq; mul.lo.u32 %r0, %r0, %sk;
    mul.wide.u32 %off, %r0, 528; add.u64 %base, %ppart, %off;
    ld.global.v2.f32 {%mmax, %ls}, [%base]; mov.u32 %s, 1;
L_MGS_MAX:
    setp.ge.u32 %p0, %s, %sk; @%p0 bra L_MGS_SUM_INIT;
    mul.wide.u32 %off, %s, 528; add.u64 %addr, %base, %off;
    ld.global.v2.f32 {%ms, %ls}, [%addr];
    setp.gt.f32 %p1, %ls, 0.0; @%p1 max.f32 %mmax, %mmax, %ms;
    add.u32 %s, %s, 1; bra L_MGS_MAX;
L_MGS_SUM_INIT:
    mov.f32 %ltot, 0.0; mov.f32 %a0, 0.0; mov.f32 %a1, 0.0; mov.f32 %a2, 0.0; mov.f32 %a3, 0.0;
    shl.b32 %r1, %lane, 4; add.u32 %r1, %r1, 16; cvt.u64.u32 %off, %r1; mov.u32 %s, 0;
L_MGS_SUM:
    setp.ge.u32 %p0, %s, %sk; @%p0 bra L_MGS_OUT;
    mul.wide.u32 %addr, %s, 528; add.u64 %addr, %base, %addr;
    ld.global.v2.f32 {%ms, %ls}, [%addr];
    setp.gt.f32 %p1, %ls, 0.0; @!%p1 bra L_MGS_NXT;
    sub.rn.f32 %diff, %ms, %mmax; mul.rn.f32 %diff, %diff, 0f3FB8AA3B; ex2.approx.f32 %w, %diff;
    fma.rn.f32 %ltot, %ls, %w, %ltot;
    add.u64 %addr, %addr, %off; ld.global.v4.f32 {%t0, %t1, %t2, %t3}, [%addr];
    fma.rn.f32 %a0, %t0, %w, %a0; fma.rn.f32 %a1, %t1, %w, %a1;
    fma.rn.f32 %a2, %t2, %w, %a2; fma.rn.f32 %a3, %t3, %w, %a3;
L_MGS_NXT:
    add.u32 %s, %s, 1; bra L_MGS_SUM;
L_MGS_OUT:
    div.rn.f32 %a0, %a0, %ltot; div.rn.f32 %a1, %a1, %ltot;
    div.rn.f32 %a2, %a2, %ltot; div.rn.f32 %a3, %a3, %ltot;
    mul.lo.u32 %r0, %m, %nq; add.u32 %r0, %r0, %hq; shl.b32 %r0, %r0, 7; shl.b32 %r1, %lane, 2; add.u32 %r0, %r0, %r1;
    mul.wide.u32 %off, %r0, 4; add.u64 %addr, %pg, %off; ld.global.nc.v4.f32 {%g0, %g1, %g2, %g3}, [%addr];
    mul.rn.f32 %o, %g0, 0fBFB8AA3B; ex2.approx.f32 %o, %o; add.rn.f32 %o, %o, 1.0; rcp.approx.f32 %o, %o; mul.rn.f32 %a0, %a0, %o;
    mul.rn.f32 %o, %g1, 0fBFB8AA3B; ex2.approx.f32 %o, %o; add.rn.f32 %o, %o, 1.0; rcp.approx.f32 %o, %o; mul.rn.f32 %a1, %a1, %o;
    mul.rn.f32 %o, %g2, 0fBFB8AA3B; ex2.approx.f32 %o, %o; add.rn.f32 %o, %o, 1.0; rcp.approx.f32 %o, %o; mul.rn.f32 %a2, %a2, %o;
    mul.rn.f32 %o, %g3, 0fBFB8AA3B; ex2.approx.f32 %o, %o; add.rn.f32 %o, %o, 1.0; rcp.approx.f32 %o, %o; mul.rn.f32 %a3, %a3, %o;
    add.u64 %addr, %pout, %off; st.global.v4.f32 [%addr], {%a0, %a1, %a2, %a3};
    ret;
}

// 3. q_blocks_i2_gqa_rel_sink_prefill_wgmma_2wg
//    2-WG (256t) BQ=128 (64/WG), BKV=64, d=128, 2-stage cp.async.cg double-buffered K & V,
//    reverse ctaid.x causal scheduling, WGMMA m64n64k16 R@RP^T Toeplitz bias (warp-sync only),
//    interior-tile unmasked fast path, 4x WGMMA m64n128k16 Register-A P@V, packed Grid.z.
//    Dynamic SMEM = 180,224 B (176 KiB):
//      0..32768       : s_q  (WG0: 0..16384, WG1: 16384..32768; 2 chunks x 8192 B, 128B swizzled)
//      32768..65536   : s_k  (2 stages x 16384 B; 2 chunks x 8192 B, 128B swizzled)
//      65536..98304   : s_v  (2 stages x 16384 B; 2 chunks x 8192 B, 128B swizzled)
//      98304..114688  : s_rp (2 stages x 8192 B; [64 x 64 BF16] 128B swizzled)
//      114688..180224 : s_t  (WG0: 114688..147456, WG1: 147456..180224; [64 x 128 F32] XOR-swizzled)
.visible .entry q_blocks_i2_gqa_rel_sink_prefill_wgmma_2wg(
    .param .u64 p_q, .param .u64 p_r, .param .u64 p_gate, .param .u64 p_sinks,
    .param .u64 p_rel_proj_t, .param .u64 p_k_cache, .param .u64 p_v_cache,
    .param .u64 p_out, .param .u64 p_pos_ptr,
    .param .u32 p_M, .param .u32 p_nq, .param .u32 p_nkv, .param .u32 p_window, .param .u32 p_rel_extent,
    .param .u64 p_pack_meta, .param .u64 p_kv_stride
)
.maxntid 256, 1, 1
{
    .reg .pred %p<16>;
    .reg .u32 %r<58>;
    .reg .u32 %sdyn, %stg, %nstg, %kv_base, %nxt_base, %q_wg_pos, %q_wg_end, %dmin_wg, %dmin_nxt;
    .reg .u32 %rp_r, %rp_h, %rp_smem0, %rp_smem1, %s_twg, %sptr;
    .reg .u64 %rd<28>, %rd_qa0, %rd_kb0, %rd_vb0, %rd_rp0, %rd_ta, %rd_tb, %rd_ta2, %rd_tb2;
    .reg .u64 %rd_o0, %rd_o1, %rd_g0, %rd_g1;
    .reg .f32 %fo<64>, %fs<32>, %fx<12>, %fm0, %fm1, %fl0, %fl1, %fal0, %fal1, %frb0, %frb1;
    .reg .b32 %ra0, %ra1, %ra2, %ra3, %pa<16>, %hb<4>;

    ld.param.u64 %rd0, [p_q]; ld.param.u64 %rd1, [p_gate]; ld.param.u64 %rd2, [p_k_cache];
    ld.param.u64 %rd3, [p_v_cache]; ld.param.u64 %rd4, [p_out]; ld.param.u64 %rd5, [p_pos_ptr];
    ld.param.u32 %r11, [p_M]; ld.param.u32 %r12, [p_nq]; ld.param.u32 %r13, [p_nkv];
    ld.param.u32 %r46, [p_window]; ld.param.u32 %r47, [p_rel_extent];
    ld.param.u64 %rd20, [p_pack_meta]; ld.param.u64 %rd21, [p_kv_stride];

    mov.u32 %r48, %ctaid.z;
    setp.ne.u64 %p0, %rd20, 0;
    @%p0 bra L_I2W_PACK;
    ld.global.u32 %r10, [%rd5];
    mov.u32 %r49, 0;
    bra L_I2W_INIT;
L_I2W_PACK:
    shl.b32 %r50, %r48, 2; cvt.u64.u32 %rd9, %r50; add.u64 %rd9, %rd5, %rd9; ld.global.u32 %r10, [%rd9];
    shl.b32 %r50, %r48, 4; cvt.u64.u32 %rd9, %r50; add.u64 %rd9, %rd20, %rd9;
    ld.global.v4.u32 {%r49, %r11, %r51, %r52}, [%rd9];
    cvt.u64.u32 %rd10, %r52; mul.lo.u64 %rd10, %rd10, %rd21;
    add.u64 %rd2, %rd2, %rd10; add.u64 %rd3, %rd3, %rd10;
    shl.b32 %r53, %r12, 7; mul.wide.u32 %rd10, %r49, %r53; shl.b64 %rd10, %rd10, 2;
    add.u64 %rd0, %rd0, %rd10; add.u64 %rd1, %rd1, %rd10; add.u64 %rd4, %rd4, %rd10;
L_I2W_INIT:
    mov.u32 %r0, %tid.x; shr.u32 %r5, %r0, 7; and.b32 %r54, %r0, 127;
    shr.u32 %r1, %r54, 5; and.b32 %r2, %r54, 31; shr.u32 %r3, %r2, 2; and.b32 %r4, %r2, 3; shl.b32 %r14, %r4, 1;
    mov.u32 %r6, %ctaid.y; div.u32 %r15, %r12, %r13;
    mov.u32 %r30, 64; div.u32 %r31, %r30, %r15; mul.lo.u32 %r32, %r31, %r15;
    shl.b32 %r55, %r31, 1;
    // Reverse ctaid.x scheduling: longest causal CTAs launch first!
    mov.u32 %r7, %nctaid.x; sub.u32 %r7, %r7, 1; mov.u32 %r36, %ctaid.x; sub.u32 %r7, %r7, %r36;
    mul.lo.u32 %r7, %r7, %r55;
    setp.ge.u32 %p0, %r7, %r11; @%p0 bra L_I2W_RET;
    mul.lo.u32 %r8, %r5, %r31; add.u32 %r8, %r7, %r8;
    add.u32 %r16, %r7, %r55; min.u32 %r16, %r16, %r11; add.u32 %r16, %r10, %r16;
    sub.u32 %r33, %r16, 1;
    shl.b32 %r17, %r12, 7; shl.b32 %r18, %r13, 8; cvt.u64.u32 %rd6, %r18;
    mul.lo.u32 %r29, %r6, %r15;
    mov.u32 %sdyn, s_dyn;
    shl.b32 %r36, %r5, 14; add.u32 %r37, %sdyn, %r36;
    shl.b32 %r36, %r5, 15; add.u32 %s_twg, %sdyn, 114688; add.u32 %s_twg, %s_twg, %r36;
    and.b32 %r19, %r54, 7; shr.u32 %r20, %r54, 3;
    and.b32 %r21, %r20, 7; xor.b32 %r21, %r19, %r21;
    shl.b32 %r22, %r20, 7; shl.b32 %r21, %r21, 4; add.u32 %r22, %r22, %r21;
    shl.b32 %r23, %r19, 3;
    add.u32 %sptr, %r37, %r22; mov.u32 %r26, 0;
L_I2W_LDQ:
    shl.b32 %r27, %r26, 4; add.u32 %r27, %r27, %r20;
    div.u32 %r28, %r27, %r15; rem.u32 %r36, %r27, %r15;
    add.u32 %r28, %r8, %r28; add.u32 %r36, %r29, %r36;
    setp.lt.u32 %p2, %r27, %r32; setp.lt.u32 %p3, %r28, %r11; and.pred %p2, %p2, %p3;
    mul.lo.u32 %r38, %r28, %r17; shl.b32 %r39, %r36, 7; add.u32 %r38, %r38, %r39; add.u32 %r38, %r38, %r23;
    cvt.u64.u32 %rd9, %r38; shl.b64 %rd9, %rd9, 2; add.u64 %rd9, %rd0, %rd9;
    mov.b32 %hb0, 0; mov.b32 %hb1, 0; mov.b32 %hb2, 0; mov.b32 %hb3, 0;
    @!%p2 bra L_I2W_LDQ_ST0;
    ld.global.nc.v4.f32 {%fx0,%fx1,%fx2,%fx3}, [%rd9 +   0];
    ld.global.nc.v4.f32 {%fx4,%fx5,%fx6,%fx7}, [%rd9 +  16];
    mul.rn.f32 %fx0,%fx0,0f3DB504F3; mul.rn.f32 %fx1,%fx1,0f3DB504F3; mul.rn.f32 %fx2,%fx2,0f3DB504F3; mul.rn.f32 %fx3,%fx3,0f3DB504F3;
    mul.rn.f32 %fx4,%fx4,0f3DB504F3; mul.rn.f32 %fx5,%fx5,0f3DB504F3; mul.rn.f32 %fx6,%fx6,0f3DB504F3; mul.rn.f32 %fx7,%fx7,0f3DB504F3;
    cvt.rn.bf16x2.f32 %hb0,%fx1,%fx0; cvt.rn.bf16x2.f32 %hb1,%fx3,%fx2; cvt.rn.bf16x2.f32 %hb2,%fx5,%fx4; cvt.rn.bf16x2.f32 %hb3,%fx7,%fx6;
L_I2W_LDQ_ST0:
    st.shared.v4.b32 [%sptr +    0], {%hb0,%hb1,%hb2,%hb3};
    mov.b32 %hb0, 0; mov.b32 %hb1, 0; mov.b32 %hb2, 0; mov.b32 %hb3, 0;
    @!%p2 bra L_I2W_LDQ_ST1;
    ld.global.nc.v4.f32 {%fx0,%fx1,%fx2,%fx3}, [%rd9 + 256];
    ld.global.nc.v4.f32 {%fx4,%fx5,%fx6,%fx7}, [%rd9 + 272];
    mul.rn.f32 %fx0,%fx0,0f3DB504F3; mul.rn.f32 %fx1,%fx1,0f3DB504F3; mul.rn.f32 %fx2,%fx2,0f3DB504F3; mul.rn.f32 %fx3,%fx3,0f3DB504F3;
    mul.rn.f32 %fx4,%fx4,0f3DB504F3; mul.rn.f32 %fx5,%fx5,0f3DB504F3; mul.rn.f32 %fx6,%fx6,0f3DB504F3; mul.rn.f32 %fx7,%fx7,0f3DB504F3;
    cvt.rn.bf16x2.f32 %hb0,%fx1,%fx0; cvt.rn.bf16x2.f32 %hb1,%fx3,%fx2; cvt.rn.bf16x2.f32 %hb2,%fx5,%fx4; cvt.rn.bf16x2.f32 %hb3,%fx7,%fx6;
L_I2W_LDQ_ST1:
    st.shared.v4.b32 [%sptr + 8192], {%hb0,%hb1,%hb2,%hb3};
    add.u32 %sptr, %sptr, 2048; add.u32 %r26, %r26, 1; setp.lt.u32 %p3, %r26, 4; @%p3 bra L_I2W_LDQ;

    ld.param.u64 %rd22, [p_r]; ld.param.u64 %rd23, [p_sinks];
    setp.ne.u64 %p2, %rd20, 0; @!%p2 bra L_I2W_RS_OFF;
    shl.b32 %r38, %r12, 4; mul.wide.u32 %rd9, %r49, %r38; shl.b64 %rd9, %rd9, 2; add.u64 %rd22, %rd22, %rd9;
    mul.wide.u32 %rd9, %r49, %r12; shl.b64 %rd9, %rd9, 2; add.u64 %rd23, %rd23, %rd9;
L_I2W_RS_OFF:
    shl.b32 %r26, %r1, 4; add.u32 %r26, %r26, %r3; add.u32 %r27, %r26, 8;
    mov.b32 %ra0, 0; mov.b32 %ra1, 0; mov.b32 %ra2, 0; mov.b32 %ra3, 0;
    div.u32 %r28, %r26, %r15; rem.u32 %r36, %r26, %r15; add.u32 %r28, %r8, %r28; add.u32 %r36, %r29, %r36;
    setp.lt.u32 %p0, %r26, %r32; setp.lt.u32 %p2, %r28, %r11; and.pred %p0, %p0, %p2;
    add.u32 %r34, %r10, %r28;
    mov.f32 %fm0, 0.0; @!%p0 bra L_I2W_ROW1;
    mul.lo.u32 %r38, %r28, %r12; add.u32 %r38, %r38, %r36;
    mul.wide.u32 %rd9, %r38, 4; add.u64 %rd9, %rd23, %rd9; ld.global.nc.f32 %fm0, [%rd9];
    shl.b32 %r38, %r38, 4; add.u32 %r38, %r38, %r14; mul.wide.u32 %rd9, %r38, 4; add.u64 %rd9, %rd22, %rd9;
    ld.global.nc.v2.f32 {%fx0,%fx1}, [%rd9 +  0]; cvt.rn.bf16x2.f32 %ra0, %fx1, %fx0;
    ld.global.nc.v2.f32 {%fx2,%fx3}, [%rd9 + 32]; cvt.rn.bf16x2.f32 %ra2, %fx3, %fx2;
L_I2W_ROW1:
    mul.lo.u32 %r38, %r28, %r17; shl.b32 %r39, %r36, 7; add.u32 %r38, %r38, %r39; add.u32 %r38, %r38, %r14;
    cvt.u64.u32 %rd9, %r38; shl.b64 %rd9, %rd9, 2; add.u64 %rd_o0, %rd4, %rd9; add.u64 %rd_g0, %rd1, %rd9;
    div.u32 %r28, %r27, %r15; rem.u32 %r36, %r27, %r15; add.u32 %r28, %r8, %r28; add.u32 %r36, %r29, %r36;
    setp.lt.u32 %p1, %r27, %r32; setp.lt.u32 %p2, %r28, %r11; and.pred %p1, %p1, %p2;
    add.u32 %r35, %r10, %r28;
    mov.f32 %fm1, 0.0; @!%p1 bra L_I2W_DESC;
    mul.lo.u32 %r38, %r28, %r12; add.u32 %r38, %r38, %r36;
    mul.wide.u32 %rd9, %r38, 4; add.u64 %rd9, %rd23, %rd9; ld.global.nc.f32 %fm1, [%rd9];
    shl.b32 %r38, %r38, 4; add.u32 %r38, %r38, %r14; mul.wide.u32 %rd9, %r38, 4; add.u64 %rd9, %rd22, %rd9;
    ld.global.nc.v2.f32 {%fx0,%fx1}, [%rd9 +  0]; cvt.rn.bf16x2.f32 %ra1, %fx1, %fx0;
    ld.global.nc.v2.f32 {%fx2,%fx3}, [%rd9 + 32]; cvt.rn.bf16x2.f32 %ra3, %fx3, %fx2;
L_I2W_DESC:
    mul.lo.u32 %r38, %r28, %r17; shl.b32 %r39, %r36, 7; add.u32 %r38, %r38, %r39; add.u32 %r38, %r38, %r14;
    cvt.u64.u32 %rd9, %r38; shl.b64 %rd9, %rd9, 2; add.u64 %rd_o1, %rd4, %rd9; add.u64 %rd_g1, %rd1, %rd9;
    mov.f32 %fl0, 1.0; mov.f32 %fl1, 1.0;
    mov.f32 %fo0, 0.0; mov.f32 %fo1, 0.0; mov.f32 %fo2, 0.0; mov.f32 %fo3, 0.0; mov.f32 %fo4, 0.0; mov.f32 %fo5, 0.0; mov.f32 %fo6, 0.0; mov.f32 %fo7, 0.0;
    mov.f32 %fo8, 0.0; mov.f32 %fo9, 0.0; mov.f32 %fo10, 0.0; mov.f32 %fo11, 0.0; mov.f32 %fo12, 0.0; mov.f32 %fo13, 0.0; mov.f32 %fo14, 0.0; mov.f32 %fo15, 0.0;
    mov.f32 %fo16, 0.0; mov.f32 %fo17, 0.0; mov.f32 %fo18, 0.0; mov.f32 %fo19, 0.0; mov.f32 %fo20, 0.0; mov.f32 %fo21, 0.0; mov.f32 %fo22, 0.0; mov.f32 %fo23, 0.0;
    mov.f32 %fo24, 0.0; mov.f32 %fo25, 0.0; mov.f32 %fo26, 0.0; mov.f32 %fo27, 0.0; mov.f32 %fo28, 0.0; mov.f32 %fo29, 0.0; mov.f32 %fo30, 0.0; mov.f32 %fo31, 0.0;
    mov.f32 %fo32, 0.0; mov.f32 %fo33, 0.0; mov.f32 %fo34, 0.0; mov.f32 %fo35, 0.0; mov.f32 %fo36, 0.0; mov.f32 %fo37, 0.0; mov.f32 %fo38, 0.0; mov.f32 %fo39, 0.0;
    mov.f32 %fo40, 0.0; mov.f32 %fo41, 0.0; mov.f32 %fo42, 0.0; mov.f32 %fo43, 0.0; mov.f32 %fo44, 0.0; mov.f32 %fo45, 0.0; mov.f32 %fo46, 0.0; mov.f32 %fo47, 0.0;
    mov.f32 %fo48, 0.0; mov.f32 %fo49, 0.0; mov.f32 %fo50, 0.0; mov.f32 %fo51, 0.0; mov.f32 %fo52, 0.0; mov.f32 %fo53, 0.0; mov.f32 %fo54, 0.0; mov.f32 %fo55, 0.0;
    mov.f32 %fo56, 0.0; mov.f32 %fo57, 0.0; mov.f32 %fo58, 0.0; mov.f32 %fo59, 0.0; mov.f32 %fo60, 0.0; mov.f32 %fo61, 0.0; mov.f32 %fo62, 0.0; mov.f32 %fo63, 0.0;
    // WGMMA base descriptors (128B swizzle): Q_wg, K_base, V_base (LBO=512 for m64n128k16!), RP_base
    cvt.u64.u32 %rd9, %r37; and.b64 %rd_qa0, %rd9, 0x3FFFF; shr.b64 %rd_qa0, %rd_qa0, 4; or.b64 %rd_qa0, %rd_qa0, 0x4000004000010000;
    add.u32 %r38, %sdyn, 32768; cvt.u64.u32 %rd9, %r38; and.b64 %rd_kb0, %rd9, 0x3FFFF; shr.b64 %rd_kb0, %rd_kb0, 4; or.b64 %rd_kb0, %rd_kb0, 0x4000004000010000;
    add.u32 %r38, %sdyn, 65536; cvt.u64.u32 %rd9, %r38; and.b64 %rd_vb0, %rd9, 0x3FFFF; shr.b64 %rd_vb0, %rd_vb0, 4; or.b64 %rd_vb0, %rd_vb0, 0x4000004002000000;
    add.u32 %r38, %sdyn, 98304; cvt.u64.u32 %rd9, %r38; and.b64 %rd_rp0, %rd9, 0x3FFFF; shr.b64 %rd_rp0, %rd_rp0, 4; or.b64 %rd_rp0, %rd_rp0, 0x4000004000010000;

    and.b32 %r19, %r0, 7; shr.u32 %r20, %r0, 3;
    and.b32 %r21, %r20, 7; xor.b32 %r21, %r19, %r21;
    shl.b32 %r22, %r20, 7; shl.b32 %r21, %r21, 4; add.u32 %r22, %r22, %r21;
    shl.b32 %r24, %r19, 4;
    shl.b32 %r38, %r6, 8; add.u32 %r38, %r38, %r24; cvt.u64.u32 %rd13, %r38;
    add.u64 %rd14, %rd2, %rd13; add.u64 %rd15, %rd3, %rd13;
    ld.param.u64 %rd22, [p_rel_proj_t];
    shr.u32 %rp_r, %r54, 1; and.b32 %rp_h, %r54, 1;
    shl.b32 %r41, %r5, 2; add.u32 %r41, %r41, %rp_h;
    and.b32 %r42, %rp_r, 7; xor.b32 %r41, %r41, %r42;
    shl.b32 %rp_smem0, %rp_r, 7; shl.b32 %r41, %r41, 4; add.u32 %rp_smem0, %rp_smem0, %r41;
    shl.b32 %r41, %r5, 2; add.u32 %r41, %r41, 2; add.u32 %r41, %r41, %rp_h;
    xor.b32 %r41, %r41, %r42;
    shl.b32 %rp_smem1, %rp_r, 7; shl.b32 %r41, %r41, 4; add.u32 %rp_smem1, %rp_smem1, %r41;
    add.u32 %q_wg_pos, %r10, %r8;
    add.u32 %q_wg_end, %q_wg_pos, %r31; // exclusive max q_pos for this WG
    mov.u32 %r50, %r26; mov.u32 %r51, %r27;
    bar.sync 0; fence.proxy.async.shared::cta;

    add.u32 %r28, %r10, %r7; mov.u32 %kv_base, 0;
    setp.gt.u32 %p2, %r46, 0; @!%p2 bra L_I2W_PF0;
    add.u32 %r36, %r28, 1; setp.gt.u32 %p3, %r36, %r46; @%p3 sub.u32 %kv_base, %r36, %r46;
    and.b32 %kv_base, %kv_base, 0xFFFFFFC0;
L_I2W_PF0:
    setp.ge.u32 %p2, %kv_base, %r16; @%p2 bra L_I2W_EPI;
    mov.u32 %stg, 0;
    sub.u32 %r36, %r33, %kv_base;
    min.u32 %r37, %r20, %r36; add.u32 %r42, %r20, 32; min.u32 %r42, %r42, %r36;
    cvt.u64.u32 %rd9, %kv_base; mul.lo.u64 %rd9, %rd9, %rd6;
    add.u64 %rd24, %rd14, %rd9; add.u64 %rd25, %rd15, %rd9;
    cvt.u64.u32 %rd16, %r37; mul.lo.u64 %rd16, %rd16, %rd6;
    cvt.u64.u32 %rd17, %r42; mul.lo.u64 %rd17, %rd17, %rd6;
    shl.b32 %r36, %stg, 14; add.u32 %sptr, %sdyn, 32768; add.u32 %sptr, %sptr, %r36; add.u32 %sptr, %sptr, %r22;
    add.u64 %rd18, %rd24, %rd16; add.u64 %rd19, %rd24, %rd17;
    cp.async.cg.shared.global [%sptr +     0], [%rd18 +   0], 16;
    cp.async.cg.shared.global [%sptr +  8192], [%rd18 + 128], 16;
    cp.async.cg.shared.global [%sptr +  4096], [%rd19 +   0], 16;
    cp.async.cg.shared.global [%sptr + 12288], [%rd19 + 128], 16;
    add.u32 %sptr, %sptr, 32768;
    add.u64 %rd18, %rd25, %rd16; add.u64 %rd19, %rd25, %rd17;
    cp.async.cg.shared.global [%sptr +     0], [%rd18 +   0], 16;
    cp.async.cg.shared.global [%sptr +  8192], [%rd18 + 128], 16;
    cp.async.cg.shared.global [%sptr +  4096], [%rd19 +   0], 16;
    cp.async.cg.shared.global [%sptr + 12288], [%rd19 + 128], 16;
    add.u32 %r36, %kv_base, 63; mov.u32 %dmin_wg, 0; setp.gt.u32 %p8, %q_wg_pos, %r36; @%p8 sub.u32 %dmin_wg, %q_wg_pos, %r36;
    setp.lt.u32 %p9, %dmin_wg, %r47; @!%p9 bra L_I2W_PF_0_END;
    shl.b32 %r36, %stg, 13; add.u32 %sptr, %sdyn, 98304; add.u32 %sptr, %sptr, %r36;
    add.u32 %r37, %dmin_wg, %rp_r; setp.lt.u32 %p8, %r37, %r47;
    selp.u32 %r42, 16, 0, %p8; selp.u32 %r37, %r37, 0, %p8;
    shl.b32 %r37, %r37, 5; shl.b32 %r36, %rp_h, 4; add.u32 %r37, %r37, %r36; cvt.u64.u32 %rd9, %r37; add.u64 %rd9, %rd22, %rd9;
    add.u32 %r36, %sptr, %rp_smem0; cp.async.cg.shared.global [%r36], [%rd9], 16, %r42;
    add.u32 %r37, %dmin_wg, %rp_r; add.u32 %r37, %r37, 64; setp.lt.u32 %p8, %r37, %r47;
    selp.u32 %r42, 16, 0, %p8; selp.u32 %r37, %r37, 0, %p8;
    shl.b32 %r37, %r37, 5; shl.b32 %r36, %rp_h, 4; add.u32 %r37, %r37, %r36; cvt.u64.u32 %rd9, %r37; add.u64 %rd9, %rd22, %rd9;
    add.u32 %r36, %sptr, %rp_smem1; cp.async.cg.shared.global [%r36], [%rd9], 16, %r42;
L_I2W_PF_0_END:
    cp.async.commit_group;
L_I2W_KV:
    add.u32 %nxt_base, %kv_base, 64; setp.lt.u32 %p11, %nxt_base, %r16; @!%p11 bra L_I2W_W0;
    xor.b32 %nstg, %stg, 1;
    sub.u32 %r36, %r33, %nxt_base;
    min.u32 %r37, %r20, %r36; add.u32 %r42, %r20, 32; min.u32 %r42, %r42, %r36;
    cvt.u64.u32 %rd9, %nxt_base; mul.lo.u64 %rd9, %rd9, %rd6;
    add.u64 %rd24, %rd14, %rd9; add.u64 %rd25, %rd15, %rd9;
    cvt.u64.u32 %rd16, %r37; mul.lo.u64 %rd16, %rd16, %rd6;
    cvt.u64.u32 %rd17, %r42; mul.lo.u64 %rd17, %rd17, %rd6;
    shl.b32 %r36, %nstg, 14; add.u32 %sptr, %sdyn, 32768; add.u32 %sptr, %sptr, %r36; add.u32 %sptr, %sptr, %r22;
    add.u64 %rd18, %rd24, %rd16; add.u64 %rd19, %rd24, %rd17;
    cp.async.cg.shared.global [%sptr +     0], [%rd18 +   0], 16;
    cp.async.cg.shared.global [%sptr +  8192], [%rd18 + 128], 16;
    cp.async.cg.shared.global [%sptr +  4096], [%rd19 +   0], 16;
    cp.async.cg.shared.global [%sptr + 12288], [%rd19 + 128], 16;
    add.u32 %sptr, %sptr, 32768;
    add.u64 %rd18, %rd25, %rd16; add.u64 %rd19, %rd25, %rd17;
    cp.async.cg.shared.global [%sptr +     0], [%rd18 +   0], 16;
    cp.async.cg.shared.global [%sptr +  8192], [%rd18 + 128], 16;
    cp.async.cg.shared.global [%sptr +  4096], [%rd19 +   0], 16;
    cp.async.cg.shared.global [%sptr + 12288], [%rd19 + 128], 16;
    add.u32 %r36, %nxt_base, 63; mov.u32 %dmin_nxt, 0; setp.gt.u32 %p8, %q_wg_pos, %r36; @%p8 sub.u32 %dmin_nxt, %q_wg_pos, %r36;
    setp.lt.u32 %p9, %dmin_nxt, %r47; @!%p9 bra L_I2W_PF_N_END;
    shl.b32 %r36, %nstg, 13; add.u32 %sptr, %sdyn, 98304; add.u32 %sptr, %sptr, %r36;
    add.u32 %r37, %dmin_nxt, %rp_r; setp.lt.u32 %p8, %r37, %r47;
    selp.u32 %r42, 16, 0, %p8; selp.u32 %r37, %r37, 0, %p8;
    shl.b32 %r37, %r37, 5; shl.b32 %r36, %rp_h, 4; add.u32 %r37, %r37, %r36; cvt.u64.u32 %rd9, %r37; add.u64 %rd9, %rd22, %rd9;
    add.u32 %r36, %sptr, %rp_smem0; cp.async.cg.shared.global [%r36], [%rd9], 16, %r42;
    add.u32 %r37, %dmin_nxt, %rp_r; add.u32 %r37, %r37, 64; setp.lt.u32 %p8, %r37, %r47;
    selp.u32 %r42, 16, 0, %p8; selp.u32 %r37, %r37, 0, %p8;
    shl.b32 %r37, %r37, 5; shl.b32 %r36, %rp_h, 4; add.u32 %r37, %r37, %r36; cvt.u64.u32 %rd9, %r37; add.u64 %rd9, %rd22, %rd9;
    add.u32 %r36, %sptr, %rp_smem1; cp.async.cg.shared.global [%r36], [%rd9], 16, %r42;
L_I2W_PF_N_END:
    cp.async.commit_group;
    cp.async.wait_group 1; bra L_I2W_GO;
L_I2W_W0:
    cp.async.wait_group 0;
L_I2W_GO:
    bar.sync 0; fence.proxy.async.shared::cta;

    // 3a. WGMMA Toeplitz R @ RP^T -> s_t_wg (warp-sync only! Same 4 lanes write & read each row)
    setp.lt.u32 %p10, %dmin_wg, %r47; @!%p10 bra L_I2W_QK;
    shl.b32 %r37, %stg, 9; shl.b32 %r36, %r5, 2; add.u32 %r37, %r37, %r36;
    cvt.u64.u32 %rd9, %r37; add.u64 %rd_tb, %rd_rp0, %rd9;
    wgmma.fence.sync.aligned;
    wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%fs0,%fs1,%fs2,%fs3,%fs4,%fs5,%fs6,%fs7,%fs8,%fs9,%fs10,%fs11,%fs12,%fs13,%fs14,%fs15,%fs16,%fs17,%fs18,%fs19,%fs20,%fs21,%fs22,%fs23,%fs24,%fs25,%fs26,%fs27,%fs28,%fs29,%fs30,%fs31}, {%ra0,%ra1,%ra2,%ra3}, %rd_tb, 0, 1, 1, 0;
    wgmma.commit_group.sync.aligned; wgmma.wait_group.sync.aligned 0;
    shl.b32 %r38, %r50, 9; add.u32 %r38, %s_twg, %r38;
    shl.b32 %r39, %r51, 9; add.u32 %r39, %s_twg, %r39;
    and.b32 %r41, %r50, 7; shl.b32 %r41, %r41, 2;
    add.u32 %r42, %r14, 0; xor.b32 %r42, %r42, %r41; shl.b32 %r42, %r42, 2;
    add.u32 %sptr, %r38, %r42; st.shared.v2.f32 [%sptr], {%fs0, %fs1};
    add.u32 %sptr, %r39, %r42; st.shared.v2.f32 [%sptr], {%fs2, %fs3};
    add.u32 %r42, %r14, 8; xor.b32 %r42, %r42, %r41; shl.b32 %r42, %r42, 2;
    add.u32 %sptr, %r38, %r42; st.shared.v2.f32 [%sptr], {%fs4, %fs5};
    add.u32 %sptr, %r39, %r42; st.shared.v2.f32 [%sptr], {%fs6, %fs7};
    add.u32 %r42, %r14, 16; xor.b32 %r42, %r42, %r41; shl.b32 %r42, %r42, 2;
    add.u32 %sptr, %r38, %r42; st.shared.v2.f32 [%sptr], {%fs8, %fs9};
    add.u32 %sptr, %r39, %r42; st.shared.v2.f32 [%sptr], {%fs10, %fs11};
    add.u32 %r42, %r14, 24; xor.b32 %r42, %r42, %r41; shl.b32 %r42, %r42, 2;
    add.u32 %sptr, %r38, %r42; st.shared.v2.f32 [%sptr], {%fs12, %fs13};
    add.u32 %sptr, %r39, %r42; st.shared.v2.f32 [%sptr], {%fs14, %fs15};
    add.u32 %r42, %r14, 32; xor.b32 %r42, %r42, %r41; shl.b32 %r42, %r42, 2;
    add.u32 %sptr, %r38, %r42; st.shared.v2.f32 [%sptr], {%fs16, %fs17};
    add.u32 %sptr, %r39, %r42; st.shared.v2.f32 [%sptr], {%fs18, %fs19};
    add.u32 %r42, %r14, 40; xor.b32 %r42, %r42, %r41; shl.b32 %r42, %r42, 2;
    add.u32 %sptr, %r38, %r42; st.shared.v2.f32 [%sptr], {%fs20, %fs21};
    add.u32 %sptr, %r39, %r42; st.shared.v2.f32 [%sptr], {%fs22, %fs23};
    add.u32 %r42, %r14, 48; xor.b32 %r42, %r42, %r41; shl.b32 %r42, %r42, 2;
    add.u32 %sptr, %r38, %r42; st.shared.v2.f32 [%sptr], {%fs24, %fs25};
    add.u32 %sptr, %r39, %r42; st.shared.v2.f32 [%sptr], {%fs26, %fs27};
    add.u32 %r42, %r14, 56; xor.b32 %r42, %r42, %r41; shl.b32 %r42, %r42, 2;
    add.u32 %sptr, %r38, %r42; st.shared.v2.f32 [%sptr], {%fs28, %fs29};
    add.u32 %sptr, %r39, %r42; st.shared.v2.f32 [%sptr], {%fs30, %fs31};
    add.u64 %rd_tb2, %rd_tb, 2;
    wgmma.fence.sync.aligned;
    wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%fs0,%fs1,%fs2,%fs3,%fs4,%fs5,%fs6,%fs7,%fs8,%fs9,%fs10,%fs11,%fs12,%fs13,%fs14,%fs15,%fs16,%fs17,%fs18,%fs19,%fs20,%fs21,%fs22,%fs23,%fs24,%fs25,%fs26,%fs27,%fs28,%fs29,%fs30,%fs31}, {%ra0,%ra1,%ra2,%ra3}, %rd_tb2, 0, 1, 1, 0;
    wgmma.commit_group.sync.aligned; wgmma.wait_group.sync.aligned 0;
    add.u32 %r42, %r14, 64; xor.b32 %r42, %r42, %r41; shl.b32 %r42, %r42, 2;
    add.u32 %sptr, %r38, %r42; st.shared.v2.f32 [%sptr], {%fs0, %fs1};
    add.u32 %sptr, %r39, %r42; st.shared.v2.f32 [%sptr], {%fs2, %fs3};
    add.u32 %r42, %r14, 72; xor.b32 %r42, %r42, %r41; shl.b32 %r42, %r42, 2;
    add.u32 %sptr, %r38, %r42; st.shared.v2.f32 [%sptr], {%fs4, %fs5};
    add.u32 %sptr, %r39, %r42; st.shared.v2.f32 [%sptr], {%fs6, %fs7};
    add.u32 %r42, %r14, 80; xor.b32 %r42, %r42, %r41; shl.b32 %r42, %r42, 2;
    add.u32 %sptr, %r38, %r42; st.shared.v2.f32 [%sptr], {%fs8, %fs9};
    add.u32 %sptr, %r39, %r42; st.shared.v2.f32 [%sptr], {%fs10, %fs11};
    add.u32 %r42, %r14, 88; xor.b32 %r42, %r42, %r41; shl.b32 %r42, %r42, 2;
    add.u32 %sptr, %r38, %r42; st.shared.v2.f32 [%sptr], {%fs12, %fs13};
    add.u32 %sptr, %r39, %r42; st.shared.v2.f32 [%sptr], {%fs14, %fs15};
    add.u32 %r42, %r14, 96; xor.b32 %r42, %r42, %r41; shl.b32 %r42, %r42, 2;
    add.u32 %sptr, %r38, %r42; st.shared.v2.f32 [%sptr], {%fs16, %fs17};
    add.u32 %sptr, %r39, %r42; st.shared.v2.f32 [%sptr], {%fs18, %fs19};
    add.u32 %r42, %r14, 104; xor.b32 %r42, %r42, %r41; shl.b32 %r42, %r42, 2;
    add.u32 %sptr, %r38, %r42; st.shared.v2.f32 [%sptr], {%fs20, %fs21};
    add.u32 %sptr, %r39, %r42; st.shared.v2.f32 [%sptr], {%fs22, %fs23};
    add.u32 %r42, %r14, 112; xor.b32 %r42, %r42, %r41; shl.b32 %r42, %r42, 2;
    add.u32 %sptr, %r38, %r42; st.shared.v2.f32 [%sptr], {%fs24, %fs25};
    add.u32 %sptr, %r39, %r42; st.shared.v2.f32 [%sptr], {%fs26, %fs27};
    add.u32 %r42, %r14, 120; xor.b32 %r42, %r42, %r41; shl.b32 %r42, %r42, 2;
    add.u32 %sptr, %r38, %r42; st.shared.v2.f32 [%sptr], {%fs28, %fs29};
    add.u32 %sptr, %r39, %r42; st.shared.v2.f32 [%sptr], {%fs30, %fs31};
    bar.warp.sync 0xffffffff;

L_I2W_QK:
    // 3b. S[64, 64] = Q[64, 128] @ K[64, 128]^T via 8x WGMMA m64n64k16
    shl.b32 %r37, %stg, 10; cvt.u64.u32 %rd9, %r37; add.u64 %rd_tb, %rd_kb0, %rd9;
    wgmma.fence.sync.aligned;
    wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%fs0,%fs1,%fs2,%fs3,%fs4,%fs5,%fs6,%fs7,%fs8,%fs9,%fs10,%fs11,%fs12,%fs13,%fs14,%fs15,%fs16,%fs17,%fs18,%fs19,%fs20,%fs21,%fs22,%fs23,%fs24,%fs25,%fs26,%fs27,%fs28,%fs29,%fs30,%fs31}, %rd_qa0, %rd_tb, 0, 1, 1, 0, 0;
    add.u64 %rd_ta2, %rd_qa0, 2; add.u64 %rd_tb2, %rd_tb, 2;
    wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%fs0,%fs1,%fs2,%fs3,%fs4,%fs5,%fs6,%fs7,%fs8,%fs9,%fs10,%fs11,%fs12,%fs13,%fs14,%fs15,%fs16,%fs17,%fs18,%fs19,%fs20,%fs21,%fs22,%fs23,%fs24,%fs25,%fs26,%fs27,%fs28,%fs29,%fs30,%fs31}, %rd_ta2, %rd_tb2, 1, 1, 1, 0, 0;
    add.u64 %rd_ta2, %rd_qa0, 4; add.u64 %rd_tb2, %rd_tb, 4;
    wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%fs0,%fs1,%fs2,%fs3,%fs4,%fs5,%fs6,%fs7,%fs8,%fs9,%fs10,%fs11,%fs12,%fs13,%fs14,%fs15,%fs16,%fs17,%fs18,%fs19,%fs20,%fs21,%fs22,%fs23,%fs24,%fs25,%fs26,%fs27,%fs28,%fs29,%fs30,%fs31}, %rd_ta2, %rd_tb2, 1, 1, 1, 0, 0;
    add.u64 %rd_ta2, %rd_qa0, 6; add.u64 %rd_tb2, %rd_tb, 6;
    wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%fs0,%fs1,%fs2,%fs3,%fs4,%fs5,%fs6,%fs7,%fs8,%fs9,%fs10,%fs11,%fs12,%fs13,%fs14,%fs15,%fs16,%fs17,%fs18,%fs19,%fs20,%fs21,%fs22,%fs23,%fs24,%fs25,%fs26,%fs27,%fs28,%fs29,%fs30,%fs31}, %rd_ta2, %rd_tb2, 1, 1, 1, 0, 0;
    add.u64 %rd_ta, %rd_qa0, 512; add.u64 %rd_tb, %rd_tb, 512;
    wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%fs0,%fs1,%fs2,%fs3,%fs4,%fs5,%fs6,%fs7,%fs8,%fs9,%fs10,%fs11,%fs12,%fs13,%fs14,%fs15,%fs16,%fs17,%fs18,%fs19,%fs20,%fs21,%fs22,%fs23,%fs24,%fs25,%fs26,%fs27,%fs28,%fs29,%fs30,%fs31}, %rd_ta, %rd_tb, 1, 1, 1, 0, 0;
    add.u64 %rd_ta2, %rd_ta, 2; add.u64 %rd_tb2, %rd_tb, 2;
    wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%fs0,%fs1,%fs2,%fs3,%fs4,%fs5,%fs6,%fs7,%fs8,%fs9,%fs10,%fs11,%fs12,%fs13,%fs14,%fs15,%fs16,%fs17,%fs18,%fs19,%fs20,%fs21,%fs22,%fs23,%fs24,%fs25,%fs26,%fs27,%fs28,%fs29,%fs30,%fs31}, %rd_ta2, %rd_tb2, 1, 1, 1, 0, 0;
    add.u64 %rd_ta2, %rd_ta, 4; add.u64 %rd_tb2, %rd_tb, 4;
    wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%fs0,%fs1,%fs2,%fs3,%fs4,%fs5,%fs6,%fs7,%fs8,%fs9,%fs10,%fs11,%fs12,%fs13,%fs14,%fs15,%fs16,%fs17,%fs18,%fs19,%fs20,%fs21,%fs22,%fs23,%fs24,%fs25,%fs26,%fs27,%fs28,%fs29,%fs30,%fs31}, %rd_ta2, %rd_tb2, 1, 1, 1, 0, 0;
    add.u64 %rd_ta2, %rd_ta, 6; add.u64 %rd_tb2, %rd_tb, 6;
    wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%fs0,%fs1,%fs2,%fs3,%fs4,%fs5,%fs6,%fs7,%fs8,%fs9,%fs10,%fs11,%fs12,%fs13,%fs14,%fs15,%fs16,%fs17,%fs18,%fs19,%fs20,%fs21,%fs22,%fs23,%fs24,%fs25,%fs26,%fs27,%fs28,%fs29,%fs30,%fs31}, %rd_ta2, %rd_tb2, 1, 1, 1, 0, 0;
    wgmma.commit_group.sync.aligned; wgmma.wait_group.sync.aligned 0;

    // Check interior tile: kv_base + 63 <= q_wg_pos AND (win == 0 || kv_base + win >= q_wg_end)
    add.u32 %r36, %kv_base, 63; setp.le.u32 %p12, %r36, %q_wg_pos;
    setp.eq.u32 %p13, %r46, 0; add.u32 %r37, %kv_base, %r46; setp.ge.u32 %p14, %r37, %q_wg_end;
    or.pred %p13, %p13, %p14; and.pred %p12, %p12, %p13;
    add.u32 %r40, %kv_base, %r14;
    @!%p10 bra L_I2W_MASK_CHK;
    shl.b32 %r38, %r50, 9; add.u32 %r38, %s_twg, %r38;
    shl.b32 %r39, %r51, 9; add.u32 %r39, %s_twg, %r39;
    and.b32 %r41, %r50, 7; shl.b32 %r41, %r41, 2;
    // Check if ALL distances in this WG & KV tile are strictly valid (< rel_extent) and causal!
    sub.u32 %r56, %q_wg_end, 1; sub.u32 %r56, %r56, %kv_base;
    setp.lt.u32 %p15, %r56, %r47; and.pred %p15, %p15, %p12;
    @!%p15 bra L_I2W_RB_GEN;
    // Interior rel-bias fast path: precompute base_d0/d1 = q_pos - (kv_base + r14) - dmin_wg
    sub.u32 %r56, %r34, %r40; sub.u32 %r56, %r56, %dmin_wg;
    sub.u32 %r57, %r35, %r40; sub.u32 %r57, %r57, %dmin_wg;
    sub.u32 %r37, %r56, 0; xor.b32 %r37, %r37, %r41; shl.b32 %r37, %r37, 2; add.u32 %sptr, %r38, %r37; @%p0 ld.shared.f32 %frb0, [%sptr]; @%p0 add.rn.f32 %fs0, %fs0, %frb0;
    sub.u32 %r37, %r57, 0; xor.b32 %r37, %r37, %r41; shl.b32 %r37, %r37, 2; add.u32 %sptr, %r39, %r37; @%p1 ld.shared.f32 %frb1, [%sptr]; @%p1 add.rn.f32 %fs2, %fs2, %frb1;
    sub.u32 %r37, %r56, 1; xor.b32 %r37, %r37, %r41; shl.b32 %r37, %r37, 2; add.u32 %sptr, %r38, %r37; @%p0 ld.shared.f32 %frb0, [%sptr]; @%p0 add.rn.f32 %fs1, %fs1, %frb0;
    sub.u32 %r37, %r57, 1; xor.b32 %r37, %r37, %r41; shl.b32 %r37, %r37, 2; add.u32 %sptr, %r39, %r37; @%p1 ld.shared.f32 %frb1, [%sptr]; @%p1 add.rn.f32 %fs3, %fs3, %frb1;
    sub.u32 %r37, %r56, 8; xor.b32 %r37, %r37, %r41; shl.b32 %r37, %r37, 2; add.u32 %sptr, %r38, %r37; @%p0 ld.shared.f32 %frb0, [%sptr]; @%p0 add.rn.f32 %fs4, %fs4, %frb0;
    sub.u32 %r37, %r57, 8; xor.b32 %r37, %r37, %r41; shl.b32 %r37, %r37, 2; add.u32 %sptr, %r39, %r37; @%p1 ld.shared.f32 %frb1, [%sptr]; @%p1 add.rn.f32 %fs6, %fs6, %frb1;
    sub.u32 %r37, %r56, 9; xor.b32 %r37, %r37, %r41; shl.b32 %r37, %r37, 2; add.u32 %sptr, %r38, %r37; @%p0 ld.shared.f32 %frb0, [%sptr]; @%p0 add.rn.f32 %fs5, %fs5, %frb0;
    sub.u32 %r37, %r57, 9; xor.b32 %r37, %r37, %r41; shl.b32 %r37, %r37, 2; add.u32 %sptr, %r39, %r37; @%p1 ld.shared.f32 %frb1, [%sptr]; @%p1 add.rn.f32 %fs7, %fs7, %frb1;
    sub.u32 %r37, %r56, 16; xor.b32 %r37, %r37, %r41; shl.b32 %r37, %r37, 2; add.u32 %sptr, %r38, %r37; @%p0 ld.shared.f32 %frb0, [%sptr]; @%p0 add.rn.f32 %fs8, %fs8, %frb0;
    sub.u32 %r37, %r57, 16; xor.b32 %r37, %r37, %r41; shl.b32 %r37, %r37, 2; add.u32 %sptr, %r39, %r37; @%p1 ld.shared.f32 %frb1, [%sptr]; @%p1 add.rn.f32 %fs10, %fs10, %frb1;
    sub.u32 %r37, %r56, 17; xor.b32 %r37, %r37, %r41; shl.b32 %r37, %r37, 2; add.u32 %sptr, %r38, %r37; @%p0 ld.shared.f32 %frb0, [%sptr]; @%p0 add.rn.f32 %fs9, %fs9, %frb0;
    sub.u32 %r37, %r57, 17; xor.b32 %r37, %r37, %r41; shl.b32 %r37, %r37, 2; add.u32 %sptr, %r39, %r37; @%p1 ld.shared.f32 %frb1, [%sptr]; @%p1 add.rn.f32 %fs11, %fs11, %frb1;
    sub.u32 %r37, %r56, 24; xor.b32 %r37, %r37, %r41; shl.b32 %r37, %r37, 2; add.u32 %sptr, %r38, %r37; @%p0 ld.shared.f32 %frb0, [%sptr]; @%p0 add.rn.f32 %fs12, %fs12, %frb0;
    sub.u32 %r37, %r57, 24; xor.b32 %r37, %r37, %r41; shl.b32 %r37, %r37, 2; add.u32 %sptr, %r39, %r37; @%p1 ld.shared.f32 %frb1, [%sptr]; @%p1 add.rn.f32 %fs14, %fs14, %frb1;
    sub.u32 %r37, %r56, 25; xor.b32 %r37, %r37, %r41; shl.b32 %r37, %r37, 2; add.u32 %sptr, %r38, %r37; @%p0 ld.shared.f32 %frb0, [%sptr]; @%p0 add.rn.f32 %fs13, %fs13, %frb0;
    sub.u32 %r37, %r57, 25; xor.b32 %r37, %r37, %r41; shl.b32 %r37, %r37, 2; add.u32 %sptr, %r39, %r37; @%p1 ld.shared.f32 %frb1, [%sptr]; @%p1 add.rn.f32 %fs15, %fs15, %frb1;
    sub.u32 %r37, %r56, 32; xor.b32 %r37, %r37, %r41; shl.b32 %r37, %r37, 2; add.u32 %sptr, %r38, %r37; @%p0 ld.shared.f32 %frb0, [%sptr]; @%p0 add.rn.f32 %fs16, %fs16, %frb0;
    sub.u32 %r37, %r57, 32; xor.b32 %r37, %r37, %r41; shl.b32 %r37, %r37, 2; add.u32 %sptr, %r39, %r37; @%p1 ld.shared.f32 %frb1, [%sptr]; @%p1 add.rn.f32 %fs18, %fs18, %frb1;
    sub.u32 %r37, %r56, 33; xor.b32 %r37, %r37, %r41; shl.b32 %r37, %r37, 2; add.u32 %sptr, %r38, %r37; @%p0 ld.shared.f32 %frb0, [%sptr]; @%p0 add.rn.f32 %fs17, %fs17, %frb0;
    sub.u32 %r37, %r57, 33; xor.b32 %r37, %r37, %r41; shl.b32 %r37, %r37, 2; add.u32 %sptr, %r39, %r37; @%p1 ld.shared.f32 %frb1, [%sptr]; @%p1 add.rn.f32 %fs19, %fs19, %frb1;
    sub.u32 %r37, %r56, 40; xor.b32 %r37, %r37, %r41; shl.b32 %r37, %r37, 2; add.u32 %sptr, %r38, %r37; @%p0 ld.shared.f32 %frb0, [%sptr]; @%p0 add.rn.f32 %fs20, %fs20, %frb0;
    sub.u32 %r37, %r57, 40; xor.b32 %r37, %r37, %r41; shl.b32 %r37, %r37, 2; add.u32 %sptr, %r39, %r37; @%p1 ld.shared.f32 %frb1, [%sptr]; @%p1 add.rn.f32 %fs22, %fs22, %frb1;
    sub.u32 %r37, %r56, 41; xor.b32 %r37, %r37, %r41; shl.b32 %r37, %r37, 2; add.u32 %sptr, %r38, %r37; @%p0 ld.shared.f32 %frb0, [%sptr]; @%p0 add.rn.f32 %fs21, %fs21, %frb0;
    sub.u32 %r37, %r57, 41; xor.b32 %r37, %r37, %r41; shl.b32 %r37, %r37, 2; add.u32 %sptr, %r39, %r37; @%p1 ld.shared.f32 %frb1, [%sptr]; @%p1 add.rn.f32 %fs23, %fs23, %frb1;
    sub.u32 %r37, %r56, 48; xor.b32 %r37, %r37, %r41; shl.b32 %r37, %r37, 2; add.u32 %sptr, %r38, %r37; @%p0 ld.shared.f32 %frb0, [%sptr]; @%p0 add.rn.f32 %fs24, %fs24, %frb0;
    sub.u32 %r37, %r57, 48; xor.b32 %r37, %r37, %r41; shl.b32 %r37, %r37, 2; add.u32 %sptr, %r39, %r37; @%p1 ld.shared.f32 %frb1, [%sptr]; @%p1 add.rn.f32 %fs26, %fs26, %frb1;
    sub.u32 %r37, %r56, 49; xor.b32 %r37, %r37, %r41; shl.b32 %r37, %r37, 2; add.u32 %sptr, %r38, %r37; @%p0 ld.shared.f32 %frb0, [%sptr]; @%p0 add.rn.f32 %fs25, %fs25, %frb0;
    sub.u32 %r37, %r57, 49; xor.b32 %r37, %r37, %r41; shl.b32 %r37, %r37, 2; add.u32 %sptr, %r39, %r37; @%p1 ld.shared.f32 %frb1, [%sptr]; @%p1 add.rn.f32 %fs27, %fs27, %frb1;
    sub.u32 %r37, %r56, 56; xor.b32 %r37, %r37, %r41; shl.b32 %r37, %r37, 2; add.u32 %sptr, %r38, %r37; @%p0 ld.shared.f32 %frb0, [%sptr]; @%p0 add.rn.f32 %fs28, %fs28, %frb0;
    sub.u32 %r37, %r57, 56; xor.b32 %r37, %r37, %r41; shl.b32 %r37, %r37, 2; add.u32 %sptr, %r39, %r37; @%p1 ld.shared.f32 %frb1, [%sptr]; @%p1 add.rn.f32 %fs30, %fs30, %frb1;
    sub.u32 %r37, %r56, 57; xor.b32 %r37, %r37, %r41; shl.b32 %r37, %r37, 2; add.u32 %sptr, %r38, %r37; @%p0 ld.shared.f32 %frb0, [%sptr]; @%p0 add.rn.f32 %fs29, %fs29, %frb0;
    sub.u32 %r37, %r57, 57; xor.b32 %r37, %r37, %r41; shl.b32 %r37, %r37, 2; add.u32 %sptr, %r39, %r37; @%p1 ld.shared.f32 %frb1, [%sptr]; @%p1 add.rn.f32 %fs31, %fs31, %frb1;
    bra L_I2W_MASK_CHK;
L_I2W_RB_GEN:
    add.u32 %r36, %r40, 0;
    setp.le.u32 %p4, %r36, %r34; sub.u32 %r37, %r34, %r36; setp.lt.u32 %p5, %r37, %r47; and.pred %p4, %p4, %p5; and.pred %p4, %p4, %p0;
    @%p4 sub.u32 %r37, %r37, %dmin_wg; @%p4 xor.b32 %r37, %r37, %r41; @%p4 shl.b32 %r37, %r37, 2; @%p4 add.u32 %sptr, %r38, %r37; @%p4 ld.shared.f32 %frb0, [%sptr]; @%p4 add.rn.f32 %fs0, %fs0, %frb0;
    setp.le.u32 %p4, %r36, %r35; sub.u32 %r37, %r35, %r36; setp.lt.u32 %p5, %r37, %r47; and.pred %p4, %p4, %p5; and.pred %p4, %p4, %p1;
    @%p4 sub.u32 %r37, %r37, %dmin_wg; @%p4 xor.b32 %r37, %r37, %r41; @%p4 shl.b32 %r37, %r37, 2; @%p4 add.u32 %sptr, %r39, %r37; @%p4 ld.shared.f32 %frb1, [%sptr]; @%p4 add.rn.f32 %fs2, %fs2, %frb1;
    add.u32 %r36, %r40, 1;
    setp.le.u32 %p4, %r36, %r34; sub.u32 %r37, %r34, %r36; setp.lt.u32 %p5, %r37, %r47; and.pred %p4, %p4, %p5; and.pred %p4, %p4, %p0;
    @%p4 sub.u32 %r37, %r37, %dmin_wg; @%p4 xor.b32 %r37, %r37, %r41; @%p4 shl.b32 %r37, %r37, 2; @%p4 add.u32 %sptr, %r38, %r37; @%p4 ld.shared.f32 %frb0, [%sptr]; @%p4 add.rn.f32 %fs1, %fs1, %frb0;
    setp.le.u32 %p4, %r36, %r35; sub.u32 %r37, %r35, %r36; setp.lt.u32 %p5, %r37, %r47; and.pred %p4, %p4, %p5; and.pred %p4, %p4, %p1;
    @%p4 sub.u32 %r37, %r37, %dmin_wg; @%p4 xor.b32 %r37, %r37, %r41; @%p4 shl.b32 %r37, %r37, 2; @%p4 add.u32 %sptr, %r39, %r37; @%p4 ld.shared.f32 %frb1, [%sptr]; @%p4 add.rn.f32 %fs3, %fs3, %frb1;
    add.u32 %r36, %r40, 8;
    setp.le.u32 %p4, %r36, %r34; sub.u32 %r37, %r34, %r36; setp.lt.u32 %p5, %r37, %r47; and.pred %p4, %p4, %p5; and.pred %p4, %p4, %p0;
    @%p4 sub.u32 %r37, %r37, %dmin_wg; @%p4 xor.b32 %r37, %r37, %r41; @%p4 shl.b32 %r37, %r37, 2; @%p4 add.u32 %sptr, %r38, %r37; @%p4 ld.shared.f32 %frb0, [%sptr]; @%p4 add.rn.f32 %fs4, %fs4, %frb0;
    setp.le.u32 %p4, %r36, %r35; sub.u32 %r37, %r35, %r36; setp.lt.u32 %p5, %r37, %r47; and.pred %p4, %p4, %p5; and.pred %p4, %p4, %p1;
    @%p4 sub.u32 %r37, %r37, %dmin_wg; @%p4 xor.b32 %r37, %r37, %r41; @%p4 shl.b32 %r37, %r37, 2; @%p4 add.u32 %sptr, %r39, %r37; @%p4 ld.shared.f32 %frb1, [%sptr]; @%p4 add.rn.f32 %fs6, %fs6, %frb1;
    add.u32 %r36, %r40, 9;
    setp.le.u32 %p4, %r36, %r34; sub.u32 %r37, %r34, %r36; setp.lt.u32 %p5, %r37, %r47; and.pred %p4, %p4, %p5; and.pred %p4, %p4, %p0;
    @%p4 sub.u32 %r37, %r37, %dmin_wg; @%p4 xor.b32 %r37, %r37, %r41; @%p4 shl.b32 %r37, %r37, 2; @%p4 add.u32 %sptr, %r38, %r37; @%p4 ld.shared.f32 %frb0, [%sptr]; @%p4 add.rn.f32 %fs5, %fs5, %frb0;
    setp.le.u32 %p4, %r36, %r35; sub.u32 %r37, %r35, %r36; setp.lt.u32 %p5, %r37, %r47; and.pred %p4, %p4, %p5; and.pred %p4, %p4, %p1;
    @%p4 sub.u32 %r37, %r37, %dmin_wg; @%p4 xor.b32 %r37, %r37, %r41; @%p4 shl.b32 %r37, %r37, 2; @%p4 add.u32 %sptr, %r39, %r37; @%p4 ld.shared.f32 %frb1, [%sptr]; @%p4 add.rn.f32 %fs7, %fs7, %frb1;
    add.u32 %r36, %r40, 16;
    setp.le.u32 %p4, %r36, %r34; sub.u32 %r37, %r34, %r36; setp.lt.u32 %p5, %r37, %r47; and.pred %p4, %p4, %p5; and.pred %p4, %p4, %p0;
    @%p4 sub.u32 %r37, %r37, %dmin_wg; @%p4 xor.b32 %r37, %r37, %r41; @%p4 shl.b32 %r37, %r37, 2; @%p4 add.u32 %sptr, %r38, %r37; @%p4 ld.shared.f32 %frb0, [%sptr]; @%p4 add.rn.f32 %fs8, %fs8, %frb0;
    setp.le.u32 %p4, %r36, %r35; sub.u32 %r37, %r35, %r36; setp.lt.u32 %p5, %r37, %r47; and.pred %p4, %p4, %p5; and.pred %p4, %p4, %p1;
    @%p4 sub.u32 %r37, %r37, %dmin_wg; @%p4 xor.b32 %r37, %r37, %r41; @%p4 shl.b32 %r37, %r37, 2; @%p4 add.u32 %sptr, %r39, %r37; @%p4 ld.shared.f32 %frb1, [%sptr]; @%p4 add.rn.f32 %fs10, %fs10, %frb1;
    add.u32 %r36, %r40, 17;
    setp.le.u32 %p4, %r36, %r34; sub.u32 %r37, %r34, %r36; setp.lt.u32 %p5, %r37, %r47; and.pred %p4, %p4, %p5; and.pred %p4, %p4, %p0;
    @%p4 sub.u32 %r37, %r37, %dmin_wg; @%p4 xor.b32 %r37, %r37, %r41; @%p4 shl.b32 %r37, %r37, 2; @%p4 add.u32 %sptr, %r38, %r37; @%p4 ld.shared.f32 %frb0, [%sptr]; @%p4 add.rn.f32 %fs9, %fs9, %frb0;
    setp.le.u32 %p4, %r36, %r35; sub.u32 %r37, %r35, %r36; setp.lt.u32 %p5, %r37, %r47; and.pred %p4, %p4, %p5; and.pred %p4, %p4, %p1;
    @%p4 sub.u32 %r37, %r37, %dmin_wg; @%p4 xor.b32 %r37, %r37, %r41; @%p4 shl.b32 %r37, %r37, 2; @%p4 add.u32 %sptr, %r39, %r37; @%p4 ld.shared.f32 %frb1, [%sptr]; @%p4 add.rn.f32 %fs11, %fs11, %frb1;
    add.u32 %r36, %r40, 24;
    setp.le.u32 %p4, %r36, %r34; sub.u32 %r37, %r34, %r36; setp.lt.u32 %p5, %r37, %r47; and.pred %p4, %p4, %p5; and.pred %p4, %p4, %p0;
    @%p4 sub.u32 %r37, %r37, %dmin_wg; @%p4 xor.b32 %r37, %r37, %r41; @%p4 shl.b32 %r37, %r37, 2; @%p4 add.u32 %sptr, %r38, %r37; @%p4 ld.shared.f32 %frb0, [%sptr]; @%p4 add.rn.f32 %fs12, %fs12, %frb0;
    setp.le.u32 %p4, %r36, %r35; sub.u32 %r37, %r35, %r36; setp.lt.u32 %p5, %r37, %r47; and.pred %p4, %p4, %p5; and.pred %p4, %p4, %p1;
    @%p4 sub.u32 %r37, %r37, %dmin_wg; @%p4 xor.b32 %r37, %r37, %r41; @%p4 shl.b32 %r37, %r37, 2; @%p4 add.u32 %sptr, %r39, %r37; @%p4 ld.shared.f32 %frb1, [%sptr]; @%p4 add.rn.f32 %fs14, %fs14, %frb1;
    add.u32 %r36, %r40, 25;
    setp.le.u32 %p4, %r36, %r34; sub.u32 %r37, %r34, %r36; setp.lt.u32 %p5, %r37, %r47; and.pred %p4, %p4, %p5; and.pred %p4, %p4, %p0;
    @%p4 sub.u32 %r37, %r37, %dmin_wg; @%p4 xor.b32 %r37, %r37, %r41; @%p4 shl.b32 %r37, %r37, 2; @%p4 add.u32 %sptr, %r38, %r37; @%p4 ld.shared.f32 %frb0, [%sptr]; @%p4 add.rn.f32 %fs13, %fs13, %frb0;
    setp.le.u32 %p4, %r36, %r35; sub.u32 %r37, %r35, %r36; setp.lt.u32 %p5, %r37, %r47; and.pred %p4, %p4, %p5; and.pred %p4, %p4, %p1;
    @%p4 sub.u32 %r37, %r37, %dmin_wg; @%p4 xor.b32 %r37, %r37, %r41; @%p4 shl.b32 %r37, %r37, 2; @%p4 add.u32 %sptr, %r39, %r37; @%p4 ld.shared.f32 %frb1, [%sptr]; @%p4 add.rn.f32 %fs15, %fs15, %frb1;
    add.u32 %r36, %r40, 32;
    setp.le.u32 %p4, %r36, %r34; sub.u32 %r37, %r34, %r36; setp.lt.u32 %p5, %r37, %r47; and.pred %p4, %p4, %p5; and.pred %p4, %p4, %p0;
    @%p4 sub.u32 %r37, %r37, %dmin_wg; @%p4 xor.b32 %r37, %r37, %r41; @%p4 shl.b32 %r37, %r37, 2; @%p4 add.u32 %sptr, %r38, %r37; @%p4 ld.shared.f32 %frb0, [%sptr]; @%p4 add.rn.f32 %fs16, %fs16, %frb0;
    setp.le.u32 %p4, %r36, %r35; sub.u32 %r37, %r35, %r36; setp.lt.u32 %p5, %r37, %r47; and.pred %p4, %p4, %p5; and.pred %p4, %p4, %p1;
    @%p4 sub.u32 %r37, %r37, %dmin_wg; @%p4 xor.b32 %r37, %r37, %r41; @%p4 shl.b32 %r37, %r37, 2; @%p4 add.u32 %sptr, %r39, %r37; @%p4 ld.shared.f32 %frb1, [%sptr]; @%p4 add.rn.f32 %fs18, %fs18, %frb1;
    add.u32 %r36, %r40, 33;
    setp.le.u32 %p4, %r36, %r34; sub.u32 %r37, %r34, %r36; setp.lt.u32 %p5, %r37, %r47; and.pred %p4, %p4, %p5; and.pred %p4, %p4, %p0;
    @%p4 sub.u32 %r37, %r37, %dmin_wg; @%p4 xor.b32 %r37, %r37, %r41; @%p4 shl.b32 %r37, %r37, 2; @%p4 add.u32 %sptr, %r38, %r37; @%p4 ld.shared.f32 %frb0, [%sptr]; @%p4 add.rn.f32 %fs17, %fs17, %frb0;
    setp.le.u32 %p4, %r36, %r35; sub.u32 %r37, %r35, %r36; setp.lt.u32 %p5, %r37, %r47; and.pred %p4, %p4, %p5; and.pred %p4, %p4, %p1;
    @%p4 sub.u32 %r37, %r37, %dmin_wg; @%p4 xor.b32 %r37, %r37, %r41; @%p4 shl.b32 %r37, %r37, 2; @%p4 add.u32 %sptr, %r39, %r37; @%p4 ld.shared.f32 %frb1, [%sptr]; @%p4 add.rn.f32 %fs19, %fs19, %frb1;
    add.u32 %r36, %r40, 40;
    setp.le.u32 %p4, %r36, %r34; sub.u32 %r37, %r34, %r36; setp.lt.u32 %p5, %r37, %r47; and.pred %p4, %p4, %p5; and.pred %p4, %p4, %p0;
    @%p4 sub.u32 %r37, %r37, %dmin_wg; @%p4 xor.b32 %r37, %r37, %r41; @%p4 shl.b32 %r37, %r37, 2; @%p4 add.u32 %sptr, %r38, %r37; @%p4 ld.shared.f32 %frb0, [%sptr]; @%p4 add.rn.f32 %fs20, %fs20, %frb0;
    setp.le.u32 %p4, %r36, %r35; sub.u32 %r37, %r35, %r36; setp.lt.u32 %p5, %r37, %r47; and.pred %p4, %p4, %p5; and.pred %p4, %p4, %p1;
    @%p4 sub.u32 %r37, %r37, %dmin_wg; @%p4 xor.b32 %r37, %r37, %r41; @%p4 shl.b32 %r37, %r37, 2; @%p4 add.u32 %sptr, %r39, %r37; @%p4 ld.shared.f32 %frb1, [%sptr]; @%p4 add.rn.f32 %fs22, %fs22, %frb1;
    add.u32 %r36, %r40, 41;
    setp.le.u32 %p4, %r36, %r34; sub.u32 %r37, %r34, %r36; setp.lt.u32 %p5, %r37, %r47; and.pred %p4, %p4, %p5; and.pred %p4, %p4, %p0;
    @%p4 sub.u32 %r37, %r37, %dmin_wg; @%p4 xor.b32 %r37, %r37, %r41; @%p4 shl.b32 %r37, %r37, 2; @%p4 add.u32 %sptr, %r38, %r37; @%p4 ld.shared.f32 %frb0, [%sptr]; @%p4 add.rn.f32 %fs21, %fs21, %frb0;
    setp.le.u32 %p4, %r36, %r35; sub.u32 %r37, %r35, %r36; setp.lt.u32 %p5, %r37, %r47; and.pred %p4, %p4, %p5; and.pred %p4, %p4, %p1;
    @%p4 sub.u32 %r37, %r37, %dmin_wg; @%p4 xor.b32 %r37, %r37, %r41; @%p4 shl.b32 %r37, %r37, 2; @%p4 add.u32 %sptr, %r39, %r37; @%p4 ld.shared.f32 %frb1, [%sptr]; @%p4 add.rn.f32 %fs23, %fs23, %frb1;
    add.u32 %r36, %r40, 48;
    setp.le.u32 %p4, %r36, %r34; sub.u32 %r37, %r34, %r36; setp.lt.u32 %p5, %r37, %r47; and.pred %p4, %p4, %p5; and.pred %p4, %p4, %p0;
    @%p4 sub.u32 %r37, %r37, %dmin_wg; @%p4 xor.b32 %r37, %r37, %r41; @%p4 shl.b32 %r37, %r37, 2; @%p4 add.u32 %sptr, %r38, %r37; @%p4 ld.shared.f32 %frb0, [%sptr]; @%p4 add.rn.f32 %fs24, %fs24, %frb0;
    setp.le.u32 %p4, %r36, %r35; sub.u32 %r37, %r35, %r36; setp.lt.u32 %p5, %r37, %r47; and.pred %p4, %p4, %p5; and.pred %p4, %p4, %p1;
    @%p4 sub.u32 %r37, %r37, %dmin_wg; @%p4 xor.b32 %r37, %r37, %r41; @%p4 shl.b32 %r37, %r37, 2; @%p4 add.u32 %sptr, %r39, %r37; @%p4 ld.shared.f32 %frb1, [%sptr]; @%p4 add.rn.f32 %fs26, %fs26, %frb1;
    add.u32 %r36, %r40, 49;
    setp.le.u32 %p4, %r36, %r34; sub.u32 %r37, %r34, %r36; setp.lt.u32 %p5, %r37, %r47; and.pred %p4, %p4, %p5; and.pred %p4, %p4, %p0;
    @%p4 sub.u32 %r37, %r37, %dmin_wg; @%p4 xor.b32 %r37, %r37, %r41; @%p4 shl.b32 %r37, %r37, 2; @%p4 add.u32 %sptr, %r38, %r37; @%p4 ld.shared.f32 %frb0, [%sptr]; @%p4 add.rn.f32 %fs25, %fs25, %frb0;
    setp.le.u32 %p4, %r36, %r35; sub.u32 %r37, %r35, %r36; setp.lt.u32 %p5, %r37, %r47; and.pred %p4, %p4, %p5; and.pred %p4, %p4, %p1;
    @%p4 sub.u32 %r37, %r37, %dmin_wg; @%p4 xor.b32 %r37, %r37, %r41; @%p4 shl.b32 %r37, %r37, 2; @%p4 add.u32 %sptr, %r39, %r37; @%p4 ld.shared.f32 %frb1, [%sptr]; @%p4 add.rn.f32 %fs27, %fs27, %frb1;
    add.u32 %r36, %r40, 56;
    setp.le.u32 %p4, %r36, %r34; sub.u32 %r37, %r34, %r36; setp.lt.u32 %p5, %r37, %r47; and.pred %p4, %p4, %p5; and.pred %p4, %p4, %p0;
    @%p4 sub.u32 %r37, %r37, %dmin_wg; @%p4 xor.b32 %r37, %r37, %r41; @%p4 shl.b32 %r37, %r37, 2; @%p4 add.u32 %sptr, %r38, %r37; @%p4 ld.shared.f32 %frb0, [%sptr]; @%p4 add.rn.f32 %fs28, %fs28, %frb0;
    setp.le.u32 %p4, %r36, %r35; sub.u32 %r37, %r35, %r36; setp.lt.u32 %p5, %r37, %r47; and.pred %p4, %p4, %p5; and.pred %p4, %p4, %p1;
    @%p4 sub.u32 %r37, %r37, %dmin_wg; @%p4 xor.b32 %r37, %r37, %r41; @%p4 shl.b32 %r37, %r37, 2; @%p4 add.u32 %sptr, %r39, %r37; @%p4 ld.shared.f32 %frb1, [%sptr]; @%p4 add.rn.f32 %fs30, %fs30, %frb1;
    add.u32 %r36, %r40, 57;
    setp.le.u32 %p4, %r36, %r34; sub.u32 %r37, %r34, %r36; setp.lt.u32 %p5, %r37, %r47; and.pred %p4, %p4, %p5; and.pred %p4, %p4, %p0;
    @%p4 sub.u32 %r37, %r37, %dmin_wg; @%p4 xor.b32 %r37, %r37, %r41; @%p4 shl.b32 %r37, %r37, 2; @%p4 add.u32 %sptr, %r38, %r37; @%p4 ld.shared.f32 %frb0, [%sptr]; @%p4 add.rn.f32 %fs29, %fs29, %frb0;
    setp.le.u32 %p4, %r36, %r35; sub.u32 %r37, %r35, %r36; setp.lt.u32 %p5, %r37, %r47; and.pred %p4, %p4, %p5; and.pred %p4, %p4, %p1;
    @%p4 sub.u32 %r37, %r37, %dmin_wg; @%p4 xor.b32 %r37, %r37, %r41; @%p4 shl.b32 %r37, %r37, 2; @%p4 add.u32 %sptr, %r39, %r37; @%p4 ld.shared.f32 %frb1, [%sptr]; @%p4 add.rn.f32 %fs31, %fs31, %frb1;
L_I2W_MASK_CHK:
    @%p12 bra L_I2W_MAX;
    mov.f32 %fx11, 0fF149F2CA; setp.gt.u32 %p8, %r46, 0;
    add.u32 %r36, %r40, 0; setp.gt.u32 %p4, %r36, %r34; setp.gt.u32 %p5, %r36, %r35;
    @%p8 add.u32 %r37, %r36, %r46; @%p8 setp.le.u32 %p6, %r37, %r34; @%p8 or.pred %p4, %p4, %p6; @%p8 setp.le.u32 %p7, %r37, %r35; @%p8 or.pred %p5, %p5, %p7;
    selp.f32 %fs0, %fx11, %fs0, %p4; selp.f32 %fs2, %fx11, %fs2, %p5;
    add.u32 %r36, %r40, 1; setp.gt.u32 %p4, %r36, %r34; setp.gt.u32 %p5, %r36, %r35;
    @%p8 add.u32 %r37, %r36, %r46; @%p8 setp.le.u32 %p6, %r37, %r34; @%p8 or.pred %p4, %p4, %p6; @%p8 setp.le.u32 %p7, %r37, %r35; @%p8 or.pred %p5, %p5, %p7;
    selp.f32 %fs1, %fx11, %fs1, %p4; selp.f32 %fs3, %fx11, %fs3, %p5;
    add.u32 %r36, %r40, 8; setp.gt.u32 %p4, %r36, %r34; setp.gt.u32 %p5, %r36, %r35;
    @%p8 add.u32 %r37, %r36, %r46; @%p8 setp.le.u32 %p6, %r37, %r34; @%p8 or.pred %p4, %p4, %p6; @%p8 setp.le.u32 %p7, %r37, %r35; @%p8 or.pred %p5, %p5, %p7;
    selp.f32 %fs4, %fx11, %fs4, %p4; selp.f32 %fs6, %fx11, %fs6, %p5;
    add.u32 %r36, %r40, 9; setp.gt.u32 %p4, %r36, %r34; setp.gt.u32 %p5, %r36, %r35;
    @%p8 add.u32 %r37, %r36, %r46; @%p8 setp.le.u32 %p6, %r37, %r34; @%p8 or.pred %p4, %p4, %p6; @%p8 setp.le.u32 %p7, %r37, %r35; @%p8 or.pred %p5, %p5, %p7;
    selp.f32 %fs5, %fx11, %fs5, %p4; selp.f32 %fs7, %fx11, %fs7, %p5;
    add.u32 %r36, %r40, 16; setp.gt.u32 %p4, %r36, %r34; setp.gt.u32 %p5, %r36, %r35;
    @%p8 add.u32 %r37, %r36, %r46; @%p8 setp.le.u32 %p6, %r37, %r34; @%p8 or.pred %p4, %p4, %p6; @%p8 setp.le.u32 %p7, %r37, %r35; @%p8 or.pred %p5, %p5, %p7;
    selp.f32 %fs8, %fx11, %fs8, %p4; selp.f32 %fs10, %fx11, %fs10, %p5;
    add.u32 %r36, %r40, 17; setp.gt.u32 %p4, %r36, %r34; setp.gt.u32 %p5, %r36, %r35;
    @%p8 add.u32 %r37, %r36, %r46; @%p8 setp.le.u32 %p6, %r37, %r34; @%p8 or.pred %p4, %p4, %p6; @%p8 setp.le.u32 %p7, %r37, %r35; @%p8 or.pred %p5, %p5, %p7;
    selp.f32 %fs9, %fx11, %fs9, %p4; selp.f32 %fs11, %fx11, %fs11, %p5;
    add.u32 %r36, %r40, 24; setp.gt.u32 %p4, %r36, %r34; setp.gt.u32 %p5, %r36, %r35;
    @%p8 add.u32 %r37, %r36, %r46; @%p8 setp.le.u32 %p6, %r37, %r34; @%p8 or.pred %p4, %p4, %p6; @%p8 setp.le.u32 %p7, %r37, %r35; @%p8 or.pred %p5, %p5, %p7;
    selp.f32 %fs12, %fx11, %fs12, %p4; selp.f32 %fs14, %fx11, %fs14, %p5;
    add.u32 %r36, %r40, 25; setp.gt.u32 %p4, %r36, %r34; setp.gt.u32 %p5, %r36, %r35;
    @%p8 add.u32 %r37, %r36, %r46; @%p8 setp.le.u32 %p6, %r37, %r34; @%p8 or.pred %p4, %p4, %p6; @%p8 setp.le.u32 %p7, %r37, %r35; @%p8 or.pred %p5, %p5, %p7;
    selp.f32 %fs13, %fx11, %fs13, %p4; selp.f32 %fs15, %fx11, %fs15, %p5;
    add.u32 %r36, %r40, 32; setp.gt.u32 %p4, %r36, %r34; setp.gt.u32 %p5, %r36, %r35;
    @%p8 add.u32 %r37, %r36, %r46; @%p8 setp.le.u32 %p6, %r37, %r34; @%p8 or.pred %p4, %p4, %p6; @%p8 setp.le.u32 %p7, %r37, %r35; @%p8 or.pred %p5, %p5, %p7;
    selp.f32 %fs16, %fx11, %fs16, %p4; selp.f32 %fs18, %fx11, %fs18, %p5;
    add.u32 %r36, %r40, 33; setp.gt.u32 %p4, %r36, %r34; setp.gt.u32 %p5, %r36, %r35;
    @%p8 add.u32 %r37, %r36, %r46; @%p8 setp.le.u32 %p6, %r37, %r34; @%p8 or.pred %p4, %p4, %p6; @%p8 setp.le.u32 %p7, %r37, %r35; @%p8 or.pred %p5, %p5, %p7;
    selp.f32 %fs17, %fx11, %fs17, %p4; selp.f32 %fs19, %fx11, %fs19, %p5;
    add.u32 %r36, %r40, 40; setp.gt.u32 %p4, %r36, %r34; setp.gt.u32 %p5, %r36, %r35;
    @%p8 add.u32 %r37, %r36, %r46; @%p8 setp.le.u32 %p6, %r37, %r34; @%p8 or.pred %p4, %p4, %p6; @%p8 setp.le.u32 %p7, %r37, %r35; @%p8 or.pred %p5, %p5, %p7;
    selp.f32 %fs20, %fx11, %fs20, %p4; selp.f32 %fs22, %fx11, %fs22, %p5;
    add.u32 %r36, %r40, 41; setp.gt.u32 %p4, %r36, %r34; setp.gt.u32 %p5, %r36, %r35;
    @%p8 add.u32 %r37, %r36, %r46; @%p8 setp.le.u32 %p6, %r37, %r34; @%p8 or.pred %p4, %p4, %p6; @%p8 setp.le.u32 %p7, %r37, %r35; @%p8 or.pred %p5, %p5, %p7;
    selp.f32 %fs21, %fx11, %fs21, %p4; selp.f32 %fs23, %fx11, %fs23, %p5;
    add.u32 %r36, %r40, 48; setp.gt.u32 %p4, %r36, %r34; setp.gt.u32 %p5, %r36, %r35;
    @%p8 add.u32 %r37, %r36, %r46; @%p8 setp.le.u32 %p6, %r37, %r34; @%p8 or.pred %p4, %p4, %p6; @%p8 setp.le.u32 %p7, %r37, %r35; @%p8 or.pred %p5, %p5, %p7;
    selp.f32 %fs24, %fx11, %fs24, %p4; selp.f32 %fs26, %fx11, %fs26, %p5;
    add.u32 %r36, %r40, 49; setp.gt.u32 %p4, %r36, %r34; setp.gt.u32 %p5, %r36, %r35;
    @%p8 add.u32 %r37, %r36, %r46; @%p8 setp.le.u32 %p6, %r37, %r34; @%p8 or.pred %p4, %p4, %p6; @%p8 setp.le.u32 %p7, %r37, %r35; @%p8 or.pred %p5, %p5, %p7;
    selp.f32 %fs25, %fx11, %fs25, %p4; selp.f32 %fs27, %fx11, %fs27, %p5;
    add.u32 %r36, %r40, 56; setp.gt.u32 %p4, %r36, %r34; setp.gt.u32 %p5, %r36, %r35;
    @%p8 add.u32 %r37, %r36, %r46; @%p8 setp.le.u32 %p6, %r37, %r34; @%p8 or.pred %p4, %p4, %p6; @%p8 setp.le.u32 %p7, %r37, %r35; @%p8 or.pred %p5, %p5, %p7;
    selp.f32 %fs28, %fx11, %fs28, %p4; selp.f32 %fs30, %fx11, %fs30, %p5;
    add.u32 %r36, %r40, 57; setp.gt.u32 %p4, %r36, %r34; setp.gt.u32 %p5, %r36, %r35;
    @%p8 add.u32 %r37, %r36, %r46; @%p8 setp.le.u32 %p6, %r37, %r34; @%p8 or.pred %p4, %p4, %p6; @%p8 setp.le.u32 %p7, %r37, %r35; @%p8 or.pred %p5, %p5, %p7;
    selp.f32 %fs29, %fx11, %fs29, %p4; selp.f32 %fs31, %fx11, %fs31, %p5;
L_I2W_MAX:
    max.f32 %fx0, %fs0, %fs1; max.f32 %fx1, %fs4, %fs5; max.f32 %fx0, %fx0, %fx1;
    max.f32 %fx1, %fs8, %fs9; max.f32 %fx2, %fs12, %fs13; max.f32 %fx1, %fx1, %fx2; max.f32 %fx0, %fx0, %fx1;
    max.f32 %fx1, %fs16, %fs17; max.f32 %fx2, %fs20, %fs21; max.f32 %fx1, %fx1, %fx2; max.f32 %fx0, %fx0, %fx1;
    max.f32 %fx1, %fs24, %fs25; max.f32 %fx2, %fs28, %fs29; max.f32 %fx1, %fx1, %fx2; max.f32 %fx0, %fx0, %fx1;
    shfl.sync.bfly.b32 %fx1, %fx0, 2, 0x1f, 0xffffffff; max.f32 %fx0, %fx0, %fx1;
    shfl.sync.bfly.b32 %fx1, %fx0, 1, 0x1f, 0xffffffff; max.f32 %fx0, %fx0, %fx1;
    max.f32 %fx2, %fm0, %fx0; sub.rn.f32 %fal0, %fm0, %fx2; mul.rn.f32 %fal0, %fal0, 0f3FB8AA3B; ex2.approx.f32 %fal0, %fal0; mov.f32 %fm0, %fx2;
    max.f32 %fx0, %fs2, %fs3; max.f32 %fx1, %fs6, %fs7; max.f32 %fx0, %fx0, %fx1;
    max.f32 %fx1, %fs10, %fs11; max.f32 %fx2, %fs14, %fs15; max.f32 %fx1, %fx1, %fx2; max.f32 %fx0, %fx0, %fx1;
    max.f32 %fx1, %fs18, %fs19; max.f32 %fx2, %fs22, %fs23; max.f32 %fx1, %fx1, %fx2; max.f32 %fx0, %fx0, %fx1;
    max.f32 %fx1, %fs26, %fs27; max.f32 %fx2, %fs30, %fs31; max.f32 %fx1, %fx1, %fx2; max.f32 %fx0, %fx0, %fx1;
    shfl.sync.bfly.b32 %fx1, %fx0, 2, 0x1f, 0xffffffff; max.f32 %fx0, %fx0, %fx1;
    shfl.sync.bfly.b32 %fx1, %fx0, 1, 0x1f, 0xffffffff; max.f32 %fx0, %fx0, %fx1;
    max.f32 %fx3, %fm1, %fx0; sub.rn.f32 %fal1, %fm1, %fx3; mul.rn.f32 %fal1, %fal1, 0f3FB8AA3B; ex2.approx.f32 %fal1, %fal1; mov.f32 %fm1, %fx3;
    @!%p12 bra L_I2W_EXP_MASK;
    mul.rn.f32 %fx4, %fm0, 0fBFB8AA3B; mul.rn.f32 %fx5, %fm1, 0fBFB8AA3B;
    fma.rn.f32 %fs0, %fs0, 0f3FB8AA3B, %fx4; ex2.approx.f32 %fs0, %fs0;
    fma.rn.f32 %fs1, %fs1, 0f3FB8AA3B, %fx4; ex2.approx.f32 %fs1, %fs1;
    fma.rn.f32 %fs4, %fs4, 0f3FB8AA3B, %fx4; ex2.approx.f32 %fs4, %fs4;
    fma.rn.f32 %fs5, %fs5, 0f3FB8AA3B, %fx4; ex2.approx.f32 %fs5, %fs5;
    fma.rn.f32 %fs8, %fs8, 0f3FB8AA3B, %fx4; ex2.approx.f32 %fs8, %fs8;
    fma.rn.f32 %fs9, %fs9, 0f3FB8AA3B, %fx4; ex2.approx.f32 %fs9, %fs9;
    fma.rn.f32 %fs12, %fs12, 0f3FB8AA3B, %fx4; ex2.approx.f32 %fs12, %fs12;
    fma.rn.f32 %fs13, %fs13, 0f3FB8AA3B, %fx4; ex2.approx.f32 %fs13, %fs13;
    fma.rn.f32 %fs16, %fs16, 0f3FB8AA3B, %fx4; ex2.approx.f32 %fs16, %fs16;
    fma.rn.f32 %fs17, %fs17, 0f3FB8AA3B, %fx4; ex2.approx.f32 %fs17, %fs17;
    fma.rn.f32 %fs20, %fs20, 0f3FB8AA3B, %fx4; ex2.approx.f32 %fs20, %fs20;
    fma.rn.f32 %fs21, %fs21, 0f3FB8AA3B, %fx4; ex2.approx.f32 %fs21, %fs21;
    fma.rn.f32 %fs24, %fs24, 0f3FB8AA3B, %fx4; ex2.approx.f32 %fs24, %fs24;
    fma.rn.f32 %fs25, %fs25, 0f3FB8AA3B, %fx4; ex2.approx.f32 %fs25, %fs25;
    fma.rn.f32 %fs28, %fs28, 0f3FB8AA3B, %fx4; ex2.approx.f32 %fs28, %fs28;
    fma.rn.f32 %fs29, %fs29, 0f3FB8AA3B, %fx4; ex2.approx.f32 %fs29, %fs29;
    fma.rn.f32 %fs2, %fs2, 0f3FB8AA3B, %fx5; ex2.approx.f32 %fs2, %fs2;
    fma.rn.f32 %fs3, %fs3, 0f3FB8AA3B, %fx5; ex2.approx.f32 %fs3, %fs3;
    fma.rn.f32 %fs6, %fs6, 0f3FB8AA3B, %fx5; ex2.approx.f32 %fs6, %fs6;
    fma.rn.f32 %fs7, %fs7, 0f3FB8AA3B, %fx5; ex2.approx.f32 %fs7, %fs7;
    fma.rn.f32 %fs10, %fs10, 0f3FB8AA3B, %fx5; ex2.approx.f32 %fs10, %fs10;
    fma.rn.f32 %fs11, %fs11, 0f3FB8AA3B, %fx5; ex2.approx.f32 %fs11, %fs11;
    fma.rn.f32 %fs14, %fs14, 0f3FB8AA3B, %fx5; ex2.approx.f32 %fs14, %fs14;
    fma.rn.f32 %fs15, %fs15, 0f3FB8AA3B, %fx5; ex2.approx.f32 %fs15, %fs15;
    fma.rn.f32 %fs18, %fs18, 0f3FB8AA3B, %fx5; ex2.approx.f32 %fs18, %fs18;
    fma.rn.f32 %fs19, %fs19, 0f3FB8AA3B, %fx5; ex2.approx.f32 %fs19, %fs19;
    fma.rn.f32 %fs22, %fs22, 0f3FB8AA3B, %fx5; ex2.approx.f32 %fs22, %fs22;
    fma.rn.f32 %fs23, %fs23, 0f3FB8AA3B, %fx5; ex2.approx.f32 %fs23, %fs23;
    fma.rn.f32 %fs26, %fs26, 0f3FB8AA3B, %fx5; ex2.approx.f32 %fs26, %fs26;
    fma.rn.f32 %fs27, %fs27, 0f3FB8AA3B, %fx5; ex2.approx.f32 %fs27, %fs27;
    fma.rn.f32 %fs30, %fs30, 0f3FB8AA3B, %fx5; ex2.approx.f32 %fs30, %fs30;
    fma.rn.f32 %fs31, %fs31, 0f3FB8AA3B, %fx5; ex2.approx.f32 %fs31, %fs31;
    bra L_I2W_EXP_DONE;
L_I2W_EXP_MASK:
    mul.rn.f32 %fx4, %fm0, 0fBFB8AA3B; mul.rn.f32 %fx5, %fm1, 0fBFB8AA3B;
    setp.le.f32 %p6, %fs0, 0fEF9A209B; fma.rn.f32 %fs0,%fs0,0f3FB8AA3B,%fx4; ex2.approx.f32 %fs0, %fs0; selp.f32 %fs0, 0.0, %fs0, %p6;
    setp.le.f32 %p6, %fs1, 0fEF9A209B; fma.rn.f32 %fs1,%fs1,0f3FB8AA3B,%fx4; ex2.approx.f32 %fs1, %fs1; selp.f32 %fs1, 0.0, %fs1, %p6;
    setp.le.f32 %p6, %fs4, 0fEF9A209B; fma.rn.f32 %fs4,%fs4,0f3FB8AA3B,%fx4; ex2.approx.f32 %fs4, %fs4; selp.f32 %fs4, 0.0, %fs4, %p6;
    setp.le.f32 %p6, %fs5, 0fEF9A209B; fma.rn.f32 %fs5,%fs5,0f3FB8AA3B,%fx4; ex2.approx.f32 %fs5, %fs5; selp.f32 %fs5, 0.0, %fs5, %p6;
    setp.le.f32 %p6, %fs8, 0fEF9A209B; fma.rn.f32 %fs8,%fs8,0f3FB8AA3B,%fx4; ex2.approx.f32 %fs8, %fs8; selp.f32 %fs8, 0.0, %fs8, %p6;
    setp.le.f32 %p6, %fs9, 0fEF9A209B; fma.rn.f32 %fs9,%fs9,0f3FB8AA3B,%fx4; ex2.approx.f32 %fs9, %fs9; selp.f32 %fs9, 0.0, %fs9, %p6;
    setp.le.f32 %p6, %fs12, 0fEF9A209B; fma.rn.f32 %fs12,%fs12,0f3FB8AA3B,%fx4; ex2.approx.f32 %fs12, %fs12; selp.f32 %fs12, 0.0, %fs12, %p6;
    setp.le.f32 %p6, %fs13, 0fEF9A209B; fma.rn.f32 %fs13,%fs13,0f3FB8AA3B,%fx4; ex2.approx.f32 %fs13, %fs13; selp.f32 %fs13, 0.0, %fs13, %p6;
    setp.le.f32 %p6, %fs16, 0fEF9A209B; fma.rn.f32 %fs16,%fs16,0f3FB8AA3B,%fx4; ex2.approx.f32 %fs16, %fs16; selp.f32 %fs16, 0.0, %fs16, %p6;
    setp.le.f32 %p6, %fs17, 0fEF9A209B; fma.rn.f32 %fs17,%fs17,0f3FB8AA3B,%fx4; ex2.approx.f32 %fs17, %fs17; selp.f32 %fs17, 0.0, %fs17, %p6;
    setp.le.f32 %p6, %fs20, 0fEF9A209B; fma.rn.f32 %fs20,%fs20,0f3FB8AA3B,%fx4; ex2.approx.f32 %fs20, %fs20; selp.f32 %fs20, 0.0, %fs20, %p6;
    setp.le.f32 %p6, %fs21, 0fEF9A209B; fma.rn.f32 %fs21,%fs21,0f3FB8AA3B,%fx4; ex2.approx.f32 %fs21, %fs21; selp.f32 %fs21, 0.0, %fs21, %p6;
    setp.le.f32 %p6, %fs24, 0fEF9A209B; fma.rn.f32 %fs24,%fs24,0f3FB8AA3B,%fx4; ex2.approx.f32 %fs24, %fs24; selp.f32 %fs24, 0.0, %fs24, %p6;
    setp.le.f32 %p6, %fs25, 0fEF9A209B; fma.rn.f32 %fs25,%fs25,0f3FB8AA3B,%fx4; ex2.approx.f32 %fs25, %fs25; selp.f32 %fs25, 0.0, %fs25, %p6;
    setp.le.f32 %p6, %fs28, 0fEF9A209B; fma.rn.f32 %fs28,%fs28,0f3FB8AA3B,%fx4; ex2.approx.f32 %fs28, %fs28; selp.f32 %fs28, 0.0, %fs28, %p6;
    setp.le.f32 %p6, %fs29, 0fEF9A209B; fma.rn.f32 %fs29,%fs29,0f3FB8AA3B,%fx4; ex2.approx.f32 %fs29, %fs29; selp.f32 %fs29, 0.0, %fs29, %p6;
    setp.le.f32 %p6, %fs2, 0fEF9A209B; fma.rn.f32 %fs2,%fs2,0f3FB8AA3B,%fx5; ex2.approx.f32 %fs2, %fs2; selp.f32 %fs2, 0.0, %fs2, %p6;
    setp.le.f32 %p6, %fs3, 0fEF9A209B; fma.rn.f32 %fs3,%fs3,0f3FB8AA3B,%fx5; ex2.approx.f32 %fs3, %fs3; selp.f32 %fs3, 0.0, %fs3, %p6;
    setp.le.f32 %p6, %fs6, 0fEF9A209B; fma.rn.f32 %fs6,%fs6,0f3FB8AA3B,%fx5; ex2.approx.f32 %fs6, %fs6; selp.f32 %fs6, 0.0, %fs6, %p6;
    setp.le.f32 %p6, %fs7, 0fEF9A209B; fma.rn.f32 %fs7,%fs7,0f3FB8AA3B,%fx5; ex2.approx.f32 %fs7, %fs7; selp.f32 %fs7, 0.0, %fs7, %p6;
    setp.le.f32 %p6, %fs10, 0fEF9A209B; fma.rn.f32 %fs10,%fs10,0f3FB8AA3B,%fx5; ex2.approx.f32 %fs10, %fs10; selp.f32 %fs10, 0.0, %fs10, %p6;
    setp.le.f32 %p6, %fs11, 0fEF9A209B; fma.rn.f32 %fs11,%fs11,0f3FB8AA3B,%fx5; ex2.approx.f32 %fs11, %fs11; selp.f32 %fs11, 0.0, %fs11, %p6;
    setp.le.f32 %p6, %fs14, 0fEF9A209B; fma.rn.f32 %fs14,%fs14,0f3FB8AA3B,%fx5; ex2.approx.f32 %fs14, %fs14; selp.f32 %fs14, 0.0, %fs14, %p6;
    setp.le.f32 %p6, %fs15, 0fEF9A209B; fma.rn.f32 %fs15,%fs15,0f3FB8AA3B,%fx5; ex2.approx.f32 %fs15, %fs15; selp.f32 %fs15, 0.0, %fs15, %p6;
    setp.le.f32 %p6, %fs18, 0fEF9A209B; fma.rn.f32 %fs18,%fs18,0f3FB8AA3B,%fx5; ex2.approx.f32 %fs18, %fs18; selp.f32 %fs18, 0.0, %fs18, %p6;
    setp.le.f32 %p6, %fs19, 0fEF9A209B; fma.rn.f32 %fs19,%fs19,0f3FB8AA3B,%fx5; ex2.approx.f32 %fs19, %fs19; selp.f32 %fs19, 0.0, %fs19, %p6;
    setp.le.f32 %p6, %fs22, 0fEF9A209B; fma.rn.f32 %fs22,%fs22,0f3FB8AA3B,%fx5; ex2.approx.f32 %fs22, %fs22; selp.f32 %fs22, 0.0, %fs22, %p6;
    setp.le.f32 %p6, %fs23, 0fEF9A209B; fma.rn.f32 %fs23,%fs23,0f3FB8AA3B,%fx5; ex2.approx.f32 %fs23, %fs23; selp.f32 %fs23, 0.0, %fs23, %p6;
    setp.le.f32 %p6, %fs26, 0fEF9A209B; fma.rn.f32 %fs26,%fs26,0f3FB8AA3B,%fx5; ex2.approx.f32 %fs26, %fs26; selp.f32 %fs26, 0.0, %fs26, %p6;
    setp.le.f32 %p6, %fs27, 0fEF9A209B; fma.rn.f32 %fs27,%fs27,0f3FB8AA3B,%fx5; ex2.approx.f32 %fs27, %fs27; selp.f32 %fs27, 0.0, %fs27, %p6;
    setp.le.f32 %p6, %fs30, 0fEF9A209B; fma.rn.f32 %fs30,%fs30,0f3FB8AA3B,%fx5; ex2.approx.f32 %fs30, %fs30; selp.f32 %fs30, 0.0, %fs30, %p6;
    setp.le.f32 %p6, %fs31, 0fEF9A209B; fma.rn.f32 %fs31,%fs31,0f3FB8AA3B,%fx5; ex2.approx.f32 %fs31, %fs31; selp.f32 %fs31, 0.0, %fs31, %p6;
L_I2W_EXP_DONE:
    add.rn.f32 %fx0, %fs0, %fs1; add.rn.f32 %fx1, %fs4, %fs5; add.rn.f32 %fx0, %fx0, %fx1;
    add.rn.f32 %fx1, %fs8, %fs9; add.rn.f32 %fx2, %fs12, %fs13; add.rn.f32 %fx1, %fx1, %fx2; add.rn.f32 %fx0, %fx0, %fx1;
    add.rn.f32 %fx1, %fs16, %fs17; add.rn.f32 %fx2, %fs20, %fs21; add.rn.f32 %fx1, %fx1, %fx2; add.rn.f32 %fx0, %fx0, %fx1;
    add.rn.f32 %fx1, %fs24, %fs25; add.rn.f32 %fx2, %fs28, %fs29; add.rn.f32 %fx1, %fx1, %fx2; add.rn.f32 %fx0, %fx0, %fx1;
    shfl.sync.bfly.b32 %fx1, %fx0, 2, 0x1f, 0xffffffff; add.rn.f32 %fx0, %fx0, %fx1;
    shfl.sync.bfly.b32 %fx1, %fx0, 1, 0x1f, 0xffffffff; add.rn.f32 %fx0, %fx0, %fx1;
    fma.rn.f32 %fl0, %fl0, %fal0, %fx0;
    add.rn.f32 %fx0, %fs2, %fs3; add.rn.f32 %fx1, %fs6, %fs7; add.rn.f32 %fx0, %fx0, %fx1;
    add.rn.f32 %fx1, %fs10, %fs11; add.rn.f32 %fx2, %fs14, %fs15; add.rn.f32 %fx1, %fx1, %fx2; add.rn.f32 %fx0, %fx0, %fx1;
    add.rn.f32 %fx1, %fs18, %fs19; add.rn.f32 %fx2, %fs22, %fs23; add.rn.f32 %fx1, %fx1, %fx2; add.rn.f32 %fx0, %fx0, %fx1;
    add.rn.f32 %fx1, %fs26, %fs27; add.rn.f32 %fx2, %fs30, %fs31; add.rn.f32 %fx1, %fx1, %fx2; add.rn.f32 %fx0, %fx0, %fx1;
    shfl.sync.bfly.b32 %fx1, %fx0, 2, 0x1f, 0xffffffff; add.rn.f32 %fx0, %fx0, %fx1;
    shfl.sync.bfly.b32 %fx1, %fx0, 1, 0x1f, 0xffffffff; add.rn.f32 %fx0, %fx0, %fx1;
    fma.rn.f32 %fl1, %fl1, %fal1, %fx0;
    cvt.rn.bf16x2.f32 %pa0, %fs1, %fs0; cvt.rn.bf16x2.f32 %pa1, %fs3, %fs2;
    cvt.rn.bf16x2.f32 %pa2, %fs5, %fs4; cvt.rn.bf16x2.f32 %pa3, %fs7, %fs6;
    cvt.rn.bf16x2.f32 %pa4, %fs9, %fs8; cvt.rn.bf16x2.f32 %pa5, %fs11, %fs10;
    cvt.rn.bf16x2.f32 %pa6, %fs13, %fs12; cvt.rn.bf16x2.f32 %pa7, %fs15, %fs14;
    cvt.rn.bf16x2.f32 %pa8, %fs17, %fs16; cvt.rn.bf16x2.f32 %pa9, %fs19, %fs18;
    cvt.rn.bf16x2.f32 %pa10, %fs21, %fs20; cvt.rn.bf16x2.f32 %pa11, %fs23, %fs22;
    cvt.rn.bf16x2.f32 %pa12, %fs25, %fs24; cvt.rn.bf16x2.f32 %pa13, %fs27, %fs26;
    cvt.rn.bf16x2.f32 %pa14, %fs29, %fs28; cvt.rn.bf16x2.f32 %pa15, %fs31, %fs30;
    mul.rn.f32 %fo0, %fo0, %fal0; mul.rn.f32 %fo1, %fo1, %fal0; mul.rn.f32 %fo2, %fo2, %fal1; mul.rn.f32 %fo3, %fo3, %fal1;
    mul.rn.f32 %fo4, %fo4, %fal0; mul.rn.f32 %fo5, %fo5, %fal0; mul.rn.f32 %fo6, %fo6, %fal1; mul.rn.f32 %fo7, %fo7, %fal1;
    mul.rn.f32 %fo8, %fo8, %fal0; mul.rn.f32 %fo9, %fo9, %fal0; mul.rn.f32 %fo10, %fo10, %fal1; mul.rn.f32 %fo11, %fo11, %fal1;
    mul.rn.f32 %fo12, %fo12, %fal0; mul.rn.f32 %fo13, %fo13, %fal0; mul.rn.f32 %fo14, %fo14, %fal1; mul.rn.f32 %fo15, %fo15, %fal1;
    mul.rn.f32 %fo16, %fo16, %fal0; mul.rn.f32 %fo17, %fo17, %fal0; mul.rn.f32 %fo18, %fo18, %fal1; mul.rn.f32 %fo19, %fo19, %fal1;
    mul.rn.f32 %fo20, %fo20, %fal0; mul.rn.f32 %fo21, %fo21, %fal0; mul.rn.f32 %fo22, %fo22, %fal1; mul.rn.f32 %fo23, %fo23, %fal1;
    mul.rn.f32 %fo24, %fo24, %fal0; mul.rn.f32 %fo25, %fo25, %fal0; mul.rn.f32 %fo26, %fo26, %fal1; mul.rn.f32 %fo27, %fo27, %fal1;
    mul.rn.f32 %fo28, %fo28, %fal0; mul.rn.f32 %fo29, %fo29, %fal0; mul.rn.f32 %fo30, %fo30, %fal1; mul.rn.f32 %fo31, %fo31, %fal1;
    mul.rn.f32 %fo32, %fo32, %fal0; mul.rn.f32 %fo33, %fo33, %fal0; mul.rn.f32 %fo34, %fo34, %fal1; mul.rn.f32 %fo35, %fo35, %fal1;
    mul.rn.f32 %fo36, %fo36, %fal0; mul.rn.f32 %fo37, %fo37, %fal0; mul.rn.f32 %fo38, %fo38, %fal1; mul.rn.f32 %fo39, %fo39, %fal1;
    mul.rn.f32 %fo40, %fo40, %fal0; mul.rn.f32 %fo41, %fo41, %fal0; mul.rn.f32 %fo42, %fo42, %fal1; mul.rn.f32 %fo43, %fo43, %fal1;
    mul.rn.f32 %fo44, %fo44, %fal0; mul.rn.f32 %fo45, %fo45, %fal0; mul.rn.f32 %fo46, %fo46, %fal1; mul.rn.f32 %fo47, %fo47, %fal1;
    mul.rn.f32 %fo48, %fo48, %fal0; mul.rn.f32 %fo49, %fo49, %fal0; mul.rn.f32 %fo50, %fo50, %fal1; mul.rn.f32 %fo51, %fo51, %fal1;
    mul.rn.f32 %fo52, %fo52, %fal0; mul.rn.f32 %fo53, %fo53, %fal0; mul.rn.f32 %fo54, %fo54, %fal1; mul.rn.f32 %fo55, %fo55, %fal1;
    mul.rn.f32 %fo56, %fo56, %fal0; mul.rn.f32 %fo57, %fo57, %fal0; mul.rn.f32 %fo58, %fo58, %fal1; mul.rn.f32 %fo59, %fo59, %fal1;
    mul.rn.f32 %fo60, %fo60, %fal0; mul.rn.f32 %fo61, %fo61, %fal0; mul.rn.f32 %fo62, %fo62, %fal1; mul.rn.f32 %fo63, %fo63, %fal1;
    // 3d. P @ V via 4x WGMMA m64n128k16 (2x N-width, 0-ULP identical to 8x m64n64k16!)
    shl.b32 %r37, %stg, 10; cvt.u64.u32 %rd9, %r37; add.u64 %rd_tb, %rd_vb0, %rd9;
    wgmma.fence.sync.aligned;
    wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%fo0,%fo1,%fo2,%fo3,%fo4,%fo5,%fo6,%fo7,%fo8,%fo9,%fo10,%fo11,%fo12,%fo13,%fo14,%fo15,%fo16,%fo17,%fo18,%fo19,%fo20,%fo21,%fo22,%fo23,%fo24,%fo25,%fo26,%fo27,%fo28,%fo29,%fo30,%fo31,%fo32,%fo33,%fo34,%fo35,%fo36,%fo37,%fo38,%fo39,%fo40,%fo41,%fo42,%fo43,%fo44,%fo45,%fo46,%fo47,%fo48,%fo49,%fo50,%fo51,%fo52,%fo53,%fo54,%fo55,%fo56,%fo57,%fo58,%fo59,%fo60,%fo61,%fo62,%fo63}, {%pa0,%pa1,%pa2,%pa3}, %rd_tb, 1, 1, 1, 1;
    add.u64 %rd_tb2, %rd_tb, 128;
    wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%fo0,%fo1,%fo2,%fo3,%fo4,%fo5,%fo6,%fo7,%fo8,%fo9,%fo10,%fo11,%fo12,%fo13,%fo14,%fo15,%fo16,%fo17,%fo18,%fo19,%fo20,%fo21,%fo22,%fo23,%fo24,%fo25,%fo26,%fo27,%fo28,%fo29,%fo30,%fo31,%fo32,%fo33,%fo34,%fo35,%fo36,%fo37,%fo38,%fo39,%fo40,%fo41,%fo42,%fo43,%fo44,%fo45,%fo46,%fo47,%fo48,%fo49,%fo50,%fo51,%fo52,%fo53,%fo54,%fo55,%fo56,%fo57,%fo58,%fo59,%fo60,%fo61,%fo62,%fo63}, {%pa4,%pa5,%pa6,%pa7}, %rd_tb2, 1, 1, 1, 1;
    add.u64 %rd_tb2, %rd_tb, 256;
    wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%fo0,%fo1,%fo2,%fo3,%fo4,%fo5,%fo6,%fo7,%fo8,%fo9,%fo10,%fo11,%fo12,%fo13,%fo14,%fo15,%fo16,%fo17,%fo18,%fo19,%fo20,%fo21,%fo22,%fo23,%fo24,%fo25,%fo26,%fo27,%fo28,%fo29,%fo30,%fo31,%fo32,%fo33,%fo34,%fo35,%fo36,%fo37,%fo38,%fo39,%fo40,%fo41,%fo42,%fo43,%fo44,%fo45,%fo46,%fo47,%fo48,%fo49,%fo50,%fo51,%fo52,%fo53,%fo54,%fo55,%fo56,%fo57,%fo58,%fo59,%fo60,%fo61,%fo62,%fo63}, {%pa8,%pa9,%pa10,%pa11}, %rd_tb2, 1, 1, 1, 1;
    add.u64 %rd_tb2, %rd_tb, 384;
    wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%fo0,%fo1,%fo2,%fo3,%fo4,%fo5,%fo6,%fo7,%fo8,%fo9,%fo10,%fo11,%fo12,%fo13,%fo14,%fo15,%fo16,%fo17,%fo18,%fo19,%fo20,%fo21,%fo22,%fo23,%fo24,%fo25,%fo26,%fo27,%fo28,%fo29,%fo30,%fo31,%fo32,%fo33,%fo34,%fo35,%fo36,%fo37,%fo38,%fo39,%fo40,%fo41,%fo42,%fo43,%fo44,%fo45,%fo46,%fo47,%fo48,%fo49,%fo50,%fo51,%fo52,%fo53,%fo54,%fo55,%fo56,%fo57,%fo58,%fo59,%fo60,%fo61,%fo62,%fo63}, {%pa12,%pa13,%pa14,%pa15}, %rd_tb2, 1, 1, 1, 1;
    wgmma.commit_group.sync.aligned; wgmma.wait_group.sync.aligned 0;
    bar.sync 0;
    mov.u32 %kv_base, %nxt_base; mov.u32 %dmin_wg, %dmin_nxt; xor.b32 %stg, %stg, 1;
    @%p11 bra L_I2W_KV;

L_I2W_EPI:
    div.rn.f32 %fx0, 1.0, %fl0; div.rn.f32 %fx1, 1.0, %fl1;
    @!%p0 bra L_I2W_E0_DONE;
    ld.global.nc.v2.f32 {%fs0, %fs1}, [%rd_g0 +   0];
    ld.global.nc.v2.f32 {%fs2, %fs3}, [%rd_g0 +  32];
    ld.global.nc.v2.f32 {%fs4, %fs5}, [%rd_g0 +  64];
    ld.global.nc.v2.f32 {%fs6, %fs7}, [%rd_g0 +  96];
    ld.global.nc.v2.f32 {%fs8, %fs9}, [%rd_g0 + 128];
    ld.global.nc.v2.f32 {%fs10, %fs11}, [%rd_g0 + 160];
    ld.global.nc.v2.f32 {%fs12, %fs13}, [%rd_g0 + 192];
    ld.global.nc.v2.f32 {%fs14, %fs15}, [%rd_g0 + 224];
    mul.rn.f32 %fs0, %fs0, 0fBFB8AA3B; ex2.approx.f32 %fs0, %fs0; add.rn.f32 %fs0, %fs0, 1.0; rcp.approx.f32 %fs0, %fs0; mul.rn.f32 %fo0, %fo0, %fx0; mul.rn.f32 %fo0, %fo0, %fs0;
    mul.rn.f32 %fs1, %fs1, 0fBFB8AA3B; ex2.approx.f32 %fs1, %fs1; add.rn.f32 %fs1, %fs1, 1.0; rcp.approx.f32 %fs1, %fs1; mul.rn.f32 %fo1, %fo1, %fx0; mul.rn.f32 %fo1, %fo1, %fs1;
    st.global.v2.f32 [%rd_o0 +   0], {%fo0, %fo1};
    mul.rn.f32 %fs2, %fs2, 0fBFB8AA3B; ex2.approx.f32 %fs2, %fs2; add.rn.f32 %fs2, %fs2, 1.0; rcp.approx.f32 %fs2, %fs2; mul.rn.f32 %fo4, %fo4, %fx0; mul.rn.f32 %fo4, %fo4, %fs2;
    mul.rn.f32 %fs3, %fs3, 0fBFB8AA3B; ex2.approx.f32 %fs3, %fs3; add.rn.f32 %fs3, %fs3, 1.0; rcp.approx.f32 %fs3, %fs3; mul.rn.f32 %fo5, %fo5, %fx0; mul.rn.f32 %fo5, %fo5, %fs3;
    st.global.v2.f32 [%rd_o0 +  32], {%fo4, %fo5};
    mul.rn.f32 %fs4, %fs4, 0fBFB8AA3B; ex2.approx.f32 %fs4, %fs4; add.rn.f32 %fs4, %fs4, 1.0; rcp.approx.f32 %fs4, %fs4; mul.rn.f32 %fo8, %fo8, %fx0; mul.rn.f32 %fo8, %fo8, %fs4;
    mul.rn.f32 %fs5, %fs5, 0fBFB8AA3B; ex2.approx.f32 %fs5, %fs5; add.rn.f32 %fs5, %fs5, 1.0; rcp.approx.f32 %fs5, %fs5; mul.rn.f32 %fo9, %fo9, %fx0; mul.rn.f32 %fo9, %fo9, %fs5;
    st.global.v2.f32 [%rd_o0 +  64], {%fo8, %fo9};
    mul.rn.f32 %fs6, %fs6, 0fBFB8AA3B; ex2.approx.f32 %fs6, %fs6; add.rn.f32 %fs6, %fs6, 1.0; rcp.approx.f32 %fs6, %fs6; mul.rn.f32 %fo12, %fo12, %fx0; mul.rn.f32 %fo12, %fo12, %fs6;
    mul.rn.f32 %fs7, %fs7, 0fBFB8AA3B; ex2.approx.f32 %fs7, %fs7; add.rn.f32 %fs7, %fs7, 1.0; rcp.approx.f32 %fs7, %fs7; mul.rn.f32 %fo13, %fo13, %fx0; mul.rn.f32 %fo13, %fo13, %fs7;
    st.global.v2.f32 [%rd_o0 +  96], {%fo12, %fo13};
    mul.rn.f32 %fs8, %fs8, 0fBFB8AA3B; ex2.approx.f32 %fs8, %fs8; add.rn.f32 %fs8, %fs8, 1.0; rcp.approx.f32 %fs8, %fs8; mul.rn.f32 %fo16, %fo16, %fx0; mul.rn.f32 %fo16, %fo16, %fs8;
    mul.rn.f32 %fs9, %fs9, 0fBFB8AA3B; ex2.approx.f32 %fs9, %fs9; add.rn.f32 %fs9, %fs9, 1.0; rcp.approx.f32 %fs9, %fs9; mul.rn.f32 %fo17, %fo17, %fx0; mul.rn.f32 %fo17, %fo17, %fs9;
    st.global.v2.f32 [%rd_o0 + 128], {%fo16, %fo17};
    mul.rn.f32 %fs10, %fs10, 0fBFB8AA3B; ex2.approx.f32 %fs10, %fs10; add.rn.f32 %fs10, %fs10, 1.0; rcp.approx.f32 %fs10, %fs10; mul.rn.f32 %fo20, %fo20, %fx0; mul.rn.f32 %fo20, %fo20, %fs10;
    mul.rn.f32 %fs11, %fs11, 0fBFB8AA3B; ex2.approx.f32 %fs11, %fs11; add.rn.f32 %fs11, %fs11, 1.0; rcp.approx.f32 %fs11, %fs11; mul.rn.f32 %fo21, %fo21, %fx0; mul.rn.f32 %fo21, %fo21, %fs11;
    st.global.v2.f32 [%rd_o0 + 160], {%fo20, %fo21};
    mul.rn.f32 %fs12, %fs12, 0fBFB8AA3B; ex2.approx.f32 %fs12, %fs12; add.rn.f32 %fs12, %fs12, 1.0; rcp.approx.f32 %fs12, %fs12; mul.rn.f32 %fo24, %fo24, %fx0; mul.rn.f32 %fo24, %fo24, %fs12;
    mul.rn.f32 %fs13, %fs13, 0fBFB8AA3B; ex2.approx.f32 %fs13, %fs13; add.rn.f32 %fs13, %fs13, 1.0; rcp.approx.f32 %fs13, %fs13; mul.rn.f32 %fo25, %fo25, %fx0; mul.rn.f32 %fo25, %fo25, %fs13;
    st.global.v2.f32 [%rd_o0 + 192], {%fo24, %fo25};
    mul.rn.f32 %fs14, %fs14, 0fBFB8AA3B; ex2.approx.f32 %fs14, %fs14; add.rn.f32 %fs14, %fs14, 1.0; rcp.approx.f32 %fs14, %fs14; mul.rn.f32 %fo28, %fo28, %fx0; mul.rn.f32 %fo28, %fo28, %fs14;
    mul.rn.f32 %fs15, %fs15, 0fBFB8AA3B; ex2.approx.f32 %fs15, %fs15; add.rn.f32 %fs15, %fs15, 1.0; rcp.approx.f32 %fs15, %fs15; mul.rn.f32 %fo29, %fo29, %fx0; mul.rn.f32 %fo29, %fo29, %fs15;
    st.global.v2.f32 [%rd_o0 + 224], {%fo28, %fo29};
    ld.global.nc.v2.f32 {%fs0, %fs1}, [%rd_g0 + 256];
    ld.global.nc.v2.f32 {%fs2, %fs3}, [%rd_g0 + 288];
    ld.global.nc.v2.f32 {%fs4, %fs5}, [%rd_g0 + 320];
    ld.global.nc.v2.f32 {%fs6, %fs7}, [%rd_g0 + 352];
    ld.global.nc.v2.f32 {%fs8, %fs9}, [%rd_g0 + 384];
    ld.global.nc.v2.f32 {%fs10, %fs11}, [%rd_g0 + 416];
    ld.global.nc.v2.f32 {%fs12, %fs13}, [%rd_g0 + 448];
    ld.global.nc.v2.f32 {%fs14, %fs15}, [%rd_g0 + 480];
    mul.rn.f32 %fs0, %fs0, 0fBFB8AA3B; ex2.approx.f32 %fs0, %fs0; add.rn.f32 %fs0, %fs0, 1.0; rcp.approx.f32 %fs0, %fs0; mul.rn.f32 %fo32, %fo32, %fx0; mul.rn.f32 %fo32, %fo32, %fs0;
    mul.rn.f32 %fs1, %fs1, 0fBFB8AA3B; ex2.approx.f32 %fs1, %fs1; add.rn.f32 %fs1, %fs1, 1.0; rcp.approx.f32 %fs1, %fs1; mul.rn.f32 %fo33, %fo33, %fx0; mul.rn.f32 %fo33, %fo33, %fs1;
    st.global.v2.f32 [%rd_o0 + 256], {%fo32, %fo33};
    mul.rn.f32 %fs2, %fs2, 0fBFB8AA3B; ex2.approx.f32 %fs2, %fs2; add.rn.f32 %fs2, %fs2, 1.0; rcp.approx.f32 %fs2, %fs2; mul.rn.f32 %fo36, %fo36, %fx0; mul.rn.f32 %fo36, %fo36, %fs2;
    mul.rn.f32 %fs3, %fs3, 0fBFB8AA3B; ex2.approx.f32 %fs3, %fs3; add.rn.f32 %fs3, %fs3, 1.0; rcp.approx.f32 %fs3, %fs3; mul.rn.f32 %fo37, %fo37, %fx0; mul.rn.f32 %fo37, %fo37, %fs3;
    st.global.v2.f32 [%rd_o0 + 288], {%fo36, %fo37};
    mul.rn.f32 %fs4, %fs4, 0fBFB8AA3B; ex2.approx.f32 %fs4, %fs4; add.rn.f32 %fs4, %fs4, 1.0; rcp.approx.f32 %fs4, %fs4; mul.rn.f32 %fo40, %fo40, %fx0; mul.rn.f32 %fo40, %fo40, %fs4;
    mul.rn.f32 %fs5, %fs5, 0fBFB8AA3B; ex2.approx.f32 %fs5, %fs5; add.rn.f32 %fs5, %fs5, 1.0; rcp.approx.f32 %fs5, %fs5; mul.rn.f32 %fo41, %fo41, %fx0; mul.rn.f32 %fo41, %fo41, %fs5;
    st.global.v2.f32 [%rd_o0 + 320], {%fo40, %fo41};
    mul.rn.f32 %fs6, %fs6, 0fBFB8AA3B; ex2.approx.f32 %fs6, %fs6; add.rn.f32 %fs6, %fs6, 1.0; rcp.approx.f32 %fs6, %fs6; mul.rn.f32 %fo44, %fo44, %fx0; mul.rn.f32 %fo44, %fo44, %fs6;
    mul.rn.f32 %fs7, %fs7, 0fBFB8AA3B; ex2.approx.f32 %fs7, %fs7; add.rn.f32 %fs7, %fs7, 1.0; rcp.approx.f32 %fs7, %fs7; mul.rn.f32 %fo45, %fo45, %fx0; mul.rn.f32 %fo45, %fo45, %fs7;
    st.global.v2.f32 [%rd_o0 + 352], {%fo44, %fo45};
    mul.rn.f32 %fs8, %fs8, 0fBFB8AA3B; ex2.approx.f32 %fs8, %fs8; add.rn.f32 %fs8, %fs8, 1.0; rcp.approx.f32 %fs8, %fs8; mul.rn.f32 %fo48, %fo48, %fx0; mul.rn.f32 %fo48, %fo48, %fs8;
    mul.rn.f32 %fs9, %fs9, 0fBFB8AA3B; ex2.approx.f32 %fs9, %fs9; add.rn.f32 %fs9, %fs9, 1.0; rcp.approx.f32 %fs9, %fs9; mul.rn.f32 %fo49, %fo49, %fx0; mul.rn.f32 %fo49, %fo49, %fs9;
    st.global.v2.f32 [%rd_o0 + 384], {%fo48, %fo49};
    mul.rn.f32 %fs10, %fs10, 0fBFB8AA3B; ex2.approx.f32 %fs10, %fs10; add.rn.f32 %fs10, %fs10, 1.0; rcp.approx.f32 %fs10, %fs10; mul.rn.f32 %fo52, %fo52, %fx0; mul.rn.f32 %fo52, %fo52, %fs10;
    mul.rn.f32 %fs11, %fs11, 0fBFB8AA3B; ex2.approx.f32 %fs11, %fs11; add.rn.f32 %fs11, %fs11, 1.0; rcp.approx.f32 %fs11, %fs11; mul.rn.f32 %fo53, %fo53, %fx0; mul.rn.f32 %fo53, %fo53, %fs11;
    st.global.v2.f32 [%rd_o0 + 416], {%fo52, %fo53};
    mul.rn.f32 %fs12, %fs12, 0fBFB8AA3B; ex2.approx.f32 %fs12, %fs12; add.rn.f32 %fs12, %fs12, 1.0; rcp.approx.f32 %fs12, %fs12; mul.rn.f32 %fo56, %fo56, %fx0; mul.rn.f32 %fo56, %fo56, %fs12;
    mul.rn.f32 %fs13, %fs13, 0fBFB8AA3B; ex2.approx.f32 %fs13, %fs13; add.rn.f32 %fs13, %fs13, 1.0; rcp.approx.f32 %fs13, %fs13; mul.rn.f32 %fo57, %fo57, %fx0; mul.rn.f32 %fo57, %fo57, %fs13;
    st.global.v2.f32 [%rd_o0 + 448], {%fo56, %fo57};
    mul.rn.f32 %fs14, %fs14, 0fBFB8AA3B; ex2.approx.f32 %fs14, %fs14; add.rn.f32 %fs14, %fs14, 1.0; rcp.approx.f32 %fs14, %fs14; mul.rn.f32 %fo60, %fo60, %fx0; mul.rn.f32 %fo60, %fo60, %fs14;
    mul.rn.f32 %fs15, %fs15, 0fBFB8AA3B; ex2.approx.f32 %fs15, %fs15; add.rn.f32 %fs15, %fs15, 1.0; rcp.approx.f32 %fs15, %fs15; mul.rn.f32 %fo61, %fo61, %fx0; mul.rn.f32 %fo61, %fo61, %fs15;
    st.global.v2.f32 [%rd_o0 + 480], {%fo60, %fo61};
L_I2W_E0_DONE:
    @!%p1 bra L_I2W_E1_DONE;
    ld.global.nc.v2.f32 {%fs0, %fs1}, [%rd_g1 +   0];
    ld.global.nc.v2.f32 {%fs2, %fs3}, [%rd_g1 +  32];
    ld.global.nc.v2.f32 {%fs4, %fs5}, [%rd_g1 +  64];
    ld.global.nc.v2.f32 {%fs6, %fs7}, [%rd_g1 +  96];
    ld.global.nc.v2.f32 {%fs8, %fs9}, [%rd_g1 + 128];
    ld.global.nc.v2.f32 {%fs10, %fs11}, [%rd_g1 + 160];
    ld.global.nc.v2.f32 {%fs12, %fs13}, [%rd_g1 + 192];
    ld.global.nc.v2.f32 {%fs14, %fs15}, [%rd_g1 + 224];
    mul.rn.f32 %fs0, %fs0, 0fBFB8AA3B; ex2.approx.f32 %fs0, %fs0; add.rn.f32 %fs0, %fs0, 1.0; rcp.approx.f32 %fs0, %fs0; mul.rn.f32 %fo2, %fo2, %fx1; mul.rn.f32 %fo2, %fo2, %fs0;
    mul.rn.f32 %fs1, %fs1, 0fBFB8AA3B; ex2.approx.f32 %fs1, %fs1; add.rn.f32 %fs1, %fs1, 1.0; rcp.approx.f32 %fs1, %fs1; mul.rn.f32 %fo3, %fo3, %fx1; mul.rn.f32 %fo3, %fo3, %fs1;
    st.global.v2.f32 [%rd_o1 +   0], {%fo2, %fo3};
    mul.rn.f32 %fs2, %fs2, 0fBFB8AA3B; ex2.approx.f32 %fs2, %fs2; add.rn.f32 %fs2, %fs2, 1.0; rcp.approx.f32 %fs2, %fs2; mul.rn.f32 %fo6, %fo6, %fx1; mul.rn.f32 %fo6, %fo6, %fs2;
    mul.rn.f32 %fs3, %fs3, 0fBFB8AA3B; ex2.approx.f32 %fs3, %fs3; add.rn.f32 %fs3, %fs3, 1.0; rcp.approx.f32 %fs3, %fs3; mul.rn.f32 %fo7, %fo7, %fx1; mul.rn.f32 %fo7, %fo7, %fs3;
    st.global.v2.f32 [%rd_o1 +  32], {%fo6, %fo7};
    mul.rn.f32 %fs4, %fs4, 0fBFB8AA3B; ex2.approx.f32 %fs4, %fs4; add.rn.f32 %fs4, %fs4, 1.0; rcp.approx.f32 %fs4, %fs4; mul.rn.f32 %fo10, %fo10, %fx1; mul.rn.f32 %fo10, %fo10, %fs4;
    mul.rn.f32 %fs5, %fs5, 0fBFB8AA3B; ex2.approx.f32 %fs5, %fs5; add.rn.f32 %fs5, %fs5, 1.0; rcp.approx.f32 %fs5, %fs5; mul.rn.f32 %fo11, %fo11, %fx1; mul.rn.f32 %fo11, %fo11, %fs5;
    st.global.v2.f32 [%rd_o1 +  64], {%fo10, %fo11};
    mul.rn.f32 %fs6, %fs6, 0fBFB8AA3B; ex2.approx.f32 %fs6, %fs6; add.rn.f32 %fs6, %fs6, 1.0; rcp.approx.f32 %fs6, %fs6; mul.rn.f32 %fo14, %fo14, %fx1; mul.rn.f32 %fo14, %fo14, %fs6;
    mul.rn.f32 %fs7, %fs7, 0fBFB8AA3B; ex2.approx.f32 %fs7, %fs7; add.rn.f32 %fs7, %fs7, 1.0; rcp.approx.f32 %fs7, %fs7; mul.rn.f32 %fo15, %fo15, %fx1; mul.rn.f32 %fo15, %fo15, %fs7;
    st.global.v2.f32 [%rd_o1 +  96], {%fo14, %fo15};
    mul.rn.f32 %fs8, %fs8, 0fBFB8AA3B; ex2.approx.f32 %fs8, %fs8; add.rn.f32 %fs8, %fs8, 1.0; rcp.approx.f32 %fs8, %fs8; mul.rn.f32 %fo18, %fo18, %fx1; mul.rn.f32 %fo18, %fo18, %fs8;
    mul.rn.f32 %fs9, %fs9, 0fBFB8AA3B; ex2.approx.f32 %fs9, %fs9; add.rn.f32 %fs9, %fs9, 1.0; rcp.approx.f32 %fs9, %fs9; mul.rn.f32 %fo19, %fo19, %fx1; mul.rn.f32 %fo19, %fo19, %fs9;
    st.global.v2.f32 [%rd_o1 + 128], {%fo18, %fo19};
    mul.rn.f32 %fs10, %fs10, 0fBFB8AA3B; ex2.approx.f32 %fs10, %fs10; add.rn.f32 %fs10, %fs10, 1.0; rcp.approx.f32 %fs10, %fs10; mul.rn.f32 %fo22, %fo22, %fx1; mul.rn.f32 %fo22, %fo22, %fs10;
    mul.rn.f32 %fs11, %fs11, 0fBFB8AA3B; ex2.approx.f32 %fs11, %fs11; add.rn.f32 %fs11, %fs11, 1.0; rcp.approx.f32 %fs11, %fs11; mul.rn.f32 %fo23, %fo23, %fx1; mul.rn.f32 %fo23, %fo23, %fs11;
    st.global.v2.f32 [%rd_o1 + 160], {%fo22, %fo23};
    mul.rn.f32 %fs12, %fs12, 0fBFB8AA3B; ex2.approx.f32 %fs12, %fs12; add.rn.f32 %fs12, %fs12, 1.0; rcp.approx.f32 %fs12, %fs12; mul.rn.f32 %fo26, %fo26, %fx1; mul.rn.f32 %fo26, %fo26, %fs12;
    mul.rn.f32 %fs13, %fs13, 0fBFB8AA3B; ex2.approx.f32 %fs13, %fs13; add.rn.f32 %fs13, %fs13, 1.0; rcp.approx.f32 %fs13, %fs13; mul.rn.f32 %fo27, %fo27, %fx1; mul.rn.f32 %fo27, %fo27, %fs13;
    st.global.v2.f32 [%rd_o1 + 192], {%fo26, %fo27};
    mul.rn.f32 %fs14, %fs14, 0fBFB8AA3B; ex2.approx.f32 %fs14, %fs14; add.rn.f32 %fs14, %fs14, 1.0; rcp.approx.f32 %fs14, %fs14; mul.rn.f32 %fo30, %fo30, %fx1; mul.rn.f32 %fo30, %fo30, %fs14;
    mul.rn.f32 %fs15, %fs15, 0fBFB8AA3B; ex2.approx.f32 %fs15, %fs15; add.rn.f32 %fs15, %fs15, 1.0; rcp.approx.f32 %fs15, %fs15; mul.rn.f32 %fo31, %fo31, %fx1; mul.rn.f32 %fo31, %fo31, %fs15;
    st.global.v2.f32 [%rd_o1 + 224], {%fo30, %fo31};
    ld.global.nc.v2.f32 {%fs0, %fs1}, [%rd_g1 + 256];
    ld.global.nc.v2.f32 {%fs2, %fs3}, [%rd_g1 + 288];
    ld.global.nc.v2.f32 {%fs4, %fs5}, [%rd_g1 + 320];
    ld.global.nc.v2.f32 {%fs6, %fs7}, [%rd_g1 + 352];
    ld.global.nc.v2.f32 {%fs8, %fs9}, [%rd_g1 + 384];
    ld.global.nc.v2.f32 {%fs10, %fs11}, [%rd_g1 + 416];
    ld.global.nc.v2.f32 {%fs12, %fs13}, [%rd_g1 + 448];
    ld.global.nc.v2.f32 {%fs14, %fs15}, [%rd_g1 + 480];
    mul.rn.f32 %fs0, %fs0, 0fBFB8AA3B; ex2.approx.f32 %fs0, %fs0; add.rn.f32 %fs0, %fs0, 1.0; rcp.approx.f32 %fs0, %fs0; mul.rn.f32 %fo34, %fo34, %fx1; mul.rn.f32 %fo34, %fo34, %fs0;
    mul.rn.f32 %fs1, %fs1, 0fBFB8AA3B; ex2.approx.f32 %fs1, %fs1; add.rn.f32 %fs1, %fs1, 1.0; rcp.approx.f32 %fs1, %fs1; mul.rn.f32 %fo35, %fo35, %fx1; mul.rn.f32 %fo35, %fo35, %fs1;
    st.global.v2.f32 [%rd_o1 + 256], {%fo34, %fo35};
    mul.rn.f32 %fs2, %fs2, 0fBFB8AA3B; ex2.approx.f32 %fs2, %fs2; add.rn.f32 %fs2, %fs2, 1.0; rcp.approx.f32 %fs2, %fs2; mul.rn.f32 %fo38, %fo38, %fx1; mul.rn.f32 %fo38, %fo38, %fs2;
    mul.rn.f32 %fs3, %fs3, 0fBFB8AA3B; ex2.approx.f32 %fs3, %fs3; add.rn.f32 %fs3, %fs3, 1.0; rcp.approx.f32 %fs3, %fs3; mul.rn.f32 %fo39, %fo39, %fx1; mul.rn.f32 %fo39, %fo39, %fs3;
    st.global.v2.f32 [%rd_o1 + 288], {%fo38, %fo39};
    mul.rn.f32 %fs4, %fs4, 0fBFB8AA3B; ex2.approx.f32 %fs4, %fs4; add.rn.f32 %fs4, %fs4, 1.0; rcp.approx.f32 %fs4, %fs4; mul.rn.f32 %fo42, %fo42, %fx1; mul.rn.f32 %fo42, %fo42, %fs4;
    mul.rn.f32 %fs5, %fs5, 0fBFB8AA3B; ex2.approx.f32 %fs5, %fs5; add.rn.f32 %fs5, %fs5, 1.0; rcp.approx.f32 %fs5, %fs5; mul.rn.f32 %fo43, %fo43, %fx1; mul.rn.f32 %fo43, %fo43, %fs5;
    st.global.v2.f32 [%rd_o1 + 320], {%fo42, %fo43};
    mul.rn.f32 %fs6, %fs6, 0fBFB8AA3B; ex2.approx.f32 %fs6, %fs6; add.rn.f32 %fs6, %fs6, 1.0; rcp.approx.f32 %fs6, %fs6; mul.rn.f32 %fo46, %fo46, %fx1; mul.rn.f32 %fo46, %fo46, %fs6;
    mul.rn.f32 %fs7, %fs7, 0fBFB8AA3B; ex2.approx.f32 %fs7, %fs7; add.rn.f32 %fs7, %fs7, 1.0; rcp.approx.f32 %fs7, %fs7; mul.rn.f32 %fo47, %fo47, %fx1; mul.rn.f32 %fo47, %fo47, %fs7;
    st.global.v2.f32 [%rd_o1 + 352], {%fo46, %fo47};
    mul.rn.f32 %fs8, %fs8, 0fBFB8AA3B; ex2.approx.f32 %fs8, %fs8; add.rn.f32 %fs8, %fs8, 1.0; rcp.approx.f32 %fs8, %fs8; mul.rn.f32 %fo50, %fo50, %fx1; mul.rn.f32 %fo50, %fo50, %fs8;
    mul.rn.f32 %fs9, %fs9, 0fBFB8AA3B; ex2.approx.f32 %fs9, %fs9; add.rn.f32 %fs9, %fs9, 1.0; rcp.approx.f32 %fs9, %fs9; mul.rn.f32 %fo51, %fo51, %fx1; mul.rn.f32 %fo51, %fo51, %fs9;
    st.global.v2.f32 [%rd_o1 + 384], {%fo50, %fo51};
    mul.rn.f32 %fs10, %fs10, 0fBFB8AA3B; ex2.approx.f32 %fs10, %fs10; add.rn.f32 %fs10, %fs10, 1.0; rcp.approx.f32 %fs10, %fs10; mul.rn.f32 %fo54, %fo54, %fx1; mul.rn.f32 %fo54, %fo54, %fs10;
    mul.rn.f32 %fs11, %fs11, 0fBFB8AA3B; ex2.approx.f32 %fs11, %fs11; add.rn.f32 %fs11, %fs11, 1.0; rcp.approx.f32 %fs11, %fs11; mul.rn.f32 %fo55, %fo55, %fx1; mul.rn.f32 %fo55, %fo55, %fs11;
    st.global.v2.f32 [%rd_o1 + 416], {%fo54, %fo55};
    mul.rn.f32 %fs12, %fs12, 0fBFB8AA3B; ex2.approx.f32 %fs12, %fs12; add.rn.f32 %fs12, %fs12, 1.0; rcp.approx.f32 %fs12, %fs12; mul.rn.f32 %fo58, %fo58, %fx1; mul.rn.f32 %fo58, %fo58, %fs12;
    mul.rn.f32 %fs13, %fs13, 0fBFB8AA3B; ex2.approx.f32 %fs13, %fs13; add.rn.f32 %fs13, %fs13, 1.0; rcp.approx.f32 %fs13, %fs13; mul.rn.f32 %fo59, %fo59, %fx1; mul.rn.f32 %fo59, %fo59, %fs13;
    st.global.v2.f32 [%rd_o1 + 448], {%fo58, %fo59};
    mul.rn.f32 %fs14, %fs14, 0fBFB8AA3B; ex2.approx.f32 %fs14, %fs14; add.rn.f32 %fs14, %fs14, 1.0; rcp.approx.f32 %fs14, %fs14; mul.rn.f32 %fo62, %fo62, %fx1; mul.rn.f32 %fo62, %fo62, %fs14;
    mul.rn.f32 %fs15, %fs15, 0fBFB8AA3B; ex2.approx.f32 %fs15, %fs15; add.rn.f32 %fs15, %fs15, 1.0; rcp.approx.f32 %fs15, %fs15; mul.rn.f32 %fo63, %fo63, %fx1; mul.rn.f32 %fo63, %fo63, %fs15;
    st.global.v2.f32 [%rd_o1 + 480], {%fo62, %fo63};
L_I2W_E1_DONE:
L_I2W_RET:
    ret;
}

// 4. q_blocks_i2_gqa_rel_sink_dec_4w
//    1-launch 4-warp (128t) fused Split-KV (sk=4) BKV=16 2-stage cp.async.cg + mma.m16n8k16 + SMEM merge + sigmoid gate.
//    Grid: (nkv, M, 1), Block: (128, 1, 1), Dynamic SMEM = 73,728 B (72 KiB -> 3 CTAs/SM = 12 warps/SM).
//    Zero global partial traffic, zero merge launch, 0-ULP bit-identical to dec_tc_async(sk=4) + merge_sk(sk=4).
.visible .entry q_blocks_i2_gqa_rel_sink_dec_4w(
    .param .u64 p_q, .param .u64 p_r, .param .u64 p_gate, .param .u64 p_sinks, .param .u64 p_rel_proj_t,
    .param .u64 p_k_cache, .param .u64 p_v_cache, .param .u64 p_out, .param .u64 p_meta,
    .param .u32 p_nq, .param .u32 p_nkv, .param .u32 p_window, .param .u32 p_rel_extent,
    .param .u64 p_kv_stride, .param .u32 p_batched, .param .u32 p_pos_off
)
.maxntid 128, 1, 1
{
    .reg .pred %p<12>;
    .reg .u32 %tx, %warp, %lane, %gid, %tid4, %hkv, %m, %sk_id, %sk, %nq, %nkv, %gqa, %win, %rel_ext, %bat, %pos_off;
    .reg .u32 %sid, %pos, %kv_end, %t_start, %tot, %per, %t0, %t1, %kv_base, %nxt_base, %stg, %nstg;
    .reg .u32 %r<32>, %sdyn, %sq_base, %sk_base, %sv_base, %srp_base, %sk0, %srp0, %sptr, %s_cur, %s_nxt, %sz;
    .reg .u64 %pq, %pr, %pg, %psk, %prpt, %pkc, %pvc, %pout, %pmeta, %kv_stride;
    .reg .u64 %slot_off, %kbase, %vbase, %kv_row_b, %addr, %off, %src0, %src1;
    .reg .b32 %ra0, %ra1, %ra2, %ra3, %a0, %a1, %a2, %a3, %b0, %b1, %b2, %b3, %pa0, %pa1, %pa2, %pa3;
    .reg .f32 %o<64>, %s0_<4>, %s1_<4>, %f<12>;
    .reg .f32 %m0, %m1, %l0, %l1, %mn0, %mn1, %al0, %al1, %df;
    .reg .f32 %mmax, %ltot, %ms, %ls, %w, %t0f, %t1f, %t2f, %t3f, %g0, %g1, %g2, %g3;

    ld.param.u64 %pq, [p_q]; ld.param.u64 %pr, [p_r]; ld.param.u64 %pg, [p_gate]; ld.param.u64 %psk, [p_sinks]; ld.param.u64 %prpt, [p_rel_proj_t];
    ld.param.u64 %pkc, [p_k_cache]; ld.param.u64 %pvc, [p_v_cache]; ld.param.u64 %pout, [p_out]; ld.param.u64 %pmeta, [p_meta];
    ld.param.u32 %nq, [p_nq]; ld.param.u32 %nkv, [p_nkv]; ld.param.u32 %win, [p_window]; ld.param.u32 %rel_ext, [p_rel_extent];
    ld.param.u64 %kv_stride, [p_kv_stride]; ld.param.u32 %bat, [p_batched]; ld.param.u32 %pos_off, [p_pos_off];

    mov.u32 %tx, %tid.x; shr.u32 %warp, %tx, 5; and.b32 %lane, %tx, 31;
    shr.u32 %gid, %lane, 2; and.b32 %tid4, %lane, 3;
    mov.u32 %hkv, %ctaid.x; mov.u32 %m, %ctaid.y; mov.u32 %sk_id, %warp; mov.u32 %sk, 4;
    div.u32 %gqa, %nq, %nkv;
    setp.ne.u32 %p0, %bat, 0; @%p0 bra L_D4W_BAT;
    mov.u32 %sid, 0; ld.global.u32 %pos, [%pmeta]; add.u32 %pos, %pos, %m; bra L_D4W_META;
L_D4W_BAT:
    mul.wide.u32 %off, %m, 4; add.u64 %addr, %pmeta, %off; ld.global.nc.u32 %sid, [%addr];
    cvt.u64.u32 %off, %pos_off; add.u64 %addr, %addr, %off; ld.global.nc.u32 %pos, [%addr];
L_D4W_META:
    // Dynamic SMEM layout (73,728 B = 72 KiB):
    //   s_q  :     0 ..  4096 (shared by all 4 warps)
    //   s_k  :  4096 + warp * 8192 (4 x 8192 = 32768 B)
    //   s_v  : 36864 + warp * 8192 (4 x 8192 = 32768 B)
    //   s_rp : 69632 + warp * 1024 (4 x 1024 =  4096 B)
    mov.u32 %sdyn, s_dyn;
    mov.u32 %sq_base, %sdyn;
    add.u32 %sk0, %sdyn, 4096; shl.b32 %r0, %warp, 13; add.u32 %sk_base, %sk0, %r0;
    add.u32 %sv_base, %sdyn, 36864; add.u32 %sv_base, %sv_base, %r0;
    add.u32 %srp0, %sdyn, 69632; shl.b32 %r0, %warp, 10; add.u32 %srp_base, %srp0, %r0;

    // 1. Collaboratively load Q[gqa, 128] * (1/sqrt(128)) -> s_q[4096] (128 threads = 16 rows x 8 cols in 1 shot!)
    mul.lo.u32 %r20, %hkv, %gqa; // hq_base
    shr.u32 %r3, %tx, 3; // row in 0..15
    and.b32 %r1, %tx, 7; // col8 in 0..7
    and.b32 %r4, %r3, 7; xor.b32 %r4, %r1, %r4;
    shl.b32 %r5, %r3, 7; shl.b32 %r4, %r4, 4; add.u32 %r5, %r5, %r4; add.u32 %sptr, %sq_base, %r5;
    setp.lt.u32 %p1, %r3, %gqa;
    mov.b32 %a0, 0; mov.b32 %a1, 0; mov.b32 %a2, 0; mov.b32 %a3, 0;
    mov.b32 %b0, 0; mov.b32 %b1, 0; mov.b32 %b2, 0; mov.b32 %b3, 0;
    @!%p1 bra L_D4W_LDQ_ST;
    add.u32 %r6, %r20, %r3; mul.lo.u32 %r7, %m, %nq; add.u32 %r7, %r7, %r6;
    shl.b32 %r7, %r7, 7; shl.b32 %r8, %r1, 3; add.u32 %r7, %r7, %r8;
    mul.wide.u32 %off, %r7, 4; add.u64 %addr, %pq, %off;
    ld.global.nc.v4.f32 {%f0, %f1, %f2, %f3}, [%addr +   0];
    ld.global.nc.v4.f32 {%f4, %f5, %f6, %f7}, [%addr +  16];
    mul.rn.f32 %f0, %f0, 0f3DB504F3; mul.rn.f32 %f1, %f1, 0f3DB504F3; mul.rn.f32 %f2, %f2, 0f3DB504F3; mul.rn.f32 %f3, %f3, 0f3DB504F3;
    mul.rn.f32 %f4, %f4, 0f3DB504F3; mul.rn.f32 %f5, %f5, 0f3DB504F3; mul.rn.f32 %f6, %f6, 0f3DB504F3; mul.rn.f32 %f7, %f7, 0f3DB504F3;
    cvt.rn.bf16x2.f32 %a0, %f1, %f0; cvt.rn.bf16x2.f32 %a1, %f3, %f2; cvt.rn.bf16x2.f32 %a2, %f5, %f4; cvt.rn.bf16x2.f32 %a3, %f7, %f6;
    ld.global.nc.v4.f32 {%f0, %f1, %f2, %f3}, [%addr + 256];
    ld.global.nc.v4.f32 {%f4, %f5, %f6, %f7}, [%addr + 272];
    mul.rn.f32 %f0, %f0, 0f3DB504F3; mul.rn.f32 %f1, %f1, 0f3DB504F3; mul.rn.f32 %f2, %f2, 0f3DB504F3; mul.rn.f32 %f3, %f3, 0f3DB504F3;
    mul.rn.f32 %f4, %f4, 0f3DB504F3; mul.rn.f32 %f5, %f5, 0f3DB504F3; mul.rn.f32 %f6, %f6, 0f3DB504F3; mul.rn.f32 %f7, %f7, 0f3DB504F3;
    cvt.rn.bf16x2.f32 %b0, %f1, %f0; cvt.rn.bf16x2.f32 %b1, %f3, %f2; cvt.rn.bf16x2.f32 %b2, %f5, %f4; cvt.rn.bf16x2.f32 %b3, %f7, %f6;
L_D4W_LDQ_ST:
    st.shared.v4.b32 [%sptr +    0], {%a0, %a1, %a2, %a3};
    st.shared.v4.b32 [%sptr + 2048], {%b0, %b1, %b2, %b3};
    bar.sync 0;
    shr.u32 %r0, %lane, 3; // 0..3
    and.b32 %r1, %lane, 7; // c in 0..7
    // 2. Load R[gqa, 16] directly into m16n8k16 A-fragment regs {ra0, ra1, ra2, ra3}
    mov.b32 %ra0, 0; mov.b32 %ra1, 0; mov.b32 %ra2, 0; mov.b32 %ra3, 0;
    shl.b32 %r6, %tid4, 1;
    setp.lt.u32 %p1, %gid, %gqa; @!%p1 bra L_D4W_R1;
    add.u32 %r7, %r20, %gid; mul.lo.u32 %r8, %m, %nq; add.u32 %r8, %r8, %r7; shl.b32 %r8, %r8, 4; add.u32 %r8, %r8, %r6;
    mul.wide.u32 %off, %r8, 4; add.u64 %addr, %pr, %off;
    ld.global.nc.v2.f32 {%f0, %f1}, [%addr +  0]; cvt.rn.bf16x2.f32 %ra0, %f1, %f0;
    ld.global.nc.v2.f32 {%f2, %f3}, [%addr + 32]; cvt.rn.bf16x2.f32 %ra2, %f3, %f2;
L_D4W_R1:
    add.u32 %r5, %gid, 8; setp.lt.u32 %p2, %r5, %gqa; @!%p2 bra L_D4W_SINK;
    add.u32 %r7, %r20, %r5; mul.lo.u32 %r8, %m, %nq; add.u32 %r8, %r8, %r7; shl.b32 %r8, %r8, 4; add.u32 %r8, %r8, %r6;
    mul.wide.u32 %off, %r8, 4; add.u64 %addr, %pr, %off;
    ld.global.nc.v2.f32 {%f0, %f1}, [%addr +  0]; cvt.rn.bf16x2.f32 %ra1, %f1, %f0;
    ld.global.nc.v2.f32 {%f2, %f3}, [%addr + 32]; cvt.rn.bf16x2.f32 %ra3, %f3, %f2;

L_D4W_SINK:
    mov.f32 %m0, 0fF149F2CA; mov.f32 %m1, 0fF149F2CA; mov.f32 %l0, 0.0; mov.f32 %l1, 0.0;
    setp.eq.u32 %p0, %sk_id, 0; @!%p0 bra L_D4W_ZERO_O;
    @!%p1 bra L_D4W_SK1;
    add.u32 %r7, %r20, %gid; mul.lo.u32 %r8, %m, %nq; add.u32 %r8, %r8, %r7; mul.wide.u32 %off, %r8, 4; add.u64 %addr, %psk, %off;
    ld.global.nc.f32 %m0, [%addr]; mov.f32 %l0, 1.0;
L_D4W_SK1:
    @!%p2 bra L_D4W_ZERO_O;
    add.u32 %r7, %r20, %r5; mul.lo.u32 %r8, %m, %nq; add.u32 %r8, %r8, %r7; mul.wide.u32 %off, %r8, 4; add.u64 %addr, %psk, %off;
    ld.global.nc.f32 %m1, [%addr]; mov.f32 %l1, 1.0;

L_D4W_ZERO_O:
    mov.f32 %o0, 0.0; mov.f32 %o1, 0.0; mov.f32 %o2, 0.0; mov.f32 %o3, 0.0; mov.f32 %o4, 0.0; mov.f32 %o5, 0.0; mov.f32 %o6, 0.0; mov.f32 %o7, 0.0;
    mov.f32 %o8, 0.0; mov.f32 %o9, 0.0; mov.f32 %o10, 0.0; mov.f32 %o11, 0.0; mov.f32 %o12, 0.0; mov.f32 %o13, 0.0; mov.f32 %o14, 0.0; mov.f32 %o15, 0.0;
    mov.f32 %o16, 0.0; mov.f32 %o17, 0.0; mov.f32 %o18, 0.0; mov.f32 %o19, 0.0; mov.f32 %o20, 0.0; mov.f32 %o21, 0.0; mov.f32 %o22, 0.0; mov.f32 %o23, 0.0;
    mov.f32 %o24, 0.0; mov.f32 %o25, 0.0; mov.f32 %o26, 0.0; mov.f32 %o27, 0.0; mov.f32 %o28, 0.0; mov.f32 %o29, 0.0; mov.f32 %o30, 0.0; mov.f32 %o31, 0.0;
    mov.f32 %o32, 0.0; mov.f32 %o33, 0.0; mov.f32 %o34, 0.0; mov.f32 %o35, 0.0; mov.f32 %o36, 0.0; mov.f32 %o37, 0.0; mov.f32 %o38, 0.0; mov.f32 %o39, 0.0;
    mov.f32 %o40, 0.0; mov.f32 %o41, 0.0; mov.f32 %o42, 0.0; mov.f32 %o43, 0.0; mov.f32 %o44, 0.0; mov.f32 %o45, 0.0; mov.f32 %o46, 0.0; mov.f32 %o47, 0.0;
    mov.f32 %o48, 0.0; mov.f32 %o49, 0.0; mov.f32 %o50, 0.0; mov.f32 %o51, 0.0; mov.f32 %o52, 0.0; mov.f32 %o53, 0.0; mov.f32 %o54, 0.0; mov.f32 %o55, 0.0;
    mov.f32 %o56, 0.0; mov.f32 %o57, 0.0; mov.f32 %o58, 0.0; mov.f32 %o59, 0.0; mov.f32 %o60, 0.0; mov.f32 %o61, 0.0; mov.f32 %o62, 0.0; mov.f32 %o63, 0.0;
    // 3. Split-KV range [t0, t1)
    mov.u32 %t_start, 0; add.u32 %kv_end, %pos, 1;
    setp.gt.u32 %p3, %win, 0; @!%p3 bra L_D4W_RNG;
    setp.gt.u32 %p4, %kv_end, %win; @%p4 sub.u32 %t_start, %kv_end, %win;
L_D4W_RNG:
    sub.u32 %tot, %kv_end, %t_start;
    add.u32 %per, %tot, %sk; sub.u32 %per, %per, 1; div.u32 %per, %per, %sk;
    mul.lo.u32 %t0, %sk_id, %per; add.u32 %t0, %t_start, %t0;
    add.u32 %t1, %t0, %per; min.u32 %t1, %t1, %kv_end;
    setp.ge.u32 %p3, %t0, %t1; @%p3 bra L_D4W_EPI;

    // Precompute KV base pointers & swizzled SMEM store/load offsets
    cvt.u64.u32 %slot_off, %sid; mul.lo.u64 %slot_off, %slot_off, %kv_stride;
    shl.b32 %r9, %hkv, 8; shl.b32 %r10, %r1, 4; add.u32 %r9, %r9, %r10; cvt.u64.u32 %off, %r9;
    add.u64 %kbase, %pkc, %slot_off; add.u64 %kbase, %kbase, %off;
    add.u64 %vbase, %pvc, %slot_off; add.u64 %vbase, %vbase, %off;
    shl.b32 %r9, %nkv, 8; cvt.u64.u32 %kv_row_b, %r9;

    // Precompute cp.async swizzled SMEM offsets for rb = 0,4,8,12 in %r12..%r15
    // r0 = lane>>3 (0..3), r1 = lane&7 (c in 0..7)
    and.b32 %r4, %r0, 7; xor.b32 %r4, %r1, %r4; shl.b32 %r12, %r0, 7; shl.b32 %r4, %r4, 4; add.u32 %r12, %r12, %r4;
    add.u32 %r3, %r0, 4; and.b32 %r4, %r3, 7; xor.b32 %r4, %r1, %r4; shl.b32 %r13, %r3, 7; shl.b32 %r4, %r4, 4; add.u32 %r13, %r13, %r4;
    add.u32 %r3, %r0, 8; and.b32 %r4, %r3, 7; xor.b32 %r4, %r1, %r4; shl.b32 %r14, %r3, 7; shl.b32 %r4, %r4, 4; add.u32 %r14, %r14, %r4;
    add.u32 %r3, %r0, 12; and.b32 %r4, %r3, 7; xor.b32 %r4, %r1, %r4; shl.b32 %r15, %r3, 7; shl.b32 %r4, %r4, 4; add.u32 %r15, %r15, %r4;
    // RP cp.async offset: r16 = rp_row (lane>>1), r17 = rp_half*16, r18 = rp_row*32 + rp_half*16
    shr.u32 %r16, %lane, 1; and.b32 %r17, %lane, 1; shl.b32 %r17, %r17, 4; shl.b32 %r18, %r16, 5; add.u32 %r18, %r18, %r17;
    // RP ldmatrix offset: r = ((lane>>4)<<3)|(lane&7), half = (lane>>3)&1
    shr.u32 %r3, %lane, 4; shl.b32 %r3, %r3, 3; and.b32 %r4, %lane, 7; or.b32 %r3, %r3, %r4;
    shr.u32 %r4, %lane, 3; and.b32 %r4, %r4, 1; shl.b32 %r19, %r3, 5; shl.b32 %r4, %r4, 4; add.u32 %r19, %r19, %r4;

    // Precompute ldmatrix offsets:
    // Q & V.trans: r = lane&15, c_sub = lane>>4 -> kt=0..3: c = kt*2 + c_sub
    // K: r = ((lane>>4)<<3)|(lane&7), c_sub = (lane>>3)&1 -> kt=0..3: c = kt*2 + c_sub
    and.b32 %r21, %lane, 15; shr.u32 %r22, %lane, 4; // qv_r, qv_csub
    mov.u32 %r23, %r3; shr.u32 %r24, %lane, 3; and.b32 %r24, %r24, 1; // k_r, k_csub
    shl.b32 %r25, %r21, 7; // qv_r * 128
    shl.b32 %r26, %r23, 7; // k_r * 128
    and.b32 %r27, %r21, 7; // qv_r & 7
    and.b32 %r28, %r23, 7; // k_r & 7
    // Prefetch stage 0 (kv_base = t0)
    mov.u32 %kv_base, %t0; mov.u32 %stg, 0; mov.u32 %r30, 0; mov.u32 %r31, 0;
    add.u32 %r3, %kv_base, %r0; add.u32 %r3, %r3, 0;
    setp.lt.u32 %p5, %r3, %t1; selp.u32 %sz, 16, 0, %p5; min.u32 %r3, %r3, %pos;
    cvt.u64.u32 %off, %r3; mul.lo.u64 %off, %off, %kv_row_b;
    add.u64 %src0, %kbase, %off; add.u64 %src1, %vbase, %off;
    add.u32 %sptr, %sk_base, %r30; add.u32 %sptr, %sptr, %r12;
    cp.async.cg.shared.global [%sptr +    0], [%src0 +   0], 16, %sz;
    cp.async.cg.shared.global [%sptr + 2048], [%src0 + 128], 16, %sz;
    add.u32 %sptr, %sv_base, %r30; add.u32 %sptr, %sptr, %r12;
    cp.async.cg.shared.global [%sptr +    0], [%src1 +   0], 16, %sz;
    cp.async.cg.shared.global [%sptr + 2048], [%src1 + 128], 16, %sz;
    add.u32 %r3, %kv_base, %r0; add.u32 %r3, %r3, 4;
    setp.lt.u32 %p5, %r3, %t1; selp.u32 %sz, 16, 0, %p5; min.u32 %r3, %r3, %pos;
    cvt.u64.u32 %off, %r3; mul.lo.u64 %off, %off, %kv_row_b;
    add.u64 %src0, %kbase, %off; add.u64 %src1, %vbase, %off;
    add.u32 %sptr, %sk_base, %r30; add.u32 %sptr, %sptr, %r13;
    cp.async.cg.shared.global [%sptr +    0], [%src0 +   0], 16, %sz;
    cp.async.cg.shared.global [%sptr + 2048], [%src0 + 128], 16, %sz;
    add.u32 %sptr, %sv_base, %r30; add.u32 %sptr, %sptr, %r13;
    cp.async.cg.shared.global [%sptr +    0], [%src1 +   0], 16, %sz;
    cp.async.cg.shared.global [%sptr + 2048], [%src1 + 128], 16, %sz;
    add.u32 %r3, %kv_base, %r0; add.u32 %r3, %r3, 8;
    setp.lt.u32 %p5, %r3, %t1; selp.u32 %sz, 16, 0, %p5; min.u32 %r3, %r3, %pos;
    cvt.u64.u32 %off, %r3; mul.lo.u64 %off, %off, %kv_row_b;
    add.u64 %src0, %kbase, %off; add.u64 %src1, %vbase, %off;
    add.u32 %sptr, %sk_base, %r30; add.u32 %sptr, %sptr, %r14;
    cp.async.cg.shared.global [%sptr +    0], [%src0 +   0], 16, %sz;
    cp.async.cg.shared.global [%sptr + 2048], [%src0 + 128], 16, %sz;
    add.u32 %sptr, %sv_base, %r30; add.u32 %sptr, %sptr, %r14;
    cp.async.cg.shared.global [%sptr +    0], [%src1 +   0], 16, %sz;
    cp.async.cg.shared.global [%sptr + 2048], [%src1 + 128], 16, %sz;
    add.u32 %r3, %kv_base, %r0; add.u32 %r3, %r3, 12;
    setp.lt.u32 %p5, %r3, %t1; selp.u32 %sz, 16, 0, %p5; min.u32 %r3, %r3, %pos;
    cvt.u64.u32 %off, %r3; mul.lo.u64 %off, %off, %kv_row_b;
    add.u64 %src0, %kbase, %off; add.u64 %src1, %vbase, %off;
    add.u32 %sptr, %sk_base, %r30; add.u32 %sptr, %sptr, %r15;
    cp.async.cg.shared.global [%sptr +    0], [%src0 +   0], 16, %sz;
    cp.async.cg.shared.global [%sptr + 2048], [%src0 + 128], 16, %sz;
    add.u32 %sptr, %sv_base, %r30; add.u32 %sptr, %sptr, %r15;
    cp.async.cg.shared.global [%sptr +    0], [%src1 +   0], 16, %sz;
    cp.async.cg.shared.global [%sptr + 2048], [%src1 + 128], 16, %sz;
    add.u32 %r3, %kv_base, %r16; setp.lt.u32 %p5, %r3, %t1; sub.u32 %r4, %pos, %r3;
    setp.lt.u32 %p6, %r4, %rel_ext; and.pred %p5, %p5, %p6;
    selp.u32 %sz, 16, 0, %p5; selp.u32 %r4, %r4, 0, %p5;
    shl.b32 %r4, %r4, 5; add.u32 %r4, %r4, %r17; cvt.u64.u32 %off, %r4; add.u64 %src0, %prpt, %off;
    add.u32 %sptr, %srp_base, %r31; add.u32 %sptr, %sptr, %r18;
    cp.async.cg.shared.global [%sptr], [%src0], 16, %sz;
    cp.async.commit_group;
L_D4W_LOOP:
    add.u32 %nxt_base, %kv_base, 16;
    setp.lt.u32 %p7, %nxt_base, %t1;
    @!%p7 bra L_D4W_W0;
    xor.b32 %nstg, %stg, 1; shl.b32 %r30, %nstg, 12; shl.b32 %r31, %nstg, 9;
    add.u32 %r3, %nxt_base, %r0; add.u32 %r3, %r3, 0;
    setp.lt.u32 %p5, %r3, %t1; selp.u32 %sz, 16, 0, %p5; min.u32 %r3, %r3, %pos;
    cvt.u64.u32 %off, %r3; mul.lo.u64 %off, %off, %kv_row_b;
    add.u64 %src0, %kbase, %off; add.u64 %src1, %vbase, %off;
    add.u32 %sptr, %sk_base, %r30; add.u32 %sptr, %sptr, %r12;
    cp.async.cg.shared.global [%sptr +    0], [%src0 +   0], 16, %sz;
    cp.async.cg.shared.global [%sptr + 2048], [%src0 + 128], 16, %sz;
    add.u32 %sptr, %sv_base, %r30; add.u32 %sptr, %sptr, %r12;
    cp.async.cg.shared.global [%sptr +    0], [%src1 +   0], 16, %sz;
    cp.async.cg.shared.global [%sptr + 2048], [%src1 + 128], 16, %sz;
    add.u32 %r3, %nxt_base, %r0; add.u32 %r3, %r3, 4;
    setp.lt.u32 %p5, %r3, %t1; selp.u32 %sz, 16, 0, %p5; min.u32 %r3, %r3, %pos;
    cvt.u64.u32 %off, %r3; mul.lo.u64 %off, %off, %kv_row_b;
    add.u64 %src0, %kbase, %off; add.u64 %src1, %vbase, %off;
    add.u32 %sptr, %sk_base, %r30; add.u32 %sptr, %sptr, %r13;
    cp.async.cg.shared.global [%sptr +    0], [%src0 +   0], 16, %sz;
    cp.async.cg.shared.global [%sptr + 2048], [%src0 + 128], 16, %sz;
    add.u32 %sptr, %sv_base, %r30; add.u32 %sptr, %sptr, %r13;
    cp.async.cg.shared.global [%sptr +    0], [%src1 +   0], 16, %sz;
    cp.async.cg.shared.global [%sptr + 2048], [%src1 + 128], 16, %sz;
    add.u32 %r3, %nxt_base, %r0; add.u32 %r3, %r3, 8;
    setp.lt.u32 %p5, %r3, %t1; selp.u32 %sz, 16, 0, %p5; min.u32 %r3, %r3, %pos;
    cvt.u64.u32 %off, %r3; mul.lo.u64 %off, %off, %kv_row_b;
    add.u64 %src0, %kbase, %off; add.u64 %src1, %vbase, %off;
    add.u32 %sptr, %sk_base, %r30; add.u32 %sptr, %sptr, %r14;
    cp.async.cg.shared.global [%sptr +    0], [%src0 +   0], 16, %sz;
    cp.async.cg.shared.global [%sptr + 2048], [%src0 + 128], 16, %sz;
    add.u32 %sptr, %sv_base, %r30; add.u32 %sptr, %sptr, %r14;
    cp.async.cg.shared.global [%sptr +    0], [%src1 +   0], 16, %sz;
    cp.async.cg.shared.global [%sptr + 2048], [%src1 + 128], 16, %sz;
    add.u32 %r3, %nxt_base, %r0; add.u32 %r3, %r3, 12;
    setp.lt.u32 %p5, %r3, %t1; selp.u32 %sz, 16, 0, %p5; min.u32 %r3, %r3, %pos;
    cvt.u64.u32 %off, %r3; mul.lo.u64 %off, %off, %kv_row_b;
    add.u64 %src0, %kbase, %off; add.u64 %src1, %vbase, %off;
    add.u32 %sptr, %sk_base, %r30; add.u32 %sptr, %sptr, %r15;
    cp.async.cg.shared.global [%sptr +    0], [%src0 +   0], 16, %sz;
    cp.async.cg.shared.global [%sptr + 2048], [%src0 + 128], 16, %sz;
    add.u32 %sptr, %sv_base, %r30; add.u32 %sptr, %sptr, %r15;
    cp.async.cg.shared.global [%sptr +    0], [%src1 +   0], 16, %sz;
    cp.async.cg.shared.global [%sptr + 2048], [%src1 + 128], 16, %sz;
    add.u32 %r3, %nxt_base, %r16; setp.lt.u32 %p5, %r3, %t1; sub.u32 %r4, %pos, %r3;
    setp.lt.u32 %p6, %r4, %rel_ext; and.pred %p5, %p5, %p6;
    selp.u32 %sz, 16, 0, %p5; selp.u32 %r4, %r4, 0, %p5;
    shl.b32 %r4, %r4, 5; add.u32 %r4, %r4, %r17; cvt.u64.u32 %off, %r4; add.u64 %src0, %prpt, %off;
    add.u32 %sptr, %srp_base, %r31; add.u32 %sptr, %sptr, %r18;
    cp.async.cg.shared.global [%sptr], [%src0], 16, %sz;
    cp.async.commit_group;
    cp.async.wait_group 1; bra L_D4W_COMP;
L_D4W_W0:
    cp.async.wait_group 0;
L_D4W_COMP:
    bar.warp.sync 0xffffffff;
    shl.b32 %s_cur, %stg, 12; shl.b32 %r29, %stg, 9;
    mov.f32 %s0_0, 0.0; mov.f32 %s0_1, 0.0; mov.f32 %s0_2, 0.0; mov.f32 %s0_3, 0.0;
    mov.f32 %s1_0, 0.0; mov.f32 %s1_1, 0.0; mov.f32 %s1_2, 0.0; mov.f32 %s1_3, 0.0;
    // Relative bias R[16,16] @ RP[16,16]^T (skip when dist_min >= rel_extent)
    add.u32 %r3, %kv_base, 15; min.u32 %r3, %r3, %pos; sub.u32 %r3, %pos, %r3;
    setp.lt.u32 %p8, %r3, %rel_ext; @!%p8 bra L_D4W_QK;
    add.u32 %sptr, %srp_base, %r29; add.u32 %sptr, %sptr, %r19;
    ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%b0, %b1, %b2, %b3}, [%sptr];
    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%s0_0,%s0_1,%s0_2,%s0_3}, {%ra0,%ra1,%ra2,%ra3}, {%b0,%b1}, {%s0_0,%s0_1,%s0_2,%s0_3};
    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%s1_0,%s1_1,%s1_2,%s1_3}, {%ra0,%ra1,%ra2,%ra3}, {%b2,%b3}, {%s1_0,%s1_1,%s1_2,%s1_3};
L_D4W_QK:
    add.u32 %r3, %r22, 0; xor.b32 %r3, %r3, %r27; shl.b32 %r3, %r3, 4; add.u32 %sptr, %sq_base, %r25; add.u32 %sptr, %sptr, %r3;
    ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%a0,%a1,%a2,%a3}, [%sptr + 0];
    add.u32 %r4, %r24, 0; xor.b32 %r4, %r4, %r28; shl.b32 %r4, %r4, 4; add.u32 %sptr, %sk_base, %s_cur; add.u32 %sptr, %sptr, %r26; add.u32 %sptr, %sptr, %r4;
    ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%b0,%b1,%b2,%b3}, [%sptr + 0];
    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%s0_0,%s0_1,%s0_2,%s0_3}, {%a0,%a1,%a2,%a3}, {%b0,%b1}, {%s0_0,%s0_1,%s0_2,%s0_3};
    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%s1_0,%s1_1,%s1_2,%s1_3}, {%a0,%a1,%a2,%a3}, {%b2,%b3}, {%s1_0,%s1_1,%s1_2,%s1_3};
    add.u32 %r3, %r22, 2; xor.b32 %r3, %r3, %r27; shl.b32 %r3, %r3, 4; add.u32 %sptr, %sq_base, %r25; add.u32 %sptr, %sptr, %r3;
    ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%a0,%a1,%a2,%a3}, [%sptr + 0];
    add.u32 %r4, %r24, 2; xor.b32 %r4, %r4, %r28; shl.b32 %r4, %r4, 4; add.u32 %sptr, %sk_base, %s_cur; add.u32 %sptr, %sptr, %r26; add.u32 %sptr, %sptr, %r4;
    ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%b0,%b1,%b2,%b3}, [%sptr + 0];
    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%s0_0,%s0_1,%s0_2,%s0_3}, {%a0,%a1,%a2,%a3}, {%b0,%b1}, {%s0_0,%s0_1,%s0_2,%s0_3};
    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%s1_0,%s1_1,%s1_2,%s1_3}, {%a0,%a1,%a2,%a3}, {%b2,%b3}, {%s1_0,%s1_1,%s1_2,%s1_3};
    add.u32 %r3, %r22, 4; xor.b32 %r3, %r3, %r27; shl.b32 %r3, %r3, 4; add.u32 %sptr, %sq_base, %r25; add.u32 %sptr, %sptr, %r3;
    ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%a0,%a1,%a2,%a3}, [%sptr + 0];
    add.u32 %r4, %r24, 4; xor.b32 %r4, %r4, %r28; shl.b32 %r4, %r4, 4; add.u32 %sptr, %sk_base, %s_cur; add.u32 %sptr, %sptr, %r26; add.u32 %sptr, %sptr, %r4;
    ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%b0,%b1,%b2,%b3}, [%sptr + 0];
    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%s0_0,%s0_1,%s0_2,%s0_3}, {%a0,%a1,%a2,%a3}, {%b0,%b1}, {%s0_0,%s0_1,%s0_2,%s0_3};
    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%s1_0,%s1_1,%s1_2,%s1_3}, {%a0,%a1,%a2,%a3}, {%b2,%b3}, {%s1_0,%s1_1,%s1_2,%s1_3};
    add.u32 %r3, %r22, 6; xor.b32 %r3, %r3, %r27; shl.b32 %r3, %r3, 4; add.u32 %sptr, %sq_base, %r25; add.u32 %sptr, %sptr, %r3;
    ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%a0,%a1,%a2,%a3}, [%sptr + 0];
    add.u32 %r4, %r24, 6; xor.b32 %r4, %r4, %r28; shl.b32 %r4, %r4, 4; add.u32 %sptr, %sk_base, %s_cur; add.u32 %sptr, %sptr, %r26; add.u32 %sptr, %sptr, %r4;
    ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%b0,%b1,%b2,%b3}, [%sptr + 0];
    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%s0_0,%s0_1,%s0_2,%s0_3}, {%a0,%a1,%a2,%a3}, {%b0,%b1}, {%s0_0,%s0_1,%s0_2,%s0_3};
    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%s1_0,%s1_1,%s1_2,%s1_3}, {%a0,%a1,%a2,%a3}, {%b2,%b3}, {%s1_0,%s1_1,%s1_2,%s1_3};
    add.u32 %r3, %r22, 0; xor.b32 %r3, %r3, %r27; shl.b32 %r3, %r3, 4; add.u32 %sptr, %sq_base, %r25; add.u32 %sptr, %sptr, %r3;
    ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%a0,%a1,%a2,%a3}, [%sptr + 2048];
    add.u32 %r4, %r24, 0; xor.b32 %r4, %r4, %r28; shl.b32 %r4, %r4, 4; add.u32 %sptr, %sk_base, %s_cur; add.u32 %sptr, %sptr, %r26; add.u32 %sptr, %sptr, %r4;
    ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%b0,%b1,%b2,%b3}, [%sptr + 2048];
    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%s0_0,%s0_1,%s0_2,%s0_3}, {%a0,%a1,%a2,%a3}, {%b0,%b1}, {%s0_0,%s0_1,%s0_2,%s0_3};
    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%s1_0,%s1_1,%s1_2,%s1_3}, {%a0,%a1,%a2,%a3}, {%b2,%b3}, {%s1_0,%s1_1,%s1_2,%s1_3};
    add.u32 %r3, %r22, 2; xor.b32 %r3, %r3, %r27; shl.b32 %r3, %r3, 4; add.u32 %sptr, %sq_base, %r25; add.u32 %sptr, %sptr, %r3;
    ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%a0,%a1,%a2,%a3}, [%sptr + 2048];
    add.u32 %r4, %r24, 2; xor.b32 %r4, %r4, %r28; shl.b32 %r4, %r4, 4; add.u32 %sptr, %sk_base, %s_cur; add.u32 %sptr, %sptr, %r26; add.u32 %sptr, %sptr, %r4;
    ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%b0,%b1,%b2,%b3}, [%sptr + 2048];
    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%s0_0,%s0_1,%s0_2,%s0_3}, {%a0,%a1,%a2,%a3}, {%b0,%b1}, {%s0_0,%s0_1,%s0_2,%s0_3};
    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%s1_0,%s1_1,%s1_2,%s1_3}, {%a0,%a1,%a2,%a3}, {%b2,%b3}, {%s1_0,%s1_1,%s1_2,%s1_3};
    add.u32 %r3, %r22, 4; xor.b32 %r3, %r3, %r27; shl.b32 %r3, %r3, 4; add.u32 %sptr, %sq_base, %r25; add.u32 %sptr, %sptr, %r3;
    ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%a0,%a1,%a2,%a3}, [%sptr + 2048];
    add.u32 %r4, %r24, 4; xor.b32 %r4, %r4, %r28; shl.b32 %r4, %r4, 4; add.u32 %sptr, %sk_base, %s_cur; add.u32 %sptr, %sptr, %r26; add.u32 %sptr, %sptr, %r4;
    ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%b0,%b1,%b2,%b3}, [%sptr + 2048];
    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%s0_0,%s0_1,%s0_2,%s0_3}, {%a0,%a1,%a2,%a3}, {%b0,%b1}, {%s0_0,%s0_1,%s0_2,%s0_3};
    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%s1_0,%s1_1,%s1_2,%s1_3}, {%a0,%a1,%a2,%a3}, {%b2,%b3}, {%s1_0,%s1_1,%s1_2,%s1_3};
    add.u32 %r3, %r22, 6; xor.b32 %r3, %r3, %r27; shl.b32 %r3, %r3, 4; add.u32 %sptr, %sq_base, %r25; add.u32 %sptr, %sptr, %r3;
    ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%a0,%a1,%a2,%a3}, [%sptr + 2048];
    add.u32 %r4, %r24, 6; xor.b32 %r4, %r4, %r28; shl.b32 %r4, %r4, 4; add.u32 %sptr, %sk_base, %s_cur; add.u32 %sptr, %sptr, %r26; add.u32 %sptr, %sptr, %r4;
    ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%b0,%b1,%b2,%b3}, [%sptr + 2048];
    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%s0_0,%s0_1,%s0_2,%s0_3}, {%a0,%a1,%a2,%a3}, {%b0,%b1}, {%s0_0,%s0_1,%s0_2,%s0_3};
    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%s1_0,%s1_1,%s1_2,%s1_3}, {%a0,%a1,%a2,%a3}, {%b2,%b3}, {%s1_0,%s1_1,%s1_2,%s1_3};
    // Mask tail cols >= t1 -> -1e30
    shl.b32 %r3, %tid4, 1; add.u32 %r3, %kv_base, %r3; mov.f32 %f8, 0fF149F2CA;
    setp.ge.u32 %p8, %r3, %t1; selp.f32 %s0_0, %f8, %s0_0, %p8; selp.f32 %s0_2, %f8, %s0_2, %p8;
    add.u32 %r4, %r3, 1; setp.ge.u32 %p8, %r4, %t1; selp.f32 %s0_1, %f8, %s0_1, %p8; selp.f32 %s0_3, %f8, %s0_3, %p8;
    add.u32 %r4, %r3, 8; setp.ge.u32 %p8, %r4, %t1; selp.f32 %s1_0, %f8, %s1_0, %p8; selp.f32 %s1_2, %f8, %s1_2, %p8;
    add.u32 %r4, %r3, 9; setp.ge.u32 %p8, %r4, %t1; selp.f32 %s1_1, %f8, %s1_1, %p8; selp.f32 %s1_3, %f8, %s1_3, %p8;
    // Online softmax: row0 (gid) & row1 (gid+8)
    max.f32 %f0, %s0_0, %s0_1; max.f32 %f1, %s1_0, %s1_1; max.f32 %f0, %f0, %f1;
    shfl.sync.bfly.b32 %f1, %f0, 2, 0x1f, 0xffffffff; max.f32 %f0, %f0, %f1;
    shfl.sync.bfly.b32 %f1, %f0, 1, 0x1f, 0xffffffff; max.f32 %f0, %f0, %f1;
    setp.eq.f32 %p8, %l0, 0.0; max.f32 %mn0, %m0, %f0; selp.f32 %mn0, %f0, %mn0, %p8;
    sub.rn.f32 %df, %m0, %mn0; mul.rn.f32 %df, %df, 0f3FB8AA3B; ex2.approx.f32 %al0, %df; selp.f32 %al0, 0.0, %al0, %p8;
    mov.f32 %m0, %mn0;
    max.f32 %f0, %s0_2, %s0_3; max.f32 %f1, %s1_2, %s1_3; max.f32 %f0, %f0, %f1;
    shfl.sync.bfly.b32 %f1, %f0, 2, 0x1f, 0xffffffff; max.f32 %f0, %f0, %f1;
    shfl.sync.bfly.b32 %f1, %f0, 1, 0x1f, 0xffffffff; max.f32 %f0, %f0, %f1;
    setp.eq.f32 %p9, %l1, 0.0; max.f32 %mn1, %m1, %f0; selp.f32 %mn1, %f0, %mn1, %p9;
    sub.rn.f32 %df, %m1, %mn1; mul.rn.f32 %df, %df, 0f3FB8AA3B; ex2.approx.f32 %al1, %df; selp.f32 %al1, 0.0, %al1, %p9;
    mov.f32 %m1, %mn1;
    setp.le.f32 %p8, %s0_0, 0fEF9A209B; sub.rn.f32 %s0_0, %s0_0, %m0; mul.rn.f32 %s0_0, %s0_0, 0f3FB8AA3B; ex2.approx.f32 %s0_0, %s0_0; selp.f32 %s0_0, 0.0, %s0_0, %p8;
    setp.le.f32 %p8, %s0_1, 0fEF9A209B; sub.rn.f32 %s0_1, %s0_1, %m0; mul.rn.f32 %s0_1, %s0_1, 0f3FB8AA3B; ex2.approx.f32 %s0_1, %s0_1; selp.f32 %s0_1, 0.0, %s0_1, %p8;
    setp.le.f32 %p8, %s1_0, 0fEF9A209B; sub.rn.f32 %s1_0, %s1_0, %m0; mul.rn.f32 %s1_0, %s1_0, 0f3FB8AA3B; ex2.approx.f32 %s1_0, %s1_0; selp.f32 %s1_0, 0.0, %s1_0, %p8;
    setp.le.f32 %p8, %s1_1, 0fEF9A209B; sub.rn.f32 %s1_1, %s1_1, %m0; mul.rn.f32 %s1_1, %s1_1, 0f3FB8AA3B; ex2.approx.f32 %s1_1, %s1_1; selp.f32 %s1_1, 0.0, %s1_1, %p8;
    setp.le.f32 %p8, %s0_2, 0fEF9A209B; sub.rn.f32 %s0_2, %s0_2, %m1; mul.rn.f32 %s0_2, %s0_2, 0f3FB8AA3B; ex2.approx.f32 %s0_2, %s0_2; selp.f32 %s0_2, 0.0, %s0_2, %p8;
    setp.le.f32 %p8, %s0_3, 0fEF9A209B; sub.rn.f32 %s0_3, %s0_3, %m1; mul.rn.f32 %s0_3, %s0_3, 0f3FB8AA3B; ex2.approx.f32 %s0_3, %s0_3; selp.f32 %s0_3, 0.0, %s0_3, %p8;
    setp.le.f32 %p8, %s1_2, 0fEF9A209B; sub.rn.f32 %s1_2, %s1_2, %m1; mul.rn.f32 %s1_2, %s1_2, 0f3FB8AA3B; ex2.approx.f32 %s1_2, %s1_2; selp.f32 %s1_2, 0.0, %s1_2, %p8;
    setp.le.f32 %p8, %s1_3, 0fEF9A209B; sub.rn.f32 %s1_3, %s1_3, %m1; mul.rn.f32 %s1_3, %s1_3, 0f3FB8AA3B; ex2.approx.f32 %s1_3, %s1_3; selp.f32 %s1_3, 0.0, %s1_3, %p8;
    add.rn.f32 %f0, %s0_0, %s0_1; add.rn.f32 %f1, %s1_0, %s1_1; add.rn.f32 %f0, %f0, %f1;
    shfl.sync.bfly.b32 %f1, %f0, 2, 0x1f, 0xffffffff; add.rn.f32 %f0, %f0, %f1;
    shfl.sync.bfly.b32 %f1, %f0, 1, 0x1f, 0xffffffff; add.rn.f32 %f0, %f0, %f1;
    fma.rn.f32 %l0, %l0, %al0, %f0;
    add.rn.f32 %f0, %s0_2, %s0_3; add.rn.f32 %f1, %s1_2, %s1_3; add.rn.f32 %f0, %f0, %f1;
    shfl.sync.bfly.b32 %f1, %f0, 2, 0x1f, 0xffffffff; add.rn.f32 %f0, %f0, %f1;
    shfl.sync.bfly.b32 %f1, %f0, 1, 0x1f, 0xffffffff; add.rn.f32 %f0, %f0, %f1;
    fma.rn.f32 %l1, %l1, %al1, %f0;
    cvt.rn.bf16x2.f32 %pa0, %s0_1, %s0_0; cvt.rn.bf16x2.f32 %pa1, %s0_3, %s0_2;
    cvt.rn.bf16x2.f32 %pa2, %s1_1, %s1_0; cvt.rn.bf16x2.f32 %pa3, %s1_3, %s1_2;
    mul.rn.f32 %o0, %o0, %al0; mul.rn.f32 %o1, %o1, %al0; mul.rn.f32 %o2, %o2, %al1; mul.rn.f32 %o3, %o3, %al1;
    mul.rn.f32 %o4, %o4, %al0; mul.rn.f32 %o5, %o5, %al0; mul.rn.f32 %o6, %o6, %al1; mul.rn.f32 %o7, %o7, %al1;
    mul.rn.f32 %o8, %o8, %al0; mul.rn.f32 %o9, %o9, %al0; mul.rn.f32 %o10, %o10, %al1; mul.rn.f32 %o11, %o11, %al1;
    mul.rn.f32 %o12, %o12, %al0; mul.rn.f32 %o13, %o13, %al0; mul.rn.f32 %o14, %o14, %al1; mul.rn.f32 %o15, %o15, %al1;
    mul.rn.f32 %o16, %o16, %al0; mul.rn.f32 %o17, %o17, %al0; mul.rn.f32 %o18, %o18, %al1; mul.rn.f32 %o19, %o19, %al1;
    mul.rn.f32 %o20, %o20, %al0; mul.rn.f32 %o21, %o21, %al0; mul.rn.f32 %o22, %o22, %al1; mul.rn.f32 %o23, %o23, %al1;
    mul.rn.f32 %o24, %o24, %al0; mul.rn.f32 %o25, %o25, %al0; mul.rn.f32 %o26, %o26, %al1; mul.rn.f32 %o27, %o27, %al1;
    mul.rn.f32 %o28, %o28, %al0; mul.rn.f32 %o29, %o29, %al0; mul.rn.f32 %o30, %o30, %al1; mul.rn.f32 %o31, %o31, %al1;
    mul.rn.f32 %o32, %o32, %al0; mul.rn.f32 %o33, %o33, %al0; mul.rn.f32 %o34, %o34, %al1; mul.rn.f32 %o35, %o35, %al1;
    mul.rn.f32 %o36, %o36, %al0; mul.rn.f32 %o37, %o37, %al0; mul.rn.f32 %o38, %o38, %al1; mul.rn.f32 %o39, %o39, %al1;
    mul.rn.f32 %o40, %o40, %al0; mul.rn.f32 %o41, %o41, %al0; mul.rn.f32 %o42, %o42, %al1; mul.rn.f32 %o43, %o43, %al1;
    mul.rn.f32 %o44, %o44, %al0; mul.rn.f32 %o45, %o45, %al0; mul.rn.f32 %o46, %o46, %al1; mul.rn.f32 %o47, %o47, %al1;
    mul.rn.f32 %o48, %o48, %al0; mul.rn.f32 %o49, %o49, %al0; mul.rn.f32 %o50, %o50, %al1; mul.rn.f32 %o51, %o51, %al1;
    mul.rn.f32 %o52, %o52, %al0; mul.rn.f32 %o53, %o53, %al0; mul.rn.f32 %o54, %o54, %al1; mul.rn.f32 %o55, %o55, %al1;
    mul.rn.f32 %o56, %o56, %al0; mul.rn.f32 %o57, %o57, %al0; mul.rn.f32 %o58, %o58, %al1; mul.rn.f32 %o59, %o59, %al1;
    mul.rn.f32 %o60, %o60, %al0; mul.rn.f32 %o61, %o61, %al0; mul.rn.f32 %o62, %o62, %al1; mul.rn.f32 %o63, %o63, %al1;
    add.u32 %r3, %r22, 0; xor.b32 %r3, %r3, %r27; shl.b32 %r3, %r3, 4; add.u32 %sptr, %sv_base, %s_cur; add.u32 %sptr, %sptr, %r25; add.u32 %sptr, %sptr, %r3;
    ldmatrix.sync.aligned.x4.trans.m8n8.shared.b16 {%b0,%b1,%b2,%b3}, [%sptr + 0];
    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%o0,%o1,%o2,%o3}, {%pa0,%pa1,%pa2,%pa3}, {%b0,%b1}, {%o0,%o1,%o2,%o3};
    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%o4,%o5,%o6,%o7}, {%pa0,%pa1,%pa2,%pa3}, {%b2,%b3}, {%o4,%o5,%o6,%o7};
    add.u32 %r3, %r22, 2; xor.b32 %r3, %r3, %r27; shl.b32 %r3, %r3, 4; add.u32 %sptr, %sv_base, %s_cur; add.u32 %sptr, %sptr, %r25; add.u32 %sptr, %sptr, %r3;
    ldmatrix.sync.aligned.x4.trans.m8n8.shared.b16 {%b0,%b1,%b2,%b3}, [%sptr + 0];
    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%o8,%o9,%o10,%o11}, {%pa0,%pa1,%pa2,%pa3}, {%b0,%b1}, {%o8,%o9,%o10,%o11};
    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%o12,%o13,%o14,%o15}, {%pa0,%pa1,%pa2,%pa3}, {%b2,%b3}, {%o12,%o13,%o14,%o15};
    add.u32 %r3, %r22, 4; xor.b32 %r3, %r3, %r27; shl.b32 %r3, %r3, 4; add.u32 %sptr, %sv_base, %s_cur; add.u32 %sptr, %sptr, %r25; add.u32 %sptr, %sptr, %r3;
    ldmatrix.sync.aligned.x4.trans.m8n8.shared.b16 {%b0,%b1,%b2,%b3}, [%sptr + 0];
    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%o16,%o17,%o18,%o19}, {%pa0,%pa1,%pa2,%pa3}, {%b0,%b1}, {%o16,%o17,%o18,%o19};
    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%o20,%o21,%o22,%o23}, {%pa0,%pa1,%pa2,%pa3}, {%b2,%b3}, {%o20,%o21,%o22,%o23};
    add.u32 %r3, %r22, 6; xor.b32 %r3, %r3, %r27; shl.b32 %r3, %r3, 4; add.u32 %sptr, %sv_base, %s_cur; add.u32 %sptr, %sptr, %r25; add.u32 %sptr, %sptr, %r3;
    ldmatrix.sync.aligned.x4.trans.m8n8.shared.b16 {%b0,%b1,%b2,%b3}, [%sptr + 0];
    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%o24,%o25,%o26,%o27}, {%pa0,%pa1,%pa2,%pa3}, {%b0,%b1}, {%o24,%o25,%o26,%o27};
    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%o28,%o29,%o30,%o31}, {%pa0,%pa1,%pa2,%pa3}, {%b2,%b3}, {%o28,%o29,%o30,%o31};
    add.u32 %r3, %r22, 0; xor.b32 %r3, %r3, %r27; shl.b32 %r3, %r3, 4; add.u32 %sptr, %sv_base, %s_cur; add.u32 %sptr, %sptr, %r25; add.u32 %sptr, %sptr, %r3;
    ldmatrix.sync.aligned.x4.trans.m8n8.shared.b16 {%b0,%b1,%b2,%b3}, [%sptr + 2048];
    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%o32,%o33,%o34,%o35}, {%pa0,%pa1,%pa2,%pa3}, {%b0,%b1}, {%o32,%o33,%o34,%o35};
    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%o36,%o37,%o38,%o39}, {%pa0,%pa1,%pa2,%pa3}, {%b2,%b3}, {%o36,%o37,%o38,%o39};
    add.u32 %r3, %r22, 2; xor.b32 %r3, %r3, %r27; shl.b32 %r3, %r3, 4; add.u32 %sptr, %sv_base, %s_cur; add.u32 %sptr, %sptr, %r25; add.u32 %sptr, %sptr, %r3;
    ldmatrix.sync.aligned.x4.trans.m8n8.shared.b16 {%b0,%b1,%b2,%b3}, [%sptr + 2048];
    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%o40,%o41,%o42,%o43}, {%pa0,%pa1,%pa2,%pa3}, {%b0,%b1}, {%o40,%o41,%o42,%o43};
    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%o44,%o45,%o46,%o47}, {%pa0,%pa1,%pa2,%pa3}, {%b2,%b3}, {%o44,%o45,%o46,%o47};
    add.u32 %r3, %r22, 4; xor.b32 %r3, %r3, %r27; shl.b32 %r3, %r3, 4; add.u32 %sptr, %sv_base, %s_cur; add.u32 %sptr, %sptr, %r25; add.u32 %sptr, %sptr, %r3;
    ldmatrix.sync.aligned.x4.trans.m8n8.shared.b16 {%b0,%b1,%b2,%b3}, [%sptr + 2048];
    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%o48,%o49,%o50,%o51}, {%pa0,%pa1,%pa2,%pa3}, {%b0,%b1}, {%o48,%o49,%o50,%o51};
    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%o52,%o53,%o54,%o55}, {%pa0,%pa1,%pa2,%pa3}, {%b2,%b3}, {%o52,%o53,%o54,%o55};
    add.u32 %r3, %r22, 6; xor.b32 %r3, %r3, %r27; shl.b32 %r3, %r3, 4; add.u32 %sptr, %sv_base, %s_cur; add.u32 %sptr, %sptr, %r25; add.u32 %sptr, %sptr, %r3;
    ldmatrix.sync.aligned.x4.trans.m8n8.shared.b16 {%b0,%b1,%b2,%b3}, [%sptr + 2048];
    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%o56,%o57,%o58,%o59}, {%pa0,%pa1,%pa2,%pa3}, {%b0,%b1}, {%o56,%o57,%o58,%o59};
    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%o60,%o61,%o62,%o63}, {%pa0,%pa1,%pa2,%pa3}, {%b2,%b3}, {%o60,%o61,%o62,%o63};
    mov.u32 %kv_base, %nxt_base; xor.b32 %stg, %stg, 1;
    @%p7 bra L_D4W_LOOP;

L_D4W_EPI:
    bar.warp.sync 0xffffffff;
    // Reuse s_k[8192] as s_out[16 x 128 F32] and s_rp[128] for (m, l)
    setp.eq.u32 %p8, %tid4, 0;
    @!%p8 bra L_D4W_ST_O;
    shl.b32 %r3, %gid, 3; add.u32 %sptr, %srp_base, %r3;
    st.shared.v2.f32 [%sptr +  0], {%m0, %l0};
    st.shared.v2.f32 [%sptr + 64], {%m1, %l1};
L_D4W_ST_O:
    shl.b32 %r3, %gid, 9; shl.b32 %r4, %tid4, 3; add.u32 %r3, %r3, %r4; add.u32 %sptr, %sk_base, %r3;
    st.shared.v2.f32 [%sptr +   0], {%o0, %o1}; st.shared.v2.f32 [%sptr + 4096], {%o2, %o3};
    st.shared.v2.f32 [%sptr +  32], {%o4, %o5}; st.shared.v2.f32 [%sptr + 4128], {%o6, %o7};
    st.shared.v2.f32 [%sptr +  64], {%o8, %o9}; st.shared.v2.f32 [%sptr + 4160], {%o10, %o11};
    st.shared.v2.f32 [%sptr +  96], {%o12, %o13}; st.shared.v2.f32 [%sptr + 4192], {%o14, %o15};
    st.shared.v2.f32 [%sptr + 128], {%o16, %o17}; st.shared.v2.f32 [%sptr + 4224], {%o18, %o19};
    st.shared.v2.f32 [%sptr + 160], {%o20, %o21}; st.shared.v2.f32 [%sptr + 4256], {%o22, %o23};
    st.shared.v2.f32 [%sptr + 192], {%o24, %o25}; st.shared.v2.f32 [%sptr + 4288], {%o26, %o27};
    st.shared.v2.f32 [%sptr + 224], {%o28, %o29}; st.shared.v2.f32 [%sptr + 4320], {%o30, %o31};
    st.shared.v2.f32 [%sptr + 256], {%o32, %o33}; st.shared.v2.f32 [%sptr + 4352], {%o34, %o35};
    st.shared.v2.f32 [%sptr + 288], {%o36, %o37}; st.shared.v2.f32 [%sptr + 4384], {%o38, %o39};
    st.shared.v2.f32 [%sptr + 320], {%o40, %o41}; st.shared.v2.f32 [%sptr + 4416], {%o42, %o43};
    st.shared.v2.f32 [%sptr + 352], {%o44, %o45}; st.shared.v2.f32 [%sptr + 4448], {%o46, %o47};
    st.shared.v2.f32 [%sptr + 384], {%o48, %o49}; st.shared.v2.f32 [%sptr + 4480], {%o50, %o51};
    st.shared.v2.f32 [%sptr + 416], {%o52, %o53}; st.shared.v2.f32 [%sptr + 4512], {%o54, %o55};
    st.shared.v2.f32 [%sptr + 448], {%o56, %o57}; st.shared.v2.f32 [%sptr + 4544], {%o58, %o59};
    st.shared.v2.f32 [%sptr + 480], {%o60, %o61}; st.shared.v2.f32 [%sptr + 4576], {%o62, %o63};
    bar.warp.sync 0xffffffff;
    bar.sync 0;
    // All 4 warps stored (m, l) into s_rp0 + s*1024 + hq*8 and o[128] into s_k0 + s*8192 + hq*512.
    // Warp w handles hq_local = w, w+4, ... (< gqa). For gqa=3, warps 0..2 run in parallel!
    mov.u32 %r2, %warp;
L_D4W_MH:
    setp.ge.u32 %p8, %r2, %gqa; @%p8 bra L_D4W_EXIT;
    shl.b32 %r8, %r2, 3; add.u32 %r9, %srp0, %r8;
    ld.shared.v2.f32 {%mmax, %ls}, [%r9 + 0];
    ld.shared.v2.f32 {%ms, %ls}, [%r9 + 1024]; setp.gt.f32 %p1, %ls, 0.0; @%p1 max.f32 %mmax, %mmax, %ms;
    ld.shared.v2.f32 {%ms, %ls}, [%r9 + 2048]; setp.gt.f32 %p1, %ls, 0.0; @%p1 max.f32 %mmax, %mmax, %ms;
    ld.shared.v2.f32 {%ms, %ls}, [%r9 + 3072]; setp.gt.f32 %p1, %ls, 0.0; @%p1 max.f32 %mmax, %mmax, %ms;
    mov.f32 %ltot, 0.0; mov.f32 %f0, 0.0; mov.f32 %f1, 0.0; mov.f32 %f2, 0.0; mov.f32 %f3, 0.0;
    shl.b32 %r3, %r2, 9; shl.b32 %r4, %lane, 4; add.u32 %r3, %r3, %r4; add.u32 %r3, %sk0, %r3;
    mov.u32 %r5, 0;
L_D4W_MS:
    setp.ge.u32 %p0, %r5, 4; @%p0 bra L_D4W_MOUT;
    shl.b32 %r6, %r5, 10; add.u32 %sptr, %r9, %r6;
    ld.shared.v2.f32 {%ms, %ls}, [%sptr];
    setp.gt.f32 %p1, %ls, 0.0; @!%p1 bra L_D4W_MSN;
    sub.rn.f32 %df, %ms, %mmax; mul.rn.f32 %df, %df, 0f3FB8AA3B; ex2.approx.f32 %w, %df;
    fma.rn.f32 %ltot, %ls, %w, %ltot;
    shl.b32 %r7, %r5, 13; add.u32 %sptr, %r3, %r7;
    ld.shared.v4.f32 {%t0f, %t1f, %t2f, %t3f}, [%sptr];
    fma.rn.f32 %f0, %t0f, %w, %f0; fma.rn.f32 %f1, %t1f, %w, %f1;
    fma.rn.f32 %f2, %t2f, %w, %f2; fma.rn.f32 %f3, %t3f, %w, %f3;
L_D4W_MSN:
    add.u32 %r5, %r5, 1; bra L_D4W_MS;
L_D4W_MOUT:
    div.rn.f32 %f0, %f0, %ltot; div.rn.f32 %f1, %f1, %ltot;
    div.rn.f32 %f2, %f2, %ltot; div.rn.f32 %f3, %f3, %ltot;
    add.u32 %r6, %r20, %r2; // hq
    mul.lo.u32 %r7, %m, %nq; add.u32 %r7, %r7, %r6; shl.b32 %r7, %r7, 7; shl.b32 %r4, %lane, 2; add.u32 %r7, %r7, %r4;
    mul.wide.u32 %off, %r7, 4; add.u64 %addr, %pg, %off; ld.global.nc.v4.f32 {%g0, %g1, %g2, %g3}, [%addr];
    mul.rn.f32 %df, %g0, 0fBFB8AA3B; ex2.approx.f32 %df, %df; add.rn.f32 %df, %df, 1.0; rcp.approx.f32 %df, %df; mul.rn.f32 %f0, %f0, %df;
    mul.rn.f32 %df, %g1, 0fBFB8AA3B; ex2.approx.f32 %df, %df; add.rn.f32 %df, %df, 1.0; rcp.approx.f32 %df, %df; mul.rn.f32 %f1, %f1, %df;
    mul.rn.f32 %df, %g2, 0fBFB8AA3B; ex2.approx.f32 %df, %df; add.rn.f32 %df, %df, 1.0; rcp.approx.f32 %df, %df; mul.rn.f32 %f2, %f2, %df;
    mul.rn.f32 %df, %g3, 0fBFB8AA3B; ex2.approx.f32 %df, %df; add.rn.f32 %df, %df, 1.0; rcp.approx.f32 %df, %df; mul.rn.f32 %f3, %f3, %df;
    add.u64 %addr, %pout, %off; st.global.v4.f32 [%addr], {%f0, %f1, %f2, %f3};
    add.u32 %r2, %r2, 4; bra L_D4W_MH;
L_D4W_EXIT:
    ret;
}
"#;
