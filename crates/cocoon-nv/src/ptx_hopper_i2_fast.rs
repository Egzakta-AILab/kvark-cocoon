//! Isolated Hopper SM90a Block-Library Fast Kernels for Inkling-2 & Relative-Bias Sink GQA (`ptx_hopper_i2_fast`).
//!
//! 1. `q_blocks_f32_to_fp16_vec`              - Vectorized F32->FP16 activation pre-converter
//! 2. `q_blocks_i2_gqa_rel_sink_dec_sk8`      - 1-warp Split-KV=8 GQA decode (zero bar.sync, 0-ULP BI)
//! 3. `q_blocks_i2_gqa_rel_sink_dec_merge`    - Deterministic Split-KV=8 LSE merge + sigmoid gate
//! 4. `q_blocks_nvfp4_moe_wgmma_gu_f16_3s`    - 3-stage cp.async.cg + FP16-WGMMA NVFP4 MoE GU+Softcap -> FP16 act
//! 5. `q_blocks_nvfp4_moe_wgmma_down_f16_3s`  - 3-stage cp.async.cg + FP16-WGMMA NVFP4 MoE Down
//! 6. `q_blocks_mxfp8_moe_wgmma_gu_f16_3s`    - 3-stage cp.async.cg + FP16-WGMMA MXFP8 MoE GU+Softcap -> FP16 act
//! 7. `q_blocks_mxfp8_moe_wgmma_down_f16_3s`  - 3-stage cp.async.cg + FP16-WGMMA MXFP8 MoE Down
//! 8. `q_blocks_bf16_k64_dual_wgmma`          - Single-shot K=64 dual BF16 WGMMA (loop controllers)
//! 9. `q_blocks_i2_gqa_rel_sink_prefill_wgmma`- Hopper WGMMA FlashAttention (BQ=64, BKV=32, d=128) + Toeplitz rel-bias
//!
//! Pure ASCII PTX 8.4 (`sm_90a`), explicit `.rn` rounding on every FP32 op.

pub const HOPPER_I2_FAST_PTX: &str = r#"
.version 8.4
.target sm_90a
.address_size 64

.extern .shared .align 1024 .b8 s_dyn[];

// 1. q_blocks_f32_to_fp16_vec: vectorized F32 -> FP16 converter (4 elems/thread)
.visible .entry q_blocks_f32_to_fp16_vec(
    .param .u64 p_src, .param .u64 p_dst, .param .u32 p_n
) {
    .reg .pred %p0;
    .reg .u32 %r0, %r1, %r2;
    .reg .u64 %rd0, %rd1, %rd2, %rd3;
    .reg .f32 %f0, %f1, %f2, %f3;
    .reg .b32 %h0, %h1;
    ld.param.u64 %rd0, [p_src]; ld.param.u64 %rd1, [p_dst]; ld.param.u32 %r2, [p_n];
    mov.u32 %r0, %ctaid.x; mov.u32 %r1, %tid.x; mad.lo.u32 %r0, %r0, 256, %r1; shl.b32 %r0, %r0, 2;
    setp.ge.u32 %p0, %r0, %r2; @%p0 bra L_F2H_EXIT;
    cvt.u64.u32 %rd2, %r0; shl.b64 %rd3, %rd2, 2; add.u64 %rd0, %rd0, %rd3;
    shl.b64 %rd3, %rd2, 1; add.u64 %rd1, %rd1, %rd3;
    ld.global.nc.v4.f32 {%f0, %f1, %f2, %f3}, [%rd0];
    cvt.rn.f16x2.f32 %h0, %f1, %f0; cvt.rn.f16x2.f32 %h1, %f3, %f2;
    st.global.v2.b32 [%rd1], {%h0, %h1};
L_F2H_EXIT:
    ret;
}

// 2. q_blocks_i2_gqa_rel_sink_dec_sk8
//    1-warp-per-head fixed Split-KV=8 Relative-Bias Per-Token-Sink GQA Decode (hd=128).
//    Grid: (nq, M, 8), Block: (32, 1, 1). Part stride = 132 floats (528 B).
.visible .entry q_blocks_i2_gqa_rel_sink_dec_sk8(
    .param .u64 p_q, .param .u64 p_r, .param .u64 p_sinks, .param .u64 p_rel_proj_t,
    .param .u64 p_k_cache, .param .u64 p_v_cache, .param .u64 p_part, .param .u64 p_meta,
    .param .u32 p_nq, .param .u32 p_nkv, .param .u32 p_window, .param .u32 p_rel_extent,
    .param .u64 p_kv_stride, .param .u32 p_batched, .param .u32 p_pos_off
) {
    .reg .pred %p<8>;
    .reg .u32 %lane, %hq, %m, %sk, %nq, %nkv, %win, %rel_ext, %bat, %pos_off;
    .reg .u32 %sid, %pos, %grp, %hkv, %t_start, %tot, %per, %t0, %t1, %t, %dist, %r0, %r1;
    .reg .u32 %pk0, %pk1, %bf;
    .reg .u16 %u16;
    .reg .u64 %pq, %pr, %psk, %prpt, %pkc, %pvc, %ppart, %pmeta, %kv_stride;
    .reg .u64 %slot_off, %kbase, %vbase, %kv_row_b, %addr, %off;
    .reg .f32 %q0, %q1, %q2, %q3, %rv, %k0, %k1, %k2, %k3, %v0, %v1, %v2, %v3;
    .reg .f32 %acc0, %acc1, %acc2, %acc3, %dot, %rb, %o, %sc, %m_cur, %l_cur, %m_new, %alpha, %w, %diff;

    ld.param.u64 %pq, [p_q]; ld.param.u64 %pr, [p_r]; ld.param.u64 %psk, [p_sinks]; ld.param.u64 %prpt, [p_rel_proj_t];
    ld.param.u64 %pkc, [p_k_cache]; ld.param.u64 %pvc, [p_v_cache]; ld.param.u64 %ppart, [p_part]; ld.param.u64 %pmeta, [p_meta];
    ld.param.u32 %nq, [p_nq]; ld.param.u32 %nkv, [p_nkv]; ld.param.u32 %win, [p_window]; ld.param.u32 %rel_ext, [p_rel_extent];
    ld.param.u64 %kv_stride, [p_kv_stride]; ld.param.u32 %bat, [p_batched]; ld.param.u32 %pos_off, [p_pos_off];

    mov.u32 %lane, %tid.x; mov.u32 %hq, %ctaid.x; mov.u32 %m, %ctaid.y; mov.u32 %sk, %ctaid.z;
    setp.ne.u32 %p0, %bat, 0; @%p0 bra L_D8_BAT;
    mov.u32 %sid, 0; ld.global.u32 %pos, [%pmeta]; add.u32 %pos, %pos, %m; bra L_D8_META;
L_D8_BAT:
    mul.wide.u32 %off, %m, 4; add.u64 %addr, %pmeta, %off; ld.global.u32 %sid, [%addr];
    cvt.u64.u32 %off, %pos_off; add.u64 %addr, %addr, %off; ld.global.u32 %pos, [%addr];
L_D8_META:
    div.u32 %grp, %nq, %nkv; div.u32 %hkv, %hq, %grp;
    mul.lo.u32 %r0, %m, %nq; add.u32 %r0, %r0, %hq;
    shl.b32 %r1, %r0, 7; shl.b32 %r0, %lane, 2; add.u32 %r1, %r1, %r0;
    mul.wide.u32 %off, %r1, 4; add.u64 %addr, %pq, %off;
    ld.global.nc.v4.f32 {%q0, %q1, %q2, %q3}, [%addr];

    mov.f32 %rv, 0.0;
    setp.lt.u32 %p1, %lane, 16; @!%p1 bra L_D8_R_OK;
    mul.lo.u32 %r0, %m, %nq; add.u32 %r0, %r0, %hq; shl.b32 %r0, %r0, 4; add.u32 %r0, %r0, %lane;
    mul.wide.u32 %off, %r0, 4; add.u64 %addr, %pr, %off; ld.global.nc.f32 %rv, [%addr];
L_D8_R_OK:
    mov.f32 %acc0, 0.0; mov.f32 %acc1, 0.0; mov.f32 %acc2, 0.0; mov.f32 %acc3, 0.0;
    setp.eq.u32 %p2, %sk, 0; @!%p2 bra L_D8_NSK;
    mul.lo.u32 %r0, %m, %nq; add.u32 %r0, %r0, %hq; mul.wide.u32 %off, %r0, 4;
    add.u64 %addr, %psk, %off; ld.global.nc.f32 %m_cur, [%addr]; mov.f32 %l_cur, 1.0; bra L_D8_WIN;
L_D8_NSK:
    mov.f32 %m_cur, 0fF149F2CA; mov.f32 %l_cur, 0.0;
L_D8_WIN:
    mov.u32 %t_start, 0; add.u32 %r0, %pos, 1;
    setp.gt.u32 %p3, %win, 0; @!%p3 bra L_D8_RNG;
    setp.gt.u32 %p4, %r0, %win; @%p4 sub.u32 %t_start, %r0, %win;
L_D8_RNG:
    sub.u32 %tot, %r0, %t_start; add.u32 %per, %tot, 7; shr.u32 %per, %per, 3;
    mul.lo.u32 %t0, %sk, %per; add.u32 %t0, %t_start, %t0;
    add.u32 %t1, %t0, %per; min.u32 %t1, %t1, %r0;
    cvt.u64.u32 %slot_off, %sid; mul.lo.u64 %slot_off, %slot_off, %kv_stride;
    shl.b32 %r0, %hkv, 7; shl.b32 %r1, %lane, 2; add.u32 %r0, %r0, %r1; mul.wide.u32 %off, %r0, 2;
    add.u64 %kbase, %pkc, %slot_off; add.u64 %kbase, %kbase, %off;
    add.u64 %vbase, %pvc, %slot_off; add.u64 %vbase, %vbase, %off;
    shl.b32 %r0, %nkv, 8; cvt.u64.u32 %kv_row_b, %r0;
    mov.u32 %t, %t0;
L_D8_LP:
    setp.ge.u32 %p3, %t, %t1; @%p3 bra L_D8_ST;
    cvt.u64.u32 %off, %t; mul.lo.u64 %off, %off, %kv_row_b; add.u64 %addr, %kbase, %off;
    ld.global.nc.v2.u32 {%pk0, %pk1}, [%addr];
    shl.b32 %bf, %pk0, 16; mov.b32 %k0, %bf; and.b32 %bf, %pk0, 0xFFFF0000; mov.b32 %k1, %bf;
    shl.b32 %bf, %pk1, 16; mov.b32 %k2, %bf; and.b32 %bf, %pk1, 0xFFFF0000; mov.b32 %k3, %bf;
    mul.rn.f32 %dot, %q0, %k0; fma.rn.f32 %dot, %q1, %k1, %dot; fma.rn.f32 %dot, %q2, %k2, %dot; fma.rn.f32 %dot, %q3, %k3, %dot;
    shfl.sync.bfly.b32 %o, %dot, 16, 31, 0xffffffff; add.rn.f32 %dot, %dot, %o;
    shfl.sync.bfly.b32 %o, %dot,  8, 31, 0xffffffff; add.rn.f32 %dot, %dot, %o;
    shfl.sync.bfly.b32 %o, %dot,  4, 31, 0xffffffff; add.rn.f32 %dot, %dot, %o;
    shfl.sync.bfly.b32 %o, %dot,  2, 31, 0xffffffff; add.rn.f32 %dot, %dot, %o;
    shfl.sync.bfly.b32 %o, %dot,  1, 31, 0xffffffff; add.rn.f32 %dot, %dot, %o;
    sub.u32 %dist, %pos, %t; setp.lt.u32 %p4, %dist, %rel_ext; and.pred %p5, %p1, %p4;
    mov.f32 %rb, 0.0; @!%p5 bra L_D8_RB_RED;
    shl.b32 %r0, %dist, 4; add.u32 %r0, %r0, %lane; mul.wide.u32 %off, %r0, 2; add.u64 %addr, %prpt, %off;
    ld.global.nc.u16 %u16, [%addr]; cvt.u32.u16 %bf, %u16; shl.b32 %bf, %bf, 16; mov.b32 %rb, %bf;
    mul.rn.f32 %rb, %rv, %rb;
L_D8_RB_RED:
    shfl.sync.bfly.b32 %o, %rb, 8, 31, 0xffffffff; add.rn.f32 %rb, %rb, %o;
    shfl.sync.bfly.b32 %o, %rb, 4, 31, 0xffffffff; add.rn.f32 %rb, %rb, %o;
    shfl.sync.bfly.b32 %o, %rb, 2, 31, 0xffffffff; add.rn.f32 %rb, %rb, %o;
    shfl.sync.bfly.b32 %o, %rb, 1, 31, 0xffffffff; add.rn.f32 %rb, %rb, %o;
    shfl.sync.idx.b32 %rb, %rb, 0, 31, 0xffffffff;
    fma.rn.f32 %sc, %dot, 0f3DB504F3, %rb;
    setp.eq.f32 %p6, %l_cur, 0.0;
    max.f32 %m_new, %m_cur, %sc; selp.f32 %m_new, %sc, %m_new, %p6;
    sub.rn.f32 %diff, %m_cur, %m_new; mul.rn.f32 %diff, %diff, 0f3FB8AA3B; ex2.approx.f32 %alpha, %diff; selp.f32 %alpha, 0.0, %alpha, %p6;
    sub.rn.f32 %diff, %sc, %m_new; mul.rn.f32 %diff, %diff, 0f3FB8AA3B; ex2.approx.f32 %w, %diff;
    cvt.u64.u32 %off, %t; mul.lo.u64 %off, %off, %kv_row_b; add.u64 %addr, %vbase, %off;
    ld.global.nc.v2.u32 {%pk0, %pk1}, [%addr];
    shl.b32 %bf, %pk0, 16; mov.b32 %v0, %bf; and.b32 %bf, %pk0, 0xFFFF0000; mov.b32 %v1, %bf;
    shl.b32 %bf, %pk1, 16; mov.b32 %v2, %bf; and.b32 %bf, %pk1, 0xFFFF0000; mov.b32 %v3, %bf;
    mul.rn.f32 %acc0, %acc0, %alpha; fma.rn.f32 %acc0, %w, %v0, %acc0;
    mul.rn.f32 %acc1, %acc1, %alpha; fma.rn.f32 %acc1, %w, %v1, %acc1;
    mul.rn.f32 %acc2, %acc2, %alpha; fma.rn.f32 %acc2, %w, %v2, %acc2;
    mul.rn.f32 %acc3, %acc3, %alpha; fma.rn.f32 %acc3, %w, %v3, %acc3;
    fma.rn.f32 %l_cur, %l_cur, %alpha, %w; mov.f32 %m_cur, %m_new;
    add.u32 %t, %t, 1; bra L_D8_LP;
L_D8_ST:
    mul.lo.u32 %r0, %m, %nq; add.u32 %r0, %r0, %hq; shl.b32 %r0, %r0, 3; add.u32 %r0, %r0, %sk;
    mul.wide.u32 %off, %r0, 528; add.u64 %addr, %ppart, %off;
    setp.eq.u32 %p0, %lane, 0; @%p0 st.global.v2.f32 [%addr], {%m_cur, %l_cur};
    shl.b32 %r1, %lane, 4; add.u32 %r1, %r1, 16; cvt.u64.u32 %off, %r1; add.u64 %addr, %addr, %off;
    st.global.v4.f32 [%addr], {%acc0, %acc1, %acc2, %acc3};
    ret;
}

// 3. q_blocks_i2_gqa_rel_sink_dec_merge
.visible .entry q_blocks_i2_gqa_rel_sink_dec_merge(
    .param .u64 p_part, .param .u64 p_gate, .param .u64 p_out, .param .u32 p_nq
) {
    .reg .pred %p<4>;
    .reg .u32 %lane, %hq, %m, %nq, %s, %r0, %r1;
    .reg .u64 %ppart, %pg, %pout, %base, %addr, %off;
    .reg .f32 %ms, %ls, %mmax, %ltot, %w, %diff;
    .reg .f32 %a0, %a1, %a2, %a3, %t0, %t1, %t2, %t3, %g0, %g1, %g2, %g3, %o;
    ld.param.u64 %ppart, [p_part]; ld.param.u64 %pg, [p_gate]; ld.param.u64 %pout, [p_out]; ld.param.u32 %nq, [p_nq];
    mov.u32 %lane, %tid.x; mov.u32 %hq, %ctaid.x; mov.u32 %m, %ctaid.y;
    mul.lo.u32 %r0, %m, %nq; add.u32 %r0, %r0, %hq; shl.b32 %r0, %r0, 3;
    mul.wide.u32 %off, %r0, 528; add.u64 %base, %ppart, %off;
    ld.global.v2.f32 {%mmax, %ls}, [%base]; mov.u32 %s, 1;
L_MG_MAX:
    setp.ge.u32 %p0, %s, 8; @%p0 bra L_MG_SUM_INIT;
    mul.wide.u32 %off, %s, 528; add.u64 %addr, %base, %off;
    ld.global.v2.f32 {%ms, %ls}, [%addr];
    setp.gt.f32 %p1, %ls, 0.0; @%p1 max.f32 %mmax, %mmax, %ms;
    add.u32 %s, %s, 1; bra L_MG_MAX;
L_MG_SUM_INIT:
    mov.f32 %ltot, 0.0; mov.f32 %a0, 0.0; mov.f32 %a1, 0.0; mov.f32 %a2, 0.0; mov.f32 %a3, 0.0;
    shl.b32 %r1, %lane, 4; add.u32 %r1, %r1, 16; cvt.u64.u32 %off, %r1; mov.u32 %s, 0;
L_MG_SUM:
    setp.ge.u32 %p0, %s, 8; @%p0 bra L_MG_OUT;
    mul.wide.u32 %addr, %s, 528; add.u64 %addr, %base, %addr;
    ld.global.v2.f32 {%ms, %ls}, [%addr];
    setp.gt.f32 %p1, %ls, 0.0; @!%p1 bra L_MG_NXT;
    sub.rn.f32 %diff, %ms, %mmax; mul.rn.f32 %diff, %diff, 0f3FB8AA3B; ex2.approx.f32 %w, %diff;
    fma.rn.f32 %ltot, %ls, %w, %ltot;
    add.u64 %addr, %addr, %off; ld.global.v4.f32 {%t0, %t1, %t2, %t3}, [%addr];
    fma.rn.f32 %a0, %t0, %w, %a0; fma.rn.f32 %a1, %t1, %w, %a1;
    fma.rn.f32 %a2, %t2, %w, %a2; fma.rn.f32 %a3, %t3, %w, %a3;
L_MG_NXT:
    add.u32 %s, %s, 1; bra L_MG_SUM;
L_MG_OUT:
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

// 8. q_blocks_bf16_k64_dual_wgmma: single-shot K=64 dual BF16 WGMMA (BN=64, BM=64, 0-ULP BI)
//    Grid: (N/64, ceil(M/64), 1), Block: (128, 1, 1). Static SMEM = 24 KiB.
.visible .entry q_blocks_bf16_k64_dual_wgmma(
    .param .u64 p_x, .param .u64 p_w0, .param .u64 p_o0, .param .u64 p_w1, .param .u64 p_o1,
    .param .u32 p_M, .param .u32 p_N
) {
    .shared .align 1024 .b8 s_x[8192];
    .shared .align 1024 .b8 s_w0[8192];
    .shared .align 1024 .b8 s_w1[8192];
    .reg .pred %p<6>;
    .reg .u32 %r<28>;
    .reg .u64 %rd<20>, %rd_da, %rd_db0, %rd_db1, %rd_ta, %rd_tb, %rd_o00, %rd_o01, %rd_o10, %rd_o11;
    .reg .f32 %fa<32>, %fb<32>, %f<8>;
    .reg .b32 %hb<4>;
    ld.param.u64 %rd0, [p_x]; ld.param.u64 %rd1, [p_w0]; ld.param.u64 %rd2, [p_o0];
    ld.param.u64 %rd3, [p_w1]; ld.param.u64 %rd4, [p_o1];
    ld.param.u32 %r10, [p_M]; ld.param.u32 %r11, [p_N];
    mov.u32 %r0, %tid.x; shr.u32 %r1, %r0, 5; and.b32 %r2, %r0, 31; shr.u32 %r3, %r2, 2; and.b32 %r4, %r2, 3;
    mov.u32 %r5, %ctaid.x; shl.b32 %r5, %r5, 6; mov.u32 %r6, %ctaid.y; shl.b32 %r6, %r6, 6;
    sub.u32 %r12, %r10, %r6; min.u32 %r12, %r12, 64; sub.u32 %r13, %r10, 1;
    and.b32 %r16, %r0, 7; shr.u32 %r17, %r0, 3;
    and.b32 %r18, %r17, 7; xor.b32 %r18, %r16, %r18;
    shl.b32 %r19, %r17, 7; shl.b32 %r18, %r18, 4; add.u32 %r19, %r19, %r18; cvt.u64.u32 %rd5, %r19;
    // Load W0[64,64] & W1[64,64] BF16 via cp.async.cg (128B swizzled)
    mov.u64 %rd6, s_w0; add.u64 %rd7, %rd6, %rd5; mov.u64 %rd8, s_w1; add.u64 %rd9, %rd8, %rd5;
    shl.b32 %r20, %r16, 4; cvt.u64.u32 %rd10, %r20;
    add.u32 %r21, %r5, %r17; shl.b32 %r21, %r21, 7; cvt.u64.u32 %rd11, %r21; add.u64 %rd11, %rd11, %rd10;
    add.u64 %rd12, %rd1, %rd11; add.u64 %rd13, %rd3, %rd11;
    cp.async.cg.shared.global [%rd7 + 0], [%rd12 + 0], 16; cp.async.cg.shared.global [%rd9 + 0], [%rd13 + 0], 16;
    cp.async.cg.shared.global [%rd7 + 2048], [%rd12 + 2048], 16; cp.async.cg.shared.global [%rd9 + 2048], [%rd13 + 2048], 16;
    cp.async.cg.shared.global [%rd7 + 4096], [%rd12 + 4096], 16; cp.async.cg.shared.global [%rd9 + 4096], [%rd13 + 4096], 16;
    cp.async.cg.shared.global [%rd7 + 6144], [%rd12 + 6144], 16; cp.async.cg.shared.global [%rd9 + 6144], [%rd13 + 6144], 16;
    cp.async.commit_group;
    // Load X[64,64] F32 -> BF16 128B swizzled while W0/W1 load!
    mov.u64 %rd14, s_x; add.u64 %rd15, %rd14, %rd5;
    shl.b32 %r20, %r16, 5; cvt.u64.u32 %rd10, %r20;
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
    shl.b32 %r21, %r1, 4; add.u32 %r21, %r21, %r3; add.u32 %r22, %r21, 8;
    setp.lt.u32 %p0, %r21, %r12; setp.lt.u32 %p1, %r22, %r12;
    add.u32 %r23, %r6, %r21; add.u32 %r24, %r6, %r22;
    shl.b32 %r25, %r4, 1; add.u32 %r25, %r5, %r25; cvt.u64.u32 %rd16, %r25;
    mul.wide.u32 %rd17, %r23, %r11; add.u64 %rd17, %rd17, %rd16; shl.b64 %rd17, %rd17, 2;
    mul.wide.u32 %rd18, %r24, %r11; add.u64 %rd18, %rd18, %rd16; shl.b64 %rd18, %rd18, 2;
    add.u64 %rd_o00, %rd2, %rd17; add.u64 %rd_o01, %rd2, %rd18;
    add.u64 %rd_o10, %rd4, %rd17; add.u64 %rd_o11, %rd4, %rd18;
    @%p0 st.global.v2.f32 [%rd_o00 +   0], {%fa0, %fa1}; @%p1 st.global.v2.f32 [%rd_o01 +   0], {%fa2, %fa3}; @%p0 st.global.v2.f32 [%rd_o10 +   0], {%fb0, %fb1}; @%p1 st.global.v2.f32 [%rd_o11 +   0], {%fb2, %fb3};
    @%p0 st.global.v2.f32 [%rd_o00 +  32], {%fa4, %fa5}; @%p1 st.global.v2.f32 [%rd_o01 +  32], {%fa6, %fa7}; @%p0 st.global.v2.f32 [%rd_o10 +  32], {%fb4, %fb5}; @%p1 st.global.v2.f32 [%rd_o11 +  32], {%fb6, %fb7};
    @%p0 st.global.v2.f32 [%rd_o00 +  64], {%fa8, %fa9}; @%p1 st.global.v2.f32 [%rd_o01 +  64], {%fa10, %fa11}; @%p0 st.global.v2.f32 [%rd_o10 +  64], {%fb8, %fb9}; @%p1 st.global.v2.f32 [%rd_o11 +  64], {%fb10, %fb11};
    @%p0 st.global.v2.f32 [%rd_o00 +  96], {%fa12, %fa13}; @%p1 st.global.v2.f32 [%rd_o01 +  96], {%fa14, %fa15}; @%p0 st.global.v2.f32 [%rd_o10 +  96], {%fb12, %fb13}; @%p1 st.global.v2.f32 [%rd_o11 +  96], {%fb14, %fb15};
    @%p0 st.global.v2.f32 [%rd_o00 + 128], {%fa16, %fa17}; @%p1 st.global.v2.f32 [%rd_o01 + 128], {%fa18, %fa19}; @%p0 st.global.v2.f32 [%rd_o10 + 128], {%fb16, %fb17}; @%p1 st.global.v2.f32 [%rd_o11 + 128], {%fb18, %fb19};
    @%p0 st.global.v2.f32 [%rd_o00 + 160], {%fa20, %fa21}; @%p1 st.global.v2.f32 [%rd_o01 + 160], {%fa22, %fa23}; @%p0 st.global.v2.f32 [%rd_o10 + 160], {%fb20, %fb21}; @%p1 st.global.v2.f32 [%rd_o11 + 160], {%fb22, %fb23};
    @%p0 st.global.v2.f32 [%rd_o00 + 192], {%fa24, %fa25}; @%p1 st.global.v2.f32 [%rd_o01 + 192], {%fa26, %fa27}; @%p0 st.global.v2.f32 [%rd_o10 + 192], {%fb24, %fb25}; @%p1 st.global.v2.f32 [%rd_o11 + 192], {%fb26, %fb27};
    @%p0 st.global.v2.f32 [%rd_o00 + 224], {%fa28, %fa29}; @%p1 st.global.v2.f32 [%rd_o01 + 224], {%fa30, %fa31}; @%p0 st.global.v2.f32 [%rd_o10 + 224], {%fb28, %fb29}; @%p1 st.global.v2.f32 [%rd_o11 + 224], {%fb30, %fb31};
    ret;
}

// 9. q_blocks_i2_gqa_rel_sink_prefill_wgmma
//    Hopper SM90a WGMMA FlashAttention (BQ=64 GQA-packed, BKV=32, d=128) with per-token sink,
//    sliding window, Toeplitz SMEM relative bias (skipped when dist_min >= rel_extent),
//    and Register-A P@V overlapped behind cp.async V! Static SMEM = 31 KiB (4+ CTAs/SM).
//    Grid: (nkv, ceil(M / (64/gqa)), 1), Block: (128, 1, 1).
.visible .entry q_blocks_i2_gqa_rel_sink_prefill_wgmma(
    .param .u64 p_q, .param .u64 p_r, .param .u64 p_gate, .param .u64 p_sinks,
    .param .u64 p_rel_proj_t, .param .u64 p_k_cache, .param .u64 p_v_cache,
    .param .u64 p_out, .param .u64 p_pos_ptr,
    .param .u32 p_M, .param .u32 p_nq, .param .u32 p_nkv, .param .u32 p_window, .param .u32 p_rel_extent
) {
    .shared .align 1024 .b8 s_q[16384];
    .shared .align 1024 .b8 s_kv[8192];
    .shared .align 16 .f32 s_r[1024];
    .shared .align 16 .b8 s_rp[3072];
    .reg .pred %p<12>;
    .reg .u32 %r<48>;
    .reg .u64 %rd<28>, %rd_qa0, %rd_kv0, %rd_ta, %rd_tb, %rd_ta2, %rd_tb2, %rd_skv, %rd_o0, %rd_o1, %rd_g0, %rd_g1, %rd_sr0, %rd_sr1;
    .reg .f32 %fo<64>, %fs<16>, %fx<16>, %fm0, %fm1, %fl0, %fl1, %frb;
    .reg .b32 %pa<8>, %hb<4>, %rp0, %rp1;

    ld.param.u64 %rd0, [p_q]; ld.param.u64 %rd1, [p_gate]; ld.param.u64 %rd2, [p_k_cache];
    ld.param.u64 %rd3, [p_v_cache]; ld.param.u64 %rd4, [p_out]; ld.param.u64 %rd5, [p_pos_ptr];
    ld.global.u32 %r10, [%rd5];
    ld.param.u32 %r11, [p_M]; ld.param.u32 %r12, [p_nq]; ld.param.u32 %r13, [p_nkv];
    ld.param.u32 %r46, [p_window]; ld.param.u32 %r47, [p_rel_extent];

    mov.u32 %r0, %tid.x; shr.u32 %r1, %r0, 5; and.b32 %r2, %r0, 31;
    shr.u32 %r3, %r2, 2; and.b32 %r4, %r2, 3; shl.b32 %r14, %r4, 1;
    mov.u32 %r6, %ctaid.x; div.u32 %r15, %r12, %r13;
    mov.u32 %r30, 64; div.u32 %r31, %r30, %r15; mul.lo.u32 %r32, %r31, %r15;
    mov.u32 %r7, %ctaid.y; mul.lo.u32 %r7, %r7, %r31;
    add.u32 %r16, %r7, %r31; min.u32 %r16, %r16, %r11; add.u32 %r16, %r10, %r16;
    sub.u32 %r33, %r16, 1;
    shl.b32 %r17, %r12, 7; shl.b32 %r18, %r13, 8; cvt.u64.u32 %rd6, %r18;

    and.b32 %r19, %r0, 7; shr.u32 %r20, %r0, 3;
    and.b32 %r21, %r20, 7; xor.b32 %r21, %r19, %r21;
    shl.b32 %r22, %r20, 7; shl.b32 %r21, %r21, 4; add.u32 %r22, %r22, %r21;
    shl.b32 %r23, %r19, 3; shl.b32 %r24, %r19, 4;

    // 1. Load Q[64, 128] * (1/sqrt(128)) -> s_q[2 chunks x 8192 B] BF16 (128B swizzled)
    mov.u64 %rd7, s_q; cvt.u64.u32 %rd8, %r22; add.u64 %rd8, %rd7, %rd8;
    mul.lo.u32 %r29, %r6, %r15;
    mov.u32 %r26, 0;
L_IRF_LDQ:
    shl.b32 %r27, %r26, 4; add.u32 %r27, %r27, %r20;
    div.u32 %r28, %r27, %r15; rem.u32 %r36, %r27, %r15;
    add.u32 %r28, %r7, %r28; add.u32 %r36, %r29, %r36;
    setp.lt.u32 %p2, %r27, %r32; setp.lt.u32 %p3, %r28, %r11; and.pred %p2, %p2, %p3;
    mul.lo.u32 %r37, %r28, %r17; shl.b32 %r38, %r36, 7; add.u32 %r37, %r37, %r38; add.u32 %r37, %r37, %r23;
    cvt.u64.u32 %rd9, %r37; shl.b64 %rd9, %rd9, 2; add.u64 %rd9, %rd0, %rd9;
    mov.u32 %r39, 0;
L_IRF_LDQ_CH:
    mov.b32 %hb0, 0; mov.b32 %hb1, 0; mov.b32 %hb2, 0; mov.b32 %hb3, 0;
    @!%p2 bra L_IRF_LDQ_ST;
    ld.global.nc.v4.f32 {%fx0, %fx1, %fx2, %fx3}, [%rd9 +  0];
    ld.global.nc.v4.f32 {%fx4, %fx5, %fx6, %fx7}, [%rd9 + 16];
    mul.rn.f32 %fx0, %fx0, 0f3DB504F3; mul.rn.f32 %fx1, %fx1, 0f3DB504F3;
    mul.rn.f32 %fx2, %fx2, 0f3DB504F3; mul.rn.f32 %fx3, %fx3, 0f3DB504F3;
    mul.rn.f32 %fx4, %fx4, 0f3DB504F3; mul.rn.f32 %fx5, %fx5, 0f3DB504F3;
    mul.rn.f32 %fx6, %fx6, 0f3DB504F3; mul.rn.f32 %fx7, %fx7, 0f3DB504F3;
    cvt.rn.bf16x2.f32 %hb0, %fx1, %fx0; cvt.rn.bf16x2.f32 %hb1, %fx3, %fx2;
    cvt.rn.bf16x2.f32 %hb2, %fx5, %fx4; cvt.rn.bf16x2.f32 %hb3, %fx7, %fx6;
L_IRF_LDQ_ST:
    shl.b32 %r42, %r39, 13; cvt.u64.u32 %rd10, %r42; add.u64 %rd10, %rd8, %rd10;
    st.shared.v4.b32 [%rd10], {%hb0, %hb1, %hb2, %hb3};
    add.u64 %rd9, %rd9, 256; add.u32 %r39, %r39, 1; setp.lt.u32 %p3, %r39, 2; @%p3 bra L_IRF_LDQ_CH;
    add.u64 %rd8, %rd8, 2048; add.u32 %r26, %r26, 1; setp.lt.u32 %p3, %r26, 4; @%p3 bra L_IRF_LDQ;

    // 1b. Load R[64, 16] F32 -> s_r (128 threads x 8 floats = 1024 floats)
    ld.param.u64 %rd22, [p_r];
    shr.u32 %r27, %r0, 1; and.b32 %r26, %r0, 1; shl.b32 %r26, %r26, 3;
    div.u32 %r28, %r27, %r15; rem.u32 %r36, %r27, %r15;
    add.u32 %r28, %r7, %r28; add.u32 %r36, %r29, %r36;
    setp.lt.u32 %p2, %r27, %r32; setp.lt.u32 %p3, %r28, %r11; and.pred %p2, %p2, %p3;
    mov.f32 %fx0, 0.0; mov.f32 %fx1, 0.0; mov.f32 %fx2, 0.0; mov.f32 %fx3, 0.0;
    mov.f32 %fx4, 0.0; mov.f32 %fx5, 0.0; mov.f32 %fx6, 0.0; mov.f32 %fx7, 0.0;
    @!%p2 bra L_IRF_LDR_ST;
    mul.lo.u32 %r37, %r28, %r12; add.u32 %r37, %r37, %r36; shl.b32 %r37, %r37, 4; add.u32 %r37, %r37, %r26;
    mul.wide.u32 %rd9, %r37, 4; add.u64 %rd9, %rd22, %rd9;
    ld.global.nc.v4.f32 {%fx0, %fx1, %fx2, %fx3}, [%rd9 +  0];
    ld.global.nc.v4.f32 {%fx4, %fx5, %fx6, %fx7}, [%rd9 + 16];
L_IRF_LDR_ST:
    shl.b32 %r37, %r0, 5; cvt.u64.u32 %rd9, %r37; mov.u64 %rd10, s_r; add.u64 %rd9, %rd10, %rd9;
    st.shared.v4.f32 [%rd9 +  0], {%fx0, %fx1, %fx2, %fx3};
    st.shared.v4.f32 [%rd9 + 16], {%fx4, %fx5, %fx6, %fx7};

    and.b64 %rd_qa0, %rd7, 0x3FFFF; shr.b64 %rd_qa0, %rd_qa0, 4; or.b64 %rd_qa0, %rd_qa0, 0x4000004000010000;
    mov.u64 %rd11, s_kv; cvt.u64.u32 %rd12, %r22; add.u64 %rd_skv, %rd11, %rd12;
    and.b64 %rd_kv0, %rd11, 0x3FFFF; shr.b64 %rd_kv0, %rd_kv0, 4; or.b64 %rd_kv0, %rd_kv0, 0x4000004000010000;
    shl.b32 %r26, %r6, 8; add.u32 %r26, %r26, %r24; cvt.u64.u32 %rd13, %r26;
    add.u64 %rd14, %rd2, %rd13; add.u64 %rd15, %rd3, %rd13;

    // Row0 = warp*16 + groupID, Row1 = Row0 + 8; load per-token sinks!
    ld.param.u64 %rd23, [p_sinks];
    ld.param.u64 %rd22, [p_rel_proj_t];
    shl.b32 %r26, %r1, 4; add.u32 %r26, %r26, %r3; add.u32 %r27, %r26, 8;
    mov.u64 %rd10, s_r;
    shl.b32 %r37, %r26, 6; cvt.u64.u32 %rd_sr0, %r37; add.u64 %rd_sr0, %rd10, %rd_sr0;
    shl.b32 %r37, %r27, 6; cvt.u64.u32 %rd_sr1, %r37; add.u64 %rd_sr1, %rd10, %rd_sr1;
    div.u32 %r28, %r26, %r15; rem.u32 %r36, %r26, %r15; add.u32 %r28, %r7, %r28; add.u32 %r36, %r29, %r36;
    setp.lt.u32 %p0, %r26, %r32; setp.lt.u32 %p2, %r28, %r11; and.pred %p0, %p0, %p2;
    add.u32 %r34, %r10, %r28;
    mov.f32 %fm0, 0.0; @!%p0 bra L_IRF_SK0;
    mul.lo.u32 %r37, %r28, %r12; add.u32 %r37, %r37, %r36; mul.wide.u32 %rd9, %r37, 4; add.u64 %rd9, %rd23, %rd9; ld.global.nc.f32 %fm0, [%rd9];
L_IRF_SK0:
    mul.lo.u32 %r37, %r28, %r17; shl.b32 %r38, %r36, 7; add.u32 %r37, %r37, %r38; add.u32 %r37, %r37, %r14;
    cvt.u64.u32 %rd9, %r37; shl.b64 %rd9, %rd9, 2; add.u64 %rd_o0, %rd4, %rd9; add.u64 %rd_g0, %rd1, %rd9;
    div.u32 %r28, %r27, %r15; rem.u32 %r36, %r27, %r15; add.u32 %r28, %r7, %r28; add.u32 %r36, %r29, %r36;
    setp.lt.u32 %p1, %r27, %r32; setp.lt.u32 %p2, %r28, %r11; and.pred %p1, %p1, %p2;
    add.u32 %r35, %r10, %r28;
    mov.f32 %fm1, 0.0; @!%p1 bra L_IRF_SK1;
    mul.lo.u32 %r37, %r28, %r12; add.u32 %r37, %r37, %r36; mul.wide.u32 %rd9, %r37, 4; add.u64 %rd9, %rd23, %rd9; ld.global.nc.f32 %fm1, [%rd9];
L_IRF_SK1:
    mul.lo.u32 %r37, %r28, %r17; shl.b32 %r38, %r36, 7; add.u32 %r37, %r37, %r38; add.u32 %r37, %r37, %r14;
    cvt.u64.u32 %rd9, %r37; shl.b64 %rd9, %rd9, 2; add.u64 %rd_o1, %rd4, %rd9; add.u64 %rd_g1, %rd1, %rd9;
    mov.f32 %fl0, 1.0; mov.f32 %fl1, 1.0;
    mov.f32 %fo0, 0.0; mov.f32 %fo1, 0.0; mov.f32 %fo2, 0.0; mov.f32 %fo3, 0.0;
    mov.f32 %fo4, 0.0; mov.f32 %fo5, 0.0; mov.f32 %fo6, 0.0; mov.f32 %fo7, 0.0;
    mov.f32 %fo8, 0.0; mov.f32 %fo9, 0.0; mov.f32 %fo10, 0.0; mov.f32 %fo11, 0.0;
    mov.f32 %fo12, 0.0; mov.f32 %fo13, 0.0; mov.f32 %fo14, 0.0; mov.f32 %fo15, 0.0;
    mov.f32 %fo16, 0.0; mov.f32 %fo17, 0.0; mov.f32 %fo18, 0.0; mov.f32 %fo19, 0.0;
    mov.f32 %fo20, 0.0; mov.f32 %fo21, 0.0; mov.f32 %fo22, 0.0; mov.f32 %fo23, 0.0;
    mov.f32 %fo24, 0.0; mov.f32 %fo25, 0.0; mov.f32 %fo26, 0.0; mov.f32 %fo27, 0.0;
    mov.f32 %fo28, 0.0; mov.f32 %fo29, 0.0; mov.f32 %fo30, 0.0; mov.f32 %fo31, 0.0;
    mov.f32 %fo32, 0.0; mov.f32 %fo33, 0.0; mov.f32 %fo34, 0.0; mov.f32 %fo35, 0.0;
    mov.f32 %fo36, 0.0; mov.f32 %fo37, 0.0; mov.f32 %fo38, 0.0; mov.f32 %fo39, 0.0;
    mov.f32 %fo40, 0.0; mov.f32 %fo41, 0.0; mov.f32 %fo42, 0.0; mov.f32 %fo43, 0.0;
    mov.f32 %fo44, 0.0; mov.f32 %fo45, 0.0; mov.f32 %fo46, 0.0; mov.f32 %fo47, 0.0;
    mov.f32 %fo48, 0.0; mov.f32 %fo49, 0.0; mov.f32 %fo50, 0.0; mov.f32 %fo51, 0.0;
    mov.f32 %fo52, 0.0; mov.f32 %fo53, 0.0; mov.f32 %fo54, 0.0; mov.f32 %fo55, 0.0;
    mov.f32 %fo56, 0.0; mov.f32 %fo57, 0.0; mov.f32 %fo58, 0.0; mov.f32 %fo59, 0.0;
    mov.f32 %fo60, 0.0; mov.f32 %fo61, 0.0; mov.f32 %fo62, 0.0; mov.f32 %fo63, 0.0;
    bar.sync 0; fence.proxy.async.shared::cta;
    // Sliding window aligned start: kv_base = ((pos + m_base + 1 - win) & ~31) when win > 0
    add.u32 %r28, %r10, %r7;
    mov.u32 %r25, 0;
    setp.gt.u32 %p2, %r46, 0; @!%p2 bra L_IRF_KV;
    add.u32 %r26, %r28, 1; setp.gt.u32 %p3, %r26, %r46; @%p3 sub.u32 %r25, %r26, %r46;
    and.b32 %r25, %r25, 0xFFFFFFE0;
L_IRF_KV:
    setp.ge.u32 %p2, %r25, %r16; @%p2 bra L_IRF_EPI;
    sub.u32 %r42, %r33, %r25;
    min.u32 %r43, %r20, %r42; add.u32 %r44, %r20, 16; min.u32 %r44, %r44, %r42;
    cvt.u64.u32 %rd9, %r25; mul.lo.u64 %rd9, %rd9, %rd6;
    add.u64 %rd24, %rd14, %rd9; add.u64 %rd25, %rd15, %rd9;
    cvt.u64.u32 %rd16, %r43; mul.lo.u64 %rd16, %rd16, %rd6;
    cvt.u64.u32 %rd17, %r44; mul.lo.u64 %rd17, %rd17, %rd6;
    // 2a. cp.async K[32, 128] -> s_kv (2 chunks x 4096 B)
    add.u64 %rd18, %rd24, %rd16; add.u64 %rd19, %rd24, %rd17;
    cp.async.cg.shared.global [%rd_skv +    0], [%rd18 +   0], 16;
    cp.async.cg.shared.global [%rd_skv + 4096], [%rd18 + 128], 16;
    cp.async.cg.shared.global [%rd_skv + 2048], [%rd19 +   0], 16;
    cp.async.cg.shared.global [%rd_skv + 6144], [%rd19 + 128], 16;
    cp.async.commit_group;
    // While K loads: check if relative bias applies to this tile -> load s_rp[96, 16] BF16!
    // dist_min = max(0, (pos + m_base) - (kv_base + 31))
    add.u32 %r36, %r25, 31; mov.u32 %r37, 0; setp.gt.u32 %p8, %r28, %r36; @%p8 sub.u32 %r37, %r28, %r36;
    setp.lt.u32 %p9, %r37, %r47;
    @!%p9 bra L_IRF_WAITK;
    // 96 rows x 32 B = 3072 B: threads 0..95 load 1 full row (2 x v4.b32 = 32 B) into s_rp!
    setp.lt.u32 %p8, %r0, 96; @!%p8 bra L_IRF_WAITK;
    add.u32 %r38, %r37, %r0; setp.lt.u32 %p8, %r38, %r47;
    mov.u64 %rd10, s_rp; shl.b32 %r39, %r0, 5; cvt.u64.u32 %rd11, %r39; add.u64 %rd10, %rd10, %rd11;
    @!%p8 bra L_IRF_RPZ;
    mul.wide.u32 %rd11, %r38, 32; add.u64 %rd11, %rd22, %rd11;
    cp.async.cg.shared.global [%rd10 +  0], [%rd11 +  0], 16;
    cp.async.cg.shared.global [%rd10 + 16], [%rd11 + 16], 16;
    bra L_IRF_WAITK;
L_IRF_RPZ:
    mov.b32 %hb0, 0; st.shared.v4.b32 [%rd10 + 0], {%hb0, %hb0, %hb0, %hb0}; st.shared.v4.b32 [%rd10 + 16], {%hb0, %hb0, %hb0, %hb0};
L_IRF_WAITK:
    cp.async.commit_group; cp.async.wait_group 0; bar.sync 0; fence.proxy.async.shared::cta;
    // 2b. S[64, 32] = Q[64, 128] @ K[32, 128]^T via 8x WGMMA m64n32k16!
    wgmma.fence.sync.aligned;
    wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {%fs0,%fs1,%fs2,%fs3,%fs4,%fs5,%fs6,%fs7,%fs8,%fs9,%fs10,%fs11,%fs12,%fs13,%fs14,%fs15}, %rd_qa0, %rd_kv0, 0, 1, 1, 0, 0;
    add.u64 %rd_ta2, %rd_qa0, 2; add.u64 %rd_tb2, %rd_kv0, 2;
    wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {%fs0,%fs1,%fs2,%fs3,%fs4,%fs5,%fs6,%fs7,%fs8,%fs9,%fs10,%fs11,%fs12,%fs13,%fs14,%fs15}, %rd_ta2, %rd_tb2, 1, 1, 1, 0, 0;
    add.u64 %rd_ta2, %rd_qa0, 4; add.u64 %rd_tb2, %rd_kv0, 4;
    wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {%fs0,%fs1,%fs2,%fs3,%fs4,%fs5,%fs6,%fs7,%fs8,%fs9,%fs10,%fs11,%fs12,%fs13,%fs14,%fs15}, %rd_ta2, %rd_tb2, 1, 1, 1, 0, 0;
    add.u64 %rd_ta2, %rd_qa0, 6; add.u64 %rd_tb2, %rd_kv0, 6;
    wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {%fs0,%fs1,%fs2,%fs3,%fs4,%fs5,%fs6,%fs7,%fs8,%fs9,%fs10,%fs11,%fs12,%fs13,%fs14,%fs15}, %rd_ta2, %rd_tb2, 1, 1, 1, 0, 0;
    add.u64 %rd_ta, %rd_qa0, 512; add.u64 %rd_tb, %rd_kv0, 256;
    wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {%fs0,%fs1,%fs2,%fs3,%fs4,%fs5,%fs6,%fs7,%fs8,%fs9,%fs10,%fs11,%fs12,%fs13,%fs14,%fs15}, %rd_ta, %rd_tb, 1, 1, 1, 0, 0;
    add.u64 %rd_ta2, %rd_ta, 2; add.u64 %rd_tb2, %rd_tb, 2;
    wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {%fs0,%fs1,%fs2,%fs3,%fs4,%fs5,%fs6,%fs7,%fs8,%fs9,%fs10,%fs11,%fs12,%fs13,%fs14,%fs15}, %rd_ta2, %rd_tb2, 1, 1, 1, 0, 0;
    add.u64 %rd_ta2, %rd_ta, 4; add.u64 %rd_tb2, %rd_tb, 4;
    wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {%fs0,%fs1,%fs2,%fs3,%fs4,%fs5,%fs6,%fs7,%fs8,%fs9,%fs10,%fs11,%fs12,%fs13,%fs14,%fs15}, %rd_ta2, %rd_tb2, 1, 1, 1, 0, 0;
    add.u64 %rd_ta2, %rd_ta, 6; add.u64 %rd_tb2, %rd_tb, 6;
    wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {%fs0,%fs1,%fs2,%fs3,%fs4,%fs5,%fs6,%fs7,%fs8,%fs9,%fs10,%fs11,%fs12,%fs13,%fs14,%fs15}, %rd_ta2, %rd_tb2, 1, 1, 1, 0, 0;
    wgmma.commit_group.sync.aligned; wgmma.wait_group.sync.aligned 0; bar.sync 0;
    // 2c. Launch cp.async V[32, 128] -> s_kv NOW so rel-bias + softmax + O-rescale overlap 100%!
    add.u64 %rd18, %rd25, %rd16; add.u64 %rd19, %rd25, %rd17;
    cp.async.cg.shared.global [%rd_skv +    0], [%rd18 +   0], 16;
    cp.async.cg.shared.global [%rd_skv + 4096], [%rd18 + 128], 16;
    cp.async.cg.shared.global [%rd_skv + 2048], [%rd19 +   0], 16;
    cp.async.cg.shared.global [%rd_skv + 6144], [%rd19 + 128], 16;
    cp.async.commit_group;
    // 2d. Add Toeplitz relative bias (from s_r + s_rp) + causal/window mask!
    add.u32 %r40, %r25, %r14;
    mov.f32 %fx15, 0fF149F2CA;
    @!%p9 bra L_IRF_MASK_ONLY;
    mov.u64 %rd10, s_rp;
    ld.shared.v4.f32 {%fx0, %fx1, %fx2, %fx3}, [%rd_sr0 +  0];
    ld.shared.v4.f32 {%fx4, %fx5, %fx6, %fx7}, [%rd_sr0 + 16];
    ld.shared.v4.f32 {%fx8, %fx9, %fx10, %fx11}, [%rd_sr0 + 32];
    ld.shared.v4.f32 {%fx12, %fx13, %fx14, %fx15}, [%rd_sr0 + 48];
    add.u32 %r41, %r40, 0;
    setp.le.u32 %p4, %r41, %r34; @!%p4 bra L_IRF_RB0_0;
    sub.u32 %r42, %r34, %r41;
    setp.lt.u32 %p5, %r42, %r47; @!%p5 bra L_IRF_RB0_0;
    sub.u32 %r42, %r42, %r37; shl.b32 %r42, %r42, 5; cvt.u64.u32 %rd11, %r42; add.u64 %rd11, %rd10, %rd11;
    ld.shared.v4.u32 {%hb0, %hb1, %hb2, %hb3}, [%rd11 + 0];
    shl.b32 %rp0, %hb0, 16; mov.b32 %frb, %rp0; fma.rn.f32 %fs0, %fx0, %frb, %fs0;
    and.b32 %rp0, %hb0, 0xFFFF0000; mov.b32 %frb, %rp0; fma.rn.f32 %fs0, %fx1, %frb, %fs0;
    shl.b32 %rp0, %hb1, 16; mov.b32 %frb, %rp0; fma.rn.f32 %fs0, %fx2, %frb, %fs0;
    and.b32 %rp0, %hb1, 0xFFFF0000; mov.b32 %frb, %rp0; fma.rn.f32 %fs0, %fx3, %frb, %fs0;
    shl.b32 %rp0, %hb2, 16; mov.b32 %frb, %rp0; fma.rn.f32 %fs0, %fx4, %frb, %fs0;
    and.b32 %rp0, %hb2, 0xFFFF0000; mov.b32 %frb, %rp0; fma.rn.f32 %fs0, %fx5, %frb, %fs0;
    shl.b32 %rp0, %hb3, 16; mov.b32 %frb, %rp0; fma.rn.f32 %fs0, %fx6, %frb, %fs0;
    and.b32 %rp0, %hb3, 0xFFFF0000; mov.b32 %frb, %rp0; fma.rn.f32 %fs0, %fx7, %frb, %fs0;
    ld.shared.v4.u32 {%hb0, %hb1, %hb2, %hb3}, [%rd11 + 16];
    shl.b32 %rp0, %hb0, 16; mov.b32 %frb, %rp0; fma.rn.f32 %fs0, %fx8, %frb, %fs0;
    and.b32 %rp0, %hb0, 0xFFFF0000; mov.b32 %frb, %rp0; fma.rn.f32 %fs0, %fx9, %frb, %fs0;
    shl.b32 %rp0, %hb1, 16; mov.b32 %frb, %rp0; fma.rn.f32 %fs0, %fx10, %frb, %fs0;
    and.b32 %rp0, %hb1, 0xFFFF0000; mov.b32 %frb, %rp0; fma.rn.f32 %fs0, %fx11, %frb, %fs0;
    shl.b32 %rp0, %hb2, 16; mov.b32 %frb, %rp0; fma.rn.f32 %fs0, %fx12, %frb, %fs0;
    and.b32 %rp0, %hb2, 0xFFFF0000; mov.b32 %frb, %rp0; fma.rn.f32 %fs0, %fx13, %frb, %fs0;
    shl.b32 %rp0, %hb3, 16; mov.b32 %frb, %rp0; fma.rn.f32 %fs0, %fx14, %frb, %fs0;
    and.b32 %rp0, %hb3, 0xFFFF0000; mov.b32 %frb, %rp0; fma.rn.f32 %fs0, %fx15, %frb, %fs0;
L_IRF_RB0_0:
    add.u32 %r41, %r40, 1;
    setp.le.u32 %p4, %r41, %r34; @!%p4 bra L_IRF_RB0_1;
    sub.u32 %r42, %r34, %r41;
    setp.lt.u32 %p5, %r42, %r47; @!%p5 bra L_IRF_RB0_1;
    sub.u32 %r42, %r42, %r37; shl.b32 %r42, %r42, 5; cvt.u64.u32 %rd11, %r42; add.u64 %rd11, %rd10, %rd11;
    ld.shared.v4.u32 {%hb0, %hb1, %hb2, %hb3}, [%rd11 + 0];
    shl.b32 %rp0, %hb0, 16; mov.b32 %frb, %rp0; fma.rn.f32 %fs1, %fx0, %frb, %fs1;
    and.b32 %rp0, %hb0, 0xFFFF0000; mov.b32 %frb, %rp0; fma.rn.f32 %fs1, %fx1, %frb, %fs1;
    shl.b32 %rp0, %hb1, 16; mov.b32 %frb, %rp0; fma.rn.f32 %fs1, %fx2, %frb, %fs1;
    and.b32 %rp0, %hb1, 0xFFFF0000; mov.b32 %frb, %rp0; fma.rn.f32 %fs1, %fx3, %frb, %fs1;
    shl.b32 %rp0, %hb2, 16; mov.b32 %frb, %rp0; fma.rn.f32 %fs1, %fx4, %frb, %fs1;
    and.b32 %rp0, %hb2, 0xFFFF0000; mov.b32 %frb, %rp0; fma.rn.f32 %fs1, %fx5, %frb, %fs1;
    shl.b32 %rp0, %hb3, 16; mov.b32 %frb, %rp0; fma.rn.f32 %fs1, %fx6, %frb, %fs1;
    and.b32 %rp0, %hb3, 0xFFFF0000; mov.b32 %frb, %rp0; fma.rn.f32 %fs1, %fx7, %frb, %fs1;
    ld.shared.v4.u32 {%hb0, %hb1, %hb2, %hb3}, [%rd11 + 16];
    shl.b32 %rp0, %hb0, 16; mov.b32 %frb, %rp0; fma.rn.f32 %fs1, %fx8, %frb, %fs1;
    and.b32 %rp0, %hb0, 0xFFFF0000; mov.b32 %frb, %rp0; fma.rn.f32 %fs1, %fx9, %frb, %fs1;
    shl.b32 %rp0, %hb1, 16; mov.b32 %frb, %rp0; fma.rn.f32 %fs1, %fx10, %frb, %fs1;
    and.b32 %rp0, %hb1, 0xFFFF0000; mov.b32 %frb, %rp0; fma.rn.f32 %fs1, %fx11, %frb, %fs1;
    shl.b32 %rp0, %hb2, 16; mov.b32 %frb, %rp0; fma.rn.f32 %fs1, %fx12, %frb, %fs1;
    and.b32 %rp0, %hb2, 0xFFFF0000; mov.b32 %frb, %rp0; fma.rn.f32 %fs1, %fx13, %frb, %fs1;
    shl.b32 %rp0, %hb3, 16; mov.b32 %frb, %rp0; fma.rn.f32 %fs1, %fx14, %frb, %fs1;
    and.b32 %rp0, %hb3, 0xFFFF0000; mov.b32 %frb, %rp0; fma.rn.f32 %fs1, %fx15, %frb, %fs1;
L_IRF_RB0_1:
    add.u32 %r41, %r40, 8;
    setp.le.u32 %p4, %r41, %r34; @!%p4 bra L_IRF_RB0_2;
    sub.u32 %r42, %r34, %r41;
    setp.lt.u32 %p5, %r42, %r47; @!%p5 bra L_IRF_RB0_2;
    sub.u32 %r42, %r42, %r37; shl.b32 %r42, %r42, 5; cvt.u64.u32 %rd11, %r42; add.u64 %rd11, %rd10, %rd11;
    ld.shared.v4.u32 {%hb0, %hb1, %hb2, %hb3}, [%rd11 + 0];
    shl.b32 %rp0, %hb0, 16; mov.b32 %frb, %rp0; fma.rn.f32 %fs4, %fx0, %frb, %fs4;
    and.b32 %rp0, %hb0, 0xFFFF0000; mov.b32 %frb, %rp0; fma.rn.f32 %fs4, %fx1, %frb, %fs4;
    shl.b32 %rp0, %hb1, 16; mov.b32 %frb, %rp0; fma.rn.f32 %fs4, %fx2, %frb, %fs4;
    and.b32 %rp0, %hb1, 0xFFFF0000; mov.b32 %frb, %rp0; fma.rn.f32 %fs4, %fx3, %frb, %fs4;
    shl.b32 %rp0, %hb2, 16; mov.b32 %frb, %rp0; fma.rn.f32 %fs4, %fx4, %frb, %fs4;
    and.b32 %rp0, %hb2, 0xFFFF0000; mov.b32 %frb, %rp0; fma.rn.f32 %fs4, %fx5, %frb, %fs4;
    shl.b32 %rp0, %hb3, 16; mov.b32 %frb, %rp0; fma.rn.f32 %fs4, %fx6, %frb, %fs4;
    and.b32 %rp0, %hb3, 0xFFFF0000; mov.b32 %frb, %rp0; fma.rn.f32 %fs4, %fx7, %frb, %fs4;
    ld.shared.v4.u32 {%hb0, %hb1, %hb2, %hb3}, [%rd11 + 16];
    shl.b32 %rp0, %hb0, 16; mov.b32 %frb, %rp0; fma.rn.f32 %fs4, %fx8, %frb, %fs4;
    and.b32 %rp0, %hb0, 0xFFFF0000; mov.b32 %frb, %rp0; fma.rn.f32 %fs4, %fx9, %frb, %fs4;
    shl.b32 %rp0, %hb1, 16; mov.b32 %frb, %rp0; fma.rn.f32 %fs4, %fx10, %frb, %fs4;
    and.b32 %rp0, %hb1, 0xFFFF0000; mov.b32 %frb, %rp0; fma.rn.f32 %fs4, %fx11, %frb, %fs4;
    shl.b32 %rp0, %hb2, 16; mov.b32 %frb, %rp0; fma.rn.f32 %fs4, %fx12, %frb, %fs4;
    and.b32 %rp0, %hb2, 0xFFFF0000; mov.b32 %frb, %rp0; fma.rn.f32 %fs4, %fx13, %frb, %fs4;
    shl.b32 %rp0, %hb3, 16; mov.b32 %frb, %rp0; fma.rn.f32 %fs4, %fx14, %frb, %fs4;
    and.b32 %rp0, %hb3, 0xFFFF0000; mov.b32 %frb, %rp0; fma.rn.f32 %fs4, %fx15, %frb, %fs4;
L_IRF_RB0_2:
    add.u32 %r41, %r40, 9;
    setp.le.u32 %p4, %r41, %r34; @!%p4 bra L_IRF_RB0_3;
    sub.u32 %r42, %r34, %r41;
    setp.lt.u32 %p5, %r42, %r47; @!%p5 bra L_IRF_RB0_3;
    sub.u32 %r42, %r42, %r37; shl.b32 %r42, %r42, 5; cvt.u64.u32 %rd11, %r42; add.u64 %rd11, %rd10, %rd11;
    ld.shared.v4.u32 {%hb0, %hb1, %hb2, %hb3}, [%rd11 + 0];
    shl.b32 %rp0, %hb0, 16; mov.b32 %frb, %rp0; fma.rn.f32 %fs5, %fx0, %frb, %fs5;
    and.b32 %rp0, %hb0, 0xFFFF0000; mov.b32 %frb, %rp0; fma.rn.f32 %fs5, %fx1, %frb, %fs5;
    shl.b32 %rp0, %hb1, 16; mov.b32 %frb, %rp0; fma.rn.f32 %fs5, %fx2, %frb, %fs5;
    and.b32 %rp0, %hb1, 0xFFFF0000; mov.b32 %frb, %rp0; fma.rn.f32 %fs5, %fx3, %frb, %fs5;
    shl.b32 %rp0, %hb2, 16; mov.b32 %frb, %rp0; fma.rn.f32 %fs5, %fx4, %frb, %fs5;
    and.b32 %rp0, %hb2, 0xFFFF0000; mov.b32 %frb, %rp0; fma.rn.f32 %fs5, %fx5, %frb, %fs5;
    shl.b32 %rp0, %hb3, 16; mov.b32 %frb, %rp0; fma.rn.f32 %fs5, %fx6, %frb, %fs5;
    and.b32 %rp0, %hb3, 0xFFFF0000; mov.b32 %frb, %rp0; fma.rn.f32 %fs5, %fx7, %frb, %fs5;
    ld.shared.v4.u32 {%hb0, %hb1, %hb2, %hb3}, [%rd11 + 16];
    shl.b32 %rp0, %hb0, 16; mov.b32 %frb, %rp0; fma.rn.f32 %fs5, %fx8, %frb, %fs5;
    and.b32 %rp0, %hb0, 0xFFFF0000; mov.b32 %frb, %rp0; fma.rn.f32 %fs5, %fx9, %frb, %fs5;
    shl.b32 %rp0, %hb1, 16; mov.b32 %frb, %rp0; fma.rn.f32 %fs5, %fx10, %frb, %fs5;
    and.b32 %rp0, %hb1, 0xFFFF0000; mov.b32 %frb, %rp0; fma.rn.f32 %fs5, %fx11, %frb, %fs5;
    shl.b32 %rp0, %hb2, 16; mov.b32 %frb, %rp0; fma.rn.f32 %fs5, %fx12, %frb, %fs5;
    and.b32 %rp0, %hb2, 0xFFFF0000; mov.b32 %frb, %rp0; fma.rn.f32 %fs5, %fx13, %frb, %fs5;
    shl.b32 %rp0, %hb3, 16; mov.b32 %frb, %rp0; fma.rn.f32 %fs5, %fx14, %frb, %fs5;
    and.b32 %rp0, %hb3, 0xFFFF0000; mov.b32 %frb, %rp0; fma.rn.f32 %fs5, %fx15, %frb, %fs5;
L_IRF_RB0_3:
    add.u32 %r41, %r40, 16;
    setp.le.u32 %p4, %r41, %r34; @!%p4 bra L_IRF_RB0_4;
    sub.u32 %r42, %r34, %r41;
    setp.lt.u32 %p5, %r42, %r47; @!%p5 bra L_IRF_RB0_4;
    sub.u32 %r42, %r42, %r37; shl.b32 %r42, %r42, 5; cvt.u64.u32 %rd11, %r42; add.u64 %rd11, %rd10, %rd11;
    ld.shared.v4.u32 {%hb0, %hb1, %hb2, %hb3}, [%rd11 + 0];
    shl.b32 %rp0, %hb0, 16; mov.b32 %frb, %rp0; fma.rn.f32 %fs8, %fx0, %frb, %fs8;
    and.b32 %rp0, %hb0, 0xFFFF0000; mov.b32 %frb, %rp0; fma.rn.f32 %fs8, %fx1, %frb, %fs8;
    shl.b32 %rp0, %hb1, 16; mov.b32 %frb, %rp0; fma.rn.f32 %fs8, %fx2, %frb, %fs8;
    and.b32 %rp0, %hb1, 0xFFFF0000; mov.b32 %frb, %rp0; fma.rn.f32 %fs8, %fx3, %frb, %fs8;
    shl.b32 %rp0, %hb2, 16; mov.b32 %frb, %rp0; fma.rn.f32 %fs8, %fx4, %frb, %fs8;
    and.b32 %rp0, %hb2, 0xFFFF0000; mov.b32 %frb, %rp0; fma.rn.f32 %fs8, %fx5, %frb, %fs8;
    shl.b32 %rp0, %hb3, 16; mov.b32 %frb, %rp0; fma.rn.f32 %fs8, %fx6, %frb, %fs8;
    and.b32 %rp0, %hb3, 0xFFFF0000; mov.b32 %frb, %rp0; fma.rn.f32 %fs8, %fx7, %frb, %fs8;
    ld.shared.v4.u32 {%hb0, %hb1, %hb2, %hb3}, [%rd11 + 16];
    shl.b32 %rp0, %hb0, 16; mov.b32 %frb, %rp0; fma.rn.f32 %fs8, %fx8, %frb, %fs8;
    and.b32 %rp0, %hb0, 0xFFFF0000; mov.b32 %frb, %rp0; fma.rn.f32 %fs8, %fx9, %frb, %fs8;
    shl.b32 %rp0, %hb1, 16; mov.b32 %frb, %rp0; fma.rn.f32 %fs8, %fx10, %frb, %fs8;
    and.b32 %rp0, %hb1, 0xFFFF0000; mov.b32 %frb, %rp0; fma.rn.f32 %fs8, %fx11, %frb, %fs8;
    shl.b32 %rp0, %hb2, 16; mov.b32 %frb, %rp0; fma.rn.f32 %fs8, %fx12, %frb, %fs8;
    and.b32 %rp0, %hb2, 0xFFFF0000; mov.b32 %frb, %rp0; fma.rn.f32 %fs8, %fx13, %frb, %fs8;
    shl.b32 %rp0, %hb3, 16; mov.b32 %frb, %rp0; fma.rn.f32 %fs8, %fx14, %frb, %fs8;
    and.b32 %rp0, %hb3, 0xFFFF0000; mov.b32 %frb, %rp0; fma.rn.f32 %fs8, %fx15, %frb, %fs8;
L_IRF_RB0_4:
    add.u32 %r41, %r40, 17;
    setp.le.u32 %p4, %r41, %r34; @!%p4 bra L_IRF_RB0_5;
    sub.u32 %r42, %r34, %r41;
    setp.lt.u32 %p5, %r42, %r47; @!%p5 bra L_IRF_RB0_5;
    sub.u32 %r42, %r42, %r37; shl.b32 %r42, %r42, 5; cvt.u64.u32 %rd11, %r42; add.u64 %rd11, %rd10, %rd11;
    ld.shared.v4.u32 {%hb0, %hb1, %hb2, %hb3}, [%rd11 + 0];
    shl.b32 %rp0, %hb0, 16; mov.b32 %frb, %rp0; fma.rn.f32 %fs9, %fx0, %frb, %fs9;
    and.b32 %rp0, %hb0, 0xFFFF0000; mov.b32 %frb, %rp0; fma.rn.f32 %fs9, %fx1, %frb, %fs9;
    shl.b32 %rp0, %hb1, 16; mov.b32 %frb, %rp0; fma.rn.f32 %fs9, %fx2, %frb, %fs9;
    and.b32 %rp0, %hb1, 0xFFFF0000; mov.b32 %frb, %rp0; fma.rn.f32 %fs9, %fx3, %frb, %fs9;
    shl.b32 %rp0, %hb2, 16; mov.b32 %frb, %rp0; fma.rn.f32 %fs9, %fx4, %frb, %fs9;
    and.b32 %rp0, %hb2, 0xFFFF0000; mov.b32 %frb, %rp0; fma.rn.f32 %fs9, %fx5, %frb, %fs9;
    shl.b32 %rp0, %hb3, 16; mov.b32 %frb, %rp0; fma.rn.f32 %fs9, %fx6, %frb, %fs9;
    and.b32 %rp0, %hb3, 0xFFFF0000; mov.b32 %frb, %rp0; fma.rn.f32 %fs9, %fx7, %frb, %fs9;
    ld.shared.v4.u32 {%hb0, %hb1, %hb2, %hb3}, [%rd11 + 16];
    shl.b32 %rp0, %hb0, 16; mov.b32 %frb, %rp0; fma.rn.f32 %fs9, %fx8, %frb, %fs9;
    and.b32 %rp0, %hb0, 0xFFFF0000; mov.b32 %frb, %rp0; fma.rn.f32 %fs9, %fx9, %frb, %fs9;
    shl.b32 %rp0, %hb1, 16; mov.b32 %frb, %rp0; fma.rn.f32 %fs9, %fx10, %frb, %fs9;
    and.b32 %rp0, %hb1, 0xFFFF0000; mov.b32 %frb, %rp0; fma.rn.f32 %fs9, %fx11, %frb, %fs9;
    shl.b32 %rp0, %hb2, 16; mov.b32 %frb, %rp0; fma.rn.f32 %fs9, %fx12, %frb, %fs9;
    and.b32 %rp0, %hb2, 0xFFFF0000; mov.b32 %frb, %rp0; fma.rn.f32 %fs9, %fx13, %frb, %fs9;
    shl.b32 %rp0, %hb3, 16; mov.b32 %frb, %rp0; fma.rn.f32 %fs9, %fx14, %frb, %fs9;
    and.b32 %rp0, %hb3, 0xFFFF0000; mov.b32 %frb, %rp0; fma.rn.f32 %fs9, %fx15, %frb, %fs9;
L_IRF_RB0_5:
    add.u32 %r41, %r40, 24;
    setp.le.u32 %p4, %r41, %r34; @!%p4 bra L_IRF_RB0_6;
    sub.u32 %r42, %r34, %r41;
    setp.lt.u32 %p5, %r42, %r47; @!%p5 bra L_IRF_RB0_6;
    sub.u32 %r42, %r42, %r37; shl.b32 %r42, %r42, 5; cvt.u64.u32 %rd11, %r42; add.u64 %rd11, %rd10, %rd11;
    ld.shared.v4.u32 {%hb0, %hb1, %hb2, %hb3}, [%rd11 + 0];
    shl.b32 %rp0, %hb0, 16; mov.b32 %frb, %rp0; fma.rn.f32 %fs12, %fx0, %frb, %fs12;
    and.b32 %rp0, %hb0, 0xFFFF0000; mov.b32 %frb, %rp0; fma.rn.f32 %fs12, %fx1, %frb, %fs12;
    shl.b32 %rp0, %hb1, 16; mov.b32 %frb, %rp0; fma.rn.f32 %fs12, %fx2, %frb, %fs12;
    and.b32 %rp0, %hb1, 0xFFFF0000; mov.b32 %frb, %rp0; fma.rn.f32 %fs12, %fx3, %frb, %fs12;
    shl.b32 %rp0, %hb2, 16; mov.b32 %frb, %rp0; fma.rn.f32 %fs12, %fx4, %frb, %fs12;
    and.b32 %rp0, %hb2, 0xFFFF0000; mov.b32 %frb, %rp0; fma.rn.f32 %fs12, %fx5, %frb, %fs12;
    shl.b32 %rp0, %hb3, 16; mov.b32 %frb, %rp0; fma.rn.f32 %fs12, %fx6, %frb, %fs12;
    and.b32 %rp0, %hb3, 0xFFFF0000; mov.b32 %frb, %rp0; fma.rn.f32 %fs12, %fx7, %frb, %fs12;
    ld.shared.v4.u32 {%hb0, %hb1, %hb2, %hb3}, [%rd11 + 16];
    shl.b32 %rp0, %hb0, 16; mov.b32 %frb, %rp0; fma.rn.f32 %fs12, %fx8, %frb, %fs12;
    and.b32 %rp0, %hb0, 0xFFFF0000; mov.b32 %frb, %rp0; fma.rn.f32 %fs12, %fx9, %frb, %fs12;
    shl.b32 %rp0, %hb1, 16; mov.b32 %frb, %rp0; fma.rn.f32 %fs12, %fx10, %frb, %fs12;
    and.b32 %rp0, %hb1, 0xFFFF0000; mov.b32 %frb, %rp0; fma.rn.f32 %fs12, %fx11, %frb, %fs12;
    shl.b32 %rp0, %hb2, 16; mov.b32 %frb, %rp0; fma.rn.f32 %fs12, %fx12, %frb, %fs12;
    and.b32 %rp0, %hb2, 0xFFFF0000; mov.b32 %frb, %rp0; fma.rn.f32 %fs12, %fx13, %frb, %fs12;
    shl.b32 %rp0, %hb3, 16; mov.b32 %frb, %rp0; fma.rn.f32 %fs12, %fx14, %frb, %fs12;
    and.b32 %rp0, %hb3, 0xFFFF0000; mov.b32 %frb, %rp0; fma.rn.f32 %fs12, %fx15, %frb, %fs12;
L_IRF_RB0_6:
    add.u32 %r41, %r40, 25;
    setp.le.u32 %p4, %r41, %r34; @!%p4 bra L_IRF_RB0_7;
    sub.u32 %r42, %r34, %r41;
    setp.lt.u32 %p5, %r42, %r47; @!%p5 bra L_IRF_RB0_7;
    sub.u32 %r42, %r42, %r37; shl.b32 %r42, %r42, 5; cvt.u64.u32 %rd11, %r42; add.u64 %rd11, %rd10, %rd11;
    ld.shared.v4.u32 {%hb0, %hb1, %hb2, %hb3}, [%rd11 + 0];
    shl.b32 %rp0, %hb0, 16; mov.b32 %frb, %rp0; fma.rn.f32 %fs13, %fx0, %frb, %fs13;
    and.b32 %rp0, %hb0, 0xFFFF0000; mov.b32 %frb, %rp0; fma.rn.f32 %fs13, %fx1, %frb, %fs13;
    shl.b32 %rp0, %hb1, 16; mov.b32 %frb, %rp0; fma.rn.f32 %fs13, %fx2, %frb, %fs13;
    and.b32 %rp0, %hb1, 0xFFFF0000; mov.b32 %frb, %rp0; fma.rn.f32 %fs13, %fx3, %frb, %fs13;
    shl.b32 %rp0, %hb2, 16; mov.b32 %frb, %rp0; fma.rn.f32 %fs13, %fx4, %frb, %fs13;
    and.b32 %rp0, %hb2, 0xFFFF0000; mov.b32 %frb, %rp0; fma.rn.f32 %fs13, %fx5, %frb, %fs13;
    shl.b32 %rp0, %hb3, 16; mov.b32 %frb, %rp0; fma.rn.f32 %fs13, %fx6, %frb, %fs13;
    and.b32 %rp0, %hb3, 0xFFFF0000; mov.b32 %frb, %rp0; fma.rn.f32 %fs13, %fx7, %frb, %fs13;
    ld.shared.v4.u32 {%hb0, %hb1, %hb2, %hb3}, [%rd11 + 16];
    shl.b32 %rp0, %hb0, 16; mov.b32 %frb, %rp0; fma.rn.f32 %fs13, %fx8, %frb, %fs13;
    and.b32 %rp0, %hb0, 0xFFFF0000; mov.b32 %frb, %rp0; fma.rn.f32 %fs13, %fx9, %frb, %fs13;
    shl.b32 %rp0, %hb1, 16; mov.b32 %frb, %rp0; fma.rn.f32 %fs13, %fx10, %frb, %fs13;
    and.b32 %rp0, %hb1, 0xFFFF0000; mov.b32 %frb, %rp0; fma.rn.f32 %fs13, %fx11, %frb, %fs13;
    shl.b32 %rp0, %hb2, 16; mov.b32 %frb, %rp0; fma.rn.f32 %fs13, %fx12, %frb, %fs13;
    and.b32 %rp0, %hb2, 0xFFFF0000; mov.b32 %frb, %rp0; fma.rn.f32 %fs13, %fx13, %frb, %fs13;
    shl.b32 %rp0, %hb3, 16; mov.b32 %frb, %rp0; fma.rn.f32 %fs13, %fx14, %frb, %fs13;
    and.b32 %rp0, %hb3, 0xFFFF0000; mov.b32 %frb, %rp0; fma.rn.f32 %fs13, %fx15, %frb, %fs13;
L_IRF_RB0_7:
    ld.shared.v4.f32 {%fx0, %fx1, %fx2, %fx3}, [%rd_sr1 +  0];
    ld.shared.v4.f32 {%fx4, %fx5, %fx6, %fx7}, [%rd_sr1 + 16];
    ld.shared.v4.f32 {%fx8, %fx9, %fx10, %fx11}, [%rd_sr1 + 32];
    ld.shared.v4.f32 {%fx12, %fx13, %fx14, %fx15}, [%rd_sr1 + 48];
    add.u32 %r41, %r40, 0;
    setp.le.u32 %p4, %r41, %r35; @!%p4 bra L_IRF_RB1_0;
    sub.u32 %r42, %r35, %r41;
    setp.lt.u32 %p5, %r42, %r47; @!%p5 bra L_IRF_RB1_0;
    sub.u32 %r42, %r42, %r37; shl.b32 %r42, %r42, 5; cvt.u64.u32 %rd11, %r42; add.u64 %rd11, %rd10, %rd11;
    ld.shared.v4.u32 {%hb0, %hb1, %hb2, %hb3}, [%rd11 + 0];
    shl.b32 %rp0, %hb0, 16; mov.b32 %frb, %rp0; fma.rn.f32 %fs2, %fx0, %frb, %fs2;
    and.b32 %rp0, %hb0, 0xFFFF0000; mov.b32 %frb, %rp0; fma.rn.f32 %fs2, %fx1, %frb, %fs2;
    shl.b32 %rp0, %hb1, 16; mov.b32 %frb, %rp0; fma.rn.f32 %fs2, %fx2, %frb, %fs2;
    and.b32 %rp0, %hb1, 0xFFFF0000; mov.b32 %frb, %rp0; fma.rn.f32 %fs2, %fx3, %frb, %fs2;
    shl.b32 %rp0, %hb2, 16; mov.b32 %frb, %rp0; fma.rn.f32 %fs2, %fx4, %frb, %fs2;
    and.b32 %rp0, %hb2, 0xFFFF0000; mov.b32 %frb, %rp0; fma.rn.f32 %fs2, %fx5, %frb, %fs2;
    shl.b32 %rp0, %hb3, 16; mov.b32 %frb, %rp0; fma.rn.f32 %fs2, %fx6, %frb, %fs2;
    and.b32 %rp0, %hb3, 0xFFFF0000; mov.b32 %frb, %rp0; fma.rn.f32 %fs2, %fx7, %frb, %fs2;
    ld.shared.v4.u32 {%hb0, %hb1, %hb2, %hb3}, [%rd11 + 16];
    shl.b32 %rp0, %hb0, 16; mov.b32 %frb, %rp0; fma.rn.f32 %fs2, %fx8, %frb, %fs2;
    and.b32 %rp0, %hb0, 0xFFFF0000; mov.b32 %frb, %rp0; fma.rn.f32 %fs2, %fx9, %frb, %fs2;
    shl.b32 %rp0, %hb1, 16; mov.b32 %frb, %rp0; fma.rn.f32 %fs2, %fx10, %frb, %fs2;
    and.b32 %rp0, %hb1, 0xFFFF0000; mov.b32 %frb, %rp0; fma.rn.f32 %fs2, %fx11, %frb, %fs2;
    shl.b32 %rp0, %hb2, 16; mov.b32 %frb, %rp0; fma.rn.f32 %fs2, %fx12, %frb, %fs2;
    and.b32 %rp0, %hb2, 0xFFFF0000; mov.b32 %frb, %rp0; fma.rn.f32 %fs2, %fx13, %frb, %fs2;
    shl.b32 %rp0, %hb3, 16; mov.b32 %frb, %rp0; fma.rn.f32 %fs2, %fx14, %frb, %fs2;
    and.b32 %rp0, %hb3, 0xFFFF0000; mov.b32 %frb, %rp0; fma.rn.f32 %fs2, %fx15, %frb, %fs2;
L_IRF_RB1_0:
    add.u32 %r41, %r40, 1;
    setp.le.u32 %p4, %r41, %r35; @!%p4 bra L_IRF_RB1_1;
    sub.u32 %r42, %r35, %r41;
    setp.lt.u32 %p5, %r42, %r47; @!%p5 bra L_IRF_RB1_1;
    sub.u32 %r42, %r42, %r37; shl.b32 %r42, %r42, 5; cvt.u64.u32 %rd11, %r42; add.u64 %rd11, %rd10, %rd11;
    ld.shared.v4.u32 {%hb0, %hb1, %hb2, %hb3}, [%rd11 + 0];
    shl.b32 %rp0, %hb0, 16; mov.b32 %frb, %rp0; fma.rn.f32 %fs3, %fx0, %frb, %fs3;
    and.b32 %rp0, %hb0, 0xFFFF0000; mov.b32 %frb, %rp0; fma.rn.f32 %fs3, %fx1, %frb, %fs3;
    shl.b32 %rp0, %hb1, 16; mov.b32 %frb, %rp0; fma.rn.f32 %fs3, %fx2, %frb, %fs3;
    and.b32 %rp0, %hb1, 0xFFFF0000; mov.b32 %frb, %rp0; fma.rn.f32 %fs3, %fx3, %frb, %fs3;
    shl.b32 %rp0, %hb2, 16; mov.b32 %frb, %rp0; fma.rn.f32 %fs3, %fx4, %frb, %fs3;
    and.b32 %rp0, %hb2, 0xFFFF0000; mov.b32 %frb, %rp0; fma.rn.f32 %fs3, %fx5, %frb, %fs3;
    shl.b32 %rp0, %hb3, 16; mov.b32 %frb, %rp0; fma.rn.f32 %fs3, %fx6, %frb, %fs3;
    and.b32 %rp0, %hb3, 0xFFFF0000; mov.b32 %frb, %rp0; fma.rn.f32 %fs3, %fx7, %frb, %fs3;
    ld.shared.v4.u32 {%hb0, %hb1, %hb2, %hb3}, [%rd11 + 16];
    shl.b32 %rp0, %hb0, 16; mov.b32 %frb, %rp0; fma.rn.f32 %fs3, %fx8, %frb, %fs3;
    and.b32 %rp0, %hb0, 0xFFFF0000; mov.b32 %frb, %rp0; fma.rn.f32 %fs3, %fx9, %frb, %fs3;
    shl.b32 %rp0, %hb1, 16; mov.b32 %frb, %rp0; fma.rn.f32 %fs3, %fx10, %frb, %fs3;
    and.b32 %rp0, %hb1, 0xFFFF0000; mov.b32 %frb, %rp0; fma.rn.f32 %fs3, %fx11, %frb, %fs3;
    shl.b32 %rp0, %hb2, 16; mov.b32 %frb, %rp0; fma.rn.f32 %fs3, %fx12, %frb, %fs3;
    and.b32 %rp0, %hb2, 0xFFFF0000; mov.b32 %frb, %rp0; fma.rn.f32 %fs3, %fx13, %frb, %fs3;
    shl.b32 %rp0, %hb3, 16; mov.b32 %frb, %rp0; fma.rn.f32 %fs3, %fx14, %frb, %fs3;
    and.b32 %rp0, %hb3, 0xFFFF0000; mov.b32 %frb, %rp0; fma.rn.f32 %fs3, %fx15, %frb, %fs3;
L_IRF_RB1_1:
    add.u32 %r41, %r40, 8;
    setp.le.u32 %p4, %r41, %r35; @!%p4 bra L_IRF_RB1_2;
    sub.u32 %r42, %r35, %r41;
    setp.lt.u32 %p5, %r42, %r47; @!%p5 bra L_IRF_RB1_2;
    sub.u32 %r42, %r42, %r37; shl.b32 %r42, %r42, 5; cvt.u64.u32 %rd11, %r42; add.u64 %rd11, %rd10, %rd11;
    ld.shared.v4.u32 {%hb0, %hb1, %hb2, %hb3}, [%rd11 + 0];
    shl.b32 %rp0, %hb0, 16; mov.b32 %frb, %rp0; fma.rn.f32 %fs6, %fx0, %frb, %fs6;
    and.b32 %rp0, %hb0, 0xFFFF0000; mov.b32 %frb, %rp0; fma.rn.f32 %fs6, %fx1, %frb, %fs6;
    shl.b32 %rp0, %hb1, 16; mov.b32 %frb, %rp0; fma.rn.f32 %fs6, %fx2, %frb, %fs6;
    and.b32 %rp0, %hb1, 0xFFFF0000; mov.b32 %frb, %rp0; fma.rn.f32 %fs6, %fx3, %frb, %fs6;
    shl.b32 %rp0, %hb2, 16; mov.b32 %frb, %rp0; fma.rn.f32 %fs6, %fx4, %frb, %fs6;
    and.b32 %rp0, %hb2, 0xFFFF0000; mov.b32 %frb, %rp0; fma.rn.f32 %fs6, %fx5, %frb, %fs6;
    shl.b32 %rp0, %hb3, 16; mov.b32 %frb, %rp0; fma.rn.f32 %fs6, %fx6, %frb, %fs6;
    and.b32 %rp0, %hb3, 0xFFFF0000; mov.b32 %frb, %rp0; fma.rn.f32 %fs6, %fx7, %frb, %fs6;
    ld.shared.v4.u32 {%hb0, %hb1, %hb2, %hb3}, [%rd11 + 16];
    shl.b32 %rp0, %hb0, 16; mov.b32 %frb, %rp0; fma.rn.f32 %fs6, %fx8, %frb, %fs6;
    and.b32 %rp0, %hb0, 0xFFFF0000; mov.b32 %frb, %rp0; fma.rn.f32 %fs6, %fx9, %frb, %fs6;
    shl.b32 %rp0, %hb1, 16; mov.b32 %frb, %rp0; fma.rn.f32 %fs6, %fx10, %frb, %fs6;
    and.b32 %rp0, %hb1, 0xFFFF0000; mov.b32 %frb, %rp0; fma.rn.f32 %fs6, %fx11, %frb, %fs6;
    shl.b32 %rp0, %hb2, 16; mov.b32 %frb, %rp0; fma.rn.f32 %fs6, %fx12, %frb, %fs6;
    and.b32 %rp0, %hb2, 0xFFFF0000; mov.b32 %frb, %rp0; fma.rn.f32 %fs6, %fx13, %frb, %fs6;
    shl.b32 %rp0, %hb3, 16; mov.b32 %frb, %rp0; fma.rn.f32 %fs6, %fx14, %frb, %fs6;
    and.b32 %rp0, %hb3, 0xFFFF0000; mov.b32 %frb, %rp0; fma.rn.f32 %fs6, %fx15, %frb, %fs6;
L_IRF_RB1_2:
    add.u32 %r41, %r40, 9;
    setp.le.u32 %p4, %r41, %r35; @!%p4 bra L_IRF_RB1_3;
    sub.u32 %r42, %r35, %r41;
    setp.lt.u32 %p5, %r42, %r47; @!%p5 bra L_IRF_RB1_3;
    sub.u32 %r42, %r42, %r37; shl.b32 %r42, %r42, 5; cvt.u64.u32 %rd11, %r42; add.u64 %rd11, %rd10, %rd11;
    ld.shared.v4.u32 {%hb0, %hb1, %hb2, %hb3}, [%rd11 + 0];
    shl.b32 %rp0, %hb0, 16; mov.b32 %frb, %rp0; fma.rn.f32 %fs7, %fx0, %frb, %fs7;
    and.b32 %rp0, %hb0, 0xFFFF0000; mov.b32 %frb, %rp0; fma.rn.f32 %fs7, %fx1, %frb, %fs7;
    shl.b32 %rp0, %hb1, 16; mov.b32 %frb, %rp0; fma.rn.f32 %fs7, %fx2, %frb, %fs7;
    and.b32 %rp0, %hb1, 0xFFFF0000; mov.b32 %frb, %rp0; fma.rn.f32 %fs7, %fx3, %frb, %fs7;
    shl.b32 %rp0, %hb2, 16; mov.b32 %frb, %rp0; fma.rn.f32 %fs7, %fx4, %frb, %fs7;
    and.b32 %rp0, %hb2, 0xFFFF0000; mov.b32 %frb, %rp0; fma.rn.f32 %fs7, %fx5, %frb, %fs7;
    shl.b32 %rp0, %hb3, 16; mov.b32 %frb, %rp0; fma.rn.f32 %fs7, %fx6, %frb, %fs7;
    and.b32 %rp0, %hb3, 0xFFFF0000; mov.b32 %frb, %rp0; fma.rn.f32 %fs7, %fx7, %frb, %fs7;
    ld.shared.v4.u32 {%hb0, %hb1, %hb2, %hb3}, [%rd11 + 16];
    shl.b32 %rp0, %hb0, 16; mov.b32 %frb, %rp0; fma.rn.f32 %fs7, %fx8, %frb, %fs7;
    and.b32 %rp0, %hb0, 0xFFFF0000; mov.b32 %frb, %rp0; fma.rn.f32 %fs7, %fx9, %frb, %fs7;
    shl.b32 %rp0, %hb1, 16; mov.b32 %frb, %rp0; fma.rn.f32 %fs7, %fx10, %frb, %fs7;
    and.b32 %rp0, %hb1, 0xFFFF0000; mov.b32 %frb, %rp0; fma.rn.f32 %fs7, %fx11, %frb, %fs7;
    shl.b32 %rp0, %hb2, 16; mov.b32 %frb, %rp0; fma.rn.f32 %fs7, %fx12, %frb, %fs7;
    and.b32 %rp0, %hb2, 0xFFFF0000; mov.b32 %frb, %rp0; fma.rn.f32 %fs7, %fx13, %frb, %fs7;
    shl.b32 %rp0, %hb3, 16; mov.b32 %frb, %rp0; fma.rn.f32 %fs7, %fx14, %frb, %fs7;
    and.b32 %rp0, %hb3, 0xFFFF0000; mov.b32 %frb, %rp0; fma.rn.f32 %fs7, %fx15, %frb, %fs7;
L_IRF_RB1_3:
    add.u32 %r41, %r40, 16;
    setp.le.u32 %p4, %r41, %r35; @!%p4 bra L_IRF_RB1_4;
    sub.u32 %r42, %r35, %r41;
    setp.lt.u32 %p5, %r42, %r47; @!%p5 bra L_IRF_RB1_4;
    sub.u32 %r42, %r42, %r37; shl.b32 %r42, %r42, 5; cvt.u64.u32 %rd11, %r42; add.u64 %rd11, %rd10, %rd11;
    ld.shared.v4.u32 {%hb0, %hb1, %hb2, %hb3}, [%rd11 + 0];
    shl.b32 %rp0, %hb0, 16; mov.b32 %frb, %rp0; fma.rn.f32 %fs10, %fx0, %frb, %fs10;
    and.b32 %rp0, %hb0, 0xFFFF0000; mov.b32 %frb, %rp0; fma.rn.f32 %fs10, %fx1, %frb, %fs10;
    shl.b32 %rp0, %hb1, 16; mov.b32 %frb, %rp0; fma.rn.f32 %fs10, %fx2, %frb, %fs10;
    and.b32 %rp0, %hb1, 0xFFFF0000; mov.b32 %frb, %rp0; fma.rn.f32 %fs10, %fx3, %frb, %fs10;
    shl.b32 %rp0, %hb2, 16; mov.b32 %frb, %rp0; fma.rn.f32 %fs10, %fx4, %frb, %fs10;
    and.b32 %rp0, %hb2, 0xFFFF0000; mov.b32 %frb, %rp0; fma.rn.f32 %fs10, %fx5, %frb, %fs10;
    shl.b32 %rp0, %hb3, 16; mov.b32 %frb, %rp0; fma.rn.f32 %fs10, %fx6, %frb, %fs10;
    and.b32 %rp0, %hb3, 0xFFFF0000; mov.b32 %frb, %rp0; fma.rn.f32 %fs10, %fx7, %frb, %fs10;
    ld.shared.v4.u32 {%hb0, %hb1, %hb2, %hb3}, [%rd11 + 16];
    shl.b32 %rp0, %hb0, 16; mov.b32 %frb, %rp0; fma.rn.f32 %fs10, %fx8, %frb, %fs10;
    and.b32 %rp0, %hb0, 0xFFFF0000; mov.b32 %frb, %rp0; fma.rn.f32 %fs10, %fx9, %frb, %fs10;
    shl.b32 %rp0, %hb1, 16; mov.b32 %frb, %rp0; fma.rn.f32 %fs10, %fx10, %frb, %fs10;
    and.b32 %rp0, %hb1, 0xFFFF0000; mov.b32 %frb, %rp0; fma.rn.f32 %fs10, %fx11, %frb, %fs10;
    shl.b32 %rp0, %hb2, 16; mov.b32 %frb, %rp0; fma.rn.f32 %fs10, %fx12, %frb, %fs10;
    and.b32 %rp0, %hb2, 0xFFFF0000; mov.b32 %frb, %rp0; fma.rn.f32 %fs10, %fx13, %frb, %fs10;
    shl.b32 %rp0, %hb3, 16; mov.b32 %frb, %rp0; fma.rn.f32 %fs10, %fx14, %frb, %fs10;
    and.b32 %rp0, %hb3, 0xFFFF0000; mov.b32 %frb, %rp0; fma.rn.f32 %fs10, %fx15, %frb, %fs10;
L_IRF_RB1_4:
    add.u32 %r41, %r40, 17;
    setp.le.u32 %p4, %r41, %r35; @!%p4 bra L_IRF_RB1_5;
    sub.u32 %r42, %r35, %r41;
    setp.lt.u32 %p5, %r42, %r47; @!%p5 bra L_IRF_RB1_5;
    sub.u32 %r42, %r42, %r37; shl.b32 %r42, %r42, 5; cvt.u64.u32 %rd11, %r42; add.u64 %rd11, %rd10, %rd11;
    ld.shared.v4.u32 {%hb0, %hb1, %hb2, %hb3}, [%rd11 + 0];
    shl.b32 %rp0, %hb0, 16; mov.b32 %frb, %rp0; fma.rn.f32 %fs11, %fx0, %frb, %fs11;
    and.b32 %rp0, %hb0, 0xFFFF0000; mov.b32 %frb, %rp0; fma.rn.f32 %fs11, %fx1, %frb, %fs11;
    shl.b32 %rp0, %hb1, 16; mov.b32 %frb, %rp0; fma.rn.f32 %fs11, %fx2, %frb, %fs11;
    and.b32 %rp0, %hb1, 0xFFFF0000; mov.b32 %frb, %rp0; fma.rn.f32 %fs11, %fx3, %frb, %fs11;
    shl.b32 %rp0, %hb2, 16; mov.b32 %frb, %rp0; fma.rn.f32 %fs11, %fx4, %frb, %fs11;
    and.b32 %rp0, %hb2, 0xFFFF0000; mov.b32 %frb, %rp0; fma.rn.f32 %fs11, %fx5, %frb, %fs11;
    shl.b32 %rp0, %hb3, 16; mov.b32 %frb, %rp0; fma.rn.f32 %fs11, %fx6, %frb, %fs11;
    and.b32 %rp0, %hb3, 0xFFFF0000; mov.b32 %frb, %rp0; fma.rn.f32 %fs11, %fx7, %frb, %fs11;
    ld.shared.v4.u32 {%hb0, %hb1, %hb2, %hb3}, [%rd11 + 16];
    shl.b32 %rp0, %hb0, 16; mov.b32 %frb, %rp0; fma.rn.f32 %fs11, %fx8, %frb, %fs11;
    and.b32 %rp0, %hb0, 0xFFFF0000; mov.b32 %frb, %rp0; fma.rn.f32 %fs11, %fx9, %frb, %fs11;
    shl.b32 %rp0, %hb1, 16; mov.b32 %frb, %rp0; fma.rn.f32 %fs11, %fx10, %frb, %fs11;
    and.b32 %rp0, %hb1, 0xFFFF0000; mov.b32 %frb, %rp0; fma.rn.f32 %fs11, %fx11, %frb, %fs11;
    shl.b32 %rp0, %hb2, 16; mov.b32 %frb, %rp0; fma.rn.f32 %fs11, %fx12, %frb, %fs11;
    and.b32 %rp0, %hb2, 0xFFFF0000; mov.b32 %frb, %rp0; fma.rn.f32 %fs11, %fx13, %frb, %fs11;
    shl.b32 %rp0, %hb3, 16; mov.b32 %frb, %rp0; fma.rn.f32 %fs11, %fx14, %frb, %fs11;
    and.b32 %rp0, %hb3, 0xFFFF0000; mov.b32 %frb, %rp0; fma.rn.f32 %fs11, %fx15, %frb, %fs11;
L_IRF_RB1_5:
    add.u32 %r41, %r40, 24;
    setp.le.u32 %p4, %r41, %r35; @!%p4 bra L_IRF_RB1_6;
    sub.u32 %r42, %r35, %r41;
    setp.lt.u32 %p5, %r42, %r47; @!%p5 bra L_IRF_RB1_6;
    sub.u32 %r42, %r42, %r37; shl.b32 %r42, %r42, 5; cvt.u64.u32 %rd11, %r42; add.u64 %rd11, %rd10, %rd11;
    ld.shared.v4.u32 {%hb0, %hb1, %hb2, %hb3}, [%rd11 + 0];
    shl.b32 %rp0, %hb0, 16; mov.b32 %frb, %rp0; fma.rn.f32 %fs14, %fx0, %frb, %fs14;
    and.b32 %rp0, %hb0, 0xFFFF0000; mov.b32 %frb, %rp0; fma.rn.f32 %fs14, %fx1, %frb, %fs14;
    shl.b32 %rp0, %hb1, 16; mov.b32 %frb, %rp0; fma.rn.f32 %fs14, %fx2, %frb, %fs14;
    and.b32 %rp0, %hb1, 0xFFFF0000; mov.b32 %frb, %rp0; fma.rn.f32 %fs14, %fx3, %frb, %fs14;
    shl.b32 %rp0, %hb2, 16; mov.b32 %frb, %rp0; fma.rn.f32 %fs14, %fx4, %frb, %fs14;
    and.b32 %rp0, %hb2, 0xFFFF0000; mov.b32 %frb, %rp0; fma.rn.f32 %fs14, %fx5, %frb, %fs14;
    shl.b32 %rp0, %hb3, 16; mov.b32 %frb, %rp0; fma.rn.f32 %fs14, %fx6, %frb, %fs14;
    and.b32 %rp0, %hb3, 0xFFFF0000; mov.b32 %frb, %rp0; fma.rn.f32 %fs14, %fx7, %frb, %fs14;
    ld.shared.v4.u32 {%hb0, %hb1, %hb2, %hb3}, [%rd11 + 16];
    shl.b32 %rp0, %hb0, 16; mov.b32 %frb, %rp0; fma.rn.f32 %fs14, %fx8, %frb, %fs14;
    and.b32 %rp0, %hb0, 0xFFFF0000; mov.b32 %frb, %rp0; fma.rn.f32 %fs14, %fx9, %frb, %fs14;
    shl.b32 %rp0, %hb1, 16; mov.b32 %frb, %rp0; fma.rn.f32 %fs14, %fx10, %frb, %fs14;
    and.b32 %rp0, %hb1, 0xFFFF0000; mov.b32 %frb, %rp0; fma.rn.f32 %fs14, %fx11, %frb, %fs14;
    shl.b32 %rp0, %hb2, 16; mov.b32 %frb, %rp0; fma.rn.f32 %fs14, %fx12, %frb, %fs14;
    and.b32 %rp0, %hb2, 0xFFFF0000; mov.b32 %frb, %rp0; fma.rn.f32 %fs14, %fx13, %frb, %fs14;
    shl.b32 %rp0, %hb3, 16; mov.b32 %frb, %rp0; fma.rn.f32 %fs14, %fx14, %frb, %fs14;
    and.b32 %rp0, %hb3, 0xFFFF0000; mov.b32 %frb, %rp0; fma.rn.f32 %fs14, %fx15, %frb, %fs14;
L_IRF_RB1_6:
    add.u32 %r41, %r40, 25;
    setp.le.u32 %p4, %r41, %r35; @!%p4 bra L_IRF_RB1_7;
    sub.u32 %r42, %r35, %r41;
    setp.lt.u32 %p5, %r42, %r47; @!%p5 bra L_IRF_RB1_7;
    sub.u32 %r42, %r42, %r37; shl.b32 %r42, %r42, 5; cvt.u64.u32 %rd11, %r42; add.u64 %rd11, %rd10, %rd11;
    ld.shared.v4.u32 {%hb0, %hb1, %hb2, %hb3}, [%rd11 + 0];
    shl.b32 %rp0, %hb0, 16; mov.b32 %frb, %rp0; fma.rn.f32 %fs15, %fx0, %frb, %fs15;
    and.b32 %rp0, %hb0, 0xFFFF0000; mov.b32 %frb, %rp0; fma.rn.f32 %fs15, %fx1, %frb, %fs15;
    shl.b32 %rp0, %hb1, 16; mov.b32 %frb, %rp0; fma.rn.f32 %fs15, %fx2, %frb, %fs15;
    and.b32 %rp0, %hb1, 0xFFFF0000; mov.b32 %frb, %rp0; fma.rn.f32 %fs15, %fx3, %frb, %fs15;
    shl.b32 %rp0, %hb2, 16; mov.b32 %frb, %rp0; fma.rn.f32 %fs15, %fx4, %frb, %fs15;
    and.b32 %rp0, %hb2, 0xFFFF0000; mov.b32 %frb, %rp0; fma.rn.f32 %fs15, %fx5, %frb, %fs15;
    shl.b32 %rp0, %hb3, 16; mov.b32 %frb, %rp0; fma.rn.f32 %fs15, %fx6, %frb, %fs15;
    and.b32 %rp0, %hb3, 0xFFFF0000; mov.b32 %frb, %rp0; fma.rn.f32 %fs15, %fx7, %frb, %fs15;
    ld.shared.v4.u32 {%hb0, %hb1, %hb2, %hb3}, [%rd11 + 16];
    shl.b32 %rp0, %hb0, 16; mov.b32 %frb, %rp0; fma.rn.f32 %fs15, %fx8, %frb, %fs15;
    and.b32 %rp0, %hb0, 0xFFFF0000; mov.b32 %frb, %rp0; fma.rn.f32 %fs15, %fx9, %frb, %fs15;
    shl.b32 %rp0, %hb1, 16; mov.b32 %frb, %rp0; fma.rn.f32 %fs15, %fx10, %frb, %fs15;
    and.b32 %rp0, %hb1, 0xFFFF0000; mov.b32 %frb, %rp0; fma.rn.f32 %fs15, %fx11, %frb, %fs15;
    shl.b32 %rp0, %hb2, 16; mov.b32 %frb, %rp0; fma.rn.f32 %fs15, %fx12, %frb, %fs15;
    and.b32 %rp0, %hb2, 0xFFFF0000; mov.b32 %frb, %rp0; fma.rn.f32 %fs15, %fx13, %frb, %fs15;
    shl.b32 %rp0, %hb3, 16; mov.b32 %frb, %rp0; fma.rn.f32 %fs15, %fx14, %frb, %fs15;
    and.b32 %rp0, %hb3, 0xFFFF0000; mov.b32 %frb, %rp0; fma.rn.f32 %fs15, %fx15, %frb, %fs15;
L_IRF_RB1_7:
L_IRF_MASK_ONLY:
    mov.f32 %fx15, 0fF149F2CA;
    setp.gt.u32 %p8, %r46, 0;
    add.u32 %r41, %r40, 0;
    setp.gt.u32 %p4, %r41, %r34; setp.gt.u32 %p5, %r41, %r35;
    @%p8 add.u32 %r42, %r41, %r46; @%p8 setp.le.u32 %p6, %r42, %r34; @%p8 or.pred %p4, %p4, %p6;
    @%p8 setp.le.u32 %p7, %r42, %r35; @%p8 or.pred %p5, %p5, %p7;
    selp.f32 %fs0, %fx15, %fs0, %p4; selp.f32 %fs2, %fx15, %fs2, %p5;
    add.u32 %r41, %r40, 1;
    setp.gt.u32 %p4, %r41, %r34; setp.gt.u32 %p5, %r41, %r35;
    @%p8 add.u32 %r42, %r41, %r46; @%p8 setp.le.u32 %p6, %r42, %r34; @%p8 or.pred %p4, %p4, %p6;
    @%p8 setp.le.u32 %p7, %r42, %r35; @%p8 or.pred %p5, %p5, %p7;
    selp.f32 %fs1, %fx15, %fs1, %p4; selp.f32 %fs3, %fx15, %fs3, %p5;
    add.u32 %r41, %r40, 8;
    setp.gt.u32 %p4, %r41, %r34; setp.gt.u32 %p5, %r41, %r35;
    @%p8 add.u32 %r42, %r41, %r46; @%p8 setp.le.u32 %p6, %r42, %r34; @%p8 or.pred %p4, %p4, %p6;
    @%p8 setp.le.u32 %p7, %r42, %r35; @%p8 or.pred %p5, %p5, %p7;
    selp.f32 %fs4, %fx15, %fs4, %p4; selp.f32 %fs6, %fx15, %fs6, %p5;
    add.u32 %r41, %r40, 9;
    setp.gt.u32 %p4, %r41, %r34; setp.gt.u32 %p5, %r41, %r35;
    @%p8 add.u32 %r42, %r41, %r46; @%p8 setp.le.u32 %p6, %r42, %r34; @%p8 or.pred %p4, %p4, %p6;
    @%p8 setp.le.u32 %p7, %r42, %r35; @%p8 or.pred %p5, %p5, %p7;
    selp.f32 %fs5, %fx15, %fs5, %p4; selp.f32 %fs7, %fx15, %fs7, %p5;
    add.u32 %r41, %r40, 16;
    setp.gt.u32 %p4, %r41, %r34; setp.gt.u32 %p5, %r41, %r35;
    @%p8 add.u32 %r42, %r41, %r46; @%p8 setp.le.u32 %p6, %r42, %r34; @%p8 or.pred %p4, %p4, %p6;
    @%p8 setp.le.u32 %p7, %r42, %r35; @%p8 or.pred %p5, %p5, %p7;
    selp.f32 %fs8, %fx15, %fs8, %p4; selp.f32 %fs10, %fx15, %fs10, %p5;
    add.u32 %r41, %r40, 17;
    setp.gt.u32 %p4, %r41, %r34; setp.gt.u32 %p5, %r41, %r35;
    @%p8 add.u32 %r42, %r41, %r46; @%p8 setp.le.u32 %p6, %r42, %r34; @%p8 or.pred %p4, %p4, %p6;
    @%p8 setp.le.u32 %p7, %r42, %r35; @%p8 or.pred %p5, %p5, %p7;
    selp.f32 %fs9, %fx15, %fs9, %p4; selp.f32 %fs11, %fx15, %fs11, %p5;
    add.u32 %r41, %r40, 24;
    setp.gt.u32 %p4, %r41, %r34; setp.gt.u32 %p5, %r41, %r35;
    @%p8 add.u32 %r42, %r41, %r46; @%p8 setp.le.u32 %p6, %r42, %r34; @%p8 or.pred %p4, %p4, %p6;
    @%p8 setp.le.u32 %p7, %r42, %r35; @%p8 or.pred %p5, %p5, %p7;
    selp.f32 %fs12, %fx15, %fs12, %p4; selp.f32 %fs14, %fx15, %fs14, %p5;
    add.u32 %r41, %r40, 25;
    setp.gt.u32 %p4, %r41, %r34; setp.gt.u32 %p5, %r41, %r35;
    @%p8 add.u32 %r42, %r41, %r46; @%p8 setp.le.u32 %p6, %r42, %r34; @%p8 or.pred %p4, %p4, %p6;
    @%p8 setp.le.u32 %p7, %r42, %r35; @%p8 or.pred %p5, %p5, %p7;
    selp.f32 %fs13, %fx15, %fs13, %p4; selp.f32 %fs15, %fx15, %fs15, %p5;
    max.f32 %fx0, %fs0, %fs1; max.f32 %fx1, %fs4, %fs5; max.f32 %fx0, %fx0, %fx1;
    max.f32 %fx1, %fs8, %fs9; max.f32 %fx2, %fs12, %fs13; max.f32 %fx1, %fx1, %fx2; max.f32 %fx0, %fx0, %fx1;
    shfl.sync.bfly.b32 %fx1, %fx0, 2, 0x1f, 0xffffffff; max.f32 %fx0, %fx0, %fx1;
    shfl.sync.bfly.b32 %fx1, %fx0, 1, 0x1f, 0xffffffff; max.f32 %fx0, %fx0, %fx1;
    max.f32 %fx2, %fm0, %fx0;
    sub.rn.f32 %fx4, %fm0, %fx2; mul.rn.f32 %fx4, %fx4, 0f3FB8AA3B; ex2.approx.f32 %fx4, %fx4;
    mov.f32 %fm0, %fx2;
    max.f32 %fx0, %fs2, %fs3; max.f32 %fx1, %fs6, %fs7; max.f32 %fx0, %fx0, %fx1;
    max.f32 %fx1, %fs10, %fs11; max.f32 %fx2, %fs14, %fs15; max.f32 %fx1, %fx1, %fx2; max.f32 %fx0, %fx0, %fx1;
    shfl.sync.bfly.b32 %fx1, %fx0, 2, 0x1f, 0xffffffff; max.f32 %fx0, %fx0, %fx1;
    shfl.sync.bfly.b32 %fx1, %fx0, 1, 0x1f, 0xffffffff; max.f32 %fx0, %fx0, %fx1;
    max.f32 %fx3, %fm1, %fx0;
    sub.rn.f32 %fx5, %fm1, %fx3; mul.rn.f32 %fx5, %fx5, 0f3FB8AA3B; ex2.approx.f32 %fx5, %fx5;
    mov.f32 %fm1, %fx3;
    setp.le.f32 %p6, %fs0, 0fEF9A209B; sub.rn.f32 %fs0, %fs0, %fm0; mul.rn.f32 %fs0, %fs0, 0f3FB8AA3B; ex2.approx.f32 %fs0, %fs0; selp.f32 %fs0, 0.0, %fs0, %p6;
    setp.le.f32 %p6, %fs1, 0fEF9A209B; sub.rn.f32 %fs1, %fs1, %fm0; mul.rn.f32 %fs1, %fs1, 0f3FB8AA3B; ex2.approx.f32 %fs1, %fs1; selp.f32 %fs1, 0.0, %fs1, %p6;
    setp.le.f32 %p6, %fs4, 0fEF9A209B; sub.rn.f32 %fs4, %fs4, %fm0; mul.rn.f32 %fs4, %fs4, 0f3FB8AA3B; ex2.approx.f32 %fs4, %fs4; selp.f32 %fs4, 0.0, %fs4, %p6;
    setp.le.f32 %p6, %fs5, 0fEF9A209B; sub.rn.f32 %fs5, %fs5, %fm0; mul.rn.f32 %fs5, %fs5, 0f3FB8AA3B; ex2.approx.f32 %fs5, %fs5; selp.f32 %fs5, 0.0, %fs5, %p6;
    setp.le.f32 %p6, %fs8, 0fEF9A209B; sub.rn.f32 %fs8, %fs8, %fm0; mul.rn.f32 %fs8, %fs8, 0f3FB8AA3B; ex2.approx.f32 %fs8, %fs8; selp.f32 %fs8, 0.0, %fs8, %p6;
    setp.le.f32 %p6, %fs9, 0fEF9A209B; sub.rn.f32 %fs9, %fs9, %fm0; mul.rn.f32 %fs9, %fs9, 0f3FB8AA3B; ex2.approx.f32 %fs9, %fs9; selp.f32 %fs9, 0.0, %fs9, %p6;
    setp.le.f32 %p6, %fs12, 0fEF9A209B; sub.rn.f32 %fs12, %fs12, %fm0; mul.rn.f32 %fs12, %fs12, 0f3FB8AA3B; ex2.approx.f32 %fs12, %fs12; selp.f32 %fs12, 0.0, %fs12, %p6;
    setp.le.f32 %p6, %fs13, 0fEF9A209B; sub.rn.f32 %fs13, %fs13, %fm0; mul.rn.f32 %fs13, %fs13, 0f3FB8AA3B; ex2.approx.f32 %fs13, %fs13; selp.f32 %fs13, 0.0, %fs13, %p6;
    setp.le.f32 %p6, %fs2, 0fEF9A209B; sub.rn.f32 %fs2, %fs2, %fm1; mul.rn.f32 %fs2, %fs2, 0f3FB8AA3B; ex2.approx.f32 %fs2, %fs2; selp.f32 %fs2, 0.0, %fs2, %p6;
    setp.le.f32 %p6, %fs3, 0fEF9A209B; sub.rn.f32 %fs3, %fs3, %fm1; mul.rn.f32 %fs3, %fs3, 0f3FB8AA3B; ex2.approx.f32 %fs3, %fs3; selp.f32 %fs3, 0.0, %fs3, %p6;
    setp.le.f32 %p6, %fs6, 0fEF9A209B; sub.rn.f32 %fs6, %fs6, %fm1; mul.rn.f32 %fs6, %fs6, 0f3FB8AA3B; ex2.approx.f32 %fs6, %fs6; selp.f32 %fs6, 0.0, %fs6, %p6;
    setp.le.f32 %p6, %fs7, 0fEF9A209B; sub.rn.f32 %fs7, %fs7, %fm1; mul.rn.f32 %fs7, %fs7, 0f3FB8AA3B; ex2.approx.f32 %fs7, %fs7; selp.f32 %fs7, 0.0, %fs7, %p6;
    setp.le.f32 %p6, %fs10, 0fEF9A209B; sub.rn.f32 %fs10, %fs10, %fm1; mul.rn.f32 %fs10, %fs10, 0f3FB8AA3B; ex2.approx.f32 %fs10, %fs10; selp.f32 %fs10, 0.0, %fs10, %p6;
    setp.le.f32 %p6, %fs11, 0fEF9A209B; sub.rn.f32 %fs11, %fs11, %fm1; mul.rn.f32 %fs11, %fs11, 0f3FB8AA3B; ex2.approx.f32 %fs11, %fs11; selp.f32 %fs11, 0.0, %fs11, %p6;
    setp.le.f32 %p6, %fs14, 0fEF9A209B; sub.rn.f32 %fs14, %fs14, %fm1; mul.rn.f32 %fs14, %fs14, 0f3FB8AA3B; ex2.approx.f32 %fs14, %fs14; selp.f32 %fs14, 0.0, %fs14, %p6;
    setp.le.f32 %p6, %fs15, 0fEF9A209B; sub.rn.f32 %fs15, %fs15, %fm1; mul.rn.f32 %fs15, %fs15, 0f3FB8AA3B; ex2.approx.f32 %fs15, %fs15; selp.f32 %fs15, 0.0, %fs15, %p6;
    add.rn.f32 %fx0, %fs0, %fs1; add.rn.f32 %fx1, %fs4, %fs5; add.rn.f32 %fx0, %fx0, %fx1;
    add.rn.f32 %fx1, %fs8, %fs9; add.rn.f32 %fx2, %fs12, %fs13; add.rn.f32 %fx1, %fx1, %fx2; add.rn.f32 %fx0, %fx0, %fx1;
    shfl.sync.bfly.b32 %fx1, %fx0, 2, 0x1f, 0xffffffff; add.rn.f32 %fx0, %fx0, %fx1;
    shfl.sync.bfly.b32 %fx1, %fx0, 1, 0x1f, 0xffffffff; add.rn.f32 %fx0, %fx0, %fx1;
    fma.rn.f32 %fl0, %fl0, %fx4, %fx0;
    add.rn.f32 %fx0, %fs2, %fs3; add.rn.f32 %fx1, %fs6, %fs7; add.rn.f32 %fx0, %fx0, %fx1;
    add.rn.f32 %fx1, %fs10, %fs11; add.rn.f32 %fx2, %fs14, %fs15; add.rn.f32 %fx1, %fx1, %fx2; add.rn.f32 %fx0, %fx0, %fx1;
    shfl.sync.bfly.b32 %fx1, %fx0, 2, 0x1f, 0xffffffff; add.rn.f32 %fx0, %fx0, %fx1;
    shfl.sync.bfly.b32 %fx1, %fx0, 1, 0x1f, 0xffffffff; add.rn.f32 %fx0, %fx0, %fx1;
    fma.rn.f32 %fl1, %fl1, %fx5, %fx0;
    cvt.rn.bf16x2.f32 %pa0, %fs1,  %fs0;  cvt.rn.bf16x2.f32 %pa1, %fs3,  %fs2;
    cvt.rn.bf16x2.f32 %pa2, %fs5,  %fs4;  cvt.rn.bf16x2.f32 %pa3, %fs7,  %fs6;
    cvt.rn.bf16x2.f32 %pa4, %fs9,  %fs8;  cvt.rn.bf16x2.f32 %pa5, %fs11, %fs10;
    cvt.rn.bf16x2.f32 %pa6, %fs13, %fs12; cvt.rn.bf16x2.f32 %pa7, %fs15, %fs14;
    mul.rn.f32 %fo0, %fo0, %fx4; mul.rn.f32 %fo1, %fo1, %fx4; mul.rn.f32 %fo2, %fo2, %fx5; mul.rn.f32 %fo3, %fo3, %fx5;
    mul.rn.f32 %fo4, %fo4, %fx4; mul.rn.f32 %fo5, %fo5, %fx4; mul.rn.f32 %fo6, %fo6, %fx5; mul.rn.f32 %fo7, %fo7, %fx5;
    mul.rn.f32 %fo8, %fo8, %fx4; mul.rn.f32 %fo9, %fo9, %fx4; mul.rn.f32 %fo10, %fo10, %fx5; mul.rn.f32 %fo11, %fo11, %fx5;
    mul.rn.f32 %fo12, %fo12, %fx4; mul.rn.f32 %fo13, %fo13, %fx4; mul.rn.f32 %fo14, %fo14, %fx5; mul.rn.f32 %fo15, %fo15, %fx5;
    mul.rn.f32 %fo16, %fo16, %fx4; mul.rn.f32 %fo17, %fo17, %fx4; mul.rn.f32 %fo18, %fo18, %fx5; mul.rn.f32 %fo19, %fo19, %fx5;
    mul.rn.f32 %fo20, %fo20, %fx4; mul.rn.f32 %fo21, %fo21, %fx4; mul.rn.f32 %fo22, %fo22, %fx5; mul.rn.f32 %fo23, %fo23, %fx5;
    mul.rn.f32 %fo24, %fo24, %fx4; mul.rn.f32 %fo25, %fo25, %fx4; mul.rn.f32 %fo26, %fo26, %fx5; mul.rn.f32 %fo27, %fo27, %fx5;
    mul.rn.f32 %fo28, %fo28, %fx4; mul.rn.f32 %fo29, %fo29, %fx4; mul.rn.f32 %fo30, %fo30, %fx5; mul.rn.f32 %fo31, %fo31, %fx5;
    mul.rn.f32 %fo32, %fo32, %fx4; mul.rn.f32 %fo33, %fo33, %fx4; mul.rn.f32 %fo34, %fo34, %fx5; mul.rn.f32 %fo35, %fo35, %fx5;
    mul.rn.f32 %fo36, %fo36, %fx4; mul.rn.f32 %fo37, %fo37, %fx4; mul.rn.f32 %fo38, %fo38, %fx5; mul.rn.f32 %fo39, %fo39, %fx5;
    mul.rn.f32 %fo40, %fo40, %fx4; mul.rn.f32 %fo41, %fo41, %fx4; mul.rn.f32 %fo42, %fo42, %fx5; mul.rn.f32 %fo43, %fo43, %fx5;
    mul.rn.f32 %fo44, %fo44, %fx4; mul.rn.f32 %fo45, %fo45, %fx4; mul.rn.f32 %fo46, %fo46, %fx5; mul.rn.f32 %fo47, %fo47, %fx5;
    mul.rn.f32 %fo48, %fo48, %fx4; mul.rn.f32 %fo49, %fo49, %fx4; mul.rn.f32 %fo50, %fo50, %fx5; mul.rn.f32 %fo51, %fo51, %fx5;
    mul.rn.f32 %fo52, %fo52, %fx4; mul.rn.f32 %fo53, %fo53, %fx4; mul.rn.f32 %fo54, %fo54, %fx5; mul.rn.f32 %fo55, %fo55, %fx5;
    mul.rn.f32 %fo56, %fo56, %fx4; mul.rn.f32 %fo57, %fo57, %fx4; mul.rn.f32 %fo58, %fo58, %fx5; mul.rn.f32 %fo59, %fo59, %fx5;
    mul.rn.f32 %fo60, %fo60, %fx4; mul.rn.f32 %fo61, %fo61, %fx4; mul.rn.f32 %fo62, %fo62, %fx5; mul.rn.f32 %fo63, %fo63, %fx5;
    // 2e. Wait for V -> 4x WGMMA m64n64k16 (Register-A P @ MN-major V, d=128)!
    cp.async.wait_group 0; bar.sync 0; fence.proxy.async.shared::cta;
    wgmma.fence.sync.aligned;
    add.u64 %rd_tb2, %rd_kv0, 128;
    wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%fo0,%fo1,%fo2,%fo3,%fo4,%fo5,%fo6,%fo7,%fo8,%fo9,%fo10,%fo11,%fo12,%fo13,%fo14,%fo15,%fo16,%fo17,%fo18,%fo19,%fo20,%fo21,%fo22,%fo23,%fo24,%fo25,%fo26,%fo27,%fo28,%fo29,%fo30,%fo31}, {%pa0,%pa1,%pa2,%pa3}, %rd_kv0, 1, 1, 1, 1;
    wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%fo0,%fo1,%fo2,%fo3,%fo4,%fo5,%fo6,%fo7,%fo8,%fo9,%fo10,%fo11,%fo12,%fo13,%fo14,%fo15,%fo16,%fo17,%fo18,%fo19,%fo20,%fo21,%fo22,%fo23,%fo24,%fo25,%fo26,%fo27,%fo28,%fo29,%fo30,%fo31}, {%pa4,%pa5,%pa6,%pa7}, %rd_tb2, 1, 1, 1, 1;
    add.u64 %rd_tb, %rd_kv0, 256; add.u64 %rd_tb2, %rd_tb, 128;
    wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%fo32,%fo33,%fo34,%fo35,%fo36,%fo37,%fo38,%fo39,%fo40,%fo41,%fo42,%fo43,%fo44,%fo45,%fo46,%fo47,%fo48,%fo49,%fo50,%fo51,%fo52,%fo53,%fo54,%fo55,%fo56,%fo57,%fo58,%fo59,%fo60,%fo61,%fo62,%fo63}, {%pa0,%pa1,%pa2,%pa3}, %rd_tb, 1, 1, 1, 1;
    wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%fo32,%fo33,%fo34,%fo35,%fo36,%fo37,%fo38,%fo39,%fo40,%fo41,%fo42,%fo43,%fo44,%fo45,%fo46,%fo47,%fo48,%fo49,%fo50,%fo51,%fo52,%fo53,%fo54,%fo55,%fo56,%fo57,%fo58,%fo59,%fo60,%fo61,%fo62,%fo63}, {%pa4,%pa5,%pa6,%pa7}, %rd_tb2, 1, 1, 1, 1;
    wgmma.commit_group.sync.aligned; wgmma.wait_group.sync.aligned 0; bar.sync 0;
    add.u32 %r25, %r25, 32; bra L_IRF_KV;

L_IRF_EPI:
    div.rn.f32 %fx0, 1.0, %fl0; div.rn.f32 %fx1, 1.0, %fl1;
    @%p0 ld.global.nc.v2.f32 {%fx2, %fx3}, [%rd_g0 +   0]; @%p0 mul.rn.f32 %fx2, %fx2, 0fBFB8AA3B; @%p0 ex2.approx.f32 %fx2, %fx2; @%p0 add.rn.f32 %fx2, %fx2, 1.0; @%p0 rcp.approx.f32 %fx2, %fx2; @%p0 mul.rn.f32 %fx3, %fx3, 0fBFB8AA3B; @%p0 ex2.approx.f32 %fx3, %fx3; @%p0 add.rn.f32 %fx3, %fx3, 1.0; @%p0 rcp.approx.f32 %fx3, %fx3; @%p0 mul.rn.f32 %fo0, %fo0, %fx0; @%p0 mul.rn.f32 %fo0, %fo0, %fx2; @%p0 mul.rn.f32 %fo1, %fo1, %fx0; @%p0 mul.rn.f32 %fo1, %fo1, %fx3; @%p0 st.global.v2.f32 [%rd_o0 +   0], {%fo0, %fo1};
    @%p1 ld.global.nc.v2.f32 {%fx2, %fx3}, [%rd_g1 +   0]; @%p1 mul.rn.f32 %fx2, %fx2, 0fBFB8AA3B; @%p1 ex2.approx.f32 %fx2, %fx2; @%p1 add.rn.f32 %fx2, %fx2, 1.0; @%p1 rcp.approx.f32 %fx2, %fx2; @%p1 mul.rn.f32 %fx3, %fx3, 0fBFB8AA3B; @%p1 ex2.approx.f32 %fx3, %fx3; @%p1 add.rn.f32 %fx3, %fx3, 1.0; @%p1 rcp.approx.f32 %fx3, %fx3; @%p1 mul.rn.f32 %fo2, %fo2, %fx1; @%p1 mul.rn.f32 %fo2, %fo2, %fx2; @%p1 mul.rn.f32 %fo3, %fo3, %fx1; @%p1 mul.rn.f32 %fo3, %fo3, %fx3; @%p1 st.global.v2.f32 [%rd_o1 +   0], {%fo2, %fo3};
    @%p0 ld.global.nc.v2.f32 {%fx2, %fx3}, [%rd_g0 +  32]; @%p0 mul.rn.f32 %fx2, %fx2, 0fBFB8AA3B; @%p0 ex2.approx.f32 %fx2, %fx2; @%p0 add.rn.f32 %fx2, %fx2, 1.0; @%p0 rcp.approx.f32 %fx2, %fx2; @%p0 mul.rn.f32 %fx3, %fx3, 0fBFB8AA3B; @%p0 ex2.approx.f32 %fx3, %fx3; @%p0 add.rn.f32 %fx3, %fx3, 1.0; @%p0 rcp.approx.f32 %fx3, %fx3; @%p0 mul.rn.f32 %fo4, %fo4, %fx0; @%p0 mul.rn.f32 %fo4, %fo4, %fx2; @%p0 mul.rn.f32 %fo5, %fo5, %fx0; @%p0 mul.rn.f32 %fo5, %fo5, %fx3; @%p0 st.global.v2.f32 [%rd_o0 +  32], {%fo4, %fo5};
    @%p1 ld.global.nc.v2.f32 {%fx2, %fx3}, [%rd_g1 +  32]; @%p1 mul.rn.f32 %fx2, %fx2, 0fBFB8AA3B; @%p1 ex2.approx.f32 %fx2, %fx2; @%p1 add.rn.f32 %fx2, %fx2, 1.0; @%p1 rcp.approx.f32 %fx2, %fx2; @%p1 mul.rn.f32 %fx3, %fx3, 0fBFB8AA3B; @%p1 ex2.approx.f32 %fx3, %fx3; @%p1 add.rn.f32 %fx3, %fx3, 1.0; @%p1 rcp.approx.f32 %fx3, %fx3; @%p1 mul.rn.f32 %fo6, %fo6, %fx1; @%p1 mul.rn.f32 %fo6, %fo6, %fx2; @%p1 mul.rn.f32 %fo7, %fo7, %fx1; @%p1 mul.rn.f32 %fo7, %fo7, %fx3; @%p1 st.global.v2.f32 [%rd_o1 +  32], {%fo6, %fo7};
    @%p0 ld.global.nc.v2.f32 {%fx2, %fx3}, [%rd_g0 +  64]; @%p0 mul.rn.f32 %fx2, %fx2, 0fBFB8AA3B; @%p0 ex2.approx.f32 %fx2, %fx2; @%p0 add.rn.f32 %fx2, %fx2, 1.0; @%p0 rcp.approx.f32 %fx2, %fx2; @%p0 mul.rn.f32 %fx3, %fx3, 0fBFB8AA3B; @%p0 ex2.approx.f32 %fx3, %fx3; @%p0 add.rn.f32 %fx3, %fx3, 1.0; @%p0 rcp.approx.f32 %fx3, %fx3; @%p0 mul.rn.f32 %fo8, %fo8, %fx0; @%p0 mul.rn.f32 %fo8, %fo8, %fx2; @%p0 mul.rn.f32 %fo9, %fo9, %fx0; @%p0 mul.rn.f32 %fo9, %fo9, %fx3; @%p0 st.global.v2.f32 [%rd_o0 +  64], {%fo8, %fo9};
    @%p1 ld.global.nc.v2.f32 {%fx2, %fx3}, [%rd_g1 +  64]; @%p1 mul.rn.f32 %fx2, %fx2, 0fBFB8AA3B; @%p1 ex2.approx.f32 %fx2, %fx2; @%p1 add.rn.f32 %fx2, %fx2, 1.0; @%p1 rcp.approx.f32 %fx2, %fx2; @%p1 mul.rn.f32 %fx3, %fx3, 0fBFB8AA3B; @%p1 ex2.approx.f32 %fx3, %fx3; @%p1 add.rn.f32 %fx3, %fx3, 1.0; @%p1 rcp.approx.f32 %fx3, %fx3; @%p1 mul.rn.f32 %fo10, %fo10, %fx1; @%p1 mul.rn.f32 %fo10, %fo10, %fx2; @%p1 mul.rn.f32 %fo11, %fo11, %fx1; @%p1 mul.rn.f32 %fo11, %fo11, %fx3; @%p1 st.global.v2.f32 [%rd_o1 +  64], {%fo10, %fo11};
    @%p0 ld.global.nc.v2.f32 {%fx2, %fx3}, [%rd_g0 +  96]; @%p0 mul.rn.f32 %fx2, %fx2, 0fBFB8AA3B; @%p0 ex2.approx.f32 %fx2, %fx2; @%p0 add.rn.f32 %fx2, %fx2, 1.0; @%p0 rcp.approx.f32 %fx2, %fx2; @%p0 mul.rn.f32 %fx3, %fx3, 0fBFB8AA3B; @%p0 ex2.approx.f32 %fx3, %fx3; @%p0 add.rn.f32 %fx3, %fx3, 1.0; @%p0 rcp.approx.f32 %fx3, %fx3; @%p0 mul.rn.f32 %fo12, %fo12, %fx0; @%p0 mul.rn.f32 %fo12, %fo12, %fx2; @%p0 mul.rn.f32 %fo13, %fo13, %fx0; @%p0 mul.rn.f32 %fo13, %fo13, %fx3; @%p0 st.global.v2.f32 [%rd_o0 +  96], {%fo12, %fo13};
    @%p1 ld.global.nc.v2.f32 {%fx2, %fx3}, [%rd_g1 +  96]; @%p1 mul.rn.f32 %fx2, %fx2, 0fBFB8AA3B; @%p1 ex2.approx.f32 %fx2, %fx2; @%p1 add.rn.f32 %fx2, %fx2, 1.0; @%p1 rcp.approx.f32 %fx2, %fx2; @%p1 mul.rn.f32 %fx3, %fx3, 0fBFB8AA3B; @%p1 ex2.approx.f32 %fx3, %fx3; @%p1 add.rn.f32 %fx3, %fx3, 1.0; @%p1 rcp.approx.f32 %fx3, %fx3; @%p1 mul.rn.f32 %fo14, %fo14, %fx1; @%p1 mul.rn.f32 %fo14, %fo14, %fx2; @%p1 mul.rn.f32 %fo15, %fo15, %fx1; @%p1 mul.rn.f32 %fo15, %fo15, %fx3; @%p1 st.global.v2.f32 [%rd_o1 +  96], {%fo14, %fo15};
    @%p0 ld.global.nc.v2.f32 {%fx2, %fx3}, [%rd_g0 + 128]; @%p0 mul.rn.f32 %fx2, %fx2, 0fBFB8AA3B; @%p0 ex2.approx.f32 %fx2, %fx2; @%p0 add.rn.f32 %fx2, %fx2, 1.0; @%p0 rcp.approx.f32 %fx2, %fx2; @%p0 mul.rn.f32 %fx3, %fx3, 0fBFB8AA3B; @%p0 ex2.approx.f32 %fx3, %fx3; @%p0 add.rn.f32 %fx3, %fx3, 1.0; @%p0 rcp.approx.f32 %fx3, %fx3; @%p0 mul.rn.f32 %fo16, %fo16, %fx0; @%p0 mul.rn.f32 %fo16, %fo16, %fx2; @%p0 mul.rn.f32 %fo17, %fo17, %fx0; @%p0 mul.rn.f32 %fo17, %fo17, %fx3; @%p0 st.global.v2.f32 [%rd_o0 + 128], {%fo16, %fo17};
    @%p1 ld.global.nc.v2.f32 {%fx2, %fx3}, [%rd_g1 + 128]; @%p1 mul.rn.f32 %fx2, %fx2, 0fBFB8AA3B; @%p1 ex2.approx.f32 %fx2, %fx2; @%p1 add.rn.f32 %fx2, %fx2, 1.0; @%p1 rcp.approx.f32 %fx2, %fx2; @%p1 mul.rn.f32 %fx3, %fx3, 0fBFB8AA3B; @%p1 ex2.approx.f32 %fx3, %fx3; @%p1 add.rn.f32 %fx3, %fx3, 1.0; @%p1 rcp.approx.f32 %fx3, %fx3; @%p1 mul.rn.f32 %fo18, %fo18, %fx1; @%p1 mul.rn.f32 %fo18, %fo18, %fx2; @%p1 mul.rn.f32 %fo19, %fo19, %fx1; @%p1 mul.rn.f32 %fo19, %fo19, %fx3; @%p1 st.global.v2.f32 [%rd_o1 + 128], {%fo18, %fo19};
    @%p0 ld.global.nc.v2.f32 {%fx2, %fx3}, [%rd_g0 + 160]; @%p0 mul.rn.f32 %fx2, %fx2, 0fBFB8AA3B; @%p0 ex2.approx.f32 %fx2, %fx2; @%p0 add.rn.f32 %fx2, %fx2, 1.0; @%p0 rcp.approx.f32 %fx2, %fx2; @%p0 mul.rn.f32 %fx3, %fx3, 0fBFB8AA3B; @%p0 ex2.approx.f32 %fx3, %fx3; @%p0 add.rn.f32 %fx3, %fx3, 1.0; @%p0 rcp.approx.f32 %fx3, %fx3; @%p0 mul.rn.f32 %fo20, %fo20, %fx0; @%p0 mul.rn.f32 %fo20, %fo20, %fx2; @%p0 mul.rn.f32 %fo21, %fo21, %fx0; @%p0 mul.rn.f32 %fo21, %fo21, %fx3; @%p0 st.global.v2.f32 [%rd_o0 + 160], {%fo20, %fo21};
    @%p1 ld.global.nc.v2.f32 {%fx2, %fx3}, [%rd_g1 + 160]; @%p1 mul.rn.f32 %fx2, %fx2, 0fBFB8AA3B; @%p1 ex2.approx.f32 %fx2, %fx2; @%p1 add.rn.f32 %fx2, %fx2, 1.0; @%p1 rcp.approx.f32 %fx2, %fx2; @%p1 mul.rn.f32 %fx3, %fx3, 0fBFB8AA3B; @%p1 ex2.approx.f32 %fx3, %fx3; @%p1 add.rn.f32 %fx3, %fx3, 1.0; @%p1 rcp.approx.f32 %fx3, %fx3; @%p1 mul.rn.f32 %fo22, %fo22, %fx1; @%p1 mul.rn.f32 %fo22, %fo22, %fx2; @%p1 mul.rn.f32 %fo23, %fo23, %fx1; @%p1 mul.rn.f32 %fo23, %fo23, %fx3; @%p1 st.global.v2.f32 [%rd_o1 + 160], {%fo22, %fo23};
    @%p0 ld.global.nc.v2.f32 {%fx2, %fx3}, [%rd_g0 + 192]; @%p0 mul.rn.f32 %fx2, %fx2, 0fBFB8AA3B; @%p0 ex2.approx.f32 %fx2, %fx2; @%p0 add.rn.f32 %fx2, %fx2, 1.0; @%p0 rcp.approx.f32 %fx2, %fx2; @%p0 mul.rn.f32 %fx3, %fx3, 0fBFB8AA3B; @%p0 ex2.approx.f32 %fx3, %fx3; @%p0 add.rn.f32 %fx3, %fx3, 1.0; @%p0 rcp.approx.f32 %fx3, %fx3; @%p0 mul.rn.f32 %fo24, %fo24, %fx0; @%p0 mul.rn.f32 %fo24, %fo24, %fx2; @%p0 mul.rn.f32 %fo25, %fo25, %fx0; @%p0 mul.rn.f32 %fo25, %fo25, %fx3; @%p0 st.global.v2.f32 [%rd_o0 + 192], {%fo24, %fo25};
    @%p1 ld.global.nc.v2.f32 {%fx2, %fx3}, [%rd_g1 + 192]; @%p1 mul.rn.f32 %fx2, %fx2, 0fBFB8AA3B; @%p1 ex2.approx.f32 %fx2, %fx2; @%p1 add.rn.f32 %fx2, %fx2, 1.0; @%p1 rcp.approx.f32 %fx2, %fx2; @%p1 mul.rn.f32 %fx3, %fx3, 0fBFB8AA3B; @%p1 ex2.approx.f32 %fx3, %fx3; @%p1 add.rn.f32 %fx3, %fx3, 1.0; @%p1 rcp.approx.f32 %fx3, %fx3; @%p1 mul.rn.f32 %fo26, %fo26, %fx1; @%p1 mul.rn.f32 %fo26, %fo26, %fx2; @%p1 mul.rn.f32 %fo27, %fo27, %fx1; @%p1 mul.rn.f32 %fo27, %fo27, %fx3; @%p1 st.global.v2.f32 [%rd_o1 + 192], {%fo26, %fo27};
    @%p0 ld.global.nc.v2.f32 {%fx2, %fx3}, [%rd_g0 + 224]; @%p0 mul.rn.f32 %fx2, %fx2, 0fBFB8AA3B; @%p0 ex2.approx.f32 %fx2, %fx2; @%p0 add.rn.f32 %fx2, %fx2, 1.0; @%p0 rcp.approx.f32 %fx2, %fx2; @%p0 mul.rn.f32 %fx3, %fx3, 0fBFB8AA3B; @%p0 ex2.approx.f32 %fx3, %fx3; @%p0 add.rn.f32 %fx3, %fx3, 1.0; @%p0 rcp.approx.f32 %fx3, %fx3; @%p0 mul.rn.f32 %fo28, %fo28, %fx0; @%p0 mul.rn.f32 %fo28, %fo28, %fx2; @%p0 mul.rn.f32 %fo29, %fo29, %fx0; @%p0 mul.rn.f32 %fo29, %fo29, %fx3; @%p0 st.global.v2.f32 [%rd_o0 + 224], {%fo28, %fo29};
    @%p1 ld.global.nc.v2.f32 {%fx2, %fx3}, [%rd_g1 + 224]; @%p1 mul.rn.f32 %fx2, %fx2, 0fBFB8AA3B; @%p1 ex2.approx.f32 %fx2, %fx2; @%p1 add.rn.f32 %fx2, %fx2, 1.0; @%p1 rcp.approx.f32 %fx2, %fx2; @%p1 mul.rn.f32 %fx3, %fx3, 0fBFB8AA3B; @%p1 ex2.approx.f32 %fx3, %fx3; @%p1 add.rn.f32 %fx3, %fx3, 1.0; @%p1 rcp.approx.f32 %fx3, %fx3; @%p1 mul.rn.f32 %fo30, %fo30, %fx1; @%p1 mul.rn.f32 %fo30, %fo30, %fx2; @%p1 mul.rn.f32 %fo31, %fo31, %fx1; @%p1 mul.rn.f32 %fo31, %fo31, %fx3; @%p1 st.global.v2.f32 [%rd_o1 + 224], {%fo30, %fo31};
    @%p0 ld.global.nc.v2.f32 {%fx2, %fx3}, [%rd_g0 + 256]; @%p0 mul.rn.f32 %fx2, %fx2, 0fBFB8AA3B; @%p0 ex2.approx.f32 %fx2, %fx2; @%p0 add.rn.f32 %fx2, %fx2, 1.0; @%p0 rcp.approx.f32 %fx2, %fx2; @%p0 mul.rn.f32 %fx3, %fx3, 0fBFB8AA3B; @%p0 ex2.approx.f32 %fx3, %fx3; @%p0 add.rn.f32 %fx3, %fx3, 1.0; @%p0 rcp.approx.f32 %fx3, %fx3; @%p0 mul.rn.f32 %fo32, %fo32, %fx0; @%p0 mul.rn.f32 %fo32, %fo32, %fx2; @%p0 mul.rn.f32 %fo33, %fo33, %fx0; @%p0 mul.rn.f32 %fo33, %fo33, %fx3; @%p0 st.global.v2.f32 [%rd_o0 + 256], {%fo32, %fo33};
    @%p1 ld.global.nc.v2.f32 {%fx2, %fx3}, [%rd_g1 + 256]; @%p1 mul.rn.f32 %fx2, %fx2, 0fBFB8AA3B; @%p1 ex2.approx.f32 %fx2, %fx2; @%p1 add.rn.f32 %fx2, %fx2, 1.0; @%p1 rcp.approx.f32 %fx2, %fx2; @%p1 mul.rn.f32 %fx3, %fx3, 0fBFB8AA3B; @%p1 ex2.approx.f32 %fx3, %fx3; @%p1 add.rn.f32 %fx3, %fx3, 1.0; @%p1 rcp.approx.f32 %fx3, %fx3; @%p1 mul.rn.f32 %fo34, %fo34, %fx1; @%p1 mul.rn.f32 %fo34, %fo34, %fx2; @%p1 mul.rn.f32 %fo35, %fo35, %fx1; @%p1 mul.rn.f32 %fo35, %fo35, %fx3; @%p1 st.global.v2.f32 [%rd_o1 + 256], {%fo34, %fo35};
    @%p0 ld.global.nc.v2.f32 {%fx2, %fx3}, [%rd_g0 + 288]; @%p0 mul.rn.f32 %fx2, %fx2, 0fBFB8AA3B; @%p0 ex2.approx.f32 %fx2, %fx2; @%p0 add.rn.f32 %fx2, %fx2, 1.0; @%p0 rcp.approx.f32 %fx2, %fx2; @%p0 mul.rn.f32 %fx3, %fx3, 0fBFB8AA3B; @%p0 ex2.approx.f32 %fx3, %fx3; @%p0 add.rn.f32 %fx3, %fx3, 1.0; @%p0 rcp.approx.f32 %fx3, %fx3; @%p0 mul.rn.f32 %fo36, %fo36, %fx0; @%p0 mul.rn.f32 %fo36, %fo36, %fx2; @%p0 mul.rn.f32 %fo37, %fo37, %fx0; @%p0 mul.rn.f32 %fo37, %fo37, %fx3; @%p0 st.global.v2.f32 [%rd_o0 + 288], {%fo36, %fo37};
    @%p1 ld.global.nc.v2.f32 {%fx2, %fx3}, [%rd_g1 + 288]; @%p1 mul.rn.f32 %fx2, %fx2, 0fBFB8AA3B; @%p1 ex2.approx.f32 %fx2, %fx2; @%p1 add.rn.f32 %fx2, %fx2, 1.0; @%p1 rcp.approx.f32 %fx2, %fx2; @%p1 mul.rn.f32 %fx3, %fx3, 0fBFB8AA3B; @%p1 ex2.approx.f32 %fx3, %fx3; @%p1 add.rn.f32 %fx3, %fx3, 1.0; @%p1 rcp.approx.f32 %fx3, %fx3; @%p1 mul.rn.f32 %fo38, %fo38, %fx1; @%p1 mul.rn.f32 %fo38, %fo38, %fx2; @%p1 mul.rn.f32 %fo39, %fo39, %fx1; @%p1 mul.rn.f32 %fo39, %fo39, %fx3; @%p1 st.global.v2.f32 [%rd_o1 + 288], {%fo38, %fo39};
    @%p0 ld.global.nc.v2.f32 {%fx2, %fx3}, [%rd_g0 + 320]; @%p0 mul.rn.f32 %fx2, %fx2, 0fBFB8AA3B; @%p0 ex2.approx.f32 %fx2, %fx2; @%p0 add.rn.f32 %fx2, %fx2, 1.0; @%p0 rcp.approx.f32 %fx2, %fx2; @%p0 mul.rn.f32 %fx3, %fx3, 0fBFB8AA3B; @%p0 ex2.approx.f32 %fx3, %fx3; @%p0 add.rn.f32 %fx3, %fx3, 1.0; @%p0 rcp.approx.f32 %fx3, %fx3; @%p0 mul.rn.f32 %fo40, %fo40, %fx0; @%p0 mul.rn.f32 %fo40, %fo40, %fx2; @%p0 mul.rn.f32 %fo41, %fo41, %fx0; @%p0 mul.rn.f32 %fo41, %fo41, %fx3; @%p0 st.global.v2.f32 [%rd_o0 + 320], {%fo40, %fo41};
    @%p1 ld.global.nc.v2.f32 {%fx2, %fx3}, [%rd_g1 + 320]; @%p1 mul.rn.f32 %fx2, %fx2, 0fBFB8AA3B; @%p1 ex2.approx.f32 %fx2, %fx2; @%p1 add.rn.f32 %fx2, %fx2, 1.0; @%p1 rcp.approx.f32 %fx2, %fx2; @%p1 mul.rn.f32 %fx3, %fx3, 0fBFB8AA3B; @%p1 ex2.approx.f32 %fx3, %fx3; @%p1 add.rn.f32 %fx3, %fx3, 1.0; @%p1 rcp.approx.f32 %fx3, %fx3; @%p1 mul.rn.f32 %fo42, %fo42, %fx1; @%p1 mul.rn.f32 %fo42, %fo42, %fx2; @%p1 mul.rn.f32 %fo43, %fo43, %fx1; @%p1 mul.rn.f32 %fo43, %fo43, %fx3; @%p1 st.global.v2.f32 [%rd_o1 + 320], {%fo42, %fo43};
    @%p0 ld.global.nc.v2.f32 {%fx2, %fx3}, [%rd_g0 + 352]; @%p0 mul.rn.f32 %fx2, %fx2, 0fBFB8AA3B; @%p0 ex2.approx.f32 %fx2, %fx2; @%p0 add.rn.f32 %fx2, %fx2, 1.0; @%p0 rcp.approx.f32 %fx2, %fx2; @%p0 mul.rn.f32 %fx3, %fx3, 0fBFB8AA3B; @%p0 ex2.approx.f32 %fx3, %fx3; @%p0 add.rn.f32 %fx3, %fx3, 1.0; @%p0 rcp.approx.f32 %fx3, %fx3; @%p0 mul.rn.f32 %fo44, %fo44, %fx0; @%p0 mul.rn.f32 %fo44, %fo44, %fx2; @%p0 mul.rn.f32 %fo45, %fo45, %fx0; @%p0 mul.rn.f32 %fo45, %fo45, %fx3; @%p0 st.global.v2.f32 [%rd_o0 + 352], {%fo44, %fo45};
    @%p1 ld.global.nc.v2.f32 {%fx2, %fx3}, [%rd_g1 + 352]; @%p1 mul.rn.f32 %fx2, %fx2, 0fBFB8AA3B; @%p1 ex2.approx.f32 %fx2, %fx2; @%p1 add.rn.f32 %fx2, %fx2, 1.0; @%p1 rcp.approx.f32 %fx2, %fx2; @%p1 mul.rn.f32 %fx3, %fx3, 0fBFB8AA3B; @%p1 ex2.approx.f32 %fx3, %fx3; @%p1 add.rn.f32 %fx3, %fx3, 1.0; @%p1 rcp.approx.f32 %fx3, %fx3; @%p1 mul.rn.f32 %fo46, %fo46, %fx1; @%p1 mul.rn.f32 %fo46, %fo46, %fx2; @%p1 mul.rn.f32 %fo47, %fo47, %fx1; @%p1 mul.rn.f32 %fo47, %fo47, %fx3; @%p1 st.global.v2.f32 [%rd_o1 + 352], {%fo46, %fo47};
    @%p0 ld.global.nc.v2.f32 {%fx2, %fx3}, [%rd_g0 + 384]; @%p0 mul.rn.f32 %fx2, %fx2, 0fBFB8AA3B; @%p0 ex2.approx.f32 %fx2, %fx2; @%p0 add.rn.f32 %fx2, %fx2, 1.0; @%p0 rcp.approx.f32 %fx2, %fx2; @%p0 mul.rn.f32 %fx3, %fx3, 0fBFB8AA3B; @%p0 ex2.approx.f32 %fx3, %fx3; @%p0 add.rn.f32 %fx3, %fx3, 1.0; @%p0 rcp.approx.f32 %fx3, %fx3; @%p0 mul.rn.f32 %fo48, %fo48, %fx0; @%p0 mul.rn.f32 %fo48, %fo48, %fx2; @%p0 mul.rn.f32 %fo49, %fo49, %fx0; @%p0 mul.rn.f32 %fo49, %fo49, %fx3; @%p0 st.global.v2.f32 [%rd_o0 + 384], {%fo48, %fo49};
    @%p1 ld.global.nc.v2.f32 {%fx2, %fx3}, [%rd_g1 + 384]; @%p1 mul.rn.f32 %fx2, %fx2, 0fBFB8AA3B; @%p1 ex2.approx.f32 %fx2, %fx2; @%p1 add.rn.f32 %fx2, %fx2, 1.0; @%p1 rcp.approx.f32 %fx2, %fx2; @%p1 mul.rn.f32 %fx3, %fx3, 0fBFB8AA3B; @%p1 ex2.approx.f32 %fx3, %fx3; @%p1 add.rn.f32 %fx3, %fx3, 1.0; @%p1 rcp.approx.f32 %fx3, %fx3; @%p1 mul.rn.f32 %fo50, %fo50, %fx1; @%p1 mul.rn.f32 %fo50, %fo50, %fx2; @%p1 mul.rn.f32 %fo51, %fo51, %fx1; @%p1 mul.rn.f32 %fo51, %fo51, %fx3; @%p1 st.global.v2.f32 [%rd_o1 + 384], {%fo50, %fo51};
    @%p0 ld.global.nc.v2.f32 {%fx2, %fx3}, [%rd_g0 + 416]; @%p0 mul.rn.f32 %fx2, %fx2, 0fBFB8AA3B; @%p0 ex2.approx.f32 %fx2, %fx2; @%p0 add.rn.f32 %fx2, %fx2, 1.0; @%p0 rcp.approx.f32 %fx2, %fx2; @%p0 mul.rn.f32 %fx3, %fx3, 0fBFB8AA3B; @%p0 ex2.approx.f32 %fx3, %fx3; @%p0 add.rn.f32 %fx3, %fx3, 1.0; @%p0 rcp.approx.f32 %fx3, %fx3; @%p0 mul.rn.f32 %fo52, %fo52, %fx0; @%p0 mul.rn.f32 %fo52, %fo52, %fx2; @%p0 mul.rn.f32 %fo53, %fo53, %fx0; @%p0 mul.rn.f32 %fo53, %fo53, %fx3; @%p0 st.global.v2.f32 [%rd_o0 + 416], {%fo52, %fo53};
    @%p1 ld.global.nc.v2.f32 {%fx2, %fx3}, [%rd_g1 + 416]; @%p1 mul.rn.f32 %fx2, %fx2, 0fBFB8AA3B; @%p1 ex2.approx.f32 %fx2, %fx2; @%p1 add.rn.f32 %fx2, %fx2, 1.0; @%p1 rcp.approx.f32 %fx2, %fx2; @%p1 mul.rn.f32 %fx3, %fx3, 0fBFB8AA3B; @%p1 ex2.approx.f32 %fx3, %fx3; @%p1 add.rn.f32 %fx3, %fx3, 1.0; @%p1 rcp.approx.f32 %fx3, %fx3; @%p1 mul.rn.f32 %fo54, %fo54, %fx1; @%p1 mul.rn.f32 %fo54, %fo54, %fx2; @%p1 mul.rn.f32 %fo55, %fo55, %fx1; @%p1 mul.rn.f32 %fo55, %fo55, %fx3; @%p1 st.global.v2.f32 [%rd_o1 + 416], {%fo54, %fo55};
    @%p0 ld.global.nc.v2.f32 {%fx2, %fx3}, [%rd_g0 + 448]; @%p0 mul.rn.f32 %fx2, %fx2, 0fBFB8AA3B; @%p0 ex2.approx.f32 %fx2, %fx2; @%p0 add.rn.f32 %fx2, %fx2, 1.0; @%p0 rcp.approx.f32 %fx2, %fx2; @%p0 mul.rn.f32 %fx3, %fx3, 0fBFB8AA3B; @%p0 ex2.approx.f32 %fx3, %fx3; @%p0 add.rn.f32 %fx3, %fx3, 1.0; @%p0 rcp.approx.f32 %fx3, %fx3; @%p0 mul.rn.f32 %fo56, %fo56, %fx0; @%p0 mul.rn.f32 %fo56, %fo56, %fx2; @%p0 mul.rn.f32 %fo57, %fo57, %fx0; @%p0 mul.rn.f32 %fo57, %fo57, %fx3; @%p0 st.global.v2.f32 [%rd_o0 + 448], {%fo56, %fo57};
    @%p1 ld.global.nc.v2.f32 {%fx2, %fx3}, [%rd_g1 + 448]; @%p1 mul.rn.f32 %fx2, %fx2, 0fBFB8AA3B; @%p1 ex2.approx.f32 %fx2, %fx2; @%p1 add.rn.f32 %fx2, %fx2, 1.0; @%p1 rcp.approx.f32 %fx2, %fx2; @%p1 mul.rn.f32 %fx3, %fx3, 0fBFB8AA3B; @%p1 ex2.approx.f32 %fx3, %fx3; @%p1 add.rn.f32 %fx3, %fx3, 1.0; @%p1 rcp.approx.f32 %fx3, %fx3; @%p1 mul.rn.f32 %fo58, %fo58, %fx1; @%p1 mul.rn.f32 %fo58, %fo58, %fx2; @%p1 mul.rn.f32 %fo59, %fo59, %fx1; @%p1 mul.rn.f32 %fo59, %fo59, %fx3; @%p1 st.global.v2.f32 [%rd_o1 + 448], {%fo58, %fo59};
    @%p0 ld.global.nc.v2.f32 {%fx2, %fx3}, [%rd_g0 + 480]; @%p0 mul.rn.f32 %fx2, %fx2, 0fBFB8AA3B; @%p0 ex2.approx.f32 %fx2, %fx2; @%p0 add.rn.f32 %fx2, %fx2, 1.0; @%p0 rcp.approx.f32 %fx2, %fx2; @%p0 mul.rn.f32 %fx3, %fx3, 0fBFB8AA3B; @%p0 ex2.approx.f32 %fx3, %fx3; @%p0 add.rn.f32 %fx3, %fx3, 1.0; @%p0 rcp.approx.f32 %fx3, %fx3; @%p0 mul.rn.f32 %fo60, %fo60, %fx0; @%p0 mul.rn.f32 %fo60, %fo60, %fx2; @%p0 mul.rn.f32 %fo61, %fo61, %fx0; @%p0 mul.rn.f32 %fo61, %fo61, %fx3; @%p0 st.global.v2.f32 [%rd_o0 + 480], {%fo60, %fo61};
    @%p1 ld.global.nc.v2.f32 {%fx2, %fx3}, [%rd_g1 + 480]; @%p1 mul.rn.f32 %fx2, %fx2, 0fBFB8AA3B; @%p1 ex2.approx.f32 %fx2, %fx2; @%p1 add.rn.f32 %fx2, %fx2, 1.0; @%p1 rcp.approx.f32 %fx2, %fx2; @%p1 mul.rn.f32 %fx3, %fx3, 0fBFB8AA3B; @%p1 ex2.approx.f32 %fx3, %fx3; @%p1 add.rn.f32 %fx3, %fx3, 1.0; @%p1 rcp.approx.f32 %fx3, %fx3; @%p1 mul.rn.f32 %fo62, %fo62, %fx1; @%p1 mul.rn.f32 %fo62, %fo62, %fx2; @%p1 mul.rn.f32 %fo63, %fo63, %fx1; @%p1 mul.rn.f32 %fo63, %fo63, %fx3; @%p1 st.global.v2.f32 [%rd_o1 + 480], {%fo62, %fo63};
    ret;
}

// 6. q_blocks_i2_attn_res_mix_v4 (512t 1-pass reg-resident for H <= 4096 + 2-pass fallback, K <= 6, 0-ULP BI)
//    Grid = (M, 1, 1), Block = (512, 1, 1). Identical 13-param ABI to i2_attn_res_mix_f32.
.visible .entry q_blocks_i2_attn_res_mix_v4(
    .param .u64 p_s0, .param .u64 p_s1, .param .u64 p_s2, .param .u64 p_s3, .param .u64 p_s4, .param .u64 p_s5,
    .param .u64 p_q, .param .u64 p_out,
    .param .u32 p_k, .param .u32 p_nq, .param .u32 p_m, .param .u32 p_h, .param .f32 p_eps
) {
    .shared .align 8 .u64 s_ptrs[6];
    .shared .align 16 .f32 s_red[480];   // [k in 0..6][metric 0..5][warp 0..16]
    .shared .align 16 .f32 s_inv[8];
    .shared .align 16 .f32 s_sc[24];
    .reg .u64 %ps, %pq, %pout, %row_off, %h_bytes, %m_bytes, %addr, %sptr, %soff, %soff0, %soff1, %tmp64;
    .reg .u32 %tx, %m, %K, %nq, %M, %H, %Hv, %k, %i, %lane, %warp, %mask, %qi, %idx, %rb;
    .reg .f32 %eps, %hf, %inv_sqrt_h, %ss, %d0, %d1, %d2, %d3, %o, %inv, %mx, %sm, %e;
    .reg .f32 %v0, %v1, %v2, %v3, %q0, %q1, %q2, %q3, %w0, %w1, %w2, %w3;
    .reg .f32 %a0, %a1, %a2, %a3, %b0, %b1, %b2, %b3, %c0, %c1, %c2, %c3, %e0, %e1, %e2, %e3;
    .reg .f32 %sa<24>, %sb<24>, %qa<16>, %qb<16>;
    .reg .pred %p, %p1p, %pi0, %pi1, %pq1, %pq2, %pq3, %pk<6>;

    ld.param.u64 %pq, [p_q]; ld.param.u64 %pout, [p_out];
    ld.param.u32 %K, [p_k]; ld.param.u32 %nq, [p_nq]; ld.param.u32 %M, [p_m]; ld.param.u32 %H, [p_h]; ld.param.f32 %eps, [p_eps];
    mov.u32 %tx, %tid.x; mov.u32 %m, %ctaid.x; and.b32 %lane, %tx, 31; shr.b32 %warp, %tx, 5; mov.u32 %mask, 0xffffffff;
    shr.u32 %Hv, %H, 2;
    mul.wide.u32 %row_off, %m, %H; shl.b64 %row_off, %row_off, 2;
    cvt.u64.u32 %h_bytes, %H; shl.b64 %h_bytes, %h_bytes, 2;
    mul.wide.u32 %m_bytes, %M, %H; shl.b64 %m_bytes, %m_bytes, 2;
    setp.eq.u32 %p, %tx, 0; @!%p bra L_ARV_PS;
    ld.param.u64 %tmp64, [p_s0]; add.u64 %tmp64, %tmp64, %row_off; st.shared.u64 [s_ptrs +  0], %tmp64;
    ld.param.u64 %tmp64, [p_s1]; add.u64 %tmp64, %tmp64, %row_off; st.shared.u64 [s_ptrs +  8], %tmp64;
    ld.param.u64 %tmp64, [p_s2]; add.u64 %tmp64, %tmp64, %row_off; st.shared.u64 [s_ptrs + 16], %tmp64;
    ld.param.u64 %tmp64, [p_s3]; add.u64 %tmp64, %tmp64, %row_off; st.shared.u64 [s_ptrs + 24], %tmp64;
    ld.param.u64 %tmp64, [p_s4]; add.u64 %tmp64, %tmp64, %row_off; st.shared.u64 [s_ptrs + 32], %tmp64;
    ld.param.u64 %tmp64, [p_s5]; add.u64 %tmp64, %tmp64, %row_off; st.shared.u64 [s_ptrs + 40], %tmp64;
L_ARV_PS: bar.sync 0;
    setp.gt.u32 %pq1, %nq, 1; setp.gt.u32 %pq2, %nq, 2; setp.gt.u32 %pq3, %nq, 3;
    setp.le.u32 %p1p, %Hv, 1024; @!%p1p bra L_ARV_2P;

    // ===== FAST 1-PASS REGISTER-RESIDENT PATH (H <= 4096) =====
    setp.lt.u32 %pi0, %tx, %Hv; add.u32 %i, %tx, 512; setp.lt.u32 %pi1, %i, %Hv;
    mul.wide.u32 %soff0, %tx, 16; mul.wide.u32 %soff1, %i, 16;
    setp.gt.u32 %pk0, %K, 0; setp.gt.u32 %pk1, %K, 1; setp.gt.u32 %pk2, %K, 2;
    setp.gt.u32 %pk3, %K, 3; setp.gt.u32 %pk4, %K, 4; setp.gt.u32 %pk5, %K, 5;
    // Zero-init q regs so inactive %pi0/%pi1 lanes never produce NaN * 0.0!
    mov.f32 %qa0,0.0; mov.f32 %qa1,0.0; mov.f32 %qa2,0.0; mov.f32 %qa3,0.0; mov.f32 %qb0,0.0; mov.f32 %qb1,0.0; mov.f32 %qb2,0.0; mov.f32 %qb3,0.0;
    mov.f32 %qa4,0.0; mov.f32 %qa5,0.0; mov.f32 %qa6,0.0; mov.f32 %qa7,0.0; mov.f32 %qb4,0.0; mov.f32 %qb5,0.0; mov.f32 %qb6,0.0; mov.f32 %qb7,0.0;
    mov.f32 %qa8,0.0; mov.f32 %qa9,0.0; mov.f32 %qa10,0.0; mov.f32 %qa11,0.0; mov.f32 %qb8,0.0; mov.f32 %qb9,0.0; mov.f32 %qb10,0.0; mov.f32 %qb11,0.0;
    mov.f32 %qa12,0.0; mov.f32 %qa13,0.0; mov.f32 %qa14,0.0; mov.f32 %qa15,0.0; mov.f32 %qb12,0.0; mov.f32 %qb13,0.0; mov.f32 %qb14,0.0; mov.f32 %qb15,0.0;
    // Load q[0..nq-1] ONCE into registers!
    add.u64 %addr, %pq, %soff0; @%pi0 ld.global.nc.v4.f32 {%qa0,%qa1,%qa2,%qa3}, [%addr];
    add.u64 %addr, %pq, %soff1; @%pi1 ld.global.nc.v4.f32 {%qb0,%qb1,%qb2,%qb3}, [%addr];
    @!%pq1 bra L_ARV_1P_K;
    add.u64 %addr, %pq, %h_bytes; add.u64 %tmp64, %addr, %soff0; @%pi0 ld.global.nc.v4.f32 {%qa4,%qa5,%qa6,%qa7}, [%tmp64];
    add.u64 %tmp64, %addr, %soff1; @%pi1 ld.global.nc.v4.f32 {%qb4,%qb5,%qb6,%qb7}, [%tmp64];
    @!%pq2 bra L_ARV_1P_K;
    add.u64 %addr, %addr, %h_bytes; add.u64 %tmp64, %addr, %soff0; @%pi0 ld.global.nc.v4.f32 {%qa8,%qa9,%qa10,%qa11}, [%tmp64];
    add.u64 %tmp64, %addr, %soff1; @%pi1 ld.global.nc.v4.f32 {%qb8,%qb9,%qb10,%qb11}, [%tmp64];
    @!%pq3 bra L_ARV_1P_K;
    add.u64 %addr, %addr, %h_bytes; add.u64 %tmp64, %addr, %soff0; @%pi0 ld.global.nc.v4.f32 {%qa12,%qa13,%qa14,%qa15}, [%tmp64];
    add.u64 %tmp64, %addr, %soff1; @%pi1 ld.global.nc.v4.f32 {%qb12,%qb13,%qb14,%qb15}, [%tmp64];
L_ARV_1P_K:
    @!%pk0 bra L_ARV_RED;
    ld.shared.u64 %ps, [s_ptrs + 0];
    mov.f32 %sa0,0.0; mov.f32 %sa1,0.0; mov.f32 %sa2,0.0; mov.f32 %sa3,0.0;
    mov.f32 %sb0,0.0; mov.f32 %sb1,0.0; mov.f32 %sb2,0.0; mov.f32 %sb3,0.0;
    add.u64 %addr, %ps, %soff0; @%pi0 ld.global.nc.v4.f32 {%sa0,%sa1,%sa2,%sa3}, [%addr];
    add.u64 %addr, %ps, %soff1; @%pi1 ld.global.nc.v4.f32 {%sb0,%sb1,%sb2,%sb3}, [%addr];
    mul.rn.f32 %ss,%sa0,%sa0; fma.rn.f32 %ss,%sa1,%sa1,%ss; fma.rn.f32 %ss,%sa2,%sa2,%ss; fma.rn.f32 %ss,%sa3,%sa3,%ss;
    fma.rn.f32 %ss,%sb0,%sb0,%ss; fma.rn.f32 %ss,%sb1,%sb1,%ss; fma.rn.f32 %ss,%sb2,%sb2,%ss; fma.rn.f32 %ss,%sb3,%sb3,%ss;
    mul.rn.f32 %d0,%qa0,%sa0; fma.rn.f32 %d0,%qa1,%sa1,%d0; fma.rn.f32 %d0,%qa2,%sa2,%d0; fma.rn.f32 %d0,%qa3,%sa3,%d0;
    fma.rn.f32 %d0,%qb0,%sb0,%d0; fma.rn.f32 %d0,%qb1,%sb1,%d0; fma.rn.f32 %d0,%qb2,%sb2,%d0; fma.rn.f32 %d0,%qb3,%sb3,%d0;
    mov.f32 %d1,0.0; mov.f32 %d2,0.0; mov.f32 %d3,0.0;
    @!%pq1 bra L_ARV_1R0;
    mul.rn.f32 %d1,%qa4,%sa0; fma.rn.f32 %d1,%qa5,%sa1,%d1; fma.rn.f32 %d1,%qa6,%sa2,%d1; fma.rn.f32 %d1,%qa7,%sa3,%d1;
    fma.rn.f32 %d1,%qb4,%sb0,%d1; fma.rn.f32 %d1,%qb5,%sb1,%d1; fma.rn.f32 %d1,%qb6,%sb2,%d1; fma.rn.f32 %d1,%qb7,%sb3,%d1;
    @!%pq2 bra L_ARV_1R0;
    mul.rn.f32 %d2,%qa8,%sa0; fma.rn.f32 %d2,%qa9,%sa1,%d2; fma.rn.f32 %d2,%qa10,%sa2,%d2; fma.rn.f32 %d2,%qa11,%sa3,%d2;
    fma.rn.f32 %d2,%qb8,%sb0,%d2; fma.rn.f32 %d2,%qb9,%sb1,%d2; fma.rn.f32 %d2,%qb10,%sb2,%d2; fma.rn.f32 %d2,%qb11,%sb3,%d2;
    @!%pq3 bra L_ARV_1R0;
    mul.rn.f32 %d3,%qa12,%sa0; fma.rn.f32 %d3,%qa13,%sa1,%d3; fma.rn.f32 %d3,%qa14,%sa2,%d3; fma.rn.f32 %d3,%qa15,%sa3,%d3;
    fma.rn.f32 %d3,%qb12,%sb0,%d3; fma.rn.f32 %d3,%qb13,%sb1,%d3; fma.rn.f32 %d3,%qb14,%sb2,%d3; fma.rn.f32 %d3,%qb15,%sb3,%d3;
L_ARV_1R0:
    shfl.sync.bfly.b32 %o,%ss,16,31,%mask; add.rn.f32 %ss,%ss,%o; shfl.sync.bfly.b32 %o,%ss,8,31,%mask; add.rn.f32 %ss,%ss,%o; shfl.sync.bfly.b32 %o,%ss,4,31,%mask; add.rn.f32 %ss,%ss,%o; shfl.sync.bfly.b32 %o,%ss,2,31,%mask; add.rn.f32 %ss,%ss,%o; shfl.sync.bfly.b32 %o,%ss,1,31,%mask; add.rn.f32 %ss,%ss,%o;
    shfl.sync.bfly.b32 %o,%d0,16,31,%mask; add.rn.f32 %d0,%d0,%o; shfl.sync.bfly.b32 %o,%d0,8,31,%mask; add.rn.f32 %d0,%d0,%o; shfl.sync.bfly.b32 %o,%d0,4,31,%mask; add.rn.f32 %d0,%d0,%o; shfl.sync.bfly.b32 %o,%d0,2,31,%mask; add.rn.f32 %d0,%d0,%o; shfl.sync.bfly.b32 %o,%d0,1,31,%mask; add.rn.f32 %d0,%d0,%o;
    @!%pq1 bra L_ARV_1S0;
    shfl.sync.bfly.b32 %o,%d1,16,31,%mask; add.rn.f32 %d1,%d1,%o; shfl.sync.bfly.b32 %o,%d1,8,31,%mask; add.rn.f32 %d1,%d1,%o; shfl.sync.bfly.b32 %o,%d1,4,31,%mask; add.rn.f32 %d1,%d1,%o; shfl.sync.bfly.b32 %o,%d1,2,31,%mask; add.rn.f32 %d1,%d1,%o; shfl.sync.bfly.b32 %o,%d1,1,31,%mask; add.rn.f32 %d1,%d1,%o;
    @!%pq2 bra L_ARV_1S0;
    shfl.sync.bfly.b32 %o,%d2,16,31,%mask; add.rn.f32 %d2,%d2,%o; shfl.sync.bfly.b32 %o,%d2,8,31,%mask; add.rn.f32 %d2,%d2,%o; shfl.sync.bfly.b32 %o,%d2,4,31,%mask; add.rn.f32 %d2,%d2,%o; shfl.sync.bfly.b32 %o,%d2,2,31,%mask; add.rn.f32 %d2,%d2,%o; shfl.sync.bfly.b32 %o,%d2,1,31,%mask; add.rn.f32 %d2,%d2,%o;
    @!%pq3 bra L_ARV_1S0;
    shfl.sync.bfly.b32 %o,%d3,16,31,%mask; add.rn.f32 %d3,%d3,%o; shfl.sync.bfly.b32 %o,%d3,8,31,%mask; add.rn.f32 %d3,%d3,%o; shfl.sync.bfly.b32 %o,%d3,4,31,%mask; add.rn.f32 %d3,%d3,%o; shfl.sync.bfly.b32 %o,%d3,2,31,%mask; add.rn.f32 %d3,%d3,%o; shfl.sync.bfly.b32 %o,%d3,1,31,%mask; add.rn.f32 %d3,%d3,%o;
L_ARV_1S0: setp.eq.u32 %p, %lane, 0; @!%p bra L_ARV_1N0;
    shl.b32 %idx, %warp, 2; add.u32 %rb, %idx, 0; mov.u64 %sptr, s_red; cvt.u64.u32 %soff, %rb; add.u64 %sptr, %sptr, %soff;
    st.shared.f32 [%sptr +   0], %ss; st.shared.f32 [%sptr +  64], %d0; st.shared.f32 [%sptr + 128], %d1; st.shared.f32 [%sptr + 192], %d2; st.shared.f32 [%sptr + 256], %d3;
L_ARV_1N0:
    @!%pk1 bra L_ARV_RED;
    ld.shared.u64 %ps, [s_ptrs + 8];
    mov.f32 %sa4,0.0; mov.f32 %sa5,0.0; mov.f32 %sa6,0.0; mov.f32 %sa7,0.0;
    mov.f32 %sb4,0.0; mov.f32 %sb5,0.0; mov.f32 %sb6,0.0; mov.f32 %sb7,0.0;
    add.u64 %addr, %ps, %soff0; @%pi0 ld.global.nc.v4.f32 {%sa4,%sa5,%sa6,%sa7}, [%addr];
    add.u64 %addr, %ps, %soff1; @%pi1 ld.global.nc.v4.f32 {%sb4,%sb5,%sb6,%sb7}, [%addr];
    mul.rn.f32 %ss,%sa4,%sa4; fma.rn.f32 %ss,%sa5,%sa5,%ss; fma.rn.f32 %ss,%sa6,%sa6,%ss; fma.rn.f32 %ss,%sa7,%sa7,%ss;
    fma.rn.f32 %ss,%sb4,%sb4,%ss; fma.rn.f32 %ss,%sb5,%sb5,%ss; fma.rn.f32 %ss,%sb6,%sb6,%ss; fma.rn.f32 %ss,%sb7,%sb7,%ss;
    mul.rn.f32 %d0,%qa0,%sa4; fma.rn.f32 %d0,%qa1,%sa5,%d0; fma.rn.f32 %d0,%qa2,%sa6,%d0; fma.rn.f32 %d0,%qa3,%sa7,%d0;
    fma.rn.f32 %d0,%qb0,%sb4,%d0; fma.rn.f32 %d0,%qb1,%sb5,%d0; fma.rn.f32 %d0,%qb2,%sb6,%d0; fma.rn.f32 %d0,%qb3,%sb7,%d0;
    mov.f32 %d1,0.0; mov.f32 %d2,0.0; mov.f32 %d3,0.0;
    @!%pq1 bra L_ARV_1R1;
    mul.rn.f32 %d1,%qa4,%sa4; fma.rn.f32 %d1,%qa5,%sa5,%d1; fma.rn.f32 %d1,%qa6,%sa6,%d1; fma.rn.f32 %d1,%qa7,%sa7,%d1;
    fma.rn.f32 %d1,%qb4,%sb4,%d1; fma.rn.f32 %d1,%qb5,%sb5,%d1; fma.rn.f32 %d1,%qb6,%sb6,%d1; fma.rn.f32 %d1,%qb7,%sb7,%d1;
    @!%pq2 bra L_ARV_1R1;
    mul.rn.f32 %d2,%qa8,%sa4; fma.rn.f32 %d2,%qa9,%sa5,%d2; fma.rn.f32 %d2,%qa10,%sa6,%d2; fma.rn.f32 %d2,%qa11,%sa7,%d2;
    fma.rn.f32 %d2,%qb8,%sb4,%d2; fma.rn.f32 %d2,%qb9,%sb5,%d2; fma.rn.f32 %d2,%qb10,%sb6,%d2; fma.rn.f32 %d2,%qb11,%sb7,%d2;
    @!%pq3 bra L_ARV_1R1;
    mul.rn.f32 %d3,%qa12,%sa4; fma.rn.f32 %d3,%qa13,%sa5,%d3; fma.rn.f32 %d3,%qa14,%sa6,%d3; fma.rn.f32 %d3,%qa15,%sa7,%d3;
    fma.rn.f32 %d3,%qb12,%sb4,%d3; fma.rn.f32 %d3,%qb13,%sb5,%d3; fma.rn.f32 %d3,%qb14,%sb6,%d3; fma.rn.f32 %d3,%qb15,%sb7,%d3;
L_ARV_1R1:
    shfl.sync.bfly.b32 %o,%ss,16,31,%mask; add.rn.f32 %ss,%ss,%o; shfl.sync.bfly.b32 %o,%ss,8,31,%mask; add.rn.f32 %ss,%ss,%o; shfl.sync.bfly.b32 %o,%ss,4,31,%mask; add.rn.f32 %ss,%ss,%o; shfl.sync.bfly.b32 %o,%ss,2,31,%mask; add.rn.f32 %ss,%ss,%o; shfl.sync.bfly.b32 %o,%ss,1,31,%mask; add.rn.f32 %ss,%ss,%o;
    shfl.sync.bfly.b32 %o,%d0,16,31,%mask; add.rn.f32 %d0,%d0,%o; shfl.sync.bfly.b32 %o,%d0,8,31,%mask; add.rn.f32 %d0,%d0,%o; shfl.sync.bfly.b32 %o,%d0,4,31,%mask; add.rn.f32 %d0,%d0,%o; shfl.sync.bfly.b32 %o,%d0,2,31,%mask; add.rn.f32 %d0,%d0,%o; shfl.sync.bfly.b32 %o,%d0,1,31,%mask; add.rn.f32 %d0,%d0,%o;
    @!%pq1 bra L_ARV_1S1;
    shfl.sync.bfly.b32 %o,%d1,16,31,%mask; add.rn.f32 %d1,%d1,%o; shfl.sync.bfly.b32 %o,%d1,8,31,%mask; add.rn.f32 %d1,%d1,%o; shfl.sync.bfly.b32 %o,%d1,4,31,%mask; add.rn.f32 %d1,%d1,%o; shfl.sync.bfly.b32 %o,%d1,2,31,%mask; add.rn.f32 %d1,%d1,%o; shfl.sync.bfly.b32 %o,%d1,1,31,%mask; add.rn.f32 %d1,%d1,%o;
    @!%pq2 bra L_ARV_1S1;
    shfl.sync.bfly.b32 %o,%d2,16,31,%mask; add.rn.f32 %d2,%d2,%o; shfl.sync.bfly.b32 %o,%d2,8,31,%mask; add.rn.f32 %d2,%d2,%o; shfl.sync.bfly.b32 %o,%d2,4,31,%mask; add.rn.f32 %d2,%d2,%o; shfl.sync.bfly.b32 %o,%d2,2,31,%mask; add.rn.f32 %d2,%d2,%o; shfl.sync.bfly.b32 %o,%d2,1,31,%mask; add.rn.f32 %d2,%d2,%o;
    @!%pq3 bra L_ARV_1S1;
    shfl.sync.bfly.b32 %o,%d3,16,31,%mask; add.rn.f32 %d3,%d3,%o; shfl.sync.bfly.b32 %o,%d3,8,31,%mask; add.rn.f32 %d3,%d3,%o; shfl.sync.bfly.b32 %o,%d3,4,31,%mask; add.rn.f32 %d3,%d3,%o; shfl.sync.bfly.b32 %o,%d3,2,31,%mask; add.rn.f32 %d3,%d3,%o; shfl.sync.bfly.b32 %o,%d3,1,31,%mask; add.rn.f32 %d3,%d3,%o;
L_ARV_1S1: setp.eq.u32 %p, %lane, 0; @!%p bra L_ARV_1N1;
    shl.b32 %idx, %warp, 2; add.u32 %rb, %idx, 320; mov.u64 %sptr, s_red; cvt.u64.u32 %soff, %rb; add.u64 %sptr, %sptr, %soff;
    st.shared.f32 [%sptr +   0], %ss; st.shared.f32 [%sptr +  64], %d0; st.shared.f32 [%sptr + 128], %d1; st.shared.f32 [%sptr + 192], %d2; st.shared.f32 [%sptr + 256], %d3;
L_ARV_1N1:
    @!%pk2 bra L_ARV_RED;
    ld.shared.u64 %ps, [s_ptrs + 16];
    mov.f32 %sa8,0.0; mov.f32 %sa9,0.0; mov.f32 %sa10,0.0; mov.f32 %sa11,0.0;
    mov.f32 %sb8,0.0; mov.f32 %sb9,0.0; mov.f32 %sb10,0.0; mov.f32 %sb11,0.0;
    add.u64 %addr, %ps, %soff0; @%pi0 ld.global.nc.v4.f32 {%sa8,%sa9,%sa10,%sa11}, [%addr];
    add.u64 %addr, %ps, %soff1; @%pi1 ld.global.nc.v4.f32 {%sb8,%sb9,%sb10,%sb11}, [%addr];
    mul.rn.f32 %ss,%sa8,%sa8; fma.rn.f32 %ss,%sa9,%sa9,%ss; fma.rn.f32 %ss,%sa10,%sa10,%ss; fma.rn.f32 %ss,%sa11,%sa11,%ss;
    fma.rn.f32 %ss,%sb8,%sb8,%ss; fma.rn.f32 %ss,%sb9,%sb9,%ss; fma.rn.f32 %ss,%sb10,%sb10,%ss; fma.rn.f32 %ss,%sb11,%sb11,%ss;
    mul.rn.f32 %d0,%qa0,%sa8; fma.rn.f32 %d0,%qa1,%sa9,%d0; fma.rn.f32 %d0,%qa2,%sa10,%d0; fma.rn.f32 %d0,%qa3,%sa11,%d0;
    fma.rn.f32 %d0,%qb0,%sb8,%d0; fma.rn.f32 %d0,%qb1,%sb9,%d0; fma.rn.f32 %d0,%qb2,%sb10,%d0; fma.rn.f32 %d0,%qb3,%sb11,%d0;
    mov.f32 %d1,0.0; mov.f32 %d2,0.0; mov.f32 %d3,0.0;
    @!%pq1 bra L_ARV_1R2;
    mul.rn.f32 %d1,%qa4,%sa8; fma.rn.f32 %d1,%qa5,%sa9,%d1; fma.rn.f32 %d1,%qa6,%sa10,%d1; fma.rn.f32 %d1,%qa7,%sa11,%d1;
    fma.rn.f32 %d1,%qb4,%sb8,%d1; fma.rn.f32 %d1,%qb5,%sb9,%d1; fma.rn.f32 %d1,%qb6,%sb10,%d1; fma.rn.f32 %d1,%qb7,%sb11,%d1;
    @!%pq2 bra L_ARV_1R2;
    mul.rn.f32 %d2,%qa8,%sa8; fma.rn.f32 %d2,%qa9,%sa9,%d2; fma.rn.f32 %d2,%qa10,%sa10,%d2; fma.rn.f32 %d2,%qa11,%sa11,%d2;
    fma.rn.f32 %d2,%qb8,%sb8,%d2; fma.rn.f32 %d2,%qb9,%sb9,%d2; fma.rn.f32 %d2,%qb10,%sb10,%d2; fma.rn.f32 %d2,%qb11,%sb11,%d2;
    @!%pq3 bra L_ARV_1R2;
    mul.rn.f32 %d3,%qa12,%sa8; fma.rn.f32 %d3,%qa13,%sa9,%d3; fma.rn.f32 %d3,%qa14,%sa10,%d3; fma.rn.f32 %d3,%qa15,%sa11,%d3;
    fma.rn.f32 %d3,%qb12,%sb8,%d3; fma.rn.f32 %d3,%qb13,%sb9,%d3; fma.rn.f32 %d3,%qb14,%sb10,%d3; fma.rn.f32 %d3,%qb15,%sb11,%d3;
L_ARV_1R2:
    shfl.sync.bfly.b32 %o,%ss,16,31,%mask; add.rn.f32 %ss,%ss,%o; shfl.sync.bfly.b32 %o,%ss,8,31,%mask; add.rn.f32 %ss,%ss,%o; shfl.sync.bfly.b32 %o,%ss,4,31,%mask; add.rn.f32 %ss,%ss,%o; shfl.sync.bfly.b32 %o,%ss,2,31,%mask; add.rn.f32 %ss,%ss,%o; shfl.sync.bfly.b32 %o,%ss,1,31,%mask; add.rn.f32 %ss,%ss,%o;
    shfl.sync.bfly.b32 %o,%d0,16,31,%mask; add.rn.f32 %d0,%d0,%o; shfl.sync.bfly.b32 %o,%d0,8,31,%mask; add.rn.f32 %d0,%d0,%o; shfl.sync.bfly.b32 %o,%d0,4,31,%mask; add.rn.f32 %d0,%d0,%o; shfl.sync.bfly.b32 %o,%d0,2,31,%mask; add.rn.f32 %d0,%d0,%o; shfl.sync.bfly.b32 %o,%d0,1,31,%mask; add.rn.f32 %d0,%d0,%o;
    @!%pq1 bra L_ARV_1S2;
    shfl.sync.bfly.b32 %o,%d1,16,31,%mask; add.rn.f32 %d1,%d1,%o; shfl.sync.bfly.b32 %o,%d1,8,31,%mask; add.rn.f32 %d1,%d1,%o; shfl.sync.bfly.b32 %o,%d1,4,31,%mask; add.rn.f32 %d1,%d1,%o; shfl.sync.bfly.b32 %o,%d1,2,31,%mask; add.rn.f32 %d1,%d1,%o; shfl.sync.bfly.b32 %o,%d1,1,31,%mask; add.rn.f32 %d1,%d1,%o;
    @!%pq2 bra L_ARV_1S2;
    shfl.sync.bfly.b32 %o,%d2,16,31,%mask; add.rn.f32 %d2,%d2,%o; shfl.sync.bfly.b32 %o,%d2,8,31,%mask; add.rn.f32 %d2,%d2,%o; shfl.sync.bfly.b32 %o,%d2,4,31,%mask; add.rn.f32 %d2,%d2,%o; shfl.sync.bfly.b32 %o,%d2,2,31,%mask; add.rn.f32 %d2,%d2,%o; shfl.sync.bfly.b32 %o,%d2,1,31,%mask; add.rn.f32 %d2,%d2,%o;
    @!%pq3 bra L_ARV_1S2;
    shfl.sync.bfly.b32 %o,%d3,16,31,%mask; add.rn.f32 %d3,%d3,%o; shfl.sync.bfly.b32 %o,%d3,8,31,%mask; add.rn.f32 %d3,%d3,%o; shfl.sync.bfly.b32 %o,%d3,4,31,%mask; add.rn.f32 %d3,%d3,%o; shfl.sync.bfly.b32 %o,%d3,2,31,%mask; add.rn.f32 %d3,%d3,%o; shfl.sync.bfly.b32 %o,%d3,1,31,%mask; add.rn.f32 %d3,%d3,%o;
L_ARV_1S2: setp.eq.u32 %p, %lane, 0; @!%p bra L_ARV_1N2;
    shl.b32 %idx, %warp, 2; add.u32 %rb, %idx, 640; mov.u64 %sptr, s_red; cvt.u64.u32 %soff, %rb; add.u64 %sptr, %sptr, %soff;
    st.shared.f32 [%sptr +   0], %ss; st.shared.f32 [%sptr +  64], %d0; st.shared.f32 [%sptr + 128], %d1; st.shared.f32 [%sptr + 192], %d2; st.shared.f32 [%sptr + 256], %d3;
L_ARV_1N2:
    @!%pk3 bra L_ARV_RED;
    ld.shared.u64 %ps, [s_ptrs + 24];
    mov.f32 %sa12,0.0; mov.f32 %sa13,0.0; mov.f32 %sa14,0.0; mov.f32 %sa15,0.0;
    mov.f32 %sb12,0.0; mov.f32 %sb13,0.0; mov.f32 %sb14,0.0; mov.f32 %sb15,0.0;
    add.u64 %addr, %ps, %soff0; @%pi0 ld.global.nc.v4.f32 {%sa12,%sa13,%sa14,%sa15}, [%addr];
    add.u64 %addr, %ps, %soff1; @%pi1 ld.global.nc.v4.f32 {%sb12,%sb13,%sb14,%sb15}, [%addr];
    mul.rn.f32 %ss,%sa12,%sa12; fma.rn.f32 %ss,%sa13,%sa13,%ss; fma.rn.f32 %ss,%sa14,%sa14,%ss; fma.rn.f32 %ss,%sa15,%sa15,%ss;
    fma.rn.f32 %ss,%sb12,%sb12,%ss; fma.rn.f32 %ss,%sb13,%sb13,%ss; fma.rn.f32 %ss,%sb14,%sb14,%ss; fma.rn.f32 %ss,%sb15,%sb15,%ss;
    mul.rn.f32 %d0,%qa0,%sa12; fma.rn.f32 %d0,%qa1,%sa13,%d0; fma.rn.f32 %d0,%qa2,%sa14,%d0; fma.rn.f32 %d0,%qa3,%sa15,%d0;
    fma.rn.f32 %d0,%qb0,%sb12,%d0; fma.rn.f32 %d0,%qb1,%sb13,%d0; fma.rn.f32 %d0,%qb2,%sb14,%d0; fma.rn.f32 %d0,%qb3,%sb15,%d0;
    mov.f32 %d1,0.0; mov.f32 %d2,0.0; mov.f32 %d3,0.0;
    @!%pq1 bra L_ARV_1R3;
    mul.rn.f32 %d1,%qa4,%sa12; fma.rn.f32 %d1,%qa5,%sa13,%d1; fma.rn.f32 %d1,%qa6,%sa14,%d1; fma.rn.f32 %d1,%qa7,%sa15,%d1;
    fma.rn.f32 %d1,%qb4,%sb12,%d1; fma.rn.f32 %d1,%qb5,%sb13,%d1; fma.rn.f32 %d1,%qb6,%sb14,%d1; fma.rn.f32 %d1,%qb7,%sb15,%d1;
    @!%pq2 bra L_ARV_1R3;
    mul.rn.f32 %d2,%qa8,%sa12; fma.rn.f32 %d2,%qa9,%sa13,%d2; fma.rn.f32 %d2,%qa10,%sa14,%d2; fma.rn.f32 %d2,%qa11,%sa15,%d2;
    fma.rn.f32 %d2,%qb8,%sb12,%d2; fma.rn.f32 %d2,%qb9,%sb13,%d2; fma.rn.f32 %d2,%qb10,%sb14,%d2; fma.rn.f32 %d2,%qb11,%sb15,%d2;
    @!%pq3 bra L_ARV_1R3;
    mul.rn.f32 %d3,%qa12,%sa12; fma.rn.f32 %d3,%qa13,%sa13,%d3; fma.rn.f32 %d3,%qa14,%sa14,%d3; fma.rn.f32 %d3,%qa15,%sa15,%d3;
    fma.rn.f32 %d3,%qb12,%sb12,%d3; fma.rn.f32 %d3,%qb13,%sb13,%d3; fma.rn.f32 %d3,%qb14,%sb14,%d3; fma.rn.f32 %d3,%qb15,%sb15,%d3;
L_ARV_1R3:
    shfl.sync.bfly.b32 %o,%ss,16,31,%mask; add.rn.f32 %ss,%ss,%o; shfl.sync.bfly.b32 %o,%ss,8,31,%mask; add.rn.f32 %ss,%ss,%o; shfl.sync.bfly.b32 %o,%ss,4,31,%mask; add.rn.f32 %ss,%ss,%o; shfl.sync.bfly.b32 %o,%ss,2,31,%mask; add.rn.f32 %ss,%ss,%o; shfl.sync.bfly.b32 %o,%ss,1,31,%mask; add.rn.f32 %ss,%ss,%o;
    shfl.sync.bfly.b32 %o,%d0,16,31,%mask; add.rn.f32 %d0,%d0,%o; shfl.sync.bfly.b32 %o,%d0,8,31,%mask; add.rn.f32 %d0,%d0,%o; shfl.sync.bfly.b32 %o,%d0,4,31,%mask; add.rn.f32 %d0,%d0,%o; shfl.sync.bfly.b32 %o,%d0,2,31,%mask; add.rn.f32 %d0,%d0,%o; shfl.sync.bfly.b32 %o,%d0,1,31,%mask; add.rn.f32 %d0,%d0,%o;
    @!%pq1 bra L_ARV_1S3;
    shfl.sync.bfly.b32 %o,%d1,16,31,%mask; add.rn.f32 %d1,%d1,%o; shfl.sync.bfly.b32 %o,%d1,8,31,%mask; add.rn.f32 %d1,%d1,%o; shfl.sync.bfly.b32 %o,%d1,4,31,%mask; add.rn.f32 %d1,%d1,%o; shfl.sync.bfly.b32 %o,%d1,2,31,%mask; add.rn.f32 %d1,%d1,%o; shfl.sync.bfly.b32 %o,%d1,1,31,%mask; add.rn.f32 %d1,%d1,%o;
    @!%pq2 bra L_ARV_1S3;
    shfl.sync.bfly.b32 %o,%d2,16,31,%mask; add.rn.f32 %d2,%d2,%o; shfl.sync.bfly.b32 %o,%d2,8,31,%mask; add.rn.f32 %d2,%d2,%o; shfl.sync.bfly.b32 %o,%d2,4,31,%mask; add.rn.f32 %d2,%d2,%o; shfl.sync.bfly.b32 %o,%d2,2,31,%mask; add.rn.f32 %d2,%d2,%o; shfl.sync.bfly.b32 %o,%d2,1,31,%mask; add.rn.f32 %d2,%d2,%o;
    @!%pq3 bra L_ARV_1S3;
    shfl.sync.bfly.b32 %o,%d3,16,31,%mask; add.rn.f32 %d3,%d3,%o; shfl.sync.bfly.b32 %o,%d3,8,31,%mask; add.rn.f32 %d3,%d3,%o; shfl.sync.bfly.b32 %o,%d3,4,31,%mask; add.rn.f32 %d3,%d3,%o; shfl.sync.bfly.b32 %o,%d3,2,31,%mask; add.rn.f32 %d3,%d3,%o; shfl.sync.bfly.b32 %o,%d3,1,31,%mask; add.rn.f32 %d3,%d3,%o;
L_ARV_1S3: setp.eq.u32 %p, %lane, 0; @!%p bra L_ARV_1N3;
    shl.b32 %idx, %warp, 2; add.u32 %rb, %idx, 960; mov.u64 %sptr, s_red; cvt.u64.u32 %soff, %rb; add.u64 %sptr, %sptr, %soff;
    st.shared.f32 [%sptr +   0], %ss; st.shared.f32 [%sptr +  64], %d0; st.shared.f32 [%sptr + 128], %d1; st.shared.f32 [%sptr + 192], %d2; st.shared.f32 [%sptr + 256], %d3;
L_ARV_1N3:
    @!%pk4 bra L_ARV_RED;
    ld.shared.u64 %ps, [s_ptrs + 32];
    mov.f32 %sa16,0.0; mov.f32 %sa17,0.0; mov.f32 %sa18,0.0; mov.f32 %sa19,0.0;
    mov.f32 %sb16,0.0; mov.f32 %sb17,0.0; mov.f32 %sb18,0.0; mov.f32 %sb19,0.0;
    add.u64 %addr, %ps, %soff0; @%pi0 ld.global.nc.v4.f32 {%sa16,%sa17,%sa18,%sa19}, [%addr];
    add.u64 %addr, %ps, %soff1; @%pi1 ld.global.nc.v4.f32 {%sb16,%sb17,%sb18,%sb19}, [%addr];
    mul.rn.f32 %ss,%sa16,%sa16; fma.rn.f32 %ss,%sa17,%sa17,%ss; fma.rn.f32 %ss,%sa18,%sa18,%ss; fma.rn.f32 %ss,%sa19,%sa19,%ss;
    fma.rn.f32 %ss,%sb16,%sb16,%ss; fma.rn.f32 %ss,%sb17,%sb17,%ss; fma.rn.f32 %ss,%sb18,%sb18,%ss; fma.rn.f32 %ss,%sb19,%sb19,%ss;
    mul.rn.f32 %d0,%qa0,%sa16; fma.rn.f32 %d0,%qa1,%sa17,%d0; fma.rn.f32 %d0,%qa2,%sa18,%d0; fma.rn.f32 %d0,%qa3,%sa19,%d0;
    fma.rn.f32 %d0,%qb0,%sb16,%d0; fma.rn.f32 %d0,%qb1,%sb17,%d0; fma.rn.f32 %d0,%qb2,%sb18,%d0; fma.rn.f32 %d0,%qb3,%sb19,%d0;
    mov.f32 %d1,0.0; mov.f32 %d2,0.0; mov.f32 %d3,0.0;
    @!%pq1 bra L_ARV_1R4;
    mul.rn.f32 %d1,%qa4,%sa16; fma.rn.f32 %d1,%qa5,%sa17,%d1; fma.rn.f32 %d1,%qa6,%sa18,%d1; fma.rn.f32 %d1,%qa7,%sa19,%d1;
    fma.rn.f32 %d1,%qb4,%sb16,%d1; fma.rn.f32 %d1,%qb5,%sb17,%d1; fma.rn.f32 %d1,%qb6,%sb18,%d1; fma.rn.f32 %d1,%qb7,%sb19,%d1;
    @!%pq2 bra L_ARV_1R4;
    mul.rn.f32 %d2,%qa8,%sa16; fma.rn.f32 %d2,%qa9,%sa17,%d2; fma.rn.f32 %d2,%qa10,%sa18,%d2; fma.rn.f32 %d2,%qa11,%sa19,%d2;
    fma.rn.f32 %d2,%qb8,%sb16,%d2; fma.rn.f32 %d2,%qb9,%sb17,%d2; fma.rn.f32 %d2,%qb10,%sb18,%d2; fma.rn.f32 %d2,%qb11,%sb19,%d2;
    @!%pq3 bra L_ARV_1R4;
    mul.rn.f32 %d3,%qa12,%sa16; fma.rn.f32 %d3,%qa13,%sa17,%d3; fma.rn.f32 %d3,%qa14,%sa18,%d3; fma.rn.f32 %d3,%qa15,%sa19,%d3;
    fma.rn.f32 %d3,%qb12,%sb16,%d3; fma.rn.f32 %d3,%qb13,%sb17,%d3; fma.rn.f32 %d3,%qb14,%sb18,%d3; fma.rn.f32 %d3,%qb15,%sb19,%d3;
L_ARV_1R4:
    shfl.sync.bfly.b32 %o,%ss,16,31,%mask; add.rn.f32 %ss,%ss,%o; shfl.sync.bfly.b32 %o,%ss,8,31,%mask; add.rn.f32 %ss,%ss,%o; shfl.sync.bfly.b32 %o,%ss,4,31,%mask; add.rn.f32 %ss,%ss,%o; shfl.sync.bfly.b32 %o,%ss,2,31,%mask; add.rn.f32 %ss,%ss,%o; shfl.sync.bfly.b32 %o,%ss,1,31,%mask; add.rn.f32 %ss,%ss,%o;
    shfl.sync.bfly.b32 %o,%d0,16,31,%mask; add.rn.f32 %d0,%d0,%o; shfl.sync.bfly.b32 %o,%d0,8,31,%mask; add.rn.f32 %d0,%d0,%o; shfl.sync.bfly.b32 %o,%d0,4,31,%mask; add.rn.f32 %d0,%d0,%o; shfl.sync.bfly.b32 %o,%d0,2,31,%mask; add.rn.f32 %d0,%d0,%o; shfl.sync.bfly.b32 %o,%d0,1,31,%mask; add.rn.f32 %d0,%d0,%o;
    @!%pq1 bra L_ARV_1S4;
    shfl.sync.bfly.b32 %o,%d1,16,31,%mask; add.rn.f32 %d1,%d1,%o; shfl.sync.bfly.b32 %o,%d1,8,31,%mask; add.rn.f32 %d1,%d1,%o; shfl.sync.bfly.b32 %o,%d1,4,31,%mask; add.rn.f32 %d1,%d1,%o; shfl.sync.bfly.b32 %o,%d1,2,31,%mask; add.rn.f32 %d1,%d1,%o; shfl.sync.bfly.b32 %o,%d1,1,31,%mask; add.rn.f32 %d1,%d1,%o;
    @!%pq2 bra L_ARV_1S4;
    shfl.sync.bfly.b32 %o,%d2,16,31,%mask; add.rn.f32 %d2,%d2,%o; shfl.sync.bfly.b32 %o,%d2,8,31,%mask; add.rn.f32 %d2,%d2,%o; shfl.sync.bfly.b32 %o,%d2,4,31,%mask; add.rn.f32 %d2,%d2,%o; shfl.sync.bfly.b32 %o,%d2,2,31,%mask; add.rn.f32 %d2,%d2,%o; shfl.sync.bfly.b32 %o,%d2,1,31,%mask; add.rn.f32 %d2,%d2,%o;
    @!%pq3 bra L_ARV_1S4;
    shfl.sync.bfly.b32 %o,%d3,16,31,%mask; add.rn.f32 %d3,%d3,%o; shfl.sync.bfly.b32 %o,%d3,8,31,%mask; add.rn.f32 %d3,%d3,%o; shfl.sync.bfly.b32 %o,%d3,4,31,%mask; add.rn.f32 %d3,%d3,%o; shfl.sync.bfly.b32 %o,%d3,2,31,%mask; add.rn.f32 %d3,%d3,%o; shfl.sync.bfly.b32 %o,%d3,1,31,%mask; add.rn.f32 %d3,%d3,%o;
L_ARV_1S4: setp.eq.u32 %p, %lane, 0; @!%p bra L_ARV_1N4;
    shl.b32 %idx, %warp, 2; add.u32 %rb, %idx, 1280; mov.u64 %sptr, s_red; cvt.u64.u32 %soff, %rb; add.u64 %sptr, %sptr, %soff;
    st.shared.f32 [%sptr +   0], %ss; st.shared.f32 [%sptr +  64], %d0; st.shared.f32 [%sptr + 128], %d1; st.shared.f32 [%sptr + 192], %d2; st.shared.f32 [%sptr + 256], %d3;
L_ARV_1N4:
    @!%pk5 bra L_ARV_RED;
    ld.shared.u64 %ps, [s_ptrs + 40];
    mov.f32 %sa20,0.0; mov.f32 %sa21,0.0; mov.f32 %sa22,0.0; mov.f32 %sa23,0.0;
    mov.f32 %sb20,0.0; mov.f32 %sb21,0.0; mov.f32 %sb22,0.0; mov.f32 %sb23,0.0;
    add.u64 %addr, %ps, %soff0; @%pi0 ld.global.nc.v4.f32 {%sa20,%sa21,%sa22,%sa23}, [%addr];
    add.u64 %addr, %ps, %soff1; @%pi1 ld.global.nc.v4.f32 {%sb20,%sb21,%sb22,%sb23}, [%addr];
    mul.rn.f32 %ss,%sa20,%sa20; fma.rn.f32 %ss,%sa21,%sa21,%ss; fma.rn.f32 %ss,%sa22,%sa22,%ss; fma.rn.f32 %ss,%sa23,%sa23,%ss;
    fma.rn.f32 %ss,%sb20,%sb20,%ss; fma.rn.f32 %ss,%sb21,%sb21,%ss; fma.rn.f32 %ss,%sb22,%sb22,%ss; fma.rn.f32 %ss,%sb23,%sb23,%ss;
    mul.rn.f32 %d0,%qa0,%sa20; fma.rn.f32 %d0,%qa1,%sa21,%d0; fma.rn.f32 %d0,%qa2,%sa22,%d0; fma.rn.f32 %d0,%qa3,%sa23,%d0;
    fma.rn.f32 %d0,%qb0,%sb20,%d0; fma.rn.f32 %d0,%qb1,%sb21,%d0; fma.rn.f32 %d0,%qb2,%sb22,%d0; fma.rn.f32 %d0,%qb3,%sb23,%d0;
    mov.f32 %d1,0.0; mov.f32 %d2,0.0; mov.f32 %d3,0.0;
    @!%pq1 bra L_ARV_1R5;
    mul.rn.f32 %d1,%qa4,%sa20; fma.rn.f32 %d1,%qa5,%sa21,%d1; fma.rn.f32 %d1,%qa6,%sa22,%d1; fma.rn.f32 %d1,%qa7,%sa23,%d1;
    fma.rn.f32 %d1,%qb4,%sb20,%d1; fma.rn.f32 %d1,%qb5,%sb21,%d1; fma.rn.f32 %d1,%qb6,%sb22,%d1; fma.rn.f32 %d1,%qb7,%sb23,%d1;
    @!%pq2 bra L_ARV_1R5;
    mul.rn.f32 %d2,%qa8,%sa20; fma.rn.f32 %d2,%qa9,%sa21,%d2; fma.rn.f32 %d2,%qa10,%sa22,%d2; fma.rn.f32 %d2,%qa11,%sa23,%d2;
    fma.rn.f32 %d2,%qb8,%sb20,%d2; fma.rn.f32 %d2,%qb9,%sb21,%d2; fma.rn.f32 %d2,%qb10,%sb22,%d2; fma.rn.f32 %d2,%qb11,%sb23,%d2;
    @!%pq3 bra L_ARV_1R5;
    mul.rn.f32 %d3,%qa12,%sa20; fma.rn.f32 %d3,%qa13,%sa21,%d3; fma.rn.f32 %d3,%qa14,%sa22,%d3; fma.rn.f32 %d3,%qa15,%sa23,%d3;
    fma.rn.f32 %d3,%qb12,%sb20,%d3; fma.rn.f32 %d3,%qb13,%sb21,%d3; fma.rn.f32 %d3,%qb14,%sb22,%d3; fma.rn.f32 %d3,%qb15,%sb23,%d3;
L_ARV_1R5:
    shfl.sync.bfly.b32 %o,%ss,16,31,%mask; add.rn.f32 %ss,%ss,%o; shfl.sync.bfly.b32 %o,%ss,8,31,%mask; add.rn.f32 %ss,%ss,%o; shfl.sync.bfly.b32 %o,%ss,4,31,%mask; add.rn.f32 %ss,%ss,%o; shfl.sync.bfly.b32 %o,%ss,2,31,%mask; add.rn.f32 %ss,%ss,%o; shfl.sync.bfly.b32 %o,%ss,1,31,%mask; add.rn.f32 %ss,%ss,%o;
    shfl.sync.bfly.b32 %o,%d0,16,31,%mask; add.rn.f32 %d0,%d0,%o; shfl.sync.bfly.b32 %o,%d0,8,31,%mask; add.rn.f32 %d0,%d0,%o; shfl.sync.bfly.b32 %o,%d0,4,31,%mask; add.rn.f32 %d0,%d0,%o; shfl.sync.bfly.b32 %o,%d0,2,31,%mask; add.rn.f32 %d0,%d0,%o; shfl.sync.bfly.b32 %o,%d0,1,31,%mask; add.rn.f32 %d0,%d0,%o;
    @!%pq1 bra L_ARV_1S5;
    shfl.sync.bfly.b32 %o,%d1,16,31,%mask; add.rn.f32 %d1,%d1,%o; shfl.sync.bfly.b32 %o,%d1,8,31,%mask; add.rn.f32 %d1,%d1,%o; shfl.sync.bfly.b32 %o,%d1,4,31,%mask; add.rn.f32 %d1,%d1,%o; shfl.sync.bfly.b32 %o,%d1,2,31,%mask; add.rn.f32 %d1,%d1,%o; shfl.sync.bfly.b32 %o,%d1,1,31,%mask; add.rn.f32 %d1,%d1,%o;
    @!%pq2 bra L_ARV_1S5;
    shfl.sync.bfly.b32 %o,%d2,16,31,%mask; add.rn.f32 %d2,%d2,%o; shfl.sync.bfly.b32 %o,%d2,8,31,%mask; add.rn.f32 %d2,%d2,%o; shfl.sync.bfly.b32 %o,%d2,4,31,%mask; add.rn.f32 %d2,%d2,%o; shfl.sync.bfly.b32 %o,%d2,2,31,%mask; add.rn.f32 %d2,%d2,%o; shfl.sync.bfly.b32 %o,%d2,1,31,%mask; add.rn.f32 %d2,%d2,%o;
    @!%pq3 bra L_ARV_1S5;
    shfl.sync.bfly.b32 %o,%d3,16,31,%mask; add.rn.f32 %d3,%d3,%o; shfl.sync.bfly.b32 %o,%d3,8,31,%mask; add.rn.f32 %d3,%d3,%o; shfl.sync.bfly.b32 %o,%d3,4,31,%mask; add.rn.f32 %d3,%d3,%o; shfl.sync.bfly.b32 %o,%d3,2,31,%mask; add.rn.f32 %d3,%d3,%o; shfl.sync.bfly.b32 %o,%d3,1,31,%mask; add.rn.f32 %d3,%d3,%o;
L_ARV_1S5: setp.eq.u32 %p, %lane, 0; @!%p bra L_ARV_1N5;
    shl.b32 %idx, %warp, 2; add.u32 %rb, %idx, 1600; mov.u64 %sptr, s_red; cvt.u64.u32 %soff, %rb; add.u64 %sptr, %sptr, %soff;
    st.shared.f32 [%sptr +   0], %ss; st.shared.f32 [%sptr +  64], %d0; st.shared.f32 [%sptr + 128], %d1; st.shared.f32 [%sptr + 192], %d2; st.shared.f32 [%sptr + 256], %d3;
L_ARV_1N5:
    bra L_ARV_RED;

    // ===== GENERAL 2-PASS FALLBACK (H > 4096) =====
L_ARV_2P: mov.u32 %k, 0;
L_ARV_KLP: setp.ge.u32 %p, %k, %K; @%p bra L_ARV_RED;
    mov.u64 %sptr, s_ptrs; cvt.u64.u32 %soff, %k; shl.b64 %soff, %soff, 3; add.u64 %sptr, %sptr, %soff; ld.shared.u64 %ps, [%sptr];
    mov.f32 %ss, 0.0; mov.f32 %d0, 0.0; mov.f32 %d1, 0.0; mov.f32 %d2, 0.0; mov.f32 %d3, 0.0; mov.u32 %i, %tx;
L_ARV_DOT: setp.ge.u32 %p, %i, %Hv; @%p bra L_ARV_WRED;
    mul.wide.u32 %soff, %i, 16; add.u64 %addr, %ps, %soff; ld.global.nc.v4.f32 {%v0, %v1, %v2, %v3}, [%addr];
    fma.rn.f32 %ss, %v0, %v0, %ss; fma.rn.f32 %ss, %v1, %v1, %ss; fma.rn.f32 %ss, %v2, %v2, %ss; fma.rn.f32 %ss, %v3, %v3, %ss;
    add.u64 %addr, %pq, %soff; ld.global.nc.v4.f32 {%q0, %q1, %q2, %q3}, [%addr];
    fma.rn.f32 %d0, %q0, %v0, %d0; fma.rn.f32 %d0, %q1, %v1, %d0; fma.rn.f32 %d0, %q2, %v2, %d0; fma.rn.f32 %d0, %q3, %v3, %d0;
    @!%pq1 bra L_ARV_DNXT; add.u64 %addr, %addr, %h_bytes; ld.global.nc.v4.f32 {%q0, %q1, %q2, %q3}, [%addr];
    fma.rn.f32 %d1, %q0, %v0, %d1; fma.rn.f32 %d1, %q1, %v1, %d1; fma.rn.f32 %d1, %q2, %v2, %d1; fma.rn.f32 %d1, %q3, %v3, %d1;
    @!%pq2 bra L_ARV_DNXT; add.u64 %addr, %addr, %h_bytes; ld.global.nc.v4.f32 {%q0, %q1, %q2, %q3}, [%addr];
    fma.rn.f32 %d2, %q0, %v0, %d2; fma.rn.f32 %d2, %q1, %v1, %d2; fma.rn.f32 %d2, %q2, %v2, %d2; fma.rn.f32 %d2, %q3, %v3, %d2;
    @!%pq3 bra L_ARV_DNXT; add.u64 %addr, %addr, %h_bytes; ld.global.nc.v4.f32 {%q0, %q1, %q2, %q3}, [%addr];
    fma.rn.f32 %d3, %q0, %v0, %d3; fma.rn.f32 %d3, %q1, %v1, %d3; fma.rn.f32 %d3, %q2, %v2, %d3; fma.rn.f32 %d3, %q3, %v3, %d3;
L_ARV_DNXT: add.u32 %i, %i, 512; bra L_ARV_DOT;
L_ARV_WRED:
    shfl.sync.bfly.b32 %o,%ss,16,31,%mask; add.rn.f32 %ss,%ss,%o; shfl.sync.bfly.b32 %o,%ss,8,31,%mask; add.rn.f32 %ss,%ss,%o; shfl.sync.bfly.b32 %o,%ss,4,31,%mask; add.rn.f32 %ss,%ss,%o; shfl.sync.bfly.b32 %o,%ss,2,31,%mask; add.rn.f32 %ss,%ss,%o; shfl.sync.bfly.b32 %o,%ss,1,31,%mask; add.rn.f32 %ss,%ss,%o;
    shfl.sync.bfly.b32 %o,%d0,16,31,%mask; add.rn.f32 %d0,%d0,%o; shfl.sync.bfly.b32 %o,%d0,8,31,%mask; add.rn.f32 %d0,%d0,%o; shfl.sync.bfly.b32 %o,%d0,4,31,%mask; add.rn.f32 %d0,%d0,%o; shfl.sync.bfly.b32 %o,%d0,2,31,%mask; add.rn.f32 %d0,%d0,%o; shfl.sync.bfly.b32 %o,%d0,1,31,%mask; add.rn.f32 %d0,%d0,%o;
    @!%pq1 bra L_ARV_WST;
    shfl.sync.bfly.b32 %o,%d1,16,31,%mask; add.rn.f32 %d1,%d1,%o; shfl.sync.bfly.b32 %o,%d1,8,31,%mask; add.rn.f32 %d1,%d1,%o; shfl.sync.bfly.b32 %o,%d1,4,31,%mask; add.rn.f32 %d1,%d1,%o; shfl.sync.bfly.b32 %o,%d1,2,31,%mask; add.rn.f32 %d1,%d1,%o; shfl.sync.bfly.b32 %o,%d1,1,31,%mask; add.rn.f32 %d1,%d1,%o;
    @!%pq2 bra L_ARV_WST;
    shfl.sync.bfly.b32 %o,%d2,16,31,%mask; add.rn.f32 %d2,%d2,%o; shfl.sync.bfly.b32 %o,%d2,8,31,%mask; add.rn.f32 %d2,%d2,%o; shfl.sync.bfly.b32 %o,%d2,4,31,%mask; add.rn.f32 %d2,%d2,%o; shfl.sync.bfly.b32 %o,%d2,2,31,%mask; add.rn.f32 %d2,%d2,%o; shfl.sync.bfly.b32 %o,%d2,1,31,%mask; add.rn.f32 %d2,%d2,%o;
    @!%pq3 bra L_ARV_WST;
    shfl.sync.bfly.b32 %o,%d3,16,31,%mask; add.rn.f32 %d3,%d3,%o; shfl.sync.bfly.b32 %o,%d3,8,31,%mask; add.rn.f32 %d3,%d3,%o; shfl.sync.bfly.b32 %o,%d3,4,31,%mask; add.rn.f32 %d3,%d3,%o; shfl.sync.bfly.b32 %o,%d3,2,31,%mask; add.rn.f32 %d3,%d3,%o; shfl.sync.bfly.b32 %o,%d3,1,31,%mask; add.rn.f32 %d3,%d3,%o;
L_ARV_WST: setp.eq.u32 %p, %lane, 0; @!%p bra L_ARV_KNXT;
    mul.lo.u32 %rb, %k, 320; shl.b32 %idx, %warp, 2; add.u32 %rb, %rb, %idx; mov.u64 %sptr, s_red; cvt.u64.u32 %soff, %rb; add.u64 %sptr, %sptr, %soff;
    st.shared.f32 [%sptr +   0], %ss; st.shared.f32 [%sptr +  64], %d0; st.shared.f32 [%sptr + 128], %d1; st.shared.f32 [%sptr + 192], %d2; st.shared.f32 [%sptr + 256], %d3;
L_ARV_KNXT: add.u32 %k, %k, 1; bra L_ARV_KLP;

    // ===== SHARED REDUCTION + SOFTMAX WEIGHTS (16 warps) =====
L_ARV_RED: bar.sync 0;
    setp.eq.u32 %p, %tx, 0; @!%p bra L_ARV_COMB;
    cvt.rn.f32.u32 %hf, %H; rsqrt.approx.f32 %inv_sqrt_h, %hf; mov.u32 %k, 0;
L_ARV_RK: setp.ge.u32 %p, %k, %K; @%p bra L_ARV_SM;
    mul.lo.u32 %rb, %k, 320; mov.u64 %sptr, s_red; cvt.u64.u32 %soff, %rb; add.u64 %sptr, %sptr, %soff;
    ld.shared.v4.f32 {%v0,%v1,%v2,%v3},[%sptr+0]; ld.shared.v4.f32 {%q0,%q1,%q2,%q3},[%sptr+16];
    add.rn.f32 %ss,%v0,%v1; add.rn.f32 %ss,%ss,%v2; add.rn.f32 %ss,%ss,%v3; add.rn.f32 %ss,%ss,%q0; add.rn.f32 %ss,%ss,%q1; add.rn.f32 %ss,%ss,%q2; add.rn.f32 %ss,%ss,%q3;
    ld.shared.v4.f32 {%v0,%v1,%v2,%v3},[%sptr+32]; ld.shared.v4.f32 {%q0,%q1,%q2,%q3},[%sptr+48];
    add.rn.f32 %ss,%ss,%v0; add.rn.f32 %ss,%ss,%v1; add.rn.f32 %ss,%ss,%v2; add.rn.f32 %ss,%ss,%v3; add.rn.f32 %ss,%ss,%q0; add.rn.f32 %ss,%ss,%q1; add.rn.f32 %ss,%ss,%q2; add.rn.f32 %ss,%ss,%q3;
    div.rn.f32 %ss, %ss, %hf; add.rn.f32 %ss, %ss, %eps; rsqrt.approx.f32 %inv, %ss;
    mov.u64 %addr, s_inv; cvt.u64.u32 %soff, %k; shl.b64 %soff, %soff, 2; add.u64 %addr, %addr, %soff; st.shared.f32 [%addr], %inv;
    mul.rn.f32 %inv, %inv, %inv_sqrt_h; mov.u32 %qi, 0;
L_ARV_RQ: setp.ge.u32 %p, %qi, %nq; @%p bra L_ARV_RKN;
    add.u32 %idx, %qi, 1; shl.b32 %idx, %idx, 6; cvt.u64.u32 %soff, %idx; add.u64 %addr, %sptr, %soff;
    ld.shared.v4.f32 {%v0,%v1,%v2,%v3},[%addr+0]; ld.shared.v4.f32 {%q0,%q1,%q2,%q3},[%addr+16];
    add.rn.f32 %d0,%v0,%v1; add.rn.f32 %d0,%d0,%v2; add.rn.f32 %d0,%d0,%v3; add.rn.f32 %d0,%d0,%q0; add.rn.f32 %d0,%d0,%q1; add.rn.f32 %d0,%d0,%q2; add.rn.f32 %d0,%d0,%q3;
    ld.shared.v4.f32 {%v0,%v1,%v2,%v3},[%addr+32]; ld.shared.v4.f32 {%q0,%q1,%q2,%q3},[%addr+48];
    add.rn.f32 %d0,%d0,%v0; add.rn.f32 %d0,%d0,%v1; add.rn.f32 %d0,%d0,%v2; add.rn.f32 %d0,%d0,%v3; add.rn.f32 %d0,%d0,%q0; add.rn.f32 %d0,%d0,%q1; add.rn.f32 %d0,%d0,%q2; add.rn.f32 %d0,%d0,%q3;
    mul.rn.f32 %d0, %d0, %inv;
    mul.lo.u32 %idx, %qi, 6; add.u32 %idx, %idx, %k; mov.u64 %addr, s_sc; cvt.u64.u32 %soff, %idx; shl.b64 %soff, %soff, 2; add.u64 %addr, %addr, %soff; st.shared.f32 [%addr], %d0;
    add.u32 %qi, %qi, 1; bra L_ARV_RQ;
L_ARV_RKN: add.u32 %k, %k, 1; bra L_ARV_RK;
L_ARV_SM: mov.u32 %qi, 0;
L_ARV_SMQ: setp.ge.u32 %p, %qi, %nq; @%p bra L_ARV_COMB;
    mul.lo.u32 %idx, %qi, 6; mov.u64 %sptr, s_sc; cvt.u64.u32 %soff, %idx; shl.b64 %soff, %soff, 2; add.u64 %sptr, %sptr, %soff;
    ld.shared.f32 %mx, [%sptr]; mov.u32 %k, 1;
L_ARV_SMM: setp.ge.u32 %p, %k, %K; @%p bra L_ARV_SME;
    cvt.u64.u32 %soff, %k; shl.b64 %soff, %soff, 2; add.u64 %addr, %sptr, %soff; ld.shared.f32 %v0, [%addr]; max.f32 %mx, %mx, %v0; add.u32 %k, %k, 1; bra L_ARV_SMM;
L_ARV_SME: mov.f32 %sm, 0.0; mov.u32 %k, 0;
L_ARV_SMEL: setp.ge.u32 %p, %k, %K; @%p bra L_ARV_SMN;
    cvt.u64.u32 %soff, %k; shl.b64 %soff, %soff, 2; add.u64 %addr, %sptr, %soff; ld.shared.f32 %v0, [%addr];
    sub.rn.f32 %v0, %v0, %mx; mul.rn.f32 %v0, %v0, 0f3FB8AA3B; ex2.approx.f32 %e, %v0; st.shared.f32 [%addr], %e; add.rn.f32 %sm, %sm, %e; add.u32 %k, %k, 1; bra L_ARV_SMEL;
L_ARV_SMN: mov.u32 %k, 0;
L_ARV_SMNL: setp.ge.u32 %p, %k, %K; @%p bra L_ARV_SMQN;
    cvt.u64.u32 %soff, %k; shl.b64 %soff, %soff, 2; add.u64 %addr, %sptr, %soff; ld.shared.f32 %e, [%addr]; div.rn.f32 %e, %e, %sm;
    mov.u64 %tmp64, s_inv; add.u64 %tmp64, %tmp64, %soff; ld.shared.f32 %inv, [%tmp64]; mul.rn.f32 %e, %e, %inv; st.shared.f32 [%addr], %e; add.u32 %k, %k, 1; bra L_ARV_SMNL;
L_ARV_SMQN: add.u32 %qi, %qi, 1; bra L_ARV_SMQ;

L_ARV_COMB: bar.sync 0;
    @!%p1p bra L_ARV_2POUT;
    // ===== 1-PASS REGISTER-RESIDENT COMBINE (0 extra HBM reads!) =====
    mov.u32 %qi, 0; add.u64 %tmp64, %pout, %row_off;
L_ARV_1PO: setp.ge.u32 %p, %qi, %nq; @%p bra L_ARV_EXIT;
    mul.lo.u32 %idx, %qi, 6; mov.u64 %sptr, s_sc; cvt.u64.u32 %soff, %idx; shl.b64 %soff, %soff, 2; add.u64 %sptr, %sptr, %soff;
    ld.shared.f32 %w0, [%sptr + 0];
    mul.rn.f32 %a0,%w0,%sa0; mul.rn.f32 %a1,%w0,%sa1; mul.rn.f32 %a2,%w0,%sa2; mul.rn.f32 %a3,%w0,%sa3;
    mul.rn.f32 %b0,%w0,%sb0; mul.rn.f32 %b1,%w0,%sb1; mul.rn.f32 %b2,%w0,%sb2; mul.rn.f32 %b3,%w0,%sb3;
    @!%pk1 bra L_ARV_1PST;
    ld.shared.f32 %w0, [%sptr + 4];
    fma.rn.f32 %a0,%w0,%sa4,%a0; fma.rn.f32 %a1,%w0,%sa5,%a1; fma.rn.f32 %a2,%w0,%sa6,%a2; fma.rn.f32 %a3,%w0,%sa7,%a3;
    fma.rn.f32 %b0,%w0,%sb4,%b0; fma.rn.f32 %b1,%w0,%sb5,%b1; fma.rn.f32 %b2,%w0,%sb6,%b2; fma.rn.f32 %b3,%w0,%sb7,%b3;
    @!%pk2 bra L_ARV_1PST;
    ld.shared.f32 %w0, [%sptr + 8];
    fma.rn.f32 %a0,%w0,%sa8,%a0; fma.rn.f32 %a1,%w0,%sa9,%a1; fma.rn.f32 %a2,%w0,%sa10,%a2; fma.rn.f32 %a3,%w0,%sa11,%a3;
    fma.rn.f32 %b0,%w0,%sb8,%b0; fma.rn.f32 %b1,%w0,%sb9,%b1; fma.rn.f32 %b2,%w0,%sb10,%b2; fma.rn.f32 %b3,%w0,%sb11,%b3;
    @!%pk3 bra L_ARV_1PST;
    ld.shared.f32 %w0, [%sptr + 12];
    fma.rn.f32 %a0,%w0,%sa12,%a0; fma.rn.f32 %a1,%w0,%sa13,%a1; fma.rn.f32 %a2,%w0,%sa14,%a2; fma.rn.f32 %a3,%w0,%sa15,%a3;
    fma.rn.f32 %b0,%w0,%sb12,%b0; fma.rn.f32 %b1,%w0,%sb13,%b1; fma.rn.f32 %b2,%w0,%sb14,%b2; fma.rn.f32 %b3,%w0,%sb15,%b3;
    @!%pk4 bra L_ARV_1PST;
    ld.shared.f32 %w0, [%sptr + 16];
    fma.rn.f32 %a0,%w0,%sa16,%a0; fma.rn.f32 %a1,%w0,%sa17,%a1; fma.rn.f32 %a2,%w0,%sa18,%a2; fma.rn.f32 %a3,%w0,%sa19,%a3;
    fma.rn.f32 %b0,%w0,%sb16,%b0; fma.rn.f32 %b1,%w0,%sb17,%b1; fma.rn.f32 %b2,%w0,%sb18,%b2; fma.rn.f32 %b3,%w0,%sb19,%b3;
    @!%pk5 bra L_ARV_1PST;
    ld.shared.f32 %w0, [%sptr + 20];
    fma.rn.f32 %a0,%w0,%sa20,%a0; fma.rn.f32 %a1,%w0,%sa21,%a1; fma.rn.f32 %a2,%w0,%sa22,%a2; fma.rn.f32 %a3,%w0,%sa23,%a3;
    fma.rn.f32 %b0,%w0,%sb20,%b0; fma.rn.f32 %b1,%w0,%sb21,%b1; fma.rn.f32 %b2,%w0,%sb22,%b2; fma.rn.f32 %b3,%w0,%sb23,%b3;
L_ARV_1PST:
    add.u64 %addr, %tmp64, %soff0; @%pi0 st.global.v4.f32 [%addr], {%a0,%a1,%a2,%a3};
    add.u64 %addr, %tmp64, %soff1; @%pi1 st.global.v4.f32 [%addr], {%b0,%b1,%b2,%b3};
    add.u64 %tmp64, %tmp64, %m_bytes; add.u32 %qi, %qi, 1; bra L_ARV_1PO;

L_ARV_2POUT: mov.u32 %i, %tx;
L_ARV_OUT: setp.ge.u32 %p, %i, %Hv; @%p bra L_ARV_EXIT;
    mul.wide.u32 %soff, %i, 16;
    mov.f32 %a0,0.0; mov.f32 %a1,0.0; mov.f32 %a2,0.0; mov.f32 %a3,0.0; mov.f32 %b0,0.0; mov.f32 %b1,0.0; mov.f32 %b2,0.0; mov.f32 %b3,0.0;
    mov.f32 %c0,0.0; mov.f32 %c1,0.0; mov.f32 %c2,0.0; mov.f32 %c3,0.0; mov.f32 %e0,0.0; mov.f32 %e1,0.0; mov.f32 %e2,0.0; mov.f32 %e3,0.0;
    mov.u32 %k, 0;
L_ARV_OK: setp.ge.u32 %p, %k, %K; @%p bra L_ARV_OST;
    mov.u64 %sptr, s_ptrs; cvt.u64.u32 %tmp64, %k; shl.b64 %tmp64, %tmp64, 3; add.u64 %sptr, %sptr, %tmp64; ld.shared.u64 %ps, [%sptr];
    add.u64 %addr, %ps, %soff; ld.global.nc.v4.f32 {%v0, %v1, %v2, %v3}, [%addr];
    mov.u64 %sptr, s_sc; cvt.u64.u32 %tmp64, %k; shl.b64 %tmp64, %tmp64, 2; add.u64 %sptr, %sptr, %tmp64;
    ld.shared.f32 %w0, [%sptr +  0]; fma.rn.f32 %a0, %w0, %v0, %a0; fma.rn.f32 %a1, %w0, %v1, %a1; fma.rn.f32 %a2, %w0, %v2, %a2; fma.rn.f32 %a3, %w0, %v3, %a3;
    @%pq1 ld.shared.f32 %w1, [%sptr + 24]; @%pq1 fma.rn.f32 %b0, %w1, %v0, %b0; @%pq1 fma.rn.f32 %b1, %w1, %v1, %b1; @%pq1 fma.rn.f32 %b2, %w1, %v2, %b2; @%pq1 fma.rn.f32 %b3, %w1, %v3, %b3;
    @%pq2 ld.shared.f32 %w2, [%sptr + 48]; @%pq2 fma.rn.f32 %c0, %w2, %v0, %c0; @%pq2 fma.rn.f32 %c1, %w2, %v1, %c1; @%pq2 fma.rn.f32 %c2, %w2, %v2, %c2; @%pq2 fma.rn.f32 %c3, %w2, %v3, %c3;
    @%pq3 ld.shared.f32 %w3, [%sptr + 72]; @%pq3 fma.rn.f32 %e0, %w3, %v0, %e0; @%pq3 fma.rn.f32 %e1, %w3, %v1, %e1; @%pq3 fma.rn.f32 %e2, %w3, %v2, %e2; @%pq3 fma.rn.f32 %e3, %w3, %v3, %e3;
    add.u32 %k, %k, 1; bra L_ARV_OK;
L_ARV_OST: add.u64 %addr, %pout, %row_off; add.u64 %addr, %addr, %soff; st.global.v4.f32 [%addr], {%a0, %a1, %a2, %a3};
    @!%pq1 bra L_ARV_ONXT; add.u64 %addr, %addr, %m_bytes; st.global.v4.f32 [%addr], {%b0, %b1, %b2, %b3};
    @!%pq2 bra L_ARV_ONXT; add.u64 %addr, %addr, %m_bytes; st.global.v4.f32 [%addr], {%c0, %c1, %c2, %c3};
    @!%pq3 bra L_ARV_ONXT; add.u64 %addr, %addr, %m_bytes; st.global.v4.f32 [%addr], {%e0, %e1, %e2, %e3};
L_ARV_ONXT: add.u32 %i, %i, 512; bra L_ARV_OUT;
L_ARV_EXIT: ret;
}
"#;
