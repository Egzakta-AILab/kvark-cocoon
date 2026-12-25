// =============================================================================
// Kvark Cocoon -- DFlash2 Speculative Verify & Zero-Replay Rollback PTX Kernels
// Split from ptx_dflash2.rs (Rule R6 < 2,000 lines per source file).
// Contains 0-ULP bit-identical fused K+1-step verify kernels (GDN, Conv1D+SiLU,
// QSA Q/K prep) and zero-replay step-ring rollback (`dflash2_restore_step_state_u32`).
// Pure ASCII PTX 8.0 (sm_80+).
// =============================================================================

pub const PTX_DFLASH2_VERIFY_SRC: &str = r#"
.version 8.0
.target sm_80
.address_size 64

// -----------------------------------------------------------------------------
// 10. dflash2_restore_step_state_u32
// Zero-replay speculative rollback for ANY batch B=1..8 with heterogeneous nm[bi]:
// For each stream bi in 0..b:
//   let nm = p_nm[bi];
//   if nm < k: dst_live[sids[bi] * elems + idx] = src_ring[(nm * max_b + bi) * elems + idx]
// Uses 32-bit element copy (works identically for F32, BF16 pairs, U32 state).
// Grid: ((elems + 255) / 256, b, 1), Block: 256.
// -----------------------------------------------------------------------------
.visible .entry dflash2_restore_step_state_u32(
    .param .u64 p_src_ring,
    .param .u64 p_dst_live,
    .param .u64 p_sids,
    .param .u64 p_nm,
    .param .u32 p_max_b,
    .param .u32 p_k,
    .param .u32 p_elems
) {
    .reg .u64 %r_src, %r_dst, %r_sids, %r_nm, %off64, %addr, %srow64, %drow64;
    .reg .u32 %r_cta_x, %r_bi, %r_tid, %idx, %elems, %max_b, %k, %nm, %sid, %srow, %val;
    .reg .pred %p_oob, %p_skip;

    ld.param.u64 %r_src, [p_src_ring];
    ld.param.u64 %r_dst, [p_dst_live];
    ld.param.u64 %r_sids, [p_sids];
    ld.param.u64 %r_nm, [p_nm];
    ld.param.u32 %max_b, [p_max_b];
    ld.param.u32 %k, [p_k];
    ld.param.u32 %elems, [p_elems];

    mov.u32 %r_cta_x, %ctaid.x;
    mov.u32 %r_bi, %ctaid.y;
    mov.u32 %r_tid, %tid.x;
    mad.lo.u32 %idx, %r_cta_x, 256, %r_tid;
    setp.ge.u32 %p_oob, %idx, %elems;
    @%p_oob bra L_RS_END;

    mul.wide.u32 %off64, %r_bi, 4;
    add.u64 %addr, %r_nm, %off64;
    ld.global.u32 %nm, [%addr];
    setp.ge.u32 %p_skip, %nm, %k;
    @%p_skip bra L_RS_END;

    add.u64 %addr, %r_sids, %off64;
    ld.global.u32 %sid, [%addr];

    mad.lo.u32 %srow, %nm, %max_b, %r_bi;
    mul.wide.u32 %srow64, %srow, %elems;
    cvt.u64.u32 %off64, %idx;
    add.u64 %srow64, %srow64, %off64;
    shl.b64 %srow64, %srow64, 2;
    add.u64 %addr, %r_src, %srow64;
    ld.global.u32 %val, [%addr];

    mul.wide.u32 %drow64, %sid, %elems;
    add.u64 %drow64, %drow64, %off64;
    shl.b64 %drow64, %drow64, 2;
    add.u64 %addr, %r_dst, %drow64;
    st.global.u32 [%addr], %val;

L_RS_END:
    ret;
}

// -----------------------------------------------------------------------------
// 11. dflash2_gdn_verify_k_f32
// Fused K+1-step register-resident GDN speculative verify + step-ring snapshot.
// Loads the 32-float per-thread GDN state slice %fs0..%fs31 ONCE from HBM,
// executes s = 0..=k with instruction-for-instruction identical arithmetic to
// q38_gdn_step_batched_pdl_f32 (0-ULP bit-identical!), writes each s < k
// snapshot directly from registers to p_snap_ring[(s * max_b + bi)] (zero
// extra HBM reads!), and writes final s == k state ONCE back to p_states_base.
// Grid: (nv, 4, B), Block: (128, 1, 1).
// -----------------------------------------------------------------------------
.visible .entry dflash2_gdn_verify_k_f32(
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
    setp.lt.u32 %p5, %r31, %r30;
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
.visible .entry dflash2_conv1d_silu_verify_k_f32(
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
    setp.lt.u32 %p1, %r12, %r11;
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
.visible .entry dflash2_qsa_prep_verify_k_f32(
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
    .reg .pred %p<9>;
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
    setp.lt.u32 %p6, %r25, %r23;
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
.visible .entry dflash2_gdn_verify_k_bf16s(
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

    .reg .pred %p<9>;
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
    cvt.u64.u32 %rd26, %r33;
    mad.lo.u64 %rd27, %rd26, %rd23, %rd24;
    cvt.rn.bf16x2.f32 %pk0, %fb0,  %fa0;  @%p6 st.global.b32 [%rd27 +    0], %pk0; shl.b32 %pk1, %pk0, 16; mov.b32 %fa0,  %pk1; and.b32 %pk1, %pk0, 0xFFFF0000; mov.b32 %fb0,  %pk1;
    cvt.rn.bf16x2.f32 %pk0, %fb1,  %fa1;  @%p6 st.global.b32 [%rd27 +  256], %pk0; shl.b32 %pk1, %pk0, 16; mov.b32 %fa1,  %pk1; and.b32 %pk1, %pk0, 0xFFFF0000; mov.b32 %fb1,  %pk1;
    cvt.rn.bf16x2.f32 %pk0, %fb2,  %fa2;  @%p6 st.global.b32 [%rd27 +  512], %pk0; shl.b32 %pk1, %pk0, 16; mov.b32 %fa2,  %pk1; and.b32 %pk1, %pk0, 0xFFFF0000; mov.b32 %fb2,  %pk1;
    cvt.rn.bf16x2.f32 %pk0, %fb3,  %fa3;  @%p6 st.global.b32 [%rd27 +  768], %pk0; shl.b32 %pk1, %pk0, 16; mov.b32 %fa3,  %pk1; and.b32 %pk1, %pk0, 0xFFFF0000; mov.b32 %fb3,  %pk1;
    cvt.rn.bf16x2.f32 %pk0, %fb4,  %fa4;  @%p6 st.global.b32 [%rd27 + 1024], %pk0; shl.b32 %pk1, %pk0, 16; mov.b32 %fa4,  %pk1; and.b32 %pk1, %pk0, 0xFFFF0000; mov.b32 %fb4,  %pk1;
    cvt.rn.bf16x2.f32 %pk0, %fb5,  %fa5;  @%p6 st.global.b32 [%rd27 + 1280], %pk0; shl.b32 %pk1, %pk0, 16; mov.b32 %fa5,  %pk1; and.b32 %pk1, %pk0, 0xFFFF0000; mov.b32 %fb5,  %pk1;
    cvt.rn.bf16x2.f32 %pk0, %fb6,  %fa6;  @%p6 st.global.b32 [%rd27 + 1536], %pk0; shl.b32 %pk1, %pk0, 16; mov.b32 %fa6,  %pk1; and.b32 %pk1, %pk0, 0xFFFF0000; mov.b32 %fb6,  %pk1;
    cvt.rn.bf16x2.f32 %pk0, %fb7,  %fa7;  @%p6 st.global.b32 [%rd27 + 1792], %pk0; shl.b32 %pk1, %pk0, 16; mov.b32 %fa7,  %pk1; and.b32 %pk1, %pk0, 0xFFFF0000; mov.b32 %fb7,  %pk1;
    cvt.rn.bf16x2.f32 %pk0, %fb8,  %fa8;  @%p6 st.global.b32 [%rd27 + 2048], %pk0; shl.b32 %pk1, %pk0, 16; mov.b32 %fa8,  %pk1; and.b32 %pk1, %pk0, 0xFFFF0000; mov.b32 %fb8,  %pk1;
    cvt.rn.bf16x2.f32 %pk0, %fb9,  %fa9;  @%p6 st.global.b32 [%rd27 + 2304], %pk0; shl.b32 %pk1, %pk0, 16; mov.b32 %fa9,  %pk1; and.b32 %pk1, %pk0, 0xFFFF0000; mov.b32 %fb9,  %pk1;
    cvt.rn.bf16x2.f32 %pk0, %fb10, %fa10; @%p6 st.global.b32 [%rd27 + 2560], %pk0; shl.b32 %pk1, %pk0, 16; mov.b32 %fa10, %pk1; and.b32 %pk1, %pk0, 0xFFFF0000; mov.b32 %fb10, %pk1;
    cvt.rn.bf16x2.f32 %pk0, %fb11, %fa11; @%p6 st.global.b32 [%rd27 + 2816], %pk0; shl.b32 %pk1, %pk0, 16; mov.b32 %fa11, %pk1; and.b32 %pk1, %pk0, 0xFFFF0000; mov.b32 %fb11, %pk1;
    cvt.rn.bf16x2.f32 %pk0, %fb12, %fa12; @%p6 st.global.b32 [%rd27 + 3072], %pk0; shl.b32 %pk1, %pk0, 16; mov.b32 %fa12, %pk1; and.b32 %pk1, %pk0, 0xFFFF0000; mov.b32 %fb12, %pk1;
    cvt.rn.bf16x2.f32 %pk0, %fb13, %fa13; @%p6 st.global.b32 [%rd27 + 3328], %pk0; shl.b32 %pk1, %pk0, 16; mov.b32 %fa13, %pk1; and.b32 %pk1, %pk0, 0xFFFF0000; mov.b32 %fb13, %pk1;
    cvt.rn.bf16x2.f32 %pk0, %fb14, %fa14; @%p6 st.global.b32 [%rd27 + 3584], %pk0; shl.b32 %pk1, %pk0, 16; mov.b32 %fa14, %pk1; and.b32 %pk1, %pk0, 0xFFFF0000; mov.b32 %fb14, %pk1;
    cvt.rn.bf16x2.f32 %pk0, %fb15, %fa15; @%p6 st.global.b32 [%rd27 + 3840], %pk0; shl.b32 %pk1, %pk0, 16; mov.b32 %fa15, %pk1; and.b32 %pk1, %pk0, 0xFFFF0000; mov.b32 %fb15, %pk1;
    cvt.rn.bf16x2.f32 %pk0, %fb16, %fa16; @%p6 st.global.b32 [%rd27 + 4096], %pk0; shl.b32 %pk1, %pk0, 16; mov.b32 %fa16, %pk1; and.b32 %pk1, %pk0, 0xFFFF0000; mov.b32 %fb16, %pk1;
    cvt.rn.bf16x2.f32 %pk0, %fb17, %fa17; @%p6 st.global.b32 [%rd27 + 4352], %pk0; shl.b32 %pk1, %pk0, 16; mov.b32 %fa17, %pk1; and.b32 %pk1, %pk0, 0xFFFF0000; mov.b32 %fb17, %pk1;
    cvt.rn.bf16x2.f32 %pk0, %fb18, %fa18; @%p6 st.global.b32 [%rd27 + 4608], %pk0; shl.b32 %pk1, %pk0, 16; mov.b32 %fa18, %pk1; and.b32 %pk1, %pk0, 0xFFFF0000; mov.b32 %fb18, %pk1;
    cvt.rn.bf16x2.f32 %pk0, %fb19, %fa19; @%p6 st.global.b32 [%rd27 + 4864], %pk0; shl.b32 %pk1, %pk0, 16; mov.b32 %fa19, %pk1; and.b32 %pk1, %pk0, 0xFFFF0000; mov.b32 %fb19, %pk1;
    cvt.rn.bf16x2.f32 %pk0, %fb20, %fa20; @%p6 st.global.b32 [%rd27 + 5120], %pk0; shl.b32 %pk1, %pk0, 16; mov.b32 %fa20, %pk1; and.b32 %pk1, %pk0, 0xFFFF0000; mov.b32 %fb20, %pk1;
    cvt.rn.bf16x2.f32 %pk0, %fb21, %fa21; @%p6 st.global.b32 [%rd27 + 5376], %pk0; shl.b32 %pk1, %pk0, 16; mov.b32 %fa21, %pk1; and.b32 %pk1, %pk0, 0xFFFF0000; mov.b32 %fb21, %pk1;
    cvt.rn.bf16x2.f32 %pk0, %fb22, %fa22; @%p6 st.global.b32 [%rd27 + 5632], %pk0; shl.b32 %pk1, %pk0, 16; mov.b32 %fa22, %pk1; and.b32 %pk1, %pk0, 0xFFFF0000; mov.b32 %fb22, %pk1;
    cvt.rn.bf16x2.f32 %pk0, %fb23, %fa23; @%p6 st.global.b32 [%rd27 + 5888], %pk0; shl.b32 %pk1, %pk0, 16; mov.b32 %fa23, %pk1; and.b32 %pk1, %pk0, 0xFFFF0000; mov.b32 %fb23, %pk1;
    cvt.rn.bf16x2.f32 %pk0, %fb24, %fa24; @%p6 st.global.b32 [%rd27 + 6144], %pk0; shl.b32 %pk1, %pk0, 16; mov.b32 %fa24, %pk1; and.b32 %pk1, %pk0, 0xFFFF0000; mov.b32 %fb24, %pk1;
    cvt.rn.bf16x2.f32 %pk0, %fb25, %fa25; @%p6 st.global.b32 [%rd27 + 6400], %pk0; shl.b32 %pk1, %pk0, 16; mov.b32 %fa25, %pk1; and.b32 %pk1, %pk0, 0xFFFF0000; mov.b32 %fb25, %pk1;
    cvt.rn.bf16x2.f32 %pk0, %fb26, %fa26; @%p6 st.global.b32 [%rd27 + 6656], %pk0; shl.b32 %pk1, %pk0, 16; mov.b32 %fa26, %pk1; and.b32 %pk1, %pk0, 0xFFFF0000; mov.b32 %fb26, %pk1;
    cvt.rn.bf16x2.f32 %pk0, %fb27, %fa27; @%p6 st.global.b32 [%rd27 + 6912], %pk0; shl.b32 %pk1, %pk0, 16; mov.b32 %fa27, %pk1; and.b32 %pk1, %pk0, 0xFFFF0000; mov.b32 %fb27, %pk1;
    cvt.rn.bf16x2.f32 %pk0, %fb28, %fa28; @%p6 st.global.b32 [%rd27 + 7168], %pk0; shl.b32 %pk1, %pk0, 16; mov.b32 %fa28, %pk1; and.b32 %pk1, %pk0, 0xFFFF0000; mov.b32 %fb28, %pk1;
    cvt.rn.bf16x2.f32 %pk0, %fb29, %fa29; @%p6 st.global.b32 [%rd27 + 7424], %pk0; shl.b32 %pk1, %pk0, 16; mov.b32 %fa29, %pk1; and.b32 %pk1, %pk0, 0xFFFF0000; mov.b32 %fb29, %pk1;
    cvt.rn.bf16x2.f32 %pk0, %fb30, %fa30; @%p6 st.global.b32 [%rd27 + 7680], %pk0; shl.b32 %pk1, %pk0, 16; mov.b32 %fa30, %pk1; and.b32 %pk1, %pk0, 0xFFFF0000; mov.b32 %fb30, %pk1;
    cvt.rn.bf16x2.f32 %pk0, %fb31, %fa31; @%p6 st.global.b32 [%rd27 + 7936], %pk0; shl.b32 %pk1, %pk0, 16; mov.b32 %fa31, %pk1; and.b32 %pk1, %pk0, 0xFFFF0000; mov.b32 %fb31, %pk1;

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
