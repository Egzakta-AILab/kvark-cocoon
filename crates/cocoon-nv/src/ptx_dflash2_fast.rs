//! Single-global-pass SMEM + warp-shuffle DFlash2 top-K accelerator (PTX 8.0, sm_80+).
//!
//! 100% bit-identical to `dflash2_topk16_part64_f32` in `ptx_dflash2.rs`, kept in a separate
//! module so non-DFlash2 evidence PTX hashes remain unaffected (Rule 5).

pub const PTX_DFLASH2_FAST: &str = r#"
.version 8.0
.target sm_80
.address_size 64

// -----------------------------------------------------------------------------
// dflash2_topk16_part64_smem_f32
// Single-global-pass shared-memory exact deterministic top-K (K <= 16) over
// vocab V for R rows (16x less global traffic & 9x fewer barriers vs 16-pass).
// Canonical tie-break: (val DESC, idx ASC). Falls back to global scan if stride > 3904.
// Grid: (64, R, 1), Block: 128.
// -----------------------------------------------------------------------------
.visible .entry dflash2_topk16_part64_smem_f32(
    .param .u64 p_logits,
    .param .u64 p_part_vals,
    .param .u64 p_part_idxs,
    .param .u32 p_vocab,
    .param .u32 p_k
) {
    .shared .align 16 .f32 s_buf[3904];
    .shared .align 16 .f32 s_wv[4];
    .shared .align 16 .u32 s_wi[4];
    .shared .f32 s_v[128];
    .shared .u32 s_i[128];
    .shared .f32 s_pv;
    .shared .u32 s_pi;
    .reg .u64 %r_log, %r_pv, %r_pi, %row_base, %off, %addr;
    .reg .u32 %part, %row, %r_tid, %vocab, %kk, %stride, %start, %end, %count, %i, %j, %k, %s;
    .reg .u32 %lane, %warp, %other_i, %best_i, %prev_i, %out_idx;
    .reg .u32 %sv_base, %si_base, %sv_me, %si_me, %sv_oth, %si_oth, %soff, %sbuf_base, %swv_base, %swi_base;
    .reg .f32 %v, %best_v, %other_v, %prev_v;
    .reg .pred %p_done, %p_ok, %p_lt, %p_eq, %p_gt_i, %p_better, %p_r_lt, %p_r_done, %p_t0, %p_k_done, %p_l0, %p_smem;

    ld.param.u64 %r_log, [p_logits];
    ld.param.u64 %r_pv, [p_part_vals];
    ld.param.u64 %r_pi, [p_part_idxs];
    ld.param.u32 %vocab, [p_vocab];
    ld.param.u32 %kk, [p_k];

    mov.u32 %part, %ctaid.x;
    mov.u32 %row, %ctaid.y;
    mov.u32 %r_tid, %tid.x;
    and.b32 %lane, %r_tid, 31;
    shr.u32 %warp, %r_tid, 5;

    add.u32 %stride, %vocab, 63;
    shr.u32 %stride, %stride, 6;
    mul.lo.u32 %start, %part, %stride;
    add.u32 %end, %start, %stride;
    min.u32 %end, %end, %vocab;
    setp.lt.u32 %p_lt, %start, %end;
    sub.u32 %count, %end, %start;
    @!%p_lt mov.u32 %count, 0;

    mul.wide.u32 %row_base, %row, %vocab;
    shl.b64 %row_base, %row_base, 2;
    add.u64 %row_base, %r_log, %row_base;

    setp.le.u32 %p_smem, %count, 3904;
    @!%p_smem bra L_TP_SLOW;

    // Fast path: load partition ONCE from global memory into s_buf[0..count)
    mov.u32 %sbuf_base, s_buf;
    mov.u32 %swv_base, s_wv;
    mov.u32 %swi_base, s_wi;
    mov.u32 %j, %r_tid;
L_TPS_LD:
    setp.ge.u32 %p_done, %j, %count;
    @%p_done bra L_TPS_LD_DONE;
    add.u32 %i, %start, %j;
    mul.wide.u32 %off, %i, 4;
    add.u64 %addr, %row_base, %off;
    ld.global.nc.f32 %v, [%addr];
    shl.b32 %soff, %j, 2;
    add.u32 %sv_oth, %sbuf_base, %soff;
    st.shared.f32 [%sv_oth], %v;
    add.u32 %j, %j, 128;
    bra L_TPS_LD;

L_TPS_LD_DONE:
    bar.sync 0;

    mov.u32 %k, 0;
L_TPS_K:
    setp.ge.u32 %p_k_done, %k, %kk;
    @%p_k_done bra L_TP_END;

    mov.f32 %best_v, 0fFF800000;
    mov.u32 %best_i, 0xffffffff;

    mov.u32 %j, %r_tid;
L_TPS_SCAN:
    setp.ge.u32 %p_done, %j, %count;
    @%p_done bra L_TPS_WRED;
    shl.b32 %soff, %j, 2;
    add.u32 %sv_oth, %sbuf_base, %soff;
    ld.shared.f32 %v, [%sv_oth];

    // Ordered comparisons ignore quiet-NaN masked slots automatically
    setp.gt.f32 %p_better, %v, %best_v;
    setp.eq.f32 %p_eq, %v, %best_v;
    setp.lt.u32 %p_gt_i, %j, %best_i;
    and.pred %p_eq, %p_eq, %p_gt_i;
    or.pred %p_better, %p_better, %p_eq;
    @%p_better mov.f32 %best_v, %v;
    @%p_better mov.u32 %best_i, %j;

    add.u32 %j, %j, 128;
    bra L_TPS_SCAN;

L_TPS_WRED:
    shfl.sync.bfly.b32 %other_v, %best_v, 16, 31, 0xffffffff;
    shfl.sync.bfly.b32 %other_i, %best_i, 16, 31, 0xffffffff;
    setp.gt.f32 %p_better, %other_v, %best_v;
    setp.eq.f32 %p_eq, %other_v, %best_v;
    setp.lt.u32 %p_gt_i, %other_i, %best_i;
    and.pred %p_eq, %p_eq, %p_gt_i;
    or.pred %p_better, %p_better, %p_eq;
    @%p_better mov.f32 %best_v, %other_v;
    @%p_better mov.u32 %best_i, %other_i;

    shfl.sync.bfly.b32 %other_v, %best_v, 8, 31, 0xffffffff;
    shfl.sync.bfly.b32 %other_i, %best_i, 8, 31, 0xffffffff;
    setp.gt.f32 %p_better, %other_v, %best_v;
    setp.eq.f32 %p_eq, %other_v, %best_v;
    setp.lt.u32 %p_gt_i, %other_i, %best_i;
    and.pred %p_eq, %p_eq, %p_gt_i;
    or.pred %p_better, %p_better, %p_eq;
    @%p_better mov.f32 %best_v, %other_v;
    @%p_better mov.u32 %best_i, %other_i;

    shfl.sync.bfly.b32 %other_v, %best_v, 4, 31, 0xffffffff;
    shfl.sync.bfly.b32 %other_i, %best_i, 4, 31, 0xffffffff;
    setp.gt.f32 %p_better, %other_v, %best_v;
    setp.eq.f32 %p_eq, %other_v, %best_v;
    setp.lt.u32 %p_gt_i, %other_i, %best_i;
    and.pred %p_eq, %p_eq, %p_gt_i;
    or.pred %p_better, %p_better, %p_eq;
    @%p_better mov.f32 %best_v, %other_v;
    @%p_better mov.u32 %best_i, %other_i;

    shfl.sync.bfly.b32 %other_v, %best_v, 2, 31, 0xffffffff;
    shfl.sync.bfly.b32 %other_i, %best_i, 2, 31, 0xffffffff;
    setp.gt.f32 %p_better, %other_v, %best_v;
    setp.eq.f32 %p_eq, %other_v, %best_v;
    setp.lt.u32 %p_gt_i, %other_i, %best_i;
    and.pred %p_eq, %p_eq, %p_gt_i;
    or.pred %p_better, %p_better, %p_eq;
    @%p_better mov.f32 %best_v, %other_v;
    @%p_better mov.u32 %best_i, %other_i;

    shfl.sync.bfly.b32 %other_v, %best_v, 1, 31, 0xffffffff;
    shfl.sync.bfly.b32 %other_i, %best_i, 1, 31, 0xffffffff;
    setp.gt.f32 %p_better, %other_v, %best_v;
    setp.eq.f32 %p_eq, %other_v, %best_v;
    setp.lt.u32 %p_gt_i, %other_i, %best_i;
    and.pred %p_eq, %p_eq, %p_gt_i;
    or.pred %p_better, %p_better, %p_eq;
    @%p_better mov.f32 %best_v, %other_v;
    @%p_better mov.u32 %best_i, %other_i;

    setp.eq.u32 %p_l0, %lane, 0;
    shl.b32 %soff, %warp, 2;
    add.u32 %sv_me, %swv_base, %soff;
    add.u32 %si_me, %swi_base, %soff;
    @%p_l0 st.shared.f32 [%sv_me], %best_v;
    @%p_l0 st.shared.u32 [%si_me], %best_i;
    bar.sync 0;

    setp.eq.u32 %p_t0, %r_tid, 0;
    @!%p_t0 bra L_TPS_NEXTK;

    ld.shared.f32 %best_v, [s_wv + 0];
    ld.shared.u32 %best_i, [s_wi + 0];

    ld.shared.f32 %other_v, [s_wv + 4];
    ld.shared.u32 %other_i, [s_wi + 4];
    setp.gt.f32 %p_better, %other_v, %best_v;
    setp.eq.f32 %p_eq, %other_v, %best_v;
    setp.lt.u32 %p_gt_i, %other_i, %best_i;
    and.pred %p_eq, %p_eq, %p_gt_i;
    or.pred %p_better, %p_better, %p_eq;
    @%p_better mov.f32 %best_v, %other_v;
    @%p_better mov.u32 %best_i, %other_i;

    ld.shared.f32 %other_v, [s_wv + 8];
    ld.shared.u32 %other_i, [s_wi + 8];
    setp.gt.f32 %p_better, %other_v, %best_v;
    setp.eq.f32 %p_eq, %other_v, %best_v;
    setp.lt.u32 %p_gt_i, %other_i, %best_i;
    and.pred %p_eq, %p_eq, %p_gt_i;
    or.pred %p_better, %p_better, %p_eq;
    @%p_better mov.f32 %best_v, %other_v;
    @%p_better mov.u32 %best_i, %other_i;

    ld.shared.f32 %other_v, [s_wv + 12];
    ld.shared.u32 %other_i, [s_wi + 12];
    setp.gt.f32 %p_better, %other_v, %best_v;
    setp.eq.f32 %p_eq, %other_v, %best_v;
    setp.lt.u32 %p_gt_i, %other_i, %best_i;
    and.pred %p_eq, %p_eq, %p_gt_i;
    or.pred %p_better, %p_better, %p_eq;
    @%p_better mov.f32 %best_v, %other_v;
    @%p_better mov.u32 %best_i, %other_i;

    setp.lt.u32 %p_ok, %best_i, %count;
    @!%p_ok bra L_TPS_WRITE;
    shl.b32 %soff, %best_i, 2;
    add.u32 %sv_oth, %sbuf_base, %soff;
    st.shared.f32 [%sv_oth], 0f7FC00000;
    add.u32 %best_i, %start, %best_i;

L_TPS_WRITE:
    shl.b32 %out_idx, %row, 6;
    add.u32 %out_idx, %out_idx, %part;
    mul.lo.u32 %out_idx, %out_idx, %kk;
    add.u32 %out_idx, %out_idx, %k;
    mul.wide.u32 %off, %out_idx, 4;
    add.u64 %addr, %r_pv, %off;
    st.global.f32 [%addr], %best_v;
    add.u64 %addr, %r_pi, %off;
    st.global.u32 [%addr], %best_i;

L_TPS_NEXTK:
    bar.sync 0;
    add.u32 %k, %k, 1;
    bra L_TPS_K;

L_TP_SLOW:
    mov.u32 %sv_base, s_v;
    mov.u32 %si_base, s_i;
    shl.b32 %soff, %r_tid, 2;
    add.u32 %sv_me, %sv_base, %soff;
    add.u32 %si_me, %si_base, %soff;

    mov.f32 %prev_v, 0f7F800000;
    mov.u32 %prev_i, 0;

    mov.u32 %k, 0;
L_TP_K:
    setp.ge.u32 %p_k_done, %k, %kk;
    @%p_k_done bra L_TP_END;

    mov.f32 %best_v, 0fFF800000;
    mov.u32 %best_i, 0xffffffff;

    add.u32 %i, %start, %r_tid;
L_TP_SCAN:
    setp.ge.u32 %p_done, %i, %end;
    @%p_done bra L_TP_RED;

    mul.wide.u32 %off, %i, 4;
    add.u64 %addr, %row_base, %off;
    ld.global.f32 %v, [%addr];

    setp.lt.f32 %p_lt, %v, %prev_v;
    setp.eq.f32 %p_eq, %v, %prev_v;
    setp.gt.u32 %p_gt_i, %i, %prev_i;
    and.pred %p_eq, %p_eq, %p_gt_i;
    or.pred %p_ok, %p_lt, %p_eq;
    @!%p_ok bra L_TP_NEXT;

    setp.gt.f32 %p_better, %v, %best_v;
    setp.eq.f32 %p_eq, %v, %best_v;
    setp.lt.u32 %p_gt_i, %i, %best_i;
    and.pred %p_eq, %p_eq, %p_gt_i;
    or.pred %p_better, %p_better, %p_eq;
    @%p_better mov.f32 %best_v, %v;
    @%p_better mov.u32 %best_i, %i;

L_TP_NEXT:
    add.u32 %i, %i, 128;
    bra L_TP_SCAN;

L_TP_RED:
    st.shared.f32 [%sv_me], %best_v;
    st.shared.u32 [%si_me], %best_i;
    bar.sync 0;

    mov.u32 %s, 64;
L_TP_TREE:
    setp.eq.u32 %p_r_done, %s, 0;
    @%p_r_done bra L_TP_COMMIT;
    setp.lt.u32 %p_r_lt, %r_tid, %s;
    @!%p_r_lt bra L_TP_SYNC;
    add.u32 %i, %r_tid, %s;
    shl.b32 %soff, %i, 2;
    add.u32 %sv_oth, %sv_base, %soff;
    add.u32 %si_oth, %si_base, %soff;
    ld.shared.f32 %other_v, [%sv_oth];
    ld.shared.u32 %other_i, [%si_oth];
    setp.gt.f32 %p_better, %other_v, %best_v;
    setp.eq.f32 %p_eq, %other_v, %best_v;
    setp.lt.u32 %p_gt_i, %other_i, %best_i;
    and.pred %p_eq, %p_eq, %p_gt_i;
    or.pred %p_better, %p_better, %p_eq;
    @%p_better mov.f32 %best_v, %other_v;
    @%p_better mov.u32 %best_i, %other_i;
    st.shared.f32 [%sv_me], %best_v;
    st.shared.u32 [%si_me], %best_i;
L_TP_SYNC:
    bar.sync 0;
    shr.u32 %s, %s, 1;
    bra L_TP_TREE;

L_TP_COMMIT:
    setp.eq.u32 %p_t0, %r_tid, 0;
    @!%p_t0 bra L_TP_BCAST;
    shl.b32 %out_idx, %row, 6;
    add.u32 %out_idx, %out_idx, %part;
    mul.lo.u32 %out_idx, %out_idx, %kk;
    add.u32 %out_idx, %out_idx, %k;
    mul.wide.u32 %off, %out_idx, 4;
    add.u64 %addr, %r_pv, %off;
    st.global.f32 [%addr], %best_v;
    add.u64 %addr, %r_pi, %off;
    st.global.u32 [%addr], %best_i;
    st.shared.f32 [s_pv], %best_v;
    st.shared.u32 [s_pi], %best_i;

L_TP_BCAST:
    bar.sync 0;
    ld.shared.f32 %prev_v, [s_pv];
    ld.shared.u32 %prev_i, [s_pi];
    add.u32 %k, %k, 1;
    bra L_TP_K;

L_TP_END:
    ret;
}
"#;
