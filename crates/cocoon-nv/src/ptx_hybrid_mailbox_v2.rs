//! Versioned Hybrid GPU<->CPU Mailbox PTX Kernels (`ptx_hybrid_mailbox_v2.rs`, PR C2).
//!
//! Strictly additive PTX module (leaves `ptx_sm120_fast4.rs` byte-for-byte frozen so all
//! committed evidence JSON `ptx_module_hashes` remain valid; never loaded on Hopper).
//!
//! Fixes the silent GPU timeout bug in `ptx_sm120_fast4::sm120_hybrid_wait_scatter_cold`:
//! - Never silently sets `s_ncold = 0` and continues without recording a persistent fault.
//! - On poll timeout (`r2 >= p_max_polls`), every faulting CTA writes idempotent `1` to
//!   persistent per-layer `p_mb_gpu_timeout_elem` AND `p_mb_step_abort` via
//!   `membar.sys; st.release.sys.global.u32` (no PCIe AtomicOps required).
//! - On CPU abort (`cpu_done == 2`) or prior-layer fault (`step_abort != 0`), immediately
//!   exits without hanging remaining layers, writing idempotent `1` to `p_mb_gpu_abort_elem`
//!   and `p_mb_step_abort`.
//! - On the normal fast path (`cpu_done == 1`, `step_abort == 0`), performs ZERO fault writes
//!   and executes the exact same 0-ULP bit-identical cold-row scatter loop as `ptx_sm120_fast4`.
//! - Machine-checked in Lean 4 (`proofs/hybrid_mailbox_timeout_safety.lean`).

/// Canonical LF-normalized PTX 8.0 source for `sm_80+` (`sm_80`/`sm_86`/`sm_89`/`sm_120`/`sm_121`).
pub const PTX_HYBRID_MAILBOX_V2_SRC: &str = r#".version 8.0
.target sm_80
.address_size 64

.visible .entry sm120_hybrid_signal_cpu_v2(
    .param .u64 p_x_src,
    .param .u64 p_eids_src,
    .param .u64 p_wts_src,
    .param .u64 p_mb_x,
    .param .u64 p_mb_eids,
    .param .u64 p_mb_wts,
    .param .u64 p_mb_ready_elem,
    .param .u64 p_mb_step_abort,
    .param .u32 p_n_vec4_x,
    .param .u32 p_n_pairs
)
{
    .shared .u32 s_abort;
    .reg .pred %p<2>;
    .reg .u32 %r<10>;
    .reg .u64 %rd<11>;
    ld.param.u64 %rd0, [p_x_src];
    ld.param.u64 %rd1, [p_eids_src];
    ld.param.u64 %rd2, [p_wts_src];
    ld.param.u64 %rd3, [p_mb_x];
    ld.param.u64 %rd4, [p_mb_eids];
    ld.param.u64 %rd5, [p_mb_wts];
    ld.param.u64 %rd6, [p_mb_ready_elem];
    ld.param.u64 %rd10, [p_mb_step_abort];
    ld.param.u32 %r0, [p_n_vec4_x];
    ld.param.u32 %r1, [p_n_pairs];
    mov.u32 %r2, %tid.x;
    setp.ne.u32 %p0, %r2, 0; @%p0 bra L_HSIG2_CHK_BAR;
    ld.acquire.sys.global.u32 %r9, [%rd10];
    st.shared.u32 [s_abort], %r9;
L_HSIG2_CHK_BAR:
    bar.sync 0;
    ld.shared.u32 %r9, [s_abort];
    setp.ne.u32 %p0, %r9, 0; @%p0 bra L_HSIG2_ABORTED;
    mov.u32 %r3, %r2;
L_HSIG2_X:
    setp.ge.u32 %p0, %r3, %r0; @%p0 bra L_HSIG2_PAIR;
    cvt.u64.u32 %rd7, %r3; shl.b64 %rd7, %rd7, 4;
    add.u64 %rd8, %rd0, %rd7;
    ld.global.v4.u32 {%r4, %r5, %r6, %r7}, [%rd8];
    add.u64 %rd9, %rd3, %rd7;
    st.global.wt.v4.u32 [%rd9], {%r4, %r5, %r6, %r7};
    add.u32 %r3, %r3, 256;
    bra L_HSIG2_X;
L_HSIG2_PAIR:
    setp.lt.u32 %p0, %r2, %r1; @!%p0 bra L_HSIG2_BAR;
    cvt.u64.u32 %rd7, %r2; shl.b64 %rd7, %rd7, 2;
    add.u64 %rd8, %rd1, %rd7; ld.global.u32 %r4, [%rd8];
    add.u64 %rd9, %rd4, %rd7; st.global.wt.u32 [%rd9], %r4;
    add.u64 %rd8, %rd2, %rd7; ld.global.u32 %r5, [%rd8];
    add.u64 %rd9, %rd5, %rd7; st.global.wt.u32 [%rd9], %r5;
L_HSIG2_BAR:
    bar.sync 0;
    setp.ne.u32 %p0, %r2, 0; @%p0 bra L_HSIG2_DONE;
    membar.sys;
    mov.u32 %r8, 1;
    st.release.sys.global.u32 [%rd6], %r8;
    bra L_HSIG2_DONE;
L_HSIG2_ABORTED:
    setp.ne.u32 %p0, %r2, 0; @%p0 bra L_HSIG2_DONE;
    membar.sys;
    mov.u32 %r8, 2;
    st.release.sys.global.u32 [%rd6], %r8;
L_HSIG2_DONE:
    ret;
}

.visible .entry sm120_hybrid_wait_scatter_cold_v2(
    .param .u64 p_mb_cpu_done_elem,
    .param .u64 p_mb_cold_cnt_elem,
    .param .u64 p_mb_cold_pairs,
    .param .u64 p_mb_cold_out,
    .param .u64 p_tmp_out,
    .param .u64 p_mb_gpu_timeout_elem,
    .param .u64 p_mb_gpu_abort_elem,
    .param .u64 p_mb_step_abort,
    .param .u32 p_H_vec4,
    .param .u32 p_max_polls
)
{
    .shared .u32 s_ncold;
    .reg .pred %p<2>;
    .reg .u32 %r<16>;
    .reg .u64 %rd<14>;
    ld.param.u64 %rd0, [p_mb_cpu_done_elem];
    ld.param.u64 %rd1, [p_mb_cold_cnt_elem];
    ld.param.u64 %rd2, [p_mb_cold_pairs];
    ld.param.u64 %rd3, [p_mb_cold_out];
    ld.param.u64 %rd4, [p_tmp_out];
    ld.param.u64 %rd11, [p_mb_gpu_timeout_elem];
    ld.param.u64 %rd12, [p_mb_gpu_abort_elem];
    ld.param.u64 %rd13, [p_mb_step_abort];
    ld.param.u32 %r0, [p_H_vec4];
    ld.param.u32 %r15, [p_max_polls];
    mov.u32 %r1, %tid.x;
    setp.ne.u32 %p0, %r1, 0; @%p0 bra L_HWAIT_SYNC;
    mov.u32 %r2, 0;
L_HWAIT_POLL:
    ld.acquire.sys.global.u32 %r3, [%rd0];
    setp.eq.u32 %p0, %r3, 1; @%p0 bra L_HWAIT_GOT;
    setp.ne.u32 %p0, %r3, 0; @%p0 bra L_HWAIT_ABORT;
    and.b32 %r14, %r2, 63;
    setp.ne.u32 %p0, %r14, 0; @%p0 bra L_HWAIT_STEP;
    ld.acquire.sys.global.u32 %r14, [%rd13];
    setp.ne.u32 %p0, %r14, 0; @%p0 bra L_HWAIT_ABORT;
L_HWAIT_STEP:
    add.u32 %r2, %r2, 1;
    setp.ge.u32 %p0, %r2, %r15; @%p0 bra L_HWAIT_TIMEOUT;
    nanosleep.u32 500;
    bra L_HWAIT_POLL;
L_HWAIT_TIMEOUT:
    mov.u32 %r4, 1;
    membar.sys;
    st.release.sys.global.u32 [%rd11], %r4;
    st.release.sys.global.u32 [%rd13], %r4;
    mov.u32 %r4, 0;
    st.shared.u32 [s_ncold], %r4;
    bra L_HWAIT_SYNC;
L_HWAIT_ABORT:
    mov.u32 %r4, 1;
    membar.sys;
    st.release.sys.global.u32 [%rd12], %r4;
    st.release.sys.global.u32 [%rd13], %r4;
    mov.u32 %r4, 0;
    st.shared.u32 [s_ncold], %r4;
    bra L_HWAIT_SYNC;
L_HWAIT_GOT:
    ld.global.cv.u32 %r4, [%rd1];
    st.shared.u32 [s_ncold], %r4;
L_HWAIT_SYNC:
    bar.sync 0;
    ld.shared.u32 %r5, [s_ncold];
    mov.u32 %r6, %ctaid.x;
    mov.u32 %r7, %nctaid.x;
L_HSCAT_ROW:
    setp.ge.u32 %p0, %r6, %r5; @%p0 bra L_HWAIT_EXIT;
    cvt.u64.u32 %rd5, %r6; shl.b64 %rd5, %rd5, 2; add.u64 %rd5, %rd2, %rd5;
    ld.global.cv.u32 %r8, [%rd5];
    mul.wide.u32 %rd6, %r6, %r0; shl.b64 %rd6, %rd6, 4; add.u64 %rd6, %rd3, %rd6;
    mul.wide.u32 %rd7, %r8, %r0; shl.b64 %rd7, %rd7, 4; add.u64 %rd7, %rd4, %rd7;
    mov.u32 %r9, %r1;
L_HSCAT_COL:
    setp.ge.u32 %p0, %r9, %r0; @%p0 bra L_HSCAT_NEXT;
    cvt.u64.u32 %rd8, %r9; shl.b64 %rd8, %rd8, 4;
    add.u64 %rd9, %rd6, %rd8;
    ld.global.cv.v4.u32 {%r10, %r11, %r12, %r13}, [%rd9];
    add.u64 %rd10, %rd7, %rd8;
    st.global.v4.u32 [%rd10], {%r10, %r11, %r12, %r13};
    add.u32 %r9, %r9, 256;
    bra L_HSCAT_COL;
L_HSCAT_NEXT:
    add.u32 %r6, %r6, %r7;
    bra L_HSCAT_ROW;
L_HWAIT_EXIT:
    ret;
}

.visible .entry sm120_dma_mb_wait_prep_cold_v2(
    .param .u64 p_gpu_has_cold_elem,
    .param .u64 p_mb_cpu_done_elem,
    .param .u64 p_mb_cold_cnt_elem,
    .param .u64 p_mb_cold_eids,
    .param .u64 p_mb_cold_ptrs,
    .param .u64 p_bucket_cnt_src,
    .param .u64 p_bucket_cnt_cold,
    .param .u64 p_stage_ptrs_dst,
    .param .u64 p_mb_gpu_timeout_elem,
    .param .u64 p_mb_gpu_abort_elem,
    .param .u64 p_mb_step_abort,
    .param .u32 p_max_act,
    .param .u32 p_max_polls
)
{
    .shared .u32 s_ncold;
    .reg .pred %p<3>;
    .reg .u32 %r<13>;
    .reg .u64 %rd<18>;
    ld.param.u64 %rd14, [p_gpu_has_cold_elem];
    ld.param.u64 %rd5, [p_bucket_cnt_cold];
    ld.param.u32 %r0,  [p_max_act];
    mov.u32 %r1, %tid.x;
    ld.global.u32 %r2, [%rd14];
    setp.eq.u32 %p0, %r2, 0;
    @%p0 bra L_DMW2_ZERO;
    ld.param.u64 %rd0, [p_mb_cpu_done_elem];
    ld.param.u64 %rd1, [p_mb_cold_cnt_elem];
    ld.param.u64 %rd2, [p_mb_cold_eids];
    ld.param.u64 %rd3, [p_mb_cold_ptrs];
    ld.param.u64 %rd4, [p_bucket_cnt_src];
    ld.param.u64 %rd6, [p_stage_ptrs_dst];
    ld.param.u64 %rd15, [p_mb_gpu_timeout_elem];
    ld.param.u64 %rd16, [p_mb_gpu_abort_elem];
    ld.param.u64 %rd17, [p_mb_step_abort];
    ld.param.u32 %r10, [p_max_polls];
    setp.ne.u32 %p0, %r1, 0; @%p0 bra L_DMW2_SYNC;
    mov.u32 %r2, 0;
L_DMW2_POLL:
    ld.acquire.sys.global.u32 %r3, [%rd0];
    setp.eq.u32 %p0, %r3, 1; @%p0 bra L_DMW2_GOT;
    setp.ne.u32 %p0, %r3, 0; @%p0 bra L_DMW2_ABORT;
    and.b32 %r11, %r2, 63;
    setp.ne.u32 %p0, %r11, 0; @%p0 bra L_DMW2_STEP;
    ld.acquire.sys.global.u32 %r12, [%rd17];
    setp.ne.u32 %p0, %r12, 0; @%p0 bra L_DMW2_ABORT;
L_DMW2_STEP:
    add.u32 %r2, %r2, 1;
    setp.ge.u32 %p0, %r2, %r10; @%p0 bra L_DMW2_TIMEOUT;
    nanosleep.u32 200;
    bra L_DMW2_POLL;
L_DMW2_TIMEOUT:
    mov.u32 %r4, 1;
    membar.sys;
    st.release.sys.global.u32 [%rd15], %r4;
    st.release.sys.global.u32 [%rd17], %r4;
    mov.u32 %r4, 0;
    st.shared.u32 [s_ncold], %r4;
    bra L_DMW2_SYNC;
L_DMW2_ABORT:
    mov.u32 %r4, 1;
    membar.sys;
    st.release.sys.global.u32 [%rd16], %r4;
    st.release.sys.global.u32 [%rd17], %r4;
    mov.u32 %r4, 0;
    st.shared.u32 [s_ncold], %r4;
    bra L_DMW2_SYNC;
L_DMW2_GOT:
    ld.global.cv.u32 %r4, [%rd1];
    st.shared.u32 [s_ncold], %r4;
L_DMW2_SYNC:
    bar.sync 0;
    ld.shared.u32 %r5, [s_ncold];
    setp.eq.u32 %p0, %r5, 0; @%p0 bra L_DMW2_ZERO;
    cvt.u64.u32 %rd7, %r1; shl.b64 %rd7, %rd7, 2;
    add.u64 %rd8, %rd4, %rd7; ld.global.u32 %r6, [%rd8];
    add.u64 %rd9, %rd5, %rd7; st.global.u32 [%rd9], %r6;
    setp.lt.u32 %p1, %r1, %r0; @!%p1 bra L_DMW2_EXIT;
    add.u32 %r7, %r1, 256;
    cvt.u64.u32 %rd10, %r7; shl.b64 %rd10, %rd10, 2; add.u64 %rd10, %rd5, %rd10;
    setp.lt.u32 %p2, %r1, %r5; @!%p2 bra L_DMW2_SENTINEL;
    add.u64 %rd11, %rd2, %rd7; ld.global.cv.u32 %r8, [%rd11];
    st.global.u32 [%rd10], %r8;
    cvt.u64.u32 %rd12, %r1; shl.b64 %rd12, %rd12, 3; add.u64 %rd12, %rd3, %rd12;
    ld.global.cv.u64 %rd13, [%rd12];
    cvt.u64.u32 %rd11, %r8; shl.b64 %rd11, %rd11, 3; add.u64 %rd11, %rd6, %rd11;
    st.global.u64 [%rd11], %rd13;
    bra L_DMW2_EXIT;
L_DMW2_ZERO:
    setp.lt.u32 %p1, %r1, %r0; @!%p1 bra L_DMW2_EXIT;
    add.u32 %r7, %r1, 256;
    cvt.u64.u32 %rd10, %r7; shl.b64 %rd10, %rd10, 2; add.u64 %rd10, %rd5, %rd10;
L_DMW2_SENTINEL:
    mov.u32 %r9, 0xffffffff;
    st.global.u32 [%rd10], %r9;
L_DMW2_EXIT:
    ret;
}
"#;
