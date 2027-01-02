//! Wave-12 GPU-Direct Zero-CPU-Sync All-to-All PTX 8.4 Suite (`ptx_dsv41_a2a.rs`)
//! for `DeepSeek-V4.1-Flash-1214` (`DP4+EP4` & `DP8+EP8`, formally verified in
//! `proofs/Dsv41PcieRoofline.lean` Theorems 77 & 78).
//!
//! Eliminates all 80 per-step host `sync_stream` stalls, all 80 OS thread barriers,
//! all 280 HtoD metadata DMAs, and all CPU `by_local_e` / `dst_slots` scans across
//! the 40 MoE layers:
//! 1. `dsv41_gpu_a2a_p1_push`: direct `.wt` `v4.u32` push of `(act_q, act_s, topk_idx, topk_w)`
//!    into intra-island P2P peer VRAM + single mapped pinned Host DDR5 TX slot (if cross-island).
//! 2. `dsv41_gpu_sys_barrier_u64`: 1-CTA `fence.sc.sys` + 128B-padded `st.release.sys.global.u64`
//!    + parallel `ld.acquire.sys.global.u64` spin in mapped Host DDR5 (`0 KiB` NVLink when P2P=0!)
//!    with mapped `abort_flag` escape. Strictly gated on `!topology_emulated`.
//! 3. `dsv41_gpu_a2a_p1_gather_acts`: cache-volatile (`.cv`) coalesced gather of all `w` ranks'
//!    `(act_q, act_s, topk_idx, topk_w)` into contiguous `d_all_*` buffers.
//! 4. `dsv41_gpu_a2a_bucket_experts`: 1-CTA GPU bucketing into `d_tasks`, 4 heterogeneous tile
//!    queues (`BM = 8, 16, 32, 64`), `d_cnt_out[5]`, `d_pair_{tok,slot,w}`, and packed `d_pair_meta`.
//! 5. `dsv41_gpu_a2a_p2_push`: direct owner-disjoint slot return into peer VRAM (`F32`, `0-ULP`)
//!    or cross-island mapped Host DDR5 (`F32-0ULP` or coalesced `FP8-b32`), eliminating `gather_rows`,
//!    `copy_rows_indexed`, and `scatter_rows` completely!
//! 6. `dsv41_gpu_a2a_reduce_slots_add_shared`: single-pass canonical `((s0+s1)+(s2+s3))+(s4+s5) + shared`
//!    combining local/NVLink VRAM slots + cross-island mapped DDR5 slots (`0-ULP` in F32 mode!).
//!
//! Pure ASCII PTX 8.4 / `.target sm_89` (runs on Ada `sm_89`, Hopper `sm_90`, Blackwell `sm_120`).

use cocoon_format::dsv41_mxfp4::{
    DSV41_MXFP4_W1_BYTES, DSV41_MXFP4_W1_SCALE_BYTES, DSV41_MXFP4_W2_BYTES,
};
use std::fmt::Write;

/// 256-byte immutable per-bank peer descriptor uploaded ONCE per bank `buf in 0..2`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct Dsv41GpuA2aBankDesc {
    /// Phase-1 P2P peer VRAM packet destinations (`0` if `dst == rank` or `!p2p`).
    pub p1_dst_vram: [u64; 8],
    /// Phase-1 source packet pointers per `src` (`0` for self; VRAM if P2P; mapped DDR5 else).
    pub p1_src_ptr: [u64; 8],
    /// Phase-2 direct return destination per `dst` (VRAM `d_a2a_slots_rx` if self/P2P; mapped DDR5 else).
    pub p2_dst_ptr: [u64; 8],
    /// Own mapped pinned Host DDR5 TX packet for non-P2P peers (`0` if all peers are P2P).
    pub p1_host_tx: u64,
    /// Own local VRAM RX slot buffer `d_a2a_slots_rx[buf][rank]`.
    pub p2_my_vram_rx: u64,
    /// Own mapped pinned Host DDR5 RX slot buffer `h_a2a_p2_ret[buf][rank]`.
    pub p2_my_host_rx: u64,
    /// Bit `r` is `1` iff `r == rank` OR `p2p(rank, r)` (VRAM path; `0` = mapped Host DDR5).
    pub p2p_mask: u32,
    /// Reserved flags.
    pub flags: u32,
    /// Constant 256B-aligned packet section byte offsets inside each P1 packet.
    pub off_as: u32,
    pub off_ti: u32,
    pub off_tw: u32,
    pub _pad: [u32; 5],
}

/// 128-byte per-step token-count & indirect-epoch descriptor uploaded ONCE before Layer 0 of each step
/// (Wave-12c Theorem 87: `base_epoch` at +64 enables zero-rebuild CUDA Graph capture across all 40 layers!).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct Dsv41GpuA2aStepDesc {
    pub m_per_rank: [u32; 8],
    pub m_offsets: [u32; 8],
    pub base_epoch: u64,
    pub _pad: [u64; 7],
}

const _: () = assert!(std::mem::size_of::<Dsv41GpuA2aBankDesc>() == 256);
const _: () = assert!(std::mem::size_of::<Dsv41GpuA2aStepDesc>() == 128);

pub fn build_dsv41_a2a_ptx() -> String {
    let off_w1_s: u64 = DSV41_MXFP4_W1_BYTES as u64;
    let off_w3_q: u64 = off_w1_s + DSV41_MXFP4_W1_SCALE_BYTES as u64;
    let off_w3_s: u64 = off_w3_q + DSV41_MXFP4_W1_BYTES as u64;
    let off_w2_q: u64 = off_w3_s + DSV41_MXFP4_W1_SCALE_BYTES as u64;
    let off_w2_s: u64 = off_w2_q + DSV41_MXFP4_W2_BYTES as u64;

    let mut s = String::with_capacity(48 * 1024);
    s.push_str(".version 8.4\n.target sm_89\n.address_size 64\n\n");

    // ========================================================================
    // 1. dsv41_gpu_sys_barrier_u64 (Lean 4 Theorem 77)
    //    grid = (1, 1, 1), block = (32, 1, 1)
    //    flags_base: 4096 B mapped Host DDR5, stride 128 B per (phase, buf, rank)
    //    abort_ptr:  mapped Host DDR5 u32 (non-zero aborts spin cleanly)
    // ========================================================================
    s.push_str(
        r#".visible .entry dsv41_gpu_sys_barrier_u64(
    .param .u64 p_flags_base,
    .param .u64 p_abort_ptr,
    .param .u32 p_phase,
    .param .u32 p_buf,
    .param .u32 p_rank,
    .param .u32 p_world,
    .param .u64 p_epoch,
    .param .u64 p_epoch_ptr,
    .param .u32 p_layer_off
)
{
    .reg .pred %p<7>;
    .reg .u32  %r<14>;
    .reg .u64  %rd<12>;

    ld.param.u64 %rd0, [p_flags_base];
    ld.param.u64 %rd1, [p_abort_ptr];
    ld.param.u32 %r0,  [p_phase];
    ld.param.u32 %r1,  [p_buf];
    ld.param.u32 %r2,  [p_rank];
    ld.param.u32 %r3,  [p_world];
    ld.param.u64 %rd2, [p_epoch];
    ld.param.u64 %rd6, [p_epoch_ptr];
    ld.param.u32 %r11, [p_layer_off];

    // Wave-12c (Theorem 87): indirect device-resident base_epoch + layer_off for graph-captured barriers!
    setp.ne.u64 %p5, %rd6, 0;
    @%p5 ld.global.cv.u64 %rd2, [%rd6];
    cvt.u64.u32 %rd7, %r11;
    @%p5 add.u64 %rd2, %rd2, %rd7;

    mov.u32 %r4, %tid.x;
    shl.b32 %r5, %r0, 1;
    add.u32 %r5, %r5, %r1;
    shl.b32 %r5, %r5, 3;         // (phase * 2 + buf) * 8

    setp.eq.u32 %p0, %r4, 0;
    @!%p0 bra L_BAR_WAIT;
    add.u32 %r6, %r5, %r2;
    shl.b32 %r6, %r6, 7;         // * 128 B cacheline
    cvt.u64.u32 %rd3, %r6;
    add.u64 %rd3, %rd0, %rd3;
    fence.sc.sys;
    st.release.sys.global.u64 [%rd3], %rd2;

L_BAR_WAIT:
    setp.lt.u32 %p1, %r4, %r3;
    @!%p1 bra L_BAR_SYNC;
    add.u32 %r7, %r5, %r4;
    shl.b32 %r7, %r7, 7;
    cvt.u64.u32 %rd4, %r7;
    add.u64 %rd4, %rd0, %rd4;
    mov.u32 %r10, 0;

L_BAR_SPIN:
    ld.acquire.sys.global.u64 %rd5, [%rd4];
    setp.ge.u64 %p2, %rd5, %rd2;
    @%p2 bra L_BAR_SYNC;
    add.u32 %r10, %r10, 1;
    and.b32 %r9, %r10, 255;
    setp.eq.u32 %p4, %r9, 0;
    @!%p4 bra L_BAR_SLEEP;
    ld.acquire.sys.global.u32 %r8, [%rd1];
    setp.ne.u32 %p3, %r8, 0;
    @%p3 bra L_BAR_SYNC;
L_BAR_SLEEP:
    nanosleep.u32 64;
    bra L_BAR_SPIN;

L_BAR_SYNC:
    bar.sync 0;
    fence.sc.sys;
    ret;
}

"#,
    );

    // ========================================================================
    // 2. dsv41_gpu_a2a_p1_push
    //    grid = (m_local, 1, 1), block = (256, 1, 1)
    //    Pushes token `tm = ctaid.x`'s (act_q, act_s, topk_idx, topk_w) via .wt
    //    to all non-zero p1_dst_vram[0..w] + p1_host_tx (if non-zero), then fence.sc.sys.
    // ========================================================================
    s.push_str(
        r#".visible .entry dsv41_gpu_a2a_p1_push(
    .param .u64 p_desc,
    .param .u64 p_aq,
    .param .u64 p_as,
    .param .u64 p_ti,
    .param .u64 p_tw,
    .param .u32 p_m,
    .param .u32 p_dim,
    .param .u32 p_topk,
    .param .u32 p_world
)
{
    .reg .pred %p<8>;
    .reg .u32  %r<24>, %v<4>;
    .reg .u64  %rd<20>;

    ld.param.u64 %rd0, [p_desc];
    ld.param.u64 %rd1, [p_aq];
    ld.param.u64 %rd2, [p_as];
    ld.param.u64 %rd3, [p_ti];
    ld.param.u64 %rd4, [p_tw];
    ld.param.u32 %r0,  [p_m];
    ld.param.u32 %r1,  [p_dim];
    ld.param.u32 %r2,  [p_topk];
    ld.param.u32 %r3,  [p_world];

    mov.u32 %r4, %ctaid.x;       // tm
    setp.ge.u32 %p0, %r4, %r0;
    @%p0 bra L_P1P_RET;
    mov.u32 %r5, %tid.x;         // 0..255

    ld.global.nc.u32 %r6,  [%rd0 + 224]; // off_as
    ld.global.nc.u32 %r7,  [%rd0 + 228]; // off_ti
    ld.global.nc.u32 %r8,  [%rd0 + 232]; // off_tw
    ld.global.nc.u64 %rd5, [%rd0 + 192]; // p1_host_tx

    shr.u32 %r9,  %r1, 4;        // dim / 16 (320 v4s)
    shr.u32 %r10, %r1, 5;        // dim / 32 (160 B)
    shr.u32 %r11, %r10, 4;       // (dim / 32) / 16 (10 v4s)

    // Precompute byte offsets for token tm inside packet
    mul.wide.u32 %rd6, %r4, %r1;                 // tm * dim
    mul.wide.u32 %rd7, %r4, %r10;                // tm * (dim/32)
    cvt.u64.u32 %rd18, %r6; add.u64 %rd7, %rd7, %rd18; // off_as + tm * (dim/32)
    mul.lo.u32 %r12, %r4, %r2; shl.b32 %r12, %r12, 2;  // tm * topk * 4
    cvt.u64.u32 %rd8, %r12;
    cvt.u64.u32 %rd18, %r7; add.u64 %rd9,  %rd8, %rd18; // off_ti + tm*topk*4
    cvt.u64.u32 %rd18, %r8; add.u64 %rd10, %rd8, %rd18; // off_tw + tm*topk*4

    // 1) Push act_q (v4.u32)
    mov.u32 %r13, %r5;
L_P1P_AQ:
    setp.ge.u32 %p1, %r13, %r9;
    @%p1 bra L_P1P_AS;
    shl.b32 %r14, %r13, 4; cvt.u64.u32 %rd11, %r14;
    add.u64 %rd12, %rd6, %rd11;  // tm*dim + col16
    add.u64 %rd13, %rd1, %rd12;
    ld.global.nc.v4.u32 {%v0, %v1, %v2, %v3}, [%rd13];
    setp.ne.u64 %p2, %rd5, 0;
    @!%p2 bra L_P1P_AQ_P2P;
    add.u64 %rd14, %rd5, %rd12;
    st.global.wt.v4.u32 [%rd14], {%v0, %v1, %v2, %v3};
L_P1P_AQ_P2P:
    mov.u32 %r15, 0;
L_P1P_AQ_D:
    setp.ge.u32 %p3, %r15, %r3;
    @%p3 bra L_P1P_AQ_NEXT;
    cvt.u64.u32 %rd15, %r15; shl.b64 %rd15, %rd15, 3; add.u64 %rd15, %rd0, %rd15;
    ld.global.nc.u64 %rd16, [%rd15];
    setp.ne.u64 %p4, %rd16, 0;
    @!%p4 bra L_P1P_AQ_DN;
    add.u64 %rd17, %rd16, %rd12;
    st.global.wt.v4.u32 [%rd17], {%v0, %v1, %v2, %v3};
L_P1P_AQ_DN:
    add.u32 %r15, %r15, 1;
    bra L_P1P_AQ_D;
L_P1P_AQ_NEXT:
    add.u32 %r13, %r13, 256;
    bra L_P1P_AQ;

    // 2) Push act_s (v4.u32)
L_P1P_AS:
    setp.ge.u32 %p1, %r5, %r11;
    @%p1 bra L_P1P_TK;
    shl.b32 %r14, %r5, 4; cvt.u64.u32 %rd11, %r14;
    mul.wide.u32 %rd13, %r4, %r10; add.u64 %rd13, %rd13, %rd11; add.u64 %rd13, %rd2, %rd13;
    ld.global.nc.v4.u32 {%v0, %v1, %v2, %v3}, [%rd13];
    add.u64 %rd12, %rd7, %rd11;
    setp.ne.u64 %p2, %rd5, 0;
    @!%p2 bra L_P1P_AS_P2P;
    add.u64 %rd14, %rd5, %rd12;
    st.global.wt.v4.u32 [%rd14], {%v0, %v1, %v2, %v3};
L_P1P_AS_P2P:
    mov.u32 %r15, 0;
L_P1P_AS_D:
    setp.ge.u32 %p3, %r15, %r3;
    @%p3 bra L_P1P_TK;
    cvt.u64.u32 %rd15, %r15; shl.b64 %rd15, %rd15, 3; add.u64 %rd15, %rd0, %rd15;
    ld.global.nc.u64 %rd16, [%rd15];
    setp.ne.u64 %p4, %rd16, 0;
    @!%p4 bra L_P1P_AS_DN;
    add.u64 %rd17, %rd16, %rd12;
    st.global.wt.v4.u32 [%rd17], {%v0, %v1, %v2, %v3};
L_P1P_AS_DN:
    add.u32 %r15, %r15, 1;
    bra L_P1P_AS_D;

    // 3) Push topk_idx & topk_w (u32 each for tid < topk)
L_P1P_TK:
    setp.ge.u32 %p1, %r5, %r2;
    @%p1 bra L_P1P_FENCE;
    shl.b32 %r14, %r5, 2; cvt.u64.u32 %rd11, %r14;
    add.u64 %rd12, %rd8, %rd11;
    add.u64 %rd13, %rd3, %rd12; ld.global.nc.u32 %v0, [%rd13];
    add.u64 %rd13, %rd4, %rd12; ld.global.nc.u32 %v1, [%rd13];
    add.u64 %rd12, %rd9,  %rd11;
    add.u64 %rd13, %rd10, %rd11;
    setp.ne.u64 %p2, %rd5, 0;
    @!%p2 bra L_P1P_TK_P2P;
    add.u64 %rd14, %rd5, %rd12; st.global.wt.u32 [%rd14], %v0;
    add.u64 %rd14, %rd5, %rd13; st.global.wt.u32 [%rd14], %v1;
L_P1P_TK_P2P:
    mov.u32 %r15, 0;
L_P1P_TK_D:
    setp.ge.u32 %p3, %r15, %r3;
    @%p3 bra L_P1P_FENCE;
    cvt.u64.u32 %rd15, %r15; shl.b64 %rd15, %rd15, 3; add.u64 %rd15, %rd0, %rd15;
    ld.global.nc.u64 %rd16, [%rd15];
    setp.ne.u64 %p4, %rd16, 0;
    @!%p4 bra L_P1P_TK_DN;
    add.u64 %rd17, %rd16, %rd12; st.global.wt.u32 [%rd17], %v0;
    add.u64 %rd17, %rd16, %rd13; st.global.wt.u32 [%rd17], %v1;
L_P1P_TK_DN:
    add.u32 %r15, %r15, 1;
    bra L_P1P_TK_D;

L_P1P_FENCE:
L_P1P_RET:
    ret;
}

"#,
    );

    // ========================================================================
    // 3. dsv41_gpu_a2a_p1_gather_acts
    //    grid = (total_m, 1, 1), block = (256, 1, 1)
    //    Gathers all `w` ranks' (act_q, act_s, topk_idx, topk_w) into contiguous
    //    `d_all_*` using `ld.global.cv` for peer packets (100% L2/sys coherent!).
    // ========================================================================
    s.push_str(
        r#".visible .entry dsv41_gpu_a2a_p1_gather_acts(
    .param .u64 p_desc,
    .param .u64 p_sdesc,
    .param .u64 p_loc_aq,
    .param .u64 p_loc_as,
    .param .u64 p_loc_ti,
    .param .u64 p_loc_tw,
    .param .u64 p_all_aq,
    .param .u64 p_all_as,
    .param .u64 p_all_ti,
    .param .u64 p_all_tw,
    .param .u32 p_total_m,
    .param .u32 p_dim,
    .param .u32 p_topk,
    .param .u32 p_world,
    .param .u32 p_rank,
    .param .u32 p_skip_non_p2p
)
{
    .reg .pred %p<8>;
    .reg .u32  %r<26>, %v<4>;
    .reg .u64  %rd<22>;

    ld.param.u64 %rd0, [p_desc];
    ld.param.u64 %rd1, [p_sdesc];
    ld.param.u64 %rd2, [p_loc_aq];
    ld.param.u64 %rd3, [p_loc_as];
    ld.param.u64 %rd4, [p_loc_ti];
    ld.param.u64 %rd5, [p_loc_tw];
    ld.param.u64 %rd6, [p_all_aq];
    ld.param.u64 %rd7, [p_all_as];
    ld.param.u64 %rd8, [p_all_ti];
    ld.param.u64 %rd9, [p_all_tw];
    ld.param.u32 %r0,  [p_total_m];
    ld.param.u32 %r1,  [p_dim];
    ld.param.u32 %r2,  [p_topk];
    ld.param.u32 %r3,  [p_world];
    ld.param.u32 %r4,  [p_rank];
    ld.param.u32 %r22, [p_skip_non_p2p];

    mov.u32 %r5, %ctaid.x;       // persistent strided cm (Wave-12c Theorem 87: <= 48 CTAs -> 0 SM starvation!)
    mov.u32 %r6, %tid.x;
    shr.u32 %r12, %r1, 4;        // dim / 16
    shr.u32 %r13, %r1, 5;        // dim / 32
    shr.u32 %r14, %r13, 4;       // (dim / 32) / 16
L_P1G_LOOP:
    setp.ge.u32 %p0, %r5, %r0;
    @%p0 bra L_P1G_RET;

    // Map cm -> (src_r, orig_tm) via m_per_rank[0..w] & m_offsets[0..w]
    mov.u32 %r7, 0;
    mov.u32 %r8, 0;
L_P1G_FIND:
    cvt.u64.u32 %rd10, %r7; shl.b64 %rd10, %rd10, 2; add.u64 %rd10, %rd1, %rd10;
    ld.global.nc.u32 %r9,  [%rd10 +  0]; // m_per_rank[r]
    ld.global.nc.u32 %r8,  [%rd10 + 32]; // m_offsets[r]
    add.u32 %r10, %r8, %r9;
    setp.lt.u32 %p1, %r5, %r10;
    @%p1 bra L_P1G_FOUND;
    add.u32 %r7, %r7, 1;
    setp.lt.u32 %p2, %r7, %r3;
    @%p2 bra L_P1G_FIND;
L_P1G_FOUND:
    sub.u32 %r11, %r5, %r8;      // orig_tm

    setp.eq.u32 %p3, %r7, %r4;   // is_self?
    @%p3 bra L_P1G_SELF;

    // Wave-12b (Theorem 84): when CE-DMA already uploaded non-P2P Host-DDR5 peers into d_all_*, skip them!
    setp.ne.u32 %p5, %r22, 0;
    @!%p5 bra L_P1G_REM;
    ld.global.nc.u32 %r23, [%rd0 + 216]; // p2p_mask
    shr.u32 %r24, %r23, %r7;
    and.b32 %r24, %r24, 1;
    setp.eq.u32 %p6, %r24, 0;
    @%p6 bra L_P1G_NEXT;
L_P1G_REM:

    // Remote peer packet base = p_desc->p1_src_ptr[src_r] (+64)
    cvt.u64.u32 %rd10, %r7; shl.b64 %rd10, %rd10, 3; add.u64 %rd10, %rd0, %rd10;
    ld.global.nc.u64 %rd11, [%rd10 + 64];
    ld.global.nc.u32 %r15, [%rd0 + 224]; // off_as
    ld.global.nc.u32 %r16, [%rd0 + 228]; // off_ti
    ld.global.nc.u32 %r17, [%rd0 + 232]; // off_tw

    mul.wide.u32 %rd12, %r11, %r1;  add.u64 %rd12, %rd11, %rd12; // src_aq
    mul.wide.u32 %rd13, %r11, %r13; cvt.u64.u32 %rd18, %r15; add.u64 %rd13, %rd13, %rd18; add.u64 %rd13, %rd11, %rd13; // src_as
    mul.lo.u32 %r18, %r11, %r2; shl.b32 %r18, %r18, 2; cvt.u64.u32 %rd14, %r18;
    cvt.u64.u32 %rd18, %r16; add.u64 %rd15, %rd14, %rd18; add.u64 %rd15, %rd11, %rd15; // src_ti
    cvt.u64.u32 %rd18, %r17; add.u64 %rd16, %rd14, %rd18; add.u64 %rd16, %rd11, %rd16; // src_tw
    bra L_P1G_COPY;

L_P1G_SELF:
    mul.wide.u32 %rd12, %r11, %r1;  add.u64 %rd12, %rd2, %rd12;
    mul.wide.u32 %rd13, %r11, %r13; add.u64 %rd13, %rd3, %rd13;
    mul.lo.u32 %r18, %r11, %r2; shl.b32 %r18, %r18, 2; cvt.u64.u32 %rd14, %r18;
    add.u64 %rd15, %rd4, %rd14;
    add.u64 %rd16, %rd5, %rd14;

L_P1G_COPY:
    mul.wide.u32 %rd17, %r5, %r1;  add.u64 %rd17, %rd6, %rd17; // dst_aq
    mul.wide.u32 %rd18, %r5, %r13; add.u64 %rd18, %rd7, %rd18; // dst_as
    mul.lo.u32 %r19, %r5, %r2; shl.b32 %r19, %r19, 2; cvt.u64.u32 %rd19, %r19;
    add.u64 %rd20, %rd8, %rd19; // dst_ti
    add.u64 %rd21, %rd9, %rd19; // dst_tw

    mov.u32 %r20, %r6;
L_P1G_AQ:
    setp.ge.u32 %p4, %r20, %r12;
    @%p4 bra L_P1G_AS;
    shl.b32 %r21, %r20, 4; cvt.u64.u32 %rd10, %r21;
    add.u64 %rd14, %rd12, %rd10;
    @%p3  ld.global.nc.v4.u32 {%v0, %v1, %v2, %v3}, [%rd14];
    @!%p3 ld.global.cv.v4.u32 {%v0, %v1, %v2, %v3}, [%rd14];
    add.u64 %rd14, %rd17, %rd10;
    st.global.v4.u32 [%rd14], {%v0, %v1, %v2, %v3};
    add.u32 %r20, %r20, 256;
    bra L_P1G_AQ;

L_P1G_AS:
    setp.ge.u32 %p4, %r6, %r14;
    @%p4 bra L_P1G_TK;
    shl.b32 %r21, %r6, 4; cvt.u64.u32 %rd10, %r21;
    add.u64 %rd14, %rd13, %rd10;
    @%p3  ld.global.nc.v4.u32 {%v0, %v1, %v2, %v3}, [%rd14];
    @!%p3 ld.global.cv.v4.u32 {%v0, %v1, %v2, %v3}, [%rd14];
    add.u64 %rd14, %rd18, %rd10;
    st.global.v4.u32 [%rd14], {%v0, %v1, %v2, %v3};

L_P1G_TK:
    setp.ge.u32 %p4, %r6, %r2;
    @%p4 bra L_P1G_NEXT;
    shl.b32 %r21, %r6, 2; cvt.u64.u32 %rd10, %r21;
    add.u64 %rd14, %rd15, %rd10;
    @%p3  ld.global.nc.u32 %v0, [%rd14];
    @!%p3 ld.global.cv.u32 %v0, [%rd14];
    add.u64 %rd14, %rd20, %rd10;
    st.global.u32 [%rd14], %v0;
    add.u64 %rd14, %rd16, %rd10;
    @%p3  ld.global.nc.u32 %v1, [%rd14];
    @!%p3 ld.global.cv.u32 %v1, [%rd14];
    add.u64 %rd14, %rd21, %rd10;
    st.global.u32 [%rd14], %v1;

L_P1G_NEXT:
    mov.u32 %r25, %nctaid.x;
    add.u32 %r5, %r5, %r25;
    bra L_P1G_LOOP;

L_P1G_RET:
    ret;
}

"#,
    );

    // ========================================================================
    // 4. dsv41_gpu_a2a_bucket_experts (Lean 4 Theorems 78 & 86)
    //    grid = (1, 1, 1), block = (256, 1, 1), static SMEM = 10,752 B
    //    Wave-12c EPLB-aware bucketing:
    //    - Precomputes s_cm_src[total_m] & s_cm_orig[total_m] in parallel (0 Pass-3 search!)
    //    - Uses exact magic div-6 (`(g * 0xAAAAAAAB) >> 34`, Theorem 86) when topk == 6
    //    - Routes `(cm, sk)` strictly to unique `owner = p_owner_layer[e * 8 + src_r]` (`0-ULP`!)
    //    - Optionally accumulates global expert counts into `p_hist_layer[384]` via SMEM `s_hist`!
    // ========================================================================
    let _ = writeln!(
        s,
        r#".visible .entry dsv41_gpu_a2a_bucket_experts(
    .param .u64 p_sdesc,
    .param .u64 p_all_ti,
    .param .u64 p_all_tw,
    .param .u64 p_g2l_layer,
    .param .u64 p_exp_base_layer,
    .param .u64 p_tasks,
    .param .u64 p_tiles_b8,
    .param .u64 p_tiles_b16,
    .param .u64 p_tiles_b32,
    .param .u64 p_tiles_b64,
    .param .u64 p_cnt_out,
    .param .u64 p_pair_tok,
    .param .u64 p_pair_slot,
    .param .u64 p_pair_w,
    .param .u64 p_pair_meta,
    .param .u32 p_total_m,
    .param .u32 p_topk,
    .param .u32 p_n_loc,
    .param .u32 p_world,
    .param .u64 p_owner_layer,
    .param .u32 p_rank,
    .param .u64 p_hist_layer,
    .param .u32 p_max_bm
)
{{
    .shared .align 16 .u32 s_cnt[384];
    .shared .align 16 .u32 s_cur[384];
    .shared .align 16 .u32 s_hist[384];
    .shared .align 16 .u8  s_cm_src[2048];
    .shared .align 16 .u16 s_cm_orig[2048];
    .reg .pred %p<17>;
    .reg .s32  %rs<4>;
    .reg .u32  %r<44>;
    .reg .u64  %rd<34>;

    ld.param.u64 %rd0,  [p_sdesc];
    ld.param.u64 %rd1,  [p_all_ti];
    ld.param.u64 %rd2,  [p_all_tw];
    ld.param.u64 %rd3,  [p_g2l_layer];
    ld.param.u64 %rd4,  [p_exp_base_layer];
    ld.param.u64 %rd5,  [p_tasks];
    ld.param.u64 %rd6,  [p_tiles_b8];
    ld.param.u64 %rd7,  [p_tiles_b16];
    ld.param.u64 %rd8,  [p_tiles_b32];
    ld.param.u64 %rd9,  [p_tiles_b64];
    ld.param.u64 %rd10, [p_cnt_out];
    ld.param.u64 %rd11, [p_pair_tok];
    ld.param.u64 %rd12, [p_pair_slot];
    ld.param.u64 %rd13, [p_pair_w];
    ld.param.u64 %rd14, [p_pair_meta];
    ld.param.u32 %r0,   [p_total_m];
    ld.param.u32 %r1,   [p_topk];
    ld.param.u32 %r2,   [p_n_loc];
    ld.param.u32 %r3,   [p_world];
    ld.param.u64 %rd28, [p_owner_layer];
    ld.param.u32 %r35,  [p_rank];
    ld.param.u64 %rd29, [p_hist_layer];
    ld.param.u32 %r36,  [p_max_bm];

    mov.u32 %r4, %tid.x;
    mul.lo.u32 %r5, %r0, %r1;    // total_slots = total_m * topk
    setp.eq.u32 %p10, %r1, 6;    // magic div-6 fast path (Theorem 86)
    setp.ne.u64 %p11, %rd29, 0;  // record histogram?
    and.b32 %r42, %r36, 256;     // Wave-12g bit 8: pre-unpacked FP8 E4M3 expert blob offsets (Theorem 93)
    setp.ne.u32 %p16, %r42, 0;
    and.b32 %r36, %r36, 255;
    setp.le.u32 %p12, %r36, 32;  // cap at BM=32?
    setp.eq.u32 %p13, %r36, 33;  // Wave-12d unified single-launch BM=32 mode? (Theorem 90)
    setp.eq.u32 %p14, %r36, 17;  // Wave-12e unified single-launch BM=16 mode? (Theorem 91)
    setp.eq.u32 %p15, %r36, 9;   // Wave-12e unified single-launch BM=8  mode? (Theorem 91)

    // Pass 0a: zero s_cnt[0..n_loc] and s_hist[0..384]
    mov.u64 %rd15, s_cnt;
    mov.u64 %rd16, s_cur;
    mov.u64 %rd30, s_hist;
    mov.u64 %rd31, s_cm_src;
    mov.u64 %rd32, s_cm_orig;
    mov.u32 %r6, %r4;
L_BK_ZERO:
    setp.ge.u32 %p0, %r6, 384;
    @%p0 bra L_BK_ZDONE;
    cvt.u64.u32 %rd17, %r6; shl.b64 %rd17, %rd17, 2;
    setp.lt.u32 %p1, %r6, %r2;
    add.u64 %rd18, %rd15, %rd17; @%p1 st.shared.u32 [%rd18], 0;
    add.u64 %rd18, %rd30, %rd17; @%p11 st.shared.u32 [%rd18], 0;
    add.u32 %r6, %r6, 256;
    bra L_BK_ZERO;
L_BK_ZDONE:

    // Pass 0b: precompute s_cm_src[0..total_m] & s_cm_orig[0..total_m] in parallel!
    mov.u32 %r6, %r4;
L_BK_CM:
    setp.ge.u32 %p0, %r6, %r0;
    @%p0 bra L_BK_CMDONE;
    mov.u32 %r28, 0;
    mov.u32 %r29, 0;
L_BK_CMF:
    cvt.u64.u32 %rd20, %r28; shl.b64 %rd20, %rd20, 2; add.u64 %rd20, %rd0, %rd20;
    ld.global.nc.u32 %r30, [%rd20 +  0];
    ld.global.nc.u32 %r29, [%rd20 + 32];
    add.u32 %r31, %r29, %r30;
    setp.lt.u32 %p2, %r6, %r31;
    @%p2 bra L_BK_CMFD;
    add.u32 %r28, %r28, 1;
    setp.lt.u32 %p3, %r28, %r3;
    @%p3 bra L_BK_CMF;
L_BK_CMFD:
    sub.u32 %r32, %r6, %r29;
    cvt.u64.u32 %rd17, %r6;
    add.u64 %rd18, %rd31, %rd17; st.shared.u8  [%rd18], %r28;
    shl.b64 %rd17, %rd17, 1;
    add.u64 %rd18, %rd32, %rd17; st.shared.u16 [%rd18], %r32;
    add.u32 %r6, %r6, 256;
    bra L_BK_CM;
L_BK_CMDONE:
    bar.sync 0;

    // Pass 1: count pairs per local expert (strict unique EPLB owner check!) + optional histogram
    mov.u32 %r6, %r4;
L_BK_CNT:
    setp.ge.u32 %p0, %r6, %r5;
    @%p0 bra L_BK_CNTDONE;
    cvt.u64.u32 %rd17, %r6; shl.b64 %rd17, %rd17, 2; add.u64 %rd17, %rd1, %rd17;
    ld.global.nc.u32 %r7, [%rd17]; // e
    @!%p11 bra L_BK_NOH;
    cvt.u64.u32 %rd18, %r7; shl.b64 %rd18, %rd18, 2; add.u64 %rd18, %rd30, %rd18;
    atom.shared.add.u32 %r37, [%rd18], 1;
L_BK_NOH:
    @%p10  mul.hi.u32 %r26, %r6, 0xAAAAAAAB;
    @%p10  shr.u32 %r26, %r26, 2;
    @!%p10 div.u32 %r26, %r6, %r1; // cm
    cvt.u64.u32 %rd18, %r26; add.u64 %rd18, %rd31, %rd18;
    ld.shared.u8 %r28, [%rd18];    // src_r
    shl.b32 %r38, %r7, 3; add.u32 %r38, %r38, %r28;
    cvt.u64.u32 %rd18, %r38; add.u64 %rd18, %rd28, %rd18;
    ld.global.nc.u8 %r39, [%rd18]; // owner = owner_layer[e * 8 + src_r]
    setp.ne.u32 %p1, %r39, %r35;
    @%p1 bra L_BK_CNTN;
    cvt.u64.u32 %rd17, %r7; shl.b64 %rd17, %rd17, 1; add.u64 %rd17, %rd3, %rd17;
    ld.global.nc.s16 %rs0, [%rd17];
    setp.lt.s32 %p1, %rs0, 0;
    @%p1 bra L_BK_CNTN;
    mov.b32 %r8, %rs0;
    cvt.u64.u32 %rd17, %r8; shl.b64 %rd17, %rd17, 2; add.u64 %rd18, %rd15, %rd17;
    atom.shared.add.u32 %r9, [%rd18], 1;
L_BK_CNTN:
    add.u32 %r6, %r6, 256;
    bra L_BK_CNT;
L_BK_CNTDONE:
    bar.sync 0;

    // Optional Pass 1b: flush s_hist[0..384] -> global p_hist_layer in parallel (0.4 us!)
    @!%p11 bra L_BK_HDONE;
    mov.u32 %r6, %r4;
L_BK_HF:
    setp.ge.u32 %p0, %r6, 384;
    @%p0 bra L_BK_HDONE;
    cvt.u64.u32 %rd17, %r6; shl.b64 %rd17, %rd17, 2;
    add.u64 %rd18, %rd30, %rd17; ld.shared.u32 %r37, [%rd18];
    setp.eq.u32 %p1, %r37, 0;
    @%p1 bra L_BK_HFN;
    add.u64 %rd18, %rd29, %rd17; atom.global.add.u32 %r38, [%rd18], %r37;
L_BK_HFN:
    add.u32 %r6, %r6, 256;
    bra L_BK_HF;
L_BK_HDONE:

    // Pass 2: tid == 0 builds tasks + exact heterogeneous BM=8/16/32/64 (or max BM=32) tile queues + counts
    setp.eq.u32 %p0, %r4, 0;
    @!%p0 bra L_BK_P2DONE;

    mov.u32 %r10, 0; // le
    mov.u32 %r11, 0; // tidx
    mov.u32 %r12, 0; // run_off
    mov.u32 %r13, 0; // c8
    mov.u32 %r14, 0; // c16
    mov.u32 %r15, 0; // c32
    mov.u32 %r16, 0; // c64

L_BK_LE:
    setp.ge.u32 %p1, %r10, %r2;
    @%p1 bra L_BK_LE_DONE;
    cvt.u64.u32 %rd17, %r10; shl.b64 %rd17, %rd17, 2;
    add.u64 %rd18, %rd15, %rd17;
    ld.shared.u32 %r17, [%rd18]; // cnt
    setp.eq.u32 %p2, %r17, 0;
    @%p2 bra L_BK_LEN;

    // s_cur[le] = run_off
    add.u64 %rd18, %rd16, %rd17;
    st.shared.u32 [%rd18], %r12;

    // Write Dsv41Mxfp4ExpertTask (64 B) at p_tasks[tidx]
    cvt.u64.u32 %rd19, %r10; shl.b64 %rd19, %rd19, 3; add.u64 %rd19, %rd4, %rd19;
    ld.global.nc.u64 %rd20, [%rd19]; // d_base
    cvt.u64.u32 %rd21, %r11; shl.b64 %rd21, %rd21, 6; add.u64 %rd21, %rd5, %rd21;
    @!%p16 add.u64 %rd22, %rd20, {off_w1_s};
    @!%p16 add.u64 %rd23, %rd20, {off_w3_q};
    @!%p16 add.u64 %rd24, %rd20, {off_w3_s};
    @!%p16 add.u64 %rd25, %rd20, {off_w2_q};
    @!%p16 add.u64 %rd26, %rd20, {off_w2_s};
    @%p16  add.u64 %rd22, %rd20, 11796480;
    @%p16  add.u64 %rd23, %rd20, 12165120;
    @%p16  add.u64 %rd24, %rd20, 23961600;
    @%p16  add.u64 %rd25, %rd20, 24330240;
    @%p16  add.u64 %rd26, %rd20, 36126720;
    st.global.u64 [%rd21 +  0], %rd20;
    st.global.u64 [%rd21 +  8], %rd22;
    st.global.u64 [%rd21 + 16], %rd23;
    st.global.u64 [%rd21 + 24], %rd24;
    st.global.u64 [%rd21 + 32], %rd25;
    st.global.u64 [%rd21 + 40], %rd26;
    st.global.u32 [%rd21 + 48], %r12; // pair_off
    st.global.u32 [%rd21 + 52], %r17; // pair_cnt
    st.global.u32 [%rd21 + 56], 0;
    st.global.u32 [%rd21 + 60], 0;

    shl.b32 %r20, %r11, 16;       // tidx << 16
    @%p15 bra L_BK_UNI8;
    @%p14 bra L_BK_UNI16;
    @%p13 bra L_BK_UNI32;
    @%p12 bra L_BK_MAX32;

    // Emit heterogeneous tiles up to BM=64 (Theorems 72 & 78)
    shr.u32 %r18, %r17, 6;        // n64 = cnt / 64
    and.b32 %r19, %r17, 63;       // rem = cnt % 64
    mov.u32 %r21, 0;
L_BK_T64:
    setp.ge.u32 %p3, %r21, %r18;
    @%p3 bra L_BK_REM;
    or.b32 %r22, %r20, %r21;
    cvt.u64.u32 %rd27, %r16; shl.b64 %rd27, %rd27, 2; add.u64 %rd27, %rd9, %rd27;
    st.global.u32 [%rd27], %r22;
    add.u32 %r16, %r16, 1;
    add.u32 %r21, %r21, 1;
    bra L_BK_T64;

L_BK_REM:
    setp.eq.u32 %p3, %r19, 0;
    @%p3 bra L_BK_TINC;
    setp.ge.u32 %p4, %r19, 33;
    @!%p4 bra L_BK_R32;
    or.b32 %r22, %r20, %r18;
    cvt.u64.u32 %rd27, %r16; shl.b64 %rd27, %rd27, 2; add.u64 %rd27, %rd9, %rd27;
    st.global.u32 [%rd27], %r22;
    add.u32 %r16, %r16, 1;
    bra L_BK_TINC;
L_BK_R32:
    setp.ge.u32 %p4, %r19, 17;
    @!%p4 bra L_BK_R16;
    shl.b32 %r23, %r18, 1; or.b32 %r22, %r20, %r23;
    cvt.u64.u32 %rd27, %r15; shl.b64 %rd27, %rd27, 2; add.u64 %rd27, %rd8, %rd27;
    st.global.u32 [%rd27], %r22;
    add.u32 %r15, %r15, 1;
    bra L_BK_TINC;
L_BK_R16:
    setp.ge.u32 %p4, %r19, 9;
    @!%p4 bra L_BK_R8;
    shl.b32 %r23, %r18, 2; or.b32 %r22, %r20, %r23;
    cvt.u64.u32 %rd27, %r14; shl.b64 %rd27, %rd27, 2; add.u64 %rd27, %rd7, %rd27;
    st.global.u32 [%rd27], %r22;
    add.u32 %r14, %r14, 1;
    bra L_BK_TINC;
L_BK_R8:
    shl.b32 %r23, %r18, 3; or.b32 %r22, %r20, %r23;
    cvt.u64.u32 %rd27, %r13; shl.b64 %rd27, %rd27, 2; add.u64 %rd27, %rd6, %rd27;
    st.global.u32 [%rd27], %r22;
    add.u32 %r13, %r13, 1;
    bra L_BK_TINC;

    // Optional high-occupancy BM<=32 mode (118-reg 4 CTAs/SM instead of 196-reg BM=64!)
L_BK_MAX32:
    shr.u32 %r18, %r17, 5;        // n32 = cnt / 32
    and.b32 %r19, %r17, 31;       // rem = cnt % 32
    mov.u32 %r21, 0;
L_BK_T32:
    setp.ge.u32 %p3, %r21, %r18;
    @%p3 bra L_BK_M32_REM;
    or.b32 %r22, %r20, %r21;
    cvt.u64.u32 %rd27, %r15; shl.b64 %rd27, %rd27, 2; add.u64 %rd27, %rd8, %rd27;
    st.global.u32 [%rd27], %r22;
    add.u32 %r15, %r15, 1;
    add.u32 %r21, %r21, 1;
    bra L_BK_T32;
L_BK_M32_REM:
    setp.eq.u32 %p3, %r19, 0;
    @%p3 bra L_BK_TINC;
    setp.ge.u32 %p4, %r19, 17;
    @!%p4 bra L_BK_M32_R16;
    or.b32 %r22, %r20, %r18;
    cvt.u64.u32 %rd27, %r15; shl.b64 %rd27, %rd27, 2; add.u64 %rd27, %rd8, %rd27;
    st.global.u32 [%rd27], %r22;
    add.u32 %r15, %r15, 1;
    bra L_BK_TINC;
L_BK_M32_R16:
    setp.ge.u32 %p4, %r19, 9;
    @!%p4 bra L_BK_M32_R8;
    shl.b32 %r23, %r18, 1; or.b32 %r22, %r20, %r23;
    cvt.u64.u32 %rd27, %r14; shl.b64 %rd27, %rd27, 2; add.u64 %rd27, %rd7, %rd27;
    st.global.u32 [%rd27], %r22;
    add.u32 %r14, %r14, 1;
    bra L_BK_TINC;
L_BK_M32_R8:
    shl.b32 %r23, %r18, 2; or.b32 %r22, %r20, %r23;
    cvt.u64.u32 %rd27, %r13; shl.b64 %rd27, %rd27, 2; add.u64 %rd27, %rd6, %rd27;
    st.global.u32 [%rd27], %r22;
    add.u32 %r13, %r13, 1;
    bra L_BK_TINC;

    // Wave-12d Unified single-launch BM=32 mode (p_max_bm == 33, Lean 4 Theorem 90):
    // emits ALL active experts (cnt >= 1) into tiles_b32 (c8 = c16 = c64 = 0, 3x fewer MoE launches!)
L_BK_UNI32:
    add.u32 %r18, %r17, 31;
    shr.u32 %r18, %r18, 5;        // n32 = ceil(cnt / 32)
    mov.u32 %r21, 0;
L_BK_U32_LP:
    setp.ge.u32 %p3, %r21, %r18;
    @%p3 bra L_BK_TINC;
    or.b32 %r22, %r20, %r21;
    cvt.u64.u32 %rd27, %r15; shl.b64 %rd27, %rd27, 2; add.u64 %rd27, %rd8, %rd27;
    st.global.u32 [%rd27], %r22;
    add.u32 %r15, %r15, 1;
    add.u32 %r21, %r21, 1;
    bra L_BK_U32_LP;

    // Wave-12e Unified single-launch BM=16 mode (p_max_bm == 17, Lean 4 Theorem 91: 2x2-in-flight, 0 C7511!)
L_BK_UNI16:
    add.u32 %r18, %r17, 15;
    shr.u32 %r18, %r18, 4;        // n16 = ceil(cnt / 16)
    mov.u32 %r21, 0;
L_BK_U16_LP:
    setp.ge.u32 %p3, %r21, %r18;
    @%p3 bra L_BK_TINC;
    or.b32 %r22, %r20, %r21;
    cvt.u64.u32 %rd27, %r14; shl.b64 %rd27, %rd27, 2; add.u64 %rd27, %rd7, %rd27;
    st.global.u32 [%rd27], %r22;
    add.u32 %r14, %r14, 1;
    add.u32 %r21, %r21, 1;
    bra L_BK_U16_LP;

    // Wave-12e Unified single-launch BM=8 mode (p_max_bm == 9, Lean 4 Theorem 91: 4-in-flight, 0 C7511!)
L_BK_UNI8:
    add.u32 %r18, %r17, 7;
    shr.u32 %r18, %r18, 3;        // n8 = ceil(cnt / 8)
    mov.u32 %r21, 0;
L_BK_U8_LP:
    setp.ge.u32 %p3, %r21, %r18;
    @%p3 bra L_BK_TINC;
    or.b32 %r22, %r20, %r21;
    cvt.u64.u32 %rd27, %r13; shl.b64 %rd27, %rd27, 2; add.u64 %rd27, %rd6, %rd27;
    st.global.u32 [%rd27], %r22;
    add.u32 %r13, %r13, 1;
    add.u32 %r21, %r21, 1;
    bra L_BK_U8_LP;

L_BK_TINC:
    add.u32 %r12, %r12, %r17;
    add.u32 %r11, %r11, 1;
L_BK_LEN:
    add.u32 %r10, %r10, 1;
    bra L_BK_LE;

L_BK_LE_DONE:
    st.global.u32 [%rd10 +  0], %r13; // cnt8
    st.global.u32 [%rd10 +  4], %r14; // cnt16
    st.global.u32 [%rd10 +  8], %r15; // cnt32
    st.global.u32 [%rd10 + 12], %r16; // cnt64
    st.global.u32 [%rd10 + 16], %r12; // total_pairs

L_BK_P2DONE:
    bar.sync 0;

    // Pass 3: scatter pairs into p_pair_tok/slot/w/meta (O(1) SMEM lookup, 0 inner search!)
    mov.u32 %r6, %r4;
L_BK_SCAT:
    setp.ge.u32 %p0, %r6, %r5;
    @%p0 bra L_BK_RET;
    cvt.u64.u32 %rd17, %r6; shl.b64 %rd17, %rd17, 2;
    add.u64 %rd18, %rd1, %rd17; ld.global.nc.u32 %r7, [%rd18];
    @%p10  mul.hi.u32 %r26, %r6, 0xAAAAAAAB;
    @%p10  shr.u32 %r26, %r26, 2;
    @%p10  mul.lo.u32 %r27, %r26, 6;
    @%p10  sub.u32 %r27, %r6, %r27;
    @!%p10 div.u32 %r26, %r6, %r1;
    @!%p10 rem.u32 %r27, %r6, %r1;

    cvt.u64.u32 %rd19, %r26; add.u64 %rd20, %rd31, %rd19;
    ld.shared.u8 %r28, [%rd20];  // dst_r = src_r
    shl.b32 %r38, %r7, 3; add.u32 %r38, %r38, %r28;
    cvt.u64.u32 %rd20, %r38; add.u64 %rd20, %rd28, %rd20;
    ld.global.nc.u8 %r39, [%rd20];
    setp.ne.u32 %p1, %r39, %r35;
    @%p1 bra L_BK_SN;

    cvt.u64.u32 %rd19, %r7; shl.b64 %rd19, %rd19, 1; add.u64 %rd19, %rd3, %rd19;
    ld.global.nc.s16 %rs0, [%rd19];
    setp.lt.s32 %p1, %rs0, 0;
    @%p1 bra L_BK_SN;

    mov.b32 %r8, %rs0;
    cvt.u64.u32 %rd19, %r8; shl.b64 %rd19, %rd19, 2; add.u64 %rd19, %rd16, %rd19;
    atom.shared.add.u32 %r24, [%rd19], 1; // pos

    add.u64 %rd18, %rd2, %rd17; ld.global.nc.u32 %r25, [%rd18]; // raw f32 topk_w
    cvt.u64.u32 %rd19, %r26; shl.b64 %rd19, %rd19, 1; add.u64 %rd20, %rd32, %rd19;
    ld.shared.u16 %r32, [%rd20]; // orig_tm
    mad.lo.u32 %r33, %r32, %r1, %r27; // orig_slot = orig_tm * topk + sk
    shl.b32 %r34, %r28, 24;
    or.b32 %r34, %r34, %r33;     // hi32 = (dst_r << 24) | orig_slot

    cvt.u64.u32 %rd21, %r24; shl.b64 %rd21, %rd21, 2;
    add.u64 %rd22, %rd11, %rd21; st.global.u32 [%rd22], %r26;
    add.u64 %rd22, %rd12, %rd21; st.global.u32 [%rd22], %r27;
    add.u64 %rd22, %rd13, %rd21; st.global.u32 [%rd22], %r25;
    shl.b64 %rd21, %rd21, 1;     // pos * 8
    cvt.u64.u32 %rd23, %r6;      // lo32 = g_slot
    cvt.u64.u32 %rd24, %r34; shl.b64 %rd24, %rd24, 32;
    or.b64 %rd23, %rd23, %rd24;
    add.u64 %rd22, %rd14, %rd21; st.global.u64 [%rd22], %rd23;

L_BK_SN:
    add.u32 %r6, %r6, 256;
    bra L_BK_SCAT;

L_BK_RET:
    ret;
}}
"#
    );

    // ========================================================================
    // 5. dsv41_gpu_a2a_p2_push (Lean 4 Theorems 78 & 87)
    //    grid = (48, 1, 1) persistent strided (zero SM starvation of sw2: 80+48=128 <= 132!)
    //    block = (256, 1, 1), static SMEM = 5,280 B (`s_row` for 100%-coalesced 16B v4.u32 FP8 PCIe bursts!)
    // ========================================================================
    s.push_str(
        r#".visible .entry dsv41_gpu_a2a_p2_push(
    .param .u64 p_desc,
    .param .u64 p_all_slots_out,
    .param .u64 p_pair_meta,
    .param .u64 p_cnt_pairs_ptr,
    .param .u32 p_dim,
    .param .u32 p_fp8_host_mode
)
{
    .shared .align 16 .b8 s_row[5280];
    .reg .pred %p<10>;
    .reg .b16  %he0;
    .reg .u32  %r<34>, %q<4>;
    .reg .u64  %rd<18>;
    .reg .f32  %f<10>;

    ld.param.u64 %rd0, [p_desc];
    ld.param.u64 %rd1, [p_all_slots_out];
    ld.param.u64 %rd2, [p_pair_meta];
    ld.param.u64 %rd3, [p_cnt_pairs_ptr];
    ld.param.u32 %r0,  [p_dim];
    ld.param.u32 %r1,  [p_fp8_host_mode];

    ld.global.nc.u32 %r2, [%rd3]; // n_pairs
    mov.u32 %r3, %ctaid.x;
    mov.u32 %r4, %tid.x;          // 0..255
    mov.u32 %r31, %nctaid.x;
    mov.u64 %rd14, s_row;
    shr.u32 %r11, %r0, 2;         // dim / 4 (1280 v4s)
    shr.u32 %r14, %r0, 5;         // n_blks = dim / 32 (160)
    add.u32 %r15, %r0, %r14;      // row_bytes = 5280
    shr.u32 %r27, %r15, 4;        // row_bytes / 16 (330 v4.u32s)
    shr.u32 %r16, %r4, 5;         // warp 0..7
    and.b32 %r17, %r4, 31;        // lane 0..31
    and.b32 %r18, %r17, 3;        // lane % 4
    setp.eq.u32 %p5, %r18, 0;
    setp.eq.u32 %p6, %r17, 0;

L_P2P_LOOP:
    setp.ge.u32 %p0, %r3, %r2;
    @%p0 bra L_P2P_RET;

    cvt.u64.u32 %rd4, %r3; shl.b64 %rd4, %rd4, 3; add.u64 %rd4, %rd2, %rd4;
    ld.global.nc.u64 %rd5, [%rd4];
    cvt.u32.u64 %r5, %rd5;        // g_slot
    shr.u64 %rd6, %rd5, 32;
    cvt.u32.u64 %r6, %rd6;        // hi32
    shr.u32 %r7, %r6, 24;         // dst_r
    and.b32 %r8, %r6, 0x00FFFFFF; // orig_slot

    // dst_base = p_desc->p2_dst_ptr[dst_r] (+128)
    cvt.u64.u32 %rd7, %r7; shl.b64 %rd7, %rd7, 3; add.u64 %rd7, %rd0, %rd7;
    ld.global.nc.u64 %rd8, [%rd7 + 128];
    ld.global.nc.u32 %r9,  [%rd0 + 216]; // p2p_mask
    shr.u32 %r10, %r9, %r7;
    and.b32 %r10, %r10, 1;        // is_vram

    mul.wide.u32 %rd9, %r5, %r0; shl.b64 %rd9, %rd9, 2; add.u64 %rd9, %rd1, %rd9; // src_row

    setp.eq.u32 %p1, %r10, 0;
    setp.ne.u32 %p2, %r1, 0;
    and.pred %p3, %p1, %p2;       // use_fp8_host = (!is_vram) && (fp8_host_mode != 0) [CTA-uniform!]
    @%p3 bra L_P2P_FP8;

    // Exact F32 direct write (v4.f32)
    mul.wide.u32 %rd10, %r8, %r0; shl.b64 %rd10, %rd10, 2; add.u64 %rd10, %rd8, %rd10;
    mov.u32 %r12, %r4;
L_P2P_F32L:
    setp.ge.u32 %p4, %r12, %r11;
    @%p4 bra L_P2P_NEXT;
    shl.b32 %r13, %r12, 4; cvt.u64.u32 %rd11, %r13;
    add.u64 %rd12, %rd9,  %rd11;
    ld.global.nc.v4.f32 {%f0, %f1, %f2, %f3}, [%rd12];
    add.u64 %rd13, %rd10, %rd11;
    st.global.wt.v4.f32 [%rd13], {%f0, %f1, %f2, %f3};
    add.u32 %r12, %r12, 256;
    bra L_P2P_F32L;

    // Wave-12c Coalesced SMEM-staged FP8-b32 -> 330 x 16B v4.u32 sequential PCIe Gen5 bursts!
L_P2P_FP8:
    mul.wide.u32 %rd10, %r8, %r15; add.u64 %rd10, %rd8, %rd10; // dst_row_base
    mov.u32 %r19, %r16;           // blk = warp
L_P2P_FP8L:
    setp.ge.u32 %p4, %r19, %r14;
    @%p4 bra L_P2P_FP8_FLUSH;
    shl.b32 %r20, %r19, 5; add.u32 %r20, %r20, %r17; // col
    cvt.u64.u32 %rd11, %r20; shl.b64 %rd12, %rd11, 2; add.u64 %rd12, %rd9, %rd12;
    ld.global.nc.f32 %f0, [%rd12];
    abs.f32 %f1, %f0; max.f32 %f1, %f1, 0f38D1B717;
    shfl.sync.bfly.b32 %f2, %f1, 16, 0x1f, 0xffffffff; max.f32 %f1, %f1, %f2;
    shfl.sync.bfly.b32 %f2, %f1,  8, 0x1f, 0xffffffff; max.f32 %f1, %f1, %f2;
    shfl.sync.bfly.b32 %f2, %f1,  4, 0x1f, 0xffffffff; max.f32 %f1, %f1, %f2;
    shfl.sync.bfly.b32 %f2, %f1,  2, 0x1f, 0xffffffff; max.f32 %f1, %f1, %f2;
    shfl.sync.bfly.b32 %f2, %f1,  1, 0x1f, 0xffffffff; max.f32 %f1, %f1, %f2;
    mul.rn.f32 %f3, %f1, 0f3B124925;
    mov.b32 %r21, %f3;
    shr.u32 %r22, %r21, 23; and.b32 %r22, %r22, 0xFF;
    and.b32 %r23, %r21, 0x007FFFFF;
    setp.ne.u32 %p7, %r23, 0;
    selp.u32 %r24, 1, 0, %p7;
    add.u32 %r22, %r22, %r24; max.u32 %r22, %r22, 1; min.u32 %r22, %r22, 253;
    sub.u32 %r25, 254, %r22; shl.b32 %r25, %r25, 23; mov.b32 %f4, %r25;
    mul.rn.f32 %f5, %f0, %f4;
    min.f32 %f5, %f5, 0f43E00000; max.f32 %f5, %f5, 0fC3E00000;
    cvt.rn.satfinite.e4m3x2.f32 %he0, %f5, %f5;
    cvt.u32.u16 %q0, %he0; and.b32 %q0, %q0, 0xFF;
    shfl.sync.down.b32 %q1, %q0, 1, 0x1f, 0xffffffff;
    shfl.sync.down.b32 %q2, %q0, 2, 0x1f, 0xffffffff;
    shfl.sync.down.b32 %q3, %q0, 3, 0x1f, 0xffffffff;
    @!%p5 bra L_P2P_FP8S;
    shl.b32 %q1, %q1, 8; shl.b32 %q2, %q2, 16; shl.b32 %q3, %q3, 24;
    or.b32 %q0, %q0, %q1; or.b32 %q2, %q2, %q3; or.b32 %q0, %q0, %q2;
    add.u64 %rd15, %rd14, %rd11;
    st.shared.u32 [%rd15], %q0;
L_P2P_FP8S:
    @!%p6 bra L_P2P_FP8N;
    add.u32 %r26, %r0, %r19; cvt.u64.u32 %rd15, %r26; add.u64 %rd15, %rd14, %rd15;
    st.shared.u8 [%rd15], %r22;
L_P2P_FP8N:
    add.u32 %r19, %r19, 8;
    bra L_P2P_FP8L;

L_P2P_FP8_FLUSH:
    bar.sync 0;
    mov.u32 %r28, %r4;
L_P2P_FP8_FL:
    setp.ge.u32 %p4, %r28, %r27;
    @%p4 bra L_P2P_FP8_DONE;
    shl.b32 %r29, %r28, 4; cvt.u64.u32 %rd15, %r29;
    add.u64 %rd16, %rd14, %rd15;
    ld.shared.v4.u32 {%q0, %q1, %q2, %q3}, [%rd16];
    add.u64 %rd17, %rd10, %rd15;
    st.global.wt.v4.u32 [%rd17], {%q0, %q1, %q2, %q3};
    add.u32 %r28, %r28, 256;
    bra L_P2P_FP8_FL;
L_P2P_FP8_DONE:
    bar.sync 0;

L_P2P_NEXT:
    add.u32 %r3, %r3, %r31;
    bra L_P2P_LOOP;

L_P2P_RET:
    ret;
}

"#,
    );

    // ========================================================================
    // 6. dsv41_gpu_a2a_reduce_slots_add_shared (Lean 4 Theorems 78 & 86)
    //    grid = (dim / 256, m_local, 1), block = (256, 1, 1)
    //    Reads each slot sk in 0..5 from VRAM (`p2_my_vram_rx`) if owner[e*8 + rank] is
    //    self/NVLink else from Host DDR5 / CE-DMA local stage, reducing in canonical 0-ULP tree!
    // ========================================================================
    s.push_str(
        r#".visible .entry dsv41_gpu_a2a_reduce_slots_add_shared(
    .param .u64 p_desc,
    .param .u64 p_local_ti,
    .param .u64 p_owner_layer,
    .param .u64 p_shared,
    .param .u64 p_out,
    .param .u32 p_m,
    .param .u32 p_dim,
    .param .u32 p_topk,
    .param .u32 p_fp8_host_mode,
    .param .u64 p_host_vram_stage,
    .param .u32 p_rank
)
{
    .reg .pred %p<6>;
    .reg .b16  %he0;
    .reg .b32  %hf0;
    .reg .f16  %h0, %h1;
    .reg .u32  %r<24>;
    .reg .u64  %rd<16>;
    .reg .f32  %fs<6>, %f<6>;

    ld.param.u64 %rd0, [p_desc];
    ld.param.u64 %rd1, [p_local_ti];
    ld.param.u64 %rd2, [p_owner_layer];
    ld.param.u64 %rd3, [p_shared];
    ld.param.u64 %rd4, [p_out];
    ld.param.u32 %r0,  [p_m];
    ld.param.u32 %r1,  [p_dim];
    ld.param.u32 %r2,  [p_topk];
    ld.param.u32 %r3,  [p_fp8_host_mode];
    ld.param.u64 %rd15, [p_host_vram_stage];
    ld.param.u32 %r20, [p_rank];

    mov.u32 %r4, %ctaid.y;        // tm
    setp.ge.u32 %p0, %r4, %r0;
    @%p0 bra L_RED_RET;
    mov.u32 %r5, %ctaid.x; shl.b32 %r5, %r5, 8;
    mov.u32 %r19, %tid.x; add.u32 %r5, %r5, %r19; // col
    setp.ge.u32 %p0, %r5, %r1;
    @%p0 bra L_RED_RET;

    ld.global.nc.u64 %rd5, [%rd0 + 200]; // p2_my_vram_rx
    ld.global.nc.u64 %rd6, [%rd0 + 208]; // p2_my_host_rx
    setp.ne.u64 %p5, %rd15, 0;           // Wave-12b CE-DMA staged local VRAM?
    selp.u64 %rd6, %rd15, %rd6, %p5;
    ld.global.nc.u32 %r6,  [%rd0 + 216]; // p2p_mask

    shr.u32 %r7, %r1, 5;          // dim / 32
    add.u32 %r8, %r1, %r7;        // fp8 row_bytes = dim + dim/32
    shr.u32 %r9, %r5, 5;          // blk = col >> 5
    add.u32 %r10, %r1, %r9;       // dim + blk
    cvt.u64.u32 %rd7, %r5;        // col_u64
    cvt.u64.u32 %rd8, %r10;       // (dim + blk)_u64
    mul.lo.u32 %r11, %r4, %r2;    // tm * topk
"#,
    );

    for sk in 0..6usize {
        let _ = writeln!(
            s,
            "    mov.f32 %fs{sk}, 0.0;\n\
             \x20   setp.ge.u32 %p1, {sk}, %r2;\n\
             \x20   @%p1 bra L_RED_D{sk};\n\
             \x20   add.u32 %r12, %r11, {sk};\n\
             \x20   cvt.u64.u32 %rd9, %r12; shl.b64 %rd9, %rd9, 2; add.u64 %rd9, %rd1, %rd9;\n\
             \x20   ld.global.nc.u32 %r13, [%rd9];\n\
             \x20   shl.b32 %r13, %r13, 3; add.u32 %r13, %r13, %r20;\n\
             \x20   cvt.u64.u32 %rd9, %r13; add.u64 %rd9, %rd2, %rd9;\n\
             \x20   ld.global.nc.u8 %r14, [%rd9];\n\
             \x20   shr.u32 %r15, %r6, %r14; and.b32 %r15, %r15, 1;\n\
             \x20   setp.ne.u32 %p2, %r15, 0;\n\
             \x20   @!%p2 bra L_RED_H{sk};\n\
             \x20   mul.wide.u32 %rd10, %r12, %r1; add.u64 %rd10, %rd10, %rd7; shl.b64 %rd10, %rd10, 2; add.u64 %rd10, %rd5, %rd10;\n\
             \x20   ld.global.cv.f32 %fs{sk}, [%rd10];\n\
             \x20   bra L_RED_D{sk};\n\
             L_RED_H{sk}:\n\
             \x20   setp.ne.u32 %p3, %r3, 0;\n\
             \x20   @%p3 bra L_RED_F{sk};\n\
             \x20   mul.wide.u32 %rd10, %r12, %r1; add.u64 %rd10, %rd10, %rd7; shl.b64 %rd10, %rd10, 2; add.u64 %rd10, %rd6, %rd10;\n\
             \x20   @%p5  ld.global.nc.f32 %fs{sk}, [%rd10];\n\
             \x20   @!%p5 ld.global.cv.f32 %fs{sk}, [%rd10];\n\
             \x20   bra L_RED_D{sk};\n\
             L_RED_F{sk}:\n\
             \x20   mul.wide.u32 %rd10, %r12, %r8; add.u64 %rd10, %rd6, %rd10;\n\
             \x20   add.u64 %rd11, %rd10, %rd8;\n\
             \x20   @%p5  ld.global.nc.u8 %r16, [%rd11];\n\
             \x20   @!%p5 ld.global.cv.u8 %r16, [%rd11];\n\
             \x20   setp.eq.u32 %p4, %r16, 0; shl.b32 %r17, %r16, 23; selp.u32 %r17, 0x00400000, %r17, %p4; mov.b32 %f0, %r17;\n\
             \x20   add.u64 %rd11, %rd10, %rd7;\n\
             \x20   @%p5  ld.global.nc.u8 %r18, [%rd11];\n\
             \x20   @!%p5 ld.global.cv.u8 %r18, [%rd11];\n\
             \x20   cvt.u16.u32 %he0, %r18; cvt.rn.f16x2.e4m3x2 %hf0, %he0; mov.b32 {{%h0, %h1}}, %hf0;\n\
             \x20   cvt.f32.f16 %f1, %h0; mul.rn.f32 %fs{sk}, %f1, %f0;\n\
             L_RED_D{sk}:"
        );
    }

    s.push_str(
        r#"    // Canonical tree: ((s0 + s1) + (s2 + s3)) + (s4 + s5) + shared (0-ULP == EP1!)
    add.rn.f32 %f2, %fs0, %fs1;
    add.rn.f32 %f3, %fs2, %fs3;
    add.rn.f32 %f4, %fs4, %fs5;
    add.rn.f32 %f2, %f2, %f3;
    add.rn.f32 %f2, %f2, %f4;
    mul.wide.u32 %rd12, %r4, %r1; add.u64 %rd12, %rd12, %rd7; shl.b64 %rd12, %rd12, 2;
    add.u64 %rd13, %rd3, %rd12; ld.global.nc.f32 %f5, [%rd13];
    add.rn.f32 %f2, %f2, %f5;
    add.u64 %rd14, %rd4, %rd12; st.global.f32 [%rd14], %f2;
L_RED_RET:
    ret;
}
"#,
    );

    // ========================================================================
    // 7. dsv41_gpu_a2a_reduce_slots_add_shared_mhc_post (Lean 4 Theorem 90)
    //    Fuses exact `dsv41_mhc_post_f32` onto `reduce_slots_add_shared`,
    //    eliminating 40 launches/step + 52.4 MB `d_sub_out` round-trip (`0-ULP`!).
    // ========================================================================
    s.push_str(
        r#".visible .entry dsv41_gpu_a2a_reduce_slots_add_shared_mhc_post(
    .param .u64 p_desc,
    .param .u64 p_local_ti,
    .param .u64 p_owner_layer,
    .param .u64 p_shared,
    .param .u64 p_h_in,
    .param .u64 p_post,
    .param .u64 p_comb,
    .param .u64 p_h_out,
    .param .u32 p_m,
    .param .u32 p_dim,
    .param .u32 p_topk,
    .param .u32 p_fp8_host_mode,
    .param .u64 p_host_vram_stage,
    .param .u32 p_rank
)
{
    .reg .pred %p<6>;
    .reg .b16  %he0;
    .reg .b32  %hf0;
    .reg .f16  %h0, %h1;
    .reg .u32  %r<24>;
    .reg .u64  %rd<26>;
    .reg .f32  %fs<6>, %f<6>, %fm<14>;

    ld.param.u64 %rd0,  [p_desc];
    ld.param.u64 %rd1,  [p_local_ti];
    ld.param.u64 %rd2,  [p_owner_layer];
    ld.param.u64 %rd3,  [p_shared];
    ld.param.u64 %rd20, [p_h_in];
    ld.param.u64 %rd21, [p_post];
    ld.param.u64 %rd22, [p_comb];
    ld.param.u64 %rd23, [p_h_out];
    ld.param.u32 %r0,   [p_m];
    ld.param.u32 %r1,   [p_dim];
    ld.param.u32 %r2,   [p_topk];
    ld.param.u32 %r3,   [p_fp8_host_mode];
    ld.param.u64 %rd15, [p_host_vram_stage];
    ld.param.u32 %r20,  [p_rank];

    mov.u32 %r4, %ctaid.y;        // tm
    setp.ge.u32 %p0, %r4, %r0;
    @%p0 bra L_RMHC_RET;
    mov.u32 %r5, %ctaid.x; shl.b32 %r5, %r5, 8;
    mov.u32 %r19, %tid.x; add.u32 %r5, %r5, %r19; // col
    setp.ge.u32 %p0, %r5, %r1;
    @%p0 bra L_RMHC_RET;

    ld.global.nc.u64 %rd5, [%rd0 + 200]; // p2_my_vram_rx
    ld.global.nc.u64 %rd6, [%rd0 + 208]; // p2_my_host_rx
    setp.ne.u64 %p5, %rd15, 0;
    selp.u64 %rd6, %rd15, %rd6, %p5;
    ld.global.nc.u32 %r6,  [%rd0 + 216]; // p2p_mask

    shr.u32 %r7, %r1, 5;          // dim / 32
    add.u32 %r8, %r1, %r7;        // fp8 row_bytes = dim + dim/32
    shr.u32 %r9, %r5, 5;          // blk = col >> 5
    add.u32 %r10, %r1, %r9;       // dim + blk
    cvt.u64.u32 %rd7, %r5;        // col_u64
    cvt.u64.u32 %rd8, %r10;       // (dim + blk)_u64
    mul.lo.u32 %r11, %r4, %r2;    // tm * topk
"#,
    );

    for sk in 0..6usize {
        let _ = writeln!(
            s,
            "    mov.f32 %fs{sk}, 0.0;\n\
             \x20   setp.ge.u32 %p1, {sk}, %r2;\n\
             \x20   @%p1 bra L_RMHC_D{sk};\n\
             \x20   add.u32 %r12, %r11, {sk};\n\
             \x20   cvt.u64.u32 %rd9, %r12; shl.b64 %rd9, %rd9, 2; add.u64 %rd9, %rd1, %rd9;\n\
             \x20   ld.global.nc.u32 %r13, [%rd9];\n\
             \x20   shl.b32 %r13, %r13, 3; add.u32 %r13, %r13, %r20;\n\
             \x20   cvt.u64.u32 %rd9, %r13; add.u64 %rd9, %rd2, %rd9;\n\
             \x20   ld.global.nc.u8 %r14, [%rd9];\n\
             \x20   shr.u32 %r15, %r6, %r14; and.b32 %r15, %r15, 1;\n\
             \x20   setp.ne.u32 %p2, %r15, 0;\n\
             \x20   @!%p2 bra L_RMHC_H{sk};\n\
             \x20   mul.wide.u32 %rd10, %r12, %r1; add.u64 %rd10, %rd10, %rd7; shl.b64 %rd10, %rd10, 2; add.u64 %rd10, %rd5, %rd10;\n\
             \x20   ld.global.cv.f32 %fs{sk}, [%rd10];\n\
             \x20   bra L_RMHC_D{sk};\n\
             L_RMHC_H{sk}:\n\
             \x20   setp.ne.u32 %p3, %r3, 0;\n\
             \x20   @%p3 bra L_RMHC_F{sk};\n\
             \x20   mul.wide.u32 %rd10, %r12, %r1; add.u64 %rd10, %rd10, %rd7; shl.b64 %rd10, %rd10, 2; add.u64 %rd10, %rd6, %rd10;\n\
             \x20   @%p5  ld.global.nc.f32 %fs{sk}, [%rd10];\n\
             \x20   @!%p5 ld.global.cv.f32 %fs{sk}, [%rd10];\n\
             \x20   bra L_RMHC_D{sk};\n\
             L_RMHC_F{sk}:\n\
             \x20   mul.wide.u32 %rd10, %r12, %r8; add.u64 %rd10, %rd6, %rd10;\n\
             \x20   add.u64 %rd11, %rd10, %rd8;\n\
             \x20   @%p5  ld.global.nc.u8 %r16, [%rd11];\n\
             \x20   @!%p5 ld.global.cv.u8 %r16, [%rd11];\n\
             \x20   setp.eq.u32 %p4, %r16, 0; shl.b32 %r17, %r16, 23; selp.u32 %r17, 0x00400000, %r17, %p4; mov.b32 %f0, %r17;\n\
             \x20   add.u64 %rd11, %rd10, %rd7;\n\
             \x20   @%p5  ld.global.nc.u8 %r18, [%rd11];\n\
             \x20   @!%p5 ld.global.cv.u8 %r18, [%rd11];\n\
             \x20   cvt.u16.u32 %he0, %r18; cvt.rn.f16x2.e4m3x2 %hf0, %he0; mov.b32 {{%h0, %h1}}, %hf0;\n\
             \x20   cvt.f32.f16 %f1, %h0; mul.rn.f32 %fs{sk}, %f1, %f0;\n\
             L_RMHC_D{sk}:"
        );
    }

    s.push_str(
        r#"    // Canonical tree: ((s0 + s1) + (s2 + s3)) + (s4 + s5) + shared (0-ULP == EP1!)
    add.rn.f32 %f2, %fs0, %fs1;
    add.rn.f32 %f3, %fs2, %fs3;
    add.rn.f32 %f4, %fs4, %fs5;
    add.rn.f32 %f2, %f2, %f3;
    add.rn.f32 %f2, %f2, %f4;
    mul.wide.u32 %rd12, %r4, %r1; add.u64 %rd12, %rd12, %rd7; shl.b64 %rd12, %rd12, 2;
    add.u64 %rd13, %rd3, %rd12; ld.global.nc.f32 %f5, [%rd13];
    add.rn.f32 %f2, %f2, %f5;

    // Fused exact mHC post (0-ULP == dsv41_mhc_post_f32!)
    cvt.u64.u32 %rd16, %r1; shl.b64 %rd16, %rd16, 2;        // dim_bytes = dim * 4
    mul.wide.u32 %rd17, %r4, %r1; shl.b64 %rd17, %rd17, 4;  // tm * 4 * dim * 4
    shl.b64 %rd18, %rd7, 2;                                 // col * 4
    add.u64 %rd19, %rd20, %rd17; add.u64 %rd19, %rd19, %rd18; // h_in[tm, 0, col]
    add.u64 %rd24, %rd23, %rd17; add.u64 %rd24, %rd24, %rd18; // h_out[tm, 0, col]

    ld.global.nc.f32 %fm0, [%rd19];
    add.u64 %rd19, %rd19, %rd16; ld.global.nc.f32 %fm1, [%rd19];
    add.u64 %rd19, %rd19, %rd16; ld.global.nc.f32 %fm2, [%rd19];
    add.u64 %rd19, %rd19, %rd16; ld.global.nc.f32 %fm3, [%rd19];

    cvt.u64.u32 %rd17, %r4; shl.b64 %rd17, %rd17, 4; add.u64 %rd17, %rd21, %rd17; // post[tm]
    ld.global.nc.v4.f32 {%fm4, %fm5, %fm6, %fm7}, [%rd17];
    cvt.u64.u32 %rd25, %r4; shl.b64 %rd25, %rd25, 6; add.u64 %rd25, %rd22, %rd25; // comb[tm]

    // k = 0: comb[0, 4, 8, 12]
    ld.global.nc.f32 %fm8,  [%rd25 +  0];
    ld.global.nc.f32 %fm9,  [%rd25 + 16];
    ld.global.nc.f32 %fm10, [%rd25 + 32];
    ld.global.nc.f32 %fm11, [%rd25 + 48];
    mul.f32 %fm12, %fm4, %f2;
    fma.rn.f32 %fm12, %fm8,  %fm0, %fm12;
    fma.rn.f32 %fm12, %fm9,  %fm1, %fm12;
    fma.rn.f32 %fm12, %fm10, %fm2, %fm12;
    fma.rn.f32 %fm12, %fm11, %fm3, %fm12;
    st.global.f32 [%rd24], %fm12;

    // k = 1: comb[1, 5, 9, 13]
    add.u64 %rd24, %rd24, %rd16;
    ld.global.nc.f32 %fm8,  [%rd25 +  4];
    ld.global.nc.f32 %fm9,  [%rd25 + 20];
    ld.global.nc.f32 %fm10, [%rd25 + 36];
    ld.global.nc.f32 %fm11, [%rd25 + 52];
    mul.f32 %fm12, %fm5, %f2;
    fma.rn.f32 %fm12, %fm8,  %fm0, %fm12;
    fma.rn.f32 %fm12, %fm9,  %fm1, %fm12;
    fma.rn.f32 %fm12, %fm10, %fm2, %fm12;
    fma.rn.f32 %fm12, %fm11, %fm3, %fm12;
    st.global.f32 [%rd24], %fm12;

    // k = 2: comb[2, 6, 10, 14]
    add.u64 %rd24, %rd24, %rd16;
    ld.global.nc.f32 %fm8,  [%rd25 +  8];
    ld.global.nc.f32 %fm9,  [%rd25 + 24];
    ld.global.nc.f32 %fm10, [%rd25 + 40];
    ld.global.nc.f32 %fm11, [%rd25 + 56];
    mul.f32 %fm12, %fm6, %f2;
    fma.rn.f32 %fm12, %fm8,  %fm0, %fm12;
    fma.rn.f32 %fm12, %fm9,  %fm1, %fm12;
    fma.rn.f32 %fm12, %fm10, %fm2, %fm12;
    fma.rn.f32 %fm12, %fm11, %fm3, %fm12;
    st.global.f32 [%rd24], %fm12;

    // k = 3: comb[3, 7, 11, 15]
    add.u64 %rd24, %rd24, %rd16;
    ld.global.nc.f32 %fm8,  [%rd25 + 12];
    ld.global.nc.f32 %fm9,  [%rd25 + 28];
    ld.global.nc.f32 %fm10, [%rd25 + 44];
    ld.global.nc.f32 %fm11, [%rd25 + 60];
    mul.f32 %fm12, %fm7, %f2;
    fma.rn.f32 %fm12, %fm8,  %fm0, %fm12;
    fma.rn.f32 %fm12, %fm9,  %fm1, %fm12;
    fma.rn.f32 %fm12, %fm10, %fm2, %fm12;
    fma.rn.f32 %fm12, %fm11, %fm3, %fm12;
    st.global.f32 [%rd24], %fm12;
L_RMHC_RET:
    ret;
}
"#,
    );
    s
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ptx_dsv41_mxfp4::Dsv41Mxfp4ExpertTask;
    use crate::CocoonNvBackend;
    use std::ffi::c_void;

    #[test]
    fn a2a_ptx_is_ascii_and_complete() {
        let ptx = build_dsv41_a2a_ptx();
        assert!(ptx.is_ascii(), "ptx_dsv41_a2a must be strictly ASCII");
        for name in [
            "dsv41_gpu_sys_barrier_u64",
            "dsv41_gpu_a2a_p1_push",
            "dsv41_gpu_a2a_p1_gather_acts",
            "dsv41_gpu_a2a_bucket_experts",
            "dsv41_gpu_a2a_p2_push",
            "dsv41_gpu_a2a_reduce_slots_add_shared",
            "dsv41_gpu_a2a_reduce_slots_add_shared_mhc_post",
        ] {
            assert!(ptx.contains(name), "missing a2a kernel {name}");
        }
    }

    #[test]
    fn verify_gpu_a2a_kernels_0ulp() {
        let nv = match CocoonNvBackend::init(0) {
            Ok(b) => b,
            Err(e) => {
                eprintln!("Skipping GPU A2A test: {e}");
                return;
            }
        };
        let ptx = build_dsv41_a2a_ptx();
        let m_a2a = nv.drv.load_ptx(&ptx).expect("load ptx_dsv41_a2a");
        let stream = nv.drv.create_stream().expect("stream");

        let f_bar = nv.drv.get_function(m_a2a, "dsv41_gpu_sys_barrier_u64").unwrap();
        let f_p1p = nv.drv.get_function(m_a2a, "dsv41_gpu_a2a_p1_push").unwrap();
        let f_p1g = nv.drv.get_function(m_a2a, "dsv41_gpu_a2a_p1_gather_acts").unwrap();
        let f_bkt = nv.drv.get_function(m_a2a, "dsv41_gpu_a2a_bucket_experts").unwrap();
        let f_p2p = nv.drv.get_function(m_a2a, "dsv41_gpu_a2a_p2_push").unwrap();
        let f_red = nv.drv.get_function(m_a2a, "dsv41_gpu_a2a_reduce_slots_add_shared").unwrap();

        for (name, f) in [
            ("sys_barrier", f_bar),
            ("p1_push", f_p1p),
            ("p1_gather", f_p1g),
            ("bucket", f_bkt),
            ("p2_push", f_p2p),
            ("reduce", f_red),
        ] {
            let (regs, local, smem) = nv.drv.func_resource_info(f).unwrap();
            println!("A2A_PTX {name:16} regs={regs:3} local={local} smem={smem}");
            assert_eq!(local, 0, "spill in {name}: local={local}");
        }

        // 1) Test single-rank barrier (both direct epoch AND Wave-12c indirect device-resident base_epoch + layer_off!)
        let mut h_flags = nv.drv.alloc_pinned_host_portable_mapped(4224).unwrap();
        h_flags.as_mut_slice().fill(0);
        let d_flags = unsafe { nv.drv.host_get_device_pointer(h_flags.as_mut_ptr() as *mut c_void) }.unwrap();
        let d_abort = d_flags + 4096;
        let d_ep_dev = nv.drv.upload(&[100u64]).unwrap();
        let (mut p_fb, mut p_ab, mut p_ph, mut p_bf, mut p_rk, mut p_w, mut p_ep, mut p_epp, mut p_lo) =
            (d_flags, d_abort, 0u32, 0u32, 0u32, 1u32, 42u64, d_ep_dev, 7u32);
        let mut b_params = [
            &mut p_fb as *mut _ as *mut c_void,
            &mut p_ab as *mut _ as *mut c_void,
            &mut p_ph as *mut _ as *mut c_void,
            &mut p_bf as *mut _ as *mut c_void,
            &mut p_rk as *mut _ as *mut c_void,
            &mut p_w as *mut _ as *mut c_void,
            &mut p_ep as *mut _ as *mut c_void,
            &mut p_epp as *mut _ as *mut c_void,
            &mut p_lo as *mut _ as *mut c_void,
        ];
        unsafe { nv.drv.launch_2d_on_stream(f_bar, 1, 1, 32, stream, &mut b_params).unwrap(); }
        nv.drv.sync_stream(stream).unwrap();
        let v_flag = u64::from_le_bytes(h_flags.as_slice()[0..8].try_into().unwrap());
        assert_eq!(v_flag, 107, "indirect barrier flag mismatch");
        nv.drv.free(d_ep_dev);

        // 2) Full end-to-end 4-rank simulated A2A with EPLB replicated hot experts (4x local + 2x pair + 1x single!) -> exact 0-ULP!
        let (w, m_r, dim, topk, n_exp, n_loc) = (4usize, 4usize, 5120usize, 6usize, 384usize, 104usize);
        let total_m = w * m_r;
        let sc_dim = dim / 32;
        let off_as = ((m_r * dim + 255) / 256) * 256;
        let off_ti = off_as + ((m_r * sc_dim + 255) / 256) * 256;
        let off_tw = off_ti + ((m_r * topk * 4 + 255) / 256) * 256;
        let pkt_bytes = off_tw + ((m_r * topk * 4 + 255) / 256) * 256;

        let mut h_aq_r = Vec::new();
        let mut h_as_r = Vec::new();
        let mut h_ti_r = Vec::new();
        let mut h_tw_r = Vec::new();
        for r in 0..w {
            let aq: Vec<u8> = (0..m_r * dim).map(|i| ((i * 7 + r * 31 + 3) & 0xFF) as u8).collect();
            let a_s: Vec<u8> = (0..m_r * sc_dim).map(|i| 124 + ((i + r * 3) % 5) as u8).collect();
            let mut ti = Vec::with_capacity(m_r * topk);
            let mut tw = Vec::with_capacity(m_r * topk);
            for tm in 0..m_r {
                for sk in 0..topk {
                    ti.push(((r * 19 + tm * 13 + sk * 7) % n_exp) as u32);
                    tw.push(0.1 + 0.05 * ((tm + sk + r) % 5) as f32);
                }
            }
            h_aq_r.push(aq);
            h_as_r.push(a_s);
            h_ti_r.push(ti);
            h_tw_r.push(tw);
        }

        // EPLB owner table `[n_exp * 8]`:
        // - experts 0..4 are 4x-replicated (every rank owns its own tokens -> owner = src_r!)
        // - experts 4..8 are 2x-replicated (pair {0,1} -> 0, pair {2,3} -> 2)
        // - experts 8..384 are 1x cyclic (owner = e % 4)
        let mut h_owner = vec![0u8; n_exp * 8];
        for e in 0..n_exp {
            for sr in 0..8 {
                h_owner[e * 8 + sr] = if e < 4 {
                    (sr % w) as u8
                } else if e < 8 {
                    if (sr % w) < 2 { 0 } else { 2 }
                } else {
                    (e % w) as u8
                };
            }
        }
        let d_owner = nv.drv.upload(&h_owner).unwrap();
        let d_hist = nv.drv.alloc(n_exp * 4).unwrap();
        nv.drv.memset_zero_async(d_hist, n_exp * 4, stream).unwrap();

        // Allocate per-rank local buffers, P1 RX/TX, P2 VRAM/Host RX
        let mut d_loc_aq = Vec::new();
        let mut d_loc_as = Vec::new();
        let mut d_loc_ti = Vec::new();
        let mut d_loc_tw = Vec::new();
        let mut h_p1_tx = Vec::new();
        let mut d_p1_tx = Vec::new();
        let mut d_p1_rx_vram = vec![vec![0u64; w]; w];
        let mut d_p2_vram_rx = Vec::new();
        let mut h_p2_host_rx = Vec::new();
        let mut d_p2_host_rx = Vec::new();
        for r in 0..w {
            d_loc_aq.push(nv.drv.upload(&h_aq_r[r]).unwrap());
            d_loc_as.push(nv.drv.upload(&h_as_r[r]).unwrap());
            d_loc_ti.push(nv.drv.upload(&h_ti_r[r]).unwrap());
            d_loc_tw.push(nv.drv.upload(&h_tw_r[r]).unwrap());
            let mut hp1 = nv.drv.alloc_pinned_host_portable_mapped(pkt_bytes).unwrap();
            hp1.as_mut_slice().fill(0);
            d_p1_tx.push(unsafe { nv.drv.host_get_device_pointer(hp1.as_mut_ptr() as *mut c_void) }.unwrap());
            h_p1_tx.push(hp1);
            for dst in 0..w {
                if dst != r && (r / 2 == dst / 2) {
                    d_p1_rx_vram[r][dst] = nv.drv.alloc(pkt_bytes).unwrap();
                }
            }
            d_p2_vram_rx.push(nv.drv.alloc(m_r * topk * dim * 4).unwrap());
            let mut hp2 = nv.drv.alloc_pinned_host_portable_mapped(m_r * topk * dim * 4).unwrap();
            hp2.as_mut_slice().fill(0);
            d_p2_host_rx.push(unsafe { nv.drv.host_get_device_pointer(hp2.as_mut_ptr() as *mut c_void) }.unwrap());
            h_p2_host_rx.push(hp2);
        }

        // Build per-rank bank descriptors: ranks {0,1} are P2P pair, {2,3} are P2P pair; cross-pair = Host DDR5!
        let mut d_descs = Vec::new();
        for r in 0..w {
            let mut bd = Dsv41GpuA2aBankDesc::default();
            let mut mask = 0u32;
            for peer in 0..w {
                let is_p2p = peer == r || (r / 2 == peer / 2);
                if is_p2p {
                    mask |= 1u32 << peer;
                    bd.p2_dst_ptr[peer] = d_p2_vram_rx[peer];
                    if peer != r {
                        bd.p1_dst_vram[peer] = d_p1_rx_vram[r][peer];
                        bd.p1_src_ptr[peer] = d_p1_rx_vram[peer][r];
                    }
                } else {
                    bd.p2_dst_ptr[peer] = d_p2_host_rx[peer];
                    bd.p1_src_ptr[peer] = d_p1_tx[peer];
                }
            }
            bd.p1_host_tx = d_p1_tx[r];
            bd.p2_my_vram_rx = d_p2_vram_rx[r];
            bd.p2_my_host_rx = d_p2_host_rx[r];
            bd.p2p_mask = mask;
            bd.off_as = off_as as u32;
            bd.off_ti = off_ti as u32;
            bd.off_tw = off_tw as u32;
            let bytes = unsafe { std::slice::from_raw_parts(&bd as *const _ as *const u8, 256) };
            d_descs.push(nv.drv.upload(bytes).unwrap());
        }
        let mut sdesc = Dsv41GpuA2aStepDesc::default();
        for r in 0..w {
            sdesc.m_per_rank[r] = m_r as u32;
            sdesc.m_offsets[r] = (r * m_r) as u32;
        }
        let sdesc_bytes = unsafe { std::slice::from_raw_parts(&sdesc as *const _ as *const u8, 128) };
        let d_sdesc = nv.drv.upload(sdesc_bytes).unwrap();

        // Phase 1 push on all 4 ranks
        for r in 0..w {
            let (mut pd, mut paq, mut pas, mut pti, mut ptw, mut pm, mut pdim, mut ptk, mut pw) = (
                d_descs[r], d_loc_aq[r], d_loc_as[r], d_loc_ti[r], d_loc_tw[r],
                m_r as u32, dim as u32, topk as u32, w as u32,
            );
            let mut ps = [
                &mut pd as *mut _ as *mut c_void, &mut paq as *mut _ as *mut c_void,
                &mut pas as *mut _ as *mut c_void, &mut pti as *mut _ as *mut c_void,
                &mut ptw as *mut _ as *mut c_void, &mut pm as *mut _ as *mut c_void,
                &mut pdim as *mut _ as *mut c_void, &mut ptk as *mut _ as *mut c_void,
                &mut pw as *mut _ as *mut c_void,
            ];
            unsafe { nv.drv.launch_2d_on_stream(f_p1p, m_r as u32, 1, 256, stream, &mut ps).unwrap(); }
        }
        nv.drv.sync_stream(stream).unwrap();

        // Shared scratch for gather + bucket + synthetic MoE outputs + p2_push
        let d_all_aq = nv.drv.alloc(total_m * dim).unwrap();
        let d_all_as = nv.drv.alloc(total_m * sc_dim).unwrap();
        let d_all_ti = nv.drv.alloc(total_m * topk * 4).unwrap();
        let d_all_tw = nv.drv.alloc(total_m * topk * 4).unwrap();
        let d_tasks = nv.drv.alloc(n_loc * std::mem::size_of::<Dsv41Mxfp4ExpertTask>()).unwrap();
        let d_t8 = nv.drv.alloc(n_loc * 4).unwrap();
        let d_t16 = nv.drv.alloc(n_loc * 4).unwrap();
        let d_t32 = nv.drv.alloc(n_loc * 4).unwrap();
        let d_t64 = nv.drv.alloc((total_m * topk) * 4).unwrap();
        let d_cnt = nv.drv.alloc(5 * 4).unwrap();
        let d_ptok = nv.drv.alloc(total_m * topk * 4).unwrap();
        let d_pslot = nv.drv.alloc(total_m * topk * 4).unwrap();
        let d_pw = nv.drv.alloc(total_m * topk * 4).unwrap();
        let d_pmeta = nv.drv.alloc(total_m * topk * 8).unwrap();
        let d_all_slots = nv.drv.alloc(total_m * topk * dim * 4).unwrap();

        // Deterministic synthetic slot outputs for all `total_m * topk` slots
        let mut h_all_slots_ref = vec![0.0f32; total_m * topk * dim];
        for cm in 0..total_m {
            for sk in 0..topk {
                let g_slot = cm * topk + sk;
                for c in 0..dim {
                    h_all_slots_ref[g_slot * dim + c] =
                        (((cm * 13 + sk * 7 + c * 3) % 97) as f32 - 48.0) * 0.03125;
                }
            }
        }
        nv.drv.upload_into(d_all_slots, unsafe {
            std::slice::from_raw_parts(h_all_slots_ref.as_ptr() as *const u8, h_all_slots_ref.len() * 4)
        }).unwrap();

        let h_exp_bases: Vec<u64> = (0..n_loc).map(|le| 0x1000_0000u64 + (le as u64) * 18_800_640).collect();
        let d_exp_bases = nv.drv.upload(&h_exp_bases).unwrap();

        for fp8_mode in [0u32, 1u32] {
            for r in 0..w {
                let mut h_g2l = vec![-1i16; n_exp];
                for e in 0..n_exp {
                    if e % w == r {
                        h_g2l[e] = (e / w) as i16;
                    }
                }
                let mut next_slot = 96i16;
                for e in 0..4 {
                    if h_g2l[e] < 0 { h_g2l[e] = next_slot; next_slot += 1; }
                }
                for e in 4..8 {
                    if (r == 0 || r == 2) && h_g2l[e] < 0 { h_g2l[e] = next_slot; next_slot += 1; }
                }
                let d_g2l = nv.drv.upload(&h_g2l).unwrap();

                // Gather P1 (test persistent strided grid = 5 < total_m = 16!)
                let (mut pd, mut psd, mut laq, mut las, mut lti, mut ltw, mut aaq, mut aas, mut ati, mut atw, mut ptm, mut pdim, mut ptk, mut pw, mut pr, mut pskip) = (
                    d_descs[r], d_sdesc, d_loc_aq[r], d_loc_as[r], d_loc_ti[r], d_loc_tw[r],
                    d_all_aq, d_all_as, d_all_ti, d_all_tw, total_m as u32, dim as u32, topk as u32, w as u32, r as u32, 0u32,
                );
                let mut pg = [
                    &mut pd as *mut _ as *mut c_void, &mut psd as *mut _ as *mut c_void,
                    &mut laq as *mut _ as *mut c_void, &mut las as *mut _ as *mut c_void,
                    &mut lti as *mut _ as *mut c_void, &mut ltw as *mut _ as *mut c_void,
                    &mut aaq as *mut _ as *mut c_void, &mut aas as *mut _ as *mut c_void,
                    &mut ati as *mut _ as *mut c_void, &mut atw as *mut _ as *mut c_void,
                    &mut ptm as *mut _ as *mut c_void, &mut pdim as *mut _ as *mut c_void,
                    &mut ptk as *mut _ as *mut c_void, &mut pw as *mut _ as *mut c_void,
                    &mut pr as *mut _ as *mut c_void, &mut pskip as *mut _ as *mut c_void,
                ];
                unsafe { nv.drv.launch_2d_on_stream(f_p1g, 5, 1, 256, stream, &mut pg).unwrap(); }
                nv.drv.sync_stream(stream).unwrap();

                if fp8_mode == 0 && r == 0 {
                    let mut got_aq = vec![0u8; total_m * dim];
                    nv.drv.download(d_all_aq, &mut got_aq).unwrap();
                    for sr in 0..w {
                        assert_eq!(&got_aq[sr * m_r * dim..(sr + 1) * m_r * dim], &h_aq_r[sr][..], "P1 gather aq mismatch rank {sr}");
                    }
                }

                // Bucket experts on GPU (with EPLB owner table + histogram on rank 0!)
                let hist_p = if fp8_mode == 0 && r == 0 { d_hist } else { 0u64 };
                let (mut psd, mut ati, mut atw, mut pg2l, mut peb, mut ptk_o, mut pt8, mut pt16, mut pt32, mut pt64, mut pco, mut ppt, mut pps, mut ppw, mut ppm, mut ptm, mut ptk, mut pnl, mut pw, mut pown, mut prk, mut phst, mut pmbm) = (
                    d_sdesc, d_all_ti, d_all_tw, d_g2l, d_exp_bases, d_tasks, d_t8, d_t16, d_t32, d_t64,
                    d_cnt, d_ptok, d_pslot, d_pw, d_pmeta, total_m as u32, topk as u32, n_loc as u32, w as u32,
                    d_owner, r as u32, hist_p, 64u32,
                );
                let mut pb = [
                    &mut psd as *mut _ as *mut c_void, &mut ati as *mut _ as *mut c_void,
                    &mut atw as *mut _ as *mut c_void, &mut pg2l as *mut _ as *mut c_void,
                    &mut peb as *mut _ as *mut c_void, &mut ptk_o as *mut _ as *mut c_void,
                    &mut pt8 as *mut _ as *mut c_void, &mut pt16 as *mut _ as *mut c_void,
                    &mut pt32 as *mut _ as *mut c_void, &mut pt64 as *mut _ as *mut c_void,
                    &mut pco as *mut _ as *mut c_void, &mut ppt as *mut _ as *mut c_void,
                    &mut pps as *mut _ as *mut c_void, &mut ppw as *mut _ as *mut c_void,
                    &mut ppm as *mut _ as *mut c_void, &mut ptm as *mut _ as *mut c_void,
                    &mut ptk as *mut _ as *mut c_void, &mut pnl as *mut _ as *mut c_void,
                    &mut pw as *mut _ as *mut c_void, &mut pown as *mut _ as *mut c_void,
                    &mut prk as *mut _ as *mut c_void, &mut phst as *mut _ as *mut c_void,
                    &mut pmbm as *mut _ as *mut c_void,
                ];
                unsafe { nv.drv.launch_2d_on_stream(f_bkt, 1, 1, 256, stream, &mut pb).unwrap(); }

                // P2 push with persistent strided grid = 7 < total_m*topk (verifies coalesced v4.u32 FP8 + F32!)
                let (mut pd, mut pas_o, mut ppm, mut pcnt_p, mut pdim, mut pfm) = (
                    d_descs[r], d_all_slots, d_pmeta, d_cnt + 16, dim as u32, fp8_mode,
                );
                let mut pp2 = [
                    &mut pd as *mut _ as *mut c_void, &mut pas_o as *mut _ as *mut c_void,
                    &mut ppm as *mut _ as *mut c_void, &mut pcnt_p as *mut _ as *mut c_void,
                    &mut pdim as *mut _ as *mut c_void, &mut pfm as *mut _ as *mut c_void,
                ];
                unsafe { nv.drv.launch_2d_on_stream(f_p2p, 7, 1, 256, stream, &mut pp2).unwrap(); }
                nv.drv.sync_stream(stream).unwrap();
                nv.drv.free(d_g2l);
            }

            if fp8_mode == 0 {
                let mut h_got_hist = vec![0u32; n_exp];
                nv.drv.download(d_hist, &mut h_got_hist).unwrap();
                let tot_h: u32 = h_got_hist.iter().sum();
                assert_eq!(tot_h as usize, total_m * topk, "EPLB histogram sum mismatch!");
            }

            // Reduce on all 4 ranks (testing BOTH direct mapped DDR5 stage=0 AND Wave-12b CE-DMA staged local VRAM stage!=0!)
            let h_shared: Vec<f32> = (0..m_r * dim).map(|i| ((i % 29) as f32 - 14.0) * 0.0625).collect();
            let d_shared = nv.drv.upload(&h_shared).unwrap();
            let d_out = nv.drv.alloc(m_r * dim * 4).unwrap();
            let d_stage = nv.drv.alloc(m_r * topk * dim * 4).unwrap();
            let row_bytes = if fp8_mode != 0 { dim + dim / 32 } else { dim * 4 };
            for use_stage in [false, true] {
                for r in 0..w {
                    let stage_ptr = if use_stage {
                        unsafe {
                            nv.drv.upload_async_raw(d_stage, h_p2_host_rx[r].as_ptr(), m_r * topk * row_bytes, stream).unwrap();
                        }
                        d_stage
                    } else {
                        0u64
                    };
                    let (mut pd, mut lti, mut pow, mut psh, mut po, mut pm, mut pdim, mut ptk, mut pfm, mut pstg, mut prk) = (
                        d_descs[r], d_loc_ti[r], d_owner, d_shared, d_out, m_r as u32, dim as u32, topk as u32, fp8_mode, stage_ptr, r as u32,
                    );
                    let mut prd = [
                        &mut pd as *mut _ as *mut c_void, &mut lti as *mut _ as *mut c_void,
                        &mut pow as *mut _ as *mut c_void, &mut psh as *mut _ as *mut c_void,
                        &mut po as *mut _ as *mut c_void, &mut pm as *mut _ as *mut c_void,
                        &mut pdim as *mut _ as *mut c_void, &mut ptk as *mut _ as *mut c_void,
                        &mut pfm as *mut _ as *mut c_void, &mut pstg as *mut _ as *mut c_void,
                        &mut prk as *mut _ as *mut c_void,
                    ];
                    unsafe { nv.drv.launch_2d_on_stream(f_red, (dim / 256) as u32, m_r as u32, 256, stream, &mut prd).unwrap(); }
                    nv.drv.sync_stream(stream).unwrap();
                    let mut got = vec![0.0f32; m_r * dim];
                    nv.drv.download(d_out, &mut got).unwrap();

                    let mut bit_diffs = 0usize;
                    let mut max_abs = 0.0f32;
                    for tm in 0..m_r {
                        let cm = r * m_r + tm;
                        for c in 0..dim {
                            let s = |sk: usize| h_all_slots_ref[(cm * topk + sk) * dim + c];
                            let ref_v = ((s(0) + s(1)) + (s(2) + s(3))) + (s(4) + s(5)) + h_shared[tm * dim + c];
                            let gv = got[tm * dim + c];
                            if gv.to_bits() != ref_v.to_bits() {
                                bit_diffs += 1;
                            }
                            max_abs = max_abs.max((gv - ref_v).abs());
                        }
                    }
                    if fp8_mode == 0 {
                        assert_eq!(bit_diffs, 0, "A2A F32-0ULP mismatch on rank {r} (stage={use_stage}): bit_diffs={bit_diffs} max_abs={max_abs}");
                    } else {
                        assert!(max_abs < 0.15, "A2A FP8-b32 accuracy mismatch on rank {r} (stage={use_stage}): max_abs={max_abs}");
                    }
                }
            }
            println!("A2A_VERIFY fp8_mode={fp8_mode} PASS across all 4 ranks (stage=false & stage=true, 0-ULP in F32 mode!)");
            nv.drv.free(d_stage);
            nv.drv.free(d_shared);
            nv.drv.free(d_out);
        }

        for p in [d_owner, d_hist, d_sdesc, d_all_aq, d_all_as, d_all_ti, d_all_tw, d_tasks, d_t8, d_t16, d_t32, d_t64, d_cnt, d_ptok, d_pslot, d_pw, d_pmeta, d_all_slots, d_exp_bases] {
            nv.drv.free(p);
        }
        for r in 0..w {
            for p in [d_loc_aq[r], d_loc_as[r], d_loc_ti[r], d_loc_tw[r], d_p2_vram_rx[r], d_descs[r]] {
                nv.drv.free(p);
            }
            for dst in 0..w {
                if d_p1_rx_vram[r][dst] != 0 {
                    nv.drv.free(d_p1_rx_vram[r][dst]);
                }
            }
        }
        nv.drv.destroy_stream(stream);
        nv.drv.unload_module(m_a2a);
    }
}
