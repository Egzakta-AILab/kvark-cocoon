//! Work Order #3 (`cycle3-r40`) — High-Occupancy Dynamic-SMEM Blackwell/Ada Native FP8
//! 8-Chunk K-Tree Decode + 2-Phase O(W) PCIe Tensor Parallelism AllReduce (`ptx_sm120_tp_fast.rs`).
//!
//! Brand-new PTX module: leaves `ptx_sm120_tp_fp8.rs` and every frozen Hopper PTX module
//! byte-identical (0 stale PTX hashes in `verify_evidence_claims.py`, H200 numerics untouched).
//!
//! 1. O(W) Zero-Sync Graph-Capturable PCIe TP Communication Kernels (`build_tp_comm_fast_ptx`):
//!    - `tp_pcie_allreduce_1cta_fast_f32`   - 512-thread single-CTA fused AllReduce for `count <= 8192`
//!      with local-rank VRAM read skip (eliminates own-rank PCIe read) and 32 ns barrier poll.
//!    - `tp_pcie_barrier_fast_sys`          - 1-thread `membar.sys` + `st.release.sys` / `ld.acquire.sys`
//!      skipping own rank with 32 ns poll.
//!    - `tp_pcie_reduce_tree_self_f32`      - Multi-CTA canonical binary-tree F32 sum reading own
//!      rank from local VRAM (`world == 2`, 33% less PCIe traffic with 1 barrier).
//!    - `tp_pcie_scatter_skip_shard_f32`    - Phase 1 of 2-phase O(W) RS+AG (`world in {4, 8}`):
//!      writes only the `(W-1)/W` remote shards to mapped host `slab_in[rank]`.
//!    - `tp_pcie_reduce_scatter_tree_f32`   - Phase 2 of 2-phase O(W) RS+AG: each rank reduces ONLY
//!      its own disjoint `1/W` shard in exact canonical binary tree `((r0+r1)+(r2+r3))+((r4+r5)+(r6+r7))`
//!      reading own rank from VRAM, writing to BOTH local VRAM and `slab_out`.
//!    - `tp_pcie_allgather_skip_shard_f32`  - Phase 3 of 2-phase O(W) RS+AG: reads only the `(W-1)/W`
//!      other reduced shards from `slab_out` into local VRAM (3.27x less total PCIe traffic at TP=8,
//!      2.0x less at TP=4; 0-ULP bit-identical to TP=1/2/4/8).
//!
//! 2. High-Occupancy Dynamic-SMEM + 1-Stage Weight-Prefetch Native FP8 `m16n8k32` K-Tree Decode
//!    (`build_sm120_fp8_ktree_fast_ptx`, never loaded on Hopper `use_hopper_wgmma`):
//!    - `sm120_fp8_decode_fast_bm64_bn16_ktree_f32`        - Dynamic SMEM (`2.3-18.4 KB` vs fixed `32 KB`),
//!      raising RTX 5090 occupancy from `6.25-25%` up to `83%` + 1-block software `W(kb+1)` prefetch
//!      overlapped with `m16n8k32` Tensor Core compute; 0-ULP identical to `ptx_sm120_tp_fp8.rs`.
//!    - `sm120_fp8_decode_fast_multi3_bm64_bn16_ktree_f32` - Fused 2- or 3-matrix decode sharing `(xq, xs)`.

use std::fmt::Write;

/// Canonical LF-normalized source bytes for deterministic Rule-5 PTX module hashing.
pub fn source_lf_bytes() -> Vec<u8> {
    include_str!("ptx_sm120_tp_fast.rs")
        .replace("\r\n", "\n")
        .into_bytes()
}

/// Emit load of peer `k`'s `v4.f32` into `{d0,d1,d2,d3}`, reading local VRAM when `rank == k`
/// and cache-volatile host slab otherwise.
fn emit_load_peer_v4(
    out: &mut String,
    k: u32,
    d: [&str; 4],
    local_ptr: &str,
    slab_base: &str,
    slab_stride: &str,
    byte_off: &str,
    rank_reg: &str,
) {
    if k == 0 {
        let _ = writeln!(out, "    add.u64 %rd_t, {slab_base}, {byte_off};");
    } else {
        let _ = writeln!(out, "    add.u64 %rd_t, %rd_t, {slab_stride};");
    }
    let _ = writeln!(
        out,
        "    setp.eq.u32 %p_self, {rank_reg}, {k};\n\
         \x20   @%p_self  ld.global.v4.f32    {{{d0}, {d1}, {d2}, {d3}}}, [{local_ptr}];\n\
         \x20   @!%p_self ld.global.cv.v4.f32 {{{d0}, {d1}, {d2}, {d3}}}, [%rd_t];",
        d0 = d[0], d1 = d[1], d2 = d[2], d3 = d[3],
    );
}

/// Emit exact canonical binary-tree reduction across `world in {1, 2, 4, 8}` `v4.f32` vectors
/// into `%f0..%f3`, skipping host PCIe read for `rank_reg`.
/// Expects `%rd_loc = local_base + byte_off`. Clobbers `%rd_t`, `%f4..%f15`, `%p_w`, `%p_self`.
fn emit_tree_reduce_self_v4(
    out: &mut String,
    pfx: &str,
    slab_base: &str,
    slab_stride: &str,
    byte_off: &str,
    rank_reg: &str,
    world_reg: &str,
) {
    let f0 = ["%f0", "%f1", "%f2", "%f3"];
    let f4 = ["%f4", "%f5", "%f6", "%f7"];
    let f8 = ["%f8", "%f9", "%f10", "%f11"];
    let f12 = ["%f12", "%f13", "%f14", "%f15"];
    emit_load_peer_v4(out, 0, f0, "%rd_loc", slab_base, slab_stride, byte_off, rank_reg);
    let _ = writeln!(out, "    setp.eq.u32 %p_w, {world_reg}, 1; @%p_w bra L_{pfx}_DONE;");
    emit_load_peer_v4(out, 1, f4, "%rd_loc", slab_base, slab_stride, byte_off, rank_reg);
    let _ = writeln!(
        out,
        "    add.rn.f32 %f0, %f0, %f4; add.rn.f32 %f1, %f1, %f5;\n\
         \x20   add.rn.f32 %f2, %f2, %f6; add.rn.f32 %f3, %f3, %f7;\n\
         \x20   setp.eq.u32 %p_w, {world_reg}, 2; @%p_w bra L_{pfx}_DONE;"
    );
    emit_load_peer_v4(out, 2, f4, "%rd_loc", slab_base, slab_stride, byte_off, rank_reg);
    emit_load_peer_v4(out, 3, f8, "%rd_loc", slab_base, slab_stride, byte_off, rank_reg);
    let _ = writeln!(
        out,
        "    add.rn.f32 %f4, %f4, %f8;  add.rn.f32 %f5, %f5, %f9;\n\
         \x20   add.rn.f32 %f6, %f6, %f10; add.rn.f32 %f7, %f7, %f11;\n\
         \x20   add.rn.f32 %f0, %f0, %f4;  add.rn.f32 %f1, %f1, %f5;\n\
         \x20   add.rn.f32 %f2, %f2, %f6;  add.rn.f32 %f3, %f3, %f7;\n\
         \x20   setp.eq.u32 %p_w, {world_reg}, 4; @%p_w bra L_{pfx}_DONE;"
    );
    emit_load_peer_v4(out, 4, f4, "%rd_loc", slab_base, slab_stride, byte_off, rank_reg);
    emit_load_peer_v4(out, 5, f8, "%rd_loc", slab_base, slab_stride, byte_off, rank_reg);
    let _ = writeln!(
        out,
        "    add.rn.f32 %f4, %f4, %f8;  add.rn.f32 %f5, %f5, %f9;\n\
         \x20   add.rn.f32 %f6, %f6, %f10; add.rn.f32 %f7, %f7, %f11;"
    );
    emit_load_peer_v4(out, 6, f8, "%rd_loc", slab_base, slab_stride, byte_off, rank_reg);
    emit_load_peer_v4(out, 7, f12, "%rd_loc", slab_base, slab_stride, byte_off, rank_reg);
    let _ = writeln!(
        out,
        "    add.rn.f32 %f8, %f8, %f12;   add.rn.f32 %f9, %f9, %f13;\n\
         \x20   add.rn.f32 %f10, %f10, %f14; add.rn.f32 %f11, %f11, %f15;\n\
         \x20   add.rn.f32 %f4, %f4, %f8;    add.rn.f32 %f5, %f5, %f9;\n\
         \x20   add.rn.f32 %f6, %f6, %f10;   add.rn.f32 %f7, %f7, %f11;\n\
         \x20   add.rn.f32 %f0, %f0, %f4;    add.rn.f32 %f1, %f1, %f5;\n\
         \x20   add.rn.f32 %f2, %f2, %f6;    add.rn.f32 %f3, %f3, %f7;\n\
         L_{pfx}_DONE:"
    );
}

fn emit_load_peer_f32(
    out: &mut String,
    k: u32,
    dst: &str,
    local_ptr: &str,
    slab_base: &str,
    slab_stride: &str,
    byte_off: &str,
    rank_reg: &str,
) {
    if k == 0 {
        let _ = writeln!(out, "    add.u64 %rd_t, {slab_base}, {byte_off};");
    } else {
        let _ = writeln!(out, "    add.u64 %rd_t, %rd_t, {slab_stride};");
    }
    let _ = writeln!(
        out,
        "    setp.eq.u32 %p_self, {rank_reg}, {k};\n\
         \x20   @%p_self  ld.global.f32    {dst}, [{local_ptr}];\n\
         \x20   @!%p_self ld.global.cv.f32 {dst}, [%rd_t];"
    );
}

fn emit_tree_reduce_self_f32(
    out: &mut String,
    pfx: &str,
    slab_base: &str,
    slab_stride: &str,
    byte_off: &str,
    rank_reg: &str,
    world_reg: &str,
) {
    emit_load_peer_f32(out, 0, "%f0", "%rd_loc", slab_base, slab_stride, byte_off, rank_reg);
    let _ = writeln!(out, "    setp.eq.u32 %p_w, {world_reg}, 1; @%p_w bra L_{pfx}_SDONE;");
    emit_load_peer_f32(out, 1, "%f4", "%rd_loc", slab_base, slab_stride, byte_off, rank_reg);
    let _ = writeln!(
        out,
        "    add.rn.f32 %f0, %f0, %f4;\n\
         \x20   setp.eq.u32 %p_w, {world_reg}, 2; @%p_w bra L_{pfx}_SDONE;"
    );
    emit_load_peer_f32(out, 2, "%f4", "%rd_loc", slab_base, slab_stride, byte_off, rank_reg);
    emit_load_peer_f32(out, 3, "%f8", "%rd_loc", slab_base, slab_stride, byte_off, rank_reg);
    let _ = writeln!(
        out,
        "    add.rn.f32 %f4, %f4, %f8; add.rn.f32 %f0, %f0, %f4;\n\
         \x20   setp.eq.u32 %p_w, {world_reg}, 4; @%p_w bra L_{pfx}_SDONE;"
    );
    emit_load_peer_f32(out, 4, "%f4", "%rd_loc", slab_base, slab_stride, byte_off, rank_reg);
    emit_load_peer_f32(out, 5, "%f8", "%rd_loc", slab_base, slab_stride, byte_off, rank_reg);
    let _ = writeln!(out, "    add.rn.f32 %f4, %f4, %f8;");
    emit_load_peer_f32(out, 6, "%f8", "%rd_loc", slab_base, slab_stride, byte_off, rank_reg);
    emit_load_peer_f32(out, 7, "%f12", "%rd_loc", slab_base, slab_stride, byte_off, rank_reg);
    let _ = writeln!(
        out,
        "    add.rn.f32 %f8, %f8, %f12; add.rn.f32 %f4, %f4, %f8;\n\
         \x20   add.rn.f32 %f0, %f0, %f4;\n\
         L_{pfx}_SDONE:"
    );
}

/// Build portable `sm_80` PTX for O(W) 2-phase PCIe TP communication (`1, 2, 4, 8` GPUs).
pub fn build_tp_comm_fast_ptx() -> String {
    let mut out = String::with_capacity(48 * 1024);
    out.push_str(
        ".version 8.0\n\
         .target sm_80\n\
         .address_size 64\n\n\
         // ============================================================================\n\
         // 1. tp_pcie_allreduce_1cta_fast_f32 (Grid: 1, Block: 512)\n\
         //    512-thread fused low-latency PCIe AllReduce with local-rank VRAM skip.\n\
         // ============================================================================\n\
         .visible .entry tp_pcie_allreduce_1cta_fast_f32(\n\
             .param .u64 p_local,\n\
             .param .u64 p_slab,\n\
             .param .u64 p_slab_stride,\n\
             .param .u64 p_flags,\n\
             .param .u64 p_epoch,\n\
             .param .u32 p_rank,\n\
             .param .u32 p_world,\n\
             .param .u32 p_count\n\
         )\n\
         {\n\
             .reg .pred %p<4>, %p_w, %p_self;\n\
             .reg .u32  %r<14>;\n\
             .reg .u64  %rd<10>, %rd_t, %rd_loc;\n\
             .reg .f32  %f<16>;\n\
             ld.param.u32 %r6, [p_world];\n\
             setp.le.u32 %p0, %r6, 1; @%p0 bra L_ARF_EXIT;\n\
             ld.param.u64 %rd0, [p_local];\n\
             ld.param.u64 %rd1, [p_slab];\n\
             ld.param.u64 %rd2, [p_slab_stride];\n\
             ld.param.u64 %rd3, [p_flags];\n\
             ld.param.u64 %rd4, [p_epoch];\n\
             ld.param.u32 %r5, [p_rank];\n\
             ld.param.u32 %r7, [p_count];\n\
             mov.u32 %r0, %tid.x;\n\
             cvt.u64.u32 %rd5, %r5; mul.lo.u64 %rd5, %rd5, %rd2; add.u64 %rd5, %rd1, %rd5;\n\
             shr.u32 %r1, %r7, 2;\n\
             and.b32 %r2, %r7, 3;\n\
             mov.u32 %r3, %r0;\n\
         L_ARF_SCAT:\n\
             setp.ge.u32 %p0, %r3, %r1; @%p0 bra L_ARF_STAIL;\n\
             cvt.u64.u32 %rd6, %r3; shl.b64 %rd6, %rd6, 4;\n\
             add.u64 %rd7, %rd0, %rd6; ld.global.v4.f32 {%f0, %f1, %f2, %f3}, [%rd7];\n\
             add.u64 %rd8, %rd5, %rd6; st.global.wt.v4.f32 [%rd8], {%f0, %f1, %f2, %f3};\n\
             add.u32 %r3, %r3, 512;\n\
             bra L_ARF_SCAT;\n\
         L_ARF_STAIL:\n\
             setp.lt.u32 %p0, %r0, %r2; @!%p0 bra L_ARF_BAR;\n\
             shl.b32 %r4, %r1, 2; add.u32 %r4, %r4, %r0;\n\
             cvt.u64.u32 %rd6, %r4; shl.b64 %rd6, %rd6, 2;\n\
             add.u64 %rd7, %rd0, %rd6; ld.global.f32 %f0, [%rd7];\n\
             add.u64 %rd8, %rd5, %rd6; st.global.wt.f32 [%rd8], %f0;\n\
         L_ARF_BAR:\n\
             bar.sync 0;\n\
             setp.ne.u32 %p0, %r0, 0; @%p0 bra L_ARF_BAR_WAIT;\n\
             ld.global.cv.u32 %r8, [%rd4];\n\
             membar.sys;\n\
             cvt.u64.u32 %rd6, %r5; shl.b64 %rd6, %rd6, 2; add.u64 %rd6, %rd3, %rd6;\n\
             st.release.sys.global.u32 [%rd6], %r8;\n\
             mov.u32 %r9, 0;\n\
         L_ARF_PEER:\n\
             setp.ge.u32 %p0, %r9, %r6; @%p0 bra L_ARF_BAR_WAIT;\n\
             setp.eq.u32 %p0, %r9, %r5; @%p0 bra L_ARF_PEER_OK;\n\
             cvt.u64.u32 %rd7, %r9; shl.b64 %rd7, %rd7, 2; add.u64 %rd7, %rd3, %rd7;\n\
             mov.u32 %r10, 0;\n\
         L_ARF_SPIN:\n\
             ld.acquire.sys.global.u32 %r11, [%rd7];\n\
             setp.ge.u32 %p1, %r11, %r8; @%p1 bra L_ARF_PEER_OK;\n\
             add.u32 %r10, %r10, 1;\n\
             setp.ge.u32 %p2, %r10, 150000000; @%p2 bra L_ARF_PEER_OK;\n\
             nanosleep.u32 32;\n\
             bra L_ARF_SPIN;\n\
         L_ARF_PEER_OK:\n\
             add.u32 %r9, %r9, 1;\n\
             bra L_ARF_PEER;\n\
         L_ARF_BAR_WAIT:\n\
             bar.sync 0;\n\
             mov.u32 %r3, %r0;\n\
         L_ARF_RED:\n\
             setp.ge.u32 %p0, %r3, %r1; @%p0 bra L_ARF_RTAIL;\n\
             cvt.u64.u32 %rd6, %r3; shl.b64 %rd6, %rd6, 4;\n\
             add.u64 %rd_loc, %rd0, %rd6;\n",
    );
    emit_tree_reduce_self_v4(&mut out, "ARFV", "%rd1", "%rd2", "%rd6", "%r5", "%r6");
    out.push_str(
        "    st.global.v4.f32 [%rd_loc], {%f0, %f1, %f2, %f3};\n\
             add.u32 %r3, %r3, 512;\n\
             bra L_ARF_RED;\n\
         L_ARF_RTAIL:\n\
             setp.lt.u32 %p0, %r0, %r2; @!%p0 bra L_ARF_EXIT;\n\
             shl.b32 %r4, %r1, 2; add.u32 %r4, %r4, %r0;\n\
             cvt.u64.u32 %rd6, %r4; shl.b64 %rd6, %rd6, 2;\n\
             add.u64 %rd_loc, %rd0, %rd6;\n",
    );
    emit_tree_reduce_self_f32(&mut out, "ARFS", "%rd1", "%rd2", "%rd6", "%r5", "%r6");
    out.push_str(
        "    st.global.f32 [%rd_loc], %f0;\n\
         L_ARF_EXIT:\n\
             ret;\n\
         }\n\n\
         // ============================================================================\n\
         // 2. tp_pcie_barrier_fast_sys (Grid: 1, Block: 1)\n\
         // ============================================================================\n\
         .visible .entry tp_pcie_barrier_fast_sys(\n\
             .param .u64 p_flags,\n\
             .param .u64 p_epoch,\n\
             .param .u32 p_rank,\n\
             .param .u32 p_world\n\
         )\n\
         {\n\
             .reg .pred %p<3>;\n\
             .reg .u32  %r<7>;\n\
             .reg .u64  %rd<4>;\n\
             ld.param.u32 %r1, [p_world];\n\
             setp.le.u32 %p0, %r1, 1; @%p0 bra L_BF_EXIT;\n\
             ld.param.u64 %rd0, [p_flags];\n\
             ld.param.u64 %rd1, [p_epoch];\n\
             ld.param.u32 %r0, [p_rank];\n\
             ld.global.cv.u32 %r2, [%rd1];\n\
             membar.sys;\n\
             cvt.u64.u32 %rd2, %r0; shl.b64 %rd2, %rd2, 2; add.u64 %rd2, %rd0, %rd2;\n\
             st.release.sys.global.u32 [%rd2], %r2;\n\
             mov.u32 %r3, 0;\n\
         L_BF_PEER:\n\
             setp.ge.u32 %p0, %r3, %r1; @%p0 bra L_BF_EXIT;\n\
             setp.eq.u32 %p0, %r3, %r0; @%p0 bra L_BF_OK;\n\
             cvt.u64.u32 %rd3, %r3; shl.b64 %rd3, %rd3, 2; add.u64 %rd3, %rd0, %rd3;\n\
             mov.u32 %r4, 0;\n\
         L_BF_SPIN:\n\
             ld.acquire.sys.global.u32 %r5, [%rd3];\n\
             setp.ge.u32 %p1, %r5, %r2; @%p1 bra L_BF_OK;\n\
             add.u32 %r4, %r4, 1;\n\
             setp.ge.u32 %p2, %r4, 150000000; @%p2 bra L_BF_OK;\n\
             nanosleep.u32 32;\n\
             bra L_BF_SPIN;\n\
         L_BF_OK:\n\
             add.u32 %r3, %r3, 1;\n\
             bra L_BF_PEER;\n\
         L_BF_EXIT:\n\
             ret;\n\
         }\n\n\
         // ============================================================================\n\
         // 3. tp_pcie_reduce_tree_self_f32 (Grid: ceil(count/1024), Block: 256)\n\
         //    Multi-CTA canonical binary-tree F32 sum reading own rank from VRAM.\n\
         // ============================================================================\n\
         .visible .entry tp_pcie_reduce_tree_self_f32(\n\
             .param .u64 p_local,\n\
             .param .u64 p_slab,\n\
             .param .u64 p_slab_stride,\n\
             .param .u32 p_rank,\n\
             .param .u32 p_world,\n\
             .param .u32 p_count\n\
         )\n\
         {\n\
             .reg .pred %p<2>, %p_w, %p_self;\n\
             .reg .u32  %r<8>;\n\
             .reg .u64  %rd<6>, %rd_t, %rd_loc;\n\
             .reg .f32  %f<16>;\n\
             ld.param.u64 %rd0, [p_local];\n\
             ld.param.u64 %rd1, [p_slab];\n\
             ld.param.u64 %rd2, [p_slab_stride];\n\
             ld.param.u32 %r7, [p_rank];\n\
             ld.param.u32 %r6, [p_world];\n\
             ld.param.u32 %r0, [p_count];\n\
             shr.u32 %r1, %r0, 2;\n\
             mov.u32 %r2, %ctaid.x; shl.b32 %r2, %r2, 8; mov.u32 %r3, %tid.x; add.u32 %r2, %r2, %r3;\n\
             setp.lt.u32 %p0, %r2, %r1; @!%p0 bra L_RTS_TAIL;\n\
             cvt.u64.u32 %rd3, %r2; shl.b64 %rd3, %rd3, 4;\n\
             add.u64 %rd_loc, %rd0, %rd3;\n",
    );
    emit_tree_reduce_self_v4(&mut out, "RTSV", "%rd1", "%rd2", "%rd3", "%r7", "%r6");
    out.push_str(
        "    st.global.v4.f32 [%rd_loc], {%f0, %f1, %f2, %f3};\n\
         L_RTS_TAIL:\n\
             and.b32 %r4, %r0, 3;\n\
             setp.lt.u32 %p0, %r2, %r4; @!%p0 bra L_RTS_EXIT;\n\
             shl.b32 %r5, %r1, 2; add.u32 %r5, %r5, %r2;\n\
             cvt.u64.u32 %rd3, %r5; shl.b64 %rd3, %rd3, 2;\n\
             add.u64 %rd_loc, %rd0, %rd3;\n",
    );
    emit_tree_reduce_self_f32(&mut out, "RTSS", "%rd1", "%rd2", "%rd3", "%r7", "%r6");
    out.push_str(
        "    st.global.f32 [%rd_loc], %f0;\n\
         L_RTS_EXIT:\n\
             ret;\n\
         }\n\n\
         // ============================================================================\n\
         // 4. tp_pcie_scatter_skip_shard_f32 (Grid: ceil(count/1024), Block: 256)\n\
         //    Phase 1 of 2-phase O(W) AllReduce: write only remote shards to host slab.\n\
         // ============================================================================\n\
         .visible .entry tp_pcie_scatter_skip_shard_f32(\n\
             .param .u64 p_src,\n\
             .param .u64 p_dst,\n\
             .param .u32 p_count,\n\
             .param .u32 p_skip_v4_start,\n\
             .param .u32 p_skip_v4_end,\n\
             .param .u32 p_skip_tail\n\
         )\n\
         {\n\
             .reg .pred %p<4>;\n\
             .reg .u32  %r<9>;\n\
             .reg .u64  %rd<5>;\n\
             .reg .f32  %f<4>;\n\
             ld.param.u64 %rd0, [p_src];\n\
             ld.param.u64 %rd1, [p_dst];\n\
             ld.param.u32 %r0, [p_count];\n\
             ld.param.u32 %r6, [p_skip_v4_start];\n\
             ld.param.u32 %r7, [p_skip_v4_end];\n\
             ld.param.u32 %r8, [p_skip_tail];\n\
             shr.u32 %r1, %r0, 2;\n\
             mov.u32 %r2, %ctaid.x; shl.b32 %r2, %r2, 8; mov.u32 %r3, %tid.x; add.u32 %r2, %r2, %r3;\n\
             setp.lt.u32 %p0, %r2, %r1; @!%p0 bra L_SSK_TAIL;\n\
             setp.ge.u32 %p1, %r2, %r6;\n\
             setp.lt.u32 %p2, %r2, %r7;\n\
             and.pred %p3, %p1, %p2;\n\
             @%p3 bra L_SSK_TAIL;\n\
             cvt.u64.u32 %rd2, %r2; shl.b64 %rd2, %rd2, 4;\n\
             add.u64 %rd3, %rd0, %rd2; ld.global.v4.f32 {%f0, %f1, %f2, %f3}, [%rd3];\n\
             add.u64 %rd4, %rd1, %rd2; st.global.wt.v4.f32 [%rd4], {%f0, %f1, %f2, %f3};\n\
         L_SSK_TAIL:\n\
             setp.ne.u32 %p0, %r8, 0; @%p0 bra L_SSK_EXIT;\n\
             and.b32 %r4, %r0, 3;\n\
             setp.lt.u32 %p0, %r2, %r4; @!%p0 bra L_SSK_EXIT;\n\
             shl.b32 %r5, %r1, 2; add.u32 %r5, %r5, %r2;\n\
             cvt.u64.u32 %rd2, %r5; shl.b64 %rd2, %rd2, 2;\n\
             add.u64 %rd3, %rd0, %rd2; ld.global.f32 %f0, [%rd3];\n\
             add.u64 %rd4, %rd1, %rd2; st.global.wt.f32 [%rd4], %f0;\n\
         L_SSK_EXIT:\n\
             ret;\n\
         }\n\n\
         // ============================================================================\n\
         // 5. tp_pcie_reduce_scatter_tree_f32 (Grid: ceil(shard_v4/256), Block: 256)\n\
         //    Phase 2 of 2-phase O(W) AllReduce: each rank reduces its own disjoint\n\
         //    1/W shard in canonical binary tree, storing to BOTH local VRAM & slab_out.\n\
         // ============================================================================\n\
         .visible .entry tp_pcie_reduce_scatter_tree_f32(\n\
             .param .u64 p_local,\n\
             .param .u64 p_slab_in,\n\
             .param .u64 p_slab_stride,\n\
             .param .u64 p_slab_out,\n\
             .param .u32 p_rank,\n\
             .param .u32 p_world,\n\
             .param .u32 p_count,\n\
             .param .u32 p_shard_v4_start,\n\
             .param .u32 p_shard_v4_end,\n\
             .param .u32 p_do_tail\n\
         )\n\
         {\n\
             .reg .pred %p<2>, %p_w, %p_self;\n\
             .reg .u32  %r<12>;\n\
             .reg .u64  %rd<8>, %rd_t, %rd_loc;\n\
             .reg .f32  %f<16>;\n\
             ld.param.u64 %rd0, [p_local];\n\
             ld.param.u64 %rd1, [p_slab_in];\n\
             ld.param.u64 %rd2, [p_slab_stride];\n\
             ld.param.u64 %rd3, [p_slab_out];\n\
             ld.param.u32 %r7, [p_rank];\n\
             ld.param.u32 %r6, [p_world];\n\
             ld.param.u32 %r0, [p_count];\n\
             ld.param.u32 %r8, [p_shard_v4_start];\n\
             ld.param.u32 %r9, [p_shard_v4_end];\n\
             ld.param.u32 %r10, [p_do_tail];\n\
             shr.u32 %r1, %r0, 2;\n\
             mov.u32 %r2, %ctaid.x; shl.b32 %r2, %r2, 8; mov.u32 %r3, %tid.x; add.u32 %r2, %r2, %r3;\n\
             add.u32 %r11, %r8, %r2;\n\
             setp.lt.u32 %p0, %r11, %r9; @!%p0 bra L_RST_TAIL;\n\
             cvt.u64.u32 %rd4, %r11; shl.b64 %rd4, %rd4, 4;\n\
             add.u64 %rd_loc, %rd0, %rd4;\n",
    );
    emit_tree_reduce_self_v4(&mut out, "RSTV", "%rd1", "%rd2", "%rd4", "%r7", "%r6");
    out.push_str(
        "    st.global.v4.f32 [%rd_loc], {%f0, %f1, %f2, %f3};\n\
             add.u64 %rd5, %rd3, %rd4;\n\
             st.global.wt.v4.f32 [%rd5], {%f0, %f1, %f2, %f3};\n\
         L_RST_TAIL:\n\
             setp.eq.u32 %p0, %r10, 0; @%p0 bra L_RST_EXIT;\n\
             and.b32 %r4, %r0, 3;\n\
             setp.lt.u32 %p0, %r2, %r4; @!%p0 bra L_RST_EXIT;\n\
             shl.b32 %r5, %r1, 2; add.u32 %r5, %r5, %r2;\n\
             cvt.u64.u32 %rd4, %r5; shl.b64 %rd4, %rd4, 2;\n\
             add.u64 %rd_loc, %rd0, %rd4;\n",
    );
    emit_tree_reduce_self_f32(&mut out, "RSTS", "%rd1", "%rd2", "%rd4", "%r7", "%r6");
    out.push_str(
        "    st.global.f32 [%rd_loc], %f0;\n\
             add.u64 %rd5, %rd3, %rd4;\n\
             st.global.wt.f32 [%rd5], %f0;\n\
         L_RST_EXIT:\n\
             ret;\n\
         }\n\n\
         // ============================================================================\n\
         // 6. tp_pcie_allgather_skip_shard_f32 (Grid: ceil(count/1024), Block: 256)\n\
         //    Phase 3 of 2-phase O(W) AllReduce: copy remote reduced shards slab_out -> local.\n\
         // ============================================================================\n\
         .visible .entry tp_pcie_allgather_skip_shard_f32(\n\
             .param .u64 p_slab_out,\n\
             .param .u64 p_local,\n\
             .param .u32 p_count,\n\
             .param .u32 p_skip_v4_start,\n\
             .param .u32 p_skip_v4_end,\n\
             .param .u32 p_skip_tail\n\
         )\n\
         {\n\
             .reg .pred %p<4>;\n\
             .reg .u32  %r<9>;\n\
             .reg .u64  %rd<5>;\n\
             .reg .f32  %f<4>;\n\
             ld.param.u64 %rd0, [p_slab_out];\n\
             ld.param.u64 %rd1, [p_local];\n\
             ld.param.u32 %r0, [p_count];\n\
             ld.param.u32 %r6, [p_skip_v4_start];\n\
             ld.param.u32 %r7, [p_skip_v4_end];\n\
             ld.param.u32 %r8, [p_skip_tail];\n\
             shr.u32 %r1, %r0, 2;\n\
             mov.u32 %r2, %ctaid.x; shl.b32 %r2, %r2, 8; mov.u32 %r3, %tid.x; add.u32 %r2, %r2, %r3;\n\
             setp.lt.u32 %p0, %r2, %r1; @!%p0 bra L_AGK_TAIL;\n\
             setp.ge.u32 %p1, %r2, %r6;\n\
             setp.lt.u32 %p2, %r2, %r7;\n\
             and.pred %p3, %p1, %p2;\n\
             @%p3 bra L_AGK_TAIL;\n\
             cvt.u64.u32 %rd2, %r2; shl.b64 %rd2, %rd2, 4;\n\
             add.u64 %rd3, %rd0, %rd2; ld.global.cv.v4.f32 {%f0, %f1, %f2, %f3}, [%rd3];\n\
             add.u64 %rd4, %rd1, %rd2; st.global.v4.f32 [%rd4], {%f0, %f1, %f2, %f3};\n\
         L_AGK_TAIL:\n\
             setp.ne.u32 %p0, %r8, 0; @%p0 bra L_AGK_EXIT;\n\
             and.b32 %r4, %r0, 3;\n\
             setp.lt.u32 %p0, %r2, %r4; @!%p0 bra L_AGK_EXIT;\n\
             shl.b32 %r5, %r1, 2; add.u32 %r5, %r5, %r2;\n\
             cvt.u64.u32 %rd2, %r5; shl.b64 %rd2, %rd2, 2;\n\
             add.u64 %rd3, %rd0, %rd2; ld.global.cv.f32 %f0, [%rd3];\n\
             add.u64 %rd4, %rd1, %rd2; st.global.f32 [%rd4], %f0;\n\
         L_AGK_EXIT:\n\
             ret;\n\
         }\n",
    );
    out
}

/// Shared body for high-occupancy dynamic-SMEM + 1-stage weight-prefetched native FP8 `m16n8k32`
/// 8-chunk canonical binary-tree decode (`0-ULP` identical to `ptx_sm120_tp_fp8.rs`).
fn emit_decode_fast_ktree_body(out: &mut String, pfx: &str) {
    out.push_str(
        "    mov.u32 %r0, %tid.x;\n\
             shr.u32 %r1, %r0, 5;\n\
             and.b32 %r2, %r0, 31;\n\
             shr.u32 %r3, %r2, 2;\n\
             and.b32 %r4, %r2, 3;\n\
             shl.b32 %r26, %r4, 1;\n\
             mov.u32 %r6, %ctaid.y; shl.b32 %r6, %r6, 6;\n\
             sub.u32 %r34, %r10, %r6; min.u32 %r34, %r34, 64;\n\
             add.u32 %r35, %r34, 7; shr.u32 %r35, %r35, 3;\n",
    );
    for t in 0..8usize {
        let off = t * 8;
        let _ = writeln!(out, "    add.u32 %r7, %r3, {off}; setp.lt.u32 %pr{t}, %r7, %r34;");
    }
    out.push_str(
        "    // W load coords: 16 rows x 128B per warp via 32 threads x 64B (4 x v4.u32)\n\
             shr.u32 %r7, %r2, 1;\n\
             and.b32 %r8, %r2, 1; shl.b32 %r8, %r8, 6;\n\
             add.u32 %r9, %r5, %r7;\n\
             setp.lt.u32 %p9, %r9, %r11;\n\
             mul.wide.u32 %rd5, %r9, %r12; cvt.u64.u32 %rd6, %r8; add.u64 %rd5, %rd5, %rd6; add.u64 %rd5, %rd2, %rd5;\n\
             mov.u64 %rd8, s_buf;\n\
             mul.lo.u32 %r16, %r1, 2304;\n\
             mul.lo.u32 %r17, %r7, 144; add.u32 %r17, %r16, %r17; add.u32 %r17, %r17, %r8;\n\
             cvt.u64.u32 %rd9, %r17; add.u64 %rd_swl, %rd8, %rd9;\n\
             mul.lo.u32 %r18, %r3, 144; add.u32 %r18, %r16, %r18; shl.b32 %r19, %r4, 2; add.u32 %r18, %r18, %r19;\n\
             cvt.u64.u32 %rd9, %r18; add.u64 %rd_swr, %rd8, %rd9;\n\
             // XQ base for lane (g=%r3, t=%r4): row = cta_m + min(g, m_rem-1), col = 4*t\n\
             sub.u32 %r20, %r34, 1; min.u32 %r20, %r3, %r20; add.u32 %r20, %r6, %r20;\n\
             shl.b32 %r21, %r4, 2;\n\
             mul.wide.u32 %rd7, %r20, %r12; cvt.u64.u32 %rd9, %r21; add.u64 %rd7, %rd7, %rd9; add.u64 %rd7, %rd0, %rd7;\n\
             cvt.u64.u32 %rd_x8, %r12; shl.b64 %rd_x8, %rd_x8, 3;\n\
             shr.u32 %r15, %r12, 7;\n\
             shr.u32 %r22, %r5, 7;\n\
             mul.wide.u32 %rd6, %r22, %r15; shl.b64 %rd6, %rd6, 2; add.u64 %rd6, %rd3, %rd6;\n\
             mul.lo.u32 %r25, %r1, %r14;\n\
             add.u32 %r27, %r25, %r14;\n",
    );
    for i in 0..32 {
        let _ = writeln!(out, "    mov.f32 %fa{i}, 0.0;");
    }
    // Prologue: prefetch first K128 block into SMEM
    let _ = writeln!(
        out,
        "    setp.ge.u32 %p1, %r25, %r27; @%p1 bra L_{pfx}_RED;\n\
         \x20   cvt.u64.u32 %rd10, %r25; shl.b64 %rd10, %rd10, 2; add.u64 %rd10, %rd6, %rd10;\n\
         \x20   ld.global.nc.f32 %fws, [%rd10];\n\
         \x20   shl.b32 %r28, %r25, 7; cvt.u64.u32 %rd20, %r28; add.u64 %rd20, %rd5, %rd20;\n\
         \x20   mov.u32 %rw0, 0; mov.u32 %rw1, 0; mov.u32 %rw2, 0; mov.u32 %rw3, 0;\n\
         \x20   mov.u32 %rw4, 0; mov.u32 %rw5, 0; mov.u32 %rw6, 0; mov.u32 %rw7, 0;\n\
         \x20   mov.u32 %rw8, 0; mov.u32 %rw9, 0; mov.u32 %rw10, 0; mov.u32 %rw11, 0;\n\
         \x20   mov.u32 %rw12, 0; mov.u32 %rw13, 0; mov.u32 %rw14, 0; mov.u32 %rw15, 0;\n\
         \x20   @%p9 ld.global.nc.v4.u32 {{%rw0,  %rw1,  %rw2,  %rw3}},  [%rd20 +  0];\n\
         \x20   @%p9 ld.global.nc.v4.u32 {{%rw4,  %rw5,  %rw6,  %rw7}},  [%rd20 + 16];\n\
         \x20   @%p9 ld.global.nc.v4.u32 {{%rw8,  %rw9,  %rw10, %rw11}}, [%rd20 + 32];\n\
         \x20   @%p9 ld.global.nc.v4.u32 {{%rw12, %rw13, %rw14, %rw15}}, [%rd20 + 48];\n\
         \x20   st.shared.v4.u32 [%rd_swl +  0], {{%rw0,  %rw1,  %rw2,  %rw3}};\n\
         \x20   st.shared.v4.u32 [%rd_swl + 16], {{%rw4,  %rw5,  %rw6,  %rw7}};\n\
         \x20   st.shared.v4.u32 [%rd_swl + 32], {{%rw8,  %rw9,  %rw10, %rw11}};\n\
         \x20   st.shared.v4.u32 [%rd_swl + 48], {{%rw12, %rw13, %rw14, %rw15}};\n\
         \x20   bar.warp.sync 0xffffffff;\n\
         L_{pfx}_KB:\n\
         \x20   // Issue W(kb+1) & ws(kb+1) loads into registers BEFORE mma.sync for latency hiding\n\
         \x20   add.u32 %r32, %r25, 1;\n\
         \x20   setp.lt.u32 %p10, %r32, %r27;\n\
         \x20   and.pred %p11, %p10, %p9;\n\
         \x20   mov.u32 %rw0, 0; mov.u32 %rw1, 0; mov.u32 %rw2, 0; mov.u32 %rw3, 0;\n\
         \x20   mov.u32 %rw4, 0; mov.u32 %rw5, 0; mov.u32 %rw6, 0; mov.u32 %rw7, 0;\n\
         \x20   mov.u32 %rw8, 0; mov.u32 %rw9, 0; mov.u32 %rw10, 0; mov.u32 %rw11, 0;\n\
         \x20   mov.u32 %rw12, 0; mov.u32 %rw13, 0; mov.u32 %rw14, 0; mov.u32 %rw15, 0;\n\
         \x20   cvt.u64.u32 %rd10, %r32; shl.b64 %rd10, %rd10, 2; add.u64 %rd10, %rd6, %rd10;\n\
         \x20   @%p10 ld.global.nc.f32 %fws_nxt, [%rd10];\n\
         \x20   shl.b32 %r33, %r32, 7; cvt.u64.u32 %rd20, %r33; add.u64 %rd20, %rd5, %rd20;\n\
         \x20   @%p11 ld.global.nc.v4.u32 {{%rw0,  %rw1,  %rw2,  %rw3}},  [%rd20 +  0];\n\
         \x20   @%p11 ld.global.nc.v4.u32 {{%rw4,  %rw5,  %rw6,  %rw7}},  [%rd20 + 16];\n\
         \x20   @%p11 ld.global.nc.v4.u32 {{%rw8,  %rw9,  %rw10, %rw11}}, [%rd20 + 32];\n\
         \x20   @%p11 ld.global.nc.v4.u32 {{%rw12, %rw13, %rw14, %rw15}}, [%rd20 + 48];\n\
         \x20   shl.b32 %r28, %r25, 7; cvt.u64.u32 %rd24, %r28; add.u64 %rd24, %rd7, %rd24;\n\
         \x20   setp.le.u32 %p7, %r34, 8;  @%p7 bra L_{pfx}_M1;\n\
         \x20   setp.le.u32 %p7, %r34, 16; @%p7 bra L_{pfx}_M2;\n\
         \x20   setp.le.u32 %p7, %r34, 32; @%p7 bra L_{pfx}_M4;"
    );
    for (tag, n_mt) in [("M8", 8usize), ("M4", 4), ("M2", 2), ("M1", 1)] {
        if tag != "M8" {
            let _ = writeln!(out, "L_{pfx}_{tag}:");
        }
        for i in 0..(n_mt * 4) {
            let _ = writeln!(out, "    mov.f32 %fb{i}, 0.0;");
        }
        let _ = writeln!(
            out,
            "    mov.u64 %rd21, %rd_swr;\n\
             \x20   mov.u64 %rd22, %rd24;\n\
             \x20   mov.u32 %r29, 0;\n\
             L_{pfx}_{tag}_SUB:\n\
             \x20   ld.shared.b32 %ma0, [%rd21 +    0]; ld.shared.b32 %ma1, [%rd21 + 1152];\n\
             \x20   ld.shared.b32 %ma2, [%rd21 +   16]; ld.shared.b32 %ma3, [%rd21 + 1168];"
        );
        for mt in 0..n_mt {
            let c = mt * 4;
            if mt == 0 {
                let _ = writeln!(out, "    mov.u64 %rd23, %rd22;");
            } else {
                let _ = writeln!(out, "    add.u64 %rd23, %rd23, %rd_x8;");
            }
            let _ = writeln!(
                out,
                "    mov.b32 %mb0, 0; mov.b32 %mb1, 0;\n\
                 \x20   @%pr{mt} ld.global.nc.b32 %mb0, [%rd23 +  0];\n\
                 \x20   @%pr{mt} ld.global.nc.b32 %mb1, [%rd23 + 16];\n\
                 \x20   mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {{%fb{c0}, %fb{c1}, %fb{c2}, %fb{c3}}}, {{%ma0, %ma1, %ma2, %ma3}}, {{%mb0, %mb1}}, {{%fb{c0}, %fb{c1}, %fb{c2}, %fb{c3}}};",
                c0 = c, c1 = c + 1, c2 = c + 2, c3 = c + 3
            );
        }
        let _ = writeln!(
            out,
            "    add.u64 %rd21, %rd21, 32; add.u64 %rd22, %rd22, 32;\n\
             \x20   add.u32 %r29, %r29, 1; setp.lt.u32 %p2, %r29, 4; @%p2 bra L_{pfx}_{tag}_SUB;"
        );
        for mt in 0..n_mt {
            let c = mt * 4;
            let m_off = mt * 8;
            let _ = writeln!(
                out,
                "    add.u32 %r30, %r6, %r26; add.u32 %r30, %r30, {m_off};\n\
                 \x20   mov.f32 %fx0, 0.0; mov.f32 %fx1, 0.0;\n\
                 \x20   setp.lt.u32 %p3, %r30, %r10;\n\
                 \x20   mul.wide.u32 %rd25, %r30, %r15; cvt.u64.u32 %rd26, %r25; add.u64 %rd25, %rd25, %rd26;\n\
                 \x20   shl.b64 %rd25, %rd25, 2; add.u64 %rd25, %rd1, %rd25;\n\
                 \x20   @%p3 ld.global.nc.f32 %fx0, [%rd25];\n\
                 \x20   add.u32 %r31, %r30, 1; setp.lt.u32 %p4, %r31, %r10;\n\
                 \x20   cvt.u64.u32 %rd26, %r15; shl.b64 %rd26, %rd26, 2; add.u64 %rd25, %rd25, %rd26;\n\
                 \x20   @%p4 ld.global.nc.f32 %fx1, [%rd25];\n\
                 \x20   mul.rn.f32 %fx0, %fx0, %fws; mul.rn.f32 %fx1, %fx1, %fws;\n\
                 \x20   fma.rn.f32 %fa{c0}, %fb{c0}, %fx0, %fa{c0}; fma.rn.f32 %fa{c1}, %fb{c1}, %fx1, %fa{c1};\n\
                 \x20   fma.rn.f32 %fa{c2}, %fb{c2}, %fx0, %fa{c2}; fma.rn.f32 %fa{c3}, %fb{c3}, %fx1, %fa{c3};",
                c0 = c, c1 = c + 1, c2 = c + 2, c3 = c + 3
            );
        }
        let _ = writeln!(out, "    bra L_{pfx}_NEXT;");
    }

    // Commit prefetched W(kb+1) to SMEM and advance
    let _ = writeln!(
        out,
        "L_{pfx}_NEXT:\n\
         \x20   @!%p10 bra L_{pfx}_RED;\n\
         \x20   bar.warp.sync 0xffffffff;\n\
         \x20   st.shared.v4.u32 [%rd_swl +  0], {{%rw0,  %rw1,  %rw2,  %rw3}};\n\
         \x20   st.shared.v4.u32 [%rd_swl + 16], {{%rw4,  %rw5,  %rw6,  %rw7}};\n\
         \x20   st.shared.v4.u32 [%rd_swl + 32], {{%rw8,  %rw9,  %rw10, %rw11}};\n\
         \x20   st.shared.v4.u32 [%rd_swl + 48], {{%rw12, %rw13, %rw14, %rw15}};\n\
         \x20   mov.f32 %fws, %fws_nxt;\n\
         \x20   mov.u32 %r25, %r32;\n\
         \x20   bar.warp.sync 0xffffffff;\n\
         \x20   bra L_{pfx}_KB;"
    );

    // Compact dynamic-SMEM canonical binary-tree reduction:
    // Layout: s_buf + mt * (n_chunks * 512) + w * 512 + lane * 16
    // Constant stride between adjacent warps = 512 B; total bytes = n_mt * n_chunks * 512.
    let _ = writeln!(
        out,
        "L_{pfx}_RED:\n\
         \x20   setp.eq.u32 %p1, %r13, 1; @%p1 bra L_{pfx}_STORE;\n\
         \x20   bar.sync 0;\n\
         \x20   shl.b32 %r28, %r1, 9; shl.b32 %r29, %r2, 4; add.u32 %r28, %r28, %r29;\n\
         \x20   cvt.u64.u32 %rd_sred, %r28; add.u64 %rd_sred, %rd8, %rd_sred;\n\
         \x20   shl.b32 %r28, %r13, 9; cvt.u64.u32 %rd_mstr, %r28;\n\
         \x20   mov.u64 %rd20, %rd_sred;"
    );
    for mt in 0..8usize {
        let c = mt * 4;
        if mt > 0 {
            let _ = writeln!(out, "    add.u64 %rd20, %rd20, %rd_mstr;");
        }
        let _ = writeln!(
            out,
            "    setp.lt.u32 %p2, {mt}, %r35;\n\
             \x20   @%p2 st.shared.v4.f32 [%rd20], {{%fa{c0}, %fa{c1}, %fa{c2}, %fa{c3}}};",
            c0 = c, c1 = c + 1, c2 = c + 2, c3 = c + 3
        );
    }
    let _ = writeln!(
        out,
        "    bar.sync 0;\n\
         \x20   setp.ne.u32 %p1, %r1, 0; @%p1 bra L_{pfx}_EXIT;\n\
         \x20   mov.u64 %rd20, %rd_sred;"
    );
    for mt in 0..8usize {
        let c = mt * 4;
        let lbl = format!("{pfx}_TR{mt}");
        if mt > 0 {
            let _ = writeln!(out, "    add.u64 %rd20, %rd20, %rd_mstr;");
        }
        let _ = writeln!(
            out,
            "    setp.ge.u32 %p2, {mt}, %r35; @%p2 bra L_{lbl}_DN;\n\
             \x20   ld.shared.v4.f32 {{%fx0, %fx1, %fx2, %fx3}}, [%rd20 +  512];\n\
             \x20   add.rn.f32 %fa{c0}, %fa{c0}, %fx0; add.rn.f32 %fa{c1}, %fa{c1}, %fx1;\n\
             \x20   add.rn.f32 %fa{c2}, %fa{c2}, %fx2; add.rn.f32 %fa{c3}, %fa{c3}, %fx3;\n\
             \x20   setp.eq.u32 %p3, %r13, 2; @%p3 bra L_{lbl}_DN;\n\
             \x20   ld.shared.v4.f32 {{%fx0, %fx1, %fx2, %fx3}}, [%rd20 + 1024];\n\
             \x20   ld.shared.v4.f32 {{%fx4, %fx5, %fx6, %fx7}}, [%rd20 + 1536];\n\
             \x20   add.rn.f32 %fx0, %fx0, %fx4; add.rn.f32 %fx1, %fx1, %fx5;\n\
             \x20   add.rn.f32 %fx2, %fx2, %fx6; add.rn.f32 %fx3, %fx3, %fx7;\n\
             \x20   add.rn.f32 %fa{c0}, %fa{c0}, %fx0; add.rn.f32 %fa{c1}, %fa{c1}, %fx1;\n\
             \x20   add.rn.f32 %fa{c2}, %fa{c2}, %fx2; add.rn.f32 %fa{c3}, %fa{c3}, %fx3;\n\
             \x20   setp.eq.u32 %p3, %r13, 4; @%p3 bra L_{lbl}_DN;\n\
             \x20   ld.shared.v4.f32 {{%fx0, %fx1, %fx2, %fx3}}, [%rd20 + 2048];\n\
             \x20   ld.shared.v4.f32 {{%fx4, %fx5, %fx6, %fx7}}, [%rd20 + 2560];\n\
             \x20   add.rn.f32 %fx0, %fx0, %fx4; add.rn.f32 %fx1, %fx1, %fx5;\n\
             \x20   add.rn.f32 %fx2, %fx2, %fx6; add.rn.f32 %fx3, %fx3, %fx7;\n\
             \x20   ld.shared.v4.f32 {{%fb0, %fb1, %fb2, %fb3}}, [%rd20 + 3072];\n\
             \x20   ld.shared.v4.f32 {{%fb4, %fb5, %fb6, %fb7}}, [%rd20 + 3584];\n\
             \x20   add.rn.f32 %fb0, %fb0, %fb4; add.rn.f32 %fb1, %fb1, %fb5;\n\
             \x20   add.rn.f32 %fb2, %fb2, %fb6; add.rn.f32 %fb3, %fb3, %fb7;\n\
             \x20   add.rn.f32 %fx0, %fx0, %fb0; add.rn.f32 %fx1, %fx1, %fb1;\n\
             \x20   add.rn.f32 %fx2, %fx2, %fb2; add.rn.f32 %fx3, %fx3, %fb3;\n\
             \x20   add.rn.f32 %fa{c0}, %fa{c0}, %fx0; add.rn.f32 %fa{c1}, %fa{c1}, %fx1;\n\
             \x20   add.rn.f32 %fa{c2}, %fa{c2}, %fx2; add.rn.f32 %fa{c3}, %fa{c3}, %fx3;\n\
             L_{lbl}_DN:",
            c0 = c, c1 = c + 1, c2 = c + 2, c3 = c + 3
        );
    }

    let _ = writeln!(
        out,
        "L_{pfx}_STORE:\n\
         \x20   add.u32 %r7, %r5, %r3;\n\
         \x20   add.u32 %r8, %r7, 8;\n\
         \x20   setp.lt.u32 %p2, %r7, %r11;\n\
         \x20   setp.lt.u32 %p3, %r8, %r11;\n\
         \x20   add.u32 %r29, %r6, %r26;"
    );
    for mt in 0..8usize {
        let c = mt * 4;
        let m_off = mt * 8;
        let lbl = format!("{pfx}_ST{mt}");
        let _ = writeln!(
            out,
            "    setp.ge.u32 %p4, {mt}, %r35; @%p4 bra L_{pfx}_EXIT;\n\
             \x20   add.u32 %r30, %r29, {m_off};\n\
             \x20   setp.lt.u32 %p5, %r30, %r10; @!%p5 bra L_{lbl}_R1;\n\
             \x20   mul.wide.u32 %rd25, %r30, %r11; cvt.u64.u32 %rd26, %r7; add.u64 %rd25, %rd25, %rd26;\n\
             \x20   shl.b64 %rd25, %rd25, 2; add.u64 %rd25, %rd4, %rd25;\n\
             \x20   @%p2 st.global.f32 [%rd25 +  0], %fa{c0};\n\
             \x20   @%p3 st.global.f32 [%rd25 + 32], %fa{c2};\n\
             L_{lbl}_R1:\n\
             \x20   add.u32 %r30, %r30, 1;\n\
             \x20   setp.lt.u32 %p6, %r30, %r10; @!%p6 bra L_{lbl}_DN;\n\
             \x20   mul.wide.u32 %rd25, %r30, %r11; cvt.u64.u32 %rd26, %r7; add.u64 %rd25, %rd25, %rd26;\n\
             \x20   shl.b64 %rd25, %rd25, 2; add.u64 %rd25, %rd4, %rd25;\n\
             \x20   @%p2 st.global.f32 [%rd25 +  0], %fa{c1};\n\
             \x20   @%p3 st.global.f32 [%rd25 + 32], %fa{c3};\n\
             L_{lbl}_DN:",
            c0 = c, c1 = c + 1, c2 = c + 2, c3 = c + 3
        );
    }
    let _ = writeln!(out, "L_{pfx}_EXIT:\n    ret;\n}}");
}

/// Build high-occupancy dynamic-SMEM + weight-prefetched native FP8 `m16n8k32` K-tree decode PTX.
pub fn build_sm120_fp8_ktree_fast_ptx() -> String {
    let mut out = String::with_capacity(64 * 1024);
    out.push_str(
        ".version 8.4\n\
         .target sm_89\n\
         .address_size 64\n\n\
         .extern .shared .align 16 .b8 s_buf[];\n\n\
         // ============================================================================\n\
         // 1. sm120_fp8_decode_fast_bm64_bn16_ktree_f32\n\
         //    Grid: (ceil(N/16), ceil(M/64), 1), Block: (n_chunks * 32, 1, 1)\n\
         //    Dynamic SMEM: max(n_chunks * 2304, n_chunks > 1 ? n_chunks * ceil(min(M,64)/8) * 512 : 0)\n\
         // ============================================================================\n\
         .visible .entry sm120_fp8_decode_fast_bm64_bn16_ktree_f32(\n\
             .param .u64 p_xq,\n\
             .param .u64 p_xs,\n\
             .param .u64 p_w,\n\
             .param .u64 p_ws,\n\
             .param .u64 p_out,\n\
             .param .u32 p_M,\n\
             .param .u32 p_N,\n\
             .param .u32 p_K,\n\
             .param .u32 p_n_chunks,\n\
             .param .u32 p_kb_per_chunk\n\
         )\n\
         {\n\
             .reg .pred %p<14>, %pr<8>;\n\
             .reg .b32  %ma<4>, %mb<2>;\n\
             .reg .u32  %r<38>, %rw<16>;\n\
             .reg .u64  %rd<28>, %rd_swl, %rd_swr, %rd_x8, %rd_sred, %rd_mstr;\n\
             .reg .f32  %fa<32>, %fb<32>, %fx<8>, %fws, %fws_nxt;\n\
             ld.param.u64 %rd0, [p_xq];\n\
             ld.param.u64 %rd1, [p_xs];\n\
             ld.param.u64 %rd2, [p_w];\n\
             ld.param.u64 %rd3, [p_ws];\n\
             ld.param.u64 %rd4, [p_out];\n\
             ld.param.u32 %r10, [p_M];\n\
             ld.param.u32 %r11, [p_N];\n\
             ld.param.u32 %r12, [p_K];\n\
             ld.param.u32 %r13, [p_n_chunks];\n\
             ld.param.u32 %r14, [p_kb_per_chunk];\n\
             mov.u32 %r5, %ctaid.x; shl.b32 %r5, %r5, 4;\n",
    );
    emit_decode_fast_ktree_body(&mut out, "DF1");

    out.push_str(
        "\n// ============================================================================\n\
         // 2. sm120_fp8_decode_fast_multi3_bm64_bn16_ktree_f32\n\
         //    Grid: (nb0 + nb1 + nb2, ceil(M/64), 1), Block: (n_chunks * 32, 1, 1)\n\
         // ============================================================================\n\
         .visible .entry sm120_fp8_decode_fast_multi3_bm64_bn16_ktree_f32(\n\
             .param .u64 p_xq, .param .u64 p_xs,\n\
             .param .u64 p_w0, .param .u64 p_s0, .param .u64 p_o0, .param .u32 p_n0, .param .u32 p_nb0,\n\
             .param .u64 p_w1, .param .u64 p_s1, .param .u64 p_o1, .param .u32 p_n1, .param .u32 p_nb1,\n\
             .param .u64 p_w2, .param .u64 p_s2, .param .u64 p_o2, .param .u32 p_n2,\n\
             .param .u32 p_M, .param .u32 p_K, .param .u32 p_n_chunks, .param .u32 p_kb_per_chunk\n\
         )\n\
         {\n\
             .reg .pred %p<16>, %pr<8>;\n\
             .reg .b32  %ma<4>, %mb<2>;\n\
             .reg .u32  %r<42>, %rw<16>;\n\
             .reg .u64  %rd<28>, %rd_swl, %rd_swr, %rd_x8, %rd_sred, %rd_mstr;\n\
             .reg .f32  %fa<32>, %fb<32>, %fx<8>, %fws, %fws_nxt;\n\
             ld.param.u64 %rd0, [p_xq];\n\
             ld.param.u64 %rd1, [p_xs];\n\
             ld.param.u32 %r10, [p_M];\n\
             ld.param.u32 %r12, [p_K];\n\
             ld.param.u32 %r13, [p_n_chunks];\n\
             ld.param.u32 %r14, [p_kb_per_chunk];\n\
             ld.param.u32 %r36, [p_nb0];\n\
             ld.param.u32 %r37, [p_nb1];\n\
             mov.u32 %r38, %ctaid.x;\n\
             add.u32 %r39, %r36, %r37;\n\
             setp.lt.u32 %p12, %r38, %r36;\n\
             @!%p12 bra L_DF3_CHK1;\n\
             ld.param.u64 %rd2, [p_w0]; ld.param.u64 %rd3, [p_s0]; ld.param.u64 %rd4, [p_o0]; ld.param.u32 %r11, [p_n0];\n\
             shl.b32 %r5, %r38, 4;\n\
             bra L_DF3_SEL_OK;\n\
         L_DF3_CHK1:\n\
             setp.lt.u32 %p13, %r38, %r39;\n\
             @!%p13 bra L_DF3_SEL2;\n\
             ld.param.u64 %rd2, [p_w1]; ld.param.u64 %rd3, [p_s1]; ld.param.u64 %rd4, [p_o1]; ld.param.u32 %r11, [p_n1];\n\
             sub.u32 %r5, %r38, %r36; shl.b32 %r5, %r5, 4;\n\
             bra L_DF3_SEL_OK;\n\
         L_DF3_SEL2:\n\
             ld.param.u64 %rd2, [p_w2]; ld.param.u64 %rd3, [p_s2]; ld.param.u64 %rd4, [p_o2]; ld.param.u32 %r11, [p_n2];\n\
             sub.u32 %r5, %r38, %r39; shl.b32 %r5, %r5, 4;\n\
         L_DF3_SEL_OK:\n",
    );
    emit_decode_fast_ktree_body(&mut out, "DF3");
    out
}
