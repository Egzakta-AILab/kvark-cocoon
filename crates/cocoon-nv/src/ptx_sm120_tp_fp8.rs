//! Deterministic PCIe Tensor Parallelism AllReduce & Blackwell/Ada Native FP8 `m16n8k32`
//! 8-Chunk Canonical Binary-Tree GEMM Kernels (`ptx_sm120_tp_fp8.rs`).
//!
//! Brand-new PTX module: leaves every frozen Hopper PTX module hash and H200 `Qwen4` 0-ULP
//! numerics untouched.
//!
//! 1. Portable `sm_80`+ Zero-Sync Graph-Capturable PCIe TP Communication Kernels (`build_tp_comm_ptx`):
//!    - `tp_pcie_allreduce_sum_f32_1cta` - Single-CTA fused write-through scatter + sys-scope
//!      release/acquire barrier + canonical binary-tree F32 sum (`((r0+r1)+(r2+r3))+((r4+r5)+(r6+r7))`)
//!      for low-latency decode (`count <= 8192`).
//!    - `tp_pcie_scatter_f32`            - Multi-CTA coalesced `st.global.wt.v4.f32` copy to mapped
//!      host slab (or slice gather for sharded LM head / broadcast).
//!    - `tp_pcie_barrier_sys`            - 1-thread `membar.sys` + `st.release.sys` / `ld.acquire.sys`
//!      cross-GPU barrier inside CUDA Graphs.
//!    - `tp_pcie_reduce_tree_f32`        - Multi-CTA `ld.global.cv.v4.f32` canonical binary-tree F32
//!      reduction across `world in {1, 2, 4, 8}` slices (also used for local prefill `n_chunks` tree).
//!
//! 2. Native FP8 Tensor Core (`sm_89`/`sm_120`/`sm_121`) 8-Chunk Canonical Binary-Tree Kernels
//!    (`build_sm120_fp8_ktree_ptx`, never loaded on Hopper `use_hopper_wgmma`):
//!    - `sm120_fp8_decode_preq_bm64_bn16_ktree_f32`        - `BM=64, BN=16`, `n_chunks in {1,2,4,8}`
//!      contiguous K-chunks + SMEM canonical binary-tree reduction (`1x` W read for `M=1..64`,
//!      0-ULP batch-invariant `M=1..64`, 0-ULP `TP=1==2==4==8`).
//!    - `sm120_fp8_decode_preq_multi3_bm64_bn16_ktree_f32` - Fused 2- or 3-matrix decode sharing
//!      pre-quantized `(xq, xs)` (`Q+K+V`, `QKV+Z`, `Gate+Up`).
//!    - `sm120_fp8_prefill_preq_64x128_ktree_f32`          - `64M x 128N x 128K` chunked prefill
//!      (`gridDim.z = n_chunks`) producing 0-ULP identical chunk partials to decode.

use std::fmt::Write;

/// Canonical LF-normalized source bytes for deterministic Rule-5 PTX module hashing.
pub fn source_lf_bytes() -> Vec<u8> {
    include_str!("ptx_sm120_tp_fp8.rs")
        .replace("\r\n", "\n")
        .into_bytes()
}

/// Emit canonical binary-tree reduction across `world in {1, 2, 4, 8}` `v4.f32` vectors
/// loaded from `slab_base + r * slab_stride + byte_off` into `%f0..%f3`.
/// Clobbers `%rd_t`, `%f4..%f15`, `%g0..%g15`, `%p_w`.
fn emit_tree_reduce_v4(out: &mut String, pfx: &str, slab_base: &str, slab_stride: &str, byte_off: &str, world_reg: &str) {
    let _ = writeln!(
        out,
        "    add.u64 %rd_t, {slab_base}, {byte_off};\n\
         \x20   ld.global.cv.v4.f32 {{%f0, %f1, %f2, %f3}}, [%rd_t];\n\
         \x20   setp.eq.u32 %p_w, {world_reg}, 1; @%p_w bra L_{pfx}_DONE;\n\
         \x20   add.u64 %rd_t, %rd_t, {slab_stride};\n\
         \x20   ld.global.cv.v4.f32 {{%f4, %f5, %f6, %f7}}, [%rd_t];\n\
         \x20   add.rn.f32 %f0, %f0, %f4; add.rn.f32 %f1, %f1, %f5;\n\
         \x20   add.rn.f32 %f2, %f2, %f6; add.rn.f32 %f3, %f3, %f7;\n\
         \x20   setp.eq.u32 %p_w, {world_reg}, 2; @%p_w bra L_{pfx}_DONE;\n\
         \x20   add.u64 %rd_t, %rd_t, {slab_stride};\n\
         \x20   ld.global.cv.v4.f32 {{%f4, %f5, %f6, %f7}}, [%rd_t];\n\
         \x20   add.u64 %rd_t, %rd_t, {slab_stride};\n\
         \x20   ld.global.cv.v4.f32 {{%f8, %f9, %f10, %f11}}, [%rd_t];\n\
         \x20   add.rn.f32 %f4, %f4, %f8;  add.rn.f32 %f5, %f5, %f9;\n\
         \x20   add.rn.f32 %f6, %f6, %f10; add.rn.f32 %f7, %f7, %f11;\n\
         \x20   add.rn.f32 %f0, %f0, %f4;  add.rn.f32 %f1, %f1, %f5;\n\
         \x20   add.rn.f32 %f2, %f2, %f6;  add.rn.f32 %f3, %f3, %f7;\n\
         \x20   setp.eq.u32 %p_w, {world_reg}, 4; @%p_w bra L_{pfx}_DONE;\n\
         \x20   // world == 8: ((r4+r5) + (r6+r7)) added to ((r0+r1)+(r2+r3))\n\
         \x20   add.u64 %rd_t, %rd_t, {slab_stride};\n\
         \x20   ld.global.cv.v4.f32 {{%f4, %f5, %f6, %f7}}, [%rd_t];\n\
         \x20   add.u64 %rd_t, %rd_t, {slab_stride};\n\
         \x20   ld.global.cv.v4.f32 {{%f8, %f9, %f10, %f11}}, [%rd_t];\n\
         \x20   add.rn.f32 %f4, %f4, %f8;  add.rn.f32 %f5, %f5, %f9;\n\
         \x20   add.rn.f32 %f6, %f6, %f10; add.rn.f32 %f7, %f7, %f11;\n\
         \x20   add.u64 %rd_t, %rd_t, {slab_stride};\n\
         \x20   ld.global.cv.v4.f32 {{%f8, %f9, %f10, %f11}}, [%rd_t];\n\
         \x20   add.u64 %rd_t, %rd_t, {slab_stride};\n\
         \x20   ld.global.cv.v4.f32 {{%f12, %f13, %f14, %f15}}, [%rd_t];\n\
         \x20   add.rn.f32 %f8, %f8, %f12;   add.rn.f32 %f9, %f9, %f13;\n\
         \x20   add.rn.f32 %f10, %f10, %f14; add.rn.f32 %f11, %f11, %f15;\n\
         \x20   add.rn.f32 %f4, %f4, %f8;    add.rn.f32 %f5, %f5, %f9;\n\
         \x20   add.rn.f32 %f6, %f6, %f10;   add.rn.f32 %f7, %f7, %f11;\n\
         \x20   add.rn.f32 %f0, %f0, %f4;    add.rn.f32 %f1, %f1, %f5;\n\
         \x20   add.rn.f32 %f2, %f2, %f6;    add.rn.f32 %f3, %f3, %f7;\n\
         L_{pfx}_DONE:"
    );
}

/// Emit canonical binary-tree reduction for a single scalar `f32` into `%f0`.
fn emit_tree_reduce_f32(out: &mut String, pfx: &str, slab_base: &str, slab_stride: &str, byte_off: &str, world_reg: &str) {
    let _ = writeln!(
        out,
        "    add.u64 %rd_t, {slab_base}, {byte_off};\n\
         \x20   ld.global.cv.f32 %f0, [%rd_t];\n\
         \x20   setp.eq.u32 %p_w, {world_reg}, 1; @%p_w bra L_{pfx}_SDONE;\n\
         \x20   add.u64 %rd_t, %rd_t, {slab_stride}; ld.global.cv.f32 %f4, [%rd_t];\n\
         \x20   add.rn.f32 %f0, %f0, %f4;\n\
         \x20   setp.eq.u32 %p_w, {world_reg}, 2; @%p_w bra L_{pfx}_SDONE;\n\
         \x20   add.u64 %rd_t, %rd_t, {slab_stride}; ld.global.cv.f32 %f4, [%rd_t];\n\
         \x20   add.u64 %rd_t, %rd_t, {slab_stride}; ld.global.cv.f32 %f8, [%rd_t];\n\
         \x20   add.rn.f32 %f4, %f4, %f8; add.rn.f32 %f0, %f0, %f4;\n\
         \x20   setp.eq.u32 %p_w, {world_reg}, 4; @%p_w bra L_{pfx}_SDONE;\n\
         \x20   add.u64 %rd_t, %rd_t, {slab_stride}; ld.global.cv.f32 %f4, [%rd_t];\n\
         \x20   add.u64 %rd_t, %rd_t, {slab_stride}; ld.global.cv.f32 %f8, [%rd_t];\n\
         \x20   add.rn.f32 %f4, %f4, %f8;\n\
         \x20   add.u64 %rd_t, %rd_t, {slab_stride}; ld.global.cv.f32 %f8, [%rd_t];\n\
         \x20   add.u64 %rd_t, %rd_t, {slab_stride}; ld.global.cv.f32 %f12, [%rd_t];\n\
         \x20   add.rn.f32 %f8, %f8, %f12; add.rn.f32 %f4, %f4, %f8;\n\
         \x20   add.rn.f32 %f0, %f0, %f4;\n\
         L_{pfx}_SDONE:"
    );
}

/// Build portable `sm_80` PTX for zero-sync PCIe TP communication (`1, 2, 4, 8` GPUs).
pub fn build_tp_comm_ptx() -> String {
    let mut out = String::with_capacity(24 * 1024);
    out.push_str(
        ".version 8.0\n\
         .target sm_80\n\
         .address_size 64\n\n\
         // ============================================================================\n\
         // 1. tp_pcie_allreduce_sum_f32_1cta (Grid: 1, Block: 256)\n\
         //    Fused low-latency PCIe AllReduce for count <= 8192 inside CUDA Graphs.\n\
         // ============================================================================\n\
         .visible .entry tp_pcie_allreduce_sum_f32_1cta(\n\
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
             .reg .pred %p<4>, %p_w;\n\
             .reg .u32  %r<14>;\n\
             .reg .u64  %rd<10>, %rd_t;\n\
             .reg .f32  %f<16>;\n\
             ld.param.u32 %r6, [p_world];\n\
             setp.le.u32 %p0, %r6, 1; @%p0 bra L_AR1_EXIT;\n\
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
             // Phase 1: Scatter local -> my_slab (write-through straight to host RAM)\n\
             mov.u32 %r3, %r0;\n\
         L_AR1_SCAT:\n\
             setp.ge.u32 %p0, %r3, %r1; @%p0 bra L_AR1_STAIL;\n\
             cvt.u64.u32 %rd6, %r3; shl.b64 %rd6, %rd6, 4;\n\
             add.u64 %rd7, %rd0, %rd6; ld.global.v4.f32 {%f0, %f1, %f2, %f3}, [%rd7];\n\
             add.u64 %rd8, %rd5, %rd6; st.global.wt.v4.f32 [%rd8], {%f0, %f1, %f2, %f3};\n\
             add.u32 %r3, %r3, 256;\n\
             bra L_AR1_SCAT;\n\
         L_AR1_STAIL:\n\
             setp.lt.u32 %p0, %r0, %r2; @!%p0 bra L_AR1_BAR;\n\
             shl.b32 %r4, %r1, 2; add.u32 %r4, %r4, %r0;\n\
             cvt.u64.u32 %rd6, %r4; shl.b64 %rd6, %rd6, 2;\n\
             add.u64 %rd7, %rd0, %rd6; ld.global.f32 %f0, [%rd7];\n\
             add.u64 %rd8, %rd5, %rd6; st.global.wt.f32 [%rd8], %f0;\n\
         L_AR1_BAR:\n\
             bar.sync 0;\n\
             setp.ne.u32 %p0, %r0, 0; @%p0 bra L_AR1_BAR_WAIT;\n\
             ld.global.cv.u32 %r8, [%rd4];\n\
             membar.sys;\n\
             cvt.u64.u32 %rd6, %r5; shl.b64 %rd6, %rd6, 2; add.u64 %rd6, %rd3, %rd6;\n\
             st.release.sys.global.u32 [%rd6], %r8;\n\
             mov.u32 %r9, 0;\n\
         L_AR1_PEER:\n\
             setp.ge.u32 %p0, %r9, %r6; @%p0 bra L_AR1_BAR_WAIT;\n\
             cvt.u64.u32 %rd7, %r9; shl.b64 %rd7, %rd7, 2; add.u64 %rd7, %rd3, %rd7;\n\
             mov.u32 %r10, 0;\n\
         L_AR1_SPIN:\n\
             ld.acquire.sys.global.u32 %r11, [%rd7];\n\
             setp.ge.u32 %p1, %r11, %r8; @%p1 bra L_AR1_PEER_OK;\n\
             add.u32 %r10, %r10, 1;\n\
             setp.ge.u32 %p2, %r10, 50000000; @%p2 bra L_AR1_PEER_OK;\n\
             nanosleep.u32 100;\n\
             bra L_AR1_SPIN;\n\
         L_AR1_PEER_OK:\n\
             add.u32 %r9, %r9, 1;\n\
             bra L_AR1_PEER;\n\
         L_AR1_BAR_WAIT:\n\
             bar.sync 0;\n\
             // Phase 3: Canonical binary-tree reduce slab[0..world) -> local\n\
             mov.u32 %r3, %r0;\n\
         L_AR1_RED:\n\
             setp.ge.u32 %p0, %r3, %r1; @%p0 bra L_AR1_RTAIL;\n\
             cvt.u64.u32 %rd6, %r3; shl.b64 %rd6, %rd6, 4;\n",
    );
    emit_tree_reduce_v4(&mut out, "AR1V", "%rd1", "%rd2", "%rd6", "%r6");
    out.push_str(
        "    add.u64 %rd7, %rd0, %rd6;\n\
             st.global.v4.f32 [%rd7], {%f0, %f1, %f2, %f3};\n\
             add.u32 %r3, %r3, 256;\n\
             bra L_AR1_RED;\n\
         L_AR1_RTAIL:\n\
             setp.lt.u32 %p0, %r0, %r2; @!%p0 bra L_AR1_EXIT;\n\
             shl.b32 %r4, %r1, 2; add.u32 %r4, %r4, %r0;\n\
             cvt.u64.u32 %rd6, %r4; shl.b64 %rd6, %rd6, 2;\n",
    );
    emit_tree_reduce_f32(&mut out, "AR1S", "%rd1", "%rd2", "%rd6", "%r6");
    out.push_str(
        "    add.u64 %rd7, %rd0, %rd6;\n\
             st.global.f32 [%rd7], %f0;\n\
         L_AR1_EXIT:\n\
             ret;\n\
         }\n\n\
         // ============================================================================\n\
         // 2. tp_pcie_scatter_f32 (Grid: ceil(count/1024), Block: 256)\n\
         //    High-bandwidth multi-CTA write-through copy (src -> dst).\n\
         // ============================================================================\n\
         .visible .entry tp_pcie_scatter_f32(\n\
             .param .u64 p_src,\n\
             .param .u64 p_dst,\n\
             .param .u32 p_count\n\
         )\n\
         {\n\
             .reg .pred %p<2>;\n\
             .reg .u32  %r<6>;\n\
             .reg .u64  %rd<5>;\n\
             .reg .f32  %f<4>;\n\
             ld.param.u64 %rd0, [p_src];\n\
             ld.param.u64 %rd1, [p_dst];\n\
             ld.param.u32 %r0, [p_count];\n\
             shr.u32 %r1, %r0, 2;\n\
             mov.u32 %r2, %ctaid.x; shl.b32 %r2, %r2, 8; mov.u32 %r3, %tid.x; add.u32 %r2, %r2, %r3;\n\
             setp.lt.u32 %p0, %r2, %r1; @!%p0 bra L_SCAT_TAIL;\n\
             cvt.u64.u32 %rd2, %r2; shl.b64 %rd2, %rd2, 4;\n\
             add.u64 %rd3, %rd0, %rd2; ld.global.v4.f32 {%f0, %f1, %f2, %f3}, [%rd3];\n\
             add.u64 %rd4, %rd1, %rd2; st.global.wt.v4.f32 [%rd4], {%f0, %f1, %f2, %f3};\n\
         L_SCAT_TAIL:\n\
             and.b32 %r4, %r0, 3;\n\
             setp.lt.u32 %p0, %r2, %r4; @!%p0 bra L_SCAT_EXIT;\n\
             shl.b32 %r5, %r1, 2; add.u32 %r5, %r5, %r2;\n\
             cvt.u64.u32 %rd2, %r5; shl.b64 %rd2, %rd2, 2;\n\
             add.u64 %rd3, %rd0, %rd2; ld.global.f32 %f0, [%rd3];\n\
             add.u64 %rd4, %rd1, %rd2; st.global.wt.f32 [%rd4], %f0;\n\
         L_SCAT_EXIT:\n\
             ret;\n\
         }\n\n\
         // ============================================================================\n\
         // 3. tp_pcie_barrier_sys (Grid: 1, Block: 1)\n\
         //    Cross-GPU system-scope barrier inside CUDA Graphs.\n\
         // ============================================================================\n\
         .visible .entry tp_pcie_barrier_sys(\n\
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
             setp.le.u32 %p0, %r1, 1; @%p0 bra L_BAR_EXIT;\n\
             ld.param.u64 %rd0, [p_flags];\n\
             ld.param.u64 %rd1, [p_epoch];\n\
             ld.param.u32 %r0, [p_rank];\n\
             ld.global.cv.u32 %r2, [%rd1];\n\
             membar.sys;\n\
             cvt.u64.u32 %rd2, %r0; shl.b64 %rd2, %rd2, 2; add.u64 %rd2, %rd0, %rd2;\n\
             st.release.sys.global.u32 [%rd2], %r2;\n\
             mov.u32 %r3, 0;\n\
         L_BAR_PEER:\n\
             setp.ge.u32 %p0, %r3, %r1; @%p0 bra L_BAR_EXIT;\n\
             cvt.u64.u32 %rd3, %r3; shl.b64 %rd3, %rd3, 2; add.u64 %rd3, %rd0, %rd3;\n\
             mov.u32 %r4, 0;\n\
         L_BAR_SPIN:\n\
             ld.acquire.sys.global.u32 %r5, [%rd3];\n\
             setp.ge.u32 %p1, %r5, %r2; @%p1 bra L_BAR_OK;\n\
             add.u32 %r4, %r4, 1;\n\
             setp.ge.u32 %p2, %r4, 50000000; @%p2 bra L_BAR_OK;\n\
             nanosleep.u32 100;\n\
             bra L_BAR_SPIN;\n\
         L_BAR_OK:\n\
             add.u32 %r3, %r3, 1;\n\
             bra L_BAR_PEER;\n\
         L_BAR_EXIT:\n\
             ret;\n\
         }\n\n\
         // ============================================================================\n\
         // 4. tp_pcie_reduce_tree_f32 (Grid: ceil(count/1024), Block: 256)\n\
         //    High-bandwidth multi-CTA canonical binary-tree reduction over 1/2/4/8 slices.\n\
         // ============================================================================\n\
         .visible .entry tp_pcie_reduce_tree_f32(\n\
             .param .u64 p_slab,\n\
             .param .u64 p_slab_stride,\n\
             .param .u64 p_dst,\n\
             .param .u32 p_world,\n\
             .param .u32 p_count\n\
         )\n\
         {\n\
             .reg .pred %p<2>, %p_w;\n\
             .reg .u32  %r<7>;\n\
             .reg .u64  %rd<6>, %rd_t;\n\
             .reg .f32  %f<16>;\n\
             ld.param.u64 %rd0, [p_slab];\n\
             ld.param.u64 %rd1, [p_slab_stride];\n\
             ld.param.u64 %rd2, [p_dst];\n\
             ld.param.u32 %r6, [p_world];\n\
             ld.param.u32 %r0, [p_count];\n\
             shr.u32 %r1, %r0, 2;\n\
             mov.u32 %r2, %ctaid.x; shl.b32 %r2, %r2, 8; mov.u32 %r3, %tid.x; add.u32 %r2, %r2, %r3;\n\
             setp.lt.u32 %p0, %r2, %r1; @!%p0 bra L_REDT_TAIL;\n\
             cvt.u64.u32 %rd3, %r2; shl.b64 %rd3, %rd3, 4;\n",
    );
    emit_tree_reduce_v4(&mut out, "REDTV", "%rd0", "%rd1", "%rd3", "%r6");
    out.push_str(
        "    add.u64 %rd4, %rd2, %rd3;\n\
             st.global.v4.f32 [%rd4], {%f0, %f1, %f2, %f3};\n\
         L_REDT_TAIL:\n\
             and.b32 %r4, %r0, 3;\n\
             setp.lt.u32 %p0, %r2, %r4; @!%p0 bra L_REDT_EXIT;\n\
             shl.b32 %r5, %r1, 2; add.u32 %r5, %r5, %r2;\n\
             cvt.u64.u32 %rd3, %r5; shl.b64 %rd3, %rd3, 2;\n",
    );
    emit_tree_reduce_f32(&mut out, "REDTS", "%rd0", "%rd1", "%rd3", "%r6");
    out.push_str(
        "    add.u64 %rd4, %rd2, %rd3;\n\
             st.global.f32 [%rd4], %f0;\n\
         L_REDT_EXIT:\n\
             ret;\n\
         }\n",
    );
    out
}

/// Helper to emit the shared body of `sm120_fp8_decode_preq_{single,multi3}_bm64_bn16_ktree_f32`.
/// Expects registers already set up:
///   `%rd0 = xq`, `%rd1 = xs`, `%rd2 = w`, `%rd3 = ws`, `%rd4 = out`
///   `%r5 = cta_n`, `%r10 = M`, `%r11 = N`, `%r12 = K`, `%r13 = n_chunks`, `%r14 = kb_per_chunk`
fn emit_decode_preq_ktree_body(out: &mut String, pfx: &str) {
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
             // W-scale & X-scale row bases (kb_total = K >> 7)\n\
             shr.u32 %r15, %r12, 7;\n\
             shr.u32 %r22, %r5, 7;\n\
             mul.wide.u32 %rd6, %r22, %r15; shl.b64 %rd6, %rd6, 2; add.u64 %rd6, %rd3, %rd6;\n\
             // Contiguous canonical K-chunk range for warp %r1: [kb_start, kb_end)\n\
             mul.lo.u32 %r25, %r1, %r14;\n\
             add.u32 %r27, %r25, %r14;\n",
    );
    for i in 0..32 {
        let _ = writeln!(out, "    mov.f32 %fa{i}, 0.0;");
    }
    let _ = writeln!(
        out,
        "L_{pfx}_KB:\n\
         \x20   setp.ge.u32 %p1, %r25, %r27;\n\
         \x20   @%p1 bra L_{pfx}_RED;\n\
         \x20   cvt.u64.u32 %rd10, %r25; shl.b64 %rd10, %rd10, 2; add.u64 %rd10, %rd6, %rd10;\n\
         \x20   ld.global.nc.f32 %fws, [%rd10];\n\
         \x20   shl.b32 %r28, %r25, 7; cvt.u64.u32 %rd20, %r28; add.u64 %rd20, %rd5, %rd20;\n\
         \x20   mov.u32 %rw0, 0; mov.u32 %rw1, 0; mov.u32 %rw2, 0; mov.u32 %rw3, 0;\n\
         \x20   mov.u32 %rw4, 0; mov.u32 %rw5, 0; mov.u32 %rw6, 0; mov.u32 %rw7, 0;\n\
         \x20   @%p9 ld.global.nc.v4.u32 {{%rw0, %rw1, %rw2, %rw3}}, [%rd20 +  0];\n\
         \x20   @%p9 ld.global.nc.v4.u32 {{%rw4, %rw5, %rw6, %rw7}}, [%rd20 + 16];\n\
         \x20   st.shared.v4.u32 [%rd_swl +  0], {{%rw0, %rw1, %rw2, %rw3}};\n\
         \x20   st.shared.v4.u32 [%rd_swl + 16], {{%rw4, %rw5, %rw6, %rw7}};\n\
         \x20   mov.u32 %rw0, 0; mov.u32 %rw1, 0; mov.u32 %rw2, 0; mov.u32 %rw3, 0;\n\
         \x20   mov.u32 %rw4, 0; mov.u32 %rw5, 0; mov.u32 %rw6, 0; mov.u32 %rw7, 0;\n\
         \x20   @%p9 ld.global.nc.v4.u32 {{%rw0, %rw1, %rw2, %rw3}}, [%rd20 + 32];\n\
         \x20   @%p9 ld.global.nc.v4.u32 {{%rw4, %rw5, %rw6, %rw7}}, [%rd20 + 48];\n\
         \x20   st.shared.v4.u32 [%rd_swl + 32], {{%rw0, %rw1, %rw2, %rw3}};\n\
         \x20   st.shared.v4.u32 [%rd_swl + 48], {{%rw4, %rw5, %rw6, %rw7}};\n\
         \x20   bar.warp.sync 0xffffffff;\n\
         \x20   cvt.u64.u32 %rd24, %r28; add.u64 %rd24, %rd7, %rd24;\n\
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
        // Apply per-row X-scale * W-scale identically to sm120_fp8_prefill_preq_64x128_f32!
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
        let _ = writeln!(out, "    add.u32 %r25, %r25, 1; bra L_{pfx}_KB;");
    }

    // Epilogue: canonical binary tree across n_chunks warps (1, 2, 4, or 8)!
    let _ = writeln!(
        out,
        "L_{pfx}_RED:\n\
         \x20   setp.eq.u32 %p1, %r13, 1; @%p1 bra L_{pfx}_STORE;\n\
         \x20   bar.sync 0;\n\
         \x20   // Store each warp's active M-tiles to s_buf: ((w*8 + mt)*32 + lane)*16\n\
         \x20   shl.b32 %r28, %r1, 8; add.u32 %r28, %r28, %r2; shl.b32 %r28, %r28, 4;\n\
         \x20   cvt.u64.u32 %rd_sred, %r28; add.u64 %rd_sred, %rd8, %rd_sred;"
    );
    for mt in 0..8usize {
        let c = mt * 4;
        let off = mt * 512;
        let _ = writeln!(
            out,
            "    setp.lt.u32 %p2, {mt}, %r35;\n\
             \x20   @%p2 st.shared.v4.f32 [%rd_sred + {off}], {{%fa{c0}, %fa{c1}, %fa{c2}, %fa{c3}}};",
            c0 = c, c1 = c + 1, c2 = c + 2, c3 = c + 3
        );
    }
    let _ = writeln!(
        out,
        "    bar.sync 0;\n\
         \x20   setp.ne.u32 %p1, %r1, 0; @%p1 bra L_{pfx}_EXIT;\n\
         \x20   // Warp 0 reduces n_chunks in exact binary tree: stride between warps = 4096 B"
    );
    for mt in 0..8usize {
        let c = mt * 4;
        let off = mt * 512;
        let lbl = format!("{pfx}_TR{mt}");
        let _ = writeln!(
            out,
            "    setp.ge.u32 %p2, {mt}, %r35; @%p2 bra L_{lbl}_DN;\n\
             \x20   add.u64 %rd20, %rd_sred, {off};\n\
             \x20   ld.shared.v4.f32 {{%fx0, %fx1, %fx2, %fx3}}, [%rd20 +  4096];\n\
             \x20   add.rn.f32 %fa{c0}, %fa{c0}, %fx0; add.rn.f32 %fa{c1}, %fa{c1}, %fx1;\n\
             \x20   add.rn.f32 %fa{c2}, %fa{c2}, %fx2; add.rn.f32 %fa{c3}, %fa{c3}, %fx3;\n\
             \x20   setp.eq.u32 %p3, %r13, 2; @%p3 bra L_{lbl}_DN;\n\
             \x20   ld.shared.v4.f32 {{%fx0, %fx1, %fx2, %fx3}}, [%rd20 +  8192];\n\
             \x20   ld.shared.v4.f32 {{%fx4, %fx5, %fx6, %fx7}}, [%rd20 + 12288];\n\
             \x20   add.rn.f32 %fx0, %fx0, %fx4; add.rn.f32 %fx1, %fx1, %fx5;\n\
             \x20   add.rn.f32 %fx2, %fx2, %fx6; add.rn.f32 %fx3, %fx3, %fx7;\n\
             \x20   add.rn.f32 %fa{c0}, %fa{c0}, %fx0; add.rn.f32 %fa{c1}, %fa{c1}, %fx1;\n\
             \x20   add.rn.f32 %fa{c2}, %fa{c2}, %fx2; add.rn.f32 %fa{c3}, %fa{c3}, %fx3;\n\
             \x20   setp.eq.u32 %p3, %r13, 4; @%p3 bra L_{lbl}_DN;\n\
             \x20   ld.shared.v4.f32 {{%fx0, %fx1, %fx2, %fx3}}, [%rd20 + 16384];\n\
             \x20   ld.shared.v4.f32 {{%fx4, %fx5, %fx6, %fx7}}, [%rd20 + 20480];\n\
             \x20   add.rn.f32 %fx0, %fx0, %fx4; add.rn.f32 %fx1, %fx1, %fx5;\n\
             \x20   add.rn.f32 %fx2, %fx2, %fx6; add.rn.f32 %fx3, %fx3, %fx7;\n\
             \x20   ld.shared.v4.f32 {{%fb0, %fb1, %fb2, %fb3}}, [%rd20 + 24576];\n\
             \x20   ld.shared.v4.f32 {{%fb4, %fb5, %fb6, %fb7}}, [%rd20 + 28672];\n\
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

    // Store warp 0's reduced output to global out[M, N]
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

/// Build native `sm_89`+ (`Ada` / `Blackwell sm_120` / `sm_121`) FP8 `m16n8k32` 8-chunk
/// canonical binary-tree decode + multi3 + prefill kernels.
pub fn build_sm120_fp8_ktree_ptx() -> String {
    let mut out = String::with_capacity(64 * 1024);
    out.push_str(
        ".version 8.4\n\
         .target sm_89\n\
         .address_size 64\n\n\
         // ============================================================================\n\
         // 1. sm120_fp8_decode_preq_bm64_bn16_ktree_f32\n\
         //    Grid: (ceil(N/16), ceil(M/64), 1), Block: (n_chunks * 32, 1, 1)\n\
         // ============================================================================\n\
         .visible .entry sm120_fp8_decode_preq_bm64_bn16_ktree_f32(\n\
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
             .shared .align 16 .b8 s_buf[32768];\n\
             .reg .pred %p<12>, %pr<8>;\n\
             .reg .b32  %ma<4>, %mb<2>;\n\
             .reg .u32  %r<38>, %rw<8>;\n\
             .reg .u64  %rd<28>, %rd_swl, %rd_swr, %rd_x8, %rd_sred;\n\
             .reg .f32  %fa<32>, %fb<32>, %fx<8>, %fws;\n\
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
    emit_decode_preq_ktree_body(&mut out, "DK1");

    out.push_str(
        "\n// ============================================================================\n\
         // 2. sm120_fp8_decode_preq_multi3_bm64_bn16_ktree_f32\n\
         //    Grid: (nb0 + nb1 + nb2, ceil(M/64), 1), Block: (n_chunks * 32, 1, 1)\n\
         // ============================================================================\n\
         .visible .entry sm120_fp8_decode_preq_multi3_bm64_bn16_ktree_f32(\n\
             .param .u64 p_xq, .param .u64 p_xs,\n\
             .param .u64 p_w0, .param .u64 p_s0, .param .u64 p_o0, .param .u32 p_n0, .param .u32 p_nb0,\n\
             .param .u64 p_w1, .param .u64 p_s1, .param .u64 p_o1, .param .u32 p_n1, .param .u32 p_nb1,\n\
             .param .u64 p_w2, .param .u64 p_s2, .param .u64 p_o2, .param .u32 p_n2,\n\
             .param .u32 p_M, .param .u32 p_K, .param .u32 p_n_chunks, .param .u32 p_kb_per_chunk\n\
         )\n\
         {\n\
             .shared .align 16 .b8 s_buf[32768];\n\
             .reg .pred %p<14>, %pr<8>;\n\
             .reg .b32  %ma<4>, %mb<2>;\n\
             .reg .u32  %r<42>, %rw<8>;\n\
             .reg .u64  %rd<28>, %rd_swl, %rd_swr, %rd_x8, %rd_sred;\n\
             .reg .f32  %fa<32>, %fb<32>, %fx<8>, %fws;\n\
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
             setp.lt.u32 %p10, %r38, %r36;\n\
             @!%p10 bra L_DK3_CHK1;\n\
             ld.param.u64 %rd2, [p_w0]; ld.param.u64 %rd3, [p_s0]; ld.param.u64 %rd4, [p_o0]; ld.param.u32 %r11, [p_n0];\n\
             shl.b32 %r5, %r38, 4;\n\
             bra L_DK3_SEL_OK;\n\
         L_DK3_CHK1:\n\
             setp.lt.u32 %p11, %r38, %r39;\n\
             @!%p11 bra L_DK3_SEL2;\n\
             ld.param.u64 %rd2, [p_w1]; ld.param.u64 %rd3, [p_s1]; ld.param.u64 %rd4, [p_o1]; ld.param.u32 %r11, [p_n1];\n\
             sub.u32 %r5, %r38, %r36; shl.b32 %r5, %r5, 4;\n\
             bra L_DK3_SEL_OK;\n\
         L_DK3_SEL2:\n\
             ld.param.u64 %rd2, [p_w2]; ld.param.u64 %rd3, [p_s2]; ld.param.u64 %rd4, [p_o2]; ld.param.u32 %r11, [p_n2];\n\
             sub.u32 %r5, %r38, %r39; shl.b32 %r5, %r5, 4;\n\
         L_DK3_SEL_OK:\n",
    );
    emit_decode_preq_ktree_body(&mut out, "DK3");

    // 3. sm120_fp8_prefill_preq_64x128_ktree_f32
    // Grid: (ceil(N/128), ceil(M/64), n_chunks), Block: (256, 1, 1)
    // Writes chunk c in [0..n_chunks) to out + c * chunk_stride_elems * 4 (0-ULP identical to decode!).
    out.push_str(
        "\n// ============================================================================\n\
         // 3. sm120_fp8_prefill_preq_64x128_ktree_f32 (Grid: ceil(N/128), ceil(M/64), n_chunks; Block: 256)\n\
         //    Chunked 64M x 128N x 128K native m16n8k32.e4m3.e4m3 prefill (0-ULP == decode == TP1..8).\n\
         // ============================================================================\n\
         .visible .entry sm120_fp8_prefill_preq_64x128_ktree_f32(\n\
             .param .u64 p_xq,\n\
             .param .u64 p_xs,\n\
             .param .u64 p_w,\n\
             .param .u64 p_ws,\n\
             .param .u64 p_out,\n\
             .param .u64 p_chunk_stride_bytes,\n\
             .param .u32 p_M,\n\
             .param .u32 p_N,\n\
             .param .u32 p_K,\n\
             .param .u32 p_kb_per_chunk\n\
         )\n\
         {\n\
             .shared .align 16 .b8  s_x[9216];\n\
             .shared .align 16 .b8  s_w[18432];\n\
             .shared .align 16 .f32 s_xs[64];\n\
             .reg .pred %p<16>, %px0, %px1, %pw0, %pw1, %pw2, %pw3;\n\
             .reg .b32  %ma<4>, %mb<2>;\n\
             .reg .u32  %r<44>, %rx<8>, %rw<16>;\n\
             .reg .u64  %rd<32>;\n\
             .reg .f32  %fa<32>, %fb<16>, %fx<8>;\n\
             ld.param.u64 %rd0, [p_xq];\n\
             ld.param.u64 %rd1, [p_xs];\n\
             ld.param.u64 %rd2, [p_w];\n\
             ld.param.u64 %rd3, [p_ws];\n\
             ld.param.u64 %rd4, [p_out];\n\
             ld.param.u64 %rd5, [p_chunk_stride_bytes];\n\
             ld.param.u32 %r10, [p_M];\n\
             ld.param.u32 %r11, [p_N];\n\
             ld.param.u32 %r12, [p_K];\n\
             ld.param.u32 %r40, [p_kb_per_chunk];\n\
             mov.u32 %r41, %ctaid.z;\n\
             cvt.u64.u32 %rd6, %r41; mul.lo.u64 %rd6, %rd6, %rd5; add.u64 %rd4, %rd4, %rd6;\n\
             mov.u32 %r0, %tid.x;\n\
             shr.u32 %r1, %r0, 5;\n\
             and.b32 %r2, %r0, 31;\n\
             shr.u32 %r3, %r2, 2;\n\
             and.b32 %r4, %r2, 3;\n\
             shl.b32 %r14, %r4, 1;\n\
             and.b32 %r27, %r1, 3;\n\
             shr.u32 %r28, %r1, 2;\n\
             mov.u32 %r5, %ctaid.x; shl.b32 %r5, %r5, 7;\n\
             mov.u32 %r6, %ctaid.y; shl.b32 %r6, %r6, 6;\n\
             shr.u32 %r15, %r12, 7;\n\
             shr.u32 %r13, %r5, 7;\n\
             mul.wide.u32 %rd7, %r13, %r15; shl.b64 %rd7, %rd7, 2; add.u64 %rd7, %rd3, %rd7;\n\
             and.b32 %r30, %r0, 7; shl.b32 %r30, %r30, 4;\n\
             shr.u32 %r31, %r0, 3;\n\
             cvt.u64.u32 %rd14, %r30;\n\
             add.u32 %r32, %r6, %r31; setp.lt.u32 %px0, %r32, %r10;\n\
             add.u32 %r33, %r32, 32;  setp.lt.u32 %px1, %r33, %r10;\n\
             mul.wide.u32 %rd8, %r32, %r12; add.u64 %rd8, %rd8, %rd14; add.u64 %rd8, %rd0, %rd8;\n\
             mul.wide.u32 %rd9, %r33, %r12; add.u64 %rd9, %rd9, %rd14; add.u64 %rd9, %rd0, %rd9;\n\
             add.u32 %r34, %r5, %r31; setp.lt.u32 %pw0, %r34, %r11;\n\
             add.u32 %r35, %r34, 32;  setp.lt.u32 %pw1, %r35, %r11;\n\
             add.u32 %r36, %r34, 64;  setp.lt.u32 %pw2, %r36, %r11;\n\
             add.u32 %r37, %r34, 96;  setp.lt.u32 %pw3, %r37, %r11;\n\
             mul.wide.u32 %rd10, %r34, %r12; add.u64 %rd10, %rd10, %rd14; add.u64 %rd10, %rd2, %rd10;\n\
             mul.wide.u32 %rd11, %r35, %r12; add.u64 %rd11, %rd11, %rd14; add.u64 %rd11, %rd2, %rd11;\n\
             mul.wide.u32 %rd12, %r36, %r12; add.u64 %rd12, %rd12, %rd14; add.u64 %rd12, %rd2, %rd12;\n\
             mul.wide.u32 %rd13, %r37, %r12; add.u64 %rd13, %rd13, %rd14; add.u64 %rd13, %rd2, %rd13;\n\
             setp.lt.u32 %p12, %r0, 64;\n\
             add.u32 %r38, %r6, %r0; setp.lt.u32 %p13, %r38, %r10; and.pred %p13, %p12, %p13;\n\
             mul.wide.u32 %rd15, %r38, %r15; shl.b64 %rd15, %rd15, 2; add.u64 %rd15, %rd1, %rd15;\n\
             mov.u64 %rd16, s_x;\n\
             mul.lo.u32 %r16, %r31, 144; add.u32 %r16, %r16, %r30;\n\
             cvt.u64.u32 %rd17, %r16; add.u64 %rd17, %rd16, %rd17;\n\
             mov.u64 %rd18, s_w; cvt.u64.u32 %rd19, %r16; add.u64 %rd19, %rd18, %rd19;\n\
             shl.b32 %r17, %r28, 5; add.u32 %r17, %r17, %r3;\n\
             mul.lo.u32 %r17, %r17, 144; shl.b32 %r18, %r4, 2; add.u32 %r17, %r17, %r18;\n\
             cvt.u64.u32 %rd20, %r17; add.u64 %rd20, %rd16, %rd20;\n\
             shl.b32 %r19, %r27, 5; add.u32 %r19, %r19, %r3;\n\
             mul.lo.u32 %r19, %r19, 144; add.u32 %r19, %r19, %r18;\n\
             cvt.u64.u32 %rd21, %r19; add.u64 %rd21, %rd18, %rd21;\n\
             mov.u64 %rd22, s_xs; cvt.u64.u32 %rd23, %r0; shl.b64 %rd23, %rd23, 2; add.u64 %rd23, %rd22, %rd23;\n\
             shl.b32 %r21, %r28, 5; add.u32 %r21, %r21, %r14;\n\
             cvt.u64.u32 %rd24, %r21; shl.b64 %rd24, %rd24, 2; add.u64 %rd24, %rd22, %rd24;\n",
    );
    for i in 0..32 {
        let _ = writeln!(out, "    mov.f32 %fa{i}, 0.0;");
    }
    out.push_str(
        "    mul.lo.u32 %r20, %r41, %r40;\n\
             add.u32 %r42, %r20, %r40;\n\
         L_PKT_KB:\n\
             setp.ge.u32 %p0, %r20, %r42; @%p0 bra L_PKT_EPI;\n\
             shl.b32 %r22, %r20, 7; cvt.u64.u32 %rd25, %r22;\n\
             mov.u32 %rx0, 0; mov.u32 %rx1, 0; mov.u32 %rx2, 0; mov.u32 %rx3, 0;\n\
             add.u64 %rd26, %rd8, %rd25; @%px0 ld.global.nc.v4.u32 {%rx0, %rx1, %rx2, %rx3}, [%rd26];\n\
             st.shared.v4.u32 [%rd17 +    0], {%rx0, %rx1, %rx2, %rx3};\n\
             mov.u32 %rx4, 0; mov.u32 %rx5, 0; mov.u32 %rx6, 0; mov.u32 %rx7, 0;\n\
             add.u64 %rd26, %rd9, %rd25; @%px1 ld.global.nc.v4.u32 {%rx4, %rx5, %rx6, %rx7}, [%rd26];\n\
             st.shared.v4.u32 [%rd17 + 4608], {%rx4, %rx5, %rx6, %rx7};\n\
             mov.u32 %rw0, 0; mov.u32 %rw1, 0; mov.u32 %rw2, 0; mov.u32 %rw3, 0;\n\
             add.u64 %rd26, %rd10, %rd25; @%pw0 ld.global.nc.v4.u32 {%rw0, %rw1, %rw2, %rw3}, [%rd26];\n\
             st.shared.v4.u32 [%rd19 +     0], {%rw0, %rw1, %rw2, %rw3};\n\
             mov.u32 %rw4, 0; mov.u32 %rw5, 0; mov.u32 %rw6, 0; mov.u32 %rw7, 0;\n\
             add.u64 %rd26, %rd11, %rd25; @%pw1 ld.global.nc.v4.u32 {%rw4, %rw5, %rw6, %rw7}, [%rd26];\n\
             st.shared.v4.u32 [%rd19 +  4608], {%rw4, %rw5, %rw6, %rw7};\n\
             mov.u32 %rw8, 0; mov.u32 %rw9, 0; mov.u32 %rw10, 0; mov.u32 %rw11, 0;\n\
             add.u64 %rd26, %rd12, %rd25; @%pw2 ld.global.nc.v4.u32 {%rw8, %rw9, %rw10, %rw11}, [%rd26];\n\
             st.shared.v4.u32 [%rd19 +  9216], {%rw8, %rw9, %rw10, %rw11};\n\
             mov.u32 %rw12, 0; mov.u32 %rw13, 0; mov.u32 %rw14, 0; mov.u32 %rw15, 0;\n\
             add.u64 %rd26, %rd13, %rd25; @%pw3 ld.global.nc.v4.u32 {%rw12, %rw13, %rw14, %rw15}, [%rd26];\n\
             st.shared.v4.u32 [%rd19 + 13824], {%rw12, %rw13, %rw14, %rw15};\n\
             @!%p12 bra L_PKT_SYNC;\n\
             mov.f32 %fx0, 0.0;\n\
             cvt.u64.u32 %rd26, %r20; shl.b64 %rd26, %rd26, 2; add.u64 %rd26, %rd15, %rd26;\n\
             @%p13 ld.global.nc.f32 %fx0, [%rd26];\n\
             st.shared.f32 [%rd23], %fx0;\n\
         L_PKT_SYNC:\n\
             bar.sync 0;\n\
             cvt.u64.u32 %rd26, %r20; shl.b64 %rd26, %rd26, 2; add.u64 %rd26, %rd7, %rd26;\n\
             ld.global.nc.f32 %fx4, [%rd26];\n",
    );
    for nh in 0..2usize {
        let w_base_off = nh * 2304;
        let fa_off = nh * 16;
        for i in 0..16 {
            let _ = writeln!(out, "    mov.f32 %fb{i}, 0.0;");
        }
        let _ = writeln!(
            out,
            "    add.u64 %rd27, %rd21, {w_base_off};\n\
             \x20   mov.u64 %rd28, %rd20;\n\
             \x20   mov.u32 %r23, 0;\n\
             L_PKT_SUB_{nh}:\n\
             \x20   ld.shared.b32 %ma0, [%rd27 +    0]; ld.shared.b32 %ma1, [%rd27 + 1152];\n\
             \x20   ld.shared.b32 %ma2, [%rd27 +   16]; ld.shared.b32 %ma3, [%rd27 + 1168];"
        );
        for bm in 0..4usize {
            let x_off = bm * 1152;
            let c = bm * 4;
            let _ = writeln!(
                out,
                "    ld.shared.b32 %mb0, [%rd28 + {}]; ld.shared.b32 %mb1, [%rd28 + {}];\n\
                 \x20   mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {{%fb{c0}, %fb{c1}, %fb{c2}, %fb{c3}}}, {{%ma0, %ma1, %ma2, %ma3}}, {{%mb0, %mb1}}, {{%fb{c0}, %fb{c1}, %fb{c2}, %fb{c3}}};",
                x_off, x_off + 16, c0 = c, c1 = c + 1, c2 = c + 2, c3 = c + 3
            );
        }
        let _ = writeln!(
            out,
            "    add.u64 %rd27, %rd27, 32; add.u64 %rd28, %rd28, 32;\n\
             \x20   add.u32 %r23, %r23, 1; setp.lt.u32 %p1, %r23, 4; @%p1 bra L_PKT_SUB_{nh};"
        );
        for bm in 0..4usize {
            let xs_off = bm * 32;
            let b = bm * 4;
            let a = fa_off + b;
            let _ = writeln!(
                out,
                "    ld.shared.f32 %fx5, [%rd24 + {}]; ld.shared.f32 %fx6, [%rd24 + {}];\n\
                 \x20   mul.rn.f32 %fx5, %fx5, %fx4; mul.rn.f32 %fx6, %fx6, %fx4;\n\
                 \x20   fma.rn.f32 %fa{a0}, %fb{b0}, %fx5, %fa{a0}; fma.rn.f32 %fa{a1}, %fb{b1}, %fx6, %fa{a1};\n\
                 \x20   fma.rn.f32 %fa{a2}, %fb{b2}, %fx5, %fa{a2}; fma.rn.f32 %fa{a3}, %fb{b3}, %fx6, %fa{a3};",
                xs_off, xs_off + 4, a0 = a, a1 = a + 1, a2 = a + 2, a3 = a + 3, b0 = b, b1 = b + 1, b2 = b + 2, b3 = b + 3
            );
        }
    }
    out.push_str(
        "    bar.sync 0;\n\
             add.u32 %r20, %r20, 1;\n\
             bra L_PKT_KB;\n\
         L_PKT_EPI:\n\
             shl.b32 %r29, %r28, 5; add.u32 %r29, %r6, %r29; add.u32 %r29, %r29, %r14;\n",
    );
    for nh in 0..2usize {
        let n_off = nh * 16;
        let _ = writeln!(
            out,
            "    shl.b32 %r7, %r27, 5; add.u32 %r7, %r5, %r7; add.u32 %r7, %r7, %r3; add.u32 %r7, %r7, {n_off};\n\
             \x20   add.u32 %r8, %r7, 8;\n\
             \x20   setp.lt.u32 %p2, %r7, %r11;\n\
             \x20   setp.lt.u32 %p3, %r8, %r11;"
        );
        for bm in 0..4usize {
            let m_off = bm * 8;
            let a = nh * 16 + bm * 4;
            let lbl = format!("PKTE_{nh}_{bm}");
            let _ = writeln!(
                out,
                "    add.u32 %r30, %r29, {m_off};\n\
                 \x20   setp.lt.u32 %p4, %r30, %r10; @!%p4 bra L_{lbl}_R1;\n\
                 \x20   mul.wide.u32 %rd29, %r30, %r11; cvt.u64.u32 %rd30, %r7; add.u64 %rd29, %rd29, %rd30;\n\
                 \x20   shl.b64 %rd29, %rd29, 2; add.u64 %rd29, %rd4, %rd29;\n\
                 \x20   @%p2 st.global.f32 [%rd29 +  0], %fa{a0};\n\
                 \x20   @%p3 st.global.f32 [%rd29 + 32], %fa{a2};\n\
                 L_{lbl}_R1:\n\
                 \x20   add.u32 %r30, %r30, 1;\n\
                 \x20   setp.lt.u32 %p5, %r30, %r10; @!%p5 bra L_{lbl}_DN;\n\
                 \x20   mul.wide.u32 %rd29, %r30, %r11; cvt.u64.u32 %rd30, %r7; add.u64 %rd29, %rd29, %rd30;\n\
                 \x20   shl.b64 %rd29, %rd29, 2; add.u64 %rd29, %rd4, %rd29;\n\
                 \x20   @%p2 st.global.f32 [%rd29 +  0], %fa{a1};\n\
                 \x20   @%p3 st.global.f32 [%rd29 + 32], %fa{a3};\n\
                 L_{lbl}_DN:",
                a0 = a, a1 = a + 1, a2 = a + 2, a3 = a + 3
            );
        }
    }
    out.push_str("    ret;\n}\n");
    out
}
