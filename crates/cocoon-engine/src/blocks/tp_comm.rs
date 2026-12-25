//! Work Order #3 (W4 / Arena C) — Reusable Zero-Sync Graph-Capturable PCIe Tensor Parallelism
//! Communication Block (`blocks::tp_comm`).
//!
//! Provides deterministic, 0-ULP `gpu_count`-invariant (`1 == 2 == 4 == 8`) tensor parallelism
//! over PCIe-only multi-GPU nodes (`2x/4x/8x RTX 5090`, `2x/4x/8x RTX PRO 6000 96 GB`) with:
//! - ZERO NCCL / external crates (Rule R6)
//! - ZERO NVLink / P2P driver requirement (works on GeForce RTX 5090 & dual-socket NUMA SYS links)
//! - 100% CUDA Graph capturable (`CU_MEMHOSTALLOC_PORTABLE | CU_MEMHOSTALLOC_DEVICEMAP` slab +
//!   `st.global.wt` / `membar.sys` / `st.release.sys` / `ld.acquire.sys` + canonical binary tree
//!   `((p0+p1)+(p2+p3))+((p4+p5)+(p6+p7))`).

use cocoon_core::BackendError;
use cocoon_nv::driver::{CuDevicePtr, CuStream, PinnedHostBuf};
use cocoon_nv::CocoonNvBackend;
use std::ffi::c_void;
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::Arc;

/// Maximum static barrier slots inside one forward step (supports up to 1024 2-phase barriers).
pub const TP_MAX_BARRIERS: usize = 2048;

/// Parsed multi-GPU Tensor Parallelism configuration (`COCOON_TP_GPUS=0,1,...`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TpTopology {
    /// Physical CUDA device ordinals in rank order (`len in {1, 2, 4, 8}`).
    pub gpu_ordinals: Vec<i32>,
    /// Interconnect label recorded in `/health` and Schema v3 evidence (Amendment 5 B4).
    pub interconnect_label: String,
}

impl TpTopology {
    /// Parse `COCOON_TP_GPUS` (e.g. `"0,1"`, `"0,1,2,3"`, `"0,1,2,3,4,5,6,7"`) or fallback to single GPU.
    pub fn from_env_or_single(default_ordinal: i32) -> Result<Self, String> {
        let raw = std::env::var("COCOON_TP_GPUS").ok().unwrap_or_default();
        let trimmed = raw.trim();
        let ordinals = if trimmed.is_empty() {
            vec![default_ordinal]
        } else {
            let mut out = Vec::new();
            for part in trimmed.split(',') {
                let p = part.trim();
                if p.is_empty() {
                    continue;
                }
                let ord = p
                    .parse::<i32>()
                    .map_err(|_| format!("invalid GPU ordinal '{p}' in COCOON_TP_GPUS='{trimmed}'"))?;
                if ord < 0 {
                    return Err(format!("negative GPU ordinal {ord} in COCOON_TP_GPUS"));
                }
                out.push(ord);
            }
            if out.is_empty() {
                vec![default_ordinal]
            } else {
                out
            }
        };
        Self::new(ordinals)
    }

    pub fn new(gpu_ordinals: Vec<i32>) -> Result<Self, String> {
        let g = gpu_ordinals.len();
        if !matches!(g, 1 | 2 | 4 | 8) {
            return Err(format!(
                "TpTopology requires world size in {{1, 2, 4, 8}}, got {g} ({gpu_ordinals:?})"
            ));
        }
        for i in 0..g {
            for j in (i + 1)..g {
                if gpu_ordinals[i] == gpu_ordinals[j] {
                    return Err(format!(
                        "duplicate GPU ordinal {} in TpTopology {:?}",
                        gpu_ordinals[i], gpu_ordinals
                    ));
                }
            }
        }
        let interconnect_label = if g == 1 {
            "single_gpu".to_string()
        } else {
            format!("pcie_only_zerocopy_tp{g} (NVLink unused, 8-chunk canonical binary tree)")
        };
        Ok(Self {
            gpu_ordinals,
            interconnect_label,
        })
    }

    #[inline]
    pub fn world_size(&self) -> usize {
        self.gpu_ordinals.len()
    }

    #[inline]
    pub fn is_distributed(&self) -> bool {
        self.gpu_ordinals.len() > 1
    }

    /// Number of local canonical K-chunks per GPU (`8 / world_size`), guaranteeing
    /// exact 0-ULP binary-tree equivalence across `TP = 1, 2, 4, 8`.
    #[inline]
    pub fn local_k_chunks(&self) -> u32 {
        (8 / self.world_size()) as u32
    }
}

/// Shared portable device-mapped pinned host arena owned by Rank 0 and mapped into all TP ranks.
///
/// Memory layout (all sections 256-byte aligned):
/// - `slab0_off`: `world * max_ar_elems * 4` bytes (double buffer 0 for even barriers)
/// - `slab1_off`: `world * max_ar_elems * 4` bytes (double buffer 1 for odd barriers)
/// - `logits_off`: `max_logits_elems * 4` bytes (sharded LM head gather buffer)
/// - `flags_off`: `TP_MAX_BARRIERS * 8 * 4` bytes (`u32` release/acquire flags per barrier x rank)
/// - `epoch_off`: `4` bytes (monotonic step epoch updated by host before launching graphs)
pub struct TpPcieArena {
    buf: PinnedHostBuf,
    world: usize,
    max_ar_elems: usize,
    ar_rank_stride_bytes: u64,
    slab0_off: usize,
    out0_off: usize,
    slab1_off: usize,
    out1_off: usize,
    logits_off: usize,
    flags_off: usize,
    epoch_off: usize,
    host_epoch: AtomicU32,
}

// Safety: Pinned host memory is shared across TP rank threads with explicit CUDA release/acquire
// barriers and monotonic host epoch synchronization.
unsafe impl Send for TpPcieArena {}
unsafe impl Sync for TpPcieArena {}

#[inline]
const fn align_up(v: usize, align: usize) -> usize {
    (v + align - 1) & !(align - 1)
}

impl TpPcieArena {
    /// Allocate a shared portable device-mapped host arena on Rank 0's CUDA context.
    pub fn allocate(
        nv0: &CocoonNvBackend,
        world: usize,
        max_ar_elems: usize,
        max_logits_elems: usize,
    ) -> Result<Arc<Self>, BackendError> {
        if !matches!(world, 1 | 2 | 4 | 8) {
            return Err(BackendError::Shape(format!(
                "TpPcieArena world must be 1, 2, 4, or 8, got {world}"
            )));
        }
        let ar_rank_stride_bytes = align_up(max_ar_elems.max(16) * 4, 256);
        let slab_bytes = ar_rank_stride_bytes * world;
        let slab0_off = 0usize;
        let out0_off = align_up(slab0_off + slab_bytes, 256);
        let slab1_off = align_up(out0_off + ar_rank_stride_bytes, 256);
        let out1_off = align_up(slab1_off + slab_bytes, 256);
        let logits_bytes = align_up(max_logits_elems.max(16) * 4, 256);
        let logits_off = align_up(out1_off + ar_rank_stride_bytes, 256);
        let flags_bytes = align_up(TP_MAX_BARRIERS * 8 * 4, 256);
        let flags_off = align_up(logits_off + logits_bytes, 256);
        let epoch_off = align_up(flags_off + flags_bytes, 256);
        let total_bytes = align_up(epoch_off + 256, 4096);

        let mut buf = nv0.drv.alloc_pinned_host_portable_mapped(total_bytes)?;
        // Zero flags and epoch so initial flags[b][r] == 0 and first epoch == 1.
        let flags_slice = &mut buf.as_mut_slice()[flags_off..epoch_off + 64];
        flags_slice.fill(0);

        Ok(Arc::new(Self {
            buf,
            world,
            max_ar_elems,
            ar_rank_stride_bytes: ar_rank_stride_bytes as u64,
            slab0_off,
            out0_off,
            slab1_off,
            out1_off,
            logits_off,
            flags_off,
            epoch_off,
            host_epoch: AtomicU32::new(0),
        }))
    }

    #[inline]
    pub fn host_ptr(&self) -> *mut c_void {
        self.buf.as_ptr() as *mut c_void
    }

    #[inline]
    pub fn world_size(&self) -> usize {
        self.world
    }

    #[inline]
    pub fn max_ar_elems(&self) -> usize {
        self.max_ar_elems
    }

    #[inline]
    pub fn host_slab_in(&self, buf_sel: usize) -> *mut u8 {
        let off = if (buf_sel & 1) == 0 {
            self.slab0_off
        } else {
            self.slab1_off
        };
        unsafe { (self.buf.as_ptr() as *mut u8).add(off) }
    }

    #[inline]
    pub fn host_slab_out(&self, buf_sel: usize) -> *mut u8 {
        let off = if (buf_sel & 1) == 0 {
            self.out0_off
        } else {
            self.out1_off
        };
        unsafe { (self.buf.as_ptr() as *mut u8).add(off) }
    }

    #[cfg(test)]
    #[inline]
    fn host_flags_ptr(&self, barrier_idx: usize) -> *mut u32 {
        debug_assert!(barrier_idx < TP_MAX_BARRIERS);
        unsafe { (self.buf.as_ptr() as *mut u8).add(self.flags_off + barrier_idx * 32) as *mut u32 }
    }

    /// Increment the monotonic step epoch BEFORE dispatching a synchronized step/graph
    /// across all TP rank streams.
    pub fn advance_epoch(&self) -> u32 {
        let next = self.host_epoch.fetch_add(1, Ordering::AcqRel) + 1;
        unsafe {
            let p = (self.buf.as_ptr() as *mut u8).add(self.epoch_off) as *mut u32;
            std::ptr::write_volatile(p, next);
        }
        std::sync::atomic::fence(Ordering::SeqCst);
        next
    }

    /// Map this shared arena into `nv_rank`'s CUDA context and return its rank-local handle.
    /// Also allocates a small per-rank VRAM staging buffer (`~40 MiB` max) for hardware PCIe DMA
    /// (`cuMemcpyDtoHAsync_v2` / `cuMemcpyHtoDAsync_v2`) 2-phase AllReduce on large buffers (`>= 512 KB`).
    pub fn attach_rank(
        self: &Arc<Self>,
        nv_rank: &CocoonNvBackend,
        rank: usize,
    ) -> Result<TpRankHandle, BackendError> {
        if rank >= self.world {
            return Err(BackendError::Shape(format!(
                "TP rank {rank} >= world {}",
                self.world
            )));
        }
        let base_dev_ptr = unsafe { nv_rank.drv.host_get_device_pointer(self.host_ptr()) }?;
        let (d_ar_stage, ar_stage_stride_bytes) = if self.world == 2 {
            let stride = align_up(self.max_ar_elems.max(16) * 4, 256);
            match nv_rank.drv.alloc(stride) {
                Ok(p) => (p, stride as u64),
                Err(_) => (0, 0),
            }
        } else if self.world > 2 {
            let max_shard_v4 = (self.max_ar_elems.max(16) / 4).div_ceil(self.world);
            let stride = align_up(max_shard_v4 * 16 + 16, 256);
            match nv_rank.drv.alloc(stride * self.world) {
                Ok(p) => (p, stride as u64),
                Err(_) => (0, 0),
            }
        } else {
            (0, 0)
        };
        Ok(TpRankHandle {
            arena: Arc::clone(self),
            rank: rank as u32,
            world: self.world as u32,
            base_dev_ptr,
            d_ar_stage,
            ar_stage_stride_bytes,
        })
    }
}

/// Per-rank CUDA device view of the shared `TpPcieArena`.
#[derive(Clone)]
pub struct TpRankHandle {
    arena: Arc<TpPcieArena>,
    pub rank: u32,
    pub world: u32,
    base_dev_ptr: CuDevicePtr,
    d_ar_stage: CuDevicePtr,
    ar_stage_stride_bytes: u64,
}

impl TpRankHandle {
    #[inline]
    pub fn arena(&self) -> &Arc<TpPcieArena> {
        &self.arena
    }

    #[inline]
    pub fn stage_vram_ptr(&self) -> CuDevicePtr {
        self.d_ar_stage
    }

    #[inline]
    pub fn local_k_chunks(&self) -> u32 {
        8 / self.world
    }

    #[inline]
    pub fn d_slab(&self, buf_sel: usize) -> CuDevicePtr {
        let off = if (buf_sel & 1) == 0 {
            self.arena.slab0_off
        } else {
            self.arena.slab1_off
        };
        self.base_dev_ptr + off as u64
    }

    #[inline]
    pub fn d_out_slab(&self, buf_sel: usize) -> CuDevicePtr {
        let off = if (buf_sel & 1) == 0 {
            self.arena.out0_off
        } else {
            self.arena.out1_off
        };
        self.base_dev_ptr + off as u64
    }

    #[inline]
    pub fn d_logits_slab(&self) -> CuDevicePtr {
        self.base_dev_ptr + self.arena.logits_off as u64
    }

    #[inline]
    pub fn d_flags(&self, barrier_idx: usize) -> CuDevicePtr {
        debug_assert!(barrier_idx < TP_MAX_BARRIERS);
        self.base_dev_ptr + (self.arena.flags_off + barrier_idx * 32) as u64
    }

    #[inline]
    pub fn d_epoch(&self) -> CuDevicePtr {
        self.base_dev_ptr + self.arena.epoch_off as u64
    }

    #[inline]
    fn dma_min_elems() -> usize {
        static MIN_E: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
        *MIN_E.get_or_init(|| {
            std::env::var("COCOON_TP_DMA_MIN_ELEMS")
                .ok()
                .and_then(|s| s.parse::<usize>().ok())
                .unwrap_or(1_048_576)
        })
    }

    /// Execute one chunk (`count <= max_ar_elems`) of canonical binary-tree F32 AllReduce,
    /// routing large buffers (`>= 512 KB`, e.g. `B >= 32` decode & all prefill) through the
    /// PCIe Hardware DMA Copy Engine (`cuMemcpyDtoHAsync_v2`/`cuMemcpyHtoDAsync_v2`, ~50 GB/s)
    /// plus local GDDR7 VRAM binary-tree reduction (`100%` 0-ULP identical & CUDA-Graph capturable).
    fn allreduce_chunk_f32(
        &self,
        nv: &CocoonNvBackend,
        d_local: CuDevicePtr,
        count: usize,
        pair_idx: usize,
        stream: CuStream,
    ) -> Result<(), BackendError> {
        let b0 = pair_idx * 2;
        let use_dma = self.d_ar_stage != 0
            && count >= Self::dma_min_elems()
            && nv.fn_tp_pcie_reduce_tree_self_f32.is_some();
        if use_dma {
            let world = self.world as usize;
            let rank = self.rank as usize;
            let buf_sel = pair_idx & 1;
            let host_in = self.arena.host_slab_in(buf_sel);
            let host_out = self.arena.host_slab_out(buf_sel);
            let stride = self.arena.ar_rank_stride_bytes as usize;
            if world == 2 {
                let bytes = count * 4;
                let peer = 1 - rank;
                unsafe {
                    nv.drv.download_async_raw(
                        host_in.add(rank * stride) as *mut c_void,
                        d_local,
                        bytes,
                        stream,
                    )?;
                }
                nv.launch_tp_pcie_barrier_sys(self.d_flags(b0), self.d_epoch(), self.rank, 2, stream)?;
                unsafe {
                    nv.drv.upload_async_raw(
                        self.d_ar_stage,
                        host_in.add(peer * stride) as *const c_void,
                        bytes,
                        stream,
                    )?;
                }
                // Release `host_in[buf_sel]` before any subsequent tile/call can overwrite it.
                nv.launch_tp_pcie_barrier_sys(
                    self.d_flags(b0 + 1),
                    self.d_epoch(),
                    self.rank,
                    2,
                    stream,
                )?;
                // IEEE-754 F32 add is strictly commutative; rank=1 loads peer from d_ar_stage[0]
                // and self from d_local, storing peer + self into d_local at full GDDR7 bandwidth.
                return nv.launch_tp_pcie_reduce_tree_self_f32(
                    d_local,
                    self.d_ar_stage,
                    0,
                    1,
                    2,
                    count as u32,
                    stream,
                );
            }
            // world in {4, 8}: O(W) 2-phase RS+AG on Hardware DMA Copy Engine + GDDR7 VRAM tree reduce
            let n_vec4 = count / 4;
            let shard_v4 = n_vec4.div_ceil(world);
            let s0 = (rank * shard_v4).min(n_vec4);
            let s1 = ((rank + 1) * shard_v4).min(n_vec4);
            let owns_tail = rank == world - 1;
            let s0_bytes = s0 * 16;
            let s1_bytes = s1 * 16;
            let total_bytes = count * 4;
            let my_bytes = (s1_bytes - s0_bytes) + if owns_tail { (count & 3) * 4 } else { 0 };
            let after_bytes = if owns_tail { 0 } else { total_bytes - s1_bytes };
            let my_host_in = unsafe { host_in.add(rank * stride) };
            // Phase 1: Scatter remote shards via PCIe DMA DtoH (at most 2 contiguous transfers)
            if s0_bytes > 0 {
                unsafe {
                    nv.drv.download_async_raw(my_host_in as *mut c_void, d_local, s0_bytes, stream)?;
                }
            }
            if after_bytes > 0 {
                unsafe {
                    nv.drv.download_async_raw(
                        my_host_in.add(s1_bytes) as *mut c_void,
                        d_local + s1_bytes as u64,
                        after_bytes,
                        stream,
                    )?;
                }
            }
            nv.launch_tp_pcie_barrier_sys(self.d_flags(b0), self.d_epoch(), self.rank, self.world, stream)?;
            // Phase 2: Pull W-1 remote copies of own 1/W shard into VRAM -> exact binary-tree reduce -> DtoH
            if my_bytes > 0 {
                for r in 0..world {
                    if r != rank {
                        unsafe {
                            nv.drv.upload_async_raw(
                                self.d_ar_stage + (r as u64) * self.ar_stage_stride_bytes,
                                host_in.add(r * stride + s0_bytes) as *const c_void,
                                my_bytes,
                                stream,
                            )?;
                        }
                    }
                }
                nv.launch_tp_pcie_reduce_tree_self_f32(
                    d_local + s0_bytes as u64,
                    self.d_ar_stage,
                    self.ar_stage_stride_bytes,
                    self.rank,
                    self.world,
                    (my_bytes / 4) as u32,
                    stream,
                )?;
                unsafe {
                    nv.drv.download_async_raw(
                        host_out.add(s0_bytes) as *mut c_void,
                        d_local + s0_bytes as u64,
                        my_bytes,
                        stream,
                    )?;
                }
            }
            nv.launch_tp_pcie_barrier_sys(
                self.d_flags(b0 + 1),
                self.d_epoch(),
                self.rank,
                self.world,
                stream,
            )?;
            // Phase 3: AllGather remote reduced shards via PCIe DMA HtoD (at most 2 contiguous transfers)
            if s0_bytes > 0 {
                unsafe {
                    nv.drv.upload_async_raw(d_local, host_out as *const c_void, s0_bytes, stream)?;
                }
            }
            if after_bytes > 0 {
                unsafe {
                    nv.drv.upload_async_raw(
                        d_local + s1_bytes as u64,
                        host_out.add(s1_bytes) as *const c_void,
                        after_bytes,
                        stream,
                    )?;
                }
            }
            return Ok(());
        }
        nv.launch_tp_pcie_allreduce_sum_f32_2phase(
            d_local,
            self.d_slab(pair_idx & 1),
            self.d_out_slab(pair_idx & 1),
            self.arena.ar_rank_stride_bytes,
            self.d_flags(b0),
            self.d_flags(b0 + 1),
            self.d_epoch(),
            self.rank,
            self.world,
            count as u32,
            stream,
        )
    }

    /// Execute an in-place canonical binary-tree F32 AllReduce on `d_local[0..count]`
    /// inside or outside a CUDA Graph (O(W) 2-phase RS+AG for W=4,8; local-skip for W=2 / B=1;
    /// Hardware PCIe DMA Copy Engine for `count >= 131,072`).
    /// Double-buffers automatically on `barrier_idx & 1`.
    pub fn allreduce_sum_f32(
        &self,
        nv: &CocoonNvBackend,
        d_local: CuDevicePtr,
        count: usize,
        barrier_idx: usize,
        stream: CuStream,
    ) -> Result<(), BackendError> {
        if self.world <= 1 || count == 0 {
            return Ok(());
        }
        let cap = self.arena.max_ar_elems;
        if count <= cap {
            return self.allreduce_chunk_f32(nv, d_local, count, barrier_idx, stream);
        }
        // Tiled fallback for very large prefill chunks (high barrier pairs 512..1023)
        let mut off = 0usize;
        let mut tile = 0usize;
        while off < count {
            let take = (count - off).min(cap);
            let pair_idx = if tile == 0 {
                barrier_idx
            } else {
                512 + ((barrier_idx * 4 + tile) % ((TP_MAX_BARRIERS / 2) - 512))
            };
            self.allreduce_chunk_f32(nv, d_local + (off * 4) as u64, take, pair_idx, stream)?;
            off += take;
            tile += 1;
        }
        Ok(())
    }

    /// System-scope barrier across all TP ranks at `barrier_idx` (uses slot `2 * barrier_idx`).
    pub fn barrier(
        &self,
        nv: &CocoonNvBackend,
        barrier_idx: usize,
        stream: CuStream,
    ) -> Result<(), BackendError> {
        nv.launch_tp_pcie_barrier_sys(
            self.d_flags(barrier_idx * 2),
            self.d_epoch(),
            self.rank,
            self.world,
            stream,
        )
    }

    /// Gather column-sharded logits `[b, v_local]` placed at `[col_off .. col_off + v_local)`
    /// from every rank into Rank 0's `d_logits_full[b, v_total]`.
    /// Every rank scatters its slice into the shared `logits_slab` and synchronizes at `barrier_idx`;
    /// Rank 0 copies the assembled `[b, v_total]` into `d_logits_full` (100% graph-capturable!).
    #[allow(clippy::too_many_arguments)]
    pub fn gather_sharded_logits(
        &self,
        nv: &CocoonNvBackend,
        d_logits_local: CuDevicePtr,
        d_logits_full: CuDevicePtr,
        b: usize,
        col_off: usize,
        v_local: usize,
        v_total: usize,
        barrier_idx: usize,
        stream: CuStream,
    ) -> Result<(), BackendError> {
        let slab = self.d_logits_slab();
        for row in 0..b {
            let src = d_logits_local + (row * v_local * 4) as u64;
            let dst = slab + ((row * v_total + col_off) * 4) as u64;
            nv.launch_tp_pcie_scatter_f32(src, dst, v_local as u32, stream)?;
        }
        self.barrier(nv, barrier_idx, stream)?;
        if self.rank == 0 && d_logits_full != 0 {
            // Read with cache-volatile single-slice tree reduce (`world=1`) so L2 never serves stale host lines!
            nv.launch_tp_pcie_reduce_tree_f32(
                slab,
                0,
                d_logits_full,
                1,
                (b * v_total) as u32,
                stream,
            )?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tp_topology_validates_power_of_two_and_duplicates() {
        let t1 = TpTopology::new(vec![0]).unwrap();
        assert_eq!(t1.world_size(), 1);
        assert_eq!(t1.local_k_chunks(), 8);
        assert!(!t1.is_distributed());

        let t2 = TpTopology::new(vec![0, 1]).unwrap();
        assert_eq!(t2.world_size(), 2);
        assert_eq!(t2.local_k_chunks(), 4);
        assert!(t2.is_distributed());

        let t4 = TpTopology::new(vec![0, 1, 2, 3]).unwrap();
        assert_eq!(t4.local_k_chunks(), 2);

        let t8 = TpTopology::new(vec![0, 1, 2, 3, 4, 5, 6, 7]).unwrap();
        assert_eq!(t8.local_k_chunks(), 1);

        assert!(TpTopology::new(vec![0, 1, 2]).is_err());
        assert!(TpTopology::new(vec![0, 0]).is_err());
    }

    #[test]
    fn dma_allreduce_w2_and_w4_0ulp_and_graph_capture() {
        let Ok(nv0) = CocoonNvBackend::init(0) else {
            return;
        };
        if nv0.fn_tp_pcie_reduce_tree_self_f32.is_none() {
            return;
        }
        // Test unaligned count >= 131_072 (DMA threshold) with tail=3 across W=2 and W=4,
        // including CUDA Graph capture + replay!
        // Note: on a single GPU (especially Windows WDDM), concurrently launching `world`
        // barrier-spinning kernels on one device serializes and deadlocks. We therefore run
        // each rank sequentially on GPU 0 with peer barrier flags pre-satisfied to `epoch`
        // and verify every rank's real DtoH -> barrier -> HtoD -> VRAM binary-tree reduce
        // -> DtoH -> barrier -> HtoD pipeline produces 0-ULP identical results!
        let count = 1_048_579usize;
        let bytes = count * 4;
        let stream = nv0.drv.create_stream().unwrap();
        for &world in &[2usize, 4usize] {
            let arena = TpPcieArena::allocate(&nv0, world, count, 16).unwrap();
            let stride = arena.ar_rank_stride_bytes as usize;
            let mut rank_inputs: Vec<Vec<f32>> = Vec::with_capacity(world);
            for r in 0..world {
                let mut v = vec![0.0f32; count];
                for i in 0..count {
                    v[i] = ((i % 97) as f32 - 48.0) * 0.013 * (r as f32 + 1.5)
                        + (((i * 7 + r * 13) % 31) as f32) * 0.001;
                }
                rank_inputs.push(v);
            }
            let expected: Vec<f32> = (0..count)
                .map(|i| {
                    if world == 2 {
                        rank_inputs[0][i] + rank_inputs[1][i]
                    } else {
                        (rank_inputs[0][i] + rank_inputs[1][i])
                            + (rank_inputs[2][i] + rank_inputs[3][i])
                    }
                })
                .collect();

            let handles: Vec<TpRankHandle> = (0..world)
                .map(|r| arena.attach_rank(&nv0, r).unwrap())
                .collect();
            let d_bufs: Vec<CuDevicePtr> = (0..world)
                .map(|r| nv0.drv.upload(&rank_inputs[r]).unwrap())
                .collect();

            // Helper: pre-populate peer slabs and peer barrier flags for sequential single-GPU test
            let prep_rank = |pair_idx: usize, rank: usize, epoch: u32, prefill_out: bool| {
                let buf_sel = pair_idx & 1;
                let host_in = arena.host_slab_in(buf_sel);
                let host_out = arena.host_slab_out(buf_sel);
                unsafe {
                    for p in 0..world {
                        if p == rank {
                            std::ptr::write_bytes(host_in.add(p * stride), 0, bytes);
                        } else {
                            std::ptr::copy_nonoverlapping(
                                rank_inputs[p].as_ptr() as *const u8,
                                host_in.add(p * stride),
                                bytes,
                            );
                        }
                    }
                    if prefill_out && world > 2 {
                        std::ptr::copy_nonoverlapping(
                            expected.as_ptr() as *const u8,
                            host_out,
                            bytes,
                        );
                        // Zero this rank's owned shard so the GPU MUST compute and write it.
                        let n_vec4 = count / 4;
                        let shard_v4 = n_vec4.div_ceil(world);
                        let s0 = (rank * shard_v4).min(n_vec4) * 16;
                        let s1 = ((rank + 1) * shard_v4).min(n_vec4) * 16;
                        let my_bytes = (s1 - s0) + if rank == world - 1 { (count & 3) * 4 } else { 0 };
                        std::ptr::write_bytes(host_out.add(s0), 0, my_bytes);
                    }
                    let b0 = pair_idx * 2;
                    for b in [b0, b0 + 1] {
                        let fp = arena.host_flags_ptr(b);
                        for p in 0..world {
                            std::ptr::write_volatile(fp.add(p), if p == rank { 0 } else { epoch });
                        }
                    }
                    std::sync::atomic::fence(Ordering::SeqCst);
                }
            };

            // 1. Eager DMA AllReduce (every rank)
            for r in 0..world {
                let epoch = arena.advance_epoch();
                prep_rank(0, r, epoch, true);
                handles[r]
                    .allreduce_sum_f32(&nv0, d_bufs[r], count, 0, stream)
                    .unwrap();
                nv0.drv.sync_stream(stream).unwrap();
                let mut got = vec![0.0f32; count];
                nv0.drv.download(d_bufs[r], &mut got).unwrap();
                for i in 0..count {
                    assert_eq!(
                        got[i].to_bits(),
                        expected[i].to_bits(),
                        "eager DMA AllReduce W={world} r={r} i={i}"
                    );
                }
                // Verify barrier flags were written by GPU for this rank
                unsafe {
                    assert_eq!(std::ptr::read_volatile(arena.host_flags_ptr(0).add(r)), epoch);
                    assert_eq!(std::ptr::read_volatile(arena.host_flags_ptr(1).add(r)), epoch);
                }
            }

            // 2. CUDA Graph captured DMA AllReduce + replay (every rank)
            if nv0.drv.graphs_supported() {
                for r in 0..world {
                    nv0.drv.upload_into_stream(d_bufs[r], &rank_inputs[r], stream).unwrap();
                    nv0.drv.sync_stream(stream).unwrap();
                    nv0.drv.begin_capture(stream).unwrap();
                    handles[r]
                        .allreduce_sum_f32(&nv0, d_bufs[r], count, 1, stream)
                        .unwrap();
                    let g = nv0.drv.end_capture(stream).unwrap();
                    let exec = nv0.drv.instantiate_graph(g).unwrap();
                    nv0.drv.destroy_graph(g);

                    let epoch = arena.advance_epoch();
                    prep_rank(1, r, epoch, true);
                    nv0.drv.launch_graph(exec, stream).unwrap();
                    nv0.drv.sync_stream(stream).unwrap();

                    let mut got = vec![0.0f32; count];
                    nv0.drv.download(d_bufs[r], &mut got).unwrap();
                    for i in 0..count {
                        assert_eq!(
                            got[i].to_bits(),
                            expected[i].to_bits(),
                            "graph DMA AllReduce W={world} r={r} i={i}"
                        );
                    }
                    nv0.drv.destroy_graph_exec(exec);
                }
            }

            for r in 0..world {
                let sp = handles[r].stage_vram_ptr();
                if sp != 0 {
                    nv0.drv.free(sp);
                }
                nv0.drv.free(d_bufs[r]);
            }
        }
        nv0.drv.destroy_stream(stream);
        eprintln!("[dma_allreduce_w2_and_w4_0ulp_and_graph_capture] PASS: W=2 & W=4 eager + CUDA Graph DMA AllReduce 0-ULP (count={count}, tail=3)!");
    }
}
