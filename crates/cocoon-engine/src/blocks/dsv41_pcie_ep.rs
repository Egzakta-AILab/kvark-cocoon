//! Zero-NVLink, Zero-NCCL PCIe-Only Multi-GPU Expert Parallelism (`EP = 1, 2, 4, 8`) &
//! 2-Tier VRAM/DDR5 MXFP4 Expert Residency Manager (`blocks::dsv41_pcie_ep`).
//!
//! Explicitly engineered for PCIe-only multi-GPU nodes without NVLink bridges:
//! - `8x RTX PRO 6000 Blackwell (96 GB, PCIe Gen5 x16, sm_120, ZERO NVLink)`
//! - `4x RTX PRO 6000 Blackwell (96 GB, PCIe Gen5 x16, sm_120, ZERO NVLink)`
//! - `2x H200 NVL PCIe-only (`NODE` link, ZERO NVLink bridges)`
//! - `1x H200` (single-GPU + emulated multi-rank `topology_emulated: true` for 0-ULP proof)
//!
//! Hard guarantees:
//! - NEVER enables NVLink peer-to-peer (`nvlink_used = false` always).
//! - Zero external crates, zero NCCL.
//! - FP8 `1x32 UE8M0` compressed token dispatch (`5,280 B/tok` instead of `20,480 B/tok` f32 = 3.88x reduction).
//! - Disjoint `(tok_m, slot_k)` combine + canonical `((s0+s1)+(s2+s3))+(s4+s5) + shared` reduction:
//!   guaranteed `0-ULP` bit-identical logits across `EP = 1, 2, 4, 8`.
//! - Dual-Microbatch Ping-Pong (Two-Batch Overlap / TBO) hides PCIe Gen5 x16 dispatch/combine
//!   behind GPU MoE GEMM when `M >= 8`.

use cocoon_core::BackendError;
use cocoon_format::dsv41_mxfp4::{
    DSV41_MXFP4_EXPERT_BYTES, DSV41_MXFP4_W1_BYTES, DSV41_MXFP4_W1_SCALE_BYTES,
    DSV41_MXFP4_W2_BYTES, DSV41_MXFP4_W2_SCALE_BYTES,
};
use cocoon_nv::driver::{CuDevicePtr, CuStream, CudaDriver, PinnedHostBuf};
use cocoon_nv::dsv41_mxfp4_launch::{Dsv41BatchSlotDesc, Dsv41Fp4GatherDesc};
use cocoon_nv::ptx_dsv41_mxfp4::Dsv41Mxfp4ExpertTask;
use cocoon_nv::CocoonNvBackend;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::JoinHandle;

/// Parsed PCIe-only Expert Parallelism topology (strictly NO NVLink).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PcieEpTopology {
    /// Physical CUDA device ordinal per EP rank (`len in {1, 2, 4, 8}`).
    pub gpu_ordinals: Vec<i32>,
    /// True when multiple EP ranks share at least one physical GPU (correctness emulation only).
    pub topology_emulated: bool,
    /// True for cyclic strided EP sharding (`e % w == rank`, default ON for balanced load; `COCOON_EP_BLOCK=1` disables).
    pub cyclic_ep: bool,
    /// Wave-5 load-time `gate_bias` snake-balanced EP tables (`owner[l][e]`, `local[l][e]`, `global[l][r*per + le]`).
    /// Formally proved a total bijection & `0-ULP` canonical invariant in `proofs/Dsv41PcieRoofline.lean` Theorem 30.
    pub snake_owner: Option<Arc<Vec<[u8; 384]>>>,
    pub snake_local: Option<Arc<Vec<[u16; 384]>>>,
    pub snake_global: Option<Arc<Vec<Vec<u16>>>>,
    /// Human-readable interconnect label for `/health` and evidence receipts.
    pub interconnect_label: String,
}

impl PcieEpTopology {
    /// Parse `COCOON_EP_GPUS` (e.g. `"2,6"`, `"0,1,2,3,4,5,6,7"`) and optional
    /// `COCOON_EP_EMULATE_RANKS` (`2|4|8` on `default_ordinal` for single-GPU 0-ULP proof).
    pub fn from_env(default_ordinal: i32) -> Result<Self, String> {
        if let Ok(emu_str) = std::env::var("COCOON_EP_EMULATE_RANKS") {
            let trimmed = emu_str.trim();
            if !trimmed.is_empty() && trimmed != "0" && trimmed != "1" {
                let n: usize = trimmed
                    .parse()
                    .map_err(|_| format!("invalid COCOON_EP_EMULATE_RANKS='{trimmed}'"))?;
                return Self::new(vec![default_ordinal; n]);
            }
        }
        let raw = std::env::var("COCOON_EP_GPUS").ok().unwrap_or_default();
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            return Self::new(vec![default_ordinal]);
        }
        let mut ordinals = Vec::new();
        for part in trimmed.split(',') {
            let p = part.trim();
            if p.is_empty() {
                continue;
            }
            let ord: i32 = p
                .parse()
                .map_err(|_| format!("invalid GPU ordinal '{p}' in COCOON_EP_GPUS='{trimmed}'"))?;
            if ord < 0 {
                return Err(format!("negative GPU ordinal {ord} in COCOON_EP_GPUS"));
            }
            ordinals.push(ord);
        }
        if ordinals.is_empty() {
            ordinals.push(default_ordinal);
        }
        Self::new(ordinals)
    }

    pub fn new(gpu_ordinals: Vec<i32>) -> Result<Self, String> {
        let w = gpu_ordinals.len();
        if !matches!(w, 1 | 2 | 4 | 8) {
            return Err(format!(
                "PcieEpTopology requires world_size in {{1, 2, 4, 8}}, got {w}"
            ));
        }
        let mut emulated = false;
        for i in 0..w {
            for j in (i + 1)..w {
                if gpu_ordinals[i] == gpu_ordinals[j] {
                    emulated = true;
                }
            }
        }
        let cyclic_ep = w > 1 && std::env::var("COCOON_EP_BLOCK").ok().as_deref() != Some("1");
        let sharding = if cyclic_ep { "cyclic-EP" } else { "block-EP" };
        let interconnect_label = if w == 1 {
            "single_gpu_pcie_host_ddr5".to_string()
        } else if emulated {
            format!("pcie_only_emulated_ep{w} (topology_emulated=true, {sharding}, NVLink disabled)")
        } else {
            format!(
                "pcie_only_zerocopy_ep{w} (NVLink disabled, {sharding}, FP8-b32 dispatch, canonical reduce6)"
            )
        };
        Ok(Self {
            gpu_ordinals,
            topology_emulated: emulated,
            cyclic_ep,
            snake_owner: None,
            snake_local: None,
            snake_global: None,
            interconnect_label,
        })
    }

    /// Build Wave-5 load-time `gate_bias` snake-balanced EP sharding tables (Lean 4 Theorem 30).
    /// Deterministic across all ranks: sorts each layer's 384 experts by `(gate_bias[l][e] desc, e asc)`
    /// and snake-assigns quantile tiers across ranks with layer rotation `(3 * l) % w`.
    pub fn apply_gate_bias_snake(&mut self, gate_biases: &[Vec<f32>]) {
        let w = self.world_size();
        if w <= 1 || !self.cyclic_ep || std::env::var("COCOON_EP_SNAKE").ok().as_deref() == Some("0") {
            return;
        }
        let n_layers = gate_biases.len();
        if n_layers == 0 || gate_biases.iter().any(|b| b.len() != 384) {
            return;
        }
        let per = 384 / w;
        let mut owners = Vec::with_capacity(n_layers);
        let mut locals = Vec::with_capacity(n_layers);
        let mut globals = Vec::with_capacity(n_layers);
        for (l, biases) in gate_biases.iter().enumerate() {
            let mut order: Vec<usize> = (0..384).collect();
            order.sort_by(|&a, &b| biases[b].total_cmp(&biases[a]).then_with(|| a.cmp(&b)));
            let mut ow = [0u8; 384];
            let mut lc = [0u16; 384];
            let mut gl = vec![0u16; 384];
            let rot = (3 * l) % w;
            for (k, &e) in order.iter().enumerate() {
                let blk = k / w;
                let pos = k % w;
                let spos = if blk % 2 == 0 { pos } else { w - 1 - pos };
                let r = (spos + rot) % w;
                ow[e] = r as u8;
                lc[e] = blk as u16;
                gl[r * per + blk] = e as u16;
            }
            for e in 0..384 {
                let r = ow[e] as usize;
                let le = lc[e] as usize;
                debug_assert_eq!(gl[r * per + le] as usize, e);
            }
            owners.push(ow);
            locals.push(lc);
            globals.push(gl);
        }
        self.snake_owner = Some(Arc::new(owners));
        self.snake_local = Some(Arc::new(locals));
        self.snake_global = Some(Arc::new(globals));
        if !self.interconnect_label.contains("snake-EP") {
            self.interconnect_label = self.interconnect_label.replace("cyclic-EP", "snake-EP");
        }
    }

    #[inline]
    pub fn world_size(&self) -> usize {
        self.gpu_ordinals.len()
    }

    /// Contiguous range `[start, end)` of expert IDs owned by `rank` when `cyclic_ep == false`.
    #[inline]
    pub fn expert_range(&self, rank: usize, n_experts: usize) -> (usize, usize) {
        let w = self.world_size();
        debug_assert_eq!(n_experts % w, 0);
        let per = n_experts / w;
        (rank * per, (rank + 1) * per)
    }

    /// Global expert ID corresponding to `(rank, layer, local_e)` under Wave-5 snake-EP (Theorem 30),
    /// layer-rotated cyclic-EP (Theorem 26), or contiguous block-EP sharding.
    #[inline]
    pub fn global_expert_id(&self, rank: usize, layer: usize, local_e: usize, n_experts: usize) -> usize {
        let w = self.world_size();
        if n_experts == 384 {
            if let Some(ref gl) = self.snake_global {
                if layer < gl.len() {
                    let per = 384 / w;
                    return gl[layer][rank * per + local_e] as usize;
                }
            }
        }
        if self.cyclic_ep && w > 1 {
            let rem = (rank + w - ((layer * 3) % w)) % w;
            local_e * w + rem
        } else {
            rank * (n_experts / w) + local_e
        }
    }

    /// Map `(layer, expert_id)` to `Some(local_e)` if owned by `rank` (Theorems 26 & 30 bijection).
    #[inline]
    pub fn map_global_to_local(&self, rank: usize, layer: usize, expert_id: usize, n_experts: usize) -> Option<usize> {
        let w = self.world_size();
        if n_experts == 384 && expert_id < 384 {
            if let (Some(ref ow), Some(ref lc)) = (&self.snake_owner, &self.snake_local) {
                if layer < ow.len() {
                    return if ow[layer][expert_id] as usize == rank {
                        Some(lc[layer][expert_id] as usize)
                    } else {
                        None
                    };
                }
            }
        }
        if self.cyclic_ep && w > 1 {
            if (expert_id + layer * 3) % w == rank {
                Some(expert_id / w)
            } else {
                None
            }
        } else {
            let per = n_experts / w;
            let lo = rank * per;
            if expert_id >= lo && expert_id < lo + per {
                Some(expert_id - lo)
            } else {
                None
            }
        }
    }

    /// Owner rank for `(layer, expert_id)`.
    #[inline]
    pub fn expert_owner(&self, layer: usize, expert_id: usize, n_experts: usize) -> usize {
        let w = self.world_size();
        if n_experts == 384 && expert_id < 384 {
            if let Some(ref ow) = self.snake_owner {
                if layer < ow.len() {
                    return ow[layer][expert_id] as usize;
                }
            }
        }
        if self.cyclic_ep && w > 1 {
            (expert_id + layer * 3) % w
        } else {
            let per = n_experts / w;
            expert_id / per
        }
    }
}

/// Automatic 2-tier HBM/VRAM + Pinned-Host-DDR5 residency plan for one EP rank.
#[derive(Debug, Clone, Copy)]
pub struct ExpertResidencyPlan {
    pub local_experts_per_layer: usize,
    pub vram_experts_per_layer: usize,
    pub host_experts_per_layer: usize,
    pub vram_expert_bytes_total: usize,
    pub host_expert_bytes_total: usize,
    pub dma_ring_slots: usize,
}

impl ExpertResidencyPlan {
    /// Compute how many of `local_experts_per_layer` across `n_layers` fit permanently in VRAM
    /// after reserving `reserve_bytes` (dense weights + DSpark + KV pool + workspace + safety margin).
    pub fn compute(
        total_vram_bytes: usize,
        reserve_bytes: usize,
        n_layers: usize,
        local_experts_per_layer: usize,
    ) -> Self {
        let avail = total_vram_bytes.saturating_sub(reserve_bytes);
        let max_total_vram_experts = avail / DSV41_MXFP4_EXPERT_BYTES;
        let vram_per_layer = (max_total_vram_experts / n_layers.max(1)).min(local_experts_per_layer);
        let host_per_layer = local_experts_per_layer.saturating_sub(vram_per_layer);
        // If any experts spill to Host DDR5, allocate an async PCIe Gen5 DMA staging ring in VRAM.
        let dma_ring_slots = if host_per_layer == 0 { 0 } else { 24 };
        Self {
            local_experts_per_layer,
            vram_experts_per_layer: vram_per_layer,
            host_experts_per_layer: host_per_layer,
            vram_expert_bytes_total: vram_per_layer * n_layers * DSV41_MXFP4_EXPERT_BYTES,
            host_expert_bytes_total: host_per_layer * n_layers * DSV41_MXFP4_EXPERT_BYTES,
            dma_ring_slots,
        }
    }

    #[inline]
    pub fn is_all_vram(&self) -> bool {
        self.host_experts_per_layer == 0
    }
}

/// Byte offsets of the 6 tensors packed contiguously inside one `18,800,640`-byte MXFP4 expert blob.
/// Every offset is 256-byte aligned!
pub const EXPERT_OFF_W1_Q: usize = 0;
pub const EXPERT_OFF_W1_S: usize = EXPERT_OFF_W1_Q + DSV41_MXFP4_W1_BYTES;
pub const EXPERT_OFF_W3_Q: usize = EXPERT_OFF_W1_S + DSV41_MXFP4_W1_SCALE_BYTES;
pub const EXPERT_OFF_W3_S: usize = EXPERT_OFF_W3_Q + DSV41_MXFP4_W1_BYTES;
pub const EXPERT_OFF_W2_Q: usize = EXPERT_OFF_W3_S + DSV41_MXFP4_W1_SCALE_BYTES;
pub const EXPERT_OFF_W2_S: usize = EXPERT_OFF_W2_Q + DSV41_MXFP4_W2_BYTES;
pub const EXPERT_PACKED_END: usize = EXPERT_OFF_W2_S + DSV41_MXFP4_W2_SCALE_BYTES;

/// One rank's local 2-tier MXFP4 expert store across all `n_layers`.
/// Hot experts live permanently in contiguous VRAM slabs; cold overflow experts live
/// in pinned Host DDR5 RAM and stream into a small VRAM staging ring via PCIe Gen5 async HtoD.
pub struct LocalMxfp4ExpertStore {
    pub rank: usize,
    pub world: usize,
    pub cyclic: bool,
    pub snake_owner: Option<Arc<Vec<[u8; 384]>>>,
    pub snake_local: Option<Arc<Vec<[u16; 384]>>>,
    pub expert_start: usize,
    pub local_experts_per_layer: usize,
    pub vram_per_layer: usize,
    /// Wave-12c EPLB hot-expert replica VRAM slots per layer (allocated contiguously after primary slots in `vram_slabs[l]`).
    pub eplb_extra_per_layer: usize,
    /// Wave-12g Hopper pre-unpacked `FP8 E4M3` expert VRAM slabs (`36,495,360 B/expert`, `0-ULP` vs MXFP4; Theorem 93).
    pub fp8_e4m3_experts: bool,
    /// Exact VRAM stride per expert slot (`DSV41_FP8_EXPERT_BYTES` when `fp8_e4m3_experts`, else `DSV41_MXFP4_EXPERT_BYTES`).
    pub expert_bytes: usize,
    pub n_layers: usize,
    /// Per-layer contiguous VRAM slab holding `vram_per_layer * 18,800,640` bytes (`0` if `vram_per_layer == 0`).
    pub vram_slabs: Vec<CuDevicePtr>,
    /// Per-layer pinned Host DDR5 buffer holding `host_per_layer * 18,800,640` bytes for cold experts.
    pub host_slabs: Vec<Option<PinnedHostBuf>>,
    /// Small VRAM staging ring (`dma_ring_slots * 18,800,640` B) for cold DDR5 -> VRAM streaming.
    pub d_dma_ring: CuDevicePtr,
    pub dma_ring_slots: usize,
    /// Dynamic residency map `[n_layers][local_experts_per_layer]`:
    /// `>= 0` = VRAM slot index in `vram_slabs[l]`; `< 0` = host slot `(-1 - v)` in `host_slabs[l]`.
    pub local_to_slot: Vec<Vec<i32>>,
    /// Per-expert access counts `[n_layers][local_experts_per_layer]` for LFU hot-expert promotion.
    pub access_counts: Vec<Vec<u64>>,
    /// LFU hit counters for diagnostics & hotness telemetry.
    pub vram_hits: u64,
    pub host_misses: u64,
}

impl LocalMxfp4ExpertStore {
    pub fn alloc(
        drv: &CudaDriver,
        rank: usize,
        expert_start: usize,
        n_layers: usize,
        plan: ExpertResidencyPlan,
    ) -> Result<Self, BackendError> {
        Self::alloc_with_extra(drv, rank, expert_start, n_layers, plan, 0)
    }

    /// Wave-12c EPLB-aware allocator: reserves `eplb_extra_per_layer` extra contiguous VRAM expert slots
    /// per layer right after the primary local experts inside `vram_slabs[l]` (only when all primary experts fit in VRAM).
    pub fn alloc_with_extra(
        drv: &CudaDriver,
        rank: usize,
        expert_start: usize,
        n_layers: usize,
        plan: ExpertResidencyPlan,
        eplb_extra_per_layer: usize,
    ) -> Result<Self, BackendError> {
        Self::alloc_with_extra_fp8(drv, rank, expert_start, n_layers, plan, eplb_extra_per_layer, false)
    }

    /// Wave-12g Hopper FP8 E4M3 + EPLB allocator: when `fp8_e4m3_experts && plan.is_all_vram()`,
    /// allocates `(vram_per_layer + extra) * 36,495,360 B` contiguous `FP8 E4M3` slabs per layer (Theorem 93).
    pub fn alloc_with_extra_fp8(
        drv: &CudaDriver,
        rank: usize,
        expert_start: usize,
        n_layers: usize,
        plan: ExpertResidencyPlan,
        eplb_extra_per_layer: usize,
        fp8_e4m3_experts: bool,
    ) -> Result<Self, BackendError> {
        let extra = if plan.is_all_vram() { eplb_extra_per_layer } else { 0 };
        let use_fp8 = fp8_e4m3_experts && plan.is_all_vram();
        let expert_bytes = if use_fp8 { DSV41_FP8_EXPERT_BYTES } else { DSV41_MXFP4_EXPERT_BYTES };
        let mut vram_slabs = Vec::with_capacity(n_layers);
        let mut host_slabs = Vec::with_capacity(n_layers);
        let vram_layer_bytes = (plan.vram_experts_per_layer + extra) * expert_bytes;
        let host_layer_bytes = plan.host_experts_per_layer * DSV41_MXFP4_EXPERT_BYTES;
        for _ in 0..n_layers {
            let d = if vram_layer_bytes > 0 {
                drv.alloc(vram_layer_bytes)?
            } else {
                0
            };
            vram_slabs.push(d);
            let h = if host_layer_bytes > 0 {
                Some(drv.alloc_pinned_host(host_layer_bytes)?)
            } else {
                None
            };
            host_slabs.push(h);
        }
        let d_dma_ring = if plan.dma_ring_slots > 0 {
            drv.alloc(plan.dma_ring_slots * DSV41_MXFP4_EXPERT_BYTES)?
        } else {
            0
        };
        let mut local_to_slot = Vec::with_capacity(n_layers);
        let mut access_counts = Vec::with_capacity(n_layers);
        for _ in 0..n_layers {
            let mut m = Vec::with_capacity(plan.local_experts_per_layer);
            for le in 0..plan.local_experts_per_layer {
                if le < plan.vram_experts_per_layer {
                    m.push(le as i32);
                } else {
                    m.push(-(1 + (le - plan.vram_experts_per_layer) as i32));
                }
            }
            local_to_slot.push(m);
            access_counts.push(vec![0u64; plan.local_experts_per_layer]);
        }
        Ok(Self {
            rank,
            world: 1,
            cyclic: false,
            snake_owner: None,
            snake_local: None,
            expert_start,
            local_experts_per_layer: plan.local_experts_per_layer,
            vram_per_layer: plan.vram_experts_per_layer,
            eplb_extra_per_layer: extra,
            fp8_e4m3_experts: use_fp8,
            expert_bytes,
            n_layers,
            vram_slabs,
            host_slabs,
            d_dma_ring,
            dma_ring_slots: plan.dma_ring_slots,
            local_to_slot,
            access_counts,
            vram_hits: 0,
            host_misses: 0,
        })
    }

    #[inline]
    pub fn total_vram_slots_per_layer(&self) -> usize {
        self.vram_per_layer + self.eplb_extra_per_layer
    }

    /// Exact primary `(owner_rank, primary_local_slot)` matching this store's snake/cyclic/block layout.
    #[inline]
    pub fn primary_owner_and_local(&self, layer: usize, global_e: usize) -> (usize, usize) {
        if global_e < 384 {
            if let (Some(ref ow), Some(ref lc)) = (&self.snake_owner, &self.snake_local) {
                if layer < ow.len() {
                    return (ow[layer][global_e] as usize, lc[layer][global_e] as usize);
                }
            }
        }
        if self.cyclic && self.world > 1 {
            ((global_e + layer * 3) % self.world, global_e / self.world)
        } else {
            let per = self.local_experts_per_layer.max(1);
            (global_e / per, global_e % per)
        }
    }

    #[inline]
    pub fn slot_device_ptr(&self, layer: usize, slot: usize) -> CuDevicePtr {
        debug_assert!(slot < self.total_vram_slots_per_layer());
        self.vram_slabs[layer] + (slot * self.expert_bytes) as u64
    }

    #[inline]
    pub fn with_partition(mut self, world: usize, cyclic: bool) -> Self {
        self.world = world.max(1);
        self.cyclic = cyclic && self.world > 1;
        self
    }

    #[inline]
    pub fn with_snake_tables(
        mut self,
        owner: Option<Arc<Vec<[u8; 384]>>>,
        local: Option<Arc<Vec<[u16; 384]>>>,
    ) -> Self {
        self.snake_owner = owner;
        self.snake_local = local;
        self
    }

    /// Map `(layer, global_e)` to `Some(local_e)` if owned by this rank (`0-ULP` snake/cyclic/block bijection).
    #[inline]
    pub fn map_global_to_local(&self, layer: usize, global_e: usize) -> Option<usize> {
        if global_e < 384 {
            if let (Some(ref ow), Some(ref lc)) = (&self.snake_owner, &self.snake_local) {
                if layer < ow.len() {
                    if ow[layer][global_e] as usize == self.rank {
                        let le = lc[layer][global_e] as usize;
                        if le < self.local_experts_per_layer {
                            return Some(le);
                        }
                    }
                    return None;
                }
            }
        }
        if self.cyclic && self.world > 1 {
            if (global_e + layer * 3) % self.world == self.rank {
                let le = global_e / self.world;
                if le < self.local_experts_per_layer {
                    return Some(le);
                }
            }
            None
        } else if global_e >= self.expert_start
            && global_e < self.expert_start + self.local_experts_per_layer
        {
            Some(global_e - self.expert_start)
        } else {
            None
        }
    }

    #[inline]
    pub fn is_cold(&self, layer: usize, local_e: usize) -> bool {
        self.local_to_slot[layer][local_e] < 0
    }

    /// Write one packed `18,800,640`-byte MXFP4 expert blob into its mapped VRAM or pinned DDR5 slot.
    pub fn store_expert_blob(
        &mut self,
        drv: &CudaDriver,
        layer: usize,
        local_e: usize,
        blob: &[u8],
    ) -> Result<(), BackendError> {
        debug_assert_eq!(blob.len(), DSV41_MXFP4_EXPERT_BYTES);
        let slot = self.local_to_slot[layer][local_e];
        if slot >= 0 {
            let dst = self.vram_slabs[layer] + (slot as usize * DSV41_MXFP4_EXPERT_BYTES) as u64;
            drv.upload_into(dst, blob)?;
        } else {
            let h_idx = (-1 - slot) as usize;
            let host = self.host_slabs[layer]
                .as_mut()
                .ok_or_else(|| BackendError::Unavailable("missing host slab for cold expert".into()))?;
            let off = h_idx * DSV41_MXFP4_EXPERT_BYTES;
            host.as_mut_slice()[off..off + DSV41_MXFP4_EXPERT_BYTES].copy_from_slice(blob);
        }
        Ok(())
    }

    /// Resolve a local expert's device base pointer, staging it over PCIe Gen5 async HtoD if cold.
    pub fn resolve_expert_device_ptr(
        &mut self,
        drv: &CudaDriver,
        layer: usize,
        local_e: usize,
        next_dma_slot: &mut usize,
        stream: CuStream,
    ) -> Result<CuDevicePtr, BackendError> {
        self.access_counts[layer][local_e] += 1;
        let slot = self.local_to_slot[layer][local_e];
        if slot >= 0 {
            self.vram_hits += 1;
            return Ok(self.vram_slabs[layer] + (slot as usize * self.expert_bytes) as u64);
        }
        self.host_misses += 1;
        let dma_s = *next_dma_slot;
        *next_dma_slot += 1;
        let d_dst = self.d_dma_ring + ((dma_s % self.dma_ring_slots) * DSV41_MXFP4_EXPERT_BYTES) as u64;
        let h_idx = (-1 - slot) as usize;
        let host = self.host_slabs[layer]
            .as_ref()
            .ok_or_else(|| BackendError::Unavailable("missing host slab".into()))?;
        let h_ptr = unsafe { host.as_ptr().add(h_idx * DSV41_MXFP4_EXPERT_BYTES) };
        unsafe {
            drv.upload_async_raw(d_dst, h_ptr, DSV41_MXFP4_EXPERT_BYTES, stream)?;
        }
        Ok(d_dst)
    }

    /// Promote the top-`vram_per_layer` most-frequently routed experts per layer permanently into
    /// HBM3e VRAM and demote the coldest unused experts to pinned DDR5 (0-ULP bit-identical!).
    /// Returns the number of expert swaps performed across all layers.
    pub fn rebalance_hot_experts(&mut self, drv: &CudaDriver) -> Result<usize, BackendError> {
        if self.vram_per_layer == 0 || self.vram_per_layer >= self.local_experts_per_layer {
            return Ok(0);
        }
        let mut tmp_cold = vec![0u8; DSV41_MXFP4_EXPERT_BYTES];
        let mut total_swaps = 0usize;
        for l in 0..self.n_layers {
            let Some(ref mut hslab) = self.host_slabs[l] else {
                continue;
            };
            let mut order: Vec<usize> = (0..self.local_experts_per_layer).collect();
            let counts = &self.access_counts[l];
            order.sort_by(|&a, &b| counts[b].cmp(&counts[a]).then_with(|| a.cmp(&b)));
            let mut promote: Vec<usize> = Vec::new();
            let mut demote: Vec<usize> = Vec::new();
            for &le in &order[..self.vram_per_layer] {
                if self.local_to_slot[l][le] < 0 {
                    promote.push(le);
                }
            }
            for &le in &order[self.vram_per_layer..] {
                if self.local_to_slot[l][le] >= 0 {
                    demote.push(le);
                }
            }
            debug_assert_eq!(promote.len(), demote.len());
            let host_bytes = hslab.as_mut_slice();
            for (&hot_le, &cold_le) in promote.iter().zip(demote.iter()) {
                let vslot = self.local_to_slot[l][cold_le] as usize;
                let hslot = (-1 - self.local_to_slot[l][hot_le]) as usize;
                let d_vptr = self.vram_slabs[l] + (vslot * DSV41_MXFP4_EXPERT_BYTES) as u64;
                let h_off = hslot * DSV41_MXFP4_EXPERT_BYTES;
                // 1. Save cold expert from VRAM -> tmp_cold
                drv.download(d_vptr, &mut tmp_cold)?;
                // 2. Upload hot expert from pinned DDR5 -> VRAM slot
                drv.upload_into(d_vptr, &host_bytes[h_off..h_off + DSV41_MXFP4_EXPERT_BYTES])?;
                // 3. Copy tmp_cold -> pinned DDR5 slot
                host_bytes[h_off..h_off + DSV41_MXFP4_EXPERT_BYTES].copy_from_slice(&tmp_cold);
                // 4. Swap slot mappings
                self.local_to_slot[l][hot_le] = vslot as i32;
                self.local_to_slot[l][cold_le] = -(1 + hslot as i32);
                total_swaps += 1;
            }
        }
        Ok(total_swaps)
    }

    pub fn free_all(&mut self, drv: &CudaDriver) {
        for ptr in self.vram_slabs.drain(..) {
            if ptr != 0 {
                drv.free(ptr);
            }
        }
        self.host_slabs.clear();
        if self.d_dma_ring != 0 {
            drv.free(self.d_dma_ring);
            self.d_dma_ring = 0;
        }
    }

    pub fn vram_bytes(&self) -> usize {
        (self.vram_per_layer + self.eplb_extra_per_layer) * self.n_layers * self.expert_bytes
            + self.dma_ring_slots * DSV41_MXFP4_EXPERT_BYTES
    }
}

/// Wave-12g pre-unpacked `FP8 E4M3` expert blob size & 256B-aligned section offsets (Theorem 93).
pub const DSV41_FP8_EXPERT_BYTES: usize = 36_495_360;
pub const EXPERT_FP8_OFF_W1_Q: usize = 0;
pub const EXPERT_FP8_OFF_W1_S: usize = 11_796_480;
pub const EXPERT_FP8_OFF_W3_Q: usize = 12_165_120;
pub const EXPERT_FP8_OFF_W3_S: usize = 23_961_600;
pub const EXPERT_FP8_OFF_W2_Q: usize = 24_330_240;
pub const EXPERT_FP8_OFF_W2_S: usize = 36_126_720;

/// Build a `Dsv41Mxfp4ExpertTask` pointing into a contiguous `36,495,360`-byte pre-unpacked FP8 E4M3 expert base ptr.
#[inline]
pub fn expert_task_from_base_fp8(
    d_base: CuDevicePtr,
    pair_off: u32,
    pair_cnt: u32,
) -> Dsv41Mxfp4ExpertTask {
    Dsv41Mxfp4ExpertTask {
        d_w1_q: d_base + EXPERT_FP8_OFF_W1_Q as u64,
        d_w1_s: d_base + EXPERT_FP8_OFF_W1_S as u64,
        d_w3_q: d_base + EXPERT_FP8_OFF_W3_Q as u64,
        d_w3_s: d_base + EXPERT_FP8_OFF_W3_S as u64,
        d_w2_q: d_base + EXPERT_FP8_OFF_W2_Q as u64,
        d_w2_s: d_base + EXPERT_FP8_OFF_W2_S as u64,
        pair_off,
        pair_cnt,
        _pad0: 0,
        _pad1: 0,
    }
}

/// Build a `Dsv41Mxfp4ExpertTask` pointing into a contiguous `18,800,640`-byte MXFP4 expert base ptr.
#[inline]
pub fn expert_task_from_base(
    d_base: CuDevicePtr,
    pair_off: u32,
    pair_cnt: u32,
) -> Dsv41Mxfp4ExpertTask {
    Dsv41Mxfp4ExpertTask {
        d_w1_q: d_base + EXPERT_OFF_W1_Q as u64,
        d_w1_s: d_base + EXPERT_OFF_W1_S as u64,
        d_w3_q: d_base + EXPERT_OFF_W3_Q as u64,
        d_w3_s: d_base + EXPERT_OFF_W3_S as u64,
        d_w2_q: d_base + EXPERT_OFF_W2_Q as u64,
        d_w2_s: d_base + EXPERT_OFF_W2_S as u64,
        pair_off,
        pair_cnt,
        _pad0: 0,
        _pad1: 0,
    }
}

/// Per-layer routed-MoE dispatch payload shared across PCIe-only EP worker threads in
/// **portable page-locked Host DDR5** (`CU_MEMHOSTALLOC_PORTABLE`, direct PCIe Gen5 x16 DMA
/// across ALL GPUs with ZERO CPU memcpy of expert outputs and ZERO NVLink!).
/// Double-buffered (`[2]`) for Dual-Microbatch Ping-Pong (Two-Batch Overlap / TBO).
pub struct PcieEpDispatchSlot {
    /// Portable pinned FP8 `1x32 UE8M0` quantized activations `[max_m, dim]` (`5,120 B/tok`).
    pub act_q_pin: PinnedHostBuf,
    /// Portable pinned UE8M0 activation scales `[max_m, dim/32]` (`160 B/tok`).
    pub act_s_pin: PinnedHostBuf,
    /// Router expert indices `[max_m, topk]`.
    pub topk_idx: Vec<u32>,
    /// Router weights `[max_m, topk]`.
    pub topk_w: Vec<f32>,
    /// Per-peer portable pinned compact combine buffers (`world - 1` entries, each up to `max_pairs * dim * 4` B).
    pub peer_out_pins: Vec<PinnedHostBuf>,
    /// Per-peer exact disjoint flat slot indices (`tok_m * topk + slot_k`) corresponding to rows in `peer_out_pins[peer]`.
    pub peer_dst_slots: Vec<Vec<u32>>,
    pub layer: usize,
    pub m: usize,
    pub topk: usize,
    pub swiglu_limit: f32,
}

impl PcieEpDispatchSlot {
    pub fn alloc_portable(
        drv: &CudaDriver,
        n_peers: usize,
        max_m: usize,
        dim: usize,
        max_topk: usize,
    ) -> Result<Self, BackendError> {
        let act_q_pin = drv.alloc_pinned_host_portable_mapped(max_m * dim)?;
        let act_s_pin = drv.alloc_pinned_host_portable_mapped(max_m * (dim / 32))?;
        let mut peer_out_pins = Vec::with_capacity(n_peers);
        let mut peer_dst_slots = Vec::with_capacity(n_peers);
        for _ in 0..n_peers {
            peer_out_pins.push(drv.alloc_pinned_host_portable_mapped(max_m * max_topk * dim * 4)?);
            peer_dst_slots.push(Vec::with_capacity(max_m * max_topk));
        }
        Ok(Self {
            act_q_pin,
            act_s_pin,
            topk_idx: vec![0u32; max_m * max_topk],
            topk_w: vec![0.0f32; max_m * max_topk],
            peer_out_pins,
            peer_dst_slots,
            layer: 0,
            m: 0,
            topk: max_topk,
            swiglu_limit: 10.0,
        })
    }
}

/// Zero-stall, race-free per-layer & double-buffered Pinned Host Staging Arena
/// (formally proved disjoint, 64-byte aligned, and `< 6 MiB` in `proofs/Dsv41PcieRoofline.lean` Theorem 14).
/// Eliminates all ~920 hidden pageable-memory CUDA stream synchronizations per decode step
/// with ZERO async CPU-GPU overwrite hazards across all 40 layers!
pub struct DpEpPinnedStage {
    buf: PinnedHostBuf,
    /// GPU UVA zero-copy mapped device base pointer (`CU_MEMHOSTALLOC_DEVICEMAP`, `0` if unavailable).
    dev_base: CuDevicePtr,
    /// Wave-5 zero-copy mapped metadata toggle (`COCOON_ZERO_COPY_META != "0"`).
    pub zero_copy_meta: bool,
    pub max_m: usize,
    pub max_pairs: usize,
    n_layers: usize,
    ep_bank_off: [usize; 2],
    rel_tasks: usize,
    rel_tiles: usize,
    rel_pair_tok: usize,
    rel_pair_slot: usize,
    rel_pair_w: usize,
    rel_src_idx: usize,
    rel_local_dst_idx: usize,
    rel_remote_dst_idx: usize,
    off_slot_pre: usize,
    off_slot_post: usize,
    off_fp4_descs: usize,
    off_g_descs: usize,
    off_idx_descs: usize,
    off_dspark_descs: usize,
    off_tok_ids: usize,
    off_pre_init: usize,
    off_copy_pairs_6x: usize,
    off_copy_pairs_1x: usize,
    /// Reusable per-expert pair buckets (zero heap allocs in hot loop).
    pub by_local_e: Vec<Vec<(u32, u32, f32)>>,
    pub active_local: Vec<usize>,
    /// Wave-11b zero-alloc heterogeneous MoE tile buckets (`BM=64/32/16/8`, Lean 4 Theorem 72).
    pub tiles_b64: Vec<u32>,
    pub tiles_b32: Vec<u32>,
    pub tiles_b16: Vec<u32>,
    pub tiles_b8: Vec<u32>,
    pub combined_topk_idx: Vec<u32>,
    pub combined_topk_w: Vec<f32>,
    /// Compacted remote token provenance `(src_rank, orig_tm)` for selective FP8 HtoD!
    pub remote_orig_meta: Vec<(usize, usize)>,
}

impl DpEpPinnedStage {
    #[inline]
    fn align64(n: usize) -> usize {
        (n + 63) & !63
    }

    pub fn alloc(
        drv: &CudaDriver,
        max_m: usize,
        max_pairs: usize,
        local_experts: usize,
    ) -> Result<Self, BackendError> {
        let n_layers = 40usize;
        let rel_tasks = 0usize;
        let rel_tiles = Self::align64(rel_tasks + 384 * std::mem::size_of::<Dsv41Mxfp4ExpertTask>());
        let rel_pair_tok = Self::align64(rel_tiles + (max_pairs + 384) * 4);
        let rel_pair_slot = Self::align64(rel_pair_tok + max_pairs * 4);
        let rel_pair_w = Self::align64(rel_pair_slot + max_pairs * 4);
        let rel_src_idx = Self::align64(rel_pair_w + max_pairs * 4);
        let rel_local_dst_idx = Self::align64(rel_src_idx + max_pairs * 4);
        let rel_remote_dst_idx = Self::align64(rel_local_dst_idx + max_pairs * 4);
        let max_m_all = (max_pairs / 6).max(max_m);
        let ep_bank_bytes = Self::align64(rel_remote_dst_idx + max_pairs * 4);

        let ep0 = 0usize;
        let ep1 = Self::align64(ep0 + ep_bank_bytes);
        let off_slot_pre = Self::align64(ep1 + ep_bank_bytes);
        let off_slot_post = Self::align64(off_slot_pre + n_layers * max_m * std::mem::size_of::<Dsv41BatchSlotDesc>());
        let off_fp4_descs = Self::align64(off_slot_post + n_layers * max_m * std::mem::size_of::<Dsv41BatchSlotDesc>());
        let off_g_descs = Self::align64(off_fp4_descs + n_layers * max_m * std::mem::size_of::<Dsv41Fp4GatherDesc>());
        let off_idx_descs = Self::align64(off_g_descs + 4 * max_m * std::mem::size_of::<Dsv41BatchSlotDesc>());
        let off_dspark_descs = Self::align64(off_idx_descs + 4 * max_m * std::mem::size_of::<Dsv41BatchSlotDesc>());
        let off_tok_ids = Self::align64(off_dspark_descs + 3 * max_m * std::mem::size_of::<Dsv41BatchSlotDesc>());
        let off_pre_init = Self::align64(off_tok_ids + 4 * max_m * 4);
        // 8 banks of `6 * max_m` `[u64; 2]` pairs (CSA2 ratio-2 merge + pend across 3 layers + DSpark rollback)
        let off_copy_pairs_6x = Self::align64(off_pre_init + max_m * 4 * 4);
        // 16 banks of `max_m` `[u64; 2]` pairs (CSA2 idx_k/pk/sc across 4 layers + DSpark tap gather/scatter)
        let off_copy_pairs_1x = Self::align64(off_copy_pairs_6x + 8 * 6 * max_m * 16);
        let total_bytes = Self::align64(off_copy_pairs_1x + 16 * max_m * 16);

        let buf = drv
            .alloc_pinned_host_portable_mapped(total_bytes)
            .or_else(|_| drv.alloc_pinned_host_mapped(total_bytes))
            .or_else(|_| drv.alloc_pinned_host(total_bytes))?;
        let dev_base = buf.dev_ptr();
        // Wave-5 silicon calibration on 600W 8x RTX PRO 6000 (EPYC 9575F): uncached PCIe UVA kernel
        // reads are 6.6x-10x slower than explicit async DMA on B=1..64, so zero-copy UVA stays opt-in OFF.
        let zero_copy_meta =
            dev_base != 0 && std::env::var("COCOON_ZERO_COPY_META").ok().as_deref() == Some("1");
        unsafe {
            let p = (buf.as_ptr() as *const u8).add(off_pre_init) as *mut f32;
            let sl = std::slice::from_raw_parts_mut(p, max_m * 4);
            sl.fill(0.0);
            for i in 0..max_m {
                sl[i * 4] = 1.0;
            }
        }
        Ok(Self {
            buf,
            dev_base,
            zero_copy_meta,
            max_m,
            max_pairs,
            n_layers,
            ep_bank_off: [ep0, ep1],
            rel_tasks,
            rel_tiles,
            rel_pair_tok,
            rel_pair_slot,
            rel_pair_w,
            rel_src_idx,
            rel_local_dst_idx,
            rel_remote_dst_idx,
            off_slot_pre,
            off_slot_post,
            off_fp4_descs,
            off_g_descs,
            off_idx_descs,
            off_dspark_descs,
            off_tok_ids,
            off_pre_init,
            off_copy_pairs_6x,
            off_copy_pairs_1x,
            by_local_e: (0..local_experts.max(384)).map(|_| Vec::with_capacity(64)).collect(),
            active_local: Vec::with_capacity(local_experts.max(384)),
            tiles_b64: Vec::with_capacity(local_experts.max(384) * 2),
            tiles_b32: Vec::with_capacity(local_experts.max(384) * 2),
            tiles_b16: Vec::with_capacity(local_experts.max(384) * 2),
            tiles_b8: Vec::with_capacity(local_experts.max(384) * 2),
            combined_topk_idx: Vec::with_capacity(max_pairs),
            combined_topk_w: Vec::with_capacity(max_pairs),
            remote_orig_meta: Vec::with_capacity(max_m_all),
        })
    }

    #[inline]
    fn base_u8(&self) -> *const u8 {
        self.buf.as_ptr() as *const u8
    }

    #[inline]
    pub fn tasks_ptr(&self, bank: usize) -> *const std::ffi::c_void {
        unsafe { self.base_u8().add(self.ep_bank_off[bank & 1] + self.rel_tasks) as *const std::ffi::c_void }
    }
    #[inline]
    pub fn tiles_ptr(&self, bank: usize) -> *const std::ffi::c_void {
        unsafe { self.base_u8().add(self.ep_bank_off[bank & 1] + self.rel_tiles) as *const std::ffi::c_void }
    }
    #[inline]
    pub fn pair_tok_ptr(&self, bank: usize) -> *const std::ffi::c_void {
        unsafe { self.base_u8().add(self.ep_bank_off[bank & 1] + self.rel_pair_tok) as *const std::ffi::c_void }
    }
    #[inline]
    pub fn pair_slot_ptr(&self, bank: usize) -> *const std::ffi::c_void {
        unsafe { self.base_u8().add(self.ep_bank_off[bank & 1] + self.rel_pair_slot) as *const std::ffi::c_void }
    }
    #[inline]
    pub fn pair_w_ptr(&self, bank: usize) -> *const std::ffi::c_void {
        unsafe { self.base_u8().add(self.ep_bank_off[bank & 1] + self.rel_pair_w) as *const std::ffi::c_void }
    }
    #[inline]
    pub fn src_idx_ptr(&self, bank: usize) -> *const std::ffi::c_void {
        unsafe { self.base_u8().add(self.ep_bank_off[bank & 1] + self.rel_src_idx) as *const std::ffi::c_void }
    }
    #[inline]
    pub fn local_dst_idx_ptr(&self, bank: usize) -> *const std::ffi::c_void {
        unsafe { self.base_u8().add(self.ep_bank_off[bank & 1] + self.rel_local_dst_idx) as *const std::ffi::c_void }
    }
    #[inline]
    pub fn remote_dst_idx_mut(&mut self, bank: usize) -> &mut [u32] {
        unsafe {
            std::slice::from_raw_parts_mut(
                self.base_u8().add(self.ep_bank_off[bank & 1] + self.rel_remote_dst_idx) as *mut u32,
                self.max_pairs,
            )
        }
    }
    #[inline]
    pub fn remote_dst_idx_ptr(&self, bank: usize) -> *const std::ffi::c_void {
        unsafe { self.base_u8().add(self.ep_bank_off[bank & 1] + self.rel_remote_dst_idx) as *const std::ffi::c_void }
    }
    #[inline]
    pub fn tasks_dev_ptr(&self, bank: usize) -> CuDevicePtr {
        self.dev_base + (self.ep_bank_off[bank & 1] + self.rel_tasks) as u64
    }
    #[inline]
    pub fn tiles_dev_ptr(&self, bank: usize) -> CuDevicePtr {
        self.dev_base + (self.ep_bank_off[bank & 1] + self.rel_tiles) as u64
    }
    #[inline]
    pub fn pair_tok_dev_ptr(&self, bank: usize) -> CuDevicePtr {
        self.dev_base + (self.ep_bank_off[bank & 1] + self.rel_pair_tok) as u64
    }
    #[inline]
    pub fn pair_slot_dev_ptr(&self, bank: usize) -> CuDevicePtr {
        self.dev_base + (self.ep_bank_off[bank & 1] + self.rel_pair_slot) as u64
    }
    #[inline]
    pub fn pair_w_dev_ptr(&self, bank: usize) -> CuDevicePtr {
        self.dev_base + (self.ep_bank_off[bank & 1] + self.rel_pair_w) as u64
    }
    #[inline]
    pub fn src_idx_dev_ptr(&self, bank: usize) -> CuDevicePtr {
        self.dev_base + (self.ep_bank_off[bank & 1] + self.rel_src_idx) as u64
    }
    #[inline]
    pub fn remote_dst_idx_dev_ptr(&self, bank: usize) -> CuDevicePtr {
        self.dev_base + (self.ep_bank_off[bank & 1] + self.rel_remote_dst_idx) as u64
    }
    #[inline]
    pub fn has_zero_copy_meta(&self) -> bool {
        self.zero_copy_meta && self.dev_base != 0
    }
    #[inline]
    pub fn idx_descs_mut(&mut self, kv_si: usize) -> &mut [Dsv41BatchSlotDesc] {
        let s = kv_si & 3;
        let stride = self.max_m * std::mem::size_of::<Dsv41BatchSlotDesc>();
        unsafe {
            std::slice::from_raw_parts_mut(
                self.base_u8().add(self.off_idx_descs + s * stride) as *mut Dsv41BatchSlotDesc,
                self.max_m,
            )
        }
    }
    #[inline]
    pub fn idx_descs_ptr(&self, kv_si: usize) -> *const std::ffi::c_void {
        let s = kv_si & 3;
        let stride = self.max_m * std::mem::size_of::<Dsv41BatchSlotDesc>();
        unsafe { self.base_u8().add(self.off_idx_descs + s * stride) as *const std::ffi::c_void }
    }
    #[inline]
    pub fn dspark_descs_mut(&mut self, s: usize) -> &mut [Dsv41BatchSlotDesc] {
        let si = s % 3;
        let stride = self.max_m * std::mem::size_of::<Dsv41BatchSlotDesc>();
        unsafe {
            std::slice::from_raw_parts_mut(
                self.base_u8().add(self.off_dspark_descs + si * stride) as *mut Dsv41BatchSlotDesc,
                self.max_m,
            )
        }
    }
    #[inline]
    pub fn dspark_descs_ptr(&self, s: usize) -> *const std::ffi::c_void {
        let si = s % 3;
        let stride = self.max_m * std::mem::size_of::<Dsv41BatchSlotDesc>();
        unsafe { self.base_u8().add(self.off_dspark_descs + si * stride) as *const std::ffi::c_void }
    }
    #[inline]
    pub fn copy_pairs_6x_mut(&mut self, bank: usize) -> &mut [[u64; 2]] {
        let b = bank & 7;
        let cap = 6 * self.max_m;
        unsafe {
            std::slice::from_raw_parts_mut(
                self.base_u8().add(self.off_copy_pairs_6x + b * cap * 16) as *mut [u64; 2],
                cap,
            )
        }
    }
    #[inline]
    pub fn copy_pairs_6x_ptr(&self, bank: usize) -> *const std::ffi::c_void {
        let b = bank & 7;
        let cap = 6 * self.max_m;
        unsafe { self.base_u8().add(self.off_copy_pairs_6x + b * cap * 16) as *const std::ffi::c_void }
    }
    #[inline]
    pub fn copy_pairs_1x_mut(&mut self, bank: usize) -> &mut [[u64; 2]] {
        let b = bank & 15;
        let cap = self.max_m;
        unsafe {
            std::slice::from_raw_parts_mut(
                self.base_u8().add(self.off_copy_pairs_1x + b * cap * 16) as *mut [u64; 2],
                cap,
            )
        }
    }
    #[inline]
    pub fn copy_pairs_1x_ptr(&self, bank: usize) -> *const std::ffi::c_void {
        let b = bank & 15;
        let cap = self.max_m;
        unsafe { self.base_u8().add(self.off_copy_pairs_1x + b * cap * 16) as *const std::ffi::c_void }
    }
    #[inline]
    pub fn slot_pre_mut(&mut self, layer: usize) -> &mut [Dsv41BatchSlotDesc] {
        let l = layer % self.n_layers;
        let stride = self.max_m * std::mem::size_of::<Dsv41BatchSlotDesc>();
        unsafe {
            std::slice::from_raw_parts_mut(
                self.base_u8().add(self.off_slot_pre + l * stride) as *mut Dsv41BatchSlotDesc,
                self.max_m,
            )
        }
    }
    #[inline]
    pub fn slot_pre_ptr(&self, layer: usize) -> *const std::ffi::c_void {
        let l = layer % self.n_layers;
        let stride = self.max_m * std::mem::size_of::<Dsv41BatchSlotDesc>();
        unsafe { self.base_u8().add(self.off_slot_pre + l * stride) as *const std::ffi::c_void }
    }
    #[inline]
    pub fn slot_post_mut(&mut self, layer: usize) -> &mut [Dsv41BatchSlotDesc] {
        let l = layer % self.n_layers;
        let stride = self.max_m * std::mem::size_of::<Dsv41BatchSlotDesc>();
        unsafe {
            std::slice::from_raw_parts_mut(
                self.base_u8().add(self.off_slot_post + l * stride) as *mut Dsv41BatchSlotDesc,
                self.max_m,
            )
        }
    }
    #[inline]
    pub fn slot_post_ptr(&self, layer: usize) -> *const std::ffi::c_void {
        let l = layer % self.n_layers;
        let stride = self.max_m * std::mem::size_of::<Dsv41BatchSlotDesc>();
        unsafe { self.base_u8().add(self.off_slot_post + l * stride) as *const std::ffi::c_void }
    }
    #[inline]
    pub fn fp4_descs_mut(&mut self, layer: usize) -> &mut [Dsv41Fp4GatherDesc] {
        let l = layer % self.n_layers;
        let stride = self.max_m * std::mem::size_of::<Dsv41Fp4GatherDesc>();
        unsafe {
            std::slice::from_raw_parts_mut(
                self.base_u8().add(self.off_fp4_descs + l * stride) as *mut Dsv41Fp4GatherDesc,
                self.max_m,
            )
        }
    }
    #[inline]
    pub fn fp4_descs_ptr(&self, layer: usize) -> *const std::ffi::c_void {
        let l = layer % self.n_layers;
        let stride = self.max_m * std::mem::size_of::<Dsv41Fp4GatherDesc>();
        unsafe { self.base_u8().add(self.off_fp4_descs + l * stride) as *const std::ffi::c_void }
    }
    #[inline]
    pub fn g_descs_mut(&mut self, kv_si: usize) -> &mut [Dsv41BatchSlotDesc] {
        let s = kv_si & 3;
        let stride = self.max_m * std::mem::size_of::<Dsv41BatchSlotDesc>();
        unsafe {
            std::slice::from_raw_parts_mut(
                self.base_u8().add(self.off_g_descs + s * stride) as *mut Dsv41BatchSlotDesc,
                self.max_m,
            )
        }
    }
    #[inline]
    pub fn g_descs_ptr(&self, kv_si: usize) -> *const std::ffi::c_void {
        let s = kv_si & 3;
        let stride = self.max_m * std::mem::size_of::<Dsv41BatchSlotDesc>();
        unsafe { self.base_u8().add(self.off_g_descs + s * stride) as *const std::ffi::c_void }
    }
    #[inline]
    pub fn tok_ids_mut(&mut self, slot: usize) -> &mut [u32] {
        let s = slot & 3;
        unsafe {
            std::slice::from_raw_parts_mut(
                self.base_u8().add(self.off_tok_ids + s * self.max_m * 4) as *mut u32,
                self.max_m,
            )
        }
    }
    #[inline]
    pub fn tok_ids_ptr(&self, slot: usize) -> *const std::ffi::c_void {
        let s = slot & 3;
        unsafe { self.base_u8().add(self.off_tok_ids + s * self.max_m * 4) as *const std::ffi::c_void }
    }
    #[inline]
    pub fn pre_init_ptr(&self) -> *const std::ffi::c_void {
        unsafe { self.base_u8().add(self.off_pre_init) as *const std::ffi::c_void }
    }
}

/// Zero-stall, zero-heap-alloc pinned version of `run_local_ep_moe_rank` with automatic
/// `0-ULP` `BM = 32` dispatch whenever any active expert has `> 8` routed pairs!
#[allow(clippy::too_many_arguments)]
pub fn run_local_ep_moe_rank_pinned(
    nv: &CocoonNvBackend,
    store: &mut LocalMxfp4ExpertStore,
    stage: &mut DpEpPinnedStage,
    stream: CuStream,
    layer: usize,
    m: usize,
    dim: usize,
    inter: usize,
    topk: usize,
    swiglu_limit: f32,
    topk_idx: &[u32],
    topk_w: &[f32],
    d_aq: CuDevicePtr,
    d_as: CuDevicePtr,
    d_tasks: CuDevicePtr,
    d_tiles: CuDevicePtr,
    d_pair_tok: CuDevicePtr,
    d_pair_slot: CuDevicePtr,
    d_pair_w: CuDevicePtr,
    d_mid_q: CuDevicePtr,
    d_mid_s: CuDevicePtr,
    d_slots_out: CuDevicePtr,
) -> Result<usize, BackendError> {
    run_local_ep_moe_rank_pinned_bank(
        nv,
        store,
        stage,
        stream,
        layer,
        layer & 1,
        m,
        dim,
        inter,
        topk,
        swiglu_limit,
        topk_idx,
        topk_w,
        d_aq,
        d_as,
        d_tasks,
        d_tiles,
        d_pair_tok,
        d_pair_slot,
        d_pair_w,
        d_mid_q,
        d_mid_s,
        d_slots_out,
    )
}

/// Same as `run_local_ep_moe_rank_pinned` with an explicit `bank ∈ {0, 1}` for Wave-5 TBO DualPipe!
#[allow(clippy::too_many_arguments)]
pub fn run_local_ep_moe_rank_pinned_bank(
    nv: &CocoonNvBackend,
    store: &mut LocalMxfp4ExpertStore,
    stage: &mut DpEpPinnedStage,
    stream: CuStream,
    layer: usize,
    bank_in: usize,
    m: usize,
    dim: usize,
    inter: usize,
    topk: usize,
    swiglu_limit: f32,
    topk_idx: &[u32],
    topk_w: &[f32],
    d_aq: CuDevicePtr,
    d_as: CuDevicePtr,
    d_tasks: CuDevicePtr,
    d_tiles: CuDevicePtr,
    d_pair_tok: CuDevicePtr,
    d_pair_slot: CuDevicePtr,
    d_pair_w: CuDevicePtr,
    d_mid_q: CuDevicePtr,
    d_mid_s: CuDevicePtr,
    d_slots_out: CuDevicePtr,
) -> Result<usize, BackendError> {
    let n_loc = store.local_experts_per_layer;
    let bank = bank_in & 1;

    if stage.by_local_e.len() < n_loc {
        stage.by_local_e.resize_with(n_loc, Vec::new);
    }
    for v in &mut stage.by_local_e[..n_loc] {
        v.clear();
    }
    let mut total_local_pairs = 0usize;
    for tok_m in 0..m {
        for slot_k in 0..topk {
            let e = topk_idx[tok_m * topk + slot_k] as usize;
            if let Some(le) = store.map_global_to_local(layer, e) {
                stage.by_local_e[le].push((tok_m as u32, slot_k as u32, topk_w[tok_m * topk + slot_k]));
                total_local_pairs += 1;
            }
        }
    }
    if total_local_pairs == 0 {
        return Ok(0);
    }

    stage.active_local.clear();
    let mut max_pair_cnt = 0usize;
    for le in 0..n_loc {
        let cnt = stage.by_local_e[le].len();
        if cnt > 0 {
            stage.active_local.push(le);
            if cnt > max_pair_cnt {
                max_pair_cnt = cnt;
            }
        }
    }

    let fp8_exp = store.fp8_e4m3_experts;
    let has_bm64 = fp8_exp
        || (dim % 128 == 0
            && inter % 128 == 0
            && nv.has_dsv41_sm120_moe_bm64()
            && std::env::var("COCOON_MOE_BM64").ok().as_deref() != Some("0"));
    let has_bm32 = fp8_exp || nv.has_dsv41_batched();
    let has_bm16 = !fp8_exp && dim % 128 == 0 && inter % 128 == 0 && nv.has_dsv41_sm90a_moe_bm16();
    let hetero_on = fp8_exp || (has_bm32 && std::env::var("COCOON_MOE_HETERO").ok().as_deref() != Some("0"));

    let bm64_min_pairs = std::env::var("COCOON_MOE_BM64_MIN_PAIRS")
        .ok()
        .and_then(|s| s.parse::<usize>().ok())
        .unwrap_or(48);
    let use_bm64_homog = max_pair_cnt >= bm64_min_pairs && has_bm64;
    let use_bm32_homog = !use_bm64_homog && max_pair_cnt > 8 && has_bm32;
    let tile_m_homog: u32 = if use_bm64_homog { 64 } else if use_bm32_homog { 32 } else { 8 };

    let mut pos = 0usize;
    let n_active = stage.active_local.len();
    while pos < n_active {
        let mut n_tasks = 0usize;
        let mut n_tiles = 0usize;
        let mut n_pairs = 0usize;
        let mut dma_used = 0usize;
        stage.tiles_b64.clear();
        stage.tiles_b32.clear();
        stage.tiles_b16.clear();
        stage.tiles_b8.clear();

        while pos < n_active {
            let le = stage.active_local[pos];
            let is_cold = store.is_cold(layer, le);
            if is_cold && store.dma_ring_slots > 0 && dma_used >= store.dma_ring_slots {
                break;
            }
            let d_base = store.resolve_expert_device_ptr(&nv.drv, layer, le, &mut dma_used, stream)?;
            let task_idx = n_tasks as u32;
            let pair_off = n_pairs as u32;
            let pair_cnt = stage.by_local_e[le].len() as u32;

            unsafe {
                let b_off = stage.ep_bank_off[bank];
                let base = stage.base_u8().add(b_off);
                let pt = base.add(stage.rel_pair_tok) as *mut u32;
                let ps = base.add(stage.rel_pair_slot) as *mut u32;
                let pw = base.add(stage.rel_pair_w) as *mut f32;
                let tk = base.add(stage.rel_tasks) as *mut Dsv41Mxfp4ExpertTask;
                let tl = base.add(stage.rel_tiles) as *mut u32;
                for &(tm, sk, rw) in &stage.by_local_e[le] {
                    *pt.add(n_pairs) = tm;
                    *ps.add(n_pairs) = sk;
                    *pw.add(n_pairs) = rw;
                    n_pairs += 1;
                }
                *tk.add(n_tasks) = if fp8_exp {
                    expert_task_from_base_fp8(d_base, pair_off, pair_cnt)
                } else {
                    expert_task_from_base(d_base, pair_off, pair_cnt)
                };
                n_tasks += 1;
                if fp8_exp {
                    if pair_cnt >= 33 {
                        let n64 = pair_cnt / 64;
                        let rem = pair_cnt % 64;
                        for mt in 0..n64 {
                            stage.tiles_b64.push((task_idx << 16) | mt);
                        }
                        if rem > 0 {
                            if rem <= 32 {
                                stage.tiles_b32.push((task_idx << 16) | (n64 * 2));
                            } else {
                                stage.tiles_b64.push((task_idx << 16) | n64);
                            }
                        }
                    } else {
                        stage.tiles_b32.push(task_idx << 16);
                    }
                } else if hetero_on {
                    // Wave-11b Per-Expert Heterogeneous BM=8/16/32/64 Bucketing (Lean 4 Theorem 72, 0-ULP!):
                    // Eliminates the all-96-experts BM=64 cliff when 1 hot expert crosses 48 tokens!
                    if has_bm64 && pair_cnt >= 33 {
                        let n64 = pair_cnt / 64;
                        let rem = pair_cnt % 64;
                        for mt in 0..n64 {
                            stage.tiles_b64.push((task_idx << 16) | mt);
                        }
                        if rem > 0 {
                            if rem <= 8 {
                                stage.tiles_b8.push((task_idx << 16) | (n64 * 8));
                            } else if has_bm16 && rem <= 16 {
                                stage.tiles_b16.push((task_idx << 16) | (n64 * 4));
                            } else if rem <= 32 {
                                stage.tiles_b32.push((task_idx << 16) | (n64 * 2));
                            } else {
                                stage.tiles_b64.push((task_idx << 16) | n64);
                            }
                        }
                    } else if pair_cnt <= 8 {
                        stage.tiles_b8.push(task_idx << 16);
                    } else if has_bm16 && pair_cnt <= 16 {
                        stage.tiles_b16.push(task_idx << 16);
                    } else if pair_cnt <= 32 {
                        stage.tiles_b32.push(task_idx << 16);
                    } else {
                        let n32 = pair_cnt / 32;
                        let rem = pair_cnt % 32;
                        for mt in 0..n32 {
                            stage.tiles_b32.push((task_idx << 16) | mt);
                        }
                        if rem > 0 {
                            if rem <= 8 {
                                stage.tiles_b8.push((task_idx << 16) | (n32 * 4));
                            } else if has_bm16 && rem <= 16 {
                                stage.tiles_b16.push((task_idx << 16) | (n32 * 2));
                            } else {
                                stage.tiles_b32.push((task_idx << 16) | n32);
                            }
                        }
                    }
                } else {
                    let n_mtiles = pair_cnt.div_ceil(tile_m_homog);
                    for mt in 0..n_mtiles {
                        *tl.add(n_tiles) = (task_idx << 16) | mt;
                        n_tiles += 1;
                    }
                }
            }
            pos += 1;
        }

        let (off64, n64, off32, n32, off16, n16, off8, n8) = if hetero_on {
            let mut cur = 0usize;
            let o64 = cur;
            let c64 = stage.tiles_b64.len();
            cur += c64;
            let o32 = cur;
            let c32 = stage.tiles_b32.len();
            cur += c32;
            let o16 = cur;
            let c16 = stage.tiles_b16.len();
            cur += c16;
            let o8 = cur;
            let c8 = stage.tiles_b8.len();
            cur += c8;
            unsafe {
                let b_off = stage.ep_bank_off[bank];
                let tl = stage.base_u8().add(b_off + stage.rel_tiles) as *mut u32;
                if c64 > 0 {
                    std::ptr::copy_nonoverlapping(stage.tiles_b64.as_ptr(), tl.add(o64), c64);
                }
                if c32 > 0 {
                    std::ptr::copy_nonoverlapping(stage.tiles_b32.as_ptr(), tl.add(o32), c32);
                }
                if c16 > 0 {
                    std::ptr::copy_nonoverlapping(stage.tiles_b16.as_ptr(), tl.add(o16), c16);
                }
                if c8 > 0 {
                    std::ptr::copy_nonoverlapping(stage.tiles_b8.as_ptr(), tl.add(o8), c8);
                }
            }
            n_tiles = cur;
            (o64, c64 as u32, o32, c32 as u32, o16, c16 as u32, o8, c8 as u32)
        } else {
            (0, 0, 0, 0, 0, 0, 0, 0)
        };

        // Wave-5/12 Zero-Copy Mapped Metadata (Lean 4 Theorems 32 & 80): up to `n_pairs <= 512` (covers B=512!),
        // pass mapped GPU UVA pointers directly into MoE kernels -> ZERO PCIe HtoD DMA launches (-200 DMAs/step)!
        let (use_tasks, use_tiles, use_pt, use_ps, use_pw) = if n_pairs <= 512 && stage.has_zero_copy_meta() {
            (
                stage.tasks_dev_ptr(bank),
                stage.tiles_dev_ptr(bank),
                stage.pair_tok_dev_ptr(bank),
                stage.pair_slot_dev_ptr(bank),
                stage.pair_w_dev_ptr(bank),
            )
        } else {
            unsafe {
                nv.drv.upload_async_raw(
                    d_tasks,
                    stage.tasks_ptr(bank),
                    n_tasks * std::mem::size_of::<Dsv41Mxfp4ExpertTask>(),
                    stream,
                )?;
                nv.drv.upload_async_raw(d_tiles, stage.tiles_ptr(bank), n_tiles * 4, stream)?;
                nv.drv.upload_async_raw(d_pair_tok, stage.pair_tok_ptr(bank), n_pairs * 4, stream)?;
                nv.drv.upload_async_raw(d_pair_slot, stage.pair_slot_ptr(bank), n_pairs * 4, stream)?;
                nv.drv.upload_async_raw(d_pair_w, stage.pair_w_ptr(bank), n_pairs * 4, stream)?;
            }
            (d_tasks, d_tiles, d_pair_tok, d_pair_slot, d_pair_w)
        };

        if fp8_exp {
            if n64 > 0 {
                nv.launch_dsv41_sm90a_fp8_moe_gu_indirect(
                    64, d_aq, d_as, use_tasks, use_tiles + (off64 as u64) * 4, use_pt, use_pw,
                    d_mid_q, d_mid_s, n64, 0, dim as u32, inter as u32, swiglu_limit, stream,
                )?;
            }
            if n32 > 0 {
                nv.launch_dsv41_sm90a_fp8_moe_gu_indirect(
                    32, d_aq, d_as, use_tasks, use_tiles + (off32 as u64) * 4, use_pt, use_pw,
                    d_mid_q, d_mid_s, n32, 0, dim as u32, inter as u32, swiglu_limit, stream,
                )?;
            }
            if n64 > 0 {
                nv.launch_dsv41_sm90a_fp8_moe_down_indirect(
                    64, d_mid_q, d_mid_s, use_tasks, use_tiles + (off64 as u64) * 4, use_pt, use_ps,
                    d_slots_out, n64, 0, inter as u32, dim as u32, topk as u32, stream,
                )?;
            }
            if n32 > 0 {
                nv.launch_dsv41_sm90a_fp8_moe_down_indirect(
                    32, d_mid_q, d_mid_s, use_tasks, use_tiles + (off32 as u64) * 4, use_pt, use_ps,
                    d_slots_out, n32, 0, inter as u32, dim as u32, topk as u32, stream,
                )?;
            }
        } else if hetero_on {
            if n64 > 0 {
                nv.launch_dsv41_mxfp4_moe_gu_swiglu_quant_bm64(
                    d_aq, d_as, use_tasks, use_tiles + (off64 as u64) * 4, use_pt, use_pw,
                    d_mid_q, d_mid_s, n64, dim as u32, inter as u32, swiglu_limit, stream,
                )?;
            }
            if n32 > 0 {
                nv.launch_dsv41_mxfp4_moe_gu_swiglu_quant_bm32(
                    d_aq, d_as, use_tasks, use_tiles + (off32 as u64) * 4, use_pt, use_pw,
                    d_mid_q, d_mid_s, n32, dim as u32, inter as u32, swiglu_limit, stream,
                )?;
            }
            if n16 > 0 {
                nv.launch_dsv41_mxfp4_moe_gu_swiglu_quant_bm16(
                    d_aq, d_as, use_tasks, use_tiles + (off16 as u64) * 4, use_pt, use_pw,
                    d_mid_q, d_mid_s, n16, dim as u32, inter as u32, swiglu_limit, stream,
                )?;
            }
            if n8 > 0 {
                nv.launch_dsv41_mxfp4_moe_gu_swiglu_quant(
                    d_aq, d_as, use_tasks, use_tiles + (off8 as u64) * 4, use_pt, use_pw,
                    d_mid_q, d_mid_s, n8, dim as u32, inter as u32, swiglu_limit, stream,
                )?;
            }
            if n64 > 0 {
                nv.launch_dsv41_mxfp4_moe_down_scatter_bm64(
                    d_mid_q, d_mid_s, use_tasks, use_tiles + (off64 as u64) * 4, use_pt, use_ps,
                    d_slots_out, n64, inter as u32, dim as u32, topk as u32, stream,
                )?;
            }
            if n32 > 0 {
                nv.launch_dsv41_mxfp4_moe_down_scatter_bm32(
                    d_mid_q, d_mid_s, use_tasks, use_tiles + (off32 as u64) * 4, use_pt, use_ps,
                    d_slots_out, n32, inter as u32, dim as u32, topk as u32, stream,
                )?;
            }
            if n16 > 0 {
                nv.launch_dsv41_mxfp4_moe_down_scatter_bm16(
                    d_mid_q, d_mid_s, use_tasks, use_tiles + (off16 as u64) * 4, use_pt, use_ps,
                    d_slots_out, n16, inter as u32, dim as u32, topk as u32, stream,
                )?;
            }
            if n8 > 0 {
                nv.launch_dsv41_mxfp4_moe_down_scatter(
                    d_mid_q, d_mid_s, use_tasks, use_tiles + (off8 as u64) * 4, use_pt, use_ps,
                    d_slots_out, n8, inter as u32, dim as u32, topk as u32, stream,
                )?;
            }
        } else {
            let nt = n_tiles as u32;
            if use_bm64_homog {
                nv.launch_dsv41_mxfp4_moe_gu_swiglu_quant_bm64(
                    d_aq, d_as, use_tasks, use_tiles, use_pt, use_pw,
                    d_mid_q, d_mid_s, nt, dim as u32, inter as u32, swiglu_limit, stream,
                )?;
                nv.launch_dsv41_mxfp4_moe_down_scatter_bm64(
                    d_mid_q, d_mid_s, use_tasks, use_tiles, use_pt, use_ps,
                    d_slots_out, nt, inter as u32, dim as u32, topk as u32, stream,
                )?;
            } else if use_bm32_homog {
                nv.launch_dsv41_mxfp4_moe_gu_swiglu_quant_bm32(
                    d_aq, d_as, use_tasks, use_tiles, use_pt, use_pw,
                    d_mid_q, d_mid_s, nt, dim as u32, inter as u32, swiglu_limit, stream,
                )?;
                nv.launch_dsv41_mxfp4_moe_down_scatter_bm32(
                    d_mid_q, d_mid_s, use_tasks, use_tiles, use_pt, use_ps,
                    d_slots_out, nt, inter as u32, dim as u32, topk as u32, stream,
                )?;
            } else {
                nv.launch_dsv41_mxfp4_moe_gu_swiglu_quant(
                    d_aq, d_as, use_tasks, use_tiles, use_pt, use_pw,
                    d_mid_q, d_mid_s, nt, dim as u32, inter as u32, swiglu_limit, stream,
                )?;
                nv.launch_dsv41_mxfp4_moe_down_scatter(
                    d_mid_q, d_mid_s, use_tasks, use_tiles, use_pt, use_ps,
                    d_slots_out, nt, inter as u32, dim as u32, topk as u32, stream,
                )?;
            }
        }
        if pos < n_active {
            nv.drv.sync_stream(stream)?;
        }
    }

    Ok(total_local_pairs)
}

/// Execute ONE EP rank's owned routed MXFP4 experts for `(layer, m, topk)` on `nv` (strictly
/// over local VRAM + pinned Host DDR5 ring) and write each computed output into its disjoint
/// `(tok_m, slot_k)` row of `d_slots_out`!
///
/// Handles arbitrary cold-expert counts by flushing micro-waves whenever the DMA staging ring
/// (`dma_ring_slots`) fills, guaranteeing ZERO overwrite hazards and `0-ULP` determinism!
#[allow(clippy::too_many_arguments)]
pub fn run_local_ep_moe_rank(
    nv: &CocoonNvBackend,
    store: &mut LocalMxfp4ExpertStore,
    stream: CuStream,
    layer: usize,
    m: usize,
    dim: usize,
    inter: usize,
    topk: usize,
    swiglu_limit: f32,
    topk_idx: &[u32],
    topk_w: &[f32],
    d_aq: CuDevicePtr,
    d_as: CuDevicePtr,
    d_tasks: CuDevicePtr,
    d_tiles: CuDevicePtr,
    d_pair_tok: CuDevicePtr,
    d_pair_slot: CuDevicePtr,
    d_pair_w: CuDevicePtr,
    d_mid_q: CuDevicePtr,
    d_mid_s: CuDevicePtr,
    d_slots_out: CuDevicePtr,
) -> Result<usize, BackendError> {
    // 1. Bucket all (tok_m, slot_k) pairs belonging to this rank by local expert ID (deterministic order).
    let mut by_local_e: Vec<Vec<(u32, u32, f32)>> = vec![Vec::new(); store.local_experts_per_layer];
    let mut total_local_pairs = 0usize;
    for tok_m in 0..m {
        for slot_k in 0..topk {
            let e = topk_idx[tok_m * topk + slot_k] as usize;
            if let Some(le) = store.map_global_to_local(layer, e) {
                by_local_e[le].push((tok_m as u32, slot_k as u32, topk_w[tok_m * topk + slot_k]));
                total_local_pairs += 1;
            }
        }
    }
    if total_local_pairs == 0 {
        return Ok(0);
    }

    // 2. Partition active local experts into waves that never exceed `dma_ring_slots` cold experts.
    let mut active_local: Vec<usize> = Vec::new();
    for (le, pairs) in by_local_e.iter().enumerate() {
        if !pairs.is_empty() {
            active_local.push(le);
        }
    }

    let mut pos = 0usize;
    let mut tasks_h: Vec<Dsv41Mxfp4ExpertTask> = Vec::with_capacity(active_local.len());
    let mut tiles_h: Vec<u32> = Vec::with_capacity(active_local.len() * 2);
    let mut p_tok_h: Vec<u32> = Vec::with_capacity(total_local_pairs);
    let mut p_slot_h: Vec<u32> = Vec::with_capacity(total_local_pairs);
    let mut p_w_h: Vec<f32> = Vec::with_capacity(total_local_pairs);

    while pos < active_local.len() {
        tasks_h.clear();
        tiles_h.clear();
        p_tok_h.clear();
        p_slot_h.clear();
        p_w_h.clear();
        let mut dma_used = 0usize;

        while pos < active_local.len() {
            let le = active_local[pos];
            let is_cold = store.is_cold(layer, le);
            if is_cold && store.dma_ring_slots > 0 && dma_used >= store.dma_ring_slots {
                break;
            }
            let d_base = store.resolve_expert_device_ptr(&nv.drv, layer, le, &mut dma_used, stream)?;
            let pairs = &by_local_e[le];
            let task_idx = tasks_h.len() as u32;
            let pair_off = p_tok_h.len() as u32;
            let pair_cnt = pairs.len() as u32;
            for &(tm, sk, rw) in pairs {
                p_tok_h.push(tm);
                p_slot_h.push(sk);
                p_w_h.push(rw);
            }
            tasks_h.push(expert_task_from_base(d_base, pair_off, pair_cnt));
            let n_mtiles = pair_cnt.div_ceil(8);
            for mt in 0..n_mtiles {
                tiles_h.push((task_idx << 16) | mt);
            }
            pos += 1;
        }

        nv.drv.upload_into_stream(d_tasks, &tasks_h, stream)?;
        nv.drv.upload_into_stream(d_tiles, &tiles_h, stream)?;
        nv.drv.upload_into_stream(d_pair_tok, &p_tok_h, stream)?;
        nv.drv.upload_into_stream(d_pair_slot, &p_slot_h, stream)?;
        nv.drv.upload_into_stream(d_pair_w, &p_w_h, stream)?;

        let nt = tiles_h.len() as u32;
        nv.launch_dsv41_mxfp4_moe_gu_swiglu_quant(
            d_aq,
            d_as,
            d_tasks,
            d_tiles,
            d_pair_tok,
            d_pair_w,
            d_mid_q,
            d_mid_s,
            nt,
            dim as u32,
            inter as u32,
            swiglu_limit,
            stream,
        )?;
        nv.launch_dsv41_mxfp4_moe_down_scatter(
            d_mid_q,
            d_mid_s,
            d_tasks,
            d_tiles,
            d_pair_tok,
            d_pair_slot,
            d_slots_out,
            nt,
            inter as u32,
            dim as u32,
            topk as u32,
            stream,
        )?;
        if pos < active_local.len() {
            // Drain wave before reusing cold DMA ring slots in next wave.
            nv.drv.sync_stream(stream)?;
        }
    }

    Ok(total_local_pairs)
}

/// Persistent worker-thread coordinator for multi-GPU PCIe-only `EP = 2, 4, 8` (and emulated ranks).
/// Rank 0 runs on the caller thread; Ranks `1..world` run on dedicated OS threads, each owning its
/// own CUDA context on `topology.gpu_ordinals[rank]` with ZERO NVLink peer access.
pub struct PcieEpWorkerPool {
    pub topology: PcieEpTopology,
    shared: Arc<PcieEpSharedState>,
    handles: Vec<JoinHandle<()>>,
}

struct PcieEpSharedState {
    epoch: AtomicU64,
    shutdown: AtomicBool,
    rebalance_mode: AtomicBool,
    active_buf: Mutex<usize>,
    done_count: Mutex<usize>,
    cv_start: Condvar,
    cv_done: Condvar,
    /// Double-buffered portable pinned PCIe Host DDR5 slots `[0, 1]` for TBO overlap.
    slots: [Mutex<PcieEpDispatchSlot>; 2],
    last_err: Mutex<Option<String>>,
    rebalance_swaps: AtomicU64,
}

impl PcieEpWorkerPool {
    /// Spawn worker threads for ranks `1..topology.world_size()`, each running `init_rank(rank)`
    /// to initialize its CUDA backend + local MXFP4 expert store.
    pub fn spawn<F>(
        rank0_drv: &CudaDriver,
        topology: PcieEpTopology,
        max_m: usize,
        dim: usize,
        inter: usize,
        max_topk: usize,
        init_rank: F,
    ) -> Result<Self, BackendError>
    where
        F: Fn(usize, i32) -> Result<(CocoonNvBackend, LocalMxfp4ExpertStore), BackendError>
            + Send
            + Sync
            + 'static,
    {
        let world = topology.world_size();
        let n_peers = world.saturating_sub(1);
        let slot0 = PcieEpDispatchSlot::alloc_portable(rank0_drv, n_peers, max_m, dim, max_topk)?;
        let slot1 = PcieEpDispatchSlot::alloc_portable(rank0_drv, n_peers, max_m, dim, max_topk)?;
        let shared = Arc::new(PcieEpSharedState {
            epoch: AtomicU64::new(0),
            shutdown: AtomicBool::new(false),
            rebalance_mode: AtomicBool::new(false),
            active_buf: Mutex::new(0),
            done_count: Mutex::new(0),
            cv_start: Condvar::new(),
            cv_done: Condvar::new(),
            slots: [Mutex::new(slot0), Mutex::new(slot1)],
            last_err: Mutex::new(None),
            rebalance_swaps: AtomicU64::new(0),
        });

        let init_arc = Arc::new(init_rank);
        let ready_pair = Arc::new((Mutex::new(0usize), Condvar::new()));
        let mut handles = Vec::with_capacity(world.saturating_sub(1));

        for rank in 1..world {
            let ord = topology.gpu_ordinals[rank];
            let sh = Arc::clone(&shared);
            let init_fn = Arc::clone(&init_arc);
            let rp = Arc::clone(&ready_pair);
            let h = std::thread::Builder::new()
                .name(format!("cocoon-pcie-ep-r{rank}"))
                .spawn(move || {
                    let res = init_fn(rank, ord);
                    let (nv, mut store) = match res {
                        Ok(v) => v,
                        Err(e) => {
                            *sh.last_err.lock().unwrap() = Some(format!("rank {rank} init failed: {e}"));
                            let mut g = rp.0.lock().unwrap();
                            *g += 1;
                            rp.1.notify_all();
                            return;
                        }
                    };
                    let stream = match nv.drv.create_stream() {
                        Ok(s) => s,
                        Err(e) => {
                            *sh.last_err.lock().unwrap() = Some(format!("rank {rank} stream failed: {e}"));
                            let mut g = rp.0.lock().unwrap();
                            *g += 1;
                            rp.1.notify_all();
                            return;
                        }
                    };
                    // Allocate per-rank scratch workspace for max_m tokens
                    let max_pairs = max_m * max_topk;
                    let alloc_res = (|| -> Result<_, BackendError> {
                        let d_aq = nv.drv.alloc(max_m * dim)?;
                        let d_as = nv.drv.alloc(max_m * (dim / 32))?;
                        let d_tasks = nv.drv.alloc(384 * std::mem::size_of::<Dsv41Mxfp4ExpertTask>())?;
                        let d_tiles = nv.drv.alloc((max_pairs + 384) * 4)?;
                        let d_pair_tok = nv.drv.alloc(max_pairs * 4)?;
                        let d_pair_slot = nv.drv.alloc(max_pairs * 4)?;
                        let d_pair_w = nv.drv.alloc(max_pairs * 4)?;
                        let d_mid_q = nv.drv.alloc(max_pairs * inter)?;
                        let d_mid_s = nv.drv.alloc(max_pairs * (inter / 32))?;
                        let d_slots = nv.drv.alloc(max_pairs * dim * 4)?;
                        let d_compact = nv.drv.alloc(max_pairs * dim * 4)?;
                        let d_owned_idx = nv.drv.alloc(max_pairs * 4)?;
                        Ok((d_aq, d_as, d_tasks, d_tiles, d_pair_tok, d_pair_slot, d_pair_w, d_mid_q, d_mid_s, d_slots, d_compact, d_owned_idx))
                    })();
                    let (d_aq, d_as, d_tasks, d_tiles, d_pair_tok, d_pair_slot, d_pair_w, d_mid_q, d_mid_s, d_slots, d_compact, d_owned_idx) =
                        match alloc_res {
                            Ok(v) => v,
                            Err(e) => {
                                *sh.last_err.lock().unwrap() = Some(format!("rank {rank} alloc failed: {e}"));
                                let mut g = rp.0.lock().unwrap();
                                *g += 1;
                                rp.1.notify_all();
                                return;
                            }
                        };
                    let peer_idx = rank - 1;
                    let mut owned_slots_tmp: Vec<u32> = Vec::with_capacity(max_pairs);

                    // Signal ready
                    {
                        let mut g = rp.0.lock().unwrap();
                        *g += 1;
                        rp.1.notify_all();
                    }

                    let mut seen_epoch = 0u64;
                    loop {
                        let buf_idx = {
                            let mut guard = sh.active_buf.lock().unwrap();
                            while sh.epoch.load(Ordering::Acquire) == seen_epoch
                                && !sh.shutdown.load(Ordering::Acquire)
                            {
                                guard = sh.cv_start.wait(guard).unwrap();
                            }
                            if sh.shutdown.load(Ordering::Acquire) {
                                break;
                            }
                            seen_epoch = sh.epoch.load(Ordering::Acquire);
                            *guard
                        };

                        if sh.rebalance_mode.load(Ordering::Acquire) {
                            match store.rebalance_hot_experts(&nv.drv) {
                                Ok(sw) => {
                                    sh.rebalance_swaps.fetch_add(sw as u64, Ordering::Relaxed);
                                }
                                Err(e) => {
                                    *sh.last_err.lock().unwrap() = Some(format!("rank {rank} rebalance failed: {e}"));
                                }
                            }
                            let mut dc = sh.done_count.lock().unwrap();
                            *dc += 1;
                            sh.cv_done.notify_one();
                            continue;
                        }

                        let step_res: Result<(), BackendError> = (|| {
                            let (layer, m, topk, limit, idx_copy, w_copy, out_pin_ptr) = {
                                let sl = sh.slots[buf_idx].lock().unwrap();
                                let aq_bytes = sl.m * dim;
                                let as_bytes = sl.m * (dim / 32);
                                // Direct PCIe Gen5 DMA from Rank 0's portable pinned activation buffer!
                                unsafe {
                                    nv.drv.upload_async_raw(d_aq, sl.act_q_pin.as_ptr(), aq_bytes, stream)?;
                                    nv.drv.upload_async_raw(d_as, sl.act_s_pin.as_ptr(), as_bytes, stream)?;
                                }
                                let p_ptr = sl.peer_out_pins[peer_idx].as_ptr() as *mut std::ffi::c_void;
                                (
                                    sl.layer,
                                    sl.m,
                                    sl.topk,
                                    sl.swiglu_limit,
                                    sl.topk_idx[..sl.m * sl.topk].to_vec(),
                                    sl.topk_w[..sl.m * sl.topk].to_vec(),
                                    p_ptr,
                                )
                            };

                            let n_pairs = run_local_ep_moe_rank(
                                &nv,
                                &mut store,
                                stream,
                                layer,
                                m,
                                dim,
                                inter,
                                topk,
                                limit,
                                &idx_copy,
                                &w_copy,
                                d_aq,
                                d_as,
                                d_tasks,
                                d_tiles,
                                d_pair_tok,
                                d_pair_slot,
                                d_pair_w,
                                d_mid_q,
                                d_mid_s,
                                d_slots,
                            )?;
                            owned_slots_tmp.clear();
                            if n_pairs > 0 {
                                for tok_m in 0..m {
                                    for slot_k in 0..topk {
                                        let e = idx_copy[tok_m * topk + slot_k] as usize;
                                        if store.map_global_to_local(layer, e).is_some() {
                                            owned_slots_tmp.push((tok_m * topk + slot_k) as u32);
                                        }
                                    }
                                }
                                let np = owned_slots_tmp.len();
                                // Compact ONLY this peer's disjoint rows on GPU -> 1 single pinned PCIe Gen5 DtoH DMA!
                                nv.drv.upload_into_stream(d_owned_idx, &owned_slots_tmp, stream)?;
                                nv.launch_dsv41_gather_rows(
                                    d_slots,
                                    d_compact,
                                    d_owned_idx,
                                    dim as u32,
                                    np as u32,
                                    stream,
                                )?;
                                unsafe {
                                    nv.drv.download_async_raw(out_pin_ptr, d_compact, np * dim * 4, stream)?;
                                }
                                nv.drv.sync_stream(stream)?;
                            }
                            {
                                let mut sl = sh.slots[buf_idx].lock().unwrap();
                                sl.peer_dst_slots[peer_idx].clear();
                                sl.peer_dst_slots[peer_idx].extend_from_slice(&owned_slots_tmp);
                            }
                            Ok(())
                        })();

                        if let Err(e) = step_res {
                            *sh.last_err.lock().unwrap() = Some(format!("rank {rank} step failed: {e}"));
                        }
                        let mut dc = sh.done_count.lock().unwrap();
                        *dc += 1;
                        sh.cv_done.notify_one();
                    }

                    for p in [d_aq, d_as, d_tasks, d_tiles, d_pair_tok, d_pair_slot, d_pair_w, d_mid_q, d_mid_s, d_slots, d_compact, d_owned_idx] {
                        nv.drv.free(p);
                    }
                    store.free_all(&nv.drv);
                    nv.drv.destroy_stream(stream);
                })
                .map_err(|e| BackendError::Unavailable(format!("spawn ep worker: {e}")))?;
            handles.push(h);
        }

        // Wait for all worker ranks to finish initialization
        {
            let mut g = ready_pair.0.lock().unwrap();
            while *g < world.saturating_sub(1) {
                g = ready_pair.1.wait(g).unwrap();
            }
        }
        if let Some(err) = shared.last_err.lock().unwrap().take() {
            shared.shutdown.store(true, Ordering::Release);
            shared.cv_start.notify_all();
            for h in handles {
                let _ = h.join();
            }
            return Err(BackendError::Unavailable(err));
        }

        Ok(Self {
            topology,
            shared,
            handles,
        })
    }

    /// Dispatch a layer's FP8 activations + routing decisions to peer ranks `1..world` asynchronously
    /// in buffer `buf_idx` (allows Rank 0 to overlap its own local MoE + Shared Expert compute!).
    #[allow(clippy::too_many_arguments)]
    pub fn dispatch_peers_async(
        &self,
        buf_idx: usize,
        layer: usize,
        m: usize,
        dim: usize,
        topk: usize,
        swiglu_limit: f32,
        act_q: &[u8],
        act_s: &[u8],
        topk_idx: &[u32],
        topk_w: &[f32],
    ) {
        if self.topology.world_size() <= 1 {
            return;
        }
        {
            let mut sl = self.shared.slots[buf_idx].lock().unwrap();
            sl.layer = layer;
            sl.m = m;
            sl.topk = topk;
            sl.swiglu_limit = swiglu_limit;
            sl.act_q_pin.as_mut_slice()[..m * dim].copy_from_slice(&act_q[..m * dim]);
            sl.act_s_pin.as_mut_slice()[..m * (dim / 32)].copy_from_slice(&act_s[..m * (dim / 32)]);
            sl.topk_idx[..m * topk].copy_from_slice(&topk_idx[..m * topk]);
            sl.topk_w[..m * topk].copy_from_slice(&topk_w[..m * topk]);
        }
        self.shared.rebalance_mode.store(false, Ordering::Release);
        *self.shared.done_count.lock().unwrap() = 0;
        *self.shared.active_buf.lock().unwrap() = buf_idx;
        self.shared.epoch.fetch_add(1, Ordering::Release);
        self.shared.cv_start.notify_all();
    }

    /// Trigger parallel LFU hot-expert VRAM/DDR5 rebalancing across all peer ranks `1..world`.
    pub fn rebalance_peers(&self) -> Result<usize, BackendError> {
        let peers = self.topology.world_size().saturating_sub(1);
        if peers == 0 {
            return Ok(0);
        }
        self.shared.rebalance_swaps.store(0, Ordering::Release);
        self.shared.rebalance_mode.store(true, Ordering::Release);
        *self.shared.done_count.lock().unwrap() = 0;
        self.shared.epoch.fetch_add(1, Ordering::Release);
        self.shared.cv_start.notify_all();
        {
            let mut dc = self.shared.done_count.lock().unwrap();
            while *dc < peers {
                dc = self.shared.cv_done.wait(dc).unwrap();
            }
        }
        self.shared.rebalance_mode.store(false, Ordering::Release);
        if let Some(err) = self.shared.last_err.lock().unwrap().take() {
            return Err(BackendError::Unavailable(err));
        }
        Ok(self.shared.rebalance_swaps.load(Ordering::Acquire) as usize)
    }

    /// Wait for peer ranks `1..world` and scatter ONLY their compact disjoint `(tok_m, slot_k)`
    /// rows into Rank 0's `d_slots_out` using **1 pinned PCIe Gen5 HtoD + 1 GPU scatter per peer**
    /// (ZERO CPU memcpy of expert outputs, 0-ULP EP-invariant!).
    #[allow(clippy::too_many_arguments)]
    pub fn wait_and_upload_peers_to_gpu(
        &self,
        buf_idx: usize,
        dim: usize,
        nv: &CocoonNvBackend,
        d_peer_compact: CuDevicePtr,
        d_peer_idx: CuDevicePtr,
        d_slots_out: CuDevicePtr,
        stream: CuStream,
    ) -> Result<(), BackendError> {
        let peers = self.topology.world_size().saturating_sub(1);
        if peers == 0 {
            return Ok(());
        }
        {
            let mut dc = self.shared.done_count.lock().unwrap();
            while *dc < peers {
                dc = self.shared.cv_done.wait(dc).unwrap();
            }
        }
        if let Some(err) = self.shared.last_err.lock().unwrap().take() {
            return Err(BackendError::Unavailable(err));
        }
        let sl = self.shared.slots[buf_idx].lock().unwrap();
        for pi in 0..peers {
            let np = sl.peer_dst_slots[pi].len();
            if np == 0 {
                continue;
            }
            unsafe {
                nv.drv.upload_async_raw(
                    d_peer_compact,
                    sl.peer_out_pins[pi].as_ptr(),
                    np * dim * 4,
                    stream,
                )?;
            }
            nv.drv.upload_into_stream(d_peer_idx, &sl.peer_dst_slots[pi], stream)?;
            nv.launch_dsv41_scatter_rows(
                d_peer_compact,
                d_slots_out,
                d_peer_idx,
                dim as u32,
                np as u32,
                stream,
            )?;
        }
        Ok(())
    }
}

impl Drop for PcieEpWorkerPool {
    fn drop(&mut self) {
        self.shared.shutdown.store(true, Ordering::Release);
        self.shared.cv_start.notify_all();
        for h in self.handles.drain(..) {
            let _ = h.join();
        }
    }
}

/// Canonical deterministic 6-slot reduction (`((s0+s1)+(s2+s3))+(s4+s5) + shared`) in pure Rust,
/// bit-identical to GPU `dsv41_moe_reduce_slots_add_shared_f32` across `EP = 1, 2, 4, 8`.
pub fn canonical_reduce6_add_shared(slots: &[[f32; 6]], shared: &[f32], out: &mut [f32]) {
    for i in 0..out.len() {
        let s = &slots[i];
        let p01 = s[0] + s[1];
        let p23 = s[2] + s[3];
        let p45 = s[4] + s[5];
        out[i] = ((p01 + p23) + p45) + shared[i];
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn expert_offsets_256b_aligned() {
        assert_eq!(EXPERT_OFF_W1_Q % 256, 0);
        assert_eq!(EXPERT_OFF_W1_S % 256, 0);
        assert_eq!(EXPERT_OFF_W3_Q % 256, 0);
        assert_eq!(EXPERT_OFF_W3_S % 256, 0);
        assert_eq!(EXPERT_OFF_W2_Q % 256, 0);
        assert_eq!(EXPERT_OFF_W2_S % 256, 0);
        assert_eq!(EXPERT_PACKED_END, DSV41_MXFP4_EXPERT_BYTES);
    }

    #[test]
    fn residency_plans_across_target_hardware() {
        let gi = 1024usize * 1024 * 1024;
        // 8x RTX PRO 6000 (96 GB, EP8 -> 48 experts/layer/GPU, reserve 20 GiB dense+KV): 100% VRAM!
        let p_pro6000_8 = ExpertResidencyPlan::compute(96 * gi, 20 * gi, 40, 48);
        assert!(p_pro6000_8.is_all_vram());
        assert_eq!(p_pro6000_8.vram_experts_per_layer, 48);
        assert_eq!(p_pro6000_8.dma_ring_slots, 0);

        // 4x RTX PRO 6000 (96 GB, EP4 -> 96 experts/layer/GPU, reserve 20 GiB): 100% VRAM!
        let p_pro6000_4 = ExpertResidencyPlan::compute(96 * gi, 20 * gi, 40, 96);
        assert!(p_pro6000_4.is_all_vram());
        assert_eq!(p_pro6000_4.vram_experts_per_layer, 96);

        // 2x H200 PCIe-only (141 GiB, EP2 -> 192 experts/layer/GPU, reserve 20 GiB): ~172/192 (~90%) VRAM!
        let p_h200_2 = ExpertResidencyPlan::compute(141 * gi, 20 * gi, 40, 192);
        assert!(p_h200_2.vram_experts_per_layer >= 170);
        assert!(p_h200_2.host_experts_per_layer <= 22);
        assert_eq!(p_h200_2.dma_ring_slots, 24);

        // 1x H200 (141 GiB, EP1 -> 384 experts/layer, reserve 24 GiB): ~166/384 (~43%) VRAM!
        let p_h200_1 = ExpertResidencyPlan::compute(141 * gi, 24 * gi, 40, 384);
        assert!(p_h200_1.vram_experts_per_layer >= 160);
        assert_eq!(p_h200_1.vram_experts_per_layer + p_h200_1.host_experts_per_layer, 384);
    }

    #[test]
    fn pcie_ep_topology_and_0ulp_disjoint_slot_invariance() {
        let ep1 = PcieEpTopology::new(vec![2]).unwrap();
        let ep2 = PcieEpTopology::new(vec![2, 6]).unwrap();
        let ep4 = PcieEpTopology::new(vec![0, 2, 6, 7]).unwrap();
        let ep8 = PcieEpTopology::new(vec![0, 1, 2, 3, 4, 5, 6, 7]).unwrap();
        let emu4 = PcieEpTopology::new(vec![2, 2, 2, 2]).unwrap();
        assert!(!ep2.topology_emulated);
        assert!(emu4.topology_emulated);
        assert!(ep2.interconnect_label.contains("NVLink disabled"));

        // Verify 0-ULP identical canonical reduction regardless of EP world size (1, 2, 4, 8)
        let expert_ids = [3usize, 199, 381, 47, 102, 260];
        let dim = 16usize;
        let shared: Vec<f32> = (0..dim).map(|d| (d as f32) * 0.03 - 0.1).collect();
        let eval_expert = |e: usize, d: usize| -> f32 { ((e * 13 + d * 7) as f32).sin() * 0.25 };

        let run_for = |topo: &PcieEpTopology, layer: usize| -> Vec<f32> {
            let mut slots = vec![[0.0f32; 6]; dim];
            for rank in 0..topo.world_size() {
                for (slot_k, &e) in expert_ids.iter().enumerate() {
                    if let Some(le) = topo.map_global_to_local(rank, layer, e, 384) {
                        assert_eq!(topo.global_expert_id(rank, layer, le, 384), e);
                        for d in 0..dim {
                            slots[d][slot_k] = eval_expert(e, d);
                        }
                    }
                }
            }
            let mut out = vec![0.0f32; dim];
            canonical_reduce6_add_shared(&slots, &shared, &mut out);
            out
        };

        let ref1 = run_for(&ep1, 0);
        for layer in [0usize, 1, 7, 15, 39] {
            for topo in [&ep2, &ep4, &ep8, &emu4] {
                let got = run_for(topo, layer);
                for d in 0..dim {
                    assert_eq!(got[d].to_bits(), ref1[d].to_bits(), "EP bit mismatch at layer {layer} dim {d}");
                }
                // Also verify Wave-5 gate_bias snake-EP gives exact 0-ULP match with EP=1!
                let mut snk = topo.clone();
                let synth_biases: Vec<Vec<f32>> = (0..40)
                    .map(|l| (0..384).map(|e| ((e * 17 + l * 31) % 384) as f32 * 0.01 - 1.5).collect())
                    .collect();
                snk.apply_gate_bias_snake(&synth_biases);
                let got_snk = run_for(&snk, layer);
                for d in 0..dim {
                    assert_eq!(got_snk[d].to_bits(), ref1[d].to_bits(), "snake-EP bit mismatch at layer {layer} dim {d}");
                }
                // Also verify contiguous block-EP gives exact 0-ULP match with layer-rotated cyclic-EP
                let mut blk = topo.clone();
                blk.cyclic_ep = false;
                let got_blk = run_for(&blk, layer);
                for d in 0..dim {
                    assert_eq!(got_blk[d].to_bits(), ref1[d].to_bits(), "block-EP bit mismatch at layer {layer} dim {d}");
                }
            }
        }
    }
}
