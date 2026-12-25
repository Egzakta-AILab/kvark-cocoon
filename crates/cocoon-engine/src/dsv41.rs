//! **Milestone 3B — Production 3-Tier NVMe + RAM LFU + VRAM Runtime for `DeepSeek-V4.1-Flash-1017` (`748B`)**
//!
//! Runs the real `748B` (`552B` EXL3 2.9 bpw backbone + `196B` FP8 Engram) DeepSeek-V4.1-Flash-1017
//! checkpoint directly from its 39 backbone + 2 Engram `.safetensors` shards on constrained single-GPU
//! hardware (8 GB RTX 5070 Laptop, 24 GB RTX 4090, 80 GB H100, 128 GB DGX Spark):
//!
//! - **Tier-0 VRAM (~5.12 GiB dense + shared + head + hot routed LFU-LRU + 8-slot async DMA ring):**
//!   Permanently pins ALL 40 layers' dense attention (`wq_a`, `wq_b`, `wkv`, `wo_a.slice.0..7`, `wo_b`,
//!   `compressor`, `indexer`, `mHC`, `gate`, `engram_wkv`, norms, sinks), ALL 40 shared experts,
//!   and the 6-bpw `head`, leaving remaining VRAM for hot routed experts (`~120` on 8 GB / `~1,200+` on 24 GB).
//! - **Tier-1 Host RAM LFU Expert Cache (`25 GB/s` PCIe HtoD):**
//!   Per-layer partitioned scan-resistant LFU cache holding `~1,200–4,000` warm EXL3 routed experts in RAM!
//! - **Tier-2 Direct Multi-Shard NVMe Streaming (`DirectShardStore::read_meta_into`):**
//!   Zero-RAM-bloat concurrent positional reads (`seek_read` / `read_at`) directly off NVMe for cold routed
//!   experts, `embed.weight` (`10 KB/tok`), and `190 GB` Engram FP8 `E4M3`+`UE8M0` tables (`6.3 KB/tok`)!
//! - **Execution Modes:**
//!   - `L0-EXACT`: 100% exact `top-6` `sqrtsoftplus` routing + `mHC` (20-iter Sinkhorn) + `Engram` + `MQA 64/1` + `CSA2`!
//!   - `L1-CARTRIDGE`: 3-Tier Locality-Aware Soft Router Tie-Breaking (VRAM > RAM > NVMe) + Dynamic Chen-Yao $k$!

use crate::olmoe::{CartridgePolicy, DecodeMode, GenParams, GenStats};
use cocoon_core::{BackendError, CocoonBackend};
use cocoon_format::bf16_to_f32;
use cocoon_format::exl3::{
    decode_engram_fp8_row, DeepSeekV41Config, DirectShardStore, EngramHasher, ShardTensorMeta,
    DSV41_ENGRAM_MULT_L1, DSV41_ENGRAM_MULT_L14,
};
use cocoon_nv::driver::{
    AlignedHostSlab, CuDevicePtr, CuEvent, CuGraphExec, CuStream, CudaDriver, PinnedHostBuf,
};
use cocoon_nv::{CocoonNvBackend, GroupedExpertDesc};
use std::collections::{HashMap, VecDeque};
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{mpsc, Arc, Condvar, Mutex};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

fn align64(v: usize) -> usize {
    (v + 63) & !63
}

fn align256(v: usize) -> usize {
    (v + 255) & !255
}

fn align4k(v: usize) -> usize {
    (v + 4095) & !4095
}

/// v8.8 128 MiB Huge-Slab Quake Bump Arena: packs ALL dense GPU tensors (`suh`, `svh`,
/// `norm`, `sink`, `mHC`, `gate`, `wq_a`, `wkv`, `wq_b`, `wo_a`, `wo_b`, `shared`, KV rings,
/// scratch) into ~35 contiguous `128 MiB` slabs (256-byte aligned, <1% slack; only 496 MiB `head`
/// gets its own exact slab), slashing WDDM 2MB-page segment overhead 8.3x (`291 -> ~35` slabs)!
struct VramBumpArena {
    slabs: Vec<(CuDevicePtr, usize, usize)>, // (base, used, cap)
    chunk_bytes: usize,
    logical_bytes: usize,
}

impl VramBumpArena {
    fn new(chunk_bytes: usize) -> Self {
        Self {
            slabs: Vec::new(),
            chunk_bytes: chunk_bytes.max(1024 * 1024),
            logical_bytes: 0,
        }
    }

    fn alloc(&mut self, drv: &CudaDriver, bytes: usize) -> Result<CuDevicePtr, BackendError> {
        let need = align256(bytes.max(16));
        if let Some(ptr) = self.try_alloc_existing(need) {
            return Ok(ptr);
        }
        let cap = if need > self.chunk_bytes {
            align4k(need)
        } else {
            self.chunk_bytes
        };
        let base = drv.alloc(cap)?;
        self.slabs.push((base, need, cap));
        self.logical_bytes += need;
        Ok(base)
    }

    /// v9.1 Zero-Slack Tail Reclaimer: sub-allocates from ALREADY-allocated arena slabs without
    /// ever issuing a new WDDM `cuMemAlloc` (recovers 100% of 128 MiB slab tail slack for expert slots!).
    fn try_alloc_existing(&mut self, bytes: usize) -> Option<CuDevicePtr> {
        let need = align256(bytes.max(16));
        for (base, used, cap) in &mut self.slabs {
            if *used + need <= *cap {
                let ptr = *base + *used as u64;
                *used += need;
                self.logical_bytes += need;
                return Some(ptr);
            }
        }
        None
    }

    fn upload<T>(&mut self, drv: &CudaDriver, data: &[T]) -> Result<CuDevicePtr, BackendError> {
        let bytes = std::mem::size_of_val(data);
        let dptr = self.alloc(drv, bytes)?;
        if bytes > 0 {
            drv.upload_into(dptr, data)?;
        }
        Ok(dptr)
    }

    fn reserved_bytes(&self) -> usize {
        self.slabs.iter().map(|&(_, _, c)| c).sum()
    }

    fn free_all(&mut self, drv: &CudaDriver) {
        for (base, _, _) in self.slabs.drain(..) {
            drv.free(base);
        }
        self.logical_bytes = 0;
    }
}

/// v8.6 Boot-cached runtime knobs — eliminates 4,640+ Windows `GetEnvironmentVariableW` OS syscalls/run!
#[derive(Clone, Copy)]
struct EnvCfg {
    batch_eps: f32,
    nvme_pen: f32,
    mid_min_k: Option<usize>,
    mid_mass_keep: Option<f32>,
    pf_max_override: Option<usize>,
    pf_lookahead: usize,
    pred_dma_max: usize,
    pred_dma_solo: usize,
    early_pred_dma: bool,
    standby_slots: usize,
    os_cache_slots: usize,
    q4_dense_level: Option<usize>,
    ds_topk_env: Option<usize>,
    ds_eps_env: Option<f32>,
    ds_conf_thresh: f32,
    ds_vram_only: bool,
    ds_no_nvme: bool,
    use_graphs: bool,
    kv_prefix: bool,
    grouped_moe: bool,
    gpu_indexer: bool,
}

impl EnvCfg {
    fn from_env() -> Self {
        let f32_env = |k: &str| {
            std::env::var(k)
                .ok()
                .and_then(|s| s.parse::<f32>().ok())
        };
        let usize_env = |k: &str| {
            std::env::var(k)
                .ok()
                .and_then(|s| s.parse::<usize>().ok())
        };
        let bool_env = |k: &str, default: bool| match std::env::var(k).ok().as_deref() {
            Some("1") | Some("true") | Some("TRUE") => true,
            Some("0") | Some("false") | Some("FALSE") => false,
            _ => default,
        };
        Self {
            batch_eps: f32_env("COCOON_BATCH_EPS").unwrap_or(0.0).clamp(0.0, 0.85),
            nvme_pen: f32_env("COCOON_NVME_PENALTY").unwrap_or(0.0).clamp(0.0, 0.85),
            mid_min_k: usize_env("COCOON_MID_MIN_K"),
            mid_mass_keep: f32_env("COCOON_MID_MASS_KEEP"),
            pf_max_override: usize_env("COCOON_PREFETCH_K").or_else(|| usize_env("COCOON_PREFETCH_MAX")),
            pf_lookahead: usize_env("COCOON_PREFETCH_LOOKAHEAD").unwrap_or(2).clamp(1, 2),
            pred_dma_max: usize_env("COCOON_PRED_DMA_MAX").unwrap_or(2).min(4),
            pred_dma_solo: usize_env("COCOON_PRED_DMA_SOLO").unwrap_or(1).min(4),
            early_pred_dma: bool_env("COCOON_EARLY_PRED_DMA", false),
            standby_slots: usize_env("COCOON_STANDBY_SLOTS").unwrap_or(0),
            os_cache_slots: usize_env("COCOON_OS_CACHE_SLOTS")
                .unwrap_or_else(|| if cfg!(windows) { 800 } else { 0 }),
            q4_dense_level: usize_env("COCOON_Q4_DENSE"),
            ds_topk_env: usize_env("COCOON_DSPARK_TOPK"),
            ds_eps_env: f32_env("COCOON_DSPARK_EPS"),
            ds_conf_thresh: f32_env("COCOON_DSPARK_CONF").unwrap_or(0.55),
            ds_vram_only: bool_env("COCOON_DSPARK_VRAM_ONLY", false),
            ds_no_nvme: bool_env("COCOON_DSPARK_NO_NVME", false),
            use_graphs: bool_env("COCOON_CUDA_GRAPHS", true),
            kv_prefix: bool_env("COCOON_KV_PREFIX", true),
            grouped_moe: bool_env("COCOON_GROUPED_MOE", true),
            gpu_indexer: bool_env("COCOON_GPU_INDEXER", true),
        }
    }
}

/// v8.6 Per-Row Symmetric INT8 Quantizer + Arena Upload (`gate_w`, `markov_head`, AND `mHC hc_fn`!).
fn upload_q8_rowwise(
    nv: &CocoonNvBackend,
    arena: &mut VramBumpArena,
    store: &DirectShardStore,
    name: &str,
    rows: usize,
    cols: usize,
) -> Result<(CuDevicePtr, CuDevicePtr), BackendError> {
    let (_, w_f32) = store
        .read_as_f32(name)
        .map_err(|e| BackendError::Shape(format!("{name}: {e}")))?;
    if w_f32.len() < rows * cols {
        return Err(BackendError::Shape(format!(
            "{name}: expected {} elems, got {}",
            rows * cols,
            w_f32.len()
        )));
    }
    let mut qi8 = vec![0i8; rows * cols];
    let mut scales = vec![0.0f32; rows];
    for r in 0..rows {
        let row = &w_f32[r * cols..(r + 1) * cols];
        let mut amax = 0.0f32;
        for &v in row {
            let a = v.abs();
            if a > amax {
                amax = a;
            }
        }
        let sc = if amax > 0.0 { amax / 127.0 } else { 0.0 };
        let inv = if sc > 0.0 { 1.0 / sc } else { 0.0 };
        scales[r] = sc;
        let out = &mut qi8[r * cols..(r + 1) * cols];
        for c in 0..cols {
            out[c] = (row[c] * inv).round().clamp(-127.0, 127.0) as i8;
        }
    }
    let d_w = arena.upload(&nv.drv, &qi8)?;
    let d_s = arena.upload(&nv.drv, &scales)?;
    Ok((d_w, d_s))
}

/// GPU-resident EXL3 `mul1` linear weight (`W = diag(suh) * H_128 * W_hat * H_128 * diag(svh)`).
/// When `d_q4_scales != 0`, `d_trellis` holds boot-time compressed `Q4_TC` (`4.25 bpw`) in the EXACT
/// same Hadamard-rotated Gaussian basis (`d_suh`/`d_svh` untouched, `+51` permanent GDDR7 slots!).
struct Exl3LinearGpu {
    d_trellis: CuDevicePtr,
    d_q4_scales: CuDevicePtr,
    d_suh: CuDevicePtr,
    d_svh: CuDevicePtr,
    in_dim: u32,
    out_dim: u32,
    packed_u16: u32,
}

impl Exl3LinearGpu {
    fn load(
        nv: &CocoonNvBackend,
        arena: &mut VramBumpArena,
        store: &DirectShardStore,
        prefix: &str,
    ) -> Result<Self, BackendError> {
        let mut scratch = (0u64, 0usize);
        let res = Self::load_maybe_q4(nv, arena, store, prefix, false, &mut scratch, CuStream::null());
        if scratch.0 != 0 {
            nv.drv.free(scratch.0);
        }
        res
    }

    fn load_maybe_q4(
        nv: &CocoonNvBackend,
        arena: &mut VramBumpArena,
        store: &DirectShardStore,
        prefix: &str,
        use_q4: bool,
        scratch: &mut (CuDevicePtr, usize),
        stream: CuStream,
    ) -> Result<Self, BackendError> {
        let (tm, t_raw) = store
            .read_raw(&format!("{prefix}.trellis"))
            .map_err(|e| BackendError::Shape(format!("{prefix}.trellis: {e}")))?;
        if tm.shape.len() != 3 {
            return Err(BackendError::Shape(format!(
                "{prefix}.trellis expected 3D [K/16, N/16, packed], got {:?}",
                tm.shape
            )));
        }
        let in_dim = (tm.shape[0] * 16) as u32;
        let out_dim = (tm.shape[1] * 16) as u32;
        let packed_u16 = tm.shape[2] as u32;

        let (_, suh_f16) = store
            .read_as_f16(&format!("{prefix}.suh"))
            .map_err(|e| BackendError::Shape(format!("{prefix}.suh: {e}")))?;
        let (_, svh_f16) = store
            .read_as_f16(&format!("{prefix}.svh"))
            .map_err(|e| BackendError::Shape(format!("{prefix}.svh: {e}")))?;

        let can_q4 = use_q4
            && packed_u16 >= 80
            && packed_u16 <= 96
            && packed_u16 % 16 == 0
            && in_dim % 64 == 0
            && out_dim % 16 == 0
            && nv.capabilities().compute_capability.0 >= 8;

        let (d_trellis, d_q4_scales) = if can_q4 {
            let need = t_raw.len();
            if scratch.1 < need {
                if scratch.0 != 0 {
                    nv.drv.free(scratch.0);
                }
                scratch.0 = nv.drv.alloc(need)?;
                scratch.1 = need;
            }
            nv.drv.upload_into(scratch.0, &t_raw)?;
            let kb = (in_dim / 16) as usize;
            let nb = (out_dim / 16) as usize;
            let d_q4 = arena.alloc(&nv.drv, kb * nb * 128)?;
            let d_sc = arena.alloc(&nv.drv, (kb / 4) * nb * 32)?;
            nv.launch_exl3_to_q4_tc_g64(
                scratch.0,
                d_q4,
                d_sc,
                in_dim,
                out_dim,
                packed_u16,
                stream,
            )?;
            nv.drv.sync_stream(stream)?;
            (d_q4, d_sc)
        } else {
            (arena.upload(&nv.drv, &t_raw)?, 0u64)
        };
        let d_suh = arena.upload(&nv.drv, &suh_f16)?;
        let d_svh = arena.upload(&nv.drv, &svh_f16)?;

        Ok(Self {
            d_trellis,
            d_q4_scales,
            d_suh,
            d_svh,
            in_dim,
            out_dim,
            packed_u16,
        })
    }

    /// v13.1 Exact Output-Channel (`N`) Slice Loader for TP=2 (`wq_b`, `shared_w1`, `shared_w3`).
    /// Requires `nb_start` & `nb_end` multiples of 8 (`out_dim` multiples of 128 -> zero Hadamard-128 cross-talk!).
    fn load_slice_n(
        nv: &CocoonNvBackend,
        arena: &mut VramBumpArena,
        store: &DirectShardStore,
        prefix: &str,
        half_idx: usize, // 0 = lower half [0..nb/2], 1 = upper half [nb/2..nb]
    ) -> Result<Self, BackendError> {
        let (tm, t_raw) = store
            .read_raw(&format!("{prefix}.trellis"))
            .map_err(|e| BackendError::Shape(format!("{prefix}.trellis: {e}")))?;
        let kb = tm.shape[0];
        let nb = tm.shape[1];
        let packed_u16 = tm.shape[2];
        let half_nb = nb / 2;
        if nb % 2 != 0 || (half_nb * 16) % 128 != 0 {
            return Err(BackendError::Shape(format!(
                "{prefix}.trellis nb={nb} not cleanly divisible by 128 for TP=2"
            )));
        }
        let nb_start = if half_idx == 0 { 0 } else { half_nb };
        let tile_bytes = packed_u16 * 2;
        let full_row_bytes = nb * tile_bytes;
        let sub_row_bytes = half_nb * tile_bytes;
        let mut sub_t = vec![0u8; kb * sub_row_bytes];
        for k in 0..kb {
            let src_off = k * full_row_bytes + nb_start * tile_bytes;
            let dst_off = k * sub_row_bytes;
            sub_t[dst_off..dst_off + sub_row_bytes]
                .copy_from_slice(&t_raw[src_off..src_off + sub_row_bytes]);
        }
        let (_, suh_f16) = store
            .read_as_f16(&format!("{prefix}.suh"))
            .map_err(|e| BackendError::Shape(format!("{prefix}.suh: {e}")))?;
        let (_, svh_f16) = store
            .read_as_f16(&format!("{prefix}.svh"))
            .map_err(|e| BackendError::Shape(format!("{prefix}.svh: {e}")))?;
        let out_start = nb_start * 16;
        let out_len = half_nb * 16;
        let d_trellis = arena.upload(&nv.drv, &sub_t)?;
        let d_suh = arena.upload(&nv.drv, &suh_f16)?;
        let d_svh = arena.upload(&nv.drv, &svh_f16[out_start..out_start + out_len])?;
        Ok(Self {
            d_trellis,
            d_q4_scales: 0,
            d_suh,
            d_svh,
            in_dim: (kb * 16) as u32,
            out_dim: out_len as u32,
            packed_u16: packed_u16 as u32,
        })
    }

    /// v13.1 Exact Input-Channel (`K`) Slice Loader for TP=2 (`wo_b`, `shared_w2`).
    /// Since `K/16` is the outer dimension of `trellis`, slicing is one contiguous byte range!
    fn load_slice_k(
        nv: &CocoonNvBackend,
        arena: &mut VramBumpArena,
        store: &DirectShardStore,
        prefix: &str,
        half_idx: usize, // 0 = lower half [0..kb/2], 1 = upper half [kb/2..kb]
    ) -> Result<Self, BackendError> {
        let (tm, t_raw) = store
            .read_raw(&format!("{prefix}.trellis"))
            .map_err(|e| BackendError::Shape(format!("{prefix}.trellis: {e}")))?;
        let kb = tm.shape[0];
        let nb = tm.shape[1];
        let packed_u16 = tm.shape[2];
        let half_kb = kb / 2;
        if kb % 2 != 0 || (half_kb * 16) % 128 != 0 {
            return Err(BackendError::Shape(format!(
                "{prefix}.trellis kb={kb} not cleanly divisible by 128 for TP=2"
            )));
        }
        let kb_start = if half_idx == 0 { 0 } else { half_kb };
        let row_bytes = nb * packed_u16 * 2;
        let sub_t = &t_raw[kb_start * row_bytes..(kb_start + half_kb) * row_bytes];
        let (_, suh_f16) = store
            .read_as_f16(&format!("{prefix}.suh"))
            .map_err(|e| BackendError::Shape(format!("{prefix}.suh: {e}")))?;
        let (_, svh_f16) = store
            .read_as_f16(&format!("{prefix}.svh"))
            .map_err(|e| BackendError::Shape(format!("{prefix}.svh: {e}")))?;
        let in_start = kb_start * 16;
        let in_len = half_kb * 16;
        let d_trellis = arena.upload(&nv.drv, sub_t)?;
        let d_suh = arena.upload(&nv.drv, &suh_f16[in_start..in_start + in_len])?;
        let d_svh = arena.upload(&nv.drv, &svh_f16)?;
        Ok(Self {
            d_trellis,
            d_q4_scales: 0,
            d_suh,
            d_svh,
            in_dim: in_len as u32,
            out_dim: (nb * 16) as u32,
            packed_u16: packed_u16 as u32,
        })
    }
}

/// v8.1 Grouped GPU-resident EXL3 slices (`wo_a.slice.0..7`) packed into contiguous arena buffers!
struct GroupedExl3Gpu {
    d_trellis_all: CuDevicePtr,
    d_suh_all: CuDevicePtr,
    d_svh_all: CuDevicePtr,
    d_slice_meta: CuDevicePtr, // [o_groups * 2] u64: (trellis_byte_off, packed_u16 as u64)
    trellis_offs: Vec<u64>,
    packed_u16s: Vec<u32>,
    o_groups: usize,
    in_dim: u32,
    out_dim: u32,
    can_group: bool,
}

impl GroupedExl3Gpu {
    fn load(
        nv: &CocoonNvBackend,
        arena: &mut VramBumpArena,
        store: &DirectShardStore,
        prefix_base: &str,
        o_groups: usize,
    ) -> Result<Self, BackendError> {
        Self::load_range(nv, arena, store, prefix_base, 0, o_groups)
    }

    fn load_range(
        nv: &CocoonNvBackend,
        arena: &mut VramBumpArena,
        store: &DirectShardStore,
        prefix_base: &str,
        g_start: usize,
        g_end: usize,
    ) -> Result<Self, BackendError> {
        let o_groups = g_end - g_start;
        let mut tr_all = Vec::<u8>::new();
        let mut suh_all = Vec::<u16>::new();
        let mut svh_all = Vec::<u16>::new();
        let mut slice_meta = Vec::<u64>::with_capacity(o_groups * 2);
        let mut trellis_offs = Vec::<u64>::with_capacity(o_groups);
        let mut packed_u16s = Vec::<u32>::with_capacity(o_groups);
        let mut in_dim = 0u32;
        let mut out_dim = 0u32;
        let mut can_group = o_groups > 0;

        for (local_g, g) in (g_start..g_end).enumerate() {
            let prefix = format!("{prefix_base}.{g}");
            let (tm, t_raw) = store
                .read_raw(&format!("{prefix}.trellis"))
                .map_err(|e| BackendError::Shape(format!("{prefix}.trellis: {e}")))?;
            if tm.shape.len() != 3 {
                return Err(BackendError::Shape(format!(
                    "{prefix}.trellis expected 3D [K/16, N/16, packed], got {:?}",
                    tm.shape
                )));
            }
            let cur_in = (tm.shape[0] * 16) as u32;
            let cur_out = (tm.shape[1] * 16) as u32;
            let cur_pk = tm.shape[2] as u32;
            if local_g == 0 {
                in_dim = cur_in;
                out_dim = cur_out;
            } else if cur_in != in_dim || cur_out != out_dim {
                can_group = false;
            }
            if !nv.can_use_exl3_tc(cur_pk) {
                can_group = false;
            }
            while (tr_all.len() & 63) != 0 {
                tr_all.push(0);
            }
            let off = tr_all.len() as u64;
            tr_all.extend_from_slice(&t_raw);

            let (_, suh_f16) = store
                .read_as_f16(&format!("{prefix}.suh"))
                .map_err(|e| BackendError::Shape(format!("{prefix}.suh: {e}")))?;
            let (_, svh_f16) = store
                .read_as_f16(&format!("{prefix}.svh"))
                .map_err(|e| BackendError::Shape(format!("{prefix}.svh: {e}")))?;
            suh_all.extend_from_slice(&suh_f16);
            svh_all.extend_from_slice(&svh_f16);

            trellis_offs.push(off);
            packed_u16s.push(cur_pk);
            slice_meta.push(off);
            slice_meta.push(cur_pk as u64);
        }

        let d_trellis_all = arena.upload(&nv.drv, &tr_all)?;
        let d_suh_all = arena.upload(&nv.drv, &suh_all)?;
        let d_svh_all = arena.upload(&nv.drv, &svh_all)?;
        let d_slice_meta = arena.upload(&nv.drv, &slice_meta)?;

        Ok(Self {
            d_trellis_all,
            d_suh_all,
            d_svh_all,
            d_slice_meta,
            trellis_offs,
            packed_u16s,
            o_groups,
            in_dim,
            out_dim,
            can_group,
        })
    }
}

/// GPU-resident mHC hyper-connection parameters (`hc_mult = 4`).
/// v8.6: `d_fn` stored in per-row Q8 INT8 (`-42.3 MB` extra VRAM vs FP16, `-126.8 MB` vs FP32,
/// and 2x faster `hc_mixes` across all 86 mixes/pass via `q8_gemm_batch_wide_f32`!).
struct MhcParamsGpu {
    d_fn: CuDevicePtr,   // Q8 I8 [24, 4*D]
    d_fn_s: CuDevicePtr, // F32 [24] row scales
    d_sb: CuDevicePtr,   // F32 [27] = [scale0, scale1, scale2, base0..base23]
}

impl MhcParamsGpu {
    fn load(
        nv: &CocoonNvBackend,
        arena: &mut VramBumpArena,
        store: &DirectShardStore,
        pfx: &str,
        kind: &str,
        wide: usize,
    ) -> Result<Self, BackendError> {
        let (d_fn, d_fn_s) =
            upload_q8_rowwise(nv, arena, store, &format!("{pfx}.hc_{kind}_fn"), 24, wide)?;
        let (_, sc_v) = store
            .read_as_f32(&format!("{pfx}.hc_{kind}_scale"))
            .map_err(|e| BackendError::Shape(format!("{pfx}.hc_{kind}_scale: {e}")))?;
        let (_, bs_v) = store
            .read_as_f32(&format!("{pfx}.hc_{kind}_base"))
            .map_err(|e| BackendError::Shape(format!("{pfx}.hc_{kind}_base: {e}")))?;
        let mut sb = [0.0f32; 27];
        sb[..3].copy_from_slice(&sc_v[..3]);
        sb[3..27].copy_from_slice(&bs_v[..24]);
        let d_sb = arena.upload(&nv.drv, &sb)?;
        Ok(Self { d_fn, d_fn_s, d_sb })
    }
}

/// One GPU-resident DSpark (`mtp.0` / `mtp.1` / `mtp.2`) speculative draft layer!
struct DsparkBlockGpu {
    hc_attn: MhcParamsGpu,
    hc_ffn: MhcParamsGpu,
    d_attn_norm: CuDevicePtr,
    d_ffn_norm: CuDevicePtr,
    wq_a: Exl3LinearGpu,
    d_q_norm: CuDevicePtr,
    wq_b: Exl3LinearGpu,
    wkv: Exl3LinearGpu,
    d_kv_norm: CuDevicePtr,
    d_sink: CuDevicePtr,
    wo_a: GroupedExl3Gpu,
    wo_b: Exl3LinearGpu,
    d_gate_w: CuDevicePtr, // Q8 I8 [dspark_n_routed_experts, D]
    d_gate_s: CuDevicePtr, // F32 [dspark_n_routed_experts] row scales
    gate_bias: Vec<f32>,
    shared_w1: Exl3LinearGpu,
    shared_w3: Exl3LinearGpu,
    shared_w2: Exl3LinearGpu,
    d_ring_kv: CuDevicePtr, // [ring_size, head_dim] F32 absorbed main_x KV ring
    expert_meta: Vec<RoutedExpertMeta>,
}

/// Native in-checkpoint **DSpark** (`mtp.0` + `mtp.1` + `mtp.2` + rank-256 `markov_head` + `confidence_head`)!
/// Proposes up to 5 draft tokens in 1 single 3-layer pass (~0.35 GiB VRAM); target verifies up to 6 tokens at once!
struct DsparkGpu {
    main_proj: Exl3LinearGpu, // [3 * D -> D]
    d_main_norm: CuDevicePtr, // F32 [D]
    blocks: Vec<DsparkBlockGpu>,
    d_norm: CuDevicePtr,      // mtp.2.norm.weight F32 [D]
    markov_embed_ram: Vec<u8>, // v8.9 BF16 [V, rank] resident in host RAM (63 MiB, 0 VRAM, 0 NVMe syscalls!)
    d_markov_head: CuDevicePtr,   // Q8 I8 [V, rank] (~33 MB, -33 MB vs F16!)
    d_markov_head_s: CuDevicePtr, // F32 [V] row scales
    conf_proj: Vec<f32>,      // F32 [D + rank] on host
    d_taps: CuDevicePtr,      // F32 [8, 3 * D] captured target mean-stream taps
    d_xc: CuDevicePtr,        // F32 [8, D] collapsed pre-norm draft output
    d_markov_e: CuDevicePtr,  // F32 [rank]
    d_markov_bias: CuDevicePtr, // F32 [V]
    d_block_c_idx: CuDevicePtr, // I32 [0, 1, 2, 3, 4, 5, 6, 7]
    noise_embed_host: Vec<f32>, // F32 [D] cached embed[dspark_noise_token_id]
    dma_ring: Vec<DmaRingSlot>, // 4 dedicated MTP-sized (4-bpw) async DMA slots (never swapped with target VRAM LRU!)
    d_vram_slab: CuDevicePtr,   // Single contiguous GPU slab for dma_ring + vram_lru (0 WDDM 2MB rounding waste!)
    vram_slots_per_block: usize,
    vram_lru: Vec<VramLruEntry>, // dedicated Tier-0 VRAM LRU for hot MTP experts on >=16 GiB GPUs (0 on 8 GB!)
    vram_map: HashMap<(usize, usize), usize>,
    vram_bits: Vec<[u64; 2]>, // 1-cycle L1 bitset per DSpark block (up to 128 experts)
    expert_freq: Vec<u32>,
    cartridge_freq: Vec<u32>, // undecayed lifetime histogram for multi-prompt `.cmap` recording!
    tick: u64,
    ram_cache: HashMap<(usize, usize), AlignedHostSlab>, // zero-copy cuMemHostRegister_v2 host-RAM cache for MTP experts
    ram_last_tick: HashMap<(usize, usize), u64>,
    ram_bits: Vec<[u64; 2]>, // 1-cycle L1 bitset per DSpark block
    ram_cache_cap: usize,
    absorbed: usize,
    attn_graphs: Vec<Option<CuGraphExec>>,
    shared_graphs: Vec<Option<CuGraphExec>>,
}

impl DsparkGpu {
    #[inline]
    fn vram_has(&self, b_idx: usize, eid: usize) -> bool {
        if eid < 128 {
            (self.vram_bits[b_idx][eid >> 6] >> (eid & 63)) & 1 != 0
        } else {
            self.vram_map.contains_key(&(b_idx, eid))
        }
    }

    #[inline]
    fn ram_has(&self, b_idx: usize, eid: usize) -> bool {
        if eid < 128 {
            (self.ram_bits[b_idx][eid >> 6] >> (eid & 63)) & 1 != 0
        } else {
            self.ram_cache.contains_key(&(b_idx, eid))
        }
    }

    #[inline]
    fn set_vram_bit(&mut self, b_idx: usize, eid: usize, on: bool) {
        if eid < 128 {
            let m = 1u64 << (eid & 63);
            if on {
                self.vram_bits[b_idx][eid >> 6] |= m;
            } else {
                self.vram_bits[b_idx][eid >> 6] &= !m;
            }
        }
    }

    #[inline]
    fn set_ram_bit(&mut self, b_idx: usize, eid: usize, on: bool) {
        if eid < 128 {
            let m = 1u64 << (eid & 63);
            if on {
                self.ram_bits[b_idx][eid >> 6] |= m;
            } else {
                self.ram_bits[b_idx][eid >> 6] &= !m;
            }
        }
    }

    /// Take an existing registered slab by LFU-LRU eviction when `ram_cache` is full, or allocate a new one.
    fn acquire_ram_slab(
        &mut self,
        nv: &CocoonNvBackend,
        key: (usize, usize),
        sz: usize,
        mtp_e: usize,
        min_evict_tick: u64,
    ) -> Option<AlignedHostSlab> {
        if self.ram_cache.contains_key(&key) {
            return None;
        }
        if self.ram_cache.len() < self.ram_cache_cap {
            let mut slab = AlignedHostSlab::alloc(align4k(sz)).ok()?;
            let _ = slab.try_register(&nv.drv);
            return Some(slab);
        }
        let cand_freq = self.expert_freq[key.0 * mtp_e + key.1];
        let mut victim: Option<(usize, usize)> = None;
        let mut worst = (u32::MAX, u64::MAX);
        for (&k, &lt) in &self.ram_last_tick {
            if lt < min_evict_tick {
                let sc = (self.expert_freq[k.0 * mtp_e + k.1], lt);
                if sc < worst {
                    worst = sc;
                    victim = Some(k);
                }
            }
        }
        let vk = victim?;
        if cand_freq < worst.0 {
            return None;
        }
        self.ram_last_tick.remove(&vk);
        self.set_ram_bit(vk.0, vk.1, false);
        let mut slab = self.ram_cache.remove(&vk)?;
        if slab.len() < align4k(sz) {
            slab.unregister(&nv.drv);
            drop(slab);
            let mut fresh = AlignedHostSlab::alloc(align4k(sz)).ok()?;
            let _ = fresh.try_register(&nv.drv);
            Some(fresh)
        } else {
            Some(slab)
        }
    }

    fn promote_vram(&mut self, key: (usize, usize), s_idx: usize, mtp_e: usize, min_evict_tick: u64) {
        if self.vram_slots_per_block == 0 || self.vram_map.contains_key(&key) {
            return;
        }
        let (b_idx, eid) = key;
        let base = b_idx * self.vram_slots_per_block;
        let end = base + self.vram_slots_per_block;
        if end > self.vram_lru.len() {
            return;
        }
        let cand_freq = self.expert_freq[b_idx * mtp_e + eid];
        let mut victim: Option<usize> = None;
        let mut worst = (u32::MAX, u64::MAX);
        for i in base..end {
            let e = &self.vram_lru[i];
            if e.key.is_none() {
                victim = Some(i);
                worst = (0, 0);
                break;
            }
            if e.last_tick < min_evict_tick {
                let (ob, oe) = e.key.unwrap();
                let sc = (self.expert_freq[ob * mtp_e + oe], e.last_tick);
                if sc < worst {
                    worst = sc;
                    victim = Some(i);
                }
            }
        }
        let Some(vi) = victim else { return };
        if self.vram_lru[vi].key.is_some() && cand_freq < worst.0 {
            return;
        }
        if let Some(old) = self.vram_lru[vi].key.take() {
            self.vram_map.remove(&old);
            self.set_vram_bit(old.0, old.1, false);
        }
        std::mem::swap(&mut self.vram_lru[vi].gpu, &mut self.dma_ring[s_idx].gpu);
        self.tick += 1;
        self.vram_lru[vi].key = Some(key);
        self.vram_lru[vi].last_tick = self.tick;
        self.vram_map.insert(key, vi);
        self.set_vram_bit(b_idx, eid, true);
    }

    fn free(&mut self, nv: &CocoonNvBackend) {
        for g in self.attn_graphs.drain(..).flatten() {
            nv.drv.destroy_graph_exec(g);
        }
        for g in self.shared_graphs.drain(..).flatten() {
            nv.drv.destroy_graph_exec(g);
        }
        for slab in self.ram_cache.values_mut() {
            slab.unregister(&nv.drv);
        }
        self.ram_cache.clear();
        self.ram_last_tick.clear();
        for s in &self.vram_lru {
            nv.drv.destroy_event(s.gpu.compute_done_ev);
        }
        for s in &self.dma_ring {
            nv.drv.destroy_event(s.gpu.compute_done_ev);
            nv.drv.destroy_event(s.dma_done_ev);
        }
        if self.d_vram_slab != 0 {
            nv.drv.free(self.d_vram_slab);
        }
    }
}

/// All GPU-resident dense weights + shared expert for one DeepSeek-V4.1 layer.
struct Dsv41LayerGpu {
    _idx: usize,
    ratio: usize,
    is_idx_src: bool,
    hc_attn: MhcParamsGpu,
    hc_ffn: MhcParamsGpu,
    d_attn_norm: CuDevicePtr,
    d_ffn_norm: CuDevicePtr,
    wq_a: Exl3LinearGpu,
    d_q_norm: CuDevicePtr,
    wq_b: Exl3LinearGpu,
    wkv: Exl3LinearGpu,
    d_kv_norm: CuDevicePtr,
    d_sink: CuDevicePtr,
    wo_a: GroupedExl3Gpu,     // 8 slices [4096 -> 1024] packed contiguously for 1-launch TC!
    wo_b: Exl3LinearGpu,      // [8192 -> 5120]
    // Optional CSA2 compressor & indexer
    comp_wkv: Option<Exl3LinearGpu>,
    comp_wgate: Option<Exl3LinearGpu>,
    d_comp_norm: Option<CuDevicePtr>,
    idx_wq_b: Option<Exl3LinearGpu>,
    d_idx_proj: Option<CuDevicePtr>, // F32 [32, 5120]
    idx_wk: Option<Exl3LinearGpu>,
    d_idx_k_norm: Option<CuDevicePtr>,
    // Router + VRAM-resident Shared Expert
    d_gate_w: CuDevicePtr, // Q8 I8 [384, 5120] (-78.6 MB VRAM + 2x faster router!)
    d_gate_s: CuDevicePtr, // F32 [384] row scales
    gate_bias: Vec<f32>,   // F32 [384] on host for instant CPU routing + L1-CARTRIDGE!
    shared_w1: Exl3LinearGpu,
    shared_w3: Exl3LinearGpu,
    shared_w2: Exl3LinearGpu,
    // Optional Engram (layers 1 & 14)
    engram_wkv: Option<Exl3LinearGpu>,
    d_engram_qk: Option<CuDevicePtr>, // F32 [4, 5120] = q_weight * k_weight
    // Sliding-window KV ring (`ring_size * head_dim` f32)
    d_ring_kv: CuDevicePtr,
    // Optional CSA2 compressed KV + indexer keys (only on kv_source_layer_ids!)
    d_comp_kv: Option<CuDevicePtr>,
    d_comp_idx_k: Option<CuDevicePtr>,
    comp_idx_k_synced_rows: usize,
    comp_index_k_host: Vec<f32>, // [max_comp_rows * idx_dim] lazily synced only when seq > index_topk!
    // Zero-sync on-GPU ratio==2 pending & batch buffers (`[9, hd]` + `[1, hd]` = 40 KB/layer!)
    d_comp_raw_kv: Option<CuDevicePtr>,
    d_comp_raw_g: Option<CuDevicePtr>,
    d_comp_pend_kv: Option<CuDevicePtr>,
    d_comp_pend_g: Option<CuDevicePtr>,
}

/// Single-read contiguous disk span for all 9 tensors of one routed expert (`gap = 0..12 bytes` in real V4.1 shards!).
#[derive(Clone)]
struct ContigSpan {
    shard_idx: usize,
    base_offset: u64,
    span_len: usize,
    rel_off: [[usize; 3]; 3],
}

/// Disk + packed contiguous DMA layout for one routed EXL3 expert (`w1`, `w3`, `w2`).
#[derive(Clone)]
struct RoutedExpertMeta {
    trellis: [ShardTensorMeta; 3],
    suh: [ShardTensorMeta; 3],
    svh: [ShardTensorMeta; 3],
    /// 64-byte-aligned byte offsets inside contiguous expert blob: `[proj][0=trellis, 1=suh, 2=svh]`.
    blob_off: [[usize; 3]; 3],
    in_dims: [u32; 3],
    out_dims: [u32; 3],
    packed_u16s: [u32; 3],
    total_blob_bytes: usize,
    contig: Option<ContigSpan>,
}

impl RoutedExpertMeta {
    fn build(
        trellis: [ShardTensorMeta; 3],
        suh: [ShardTensorMeta; 3],
        svh: [ShardTensorMeta; 3],
        blob_off: [[usize; 3]; 3],
        in_dims: [u32; 3],
        out_dims: [u32; 3],
        packed_u16s: [u32; 3],
        total_blob_bytes: usize,
    ) -> Self {
        // Detect if all 9 tensors lie contiguously inside 1 single shard (enables 1-syscall 6.8 GB/s read!)
        let s0 = trellis[0].shard_idx;
        let all_same = (0..3).all(|p| {
            trellis[p].shard_idx == s0 && suh[p].shard_idx == s0 && svh[p].shard_idx == s0
        });
        let contig = if all_same {
            let mut min_off = u64::MAX;
            let mut max_end = 0u64;
            let mut raw_sum = 0usize;
            for p in 0..3 {
                for m in [&trellis[p], &suh[p], &svh[p]] {
                    min_off = min_off.min(m.file_offset);
                    max_end = max_end.max(m.file_offset + m.byte_len as u64);
                    raw_sum += m.byte_len;
                }
            }
            let span_len = (max_end - min_off) as usize;
            if span_len <= raw_sum + 256 {
                let mut rel_off = [[0usize; 3]; 3];
                for p in 0..3 {
                    rel_off[p][0] = (trellis[p].file_offset - min_off) as usize;
                    rel_off[p][1] = (suh[p].file_offset - min_off) as usize;
                    rel_off[p][2] = (svh[p].file_offset - min_off) as usize;
                }
                Some(ContigSpan {
                    shard_idx: s0,
                    base_offset: min_off,
                    span_len,
                    rel_off,
                })
            } else {
                None
            }
        } else {
            None
        };
        Self {
            trellis,
            suh,
            svh,
            blob_off,
            in_dims,
            out_dims,
            packed_u16s,
            total_blob_bytes,
            contig,
        }
    }

    /// Unpack a contiguous span raw buffer into 64B-aligned `[w1, w3, w2]` expert blob `dst`.
    #[allow(dead_code)]
    #[inline]
    fn unpack_contig_into(&self, cs: &ContigSpan, raw: &[u8], dst: &mut [u8]) {
        for p in 0..3 {
            let [ot, ou, ov] = self.blob_off[p];
            let [rt, ru, rv] = cs.rel_off[p];
            let lt = self.trellis[p].byte_len;
            let lu = self.suh[p].byte_len;
            let lv = self.svh[p].byte_len;
            dst[ot..ot + lt].copy_from_slice(&raw[rt..rt + lt]);
            dst[ou..ou + lu].copy_from_slice(&raw[ru..ru + lu]);
            dst[ov..ov + lv].copy_from_slice(&raw[rv..rv + lv]);
        }
    }

    /// Zero-copy read of the 6 tiny F16 `suh`/`svh` sign vectors (`~44 KB` total) directly into `dst`.
    /// Intentionally uses buffered `read_lane_at` (stays hot in OS page cache at ~10 us/expert instead
    /// of 6 random `O_DIRECT` SSD seeks, while 4.2 MB trellis tensors bypass page cache via `O_DIRECT`!).
    fn read_suh_svh_lane(
        &self,
        store: &DirectShardStore,
        lane: usize,
        dst: &mut [u8],
        use_mmap: bool,
    ) -> Result<(), BackendError> {
        for p in 0..3 {
            let o_u = self.blob_off[p][1];
            let o_v = self.blob_off[p][2];
            let u_sl = &mut dst[o_u..o_u + self.suh[p].byte_len];
            if !(use_mmap && store.mmap_copy_at(self.suh[p].shard_idx, self.suh[p].file_offset, u_sl)) {
                store
                    .read_lane_at(self.suh[p].shard_idx, lane, self.suh[p].file_offset, u_sl)
                    .map_err(|e| BackendError::Device(format!("nvme suh read: {e}")))?;
            }
            let v_sl = &mut dst[o_v..o_v + self.svh[p].byte_len];
            if !(use_mmap && store.mmap_copy_at(self.svh[p].shard_idx, self.svh[p].file_offset, v_sl)) {
                store
                    .read_lane_at(self.svh[p].shard_idx, lane, self.svh[p].file_offset, v_sl)
                    .map_err(|e| BackendError::Device(format!("nvme svh read: {e}")))?;
            }
        }
        Ok(())
    }

    /// Ultra-fast lock-free read on dedicated worker handle `lane` (`6.8 GB/s` on NVMe!).
    #[allow(dead_code)]
    fn read_from_disk_lane(
        &self,
        store: &DirectShardStore,
        lane: usize,
        scratch: &mut Vec<u8>,
        dst: &mut [u8],
    ) -> Result<(), BackendError> {
        if let Some(ref cs) = self.contig {
            if scratch.len() < cs.span_len {
                scratch.resize(cs.span_len, 0);
            }
            let raw = &mut scratch[..cs.span_len];
            store
                .read_lane_at(cs.shard_idx, lane, cs.base_offset, raw)
                .map_err(|e| BackendError::Device(format!("nvme contig read: {e}")))?;
            self.unpack_contig_into(cs, raw, dst);
            return Ok(());
        }
        for p in 0..3 {
            let o_t = self.blob_off[p][0];
            let o_u = self.blob_off[p][1];
            let o_v = self.blob_off[p][2];
            store
                .read_lane_at(
                    self.trellis[p].shard_idx,
                    lane,
                    self.trellis[p].file_offset,
                    &mut dst[o_t..o_t + self.trellis[p].byte_len],
                )
                .map_err(|e| BackendError::Device(format!("nvme trellis read: {e}")))?;
            store
                .read_lane_at(
                    self.suh[p].shard_idx,
                    lane,
                    self.suh[p].file_offset,
                    &mut dst[o_u..o_u + self.suh[p].byte_len],
                )
                .map_err(|e| BackendError::Device(format!("nvme suh read: {e}")))?;
            store
                .read_lane_at(
                    self.svh[p].shard_idx,
                    lane,
                    self.svh[p].file_offset,
                    &mut dst[o_v..o_v + self.svh[p].byte_len],
                )
                .map_err(|e| BackendError::Device(format!("nvme svh read: {e}")))?;
        }
        Ok(())
    }
}

enum NvmeReq {
    #[allow(dead_code)]
    Whole {
        meta: RoutedExpertMeta,
        dst_ptr: usize,
        dst_len: usize,
        tag: usize,
        done_tx: mpsc::Sender<(usize, Result<(), BackendError>)>,
    },
    Stripe {
        shard_idx: usize,
        file_offset: u64,
        dst_ptr: usize,
        len: usize,
        tag: usize,
        done_tx: mpsc::Sender<(usize, Result<(), BackendError>)>,
        cancel: Option<Arc<AtomicBool>>,
        use_mmap: bool,
    },
    /// Zero-copy read of all 6 tiny `suh`+`svh` tensors (44 KB total!) directly into 64B-aligned `dst_ptr`.
    SuhSvh {
        meta: RoutedExpertMeta,
        dst_ptr: usize,
        dst_len: usize,
        tag: usize,
        done_tx: mpsc::Sender<(usize, Result<(), BackendError>)>,
        cancel: Option<Arc<AtomicBool>>,
        use_mmap: bool,
    },
}

/// Persistent 10-worker priority work-stealing NVMe I/O pool (each worker owns its own Windows
/// `FILE_FLAG_RANDOM_ACCESS` shard handle lane -> 1-wave `[3,3,3]+1` balanced 1.47 MB striping!).
/// - Urgent reads push to FRONT in ONE mutex lock + `notify_all()`, preempting background prefetches!
/// - Background PredA prefetches carry a lock-free `AtomicBool` cancel token so false positives drop in 0 ns!
struct NvmeQueueState {
    q: VecDeque<NvmeReq>,
    closed: bool,
}

struct NvmePool {
    shared: Arc<(Mutex<NvmeQueueState>, Condvar)>,
    workers: Vec<JoinHandle<()>>,
}

impl NvmePool {
    fn new(store: Arc<DirectShardStore>, n_workers: usize) -> Self {
        let shared = Arc::new((
            Mutex::new(NvmeQueueState {
                q: VecDeque::with_capacity(64),
                closed: false,
            }),
            Condvar::new(),
        ));
        let mut workers = Vec::with_capacity(n_workers);
        let need_4k = store.use_direct_io();
        for lane in 0..n_workers {
            let sh = Arc::clone(&shared);
            let st = Arc::clone(&store);
            let h = std::thread::spawn(move || {
                let mut scratch = Vec::<u8>::new();
                // Only commit 8 MB 4K scratch when COCOON_DIRECT_IO=1 (saves 80 MB Windows commit by default!)
                let mut scratch_4k = if need_4k {
                    AlignedHostSlab::alloc(8 * 1024 * 1024).ok()
                } else {
                    None
                };
                loop {
                    let req = {
                        let (lock, cvar) = &*sh;
                        let mut st_q = lock.lock().unwrap();
                        while st_q.q.is_empty() && !st_q.closed {
                            st_q = cvar.wait(st_q).unwrap();
                        }
                        if let Some(r) = st_q.q.pop_front() {
                            r
                        } else {
                            break;
                        }
                    };
                    match req {
                        NvmeReq::Whole {
                            meta,
                            dst_ptr,
                            dst_len,
                            tag,
                            done_tx,
                        } => {
                            let dst = unsafe {
                                std::slice::from_raw_parts_mut(dst_ptr as *mut u8, dst_len)
                            };
                            let res = meta.read_from_disk_lane(&st, lane, &mut scratch, dst);
                            let _ = done_tx.send((tag, res));
                        }
                        NvmeReq::Stripe {
                            shard_idx,
                            file_offset,
                            dst_ptr,
                            len,
                            tag,
                            done_tx,
                            cancel,
                            use_mmap,
                        } => {
                            if cancel
                                .as_ref()
                                .map(|c| c.load(Ordering::Relaxed))
                                .unwrap_or(false)
                            {
                                let _ = done_tx.send((tag, Ok(())));
                                continue;
                            }
                            let dst =
                                unsafe { std::slice::from_raw_parts_mut(dst_ptr as *mut u8, len) };
                            let res = if use_mmap
                                && !(cfg!(target_os = "linux") && st.use_direct_io())
                                && st.mmap_copy_at(shard_idx, file_offset, dst)
                            {
                                Ok(())
                            } else if let Some(ref mut s4k) = scratch_4k {
                                st.read_lane_direct_at(
                                    shard_idx,
                                    lane,
                                    file_offset,
                                    dst,
                                    s4k.as_mut_slice(),
                                )
                            } else {
                                st.read_lane_at(shard_idx, lane, file_offset, dst)
                            }
                            .map_err(|e| BackendError::Device(format!("nvme stripe read: {e}")));
                            let _ = done_tx.send((tag, res));
                        }
                        NvmeReq::SuhSvh {
                            meta,
                            dst_ptr,
                            dst_len,
                            tag,
                            done_tx,
                            cancel,
                            use_mmap,
                        } => {
                            if cancel
                                .as_ref()
                                .map(|c| c.load(Ordering::Relaxed))
                                .unwrap_or(false)
                            {
                                let _ = done_tx.send((tag, Ok(())));
                                continue;
                            }
                            let dst = unsafe {
                                std::slice::from_raw_parts_mut(dst_ptr as *mut u8, dst_len)
                            };
                            let res = meta.read_suh_svh_lane(&st, lane, dst, use_mmap);
                            let _ = done_tx.send((tag, res));
                        }
                    }
                }
            });
            workers.push(h);
        }
        Self { shared, workers }
    }

    /// v8.7 Zero-Heap Single-Lock Batch-Submit Striped Expert Read (0 `Vec` alloc, 1 lock + `notify_all()`!).
    /// Supports lock-free `cancel` token for PredA false-positive preemption!
    #[allow(clippy::too_many_arguments)]
    fn submit_expert_direct_cancelable(
        &mut self,
        meta: &RoutedExpertMeta,
        dst_ptr: usize,
        dst_len: usize,
        parts_per_trellis: usize,
        tag: usize,
        done_tx: &mpsc::Sender<(usize, Result<(), BackendError>)>,
        is_prefetch: bool,
        cancel: Option<Arc<AtomicBool>>,
        use_mmap: bool,
    ) -> usize {
        let k = parts_per_trellis.clamp(1, 4);
        let suh_req = NvmeReq::SuhSvh {
            meta: meta.clone(),
            dst_ptr,
            dst_len,
            tag,
            done_tx: done_tx.clone(),
            cancel: cancel.clone(),
            use_mmap,
        };
        let mut msgs = 1usize;
        let (lock, cvar) = &*self.shared;
        {
            let mut st_q = lock.lock().unwrap();
            if is_prefetch {
                st_q.q.push_back(suh_req);
                for p in 0..3 {
                    let tm = &meta.trellis[p];
                    let dst_t = dst_ptr + meta.blob_off[p][0];
                    let chunk = (tm.byte_len / k).max(1);
                    let mut cur = 0usize;
                    for s in 0..k {
                        if cur >= tm.byte_len {
                            break;
                        }
                        let len = if s + 1 == k {
                            tm.byte_len - cur
                        } else {
                            chunk.min(tm.byte_len - cur)
                        };
                        st_q.q.push_back(NvmeReq::Stripe {
                            shard_idx: tm.shard_idx,
                            file_offset: tm.file_offset + cur as u64,
                            dst_ptr: dst_t + cur,
                            len,
                            tag,
                            done_tx: done_tx.clone(),
                            cancel: cancel.clone(),
                            use_mmap,
                        });
                        cur += len;
                        msgs += 1;
                    }
                }
            } else {
                for p in 0..3 {
                    let tm = &meta.trellis[p];
                    let dst_t = dst_ptr + meta.blob_off[p][0];
                    let chunk = (tm.byte_len / k).max(1);
                    let mut cur = 0usize;
                    for s in 0..k {
                        if cur >= tm.byte_len {
                            break;
                        }
                        let len = if s + 1 == k {
                            tm.byte_len - cur
                        } else {
                            chunk.min(tm.byte_len - cur)
                        };
                        st_q.q.push_front(NvmeReq::Stripe {
                            shard_idx: tm.shard_idx,
                            file_offset: tm.file_offset + cur as u64,
                            dst_ptr: dst_t + cur,
                            len,
                            tag,
                            done_tx: done_tx.clone(),
                            cancel: cancel.clone(),
                            use_mmap,
                        });
                        cur += len;
                        msgs += 1;
                    }
                }
                // Tiny SuhSvh at very front pops first (0 tail latency!)
                st_q.q.push_front(suh_req);
            }
        }
        cvar.notify_all();
        msgs
    }

    #[allow(clippy::too_many_arguments)]
    fn submit_expert_direct(
        &mut self,
        meta: &RoutedExpertMeta,
        dst_ptr: usize,
        dst_len: usize,
        parts_per_trellis: usize,
        tag: usize,
        done_tx: &mpsc::Sender<(usize, Result<(), BackendError>)>,
        is_prefetch: bool,
    ) -> usize {
        self.submit_expert_direct_cancelable(
            meta,
            dst_ptr,
            dst_len,
            parts_per_trellis,
            tag,
            done_tx,
            is_prefetch,
            None,
            false,
        )
    }
}

impl Drop for NvmePool {
    fn drop(&mut self) {
        let (lock, cvar) = &*self.shared;
        {
            let mut st_q = lock.lock().unwrap();
            st_q.closed = true;
        }
        cvar.notify_all();
        for w in self.workers.drain(..) {
            let _ = w.join();
        }
    }
}

struct EngramTask {
    el_idx: usize,
    nc: usize,
    n_layers_eg: usize,
    rw: usize,
    rs: usize,
    w_meta: ShardTensorMeta,
    s_meta: ShardTensorMeta,
    hashes: Arc<Vec<i64>>,
    dst_f32_ptr: usize,
    start_idx: usize,
    count: usize,
    done_tx: mpsc::Sender<(usize, Result<(), BackendError>)>,
}

struct EngramQueueState {
    q: VecDeque<EngramTask>,
    closed: bool,
}

/// v12.0 64-Shard Bit-Exact Direct-Mapped Engram L3 Row Cache (~69 MiB Host RAM max, 262,144 hot N-gram rows, 0 B VRAM!)
/// Eliminates repeat NVMe/NFS syscalls for common tokens/bigrams/trigrams across all 203 GB Engram tables!
const ENGRAM_CACHE_SHARDS: usize = 64;
const ENGRAM_SLOTS_PER_SHARD: usize = 4096;

struct EngramCacheEntry {
    tag: u64, // ((el_idx + 1) << 56) | row_id; 0 = empty
    raw: Vec<u8>, // rw + rs bytes
}

struct EngramCacheShard {
    slots: Vec<EngramCacheEntry>,
}

/// Persistent 8-worker Priority Async Engram pool + 64-shard Bit-Exact L3 Row Cache:
/// prioritizes Layer 1 (`el_idx == 0`) ahead of Layer 14 (`el_idx == 1`) so Layer 1 never stalls!
struct EngramPool {
    shared: Arc<(Mutex<EngramQueueState>, Condvar)>,
    workers: Vec<JoinHandle<()>>,
}

impl EngramPool {
    fn new(store: Arc<DirectShardStore>, n_workers: usize) -> Self {
        let shared = Arc::new((
            Mutex::new(EngramQueueState {
                q: VecDeque::with_capacity(32),
                closed: false,
            }),
            Condvar::new(),
        ));
        let mut cache_shards = Vec::with_capacity(ENGRAM_CACHE_SHARDS);
        for _ in 0..ENGRAM_CACHE_SHARDS {
            let mut slots = Vec::with_capacity(ENGRAM_SLOTS_PER_SHARD);
            for _ in 0..ENGRAM_SLOTS_PER_SHARD {
                slots.push(EngramCacheEntry {
                    tag: 0,
                    raw: Vec::new(),
                });
            }
            cache_shards.push(Mutex::new(EngramCacheShard { slots }));
        }
        let cache = Arc::new(cache_shards);
        let mut workers = Vec::with_capacity(n_workers);
        for lane in 0..n_workers {
            let sh = Arc::clone(&shared);
            let st = Arc::clone(&store);
            let ca = Arc::clone(&cache);
            let h = std::thread::spawn(move || {
                let mut w_buf = Vec::<u8>::new();
                let mut s_buf = Vec::<u8>::new();
                loop {
                    let task = {
                        let (lock, cvar) = &*sh;
                        let mut st_q = lock.lock().unwrap();
                        while st_q.q.is_empty() && !st_q.closed {
                            st_q = cvar.wait(st_q).unwrap();
                        }
                        if let Some(t) = st_q.q.pop_front() {
                            t
                        } else {
                            break;
                        }
                    };
                    if w_buf.len() < task.rw {
                        w_buf.resize(task.rw, 0);
                    }
                    if s_buf.len() < task.rs {
                        s_buf.resize(task.rs, 0);
                    }
                    let out = unsafe {
                        std::slice::from_raw_parts_mut(
                            task.dst_f32_ptr as *mut f32,
                            task.count * task.rw,
                        )
                    };
                    let mut res = Ok(());
                    for k in 0..task.count {
                        let idx = task.start_idx + k;
                        let m = idx / task.nc;
                        let c = idx % task.nc;
                        let row_id =
                            task.hashes[(m * task.n_layers_eg + task.el_idx) * task.nc + c] as u64;
                        let tag = (((task.el_idx as u64) + 1) << 56) | (row_id & 0x00FF_FFFF_FFFF_FFFF);
                        let hmix = tag.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 48;
                        let shard_i = (hmix as usize) & (ENGRAM_CACHE_SHARDS - 1);
                        let slot_i = ((hmix as usize) >> 6) & (ENGRAM_SLOTS_PER_SHARD - 1);

                        let mut hit = false;
                        {
                            let guard = ca[shard_i].lock().unwrap();
                            let ent = &guard.slots[slot_i];
                            if ent.tag == tag && ent.raw.len() == task.rw + task.rs {
                                w_buf[..task.rw].copy_from_slice(&ent.raw[..task.rw]);
                                s_buf[..task.rs].copy_from_slice(&ent.raw[task.rw..task.rw + task.rs]);
                                hit = true;
                            }
                        }
                        if !hit {
                            if let Err(e) = st.read_lane_at(
                                task.w_meta.shard_idx,
                                lane,
                                task.w_meta.file_offset + row_id * task.rw as u64,
                                &mut w_buf[..task.rw],
                            ) {
                                res = Err(BackendError::Device(format!("engram w read: {e}")));
                                break;
                            }
                            if let Err(e) = st.read_lane_at(
                                task.s_meta.shard_idx,
                                lane,
                                task.s_meta.file_offset + row_id * task.rs as u64,
                                &mut s_buf[..task.rs],
                            ) {
                                res = Err(BackendError::Device(format!("engram s read: {e}")));
                                break;
                            }
                            let mut guard = ca[shard_i].lock().unwrap();
                            let ent = &mut guard.slots[slot_i];
                            ent.tag = tag;
                            ent.raw.clear();
                            ent.raw.extend_from_slice(&w_buf[..task.rw]);
                            ent.raw.extend_from_slice(&s_buf[..task.rs]);
                        }
                        decode_engram_fp8_row(
                            &w_buf[..task.rw],
                            &s_buf[..task.rs],
                            &mut out[k * task.rw..(k + 1) * task.rw],
                        );
                    }
                    let _ = task.done_tx.send((task.el_idx, res));
                }
            });
            workers.push(h);
        }
        Self { shared, workers }
    }

    fn submit_batch(&self, tasks: Vec<EngramTask>) {
        if tasks.is_empty() {
            return;
        }
        let (lock, cvar) = &*self.shared;
        {
            let mut st_q = lock.lock().unwrap();
            for t in tasks {
                st_q.q.push_back(t);
            }
        }
        cvar.notify_all();
    }
}

impl Drop for EngramPool {
    fn drop(&mut self) {
        let (lock, cvar) = &*self.shared;
        {
            let mut st_q = lock.lock().unwrap();
            st_q.closed = true;
        }
        cvar.notify_all();
        for w in self.workers.drain(..) {
            let _ = w.join();
        }
    }
}

struct GpuExpertSlot {
    d_base: CuDevicePtr,
    compute_done_ev: CuEvent,
    has_compute: bool,
}

struct DmaRingSlot {
    gpu: GpuExpertSlot,
    pinned: PinnedHostBuf,
    dma_done_ev: CuEvent,
    dma_in_flight: bool,
}

struct VramLruEntry {
    gpu: GpuExpertSlot,
    key: Option<(usize, usize)>,
    last_tick: u64,
}

struct RamLruEntry {
    key: Option<(usize, usize)>,
    last_tick: u64,
}

/// v8.2 Double-buffered Cross-Layer PredA Speculative NVMe Prefetch state!
/// Supports zero-copy reads directly into reserved `ram_slabs[target_layer]` victim slots (`ram_vis`)
/// with `ram_lru[vi].last_tick = u64::MAX` locking until completion (0 CPU memcpy!).
struct InFlightPrefetch {
    target_layer: usize,
    eids: Vec<usize>,
    ram_vis: [Option<usize>; 4],
    slab_ids: [Option<usize>; 4],
    cancel: [Option<Arc<AtomicBool>>; 4],
    rx: mpsc::Receiver<(usize, Result<(), BackendError>)>,
    rem_parts: [usize; 4],
    ok: [bool; 4],
    admitted: [bool; 4],
    remaining: usize,
}

impl Drop for InFlightPrefetch {
    fn drop(&mut self) {
        while self.remaining > 0 {
            if self.rx.recv().is_err() {
                break;
            }
            self.remaining -= 1;
        }
    }
}

/// Optional Direct-NVMe Engram tables (`model-00047/48`, `190 GB` on NVMe, `0` RAM/VRAM!).
struct EngramNvme {
    _store: Arc<DirectShardStore>,
    pool: EngramPool,
    hasher: EngramHasher,
    layer_ids: Vec<usize>,
    weight_meta: Vec<ShardTensorMeta>,
    scale_meta: Vec<ShardTensorMeta>,
    row_w_bytes: usize,
    row_s_bytes: usize,
}

/// Host-RAM snapshot (`~12.1 MiB`, `0 B` VRAM!) of the 40 main + 3 DSpark sliding-window KV rings
/// at an even token boundary `seq_len` (so CSA2 `ratio==2` has zero unpaired pending state).
/// Together with the linear GPU `d_comp_kv` / `d_comp_idx_k` arrays, this enables `< 1 ms` bit-exact
/// KV prefix restoration even across brand-new sessions sharing a long system prompt!
struct KvRingCheckpoint {
    tokens: Vec<i32>,
    seq_len: usize,
    policy_tag: Option<(u32, usize, u32, u32)>,
    has_dspark: bool,
    main_rings: Vec<Vec<u8>>,
    ds_rings: Vec<Vec<u8>>,
}

#[inline]
fn cart_policy_tag(pol: Option<CartridgePolicy>) -> Option<(u32, usize, u32, u32)> {
    pol.map(|p| {
        (
            p.locality_eps.to_bits(),
            p.min_k,
            p.mass_keep.to_bits(),
            p.top1_eps.to_bits(),
        )
    })
}

/// Complete 3-Tier (`VRAM` + `RAM LFU` + `Direct NVMe`) DeepSeek-V4.1-Flash-1017 Runtime Engine!
pub struct DeepSeekV41Engine {
    pub nv: CocoonNvBackend,
    pub cfg: DeepSeekV41Config,
    store: Arc<DirectShardStore>,
    nvme_pool: NvmePool,
    embed_meta: ShardTensorMeta,
    embed_cache: HashMap<u32, Vec<f32>>,
    engram: Option<EngramNvme>,
    dspark: Option<DsparkGpu>,

    pub max_seq_len: usize,
    pub seq_len: usize,
    pub ring_size: usize,
    pub vram_allocated_bytes: usize,
    pub host_tokens: Vec<i32>,
    ring_high_water: usize,
    ds_ring_high_water: usize,
    kv_policy_tag: Option<(u32, usize, u32, u32)>,
    kv_policy_valid: bool,
    kv_prefill_valid_len: usize,
    ring_ckpt: Option<KvRingCheckpoint>,

    stream_compute: CuStream,
    stream_dma: CuStream,
    stream_dtoh: CuStream,
    router_done_ev: CuEvent,
    router_pinned: PinnedHostBuf,
    h_init_pinned: PinnedHostBuf,
    eng_pinned: PinnedHostBuf,
    argmax_val_pinned: PinnedHostBuf,
    argmax_idx_pinned: PinnedHostBuf,
    step_ubo_pinned: PinnedHostBuf,
    grp_desc_pinned: PinnedHostBuf,
    d_grp_desc: CuDevicePtr,
    grp_ranks_pinned: PinnedHostBuf,
    d_grp_ranks: CuDevicePtr,
    grp_desc_slot: usize,
    d_moe_slots: CuDevicePtr,
    d_routed_sum: CuDevicePtr,
    d_idx_scores: CuDevicePtr,
    grp_max_rows: usize,

    // 1994 Quake Zone/Hunk VRAM Bump Arena owning ALL dense weights, KV rings, DSpark dense, & scratch!
    dense_arena: VramBumpArena,
    env: EnvCfg,
    d_step_ubo: CuDevicePtr, // 96B Uniform Buffer Object [base_pos, n_comp_r1[0..8], n_comp_r2[0..8]]
    attn_graphs: Vec<[Option<CuGraphExec>; 9]>,
    shared_graphs: Vec<[Option<CuGraphExec>; 9]>,

    // Global dense VRAM weights
    d_final_norm: CuDevicePtr,
    head: Exl3LinearGpu,
    d_rope_plain_cos: CuDevicePtr,
    d_rope_plain_sin: CuDevicePtr,
    d_rope_comp_cos: CuDevicePtr,
    d_rope_comp_sin: CuDevicePtr,
    layers: Vec<Dsv41LayerGpu>,

    // 3-Tier Routed Expert Pool (`[layer * E + eid]`)
    expert_meta: Vec<RoutedExpertMeta>,
    expert_freq: Vec<u32>,
    cartridge_freq: Vec<u32>, // undecayed lifetime histogram for multi-prompt `.cmap` recording!
    tick: u64,

    // Tier-0 VRAM LFU-LRU (zero-waste per-layer slice ranges `vram_layer_offsets[l..l+1]`)
    d_vram_slab: CuDevicePtr, // Single contiguous GPU slab for dma_ring + vram_lru (eliminates ~850 MiB WDDM 2MB rounding!)
    vram_layer_offsets: Vec<usize>,
    vram_lru: Vec<VramLruEntry>,
    vram_map: HashMap<(usize, usize), usize>,
    vram_bits: Vec<[u64; 6]>, // 1-cycle L1-cache bitset per layer (40 * 48 B = 1.9 KB!)

    // Tier-1 Host RAM LFU-LRU (page-aligned per-layer slabs, zero-copy cuMemHostRegister_v2 DMA!)
    ram_slots_per_layer: usize,
    ram_slot_stride: usize,
    ram_slabs: Vec<AlignedHostSlab>,
    ram_lru: Vec<RamLruEntry>,
    ram_map: HashMap<(usize, usize), usize>,
    ram_bits: Vec<[u64; 6]>, // 1-cycle L1-cache bitset per layer
    // Tier-1.5 Zero-Commit OS Standby MMAP RAM (`MapViewOfFile` + `PrefetchVirtualMemory`, 0 CommitCharge!)
    standby_bits: Vec<[u64; 6]>,

    // Async Pinned PCIe Staging Ring (Tier-1/2 -> Tier-0) + 16-slot race-free Direct-NVMe PredA Prefetch Pool!
    dma_ring: Vec<DmaRingSlot>,
    prefetch_slabs: Vec<AlignedHostSlab>,
    prefetch_dma_ev: Vec<CuEvent>,
    prefetch_dma_in_flight: [bool; 16],
    prefetch_slab_busy: u32,

    // Batched M<=8 GPU scratch activations
    d_h_a: CuDevicePtr,      // [8, 4, D]
    d_h_b: CuDevicePtr,      // [8, 4, D]
    d_x: CuDevicePtr,        // [8, D]
    d_x_rot: CuDevicePtr,    // [8, max_in] (max 8192)
    d_y_rot: CuDevicePtr,    // [8, max_out] (max 129280)
    d_qa: CuDevicePtr,       // [8, q_lora_rank=1280]
    d_q: CuDevicePtr,        // [8, 64*512 = 32768]
    d_kv: CuDevicePtr,       // [8, 512]
    d_attn_o: CuDevicePtr,      // [8, 32768]
    d_wo_slice_in: CuDevicePtr, // [o_groups, 8, (nh/o_groups)*hd] transposed contiguous buffer for wo_a!
    d_wo_slice_out: CuDevicePtr,// [o_groups, 8, o_lora_rank] transposed contiguous output for wo_a!
    d_wo_u: CuDevicePtr,        // [8, 8192]
    d_sub_y: CuDevicePtr,       // [8, D]
    d_gate: CuDevicePtr,        // [8, inter=2304]
    d_up: CuDevicePtr,          // [8, inter=2304]
    d_router: CuDevicePtr,      // [8, 384]
    d_hc_mix: CuDevicePtr,      // [8, 24]
    d_hc_pre_a: CuDevicePtr,    // [8, 4] ping-pong on-GPU pre weights (zero sync!)
    d_hc_pre_b: CuDevicePtr,    // [8, 4]
    d_hc_post: CuDevicePtr,     // [8, 4]
    d_hc_comb: CuDevicePtr,     // [8, 16]
    d_comp_lat: CuDevicePtr, // [8, 512]
    d_idx_q: CuDevicePtr,    // [8, 32*128 = 4096]
    d_idx_w: CuDevicePtr,    // [8, 32]
    d_idx_k: CuDevicePtr,    // [8, 128]
    d_c_idx: CuDevicePtr,    // [8, 512] i32
    d_iota_idx: CuDevicePtr, // [512] i32 = [0, 1, ..., 511] pre-uploaded ONCE at boot (zero HtoD per layer!)
    d_pre_init: CuDevicePtr, // [8, 4] f32 = [1, 0, 0, 0] x 8 pre-uploaded ONCE at boot!
    d_eng_in: CuDevicePtr,   // [8, 6144]
    d_eng_kv: CuDevicePtr,   // [8, 25600]
    d_logits: CuDevicePtr,   // [8, 129280]
    d_argmax_val: CuDevicePtr, // [8, 64] partial GPU argmax values
    d_argmax_idx: CuDevicePtr, // [8, 64] partial GPU argmax indices
    prof_on: bool,
    prof_engram_us: u64,
    prof_attn_q_us: u64,
    prof_router_sync_us: u64,
    prof_route_cpu_us: u64,
    prof_vram_ram_q_us: u64,
    prof_nvme_wait_us: u64,
    prof_pf_wait_us: u64,
    prof_urgent_wait_us: u64,
    prof_admit_us: u64,
    prof_head_sync_us: u64,
    prof_dspark_us: u64,
    prof_nvme_1_cnt: u64,
    prof_nvme_2_cnt: u64,
    prof_nvme_3p_cnt: u64,
    prof_pf_sent: u64,
    prof_pf_hits: u64,
    prof_pred_dma_sent: u64,
    prof_pred_dma_hits: u64,
    prof_ep_rdma_us: u64,
    prof_tp_attn_us: u64,

    // Cocoon v13.0/v14.0 Zero-NVLink Multi-GPU Expert-Parallel (EP=2/4/8) + TP=2 Attention Master State
    #[cfg(feature = "enterprise")]
    ep_peers: Vec<(crate::ep_rdma::EpTransport, usize, usize)>,
    #[allow(dead_code)]
    ep_split: usize,
    tp_attn: bool,
    attn_pre_ev: CuEvent,
    d_ep_recv: CuDevicePtr,
    ep_x_pinned: PinnedHostBuf,
    ep_y_pinned: PinnedHostBuf,
    ep_qa_pinned: PinnedHostBuf,
    ep_kv_pinned: PinnedHostBuf,
    ep_comp_pinned: PinnedHostBuf,
    ep_cidx_pinned: PinnedHostBuf,
}

impl Drop for DeepSeekV41Engine {
    fn drop(&mut self) {
        #[cfg(feature = "enterprise")]
        for (mut ep, _, _) in self.ep_peers.drain(..) {
            let _ = ep.send_shutdown();
        }
        let _ = self.nv.drv.synchronize();
        for row in &mut self.attn_graphs {
            for g in row.iter_mut() {
                if let Some(ex) = g.take() {
                    self.nv.drv.destroy_graph_exec(ex);
                }
            }
        }
        for row in &mut self.shared_graphs {
            for g in row.iter_mut() {
                if let Some(ex) = g.take() {
                    self.nv.drv.destroy_graph_exec(ex);
                }
            }
        }
        if let Some(ds) = &mut self.dspark {
            ds.free(&self.nv);
        }
        for slab in &mut self.ram_slabs {
            slab.unregister(&self.nv.drv);
        }
        for slab in &mut self.prefetch_slabs {
            slab.unregister(&self.nv.drv);
        }
        for &ev in &self.prefetch_dma_ev {
            self.nv.drv.destroy_event(ev);
        }
        for s in &self.vram_lru {
            self.nv.drv.destroy_event(s.gpu.compute_done_ev);
        }
        for s in &self.dma_ring {
            self.nv.drv.destroy_event(s.gpu.compute_done_ev);
            self.nv.drv.destroy_event(s.dma_done_ev);
        }
        if self.d_vram_slab != 0 {
            self.nv.drv.free(self.d_vram_slab);
        }
        self.dense_arena.free_all(&self.nv.drv);
        self.nv.drv.destroy_event(self.router_done_ev);
        self.nv.drv.destroy_event(self.attn_pre_ev);
        self.nv.drv.destroy_stream(self.stream_compute);
        self.nv.drv.destroy_stream(self.stream_dma);
        self.nv.drv.destroy_stream(self.stream_dtoh);
    }
}

/// Build exact plain or YaRN RoPE `(cos, sin)` tables `[rows, rope_dim/2]` matching `ops.py::freqs_cis`.
pub fn build_rope_tables(
    dim: usize,
    rows: usize,
    orig_len: usize,
    base: f32,
    factor: f32,
    beta_fast: f32,
    beta_slow: f32,
) -> (Vec<f32>, Vec<f32>) {
    let half = dim / 2;
    let mut freqs = vec![0.0f32; half];
    for j in 0..half {
        let mut f = 1.0f32 / base.powf((2 * j) as f32 / dim as f32);
        if orig_len > 0 {
            let corr = |rot: f32| -> f32 {
                (dim as f32) * ((orig_len as f32) / (rot * 2.0 * std::f32::consts::PI)).ln()
                    / (2.0 * base.ln())
            };
            let low = corr(beta_fast).floor().max(0.0);
            let high = corr(beta_slow).ceil().min((dim - 1) as f32);
            let ramp = ((j as f32 - low) / (high - low).max(1e-3)).clamp(0.0, 1.0);
            let smooth = 1.0 - ramp;
            f = (f / factor) * (1.0 - smooth) + f * smooth;
        }
        freqs[j] = f;
    }
    let mut cos = vec![0.0f32; rows * half];
    let mut sin = vec![0.0f32; rows * half];
    for p in 0..rows {
        let pf = p as f32;
        for j in 0..half {
            let (s, c) = (pf * freqs[j]).sin_cos();
            cos[p * half + j] = c;
            sin[p * half + j] = s;
        }
    }
    (cos, sin)
}

/// Exact DeepSeek-V4.1 mHC Sinkhorn-Knopp projection (`hc_mult = 4`, `20` iterations, `hc_eps = 1e-6`).
pub fn hc_split_sinkhorn_cpu(
    mixes: &[f32; 24],
    scale: &[f32; 3],
    base: &[f32; 24],
    iters: usize,
    hc_eps: f32,
) -> ([f32; 4], [f32; 4], [f32; 16]) {
    let sigmoid = |z: f32| 1.0f32 / (1.0f32 + (-z).exp());
    let mut pre = [0.0f32; 4];
    let mut post = [0.0f32; 4];
    for i in 0..4 {
        pre[i] = sigmoid(mixes[i] * scale[0] + base[i]) + hc_eps;
        post[i] = 2.0 * sigmoid(mixes[4 + i] * scale[1] + base[4 + i]);
    }
    let mut comb = [0.0f32; 16];
    for r in 0..4 {
        let mut mx = f32::NEG_INFINITY;
        for c in 0..4 {
            let v = mixes[8 + r * 4 + c] * scale[2] + base[8 + r * 4 + c];
            comb[r * 4 + c] = v;
            if v > mx {
                mx = v;
            }
        }
        let mut s = 0.0f32;
        for c in 0..4 {
            let e = (comb[r * 4 + c] - mx).exp();
            comb[r * 4 + c] = e;
            s += e;
        }
        for c in 0..4 {
            comb[r * 4 + c] = comb[r * 4 + c] / s.max(1e-20) + hc_eps;
        }
    }
    // First col norm
    for c in 0..4 {
        let cs = comb[c] + comb[4 + c] + comb[8 + c] + comb[12 + c] + hc_eps;
        for r in 0..4 {
            comb[r * 4 + c] /= cs;
        }
    }
    for _ in 1..iters {
        for r in 0..4 {
            let rs = comb[r * 4] + comb[r * 4 + 1] + comb[r * 4 + 2] + comb[r * 4 + 3] + hc_eps;
            for c in 0..4 {
                comb[r * 4 + c] /= rs;
            }
        }
        for c in 0..4 {
            let cs = comb[c] + comb[4 + c] + comb[8 + c] + comb[12 + c] + hc_eps;
            for r in 0..4 {
                comb[r * 4 + c] /= cs;
            }
        }
    }
    (pre, post, comb)
}

#[inline]
fn sqrtsoftplus(z: f32) -> f32 {
    let sp = if z > 20.0 {
        z
    } else if z < -20.0 {
        z.exp()
    } else {
        (1.0 + z.exp()).ln()
    };
    sp.max(0.0).sqrt()
}

impl DeepSeekV41Engine {
    /// Boot `DeepSeek-V4.1-Flash-1017` (`EXL3 2.9 bpw` backbone + optional `190 GB` Engram NVMe tables!).
    /// - `backbone_dir`: directory containing `config.json` + `model-00001..00039.safetensors`.
    /// - `engram_dir`: optional directory containing `model-00047/48-of-00048.safetensors`.
    /// - `vram_expert_slots`: Tier-0 hot VRAM routed expert slots (0 = auto-size from free VRAM!).
    /// - `ram_expert_slots`: Tier-1 hot Host RAM routed expert slots (e.g. `1200` ~= `16 GB` RAM).
    pub fn load(
        nv: CocoonNvBackend,
        backbone_dir: &Path,
        engram_dir: Option<&Path>,
        engram_token_map: Vec<i32>,
        max_seq_len: usize,
        vram_expert_slots: usize,
        ram_expert_slots: usize,
    ) -> Result<Self, BackendError> {
        let t0 = Instant::now();
        let init_free_vram = nv.drv.mem_get_info().ok().map(|(f, _)| f);
        let mut cfg = DeepSeekV41Config::from_file(&backbone_dir.join("config.json"))
            .map_err(|e| BackendError::Shape(format!("config.json: {e}")))?;
        if let Ok(bs) = std::env::var("COCOON_DSPARK_BLOCK")
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
            .ok_or(())
        {
            cfg.dspark_block_size = bs.clamp(1, 7);
        }
        let store = Arc::new(
            DirectShardStore::open_dir(backbone_dir)
                .map_err(|e| BackendError::Device(format!("open backbone shards: {e}")))?,
        );
        let io_threads = std::env::var("COCOON_IO_THREADS")
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
            .unwrap_or_else(|| {
                if cfg!(target_os = "linux") {
                    16
                } else {
                    cocoon_format::exl3::SHARD_IO_LANES
                }
            })
            .clamp(2, 32);
        let nvme_pool = NvmePool::new(Arc::clone(&store), io_threads);

        let l_count = cfg.num_hidden_layers;
        let e_count = cfg.n_routed_experts;
        let dim = cfg.hidden_size;
        let inter = cfg.moe_intermediate_size;
        let hd = cfg.head_dim;
        let ring_size = cfg.sliding_window + 16;

        let embed_meta = store
            .meta("embed.weight")
            .map_err(|e| BackendError::Shape(format!("missing embed.weight: {e}")))?
            .clone();

        let stream_compute = nv.drv.create_stream()?;
        let stream_dma = nv.drv.create_stream()?;
        let stream_dtoh = nv.drv.create_stream()?;
        let router_done_ev = nv.drv.create_fast_event()?;
        let attn_pre_ev = nv.drv.create_fast_event()?;
        let tp_attn = !nv.profile_mode.is_attested()
            && std::env::var("COCOON_EP_TP").ok().as_deref() == Some("1");
        let router_pinned =
            nv.alloc_pinned(3 * 8 * e_count.max(cfg.dspark_n_routed_experts) * 4)?;
        let h_init_pinned = nv.alloc_pinned(8 * 4 * dim * 4)?;
        let eng_layer_bytes = 8 * 24 * cfg.engram_head_dim.max(256) * 4;
        let eng_pinned = nv.alloc_pinned(2 * eng_layer_bytes)?;
        let step_ubo_pinned = nv.alloc_pinned(24 * 4)?;
        let env = EnvCfg::from_env();
        let total_vram_boot = nv.capabilities().total_memory_bytes as usize;
        let q4_dense: usize = env.q4_dense_level.unwrap_or_else(|| {
            if total_vram_boot <= 12 * 1024 * 1024 * 1024usize && nv.capabilities().compute_capability.0 >= 8 {
                1
            } else {
                0
            }
        });
        // Q4_TC levels: 0=off, 1=head+shared (8GB), 2=head+shared+attn (8GB max), 3=shared+attn ONLY (lm_head stays pure 6-bpw!)
        let q4_head = q4_dense == 1 || q4_dense == 2;
        let q4_head_shared = q4_dense >= 1;
        let q4_attn = q4_dense >= 2;
        let mut q4_scratch: (CuDevicePtr, usize) = (0, 0);
        let mut dense_arena = VramBumpArena::new(128 * 1024 * 1024);

        // 1. Global norm + LM head (Q4_TC 4.25-bpw Hadamard when q4_head: -138 MiB VRAM!) + RoPE tables
        let (_, norm_v) = store
            .read_as_f32("norm.weight")
            .map_err(|e| BackendError::Shape(format!("norm.weight: {e}")))?;
        let d_final_norm = dense_arena.upload(&nv.drv, &norm_v)?;
        let head = Exl3LinearGpu::load_maybe_q4(
            &nv,
            &mut dense_arena,
            &store,
            "head",
            q4_head,
            &mut q4_scratch,
            stream_compute,
        )?;
        // Immediately free large 474 MiB head temp scratch before loading layers!
        if q4_scratch.0 != 0 {
            nv.drv.free(q4_scratch.0);
            q4_scratch = (0, 0);
        }

        let rope_rows = max_seq_len + 16;
        let (pc, ps) = build_rope_tables(
            cfg.qk_rope_head_dim,
            rope_rows,
            0,
            cfg.rope_theta,
            cfg.rope_factor,
            cfg.rope_beta_fast,
            cfg.rope_beta_slow,
        );
        let (cc, cs) = build_rope_tables(
            cfg.qk_rope_head_dim,
            rope_rows,
            cfg.orig_max_pos,
            cfg.compress_rope_theta,
            cfg.rope_factor,
            cfg.rope_beta_fast,
            cfg.rope_beta_slow,
        );
        let d_rope_plain_cos = dense_arena.upload(&nv.drv, &pc)?;
        let d_rope_plain_sin = dense_arena.upload(&nv.drv, &ps)?;
        let d_rope_comp_cos = dense_arena.upload(&nv.drv, &cc)?;
        let d_rope_comp_sin = dense_arena.upload(&nv.drv, &cs)?;

        // 2. Load ALL 40 layers' dense attention + Q8 mHC + Q8 gate + VRAM-resident shared experts
        //    (CSA2 `idx_wq_b` + `d_idx_proj` are lazy-loaded only when seq > index_topk: -60 MB VRAM!)
        let mut layers = Vec::with_capacity(l_count);
        let mut expert_meta = Vec::with_capacity(l_count * e_count);
        let mut max_exp_blob = 0usize;

        for l in 0..l_count {
            let pfx = format!("layers.{l}");
            let ratio = *cfg.compress_ratios.get(l).unwrap_or(&0);
            let hc_attn = MhcParamsGpu::load(&nv, &mut dense_arena, &store, &pfx, "attn", 4 * dim)?;
            let hc_ffn = MhcParamsGpu::load(&nv, &mut dense_arena, &store, &pfx, "ffn", 4 * dim)?;

            let upload_f32 = |name: &str, arena: &mut VramBumpArena| -> Result<CuDevicePtr, BackendError> {
                let (_, v) = store
                    .read_as_f32(name)
                    .map_err(|e| BackendError::Shape(format!("{name}: {e}")))?;
                arena.upload(&nv.drv, &v)
            };

            let d_attn_norm = upload_f32(&format!("{pfx}.attn_norm.weight"), &mut dense_arena)?;
            let d_ffn_norm = upload_f32(&format!("{pfx}.ffn_norm.weight"), &mut dense_arena)?;
            let wq_a = Exl3LinearGpu::load_maybe_q4(
                &nv, &mut dense_arena, &store, &format!("{pfx}.attn.wq_a"),
                q4_attn, &mut q4_scratch, stream_compute,
            )?;
            let d_q_norm = upload_f32(&format!("{pfx}.attn.q_norm.weight"), &mut dense_arena)?;
            let wq_b = if tp_attn {
                Exl3LinearGpu::load_slice_n(&nv, &mut dense_arena, &store, &format!("{pfx}.attn.wq_b"), 0)?
            } else {
                Exl3LinearGpu::load_maybe_q4(
                    &nv, &mut dense_arena, &store, &format!("{pfx}.attn.wq_b"),
                    q4_attn, &mut q4_scratch, stream_compute,
                )?
            };
            let wkv = Exl3LinearGpu::load_maybe_q4(
                &nv, &mut dense_arena, &store, &format!("{pfx}.attn.wkv"),
                q4_attn, &mut q4_scratch, stream_compute,
            )?;
            let d_kv_norm = upload_f32(&format!("{pfx}.attn.kv_norm.weight"), &mut dense_arena)?;
            let d_sink = if tp_attn {
                let (_, v) = store
                    .read_as_f32(&format!("{pfx}.attn.attn_sink"))
                    .map_err(|e| BackendError::Shape(format!("{pfx}.attn.attn_sink: {e}")))?;
                dense_arena.upload(&nv.drv, &v[..v.len() / 2])?
            } else {
                upload_f32(&format!("{pfx}.attn.attn_sink"), &mut dense_arena)?
            };

            let wo_a = if tp_attn {
                GroupedExl3Gpu::load_range(
                    &nv,
                    &mut dense_arena,
                    &store,
                    &format!("{pfx}.attn.wo_a.slice"),
                    0,
                    cfg.o_groups / 2,
                )?
            } else {
                GroupedExl3Gpu::load(
                    &nv,
                    &mut dense_arena,
                    &store,
                    &format!("{pfx}.attn.wo_a.slice"),
                    cfg.o_groups,
                )?
            };
            let wo_b = if tp_attn {
                Exl3LinearGpu::load_slice_k(&nv, &mut dense_arena, &store, &format!("{pfx}.attn.wo_b"), 0)?
            } else {
                Exl3LinearGpu::load_maybe_q4(
                    &nv, &mut dense_arena, &store, &format!("{pfx}.attn.wo_b"),
                    q4_attn, &mut q4_scratch, stream_compute,
                )?
            };

            let is_kv_src = cfg.kv_source_layer_ids.contains(&l);
            let is_idx_src = cfg.index_source_layer_ids.contains(&l);

            let comp_wkv = if is_kv_src {
                Some(Exl3LinearGpu::load(
                    &nv,
                    &mut dense_arena,
                    &store,
                    &format!("{pfx}.attn.compressor.wkv"),
                )?)
            } else {
                None
            };
            let comp_wgate = if is_kv_src && ratio > 1 {
                Some(Exl3LinearGpu::load(
                    &nv,
                    &mut dense_arena,
                    &store,
                    &format!("{pfx}.attn.compressor.wgate"),
                )?)
            } else {
                None
            };
            let d_comp_norm = if is_kv_src {
                Some(upload_f32(&format!("{pfx}.attn.compressor.norm.weight"), &mut dense_arena)?)
            } else {
                None
            };
            // v8.6 Lazy CSA2 Indexer (`idx_wq_b` + `d_idx_proj`): loaded on first seq > index_topk (-60 MB VRAM!)
            let idx_wq_b = None;
            let d_idx_proj = None;
            let idx_wk = if is_idx_src && is_kv_src {
                Some(Exl3LinearGpu::load(
                    &nv,
                    &mut dense_arena,
                    &store,
                    &format!("{pfx}.attn.indexer.wk"),
                )?)
            } else {
                None
            };
            let d_idx_k_norm = if is_idx_src && is_kv_src {
                Some(upload_f32(&format!("{pfx}.attn.indexer.k_norm.weight"), &mut dense_arena)?)
            } else {
                None
            };

            let (d_gate_w, d_gate_s) = upload_q8_rowwise(
                &nv,
                &mut dense_arena,
                &store,
                &format!("{pfx}.ffn.gate.weight"),
                e_count,
                dim,
            )?;
            let (_, gate_bias) = store
                .read_as_f32(&format!("{pfx}.ffn.gate.bias"))
                .map_err(|e| BackendError::Shape(format!("{pfx}.ffn.gate.bias: {e}")))?;

            let shared_w1 = if tp_attn {
                Exl3LinearGpu::load_slice_n(&nv, &mut dense_arena, &store, &format!("{pfx}.ffn.shared_experts.w1"), 0)?
            } else {
                Exl3LinearGpu::load_maybe_q4(
                    &nv, &mut dense_arena, &store, &format!("{pfx}.ffn.shared_experts.w1"),
                    q4_head_shared, &mut q4_scratch, stream_compute,
                )?
            };
            let shared_w3 = if tp_attn {
                Exl3LinearGpu::load_slice_n(&nv, &mut dense_arena, &store, &format!("{pfx}.ffn.shared_experts.w3"), 0)?
            } else {
                Exl3LinearGpu::load_maybe_q4(
                    &nv, &mut dense_arena, &store, &format!("{pfx}.ffn.shared_experts.w3"),
                    q4_head_shared, &mut q4_scratch, stream_compute,
                )?
            };
            let shared_w2 = if tp_attn {
                Exl3LinearGpu::load_slice_k(&nv, &mut dense_arena, &store, &format!("{pfx}.ffn.shared_experts.w2"), 0)?
            } else {
                Exl3LinearGpu::load_maybe_q4(
                    &nv, &mut dense_arena, &store, &format!("{pfx}.ffn.shared_experts.w2"),
                    q4_head_shared, &mut q4_scratch, stream_compute,
                )?
            };

            let (engram_wkv, d_engram_qk) = if cfg.engram_layer_ids.contains(&l) {
                let ew = Exl3LinearGpu::load_maybe_q4(
                    &nv, &mut dense_arena, &store, &format!("{pfx}.engram.wkv"),
                    q4_head_shared, &mut q4_scratch, stream_compute,
                )?;
                let (_, qw) = store
                    .read_as_f32(&format!("{pfx}.engram.q_weight"))
                    .map_err(|e| BackendError::Shape(format!("{pfx}.engram.q_weight: {e}")))?;
                let (_, kw) = store
                    .read_as_f32(&format!("{pfx}.engram.k_weight"))
                    .map_err(|e| BackendError::Shape(format!("{pfx}.engram.k_weight: {e}")))?;
                let qk: Vec<f32> = qw.iter().zip(kw.iter()).map(|(&a, &b)| a * b).collect();
                let d_qk = dense_arena.upload(&nv.drv, &qk)?;
                (Some(ew), Some(d_qk))
            } else {
                (None, None)
            };

            let d_ring_kv = dense_arena.alloc(&nv.drv, ring_size * hd * 4)?;

            let max_comp_rows = if ratio > 0 { max_seq_len / ratio + 2 } else { 0 };
            let d_comp_kv = if is_kv_src {
                Some(dense_arena.alloc(&nv.drv, max_comp_rows * hd * 4)?)
            } else {
                None
            };
            let d_comp_idx_k = if is_kv_src && is_idx_src {
                Some(dense_arena.alloc(&nv.drv, max_comp_rows * cfg.index_head_dim * 4)?)
            } else {
                None
            };
            let comp_index_k_host = if is_kv_src && is_idx_src {
                vec![0.0f32; max_comp_rows * cfg.index_head_dim]
            } else {
                Vec::new()
            };

            let (d_comp_raw_kv, d_comp_raw_g, d_comp_pend_kv, d_comp_pend_g) =
                if is_kv_src && ratio > 1 {
                    let rk = dense_arena.alloc(&nv.drv, 9 * hd * 4)?;
                    let rg = dense_arena.alloc(&nv.drv, 9 * hd * 4)?;
                    let pk = dense_arena.alloc(&nv.drv, hd * 4)?;
                    let pg = dense_arena.alloc(&nv.drv, hd * 4)?;
                    (Some(rk), Some(rg), Some(pk), Some(pg))
                } else {
                    (None, None, None, None)
                };

            layers.push(Dsv41LayerGpu {
                _idx: l,
                ratio,
                is_idx_src,
                hc_attn,
                hc_ffn,
                d_attn_norm,
                d_ffn_norm,
                wq_a,
                d_q_norm,
                wq_b,
                wkv,
                d_kv_norm,
                d_sink,
                wo_a,
                wo_b,
                comp_wkv,
                comp_wgate,
                d_comp_norm,
                idx_wq_b,
                d_idx_proj,
                idx_wk,
                d_idx_k_norm,
                d_gate_w,
                d_gate_s,
                gate_bias,
                shared_w1,
                shared_w3,
                shared_w2,
                engram_wkv,
                d_engram_qk,
                d_ring_kv,
                d_comp_kv,
                d_comp_idx_k,
                comp_idx_k_synced_rows: 0,
                comp_index_k_host,
                d_comp_raw_kv,
                d_comp_raw_g,
                d_comp_pend_kv,
                d_comp_pend_g,
            });

            // Index all 384 routed experts on NVMe (only metadata!)
            for e in 0..e_count {
                let ep = format!("{pfx}.ffn.experts.{e}");
                let pnames = ["w1", "w3", "w2"];
                let mut tr_arr = Vec::with_capacity(3);
                let mut su_arr = Vec::with_capacity(3);
                let mut sv_arr = Vec::with_capacity(3);
                let mut blob_off = [[0usize; 3]; 3];
                let mut in_dims = [0u32; 3];
                let mut out_dims = [0u32; 3];
                let mut packed_u16s = [0u32; 3];
                let mut cur = 0usize;
                for (pi, pn) in pnames.iter().enumerate() {
                    let tm = store
                        .meta(&format!("{ep}.{pn}.trellis"))
                        .map_err(|err| BackendError::Shape(format!("{ep}.{pn}.trellis: {err}")))?
                        .clone();
                    let um = store
                        .meta(&format!("{ep}.{pn}.suh"))
                        .map_err(|err| BackendError::Shape(format!("{ep}.{pn}.suh: {err}")))?
                        .clone();
                    let vm = store
                        .meta(&format!("{ep}.{pn}.svh"))
                        .map_err(|err| BackendError::Shape(format!("{ep}.{pn}.svh: {err}")))?
                        .clone();
                    in_dims[pi] = (tm.shape[0] * 16) as u32;
                    out_dims[pi] = (tm.shape[1] * 16) as u32;
                    packed_u16s[pi] = tm.shape[2] as u32;
                    blob_off[pi][0] = cur;
                    cur = align64(cur + tm.byte_len);
                    blob_off[pi][1] = cur;
                    cur = align64(cur + um.byte_len);
                    blob_off[pi][2] = cur;
                    cur = align64(cur + vm.byte_len);
                    tr_arr.push(tm);
                    su_arr.push(um);
                    sv_arr.push(vm);
                }
                max_exp_blob = max_exp_blob.max(cur);
                expert_meta.push(RoutedExpertMeta::build(
                    tr_arr.try_into().unwrap(),
                    su_arr.try_into().unwrap(),
                    sv_arr.try_into().unwrap(),
                    blob_off,
                    in_dims,
                    out_dims,
                    packed_u16s,
                    cur,
                ));
            }
        }

        // Free reusable Q4_TC conversion scratch before sizing DSpark & Tier-0 VRAM expert pool!
        if q4_scratch.0 != 0 {
            nv.drv.free(q4_scratch.0);
        }

        // 3. Open optional Direct-NVMe Engram tables (190 GB on NVMe -> 0 bytes RAM/VRAM!)
        //    Verifies every shard file on disk is 100% complete before enabling (safe during background download!)
        let engram = if let Some(edir) = engram_dir {
            if edir.exists() {
                match DirectShardStore::open_dir(edir) {
                    Ok(es) if !es.entries.is_empty() => {
                        let mut weight_meta = Vec::new();
                        let mut scale_meta = Vec::new();
                        let mut ok = true;
                        for &lid in &cfg.engram_layer_ids {
                            let wk = format!("layers.{lid}.engram.embed.weight");
                            let sk = format!("layers.{lid}.engram.embed.scale");
                            match (es.meta(&wk), es.meta(&sk)) {
                                (Ok(wm), Ok(sm)) if es.is_complete(wm) && es.is_complete(sm) => {
                                    weight_meta.push(wm.clone());
                                    scale_meta.push(sm.clone());
                                }
                                (Ok(_), Ok(_)) => {
                                    eprintln!(
                                        "[cocoon-dsv41] Engram shard for layer {lid} is still incomplete on disk — running backbone-only!"
                                    );
                                    ok = false;
                                    break;
                                }
                                _ => {
                                    ok = false;
                                    break;
                                }
                            }
                        }
                        if ok && !weight_meta.is_empty() {
                            let row_w_bytes = weight_meta[0].shape.get(1).copied().unwrap_or(256);
                            let row_s_bytes = scale_meta[0].shape.get(1).copied().unwrap_or(8);
                            let mut mult_rows = vec![
                                DSV41_ENGRAM_MULT_L1.to_vec(),
                                DSV41_ENGRAM_MULT_L14.to_vec(),
                            ];
                            mult_rows.truncate(cfg.engram_layer_ids.len());
                            let hasher = EngramHasher::new(
                                cfg.engram_vocab_size,
                                cfg.engram_max_ngram_size,
                                cfg.engram_n_heads,
                                cfg.engram_pad_token_id,
                                engram_token_map,
                                mult_rows,
                            );
                            let es_arc = Arc::new(es);
                            let eng_threads = if cfg!(windows) { 8 } else { 24 };
                            let pool = EngramPool::new(Arc::clone(&es_arc), eng_threads);
                            Some(EngramNvme {
                                _store: es_arc,
                                pool,
                                hasher,
                                layer_ids: cfg.engram_layer_ids.clone(),
                                weight_meta,
                                scale_meta,
                                row_w_bytes,
                                row_s_bytes,
                            })
                        } else {
                            None
                        }
                    }
                    _ => None,
                }
            } else {
                None
            }
        } else {
            None
        };

        // 3b. Auto-load optional in-checkpoint DSpark (`mtp.0/1/2` + `markov_head` + `confidence_head`, ~0.35 GiB VRAM!)
        let dspark = if cfg.num_nextn_predict_layers > 0
            && store.meta("mtp.0.main_proj.trellis").is_ok()
        {
            let n_mtp = cfg.num_nextn_predict_layers;
            let mtp_e = cfg.dspark_n_routed_experts;
            let last_mtp = n_mtp - 1;
            let upload_f32_ds = |name: &str, arena: &mut VramBumpArena| -> Result<CuDevicePtr, BackendError> {
                let (_, v) = store
                    .read_as_f32(name)
                    .map_err(|e| BackendError::Shape(format!("{name}: {e}")))?;
                arena.upload(&nv.drv, &v)
            };
            let main_proj = Exl3LinearGpu::load(&nv, &mut dense_arena, &store, "mtp.0.main_proj")?;
            let d_main_norm = upload_f32_ds("mtp.0.main_norm.weight", &mut dense_arena)?;

            let mut blocks = Vec::with_capacity(n_mtp);
            let mut mtp_max_exp_blob = 0usize;
            for b in 0..n_mtp {
                let pfx = format!("mtp.{b}");
                let hc_attn = MhcParamsGpu::load(&nv, &mut dense_arena, &store, &pfx, "attn", 4 * dim)?;
                let hc_ffn = MhcParamsGpu::load(&nv, &mut dense_arena, &store, &pfx, "ffn", 4 * dim)?;
                let d_attn_norm = upload_f32_ds(&format!("{pfx}.attn_norm.weight"), &mut dense_arena)?;
                let d_ffn_norm = upload_f32_ds(&format!("{pfx}.ffn_norm.weight"), &mut dense_arena)?;
                let wq_a = Exl3LinearGpu::load(&nv, &mut dense_arena, &store, &format!("{pfx}.attn.wq_a"))?;
                let d_q_norm = upload_f32_ds(&format!("{pfx}.attn.q_norm.weight"), &mut dense_arena)?;
                let wq_b = Exl3LinearGpu::load(&nv, &mut dense_arena, &store, &format!("{pfx}.attn.wq_b"))?;
                let wkv = Exl3LinearGpu::load(&nv, &mut dense_arena, &store, &format!("{pfx}.attn.wkv"))?;
                let d_kv_norm = upload_f32_ds(&format!("{pfx}.attn.kv_norm.weight"), &mut dense_arena)?;
                let d_sink = upload_f32_ds(&format!("{pfx}.attn.attn_sink"), &mut dense_arena)?;
                let wo_a = GroupedExl3Gpu::load(
                    &nv,
                    &mut dense_arena,
                    &store,
                    &format!("{pfx}.attn.wo_a.slice"),
                    cfg.o_groups,
                )?;
                let wo_b = Exl3LinearGpu::load(&nv, &mut dense_arena, &store, &format!("{pfx}.attn.wo_b"))?;
                let (d_gate_w, d_gate_s) = upload_q8_rowwise(
                    &nv,
                    &mut dense_arena,
                    &store,
                    &format!("{pfx}.ffn.gate.weight"),
                    mtp_e,
                    dim,
                )?;
                let (_, gate_bias) = store
                    .read_as_f32(&format!("{pfx}.ffn.gate.bias"))
                    .map_err(|e| BackendError::Shape(format!("{pfx}.ffn.gate.bias: {e}")))?;
                let shared_w1 =
                    Exl3LinearGpu::load(&nv, &mut dense_arena, &store, &format!("{pfx}.ffn.shared_experts.w1"))?;
                let shared_w3 =
                    Exl3LinearGpu::load(&nv, &mut dense_arena, &store, &format!("{pfx}.ffn.shared_experts.w3"))?;
                let shared_w2 =
                    Exl3LinearGpu::load(&nv, &mut dense_arena, &store, &format!("{pfx}.ffn.shared_experts.w2"))?;
                let d_ring_kv = dense_arena.alloc(&nv.drv, ring_size * hd * 4)?;

                let mut b_exp_meta = Vec::with_capacity(mtp_e);
                for e in 0..mtp_e {
                    let ep = format!("{pfx}.ffn.experts.{e}");
                    let pnames = ["w1", "w3", "w2"];
                    let mut tr_arr = Vec::with_capacity(3);
                    let mut su_arr = Vec::with_capacity(3);
                    let mut sv_arr = Vec::with_capacity(3);
                    let mut blob_off = [[0usize; 3]; 3];
                    let mut in_dims = [0u32; 3];
                    let mut out_dims = [0u32; 3];
                    let mut packed_u16s = [0u32; 3];
                    let mut cur = 0usize;
                    for (pi, pn) in pnames.iter().enumerate() {
                        let tm = store
                            .meta(&format!("{ep}.{pn}.trellis"))
                            .map_err(|err| BackendError::Shape(format!("{ep}.{pn}.trellis: {err}")))?
                            .clone();
                        let um = store
                            .meta(&format!("{ep}.{pn}.suh"))
                            .map_err(|err| BackendError::Shape(format!("{ep}.{pn}.suh: {err}")))?
                            .clone();
                        let vm = store
                            .meta(&format!("{ep}.{pn}.svh"))
                            .map_err(|err| BackendError::Shape(format!("{ep}.{pn}.svh: {err}")))?
                            .clone();
                        in_dims[pi] = (tm.shape[0] * 16) as u32;
                        out_dims[pi] = (tm.shape[1] * 16) as u32;
                        packed_u16s[pi] = tm.shape[2] as u32;
                        blob_off[pi][0] = cur;
                        cur = align64(cur + tm.byte_len);
                        blob_off[pi][1] = cur;
                        cur = align64(cur + um.byte_len);
                        blob_off[pi][2] = cur;
                        cur = align64(cur + vm.byte_len);
                        tr_arr.push(tm);
                        su_arr.push(um);
                        sv_arr.push(vm);
                    }
                    mtp_max_exp_blob = mtp_max_exp_blob.max(cur);
                    b_exp_meta.push(RoutedExpertMeta::build(
                        tr_arr.try_into().unwrap(),
                        su_arr.try_into().unwrap(),
                        sv_arr.try_into().unwrap(),
                        blob_off,
                        in_dims,
                        out_dims,
                        packed_u16s,
                        cur,
                    ));
                }
                blocks.push(DsparkBlockGpu {
                    hc_attn,
                    hc_ffn,
                    d_attn_norm,
                    d_ffn_norm,
                    wq_a,
                    d_q_norm,
                    wq_b,
                    wkv,
                    d_kv_norm,
                    d_sink,
                    wo_a,
                    wo_b,
                    d_gate_w,
                    d_gate_s,
                    gate_bias,
                    shared_w1,
                    shared_w3,
                    shared_w2,
                    d_ring_kv,
                    expert_meta: b_exp_meta,
                });
            }

            let d_norm = upload_f32_ds(&format!("mtp.{last_mtp}.norm.weight"), &mut dense_arena)?;
            let markov_embed_meta = store
                .meta(&format!("mtp.{last_mtp}.markov_head.embed.weight"))
                .map_err(|e| BackendError::Shape(format!("markov_head.embed.weight: {e}")))?
                .clone();
            let mut markov_embed_ram = vec![0u8; markov_embed_meta.byte_len];
            store
                .read_meta_into(&markov_embed_meta, &mut markov_embed_ram)
                .map_err(|e| BackendError::Shape(format!("markov_head.embed load: {e}")))?;
            let (d_markov_head, d_markov_head_s) = upload_q8_rowwise(
                &nv,
                &mut dense_arena,
                &store,
                &format!("mtp.{last_mtp}.markov_head.head.weight"),
                cfg.vocab_size,
                cfg.dspark_markov_rank,
            )?;
            let (_, conf_proj) = store
                .read_as_f32(&format!("mtp.{last_mtp}.confidence_head.proj.weight"))
                .map_err(|e| BackendError::Shape(format!("confidence_head.proj.weight: {e}")))?;

            let d_taps = dense_arena.alloc(&nv.drv, 8 * 3 * dim * 4)?;
            let d_xc = dense_arena.alloc(&nv.drv, 8 * dim * 4)?;
            let d_markov_e = dense_arena.alloc(&nv.drv, cfg.dspark_markov_rank * 4)?;
            let d_markov_bias = dense_arena.alloc(&nv.drv, cfg.vocab_size * 4)?;
            let block_c_idx = [0i32, 1, 2, 3, 4, 5, 6, 7];
            let d_block_c_idx = dense_arena.upload(&nv.drv, &block_c_idx)?;

            // Pre-read noise token embedding once from disk
            let mut noise_raw = vec![0u8; dim * 2];
            let noise_off = (cfg.dspark_noise_token_id as u64) * (dim as u64) * 2;
            store
                .read_meta_slice_into(&embed_meta, noise_off, &mut noise_raw)
                .map_err(|e| BackendError::Device(format!("dspark noise embed read: {e}")))?;
            let mut noise_embed_host = vec![0.0f32; dim];
            for d in 0..dim {
                noise_embed_host[d] =
                    bf16_to_f32(u16::from_le_bytes([noise_raw[2 * d], noise_raw[2 * d + 1]]));
            }
            let total_vram_pre = nv.capabilities().total_memory_bytes as usize;
            let ram_cache_cap = if total_vram_pre < 15 * 1024 * 1024 * 1024usize {
                (n_mtp * mtp_e).min(96).max(1)
            } else {
                (n_mtp * mtp_e).min(128).max(1)
            };
            let ds_vram_per_block = std::env::var("COCOON_DSPARK_VRAM_SLOTS")
                .ok()
                .and_then(|s| s.parse::<usize>().ok())
                .map(|v| v.min(mtp_e))
                .unwrap_or_else(|| {
                    if total_vram_pre >= 90 * 1024 * 1024 * 1024usize {
                        64usize.min(mtp_e)
                    } else if total_vram_pre >= 45 * 1024 * 1024 * 1024usize {
                        32usize.min(mtp_e)
                    } else if total_vram_pre >= 15 * 1024 * 1024 * 1024usize {
                        16usize.min(mtp_e)
                    } else if q4_dense >= 2 {
                        6usize.min(mtp_e)
                    } else if q4_dense >= 1 {
                        4usize.min(mtp_e)
                    } else {
                        3usize.min(mtp_e)
                    }
                });
            let ds_vram_total = ds_vram_per_block * n_mtp;
            let ds_slot_stride = (mtp_max_exp_blob.max(64) + 255) & !255;
            // v9.1 Zero-Slack DSpark Packing: shrink DSpark DMA ring 4 -> 2 (-33.8 MiB) and pack ALL
            // DSpark DMA + Tier-0 slots straight into `dense_arena` (fills 128 MiB slab holes first!).
            let ds_ring_n = 2usize;
            let d_ds_vram_slab = 0u64;
            let mut ds_dma_ring = Vec::with_capacity(ds_ring_n);
            for _ in 0..ds_ring_n {
                let d_base = dense_arena.alloc(&nv.drv, ds_slot_stride)?;
                ds_dma_ring.push(DmaRingSlot {
                    gpu: GpuExpertSlot {
                        d_base,
                        compute_done_ev: nv.drv.create_fast_event()?,
                        has_compute: false,
                    },
                    pinned: nv.alloc_pinned(mtp_max_exp_blob.max(64))?,
                    dma_done_ev: nv.drv.create_fast_event()?,
                    dma_in_flight: false,
                });
            }
            let mut ds_vram_lru = Vec::with_capacity(ds_vram_total);
            for _ in 0..ds_vram_total {
                let d_base = dense_arena.alloc(&nv.drv, ds_slot_stride)?;
                ds_vram_lru.push(VramLruEntry {
                    gpu: GpuExpertSlot {
                        d_base,
                        compute_done_ev: nv.drv.create_fast_event()?,
                        has_compute: false,
                    },
                    key: None,
                    last_tick: 0,
                });
            }

            Some(DsparkGpu {
                main_proj,
                d_main_norm,
                blocks,
                d_norm,
                markov_embed_ram,
                d_markov_head,
                d_markov_head_s,
                conf_proj,
                d_taps,
                d_xc,
                d_markov_e,
                d_markov_bias,
                d_block_c_idx,
                noise_embed_host,
                dma_ring: ds_dma_ring,
                d_vram_slab: d_ds_vram_slab,
                vram_slots_per_block: ds_vram_per_block,
                vram_lru: ds_vram_lru,
                vram_map: HashMap::with_capacity(ds_vram_total * 2),
                vram_bits: vec![[0u64; 2]; n_mtp],
                expert_freq: vec![0u32; n_mtp * mtp_e],
                cartridge_freq: vec![0u32; n_mtp * mtp_e],
                tick: 0,
                ram_cache: HashMap::with_capacity(ram_cache_cap * 2),
                ram_last_tick: HashMap::with_capacity(ram_cache_cap * 2),
                ram_bits: vec![[0u64; 2]; n_mtp],
                ram_cache_cap,
                absorbed: 0,
                attn_graphs: vec![None; n_mtp],
                shared_graphs: vec![None; n_mtp],
            })
        } else {
            None
        };

        // 4. Batched M<=8 scratch buffers + 96B Display-List Step UBO (packed in `dense_arena`!)
        let kmax = 8usize;
        let max_in = 15360usize.max(3 * dim).max(8192).max(cfg.engram_head_dim * 24);
        let max_out = cfg.vocab_size.max(cfg.num_attention_heads * hd).max(40960);
        let grp_max_rows = 48usize;
        let grp_scratch_bytes = grp_max_rows * (3 * dim + 3 * inter) * 4;
        let y_rot_bytes = (kmax * max_out * 4).max(grp_scratch_bytes);
        let slice_in = (cfg.num_attention_heads / cfg.o_groups) * hd;
        let d_h_a = dense_arena.alloc(&nv.drv, kmax * 4 * dim * 4)?;
        let d_h_b = dense_arena.alloc(&nv.drv, kmax * 4 * dim * 4)?;
        let d_x = dense_arena.alloc(&nv.drv, kmax * dim * 4)?;
        let d_x_rot = dense_arena.alloc(&nv.drv, kmax * max_in * 4)?;
        let d_y_rot = dense_arena.alloc(&nv.drv, y_rot_bytes)?;
        let d_qa = dense_arena.alloc(&nv.drv, kmax * cfg.q_lora_rank * 4)?;
        let d_q = dense_arena.alloc(&nv.drv, kmax * cfg.num_attention_heads * hd * 4)?;
        let d_kv = dense_arena.alloc(&nv.drv, kmax * hd * 4)?;
        let d_attn_o = dense_arena.alloc(&nv.drv, kmax * cfg.num_attention_heads * hd * 4)?;
        let d_wo_slice_in = dense_arena.alloc(&nv.drv, cfg.o_groups * kmax * slice_in * 4)?;
        let d_wo_slice_out = dense_arena.alloc(&nv.drv, cfg.o_groups * kmax * cfg.o_lora_rank * 4)?;
        let d_wo_u = dense_arena.alloc(&nv.drv, kmax * cfg.o_groups * cfg.o_lora_rank * 4)?;
        let d_sub_y = dense_arena.alloc(&nv.drv, kmax * dim * 4)?;
        let d_gate = dense_arena.alloc(&nv.drv, kmax * inter * 4)?;
        let d_up = dense_arena.alloc(&nv.drv, kmax * inter * 4)?;
        let d_router = dense_arena.alloc(&nv.drv, 3 * kmax * e_count.max(cfg.dspark_n_routed_experts) * 4)?;
        let d_hc_mix = dense_arena.alloc(&nv.drv, kmax * 24 * 4)?;
        let d_hc_pre_a = dense_arena.alloc(&nv.drv, kmax * 4 * 4)?;
        let d_hc_pre_b = dense_arena.alloc(&nv.drv, kmax * 4 * 4)?;
        let d_hc_post = dense_arena.alloc(&nv.drv, kmax * 4 * 4)?;
        let d_hc_comb = dense_arena.alloc(&nv.drv, kmax * 16 * 4)?;
        let d_comp_lat = dense_arena.alloc(&nv.drv, kmax * hd * 4)?;
        let d_idx_q = dense_arena.alloc(&nv.drv, kmax * cfg.index_n_heads * cfg.index_head_dim * 4)?;
        let d_idx_w = dense_arena.alloc(&nv.drv, kmax * cfg.index_n_heads * 4)?;
        let d_idx_k = dense_arena.alloc(&nv.drv, kmax * cfg.index_head_dim * 4)?;
        let d_idx_scores = dense_arena.alloc(&nv.drv, kmax * (max_seq_len + 4) * 4)?;
        let d_c_idx = dense_arena.alloc(&nv.drv, kmax * cfg.index_topk * 4)?;
        let grp_desc_ring_n = 64usize;
        let grp_desc_bytes_each = grp_max_rows * std::mem::size_of::<GroupedExpertDesc>();
        let d_grp_desc = dense_arena.alloc(&nv.drv, grp_desc_ring_n * grp_desc_bytes_each)?;
        let grp_desc_pinned = nv.alloc_pinned(grp_desc_ring_n * grp_desc_bytes_each)?;
        let grp_ranks_bytes_each = grp_max_rows * 4;
        let d_grp_ranks = dense_arena.alloc(&nv.drv, grp_desc_ring_n * grp_ranks_bytes_each)?;
        let grp_ranks_pinned = nv.alloc_pinned(grp_desc_ring_n * grp_ranks_bytes_each)?;
        let d_moe_slots = dense_arena.alloc(&nv.drv, kmax * 8 * dim * 4)?;
        let d_routed_sum = dense_arena.alloc(&nv.drv, kmax * dim * 4)?;
        let iota_vec: Vec<i32> = (0..cfg.index_topk as i32).collect();
        let d_iota_idx = dense_arena.upload(&nv.drv, &iota_vec)?;
        let mut pre_init_vec = vec![0.0f32; kmax * 4];
        for m in 0..kmax {
            pre_init_vec[m * 4] = 1.0;
        }
        let d_pre_init = dense_arena.upload(&nv.drv, &pre_init_vec)?;
        let d_eng_in = dense_arena.alloc(&nv.drv, kmax * 24 * cfg.engram_head_dim * 4)?;
        let d_eng_kv = dense_arena.alloc(&nv.drv, kmax * 5 * dim * 4)?;
        let d_logits = dense_arena.alloc(&nv.drv, kmax * cfg.vocab_size * 4)?;
        let d_argmax_val = dense_arena.alloc(&nv.drv, kmax * 64 * 4)?;
        let d_argmax_idx = dense_arena.alloc(&nv.drv, kmax * 64 * 4)?;
        let d_step_ubo = dense_arena.alloc(&nv.drv, 24 * 4)?;
        let d_ep_recv = dense_arena.alloc(&nv.drv, kmax * 8 * dim * 4)?;
        let ep_x_pinned = nv.alloc_pinned(kmax * dim * 4)?;
        let ep_y_pinned = nv.alloc_pinned(kmax * 8 * dim * 4)?;
        let ep_qa_pinned = nv.alloc_pinned(kmax * cfg.q_lora_rank * 4)?;
        let ep_kv_pinned = nv.alloc_pinned(kmax * hd * 4)?;
        let ep_comp_pinned = nv.alloc_pinned(kmax * hd * 4)?;
        let ep_cidx_pinned = nv.alloc_pinned(kmax * cfg.index_topk * 4)?;
        let argmax_val_pinned = nv.alloc_pinned(kmax * 64 * 4)?;
        let argmax_idx_pinned = nv.alloc_pinned(kmax * 64 * 4)?;
        let mut vram_bytes = dense_arena.reserved_bytes();

        // 5. v9.1 Zero-Slack Amiga Chip-RAM Diet: 6-slot Async Pinned PCIe Staging Ring (4 RAM + 2 NVMe, -25.4 MiB!)
        //    + Reclaim EVERY 12.69 MiB slot fitting inside `dense_arena`'s existing 128 MiB slab tail slack!
        let ring_n = 6usize;
        let vram_slot_stride = (max_exp_blob.max(64) + 255) & !255;
        let max_reclaim = ring_n
            + if vram_expert_slots > 0 {
                vram_expert_slots
            } else {
                l_count * e_count
            };
        let mut reclaimed_ptrs: Vec<CuDevicePtr> = Vec::new();
        while reclaimed_ptrs.len() < max_reclaim {
            if let Some(ptr) = dense_arena.try_alloc_existing(vram_slot_stride) {
                reclaimed_ptrs.push(ptr);
            } else {
                break;
            }
        }
        let ring_extra_slots = ring_n.saturating_sub(reclaimed_ptrs.len());
        let ring_vram_bytes = ring_extra_slots * vram_slot_stride;
        let reclaimed_for_vram = reclaimed_ptrs.len().saturating_sub(ring_n);

        let total_vram = nv.capabilities().total_memory_bytes as usize;
        let unified_mode =
            nv.is_integrated || std::env::var("COCOON_UNIFIED").ok().as_deref() == Some("1");
        let live_free_vram = {
            let cu_free = nv.drv.mem_get_info().ok().map(|(f, _)| f);
            // On Linux Unified Memory (DGX Spark GB10), `cuMemGetInfo_v2()` treats reclaimable
            // OS page cache (`buff/cache`) as "used", silently losing 15-40 GiB of VRAM slots on
            // consecutive runs! Parse `/proc/meminfo` `MemAvailable:` so we always see true free RAM.
            #[cfg(target_os = "linux")]
            let sys_avail: Option<usize> = if unified_mode {
                std::fs::read_to_string("/proc/meminfo").ok().and_then(|txt| {
                    txt.lines().find_map(|ln| {
                        let rest = ln.strip_prefix("MemAvailable:")?;
                        let kb: usize = rest.split_whitespace().next()?.parse().ok()?;
                        Some(kb * 1024)
                    })
                })
            } else {
                None
            };
            #[cfg(not(target_os = "linux"))]
            let sys_avail: Option<usize> = None;
            match (cu_free, sys_avail) {
                (Some(cf), Some(sa)) => Some(cf.max(sa)),
                (Some(cf), None) => Some(cf),
                (None, Some(sa)) => Some(sa),
                (None, None) => None,
            }
        };
        // v8.7 Hybrid-Arena Physical-Delta Auto-Sizing: when initial `cuMemGetInfo_v2` shows >= 85%
        // of VRAM free (dedicated compute dGPU / iGPU drives display — RTX 5070 Laptop has 7,891 / 8,151 MiB
        // free = 96.8%!), size Tier-0 VRAM slots directly from measured physical delta (`init_free - live_free`)
        // with a verified zero-paging `560 MiB` (env `COCOON_VRAM_HEADROOM_MIB`) physical GDDR7 safety reserve!
        let win_clean_dgpu = cfg!(windows)
            && !unified_mode
            && init_free_vram
                .map(|f| f >= (total_vram as f64 * 0.85) as usize)
                .unwrap_or(false);
        let custom_headroom_bytes = std::env::var("COCOON_VRAM_HEADROOM_MIB")
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
            .map(|mib| mib * 1024 * 1024);
        let safe_ceiling = if unified_mode {
            let os_keep = if total_vram > 64 * 1024 * 1024 * 1024usize {
                14 * 1024 * 1024 * 1024usize
            } else {
                4 * 1024 * 1024 * 1024usize
            };
            total_vram
                .saturating_sub(os_keep)
                .min((total_vram as f64 * 0.88) as usize)
        } else {
            let vram_headroom = custom_headroom_bytes.unwrap_or_else(|| {
                if cfg!(windows) {
                    if win_clean_dgpu && total_vram <= 12 * 1024 * 1024 * 1024usize {
                        560 * 1024 * 1024usize
                    } else if total_vram > 12 * 1024 * 1024 * 1024usize {
                        1536 * 1024 * 1024usize
                    } else {
                        1024 * 1024 * 1024usize
                    }
                } else {
                    640 * 1024 * 1024usize
                }
            });
            let pct_cap = if custom_headroom_bytes.is_some() || win_clean_dgpu {
                0.975
            } else {
                0.93
            };
            total_vram
                .saturating_sub(vram_headroom)
                .min((total_vram as f64 * pct_cap) as usize)
        };
        let avail_by_total = safe_ceiling.saturating_sub(vram_bytes + ring_vram_bytes);
        // On Linux, Unified Memory, and clean Windows dGPU (iGPU-display), respect live `cuMemGetInfo_v2()`!
        let avail_by_free = if unified_mode || !cfg!(windows) {
            match live_free_vram {
                Some(free_vram) => {
                    let free_keep = custom_headroom_bytes.unwrap_or_else(|| {
                        if unified_mode {
                            if total_vram > 64 * 1024 * 1024 * 1024usize {
                                10 * 1024 * 1024 * 1024usize
                            } else {
                                2 * 1024 * 1024 * 1024usize
                            }
                        } else {
                            512 * 1024 * 1024usize
                        }
                    });
                    free_vram.saturating_sub(free_keep + ring_vram_bytes)
                }
                None => avail_by_total,
            }
        } else if win_clean_dgpu {
            match (init_free_vram, live_free_vram) {
                (Some(init_f), Some(live_f)) => {
                    let phys_keep = custom_headroom_bytes.unwrap_or(560 * 1024 * 1024usize);
                    let phys_used = init_f.saturating_sub(live_f);
                    let phys_avail = init_f.saturating_sub(phys_used + ring_vram_bytes + phys_keep);
                    phys_avail
                }
                _ => avail_by_total,
            }
        } else {
            avail_by_total
        };
        let auto_vram_slots = if vram_expert_slots > 0 {
            vram_expert_slots
        } else if win_clean_dgpu {
            reclaimed_for_vram + avail_by_free.max(avail_by_total) / vram_slot_stride
        } else {
            reclaimed_for_vram + avail_by_total.min(avail_by_free) / vram_slot_stride
        };
        // Zero-waste per-layer VRAM slot partitioning: distribute remainder slots across layers `0..rem`!
        let base_per_layer = auto_vram_slots / l_count.max(1);
        let rem_slots = auto_vram_slots % l_count.max(1);
        let mut vram_layer_offsets = Vec::with_capacity(l_count + 1);
        let mut off_acc = 0usize;
        vram_layer_offsets.push(0);
        for l in 0..l_count {
            off_acc += base_per_layer + usize::from(l < rem_slots);
            vram_layer_offsets.push(off_acc);
        }
        let actual_vram_slots = off_acc;
        let total_slots_needed = ring_n + actual_vram_slots;
        let new_slab_slots = total_slots_needed.saturating_sub(reclaimed_ptrs.len());
        let total_slab_bytes = new_slab_slots * vram_slot_stride;
        let d_vram_slab = if total_slab_bytes > 0 {
            let p = nv.drv.alloc(total_slab_bytes)?;
            vram_bytes += total_slab_bytes;
            p
        } else {
            0u64
        };
        let mut all_slot_ptrs = Vec::with_capacity(total_slots_needed);
        for &p in reclaimed_ptrs.iter().take(total_slots_needed) {
            all_slot_ptrs.push(p);
        }
        for i in 0..new_slab_slots {
            all_slot_ptrs.push(d_vram_slab + (i * vram_slot_stride) as u64);
        }

        let mut dma_ring = Vec::with_capacity(ring_n);
        for i in 0..ring_n {
            dma_ring.push(DmaRingSlot {
                gpu: GpuExpertSlot {
                    d_base: all_slot_ptrs[i],
                    compute_done_ev: nv.drv.create_fast_event()?,
                    has_compute: false,
                },
                pinned: nv.alloc_pinned(max_exp_blob)?,
                dma_done_ev: nv.drv.create_fast_event()?,
                dma_in_flight: false,
            });
        }
        let mut vram_lru = Vec::with_capacity(actual_vram_slots);
        for i in 0..actual_vram_slots {
            vram_lru.push(VramLruEntry {
                gpu: GpuExpertSlot {
                    d_base: all_slot_ptrs[ring_n + i],
                    compute_done_ev: nv.drv.create_fast_event()?,
                    has_compute: false,
                },
                key: None,
                last_tick: 0,
            });
        }

        // 6. Tier-1 Host RAM LFU Expert Cache (automatically 0 in Unified Memory mode — 0 redundant LPDDR5X copies!)
        let effective_ram_slots = if unified_mode { 0 } else { ram_expert_slots };
        let ram_slots_per_layer = effective_ram_slots / l_count.max(1);
        let actual_ram_slots = ram_slots_per_layer * l_count;
        let ram_slot_stride = align4k(max_exp_blob.max(64));
        let pin_budget_gib: f64 = std::env::var("COCOON_PIN_RAM_GIB")
            .ok()
            .and_then(|s| s.parse::<f64>().ok())
            .unwrap_or(24.0)
            .max(0.0);
        let pin_budget_bytes = (pin_budget_gib * 1024.0 * 1024.0 * 1024.0) as usize;
        let mut ram_slabs = Vec::with_capacity(if ram_slots_per_layer > 0 { l_count } else { 0 });
        let mut pinned_ram_bytes = 0usize;
        let mut pinned_layers = 0usize;
        if ram_slots_per_layer > 0 {
            let slab_bytes = ram_slots_per_layer * ram_slot_stride;
            for _ in 0..l_count {
                let mut slab = AlignedHostSlab::alloc(slab_bytes)?;
                if pinned_ram_bytes + slab_bytes <= pin_budget_bytes && slab.try_register(&nv.drv) {
                    pinned_ram_bytes += slab_bytes;
                    pinned_layers += 1;
                }
                ram_slabs.push(slab);
            }
        }
        let mut ram_lru = Vec::with_capacity(actual_ram_slots);
        for _ in 0..actual_ram_slots {
            ram_lru.push(RamLruEntry {
                key: None,
                last_tick: 0,
            });
        }

        // 6b. Quad-buffered 4x4 Zero-Copy Pinned Slabs for 2-Layer-Ahead PredA2 (0 bank collisions!)
        let mut prefetch_slabs = Vec::with_capacity(16);
        let mut prefetch_dma_ev = Vec::with_capacity(16);
        for _ in 0..16 {
            let mut slab = AlignedHostSlab::alloc(ram_slot_stride)?;
            let _ = slab.try_register(&nv.drv);
            prefetch_slabs.push(slab);
            prefetch_dma_ev.push(nv.drv.create_fast_event()?);
        }

        nv.drv.synchronize()?;
        let post_free_vram = nv.drv.mem_get_info().ok().map(|(f, _)| f);
        let phys_delta_gib = match (init_free_vram, post_free_vram) {
            (Some(i), Some(p)) => (i.saturating_sub(p)) as f64 / (1024.0 * 1024.0 * 1024.0),
            _ => vram_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
        };
        let attn_graphs: Vec<[Option<CuGraphExec>; 9]> = (0..l_count).map(|_| [None; 9]).collect();
        let shared_graphs: Vec<[Option<CuGraphExec>; 9]> = (0..l_count).map(|_| [None; 9]).collect();

        // Shrink post-boot lazy slab size (128 -> 16 MiB) so lazy CSA2 `idx_wq_b` loads on 8 GB VRAM
        // never grab a giant 128 MiB WDDM slab when context first crosses `seq > 512`!
        dense_arena.chunk_bytes = 16 * 1024 * 1024;
        let mut engine = Self {
            nv,
            cfg,
            store,
            nvme_pool,
            embed_meta,
            embed_cache: HashMap::with_capacity(1024),
            engram,
            dspark,
            max_seq_len,
            seq_len: 0,
            ring_size,
            vram_allocated_bytes: vram_bytes,
            host_tokens: Vec::new(),
            ring_high_water: 0,
            ds_ring_high_water: 0,
            kv_policy_tag: None,
            kv_policy_valid: false,
            kv_prefill_valid_len: 0,
            ring_ckpt: None,
            stream_compute,
            stream_dma,
            stream_dtoh,
            router_done_ev,
            router_pinned,
            h_init_pinned,
            eng_pinned,
            argmax_val_pinned,
            argmax_idx_pinned,
            step_ubo_pinned,
            grp_desc_pinned,
            d_grp_desc,
            grp_ranks_pinned,
            d_grp_ranks,
            grp_desc_slot: 0,
            d_moe_slots,
            d_routed_sum,
            d_idx_scores,
            grp_max_rows,
            dense_arena,
            env,
            d_step_ubo,
            attn_graphs,
            shared_graphs,
            d_final_norm,
            head,
            d_rope_plain_cos,
            d_rope_plain_sin,
            d_rope_comp_cos,
            d_rope_comp_sin,
            layers,
            expert_meta,
            expert_freq: vec![0u32; l_count * e_count],
            cartridge_freq: vec![0u32; l_count * e_count],
            tick: 0,
            d_vram_slab,
            vram_layer_offsets,
            vram_lru,
            vram_map: HashMap::with_capacity(actual_vram_slots * 2),
            vram_bits: vec![[0u64; 6]; l_count],
            ram_slots_per_layer,
            ram_slot_stride,
            ram_slabs,
            ram_lru,
            ram_map: HashMap::with_capacity(actual_ram_slots * 2),
            ram_bits: vec![[0u64; 6]; l_count],
            standby_bits: vec![[0u64; 6]; l_count],
            dma_ring,
            prefetch_slabs,
            prefetch_dma_ev,
            prefetch_dma_in_flight: [false; 16],
            prefetch_slab_busy: 0,
            d_h_a,
            d_h_b,
            d_x,
            d_x_rot,
            d_y_rot,
            d_qa,
            d_q,
            d_kv,
            d_attn_o,
            d_wo_slice_in,
            d_wo_slice_out,
            d_wo_u,
            d_sub_y,
            d_gate,
            d_up,
            d_router,
            d_hc_mix,
            d_hc_pre_a,
            d_hc_pre_b,
            d_hc_post,
            d_hc_comb,
            d_comp_lat,
            d_idx_q,
            d_idx_w,
            d_idx_k,
            d_c_idx,
            d_iota_idx,
            d_pre_init,
            d_eng_in,
            d_eng_kv,
            d_logits,
            d_argmax_val,
            d_argmax_idx,
            prof_on: std::env::var("COCOON_PROFILE").ok().as_deref() == Some("1"),
            prof_engram_us: 0,
            prof_attn_q_us: 0,
            prof_router_sync_us: 0,
            prof_route_cpu_us: 0,
            prof_vram_ram_q_us: 0,
            prof_nvme_wait_us: 0,
            prof_pf_wait_us: 0,
            prof_urgent_wait_us: 0,
            prof_admit_us: 0,
            prof_head_sync_us: 0,
            prof_dspark_us: 0,
            prof_nvme_1_cnt: 0,
            prof_nvme_2_cnt: 0,
            prof_nvme_3p_cnt: 0,
            prof_pf_sent: 0,
            prof_pf_hits: 0,
            prof_pred_dma_sent: 0,
            prof_pred_dma_hits: 0,
            prof_ep_rdma_us: 0,
            prof_tp_attn_us: 0,
            #[cfg(feature = "enterprise")]
            ep_peers: Vec::new(),
            ep_split: 0,
            tp_attn,
            attn_pre_ev,
            d_ep_recv,
            ep_x_pinned,
            ep_y_pinned,
            ep_qa_pinned,
            ep_kv_pinned,
            ep_comp_pinned,
            ep_cidx_pinned,
        };

        let graph_info = if engine.env.use_graphs && engine.nv.drv.graphs_supported() {
            let tg = Instant::now();
            let ng = engine.warm_cuda_graphs()?;
            format!("ON (warmed {} in {:.0}ms)", ng, tg.elapsed().as_secs_f64() * 1000.0)
        } else {
            "OFF".to_string()
        };

        println!(
            "[cocoon-dsv41] Booted DeepSeek-V4.1-Flash-1017 in {:.2}s | VRAM: {:.2} GiB (phys {:.2} / {:.2} GiB, arena {} slabs, Q4_TC=L{}){} | L={} E={} (top-{}) | Tier-0 VRAM: {} slots ({}-{}/L) | Tier-1 RAM: {} slots ({}/L, {:.2} GiB, {:.2} GiB zero-copy DMA {}/{}L) | DSpark MTP: {} | Engram NVMe: {} | Graphs: {}",
            t0.elapsed().as_secs_f64(),
            vram_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
            phys_delta_gib,
            total_vram as f64 / (1024.0 * 1024.0 * 1024.0),
            engine.dense_arena.slabs.len(),
            q4_dense,
            if unified_mode { " [UNIFIED ZERO-COPY]" } else { "" },
            l_count,
            e_count,
            engine.cfg.num_experts_per_tok,
            actual_vram_slots,
            base_per_layer,
            base_per_layer + usize::from(rem_slots > 0),
            actual_ram_slots,
            ram_slots_per_layer,
            (actual_ram_slots * ram_slot_stride) as f64 / (1024.0 * 1024.0 * 1024.0),
            pinned_ram_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
            pinned_layers,
            l_count,
            if let Some(ref ds) = engine.dspark { format!("ACTIVE ({} blocks, block={}, vram={})", ds.blocks.len(), engine.cfg.dspark_block_size, ds.vram_lru.len()) } else { "NONE".into() },
            if engine.engram.is_some() { "ACTIVE (190 GB direct-NVMe)" } else { "SKIPPED (backbone-only)" },
            graph_info
        );

        Ok(engine)
    }

    /// v8.7 Boot-time Display-List CUDA Graph Pre-Capture: instantiates `attn_graphs` + `shared_graphs`
    /// for decode batch sizes `n = 1..=6` (and all 3 DSpark blocks) ONCE at boot, eliminating ~220 ms
    /// of lazy `cuGraphInstantiate` stalls during Turn 1 decode!
    fn warm_cuda_graphs(&mut self) -> Result<usize, BackendError> {
        let mut count = 0usize;
        let l_count = self.layers.len();
        let pf_enabled = self.env.pf_max_override.unwrap_or(1) > 0;
        let pred_dma_enabled = self.env.pred_dma_max > 0;
        let pf_la2 = pf_enabled && self.env.pf_lookahead >= 2;
        let mut active_kv_src: Option<usize> = None;
        for l in 0..l_count {
            let ratio = self.layers[l].ratio;
            if self.layers[l].comp_wkv.is_some() {
                active_kv_src = Some(l);
            }
            let (d_cos, d_sin) = if ratio > 0 {
                (self.d_rope_comp_cos, self.d_rope_comp_sin)
            } else {
                (self.d_rope_plain_cos, self.d_rope_plain_sin)
            };
            let comp_ptr = if ratio > 0 {
                active_kv_src
                    .and_then(|s| self.layers[s].d_comp_kv)
                    .unwrap_or(self.layers[l].d_ring_kv)
            } else {
                self.layers[l].d_ring_kv
            };
            let ubo_ncomp_off: u32 = match ratio {
                1 => 4,
                2 => 36,
                _ => 0,
            };
            let has_pred1 = (pf_enabled || pred_dma_enabled) && l + 1 < l_count;
            let has_pred2 = pf_la2 && l + 2 < l_count;
            let can_attn = !self.tp_attn
                && self.layers[l].comp_wkv.is_none()
                && (ratio == 0 || ratio == 1 || ratio == 2);
            let max_verify_n = (self.cfg.dspark_block_size + 1).clamp(6, 8);
            for n in 1..=max_verify_n {
                if can_attn && self.attn_graphs[l][n].is_none() {
                    self.nv.drv.begin_capture(self.stream_compute)?;
                    let cap_res = self.launch_layer_attn_to_router(
                        l,
                        n,
                        d_cos,
                        d_sin,
                        self.d_step_ubo,
                        0,
                        comp_ptr,
                        self.d_iota_idx,
                        0,
                        &[0; 8],
                        ubo_ncomp_off,
                        has_pred1,
                        has_pred2,
                    );
                    let graph = self.nv.drv.end_capture(self.stream_compute)?;
                    if let Err(e) = cap_res {
                        self.nv.drv.destroy_graph(graph);
                        return Err(e);
                    }
                    let exec = self.nv.drv.instantiate_graph(graph)?;
                    self.nv.drv.destroy_graph(graph);
                    self.attn_graphs[l][n] = Some(exec);
                    count += 1;
                }
                if self.shared_graphs[l][n].is_none() {
                    self.nv.drv.begin_capture(self.stream_compute)?;
                    let cap_res = self.launch_shared_expert(
                        &self.layers[l].shared_w1,
                        &self.layers[l].shared_w3,
                        &self.layers[l].shared_w2,
                        n,
                    );
                    let graph = self.nv.drv.end_capture(self.stream_compute)?;
                    if let Err(e) = cap_res {
                        self.nv.drv.destroy_graph(graph);
                        return Err(e);
                    }
                    let exec = self.nv.drv.instantiate_graph(graph)?;
                    self.nv.drv.destroy_graph(graph);
                    self.shared_graphs[l][n] = Some(exec);
                    count += 1;
                }
            }
        }
        if let Some(mut ds) = self.dspark.take() {
            let ds_n = self.cfg.dspark_block_size.min(8);
            let res = (|| -> Result<(), BackendError> {
                for b_idx in 0..ds.blocks.len() {
                    if ds.attn_graphs[b_idx].is_none() {
                        self.nv.drv.begin_capture(self.stream_compute)?;
                        let cap_res = self.launch_ds_attn_to_router(
                            &ds.blocks[b_idx],
                            ds.d_block_c_idx,
                            self.d_step_ubo,
                            0,
                            ds_n,
                        );
                        let graph = self.nv.drv.end_capture(self.stream_compute)?;
                        if let Err(e) = cap_res {
                            self.nv.drv.destroy_graph(graph);
                            return Err(e);
                        }
                        let exec = self.nv.drv.instantiate_graph(graph)?;
                        self.nv.drv.destroy_graph(graph);
                        ds.attn_graphs[b_idx] = Some(exec);
                        count += 1;
                    }
                    if ds.shared_graphs[b_idx].is_none() {
                        self.nv.drv.begin_capture(self.stream_compute)?;
                        let cap_res = self.launch_shared_expert(
                            &ds.blocks[b_idx].shared_w1,
                            &ds.blocks[b_idx].shared_w3,
                            &ds.blocks[b_idx].shared_w2,
                            ds_n,
                        );
                        let graph = self.nv.drv.end_capture(self.stream_compute)?;
                        if let Err(e) = cap_res {
                            self.nv.drv.destroy_graph(graph);
                            return Err(e);
                        }
                        let exec = self.nv.drv.instantiate_graph(graph)?;
                        self.nv.drv.destroy_graph(graph);
                        ds.shared_graphs[b_idx] = Some(exec);
                        count += 1;
                    }
                }
                Ok(())
            })();
            self.dspark = Some(ds);
            res?;
        }
        Ok(count)
    }

    /// v8.1 Battery-Backed SRAM Save Cartridge (`~61 KB` `.cmap` v2): persist main + DSpark expert heat-maps!
    pub fn save_cartridge(&self, path: &Path) -> Result<(), BackendError> {
        let l_count = self.cfg.num_hidden_layers as u32;
        let e_count = self.cfg.n_routed_experts as u32;
        let (ds_blocks, ds_e, ds_freqs): (u32, u32, &[u32]) = if let Some(ref ds) = self.dspark {
            (
                ds.blocks.len() as u32,
                self.cfg.dspark_n_routed_experts as u32,
                &ds.cartridge_freq,
            )
        } else {
            (0, 0, &[])
        };
        let mut buf = Vec::with_capacity(24 + (self.cartridge_freq.len() + ds_freqs.len()) * 4);
        buf.extend_from_slice(b"CMAP0002");
        buf.extend_from_slice(&l_count.to_le_bytes());
        buf.extend_from_slice(&e_count.to_le_bytes());
        for &f in &self.cartridge_freq {
            buf.extend_from_slice(&f.to_le_bytes());
        }
        buf.extend_from_slice(&ds_blocks.to_le_bytes());
        buf.extend_from_slice(&ds_e.to_le_bytes());
        for &f in ds_freqs {
            buf.extend_from_slice(&f.to_le_bytes());
        }
        std::fs::write(path, &buf)
            .map_err(|e| BackendError::Device(format!("save_cartridge({}): {e}", path.display())))
    }

    /// v8.1 Battery-Backed SRAM Pre-Loader (`~61 KB` `.cmap` v1/v2): pre-warm Tier-0 VRAM, Tier-1 RAM,
    /// AND DSpark MTP experts straight from NVMe across all 8 lanes at boot so Turn 1 runs at full speed!
    pub fn load_cartridge(&mut self, path: &Path) -> Result<(usize, usize, f64), BackendError> {
        let t0 = Instant::now();
        let data = std::fs::read(path)
            .map_err(|e| BackendError::Device(format!("load_cartridge({}): {e}", path.display())))?;
        let l_count = self.cfg.num_hidden_layers;
        let e_count = self.cfg.n_routed_experts;
        let base_len = 16 + l_count * e_count * 4;
        let is_v1 = data.len() == base_len && &data[0..8] == b"CMAP0001";
        let is_v2 = data.len() >= base_len + 8 && &data[0..8] == b"CMAP0002";
        if !is_v1 && !is_v2 {
            return Err(BackendError::Shape(format!(
                "invalid cartridge map {} (len={}, base_expected={base_len})",
                path.display(),
                data.len()
            )));
        }
        let fl = u32::from_le_bytes([data[8], data[9], data[10], data[11]]) as usize;
        let fe = u32::from_le_bytes([data[12], data[13], data[14], data[15]]) as usize;
        if fl != l_count || fe != e_count {
            return Err(BackendError::Shape(format!(
                "cartridge shape mismatch: {fl}x{fe} vs {l_count}x{e_count}"
            )));
        }
        let mut freqs = vec![0u32; l_count * e_count];
        for i in 0..freqs.len() {
            let o = 16 + i * 4;
            freqs[i] = u32::from_le_bytes([data[o], data[o + 1], data[o + 2], data[o + 3]]);
        }
        // Seed `self.expert_freq` with bounded warm priors (1..=64) so live traffic can still adapt!
        for i in 0..freqs.len() {
            if freqs[i] > 0 {
                self.expert_freq[i] = freqs[i].min(64).max(1);
            }
        }
        // Clear existing maps & pre-load top-K hottest experts per layer in parallel batches of 8!
        self.vram_map.clear();
        for b in &mut self.vram_bits {
            *b = [0u64; 6];
        }
        for e in &mut self.vram_lru {
            e.key = None;
            e.last_tick = 0;
        }
        self.ram_map.clear();
        for b in &mut self.ram_bits {
            *b = [0u64; 6];
        }
        for b in &mut self.standby_bits {
            *b = [0u64; 6];
        }
        for e in &mut self.ram_lru {
            e.key = None;
            e.last_tick = 0;
        }
        let mut vram_loaded = 0usize;
        let mut ram_loaded = 0usize;
        let mut standby_ranges: Vec<(usize, u64, usize)> = Vec::new();
        let mut standby_loaded = 0usize;
        let standby_per_layer = if self.ram_slots_per_layer > 0 && self.env.standby_slots > 0 {
            self.env.standby_slots / l_count.max(1)
        } else {
            0
        };
        let batch_n = self.dma_ring.len().min(8).max(1);

        // v8.2b Belady Skew-Proportional Tier-0 VRAM Partitioning:
        // Re-partition `vram_layer_offsets` using exact `.cmap` marginal frequencies so skewed layers
        // get 5–10 permanent VRAM slots while flat layers keep a guaranteed floor of `min_per` slots!
        let backfill_vram = std::env::var("COCOON_VRAM_BACKFILL")
            .map(|v| v == "1")
            .unwrap_or(false);
        let mut layer_orders: Vec<Vec<(usize, u32)>> = Vec::with_capacity(l_count);
        let mut total_nz_experts = 0usize;
        for l in 0..l_count {
            let bias_l = &self.layers[l].gate_bias;
            let mut order: Vec<(usize, u32)> = (0..e_count)
                .map(|e| (e, freqs[l * e_count + e]))
                .filter(|&(_, f)| f > 0)
                .collect();
            total_nz_experts += order.len();
            order.sort_by(|a, b| {
                b.1.cmp(&a.1)
                    .then_with(|| bias_l[b.0].total_cmp(&bias_l[a.0]))
                    .then_with(|| a.0.cmp(&b.0))
            });
            layer_orders.push(order);
        }
        let total_vram_slots = self.vram_lru.len();
        // v12.3 100% High-VRAM Tier-0 Backfill: when VRAM holds MORE slots than non-zero `.cmap`
        // entries (e.g. DGX Spark 7,290 slots vs 6,296 non-zero), backfill remaining slots with
        // highest `gate_bias` unseen experts so 0 GiB of VRAM sits empty at boot!
        if backfill_vram && total_vram_slots > total_nz_experts {
            for l in 0..l_count {
                let bias_l = &self.layers[l].gate_bias;
                let mut unseen: Vec<(usize, u32)> = (0..e_count)
                    .filter(|&e| freqs[l * e_count + e] == 0)
                    .map(|e| (e, 0u32))
                    .collect();
                unseen.sort_by(|a, b| {
                    bias_l[b.0]
                        .total_cmp(&bias_l[a.0])
                        .then_with(|| a.0.cmp(&b.0))
                });
                layer_orders[l].extend(unseen);
            }
        }
        if total_vram_slots >= l_count && l_count > 0 {
            let avg_per = total_vram_slots / l_count;
            let min_per = if avg_per >= 16 {
                (avg_per / 2).min(e_count)
            } else {
                avg_per.min(2)
            };
            let max_per = (avg_per * 3).max(8).min(e_count);
            let mut counts = vec![min_per; l_count];
            let mut rem = total_vram_slots - min_per * l_count;
            while rem > 0 {
                let mut best_l = None;
                let mut best_f = 0u32;
                for l in 0..l_count {
                    if counts[l] >= max_per {
                        continue;
                    }
                    let f = layer_orders[l].get(counts[l]).map(|&(_, fr)| fr).unwrap_or(0);
                    if f > best_f {
                        best_f = f;
                        best_l = Some(l);
                    }
                }
                if let Some(bl) = best_l {
                    counts[bl] += 1;
                    rem -= 1;
                } else {
                    let mut progressed = false;
                    for l in 0..l_count {
                        if rem == 0 {
                            break;
                        }
                        if counts[l] < e_count {
                            counts[l] += 1;
                            rem -= 1;
                            progressed = true;
                        }
                    }
                    if !progressed {
                        break;
                    }
                }
            }
            let mut off = 0usize;
            self.vram_layer_offsets.clear();
            self.vram_layer_offsets.push(0);
            for c in counts {
                off += c;
                self.vram_layer_offsets.push(off);
            }
        }

        for l in 0..l_count {
            let order = &layer_orders[l];

            let v0 = self.vram_layer_offsets[l];
            let v1 = self.vram_layer_offsets[l + 1];
            let v_cap = v1 - v0;
            let v_picks: Vec<usize> = order.iter().take(v_cap).map(|&(e, _)| e).collect();
            let r_picks: Vec<usize> = if self.ram_slots_per_layer > 0 {
                order
                    .iter()
                    .skip(v_picks.len())
                    .take(self.ram_slots_per_layer)
                    .map(|&(e, _)| e)
                    .collect()
            } else {
                Vec::new()
            };

            // 1. Pre-load Tier-0 VRAM slots via parallel 8-lane NVMe -> pinned -> async HtoD DMA!
            for (bi, chunk) in v_picks.chunks(batch_n).enumerate() {
                let (tx, rx) = mpsc::channel::<(usize, Result<(), BackendError>)>();
                let mut rem = [0usize; 8];
                let mut total_msgs = 0usize;
                for (ci, &eid) in chunk.iter().enumerate() {
                    let slot = &mut self.dma_ring[ci];
                    if slot.dma_in_flight {
                        self.nv.drv.sync_event(slot.dma_done_ev)?;
                        slot.dma_in_flight = false;
                    }
                    let sl = slot.pinned.as_mut_slice();
                    let msgs = self.nvme_pool.submit_expert_direct(
                        &self.expert_meta[l * e_count + eid],
                        sl.as_mut_ptr() as usize,
                        sl.len(),
                        if chunk.len() <= 2 { 2 } else { 1 },
                        ci,
                        &tx,
                        false,
                    );
                    rem[ci] = msgs;
                    total_msgs += msgs;
                }
                for _ in 0..total_msgs {
                    let (ci, res) = rx.recv().map_err(|_| BackendError::Device("cartridge nvme closed".into()))?;
                    res?;
                    rem[ci] -= 1;
                    if rem[ci] == 0 {
                        let eid = chunk[ci];
                        let vi = v0 + bi * batch_n + ci;
                        let sz = self.expert_meta[l * e_count + eid].total_blob_bytes;
                        let dst_gpu = self.vram_lru[vi].gpu.d_base;
                        let slot = &mut self.dma_ring[ci];
                        unsafe { self.nv.drv.upload_async_raw(dst_gpu, slot.pinned.as_ptr(), sz, self.stream_dma) }?;
                        self.nv.drv.record_event_on_stream(slot.dma_done_ev, self.stream_dma)?;
                        slot.dma_in_flight = true;
                        self.tick += 1;
                        self.vram_lru[vi].key = Some((l, eid));
                        self.vram_lru[vi].last_tick = self.tick;
                        self.vram_map.insert((l, eid), vi);
                        self.set_vram_bit(l, eid, true);
                        vram_loaded += 1;
                    }
                }
            }

            // 2. Pre-load Tier-1 RAM slots directly into `ram_slabs[l]` (zero copy!)
            if !r_picks.is_empty() {
                let (tx, rx) = mpsc::channel::<(usize, Result<(), BackendError>)>();
                let mut total_msgs = 0usize;
                for (ri_local, &eid) in r_picks.iter().enumerate() {
                    let ram_off = ri_local * self.ram_slot_stride;
                    let dst_ptr = unsafe { self.ram_slabs[l].raw_mut_ptr().add(ram_off) } as usize;
                    let msgs = self.nvme_pool.submit_expert_direct(
                        &self.expert_meta[l * e_count + eid],
                        dst_ptr,
                        self.ram_slot_stride,
                        1,
                        ri_local,
                        &tx,
                        false,
                    );
                    total_msgs += msgs;
                }
                for _ in 0..total_msgs {
                    let (_, res) = rx.recv().map_err(|_| BackendError::Device("cartridge ram nvme closed".into()))?;
                    res?;
                }
                for (ri_local, &eid) in r_picks.iter().enumerate() {
                    let vi = l * self.ram_slots_per_layer + ri_local;
                    self.tick += 1;
                    self.ram_lru[vi].key = Some((l, eid));
                    self.ram_lru[vi].last_tick = self.tick;
                    self.ram_map.insert((l, eid), vi);
                    self.set_ram_bit(l, eid, true);
                    ram_loaded += 1;
                }
            }
            // 2b. v9.4 Tier-1.5 Zero-Commit Standby MMAP RAM: collect next `standby_per_layer` warm experts!
            if standby_per_layer > 0 {
                for &(eid, _) in order
                    .iter()
                    .skip(v_picks.len() + r_picks.len())
                    .take(standby_per_layer)
                {
                    let meta = &self.expert_meta[l * e_count + eid];
                    if let Some(ref cs) = meta.contig {
                        if self.store.has_mmap(cs.shard_idx) {
                            standby_ranges.push((cs.shard_idx, cs.base_offset, cs.span_len));
                            self.set_standby_bit(l, eid, true);
                            standby_loaded += 1;
                        }
                    } else if self.store.has_mmap(meta.trellis[0].shard_idx) {
                        for p in 0..3 {
                            let tm = &meta.trellis[p];
                            standby_ranges.push((tm.shard_idx, tm.file_offset, tm.byte_len));
                        }
                        self.set_standby_bit(l, eid, true);
                        standby_loaded += 1;
                    }
                }
            }
        }
        if !standby_ranges.is_empty() {
            let n_pf = self.store.prefetch_standby_ranges(&standby_ranges);
            if n_pf > 0 {
                println!(
                    "[cocoon-cartridge] Tier-1.5 Zero-Commit Standby MMAP warmed {standby_loaded} experts ({n_pf} ranges, 0 B CommitCharge!)"
                );
            }
        }

        // 2c. v9.7 Tier-1.5 Zero-Commit OS File-Cache Standby Warmer:
        // Reads the next `os_cache_slots` (default 1600 ~= 20 GiB) warm experts via buffered `seek_read`
        // into 8 tiny reusable scratch buffers (dropped immediately -> 0 B CommitCharge!) so Windows/Linux
        // caches them in free physical Standby RAM (`15-25 GiB/s` `seek_read` vs `6-8 GiB/s` NVMe, 0 page faults!).
        let os_cache_per_layer = if self.ram_slots_per_layer > 0 && self.env.os_cache_slots > 0 {
            self.env.os_cache_slots / l_count.max(1)
        } else {
            0
        };
        if os_cache_per_layer > 0 {
            let mut os_warm_keys: Vec<(usize, usize)> = Vec::with_capacity(self.env.os_cache_slots);
            for l in 0..l_count {
                let v_cap = self.vram_layer_offsets[l + 1] - self.vram_layer_offsets[l];
                let skip_n = v_cap + self.ram_slots_per_layer;
                for &(eid, _) in layer_orders[l].iter().skip(skip_n).take(os_cache_per_layer) {
                    os_warm_keys.push((l, eid));
                }
            }
            if !os_warm_keys.is_empty() {
                let tw = Instant::now();
                let n_bufs = 8usize;
                let mut scratch_bufs: Vec<Vec<u8>> = (0..n_bufs)
                    .map(|_| vec![0u8; self.ram_slot_stride])
                    .collect();
                for chunk in os_warm_keys.chunks(n_bufs) {
                    let (tx, rx) = mpsc::channel::<(usize, Result<(), BackendError>)>();
                    let mut total_msgs = 0usize;
                    for (ci, &(l, eid)) in chunk.iter().enumerate() {
                        let p = scratch_bufs[ci].as_mut_ptr() as usize;
                        let len = scratch_bufs[ci].len();
                        let msgs = self.nvme_pool.submit_expert_direct(
                            &self.expert_meta[l * e_count + eid],
                            p,
                            len,
                            1,
                            ci,
                            &tx,
                            false,
                        );
                        total_msgs += msgs;
                    }
                    for _ in 0..total_msgs {
                        let (_, res) = rx.recv().map_err(|_| {
                            BackendError::Device("os_cache warmer nvme closed".into())
                        })?;
                        res?;
                    }
                }
                let gb = (os_warm_keys.len() * self.ram_slot_stride) as f64 / (1024.0 * 1024.0 * 1024.0);
                println!(
                    "[cocoon-cartridge] Tier-1.5 Zero-Commit OS File-Cache warmed {} experts ({:.2} GiB in {:.2}s, 0 B CommitCharge!)",
                    os_warm_keys.len(),
                    gb,
                    tw.elapsed().as_secs_f64()
                );
            }
        }

        // 3. v8.1: Pre-warm DSpark MTP hot experts from `.cmap` v2 so Turn-1 speculation runs at full speed!
        if is_v2 {
            let ds_blocks = u32::from_le_bytes([
                data[base_len],
                data[base_len + 1],
                data[base_len + 2],
                data[base_len + 3],
            ]) as usize;
            let ds_e = u32::from_le_bytes([
                data[base_len + 4],
                data[base_len + 5],
                data[base_len + 6],
                data[base_len + 7],
            ]) as usize;
            let ds_off = base_len + 8;
            if ds_blocks > 0
                && ds_e > 0
                && data.len() >= ds_off + ds_blocks * ds_e * 4
                && self.dspark.is_some()
            {
                let mut ds = self.dspark.take().unwrap();
                let res = (|| -> Result<(), BackendError> {
                    if ds.blocks.len() == ds_blocks && self.cfg.dspark_n_routed_experts == ds_e {
                        let mut ds_freqs = vec![0u32; ds_blocks * ds_e];
                        for i in 0..ds_freqs.len() {
                            let o = ds_off + i * 4;
                            ds_freqs[i] = u32::from_le_bytes([
                                data[o],
                                data[o + 1],
                                data[o + 2],
                                data[o + 3],
                            ]);
                            if ds_freqs[i] > 0 {
                                ds.expert_freq[i] = ds_freqs[i].min(64).max(1);
                            }
                        }
                        let mut all_hot: Vec<(usize, usize, u32)> = Vec::new();
                        for b in 0..ds_blocks {
                            for e in 0..ds_e {
                                let f = ds_freqs[b * ds_e + e];
                                if f > 0 {
                                    all_hot.push((b, e, f));
                                }
                            }
                        }
                        all_hot.sort_by(|a, b| b.2.cmp(&a.2));
                        let per_block_v = ds.vram_slots_per_block;
                        let mut v_used = vec![0usize; ds_blocks];
                        let mut to_ram: Vec<(usize, usize)> = Vec::new();
                        let mut to_vram: Vec<(usize, usize, usize)> = Vec::new();
                        for &(b, e, _) in &all_hot {
                            if v_used[b] < per_block_v {
                                let vi = b * per_block_v + v_used[b];
                                v_used[b] += 1;
                                to_vram.push((b, e, vi));
                            } else if to_ram.len() < ds.ram_cache_cap {
                                to_ram.push((b, e));
                            }
                        }
                        // Pre-load DSpark Tier-0 VRAM slots (when available on >=15 GiB GPUs)
                        let ds_bn = ds.dma_ring.len().min(4).max(1);
                        for chunk in to_vram.chunks(ds_bn) {
                            let (tx, rx) = mpsc::channel::<(usize, Result<(), BackendError>)>();
                            let mut rem = [0usize; 4];
                            let mut tot = 0usize;
                            for (ci, &(b, e, _)) in chunk.iter().enumerate() {
                                let slot = &mut ds.dma_ring[ci];
                                if slot.dma_in_flight {
                                    self.nv.drv.sync_event(slot.dma_done_ev)?;
                                    slot.dma_in_flight = false;
                                }
                                let sl = slot.pinned.as_mut_slice();
                                let msgs = self.nvme_pool.submit_expert_direct(
                                    &ds.blocks[b].expert_meta[e],
                                    sl.as_mut_ptr() as usize,
                                    sl.len(),
                                    1,
                                    ci,
                                    &tx,
                                    false,
                                );
                                rem[ci] = msgs;
                                tot += msgs;
                            }
                            for _ in 0..tot {
                                let (ci, r) = rx.recv().map_err(|_| BackendError::Device("dspark cmap nvme closed".into()))?;
                                r?;
                                rem[ci] -= 1;
                                if rem[ci] == 0 {
                                    let (b, e, vi) = chunk[ci];
                                    let sz = ds.blocks[b].expert_meta[e].total_blob_bytes;
                                    let dst_gpu = ds.vram_lru[vi].gpu.d_base;
                                    let slot = &mut ds.dma_ring[ci];
                                    unsafe { self.nv.drv.upload_async_raw(dst_gpu, slot.pinned.as_ptr(), sz, self.stream_dma) }?;
                                    self.nv.drv.record_event_on_stream(slot.dma_done_ev, self.stream_dma)?;
                                    slot.dma_in_flight = true;
                                    ds.tick += 1;
                                    ds.vram_lru[vi].key = Some((b, e));
                                    ds.vram_lru[vi].last_tick = ds.tick;
                                    ds.vram_map.insert((b, e), vi);
                                    ds.set_vram_bit(b, e, true);
                                    vram_loaded += 1;
                                }
                            }
                        }
                        // Pre-load DSpark Tier-1 pinned RAM cache in parallel batches of 8!
                        for chunk in to_ram.chunks(8) {
                            let (tx, rx) = mpsc::channel::<(usize, Result<(), BackendError>)>();
                            let mut slabs: Vec<(usize, usize, AlignedHostSlab)> = Vec::with_capacity(chunk.len());
                            let mut tot = 0usize;
                            for (ci, &(b, e)) in chunk.iter().enumerate() {
                                if ds.ram_cache.contains_key(&(b, e)) {
                                    continue;
                                }
                                let meta = &ds.blocks[b].expert_meta[e];
                                let mut slab = AlignedHostSlab::alloc(align4k(meta.total_blob_bytes))?;
                                let _ = slab.try_register(&self.nv.drv);
                                let msgs = self.nvme_pool.submit_expert_direct(
                                    meta,
                                    slab.raw_mut_ptr() as usize,
                                    slab.len(),
                                    1,
                                    ci,
                                    &tx,
                                    false,
                                );
                                slabs.push((b, e, slab));
                                tot += msgs;
                            }
                            for _ in 0..tot {
                                let (_, r) = rx.recv().map_err(|_| BackendError::Device("dspark cmap ram closed".into()))?;
                                r?;
                            }
                            for (b, e, slab) in slabs {
                                ds.tick += 1;
                                ds.ram_cache.insert((b, e), slab);
                                ds.ram_last_tick.insert((b, e), ds.tick);
                                ds.set_ram_bit(b, e, true);
                                ram_loaded += 1;
                            }
                        }
                        for s in &mut ds.dma_ring {
                            s.dma_in_flight = false;
                        }
                    }
                    Ok(())
                })();
                self.dspark = Some(ds);
                res?;
            }
        }

        self.nv.drv.sync_stream(self.stream_dma)?;
        for s in &mut self.dma_ring {
            s.dma_in_flight = false;
        }
        Ok((vram_loaded, ram_loaded, t0.elapsed().as_secs_f64()))
    }

    /// **Cocoon v13.0 2-Node RoCE v2 RDMA Expert-Parallel (`EP=2`) Master Attach!**
    ///
    /// Partitions all `384` routed experts per layer cleanly across two nodes:
    /// - **Rank 0 (Master, local GPU)**: permanently pins experts `0..ep_split` across all 40 layers
    ///   (`ep_split * 40` experts, e.g. `176 * 40 = 7,040` = `87.0 GiB` VRAM on Spark `.153`).
    /// - **Rank 1 (Worker, remote GPU)**: permanently pins experts `ep_split..384` across all 40 layers
    ///   (`(384 - ep_split) * 40` experts, e.g. `208 * 40 = 8,320` = `102.9 GiB` VRAM on Spark `.154`).
    ///
    /// Result: **100.0% of all `15,360` backbone experts + `384` DSpark experts in VRAM -> `0.0%` disk misses!**
    #[cfg(feature = "enterprise")]
    pub fn attach_ep_master(
        &mut self,
        peer_addr: &str,
        ep_split: usize,
    ) -> Result<(), BackendError> {
        let t0 = Instant::now();
        let l_count = self.cfg.num_hidden_layers;
        let e_count = self.cfg.n_routed_experts;
        if ep_split == 0 || ep_split >= e_count {
            return Err(BackendError::Shape(format!(
                "invalid ep_split={ep_split} (must be in 1..{e_count})"
            )));
        }
        for l in 0..l_count {
            let cap = self.vram_layer_offsets[l + 1] - self.vram_layer_offsets[l];
            if cap < ep_split {
                return Err(BackendError::Shape(format!(
                    "EP=2 Master layer {l} only has {cap} VRAM slots, need ep_split={ep_split} (pass --lru-slots {})",
                    ep_split * l_count
                )));
            }
        }

        // 1. Pre-load ALL Rank-0 local experts `0..ep_split` across all 40 layers in parallel (`O_DIRECT` on NVMe)!
        self.vram_map.clear();
        for bits in &mut self.vram_bits {
            *bits = [0u64; 6];
        }
        for s in &mut self.vram_lru {
            s.key = None;
            s.last_tick = 0;
        }
        let batch_n = self.dma_ring.len().max(1);
        let mut main_loaded = 0usize;
        for l in 0..l_count {
            let v0 = self.vram_layer_offsets[l];
            let mut eid_base = 0usize;
            while eid_base < ep_split {
                let cnt = (ep_split - eid_base).min(batch_n);
                let (tx, rx) = mpsc::channel::<(usize, Result<(), BackendError>)>();
                let mut rem = vec![0usize; cnt];
                let mut total_msgs = 0usize;
                for ci in 0..cnt {
                    let eid = eid_base + ci;
                    let slot = &mut self.dma_ring[ci];
                    if slot.dma_in_flight {
                        self.nv.drv.sync_event(slot.dma_done_ev)?;
                        slot.dma_in_flight = false;
                    }
                    let dst_ptr = slot.pinned.as_mut_ptr() as usize;
                    let dst_len = slot.pinned.len();
                    let msgs = self.nvme_pool.submit_expert_direct(
                        &self.expert_meta[l * e_count + eid],
                        dst_ptr,
                        dst_len,
                        1,
                        ci,
                        &tx,
                        false,
                    );
                    rem[ci] = msgs;
                    total_msgs += msgs;
                }
                for _ in 0..total_msgs {
                    let (ci, res) = rx
                        .recv()
                        .map_err(|_| BackendError::Device("ep master nvme closed".into()))?;
                    res?;
                    rem[ci] -= 1;
                    if rem[ci] == 0 {
                        let eid = eid_base + ci;
                        let vi = v0 + eid;
                        let sz = self.expert_meta[l * e_count + eid].total_blob_bytes;
                        let dst_gpu = self.vram_lru[vi].gpu.d_base;
                        let slot = &mut self.dma_ring[ci];
                        unsafe { self.nv.drv.upload_async_raw(
                            dst_gpu,
                            slot.pinned.as_ptr(),
                            sz,
                            self.stream_dma,
                        ) }?;
                        self.nv
                            .drv
                            .record_event_on_stream(slot.dma_done_ev, self.stream_dma)?;
                        slot.dma_in_flight = true;
                        self.tick += 1;
                        self.vram_lru[vi].key = Some((l, eid));
                        self.vram_lru[vi].last_tick = self.tick;
                        self.vram_map.insert((l, eid), vi);
                        main_loaded += 1;
                    }
                }
                eid_base += cnt;
            }
            // Mark ALL `0..e_count` as VRAM-resident across the 2-Spark EP=2 cluster!
            for eid in 0..e_count {
                self.set_vram_bit(l, eid, true);
            }
        }

        // 2. Also pre-load ALL DSpark MTP experts into VRAM (`0.0%` DSpark disk misses on Turn 1!)
        //    IMPORTANT: must use `ds.dma_ring` (sized for DSpark's larger `mtp_max_exp_blob`!), NOT `self.dma_ring`!
        let mut ds_loaded = 0usize;
        if let Some(mut ds) = self.dspark.take() {
            let res = (|| -> Result<(), BackendError> {
                let mtp_e = self.cfg.dspark_n_routed_experts;
                let per_block = ds.vram_slots_per_block.min(mtp_e);
                let ds_batch_n = ds.dma_ring.len().max(1);
                let mut jobs: Vec<(usize, usize, usize)> =
                    Vec::with_capacity(ds.blocks.len() * per_block);
                for b in 0..ds.blocks.len() {
                    for e in 0..per_block {
                        if !ds.vram_map.contains_key(&(b, e)) {
                            jobs.push((b, e, b * ds.vram_slots_per_block + e));
                        }
                    }
                }
                for chunk in jobs.chunks(ds_batch_n) {
                    let (tx, rx) = mpsc::channel::<(usize, Result<(), BackendError>)>();
                    let mut rem = vec![0usize; chunk.len()];
                    let mut tot = 0usize;
                    for (ci, &(b, e, _)) in chunk.iter().enumerate() {
                        let slot = &mut ds.dma_ring[ci];
                        if slot.dma_in_flight {
                            self.nv.drv.sync_event(slot.dma_done_ev)?;
                            slot.dma_in_flight = false;
                        }
                        let dst_ptr = slot.pinned.as_mut_ptr() as usize;
                        let dst_len = slot.pinned.len();
                        let msgs = self.nvme_pool.submit_expert_direct(
                            &ds.blocks[b].expert_meta[e],
                            dst_ptr,
                            dst_len,
                            1,
                            ci,
                            &tx,
                            false,
                        );
                        rem[ci] = msgs;
                        tot += msgs;
                    }
                    for _ in 0..tot {
                        let (ci, r) = rx
                            .recv()
                            .map_err(|_| BackendError::Device("ep dspark nvme closed".into()))?;
                        r?;
                        rem[ci] -= 1;
                        if rem[ci] == 0 {
                            let (b, e, vi) = chunk[ci];
                            let sz = ds.blocks[b].expert_meta[e].total_blob_bytes;
                            let dst_gpu = ds.vram_lru[vi].gpu.d_base;
                            let slot = &mut ds.dma_ring[ci];
                            unsafe { self.nv.drv.upload_async_raw(
                                dst_gpu,
                                slot.pinned.as_ptr(),
                                sz,
                                self.stream_dma,
                            ) }?;
                            self.nv
                                .drv
                                .record_event_on_stream(slot.dma_done_ev, self.stream_dma)?;
                            slot.dma_in_flight = true;
                            ds.tick += 1;
                            ds.vram_lru[vi].key = Some((b, e));
                            ds.vram_lru[vi].last_tick = ds.tick;
                            ds.vram_map.insert((b, e), vi);
                            ds.set_vram_bit(b, e, true);
                            ds_loaded += 1;
                        }
                    }
                }
                self.nv.drv.sync_stream(self.stream_dma)?;
                for s in &mut ds.dma_ring {
                    s.dma_in_flight = false;
                }
                Ok(())
            })();
            self.dspark = Some(ds);
            res?;
        }

        self.nv.drv.sync_stream(self.stream_dma)?;
        for s in &mut self.dma_ring {
            s.dma_in_flight = false;
        }

        // 3. Connect Zero-NVLink SHM PCIe / 200GbE RoCE v2 RDMA to ALL Worker Ranks (1..world-1)!
        let addrs: Vec<&str> = peer_addr
            .split(',')
            .map(|s| s.trim())
            .filter(|s| !s.is_empty())
            .collect();
        if addrs.is_empty() {
            return Err(BackendError::Shape("empty --ep-peer list".into()));
        }
        let n_workers = addrs.len();
        let rem_e = e_count - ep_split;
        let mut peers = Vec::with_capacity(n_workers);
        let mut mode_label = String::new();
        for (wi, addr) in addrs.iter().enumerate() {
            let eid_start = ep_split + (wi * rem_e) / n_workers;
            let eid_end = ep_split + ((wi + 1) * rem_e) / n_workers;
            let ep = crate::ep_rdma::EpTransport::connect_master(addr)
                .map_err(|e| BackendError::Device(format!("attach_ep_master[{wi}] {addr}: {e}")))?;
            if wi == 0 {
                mode_label = ep.mode_label.clone();
            }
            peers.push((ep, eid_start, eid_end));
        }
        self.ep_peers = peers;
        self.ep_split = ep_split;

        // 4. Disable unnecessary lookahead `l+1`/`l+2` router GEMMs in CUDA graphs (`0%` misses!)
        self.env.pf_max_override = Some(0);
        self.env.pred_dma_max = 0;
        if self.env.use_graphs && self.nv.drv.graphs_supported() {
            for row in &mut self.attn_graphs {
                for g in row.iter_mut() {
                    if let Some(ex) = g.take() {
                        self.nv.drv.destroy_graph_exec(ex);
                    }
                }
            }
            let _ = self.warm_cuda_graphs()?;
        }

        let ranges_str: Vec<String> = self
            .ep_peers
            .iter()
            .enumerate()
            .map(|(i, (_, s, e))| format!("R{}={s}..{e}", i + 1))
            .collect();
        println!(
            "[cocoon-ep-master] Connected EP={} ({} workers: {}) | Transport: {} | R0=0..{ep_split} ({}) | Pre-loaded {} VRAM main experts + {} DSpark experts in {:.2}s (0.0% disk, ZERO NVLink!)",
            n_workers + 1,
            n_workers,
            peer_addr,
            mode_label,
            ranges_str.join(", "),
            main_loaded,
            ds_loaded,
            t0.elapsed().as_secs_f64()
        );
        Ok(())
    }

    fn age_expert_freqs(&mut self) {
        // W-TinyLFU cross-request aging: preserve truly universal experts while letting
        // cross-domain shifts (Prose -> Code -> Math) adapt Tier-0 VRAM & Tier-1 RAM immediately!
        for f in &mut self.expert_freq {
            *f = (*f * 3) >> 2;
        }
        if let Some(ds) = &mut self.dspark {
            for f in &mut ds.expert_freq {
                *f = (*f * 3) >> 2;
            }
        }
    }

    pub fn reset_kv(&mut self) {
        self.seq_len = 0;
        self.host_tokens.clear();
        self.ring_high_water = 0;
        self.ds_ring_high_water = 0;
        self.kv_policy_valid = false;
        self.kv_prefill_valid_len = 0;
        self.ring_ckpt = None;
        self.age_expert_freqs();
        for ly in &mut self.layers {
            ly.comp_idx_k_synced_rows = 0;
        }
        if let Some(ds) = &mut self.dspark {
            ds.absorbed = 0;
        }
    }

    /// Snapshot all 40 main + 3 DSpark sliding-window KV rings (`~12.1 MiB` regular Host RAM, `0 B` VRAM!)
    /// at the current EVEN `self.seq_len` boundary so new sessions sharing this prefix restore in `< 1 ms`.
    fn snapshot_ring_checkpoint(
        &mut self,
        policy_tag: Option<(u32, usize, u32, u32)>,
        use_dspark: bool,
    ) -> Result<(), BackendError> {
        if self.seq_len == 0 || (self.seq_len & 1) != 0 {
            return Ok(());
        }
        self.nv.drv.sync_stream(self.stream_compute)?;
        let ring_bytes = self.ring_size * self.cfg.head_dim * 4;
        let mut main_rings = Vec::with_capacity(self.layers.len());
        for ly in &self.layers {
            let mut buf = vec![0u8; ring_bytes];
            self.nv.drv.download(ly.d_ring_kv, &mut buf)?;
            main_rings.push(buf);
        }
        let mut ds_rings = Vec::new();
        let has_dspark = use_dspark
            && self
                .dspark
                .as_ref()
                .map(|d| d.absorbed == self.seq_len)
                .unwrap_or(false);
        if has_dspark {
            if let Some(ref ds) = self.dspark {
                ds_rings.reserve(ds.blocks.len());
                for b in &ds.blocks {
                    let mut buf = vec![0u8; ring_bytes];
                    self.nv.drv.download(b.d_ring_kv, &mut buf)?;
                    ds_rings.push(buf);
                }
            }
        }
        self.ring_ckpt = Some(KvRingCheckpoint {
            tokens: self.host_tokens.clone(),
            seq_len: self.seq_len,
            policy_tag,
            has_dspark,
            main_rings,
            ds_rings,
        });
        Ok(())
    }

    /// Attempt exact KV Prefix Reuse (Case 1: 0-ms Live GPU Ring Reuse for multi-turn chat;
    /// Case 2: <1-ms Host-RAM Ring Checkpoint restore for shared system prompts / regenerations).
    /// Returns the exact EVEN number of reused prefix tokens `0 <= reused < prompt_tokens.len()`.
    fn try_reuse_kv_prefix(
        &mut self,
        prompt_tokens: &[u32],
        req_tag: Option<(u32, usize, u32, u32)>,
        use_dspark: bool,
    ) -> Result<usize, BackendError> {
        let max_usable = prompt_tokens.len().saturating_sub(1);
        if !self.env.kv_prefix || max_usable < 2 {
            self.reset_kv();
            return Ok(0);
        }

        // Case 1: Zero-Copy Live GPU KV Prefix Reuse (`0.0 ms`, covers 100% of multi-turn chat!)
        if self.kv_policy_valid && self.kv_policy_tag == req_tag && self.seq_len >= 2 {
            let prefill_cap = if self.nv.profile_mode.is_attested() {
                self.kv_prefill_valid_len
            } else {
                self.seq_len
            };
            let max_cmp = self.seq_len.min(prefill_cap).min(self.host_tokens.len()).min(max_usable);
            let mut lcp = 0usize;
            while lcp < max_cmp && self.host_tokens[lcp] == prompt_tokens[lcp] as i32 {
                lcp += 1;
            }
            if use_dspark {
                let ds_abs = self.dspark.as_ref().map(|d| d.absorbed).unwrap_or(0);
                lcp = lcp.min(ds_abs);
            }
            // Align down to canonical 8-token chunk boundary in attested mode (2-token even in fast)
            // so prefill chunk segmentation `[0..8], [8..16], ...` is identical to cold prefill.
            let cand = if self.nv.profile_mode.is_attested() {
                lcp & !7
            } else {
                lcp & !1
            };
            let min_reuse = if self.nv.profile_mode.is_attested() { 8 } else { 2 };
            let win = self.cfg.sliding_window;
            let main_ok = cand >= min_reuse
                && self.ring_high_water.saturating_sub(self.ring_size)
                    <= cand.saturating_sub(win.saturating_sub(1));
            let ds_ok = !use_dspark
                || self.ds_ring_high_water.saturating_sub(self.ring_size)
                    <= (cand + 1).saturating_sub(win);
            if main_ok && ds_ok {
                self.age_expert_freqs();
                self.seq_len = cand;
                self.host_tokens.truncate(cand);
                for ly in &mut self.layers {
                    if ly.ratio > 0 {
                        ly.comp_idx_k_synced_rows = ly.comp_idx_k_synced_rows.min(cand / ly.ratio);
                    }
                }
                if let Some(ref mut ds) = self.dspark {
                    ds.absorbed = ds.absorbed.min(cand);
                }
                // Invalidate host checkpoint only if new forwarding from `cand` will overwrite its `d_comp_kv` range!
                if let Some(ref ckpt) = self.ring_ckpt {
                    if cand < ckpt.seq_len {
                        self.ring_ckpt = None;
                    }
                }
                return Ok(cand);
            }
        }

        // Case 2: `< 1 ms` Host-RAM Ring Checkpoint Restore (`12.1 MiB` HtoD, `0 B` extra VRAM!)
        // Linear `d_comp_kv` / `d_comp_idx_k` for `[0..ckpt.seq_len/ratio)` are guaranteed intact on GPU
        // whenever `self.ring_ckpt.is_some()`.
        let ckpt_hit = self.ring_ckpt.as_ref().map_or(false, |ckpt| {
            ckpt.policy_tag == req_tag
                && (!use_dspark || ckpt.has_dspark)
                && ckpt.seq_len >= 2
                && ckpt.seq_len <= max_usable
                && ckpt.tokens.len() == ckpt.seq_len
                && ckpt
                    .tokens
                    .iter()
                    .zip(prompt_tokens.iter())
                    .all(|(&a, &b)| a == b as i32)
        });
        if ckpt_hit {
            self.nv.drv.sync_stream(self.stream_compute)?;
            let ckpt = self.ring_ckpt.as_ref().unwrap();
            let seq = ckpt.seq_len;
            let has_ds = ckpt.has_dspark;
            for (ly, buf) in self.layers.iter().zip(ckpt.main_rings.iter()) {
                self.nv.drv.upload_into(ly.d_ring_kv, buf)?;
            }
            if has_ds {
                if let Some(ref ds) = self.dspark {
                    for (b, buf) in ds.blocks.iter().zip(ckpt.ds_rings.iter()) {
                        self.nv.drv.upload_into(b.d_ring_kv, buf)?;
                    }
                }
            }
            self.host_tokens = ckpt.tokens.clone();
            self.seq_len = seq;
            self.kv_prefill_valid_len = seq;
            self.ring_high_water = seq;
            self.ds_ring_high_water = if has_ds { seq } else { 0 };
            for ly in &mut self.layers {
                if ly.ratio > 0 {
                    ly.comp_idx_k_synced_rows = ly.comp_idx_k_synced_rows.min(seq / ly.ratio);
                }
            }
            if let Some(ref mut ds) = self.dspark {
                ds.absorbed = if has_ds { seq } else { 0 };
            }
            self.age_expert_freqs();
            return Ok(seq);
        }

        self.reset_kv();
        Ok(0)
    }

    #[inline]
    fn vram_has(&self, layer: usize, eid: usize) -> bool {
        if eid < 384 {
            (self.vram_bits[layer][eid >> 6] >> (eid & 63)) & 1 != 0
        } else {
            self.vram_map.contains_key(&(layer, eid))
        }
    }

    #[inline]
    fn ram_has(&self, layer: usize, eid: usize) -> bool {
        if eid < 384 {
            (self.ram_bits[layer][eid >> 6] >> (eid & 63)) & 1 != 0
        } else {
            self.ram_map.contains_key(&(layer, eid))
        }
    }

    #[inline]
    fn set_vram_bit(&mut self, layer: usize, eid: usize, on: bool) {
        if eid < 384 {
            let mask = 1u64 << (eid & 63);
            if on {
                self.vram_bits[layer][eid >> 6] |= mask;
            } else {
                self.vram_bits[layer][eid >> 6] &= !mask;
            }
        }
    }

    #[inline]
    fn set_ram_bit(&mut self, layer: usize, eid: usize, on: bool) {
        if eid < 384 {
            let mask = 1u64 << (eid & 63);
            if on {
                self.ram_bits[layer][eid >> 6] |= mask;
            } else {
                self.ram_bits[layer][eid >> 6] &= !mask;
            }
        }
    }

    #[inline]
    fn standby_has(&self, layer: usize, eid: usize) -> bool {
        eid < 384 && ((self.standby_bits[layer][eid >> 6] >> (eid & 63)) & 1 != 0)
    }

    #[inline]
    fn use_standby_mmap(&self, layer: usize, eid: usize) -> bool {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let enabled = *ON.get_or_init(|| {
            std::env::var("COCOON_STANDBY_MMAP")
                .map(|v| v == "1")
                .unwrap_or(false)
        });
        enabled && self.standby_has(layer, eid)
    }

    #[inline]
    fn set_standby_bit(&mut self, layer: usize, eid: usize, on: bool) {
        if eid < 384 {
            let mask = 1u64 << (eid & 63);
            if on {
                self.standby_bits[layer][eid >> 6] |= mask;
            } else {
                self.standby_bits[layer][eid >> 6] &= !mask;
            }
        }
    }

    /// v8.2 Zero-Allocation `O(E)` 3-Tier `sqrtsoftplus` Batch Router (`L0-EXACT` when `policy = None`,
    /// or **Cooperative Batch-Union Elevator Coalescing** `L1-CARTRIDGE` when `policy = Some(pol)`!).
    ///
    /// - Uses 1-cycle L1-cache bitsets (`vram_bits`, `ram_bits`, `batch_committed`) + stack top-K scans (`~15x` faster CPU routing!).
    /// - For `L1-CARTRIDGE` (`n > 1`), tokens `m = 0..n` cooperatively coalesce onto experts already
    ///   committed by earlier tokens in the SAME verification batch (0 extra PCIe DMA, 0 extra NVMe,
    ///   0 extra Tensor Core weight-load wave!) while strictly preserving exact un-boosted `scores[eid]` weights!
    fn route_dsv41_batch(
        &self,
        layer: usize,
        router_host: &[f32],
        n: usize,
        policy: Option<CartridgePolicy>,
    ) -> Vec<(usize, [f32; 8])> {
        #[inline]
        fn insert_topk<const K: usize>(
            arr: &mut [(usize, f32, f32); K],
            len: &mut usize,
            k: usize,
            item: (usize, f32, f32),
        ) {
            let cur = *len;
            if k == 0 || (cur == k && item.2.total_cmp(&arr[k - 1].2) != std::cmp::Ordering::Greater) {
                return;
            }
            let mut pos = if cur < k {
                *len = cur + 1;
                cur
            } else {
                k - 1
            };
            while pos > 0 && item.2.total_cmp(&arr[pos - 1].2) == std::cmp::Ordering::Greater {
                arr[pos] = arr[pos - 1];
                pos -= 1;
            }
            arr[pos] = item;
        }
        #[inline]
        fn bit_has(bits: &[u64; 6], eid: usize) -> bool {
            eid < 384 && ((bits[eid >> 6] >> (eid & 63)) & 1 != 0)
        }
        #[inline]
        fn bit_set(bits: &mut [u64; 6], eid: usize) {
            if eid < 384 {
                bits[eid >> 6] |= 1u64 << (eid & 63);
            }
        }

        let bias = &self.layers[layer].gate_bias;
        let e_count = self.cfg.n_routed_experts;
        let top_k = self.cfg.num_experts_per_tok.min(e_count).min(16);
        let scale = self.cfg.routed_scaling_factor;

        let mut out: Vec<(usize, [f32; 8])> = Vec::with_capacity(n * top_k);
        let add_weight = |out: &mut Vec<(usize, [f32; 8])>, eid: usize, m: usize, w: f32| {
            for (oe, arr) in out.iter_mut() {
                if *oe == eid {
                    arr[m] = w;
                    return;
                }
            }
            let mut arr = [0.0f32; 8];
            arr[m] = w;
            out.push((eid, arr));
        };

        // Fast exact L0 path (`policy = None`): zero heap allocs, 100% bit-identical to full sort!
        let Some(pol) = policy else {
            for m in 0..n {
                let logits = &router_host[m * e_count..(m + 1) * e_count];
                let mut top = [(0usize, 0.0f32, f32::NEG_INFINITY); 16];
                let mut tlen = 0usize;
                for i in 0..e_count {
                    let s = sqrtsoftplus(logits[i]);
                    insert_topk(&mut top, &mut tlen, top_k, (i, s, s + bias[i]));
                }
                let mut sum = 0.0f32;
                for idx in 0..tlen {
                    sum += top[idx].1;
                }
                let inv = scale / (sum + 1e-20);
                for idx in 0..tlen {
                    add_weight(&mut out, top[idx].0, m, top[idx].1 * inv);
                }
            }
            out.sort_unstable_by_key(|x| x.0);
            return out;
        };

        // L1-CARTRIDGE Cooperative Batch-Union Elevator Coalescing!
        // Stack fast path for standard E <= 384 (DeepSeek-V4.1 E=384, unit tests E=4).
        let use_stack = e_count <= 384;
        let mut s_stack = [[0.0f32; 384]; 8];
        let mut sel_stack = [[0.0f32; 384]; 8];
        let mut s_heap = if use_stack { Vec::new() } else { vec![0.0f32; n * e_count] };
        let mut sel_heap = if use_stack { Vec::new() } else { vec![0.0f32; n * e_count] };

        let mut sel_min = [f32::INFINITY; 8];
        let mut top1_raw = [(0usize, 0.0f32, f32::NEG_INFINITY); 8];
        let mut k_target = [1usize; 8];
        let mut batch_votes = [0u8; 384];
        // v8.5 1994 Quake LOD (Level-of-Detail) Depth-Adaptive MoE Routing:
        // Early layers (`0..6`, incl. Engram L1) and late layers (`34..40`, feeding LM head + DSpark taps [37,38,39])
        // stay at full fidelity, while high-redundancy middle layers (`6..34`, which already run a 5-bpw Dense Shared
        // Expert + full 64-head MQA attention) can adaptively drop to `mid_min_k` (e.g. 1 routed + 1 shared = 2 FFNs!)
        // when Rank #1 already captures `mid_mass_keep` of top-6 mass!
        let l_count = self.layers.len();
        let is_mid_layer = l_count >= 16 && layer >= 6 && layer + 6 < l_count;
        let eff_min_k = if is_mid_layer {
            self.env.mid_min_k.unwrap_or(pol.min_k)
        } else {
            pol.min_k
        }
        .clamp(1, top_k);
        let eff_mass_keep = if is_mid_layer {
            self.env.mid_mass_keep.unwrap_or(pol.mass_keep)
        } else {
            pol.mass_keep
        };
        let min_k = eff_min_k;

        for m in 0..n {
            let logits = &router_host[m * e_count..(m + 1) * e_count];
            let mut top16 = [(0usize, 0.0f32, f32::NEG_INFINITY); 16];
            let mut t16_len = 0usize;
            let k_vote = if n > 1 { 16usize.min(e_count) } else { top_k };
            let mut mn = f32::INFINITY;
            for i in 0..e_count {
                let s = sqrtsoftplus(logits[i]);
                let sel = s + bias[i];
                if use_stack {
                    s_stack[m][i] = s;
                    sel_stack[m][i] = sel;
                } else {
                    s_heap[m * e_count + i] = s;
                    sel_heap[m * e_count + i] = sel;
                }
                if sel < mn {
                    mn = sel;
                }
                insert_topk(&mut top16, &mut t16_len, k_vote, (i, s, sel));
            }
            sel_min[m] = mn;
            if t16_len > 0 {
                top1_raw[m] = top16[0];
            }
            let tk = top_k.min(t16_len);
            let mut mass_full = 0.0f32;
            for idx in 0..tk {
                mass_full += top16[idx].1;
            }
            let mass_full = mass_full.max(1e-12);
            let mut kt = min_k.min(tk);
            let mut cum = 0.0f32;
            for idx in 0..tk {
                cum += top16[idx].1;
                kt = idx + 1;
                if kt >= min_k && cum >= eff_mass_keep * mass_full {
                    break;
                }
            }
            k_target[m] = kt;
            if n > 1 {
                for idx in 0..t16_len {
                    let eid = top16[idx].0;
                    if eid < 384 {
                        batch_votes[eid] = batch_votes[eid].saturating_add(1);
                    }
                }
            }
        }

        // v9.2 Surgical 2-Layer Boundary Shield: Layer 0 (token entry) & last Layer (logit exit)
        // stay gentler (`eps <= 0.55`, `nvme_pen = 0.0`, `t1_eps = 0.0`) without adding +174 cold NVMe misses!
        let is_boundary_layer = l_count >= 16 && (layer == 0 || layer + 1 == l_count);
        let eps = if is_boundary_layer {
            pol.locality_eps.clamp(0.0, 0.55)
        } else {
            pol.locality_eps.clamp(0.0, 0.85)
        };
        // v8.6: Boot-cached env vars (0 OS syscalls per layer!)
        let batch_eps = self.env.batch_eps.min(eps);
        let nvme_pen = if is_boundary_layer {
            0.0
        } else {
            self.env.nvme_pen
        };
        let nvme_scale = 1.0 - nvme_pen;
        let vram_mult = 1.0 / (1.0 - eps);
        let batch_mult = 1.0 / (1.0 - batch_eps);
        let ram_shared_mult = 1.0 / (1.0 - (0.65 * eps + 0.20 * batch_eps).min(eps));
        let ram_mult = 1.0 / (1.0 - 0.65 * eps);
        let nvme_shared_mult = if n > 1 && batch_eps > 0.0 {
            (1.0 + 0.25 * batch_eps) * nvme_scale
        } else {
            nvme_scale
        };

        let mut batch_committed = [0u64; 6];
        let mut chosen_top1 = [usize::MAX; 8];
        let mut sel_toks = [[(0usize, 0.0f32); 16]; 8];
        let mut sel_len = [0usize; 8];

        // Pass 1: Rank #1 Anchors across `m = 0..n`
        // v9.0 20-Layer Edge-Protected Rank-#1 Lock: first 10 layers (`0..10`) and last 10 layers (`30..40`)
        // ALWAYS strictly lock `t1_eps = 0.0` (100% immune to first-token / syntax / logit artifacts!),
        // while the deep redundant core (`10..30`) applies gentle tail-draft NVMe avoidance!
        if pol.anchor_top1 && e_count > 0 {
            let is_core_layer = l_count >= 24 && layer >= 10 && layer + 10 < l_count;
            let t1_eps = if is_core_layer {
                pol.top1_eps.clamp(0.0, 0.50)
            } else {
                0.0
            };
            for m in 0..n {
                let (e0, s0, sel0) = top1_raw[m];
                let e0_vram = self.vram_has(layer, e0);
                let e0_comm = batch_eps > 0.0 && bit_has(&batch_committed, e0);
                let e0_ram = self.ram_has(layer, e0);
                // v9.2 Speculative Tail Guard: Token m=0 (confirmed) & m=1 (1st draft) honor strict `t1_eps`;
                // speculative tail drafts `m >= 2` gently avoid cold NVMe misses on core layers (`10..30`)
                // if a VRAM/RAM/Batch expert sits within `0.18` relative margin!
                let eff_t1_eps = if m >= 2 && is_core_layer && !e0_vram && !e0_comm && !e0_ram && eps > 0.0 {
                    t1_eps.max(0.18)
                } else {
                    t1_eps
                };
                let pick = if e0_vram || e0_comm || eff_t1_eps <= 0.0 {
                    (e0, s0)
                } else {
                    let rel0 = (sel0 - sel_min[m]).max(0.0);
                    let thresh = sel_min[m] + rel0 * (1.0 - eff_t1_eps);
                    let mut best_free: Option<(usize, f32, f32)> = None;
                    let mut best_ram: Option<(usize, f32, f32)> = None;
                    for i in 0..e_count {
                        if i == e0 {
                            continue;
                        }
                        let sel = if use_stack { sel_stack[m][i] } else { sel_heap[m * e_count + i] };
                        if sel < thresh {
                            continue;
                        }
                        let s = if use_stack { s_stack[m][i] } else { s_heap[m * e_count + i] };
                        if self.vram_has(layer, i) || (batch_eps > 0.0 && bit_has(&batch_committed, i)) {
                            if best_free.map(|b| sel > b.2).unwrap_or(true) {
                                best_free = Some((i, s, sel));
                            }
                        } else if !e0_ram && self.ram_has(layer, i) {
                            if best_ram.map(|b| sel > b.2).unwrap_or(true) {
                                best_ram = Some((i, s, sel));
                            }
                        }
                    }
                    if let Some((eid, s, _)) = best_free {
                        (eid, s)
                    } else if let Some((eid, s, _)) = best_ram {
                        (eid, s)
                    } else {
                        (e0, s0)
                    }
                };
                sel_toks[m][0] = pick;
                sel_len[m] = 1;
                chosen_top1[m] = pick.0;
                bit_set(&mut batch_committed, pick.0);
            }
        }

        // Pass 2: 3-Tier Locality + Optional Gentle Batch Coalescing for remaining `k_target[m] - sel_len[m]` slots!
        for m in 0..n {
            let need = k_target[m].saturating_sub(sel_len[m]);
            let mn = sel_min[m];
            let skip_e = chosen_top1[m];
            let mut cands = [(0usize, 0.0f32, f32::NEG_INFINITY); 16];
            let mut clen = 0usize;
            if need > 0 {
                for i in 0..e_count {
                    if i == skip_e {
                        continue;
                    }
                    let sel = if use_stack { sel_stack[m][i] } else { sel_heap[m * e_count + i] };
                    let s = if use_stack { s_stack[m][i] } else { s_heap[m * e_count + i] };
                    let rel = (sel - mn).max(0.0);
                    let mult = if self.vram_has(layer, i) {
                        vram_mult
                    } else if batch_eps > 0.0 && bit_has(&batch_committed, i) {
                        // v9.6 Zero-Marginal-Cost Pricing: an expert ALREADY committed by an earlier
                        // token in this verify batch costs 0.00 ms PCIe and 0.00 ms NVMe (identical to VRAM)!
                        batch_mult.max(ram_mult)
                    } else if self.ram_has(layer, i) {
                        if n > 1 && batch_eps > 0.0 && i < 384 && batch_votes[i] >= 2 {
                            ram_shared_mult
                        } else {
                            ram_mult
                        }
                    } else if n > 1 && batch_eps > 0.0 && i < 384 && batch_votes[i] >= 2 {
                        nvme_shared_mult
                    } else {
                        nvme_scale
                    };
                    insert_topk(&mut cands, &mut clen, need, (i, s, rel * mult));
                }
                for idx in 0..clen {
                    let (eid, s, _) = cands[idx];
                    let pos = sel_len[m];
                    sel_toks[m][pos] = (eid, s);
                    sel_len[m] = pos + 1;
                    bit_set(&mut batch_committed, eid);
                }
            }
            let mut sum = 0.0f32;
            for idx in 0..sel_len[m] {
                sum += sel_toks[m][idx].1;
            }
            let inv = scale / (sum + 1e-20);
            for idx in 0..sel_len[m] {
                let (eid, s) = sel_toks[m][idx];
                add_weight(&mut out, eid, m, s * inv);
            }
        }
        out.sort_unstable_by_key(|x| x.0);
        out
    }

    fn promote_to_vram_lru(&mut self, key: (usize, usize), s_idx: usize, min_evict_tick: u64) {
        let (layer, eid) = key;
        let base = self.vram_layer_offsets[layer];
        let end = self.vram_layer_offsets[layer + 1];
        if base >= end || self.vram_has(layer, eid) {
            return;
        }
        let e_count = self.cfg.n_routed_experts;
        let cand_freq = self.expert_freq[layer * e_count + eid];

        let mut victim: Option<usize> = None;
        let mut worst = (u32::MAX, u64::MAX);
        for i in base..end {
            let e = &self.vram_lru[i];
            if e.key.is_none() {
                victim = Some(i);
                worst = (0, 0);
                break;
            }
            if e.last_tick < min_evict_tick {
                let (ol, oe) = e.key.unwrap();
                let sc = (self.expert_freq[ol * e_count + oe], e.last_tick);
                if sc < worst {
                    worst = sc;
                    victim = Some(i);
                }
            }
        }
        let Some(vi) = victim else { return };
        if self.vram_lru[vi].key.is_some() && cand_freq < worst.0 {
            return;
        }
        if let Some(old) = self.vram_lru[vi].key.take() {
            self.vram_map.remove(&old);
            self.set_vram_bit(old.0, old.1, false);
        }
        std::mem::swap(&mut self.vram_lru[vi].gpu, &mut self.dma_ring[s_idx].gpu);
        self.tick += 1;
        self.vram_lru[vi].key = Some(key);
        self.vram_lru[vi].last_tick = self.tick;
        self.vram_map.insert(key, vi);
        self.set_vram_bit(layer, eid, true);
    }

    /// Reserve an exclusive Tier-1 RAM slab victim slot BEFORE dispatching NVMe I/O so NVMe workers
    /// read DIRECTLY into the `cuMemHostRegister_v2`-pinned slab (eliminating `admit = 2-5s` CPU memcpy!).
    fn reserve_ram_victim_slot(
        &mut self,
        key: (usize, usize),
        layer_tick: u64,
        freq_bonus: u32,
    ) -> Option<usize> {
        let (layer, eid) = key;
        if self.ram_slots_per_layer == 0 || self.ram_has(layer, eid) {
            return None;
        }
        let e_count = self.cfg.n_routed_experts;
        let cand_freq = self.expert_freq[layer * e_count + eid].saturating_add(freq_bonus);
        let base = layer * self.ram_slots_per_layer;
        let end = base + self.ram_slots_per_layer;

        let mut victim: Option<usize> = None;
        let mut worst: (u8, u32, u64) = (u8::MAX, u32::MAX, u64::MAX);
        for i in base..end {
            let e = &self.ram_lru[i];
            if e.key.is_none() {
                if e.last_tick < layer_tick {
                    victim = Some(i);
                    worst = (0, 0, 0);
                    break;
                }
                continue;
            }
            if e.last_tick < layer_tick {
                let (ol, oe) = e.key.unwrap();
                let freq = self.expert_freq[ol * e_count + oe];
                let sc = if self.vram_has(ol, oe) {
                    (0u8, u32::MAX - freq, e.last_tick)
                } else {
                    (1u8, freq, e.last_tick)
                };
                if sc < worst {
                    worst = sc;
                    victim = Some(i);
                }
            }
        }
        let vi = victim?;
        if self.ram_lru[vi].key.is_some() && worst.0 > 0 && cand_freq < worst.1 {
            return None;
        }
        if let Some(old) = self.ram_lru[vi].key.take() {
            self.ram_map.remove(&old);
            self.set_ram_bit(old.0, old.1, false);
        }
        self.ram_lru[vi].last_tick = layer_tick;
        Some(vi)
    }

    /// Drain an `InFlightPrefetch` safely and either admit completed direct-to-RAM prefetches into Tier-1 RAM
    /// (free warm RAM population even on PredA false positives!) or unlock reserved `u64::MAX` slots.
    fn release_prefetch(&mut self, pf_opt: Option<InFlightPrefetch>) {
        let Some(mut pf) = pf_opt else { return };
        while pf.remaining > 0 {
            match pf.rx.recv() {
                Ok((p_idx, res)) => {
                    pf.remaining -= 1;
                    pf.rem_parts[p_idx] = pf.rem_parts[p_idx].saturating_sub(1);
                    if res.is_err() {
                        pf.ok[p_idx] = false;
                    }
                }
                Err(_) => {
                    pf.remaining = 0;
                    break;
                }
            }
        }
        let l = pf.target_layer;
        for (p_idx, &eid) in pf.eids.iter().enumerate() {
            if let Some(s_id) = pf.slab_ids[p_idx].take() {
                self.prefetch_slab_busy &= !(1u32 << s_id);
            }
            if let Some(vi) = pf.ram_vis[p_idx] {
                if !pf.admitted[p_idx] {
                    if pf.ok[p_idx] && pf.rem_parts[p_idx] == 0 && !self.ram_has(l, eid) {
                        self.tick += 1;
                        self.ram_lru[vi].key = Some((l, eid));
                        self.ram_lru[vi].last_tick = self.tick;
                        self.ram_map.insert((l, eid), vi);
                        self.set_ram_bit(l, eid, true);
                    } else {
                        self.ram_lru[vi].key = None;
                        self.ram_lru[vi].last_tick = 0;
                    }
                    pf.admitted[p_idx] = true;
                }
            }
        }
    }

    /// v9.0 Non-Blocking Prefetch Reap: drains completed messages via `try_recv()` without ever blocking
    /// the CPU inside the 40-layer loop! Returns `true` when fully drained and RAM/prefetch slabs released.
    fn try_release_prefetch(&mut self, pf: &mut InFlightPrefetch) -> bool {
        while pf.remaining > 0 {
            match pf.rx.try_recv() {
                Ok((p_idx, res)) => {
                    pf.remaining -= 1;
                    pf.rem_parts[p_idx] = pf.rem_parts[p_idx].saturating_sub(1);
                    if res.is_err() {
                        pf.ok[p_idx] = false;
                    }
                }
                Err(mpsc::TryRecvError::Empty) => return false,
                Err(mpsc::TryRecvError::Disconnected) => {
                    pf.remaining = 0;
                    break;
                }
            }
        }
        let l = pf.target_layer;
        for (p_idx, &eid) in pf.eids.iter().enumerate() {
            if let Some(s_id) = pf.slab_ids[p_idx].take() {
                self.prefetch_slab_busy &= !(1u32 << s_id);
            }
            if let Some(vi) = pf.ram_vis[p_idx] {
                if !pf.admitted[p_idx] {
                    if pf.ok[p_idx] && pf.rem_parts[p_idx] == 0 && !self.ram_has(l, eid) {
                        self.tick += 1;
                        self.ram_lru[vi].key = Some((l, eid));
                        self.ram_lru[vi].last_tick = self.tick;
                        self.ram_map.insert((l, eid), vi);
                        self.set_ram_bit(l, eid, true);
                    } else {
                        self.ram_lru[vi].key = None;
                        self.ram_lru[vi].last_tick = 0;
                    }
                    pf.admitted[p_idx] = true;
                }
            }
        }
        true
    }

    /// v9.6 Race-Free Adaptive Helper: submit cancelable speculative NVMe prefetch for layer `nl`,
    /// allocating an exclusive `prefetch_slab` from `prefetch_slab_busy` (0 buffer-aliasing races!).
    /// Uses `pf_parts = 2` (7/10 workers -> ~1.4 ms, hidden inside `router_sync`) when Layer `l` has
    /// NO urgent NVMe misses (`urgent_empty`), and `pf_parts = 1` (4/10 workers) otherwise!
    fn submit_pred_prefetch(
        &mut self,
        nl: usize,
        _nbank: usize,
        cands: &[(usize, u32, f32)],
        layer_tick: u64,
        urgent_empty: bool,
    ) -> Result<Option<InFlightPrefetch>, BackendError> {
        if cands.is_empty() {
            return Ok(None);
        }
        let e_count = self.cfg.n_routed_experts;
        let pf_parts = if urgent_empty && cands.len() <= 1 {
            2usize
        } else {
            1usize
        };
        let (pf_tx, pf_rx) = mpsc::channel::<(usize, Result<(), BackendError>)>();
        let mut pf_eids = Vec::with_capacity(cands.len());
        let mut ram_vis = [None; 4];
        let mut slab_ids = [None; 4];
        let mut cancel_arr: [Option<Arc<AtomicBool>>; 4] = [None, None, None, None];
        let mut rem_parts_pf = [0usize; 4];
        let mut total_msgs = 0usize;
        let nl_ram_reg = self
            .ram_slabs
            .get(nl)
            .map(|s| s.is_registered())
            .unwrap_or(false);
        for &(peid, _, _) in cands.iter() {
            let p_idx = pf_eids.len();
            if p_idx >= 4 {
                break;
            }
            let opt_vi = if nl_ram_reg {
                self.reserve_ram_victim_slot((nl, peid), layer_tick, 0)
            } else {
                None
            };
            let (dst_ptr, dst_len) = if let Some(vi) = opt_vi {
                self.ram_lru[vi].last_tick = u64::MAX;
                ram_vis[p_idx] = Some(vi);
                let ram_off = (vi - nl * self.ram_slots_per_layer) * self.ram_slot_stride;
                let p = unsafe { self.ram_slabs[nl].raw_mut_ptr().add(ram_off) } as usize;
                (p, self.ram_slot_stride)
            } else {
                let mut free_slab = None;
                for s in 0..self.prefetch_slabs.len().min(16) {
                    if (self.prefetch_slab_busy & (1u32 << s)) == 0 {
                        free_slab = Some(s);
                        break;
                    }
                }
                let Some(slab_idx) = free_slab else {
                    continue;
                };
                self.prefetch_slab_busy |= 1u32 << slab_idx;
                slab_ids[p_idx] = Some(slab_idx);
                if self.prefetch_dma_in_flight[slab_idx] {
                    self.nv.drv.sync_event(self.prefetch_dma_ev[slab_idx])?;
                    self.prefetch_dma_in_flight[slab_idx] = false;
                }
                (
                    self.prefetch_slabs[slab_idx].raw_mut_ptr() as usize,
                    self.prefetch_slabs[slab_idx].len(),
                )
            };
            let flag = Arc::new(AtomicBool::new(false));
            let use_mm = self.use_standby_mmap(nl, peid);
            let msgs = self.nvme_pool.submit_expert_direct_cancelable(
                &self.expert_meta[nl * e_count + peid],
                dst_ptr,
                dst_len,
                pf_parts,
                p_idx,
                &pf_tx,
                true,
                Some(Arc::clone(&flag)),
                use_mm,
            );
            cancel_arr[p_idx] = Some(flag);
            rem_parts_pf[p_idx] = msgs;
            total_msgs += msgs;
            pf_eids.push(peid);
        }
        if pf_eids.is_empty() {
            return Ok(None);
        }
        self.prof_pf_sent += pf_eids.len() as u64;
        Ok(Some(InFlightPrefetch {
            target_layer: nl,
            eids: pf_eids,
            ram_vis,
            slab_ids,
            cancel: cancel_arr,
            rx: pf_rx,
            rem_parts: rem_parts_pf,
            ok: [true; 4],
            admitted: [false; 4],
            remaining: total_msgs,
        }))
    }

    fn admit_to_ram_lru_from_slot(
        &mut self,
        key: (usize, usize),
        s_idx: usize,
        sz: usize,
        min_evict_tick: u64,
    ) {
        let (layer, eid) = key;
        if self.ram_slots_per_layer == 0 || self.ram_has(layer, eid) {
            return;
        }
        let e_count = self.cfg.n_routed_experts;
        let cand_freq = self.expert_freq[layer * e_count + eid];
        let base = layer * self.ram_slots_per_layer;
        let end = base + self.ram_slots_per_layer;

        let mut victim: Option<usize> = None;
        let mut worst: (u8, u32, u64) = (u8::MAX, u32::MAX, u64::MAX);
        for i in base..end {
            let e = &self.ram_lru[i];
            if e.key.is_none() {
                if e.last_tick < min_evict_tick {
                    victim = Some(i);
                    worst = (0, 0, 0);
                    break;
                }
                continue;
            }
            // Never evict a slot read by zero-copy PCIe DMA in the current layer!
            if e.last_tick < min_evict_tick {
                let (ol, oe) = e.key.unwrap();
                let freq = self.expert_freq[ol * e_count + oe];
                let sc = if self.vram_has(ol, oe) {
                    (0u8, u32::MAX - freq, e.last_tick)
                } else {
                    (1u8, freq, e.last_tick)
                };
                if sc < worst {
                    worst = sc;
                    victim = Some(i);
                }
            }
        }
        let Some(vi) = victim else { return };
        if self.ram_lru[vi].key.is_some() && worst.0 > 0 && cand_freq < worst.1 {
            return;
        }
        if let Some(old) = self.ram_lru[vi].key.take() {
            self.ram_map.remove(&old);
            self.set_ram_bit(old.0, old.1, false);
        }
        let slot_in_layer = vi - base;
        let ram_off = slot_in_layer * self.ram_slot_stride;
        let len = sz.min(self.ram_slot_stride);
        let src = &self.dma_ring[s_idx].pinned.as_slice()[..len];
        self.ram_slabs[layer].as_mut_slice()[ram_off..ram_off + len].copy_from_slice(src);
        self.tick += 1;
        self.ram_lru[vi].key = Some(key);
        self.ram_lru[vi].last_tick = self.tick;
        self.ram_map.insert(key, vi);
        self.set_ram_bit(layer, eid, true);
    }

    fn launch_exl3(
        &self,
        w: &Exl3LinearGpu,
        d_x: CuDevicePtr,
        d_y: CuDevicePtr,
        batch_m: u32,
    ) -> Result<(), BackendError> {
        if w.d_q4_scales != 0 && batch_m >= 1 && batch_m <= 8 {
            self.nv.launch_exl3_had128(
                d_x,
                self.d_x_rot,
                w.d_suh,
                w.in_dim,
                batch_m,
                0,
                self.stream_compute,
            )?;
            self.nv.launch_q4_tc_gemm_batch_stream(
                w.d_trellis,
                w.d_q4_scales,
                self.d_x_rot,
                self.d_y_rot,
                w.in_dim,
                w.out_dim,
                batch_m,
                self.stream_compute,
            )?;
            return self.nv.launch_exl3_had128(
                self.d_y_rot,
                d_y,
                w.d_svh,
                w.out_dim,
                batch_m,
                1,
                self.stream_compute,
            );
        }
        if batch_m >= 1
            && batch_m <= 8
            && w.out_dim % 128 == 0
            && self.nv.can_use_exl3_tc(w.packed_u16)
        {
            self.nv.launch_exl3_had128(
                d_x,
                self.d_x_rot,
                w.d_suh,
                w.in_dim,
                batch_m,
                0,
                self.stream_compute,
            )?;
            static SK_LIN: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
            let sk = *SK_LIN.get_or_init(|| {
                std::env::var("COCOON_4NB_SPLITK")
                    .ok()
                    .and_then(|v| v.parse::<u32>().ok())
                    .unwrap_or(4)
            });
            if sk >= 2 && w.out_dim == 5120 && w.in_dim >= 8192 {
                self.nv.launch_exl3_mul1_gemm_4nb_splitk_stream(
                    w.d_trellis,
                    self.d_x_rot,
                    self.d_y_rot,
                    w.in_dim,
                    w.out_dim,
                    w.packed_u16,
                    batch_m,
                    sk,
                    self.stream_compute,
                )?;
                return self.nv.launch_exl3_had128(
                    self.d_y_rot,
                    d_y,
                    w.d_svh,
                    w.out_dim,
                    batch_m,
                    1,
                    self.stream_compute,
                );
            }
            self.nv.launch_exl3_mul1_w2_had128_scatter_tc(
                w.d_trellis,
                self.d_x_rot,
                w.d_svh,
                d_y,
                w.in_dim,
                w.out_dim,
                w.packed_u16,
                batch_m,
                0,
                0,
                [1.0; 8],
                self.stream_compute,
            )
        } else {
            self.nv.launch_exl3_mul1_linear_stream(
                w.d_trellis,
                w.d_suh,
                w.d_svh,
                d_x,
                self.d_x_rot,
                self.d_y_rot,
                d_y,
                w.in_dim,
                w.out_dim,
                w.packed_u16,
                batch_m,
                self.stream_compute,
            )
        }
    }

    fn launch_routed_expert_meta(
        &self,
        meta: &RoutedExpertMeta,
        d_base: CuDevicePtr,
        w_arr: [f32; 8],
        n: usize,
    ) -> Result<(), BackendError> {
        let inter = self.cfg.moe_intermediate_size;
        let dim = self.cfg.hidden_size;

        // v8.1 5-Launch Ultra-Fused Routed Expert Path (down from 11 launches in v7.4!):
        //  1. `had128_gather_pre2`: reads `d_x` ONCE -> `H_128(x*w1.suh)` + `H_128(x*w3.suh)` (0 `d_x_pack`!)
        //  2. `dual_gemm_tc_int`: launches BOTH w1 & w3 in 1 single 288-CTA Tensor Core grid -> `d_gate`, `d_up`!
        //  3. `post_swiglu_pre`: fuses `H_128(gate)*w1.svh` + `H_128(up)*w3.svh` + ClampedSwiGLU + `w2.suh` + `H_128`!
        //  4. `gemm_tc_int`: w2 Tensor Core `mma.sync` -> `d_y_rot`!
        //  5. `had128_scatter_accum`: fuses `H_128(y)*w2.svh*router_w` + scattered accum into `d_sub_y`!
        let mut active_w = [0.0f32; 8];
        let mut slots_u32 = 0u32;
        let mut active_n = 0usize;
        for d in 0..n {
            if w_arr[d] != 0.0 {
                active_w[active_n] = w_arr[d];
                slots_u32 |= (d as u32) << (active_n * 4);
                active_n += 1;
            }
        }
        if active_n == 0 {
            return Ok(());
        }
        let run_m = active_n as u32;
        let o0 = meta.blob_off[0];
        let o1 = meta.blob_off[1];
        let o2 = meta.blob_off[2];
        let d_x_rot1 = self.d_x_rot;
        let d_x_rot2 = self.d_x_rot + (run_m as u64) * (meta.in_dims[0] as u64) * 4;

        self.nv.launch_exl3_had128_gather_pre2(
            self.d_x,
            d_x_rot1,
            d_x_rot2,
            d_base + o0[1] as u64,
            d_base + o1[1] as u64,
            meta.in_dims[0],
            run_m,
            slots_u32,
            self.stream_compute,
        )?;
        if self.nv.can_use_exl3_tc(meta.packed_u16s[0])
            && self.nv.can_use_exl3_tc(meta.packed_u16s[1])
            && meta.in_dims[0] == meta.in_dims[1]
        {
            self.nv.launch_exl3_mul1_dual_gemm_tc_int(
                d_base + o0[0] as u64,
                d_base + o1[0] as u64,
                d_x_rot1,
                d_x_rot2,
                self.d_gate,
                self.d_up,
                meta.in_dims[0],
                meta.out_dims[0],
                meta.out_dims[1],
                meta.packed_u16s[0],
                meta.packed_u16s[1],
                run_m,
                self.stream_compute,
            )?;
        } else {
            self.nv.launch_exl3_mul1_gemm_only_stream(
                d_base + o0[0] as u64,
                d_x_rot1,
                self.d_gate,
                meta.in_dims[0],
                meta.out_dims[0],
                meta.packed_u16s[0],
                run_m,
                self.stream_compute,
            )?;
            self.nv.launch_exl3_mul1_gemm_only_stream(
                d_base + o1[0] as u64,
                d_x_rot2,
                self.d_up,
                meta.in_dims[1],
                meta.out_dims[1],
                meta.packed_u16s[1],
                run_m,
                self.stream_compute,
            )?;
        }
        self.nv.launch_dsv41_post_swiglu_pre(
            self.d_gate,
            self.d_up,
            self.d_x_rot,
            d_base + o0[2] as u64,
            d_base + o1[2] as u64,
            d_base + o2[1] as u64,
            inter as u32,
            run_m,
            self.cfg.swiglu_limit,
            self.stream_compute,
        )?;
        static SOLO_W2: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
        // 0 = #38 fused 1-kernel (default on Windows WDDM: saves 1 launch/expert!),
        // 1 = #33 + #31 unfused, 2 = #53_sk4 + #54 + #31 (default on Linux: 202 GB/s!).
        let solo_w2 = *SOLO_W2.get_or_init(|| {
            std::env::var("COCOON_SOLO_W2_MODE")
                .ok()
                .and_then(|v| v.parse::<u32>().ok())
                .unwrap_or(if cfg!(windows) { 0 } else { 2 })
        });
        if self.nv.can_use_exl3_tc(meta.packed_u16s[2])
            && meta.out_dims[2] % 128 == 0
            && (meta.out_dims[2] >= 12288 || solo_w2 == 0)
        {
            self.nv.launch_exl3_mul1_w2_had128_scatter_tc(
                d_base + o2[0] as u64,
                self.d_x_rot,
                d_base + o2[2] as u64,
                self.d_sub_y,
                meta.in_dims[2],
                meta.out_dims[2],
                meta.packed_u16s[2],
                run_m,
                1,
                slots_u32,
                active_w,
                self.stream_compute,
            )
        } else {
            static SK: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
            let sk = *SK.get_or_init(|| {
                std::env::var("COCOON_4NB_SPLITK")
                    .ok()
                    .and_then(|v| v.parse::<u32>().ok())
                    .unwrap_or(4)
            });
            if solo_w2 == 2 && sk >= 2 && meta.out_dims[2] <= 5120 && meta.in_dims[2] >= 1024 {
                self.nv.launch_exl3_mul1_gemm_4nb_splitk_stream(
                    d_base + o2[0] as u64,
                    self.d_x_rot,
                    self.d_y_rot,
                    meta.in_dims[2],
                    meta.out_dims[2],
                    meta.packed_u16s[2],
                    run_m,
                    sk,
                    self.stream_compute,
                )?;
            } else {
                self.nv.launch_exl3_mul1_gemm_only_stream(
                    d_base + o2[0] as u64,
                    self.d_x_rot,
                    self.d_y_rot,
                    meta.in_dims[2],
                    meta.out_dims[2],
                    meta.packed_u16s[2],
                    run_m,
                    self.stream_compute,
                )?;
            }
            self.nv.launch_exl3_had128_scatter_accum(
                self.d_y_rot,
                self.d_sub_y,
                d_base + o2[2] as u64,
                dim as u32,
                run_m,
                slots_u32,
                active_w,
                self.stream_compute,
            )
        }
    }

    /// v11.0 Packed-Row Grouped Multi-Expert Launch: executes ALL TC-eligible experts in `items`
    /// with ONE 5-kernel GPU launch sequence (instead of `5 * items.len()` sequential launches!),
    /// aliasing the 6 compact scratch views cleanly inside `self.d_y_rot` (`+0.13 MiB` VRAM!).
    fn launch_routed_experts_grouped_items(
        &mut self,
        items: &[(&RoutedExpertMeta, CuDevicePtr, [f32; 8])],
        n: usize,
    ) -> Result<(), BackendError> {
        let dim = self.cfg.hidden_size;
        let inter = self.cfg.moe_intermediate_size;
        let max_rows = self.grp_max_rows;

        let mut descs: Vec<GroupedExpertDesc> = Vec::with_capacity(items.len());
        let mut fallbacks: Vec<(&RoutedExpertMeta, CuDevicePtr, [f32; 8])> = Vec::new();
        let mut row_off = 0u32;

        for &(meta, d_base, w_arr) in items {
            let mut active_w = [0.0f32; 8];
            let mut slots_u32 = 0u32;
            let mut run_m = 0u32;
            for d in 0..n {
                if w_arr[d] != 0.0 {
                    active_w[run_m as usize] = w_arr[d];
                    slots_u32 |= (d as u32) << (run_m * 4);
                    run_m += 1;
                }
            }
            if run_m == 0 {
                continue;
            }
            let tc_ok = self.nv.can_use_exl3_tc(meta.packed_u16s[0])
                && self.nv.can_use_exl3_tc(meta.packed_u16s[1])
                && self.nv.can_use_exl3_tc(meta.packed_u16s[2])
                && meta.in_dims[0] as usize == dim
                && meta.out_dims[0] as usize == inter
                && meta.in_dims[1] as usize == dim
                && meta.out_dims[1] as usize == inter
                && meta.in_dims[2] as usize == inter
                && meta.out_dims[2] as usize == dim
                && dim % 128 == 0
                && inter % 128 == 0;
            if !tc_ok || (row_off as usize) + (run_m as usize) > max_rows || descs.len() >= max_rows {
                fallbacks.push((meta, d_base, w_arr));
                continue;
            }
            let o0 = meta.blob_off[0];
            let o1 = meta.blob_off[1];
            let o2 = meta.blob_off[2];
            descs.push(GroupedExpertDesc {
                d_w1_tr: d_base + o0[0] as u64,
                d_w1_suh: d_base + o0[1] as u64,
                d_w1_svh: d_base + o0[2] as u64,
                d_w3_tr: d_base + o1[0] as u64,
                d_w3_suh: d_base + o1[1] as u64,
                d_w3_svh: d_base + o1[2] as u64,
                d_w2_tr: d_base + o2[0] as u64,
                d_w2_suh: d_base + o2[1] as u64,
                d_w2_svh: d_base + o2[2] as u64,
                packed0: meta.packed_u16s[0],
                packed1: meta.packed_u16s[1],
                packed2: meta.packed_u16s[2],
                row_off,
                run_m,
                slots_u32,
                w: active_w,
            });
            row_off += run_m;
        }

        if !descs.is_empty() {
            let desc_bytes = descs.len() * std::mem::size_of::<GroupedExpertDesc>();
            let slot_stride = max_rows * std::mem::size_of::<GroupedExpertDesc>();
            let slot_idx = self.grp_desc_slot & 63;
            self.grp_desc_slot = self.grp_desc_slot.wrapping_add(1);
            let slot_off = slot_idx * slot_stride;
            let h_dst = unsafe { (self.grp_desc_pinned.as_mut_ptr() as *mut u8).add(slot_off) };
            let d_dst = self.d_grp_desc + slot_off as u64;
            unsafe {
                std::ptr::copy_nonoverlapping(descs.as_ptr() as *const u8, h_dst, desc_bytes);
            }
            unsafe { self.nv.drv.upload_async_raw(
                d_dst,
                h_dst as *const std::ffi::c_void,
                desc_bytes,
                self.stream_compute,
            ) }?;
            let dim_blk = (max_rows * dim * 4) as u64;
            let inter_blk = (max_rows * inter * 4) as u64;
            let d_g_xr1 = self.d_y_rot;
            let d_g_xr2 = d_g_xr1 + dim_blk;
            let d_g_yr = d_g_xr2 + dim_blk;
            let d_g_gt = d_g_yr + dim_blk;
            let d_g_up = d_g_gt + inter_blk;
            let d_g_w2i = d_g_up + inter_blk;
            self.nv.launch_grouped_experts_5step(
                d_dst,
                self.d_x,
                d_g_xr1,
                d_g_xr2,
                d_g_gt,
                d_g_up,
                d_g_w2i,
                d_g_yr,
                self.d_sub_y,
                dim as u32,
                inter as u32,
                self.cfg.swiglu_limit,
                n as u32,
                descs.len() as u32,
                self.stream_compute,
            )?;
        }

        for (meta, d_base, w_arr) in fallbacks {
            self.launch_routed_expert_meta(meta, d_base, w_arr, n)?;
        }
        Ok(())
    }

    /// Placement- and EP-invariant grouped EXL3 routed expert launcher:
    /// runs the exact same 5-step TC pipeline for any subset size `items.len() >= 1` (flushing in
    /// `grp_max_rows` chunks if needed) and writes each active `(dst_m, rank_k)` into its disjoint
    /// slot in `self.d_moe_slots` (`[n, 8, dim]`).
    fn launch_routed_experts_grouped_slots(
        &mut self,
        items: &[(&RoutedExpertMeta, CuDevicePtr, [f32; 8], [u8; 8])],
        n: usize,
    ) -> Result<(), BackendError> {
        let dim = self.cfg.hidden_size;
        let inter = self.cfg.moe_intermediate_size;
        let max_rows = self.grp_max_rows;

        let mut descs: Vec<GroupedExpertDesc> = Vec::with_capacity(items.len());
        let mut ranks: Vec<u32> = Vec::with_capacity(items.len());
        let mut row_off = 0u32;

        let flush_batch = |this: &mut Self,
                           descs: &mut Vec<GroupedExpertDesc>,
                           ranks: &mut Vec<u32>,
                           row_off: &mut u32|
         -> Result<(), BackendError> {
            if descs.is_empty() {
                return Ok(());
            }
            let desc_bytes = descs.len() * std::mem::size_of::<GroupedExpertDesc>();
            let desc_stride = max_rows * std::mem::size_of::<GroupedExpertDesc>();
            let ranks_bytes = ranks.len() * 4;
            let ranks_stride = max_rows * 4;
            let slot_idx = this.grp_desc_slot & 63;
            this.grp_desc_slot = this.grp_desc_slot.wrapping_add(1);
            let h_desc = unsafe { (this.grp_desc_pinned.as_mut_ptr() as *mut u8).add(slot_idx * desc_stride) };
            let d_desc = this.d_grp_desc + (slot_idx * desc_stride) as u64;
            let h_ranks = unsafe { (this.grp_ranks_pinned.as_mut_ptr() as *mut u8).add(slot_idx * ranks_stride) };
            let d_ranks = this.d_grp_ranks + (slot_idx * ranks_stride) as u64;
            unsafe {
                std::ptr::copy_nonoverlapping(descs.as_ptr() as *const u8, h_desc, desc_bytes);
                std::ptr::copy_nonoverlapping(ranks.as_ptr() as *const u8, h_ranks, ranks_bytes);
                this.nv.drv.upload_async_raw(d_desc, h_desc as *const std::ffi::c_void, desc_bytes, this.stream_compute)?;
                this.nv.drv.upload_async_raw(d_ranks, h_ranks as *const std::ffi::c_void, ranks_bytes, this.stream_compute)?;
            }
            let dim_blk = (max_rows * dim * 4) as u64;
            let inter_blk = (max_rows * inter * 4) as u64;
            let d_g_xr1 = this.d_y_rot;
            let d_g_xr2 = d_g_xr1 + dim_blk;
            let d_g_yr = d_g_xr2 + dim_blk;
            let d_g_gt = d_g_yr + dim_blk;
            let d_g_up = d_g_gt + inter_blk;
            let d_g_w2i = d_g_up + inter_blk;
            this.nv.launch_grouped_experts_5step_slots(
                d_desc,
                d_ranks,
                this.d_x,
                d_g_xr1,
                d_g_xr2,
                d_g_gt,
                d_g_up,
                d_g_w2i,
                d_g_yr,
                this.d_moe_slots,
                dim as u32,
                inter as u32,
                this.cfg.swiglu_limit,
                n as u32,
                descs.len() as u32,
                this.stream_compute,
            )?;
            descs.clear();
            ranks.clear();
            *row_off = 0;
            Ok(())
        };

        for &(meta, d_base, w_arr, rk_arr) in items {
            let mut active_w = [0.0f32; 8];
            let mut slots_u32 = 0u32;
            let mut ranks_u32 = 0u32;
            let mut run_m = 0u32;
            for d in 0..n {
                if w_arr[d] != 0.0 {
                    active_w[run_m as usize] = w_arr[d];
                    slots_u32 |= (d as u32) << (run_m * 4);
                    ranks_u32 |= ((rk_arr[d] as u32) & 15) << (run_m * 4);
                    run_m += 1;
                }
            }
            if run_m == 0 {
                continue;
            }
            if (row_off as usize) + (run_m as usize) > max_rows || descs.len() >= max_rows {
                flush_batch(self, &mut descs, &mut ranks, &mut row_off)?;
            }
            let o0 = meta.blob_off[0];
            let o1 = meta.blob_off[1];
            let o2 = meta.blob_off[2];
            descs.push(GroupedExpertDesc {
                d_w1_tr: d_base + o0[0] as u64,
                d_w1_suh: d_base + o0[1] as u64,
                d_w1_svh: d_base + o0[2] as u64,
                d_w3_tr: d_base + o1[0] as u64,
                d_w3_suh: d_base + o1[1] as u64,
                d_w3_svh: d_base + o1[2] as u64,
                d_w2_tr: d_base + o2[0] as u64,
                d_w2_suh: d_base + o2[1] as u64,
                d_w2_svh: d_base + o2[2] as u64,
                packed0: meta.packed_u16s[0],
                packed1: meta.packed_u16s[1],
                packed2: meta.packed_u16s[2],
                row_off,
                run_m,
                slots_u32,
                w: active_w,
            });
            ranks.push(ranks_u32);
            row_off += run_m;
        }
        flush_batch(self, &mut descs, &mut ranks, &mut row_off)
    }

    fn launch_routed_expert_slot(
        &mut self,
        layer: usize,
        eid: usize,
        d_base: CuDevicePtr,
        w_arr: [f32; 8],
        rk_arr: [u8; 8],
        n: usize,
    ) -> Result<(), BackendError> {
        let meta = self.expert_meta[layer * self.cfg.n_routed_experts + eid].clone();
        self.launch_routed_experts_grouped_slots(&[(&meta, d_base, w_arr, rk_arr)], n)
    }

    /// v8.7 4-Launch Ultra-Fused Shared Expert Path (main 40 layers + DSpark 3 blocks)!
    fn launch_shared_expert(
        &self,
        w1: &Exl3LinearGpu,
        w3: &Exl3LinearGpu,
        w2: &Exl3LinearGpu,
        n: usize,
    ) -> Result<(), BackendError> {
        let m = n as u32;
        let d_x_rot1 = self.d_x_rot;
        let d_x_rot2 = self.d_x_rot + (m as u64) * (w1.in_dim as u64) * 4;
        self.nv.launch_exl3_had128_gather_pre2(
            self.d_x,
            d_x_rot1,
            d_x_rot2,
            w1.d_suh,
            w3.d_suh,
            w1.in_dim,
            m,
            0x7654_3210,
            self.stream_compute,
        )?;
        if w1.d_q4_scales != 0 || w3.d_q4_scales != 0 {
            if w1.d_q4_scales != 0 {
                self.nv.launch_q4_tc_gemm_batch_stream(
                    w1.d_trellis,
                    w1.d_q4_scales,
                    d_x_rot1,
                    self.d_gate,
                    w1.in_dim,
                    w1.out_dim,
                    m,
                    self.stream_compute,
                )?;
            } else {
                self.nv.launch_exl3_mul1_gemm_only_stream(
                    w1.d_trellis,
                    d_x_rot1,
                    self.d_gate,
                    w1.in_dim,
                    w1.out_dim,
                    w1.packed_u16,
                    m,
                    self.stream_compute,
                )?;
            }
            if w3.d_q4_scales != 0 {
                self.nv.launch_q4_tc_gemm_batch_stream(
                    w3.d_trellis,
                    w3.d_q4_scales,
                    d_x_rot2,
                    self.d_up,
                    w3.in_dim,
                    w3.out_dim,
                    m,
                    self.stream_compute,
                )?;
            } else {
                self.nv.launch_exl3_mul1_gemm_only_stream(
                    w3.d_trellis,
                    d_x_rot2,
                    self.d_up,
                    w3.in_dim,
                    w3.out_dim,
                    w3.packed_u16,
                    m,
                    self.stream_compute,
                )?;
            }
        } else if self.nv.can_use_exl3_tc(w1.packed_u16)
            && self.nv.can_use_exl3_tc(w3.packed_u16)
            && w1.in_dim == w3.in_dim
        {
            self.nv.launch_exl3_mul1_dual_gemm_tc_int(
                w1.d_trellis,
                w3.d_trellis,
                d_x_rot1,
                d_x_rot2,
                self.d_gate,
                self.d_up,
                w1.in_dim,
                w1.out_dim,
                w3.out_dim,
                w1.packed_u16,
                w3.packed_u16,
                m,
                self.stream_compute,
            )?;
        } else {
            self.nv.launch_exl3_mul1_gemm_only_stream(
                w1.d_trellis,
                d_x_rot1,
                self.d_gate,
                w1.in_dim,
                w1.out_dim,
                w1.packed_u16,
                m,
                self.stream_compute,
            )?;
            self.nv.launch_exl3_mul1_gemm_only_stream(
                w3.d_trellis,
                d_x_rot2,
                self.d_up,
                w3.in_dim,
                w3.out_dim,
                w3.packed_u16,
                m,
                self.stream_compute,
            )?;
        }
        self.nv.launch_dsv41_post_swiglu_pre(
            self.d_gate,
            self.d_up,
            self.d_x_rot,
            w1.d_svh,
            w3.d_svh,
            w2.d_suh,
            w1.out_dim,
            m,
            self.cfg.swiglu_limit,
            self.stream_compute,
        )?;
        if w2.d_q4_scales != 0 {
            self.nv.launch_q4_tc_gemm_batch_stream(
                w2.d_trellis,
                w2.d_q4_scales,
                self.d_x_rot,
                self.d_y_rot,
                w2.in_dim,
                w2.out_dim,
                m,
                self.stream_compute,
            )?;
            self.nv.launch_exl3_had128(
                self.d_y_rot,
                self.d_sub_y,
                w2.d_svh,
                w2.out_dim,
                m,
                1,
                self.stream_compute,
            )
        } else if self.nv.can_use_exl3_tc(w2.packed_u16)
            && w2.out_dim >= 12288
            && w2.out_dim % 128 == 0
        {
            self.nv.launch_exl3_mul1_w2_had128_scatter_tc(
                w2.d_trellis,
                self.d_x_rot,
                w2.d_svh,
                self.d_sub_y,
                w2.in_dim,
                w2.out_dim,
                w2.packed_u16,
                m,
                0,
                0,
                [1.0; 8],
                self.stream_compute,
            )
        } else {
            static SK_SH: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
            let sk = *SK_SH.get_or_init(|| {
                std::env::var("COCOON_4NB_SPLITK")
                    .ok()
                    .and_then(|v| v.parse::<u32>().ok())
                    .unwrap_or(4)
            });
            if sk >= 2 && w2.out_dim <= 5120 && w2.in_dim >= 1024 {
                self.nv.launch_exl3_mul1_gemm_4nb_splitk_stream(
                    w2.d_trellis,
                    self.d_x_rot,
                    self.d_y_rot,
                    w2.in_dim,
                    w2.out_dim,
                    w2.packed_u16,
                    m,
                    sk,
                    self.stream_compute,
                )?;
            } else {
                self.nv.launch_exl3_mul1_gemm_only_stream(
                    w2.d_trellis,
                    self.d_x_rot,
                    self.d_y_rot,
                    w2.in_dim,
                    w2.out_dim,
                    w2.packed_u16,
                    m,
                    self.stream_compute,
                )?;
            }
            self.nv.launch_exl3_had128(
                self.d_y_rot,
                self.d_sub_y,
                w2.d_svh,
                w2.out_dim,
                m,
                1,
                self.stream_compute,
            )
        }
    }

    /// v8.6 Ultra-Fused `wq_a + wkv` Dual Tensor Core Projection + Fused `qa` RMSNorm +
    /// Quad-Fused `kv` Post-Had + RMSNorm + Forward RoPE + Ring-KV Store (9 launches + 1 DtoD -> 4 launches!)
    #[allow(clippy::too_many_arguments)]
    fn launch_wq_a_wkv_fused(
        &self,
        wq_a: &Exl3LinearGpu,
        d_q_norm: CuDevicePtr,
        wkv: &Exl3LinearGpu,
        d_kv_norm: CuDevicePtr,
        d_ring_kv: CuDevicePtr, // 0 to skip ring store (DSpark draft)
        d_cos: CuDevicePtr,
        d_sin: CuDevicePtr,
        d_ubo: CuDevicePtr,
        base_pos: u32,
        n: usize,
    ) -> Result<(), BackendError> {
        let m = n as u32;
        let hd = self.cfg.head_dim;
        let rd = self.cfg.qk_rope_head_dim;
        let eps = self.cfg.rms_norm_eps;
        let can_fuse_qa = wq_a.out_dim % 128 == 0 && wq_a.out_dim <= 4096;
        let can_fuse_kv = hd == 512 && rd == 64 && wkv.out_dim == 512;
        if (wq_a.d_q4_scales != 0
            || wkv.d_q4_scales != 0
            || (self.nv.can_use_exl3_tc(wq_a.packed_u16) && self.nv.can_use_exl3_tc(wkv.packed_u16)))
            && wq_a.in_dim == wkv.in_dim
        {
            let d_x_rot1 = self.d_x_rot;
            let d_x_rot2 = self.d_x_rot + (m as u64) * (wq_a.in_dim as u64) * 4;
            let d_y_rot1 = self.d_y_rot;
            let d_y_rot2 = self.d_y_rot + (m as u64) * (wq_a.out_dim as u64) * 4;
            self.nv.launch_exl3_had128_gather_pre2(
                self.d_x,
                d_x_rot1,
                d_x_rot2,
                wq_a.d_suh,
                wkv.d_suh,
                wq_a.in_dim,
                m,
                0x7654_3210,
                self.stream_compute,
            )?;
            if wq_a.d_q4_scales != 0 || wkv.d_q4_scales != 0 {
                if wq_a.d_q4_scales != 0 {
                    self.nv.launch_q4_tc_gemm_batch_stream(
                        wq_a.d_trellis,
                        wq_a.d_q4_scales,
                        d_x_rot1,
                        d_y_rot1,
                        wq_a.in_dim,
                        wq_a.out_dim,
                        m,
                        self.stream_compute,
                    )?;
                } else {
                    self.nv.launch_exl3_mul1_gemm_only_stream(
                        wq_a.d_trellis,
                        d_x_rot1,
                        d_y_rot1,
                        wq_a.in_dim,
                        wq_a.out_dim,
                        wq_a.packed_u16,
                        m,
                        self.stream_compute,
                    )?;
                }
                if wkv.d_q4_scales != 0 {
                    self.nv.launch_q4_tc_gemm_batch_stream(
                        wkv.d_trellis,
                        wkv.d_q4_scales,
                        d_x_rot2,
                        d_y_rot2,
                        wkv.in_dim,
                        wkv.out_dim,
                        m,
                        self.stream_compute,
                    )?;
                } else {
                    self.nv.launch_exl3_mul1_gemm_only_stream(
                        wkv.d_trellis,
                        d_x_rot2,
                        d_y_rot2,
                        wkv.in_dim,
                        wkv.out_dim,
                        wkv.packed_u16,
                        m,
                        self.stream_compute,
                    )?;
                }
            } else {
                self.nv.launch_exl3_mul1_dual_gemm_tc_int(
                    wq_a.d_trellis,
                    wkv.d_trellis,
                    d_x_rot1,
                    d_x_rot2,
                    d_y_rot1,
                    d_y_rot2,
                    wq_a.in_dim,
                    wq_a.out_dim,
                    wkv.out_dim,
                    wq_a.packed_u16,
                    wkv.packed_u16,
                    m,
                    self.stream_compute,
                )?;
            }
            if can_fuse_qa {
                self.nv.launch_exl3_had128_post_rmsnorm(
                    d_y_rot1,
                    wq_a.d_svh,
                    d_q_norm,
                    self.d_qa,
                    wq_a.out_dim,
                    eps,
                    m,
                    self.stream_compute,
                )?;
            } else {
                self.nv.launch_exl3_had128(
                    d_y_rot1,
                    self.d_qa,
                    wq_a.d_svh,
                    wq_a.out_dim,
                    m,
                    1,
                    self.stream_compute,
                )?;
                self.nv.launch_rmsnorm(
                    self.d_qa,
                    d_q_norm,
                    self.d_qa,
                    wq_a.out_dim,
                    eps,
                    m,
                    self.stream_compute,
                )?;
            }
            if can_fuse_kv {
                self.nv.launch_dsv41_kv_had128_rmsnorm_rope_store(
                    d_y_rot2,
                    wkv.d_svh,
                    d_kv_norm,
                    self.d_kv,
                    d_ring_kv,
                    d_cos,
                    d_sin,
                    d_ubo,
                    base_pos,
                    self.ring_size as u32,
                    eps,
                    m,
                    self.stream_compute,
                )
            } else {
                self.nv.launch_exl3_had128(
                    d_y_rot2,
                    self.d_kv,
                    wkv.d_svh,
                    wkv.out_dim,
                    m,
                    1,
                    self.stream_compute,
                )?;
                self.nv.launch_rmsnorm(
                    self.d_kv,
                    d_kv_norm,
                    self.d_kv,
                    hd as u32,
                    eps,
                    m,
                    self.stream_compute,
                )?;
                self.nv.launch_dsv41_rope_tail_ubo(
                    self.d_kv,
                    d_cos,
                    d_sin,
                    base_pos,
                    d_ubo,
                    m,
                    1,
                    hd as u32,
                    rd as u32,
                    false,
                    self.stream_compute,
                )?;
                if d_ring_kv != 0 {
                    for mi in 0..n {
                        let slot = (base_pos as usize + mi) % self.ring_size;
                        self.nv.drv.copy_dtod_async(
                            d_ring_kv + (slot * hd * 4) as u64,
                            self.d_kv + (mi * hd * 4) as u64,
                            hd * 4,
                            self.stream_compute,
                        )?;
                    }
                }
                Ok(())
            }
        } else {
            self.launch_exl3(wq_a, self.d_x, self.d_qa, m)?;
            self.nv.launch_rmsnorm(
                self.d_qa,
                d_q_norm,
                self.d_qa,
                wq_a.out_dim,
                eps,
                m,
                self.stream_compute,
            )?;
            self.launch_exl3(wkv, self.d_x, self.d_kv, m)?;
            self.nv.launch_rmsnorm(
                self.d_kv,
                d_kv_norm,
                self.d_kv,
                hd as u32,
                eps,
                m,
                self.stream_compute,
            )?;
            self.nv.launch_dsv41_rope_tail_ubo(
                self.d_kv,
                d_cos,
                d_sin,
                base_pos,
                d_ubo,
                m,
                1,
                hd as u32,
                rd as u32,
                false,
                self.stream_compute,
            )?;
            if d_ring_kv != 0 {
                for mi in 0..n {
                    let slot = (base_pos as usize + mi) % self.ring_size;
                    self.nv.drv.copy_dtod_async(
                        d_ring_kv + (slot * hd * 4) as u64,
                        self.d_kv + (mi * hd * 4) as u64,
                        hd * 4,
                        self.stream_compute,
                    )?;
                }
            }
            Ok(())
        }
    }

    fn launch_routed_expert(
        &self,
        layer: usize,
        eid: usize,
        d_base: CuDevicePtr,
        w_arr: [f32; 8],
        n: usize,
    ) -> Result<(), BackendError> {
        let e_count = self.cfg.n_routed_experts;
        let meta = &self.expert_meta[layer * e_count + eid];
        self.launch_routed_expert_meta(meta, d_base, w_arr, n)
    }

    /// **ZERO-SYNC** on-GPU `hc_mixes` (v8.6 Q8 high-occupancy 256-thread wide GEMM!) + 20-iter Sinkhorn
    /// on `d_h [n, 4, D]` -> writes `d_pre_out`, `d_hc_post`, `d_hc_comb` directly in VRAM!
    fn launch_hc_mixes(
        &self,
        d_h: CuDevicePtr,
        params: &MhcParamsGpu,
        d_pre_out: CuDevicePtr,
        n: usize,
    ) -> Result<(), BackendError> {
        let wide = 4 * self.cfg.hidden_size;
        self.nv.launch_q8_gemm_batch_wide_stream(
            params.d_fn,
            params.d_fn_s,
            d_h,
            self.d_hc_mix,
            24,
            wide as u32,
            n as u32,
            self.stream_compute,
        )?;
        self.nv.launch_dsv41_mhc_sinkhorn(
            d_h,
            self.d_hc_mix,
            params.d_sb,
            d_pre_out,
            self.d_hc_post,
            self.d_hc_comb,
            wide as u32,
            self.cfg.rms_norm_eps,
            self.cfg.hc_eps,
            self.cfg.hc_sinkhorn_iters as u32,
            n as u32,
            self.stream_compute,
        )
    }

    /// v8.6 Grouped `wo_a[0..7]` + `wo_b` FUSED directly into `dsv41_had128_post_mhc_post_f32`!
    /// Eliminates `wo_b` post-Hadamard launch AND never writes/reads `d_sub_y` in attention!
    fn run_wo_ab_mhc_post(
        &self,
        wo_a: &GroupedExl3Gpu,
        wo_b: &Exl3LinearGpu,
        d_h_in: CuDevicePtr,
        d_h_out: CuDevicePtr,
        n: usize,
    ) -> Result<(), BackendError> {
        let o_groups = wo_a.o_groups;
        let slice_in = wo_a.in_dim as usize;
        let slice_out = wo_a.out_dim as usize;
        if wo_a.can_group {
            self.nv.launch_exl3_had128_grouped_strided(
                self.d_attn_o,
                self.d_wo_slice_in,
                wo_a.d_suh_all,
                o_groups as u32,
                wo_a.in_dim,
                n as u32,
                0,
                self.stream_compute,
            )?;
            self.nv.launch_exl3_mul1_grouped_gemm_tc_int(
                wo_a.d_trellis_all,
                wo_a.d_slice_meta,
                self.d_wo_slice_in,
                self.d_wo_slice_out,
                o_groups as u32,
                wo_a.in_dim,
                wo_a.out_dim,
                n as u32,
                self.stream_compute,
            )?;
            self.nv.launch_exl3_had128_grouped_strided(
                self.d_wo_slice_out,
                self.d_wo_u,
                wo_a.d_svh_all,
                o_groups as u32,
                wo_a.out_dim,
                n as u32,
                1,
                self.stream_compute,
            )?;
        } else {
            if n > 1 {
                self.nv.launch_dsv41_transpose_2d(
                    self.d_attn_o,
                    self.d_wo_slice_in,
                    n as u32,
                    o_groups as u32,
                    slice_in as u32,
                    self.stream_compute,
                )?;
            }
            for g in 0..o_groups {
                let src = if n == 1 {
                    self.d_attn_o + (g * slice_in * 4) as u64
                } else {
                    self.d_wo_slice_in + (g * n * slice_in * 4) as u64
                };
                let dst = if n == 1 {
                    self.d_wo_u + (g * slice_out * 4) as u64
                } else {
                    self.d_wo_slice_out + (g * n * slice_out * 4) as u64
                };
                self.nv.launch_exl3_mul1_linear_stream(
                    wo_a.d_trellis_all + wo_a.trellis_offs[g],
                    wo_a.d_suh_all + (g * slice_in * 2) as u64,
                    wo_a.d_svh_all + (g * slice_out * 2) as u64,
                    src,
                    self.d_x_rot,
                    self.d_y_rot,
                    dst,
                    wo_a.in_dim,
                    wo_a.out_dim,
                    wo_a.packed_u16s[g],
                    n as u32,
                    self.stream_compute,
                )?;
            }
            if n > 1 {
                self.nv.launch_dsv41_transpose_2d(
                    self.d_wo_slice_out,
                    self.d_wo_u,
                    o_groups as u32,
                    n as u32,
                    slice_out as u32,
                    self.stream_compute,
                )?;
            }
        }
        // `wo_b` pre-had + gemm -> fused post-had + mhc_post directly into `d_h_out`!
        let m = n as u32;
        self.nv.launch_exl3_had128(
            self.d_wo_u,
            self.d_x_rot,
            wo_b.d_suh,
            wo_b.in_dim,
            m,
            0,
            self.stream_compute,
        )?;
        if wo_b.d_q4_scales != 0 {
            self.nv.launch_q4_tc_gemm_batch_stream(
                wo_b.d_trellis,
                wo_b.d_q4_scales,
                self.d_x_rot,
                self.d_y_rot,
                wo_b.in_dim,
                wo_b.out_dim,
                m,
                self.stream_compute,
            )?;
        } else if self.nv.can_use_exl3_tc(wo_b.packed_u16)
            && wo_b.out_dim % 128 == 0
            && m >= 1
            && m <= 8
            && std::env::var("COCOON_WOB_8NB").map(|v| v == "1").unwrap_or(false)
        {
            // v12.0 Zero-Cache-Line-Waste 8-Contiguous-nb `wo_b` (eliminates 37.5% 5-bpw waste on 1.05 GB/step!)
            self.nv.launch_exl3_mul1_w2_had128_scatter_tc(
                wo_b.d_trellis,
                self.d_x_rot,
                wo_b.d_svh,
                self.d_sub_y,
                wo_b.in_dim,
                wo_b.out_dim,
                wo_b.packed_u16,
                m,
                0,
                0,
                [1.0; 8],
                self.stream_compute,
            )?;
            return self.nv.launch_dsv41_mhc_post(
                d_h_in,
                self.d_sub_y,
                self.d_hc_post,
                self.d_hc_comb,
                d_h_out,
                wo_b.out_dim,
                m,
                self.stream_compute,
            );
        } else {
            static SK_WB: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
            let sk = *SK_WB.get_or_init(|| {
                std::env::var("COCOON_4NB_SPLITK")
                    .ok()
                    .and_then(|v| v.parse::<u32>().ok())
                    .unwrap_or(4)
            });
            if sk >= 2 && wo_b.out_dim <= 5120 && wo_b.in_dim >= 1024 {
                self.nv.launch_exl3_mul1_gemm_4nb_splitk_stream(
                    wo_b.d_trellis,
                    self.d_x_rot,
                    self.d_y_rot,
                    wo_b.in_dim,
                    wo_b.out_dim,
                    wo_b.packed_u16,
                    m,
                    sk,
                    self.stream_compute,
                )?;
            } else {
                self.nv.launch_exl3_mul1_gemm_only_stream(
                    wo_b.d_trellis,
                    self.d_x_rot,
                    self.d_y_rot,
                    wo_b.in_dim,
                    wo_b.out_dim,
                    wo_b.packed_u16,
                    m,
                    self.stream_compute,
                )?;
            }
        }
        self.nv.launch_dsv41_had128_post_mhc_post(
            self.d_y_rot,
            wo_b.d_svh,
            d_h_in,
            self.d_hc_post,
            self.d_hc_comb,
            d_h_out,
            wo_b.out_dim,
            m,
            self.stream_compute,
        )
    }

    /// v8.6 Static Layer `l` Attention + mHC + Router prefix (capturable into 1 single `CUgraphExec`!)
    /// Assumes `d_h_in == d_h_a`, `d_h_out == d_h_b` (always true at entry of every layer `l`!).
    #[allow(clippy::too_many_arguments)]
    fn launch_layer_attn_to_router(
        &self,
        l: usize,
        n: usize,
        d_cos: CuDevicePtr,
        d_sin: CuDevicePtr,
        d_ubo: CuDevicePtr,
        base_pos: u32,
        comp_ptr: CuDevicePtr,
        c_idx_base: CuDevicePtr,
        idx_stride_elems: u32,
        n_comp_arr: &[usize; 8],
        ubo_ncomp_off: u32,
        has_pred1: bool,
        has_pred2: bool,
    ) -> Result<(), BackendError> {
        let dim = self.cfg.hidden_size;
        let nh = self.cfg.num_attention_heads;
        let hd = self.cfg.head_dim;
        let rd = self.cfg.qk_rope_head_dim;
        let e_count = self.cfg.n_routed_experts;
        let eps = self.cfg.rms_norm_eps;
        let ly = &self.layers[l];

        // 2b. Attention mHC mixes + collapse + RMSNorm
        self.launch_hc_mixes(self.d_h_a, &ly.hc_attn, self.d_hc_pre_b, n)?;
        self.nv.launch_dsv41_mhc_collapse_rmsnorm(
            self.d_h_a,
            self.d_hc_pre_a,
            ly.d_attn_norm,
            self.d_x,
            dim as u32,
            eps,
            n as u32,
            self.stream_compute,
        )?;

        // 2c. Ultra-fused `wq_a`(+rmsnorm) + `wkv`(+rmsnorm+rope+ring_store), then `wq_b` + `rope_tail(d_q)`
        self.launch_wq_a_wkv_fused(
            &ly.wq_a,
            ly.d_q_norm,
            &ly.wkv,
            ly.d_kv_norm,
            ly.d_ring_kv,
            d_cos,
            d_sin,
            d_ubo,
            base_pos,
            n,
        )?;
        self.launch_exl3(&ly.wq_b, self.d_qa, self.d_q, n as u32)?;
        self.nv.launch_dsv41_rope_tail_ubo(
            self.d_q,
            d_cos,
            d_sin,
            base_pos,
            d_ubo,
            n as u32,
            nh as u32,
            hd as u32,
            rd as u32,
            false,
            self.stream_compute,
        )?;

        // MQA 64/1 Sparse Attention with INLINE warp-shuffle Inverse RoPE!
        let (inv_c, inv_s) = if hd == 512 && rd == 64 {
            (d_cos, d_sin)
        } else {
            (0, 0)
        };
        self.nv.launch_dsv41_mqa_attn_batch_fused(
            self.d_q,
            ly.d_ring_kv,
            comp_ptr,
            c_idx_base,
            ly.d_sink,
            self.d_attn_o,
            base_pos,
            self.cfg.sliding_window as u32,
            self.ring_size as u32,
            idx_stride_elems,
            n_comp_arr,
            n as u32,
            nh as u32,
            hd as u32,
            1,
            inv_c,
            inv_s,
            d_ubo,
            ubo_ncomp_off,
            self.stream_compute,
        )?;
        if inv_c == 0 {
            self.nv.launch_dsv41_rope_tail_ubo(
                self.d_attn_o,
                d_cos,
                d_sin,
                base_pos,
                d_ubo,
                n as u32,
                nh as u32,
                hd as u32,
                rd as u32,
                true,
                self.stream_compute,
            )?;
        }

        // Grouped `wo_a` + `wo_b` fused directly into Attention `mhc_post` (`d_h_a -> d_h_b`)!
        self.run_wo_ab_mhc_post(&ly.wo_a, &ly.wo_b, self.d_h_a, self.d_h_b, n)?;

        // 2d. FFN mHC mixes + collapse + RMSNorm (`d_h_b -> d_x`)
        self.launch_hc_mixes(self.d_h_b, &ly.hc_ffn, self.d_hc_pre_a, n)?;
        self.nv.launch_dsv41_mhc_collapse_rmsnorm(
            self.d_h_b,
            self.d_hc_pre_b,
            ly.d_ffn_norm,
            self.d_x,
            dim as u32,
            eps,
            n as u32,
            self.stream_compute,
        )?;

        // 2e. Fused Triple/Dual Q8 Router (`gate[l]` + `gate[l+1]` + `gate[l+2]` in 1 single launch!)
        if has_pred2 {
            self.nv.launch_q8_triple_gemm_batch_stream(
                ly.d_gate_w,
                ly.d_gate_s,
                self.layers[l + 1].d_gate_w,
                self.layers[l + 1].d_gate_s,
                self.layers[l + 2].d_gate_w,
                self.layers[l + 2].d_gate_s,
                self.d_x,
                self.d_router,
                self.d_router + (n * e_count * 4) as u64,
                self.d_router + (2 * n * e_count * 4) as u64,
                e_count as u32,
                dim as u32,
                n as u32,
                self.stream_compute,
            )
        } else if has_pred1 {
            self.nv.launch_q8_dual_gemm_batch_stream(
                ly.d_gate_w,
                ly.d_gate_s,
                self.layers[l + 1].d_gate_w,
                self.layers[l + 1].d_gate_s,
                self.d_x,
                self.d_router,
                self.d_router + (n * e_count * 4) as u64,
                e_count as u32,
                dim as u32,
                n as u32,
                self.stream_compute,
            )
        } else {
            self.nv.launch_q8_gemm_batch_stream(
                ly.d_gate_w,
                ly.d_gate_s,
                self.d_x,
                self.d_router,
                e_count as u32,
                dim as u32,
                n as u32,
                self.stream_compute,
            )
        }
    }

    /// Exact deterministic on-GPU `argmax_v (a[v] + (b != 0 ? b[v] : 0))` — downloads only 512 B!
    fn gpu_argmax_add(
        &mut self,
        d_a: CuDevicePtr,
        d_b: CuDevicePtr,
        len: usize,
    ) -> Result<u32, BackendError> {
        self.nv.launch_dsv41_argmax_add_part64(
            d_a,
            d_b,
            self.d_argmax_val,
            self.d_argmax_idx,
            len as u32,
            self.stream_compute,
        )?;
        unsafe { self.nv.drv.download_async_raw(
            self.argmax_val_pinned.as_mut_ptr(),
            self.d_argmax_val,
            64 * 4,
            self.stream_compute,
        ) }?;
        unsafe { self.nv.drv.download_async_raw(
            self.argmax_idx_pinned.as_mut_ptr(),
            self.d_argmax_idx,
            64 * 4,
            self.stream_compute,
        ) }?;
        self.nv.drv.sync_stream(self.stream_compute)?;
        let vals = unsafe { std::slice::from_raw_parts(self.argmax_val_pinned.as_ptr() as *const f32, 64) };
        let idxs = unsafe { std::slice::from_raw_parts(self.argmax_idx_pinned.as_ptr() as *const u32, 64) };
        let mut best_v = f32::NEG_INFINITY;
        let mut best_i = u32::MAX;
        for k in 0..64 {
            if vals[k] > best_v || (vals[k] == best_v && idxs[k] < best_i) {
                best_v = vals[k];
                best_i = idxs[k];
            }
        }
        Ok(if best_i == u32::MAX { 0 } else { best_i })
    }

    /// Exact deterministic batched on-GPU `argmax` across `batch_m` logit rows — 1 single sync, `512 B * batch_m` DtoH!
    fn gpu_argmax_batch(
        &mut self,
        d_logits: CuDevicePtr,
        batch_m: usize,
        vocab: usize,
    ) -> Result<Vec<u32>, BackendError> {
        for m in 0..batch_m {
            self.nv.launch_dsv41_argmax_add_part64(
                d_logits + (m * vocab * 4) as u64,
                0,
                self.d_argmax_val + (m * 64 * 4) as u64,
                self.d_argmax_idx + (m * 64 * 4) as u64,
                vocab as u32,
                self.stream_compute,
            )?;
        }
        let bytes = batch_m * 64 * 4;
        unsafe { self.nv.drv.download_async_raw(
            self.argmax_val_pinned.as_mut_ptr(),
            self.d_argmax_val,
            bytes,
            self.stream_compute,
        ) }?;
        unsafe { self.nv.drv.download_async_raw(
            self.argmax_idx_pinned.as_mut_ptr(),
            self.d_argmax_idx,
            bytes,
            self.stream_compute,
        ) }?;
        self.nv.drv.sync_stream(self.stream_compute)?;
        let vals = unsafe {
            std::slice::from_raw_parts(self.argmax_val_pinned.as_ptr() as *const f32, batch_m * 64)
        };
        let idxs = unsafe {
            std::slice::from_raw_parts(self.argmax_idx_pinned.as_ptr() as *const u32, batch_m * 64)
        };
        let mut out = Vec::with_capacity(batch_m);
        for m in 0..batch_m {
            let mut best_v = f32::NEG_INFINITY;
            let mut best_i = u32::MAX;
            let base = m * 64;
            for k in 0..64 {
                let v = vals[base + k];
                let idx = idxs[base + k];
                if v > best_v || (v == best_v && idx < best_i) {
                    best_v = v;
                    best_i = idx;
                }
            }
            out.push(if best_i == u32::MAX { 0 } else { best_i });
        }
        Ok(out)
    }

    /// Forward pass for `n` tokens (`1 <= n <= 8`) through ALL 40 layers of DeepSeek-V4.1-Flash-1017!
    pub fn forward_batch(
        &mut self,
        tokens: &[u32],
        policy: Option<CartridgePolicy>,
        pcie_bytes: &mut u64,
        hot_hits: &mut u64,
        cold_misses: &mut u64,
        ram_hits: &mut u64,
        nvme_misses: &mut u64,
    ) -> Result<Vec<Vec<f32>>, BackendError> {
        self.forward_batch_to_logits(
            tokens,
            policy,
            pcie_bytes,
            hot_hits,
            cold_misses,
            ram_hits,
            nvme_misses,
        )?;
        let n = tokens.len();
        let vocab = self.cfg.vocab_size;
        let t_hs = if self.prof_on { Some(Instant::now()) } else { None };
        self.nv.drv.sync_stream(self.stream_compute)?;
        let mut all_logits = vec![0.0f32; n * vocab];
        self.nv.drv.download(self.d_logits, &mut all_logits)?;
        if let Some(t) = t_hs {
            self.prof_head_sync_us += t.elapsed().as_micros() as u64;
        }
        let mut out = Vec::with_capacity(n);
        for m in 0..n {
            out.push(all_logits[m * vocab..(m + 1) * vocab].to_vec());
        }
        Ok(out)
    }

    /// Exact greedy forward pass: runs on-GPU `dsv41_argmax_add_part64_f32` and downloads ONLY `512 B * n`!
    pub fn forward_batch_greedy(
        &mut self,
        tokens: &[u32],
        policy: Option<CartridgePolicy>,
        pcie_bytes: &mut u64,
        hot_hits: &mut u64,
        cold_misses: &mut u64,
        ram_hits: &mut u64,
        nvme_misses: &mut u64,
    ) -> Result<Vec<u32>, BackendError> {
        self.forward_batch_to_logits(
            tokens,
            policy,
            pcie_bytes,
            hot_hits,
            cold_misses,
            ram_hits,
            nvme_misses,
        )?;
        let t_hs = if self.prof_on { Some(Instant::now()) } else { None };
        let ids = self.gpu_argmax_batch(self.d_logits, tokens.len(), self.cfg.vocab_size)?;
        if let Some(t) = t_hs {
            self.prof_head_sync_us += t.elapsed().as_micros() as u64;
        }
        Ok(ids)
    }

    /// Core 40-layer forward pass leaving `[n, vocab]` logits in `self.d_logits` on `stream_compute`.
    fn forward_batch_to_logits(
        &mut self,
        tokens: &[u32],
        policy: Option<CartridgePolicy>,
        pcie_bytes: &mut u64,
        hot_hits: &mut u64,
        cold_misses: &mut u64,
        ram_hits: &mut u64,
        nvme_misses: &mut u64,
    ) -> Result<(), BackendError> {
        let n = tokens.len();
        assert!((1..=8).contains(&n));
        if self.seq_len + n > self.max_seq_len {
            return Err(BackendError::Shape(format!(
                "seq_len {} exceeds max_seq_len {}",
                self.seq_len + n,
                self.max_seq_len
            )));
        }

        let base_pos = self.seq_len;
        if (base_pos + n) / 64 > base_pos / 64 {
            for f in &mut self.expert_freq {
                *f >>= 1;
            }
        }
        let dim = self.cfg.hidden_size;
        let nh = self.cfg.num_attention_heads;
        let hd = self.cfg.head_dim;
        let rd = self.cfg.qk_rope_head_dim;
        let e_count = self.cfg.n_routed_experts;
        let eps = self.cfg.rms_norm_eps;

        // v8.9 ULTRA-EARLY 8-Chunk Layer-1-First Async Engram Prefetch:
        // Push tokens to `host_tokens` & launch ALL 8 Layer-1 chunks FIRST (BEFORE embed NVMe read!)
        // so all 8 Engram workers finish Layer 1 exclusively in 1 wave before Layer 14 starts!
        for &tid in tokens {
            self.host_tokens.push(tid as i32);
        }
        struct InFlightEngram {
            rx: mpsc::Receiver<(usize, Result<(), BackendError>)>,
            rem: [usize; 4],
            err: [Option<BackendError>; 4],
            total_rem: usize,
            layer_stride_bytes: usize,
            floats_per_layer: usize,
        }
        impl Drop for InFlightEngram {
            fn drop(&mut self) {
                while self.total_rem > 0 {
                    if self.rx.recv().is_err() {
                        break;
                    }
                    self.total_rem -= 1;
                }
            }
        }
        let eng_layer_stride = 8 * 24 * self.cfg.engram_head_dim.max(256) * 4;
        let mut in_flight_eng: Option<InFlightEngram> = if let Some(ref eg) = self.engram {
            let hashes = Arc::new(eg.hasher.hashes(&self.host_tokens, base_pos, n));
            let nc = eg.hasher.cols();
            let rw = eg.row_w_bytes;
            let rs = eg.row_s_bytes;
            let total_rows = n * nc;
            let n_layers_eg = eg.layer_ids.len().min(2);
            let (etx, erx) = mpsc::channel::<(usize, Result<(), BackendError>)>();
            let mut rem = [0usize; 4];
            let mut total_rem = 0usize;
            let base_pinned = self.eng_pinned.as_mut_ptr() as usize;
            let mut batch_tasks = Vec::with_capacity(40);
            for el_idx in 0..n_layers_eg {
                let layer_base_ptr = base_pinned + el_idx * eng_layer_stride;
                // v12.0 High-Queue-Depth Engram fan-out: 24 chunks for Layer 1 (eliminates NFS/NVMe straggler tail!), 12 for Layer 14!
                let n_chunks = (if el_idx == 0 { 24usize } else { 12usize }).min(total_rows).max(1);
                let rows_per = (total_rows + n_chunks - 1) / n_chunks;
                let mut cur = 0usize;
                while cur < total_rows {
                    let cnt = rows_per.min(total_rows - cur);
                    batch_tasks.push(EngramTask {
                        el_idx,
                        nc,
                        n_layers_eg: eg.layer_ids.len(),
                        rw,
                        rs,
                        w_meta: eg.weight_meta[el_idx].clone(),
                        s_meta: eg.scale_meta[el_idx].clone(),
                        hashes: Arc::clone(&hashes),
                        dst_f32_ptr: layer_base_ptr + cur * rw * 4,
                        start_idx: cur,
                        count: cnt,
                        done_tx: etx.clone(),
                    });
                    rem[el_idx] += 1;
                    total_rem += 1;
                    cur += cnt;
                }
            }
            eg.pool.submit_batch(batch_tasks);
            Some(InFlightEngram {
                rx: erx,
                rem,
                err: [None, None, None, None],
                total_rem,
                layer_stride_bytes: eng_layer_stride,
                floats_per_layer: total_rows * rw,
            })
        } else {
            None
        };

        // 1. Read exact BF16 embeddings via 4K-row Host-RAM Zipf Cache (`0 B` VRAM, eliminates repeat NFS/NVMe `pread`s!)
        let mut row_raw = Vec::<u8>::new();
        let h_init_f32 = unsafe {
            std::slice::from_raw_parts_mut(
                self.h_init_pinned.as_mut_ptr() as *mut f32,
                n * 4 * dim,
            )
        };
        for (m, &tid) in tokens.iter().enumerate() {
            if !self.embed_cache.contains_key(&tid) {
                if row_raw.is_empty() {
                    row_raw.resize(dim * 2, 0);
                }
                let off = (tid as u64) * (dim as u64) * 2;
                self.store
                    .read_meta_slice_into(&self.embed_meta, off, &mut row_raw)
                    .map_err(|e| BackendError::Device(format!("embed read: {e}")))?;
                let mut frow = Vec::with_capacity(dim);
                for d in 0..dim {
                    frow.push(bf16_to_f32(u16::from_le_bytes([row_raw[2 * d], row_raw[2 * d + 1]])));
                }
                if self.embed_cache.len() >= 4096 {
                    self.embed_cache.clear();
                }
                self.embed_cache.insert(tid, frow);
            }
            let frow = &self.embed_cache[&tid];
            for s in 0..4 {
                h_init_f32[(m * 4 + s) * dim..(m * 4 + s + 1) * dim].copy_from_slice(frow);
            }
        }
        unsafe { self.nv.drv.upload_async_raw(
            self.d_h_a,
            self.h_init_pinned.as_ptr(),
            n * 4 * dim * 4,
            self.stream_compute,
        ) }?;

        // Initial `pre = [1, 0, 0, 0]` per token via zero-sync GPU DtoD from pre-uploaded `d_pre_init`!
        self.nv.drv.copy_dtod_async(
            self.d_hc_pre_a,
            self.d_pre_init,
            n * 4 * 4,
            self.stream_compute,
        )?;
        let d_taps_opt = self.dspark.as_ref().map(|ds| ds.d_taps);

        let mut cur_h_is_a = true;
        let mut active_kv_src: Option<usize> = None;
        let mut active_topk_len: [usize; 8] = [0; 8];
        let mut active_topk_is_iota = true;
        let mut active_cand_blocks: Vec<Vec<bool>> = Vec::new();
        let mut router_host = vec![0.0f32; n * e_count];
        let mut next1_router_host = vec![0.0f32; n * e_count];
        let mut next2_router_host = vec![0.0f32; n * e_count];

        // v8.6 Upload 96-byte Display-List Uniform Buffer Object (`d_step_ubo`) ONCE per forward pass!
        // Layout: ubo[0] = base_pos, ubo[1..9] = n_comp for ratio==1, ubo[9..17] = n_comp for ratio==2.
        let use_graphs = self.env.use_graphs && self.nv.drv.graphs_supported();
        {
            let ubo = unsafe {
                std::slice::from_raw_parts_mut(self.step_ubo_pinned.as_mut_ptr() as *mut u32, 24)
            };
            ubo[0] = base_pos as u32;
            for m in 0..8 {
                let p = base_pos + m + 1;
                ubo[1 + m] = if m < n { p as u32 } else { 0 };
                ubo[9 + m] = if m < n { (p / 2) as u32 } else { 0 };
            }
            unsafe { self.nv.drv.upload_async_raw(
                self.d_step_ubo,
                self.step_ubo_pinned.as_ptr(),
                24 * 4,
                self.stream_compute,
            ) }?;
        }

        // v12.1 Surgical High-Confidence PredA_PF in Unified High-VRAM L1 mode (`>= 5000` VRAM slots,
        // `eps > 0`): prefetch ONLY 1 lookahead-1 cold NVMe expert with multi-token consensus (`cnt >= 2`),
        // eliminating GBs of LPDDR5X-contending false positives while still hiding real multi-token misses!
        #[cfg(feature = "enterprise")]
        let ep_active = !self.ep_peers.is_empty();
        #[cfg(not(feature = "enterprise"))]
        let ep_active = false;
        let unified_high_vram_l1 = !ep_active
            && self.ram_slots_per_layer == 0
            && self.vram_lru.len() >= 5000
            && policy.map(|p| p.locality_eps > 0.0).unwrap_or(false);
        let pf_max: usize = if ep_active {
            0
        } else {
            self.env
                .pf_max_override
                .unwrap_or_else(|| {
                    if unified_high_vram_l1 || n == 1 {
                        1
                    } else {
                        2
                    }
                })
                .min(2)
        };
        let pred_dma_max: usize = if ep_active || self.ram_slots_per_layer == 0 {
            0
        } else {
            self.env.pred_dma_max
        };
        let pred_dma_solo: usize = self.env.pred_dma_solo;
        let pf_la2: bool = pf_max > 0 && !unified_high_vram_l1 && self.env.pf_lookahead >= 2;
        let mut in_flight_pf: [Option<InFlightPrefetch>; 4] = [None, None, None, None];
        let mut pending_drain: Vec<InFlightPrefetch> = Vec::with_capacity(8);
        let mut in_flight_pred_dma: [(usize, usize, usize); 4] = [(usize::MAX, 0, 0); 4];
        let mut in_flight_pred_dma_len: usize = 0;
        let mut vram_jobs: Vec<(usize, usize, [f32; 8])> = Vec::with_capacity(16);
        let mut pred_dma_hit_jobs: Vec<(usize, usize, [f32; 8])> = Vec::with_capacity(4);
        let mut ram_jobs: Vec<(usize, usize, [f32; 8])> = Vec::with_capacity(16);
        let mut pf_hit_jobs: Vec<(usize, usize, [f32; 8])> = Vec::with_capacity(4);
        let mut nvme_jobs: Vec<(usize, [f32; 8])> = Vec::with_capacity(16);
        let mut next_pred_dma_cands: Vec<(usize, u32, f32)> = Vec::with_capacity(8);
        let mut next_pred_dma_solo: Vec<(usize, u32, f32)> = Vec::with_capacity(8);
        let mut nvme_cands1: Vec<(usize, u32, f32)> = Vec::with_capacity(8);

        // 2. Layer-by-layer forward pass (`0..40`)
        let prof = self.prof_on;
        for l in 0..self.layers.len() {
            debug_assert!(cur_h_is_a, "mHC double-flip invariant: d_h_a is always layer input!");
            let d_h_in = self.d_h_a;

            // 2a. Zero-Latency Direct-NVMe Engram injection (layers 1 & 14) — already pre-decoded in background!
            if let (Some(ref mut eng_st), Some(ref eg)) = (&mut in_flight_eng, &self.engram) {
                if let Some(el_idx) = eg.layer_ids.iter().position(|&id| id == l) {
                    if let (Some(ref ewkv), Some(d_qk)) = (&self.layers[l].engram_wkv, self.layers[l].d_engram_qk) {
                        let t_eng = if prof { Some(Instant::now()) } else { None };
                        while eng_st.rem[el_idx] > 0 {
                            let (done_el, res) = eng_st
                                .rx
                                .recv()
                                .map_err(|_| BackendError::Device("engram pool closed".into()))?;
                            eng_st.rem[done_el] -= 1;
                            eng_st.total_rem -= 1;
                            if let Err(e) = res {
                                if eng_st.err[done_el].is_none() {
                                    eng_st.err[done_el] = Some(e);
                                }
                            }
                        }
                        if let Some(e) = eng_st.err[el_idx].take() {
                            return Err(e);
                        }
                        let src_ptr = unsafe {
                            (self.eng_pinned.as_ptr() as *const u8)
                                .add(el_idx * eng_st.layer_stride_bytes)
                                as *const std::ffi::c_void
                        };
                        unsafe { self.nv.drv.upload_async_raw(
                            self.d_eng_in,
                            src_ptr,
                            eng_st.floats_per_layer * 4,
                            self.stream_compute,
                        ) }?;
                        self.launch_exl3(ewkv, self.d_eng_in, self.d_eng_kv, n as u32)?;
                        self.nv.launch_dsv41_engram_gate(
                            d_h_in,
                            self.d_eng_kv,
                            d_qk,
                            dim as u32,
                            eps,
                            n as u32,
                            self.stream_compute,
                        )?;
                        if let Some(te) = t_eng {
                            self.prof_engram_us += te.elapsed().as_micros() as u64;
                        }
                    }
                }
            }
            let t_l0 = if prof { Some(Instant::now()) } else { None };

            // 2a-bis. Capture DSpark mean-stream tap if layer `l` is in `dspark_target_layer_ids` ([37, 38, 39])!
            if let Some(d_taps) = d_taps_opt {
                if let Some(slot) = self.cfg.dspark_target_layer_ids.iter().position(|&id| id == l) {
                    self.nv.launch_dsv41_mean_streams(
                        d_h_in,
                        d_taps,
                        dim as u32,
                        slot as u32,
                        n as u32,
                        self.stream_compute,
                    )?;
                }
            }

            let ratio = self.layers[l].ratio;
            let (d_cos, d_sin) = if ratio > 0 {
                (self.d_rope_comp_cos, self.d_rope_comp_sin)
            } else {
                (self.d_rope_plain_cos, self.d_rope_plain_sin)
            };
            let has_pred1 = (pf_max > 0 || pred_dma_max > 0) && l + 1 < self.layers.len();
            let has_pred2 = pf_la2 && l + 2 < self.layers.len();
            let iota_fast = if ratio == 0 {
                true
            } else {
                let n_comp_end = (base_pos + n) / ratio;
                let bsize = self.cfg.candidate_block_size.max(1);
                let nb = (n_comp_end + bsize - 1) / bsize;
                n_comp_end <= self.cfg.index_topk && nb <= self.cfg.candidate_topk_blocks
            };
            let can_graph_attn = use_graphs
                && self.layers[l].comp_wkv.is_none()
                && iota_fast
                && active_topk_is_iota
                && (ratio == 0 || ratio == 1 || ratio == 2);

            if ep_active && self.tp_attn {
                // v13.1 2-Node RoCE v2 TP=2 Attention (32h Master || 32h Worker in 100% parallel!)
                self.launch_hc_mixes(self.d_h_a, &self.layers[l].hc_attn, self.d_hc_pre_b, n)?;
                self.nv.launch_dsv41_mhc_collapse_rmsnorm(
                    self.d_h_a,
                    self.d_hc_pre_a,
                    self.layers[l].d_attn_norm,
                    self.d_x,
                    dim as u32,
                    eps,
                    n as u32,
                    self.stream_compute,
                )?;
                self.launch_wq_a_wkv_fused(
                    &self.layers[l].wq_a,
                    self.layers[l].d_q_norm,
                    &self.layers[l].wkv,
                    self.layers[l].d_kv_norm,
                    self.layers[l].d_ring_kv,
                    d_cos,
                    d_sin,
                    0,
                    base_pos as u32,
                    n,
                )?;
                let mut comp_write_start = 0usize;
                let mut comp_write_rows = 0usize;
                if ratio > 0 {
                    if self.layers[l].comp_wkv.is_some() {
                        active_kv_src = Some(l);
                        let (cs, cr) = self.update_csa2_kv_source(l, base_pos, n, d_cos, d_sin)?;
                        comp_write_start = cs;
                        comp_write_rows = cr;
                    }
                    if self.layers[l].is_idx_src {
                        let src = active_kv_src.unwrap_or(l);
                        self.run_csa2_indexer(
                            l,
                            src,
                            base_pos,
                            n,
                            ratio,
                            d_cos,
                            d_sin,
                            &mut active_topk_len,
                            &mut active_topk_is_iota,
                            &mut active_cand_blocks,
                        )?;
                    }
                }
                let n_comp_arr = if ratio > 0 { active_topk_len } else { [0usize; 8] };
                let qa_bytes = n * self.cfg.q_lora_rank * 4;
                let kv_bytes = n * hd * 4;
                let comp_bytes = comp_write_rows * hd * 4;
                let cidx_bytes = if ratio > 0 && !active_topk_is_iota {
                    n * self.cfg.index_topk * 4
                } else {
                    0
                };
                self.nv
                    .drv
                    .record_event_on_stream(self.attn_pre_ev, self.stream_compute)?;
                self.nv
                    .drv
                    .stream_wait_event(self.stream_dtoh, self.attn_pre_ev)?;
                unsafe { self.nv.drv.download_async_raw(
                    self.ep_qa_pinned.as_mut_ptr(),
                    self.d_qa,
                    qa_bytes,
                    self.stream_dtoh,
                ) }?;
                unsafe { self.nv.drv.download_async_raw(
                    self.ep_kv_pinned.as_mut_ptr(),
                    self.d_kv,
                    kv_bytes,
                    self.stream_dtoh,
                ) }?;
                if comp_bytes > 0 {
                    let d_ckv = self.layers[l].d_comp_kv.unwrap();
                    unsafe { self.nv.drv.download_async_raw(
                        self.ep_comp_pinned.as_mut_ptr(),
                        d_ckv + (comp_write_start * hd * 4) as u64,
                        comp_bytes,
                        self.stream_dtoh,
                    ) }?;
                }
                if cidx_bytes > 0 {
                    unsafe { self.nv.drv.download_async_raw(
                        self.ep_cidx_pinned.as_mut_ptr(),
                        self.d_c_idx,
                        cidx_bytes,
                        self.stream_dtoh,
                    ) }?;
                }
                let t_tp_s = if prof { Some(Instant::now()) } else { None };
                self.nv.drv.sync_stream(self.stream_dtoh)?;
                // 1. Fire ~6 us RoCE v2 TP=2 Attention request to Worker Rank 1 IMMEDIATELY!
                {
                    let qa_sl = unsafe {
                        std::slice::from_raw_parts(self.ep_qa_pinned.as_ptr() as *const u8, qa_bytes)
                    };
                    let kv_sl = unsafe {
                        std::slice::from_raw_parts(self.ep_kv_pinned.as_ptr() as *const u8, kv_bytes)
                    };
                    let comp_sl = if comp_bytes > 0 {
                        unsafe {
                            std::slice::from_raw_parts(
                                self.ep_comp_pinned.as_ptr() as *const u8,
                                comp_bytes,
                            )
                        }
                    } else {
                        &[]
                    };
                    let cidx_sl = if cidx_bytes > 0 {
                        unsafe {
                            std::slice::from_raw_parts(
                                self.ep_cidx_pinned.as_ptr() as *const u8,
                                cidx_bytes,
                            )
                        }
                    } else {
                        &[]
                    };
                    let kv_src_opt = if ratio > 0 { active_kv_src } else { None };
                    #[cfg(feature = "enterprise")]
                    if let Some((ref mut ep, _, _)) = self.ep_peers.first_mut() {
                        ep.send_attn_req(
                            l,
                            n,
                            base_pos,
                            kv_src_opt,
                            comp_write_start,
                            comp_write_rows,
                            &n_comp_arr,
                            qa_sl,
                            kv_sl,
                            comp_sl,
                            cidx_sl,
                        )
                        .map_err(|e| BackendError::Device(format!("TP attn send L{l}: {e}")))?;
                    }
                    #[cfg(not(feature = "enterprise"))]
                    let _ = (kv_src_opt, qa_sl, kv_sl, comp_sl, cidx_sl);
                }
                if let Some(t) = t_tp_s {
                    self.prof_tp_attn_us += t.elapsed().as_micros() as u64;
                }

                // 2. Launch Rank-0 lower 32 heads (`wq_b_lo` -> `rope` -> `mqa` -> `wo_a_lo` -> `wo_b_lo`) IN PARALLEL!
                let nh_half = nh / 2;
                self.launch_exl3(&self.layers[l].wq_b, self.d_qa, self.d_q, n as u32)?;
                self.nv.launch_dsv41_rope_tail(
                    self.d_q,
                    d_cos,
                    d_sin,
                    base_pos as u32,
                    n as u32,
                    nh_half as u32,
                    hd as u32,
                    rd as u32,
                    false,
                    self.stream_compute,
                )?;
                let comp_ptr = if ratio > 0 {
                    active_kv_src
                        .and_then(|s| self.layers[s].d_comp_kv)
                        .unwrap_or(self.layers[l].d_ring_kv)
                } else {
                    self.layers[l].d_ring_kv
                };
                let (c_idx_base, idx_stride_elems) = if active_topk_is_iota {
                    (self.d_iota_idx, 0u32)
                } else {
                    (self.d_c_idx, self.cfg.index_topk as u32)
                };
                let (inv_c, inv_s) = if hd == 512 && rd == 64 {
                    (d_cos, d_sin)
                } else {
                    (0, 0)
                };
                self.nv.launch_dsv41_mqa_attn_batch_fused(
                    self.d_q,
                    self.layers[l].d_ring_kv,
                    comp_ptr,
                    c_idx_base,
                    self.layers[l].d_sink,
                    self.d_attn_o,
                    base_pos as u32,
                    self.cfg.sliding_window as u32,
                    self.ring_size as u32,
                    idx_stride_elems,
                    &n_comp_arr,
                    n as u32,
                    nh_half as u32,
                    hd as u32,
                    1,
                    inv_c,
                    inv_s,
                    0,
                    0,
                    self.stream_compute,
                )?;
                let wo_a = &self.layers[l].wo_a;
                let wo_b = &self.layers[l].wo_b;
                self.nv.launch_exl3_had128_grouped_strided(
                    self.d_attn_o,
                    self.d_wo_slice_in,
                    wo_a.d_suh_all,
                    wo_a.o_groups as u32,
                    wo_a.in_dim,
                    n as u32,
                    0,
                    self.stream_compute,
                )?;
                self.nv.launch_exl3_mul1_grouped_gemm_tc_int(
                    wo_a.d_trellis_all,
                    wo_a.d_slice_meta,
                    self.d_wo_slice_in,
                    self.d_wo_slice_out,
                    wo_a.o_groups as u32,
                    wo_a.in_dim,
                    wo_a.out_dim,
                    n as u32,
                    self.stream_compute,
                )?;
                self.nv.launch_exl3_had128_grouped_strided(
                    self.d_wo_slice_out,
                    self.d_wo_u,
                    wo_a.d_svh_all,
                    wo_a.o_groups as u32,
                    wo_a.out_dim,
                    n as u32,
                    1,
                    self.stream_compute,
                )?;
                self.nv.launch_exl3_had128(
                    self.d_wo_u,
                    self.d_x_rot,
                    wo_b.d_suh,
                    wo_b.in_dim,
                    n as u32,
                    0,
                    self.stream_compute,
                )?;
                self.nv.launch_exl3_mul1_gemm_4nb_splitk_stream(
                    wo_b.d_trellis,
                    self.d_x_rot,
                    self.d_y_rot,
                    wo_b.in_dim,
                    wo_b.out_dim,
                    wo_b.packed_u16,
                    n as u32,
                    4,
                    self.stream_compute,
                )?;

                // 3. Receive Rank-1 upper 32 heads partial sum (`y_rot_r1`, ~13 us RoCE v2!) & reduce!
                let y_bytes = n * dim * 4;
                let t_tp_r = if prof { Some(Instant::now()) } else { None };
                #[cfg(feature = "enterprise")]
                if let Some((ref mut ep, _, _)) = self.ep_peers.first_mut() {
                    let y_src = ep
                        .recv_layer_resp()
                        .map_err(|e| BackendError::Device(format!("TP attn recv L{l}: {e}")))?;
                    if y_src.len() != y_bytes {
                        return Err(BackendError::Device(format!(
                            "TP attn recv L{l} mismatch: got {}, expected {y_bytes}",
                            y_src.len()
                        )));
                    }
                    unsafe {
                        std::ptr::copy_nonoverlapping(
                            y_src.as_ptr(),
                            self.ep_y_pinned.as_mut_ptr() as *mut u8,
                            y_bytes,
                        );
                    }
                }
                if let Some(t) = t_tp_r {
                    self.prof_tp_attn_us += t.elapsed().as_micros() as u64;
                }
                unsafe { self.nv.drv.upload_async_raw(
                    self.d_ep_recv,
                    self.ep_y_pinned.as_ptr(),
                    y_bytes,
                    self.stream_compute,
                ) }?;
                self.nv.launch_vec_add_inplace(
                    self.d_y_rot,
                    self.d_ep_recv,
                    (n * dim) as u32,
                    self.stream_compute,
                )?;
                self.nv.launch_dsv41_had128_post_mhc_post(
                    self.d_y_rot,
                    wo_b.d_svh,
                    self.d_h_a,
                    self.d_hc_post,
                    self.d_hc_comb,
                    self.d_h_b,
                    wo_b.out_dim,
                    n as u32,
                    self.stream_compute,
                )?;
                self.launch_hc_mixes(self.d_h_b, &self.layers[l].hc_ffn, self.d_hc_pre_a, n)?;
                self.nv.launch_dsv41_mhc_collapse_rmsnorm(
                    self.d_h_b,
                    self.d_hc_pre_b,
                    self.layers[l].d_ffn_norm,
                    self.d_x,
                    dim as u32,
                    eps,
                    n as u32,
                    self.stream_compute,
                )?;
                self.nv.launch_q8_gemm_batch_stream(
                    self.layers[l].d_gate_w,
                    self.layers[l].d_gate_s,
                    self.d_x,
                    self.d_router,
                    e_count as u32,
                    dim as u32,
                    n as u32,
                    self.stream_compute,
                )?;
            } else if can_graph_attn {
                // Keep CPU CSA2 indexer metadata synced (0 GPU work for seq <= index_topk!)
                if ratio > 0 && self.layers[l].is_idx_src {
                    let src = active_kv_src.unwrap_or(l);
                    self.run_csa2_indexer(
                        l,
                        src,
                        base_pos,
                        n,
                        ratio,
                        d_cos,
                        d_sin,
                        &mut active_topk_len,
                        &mut active_topk_is_iota,
                        &mut active_cand_blocks,
                    )?;
                }
                if let Some(exec) = self.attn_graphs[l][n] {
                    self.nv.drv.launch_graph(exec, self.stream_compute)?;
                } else {
                    let comp_ptr = if ratio > 0 {
                        active_kv_src
                            .and_then(|s| self.layers[s].d_comp_kv)
                            .unwrap_or(self.layers[l].d_ring_kv)
                    } else {
                        self.layers[l].d_ring_kv
                    };
                    let ubo_ncomp_off: u32 = match ratio {
                        1 => 4,
                        2 => 36,
                        _ => 0,
                    };
                    self.nv.drv.begin_capture(self.stream_compute)?;
                    let cap_res = self.launch_layer_attn_to_router(
                        l,
                        n,
                        d_cos,
                        d_sin,
                        self.d_step_ubo,
                        0,
                        comp_ptr,
                        self.d_iota_idx,
                        0,
                        &[0; 8],
                        ubo_ncomp_off,
                        has_pred1,
                        has_pred2,
                    );
                    let graph = self.nv.drv.end_capture(self.stream_compute)?;
                    if let Err(e) = cap_res {
                        self.nv.drv.destroy_graph(graph);
                        return Err(e);
                    }
                    let exec = self.nv.drv.instantiate_graph(graph)?;
                    self.nv.drv.destroy_graph(graph);
                    self.attn_graphs[l][n] = Some(exec);
                    self.nv.drv.launch_graph(exec, self.stream_compute)?;
                }
            } else {
                // Direct fused path (4 CSA2 kv_source layers `[2,8,14,20]` or long-context `seq > index_topk`!)
                self.launch_hc_mixes(self.d_h_a, &self.layers[l].hc_attn, self.d_hc_pre_b, n)?;
                self.nv.launch_dsv41_mhc_collapse_rmsnorm(
                    self.d_h_a,
                    self.d_hc_pre_a,
                    self.layers[l].d_attn_norm,
                    self.d_x,
                    dim as u32,
                    eps,
                    n as u32,
                    self.stream_compute,
                )?;
                self.launch_wq_a_wkv_fused(
                    &self.layers[l].wq_a,
                    self.layers[l].d_q_norm,
                    &self.layers[l].wkv,
                    self.layers[l].d_kv_norm,
                    self.layers[l].d_ring_kv,
                    d_cos,
                    d_sin,
                    0,
                    base_pos as u32,
                    n,
                )?;
                self.launch_exl3(&self.layers[l].wq_b, self.d_qa, self.d_q, n as u32)?;
                self.nv.launch_dsv41_rope_tail(
                    self.d_q,
                    d_cos,
                    d_sin,
                    base_pos as u32,
                    n as u32,
                    nh as u32,
                    hd as u32,
                    rd as u32,
                    false,
                    self.stream_compute,
                )?;
                if ratio > 0 {
                    if self.layers[l].comp_wkv.is_some() {
                        active_kv_src = Some(l);
                        let _ = self.update_csa2_kv_source(l, base_pos, n, d_cos, d_sin)?;
                    }
                    if self.layers[l].is_idx_src {
                        let src = active_kv_src.unwrap_or(l);
                        self.run_csa2_indexer(
                            l,
                            src,
                            base_pos,
                            n,
                            ratio,
                            d_cos,
                            d_sin,
                            &mut active_topk_len,
                            &mut active_topk_is_iota,
                            &mut active_cand_blocks,
                        )?;
                    }
                }
                let comp_ptr = if ratio > 0 {
                    active_kv_src
                        .and_then(|s| self.layers[s].d_comp_kv)
                        .unwrap_or(self.layers[l].d_ring_kv)
                } else {
                    self.layers[l].d_ring_kv
                };
                let n_comp_arr = if ratio > 0 { active_topk_len } else { [0usize; 8] };
                let (c_idx_base, idx_stride_elems) = if active_topk_is_iota {
                    (self.d_iota_idx, 0u32)
                } else {
                    (self.d_c_idx, self.cfg.index_topk as u32)
                };
                let (inv_c, inv_s) = if hd == 512 && rd == 64 {
                    (d_cos, d_sin)
                } else {
                    (0, 0)
                };
                self.nv.launch_dsv41_mqa_attn_batch_fused(
                    self.d_q,
                    self.layers[l].d_ring_kv,
                    comp_ptr,
                    c_idx_base,
                    self.layers[l].d_sink,
                    self.d_attn_o,
                    base_pos as u32,
                    self.cfg.sliding_window as u32,
                    self.ring_size as u32,
                    idx_stride_elems,
                    &n_comp_arr,
                    n as u32,
                    nh as u32,
                    hd as u32,
                    1,
                    inv_c,
                    inv_s,
                    0,
                    0,
                    self.stream_compute,
                )?;
                if inv_c == 0 {
                    self.nv.launch_dsv41_rope_tail(
                        self.d_attn_o,
                        d_cos,
                        d_sin,
                        base_pos as u32,
                        n as u32,
                        nh as u32,
                        hd as u32,
                        rd as u32,
                        true,
                        self.stream_compute,
                    )?;
                }
                self.run_wo_ab_mhc_post(
                    &self.layers[l].wo_a,
                    &self.layers[l].wo_b,
                    self.d_h_a,
                    self.d_h_b,
                    n,
                )?;
                self.launch_hc_mixes(self.d_h_b, &self.layers[l].hc_ffn, self.d_hc_pre_a, n)?;
                self.nv.launch_dsv41_mhc_collapse_rmsnorm(
                    self.d_h_b,
                    self.d_hc_pre_b,
                    self.layers[l].d_ffn_norm,
                    self.d_x,
                    dim as u32,
                    eps,
                    n as u32,
                    self.stream_compute,
                )?;
                if has_pred2 {
                    self.nv.launch_q8_triple_gemm_batch_stream(
                        self.layers[l].d_gate_w,
                        self.layers[l].d_gate_s,
                        self.layers[l + 1].d_gate_w,
                        self.layers[l + 1].d_gate_s,
                        self.layers[l + 2].d_gate_w,
                        self.layers[l + 2].d_gate_s,
                        self.d_x,
                        self.d_router,
                        self.d_router + (n * e_count * 4) as u64,
                        self.d_router + (2 * n * e_count * 4) as u64,
                        e_count as u32,
                        dim as u32,
                        n as u32,
                        self.stream_compute,
                    )?;
                } else if has_pred1 {
                    self.nv.launch_q8_dual_gemm_batch_stream(
                        self.layers[l].d_gate_w,
                        self.layers[l].d_gate_s,
                        self.layers[l + 1].d_gate_w,
                        self.layers[l + 1].d_gate_s,
                        self.d_x,
                        self.d_router,
                        self.d_router + (n * e_count * 4) as u64,
                        e_count as u32,
                        dim as u32,
                        n as u32,
                        self.stream_compute,
                    )?;
                } else {
                    self.nv.launch_q8_gemm_batch_stream(
                        self.layers[l].d_gate_w,
                        self.layers[l].d_gate_s,
                        self.d_x,
                        self.d_router,
                        e_count as u32,
                        dim as u32,
                        n as u32,
                        self.stream_compute,
                    )?;
                }
            }
            cur_h_is_a = false;
            let (d_h_in2, d_h_out2) = (self.d_h_b, self.d_h_a);

            // Record router completion event BEFORE launching shared expert so CPU starts routing & NVMe reads IMMEDIATELY!
            self.nv
                .drv
                .record_event_on_stream(self.router_done_ev, self.stream_compute)?;

            // Launch shared expert FIRST into `self.d_sub_y` — 1 single `cuGraphLaunch` across ALL 40 layers!
            if use_graphs {
                if let Some(exec) = self.shared_graphs[l][n] {
                    self.nv.drv.launch_graph(exec, self.stream_compute)?;
                } else {
                    self.nv.drv.begin_capture(self.stream_compute)?;
                    let cap_res = self.launch_shared_expert(
                        &self.layers[l].shared_w1,
                        &self.layers[l].shared_w3,
                        &self.layers[l].shared_w2,
                        n,
                    );
                    let graph = self.nv.drv.end_capture(self.stream_compute)?;
                    if let Err(e) = cap_res {
                        self.nv.drv.destroy_graph(graph);
                        return Err(e);
                    }
                    let exec = self.nv.drv.instantiate_graph(graph)?;
                    self.nv.drv.destroy_graph(graph);
                    self.shared_graphs[l][n] = Some(exec);
                    self.nv.drv.launch_graph(exec, self.stream_compute)?;
                }
            } else {
                self.launch_shared_expert(
                    &self.layers[l].shared_w1,
                    &self.layers[l].shared_w3,
                    &self.layers[l].shared_w2,
                    n,
                )?;
            }

            // v8.8 Full-Duplex Dedicated `stream_dtoh` (CE1!) for triple router download — NEVER queues behind CE0 HtoD!
            if let Some(t) = t_l0 {
                self.prof_attn_q_us += t.elapsed().as_micros() as u64;
            }
            let t_rs = if prof { Some(Instant::now()) } else { None };
            let n_routers = 1 + usize::from(has_pred1) + usize::from(has_pred2);
            let router_elems = n_routers * n * e_count;
            let router_bytes = router_elems * 4;
            self.nv
                .drv
                .stream_wait_event(self.stream_dtoh, self.router_done_ev)?;
            unsafe { self.nv.drv.download_async_raw(
                self.router_pinned.as_mut_ptr(),
                self.d_router,
                router_bytes,
                self.stream_dtoh,
            ) }?;
            if ep_active {
                unsafe { self.nv.drv.download_async_raw(
                    self.ep_x_pinned.as_mut_ptr(),
                    self.d_x,
                    n * dim * 4,
                    self.stream_dtoh,
                ) }?;
            }
            self.nv.drv.sync_stream(self.stream_dtoh)?;
            unsafe {
                let p_src = self.router_pinned.as_ptr() as *const f32;
                std::ptr::copy_nonoverlapping(p_src, router_host.as_mut_ptr(), n * e_count);
                if has_pred1 {
                    std::ptr::copy_nonoverlapping(
                        p_src.add(n * e_count),
                        next1_router_host.as_mut_ptr(),
                        n * e_count,
                    );
                }
                if has_pred2 {
                    std::ptr::copy_nonoverlapping(
                        p_src.add(2 * n * e_count),
                        next2_router_host.as_mut_ptr(),
                        n * e_count,
                    );
                }
            }
            if let Some(t) = t_rs {
                self.prof_router_sync_us += t.elapsed().as_micros() as u64;
            }

            // 2f. v8.8 Cooperative Batch-Union Router & 5-way partition: VRAM vs PredDMA Hit vs RAM vs PredA2 Hit vs Cold NVMe!
            let t_rc = if prof { Some(Instant::now()) } else { None };
            let expert_weights = self.route_dsv41_batch(l, &router_host, n, policy);

            // Placement- and EP-count-invariant canonical slot assignment: assign each active `(tok, eid)`
            // a fixed `rank_k in 0..7` in ascending `eid` order so every memory tier AND every EP rank
            // writes to disjoint slots in `self.d_moe_slots` and reduces in identical canonical order via
            // `launch_q4_moe_reduce8` (0-ULP bit-identical across VRAM/RAM/NVMe tiers and 1/2/4/8 GPUs!).
            let use_slot_reduce = (!ep_active || !self.tp_attn)
                && self.cfg.num_experts_per_tok <= 8
                && self.cfg.hidden_size % 128 == 0
                && self.cfg.moe_intermediate_size % 128 == 0
                && expert_weights.iter().all(|&(eid, _)| {
                    let meta = &self.expert_meta[l * e_count + eid];
                    self.nv.can_use_exl3_tc(meta.packed_u16s[0])
                        && self.nv.can_use_exl3_tc(meta.packed_u16s[1])
                        && self.nv.can_use_exl3_tc(meta.packed_u16s[2])
                });
            let mut ranks_by_eid: Vec<[u8; 8]> = if use_slot_reduce {
                let mut v = vec![[0u8; 8]; e_count];
                let mut tok_rk = [0u8; 8];
                for &(eid, w_arr) in &expert_weights {
                    for d in 0..n {
                        if w_arr[d] != 0.0 {
                            v[eid][d] = tok_rk[d];
                            tok_rk[d] = tok_rk[d].saturating_add(1);
                        }
                    }
                }
                self.nv
                    .drv
                    .memset_zero_async(self.d_moe_slots, n * 8 * dim * 4, self.stream_compute)?;
                v
            } else {
                Vec::new()
            };
            let _ = &mut ranks_by_eid;

            // v14.0 Zero-NVLink Multi-GPU Expert-Parallel (EP=2/4/8) Fast Path: 0.0% Disk, N-GPU Parallel MoE!
            #[cfg(feature = "enterprise")]
            if ep_active {
                let ep_split = self.ep_split;
                let v0 = self.vram_layer_offsets[l];
                let n_peers = self.ep_peers.len();
                vram_jobs.clear();
                let mut peer_jobs: Vec<Vec<crate::ep_rdma::EpExpertJob>> =
                    (0..n_peers).map(|_| Vec::with_capacity(16)).collect();
                for (eid, w_arr) in expert_weights {
                    let hits = w_arr.iter().filter(|&&w| w != 0.0).count() as u32;
                    self.expert_freq[l * e_count + eid] =
                        self.expert_freq[l * e_count + eid].saturating_add(hits);
                    self.cartridge_freq[l * e_count + eid] =
                        self.cartridge_freq[l * e_count + eid].saturating_add(hits);
                    if eid < ep_split {
                        vram_jobs.push((eid, v0 + eid, w_arr));
                    } else {
                        let mut r_i8 = [-1i8; 8];
                        if use_slot_reduce {
                            for d in 0..n {
                                if w_arr[d] != 0.0 {
                                    r_i8[d] = ranks_by_eid[eid][d] as i8;
                                }
                            }
                        }
                        for (pi, &(_, es, ee)) in self.ep_peers.iter().enumerate() {
                            if eid >= es && eid < ee {
                                peer_jobs[pi].push(crate::ep_rdma::EpExpertJob {
                                    local_eid: (eid - es) as u32,
                                    w: w_arr,
                                    ranks: r_i8,
                                });
                                break;
                            }
                        }
                    }
                    *hot_hits += 1;
                }
                if let Some(t) = t_rc {
                    self.prof_route_cpu_us += t.elapsed().as_micros() as u64;
                }
                let t_ep_s = if prof { Some(Instant::now()) } else { None };
                let x_slice = unsafe {
                    std::slice::from_raw_parts(
                        self.ep_x_pinned.as_ptr() as *const u8,
                        n * dim * 4,
                    )
                };
                // Dispatch to ALL active workers simultaneously before GPU 0 launches its local experts!
                let ep_flags = if use_slot_reduce { crate::ep_rdma::EP_FLAG_SLOTS } else { 0 };
                let mut sent_mask = [false; 16];
                for (pi, (ep, _, _)) in self.ep_peers.iter_mut().enumerate() {
                    let need_peer = (pi == 0 && self.tp_attn) || !peer_jobs[pi].is_empty();
                    if need_peer {
                        ep.send_layer_req_flags(l, n, &peer_jobs[pi], x_slice, ep_flags)
                            .map_err(|e| BackendError::Device(format!("EP[{pi}] send L{l}: {e}")))?;
                        sent_mask[pi] = true;
                    }
                }
                if let Some(t) = t_ep_s {
                    self.prof_ep_rdma_us += t.elapsed().as_micros() as u64;
                }

                let t_vr = if prof { Some(Instant::now()) } else { None };
                if use_slot_reduce {
                    if !vram_jobs.is_empty() {
                        let mut g_items: Vec<(RoutedExpertMeta, CuDevicePtr, [f32; 8], [u8; 8])> =
                            Vec::with_capacity(vram_jobs.len());
                        for &(eid, vi, w_arr) in &vram_jobs {
                            g_items.push((
                                self.expert_meta[l * e_count + eid].clone(),
                                self.vram_lru[vi].gpu.d_base,
                                w_arr,
                                ranks_by_eid[eid],
                            ));
                        }
                        let g_refs: Vec<(&RoutedExpertMeta, CuDevicePtr, [f32; 8], [u8; 8])> =
                            g_items.iter().map(|(m, d, w, r)| (m, *d, *w, *r)).collect();
                        self.launch_routed_experts_grouped_slots(&g_refs, n)?;
                    }
                } else if self.env.grouped_moe && vram_jobs.len() >= 2 {
                    let mut g_items: Vec<(RoutedExpertMeta, CuDevicePtr, [f32; 8])> =
                        Vec::with_capacity(vram_jobs.len());
                    for &(eid, vi, w_arr) in &vram_jobs {
                        g_items.push((
                            self.expert_meta[l * e_count + eid].clone(),
                            self.vram_lru[vi].gpu.d_base,
                            w_arr,
                        ));
                    }
                    let g_refs: Vec<(&RoutedExpertMeta, CuDevicePtr, [f32; 8])> =
                        g_items.iter().map(|(m, d, w)| (m, *d, *w)).collect();
                    self.launch_routed_experts_grouped_items(&g_refs, n)?;
                } else {
                    for &(eid, vi, w_arr) in &vram_jobs {
                        let d_base = self.vram_lru[vi].gpu.d_base;
                        self.launch_routed_expert(l, eid, d_base, w_arr, n)?;
                    }
                }
                if let Some(t) = t_vr {
                    self.prof_vram_ram_q_us += t.elapsed().as_micros() as u64;
                }

                if use_slot_reduce {
                    // Collect disjoint `(dst_m, rank_k)` slot vectors from all workers with ZERO CPU FP math,
                    // upload once to `d_ep_recv`, scatter into `d_moe_slots`, and reduce in canonical `k=0..7` order!
                    let slot_bytes = dim * 4;
                    let mut recv_slots: Vec<u16> = Vec::with_capacity(n * 8);
                    for (pi, (ep, _, _)) in self.ep_peers.iter_mut().enumerate() {
                        if !sent_mask[pi] {
                            continue;
                        }
                        let t_ep_r = if prof { Some(Instant::now()) } else { None };
                        let payload = ep
                            .recv_layer_resp()
                            .map_err(|e| BackendError::Device(format!("EP[{pi}] recv slots L{l}: {e}")))?;
                        if payload.len() < 4 {
                            return Err(BackendError::Device(format!(
                                "EP[{pi}] recv slots L{l} truncated ({} B)",
                                payload.len()
                            )));
                        }
                        let ns = u32::from_le_bytes([payload[0], payload[1], payload[2], payload[3]]) as usize;
                        let hdr_bytes = (4 + ns * 2 + 3) & !3;
                        let expect_bytes = hdr_bytes + ns * slot_bytes;
                        if payload.len() != expect_bytes || recv_slots.len() + ns > n * 8 {
                            return Err(BackendError::Device(format!(
                                "EP[{pi}] recv slots L{l} bad len={} expect={expect_bytes} ns={ns}",
                                payload.len()
                            )));
                        }
                        let dst_off = recv_slots.len() * slot_bytes;
                        for si in 0..ns {
                            let idx = u16::from_le_bytes([payload[4 + si * 2], payload[5 + si * 2]]);
                            recv_slots.push(idx);
                        }
                        if ns > 0 {
                            unsafe {
                                std::ptr::copy_nonoverlapping(
                                    payload.as_ptr().add(hdr_bytes),
                                    (self.ep_y_pinned.as_mut_ptr() as *mut u8).add(dst_off),
                                    ns * slot_bytes,
                                );
                            }
                        }
                        if let Some(t) = t_ep_r {
                            self.prof_ep_rdma_us += t.elapsed().as_micros() as u64;
                        }
                    }
                    if !recv_slots.is_empty() {
                        unsafe {
                            self.nv.drv.upload_async_raw(
                                self.d_ep_recv,
                                self.ep_y_pinned.as_ptr(),
                                recv_slots.len() * slot_bytes,
                                self.stream_compute,
                            )?;
                        }
                        for (i, &slot_idx) in recv_slots.iter().enumerate() {
                            self.nv.drv.copy_dtod_async(
                                self.d_moe_slots + (slot_idx as u64) * (slot_bytes as u64),
                                self.d_ep_recv + (i as u64) * (slot_bytes as u64),
                                slot_bytes,
                                self.stream_compute,
                            )?;
                        }
                    }
                    self.nv.launch_q4_moe_reduce8(
                        self.d_moe_slots,
                        self.d_routed_sum,
                        n as u32,
                        dim as u32,
                        self.stream_compute,
                    )?;
                    self.nv.launch_vec_add_inplace(
                        self.d_sub_y,
                        self.d_routed_sum,
                        (n * dim) as u32,
                        self.stream_compute,
                    )?;
                } else {
                    // Legacy TP=2 Fast path: collect & reduce worker partial outputs in fixed rank order.
                    let y_bytes = n * dim * 4;
                    let y_elems = n * dim;
                    let mut any_remote = false;
                    for (pi, (ep, _, _)) in self.ep_peers.iter_mut().enumerate() {
                        if !sent_mask[pi] {
                            continue;
                        }
                        let t_ep_r = if prof { Some(Instant::now()) } else { None };
                        let y_src = ep
                            .recv_layer_resp()
                            .map_err(|e| BackendError::Device(format!("EP[{pi}] recv L{l}: {e}")))?;
                        if y_src.len() != y_bytes {
                            return Err(BackendError::Device(format!(
                                "EP[{pi}] recv L{l} mismatch: got {}, expected {y_bytes}",
                                y_src.len()
                            )));
                        }
                        unsafe {
                            let dst_f32 = std::slice::from_raw_parts_mut(
                                self.ep_y_pinned.as_mut_ptr() as *mut f32,
                                y_elems,
                            );
                            if !any_remote {
                                std::ptr::copy_nonoverlapping(
                                    y_src.as_ptr(),
                                    self.ep_y_pinned.as_mut_ptr() as *mut u8,
                                    y_bytes,
                                );
                                any_remote = true;
                            } else {
                                let src_p = y_src.as_ptr();
                                for j in 0..y_elems {
                                    let v = std::ptr::read_unaligned(src_p.add(j * 4) as *const f32);
                                    dst_f32[j] += v;
                                }
                            }
                        }
                        if let Some(t) = t_ep_r {
                            self.prof_ep_rdma_us += t.elapsed().as_micros() as u64;
                        }
                    }
                    if any_remote {
                        unsafe { self.nv.drv.upload_async_raw(
                            self.d_ep_recv,
                            self.ep_y_pinned.as_ptr(),
                            y_bytes,
                            self.stream_compute,
                        ) }?;
                        self.nv.launch_vec_add_inplace(
                            self.d_sub_y,
                            self.d_ep_recv,
                            y_elems as u32,
                            self.stream_compute,
                        )?;
                    }
                }

                self.nv.launch_dsv41_mhc_post(
                    d_h_in2,
                    self.d_sub_y,
                    self.d_hc_post,
                    self.d_hc_comb,
                    d_h_out2,
                    dim as u32,
                    n as u32,
                    self.stream_compute,
                )?;
                cur_h_is_a = !cur_h_is_a;
                continue;
            }

            let cur_bank = l % 4;
            let mut cur_pf = in_flight_pf[cur_bank].take();
            if let Some(ref pf) = cur_pf {
                if pf.target_layer != l {
                    if let Some(stale) = cur_pf.take() {
                        pending_drain.push(stale);
                    }
                }
            }

            let cur_pred_len = in_flight_pred_dma_len;
            let cur_pred_dma = in_flight_pred_dma;
            in_flight_pred_dma_len = 0;

            self.tick += 1;
            let layer_tick = self.tick;
            // v9.4 Safety Guard: pin ALL in-flight `PredDMA` source RAM slots (both hits AND misses!)
            // with `layer_tick` so `reserve_ram_victim_slot` NEVER evicts a slot while CE0 is DMA-reading it!
            for &(tl, pe, _) in &cur_pred_dma[..cur_pred_len] {
                if tl == l {
                    if let Some(&ri) = self.ram_map.get(&(l, pe)) {
                        self.ram_lru[ri].last_tick = layer_tick;
                    }
                }
            }
            vram_jobs.clear();
            pred_dma_hit_jobs.clear();
            let mut pred_used_mask: u32 = 0;
            ram_jobs.clear();
            pf_hit_jobs.clear();
            nvme_jobs.clear();
            for (eid, w_arr) in expert_weights {
                let hits = w_arr.iter().filter(|&&w| w != 0.0).count() as u32;
                self.expert_freq[l * e_count + eid] =
                    self.expert_freq[l * e_count + eid].saturating_add(hits);
                self.cartridge_freq[l * e_count + eid] =
                    self.cartridge_freq[l * e_count + eid].saturating_add(hits);
                if self.vram_has(l, eid) {
                    if let Some(&vi) = self.vram_map.get(&(l, eid)) {
                        self.vram_lru[vi].last_tick = layer_tick;
                        vram_jobs.push((eid, vi, w_arr));
                        *hot_hits += 1;
                        continue;
                    }
                }
                *cold_misses += 1;
                if let Some(s_idx) = cur_pred_dma[..cur_pred_len]
                    .iter()
                    .find(|&&(tl, pe, _)| tl == l && pe == eid)
                    .map(|&(_, _, si)| si)
                {
                    if let Some(&ri) = self.ram_map.get(&(l, eid)) {
                        self.ram_lru[ri].last_tick = layer_tick;
                    }
                    pred_dma_hit_jobs.push((eid, s_idx, w_arr));
                    pred_used_mask |= 1u32 << s_idx;
                    *ram_hits += 1;
                    self.prof_pred_dma_hits += 1;
                    continue;
                }
                if self.ram_has(l, eid) {
                    if let Some(&ri) = self.ram_map.get(&(l, eid)) {
                        self.ram_lru[ri].last_tick = layer_tick;
                        ram_jobs.push((eid, ri, w_arr));
                        *ram_hits += 1;
                        continue;
                    }
                }
                if let Some(p_idx) = cur_pf
                    .as_ref()
                    .and_then(|pf| {
                        pf.eids
                            .iter()
                            .enumerate()
                            .position(|(pi, &pe)| pe == eid && pf.ok[pi])
                    })
                {
                    pf_hit_jobs.push((eid, p_idx, w_arr));
                    *nvme_misses += 1;
                    self.prof_pf_hits += 1;
                } else {
                    nvme_jobs.push((eid, w_arr));
                    *nvme_misses += 1;
                }
            }

            // v8.6 Immediately cancel unpicked PredA false-positive stripes so urgent layer `l` reads never wait behind them!
            if let Some(ref mut pf) = cur_pf {
                for p_idx in 0..pf.eids.len() {
                    if !pf_hit_jobs.iter().any(|&(_, pi, _)| pi == p_idx) {
                        if let Some(ref flag) = pf.cancel[p_idx] {
                            flag.store(true, Ordering::Relaxed);
                        }
                        pf.ok[p_idx] = false;
                    }
                }
            }

            if let Some(t) = t_rc {
                self.prof_route_cpu_us += t.elapsed().as_micros() as u64;
                match nvme_jobs.len() {
                    0 => {}
                    1 => self.prof_nvme_1_cnt += 1,
                    2 => self.prof_nvme_2_cnt += 1,
                    _ => self.prof_nvme_3p_cnt += 1,
                }
            }
            let t_vr = if prof { Some(Instant::now()) } else { None };
            // 2g. ZERO-BUBBLE PIPELINE + DIRECT-TO-RAM-SLAB NVMe & PREDA2 + PREDDMA ZERO-COPY OVERLAP!
            const RAM_RING_N: usize = 4;
            let ram_registered = self
                .ram_slabs
                .get(l)
                .map(|s| s.is_registered())
                .unwrap_or(false);
            let nvme_ring_n = self.dma_ring.len().saturating_sub(RAM_RING_N).max(1);
            let (done_tx, done_rx) = mpsc::channel::<(usize, Result<(), BackendError>)>();
            let init_nvme = nvme_jobs.len().min(nvme_ring_n);
            // v12.3 Balanced NVMe Striping: Linux 16-worker 4/2/1 striping vs Windows 10-worker 3/1 striping!
            let parts_per_trellis = if cfg!(target_os = "linux") {
                match nvme_jobs.len() {
                    0..=1 => 4usize,
                    2 => 2usize,
                    _ => 1usize,
                }
            } else if nvme_jobs.len() <= 1 {
                3usize
            } else {
                1usize
            };
            let mut slot_of_nvme = vec![0usize; nvme_jobs.len()];
            let mut nvme_ram_vi: Vec<Option<usize>> = vec![None; nvme_jobs.len()];
            let mut rem_parts = vec![0usize; nvme_jobs.len()];
            let mut in_flight_msgs = 0usize;
            for j in 0..init_nvme {
                let s_idx = RAM_RING_N + j;
                let eid = nvme_jobs[j].0;
                slot_of_nvme[j] = s_idx;
                let opt_vi = if ram_registered {
                    self.reserve_ram_victim_slot((l, eid), layer_tick, 0)
                } else {
                    None
                };
                nvme_ram_vi[j] = opt_vi;
                let (dst_ptr, dst_len) = if let Some(vi) = opt_vi {
                    let ram_off = (vi - l * self.ram_slots_per_layer) * self.ram_slot_stride;
                    let p = unsafe { self.ram_slabs[l].raw_mut_ptr().add(ram_off) } as usize;
                    (p, self.ram_slot_stride)
                } else {
                    let slot = &mut self.dma_ring[s_idx];
                    if slot.dma_in_flight {
                        self.nv.drv.sync_event(slot.dma_done_ev)?;
                        slot.dma_in_flight = false;
                    }
                    let sl = slot.pinned.as_mut_slice();
                    (sl.as_mut_ptr() as usize, sl.len())
                };
                let use_mm = self.use_standby_mmap(l, eid);
                let msgs = self.nvme_pool.submit_expert_direct_cancelable(
                    &self.expert_meta[l * e_count + eid],
                    dst_ptr,
                    dst_len,
                    parts_per_trellis,
                    j,
                    &done_tx,
                    false,
                    None,
                    use_mm,
                );
                rem_parts[j] = msgs;
                in_flight_msgs += msgs;
            }
            let mut next_nvme_submit = init_nvme;

            // (2g-dma-pre) v8.8 OOO PCIe DMA Pre-Issue onto FREE `dma_ring[0..4]` slots (skipping active `PredDMA` hits!)
            let mut free_ram_slots = [0usize; RAM_RING_N];
            let mut free_ram_cnt = 0usize;
            for s in 0..RAM_RING_N {
                if (pred_used_mask & (1u32 << s)) == 0 {
                    free_ram_slots[free_ram_cnt] = s;
                    free_ram_cnt += 1;
                }
            }
            let pre_ram_n = if ram_registered {
                ram_jobs.len().min(free_ram_cnt)
            } else {
                0
            };
            for k in 0..pre_ram_n {
                let s_idx = free_ram_slots[k];
                let (eid, ri, _) = ram_jobs[k];
                let sz = self.expert_meta[l * e_count + eid].total_blob_bytes;
                let slot_in_layer = ri - l * self.ram_slots_per_layer;
                let ram_off = slot_in_layer * self.ram_slot_stride;
                let src_ptr = unsafe {
                    self.ram_slabs[l].as_ptr().add(ram_off) as *const std::ffi::c_void
                };
                let slot = &mut self.dma_ring[s_idx];
                if slot.gpu.has_compute {
                    self.nv
                        .drv
                        .stream_wait_event(self.stream_dma, slot.gpu.compute_done_ev)?;
                }
                unsafe { self.nv
                    .drv
                    .upload_async_raw(slot.gpu.d_base, src_ptr, sz, self.stream_dma) }?;
                self.nv
                    .drv
                    .record_event_on_stream(slot.dma_done_ev, self.stream_dma)?;
                *pcie_bytes += sz as u64;
            }

            // (2a) v12.3 ZERO-BUBBLE VRAM LAUNCH: Launch ALL Tier-0 VRAM-hot routed experts BEFORE
            //      `(2g-early)` `pred1`/`pred2` CPU routing so GPU compute overlaps 100% of `pred1`/`pred2`!
            if use_slot_reduce {
                if !vram_jobs.is_empty() {
                    let mut g_items: Vec<(RoutedExpertMeta, CuDevicePtr, [f32; 8], [u8; 8])> =
                        Vec::with_capacity(vram_jobs.len());
                    for &(eid, vi, w_arr) in &vram_jobs {
                        g_items.push((
                            self.expert_meta[l * e_count + eid].clone(),
                            self.vram_lru[vi].gpu.d_base,
                            w_arr,
                            ranks_by_eid[eid],
                        ));
                        self.vram_lru[vi].gpu.has_compute = false;
                    }
                    let g_refs: Vec<(&RoutedExpertMeta, CuDevicePtr, [f32; 8], [u8; 8])> =
                        g_items.iter().map(|(m, d, w, r)| (m, *d, *w, *r)).collect();
                    self.launch_routed_experts_grouped_slots(&g_refs, n)?;
                }
            } else if self.env.grouped_moe && vram_jobs.len() >= 2 {
                let mut g_items: Vec<(RoutedExpertMeta, CuDevicePtr, [f32; 8])> =
                    Vec::with_capacity(vram_jobs.len());
                for &(eid, vi, w_arr) in &vram_jobs {
                    g_items.push((
                        self.expert_meta[l * e_count + eid].clone(),
                        self.vram_lru[vi].gpu.d_base,
                        w_arr,
                    ));
                    self.vram_lru[vi].gpu.has_compute = false;
                }
                let g_refs: Vec<(&RoutedExpertMeta, CuDevicePtr, [f32; 8])> =
                    g_items.iter().map(|(m, d, w)| (m, *d, *w)).collect();
                self.launch_routed_experts_grouped_items(&g_refs, n)?;
            } else {
                for &(eid, vi, w_arr) in &vram_jobs {
                    let d_base = self.vram_lru[vi].gpu.d_base;
                    self.launch_routed_expert(l, eid, d_base, w_arr, n)?;
                    self.vram_lru[vi].gpu.has_compute = false;
                }
            }

            // (2g-early) v9.1 Full-Window PredDMA (consensus cnt>=2 + 1 solo fallback filling idle Attn CE0!)
            //            + Exact Rank-#1 Anchor-Only PredA2 (`l+2`) eliminating false-positive SSD clog!
            next_pred_dma_cands.clear();
            next_pred_dma_solo.clear();
            nvme_cands1.clear();
            if has_pred1 {
                let nl1 = l + 1;
                let nbank1 = nl1 % 4;
                let pred1 = self.route_dsv41_batch(nl1, &next1_router_host, n, policy);
                let min_dma_cnt = if n >= 2 { 2u32 } else { 1u32 };
                for (peid, w_arr) in pred1 {
                    let mut cnt = 0u32;
                    let mut wsum = 0.0f32;
                    for &w in &w_arr[..n] {
                        if w != 0.0 {
                            cnt += 1;
                            wsum += w;
                        }
                    }
                    if cnt == 0 || self.vram_has(nl1, peid) {
                        continue;
                    }
                    if self.ram_has(nl1, peid) {
                        if pred_dma_max > 0 {
                            if cnt >= min_dma_cnt {
                                next_pred_dma_cands.push((peid, cnt, wsum));
                            } else if pred_dma_solo > 0 {
                                // Prioritize confirmed Token m=0 (100% guaranteed real token in spec verify!)
                                let m0_prio = u32::from(w_arr[0] != 0.0);
                                next_pred_dma_solo.push((peid, m0_prio, wsum));
                            }
                        }
                    } else if pf_max > 0 && (!unified_high_vram_l1 || cnt >= 2) {
                        nvme_cands1.push((peid, cnt, wsum));
                    }
                }
                if !next_pred_dma_cands.is_empty() {
                    next_pred_dma_cands
                        .sort_by(|a, b| b.1.cmp(&a.1).then_with(|| b.2.total_cmp(&a.2)));
                    next_pred_dma_cands.truncate(pred_dma_max);
                }
                if next_pred_dma_cands.len() < pred_dma_max
                    && pred_dma_solo > 0
                    && !next_pred_dma_solo.is_empty()
                {
                    next_pred_dma_solo
                        .sort_by(|a, b| b.1.cmp(&a.1).then_with(|| b.2.total_cmp(&a.2)));
                    let need_solo = pred_dma_solo.min(pred_dma_max - next_pred_dma_cands.len());
                    for &cand in next_pred_dma_solo.iter().take(need_solo) {
                        next_pred_dma_cands.push(cand);
                    }
                }
                if pf_max > 0 {
                    nvme_cands1.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| b.2.total_cmp(&a.2)));
                    nvme_cands1.truncate(pf_max);
                    let already_targets_nl1 = in_flight_pf[nbank1]
                        .as_ref()
                        .map(|pf| pf.target_layer == nl1)
                        .unwrap_or(false);
                    if already_targets_nl1 {
                        let mut any_match = false;
                        if let Some(ref mut pf) = in_flight_pf[nbank1] {
                            for p_idx in 0..pf.eids.len() {
                                let pe = pf.eids[p_idx];
                                if nvme_cands1.iter().any(|&(ce, _, _)| ce == pe) {
                                    any_match = true;
                                } else {
                                    if let Some(ref flag) = pf.cancel[p_idx] {
                                        flag.store(true, Ordering::Relaxed);
                                    }
                                    pf.ok[p_idx] = false;
                                }
                            }
                        }
                        if !any_match {
                            if let Some(old) = in_flight_pf[nbank1].take() {
                                pending_drain.push(old);
                            }
                            if !nvme_cands1.is_empty() {
                                in_flight_pf[nbank1] = self.submit_pred_prefetch(
                                    nl1,
                                    nbank1,
                                    &nvme_cands1,
                                    layer_tick,
                                    nvme_jobs.is_empty(),
                                )?;
                            }
                        }
                    } else if !nvme_cands1.is_empty() {
                        if let Some(old) = in_flight_pf[nbank1].take() {
                            pending_drain.push(old);
                        }
                        in_flight_pf[nbank1] = self.submit_pred_prefetch(
                            nl1,
                            nbank1,
                            &nvme_cands1,
                            layer_tick,
                            nvme_jobs.is_empty(),
                        )?;
                    }
                }
            }
            if has_pred2 {
                let nl2 = l + 2;
                let nbank2 = nl2 % 4;
                if let Some(old) = in_flight_pf[nbank2].take() {
                    pending_drain.push(old);
                }
                // v9.1 Exact Rank-#1 Anchor-Only PredA2 Scan for `l+2`:
                // Only Rank-#1 cold NVMe anchors survive `eps` + `nvme_pen` routing (eliminates ~350 wasted SSD reads!).
                let bias2 = &self.layers[nl2].gate_bias;
                let mut votes = [0u8; 384];
                let mut score_sum = [0.0f32; 384];
                let mut m0_e = usize::MAX;
                let mut m0_s = f32::NEG_INFINITY;
                let mut best_e = usize::MAX;
                let mut best_v = 0u8;
                let mut best_s = f32::NEG_INFINITY;
                if e_count <= 384 {
                    for m in 0..n {
                        let r_sl = &next2_router_host[m * e_count..(m + 1) * e_count];
                        let (mut e0, mut s0) = (0usize, f32::NEG_INFINITY);
                        for i in 0..e_count {
                            let v = sqrtsoftplus(r_sl[i]) + bias2[i];
                            if v > s0 {
                                e0 = i;
                                s0 = v;
                            }
                        }
                        if !self.vram_has(nl2, e0) && !self.ram_has(nl2, e0) {
                            votes[e0] = votes[e0].saturating_add(1);
                            score_sum[e0] += s0;
                            if m == 0 {
                                m0_e = e0;
                                m0_s = s0;
                            }
                            let vc = votes[e0];
                            if vc >= 2 && (vc > best_v || (vc == best_v && score_sum[e0] > best_s)) {
                                best_e = e0;
                                best_v = vc;
                                best_s = score_sum[e0];
                            }
                        }
                    }
                }
                // Fallback to confirmed Token m=0's Rank-#1 cold NVMe anchor when current layer has no urgent NVMe queue!
                if best_e == usize::MAX && m0_e != usize::MAX && (n == 1 || nvme_jobs.is_empty()) {
                    best_e = m0_e;
                    best_v = 1;
                    best_s = m0_s;
                }
                if best_e != usize::MAX {
                    let cands2 = [(best_e, best_v as u32, best_s)];
                    in_flight_pf[nbank2] = self.submit_pred_prefetch(
                        nl2,
                        nbank2,
                        &cands2,
                        layer_tick,
                        false,
                    )?;
                }
            }

            // (2a-bis) v12.3 Launch `PredDMA` hits IMMEDIATELY — their PCIe upload ALREADY ran during Attention!
            //          Optional `COCOON_GROUPED_RAM>=1` batches `pred_dma_hit_jobs` via race-free 8-slot `d_grp_desc` ring!
            static GRP_RAM: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
            let grp_ram = *GRP_RAM.get_or_init(|| {
                std::env::var("COCOON_GROUPED_RAM")
                    .ok()
                    .and_then(|v| v.parse::<u32>().ok())
                    .unwrap_or(0)
            });
            if use_slot_reduce {
                if !pred_dma_hit_jobs.is_empty() {
                    let mut g_items: Vec<(RoutedExpertMeta, CuDevicePtr, [f32; 8], [u8; 8])> =
                        Vec::with_capacity(pred_dma_hit_jobs.len());
                    for &(eid, s_idx, w_arr) in &pred_dma_hit_jobs {
                        let dma_ev = self.dma_ring[s_idx].dma_done_ev;
                        self.nv.drv.stream_wait_event(self.stream_compute, dma_ev)?;
                        g_items.push((
                            self.expert_meta[l * e_count + eid].clone(),
                            self.dma_ring[s_idx].gpu.d_base,
                            w_arr,
                            ranks_by_eid[eid],
                        ));
                    }
                    let g_refs: Vec<(&RoutedExpertMeta, CuDevicePtr, [f32; 8], [u8; 8])> =
                        g_items.iter().map(|(m, d, w, r)| (m, *d, *w, *r)).collect();
                    self.launch_routed_experts_grouped_slots(&g_refs, n)?;
                    for &(eid, s_idx, _) in &pred_dma_hit_jobs {
                        self.nv.drv.record_event_on_stream(
                            self.dma_ring[s_idx].gpu.compute_done_ev,
                            self.stream_compute,
                        )?;
                        self.dma_ring[s_idx].gpu.has_compute = true;
                        self.promote_to_vram_lru((l, eid), s_idx, layer_tick);
                    }
                }
            } else if grp_ram >= 1 && self.env.grouped_moe && pred_dma_hit_jobs.len() >= 2 {
                let mut g_items: Vec<(RoutedExpertMeta, CuDevicePtr, [f32; 8])> =
                    Vec::with_capacity(pred_dma_hit_jobs.len());
                for &(eid, s_idx, w_arr) in &pred_dma_hit_jobs {
                    let dma_ev = self.dma_ring[s_idx].dma_done_ev;
                    self.nv.drv.stream_wait_event(self.stream_compute, dma_ev)?;
                    g_items.push((
                        self.expert_meta[l * e_count + eid].clone(),
                        self.dma_ring[s_idx].gpu.d_base,
                        w_arr,
                    ));
                }
                let g_refs: Vec<(&RoutedExpertMeta, CuDevicePtr, [f32; 8])> =
                    g_items.iter().map(|(m, d, w)| (m, *d, *w)).collect();
                self.launch_routed_experts_grouped_items(&g_refs, n)?;
                for &(eid, s_idx, _) in &pred_dma_hit_jobs {
                    self.nv.drv.record_event_on_stream(
                        self.dma_ring[s_idx].gpu.compute_done_ev,
                        self.stream_compute,
                    )?;
                    self.dma_ring[s_idx].gpu.has_compute = true;
                    self.promote_to_vram_lru((l, eid), s_idx, layer_tick);
                }
            } else {
                for &(eid, s_idx, w_arr) in &pred_dma_hit_jobs {
                    let dma_ev = self.dma_ring[s_idx].dma_done_ev;
                    let d_base = self.dma_ring[s_idx].gpu.d_base;
                    self.nv.drv.stream_wait_event(self.stream_compute, dma_ev)?;
                    self.launch_routed_expert(l, eid, d_base, w_arr, n)?;
                    self.nv.drv.record_event_on_stream(
                        self.dma_ring[s_idx].gpu.compute_done_ev,
                        self.stream_compute,
                    )?;
                    self.dma_ring[s_idx].gpu.has_compute = true;
                    self.promote_to_vram_lru((l, eid), s_idx, layer_tick);
                }
            }

            // (2b) Consume pre-issued Tier-1 RAM-hit DMA (`0..pre_ram_n`) & stream any remaining (`pre_ram_n..`)!
            let mut ram_ring_cur = 0usize;
            let mut used_ram_ring_mask: u32 = pred_used_mask;
            let pre_ram_grouped = (use_slot_reduce && pre_ram_n >= 1) || (grp_ram >= 2 && self.env.grouped_moe && pre_ram_n >= 2);
            if pre_ram_grouped {
                if use_slot_reduce {
                    let mut g_items: Vec<(RoutedExpertMeta, CuDevicePtr, [f32; 8], [u8; 8])> =
                        Vec::with_capacity(pre_ram_n);
                    for idx_r in 0..pre_ram_n {
                        let (eid, _, w_arr) = ram_jobs[idx_r];
                        let s_idx = free_ram_slots[idx_r];
                        used_ram_ring_mask |= 1u32 << s_idx;
                        let dma_ev = self.dma_ring[s_idx].dma_done_ev;
                        self.nv.drv.stream_wait_event(self.stream_compute, dma_ev)?;
                        g_items.push((
                            self.expert_meta[l * e_count + eid].clone(),
                            self.dma_ring[s_idx].gpu.d_base,
                            w_arr,
                            ranks_by_eid[eid],
                        ));
                    }
                    let g_refs: Vec<(&RoutedExpertMeta, CuDevicePtr, [f32; 8], [u8; 8])> =
                        g_items.iter().map(|(m, d, w, r)| (m, *d, *w, *r)).collect();
                    self.launch_routed_experts_grouped_slots(&g_refs, n)?;
                } else {
                    let mut g_items: Vec<(RoutedExpertMeta, CuDevicePtr, [f32; 8])> =
                        Vec::with_capacity(pre_ram_n);
                    for idx_r in 0..pre_ram_n {
                        let (eid, _, w_arr) = ram_jobs[idx_r];
                        let s_idx = free_ram_slots[idx_r];
                        used_ram_ring_mask |= 1u32 << s_idx;
                        let dma_ev = self.dma_ring[s_idx].dma_done_ev;
                        self.nv.drv.stream_wait_event(self.stream_compute, dma_ev)?;
                        g_items.push((
                            self.expert_meta[l * e_count + eid].clone(),
                            self.dma_ring[s_idx].gpu.d_base,
                            w_arr,
                        ));
                    }
                    let g_refs: Vec<(&RoutedExpertMeta, CuDevicePtr, [f32; 8])> =
                        g_items.iter().map(|(m, d, w)| (m, *d, *w)).collect();
                    self.launch_routed_experts_grouped_items(&g_refs, n)?;
                }
                for idx_r in 0..pre_ram_n {
                    let (eid, _, _) = ram_jobs[idx_r];
                    let s_idx = free_ram_slots[idx_r];
                    self.nv.drv.record_event_on_stream(
                        self.dma_ring[s_idx].gpu.compute_done_ev,
                        self.stream_compute,
                    )?;
                    self.dma_ring[s_idx].gpu.has_compute = true;
                    self.promote_to_vram_lru((l, eid), s_idx, layer_tick);
                }
            }
            for (idx_r, &(eid, ri, w_arr)) in ram_jobs.iter().enumerate() {
                if pre_ram_grouped && idx_r < pre_ram_n {
                    continue;
                }
                let s_idx = if idx_r < pre_ram_n {
                    free_ram_slots[idx_r]
                } else {
                    let s = ram_ring_cur % RAM_RING_N;
                    ram_ring_cur += 1;
                    s
                };
                used_ram_ring_mask |= 1u32 << s_idx;
                if idx_r >= pre_ram_n {
                    let sz = self.expert_meta[l * e_count + eid].total_blob_bytes;
                    let slot_in_layer = ri - l * self.ram_slots_per_layer;
                    let ram_off = slot_in_layer * self.ram_slot_stride;
                    if ram_registered {
                        let src_ptr = unsafe {
                            self.ram_slabs[l].as_ptr().add(ram_off) as *const std::ffi::c_void
                        };
                        let slot = &mut self.dma_ring[s_idx];
                        if slot.gpu.has_compute {
                            self.nv
                                .drv
                                .stream_wait_event(self.stream_dma, slot.gpu.compute_done_ev)?;
                        }
                        unsafe { self.nv
                            .drv
                            .upload_async_raw(slot.gpu.d_base, src_ptr, sz, self.stream_dma) }?;
                        self.nv
                            .drv
                            .record_event_on_stream(slot.dma_done_ev, self.stream_dma)?;
                        *pcie_bytes += sz as u64;
                    } else {
                        let slot = &mut self.dma_ring[s_idx];
                        if slot.dma_in_flight {
                            self.nv.drv.sync_event(slot.dma_done_ev)?;
                            slot.dma_in_flight = false;
                        }
                        let src = &self.ram_slabs[l].as_slice()[ram_off..ram_off + sz];
                        slot.pinned.as_mut_slice()[..sz].copy_from_slice(src);
                        if slot.gpu.has_compute {
                            self.nv
                                .drv
                                .stream_wait_event(self.stream_dma, slot.gpu.compute_done_ev)?;
                        }
                        unsafe { self.nv.drv.upload_async_raw(
                            slot.gpu.d_base,
                            slot.pinned.as_ptr(),
                            sz,
                            self.stream_dma,
                        ) }?;
                        self.nv
                            .drv
                            .record_event_on_stream(slot.dma_done_ev, self.stream_dma)?;
                        slot.dma_in_flight = true;
                        *pcie_bytes += sz as u64;
                    }
                }
                let dma_ev = self.dma_ring[s_idx].dma_done_ev;
                let d_base = self.dma_ring[s_idx].gpu.d_base;
                self.nv.drv.stream_wait_event(self.stream_compute, dma_ev)?;
                if use_slot_reduce {
                    self.launch_routed_expert_slot(l, eid, d_base, w_arr, ranks_by_eid[eid], n)?;
                } else {
                    self.launch_routed_expert(l, eid, d_base, w_arr, n)?;
                }
                self.nv.drv.record_event_on_stream(
                    self.dma_ring[s_idx].gpu.compute_done_ev,
                    self.stream_compute,
                )?;
                self.dma_ring[s_idx].gpu.has_compute = true;
                self.promote_to_vram_lru((l, eid), s_idx, layer_tick);
            }

            // (2c) v9.6 AMIGA ZERO-IDLE BUS — Early-`PredDMA` DURING `nvme_wait`:
            // When Layer `l` has urgent `nvme_jobs` (`1.6–3.5 ms` SSD wait), `pf_hit_jobs` is empty,
            // and `ram_jobs.len() <= 2` (`<= 0.9 ms` PCIe), CE0 would otherwise sit 100% IDLE for `0.7–2.6 ms`!
            // Blast up to `min(3 - ram_jobs.len(), 2)` predicted Layer `l+1` RAM experts into UNUSED
            // `dma_ring[0..RAM_RING_N]` slots NOW so PCIe DMA completes IN PARALLEL with NVMe SSD I/O!
            if self.env.early_pred_dma
                && pf_hit_jobs.is_empty()
                && !nvme_jobs.is_empty()
                && ram_jobs.len() <= 2
                && !next_pred_dma_cands.is_empty()
                && l + 1 < self.layers.len()
            {
                let nl1 = l + 1;
                let nl1_reg = self
                    .ram_slabs
                    .get(nl1)
                    .map(|s| s.is_registered())
                    .unwrap_or(false);
                if nl1_reg {
                    let early_cap = (3usize.saturating_sub(ram_jobs.len()))
                        .min(pred_dma_max)
                        .min(2);
                    let mut free_s = [0usize; RAM_RING_N];
                    let mut free_n = 0usize;
                    for s in 0..RAM_RING_N {
                        if (used_ram_ring_mask & (1u32 << s)) == 0 {
                            free_s[free_n] = s;
                            free_n += 1;
                        }
                    }
                    let mut pcnt = 0usize;
                    for &(peid, _, _) in &next_pred_dma_cands {
                        if pcnt >= early_cap || pcnt >= free_n || self.vram_has(nl1, peid) {
                            continue;
                        }
                        if let Some(&ri) = self.ram_map.get(&(nl1, peid)) {
                            let s_idx = free_s[pcnt];
                            let sz = self.expert_meta[nl1 * e_count + peid].total_blob_bytes;
                            let slot_in_layer = ri - nl1 * self.ram_slots_per_layer;
                            let ram_off = slot_in_layer * self.ram_slot_stride;
                            let src_ptr = unsafe {
                                self.ram_slabs[nl1].as_ptr().add(ram_off) as *const std::ffi::c_void
                            };
                            let slot = &mut self.dma_ring[s_idx];
                            if slot.gpu.has_compute {
                                self.nv
                                    .drv
                                    .stream_wait_event(self.stream_dma, slot.gpu.compute_done_ev)?;
                            }
                            unsafe { self.nv.drv.upload_async_raw(
                                slot.gpu.d_base,
                                src_ptr,
                                sz,
                                self.stream_dma,
                            ) }?;
                            self.nv
                                .drv
                                .record_event_on_stream(slot.dma_done_ev, self.stream_dma)?;
                            *pcie_bytes += sz as u64;
                            used_ram_ring_mask |= 1u32 << s_idx;
                            in_flight_pred_dma[pcnt] = (nl1, peid, s_idx);
                            pcnt += 1;
                            self.prof_pred_dma_sent += 1;
                        }
                    }
                    in_flight_pred_dma_len = pcnt;
                }
            }

            if let Some(t) = t_vr {
                self.prof_vram_ram_q_us += t.elapsed().as_micros() as u64;
            }
            let t_nw = if prof { Some(Instant::now()) } else { None };

            // (3) v8.2b UNIFIED NON-BLOCKING COMPLETION LOOP + ZERO-POLLUTION DEFERRED PREDA RAM ADMISSION!
            let mut pf_launched = [false; 4];
            let mut pf_left = if cur_pf.is_some() { pf_hit_jobs.len() } else { 0 };
            let mut deferred_admits: Vec<(usize, usize, usize)> = Vec::new();
            let mut deferred_pf_admits: Vec<(usize, usize, usize)> = Vec::new();
            let mut first_err: Option<BackendError> = None;

            while pf_left > 0 || in_flight_msgs > 0 {
                let mut progress = false;

                // 3a. Non-blocking drain of `cur_pf` completions + immediate DMA/compute launch for ready PredA hits!
                if pf_left > 0 {
                    if let Some(ref mut pf) = cur_pf {
                        while pf.remaining > 0 {
                            match pf.rx.try_recv() {
                                Ok((p_idx, res)) => {
                                    pf.remaining -= 1;
                                    pf.rem_parts[p_idx] = pf.rem_parts[p_idx].saturating_sub(1);
                                    if let Err(e) = res {
                                        pf.ok[p_idx] = false;
                                        if first_err.is_none() {
                                            first_err = Some(e);
                                        }
                                    }
                                    progress = true;
                                }
                                Err(_) => break,
                            }
                        }
                        for (hi, &(eid, p_idx, w_arr)) in pf_hit_jobs.iter().enumerate() {
                            if pf_launched[hi] || pf.rem_parts[p_idx] > 0 {
                                continue;
                            }
                            pf_launched[hi] = true;
                            pf_left -= 1;
                            progress = true;
                            if !pf.ok[p_idx] || first_err.is_some() {
                                continue;
                            }
                            let s_idx = ram_ring_cur % RAM_RING_N;
                            ram_ring_cur += 1;
                            used_ram_ring_mask |= 1u32 << s_idx;
                            self.set_standby_bit(l, eid, true);
                            let sz = self.expert_meta[l * e_count + eid].total_blob_bytes;
                            if let Some(vi) = pf.ram_vis[p_idx] {
                                // Direct-to-RAM-slab PredA hit: ZERO copy into RAM, ZERO prefetch_slabs bounce!
                                pf.admitted[p_idx] = true;
                                self.tick += 1;
                                self.ram_lru[vi].key = Some((l, eid));
                                self.ram_lru[vi].last_tick = self.tick;
                                self.ram_map.insert((l, eid), vi);
                                self.set_ram_bit(l, eid, true);
                                let ram_off = (vi - l * self.ram_slots_per_layer) * self.ram_slot_stride;
                                let src_ptr = unsafe {
                                    self.ram_slabs[l].as_ptr().add(ram_off) as *const std::ffi::c_void
                                };
                                let slot = &mut self.dma_ring[s_idx];
                                if slot.gpu.has_compute {
                                    self.nv.drv.stream_wait_event(self.stream_dma, slot.gpu.compute_done_ev)?;
                                }
                                unsafe { self.nv.drv.upload_async_raw(slot.gpu.d_base, src_ptr, sz, self.stream_dma) }?;
                                self.nv.drv.record_event_on_stream(slot.dma_done_ev, self.stream_dma)?;
                            } else {
                                let Some(slab_idx) = pf.slab_ids[p_idx] else {
                                    continue;
                                };
                                if self.prefetch_slabs[slab_idx].is_registered() {
                                    let src_ptr = self.prefetch_slabs[slab_idx].as_ptr() as *const std::ffi::c_void;
                                    let slot = &mut self.dma_ring[s_idx];
                                    if slot.gpu.has_compute {
                                        self.nv.drv.stream_wait_event(self.stream_dma, slot.gpu.compute_done_ev)?;
                                    }
                                    unsafe { self.nv.drv.upload_async_raw(slot.gpu.d_base, src_ptr, sz, self.stream_dma) }?;
                                    self.nv.drv.record_event_on_stream(slot.dma_done_ev, self.stream_dma)?;
                                    self.nv.drv.record_event_on_stream(self.prefetch_dma_ev[slab_idx], self.stream_dma)?;
                                    self.prefetch_dma_in_flight[slab_idx] = true;
                                } else {
                                    let slot = &mut self.dma_ring[s_idx];
                                    if slot.dma_in_flight {
                                        self.nv.drv.sync_event(slot.dma_done_ev)?;
                                        slot.dma_in_flight = false;
                                    }
                                    slot.pinned.as_mut_slice()[..sz]
                                        .copy_from_slice(&self.prefetch_slabs[slab_idx].as_slice()[..sz]);
                                    if slot.gpu.has_compute {
                                        self.nv.drv.stream_wait_event(self.stream_dma, slot.gpu.compute_done_ev)?;
                                    }
                                    unsafe { self.nv.drv.upload_async_raw(slot.gpu.d_base, slot.pinned.as_ptr(), sz, self.stream_dma) }?;
                                    self.nv.drv.record_event_on_stream(slot.dma_done_ev, self.stream_dma)?;
                                    slot.dma_in_flight = true;
                                }
                            }
                            *pcie_bytes += sz as u64;
                            let dma_ev = self.dma_ring[s_idx].dma_done_ev;
                            let d_base = self.dma_ring[s_idx].gpu.d_base;
                            self.nv.drv.stream_wait_event(self.stream_compute, dma_ev)?;
                            if use_slot_reduce {
                                self.launch_routed_expert_slot(l, eid, d_base, w_arr, ranks_by_eid[eid], n)?;
                            } else {
                                self.launch_routed_expert(l, eid, d_base, w_arr, n)?;
                            }
                            self.nv.drv.record_event_on_stream(
                                self.dma_ring[s_idx].gpu.compute_done_ev,
                                self.stream_compute,
                            )?;
                            self.dma_ring[s_idx].gpu.has_compute = true;
                            self.promote_to_vram_lru((l, eid), s_idx, layer_tick);
                            // v9.3 Zero-Memcpy Admit: direct-to-RAM reservation (`freq_bonus=2`) handles warm
                            // RAM admission with 0 CPU copy; never stall 1.2ms/expert copying 12.69 MiB on CPU!
                            let _ = &mut deferred_pf_admits;
                        }
                    }
                }

                // 3b. Non-blocking drain of `done_rx` (urgent cold NVMe jobs) + immediate DMA/compute launch!
                while in_flight_msgs > 0 {
                    let msg = if progress || pf_left > 0 {
                        match done_rx.try_recv() {
                            Ok(m) => m,
                            Err(_) => break,
                        }
                    } else {
                        done_rx
                            .recv()
                            .map_err(|_| BackendError::Device("nvme worker channel closed".into()))?
                    };
                    progress = true;
                    let (job_idx, res) = msg;
                    in_flight_msgs -= 1;
                    rem_parts[job_idx] -= 1;
                    if let Err(e) = res {
                        if first_err.is_none() {
                            first_err = Some(e);
                        }
                        continue;
                    }
                    if first_err.is_some() || rem_parts[job_idx] > 0 {
                        continue;
                    }
                    let s_idx = slot_of_nvme[job_idx];
                    let (eid, w_arr) = nvme_jobs[job_idx];
                    self.set_standby_bit(l, eid, true);
                    let sz = self.expert_meta[l * e_count + eid].total_blob_bytes;
                    if let Some(vi) = nvme_ram_vi[job_idx] {
                        let ram_off = (vi - l * self.ram_slots_per_layer) * self.ram_slot_stride;
                        self.tick += 1;
                        self.ram_lru[vi].key = Some((l, eid));
                        self.ram_lru[vi].last_tick = self.tick;
                        self.ram_map.insert((l, eid), vi);
                        self.set_ram_bit(l, eid, true);
                        let src_ptr = unsafe {
                            self.ram_slabs[l].as_ptr().add(ram_off) as *const std::ffi::c_void
                        };
                        let slot = &mut self.dma_ring[s_idx];
                        if slot.gpu.has_compute {
                            self.nv
                                .drv
                                .stream_wait_event(self.stream_dma, slot.gpu.compute_done_ev)?;
                        }
                        unsafe { self.nv
                            .drv
                            .upload_async_raw(slot.gpu.d_base, src_ptr, sz, self.stream_dma) }?;
                        self.nv
                            .drv
                            .record_event_on_stream(slot.dma_done_ev, self.stream_dma)?;
                        *pcie_bytes += sz as u64;
                    } else {
                        let slot = &mut self.dma_ring[s_idx];
                        if slot.gpu.has_compute {
                            self.nv
                                .drv
                                .stream_wait_event(self.stream_dma, slot.gpu.compute_done_ev)?;
                        }
                        unsafe { self.nv.drv.upload_async_raw(
                            slot.gpu.d_base,
                            slot.pinned.as_ptr(),
                            sz,
                            self.stream_dma,
                        ) }?;
                        self.nv
                            .drv
                            .record_event_on_stream(slot.dma_done_ev, self.stream_dma)?;
                        slot.dma_in_flight = true;
                        *pcie_bytes += sz as u64;
                    }
                    let dma_ev = self.dma_ring[s_idx].dma_done_ev;
                    let d_base = self.dma_ring[s_idx].gpu.d_base;
                    self.nv.drv.stream_wait_event(self.stream_compute, dma_ev)?;
                    if use_slot_reduce {
                        self.launch_routed_expert_slot(l, eid, d_base, w_arr, ranks_by_eid[eid], n)?;
                    } else {
                        self.launch_routed_expert(l, eid, d_base, w_arr, n)?;
                    }
                    self.nv.drv.record_event_on_stream(
                        self.dma_ring[s_idx].gpu.compute_done_ev,
                        self.stream_compute,
                    )?;
                    self.dma_ring[s_idx].gpu.has_compute = true;
                    self.promote_to_vram_lru((l, eid), s_idx, layer_tick);

                    if next_nvme_submit < nvme_jobs.len() {
                        if !ram_registered {
                            self.admit_to_ram_lru_from_slot((l, eid), s_idx, sz, layer_tick);
                        }
                        let nj = next_nvme_submit;
                        next_nvme_submit += 1;
                        let neid = nvme_jobs[nj].0;
                        let opt_nvi = if ram_registered {
                            self.reserve_ram_victim_slot((l, neid), layer_tick, 0)
                        } else {
                            None
                        };
                        nvme_ram_vi[nj] = opt_nvi;
                        let (dst_ptr, dst_len) = if let Some(nvi) = opt_nvi {
                            let ram_off = (nvi - l * self.ram_slots_per_layer) * self.ram_slot_stride;
                            let p = unsafe { self.ram_slabs[l].raw_mut_ptr().add(ram_off) } as usize;
                            (p, self.ram_slot_stride)
                        } else {
                            let slot = &mut self.dma_ring[s_idx];
                            if slot.dma_in_flight {
                                self.nv.drv.sync_event(slot.dma_done_ev)?;
                                slot.dma_in_flight = false;
                            }
                            let sl = slot.pinned.as_mut_slice();
                            (sl.as_mut_ptr() as usize, sl.len())
                        };
                        slot_of_nvme[nj] = s_idx;
                        let use_mm = self.use_standby_mmap(l, neid);
                        let msgs = self.nvme_pool.submit_expert_direct_cancelable(
                            &self.expert_meta[l * e_count + neid],
                            dst_ptr,
                            dst_len,
                            1,
                            nj,
                            &done_tx,
                            false,
                            None,
                            use_mm,
                        );
                        rem_parts[nj] = msgs;
                        in_flight_msgs += msgs;
                    } else if !ram_registered {
                        deferred_admits.push((eid, s_idx, sz));
                    }
                    // Yield back to check `cur_pf` if PredA hits are also waiting!
                    if pf_left > 0 {
                        break;
                    }
                }

                // 3c. If neither channel had a ready message, sleep briefly without head-of-line blocking!
                if !progress && (pf_left > 0 || in_flight_msgs > 0) {
                    if in_flight_msgs == 0 && pf_left > 0 {
                        if let Some(ref mut pf) = cur_pf {
                            if pf.remaining == 0 {
                                break;
                            }
                            let (p_idx, res) = pf
                                .rx
                                .recv()
                                .map_err(|_| BackendError::Device("prefetch worker closed".into()))?;
                            pf.remaining -= 1;
                            pf.rem_parts[p_idx] = pf.rem_parts[p_idx].saturating_sub(1);
                            if let Err(e) = res {
                                pf.ok[p_idx] = false;
                                if first_err.is_none() {
                                    first_err = Some(e);
                                }
                            }
                        } else {
                            break;
                        }
                    } else if pf_left > 0 && in_flight_msgs > 0 {
                        match done_rx.recv_timeout(Duration::from_micros(50)) {
                            Ok((job_idx, res)) => {
                                in_flight_msgs -= 1;
                                rem_parts[job_idx] -= 1;
                                if let Err(e) = res {
                                    if first_err.is_none() {
                                        first_err = Some(e);
                                    }
                                } else if first_err.is_none() && rem_parts[job_idx] == 0 {
                                    let s_idx = slot_of_nvme[job_idx];
                                    let (eid, w_arr) = nvme_jobs[job_idx];
                                    self.set_standby_bit(l, eid, true);
                                    let sz = self.expert_meta[l * e_count + eid].total_blob_bytes;
                                    if let Some(vi) = nvme_ram_vi[job_idx] {
                                        let ram_off = (vi - l * self.ram_slots_per_layer) * self.ram_slot_stride;
                                        self.tick += 1;
                                        self.ram_lru[vi].key = Some((l, eid));
                                        self.ram_lru[vi].last_tick = self.tick;
                                        self.ram_map.insert((l, eid), vi);
                                        self.set_ram_bit(l, eid, true);
                                        let src_ptr = unsafe {
                                            self.ram_slabs[l].as_ptr().add(ram_off) as *const std::ffi::c_void
                                        };
                                        let slot = &mut self.dma_ring[s_idx];
                                        if slot.gpu.has_compute {
                                            self.nv.drv.stream_wait_event(self.stream_dma, slot.gpu.compute_done_ev)?;
                                        }
                                        unsafe { self.nv.drv.upload_async_raw(slot.gpu.d_base, src_ptr, sz, self.stream_dma) }?;
                                        self.nv.drv.record_event_on_stream(slot.dma_done_ev, self.stream_dma)?;
                                        *pcie_bytes += sz as u64;
                                    } else {
                                        let slot = &mut self.dma_ring[s_idx];
                                        if slot.gpu.has_compute {
                                            self.nv.drv.stream_wait_event(self.stream_dma, slot.gpu.compute_done_ev)?;
                                        }
                                        unsafe { self.nv.drv.upload_async_raw(slot.gpu.d_base, slot.pinned.as_ptr(), sz, self.stream_dma) }?;
                                        self.nv.drv.record_event_on_stream(slot.dma_done_ev, self.stream_dma)?;
                                        slot.dma_in_flight = true;
                                        *pcie_bytes += sz as u64;
                                    }
                                    let dma_ev = self.dma_ring[s_idx].dma_done_ev;
                                    let d_base = self.dma_ring[s_idx].gpu.d_base;
                                    self.nv.drv.stream_wait_event(self.stream_compute, dma_ev)?;
                                    if use_slot_reduce {
                                        self.launch_routed_expert_slot(l, eid, d_base, w_arr, ranks_by_eid[eid], n)?;
                                    } else {
                                        self.launch_routed_expert(l, eid, d_base, w_arr, n)?;
                                    }
                                    self.nv.drv.record_event_on_stream(
                                        self.dma_ring[s_idx].gpu.compute_done_ev,
                                        self.stream_compute,
                                    )?;
                                    self.dma_ring[s_idx].gpu.has_compute = true;
                                    self.promote_to_vram_lru((l, eid), s_idx, layer_tick);
                                    if next_nvme_submit < nvme_jobs.len() {
                                        if !ram_registered {
                                            self.admit_to_ram_lru_from_slot((l, eid), s_idx, sz, layer_tick);
                                        }
                                        let nj = next_nvme_submit;
                                        next_nvme_submit += 1;
                                        let neid = nvme_jobs[nj].0;
                                        let opt_nvi = if ram_registered {
                                            self.reserve_ram_victim_slot((l, neid), layer_tick, 0)
                                        } else {
                                            None
                                        };
                                        nvme_ram_vi[nj] = opt_nvi;
                                        let (dst_ptr, dst_len) = if let Some(nvi) = opt_nvi {
                                            let ram_off = (nvi - l * self.ram_slots_per_layer) * self.ram_slot_stride;
                                            let p = unsafe { self.ram_slabs[l].raw_mut_ptr().add(ram_off) } as usize;
                                            (p, self.ram_slot_stride)
                                        } else {
                                            let slot = &mut self.dma_ring[s_idx];
                                            if slot.dma_in_flight {
                                                self.nv.drv.sync_event(slot.dma_done_ev)?;
                                                slot.dma_in_flight = false;
                                            }
                                            let sl = slot.pinned.as_mut_slice();
                                            (sl.as_mut_ptr() as usize, sl.len())
                                        };
                                        slot_of_nvme[nj] = s_idx;
                                        let msgs = self.nvme_pool.submit_expert_direct(
                                            &self.expert_meta[l * e_count + neid],
                                            dst_ptr,
                                            dst_len,
                                            1,
                                            nj,
                                            &done_tx,
                                            false,
                                        );
                                        rem_parts[nj] = msgs;
                                        in_flight_msgs += msgs;
                                    } else if !ram_registered {
                                        deferred_admits.push((eid, s_idx, sz));
                                    }
                                }
                            }
                            Err(mpsc::RecvTimeoutError::Timeout) => {}
                            Err(mpsc::RecvTimeoutError::Disconnected) => {
                                return Err(BackendError::Device("nvme worker channel closed".into()));
                            }
                        }
                    }
                }
            }
            if let Some(pf) = cur_pf {
                if pf.remaining > 0 {
                    in_flight_pf[cur_bank] = Some(pf);
                } else {
                    self.release_prefetch(Some(pf));
                }
            }
            if let Some(e) = first_err {
                for old in pending_drain.drain(..) {
                    self.release_prefetch(Some(old));
                }
                for b in 0..4 {
                    self.release_prefetch(in_flight_pf[b].take());
                }
                return Err(e);
            }

            if let Some(t) = t_nw {
                let dt = t.elapsed().as_micros() as u64;
                self.prof_nvme_wait_us += dt;
                if nvme_jobs.is_empty() && !pf_hit_jobs.is_empty() {
                    self.prof_pf_wait_us += dt;
                } else if !nvme_jobs.is_empty() {
                    self.prof_urgent_wait_us += dt;
                }
            }
            if use_slot_reduce {
                self.nv.launch_q4_moe_reduce8(
                    self.d_moe_slots,
                    self.d_routed_sum,
                    n as u32,
                    dim as u32,
                    self.stream_compute,
                )?;
                self.nv.launch_vec_add_inplace(
                    self.d_sub_y,
                    self.d_routed_sum,
                    (n * dim) as u32,
                    self.stream_compute,
                )?;
            }
            // FFN mHC post -> writes `d_h_out2` (flip buffer!); `d_hc_pre_a` already holds `f_pre` on GPU!
            self.nv.launch_dsv41_mhc_post(
                d_h_in2,
                self.d_sub_y,
                self.d_hc_post,
                self.d_hc_comb,
                d_h_out2,
                dim as u32,
                n as u32,
                self.stream_compute,
            )?;
            cur_h_is_a = !cur_h_is_a;

            // v9.6 FULL-DUPLEX NON-COLLIDING TAIL `PredDMA` PRE-ISSUE: Blast any remaining Layer `l+1`
            // predicted RAM-hit experts (up to `pred_dma_max <= 4`) over CE0 (`stream_dma`) into IDLE
            // `dma_ring[0..RAM_RING_N]` slots first (never colliding with Early-`PredDMA` slots!)
            if !next_pred_dma_cands.is_empty()
                && in_flight_pred_dma_len < pred_dma_max
                && l + 1 < self.layers.len()
            {
                let nl1 = l + 1;
                let nl1_reg = self
                    .ram_slabs
                    .get(nl1)
                    .map(|s| s.is_registered())
                    .unwrap_or(false);
                if nl1_reg {
                    let mut early_slot_mask: u32 = 0;
                    for &(_, _, si) in &in_flight_pred_dma[..in_flight_pred_dma_len] {
                        early_slot_mask |= 1u32 << si;
                    }
                    let mut slot_order = [0usize; RAM_RING_N];
                    let mut so_len = 0usize;
                    for s in 0..RAM_RING_N {
                        if (early_slot_mask & (1u32 << s)) == 0
                            && (used_ram_ring_mask & (1u32 << s)) == 0
                        {
                            slot_order[so_len] = s;
                            so_len += 1;
                        }
                    }
                    for s in 0..RAM_RING_N {
                        if (early_slot_mask & (1u32 << s)) == 0
                            && (used_ram_ring_mask & (1u32 << s)) != 0
                        {
                            slot_order[so_len] = s;
                            so_len += 1;
                        }
                    }
                    let mut pcnt = in_flight_pred_dma_len;
                    let mut so_idx = 0usize;
                    for &(peid, _, _) in &next_pred_dma_cands {
                        if pcnt >= pred_dma_max
                            || so_idx >= so_len
                            || self.vram_has(nl1, peid)
                            || in_flight_pred_dma[..pcnt]
                                .iter()
                                .any(|&(_, pe, _)| pe == peid)
                        {
                            continue;
                        }
                        if let Some(&ri) = self.ram_map.get(&(nl1, peid)) {
                            let s_idx = slot_order[so_idx];
                            so_idx += 1;
                            let sz = self.expert_meta[nl1 * e_count + peid].total_blob_bytes;
                            let slot_in_layer = ri - nl1 * self.ram_slots_per_layer;
                            let ram_off = slot_in_layer * self.ram_slot_stride;
                            let src_ptr = unsafe {
                                self.ram_slabs[nl1].as_ptr().add(ram_off) as *const std::ffi::c_void
                            };
                            let slot = &mut self.dma_ring[s_idx];
                            if slot.gpu.has_compute {
                                self.nv
                                    .drv
                                    .stream_wait_event(self.stream_dma, slot.gpu.compute_done_ev)?;
                            }
                            unsafe { self.nv.drv.upload_async_raw(
                                slot.gpu.d_base,
                                src_ptr,
                                sz,
                                self.stream_dma,
                            ) }?;
                            self.nv
                                .drv
                                .record_event_on_stream(slot.dma_done_ev, self.stream_dma)?;
                            *pcie_bytes += sz as u64;
                            in_flight_pred_dma[pcnt] = (nl1, peid, s_idx);
                            pcnt += 1;
                            self.prof_pred_dma_sent += 1;
                        }
                    }
                    in_flight_pred_dma_len = pcnt;
                }
            }

            // Admit remaining NVMe & confirmed PredA-hit experts into Tier-1 RAM slab WHILE GPU executes tail + mhc_post!
            let t_ad = if prof { Some(Instant::now()) } else { None };
            for (eid, s_idx, sz) in deferred_admits {
                self.admit_to_ram_lru_from_slot((l, eid), s_idx, sz, layer_tick);
            }
            for (eid, slab_idx, sz) in deferred_pf_admits {
                if !self.vram_has(l, eid) && !self.ram_has(l, eid) {
                    if let Some(vi) = self.reserve_ram_victim_slot((l, eid), layer_tick, 0) {
                        let ram_off = (vi - l * self.ram_slots_per_layer) * self.ram_slot_stride;
                        unsafe {
                            self.ram_slabs[l].with_disjoint_mut_slice(ram_off, sz, |dst| {
                                dst.copy_from_slice(&self.prefetch_slabs[slab_idx].as_slice()[..sz]);
                            });
                        }
                        self.tick += 1;
                        self.ram_lru[vi].key = Some((l, eid));
                        self.ram_lru[vi].last_tick = self.tick;
                        self.ram_map.insert((l, eid), vi);
                        self.set_ram_bit(l, eid, true);
                    }
                }
            }
            // Non-blocking reap of finished/cancelled prefetch banks (0.0 ms CPU stall inside 40-layer loop!)
            let mut idx_d = 0usize;
            while idx_d < pending_drain.len() {
                if self.try_release_prefetch(&mut pending_drain[idx_d]) {
                    pending_drain.swap_remove(idx_d);
                } else {
                    idx_d += 1;
                }
            }
            if let Some(t) = t_ad {
                self.prof_admit_us += t.elapsed().as_micros() as u64;
            }
        }

        // 3. Final mHC collapse (`d_hc_pre_a`) + RMSNorm + 6-bpw LM Head (`5120 -> 129280`)
        let d_h_final = if cur_h_is_a { self.d_h_a } else { self.d_h_b };
        self.nv.launch_dsv41_mhc_collapse_rmsnorm(
            d_h_final,
            self.d_hc_pre_a,
            self.d_final_norm,
            self.d_x,
            dim as u32,
            eps,
            n as u32,
            self.stream_compute,
        )?;
        self.launch_exl3(&self.head, self.d_x, self.d_logits, n as u32)?;
        self.seq_len = base_pos + n;
        self.ring_high_water = self.ring_high_water.max(self.seq_len);

        // Ensure all background prefetch & Engram workers finish and unlock/admit direct-to-RAM slots!
        for old in pending_drain.drain(..) {
            self.release_prefetch(Some(old));
        }
        for b in 0..4 {
            self.release_prefetch(in_flight_pf[b].take());
        }
        drop(in_flight_eng);
        Ok(())
    }

    /// Update CSA2 compressed KV (`comp_kv`) & indexer keys (`comp_index_k_host`) on kv-source layers `[2,8,14,20]`.
    fn update_csa2_kv_source(
        &mut self,
        l: usize,
        base_pos: usize,
        n: usize,
        d_cos: CuDevicePtr,
        d_sin: CuDevicePtr,
    ) -> Result<(usize, usize), BackendError> {
        let ratio = self.layers[l].ratio;
        let hd = self.cfg.head_dim;
        let rd = self.cfg.qk_rope_head_dim;
        let eps = self.cfg.rms_norm_eps;
        let idx_dim = self.cfg.index_head_dim;

        let mut emitted_groups: Vec<usize> = Vec::new();
        if ratio == 1 {
            let wkv = self.layers[l].comp_wkv.as_ref().unwrap();
            self.nv.launch_exl3_mul1_linear_stream(
                wkv.d_trellis, wkv.d_suh, wkv.d_svh, self.d_x, self.d_x_rot, self.d_y_rot,
                self.d_comp_lat, wkv.in_dim, wkv.out_dim, wkv.packed_u16, n as u32, self.stream_compute,
            )?;
            self.nv.launch_rmsnorm(
                self.d_comp_lat,
                self.layers[l].d_comp_norm.unwrap(),
                self.d_comp_lat,
                hd as u32,
                eps,
                n as u32,
                self.stream_compute,
            )?;
            for m in 0..n {
                emitted_groups.push(base_pos + m);
            }
        } else {
            // ZERO-SYNC ON-GPU ratio == 2 softmax-weighted 2-token compression!
            let d_raw_kv = self.layers[l].d_comp_raw_kv.unwrap();
            let d_raw_g = self.layers[l].d_comp_raw_g.unwrap();
            let d_pend_kv = self.layers[l].d_comp_pend_kv.unwrap();
            let d_pend_g = self.layers[l].d_comp_pend_g.unwrap();
            let has_pend = base_pos % 2;
            if has_pend == 1 {
                self.nv.drv.copy_dtod_async(d_raw_kv, d_pend_kv, hd * 4, self.stream_compute)?;
                self.nv.drv.copy_dtod_async(d_raw_g, d_pend_g, hd * 4, self.stream_compute)?;
            }
            let wkv = self.layers[l].comp_wkv.as_ref().unwrap();
            let dst_kv = d_raw_kv + (has_pend * hd * 4) as u64;
            self.nv.launch_exl3_mul1_linear_stream(
                wkv.d_trellis, wkv.d_suh, wkv.d_svh, self.d_x, self.d_x_rot, self.d_y_rot,
                dst_kv, wkv.in_dim, wkv.out_dim, wkv.packed_u16, n as u32, self.stream_compute,
            )?;
            let wg = self.layers[l].comp_wgate.as_ref().unwrap();
            let dst_g = d_raw_g + (has_pend * hd * 4) as u64;
            self.nv.launch_exl3_mul1_linear_stream(
                wg.d_trellis, wg.d_suh, wg.d_svh, self.d_x, self.d_x_rot, self.d_y_rot,
                dst_g, wg.in_dim, wg.out_dim, wg.packed_u16, n as u32, self.stream_compute,
            )?;

            let total_rows = has_pend + n;
            if total_rows % 2 == 1 {
                let last_off = ((total_rows - 1) * hd * 4) as u64;
                self.nv.drv.copy_dtod_async(d_pend_kv, d_raw_kv + last_off, hd * 4, self.stream_compute)?;
                self.nv.drv.copy_dtod_async(d_pend_g, d_raw_g + last_off, hd * 4, self.stream_compute)?;
            }
            let full_groups = total_rows / 2;
            if full_groups == 0 {
                return Ok((0, 0));
            }
            let first_group = (base_pos - has_pend) / 2;
            for fg in 0..full_groups {
                emitted_groups.push(first_group + fg);
            }
            self.nv.launch_dsv41_csa2_ratio2_merge(
                d_raw_kv,
                d_raw_g,
                self.d_comp_lat,
                hd as u32,
                full_groups as u32,
                self.stream_compute,
            )?;
            self.nv.launch_rmsnorm(
                self.d_comp_lat,
                self.layers[l].d_comp_norm.unwrap(),
                self.d_comp_lat,
                hd as u32,
                eps,
                full_groups as u32,
                self.stream_compute,
            )?;
        }

        let ng = emitted_groups.len();
        if ng == 0 {
            return Ok((0, 0));
        }

        // Indexer keys (before RoPE on `d_comp_lat`!)
        if let (Some(ref iwk), Some(d_kn)) = (&self.layers[l].idx_wk, self.layers[l].d_idx_k_norm) {
            self.nv.launch_exl3_mul1_linear_stream(
                iwk.d_trellis, iwk.d_suh, iwk.d_svh, self.d_comp_lat, self.d_x_rot, self.d_y_rot,
                self.d_idx_k, iwk.in_dim, iwk.out_dim, iwk.packed_u16, ng as u32, self.stream_compute,
            )?;
            self.nv.launch_rmsnorm(
                self.d_idx_k, d_kn, self.d_idx_k, idx_dim as u32, eps, ng as u32, self.stream_compute,
            )?;
            for (gi, &grp) in emitted_groups.iter().enumerate() {
                self.nv.launch_dsv41_rope_tail(
                    self.d_idx_k + (gi * idx_dim * 4) as u64,
                    d_cos,
                    d_sin,
                    (grp * ratio) as u32,
                    1,
                    1,
                    idx_dim as u32,
                    rd as u32,
                    false,
                    self.stream_compute,
                )?;
            }
            // Store indexer keys purely on GPU (`d_comp_idx_k`) with ZERO sync! Lazily synced only if seq > index_topk.
            if let Some(d_cik) = self.layers[l].d_comp_idx_k {
                for (gi, &grp) in emitted_groups.iter().enumerate() {
                    self.nv.drv.copy_dtod_async(
                        d_cik + (grp * idx_dim * 4) as u64,
                        self.d_idx_k + (gi * idx_dim * 4) as u64,
                        idx_dim * 4,
                        self.stream_compute,
                    )?;
                }
            }
        }

        // Apply RoPE at `grp * ratio` to compressed latents and store into `d_comp_kv`
        let d_ckv = self.layers[l].d_comp_kv.unwrap();
        for (gi, &grp) in emitted_groups.iter().enumerate() {
            let p_lat = self.d_comp_lat + (gi * hd * 4) as u64;
            self.nv.launch_dsv41_rope_tail(
                p_lat,
                d_cos,
                d_sin,
                (grp * ratio) as u32,
                1,
                1,
                hd as u32,
                rd as u32,
                false,
                self.stream_compute,
            )?;
            self.nv.drv.copy_dtod_async(
                d_ckv + (grp * hd * 4) as u64,
                p_lat,
                hd * 4,
                self.stream_compute,
            )?;
        }
        Ok((emitted_groups[0], emitted_groups.len()))
    }

    /// Run CSA2 indexer top-512 selection (`index_source_layer_ids = [2,8,14,20,24,28,32,36]`).
    #[allow(clippy::too_many_arguments)]
    fn run_csa2_indexer(
        &mut self,
        l: usize,
        kv_src: usize,
        base_pos: usize,
        n: usize,
        ratio: usize,
        d_cos: CuDevicePtr,
        d_sin: CuDevicePtr,
        active_topk_len: &mut [usize; 8],
        active_topk_is_iota: &mut bool,
        active_cand_blocks: &mut Vec<Vec<bool>>,
    ) -> Result<(), BackendError> {
        let n_comp_end = (base_pos + n) / ratio;
        if n_comp_end == 0 {
            for m in 0..n {
                active_topk_len[m] = 0;
            }
            *active_topk_is_iota = true;
            return Ok(());
        }
        let bsize = self.cfg.candidate_block_size;
        let nb = (n_comp_end + bsize - 1) / bsize;
        // 100% mathematically exact short-circuit: when every compressed entry fits inside `index_topk` (512)
        // AND every block fits inside `candidate_topk_blocks` (2048), ALL visible entries `0..vis` are always
        // selected in ascending order — ZERO GPU syncs, ZERO `idx_wq_b` GEMVs, and ZERO HtoD uploads (`d_iota_idx`)!
        if n_comp_end <= self.cfg.index_topk && nb <= self.cfg.candidate_topk_blocks {
            if l == self.cfg.candidate_source_layer_id {
                active_cand_blocks.clear();
                for _ in 0..n {
                    active_cand_blocks.push(vec![true; nb]);
                }
            }
            for m in 0..n {
                active_topk_len[m] = ((base_pos + m + 1) / ratio).min(n_comp_end);
            }
            *active_topk_is_iota = true;
            return Ok(());
        }
        *active_topk_is_iota = false;

        let ih = self.cfg.index_n_heads;
        let idim = self.cfg.index_head_dim;
        let rd = self.cfg.qk_rope_head_dim;
        let dim = self.cfg.hidden_size;

        // v8.6 Lazy-load CSA2 indexer (`idx_wq_b` + `d_idx_proj`) on first seq > index_topk (-60 MB VRAM!)
        if self.layers[l].idx_wq_b.is_none() {
            let pfx = format!("layers.{l}");
            self.layers[l].idx_wq_b = Some(Exl3LinearGpu::load(
                &self.nv,
                &mut self.dense_arena,
                &self.store,
                &format!("{pfx}.attn.indexer.wq_b"),
            )?);
            let (_, v) = self
                .store
                .read_as_f32(&format!("{pfx}.attn.indexer.weights_proj.weight"))
                .map_err(|e| BackendError::Shape(format!("{pfx}.attn.indexer.weights_proj.weight: {e}")))?;
            self.layers[l].d_idx_proj = Some(self.dense_arena.upload(&self.nv.drv, &v)?);
        }

        let iqb = self.layers[l].idx_wq_b.as_ref().unwrap();
        self.nv.launch_exl3_mul1_linear_stream(
            iqb.d_trellis, iqb.d_suh, iqb.d_svh, self.d_qa, self.d_x_rot, self.d_y_rot,
            self.d_idx_q, iqb.in_dim, iqb.out_dim, iqb.packed_u16, n as u32, self.stream_compute,
        )?;
        self.nv.launch_dsv41_rope_tail(
            self.d_idx_q, d_cos, d_sin, base_pos as u32, n as u32, ih as u32, idim as u32,
            rd as u32, false, self.stream_compute,
        )?;
        let d_proj = self.layers[l].d_idx_proj.unwrap();
        self.nv.launch_f32_gemm_batch_stream(
            d_proj,
            self.d_x,
            self.d_idx_w,
            ih as u32,
            dim as u32,
            n as u32,
            self.stream_compute,
        )?;

        // v11.0 Zero-Sync On-GPU CSA2 Indexer (Scoring + Exact Radix Top-K in ascending order!)
        // Eliminates the 1,557 ms CPU sync + 86M-FMA scalar loop whenever `seq > index_topk` (up to 16K ctx)!
        let w_scale = ((idim * ih) as f32).sqrt().recip();
        let kk = self.cfg.index_topk.min(n_comp_end);
        if self.env.gpu_indexer && idim == 128 && nb <= self.cfg.candidate_topk_blocks {
            if let Some(d_cik) = self.layers[kv_src].d_comp_idx_k {
                self.nv.launch_dsv41_csa2_indexer_gpu(
                    self.d_idx_q,
                    self.d_idx_w,
                    d_cik,
                    self.d_idx_scores,
                    self.d_c_idx,
                    base_pos as u32,
                    ratio as u32,
                    n_comp_end as u32,
                    ih as u32,
                    w_scale,
                    kk as u32,
                    self.cfg.index_topk as u32,
                    n as u32,
                    self.stream_compute,
                )?;
                if l == self.cfg.candidate_source_layer_id {
                    active_cand_blocks.clear();
                    for _ in 0..n {
                        active_cand_blocks.push(vec![true; nb]);
                    }
                }
                for m in 0..n {
                    active_topk_len[m] = ((base_pos + m + 1) / ratio).min(n_comp_end).min(kk);
                }
                return Ok(());
            }
        }

        self.nv.drv.sync_stream(self.stream_compute)?;

        // Lazily pull any newly written GPU indexer keys (`d_comp_idx_k`) to host only when seq > index_topk!
        if let Some(d_cik) = self.layers[kv_src].d_comp_idx_k {
            let synced = self.layers[kv_src].comp_idx_k_synced_rows;
            if n_comp_end > synced {
                let rows = n_comp_end - synced;
                let dst = &mut self.layers[kv_src].comp_index_k_host
                    [synced * idim..n_comp_end * idim];
                self.nv.drv.download(d_cik + (synced * idim * 4) as u64, dst)?;
                self.layers[kv_src].comp_idx_k_synced_rows = synced + rows;
            }
        }

        let mut iq_h = vec![0.0f32; n * ih * idim];
        let mut wts_h = vec![0.0f32; n * ih];
        self.nv.drv.download(self.d_idx_q, &mut iq_h)?;
        self.nv.drv.download(self.d_idx_w, &mut wts_h)?;

        let ik_all = &self.layers[kv_src].comp_index_k_host;

        if l == self.cfg.candidate_source_layer_id {
            active_cand_blocks.clear();
        }

        for m in 0..n {
            let vis = (base_pos + m + 1) / ratio;
            let mut scores = vec![f32::NEG_INFINITY; n_comp_end];
            for j in 0..vis.min(n_comp_end) {
                let ik = &ik_all[j * idim..(j + 1) * idim];
                let mut sc = 0.0f32;
                for h in 0..ih {
                    let qv = &iq_h[(m * ih + h) * idim..(m * ih + h + 1) * idim];
                    let mut dot = 0.0f32;
                    for d in 0..idim {
                        dot += qv[d] * ik[d];
                    }
                    if dot > 0.0 {
                        sc += dot * wts_h[m * ih + h] * w_scale;
                    }
                }
                scores[j] = sc;
            }
            if l == self.cfg.candidate_source_layer_id {
                let nb = (n_comp_end + bsize - 1) / bsize;
                let mut bmax = vec![f32::NEG_INFINITY; nb];
                for j in 0..n_comp_end {
                    let b = j / bsize;
                    if scores[j] > bmax[b] {
                        bmax[b] = scores[j];
                    }
                }
                if vis > 0 {
                    bmax[(vis - 1) / bsize] = f32::INFINITY;
                }
                let mut border: Vec<(usize, f32)> = bmax.iter().copied().enumerate().collect();
                border.sort_by(|a, b| b.1.total_cmp(&a.1));
                let mut mask = vec![false; nb];
                for &(bi, mv) in border.iter().take(self.cfg.candidate_topk_blocks.min(nb)) {
                    if mv > f32::NEG_INFINITY {
                        mask[bi] = true;
                    }
                }
                active_cand_blocks.push(mask);
            } else if l > self.cfg.candidate_source_layer_id && m < active_cand_blocks.len() {
                let mask = &active_cand_blocks[m];
                for j in 0..n_comp_end {
                    if !mask.get(j / bsize).copied().unwrap_or(false) {
                        scores[j] = f32::NEG_INFINITY;
                    }
                }
            }
            let mut order: Vec<(usize, f32)> = scores.into_iter().enumerate().collect();
            order.sort_by(|a, b| b.1.total_cmp(&a.1));
            let mut picks: Vec<i32> = order
                .into_iter()
                .take(kk)
                .filter_map(|(j, s)| if j < vis && s > f32::NEG_INFINITY { Some(j as i32) } else { None })
                .collect();
            picks.sort_unstable();
            active_topk_len[m] = picks.len();
            if !picks.is_empty() {
                let dst = self.d_c_idx + (m * self.cfg.index_topk * 4) as u64;
                self.nv.drv.upload_into(dst, &picks)?;
            }
        }
        Ok(())
    }

    /// Absorb `n` committed target taps (`dspark.d_taps[0..n]`) at positions `start..start+n`
    /// into all 3 DSpark (`mtp.0/1/2`) sliding-window KV rings!
    fn dspark_absorb(&mut self, n: usize, start: usize) -> Result<(), BackendError> {
        let Some(ds) = self.dspark.take() else {
            return Ok(());
        };
        let mut ds = ds;
        let res = (|| -> Result<(), BackendError> {
            let dim = self.cfg.hidden_size;
            let hd = self.cfg.head_dim;
            let rd = self.cfg.qk_rope_head_dim;
            let eps = self.cfg.rms_norm_eps;
            let ring_size = self.ring_size;

            // main_x = rmsnorm(exl3(main_proj, taps[0..n]), main_norm, eps) -> stored in `self.d_x`
            self.launch_exl3(&ds.main_proj, ds.d_taps, self.d_x, n as u32)?;
            self.nv.launch_rmsnorm(
                self.d_x,
                ds.d_main_norm,
                self.d_x,
                dim as u32,
                eps,
                n as u32,
                self.stream_compute,
            )?;

            for b in &ds.blocks {
                if hd == 512 && rd == 64 && b.wkv.out_dim == 512 {
                    self.nv.launch_exl3_had128(
                        self.d_x,
                        self.d_x_rot,
                        b.wkv.d_suh,
                        b.wkv.in_dim,
                        n as u32,
                        0,
                        self.stream_compute,
                    )?;
                    self.nv.launch_exl3_mul1_gemm_only_stream(
                        b.wkv.d_trellis,
                        self.d_x_rot,
                        self.d_y_rot,
                        b.wkv.in_dim,
                        b.wkv.out_dim,
                        b.wkv.packed_u16,
                        n as u32,
                        self.stream_compute,
                    )?;
                    self.nv.launch_dsv41_kv_had128_rmsnorm_rope_store(
                        self.d_y_rot,
                        b.wkv.d_svh,
                        b.d_kv_norm,
                        self.d_kv,
                        b.d_ring_kv,
                        self.d_rope_plain_cos,
                        self.d_rope_plain_sin,
                        0,
                        start as u32,
                        ring_size as u32,
                        eps,
                        n as u32,
                        self.stream_compute,
                    )?;
                } else {
                    self.launch_exl3(&b.wkv, self.d_x, self.d_kv, n as u32)?;
                    self.nv.launch_rmsnorm(
                        self.d_kv,
                        b.d_kv_norm,
                        self.d_kv,
                        hd as u32,
                        eps,
                        n as u32,
                        self.stream_compute,
                    )?;
                    self.nv.launch_dsv41_rope_tail(
                        self.d_kv,
                        self.d_rope_plain_cos,
                        self.d_rope_plain_sin,
                        start as u32,
                        n as u32,
                        1,
                        hd as u32,
                        rd as u32,
                        false,
                        self.stream_compute,
                    )?;
                    for m in 0..n {
                        let slot = (start + m) % ring_size;
                        self.nv.drv.copy_dtod_async(
                            b.d_ring_kv + (slot * hd * 4) as u64,
                            self.d_kv + (m * hd * 4) as u64,
                            hd * 4,
                            self.stream_compute,
                        )?;
                    }
                }
            }
            ds.absorbed = start + n;
            Ok(())
        })();
        self.dspark = Some(ds);
        if res.is_ok() {
            self.ds_ring_high_water = self.ds_ring_high_water.max(start + n);
        }
        res
    }

    /// v8.7 Static DSpark Block Attention + mHC + Router prefix (shared by boot-time `warm_cuda_graphs`
    /// and runtime `dspark_draft`!).
    fn launch_ds_attn_to_router(
        &self,
        blk: &DsparkBlockGpu,
        d_block_c_idx: CuDevicePtr,
        d_ubo: CuDevicePtr,
        q0: u32,
        n: usize,
    ) -> Result<(), BackendError> {
        let dim = self.cfg.hidden_size;
        let nh = self.cfg.num_attention_heads;
        let hd = self.cfg.head_dim;
        let rd = self.cfg.qk_rope_head_dim;
        let eps = self.cfg.rms_norm_eps;
        let mtp_e = self.cfg.dspark_n_routed_experts;

        self.launch_hc_mixes(self.d_h_a, &blk.hc_attn, self.d_hc_pre_b, n)?;
        self.nv.launch_dsv41_mhc_collapse_rmsnorm(
            self.d_h_a,
            self.d_hc_pre_a,
            blk.d_attn_norm,
            self.d_x,
            dim as u32,
            eps,
            n as u32,
            self.stream_compute,
        )?;
        self.launch_wq_a_wkv_fused(
            &blk.wq_a,
            blk.d_q_norm,
            &blk.wkv,
            blk.d_kv_norm,
            0, // temporary block KVs (NOT written to ring!)
            self.d_rope_plain_cos,
            self.d_rope_plain_sin,
            d_ubo,
            q0,
            n,
        )?;
        self.launch_exl3(&blk.wq_b, self.d_qa, self.d_q, n as u32)?;
        self.nv.launch_dsv41_rope_tail_ubo(
            self.d_q,
            self.d_rope_plain_cos,
            self.d_rope_plain_sin,
            q0,
            d_ubo,
            n as u32,
            nh as u32,
            hd as u32,
            rd as u32,
            false,
            self.stream_compute,
        )?;
        let (inv_c, inv_s) = if hd == 512 && rd == 64 {
            (self.d_rope_plain_cos, self.d_rope_plain_sin)
        } else {
            (0, 0)
        };
        self.nv.launch_dsv41_mqa_attn_batch_fused(
            self.d_q,
            blk.d_ring_kv,
            self.d_kv,
            d_block_c_idx,
            blk.d_sink,
            self.d_attn_o,
            q0,
            self.cfg.sliding_window as u32,
            self.ring_size as u32,
            0,
            &[n; 8],
            n as u32,
            nh as u32,
            hd as u32,
            0,
            inv_c,
            inv_s,
            d_ubo,
            0,
            self.stream_compute,
        )?;
        if inv_c == 0 {
            self.nv.launch_dsv41_rope_tail_ubo(
                self.d_attn_o,
                self.d_rope_plain_cos,
                self.d_rope_plain_sin,
                q0,
                d_ubo,
                n as u32,
                nh as u32,
                hd as u32,
                rd as u32,
                true,
                self.stream_compute,
            )?;
        }
        self.run_wo_ab_mhc_post(&blk.wo_a, &blk.wo_b, self.d_h_a, self.d_h_b, n)?;
        self.launch_hc_mixes(self.d_h_b, &blk.hc_ffn, self.d_hc_pre_a, n)?;
        self.nv.launch_dsv41_mhc_collapse_rmsnorm(
            self.d_h_b,
            self.d_hc_pre_b,
            blk.d_ffn_norm,
            self.d_x,
            dim as u32,
            eps,
            n as u32,
            self.stream_compute,
        )?;
        self.nv.launch_q8_gemm_batch_stream(
            blk.d_gate_w,
            blk.d_gate_s,
            self.d_x,
            self.d_router,
            mtp_e as u32,
            dim as u32,
            n as u32,
            self.stream_compute,
        )
    }

    /// Run 1 single 3-layer **DSpark (`mtp.0/1/2` + rank-256 `markov_head`)** pass to propose
    /// `k_draft` (`<= dspark_block_size = 5`) speculative draft tokens after `token` (which sits at `q0`)!
    /// v8.2 Turbo mode (`turbo_mode = true` in `CartridgeSpec`): Cooperative Batch-Union Coalescing +
    /// Chen-Yao `draft_topk=2` + Direct-to-RAM-Cache NVMe reads + Overlapped `d_xc` DMA (100% lossless target verify!).
    fn dspark_draft(
        &mut self,
        token: u32,
        q0: usize,
        k_draft: usize,
        turbo_mode: bool,
        draft_top_k_override: usize,
        pcie_bytes: &mut u64,
    ) -> Result<Vec<u32>, BackendError> {
        let Some(mut ds) = self.dspark.take() else {
            return Ok(Vec::new());
        };
        let res = (|| -> Result<Vec<u32>, BackendError> {
            let n = self.cfg.dspark_block_size.min(8);
            let k_out = k_draft.min(n);
            let dim = self.cfg.hidden_size;
            let eps = self.cfg.rms_norm_eps;
            let mtp_e = self.cfg.dspark_n_routed_experts;
            let mtp_topk = self.cfg.dspark_num_experts_per_tok;
            let ds_topk = self
                .env
                .ds_topk_env
                .unwrap_or_else(|| {
                    if draft_top_k_override > 0 {
                        draft_top_k_override
                    } else if turbo_mode {
                        2
                    } else {
                        mtp_topk
                    }
                })
                .clamp(1, mtp_topk.min(mtp_e));
            let ds_eps: f32 = self
                .env
                .ds_eps_env
                .unwrap_or_else(|| if turbo_mode { 0.50 } else { 0.0 })
                .clamp(0.0, 0.85);
            let scale = self.cfg.routed_scaling_factor;
            let vocab = self.cfg.vocab_size;
            let rank = self.cfg.dspark_markov_rank;
            let use_graphs = self.env.use_graphs && self.nv.drv.graphs_supported();

            // Upload UBO[0] = q0 once for all 3 DSpark Display-List CUDA Graphs!
            {
                let ubo = unsafe {
                    std::slice::from_raw_parts_mut(self.step_ubo_pinned.as_mut_ptr() as *mut u32, 24)
                };
                ubo[0] = q0 as u32;
                unsafe { self.nv.drv.upload_async_raw(
                    self.d_step_ubo,
                    self.step_ubo_pinned.as_ptr(),
                    4,
                    self.stream_compute,
                ) }?;
            }

            // 1. Build input [token, noise, ..., noise] embeddings via 4K-row Host-RAM Zipf Cache!
            if !self.embed_cache.contains_key(&token) {
                let mut row_raw = vec![0u8; dim * 2];
                let off = (token as u64) * (dim as u64) * 2;
                self.store
                    .read_meta_slice_into(&self.embed_meta, off, &mut row_raw)
                    .map_err(|e| BackendError::Device(format!("dspark embed read: {e}")))?;
                let mut frow = Vec::with_capacity(dim);
                for d in 0..dim {
                    frow.push(bf16_to_f32(u16::from_le_bytes([row_raw[2 * d], row_raw[2 * d + 1]])));
                }
                if self.embed_cache.len() >= 4096 {
                    self.embed_cache.clear();
                }
                self.embed_cache.insert(token, frow);
            }
            let frow = &self.embed_cache[&token];
            let h_init_f32 = unsafe {
                std::slice::from_raw_parts_mut(
                    self.h_init_pinned.as_mut_ptr() as *mut f32,
                    n * 4 * dim,
                )
            };
            for s in 0..4 {
                h_init_f32[s * dim..(s + 1) * dim].copy_from_slice(frow);
                for m in 1..n {
                    h_init_f32[(m * 4 + s) * dim..(m * 4 + s + 1) * dim]
                        .copy_from_slice(&ds.noise_embed_host);
                }
            }
            unsafe { self.nv.drv.upload_async_raw(
                self.d_h_a,
                self.h_init_pinned.as_ptr(),
                n * 4 * dim * 4,
                self.stream_compute,
            ) }?;

            self.nv.drv.copy_dtod_async(
                self.d_hc_pre_a,
                self.d_pre_init,
                n * 4 * 4,
                self.stream_compute,
            )?;

            let mut cur_h_is_a = true;
            let mut router_host = vec![0.0f32; n * mtp_e];

            // 2. Run all 3 DSpark draft layers (`mtp.0`, `mtp.1`, `mtp.2`) via Display-List CUDA Graphs!
            for b_idx in 0..ds.blocks.len() {
                debug_assert!(cur_h_is_a);
                if use_graphs {
                    if let Some(exec) = ds.attn_graphs[b_idx] {
                        self.nv.drv.launch_graph(exec, self.stream_compute)?;
                    } else {
                        self.nv.drv.begin_capture(self.stream_compute)?;
                        let cap_res = self.launch_ds_attn_to_router(
                            &ds.blocks[b_idx],
                            ds.d_block_c_idx,
                            self.d_step_ubo,
                            q0 as u32,
                            n,
                        );
                        let graph = self.nv.drv.end_capture(self.stream_compute)?;
                        if let Err(e) = cap_res {
                            self.nv.drv.destroy_graph(graph);
                            return Err(e);
                        }
                        let exec = self.nv.drv.instantiate_graph(graph)?;
                        self.nv.drv.destroy_graph(graph);
                        ds.attn_graphs[b_idx] = Some(exec);
                        self.nv.drv.launch_graph(exec, self.stream_compute)?;
                    }
                } else {
                    self.launch_ds_attn_to_router(
                        &ds.blocks[b_idx],
                        ds.d_block_c_idx,
                        0,
                        q0 as u32,
                        n,
                    )?;
                }
                cur_h_is_a = false;
                let (d_h_in2, d_h_out2) = (self.d_h_b, self.d_h_a);

                self.nv
                    .drv
                    .record_event_on_stream(self.router_done_ev, self.stream_compute)?;
                if use_graphs {
                    if let Some(exec) = ds.shared_graphs[b_idx] {
                        self.nv.drv.launch_graph(exec, self.stream_compute)?;
                    } else {
                        self.nv.drv.begin_capture(self.stream_compute)?;
                        let cap_res = self.launch_shared_expert(
                            &ds.blocks[b_idx].shared_w1,
                            &ds.blocks[b_idx].shared_w3,
                            &ds.blocks[b_idx].shared_w2,
                            n,
                        );
                        let graph = self.nv.drv.end_capture(self.stream_compute)?;
                        if let Err(e) = cap_res {
                            self.nv.drv.destroy_graph(graph);
                            return Err(e);
                        }
                        let exec = self.nv.drv.instantiate_graph(graph)?;
                        self.nv.drv.destroy_graph(graph);
                        ds.shared_graphs[b_idx] = Some(exec);
                        self.nv.drv.launch_graph(exec, self.stream_compute)?;
                    }
                } else {
                    self.launch_shared_expert(
                        &ds.blocks[b_idx].shared_w1,
                        &ds.blocks[b_idx].shared_w3,
                        &ds.blocks[b_idx].shared_w2,
                        n,
                    )?;
                }

                // Overlapped tiny router download on dedicated `stream_dtoh` while `shared_experts` runs!
                let mtp_router_bytes = n * mtp_e * 4;
                self.nv
                    .drv
                    .stream_wait_event(self.stream_dtoh, self.router_done_ev)?;
                unsafe { self.nv.drv.download_async_raw(
                    self.router_pinned.as_mut_ptr(),
                    self.d_router,
                    mtp_router_bytes,
                    self.stream_dtoh,
                ) }?;
                self.nv.drv.sync_stream(self.stream_dtoh)?;
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        self.router_pinned.as_ptr() as *const f32,
                        router_host.as_mut_ptr(),
                        n * mtp_e,
                    );
                }

                // v8.6 DSpark Zero-NVMe / VRAM-Only + Batch-Union Coalesced Router (cached env!)
                let ds_vram_only = self.env.ds_vram_only
                    && (ds.vram_bits[b_idx][0] | ds.vram_bits[b_idx][1]).count_ones() as usize >= 1;
                let ds_no_nvme = !ds_vram_only
                    && self.env.ds_no_nvme
                    && ((ds.vram_bits[b_idx][0] | ds.ram_bits[b_idx][0]).count_ones()
                        + (ds.vram_bits[b_idx][1] | ds.ram_bits[b_idx][1]).count_ones()) as usize
                        >= ds_topk;
                let mut exp_w: Vec<(usize, [f32; 8])> = Vec::with_capacity(n * ds_topk);
                let add_ds_w = |v: &mut Vec<(usize, [f32; 8])>, eid: usize, m: usize, w: f32| {
                    for (oe, arr) in v.iter_mut() {
                        if *oe == eid {
                            arr[m] = w;
                            return;
                        }
                    }
                    let mut arr = [0.0f32; 8];
                    arr[m] = w;
                    v.push((eid, arr));
                };
                let bias = &ds.blocks[b_idx].gate_bias;
                if (ds_eps <= 0.0 && !ds_no_nvme && !ds_vram_only) || mtp_e > 128 {
                    for m in 0..n {
                        let r_sl = &router_host[m * mtp_e..(m + 1) * mtp_e];
                        let mut sc: Vec<(usize, f32, f32)> = r_sl
                            .iter()
                            .enumerate()
                            .map(|(i, &z)| {
                                let s = sqrtsoftplus(z);
                                (i, s, s + bias[i])
                            })
                            .collect();
                        sc.sort_by(|a, b| b.2.total_cmp(&a.2));
                        sc.truncate(ds_topk);
                        let sum: f32 = sc.iter().map(|x| x.1).sum::<f32>() + 1e-20;
                        for (eid, s, _) in sc {
                            add_ds_w(&mut exp_w, eid, m, (s / sum) * scale);
                        }
                    }
                } else {
                    let has_ds_pool = ((ds.vram_bits[b_idx][0] | ds.ram_bits[b_idx][0]).count_ones()
                        + (ds.vram_bits[b_idx][1] | ds.ram_bits[b_idx][1]).count_ones())
                        as usize
                        >= ds_topk;
                    let allowed_for = |m: usize, e: usize| -> bool {
                        if ds_vram_only {
                            ds.vram_has(b_idx, e)
                        } else if ds_no_nvme || (m >= 1 && has_ds_pool) {
                            // v9.3 Asymmetric Sharp DSpark: m=0 can fetch cold experts when DS_NO_NVME=0
                            // (keeping Turn-1 prose Spec alpha at 80%+!), while noise slots m>=1 NEVER
                            // trigger NVMe reads!
                            ds.vram_has(b_idx, e) || ds.ram_has(b_idx, e)
                        } else {
                            true
                        }
                    };
                    let mut s_arr = [[0.0f32; 128]; 8];
                    let mut sel_arr = [[0.0f32; 128]; 8];
                    let mut sel_min = [f32::INFINITY; 8];
                    let mut top1_raw = [(0usize, 0.0f32, f32::NEG_INFINITY); 8];
                    for m in 0..n {
                        let r_sl = &router_host[m * mtp_e..(m + 1) * mtp_e];
                        let mut mn = f32::INFINITY;
                        let mut best = (0usize, 0.0f32, f32::NEG_INFINITY);
                        for i in 0..mtp_e {
                            let s = sqrtsoftplus(r_sl[i]);
                            let sel = s + bias[i];
                            s_arr[m][i] = s;
                            sel_arr[m][i] = sel;
                            if sel < mn {
                                mn = sel;
                            }
                            if allowed_for(m, i) && sel > best.2 {
                                best = (i, s, sel);
                            }
                        }
                        sel_min[m] = mn;
                        top1_raw[m] = best;
                    }
                    let mut batch_comm = [0u64; 2];
                    let b_has = |bits: &[u64; 2], e: usize| (bits[e >> 6] >> (e & 63)) & 1 != 0;
                    let vram_mult = 1.0 / (1.0 - ds_eps);
                    let ram_mult = 1.0 / (1.0 - 0.75 * ds_eps);

                    for m in 0..n {
                        let mut picks = [(0usize, 0.0f32); 8];
                        let (e0, s0, sel0) = top1_raw[m];
                        let mn = sel_min[m];
                        let anchor = if m == 0 || ds.vram_has(b_idx, e0) || b_has(&batch_comm, e0) {
                            (e0, s0)
                        } else {
                            // v9.1 Noise-Token Batch Coalescing: m=0 stays 100% exact, while noise slots m>=1
                            // honor `ds_eps` to coalesce onto DSpark VRAM / m=0's expert (-60% DSpark PCIe DMA!).
                            let thresh = mn + (sel0 - mn).max(0.0) * (1.0 - ds_eps).max(0.15);
                            let mut best_c: Option<(usize, f32, f32)> = None;
                            let mut best_r: Option<(usize, f32, f32)> = None;
                            for i in 0..mtp_e {
                                if i == e0 || !allowed_for(m, i) || sel_arr[m][i] < thresh {
                                    continue;
                                }
                                if ds.vram_has(b_idx, i) || b_has(&batch_comm, i) {
                                    if best_c.map(|b| sel_arr[m][i] > b.2).unwrap_or(true) {
                                        best_c = Some((i, s_arr[m][i], sel_arr[m][i]));
                                    }
                                } else if !ds.ram_has(b_idx, e0) && ds.ram_has(b_idx, i) {
                                    if best_r.map(|b| sel_arr[m][i] > b.2).unwrap_or(true) {
                                        best_r = Some((i, s_arr[m][i], sel_arr[m][i]));
                                    }
                                }
                            }
                            if let Some((e, s, _)) = best_c {
                                (e, s)
                            } else if let Some((e, s, _)) = best_r {
                                (e, s)
                            } else {
                                (e0, s0)
                            }
                        };
                        picks[0] = anchor;
                        let mut plen = 1usize;
                        batch_comm[anchor.0 >> 6] |= 1u64 << (anchor.0 & 63);

                        while plen < ds_topk {
                            let mut best_e = usize::MAX;
                            let mut best_s = 0.0f32;
                            let mut best_score = f32::NEG_INFINITY;
                            for i in 0..mtp_e {
                                if !allowed_for(m, i) || picks[..plen].iter().any(|&(pe, _)| pe == i) {
                                    continue;
                                }
                                let rel = (sel_arr[m][i] - mn).max(0.0);
                                let mult = if ds.vram_has(b_idx, i) || b_has(&batch_comm, i) {
                                    vram_mult
                                } else if ds.ram_has(b_idx, i) {
                                    ram_mult
                                } else {
                                    1.0
                                };
                                let sc = rel * mult;
                                if sc > best_score {
                                    best_score = sc;
                                    best_e = i;
                                    best_s = s_arr[m][i];
                                }
                            }
                            if best_e == usize::MAX {
                                break;
                            }
                            picks[plen] = (best_e, best_s);
                            plen += 1;
                            batch_comm[best_e >> 6] |= 1u64 << (best_e & 63);
                        }
                        let sum: f32 = picks[..plen].iter().map(|x| x.1).sum::<f32>() + 1e-20;
                        let inv = scale / sum;
                        for &(eid, s) in &picks[..plen] {
                            add_ds_w(&mut exp_w, eid, m, s * inv);
                        }
                    }
                }
                exp_w.sort_unstable_by_key(|x| x.0);

                // 3-way partition MTP routed experts: Tier-0 DSpark VRAM -> Tier-1 zero-copy RAM -> Tier-2 NVMe!
                ds.tick += 1;
                let ds_tick = ds.tick;
                let mut vram_mtp: Vec<(usize, usize, [f32; 8])> = Vec::new();
                let mut ram_mtp: Vec<(usize, [f32; 8])> = Vec::new();
                let mut nvme_mtp: Vec<(usize, [f32; 8])> = Vec::new();
                for (eid, w_arr) in exp_w {
                    let hits = w_arr.iter().filter(|&&w| w != 0.0).count() as u32;
                    ds.expert_freq[b_idx * mtp_e + eid] =
                        ds.expert_freq[b_idx * mtp_e + eid].saturating_add(hits);
                    ds.cartridge_freq[b_idx * mtp_e + eid] =
                        ds.cartridge_freq[b_idx * mtp_e + eid].saturating_add(hits);
                    if let Some(&vi) = ds.vram_map.get(&(b_idx, eid)) {
                        ds.vram_lru[vi].last_tick = ds_tick;
                        vram_mtp.push((eid, vi, w_arr));
                    } else if ds.ram_has(b_idx, eid) {
                        ds.ram_last_tick.insert((b_idx, eid), ds_tick);
                        ram_mtp.push((eid, w_arr));
                    } else {
                        nvme_mtp.push((eid, w_arr));
                    }
                }
                let ring_n = ds.dma_ring.len();
                // 0a. v9.3 OOO Pre-Issue DSpark RAM DMAs on `stream_dma` BEFORE launching `vram_mtp`!
                let pre_ds_ram = ram_mtp.len().min(ring_n);
                let mut pre_ds_ok = [false; 4];
                for k in 0..pre_ds_ram {
                    let (eid, _) = ram_mtp[k];
                    let sz = ds.blocks[b_idx].expert_meta[eid].total_blob_bytes;
                    if let Some(cached) = ds.ram_cache.get(&(b_idx, eid)) {
                        if cached.is_registered() {
                            let slot = &mut ds.dma_ring[k];
                            if slot.gpu.has_compute {
                                self.nv.drv.stream_wait_event(self.stream_dma, slot.gpu.compute_done_ev)?;
                            }
                            unsafe { self.nv.drv.upload_async_raw(
                                slot.gpu.d_base,
                                cached.as_ptr() as *const std::ffi::c_void,
                                sz,
                                self.stream_dma,
                            ) }?;
                            self.nv.drv.record_event_on_stream(slot.dma_done_ev, self.stream_dma)?;
                            *pcie_bytes += sz as u64;
                            pre_ds_ok[k] = true;
                        }
                    }
                }
                // 0b. Instant Tier-0 VRAM-hot MTP experts (v11.0 grouped 5-launch when >= 2 VRAM hits!)
                if self.env.grouped_moe && vram_mtp.len() >= 2 {
                    let mut g_items: Vec<(RoutedExpertMeta, CuDevicePtr, [f32; 8])> =
                        Vec::with_capacity(vram_mtp.len());
                    for (eid, vi, w_arr) in vram_mtp {
                        g_items.push((
                            ds.blocks[b_idx].expert_meta[eid].clone(),
                            ds.vram_lru[vi].gpu.d_base,
                            w_arr,
                        ));
                        ds.vram_lru[vi].gpu.has_compute = false;
                    }
                    let g_refs: Vec<(&RoutedExpertMeta, CuDevicePtr, [f32; 8])> =
                        g_items.iter().map(|(m, d, w)| (m, *d, *w)).collect();
                    self.launch_routed_experts_grouped_items(&g_refs, n)?;
                } else {
                    for (eid, vi, w_arr) in vram_mtp {
                        let meta = &ds.blocks[b_idx].expert_meta[eid];
                        let d_base = ds.vram_lru[vi].gpu.d_base;
                        self.launch_routed_expert_meta(meta, d_base, w_arr, n)?;
                        ds.vram_lru[vi].gpu.has_compute = false;
                    }
                }
                let mut r_cur = 0usize;
                // 1. Stream warm RAM-cached MTP experts immediately (ZERO-COPY PCIe DMA when registered!)
                for (idx_m, &(eid, w_arr)) in ram_mtp.iter().enumerate() {
                    let s_idx = r_cur % ring_n;
                    r_cur += 1;
                    let meta = &ds.blocks[b_idx].expert_meta[eid];
                    let sz = meta.total_blob_bytes;
                    if !(idx_m < pre_ds_ram && pre_ds_ok[idx_m]) {
                        let slot = &mut ds.dma_ring[s_idx];
                        if let Some(cached) = ds.ram_cache.get(&(b_idx, eid)) {
                            if cached.is_registered() {
                                if slot.gpu.has_compute {
                                    self.nv.drv.stream_wait_event(self.stream_dma, slot.gpu.compute_done_ev)?;
                                }
                                unsafe { self.nv.drv.upload_async_raw(
                                    slot.gpu.d_base,
                                    cached.as_ptr() as *const std::ffi::c_void,
                                    sz,
                                    self.stream_dma,
                                ) }?;
                                self.nv.drv.record_event_on_stream(slot.dma_done_ev, self.stream_dma)?;
                            } else {
                                if slot.dma_in_flight {
                                    self.nv.drv.sync_event(slot.dma_done_ev)?;
                                    slot.dma_in_flight = false;
                                }
                                slot.pinned.as_mut_slice()[..sz].copy_from_slice(&cached.as_slice()[..sz]);
                                if slot.gpu.has_compute {
                                    self.nv.drv.stream_wait_event(self.stream_dma, slot.gpu.compute_done_ev)?;
                                }
                                unsafe { self.nv.drv.upload_async_raw(slot.gpu.d_base, slot.pinned.as_ptr(), sz, self.stream_dma) }?;
                                self.nv.drv.record_event_on_stream(slot.dma_done_ev, self.stream_dma)?;
                                slot.dma_in_flight = true;
                            }
                            *pcie_bytes += sz as u64;
                        }
                    }
                    let dma_ev = ds.dma_ring[s_idx].dma_done_ev;
                    let d_base = ds.dma_ring[s_idx].gpu.d_base;
                    self.nv.drv.stream_wait_event(self.stream_compute, dma_ev)?;
                    self.launch_routed_expert_meta(meta, d_base, w_arr, n)?;
                    self.nv.drv.record_event_on_stream(ds.dma_ring[s_idx].gpu.compute_done_ev, self.stream_compute)?;
                    ds.dma_ring[s_idx].gpu.has_compute = true;
                    ds.promote_vram((b_idx, eid), s_idx, mtp_e, ds_tick);
                }
                // 2. Cold MTP misses: Direct-to-RAM-Cache zero-copy 10-worker 1-wave striped NVMe read!
                for chunk in nvme_mtp.chunks(ring_n) {
                    let parts = if chunk.len() <= 1 {
                        3usize
                    } else {
                        1usize
                    };
                    let (tx, rx) = mpsc::channel::<(usize, Result<(), BackendError>)>();
                    let mut rem_parts = [0usize; 4];
                    let mut direct_slabs: [Option<AlignedHostSlab>; 4] = [None, None, None, None];
                    let mut total_msgs = 0usize;
                    for (ci, &(eid, _)) in chunk.iter().enumerate() {
                        let sz = ds.blocks[b_idx].expert_meta[eid].total_blob_bytes;
                        let opt_slab = ds.acquire_ram_slab(&self.nv, (b_idx, eid), sz, mtp_e, ds_tick);
                        let (dst_ptr, dst_len) = if let Some(slab) = opt_slab {
                            let p = slab.raw_mut_ptr() as usize;
                            let l_bytes = slab.len();
                            direct_slabs[ci] = Some(slab);
                            (p, l_bytes)
                        } else {
                            let slot = &mut ds.dma_ring[ci];
                            if slot.dma_in_flight {
                                self.nv.drv.sync_event(slot.dma_done_ev)?;
                                slot.dma_in_flight = false;
                            }
                            let sl = slot.pinned.as_mut_slice();
                            (sl.as_mut_ptr() as usize, sl.len())
                        };
                        let msgs = self.nvme_pool.submit_expert_direct(
                            &ds.blocks[b_idx].expert_meta[eid],
                            dst_ptr,
                            dst_len,
                            parts,
                            ci,
                            &tx,
                            false,
                        );
                        rem_parts[ci] = msgs;
                        total_msgs += msgs;
                    }
                    let mut first_err: Option<BackendError> = None;
                    for _ in 0..total_msgs {
                        let (ci, res) = rx.recv().map_err(|_| BackendError::Device("mtp nvme closed".into()))?;
                        if let Err(e) = res {
                            if first_err.is_none() {
                                first_err = Some(e);
                            }
                            continue;
                        }
                        rem_parts[ci] = rem_parts[ci].saturating_sub(1);
                        if rem_parts[ci] > 0 || first_err.is_some() {
                            continue;
                        }
                        let (eid, w_arr) = chunk[ci];
                        let sz = ds.blocks[b_idx].expert_meta[eid].total_blob_bytes;
                        if let Some(slab) = direct_slabs[ci].take() {
                            let is_reg = slab.is_registered();
                            let src_ptr = slab.as_ptr() as *const std::ffi::c_void;
                            if is_reg {
                                let slot = &mut ds.dma_ring[ci];
                                if slot.gpu.has_compute {
                                    self.nv.drv.stream_wait_event(self.stream_dma, slot.gpu.compute_done_ev)?;
                                }
                                unsafe { self.nv.drv.upload_async_raw(slot.gpu.d_base, src_ptr, sz, self.stream_dma) }?;
                                self.nv.drv.record_event_on_stream(slot.dma_done_ev, self.stream_dma)?;
                            } else {
                                let slot = &mut ds.dma_ring[ci];
                                if slot.dma_in_flight {
                                    self.nv.drv.sync_event(slot.dma_done_ev)?;
                                    slot.dma_in_flight = false;
                                }
                                slot.pinned.as_mut_slice()[..sz].copy_from_slice(&slab.as_slice()[..sz]);
                                if slot.gpu.has_compute {
                                    self.nv.drv.stream_wait_event(self.stream_dma, slot.gpu.compute_done_ev)?;
                                }
                                unsafe { self.nv.drv.upload_async_raw(slot.gpu.d_base, slot.pinned.as_ptr(), sz, self.stream_dma) }?;
                                self.nv.drv.record_event_on_stream(slot.dma_done_ev, self.stream_dma)?;
                                slot.dma_in_flight = true;
                            }
                            ds.ram_cache.insert((b_idx, eid), slab);
                            ds.ram_last_tick.insert((b_idx, eid), ds_tick);
                            ds.set_ram_bit(b_idx, eid, true);
                            *pcie_bytes += sz as u64;
                        } else {
                            let slot = &mut ds.dma_ring[ci];
                            if slot.gpu.has_compute {
                                self.nv.drv.stream_wait_event(self.stream_dma, slot.gpu.compute_done_ev)?;
                            }
                            unsafe { self.nv.drv.upload_async_raw(slot.gpu.d_base, slot.pinned.as_ptr(), sz, self.stream_dma) }?;
                            self.nv.drv.record_event_on_stream(slot.dma_done_ev, self.stream_dma)?;
                            slot.dma_in_flight = true;
                            *pcie_bytes += sz as u64;
                        }
                        let dma_ev = ds.dma_ring[ci].dma_done_ev;
                        let d_base = ds.dma_ring[ci].gpu.d_base;
                        let meta = &ds.blocks[b_idx].expert_meta[eid];
                        self.nv.drv.stream_wait_event(self.stream_compute, dma_ev)?;
                        self.launch_routed_expert_meta(meta, d_base, w_arr, n)?;
                        self.nv.drv.record_event_on_stream(ds.dma_ring[ci].gpu.compute_done_ev, self.stream_compute)?;
                        ds.dma_ring[ci].gpu.has_compute = true;
                        ds.promote_vram((b_idx, eid), ci, mtp_e, ds_tick);
                    }
                    // Free any slabs not inserted due to error
                    for opt in direct_slabs.iter_mut() {
                        if let Some(mut s) = opt.take() {
                            s.unregister(&self.nv.drv);
                        }
                    }
                    if let Some(e) = first_err {
                        return Err(e);
                    }
                }

                self.nv.launch_dsv41_mhc_post(
                    d_h_in2,
                    self.d_sub_y,
                    self.d_hc_post,
                    self.d_hc_comb,
                    d_h_out2,
                    dim as u32,
                    n as u32,
                    self.stream_compute,
                )?;
                cur_h_is_a = !cur_h_is_a;
            }

            // 3. Final collapse -> overlap pinned `d_xc` DtoH on dedicated `stream_dtoh` WHILE `norm + LM head` runs!
            let d_h_final = if cur_h_is_a { self.d_h_a } else { self.d_h_b };
            let conf_thresh = self.env.ds_conf_thresh;
            let use_conf = conf_thresh > 0.0 && ds.conf_proj.len() >= dim + rank;
            self.nv.launch_dsv41_mhc_collapse_only(
                d_h_final,
                self.d_hc_pre_a,
                ds.d_xc,
                dim as u32,
                n as u32,
                self.stream_compute,
            )?;
            if use_conf {
                self.nv
                    .drv
                    .record_event_on_stream(self.router_done_ev, self.stream_compute)?;
            }
            self.nv.launch_rmsnorm(
                ds.d_xc,
                ds.d_norm,
                self.d_x,
                dim as u32,
                eps,
                n as u32,
                self.stream_compute,
            )?;
            self.launch_exl3(&self.head, self.d_x, self.d_logits, n as u32)?;

            // 4. Rank-256 autoregressive Markov refinement + native `confidence_head` adaptive cutoff!
            let xc_host = if use_conf {
                self.nv
                    .drv
                    .stream_wait_event(self.stream_dtoh, self.router_done_ev)?;
                unsafe { self.nv.drv.download_async_raw(
                    self.h_init_pinned.as_mut_ptr(),
                    ds.d_xc,
                    n * dim * 4,
                    self.stream_dtoh,
                ) }?;
                self.nv.drv.sync_stream(self.stream_dtoh)?;
                let mut v = vec![0.0f32; n * dim];
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        self.h_init_pinned.as_ptr() as *const f32,
                        v.as_mut_ptr(),
                        n * dim,
                    );
                }
                v
            } else {
                Vec::new()
            };
            let mut drafts = Vec::with_capacity(k_out);
            let mut prev = token;
            let mut cum_prob = 1.0f32;
            for i in 0..k_out {
                let moff = (prev as usize) * rank * 2;
                let e_raw = &ds.markov_embed_ram[moff..moff + rank * 2];
                let e_pin = unsafe {
                    std::slice::from_raw_parts_mut(self.h_init_pinned.as_mut_ptr() as *mut f32, rank)
                };
                for r in 0..rank {
                    e_pin[r] = bf16_to_f32(u16::from_le_bytes([e_raw[2 * r], e_raw[2 * r + 1]]));
                }
                if use_conf {
                    let xc_row = &xc_host[i * dim..(i + 1) * dim];
                    let mut clogit = 0.0f32;
                    for d in 0..dim {
                        clogit += xc_row[d] * ds.conf_proj[d];
                    }
                    for r in 0..rank {
                        clogit += e_pin[r] * ds.conf_proj[dim + r];
                    }
                    let cprob = 1.0f32 / (1.0f32 + (-clogit).exp());
                    // v9.2 Optimal Cumulative Survival Stopping: draft `i` only survives if ALL
                    // preceding drafts `0..i` were accepted (`P_cum = prod cprob_j`)!
                    cum_prob *= cprob;
                    if cum_prob < conf_thresh {
                        break;
                    }
                }
                unsafe { self.nv.drv.upload_async_raw(
                    ds.d_markov_e,
                    self.h_init_pinned.as_ptr(),
                    rank * 4,
                    self.stream_compute,
                ) }?;
                self.nv.launch_q8_gemm_batch_stream(
                    ds.d_markov_head,
                    ds.d_markov_head_s,
                    ds.d_markov_e,
                    ds.d_markov_bias,
                    vocab as u32,
                    rank as u32,
                    1,
                    self.stream_compute,
                )?;
                prev = self.gpu_argmax_add(
                    self.d_logits + (i * vocab * 4) as u64,
                    ds.d_markov_bias,
                    vocab,
                )?;
                drafts.push(prev);
            }
            Ok(drafts)
        })();
        self.dspark = Some(ds);
        res
    }

    /// Generate tokens from `prompt_tokens`, streaming each generated token ID to `on_token`.
    /// Automatically uses native **DSpark (`mtp.0/1/2` + `markov_head`)** speculative decoding
    /// when `mode` is `Spec` or `CartridgeSpec` and MTP weights are present!
    /// Evaluate raw F32 next-token logits after exact cold prefill (W1/W4 conformance & EP invariance).
    pub fn eval_next_token_logits(&mut self, prompt_tokens: &[u32]) -> Result<Vec<f32>, BackendError> {
        if prompt_tokens.is_empty() {
            return Err(BackendError::Shape("prompt_tokens cannot be empty".into()));
        }
        self.reset_kv();
        let (mut pb, mut hh, mut cm, mut rh, mut nm) = (0u64, 0u64, 0u64, 0u64, 0u64);
        let mut last_logits = Vec::new();
        for chunk in prompt_tokens.chunks(8) {
            let rows = self.forward_batch(
                chunk, None, &mut pb, &mut hh, &mut cm, &mut rh, &mut nm,
            )?;
            if let Some(last) = rows.into_iter().last() {
                last_logits = last;
            }
        }
        Ok(last_logits)
    }

    /// Evaluate raw F32 logits for prefill + teacher-forced single-token decode steps (W4 Arena C `gpu_count`).
    pub fn eval_decode_path_logits(
        &mut self,
        prompt_tokens: &[u32],
        teacher_tokens: &[u32],
    ) -> Result<Vec<Vec<f32>>, BackendError> {
        let mut out = Vec::with_capacity(1 + teacher_tokens.len());
        out.push(self.eval_next_token_logits(prompt_tokens)?);
        let (mut pb, mut hh, mut cm, mut rh, mut nm) = (0u64, 0u64, 0u64, 0u64, 0u64);
        for &tok in teacher_tokens {
            let rows = self.forward_batch(
                &[tok], None, &mut pb, &mut hh, &mut cm, &mut rh, &mut nm,
            )?;
            if let Some(last) = rows.into_iter().last() {
                out.push(last);
            }
        }
        Ok(out)
    }

    pub fn generate<F>(
        &mut self,
        prompt_tokens: &[u32],
        params: &GenParams,
        mut on_token: F,
    ) -> Result<GenStats, BackendError>
    where
        F: FnMut(u32) -> bool,
    {
        if prompt_tokens.is_empty() {
            return Err(BackendError::Shape("prompt_tokens cannot be empty".into()));
        }
        let mut pcie_bytes = 0u64;
        let mut hot_hits = 0u64;
        let mut cold_misses = 0u64;
        let mut ram_hits = 0u64;
        let mut nvme_misses = 0u64;
        let mut spec_accepted = 0u64;
        let mut spec_drafted = 0u64;

        let cart_pol = if self.nv.profile_mode.is_attested() {
            None
        } else {
            match params.mode {
                DecodeMode::CartridgeK1 | DecodeMode::CartridgeSpec => Some(params.cartridge),
                _ => None,
            }
        };
        let use_dspark = !self.nv.profile_mode.is_attested()
            && self.dspark.is_some()
            && matches!(params.mode, DecodeMode::SpeculativeK8 | DecodeMode::CartridgeSpec)
            && params.temperature <= 0.0
            && params.spec_k >= 2;

        // 0. v10.0 Bit-Exact KV Prefix Cache (Case 1: 0-ms Live GPU Multi-Turn Reuse;
        //    Case 2: <1-ms 12.1 MiB Host-RAM Ring Checkpoint restore for shared system prompts!)
        let req_tag = cart_policy_tag(cart_pol);
        let t_prefill = Instant::now();
        let reused_prefix = self.try_reuse_kv_prefix(prompt_tokens, req_tag, use_dspark)?;
        self.kv_policy_tag = req_tag;
        self.kv_policy_valid = true;

        // Decide optional ring checkpoint position:
        // - Explicit `params.prefix_checkpoint_pos` (e.g. end of `system` prompt in `/v1/chat/completions`):
        //   snap right at `pos & !1` so future brand-new sessions reuse 100% of the system prompt!
        // - Implicit auto-checkpoint: align to a natural 8-token chunk boundary (`(len - 1) & !7`, >= 16)
        //   so it adds ZERO extra forward batches (`0.0 ms` compute overhead) while accelerating retries!
        let ckpt_target: Option<usize> = if self.env.kv_prefix {
            let max_usable = prompt_tokens.len().saturating_sub(1);
            let align_mask = if self.nv.profile_mode.is_attested() { !7 } else { !1 };
            let min_ckpt = if self.nv.profile_mode.is_attested() { 8 } else { 2 };
            let raw = match params.prefix_checkpoint_pos {
                Some(p) => {
                    let e = (p.min(max_usable)) & align_mask;
                    if e >= min_ckpt { Some(e) } else { None }
                }
                None => {
                    let e = max_usable & !7;
                    if e >= 16 { Some(e) } else { None }
                }
            };
            raw.filter(|&pos| {
                pos > reused_prefix
                    && self
                        .ring_ckpt
                        .as_ref()
                        .map_or(true, |c| c.seq_len != pos || c.policy_tag != req_tag || (use_dspark && !c.has_dspark))
            })
        } else {
            None
        };

        // 1. Batched M=8 Crisp Prefill of ONLY the uncached suffix `&prompt_tokens[reused_prefix..]`!
        // v9.2 Crisp Prefill Policy: always lock Rank-#1 (`top1_eps = 0.0`) and keep higher fidelity
        // (`min_k >= 4, mass_keep >= 0.72, eps <= 0.45`) during Prefill so prompt KV cache & DSpark
        // prompt taps `[37,38,39]` are 100% razor-sharp!
        let prefill_pol = cart_pol.map(|mut p| {
            p.top1_eps = 0.0;
            p.locality_eps = p.locality_eps.min(0.45);
            p.min_k = p.min_k.max(4);
            p.mass_keep = p.mass_keep.max(0.72);
            p
        });
        let greedy = params.temperature <= 0.0;
        let mut rng = params.seed.max(1);
        let mut next_tok = 0u32;
        let mut cursor = reused_prefix;
        let total_prompt = prompt_tokens.len();
        while cursor < total_prompt {
            let mut end = (cursor + 8).min(total_prompt);
            if let Some(cp) = ckpt_target {
                if cursor < cp && end > cp {
                    end = cp;
                }
            }
            let chunk = &prompt_tokens[cursor..end];
            let chunk_start = self.seq_len;
            if greedy {
                let batch_ids = self.forward_batch_greedy(
                    chunk,
                    prefill_pol,
                    &mut pcie_bytes,
                    &mut hot_hits,
                    &mut cold_misses,
                    &mut ram_hits,
                    &mut nvme_misses,
                )?;
                if use_dspark {
                    self.dspark_absorb(chunk.len(), chunk_start)?;
                }
                next_tok = *batch_ids.last().unwrap();
            } else {
                let batch = self.forward_batch(
                    chunk,
                    prefill_pol,
                    &mut pcie_bytes,
                    &mut hot_hits,
                    &mut cold_misses,
                    &mut ram_hits,
                    &mut nvme_misses,
                )?;
                if use_dspark {
                    self.dspark_absorb(chunk.len(), chunk_start)?;
                }
                if end == total_prompt {
                    let last_logits = batch.into_iter().last().unwrap();
                    next_tok = sample_dsv41(&last_logits, params.temperature, params.top_p, &mut rng);
                }
            }
            cursor = end;
            if ckpt_target == Some(cursor) {
                self.snapshot_ring_checkpoint(req_tag, use_dspark)?;
            }
        }
        self.kv_prefill_valid_len = total_prompt;
        let prefill_ms = t_prefill.elapsed().as_secs_f64() * 1000.0;
        let mut generated = 0usize;

        let t_decode = Instant::now();
        self.prof_engram_us = 0;
        self.prof_attn_q_us = 0;
        self.prof_router_sync_us = 0;
        self.prof_route_cpu_us = 0;
        self.prof_vram_ram_q_us = 0;
        self.prof_nvme_wait_us = 0;
        self.prof_pf_wait_us = 0;
        self.prof_urgent_wait_us = 0;
        self.prof_admit_us = 0;
        self.prof_head_sync_us = 0;
        self.prof_dspark_us = 0;
        self.prof_nvme_1_cnt = 0;
        self.prof_nvme_2_cnt = 0;
        self.prof_nvme_3p_cnt = 0;
        self.prof_pf_sent = 0;
        self.prof_pf_hits = 0;
        self.prof_pred_dma_sent = 0;
        self.prof_pred_dma_hits = 0;
        self.prof_ep_rdma_us = 0;
        self.prof_tp_attn_us = 0;
        if use_dspark {
            // Emit first token from prefill (sits pending at `q0 = self.seq_len`)
            if !params.stop_token_ids.contains(&next_tok) && generated < params.max_new_tokens {
                generated += 1;
                if on_token(next_tok) && generated < params.max_new_tokens {
                    let mut pending = next_tok;
                    while generated < params.max_new_tokens && self.seq_len + 2 < self.max_seq_len {
                        let q0 = self.seq_len;
                        let rem = params.max_new_tokens - generated;
                        let max_fit = (self.max_seq_len - 1).saturating_sub(q0 + 1);
                        let k = params
                            .spec_k
                            .min(self.cfg.dspark_block_size)
                            .min(rem)
                            .min(max_fit)
                            .min(7);
                        if k == 0 {
                            break;
                        }
                        let t_ds = if self.prof_on { Some(Instant::now()) } else { None };
                        let drafts = self.dspark_draft(
                            pending,
                            q0,
                            k,
                            cart_pol.is_some(),
                            params.draft_top_k,
                            &mut pcie_bytes,
                        )?;
                        if let Some(t) = t_ds {
                            self.prof_dspark_us += t.elapsed().as_micros() as u64;
                        }
                        spec_drafted += drafts.len() as u64;

                        let mut verify_ids = Vec::with_capacity(1 + drafts.len());
                        verify_ids.push(pending);
                        verify_ids.extend_from_slice(&drafts);

                        let tok_ids = self.forward_batch_greedy(
                            &verify_ids,
                            cart_pol,
                            &mut pcie_bytes,
                            &mut hot_hits,
                            &mut cold_misses,
                            &mut ram_hits,
                            &mut nvme_misses,
                        )?;

                        // Exact greedy verification of drafts[0..k] + bonus token on full match!
                        let mut matched = 0usize;
                        let mut new_pending: Option<u32> = None;
                        let mut stopped = false;
                        for (i, &d_tok) in drafts.iter().enumerate() {
                            let t_tok = tok_ids[i];
                            if params.stop_token_ids.contains(&t_tok) {
                                stopped = true;
                                break;
                            }
                            generated += 1;
                            if !on_token(t_tok) || generated >= params.max_new_tokens {
                                if t_tok == d_tok {
                                    matched += 1;
                                }
                                stopped = true;
                                break;
                            }
                            if t_tok == d_tok {
                                matched += 1;
                            } else {
                                new_pending = Some(t_tok);
                                break;
                            }
                        }
                        spec_accepted += matched as u64;

                        if !stopped && new_pending.is_none() {
                            let bonus = tok_ids[drafts.len()];
                            if params.stop_token_ids.contains(&bonus) {
                                stopped = true;
                            } else {
                                generated += 1;
                                if !on_token(bonus) || generated >= params.max_new_tokens {
                                    stopped = true;
                                } else {
                                    new_pending = Some(bonus);
                                }
                            }
                        }

                        // Exact zero-sync on-GPU KV & ratio==2 CSA2 rollback to `kept_kv = 1 + matched` positions!
                        let kept_kv = 1 + matched;
                        let new_len = q0 + kept_kv;
                        self.seq_len = new_len;
                        self.host_tokens.truncate(new_len);
                        if kept_kv < verify_ids.len() {
                            let hd = self.cfg.head_dim;
                            let has_pend = q0 % 2;
                            let pend_src_row = has_pend + kept_kv - 1;
                            for ly in &mut self.layers {
                                if ly.ratio > 0 {
                                    ly.comp_idx_k_synced_rows =
                                        ly.comp_idx_k_synced_rows.min(new_len / ly.ratio);
                                }
                                if ly.ratio == 2 && (new_len % 2 == 1) {
                                    if let (Some(d_rk), Some(d_rg), Some(d_pk), Some(d_pg)) = (
                                        ly.d_comp_raw_kv,
                                        ly.d_comp_raw_g,
                                        ly.d_comp_pend_kv,
                                        ly.d_comp_pend_g,
                                    ) {
                                        let off = (pend_src_row * hd * 4) as u64;
                                        self.nv.drv.copy_dtod_async(d_pk, d_rk + off, hd * 4, self.stream_compute)?;
                                        self.nv.drv.copy_dtod_async(d_pg, d_rg + off, hd * 4, self.stream_compute)?;
                                    }
                                }
                            }
                        }

                        self.dspark_absorb(kept_kv, q0)?;
                        if stopped {
                            break;
                        }
                        pending = new_pending.unwrap();
                    }
                }
            }
        } else {
            while generated < params.max_new_tokens && self.seq_len + 1 < self.max_seq_len {
                if params.stop_token_ids.contains(&next_tok) {
                    break;
                }
                generated += 1;
                if !on_token(next_tok) || generated >= params.max_new_tokens {
                    break;
                }
                if greedy {
                    next_tok = self.forward_batch_greedy(
                        &[next_tok],
                        cart_pol,
                        &mut pcie_bytes,
                        &mut hot_hits,
                        &mut cold_misses,
                        &mut ram_hits,
                        &mut nvme_misses,
                    )?[0];
                } else {
                    let logits = self
                        .forward_batch(
                            &[next_tok],
                            cart_pol,
                            &mut pcie_bytes,
                            &mut hot_hits,
                            &mut cold_misses,
                            &mut ram_hits,
                            &mut nvme_misses,
                        )?
                        .pop()
                        .unwrap();
                    next_tok = sample_dsv41(&logits, params.temperature, params.top_p, &mut rng);
                }
            }
        }

        let decode_ms = t_decode.elapsed().as_secs_f64() * 1000.0;
        if self.prof_on {
            #[cfg(feature = "enterprise")]
            let ep_str = if !self.ep_peers.is_empty() {
                if self.tp_attn {
                    format!(
                        " | tp_attn={:.1}ms | ep_rdma={:.1}ms",
                        self.prof_tp_attn_us as f64 / 1000.0,
                        self.prof_ep_rdma_us as f64 / 1000.0
                    )
                } else {
                    format!(" | ep_rdma={:.1}ms", self.prof_ep_rdma_us as f64 / 1000.0)
                }
            } else {
                String::new()
            };
            #[cfg(not(feature = "enterprise"))]
            let ep_str = String::new();
            eprintln!(
                "[PROF decode={:.1}ms] engram={:.1}ms | attn_q={:.1}ms | router_sync={:.1}ms | route_cpu={:.1}ms | vram+ram_q={:.1}ms{ep_str} | nvme_wait={:.1}ms (pf={:.1}ms, urg={:.1}ms) | admit={:.1}ms | head_sync={:.1}ms | dspark={:.1}ms | nvme_layers(1/2/3+)={}/{}/{} | PredA_PF={}/{} ({:.1}%) | PredDMA={}/{} ({:.1}%)",
                decode_ms,
                self.prof_engram_us as f64 / 1000.0,
                self.prof_attn_q_us as f64 / 1000.0,
                self.prof_router_sync_us as f64 / 1000.0,
                self.prof_route_cpu_us as f64 / 1000.0,
                self.prof_vram_ram_q_us as f64 / 1000.0,
                self.prof_nvme_wait_us as f64 / 1000.0,
                self.prof_pf_wait_us as f64 / 1000.0,
                self.prof_urgent_wait_us as f64 / 1000.0,
                self.prof_admit_us as f64 / 1000.0,
                self.prof_head_sync_us as f64 / 1000.0,
                self.prof_dspark_us as f64 / 1000.0,
                self.prof_nvme_1_cnt,
                self.prof_nvme_2_cnt,
                self.prof_nvme_3p_cnt,
                self.prof_pf_hits,
                self.prof_pf_sent,
                if self.prof_pf_sent > 0 { 100.0 * self.prof_pf_hits as f64 / self.prof_pf_sent as f64 } else { 0.0 },
                self.prof_pred_dma_hits,
                self.prof_pred_dma_sent,
                if self.prof_pred_dma_sent > 0 { 100.0 * self.prof_pred_dma_hits as f64 / self.prof_pred_dma_sent as f64 } else { 0.0 },
            );
        }
        Ok(GenStats {
            prompt_tokens: prompt_tokens.len(),
            prefix_cached_tokens: reused_prefix,
            generated_tokens: generated,
            prefill_ms,
            decode_ms,
            prefill_tok_s: prompt_tokens.len() as f64 / (prefill_ms.max(1e-3) / 1000.0),
            decode_tok_s: generated as f64 / (decode_ms.max(1e-3) / 1000.0),
            pcie_mib_total: pcie_bytes as f64 / (1024.0 * 1024.0),
            vram_hot_hits: hot_hits,
            vram_cold_misses: cold_misses,
            ram_hits,
            nvme_misses,
            spec_accepted,
            spec_drafted,
            ..GenStats::default()
        })
    }
}

#[cfg(feature = "enterprise")]
struct WorkerTpLayer {
    ratio: usize,
    wq_b: Exl3LinearGpu,
    d_sink: CuDevicePtr,
    wo_a: GroupedExl3Gpu,
    wo_b: Exl3LinearGpu,
    shared_w1: Exl3LinearGpu,
    shared_w3: Exl3LinearGpu,
    shared_w2: Exl3LinearGpu,
    d_ring_kv: CuDevicePtr,
    d_comp_kv: Option<CuDevicePtr>,
}

/// **Kvark Cocoon Enterprise — Zero-NVLink Multi-GPU Expert-Parallel Worker (`EP=2/4/8` + optional `TP=2` Attention & Shared over SHM PCIe / 200GbE RoCE v2 RDMA).**
#[cfg(feature = "enterprise")]
pub struct DeepSeekV41EpWorker;

#[cfg(feature = "enterprise")]
impl DeepSeekV41EpWorker {
    pub fn run(
        nv: CocoonNvBackend,
        backbone_dir: &Path,
        bind_addr: &str,
        ep_split: usize,
        ep_rank: usize,
        ep_world: usize,
        max_seq_len: usize,
    ) -> Result<(), BackendError> {
        let t0 = Instant::now();
        let cfg = DeepSeekV41Config::from_file(&backbone_dir.join("config.json"))
            .map_err(|e| BackendError::Shape(format!("config.json: {e}")))?;
        let l_count = cfg.num_hidden_layers;
        let e_count = cfg.n_routed_experts;
        let dim = cfg.hidden_size;
        let inter = cfg.moe_intermediate_size;
        let hd = cfg.head_dim;
        let rd = cfg.qk_rope_head_dim;
        let nh = cfg.num_attention_heads;
        let nh_half = nh / 2;
        let ring_size = cfg.sliding_window + 16;
        let tp_attn = !nv.profile_mode.is_attested()
            && ep_rank == 1
            && std::env::var("COCOON_EP_TP").ok().as_deref() == Some("1");
        if ep_split == 0 || ep_split >= e_count || ep_world < 2 || ep_rank == 0 || ep_rank >= ep_world {
            return Err(BackendError::Shape(format!(
                "invalid EP config split={ep_split} rank={ep_rank} world={ep_world} (experts={e_count})"
            )));
        }
        let n_workers = ep_world - 1;
        let wi = ep_rank - 1;
        let rem_e = e_count - ep_split;
        let eid_start = ep_split + (wi * rem_e) / n_workers;
        let eid_end = ep_split + ((wi + 1) * rem_e) / n_workers;
        let local_e = eid_end - eid_start;
        let total_local = l_count * local_e;

        let store = Arc::new(
            DirectShardStore::open_dir(backbone_dir)
                .map_err(|e| BackendError::Device(format!("open backbone shards: {e}")))?,
        );
        let io_threads = std::env::var("COCOON_IO_THREADS")
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
            .unwrap_or(if cfg!(target_os = "linux") { 16 } else { 8 })
            .clamp(2, 32);
        let mut nvme_pool = NvmePool::new(Arc::clone(&store), io_threads);

        // 1. Index metadata for experts `eid_start..eid_end` across all 40 layers
        let mut local_meta: Vec<RoutedExpertMeta> = Vec::with_capacity(total_local);
        let mut max_exp_blob = 0usize;
        for l in 0..l_count {
            let pfx = format!("layers.{l}");
            for e in eid_start..eid_end {
                let ep = format!("{pfx}.ffn.experts.{e}");
                let pnames = ["w1", "w3", "w2"];
                let mut tr_arr = Vec::with_capacity(3);
                let mut su_arr = Vec::with_capacity(3);
                let mut sv_arr = Vec::with_capacity(3);
                let mut blob_off = [[0usize; 3]; 3];
                let mut in_dims = [0u32; 3];
                let mut out_dims = [0u32; 3];
                let mut packed_u16s = [0u32; 3];
                let mut cur = 0usize;
                for (pi, pn) in pnames.iter().enumerate() {
                    let tm = store
                        .meta(&format!("{ep}.{pn}.trellis"))
                        .map_err(|err| BackendError::Shape(format!("{ep}.{pn}.trellis: {err}")))?
                        .clone();
                    let um = store
                        .meta(&format!("{ep}.{pn}.suh"))
                        .map_err(|err| BackendError::Shape(format!("{ep}.{pn}.suh: {err}")))?
                        .clone();
                    let vm = store
                        .meta(&format!("{ep}.{pn}.svh"))
                        .map_err(|err| BackendError::Shape(format!("{ep}.{pn}.svh: {err}")))?
                        .clone();
                    in_dims[pi] = (tm.shape[0] * 16) as u32;
                    out_dims[pi] = (tm.shape[1] * 16) as u32;
                    packed_u16s[pi] = tm.shape[2] as u32;
                    blob_off[pi][0] = cur;
                    cur = align64(cur + tm.byte_len);
                    blob_off[pi][1] = cur;
                    cur = align64(cur + um.byte_len);
                    blob_off[pi][2] = cur;
                    cur = align64(cur + vm.byte_len);
                    tr_arr.push(tm);
                    su_arr.push(um);
                    sv_arr.push(vm);
                }
                max_exp_blob = max_exp_blob.max(cur);
                local_meta.push(RoutedExpertMeta::build(
                    tr_arr.try_into().unwrap(),
                    su_arr.try_into().unwrap(),
                    sv_arr.try_into().unwrap(),
                    blob_off,
                    in_dims,
                    out_dims,
                    packed_u16s,
                    cur,
                ));
            }
        }

        // 2. Allocate single contiguous VRAM expert slab (`~102.9 GiB` at `ep_split=176`) + pre-load in parallel!
        let vram_slot_stride = (max_exp_blob.max(64) + 255) & !255;
        let slab_bytes = total_local * vram_slot_stride;
        println!(
            "[cocoon-ep-worker R{}/{}] Allocating {:.2} GiB VRAM slab for {} experts ({}/L, eids {}..{})...",
            ep_rank,
            ep_world,
            slab_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
            total_local,
            local_e,
            eid_start,
            eid_end
        );
        let d_vram_slab = nv.drv.alloc(slab_bytes)?;
        let stream_compute = nv.drv.create_stream()?;
        let stream_dma = nv.drv.create_stream()?;

        {
            let stage_n = 12usize;
            let mut stage_bufs: Vec<PinnedHostBuf> = Vec::with_capacity(stage_n);
            let mut stage_evs: Vec<CuEvent> = Vec::with_capacity(stage_n);
            let mut stage_busy = vec![false; stage_n];
            for _ in 0..stage_n {
                stage_bufs.push(nv.alloc_pinned(max_exp_blob)?);
                stage_evs.push(nv.drv.create_fast_event()?);
            }
            let mut idx_base = 0usize;
            while idx_base < total_local {
                let cnt = (total_local - idx_base).min(stage_n);
                let (tx, rx) = mpsc::channel::<(usize, Result<(), BackendError>)>();
                let mut rem = vec![0usize; cnt];
                let mut tot = 0usize;
                for ci in 0..cnt {
                    if stage_busy[ci] {
                        nv.drv.sync_event(stage_evs[ci])?;
                        stage_busy[ci] = false;
                    }
                    let dst_ptr = stage_bufs[ci].as_mut_ptr() as usize;
                    let dst_len = stage_bufs[ci].len();
                    let msgs = nvme_pool.submit_expert_direct(
                        &local_meta[idx_base + ci],
                        dst_ptr,
                        dst_len,
                        1,
                        ci,
                        &tx,
                        false,
                    );
                    rem[ci] = msgs;
                    tot += msgs;
                }
                for _ in 0..tot {
                    let (ci, r) = rx
                        .recv()
                        .map_err(|_| BackendError::Device("ep worker preload nvme closed".into()))?;
                    r?;
                    rem[ci] -= 1;
                    if rem[ci] == 0 {
                        let gi = idx_base + ci;
                        let sz = local_meta[gi].total_blob_bytes;
                        let dst_gpu = d_vram_slab + (gi * vram_slot_stride) as u64;
                        unsafe { nv.drv.upload_async_raw(
                            dst_gpu,
                            stage_bufs[ci].as_ptr(),
                            sz,
                            stream_dma,
                        ) }?;
                        nv.drv.record_event_on_stream(stage_evs[ci], stream_dma)?;
                        stage_busy[ci] = true;
                    }
                }
                idx_base += cnt;
            }
            nv.drv.sync_stream(stream_dma)?;
            for ev in stage_evs {
                nv.drv.destroy_event(ev);
            }
        }

        // 3. Allocate compute scratch + optional TP=2 Attention/Shared upper-half weights (`~2.0 GiB`)
        let kmax = 8usize;
        let grp_max_rows = 64usize;
        let grp_scratch_bytes = grp_max_rows * (3 * dim + 3 * inter) * 4;
        let mut tp_arena = VramBumpArena::new(64 * 1024 * 1024);
        let mut tp_layers: Vec<WorkerTpLayer> = Vec::new();
        let (d_rope_plain_cos, d_rope_plain_sin, d_rope_comp_cos, d_rope_comp_sin, d_iota_idx) =
            if tp_attn {
                let (pc, ps) = build_rope_tables(
                    rd, max_seq_len + 16, 0, cfg.rope_theta,
                    cfg.rope_factor, cfg.rope_beta_fast, cfg.rope_beta_slow,
                );
                let (cc, cs) = build_rope_tables(
                    rd, max_seq_len + 16, cfg.orig_max_pos, cfg.compress_rope_theta,
                    cfg.rope_factor, cfg.rope_beta_fast, cfg.rope_beta_slow,
                );
                let rpc = tp_arena.upload(&nv.drv, &pc)?;
                let rps = tp_arena.upload(&nv.drv, &ps)?;
                let rcc = tp_arena.upload(&nv.drv, &cc)?;
                let rcs = tp_arena.upload(&nv.drv, &cs)?;
                let iota: Vec<i32> = (0..cfg.index_topk as i32).collect();
                let di = tp_arena.upload(&nv.drv, &iota)?;
                for l in 0..l_count {
                    let pfx = format!("layers.{l}");
                    let ratio = *cfg.compress_ratios.get(l).unwrap_or(&0);
                    let wq_b = Exl3LinearGpu::load_slice_n(&nv, &mut tp_arena, &store, &format!("{pfx}.attn.wq_b"), 1)?;
                    let (_, sv) = store
                        .read_as_f32(&format!("{pfx}.attn.attn_sink"))
                        .map_err(|e| BackendError::Shape(format!("{pfx}.attn.attn_sink: {e}")))?;
                    let d_sink = tp_arena.upload(&nv.drv, &sv[sv.len() / 2..])?;
                    let wo_a = GroupedExl3Gpu::load_range(
                        &nv, &mut tp_arena, &store, &format!("{pfx}.attn.wo_a.slice"),
                        cfg.o_groups / 2, cfg.o_groups,
                    )?;
                    let wo_b = Exl3LinearGpu::load_slice_k(&nv, &mut tp_arena, &store, &format!("{pfx}.attn.wo_b"), 1)?;
                    let shared_w1 = Exl3LinearGpu::load_slice_n(&nv, &mut tp_arena, &store, &format!("{pfx}.ffn.shared_experts.w1"), 1)?;
                    let shared_w3 = Exl3LinearGpu::load_slice_n(&nv, &mut tp_arena, &store, &format!("{pfx}.ffn.shared_experts.w3"), 1)?;
                    let shared_w2 = Exl3LinearGpu::load_slice_k(&nv, &mut tp_arena, &store, &format!("{pfx}.ffn.shared_experts.w2"), 1)?;
                    let d_ring_kv = tp_arena.alloc(&nv.drv, ring_size * hd * 4)?;
                    let is_kv_src = cfg.kv_source_layer_ids.contains(&l);
                    let max_comp_rows = if ratio > 0 { max_seq_len / ratio + 2 } else { 0 };
                    let d_comp_kv = if is_kv_src {
                        Some(tp_arena.alloc(&nv.drv, max_comp_rows * hd * 4)?)
                    } else {
                        None
                    };
                    tp_layers.push(WorkerTpLayer {
                        ratio,
                        wq_b,
                        d_sink,
                        wo_a,
                        wo_b,
                        shared_w1,
                        shared_w3,
                        shared_w2,
                        d_ring_kv,
                        d_comp_kv,
                    });
                }
                (rpc, rps, rcc, rcs, di)
            } else {
                (0, 0, 0, 0, 0)
            };

        let d_x = nv.drv.alloc(kmax * dim * 4)?;
        let d_sub_y = nv.drv.alloc(kmax * dim * 4)?;
        let d_moe_slots = nv.drv.alloc(kmax * 8 * dim * 4)?;
        let d_x_rot = nv.drv.alloc(kmax * 3 * dim * 4)?;
        let d_gate = nv.drv.alloc(kmax * inter * 4)?;
        let d_up = nv.drv.alloc(kmax * inter * 4)?;
        let d_y_rot = nv.drv.alloc(grp_scratch_bytes.max(kmax * nh_half * hd * 4))?;
        let d_qa = nv.drv.alloc(kmax * cfg.q_lora_rank * 4)?;
        let d_kv = nv.drv.alloc(kmax * hd * 4)?;
        let d_q = nv.drv.alloc(kmax * nh_half * hd * 4)?;
        let d_attn_o = nv.drv.alloc(kmax * nh_half * hd * 4)?;
        let slice_in = (nh / cfg.o_groups) * hd;
        let d_wo_slice_in = nv.drv.alloc((cfg.o_groups / 2) * kmax * slice_in * 4)?;
        let d_wo_slice_out = nv.drv.alloc((cfg.o_groups / 2) * kmax * cfg.o_lora_rank * 4)?;
        let d_wo_u = nv.drv.alloc(kmax * (cfg.o_groups / 2) * cfg.o_lora_rank * 4)?;
        let d_c_idx = nv.drv.alloc(kmax * cfg.index_topk * 4)?;
        let d_grp_desc = nv.drv.alloc(grp_max_rows * std::mem::size_of::<GroupedExpertDesc>())?;
        let d_grp_ranks = nv.drv.alloc(grp_max_rows * 4)?;
        let mut grp_desc_pinned = nv.alloc_pinned(grp_max_rows * std::mem::size_of::<GroupedExpertDesc>())?;
        let mut grp_ranks_pinned = nv.alloc_pinned(grp_max_rows * 4)?;
        let mut x_pinned = nv.alloc_pinned(kmax * dim * 4)?;
        let mut y_pinned = nv.alloc_pinned(kmax * 8 * dim * 4)?;
        let mut qa_pinned = nv.alloc_pinned(kmax * cfg.q_lora_rank * 4)?;
        let mut kv_pinned = nv.alloc_pinned(kmax * hd * 4)?;
        let mut comp_pinned = nv.alloc_pinned(kmax * hd * 4)?;
        let mut cidx_pinned = nv.alloc_pinned(kmax * cfg.index_topk * 4)?;

        let listener = std::net::TcpListener::bind(bind_addr)
            .map_err(|e| BackendError::Device(format!("EP worker bind {bind_addr}: {e}")))?;
        println!(
            "[cocoon-ep-worker] READY! Loaded {} experts ({:.2} GiB VRAM){} in {:.2}s | EP_SPLIT={}/{} | Listening on {}",
            total_local,
            (slab_bytes + tp_arena.reserved_bytes()) as f64 / (1024.0 * 1024.0 * 1024.0),
            if tp_attn { " + TP=2 Attn/Shared (32h)" } else { "" },
            t0.elapsed().as_secs_f64(),
            ep_split,
            local_e,
            bind_addr
        );

        let dim_blk = (grp_max_rows * dim * 4) as u64;
        let inter_blk = (grp_max_rows * inter * 4) as u64;
        let d_g_xr1 = d_y_rot;
        let d_g_xr2 = d_g_xr1 + dim_blk;
        let d_g_yr = d_g_xr2 + dim_blk;
        let d_g_gt = d_g_yr + dim_blk;
        let d_g_up = d_g_gt + inter_blk;
        let d_g_w2i = d_g_up + inter_blk;
        let mut jobs_buf: Vec<crate::ep_rdma::EpExpertJob> = Vec::with_capacity(64);
        let mut descs: Vec<GroupedExpertDesc> = Vec::with_capacity(64);
        let mut ranks_u32_buf: Vec<u32> = Vec::with_capacity(64);
        let mut active_slots: Vec<u16> = Vec::with_capacity(64);
        let mut resp_pack: Vec<u8> = Vec::with_capacity(kmax * 8 * dim * 4 + 256);
        let mut fallbacks: Vec<(usize, [f32; 8])> = Vec::with_capacity(8);

        // 4. Persistent Master accept loop (keeps all ~100 GiB experts hot across multiple Master runs!)
        loop {
            let mut ep = match crate::ep_rdma::EpTransport::accept_on(&listener) {
                Ok(t) => t,
                Err(e) => {
                    eprintln!("[cocoon-ep-worker] Accept error: {e}");
                    continue;
                }
            };
            println!("[cocoon-ep-worker] Connected Master | Transport: {}", ep.mode_label);
            let mut layers_served = 0u64;
            let mut attn_served = 0u64;
            let mut gpu_total_us = 0u64;
            let mut attn_total_us = 0u64;

            loop {
                let cmd = match ep.recv_any_cmd() {
                    Ok(c) => c,
                    Err(e) => {
                        eprintln!("[cocoon-ep-worker] Session ended ({e}) after {layers_served} MoE / {attn_served} Attn layers.");
                        break;
                    }
                };
                if cmd == crate::ep_rdma::EP_CMD_SHUTDOWN {
                    let avg = if layers_served > 0 { gpu_total_us as f64 / layers_served as f64 } else { 0.0 };
                    let a_avg = if attn_served > 0 { attn_total_us as f64 / attn_served as f64 } else { 0.0 };
                    println!(
                        "[cocoon-ep-worker] Clean SHUTDOWN after {layers_served} MoE (avg {avg:.1} us) + {attn_served} Attn (avg {a_avg:.1} us). Ready!"
                    );
                    break;
                }
                if cmd == crate::ep_rdma::EP_CMD_ATTN {
                    if !tp_attn {
                        eprintln!("[cocoon-ep-worker] Received EP_CMD_ATTN but worker started without COCOON_EP_TP=1!");
                        break;
                    }
                    let t_a = Instant::now();
                    let hdr_sz = std::mem::size_of::<crate::ep_rdma::EpAttnHeader>();
                    let hdr = unsafe {
                        std::ptr::read_unaligned(ep.rx_buf().as_ptr() as *const crate::ep_rdma::EpAttnHeader)
                    };
                    let l = hdr.layer as usize;
                    let n = hdr.n_tokens as usize;
                    let base_pos = hdr.base_pos as usize;
                    let qa_bytes = hdr.qa_bytes as usize;
                    let kv_bytes = hdr.kv_bytes as usize;
                    let comp_rows = hdr.comp_write_rows as usize;
                    let comp_bytes = comp_rows * hd * 4;
                    let cidx_bytes = hdr.c_idx_bytes as usize;
                    {
                        let rx = ep.rx_buf();
                        let mut off = hdr_sz;
                        unsafe {
                            std::ptr::copy_nonoverlapping(rx.as_ptr().add(off), qa_pinned.as_mut_ptr() as *mut u8, qa_bytes);
                            off += qa_bytes;
                            std::ptr::copy_nonoverlapping(rx.as_ptr().add(off), kv_pinned.as_mut_ptr() as *mut u8, kv_bytes);
                            off += kv_bytes;
                            if comp_bytes > 0 {
                                std::ptr::copy_nonoverlapping(rx.as_ptr().add(off), comp_pinned.as_mut_ptr() as *mut u8, comp_bytes);
                                off += comp_bytes;
                            }
                            if cidx_bytes > 0 {
                                std::ptr::copy_nonoverlapping(rx.as_ptr().add(off), cidx_pinned.as_mut_ptr() as *mut u8, cidx_bytes);
                            }
                        }
                    }
                    let tp_l = &tp_layers[l];
                    let ratio = tp_l.ratio;
                    let (d_cos, d_sin) = if ratio > 0 {
                        (d_rope_comp_cos, d_rope_comp_sin)
                    } else {
                        (d_rope_plain_cos, d_rope_plain_sin)
                    };
                    unsafe { nv.drv.upload_async_raw(d_qa, qa_pinned.as_ptr(), qa_bytes, stream_compute) }?;
                    unsafe { nv.drv.upload_async_raw(d_kv, kv_pinned.as_ptr(), kv_bytes, stream_compute) }?;
                    for mi in 0..n {
                        let slot = (base_pos + mi) % ring_size;
                        nv.drv.copy_dtod_async(
                            tp_l.d_ring_kv + (slot * hd * 4) as u64,
                            d_kv + (mi * hd * 4) as u64,
                            hd * 4,
                            stream_compute,
                        )?;
                    }
                    if comp_bytes > 0 {
                        if let Some(d_ckv) = tp_l.d_comp_kv {
                            unsafe { nv.drv.upload_async_raw(
                                d_ckv + (hdr.comp_write_start as usize * hd * 4) as u64,
                                comp_pinned.as_ptr(),
                                comp_bytes,
                                stream_compute,
                            ) }?;
                        }
                    }
                    if cidx_bytes > 0 {
                        unsafe { nv.drv.upload_async_raw(d_c_idx, cidx_pinned.as_ptr(), cidx_bytes, stream_compute) }?;
                    }
                    // Upper 32 heads: `wq_b_hi` (#38 fused!) -> `rope` -> `mqa(32h)` -> `wo_a_hi(4 groups)` -> `wo_b_hi(4096->5120)`!
                    nv.launch_exl3_had128(
                        d_qa, d_x_rot, tp_l.wq_b.d_suh, tp_l.wq_b.in_dim, n as u32, 0, stream_compute,
                    )?;
                    nv.launch_exl3_mul1_w2_had128_scatter_tc(
                        tp_l.wq_b.d_trellis,
                        d_x_rot,
                        tp_l.wq_b.d_svh,
                        d_q,
                        tp_l.wq_b.in_dim,
                        tp_l.wq_b.out_dim,
                        tp_l.wq_b.packed_u16,
                        n as u32,
                        0,
                        0,
                        [1.0; 8],
                        stream_compute,
                    )?;
                    nv.launch_dsv41_rope_tail(
                        d_q, d_cos, d_sin, base_pos as u32, n as u32,
                        nh_half as u32, hd as u32, rd as u32, false, stream_compute,
                    )?;
                    let comp_ptr = if ratio > 0 && hdr.kv_src_layer != u32::MAX {
                        tp_layers[hdr.kv_src_layer as usize]
                            .d_comp_kv
                            .unwrap_or(tp_l.d_ring_kv)
                    } else {
                        tp_l.d_ring_kv
                    };
                    let mut n_comp_arr = [0usize; 8];
                    for i in 0..8 {
                        n_comp_arr[i] = hdr.n_comp_arr[i] as usize;
                    }
                    let (c_idx_base, idx_stride_elems) = if cidx_bytes == 0 {
                        (d_iota_idx, 0u32)
                    } else {
                        (d_c_idx, cfg.index_topk as u32)
                    };
                    let (inv_c, inv_s) = if hd == 512 && rd == 64 { (d_cos, d_sin) } else { (0, 0) };
                    nv.launch_dsv41_mqa_attn_batch_fused(
                        d_q, tp_l.d_ring_kv, comp_ptr, c_idx_base, tp_l.d_sink, d_attn_o,
                        base_pos as u32, cfg.sliding_window as u32, ring_size as u32,
                        idx_stride_elems, &n_comp_arr, n as u32, nh_half as u32, hd as u32,
                        1, inv_c, inv_s, 0, 0, stream_compute,
                    )?;
                    nv.launch_exl3_had128_grouped_strided(
                        d_attn_o, d_wo_slice_in, tp_l.wo_a.d_suh_all,
                        tp_l.wo_a.o_groups as u32, tp_l.wo_a.in_dim, n as u32, 0, stream_compute,
                    )?;
                    nv.launch_exl3_mul1_grouped_gemm_tc_int(
                        tp_l.wo_a.d_trellis_all, tp_l.wo_a.d_slice_meta,
                        d_wo_slice_in, d_wo_slice_out,
                        tp_l.wo_a.o_groups as u32, tp_l.wo_a.in_dim, tp_l.wo_a.out_dim,
                        n as u32, stream_compute,
                    )?;
                    nv.launch_exl3_had128_grouped_strided(
                        d_wo_slice_out, d_wo_u, tp_l.wo_a.d_svh_all,
                        tp_l.wo_a.o_groups as u32, tp_l.wo_a.out_dim, n as u32, 1, stream_compute,
                    )?;
                    nv.launch_exl3_had128(
                        d_wo_u, d_x_rot, tp_l.wo_b.d_suh, tp_l.wo_b.in_dim, n as u32, 0, stream_compute,
                    )?;
                    nv.launch_exl3_mul1_gemm_4nb_splitk_stream(
                        tp_l.wo_b.d_trellis, d_x_rot, d_y_rot,
                        tp_l.wo_b.in_dim, tp_l.wo_b.out_dim, tp_l.wo_b.packed_u16,
                        n as u32, 4, stream_compute,
                    )?;
                    let y_bytes = n * dim * 4;
                    unsafe { nv.drv.download_async_raw(y_pinned.as_mut_ptr(), d_y_rot, y_bytes, stream_compute) }?;
                    nv.drv.sync_stream(stream_compute)?;
                    attn_total_us += t_a.elapsed().as_micros() as u64;
                    attn_served += 1;
                    let y_slice = unsafe {
                        std::slice::from_raw_parts(y_pinned.as_ptr() as *const u8, y_bytes)
                    };
                    if let Err(e) = ep.send_layer_resp(hdr.seq_id, n, y_slice) {
                        eprintln!("[cocoon-ep-worker] Send attn resp failed: {e}");
                        break;
                    }
                    continue;
                }

                // EP_CMD_LAYER (MoE + optional TP=2 shared_hi)
                let hdr_sz = std::mem::size_of::<crate::ep_rdma::EpReqHeader>();
                let hdr = unsafe {
                    std::ptr::read_unaligned(ep.rx_buf().as_ptr() as *const crate::ep_rdma::EpReqHeader)
                };
                let jobs_off = hdr_sz;
                let x_off = hdr_sz + (hdr.n_experts as usize) * std::mem::size_of::<crate::ep_rdma::EpExpertJob>();
                let t_gpu = Instant::now();
                let l = hdr.layer as usize;
                let n = hdr.n_tokens as usize;
                let n_exp = hdr.n_experts as usize;
                let x_bytes = hdr.x_bytes as usize;
                if l >= l_count || n == 0 || n > kmax || x_bytes != n * dim * 4 {
                    eprintln!("[cocoon-ep-worker] Bad header: l={l} n={n} x_bytes={x_bytes}");
                    break;
                }

                // Unpack jobs + copy `x` into pinned host buffer
                jobs_buf.clear();
                {
                    let rx = ep.rx_buf();
                    let j_sz = std::mem::size_of::<crate::ep_rdma::EpExpertJob>();
                    for j in 0..n_exp {
                        let ptr = unsafe {
                            rx.as_ptr().add(jobs_off + j * j_sz)
                                as *const crate::ep_rdma::EpExpertJob
                        };
                        jobs_buf.push(unsafe { std::ptr::read_unaligned(ptr) });
                    }
                    unsafe {
                        std::ptr::copy_nonoverlapping(
                            rx.as_ptr().add(x_off),
                            x_pinned.as_mut_ptr() as *mut u8,
                            x_bytes,
                        );
                    }
                }

                unsafe { nv.drv
                    .upload_async_raw(d_x, x_pinned.as_ptr(), x_bytes, stream_compute) }?;

                let slot_mode = (hdr.flags & crate::ep_rdma::EP_FLAG_SLOTS) != 0;
                if slot_mode {
                    // 0-ULP gpu_count-invariant path: ALWAYS run `launch_grouped_experts_5step_slots`
                    // (identical PTX kernel to single-GPU Rank 0, even for `n_exp == 1`) into disjoint
                    // `d_moe_slots[(dst_m*8 + rank_k)*dim]`, pack active slots, and return raw f32s.
                    descs.clear();
                    ranks_u32_buf.clear();
                    active_slots.clear();
                    let mut row_off = 0u32;
                    for job in &jobs_buf {
                        let le = job.local_eid as usize;
                        if le >= local_e {
                            continue;
                        }
                        let gi = l * local_e + le;
                        let meta = &local_meta[gi];
                        let d_base = d_vram_slab + (gi * vram_slot_stride) as u64;
                        let mut active_w = [0.0f32; 8];
                        let mut slots_u32 = 0u32;
                        let mut ranks_u32 = 0u32;
                        let mut run_m = 0u32;
                        for d in 0..n {
                            if job.w[d] != 0.0 && job.ranks[d] >= 0 {
                                let rk = (job.ranks[d] as u32) & 7;
                                active_w[run_m as usize] = job.w[d];
                                slots_u32 |= (d as u32) << (run_m * 4);
                                ranks_u32 |= rk << (run_m * 4);
                                active_slots.push((d * 8 + rk as usize) as u16);
                                run_m += 1;
                            }
                        }
                        if run_m == 0 {
                            continue;
                        }
                        let o0 = meta.blob_off[0];
                        let o1 = meta.blob_off[1];
                        let o2 = meta.blob_off[2];
                        descs.push(GroupedExpertDesc {
                            d_w1_tr: d_base + o0[0] as u64,
                            d_w1_suh: d_base + o0[1] as u64,
                            d_w1_svh: d_base + o0[2] as u64,
                            d_w3_tr: d_base + o1[0] as u64,
                            d_w3_suh: d_base + o1[1] as u64,
                            d_w3_svh: d_base + o1[2] as u64,
                            d_w2_tr: d_base + o2[0] as u64,
                            d_w2_suh: d_base + o2[1] as u64,
                            d_w2_svh: d_base + o2[2] as u64,
                            packed0: meta.packed_u16s[0],
                            packed1: meta.packed_u16s[1],
                            packed2: meta.packed_u16s[2],
                            row_off,
                            run_m,
                            slots_u32,
                            w: active_w,
                        });
                        ranks_u32_buf.push(ranks_u32);
                        row_off += run_m;
                    }
                    active_slots.sort_unstable();
                    if !descs.is_empty() {
                        let desc_bytes = descs.len() * std::mem::size_of::<GroupedExpertDesc>();
                        let rank_bytes = ranks_u32_buf.len() * 4;
                        unsafe {
                            std::ptr::copy_nonoverlapping(
                                descs.as_ptr() as *const u8,
                                grp_desc_pinned.as_mut_ptr() as *mut u8,
                                desc_bytes,
                            );
                            std::ptr::copy_nonoverlapping(
                                ranks_u32_buf.as_ptr() as *const u8,
                                grp_ranks_pinned.as_mut_ptr() as *mut u8,
                                rank_bytes,
                            );
                            nv.drv.upload_async_raw(d_grp_desc, grp_desc_pinned.as_ptr(), desc_bytes, stream_compute)?;
                            nv.drv.upload_async_raw(d_grp_ranks, grp_ranks_pinned.as_ptr(), rank_bytes, stream_compute)?;
                        }
                        nv.launch_grouped_experts_5step_slots(
                            d_grp_desc,
                            d_grp_ranks,
                            d_x,
                            d_g_xr1,
                            d_g_xr2,
                            d_g_gt,
                            d_g_up,
                            d_g_w2i,
                            d_g_yr,
                            d_moe_slots,
                            dim as u32,
                            inter as u32,
                            cfg.swiglu_limit,
                            n as u32,
                            descs.len() as u32,
                            stream_compute,
                        )?;
                        unsafe {
                            nv.drv.download_async_raw(
                                y_pinned.as_mut_ptr(),
                                d_moe_slots,
                                n * 8 * dim * 4,
                                stream_compute,
                            )?;
                        }
                        nv.drv.sync_stream(stream_compute)?;
                    }
                    gpu_total_us += t_gpu.elapsed().as_micros() as u64;
                    layers_served += 1;

                    let ns = active_slots.len();
                    let slot_bytes = dim * 4;
                    let hdr_bytes = (4 + ns * 2 + 3) & !3;
                    resp_pack.clear();
                    resp_pack.resize(hdr_bytes + ns * slot_bytes, 0u8);
                    resp_pack[0..4].copy_from_slice(&(ns as u32).to_le_bytes());
                    for (si, &sidx) in active_slots.iter().enumerate() {
                        resp_pack[4 + si * 2..6 + si * 2].copy_from_slice(&sidx.to_le_bytes());
                        unsafe {
                            std::ptr::copy_nonoverlapping(
                                (y_pinned.as_ptr() as *const u8).add((sidx as usize) * slot_bytes),
                                resp_pack.as_mut_ptr().add(hdr_bytes + si * slot_bytes),
                                slot_bytes,
                            );
                        }
                    }
                    if let Err(e) = ep.send_layer_resp(hdr.seq_id, n, &resp_pack) {
                        eprintln!("[cocoon-ep-worker] Send slot resp failed: {e}");
                        break;
                    }
                    continue;
                }

                if tp_attn {
                    // Run upper half of `shared_expert` directly into `d_sub_y` (overwrites `d_sub_y`, no memset needed!)
                    let tp_l = &tp_layers[l];
                    let m = n as u32;
                    let d_xr1 = d_x_rot;
                    let d_xr2 = d_x_rot + (m as u64) * (tp_l.shared_w1.in_dim as u64) * 4;
                    nv.launch_exl3_had128_gather_pre2(
                        d_x, d_xr1, d_xr2, tp_l.shared_w1.d_suh, tp_l.shared_w3.d_suh,
                        tp_l.shared_w1.in_dim, m, 0x7654_3210, stream_compute,
                    )?;
                    nv.launch_exl3_mul1_dual_gemm_tc_int(
                        tp_l.shared_w1.d_trellis, tp_l.shared_w3.d_trellis,
                        d_xr1, d_xr2, d_gate, d_up,
                        tp_l.shared_w1.in_dim, tp_l.shared_w1.out_dim, tp_l.shared_w3.out_dim,
                        tp_l.shared_w1.packed_u16, tp_l.shared_w3.packed_u16, m, stream_compute,
                    )?;
                    nv.launch_dsv41_post_swiglu_pre(
                        d_gate, d_up, d_x_rot,
                        tp_l.shared_w1.d_svh, tp_l.shared_w3.d_svh, tp_l.shared_w2.d_suh,
                        tp_l.shared_w1.out_dim, m, cfg.swiglu_limit, stream_compute,
                    )?;
                    nv.launch_exl3_mul1_gemm_4nb_splitk_stream(
                        tp_l.shared_w2.d_trellis, d_x_rot, d_y_rot,
                        tp_l.shared_w2.in_dim, tp_l.shared_w2.out_dim, tp_l.shared_w2.packed_u16,
                        m, 4, stream_compute,
                    )?;
                    nv.launch_exl3_had128(
                        d_y_rot, d_sub_y, tp_l.shared_w2.d_svh, tp_l.shared_w2.out_dim, m, 1, stream_compute,
                    )?;
                } else {
                    nv.drv.memset_zero_async(d_sub_y, x_bytes, stream_compute)?;
                }

                descs.clear();
                fallbacks.clear();
                let use_grouped = n_exp >= 2;
                let mut row_off = 0u32;
                for job in &jobs_buf {
                    let le = job.local_eid as usize;
                    if le >= local_e {
                        continue;
                    }
                    let gi = l * local_e + le;
                    let meta = &local_meta[gi];
                    let d_base = d_vram_slab + (gi * vram_slot_stride) as u64;
                    let mut active_w = [0.0f32; 8];
                    let mut slots_u32 = 0u32;
                    let mut run_m = 0u32;
                    for d in 0..n {
                        if job.w[d] != 0.0 {
                            active_w[run_m as usize] = job.w[d];
                            slots_u32 |= (d as u32) << (run_m * 4);
                            run_m += 1;
                        }
                    }
                    if run_m == 0 {
                        continue;
                    }
                    let tc_ok = use_grouped
                        && nv.can_use_exl3_tc(meta.packed_u16s[0])
                        && nv.can_use_exl3_tc(meta.packed_u16s[1])
                        && nv.can_use_exl3_tc(meta.packed_u16s[2])
                        && meta.in_dims[0] as usize == dim
                        && meta.out_dims[0] as usize == inter
                        && meta.in_dims[1] as usize == dim
                        && meta.out_dims[1] as usize == inter
                        && meta.in_dims[2] as usize == inter
                        && meta.out_dims[2] as usize == dim
                        && (row_off as usize) + (run_m as usize) <= grp_max_rows
                        && descs.len() < grp_max_rows;
                    if !tc_ok {
                        fallbacks.push((gi, job.w));
                        continue;
                    }
                    let o0 = meta.blob_off[0];
                    let o1 = meta.blob_off[1];
                    let o2 = meta.blob_off[2];
                    descs.push(GroupedExpertDesc {
                        d_w1_tr: d_base + o0[0] as u64,
                        d_w1_suh: d_base + o0[1] as u64,
                        d_w1_svh: d_base + o0[2] as u64,
                        d_w3_tr: d_base + o1[0] as u64,
                        d_w3_suh: d_base + o1[1] as u64,
                        d_w3_svh: d_base + o1[2] as u64,
                        d_w2_tr: d_base + o2[0] as u64,
                        d_w2_suh: d_base + o2[1] as u64,
                        d_w2_svh: d_base + o2[2] as u64,
                        packed0: meta.packed_u16s[0],
                        packed1: meta.packed_u16s[1],
                        packed2: meta.packed_u16s[2],
                        row_off,
                        run_m,
                        slots_u32,
                        w: active_w,
                    });
                    row_off += run_m;
                }

                if !descs.is_empty() {
                    let desc_bytes = descs.len() * std::mem::size_of::<GroupedExpertDesc>();
                    unsafe {
                        std::ptr::copy_nonoverlapping(
                            descs.as_ptr() as *const u8,
                            grp_desc_pinned.as_mut_ptr() as *mut u8,
                            desc_bytes,
                        );
                    }
                    unsafe { nv.drv.upload_async_raw(
                        d_grp_desc,
                        grp_desc_pinned.as_ptr(),
                        desc_bytes,
                        stream_compute,
                    ) }?;
                    nv.launch_grouped_experts_5step(
                        d_grp_desc,
                        d_x,
                        d_g_xr1,
                        d_g_xr2,
                        d_g_gt,
                        d_g_up,
                        d_g_w2i,
                        d_g_yr,
                        d_sub_y,
                        dim as u32,
                        inter as u32,
                        cfg.swiglu_limit,
                        n as u32,
                        descs.len() as u32,
                        stream_compute,
                    )?;
                }

                for &(gi, w_arr) in &fallbacks {
                    let meta = &local_meta[gi];
                    let d_base = d_vram_slab + (gi * vram_slot_stride) as u64;
                    let mut active_w = [0.0f32; 8];
                    let mut slots_u32 = 0u32;
                    let mut active_n = 0usize;
                    for d in 0..n {
                        if w_arr[d] != 0.0 {
                            active_w[active_n] = w_arr[d];
                            slots_u32 |= (d as u32) << (active_n * 4);
                            active_n += 1;
                        }
                    }
                    if active_n == 0 {
                        continue;
                    }
                    let run_m = active_n as u32;
                    let o0 = meta.blob_off[0];
                    let o1 = meta.blob_off[1];
                    let o2 = meta.blob_off[2];
                    let d_xr1 = d_x_rot;
                    let d_xr2 = d_x_rot + (run_m as u64) * (meta.in_dims[0] as u64) * 4;
                    nv.launch_exl3_had128_gather_pre2(
                        d_x,
                        d_xr1,
                        d_xr2,
                        d_base + o0[1] as u64,
                        d_base + o1[1] as u64,
                        meta.in_dims[0],
                        run_m,
                        slots_u32,
                        stream_compute,
                    )?;
                    nv.launch_exl3_mul1_dual_gemm_tc_int(
                        d_base + o0[0] as u64,
                        d_base + o1[0] as u64,
                        d_xr1,
                        d_xr2,
                        d_gate,
                        d_up,
                        meta.in_dims[0],
                        meta.out_dims[0],
                        meta.out_dims[1],
                        meta.packed_u16s[0],
                        meta.packed_u16s[1],
                        run_m,
                        stream_compute,
                    )?;
                    nv.launch_dsv41_post_swiglu_pre(
                        d_gate,
                        d_up,
                        d_x_rot,
                        d_base + o0[2] as u64,
                        d_base + o1[2] as u64,
                        d_base + o2[1] as u64,
                        inter as u32,
                        run_m,
                        cfg.swiglu_limit,
                        stream_compute,
                    )?;
                    nv.launch_exl3_mul1_gemm_4nb_splitk_stream(
                        d_base + o2[0] as u64,
                        d_x_rot,
                        d_y_rot,
                        meta.in_dims[2],
                        meta.out_dims[2],
                        meta.packed_u16s[2],
                        run_m,
                        4,
                        stream_compute,
                    )?;
                    nv.launch_exl3_had128_scatter_accum(
                        d_y_rot,
                        d_sub_y,
                        d_base + o2[2] as u64,
                        dim as u32,
                        run_m,
                        slots_u32,
                        active_w,
                        stream_compute,
                    )?;
                }

                unsafe { nv.drv
                    .download_async_raw(y_pinned.as_mut_ptr(), d_sub_y, x_bytes, stream_compute) }?;
                nv.drv.sync_stream(stream_compute)?;
                gpu_total_us += t_gpu.elapsed().as_micros() as u64;
                layers_served += 1;

                let y_slice =
                    unsafe { std::slice::from_raw_parts(y_pinned.as_ptr() as *const u8, x_bytes) };
                if let Err(e) = ep.send_layer_resp(hdr.seq_id, n, y_slice) {
                    eprintln!("[cocoon-ep-worker] Send resp failed: {e}");
                    break;
                }
            }
        }
    }
}

fn sample_dsv41(logits: &[f32], temp: f32, top_p: f32, rng: &mut u64) -> u32 {
    if temp <= 0.0 {
        let mut best_i = 0usize;
        let mut best_v = f32::NEG_INFINITY;
        for (i, &v) in logits.iter().enumerate() {
            if v > best_v {
                best_v = v;
                best_i = i;
            }
        }
        return best_i as u32;
    }
    let inv_t = 1.0 / temp.max(1e-4);
    let mx = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut probs: Vec<(usize, f32)> = logits
        .iter()
        .enumerate()
        .map(|(i, &v)| (i, ((v - mx) * inv_t).exp()))
        .collect();
    let sum: f32 = probs.iter().map(|x| x.1).sum::<f32>().max(1e-12);
    for p in &mut probs {
        p.1 /= sum;
    }
    probs.sort_by(|a, b| b.1.total_cmp(&a.1));
    let mut cum = 0.0f32;
    let mut cut = probs.len();
    for (idx, &(_, p)) in probs.iter().enumerate() {
        cum += p;
        if cum >= top_p {
            cut = idx + 1;
            break;
        }
    }
    probs.truncate(cut);
    let s2: f32 = probs.iter().map(|x| x.1).sum::<f32>().max(1e-12);
    let mut x = *rng;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    *rng = x;
    let r = (((x >> 40) as f32) / ((1u32 << 24) as f32)) * s2;
    let mut acc = 0.0f32;
    for &(id, p) in &probs {
        acc += p;
        if acc >= r {
            return id as u32;
        }
    }
    probs[0].0 as u32
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dsv41_mhc_sinkhorn_converges_to_doubly_stochastic_birkhoff_matrix() {
        let mut mixes = [0.0f32; 24];
        for i in 0..24 {
            mixes[i] = ((i as f32) * 0.37).sin() * 1.5;
        }
        let scale = [0.5, 0.8, 1.2];
        let base = [0.1; 24];
        let (pre, post, comb) = hc_split_sinkhorn_cpu(&mixes, &scale, &base, 20, 1e-6);
        for v in pre {
            assert!(v > 0.0 && v < 1.1);
        }
        for v in post {
            assert!(v > 0.0 && v < 2.0);
        }
        for r in 0..4 {
            let rs: f32 = (0..4).map(|c| comb[r * 4 + c]).sum();
            assert!((rs - 1.0).abs() < 1e-4, "row {r} sum {rs} != 1.0");
        }
        for c in 0..4 {
            let cs: f32 = (0..4).map(|r| comb[r * 4 + c]).sum();
            assert!((cs - 1.0).abs() < 1e-4, "col {c} sum {cs} != 1.0");
        }
    }

    #[test]
    fn dsv41_yarn_rope_table_is_unit_circle() {
        let (cos, sin) = build_rope_tables(64, 128, 65536, 160000.0, 16.0, 32.0, 1.0);
        for i in 0..cos.len() {
            let r2 = cos[i] * cos[i] + sin[i] * sin[i];
            assert!((r2 - 1.0).abs() < 1e-5);
        }
    }

    #[test]
    fn dsv41_end_to_end_3tier_gpu_forward_and_generate_smoke() {
        use cocoon_format::exl3::f32_to_f16_rn;
        use cocoon_format::f32_to_bf16;
        use std::io::Write;

        let Some(nv) = CocoonNvBackend::init_for_test("dsv41_end_to_end_3tier_gpu_forward_and_generate_smoke") else {
            return;
        };

        // Build a complete miniature DeepSeek-V4.1 checkpoint (2 layers, EXL3 mul1 + mHC + MQA 512 + CSA2 + Engram)
        // on disk in temp dir and boot the real `DeepSeekV41Engine` on RTX 5070!
        let tmp = std::env::temp_dir().join("cocoon_dsv41_e2e_smoke");
        let _ = std::fs::remove_dir_all(&tmp);
        let bb = tmp.join("backbone");
        let eg = tmp.join("engram");
        std::fs::create_dir_all(&bb).unwrap();
        std::fs::create_dir_all(&eg).unwrap();

        let dim = 256usize;
        let inter = 128usize;
        let nh = 4usize;
        let hd = 512usize;
        let q_rank = 128usize;
        let o_groups = 2usize;
        let o_rank = 128usize;
        let vocab = 128usize;
        let n_exp = 4usize;
        let idx_h = 2usize;
        let idx_d = 128usize;
        let eng_d = 128usize; // 24 * 128 = 3072 (multiple of 128!)

        let cfg_json = format!(
            r#"{{
              "model_type": "deepseek_v41",
              "bos_token_id": 0,
              "eos_token_id": 1,
              "text_config": {{
                "vocab_size": {vocab},
                "hidden_size": {dim},
                "moe_intermediate_size": {inter},
                "num_hidden_layers": 2,
                "num_attention_heads": {nh},
                "num_key_value_heads": 1,
                "head_dim": {hd},
                "qk_rope_head_dim": 64,
                "q_lora_rank": {q_rank},
                "o_lora_rank": {o_rank},
                "o_groups": {o_groups},
                "swiglu_limit": 10.0,
                "rms_norm_eps": 1e-20,
                "rope_theta": 10000,
                "compress_rope_theta": 160000,
                "rope_scaling": {{"factor": 16, "beta_fast": 32, "beta_slow": 1, "original_max_position_embeddings": 65536}},
                "n_routed_experts": {n_exp},
                "n_shared_experts": 1,
                "num_experts_per_tok": 2,
                "routed_scaling_factor": 1.5,
                "sliding_window": 16,
                "compress_ratios": [0, 1],
                "kv_source_layer_ids": [1],
                "index_source_layer_ids": [1],
                "index_n_heads": {idx_h},
                "index_head_dim": {idx_d},
                "index_topk": 8,
                "candidate_source_layer_id": 99,
                "candidate_topk_blocks": 8,
                "candidate_block_size": 4,
                "hc_mult": 4,
                "hc_sinkhorn_iters": 20,
                "hc_eps": 1e-6,
                "engram_layer_ids": [1],
                "engram_max_ngram_size": 4,
                "engram_vocab_size": 32,
                "engram_n_heads": 8,
                "engram_head_dim": {eng_d},
                "engram_pad_token_id": 2,
                "engram_compressed_vocab_size": 128,
                "num_nextn_predict_layers": 2,
                "dspark_block_size": 3,
                "dspark_noise_token_id": 127,
                "dspark_target_layer_ids": [0, 1, 1],
                "dspark_markov_rank": 64,
                "dspark_n_routed_experts": 4,
                "dspark_num_experts_per_tok": 2
              }}
            }}"#
        );
        std::fs::write(bb.join("config.json"), cfg_json).unwrap();

        // Helper to serialize a safetensors shard
        let write_st = |path: &Path, items: Vec<(String, &'static str, Vec<usize>, Vec<u8>)>| {
            let mut hdr = String::from("{");
            let mut data = Vec::<u8>::new();
            for (idx, (name, dt, shape, bytes)) in items.iter().enumerate() {
                let start = data.len();
                data.extend_from_slice(bytes);
                let end = data.len();
                if idx > 0 {
                    hdr.push(',');
                }
                let sh_s: Vec<String> = shape.iter().map(|v| v.to_string()).collect();
                hdr.push_str(&format!(
                    "\"{name}\":{{\"dtype\":\"{dt}\",\"shape\":[{}],\"data_offsets\":[{start},{end}]}}",
                    sh_s.join(",")
                ));
            }
            hdr.push('}');
            let hb = hdr.as_bytes();
            let mut f = std::fs::File::create(path).unwrap();
            f.write_all(&(hb.len() as u64).to_le_bytes()).unwrap();
            f.write_all(hb).unwrap();
            f.write_all(&data).unwrap();
        };

        let f32_bytes = |v: &[f32]| -> Vec<u8> {
            v.iter().flat_map(|x| x.to_le_bytes()).collect()
        };
        let f16_bytes = |v: &[f32]| -> Vec<u8> {
            v.iter().flat_map(|&x| f32_to_f16_rn(x).to_le_bytes()).collect()
        };
        let bf16_bytes = |v: &[f32]| -> Vec<u8> {
            v.iter().flat_map(|&x| f32_to_bf16(x).to_le_bytes()).collect()
        };
        let push_exl3 = |items: &mut Vec<(String, &'static str, Vec<usize>, Vec<u8>)>, pfx: &str, k: usize, n: usize, packed: usize, seed: u32| {
            let kb = k / 16;
            let nb = n / 16;
            let mut tr = Vec::with_capacity(kb * nb * packed * 2);
            for i in 0..(kb * nb * packed) {
                let w = (((i as u32).wrapping_add(seed).wrapping_mul(2654435761)) >> 16) as u16;
                tr.extend_from_slice(&w.to_le_bytes());
            }
            items.push((format!("{pfx}.trellis"), "I16", vec![kb, nb, packed], tr));
            items.push((format!("{pfx}.suh"), "F16", vec![k], f16_bytes(&vec![0.05; k])));
            items.push((format!("{pfx}.svh"), "F16", vec![n], f16_bytes(&vec![0.05; n])));
        };

        let mut bb_items = Vec::new();
        let emb: Vec<f32> = (0..vocab * dim).map(|i| ((i as f32) * 0.03).sin() * 0.2).collect();
        bb_items.push(("embed.weight".into(), "BF16", vec![vocab, dim], bf16_bytes(&emb)));
        bb_items.push(("norm.weight".into(), "BF16", vec![dim], bf16_bytes(&vec![1.0; dim])));
        push_exl3(&mut bb_items, "head", dim, vocab, 48, 777);

        for l in 0..2usize {
            let p = format!("layers.{l}");
            for kind in ["attn", "ffn"] {
                bb_items.push((format!("{p}.hc_{kind}_fn"), "F32", vec![24, 4 * dim], f32_bytes(&vec![0.01; 24 * 4 * dim])));
                bb_items.push((format!("{p}.hc_{kind}_scale"), "F32", vec![3], f32_bytes(&[0.5, 0.5, 0.5])));
                bb_items.push((format!("{p}.hc_{kind}_base"), "F32", vec![24], f32_bytes(&vec![0.0; 24])));
            }
            bb_items.push((format!("{p}.attn_norm.weight"), "BF16", vec![dim], bf16_bytes(&vec![1.0; dim])));
            bb_items.push((format!("{p}.ffn_norm.weight"), "BF16", vec![dim], bf16_bytes(&vec![1.0; dim])));
            push_exl3(&mut bb_items, &format!("{p}.attn.wq_a"), dim, q_rank, 48, 10 + l as u32);
            bb_items.push((format!("{p}.attn.q_norm.weight"), "BF16", vec![q_rank], bf16_bytes(&vec![1.0; q_rank])));
            push_exl3(&mut bb_items, &format!("{p}.attn.wq_b"), q_rank, nh * hd, 48, 20 + l as u32);
            push_exl3(&mut bb_items, &format!("{p}.attn.wkv"), dim, hd, 48, 30 + l as u32);
            bb_items.push((format!("{p}.attn.kv_norm.weight"), "BF16", vec![hd], bf16_bytes(&vec![1.0; hd])));
            bb_items.push((format!("{p}.attn.attn_sink"), "F32", vec![nh], f32_bytes(&vec![0.1; nh])));
            for g in 0..o_groups {
                push_exl3(&mut bb_items, &format!("{p}.attn.wo_a.slice.{g}"), (nh / o_groups) * hd, o_rank, 48, 40 + g as u32);
            }
            push_exl3(&mut bb_items, &format!("{p}.attn.wo_b"), o_groups * o_rank, dim, 48, 50 + l as u32);
            if l == 1 {
                push_exl3(&mut bb_items, &format!("{p}.attn.compressor.wkv"), dim, hd, 48, 60);
                bb_items.push((format!("{p}.attn.compressor.norm.weight"), "BF16", vec![hd], bf16_bytes(&vec![1.0; hd])));
                push_exl3(&mut bb_items, &format!("{p}.attn.indexer.wq_b"), q_rank, idx_h * idx_d, 48, 61);
                bb_items.push((format!("{p}.attn.indexer.weights_proj.weight"), "F32", vec![idx_h, dim], f32_bytes(&vec![0.05; idx_h * dim])));
                push_exl3(&mut bb_items, &format!("{p}.attn.indexer.wk"), hd, idx_d, 48, 62);
                bb_items.push((format!("{p}.attn.indexer.k_norm.weight"), "BF16", vec![idx_d], bf16_bytes(&vec![1.0; idx_d])));
                push_exl3(&mut bb_items, &format!("{p}.engram.wkv"), 24 * eng_d, 5 * dim, 48, 63);
                bb_items.push((format!("{p}.engram.q_weight"), "F32", vec![4, dim], f32_bytes(&vec![0.5; 4 * dim])));
                bb_items.push((format!("{p}.engram.k_weight"), "F32", vec![4, dim], f32_bytes(&vec![0.5; 4 * dim])));
            }
            bb_items.push((format!("{p}.ffn.gate.weight"), "F16", vec![n_exp, dim], f16_bytes(&vec![0.02; n_exp * dim])));
            bb_items.push((format!("{p}.ffn.gate.bias"), "F32", vec![n_exp], f32_bytes(&vec![0.0; n_exp])));
            push_exl3(&mut bb_items, &format!("{p}.ffn.shared_experts.w1"), dim, inter, 48, 70);
            push_exl3(&mut bb_items, &format!("{p}.ffn.shared_experts.w3"), dim, inter, 48, 71);
            push_exl3(&mut bb_items, &format!("{p}.ffn.shared_experts.w2"), inter, dim, 48, 72);
            for e in 0..n_exp {
                push_exl3(&mut bb_items, &format!("{p}.ffn.experts.{e}.w1"), dim, inter, 48, 100 + e as u32);
                push_exl3(&mut bb_items, &format!("{p}.ffn.experts.{e}.w3"), dim, inter, 48, 200 + e as u32);
                push_exl3(&mut bb_items, &format!("{p}.ffn.experts.{e}.w2"), inter, dim, 48, 300 + e as u32);
            }
        }

        // DSpark MTP layers (`mtp.0` & `mtp.1` + `main_proj` + `markov_head` + `confidence_head`)
        let mk_rank = 64usize;
        push_exl3(&mut bb_items, "mtp.0.main_proj", 3 * dim, dim, 64, 500);
        bb_items.push(("mtp.0.main_norm.weight".into(), "BF16", vec![dim], bf16_bytes(&vec![1.0; dim])));
        for b in 0..2usize {
            let p = format!("mtp.{b}");
            for kind in ["attn", "ffn"] {
                bb_items.push((format!("{p}.hc_{kind}_fn"), "F32", vec![24, 4 * dim], f32_bytes(&vec![0.01; 24 * 4 * dim])));
                bb_items.push((format!("{p}.hc_{kind}_scale"), "F32", vec![3], f32_bytes(&[0.5, 0.5, 0.5])));
                bb_items.push((format!("{p}.hc_{kind}_base"), "F32", vec![24], f32_bytes(&vec![0.0; 24])));
            }
            bb_items.push((format!("{p}.attn_norm.weight"), "BF16", vec![dim], bf16_bytes(&vec![1.0; dim])));
            bb_items.push((format!("{p}.ffn_norm.weight"), "BF16", vec![dim], bf16_bytes(&vec![1.0; dim])));
            push_exl3(&mut bb_items, &format!("{p}.attn.wq_a"), dim, q_rank, 64, 510 + b as u32);
            bb_items.push((format!("{p}.attn.q_norm.weight"), "BF16", vec![q_rank], bf16_bytes(&vec![1.0; q_rank])));
            push_exl3(&mut bb_items, &format!("{p}.attn.wq_b"), q_rank, nh * hd, 64, 520 + b as u32);
            push_exl3(&mut bb_items, &format!("{p}.attn.wkv"), dim, hd, 64, 530 + b as u32);
            bb_items.push((format!("{p}.attn.kv_norm.weight"), "BF16", vec![hd], bf16_bytes(&vec![1.0; hd])));
            bb_items.push((format!("{p}.attn.attn_sink"), "F32", vec![nh], f32_bytes(&vec![0.1; nh])));
            for g in 0..o_groups {
                push_exl3(&mut bb_items, &format!("{p}.attn.wo_a.slice.{g}"), (nh / o_groups) * hd, o_rank, 64, 540 + g as u32);
            }
            push_exl3(&mut bb_items, &format!("{p}.attn.wo_b"), o_groups * o_rank, dim, 64, 550 + b as u32);
            bb_items.push((format!("{p}.ffn.gate.weight"), "F16", vec![n_exp, dim], f16_bytes(&vec![0.02; n_exp * dim])));
            bb_items.push((format!("{p}.ffn.gate.bias"), "F16", vec![n_exp], f16_bytes(&vec![0.0; n_exp])));
            push_exl3(&mut bb_items, &format!("{p}.ffn.shared_experts.w1"), dim, inter, 64, 570);
            push_exl3(&mut bb_items, &format!("{p}.ffn.shared_experts.w3"), dim, inter, 64, 571);
            push_exl3(&mut bb_items, &format!("{p}.ffn.shared_experts.w2"), inter, dim, 64, 572);
            for e in 0..n_exp {
                push_exl3(&mut bb_items, &format!("{p}.ffn.experts.{e}.w1"), dim, inter, 64, 600 + e as u32);
                push_exl3(&mut bb_items, &format!("{p}.ffn.experts.{e}.w3"), dim, inter, 64, 700 + e as u32);
                push_exl3(&mut bb_items, &format!("{p}.ffn.experts.{e}.w2"), inter, dim, 64, 800 + e as u32);
            }
        }
        bb_items.push(("mtp.1.norm.weight".into(), "BF16", vec![dim], bf16_bytes(&vec![1.0; dim])));
        bb_items.push(("mtp.1.markov_head.embed.weight".into(), "BF16", vec![vocab, mk_rank], bf16_bytes(&vec![0.05; vocab * mk_rank])));
        bb_items.push(("mtp.1.markov_head.head.weight".into(), "F16", vec![vocab, mk_rank], f16_bytes(&vec![0.05; vocab * mk_rank])));
        bb_items.push(("mtp.1.confidence_head.proj.weight".into(), "F16", vec![1, dim + mk_rank], f16_bytes(&vec![0.01; dim + mk_rank])));

        write_st(&bb.join("model-00001-of-00001.safetensors"), bb_items);

        // Engram FP8 table for layer 1 (exact row count = sum of 24 primes >= 32!)
        let primes = cocoon_format::exl3::compute_engram_primes(1, 4, 8, 32);
        let eg_rows: usize = primes[0].iter().sum::<i64>() as usize;
        let eg_items = vec![
            ("layers.1.engram.embed.weight".into(), "F8_E4M3", vec![eg_rows, eng_d], vec![0x38u8; eg_rows * eng_d]),
            ("layers.1.engram.embed.scale".into(), "F8_E8M0", vec![eg_rows, eng_d / 32], vec![125u8; eg_rows * (eng_d / 32)]),
        ];
        write_st(&eg.join("model-00047-of-00048.safetensors"), eg_items);

        let tok_map: Vec<i32> = (0..vocab as i32).collect();
        let mut engine = DeepSeekV41Engine::load(nv, &bb, Some(&eg), tok_map, 96, 4, 4).unwrap();
        assert!(engine.engram.is_some());
        assert!(engine.dspark.is_some());

        // Verify on-GPU Sinkhorn kernel matches CPU reference to < 1e-4!
        {
            let wide = 4 * dim;
            let h_vec: Vec<f32> = (0..wide).map(|i| ((i as f32) * 0.031).sin() * 0.7).collect();
            let raw_mix: Vec<f32> = (0..24).map(|i| ((i as f32) * 0.41).cos() * 1.2).collect();
            let scale = [0.6f32, 0.8, 1.1];
            let base = [0.05f32; 24];
            let mut sb = [0.0f32; 27];
            sb[..3].copy_from_slice(&scale);
            sb[3..].copy_from_slice(&base);
            let mean_sq = h_vec.iter().map(|v| v * v).sum::<f32>() / wide as f32;
            let rs = 1.0 / (mean_sq + 1e-20).sqrt();
            let mut mx_s = [0.0f32; 24];
            for i in 0..24 {
                mx_s[i] = raw_mix[i] * rs;
            }
            let (c_pre, c_post, c_comb) = hc_split_sinkhorn_cpu(&mx_s, &scale, &base, 20, 1e-6);

            let d_h = engine.nv.drv.upload(&h_vec).unwrap();
            let d_m = engine.nv.drv.upload(&raw_mix).unwrap();
            let d_sb = engine.nv.drv.upload(&sb).unwrap();
            let d_pr = engine.nv.drv.alloc(16).unwrap();
            let d_po = engine.nv.drv.alloc(16).unwrap();
            let d_co = engine.nv.drv.alloc(64).unwrap();
            engine.nv.launch_dsv41_mhc_sinkhorn(
                d_h, d_m, d_sb, d_pr, d_po, d_co, wide as u32, 1e-20, 1e-6, 20, 1, engine.stream_compute,
            ).unwrap();
            engine.nv.drv.sync_stream(engine.stream_compute).unwrap();
            let mut g_pre = [0.0f32; 4];
            let mut g_post = [0.0f32; 4];
            let mut g_comb = [0.0f32; 16];
            engine.nv.drv.download(d_pr, &mut g_pre).unwrap();
            engine.nv.drv.download(d_po, &mut g_post).unwrap();
            engine.nv.drv.download(d_co, &mut g_comb).unwrap();
            for i in 0..4 {
                assert!((g_pre[i] - c_pre[i]).abs() < 1e-4, "pre[{i}]: {} vs {}", g_pre[i], c_pre[i]);
                assert!((g_post[i] - c_post[i]).abs() < 1e-4, "post[{i}]: {} vs {}", g_post[i], c_post[i]);
            }
            for i in 0..16 {
                assert!((g_comb[i] - c_comb[i]).abs() < 1e-4, "comb[{i}]: {} vs {}", g_comb[i], c_comb[i]);
            }
            for p in [d_h, d_m, d_sb, d_pr, d_po, d_co] {
                engine.nv.drv.free(p);
            }
        }

        // Prove EXACT M=4 vs M=1 batch-invariance across ALL v8.1 fused kernels (wq_a+wkv, mqa_attn_batch,
        // grouped wo_a, 5-launch shared & routed experts, Engram, CSA2, mHC)!
        {
            let test_toks = [0u32, 5, 12, 19];
            // Pre-warm all 4 experts into VRAM so expert summation order is identical between M=1 and M=4!
            let (mut pb, mut hh, mut cm, mut rh, mut nm) = (0, 0, 0, 0, 0);
            engine.reset_kv();
            let _ = engine.forward_batch(&test_toks, None, &mut pb, &mut hh, &mut cm, &mut rh, &mut nm).unwrap();

            engine.reset_kv();
            let logits_m4 = engine.forward_batch(&test_toks, None, &mut pb, &mut hh, &mut cm, &mut rh, &mut nm).unwrap();

            engine.reset_kv();
            let mut max_logit_diff = 0.0f32;
            for (m, &t) in test_toks.iter().enumerate() {
                let l1 = engine.forward_batch(&[t], None, &mut pb, &mut hh, &mut cm, &mut rh, &mut nm).unwrap();
                for (a, b) in logits_m4[m].iter().zip(l1[0].iter()) {
                    max_logit_diff = max_logit_diff.max((a - b).abs());
                }
            }
            eprintln!("[v8.1 E2E M=4 vs M=1 batch-invariance] max_logit_diff = {max_logit_diff:.3e}");
            assert!(
                max_logit_diff < 1e-4,
                "v8.1 M=4 vs M=1 batch-invariance broken: max_logit_diff={max_logit_diff}"
            );
        }

        // Verify attested profile refuses DSpark speculation & Cartridge routing, then exercise fast-profile modes.
        {
            let mut att_out = Vec::new();
            let att_params = GenParams {
                max_new_tokens: 4,
                temperature: 0.0,
                spec_k: 3,
                mode: DecodeMode::CartridgeSpec,
                stop_token_ids: vec![1],
                ..GenParams::default()
            };
            let st_att = engine.generate(&[0, 5, 12, 19], &att_params, |tid| {
                att_out.push(tid);
                true
            }).unwrap();
            assert_eq!(st_att.spec_drafted, 0, "Attested profile must disable uncertified DSpark!");
        }
        engine.nv.profile_mode = cocoon_format::profile::ProfileMode::Fast;

        // Run ExactK1, Spec (DSpark MTP!), CartridgeK1, and CartridgeSpec end-to-end on RTX 5070
        // and PROVE Spec (DSpark) is 100% BIT-IDENTICAL to ExactK1!
        let mut exact_out = Vec::new();
        let mut spec_out = Vec::new();
        for mode in [
            DecodeMode::ExactK1,
            DecodeMode::SpeculativeK8,
            DecodeMode::CartridgeK1,
            DecodeMode::CartridgeSpec,
        ] {
            let mut out = Vec::new();
            let params = GenParams {
                max_new_tokens: 8,
                temperature: 0.0,
                spec_k: 3,
                mode,
                stop_token_ids: vec![1],
                ..GenParams::default()
            };
            let st = engine
                .generate(&[0, 5, 12, 19], &params, |tid| {
                    out.push(tid);
                    true
                })
                .unwrap();
            assert_eq!(st.generated_tokens, out.len());
            assert!(!out.is_empty());
            if mode == DecodeMode::ExactK1 {
                exact_out = out;
            } else if mode == DecodeMode::SpeculativeK8 {
                assert!(st.spec_drafted > 0, "DSpark Spec mode must invoke drafter!");
                spec_out = out;
            }
        }
        assert_eq!(
            spec_out, exact_out,
            "DSpark speculative output MUST be 100% token-for-token identical to ExactK1!"
        );

        // v10.0 Prove 100% BIT-EXACT KV Prefix Caching (Case 1: Live GPU Multi-Turn Reuse;
        // Case 2: Host-RAM 12 MiB Ring Checkpoint Restore after sliding-window ring overflow!)
        {
            let sys: Vec<u32> = (0..20u32).map(|i| (i * 3) % (vocab as u32 - 2) + 2).collect();
            let mut prompt_a1 = sys.clone();
            prompt_a1.extend_from_slice(&[25, 27, 29, 31]);

            let p_a1 = GenParams {
                max_new_tokens: 20,
                temperature: 0.0,
                spec_k: 3,
                mode: DecodeMode::SpeculativeK8,
                stop_token_ids: vec![1],
                prefix_checkpoint_pos: Some(sys.len()),
                ..GenParams::default()
            };
            engine.reset_kv();
            let mut out_a1 = Vec::new();
            let st_a1 = engine
                .generate(&prompt_a1, &p_a1, |tid| {
                    out_a1.push(tid);
                    true
                })
                .unwrap();
            assert_eq!(st_a1.prefix_cached_tokens, 0);
            assert!(engine.ring_ckpt.is_some(), "system prompt checkpoint must be saved");

            // Case 1: Live GPU Multi-Turn Continuation (prompt_a1 + out_a1 + user_2)
            let mut prompt_a2 = prompt_a1.clone();
            prompt_a2.extend_from_slice(&out_a1);
            prompt_a2.extend_from_slice(&[33, 35, 37]);
            let p_short = GenParams {
                max_new_tokens: 8,
                temperature: 0.0,
                spec_k: 3,
                mode: DecodeMode::SpeculativeK8,
                stop_token_ids: vec![1],
                prefix_checkpoint_pos: Some(sys.len()),
                ..GenParams::default()
            };
            let mut out_a2_cached = Vec::new();
            let st_a2_cached = engine
                .generate(&prompt_a2, &p_short, |tid| {
                    out_a2_cached.push(tid);
                    true
                })
                .unwrap();
            assert!(
                st_a2_cached.prefix_cached_tokens >= prompt_a1.len(),
                "Case 1 live multi-turn reuse expected >= {}, got {}",
                prompt_a1.len(),
                st_a2_cached.prefix_cached_tokens
            );

            // Case 2: Brand-new conversation sharing ONLY `sys` (20 tok) after ring buffer overflowed
            // (`ring_high_water >= 50`, `50 - 32 = 18 > 20 - 15 = 5` -> forces Host-RAM `ring_ckpt` restore!)
            let mut prompt_b = sys.clone();
            prompt_b.extend_from_slice(&[41, 43, 45, 47]);
            let mut out_b_ckpt = Vec::new();
            let st_b_ckpt = engine
                .generate(&prompt_b, &p_short, |tid| {
                    out_b_ckpt.push(tid);
                    true
                })
                .unwrap();
            assert_eq!(
                st_b_ckpt.prefix_cached_tokens,
                sys.len(),
                "Case 2 Host-RAM ring checkpoint restore expected {} cached tokens, got {}",
                sys.len(),
                st_b_ckpt.prefix_cached_tokens
            );

            // Cold baselines (after `reset_kv()`) MUST match Case 1 & Case 2 token-for-token!
            engine.reset_kv();
            let mut out_a2_cold = Vec::new();
            let _ = engine
                .generate(&prompt_a2, &p_short, |tid| {
                    out_a2_cold.push(tid);
                    true
                })
                .unwrap();
            assert_eq!(
                out_a2_cached, out_a2_cold,
                "Case 1 Live GPU KV Prefix Cache MUST be 100% bit-exact vs cold prefill!"
            );

            engine.reset_kv();
            let mut out_b_cold = Vec::new();
            let _ = engine
                .generate(&prompt_b, &p_short, |tid| {
                    out_b_cold.push(tid);
                    true
                })
                .unwrap();
            assert_eq!(
                out_b_ckpt, out_b_cold,
                "Case 2 Host-RAM Ring Checkpoint Restore MUST be 100% bit-exact vs cold prefill!"
            );
            eprintln!(
                "[v10.0 KV PREFIX CACHE] PASS: Case 1 live ({}/{} tok cached) & Case 2 ring_ckpt ({}/{} tok cached) 100% BIT-EXACT!",
                st_a2_cached.prefix_cached_tokens,
                prompt_a2.len(),
                st_b_ckpt.prefix_cached_tokens,
                prompt_b.len()
            );
        }

        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn dsv41_real_shards_1_38_39_gpu_benchmark() {
        let Ok(bb_env) = std::env::var("COCOON_TEST_BB") else {
            return;
        };
        let bb = Path::new(&bb_env);
        let s1 = bb.join("model-00001-of-00039.safetensors");
        let s38 = bb.join("model-00038-of-00039.safetensors");
        if !s1.exists() || !s38.exists() {
            return;
        }
        let Some(nv) = CocoonNvBackend::init_for_test("dsv41_real_shards_1_38_39_gpu_benchmark") else {
            return;
        };
        let store = DirectShardStore::open_files(&[s1, s38]).unwrap();
        let stream = nv.drv.create_stream().unwrap();

        // 1. Verify real embed.weight direct-NVMe lookup (`10 KB/tok`, 0 VRAM)
        let em = store.meta("embed.weight").unwrap().clone();
        let mut row_raw = vec![0u8; 5120 * 2];
        let t_emb = Instant::now();
        store.read_meta_slice_into(&em, 0, &mut row_raw).unwrap();
        let emb_us = t_emb.elapsed().as_secs_f64() * 1e6;
        let x0: Vec<f32> = (0..5120)
            .map(|d| bf16_to_f32(u16::from_le_bytes([row_raw[2 * d], row_raw[2 * d + 1]])))
            .collect();
        let norm0: f32 = x0.iter().map(|v| v * v).sum::<f32>().sqrt();
        assert!(norm0 > 0.01 && norm0.is_finite(), "real embed[0] norm={norm0}");
        eprintln!("[REAL V4.1 SHARDS 1+38] embed.weight[0] NVMe read: {emb_us:.1} us | L2 norm = {norm0:.4}");

        // 2. Benchmark REAL full-size EXL3 matrices at M=1 and M=6 (DSpark verify!) on RTX 5070
        let d_xr = nv.drv.alloc(6 * 15360 * 4).unwrap();
        let d_yr = nv.drv.alloc(6 * 129280 * 4).unwrap();
        let d_y = nv.drv.alloc(6 * 129280 * 4).unwrap();
        for &(name, iters) in &[
            ("layers.0.attn.wq_b", 25usize),
            ("layers.0.attn.wo_b", 25usize),
            ("layers.0.ffn.shared_experts.w1", 40usize),
            ("layers.0.ffn.experts.0.w1", 50usize),
            ("mtp.0.main_proj", 25usize),
            ("head", 10usize),
        ] {
            let mut t_arena = VramBumpArena::new(32 * 1024 * 1024);
            let w = Exl3LinearGpu::load(&nv, &mut t_arena, &store, name).unwrap();
            let tr_bytes = store.meta(&format!("{name}.trellis")).unwrap().byte_len;
            let x_in: Vec<f32> = (0..6 * w.in_dim as usize)
                .map(|i| ((i as f32) * 0.017).sin() * 0.3)
                .collect();
            let d_x = nv.drv.upload(&x_in).unwrap();

            let bench_m = |m: u32| -> f64 {
                for _ in 0..3 {
                    nv.launch_exl3_mul1_linear_stream(
                        w.d_trellis, w.d_suh, w.d_svh, d_x, d_xr, d_yr, d_y,
                        w.in_dim, w.out_dim, w.packed_u16, m, stream,
                    ).unwrap();
                }
                let ev0 = nv.drv.create_event().unwrap();
                let ev1 = nv.drv.create_event().unwrap();
                nv.drv.record_event_on_stream(ev0, stream).unwrap();
                for _ in 0..iters {
                    nv.launch_exl3_mul1_linear_stream(
                        w.d_trellis, w.d_suh, w.d_svh, d_x, d_xr, d_yr, d_y,
                        w.in_dim, w.out_dim, w.packed_u16, m, stream,
                    ).unwrap();
                }
                nv.drv.record_event_on_stream(ev1, stream).unwrap();
                nv.drv.sync_event(ev1).unwrap();
                let us = (nv.drv.elapsed_ms(ev0, ev1).unwrap() as f64) * 1000.0 / (iters as f64);
                nv.drv.destroy_event(ev0);
                nv.drv.destroy_event(ev1);
                us
            };

            let us1 = bench_m(1);
            let us6 = bench_m(6);
            let mut y_chk = vec![0.0f32; w.out_dim as usize];
            nv.drv.download(d_y, &mut y_chk).unwrap();
            assert!(y_chk.iter().all(|v| v.is_finite()), "{name} produced non-finite output!");
            eprintln!(
                "[REAL V4.1 GPU] {name:32} [{:5}->{:6} @ {}bpw, {:6.1} MB] | M=1: {:7.1} us ({:5.1} GB/s) | M=6: {:7.1} us ({:5.1} us/tok, {:.2}x reuse)",
                w.in_dim,
                w.out_dim,
                w.packed_u16 / 16,
                tr_bytes as f64 / 1e6,
                us1,
                tr_bytes as f64 / (us1 * 1e3),
                us6,
                us6 / 6.0,
                (us1 * 6.0) / us6,
            );
            nv.drv.free(d_x);
            t_arena.free_all(&nv.drv);
        }

        // 3. Benchmark REAL single routed expert (13.32 MB: w1+w3+w2) PCIe pinned HtoD DMA speed!
        let mut exp_sz = 0usize;
        for pn in ["w1", "w3", "w2"] {
            for s in ["trellis", "suh", "svh"] {
                exp_sz = align64(exp_sz + store.meta(&format!("layers.0.ffn.experts.0.{pn}.{s}")).unwrap().byte_len);
            }
        }
        let mut pin = nv.alloc_pinned(exp_sz).unwrap();
        let d_slot = nv.drv.alloc(exp_sz).unwrap();
        let t_nvme = Instant::now();
        let mut cur = 0usize;
        for pn in ["w1", "w3", "w2"] {
            for s in ["trellis", "suh", "svh"] {
                let m = store.meta(&format!("layers.0.ffn.experts.0.{pn}.{s}")).unwrap();
                store.read_meta_into(m, &mut pin.as_mut_slice()[cur..cur + m.byte_len]).unwrap();
                cur = align64(cur + m.byte_len);
            }
        }
        let nvme_ms = t_nvme.elapsed().as_secs_f64() * 1000.0;
        let ev0 = nv.drv.create_event().unwrap();
        let ev1 = nv.drv.create_event().unwrap();
        nv.drv.record_event_on_stream(ev0, stream).unwrap();
        for _ in 0..20 {
            unsafe { nv.drv.upload_async_raw(d_slot, pin.as_ptr(), exp_sz, stream) }.unwrap();
        }
        nv.drv.record_event_on_stream(ev1, stream).unwrap();
        nv.drv.sync_event(ev1).unwrap();
        let pcie_ms = (nv.drv.elapsed_ms(ev0, ev1).unwrap() as f64) / 20.0;
        eprintln!(
            "[REAL V4.1 TIER-1/2] 1 routed expert ({:.2} MB): NVMe read={:.2} ms ({:.1} GB/s) | Pinned PCIe HtoD={:.3} ms ({:.1} GB/s)",
            exp_sz as f64 / 1e6,
            nvme_ms,
            (exp_sz as f64 / 1e9) / (nvme_ms / 1000.0),
            pcie_ms,
            (exp_sz as f64 / 1e9) / (pcie_ms / 1000.0),
        );
        nv.drv.destroy_event(ev0);
        nv.drv.destroy_event(ev1);
        nv.drv.free(d_slot);
        nv.drv.free(d_xr);
        nv.drv.free(d_yr);
        nv.drv.free(d_y);
        nv.drv.destroy_stream(stream);
    }

    #[test]
    fn dsv41_real_grouped_moe_parity_and_speed() {
        let Ok(bb_env) = std::env::var("COCOON_TEST_BB") else {
            return;
        };
        let s1 = Path::new(&bb_env).join("model-00001-of-00039.safetensors");
        if !s1.exists() {
            return;
        }
        let Some(nv) = CocoonNvBackend::init_for_test("dsv41_real_grouped_moe_parity_and_speed") else {
            return;
        };
        let store = DirectShardStore::open_files(&[s1]).unwrap();
        let stream = nv.drv.create_stream().unwrap();

        let dim = 5120usize;
        let inter = 2304usize;
        let bm = 6usize;
        let n_exp = 16usize;
        let swiglu_limit = 7.0f32;

        // Load 16 real Layer-0 routed experts (with real EAQ bit-widths!) into contiguous VRAM blobs
        let mut blobs: Vec<(CuDevicePtr, [[usize; 3]; 3], [u32; 3])> = Vec::new();
        for e in 0..n_exp {
            let mut off = [[0usize; 3]; 3];
            let mut pu = [0u32; 3];
            let mut total = 0usize;
            for (pi, pn) in ["w1", "w3", "w2"].iter().enumerate() {
                for (si, s) in ["trellis", "suh", "svh"].iter().enumerate() {
                    let m = store
                        .meta(&format!("layers.0.ffn.experts.{e}.{pn}.{s}"))
                        .unwrap();
                    off[pi][si] = total;
                    if si == 0 {
                        pu[pi] = m.shape[2] as u32;
                    }
                    total = align64(total + m.byte_len);
                }
            }
            let mut host = vec![0u8; total];
            for (pi, pn) in ["w1", "w3", "w2"].iter().enumerate() {
                for (si, s) in ["trellis", "suh", "svh"].iter().enumerate() {
                    let m = store
                        .meta(&format!("layers.0.ffn.experts.{e}.{pn}.{s}"))
                        .unwrap();
                    let o = off[pi][si];
                    store.read_meta_into(m, &mut host[o..o + m.byte_len]).unwrap();
                }
            }
            let d_base = nv.drv.alloc(total).unwrap();
            unsafe { nv.drv
                .upload_async_raw(d_base, host.as_ptr() as *const _, total, stream) }
                .unwrap();
            blobs.push((d_base, off, pu));
        }

        let x: Vec<f32> = (0..bm * dim)
            .map(|i| (((i as f32) * 0.013).sin() + ((i as f32) * 0.007).cos()) * 0.4)
            .collect();
        let init_sub: Vec<f32> = (0..bm * dim)
            .map(|i| ((i as f32) * 0.019).cos() * 0.15)
            .collect();
        let d_x = nv.drv.upload(&x).unwrap();
        let d_sub_unfused = nv.drv.upload(&init_sub).unwrap();
        let d_sub_w2fused = nv.drv.upload(&init_sub).unwrap();
        let d_sub_grouped = nv.drv.upload(&init_sub).unwrap();

        let mut descs = Vec::new();
        let mut row_off = 0u32;
        for (e, &(d_base, off, pu)) in blobs.iter().enumerate() {
            let mut slots_u32 = 0u32;
            let mut w_arr = [0.0f32; 8];
            let mut run_m = 0u32;
            // Assign 1..=4 tokens per expert so total rows <= 48 (realistic DSpark M=6 top-6)
            for m in 0..bm {
                if (m + e) % 3 == 0 || m == e % bm {
                    slots_u32 |= (m as u32) << (run_m * 4);
                    w_arr[run_m as usize] = 0.2 + 0.11 * ((m + e) as f32);
                    run_m += 1;
                }
            }
            descs.push(cocoon_nv::GroupedExpertDesc {
                d_w1_tr: d_base + off[0][0] as u64,
                d_w1_suh: d_base + off[0][1] as u64,
                d_w1_svh: d_base + off[0][2] as u64,
                d_w3_tr: d_base + off[1][0] as u64,
                d_w3_suh: d_base + off[1][1] as u64,
                d_w3_svh: d_base + off[1][2] as u64,
                d_w2_tr: d_base + off[2][0] as u64,
                d_w2_suh: d_base + off[2][1] as u64,
                d_w2_svh: d_base + off[2][2] as u64,
                packed0: pu[0],
                packed1: pu[1],
                packed2: pu[2],
                row_off,
                run_m,
                slots_u32,
                w: w_arr,
            });
            row_off += run_m;
        }
        let max_rows = 48usize;
        assert!(row_off as usize <= max_rows);

        // 1) Sequential Unfused (#37 + #36 + #32 + #28 + #31)
        let d_xr1 = nv.drv.alloc(8 * dim * 4).unwrap();
        let d_xr2 = nv.drv.alloc(8 * dim * 4).unwrap();
        let d_gt = nv.drv.alloc(8 * inter * 4).unwrap();
        let d_up = nv.drv.alloc(8 * inter * 4).unwrap();
        let d_w2i = nv.drv.alloc(8 * inter * 4).unwrap();
        let d_yr = nv.drv.alloc(8 * dim * 4).unwrap();
        for d in &descs {
            nv.launch_exl3_had128_gather_pre2(d_x, d_xr1, d_xr2, d.d_w1_suh, d.d_w3_suh, dim as u32, d.run_m, d.slots_u32, stream).unwrap();
            nv.launch_exl3_mul1_dual_gemm_tc_int(d.d_w1_tr, d.d_w3_tr, d_xr1, d_xr2, d_gt, d_up, dim as u32, inter as u32, inter as u32, d.packed0, d.packed1, d.run_m, stream).unwrap();
            nv.launch_dsv41_post_swiglu_pre(d_gt, d_up, d_w2i, d.d_w1_svh, d.d_w3_svh, d.d_w2_suh, inter as u32, d.run_m, swiglu_limit, stream).unwrap();
            nv.launch_exl3_mul1_gemm_only_stream(d.d_w2_tr, d_w2i, d_yr, inter as u32, dim as u32, d.packed2, d.run_m, stream).unwrap();
            nv.launch_exl3_had128_scatter_accum(d_yr, d_sub_unfused, d.d_w2_svh, dim as u32, d.run_m, d.slots_u32, d.w, stream).unwrap();
        }

        // 2) Sequential W2-Fused (v10.0 `GROUPED_MOE=0`: #37 + #36 + #32 + #38)
        for d in &descs {
            nv.launch_exl3_had128_gather_pre2(d_x, d_xr1, d_xr2, d.d_w1_suh, d.d_w3_suh, dim as u32, d.run_m, d.slots_u32, stream).unwrap();
            nv.launch_exl3_mul1_dual_gemm_tc_int(d.d_w1_tr, d.d_w3_tr, d_xr1, d_xr2, d_gt, d_up, dim as u32, inter as u32, inter as u32, d.packed0, d.packed1, d.run_m, stream).unwrap();
            nv.launch_dsv41_post_swiglu_pre(d_gt, d_up, d_w2i, d.d_w1_svh, d.d_w3_svh, d.d_w2_suh, inter as u32, d.run_m, swiglu_limit, stream).unwrap();
            nv.launch_exl3_mul1_w2_had128_scatter_tc(d.d_w2_tr, d_w2i, d.d_w2_svh, d_sub_w2fused, inter as u32, dim as u32, d.packed2, d.run_m, 1, d.slots_u32, d.w, stream).unwrap();
        }

        // 3) v11.0 Grouped 5-Step (`#44..#48`) using exact `d_y_rot` aliased layout from `dsv41.rs`!
        let d_desc = nv.drv.upload(&descs).unwrap();
        let dim_blk = (max_rows * dim * 4) as u64;
        let inter_blk = (max_rows * inter * 4) as u64;
        let d_alias = nv.drv.alloc((3 * dim_blk + 3 * inter_blk) as usize).unwrap();
        let d_g_xr1 = d_alias;
        let d_g_xr2 = d_g_xr1 + dim_blk;
        let d_g_yr = d_g_xr2 + dim_blk;
        let d_g_gt = d_g_yr + dim_blk;
        let d_g_up = d_g_gt + inter_blk;
        let d_g_w2i = d_g_up + inter_blk;
        nv.launch_grouped_experts_5step(
            d_desc, d_x, d_g_xr1, d_g_xr2, d_g_gt, d_g_up, d_g_w2i, d_g_yr, d_sub_grouped,
            dim as u32, inter as u32, swiglu_limit, bm as u32, n_exp as u32, stream,
        ).unwrap();
        nv.drv.sync_stream(stream).unwrap();

        let mut out_unf = vec![0.0f32; bm * dim];
        let mut out_w2f = vec![0.0f32; bm * dim];
        let mut out_grp = vec![0.0f32; bm * dim];
        nv.drv.download(d_sub_unfused, &mut out_unf).unwrap();
        nv.drv.download(d_sub_w2fused, &mut out_w2f).unwrap();
        nv.drv.download(d_sub_grouped, &mut out_grp).unwrap();

        let diff_grp_unf = out_grp.iter().zip(out_unf.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        let diff_grp_w2f = out_grp.iter().zip(out_w2f.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        let diff_w2f_unf = out_w2f.iter().zip(out_unf.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        let amax = out_unf.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
        eprintln!(
            "[REAL 748B 16-EXPERT PARITY] rows={row_off} | amax={amax:.4} | grp_vs_unfused={diff_grp_unf:.3e} | grp_vs_w2fused={diff_grp_w2f:.3e} | w2fused_vs_unfused={diff_w2f_unf:.3e}"
        );
        assert!(diff_grp_unf < 1e-3, "Grouped 5-step vs unfused diff too large: {diff_grp_unf:e}");
        assert!(diff_grp_w2f < 1e-3, "Grouped 5-step vs w2-fused diff too large: {diff_grp_w2f:e}");

        // 4) Micro-benchmark exact GB/s of 16 real experts (sequential w2-fused vs grouped 5-step & per-kernel!)
        let total_tr_bytes: usize = blobs
            .iter()
            .map(|&(_, _, pu)| {
                let k1 = (dim / 16) * (inter / 16) * (pu[0] as usize) * 2;
                let k3 = (dim / 16) * (inter / 16) * (pu[1] as usize) * 2;
                let k2 = (inter / 16) * (dim / 16) * (pu[2] as usize) * 2;
                k1 + k3 + k2
            })
            .sum();
        let ev0 = nv.drv.create_event().unwrap();
        let ev1 = nv.drv.create_event().unwrap();
        let iters = 15usize;
        // Warmup
        for _ in 0..3 {
            nv.launch_grouped_experts_5step(
                d_desc, d_x, d_g_xr1, d_g_xr2, d_g_gt, d_g_up, d_g_w2i, d_g_yr, d_sub_grouped,
                dim as u32, inter as u32, swiglu_limit, bm as u32, n_exp as u32, stream,
            ).unwrap();
        }
        nv.drv.sync_stream(stream).unwrap();
        nv.drv.record_event_on_stream(ev0, stream).unwrap();
        for _ in 0..iters {
            nv.launch_grouped_experts_5step(
                d_desc, d_x, d_g_xr1, d_g_xr2, d_g_gt, d_g_up, d_g_w2i, d_g_yr, d_sub_grouped,
                dim as u32, inter as u32, swiglu_limit, bm as u32, n_exp as u32, stream,
            ).unwrap();
        }
        nv.drv.record_event_on_stream(ev1, stream).unwrap();
        nv.drv.sync_event(ev1).unwrap();
        let grp_us = (nv.drv.elapsed_ms(ev0, ev1).unwrap() as f64) * 1000.0 / (iters as f64);

        nv.drv.record_event_on_stream(ev0, stream).unwrap();
        for _ in 0..iters {
            for d in &descs {
                nv.launch_exl3_had128_gather_pre2(d_x, d_xr1, d_xr2, d.d_w1_suh, d.d_w3_suh, dim as u32, d.run_m, d.slots_u32, stream).unwrap();
                nv.launch_exl3_mul1_dual_gemm_tc_int(d.d_w1_tr, d.d_w3_tr, d_xr1, d_xr2, d_gt, d_up, dim as u32, inter as u32, inter as u32, d.packed0, d.packed1, d.run_m, stream).unwrap();
                nv.launch_dsv41_post_swiglu_pre(d_gt, d_up, d_w2i, d.d_w1_svh, d.d_w3_svh, d.d_w2_suh, inter as u32, d.run_m, swiglu_limit, stream).unwrap();
                nv.launch_exl3_mul1_w2_had128_scatter_tc(d.d_w2_tr, d_w2i, d.d_w2_svh, d_sub_w2fused, inter as u32, dim as u32, d.packed2, d.run_m, 1, d.slots_u32, d.w, stream).unwrap();
            }
        }
        nv.drv.record_event_on_stream(ev1, stream).unwrap();
        nv.drv.sync_event(ev1).unwrap();
        let seq_us = (nv.drv.elapsed_ms(ev0, ev1).unwrap() as f64) * 1000.0 / (iters as f64);
        eprintln!(
            "[REAL 748B 16-EXPERT SPEED] {:.1} MB trellis (rows={row_off}): seq_w2f={seq_us:.1} us ({:.1} GB/s) | grp_5step={grp_us:.1} us ({:.1} GB/s, {:.2}x)",
            total_tr_bytes as f64 / 1e6,
            total_tr_bytes as f64 / (seq_us * 1e3),
            total_tr_bytes as f64 / (grp_us * 1e3),
            seq_us / grp_us,
        );
        // Per-kernel breakdown of the 5 grouped kernels!
        {
            let mut pdesc = d_desc;
            let mut px = d_x;
            let mut px1 = d_g_xr1;
            let mut px2 = d_g_xr2;
            let mut pg = d_g_gt;
            let mut pu = d_g_up;
            let mut pw2i = d_g_w2i;
            let mut pyr = d_g_yr;
            let mut psy = d_sub_grouped;
            let mut pdc = (dim / 128) as u32;
            let mut pic = (inter / 128) as u32;
            let mut pkb = (dim / 16) as u32;
            let mut pni = (inter / 16) as u32;
            let mut pnd = (dim / 16) as u32;
            let mut plim = swiglu_limit;
            let mut pne = n_exp as u32;
            let mut a1: [*mut std::ffi::c_void; 5] = [&mut pdesc as *mut _ as *mut _, &mut px as *mut _ as *mut _, &mut px1 as *mut _ as *mut _, &mut px2 as *mut _ as *mut _, &mut pdc as *mut _ as *mut _];
            let mut a2: [*mut std::ffi::c_void; 7] = [&mut pdesc as *mut _ as *mut _, &mut px1 as *mut _ as *mut _, &mut px2 as *mut _ as *mut _, &mut pg as *mut _ as *mut _, &mut pu as *mut _ as *mut _, &mut pkb as *mut _ as *mut _, &mut pni as *mut _ as *mut _];
            let mut a3: [*mut std::ffi::c_void; 6] = [&mut pdesc as *mut _ as *mut _, &mut pg as *mut _ as *mut _, &mut pu as *mut _ as *mut _, &mut pw2i as *mut _ as *mut _, &mut pic as *mut _ as *mut _, &mut plim as *mut _ as *mut _];
            let mut a4: [*mut std::ffi::c_void; 5] = [&mut pdesc as *mut _ as *mut _, &mut pw2i as *mut _ as *mut _, &mut pyr as *mut _ as *mut _, &mut pni as *mut _ as *mut _, &mut pnd as *mut _ as *mut _];
            let mut a5: [*mut std::ffi::c_void; 5] = [&mut pdesc as *mut _ as *mut _, &mut pyr as *mut _ as *mut _, &mut psy as *mut _ as *mut _, &mut pdc as *mut _ as *mut _, &mut pne as *mut _ as *mut _];
            let time_k = |mut f: Box<dyn FnMut()>| -> f64 {
                nv.drv.record_event_on_stream(ev0, stream).unwrap();
                for _ in 0..iters { f(); }
                nv.drv.record_event_on_stream(ev1, stream).unwrap();
                nv.drv.sync_event(ev1).unwrap();
                (nv.drv.elapsed_ms(ev0, ev1).unwrap() as f64) * 1000.0 / (iters as f64)
            };
            let t1 = time_k(Box::new(|| unsafe { nv.drv.launch_3d_on_stream(nv.fn_exl3_had128_gather_pre2_grouped, pdc, bm as u32, pne, 32, stream, &mut a1).unwrap(); }));
            let t2 = time_k(Box::new(|| unsafe { nv.drv.launch_3d_on_stream(nv.fn_exl3_mul1_dual_tc_8nb_grouped, pni / 8, 2, pne, 256, stream, &mut a2).unwrap(); }));
            let t3 = time_k(Box::new(|| unsafe { nv.drv.launch_3d_on_stream(nv.fn_dsv41_post_swiglu_pre_grouped, pic, bm as u32, pne, 32, stream, &mut a3).unwrap(); }));
            let t4 = time_k(Box::new(|| unsafe { nv.drv.launch_3d_on_stream(nv.fn_exl3_mul1_tc_8nb_grouped, pnd / 8, 1, pne, 256, stream, &mut a4).unwrap(); }));
            let t5 = time_k(Box::new(|| unsafe { nv.drv.launch_2d_on_stream(nv.fn_exl3_had128_scatter_accum_grouped, pdc, bm as u32, 32, stream, &mut a5).unwrap(); }));
            let w13_mb = (total_tr_bytes as f64 * 2.0 / 3.0) / 1e6;
            let w2_mb = (total_tr_bytes as f64 / 3.0) / 1e6;
            eprintln!(
                "[5-STEP 8NB BREAKDOWN] #44_pre2={t1:.1}us | #49_w1w3_8nb={t2:.1}us ({:.1} GB/s) | #46_swiglu={t3:.1}us | #50_w2_8nb={t4:.1}us ({:.1} GB/s) | #48_accum={t5:.1}us | sum={:.1}us",
                w13_mb / (t2 * 1e-3),
                w2_mb / (t4 * 1e-3),
                t1 + t2 + t3 + t4 + t5
            );
            // Also time MQA sparse attention (`M=6, nh=64, hd=512, win=512, comp=512`) and Triple Q8 Router (`3x384x5120`)!
            let d_q_mqa = nv.drv.alloc(bm * 64 * 512 * 4).unwrap();
            let d_ring_mqa = nv.drv.alloc(512 * 512 * 4).unwrap();
            let d_comp_mqa = nv.drv.alloc(512 * 512 * 4).unwrap();
            let iota: Vec<i32> = (0..512).collect();
            let d_cidx_mqa = nv.drv.upload(&iota).unwrap();
            let d_sink_mqa = nv.drv.alloc(64 * 4).unwrap();
            let d_out_mqa = nv.drv.alloc(bm * 64 * 512 * 4).unwrap();
            let d_cos_mqa = nv.drv.alloc(2048 * 32 * 4).unwrap();
            let d_sin_mqa = nv.drv.alloc(2048 * 32 * 4).unwrap();
            let n_comp_arr = [512usize; 8];
            let n_comp_0 = [0usize; 8];
            let t_mqa = time_k(Box::new(|| {
                nv.launch_dsv41_mqa_attn_batch_fused(
                    d_q_mqa, d_ring_mqa, d_comp_mqa, d_cidx_mqa, d_sink_mqa, d_out_mqa,
                    600, 512, 512, 0, &n_comp_arr, bm as u32, 64, 512, 1, d_cos_mqa, d_sin_mqa, 0, 0, stream,
                ).unwrap();
            }));
            let t_mqa_128 = time_k(Box::new(|| {
                nv.launch_dsv41_mqa_attn_batch_fused(
                    d_q_mqa, d_ring_mqa, d_comp_mqa, d_cidx_mqa, d_sink_mqa, d_out_mqa,
                    128, 512, 512, 0, &n_comp_0, bm as u32, 64, 512, 1, d_cos_mqa, d_sin_mqa, 0, 0, stream,
                ).unwrap();
            }));
            // TRUE COLD DRAM Benchmark of `wo_b` (8192->5120, 5-bpw = 80 u16, 26.214 MB x 4 = 104.9 MB > L2!):
            // Compares #33 (320 CTA, 1-nb), #53 (80 CTA, 4-nb 100% cache-line), and #38 (40 CTA, 8-nb) + exact parity!
            let wob_bytes = 512usize * 320 * 80 * 2; // 26,214,400 B (exact DeepSeek-V4.1 wo_b!)
            let d_wob_ring: Vec<u64> = (0..4).map(|_| nv.drv.alloc(wob_bytes).unwrap()).collect();
            let d_wob_x = nv.drv.alloc(bm * 8192 * 4).unwrap();
            let d_wob_svh = nv.drv.alloc(5120 * 2).unwrap();
            let d_wob_y0 = nv.drv.alloc(bm * 5120 * 4).unwrap();
            let d_wob_y1 = nv.drv.alloc(8 * bm * 5120 * 4).unwrap();
            // Fill ring[0] + x with deterministic data for strict #53_sk8 vs #33 parity check!
            let h_tr: Vec<u16> = (0..65536).map(|i| ((i * 2654435761usize) >> 16) as u16).collect();
            for off in (0..wob_bytes).step_by(h_tr.len() * 2) {
                let len = (wob_bytes - off).min(h_tr.len() * 2);
                unsafe { nv.drv.upload_async_raw(d_wob_ring[0] + off as u64, h_tr.as_ptr() as *const _, len, stream) }.unwrap();
            }
            let h_wx: Vec<f32> = (0..bm * 8192).map(|i| ((i as f32) * 0.013).sin() * 0.4).collect();
            unsafe { nv.drv.upload_async_raw(d_wob_x, h_wx.as_ptr() as *const _, h_wx.len() * 4, stream) }.unwrap();
            let run_4nb_sk = |p: u64, dst: u64, sk: u32| {
                let mut pt = p;
                let mut px_l = d_wob_x; let mut py_l = dst;
                let (mut k_l, mut n_l, mut pp_l, mut m_l) = (512u32, 320u32, 80u32, bm as u32);
                let mut a: [*mut std::ffi::c_void; 7] = [
                    &mut pt as *mut _ as *mut _, &mut px_l as *mut _ as *mut _, &mut py_l as *mut _ as *mut _,
                    &mut k_l as *mut _ as *mut _, &mut n_l as *mut _ as *mut _, &mut pp_l as *mut _ as *mut _, &mut m_l as *mut _ as *mut _,
                ];
                unsafe {
                    nv.drv.launch_2d_on_stream(nv.fn_exl3_mul1_tc_4nb, 80, sk, 128, stream, &mut a).unwrap();
                    if sk > 1 {
                        let mut pbuf = dst; let mut pne = (bm * 5120) as u32; let mut psk = sk;
                        let mut ra: [*mut std::ffi::c_void; 3] = [
                            &mut pbuf as *mut _ as *mut _, &mut pne as *mut _ as *mut _, &mut psk as *mut _ as *mut _,
                        ];
                        nv.drv.launch_on_stream(nv.fn_reduce_splitk_inplace, (pne / 4 + 255) / 256, 256, stream, &mut ra).unwrap();
                    }
                }
            };
            {
                let mut pt0 = d_wob_ring[0]; let mut px = d_wob_x; let mut py0 = d_wob_y0;
                let (mut pk, mut pn, mut pp, mut pbm) = (512u32, 320u32, 80u32, bm as u32);
                let mut a33: [*mut std::ffi::c_void; 7] = [
                    &mut pt0 as *mut _ as *mut _, &mut px as *mut _ as *mut _, &mut py0 as *mut _ as *mut _,
                    &mut pk as *mut _ as *mut _, &mut pn as *mut _ as *mut _, &mut pp as *mut _ as *mut _, &mut pbm as *mut _ as *mut _,
                ];
                unsafe { nv.drv.launch_on_stream(nv.fn_exl3_mul1_tc_int, 320, 256, stream, &mut a33).unwrap(); }
            }
            run_4nb_sk(d_wob_ring[0], d_wob_y1, 8);
            nv.drv.sync_stream(stream).unwrap();
            let (mut v0, mut v1) = (vec![0.0f32; bm * 5120], vec![0.0f32; bm * 5120]);
            nv.drv.download(d_wob_y0, &mut v0).unwrap();
            nv.drv.download(d_wob_y1, &mut v1).unwrap();
            let amax53 = v0.iter().map(|a| a.abs()).fold(0.0f32, f32::max);
            let diff53 = v0.iter().zip(v1.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
            assert!(diff53 < 2e-3, "#53_sk8 parity failed vs #33: diff={diff53:e} amax={amax53:.2}");

            let time_cold4 = |launch_one: Box<dyn Fn(u64)>| -> f64 {
                for &p in &d_wob_ring { launch_one(p); }
                nv.drv.sync_stream(stream).unwrap();
                let iters = 8usize;
                nv.drv.record_event_on_stream(ev0, stream).unwrap();
                for _ in 0..iters { for &p in &d_wob_ring { launch_one(p); } }
                nv.drv.record_event_on_stream(ev1, stream).unwrap();
                nv.drv.sync_event(ev1).unwrap();
                (nv.drv.elapsed_ms(ev0, ev1).unwrap() as f64) * 1000.0 / ((iters * 4) as f64)
            };
            let t_wob_33 = time_cold4(Box::new(|p| {
                let mut pt = p;
                let mut px_l = d_wob_x; let mut py_l = d_wob_y0;
                let (mut k_l, mut n_l, mut pp_l, mut m_l) = (512u32, 320u32, 80u32, bm as u32);
                let mut a: [*mut std::ffi::c_void; 7] = [
                    &mut pt as *mut _ as *mut _, &mut px_l as *mut _ as *mut _, &mut py_l as *mut _ as *mut _,
                    &mut k_l as *mut _ as *mut _, &mut n_l as *mut _ as *mut _, &mut pp_l as *mut _ as *mut _, &mut m_l as *mut _ as *mut _,
                ];
                unsafe { nv.drv.launch_on_stream(nv.fn_exl3_mul1_tc_int, 320, 256, stream, &mut a).unwrap(); }
            }));
            let t_wob_sk4 = time_cold4(Box::new(|p| run_4nb_sk(p, d_wob_y1, 4)));
            let t_wob_sk8 = time_cold4(Box::new(|p| run_4nb_sk(p, d_wob_y1, 8)));
            let t_wob_38 = time_cold4(Box::new(|p| {
                nv.launch_exl3_mul1_w2_had128_scatter_tc(p, d_wob_x, d_wob_svh, d_wob_y0, 8192, 5120, 80, bm as u32, 0, 0, [1.0; 8], stream).unwrap();
            }));
            for p in d_wob_ring { nv.drv.free(p); }
            for p in [d_wob_x, d_wob_svh, d_wob_y0, d_wob_y1] { nv.drv.free(p); }
            let d_gw = nv.drv.alloc(384 * dim).unwrap();
            let d_gs = nv.drv.alloc(384 * 4).unwrap();
            let d_r0 = nv.drv.alloc(bm * 384 * 4).unwrap();
            let d_r1 = nv.drv.alloc(bm * 384 * 4).unwrap();
            let d_r2 = nv.drv.alloc(bm * 384 * 4).unwrap();
            let t_r3 = time_k(Box::new(|| {
                nv.launch_q8_triple_gemm_batch_stream(d_gw, d_gs, d_gw, d_gs, d_gw, d_gs, d_x, d_r0, d_r1, d_r2, 384, dim as u32, bm as u32, stream).unwrap();
            }));
            let t_r1 = time_k(Box::new(|| {
                nv.launch_q8_gemm_batch_stream(d_gw, d_gs, d_x, d_r0, 384, dim as u32, bm as u32, stream).unwrap();
            }));
            eprintln!(
                "[COLD 105MB wo_b 5bpw @ M=6] diff_sk8={diff53:e} (amax={amax53:.1}) | #33(320cta)={t_wob_33:.1}us ({:.1} GB/s) | #53_sk4={t_wob_sk4:.1}us ({:.1} GB/s) | #53_sk8={t_wob_sk8:.1}us ({:.1} GB/s) | #38(40cta)={t_wob_38:.1}us ({:.1} GB/s)",
                26.2144 / (t_wob_33 * 1e-3),
                26.2144 / (t_wob_sk4 * 1e-3),
                26.2144 / (t_wob_sk8 * 1e-3),
                26.2144 / (t_wob_38 * 1e-3),
            );
            // Also profile COLD 5-bpw `wq_b` (2048->32768, 41.94 MB x 3 = 125.8 MB), `wo_a` (8x 4096->1024, 20.97 MB x 4),
            // and `shared_w1w3` (2x 5120->2048, 13.11 MB x 4)!
            {
                let wqb_bytes = 128usize * 2048 * 80 * 2; // 41,943,040 B (exact DeepSeek-V4.1 wq_b!)
                let d_wqb_r: Vec<u64> = (0..3).map(|_| nv.drv.alloc(wqb_bytes).unwrap()).collect();
                let d_wqb_x = nv.drv.alloc(bm * 2048 * 4).unwrap();
                let d_wqb_svh = nv.drv.alloc(32768 * 2).unwrap();
                let d_wqb_y = nv.drv.alloc(2 * bm * 32768 * 4).unwrap();
                let time_r3 = |f: Box<dyn Fn(u64)>| -> f64 {
                    for &p in &d_wqb_r { f(p); }
                    nv.drv.sync_stream(stream).unwrap();
                    let it = 6usize;
                    nv.drv.record_event_on_stream(ev0, stream).unwrap();
                    for _ in 0..it { for &p in &d_wqb_r { f(p); } }
                    nv.drv.record_event_on_stream(ev1, stream).unwrap();
                    nv.drv.sync_event(ev1).unwrap();
                    (nv.drv.elapsed_ms(ev0, ev1).unwrap() as f64) * 1000.0 / ((it * 3) as f64)
                };
                let t_wqb_38 = time_r3(Box::new(|p| {
                    nv.launch_exl3_mul1_w2_had128_scatter_tc(p, d_wqb_x, d_wqb_svh, d_wqb_y, 2048, 32768, 80, bm as u32, 0, 0, [1.0; 8], stream).unwrap();
                }));
                let t_wqb_53 = time_r3(Box::new(|p| {
                    nv.launch_exl3_mul1_gemm_4nb_splitk_stream(p, d_wqb_x, d_wqb_y, 2048, 32768, 80, bm as u32, 2, stream).unwrap();
                }));
                let t_wqb_33 = time_r3(Box::new(|p| {
                    nv.launch_exl3_mul1_gemm_only_stream(p, d_wqb_x, d_wqb_y, 2048, 32768, 80, bm as u32, stream).unwrap();
                }));
                for p in d_wqb_r { nv.drv.free(p); }
                for p in [d_wqb_x, d_wqb_svh, d_wqb_y] { nv.drv.free(p); }

                // `wo_a` (8 groups x 4096->1024, 5-bpw = 20.97 MB x 4)
                let woa_bytes = 8usize * 256 * 64 * 80 * 2; // 20,971,520 B
                let d_woa_r: Vec<u64> = (0..4).map(|_| nv.drv.alloc(woa_bytes).unwrap()).collect();
                let slice_sz = (256 * 64 * 80 * 2) as u64;
                let meta_h: Vec<u64> = (0..8).flat_map(|g| [(g as u64) * slice_sz, 80u64]).collect();
                let d_woa_meta = nv.drv.upload(&meta_h).unwrap();
                let d_woa_x = nv.drv.alloc(8 * bm * 4096 * 4).unwrap();
                let d_woa_y = nv.drv.alloc(8 * bm * 1024 * 4).unwrap();
                let time_r4 = |f: Box<dyn Fn(u64)>| -> f64 {
                    for &p in &d_woa_r { f(p); }
                    nv.drv.sync_stream(stream).unwrap();
                    let it = 8usize;
                    nv.drv.record_event_on_stream(ev0, stream).unwrap();
                    for _ in 0..it { for &p in &d_woa_r { f(p); } }
                    nv.drv.record_event_on_stream(ev1, stream).unwrap();
                    nv.drv.sync_event(ev1).unwrap();
                    (nv.drv.elapsed_ms(ev0, ev1).unwrap() as f64) * 1000.0 / ((it * 4) as f64)
                };
                let t_woa_30 = time_r4(Box::new(|p| {
                    nv.launch_exl3_mul1_grouped_gemm_tc_int(p, d_woa_meta, d_woa_x, d_woa_y, 8, 4096, 1024, bm as u32, stream).unwrap();
                }));
                for p in d_woa_r { nv.drv.free(p); }
                for p in [d_woa_meta, d_woa_x, d_woa_y] { nv.drv.free(p); }

                // `shared_w1w3` (2 x 5120->2048, 5-bpw = 13.11 MB x 4)
                let sh_bytes = 320usize * 128 * 80 * 2; // 6,553,600 B each, 13.107 MB pair
                let d_sh_r: Vec<u64> = (0..4).map(|_| nv.drv.alloc(2 * sh_bytes).unwrap()).collect();
                let d_sh_y0 = nv.drv.alloc(4 * bm * 2048 * 4).unwrap();
                let d_sh_y1 = nv.drv.alloc(4 * bm * 2048 * 4).unwrap();
                let time_sh4 = |f: Box<dyn Fn(u64)>| -> f64 {
                    for &p in &d_sh_r { f(p); }
                    nv.drv.sync_stream(stream).unwrap();
                    let it = 8usize;
                    nv.drv.record_event_on_stream(ev0, stream).unwrap();
                    for _ in 0..it { for &p in &d_sh_r { f(p); } }
                    nv.drv.record_event_on_stream(ev1, stream).unwrap();
                    nv.drv.sync_event(ev1).unwrap();
                    (nv.drv.elapsed_ms(ev0, ev1).unwrap() as f64) * 1000.0 / ((it * 4) as f64)
                };
                let t_sh_36 = time_sh4(Box::new(|p| {
                    nv.launch_exl3_mul1_dual_gemm_tc_int(p, p + sh_bytes as u64, d_x, d_x, d_sh_y0, d_sh_y1, 5120, 2048, 2048, 80, 80, bm as u32, stream).unwrap();
                }));
                let t_sh_53 = time_sh4(Box::new(|p| {
                    nv.launch_exl3_mul1_gemm_4nb_splitk_stream(p, d_x, d_sh_y0, 5120, 2048, 80, bm as u32, 4, stream).unwrap();
                    nv.launch_exl3_mul1_gemm_4nb_splitk_stream(p + sh_bytes as u64, d_x, d_sh_y1, 5120, 2048, 80, bm as u32, 4, stream).unwrap();
                }));
                for p in d_sh_r { nv.drv.free(p); }
                for p in [d_sh_y0, d_sh_y1] { nv.drv.free(p); }

                eprintln!(
                    "[COLD DENSE 5bpw @ M=6] wq_b(41.9MB): #38={t_wqb_38:.1}us ({:.1}GB/s) #53_sk2={t_wqb_53:.1}us ({:.1}GB/s) #33={t_wqb_33:.1}us ({:.1}GB/s) | wo_a(21.0MB): #30={t_woa_30:.1}us ({:.1}GB/s) | sh_w1w3(13.1MB): #36={t_sh_36:.1}us ({:.1}GB/s) 2x#53_sk4={t_sh_53:.1}us ({:.1}GB/s)",
                    41.94304 / (t_wqb_38 * 1e-3),
                    41.94304 / (t_wqb_53 * 1e-3),
                    41.94304 / (t_wqb_33 * 1e-3),
                    20.97152 / (t_woa_30 * 1e-3),
                    13.1072 / (t_sh_36 * 1e-3),
                    13.1072 / (t_sh_53 * 1e-3),
                );
            }
            eprintln!(
                "[DENSE KERNELS @ M=6] mqa(512+512)={t_mqa:.1}us | mqa(128+0)={t_mqa_128:.1}us | triple_router={t_r3:.1}us | single_router={t_r1:.1}us"
            );
            for p in [d_q_mqa, d_ring_mqa, d_comp_mqa, d_cidx_mqa, d_sink_mqa, d_out_mqa, d_cos_mqa, d_sin_mqa, d_gw, d_gs, d_r0, d_r1, d_r2] {
                nv.drv.free(p);
            }
        }
        nv.drv.destroy_event(ev0);
        nv.drv.destroy_event(ev1);

        for (p, _, _) in blobs {
            nv.drv.free(p);
        }
        for p in [d_x, d_sub_unfused, d_sub_w2fused, d_sub_grouped, d_xr1, d_xr2, d_gt, d_up, d_w2i, d_yr, d_desc, d_alias] {
            nv.drv.free(p);
        }
        nv.drv.destroy_stream(stream);
    }
}
