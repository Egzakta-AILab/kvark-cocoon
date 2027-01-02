//! **Kvark Cocoon Enterprise Server Engine for Official `DeepSeek-V4.1-Flash-1214`**
//! (`MXFP4 E2M1+UE8M0` experts + `FP8 E4M3 32x32 UE8M0` dense/attn/shared + `FP4 CSA2 KV 890 B/tok`
//! + pinned-DDR5 `Engram` + PCIe-only `EP=1/2/4/8` with **ZERO NVLink & ZERO NCCL** + batched
//! continuous serving `B=1..=256` + lossless batched `DSpark k=5`).
//!
//! Design goals:
//! - Exact bit-for-bit `0-ULP` invariance across batch sizes `M = 1..=256` and across PCIe-only
//!   expert parallelism `EP = 1, 2, 4, 8` (identical outputs for `B=1`, `B=256`, and `Rashomon-256`).
//! - Runs unmodified official Hugging Face `deepseek-ai/DeepSeek-V4.1-Flash-1214` SafeTensors shards
//!   directly with `< 25 s` cold boot on multi-core hosts (`DirectShardStore` parallel mmap/pread).
//! - Explicitly engineered for PCIe-only nodes (`8x RTX PRO 6000 Blackwell 96GB`, `1-2x H200`
//!   without NVLink bridges): ZERO NVLink P2P, ZERO NCCL, FP8-compressed `5,280 B/tok` dispatch,
//!   disjoint `(tok_m, slot_k)` combine, and async overlap of remote PCIe EP with Rank-0 Shared+MoE.

use crate::blocks::dsv41_dpep::{DpEpSubProfile, PcieAllToAllFabric, TboPipeExchangeState};
use crate::blocks::dsv41_pcie_ep::{
    run_local_ep_moe_rank_pinned, DpEpPinnedStage, ExpertResidencyPlan, LocalMxfp4ExpertStore,
    PcieEpTopology, PcieEpWorkerPool, EXPERT_OFF_W1_Q, EXPERT_OFF_W1_S, EXPERT_OFF_W2_Q,
    EXPERT_OFF_W2_S, EXPERT_OFF_W3_Q, EXPERT_OFF_W3_S,
};
use crate::dsv41::build_rope_tables;
use crate::olmoe::{GenParams, GenStats};
use crate::qwen4::BatchGenResult;
use crate::sampling::{GpuLogitsSampler, SampleSpec, SampledToken};
use cocoon_core::BackendError;
use cocoon_format::dsv41_mxfp4::{DSV41_COMPRESSED_KV_BYTES_PER_TOKEN, DSV41_MXFP4_EXPERT_BYTES};
use cocoon_format::exl3::{
    DeepSeekV41Config, DirectShardStore, EngramHasher, ShardTensorMeta,
    DSV41_ENGRAM_MULT_L1, DSV41_ENGRAM_MULT_L14,
};
use cocoon_nv::driver::{CuDevicePtr, CuEvent, CuGraphExec, CuStream, CudaDriver, PinnedHostBuf};
use cocoon_nv::dsv41_mxfp4_launch::{Dsv41BatchSlotDesc, Dsv41Fp4GatherDesc};
use cocoon_nv::ptx_dsv41_mxfp4::Dsv41Mxfp4ExpertTask;
use cocoon_nv::CocoonNvBackend;
use std::collections::HashMap;
use std::path::Path;
use std::sync::{Arc, Condvar, Mutex};
use std::time::Instant;

const DSV41_RING_SIZE: usize = 256;
const DSV41_MAX_BATCH_CAP: usize = 512;
const DSV41_MAX_PREFIX_ENTRIES: usize = 256;
const DSV41_KV_SRCS: [usize; 4] = [2, 8, 14, 20];
const DSV41_FP4_PK_ROW_BYTES: usize = 256; // 512 / 2
const DSV41_FP4_SC_ROW_BYTES: usize = 32;  // 512 / 16

#[inline]
fn align256(v: usize) -> usize {
    (v + 255) & !255
}

#[inline]
fn align4k(v: usize) -> usize {
    (v + 4095) & !4095
}

struct VramArena {
    slabs: Vec<(CuDevicePtr, usize, usize)>,
    chunk_bytes: usize,
    logical_bytes: usize,
}

impl VramArena {
    fn new(chunk_bytes: usize) -> Self {
        Self {
            slabs: Vec::new(),
            chunk_bytes: chunk_bytes.max(4 * 1024 * 1024),
            logical_bytes: 0,
        }
    }

    fn alloc(&mut self, drv: &CudaDriver, bytes: usize) -> Result<CuDevicePtr, BackendError> {
        let need = align256(bytes.max(16));
        for (base, used, cap) in &mut self.slabs {
            if *used + need <= *cap {
                let p = *base + *used as u64;
                *used += need;
                self.logical_bytes += need;
                return Ok(p);
            }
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

    fn upload<T>(&mut self, drv: &CudaDriver, data: &[T]) -> Result<CuDevicePtr, BackendError> {
        let bytes = std::mem::size_of_val(data);
        let p = self.alloc(drv, bytes)?;
        if bytes > 0 {
            drv.upload_into(p, data)?;
        }
        Ok(p)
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

/// GPU-resident `FP8 E4M3` weight with `32x32 UE8M0` block scales (`[n, k]` & `[n/32, k/32]`).
#[derive(Clone, Copy)]
struct Fp8LinearGpu {
    d_w: CuDevicePtr,
    d_s: CuDevicePtr,
    n: u32,
    k: u32,
}

impl Fp8LinearGpu {
    fn load(
        drv: &CudaDriver,
        arena: &mut VramArena,
        store: &DirectShardStore,
        prefix: &str,
    ) -> Result<Self, BackendError> {
        let w_name = format!("{prefix}.weight");
        let s_name = format!("{prefix}.scale");
        let (wm, wb) = store
            .read_raw(&w_name)
            .map_err(|e| BackendError::Shape(format!("{w_name}: {e}")))?;
        let (sm, sb) = store
            .read_raw(&s_name)
            .map_err(|e| BackendError::Shape(format!("{s_name}: {e}")))?;
        if wm.shape.len() != 2 || sm.shape.len() != 2 {
            return Err(BackendError::Shape(format!(
                "{prefix}: expected 2D weight & scale, got {:?} / {:?}",
                wm.shape, sm.shape
            )));
        }
        let d_w = arena.upload(drv, &wb)?;
        let d_s = arena.upload(drv, &sb)?;
        Ok(Self {
            d_w,
            d_s,
            n: wm.shape[0] as u32,
            k: wm.shape[1] as u32,
        })
    }

    /// Load a contiguous K-column shard `[n, k_start..k_start+k_len]` (`k_start % 32 == 0, k_len % 32 == 0`)
    /// directly from SafeTensors for Wave-7 row-parallel `TP = 2 / TP = 4` (`wo_b_tp`, `shared_w2_tp`).
    fn load_k_slice(
        drv: &CudaDriver,
        arena: &mut VramArena,
        store: &DirectShardStore,
        prefix: &str,
        k_start: usize,
        k_len: usize,
    ) -> Result<Self, BackendError> {
        let w_name = format!("{prefix}.weight");
        let s_name = format!("{prefix}.scale");
        let (wm, wb) = store
            .read_raw(&w_name)
            .map_err(|e| BackendError::Shape(format!("{w_name}: {e}")))?;
        let (sm, sb) = store
            .read_raw(&s_name)
            .map_err(|e| BackendError::Shape(format!("{s_name}: {e}")))?;
        let n = wm.shape[0];
        let k = wm.shape[1];
        let sn = sm.shape[0];
        let sk = sm.shape[1];
        if k_start % 32 != 0 || k_len % 32 != 0 || k_start + k_len > k {
            return Err(BackendError::Shape(format!(
                "{prefix}: invalid K slice [{k_start}..+{k_len}] for shape [{n}, {k}]"
            )));
        }
        let mut sub_w = vec![0u8; n * k_len];
        for r in 0..n {
            sub_w[r * k_len..(r + 1) * k_len]
                .copy_from_slice(&wb[r * k + k_start..r * k + k_start + k_len]);
        }
        let sk_start = k_start / 32;
        let sk_len = k_len / 32;
        let mut sub_s = vec![0u8; sn * sk_len];
        for r in 0..sn {
            sub_s[r * sk_len..(r + 1) * sk_len]
                .copy_from_slice(&sb[r * sk + sk_start..r * sk + sk_start + sk_len]);
        }
        let d_w = arena.upload(drv, &sub_w)?;
        let d_s = arena.upload(drv, &sub_s)?;
        Ok(Self {
            d_w,
            d_s,
            n: n as u32,
            k: k_len as u32,
        })
    }

    /// Zero-copy N-row view `[n_start..n_start+n_len, k]` (`n_start % 32 == 0`) for column-parallel TP.
    #[inline]
    fn slice_n(&self, n_start: u32, n_len: u32) -> Self {
        debug_assert!(n_start % 32 == 0 && n_start + n_len <= self.n);
        Self {
            d_w: self.d_w + (n_start as u64) * (self.k as u64),
            d_s: self.d_s + ((n_start / 32) as u64) * ((self.k / 32) as u64),
            n: n_len,
            k: self.k,
        }
    }
}

/// GPU-resident `BF16` linear weight `[n, k]` stored directly as raw u16 bits.
#[derive(Clone, Copy)]
struct Bf16LinearGpu {
    d_w: CuDevicePtr,
    n: u32,
    k: u32,
}

impl Bf16LinearGpu {
    fn load(
        drv: &CudaDriver,
        arena: &mut VramArena,
        store: &DirectShardStore,
        name: &str,
    ) -> Result<Self, BackendError> {
        let (m, bytes) = store
            .read_raw(name)
            .map_err(|e| BackendError::Shape(format!("{name}: {e}")))?;
        if m.shape.len() != 2 {
            return Err(BackendError::Shape(format!("{name}: expected 2D BF16, got {:?}", m.shape)));
        }
        let d_w = arena.upload(drv, &bytes)?;
        Ok(Self {
            d_w,
            n: m.shape[0] as u32,
            k: m.shape[1] as u32,
        })
    }

    /// Zero-copy N-row view `[n_start..n_start+n_len, k]` for vocab-sharded TP LM-Head.
    #[inline]
    fn slice_n(&self, n_start: u32, n_len: u32) -> Self {
        debug_assert!(n_start + n_len <= self.n);
        Self {
            d_w: self.d_w + (n_start as u64) * (self.k as u64) * 2,
            n: n_len,
            k: self.k,
        }
    }
}

fn load_bf16_vec_gpu(
    drv: &CudaDriver,
    arena: &mut VramArena,
    store: &DirectShardStore,
    name: &str,
) -> Result<CuDevicePtr, BackendError> {
    let (_, bytes) = store
        .read_raw(name)
        .map_err(|e| BackendError::Shape(format!("{name}: {e}")))?;
    arena.upload(drv, &bytes)
}

fn load_f32_vec_gpu(
    drv: &CudaDriver,
    arena: &mut VramArena,
    store: &DirectShardStore,
    name: &str,
) -> Result<CuDevicePtr, BackendError> {
    let (_, v) = store
        .read_as_f32(name)
        .map_err(|e| BackendError::Shape(format!("{name}: {e}")))?;
    arena.upload(drv, &v)
}

fn load_hc_sb_gpu(
    drv: &CudaDriver,
    arena: &mut VramArena,
    store: &DirectShardStore,
    scale_name: &str,
    base_name: &str,
) -> Result<CuDevicePtr, BackendError> {
    let (_, sc) = store
        .read_as_f32(scale_name)
        .map_err(|e| BackendError::Shape(format!("{scale_name}: {e}")))?;
    let (_, bs) = store
        .read_as_f32(base_name)
        .map_err(|e| BackendError::Shape(format!("{base_name}: {e}")))?;
    let mut sb = Vec::with_capacity(sc.len() + bs.len());
    sb.extend_from_slice(&sc);
    sb.extend_from_slice(&bs);
    arena.upload(drv, &sb)
}

/// Copy one routed MXFP4 expert's 6 checkpoint tensors into a contiguous 18,800,640-byte slice.
fn read_mxfp4_expert_into(
    store: &DirectShardStore,
    prefix: &str,
    layer: usize,
    expert_id: usize,
    dst: &mut [u8],
) -> Result<(), BackendError> {
    debug_assert_eq!(dst.len(), DSV41_MXFP4_EXPERT_BYTES);
    let specs: [(&str, usize, usize); 6] = [
        ("w1.weight", EXPERT_OFF_W1_Q, 2304 * 2560),
        ("w1.scale",  EXPERT_OFF_W1_S, 2304 * 160),
        ("w3.weight", EXPERT_OFF_W3_Q, 2304 * 2560),
        ("w3.scale",  EXPERT_OFF_W3_S, 2304 * 160),
        ("w2.weight", EXPERT_OFF_W2_Q, 5120 * 1152),
        ("w2.scale",  EXPERT_OFF_W2_S, 5120 * 72),
    ];
    for &(sfx, off, len) in &specs {
        let key = format!("{prefix}.{layer}.ffn.experts.{expert_id}.{sfx}");
        let meta = store
            .meta(&key)
            .map_err(|e| BackendError::Shape(format!("missing expert tensor {key}: {e}")))?;
        if meta.byte_len != len {
            return Err(BackendError::Shape(format!(
                "{key}: expected {len} bytes, got {}",
                meta.byte_len
            )));
        }
        let slice = &mut dst[off..off + len];
        if !store.mmap_copy_at(meta.shard_idx, meta.file_offset, slice) {
            store
                .read_meta_into(meta, slice)
                .map_err(|e| BackendError::Shape(format!("read {key}: {e}")))?;
        }
    }
    Ok(())
}

/// Load a rank's owned routed MXFP4 experts (cyclic `e % world == rank` or contiguous `e_lo..e_hi`)
/// across all `n_layers` into `LocalMxfp4ExpertStore` using multi-threaded parallel shard reads.
#[allow(clippy::too_many_arguments)]
fn load_rank_mxfp4_experts(
    nv: &CocoonNvBackend,
    store: &Arc<DirectShardStore>,
    prefix: &str,
    n_layers: usize,
    total_experts: usize,
    rank: usize,
    world: usize,
    cyclic: bool,
    snake_owner: Option<Arc<Vec<[u8; 384]>>>,
    snake_local: Option<Arc<Vec<[u16; 384]>>>,
    snake_global: Option<Arc<Vec<Vec<u16>>>>,
    vram_per_layer: usize,
    dma_ring_slots: usize,
    eplb_extra_per_layer: usize,
    fp8_e4m3_experts: bool,
) -> Result<LocalMxfp4ExpertStore, BackendError> {
    let e_lo = (rank * total_experts) / world;
    let e_hi = ((rank + 1) * total_experts) / world;
    let local_n = e_hi - e_lo;
    let vram_n = vram_per_layer.min(local_n);
    let host_n = local_n.saturating_sub(vram_n);
    let plan = ExpertResidencyPlan {
        local_experts_per_layer: local_n,
        vram_experts_per_layer: vram_n,
        host_experts_per_layer: host_n,
        vram_expert_bytes_total: vram_n * n_layers * DSV41_MXFP4_EXPERT_BYTES,
        host_expert_bytes_total: host_n * n_layers * DSV41_MXFP4_EXPERT_BYTES,
        dma_ring_slots,
    };
    let mut estore = LocalMxfp4ExpertStore::alloc_with_extra_fp8(
        &nv.drv,
        rank,
        e_lo,
        n_layers,
        plan,
        eplb_extra_per_layer,
        fp8_e4m3_experts,
    )?
    .with_partition(world, cyclic)
    .with_snake_tables(snake_owner, snake_local);

    let n_threads = std::thread::available_parallelism()
        .map(|n| n.get().min(32))
        .unwrap_or(8)
        .max(1);
    let prefix_s = prefix.to_string();

    let mut vram_stage = vec![0u8; vram_n * DSV41_MXFP4_EXPERT_BYTES];
    let (d_mxfp4_tmp, upk_stream) = if estore.fp8_e4m3_experts && vram_n > 0 {
        let d_tmp = nv.drv.alloc(vram_n * DSV41_MXFP4_EXPERT_BYTES)?;
        let st = nv.drv.create_stream()?;
        (d_tmp, Some(st))
    } else {
        (0u64, None)
    };
    let load_res = (|| -> Result<(), BackendError> {
    for l in 0..n_layers {
        let snake_l_ref = snake_global.as_ref().and_then(|g| g.get(l));
        if vram_n > 0 {
            let chunk = vram_n.div_ceil(n_threads);
            std::thread::scope(|s| -> Result<(), BackendError> {
                let mut handles = Vec::new();
                for (ti, slice_mut) in vram_stage
                    .chunks_mut(chunk * DSV41_MXFP4_EXPERT_BYTES)
                    .enumerate()
                {
                    let start_le = ti * chunk;
                    let cnt = slice_mut.len() / DSV41_MXFP4_EXPERT_BYTES;
                    let st = Arc::clone(store);
                    let pfx = prefix_s.as_str();
                    let s_l = snake_l_ref;
                    handles.push(s.spawn(move || -> Result<(), BackendError> {
                        for k in 0..cnt {
                            let le = start_le + k;
                            let ge = if let Some(gl) = s_l {
                                gl[rank * local_n + le] as usize
                            } else if cyclic && world > 1 {
                                let rem = (rank + world - ((l * 3) % world)) % world;
                                le * world + rem
                            } else {
                                e_lo + le
                            };
                            let dst = &mut slice_mut
                                [k * DSV41_MXFP4_EXPERT_BYTES..(k + 1) * DSV41_MXFP4_EXPERT_BYTES];
                            read_mxfp4_expert_into(&st, pfx, l, ge, dst)?;
                        }
                        Ok(())
                    }));
                }
                for h in handles {
                    h.join().map_err(|_| BackendError::Unavailable("expert loader panic".into()))??;
                }
                Ok(())
            })?;
            if let Some(ust) = upk_stream {
                nv.drv.upload_into(d_mxfp4_tmp, &vram_stage)?;
                for k in 0..vram_n {
                    let src_k = d_mxfp4_tmp + (k * DSV41_MXFP4_EXPERT_BYTES) as u64;
                    let dst_k = estore.slot_device_ptr(l, k);
                    nv.launch_dsv41_unpack_mxfp4_expert_blob_to_e4m3(src_k, dst_k, ust)?;
                }
                nv.drv.sync_stream(ust)?;
            } else {
                nv.drv.upload_into(estore.vram_slabs[l], &vram_stage)?;
            }
        }

        if let Some(ref mut hslab) = estore.host_slabs[l] {
            let cold_n = local_n - vram_n;
            let chunk = cold_n.div_ceil(n_threads);
            let raw_slice = hslab.as_mut_slice();
            std::thread::scope(|s| -> Result<(), BackendError> {
                let mut handles = Vec::new();
                for (ti, slice_mut) in raw_slice
                    .chunks_mut(chunk * DSV41_MXFP4_EXPERT_BYTES)
                    .enumerate()
                {
                    let start_c = ti * chunk;
                    let cnt = slice_mut.len() / DSV41_MXFP4_EXPERT_BYTES;
                    let st = Arc::clone(store);
                    let pfx = prefix_s.as_str();
                    let s_l = snake_l_ref;
                    handles.push(s.spawn(move || -> Result<(), BackendError> {
                        for k in 0..cnt {
                            let le = vram_n + start_c + k;
                            let ge = if let Some(gl) = s_l {
                                gl[rank * local_n + le] as usize
                            } else if cyclic && world > 1 {
                                let rem = (rank + world - ((l * 3) % world)) % world;
                                le * world + rem
                            } else {
                                e_lo + le
                            };
                            let dst = &mut slice_mut
                                [k * DSV41_MXFP4_EXPERT_BYTES..(k + 1) * DSV41_MXFP4_EXPERT_BYTES];
                            read_mxfp4_expert_into(&st, pfx, l, ge, dst)?;
                        }
                        Ok(())
                    }));
                }
                for h in handles {
                    h.join().map_err(|_| BackendError::Unavailable("cold loader panic".into()))??;
                }
                Ok(())
            })?;
        }
    }
    Ok(())
    })();
    if let Some(ust) = upk_stream {
        nv.drv.destroy_stream(ust);
    }
    if d_mxfp4_tmp != 0 {
        nv.drv.free(d_mxfp4_tmp);
    }
    load_res?;
    Ok(estore)
}

struct Mxfp4LayerWeights {
    ratio: usize,
    kv_src_idx: Option<usize>,
    is_idx_src: bool,
    d_attn_norm: CuDevicePtr,
    d_ffn_norm: CuDevicePtr,
    d_q_norm: CuDevicePtr,
    d_kv_norm: CuDevicePtr,
    d_attn_sink: CuDevicePtr,
    d_hc_attn_fn: CuDevicePtr,
    d_hc_attn_sb: CuDevicePtr,
    d_hc_ffn_fn: CuDevicePtr,
    d_hc_ffn_sb: CuDevicePtr,
    wq_a: Fp8LinearGpu,
    wq_b: Fp8LinearGpu,
    wkv: Fp8LinearGpu,
    wo_a: Fp8LinearGpu,
    wo_b: Fp8LinearGpu,
    wo_b_tp: Option<Fp8LinearGpu>,
    shared_w1: Fp8LinearGpu,
    shared_w3: Fp8LinearGpu,
    shared_w2: Fp8LinearGpu,
    gate_w: Bf16LinearGpu,
    d_gate_bias: CuDevicePtr,
    comp_wkv: Option<Bf16LinearGpu>,
    comp_wgate: Option<Bf16LinearGpu>,
    d_comp_norm: Option<CuDevicePtr>,
    idx_wk: Option<Bf16LinearGpu>,
    d_idx_k_norm: Option<CuDevicePtr>,
    idx_wq_b: Option<Fp8LinearGpu>,
    idx_weights_proj: Option<Bf16LinearGpu>,
    engram_wkv: Option<Fp8LinearGpu>,
    d_engram_qk: Option<CuDevicePtr>,
}

struct EngramRuntime {
    store: Arc<DirectShardStore>,
    hasher: EngramHasher,
    metas: Vec<(ShardTensorMeta, ShardTensorMeta)>,
    n_hash_cols: usize,
    head_dim: usize,
}

impl EngramRuntime {
    fn open(
        store: Arc<DirectShardStore>,
        cfg: &DeepSeekV41Config,
        token_map: Vec<i32>,
    ) -> Result<Option<Self>, BackendError> {
        if cfg.engram_layer_ids.is_empty() {
            return Ok(None);
        }
        let mut metas = Vec::new();
        for &lid in &cfg.engram_layer_ids {
            let wk = format!("layers.{lid}.engram.embed.weight");
            let sk = format!("layers.{lid}.engram.embed.scale");
            match (store.meta(&wk), store.meta(&sk)) {
                (Ok(wm), Ok(sm)) => {
                    if !store.is_complete(wm) || !store.is_complete(sm) {
                        if std::env::var("COCOON_ALLOW_NO_ENGRAM").ok().as_deref() == Some("1") {
                            eprintln!("[dsv41-mxfp4] WARNING: Engram shard incomplete for L{lid}; COCOON_ALLOW_NO_ENGRAM=1 smoke mode.");
                            return Ok(None);
                        }
                        return Err(BackendError::Unavailable(format!(
                            "Engram shard incomplete for {wk}; finish copying shards 47-48"
                        )));
                    }
                    metas.push((wm.clone(), sm.clone()));
                }
                _ => {
                    if std::env::var("COCOON_ALLOW_NO_ENGRAM").ok().as_deref() == Some("1") {
                        eprintln!("[dsv41-mxfp4] WARNING: Engram shards not found; COCOON_ALLOW_NO_ENGRAM=1 smoke mode.");
                        return Ok(None);
                    }
                    return Err(BackendError::Unavailable(format!(
                        "Engram tensors {wk} missing in checkpoint directory"
                    )));
                }
            }
        }
        let mut mults: Vec<Vec<i64>> = Vec::with_capacity(cfg.engram_layer_ids.len());
        for &lid in &cfg.engram_layer_ids {
            if lid == 1 {
                mults.push(DSV41_ENGRAM_MULT_L1.to_vec());
            } else if lid == 14 {
                mults.push(DSV41_ENGRAM_MULT_L14.to_vec());
            } else {
                return Err(BackendError::Shape(format!("unexpected engram layer id {lid}")));
            }
        }
        let hasher = EngramHasher::new(
            cfg.engram_vocab_size,
            cfg.engram_max_ngram_size,
            cfg.engram_n_heads,
            cfg.engram_pad_token_id,
            token_map,
            mults,
        );
        let n_hash_cols = hasher.cols();
        Ok(Some(Self {
            store,
            hasher,
            metas,
            n_hash_cols,
            head_dim: cfg.engram_head_dim,
        }))
    }

    fn copy_batch_windows_raw(
        &self,
        el_idx: usize,
        windows: &[([u32; 4], usize)],
        out_q: &mut [u8],
        out_s: &mut [u8],
        hash_scratch: &mut Vec<i64>,
    ) -> Result<(), BackendError> {
        let m = windows.len();
        let cols = self.n_hash_cols;
        let hd = self.head_dim;
        let stride_q = cols * hd;
        let sc_cols = hd / 32;
        let stride_s = cols * sc_cols;
        let (ref wm, ref sm) = self.metas[el_idx];

        hash_scratch.resize(m * cols, 0);
        for (ti, &(win, len)) in windows.iter().enumerate() {
            let mut ids_i32 = [2i32; 4];
            let n_use = len.clamp(1, 4);
            if len == 0 {
                ids_i32[0] = 2;
            } else {
                for j in 0..n_use {
                    ids_i32[j] = win[j] as i32;
                }
            }
            let h_all = self.hasher.hashes(&ids_i32[..n_use], n_use - 1, 1);
            let off = el_idx * cols;
            hash_scratch[ti * cols..(ti + 1) * cols].copy_from_slice(&h_all[off..off + cols]);
        }

        let n_threads = std::env::var("COCOON_ENGRAM_THREADS")
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
            .unwrap_or(4)
            .clamp(1, 16);
        if m >= 32 && n_threads > 1 {
            let chunk = m.div_ceil(n_threads);
            let mut results: Vec<Result<(), BackendError>> = (0..n_threads).map(|_| Ok(())).collect();
            let q_base = out_q.as_mut_ptr() as usize;
            let s_base = out_s.as_mut_ptr() as usize;
            let h_base = hash_scratch.as_ptr() as usize;
            std::thread::scope(|scope| {
                for (t_idx, res_slot) in results.iter_mut().enumerate() {
                    let t_start = t_idx * chunk;
                    if t_start >= m {
                        break;
                    }
                    let t_end = ((t_idx + 1) * chunk).min(m);
                    scope.spawn(move || {
                        let hashes = unsafe {
                            std::slice::from_raw_parts(
                                (h_base as *const i64).add(t_start * cols),
                                (t_end - t_start) * cols,
                            )
                        };
                        let q_chunk = unsafe {
                            std::slice::from_raw_parts_mut(
                                (q_base as *mut u8).add(t_start * stride_q),
                                (t_end - t_start) * stride_q,
                            )
                        };
                        let s_chunk = unsafe {
                            std::slice::from_raw_parts_mut(
                                (s_base as *mut u8).add(t_start * stride_s),
                                (t_end - t_start) * stride_s,
                            )
                        };
                        for local_ti in 0..(t_end - t_start) {
                            let dst_q = &mut q_chunk[local_ti * stride_q..(local_ti + 1) * stride_q];
                            let dst_s = &mut s_chunk[local_ti * stride_s..(local_ti + 1) * stride_s];
                            for c in 0..cols {
                                let row = hashes[local_ti * cols + c] as usize;
                                let w_off = (row * hd) as u64;
                                let s_off = (row * sc_cols) as u64;
                                let q_sl = &mut dst_q[c * hd..(c + 1) * hd];
                                if !self.store.mmap_copy_at(wm.shard_idx, wm.file_offset + w_off, q_sl) {
                                    if let Err(e) = self.store.read_meta_slice_into(wm, w_off, q_sl) {
                                        *res_slot = Err(BackendError::Shape(format!("engram w read row {row}: {e}")));
                                        return;
                                    }
                                }
                                let s_sl = &mut dst_s[c * sc_cols..(c + 1) * sc_cols];
                                if !self.store.mmap_copy_at(sm.shard_idx, sm.file_offset + s_off, s_sl) {
                                    if let Err(e) = self.store.read_meta_slice_into(sm, s_off, s_sl) {
                                        *res_slot = Err(BackendError::Shape(format!("engram s read row {row}: {e}")));
                                        return;
                                    }
                                }
                            }
                        }
                    });
                }
            });
            for r in results {
                r?;
            }
            return Ok(());
        }

        for ti in 0..m {
            let dst_q = &mut out_q[ti * stride_q..(ti + 1) * stride_q];
            let dst_s = &mut out_s[ti * stride_s..(ti + 1) * stride_s];
            for c in 0..cols {
                let row = hash_scratch[ti * cols + c] as usize;
                let w_off = (row * hd) as u64;
                let s_off = (row * sc_cols) as u64;
                let q_sl = &mut dst_q[c * hd..(c + 1) * hd];
                if !self.store.mmap_copy_at(wm.shard_idx, wm.file_offset + w_off, q_sl) {
                    self.store
                        .read_meta_slice_into(wm, w_off, q_sl)
                        .map_err(|e| BackendError::Shape(format!("engram w read row {row}: {e}")))?;
                }
                let s_sl = &mut dst_s[c * sc_cols..(c + 1) * sc_cols];
                if !self.store.mmap_copy_at(sm.shard_idx, sm.file_offset + s_off, s_sl) {
                    self.store
                        .read_meta_slice_into(sm, s_off, s_sl)
                        .map_err(|e| BackendError::Shape(format!("engram s read row {row}: {e}")))?;
                }
            }
        }
        Ok(())
    }

    /// Non-blocking startup `MADV_WILLNEED` page-cache warmup of Engram shards on large-RAM hosts (`>= 180 GiB`).
    fn spawn_background_prefetch(self: &Arc<Self>) {
        let env_v = std::env::var("COCOON_ENGRAM_PREFETCH").ok();
        if env_v.as_deref() == Some("0") {
            return;
        }
        let force = env_v.as_deref() == Some("1");
        if !force {
            #[cfg(target_os = "linux")]
            {
                let avail_kib: u64 = std::fs::read_to_string("/proc/meminfo")
                    .ok()
                    .and_then(|txt| {
                        txt.lines()
                            .find(|l| l.starts_with("MemAvailable:"))
                            .and_then(|l| l.split_whitespace().nth(1))
                            .and_then(|v| v.parse::<u64>().ok())
                    })
                    .unwrap_or(0);
                if avail_kib < 180 * 1024 * 1024 {
                    return;
                }
            }
            #[cfg(not(target_os = "linux"))]
            {
                return;
            }
        }
        let eng = Arc::clone(self);
        let _ = std::thread::Builder::new()
            .name("cocoon-engram-prefetch".into())
            .spawn(move || {
                const CHUNK: usize = 64 * 1024 * 1024;
                let mut ranges = Vec::new();
                for (wm, sm) in &eng.metas {
                    for meta in [sm, wm] {
                        let mut off = 0usize;
                        while off < meta.byte_len {
                            let len = (meta.byte_len - off).min(CHUNK);
                            ranges.push((meta.shard_idx, meta.file_offset + off as u64, len));
                            off += len;
                        }
                    }
                }
                for chunk in ranges.chunks(8) {
                    let _ = eng.store.prefetch_standby_ranges(chunk);
                }
            });
    }
}

struct EngramWorkerState {
    epoch: u64,
    shutdown: bool,
    windows: Vec<([u32; 4], usize)>,
    q_ptr: usize,
    s_ptr: usize,
    stride_q_bytes: usize,
    stride_s_bytes: usize,
    done: [bool; 2],
    err: Option<String>,
}

/// Zero-spawn persistent background worker that gathers raw FP8+UE8M0 Engram slices (`3.88x` smaller DMA)
/// while GPU runs Layer 0 (`el=0`) and Layers 2..13 (`el=1`), decoded on GPU at `0-ULP`!
struct PersistentEngramWorker {
    shared: Arc<(Mutex<EngramWorkerState>, Condvar)>,
    handle: Option<std::thread::JoinHandle<()>>,
}

impl PersistentEngramWorker {
    fn spawn(eng: Arc<EngramRuntime>) -> Self {
        let shared = Arc::new((
            Mutex::new(EngramWorkerState {
                epoch: 0,
                shutdown: false,
                windows: Vec::with_capacity(512),
                q_ptr: 0,
                s_ptr: 0,
                stride_q_bytes: 0,
                stride_s_bytes: 0,
                done: [true, true],
                err: None,
            }),
            Condvar::new(),
        ));
        let sh = Arc::clone(&shared);
        let handle = std::thread::Builder::new()
            .name("cocoon-engram-bg".into())
            .spawn(move || {
                let mut seen_epoch = 0u64;
                let mut local_win: Vec<([u32; 4], usize)> = Vec::with_capacity(512);
                let mut hash_scratch: Vec<i64> = Vec::with_capacity(512 * 48);
                loop {
                    let (q_ptr, s_ptr, stride_q, stride_s) = {
                        let mut g = sh.0.lock().unwrap();
                        while g.epoch == seen_epoch && !g.shutdown {
                            g = sh.1.wait(g).unwrap();
                        }
                        if g.shutdown {
                            return;
                        }
                        seen_epoch = g.epoch;
                        local_win.clear();
                        local_win.extend_from_slice(&g.windows);
                        (g.q_ptr, g.s_ptr, g.stride_q_bytes, g.stride_s_bytes)
                    };
                    let m = local_win.len();
                    let row_q = eng.n_hash_cols * eng.head_dim;
                    let row_s = eng.n_hash_cols * (eng.head_dim / 32);
                    for el_idx in 0..2 {
                        let (out_q, out_s) = unsafe {
                            (
                                std::slice::from_raw_parts_mut(
                                    (q_ptr as *mut u8).add(el_idx * stride_q),
                                    m * row_q,
                                ),
                                std::slice::from_raw_parts_mut(
                                    (s_ptr as *mut u8).add(el_idx * stride_s),
                                    m * row_s,
                                ),
                            )
                        };
                        let res = eng.copy_batch_windows_raw(
                            el_idx,
                            &local_win,
                            out_q,
                            out_s,
                            &mut hash_scratch,
                        );
                        let mut g = sh.0.lock().unwrap();
                        match res {
                            Ok(()) => g.done[el_idx] = true,
                            Err(e) => {
                                g.err = Some(format!("{e}"));
                                g.done = [true, true];
                                sh.1.notify_all();
                                break;
                            }
                        }
                        sh.1.notify_all();
                    }
                }
            })
            .ok();
        Self { shared, handle }
    }

    fn submit(
        &self,
        windows: &[([u32; 4], usize)],
        q_ptr: usize,
        s_ptr: usize,
        stride_q_bytes: usize,
        stride_s_bytes: usize,
    ) {
        let mut g = self.shared.0.lock().unwrap();
        // Wait if a previous step's el_idx=1 is still finishing (defensive; normally already done).
        while (!g.done[0] || !g.done[1]) && !g.shutdown {
            g = self.shared.1.wait(g).unwrap();
        }
        g.windows.clear();
        g.windows.extend_from_slice(windows);
        g.q_ptr = q_ptr;
        g.s_ptr = s_ptr;
        g.stride_q_bytes = stride_q_bytes;
        g.stride_s_bytes = stride_s_bytes;
        g.done = [false, false];
        g.err = None;
        g.epoch += 1;
        self.shared.1.notify_one();
    }

    fn wait_layer(&self, el_idx: usize) -> Result<(), BackendError> {
        let mut g = self.shared.0.lock().unwrap();
        while !g.done[el_idx] && !g.shutdown {
            g = self.shared.1.wait(g).unwrap();
        }
        if let Some(ref emsg) = g.err {
            return Err(BackendError::Shape(emsg.clone()));
        }
        Ok(())
    }
}

impl Drop for PersistentEngramWorker {
    fn drop(&mut self) {
        {
            let mut g = self.shared.0.lock().unwrap();
            g.shutdown = true;
            self.shared.1.notify_all();
        }
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
    }
}

struct DsparkMxfp4Drafter {
    main_proj: Fp8LinearGpu,
    d_main_norm: CuDevicePtr,
    layers: Vec<Mxfp4LayerWeights>,
    experts: LocalMxfp4ExpertStore,
    d_final_norm: CuDevicePtr,
    markov_embed: Bf16LinearGpu,
    markov_head: Bf16LinearGpu,
    d_conf_proj: CuDevicePtr,
    ep_sharded: bool,
    draft_topk: usize,
    conf_thresh_override: Option<f32>,
    block_size: usize,
    noise_token_id: u32,
    max_b: usize,
    steps_total: u64,
    draft_tokens_total: u64,
    accepted_tokens_total: u64,
    slot_rings: Vec<[CuDevicePtr; 3]>,
    slot_taps: Vec<CuDevicePtr>,
    slot_synced: Vec<bool>,
}

struct SlotKvState {
    active: bool,
    pos: usize,
    token_history: Vec<u32>,
    d_ring_kv: Vec<CuDevicePtr>,
    d_comp_pk: [CuDevicePtr; 4],
    d_comp_sc: [CuDevicePtr; 4],
    d_comp_idx_k: [CuDevicePtr; 4],
    d_comp_pend_kv: [CuDevicePtr; 3],
    d_comp_pend_g: [CuDevicePtr; 3],
}

struct PrefixSnapshot {
    tokens: Vec<u32>,
    pos: usize,
    d_ring_kv: Vec<CuDevicePtr>,
    d_comp_pk: [CuDevicePtr; 4],
    d_comp_sc: [CuDevicePtr; 4],
    d_comp_idx_k: [CuDevicePtr; 4],
    d_comp_pend_kv: [CuDevicePtr; 3],
    d_comp_pend_g: [CuDevicePtr; 3],
    comp_rows: [usize; 4],
}

/// Official `DeepSeek-V4.1-Flash-1214` Enterprise Server Engine (`MXFP4` + `FP8` + `FP4 KV` + PCIe EP).
/// Disjoint Pipe-B GPU scratch + `comm_stream_b` + exchange state for Wave-5 TBO DualPipe (Lean 4 Theorem 29).
struct TboPipeBufs {
    max_m_tbo: usize,
    comm_stream_b: CuStream,
    ev_b_act_ready: CuEvent,
    ev_b_rx_ready: CuEvent,
    d_h_a_b: CuDevicePtr,
    d_h_b_b: CuDevicePtr,
    d_pre_a_b: CuDevicePtr,
    d_pre_b_b: CuDevicePtr,
    d_post_b: CuDevicePtr,
    d_comb_b: CuDevicePtr,
    d_act_q_b: CuDevicePtr,
    d_act_s_b: CuDevicePtr,
    d_topk_idx_b: CuDevicePtr,
    d_topk_w_b: CuDevicePtr,
    d_shared_g_b: CuDevicePtr,
    d_shared_out_b: CuDevicePtr,
    d_slots_out_b: CuDevicePtr,
    d_all_act_q_b: CuDevicePtr,
    d_all_act_s_b: CuDevicePtr,
    d_peer_compact_b: CuDevicePtr,
    d_peer_idx_b: CuDevicePtr,
    d_tasks_b: CuDevicePtr,
    d_tiles_b: CuDevicePtr,
    d_pair_tok_b: CuDevicePtr,
    d_pair_slot_b: CuDevicePtr,
    d_pair_w_b: CuDevicePtr,
    state_a: TboPipeExchangeState,
    state_b: TboPipeExchangeState,
}

/// Captured per-layer `B = 1..8` CUDA Graph set (`pre_attn`, `post_attn`, and TP-split `post_tp_{a,b}`, Lean 4 Theorem 33).
struct LayerGraphSet {
    pre: Vec<Option<CuGraphExec>>,
    post: Vec<Option<CuGraphExec>>,
    post_tp_a: Vec<Option<CuGraphExec>>,
    post_tp_b: Vec<Option<CuGraphExec>>,
}

pub struct DeepSeekV41Mxfp4Engine {
    pub nv: CocoonNvBackend,
    pub cfg: DeepSeekV41Config,
    pub vram_allocated_bytes: usize,
    pub prefill_chunk: usize,
    pub max_seq_len: usize,
    pub topology: PcieEpTopology,
    pub residency_plan: ExpertResidencyPlan,

    stream: CuStream,
    comm_stream: CuStream,
    ev_act_ready: CuEvent,
    ev_rx_ready: CuEvent,
    dense_arena: VramArena,
    kv_arena: VramArena,
    snap_arena: VramArena,

    d_embed_bf16: CuDevicePtr,
    d_final_norm: CuDevicePtr,
    head: Bf16LinearGpu,
    d_rope_plain_cos: CuDevicePtr,
    d_rope_plain_sin: CuDevicePtr,
    d_rope_comp_cos: CuDevicePtr,
    d_rope_comp_sin: CuDevicePtr,
    d_iota_idx: CuDevicePtr,

    layers: Vec<Mxfp4LayerWeights>,
    rank0_experts: LocalMxfp4ExpertStore,
    ep_pool: Option<PcieEpWorkerPool>,
    dpep_rank: usize,
    dpep_fabric: Option<Arc<PcieAllToAllFabric>>,
    engram: Option<Arc<EngramRuntime>>,
    engram_worker: Option<PersistentEngramWorker>,
    dspark: Option<DsparkMxfp4Drafter>,

    max_m: usize,
    max_batch: usize,
    max_comp_r2: usize,
    max_comp_r1: usize,
    slots: Vec<SlotKvState>,
    prefix_snaps: HashMap<u64, PrefixSnapshot>,
    prefix_lru: Vec<u64>,
    prefix_hits: u64,
    prefix_tokens_saved: u64,

    d_tok_ids: CuDevicePtr,
    d_h_a: CuDevicePtr,
    d_h_b: CuDevicePtr,
    d_raw_mix: CuDevicePtr,
    d_pre_a: CuDevicePtr,
    d_pre_b: CuDevicePtr,
    d_post: CuDevicePtr,
    d_comb: CuDevicePtr,
    d_x: CuDevicePtr,
    d_act_q: CuDevicePtr,
    d_act_s: CuDevicePtr,
    d_qa: CuDevicePtr,
    d_q: CuDevicePtr,
    d_kv: CuDevicePtr,
    d_attn_o: CuDevicePtr,
    d_wo_u: CuDevicePtr,
    d_sub_out: CuDevicePtr,
    d_comp_wkv_tmp: CuDevicePtr,
    d_comp_wg_tmp: CuDevicePtr,
    d_ver_comp_kv: CuDevicePtr,
    d_ver_comp_g: CuDevicePtr,
    d_comp_raw_kv: CuDevicePtr,
    d_comp_raw_g: CuDevicePtr,
    d_comp_lat: CuDevicePtr,
    d_comp_pk_tmp: CuDevicePtr,
    d_comp_sc_tmp: CuDevicePtr,
    d_idx_k_tmp: CuDevicePtr,
    d_idx_q: CuDevicePtr,
    d_idx_w: CuDevicePtr,
    d_idx_scores: CuDevicePtr,
    d_batch_c_idx: CuDevicePtr,
    d_comp_unpack: CuDevicePtr,
    d_slot_desc: CuDevicePtr,
    d_fp4_desc: CuDevicePtr,
    d_copy_pairs: CuDevicePtr,
    d_eng_q: CuDevicePtr,
    d_eng_s: CuDevicePtr,
    d_eng_in: CuDevicePtr,
    d_eng_kv: CuDevicePtr,
    eng_q_pinned: PinnedHostBuf,
    eng_s_pinned: PinnedHostBuf,
    d_router_logits: CuDevicePtr,
    d_bf16_sk_part: CuDevicePtr,
    bf16_sk_part_bytes: usize,
    d_fp8_sk_part: CuDevicePtr,
    fp8_sk_part_bytes: usize,
    d_topk_idx: CuDevicePtr,
    d_topk_w: CuDevicePtr,
    d_shared_g: CuDevicePtr,
    d_shared_u: CuDevicePtr,
    d_shared_q: CuDevicePtr,
    d_shared_s: CuDevicePtr,
    d_shared_out: CuDevicePtr,
    d_tasks: CuDevicePtr,
    d_tiles: CuDevicePtr,
    d_pair_tok: CuDevicePtr,
    d_pair_slot: CuDevicePtr,
    d_pair_w: CuDevicePtr,
    d_mid_q: CuDevicePtr,
    d_mid_s: CuDevicePtr,
    d_slots_out: CuDevicePtr,
    d_peer_compact: CuDevicePtr,
    d_peer_idx: CuDevicePtr,
    d_all_act_q: CuDevicePtr,
    d_all_act_s: CuDevicePtr,
    d_all_slots_out: CuDevicePtr,
    d_a2a_step_desc: CuDevicePtr,
    d_a2a_all_ti: CuDevicePtr,
    d_a2a_all_tw: CuDevicePtr,
    d_a2a_tiles_b8: CuDevicePtr,
    d_a2a_tiles_b16: CuDevicePtr,
    d_a2a_tiles_b32: CuDevicePtr,
    d_a2a_tiles_b64: CuDevicePtr,
    d_a2a_cnt: CuDevicePtr,
    d_a2a_pair_meta: CuDevicePtr,
    d_a2a_g2l_tables: CuDevicePtr,
    d_a2a_owner_tables: CuDevicePtr,
    d_a2a_exp_bases: CuDevicePtr,
    d_a2a_hist: CuDevicePtr,
    pin_a2a_step_desc: Option<PinnedHostBuf>,
    d_taps: CuDevicePtr,
    d_logits: CuDevicePtr,
    d_am_vals: CuDevicePtr,
    d_am_idxs: CuDevicePtr,
    d_conf_probs: CuDevicePtr,
    gpu_sampler: GpuLogitsSampler,

    pin_topk_idx: PinnedHostBuf,
    pin_topk_w: PinnedHostBuf,
    pin_act_q: PinnedHostBuf,
    pin_act_s: PinnedHostBuf,
    pin_stage: DpEpPinnedStage,
    tbo_bufs: Option<TboPipeBufs>,
    layer_graphs: HashMap<(usize, bool, bool), LayerGraphSet>,
    moe_a2a_graphs: HashMap<([u32; 8], bool, u64, bool), Vec<Option<CuGraphExec>>>,
    dspark_markov_graphs: HashMap<(usize, usize, bool), CuGraphExec>,
    eplb_hist_active: bool,
    eplb_cached_gen: u64,
    tp_step_active: bool,
    lfu_warmup_toks: u64,
    lfu_seen_toks: u64,
    lfu_rebalanced: bool,
}

impl DeepSeekV41Mxfp4Engine {
    pub fn load(
        nv: CocoonNvBackend,
        model_dir: &Path,
        engram_map: Vec<i32>,
        max_seq_req: usize,
    ) -> Result<Self, BackendError> {
        Self::load_internal(nv, model_dir, engram_map, max_seq_req, None, None, true)
    }

    /// Load one symmetric `DPw + EPw` rank participating in a shared `PcieAllToAllFabric` (ZERO NVLink!).
    pub fn load_dpep_rank(
        nv: CocoonNvBackend,
        model_dir: &Path,
        engram_map: Vec<i32>,
        max_seq_req: usize,
        rank: usize,
        topology: PcieEpTopology,
        fabric: Arc<PcieAllToAllFabric>,
    ) -> Result<Self, BackendError> {
        Self::load_internal(
            nv,
            model_dir,
            engram_map,
            max_seq_req,
            Some((rank, topology, fabric)),
            None,
            rank == 0,
        )
    }

    /// Wave-10b (Lean 4 Theorem 65): Load one `DPw + EPw` rank reusing a cluster-wide shared
    /// `Arc<DirectShardStore>` (1 `mmap` of 189 GiB Engram shards across all 8 GPUs, `0-ULP` identical).
    pub fn load_dpep_rank_with_store(
        nv: CocoonNvBackend,
        model_dir: &Path,
        engram_map: Vec<i32>,
        max_seq_req: usize,
        rank: usize,
        topology: PcieEpTopology,
        fabric: Arc<PcieAllToAllFabric>,
        shared_store: Arc<DirectShardStore>,
        spawn_engram_prefetch: bool,
    ) -> Result<Self, BackendError> {
        Self::load_internal(
            nv,
            model_dir,
            engram_map,
            max_seq_req,
            Some((rank, topology, fabric)),
            Some(shared_store),
            spawn_engram_prefetch,
        )
    }

    fn load_internal(
        nv: CocoonNvBackend,
        model_dir: &Path,
        engram_map: Vec<i32>,
        max_seq_req: usize,
        dpep_ctx: Option<(usize, PcieEpTopology, Arc<PcieAllToAllFabric>)>,
        shared_store: Option<Arc<DirectShardStore>>,
        spawn_engram_prefetch: bool,
    ) -> Result<Self, BackendError> {
        let t0 = Instant::now();
        if !nv.has_dsv41_mxfp4() {
            return Err(BackendError::Unavailable(
                "ptx_dsv41_mxfp4 kernels unavailable (requires sm_89+ GPU)".into(),
            ));
        }

        let cfg = DeepSeekV41Config::from_file(&model_dir.join("config.json"))
            .map_err(|e| BackendError::Shape(format!("config.json: {e}")))?;
        let store = match shared_store {
            Some(s) => s,
            None => Arc::new(
                DirectShardStore::open_dir(model_dir)
                    .map_err(|e| BackendError::Shape(format!("DirectShardStore::open_dir: {e}")))?,
            ),
        };

        let max_seq_len = if max_seq_req == 0 { 32768 } else { max_seq_req.max(256) };
        // Wave-7 Ring-Safe Prefill Cap (Lean 4 Theorem 40): never ingest > `DSV41_RING_SIZE - sliding_window = 128`
        // tokens of the same slot in one scatter pass so sliding-window keys `[p-127..p]` are NEVER overwritten!
        let ring_safe_max = DSV41_RING_SIZE.saturating_sub(cfg.sliding_window).max(1);
        let prefill_chunk = std::env::var("COCOON_PREFILL_CHUNK")
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
            .unwrap_or(64)
            .clamp(8, ring_safe_max);
        let (dpep_rank, mut topology, dpep_fabric, max_m) = if let Some((r, topo, fab)) = dpep_ctx {
            let mm = fab.max_m_local.clamp(8, DSV41_MAX_BATCH_CAP);
            (r, topo, Some(fab), mm)
        } else {
            let default_ord = std::env::var("COCOON_GPU")
                .ok()
                .and_then(|s| s.parse::<i32>().ok())
                .unwrap_or(0);
            let topo = PcieEpTopology::from_env(default_ord).map_err(BackendError::Shape)?;
            let mm = prefill_chunk.max(64).min(DSV41_MAX_BATCH_CAP);
            (0usize, topo, None, mm)
        };
        // Wave-12e (Theorem 91): high-priority `comm_stream` prevents `sw1+sw3`/`sw2` CTAs on `stream`
        // from starving latency-critical `p1_push`/`bar_P1`/`p2_push`/`bar_P2` across the 8 GPUs!
        let stream = nv.drv.create_stream_with_priority(false)?;
        let comm_stream = nv.drv.create_stream_with_priority(true)?;
        let ev_act_ready = nv.drv.create_fast_event()?;
        let ev_rx_ready = nv.drv.create_fast_event()?;
        let world = topology.world_size();
        let (free_vram, total_vram) = nv.drv.mem_get_info().unwrap_or((120 << 30, 140 << 30));

        // 1. Load all dense/attn/shared/embed/head/mHC weights (~10.0 GiB) into `dense_arena`.
        let mut dense_arena = VramArena::new(128 * 1024 * 1024);
        let d_embed_bf16 = load_bf16_vec_gpu(&nv.drv, &mut dense_arena, &store, "embed.weight")?;
        let d_final_norm = load_f32_vec_gpu(&nv.drv, &mut dense_arena, &store, "norm.weight")?;
        let head = Bf16LinearGpu::load(&nv.drv, &mut dense_arena, &store, "head.weight")?;

        let (p_cos, p_sin) = build_rope_tables(
            cfg.qk_rope_head_dim,
            max_seq_len + 64,
            0,
            cfg.rope_theta,
            cfg.rope_factor,
            cfg.rope_beta_fast,
            cfg.rope_beta_slow,
        );
        let (c_cos, c_sin) = build_rope_tables(
            cfg.qk_rope_head_dim,
            max_seq_len + 64,
            cfg.orig_max_pos,
            cfg.compress_rope_theta,
            cfg.rope_factor,
            cfg.rope_beta_fast,
            cfg.rope_beta_slow,
        );
        let d_rope_plain_cos = dense_arena.upload(&nv.drv, &p_cos)?;
        let d_rope_plain_sin = dense_arena.upload(&nv.drv, &p_sin)?;
        let d_rope_comp_cos = dense_arena.upload(&nv.drv, &c_cos)?;
        let d_rope_comp_sin = dense_arena.upload(&nv.drv, &c_sin)?;
        let iota: Vec<i32> = (0..cfg.index_topk as i32).collect();
        let d_iota_idx = dense_arena.upload(&nv.drv, &iota)?;

        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        let mut gate_biases_host: Vec<Vec<f32>> = Vec::with_capacity(cfg.num_hidden_layers);
        let tp_size = dpep_fabric.as_ref().map(|f| f.tp_size).unwrap_or(1);
        let load_tp_shards = tp_size > 1 && dpep_rank < tp_size;
        for l in 0..cfg.num_hidden_layers {
            let pfx = format!("layers.{l}");
            let ratio = cfg.compress_ratios.get(l).copied().unwrap_or(0);
            let kv_src_idx = DSV41_KV_SRCS.iter().position(|&id| id == l);
            let is_idx_src = cfg.index_source_layer_ids.contains(&l);

            let d_attn_norm = load_f32_vec_gpu(&nv.drv, &mut dense_arena, &store, &format!("{pfx}.attn_norm.weight"))?;
            let d_ffn_norm = load_f32_vec_gpu(&nv.drv, &mut dense_arena, &store, &format!("{pfx}.ffn_norm.weight"))?;
            let d_q_norm = load_bf16_vec_gpu(&nv.drv, &mut dense_arena, &store, &format!("{pfx}.attn.q_norm.weight"))?;
            let d_kv_norm = load_bf16_vec_gpu(&nv.drv, &mut dense_arena, &store, &format!("{pfx}.attn.kv_norm.weight"))?;
            let d_attn_sink = load_f32_vec_gpu(&nv.drv, &mut dense_arena, &store, &format!("{pfx}.attn.attn_sink"))?;
            let d_hc_attn_fn = load_f32_vec_gpu(&nv.drv, &mut dense_arena, &store, &format!("{pfx}.hc_attn_fn"))?;
            let d_hc_attn_sb = load_hc_sb_gpu(&nv.drv, &mut dense_arena, &store, &format!("{pfx}.hc_attn_scale"), &format!("{pfx}.hc_attn_base"))?;
            let d_hc_ffn_fn = load_f32_vec_gpu(&nv.drv, &mut dense_arena, &store, &format!("{pfx}.hc_ffn_fn"))?;
            let d_hc_ffn_sb = load_hc_sb_gpu(&nv.drv, &mut dense_arena, &store, &format!("{pfx}.hc_ffn_scale"), &format!("{pfx}.hc_ffn_base"))?;

            let wq_a = Fp8LinearGpu::load(&nv.drv, &mut dense_arena, &store, &format!("{pfx}.attn.wq_a"))?;
            let wq_b = Fp8LinearGpu::load(&nv.drv, &mut dense_arena, &store, &format!("{pfx}.attn.wq_b"))?;
            let wkv = Fp8LinearGpu::load(&nv.drv, &mut dense_arena, &store, &format!("{pfx}.attn.wkv"))?;
            let wo_a = Fp8LinearGpu::load(&nv.drv, &mut dense_arena, &store, &format!("{pfx}.attn.wo_a"))?;
            let wo_b = Fp8LinearGpu::load(&nv.drv, &mut dense_arena, &store, &format!("{pfx}.attn.wo_b"))?;
            let wo_b_tp = if load_tp_shards {
                let k_loc = (wo_b.k as usize) / tp_size;
                Some(Fp8LinearGpu::load_k_slice(
                    &nv.drv, &mut dense_arena, &store, &format!("{pfx}.attn.wo_b"), dpep_rank * k_loc, k_loc,
                )?)
            } else {
                None
            };
            let shared_w1 = Fp8LinearGpu::load(&nv.drv, &mut dense_arena, &store, &format!("{pfx}.ffn.shared_experts.w1"))?;
            let shared_w3 = Fp8LinearGpu::load(&nv.drv, &mut dense_arena, &store, &format!("{pfx}.ffn.shared_experts.w3"))?;
            let shared_w2 = Fp8LinearGpu::load(&nv.drv, &mut dense_arena, &store, &format!("{pfx}.ffn.shared_experts.w2"))?;
            // Wave-7b (Lean 4 Theorem 45): Rank 0 runs full `sw1+sw3+sw2` 100% overlapped behind
            // `exchange_moe_layer` Phase 1/2 (`0.0 ms` wall cost, `0-ULP` identical to TP=1), eliminating
            // 40 `sw2` AllReduces + 480 P2P transfers/cycle and saving ~135 MiB VRAM per TP rank!
            let gate_w = Bf16LinearGpu::load(&nv.drv, &mut dense_arena, &store, &format!("{pfx}.ffn.gate.weight"))?;
            let (_, gb_host) = store
                .read_as_f32(&format!("{pfx}.ffn.gate.bias"))
                .map_err(|e| BackendError::Shape(format!("{pfx}.ffn.gate.bias: {e}")))?;
            let d_gate_bias = dense_arena.upload(&nv.drv, &gb_host)?;
            gate_biases_host.push(gb_host);

            let (comp_wkv, comp_wgate, d_comp_norm, idx_wk, d_idx_k_norm) = if kv_src_idx.is_some() {
                let cwkv = Bf16LinearGpu::load(&nv.drv, &mut dense_arena, &store, &format!("{pfx}.attn.compressor.wkv.weight"))?;
                let cwg = if ratio > 1 {
                    Some(Bf16LinearGpu::load(&nv.drv, &mut dense_arena, &store, &format!("{pfx}.attn.compressor.wgate.weight"))?)
                } else {
                    None
                };
                let cnorm = load_bf16_vec_gpu(&nv.drv, &mut dense_arena, &store, &format!("{pfx}.attn.compressor.norm.weight"))?;
                let iwk = Bf16LinearGpu::load(&nv.drv, &mut dense_arena, &store, &format!("{pfx}.attn.indexer.wk.weight"))?;
                let ikn = load_bf16_vec_gpu(&nv.drv, &mut dense_arena, &store, &format!("{pfx}.attn.indexer.k_norm.weight"))?;
                (Some(cwkv), cwg, Some(cnorm), Some(iwk), Some(ikn))
            } else {
                (None, None, None, None, None)
            };

            let (idx_wq_b, idx_weights_proj) = if is_idx_src {
                let iqb = Fp8LinearGpu::load(&nv.drv, &mut dense_arena, &store, &format!("{pfx}.attn.indexer.wq_b"))?;
                let iwp = Bf16LinearGpu::load(&nv.drv, &mut dense_arena, &store, &format!("{pfx}.attn.indexer.weights_proj.weight"))?;
                (Some(iqb), Some(iwp))
            } else {
                (None, None)
            };

            let (engram_wkv, d_engram_qk) = if cfg.engram_layer_ids.contains(&l) {
                let ewkv = Fp8LinearGpu::load(&nv.drv, &mut dense_arena, &store, &format!("{pfx}.engram.wkv"))?;
                let (_, q_f32) = store
                    .read_as_f32(&format!("{pfx}.engram.q_weight"))
                    .map_err(|e| BackendError::Shape(format!("{pfx}.engram.q_weight: {e}")))?;
                let (_, k_f32) = store
                    .read_as_f32(&format!("{pfx}.engram.k_weight"))
                    .map_err(|e| BackendError::Shape(format!("{pfx}.engram.k_weight: {e}")))?;
                let qk: Vec<f32> = q_f32.iter().zip(k_f32.iter()).map(|(&a, &b)| a * b).collect();
                let d_qk = dense_arena.upload(&nv.drv, &qk)?;
                (Some(ewkv), Some(d_qk))
            } else {
                (None, None)
            };

            layers.push(Mxfp4LayerWeights {
                ratio,
                kv_src_idx,
                is_idx_src,
                d_attn_norm,
                d_ffn_norm,
                d_q_norm,
                d_kv_norm,
                d_attn_sink,
                d_hc_attn_fn,
                d_hc_attn_sb,
                d_hc_ffn_fn,
                d_hc_ffn_sb,
                wq_a,
                wq_b,
                wkv,
                wo_a,
                wo_b,
                wo_b_tp,
                shared_w1,
                shared_w3,
                shared_w2,
                gate_w,
                d_gate_bias,
                comp_wkv,
                comp_wgate,
                d_comp_norm,
                idx_wk,
                d_idx_k_norm,
                idx_wq_b,
                idx_weights_proj,
                engram_wkv,
                d_engram_qk,
            });
        }

        // 2. Optional DSpark drafter (`mtp.0..2`, 384 MXFP4 experts = 6.72 GiB VRAM)
        //    B3 auto-governor: if COCOON_DSPARK is unset, enable only when >=75% of local experts fit in VRAM
        //    (e.g. 2x/4x/8x GPUs) so single-GPU cold PCIe streaming is never slowed down.
        let dspark_env = std::env::var("COCOON_DSPARK").ok();
        let est_vram_after_dense = free_vram.saturating_sub(dense_arena.reserved_bytes() + (25usize << 30));
        let est_local_exp = cfg.n_routed_experts / world.max(1);
        let est_vram_exp = (est_vram_after_dense / DSV41_MXFP4_EXPERT_BYTES) / cfg.num_hidden_layers.max(1);
        let enable_dspark = match dspark_env.as_deref() {
            Some("0") => false,
            Some("1") => true,
            _ => est_vram_exp.min(est_local_exp) * 100 >= est_local_exp * 75,
        } && store.contains("mtp.0.main_proj.weight")
            && cfg.num_nextn_predict_layers == 3;
        let dspark = if enable_dspark {
            let main_proj = Fp8LinearGpu::load(&nv.drv, &mut dense_arena, &store, "mtp.0.main_proj")?;
            let d_main_norm = load_bf16_vec_gpu(&nv.drv, &mut dense_arena, &store, "mtp.0.main_norm.weight")?;
            let mut mlayers = Vec::with_capacity(3);
            for s in 0..3 {
                let pfx = format!("mtp.{s}");
                mlayers.push(Mxfp4LayerWeights {
                    ratio: 0,
                    kv_src_idx: None,
                    is_idx_src: false,
                    d_attn_norm: load_f32_vec_gpu(&nv.drv, &mut dense_arena, &store, &format!("{pfx}.attn_norm.weight"))?,
                    d_ffn_norm: load_f32_vec_gpu(&nv.drv, &mut dense_arena, &store, &format!("{pfx}.ffn_norm.weight"))?,
                    d_q_norm: load_bf16_vec_gpu(&nv.drv, &mut dense_arena, &store, &format!("{pfx}.attn.q_norm.weight"))?,
                    d_kv_norm: load_bf16_vec_gpu(&nv.drv, &mut dense_arena, &store, &format!("{pfx}.attn.kv_norm.weight"))?,
                    d_attn_sink: load_f32_vec_gpu(&nv.drv, &mut dense_arena, &store, &format!("{pfx}.attn.attn_sink"))?,
                    d_hc_attn_fn: load_f32_vec_gpu(&nv.drv, &mut dense_arena, &store, &format!("{pfx}.hc_attn_fn"))?,
                    d_hc_attn_sb: load_hc_sb_gpu(&nv.drv, &mut dense_arena, &store, &format!("{pfx}.hc_attn_scale"), &format!("{pfx}.hc_attn_base"))?,
                    d_hc_ffn_fn: load_f32_vec_gpu(&nv.drv, &mut dense_arena, &store, &format!("{pfx}.hc_ffn_fn"))?,
                    d_hc_ffn_sb: load_hc_sb_gpu(&nv.drv, &mut dense_arena, &store, &format!("{pfx}.hc_ffn_scale"), &format!("{pfx}.hc_ffn_base"))?,
                    wq_a: Fp8LinearGpu::load(&nv.drv, &mut dense_arena, &store, &format!("{pfx}.attn.wq_a"))?,
                    wq_b: Fp8LinearGpu::load(&nv.drv, &mut dense_arena, &store, &format!("{pfx}.attn.wq_b"))?,
                    wkv: Fp8LinearGpu::load(&nv.drv, &mut dense_arena, &store, &format!("{pfx}.attn.wkv"))?,
                    wo_a: Fp8LinearGpu::load(&nv.drv, &mut dense_arena, &store, &format!("{pfx}.attn.wo_a"))?,
                    wo_b: Fp8LinearGpu::load(&nv.drv, &mut dense_arena, &store, &format!("{pfx}.attn.wo_b"))?,
                    wo_b_tp: None,
                    shared_w1: Fp8LinearGpu::load(&nv.drv, &mut dense_arena, &store, &format!("{pfx}.ffn.shared_experts.w1"))?,
                    shared_w3: Fp8LinearGpu::load(&nv.drv, &mut dense_arena, &store, &format!("{pfx}.ffn.shared_experts.w3"))?,
                    shared_w2: Fp8LinearGpu::load(&nv.drv, &mut dense_arena, &store, &format!("{pfx}.ffn.shared_experts.w2"))?,
                    gate_w: Bf16LinearGpu::load(&nv.drv, &mut dense_arena, &store, &format!("{pfx}.ffn.gate.weight"))?,
                    d_gate_bias: load_f32_vec_gpu(&nv.drv, &mut dense_arena, &store, &format!("{pfx}.ffn.gate.bias"))?,
                    comp_wkv: None,
                    comp_wgate: None,
                    d_comp_norm: None,
                    idx_wk: None,
                    d_idx_k_norm: None,
                    idx_wq_b: None,
                    idx_weights_proj: None,
                    engram_wkv: None,
                    d_engram_qk: None,
                });
            }
            let d_final_norm = load_f32_vec_gpu(&nv.drv, &mut dense_arena, &store, "mtp.2.norm.weight")?;
            let markov_embed = Bf16LinearGpu::load(&nv.drv, &mut dense_arena, &store, "mtp.2.markov_head.embed.weight")?;
            let markov_head = Bf16LinearGpu::load(&nv.drv, &mut dense_arena, &store, "mtp.2.markov_head.head.weight")?;
            let d_conf_proj = load_bf16_vec_gpu(&nv.drv, &mut dense_arena, &store, "mtp.2.confidence_head.proj.weight")?;
            let ep_sharded = dpep_fabric.is_some()
                && world > 1
                && std::env::var("COCOON_DSPARK_EP").ok().as_deref() != Some("0");
            let (mtp_rank, mtp_world, mtp_local_n) = if ep_sharded {
                (dpep_rank, world, cfg.dspark_n_routed_experts / world)
            } else {
                (0usize, 1usize, cfg.dspark_n_routed_experts)
            };
            let mtp_experts = load_rank_mxfp4_experts(
                &nv,
                &store,
                "mtp",
                3,
                cfg.dspark_n_routed_experts,
                mtp_rank,
                mtp_world,
                ep_sharded && topology.cyclic_ep,
                None,
                None,
                None,
                mtp_local_n,
                0,
                0,
                false,
            )?;
            let block_size = std::env::var("COCOON_DSPARK_BLOCK")
                .ok()
                .and_then(|s| s.parse::<usize>().ok())
                .unwrap_or(cfg.dspark_block_size)
                .clamp(1, 8);
            let draft_topk = match std::env::var("COCOON_DSPARK_TOPK")
                .ok()
                .and_then(|s| s.parse::<usize>().ok())
            {
                Some(3) => 3,
                Some(6) => 6.min(cfg.num_experts_per_tok),
                _ => cfg.dspark_num_experts_per_tok,
            };
            let conf_thresh_override = std::env::var("COCOON_DSPARK_CONF_THRESH")
                .ok()
                .and_then(|s| s.parse::<f32>().ok())
                .map(|v| v.clamp(0.0, 0.99));
            let max_b = std::env::var("COCOON_DSPARK_MAX_B")
                .ok()
                .and_then(|s| s.parse::<usize>().ok())
                .unwrap_or(128)
                .clamp(1, 256);
            Some(DsparkMxfp4Drafter {
                main_proj,
                d_main_norm,
                layers: mlayers,
                experts: mtp_experts,
                d_final_norm,
                markov_embed,
                markov_head,
                d_conf_proj,
                ep_sharded,
                draft_topk,
                conf_thresh_override,
                block_size,
                noise_token_id: cfg.dspark_noise_token_id,
                max_b,
                steps_total: 0,
                draft_tokens_total: 0,
                accepted_tokens_total: 0,
                slot_rings: Vec::new(),
                slot_taps: Vec::new(),
                slot_synced: Vec::new(),
            })
        } else {
            None
        };

        let dense_and_mtp_bytes = dense_arena.reserved_bytes()
            + dspark.as_ref().map(|d| d.experts.vram_bytes()).unwrap_or(0);

        // 3. Plan & load routed MXFP4 experts across PCIe-only EP ranks (strictly ZERO NVLink!)
        // - 32 GB GPUs (RTX 5090, Theorem 54): reserve 3 GiB for KV/scratch so >=24/48 (50%) hot
        //   experts/L stay permanently in VRAM with cold overflow in pinned DDR5 + LFU promotion!
        // - 96 GB GPUs in EP4 (RTX PRO 6000): reserve 5-10 GiB so all 96/96 experts fit in VRAM.
        // - 141 GB GPUs (H200) / EP8: reserve 18 GiB (all experts fit with 47-93 GiB free KV).
        let is_32g_tier = total_vram <= (40usize << 30);
        let default_kv_res_gb = if is_32g_tier {
            3
        } else if world == 4
            && total_vram >= (90usize << 30)
            && total_vram <= (105usize << 30)
        {
            if dspark.as_ref().map(|d| !d.ep_sharded).unwrap_or(false) {
                5
            } else {
                10
            }
        } else {
            18
        };
        let kv_reserve_bytes: usize = std::env::var("COCOON_KV_RESERVE_GB")
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
            .unwrap_or(default_kv_res_gb)
            .clamp(2, 64)
            * (1024 * 1024 * 1024);
        let (now_free, _) = nv
            .drv
            .mem_get_info()
            .unwrap_or((free_vram.saturating_sub(dense_and_mtp_bytes), total_vram));
        let eff_rank_vram = if topology.topology_emulated {
            (now_free.saturating_sub(kv_reserve_bytes)) / world.max(1)
        } else {
            now_free.saturating_sub(kv_reserve_bytes)
        };
        let (r_lo, r_hi) = topology.expert_range(dpep_rank, cfg.n_routed_experts);
        let mut residency_plan = ExpertResidencyPlan::compute(
            eff_rank_vram,
            0,
            cfg.num_hidden_layers,
            r_hi - r_lo,
        );
        if let Ok(ovr) = std::env::var("COCOON_VRAM_EXPERTS_PER_LAYER") {
            if let Ok(v) = ovr.parse::<usize>() {
                residency_plan.vram_experts_per_layer = v.min(residency_plan.local_experts_per_layer);
                residency_plan.host_experts_per_layer =
                    residency_plan.local_experts_per_layer - residency_plan.vram_experts_per_layer;
            }
        }
        let dma_ring_slots = if residency_plan.host_experts_per_layer > 0 {
            if is_32g_tier { 16 } else { 24 }
        } else {
            0
        };
        let vram_per_layer = residency_plan.vram_experts_per_layer;

        // Wave-5 Load-Time `gate_bias` Snake-Balanced EP Sharding (Lean 4 Theorem 30 — deterministic on all ranks!)
        topology.apply_gate_bias_snake(&gate_biases_host);
        let cyclic_ep = topology.cyclic_ep;
        // Wave-12g (Theorem 93): Hopper 4,120 GB/s pre-unpacked FP8 E4M3 routed expert slabs on 8x H200
        // (65.26 GiB base + 16 EPLB swap slots = 87.01 GiB, leaving 42.7 GiB free VRAM; 0-ULP vs MXFP4!).
        let use_hopper_fp8_experts = {
            let env = std::env::var("COCOON_HOPPER_FP8_EXPERTS").ok();
            let auto = nv.has_dsv41_sm90a_fp8_e4m3_moe()
                && dpep_fabric.as_ref().map(|f| f.gpu_a2a_enabled).unwrap_or(false)
                && world >= 8
                && residency_plan.is_all_vram()
                && vram_per_layer <= 48
                && total_vram >= (120usize << 30)
                && !topology.topology_emulated;
            match env.as_deref() {
                Some("0") => false,
                Some("1") => nv.has_dsv41_sm90a_fp8_e4m3_moe() && residency_plan.is_all_vram(),
                _ => auto,
            }
        };
        let mut eplb_extra = if residency_plan.is_all_vram() {
            dpep_fabric
                .as_ref()
                .map(|f| f.compute_eplb_extra_for_vram(total_vram))
                .unwrap_or(0)
        } else {
            0
        };
        if use_hopper_fp8_experts {
            eplb_extra = eplb_extra.min(16);
        }
        let t_exp = Instant::now();
        let rank0_experts = load_rank_mxfp4_experts(
            &nv,
            &store,
            "layers",
            cfg.num_hidden_layers,
            cfg.n_routed_experts,
            dpep_rank,
            world,
            cyclic_ep,
            topology.snake_owner.clone(),
            topology.snake_local.clone(),
            topology.snake_global.clone(),
            vram_per_layer,
            dma_ring_slots,
            eplb_extra,
            use_hopper_fp8_experts,
        )?;
        if rank0_experts.fp8_e4m3_experts && dpep_rank == 0 {
            eprintln!(
                "[dsv41] Wave-12g Hopper FP8-E4M3 expert slabs ACTIVE: {} base + {} EPLB slots/L = {:.2} GiB VRAM (0-ULP)",
                vram_per_layer,
                eplb_extra,
                rank0_experts.vram_bytes() as f64 / (1024.0 * 1024.0 * 1024.0),
            );
        }

        let ep_pool = if world > 1 && dpep_fabric.is_none() {
            let store_arc = Arc::clone(&store);
            let n_layers = cfg.num_hidden_layers;
            let n_experts = cfg.n_routed_experts;
            let s_ow = topology.snake_owner.clone();
            let s_lc = topology.snake_local.clone();
            let s_gl = topology.snake_global.clone();
            let pool = PcieEpWorkerPool::spawn(
                &nv.drv,
                topology.clone(),
                max_m,
                cfg.hidden_size,
                cfg.moe_intermediate_size,
                cfg.num_experts_per_tok,
                move |rank, ord| {
                    let w_nv = CocoonNvBackend::init(ord)?;
                    let w_store = load_rank_mxfp4_experts(
                        &w_nv,
                        &store_arc,
                        "layers",
                        n_layers,
                        n_experts,
                        rank,
                        world,
                        cyclic_ep,
                        s_ow.clone(),
                        s_lc.clone(),
                        s_gl.clone(),
                        vram_per_layer,
                        dma_ring_slots,
                        0,
                        false,
                    )?;
                    Ok((w_nv, w_store))
                },
            )?;
            Some(pool)
        } else {
            None
        };
        let exp_s = t_exp.elapsed().as_secs_f64();

        // 4. Open Engram runtime (`layers.1` & `layers.14` FP8+UE8M0 tables off DDR5/OS page cache)
        let engram = EngramRuntime::open(Arc::clone(&store), &cfg, engram_map)?.map(Arc::new);
        let engram_worker = engram.as_ref().and_then(|e| {
            if spawn_engram_prefetch {
                e.spawn_background_prefetch();
            }
            if cfg.engram_layer_ids.len() == 2 {
                Some(PersistentEngramWorker::spawn(Arc::clone(e)))
            } else {
                None
            }
        });

        // 5. Allocate unified batch scratch buffers in `dense_arena`
        let dim = cfg.hidden_size;
        let inter = cfg.moe_intermediate_size;
        let topk = cfg.num_experts_per_tok;
        let max_pairs = max_m * topk;
        let max_m_all = if dpep_fabric.is_some() { max_m * world } else { max_m };
        let max_pairs_all = max_m_all * topk;
        let max_comp_r1 = max_seq_len;
        let max_comp_r2 = max_seq_len / 2;

        let d_tok_ids = dense_arena.alloc(&nv.drv, max_m * 4)?;
        let d_h_a = dense_arena.alloc(&nv.drv, max_m * 4 * dim * 4)?;
        let d_h_b = dense_arena.alloc(&nv.drv, max_m * 4 * dim * 4)?;
        let d_raw_mix = dense_arena.alloc(&nv.drv, max_m * 24 * 4)?;
        let d_pre_a = dense_arena.alloc(&nv.drv, max_m * 4 * 4)?;
        let d_pre_b = dense_arena.alloc(&nv.drv, max_m * 4 * 4)?;
        let d_post = dense_arena.alloc(&nv.drv, max_m * 4 * 4)?;
        let d_comb = dense_arena.alloc(&nv.drv, max_m * 16 * 4)?;
        let d_x = dense_arena.alloc(&nv.drv, max_m * dim * 4)?;
        let d_act_q = dense_arena.alloc(&nv.drv, max_m * 32768)?;
        let d_act_s = dense_arena.alloc(&nv.drv, max_m * 1024)?;
        let d_qa = dense_arena.alloc(&nv.drv, max_m * cfg.q_lora_rank * 4)?;
        let d_q = dense_arena.alloc(&nv.drv, max_m * cfg.num_attention_heads * cfg.head_dim * 4)?;
        let d_kv = dense_arena.alloc(&nv.drv, max_m * cfg.head_dim * 4)?;
        let d_attn_o = dense_arena.alloc(&nv.drv, max_m * cfg.num_attention_heads * cfg.head_dim * 4)?;
        let d_wo_u = dense_arena.alloc(&nv.drv, max_m * cfg.o_groups * cfg.o_lora_rank * 4)?;
        let d_sub_out = dense_arena.alloc(&nv.drv, max_m * dim * 4)?;
        let d_comp_wkv_tmp = dense_arena.alloc(&nv.drv, max_m * cfg.head_dim * 4)?;
        let d_comp_wg_tmp = dense_arena.alloc(&nv.drv, max_m * cfg.head_dim * 4)?;
        let d_ver_comp_kv = dense_arena.alloc(&nv.drv, 3 * max_m * cfg.head_dim * 4)?;
        let d_ver_comp_g = dense_arena.alloc(&nv.drv, 3 * max_m * cfg.head_dim * 4)?;
        let d_comp_raw_kv = dense_arena.alloc(&nv.drv, 2 * max_m * cfg.head_dim * 4)?;
        let d_comp_raw_g = dense_arena.alloc(&nv.drv, 2 * max_m * cfg.head_dim * 4)?;
        let d_comp_lat = dense_arena.alloc(&nv.drv, max_m * cfg.head_dim * 4)?;
        let d_comp_pk_tmp = dense_arena.alloc(&nv.drv, max_m * DSV41_FP4_PK_ROW_BYTES)?;
        let d_comp_sc_tmp = dense_arena.alloc(&nv.drv, max_m * DSV41_FP4_SC_ROW_BYTES)?;
        let d_idx_k_tmp = dense_arena.alloc(&nv.drv, max_m * cfg.index_head_dim * 4)?;
        let d_idx_q = dense_arena.alloc(&nv.drv, max_m * cfg.index_n_heads * cfg.index_head_dim * 4)?;
        let d_idx_w = dense_arena.alloc(&nv.drv, max_m * cfg.index_n_heads * 4)?;
        let d_idx_scores = dense_arena.alloc(&nv.drv, max_m * max_comp_r1.min(65536) * 4)?;
        let d_batch_c_idx = dense_arena.alloc(&nv.drv, max_m * cfg.index_topk * 4)?;
        let d_comp_unpack = dense_arena.alloc(&nv.drv, max_m * cfg.index_topk * cfg.head_dim * 4)?;
        let d_slot_desc = dense_arena.alloc(&nv.drv, max_m * std::mem::size_of::<Dsv41BatchSlotDesc>())?;
        let d_fp4_desc = dense_arena.alloc(&nv.drv, max_m * std::mem::size_of::<Dsv41Fp4GatherDesc>())?;
        let d_copy_pairs = dense_arena.alloc(&nv.drv, 6 * max_m * 16)?;
        let d_eng_q = dense_arena.alloc(&nv.drv, max_m * 6144)?;
        let d_eng_s = dense_arena.alloc(&nv.drv, max_m * 192)?;
        let d_eng_in = dense_arena.alloc(&nv.drv, max_m * 6144 * 4)?;
        let d_eng_kv = dense_arena.alloc(&nv.drv, max_m * 25600 * 4)?;
        // 2-layer raw FP8+UE8M0 pinned Engram staging `[L1, L14]` (3.88x smaller DMA, GPU 0-ULP decode!)
        let eng_q_pinned = nv.drv.alloc_pinned_host(2 * max_m * 6144)?;
        let eng_s_pinned = nv.drv.alloc_pinned_host(2 * max_m * 192)?;
        let d_router_logits = dense_arena.alloc(&nv.drv, max_m * cfg.n_routed_experts * 4)?;
        let d_topk_idx = dense_arena.alloc(&nv.drv, max_pairs * 4)?;
        let d_topk_w = dense_arena.alloc(&nv.drv, max_pairs * 4)?;
        let d_shared_g = dense_arena.alloc(&nv.drv, max_m * inter * 4)?;
        let d_shared_u = dense_arena.alloc(&nv.drv, max_m * inter * 4)?;
        let d_shared_q = dense_arena.alloc(&nv.drv, max_m * inter)?;
        let d_shared_s = dense_arena.alloc(&nv.drv, max_m * (inter / 32))?;
        let d_shared_out = dense_arena.alloc(&nv.drv, max_m * dim * 4)?;
        let bf16_sk_part_bytes = 8 * max_m * 512 * 4;
        let d_bf16_sk_part = dense_arena.alloc(&nv.drv, bf16_sk_part_bytes)?;
        let (d_fp8_sk_part, fp8_sk_part_bytes) = if nv.has_dsv41_sm90a_fp8_sk4() {
            let sz = 64 * 1024 * 1024usize;
            (dense_arena.alloc(&nv.drv, sz)?, sz)
        } else {
            (0, 0)
        };
        let d_tasks = dense_arena.alloc(&nv.drv, cfg.n_routed_experts * std::mem::size_of::<Dsv41Mxfp4ExpertTask>())?;
        let d_tiles = dense_arena.alloc(&nv.drv, (max_pairs_all + cfg.n_routed_experts) * 4)?;
        let d_pair_tok = dense_arena.alloc(&nv.drv, max_pairs_all * 4)?;
        let d_pair_slot = dense_arena.alloc(&nv.drv, max_pairs_all * 4)?;
        let d_pair_w = dense_arena.alloc(&nv.drv, max_pairs_all * 4)?;
        let d_mid_q = dense_arena.alloc(&nv.drv, max_pairs_all * inter)?;
        let d_mid_s = dense_arena.alloc(&nv.drv, max_pairs_all * (inter / 32))?;
        let d_slots_out = dense_arena.alloc(&nv.drv, max_pairs * dim * 4)?;
        let (d_peer_compact, d_peer_idx) = if world > 1 {
            (
                dense_arena.alloc(&nv.drv, max_pairs_all * dim * 4)?,
                dense_arena.alloc(&nv.drv, max_pairs_all * 4)?,
            )
        } else {
            (0, 0)
        };
        let (d_all_act_q, d_all_act_s, d_all_slots_out) = if dpep_fabric.is_some() {
            (
                dense_arena.alloc(&nv.drv, max_m_all * dim)?,
                dense_arena.alloc(&nv.drv, max_m_all * (dim / 32))?,
                dense_arena.alloc(&nv.drv, max_pairs_all * dim * 4)?,
            )
        } else {
            (0, 0, 0)
        };
        let (
            d_a2a_step_desc,
            d_a2a_all_ti,
            d_a2a_all_tw,
            d_a2a_tiles_b8,
            d_a2a_tiles_b16,
            d_a2a_tiles_b32,
            d_a2a_tiles_b64,
            d_a2a_cnt,
            d_a2a_pair_meta,
            d_a2a_g2l_tables,
            d_a2a_owner_tables,
            d_a2a_exp_bases,
            d_a2a_hist,
            pin_a2a_step_desc,
        ) = if let Some(ref fab) = dpep_fabric {
            if rank0_experts.vram_per_layer == rank0_experts.local_experts_per_layer {
                let nl = cfg.num_hidden_layers;
                let n_exp = cfg.n_routed_experts;
                let total_slots = rank0_experts.total_vram_slots_per_layer();
                let mut h_g2l = vec![-1i16; nl * n_exp];
                let mut h_own = vec![0u8; nl * n_exp * 8];
                let mut h_eb = vec![0u64; nl * total_slots];
                for l in 0..nl {
                    for e in 0..n_exp {
                        if let Some(le) = rank0_experts.map_global_to_local(l, e) {
                            h_g2l[l * n_exp + e] = le as i16;
                        }
                        let prim = topology.expert_owner(l, e, n_exp) as u8;
                        for sr in 0..8 {
                            h_own[(l * n_exp + e) * 8 + sr] = prim;
                        }
                    }
                    for sl in 0..total_slots {
                        h_eb[l * total_slots + sl] = rank0_experts.slot_device_ptr(l, sl);
                    }
                }
                fab.register_eplb_expert_store(dpep_rank, &rank0_experts, &h_g2l);
                let d_sd = dense_arena.alloc(&nv.drv, 128)?;
                let d_ati = dense_arena.alloc(&nv.drv, max_pairs_all * 4)?;
                let d_atw = dense_arena.alloc(&nv.drv, max_pairs_all * 4)?;
                let d_t8 = dense_arena.alloc(&nv.drv, (max_pairs_all / 8 + total_slots + 8) * 4)?;
                let d_t16 = dense_arena.alloc(&nv.drv, (max_pairs_all / 16 + total_slots + 8) * 4)?;
                let d_t32 = dense_arena.alloc(&nv.drv, (max_pairs_all / 17 + total_slots + 8) * 4)?;
                let d_t64 = dense_arena.alloc(&nv.drv, (max_pairs_all / 33 + 8) * 4)?;
                let d_cnt = dense_arena.alloc(&nv.drv, 5 * 4)?;
                let d_pm = dense_arena.alloc(&nv.drv, max_pairs_all * 8)?;
                let d_g2l = dense_arena.upload(&nv.drv, &h_g2l)?;
                let d_own = dense_arena.upload(&nv.drv, &h_own)?;
                let d_eb = dense_arena.upload(&nv.drv, &h_eb)?;
                let d_hist = dense_arena.upload(&nv.drv, &vec![0u32; nl * n_exp])?;
                let pin_sd = nv.drv.alloc_pinned_host(128)?;
                (d_sd, d_ati, d_atw, d_t8, d_t16, d_t32, d_t64, d_cnt, d_pm, d_g2l, d_own, d_eb, d_hist, Some(pin_sd))
            } else {
                (0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, None)
            }
        } else {
            (0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, None)
        };
        let d_taps = dense_arena.alloc(&nv.drv, max_m * 3 * dim * 4)?;
        let d_logits = dense_arena.alloc(&nv.drv, max_m * cfg.vocab_size * 4)?;
        let d_am_vals = dense_arena.alloc(&nv.drv, max_m * 64 * 4)?;
        let d_am_idxs = dense_arena.alloc(&nv.drv, max_m * 64 * 4)?;
        let d_conf_probs = dense_arena.alloc(&nv.drv, max_m * 4)?;
        let gpu_sampler = GpuLogitsSampler::alloc(&nv, max_m)?;

        let pin_topk_idx = nv.drv.alloc_pinned_host(max_pairs * 4)?;
        let pin_topk_w = nv.drv.alloc_pinned_host(max_pairs * 4)?;
        let pin_act_q = nv.drv.alloc_pinned_host(max_m * dim)?;
        let pin_act_s = nv.drv.alloc_pinned_host(max_m * (dim / 32))?;
        let pin_stage = DpEpPinnedStage::alloc(
            &nv.drv,
            max_m,
            max_pairs_all,
            residency_plan.local_experts_per_layer,
        )?;
        let tbo_env = std::env::var("COCOON_DPEP_TBO").ok();
        let tbo_enabled = dpep_fabric.is_some()
            && match tbo_env.as_deref() {
                Some("0") => false,
                Some("1") => true,
                _ => world >= 8,
            };
        let tbo_bufs = if tbo_enabled {
            let max_m_tbo = (max_m / 2 + 8).min(max_m).max(16);
            let max_pairs_tbo = max_m_tbo * topk;
            let max_m_all_tbo = max_m_tbo * world;
            let max_pairs_all_tbo = max_m_all_tbo * topk;
            let comm_stream_b = nv.drv.create_stream()?;
            let ev_b_act_ready = nv.drv.create_fast_event()?;
            let ev_b_rx_ready = nv.drv.create_fast_event()?;
            Some(TboPipeBufs {
                max_m_tbo,
                comm_stream_b,
                ev_b_act_ready,
                ev_b_rx_ready,
                d_h_a_b: dense_arena.alloc(&nv.drv, max_m_tbo * 4 * dim * 4)?,
                d_h_b_b: dense_arena.alloc(&nv.drv, max_m_tbo * 4 * dim * 4)?,
                d_pre_a_b: dense_arena.alloc(&nv.drv, max_m_tbo * 4 * 4)?,
                d_pre_b_b: dense_arena.alloc(&nv.drv, max_m_tbo * 4 * 4)?,
                d_post_b: dense_arena.alloc(&nv.drv, max_m_tbo * 4 * 4)?,
                d_comb_b: dense_arena.alloc(&nv.drv, max_m_tbo * 16 * 4)?,
                d_act_q_b: dense_arena.alloc(&nv.drv, max_m_tbo * 32768)?,
                d_act_s_b: dense_arena.alloc(&nv.drv, max_m_tbo * 1024)?,
                d_topk_idx_b: dense_arena.alloc(&nv.drv, max_pairs_tbo * 4)?,
                d_topk_w_b: dense_arena.alloc(&nv.drv, max_pairs_tbo * 4)?,
                d_shared_g_b: dense_arena.alloc(&nv.drv, max_m_tbo * inter * 4)?,
                d_shared_out_b: dense_arena.alloc(&nv.drv, max_m_tbo * dim * 4)?,
                d_slots_out_b: dense_arena.alloc(&nv.drv, max_pairs_tbo * dim * 4)?,
                d_all_act_q_b: dense_arena.alloc(&nv.drv, max_m_all_tbo * dim)?,
                d_all_act_s_b: dense_arena.alloc(&nv.drv, max_m_all_tbo * (dim / 32))?,
                d_peer_compact_b: dense_arena.alloc(&nv.drv, max_pairs_all_tbo * dim * 4)?,
                d_peer_idx_b: dense_arena.alloc(&nv.drv, max_pairs_all_tbo * 4)?,
                d_tasks_b: dense_arena.alloc(&nv.drv, cfg.n_routed_experts * std::mem::size_of::<Dsv41Mxfp4ExpertTask>())?,
                d_tiles_b: dense_arena.alloc(&nv.drv, (max_pairs_all_tbo + cfg.n_routed_experts) * 4)?,
                d_pair_tok_b: dense_arena.alloc(&nv.drv, max_pairs_all_tbo * 4)?,
                d_pair_slot_b: dense_arena.alloc(&nv.drv, max_pairs_all_tbo * 4)?,
                d_pair_w_b: dense_arena.alloc(&nv.drv, max_pairs_all_tbo * 4)?,
                state_a: TboPipeExchangeState::new(max_pairs_all_tbo, max_m_all_tbo),
                state_b: TboPipeExchangeState::new(max_pairs_all_tbo, max_m_all_tbo),
            })
        } else {
            None
        };
        let lfu_warmup_toks = std::env::var("COCOON_LFU_WARMUP_TOKS")
            .ok()
            .and_then(|s| s.parse::<u64>().ok())
            .unwrap_or(0);

        let vram_allocated_bytes = dense_arena.reserved_bytes()
            + rank0_experts.vram_bytes()
            + dspark.as_ref().map(|d| d.experts.vram_bytes()).unwrap_or(0);

        let mut eng = Self {
            nv,
            cfg,
            vram_allocated_bytes,
            prefill_chunk,
            max_seq_len,
            topology,
            residency_plan,
            stream,
            comm_stream,
            ev_act_ready,
            ev_rx_ready,
            dense_arena,
            kv_arena: VramArena::new(64 * 1024 * 1024),
            snap_arena: VramArena::new(64 * 1024 * 1024),
            d_embed_bf16,
            d_final_norm,
            head,
            d_rope_plain_cos,
            d_rope_plain_sin,
            d_rope_comp_cos,
            d_rope_comp_sin,
            d_iota_idx,
            layers,
            rank0_experts,
            ep_pool,
            dpep_rank,
            dpep_fabric,
            engram,
            engram_worker,
            dspark,
            max_m,
            max_batch: 0,
            max_comp_r2,
            max_comp_r1,
            slots: Vec::new(),
            prefix_snaps: HashMap::new(),
            prefix_lru: Vec::new(),
            prefix_hits: 0,
            prefix_tokens_saved: 0,
            d_tok_ids,
            d_h_a,
            d_h_b,
            d_raw_mix,
            d_pre_a,
            d_pre_b,
            d_post,
            d_comb,
            d_x,
            d_act_q,
            d_act_s,
            d_qa,
            d_q,
            d_kv,
            d_attn_o,
            d_wo_u,
            d_sub_out,
            d_comp_wkv_tmp,
            d_comp_wg_tmp,
            d_ver_comp_kv,
            d_ver_comp_g,
            d_comp_raw_kv,
            d_comp_raw_g,
            d_comp_lat,
            d_comp_pk_tmp,
            d_comp_sc_tmp,
            d_idx_k_tmp,
            d_idx_q,
            d_idx_w,
            d_idx_scores,
            d_batch_c_idx,
            d_comp_unpack,
            d_slot_desc,
            d_fp4_desc,
            d_copy_pairs,
            d_eng_q,
            d_eng_s,
            d_eng_in,
            d_eng_kv,
            eng_q_pinned,
            eng_s_pinned,
            d_router_logits,
            d_bf16_sk_part,
            bf16_sk_part_bytes,
            d_fp8_sk_part,
            fp8_sk_part_bytes,
            d_topk_idx,
            d_topk_w,
            d_shared_g,
            d_shared_u,
            d_shared_q,
            d_shared_s,
            d_shared_out,
            d_tasks,
            d_tiles,
            d_pair_tok,
            d_pair_slot,
            d_pair_w,
            d_mid_q,
            d_mid_s,
            d_slots_out,
            d_peer_compact,
            d_peer_idx,
            d_all_act_q,
            d_all_act_s,
            d_all_slots_out,
            d_a2a_step_desc,
            d_a2a_all_ti,
            d_a2a_all_tw,
            d_a2a_tiles_b8,
            d_a2a_tiles_b16,
            d_a2a_tiles_b32,
            d_a2a_tiles_b64,
            d_a2a_cnt,
            d_a2a_pair_meta,
            d_a2a_g2l_tables,
            d_a2a_owner_tables,
            d_a2a_exp_bases,
            d_a2a_hist,
            pin_a2a_step_desc,
            d_taps,
            d_logits,
            d_am_vals,
            d_am_idxs,
            d_conf_probs,
            gpu_sampler,
            pin_topk_idx,
            pin_topk_w,
            pin_act_q,
            pin_act_s,
            pin_stage,
            tbo_bufs,
            layer_graphs: HashMap::new(),
            moe_a2a_graphs: HashMap::new(),
            dspark_markov_graphs: HashMap::new(),
            eplb_hist_active: false,
            eplb_cached_gen: 0,
            tp_step_active: false,
            lfu_warmup_toks,
            lfu_seen_toks: 0,
            lfu_rebalanced: false,
        };

        eng.batch_prepare_with_cap(1)?;

        let ds_desc = match eng.dspark.as_ref() {
            Some(ds) => format!(
                "ON(k={}, topk={}, ep={}, conf={})",
                ds.block_size,
                ds.draft_topk,
                ds.ep_sharded,
                ds.conf_thresh_override
                    .map(|v| format!("{v:.2}"))
                    .unwrap_or_else(|| "auto".into())
            ),
            None => "OFF".into(),
        };
        let total_s = t0.elapsed().as_secs_f64();
        println!(
            "[dsv41-mxfp4] Loaded official DeepSeek-V4.1-Flash-1214 in {total_s:.2}s (experts {exp_s:.2}s) | EP={} (interconnect={}, emulated={}) | VRAM={:.2} GiB ({}/{} hot experts/L, {} cold DDR5/L) | FP4 KV={} B/tok | Engram={} | DSpark={ds_desc}",
            eng.topology.world_size(),
            eng.topology.interconnect_label,
            eng.topology.topology_emulated,
            eng.vram_allocated_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
            eng.residency_plan.vram_experts_per_layer,
            eng.residency_plan.local_experts_per_layer,
            eng.residency_plan.host_experts_per_layer,
            DSV41_COMPRESSED_KV_BYTES_PER_TOKEN,
            eng.engram.is_some(),
        );
        Ok(eng)
    }

    pub fn gpu_count(&self) -> usize {
        self.topology.world_size()
    }

    pub fn gpu_interconnect_topology(&self) -> &str {
        if self.topology.topology_emulated {
            "pcie_only_emulated"
        } else if self.topology.world_size() > 1 {
            "pcie_only_no_nvlink"
        } else {
            "single_gpu_pcie"
        }
    }

    pub fn max_seq(&self) -> usize {
        self.max_seq_len
    }

    pub fn max_batch(&self) -> usize {
        self.max_batch.max(1)
    }

    /// Wave-7 ring-safe single-slot prefill chunk cap (`DSV41_RING_SIZE - sliding_window = 128`, Lean 4 Theorem 40).
    #[inline]
    fn max_ring_safe_take(&self) -> usize {
        DSV41_RING_SIZE.saturating_sub(self.cfg.sliding_window).max(1)
    }

    pub fn batch_prepare_with_cap(&mut self, req_max_batch: usize) -> Result<usize, BackendError> {
        let target = if req_max_batch == 0 {
            std::env::var("COCOON_MAX_BATCH")
                .ok()
                .and_then(|s| s.parse::<usize>().ok())
                .unwrap_or(DSV41_MAX_BATCH_CAP)
                .clamp(1, DSV41_MAX_BATCH_CAP)
        } else {
            req_max_batch.clamp(1, DSV41_MAX_BATCH_CAP)
        };
        if target <= self.slots.len() {
            self.max_batch = self.slots.len();
            return Ok(self.max_batch);
        }
        let n_layers = self.cfg.num_hidden_layers;
        let hd = self.cfg.head_dim;
        let idim = self.cfg.index_head_dim;
        let ring_bytes = DSV41_RING_SIZE * hd * 4;

        let per_slot_est = n_layers * ring_bytes
            + 3 * self.max_comp_r2 * (DSV41_FP4_PK_ROW_BYTES + DSV41_FP4_SC_ROW_BYTES + idim * 4)
            + self.max_comp_r1 * (DSV41_FP4_PK_ROW_BYTES + DSV41_FP4_SC_ROW_BYTES + idim * 4)
            + 1024 * 1024;
        let (free_vram, _) = self.nv.drv.mem_get_info().unwrap_or((16 << 30, 140 << 30));
        let headroom = 1024 * 1024 * 1024usize;
        let add_cap = free_vram.saturating_sub(headroom) / per_slot_est.max(1);
        let final_target = (self.slots.len() + add_cap).min(target).max(self.slots.len().max(1));

        while self.slots.len() < final_target {
            let mut d_ring_kv = Vec::with_capacity(n_layers);
            for _ in 0..n_layers {
                let p = self.kv_arena.alloc(&self.nv.drv, ring_bytes)?;
                self.nv.drv.memset_zero_async(p, ring_bytes, self.stream)?;
                d_ring_kv.push(p);
            }
            let mut d_comp_pk = [0u64; 4];
            let mut d_comp_sc = [0u64; 4];
            let mut d_comp_idx_k = [0u64; 4];
            for si in 0..4 {
                let rows = if si < 3 { self.max_comp_r2 } else { self.max_comp_r1 };
                d_comp_pk[si] = self.kv_arena.alloc(&self.nv.drv, rows * DSV41_FP4_PK_ROW_BYTES)?;
                d_comp_sc[si] = self.kv_arena.alloc(&self.nv.drv, rows * DSV41_FP4_SC_ROW_BYTES)?;
                d_comp_idx_k[si] = self.kv_arena.alloc(&self.nv.drv, rows * idim * 4)?;
            }
            let mut d_comp_pend_kv = [0u64; 3];
            let mut d_comp_pend_g = [0u64; 3];
            for si in 0..3 {
                d_comp_pend_kv[si] = self.kv_arena.alloc(&self.nv.drv, hd * 4)?;
                d_comp_pend_g[si] = self.kv_arena.alloc(&self.nv.drv, hd * 4)?;
            }
            if let Some(ref mut ds) = self.dspark {
                let mut dr = [0u64; 3];
                for s in 0..3 {
                    let p = self.kv_arena.alloc(&self.nv.drv, ring_bytes)?;
                    self.nv.drv.memset_zero_async(p, ring_bytes, self.stream)?;
                    dr[s] = p;
                }
                let dt = self.kv_arena.alloc(&self.nv.drv, 3 * self.cfg.hidden_size * 4)?;
                ds.slot_rings.push(dr);
                ds.slot_taps.push(dt);
                ds.slot_synced.push(false);
            }
            self.slots.push(SlotKvState {
                active: false,
                pos: 0,
                token_history: Vec::new(),
                d_ring_kv,
                d_comp_pk,
                d_comp_sc,
                d_comp_idx_k,
                d_comp_pend_kv,
                d_comp_pend_g,
            });
        }
        self.nv.drv.sync_stream(self.stream)?;
        self.max_batch = self.slots.len();
        self.vram_allocated_bytes = self.dense_arena.reserved_bytes()
            + self.kv_arena.reserved_bytes()
            + self.snap_arena.reserved_bytes()
            + self.rank0_experts.vram_bytes()
            + self.dspark.as_ref().map(|d| d.experts.vram_bytes()).unwrap_or(0);
        Ok(self.max_batch)
    }

    pub fn batch_reset_slot(&mut self, sid: usize) -> Result<(), BackendError> {
        if sid >= self.slots.len() {
            return Err(BackendError::Shape(format!("slot {sid} >= {}", self.slots.len())));
        }
        self.slots[sid].active = true;
        self.slots[sid].pos = 0;
        self.slots[sid].token_history.clear();
        if let Some(ref mut ds) = self.dspark {
            if sid < ds.slot_synced.len() {
                ds.slot_synced[sid] = false;
            }
        }
        Ok(())
    }

    pub fn batch_free_slot(&mut self, sid: usize) {
        if sid < self.slots.len() {
            self.slots[sid].active = false;
            self.slots[sid].pos = 0;
            self.slots[sid].token_history.clear();
        }
        if let Some(ref mut ds) = self.dspark {
            if sid < ds.slot_synced.len() {
                ds.slot_synced[sid] = false;
            }
        }
    }

    pub fn batch_slot_pos(&self, sid: usize) -> usize {
        self.slots.get(sid).map(|s| s.pos).unwrap_or(0)
    }

    pub fn reset_state(&mut self) -> Result<(), BackendError> {
        for sid in 0..self.slots.len() {
            self.batch_free_slot(sid);
        }
        Ok(())
    }

    fn hash_prefix(tokens: &[u32]) -> u64 {
        let mut h = 0xcbf2_9ce4_8422_2325u64;
        for &t in tokens {
            h ^= t as u64;
            h = h.wrapping_mul(0x0000_0100_0000_01b3);
        }
        h
    }

    pub fn batch_try_restore_prefix(
        &mut self,
        sid: usize,
        prompt_tokens: &[u32],
    ) -> Result<usize, BackendError> {
        if sid >= self.slots.len() || prompt_tokens.len() < 16 {
            return Ok(0);
        }
        let mut best_key: Option<u64> = None;
        let mut best_len = 0usize;
        for (&k, snap) in &self.prefix_snaps {
            let slen = snap.tokens.len();
            if slen < prompt_tokens.len()
                && slen > best_len
                && prompt_tokens[..slen] == snap.tokens[..]
            {
                best_len = slen;
                best_key = Some(k);
            }
        }
        let Some(key) = best_key else {
            return Ok(0);
        };
        let snap = &self.prefix_snaps[&key];
        let ring_bytes = DSV41_RING_SIZE * self.cfg.head_dim * 4;
        for l in 0..self.cfg.num_hidden_layers {
            self.nv.drv.copy_dtod_async(
                self.slots[sid].d_ring_kv[l],
                snap.d_ring_kv[l],
                ring_bytes,
                self.stream,
            )?;
        }
        for si in 0..4 {
            let rows = snap.comp_rows[si];
            if rows > 0 {
                self.nv.drv.copy_dtod_async(
                    self.slots[sid].d_comp_pk[si],
                    snap.d_comp_pk[si],
                    rows * DSV41_FP4_PK_ROW_BYTES,
                    self.stream,
                )?;
                self.nv.drv.copy_dtod_async(
                    self.slots[sid].d_comp_sc[si],
                    snap.d_comp_sc[si],
                    rows * DSV41_FP4_SC_ROW_BYTES,
                    self.stream,
                )?;
                self.nv.drv.copy_dtod_async(
                    self.slots[sid].d_comp_idx_k[si],
                    snap.d_comp_idx_k[si],
                    rows * self.cfg.index_head_dim * 4,
                    self.stream,
                )?;
            }
        }
        for si in 0..3 {
            self.nv.drv.copy_dtod_async(
                self.slots[sid].d_comp_pend_kv[si],
                snap.d_comp_pend_kv[si],
                self.cfg.head_dim * 4,
                self.stream,
            )?;
            self.nv.drv.copy_dtod_async(
                self.slots[sid].d_comp_pend_g[si],
                snap.d_comp_pend_g[si],
                self.cfg.head_dim * 4,
                self.stream,
            )?;
        }
        self.slots[sid].active = true;
        self.slots[sid].pos = snap.pos;
        self.slots[sid].token_history = snap.tokens.clone();
        if let Some(ref mut ds) = self.dspark {
            if sid < ds.slot_synced.len() {
                ds.slot_synced[sid] = false;
            }
        }
        self.prefix_hits += 1;
        self.prefix_tokens_saved += best_len as u64;
        Ok(best_len)
    }

    pub fn batch_snapshot_prefix(
        &mut self,
        sid: usize,
        prefix_tokens: &[u32],
    ) -> Result<bool, BackendError> {
        if sid >= self.slots.len() || prefix_tokens.len() < 16 || self.slots[sid].pos != prefix_tokens.len() {
            return Ok(false);
        }
        let key = Self::hash_prefix(prefix_tokens);
        if self.prefix_snaps.contains_key(&key) {
            return Ok(true);
        }
        if self.prefix_snaps.len() >= DSV41_MAX_PREFIX_ENTRIES {
            return Ok(false);
        }
        let (free_vram, _) = self.nv.drv.mem_get_info().unwrap_or((0, 0));
        if free_vram < 2 * 1024 * 1024 * 1024 {
            return Ok(false);
        }
        let pos = self.slots[sid].pos;
        let comp_rows = [pos / 2, pos / 2, pos / 2, pos];
        let ring_bytes = DSV41_RING_SIZE * self.cfg.head_dim * 4;
        let mut d_ring_kv = Vec::with_capacity(self.cfg.num_hidden_layers);
        for l in 0..self.cfg.num_hidden_layers {
            let p = self.snap_arena.alloc(&self.nv.drv, ring_bytes)?;
            self.nv.drv.copy_dtod_async(p, self.slots[sid].d_ring_kv[l], ring_bytes, self.stream)?;
            d_ring_kv.push(p);
        }
        let mut d_comp_pk = [0u64; 4];
        let mut d_comp_sc = [0u64; 4];
        let mut d_comp_idx_k = [0u64; 4];
        for si in 0..4 {
            let rows = comp_rows[si].max(1);
            d_comp_pk[si] = self.snap_arena.alloc(&self.nv.drv, rows * DSV41_FP4_PK_ROW_BYTES)?;
            d_comp_sc[si] = self.snap_arena.alloc(&self.nv.drv, rows * DSV41_FP4_SC_ROW_BYTES)?;
            d_comp_idx_k[si] = self.snap_arena.alloc(&self.nv.drv, rows * self.cfg.index_head_dim * 4)?;
            if comp_rows[si] > 0 {
                self.nv.drv.copy_dtod_async(d_comp_pk[si], self.slots[sid].d_comp_pk[si], comp_rows[si] * DSV41_FP4_PK_ROW_BYTES, self.stream)?;
                self.nv.drv.copy_dtod_async(d_comp_sc[si], self.slots[sid].d_comp_sc[si], comp_rows[si] * DSV41_FP4_SC_ROW_BYTES, self.stream)?;
                self.nv.drv.copy_dtod_async(d_comp_idx_k[si], self.slots[sid].d_comp_idx_k[si], comp_rows[si] * self.cfg.index_head_dim * 4, self.stream)?;
            }
        }
        let mut d_comp_pend_kv = [0u64; 3];
        let mut d_comp_pend_g = [0u64; 3];
        for si in 0..3 {
            d_comp_pend_kv[si] = self.snap_arena.alloc(&self.nv.drv, self.cfg.head_dim * 4)?;
            d_comp_pend_g[si] = self.snap_arena.alloc(&self.nv.drv, self.cfg.head_dim * 4)?;
            self.nv.drv.copy_dtod_async(d_comp_pend_kv[si], self.slots[sid].d_comp_pend_kv[si], self.cfg.head_dim * 4, self.stream)?;
            self.nv.drv.copy_dtod_async(d_comp_pend_g[si], self.slots[sid].d_comp_pend_g[si], self.cfg.head_dim * 4, self.stream)?;
        }
        self.prefix_snaps.insert(
            key,
            PrefixSnapshot {
                tokens: prefix_tokens.to_vec(),
                pos,
                d_ring_kv,
                d_comp_pk,
                d_comp_sc,
                d_comp_idx_k,
                d_comp_pend_kv,
                d_comp_pend_g,
                comp_rows,
            },
        );
        self.prefix_lru.push(key);
        Ok(true)
    }

    pub fn reset_prefix_cache(&mut self) -> (usize, usize) {
        let evicted = self.prefix_snaps.len();
        self.prefix_snaps.clear();
        self.prefix_lru.clear();
        self.snap_arena.free_all(&self.nv.drv);
        (evicted, 0)
    }

    pub fn kv_pool_stats(&self) -> (usize, usize, usize, usize) {
        let total = self.max_batch;
        let used = self.slots.iter().filter(|s| s.active).count();
        let free = total.saturating_sub(used);
        (total, free, self.prefix_snaps.len(), self.prefix_snaps.len())
    }

    pub fn batch_mtp_active(&self) -> bool {
        self.dspark.is_some()
    }

    pub fn batch_spec_max_b(&self, any_lse: bool) -> usize {
        let cap = self.dspark.as_ref().map(|d| d.max_b).unwrap_or(0);
        if any_lse { cap.min(4) } else { cap }
    }

    pub fn batch_spec_max_k(&self) -> usize {
        self.dspark.as_ref().map(|d| d.block_size).unwrap_or(0)
    }

    pub fn spec_telemetry_json(&self) -> String {
        if let Some(ref ds) = self.dspark {
            let mean_acc = if ds.steps_total > 0 {
                1.0 + (ds.accepted_tokens_total as f64) / (ds.steps_total as f64)
            } else {
                1.0
            };
            format!(
                r#"{{"drafter":"dspark_mxfp4","block_size":{},"steps_total":{},"draft_tokens":{},"accepted_tokens":{},"mean_accepted_length":{:.4}}}"#,
                ds.block_size, ds.steps_total, ds.draft_tokens_total, ds.accepted_tokens_total, mean_acc
            )
        } else {
            r#"{"drafter":"none","steps_total":0}"#.to_string()
        }
    }

    pub fn dspark_stats(&self) -> (u64, u64, u64) {
        if let Some(ref ds) = self.dspark {
            (ds.steps_total, ds.draft_tokens_total, ds.accepted_tokens_total)
        } else {
            (0, 0, 0)
        }
    }

    pub fn reset_spec_telemetry(&mut self) {
        if let Some(ref mut ds) = self.dspark {
            ds.steps_total = 0;
            ds.draft_tokens_total = 0;
            ds.accepted_tokens_total = 0;
        }
    }

    #[inline]
    fn launch_fp8_linear(
        &self,
        lin: &Fp8LinearGpu,
        d_x: CuDevicePtr,
        d_out: CuDevicePtr,
        m: u32,
    ) -> Result<(), BackendError> {
        self.nv.launch_dsv41_mxfp4_quant_act_b32(
            d_x,
            self.d_act_q,
            self.d_act_s,
            m,
            lin.k,
            self.stream,
        )?;
        self.nv.launch_dsv41_fp8_b32_gemm_sk4(
            self.d_act_q,
            self.d_act_s,
            lin.d_w,
            lin.d_s,
            d_out,
            self.d_fp8_sk_part,
            self.fp8_sk_part_bytes,
            m,
            lin.n,
            lin.k,
            self.stream,
        )
    }

    fn invalidate_moe_a2a_graphs(&mut self) {
        for (_, vec) in self.moe_a2a_graphs.drain() {
            for exec in vec.into_iter().flatten() {
                self.nv.drv.destroy_graph_exec(exec);
            }
        }
    }

    fn run_eplb_rebalance(
        &mut self,
        fab: &PcieAllToAllFabric,
        tag: &str,
    ) -> Result<(), BackendError> {
        let old_gen = self.eplb_cached_gen;
        let new_gen = fab.apply_eplb_rebalance(
            self.dpep_rank,
            self.cfg.num_hidden_layers,
            &self.nv,
            &self.rank0_experts,
            self.stream,
            self.d_a2a_hist,
            self.d_a2a_g2l_tables,
            self.d_a2a_owner_tables,
            self.d_a2a_exp_bases,
            tag,
        )?;
        if new_gen != old_gen {
            self.invalidate_moe_a2a_graphs();
            self.eplb_cached_gen = new_gen;
        }
        if self.dpep_rank == 0 && self.d_a2a_hist != 0 {
            self.nv.drv.memset_zero_async(
                self.d_a2a_hist,
                self.cfg.num_hidden_layers * self.cfg.n_routed_experts * 4,
                self.stream,
            )?;
        }
        Ok(())
    }

    fn forward_tokens_core(
        &mut self,
        items: &[(usize, usize, u32)],
        compute_logits_rows: Option<&[u32]>,
        capture_taps: bool,
    ) -> Result<(), BackendError> {
        let m = items.len();
        // Wave-5/12 TBO DualPipe lock-step consensus BEFORE `if m == 0` so all `w` ranks agree with 0 deadlocks!
        if let Some(fab) = self.dpep_fabric.clone() {
            // Wave-12/12c (Lean 4 Theorems 80 & 86): on Hopper with GPU A2A enabled, keep prefill
            // chunks (<=256) on GPU A2A so prefill populates the EPLB histogram and avoids TBO's 2x reads!
            let tbo_min_m = if std::env::var("COCOON_DPEP_TBO").ok().as_deref() == Some("1") {
                16
            } else if self.nv.use_hopper_wgmma && fab.gpu_a2a_enabled {
                512
            } else if self.nv.use_hopper_wgmma {
                256
            } else {
                128
            };
            let (can_tbo, split_idx) = if self.tp_step_active {
                (false, 0)
            } else if let Some(ref tb) = self.tbo_bufs {
                if m >= tbo_min_m {
                    // Find a clean sequence boundary near `m / 2` so all tokens of any `sid` stay in the same pipe!
                    let mut sp = m / 2;
                    while sp < m && items[sp].0 == items[sp - 1].0 {
                        sp += 1;
                    }
                    if sp >= m {
                        sp = m / 2;
                        while sp > 0 && items[sp].0 == items[sp - 1].0 {
                            sp -= 1;
                        }
                    }
                    let ok = sp >= 8
                        && sp <= tb.max_m_tbo
                        && (m - sp) >= 8
                        && (m - sp) <= tb.max_m_tbo
                        && !items[..sp].iter().any(|x| items[sp..].iter().any(|y| y.0 == x.0));
                    (ok, sp)
                } else {
                    (false, 0)
                }
            } else {
                (false, 0)
            };
            if fab.sync_all_vote(self.dpep_rank, can_tbo) {
                return self.forward_tokens_core_tbo(items, split_idx, compute_logits_rows, capture_taps);
            }
        }
        // Wave-12 GPU-Direct Zero-CPU-Sync All-to-All step consensus (1 CPU rendezvous BEFORE Layer 0, 0 inside layers!).
        let gpu_a2a_plan = if let Some(fab) = self.dpep_fabric.clone() {
            let my_ok = fab.gpu_a2a_ready_for_rank(self.dpep_rank)
                && self.nv.has_dsv41_gpu_a2a()
                && self.nv.has_dsv41_sm90a_moe_bm16()
                && self.d_a2a_step_desc != 0
                && self.rank0_experts.vram_per_layer == self.rank0_experts.local_experts_per_layer
                && !self.tp_step_active
                && m <= fab.gpu_a2a_max_m;
            if fab.sync_all_vote(self.dpep_rank, my_ok) {
                let allow_comp = !capture_taps
                    && compute_logits_rows.map(|r| r.len() == m).unwrap_or(false);
                let plan = fab.begin_gpu_a2a_step(self.dpep_rank, m, allow_comp)?;
                if let Some(ref mut pbuf) = self.pin_a2a_step_desc {
                    let bytes = unsafe {
                        std::slice::from_raw_parts(
                            &plan.step_desc as *const cocoon_nv::ptx_dsv41_a2a::Dsv41GpuA2aStepDesc as *const u8,
                            128,
                        )
                    };
                    pbuf.as_mut_slice()[..128].copy_from_slice(bytes);
                    unsafe {
                        self.nv.drv.upload_async_raw(self.d_a2a_step_desc, pbuf.as_ptr(), 128, self.stream)?;
                    }
                }
                Some(plan)
            } else {
                None
            }
        } else {
            None
        };
        if m == 0 {
            if let Some(fab) = self.dpep_fabric.clone() {
                let inter = self.cfg.moe_intermediate_size;
                let topk = self.cfg.num_experts_per_tok;
                let swiglu_lim = self.cfg.swiglu_limit;
                let prof_any = std::env::var("COCOON_DPEP_PROFILE").ok().as_deref() == Some("1");
                let mut ep_sub = DpEpSubProfile::default();
                if let Some(ref plan) = gpu_a2a_plan {
                    let n_exp = self.cfg.n_routed_experts;
                    let total_slots = self.rank0_experts.total_vram_slots_per_layer();
                    for l in 0..self.layers.len() {
                        fab.exchange_moe_layer_gpu_a2a(
                            plan,
                            self.dpep_rank,
                            l,
                            0,
                            inter,
                            topk,
                            swiglu_lim,
                            total_slots,
                            &self.nv,
                            self.stream,
                            self.comm_stream,
                            self.ev_act_ready,
                            self.ev_rx_ready,
                            self.d_a2a_step_desc,
                            self.d_a2a_g2l_tables + ((l * n_exp) * 2) as u64,
                            self.d_a2a_owner_tables + (l * n_exp * 8) as u64,
                            self.d_a2a_exp_bases + ((l * total_slots) * 8) as u64,
                            0,
                            self.d_act_q,
                            self.d_act_s,
                            self.d_topk_idx,
                            self.d_topk_w,
                            self.d_shared_out,
                            self.d_sub_out,
                            self.d_all_act_q,
                            self.d_all_act_s,
                            self.d_a2a_all_ti,
                            self.d_a2a_all_tw,
                            self.d_tasks,
                            self.d_a2a_tiles_b8,
                            self.d_a2a_tiles_b16,
                            self.d_a2a_tiles_b32,
                            self.d_a2a_tiles_b64,
                            self.d_a2a_cnt,
                            self.d_pair_tok,
                            self.d_pair_slot,
                            self.d_pair_w,
                            self.d_a2a_pair_meta,
                            self.d_mid_q,
                            self.d_mid_s,
                            self.d_all_slots_out,
                            self.d_peer_compact,
                            self.rank0_experts.fp8_e4m3_experts,
                            None,
                            || Ok(()),
                            || Ok(()),
                        )?;
                    }
                    self.nv.drv.sync_stream(self.stream)?;
                    return Ok(());
                }
                for l in 0..self.layers.len() {
                    fab.exchange_moe_layer(
                        self.dpep_rank,
                        l,
                        0,
                        inter,
                        topk,
                        swiglu_lim,
                        true,
                        &self.nv,
                        &mut self.rank0_experts,
                        &mut self.pin_stage,
                        self.stream,
                        self.comm_stream,
                        self.ev_act_ready,
                        self.ev_rx_ready,
                        self.d_act_q,
                        self.d_act_s,
                        self.d_topk_idx,
                        self.d_topk_w,
                        self.d_slots_out,
                        self.d_all_act_q,
                        self.d_all_act_s,
                        self.d_tasks,
                        self.d_tiles,
                        self.d_pair_tok,
                        self.d_pair_slot,
                        self.d_pair_w,
                        self.d_mid_q,
                        self.d_mid_s,
                        self.d_all_slots_out,
                        self.d_peer_compact,
                        self.d_peer_idx,
                        if prof_any { Some(&mut ep_sub) } else { None },
                        || Ok(()),
                        || Ok(()),
                    )?;
                }
                if prof_any {
                    *fab.rank_prof[self.dpep_rank].lock().unwrap() = ep_sub;
                }
            }
            return Ok(());
        }
        debug_assert!(m >= 1 && m <= self.max_m);
        let dim = self.cfg.hidden_size;
        let inter = self.cfg.moe_intermediate_size;
        let nh = self.cfg.num_attention_heads;
        let hd = self.cfg.head_dim;
        let rd = self.cfg.qk_rope_head_dim;
        let eps = self.cfg.rms_norm_eps;
        let hc_eps = self.cfg.hc_eps;
        let hc_iters = self.cfg.hc_sinkhorn_iters as u32;
        let topk = self.cfg.num_experts_per_tok;
        let n_exp = self.cfg.n_routed_experts;
        let swiglu_lim = self.cfg.swiglu_limit;
        let rscale = self.cfg.routed_scaling_factor;

        let prof_any = std::env::var("COCOON_DPEP_PROFILE").ok().as_deref() == Some("1");
        let prof = prof_any && self.dpep_rank == 0;
        let use_tp = self.tp_step_active
            && self
                .dpep_fabric
                .as_ref()
                .map(|f| f.tp_size > 1 && self.dpep_rank < f.tp_size && m <= f.tp_max_m)
                .unwrap_or(false);
        let tp = if use_tp {
            self.dpep_fabric.as_ref().unwrap().tp_size
        } else {
            1
        };
        let tp_r = if use_tp { self.dpep_rank } else { 0 };
        let is_mhc_owner = !use_tp || tp_r == 0;
        let tp_fp8_dx_enabled = use_tp
            && std::env::var("COCOON_TP_FP8_DX").ok().as_deref() != Some("0");

        if is_mhc_owner {
            {
                let tid_pin = self.pin_stage.tok_ids_mut(0);
                for (mi, &(sid, pos, tid)) in items.iter().enumerate() {
                    let sl = &mut self.slots[sid];
                    if sl.token_history.len() <= pos {
                        sl.token_history.resize(pos + 1, 2);
                    }
                    sl.token_history[pos] = tid;
                    tid_pin[mi] = tid;
                }
            }
            unsafe {
                self.nv.drv.upload_async_raw(self.d_tok_ids, self.pin_stage.tok_ids_ptr(0), m * 4, self.stream)?;
                self.nv.drv.upload_async_raw(self.d_pre_a, self.pin_stage.pre_init_ptr(), m * 4 * 4, self.stream)?;
            }

            self.nv.launch_dsv41_embed_bf16_expand_hc(
                self.d_tok_ids,
                self.d_embed_bf16,
                self.d_h_a,
                m as u32,
                dim as u32,
                self.cfg.hc_mult as u32,
                self.stream,
            )?;
        }

        let mut d_h_cur = self.d_h_a;
        let mut d_h_nxt = self.d_h_b;
        let mut d_pre_cur = self.d_pre_a;
        let mut d_pre_nxt = self.d_pre_b;

        let mut active_kv_src_i: usize = 0;
        let mut active_n_comp = vec![0u32; m];
        let mut active_is_sparse = vec![false; m];

        let nh_eff = nh / tp;
        let g_eff = self.cfg.o_groups / tp;
        let gkey = (m, capture_taps, use_tp);
        let ktrace_this = self.dpep_rank == 0
            && m >= 16
            && compute_logits_rows.map(|r| r.len() == m).unwrap_or(false)
            && std::env::var("COCOON_DSV41_KTRACE").ok().as_deref() == Some("1")
            && {
                static KT_STEP: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
                KT_STEP.fetch_add(1, std::sync::atomic::Ordering::Relaxed) == 2
            };
        if ktrace_this {
            let _ = self.nv.drv.sync_stream(self.stream);
            self.nv.drv.trace_begin();
        }
        // Wave-12 (Lean 4 Theorem 80): enable pre[l]/post[l] CUDA Graphs up to m <= 512 (bounded to <= 8 cached shapes),
        // eliminating ~1,000 raw CPU kernel launches/step at B=512 (m_local=64)!
        let use_graphs = m <= 512
            && !prof_any
            && !ktrace_this
            && self.nv.drv.graphs_supported()
            && std::env::var("COCOON_DSV41_GRAPH").ok().as_deref() != Some("0")
            && (self.layer_graphs.len() < 8 || self.layer_graphs.contains_key(&gkey));
        if use_graphs && !self.layer_graphs.contains_key(&gkey) {
            let nl = self.layers.len();
            self.layer_graphs.insert(
                gkey,
                LayerGraphSet {
                    pre: vec![None; nl],
                    post: vec![None; nl],
                    post_tp_a: vec![None; nl],
                    post_tp_b: vec![None; nl],
                },
            );
        }
        let (mut t_eng, mut t_mhc, mut t_attn, mut t_rtr, mut t_ep, mut t_post, mut t_head) =
            (0.0f64, 0.0f64, 0.0f64, 0.0f64, 0.0f64, 0.0f64, 0.0f64);
        let mut ep_sub = DpEpSubProfile::default();
        let t_step_all = Instant::now();

        // Wave-4 Zero-Spawn Persistent Background Engram Gather (raw FP8+UE8M0, 3.88x smaller DMA, GPU 0-ULP decode!)
        let eng_q_bytes = m * 6144;
        let eng_s_bytes = m * 192;
        let eng_q_stride = self.max_m * 6144;
        let eng_s_stride = self.max_m * 192;
        let mut eng_submitted = false;
        if is_mhc_owner {
            if let Some(ref worker) = self.engram_worker {
                let mut windows: Vec<([u32; 4], usize)> = Vec::with_capacity(m);
                for &(sid, pos, _) in items {
                    let hist = self.slots[sid].token_history.as_slice();
                    let lo = pos.saturating_sub(3);
                    let slice_end = (pos + 1).min(hist.len());
                    let mut w4 = [2u32; 4];
                    let mut len = 0usize;
                    if lo < slice_end {
                        for &tid in &hist[lo..slice_end] {
                            w4[len] = tid;
                            len += 1;
                        }
                    }
                    windows.push((w4, len));
                }
                worker.submit(
                    &windows,
                    self.eng_q_pinned.as_mut_ptr() as usize,
                    self.eng_s_pinned.as_mut_ptr() as usize,
                    eng_q_stride,
                    eng_s_stride,
                );
                eng_submitted = true;
            }
        }

        for l in 0..self.layers.len() {
            // 2a. Engram injection (layers 1 & 14; Rank 0 only when TP active, Lean 4 Theorem 46)
            let tp0 = if prof { let _ = self.nv.drv.sync_stream(self.stream); Some(Instant::now()) } else { None };
            if is_mhc_owner {
                if let Some(el_idx) = self.cfg.engram_layer_ids.iter().position(|&id| id == l) {
                if let (Some(ref eng), Some(ewkv), Some(d_qk)) = (
                    &self.engram,
                    self.layers[l].engram_wkv,
                    self.layers[l].d_engram_qk,
                ) {
                    let (src_q_ptr, src_s_ptr) = if eng_submitted {
                        self.engram_worker.as_ref().unwrap().wait_layer(el_idx)?;
                        unsafe {
                            (
                                (self.eng_q_pinned.as_ptr() as *const u8).add(el_idx * eng_q_stride)
                                    as *const std::ffi::c_void,
                                (self.eng_s_pinned.as_ptr() as *const u8).add(el_idx * eng_s_stride)
                                    as *const std::ffi::c_void,
                            )
                        }
                    } else {
                        let mut windows: Vec<([u32; 4], usize)> = Vec::with_capacity(m);
                        for &(sid, pos, _) in items {
                            let hist = self.slots[sid].token_history.as_slice();
                            let lo = pos.saturating_sub(3);
                            let slice_end = (pos + 1).min(hist.len());
                            let mut w4 = [2u32; 4];
                            let mut len = 0usize;
                            if lo < slice_end {
                                for &tid in &hist[lo..slice_end] {
                                    w4[len] = tid;
                                    len += 1;
                                }
                            }
                            windows.push((w4, len));
                        }
                        let (q_sl, s_sl) = unsafe {
                            (
                                std::slice::from_raw_parts_mut(self.eng_q_pinned.as_mut_ptr() as *mut u8, eng_q_bytes),
                                std::slice::from_raw_parts_mut(self.eng_s_pinned.as_mut_ptr() as *mut u8, eng_s_bytes),
                            )
                        };
                        let mut hs = Vec::new();
                        eng.copy_batch_windows_raw(el_idx, &windows, q_sl, s_sl, &mut hs)?;
                        (self.eng_q_pinned.as_ptr(), self.eng_s_pinned.as_ptr())
                    };
                    unsafe {
                        self.nv.drv.upload_async_raw(self.d_eng_q, src_q_ptr, eng_q_bytes, self.stream)?;
                        self.nv.drv.upload_async_raw(self.d_eng_s, src_s_ptr, eng_s_bytes, self.stream)?;
                    }
                    self.nv.launch_dsv41_engram_decode_fp8(
                        self.d_eng_q,
                        self.d_eng_s,
                        self.d_eng_in,
                        m as u32,
                        6144,
                        self.stream,
                    )?;
                    self.launch_fp8_linear(&ewkv, self.d_eng_in, self.d_eng_kv, m as u32)?;
                    self.nv.launch_dsv41_engram_gate(
                        d_h_cur,
                        self.d_eng_kv,
                        d_qk,
                        dim as u32,
                        eps,
                        m as u32,
                        self.stream,
                    )?;
                }
            }
            }
            if let Some(t) = tp0 { let _ = self.nv.drv.sync_stream(self.stream); t_eng += t.elapsed().as_secs_f64() * 1000.0; }

            // 2b-2d. Pre-Attn Graph Region (`taps + mHC_attn + dual(wq_a, wkv) + wq_b + RoPE + KV scatter`)!
            // Upload `slot_pre` descriptors FIRST so the captured graph reads fresh `pos/w_lo/w_hi` every step!
            let ratio = self.layers[l].ratio;
            let (d_cos, d_sin) = if ratio > 0 {
                (self.d_rope_comp_cos, self.d_rope_comp_sin)
            } else {
                (self.d_rope_plain_cos, self.d_rope_plain_sin)
            };
            {
                let descs = self.pin_stage.slot_pre_mut(l);
                for (mi, &(sid, pos, _)) in items.iter().enumerate() {
                    let w_lo = (pos + 1).saturating_sub(self.cfg.sliding_window) as u32;
                    descs[mi] = Dsv41BatchSlotDesc {
                        d_ring_kv: self.slots[sid].d_ring_kv[l],
                        d_comp_kv: 0,
                        d_c_idx: self.d_iota_idx,
                        pos: pos as u32,
                        w_lo,
                        w_hi: (pos + 1) as u32,
                        n_comp: 0,
                        d_comp_sc: 0,
                    };
                }
            }
            if use_tp {
                // Wave-7c (Lean 4 Theorem 46): Rank 0 owns `taps + mhc_attn -> d_x` and pushes `d_x` on `comm_stream`
                // WHILE launching `pre[l]` (`quant + dual(wq_a, wkv) + wq_b_tp + rope + kv_scatter`) on `stream`!
                if tp_r == 0 {
                    if capture_taps {
                        if let Some(slot) = self.cfg.dspark_target_layer_ids.iter().position(|&id| id == l) {
                            self.nv.launch_dsv41_mean_streams(
                                d_h_cur, self.d_taps, dim as u32, slot as u32, m as u32, self.stream,
                            )?;
                        }
                    }
                    let tp1 = if prof { Some(Instant::now()) } else { None };
                    let d_hc_attn_fn = self.layers[l].d_hc_attn_fn;
                    let d_hc_attn_sb = self.layers[l].d_hc_attn_sb;
                    let d_attn_norm = self.layers[l].d_attn_norm;
                    self.nv.launch_dsv41_f32_gemm(
                        d_h_cur, d_hc_attn_fn, self.d_raw_mix, m as u32, 24, (4 * dim) as u32, self.stream,
                    )?;
                    self.nv.launch_dsv41_mhc_sinkhorn_collapse_rmsnorm_mxfp4(
                        d_h_cur, self.d_raw_mix, d_hc_attn_sb, d_pre_cur, d_attn_norm,
                        d_pre_nxt, self.d_post, self.d_comb, self.d_x,
                        m as u32, dim as u32, eps, hc_eps, hc_iters, self.stream,
                    )?;
                    if let Some(t) = tp1 { let _ = self.nv.drv.sync_stream(self.stream); t_mhc += t.elapsed().as_secs_f64() * 1000.0; }
                }
                // Wave-8 fixed-bank TP sequencing (`seq_dx = 0`, `seq_wo = 1`, `seq_hd = 0`):
                // guaranteed race-free (every `seq_wo` syncs `stream` on `r1..tp-1` before `bar_tp`, and
                // every `seq_hd` is followed by `sync_stream + bar_tp` before the next step!), so `stage[0][r]`
                // is a CONSTANT VRAM address safe for CUDA Graph capture!
                let fab_dx = self.dpep_fabric.clone().unwrap();
                let use_fp8_dx = tp_fp8_dx_enabled
                    && self.layers[l].kv_src_idx.is_none()
                    && !(ratio > 0 && self.layers[l].is_idx_src);
                let d_q_stage = fab_dx.tp_stage_vram_ptr(0, tp_r);
                let d_s_stage = d_q_stage + (m * dim) as u64;
                if use_fp8_dx && tp_r == 0 {
                    self.nv.launch_dsv41_mxfp4_quant_act_b32(
                        self.d_x, d_q_stage, d_s_stage, m as u32, dim as u32, self.stream,
                    )?;
                }
                let run_tp_pre_qkv = |eng: &mut Self, t_attn_acc: &mut f64| -> Result<(), BackendError> {
                    unsafe {
                        eng.nv.drv.upload_async_raw(
                            eng.d_slot_desc,
                            eng.pin_stage.slot_pre_ptr(l),
                            m * std::mem::size_of::<Dsv41BatchSlotDesc>(),
                            eng.stream,
                        )?;
                    }
                    let pre_exec = if use_graphs {
                        eng.layer_graphs.get(&gkey).and_then(|s| s.pre[l])
                    } else {
                        None
                    };
                    if let Some(exec) = pre_exec {
                        eng.nv.drv.launch_graph(exec, eng.stream)?;
                        return Ok(());
                    }
                    let cap = use_graphs && eng.nv.drv.begin_capture(eng.stream).is_ok();
                    let tp2_pre = if prof { Some(Instant::now()) } else { None };
                    let wq_a = eng.layers[l].wq_a;
                    let wq_b = eng.layers[l].wq_b;
                    let wkv = eng.layers[l].wkv;
                    let d_q_norm = eng.layers[l].d_q_norm;
                    let d_kv_norm = eng.layers[l].d_kv_norm;
                    let (d_aq_in, d_as_in) = if use_fp8_dx {
                        (d_q_stage, d_s_stage)
                    } else {
                        eng.nv.launch_dsv41_mxfp4_quant_act_b32(eng.d_x, eng.d_act_q, eng.d_act_s, m as u32, wq_a.k, eng.stream)?;
                        (eng.d_act_q, eng.d_act_s)
                    };
                    eng.nv.launch_dsv41_fp8_b32_dual_gemm(
                        d_aq_in, d_as_in, wq_a.d_w, wq_a.d_s, eng.d_qa, wq_a.n,
                        wkv.d_w, wkv.d_s, eng.d_kv, wkv.n, m as u32, wq_a.k, eng.stream,
                    )?;
                    eng.nv.launch_dsv41_rmsnorm_bf16w(eng.d_qa, d_q_norm, eng.d_qa, m as u32, eng.cfg.q_lora_rank as u32, eps, eng.stream)?;
                    let n_loc = wq_b.n / (tp as u32);
                    let wq_b_use = wq_b.slice_n((tp_r as u32) * n_loc, n_loc);
                    eng.launch_fp8_linear(&wq_b_use, eng.d_qa, eng.d_q, m as u32)?;
                    eng.nv.launch_dsv41_rmsnorm_bf16w(eng.d_kv, d_kv_norm, eng.d_kv, m as u32, hd as u32, eps, eng.stream)?;
                    eng.nv.launch_dsv41_rope_tail_multislot_mxfp4(eng.d_q, d_cos, d_sin, eng.d_slot_desc, nh_eff as u32, hd as u32, rd as u32, false, m as u32, eng.stream)?;
                    eng.nv.launch_dsv41_rope_tail_multislot_mxfp4(eng.d_kv, d_cos, d_sin, eng.d_slot_desc, 1, hd as u32, rd as u32, false, m as u32, eng.stream)?;
                    eng.nv.launch_dsv41_mxfp4_act_quant_inplace_b32(eng.d_kv, m as u32, hd as u32, eng.stream)?;
                    eng.nv.launch_dsv41_kv_ring_scatter_multislot(eng.d_kv, eng.d_slot_desc, hd as u32, DSV41_RING_SIZE as u32, m as u32, eng.stream)?;
                    if let Some(t) = tp2_pre { let _ = eng.nv.drv.sync_stream(eng.stream); *t_attn_acc += t.elapsed().as_secs_f64() * 1000.0; }
                    if cap {
                        if let Ok(g) = eng.nv.drv.end_capture(eng.stream) {
                            if let Ok(exec) = eng.nv.drv.instantiate_graph(g) {
                                eng.nv.drv.destroy_graph(g);
                                eng.nv.drv.launch_graph(exec, eng.stream)?;
                                if let Some(set) = eng.layer_graphs.get_mut(&gkey) {
                                    set.pre[l] = Some(exec);
                                }
                            } else {
                                eng.nv.drv.destroy_graph(g);
                            }
                        }
                    }
                    Ok(())
                };
                if use_fp8_dx {
                    if tp_r == 0 {
                        let st_c = self.stream;
                        let cm_c = self.comm_stream;
                        let ev_c = self.ev_act_ready;
                        let nv_ptr = &self.nv as *const CocoonNvBackend;
                        fab_dx.tp_broadcast_fp8_act_from_rank0_overlapped(
                            0, 0, m, unsafe { &*nv_ptr }, st_c, cm_c, ev_c,
                            || run_tp_pre_qkv(self, &mut t_attn),
                        )?;
                    } else {
                        fab_dx.tp_broadcast_fp8_act_from_rank0_overlapped(
                            0, tp_r, m, &self.nv, self.stream, self.comm_stream, self.ev_act_ready,
                            || Ok(()),
                        )?;
                        run_tp_pre_qkv(self, &mut t_attn)?;
                    }
                } else if tp_r == 0 {
                    // Overlap `d_x` P2P broadcast on `comm_stream` behind `r0`'s own `pre_graph` on `stream`!
                    let d_x_ptr = self.d_x;
                    let st_c = self.stream;
                    let cm_c = self.comm_stream;
                    let ev_c = self.ev_act_ready;
                    let nv_ptr = &self.nv as *const CocoonNvBackend;
                    fab_dx.tp_broadcast_from_rank0_overlapped_f32(
                        0, 0, m, unsafe { &*nv_ptr }, d_x_ptr, st_c, cm_c, ev_c,
                        || run_tp_pre_qkv(self, &mut t_attn),
                    )?;
                } else {
                    fab_dx.tp_broadcast_from_rank0_overlapped_f32(
                        0, tp_r, m, &self.nv, self.d_x, self.stream, self.comm_stream, self.ev_act_ready,
                        || Ok(()),
                    )?;
                    run_tp_pre_qkv(self, &mut t_attn)?;
                }
            } else {
            unsafe {
                self.nv.drv.upload_async_raw(
                    self.d_slot_desc,
                    self.pin_stage.slot_pre_ptr(l),
                    m * std::mem::size_of::<Dsv41BatchSlotDesc>(),
                    self.stream,
                )?;
            }

            let pre_graph_exec = if use_graphs {
                self.layer_graphs.get(&gkey).and_then(|s| s.pre[l])
            } else {
                None
            };
            if let Some(exec) = pre_graph_exec {
                self.nv.drv.launch_graph(exec, self.stream)?;
            } else {
                let capturing_pre = use_graphs && self.nv.drv.begin_capture(self.stream).is_ok();
                if capture_taps {
                    if let Some(slot) = self.cfg.dspark_target_layer_ids.iter().position(|&id| id == l) {
                        self.nv.launch_dsv41_mean_streams(
                            d_h_cur,
                            self.d_taps,
                            dim as u32,
                            slot as u32,
                            m as u32,
                            self.stream,
                        )?;
                    }
                }
                let tp1 = if prof { Some(Instant::now()) } else { None };
                let d_hc_attn_fn = self.layers[l].d_hc_attn_fn;
                let d_hc_attn_sb = self.layers[l].d_hc_attn_sb;
                let d_attn_norm = self.layers[l].d_attn_norm;
                self.nv.launch_dsv41_f32_gemm(
                    d_h_cur,
                    d_hc_attn_fn,
                    self.d_raw_mix,
                    m as u32,
                    24,
                    (4 * dim) as u32,
                    self.stream,
                )?;
                let d_x_attn_out = if self.layers[l].kv_src_idx.is_some()
                    || (ratio > 0 && self.layers[l].is_idx_src)
                {
                    self.d_x
                } else {
                    0
                };
                self.nv.launch_dsv41_mhc_sinkhorn_collapse_rmsnorm_quant(
                    d_h_cur,
                    self.d_raw_mix,
                    d_hc_attn_sb,
                    d_pre_cur,
                    d_attn_norm,
                    d_pre_nxt,
                    self.d_post,
                    self.d_comb,
                    d_x_attn_out,
                    self.d_act_q,
                    self.d_act_s,
                    m as u32,
                    dim as u32,
                    eps,
                    hc_eps,
                    hc_iters,
                    self.stream,
                )?;
                if let Some(t) = tp1 { let _ = self.nv.drv.sync_stream(self.stream); t_mhc += t.elapsed().as_secs_f64() * 1000.0; }

                let tp2_pre = if prof { Some(Instant::now()) } else { None };
                let wq_a = self.layers[l].wq_a;
                let wq_b = self.layers[l].wq_b;
                let wkv = self.layers[l].wkv;
                let d_q_norm = self.layers[l].d_q_norm;
                let d_kv_norm = self.layers[l].d_kv_norm;

                // Wave-12c Fused Dual-Projection Split-K4 `(wq_a, wkv)` + Fused `rmsnorm_bf16w_quant` (Theorems 85 & 88)!
                self.nv.launch_dsv41_fp8_b32_dual_gemm_sk4(
                    self.d_act_q,
                    self.d_act_s,
                    wq_a.d_w,
                    wq_a.d_s,
                    self.d_qa,
                    wq_a.n,
                    wkv.d_w,
                    wkv.d_s,
                    self.d_kv,
                    wkv.n,
                    self.d_fp8_sk_part,
                    self.fp8_sk_part_bytes,
                    m as u32,
                    wq_a.k,
                    self.stream,
                )?;
                let d_qa_out = if ratio > 0 && self.layers[l].is_idx_src { self.d_qa } else { 0 };
                self.nv.launch_dsv41_rmsnorm_bf16w_quant_b32(
                    self.d_qa,
                    d_q_norm,
                    d_qa_out,
                    self.d_act_q,
                    self.d_act_s,
                    m as u32,
                    self.cfg.q_lora_rank as u32,
                    eps,
                    self.stream,
                )?;
                self.nv.launch_dsv41_fp8_b32_gemm_sk4(
                    self.d_act_q,
                    self.d_act_s,
                    wq_b.d_w,
                    wq_b.d_s,
                    self.d_q,
                    self.d_fp8_sk_part,
                    self.fp8_sk_part_bytes,
                    m as u32,
                    wq_b.n,
                    wq_b.k,
                    self.stream,
                )?;
                self.nv.launch_dsv41_rmsnorm_bf16w(
                    self.d_kv, d_kv_norm, self.d_kv, m as u32, hd as u32, eps, self.stream,
                )?;
                self.nv.launch_dsv41_rope_tail_multislot_mxfp4(
                    self.d_q, d_cos, d_sin, self.d_slot_desc, nh as u32, hd as u32, rd as u32, false, m as u32, self.stream,
                )?;
                self.nv.launch_dsv41_rope_tail_multislot_mxfp4(
                    self.d_kv, d_cos, d_sin, self.d_slot_desc, 1, hd as u32, rd as u32, false, m as u32, self.stream,
                )?;
                self.nv.launch_dsv41_mxfp4_act_quant_inplace_b32(
                    self.d_kv, m as u32, hd as u32, self.stream,
                )?;
                self.nv.launch_dsv41_kv_ring_scatter_multislot(
                    self.d_kv, self.d_slot_desc, hd as u32, DSV41_RING_SIZE as u32, m as u32, self.stream,
                )?;
                if let Some(t) = tp2_pre { let _ = self.nv.drv.sync_stream(self.stream); t_attn += t.elapsed().as_secs_f64() * 1000.0; }
                if capturing_pre {
                    if let Ok(g) = self.nv.drv.end_capture(self.stream) {
                        if let Ok(exec) = self.nv.drv.instantiate_graph(g) {
                            self.nv.drv.destroy_graph(g);
                            self.nv.drv.launch_graph(exec, self.stream)?;
                            if let Some(set) = self.layer_graphs.get_mut(&gkey) {
                                set.pre[l] = Some(exec);
                            }
                        } else {
                            self.nv.drv.destroy_graph(g);
                        }
                    }
                }
            }
            }
            let tp2 = if prof { Some(Instant::now()) } else { None };

            if let Some(kv_si) = self.layers[l].kv_src_idx {
                active_kv_src_i = kv_si;
                self.run_csa2_compressor_batch(l, kv_si, ratio, items, 0, d_cos, d_sin, capture_taps)?;
            }

            if ratio > 0 && self.layers[l].is_idx_src {
                let d_aq_0 = self.d_act_q;
                let d_as_0 = self.d_act_s;
                self.run_csa2_indexer_batch(
                    l,
                    active_kv_src_i,
                    ratio,
                    items,
                    0,
                    d_aq_0,
                    d_as_0,
                    d_cos,
                    d_sin,
                    &mut active_n_comp,
                    &mut active_is_sparse,
                )?;
            }

            let fp4_mqa_env = std::env::var("COCOON_FUSED_FP4_MQA").ok();
            let use_fused_fp4_mqa = ratio > 0
                && self.nv.has_dsv41_mqa_fp4_ms()
                && match fp4_mqa_env.as_deref() {
                    Some("0") => false,
                    Some("1") => true,
                    // Wave-8b B3-safe gate (Theorem 51): 166-reg Fused-FP4 MQA accelerates prefill
                    // chunks (`m >= 32`: -5.3s at 16K B=64) while preserving high-occupancy decode MQA at small m!
                    _ => m >= 32,
                };
            if use_fused_fp4_mqa {
                {
                    let descs = self.pin_stage.slot_post_mut(l);
                    for (mi, &(sid, pos, _)) in items.iter().enumerate() {
                        let w_lo = (pos + 1).saturating_sub(self.cfg.sliding_window) as u32;
                        let c_idx_ptr = if active_is_sparse[mi] {
                            self.d_batch_c_idx + (mi * self.cfg.index_topk * 4) as u64
                        } else {
                            0u64
                        };
                        descs[mi] = Dsv41BatchSlotDesc {
                            d_ring_kv: self.slots[sid].d_ring_kv[l],
                            d_comp_kv: self.slots[sid].d_comp_pk[active_kv_src_i],
                            d_c_idx: c_idx_ptr,
                            pos: pos as u32,
                            w_lo,
                            w_hi: (pos + 1) as u32,
                            n_comp: active_n_comp[mi],
                            d_comp_sc: self.slots[sid].d_comp_sc[active_kv_src_i],
                        };
                    }
                }
                unsafe {
                    self.nv.drv.upload_async_raw(
                        self.d_slot_desc,
                        self.pin_stage.slot_post_ptr(l),
                        m * std::mem::size_of::<Dsv41BatchSlotDesc>(),
                        self.stream,
                    )?;
                }
            } else if ratio > 0 {
                let mut max_nc = 0u32;
                {
                    let fp4_descs = self.pin_stage.fp4_descs_mut(l);
                    for (mi, &(sid, _, _)) in items.iter().enumerate() {
                        let nc = active_n_comp[mi];
                        if nc > max_nc {
                            max_nc = nc;
                        }
                        let c_idx_ptr = if active_is_sparse[mi] {
                            self.d_batch_c_idx + (mi * self.cfg.index_topk * 4) as u64
                        } else {
                            0u64
                        };
                        fp4_descs[mi] = Dsv41Fp4GatherDesc {
                            d_pk_base: self.slots[sid].d_comp_pk[active_kv_src_i],
                            d_sc_base: self.slots[sid].d_comp_sc[active_kv_src_i],
                            d_c_idx: c_idx_ptr,
                            n_comp: nc,
                            _pad: 0,
                        };
                    }
                }
                {
                    let descs = self.pin_stage.slot_post_mut(l);
                    for (mi, &(sid, pos, _)) in items.iter().enumerate() {
                        let w_lo = (pos + 1).saturating_sub(self.cfg.sliding_window) as u32;
                        descs[mi] = Dsv41BatchSlotDesc {
                            d_ring_kv: self.slots[sid].d_ring_kv[l],
                            d_comp_kv: self.d_comp_unpack + (mi * self.cfg.index_topk * hd * 4) as u64,
                            d_c_idx: self.d_iota_idx,
                            pos: pos as u32,
                            w_lo,
                            w_hi: (pos + 1) as u32,
                            n_comp: active_n_comp[mi],
                            d_comp_sc: 0,
                        };
                    }
                }
                if max_nc > 0 {
                    unsafe {
                        self.nv.drv.upload_async_raw(
                            self.d_fp4_desc,
                            self.pin_stage.fp4_descs_ptr(l),
                            m * std::mem::size_of::<Dsv41Fp4GatherDesc>(),
                            self.stream,
                        )?;
                    }
                    self.nv.launch_dsv41_fp4_gather_unpack_multislot_b16(
                        self.d_fp4_desc,
                        self.d_comp_unpack,
                        self.cfg.index_topk as u32,
                        max_nc,
                        m as u32,
                        self.stream,
                    )?;
                }
                unsafe {
                    self.nv.drv.upload_async_raw(
                        self.d_slot_desc,
                        self.pin_stage.slot_post_ptr(l),
                        m * std::mem::size_of::<Dsv41BatchSlotDesc>(),
                        self.stream,
                    )?;
                }
            }

            // 2e-2i. Post-Attn Graph Region (`MQA + wo_a + wo_b + [TP AllReduce] + mhc_post + mhc_ffn + router + quant`)
            let tp4 = if prof { Some(Instant::now()) } else { None };
            if use_tp {
                // Wave-7 TP=2 / TP=4 split Post-Attn: Graph A (`MQA + quant + wo_a_tp + wo_b_tp`),
                // `NODE` P2P AllReduce (`wo_b` partial -> `d_sub_out`), Graph B (`mhc_post + mhc_ffn + [r0 router] + quant`).
                let post_a_exec = if use_graphs {
                    self.layer_graphs.get(&gkey).and_then(|s| s.post_tp_a[l])
                } else {
                    None
                };
                if let Some(exec) = post_a_exec {
                    self.nv.drv.launch_graph(exec, self.stream)?;
                } else {
                    let cap_a = use_graphs && self.nv.drv.begin_capture(self.stream).is_ok();
                    let d_sink_use = self.layers[l].d_attn_sink + (tp_r * nh_eff * 4) as u64;
                    if use_fused_fp4_mqa {
                        self.nv.launch_dsv41_mqa_attn_fp4_tc_multislot(
                            self.d_q,
                            self.d_slot_desc,
                            d_sink_use,
                            self.d_attn_o,
                            DSV41_RING_SIZE as u32,
                            nh_eff as u32,
                            d_cos,
                            d_sin,
                            m as u32,
                            self.stream,
                        )?;
                    } else {
                        self.nv.launch_dsv41_mqa_attn_tc_multislot_mxfp4(
                            self.d_q,
                            self.d_slot_desc,
                            d_sink_use,
                            self.d_attn_o,
                            DSV41_RING_SIZE as u32,
                            nh_eff as u32,
                            d_cos,
                            d_sin,
                            m as u32,
                            self.stream,
                        )?;
                    }
                    let wo_a_use = self.layers[l].wo_a.slice_n(
                        (tp_r * g_eff * self.cfg.o_lora_rank) as u32,
                        (g_eff * self.cfg.o_lora_rank) as u32,
                    );
                    let wo_b_use = self.layers[l].wo_b_tp.expect("wo_b_tp loaded for TP rank");
                    self.nv.launch_dsv41_mxfp4_quant_act_b32(
                        self.d_attn_o,
                        self.d_act_q,
                        self.d_act_s,
                        m as u32,
                        (nh_eff * hd) as u32,
                        self.stream,
                    )?;
                    self.nv.launch_dsv41_fp8_b32_grouped_wo_a_groups(
                        self.d_act_q,
                        self.d_act_s,
                        wo_a_use.d_w,
                        wo_a_use.d_s,
                        self.d_wo_u,
                        m as u32,
                        g_eff as u32,
                        self.stream,
                    )?;
                    self.launch_fp8_linear(&wo_b_use, self.d_wo_u, self.d_shared_out, m as u32)?;
                    if cap_a {
                        if let Ok(g) = self.nv.drv.end_capture(self.stream) {
                            if let Ok(exec) = self.nv.drv.instantiate_graph(g) {
                                self.nv.drv.destroy_graph(g);
                                self.nv.drv.launch_graph(exec, self.stream)?;
                                if let Some(set) = self.layer_graphs.get_mut(&gkey) {
                                    set.post_tp_a[l] = Some(exec);
                                }
                            } else {
                                self.nv.drv.destroy_graph(g);
                            }
                        }
                    }
                }
                // Wave-7c/8 (Lean 4 Theorem 46): Reduce-to-Rank-0 on fixed bank `1` (`12 -> 3` P2P writes, `0` r0 sync_stream!),
                // and ONLY Rank 0 runs `mhc_post + mhc_ffn + router + quant`!
                self.dpep_fabric.as_ref().unwrap().tp_reduce_to_rank0_f32(
                    1,
                    tp_r,
                    m,
                    &self.nv,
                    self.d_shared_out,
                    self.d_sub_out,
                    self.stream,
                )?;
                if tp_r == 0 {
                    let post_b_exec = if use_graphs {
                        self.layer_graphs.get(&gkey).and_then(|s| s.post_tp_b[l])
                    } else {
                        None
                    };
                    if let Some(exec) = post_b_exec {
                        self.nv.drv.launch_graph(exec, self.stream)?;
                        std::mem::swap(&mut d_h_cur, &mut d_h_nxt);
                        std::mem::swap(&mut d_pre_cur, &mut d_pre_nxt);
                    } else {
                        let cap_b = use_graphs && self.nv.drv.begin_capture(self.stream).is_ok();
                        self.nv.launch_dsv41_mhc_post(
                            d_h_cur,
                            self.d_sub_out,
                            self.d_post,
                            self.d_comb,
                            d_h_nxt,
                            dim as u32,
                            m as u32,
                            self.stream,
                        )?;
                        std::mem::swap(&mut d_h_cur, &mut d_h_nxt);
                        std::mem::swap(&mut d_pre_cur, &mut d_pre_nxt);
                        if let Some(t) = tp2 { let _ = self.nv.drv.sync_stream(self.stream); t_attn += t.elapsed().as_secs_f64() * 1000.0; }

                        let tp3 = if prof { Some(Instant::now()) } else { None };
                        let d_hc_ffn_fn = self.layers[l].d_hc_ffn_fn;
                        let d_hc_ffn_sb = self.layers[l].d_hc_ffn_sb;
                        let d_ffn_norm = self.layers[l].d_ffn_norm;
                        self.nv.launch_dsv41_f32_gemm(
                            d_h_cur, d_hc_ffn_fn, self.d_raw_mix, m as u32, 24, (4 * dim) as u32, self.stream,
                        )?;
                        self.nv.launch_dsv41_mhc_sinkhorn_collapse_rmsnorm_mxfp4(
                            d_h_cur, self.d_raw_mix, d_hc_ffn_sb, d_pre_cur, d_ffn_norm,
                            d_pre_nxt, self.d_post, self.d_comb, self.d_x,
                            m as u32, dim as u32, eps, hc_eps, hc_iters, self.stream,
                        )?;
                        if let Some(t) = tp3 { let _ = self.nv.drv.sync_stream(self.stream); t_mhc += t.elapsed().as_secs_f64() * 1000.0; }

                        let gate_w = self.layers[l].gate_w;
                        let d_gate_bias = self.layers[l].d_gate_bias;
                        self.nv.launch_dsv41_bf16_gemm_sk(
                            self.d_x, gate_w.d_w, self.d_router_logits,
                            self.d_bf16_sk_part, self.bf16_sk_part_bytes,
                            m as u32, n_exp as u32, dim as u32, self.stream,
                        )?;
                        self.nv.launch_dsv41_router_sqrtsoftplus_topk(
                            self.d_router_logits, d_gate_bias, self.d_topk_idx, self.d_topk_w,
                            m as u32, n_exp as u32, topk as u32, rscale, self.stream,
                        )?;
                        self.nv.launch_dsv41_mxfp4_quant_act_b32(
                            self.d_x, self.d_act_q, self.d_act_s, m as u32, dim as u32, self.stream,
                        )?;
                        if cap_b {
                            if let Ok(g) = self.nv.drv.end_capture(self.stream) {
                                if let Ok(exec) = self.nv.drv.instantiate_graph(g) {
                                    self.nv.drv.destroy_graph(g);
                                    self.nv.drv.launch_graph(exec, self.stream)?;
                                    if let Some(set) = self.layer_graphs.get_mut(&gkey) {
                                        set.post_tp_b[l] = Some(exec);
                                    }
                                } else {
                                    self.nv.drv.destroy_graph(g);
                                }
                            }
                        }
                    }
                }
            } else {
            let post_graph_exec = if use_graphs {
                self.layer_graphs.get(&gkey).and_then(|s| s.post[l])
            } else {
                None
            };
            if let Some(exec) = post_graph_exec {
                self.nv.drv.launch_graph(exec, self.stream)?;
                std::mem::swap(&mut d_h_cur, &mut d_h_nxt);
                std::mem::swap(&mut d_pre_cur, &mut d_pre_nxt);
            } else {
                let capturing_post = use_graphs && self.nv.drv.begin_capture(self.stream).is_ok();
                let d_sink = self.layers[l].d_attn_sink;
                if use_fused_fp4_mqa {
                    self.nv.launch_dsv41_mqa_attn_fp4_tc_multislot(
                        self.d_q,
                        self.d_slot_desc,
                        d_sink,
                        self.d_attn_o,
                        DSV41_RING_SIZE as u32,
                        nh as u32,
                        d_cos,
                        d_sin,
                        m as u32,
                        self.stream,
                    )?;
                } else {
                    self.nv.launch_dsv41_mqa_attn_tc_multislot_mxfp4(
                        self.d_q,
                        self.d_slot_desc,
                        d_sink,
                        self.d_attn_o,
                        DSV41_RING_SIZE as u32,
                        nh as u32,
                        d_cos,
                        d_sin,
                        m as u32,
                        self.stream,
                    )?;
                }

                let wo_a = self.layers[l].wo_a;
                let wo_b = self.layers[l].wo_b;
                self.nv.launch_dsv41_mxfp4_quant_act_b32(
                    self.d_attn_o,
                    self.d_act_q,
                    self.d_act_s,
                    m as u32,
                    (nh * hd) as u32,
                    self.stream,
                )?;
                self.nv.launch_dsv41_fp8_b32_grouped_wo_a_groups_sk4_quant(
                    self.d_act_q,
                    self.d_act_s,
                    wo_a.d_w,
                    wo_a.d_s,
                    self.d_act_q,
                    self.d_act_s,
                    self.d_wo_u,
                    self.d_fp8_sk_part,
                    self.fp8_sk_part_bytes,
                    m as u32,
                    8,
                    self.stream,
                )?;
                self.nv.launch_dsv41_fp8_b32_gemm_sk4_mhc_post(
                    self.d_act_q,
                    self.d_act_s,
                    wo_b.d_w,
                    wo_b.d_s,
                    d_h_cur,
                    self.d_post,
                    self.d_comb,
                    d_h_nxt,
                    self.d_sub_out,
                    self.d_fp8_sk_part,
                    self.fp8_sk_part_bytes,
                    m as u32,
                    wo_b.n,
                    wo_b.k,
                    self.stream,
                )?;
                std::mem::swap(&mut d_h_cur, &mut d_h_nxt);
                std::mem::swap(&mut d_pre_cur, &mut d_pre_nxt);
                if let Some(t) = tp2 { let _ = self.nv.drv.sync_stream(self.stream); t_attn += t.elapsed().as_secs_f64() * 1000.0; }

                // 2h. FFN mHC mixes + Wave-12c fused Sinkhorn + collapse + RMSNorm + b32 Quant -> (`d_x`, `d_act_q`, `d_act_s`)!
                let tp3 = if prof { Some(Instant::now()) } else { None };
                let d_hc_ffn_fn = self.layers[l].d_hc_ffn_fn;
                let d_hc_ffn_sb = self.layers[l].d_hc_ffn_sb;
                let d_ffn_norm = self.layers[l].d_ffn_norm;
                self.nv.launch_dsv41_f32_gemm(
                    d_h_cur,
                    d_hc_ffn_fn,
                    self.d_raw_mix,
                    m as u32,
                    24,
                    (4 * dim) as u32,
                    self.stream,
                )?;
                self.nv.launch_dsv41_mhc_sinkhorn_collapse_rmsnorm_quant(
                    d_h_cur,
                    self.d_raw_mix,
                    d_hc_ffn_sb,
                    d_pre_cur,
                    d_ffn_norm,
                    d_pre_nxt,
                    self.d_post,
                    self.d_comb,
                    self.d_x,
                    self.d_act_q,
                    self.d_act_s,
                    m as u32,
                    dim as u32,
                    eps,
                    hc_eps,
                    hc_iters,
                    self.stream,
                )?;
                if let Some(t) = tp3 { let _ = self.nv.drv.sync_stream(self.stream); t_mhc += t.elapsed().as_secs_f64() * 1000.0; }

                // 2i. MoE Router (activation already b32-quantized inside `mhc_sinkhorn_collapse_rmsnorm_quant`!)
                let gate_w = self.layers[l].gate_w;
                let d_gate_bias = self.layers[l].d_gate_bias;
                self.nv.launch_dsv41_bf16_gemm_sk(
                    self.d_x,
                    gate_w.d_w,
                    self.d_router_logits,
                    self.d_bf16_sk_part,
                    self.bf16_sk_part_bytes,
                    m as u32,
                    n_exp as u32,
                    dim as u32,
                    self.stream,
                )?;
                self.nv.launch_dsv41_router_sqrtsoftplus_topk(
                    self.d_router_logits,
                    d_gate_bias,
                    self.d_topk_idx,
                    self.d_topk_w,
                    m as u32,
                    n_exp as u32,
                    topk as u32,
                    rscale,
                    self.stream,
                )?;
                if capturing_post {
                    if let Ok(g) = self.nv.drv.end_capture(self.stream) {
                        if let Ok(exec) = self.nv.drv.instantiate_graph(g) {
                            self.nv.drv.destroy_graph(g);
                            self.nv.drv.launch_graph(exec, self.stream)?;
                            if let Some(set) = self.layer_graphs.get_mut(&gkey) {
                                set.post[l] = Some(exec);
                            }
                        } else {
                            self.nv.drv.destroy_graph(g);
                        }
                    }
                }
            }
            }

            let buf_idx = l & 1;
            let mut a2a_fused_reduce = false;
            let mut a2a_did_mhc_post = false;
            if let Some(fab) = self.dpep_fabric.clone() {
                if let Some(t) = tp4 {
                    let _ = self.nv.drv.sync_stream(self.stream);
                    t_rtr += t.elapsed().as_secs_f64() * 1000.0;
                }
                let tp5 = if prof { Some(Instant::now()) } else { None };
                let sw1 = self.layers[l].shared_w1;
                let sw3 = self.layers[l].shared_w3;
                let sw2 = self.layers[l].shared_w2;
                let d_aq = self.d_act_q;
                let d_as = self.d_act_s;
                let d_sg = self.d_shared_g;
                let d_su = self.d_shared_u;
                let d_sq = self.d_shared_q;
                let d_ss = self.d_shared_s;
                let d_so = self.d_shared_out;
                let d_skp = self.d_fp8_sk_part;
                let sk_bytes = self.fp8_sk_part_bytes;
                let m_ep = if use_tp && tp_r != 0 { 0 } else { m };
                let run_shared = !use_tp || tp_r == 0;
                if let Some(ref plan) = gpu_a2a_plan {
                    let total_slots = self.rank0_experts.total_vram_slots_per_layer();
                    let collect_hist = self.dpep_rank == 0 && self.eplb_hist_active && self.d_a2a_hist != 0;
                    let d_hist_l = if collect_hist {
                        self.d_a2a_hist + ((l * n_exp) * 4) as u64
                    } else {
                        0
                    };
                    let eplb_gen = fab.eplb_generation();
                    let a2a_gkey = (plan.step_desc.m_per_rank, plan.fp8_host_mode, eplb_gen, collect_hist);
                    let use_a2a_graph = use_graphs
                        && !use_tp
                        && std::env::var("COCOON_A2A_GRAPH").ok().as_deref() == Some("1")
                        && (self.moe_a2a_graphs.len() < 4 || self.moe_a2a_graphs.contains_key(&a2a_gkey));
                    let a2a_exec = if use_a2a_graph {
                        self.moe_a2a_graphs.get(&a2a_gkey).and_then(|v| v[l])
                    } else {
                        None
                    };
                    if let Some(exec) = a2a_exec {
                        self.nv.drv.launch_graph(exec, self.stream)?;
                        a2a_fused_reduce = true;
                        a2a_did_mhc_post = true;
                    } else {
                        let capturing_a2a = use_a2a_graph && self.nv.drv.begin_capture(self.stream).is_ok();
                        let nv_ref = &self.nv;
                        let stream_c = self.stream;
                        let exec_res = (|| -> Result<(), BackendError> {
                            fab.exchange_moe_layer_gpu_a2a(
                                plan,
                                self.dpep_rank,
                                l,
                                m_ep,
                                inter,
                                topk,
                                swiglu_lim,
                                total_slots,
                                nv_ref,
                                stream_c,
                                self.comm_stream,
                                self.ev_act_ready,
                                self.ev_rx_ready,
                                self.d_a2a_step_desc,
                                self.d_a2a_g2l_tables + ((l * n_exp) * 2) as u64,
                                self.d_a2a_owner_tables + (l * n_exp * 8) as u64,
                                self.d_a2a_exp_bases + ((l * total_slots) * 8) as u64,
                                d_hist_l,
                                d_aq,
                                d_as,
                                self.d_topk_idx,
                                self.d_topk_w,
                                d_so,
                                self.d_sub_out,
                                self.d_all_act_q,
                                self.d_all_act_s,
                                self.d_a2a_all_ti,
                                self.d_a2a_all_tw,
                                self.d_tasks,
                                self.d_a2a_tiles_b8,
                                self.d_a2a_tiles_b16,
                                self.d_a2a_tiles_b32,
                                self.d_a2a_tiles_b64,
                                self.d_a2a_cnt,
                                self.d_pair_tok,
                                self.d_pair_slot,
                                self.d_pair_w,
                                self.d_a2a_pair_meta,
                                self.d_mid_q,
                                self.d_mid_s,
                                self.d_all_slots_out,
                                self.d_peer_compact,
                                self.rank0_experts.fp8_e4m3_experts,
                                if is_mhc_owner && m_ep > 0 {
                                    Some((d_h_cur, self.d_post, self.d_comb, d_h_nxt))
                                } else {
                                    None
                                },
                                || {
                                    if !run_shared {
                                        return Ok(());
                                    }
                                    nv_ref.launch_dsv41_fp8_b32_dual_gemm_sk4_swiglu_quant(
                                        d_aq, d_as, sw1.d_w, sw1.d_s, sw3.d_w, sw3.d_s, d_sq, d_ss, d_sg, d_su,
                                        d_skp, sk_bytes, m as u32, inter as u32, sw1.k, swiglu_lim, stream_c,
                                    )
                                },
                                || {
                                    if !run_shared {
                                        return Ok(());
                                    }
                                    nv_ref.launch_dsv41_fp8_b32_gemm_sk4(
                                        d_sq, d_ss, sw2.d_w, sw2.d_s, d_so, d_skp, sk_bytes, m as u32, sw2.n, sw2.k, stream_c,
                                    )
                                },
                            )?;
                            Ok(())
                        })();
                        if capturing_a2a {
                            match self.nv.drv.end_capture(self.stream) {
                                Ok(g) => {
                                    if exec_res.is_ok() {
                                        if let Ok(exec) = self.nv.drv.instantiate_graph(g) {
                                            self.nv.drv.destroy_graph(g);
                                            self.nv.drv.launch_graph(exec, self.stream)?;
                                            let nl = self.layers.len();
                                            self.moe_a2a_graphs
                                                .entry(a2a_gkey)
                                                .or_insert_with(|| vec![None; nl])[l] = Some(exec);
                                        } else {
                                            self.nv.drv.destroy_graph(g);
                                            return Err(BackendError::Device("moe_a2a graph instantiate failed".into()));
                                        }
                                    } else {
                                        self.nv.drv.destroy_graph(g);
                                        exec_res?;
                                    }
                                }
                                Err(e) => {
                                    exec_res?;
                                    return Err(e);
                                }
                            }
                        } else {
                            exec_res?;
                        }
                        a2a_fused_reduce = true;
                        a2a_did_mhc_post = is_mhc_owner;
                    }
                } else {
                let nv_ref = &self.nv;
                let stream_c = self.stream;
                // Wave-4/7b Dual-Stream Overlapped Symmetric DPw+EPw All-to-All:
                // - Phase 1 DMAs topk + FP8 acts on `comm_stream` while `stream` overlaps `sw1+sw3+swiglu_quant`!
                // - Phase 2 overlaps remote HtoD on `comm_stream` with `sw1+sw3`, then overlaps DtoH with `copy_rows_indexed` + `sw2`!
                // - Wave-7b (Lean 4 Theorem 45): in TP mode, ONLY Rank 0 runs full `sw1+sw3+sw2` (100% hidden behind
                //   EP Phase 1/2, `0-ULP` identical to TP=1), eliminating 40 `sw2` AllReduces & `r1..r3` p2w drag!
                // - Optional BF16 combine only allowed on pure decode (`!capture_taps && rows == m`)!
                let allow_bf16 = !capture_taps && compute_logits_rows.map(|r| r.len() == m).unwrap_or(false);
                fab.exchange_moe_layer(
                    self.dpep_rank,
                    l,
                    m_ep,
                    inter,
                    topk,
                    swiglu_lim,
                    allow_bf16,
                    nv_ref,
                    &mut self.rank0_experts,
                    &mut self.pin_stage,
                    stream_c,
                    self.comm_stream,
                    self.ev_act_ready,
                    self.ev_rx_ready,
                    d_aq,
                    d_as,
                    self.d_topk_idx,
                    self.d_topk_w,
                    self.d_slots_out,
                    self.d_all_act_q,
                    self.d_all_act_s,
                    self.d_tasks,
                    self.d_tiles,
                    self.d_pair_tok,
                    self.d_pair_slot,
                    self.d_pair_w,
                    self.d_mid_q,
                    self.d_mid_s,
                    self.d_all_slots_out,
                    self.d_peer_compact,
                    self.d_peer_idx,
                    if prof_any { Some(&mut ep_sub) } else { None },
                    || {
                        if !run_shared {
                            return Ok(());
                        }
                        nv_ref.launch_dsv41_fp8_b32_dual_gemm_sk4(
                            d_aq, d_as, sw1.d_w, sw1.d_s, d_sg, sw1.n, sw3.d_w, sw3.d_s, d_su, sw3.n,
                            d_skp, sk_bytes, m as u32, sw1.k, stream_c,
                        )?;
                        nv_ref.launch_dsv41_swiglu_clamped_quant_b32(
                            d_sg, d_su, d_sq, d_ss, m as u32, inter as u32, swiglu_lim, stream_c,
                        )
                    },
                    || {
                        if !run_shared {
                            return Ok(());
                        }
                        nv_ref.launch_dsv41_fp8_b32_gemm_sk4(
                            d_sq, d_ss, sw2.d_w, sw2.d_s, d_so, d_skp, sk_bytes, m as u32, sw2.n, sw2.k, stream_c,
                        )
                    },
                )?;
                }
                if prof_any && l + 1 == self.layers.len() {
                    *fab.rank_prof[self.dpep_rank].lock().unwrap() = ep_sub;
                }
                if let Some(t) = tp5 {
                    let _ = self.nv.drv.sync_stream(self.stream);
                    t_ep += t.elapsed().as_secs_f64() * 1000.0;
                }
            } else {
                // Single-GPU / Rank-0 master ep_pool path
                unsafe {
                    self.nv.drv.download_async_raw(
                        self.pin_topk_idx.as_mut_ptr(),
                        self.d_topk_idx,
                        m * topk * 4,
                        self.stream,
                    )?;
                    self.nv.drv.download_async_raw(
                        self.pin_topk_w.as_mut_ptr(),
                        self.d_topk_w,
                        m * topk * 4,
                        self.stream,
                    )?;
                    if self.ep_pool.is_some() {
                        self.nv.drv.download_async_raw(
                            self.pin_act_q.as_mut_ptr(),
                            self.d_act_q,
                            m * dim,
                            self.stream,
                        )?;
                        self.nv.drv.download_async_raw(
                            self.pin_act_s.as_mut_ptr(),
                            self.d_act_s,
                            m * (dim / 32),
                            self.stream,
                        )?;
                    }
                }
                self.nv.drv.sync_stream(self.stream)?;
                if let Some(t) = tp4 { t_rtr += t.elapsed().as_secs_f64() * 1000.0; }
                let h_topk_idx = unsafe {
                    std::slice::from_raw_parts(self.pin_topk_idx.as_ptr() as *const u32, m * topk)
                };
                let h_topk_w = unsafe {
                    std::slice::from_raw_parts(self.pin_topk_w.as_ptr() as *const f32, m * topk)
                };
                if let Some(ref pool) = self.ep_pool {
                    pool.dispatch_peers_async(
                        buf_idx,
                        l,
                        m,
                        dim,
                        topk,
                        swiglu_lim,
                        &self.pin_act_q.as_slice()[..m * dim],
                        &self.pin_act_s.as_slice()[..m * (dim / 32)],
                        h_topk_idx,
                        h_topk_w,
                    );
                }

                run_local_ep_moe_rank_pinned(
                    &self.nv,
                    &mut self.rank0_experts,
                    &mut self.pin_stage,
                    self.stream,
                    l,
                    m,
                    dim,
                    inter,
                    topk,
                    swiglu_lim,
                    h_topk_idx,
                    h_topk_w,
                    self.d_act_q,
                    self.d_act_s,
                    self.d_tasks,
                    self.d_tiles,
                    self.d_pair_tok,
                    self.d_pair_slot,
                    self.d_pair_w,
                    self.d_mid_q,
                    self.d_mid_s,
                    self.d_slots_out,
                )?;

                let sw1 = self.layers[l].shared_w1;
                let sw3 = self.layers[l].shared_w3;
                let sw2 = self.layers[l].shared_w2;
                self.nv.launch_dsv41_fp8_b32_dual_gemm_sk4(
                    self.d_act_q, self.d_act_s, sw1.d_w, sw1.d_s, self.d_shared_g, sw1.n,
                    sw3.d_w, sw3.d_s, self.d_shared_u, sw3.n, self.d_fp8_sk_part, self.fp8_sk_part_bytes,
                    m as u32, sw1.k, self.stream,
                )?;
                self.nv.launch_dsv41_swiglu_clamped_quant_b32(
                    self.d_shared_g, self.d_shared_u, self.d_shared_q, self.d_shared_s,
                    m as u32, inter as u32, swiglu_lim, self.stream,
                )?;
                self.nv.launch_dsv41_fp8_b32_gemm_sk4(
                    self.d_shared_q, self.d_shared_s, sw2.d_w, sw2.d_s, self.d_shared_out,
                    self.d_fp8_sk_part, self.fp8_sk_part_bytes, m as u32, sw2.n, sw2.k, self.stream,
                )?;

                if let Some(ref pool) = self.ep_pool {
                    pool.wait_and_upload_peers_to_gpu(
                        buf_idx,
                        dim,
                        &self.nv,
                        self.d_peer_compact,
                        self.d_peer_idx,
                        self.d_slots_out,
                        self.stream,
                    )?;
                }
            }

            let tp_post = if prof { Some(Instant::now()) } else { None };
            if is_mhc_owner {
                if !a2a_fused_reduce {
                    self.nv.launch_dsv41_moe_reduce_slots_add_shared(
                        self.d_slots_out,
                        self.d_shared_out,
                        self.d_sub_out,
                        m as u32,
                        dim as u32,
                        topk as u32,
                        self.stream,
                    )?;
                }
                if !a2a_did_mhc_post {
                    self.nv.launch_dsv41_mhc_post(
                        d_h_cur,
                        self.d_sub_out,
                        self.d_post,
                        self.d_comb,
                        d_h_nxt,
                        dim as u32,
                        m as u32,
                        self.stream,
                    )?;
                }
                std::mem::swap(&mut d_h_cur, &mut d_h_nxt);
                std::mem::swap(&mut d_pre_cur, &mut d_pre_nxt);
            }
            if let Some(t) = tp_post {
                let _ = self.nv.drv.sync_stream(self.stream);
                t_post += t.elapsed().as_secs_f64() * 1000.0;
            }
        }

        // 3. Final mHC collapse + RMSNorm + BF16 LM Head (`[n_logits, 129280]`)
        let tp_h = if prof { let _ = self.nv.drv.sync_stream(self.stream); Some(Instant::now()) } else { None };
        if let Some(rows) = compute_logits_rows {
            if !rows.is_empty() {
                if use_tp {
                    let v_loc = self.head.n / (tp as u32);
                    let head_use = self.head.slice_n((tp_r as u32) * v_loc, v_loc);
                    let n_out = rows.len() as u32;
                    let fab_hd = self.dpep_fabric.clone().unwrap();
                    if tp_r == 0 {
                        self.nv.launch_dsv41_mhc_collapse_rmsnorm(
                            d_h_cur, d_pre_cur, self.d_final_norm, self.d_x, dim as u32, eps, m as u32, self.stream,
                        )?;
                        let d_head_in =
                            if rows.len() == m && rows.iter().enumerate().all(|(i, &r)| r == i as u32) {
                                self.d_x
                            } else {
                                self.pin_stage.tok_ids_mut(1)[..rows.len()].copy_from_slice(rows);
                                unsafe {
                                    self.nv.drv.upload_async_raw(
                                        self.d_tok_ids, self.pin_stage.tok_ids_ptr(1), rows.len() * 4, self.stream,
                                    )?;
                                }
                                self.nv.launch_dsv41_gather_rows(
                                    self.d_x, self.d_sub_out, self.d_tok_ids, dim as u32, n_out, self.stream,
                                )?;
                                self.d_sub_out
                            };
                        fab_hd.tp_broadcast_from_rank0_overlapped_f32(
                            0, 0, n_out as usize, &self.nv, d_head_in, self.stream, self.comm_stream, self.ev_act_ready,
                            || {
                                self.nv.launch_dsv41_bf16_head_gemm(
                                    d_head_in, head_use.d_w, self.d_logits, n_out, head_use.n, head_use.k, self.stream,
                                )
                            },
                        )?;
                    } else {
                        fab_hd.tp_broadcast_from_rank0_overlapped_f32(
                            0, tp_r, n_out as usize, &self.nv, self.d_x, self.stream, self.comm_stream, self.ev_act_ready,
                            || Ok(()),
                        )?;
                        self.nv.launch_dsv41_bf16_head_gemm(
                            self.d_x, head_use.d_w, self.d_logits, n_out, head_use.n, head_use.k, self.stream,
                        )?;
                    }
                } else {
                    self.nv.launch_dsv41_mhc_collapse_rmsnorm(
                        d_h_cur,
                        d_pre_cur,
                        self.d_final_norm,
                        self.d_x,
                        dim as u32,
                        eps,
                        m as u32,
                        self.stream,
                    )?;
                    let (d_head_in, n_out) =
                        if rows.len() == m && rows.iter().enumerate().all(|(i, &r)| r == i as u32) {
                            (self.d_x, m as u32)
                        } else {
                            self.pin_stage.tok_ids_mut(1)[..rows.len()].copy_from_slice(rows);
                            unsafe {
                                self.nv.drv.upload_async_raw(
                                    self.d_tok_ids,
                                    self.pin_stage.tok_ids_ptr(1),
                                    rows.len() * 4,
                                    self.stream,
                                )?;
                            }
                            self.nv.launch_dsv41_gather_rows(
                                self.d_x,
                                self.d_sub_out,
                                self.d_tok_ids,
                                dim as u32,
                                rows.len() as u32,
                                self.stream,
                            )?;
                            (self.d_sub_out, rows.len() as u32)
                        };
                    self.nv.launch_dsv41_bf16_head_gemm(
                        d_head_in,
                        self.head.d_w,
                        self.d_logits,
                        n_out,
                        self.head.n,
                        self.head.k,
                        self.stream,
                    )?;
                }
            }
        }
        if let Some(t) = tp_h {
            let _ = self.nv.drv.sync_stream(self.stream);
            t_head += t.elapsed().as_secs_f64() * 1000.0;
            let tot = t_step_all.elapsed().as_secs_f64() * 1000.0;
            println!(
                "[PROF m_local={m:3}] total={tot:6.2}ms | eng={t_eng:5.2} | mhc={t_mhc:5.2} | attn={t_attn:6.2} | rtr={t_rtr:5.2} | ep_moe={t_ep:6.2} (p1={:.2} p1w={:.2} htod={:.2} moe={:.2} dtoh={:.2} p2w={:.2} p3={:.2}) | post={t_post:5.2} | head={t_head:6.2}",
                ep_sub.p1_tx_ms, ep_sub.p1_bar_wait_ms, ep_sub.p2_htod_ms, ep_sub.p2_moe_ms, ep_sub.p2_dtoh_ms, ep_sub.p2_bar_wait_ms, ep_sub.p3_scatter_ms
            );
            if let Some(ref fab) = self.dpep_fabric {
                let mut per_r = String::new();
                for r in 0..fab.world() {
                    let rp = *fab.rank_prof[r].lock().unwrap();
                    use std::fmt::Write;
                    let _ = write!(
                        per_r,
                        " r{r}[p={},moe={:.1},w={:.1}]",
                        rp.pairs_exec, rp.p2_moe_ms, rp.p2_bar_wait_ms
                    );
                }
                println!("[PROF-RANKS]{per_r}");
            }
        }

        if ktrace_this {
            self.nv.drv.trace_end_and_report(self.stream, &format!("W12C_M{m}"))?;
        }
        if gpu_a2a_plan.is_some() && compute_logits_rows.is_none() {
            self.nv.drv.sync_stream(self.stream)?;
        }
        for &(sid, pos, _) in items {
            if pos + 1 > self.slots[sid].pos {
                self.slots[sid].pos = pos + 1;
            }
        }
        self.lfu_seen_toks += m as u64;
        if self.lfu_warmup_toks > 0 && !self.lfu_rebalanced && self.lfu_seen_toks >= self.lfu_warmup_toks {
            self.lfu_rebalanced = true;
            self.nv.drv.sync_stream(self.stream)?;
            let t_rb = Instant::now();
            let sw = self.rebalance_hot_experts()?;
            println!(
                "[dsv41-mxfp4] LFU hot-expert rebalance after {} tokens: {} VRAM<->DDR5 swaps in {:.2}s (0-ULP preserved)",
                self.lfu_seen_toks,
                sw,
                t_rb.elapsed().as_secs_f64()
            );
        }
        Ok(())
    }

    /// Promote the hottest experts into HBM3e VRAM across Rank 0 and all PCIe EP peer ranks.
    pub fn rebalance_hot_experts(&mut self) -> Result<usize, BackendError> {
        let mut total = self.rank0_experts.rebalance_hot_experts(&self.nv.drv)?;
        if let Some(ref pool) = self.ep_pool {
            total += pool.rebalance_peers()?;
        }
        Ok(total)
    }

    /// Wave-5 True Two-Batch Overlap (TBO / DualPipe) 40-layer forward pass (`0-ULP` exact, Lean 4 Theorem 29)!
    /// Runs micro-batch `A = items[0..split_idx]` and micro-batch `B = items[split_idx..m]` 180° out of phase
    /// so ALL PCIe Gen5 HtoD/DtoH transfers and `bar_dispatch` / `bar_combine` barrier waits execute in parallel
    /// behind GPU `Attn + mHC + MoE` compute!
    fn forward_tokens_core_tbo(
        &mut self,
        items: &[(usize, usize, u32)],
        split_idx: usize,
        compute_logits_rows: Option<&[u32]>,
        capture_taps: bool,
    ) -> Result<(), BackendError> {
        let fab = self.dpep_fabric.clone().expect("TBO requires dpep_fabric");
        let m = items.len();
        let m_a = split_idx;
        let m_b = m - split_idx;
        let items_a = &items[..m_a];
        let items_b = &items[m_a..];

        let dim = self.cfg.hidden_size;
        let inter = self.cfg.moe_intermediate_size;
        let nh = self.cfg.num_attention_heads;
        let hd = self.cfg.head_dim;
        let rd = self.cfg.qk_rope_head_dim;
        let eps = self.cfg.rms_norm_eps;
        let hc_eps = self.cfg.hc_eps;
        let hc_iters = self.cfg.hc_sinkhorn_iters as u32;
        let topk = self.cfg.num_experts_per_tok;
        let n_exp = self.cfg.n_routed_experts;
        let swiglu_lim = self.cfg.swiglu_limit;
        let rscale = self.cfg.routed_scaling_factor;
        let allow_bf16 = !capture_taps && compute_logits_rows.map(|r| r.len() == m).unwrap_or(false);
        let n_layers = self.layers.len();
        let prof_any = std::env::var("COCOON_DPEP_PROFILE").ok().as_deref() == Some("1");
        let prof = prof_any && self.dpep_rank == 0;
        let t_tbo_all = if prof { Some(Instant::now()) } else { None };

        // Extract Copy device pointers & stream handles for Pipe B before borrowing `self`
        let (
            comm_b, ev_b_act, ev_b_rx,
            pb_h_a, pb_h_b, pb_pre_a, pb_pre_b, pb_post, pb_comb,
            pb_aq, pb_as, pb_ti, pb_tw, pb_sg, pb_so, pb_slots,
            pb_all_aq, pb_all_as, pb_compact, pb_idx,
            pb_tasks, pb_tiles, pb_pt, pb_ps, pb_pw,
        ) = {
            let tb = self.tbo_bufs.as_ref().unwrap();
            (
                tb.comm_stream_b, tb.ev_b_act_ready, tb.ev_b_rx_ready,
                tb.d_h_a_b, tb.d_h_b_b, tb.d_pre_a_b, tb.d_pre_b_b, tb.d_post_b, tb.d_comb_b,
                tb.d_act_q_b, tb.d_act_s_b, tb.d_topk_idx_b, tb.d_topk_w_b, tb.d_shared_g_b, tb.d_shared_out_b, tb.d_slots_out_b,
                tb.d_all_act_q_b, tb.d_all_act_s_b, tb.d_peer_compact_b, tb.d_peer_idx_b,
                tb.d_tasks_b, tb.d_tiles_b, tb.d_pair_tok_b, tb.d_pair_slot_b, tb.d_pair_w_b,
            )
        };

        // 1. Update token histories, embed BOTH Pipe A and Pipe B, submit unified background Engram gather!
        {
            let tid_pin = self.pin_stage.tok_ids_mut(0);
            for (mi, &(sid, pos, tid)) in items.iter().enumerate() {
                let sl = &mut self.slots[sid];
                if sl.token_history.len() <= pos {
                    sl.token_history.resize(pos + 1, 2);
                }
                sl.token_history[pos] = tid;
                tid_pin[mi] = tid;
            }
        }
        unsafe {
            self.nv.drv.upload_async_raw(self.d_tok_ids, self.pin_stage.tok_ids_ptr(0), m * 4, self.stream)?;
            self.nv.drv.upload_async_raw(self.d_pre_a, self.pin_stage.pre_init_ptr(), m_a * 4 * 4, self.stream)?;
            self.nv.drv.upload_async_raw(pb_pre_a, self.pin_stage.pre_init_ptr(), m_b * 4 * 4, self.stream)?;
        }
        self.nv.launch_dsv41_embed_bf16_expand_hc(
            self.d_tok_ids, self.d_embed_bf16, self.d_h_a, m_a as u32, dim as u32, self.cfg.hc_mult as u32, self.stream,
        )?;
        self.nv.launch_dsv41_embed_bf16_expand_hc(
            self.d_tok_ids + (m_a * 4) as u64, self.d_embed_bf16, pb_h_a, m_b as u32, dim as u32, self.cfg.hc_mult as u32, self.stream,
        )?;

        let eng_q_bytes = m * 6144;
        let eng_s_bytes = m * 192;
        let eng_q_stride = self.max_m * 6144;
        let eng_s_stride = self.max_m * 192;
        let mut eng_submitted = false;
        if let Some(ref worker) = self.engram_worker {
            let mut windows: Vec<([u32; 4], usize)> = Vec::with_capacity(m);
            for &(sid, pos, _) in items {
                let hist = self.slots[sid].token_history.as_slice();
                let lo = pos.saturating_sub(3);
                let slice_end = (pos + 1).min(hist.len());
                let mut w4 = [2u32; 4];
                let mut len = 0usize;
                if lo < slice_end {
                    for &tid in &hist[lo..slice_end] {
                        w4[len] = tid;
                        len += 1;
                    }
                }
                windows.push((w4, len));
            }
            worker.submit(
                &windows,
                self.eng_q_pinned.as_mut_ptr() as usize,
                self.eng_s_pinned.as_mut_ptr() as usize,
                eng_q_stride,
                eng_s_stride,
            );
            eng_submitted = true;
        }

        // Per-pipe CSA2 sparse state
        let mut active_kv_src_i_a: usize = 0;
        let mut active_kv_src_i_b: usize = 0;
        let mut active_n_comp_a = vec![0u32; m_a];
        let mut active_is_sparse_a = vec![false; m_a];
        let mut active_n_comp_b = vec![0u32; m_b];
        let mut active_is_sparse_b = vec![false; m_b];
        let mut eng_decoded_layer = [false; 2];

        // Temporarily take `state_a` and `state_b` out of `self.tbo_bufs` (zero allocs, zero borrow conflicts!)
        let (mut st_a, mut st_b) = {
            let tb = self.tbo_bufs.as_mut().unwrap();
            (
                std::mem::replace(&mut tb.state_a, TboPipeExchangeState::new(0, 0)),
                std::mem::replace(&mut tb.state_b, TboPipeExchangeState::new(0, 0)),
            )
        };

        // Helper closure-style macro for PRE(pipe, l) + TX_DtoH(pipe, l) + Shared_w1w3(pipe, l)
        let run_pre_and_tx = |eng: &mut Self,
                              pipe: usize,
                              l: usize,
                              p_items: &[(usize, usize, u32)],
                              row_off: usize,
                              d_h_a_p: CuDevicePtr,
                              d_h_b_p: CuDevicePtr,
                              d_pre_a_p: CuDevicePtr,
                              d_pre_b_p: CuDevicePtr,
                              d_post_p: CuDevicePtr,
                              d_comb_p: CuDevicePtr,
                              d_aq_p: CuDevicePtr,
                              d_as_p: CuDevicePtr,
                              d_ti_p: CuDevicePtr,
                              d_tw_p: CuDevicePtr,
                              d_sg_p: CuDevicePtr,
                              c_stream: CuStream,
                              ev_act: CuEvent,
                              kv_si_cur: &mut usize,
                              n_comp: &mut [u32],
                              is_sparse: &mut [bool],
                              eng_dec: &mut [bool; 2]| -> Result<(), BackendError> {
            let pm = p_items.len();
            // Engram injection (layers 1 & 14): decode whole `[0..m)` once on Pipe A, gate disjoint slice per pipe!
            if let Some(el_idx) = eng.cfg.engram_layer_ids.iter().position(|&id| id == l) {
                if let (Some(ref engram_rt), Some(ewkv), Some(d_qk)) = (
                    &eng.engram,
                    eng.layers[l].engram_wkv,
                    eng.layers[l].d_engram_qk,
                ) {
                    if !eng_dec[el_idx] {
                        let (src_q_ptr, src_s_ptr) = if eng_submitted {
                            eng.engram_worker.as_ref().unwrap().wait_layer(el_idx)?;
                            unsafe {
                                (
                                    (eng.eng_q_pinned.as_ptr() as *const u8).add(el_idx * eng_q_stride) as *const std::ffi::c_void,
                                    (eng.eng_s_pinned.as_ptr() as *const u8).add(el_idx * eng_s_stride) as *const std::ffi::c_void,
                                )
                            }
                        } else {
                            let mut windows: Vec<([u32; 4], usize)> = Vec::with_capacity(m);
                            for &(sid, pos, _) in items {
                                let hist = eng.slots[sid].token_history.as_slice();
                                let lo = pos.saturating_sub(3);
                                let slice_end = (pos + 1).min(hist.len());
                                let mut w4 = [2u32; 4];
                                let mut len = 0usize;
                                if lo < slice_end {
                                    for &tid in &hist[lo..slice_end] { w4[len] = tid; len += 1; }
                                }
                                windows.push((w4, len));
                            }
                            let (q_sl, s_sl) = unsafe {
                                (
                                    std::slice::from_raw_parts_mut(eng.eng_q_pinned.as_mut_ptr() as *mut u8, eng_q_bytes),
                                    std::slice::from_raw_parts_mut(eng.eng_s_pinned.as_mut_ptr() as *mut u8, eng_s_bytes),
                                )
                            };
                            let mut hs = Vec::new();
                            engram_rt.copy_batch_windows_raw(el_idx, &windows, q_sl, s_sl, &mut hs)?;
                            (eng.eng_q_pinned.as_ptr(), eng.eng_s_pinned.as_ptr())
                        };
                        unsafe {
                            eng.nv.drv.upload_async_raw(eng.d_eng_q, src_q_ptr, eng_q_bytes, eng.stream)?;
                            eng.nv.drv.upload_async_raw(eng.d_eng_s, src_s_ptr, eng_s_bytes, eng.stream)?;
                        }
                        eng.nv.launch_dsv41_engram_decode_fp8(eng.d_eng_q, eng.d_eng_s, eng.d_eng_in, m as u32, 6144, eng.stream)?;
                        eng.launch_fp8_linear(&ewkv, eng.d_eng_in, eng.d_eng_kv, m as u32)?;
                        eng_dec[el_idx] = true;
                    }
                    let d_eng_kv_off = eng.d_eng_kv + (row_off * 25600 * 4) as u64;
                    eng.nv.launch_dsv41_engram_gate(d_h_a_p, d_eng_kv_off, d_qk, dim as u32, eps, pm as u32, eng.stream)?;
                }
            }

            if capture_taps {
                if let Some(slot) = eng.cfg.dspark_target_layer_ids.iter().position(|&id| id == l) {
                    let d_taps_off = eng.d_taps + (row_off * 3 * dim * 4) as u64;
                    eng.nv.launch_dsv41_mean_streams(d_h_a_p, d_taps_off, dim as u32, slot as u32, pm as u32, eng.stream)?;
                }
            }

            // Attn mHC + QKV + RoPE + KV scatter
            let d_hc_attn_fn = eng.layers[l].d_hc_attn_fn;
            let d_hc_attn_sb = eng.layers[l].d_hc_attn_sb;
            let d_attn_norm = eng.layers[l].d_attn_norm;
            eng.nv.launch_dsv41_f32_gemm(d_h_a_p, d_hc_attn_fn, eng.d_raw_mix, pm as u32, 24, (4 * dim) as u32, eng.stream)?;
            eng.nv.launch_dsv41_mhc_sinkhorn_collapse_rmsnorm_mxfp4(
                d_h_a_p, eng.d_raw_mix, d_hc_attn_sb, d_pre_a_p, d_attn_norm, d_pre_b_p, d_post_p, d_comb_p, eng.d_x,
                pm as u32, dim as u32, eps, hc_eps, hc_iters, eng.stream,
            )?;

            let ratio = eng.layers[l].ratio;
            let (d_cos, d_sin) = if ratio > 0 { (eng.d_rope_comp_cos, eng.d_rope_comp_sin) } else { (eng.d_rope_plain_cos, eng.d_rope_plain_sin) };
            let wq_a = eng.layers[l].wq_a;
            let wq_b = eng.layers[l].wq_b;
            let wkv = eng.layers[l].wkv;
            let d_q_norm = eng.layers[l].d_q_norm;
            let d_kv_norm = eng.layers[l].d_kv_norm;

            eng.nv.launch_dsv41_mxfp4_quant_act_b32(eng.d_x, d_aq_p, d_as_p, pm as u32, wq_a.k, eng.stream)?;
            eng.nv.launch_dsv41_fp8_b32_dual_gemm(
                d_aq_p, d_as_p, wq_a.d_w, wq_a.d_s, eng.d_qa, wq_a.n, wkv.d_w, wkv.d_s, eng.d_kv, wkv.n, pm as u32, wq_a.k, eng.stream,
            )?;
            eng.nv.launch_dsv41_rmsnorm_bf16w(eng.d_qa, d_q_norm, eng.d_qa, pm as u32, eng.cfg.q_lora_rank as u32, eps, eng.stream)?;
            eng.nv.launch_dsv41_mxfp4_quant_act_b32(eng.d_qa, d_aq_p, d_as_p, pm as u32, wq_b.k, eng.stream)?;
            eng.nv.launch_dsv41_fp8_b32_gemm(d_aq_p, d_as_p, wq_b.d_w, wq_b.d_s, eng.d_q, pm as u32, wq_b.n, wq_b.k, eng.stream)?;
            eng.nv.launch_dsv41_rmsnorm_bf16w(eng.d_kv, d_kv_norm, eng.d_kv, pm as u32, hd as u32, eps, eng.stream)?;

            {
                let descs = eng.pin_stage.slot_pre_mut(l);
                for (mi, &(sid, pos, _)) in p_items.iter().enumerate() {
                    let w_lo = (pos + 1).saturating_sub(eng.cfg.sliding_window) as u32;
                    descs[row_off + mi] = Dsv41BatchSlotDesc {
                        d_ring_kv: eng.slots[sid].d_ring_kv[l],
                        d_comp_kv: 0,
                        d_c_idx: eng.d_iota_idx,
                        pos: pos as u32,
                        w_lo,
                        w_hi: (pos + 1) as u32,
                        n_comp: 0,
                        d_comp_sc: 0,
                    };
                }
            }
            let desc_sz = std::mem::size_of::<Dsv41BatchSlotDesc>();
            unsafe {
                let p_pre = (eng.pin_stage.slot_pre_ptr(l) as *const u8).add(row_off * desc_sz) as *const std::ffi::c_void;
                eng.nv.drv.upload_async_raw(eng.d_slot_desc, p_pre, pm * desc_sz, eng.stream)?;
            }
            eng.nv.launch_dsv41_rope_tail_multislot_mxfp4(eng.d_q, d_cos, d_sin, eng.d_slot_desc, nh as u32, hd as u32, rd as u32, false, pm as u32, eng.stream)?;
            eng.nv.launch_dsv41_rope_tail_multislot_mxfp4(eng.d_kv, d_cos, d_sin, eng.d_slot_desc, 1, hd as u32, rd as u32, false, pm as u32, eng.stream)?;
            eng.nv.launch_dsv41_mxfp4_act_quant_inplace_b32(eng.d_kv, pm as u32, hd as u32, eng.stream)?;
            eng.nv.launch_dsv41_kv_ring_scatter_multislot(eng.d_kv, eng.d_slot_desc, hd as u32, DSV41_RING_SIZE as u32, pm as u32, eng.stream)?;

            if let Some(kv_si) = eng.layers[l].kv_src_idx {
                *kv_si_cur = kv_si;
                eng.run_csa2_compressor_batch(l, kv_si, ratio, p_items, row_off, d_cos, d_sin, capture_taps)?;
            }
            if ratio > 0 && eng.layers[l].is_idx_src {
                eng.run_csa2_indexer_batch(l, *kv_si_cur, ratio, p_items, row_off, d_aq_p, d_as_p, d_cos, d_sin, n_comp, is_sparse)?;
            }
            let fp4_mqa_env = std::env::var("COCOON_FUSED_FP4_MQA").ok();
            let use_fused_fp4_mqa = ratio > 0
                && eng.nv.has_dsv41_mqa_fp4_ms()
                && match fp4_mqa_env.as_deref() {
                    Some("0") => false,
                    Some("1") => true,
                    _ => pm >= 32,
                };
            if use_fused_fp4_mqa {
                {
                    let descs = eng.pin_stage.slot_post_mut(l);
                    for (mi, &(sid, pos, _)) in p_items.iter().enumerate() {
                        let w_lo = (pos + 1).saturating_sub(eng.cfg.sliding_window) as u32;
                        let c_idx_ptr = if is_sparse[mi] {
                            eng.d_batch_c_idx + ((row_off + mi) * eng.cfg.index_topk * 4) as u64
                        } else {
                            0u64
                        };
                        descs[row_off + mi] = Dsv41BatchSlotDesc {
                            d_ring_kv: eng.slots[sid].d_ring_kv[l],
                            d_comp_kv: eng.slots[sid].d_comp_pk[*kv_si_cur],
                            d_c_idx: c_idx_ptr,
                            pos: pos as u32,
                            w_lo,
                            w_hi: (pos + 1) as u32,
                            n_comp: n_comp[mi],
                            d_comp_sc: eng.slots[sid].d_comp_sc[*kv_si_cur],
                        };
                    }
                }
                unsafe {
                    let p_post = (eng.pin_stage.slot_post_ptr(l) as *const u8).add(row_off * desc_sz) as *const std::ffi::c_void;
                    eng.nv.drv.upload_async_raw(eng.d_slot_desc, p_post, pm * desc_sz, eng.stream)?;
                }
            } else if ratio > 0 {
                let mut max_nc = 0u32;
                {
                    let fp4_descs = eng.pin_stage.fp4_descs_mut(l);
                    for (mi, &(sid, _, _)) in p_items.iter().enumerate() {
                        let nc = n_comp[mi];
                        if nc > max_nc { max_nc = nc; }
                        let c_idx_ptr = if is_sparse[mi] {
                            eng.d_batch_c_idx + ((row_off + mi) * eng.cfg.index_topk * 4) as u64
                        } else {
                            0u64
                        };
                        fp4_descs[row_off + mi] = Dsv41Fp4GatherDesc {
                            d_pk_base: eng.slots[sid].d_comp_pk[*kv_si_cur],
                            d_sc_base: eng.slots[sid].d_comp_sc[*kv_si_cur],
                            d_c_idx: c_idx_ptr,
                            n_comp: nc,
                            _pad: 0,
                        };
                    }
                }
                {
                    let descs = eng.pin_stage.slot_post_mut(l);
                    for (mi, &(sid, pos, _)) in p_items.iter().enumerate() {
                        let w_lo = (pos + 1).saturating_sub(eng.cfg.sliding_window) as u32;
                        descs[row_off + mi] = Dsv41BatchSlotDesc {
                            d_ring_kv: eng.slots[sid].d_ring_kv[l],
                            d_comp_kv: eng.d_comp_unpack + (mi * eng.cfg.index_topk * hd * 4) as u64,
                            d_c_idx: eng.d_iota_idx,
                            pos: pos as u32,
                            w_lo,
                            w_hi: (pos + 1) as u32,
                            n_comp: n_comp[mi],
                            d_comp_sc: 0,
                        };
                    }
                }
                if max_nc > 0 {
                    let fsz = std::mem::size_of::<Dsv41Fp4GatherDesc>();
                    unsafe {
                        let p_fp4 = (eng.pin_stage.fp4_descs_ptr(l) as *const u8).add(row_off * fsz) as *const std::ffi::c_void;
                        eng.nv.drv.upload_async_raw(eng.d_fp4_desc, p_fp4, pm * fsz, eng.stream)?;
                    }
                    eng.nv.launch_dsv41_fp4_gather_unpack_multislot_b16(
                        eng.d_fp4_desc, eng.d_comp_unpack, eng.cfg.index_topk as u32, max_nc, pm as u32, eng.stream,
                    )?;
                }
                unsafe {
                    let p_post = (eng.pin_stage.slot_post_ptr(l) as *const u8).add(row_off * desc_sz) as *const std::ffi::c_void;
                    eng.nv.drv.upload_async_raw(eng.d_slot_desc, p_post, pm * desc_sz, eng.stream)?;
                }
            }

            let d_sink = eng.layers[l].d_attn_sink;
            if use_fused_fp4_mqa {
                eng.nv.launch_dsv41_mqa_attn_fp4_tc_multislot(
                    eng.d_q, eng.d_slot_desc, d_sink, eng.d_attn_o, DSV41_RING_SIZE as u32, nh as u32, d_cos, d_sin, pm as u32, eng.stream,
                )?;
            } else {
                eng.nv.launch_dsv41_mqa_attn_tc_multislot_mxfp4(
                    eng.d_q, eng.d_slot_desc, d_sink, eng.d_attn_o, DSV41_RING_SIZE as u32, nh as u32, d_cos, d_sin, pm as u32, eng.stream,
                )?;
            }
            let wo_a = eng.layers[l].wo_a;
            let wo_b = eng.layers[l].wo_b;
            eng.nv.launch_dsv41_mxfp4_quant_act_b32(eng.d_attn_o, d_aq_p, d_as_p, pm as u32, (nh * hd) as u32, eng.stream)?;
            eng.nv.launch_dsv41_fp8_b32_grouped_wo_a(d_aq_p, d_as_p, wo_a.d_w, wo_a.d_s, eng.d_wo_u, pm as u32, eng.stream)?;
            eng.nv.launch_dsv41_mxfp4_quant_act_b32(eng.d_wo_u, d_aq_p, d_as_p, pm as u32, wo_b.k, eng.stream)?;
            eng.nv.launch_dsv41_fp8_b32_gemm(d_aq_p, d_as_p, wo_b.d_w, wo_b.d_s, eng.d_sub_out, pm as u32, wo_b.n, wo_b.k, eng.stream)?;
            eng.nv.launch_dsv41_mhc_post(d_h_a_p, eng.d_sub_out, d_post_p, d_comb_p, d_h_b_p, dim as u32, pm as u32, eng.stream)?;

            // FFN mHC -> `d_x` (reads `d_h_b_p` and `d_pre_b_p`, writes `d_pre_a_p`, `d_post_p`, `d_comb_p`)
            let d_hc_ffn_fn = eng.layers[l].d_hc_ffn_fn;
            let d_hc_ffn_sb = eng.layers[l].d_hc_ffn_sb;
            let d_ffn_norm = eng.layers[l].d_ffn_norm;
            eng.nv.launch_dsv41_f32_gemm(d_h_b_p, d_hc_ffn_fn, eng.d_raw_mix, pm as u32, 24, (4 * dim) as u32, eng.stream)?;
            eng.nv.launch_dsv41_mhc_sinkhorn_collapse_rmsnorm_mxfp4(
                d_h_b_p, eng.d_raw_mix, d_hc_ffn_sb, d_pre_b_p, d_ffn_norm, d_pre_a_p, d_post_p, d_comb_p, eng.d_x,
                pm as u32, dim as u32, eps, hc_eps, hc_iters, eng.stream,
            )?;

            // Router + Quant into per-pipe `(d_aq_p, d_as_p, d_ti_p, d_tw_p)`
            let gate_w = eng.layers[l].gate_w;
            let d_gate_bias = eng.layers[l].d_gate_bias;
            eng.nv.launch_dsv41_bf16_gemm_sk(
                eng.d_x, gate_w.d_w, eng.d_router_logits,
                eng.d_bf16_sk_part, eng.bf16_sk_part_bytes,
                pm as u32, n_exp as u32, dim as u32, eng.stream,
            )?;
            eng.nv.launch_dsv41_router_sqrtsoftplus_topk(eng.d_router_logits, d_gate_bias, d_ti_p, d_tw_p, pm as u32, n_exp as u32, topk as u32, rscale, eng.stream)?;
            eng.nv.launch_dsv41_mxfp4_quant_act_b32(eng.d_x, d_aq_p, d_as_p, pm as u32, dim as u32, eng.stream)?;

            // Non-blocking TX DtoH on `c_stream` (overlapped behind Shared w1+w3 AND the other pipe!)
            fab.tbo_p1_tx_async(
                pipe, eng.dpep_rank, pm, topk, allow_bf16, &eng.nv, eng.stream, c_stream, ev_act, d_aq_p, d_as_p, d_ti_p, d_tw_p,
            )?;
            let sw1 = eng.layers[l].shared_w1;
            let sw3 = eng.layers[l].shared_w3;
            eng.nv.launch_dsv41_fp8_b32_dual_gemm(
                d_aq_p, d_as_p, sw1.d_w, sw1.d_s, d_sg_p, sw1.n, sw3.d_w, sw3.d_s, eng.d_shared_u, sw3.n, pm as u32, sw1.k, eng.stream,
            )?;
            eng.nv.launch_dsv41_swiglu_clamped(d_sg_p, eng.d_shared_u, d_sg_p, (pm * inter) as u32, swiglu_lim, eng.stream)?;
            Ok(())
        };

        // --- WARMUP (Layer 0 PRE for Pipe A, then PRE for Pipe B, then finish A's TX + HtoD) ---
        let tbo_res: Result<(), BackendError> = (|| {
            run_pre_and_tx(
                self, 0, 0, items_a, 0,
                self.d_h_a, self.d_h_b, self.d_pre_a, self.d_pre_b, self.d_post, self.d_comb,
                self.d_act_q, self.d_act_s, self.d_topk_idx, self.d_topk_w, self.d_shared_g,
                self.comm_stream, self.ev_act_ready,
                &mut active_kv_src_i_a, &mut active_n_comp_a, &mut active_is_sparse_a, &mut eng_decoded_layer,
            )?;
            run_pre_and_tx(
                self, 1, 0, items_b, m_a,
                pb_h_a, pb_h_b, pb_pre_a, pb_pre_b, pb_post, pb_comb,
                pb_aq, pb_as, pb_ti, pb_tw, pb_sg,
                comm_b, ev_b_act,
                &mut active_kv_src_i_b, &mut active_n_comp_b, &mut active_is_sparse_b, &mut eng_decoded_layer,
            )?;
            fab.tbo_p1_finish_and_htod_async(
                0, self.dpep_rank, 0, m_a, topk, &self.nv, &self.rank0_experts, &mut st_a,
                self.stream, self.comm_stream, self.ev_rx_ready,
                self.d_act_q, self.d_act_s, self.d_all_act_q, self.d_all_act_s,
            )?;

            // --- STEADY-STATE 180°-PHASED DUALPIPE LOOP (`l = 0..40`) ---
            for l in 0..n_layers {
                let sw2 = self.layers[l].shared_w2;
                let nv_ref = &self.nv;
                let stream_c = self.stream;

                // 1) Launch MOE(A, l) + Gather(A) + RET_DtoH(A) + sw2(A) (NON-BLOCKING!)
                let d_aq_a = self.d_act_q;
                let d_as_a = self.d_act_s;
                let d_sg_a = self.d_shared_g;
                let d_so_a = self.d_shared_out;
                fab.tbo_p2_moe_and_ret_dtoh_async(
                    0, self.dpep_rank, l, inter, topk, swiglu_lim, nv_ref, &mut self.rank0_experts,
                    &mut self.pin_stage, &mut st_a, stream_c, self.comm_stream, self.ev_act_ready,
                    self.d_all_act_q, self.d_all_act_s, self.d_slots_out,
                    self.d_tasks, self.d_tiles, self.d_pair_tok, self.d_pair_slot, self.d_pair_w,
                    self.d_mid_q, self.d_mid_s, self.d_all_slots_out, self.d_peer_compact, self.d_peer_idx,
                    || {
                        nv_ref.launch_dsv41_mxfp4_quant_act_b32(d_sg_a, d_aq_a, d_as_a, m_a as u32, sw2.k, stream_c)?;
                        nv_ref.launch_dsv41_fp8_b32_gemm(d_aq_a, d_as_a, sw2.d_w, sw2.d_s, d_so_a, m_a as u32, sw2.n, sw2.k, stream_c)
                    },
                )?;

                // 2) WHILE GPU runs MOE(A, l): finish TX(B, l) + bar_dispatch_b + HtoD(B, l)!
                fab.tbo_p1_finish_and_htod_async(
                    1, self.dpep_rank, l, m_b, topk, &self.nv, &self.rank0_experts, &mut st_b,
                    self.stream, comm_b, ev_b_rx, pb_aq, pb_as, pb_all_aq, pb_all_as,
                )?;

                // 3) Launch MOE(B, l) + Gather(B) + RET_DtoH(B) + sw2(B) (NON-BLOCKING!)
                let nv_ref2 = &self.nv;
                fab.tbo_p2_moe_and_ret_dtoh_async(
                    1, self.dpep_rank, l, inter, topk, swiglu_lim, nv_ref2, &mut self.rank0_experts,
                    &mut self.pin_stage, &mut st_b, stream_c, comm_b, ev_b_act,
                    pb_all_aq, pb_all_as, pb_slots,
                    pb_tasks, pb_tiles, pb_pt, pb_ps, pb_pw,
                    self.d_mid_q, self.d_mid_s, self.d_all_slots_out, pb_compact, pb_idx,
                    || {
                        nv_ref2.launch_dsv41_mxfp4_quant_act_b32(pb_sg, pb_aq, pb_as, m_b as u32, sw2.k, stream_c)?;
                        nv_ref2.launch_dsv41_fp8_b32_gemm(pb_aq, pb_as, sw2.d_w, sw2.d_s, pb_so, m_b as u32, sw2.n, sw2.k, stream_c)
                    },
                )?;

                // 4) WHILE GPU runs MOE(B, l): finish RET_DtoH(A, l) + bar_combine(A) + RET_HtoD(A) + Scatter(A) + Post(A) + PRE(A, l+1)!
                fab.tbo_p2_finish_and_p3_scatter_async(
                    0, self.dpep_rank, &self.nv, &mut self.pin_stage, &st_a,
                    self.stream, self.comm_stream, self.ev_rx_ready,
                    self.d_peer_compact, self.d_peer_idx, self.d_slots_out,
                )?;
                self.nv.launch_dsv41_moe_reduce_slots_add_shared(
                    self.d_slots_out, self.d_shared_out, self.d_sub_out, m_a as u32, dim as u32, topk as u32, self.stream,
                )?;
                self.nv.launch_dsv41_mhc_post(
                    self.d_h_b, self.d_sub_out, self.d_post, self.d_comb, self.d_h_a, dim as u32, m_a as u32, self.stream,
                )?;
                if l + 1 < n_layers {
                    run_pre_and_tx(
                        self, 0, l + 1, items_a, 0,
                        self.d_h_a, self.d_h_b, self.d_pre_a, self.d_pre_b, self.d_post, self.d_comb,
                        self.d_act_q, self.d_act_s, self.d_topk_idx, self.d_topk_w, self.d_shared_g,
                        self.comm_stream, self.ev_act_ready,
                        &mut active_kv_src_i_a, &mut active_n_comp_a, &mut active_is_sparse_a, &mut eng_decoded_layer,
                    )?;
                }

                // 5) WHILE GPU runs Post(A, l) + PRE(A, l+1): finish RET_DtoH(B, l) + bar_combine(B) + RET_HtoD(B) + Scatter(B) + Post(B) + PRE(B, l+1)!
                fab.tbo_p2_finish_and_p3_scatter_async(
                    1, self.dpep_rank, &self.nv, &mut self.pin_stage, &st_b,
                    self.stream, comm_b, ev_b_rx, pb_compact, pb_idx, pb_slots,
                )?;
                self.nv.launch_dsv41_moe_reduce_slots_add_shared(
                    pb_slots, pb_so, self.d_sub_out, m_b as u32, dim as u32, topk as u32, self.stream,
                )?;
                self.nv.launch_dsv41_mhc_post(
                    pb_h_b, self.d_sub_out, pb_post, pb_comb, pb_h_a, dim as u32, m_b as u32, self.stream,
                )?;
                if l + 1 < n_layers {
                    run_pre_and_tx(
                        self, 1, l + 1, items_b, m_a,
                        pb_h_a, pb_h_b, pb_pre_a, pb_pre_b, pb_post, pb_comb,
                        pb_aq, pb_as, pb_ti, pb_tw, pb_sg,
                        comm_b, ev_b_act,
                        &mut active_kv_src_i_b, &mut active_n_comp_b, &mut active_is_sparse_b, &mut eng_decoded_layer,
                    )?;
                    // 6) WHILE GPU runs PRE(B, l+1): finish TX(A, l+1) + bar_dispatch(A) + HtoD(A, l+1)!
                    fab.tbo_p1_finish_and_htod_async(
                        0, self.dpep_rank, l + 1, m_a, topk, &self.nv, &self.rank0_experts, &mut st_a,
                        self.stream, self.comm_stream, self.ev_rx_ready,
                        self.d_act_q, self.d_act_s, self.d_all_act_q, self.d_all_act_s,
                    )?;
                }
            }
            Ok(())
        })();

        // Restore `st_a` and `st_b` cleanly regardless of result
        if let Some(ref mut tb) = self.tbo_bufs {
            tb.state_a = st_a;
            tb.state_b = st_b;
        }
        tbo_res?;
        // Ensure both pipe comm streams have drained layer-39 return HtoDs before any next step!
        self.nv.drv.sync_stream(self.comm_stream)?;
        self.nv.drv.sync_stream(comm_b)?;
        let t_tbo_layers = t_tbo_all.map(|t| t.elapsed().as_secs_f64() * 1000.0);

        // 3. Final mHC collapse + RMSNorm for BOTH A -> `d_x[0..m_a]` and B -> `d_x[m_a..m]`, then ONE BF16-TC Head pass!
        if let Some(rows) = compute_logits_rows {
            if !rows.is_empty() {
                self.nv.launch_dsv41_mhc_collapse_rmsnorm(
                    self.d_h_a, self.d_pre_a, self.d_final_norm, self.d_x, dim as u32, eps, m_a as u32, self.stream,
                )?;
                self.nv.launch_dsv41_mhc_collapse_rmsnorm(
                    pb_h_a, pb_pre_a, self.d_final_norm, self.d_x + (m_a * dim * 4) as u64, dim as u32, eps, m_b as u32, self.stream,
                )?;
                let (d_head_in, n_out) =
                    if rows.len() == m && rows.iter().enumerate().all(|(i, &r)| r == i as u32) {
                        (self.d_x, m as u32)
                    } else {
                        self.pin_stage.tok_ids_mut(1)[..rows.len()].copy_from_slice(rows);
                        unsafe {
                            self.nv.drv.upload_async_raw(
                                self.d_tok_ids, self.pin_stage.tok_ids_ptr(1), rows.len() * 4, self.stream,
                            )?;
                        }
                        self.nv.launch_dsv41_gather_rows(
                            self.d_x, self.d_sub_out, self.d_tok_ids, dim as u32, rows.len() as u32, self.stream,
                        )?;
                        (self.d_sub_out, rows.len() as u32)
                    };
                self.nv.launch_dsv41_bf16_head_gemm(
                    d_head_in, self.head.d_w, self.d_logits, n_out, self.head.n, self.head.k, self.stream,
                )?;
            }
        }
        if let Some(t) = t_tbo_all {
            let _ = self.nv.drv.sync_stream(self.stream);
            let tot = t.elapsed().as_secs_f64() * 1000.0;
            let tl = t_tbo_layers.unwrap_or(tot);
            println!(
                "[PROF-TBO m_local={m:3} (A={m_a},B={m_b})] total={tot:6.2}ms | layers={tl:6.2}ms | head={:5.2}ms",
                (tot - tl).max(0.0)
            );
        }

        for &(sid, pos, _) in items {
            if pos + 1 > self.slots[sid].pos {
                self.slots[sid].pos = pos + 1;
            }
        }
        self.lfu_seen_toks += m as u64;
        if self.lfu_warmup_toks > 0 && !self.lfu_rebalanced && self.lfu_seen_toks >= self.lfu_warmup_toks {
            self.lfu_rebalanced = true;
            self.nv.drv.sync_stream(self.stream)?;
            let t_rb = Instant::now();
            let sw = self.rebalance_hot_experts()?;
            println!(
                "[dsv41-mxfp4] LFU hot-expert rebalance after {} tokens: {} VRAM<->DDR5 swaps in {:.2}s (0-ULP preserved)",
                self.lfu_seen_toks,
                sw,
                t_rb.elapsed().as_secs_f64()
            );
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn run_csa2_compressor_batch(
        &mut self,
        l: usize,
        kv_si: usize,
        ratio: usize,
        items: &[(usize, usize, u32)],
        row_off: usize,
        d_cos: CuDevicePtr,
        d_sin: CuDevicePtr,
        save_verify_pend: bool,
    ) -> Result<(), BackendError> {
        let m = items.len();
        let dim = self.cfg.hidden_size;
        let hd = self.cfg.head_dim;
        let rd = self.cfg.qk_rope_head_dim;
        let idim = self.cfg.index_head_dim;
        let eps = self.cfg.rms_norm_eps;

        let comp_wkv = self.layers[l].comp_wkv.unwrap();
        let d_comp_norm = self.layers[l].d_comp_norm.unwrap();
        let idx_wk = self.layers[l].idx_wk.unwrap();
        let d_idx_k_norm = self.layers[l].d_idx_k_norm.unwrap();

        self.nv.launch_dsv41_bf16_gemm_sk(
            self.d_x, comp_wkv.d_w, self.d_comp_wkv_tmp,
            self.d_bf16_sk_part, self.bf16_sk_part_bytes,
            m as u32, hd as u32, dim as u32, self.stream,
        )?;

        let mut emitted: Vec<(usize, usize)> = Vec::new();
        if ratio == 1 {
            self.nv.launch_dsv41_rmsnorm_bf16w(
                self.d_comp_wkv_tmp, d_comp_norm, self.d_comp_lat, m as u32, hd as u32, eps, self.stream,
            )?;
            for &(sid, pos, _) in items {
                emitted.push((sid, pos));
            }
        } else {
            let comp_wgate = self.layers[l].comp_wgate.unwrap();
            self.nv.launch_dsv41_bf16_gemm_sk(
                self.d_x, comp_wgate.d_w, self.d_comp_wg_tmp,
                self.d_bf16_sk_part, self.bf16_sk_part_bytes,
                m as u32, hd as u32, dim as u32, self.stream,
            )?;
            let row_bytes = hd * 4;
            if save_verify_pend && kv_si < 3 {
                let slice_bytes = m * row_bytes;
                let off_bytes = ((kv_si * self.max_m + row_off) * row_bytes) as u64;
                self.nv.drv.copy_dtod_async(
                    self.d_ver_comp_kv + off_bytes,
                    self.d_comp_wkv_tmp,
                    slice_bytes,
                    self.stream,
                )?;
                self.nv.drv.copy_dtod_async(
                    self.d_ver_comp_g + off_bytes,
                    self.d_comp_wg_tmp,
                    slice_bytes,
                    self.stream,
                )?;
            }
            // Wave-4/5 Race-Free 2-Launch Batched Copy (disjoint `row_off` slices for TBO DualPipe!)
            let mut n_merge = 0usize;
            let merge_base = row_off * 4;
            let mut pend_latest: Vec<(usize, CuDevicePtr, CuDevicePtr)> = Vec::new();
            {
                let merge_pairs = self.pin_stage.copy_pairs_6x_mut(kv_si);
                for (mi, &(sid, pos, _)) in items.iter().enumerate() {
                    let src_kv = self.d_comp_wkv_tmp + (mi * row_bytes) as u64;
                    let src_g = self.d_comp_wg_tmp + (mi * row_bytes) as u64;
                    if pos % 2 == 0 {
                        if let Some(ent) = pend_latest.iter_mut().find(|x| x.0 == sid) {
                            ent.1 = src_kv;
                            ent.2 = src_g;
                        } else {
                            pend_latest.push((sid, src_kv, src_g));
                        }
                    } else {
                        let gi = emitted.len();
                        let dst0_kv = self.d_comp_raw_kv + ((2 * gi) * row_bytes) as u64;
                        let dst1_kv = self.d_comp_raw_kv + ((2 * gi + 1) * row_bytes) as u64;
                        let dst0_g = self.d_comp_raw_g + ((2 * gi) * row_bytes) as u64;
                        let dst1_g = self.d_comp_raw_g + ((2 * gi + 1) * row_bytes) as u64;
                        let (prev_kv, prev_g) = if let Some(idx) = pend_latest.iter().position(|x| x.0 == sid) {
                            let (_, pk, pg) = pend_latest.swap_remove(idx);
                            (pk, pg)
                        } else {
                            (self.slots[sid].d_comp_pend_kv[kv_si], self.slots[sid].d_comp_pend_g[kv_si])
                        };
                        merge_pairs[merge_base + n_merge] = [prev_kv, dst0_kv];
                        merge_pairs[merge_base + n_merge + 1] = [src_kv, dst1_kv];
                        merge_pairs[merge_base + n_merge + 2] = [prev_g, dst0_g];
                        merge_pairs[merge_base + n_merge + 3] = [src_g, dst1_g];
                        n_merge += 4;
                        emitted.push((sid, pos / 2));
                    }
                }
            }
            if n_merge > 0 {
                unsafe {
                    let p_m = (self.pin_stage.copy_pairs_6x_ptr(kv_si) as *const u8).add(merge_base * 16) as *const std::ffi::c_void;
                    self.nv.drv.upload_async_raw(self.d_copy_pairs, p_m, n_merge * 16, self.stream)?;
                }
                self.nv.launch_dsv41_batch_copy_ptrs_u32(self.d_copy_pairs, n_merge as u32, hd as u32, self.stream)?;
            }
            if !pend_latest.is_empty() {
                let n_pend = pend_latest.len() * 2;
                let pend_base = row_off * 2;
                {
                    let pend_pairs = self.pin_stage.copy_pairs_6x_mut(4 + kv_si);
                    for (pi, &(sid, src_kv, src_g)) in pend_latest.iter().enumerate() {
                        pend_pairs[pend_base + pi * 2] = [src_kv, self.slots[sid].d_comp_pend_kv[kv_si]];
                        pend_pairs[pend_base + pi * 2 + 1] = [src_g, self.slots[sid].d_comp_pend_g[kv_si]];
                    }
                }
                unsafe {
                    let p_p = (self.pin_stage.copy_pairs_6x_ptr(4 + kv_si) as *const u8).add(pend_base * 16) as *const std::ffi::c_void;
                    self.nv.drv.upload_async_raw(self.d_copy_pairs, p_p, n_pend * 16, self.stream)?;
                }
                self.nv.launch_dsv41_batch_copy_ptrs_u32(self.d_copy_pairs, n_pend as u32, hd as u32, self.stream)?;
            }
            if emitted.is_empty() {
                return Ok(());
            }
            let ng = emitted.len() as u32;
            self.nv.launch_dsv41_csa2_ratio2_merge(
                self.d_comp_raw_kv, self.d_comp_raw_g, self.d_comp_lat, hd as u32, ng, self.stream,
            )?;
            self.nv.launch_dsv41_rmsnorm_bf16w(
                self.d_comp_lat, d_comp_norm, self.d_comp_lat, ng, hd as u32, eps, self.stream,
            )?;
        }

        let ng = emitted.len();
        if ng == 0 {
            return Ok(());
        }

        {
            let g_descs = self.pin_stage.g_descs_mut(kv_si);
            for (gi, &(_, grp)) in emitted.iter().enumerate() {
                g_descs[row_off + gi] = Dsv41BatchSlotDesc {
                    pos: (grp * ratio) as u32,
                    ..Default::default()
                };
            }
        }
        let gsz = std::mem::size_of::<Dsv41BatchSlotDesc>();
        unsafe {
            let pg = (self.pin_stage.g_descs_ptr(kv_si) as *const u8).add(row_off * gsz) as *const std::ffi::c_void;
            self.nv.drv.upload_async_raw(self.d_slot_desc, pg, ng * gsz, self.stream)?;
        }

        // 1. Indexer keys BEFORE rotating `d_comp_lat`!
        self.nv.launch_dsv41_bf16_gemm_sk(
            self.d_comp_lat, idx_wk.d_w, self.d_idx_k_tmp,
            self.d_bf16_sk_part, self.bf16_sk_part_bytes,
            ng as u32, idim as u32, hd as u32, self.stream,
        )?;
        self.nv.launch_dsv41_rmsnorm_bf16w(
            self.d_idx_k_tmp, d_idx_k_norm, self.d_idx_k_tmp, ng as u32, idim as u32, eps, self.stream,
        )?;
        self.nv.launch_dsv41_rope_tail_multislot_mxfp4(
            self.d_idx_k_tmp, d_cos, d_sin, self.d_slot_desc, 1, idim as u32, rd as u32, false, ng as u32, self.stream,
        )?;
        self.nv.launch_dsv41_mxfp4_fp4_inplace_b32(
            self.d_idx_k_tmp, ng as u32, idim as u32, self.stream,
        )?;
        {
            let pairs = self.pin_stage.copy_pairs_1x_mut(kv_si);
            for (gi, &(sid, grp)) in emitted.iter().enumerate() {
                pairs[row_off + gi] = [
                    self.d_idx_k_tmp + (gi * idim * 4) as u64,
                    self.slots[sid].d_comp_idx_k[kv_si] + (grp * idim * 4) as u64,
                ];
            }
        }
        unsafe {
            let p1 = (self.pin_stage.copy_pairs_1x_ptr(kv_si) as *const u8).add(row_off * 16) as *const std::ffi::c_void;
            self.nv.drv.upload_async_raw(self.d_copy_pairs, p1, ng * 16, self.stream)?;
        }
        self.nv.launch_dsv41_batch_copy_ptrs_u32(
            self.d_copy_pairs, ng as u32, idim as u32, self.stream,
        )?;

        // 2. RoPE `d_comp_lat` -> pack exact `1x16 FP4 E2M1 + F8_E4M3` (`288 B/latent`) -> store in 2 batched launches!
        self.nv.launch_dsv41_rope_tail_multislot_mxfp4(
            self.d_comp_lat, d_cos, d_sin, self.d_slot_desc, 1, hd as u32, rd as u32, false, ng as u32, self.stream,
        )?;
        self.nv.launch_dsv41_mxfp4_fp4_pack_b16(
            self.d_comp_lat, self.d_comp_pk_tmp, self.d_comp_sc_tmp, ng as u32, hd as u32, self.stream,
        )?;
        {
            let pk_pairs = self.pin_stage.copy_pairs_1x_mut(4 + kv_si);
            for (gi, &(sid, grp)) in emitted.iter().enumerate() {
                pk_pairs[row_off + gi] = [
                    self.d_comp_pk_tmp + (gi * DSV41_FP4_PK_ROW_BYTES) as u64,
                    self.slots[sid].d_comp_pk[kv_si] + (grp * DSV41_FP4_PK_ROW_BYTES) as u64,
                ];
            }
        }
        unsafe {
            let p2 = (self.pin_stage.copy_pairs_1x_ptr(4 + kv_si) as *const u8).add(row_off * 16) as *const std::ffi::c_void;
            self.nv.drv.upload_async_raw(self.d_copy_pairs, p2, ng * 16, self.stream)?;
        }
        self.nv.launch_dsv41_batch_copy_ptrs_u32(
            self.d_copy_pairs, ng as u32, (DSV41_FP4_PK_ROW_BYTES / 4) as u32, self.stream,
        )?;
        {
            let sc_pairs = self.pin_stage.copy_pairs_1x_mut(8 + kv_si);
            for (gi, &(sid, grp)) in emitted.iter().enumerate() {
                sc_pairs[row_off + gi] = [
                    self.d_comp_sc_tmp + (gi * DSV41_FP4_SC_ROW_BYTES) as u64,
                    self.slots[sid].d_comp_sc[kv_si] + (grp * DSV41_FP4_SC_ROW_BYTES) as u64,
                ];
            }
        }
        unsafe {
            let p3 = (self.pin_stage.copy_pairs_1x_ptr(8 + kv_si) as *const u8).add(row_off * 16) as *const std::ffi::c_void;
            self.nv.drv.upload_async_raw(self.d_copy_pairs, p3, ng * 16, self.stream)?;
        }
        self.nv.launch_dsv41_batch_copy_ptrs_u32(
            self.d_copy_pairs, ng as u32, (DSV41_FP4_SC_ROW_BYTES / 4) as u32, self.stream,
        )?;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn run_csa2_indexer_batch(
        &mut self,
        l: usize,
        kv_si: usize,
        ratio: usize,
        items: &[(usize, usize, u32)],
        row_off: usize,
        d_aq_scratch: CuDevicePtr,
        d_as_scratch: CuDevicePtr,
        d_cos: CuDevicePtr,
        d_sin: CuDevicePtr,
        active_n_comp: &mut [u32],
        active_is_sparse: &mut [bool],
    ) -> Result<(), BackendError> {
        let m = items.len();
        let topk = self.cfg.index_topk;
        let mut any_sparse = false;
        for (mi, &(_, pos, _)) in items.iter().enumerate() {
            let vis = (pos + 1) / ratio;
            if vis <= topk {
                active_n_comp[mi] = vis as u32;
                active_is_sparse[mi] = false;
            } else {
                active_n_comp[mi] = topk as u32;
                active_is_sparse[mi] = true;
                any_sparse = true;
            }
        }
        if !any_sparse {
            return Ok(());
        }

        let ih = self.cfg.index_n_heads;
        let idim = self.cfg.index_head_dim;
        let rd = self.cfg.qk_rope_head_dim;
        let dim = self.cfg.hidden_size;
        let iqb = self.layers[l].idx_wq_b.unwrap();
        let iwp = self.layers[l].idx_weights_proj.unwrap();

        self.nv.launch_dsv41_mxfp4_quant_act_b32(
            self.d_qa, d_aq_scratch, d_as_scratch, m as u32, iqb.k, self.stream,
        )?;
        self.nv.launch_dsv41_fp8_b32_gemm(
            d_aq_scratch, d_as_scratch, iqb.d_w, iqb.d_s, self.d_idx_q, m as u32, iqb.n, iqb.k, self.stream,
        )?;
        {
            let pos_descs = self.pin_stage.idx_descs_mut(kv_si);
            for (mi, &(_, pos, _)) in items.iter().enumerate() {
                pos_descs[row_off + mi] = Dsv41BatchSlotDesc {
                    pos: pos as u32,
                    ..Default::default()
                };
            }
        }
        let isz = std::mem::size_of::<Dsv41BatchSlotDesc>();
        unsafe {
            let pidx = (self.pin_stage.idx_descs_ptr(kv_si) as *const u8).add(row_off * isz) as *const std::ffi::c_void;
            self.nv.drv.upload_async_raw(self.d_slot_desc, pidx, m * isz, self.stream)?;
        }
        self.nv.launch_dsv41_rope_tail_multislot_mxfp4(
            self.d_idx_q, d_cos, d_sin, self.d_slot_desc, ih as u32, idim as u32, rd as u32, false, m as u32, self.stream,
        )?;
        self.nv.launch_dsv41_mxfp4_fp4_inplace_b32(
            self.d_idx_q, (m * ih) as u32, idim as u32, self.stream,
        )?;
        self.nv.launch_dsv41_bf16_gemm_sk(
            self.d_x, iwp.d_w, self.d_idx_w,
            self.d_bf16_sk_part, self.bf16_sk_part_bytes,
            m as u32, ih as u32, dim as u32, self.stream,
        )?;

        // Wave-7 Coalesced CSA2 Sparse Indexer Batching (Lean 4 Theorem 42):
        // Coalesce contiguous sparse runs `(sid, base_pos + k)` into ONE `launch_dsv41_csa2_indexer_gpu`
        // call (`batch_m = run_len`), cutting `3,072 -> ~24` kernel launches/chunk at exact `0-ULP`!
        let w_scale = ((idim * ih) as f32).sqrt().recip();
        let max_scores_elems = self.max_m * self.max_comp_r1.min(65536);
        let mut mi = 0usize;
        while mi < m {
            if !active_is_sparse[mi] {
                mi += 1;
                continue;
            }
            let (sid, base_pos, _) = items[mi];
            let mut run_len = 1usize;
            while mi + run_len < m {
                let (nsid, npos, _) = items[mi + run_len];
                if !active_is_sparse[mi + run_len] || nsid != sid || npos != base_pos + run_len {
                    break;
                }
                let next_vis = (npos + 1) / ratio;
                if (run_len + 1) * next_vis > max_scores_elems {
                    break;
                }
                run_len += 1;
            }
            let vis_end = (base_pos + run_len) / ratio;
            let iq_m = self.d_idx_q + (mi * ih * idim * 4) as u64;
            let iw_m = self.d_idx_w + (mi * ih * 4) as u64;
            let out_m = self.d_batch_c_idx + ((row_off + mi) * topk * 4) as u64;
            self.nv.launch_dsv41_csa2_indexer_gpu(
                iq_m,
                iw_m,
                self.slots[sid].d_comp_idx_k[kv_si],
                self.d_idx_scores,
                out_m,
                base_pos as u32,
                ratio as u32,
                vis_end as u32,
                ih as u32,
                w_scale,
                topk as u32,
                topk as u32,
                run_len as u32,
                self.stream,
            )?;
            mi += run_len;
        }
        Ok(())
    }

    fn sample_logits_rows(
        &mut self,
        specs: &[SampleSpec],
        step_idxs: &[u64],
    ) -> Result<Vec<SampledToken>, BackendError> {
        let b = specs.len();
        if self.tp_step_active {
            if let Some(fab) = self.dpep_fabric.clone() {
                if fab.tp_size > 1 && self.dpep_rank < fab.tp_size {
                    let v_local = self.cfg.vocab_size / fab.tp_size;
                    let v_off = (self.dpep_rank * v_local) as u32;
                    self.nv.launch_q4_argmax_part64(
                        self.d_logits,
                        self.d_am_vals,
                        self.d_am_idxs,
                        b as u32,
                        v_local as u32,
                        self.stream,
                    )?;
                    self.nv.drv.sync_stream(self.stream)?;
                    let mut pvals = vec![0.0f32; b * 64];
                    let mut pidxs = vec![0u32; b * 64];
                    self.nv.drv.download(self.d_am_vals, &mut pvals)?;
                    self.nv.drv.download(self.d_am_idxs, &mut pidxs)?;
                    let mut lvals = vec![f32::NEG_INFINITY; b];
                    let mut lidxs = vec![u32::MAX; b];
                    for bi in 0..b {
                        for p in 0..64 {
                            let v = pvals[bi * 64 + p];
                            let idx = v_off + pidxs[bi * 64 + p];
                            if v > lvals[bi] || (v == lvals[bi] && idx < lidxs[bi]) {
                                lvals[bi] = v;
                                lidxs[bi] = idx;
                            }
                        }
                    }
                    let global = fab.tp_reduce_greedy_argmax(self.dpep_rank, &lvals, &lidxs)?;
                    return Ok(global
                        .into_iter()
                        .map(|(_, tid)| SampledToken {
                            token_id: tid,
                            logprob: None,
                            top_logprobs: Vec::new(),
                        })
                        .collect());
                }
            }
        }
        self.nv.launch_q4_argmax_part64(
            self.d_logits,
            self.d_am_vals,
            self.d_am_idxs,
            b as u32,
            self.cfg.vocab_size as u32,
            self.stream,
        )?;
        self.gpu_sampler.sample_batch(
            &self.nv,
            self.stream,
            self.d_logits,
            self.d_am_vals,
            self.d_am_idxs,
            self.cfg.vocab_size,
            specs,
            step_idxs,
        )
    }

    fn update_dspark_kv_rings(
        &mut self,
        items: &[(usize, usize, u32)],
    ) -> Result<(), BackendError> {
        let Some(ref ds) = self.dspark else {
            return Ok(());
        };
        let m = items.len();
        let dim = self.cfg.hidden_size;
        let hd = self.cfg.head_dim;
        let rd = self.cfg.qk_rope_head_dim;
        let eps = self.cfg.rms_norm_eps;
        let main_proj = ds.main_proj;
        let d_main_norm = ds.d_main_norm;
        let layer_wkvs: [(Fp8LinearGpu, CuDevicePtr); 3] = [
            (ds.layers[0].wkv, ds.layers[0].d_kv_norm),
            (ds.layers[1].wkv, ds.layers[1].d_kv_norm),
            (ds.layers[2].wkv, ds.layers[2].d_kv_norm),
        ];

        self.launch_fp8_linear(&main_proj, self.d_taps, self.d_x, m as u32)?;
        self.nv.launch_dsv41_rmsnorm_bf16w(
            self.d_x, d_main_norm, self.d_x, m as u32, dim as u32, eps, self.stream,
        )?;

        for s in 0..3 {
            let (wkv, d_kv_norm) = layer_wkvs[s];
            self.launch_fp8_linear(&wkv, self.d_x, self.d_kv, m as u32)?;
            self.nv.launch_dsv41_rmsnorm_bf16w(
                self.d_kv, d_kv_norm, self.d_kv, m as u32, hd as u32, eps, self.stream,
            )?;
            {
                let ds_ref = self.dspark.as_ref().unwrap();
                let descs = self.pin_stage.dspark_descs_mut(s);
                for (mi, &(sid, pos, _)) in items.iter().enumerate() {
                    descs[mi] = Dsv41BatchSlotDesc {
                        d_ring_kv: ds_ref.slot_rings[sid][s],
                        pos: pos as u32,
                        ..Default::default()
                    };
                }
            }
            unsafe {
                self.nv.drv.upload_async_raw(
                    self.d_slot_desc,
                    self.pin_stage.dspark_descs_ptr(s),
                    m * std::mem::size_of::<Dsv41BatchSlotDesc>(),
                    self.stream,
                )?;
            }
            self.nv.launch_dsv41_rope_tail_multislot_mxfp4(
                self.d_kv, self.d_rope_plain_cos, self.d_rope_plain_sin,
                self.d_slot_desc, 1, hd as u32, rd as u32, false, m as u32, self.stream,
            )?;
            self.nv.launch_dsv41_mxfp4_act_quant_inplace_b32(
                self.d_kv, m as u32, hd as u32, self.stream,
            )?;
            self.nv.launch_dsv41_kv_ring_scatter_multislot(
                self.d_kv, self.d_slot_desc, hd as u32, DSV41_RING_SIZE as u32, m as u32, self.stream,
            )?;
        }
        let mut n_tap_cp = 0usize;
        if let Some(ref mut ds) = self.dspark {
            let tap_bytes = 3 * dim * 4;
            let pairs = self.pin_stage.copy_pairs_1x_mut(12);
            // Deduplicate per `sid` so last occurrence wins with 100% disjoint parallel GPU writes!
            let mut last_idx_for_sid: Vec<(usize, usize)> = Vec::new();
            for (mi, &(sid, _, _)) in items.iter().enumerate() {
                ds.slot_synced[sid] = true;
                if let Some(ent) = last_idx_for_sid.iter_mut().find(|x| x.0 == sid) {
                    ent.1 = mi;
                } else {
                    last_idx_for_sid.push((sid, mi));
                }
            }
            for &(sid, mi) in &last_idx_for_sid {
                pairs[n_tap_cp] = [self.d_taps + (mi * tap_bytes) as u64, ds.slot_taps[sid]];
                n_tap_cp += 1;
            }
        }
        if n_tap_cp > 0 {
            unsafe {
                self.nv.drv.upload_async_raw(
                    self.d_copy_pairs,
                    self.pin_stage.copy_pairs_1x_ptr(12),
                    n_tap_cp * 16,
                    self.stream,
                )?;
            }
            self.nv.launch_dsv41_batch_copy_ptrs_u32(
                self.d_copy_pairs,
                n_tap_cp as u32,
                (3 * dim) as u32,
                self.stream,
            )?;
        }
        Ok(())
    }

    pub fn batch_prefill_chunk_sampled(
        &mut self,
        sid: usize,
        tokens: &[u32],
        compute_logits: bool,
        spec: SampleSpec,
        step_idx: u64,
    ) -> Result<Option<SampledToken>, BackendError> {
        if tokens.is_empty() {
            return Ok(None);
        }
        if sid >= self.slots.len() {
            return Err(BackendError::Shape(format!("slot {sid} >= {}", self.slots.len())));
        }
        let mut out_tok = None;
        let want_taps = self.dspark.is_some();
        let mut off = 0usize;
        let ring_safe = self.max_ring_safe_take();
        while off < tokens.len() {
            let take = (tokens.len() - off).min(self.prefill_chunk).min(ring_safe);
            let is_last = off + take == tokens.len();
            let base_pos = self.slots[sid].pos;
            let items: Vec<(usize, usize, u32)> = (0..take)
                .map(|i| (sid, base_pos + i, tokens[off + i]))
                .collect();
            let last_row = [(take - 1) as u32];
            let lrows = if compute_logits && is_last {
                Some(&last_row[..])
            } else {
                None
            };
            self.forward_tokens_core(&items, lrows, want_taps)?;
            if want_taps {
                self.update_dspark_kv_rings(&items)?;
            }
            if compute_logits && is_last {
                let sampled = self.sample_logits_rows(&[spec], &[step_idx])?;
                out_tok = Some(sampled.into_iter().next().unwrap());
            }
            off += take;
        }
        Ok(out_tok)
    }

    pub fn batch_prefill_packed_sampled(
        &mut self,
        items: &[(usize, &[u32], bool, SampleSpec, u64)],
    ) -> Result<Vec<Option<SampledToken>>, BackendError> {
        let mut results = vec![None; items.len()];
        let mut cursors = vec![0usize; items.len()];
        let want_taps = self.dspark.is_some();

        loop {
            let mut packed: Vec<(usize, usize, u32)> = Vec::new();
            let mut logit_rows: Vec<u32> = Vec::new();
            let mut logit_meta: Vec<(usize, SampleSpec, u64)> = Vec::new();

            for (idx, &(sid, toks, want_l, spec, step_idx)) in items.iter().enumerate() {
                if cursors[idx] >= toks.len() {
                    continue;
                }
                let rem_cap = self.max_m.saturating_sub(packed.len());
                if rem_cap == 0 {
                    break;
                }
                let take = (toks.len() - cursors[idx]).min(rem_cap).min(self.max_ring_safe_take());
                let base_pos = self.slots[sid].pos;
                for i in 0..take {
                    packed.push((sid, base_pos + i, toks[cursors[idx] + i]));
                }
                cursors[idx] += take;
                if want_l && cursors[idx] == toks.len() {
                    logit_rows.push((packed.len() - 1) as u32);
                    logit_meta.push((idx, spec, step_idx));
                }
            }
            if packed.is_empty() {
                break;
            }
            let lopt = if logit_rows.is_empty() { None } else { Some(logit_rows.as_slice()) };
            self.forward_tokens_core(&packed, lopt, want_taps)?;
            if want_taps {
                self.update_dspark_kv_rings(&packed)?;
            }
            if !logit_meta.is_empty() {
                let specs: Vec<SampleSpec> = logit_meta.iter().map(|x| x.1).collect();
                let sidxs: Vec<u64> = logit_meta.iter().map(|x| x.2).collect();
                let sampled = self.sample_logits_rows(&specs, &sidxs)?;
                for ((item_i, _, _), st) in logit_meta.into_iter().zip(sampled.into_iter()) {
                    results[item_i] = Some(st);
                }
            }
        }
        Ok(results)
    }

    pub fn batch_step_sampled(
        &mut self,
        sids: &[usize],
        tokens: &[u32],
        specs: &[SampleSpec],
        step_idxs: &[u64],
    ) -> Result<Vec<SampledToken>, BackendError> {
        let b = sids.len();
        debug_assert_eq!(b, tokens.len());
        let mut out = Vec::with_capacity(b);
        let mut off = 0usize;
        while off < b {
            let take = (b - off).min(self.max_m);
            let items: Vec<(usize, usize, u32)> = (0..take)
                .map(|i| {
                    let sid = sids[off + i];
                    (sid, self.slots[sid].pos, tokens[off + i])
                })
                .collect();
            let rows: Vec<u32> = (0..take as u32).collect();
            self.forward_tokens_core(&items, Some(&rows), false)?;
            if let Some(ref mut ds) = self.dspark {
                for &(sid, _, _) in &items {
                    if sid < ds.slot_synced.len() {
                        ds.slot_synced[sid] = false;
                    }
                }
            }
            let sampled = self.sample_logits_rows(&specs[off..off + take], &step_idxs[off..off + take])?;
            out.extend(sampled);
            off += take;
        }
        Ok(out)
    }

    pub fn batch_step_sampled_mtp(
        &mut self,
        sids: &[usize],
        tokens: &[u32],
        specs: &[SampleSpec],
        step_idxs: &[u64],
        rem_budgets: &[usize],
    ) -> Result<(Vec<Vec<SampledToken>>, u64, u64), BackendError> {
        let b = sids.len();
        let can_spec = if let Some(ref ds) = self.dspark {
            let k = ds.block_size;
            b >= 1
                && b <= ds.max_b
                && b * (k + 1) <= self.max_m
                && !specs.iter().any(|s| s.needs_lse())
                && specs.iter().all(|s| s.temperature <= 0.0)
                && rem_budgets.iter().all(|&r| r >= 2)
                && sids.iter().all(|&sid| sid < ds.slot_synced.len() && ds.slot_synced[sid])
        } else {
            false
        };
        if !can_spec {
            let one = self.batch_step_sampled(sids, tokens, specs, step_idxs)?;
            return Ok((one.into_iter().map(|t| vec![t]).collect(), 0, 0));
        }

        let (k, conf_thresh) = {
            let ds = self.dspark.as_ref().unwrap();
            let ct = ds
                .conf_thresh_override
                .unwrap_or_else(|| if b <= 8 { 0.0 } else { 0.45 });
            (ds.block_size, ct)
        };
        let (drafted, keep_lens) = self.dspark_draft_batch_greedy(sids, tokens, conf_thresh)?;

        let base_positions: Vec<usize> = sids.iter().map(|&sid| self.slots[sid].pos).collect();
        let mut ver_items: Vec<(usize, usize, u32)> = Vec::with_capacity(b * (k + 1));
        let mut ver_offs: Vec<usize> = Vec::with_capacity(b);
        let mut ver_ks: Vec<usize> = Vec::with_capacity(b);
        for bi in 0..b {
            let sid = sids[bi];
            let bp = base_positions[bi];
            let kb = keep_lens[bi].min(k).min(rem_budgets[bi].saturating_sub(1));
            ver_offs.push(ver_items.len());
            ver_ks.push(kb);
            ver_items.push((sid, bp, tokens[bi]));
            for j in 0..kb {
                ver_items.push((sid, bp + 1 + j, drafted[bi][j]));
            }
        }
        let ver_total = ver_items.len();
        let all_rows: Vec<u32> = (0..ver_total as u32).collect();
        self.forward_tokens_core(&ver_items, Some(&all_rows), true)?;

        let all_specs = vec![SampleSpec::default(); ver_total];
        let all_sidxs = vec![0u64; ver_total];
        let target_toks = self.sample_logits_rows(&all_specs, &all_sidxs)?;

        let mut out_vecs: Vec<Vec<SampledToken>> = Vec::with_capacity(b);
        let mut accepted_items: Vec<(usize, usize, u32)> = Vec::with_capacity(ver_total);
        let mut accepted_tap_rows: Vec<u32> = Vec::with_capacity(ver_total);
        let mut total_drf = 0u64;
        let mut total_acc = 0u64;

        let mut n_rb = 0usize;
        for bi in 0..b {
            let sid = sids[bi];
            let bp = base_positions[bi];
            let voff = ver_offs[bi];
            let kb = ver_ks[bi];
            let budget = rem_budgets[bi].max(1);
            let mut emitted = Vec::with_capacity(kb + 1);
            let mut n_acc_draft = 0usize;
            for j in 0..=kb {
                let row = voff + j;
                let t_tok = target_toks[row].clone();
                emitted.push(t_tok.clone());
                accepted_items.push(ver_items[row]);
                accepted_tap_rows.push(row as u32);
                if emitted.len() >= budget || j == kb {
                    break;
                }
                total_drf += 1;
                if t_tok.token_id == drafted[bi][j] {
                    n_acc_draft += 1;
                    total_acc += 1;
                } else {
                    break;
                }
            }
            let new_pos = bp + 1 + n_acc_draft;
            self.slots[sid].pos = new_pos;
            self.slots[sid].token_history.truncate(new_pos);
            // Exact B2 CSA2 ratio-2 pending-KV rollback batched into 1 GPU kernel launch!
            if new_pos % 2 == 1 {
                let pend_row = voff + n_acc_draft;
                let row_bytes = self.cfg.head_dim * 4;
                let rb_pairs = self.pin_stage.copy_pairs_6x_mut(3);
                for kv_si in 0..3 {
                    let src_off = ((kv_si * self.max_m + pend_row) * row_bytes) as u64;
                    rb_pairs[n_rb] = [self.d_ver_comp_kv + src_off, self.slots[sid].d_comp_pend_kv[kv_si]];
                    rb_pairs[n_rb + 1] = [self.d_ver_comp_g + src_off, self.slots[sid].d_comp_pend_g[kv_si]];
                    n_rb += 2;
                }
            }
            out_vecs.push(emitted);
        }
        if n_rb > 0 {
            unsafe {
                self.nv.drv.upload_async_raw(
                    self.d_copy_pairs,
                    self.pin_stage.copy_pairs_6x_ptr(3),
                    n_rb * 16,
                    self.stream,
                )?;
            }
            self.nv.launch_dsv41_batch_copy_ptrs_u32(
                self.d_copy_pairs,
                n_rb as u32,
                self.cfg.head_dim as u32,
                self.stream,
            )?;
        }

        if !accepted_tap_rows.is_empty() {
            let tap_dim = 3 * self.cfg.hidden_size;
            self.pin_stage.tok_ids_mut(3)[..accepted_tap_rows.len()]
                .copy_from_slice(&accepted_tap_rows);
            unsafe {
                self.nv.drv.upload_async_raw(
                    self.d_tok_ids,
                    self.pin_stage.tok_ids_ptr(3),
                    accepted_tap_rows.len() * 4,
                    self.stream,
                )?;
            }
            self.nv.launch_dsv41_gather_rows(
                self.d_taps,
                self.d_h_a,
                self.d_tok_ids,
                tap_dim as u32,
                accepted_tap_rows.len() as u32,
                self.stream,
            )?;
            self.nv.drv.copy_dtod_async(
                self.d_taps,
                self.d_h_a,
                accepted_tap_rows.len() * tap_dim * 4,
                self.stream,
            )?;
            self.update_dspark_kv_rings(&accepted_items)?;
        }

        if let Some(ref mut ds) = self.dspark {
            ds.steps_total += b as u64;
            ds.draft_tokens_total += total_drf;
            ds.accepted_tokens_total += total_acc;
        }
        Ok((out_vecs, total_drf, total_acc))
    }

    /// Lock-step 0-token helper for idle ranks when EP8-sharded DSpark `mtp.0..2` runs on active ranks!
    fn dspark_draft_helper_zero(&mut self) -> Result<(), BackendError> {
        let Some(fab) = self.dpep_fabric.clone() else {
            return Ok(());
        };
        let Some(ref mut ds) = self.dspark else {
            return Ok(());
        };
        if !ds.ep_sharded {
            return Ok(());
        }
        let inter = self.cfg.moe_intermediate_size;
        let topk = ds.draft_topk;
        let swiglu_lim = self.cfg.swiglu_limit;
        for s in 0..3 {
            fab.exchange_moe_layer(
                self.dpep_rank,
                s,
                0,
                inter,
                topk,
                swiglu_lim,
                false,
                &self.nv,
                &mut ds.experts,
                &mut self.pin_stage,
                self.stream,
                self.comm_stream,
                self.ev_act_ready,
                self.ev_rx_ready,
                self.d_act_q,
                self.d_act_s,
                self.d_topk_idx,
                self.d_topk_w,
                self.d_slots_out,
                self.d_all_act_q,
                self.d_all_act_s,
                self.d_tasks,
                self.d_tiles,
                self.d_pair_tok,
                self.d_pair_slot,
                self.d_pair_w,
                self.d_mid_q,
                self.d_mid_s,
                self.d_all_slots_out,
                self.d_peer_compact,
                self.d_peer_idx,
                None,
                || Ok(()),
                || Ok(()),
            )?;
        }
        Ok(())
    }

    fn dspark_draft_batch_greedy(
        &mut self,
        sids: &[usize],
        tokens: &[u32],
        conf_thresh: f32,
    ) -> Result<(Vec<Vec<u32>>, Vec<usize>), BackendError> {
        let b = sids.len();
        let dim = self.cfg.hidden_size;
        let inter = self.cfg.moe_intermediate_size;
        let nh = self.cfg.num_attention_heads;
        let hd = self.cfg.head_dim;
        let rd = self.cfg.qk_rope_head_dim;
        let eps = self.cfg.rms_norm_eps;
        let hc_eps = self.cfg.hc_eps;
        let hc_iters = self.cfg.hc_sinkhorn_iters as u32;
        let swiglu_lim = self.cfg.swiglu_limit;
        let rscale = self.cfg.routed_scaling_factor;
        let n_exp = self.cfg.dspark_n_routed_experts;

        let (k, topk, ep_sharded, noise_id, main_proj, d_main_norm, d_mtp_final_norm, markov_embed, markov_head, d_conf_proj) = {
            let ds = self.dspark.as_ref().unwrap();
            (
                ds.block_size,
                ds.draft_topk,
                ds.ep_sharded,
                ds.noise_token_id,
                ds.main_proj,
                ds.d_main_norm,
                ds.d_final_norm,
                ds.markov_embed,
                ds.markov_head,
                ds.d_conf_proj,
            )
        };
        let m = b * k;

        // Wave-6c Redundant Pre-KV Elimination (Lean 4 Theorem 39, `0-ULP` exact):
        // `update_dspark_kv_rings` already wrote `slot_rings[sid][0..3][p % 512]` for all accepted
        // positions `p <= pos - 1` before setting `slot_synced[sid] = true`. Only re-run `main_proj`
        // + 3x `wkv` if explicitly forced via `COCOON_DSPARK_SKIP_REDUNDANT_KV=0` or unsynced!
        let kv_already_synced = std::env::var("COCOON_DSPARK_SKIP_REDUNDANT_KV").ok().as_deref() != Some("0")
            && self.dspark.as_ref().map(|ds| {
                sids.iter().all(|&sid| sid < ds.slot_synced.len() && ds.slot_synced[sid])
            }).unwrap_or(false);
        if !kv_already_synced {
            let tap_bytes = 3 * dim * 4;
            {
                let pairs = self.pin_stage.copy_pairs_1x_mut(13);
                let slot_taps = &self.dspark.as_ref().unwrap().slot_taps;
                for (bi, &sid) in sids.iter().enumerate() {
                    pairs[bi] = [slot_taps[sid], self.d_taps + (bi * tap_bytes) as u64];
                }
            }
            unsafe {
                self.nv.drv.upload_async_raw(
                    self.d_copy_pairs,
                    self.pin_stage.copy_pairs_1x_ptr(13),
                    b * 16,
                    self.stream,
                )?;
            }
            self.nv.launch_dsv41_batch_copy_ptrs_u32(
                self.d_copy_pairs,
                b as u32,
                (3 * dim) as u32,
                self.stream,
            )?;
            self.launch_fp8_linear(&main_proj, self.d_taps, self.d_shared_out, b as u32)?;
            self.nv.launch_dsv41_rmsnorm_bf16w(
                self.d_shared_out, d_main_norm, self.d_shared_out, b as u32, dim as u32, eps, self.stream,
            )?;
        }

        {
            let tid_pin = self.pin_stage.tok_ids_mut(2);
            let mut di = 0usize;
            for &tok in tokens {
                tid_pin[di] = tok;
                di += 1;
                for _ in 1..k {
                    tid_pin[di] = noise_id;
                    di += 1;
                }
            }
        }
        unsafe {
            self.nv.drv.upload_async_raw(self.d_tok_ids, self.pin_stage.tok_ids_ptr(2), m * 4, self.stream)?;
            self.nv.drv.upload_async_raw(self.d_pre_a, self.pin_stage.pre_init_ptr(), m * 4 * 4, self.stream)?;
        }
        self.nv.launch_dsv41_embed_bf16_expand_hc(
            self.d_tok_ids, self.d_embed_bf16, self.d_h_a, m as u32, dim as u32, self.cfg.hc_mult as u32, self.stream,
        )?;

        let mut d_h_cur = self.d_h_a;
        let mut d_h_nxt = self.d_h_b;
        let mut d_pre_cur = self.d_pre_a;
        let mut d_pre_nxt = self.d_pre_b;

        for s in 0..3 {
            let (d_hc_afn, d_hc_asb, d_anorm, d_qnorm, d_kvnorm, d_sink, wq_a, wq_b, wkv, wo_a, wo_b) = {
                let lw = &self.dspark.as_ref().unwrap().layers[s];
                (lw.d_hc_attn_fn, lw.d_hc_attn_sb, lw.d_attn_norm, lw.d_q_norm, lw.d_kv_norm, lw.d_attn_sink, lw.wq_a, lw.wq_b, lw.wkv, lw.wo_a, lw.wo_b)
            };

            if !kv_already_synced {
                self.launch_fp8_linear(&wkv, self.d_shared_out, self.d_comp_lat, b as u32)?;
                self.nv.launch_dsv41_rmsnorm_bf16w(
                    self.d_comp_lat, d_kvnorm, self.d_comp_lat, b as u32, hd as u32, eps, self.stream,
                )?;
                {
                    let md = self.pin_stage.slot_pre_mut(s);
                    let rings = &self.dspark.as_ref().unwrap().slot_rings;
                    for (bi, &sid) in sids.iter().enumerate() {
                        let sp = self.slots[sid].pos.saturating_sub(1);
                        md[bi] = Dsv41BatchSlotDesc {
                            d_ring_kv: rings[sid][s],
                            pos: sp as u32,
                            ..Default::default()
                        };
                    }
                }
                unsafe {
                    self.nv.drv.upload_async_raw(
                        self.d_slot_desc,
                        self.pin_stage.slot_pre_ptr(s),
                        b * std::mem::size_of::<Dsv41BatchSlotDesc>(),
                        self.stream,
                    )?;
                }
                self.nv.launch_dsv41_rope_tail_multislot_mxfp4(
                    self.d_comp_lat, self.d_rope_plain_cos, self.d_rope_plain_sin,
                    self.d_slot_desc, 1, hd as u32, rd as u32, false, b as u32, self.stream,
                )?;
                self.nv.launch_dsv41_mxfp4_act_quant_inplace_b32(
                    self.d_comp_lat, b as u32, hd as u32, self.stream,
                )?;
                self.nv.launch_dsv41_kv_ring_scatter_multislot(
                    self.d_comp_lat, self.d_slot_desc, hd as u32, DSV41_RING_SIZE as u32, b as u32, self.stream,
                )?;
            }

            self.nv.launch_dsv41_f32_gemm(d_h_cur, d_hc_afn, self.d_raw_mix, m as u32, 24, (4 * dim) as u32, self.stream)?;
            self.nv.launch_dsv41_mhc_sinkhorn_collapse_rmsnorm_mxfp4(
                d_h_cur, self.d_raw_mix, d_hc_asb, d_pre_cur, d_anorm,
                d_pre_nxt, self.d_post, self.d_comb, self.d_x, m as u32, dim as u32, eps, hc_eps, hc_iters, self.stream,
            )?;
            self.nv.launch_dsv41_mxfp4_quant_act_b32(
                self.d_x, self.d_act_q, self.d_act_s, m as u32, wq_a.k, self.stream,
            )?;
            self.nv.launch_dsv41_fp8_b32_dual_gemm(
                self.d_act_q, self.d_act_s,
                wq_a.d_w, wq_a.d_s, self.d_qa, wq_a.n,
                wkv.d_w, wkv.d_s, self.d_kv, wkv.n,
                m as u32, wq_a.k, self.stream,
            )?;
            self.nv.launch_dsv41_rmsnorm_bf16w(self.d_qa, d_qnorm, self.d_qa, m as u32, self.cfg.q_lora_rank as u32, eps, self.stream)?;
            self.launch_fp8_linear(&wq_b, self.d_qa, self.d_q, m as u32)?;
            self.nv.launch_dsv41_rmsnorm_bf16w(self.d_kv, d_kvnorm, self.d_kv, m as u32, hd as u32, eps, self.stream)?;

            {
                let dd = self.pin_stage.slot_post_mut(s);
                let rings = &self.dspark.as_ref().unwrap().slot_rings;
                let mut idx = 0usize;
                for (bi, &sid) in sids.iter().enumerate() {
                    let sp = self.slots[sid].pos;
                    let w_hi = sp as u32;
                    let w_lo = sp.saturating_sub(self.cfg.sliding_window) as u32;
                    let block_kv_ptr = self.d_kv + (bi * k * hd * 4) as u64;
                    for j in 0..k {
                        dd[idx] = Dsv41BatchSlotDesc {
                            d_ring_kv: rings[sid][s],
                            d_comp_kv: block_kv_ptr,
                            d_c_idx: self.d_iota_idx,
                            pos: (sp + j) as u32,
                            w_lo,
                            w_hi,
                            n_comp: k as u32,
                            d_comp_sc: 0,
                        };
                        idx += 1;
                    }
                }
            }
            unsafe {
                self.nv.drv.upload_async_raw(
                    self.d_slot_desc,
                    self.pin_stage.slot_post_ptr(s),
                    m * std::mem::size_of::<Dsv41BatchSlotDesc>(),
                    self.stream,
                )?;
            }
            self.nv.launch_dsv41_rope_tail_multislot_mxfp4(
                self.d_q, self.d_rope_plain_cos, self.d_rope_plain_sin,
                self.d_slot_desc, nh as u32, hd as u32, rd as u32, false, m as u32, self.stream,
            )?;
            self.nv.launch_dsv41_rope_tail_multislot_mxfp4(
                self.d_kv, self.d_rope_plain_cos, self.d_rope_plain_sin,
                self.d_slot_desc, 1, hd as u32, rd as u32, false, m as u32, self.stream,
            )?;
            self.nv.launch_dsv41_mxfp4_act_quant_inplace_b32(self.d_kv, m as u32, hd as u32, self.stream)?;
            self.nv.launch_dsv41_mqa_attn_tc_multislot_mxfp4(
                self.d_q, self.d_slot_desc, d_sink, self.d_attn_o,
                DSV41_RING_SIZE as u32, nh as u32, self.d_rope_plain_cos, self.d_rope_plain_sin, m as u32, self.stream,
            )?;
            self.nv.launch_dsv41_mxfp4_quant_act_b32(self.d_attn_o, self.d_act_q, self.d_act_s, m as u32, (nh * hd) as u32, self.stream)?;
            self.nv.launch_dsv41_fp8_b32_grouped_wo_a(
                self.d_act_q, self.d_act_s, wo_a.d_w, wo_a.d_s, self.d_wo_u,
                m as u32, self.stream,
            )?;
            self.launch_fp8_linear(&wo_b, self.d_wo_u, self.d_sub_out, m as u32)?;
            self.nv.launch_dsv41_mhc_post(d_h_cur, self.d_sub_out, self.d_post, self.d_comb, d_h_nxt, dim as u32, m as u32, self.stream)?;
            std::mem::swap(&mut d_h_cur, &mut d_h_nxt);
            std::mem::swap(&mut d_pre_cur, &mut d_pre_nxt);

            let (d_hc_ffn, d_hc_fsb, d_fnorm, gate_w, d_gbias, sw1, sw3, sw2) = {
                let lw = &self.dspark.as_ref().unwrap().layers[s];
                (lw.d_hc_ffn_fn, lw.d_hc_ffn_sb, lw.d_ffn_norm, lw.gate_w, lw.d_gate_bias, lw.shared_w1, lw.shared_w3, lw.shared_w2)
            };
            self.nv.launch_dsv41_f32_gemm(d_h_cur, d_hc_ffn, self.d_raw_mix, m as u32, 24, (4 * dim) as u32, self.stream)?;
            self.nv.launch_dsv41_mhc_sinkhorn_collapse_rmsnorm_mxfp4(
                d_h_cur, self.d_raw_mix, d_hc_fsb, d_pre_cur, d_fnorm,
                d_pre_nxt, self.d_post, self.d_comb, self.d_x, m as u32, dim as u32, eps, hc_eps, hc_iters, self.stream,
            )?;
            self.nv.launch_dsv41_bf16_gemm_sk(
                self.d_x, gate_w.d_w, self.d_router_logits,
                self.d_bf16_sk_part, self.bf16_sk_part_bytes,
                m as u32, n_exp as u32, dim as u32, self.stream,
            )?;
            self.nv.launch_dsv41_router_sqrtsoftplus_topk(
                self.d_router_logits, d_gbias, self.d_topk_idx, self.d_topk_w, m as u32, n_exp as u32, topk as u32, rscale, self.stream,
            )?;
            self.nv.launch_dsv41_mxfp4_quant_act_b32(self.d_x, self.d_act_q, self.d_act_s, m as u32, dim as u32, self.stream)?;

            if ep_sharded {
                if let Some(fab) = self.dpep_fabric.clone() {
                    let nv_ref = &self.nv;
                    let stream_c = self.stream;
                    let d_aq = self.d_act_q;
                    let d_as = self.d_act_s;
                    let d_sg = self.d_shared_g;
                    let d_su = self.d_shared_u;
                    let d_xo = self.d_x;
                    fab.exchange_moe_layer(
                        self.dpep_rank,
                        s,
                        m,
                        inter,
                        topk,
                        swiglu_lim,
                        false,
                        nv_ref,
                        &mut self.dspark.as_mut().unwrap().experts,
                        &mut self.pin_stage,
                        stream_c,
                        self.comm_stream,
                        self.ev_act_ready,
                        self.ev_rx_ready,
                        d_aq,
                        d_as,
                        self.d_topk_idx,
                        self.d_topk_w,
                        self.d_slots_out,
                        self.d_all_act_q,
                        self.d_all_act_s,
                        self.d_tasks,
                        self.d_tiles,
                        self.d_pair_tok,
                        self.d_pair_slot,
                        self.d_pair_w,
                        self.d_mid_q,
                        self.d_mid_s,
                        self.d_all_slots_out,
                        self.d_peer_compact,
                        self.d_peer_idx,
                        None,
                        || {
                            nv_ref.launch_dsv41_fp8_b32_dual_gemm(
                                d_aq, d_as,
                                sw1.d_w, sw1.d_s, d_sg, sw1.n,
                                sw3.d_w, sw3.d_s, d_su, sw3.n,
                                m as u32, sw1.k, stream_c,
                            )?;
                            nv_ref.launch_dsv41_swiglu_clamped(d_sg, d_su, d_sg, (m * inter) as u32, swiglu_lim, stream_c)
                        },
                        || {
                            nv_ref.launch_dsv41_mxfp4_quant_act_b32(d_sg, d_aq, d_as, m as u32, sw2.k, stream_c)?;
                            nv_ref.launch_dsv41_fp8_b32_gemm(d_aq, d_as, sw2.d_w, sw2.d_s, d_xo, m as u32, sw2.n, sw2.k, stream_c)
                        },
                    )?;
                }
            } else {
                unsafe {
                    self.nv.drv.download_async_raw(self.pin_topk_idx.as_mut_ptr(), self.d_topk_idx, m * topk * 4, self.stream)?;
                    self.nv.drv.download_async_raw(self.pin_topk_w.as_mut_ptr(), self.d_topk_w, m * topk * 4, self.stream)?;
                }
                self.nv.drv.sync_stream(self.stream)?;
                let ds_topk_idx = unsafe { std::slice::from_raw_parts(self.pin_topk_idx.as_ptr() as *const u32, m * topk) };
                let ds_topk_w = unsafe { std::slice::from_raw_parts(self.pin_topk_w.as_ptr() as *const f32, m * topk) };

                run_local_ep_moe_rank_pinned(
                    &self.nv,
                    &mut self.dspark.as_mut().unwrap().experts,
                    &mut self.pin_stage,
                    self.stream,
                    s,
                    m,
                    dim,
                    inter,
                    topk,
                    swiglu_lim,
                    ds_topk_idx,
                    ds_topk_w,
                    self.d_act_q,
                    self.d_act_s,
                    self.d_tasks,
                    self.d_tiles,
                    self.d_pair_tok,
                    self.d_pair_slot,
                    self.d_pair_w,
                    self.d_mid_q,
                    self.d_mid_s,
                    self.d_slots_out,
                )?;
                self.nv.launch_dsv41_fp8_b32_dual_gemm(
                    self.d_act_q, self.d_act_s,
                    sw1.d_w, sw1.d_s, self.d_shared_g, sw1.n,
                    sw3.d_w, sw3.d_s, self.d_shared_u, sw3.n,
                    m as u32, sw1.k, self.stream,
                )?;
                self.nv.launch_dsv41_swiglu_clamped(self.d_shared_g, self.d_shared_u, self.d_shared_g, (m * inter) as u32, swiglu_lim, self.stream)?;
                self.launch_fp8_linear(&sw2, self.d_shared_g, self.d_x, m as u32)?;
            }
            self.nv.launch_dsv41_moe_reduce_slots_add_shared(
                self.d_slots_out, self.d_x, self.d_sub_out, m as u32, dim as u32, topk as u32, self.stream,
            )?;
            self.nv.launch_dsv41_mhc_post(d_h_cur, self.d_sub_out, self.d_post, self.d_comb, d_h_nxt, dim as u32, m as u32, self.stream)?;
            std::mem::swap(&mut d_h_cur, &mut d_h_nxt);
            std::mem::swap(&mut d_pre_cur, &mut d_pre_nxt);
        }

        self.nv.launch_dsv41_mhc_collapse_rmsnorm(
            d_h_cur, d_pre_cur, d_mtp_final_norm, self.d_x, dim as u32, eps, m as u32, self.stream,
        )?;
        self.nv.launch_dsv41_bf16_head_gemm(
            self.d_x, self.head.d_w, self.d_logits, m as u32, self.head.n, self.head.k, self.stream,
        )?;

        let vocab = self.cfg.vocab_size;
        let mrank = self.cfg.dspark_markov_rank;
        let mut out_drafts = vec![vec![0u32; k]; b];
        let mut keep_lens = vec![k; b];

        if self.nv.has_dsv41_batched() {
            // Wave-6c Zero-Sync CUDA-Graphed Fused Markov-Head+Argmax (`24 -> 1` launch, `0` scratch traffic, `0-ULP`!)
            self.pin_stage.tok_ids_mut(3)[..b].copy_from_slice(tokens);
            unsafe {
                self.nv.drv.upload_async_raw(self.d_tok_ids, self.pin_stage.tok_ids_ptr(3), b * 4, self.stream)?;
            }
            let use_m_graph = b <= 16
                && self.nv.drv.graphs_supported()
                && std::env::var("COCOON_DSV41_GRAPH").ok().as_deref() != Some("0");
            let mkey = (b, k, conf_thresh > 0.0);
            if let Some(&exec) = if use_m_graph { self.dspark_markov_graphs.get(&mkey) } else { None } {
                self.nv.drv.launch_graph(exec, self.stream)?;
            } else {
                let capturing_m = use_m_graph && self.nv.drv.begin_capture(self.stream).is_ok();
                let use_fused_markov = mrank == 256 && b <= 16;
                let d_mpv = self.d_comp_unpack;
                let d_mpi = self.d_comp_unpack + (b * 256 * 4) as u64;
                for j in 0..k {
                    self.nv.launch_dsv41_embed_bf16_expand_hc(
                        self.d_tok_ids, markov_embed.d_w, self.d_qa, b as u32, mrank as u32, 1, self.stream,
                    )?;
                    if conf_thresh > 0.0 {
                        self.nv.launch_dsv41_dspark_conf_score(
                            self.d_x,
                            self.d_qa,
                            d_conf_proj,
                            self.d_conf_probs,
                            dim as u32,
                            mrank as u32,
                            k as u32,
                            j as u32,
                            b as u32,
                            self.stream,
                        )?;
                    }
                    if use_fused_markov {
                        self.nv.launch_dsv41_markov_head_argmax_fused(
                            self.d_qa,
                            markov_head.d_w,
                            self.d_logits,
                            d_mpv,
                            d_mpi,
                            self.d_tok_ids,
                            self.d_am_idxs,
                            vocab as u32,
                            k as u32,
                            j as u32,
                            b as u32,
                            self.stream,
                        )?;
                    } else {
                        self.nv.launch_dsv41_bf16_gemm(
                            self.d_qa, markov_head.d_w, self.d_comp_unpack, b as u32, vocab as u32, mrank as u32, self.stream,
                        )?;
                        if b <= 16 && self.max_m >= 8 {
                            let d_pidxs = self.d_am_idxs + (self.max_m * 32 * 4) as u64;
                            self.nv.launch_dsv41_argmax_add_part32(
                                self.d_logits,
                                self.d_comp_unpack,
                                self.d_am_vals,
                                d_pidxs,
                                self.d_tok_ids,
                                self.d_am_idxs,
                                vocab as u32,
                                k as u32,
                                j as u32,
                                b as u32,
                                self.stream,
                            )?;
                        } else {
                            self.nv.launch_dsv41_argmax_add_batch(
                                self.d_logits,
                                self.d_comp_unpack,
                                self.d_tok_ids,
                                self.d_am_idxs,
                                vocab as u32,
                                k as u32,
                                j as u32,
                                b as u32,
                                self.stream,
                            )?;
                        }
                    }
                }
                if capturing_m {
                    if let Ok(g) = self.nv.drv.end_capture(self.stream) {
                        if let Ok(exec) = self.nv.drv.instantiate_graph(g) {
                            self.nv.drv.destroy_graph(g);
                            self.nv.drv.launch_graph(exec, self.stream)?;
                            self.dspark_markov_graphs.insert(mkey, exec);
                        } else {
                            self.nv.drv.destroy_graph(g);
                        }
                    }
                }
            }
            if b * k <= self.max_m {
                unsafe {
                    self.nv.drv.download_async_raw(
                        self.pin_stage.tok_ids_ptr(3) as *mut std::ffi::c_void,
                        self.d_am_idxs,
                        b * k * 4,
                        self.stream,
                    )?;
                }
                self.nv.drv.sync_stream(self.stream)?;
                let flat = &self.pin_stage.tok_ids_mut(3)[..b * k];
                for bi in 0..b {
                    out_drafts[bi].copy_from_slice(&flat[bi * k..(bi + 1) * k]);
                }
            } else {
                self.nv.drv.sync_stream(self.stream)?;
                let mut flat = vec![0u32; b * k];
                self.nv.drv.download(self.d_am_idxs, &mut flat)?;
                for bi in 0..b {
                    out_drafts[bi].copy_from_slice(&flat[bi * k..(bi + 1) * k]);
                }
            }
            if conf_thresh > 0.0 {
                let mut probs = vec![1.0f32; b * k];
                self.nv.drv.download(self.d_conf_probs, &mut probs)?;
                for bi in 0..b {
                    let mut cum_prob = 1.0f32;
                    let mut keep = 0usize;
                    for j in 0..k {
                        cum_prob *= probs[bi * k + j];
                        if cum_prob < conf_thresh {
                            break;
                        }
                        keep += 1;
                    }
                    keep_lens[bi] = keep;
                }
            }
        } else {
            let mut prev_ids: Vec<u32> = tokens.to_vec();
            let mut am_vals_h = vec![0.0f32; 64];
            let mut am_idxs_h = vec![0u32; 64];
            for j in 0..k {
                self.pin_stage.tok_ids_mut(3)[..b].copy_from_slice(&prev_ids);
                unsafe {
                    self.nv.drv.upload_async_raw(self.d_tok_ids, self.pin_stage.tok_ids_ptr(3), b * 4, self.stream)?;
                }
                self.nv.launch_dsv41_embed_bf16_expand_hc(
                    self.d_tok_ids, markov_embed.d_w, self.d_qa, b as u32, mrank as u32, 1, self.stream,
                )?;
                self.nv.launch_dsv41_bf16_gemm(
                    self.d_qa, markov_head.d_w, self.d_comp_unpack, b as u32, vocab as u32, mrank as u32, self.stream,
                )?;
                for bi in 0..b {
                    let d_l = self.d_logits + ((bi * k + j) * vocab * 4) as u64;
                    let d_b = self.d_comp_unpack + (bi * vocab * 4) as u64;
                    self.nv.launch_dsv41_argmax_add_part64(
                        d_l, d_b, self.d_am_vals, self.d_am_idxs, vocab as u32, self.stream,
                    )?;
                    self.nv.drv.sync_stream(self.stream)?;
                    self.nv.drv.download(self.d_am_vals, &mut am_vals_h)?;
                    self.nv.drv.download(self.d_am_idxs, &mut am_idxs_h)?;
                    let mut best_v = f32::NEG_INFINITY;
                    let mut best_i = 0u32;
                    for p in 0..64 {
                        if am_vals_h[p] > best_v || (am_vals_h[p] == best_v && am_idxs_h[p] < best_i) {
                            best_v = am_vals_h[p];
                            best_i = am_idxs_h[p];
                        }
                    }
                    out_drafts[bi][j] = best_i;
                    prev_ids[bi] = best_i;
                }
            }
        }
        Ok((out_drafts, keep_lens))
    }

    pub fn eval_next_token_logits_dpep(
        &mut self,
        is_active: bool,
        prompt_tokens: &[u32],
    ) -> Result<Vec<f32>, BackendError> {
        if prompt_tokens.is_empty() {
            return Err(BackendError::Shape("empty prompt".into()));
        }
        let fab_opt = self.dpep_fabric.clone();
        let tp_on = is_active
            && fab_opt
                .as_ref()
                .map(|f| f.tp_size > 1 && self.dpep_rank < f.tp_size)
                .unwrap_or(false);
        self.tp_step_active = tp_on;
        if is_active {
            self.batch_reset_slot(0)?;
        }
        let mut chunk = self.prefill_chunk.min(self.max_m).min(self.max_ring_safe_take());
        if let Some(ref f) = fab_opt {
            if f.tp_size > 1 && f.tp_max_m > 0 {
                chunk = chunk.min(f.tp_max_m);
            }
        }
        let mut off = 0usize;
        let run_res: Result<(), BackendError> = (|| {
            while off < prompt_tokens.len() {
                let take = (prompt_tokens.len() - off).min(chunk);
                let is_last = off + take == prompt_tokens.len();
                if is_active {
                    let base_pos = self.slots[0].pos;
                    let items: Vec<(usize, usize, u32)> = (0..take)
                        .map(|i| (0, base_pos + i, prompt_tokens[off + i]))
                        .collect();
                    let last = [(take - 1) as u32];
                    self.forward_tokens_core(&items, if is_last { Some(&last[..]) } else { None }, false)?;
                } else {
                    self.forward_tokens_core(&[], None, false)?;
                }
                off += take;
            }
            Ok(())
        })();
        self.tp_step_active = false;
        run_res?;
        if tp_on {
            let fab = fab_opt.unwrap();
            let v_local = self.cfg.vocab_size / fab.tp_size;
            self.nv.drv.sync_stream(self.stream)?;
            let mut local_logits = vec![0.0f32; v_local];
            self.nv.drv.download(self.d_logits, &mut local_logits)?;
            fab.tp_gather_logits(self.dpep_rank, local_logits)
        } else if is_active {
            self.nv.drv.sync_stream(self.stream)?;
            let mut logits = vec![0.0f32; self.cfg.vocab_size];
            self.nv.drv.download(self.d_logits, &mut logits)?;
            Ok(logits)
        } else {
            Ok(Vec::new())
        }
    }

    pub fn generate_batch_dpep_shard(
        &mut self,
        all_reqs: &[(Vec<u32>, usize, Vec<u32>)],
        my_indices: &[usize],
    ) -> Result<Vec<BatchGenResult>, BackendError> {
        self.generate_batch_dpep_shard_tp(all_reqs, my_indices, false)
    }

    /// Wave-7 TP-aware DP+EP shard driver: when `tp_mode == true` (`B == 1`, Ranks `0..tp_size`),
    /// runs TP-sharded prefill/decode/verify with 24-byte DSpark draft broadcast from Rank 0!
    pub fn generate_batch_dpep_shard_tp(
        &mut self,
        all_reqs: &[(Vec<u32>, usize, Vec<u32>)],
        my_indices: &[usize],
        tp_mode: bool,
    ) -> Result<Vec<BatchGenResult>, BackendError> {
        let fab = self
            .dpep_fabric
            .clone()
            .ok_or_else(|| BackendError::Unavailable("not a DP+EP rank".into()))?;
        let tp_active = tp_mode && fab.tp_size > 1 && self.dpep_rank < fab.tp_size;
        self.tp_step_active = tp_active;
        let res = self.generate_batch_dpep_shard_inner(fab, all_reqs, my_indices, tp_active);
        self.tp_step_active = false;
        res
    }

    fn generate_batch_dpep_shard_inner(
        &mut self,
        fab: Arc<PcieAllToAllFabric>,
        all_reqs: &[(Vec<u32>, usize, Vec<u32>)],
        my_indices: &[usize],
        tp_active: bool,
    ) -> Result<Vec<BatchGenResult>, BackendError> {
        let local_b = my_indices.len();
        if local_b > 0 {
            self.batch_prepare_with_cap(local_b)?;
            for sid in 0..local_b {
                self.batch_reset_slot(sid)?;
            }
        }
        let mut results: Vec<BatchGenResult> = (0..local_b)
            .map(|_| BatchGenResult {
                token_ids: Vec::new(),
                prefill_ms: 0.0,
                decode_ms: 0.0,
            })
            .collect();
        let mut cursors = vec![0usize; local_b];
        let mut cur: Vec<Option<u32>> = vec![None; local_b];
        let spec = SampleSpec::default();

        let want_dspark = self.dspark.is_some();
        let slot_take_cap = if tp_active && fab.tp_max_m > 0 {
            self.max_ring_safe_take().min(fab.tp_max_m)
        } else {
            self.max_ring_safe_take()
        };
        // Wave-12c EPLB: reset routing histogram before prefill so prefill populates hot-expert counts!
        let eplb_on = fab.eplb_extra_slots() > 0 && self.d_a2a_hist != 0 && !tp_active;
        if eplb_on && self.dpep_rank == 0 {
            self.nv.drv.memset_zero_async(
                self.d_a2a_hist,
                self.cfg.num_hidden_layers * self.cfg.n_routed_experts * 4,
                self.stream,
            )?;
        }
        self.eplb_hist_active = eplb_on && all_reqs.len() >= 16;

        // 1. Lock-step packed prefill across all DP+EP ranks
        let pf_pack_cap = if eplb_on && fab.gpu_a2a_ready_for_rank(self.dpep_rank) && self.nv.use_hopper_wgmma {
            self.max_m.min(fab.gpu_a2a_max_m)
        } else {
            self.max_m
        };
        let t_pf = Instant::now();
        loop {
            let mut packed: Vec<(usize, usize, u32)> = Vec::new();
            let mut logit_rows: Vec<u32> = Vec::new();
            let mut logit_sids: Vec<usize> = Vec::new();
            for (sid, &orig_i) in my_indices.iter().enumerate() {
                let toks = &all_reqs[orig_i].0;
                if cursors[sid] >= toks.len() {
                    continue;
                }
                let rem_cap = pf_pack_cap.saturating_sub(packed.len());
                if rem_cap == 0 {
                    break;
                }
                let take = (toks.len() - cursors[sid]).min(rem_cap).min(slot_take_cap);
                let base_pos = self.slots[sid].pos;
                for i in 0..take {
                    packed.push((sid, base_pos + i, toks[cursors[sid] + i]));
                }
                cursors[sid] += take;
                if cursors[sid] == toks.len() {
                    logit_rows.push((packed.len() - 1) as u32);
                    logit_sids.push(sid);
                }
            }
            if !fab.sync_any_active(self.dpep_rank, packed.len()) {
                break;
            }
            let lopt = if logit_rows.is_empty() { None } else { Some(logit_rows.as_slice()) };
            self.forward_tokens_core(&packed, lopt, want_dspark && !packed.is_empty())?;
            if want_dspark && !packed.is_empty() && (!tp_active || self.dpep_rank == 0) {
                self.update_dspark_kv_rings(&packed)?;
            }
            if !logit_sids.is_empty() {
                let specs = vec![spec; logit_sids.len()];
                let sidxs = vec![0u64; logit_sids.len()];
                let sampled = self.sample_logits_rows(&specs, &sidxs)?;
                for (sid, st) in logit_sids.into_iter().zip(sampled.into_iter()) {
                    let (_, max_new, ref stops) = all_reqs[my_indices[sid]];
                    let tid = st.token_id;
                    if max_new > 0 && tid != self.cfg.eos_token_id && !stops.contains(&tid) {
                        results[sid].token_ids.push(tid);
                        if results[sid].token_ids.len() < max_new {
                            cur[sid] = Some(tid);
                        }
                    }
                }
            }
        }
        let pf_ms = t_pf.elapsed().as_secs_f64() * 1000.0;
        for r in &mut results {
            r.prefill_ms = pf_ms;
        }

        // Wave-12d Zero-Bloat EPLB-SWAP Calibration (Theorem 90):
        // Calibrate ONCE on Rep 1 (`eplb_cached_gen == 0`: prefill -> gen 1, decode step 2 -> gen 2),
        // then preserve decode-balanced placement on Rep 2+ with 0.0 ms copy overhead!
        let rebal_every = std::env::var("COCOON_DPEP_EPLB_REBALANCE_EVERY").ok().as_deref() == Some("1");
        let want_dec2 = std::env::var("COCOON_DPEP_EPLB_DEC2").ok().as_deref() != Some("0");
        let mut eplb_need_dec2 = false;
        if fab.sync_all_vote(self.dpep_rank, eplb_on && all_reqs.len() >= 16) {
            if self.eplb_cached_gen == 0 || rebal_every {
                self.run_eplb_rebalance(&fab, "prefill")?;
            }
            eplb_need_dec2 = want_dec2 && (self.eplb_cached_gen <= 1 || rebal_every);
            self.eplb_hist_active = eplb_need_dec2 && all_reqs.len() >= 64;
        } else {
            self.eplb_hist_active = false;
        }

        // 2. Lock-step batched decode across all DP+EP ranks (supports Wave-3 EP8 DSpark k=1..8 + GPU confidence_head!)
        let t_dec = Instant::now();
        let mut eplb_dec_steps = 0usize;
        let dspark_k = self.dspark.as_ref().map(|d| d.block_size).unwrap_or(0);
        let dspark_max_b = self.dspark.as_ref().map(|d| d.max_b).unwrap_or(0);
        let dspark_ep = self.dspark.as_ref().map(|d| d.ep_sharded).unwrap_or(false);
        let dspark_conf_ovr = self.dspark.as_ref().and_then(|d| d.conf_thresh_override);
        loop {
            let mut active_sids = Vec::new();
            let mut active_toks = Vec::new();
            let mut active_rems = Vec::new();
            for sid in 0..local_b {
                if let Some(t) = cur[sid] {
                    let max_new = all_reqs[my_indices[sid]].1;
                    let rem = max_new.saturating_sub(results[sid].token_ids.len());
                    if rem > 0 {
                        active_sids.push(sid);
                        active_toks.push(t);
                        active_rems.push(rem);
                    } else {
                        cur[sid] = None;
                    }
                }
            }
            if !fab.sync_any_active(self.dpep_rank, active_sids.len()) {
                break;
            }
            let use_spec_step = want_dspark
                && dspark_k > 0
                && !active_sids.is_empty()
                && active_rems.iter().all(|&r| r >= 2)
                && self.dspark.as_ref().map(|ds| {
                    active_sids.iter().all(|&sid| sid < ds.slot_synced.len() && ds.slot_synced[sid])
                }).unwrap_or(false);
            let sub_cap = if use_spec_step {
                (self.max_m / (dspark_k + 1)).min(dspark_max_b).max(1)
            } else {
                self.max_m
            };
            let mut off = 0usize;
            loop {
                let rem_s = active_sids.len().saturating_sub(off);
                let take = rem_s.min(sub_cap);
                if !fab.sync_any_active(self.dpep_rank, take) {
                    break;
                }
                let do_spec_local = take > 0
                    && use_spec_step
                    && take * (dspark_k + 1) <= self.max_m
                    && active_rems[off..off + take].iter().all(|&r| r >= 2);
                let do_spec = if tp_active {
                    fab.tp_broadcast_bool(self.dpep_rank, do_spec_local)?
                } else {
                    do_spec_local
                };
                // Lock-step rendezvous so EP8-sharded DSpark `mtp.0..2` NEVER deadlocks when some ranks are idle!
                let any_spec = if dspark_ep {
                    let vote = if do_spec && (!tp_active || self.dpep_rank == 0) { 1 } else { 0 };
                    fab.sync_any_active(self.dpep_rank, vote)
                } else {
                    false
                };
                if take == 0 {
                    if any_spec {
                        self.dspark_draft_helper_zero()?;
                    }
                    self.forward_tokens_core(&[], None, false)?;
                    continue;
                }
                let sub_sids = &active_sids[off..off + take];
                let sub_toks = &active_toks[off..off + take];
                let sub_rems = &active_rems[off..off + take];
                if do_spec {
                    let k = dspark_k;
                    let eff_conf = dspark_conf_ovr.unwrap_or_else(|| if take <= 8 { 0.0 } else { 0.45 });
                    // In TP mode, Rank 0 runs DSpark drafting (Ranks 1..tp-1 join EP helper if `dspark_ep`)
                    // and broadcasts the ~24-byte draft token IDs to Ranks 1..tp-1 for lock-step TP verify!
                    let (drafted, keep_lens) = if tp_active {
                        if self.dpep_rank == 0 {
                            let (dr, kl) = self.dspark_draft_batch_greedy(sub_sids, sub_toks, eff_conf)?;
                            fab.tp_broadcast_drafts(0, dr, kl)?
                        } else {
                            if any_spec {
                                self.dspark_draft_helper_zero()?;
                            }
                            fab.tp_broadcast_drafts(self.dpep_rank, Vec::new(), Vec::new())?
                        }
                    } else {
                        self.dspark_draft_batch_greedy(sub_sids, sub_toks, eff_conf)?
                    };
                    let base_positions: Vec<usize> = sub_sids.iter().map(|&sid| self.slots[sid].pos).collect();
                    let mut ver_items: Vec<(usize, usize, u32)> = Vec::with_capacity(take * (k + 1));
                    let mut ver_offs: Vec<usize> = Vec::with_capacity(take);
                    let mut ver_ks: Vec<usize> = Vec::with_capacity(take);
                    for bi in 0..take {
                        let sid = sub_sids[bi];
                        let bp = base_positions[bi];
                        let kb = keep_lens[bi].min(k).min(sub_rems[bi].saturating_sub(1));
                        ver_offs.push(ver_items.len());
                        ver_ks.push(kb);
                        ver_items.push((sid, bp, sub_toks[bi]));
                        for j in 0..kb {
                            ver_items.push((sid, bp + 1 + j, drafted[bi][j]));
                        }
                    }
                    let ver_total = ver_items.len();
                    let all_rows: Vec<u32> = (0..ver_total as u32).collect();
                    // Lock-step DPw+EPw target verify across all w GPUs!
                    self.forward_tokens_core(&ver_items, Some(&all_rows), true)?;
                    let all_specs = vec![SampleSpec::default(); ver_total];
                    let all_sidxs = vec![0u64; ver_total];
                    let target_toks = self.sample_logits_rows(&all_specs, &all_sidxs)?;

                    let mut accepted_items: Vec<(usize, usize, u32)> = Vec::with_capacity(ver_total);
                    let mut accepted_tap_rows: Vec<u32> = Vec::with_capacity(ver_total);
                    let mut total_drf = 0u64;
                    let mut total_acc = 0u64;
                    let mut n_rb = 0usize;
                    for bi in 0..take {
                        let sid = sub_sids[bi];
                        let bp = base_positions[bi];
                        let voff = ver_offs[bi];
                        let kb = ver_ks[bi];
                        let (_, max_new, ref stops) = all_reqs[my_indices[sid]];
                        let budget = max_new.saturating_sub(results[sid].token_ids.len()).max(1);
                        let mut n_acc_draft = 0usize;
                        let mut emitted_n = 0usize;
                        let mut hit_stop = false;
                        for j in 0..=kb {
                            let row = voff + j;
                            let tid = target_toks[row].token_id;
                            accepted_items.push(ver_items[row]);
                            accepted_tap_rows.push(row as u32);
                            if tid == self.cfg.eos_token_id || stops.contains(&tid) {
                                cur[sid] = None;
                                hit_stop = true;
                                break;
                            }
                            results[sid].token_ids.push(tid);
                            emitted_n += 1;
                            cur[sid] = if results[sid].token_ids.len() >= max_new { None } else { Some(tid) };
                            if emitted_n >= budget || j == kb {
                                break;
                            }
                            total_drf += 1;
                            if tid == drafted[bi][j] {
                                n_acc_draft += 1;
                                total_acc += 1;
                            } else {
                                break;
                            }
                        }
                        let new_pos = bp + 1 + n_acc_draft;
                        self.slots[sid].pos = new_pos;
                        self.slots[sid].token_history.truncate(new_pos);
                        if !hit_stop && new_pos % 2 == 1 {
                            let pend_row = voff + n_acc_draft;
                            let row_bytes = self.cfg.head_dim * 4;
                            let rb_pairs = self.pin_stage.copy_pairs_6x_mut(3);
                            for kv_si in 0..3 {
                                let src_off = ((kv_si * self.max_m + pend_row) * row_bytes) as u64;
                                rb_pairs[n_rb] = [self.d_ver_comp_kv + src_off, self.slots[sid].d_comp_pend_kv[kv_si]];
                                rb_pairs[n_rb + 1] = [self.d_ver_comp_g + src_off, self.slots[sid].d_comp_pend_g[kv_si]];
                                n_rb += 2;
                            }
                        }
                    }
                    if n_rb > 0 {
                        unsafe {
                            self.nv.drv.upload_async_raw(
                                self.d_copy_pairs,
                                self.pin_stage.copy_pairs_6x_ptr(3),
                                n_rb * 16,
                                self.stream,
                            )?;
                        }
                        self.nv.launch_dsv41_batch_copy_ptrs_u32(
                            self.d_copy_pairs,
                            n_rb as u32,
                            self.cfg.head_dim as u32,
                            self.stream,
                        )?;
                    }
                    if !accepted_tap_rows.is_empty() && (!tp_active || self.dpep_rank == 0) {
                        let is_identity = accepted_tap_rows
                            .iter()
                            .enumerate()
                            .all(|(i, &r)| r == i as u32);
                        if !is_identity {
                            let tap_dim = 3 * self.cfg.hidden_size;
                            self.pin_stage.tok_ids_mut(3)[..accepted_tap_rows.len()]
                                .copy_from_slice(&accepted_tap_rows);
                            unsafe {
                                self.nv.drv.upload_async_raw(
                                    self.d_tok_ids,
                                    self.pin_stage.tok_ids_ptr(3),
                                    accepted_tap_rows.len() * 4,
                                    self.stream,
                                )?;
                            }
                            self.nv.launch_dsv41_gather_rows(
                                self.d_taps, self.d_h_a, self.d_tok_ids, tap_dim as u32, accepted_tap_rows.len() as u32, self.stream,
                            )?;
                            self.nv.drv.copy_dtod_async(
                                self.d_taps, self.d_h_a, accepted_tap_rows.len() * tap_dim * 4, self.stream,
                            )?;
                        }
                        self.update_dspark_kv_rings(&accepted_items)?;
                    }
                    if !tp_active || self.dpep_rank == 0 {
                        if let Some(ref mut ds) = self.dspark {
                            ds.steps_total += take as u64;
                            ds.draft_tokens_total += total_drf;
                            ds.accepted_tokens_total += total_acc;
                        }
                    }
                } else {
                    if any_spec {
                        self.dspark_draft_helper_zero()?;
                    }
                    let items: Vec<(usize, usize, u32)> = (0..take)
                        .map(|i| {
                            let sid = sub_sids[i];
                            (sid, self.slots[sid].pos, sub_toks[i])
                        })
                        .collect();
                    let rows: Vec<u32> = (0..take as u32).collect();
                    self.forward_tokens_core(&items, Some(&rows), false)?;
                    if let Some(ref mut ds) = self.dspark {
                        for &sid in sub_sids {
                            if sid < ds.slot_synced.len() {
                                ds.slot_synced[sid] = false;
                            }
                        }
                    }
                    let specs = vec![spec; take];
                    let sidxs: Vec<u64> = (0..take)
                        .map(|i| results[sub_sids[i]].token_ids.len() as u64)
                        .collect();
                    let sampled = self.sample_logits_rows(&specs, &sidxs)?;
                    for (bi, st) in sampled.into_iter().enumerate() {
                        let sid = sub_sids[bi];
                        let tid = st.token_id;
                        let (_, max_new, ref stops) = all_reqs[my_indices[sid]];
                        if tid == self.cfg.eos_token_id || stops.contains(&tid) {
                            cur[sid] = None;
                        } else {
                            results[sid].token_ids.push(tid);
                            if results[sid].token_ids.len() >= max_new {
                                cur[sid] = None;
                            } else {
                                cur[sid] = Some(tid);
                            }
                        }
                    }
                }
                off += take;
            }
            eplb_dec_steps += 1;
            let dec_step_target: usize = std::env::var("COCOON_DPEP_EPLB_DEC_STEP")
                .ok()
                .and_then(|v| v.parse().ok())
                .unwrap_or(4)
                .max(1);
            if eplb_dec_steps == dec_step_target
                && fab.sync_all_vote(self.dpep_rank, eplb_need_dec2 && eplb_on && all_reqs.len() >= 64)
            {
                self.run_eplb_rebalance(&fab, &format!("decode{dec_step_target}"))?;
                self.eplb_hist_active = false;
            }
        }
        self.eplb_hist_active = false;
        let dec_ms = t_dec.elapsed().as_secs_f64() * 1000.0;
        for sid in 0..local_b {
            results[sid].decode_ms = dec_ms;
            self.batch_free_slot(sid);
        }
        Ok(results)
    }

    pub fn eval_next_token_logits(&mut self, prompt_tokens: &[u32]) -> Result<Vec<f32>, BackendError> {
        if prompt_tokens.is_empty() {
            return Err(BackendError::Shape("empty prompt".into()));
        }
        self.batch_reset_slot(0)?;
        let mut off = 0usize;
        let ring_safe = self.max_ring_safe_take();
        while off < prompt_tokens.len() {
            let take = (prompt_tokens.len() - off).min(self.prefill_chunk).min(ring_safe);
            let is_last = off + take == prompt_tokens.len();
            let base_pos = self.slots[0].pos;
            let items: Vec<(usize, usize, u32)> = (0..take)
                .map(|i| (0, base_pos + i, prompt_tokens[off + i]))
                .collect();
            let last = [(take - 1) as u32];
            self.forward_tokens_core(&items, if is_last { Some(&last[..]) } else { None }, false)?;
            off += take;
        }
        self.nv.drv.sync_stream(self.stream)?;
        let mut logits = vec![0.0f32; self.cfg.vocab_size];
        self.nv.drv.download(self.d_logits, &mut logits)?;
        Ok(logits)
    }

    pub fn eval_decode_path_logits(
        &mut self,
        prompt_tokens: &[u32],
        teacher_tokens: &[u32],
    ) -> Result<Vec<Vec<f32>>, BackendError> {
        let mut out = Vec::with_capacity(teacher_tokens.len() + 1);
        out.push(self.eval_next_token_logits(prompt_tokens)?);
        let row0 = [0u32];
        for &tok in teacher_tokens {
            let pos = self.slots[0].pos;
            self.forward_tokens_core(&[(0, pos, tok)], Some(&row0[..]), false)?;
            self.nv.drv.sync_stream(self.stream)?;
            let mut logits = vec![0.0f32; self.cfg.vocab_size];
            self.nv.drv.download(self.d_logits, &mut logits)?;
            out.push(logits);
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
        self.generate_sampled(prompt_tokens, params, |st| on_token(st.token_id))
    }

    pub fn generate_sampled<F>(
        &mut self,
        prompt_tokens: &[u32],
        params: &GenParams,
        mut on_token: F,
    ) -> Result<GenStats, BackendError>
    where
        F: FnMut(SampledToken) -> bool,
    {
        let t_pf = Instant::now();
        self.batch_reset_slot(0)?;
        let spec = params.sample_spec();
        let first = self
            .batch_prefill_chunk_sampled(0, prompt_tokens, true, spec, 0)?
            .ok_or_else(|| BackendError::Shape("empty prompt".into()))?;
        let prefill_ms = t_pf.elapsed().as_secs_f64() * 1000.0;

        let t_dec = Instant::now();
        let mut generated = 0usize;
        let mut cur = first;
        if params.max_new_tokens > 0 {
            let tid = cur.token_id;
            if tid != self.cfg.eos_token_id && !params.stop_token_ids.contains(&tid) {
                generated += 1;
                if on_token(cur.clone()) && generated < params.max_new_tokens {
                    let use_spec = self.dspark.is_some();
                    while generated < params.max_new_tokens {
                        let rem = params.max_new_tokens - generated;
                        if use_spec && rem >= 2 {
                            let (mut batch_out, _, _) = self.batch_step_sampled_mtp(
                                &[0],
                                &[cur.token_id],
                                &[spec],
                                &[generated as u64],
                                &[rem],
                            )?;
                            let mut stop = false;
                            for st in batch_out.remove(0) {
                                let t = st.token_id;
                                if t == self.cfg.eos_token_id || params.stop_token_ids.contains(&t) {
                                    stop = true;
                                    break;
                                }
                                generated += 1;
                                cur = st.clone();
                                if !on_token(st) || generated >= params.max_new_tokens {
                                    stop = true;
                                    break;
                                }
                            }
                            if stop {
                                break;
                            }
                        } else {
                            let next = self
                                .batch_step_sampled(&[0], &[cur.token_id], &[spec], &[generated as u64])?
                                .into_iter()
                                .next()
                                .unwrap();
                            let t = next.token_id;
                            if t == self.cfg.eos_token_id || params.stop_token_ids.contains(&t) {
                                break;
                            }
                            generated += 1;
                            cur = next.clone();
                            if !on_token(next) {
                                break;
                            }
                        }
                    }
                }
            }
        }
        let decode_ms = t_dec.elapsed().as_secs_f64() * 1000.0;
        let prefill_tok_s = (prompt_tokens.len() as f64) * 1000.0 / prefill_ms.max(1e-6);
        let decode_tok_s = (generated as f64) * 1000.0 / decode_ms.max(1e-6);
        Ok(GenStats {
            prompt_tokens: prompt_tokens.len(),
            prefix_cached_tokens: 0,
            generated_tokens: generated,
            prefill_ms,
            decode_ms,
            prefill_tok_s,
            decode_tok_s,
            pcie_mib_total: (self.rank0_experts.host_misses as f64) * (DSV41_MXFP4_EXPERT_BYTES as f64) / (1024.0 * 1024.0),
            vram_hot_hits: self.rank0_experts.vram_hits,
            vram_cold_misses: self.rank0_experts.host_misses,
            ram_hits: self.rank0_experts.host_misses,
            nvme_misses: 0,
            spec_accepted: self.dspark.as_ref().map(|d| d.accepted_tokens_total).unwrap_or(0),
            spec_drafted: self.dspark.as_ref().map(|d| d.draft_tokens_total).unwrap_or(0),
            spec_steps: self.dspark.as_ref().map(|d| d.steps_total).unwrap_or(0),
            spec_pos_drafted: [0; 3],
            spec_pos_accepted: [0; 3],
        })
    }

    pub fn generate_batch(
        &mut self,
        reqs: &[(&[u32], usize, &[u32])],
    ) -> Result<(Vec<BatchGenResult>, f64), BackendError> {
        let t_wall = Instant::now();
        let b = reqs.len();
        self.batch_prepare_with_cap(b)?;
        let mut results: Vec<BatchGenResult> = (0..b)
            .map(|_| BatchGenResult {
                token_ids: Vec::new(),
                prefill_ms: 0.0,
                decode_ms: 0.0,
            })
            .collect();
        let mut cur: Vec<Option<u32>> = vec![None; b];
        let spec = SampleSpec::default();

        let t_pf = Instant::now();
        for sid in 0..b {
            self.batch_reset_slot(sid)?;
        }
        let pf_items: Vec<(usize, &[u32], bool, SampleSpec, u64)> = reqs
            .iter()
            .enumerate()
            .map(|(sid, &(p, _, _))| (sid, p, true, spec, 0))
            .collect();
        let first_toks = self.batch_prefill_packed_sampled(&pf_items)?;
        let pf_ms = t_pf.elapsed().as_secs_f64() * 1000.0;

        for (sid, opt) in first_toks.into_iter().enumerate() {
            results[sid].prefill_ms = pf_ms;
            let (_, max_new, stops) = reqs[sid];
            if let Some(st) = opt {
                let tid = st.token_id;
                if max_new > 0 && tid != self.cfg.eos_token_id && !stops.contains(&tid) {
                    results[sid].token_ids.push(tid);
                    if results[sid].token_ids.len() < max_new {
                        cur[sid] = Some(tid);
                    }
                }
            }
        }

        let t_dec = Instant::now();
        loop {
            let mut sids = Vec::new();
            let mut toks = Vec::new();
            let mut specs = Vec::new();
            let mut sidxs = Vec::new();
            for sid in 0..b {
                if let Some(t) = cur[sid] {
                    sids.push(sid);
                    toks.push(t);
                    specs.push(spec);
                    sidxs.push(results[sid].token_ids.len() as u64);
                }
            }
            if sids.is_empty() {
                break;
            }
            let step_out = self.batch_step_sampled(&sids, &toks, &specs, &sidxs)?;
            for (bi, &sid) in sids.iter().enumerate() {
                let tid = step_out[bi].token_id;
                let (_, max_new, stops) = reqs[sid];
                if tid == self.cfg.eos_token_id || stops.contains(&tid) {
                    cur[sid] = None;
                } else {
                    results[sid].token_ids.push(tid);
                    if results[sid].token_ids.len() >= max_new {
                        cur[sid] = None;
                    } else {
                        cur[sid] = Some(tid);
                    }
                }
            }
        }
        let dec_ms = t_dec.elapsed().as_secs_f64() * 1000.0;
        for r in &mut results {
            r.decode_ms = dec_ms;
        }
        for sid in 0..b {
            self.batch_free_slot(sid);
        }
        Ok((results, t_wall.elapsed().as_secs_f64() * 1000.0))
    }

    /// Standalone GPU micro-test verifying CPU-vs-GPU 0-ULP parity of `ptx_dsv41_mxfp4` kernels!
    pub fn run_ptx_kernel_self_test(nv: &CocoonNvBackend) -> Result<String, BackendError> {
        use cocoon_format::dsv41_mxfp4::{
            dequant_fp4_b16_e4m3, fp8_b32_ue8m0_gemm_cpu, mxfp4_b32_ue8m0_gemm_cpu,
            quant_act_fp8_b32_ue8m0, quant_fp4_b16_e4m3,
        };
        let stream = nv.drv.create_stream()?;

        let k = 128usize;
        let n = 32usize;
        let m_big = 64usize;
        let mut x_h = vec![0.0f32; m_big * k];
        for i in 0..x_h.len() {
            x_h[i] = (((i * 37 + 11) % 97) as f32 - 48.0) * 0.03125;
        }
        let mut w_fp8 = vec![0u8; n * k];
        for i in 0..w_fp8.len() {
            w_fp8[i] = match (i * 13 + 5) % 6 {
                0 => 0x38,
                1 => 0xB8,
                2 => 0x3C,
                3 => 0x30,
                4 => 0x40,
                _ => 0x00,
            };
        }
        let ws_fp8 = vec![127u8; (n / 32) * (k / 32)];
        let mut w_fp4 = vec![0u8; n * (k / 2)];
        for i in 0..w_fp4.len() {
            let lo = ((i * 7 + 1) % 15) as u8;
            let hi = ((i * 11 + 3) % 15) as u8;
            w_fp4[i] = lo | (hi << 4);
        }
        let ws_fp4 = vec![127u8; n * (k / 32)];

        let (aq0_cpu, as0_cpu) = quant_act_fp8_b32_ue8m0(&x_h[..k], 1, k);
        let mut y_fp8_cpu = vec![0.0f32; n];
        fp8_b32_ue8m0_gemm_cpu(&aq0_cpu, &as0_cpu, &w_fp8, &ws_fp8, 1, n, k, &mut y_fp8_cpu);
        let mut y_fp4_cpu = vec![0.0f32; n];
        mxfp4_b32_ue8m0_gemm_cpu(&aq0_cpu, &as0_cpu, &w_fp4, &ws_fp4, 1, n, k, &mut y_fp4_cpu);

        let d_x = nv.drv.upload(&x_h)?;
        let d_aq = nv.drv.alloc(m_big * k)?;
        let d_as = nv.drv.alloc(m_big * (k / 32))?;
        let d_wf8 = nv.drv.upload(&w_fp8)?;
        let d_ws8 = nv.drv.upload(&ws_fp8)?;
        let d_wf4 = nv.drv.upload(&w_fp4)?;
        let d_ws4 = nv.drv.upload(&ws_fp4)?;
        let d_out1 = nv.drv.alloc(n * 4)?;
        let d_out64 = nv.drv.alloc(m_big * n * 4)?;

        nv.launch_dsv41_mxfp4_quant_act_b32(d_x, d_aq, d_as, m_big as u32, k as u32, stream)?;
        nv.drv.sync_stream(stream)?;
        let mut aq_gpu = vec![0u8; k];
        let mut as_gpu = vec![0u8; k / 32];
        nv.drv.download(d_aq, &mut aq_gpu)?;
        nv.drv.download(d_as, &mut as_gpu)?;
        if aq_gpu != aq0_cpu || as_gpu != as0_cpu {
            return Err(BackendError::Device("quant_act_b32 CPU vs GPU mismatch!".into()));
        }

        nv.launch_dsv41_fp8_b32_gemm(d_aq, d_as, d_wf8, d_ws8, d_out1, 1, n as u32, k as u32, stream)?;
        nv.launch_dsv41_fp8_b32_gemm(d_aq, d_as, d_wf8, d_ws8, d_out64, m_big as u32, n as u32, k as u32, stream)?;
        nv.drv.sync_stream(stream)?;
        let mut y1 = vec![0.0f32; n];
        let mut y64 = vec![0.0f32; m_big * n];
        nv.drv.download(d_out1, &mut y1)?;
        nv.drv.download(d_out64, &mut y64)?;
        let mut fp8_max_cpu_err = 0.0f32;
        let mut fp8_m_ulp = 0u32;
        for j in 0..n {
            fp8_max_cpu_err = fp8_max_cpu_err.max((y1[j] - y_fp8_cpu[j]).abs());
            fp8_m_ulp = fp8_m_ulp.max(y1[j].to_bits().abs_diff(y64[j].to_bits()));
        }

        nv.launch_dsv41_mxfp4_b32_gemm(d_aq, d_as, d_wf4, d_ws4, d_out1, 1, n as u32, k as u32, stream)?;
        nv.launch_dsv41_mxfp4_b32_gemm(d_aq, d_as, d_wf4, d_ws4, d_out64, m_big as u32, n as u32, k as u32, stream)?;
        nv.drv.sync_stream(stream)?;
        nv.drv.download(d_out1, &mut y1)?;
        nv.drv.download(d_out64, &mut y64)?;
        let mut fp4_max_cpu_err = 0.0f32;
        let mut fp4_m_ulp = 0u32;
        for j in 0..n {
            fp4_max_cpu_err = fp4_max_cpu_err.max((y1[j] - y_fp4_cpu[j]).abs());
            fp4_m_ulp = fp4_m_ulp.max(y1[j].to_bits().abs_diff(y64[j].to_bits()));
        }

        let lat_cpu: Vec<f32> = (0..512).map(|i| ((i as f32) * 0.07).sin() * 2.5).collect();
        let (pk_cpu, sc_cpu) = quant_fp4_b16_e4m3(&lat_cpu);
        let mut unp_cpu = vec![0.0f32; 512];
        dequant_fp4_b16_e4m3(&pk_cpu, &sc_cpu, &mut unp_cpu);
        let d_lat = nv.drv.upload(&lat_cpu)?;
        let d_pk = nv.drv.alloc(256)?;
        let d_sc = nv.drv.alloc(32)?;
        let d_unp = nv.drv.alloc(512 * 4)?;
        let desc = [Dsv41Fp4GatherDesc {
            d_pk_base: d_pk,
            d_sc_base: d_sc,
            d_c_idx: 0,
            n_comp: 1,
            _pad: 0,
        }];
        let d_desc = nv.drv.upload(&desc)?;
        nv.launch_dsv41_mxfp4_fp4_pack_b16(d_lat, d_pk, d_sc, 1, 512, stream)?;
        nv.launch_dsv41_fp4_gather_unpack_multislot_b16(d_desc, d_unp, 1, 1, 1, stream)?;
        nv.drv.sync_stream(stream)?;
        let mut unp_gpu = vec![0.0f32; 512];
        nv.drv.download(d_unp, &mut unp_gpu)?;
        let mut kv_ulp = 0u32;
        for j in 0..512 {
            kv_ulp = kv_ulp.max(unp_gpu[j].to_bits().abs_diff(unp_cpu[j].to_bits()));
        }

        for p in [d_x, d_aq, d_as, d_wf8, d_ws8, d_wf4, d_ws4, d_out1, d_out64, d_lat, d_pk, d_sc, d_unp, d_desc] {
            nv.drv.free(p);
        }
        nv.drv.destroy_stream(stream);

        let report = format!(
            "PTX SELF-TEST PASS | quant_act=EXACT | fp8_gemm: cpu_err={fp8_max_cpu_err:.2e}, M1_vs_M64_ulp={fp8_m_ulp} | mxfp4_gemm: cpu_err={fp4_max_cpu_err:.2e}, M1_vs_M64_ulp={fp4_m_ulp} | fp4_kv_gather_unpack_ulp={kv_ulp}"
        );
        if fp8_max_cpu_err > 1e-4 || fp4_max_cpu_err > 1e-4 || fp8_m_ulp != 0 || fp4_m_ulp != 0 || kv_ulp != 0 {
            return Err(BackendError::Device(format!("PTX SELF-TEST FAILED: {report}")));
        }
        Ok(report)
    }
}

impl Drop for DeepSeekV41Mxfp4Engine {
    fn drop(&mut self) {
        let _ = self.nv.drv.sync_stream(self.stream);
        let _ = self.nv.drv.sync_stream(self.comm_stream);
        if let Some(ref tb) = self.tbo_bufs {
            let _ = self.nv.drv.sync_stream(tb.comm_stream_b);
        }
        for (_, set) in self.layer_graphs.drain() {
            for exec in set
                .pre
                .into_iter()
                .chain(set.post.into_iter())
                .chain(set.post_tp_a.into_iter())
                .chain(set.post_tp_b.into_iter())
                .flatten()
            {
                self.nv.drv.destroy_graph_exec(exec);
            }
        }
        for (_, vec) in self.moe_a2a_graphs.drain() {
            for exec in vec.into_iter().flatten() {
                self.nv.drv.destroy_graph_exec(exec);
            }
        }
        for (_, exec) in self.dspark_markov_graphs.drain() {
            self.nv.drv.destroy_graph_exec(exec);
        }
        self.ep_pool = None;
        self.gpu_sampler.free(&self.nv);
        if let Some(ref mut ds) = self.dspark {
            ds.experts.free_all(&self.nv.drv);
        }
        self.rank0_experts.free_all(&self.nv.drv);
        self.snap_arena.free_all(&self.nv.drv);
        self.kv_arena.free_all(&self.nv.drv);
        self.dense_arena.free_all(&self.nv.drv);
        if let Some(tb) = self.tbo_bufs.take() {
            self.nv.drv.destroy_event(tb.ev_b_rx_ready);
            self.nv.drv.destroy_event(tb.ev_b_act_ready);
            self.nv.drv.destroy_stream(tb.comm_stream_b);
        }
        self.nv.drv.destroy_event(self.ev_rx_ready);
        self.nv.drv.destroy_event(self.ev_act_ready);
        self.nv.drv.destroy_stream(self.comm_stream);
        self.nv.drv.destroy_stream(self.stream);
    }
}

#[cfg(test)]
mod wave7_tests {
    use super::*;

    #[test]
    fn wave7_ring_safe_prefill_512tok_chunk_invariance_0ulp_on_gpu() {
        // Real GPU verification on local RTX 5070 (Lean 4 Theorem 40):
        // Feeds `512` positions (`2x DSV41_RING_SIZE`, sliding_window = 128) through
        // `kv_ring_scatter_multislot` + `mqa_sparse_attn_tc_multislot` using chunk sizes
        // `take = 1`, `take = 32`, and `take = 128` (= `DSV41_RING_SIZE - 128`) and proves
        // EXACT `0-ULP` bit-identity across ALL 512 positions!
        let nv = match CocoonNvBackend::init(0) {
            Ok(b) => b,
            Err(_) => return,
        };
        let stream = nv.drv.create_stream().unwrap();
        let seq = 512usize;
        let nh = 16usize;
        let hd = 512usize;
        let sw = 128usize;

        let q_all: Vec<f32> = (0..seq * nh * hd)
            .map(|i| (((i * 17 + 5) % 41) as f32 - 20.0) * 0.015)
            .collect();
        let kv_all: Vec<f32> = (0..seq * hd)
            .map(|i| (((i * 23 + 11) % 37) as f32 - 18.0) * 0.02)
            .collect();
        let sink: Vec<f32> = (0..nh).map(|h| -1.5 + (h as f32) * 0.1).collect();
        let (cos_h, sin_h) = build_rope_tables(64, seq + 16, 0, 10000.0, 1.0, 32.0, 1.0);
        let iota: Vec<i32> = (0..16).collect();

        let d_q_all = nv.drv.upload(&q_all).unwrap();
        let d_kv_all = nv.drv.upload(&kv_all).unwrap();
        let d_sink = nv.drv.upload(&sink).unwrap();
        let d_cos = nv.drv.upload(&cos_h).unwrap();
        let d_sin = nv.drv.upload(&sin_h).unwrap();
        let d_iota = nv.drv.upload(&iota).unwrap();
        let d_ring = nv.drv.alloc(DSV41_RING_SIZE * hd * 4).unwrap();
        let d_out = nv.drv.alloc(seq * nh * hd * 4).unwrap();
        let d_desc = nv.drv.alloc(seq * std::mem::size_of::<Dsv41BatchSlotDesc>()).unwrap();

        let run_chunked = |chunk: usize| -> Vec<f32> {
            let zeros = vec![0.0f32; DSV41_RING_SIZE * hd];
            nv.drv.upload_into(d_ring, &zeros).unwrap();
            let mut off = 0usize;
            while off < seq {
                let take = (seq - off).min(chunk);
                let descs: Vec<Dsv41BatchSlotDesc> = (0..take)
                    .map(|i| {
                        let pos = off + i;
                        Dsv41BatchSlotDesc {
                            d_ring_kv: d_ring,
                            d_comp_kv: 0,
                            d_c_idx: d_iota,
                            pos: pos as u32,
                            w_lo: (pos + 1).saturating_sub(sw) as u32,
                            w_hi: (pos + 1) as u32,
                            n_comp: 0,
                            d_comp_sc: 0,
                        }
                    })
                    .collect();
                nv.drv.upload_into_stream(d_desc, &descs, stream).unwrap();
                let d_kv_c = d_kv_all + (off * hd * 4) as u64;
                let d_q_c = d_q_all + (off * nh * hd * 4) as u64;
                let d_o_c = d_out + (off * nh * hd * 4) as u64;
                nv.launch_dsv41_kv_ring_scatter_multislot(
                    d_kv_c, d_desc, hd as u32, DSV41_RING_SIZE as u32, take as u32, stream,
                )
                .unwrap();
                nv.launch_dsv41_mqa_attn_tc_multislot_mxfp4(
                    d_q_c, d_desc, d_sink, d_o_c, DSV41_RING_SIZE as u32, nh as u32, d_cos, d_sin, take as u32, stream,
                )
                .unwrap();
                off += take;
            }
            nv.drv.sync_stream(stream).unwrap();
            let mut out = vec![0.0f32; seq * nh * hd];
            nv.drv.download(d_out, &mut out).unwrap();
            out
        };

        let ref_1 = run_chunked(1);
        for chunk in [32usize, 64, 128] {
            let got = run_chunked(chunk);
            let ulp = ref_1
                .iter()
                .zip(got.iter())
                .map(|(a, b)| a.to_bits().abs_diff(b.to_bits()))
                .max()
                .unwrap();
            assert_eq!(ulp, 0, "Ring-safe chunk={chunk} vs chunk=1 ULP mismatch ({ulp})!");
        }
        // Contrast: prove that the OLD unsafe `chunk = 256` WOULD corrupt positions `[128..256)`!
        let bad_256 = run_chunked(256);
        let bad_ulp = ref_1
            .iter()
            .zip(bad_256.iter())
            .map(|(a, b)| a.to_bits().abs_diff(b.to_bits()))
            .max()
            .unwrap();
        assert!(bad_ulp > 0, "Expected unsafe chunk=256 to prove ring overwrite collision!");
        println!(
            "Wave-7 Ring-Safe 512-tok GPU Parity: chunk=1 vs 32/64/128 = 0-ULP EXACT (vs unsafe chunk=256 max_ulp={bad_ulp})!"
        );

        for p in [d_q_all, d_kv_all, d_sink, d_cos, d_sin, d_iota, d_ring, d_out, d_desc] {
            nv.drv.free(p);
        }
        nv.drv.destroy_stream(stream);
    }
}
