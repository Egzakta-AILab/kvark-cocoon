//! Multi-GPU Fabric & Canonical `0-ULP` Collectives for `ShardedBlockEngine` (`B6b+`).
//!
//! Formally verified in `proofs/block_engine_b6b_ergo_sharded_safety.lean`:
//! - `T_8` Canonical Split-K Balanced Binary Tree (`G=1 == G=2 == G=4 == G=8`, `0-ULP`)
//! - Latent/Hidden-Space `LatentRoutedMoeExecutor` (`E <= 1024, K <= 32, W <= 8`, canonical
//!   `(score desc, logical_eid asc)` Phase-2 reduction, anti-correlated EPLB snake placement)
//! - Exact ECC VRAM placement presets (`8x RTX PRO 6000` `2xTP4+DP2+EP8`, `8x H200` `TP8+EP8`).

use crate::blocks::tp_nvlink::TpInterconnectMode;
use cocoon_core::BackendError;
use cocoon_nv::driver::{CuDevicePtr, CuStream};
use cocoon_nv::CocoonNvBackend;

/// Multi-GPU sharding topology for `ShardedBlockEngine`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ShardedPlan {
    pub world_size: usize,
    pub tp_size: usize,
    pub ep_size: usize,
    pub dp_size: usize,
    pub vocab_parallel: bool,
    pub interconnect: TpInterconnectMode,
    pub topology_emulated: bool,
    pub ecc_vram_limit_mib_per_gpu: usize,
}

impl ShardedPlan {
    pub fn single_gpu(ecc_vram_limit_mib: usize) -> Self {
        Self {
            world_size: 1,
            tp_size: 1,
            ep_size: 1,
            dp_size: 1,
            vocab_parallel: false,
            interconnect: TpInterconnectMode::PcieArena,
            topology_emulated: false,
            ecc_vram_limit_mib_per_gpu: ecc_vram_limit_mib,
        }
    }

    /// `8x RTX PRO 6000 WS` (`92.5 GiB/GPU` ECC, 0 NVLink): intra-socket `TP4` + `DP2` + `EP8`
    /// with 8-way Vocab-Parallel `embed` & `lm_head`.
    pub fn pro6000_2xtp4_dp2_ep8() -> Self {
        Self {
            world_size: 8,
            tp_size: 4,
            ep_size: 8,
            dp_size: 2,
            vocab_parallel: true,
            interconnect: TpInterconnectMode::PcieArena,
            topology_emulated: false,
            ecc_vram_limit_mib_per_gpu: 92 * 1024 + 512,
        }
    }

    /// `8x H200 SXM/NVL` (`138.0 GiB/GPU` ECC): `TP8 + EP8` + 8-way Vocab-Parallel.
    pub fn h200_tp8_ep8() -> Self {
        Self {
            world_size: 8,
            tp_size: 8,
            ep_size: 8,
            dp_size: 1,
            vocab_parallel: true,
            interconnect: TpInterconnectMode::NvLinkP2p,
            topology_emulated: false,
            ecc_vram_limit_mib_per_gpu: 138 * 1024,
        }
    }

    /// Single-GPU multi-rank correctness emulation (`topology_emulated = true`; never for perf claims).
    pub fn emulated(world_size: usize) -> Result<Self, BackendError> {
        if !matches!(world_size, 1 | 2 | 4 | 8) {
            return Err(BackendError::Shape(format!(
                "ShardedPlan world_size must be in {{1, 2, 4, 8}}, got {world_size}"
            )));
        }
        Ok(Self {
            world_size,
            tp_size: world_size,
            ep_size: world_size,
            dp_size: 1,
            vocab_parallel: world_size > 1,
            interconnect: TpInterconnectMode::EmulatedSingleGpu,
            topology_emulated: world_size > 1,
            ecc_vram_limit_mib_per_gpu: 8 * 1024,
        })
    }

    pub fn validate(&self) -> Result<(), BackendError> {
        if !matches!(self.world_size, 1 | 2 | 4 | 8)
            || !matches!(self.tp_size, 1 | 2 | 4 | 8)
            || !matches!(self.ep_size, 1 | 2 | 4 | 8)
            || self.dp_size == 0
        {
            return Err(BackendError::Shape(format!("invalid ShardedPlan dimensions: {self:?}")));
        }
        if self.tp_size * self.dp_size != self.world_size {
            return Err(BackendError::Shape(format!(
                "ShardedPlan requires tp_size ({}) * dp_size ({}) == world_size ({})",
                self.tp_size, self.dp_size, self.world_size
            )));
        }
        if self.ep_size > self.world_size {
            return Err(BackendError::Shape(format!(
                "ShardedPlan ep_size ({}) > world_size ({})",
                self.ep_size, self.world_size
            )));
        }
        Ok(())
    }

    /// Exact number of `T_8` canonical K-chunks per TP rank (`8 / tp_size`).
    #[inline]
    pub fn local_t8_chunks(&self) -> u32 {
        (8 / self.tp_size) as u32
    }
}

/// `T_8` Canonical Split-K BF16 Linear Collective (`G=1 == G=2 == G=4 == G=8`, `0-ULP`).
pub struct T8SplitKCollective;

impl T8SplitKCollective {
    /// Emulated single-GPU `G`-way `T_8` Split-K row-parallel BF16 GEMM (`Y = X * W^T`),
    /// proving exact bitwise `0-ULP` equivalence across `tp_size in {1, 2, 4, 8}`.
    /// `x_full`: `[M, K]` F32, `w_full_bf16`: `[N, K]` BF16 (`u16`).
    pub fn run_emulated_bf16_gpu(
        nv: &CocoonNvBackend,
        x_full: &[f32],
        w_full_bf16: &[u16],
        m: usize,
        n: usize,
        k_total: usize,
        tp_size: usize,
        stream: CuStream,
    ) -> Result<Vec<f32>, BackendError> {
        if !matches!(tp_size, 1 | 2 | 4 | 8) || !k_total.is_multiple_of(8) {
            return Err(BackendError::Shape(format!(
                "T8SplitKCollective requires tp_size in {{1,2,4,8}} and k_total%8==0 (got tp={tp_size}, k={k_total})"
            )));
        }
        if x_full.len() != m * k_total || w_full_bf16.len() != n * k_total {
            return Err(BackendError::Shape("T8SplitKCollective input shape mismatch".into()));
        }
        let chunks_per_rank = 8 / tp_size;
        let k_local = k_total / tp_size;
        let mut rank_slabs = vec![0.0f32; tp_size * m * n];
        for rank in 0..tp_size {
            let mut x_loc = vec![0.0f32; m * k_local];
            for row in 0..m {
                x_loc[row * k_local..(row + 1) * k_local]
                    .copy_from_slice(&x_full[row * k_total + rank * k_local..row * k_total + (rank + 1) * k_local]);
            }
            let mut w_loc = vec![0u16; n * k_local];
            for col in 0..n {
                w_loc[col * k_local..(col + 1) * k_local]
                    .copy_from_slice(&w_full_bf16[col * k_total + rank * k_local..col * k_total + (rank + 1) * k_local]);
            }
            let d_x = nv.drv.upload(&x_loc)?;
            let d_w = nv.drv.upload(&w_loc)?;
            let d_part = nv.drv.upload(&vec![0.0f32; chunks_per_rank * m * n])?;
            let d_out = nv.drv.upload(&vec![0.0f32; m * n])?;
            let ok1 = nv.launch_blocks_t8_splitk_bf16_gemm(
                d_x,
                d_w,
                d_part,
                m as u32,
                n as u32,
                k_local as u32,
                k_total as u32,
                (rank * chunks_per_rank) as u32,
                chunks_per_rank as u32,
                stream,
            )?;
            let ok2 = ok1 && nv.launch_blocks_t8_reduce_tree(
                d_part,
                d_out,
                (m * n) as u32,
                chunks_per_rank as u32,
                stream,
            )?;
            if ok2 {
                nv.drv.sync_stream(stream)?;
                nv.drv.download(d_out, &mut rank_slabs[rank * m * n..(rank + 1) * m * n])?;
            }
            for p in [d_x, d_w, d_part, d_out] {
                nv.drv.free(p);
            }
            if !ok2 {
                return Err(BackendError::Device("T_8 Split-K PTX kernel unavailable".into()));
            }
        }
        let d_all = nv.drv.upload(&rank_slabs)?;
        let d_fin = nv.drv.upload(&vec![0.0f32; m * n])?;
        let ok = nv.launch_blocks_t8_reduce_tree(d_all, d_fin, (m * n) as u32, tp_size as u32, stream)?;
        let mut out = vec![0.0f32; m * n];
        if ok {
            nv.drv.sync_stream(stream)?;
            nv.drv.download(d_fin, &mut out)?;
        }
        nv.drv.free(d_all);
        nv.drv.free(d_fin);
        if !ok {
            return Err(BackendError::Device("T_8 reduce tree PTX kernel unavailable".into()));
        }
        Ok(out)
    }

    /// Execute `T_8` local chunks on GPU device pointers owned by `rank` (for live multi-GPU runtime).
    #[allow(clippy::too_many_arguments)]
    pub fn launch_rank_local_bf16(
        nv: &CocoonNvBackend,
        d_x_local: CuDevicePtr,
        d_w_local_bf16: CuDevicePtr,
        d_partials: CuDevicePtr,
        d_rank_out: CuDevicePtr,
        m: u32,
        n: u32,
        k_local: u32,
        k_total: u32,
        rank: u32,
        tp_size: u32,
        stream: CuStream,
    ) -> Result<(), BackendError> {
        let chunks = 8 / tp_size;
        if !nv.launch_blocks_t8_splitk_bf16_gemm(
            d_x_local,
            d_w_local_bf16,
            d_partials,
            m,
            n,
            k_local,
            k_total,
            rank * chunks,
            chunks,
            stream,
        )? {
            return Err(BackendError::Device("blocks_t8_splitk_bf16_gemm unavailable".into()));
        }
        if !nv.launch_blocks_t8_reduce_tree(d_partials, d_rank_out, m * n, chunks, stream)? {
            return Err(BackendError::Device("blocks_t8_reduce_tree unavailable".into()));
        }
        Ok(())
    }
}

/// Anti-correlated snake / EPLB Expert Parallelism dispatcher (`E <= 1024, K <= 32, W <= 8`).
/// Intercepts MoE routing in hidden or latent space and guarantees canonical ascending-slot
/// (`(score desc, logical_eid asc)`) Phase-2 reduction -> `0-ULP` `G=1 == G=2 == G=4 == G=8`.
#[derive(Debug, Clone)]
pub struct LatentRoutedMoeExecutor {
    pub num_experts: usize,
    pub top_k: usize,
    pub ep_size: usize,
    /// Maps logical expert id `0..num_experts` -> owning EP rank `0..ep_size`.
    pub expert_to_rank: Vec<usize>,
}

impl LatentRoutedMoeExecutor {
    /// Construct an anti-correlated snake/modulo expert partition across `ep_size` ranks
    /// (avoids cross-GPU co-activation straggler skew; Council Finding #5).
    pub fn new_snake(num_experts: usize, top_k: usize, ep_size: usize) -> Result<Self, BackendError> {
        if num_experts == 0 || num_experts > 1024 || top_k == 0 || top_k > 32 || top_k > num_experts {
            return Err(BackendError::Shape(format!(
                "LatentRoutedMoeExecutor out of bounds: E={num_experts}, K={top_k}"
            )));
        }
        if !matches!(ep_size, 1 | 2 | 4 | 8) || !num_experts.is_multiple_of(ep_size) {
            return Err(BackendError::Shape(format!(
                "LatentRoutedMoeExecutor requires ep_size in {{1,2,4,8}} dividing E={num_experts} (got {ep_size})"
            )));
        }
        // Snake pattern: stripe `s = e / ep_size`; even stripes forward, odd stripes reversed
        let mut expert_to_rank = vec![0usize; num_experts];
        for (e, slot) in expert_to_rank.iter_mut().enumerate() {
            let stripe = e / ep_size;
            let pos = e % ep_size;
            *slot = if (stripe & 1) == 0 { pos } else { ep_size - 1 - pos };
        }
        Ok(Self {
            num_experts,
            top_k,
            ep_size,
            expert_to_rank,
        })
    }

    #[inline]
    pub fn owner_rank(&self, logical_eid: usize) -> usize {
        self.expert_to_rank[logical_eid]
    }

    /// Dispatch `(tok, slot)` routes to their owning EP rank, invoke `eval_expert_fn(rank, tok, eid)`,
    /// and combine in strict canonical slot order `0..top_k` using exact GPU `weighted_reduce_k`.
    /// Because each `(tok, slot)` output is produced by its unique owning rank independently of `ep_size`
    /// and combined in identical ascending slot order, results are `0-ULP` bitwise identical across
    /// `ep_size in {1, 2, 4, 8}`!
    pub fn combine_canonical_gpu(
        &self,
        nv: &CocoonNvBackend,
        rank_slot_outputs: &[f32], // [M * K * H] populated per-slot by each owning EP rank
        ewts: &[f32],              // [M * K]
        shared: Option<&[f32]>,    // optional [M * H]
        m: usize,
        h: usize,
        stream: CuStream,
    ) -> Result<Vec<f32>, BackendError> {
        let d_exp = nv.drv.upload(rank_slot_outputs)?;
        let d_w = nv.drv.upload(ewts)?;
        let d_sh = if let Some(s) = shared {
            nv.drv.upload(s)?
        } else {
            nv.drv.upload(&[0.0f32; 1])?
        };
        let d_out = nv.drv.upload(&vec![0.0f32; m * h])?;
        let ok = nv.launch_blocks_ergo_weighted_reduce_k(
            d_exp,
            d_w,
            d_sh,
            d_out,
            m as u32,
            h as u32,
            self.top_k as u32,
            shared.is_some(),
            stream,
        )?;
        let mut out = vec![0.0f32; m * h];
        if ok {
            nv.drv.sync_stream(stream)?;
            nv.drv.download(d_out, &mut out)?;
        }
        for p in [d_exp, d_w, d_sh, d_out] {
            nv.drv.free(p);
        }
        if !ok {
            return Err(BackendError::Device("blocks_ergo_weighted_reduce_k unavailable".into()));
        }
        Ok(out)
    }
}
