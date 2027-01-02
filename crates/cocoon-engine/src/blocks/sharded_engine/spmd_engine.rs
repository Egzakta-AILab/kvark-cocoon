//! Stage 5.0 — Production 8-Rank SPMD `ShardedBlockEngine` Orchestrator.
//!
//! Unites all three multi-GPU primitives formally verified in
//! `proofs/sharded_block_engine_spmd_safety.lean` and
//! `proofs/block_engine_b6b_ergo_sharded_safety.lean`:
//! 1. **`T_8` Canonical Split-K Tensor Parallelism** (`T8SplitKCollective`):
//!    `G = 1 == G = 2 == G = 4 == G = 8` (`0-ULP` IEEE-754 float32 balanced binary tree).
//! 2. **Anti-Correlated Snake Expert Parallelism** (`LatentRoutedMoeExecutor`):
//!    Each rank owns strictly `E / ep_size` local experts (`snakeOwner(ep, e) == rank`),
//!    combining active top-K outputs in canonical `(score desc, logical_eid asc)` order (`0-ULP`).
//! 3. **8-Way Vocab-Parallel `embed_tokens` & `lm_head`** (`VocabParallelShard`):
//!    Each rank stores strictly `V / world_size` rows (zero full-vocab duplication) and
//!    synchronizes at most `world_size * 8 <= 64` bytes per decode step with deterministic
//!    lowest-ID argmax tie-breaking.
//! 4. **Frontier Architecture Presets & Hardware ECC Validation:**
//!    - `Amazon-FMR/Ergo 1.1T` (`8x RTX PRO 6000` `2xTP4+DP2+EP8` & `8x H200` `TP8+EP8`)
//!    - `zai-org/GLM-5.4` (`78 -> 106` Loop Transformer with cycle damping gates)
//!    - `moonshotai/Kimi-K3.1-Pro 2.8T` (`T1 Exact-Tiered NUMA Cartridge v2` &
//!      `T2 All-VRAM KKT EXL3 H_128 2.50/2.67 bpw` + KDA-Window `CE0` prefetch hooks).
//!
//! Zero external crates. Zero NCCL. Works on both NVLink P2P (`TpInterconnectMode::NvLinkP2p`),
//! PCIe zero-copy (`TpInterconnectMode::PcieArena`), and single-GPU multi-rank verification
//! (`TpInterconnectMode::EmulatedSingleGpu`, `topology_emulated = true`).

use super::fabric::{LatentRoutedMoeExecutor, ShardedPlan, T8SplitKCollective};
use super::kimi_profiles::{
    build_kda_window_prefetch_schedule, KdaPrefetchWindow, KimiKktExl3H128Plan,
    KimiNumaCartridgeV2Plan,
};
use super::vocab_tp::VocabParallelShard;
use super::ShardedVramEstimate;
use crate::blocks::tp_nvlink::TpInterconnectMode;
use crate::model_spec::LayerMixerKind;
use cocoon_core::BackendError;
use cocoon_nv::driver::CuStream;
use cocoon_nv::CocoonNvBackend;

/// Supported Council frontier architectures for 8-rank SPMD deployment.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SpmdFrontierModel {
    Ergo1100B,
    Glm54Loop,
    KimiK31Pro2800B,
}

/// Hardware deployment target for frontier ECC budget & collective validation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SpmdHardwareTarget {
    Pro6000Ws8x,
    H2008x,
    EmulatedSingleGpu { world_size: usize },
}

/// Validated SPMD deployment manifest combining topology, ECC VRAM check, and prefetch schedule.
#[derive(Debug, Clone)]
pub struct SpmdDeploymentManifest {
    pub model: SpmdFrontierModel,
    pub hardware: SpmdHardwareTarget,
    pub plan: ShardedPlan,
    pub vram_estimate: ShardedVramEstimate,
    pub vocab_sync_bytes_per_step: usize,
    pub kda_prefetch_windows: Vec<KdaPrefetchWindow>,
    pub profile_label: &'static str,
}

impl SpmdDeploymentManifest {
    /// Build and validate a canonical frontier 8-rank SPMD manifest against Lean 4 ECC limits.
    pub fn build(
        model: SpmdFrontierModel,
        hardware: SpmdHardwareTarget,
    ) -> Result<Self, BackendError> {
        let plan = match hardware {
            SpmdHardwareTarget::Pro6000Ws8x => ShardedPlan::pro6000_2xtp4_dp2_ep8(),
            SpmdHardwareTarget::H2008x => ShardedPlan::h200_tp8_ep8(),
            SpmdHardwareTarget::EmulatedSingleGpu { world_size } => ShardedPlan::emulated(world_size)?,
        };
        plan.validate()?;

        let (vram_estimate, profile_label, kda_prefetch_windows) = match (model, hardware) {
            (SpmdFrontierModel::Ergo1100B, SpmdHardwareTarget::Pro6000Ws8x) => (
                ShardedVramEstimate::compute(&plan, 565_248, 16_384, 8_192, 8_192)?,
                "Ergo-1.1T 8x PRO 6000 (2xTP4+DP2+EP8, Vocab-TP8, 0 NVLink)",
                Vec::new(),
            ),
            (SpmdFrontierModel::Ergo1100B, SpmdHardwareTarget::H2008x) => (
                ShardedVramEstimate::compute(&plan, 565_248, 16_384, 8_192, 12_288)?,
                "Ergo-1.1T 8x H200 (TP8+EP8, Vocab-TP8, NVSwitch)",
                Vec::new(),
            ),
            (SpmdFrontierModel::Glm54Loop, SpmdHardwareTarget::Pro6000Ws8x) => (
                ShardedVramEstimate::compute(&plan, 464_000, 24_576, 6_144, 12_288)?,
                "GLM-5.4 Loop 78->106 8x PRO 6000 (2xTP4+DP2+EP8, 2x Loop-Pin)",
                Vec::new(),
            ),
            (SpmdFrontierModel::Glm54Loop, SpmdHardwareTarget::H2008x) => (
                ShardedVramEstimate::compute(&plan, 464_000, 24_576, 6_144, 16_384)?,
                "GLM-5.4 Loop 78->106 8x H200 (TP8+EP8, Full VRAM)",
                Vec::new(),
            ),
            (SpmdFrontierModel::KimiK31Pro2800B, SpmdHardwareTarget::Pro6000Ws8x) => {
                let t1 = KimiNumaCartridgeV2Plan::pro6000_8x_t1_cartridge_v2();
                t1.validate()?;
                let est = ShardedVramEstimate {
                    routed_mib_per_gpu: t1.hot_mxfp4_vram_mib_per_gpu,
                    non_routed_mib_per_gpu: t1.non_routed_tp8_mib_per_gpu,
                    vocab_mib_per_gpu: 0,
                    runtime_overhead_mib: t1.runtime_kv_mib_per_gpu,
                    total_mib_per_gpu: t1.total_vram_mib_per_gpu,
                    ecc_limit_mib_per_gpu: t1.ecc_limit_mib_per_gpu,
                };
                let mixers = kimi31_canonical_mixers();
                (
                    est,
                    "Kimi-K3.1-Pro 2.8T 8x PRO 6000 (T1 Exact-Tiered NUMA Cartridge v2)",
                    build_kda_window_prefetch_schedule(&mixers),
                )
            }
            (SpmdFrontierModel::KimiK31Pro2800B, SpmdHardwareTarget::H2008x) => {
                let t2 = KimiKktExl3H128Plan::h200_8x_t2_2p50()?;
                let est = ShardedVramEstimate {
                    routed_mib_per_gpu: t2.routed_mib_per_gpu,
                    non_routed_mib_per_gpu: t2.non_routed_tp8_mib_per_gpu,
                    vocab_mib_per_gpu: 0,
                    runtime_overhead_mib: t2.runtime_mib_per_gpu,
                    total_mib_per_gpu: t2.total_mib_per_gpu,
                    ecc_limit_mib_per_gpu: super::kimi_profiles::H200_ECC_MIB_PER_GPU,
                };
                let mixers = kimi31_canonical_mixers();
                (
                    est,
                    "Kimi-K3.1-Pro 2.8T 8x H200 (T2 All-VRAM KKT EXL3 H_128 2.50 bpw + T1 Ready)",
                    build_kda_window_prefetch_schedule(&mixers),
                )
            }
            (_, SpmdHardwareTarget::EmulatedSingleGpu { .. }) => (
                ShardedVramEstimate::compute(&plan, 64, 32, 16, 64)?,
                "Emulated Single-GPU SPMD Correctness Topology (topology_emulated=true)",
                Vec::new(),
            ),
        };

        if !vram_estimate.fits_ecc() {
            return Err(BackendError::Shape(format!(
                "SPMD deployment {} exceeds per-GPU ECC limit ({} > {} MiB)",
                profile_label, vram_estimate.total_mib_per_gpu, vram_estimate.ecc_limit_mib_per_gpu
            )));
        }

        let vocab_sync_bytes_per_step = plan.world_size * 8;
        if vocab_sync_bytes_per_step > 64 {
            return Err(BackendError::Shape(format!(
                "Vocab-parallel argmax sync {} B exceeds 64 B bound",
                vocab_sync_bytes_per_step
            )));
        }

        Ok(Self {
            model,
            hardware,
            plan,
            vram_estimate,
            vocab_sync_bytes_per_step,
            kda_prefetch_windows,
            profile_label,
        })
    }
}

/// Canonical 93-layer `3 KDA + 1 DSA` mixer schedule of `moonshotai/Kimi-K3.1-Pro 2.8T`.
pub fn kimi31_canonical_mixers() -> Vec<LayerMixerKind> {
    (0..93)
        .map(|l| {
            if l == 0 || (l % 4) == 0 {
                LayerMixerKind::LatentMla {
                    kv_lora_rank: 512,
                    qk_nope_head_dim: 128,
                    qk_rope_head_dim: 64,
                    v_head_dim: 128,
                    index_topk: 2048,
                }
            } else {
                LayerMixerKind::KimiDeltaAttention
            }
        })
        .collect()
}

/// Configuration for a multi-layer SPMD transformer executed by `ShardedBlockEngine`.
#[derive(Debug, Clone)]
pub struct SpmdModelConfig {
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub num_physical_layers: usize,
    pub num_experts: usize,
    pub top_k: usize,
    pub moe_inter: usize,
    pub rms_eps: f32,
    /// Optional GLM-5.4 loop expansion (`effective_to_physical[slot] = phys_layer`).
    /// When empty, executes `0..num_physical_layers` linearly.
    pub effective_to_physical: Vec<usize>,
    /// Optional loop cycle damping `(enter_slot, commit_slot, beta)` tuples.
    pub loop_cycles: Vec<(usize, usize, f32)>,
}

impl SpmdModelConfig {
    pub fn validate(&self, plan: &ShardedPlan) -> Result<(), BackendError> {
        plan.validate()?;
        if self.hidden_size == 0 || !self.hidden_size.is_multiple_of(8) {
            return Err(BackendError::Shape(format!(
                "SpmdModelConfig requires hidden_size ({}) > 0 and divisible by 8 for T_8 Split-K",
                self.hidden_size
            )));
        }
        if self.vocab_size == 0 || !self.vocab_size.is_multiple_of(plan.world_size) {
            return Err(BackendError::Shape(format!(
                "SpmdModelConfig requires vocab_size ({}) divisible by world_size ({})",
                self.vocab_size, plan.world_size
            )));
        }
        if self.num_experts == 0 || !self.num_experts.is_multiple_of(plan.ep_size) {
            return Err(BackendError::Shape(format!(
                "SpmdModelConfig requires num_experts ({}) divisible by ep_size ({})",
                self.num_experts, plan.ep_size
            )));
        }
        if self.top_k == 0 || self.top_k > self.num_experts || self.top_k > 32 {
            return Err(BackendError::Shape(format!(
                "SpmdModelConfig invalid top_k={} (E={})",
                self.top_k, self.num_experts
            )));
        }
        if self.moe_inter == 0 || !self.moe_inter.is_multiple_of(8) {
            return Err(BackendError::Shape(format!(
                "SpmdModelConfig requires moe_inter ({}) divisible by 8",
                self.moe_inter
            )));
        }
        Ok(())
    }

    pub fn effective_layers(&self) -> usize {
        if self.effective_to_physical.is_empty() {
            self.num_physical_layers
        } else {
            self.effective_to_physical.len()
        }
    }
}

/// Full unsharded physical layer weights (source used to partition cleanly onto ranks).
#[derive(Debug, Clone)]
pub struct SpmdFullLayerWeights {
    pub attn_norm: Vec<f32>,         // [H]
    pub w_o_bf16: Vec<u16>,          // [H, H] row-parallel T_8 projection
    pub ffn_norm: Vec<f32>,          // [H]
    pub router_w_bf16: Vec<u16>,     // [E, H]
    pub exp_up_bf16: Vec<Vec<u16>>,  // E x [I, H]
    pub exp_down_bf16: Vec<Vec<u16>>,// E x [H, I]
    pub shared_down_bf16: Option<Vec<u16>>, // optional [H, H] shared residual branch
}

/// Unsharded model source partitioned across `world_size` SPMD ranks at load time.
#[derive(Debug, Clone)]
pub struct SpmdFullModelWeights {
    pub embed_f32: Vec<f32>,   // [V, H]
    pub final_norm: Vec<f32>,  // [H]
    pub lm_head_bf16: Vec<u16>,// [V, H]
    pub layers: Vec<SpmdFullLayerWeights>,
}

/// Strictly rank-owned sharded weights for a single layer (zero non-owned expert or TP column copies).
#[derive(Debug, Clone)]
pub struct SpmdLayerRankShard {
    pub attn_norm: Vec<f32>,                // [H]
    /// Local row-parallel `w_o` slice `[H, H / tp_size]` for this TP rank.
    pub w_o_local_bf16: Vec<u16>,
    pub ffn_norm: Vec<f32>,                 // [H]
    pub router_w_bf16: Vec<u16>,            // [E, H] (tiny replicated router)
    /// Strictly owned logical experts (`owner_rank(eid) == ep_rank`): `(logical_eid, up, down)`.
    pub local_experts: Vec<(usize, Vec<u16>, Vec<u16>)>,
    /// Optional local row-parallel shared expert slice `[H, H / tp_size]`.
    pub shared_down_local_bf16: Option<Vec<u16>>,
}

/// Strictly rank-owned sharded model slice for rank `rank in 0..world_size`.
#[derive(Debug, Clone)]
pub struct SpmdRankShard {
    pub rank: usize,
    pub tp_rank: usize,
    pub ep_rank: usize,
    pub vocab_shard: VocabParallelShard,
    /// Strictly `shard_vocab * H` floats (`V / world_size` rows — zero full-vocab duplication).
    pub embed_shard_f32: Vec<f32>,
    /// Strictly `shard_vocab * H` BF16 weights (`V / world_size` rows).
    pub lm_head_shard_bf16: Vec<u16>,
    pub final_norm: Vec<f32>,
    pub layers: Vec<SpmdLayerRankShard>,
}

/// Execution telemetry stamped on every `ShardedBlockEngine` step.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SpmdStepStats {
    pub world_size: usize,
    pub tp_size: usize,
    pub ep_size: usize,
    pub interconnect: TpInterconnectMode,
    pub topology_emulated: bool,
    pub effective_layers_executed: usize,
    pub vocab_argmax_sync_bytes: usize,
    pub t8_chunks_per_rank: u32,
}

/// Production 8-Rank SPMD `ShardedBlockEngine` Coordinator.
///
/// Holds strictly disjoint rank shards (`ranks.len() == plan.world_size`), executes every layer via:
/// - Vocab-parallel embedding lookup (unique owning rank),
/// - `T_8` canonical Split-K row-parallel projections (`blocks_t8_splitk_bf16_gemm` + `blocks_t8_reduce_tree`),
/// - Anti-correlated Snake EP MoE dispatch (`LatentRoutedMoeExecutor`) + canonical GPU weighted combine
///   (`blocks_ergo_weighted_reduce_k`),
/// - Optional GLM-5.4 loop-region damping gates,
/// - 8-way Vocab-Parallel `lm_head` + `<= 64 B` cross-rank deterministic argmax
///   (`blocks_vocab_tp_argmax_local` + `blocks_vocab_tp_argmax_reduce`).
pub struct ShardedBlockEngine {
    pub cfg: SpmdModelConfig,
    pub plan: ShardedPlan,
    pub moe_exec: LatentRoutedMoeExecutor,
    pub ranks: Vec<SpmdRankShard>,
}

#[inline]
fn bf16_to_f32(b: u16) -> f32 {
    f32::from_bits((b as u32) << 16)
}

fn rms_norm_f32(x: &[f32], w: &[f32], eps: f32) -> Vec<f32> {
    let h = w.len();
    let m = x.len() / h;
    let mut out = vec![0.0f32; x.len()];
    for row in 0..m {
        let base = row * h;
        let mut ss = 0.0f64;
        for c in 0..h {
            let v = x[base + c] as f64;
            ss += v * v;
        }
        let inv = (1.0 / ((ss / h as f64) + eps as f64).sqrt()) as f32;
        for c in 0..h {
            out[base + c] = x[base + c] * inv * w[c];
        }
    }
    out
}

fn relu2_f32(v: f32) -> f32 {
    if v > 0.0 {
        v * v
    } else {
        0.0
    }
}

impl ShardedBlockEngine {
    /// Partition full model weights cleanly into `plan.world_size` disjoint SPMD rank shards.
    /// Guarantees:
    /// - Each rank owns strictly `V / world_size` embedding & `lm_head` rows.
    /// - Each rank owns strictly `H / tp_size` input columns of row-parallel `w_o` and `shared_down`.
    /// - Each rank owns strictly `E / ep_size` snake-partitioned experts (`owner_rank(e) == ep_rank`).
    pub fn from_full_weights(
        cfg: SpmdModelConfig,
        plan: ShardedPlan,
        full: &SpmdFullModelWeights,
    ) -> Result<Self, BackendError> {
        cfg.validate(&plan)?;
        let h = cfg.hidden_size;
        let v = cfg.vocab_size;
        if full.embed_f32.len() != v * h
            || full.lm_head_bf16.len() != v * h
            || full.final_norm.len() != h
            || full.layers.len() != cfg.num_physical_layers
        {
            return Err(BackendError::Shape(
                "ShardedBlockEngine::from_full_weights dimension mismatch".into(),
            ));
        }

        let moe_exec = LatentRoutedMoeExecutor::new_snake(cfg.num_experts, cfg.top_k, plan.ep_size)?;
        let k_local = h / plan.tp_size;
        let mut ranks = Vec::with_capacity(plan.world_size);

        for r in 0..plan.world_size {
            let tp_rank = r % plan.tp_size;
            let ep_rank = r % plan.ep_size;
            let vocab_shard = VocabParallelShard::new(v, plan.world_size, r)?;
            let v_off = vocab_shard.vocab_offset;
            let v_len = vocab_shard.shard_vocab;

            let embed_shard_f32 = full.embed_f32[v_off * h..(v_off + v_len) * h].to_vec();
            let lm_head_shard_bf16 = full.lm_head_bf16[v_off * h..(v_off + v_len) * h].to_vec();

            let mut rank_layers = Vec::with_capacity(cfg.num_physical_layers);
            for fl in &full.layers {
                let mut w_o_local_bf16 = vec![0u16; h * k_local];
                for out_r in 0..h {
                    let src_start = out_r * h + tp_rank * k_local;
                    w_o_local_bf16[out_r * k_local..(out_r + 1) * k_local]
                        .copy_from_slice(&fl.w_o_bf16[src_start..src_start + k_local]);
                }

                let shared_down_local_bf16 = fl.shared_down_bf16.as_ref().map(|sd| {
                    let mut loc = vec![0u16; h * k_local];
                    for out_r in 0..h {
                        let src_start = out_r * h + tp_rank * k_local;
                        loc[out_r * k_local..(out_r + 1) * k_local]
                            .copy_from_slice(&sd[src_start..src_start + k_local]);
                    }
                    loc
                });

                let mut local_experts = Vec::with_capacity(cfg.num_experts / plan.ep_size);
                for e in 0..cfg.num_experts {
                    if moe_exec.owner_rank(e) == ep_rank {
                        local_experts.push((e, fl.exp_up_bf16[e].clone(), fl.exp_down_bf16[e].clone()));
                    }
                }

                rank_layers.push(SpmdLayerRankShard {
                    attn_norm: fl.attn_norm.clone(),
                    w_o_local_bf16,
                    ffn_norm: fl.ffn_norm.clone(),
                    router_w_bf16: fl.router_w_bf16.clone(),
                    local_experts,
                    shared_down_local_bf16,
                });
            }

            ranks.push(SpmdRankShard {
                rank: r,
                tp_rank,
                ep_rank,
                vocab_shard,
                embed_shard_f32,
                lm_head_shard_bf16,
                final_norm: full.final_norm.clone(),
                layers: rank_layers,
            });
        }

        Ok(Self {
            cfg,
            plan,
            moe_exec,
            ranks,
        })
    }

    /// Execute one sharded row-parallel `T_8` BF16 linear projection across TP ranks `0..tp_size`
    /// using the real GPU `blocks_t8_splitk_bf16_gemm` + `blocks_t8_reduce_tree` PTX kernels.
    /// Produces `0-ULP` bitwise identical output across `tp_size in {1, 2, 4, 8}`.
    fn run_t8_row_parallel_gpu(
        &self,
        nv: &CocoonNvBackend,
        x_full: &[f32],
        w_slices: &[&[u16]],
        m: usize,
        n: usize,
        k_total: usize,
        stream: CuStream,
    ) -> Result<Vec<f32>, BackendError> {
        let tp = self.plan.tp_size;
        let chunks_per_rank = self.plan.local_t8_chunks();
        let k_local = k_total / tp;
        let mut rank_slabs = vec![0.0f32; tp * m * n];

        for tp_r in 0..tp {
            let mut x_loc = vec![0.0f32; m * k_local];
            for row in 0..m {
                x_loc[row * k_local..(row + 1) * k_local].copy_from_slice(
                    &x_full[row * k_total + tp_r * k_local..row * k_total + (tp_r + 1) * k_local],
                );
            }
            let d_x = nv.drv.upload(&x_loc)?;
            let d_w = nv.drv.upload(w_slices[tp_r])?;
            let d_part = nv.drv.upload(&vec![0.0f32; (chunks_per_rank as usize) * m * n])?;
            let d_out = nv.drv.upload(&vec![0.0f32; m * n])?;
            let res = T8SplitKCollective::launch_rank_local_bf16(
                nv,
                d_x,
                d_w,
                d_part,
                d_out,
                m as u32,
                n as u32,
                k_local as u32,
                k_total as u32,
                tp_r as u32,
                tp as u32,
                stream,
            );
            if res.is_ok() {
                nv.drv.sync_stream(stream)?;
                nv.drv.download(d_out, &mut rank_slabs[tp_r * m * n..(tp_r + 1) * m * n])?;
            }
            for p in [d_x, d_w, d_part, d_out] {
                nv.drv.free(p);
            }
            res?;
        }

        let d_all = nv.drv.upload(&rank_slabs)?;
        let d_fin = nv.drv.upload(&vec![0.0f32; m * n])?;
        let ok = nv.launch_blocks_t8_reduce_tree(d_all, d_fin, (m * n) as u32, tp as u32, stream)?;
        let mut out = vec![0.0f32; m * n];
        if ok {
            nv.drv.sync_stream(stream)?;
            nv.drv.download(d_fin, &mut out)?;
        }
        nv.drv.free(d_all);
        nv.drv.free(d_fin);
        if !ok {
            return Err(BackendError::Device("blocks_t8_reduce_tree unavailable".into()));
        }
        Ok(out)
    }

    /// Execute one rank-local `T_8` full-K BF16 GEMM on GPU (`chunks = 8`, independent of world size).
    fn run_local_t8_fullk_gpu(
        nv: &CocoonNvBackend,
        x: &[f32],
        w_bf16: &[u16],
        m: usize,
        n: usize,
        k: usize,
        stream: CuStream,
    ) -> Result<Vec<f32>, BackendError> {
        let d_x = nv.drv.upload(x)?;
        let d_w = nv.drv.upload(w_bf16)?;
        let d_part = nv.drv.upload(&vec![0.0f32; 8 * m * n])?;
        let d_out = nv.drv.upload(&vec![0.0f32; m * n])?;
        let ok = nv.launch_blocks_t8_splitk_bf16_gemm(
            d_x, d_w, d_part, m as u32, n as u32, k as u32, k as u32, 0, 8, stream,
        )? && nv.launch_blocks_t8_reduce_tree(d_part, d_out, (m * n) as u32, 8, stream)?;
        let mut out = vec![0.0f32; m * n];
        if ok {
            nv.drv.sync_stream(stream)?;
            nv.drv.download(d_out, &mut out)?;
        }
        for p in [d_x, d_w, d_part, d_out] {
            nv.drv.free(p);
        }
        if !ok {
            return Err(BackendError::Device("T_8 full-K BF16 GPU kernel unavailable".into()));
        }
        Ok(out)
    }

    /// Stage 1: Vocab-parallel embedding gather — strictly queries the single rank owning each token.
    pub fn vocab_parallel_embed(&self, token_ids: &[u32]) -> Result<Vec<f32>, BackendError> {
        let h = self.cfg.hidden_size;
        let mut out = vec![0.0f32; token_ids.len() * h];
        for (row, &tid) in token_ids.iter().enumerate() {
            let mut found = false;
            for rk in &self.ranks {
                if let Some(loc_idx) = rk.vocab_shard.owns_token(tid) {
                    out[row * h..(row + 1) * h]
                        .copy_from_slice(&rk.embed_shard_f32[loc_idx * h..(loc_idx + 1) * h]);
                    found = true;
                    break;
                }
            }
            if !found {
                return Err(BackendError::Shape(format!(
                    "token_id {tid} out of vocab_size {}",
                    self.cfg.vocab_size
                )));
            }
        }
        Ok(out)
    }

    /// Stage 3: 8-way Vocab-Parallel `lm_head` + `<= 64 B` cross-rank deterministic argmax on GPU.
    /// Returns `(winning_logit_f32, winning_token_id)` per row (`0-ULP` `G=1 == G=2 == G=4 == G=8`).
    pub fn vocab_parallel_lm_head_argmax_gpu(
        &self,
        nv: &CocoonNvBackend,
        h_final: &[f32],
        m: usize,
        stream: CuStream,
    ) -> Result<(Vec<f32>, Vec<u32>), BackendError> {
        let h = self.cfg.hidden_size;
        let w = self.plan.world_size;
        let d_h = nv.drv.upload(h_final)?;
        let mut rank_vals = vec![0.0f32; m * w];
        let mut rank_idxs = vec![0u32; m * w];

        for rk in &self.ranks {
            let shard_v = rk.vocab_shard.shard_vocab;
            let off = rk.vocab_shard.vocab_offset;
            let d_w = nv.drv.upload(&rk.lm_head_shard_bf16)?;
            let d_part = nv.drv.upload(&vec![0.0f32; 8 * m * shard_v])?;
            let d_log = nv.drv.upload(&vec![0.0f32; m * shard_v])?;
            let d_rv = nv.drv.upload(&vec![0.0f32; m])?;
            let d_ri = nv.drv.upload(&vec![0u32; m])?;

            let ok = nv.launch_blocks_t8_splitk_bf16_gemm(
                d_h, d_w, d_part, m as u32, shard_v as u32, h as u32, h as u32, 0, 8, stream,
            )? && nv.launch_blocks_t8_reduce_tree(
                d_part, d_log, (m * shard_v) as u32, 8, stream,
            )? && nv.launch_blocks_vocab_tp_argmax_local(
                d_log, d_rv, d_ri, m as u32, shard_v as u32, off as u32, stream,
            )?;

            if ok {
                nv.drv.sync_stream(stream)?;
                let mut hv = vec![0.0f32; m];
                let mut hi = vec![0u32; m];
                nv.drv.download(d_rv, &mut hv)?;
                nv.drv.download(d_ri, &mut hi)?;
                for row in 0..m {
                    rank_vals[row * w + rk.rank] = hv[row];
                    rank_idxs[row * w + rk.rank] = hi[row];
                }
            }
            for p in [d_w, d_part, d_log, d_rv, d_ri] {
                nv.drv.free(p);
            }
            if !ok {
                nv.drv.free(d_h);
                return Err(BackendError::Device("vocab_tp lm_head/argmax kernel unavailable".into()));
            }
        }
        nv.drv.free(d_h);

        let d_rvs = nv.drv.upload(&rank_vals)?;
        let d_ris = nv.drv.upload(&rank_idxs)?;
        let d_ov = nv.drv.upload(&vec![0.0f32; m])?;
        let d_oi = nv.drv.upload(&vec![0u32; m])?;
        let ok = nv.launch_blocks_vocab_tp_argmax_reduce(
            d_rvs, d_ris, d_ov, d_oi, m as u32, w as u32, stream,
        )?;
        let mut out_v = vec![0.0f32; m];
        let mut out_i = vec![0u32; m];
        if ok {
            nv.drv.sync_stream(stream)?;
            nv.drv.download(d_ov, &mut out_v)?;
            nv.drv.download(d_oi, &mut out_i)?;
        }
        for p in [d_rvs, d_ris, d_ov, d_oi] {
            nv.drv.free(p);
        }
        if !ok {
            return Err(BackendError::Device("blocks_vocab_tp_argmax_reduce unavailable".into()));
        }
        Ok((out_v, out_i))
    }

    /// Execute one full SPMD forward pass over all effective layers (including optional GLM-5.4 loop cycles)
    /// and return `(final_hidden_f32, top1_logit_f32, top1_token_id, stats)`.
    ///
    /// Bitwise `0-ULP` invariant across `G in {1, 2, 4, 8}`!
    pub fn forward_step_gpu(
        &self,
        nv: &CocoonNvBackend,
        token_ids: &[u32],
        stream: CuStream,
    ) -> Result<(Vec<f32>, Vec<f32>, Vec<u32>, SpmdStepStats), BackendError> {
        let m = token_ids.len();
        let h = self.cfg.hidden_size;
        let k_top = self.cfg.top_k;
        let e_cnt = self.cfg.num_experts;
        let inter = self.cfg.moe_inter;
        let eff_layers = self.cfg.effective_layers();

        // 1. Vocab-parallel embedding lookup (unique owner rank per token).
        let mut hidden = self.vocab_parallel_embed(token_ids)?;
        let mut cycle_saved: Option<(Vec<f32>, f32)> = None;

        for slot in 0..eff_layers {
            // Optional GLM-5.4 loop cycle commit before entering next cycle / coda.
            if let Some((saved_h, beta)) = cycle_saved.take() {
                let should_commit = self.cfg.loop_cycles.iter().any(|&(_, commit_s, _)| commit_s == slot);
                if should_commit {
                    for i in 0..hidden.len() {
                        hidden[i] = saved_h[i] + beta * (hidden[i] - saved_h[i]);
                    }
                } else {
                    cycle_saved = Some((saved_h, beta));
                }
            }
            if let Some(&(_, _, beta)) = self.cfg.loop_cycles.iter().find(|&&(enter_s, _, _)| enter_s == slot) {
                cycle_saved = Some((hidden.clone(), beta));
            }

            let phys_l = if self.cfg.effective_to_physical.is_empty() {
                slot
            } else {
                self.cfg.effective_to_physical[slot]
            };

            // 2a. Pre-attention RMSNorm + T_8 Split-K row-parallel `w_o` projection across TP ranks.
            let x_norm = rms_norm_f32(&hidden, &self.ranks[0].layers[phys_l].attn_norm, self.cfg.rms_eps);
            let wo_slices: Vec<&[u16]> = (0..self.plan.tp_size)
                .map(|tr| self.ranks[tr].layers[phys_l].w_o_local_bf16.as_slice())
                .collect();
            let attn_out = self.run_t8_row_parallel_gpu(nv, &x_norm, &wo_slices, m, h, h, stream)?;
            for i in 0..hidden.len() {
                hidden[i] += attn_out[i];
            }

            // 2b. Pre-FFN RMSNorm + Deterministic Router `(score desc, logical_eid asc)`.
            let ffn_in = rms_norm_f32(&hidden, &self.ranks[0].layers[phys_l].ffn_norm, self.cfg.rms_eps);
            let router_w = &self.ranks[0].layers[phys_l].router_w_bf16;
            let mut top_eids = vec![0usize; m * k_top];
            let mut top_wts = vec![0.0f32; m * k_top];
            for row in 0..m {
                let mut scores: Vec<(f32, usize)> = (0..e_cnt)
                    .map(|e| {
                        let mut acc = 0.0f32;
                        for c in 0..h {
                            acc += ffn_in[row * h + c] * bf16_to_f32(router_w[e * h + c]);
                        }
                        (acc, e)
                    })
                    .collect();
                // Exact canonical total order: score descending, ties broken by logical_eid ascending.
                scores.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
                let max_s = scores[0].0;
                let mut denom = 0.0f32;
                let mut exps = Vec::with_capacity(k_top);
                for slot_k in 0..k_top {
                    let v = (scores[slot_k].0 - max_s).exp();
                    exps.push(v);
                    denom += v;
                }
                for slot_k in 0..k_top {
                    top_eids[row * k_top + slot_k] = scores[slot_k].1;
                    top_wts[row * k_top + slot_k] = exps[slot_k] / denom;
                }
            }

            // 2c. Anti-correlated Snake EP Dispatch: ONLY the owning EP rank evaluates each routed expert.
            let mut slot_outputs = vec![0.0f32; m * k_top * h];
            for row in 0..m {
                let x_row = &ffn_in[row * h..(row + 1) * h];
                for slot_k in 0..k_top {
                    let eid = top_eids[row * k_top + slot_k];
                    let owner = self.moe_exec.owner_rank(eid);
                    let owner_layer = &self.ranks[owner].layers[phys_l];
                    let (_, up_w, down_w) = owner_layer
                        .local_experts
                        .iter()
                        .find(|(id, _, _)| *id == eid)
                        .ok_or_else(|| {
                            BackendError::Device(format!(
                                "Snake EP rank {owner} missing owned expert {eid} at layer {phys_l}"
                            ))
                        })?;
                    let mut mid = Self::run_local_t8_fullk_gpu(nv, x_row, up_w, 1, inter, h, stream)?;
                    for v in &mut mid {
                        *v = relu2_f32(*v);
                    }
                    let exp_y = Self::run_local_t8_fullk_gpu(nv, &mid, down_w, 1, h, inter, stream)?;
                    let dst = (row * k_top + slot_k) * h;
                    slot_outputs[dst..dst + h].copy_from_slice(&exp_y);
                }
            }

            // Optional shared expert via T_8 Split-K row-parallel across TP ranks.
            let shared_out = if self.ranks[0].layers[phys_l].shared_down_local_bf16.is_some() {
                let sh_slices: Vec<&[u16]> = (0..self.plan.tp_size)
                    .map(|tr| {
                        self.ranks[tr].layers[phys_l]
                            .shared_down_local_bf16
                            .as_deref()
                            .unwrap()
                    })
                    .collect();
                Some(self.run_t8_row_parallel_gpu(nv, &ffn_in, &sh_slices, m, h, h, stream)?)
            } else {
                None
            };

            // 2d. Canonical GPU Phase-2 weighted combine (`blocks_ergo_weighted_reduce_k`).
            let moe_out = self.moe_exec.combine_canonical_gpu(
                nv,
                &slot_outputs,
                &top_wts,
                shared_out.as_deref(),
                m,
                h,
                stream,
            )?;
            for i in 0..hidden.len() {
                hidden[i] += moe_out[i];
            }
        }

        // Commit trailing loop cycle if commit_slot == eff_layers.
        if let Some((saved_h, beta)) = cycle_saved.take() {
            if self.cfg.loop_cycles.iter().any(|&(_, commit_s, _)| commit_s == eff_layers) {
                for i in 0..hidden.len() {
                    hidden[i] = saved_h[i] + beta * (hidden[i] - saved_h[i]);
                }
            }
        }

        // 3. Final RMSNorm + 8-Way Vocab-Parallel LM-Head + <= 64 B Deterministic Argmax.
        let h_final = rms_norm_f32(&hidden, &self.ranks[0].final_norm, self.cfg.rms_eps);
        let (top_vals, top_ids) = self.vocab_parallel_lm_head_argmax_gpu(nv, &h_final, m, stream)?;

        let stats = SpmdStepStats {
            world_size: self.plan.world_size,
            tp_size: self.plan.tp_size,
            ep_size: self.plan.ep_size,
            interconnect: self.plan.interconnect,
            topology_emulated: self.plan.topology_emulated,
            effective_layers_executed: eff_layers,
            vocab_argmax_sync_bytes: self.plan.world_size * 8,
            t8_chunks_per_rank: self.plan.local_t8_chunks(),
        };
        Ok((h_final, top_vals, top_ids, stats))
    }

    /// Multi-step autoregressive greedy decode (`0-ULP` bitwise identical across `G in {1,2,4,8}`).
    pub fn greedy_decode_gpu(
        &self,
        nv: &CocoonNvBackend,
        start_token: u32,
        steps: usize,
        stream: CuStream,
    ) -> Result<(Vec<u32>, Vec<f32>), BackendError> {
        let mut cur = start_token;
        let mut tokens = Vec::with_capacity(steps);
        let mut logits = Vec::with_capacity(steps);
        for _ in 0..steps {
            let (_, vals, ids, _) = self.forward_step_gpu(nv, &[cur], stream)?;
            cur = ids[0];
            tokens.push(cur);
            logits.push(vals[0]);
        }
        Ok((tokens, logits))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn f32_to_bf16(v: f32) -> u16 {
        let bits = v.to_bits();
        let lsb = (bits >> 16) & 1;
        ((bits.wrapping_add(0x7FFF + lsb)) >> 16) as u16
    }

    fn det_vec(n: usize, seed: u64, scale: f32) -> Vec<f32> {
        let mut s = seed ^ 0x9E37_79B9_7F4A_7C15;
        (0..n)
            .map(|_| {
                s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                let u = ((s >> 33) as f32) / ((1u64 << 31) as f32) * 2.0 - 1.0;
                u * scale
            })
            .collect()
    }

    fn det_bf16(n: usize, seed: u64, scale: f32) -> Vec<u16> {
        det_vec(n, seed, scale).into_iter().map(f32_to_bf16).collect()
    }

    fn make_synthetic_model(loop_mode: bool) -> (SpmdModelConfig, SpmdFullModelWeights) {
        let vocab_size = 64;
        let hidden_size = 32;
        let num_physical_layers = 3;
        let num_experts = 16;
        let top_k = 4;
        let moe_inter = 16;
        let (effective_to_physical, loop_cycles) = if loop_mode {
            // 1 prelude (L0) + 1 loop body (L1) x 2 cycles + 1 coda (L2) = 4 effective layers
            (vec![0, 1, 1, 2], vec![(1, 2, 0.65f32), (2, 3, 0.55f32)])
        } else {
            (Vec::new(), Vec::new())
        };
        let cfg = SpmdModelConfig {
            vocab_size,
            hidden_size,
            num_physical_layers,
            num_experts,
            top_k,
            moe_inter,
            rms_eps: 1e-6,
            effective_to_physical,
            loop_cycles,
        };
        let mut layers = Vec::with_capacity(num_physical_layers);
        for l in 0..num_physical_layers {
            let base = 1000u64 + (l as u64) * 100;
            let mut exp_up_bf16 = Vec::with_capacity(num_experts);
            let mut exp_down_bf16 = Vec::with_capacity(num_experts);
            for e in 0..num_experts {
                exp_up_bf16.push(det_bf16(moe_inter * hidden_size, base + 10 + e as u64, 0.25));
                exp_down_bf16.push(det_bf16(hidden_size * moe_inter, base + 50 + e as u64, 0.25));
            }
            layers.push(SpmdFullLayerWeights {
                attn_norm: vec![1.0f32; hidden_size],
                w_o_bf16: det_bf16(hidden_size * hidden_size, base + 1, 0.20),
                ffn_norm: vec![1.0f32; hidden_size],
                router_w_bf16: det_bf16(num_experts * hidden_size, base + 2, 0.30),
                exp_up_bf16,
                exp_down_bf16,
                shared_down_bf16: Some(det_bf16(hidden_size * hidden_size, base + 3, 0.15)),
            });
        }
        let full = SpmdFullModelWeights {
            embed_f32: det_vec(vocab_size * hidden_size, 42, 0.5),
            final_norm: vec![1.0f32; hidden_size],
            lm_head_bf16: det_bf16(vocab_size * hidden_size, 99, 0.25),
            layers,
        };
        (cfg, full)
    }

    #[test]
    fn stage5_all_frontier_spmd_manifests_fit_ecc_and_validate() {
        for model in [
            SpmdFrontierModel::Ergo1100B,
            SpmdFrontierModel::Glm54Loop,
            SpmdFrontierModel::KimiK31Pro2800B,
        ] {
            for hw in [SpmdHardwareTarget::Pro6000Ws8x, SpmdHardwareTarget::H2008x] {
                let m = SpmdDeploymentManifest::build(model, hw).unwrap();
                assert!(m.vram_estimate.fits_ecc(), "{} must fit ECC", m.profile_label);
                assert!(m.vocab_sync_bytes_per_step <= 64);
                assert_eq!(m.plan.world_size, 8);
                if model == SpmdFrontierModel::KimiK31Pro2800B {
                    assert_eq!(m.kda_prefetch_windows.len(), 23);
                }
            }
        }
    }

    #[test]
    fn stage5_spmd_sharded_engine_g1_eq_g2_eq_g4_eq_g8_0ulp_live_gpu() {
        let Ok(nv) = CocoonNvBackend::init(0) else {
            eprintln!("[skip] no CUDA GPU available for stage5 SPMD test");
            return;
        };
        let stream = nv.drv.create_stream().unwrap();

        for loop_mode in [false, true] {
            let (cfg, full) = make_synthetic_model(loop_mode);
            let mut ref_hidden: Option<Vec<f32>> = None;
            let mut ref_tokens: Option<Vec<u32>> = None;
            let mut ref_logits: Option<Vec<f32>> = None;

            for world in [1usize, 2, 4, 8] {
                let plan = ShardedPlan::emulated(world).unwrap();
                let eng = ShardedBlockEngine::from_full_weights(cfg.clone(), plan, &full).unwrap();

                // Verify strict disjoint weight ownership on every rank (zero full-vocab/expert dup)
                assert_eq!(eng.ranks.len(), world);
                for rk in &eng.ranks {
                    assert_eq!(rk.embed_shard_f32.len(), (cfg.vocab_size / world) * cfg.hidden_size);
                    assert_eq!(rk.lm_head_shard_bf16.len(), (cfg.vocab_size / world) * cfg.hidden_size);
                    for ly in &rk.layers {
                        assert_eq!(ly.w_o_local_bf16.len(), cfg.hidden_size * (cfg.hidden_size / world));
                        assert_eq!(ly.local_experts.len(), cfg.num_experts / world);
                    }
                }

                // Multi-token forward + 4-step autoregressive greedy decode
                let (h_fin, top_v, top_i, stats) = eng.forward_step_gpu(&nv, &[3, 19, 47], stream).unwrap();
                assert_eq!(stats.world_size, world);
                assert_eq!(stats.vocab_argmax_sync_bytes, world * 8);
                assert_eq!(stats.effective_layers_executed, if loop_mode { 4 } else { 3 });
                let (dec_toks, dec_vals) = eng.greedy_decode_gpu(&nv, 7, 4, stream).unwrap();

                if let (Some(rh), Some(rt), Some(rl)) = (&ref_hidden, &ref_tokens, &ref_logits) {
                    assert_eq!(h_fin.len(), rh.len());
                    for (idx, (&a, &b)) in h_fin.iter().zip(rh.iter()).enumerate() {
                        assert_eq!(
                            a.to_bits(),
                            b.to_bits(),
                            "loop={loop_mode} G={world} hidden[{idx}] ULP mismatch: {a} vs {b}"
                        );
                    }
                    assert_eq!(dec_toks, *rt, "loop={loop_mode} G={world} token seq mismatch");
                    for (step, (&a, &b)) in dec_vals.iter().zip(rl.iter()).enumerate() {
                        assert_eq!(
                            a.to_bits(),
                            b.to_bits(),
                            "loop={loop_mode} G={world} decode step {step} logit mismatch"
                        );
                    }
                    let _ = (top_v, top_i);
                } else {
                    ref_hidden = Some(h_fin);
                    ref_tokens = Some(dec_toks);
                    ref_logits = Some(dec_vals);
                }
            }
        }
        nv.drv.destroy_stream(stream);
    }
}
