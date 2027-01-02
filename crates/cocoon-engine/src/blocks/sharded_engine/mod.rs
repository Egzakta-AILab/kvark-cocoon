//! Modular Multi-GPU `ShardedBlockEngine` Coordinator (`B6b+`).
//!
//! Wraps rank-local `BlockEngine` without modifying any frozen `L0` or `B1`–`B5` engine:
//! - `T_8` Canonical Split-K Balanced Binary Tree (`G=1 == G=2 == G=4 == G=8`, `0-ULP`)
//! - 8-way Vocab-Parallel `embed_tokens` + `lm_head` (`<= 64 B` argmax sync/step)
//! - Anti-correlated snake `LatentRoutedMoeExecutor` (`E <= 1024, K <= 32, W <= 8`, `0-ULP` combine)
//! - Exact ECC VRAM budget validation against `8x RTX PRO 6000` (`92.5 GiB/GPU`) & `8x H200` (`138.0 GiB/GPU`).

pub mod fabric;
pub mod kimi_profiles;
pub mod spmd_engine;
pub mod vocab_tp;

pub use fabric::{LatentRoutedMoeExecutor, ShardedPlan, T8SplitKCollective};
pub use kimi_profiles::{
    build_kda_window_prefetch_schedule, Exl3H128GpuLinear, Exl3H128Tier, KdaPrefetchWindow,
    KimiKktExl3H128Plan, KimiNumaCartridgeV2Plan,
};
pub use spmd_engine::{
    kimi31_canonical_mixers, ShardedBlockEngine, SpmdDeploymentManifest, SpmdFrontierModel,
    SpmdFullLayerWeights, SpmdFullModelWeights, SpmdHardwareTarget, SpmdLayerRankShard,
    SpmdModelConfig, SpmdRankShard, SpmdStepStats,
};
pub use vocab_tp::VocabParallelShard;

use cocoon_core::BackendError;

/// Exact per-GPU ECC VRAM budget breakdown for frontier models under a `ShardedPlan`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ShardedVramEstimate {
    pub routed_mib_per_gpu: usize,
    pub non_routed_mib_per_gpu: usize,
    pub vocab_mib_per_gpu: usize,
    pub runtime_overhead_mib: usize,
    pub total_mib_per_gpu: usize,
    pub ecc_limit_mib_per_gpu: usize,
}

impl ShardedVramEstimate {
    pub fn compute(
        plan: &ShardedPlan,
        routed_total_mib: usize,
        non_routed_total_mib: usize,
        vocab_total_mib: usize,
        runtime_overhead_mib: usize,
    ) -> Result<Self, BackendError> {
        plan.validate()?;
        let routed_mib_per_gpu = routed_total_mib.div_ceil(plan.ep_size);
        let non_routed_mib_per_gpu = non_routed_total_mib.div_ceil(plan.tp_size);
        let vocab_div = if plan.vocab_parallel { plan.world_size } else { 1 };
        let vocab_mib_per_gpu = vocab_total_mib.div_ceil(vocab_div);
        let total_mib_per_gpu = routed_mib_per_gpu + non_routed_mib_per_gpu + vocab_mib_per_gpu + runtime_overhead_mib;
        Ok(Self {
            routed_mib_per_gpu,
            non_routed_mib_per_gpu,
            vocab_mib_per_gpu,
            runtime_overhead_mib,
            total_mib_per_gpu,
            ecc_limit_mib_per_gpu: plan.ecc_vram_limit_mib_per_gpu,
        })
    }

    #[inline]
    pub fn fits_ecc(&self) -> bool {
        self.total_mib_per_gpu <= self.ecc_limit_mib_per_gpu
    }

    #[inline]
    pub fn headroom_mib(&self) -> usize {
        self.ecc_limit_mib_per_gpu.saturating_sub(self.total_mib_per_gpu)
    }
}
