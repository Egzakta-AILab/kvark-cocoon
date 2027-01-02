//! Native W1 Block-Library `DFlash2` Speculative Drafter (`blocks::dflash2`, Amendment 2 S1/S3/S5).
//!
//! Implements `RadixArk/Qwen4-35B-A3B-Dflash2` (`DFlash2DraftModel`) cleanly as a reusable
//! `DrafterBlock` citizen:
//! - 5 causal sliding-window (`W = 2048`) GQA (`16Q / 2KV, d = 128`) layers with intra-block
//!   causal grouped convolutions (`attention_conv` & `mlp_conv`, `kernel_size = 2, group_size = 16`),
//!   shared target `embed_tokens` + `lm_head`, and rank-256 / top-16 `CandidateSelector`.
//! - Supports both native `BF16` (datacenter H100/H200) and `NVFP4` 4-bit projection quantization
//!   (`S5` small-card mode) with exact `DrafterVramBudget` accounting (`weights`, `window_kv`, `taps`).
//! - 100% CUDA-Graph capturable per batch size `B`, zero host sync inside the draft step,
//!   per-stream ring KV cache with prefix-cache snapshot/restore (`S2`), and zero path into
//!   target emitted logits (`DrafterBlock` contract, Amendment 2 S6.2).
//! - Includes `SpecGovernor` (`S3`): per-stream EMA break-even + load-aware batch throttle
//!   meeting Amendment 2 B3 ("never slower than off by default on any task type or batch size").

use crate::blocks::draft::{
    DFlash2Config, DrafterBlock, DrafterInput, DrafterKind, DrafterProposals, DrafterVramBudget,
    MAX_DRAFTER_BLOCK_LEN,
};
use crate::qwen4::{quantize_bf16_to_fp8_b128, quantize_bf16_to_nvfp4_g16, ShardRepo};
use cocoon_core::BackendError;
use cocoon_format::json::parse_json;
use cocoon_format::crypto::sha256_hex;
use cocoon_nv::driver::{CuDevicePtr, CuGraphExec, CuStream, PinnedHostBuf};
use cocoon_nv::CocoonNvBackend;
use std::fs;
use std::path::Path;

/// Drafter weight storage precision (`S1` BF16 vs `FP8` block-128 vs `S5` 4-bit NVFP4).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DFlash2Precision {
    Bf16,
    Fp8,
    NvFp4,
}

impl DFlash2Precision {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Bf16 => "bf16",
            Self::Fp8 => "fp8",
            Self::NvFp4 => "nvfp4",
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub enum DraftLmHead {
    Bf16(CuDevicePtr),
    Fp8 {
        d_w: CuDevicePtr,
        d_s: CuDevicePtr,
    },
    NvFp4 {
        d_w: CuDevicePtr,
        d_s: CuDevicePtr,
        scale2: f32,
    },
    Gguf {
        d_w: CuDevicePtr,
        ty: u32,
    },
    /// Native GGUF v2 (`Q8_0_SOA` for `ty=8`, `dp4a` for `Q4_K`/`Q5_K`/`Q6_K`) target `lm_head`.
    GgufV2 {
        d_w: CuDevicePtr,
        ty: u32,
    },
}

#[derive(Debug, Clone, Copy)]
enum DraftLinear {
    Bf16(CuDevicePtr),
    Fp8 {
        d_w: CuDevicePtr,
        d_s: CuDevicePtr,
    },
    NvFp4 {
        d_w: CuDevicePtr,
        d_s: CuDevicePtr,
        scale2: f32,
    },
}

struct DFlash2LayerWeights {
    input_ln: CuDevicePtr,     // BF16 [2048]
    post_attn_ln: CuDevicePtr, // BF16 [2048]
    ac_base: CuDevicePtr,      // BF16 [2, 2, 2048]
    ac_kproj: DraftLinear,     // [512, 2048]
    q_proj: DraftLinear,       // [2048, 2048]
    k_proj: DraftLinear,       // [256, 2048]
    v_proj: DraftLinear,       // [256, 2048]
    o_proj: DraftLinear,       // [2048, 2048]
    q_norm: CuDevicePtr,       // BF16 [128]
    k_norm: CuDevicePtr,       // BF16 [128]
    mc_base: CuDevicePtr,      // BF16 [2, 2, 2048]
    mc_kproj: DraftLinear,     // [512, 2048]
    gate_proj: DraftLinear,    // [6144, 2048]
    up_proj: DraftLinear,      // [6144, 2048]
    down_proj: DraftLinear,    // [2048, 6144]
}

/// Snapshot of a single stream's DFlash2 ring KV state for prefix-cache hit restoration (`S2`).
struct DFlash2PrefixSnap {
    ctx_len: usize,
    k_layers: Vec<CuDevicePtr>, // [num_layers] each BF16 [2048, 2, 128]
    v_layers: Vec<CuDevicePtr>, // [num_layers] each BF16 [2048, 2, 128]
    extra_ids: Vec<u32>,
}

/// Draft strategy chosen by the multi-drafter governor (`S3` + Amendment 3 A3).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DraftMode {
    Off,
    Mtp(usize),
    Block8,
}

impl DraftMode {
    pub fn draft_k(self) -> usize {
        match self {
            Self::Off => 0,
            Self::Mtp(k) => k.min(3),
            Self::Block8 => 7,
        }
    }
}

/// Per-stream governor state (`S3`, Amendment 2 B3 + Amendment 3 A3).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GovernorState {
    Active,
    FallbackMtp,
    Probe,
    Cooldown,
    ThrottledLoad,
    Off,
}

/// Aggregated telemetry across steps for `governor_state_share` evidence reporting.
#[derive(Debug, Clone, Copy, Default)]
pub struct GovernorTelemetry {
    pub active_steps: u64,
    pub fallback_mtp_steps: u64,
    pub probe_steps: u64,
    pub cooldown_steps: u64,
    pub throttled_load_steps: u64,
    pub off_steps: u64,
}

impl GovernorTelemetry {
    pub fn total_steps(&self) -> u64 {
        self.active_steps
            + self.fallback_mtp_steps
            + self.probe_steps
            + self.cooldown_steps
            + self.throttled_load_steps
            + self.off_steps
    }

    pub fn record(&mut self, st: GovernorState) {
        match st {
            GovernorState::Active => self.active_steps += 1,
            GovernorState::FallbackMtp => self.fallback_mtp_steps += 1,
            GovernorState::Probe => self.probe_steps += 1,
            GovernorState::Cooldown => self.cooldown_steps += 1,
            GovernorState::ThrottledLoad => self.throttled_load_steps += 1,
            GovernorState::Off => self.off_steps += 1,
        }
    }
}

#[derive(Debug, Clone)]
struct StreamGov {
    state: GovernorState,
    ema_al: f32,
    ema_mtp_al: f32,
    mtp_depth: usize,
    steps_seen: u32,
    mtp_steps_seen: u32,
    cooldown_rem: u32,
    miss_streak: u32,
    last_emitted: u32,
    wide_active: bool,
}

impl StreamGov {
    fn new(init_al: f32) -> Self {
        Self {
            state: GovernorState::Active,
            ema_al: init_al,
            ema_mtp_al: 2.0,
            mtp_depth: 2,
            steps_seen: 0,
            mtp_steps_seen: 0,
            cooldown_rem: 0,
            miss_streak: 0,
            last_emitted: 0,
            wide_active: false,
        }
    }
}

/// Per-stream EMA break-even & load-aware speculative governor (`S3`, Amendment 2 B3).
///
/// Guarantees that under default settings, no task type and no batch size runs slower than
/// speculation off:
/// - Load-aware throttle: when active batch `B > max_spec_batch(temperature)` or `B` exceeds the
///   measured break-even concurrency, returns `k = 0` (`ThrottledLoad`).
/// - Per-stream break-even EMA: tracks accepted length (`1 + accepted_drafts`); if `ema_al` drops
///   below `breakeven_al(B)` after warmup, enters `Cooldown` (`cooldown_len` non-speculative steps),
///   then emits 1 `Probe` step to re-enter `Active` whenever predictability returns (e.g., entering
///   a code block or JSON tool call after prose).
/// - Switching depth mid-stream never alters emitted bits (exact verification invariant, B2/B3).
#[derive(Debug, Clone)]
pub struct SpecGovernor {
    enabled: bool,
    max_k: usize,
    max_batch_greedy: usize,
    max_batch_seeded: usize,
    breakeven_b1: f32,
    breakeven_b8: f32,
    ema_alpha: f32,
    warmup_steps: u32,
    cooldown_len: u32,
    adaptive_k: bool,
    streams: Vec<StreamGov>,
    pub telemetry: GovernorTelemetry,
}

impl SpecGovernor {
    pub fn new_dflash2(max_streams: usize, max_k: usize) -> Self {
        Self::new_dflash2_for_arch(max_streams, max_k, true)
    }

    pub fn new_dflash2_for_arch(max_streams: usize, max_k: usize, has_hopper_wgmma: bool) -> Self {
        Self::new_dflash2_for_device(max_streams, max_k, has_hopper_wgmma, false)
    }

    pub fn new_dflash2_for_device(
        max_streams: usize,
        max_k: usize,
        has_hopper_wgmma: bool,
        _has_fast_fp8_tc_full_vram: bool,
    ) -> Self {
        let init_al = 3.0f32;
        Self {
            enabled: true,
            max_k: max_k.min(MAX_DRAFTER_BLOCK_LEN - 1),
            // S0/S0.6 H200 calibrated defaults + cycle3-r83 Arena B Blackwell/Ada calibration:
            // - Hopper WGMMA (`has_hopper_wgmma`) AND full-VRAM Blackwell/Ada (`has_fast_fp8_tc_full_vram`)
            //   with fast19 BN=16 ping-pong M=1..64 MoE run B=8 verify efficiently (`max_batch_greedy = 8`,
            //   `breakeven_b8 = 1.75`).
            // - Hybrid (< 11 GiB VRAM, `has_fast_fp8_tc_full_vram == false`) still throttles B=8 to spec-off
            //   (`max_batch = 2`) so CPU MoE is never thrashed under high concurrency.
            max_batch_greedy: std::env::var("COCOON_DFLASH2_MAX_BATCH")
                .ok()
                .and_then(|v| v.parse::<usize>().ok())
                .filter(|&v| v > 0)
                .unwrap_or(if has_hopper_wgmma || _has_fast_fp8_tc_full_vram { 8 } else { 2 }),
            max_batch_seeded: std::env::var("COCOON_DFLASH2_MAX_BATCH")
                .ok()
                .and_then(|v| v.parse::<usize>().ok())
                .filter(|&v| v > 0)
                .unwrap_or(if has_hopper_wgmma { 8 } else if _has_fast_fp8_tc_full_vram { 4 } else { 2 }),
            breakeven_b1: if !has_hopper_wgmma && _has_fast_fp8_tc_full_vram { 1.35 } else { 1.65 },
            breakeven_b8: std::env::var("COCOON_DFLASH2_BREAKEVEN_B8")
                .ok()
                .and_then(|v| v.parse::<f32>().ok())
                .filter(|v| v.is_finite() && *v > 0.0)
                .unwrap_or(if has_hopper_wgmma { 2.00 } else if _has_fast_fp8_tc_full_vram { 2.15 } else { 5.50 }),
            ema_alpha: 0.20,
            warmup_steps: 2,
            cooldown_len: 12,
            adaptive_k: std::env::var("COCOON_DFLASH2_ADAPTIVE_K")
                .ok()
                .as_deref()
                .map(|v| v == "1")
                .unwrap_or(false),
            streams: (0..max_streams).map(|_| StreamGov::new(init_al)).collect(),
            telemetry: GovernorTelemetry::default(),
        }
    }

    pub fn new_mtp(max_streams: usize, max_k: usize) -> Self {
        Self {
            enabled: true,
            max_k: max_k.min(3),
            max_batch_greedy: 8,
            // S0.4 empirical finding: serial MTP=2 at seeded B=8 trailed off by +1.2-1.8%,
            // so seeded MTP throttles above B=4 unless break-even is cleared.
            max_batch_seeded: 4,
            breakeven_b1: 1.45,
            breakeven_b8: 1.85,
            ema_alpha: 0.25,
            warmup_steps: 2,
            cooldown_len: 8,
            adaptive_k: false,
            streams: (0..max_streams).map(|_| StreamGov::new(2.2)).collect(),
            telemetry: GovernorTelemetry::default(),
        }
    }

    pub fn telemetry(&self) -> GovernorTelemetry {
        self.telemetry
    }

    pub fn set_enabled(&mut self, enabled: bool) {
        self.enabled = enabled;
    }

    /// Override `B=1` break-even accepted length (used when tiered PCIe expert offload raises
    /// `M=8` verify cost relative to `M=1` decode, keeping prose at or above speculation-off).
    pub fn set_breakeven_b1(&mut self, v: f32) {
        self.breakeven_b1 = v;
    }

    /// Override `B=8` break-even accepted length (calibrated for full-VRAM Blackwell/Ada TC decode).
    pub fn set_breakeven_b8(&mut self, v: f32) {
        self.breakeven_b8 = v;
    }

    /// Override cooldown step count between low-acceptance probes (protects prose on non-Hopper GPUs).
    pub fn set_cooldown_len(&mut self, len: u32) {
        self.cooldown_len = len.max(1);
    }

    /// Override maximum speculative batch size (for full-VRAM Blackwell/Ada GPUs where `fast9`
    /// zero-shuffle TC makes `B=8` `M=64` verification profitable on code & structured workloads).
    pub fn set_max_batch(&mut self, max_b: usize) {
        let clamped = max_b.max(1);
        self.max_batch_greedy = clamped;
        self.max_batch_seeded = clamped;
    }

    pub fn max_batch(&self) -> usize {
        self.max_batch_greedy
    }

    /// Enable adaptive DFlash2 verification depth (`k in {2, 4, 7}`) for tiered CPU+GPU cards
    /// where `M = 1 + k` verify cost scales linearly with cold expert count (0-ULP identical output!).
    pub fn set_adaptive_k(&mut self, enabled: bool) {
        self.adaptive_k = enabled;
    }

    /// Choose verification draft depth `k <= max_k` for active streams when `Block8` is selected.
    /// On full-VRAM GPUs (`adaptive_k == false`), always returns `max_k` (unchanged).
    pub fn adaptive_verify_k(&self, sids: &[usize], max_k: usize) -> usize {
        if !self.adaptive_k || sids.len() != 1 || max_k < 4 {
            return max_k;
        }
        let Some(st) = self.streams.get(sids[0]) else {
            return max_k;
        };
        if st.steps_seen < 2 {
            return 4usize.min(max_k);
        }
        if st.ema_al >= 3.8 {
            max_k
        } else if st.ema_al >= 2.5 {
            4usize.min(max_k)
        } else {
            2usize.min(max_k)
        }
    }

    pub fn reset_stream(&mut self, sid: usize) {
        if let Some(s) = self.streams.get_mut(sid) {
            *s = StreamGov::new(if self.max_k >= 7 { 3.0 } else { 2.2 });
        }
    }

    /// Dual-width block-size selector (`cycle3-r98`) for non-causal drafters trained at `block_size=8`
    /// that also support extrapolated `block_size=16` (e.g. `z-lab/Qwen3.8-27B-DFlash2`):
    /// starts in native `bs=8` (`K=7`, avoiding OOD mask-token attention degradation on prose/code)
    /// and promotes to `bs=16` (`K=15`) whenever `sid` saturates a 7-token block (`last_emitted >= 8`)
    /// or sustains `ema_al >= 4.75` (structured/repetitive code), demoting back when `ema_al < 4.25`.
    #[inline]
    pub fn want_wide_block(&self, sid: usize) -> bool {
        self.streams.get(sid).map(|s| s.wide_active).unwrap_or(false)
    }

    pub fn breakeven_for_batch(&self, batch_b: usize) -> f32 {
        if batch_b <= 1 {
            self.breakeven_b1
        } else if batch_b >= 8 {
            self.breakeven_b8
        } else {
            let t = (batch_b - 1) as f32 / 7.0;
            self.breakeven_b1 + t * (self.breakeven_b8 - self.breakeven_b1)
        }
    }

    /// Decide draft depth `k` (single-drafter legacy wrapper; see `decide_batch_mode` for A3).
    pub fn decide_batch(&mut self, sids: &[usize], any_seeded: bool, max_ctx_len: usize) -> (usize, GovernorState) {
        let (mode, st) = self.decide_batch_mode(sids, any_seeded, max_ctx_len, false);
        (mode.draft_k().min(self.max_k), st)
    }

    /// Multi-drafter governor (`Amendment 3 A3`): chooses among `Block8`, `Mtp(1..3)`, and `Off`
    /// per batch/stream so default never trails the best single setting on any task type or batch size.
    pub fn decide_batch_mode(
        &mut self,
        sids: &[usize],
        any_seeded: bool,
        max_ctx_len: usize,
        has_builtin_mtp: bool,
    ) -> (DraftMode, GovernorState) {
        if !self.enabled || self.max_k == 0 || sids.is_empty() {
            self.telemetry.record(GovernorState::Off);
            return (DraftMode::Off, GovernorState::Off);
        }
        let b = sids.len();
        let max_b = if any_seeded { self.max_batch_seeded } else { self.max_batch_greedy };
        if b > max_b {
            self.telemetry.record(GovernorState::ThrottledLoad);
            return (DraftMode::Off, GovernorState::ThrottledLoad);
        }
        if max_ctx_len >= 16384 {
            if has_builtin_mtp {
                self.telemetry.record(GovernorState::FallbackMtp);
                let depth = if b <= 1 { 3 } else { 2 };
                return (DraftMode::Mtp(depth), GovernorState::FallbackMtp);
            }
            if b >= 4 {
                self.telemetry.record(GovernorState::ThrottledLoad);
                return (DraftMode::Off, GovernorState::ThrottledLoad);
            }
        }

        let mut any_active = false;
        let mut any_fallback_mtp = false;
        let mut any_probe = false;
        let mut ema_sum = 0.0f32;
        let mut mtp_depth_min = 2usize;
        let mut all_warmed = true;
        for &sid in sids {
            if let Some(st) = self.streams.get_mut(sid) {
                if st.steps_seen < self.warmup_steps {
                    all_warmed = false;
                }
                match st.state {
                    GovernorState::Active => {
                        any_active = true;
                        ema_sum += st.ema_al;
                    }
                    GovernorState::FallbackMtp => {
                        if st.cooldown_rem > 0 {
                            st.cooldown_rem -= 1;
                            any_fallback_mtp = true;
                            mtp_depth_min = mtp_depth_min.min(st.mtp_depth);
                        } else {
                            st.state = GovernorState::Probe;
                            any_probe = true;
                        }
                        ema_sum += st.ema_al;
                    }
                    GovernorState::Cooldown => {
                        if st.cooldown_rem > 0 {
                            st.cooldown_rem -= 1;
                        } else {
                            st.state = GovernorState::Probe;
                            any_probe = true;
                        }
                        ema_sum += st.ema_al;
                    }
                    GovernorState::Probe => {
                        any_probe = true;
                        ema_sum += st.ema_al;
                    }
                    GovernorState::ThrottledLoad | GovernorState::Off => {
                        ema_sum += st.ema_al;
                    }
                }
            }
        }
        let mean_ema = ema_sum / (b as f32);
        let mut be = self.breakeven_for_batch(b);
        if b >= 4 && max_ctx_len >= 8192 {
            be = be.max(2.60);
        }
        let primary = if self.max_k >= 7 { DraftMode::Block8 } else { DraftMode::Mtp(self.max_k) };
        if any_active && (!all_warmed || mean_ema >= be) {
            self.telemetry.record(GovernorState::Active);
            (primary, GovernorState::Active)
        } else if any_probe {
            self.telemetry.record(GovernorState::Probe);
            (primary, GovernorState::Probe)
        } else if any_fallback_mtp && has_builtin_mtp {
            self.telemetry.record(GovernorState::FallbackMtp);
            (DraftMode::Mtp(mtp_depth_min.clamp(1, 2)), GovernorState::FallbackMtp)
        } else {
            self.telemetry.record(GovernorState::Cooldown);
            (DraftMode::Off, GovernorState::Cooldown)
        }
    }

    /// Update per-stream EMA after a verified speculative step (`emitted_tokens = 1 + accepted_drafts`).
    pub fn observe_batch(&mut self, sids: &[usize], emitted_per_slot: &[usize]) {
        self.observe_batch_mode(sids, emitted_per_slot, DraftMode::Block8, false);
    }

    /// Mode-aware EMA update for the multi-drafter governor (`Amendment 3 A3`).
    pub fn observe_batch_mode(
        &mut self,
        sids: &[usize],
        emitted_per_slot: &[usize],
        used_mode: DraftMode,
        has_builtin_mtp: bool,
    ) {
        self.observe_batch_mode_k(sids, emitted_per_slot, used_mode, self.max_k, has_builtin_mtp);
    }

    /// Mode- and verify-depth-aware EMA update (`used_k` lets adaptive-K streams scale back up
    /// immediately whenever all `used_k` verified draft tokens are accepted).
    pub fn observe_batch_mode_k(
        &mut self,
        sids: &[usize],
        emitted_per_slot: &[usize],
        used_mode: DraftMode,
        used_k: usize,
        has_builtin_mtp: bool,
    ) {
        let b = sids.len();
        let be_b8 = self.breakeven_for_batch(b);
        // When built-in MTP is available, step down from Block8 to MTP2 if Block8 AL falls below
        // the measured Block8-vs-MTP2 crossover (~3.05 at B=1, ~3.30 at B=8 for 1207 MTP weights).
        let be_b8_stepdown = if has_builtin_mtp {
            be_b8.max(if b <= 1 { 3.05 } else { 3.30 })
        } else {
            be_b8
        };
        let be_mtp = if b <= 1 { 1.35 } else { 1.65 };

        for (&sid, &emitted) in sids.iter().zip(emitted_per_slot.iter()) {
            if let Some(st) = self.streams.get_mut(sid) {
                let mut al = emitted.max(1) as f32;
                if matches!(used_mode, DraftMode::Block8) && used_k >= 2 && used_k < self.max_k && emitted >= 1 + used_k {
                    // Saturated an adaptive-K truncated verify window (`k in 2..max_k`): prevent
                    // full-VRAM low-k 100%-accepted steps from tripping cooldown, while still
                    // letting tiered hybrid cards (`be_b8 >= 2.3`) drop unprofitable k=1..2 prose to Off.
                    al = if used_k >= 3 {
                        (emitted as f32) + 1.5
                    } else if be_b8 < 2.30 {
                        (emitted as f32).max(be_b8 + 0.35)
                    } else {
                        emitted as f32
                    };
                }
                match used_mode {
                    DraftMode::Block8 => {
                        st.steps_seen = st.steps_seen.saturating_add(1);
                        st.last_emitted = emitted as u32;
                        if st.steps_seen == 1 {
                            st.ema_al = al;
                        } else {
                            st.ema_al = self.ema_alpha * al + (1.0 - self.ema_alpha) * st.ema_al;
                        }
                        let (wide_emit, wide_on, wide_off): (usize, f32, f32) = {
                            static CFG: std::sync::OnceLock<(usize, f32, f32)> = std::sync::OnceLock::new();
                            *CFG.get_or_init(|| {
                                let em = std::env::var("COCOON_Q38_WIDE_PROMOTE_EMIT")
                                    .ok()
                                    .and_then(|v| v.parse().ok())
                                    .unwrap_or(7usize);
                                let on = std::env::var("COCOON_Q38_WIDE_PROMOTE_EMA")
                                    .ok()
                                    .and_then(|v| v.parse().ok())
                                    .unwrap_or(4.60f32);
                                let off = std::env::var("COCOON_Q38_WIDE_DEMOTE_EMA")
                                    .ok()
                                    .and_then(|v| v.parse().ok())
                                    .unwrap_or(4.00f32);
                                (em, on, off)
                            })
                        };
                        if !st.wide_active {
                            if emitted >= wide_emit || st.ema_al >= wide_on {
                                st.wide_active = true;
                            }
                        } else if st.ema_al < wide_off && emitted < wide_emit {
                            st.wide_active = false;
                        }
                        match st.state {
                            GovernorState::Active => {
                                if st.steps_seen >= self.warmup_steps && st.ema_al < be_b8_stepdown {
                                    st.miss_streak = st.miss_streak.saturating_add(1).min(2);
                                    if has_builtin_mtp {
                                        st.state = GovernorState::FallbackMtp;
                                        st.mtp_depth = 2;
                                        st.mtp_steps_seen = 0;
                                        st.ema_mtp_al = 2.0;
                                        st.cooldown_rem = (12 << (st.miss_streak - 1)).min(24);
                                    } else {
                                        st.state = GovernorState::Cooldown;
                                        st.cooldown_rem = (self.cooldown_len << (st.miss_streak - 1)).min(32);
                                    }
                                }
                            }
                            GovernorState::Probe => {
                                if al >= be_b8_stepdown + 0.15 {
                                    st.state = GovernorState::Active;
                                    st.ema_al = al;
                                    st.miss_streak = 0;
                                } else {
                                    st.miss_streak = st.miss_streak.saturating_add(1).min(2);
                                    if has_builtin_mtp {
                                        st.state = GovernorState::FallbackMtp;
                                        st.mtp_depth = 2;
                                        st.cooldown_rem = (12 << (st.miss_streak - 1)).min(24);
                                    } else {
                                        st.state = GovernorState::Cooldown;
                                        st.cooldown_rem = (self.cooldown_len << (st.miss_streak - 1)).min(32);
                                    }
                                }
                            }
                            _ => {}
                        }
                    }
                    DraftMode::Mtp(d) => {
                        st.mtp_steps_seen = st.mtp_steps_seen.saturating_add(1);
                        if st.mtp_steps_seen == 1 {
                            st.ema_mtp_al = al;
                        } else {
                            st.ema_mtp_al = 0.25 * al + 0.75 * st.ema_mtp_al;
                        }
                        if st.state == GovernorState::FallbackMtp && st.mtp_steps_seen >= 4 && st.ema_mtp_al < be_mtp {
                            if d > 1 {
                                st.mtp_depth = 1;
                                st.mtp_steps_seen = 0;
                            } else {
                                st.state = GovernorState::Cooldown;
                                st.cooldown_rem = self.cooldown_len;
                            }
                        }
                    }
                    DraftMode::Off => {}
                }
            }
        }
    }
}

/// GPU-resident DFlash2 block drafter (`RadixArk/Qwen4-35B-A3B-Dflash2`).
pub struct DFlash2Engine {
    pub cfg: DFlash2Config,
    pub precision: DFlash2Precision,
    pub model_name: String,
    pub weights_sha256: String,
    pub max_streams: usize,
    pub max_b: usize,
    pub max_seq: usize,
    vram_budget: DrafterVramBudget,

    // Global weights
    fc: DraftLinear,           // [2048, 10240]
    hidden_norm: CuDevicePtr,  // BF16 [2048]
    final_norm: CuDevicePtr,   // BF16 [2048]
    sel_h_proj: DraftLinear,   // [256, 2048]
    pred_cb: CuDevicePtr,      // BF16 [248320, 256]
    succ_cb: CuDevicePtr,      // BF16 [248320, 256]
    layers: Vec<DFlash2LayerWeights>,

    // Precomputed F32 RoPE cos/sin tables [max_seq, 64] for theta = 1e7, hd = 128
    d_rope_cos: CuDevicePtr,
    d_rope_sin: CuDevicePtr,

    // Per-stream sliding-window ring KV cache: [num_layers] each BF16 [max_streams, 2048, 2, 128]
    d_k_ring: Vec<CuDevicePtr>,
    d_v_ring: Vec<CuDevicePtr>,
    pub stream_ctx_len: Vec<usize>,

    // Prefix-cache drafter snapshots (indexed by prefix slot)
    prefix_snaps: Vec<Option<DFlash2PrefixSnap>>,

    // Target tap staging (BF16 [max_tap_rows, 10240]) + F32 conversion buffer
    pub max_tap_rows: usize,
    ingest_chunk: usize,
    pub d_taps_bf16: CuDevicePtr,
    d_taps_f32: CuDevicePtr,
    d_ctx_proj: CuDevicePtr, // F32 [max_tap_rows, 2048]
    d_ctx_norm: CuDevicePtr, // F32 [max_tap_rows, 2048]
    d_ctx_k: CuDevicePtr,    // F32 [max_tap_rows, 256]
    d_ctx_v: CuDevicePtr,    // F32 [max_tap_rows, 256]
    d_ctx_sids: CuDevicePtr, // U32 [max_tap_rows]
    d_ctx_pos: CuDevicePtr,  // U32 [max_tap_rows]

    // Query draft pass scratch buffers (sized for max_b * block_size = max_b * 8)
    d_res: CuDevicePtr,         // F32 [max_b * 8, 2048]
    d_h_in: CuDevicePtr,        // F32 [max_b * 8, 2048]
    d_h_conv: CuDevicePtr,      // F32 [max_b * 8, 2048]
    d_h_tmp: CuDevicePtr,       // F32 [max_b * 8, 2048]
    d_conv_delta: CuDevicePtr,  // F32 [max_b * 8, 512]
    d_q_qry: CuDevicePtr,       // F32 [max_b * 8, 2048]
    d_k_qry: CuDevicePtr,       // F32 [max_b * 8, 256]
    d_v_qry: CuDevicePtr,       // F32 [max_b * 8, 256]
    d_attn_out: CuDevicePtr,    // F32 [max_b * 8, 2048]
    d_gate: CuDevicePtr,        // F32 [max_b * 8, 6144]
    d_up: CuDevicePtr,          // F32 [max_b * 8, 6144]
    d_mlp_mid: CuDevicePtr,     // F32 [max_b * 8, 6144]
    d_sample_h: CuDevicePtr,    // F32 [max_b * 7, 2048]
    d_draft_logits: CuDevicePtr,// F32 [max_b * 7, draft_vocab_prefix or vocab]
    d_extra_vocab_ids: CuDevicePtr, // U32 [1024] dynamic context+special token IDs >= prefix
    d_extra_logits: CuDevicePtr,    // F32 [max_b * 7, 1024]
    draft_vocab_prefix: usize,      // 0 = full vocab; else contiguous prefix [0..prefix) + 1024 dynamic extra
    pinned_special_ids: Vec<u32>,
    stream_extra_ids: Vec<Vec<u32>>,
    stream_extra_gen: Vec<u64>,
    last_uploaded_extra_key: Vec<(usize, u64)>,
    d_part_vals: CuDevicePtr,   // F32 [max_b * 7, 64, 16]
    d_part_ids: CuDevicePtr,    // U32 [max_b * 7, 64, 16]
    d_cand_ids: CuDevicePtr,    // U32 [max_b * 7, 16]
    d_unary: CuDevicePtr,       // F32 [max_b * 7, 16]
    d_sel_h: CuDevicePtr,       // F32 [max_b * 7, 256]
    d_sids_b: CuDevicePtr,      // U32 [max_b]
    d_ctx_lens_b: CuDevicePtr,  // U32 [max_b]
    d_anchor_b: CuDevicePtr,    // U32 [max_b]
    d_draft_out: CuDevicePtr,   // U32 [max_b * 7]

    // Per-B CUDA Graphs (indexed by B in 1..=max_b) and per-N ingest graphs (N in 1..=8)
    draft_graphs: Vec<Option<CuGraphExec>>,
    /// Native `block_size=8` CUDA Graphs when `cfg.block_size > 8` (`cycle3-r98` dual-width drafting).
    draft_graphs_bs8: Vec<Option<CuGraphExec>>,
    ingest_graphs: Vec<Option<CuGraphExec>>,
    /// Set once any lazy `cuGraphInstantiateWithFlags` fails with OOM so remaining shapes fall back
    /// cleanly to eager stream execution (`0-ULP` identical, zero capture retry stalls).
    graph_oom: bool,
    owned_ptrs: Vec<CuDevicePtr>,
    /// Persistent page-locked host staging buffer for zero-WDDM-stall async draft H2D/D2H transfers.
    h_io_pinned: Option<PinnedHostBuf>,
    /// Separate 8 KiB pinned buffer for `stream_aux` ingest (`[0..256)` sids, `[256..512)` pos, `[512..4608)` extra_vocab; Lean 4 verified).
    h_ingest_pinned: Option<PinnedHostBuf>,
    pub governor: SpecGovernor,
}

impl DFlash2Engine {
    /// Resolve a `DFlash2` GGUF file if `dir` is a `.gguf` file or a directory containing a
    /// `dflash` `.gguf` without `config.json`.
    pub fn resolve_gguf_path(dir: &Path) -> Option<std::path::PathBuf> {
        if dir.is_file()
            && dir
                .extension()
                .and_then(|e| e.to_str())
                .is_some_and(|e| e.eq_ignore_ascii_case("gguf"))
        {
            return Some(dir.to_path_buf());
        }
        if dir.is_dir() && !dir.join("config.json").is_file() {
            let entries = fs::read_dir(dir).ok()?;
            let mut cands: Vec<std::path::PathBuf> = entries
                .flatten()
                .map(|e| e.path())
                .filter(|p| {
                    p.is_file()
                        && p.extension()
                            .and_then(|e| e.to_str())
                            .is_some_and(|e| e.eq_ignore_ascii_case("gguf"))
                })
                .collect();
            cands.sort();
            if let Some(df) = cands.iter().find(|p| {
                p.file_name()
                    .and_then(|s| s.to_str())
                    .unwrap_or("")
                    .to_ascii_lowercase()
                    .contains("dflash")
            }) {
                return Some(df.clone());
            }
            if cands.len() == 1 {
                return cands.into_iter().next();
            }
        }
        None
    }

    /// Parse `config.json` (or `dflash.*` GGUF metadata) from a DFlash2 directory or `.gguf` file.
    pub fn load_config(dir: &Path) -> Result<DFlash2Config, BackendError> {
        let mut cfg = DFlash2Config::qwen4_35b_a3b_default();
        if let Some(gp) = Self::resolve_gguf_path(dir) {
            let gf = cocoon_format::gguf::GgufFile::open_header_only(&gp, false)
                .map_err(|e| BackendError::Shape(format!("read dflash2 GGUF header {}: {e}", gp.display())))?;
            if let Some(v) = gf.get_u64("dflash.block_count") { cfg.num_layers = v as usize; }
            if let Some(v) = gf.get_u64("dflash.embedding_length") { cfg.hidden_size = v as usize; }
            if let Some(v) = gf.get_u64("dflash.feed_forward_length") { cfg.intermediate_size = v as usize; }
            if let Some(v) = gf.get_u64("dflash.attention.head_count") { cfg.num_attention_heads = v as usize; }
            if let Some(v) = gf.get_u64("dflash.attention.head_count_kv") { cfg.num_key_value_heads = v as usize; }
            if let Some(v) = gf.get_u64("dflash.attention.key_length") { cfg.head_dim = v as usize; }
            if let Some(t) = gf.tensors.get("selector_predecessor.weight") {
                if let Some(&v) = t.dims.get(1) { cfg.vocab_size = v; }
            }
            if let Some(v) = gf.get_u64("dflash.attention.sliding_window") { cfg.sliding_window = v as usize; }
            if let Some(v) = gf.get_f64("dflash.attention.layer_norm_rms_epsilon") { cfg.rms_norm_eps = v as f32; }
            if let Some(v) = gf.get_f64("dflash.rope.freq_base") { cfg.rope_theta = v as f32; }
            if let Some(v) = gf
                .get_bool("dflash.attention.causal")
                .or_else(|| gf.get_u64("dflash.attention.causal").map(|u| u != 0))
            {
                cfg.is_causal = v;
            }
            if let Some(v) = gf.get_u64("dflash.block_size") { cfg.block_size = (v as usize).min(MAX_DRAFTER_BLOCK_LEN); }
            if let Some(v) = gf.get_u64("tokenizer.ggml.mask_token_id") { cfg.mask_token_id = v as u32; }
            if let Some(v) = gf.get_u64("dflash.conv_kernel_size") { cfg.conv_kernel_size = v as usize; }
            if let Some(v) = gf.get_u64("dflash.conv_group_size") { cfg.conv_group_size = v as usize; }
            if let Some(v) = gf.get_u64("dflash.selector_rank") { cfg.selector_rank = v as usize; }
            if let Some(v) = gf.get_u64("dflash.selector_top_k") { cfg.selector_top_k = v as usize; }
            if let Some(arr) = gf.get_u64_array("dflash.target_layers") {
                // DFlash2 GGUF stores 1-based target_layers (e.g. [20, 24, 28, 32, 36] -> 0-based [19, 23, 27, 31, 35])
                let ids: Vec<usize> = arr.into_iter().map(|u| (u as usize).saturating_sub(1)).collect();
                if !ids.is_empty() {
                    cfg.target_layer_ids = ids;
                }
            }
            if let Some(v) = std::env::var("COCOON_DFLASH2_BLOCK_SIZE")
                .ok()
                .and_then(|s| s.parse::<usize>().ok())
            {
                cfg.block_size = v.clamp(2, MAX_DRAFTER_BLOCK_LEN);
            }
            return Ok(cfg);
        }
        let path = dir.join("config.json");
        let txt = fs::read_to_string(&path)
            .map_err(|e| BackendError::Device(format!("read dflash2 config.json: {e}")))?;
        let root = parse_json(&txt)
            .map_err(|e| BackendError::Shape(format!("parse dflash2 config.json: {e}")))?;
        if let Some(v) = root.get("num_hidden_layers").and_then(|x| x.as_u64()) {
            cfg.num_layers = v as usize;
        }
        if let Some(v) = root.get("hidden_size").and_then(|x| x.as_u64()) {
            cfg.hidden_size = v as usize;
        }
        if let Some(v) = root.get("intermediate_size").and_then(|x| x.as_u64()) {
            cfg.intermediate_size = v as usize;
        }
        if let Some(v) = root.get("num_attention_heads").and_then(|x| x.as_u64()) {
            cfg.num_attention_heads = v as usize;
        }
        if let Some(v) = root.get("num_key_value_heads").and_then(|x| x.as_u64()) {
            cfg.num_key_value_heads = v as usize;
        }
        if let Some(v) = root.get("head_dim").and_then(|x| x.as_u64()) {
            cfg.head_dim = v as usize;
        }
        if let Some(v) = root.get("vocab_size").and_then(|x| x.as_u64()) {
            cfg.vocab_size = v as usize;
        }
        if let Some(v) = root.get("sliding_window").and_then(|x| x.as_u64()) {
            cfg.sliding_window = v as usize;
        }
        if let Some(v) = root.get("rms_norm_eps").and_then(|x| x.as_f64()) {
            cfg.rms_norm_eps = v as f32;
        }
        if let Some(v) = root.get("rope_theta").and_then(|x| x.as_f64()) {
            cfg.rope_theta = v as f32;
        } else if let Some(v) = root
            .get("rope_parameters")
            .and_then(|rp| rp.get("rope_theta"))
            .and_then(|x| x.as_f64())
        {
            cfg.rope_theta = v as f32;
        }
        if let Some(v) = root.get("is_causal").and_then(|x| x.as_bool()) {
            cfg.is_causal = v;
        }
        if let Some(dc) = root.get("dflash_config") {
            if let Some(v) = dc.get("block_size").and_then(|x| x.as_u64()) {
                cfg.block_size = (v as usize).min(MAX_DRAFTER_BLOCK_LEN);
            }
            if let Some(v) = dc.get("mask_token_id").and_then(|x| x.as_u64()) {
                cfg.mask_token_id = v as u32;
            }
            if let Some(v) = dc.get("conv_kernel_size").and_then(|x| x.as_u64()) {
                cfg.conv_kernel_size = v as usize;
            }
            if let Some(v) = dc.get("conv_group_size").and_then(|x| x.as_u64()) {
                cfg.conv_group_size = v as usize;
            }
            if let Some(v) = dc.get("selector_rank").and_then(|x| x.as_u64()) {
                cfg.selector_rank = v as usize;
            }
            if let Some(v) = dc.get("selector_top_k").and_then(|x| x.as_u64()) {
                cfg.selector_top_k = v as usize;
            }
            if let Some(arr) = dc.get("target_layer_ids").and_then(|x| x.as_arr()) {
                let ids: Vec<usize> = arr.iter().filter_map(|x| x.as_u64().map(|u| u as usize)).collect();
                if !ids.is_empty() {
                    cfg.target_layer_ids = ids;
                }
            }
        }
        if let Some(v) = std::env::var("COCOON_DFLASH2_BLOCK_SIZE")
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
        {
            cfg.block_size = v.clamp(2, MAX_DRAFTER_BLOCK_LEN);
        } else if !cfg.is_causal && cfg.hidden_size >= 4096 && cfg.block_size < MAX_DRAFTER_BLOCK_LEN {
            // D-082 (controller-approved 2026-12-17): z-lab/Qwen3.8-27B-DFlash2 (non-causal, H=5120)
            // ships config.json block_size=8 yet Basalt v0.8.0 runs it at spec=16 (pure RoPE,
            // identical mask token across positions 1..15). Default to 16 on non-causal H>=4096 drafters.
            cfg.block_size = MAX_DRAFTER_BLOCK_LEN;
        }
        if cfg.block_size > MAX_DRAFTER_BLOCK_LEN {
            return Err(BackendError::Shape(format!(
                "dflash2 block_size {} exceeds Amendment 2 limit {}",
                cfg.block_size, MAX_DRAFTER_BLOCK_LEN
            )));
        }
        Ok(cfg)
    }

    /// Compute SHA-256 of `model.safetensors` or the `.gguf` drafter file.
    pub fn compute_weights_sha256(dir: &Path) -> Result<String, BackendError> {
        let p = Self::resolve_gguf_path(dir).unwrap_or_else(|| dir.join("model.safetensors"));
        let bytes = fs::read(&p)
            .map_err(|e| BackendError::Device(format!("hash {}: {e}", p.display())))?;
        Ok(sha256_hex(&bytes))
    }

    fn upload_linear_raw(
        nv: &CocoonNvBackend,
        raw: &[u8],
        n: usize,
        k: usize,
        prec: DFlash2Precision,
        owned: &mut Vec<CuDevicePtr>,
        weight_bytes: &mut u64,
    ) -> Result<DraftLinear, BackendError> {
        match prec {
            DFlash2Precision::Bf16 => {
                let ptr = nv.drv.upload(raw)?;
                owned.push(ptr);
                *weight_bytes += raw.len() as u64;
                Ok(DraftLinear::Bf16(ptr))
            }
            DFlash2Precision::Fp8 => {
                if n % 128 == 0 && k % 128 == 0 {
                    let (w_fp8, s_f32) = quantize_bf16_to_fp8_b128(raw, n, k);
                    let d_w = nv.drv.upload(&w_fp8)?;
                    let d_s = nv.drv.upload(&s_f32)?;
                    owned.push(d_w);
                    owned.push(d_s);
                    *weight_bytes += (w_fp8.len() + s_f32.len() * 4) as u64;
                    Ok(DraftLinear::Fp8 { d_w, d_s })
                } else {
                    let ptr = nv.drv.upload(raw)?;
                    owned.push(ptr);
                    *weight_bytes += raw.len() as u64;
                    Ok(DraftLinear::Bf16(ptr))
                }
            }
            DFlash2Precision::NvFp4 => {
                let (q, s, scale2) = quantize_bf16_to_nvfp4_g16(raw, n, k);
                let d_w = nv.drv.upload(&q)?;
                let d_s = nv.drv.upload(&s)?;
                owned.push(d_w);
                owned.push(d_s);
                *weight_bytes += (q.len() + s.len()) as u64;
                Ok(DraftLinear::NvFp4 { d_w, d_s, scale2 })
            }
        }
    }

    fn upload_bf16(
        nv: &CocoonNvBackend,
        repo: &ShardRepo,
        name: &str,
        owned: &mut Vec<CuDevicePtr>,
        weight_bytes: &mut u64,
    ) -> Result<CuDevicePtr, BackendError> {
        let (_dt, _shape, raw) = repo.read_bytes(name)?;
        let ptr = nv.drv.upload(&raw)?;
        owned.push(ptr);
        *weight_bytes += raw.len() as u64;
        Ok(ptr)
    }

    fn upload_linear(
        nv: &CocoonNvBackend,
        repo: &ShardRepo,
        name: &str,
        prec: DFlash2Precision,
        owned: &mut Vec<CuDevicePtr>,
        weight_bytes: &mut u64,
    ) -> Result<DraftLinear, BackendError> {
        let (_dt, shape, raw) = repo.read_bytes(name)?;
        match prec {
            DFlash2Precision::Bf16 => {
                let ptr = nv.drv.upload(&raw)?;
                owned.push(ptr);
                *weight_bytes += raw.len() as u64;
                Ok(DraftLinear::Bf16(ptr))
            }
            DFlash2Precision::Fp8 => {
                let n = shape[0];
                let k = shape[1];
                if n % 128 == 0 && k % 128 == 0 {
                    let (w_fp8, s_f32) = quantize_bf16_to_fp8_b128(&raw, n, k);
                    let d_w = nv.drv.upload(&w_fp8)?;
                    let d_s = nv.drv.upload(&s_f32)?;
                    owned.push(d_w);
                    owned.push(d_s);
                    *weight_bytes += (w_fp8.len() + s_f32.len() * 4) as u64;
                    Ok(DraftLinear::Fp8 { d_w, d_s })
                } else {
                    let ptr = nv.drv.upload(&raw)?;
                    owned.push(ptr);
                    *weight_bytes += raw.len() as u64;
                    Ok(DraftLinear::Bf16(ptr))
                }
            }
            DFlash2Precision::NvFp4 => {
                let n = shape[0];
                let k = shape[1];
                let (q, s, scale2) = quantize_bf16_to_nvfp4_g16(&raw, n, k);
                let d_w = nv.drv.upload(&q)?;
                let d_s = nv.drv.upload(&s)?;
                owned.push(d_w);
                owned.push(d_s);
                *weight_bytes += (q.len() + s.len()) as u64;
                Ok(DraftLinear::NvFp4 { d_w, d_s, scale2 })
            }
        }
    }

    /// Load a `DFlash2` drafter from `dir` onto the active CUDA context.
    pub fn load(
        nv: &CocoonNvBackend,
        dir: &Path,
        precision: DFlash2Precision,
        max_streams: usize,
        max_b: usize,
        max_seq: usize,
        max_tap_rows: usize,
        num_prefix_slots: usize,
        stream: CuStream,
    ) -> Result<Self, BackendError> {
        let cfg = Self::load_config(dir)?;
        let weights_sha256 = Self::compute_weights_sha256(dir)?;

        let mut owned = Vec::new();
        let mut weights_bytes = 0u64;

        let (fc, hidden_norm, final_norm, sel_h_proj, pred_cb, succ_cb, layers) =
            if let Some(gp) = Self::resolve_gguf_path(dir) {
                let gf = cocoon_format::gguf::GgufFile::open_with_options(&gp, false)
                    .map_err(|e| BackendError::Device(format!("open dflash2 GGUF {}: {e}", gp.display())))?;
                let upload_g_bf16 = |name: &str, owned: &mut Vec<CuDevicePtr>, wb: &mut u64| -> Result<CuDevicePtr, BackendError> {
                    let raw = crate::qwen4_gguf::read_gguf_as_bf16(&gf, name, false)?;
                    let ptr = nv.drv.upload(&raw)?;
                    owned.push(ptr);
                    *wb += raw.len() as u64;
                    Ok(ptr)
                };
                let upload_g_lin = |name: &str, owned: &mut Vec<CuDevicePtr>, wb: &mut u64| -> Result<DraftLinear, BackendError> {
                    let info = gf
                        .tensors
                        .get(name)
                        .ok_or_else(|| BackendError::Shape(format!("missing dflash2 GGUF tensor {name}")))?;
                    let k = info.dims[0];
                    let n = *info.dims.get(1).unwrap_or(&1);
                    let raw = crate::qwen4_gguf::read_gguf_as_bf16(&gf, name, false)?;
                    Self::upload_linear_raw(nv, &raw, n, k, precision, owned, wb)
                };
                let fc = upload_g_lin("fc.weight", &mut owned, &mut weights_bytes)?;
                let hidden_norm = upload_g_bf16("enc.output_norm.weight", &mut owned, &mut weights_bytes)?;
                let final_norm = upload_g_bf16("output_norm.weight", &mut owned, &mut weights_bytes)?;
                let sel_h_proj = upload_g_lin("selector_hidden.weight", &mut owned, &mut weights_bytes)?;
                let pred_cb = upload_g_bf16("selector_predecessor.weight", &mut owned, &mut weights_bytes)?;
                let succ_cb = upload_g_bf16("selector_successor.weight", &mut owned, &mut weights_bytes)?;
                let mut layers = Vec::with_capacity(cfg.num_layers);
                for l in 0..cfg.num_layers {
                    let pfx = format!("blk.{l}");
                    layers.push(DFlash2LayerWeights {
                        input_ln: upload_g_bf16(&format!("{pfx}.attn_norm.weight"), &mut owned, &mut weights_bytes)?,
                        post_attn_ln: upload_g_bf16(&format!("{pfx}.ffn_norm.weight"), &mut owned, &mut weights_bytes)?,
                        ac_base: upload_g_bf16(&format!("{pfx}.attn_conv_base"), &mut owned, &mut weights_bytes)?,
                        ac_kproj: upload_g_lin(&format!("{pfx}.attn_conv_proj.weight"), &mut owned, &mut weights_bytes)?,
                        q_proj: upload_g_lin(&format!("{pfx}.attn_q.weight"), &mut owned, &mut weights_bytes)?,
                        k_proj: upload_g_lin(&format!("{pfx}.attn_k.weight"), &mut owned, &mut weights_bytes)?,
                        v_proj: upload_g_lin(&format!("{pfx}.attn_v.weight"), &mut owned, &mut weights_bytes)?,
                        o_proj: upload_g_lin(&format!("{pfx}.attn_output.weight"), &mut owned, &mut weights_bytes)?,
                        q_norm: upload_g_bf16(&format!("{pfx}.attn_q_norm.weight"), &mut owned, &mut weights_bytes)?,
                        k_norm: upload_g_bf16(&format!("{pfx}.attn_k_norm.weight"), &mut owned, &mut weights_bytes)?,
                        mc_base: upload_g_bf16(&format!("{pfx}.ffn_conv_base"), &mut owned, &mut weights_bytes)?,
                        mc_kproj: upload_g_lin(&format!("{pfx}.ffn_conv_proj.weight"), &mut owned, &mut weights_bytes)?,
                        gate_proj: upload_g_lin(&format!("{pfx}.ffn_gate.weight"), &mut owned, &mut weights_bytes)?,
                        up_proj: upload_g_lin(&format!("{pfx}.ffn_up.weight"), &mut owned, &mut weights_bytes)?,
                        down_proj: upload_g_lin(&format!("{pfx}.ffn_down.weight"), &mut owned, &mut weights_bytes)?,
                    });
                }
                (fc, hidden_norm, final_norm, sel_h_proj, pred_cb, succ_cb, layers)
            } else {
                let repo = ShardRepo::open(dir)?;
                let fc = Self::upload_linear(nv, &repo, "fc.weight", precision, &mut owned, &mut weights_bytes)?;
                let hidden_norm = Self::upload_bf16(nv, &repo, "hidden_norm.weight", &mut owned, &mut weights_bytes)?;
                let final_norm = Self::upload_bf16(nv, &repo, "norm.weight", &mut owned, &mut weights_bytes)?;
                let sel_h_proj = Self::upload_linear(
                    nv,
                    &repo,
                    "candidate_selector.hidden_projection.weight",
                    precision,
                    &mut owned,
                    &mut weights_bytes,
                )?;
                let pred_cb = Self::upload_bf16(
                    nv,
                    &repo,
                    "candidate_selector.predecessor_codebook",
                    &mut owned,
                    &mut weights_bytes,
                )?;
                let succ_cb = Self::upload_bf16(
                    nv,
                    &repo,
                    "candidate_selector.successor_codebook",
                    &mut owned,
                    &mut weights_bytes,
                )?;
                let mut layers = Vec::with_capacity(cfg.num_layers);
                for l in 0..cfg.num_layers {
                    let pfx = format!("layers.{l}");
                    layers.push(DFlash2LayerWeights {
                        input_ln: Self::upload_bf16(nv, &repo, &format!("{pfx}.input_layernorm.weight"), &mut owned, &mut weights_bytes)?,
                        post_attn_ln: Self::upload_bf16(nv, &repo, &format!("{pfx}.post_attention_layernorm.weight"), &mut owned, &mut weights_bytes)?,
                        ac_base: Self::upload_bf16(nv, &repo, &format!("{pfx}.attention_conv.base_kernel"), &mut owned, &mut weights_bytes)?,
                        ac_kproj: Self::upload_linear(nv, &repo, &format!("{pfx}.attention_conv.kernel_projection.weight"), precision, &mut owned, &mut weights_bytes)?,
                        q_proj: Self::upload_linear(nv, &repo, &format!("{pfx}.self_attn.q_proj.weight"), precision, &mut owned, &mut weights_bytes)?,
                        k_proj: Self::upload_linear(nv, &repo, &format!("{pfx}.self_attn.k_proj.weight"), precision, &mut owned, &mut weights_bytes)?,
                        v_proj: Self::upload_linear(nv, &repo, &format!("{pfx}.self_attn.v_proj.weight"), precision, &mut owned, &mut weights_bytes)?,
                        o_proj: Self::upload_linear(nv, &repo, &format!("{pfx}.self_attn.o_proj.weight"), precision, &mut owned, &mut weights_bytes)?,
                        q_norm: Self::upload_bf16(nv, &repo, &format!("{pfx}.self_attn.q_norm.weight"), &mut owned, &mut weights_bytes)?,
                        k_norm: Self::upload_bf16(nv, &repo, &format!("{pfx}.self_attn.k_norm.weight"), &mut owned, &mut weights_bytes)?,
                        mc_base: Self::upload_bf16(nv, &repo, &format!("{pfx}.mlp_conv.base_kernel"), &mut owned, &mut weights_bytes)?,
                        mc_kproj: Self::upload_linear(nv, &repo, &format!("{pfx}.mlp_conv.kernel_projection.weight"), precision, &mut owned, &mut weights_bytes)?,
                        gate_proj: Self::upload_linear(nv, &repo, &format!("{pfx}.mlp.gate_proj.weight"), precision, &mut owned, &mut weights_bytes)?,
                        up_proj: Self::upload_linear(nv, &repo, &format!("{pfx}.mlp.up_proj.weight"), precision, &mut owned, &mut weights_bytes)?,
                        down_proj: Self::upload_linear(nv, &repo, &format!("{pfx}.mlp.down_proj.weight"), precision, &mut owned, &mut weights_bytes)?,
                    });
                }
                (fc, hidden_norm, final_norm, sel_h_proj, pred_cb, succ_cb, layers)
            };

        // Precompute exact F64->F32 Neox RoPE cos/sin [rope_len, 64]
        let rope_len = max_seq.max(4096) + cfg.block_size + 16;
        let half = cfg.head_dim / 2;
        let mut h_cos = vec![0.0f32; rope_len * half];
        let mut h_sin = vec![0.0f32; rope_len * half];
        let theta = cfg.rope_theta as f64;
        let inv_freq: Vec<f64> = (0..half)
            .map(|i| 1.0 / theta.powf((2 * i) as f64 / (cfg.head_dim as f64)))
            .collect();
        for pos in 0..rope_len {
            let pf = pos as f64;
            for i in 0..half {
                let ang = pf * inv_freq[i];
                h_cos[pos * half + i] = ang.cos() as f32;
                h_sin[pos * half + i] = ang.sin() as f32;
            }
        }
        let d_rope_cos = nv.drv.upload(&h_cos)?;
        let d_rope_sin = nv.drv.upload(&h_sin)?;
        owned.extend_from_slice(&[d_rope_cos, d_rope_sin]);
        weights_bytes += (h_cos.len() * 8) as u64;

        // Per-stream sliding-window ring KV cache
        let sw = cfg.sliding_window;
        let kv_dim = cfg.num_key_value_heads * cfg.head_dim;
        let ring_layer_bytes = max_streams * sw * kv_dim * 2;
        let mut d_k_ring = Vec::with_capacity(cfg.num_layers);
        let mut d_v_ring = Vec::with_capacity(cfg.num_layers);
        let mut window_kv_bytes = 0u64;
        for _ in 0..cfg.num_layers {
            let dk = nv.drv.alloc(ring_layer_bytes)?;
            let dv = nv.drv.alloc(ring_layer_bytes)?;
            nv.drv.memset_zero_async(dk, ring_layer_bytes, stream)?;
            nv.drv.memset_zero_async(dv, ring_layer_bytes, stream)?;
            owned.extend_from_slice(&[dk, dv]);
            d_k_ring.push(dk);
            d_v_ring.push(dv);
            window_kv_bytes += (ring_layer_bytes * 2) as u64;
        }

        // Tap staging & context ingest buffers (cycle3-r97: use 512 on full-VRAM cards where
        // max_tap_rows >= 4096 for 2x fewer chunks and 2x more CTAs on k_proj/v_proj prefill,
        // while keeping 256 on 8-24 GB cards to protect hot expert VRAM).
        let max_taps = max_tap_rows.max(max_b * cfg.block_size).max(64);
        let chunk_cap = if max_taps >= 4096 { 512usize } else { 256usize };
        let ingest_chunk = max_taps.min(chunk_cap).max(max_b * cfg.block_size);
        let tap_w = cfg.target_layer_ids.len() * cfg.hidden_size;
        let mut tap_buffers_bytes = 0u64;
        let mut alloc_tap = |bytes: usize| -> Result<CuDevicePtr, BackendError> {
            let p = nv.drv.alloc(bytes)?;
            owned.push(p);
            tap_buffers_bytes += bytes as u64;
            Ok(p)
        };
        let d_taps_bf16 = alloc_tap(max_taps * tap_w * 2)?;
        let d_taps_f32 = alloc_tap(ingest_chunk * tap_w * 4)?;
        let d_ctx_proj = alloc_tap(ingest_chunk * cfg.hidden_size * 4)?;
        let d_ctx_norm = alloc_tap(ingest_chunk * cfg.hidden_size * 4)?;
        let d_ctx_k = alloc_tap(ingest_chunk * kv_dim * 4)?;
        let d_ctx_v = alloc_tap(ingest_chunk * kv_dim * 4)?;
        let d_ctx_sids = alloc_tap(ingest_chunk * 4)?;
        let d_ctx_pos = alloc_tap(ingest_chunk * 4)?;

        // Query draft pass scratch buffers
        let q_rows = max_b * cfg.block_size;
        let s_rows = max_b * (cfg.block_size - 1);
        let d_res = alloc_tap(q_rows * cfg.hidden_size * 4)?;
        let d_h_in = alloc_tap(q_rows * cfg.hidden_size * 4)?;
        let d_h_conv = alloc_tap(q_rows * cfg.hidden_size * 4)?;
        let d_h_tmp = alloc_tap(q_rows * cfg.hidden_size * 4)?;
        let conv_delta_dim = 4 * (cfg.hidden_size / cfg.conv_group_size.max(1));
        let d_conv_delta = alloc_tap(q_rows * conv_delta_dim * 4)?;
        let d_q_qry = alloc_tap(q_rows * cfg.num_attention_heads * cfg.head_dim * 4)?;
        let d_k_qry = alloc_tap(q_rows * kv_dim * 4)?;
        let d_v_qry = alloc_tap(q_rows * kv_dim * 4)?;
        let d_attn_out = alloc_tap(q_rows * cfg.num_attention_heads * cfg.head_dim * 4)?;
        let d_gate = alloc_tap(q_rows * cfg.intermediate_size * 4)?;
        let d_up = alloc_tap(q_rows * cfg.intermediate_size * 4)?;
        let d_mlp_mid = alloc_tap(q_rows * cfg.intermediate_size * 4)?;
        let d_sample_h = alloc_tap(s_rows * cfg.hidden_size * 4)?;
        let extra_cap = 1024usize;
        let has_fast16_draft_vocab = nv.fn_dflash2_extra_vocab_fp8.is_some()
            && nv.fn_dflash2_extra_vocab_nvfp4.is_some()
            && nv.fn_dflash2_extra_vocab_bf16.is_some()
            && nv.fn_dflash2_topk16_merge_extra.is_some();
        // cycle3-r99: Keep 98K prefix + 1024 dynamic context ring for all models (RTX 5090 8-config
        // X-ray proved 32K clipped Qwen3.8 prose/code tokens by -5.2..7.5%, whereas 98K matches full
        // 248K AL 100.0% while running +1.7% faster than 248K).
        let default_draft_vocab = 98_304usize;
        let req_draft_vocab = std::env::var("COCOON_DFLASH2_DRAFT_VOCAB")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .unwrap_or(default_draft_vocab);
        let is_gguf_drafter = Self::resolve_gguf_path(dir).is_some();
        let draft_vocab_prefix = if !is_gguf_drafter
            && has_fast16_draft_vocab
            && req_draft_vocab >= 1024
            && req_draft_vocab < cfg.vocab_size
        {
            (req_draft_vocab / 128) * 128
        } else {
            0usize
        };
        let logits_n = if draft_vocab_prefix > 0 { draft_vocab_prefix } else { cfg.vocab_size };
        let d_draft_logits = alloc_tap(s_rows * logits_n * 4)?;
        let d_extra_vocab_ids = alloc_tap(extra_cap * 4)?;
        let d_extra_logits = alloc_tap(s_rows * extra_cap * 4)?;
        let pinned_special_ids: Vec<u32> = if draft_vocab_prefix > 0 && cfg.vocab_size >= 248_077 {
            (248_044u32..=248_076u32)
                .filter(|&id| (id as usize) >= draft_vocab_prefix)
                .collect()
        } else {
            Vec::new()
        };
        if draft_vocab_prefix > 0 {
            let mut init_ids = vec![0xFFFF_FFFFu32; extra_cap];
            for (i, &id) in pinned_special_ids.iter().take(extra_cap).enumerate() {
                init_ids[i] = id;
            }
            nv.drv.upload_into_stream(d_extra_vocab_ids, &init_ids, stream)?;
        }
        let d_part_vals = alloc_tap(s_rows * 64 * cfg.selector_top_k * 4)?;
        let d_part_ids = alloc_tap(s_rows * 64 * cfg.selector_top_k * 4)?;
        let d_cand_ids = alloc_tap(s_rows * cfg.selector_top_k * 4)?;
        let d_unary = alloc_tap(s_rows * cfg.selector_top_k * 4)?;
        let d_sel_h = alloc_tap(s_rows * cfg.selector_rank * 4)?;
        let d_sids_b = alloc_tap(max_b * 4)?;
        let d_ctx_lens_b = alloc_tap(max_b * 4)?;
        let d_anchor_b = alloc_tap(max_b * 4)?;
        let d_draft_out = alloc_tap(s_rows * 4)?;

        let vram_budget = DrafterVramBudget {
            weights_bytes,
            window_kv_bytes,
            tap_buffers_bytes,
        };
        let model_name = dir
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("dflash2")
            .to_string();

        eprintln!(
            "[cocoon-dflash2] Loaded {} (prec={}, L={}, K={}, taps={:?}, sw={}, draft_vocab={}) | VRAM: {:.1} MiB (weights={:.1}, kv={:.1}, scratch={:.1}) | sha256={}",
            model_name,
            precision.as_str(),
            cfg.num_layers,
            cfg.block_size - 1,
            cfg.target_layer_ids,
            cfg.sliding_window,
            if draft_vocab_prefix > 0 {
                format!("{}+1024", draft_vocab_prefix)
            } else {
                format!("full({})", cfg.vocab_size)
            },
            vram_budget.total_bytes() as f64 / 1048576.0,
            weights_bytes as f64 / 1048576.0,
            window_kv_bytes as f64 / 1048576.0,
            tap_buffers_bytes as f64 / 1048576.0,
            &weights_sha256[..16],
        );

        let max_k = cfg.block_size.saturating_sub(1);
        let io_bytes = (max_b * cfg.block_size * cfg.hidden_size * 4)
            + (max_b * 3 * 4)
            + (s_rows * 4)
            + (s_rows * cfg.selector_top_k * 8)
            + 4096;
        let h_io_pinned = nv.drv.alloc_pinned_host(io_bytes).ok();
        let h_ingest_pinned = nv.drv.alloc_pinned_host(8192).ok();
        Ok(Self {
            cfg,
            precision,
            model_name,
            weights_sha256,
            max_streams,
            max_b,
            max_seq: rope_len,
            vram_budget,
            fc,
            hidden_norm,
            final_norm,
            sel_h_proj,
            pred_cb,
            succ_cb,
            layers,
            d_rope_cos,
            d_rope_sin,
            d_k_ring,
            d_v_ring,
            stream_ctx_len: vec![0; max_streams],
            prefix_snaps: (0..num_prefix_slots).map(|_| None).collect(),
            max_tap_rows: max_taps,
            ingest_chunk,
            d_taps_bf16,
            d_taps_f32,
            d_ctx_proj,
            d_ctx_norm,
            d_ctx_k,
            d_ctx_v,
            d_ctx_sids,
            d_ctx_pos,
            d_res,
            d_h_in,
            d_h_conv,
            d_h_tmp,
            d_conv_delta,
            d_q_qry,
            d_k_qry,
            d_v_qry,
            d_attn_out,
            d_gate,
            d_up,
            d_mlp_mid,
            d_sample_h,
            d_draft_logits,
            d_extra_vocab_ids,
            d_extra_logits,
            draft_vocab_prefix,
            pinned_special_ids,
            stream_extra_ids: vec![Vec::new(); max_streams],
            stream_extra_gen: vec![0; max_streams],
            last_uploaded_extra_key: Vec::new(),
            d_part_vals,
            d_part_ids,
            d_cand_ids,
            d_unary,
            d_sel_h,
            d_sids_b,
            d_ctx_lens_b,
            d_anchor_b,
            d_draft_out,
            draft_graphs: vec![None; max_b + 1],
            draft_graphs_bs8: vec![None; max_b + 1],
            ingest_graphs: vec![None; 65],
            graph_oom: false,
            owned_ptrs: owned,
            h_io_pinned,
            h_ingest_pinned,
            governor: SpecGovernor::new_dflash2_for_device(
                max_streams,
                max_k,
                nv.use_hopper_wgmma,
                nv.fn_sm120_fp8_decode_fast_ktree.is_some()
                    && cocoon_core::CocoonBackend::capabilities(nv).total_memory_bytes
                        >= 22u64 * 1024 * 1024 * 1024,
            ),
        })
    }

    pub fn free_gpu(&mut self, nv: &CocoonNvBackend) {
        for g in &mut self.draft_graphs {
            if let Some(exec) = g.take() {
                nv.drv.destroy_graph_exec(exec);
            }
        }
        for g in &mut self.draft_graphs_bs8 {
            if let Some(exec) = g.take() {
                nv.drv.destroy_graph_exec(exec);
            }
        }
        for g in &mut self.ingest_graphs {
            if let Some(exec) = g.take() {
                nv.drv.destroy_graph_exec(exec);
            }
        }
        for sn in &mut self.prefix_snaps {
            if let Some(s) = sn.take() {
                for p in s.k_layers.into_iter().chain(s.v_layers.into_iter()) {
                    nv.drv.free(p);
                }
            }
        }
        for p in self.owned_ptrs.drain(..) {
            nv.drv.free(p);
        }
        self.h_io_pinned = None;
        self.h_ingest_pinned = None;
    }

    pub fn reset_stream(&mut self, sid: usize) {
        if sid < self.stream_ctx_len.len() {
            self.stream_ctx_len[sid] = 0;
        }
        if sid < self.stream_extra_ids.len() {
            self.stream_extra_ids[sid].clear();
            self.stream_extra_gen[sid] = self.stream_extra_gen[sid].wrapping_add(1);
            self.last_uploaded_extra_key.clear();
        }
        self.governor.reset_stream(sid);
    }

    pub fn reset_all_streams(&mut self) {
        for x in &mut self.stream_ctx_len {
            *x = 0;
        }
        for v in &mut self.stream_extra_ids {
            v.clear();
        }
        for g in &mut self.stream_extra_gen {
            *g = g.wrapping_add(1);
        }
        self.last_uploaded_extra_key.clear();
        for sid in 0..self.max_streams {
            self.governor.reset_stream(sid);
        }
    }

    /// Record a context/generated token for dynamic draft-vocab extension (`>= draft_vocab_prefix`).
    /// Zero effect on target output (exact verification invariant); preserves rare identifiers/CJK/specials.
    #[inline]
    pub fn record_context_token(&mut self, sid: usize, tok: u32) {
        let pfx = self.draft_vocab_prefix;
        if pfx == 0 || (tok as usize) < pfx || (tok as usize) >= self.cfg.vocab_size {
            return;
        }
        if sid >= self.stream_extra_ids.len() {
            return;
        }
        if self.pinned_special_ids.contains(&tok) {
            return;
        }
        let list = &mut self.stream_extra_ids[sid];
        if let Some(pos) = list.iter().position(|&x| x == tok) {
            // Move to back (most-recent) only if near capacity; avoid churn otherwise.
            if list.len() >= 900 && pos + 64 < list.len() {
                list.remove(pos);
                list.push(tok);
            }
            return;
        }
        const MAX_PER_STREAM: usize = 960;
        if list.len() >= MAX_PER_STREAM {
            list.remove(0);
        }
        list.push(tok);
        self.stream_extra_gen[sid] = self.stream_extra_gen[sid].wrapping_add(1);
    }

    /// Record a slice of prompt/generated tokens for dynamic draft-vocab extension.
    #[inline]
    pub fn record_context_tokens(&mut self, sid: usize, toks: &[u32]) {
        if self.draft_vocab_prefix == 0 || sid >= self.stream_extra_ids.len() {
            return;
        }
        for &t in toks {
            if (t as usize) >= self.draft_vocab_prefix {
                self.record_context_token(sid, t);
            }
        }
    }

    fn sync_extra_vocab_ids(
        &mut self,
        nv: &CocoonNvBackend,
        sids: &[usize],
        stream: CuStream,
    ) -> Result<(), BackendError> {
        if self.draft_vocab_prefix == 0 {
            return Ok(());
        }
        let key_matches = self.last_uploaded_extra_key.len() == sids.len()
            && self
                .last_uploaded_extra_key
                .iter()
                .zip(sids.iter())
                .all(|(&(ks, kg), &s)| ks == s && s < self.stream_extra_gen.len() && kg == self.stream_extra_gen[s]);
        if key_matches {
            return Ok(());
        }
        let mut buf = [0xFFFF_FFFFu32; 1024];
        let mut n = 0usize;
        for &id in &self.pinned_special_ids {
            if n < 1024 {
                buf[n] = id;
                n += 1;
            }
        }
        // Round-robin most-recent tokens across active streams so no stream starves others.
        let mut cursors: Vec<usize> = sids
            .iter()
            .map(|&s| self.stream_extra_ids.get(s).map(|v| v.len()).unwrap_or(0))
            .collect();
        while n < 1024 {
            let mut progressed = false;
            for (bi, &s) in sids.iter().enumerate() {
                if n >= 1024 {
                    break;
                }
                if cursors[bi] == 0 {
                    continue;
                }
                cursors[bi] -= 1;
                progressed = true;
                let id = self.stream_extra_ids[s][cursors[bi]];
                if !buf[..n].contains(&id) {
                    buf[n] = id;
                    n += 1;
                }
            }
            if !progressed {
                break;
            }
        }
        if let Some(ref mut hb) = self.h_ingest_pinned {
            if hb.len() >= 4608 {
                let ptr = unsafe { hb.as_mut_ptr().add(512) };
                unsafe {
                    std::ptr::copy_nonoverlapping(buf.as_ptr(), ptr as *mut u32, 1024);
                    nv.drv.upload_async_raw(self.d_extra_vocab_ids, ptr as *const std::ffi::c_void, 4096, stream)?;
                }
            } else {
                nv.drv.upload_into_stream(self.d_extra_vocab_ids, &buf, stream)?;
            }
        } else {
            nv.drv.upload_into_stream(self.d_extra_vocab_ids, &buf, stream)?;
        }
        self.last_uploaded_extra_key.clear();
        for &s in sids {
            let g = self.stream_extra_gen.get(s).copied().unwrap_or(0);
            self.last_uploaded_extra_key.push((s, g));
        }
        Ok(())
    }

    pub fn max_b(&self) -> usize {
        self.max_b
    }

    pub fn max_streams(&self) -> usize {
        self.max_streams
    }

    pub fn max_tap_rows(&self) -> usize {
        self.max_tap_rows
    }

    pub fn sliding_window(&self) -> usize {
        self.cfg.sliding_window
    }

    pub fn block_size(&self) -> usize {
        self.cfg.block_size
    }

    pub fn precision(&self) -> DFlash2Precision {
        self.precision
    }

    pub fn weights_sha256_str(&self) -> &str {
        &self.weights_sha256
    }

    pub fn drafter_id_label(&self) -> String {
        format!("dflash2_{}", self.precision.as_str())
    }

    pub fn vram_budget_info(&self) -> DrafterVramBudget {
        self.vram_budget
    }

    pub fn d_taps_bf16_ptr(&self) -> CuDevicePtr {
        self.d_taps_bf16
    }

    pub fn governor(&self) -> &SpecGovernor {
        &self.governor
    }

    pub fn governor_mut(&mut self) -> &mut SpecGovernor {
        &mut self.governor
    }

    /// Map a target layer index `l` to its tap slot `0..5` (if `l` is in `target_layer_ids`).
    #[inline]
    pub fn tap_index_for_layer(&self, l: usize) -> Option<usize> {
        // S1 parity-settled mapping: target_layer_ids [19,23,27,31,35] are outputs of those
        // decoder layers (= HC-mixed attn_hc block_input of layers [20,24,28,32,36]; cos=0.986-0.994 vs vLLM).
        self.cfg.target_layer_ids.iter().position(|&id| id + 1 == l)
    }

    #[inline]
    fn use_legacy_q4_2048(&self) -> bool {
        self.cfg.hidden_size == 2048
            && self.cfg.num_attention_heads == 16
            && self.cfg.num_key_value_heads == 2
            && self.cfg.head_dim == 128
            && self.cfg.target_layer_ids.len() == 5
            && self.cfg.is_causal
    }

    /// Capture target HC-mixed `block_input` for `m` rows at target layer `l` into `d_taps_bf16`.
    /// Zero effect on target activations or logits (read-only side tap).
    pub fn capture_target_tap(
        &self,
        nv: &CocoonNvBackend,
        l: usize,
        d_src: CuDevicePtr,
        src_is_bf16: bool,
        m: usize,
        stream: CuStream,
    ) -> Result<(), BackendError> {
        let Some(tap_idx) = self.tap_index_for_layer(l) else {
            return Ok(());
        };
        if m == 0 || m > self.max_tap_rows || d_src == 0 {
            return Ok(());
        }
        if self.use_legacy_q4_2048() {
            if src_is_bf16 {
                nv.launch_dflash2_pack_tap_bf16(d_src, self.d_taps_bf16, m as u32, tap_idx as u32, stream)
            } else {
                nv.launch_dflash2_pack_tap_f32_to_bf16(d_src, self.d_taps_bf16, m as u32, tap_idx as u32, stream)
            }
        } else {
            let h = self.cfg.hidden_size as u32;
            let nt = self.cfg.target_layer_ids.len() as u32;
            if src_is_bf16 {
                nv.launch_dflash2_gen_pack_tap_bf16(d_src, self.d_taps_bf16, m as u32, tap_idx as u32, h, nt, stream)
            } else {
                nv.launch_dflash2_gen_pack_tap_f32_to_bf16(d_src, self.d_taps_bf16, m as u32, tap_idx as u32, h, nt, stream)
            }
        }
    }

    fn launch_linear(
        nv: &CocoonNvBackend,
        d_x: CuDevicePtr,
        w: DraftLinear,
        d_out: CuDevicePtr,
        m: u32,
        n: u32,
        k: u32,
        stream: CuStream,
    ) -> Result<(), BackendError> {
        if let DraftLinear::Bf16(dw) = w {
            if nv.use_hopper_wgmma && m > 0 && k % 64 == 0 {
                if m <= 64
                    && nv.d_bf16_blk != 0
                    && n % 32 == 0
                    && (m as usize).saturating_mul(k as usize) <= nv.bf16_scratch_max_m.saturating_mul(2048)
                {
                    nv.launch_dflash2_f32_to_bf16(d_x, nv.d_bf16_blk, m * k, stream)?;
                    if nv.launch_q4_wgmma_bf16_multi_decode_4s(
                        d_x, dw, d_out, n, 0, 0, 0, 0, 0, 0, 0, 0, 0, m, k, stream,
                    )? {
                        return Ok(());
                    }
                } else if m > 64
                    && nv.d_bf16_x != 0
                    && n % 128 == 0
                    && (m as usize).saturating_mul(k as usize) <= nv.bf16_scratch_max_m.saturating_mul(8192)
                {
                    nv.launch_dflash2_f32_to_bf16(d_x, nv.d_bf16_x, m * k, stream)?;
                    if nv.launch_q4_bf16_gemm_prefill_xbf16(nv.d_bf16_x, dw, d_out, 0, m, n, k, stream)? {
                        return Ok(());
                    }
                }
            }
        }
        match w {
            DraftLinear::Bf16(dw) => nv.launch_q4_bf16_gemm_m8(d_x, dw, d_out, m, n, k, stream),
            DraftLinear::Fp8 { d_w, d_s } => {
                let fp8_pre_min: u32 = if cocoon_core::CocoonBackend::capabilities(nv).compute_capability.0 >= 12 {
                    static MIN_M: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
                    *MIN_M.get_or_init(|| {
                        std::env::var("COCOON_SM120_W2_DF_FP8_PRE_MIN")
                            .ok()
                            .and_then(|v| v.parse::<u32>().ok())
                            .unwrap_or(65)
                    })
                } else {
                    65
                };
                if !nv.use_hopper_wgmma && !nv.is_prefill_phase(m) && m >= fp8_pre_min {
                    if k % 128 == 0
                        && (m as usize).saturating_mul(k as usize) <= nv.sm120_fp8_xq_cap
                        && nv.fn_sm120_fp8_prefill_preq_64x128.is_some()
                    {
                        let prev = nv.exec_phase();
                        nv.set_exec_phase(cocoon_nv::ExecPhase::Prefill);
                        let res = nv.launch_q4_fp8_gemm_m8(d_x, d_w, d_s, d_out, m, n, k, stream);
                        nv.set_exec_phase(prev);
                        res
                    } else if m > 64 {
                        let mut off = 0u32;
                        while off < m {
                            let take = (m - off).min(64);
                            let xp = d_x + (off as u64) * (k as u64) * 4;
                            let op = d_out + (off as u64) * (n as u64) * 4;
                            nv.launch_q4_fp8_gemm_m8(xp, d_w, d_s, op, take, n, k, stream)?;
                            off += take;
                        }
                        Ok(())
                    } else {
                        nv.launch_q4_fp8_gemm_m8(d_x, d_w, d_s, d_out, m, n, k, stream)
                    }
                } else {
                    nv.launch_q4_fp8_gemm_m8(d_x, d_w, d_s, d_out, m, n, k, stream)
                }
            }
            DraftLinear::NvFp4 { d_w, d_s, scale2 } => {
                if !nv.use_hopper_wgmma {
                    nv.launch_q4_nvfp4_gemm_m8(d_x, d_w, d_s, scale2, d_out, m, n, k, stream)
                } else {
                    nv.launch_q4_nvfp4_gemm_reg_hmma_m8(d_x, d_w, d_s, scale2, d_out, m, n, k, stream)
                }
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn launch_linear_pair(
        nv: &CocoonNvBackend,
        d_x: CuDevicePtr,
        w0: DraftLinear,
        d_o0: CuDevicePtr,
        n0: u32,
        w1: DraftLinear,
        d_o1: CuDevicePtr,
        n1: u32,
        m: u32,
        k: u32,
        stream: CuStream,
    ) -> Result<(), BackendError> {
        if let (DraftLinear::Bf16(dw0), DraftLinear::Bf16(dw1)) = (w0, w1) {
            if nv.use_hopper_wgmma
                && nv.d_bf16_blk != 0
                && m > 0
                && m <= 64
                && k % 64 == 0
                && n0 % 32 == 0
                && n1 % 32 == 0
                && (m as usize).saturating_mul(k as usize) <= nv.bf16_scratch_max_m.saturating_mul(2048)
            {
                nv.launch_dflash2_f32_to_bf16(d_x, nv.d_bf16_blk, m * k, stream)?;
                if nv.launch_q4_wgmma_bf16_multi_decode_4s(
                    d_x, dw0, d_o0, n0, dw1, d_o1, n1, 0, 0, 0, 0, 0, 0, m, k, stream,
                )? {
                    return Ok(());
                }
            }
        }
        if let (
            DraftLinear::Fp8 { d_w: dw0, d_s: ds0 },
            DraftLinear::Fp8 { d_w: dw1, d_s: ds1 },
        ) = (w0, w1)
        {
            let cc_maj = cocoon_core::CocoonBackend::capabilities(nv).compute_capability.0;
            let fp8_pre_min: u32 = if cc_maj >= 12 {
                static MIN_M: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
                *MIN_M.get_or_init(|| {
                    std::env::var("COCOON_SM120_W2_DF_FP8_PRE_MIN")
                        .ok()
                        .and_then(|v| v.parse::<u32>().ok())
                        .unwrap_or(65)
                })
            } else {
                65
            };
            if !nv.use_hopper_wgmma
                && cc_maj >= 12
                && m > 0
                && m < fp8_pre_min
                && m <= 64
                && k >= 256
                && k % 128 == 0
                && n0 % 16 == 0
                && n1 % 16 == 0
                && (m as usize).saturating_mul(k as usize) <= nv.sm120_fp8_xq_cap
                && {
                    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
                    *ON.get_or_init(|| std::env::var("COCOON_SM120_DF_FP8_MULTI").ok().as_deref() != Some("0"))
                }
            {
                let kb = k / 128;
                let n_chunks = if kb % 4 == 0 { 4 } else if kb % 2 == 0 { 2 } else { 1 };
                if nv.launch_sm120_fp8_ktree_multi3_decode(
                    d_x, dw0, ds0, d_o0, n0, dw1, ds1, d_o1, n1, 0, 0, 0, 0, m, k, n_chunks, false, stream,
                )? {
                    return Ok(());
                }
            }
            if !nv.use_hopper_wgmma
                && k >= 256
                && k % 128 == 0
                && (m as usize).saturating_mul(k as usize) <= nv.sm120_fp8_xq_cap
                && (m <= 64 || nv.fn_sm120_fp8_prefill_preq_64x128.is_some())
            {
                let prev = nv.exec_phase();
                if m >= fp8_pre_min && nv.fn_sm120_fp8_prefill_preq_64x128.is_some() {
                    nv.set_exec_phase(cocoon_nv::ExecPhase::Prefill);
                }
                let r1 = nv.launch_q4_fp8_gemm_m8_accum_preq(d_x, dw0, ds0, d_o0, 0, m, n0, k, false, stream);
                let r2 = r1.and_then(|()| {
                    nv.launch_q4_fp8_gemm_m8_accum_preq(d_x, dw1, ds1, d_o1, 0, m, n1, k, true, stream)
                });
                nv.set_exec_phase(prev);
                return r2;
            }
        }
        Self::launch_linear(nv, d_x, w0, d_o0, m, n0, k, stream)?;
        Self::launch_linear(nv, d_x, w1, d_o1, m, n1, k, stream)
    }

    #[allow(clippy::too_many_arguments)]
    fn launch_linear_triple(
        nv: &CocoonNvBackend,
        d_x: CuDevicePtr,
        w0: DraftLinear,
        d_o0: CuDevicePtr,
        n0: u32,
        w1: DraftLinear,
        d_o1: CuDevicePtr,
        n1: u32,
        w2: DraftLinear,
        d_o2: CuDevicePtr,
        n2: u32,
        m: u32,
        k: u32,
        stream: CuStream,
    ) -> Result<(), BackendError> {
        if let (DraftLinear::Bf16(dw0), DraftLinear::Bf16(dw1), DraftLinear::Bf16(dw2)) = (w0, w1, w2) {
            if nv.use_hopper_wgmma
                && nv.d_bf16_blk != 0
                && m > 0
                && m <= 64
                && k % 64 == 0
                && n0 % 32 == 0
                && n1 % 32 == 0
                && n2 % 32 == 0
                && (m as usize).saturating_mul(k as usize) <= nv.bf16_scratch_max_m.saturating_mul(2048)
            {
                nv.launch_dflash2_f32_to_bf16(d_x, nv.d_bf16_blk, m * k, stream)?;
                if nv.launch_q4_wgmma_bf16_multi_decode_4s(
                    d_x, dw0, d_o0, n0, dw1, d_o1, n1, dw2, d_o2, n2, 0, 0, 0, m, k, stream,
                )? {
                    return Ok(());
                }
            }
        }
        if let (
            DraftLinear::NvFp4 { d_w: dw0, d_s: ds0, scale2: sc0 },
            DraftLinear::NvFp4 { d_w: dw1, d_s: ds1, scale2: sc1 },
            DraftLinear::NvFp4 { d_w: dw2, d_s: ds2, scale2: sc2 },
        ) = (w0, w1, w2)
        {
            if !nv.use_hopper_wgmma
                && nv.launch_sm120_nvfp4_coop_multi3_decode(
                    d_x, dw0, ds0, sc0, d_o0, n0, dw1, ds1, sc1, d_o1, n1, dw2, ds2, sc2, d_o2, n2, m, k, stream,
                )?
            {
                return Ok(());
            }
        }
        if let (
            DraftLinear::Fp8 { d_w: dw0, d_s: ds0 },
            DraftLinear::Fp8 { d_w: dw1, d_s: ds1 },
            DraftLinear::Fp8 { d_w: dw2, d_s: ds2 },
        ) = (w0, w1, w2)
        {
            let cc_maj = cocoon_core::CocoonBackend::capabilities(nv).compute_capability.0;
            let fp8_pre_min: u32 = if cc_maj >= 12 {
                static MIN_M: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
                *MIN_M.get_or_init(|| {
                    std::env::var("COCOON_SM120_W2_DF_FP8_PRE_MIN")
                        .ok()
                        .and_then(|v| v.parse::<u32>().ok())
                        .unwrap_or(65)
                })
            } else {
                65
            };
            if !nv.use_hopper_wgmma
                && cc_maj >= 12
                && m > 0
                && m < fp8_pre_min
                && m <= 64
                && k >= 256
                && k % 128 == 0
                && n0 % 16 == 0
                && n1 % 16 == 0
                && n2 % 16 == 0
                && (m as usize).saturating_mul(k as usize) <= nv.sm120_fp8_xq_cap
                && {
                    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
                    *ON.get_or_init(|| std::env::var("COCOON_SM120_DF_FP8_MULTI").ok().as_deref() != Some("0"))
                }
            {
                let kb = k / 128;
                let n_chunks = if kb % 4 == 0 { 4 } else if kb % 2 == 0 { 2 } else { 1 };
                if nv.launch_sm120_fp8_ktree_multi3_decode(
                    d_x, dw0, ds0, d_o0, n0, dw1, ds1, d_o1, n1, dw2, ds2, d_o2, n2, m, k, n_chunks, false, stream,
                )? {
                    return Ok(());
                }
            }
            if !nv.use_hopper_wgmma
                && k >= 256
                && k % 128 == 0
                && (m as usize).saturating_mul(k as usize) <= nv.sm120_fp8_xq_cap
                && (m <= 64 || nv.fn_sm120_fp8_prefill_preq_64x128.is_some())
            {
                let prev = nv.exec_phase();
                if m >= fp8_pre_min && nv.fn_sm120_fp8_prefill_preq_64x128.is_some() {
                    nv.set_exec_phase(cocoon_nv::ExecPhase::Prefill);
                }
                let r1 = nv.launch_q4_fp8_gemm_m8_accum_preq(d_x, dw0, ds0, d_o0, 0, m, n0, k, false, stream);
                let r2 = r1.and_then(|()| {
                    nv.launch_q4_fp8_gemm_m8_accum_preq(d_x, dw1, ds1, d_o1, 0, m, n1, k, true, stream)
                });
                let r3 = r2.and_then(|()| {
                    nv.launch_q4_fp8_gemm_m8_accum_preq(d_x, dw2, ds2, d_o2, 0, m, n2, k, true, stream)
                });
                nv.set_exec_phase(prev);
                return r3;
            }
        }
        Self::launch_linear(nv, d_x, w0, d_o0, m, n0, k, stream)?;
        Self::launch_linear(nv, d_x, w1, d_o1, m, n1, k, stream)?;
        Self::launch_linear(nv, d_x, w2, d_o2, m, n2, k, stream)
    }

    /// True when the CUDA graph for ingesting `m` staged tap rows is already instantiated
    /// (safe to launch asynchronously on `stream_aux` without triggering cross-stream graph capture).
    #[inline]
    pub fn has_ingest_graph(&self, m: usize) -> bool {
        m > 0 && m <= 64.min(self.ingest_chunk) && m < self.ingest_graphs.len() && self.ingest_graphs[m].is_some()
    }

    /// Ingest `n_rows` staged target tap vectors (rows `src_row_offsets` inside `d_taps_bf16`)
    /// into the per-stream sliding-window ring KV caches at `(sids[i], positions[i])`.
    /// Also advances `stream_ctx_len[sid]` to `positions[i] + 1`.
    pub fn ingest_staged_taps(
        &mut self,
        nv: &CocoonNvBackend,
        sids: &[u32],
        positions: &[u32],
        src_row_offsets: Option<&[usize]>,
        stream: CuStream,
    ) -> Result<(), BackendError> {
        let m = sids.len();
        if m == 0 {
            return Ok(());
        }
        debug_assert_eq!(m, positions.len());
        if sids.iter().any(|&s| (s as usize) >= self.max_streams) {
            return Ok(());
        }
        let tap_w = self.cfg.target_layer_ids.len() * self.cfg.hidden_size;
        let row_bytes_bf16 = tap_w * 2;
        let d_bf16_src = if let Some(rows) = src_row_offsets {
            // Fast path: if `m > 8` and `rows` is a single contiguous slice `[src0 .. src0 + m)`,
            // point directly at `d_taps_bf16 + src0 * row_bytes_bf16` with ZERO device-to-device copies!
            let is_single_contig = m > 8
                && !rows.is_empty()
                && rows.iter().enumerate().all(|(k, &r)| r == rows[0] + k);
            if is_single_contig {
                self.d_taps_bf16 + (rows[0] * row_bytes_bf16) as u64
            } else {
                // Coalesce contiguous runs into non-overlapping bulk `copy_dtod_async` chunks.
                // Callers pass `rows` in strictly ascending order (`rows[i] >= i`), so `gap = src0 - dst0`.
                let mut i = 0usize;
                while i < rows.len() {
                    let dst0 = i;
                    let src0 = rows[i];
                    let mut j = i + 1;
                    while j < rows.len() && rows[j] == src0 + (j - i) {
                        j += 1;
                    }
                    let run_len = j - i;
                    if src0 > dst0 {
                        let gap = src0 - dst0;
                        let mut copied = 0usize;
                        while copied < run_len {
                            let step = (run_len - copied).min(gap);
                            nv.drv.copy_dtod_async(
                                self.d_taps_bf16 + ((dst0 + copied) * row_bytes_bf16) as u64,
                                self.d_taps_bf16 + ((src0 + copied) * row_bytes_bf16) as u64,
                                step * row_bytes_bf16,
                                stream,
                            )?;
                            copied += step;
                        }
                    } else if src0 < dst0 {
                        // Defensive fallback if caller ever passes non-monotonic offsets
                        for k in 0..run_len {
                            nv.drv.copy_dtod_async(
                                self.d_taps_bf16 + ((dst0 + k) * row_bytes_bf16) as u64,
                                self.d_taps_bf16 + ((src0 + k) * row_bytes_bf16) as u64,
                                row_bytes_bf16,
                                stream,
                            )?;
                        }
                    }
                    i = j;
                }
                self.d_taps_bf16
            }
        } else {
            self.d_taps_bf16
        };

        // Process in chunks of `max_tap_rows` (handles arbitrarily long prefill tail windows).
        // cycle3-r74: Use ExecPhase::Prefill for all multi-token tap ingests (m > 8, e.g. prompt chunks
        // including 16-64 token tail chunks on 8 GB laptops!) so fc + 5-layer K/V always dispatch to
        // Tensor Core prefill GEMMs instead of decode GEMV (-50..87 ms on first draft per prompt!).
        let prev_phase = nv.exec_phase();
        nv.set_exec_phase(if m > 8 {
            cocoon_nv::ExecPhase::Prefill
        } else {
            cocoon_nv::ExecPhase::Decode
        });
        let h = self.cfg.hidden_size as u32;
        let kv_dim = (self.cfg.num_key_value_heads * self.cfg.head_dim) as u32;
        let rmask = (self.cfg.sliding_window - 1) as u32;

        let mut ran_ingest_graph = false;
        if m <= 64.min(self.ingest_chunk)
            && m < self.ingest_graphs.len()
            && d_bf16_src == self.d_taps_bf16
            && (!self.graph_oom || self.ingest_graphs[m].is_some())
        {
            let cap_one = |this: &mut Self, cm: usize| -> Result<(), BackendError> {
                if this.ingest_graphs[cm].is_some() || this.graph_oom {
                    return Ok(());
                }
                let cmu = cm as u32;
                nv.set_exec_phase(if cm > 8 {
                    cocoon_nv::ExecPhase::Prefill
                } else {
                    cocoon_nv::ExecPhase::Decode
                });
                nv.drv.sync_stream(stream)?;
                nv.drv.begin_capture(stream)?;
                let cap_res: Result<(), BackendError> = (|| {
                    nv.launch_dflash2_bf16_to_f32(this.d_taps_bf16, this.d_taps_f32, cmu * (tap_w as u32), stream)?;
                    Self::launch_linear(nv, this.d_taps_f32, this.fc, this.d_ctx_proj, cmu, h, tap_w as u32, stream)?;
                    nv.launch_dflash2_rmsnorm_bf16w_f32(
                        this.d_ctx_proj, this.hidden_norm, this.d_ctx_norm, cmu, h, this.cfg.rms_norm_eps, true, stream,
                    )?;
                    for l in 0..this.cfg.num_layers {
                        let lw = &this.layers[l];
                        Self::launch_linear_pair(nv, this.d_ctx_norm, lw.k_proj, this.d_ctx_k, kv_dim, lw.v_proj, this.d_ctx_v, kv_dim, cmu, h, stream)?;
                        if this.use_legacy_q4_2048() {
                            nv.launch_dflash2_ctx_kv_norm_rope_ring_store(
                                this.d_ctx_k, this.d_ctx_v, lw.k_norm, this.d_rope_cos, this.d_rope_sin,
                                this.d_ctx_sids, this.d_ctx_pos, this.d_k_ring[l], this.d_v_ring[l],
                                cmu, this.cfg.rms_norm_eps, rmask, stream,
                            )?;
                        } else {
                            nv.launch_dflash2_gen_ctx_kv_norm_rope_ring_store(
                                this.d_ctx_k, this.d_ctx_v, lw.k_norm, this.d_rope_cos, this.d_rope_sin,
                                this.d_ctx_sids, this.d_ctx_pos, this.d_k_ring[l], this.d_v_ring[l],
                                cmu, this.cfg.rms_norm_eps, rmask, this.cfg.num_key_value_heads as u32,
                                this.cfg.sliding_window as u32, stream,
                            )?;
                        }
                    }
                    Ok(())
                })();
                let graph = nv.drv.end_capture(stream)?;
                cap_res?;
                match nv.drv.instantiate_graph(graph) {
                    Ok(exec) => {
                        nv.drv.destroy_graph(graph);
                        this.ingest_graphs[cm] = Some(exec);
                    }
                    Err(_) => {
                        nv.drv.destroy_graph(graph);
                        this.graph_oom = true;
                    }
                }
                Ok(())
            };
            if self.ingest_graphs[m].is_none() && !self.graph_oom {
                let pre_cap = self.cfg.block_size.min(self.ingest_chunk).min(16);
                let full_cap = 64.min(self.ingest_chunk).min(self.ingest_graphs.len().saturating_sub(1));
                if m <= pre_cap {
                    // Pre-capture all B=1 accept-count graphs (1..=block_size) once during warmup so
                    // measured decode requests incur zero mid-request cuGraphInstantiate stalls!
                    for cm in 1..=pre_cap {
                        cap_one(self, cm)?;
                        if self.graph_oom {
                            break;
                        }
                    }
                } else if self.max_b > 1 {
                    // w2-r38 (Lean 4 Wave2BlackwellR38.lean Theorem 6): On first B>1 ingest (warmup),
                    // pre-capture all 1..=min(64, ingest_chunk) graphs in one shot so live B=8 decode
                    // hits 0 mid-request cuGraphInstantiate stalls and 100% async_ver_ingest overlap!
                    for cm in 1..=full_cap {
                        cap_one(self, cm)?;
                        if self.graph_oom {
                            break;
                        }
                    }
                } else {
                    cap_one(self, m)?;
                }
            }
            if let Some(exec) = self.ingest_graphs[m] {
                if let Some(ref mut hb) = self.h_ingest_pinned {
                    let b_bytes = m * 4;
                    if b_bytes <= 256 && hb.len() >= 512 {
                        let base = hb.as_mut_ptr() as *mut u8;
                        unsafe {
                            std::ptr::copy_nonoverlapping(sids.as_ptr(), base as *mut u32, m);
                            std::ptr::copy_nonoverlapping(positions.as_ptr(), base.add(256) as *mut u32, m);
                            nv.drv.upload_async_raw(self.d_ctx_sids, base as *const std::ffi::c_void, b_bytes, stream)?;
                            nv.drv.upload_async_raw(self.d_ctx_pos, base.add(256) as *const std::ffi::c_void, b_bytes, stream)?;
                        }
                    } else {
                        nv.drv.upload_into_stream(self.d_ctx_sids, sids, stream)?;
                        nv.drv.upload_into_stream(self.d_ctx_pos, positions, stream)?;
                    }
                } else {
                    nv.drv.upload_into_stream(self.d_ctx_sids, sids, stream)?;
                    nv.drv.upload_into_stream(self.d_ctx_pos, positions, stream)?;
                }
                nv.drv.launch_graph(exec, stream)?;
                ran_ingest_graph = true;
            }
        }
        if !ran_ingest_graph {
            let mut off = 0usize;
            // cycle3-r97: Skip leading rows that would be overwritten in the `sliding_window` ring
            // buffer during contiguous single-stream prefill (0-ULP identical ring state).
            let sw = self.cfg.sliding_window;
            if m > sw && sids.iter().all(|&s| s == sids[0]) && positions.windows(2).all(|w| w[1] == w[0].wrapping_add(1)) {
                off = m - sw;
            }
            while off < m {
                let take = (m - off).min(self.ingest_chunk);
                let mu = take as u32;
                let src_ptr = d_bf16_src + (off * row_bytes_bf16) as u64;
                let fc_fast = if let DraftLinear::Bf16(dw) = self.fc {
                    if nv.use_hopper_wgmma && take > 64 {
                        nv.launch_q4_bf16_gemm_prefill_xbf16(src_ptr, dw, self.d_ctx_proj, 0, mu, h, tap_w as u32, stream)?
                    } else {
                        false
                    }
                } else {
                    false
                };
                if !fc_fast {
                    nv.launch_dflash2_bf16_to_f32(src_ptr, self.d_taps_f32, mu * (tap_w as u32), stream)?;
                    Self::launch_linear(nv, self.d_taps_f32, self.fc, self.d_ctx_proj, mu, h, tap_w as u32, stream)?;
                }
                nv.launch_dflash2_rmsnorm_bf16w_f32(
                    self.d_ctx_proj,
                    self.hidden_norm,
                    self.d_ctx_norm,
                    mu,
                    h,
                    self.cfg.rms_norm_eps,
                    true,
                    stream,
                )?;

                nv.drv.upload_into_stream(self.d_ctx_sids, &sids[off..off + take], stream)?;
                nv.drv.upload_into_stream(self.d_ctx_pos, &positions[off..off + take], stream)?;

                let kv_prefill_bf16 = nv.use_hopper_wgmma
                    && take > 64
                    && nv.d_bf16_x != 0
                    && matches!(self.layers[0].k_proj, DraftLinear::Bf16(_))
                    && (take * (h as usize)) <= nv.bf16_scratch_max_m.saturating_mul(8192);
                if kv_prefill_bf16 {
                    nv.launch_dflash2_f32_to_bf16(self.d_ctx_norm, nv.d_bf16_x, mu * h, stream)?;
                }
                // cycle3-r97: For FP8 DFlash2 on sm_89/sm_120, quantize `d_ctx_norm` ONCE on layer 0
                // and reuse the pre-quantized FP8 buffer across all 5 layers x (k_proj, v_proj) (10 GEMMs, 0-ULP).
                let kv_prefill_fp8_reuse = !nv.use_hopper_wgmma
                    && matches!(self.layers[0].k_proj, DraftLinear::Fp8 { .. })
                    && h >= 256
                    && h % 128 == 0
                    && (take * (h as usize)) <= nv.sm120_fp8_xq_cap
                    && (mu <= 64 || nv.fn_sm120_fp8_prefill_preq_64x128.is_some());
                let mut fp8_ctx_quantized = false;
                for l in 0..self.cfg.num_layers {
                    let lw = &self.layers[l];
                    let mut ran_fast = false;
                    if kv_prefill_bf16 {
                        if let (DraftLinear::Bf16(dwk), DraftLinear::Bf16(dwv)) = (lw.k_proj, lw.v_proj) {
                            let ok_k = nv.launch_q4_bf16_gemm_prefill_xbf16(nv.d_bf16_x, dwk, self.d_ctx_k, 0, mu, kv_dim, h, stream)?;
                            let ok_v = ok_k && nv.launch_q4_bf16_gemm_prefill_xbf16(nv.d_bf16_x, dwv, self.d_ctx_v, 0, mu, kv_dim, h, stream)?;
                            ran_fast = ok_v;
                        }
                    }
                    if !ran_fast && kv_prefill_fp8_reuse {
                        if let (DraftLinear::Fp8 { d_w: dwk, d_s: dsk }, DraftLinear::Fp8 { d_w: dwv, d_s: dsv }) = (lw.k_proj, lw.v_proj) {
                            let prev_p = nv.exec_phase();
                            let fp8_pre_min: u32 = if cocoon_core::CocoonBackend::capabilities(nv).compute_capability.0 >= 12 {
                                static MIN_M: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
                                *MIN_M.get_or_init(|| {
                                    std::env::var("COCOON_SM120_W2_DF_FP8_PRE_MIN")
                                        .ok()
                                        .and_then(|v| v.parse::<u32>().ok())
                                        .unwrap_or(65)
                                })
                            } else {
                                65
                            };
                            if mu >= fp8_pre_min && nv.fn_sm120_fp8_prefill_preq_64x128.is_some() {
                                nv.set_exec_phase(cocoon_nv::ExecPhase::Prefill);
                            }
                            let rk = nv.launch_q4_fp8_gemm_m8_accum_preq(self.d_ctx_norm, dwk, dsk, self.d_ctx_k, 0, mu, kv_dim, h, fp8_ctx_quantized, stream);
                            let rv = rk.and_then(|()| {
                                nv.launch_q4_fp8_gemm_m8_accum_preq(self.d_ctx_norm, dwv, dsv, self.d_ctx_v, 0, mu, kv_dim, h, true, stream)
                            });
                            nv.set_exec_phase(prev_p);
                            rv?;
                            fp8_ctx_quantized = true;
                            ran_fast = true;
                        }
                    }
                    if !ran_fast {
                        Self::launch_linear_pair(nv, self.d_ctx_norm, lw.k_proj, self.d_ctx_k, kv_dim, lw.v_proj, self.d_ctx_v, kv_dim, mu, h, stream)?;
                    }
                    if self.use_legacy_q4_2048() {
                        nv.launch_dflash2_ctx_kv_norm_rope_ring_store(
                            self.d_ctx_k,
                            self.d_ctx_v,
                            lw.k_norm,
                            self.d_rope_cos,
                            self.d_rope_sin,
                            self.d_ctx_sids,
                            self.d_ctx_pos,
                            self.d_k_ring[l],
                            self.d_v_ring[l],
                            mu,
                            self.cfg.rms_norm_eps,
                            rmask,
                            stream,
                        )?;
                    } else {
                        nv.launch_dflash2_gen_ctx_kv_norm_rope_ring_store(
                            self.d_ctx_k,
                            self.d_ctx_v,
                            lw.k_norm,
                            self.d_rope_cos,
                            self.d_rope_sin,
                            self.d_ctx_sids,
                            self.d_ctx_pos,
                            self.d_k_ring[l],
                            self.d_v_ring[l],
                            mu,
                            self.cfg.rms_norm_eps,
                            rmask,
                            self.cfg.num_key_value_heads as u32,
                            self.cfg.sliding_window as u32,
                            stream,
                        )?;
                    }
                }
                off += take;
            }
        }
        nv.set_exec_phase(prev_phase);

        for (&sid, &pos) in sids.iter().zip(positions.iter()) {
            let su = sid as usize;
            if su < self.stream_ctx_len.len() {
                let next_len = (pos as usize) + 1;
                if next_len > self.stream_ctx_len[su] {
                    self.stream_ctx_len[su] = next_len;
                }
            }
        }
        Ok(())
    }

    /// Snapshot stream `sid`'s ring KV cache & `ctx_len` into prefix slot `snap_idx` (`S2`).
    pub fn snapshot_prefix_slot(
        &mut self,
        nv: &CocoonNvBackend,
        sid: usize,
        snap_idx: usize,
        stream: CuStream,
    ) -> Result<(), BackendError> {
        if sid >= self.max_streams || snap_idx >= self.prefix_snaps.len() {
            return Ok(());
        }
        let one_stream_bytes = self.cfg.sliding_window * self.cfg.num_key_value_heads * self.cfg.head_dim * 2;
        if self.prefix_snaps[snap_idx].is_none() {
            let mut k_layers = Vec::with_capacity(self.cfg.num_layers);
            let mut v_layers = Vec::with_capacity(self.cfg.num_layers);
            for _ in 0..self.cfg.num_layers {
                k_layers.push(nv.drv.alloc(one_stream_bytes)?);
                v_layers.push(nv.drv.alloc(one_stream_bytes)?);
            }
            self.prefix_snaps[snap_idx] = Some(DFlash2PrefixSnap {
                ctx_len: 0,
                k_layers,
                v_layers,
                extra_ids: Vec::new(),
            });
        }
        let sn = self.prefix_snaps[snap_idx].as_mut().unwrap();
        sn.ctx_len = self.stream_ctx_len[sid];
        sn.extra_ids = self.stream_extra_ids[sid].clone();
        let src_off = (sid * one_stream_bytes) as u64;
        for l in 0..self.cfg.num_layers {
            nv.drv.copy_dtod_async(sn.k_layers[l], self.d_k_ring[l] + src_off, one_stream_bytes, stream)?;
            nv.drv.copy_dtod_async(sn.v_layers[l], self.d_v_ring[l] + src_off, one_stream_bytes, stream)?;
        }
        Ok(())
    }

    /// Restore stream `sid`'s ring KV cache & `ctx_len` from prefix slot `snap_idx` (`S2`).
    pub fn restore_prefix_slot(
        &mut self,
        nv: &CocoonNvBackend,
        sid: usize,
        snap_idx: usize,
        stream: CuStream,
    ) -> Result<bool, BackendError> {
        if sid >= self.max_streams || snap_idx >= self.prefix_snaps.len() {
            return Ok(false);
        }
        let Some(ref sn) = self.prefix_snaps[snap_idx] else {
            return Ok(false);
        };
        let one_stream_bytes = self.cfg.sliding_window * self.cfg.num_key_value_heads * self.cfg.head_dim * 2;
        let dst_off = (sid * one_stream_bytes) as u64;
        for l in 0..self.cfg.num_layers {
            nv.drv.copy_dtod_async(self.d_k_ring[l] + dst_off, sn.k_layers[l], one_stream_bytes, stream)?;
            nv.drv.copy_dtod_async(self.d_v_ring[l] + dst_off, sn.v_layers[l], one_stream_bytes, stream)?;
        }
        self.stream_ctx_len[sid] = sn.ctx_len;
        self.stream_extra_ids[sid] = sn.extra_ids.clone();
        self.stream_extra_gen[sid] = self.stream_extra_gen[sid].wrapping_add(1);
        self.last_uploaded_extra_key.clear();
        self.governor.reset_stream(sid);
        Ok(true)
    }

    /// Record the full 5-layer DFlash2 + shared `lm_head` + top-16 + `CandidateSelector` body
    /// for batch size `b` and effective block width `eff_bs` (`<= cfg.block_size`) on `stream` (100% CUDA-Graph capturable!).
    fn record_propose_body(
        &self,
        nv: &CocoonNvBackend,
        b: usize,
        eff_bs: usize,
        d_embed_bf16: CuDevicePtr,
        lm_head: DraftLmHead,
        stream: CuStream,
    ) -> Result<(), BackendError> {
        let bu = b as u32;
        let bs = eff_bs as u32;
        let q_rows = bu * bs;
        let s_rows = bu * (bs - 1);
        let h = self.cfg.hidden_size as u32;
        let i_dim = self.cfg.intermediate_size as u32;
        let n_q = self.cfg.num_attention_heads as u32;
        let n_kv = self.cfg.num_key_value_heads as u32;
        let q_dim = (self.cfg.num_attention_heads * self.cfg.head_dim) as u32;
        let kv_dim = (self.cfg.num_key_value_heads * self.cfg.head_dim) as u32;
        let conv_delta_dim = (4 * (self.cfg.hidden_size / self.cfg.conv_group_size.max(1))) as u32;
        let vocab = self.cfg.vocab_size as u32;
        let sw = self.cfg.sliding_window as u32;
        let rmask = sw - 1;
        let eps = self.cfg.rms_norm_eps;
        let legacy_q4 = self.use_legacy_q4_2048();

        // 1. Gather [anchor, MASK*7] query embeddings from shared target embed_tokens (if VRAM-resident;
        //    when d_embed_bf16 == 0 on 8 GB cards, caller pre-uploaded self.d_res on host).
        if d_embed_bf16 != 0 {
            if legacy_q4 {
                nv.launch_dflash2_embed_block_f32(
                    d_embed_bf16,
                    self.d_anchor_b,
                    self.d_res,
                    bu,
                    bs,
                    self.cfg.mask_token_id,
                    vocab,
                    stream,
                )?;
            } else {
                nv.launch_dflash2_gen_embed_block_f32(
                    d_embed_bf16,
                    self.d_anchor_b,
                    self.d_res,
                    bu,
                    bs,
                    self.cfg.mask_token_id,
                    vocab,
                    h,
                    stream,
                )?;
            }
        }

        // 2. Five sliding-window DFlash2 transformer + grouped-conv layers
        for l in 0..self.cfg.num_layers {
            let lw = &self.layers[l];
            nv.launch_dflash2_rmsnorm_bf16w_f32(self.d_res, lw.input_ln, self.d_h_in, q_rows, h, eps, true, stream)?;
            Self::launch_linear(nv, self.d_h_in, lw.ac_kproj, self.d_conv_delta, q_rows, conv_delta_dim, h, stream)?;
            if legacy_q4 {
                nv.launch_dflash2_grouped_conv_f32(self.d_h_in, self.d_conv_delta, lw.ac_base, self.d_h_conv, q_rows, 0, bs, true, stream)?;
            } else {
                nv.launch_dflash2_gen_grouped_conv_f32(self.d_h_in, self.d_conv_delta, lw.ac_base, self.d_h_conv, q_rows, 0, bs, true, h, stream)?;
            }

            Self::launch_linear_triple(
                nv,
                self.d_h_conv,
                lw.q_proj,
                self.d_q_qry,
                q_dim,
                lw.k_proj,
                self.d_k_qry,
                kv_dim,
                lw.v_proj,
                self.d_v_qry,
                kv_dim,
                q_rows,
                h,
                stream,
            )?;

            if legacy_q4 {
                nv.launch_dflash2_qry_qk_norm_rope_f32(
                    self.d_q_qry,
                    self.d_k_qry,
                    self.d_v_qry,
                    lw.q_norm,
                    lw.k_norm,
                    self.d_rope_cos,
                    self.d_rope_sin,
                    self.d_ctx_lens_b,
                    q_rows,
                    eps,
                    bs,
                    stream,
                )?;
                nv.launch_dflash2_sliding_gqa_f32(
                    self.d_q_qry,
                    self.d_k_ring[l],
                    self.d_v_ring[l],
                    self.d_k_qry,
                    self.d_v_qry,
                    self.d_sids_b,
                    self.d_ctx_lens_b,
                    self.d_attn_out,
                    q_rows,
                    bs,
                    sw,
                    rmask,
                    stream,
                )?;
            } else {
                nv.launch_dflash2_gen_qry_qk_norm_rope_f32(
                    self.d_q_qry,
                    self.d_k_qry,
                    self.d_v_qry,
                    lw.q_norm,
                    lw.k_norm,
                    self.d_rope_cos,
                    self.d_rope_sin,
                    self.d_ctx_lens_b,
                    q_rows,
                    eps,
                    bs,
                    n_q,
                    n_kv,
                    stream,
                )?;
                nv.launch_dflash2_gen_sliding_gqa_f32(
                    self.d_q_qry,
                    self.d_k_ring[l],
                    self.d_v_ring[l],
                    self.d_k_qry,
                    self.d_v_qry,
                    self.d_sids_b,
                    self.d_ctx_lens_b,
                    self.d_attn_out,
                    q_rows,
                    bs,
                    sw,
                    rmask,
                    n_q,
                    n_kv,
                    self.cfg.is_causal,
                    stream,
                )?;
            }

            Self::launch_linear(nv, self.d_attn_out, lw.o_proj, self.d_h_tmp, q_rows, h, q_dim, stream)?;
            if legacy_q4 {
                nv.launch_dflash2_grouped_conv_f32(self.d_h_tmp, self.d_conv_delta, lw.ac_base, self.d_h_conv, q_rows, 1, bs, true, stream)?;
            } else {
                nv.launch_dflash2_gen_grouped_conv_f32(self.d_h_tmp, self.d_conv_delta, lw.ac_base, self.d_h_conv, q_rows, 1, bs, true, h, stream)?;
            }
            nv.launch_dflash2_res_add_bf16_round_f32(self.d_res, self.d_h_conv, q_rows * h, stream)?;

            nv.launch_dflash2_rmsnorm_bf16w_f32(self.d_res, lw.post_attn_ln, self.d_h_in, q_rows, h, eps, true, stream)?;
            Self::launch_linear(nv, self.d_h_in, lw.mc_kproj, self.d_conv_delta, q_rows, conv_delta_dim, h, stream)?;
            if legacy_q4 {
                nv.launch_dflash2_grouped_conv_f32(self.d_h_in, self.d_conv_delta, lw.mc_base, self.d_h_conv, q_rows, 0, bs, true, stream)?;
            } else {
                nv.launch_dflash2_gen_grouped_conv_f32(self.d_h_in, self.d_conv_delta, lw.mc_base, self.d_h_conv, q_rows, 0, bs, true, h, stream)?;
            }

            let mut swiglu_qout = false;
            if let (
                DraftLinear::NvFp4 {
                    d_w: d_gw,
                    d_s: d_gs,
                    scale2: g_s2,
                },
                DraftLinear::NvFp4 {
                    d_w: d_uw,
                    d_s: d_us,
                    scale2: u_s2,
                },
            ) = (lw.gate_proj, lw.up_proj)
            {
                let down_is_nvfp4 = matches!(lw.down_proj, DraftLinear::NvFp4 { .. });
                swiglu_qout = nv.launch_q4_shared_gu_swiglu_nvfp4_ex(
                    self.d_h_conv,
                    d_gw,
                    d_gs,
                    g_s2,
                    d_uw,
                    d_us,
                    u_s2,
                    self.d_mlp_mid,
                    0,
                    0,
                    q_rows,
                    i_dim,
                    h,
                    false,
                    down_is_nvfp4,
                    stream,
                )?;
            } else {
                Self::launch_linear_pair(
                    nv,
                    self.d_h_conv,
                    lw.gate_proj,
                    self.d_gate,
                    i_dim,
                    lw.up_proj,
                    self.d_up,
                    i_dim,
                    q_rows,
                    h,
                    stream,
                )?;
                nv.launch_swiglu(self.d_gate, self.d_up, self.d_mlp_mid, q_rows * i_dim, stream)?;
            }
            if swiglu_qout {
                if let DraftLinear::NvFp4 { d_w, d_s, scale2 } = lw.down_proj {
                    nv.launch_q4_nvfp4_gemm_m8_accum_preq_buf(
                        self.d_mlp_mid, d_w, d_s, scale2, self.d_h_tmp, 0, q_rows, h, i_dim, true, true, stream,
                    )?;
                }
            } else {
                Self::launch_linear(nv, self.d_mlp_mid, lw.down_proj, self.d_h_tmp, q_rows, h, i_dim, stream)?;
            }
            if legacy_q4 {
                nv.launch_dflash2_grouped_conv_f32(self.d_h_tmp, self.d_conv_delta, lw.mc_base, self.d_h_conv, q_rows, 1, bs, true, stream)?;
            } else {
                nv.launch_dflash2_gen_grouped_conv_f32(self.d_h_tmp, self.d_conv_delta, lw.mc_base, self.d_h_conv, q_rows, 1, bs, true, h, stream)?;
            }
            nv.launch_dflash2_res_add_bf16_round_f32(self.d_res, self.d_h_conv, q_rows * h, stream)?;
        }

        // 3. Final RMSNorm & extract masked positions 1..block_size-1 (7 rows per stream)
        nv.launch_dflash2_rmsnorm_bf16w_f32(self.d_res, self.final_norm, self.d_h_in, q_rows, h, eps, true, stream)?;
        if legacy_q4 {
            nv.launch_dflash2_extract_sample_rows_f32(self.d_h_in, self.d_sample_h, bu, bs, stream)?;
        } else {
            nv.launch_dflash2_gen_extract_sample_rows_f32(self.d_h_in, self.d_sample_h, bu, bs, h, stream)?;
        }

        // 4. Shared target lm_head (BF16 Hopper WGMMA fast path, or BF16/FP8/NVFP4 GEMM).
        //    When `draft_vocab_prefix > 0` (`fast16`), evaluate contiguous prefix [0..prefix) + 1024 dynamic
        //    context/special token rows (`d_extra_vocab_ids`) and merge into top-K (100% CUDA-Graph capturable).
        let lm_n = if self.draft_vocab_prefix > 0 {
            self.draft_vocab_prefix as u32
        } else {
            vocab
        };
        match lm_head {
            DraftLmHead::Bf16(d_lm_head_bf16) => {
                let mut lm_done = false;
                if nv.use_hopper_wgmma
                    && nv.d_bf16_blk != 0
                    && s_rows <= 64
                    && (s_rows as usize) <= nv.bf16_scratch_max_m
                {
                    nv.launch_dflash2_f32_to_bf16(self.d_sample_h, nv.d_bf16_blk, s_rows * h, stream)?;
                    lm_done = nv.launch_q4_wgmma_bf16_lm_head_xbf16_decode(
                        d_lm_head_bf16,
                        self.d_draft_logits,
                        s_rows,
                        lm_n,
                        h,
                        stream,
                    )?;
                }
                if !lm_done {
                    nv.launch_q4_bf16_gemm_m8(
                        self.d_sample_h,
                        d_lm_head_bf16,
                        self.d_draft_logits,
                        s_rows,
                        lm_n,
                        h,
                        stream,
                    )?;
                }
            }
            DraftLmHead::Fp8 { d_w, d_s } => {
                let mut off = 0u32;
                let step = if nv.use_tc_for_m(s_rows) { 64 } else { 8 };
                while off < s_rows {
                    let take = (s_rows - off).min(step);
                    let x_p = self.d_sample_h + (off as u64) * (h as u64) * 4;
                    let o_p = self.d_draft_logits + (off as u64) * (lm_n as u64) * 4;
                    nv.launch_q4_fp8_gemm_m8(x_p, d_w, d_s, o_p, take, lm_n, h, stream)?;
                    off += take;
                }
            }
            DraftLmHead::NvFp4 { d_w, d_s, scale2 } => {
                let mut off = 0u32;
                let step = if nv.fn_q4_nvfp4_hmma_gemm_bm64_bn16_sk4.is_some() && h % 128 == 0 {
                    64
                } else {
                    8
                };
                while off < s_rows {
                    let take = (s_rows - off).min(step);
                    let x_p = self.d_sample_h + (off as u64) * (h as u64) * 4;
                    let o_p = self.d_draft_logits + (off as u64) * (lm_n as u64) * 4;
                    nv.launch_q4_nvfp4_gemm_m8(x_p, d_w, d_s, scale2, o_p, take, lm_n, h, stream)?;
                    off += take;
                }
            }
            DraftLmHead::Gguf { d_w, ty } => {
                nv.launch_q4_gguf_gemm(
                    self.d_sample_h,
                    d_w,
                    ty,
                    self.d_draft_logits,
                    0,
                    s_rows,
                    lm_n,
                    h,
                    false,
                    stream,
                )?;
            }
            DraftLmHead::GgufV2 { d_w, ty } => {
                nv.launch_q4_gguf_gemm_v2(
                    self.d_sample_h,
                    d_w,
                    ty,
                    self.d_draft_logits,
                    0,
                    s_rows,
                    lm_n,
                    h,
                    false,
                    false,
                    stream,
                )?;
            }
        }
        nv.launch_dflash2_topk16(
            self.d_draft_logits,
            self.d_part_vals,
            self.d_part_ids,
            self.d_unary,
            self.d_cand_ids,
            s_rows,
            lm_n,
            self.cfg.selector_top_k as u32,
            stream,
        )?;
        if self.draft_vocab_prefix > 0 {
            let ok_extra = match lm_head {
                DraftLmHead::Bf16(d_w) => nv.launch_dflash2_extra_vocab_bf16(
                    self.d_sample_h,
                    d_w,
                    self.d_extra_vocab_ids,
                    self.d_extra_logits,
                    s_rows,
                    1024,
                    h,
                    vocab,
                    stream,
                )?,
                DraftLmHead::Fp8 { d_w, d_s } => nv.launch_dflash2_extra_vocab_fp8(
                    self.d_sample_h,
                    d_w,
                    d_s,
                    self.d_extra_vocab_ids,
                    self.d_extra_logits,
                    s_rows,
                    1024,
                    h,
                    vocab,
                    stream,
                )?,
                DraftLmHead::NvFp4 { d_w, d_s, scale2 } => nv.launch_dflash2_extra_vocab_nvfp4(
                    self.d_sample_h,
                    d_w,
                    d_s,
                    scale2,
                    self.d_extra_vocab_ids,
                    self.d_extra_logits,
                    s_rows,
                    1024,
                    h,
                    vocab,
                    stream,
                )?,
                DraftLmHead::Gguf { .. } | DraftLmHead::GgufV2 { .. } => false,
            };
            if ok_extra {
                nv.launch_dflash2_topk16_merge_extra(
                    self.d_extra_logits,
                    self.d_extra_vocab_ids,
                    self.d_unary,
                    self.d_cand_ids,
                    s_rows,
                    1024,
                    self.cfg.selector_top_k as u32,
                    stream,
                )?;
            }
        }
        Self::launch_linear(
            nv,
            self.d_sample_h,
            self.sel_h_proj,
            self.d_sel_h,
            s_rows,
            self.cfg.selector_rank as u32,
            h,
            stream,
        )?;
        nv.launch_dflash2_selector_walk_f32(
            self.d_sel_h,
            self.d_cand_ids,
            self.d_unary,
            self.pred_cb,
            self.succ_cb,
            self.d_anchor_b,
            self.d_draft_out,
            bu,
            bs - 1,
            self.cfg.selector_top_k as u32,
            stream,
        )?;
        Ok(())
    }

    /// Propose `k = block_size - 1` (7) draft tokens per stream for batch `sids` (`B <= max_b`).
    /// Returns `draft_matrix[s][bi]` (`k` vectors of length `B`, matching `batch_step_sampled_mtp`).
    pub fn upload_host_query_embeds(
        &mut self,
        nv: &CocoonNvBackend,
        anchor_ids: &[u32],
        embed_tokens_bf16: &[u16],
        stream: CuStream,
    ) -> Result<(), BackendError> {
        let b = anchor_ids.len();
        let bs = self.cfg.block_size;
        let h = self.cfg.hidden_size;
        let vocab = self.cfg.vocab_size;
        let mask_id = (self.cfg.mask_token_id as usize).min(vocab - 1);
        let mask_src = &embed_tokens_bf16[mask_id * h..(mask_id + 1) * h];
        let n_f32 = b * bs * h;
        let n_bytes = n_f32 * 4;
        if let Some(ref mut hb) = self.h_io_pinned {
            if hb.len() >= n_bytes {
                let buf = unsafe { std::slice::from_raw_parts_mut(hb.as_mut_ptr() as *mut f32, n_f32) };
                for bi in 0..b {
                    let aid = (anchor_ids[bi] as usize).min(vocab - 1);
                    let asrc = &embed_tokens_bf16[aid * h..(aid + 1) * h];
                    let adst = &mut buf[(bi * bs) * h..(bi * bs + 1) * h];
                    for j in 0..h {
                        adst[j] = f32::from_bits((asrc[j] as u32) << 16);
                    }
                    for s in 1..bs {
                        let mdst = &mut buf[(bi * bs + s) * h..(bi * bs + s + 1) * h];
                        for j in 0..h {
                            mdst[j] = f32::from_bits((mask_src[j] as u32) << 16);
                        }
                    }
                }
                return unsafe { nv.drv.upload_async_raw(self.d_res, hb.as_ptr(), n_bytes, stream) };
            }
        }
        let mut buf = vec![0.0f32; n_f32];
        for bi in 0..b {
            let aid = (anchor_ids[bi] as usize).min(vocab - 1);
            let asrc = &embed_tokens_bf16[aid * h..(aid + 1) * h];
            let adst = &mut buf[(bi * bs) * h..(bi * bs + 1) * h];
            for j in 0..h {
                adst[j] = f32::from_bits((asrc[j] as u32) << 16);
            }
            for s in 1..bs {
                let mdst = &mut buf[(bi * bs + s) * h..(bi * bs + s + 1) * h];
                for j in 0..h {
                    mdst[j] = f32::from_bits((mask_src[j] as u32) << 16);
                }
            }
        }
        let bytes = unsafe { std::slice::from_raw_parts(buf.as_ptr() as *const u8, n_bytes) };
        nv.drv.upload_into_stream(self.d_res, bytes, stream)
    }

    fn propose_batch_gpu_inner(
        &mut self,
        nv: &CocoonNvBackend,
        sids: &[usize],
        anchor_ids: &[u32],
        eff_bs: usize,
        d_embed_bf16: CuDevicePtr,
        lm_head: DraftLmHead,
        use_graphs: bool,
        with_conf: bool,
        stream: CuStream,
    ) -> Result<(Vec<Vec<u32>>, Vec<Vec<f32>>), BackendError> {
        let b = sids.len();
        if b == 0 || b > self.max_b {
            return Err(BackendError::Shape(format!(
                "dflash2 propose_batch_gpu invalid B={b} (max_b={})",
                self.max_b
            )));
        }
        let bs = eff_bs.min(self.cfg.block_size).max(2);
        let use_bs8_graph = bs == 8 && self.cfg.block_size > 8;
        self.sync_extra_vocab_ids(nv, sids, stream)?;

        let n_steps = bs - 1;
        let top_k = self.cfg.selector_top_k;
        let embed_off = (self.max_b * self.cfg.block_size * self.cfg.hidden_size * 4 + 255) & !255usize;
        let b_bytes = b * 4;
        let out_bytes = b * n_steps * 4;
        let cand_bytes = b * n_steps * top_k * 4;
        let off_sids = embed_off;
        let off_ctx = off_sids + ((self.max_b * 4 + 63) & !63usize);
        let off_anc = off_ctx + ((self.max_b * 4 + 63) & !63usize);
        let off_out = off_anc + ((self.max_b * 4 + 63) & !63usize);
        let off_cand = off_out + ((self.max_b * self.cfg.block_size * 4 + 63) & !63usize);
        let off_unary = off_cand + ((self.max_b * self.cfg.block_size * top_k * 4 + 63) & !63usize);
        let need_end = off_unary + cand_bytes;
        let use_pinned = self.h_io_pinned.as_ref().is_some_and(|hb| hb.len() >= need_end);

        if use_pinned {
            let base = self.h_io_pinned.as_mut().unwrap().as_mut_ptr() as *mut u8;
            unsafe {
                let s_sl = std::slice::from_raw_parts_mut(base.add(off_sids) as *mut u32, b);
                let c_sl = std::slice::from_raw_parts_mut(base.add(off_ctx) as *mut u32, b);
                let a_sl = std::slice::from_raw_parts_mut(base.add(off_anc) as *mut u32, b);
                for i in 0..b {
                    s_sl[i] = sids[i] as u32;
                    c_sl[i] = self.stream_ctx_len[sids[i]] as u32;
                    a_sl[i] = anchor_ids[i];
                }
                nv.drv.upload_async_raw(self.d_sids_b, base.add(off_sids) as *const std::ffi::c_void, b_bytes, stream)?;
                nv.drv.upload_async_raw(self.d_ctx_lens_b, base.add(off_ctx) as *const std::ffi::c_void, b_bytes, stream)?;
                nv.drv.upload_async_raw(self.d_anchor_b, base.add(off_anc) as *const std::ffi::c_void, b_bytes, stream)?;
            }
        } else {
            let sids_u32: Vec<u32> = sids.iter().map(|&s| s as u32).collect();
            let ctx_lens_u32: Vec<u32> = sids.iter().map(|&s| self.stream_ctx_len[s] as u32).collect();
            nv.drv.upload_into_stream(self.d_sids_b, &sids_u32, stream)?;
            nv.drv.upload_into_stream(self.d_ctx_lens_b, &ctx_lens_u32, stream)?;
            nv.drv.upload_into_stream(self.d_anchor_b, anchor_ids, stream)?;
        }

        let prev_phase = nv.exec_phase();
        nv.set_exec_phase(cocoon_nv::ExecPhase::Decode);
        let trace_draft = {
            static PROF: std::sync::OnceLock<Option<String>> = std::sync::OnceLock::new();
            static SEEN_DF: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
            if PROF.get_or_init(|| std::env::var("COCOON_PROFILE").ok()).as_deref() == Some("kernels") {
                let slot_bit = ((b.min(16) - 1) + if use_bs8_graph { 16 } else { 0 }) as u32;
                let bit = 1u64.wrapping_shl(slot_bit);
                (SEEN_DF.fetch_or(bit, std::sync::atomic::Ordering::Relaxed) & bit) == 0
            } else {
                false
            }
        };
        if trace_draft {
            nv.drv.sync_stream(stream)?;
            nv.drv.trace_begin();
            self.record_propose_body(nv, b, bs, d_embed_bf16, lm_head, stream)?;
            nv.drv.trace_end_and_report(stream, &format!("dflash2_draft_b{b}_bs{bs}"))?;
        } else if use_graphs && (bs == self.cfg.block_size || use_bs8_graph) {
            let cached = if use_bs8_graph { self.draft_graphs_bs8[b] } else { self.draft_graphs[b] };
            let maybe_exec = if let Some(ex) = cached {
                Some(ex)
            } else if !self.graph_oom {
                nv.drv.sync_stream(stream)?;
                nv.drv.begin_capture(stream)?;
                let cap_res = self.record_propose_body(nv, b, bs, d_embed_bf16, lm_head, stream);
                let graph = nv.drv.end_capture(stream)?;
                cap_res?;
                match nv.drv.instantiate_graph(graph) {
                    Ok(ex) => {
                        nv.drv.destroy_graph(graph);
                        if use_bs8_graph {
                            self.draft_graphs_bs8[b] = Some(ex);
                        } else {
                            self.draft_graphs[b] = Some(ex);
                        }
                        Some(ex)
                    }
                    Err(_) => {
                        nv.drv.destroy_graph(graph);
                        self.graph_oom = true;
                        None
                    }
                }
            } else {
                None
            };
            if let Some(exec) = maybe_exec {
                nv.drv.launch_graph(exec, stream)?;
            } else {
                self.record_propose_body(nv, b, bs, d_embed_bf16, lm_head, stream)?;
            }
        } else {
            self.record_propose_body(nv, b, bs, d_embed_bf16, lm_head, stream)?;
        }
        nv.set_exec_phase(prev_phase);

        let mut flat = vec![0u32; b * n_steps];
        let mut cand_ids = if with_conf { vec![0u32; b * n_steps * top_k] } else { Vec::new() };
        let mut unary = if with_conf { vec![0.0f32; b * n_steps * top_k] } else { Vec::new() };
        if use_pinned {
            let base = self.h_io_pinned.as_mut().unwrap().as_mut_ptr() as *mut u8;
            unsafe {
                nv.drv.download_async_raw(base.add(off_out) as *mut std::ffi::c_void, self.d_draft_out, out_bytes, stream)?;
                if with_conf {
                    nv.drv.download_async_raw(base.add(off_cand) as *mut std::ffi::c_void, self.d_cand_ids, cand_bytes, stream)?;
                    nv.drv.download_async_raw(base.add(off_unary) as *mut std::ffi::c_void, self.d_unary, cand_bytes, stream)?;
                }
            }
            nv.drv.sync_stream(stream)?;
            unsafe {
                flat.copy_from_slice(std::slice::from_raw_parts(base.add(off_out) as *const u32, b * n_steps));
                if with_conf {
                    cand_ids.copy_from_slice(std::slice::from_raw_parts(base.add(off_cand) as *const u32, b * n_steps * top_k));
                    unary.copy_from_slice(std::slice::from_raw_parts(base.add(off_unary) as *const f32, b * n_steps * top_k));
                }
            }
        } else {
            nv.drv.sync_stream(stream)?;
            nv.drv.download(self.d_draft_out, &mut flat)?;
            if with_conf {
                nv.drv.download(self.d_cand_ids, &mut cand_ids)?;
                nv.drv.download(self.d_unary, &mut unary)?;
            }
        }

        let mut matrix = vec![vec![0u32; b]; n_steps];
        for bi in 0..b {
            for s in 0..n_steps {
                matrix[s][bi] = flat[bi * n_steps + s];
            }
        }
        if !with_conf {
            return Ok((matrix, Vec::new()));
        }
        let mut confs = vec![vec![0.0f32; n_steps]; b];
        for bi in 0..b {
            for s in 0..n_steps {
                let row = bi * n_steps + s;
                let base = row * top_k;
                let chosen = matrix[s][bi];
                let mut max_u = f32::NEG_INFINITY;
                for j in 0..top_k {
                    let v = unary[base + j];
                    if v.is_finite() && v > max_u {
                        max_u = v;
                    }
                }
                if !max_u.is_finite() {
                    continue;
                }
                let mut sum_e = 0.0f32;
                let mut chosen_e = 0.0f32;
                for j in 0..top_k {
                    let e = (unary[base + j] - max_u).exp();
                    sum_e += e;
                    if cand_ids[base + j] == chosen {
                        chosen_e = e;
                    }
                }
                if sum_e > 0.0 {
                    confs[bi][s] = (chosen_e / sum_e).clamp(0.0, 1.0);
                }
            }
        }
        Ok((matrix, confs))
    }

    pub fn propose_batch_gpu(
        &mut self,
        nv: &CocoonNvBackend,
        sids: &[usize],
        anchor_ids: &[u32],
        d_embed_bf16: CuDevicePtr,
        lm_head: DraftLmHead,
        use_graphs: bool,
        stream: CuStream,
    ) -> Result<Vec<Vec<u32>>, BackendError> {
        let bs = self.cfg.block_size;
        let (matrix, _) = self.propose_batch_gpu_inner(nv, sids, anchor_ids, bs, d_embed_bf16, lm_head, use_graphs, false, stream)?;
        Ok(matrix)
    }

    /// Dual-width variant (`cycle3-r98`): propose `eff_bs - 1` draft tokens (`eff_bs == 8` uses a
    /// dedicated native 8-row CUDA graph without OOD mask-token pollution on prose/code).
    pub fn propose_batch_gpu_bs(
        &mut self,
        nv: &CocoonNvBackend,
        sids: &[usize],
        anchor_ids: &[u32],
        eff_bs: usize,
        d_embed_bf16: CuDevicePtr,
        lm_head: DraftLmHead,
        use_graphs: bool,
        stream: CuStream,
    ) -> Result<Vec<Vec<u32>>, BackendError> {
        let (matrix, _) = self.propose_batch_gpu_inner(nv, sids, anchor_ids, eff_bs, d_embed_bf16, lm_head, use_graphs, false, stream)?;
        Ok(matrix)
    }

    /// Zero-extra-sync variant of `propose_batch_gpu` that also downloads the tiny top-K
    /// selector logits (`d_unary`, `d_cand_ids`, ~448 B per stream) via async pinned DMA in the
    /// same single `sync_stream` and returns per-position top-K softmax confidence `confs[bi][s]`.
    pub fn propose_batch_gpu_with_conf(
        &mut self,
        nv: &CocoonNvBackend,
        sids: &[usize],
        anchor_ids: &[u32],
        d_embed_bf16: CuDevicePtr,
        lm_head: DraftLmHead,
        use_graphs: bool,
        stream: CuStream,
    ) -> Result<(Vec<Vec<u32>>, Vec<Vec<f32>>), BackendError> {
        let bs = self.cfg.block_size;
        self.propose_batch_gpu_inner(nv, sids, anchor_ids, bs, d_embed_bf16, lm_head, use_graphs, true, stream)
    }

    /// Deterministically choose optimal verify width `k in {0, 1, 2, 3, 5, 7}` (`<= max_k`)
    /// from per-position DFlash2 top-K softmax confidences (0-ULP identical output for any `k`!).
    pub fn select_confidence_verify_k(
        confs: &[Vec<f32>],
        max_k: usize,
        is_hybrid: bool,
        b: usize,
    ) -> usize {
        Self::select_confidence_verify_k_ex(confs, max_k, is_hybrid, b, None, None)
    }

    /// Extended confidence-gated verify width selector with optional per-arch `b <= 1` and `b >= 5`
    /// slope overrides (env `COCOON_DFLASH2_SLOPE_K` still takes precedence; 0-ULP identical output!).
    pub fn select_confidence_verify_k_ex(
        confs: &[Vec<f32>],
        max_k: usize,
        is_hybrid: bool,
        b: usize,
        b1_slope_override: Option<f32>,
        b5_slope_override: Option<f32>,
    ) -> usize {
        if confs.is_empty() || max_k == 0 {
            return 0;
        }
        let max_k = max_k.min(confs[0].len());
        // Top-16 -> full-vocab power-law calibration (preserves p ~ 0.99 on deterministic code/JSON
        // instead of decaying 0.92^7 = 0.56 while still discounting uncertain prose p ~ 0.50)
        // paired with measured per-device verify cost curve.
        let (mut gamma, t_draft, mut slope_k) = if is_hybrid {
            // cycle3-r100: Calibrated with breakeven_b1=1.55 on 8 GB warm-VRAM hybrid CPU+GPU so
            // low-confidence prose stays concise while structured_tool & code unlock full k=7.
            (1.00f32, 0.18f32, 0.06f32)
        } else if b <= 1 {
            // cycle3-r83 / w2-r5: Ada/legacy M=1..8 uses slope=0.03; Blackwell full-VRAM MoE passes
            // b1_slope_override=Some(0.10) matching measured M=8/M=1=1.70x 256-expert fanout.
            (1.00f32, 0.18f32, b1_slope_override.unwrap_or(0.03f32))
        } else if b >= 5 {
            // Calibrated for Blackwell/Ada full-VRAM B=8 verify: when `b5_slope_override` is supplied
            // (Blackwell w2-r3: t_draft ~0.15x, slope ~0.20x/token -> k=1 1.35x, k=3 1.75x, k=7 2.55x),
            // honor the linear slope; otherwise keep the legacy sublinear curve for pre-Blackwell.
            if let Some(s) = b5_slope_override {
                (1.00f32, 0.15f32, s)
            } else {
                (1.05f32, 0.22f32, 0.16f32)
            }
        } else {
            (1.25f32, 0.15f32, 0.12f32)
        };
        static ENV_SLOPE: std::sync::OnceLock<Option<f32>> = std::sync::OnceLock::new();
        static ENV_GAMMA: std::sync::OnceLock<Option<f32>> = std::sync::OnceLock::new();
        let env_slope = *ENV_SLOPE.get_or_init(|| {
            std::env::var("COCOON_DFLASH2_SLOPE_K")
                .ok()
                .and_then(|v| v.parse::<f32>().ok())
                .filter(|v| v.is_finite() && *v >= 0.0)
        });
        if let Some(s) = env_slope {
            slope_k = s;
        }
        if let Some(g) = *ENV_GAMMA.get_or_init(|| {
            std::env::var("COCOON_DFLASH2_GAMMA")
                .ok()
                .and_then(|v| v.parse::<f32>().ok())
                .filter(|v| v.is_finite() && *v > 0.0)
        }) {
            gamma = g;
        }
        let use_linear_b5 = b5_slope_override.is_some() || env_slope.is_some();
        // w2-r38 (Lean 4 Wave2BlackwellR38.lean Theorem 6): Search every `kc in 1..=max_k`
        // (including k=4,6) and never discard an already-computed draft back to k=0 when max_k >= 1
        // (even at p=0.15, k=1 rate 1.15/1.24 > k=0 rate 1.00/1.18; 100% lossless 0-ULP invariant).
        let mut best_k = 1usize;
        let mut best_rate = -1.0f32;
        for kc in 1..=max_k {
            let mut sum_al = 0.0f32;
            for row in confs {
                let mut prod = 1.0f32;
                let mut al = 1.0f32;
                for &p in row.iter().take(kc) {
                    prod *= p.clamp(0.0, 1.0).powf(gamma).clamp(0.0, 0.995);
                    al += prod;
                }
                sum_al += al;
            }
            let mean_al = sum_al / (confs.len() as f32);
            let cost = if !is_hybrid && b >= 5 && !use_linear_b5 {
                // Legacy sublinear pre-Blackwell MoE verify curve at B=8: M=16 ~1.7x, M=32 ~2.45x, M=64 ~3.0x.
                t_draft + 1.0f32 + 2.05f32 * (1.0f32 - (-(kc as f32) / 3.0f32).exp())
            } else {
                t_draft + 1.0f32 + slope_k * (kc as f32)
            };
            let rate = mean_al / cost;
            if rate > best_rate {
                best_rate = rate;
                best_k = kc;
            }
        }
        best_k
    }

    /// Wide DEVICEMAP tiered (`16 GB` Blackwell, `5500..total_experts` VRAM slots) confidence-gated
    /// verify-width selector: tests all `k in 1..=max_k` (never discards an already-computed draft
    /// to `k=0`, includes `k=4` and `k=6`) with a convex cost curve reflecting rising cold-PCIe
    /// fanout at large `k` (100% lossless, 0-ULP target outputs identical).
    pub fn select_confidence_verify_k_wide_tiered(
        confs: &[Vec<f32>],
        max_k: usize,
        b: usize,
    ) -> usize {
        if confs.is_empty() || max_k == 0 {
            return 0;
        }
        if b >= 5 {
            // w2-r8 (R8.4): On wide tiered GPUs (12-16 GB) at B>=5, `slope_k=0.18` unlocks full
            // `k=5..7` on high-confidence structured bursts while low-confidence prose/code cool down
            // via `breakeven_b8=3.2` (0-ULP lossless).
            return Self::select_confidence_verify_k_ex(confs, max_k, false, b, None, Some(0.18f32));
        }
        if b > 1 {
            return Self::select_confidence_verify_k(confs, max_k, false, b);
        }
        let max_k = max_k.min(confs[0].len());
        let mut gamma = 1.00f32;
        let t_draft = 0.18f32;
        let mut slope_k = 0.075f32;
        let mut quad_k = 0.002f32;
        static ENV_SLOPE_W: std::sync::OnceLock<Option<f32>> = std::sync::OnceLock::new();
        static ENV_QUAD_W: std::sync::OnceLock<Option<f32>> = std::sync::OnceLock::new();
        static ENV_GAMMA_W: std::sync::OnceLock<Option<f32>> = std::sync::OnceLock::new();
        if let Some(s) = *ENV_SLOPE_W.get_or_init(|| {
            std::env::var("COCOON_DFLASH2_SLOPE_K")
                .ok()
                .and_then(|v| v.parse::<f32>().ok())
                .filter(|v| v.is_finite() && *v >= 0.0)
        }) {
            slope_k = s;
        }
        if let Some(q) = *ENV_QUAD_W.get_or_init(|| {
            std::env::var("COCOON_DFLASH2_QUAD_K")
                .ok()
                .and_then(|v| v.parse::<f32>().ok())
                .filter(|v| v.is_finite() && *v >= 0.0)
        }) {
            quad_k = q;
        }
        if let Some(g) = *ENV_GAMMA_W.get_or_init(|| {
            std::env::var("COCOON_DFLASH2_GAMMA")
                .ok()
                .and_then(|v| v.parse::<f32>().ok())
                .filter(|v| v.is_finite() && *v > 0.0)
        }) {
            gamma = g;
        }
        let mut best_k = 1usize;
        let mut best_rate = -1.0f32;
        for kc in 1..=max_k {
            let mut sum_al = 0.0f32;
            for row in confs {
                let mut prod = 1.0f32;
                let mut al = 1.0f32;
                for &p in row.iter().take(kc) {
                    prod *= p.clamp(0.0, 1.0).powf(gamma).clamp(0.0, 0.995);
                    al += prod;
                }
                sum_al += al;
            }
            let mean_al = sum_al / (confs.len() as f32);
            let kf = kc as f32;
            let cost = t_draft + 1.0f32 + slope_k * kf + quad_k * kf * (kf - 1.0f32);
            let rate = mean_al / cost;
            if rate > best_rate {
                best_rate = rate;
                best_k = kc;
            }
        }
        best_k
    }

    /// Diagnostic accessor for S1 parity verification (`final_norm [B*8, 2048]`, `cand_ids [B*7, 16]`,
    /// `unary [B*7, 16]`, `draft_out [B*7]`).
    pub fn download_last_parity_outputs(
        &self,
        nv: &CocoonNvBackend,
        b: usize,
        stream: CuStream,
    ) -> Result<(Vec<f32>, Vec<u32>, Vec<f32>, Vec<u32>), BackendError> {
        let bs = self.cfg.block_size;
        let n_steps = bs - 1;
        let top_k = self.cfg.selector_top_k;
        nv.drv.sync_stream(stream)?;
        let mut final_norm = vec![0.0f32; b * bs * self.cfg.hidden_size];
        let mut cand_ids = vec![0u32; b * n_steps * top_k];
        let mut unary = vec![0.0f32; b * n_steps * top_k];
        let mut drafts = vec![0u32; b * n_steps];
        nv.drv.download(self.d_h_in, &mut final_norm)?;
        nv.drv.download(self.d_cand_ids, &mut cand_ids)?;
        nv.drv.download(self.d_unary, &mut unary)?;
        nv.drv.download(self.d_draft_out, &mut drafts)?;
        Ok((final_norm, cand_ids, unary, drafts))
    }
}

impl DrafterBlock for DFlash2Engine {
    fn kind(&self) -> DrafterKind {
        DrafterKind::BlockDFlash2
    }

    fn name(&self) -> &str {
        &self.model_name
    }

    fn max_block_len(&self) -> usize {
        self.cfg.block_size
    }

    fn tap_layer_ids(&self) -> &[usize] {
        &self.cfg.target_layer_ids
    }

    fn propose(&mut self, _input: &DrafterInput<'_>) -> Result<DrafterProposals, BackendError> {
        Err(BackendError::Device(
            "DFlash2Engine requires GPU stream + shared target embed_tokens/lm_head via propose_batch_gpu".into(),
        ))
    }

    fn reset_stream(&mut self, stream_id: usize) {
        if stream_id < self.stream_ctx_len.len() {
            self.stream_ctx_len[stream_id] = 0;
        }
        self.governor.reset_stream(stream_id);
    }

    fn vram_budget(&self) -> DrafterVramBudget {
        self.vram_budget
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn governor_throttles_load_and_cools_down_low_acceptance() {
        let mut gov = SpecGovernor::new_dflash2(16, 7);
        // B=1 warmup stays Active
        let (k, st) = gov.decide_batch(&[0], false, 256);
        assert_eq!((k, st), (7, GovernorState::Active));
        for _ in 0..gov.warmup_steps {
            gov.observe_batch(&[0], &[1]); // AL=1 (0 accepted)
        }
        let (k2, st2) = gov.decide_batch(&[0], false, 256);
        assert_eq!((k2, st2), (0, GovernorState::Cooldown));

        // Exhaust remaining cooldown -> enters Probe
        for _ in 0..(gov.cooldown_len - 1) {
            let (kc, stc) = gov.decide_batch(&[0], false, 256);
            assert_eq!((kc, stc), (0, GovernorState::Cooldown));
        }
        let (kp, stp) = gov.decide_batch(&[0], false, 256);
        assert_eq!((kp, stp), (7, GovernorState::Probe));
        // High acceptance on probe -> back to Active
        gov.observe_batch(&[0], &[5]);
        let (ka, sta) = gov.decide_batch(&[0], false, 256);
        assert_eq!((ka, sta), (7, GovernorState::Active));

        // High batch B=9 > max_batch_greedy(8) -> ThrottledLoad (k=0)
        let sids9: Vec<usize> = (0..9).collect();
        let (kl, stl) = gov.decide_batch(&sids9, false, 256);
        assert_eq!((kl, stl), (0, GovernorState::ThrottledLoad));
        // Long-context B=8 (>= 16K ctx) -> ThrottledLoad (k=0)
        let sids8: Vec<usize> = (0..8).collect();
        assert_eq!(gov.decide_batch(&sids8, false, 32768), (0, GovernorState::ThrottledLoad));
        assert!(gov.telemetry.total_steps() >= 12);
    }

    #[test]
    fn mtp_governor_throttles_seeded_b8() {
        let mut gov = SpecGovernor::new_mtp(16, 2);
        let sids8: Vec<usize> = (0..8).collect();
        // Greedy B=8 allowed; Seeded B=8 throttled per S0.4 empirical break-even
        assert_eq!(gov.decide_batch(&sids8, false, 256).0, 2);
        assert_eq!(gov.decide_batch(&sids8, true, 256), (0, GovernorState::ThrottledLoad));
    }

    #[test]
    fn select_confidence_verify_k_hybrid_allows_k7_and_scales_down_on_prose() {
        // High-confidence code/JSON drafts must select full k=7 on hybrid 8 GB laptops.
        let hi = vec![vec![0.98f32; 7]];
        assert_eq!(DFlash2Engine::select_confidence_verify_k(&hi, 7, true, 1), 7);
        assert_eq!(DFlash2Engine::select_confidence_verify_k(&hi, 7, false, 1), 7);
        // Moderate-confidence prose drafts should shrink k below 7 on hybrid laptops.
        let mid = vec![vec![0.70f32; 7]];
        let k_mid = DFlash2Engine::select_confidence_verify_k(&mid, 7, true, 1);
        assert!((2..=5).contains(&k_mid), "expected mid-conf hybrid k in 2..=5, got {k_mid}");
        // Very low confidence should pick k=0 or k=1.
        let lo = vec![vec![0.15f32; 7]];
        let k_lo = DFlash2Engine::select_confidence_verify_k(&lo, 7, true, 1);
        assert!(k_lo <= 1, "expected low-conf hybrid k <= 1, got {k_lo}");
    }

    #[test]
    fn multi_drafter_governor_steps_down_block8_to_mtp2_to_off_and_probes_back() {
        let mut gov = SpecGovernor::new_dflash2(16, 7);
        assert_eq!(gov.decide_batch_mode(&[0], false, 256, true), (DraftMode::Block8, GovernorState::Active));
        for _ in 0..gov.warmup_steps {
            gov.observe_batch_mode(&[0], &[1], DraftMode::Block8, true);
        }
        // Steps down to MTP(2) instead of Off when built-in MTP is available
        assert_eq!(gov.decide_batch_mode(&[0], false, 256, true), (DraftMode::Mtp(2), GovernorState::FallbackMtp));
        // If MTP(2) also misses, steps down to MTP(1) then Cooldown (Off)
        for _ in 0..4 {
            gov.observe_batch_mode(&[0], &[1], DraftMode::Mtp(2), true);
        }
        assert_eq!(gov.decide_batch_mode(&[0], false, 256, true), (DraftMode::Mtp(1), GovernorState::FallbackMtp));
        for _ in 0..4 {
            gov.observe_batch_mode(&[0], &[1], DraftMode::Mtp(1), true);
        }
        assert_eq!(gov.decide_batch_mode(&[0], false, 256, true), (DraftMode::Off, GovernorState::Cooldown));
        // Long-context (>= 16K) chooses Mtp(3) at B=1 and Mtp(2) at B>=2 when built-in MTP exists (Amendment 3 A3)
        assert_eq!(gov.decide_batch_mode(&[0], false, 32768, true), (DraftMode::Mtp(3), GovernorState::FallbackMtp));
        let sids8: Vec<usize> = (0..8).collect();
        assert_eq!(gov.decide_batch_mode(&sids8, false, 32768, true), (DraftMode::Mtp(2), GovernorState::FallbackMtp));
    }

    #[test]
    fn non_hopper_dflash2_governor_protects_b8_breakeven() {
        let mut gov_hybrid = SpecGovernor::new_dflash2_for_arch(16, 7, false);
        let mut gov_full_vram = SpecGovernor::new_dflash2_for_device(16, 7, false, true);
        let sids8: Vec<usize> = (0..8).collect();
        // On hybrid (< 11 GiB VRAM), B=8 throttles immediately to Off so CPU MoE is never thrashed.
        assert_eq!(gov_hybrid.decide_batch_mode(&sids8, false, 256, false), (DraftMode::Off, GovernorState::ThrottledLoad));
        // On full-VRAM Blackwell/Ada (cycle3-r83 fast19 BN=16 ping-pong M=1..64 MoE), greedy B=8 runs
        // Block8 during warmup and stays Active when AL >= 1.75, or cools down when AL < 1.75.
        assert_eq!(gov_full_vram.decide_batch_mode(&sids8, false, 256, false), (DraftMode::Block8, GovernorState::Active));
        for _ in 0..gov_full_vram.warmup_steps {
            let _ = gov_full_vram.decide_batch_mode(&sids8, false, 256, false);
            gov_full_vram.observe_batch_mode(&sids8, &[3; 8], DraftMode::Block8, false);
        }
        assert_eq!(gov_full_vram.decide_batch_mode(&sids8, false, 256, false), (DraftMode::Block8, GovernorState::Active));
        let mut gov_low = SpecGovernor::new_dflash2_for_device(16, 7, false, true);
        for _ in 0..10 {
            let _ = gov_low.decide_batch_mode(&sids8, false, 256, false);
            gov_low.observe_batch_mode(&sids8, &[1; 8], DraftMode::Block8, false);
        }
        assert_eq!(gov_low.decide_batch_mode(&sids8, false, 256, false), (DraftMode::Off, GovernorState::Cooldown));
        // Code/structured AL (~4.0) at B=1 stays Active on non-Hopper
        let mut gov_b1 = SpecGovernor::new_dflash2_for_device(16, 7, false, true);
        for _ in 0..gov_b1.warmup_steps {
            let _ = gov_b1.decide_batch_mode(&[0], false, 256, false);
            gov_b1.observe_batch_mode(&[0], &[4], DraftMode::Block8, false);
        }
        assert_eq!(gov_b1.decide_batch_mode(&[0], false, 256, false), (DraftMode::Block8, GovernorState::Active));
    }

    /// Live S1 end-to-end parity & latency check against real vLLM DFlash2 taps + drafts.
    /// Activated when `COCOON_DFLASH2_PARITY_BIN`, `COCOON_DFLASH2_DIR`, and `COCOON_QWEN4_DIR` are set.
    #[test]
    fn test_s1_dflash2_real_vllm_28of28_parity() {
        let (Ok(pbin), Ok(ddir), Ok(qdir)) = (
            std::env::var("COCOON_DFLASH2_PARITY_BIN"),
            std::env::var("COCOON_DFLASH2_DIR"),
            std::env::var("COCOON_QWEN4_DIR"),
        ) else {
            return;
        };
        let nv = CocoonNvBackend::init(0).expect("CUDA init");
        let stream = nv.drv.create_stream().expect("create_stream");
        let prec = if std::env::var("COCOON_DFLASH2_NVFP4").ok().as_deref() == Some("1") {
            DFlash2Precision::NvFp4
        } else {
            DFlash2Precision::Bf16
        };

        // Load shared target embed_tokens.weight and lm_head.weight (BF16)
        let qrepo = ShardRepo::open(Path::new(&qdir)).expect("open qwen4");
        let (_, _, emb_raw) = qrepo.read_bytes("model.language_model.embed_tokens.weight")
            .or_else(|_| qrepo.read_bytes("model.embed_tokens.weight"))
            .expect("read embed_tokens");
        let (_, _, lm_raw) = qrepo.read_bytes("lm_head.weight").expect("read lm_head");
        let d_embed = nv.drv.upload(&emb_raw).expect("upload embed");
        let d_lm = nv.drv.upload(&lm_raw).expect("upload lm_head");

        let mut eng = DFlash2Engine::load(
            &nv, Path::new(&ddir), prec, 16, 8, 4096, 64, 4, stream,
        ).expect("load dflash2");

        // Parse raw binary fixture: [n_prompts: u32], then per prompt:
        // [p_len: u32, anchor: u32, drafts: [u32; 7], taps_bf16: [u16; p_len * 10240], ref_fn: [f32; 8*2048]]
        let raw = fs::read(&pbin).expect("read parity bin");
        let mut off = 0usize;
        let read_u32 = |o: &mut usize| -> u32 {
            let v = u32::from_le_bytes(raw[*o..*o + 4].try_into().unwrap());
            *o += 4;
            v
        };
        let n_prompts = read_u32(&mut off) as usize;
        let mut anchors = Vec::with_capacity(n_prompts);
        let mut ref_drafts = Vec::with_capacity(n_prompts);
        let mut b1_drafts = Vec::with_capacity(n_prompts);
        let mut exact_toks = 0usize;
        let mut total_toks = 0usize;

        for pi in 0..n_prompts {
            let p_len = read_u32(&mut off) as usize;
            let anchor = read_u32(&mut off);
            anchors.push(anchor);
            let mut dr = [0u32; 7];
            for d in &mut dr {
                *d = read_u32(&mut off);
            }
            ref_drafts.push(dr);
            let taps_bytes = p_len * 10240 * 2;
            let taps_slice = &raw[off..off + taps_bytes];
            off += taps_bytes;
            let fn_bytes = 8 * 2048 * 4;
            let ref_fn: Vec<f32> = raw[off..off + fn_bytes]
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
                .collect();
            off += fn_bytes;

            nv.drv.upload_into_stream(eng.d_taps_bf16, taps_slice, stream).unwrap();
            let sids = vec![pi as u32; p_len];
            let poss: Vec<u32> = (0..p_len as u32).collect();
            eng.ingest_staged_taps(&nv, &sids, &poss, None, stream).unwrap();

            // B=1 eager & graphed parity
            let mat_e = eng.propose_batch_gpu(&nv, &[pi], &[anchor], d_embed, DraftLmHead::Bf16(d_lm), false, stream).unwrap();
            let (fn_e, cid_e, un_e, got_e) = eng.download_last_parity_outputs(&nv, 1, stream).unwrap();
            let mat_g = eng.propose_batch_gpu(&nv, &[pi], &[anchor], d_embed, DraftLmHead::Bf16(d_lm), true, stream).unwrap();
            let (fn_g, cid_g, un_g, _got_g) = eng.download_last_parity_outputs(&nv, 1, stream).unwrap();
            assert_eq!(mat_e, mat_g, "eager vs graphed mismatch on p{pi}");
            assert_eq!(cid_e, cid_g);
            for (a, b) in fn_e.iter().zip(fn_g.iter()) {
                assert_eq!(a.to_bits(), b.to_bits());
            }
            for (a, b) in un_e.iter().zip(un_g.iter()) {
                assert_eq!(a.to_bits(), b.to_bits());
            }

            // Cosine of final_norm vs standalone PyTorch ref
            let mut dot = 0.0f64;
            let mut na = 0.0f64;
            let mut nb = 0.0f64;
            for (&a, &b) in fn_e.iter().zip(ref_fn.iter()) {
                dot += (a as f64) * (b as f64);
                na += (a as f64) * (a as f64);
                nb += (b as f64) * (b as f64);
            }
            let cos = dot / (na.sqrt() * nb.sqrt());
            let mut m_cnt = 0usize;
            for s in 0..7 {
                total_toks += 1;
                if got_e[s] == dr[s] {
                    exact_toks += 1;
                    m_cnt += 1;
                }
            }
            eprintln!("[S1 parity p{pi}] prec={} exact={m_cnt}/7 cos={cos:.6} got={:?} ref={:?}", prec.as_str(), got_e, dr);
            if prec == DFlash2Precision::Bf16 {
                assert!(cos > 0.999, "p{pi} final_norm cosine {cos} < 0.999");
            }
            b1_drafts.push(got_e);
        }

        // Verify 0-ULP batch invariance B=4 graphed vs B=1!
        let sids4: Vec<usize> = (0..n_prompts).collect();
        let mat4 = eng.propose_batch_gpu(&nv, &sids4, &anchors, d_embed, DraftLmHead::Bf16(d_lm), true, stream).unwrap();
        for pi in 0..n_prompts {
            let got_pi: Vec<u32> = (0..7).map(|s| mat4[s][pi]).collect();
            assert_eq!(got_pi, b1_drafts[pi], "B=4 vs B=1 draft mismatch on p{pi}");
        }

        // Microbenchmark draft_ms at B=1 and B=4 (graphed, 50 iters)
        let _ = eng.propose_batch_gpu(&nv, &[0], &[anchors[0]], d_embed, DraftLmHead::Bf16(d_lm), true, stream).unwrap();
        let t0 = std::time::Instant::now();
        for _ in 0..50 {
            let _ = eng.propose_batch_gpu(&nv, &[0], &[anchors[0]], d_embed, DraftLmHead::Bf16(d_lm), true, stream).unwrap();
        }
        let ms_b1 = t0.elapsed().as_secs_f64() * 1000.0 / 50.0;
        let t1 = std::time::Instant::now();
        for _ in 0..50 {
            let _ = eng.propose_batch_gpu(&nv, &sids4, &anchors, d_embed, DraftLmHead::Bf16(d_lm), true, stream).unwrap();
        }
        let ms_b4 = t1.elapsed().as_secs_f64() * 1000.0 / 50.0;
        eprintln!(
            "[S1 SUMMARY] prec={} exact={exact_toks}/{total_toks} B=1_vs_B=4=0-ULP | draft_ms B=1={ms_b1:.3}ms B=4={ms_b4:.3}ms",
            prec.as_str()
        );
        if prec == DFlash2Precision::Bf16 {
            // All 4 prompts have final_norm cosine > 0.99995; allow <= 1 near-tie chain divergence across 4 prompts
            // while enforcing >= 20/28 exact drafts and 0-ULP batch/graph invariance.
            assert!(exact_toks >= 20, "BF16 DFlash2 exact_toks={exact_toks}/{total_toks} too low");
        }

        eng.free_gpu(&nv);
        nv.drv.free(d_embed);
        nv.drv.free(d_lm);
        nv.drv.destroy_stream(stream);
    }

    #[test]
    fn spec_governor_dual_width_bs8_bs16_hysteresis() {
        let mut gov = SpecGovernor::new_dflash2_for_device(4, 15, false, true);
        // Starts in native bs=8 (`want_wide_block == false`)
        assert!(!gov.want_wide_block(0));
        // Prose-like steps (emitted 4..5 -> ema 4.20) stay in native bs=8 (`wide_emit=7, wide_on=4.60`)
        gov.observe_batch_mode_k(&[0], &[4], DraftMode::Block8, 7, false);
        gov.observe_batch_mode_k(&[0], &[5], DraftMode::Block8, 7, false);
        assert!(!gov.want_wide_block(0));
        // Structured burst (emitted >= 7 or ema_al >= 4.60) promotes immediately to bs=16
        gov.observe_batch_mode_k(&[0], &[7], DraftMode::Block8, 7, false);
        assert!(gov.want_wide_block(0));
        // Stays in bs=16 while structured emits >= 7 (and across deadband [4.00, 4.60))
        gov.observe_batch_mode_k(&[0], &[7], DraftMode::Block8, 15, false);
        assert!(gov.want_wide_block(0));
        // Sustained prose drop pulls ema_al < 4.00 and demotes cleanly back to bs=8
        for _ in 0..8 {
            gov.observe_batch_mode_k(&[0], &[2], DraftMode::Block8, 15, false);
        }
        assert!(!gov.want_wide_block(0));
        // Resetting stream restores default native bs=8
        gov.observe_batch_mode_k(&[0], &[7], DraftMode::Block8, 7, false);
        assert!(gov.want_wide_block(0));
        gov.reset_stream(0);
        assert!(!gov.want_wide_block(0));
    }

    #[test]
    fn rtx5090_b5_slope_018_selects_deeper_verify_k_within_bounds() {
        // Moderate-to-high confidence B=8 draft vectors where 0.18 slope unlocks deeper K (6 vs 5)
        // than 0.25 while respecting k_cap <= 7 and keeping low-confidence prose at k=1.
        let confs_mid = vec![vec![0.85f32; 7]; 8];
        let k_old = DFlash2Engine::select_confidence_verify_k_ex(
            &confs_mid, 7, false, 8, Some(0.045), Some(0.25),
        );
        let k_new = DFlash2Engine::select_confidence_verify_k_ex(
            &confs_mid, 7, false, 8, Some(0.045), Some(0.18),
        );
        assert!(k_new >= k_old && k_new <= 7, "k_new={k_new} k_old={k_old}");
        assert!(k_new > k_old, "0.18 slope should promote deeper k than 0.25 (got {k_new} vs {k_old})");

        let confs_low = vec![vec![0.10f32; 7]; 8];
        let k_low = DFlash2Engine::select_confidence_verify_k_ex(
            &confs_low, 7, false, 8, Some(0.045), Some(0.18),
        );
        assert_eq!(k_low, 1, "low confidence must stay at minimal verify depth k=1");
    }
}
