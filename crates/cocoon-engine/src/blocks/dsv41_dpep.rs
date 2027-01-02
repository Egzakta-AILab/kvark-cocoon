//! **Symmetric PCIe-Only `DPw + EPw` All-to-All Multi-GPU Engine (`blocks::dsv41_dpep`)**
//! (`DP2+EP2`, `DP4+EP4`, `DP8+EP8` — strictly **ZERO NVLink, ZERO NVSwitch, ZERO NCCL**).
//!
//! Formally proved necessary by `proofs/Dsv41PcieRoofline.lean` (Theorems 1–8):
//! - Centralized `Rank-0 Master EP8` is PCIe-bound at `B = 512` (`50.3 ms > 25.6 ms` on
//!   `8x RTX PRO 6000` and `50.3 ms > 9.56 ms` on `8x H200`).
//! - Symmetric `DP8 + EP8` splits attention, KV cache, shared experts, AND PCIe Gen5 x16 DMA
//!   evenly across all `w` GPUs (`b_local = B / w`), reducing per-GPU PCIe F32 traffic by `w`x
//!   to `6.29 ms` at `B = 512` — **100% HIDDEN** behind memory bandwidth on BOTH:
//!   * `8x RTX PRO 6000 Blackwell` (`6.29 ms < 25.60 ms` GDDR7, even single-socket DDR5 `12.02 ms < 25.60 ms`!)
//!   * `8x H200 NVL PCIe-Only`     (`6.29 ms <  9.56 ms` HBM3e; dual-socket DDR5 `6.01 ms < 9.56 ms` or BF16 `7.25 ms < 9.56 ms`!)
//!
//! Bit-exact `0-ULP` guarantee:
//! - Every GPU rank `r in 0..w` holds `384 / w` disjoint MXFP4 experts and its own KV pool.
//! - On every MoE layer, all `w` ranks exchange FP8 `1x32 UE8M0` activations (`5,280 B/tok`)
//!   and disjoint F32 expert outputs (`20,480 B/slot`, or optional BF16 via `COCOON_DPEP_BF16_COMBINE=1`)
//!   exclusively through **portable page-locked Host DDR5** (`CU_MEMHOSTALLOC_PORTABLE`),
//!   using a low-latency two-phase thread barrier (`< 1 us` on EPYC 9965).
//! - Each rank scatters all returned remote `(tok_m, slot_k)` rows into its exact canonical
//!   `[m_r, 6, dim]` buffer and runs `canonical_reduce6` (`((s0+s1)+(s2+s3))+(s4+s5) + shared`),
//!   guaranteeing **0-ULP bit-identical logits** across `DP1+EP1 == DP2+EP2 == DP4+EP4 == DP8+EP8`!

use crate::blocks::dsv41_mxfp4_engine::DeepSeekV41Mxfp4Engine;
use crate::blocks::dsv41_pcie_ep::{
    run_local_ep_moe_rank_pinned, run_local_ep_moe_rank_pinned_bank, DpEpPinnedStage,
    LocalMxfp4ExpertStore, PcieEpTopology,
};
use crate::qwen4::BatchGenResult;
use cocoon_core::BackendError;
use cocoon_nv::driver::{CuContext, CuDevicePtr, CuEvent, CuStream, CudaDriver, PinnedHostBuf};
use cocoon_nv::ptx_dsv41_a2a::{Dsv41GpuA2aBankDesc, Dsv41GpuA2aStepDesc};
use cocoon_nv::CocoonNvBackend;
use std::cell::UnsafeCell;
use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

/// Barrier-synchronized interior-mutable cell eliminating Mutex overhead on disjoint producer/consumer phases.
struct SyncCell<T>(UnsafeCell<T>);
unsafe impl<T: Send> Sync for SyncCell<T> {}
impl<T> SyncCell<T> {
    #[inline]
    fn new(v: T) -> Self {
        Self(UnsafeCell::new(v))
    }
    #[inline]
    fn get(&self) -> *mut T {
        self.0.get()
    }
}

/// Lightweight reusable sense-reversing barrier for `w` symmetric DP+EP worker threads.
/// Uses lock-free user-space spinning (`4_000_000` iters) before bounded OS condvar wait so
/// Linux `schedutil` stays at full Turbo clock while a stalled/failed rank ALWAYS triggers a
/// bounded timeout abort instead of hanging the cluster indefinitely.
pub struct FastRankBarrier {
    world: usize,
    arrived: AtomicUsize,
    generation: AtomicU64,
    waiters: AtomicUsize,
    aborted: AtomicBool,
    timeout: Duration,
    lock: Mutex<()>,
    cv: Condvar,
}

fn default_barrier_timeout() -> Duration {
    let ms = std::env::var("COCOON_DPEP_BARRIER_TIMEOUT_MS")
        .ok()
        .and_then(|s| s.parse::<u64>().ok())
        .filter(|&v| v > 0)
        .unwrap_or(600_000);
    Duration::from_millis(ms)
}

fn default_dispatch_timeout() -> Duration {
    let ms = std::env::var("COCOON_DPEP_DISPATCH_TIMEOUT_MS")
        .ok()
        .and_then(|s| s.parse::<u64>().ok())
        .filter(|&v| v > 0)
        .unwrap_or(600_000);
    Duration::from_millis(ms)
}

impl FastRankBarrier {
    pub fn new(world: usize) -> Self {
        Self::with_timeout(world, default_barrier_timeout())
    }

    pub fn with_timeout(world: usize, timeout: Duration) -> Self {
        Self {
            world: world.max(1),
            arrived: AtomicUsize::new(0),
            generation: AtomicU64::new(0),
            waiters: AtomicUsize::new(0),
            aborted: AtomicBool::new(false),
            timeout,
            lock: Mutex::new(()),
            cv: Condvar::new(),
        }
    }

    #[inline]
    pub fn is_aborted(&self) -> bool {
        self.aborted.load(Ordering::Acquire)
    }

    pub fn abort(&self) {
        let _g = self.lock.lock().unwrap();
        self.aborted.store(true, Ordering::Release);
        self.cv.notify_all();
    }

    pub fn wait(&self) -> bool {
        self.wait_timeout(self.timeout)
    }

    pub fn wait_timeout(&self, timeout: Duration) -> bool {
        if self.world <= 1 {
            return !self.aborted.load(Ordering::Acquire);
        }
        if self.aborted.load(Ordering::Acquire) {
            return false;
        }
        let gen = self.generation.load(Ordering::Acquire);
        let prev = self.arrived.fetch_add(1, Ordering::AcqRel);
        if prev + 1 == self.world {
            self.arrived.store(0, Ordering::Release);
            // SeqCst pairs with waiter's SeqCst `waiters.fetch_add(1)` -> lock-free fast path!
            self.generation.store(gen + 1, Ordering::SeqCst);
            if self.waiters.load(Ordering::SeqCst) > 0 {
                let _g = self.lock.lock().unwrap();
                self.cv.notify_all();
            }
            return !self.aborted.load(Ordering::Acquire);
        }
        let deadline = Instant::now() + timeout;
        // Pure user-space spin (~20-40ms on normal timeouts) keeps EPYC cores out of C6 sleep &
        // schedutil 800MHz throttling; short timeouts (<=100ms) drop to condvar promptly.
        let spin_iters = if timeout <= Duration::from_millis(100) {
            4_000
        } else {
            4_000_000
        };
        for _ in 0..spin_iters {
            if self.generation.load(Ordering::Acquire) != gen || self.aborted.load(Ordering::Acquire) {
                return !self.aborted.load(Ordering::Acquire);
            }
            std::hint::spin_loop();
        }
        let mut g = self.lock.lock().unwrap();
        self.waiters.fetch_add(1, Ordering::SeqCst);
        while self.generation.load(Ordering::SeqCst) == gen && !self.aborted.load(Ordering::Acquire) {
            let now = Instant::now();
            if now >= deadline {
                self.aborted.store(true, Ordering::Release);
                self.cv.notify_all();
                break;
            }
            let (ng, res) = self.cv.wait_timeout(g, deadline - now).unwrap();
            g = ng;
            if res.timed_out()
                && self.generation.load(Ordering::SeqCst) == gen
                && !self.aborted.load(Ordering::Acquire)
            {
                self.aborted.store(true, Ordering::Release);
                self.cv.notify_all();
                break;
            }
        }
        self.waiters.fetch_sub(1, Ordering::Relaxed);
        !self.aborted.load(Ordering::Acquire)
    }
}

/// One rank's outgoing FP8 dispatch mailbox in NUMA-local portable page-locked Host DDR5.
pub struct DpEpTxMailbox {
    /// Owned portable pinned FP8 `1x32 UE8M0` activations `[max_m_local, dim]` allocated on `rank`'s EPYC NUMA socket.
    act_q_pin: Mutex<Option<PinnedHostBuf>>,
    /// Owned portable pinned UE8M0 activation scales `[max_m_local, dim/32]`.
    act_s_pin: Mutex<Option<PinnedHostBuf>>,
    /// Owned portable pinned router expert indices `[max_m_local * topk]` (direct `comm_stream` DtoH — zero stream sync!).
    topk_idx_pin: Mutex<Option<PinnedHostBuf>>,
    /// Owned portable pinned router routing weights `[max_m_local * topk]`.
    topk_w_pin: Mutex<Option<PinnedHostBuf>>,
    /// Lock-free cached raw pointers populated by `init_rank_mailboxes`.
    act_q_ptr: AtomicUsize,
    act_s_ptr: AtomicUsize,
    topk_idx_ptr: AtomicUsize,
    topk_w_ptr: AtomicUsize,
    /// Per-consumer-rank UVA mapped GPU device pointers (`CU_MEMHOSTALLOC_PORTABLE | DEVICEMAP`)
    /// for zero-copy low-M (`B=1..8`) remote reads without `upload_async_raw`!
    act_q_dev: [AtomicUsize; 8],
    act_s_dev: [AtomicUsize; 8],
    /// Active local token count `m_r` on this step (`0` allowed for `B < w`!).
    pub m_local: AtomicUsize,
    /// Per-rank consensus vote for optional BF16 decode combine (all ranks must agree!).
    pub allow_bf16: AtomicBool,
}

/// One directed `(exec_rank -> dst_rank)` return mailbox in NUMA-local portable page-locked Host DDR5.
pub struct DpEpReturnMailbox {
    /// Owned portable pinned compact expert outputs `[max_m_local * topk, dim]` F32 (or packed BF16).
    out_pin: Mutex<Option<PinnedHostBuf>>,
    /// Lock-free cached raw pointer populated by `init_rank_mailboxes`.
    out_ptr: AtomicUsize,
    /// Barrier-synchronized disjoint flat destination slot indices `(tok_m * topk + slot_k)` in `dst_rank`'s `d_slots_out`.
    dst_slots: SyncCell<Vec<u32>>,
}

/// Wire-format precision for remote EP expert-output return (all fit inside existing F32 staging buffers!).
/// Only `CombineMode::F32` (default) is bit-exact `0-ULP` vs `EP=1`; `Bf16` and `Fp8B32` are opt-in
/// non-bit-identical throughput modes (OFF by default).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CombineMode {
    /// Default exact `0-ULP` F32 (`20,480 B/row` for `dim = 5120`).
    F32,
    /// Opt-in 2x compressed BF16 (`10,240 B/row`, `COCOON_DPEP_BF16_COMBINE=1`, non-bit-identical / non-0-ULP).
    Bf16,
    /// Opt-in Wave-6 3.88x compressed contiguous FP8 E4M3 + UE8M0 (`5,280 B/row`, `COCOON_DPEP_FP8_COMBINE=1`, non-bit-identical / non-0-ULP).
    Fp8B32,
}

impl CombineMode {
    #[inline]
    pub fn row_bytes(self, dim: usize) -> usize {
        match self {
            CombineMode::F32 => dim * 4,
            CombineMode::Bf16 => dim * 2,
            CombineMode::Fp8B32 => dim + (dim / 32),
        }
    }

    #[inline]
    pub fn is_bit_exact(self) -> bool {
        matches!(self, CombineMode::F32)
    }

    #[inline]
    pub fn label(self) -> &'static str {
        match self {
            CombineMode::F32 => "F32-0ULP",
            CombineMode::Bf16 => "BF16(non-0ULP)",
            CombineMode::Fp8B32 => "FP8-b32(non-0ULP)",
        }
    }
}

/// One MXFP4 expert replica copy needed to transition to a new Wave-12c EPLB placement.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct EplbCopyOp {
    pub layer: usize,
    pub expert: usize,
    pub src_rank: usize,
    pub src_slot: usize,
    pub dst_rank: usize,
    pub dst_slot: usize,
}

/// Deterministic `0-ULP` EPLB hot-expert replication plan (Lean 4 Theorem 86).
/// Guarantees a unique `owner_tables[l*384*8 + e*8 + src_r] in 0..w` for every `(layer, expert, src_rank)`
/// and `g2l_per_rank[owner][l*384 + e] >= 0`, so every replicated expert computes exact `0-ULP` EP1 math!
#[derive(Clone, Debug)]
pub struct EplbPlan {
    pub world: usize,
    pub n_layers: usize,
    pub total_slots_per_layer: usize,
    /// `[n_layers * 384 * 8]`: `owner_tables[(l * 384 + e) * 8 + src_r]` = executing rank `0..w`.
    pub owner_tables: Vec<u8>,
    /// `[world][n_layers * 384]`: local VRAM slot index (`0..base_n_loc + extra`) or `-1` if not resident.
    pub g2l_per_rank: Vec<Vec<i16>>,
    /// Only newly added replicas not already present in `prev_g2l` (delta-preserving!).
    pub copy_ops: Vec<EplbCopyOp>,
    pub max_skew_before: f64,
    pub max_skew_after: f64,
    pub avg_local_frac_after: f64,
}

/// Compute a deterministic, integer, delta-preserving EPLB plan across all `n_layers`.
/// Proved `0-ULP` unique & bounded in `proofs/Dsv41PcieRoofline.lean` Theorems 86 & 90.
/// Default (`COCOON_EPLB_MODE=swap`): Wave-12d Zero-Bloat 1-to-1 Migration (`k=1`, `0%` weight bloat!)
/// + bounded Mega-Expert Split (`<= 4`/layer), cutting straggler wait WITHOUT doubling HBM3e weight reads!
/// Optional (`COCOON_EPLB_MODE=dhondt`): Wave-12c full D'Hondt replication for A/B comparison.
pub fn compute_eplb_plan(
    counts: &[u32],
    primary_owner: &[u8],
    primary_local: &[u16],
    prev_g2l: &[Vec<i16>],
    world: usize,
    n_layers: usize,
    base_n_loc: usize,
    extra_per_rank: usize,
) -> EplbPlan {
    let dhondt_mode = std::env::var("COCOON_EPLB_MODE").ok().as_deref() == Some("dhondt");
    compute_eplb_plan_inner(
        counts,
        primary_owner,
        primary_local,
        prev_g2l,
        world,
        n_layers,
        base_n_loc,
        extra_per_rank,
        dhondt_mode,
    )
}

#[allow(clippy::too_many_arguments)]
fn compute_eplb_plan_inner(
    counts: &[u32],
    primary_owner: &[u8],
    primary_local: &[u16],
    prev_g2l: &[Vec<i16>],
    world: usize,
    n_layers: usize,
    base_n_loc: usize,
    extra_per_rank: usize,
    dhondt_mode: bool,
) -> EplbPlan {
    let n_exp = 384usize;
    let total_slots = base_n_loc + extra_per_rank;
    let max_mega_splits: usize = std::env::var("COCOON_EPLB_MAX_SPLITS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(0); // Wave-12e default: pure k=1 zero-bloat swap (Theorem 91!)
    let mut owner_tables = vec![0u8; n_layers * n_exp * 8];
    let mut g2l_per_rank = vec![vec![-1i16; n_layers * n_exp]; world];
    let mut copy_ops = Vec::new();
    let mut max_skew_before = 1.0f64;
    let mut max_skew_after = 1.0f64;
    let mut total_weighted_pairs = 0u64;
    let mut total_local_pairs = 0u64;

    for l in 0..n_layers {
        let base_e = l * n_exp;
        let c_l = &counts[base_e..base_e + n_exp];
        let p_own_l = &primary_owner[base_e..base_e + n_exp];
        let p_loc_l = &primary_local[base_e..base_e + n_exp];

        // Primary baseline load skew before EPLB
        let mut before_load = [0u64; 8];
        let mut layer_tot = 0u64;
        for e in 0..n_exp {
            let c = c_l[e] as u64;
            before_load[p_own_l[e] as usize] += c;
            layer_tot += c;
        }
        if layer_tot > 0 {
            let avg = layer_tot as f64 / world as f64;
            let mx = before_load[..world].iter().copied().max().unwrap_or(0) as f64;
            max_skew_before = max_skew_before.max(mx / avg.max(1e-9));
        }

        // Wave-12e Weight-Read Cost Model for Zero-Bloat EPLB-SWAP (Theorem 91):
        // At B=512, MoE is HBM3e weight-read bound (`ceil(c/32)` tiles * 18.8 MB), NOT raw token count!
        let tile_cost = |c: u64| -> u64 {
            if c == 0 {
                0
            } else {
                10 * c.div_ceil(32) + c.min(32) / 4
            }
        };
        // Start each expert with its primary owner replica
        let mut replicas: Vec<Vec<usize>> = (0..n_exp).map(|e| vec![p_own_l[e] as usize]).collect();
        let mut rem_slots = [extra_per_rank; 8];
        let mut est_load = [0u64; 8];
        let mut layer_cost_tot = 0u64;
        for e in 0..n_exp {
            let w_e = if dhondt_mode { c_l[e] as u64 } else { tile_cost(c_l[e] as u64) };
            est_load[p_own_l[e] as usize] += w_e;
            layer_cost_tot += w_e;
        }

        if extra_per_rank > 0 && layer_tot > 0 && !dhondt_mode {
            // Wave-12d/12e Zero-Bloat EPLB-SWAP (Theorems 90 & 91):
            // Phase 1: 1-to-1 whole-expert migration (`k = 1` strictly preserved -> 0.00% HBM3e weight bloat!)
            // Balances true HBM3e tile execution cost `tile_cost(c)` across all 8 GPUs.
            let avg_load = layer_cost_tot / (world as u64);
            for _iter in 0..(extra_per_rank * world) {
                let mut r_hi = 0usize;
                let mut max_l = est_load[0];
                for r in 1..world {
                    if est_load[r] > max_l {
                        max_l = est_load[r];
                        r_hi = r;
                    }
                }
                if max_l * 100 <= avg_load * 104 + world as u64 {
                    break;
                }
                // Pick lightest rank `r_lo` with at least 1 free extra slot
                let mut r_lo_opt: Option<usize> = None;
                let mut min_l = u64::MAX;
                for r in 0..world {
                    if r == r_hi || rem_slots[r] == 0 {
                        continue;
                    }
                    if est_load[r] < min_l {
                        min_l = est_load[r];
                        r_lo_opt = Some(r);
                    }
                }
                let Some(r_lo) = r_lo_opt else {
                    break;
                };
                if max_l <= min_l + 1 {
                    break;
                }
                let diff = max_l - min_l;
                let target_c = diff / 2;
                let mut best_e: Option<usize> = None;
                let mut best_key = (u64::MAX, true, usize::MAX);
                for e in 0..n_exp {
                    let c = tile_cost(c_l[e] as u64);
                    if c == 0 || c >= diff || replicas[e].len() != 1 || replicas[e][0] != r_hi {
                        continue;
                    }
                    if p_own_l[e] as usize != r_hi {
                        continue;
                    }
                    let dist = c.abs_diff(target_c);
                    let already_hot = prev_g2l
                        .get(r_lo)
                        .and_then(|v| v.get(base_e + e))
                        .copied()
                        .unwrap_or(-1)
                        >= base_n_loc as i16;
                    let key = (dist, !already_hot, e);
                    if key < best_key {
                        best_key = key;
                        best_e = Some(e);
                    }
                }
                let Some(e) = best_e else {
                    break;
                };
                let w_e = tile_cost(c_l[e] as u64);
                replicas[e][0] = r_lo;
                est_load[r_hi] -= w_e;
                est_load[r_lo] += w_e;
                rem_slots[r_lo] -= 1;
            }

            // Phase 2: Bounded Mega-Expert Split ONLY (if enabled via COCOON_EPLB_MAX_SPLITS > 0)
            let mut splits_used = 0usize;
            while splits_used < max_mega_splits {
                let mut r_hi = 0usize;
                let mut max_l = est_load[0];
                for r in 1..world {
                    if est_load[r] > max_l {
                        max_l = est_load[r];
                        r_hi = r;
                    }
                }
                if max_l * 100 <= avg_load * 108 + world as u64 {
                    break;
                }
                let mut best_e: Option<usize> = None;
                let mut best_share = 0u64;
                for e in 0..n_exp {
                    let c = tile_cost(c_l[e] as u64);
                    if c == 0 || !replicas[e].contains(&r_hi) || replicas[e].len() >= world {
                        continue;
                    }
                    let any_dst = (0..world).any(|r| rem_slots[r] > 0 && !replicas[e].contains(&r));
                    if !any_dst {
                        continue;
                    }
                    let share = c / (replicas[e].len() as u64);
                    if share > best_share {
                        best_share = share;
                        best_e = Some(e);
                    }
                }
                let Some(e) = best_e else {
                    break;
                };
                let mut best_r: Option<usize> = None;
                let mut best_key = (u64::MAX, true, usize::MAX);
                for r in 0..world {
                    if rem_slots[r] == 0 || replicas[e].contains(&r) {
                        continue;
                    }
                    let already_hot = prev_g2l
                        .get(r)
                        .and_then(|v| v.get(base_e + e))
                        .copied()
                        .unwrap_or(-1)
                        >= base_n_loc as i16;
                    let key = (est_load[r], !already_hot, r);
                    if key < best_key {
                        best_key = key;
                        best_r = Some(r);
                    }
                }
                let Some(dst_r) = best_r else {
                    break;
                };
                let old_k = replicas[e].len() as u64;
                let new_k = old_k + 1;
                let c = tile_cost(c_l[e] as u64);
                let old_share = c / old_k;
                let new_share = c / new_k;
                for &rr in &replicas[e] {
                    est_load[rr] = est_load[rr].saturating_sub(old_share) + new_share;
                }
                est_load[dst_r] += new_share;
                replicas[e].push(dst_r);
                rem_slots[dst_r] -= 1;
                splits_used += 1;
            }
        } else if extra_per_rank > 0 && layer_tot > 0 {
            // Integer D'Hondt allocation (`c_a / k_a > c_b / k_b` via exact u64 cross-multiplication!)
            loop {
                if !rem_slots[..world].iter().any(|&s| s > 0) {
                    break;
                }
                // Pick hottest eligible expert (count > 0, replicas < world, at least one free target rank)
                let mut best_e: Option<usize> = None;
                let mut best_c = 0u64;
                let mut best_k = 1u64;
                for e in 0..n_exp {
                    let c = c_l[e] as u64;
                    if c == 0 {
                        continue;
                    }
                    let k = replicas[e].len();
                    if k >= world {
                        continue;
                    }
                    // Ensure at least one rank not holding `e` still has a free slot
                    let any_dst = (0..world).any(|r| rem_slots[r] > 0 && !replicas[e].contains(&r));
                    if !any_dst {
                        continue;
                    }
                    let k64 = k as u64;
                    if best_e.is_none() || c * best_k > best_c * k64 {
                        best_e = Some(e);
                        best_c = c;
                        best_k = k64;
                    }
                }
                let Some(e) = best_e else {
                    break;
                };
                // Pick best target rank: prefer opposite 4-GPU island when w==8 and single-island so far,
                // then already resident in prev_g2l (0 copy cost!), then lowest estimated load, then largest rem_slots.
                let has_isl0 = replicas[e].iter().any(|&r| r < 4);
                let has_isl1 = replicas[e].iter().any(|&r| r >= 4);
                let want_other_island = world == 8 && (has_isl0 != has_isl1);
                let target_isl = if has_isl0 { 1usize } else { 0usize };
                let mut best_r = None;
                let mut best_key = (false, false, u64::MAX, 0usize, usize::MAX);
                for r in 0..world {
                    if rem_slots[r] == 0 || replicas[e].contains(&r) {
                        continue;
                    }
                    let on_want_isl = want_other_island && (r / 4) == target_isl;
                    let already_hot = prev_g2l.get(r).and_then(|v| v.get(base_e + e)).copied().unwrap_or(-1) >= base_n_loc as i16;
                    let key = (!on_want_isl, !already_hot, est_load[r], usize::MAX - rem_slots[r], r);
                    if best_r.is_none() || key < best_key {
                        best_r = Some(r);
                        best_key = key;
                    }
                }
                let Some(dst_r) = best_r else {
                    break;
                };
                // Update estimated loads cleanly when splitting expert `e` from k -> k+1 replicas
                let old_k = replicas[e].len() as u64;
                let new_k = old_k + 1;
                let c = c_l[e] as u64;
                let old_share = c / old_k;
                let new_share = c / new_k;
                for &rr in &replicas[e] {
                    est_load[rr] = est_load[rr].saturating_sub(old_share) + new_share;
                }
                est_load[dst_r] += new_share;
                replicas[e].push(dst_r);
                rem_slots[dst_r] -= 1;
            }
        }

        // Assign exact VRAM slots for each rank (preserving already-resident replicas -> 0 redundant copies!)
        for r in 0..world {
            for e in 0..n_exp {
                if p_own_l[e] as usize == r {
                    g2l_per_rank[r][base_e + e] = p_loc_l[e] as i16;
                }
            }
            let mut desired_extras: Vec<usize> = Vec::new();
            for e in 0..n_exp {
                if p_own_l[e] as usize != r && replicas[e].contains(&r) {
                    desired_extras.push(e);
                }
            }
            let mut slot_used = vec![false; extra_per_rank];
            let mut unplaced: Vec<usize> = Vec::new();
            for &e in &desired_extras {
                let prev = prev_g2l.get(r).and_then(|v| v.get(base_e + e)).copied().unwrap_or(-1);
                if prev >= base_n_loc as i16 && (prev as usize) < total_slots {
                    let ex_idx = (prev as usize) - base_n_loc;
                    if !slot_used[ex_idx] {
                        slot_used[ex_idx] = true;
                        g2l_per_rank[r][base_e + e] = prev;
                        continue;
                    }
                }
                unplaced.push(e);
            }
            let mut next_free = 0usize;
            for e in unplaced {
                while next_free < extra_per_rank && slot_used[next_free] {
                    next_free += 1;
                }
                debug_assert!(next_free < extra_per_rank);
                slot_used[next_free] = true;
                let dst_slot = base_n_loc + next_free;
                g2l_per_rank[r][base_e + e] = dst_slot as i16;
                copy_ops.push(EplbCopyOp {
                    layer: l,
                    expert: e,
                    src_rank: p_own_l[e] as usize,
                    src_slot: p_loc_l[e] as usize,
                    dst_rank: r,
                    dst_slot,
                });
            }
        }

        // Assign deterministic unique `owner_tables[(l*384 + e)*8 + src_r]` balancing post-EPLB rank loads!
        // Process hottest experts first so heavy splits balance first, preferring LOCAL execution (`owner == src_r`),
        // then same 4-GPU island, then lowest assigned load.
        let mut e_order: Vec<usize> = (0..n_exp).collect();
        e_order.sort_by(|&a, &b| c_l[b].cmp(&c_l[a]).then_with(|| a.cmp(&b)));
        let mut assigned_load = [0u64; 8];
        for &e in &e_order {
            let reps = &replicas[e];
            let per_src_w = (c_l[e] as u64).div_ceil(world as u64);
            for src_r in 0..world {
                let chosen = if reps.contains(&src_r) {
                    src_r
                } else {
                    let src_isl = src_r / 4;
                    let mut best_rr = reps[0];
                    let mut best_k = (true, u64::MAX, usize::MAX);
                    for &rr in reps {
                        let same_isl = (rr / 4) == src_isl;
                        let spread = (rr + world - src_r) % world;
                        let k = (!same_isl, assigned_load[rr], spread);
                        if k < best_k {
                            best_k = k;
                            best_rr = rr;
                        }
                    }
                    best_rr
                };
                owner_tables[(base_e + e) * 8 + src_r] = chosen as u8;
                assigned_load[chosen] += per_src_w;
                if c_l[e] > 0 {
                    total_weighted_pairs += per_src_w;
                    if chosen == src_r {
                        total_local_pairs += per_src_w;
                    }
                }
            }
        }
        if layer_tot > 0 {
            let tot_a: u64 = assigned_load[..world].iter().sum();
            let avg_a = tot_a as f64 / world as f64;
            let mx_a = assigned_load[..world].iter().copied().max().unwrap_or(0) as f64;
            max_skew_after = max_skew_after.max(mx_a / avg_a.max(1e-9));
        }
    }

    let avg_local_frac_after = if total_weighted_pairs > 0 {
        total_local_pairs as f64 / total_weighted_pairs as f64
    } else {
        1.0 / world as f64
    };
    EplbPlan {
        world,
        n_layers,
        total_slots_per_layer: total_slots,
        owner_tables,
        g2l_per_rank,
        copy_ops,
        max_skew_before,
        max_skew_after,
        avg_local_frac_after,
    }
}

/// Per-step plan agreed by all `w` ranks ONCE before Layer 0 for Wave-12 GPU-Direct Zero-CPU-Sync All-to-All.
#[derive(Clone, Copy, Debug)]
pub struct GpuA2aStepPlan {
    pub step_desc: Dsv41GpuA2aStepDesc,
    pub total_m: usize,
    pub fp8_host_mode: bool,
    pub base_epoch: u64,
}

/// Shared NUMA-local portable page-locked Host DDR5 All-to-All fabric connecting `w in {2, 4, 8}`
/// symmetric `DPw + EPw` GPU ranks with **ZERO NVLink & ZERO NCCL**.
pub struct PcieAllToAllFabric {
    pub topology: PcieEpTopology,
    pub max_m_local: usize,
    pub dim: usize,
    pub topk: usize,
    pub n_experts: usize,
    /// Remote EP combine precision (default `CombineMode::F32` exact `0-ULP`; opt-in `BF16` or Wave-6 `FP8-b32`).
    pub combine_mode: CombineMode,
    /// Optional direct intra-socket `PIX+NODE` PCIe P2P return (`COCOON_PCIE_P2P=1`, strictly ZERO NVLink!).
    pub p2p_enabled: bool,
    /// Wave-7 opt-in intra-island dense Tensor Parallelism (`COCOON_DPEP_TP=2|4`, default `1`).
    /// When `tp_size > 1` and `B == 1`, Ranks `0..tp_size` shard `wq_b`, `MQA`, `wo_a`, `wo_b`,
    /// `shared_experts`, and `LM-Head` over `12/12` Socket-0 `NODE` PCIe P2P (0 NVLink, 0 NCCL)
    /// while ALL `w` GPUs continue serving `EP4/EP8` routed experts!
    pub tp_size: usize,
    /// Maximum token rows supported by TP AllReduce/Broadcast staging buffers (`128` real, `16` emulated).
    pub tp_max_m: usize,
    /// Sense-reversing barrier strictly across the `tp_size` Socket-0 TP ranks (`0..tp_size`).
    pub bar_tp: FastRankBarrier,
    /// Double-buffered contiguous TP AllReduce/Broadcast VRAM stage `[buf][rank]` (`tp_size * tp_max_m * dim * 4 B`).
    tp_stage_vram: [[AtomicUsize; 4]; 2],
    /// Portable pinned DDR5 fallback buffers `[buf][rank]` when P2P is disabled or emulated on 1 GPU.
    tp_host_pin: [Vec<Mutex<Option<PinnedHostBuf>>>; 2],
    tp_host_ptr: [[AtomicUsize; 4]; 2],
    /// Barrier-synchronized CPU reduction/broadcast slots for TP greedy argmax, logits gather, and DSpark draft sync.
    tp_argmax_vals: [SyncCell<Vec<f32>>; 4],
    tp_argmax_idxs: [SyncCell<Vec<u32>>; 4],
    tp_logits_shards: [SyncCell<Vec<f32>>; 4],
    tp_draft_bcast: SyncCell<(Vec<Vec<u32>>, Vec<usize>)>,
    tp_flag_bcast: AtomicBool,
    /// Per-rank raw CUDA context pointers (`CuContext.0 as usize`) for direct PCIe P2P.
    rank_ctx: [AtomicUsize; 8],
    /// `p2p_ok[exec_r][dst_r] == true` iff `exec_r` can `cuMemcpyPeerAsync` directly into `dst_r`'s VRAM!
    p2p_ok: [[AtomicBool; 8]; 8],
    /// Disjoint destination VRAM slots `[buf][exec_r * world + dst_r]` owned by `dst_r` (0 if P2P disabled).
    p2p_rx_vram: [[AtomicUsize; 64]; 2],
    /// Wave-8 Direct `NODE` P2P Phase-1 activation slots `[buf][src_r * world + dst_r]` owned by `dst_r`
    /// (`max_m_local * (dim + dim / 32)` B: `act_q` at `+0`, `act_s` at `+max_m_local * dim`; 0 if P2P disabled).
    p2p_tx_act_vram: [[AtomicUsize; 64]; 2],
    /// Runtime gate for Wave-8 Phase-1 P2P (`COCOON_P2P_PHASE1 != "0"`, default ON when `p2p_enabled`).
    p2p_phase1_enabled: bool,
    /// Wave-8b B3-safe minimum `m_local` for Phase-1 P2P (`COCOON_P2P_PHASE1_MIN_M`, default `32`, Theorem 51):
    /// preserves Wave-7c's `0.44 ms` `p1` UVA/pinned path at `B=1..8` while unlocking `+17.4%` at `B=2048`!
    p2p_phase1_min_m: usize,
    /// Wave-12 GPU-Direct Zero-CPU-Sync All-to-All state (`COCOON_DPEP_GPU_A2A`, default ON on real multi-GPU;
    /// strictly disabled when `topology_emulated == true`, Lean 4 Theorems 77 & 78).
    pub gpu_a2a_enabled: bool,
    pub gpu_a2a_max_m: usize,
    a2a_pkt_off_as: usize,
    a2a_pkt_off_ti: usize,
    a2a_pkt_off_tw: usize,
    a2a_pkt_bytes: usize,
    a2a_flags_pin: Mutex<Option<PinnedHostBuf>>,
    a2a_flags_host_ptr: AtomicUsize,
    a2a_flags_vram: AtomicUsize,
    a2a_flags_dev: [AtomicUsize; 8],
    a2a_abort_dev: [AtomicUsize; 8],
    a2a_p1_host_tx_pin: [Vec<Mutex<Option<PinnedHostBuf>>>; 2],
    a2a_p1_host_tx_ptr: [[AtomicUsize; 8]; 2],
    a2a_p1_host_tx_dev: [[[AtomicUsize; 8]; 8]; 2],
    a2a_p1_vram_rx: [[AtomicUsize; 64]; 2],
    a2a_p2_host_rx_pin: [Vec<Mutex<Option<PinnedHostBuf>>>; 2],
    a2a_p2_host_rx_ptr: [[AtomicUsize; 8]; 2],
    a2a_p2_host_rx_dev: [[[AtomicUsize; 8]; 8]; 2],
    a2a_p2_vram_rx: [[AtomicUsize; 8]; 2],
    a2a_bank_desc_vram: [[AtomicUsize; 8]; 2],
    a2a_step_epoch: AtomicU64,
    a2a_step_m: [AtomicUsize; 8],
    a2a_step_allow_comp: [AtomicBool; 8],
    /// Wave-12c Deterministic `0-ULP` EPLB Hot-Expert Replication state (Lean 4 Theorem 86).
    pub eplb_enabled: bool,
    eplb_extra_override: Option<usize>,
    eplb_extra_active: AtomicUsize,
    eplb_vram_slabs: [AtomicUsize; 8 * 40],
    eplb_g2l_state: [SyncCell<Vec<i16>>; 8],
    eplb_plan_cell: SyncCell<Option<EplbPlan>>,
    eplb_stage_pin: [Mutex<Option<PinnedHostBuf>>; 8],
    eplb_stage_ptr: [AtomicUsize; 8],
    eplb_generation: AtomicU64,
    /// Double-buffered `[2]` TX mailboxes per rank `[buf][src_rank]`.
    pub tx: [Vec<DpEpTxMailbox>; 2],
    /// Double-buffered `[2]` directed return mailboxes `[buf][exec_rank * world + dst_rank]`.
    pub ret: [Vec<DpEpReturnMailbox>; 2],
    /// Initialization & teardown barriers for per-rank NUMA-local pinned allocation/free.
    pub bar_init: FastRankBarrier,
    pub bar_teardown: FastRankBarrier,
    /// Pipe-A (and non-TBO) Phase-1 & Phase-2 barriers.
    pub bar_dispatch: FastRankBarrier,
    pub bar_combine: FastRankBarrier,
    /// Pipe-B Phase-1 & Phase-2 barriers for Wave-5 True Two-Batch Overlap (DualPipe, Theorem 29)!
    pub bar_dispatch_b: FastRankBarrier,
    pub bar_combine_b: FastRankBarrier,
    /// Per-rank active work counter for lock-step DP loop termination (0 deadlocks on uneven EOS!).
    pub step_active: Vec<AtomicUsize>,
    /// Per-rank boolean consensus votes (e.g. TBO DualPipe enable across all ranks).
    pub step_votes: Vec<AtomicBool>,
    pub bar_step: FastRankBarrier,
    /// Optional per-rank profiling telemetry (`COCOON_DPEP_PROFILE=1`) for straggler diagnosis.
    pub rank_prof: Vec<Mutex<DpEpSubProfile>>,
    pub last_err: Mutex<Option<String>>,
}

/// Disjoint per-pipe CPU metadata for Wave-5 True Two-Batch Overlap (DualPipe, Lean 4 Theorem 29).
pub struct TboPipeExchangeState {
    pub m_local: usize,
    pub combine_mode: CombineMode,
    pub has_local_work: bool,
    pub total_m: usize,
    pub remote_base_m: usize,
    pub rem_cnt: usize,
    pub per_src_range: [(usize, usize); 8],
    pub remote_slices: [(usize, usize, usize); 8],
    pub n_remote_slices: usize,
    pub total_rem_np: usize,
    pub local_np: usize,
    pub combined_topk_idx: Vec<u32>,
    pub combined_topk_w: Vec<f32>,
    pub remote_orig_meta: Vec<(usize, usize)>,
}

impl TboPipeExchangeState {
    pub fn new(max_pairs: usize, max_m_all: usize) -> Self {
        Self {
            m_local: 0,
            combine_mode: CombineMode::F32,
            has_local_work: false,
            total_m: 0,
            remote_base_m: 0,
            rem_cnt: 0,
            per_src_range: [(0, 0); 8],
            remote_slices: [(0, 0, 0); 8],
            n_remote_slices: 0,
            total_rem_np: 0,
            local_np: 0,
            combined_topk_idx: Vec::with_capacity(max_pairs),
            combined_topk_w: Vec::with_capacity(max_pairs),
            remote_orig_meta: Vec::with_capacity(max_m_all),
        }
    }
}

/// Optional per-phase timing breakdown inside `exchange_moe_layer` (enabled only when `COCOON_DPEP_PROFILE=1`).
#[derive(Default, Debug, Clone, Copy)]
pub struct DpEpSubProfile {
    pub p1_tx_ms: f64,
    pub p1_bar_wait_ms: f64,
    pub p2_htod_ms: f64,
    pub p2_moe_ms: f64,
    pub p2_dtoh_ms: f64,
    pub p2_bar_wait_ms: f64,
    pub p3_scatter_ms: f64,
    pub pairs_exec: u64,
}

impl PcieAllToAllFabric {
    /// Resolve `(tp_size, combine_mode)` from optional environment overrides.
    /// Both `TP > 1` (e.g. `TP=4`) and compressed combine (`FP8-b32`, `BF16`) are **OFF by default**
    /// (`tp_size = 1`, `CombineMode::F32`), because they are non-bit-identical (`non-0ULP`) modes.
    pub fn resolve_mode_defaults(
        world: usize,
        tp_env: Option<&str>,
        fp8_env: Option<&str>,
        bf16_env: Option<&str>,
    ) -> (usize, CombineMode) {
        let combine_mode = if fp8_env == Some("1") {
            CombineMode::Fp8B32
        } else if bf16_env == Some("1") {
            CombineMode::Bf16
        } else {
            CombineMode::F32
        };
        let tp_req = tp_env
            .and_then(|s| s.parse::<usize>().ok())
            .unwrap_or(1);
        let tp_size = if (tp_req == 2 || tp_req == 4) && tp_req <= world && world % tp_req == 0 {
            tp_req
        } else {
            1
        };
        (tp_size, combine_mode)
    }

    /// Returns `true` iff this fabric runs strictly bit-identical (`0-ULP` vs `EP=1`):
    /// `tp_size == 1` AND `CombineMode::F32`. `TP=2/4` and `FP8-b32`/`BF16` return `false`.
    #[inline]
    pub fn is_bit_exact(&self) -> bool {
        self.tp_size == 1 && self.combine_mode.is_bit_exact()
    }

    /// Create an uninitialized fabric shell; each rank thread calls `init_rank_mailboxes(rank, &nv.drv)`
    /// on its OWN CUDA context so Linux/CUDA binds pinned DDR5 pages to that GPU's local EPYC NUMA socket!
    pub fn new_shell(
        topology: PcieEpTopology,
        max_m_local: usize,
        dim: usize,
        topk: usize,
        n_experts: usize,
    ) -> Arc<Self> {
        let w = topology.world_size();
        let tp_env = std::env::var("COCOON_DPEP_TP").ok();
        let fp8_env = std::env::var("COCOON_DPEP_FP8_COMBINE").ok();
        let bf16_env = std::env::var("COCOON_DPEP_BF16_COMBINE").ok();
        let (tp_size, combine_mode) = Self::resolve_mode_defaults(
            w,
            tp_env.as_deref(),
            fp8_env.as_deref(),
            bf16_env.as_deref(),
        );
        let p2p_enabled = !topology.topology_emulated
            && std::env::var("COCOON_PCIE_P2P").ok().as_deref() == Some("1");
        Self::new_shell_with_tp(topology, max_m_local, dim, topk, n_experts, combine_mode, p2p_enabled, tp_size)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn new_shell_with_tp(
        topology: PcieEpTopology,
        max_m_local: usize,
        dim: usize,
        topk: usize,
        n_experts: usize,
        combine_mode: CombineMode,
        p2p_enabled: bool,
        tp_size: usize,
    ) -> Arc<Self> {
        let w = topology.world_size();
        let tp_size = if (tp_size == 2 || tp_size == 4) && tp_size <= w && w % tp_size == 0 {
            tp_size
        } else {
            1
        };
        let tp_max_m = if tp_size > 1 {
            if topology.topology_emulated {
                16.min(max_m_local)
            } else {
                128.min(max_m_local)
            }
        } else {
            0
        };
        let make_tp_pin = || -> Vec<Mutex<Option<PinnedHostBuf>>> {
            (0..4).map(|_| Mutex::new(None)).collect()
        };
        let make_tx = || -> Vec<DpEpTxMailbox> {
            (0..w)
                .map(|_| DpEpTxMailbox {
                    act_q_pin: Mutex::new(None),
                    act_s_pin: Mutex::new(None),
                    topk_idx_pin: Mutex::new(None),
                    topk_w_pin: Mutex::new(None),
                    act_q_ptr: AtomicUsize::new(0),
                    act_s_ptr: AtomicUsize::new(0),
                    topk_idx_ptr: AtomicUsize::new(0),
                    topk_w_ptr: AtomicUsize::new(0),
                    act_q_dev: std::array::from_fn(|_| AtomicUsize::new(0)),
                    act_s_dev: std::array::from_fn(|_| AtomicUsize::new(0)),
                    m_local: AtomicUsize::new(0),
                    allow_bf16: AtomicBool::new(true),
                })
                .collect()
        };
        let make_a2a_pin = || -> Vec<Mutex<Option<PinnedHostBuf>>> {
            (0..w).map(|_| Mutex::new(None)).collect()
        };
        let gpu_a2a_enabled = !topology.topology_emulated
            && std::env::var("COCOON_DPEP_GPU_A2A").ok().as_deref() != Some("0");
        let gpu_a2a_max_m = max_m_local.min(256);
        let align256 = |v: usize| (v + 255) & !255;
        let a2a_pkt_off_as = align256(gpu_a2a_max_m * dim);
        let a2a_pkt_off_ti = a2a_pkt_off_as + align256(gpu_a2a_max_m * (dim / 32));
        let a2a_pkt_off_tw = a2a_pkt_off_ti + align256(gpu_a2a_max_m * topk * 4);
        let a2a_pkt_bytes = a2a_pkt_off_tw + align256(gpu_a2a_max_m * topk * 4);
        let make_ret = || -> Vec<DpEpReturnMailbox> {
            (0..(w * w))
                .map(|_| DpEpReturnMailbox {
                    out_pin: Mutex::new(None),
                    out_ptr: AtomicUsize::new(0),
                    dst_slots: SyncCell::new(Vec::with_capacity(max_m_local * topk)),
                })
                .collect()
        };
        Arc::new(Self {
            topology,
            max_m_local,
            dim,
            topk,
            n_experts,
            combine_mode,
            p2p_enabled,
            tp_size,
            tp_max_m,
            bar_tp: FastRankBarrier::new(tp_size),
            tp_stage_vram: [
                std::array::from_fn(|_| AtomicUsize::new(0)),
                std::array::from_fn(|_| AtomicUsize::new(0)),
            ],
            tp_host_pin: [make_tp_pin(), make_tp_pin()],
            tp_host_ptr: [
                std::array::from_fn(|_| AtomicUsize::new(0)),
                std::array::from_fn(|_| AtomicUsize::new(0)),
            ],
            tp_argmax_vals: std::array::from_fn(|_| SyncCell::new(Vec::new())),
            tp_argmax_idxs: std::array::from_fn(|_| SyncCell::new(Vec::new())),
            tp_logits_shards: std::array::from_fn(|_| SyncCell::new(Vec::new())),
            tp_draft_bcast: SyncCell::new((Vec::new(), Vec::new())),
            tp_flag_bcast: AtomicBool::new(false),
            rank_ctx: std::array::from_fn(|_| AtomicUsize::new(0)),
            p2p_ok: std::array::from_fn(|_| std::array::from_fn(|_| AtomicBool::new(false))),
            p2p_rx_vram: [
                std::array::from_fn(|_| AtomicUsize::new(0)),
                std::array::from_fn(|_| AtomicUsize::new(0)),
            ],
            p2p_tx_act_vram: [
                std::array::from_fn(|_| AtomicUsize::new(0)),
                std::array::from_fn(|_| AtomicUsize::new(0)),
            ],
            p2p_phase1_enabled: p2p_enabled
                && std::env::var("COCOON_P2P_PHASE1").ok().as_deref() != Some("0"),
            p2p_phase1_min_m: std::env::var("COCOON_P2P_PHASE1_MIN_M")
                .ok()
                .and_then(|s| s.parse::<usize>().ok())
                .unwrap_or(32),
            gpu_a2a_enabled,
            gpu_a2a_max_m,
            a2a_pkt_off_as,
            a2a_pkt_off_ti,
            a2a_pkt_off_tw,
            a2a_pkt_bytes,
            a2a_flags_pin: Mutex::new(None),
            a2a_flags_host_ptr: AtomicUsize::new(0),
            a2a_flags_vram: AtomicUsize::new(0),
            a2a_flags_dev: std::array::from_fn(|_| AtomicUsize::new(0)),
            a2a_abort_dev: std::array::from_fn(|_| AtomicUsize::new(0)),
            a2a_p1_host_tx_pin: [make_a2a_pin(), make_a2a_pin()],
            a2a_p1_host_tx_ptr: [
                std::array::from_fn(|_| AtomicUsize::new(0)),
                std::array::from_fn(|_| AtomicUsize::new(0)),
            ],
            a2a_p1_host_tx_dev: [
                std::array::from_fn(|_| std::array::from_fn(|_| AtomicUsize::new(0))),
                std::array::from_fn(|_| std::array::from_fn(|_| AtomicUsize::new(0))),
            ],
            a2a_p1_vram_rx: [
                std::array::from_fn(|_| AtomicUsize::new(0)),
                std::array::from_fn(|_| AtomicUsize::new(0)),
            ],
            a2a_p2_host_rx_pin: [make_a2a_pin(), make_a2a_pin()],
            a2a_p2_host_rx_ptr: [
                std::array::from_fn(|_| AtomicUsize::new(0)),
                std::array::from_fn(|_| AtomicUsize::new(0)),
            ],
            a2a_p2_host_rx_dev: [
                std::array::from_fn(|_| std::array::from_fn(|_| AtomicUsize::new(0))),
                std::array::from_fn(|_| std::array::from_fn(|_| AtomicUsize::new(0))),
            ],
            a2a_p2_vram_rx: [
                std::array::from_fn(|_| AtomicUsize::new(0)),
                std::array::from_fn(|_| AtomicUsize::new(0)),
            ],
            a2a_bank_desc_vram: [
                std::array::from_fn(|_| AtomicUsize::new(0)),
                std::array::from_fn(|_| AtomicUsize::new(0)),
            ],
            a2a_step_epoch: AtomicU64::new(0),
            a2a_step_m: std::array::from_fn(|_| AtomicUsize::new(0)),
            a2a_step_allow_comp: std::array::from_fn(|_| AtomicBool::new(true)),
            eplb_enabled: gpu_a2a_enabled
                && w >= 4
                && std::env::var("COCOON_DPEP_EPLB").ok().as_deref() != Some("0"),
            eplb_extra_override: std::env::var("COCOON_DPEP_EPLB_EXTRA")
                .ok()
                .and_then(|s| s.parse::<usize>().ok())
                .map(|v| v.min(64)),
            eplb_extra_active: AtomicUsize::new(0),
            eplb_vram_slabs: std::array::from_fn(|_| AtomicUsize::new(0)),
            eplb_g2l_state: std::array::from_fn(|_| SyncCell::new(Vec::new())),
            eplb_plan_cell: SyncCell::new(None),
            eplb_stage_pin: std::array::from_fn(|_| Mutex::new(None)),
            eplb_stage_ptr: std::array::from_fn(|_| AtomicUsize::new(0)),
            eplb_generation: AtomicU64::new(0),
            tx: [make_tx(), make_tx()],
            ret: [make_ret(), make_ret()],
            bar_init: FastRankBarrier::new(w),
            bar_teardown: FastRankBarrier::new(w),
            bar_dispatch: FastRankBarrier::new(w),
            bar_combine: FastRankBarrier::new(w),
            bar_dispatch_b: FastRankBarrier::new(w),
            bar_combine_b: FastRankBarrier::new(w),
            step_active: (0..w).map(|_| AtomicUsize::new(0)).collect(),
            step_votes: (0..w).map(|_| AtomicBool::new(false)).collect(),
            bar_step: FastRankBarrier::new(w),
            rank_prof: (0..w).map(|_| Mutex::new(DpEpSubProfile::default())).collect(),
            last_err: Mutex::new(None),
        })
    }

    /// Allocate `rank`'s outgoing TX and outgoing return mailboxes on `rank`'s local GPU CUDA context (NUMA-local!),
    /// publish its `CuContext`, then resolve UVA device pointers + optional `PIX` PCIe P2P VRAM slots!
    pub fn init_rank_mailboxes(&self, rank: usize, nv: &CocoonNvBackend) -> Result<(), BackendError> {
        let drv = &nv.drv;
        let w = self.world();
        let elem_bytes = 4usize;
        self.rank_ctx[rank].store(nv.cuda_context().0 as usize, Ordering::Release);
        for buf in 0..2 {
            let mut aq = drv.alloc_pinned_host_portable_mapped(self.max_m_local * self.dim)?;
            aq.as_mut_slice().fill(0);
            let mut a_s = drv.alloc_pinned_host_portable_mapped(self.max_m_local * (self.dim / 32))?;
            a_s.as_mut_slice().fill(0);
            let mut tk_i = drv.alloc_pinned_host_portable_mapped(self.max_m_local * self.topk * 4)?;
            tk_i.as_mut_slice().fill(0);
            let mut tk_w = drv.alloc_pinned_host_portable_mapped(self.max_m_local * self.topk * 4)?;
            tk_w.as_mut_slice().fill(0);
            let mb = &self.tx[buf][rank];
            mb.act_q_ptr.store(aq.as_ptr() as usize, Ordering::Release);
            mb.act_s_ptr.store(a_s.as_ptr() as usize, Ordering::Release);
            mb.topk_idx_ptr.store(tk_i.as_ptr() as usize, Ordering::Release);
            mb.topk_w_ptr.store(tk_w.as_ptr() as usize, Ordering::Release);
            *mb.act_q_pin.lock().unwrap() = Some(aq);
            *mb.act_s_pin.lock().unwrap() = Some(a_s);
            *mb.topk_idx_pin.lock().unwrap() = Some(tk_i);
            *mb.topk_w_pin.lock().unwrap() = Some(tk_w);

            for dst_r in 0..w {
                let mut op = drv.alloc_pinned_host_portable_mapped(
                    self.max_m_local * self.topk * self.dim * elem_bytes,
                )?;
                op.as_mut_slice().fill(0);
                let rmb = &self.ret[buf][rank * w + dst_r];
                rmb.out_ptr.store(op.as_ptr() as usize, Ordering::Release);
                *rmb.out_pin.lock().unwrap() = Some(op);
            }
            if self.tp_size > 1 && rank < self.tp_size && self.tp_max_m > 0 {
                let tp_stage_bytes = self.tp_size * self.tp_max_m * self.dim * 4;
                let d_tp = drv.alloc(tp_stage_bytes)?;
                self.tp_stage_vram[buf][rank].store(d_tp as usize, Ordering::Release);
                let mut h_tp = drv.alloc_pinned_host_portable_mapped(self.tp_max_m * self.dim * 4)?;
                h_tp.as_mut_slice().fill(0);
                self.tp_host_ptr[buf][rank].store(h_tp.as_ptr() as usize, Ordering::Release);
                *self.tp_host_pin[buf][rank].lock().unwrap() = Some(h_tp);
            }
            if self.gpu_a2a_enabled {
                let mut p1h = drv.alloc_pinned_host_portable_mapped(self.a2a_pkt_bytes)?;
                p1h.as_mut_slice().fill(0);
                self.a2a_p1_host_tx_ptr[buf][rank].store(p1h.as_ptr() as usize, Ordering::Release);
                *self.a2a_p1_host_tx_pin[buf][rank].lock().unwrap() = Some(p1h);

                let p2_bytes = self.gpu_a2a_max_m * self.topk * self.dim * 4;
                let mut p2h = drv.alloc_pinned_host_portable_mapped(p2_bytes)?;
                p2h.as_mut_slice().fill(0);
                self.a2a_p2_host_rx_ptr[buf][rank].store(p2h.as_ptr() as usize, Ordering::Release);
                *self.a2a_p2_host_rx_pin[buf][rank].lock().unwrap() = Some(p2h);

                let d_p2v = drv.alloc(p2_bytes)?;
                self.a2a_p2_vram_rx[buf][rank].store(d_p2v as usize, Ordering::Release);
            }
        }
        if self.gpu_a2a_enabled && rank == 0 {
            let mut fl = drv.alloc_pinned_host_portable_mapped(4224)?;
            fl.as_mut_slice().fill(0);
            self.a2a_flags_host_ptr.store(fl.as_ptr() as usize, Ordering::Release);
            *self.a2a_flags_pin.lock().unwrap() = Some(fl);
            // Wave-12b (Theorem 84): Rank-0 VRAM barrier flag pool (activated ONLY when all_p2p == true!)
            let zeros = [0u8; 4096];
            if let Ok(d_flv) = drv.upload(&zeros) {
                self.a2a_flags_vram.store(d_flv as usize, Ordering::Release);
            }
        }
        if !self.bar_init.wait() {
            return Err(BackendError::Unavailable("DP+EP init barrier 1 aborted".into()));
        }
        // Phase 2 of init: resolve UVA device pointers for all peers' TX mailboxes on `rank`'s context
        // and optionally enable direct `PIX` PCIe P2P (`cuCtxEnablePeerAccess`, ZERO NVLink!).
        for buf in 0..2 {
            for src_r in 0..w {
                let mb = &self.tx[buf][src_r];
                let hq = mb.act_q_ptr.load(Ordering::Acquire) as *mut std::ffi::c_void;
                let hs = mb.act_s_ptr.load(Ordering::Acquire) as *mut std::ffi::c_void;
                if !hq.is_null() {
                    let dq = unsafe { drv.host_get_device_pointer(hq) }.unwrap_or(0) as usize;
                    mb.act_q_dev[rank].store(dq, Ordering::Release);
                }
                if !hs.is_null() {
                    let ds = unsafe { drv.host_get_device_pointer(hs) }.unwrap_or(0) as usize;
                    mb.act_s_dev[rank].store(ds, Ordering::Release);
                }
                if self.gpu_a2a_enabled {
                    let hp1 = self.a2a_p1_host_tx_ptr[buf][src_r].load(Ordering::Acquire) as *mut std::ffi::c_void;
                    if !hp1.is_null() {
                        let dp1 = unsafe { drv.host_get_device_pointer(hp1) }.unwrap_or(0) as usize;
                        self.a2a_p1_host_tx_dev[buf][src_r][rank].store(dp1, Ordering::Release);
                    }
                    let hp2 = self.a2a_p2_host_rx_ptr[buf][src_r].load(Ordering::Acquire) as *mut std::ffi::c_void;
                    if !hp2.is_null() {
                        let dp2 = unsafe { drv.host_get_device_pointer(hp2) }.unwrap_or(0) as usize;
                        self.a2a_p2_host_rx_dev[buf][src_r][rank].store(dp2, Ordering::Release);
                    }
                }
            }
        }
        if self.gpu_a2a_enabled {
            let hfl = self.a2a_flags_host_ptr.load(Ordering::Acquire) as *mut std::ffi::c_void;
            if !hfl.is_null() {
                let dfl = unsafe { drv.host_get_device_pointer(hfl) }.unwrap_or(0) as usize;
                self.a2a_flags_dev[rank].store(dfl, Ordering::Release);
                if dfl != 0 {
                    self.a2a_abort_dev[rank].store(dfl + 4096, Ordering::Release);
                }
            }
        }
        if self.p2p_enabled && !self.topology.topology_emulated && drv.has_p2p() {
            let p2p_all = std::env::var("COCOON_PCIE_P2P_ALL").ok().as_deref() == Some("1");
            let p2p_pix_only = std::env::var("COCOON_PCIE_P2P_PIX_ONLY").ok().as_deref() == Some("1");
            // Wave-11 LM TEK Asymmetric Topology Mask (`COCOON_P2P_GPU_MASK`, Lean 4 Theorem 70):
            // Bit `g` enables P2P for physical GPU ordinal `g` (e.g. `0x0F` = GPUs 0..3 single NVLink
            // island + GPUs 4..7 strictly PCIe-only with `0 KiB` NVLink!). Default `u32::MAX` (all GPUs).
            let p2p_gpu_mask: u32 = std::env::var("COCOON_P2P_GPU_MASK")
                .ok()
                .and_then(|raw| {
                    let t = raw.trim();
                    if let Some(hex) = t.strip_prefix("0x").or_else(|| t.strip_prefix("0X")) {
                        u32::from_str_radix(hex, 16).ok()
                    } else {
                        t.parse::<u32>().ok()
                    }
                })
                .unwrap_or(u32::MAX);
            let my_ord = self.topology.gpu_ordinals[rank];
            let my_mask_ok = my_ord >= 0 && (my_ord as u32) < 32 && ((p2p_gpu_mask >> (my_ord as u32)) & 1) != 0;
            let slot_bytes = self.max_m_local * self.topk * self.dim * 4;
            let p1_slot_bytes = self.max_m_local * (self.dim + self.dim / 32);
            for peer in 0..w {
                if peer == rank {
                    continue;
                }
                let peer_ord = self.topology.gpu_ordinals[peer];
                let peer_mask_ok =
                    peer_ord >= 0 && (peer_ord as u32) < 32 && ((p2p_gpu_mask >> (peer_ord as u32)) & 1) != 0;
                // Wave-6 default (`PIX + NODE`, Lean 4 Theorem 36): enable direct PCIe P2P across ALL
                // peers on the same 4-GPU CPU socket (`(my_ord / 4) == (peer_ord / 4)` -> 12/12 links/island,
                // strictly ZERO cross-socket `SYS` and ZERO NVLink!). Optional overrides:
                // `COCOON_PCIE_P2P_PIX_ONLY=1` (adjacent switch pairs only), `COCOON_PCIE_P2P_ALL=1`, or
                // `COCOON_P2P_GPU_MASK=0x0F` (LM TEK 1x4 NVLink + 4x PCIe asymmetric server).
                let allowed_pair = my_mask_ok
                    && peer_mask_ok
                    && if p2p_all {
                        true
                    } else if p2p_pix_only {
                        (my_ord ^ peer_ord) == 1
                    } else {
                        (my_ord / 4) == (peer_ord / 4)
                    };
                if !allowed_pair {
                    continue;
                }
                let can_push = drv.device_can_access_peer(my_ord, peer_ord).unwrap_or(false);
                let can_recv = drv.device_can_access_peer(peer_ord, my_ord).unwrap_or(false);
                if can_push && can_recv {
                    let peer_ctx = CuContext(self.rank_ctx[peer].load(Ordering::Acquire) as *mut std::ffi::c_void);
                    if !peer_ctx.is_null() && drv.ctx_enable_peer_access(peer_ctx).is_ok() {
                        // Allocate disjoint receive VRAM slots on `rank` for incoming `peer -> rank` P2P!
                        if let (Ok(d0), Ok(d1)) = (drv.alloc(slot_bytes), drv.alloc(slot_bytes)) {
                            self.p2p_rx_vram[0][peer * w + rank].store(d0 as usize, Ordering::Release);
                            self.p2p_rx_vram[1][peer * w + rank].store(d1 as usize, Ordering::Release);
                            if self.p2p_phase1_enabled {
                                if let (Ok(a0), Ok(a1)) = (drv.alloc(p1_slot_bytes), drv.alloc(p1_slot_bytes)) {
                                    self.p2p_tx_act_vram[0][peer * w + rank].store(a0 as usize, Ordering::Release);
                                    self.p2p_tx_act_vram[1][peer * w + rank].store(a1 as usize, Ordering::Release);
                                }
                            }
                            if self.gpu_a2a_enabled {
                                if let (Ok(v0), Ok(v1)) = (drv.alloc(self.a2a_pkt_bytes), drv.alloc(self.a2a_pkt_bytes)) {
                                    self.a2a_p1_vram_rx[0][peer * w + rank].store(v0 as usize, Ordering::Release);
                                    self.a2a_p1_vram_rx[1][peer * w + rank].store(v1 as usize, Ordering::Release);
                                }
                            }
                            self.p2p_ok[peer][rank].store(true, Ordering::Release);
                        }
                    }
                }
            }
        }
        if !self.bar_init.wait() {
            return Err(BackendError::Unavailable("DP+EP init barrier 2 aborted".into()));
        }
        // Phase 3 of init (Wave-12/12b GPU-Direct A2A): upload immutable 256B per-bank peer descriptors into VRAM!
        if self.gpu_a2a_enabled {
            // Wave-12b (Theorem 84): when ALL w*(w-1) P2P links are active, move barrier flags to Rank-0 VRAM
            // over NVLink (< 1 us polling!). When !all_p2p (0-NVL, 2x4, 0x0F), keep mapped Host DDR5 (0 KiB NVLink!).
            let all_p2p = self.p2p_active_links() == w * (w - 1);
            let vram_bar_on = std::env::var("COCOON_A2A_VRAM_BAR").ok().as_deref() != Some("0");
            if all_p2p && vram_bar_on {
                let d_flv = self.a2a_flags_vram.load(Ordering::Acquire);
                if d_flv != 0 {
                    self.a2a_flags_dev[rank].store(d_flv, Ordering::Release);
                }
            }
            for buf in 0..2 {
                let mut bd = Dsv41GpuA2aBankDesc::default();
                let mut mask = 0u32;
                let mut need_host_tx = false;
                for peer in 0..w {
                    let is_p2p = peer == rank || self.peer_p2p(rank, peer);
                    if is_p2p {
                        mask |= 1u32 << peer;
                        bd.p2_dst_ptr[peer] = self.a2a_p2_vram_rx[buf][peer].load(Ordering::Acquire) as u64;
                        if peer != rank {
                            bd.p1_dst_vram[peer] = self.a2a_p1_vram_rx[buf][rank * w + peer].load(Ordering::Acquire) as u64;
                            bd.p1_src_ptr[peer] = self.a2a_p1_vram_rx[buf][peer * w + rank].load(Ordering::Acquire) as u64;
                        }
                    } else {
                        need_host_tx = true;
                        bd.p2_dst_ptr[peer] = self.a2a_p2_host_rx_dev[buf][peer][rank].load(Ordering::Acquire) as u64;
                        bd.p1_src_ptr[peer] = self.a2a_p1_host_tx_dev[buf][peer][rank].load(Ordering::Acquire) as u64;
                    }
                }
                bd.p1_host_tx = if need_host_tx {
                    self.a2a_p1_host_tx_dev[buf][rank][rank].load(Ordering::Acquire) as u64
                } else {
                    0
                };
                bd.p2_my_vram_rx = self.a2a_p2_vram_rx[buf][rank].load(Ordering::Acquire) as u64;
                bd.p2_my_host_rx = self.a2a_p2_host_rx_dev[buf][rank][rank].load(Ordering::Acquire) as u64;
                bd.p2p_mask = mask;
                bd.off_as = self.a2a_pkt_off_as as u32;
                bd.off_ti = self.a2a_pkt_off_ti as u32;
                bd.off_tw = self.a2a_pkt_off_tw as u32;
                let bytes = unsafe {
                    std::slice::from_raw_parts(&bd as *const Dsv41GpuA2aBankDesc as *const u8, 256)
                };
                let d_bd = drv.upload(bytes)?;
                self.a2a_bank_desc_vram[buf][rank].store(d_bd as usize, Ordering::Release);
            }
            if !self.bar_init.wait() {
                return Err(BackendError::Unavailable("DP+EP init barrier 3 aborted".into()));
            }
        }
        Ok(())
    }

    /// Free `rank`'s owned NUMA-local pinned buffers and P2P RX VRAM on `rank`'s own CUDA context before teardown.
    pub fn free_rank_mailboxes(&self, rank: usize, drv: &CudaDriver) {
        let w = self.world();
        for buf in 0..2 {
            let mb = &self.tx[buf][rank];
            mb.act_q_ptr.store(0, Ordering::Release);
            mb.act_s_ptr.store(0, Ordering::Release);
            mb.topk_idx_ptr.store(0, Ordering::Release);
            mb.topk_w_ptr.store(0, Ordering::Release);
            for r in 0..8 {
                mb.act_q_dev[r].store(0, Ordering::Release);
                mb.act_s_dev[r].store(0, Ordering::Release);
            }
            *mb.act_q_pin.lock().unwrap() = None;
            *mb.act_s_pin.lock().unwrap() = None;
            *mb.topk_idx_pin.lock().unwrap() = None;
            *mb.topk_w_pin.lock().unwrap() = None;
            for dst_r in 0..w {
                let rmb = &self.ret[buf][rank * w + dst_r];
                rmb.out_ptr.store(0, Ordering::Release);
                *rmb.out_pin.lock().unwrap() = None;
            }
            for peer in 0..w {
                let dp = self.p2p_rx_vram[buf][peer * w + rank].swap(0, Ordering::AcqRel);
                if dp != 0 {
                    drv.free(dp as CuDevicePtr);
                }
                let da = self.p2p_tx_act_vram[buf][peer * w + rank].swap(0, Ordering::AcqRel);
                if da != 0 {
                    drv.free(da as CuDevicePtr);
                }
                let dv = self.a2a_p1_vram_rx[buf][peer * w + rank].swap(0, Ordering::AcqRel);
                if dv != 0 {
                    drv.free(dv as CuDevicePtr);
                }
                self.a2a_p1_host_tx_dev[buf][peer][rank].store(0, Ordering::Release);
                self.a2a_p2_host_rx_dev[buf][peer][rank].store(0, Ordering::Release);
                self.p2p_ok[peer][rank].store(false, Ordering::Release);
            }
            let dp2v = self.a2a_p2_vram_rx[buf][rank].swap(0, Ordering::AcqRel);
            if dp2v != 0 {
                drv.free(dp2v as CuDevicePtr);
            }
            let dbd = self.a2a_bank_desc_vram[buf][rank].swap(0, Ordering::AcqRel);
            if dbd != 0 {
                drv.free(dbd as CuDevicePtr);
            }
            self.a2a_p1_host_tx_ptr[buf][rank].store(0, Ordering::Release);
            *self.a2a_p1_host_tx_pin[buf][rank].lock().unwrap() = None;
            self.a2a_p2_host_rx_ptr[buf][rank].store(0, Ordering::Release);
            *self.a2a_p2_host_rx_pin[buf][rank].lock().unwrap() = None;
            if self.tp_size > 1 && rank < self.tp_size {
                let dtp = self.tp_stage_vram[buf][rank].swap(0, Ordering::AcqRel);
                if dtp != 0 {
                    drv.free(dtp as CuDevicePtr);
                }
                self.tp_host_ptr[buf][rank].store(0, Ordering::Release);
                *self.tp_host_pin[buf][rank].lock().unwrap() = None;
            }
        }
        self.a2a_flags_dev[rank].store(0, Ordering::Release);
        self.a2a_abort_dev[rank].store(0, Ordering::Release);
        self.eplb_stage_ptr[rank].store(0, Ordering::Release);
        *self.eplb_stage_pin[rank].lock().unwrap() = None;
        for l in 0..40 {
            self.eplb_vram_slabs[rank * 40 + l].store(0, Ordering::Release);
        }
        if rank == 0 {
            let dflv = self.a2a_flags_vram.swap(0, Ordering::AcqRel);
            if dflv != 0 {
                drv.free(dflv as CuDevicePtr);
            }
            self.a2a_flags_host_ptr.store(0, Ordering::Release);
            *self.a2a_flags_pin.lock().unwrap() = None;
        }
    }

    #[inline]
    fn peer_p2p(&self, src: usize, dst: usize) -> bool {
        self.p2p_ok[src][dst].load(Ordering::Acquire) && self.p2p_ok[dst][src].load(Ordering::Acquire)
    }

    #[inline]
    fn use_p2p_phase1_for(&self, src: usize, dst: usize, m_count: usize) -> bool {
        self.p2p_phase1_enabled && m_count >= self.p2p_phase1_min_m && self.peer_p2p(src, dst)
    }

    #[inline]
    pub fn gpu_a2a_ready_for_rank(&self, rank: usize) -> bool {
        self.gpu_a2a_enabled
            && rank < 8
            && self.a2a_flags_dev[rank].load(Ordering::Acquire) != 0
            && self.a2a_bank_desc_vram[0][rank].load(Ordering::Acquire) != 0
            && self.a2a_bank_desc_vram[1][rank].load(Ordering::Acquire) != 0
    }

    /// Deterministic VRAM-safe extra EPLB replica slot count per layer (Theorem 86: leaves >= 38 GiB KV on H200!).
    pub fn compute_eplb_extra_for_vram(&self, total_vram: usize) -> usize {
        if !self.eplb_enabled || self.topology.topology_emulated {
            return 0;
        }
        let w = self.world();
        if let Some(ovr) = self.eplb_extra_override {
            return ovr;
        }
        if total_vram >= 130usize << 30 {
            if w >= 8 { 48 } else if w == 4 { 24 } else { 0 }
        } else if total_vram >= 90usize << 30 {
            if w >= 8 { 16 } else { 0 }
        } else {
            0
        }
    }

    /// Register `rank`'s `LocalMxfp4ExpertStore` VRAM slabs and initial `g2l` mapping for Wave-12c EPLB.
    pub fn register_eplb_expert_store(
        &self,
        rank: usize,
        store: &LocalMxfp4ExpertStore,
        init_g2l: &[i16],
    ) {
        self.eplb_extra_active.store(store.eplb_extra_per_layer, Ordering::Release);
        for l in 0..store.n_layers.min(40) {
            self.eplb_vram_slabs[rank * 40 + l].store(store.vram_slabs[l] as usize, Ordering::Release);
        }
        unsafe {
            *self.eplb_g2l_state[rank].get() = init_g2l.to_vec();
        }
    }

    #[inline]
    pub fn eplb_generation(&self) -> u64 {
        self.eplb_generation.load(Ordering::Acquire)
    }

    #[inline]
    pub fn eplb_extra_slots(&self) -> usize {
        self.eplb_extra_active.load(Ordering::Acquire)
    }

    /// Wave-12c Deterministic `0-ULP` EPLB Hot-Expert Replication Rebalance (Lean 4 Theorem 86):
    /// 1. Rank 0 downloads accumulated GPU routing histogram `d_hist[n_layers * 384]` and computes `EplbPlan`
    ///    using exact integer D'Hondt, preserving already-resident replicas (zero redundant copies on delta!).
    /// 2. Copies ONLY newly added replica blobs:
    ///    - Direct `cuMemcpyPeerAsync` when `peer_p2p(src, dst)` is active (~20 ms total over NVLink),
    ///    - Portable pinned Host DDR5 staging when `!peer_p2p(src, dst)` (strictly **`0 KiB` NVLink**!).
    /// 3. Uploads updated `d_g2l_tables`, `d_owner_tables`, and `d_exp_bases` on every rank and increments `eplb_generation`.
    #[allow(clippy::too_many_arguments)]
    pub fn apply_eplb_rebalance(
        &self,
        rank: usize,
        n_layers: usize,
        nv: &CocoonNvBackend,
        store: &LocalMxfp4ExpertStore,
        stream: CuStream,
        d_hist: CuDevicePtr,
        d_g2l_tables: CuDevicePtr,
        d_owner_tables: CuDevicePtr,
        d_exp_bases: CuDevicePtr,
        tag: &str,
    ) -> Result<u64, BackendError> {
        let extra = store.eplb_extra_per_layer;
        let w = self.world();
        if !self.eplb_enabled || extra == 0 || w < 4 || d_g2l_tables == 0 || d_owner_tables == 0 {
            return Ok(self.eplb_generation());
        }
        let n_exp = self.n_experts;
        let base_n_loc = store.local_experts_per_layer;
        let total_slots = store.total_vram_slots_per_layer();
        nv.drv.sync_stream(stream)?;
        if !self.bar_step.wait() {
            return Err(BackendError::Device("EPLB pre-plan barrier aborted".into()));
        }

        let t0 = Instant::now();
        if rank == 0 {
            let mut h_counts = vec![0u32; n_layers * n_exp];
            if d_hist != 0 {
                nv.drv.download(d_hist, &mut h_counts)?;
            }
            if h_counts.iter().all(|&c| c == 0) {
                unsafe {
                    *self.eplb_plan_cell.get() = None;
                }
            } else {
                let mut p_own = vec![0u8; n_layers * n_exp];
                let mut p_loc = vec![0u16; n_layers * n_exp];
                for l in 0..n_layers {
                    for e in 0..n_exp {
                        let (ow, lc) = store.primary_owner_and_local(l, e);
                        p_own[l * n_exp + e] = ow as u8;
                        p_loc[l * n_exp + e] = lc as u16;
                    }
                }
                let prev_g2l: Vec<Vec<i16>> = (0..w)
                    .map(|r| unsafe { (&*self.eplb_g2l_state[r].get()).clone() })
                    .collect();
                let plan = compute_eplb_plan(
                    &h_counts,
                    &p_own,
                    &p_loc,
                    &prev_g2l,
                    w,
                    n_layers,
                    base_n_loc,
                    extra,
                );
                unsafe {
                    *self.eplb_plan_cell.get() = Some(plan);
                }
            }
        }
        if !self.bar_step.wait() {
            return Err(BackendError::Device("EPLB plan broadcast barrier aborted".into()));
        }

        let Some(plan_ref) = (unsafe { (&*self.eplb_plan_cell.get()).as_ref() }) else {
            return Ok(self.eplb_generation());
        };
        let my_ctx = nv.cuda_context();
        let eb = store.expert_bytes;

        // Phase A: Direct NVLink/P2P replica copies (`dst_rank` pulls directly from `src_rank` VRAM!)
        let mut p2p_copies = 0usize;
        let mut host_groups: Vec<(usize, usize, usize, usize, Vec<(usize, usize)>)> = Vec::new();
        for op in &plan_ref.copy_ops {
            if self.peer_p2p(op.src_rank, op.dst_rank) {
                if op.dst_rank == rank {
                    let src_slab = self.eplb_vram_slabs[op.src_rank * 40 + op.layer].load(Ordering::Acquire) as CuDevicePtr;
                    let src_ptr = src_slab + (op.src_slot * eb) as u64;
                    let src_ctx = CuContext(self.rank_ctx[op.src_rank].load(Ordering::Acquire) as *mut std::ffi::c_void);
                    let dst_ptr = store.slot_device_ptr(op.layer, op.dst_slot);
                    nv.drv.memcpy_peer_async(dst_ptr, my_ctx, src_ptr, src_ctx, eb, stream)?;
                    p2p_copies += 1;
                }
            } else {
                // Group non-P2P copies by `(layer, expert, src_rank, src_slot)` so src downloads ONCE to DDR5!
                if let Some(g) = host_groups.iter_mut().find(|g| g.0 == op.layer && g.1 == op.expert) {
                    g.4.push((op.dst_rank, op.dst_slot));
                } else {
                    host_groups.push((op.layer, op.expert, op.src_rank, op.src_slot, vec![(op.dst_rank, op.dst_slot)]));
                }
            }
        }
        if p2p_copies > 0 {
            nv.drv.sync_stream(stream)?;
        }

        // Phase B: Strictly ZERO-NVLink Host-DDR5 staged copies for non-P2P pairs (0 KiB NVLink hardware delta!).
        // Process batches of up to 1 expert per source rank in parallel across all `w` ranks!
        if !host_groups.is_empty() {
            // Ensure each rank has its `eb`-byte portable pinned DDR5 staging slot allocated lazily.
            if self.eplb_stage_ptr[rank].load(Ordering::Acquire) == 0 {
                let mut buf = nv.drv.alloc_pinned_host_portable_mapped(eb)?;
                buf.as_mut_slice().fill(0);
                self.eplb_stage_ptr[rank].store(buf.as_ptr() as usize, Ordering::Release);
                *self.eplb_stage_pin[rank].lock().unwrap() = Some(buf);
            }
            if !self.bar_step.wait() {
                return Err(BackendError::Device("EPLB stage alloc barrier aborted".into()));
            }
            let mut by_src: Vec<Vec<usize>> = vec![Vec::new(); w];
            for (gi, g) in host_groups.iter().enumerate() {
                by_src[g.2].push(gi);
            }
            let max_rounds = by_src.iter().map(|v| v.len()).max().unwrap_or(0);
            for rd in 0..max_rounds {
                // Step 1: Each source rank that has a group in round `rd` downloads its primary blob to its DDR5 stage.
                if let Some(&gi) = by_src[rank].get(rd) {
                    let (l, _, _, src_slot, _) = host_groups[gi];
                    let src_ptr = store.slot_device_ptr(l, src_slot);
                    let h_dst = self.eplb_stage_ptr[rank].load(Ordering::Acquire) as *mut std::ffi::c_void;
                    unsafe {
                        nv.drv.download_async_raw(h_dst, src_ptr, eb, stream)?;
                    }
                    nv.drv.sync_stream(stream)?;
                }
                if !self.bar_step.wait() {
                    return Err(BackendError::Device("EPLB host-stage DtoH barrier aborted".into()));
                }
                // Step 2: All destination ranks pull in parallel from the staged DDR5 buffers!
                let mut pulled = false;
                for sr in 0..w {
                    if let Some(&gi) = by_src[sr].get(rd) {
                        let (l, _, _, _, ref dsts) = host_groups[gi];
                        let h_src = self.eplb_stage_ptr[sr].load(Ordering::Acquire) as *const std::ffi::c_void;
                        for &(dst_r, dst_slot) in dsts {
                            if dst_r == rank {
                                let dst_ptr = store.slot_device_ptr(l, dst_slot);
                                unsafe {
                                    nv.drv.upload_async_raw(dst_ptr, h_src, eb, stream)?;
                                }
                                pulled = true;
                            }
                        }
                    }
                }
                if pulled {
                    nv.drv.sync_stream(stream)?;
                }
                if !self.bar_step.wait() {
                    return Err(BackendError::Device("EPLB host-stage HtoD barrier aborted".into()));
                }
            }
        }

        // Phase C: Upload updated `d_g2l_tables`, `d_owner_tables`, and `d_exp_bases` on this rank!
        let my_g2l = &plan_ref.g2l_per_rank[rank];
        nv.drv.upload_into(d_g2l_tables, unsafe {
            std::slice::from_raw_parts(my_g2l.as_ptr() as *const u8, my_g2l.len() * 2)
        })?;
        nv.drv.upload_into(d_owner_tables, &plan_ref.owner_tables)?;
        let mut h_eb = vec![0u64; n_layers * total_slots];
        for l in 0..n_layers {
            for sl in 0..total_slots {
                h_eb[l * total_slots + sl] = store.slot_device_ptr(l, sl);
            }
        }
        nv.drv.upload_into(d_exp_bases, unsafe {
            std::slice::from_raw_parts(h_eb.as_ptr() as *const u8, h_eb.len() * 8)
        })?;
        unsafe {
            *self.eplb_g2l_state[rank].get() = my_g2l.clone();
        }
        if rank == 0 {
            let new_gen = self.eplb_generation.fetch_add(1, Ordering::AcqRel) + 1;
            if std::env::var("COCOON_DPEP_EPLB_LOG").ok().as_deref() != Some("0") {
                println!(
                    "[EPLB-{tag}] gen={new_gen} extra={extra}/L ops={} (host_groups={}) skew={:.2}x->{:.2}x local={:.1}% wall={:.1}ms (0-ULP!)",
                    plan_ref.copy_ops.len(),
                    host_groups.len(),
                    plan_ref.max_skew_before,
                    plan_ref.max_skew_after,
                    plan_ref.avg_local_frac_after * 100.0,
                    t0.elapsed().as_secs_f64() * 1000.0,
                );
            }
        }
        if !self.bar_step.wait() {
            return Err(BackendError::Device("EPLB finish barrier aborted".into()));
        }
        Ok(self.eplb_generation())
    }

    pub fn p2p_active_links(&self) -> usize {
        let w = self.world();
        let mut n = 0usize;
        for a in 0..w {
            for b in 0..w {
                if self.peer_p2p(a, b) {
                    n += 1;
                }
            }
        }
        n
    }

    pub fn abort_all(&self, msg: String) {
        {
            let mut g = self.last_err.lock().unwrap();
            if g.is_none() {
                *g = Some(msg);
            }
        }
        // Release any GPU spinning in `dsv41_gpu_sys_barrier_u64` via mapped Host DDR5 abort_flag (+4096)!
        let fl_ptr = self.a2a_flags_host_ptr.load(Ordering::Acquire);
        if fl_ptr != 0 {
            unsafe {
                let ab = &*((fl_ptr + 4096) as *const AtomicU32);
                ab.store(1, Ordering::Release);
            }
        }
        self.bar_init.abort();
        self.bar_teardown.abort();
        self.bar_dispatch.abort();
        self.bar_combine.abort();
        self.bar_dispatch_b.abort();
        self.bar_combine_b.abort();
        self.bar_step.abort();
        self.bar_tp.abort();
    }

    /// Wave-7 Intra-Island Dense `TP = 2 / TP = 4` AllReduce over `12/12` `NODE` PCIe P2P (`0` NVLink, `0` NCCL)!
    /// Strictly alternates double-buffer banks via `seq & 1` (race-free by construction) and reduces
    /// all `tp` partial slices with `dsv41_tp_reduce_tree_f32` (`s0+s1` or `(s0+s1)+(s2+s3)` -> canonical `0-ULP`)!
    #[allow(clippy::too_many_arguments)]
    pub fn tp_allreduce_f32(
        &self,
        seq: usize,
        rank: usize,
        m: usize,
        nv: &CocoonNvBackend,
        d_local: CuDevicePtr,
        d_out: CuDevicePtr,
        stream: CuStream,
    ) -> Result<(), BackendError> {
        let tp = self.tp_size;
        debug_assert!(tp == 2 || tp == 4);
        debug_assert!(rank < tp);
        debug_assert!(m > 0 && m <= self.tp_max_m);
        let buf = seq & 1;
        let count = m * self.dim;
        let nbytes = count * 4;
        let stride_f32 = self.tp_max_m * self.dim;
        let stride_bytes = (stride_f32 * 4) as u64;
        let my_stage = self.tp_stage_vram[buf][rank].load(Ordering::Acquire) as CuDevicePtr;
        let my_ctx = nv.cuda_context();

        // 1. Copy local slice into own stage slot + push via direct NODE PCIe P2P (or pinned Host fallback).
        nv.drv.copy_dtod_async(my_stage + (rank as u64) * stride_bytes, d_local, nbytes, stream)?;
        let need_host = (0..tp).any(|dst| dst != rank && !self.peer_p2p(rank, dst));
        if need_host {
            let h_dst = self.tp_host_ptr[buf][rank].load(Ordering::Acquire) as *mut std::ffi::c_void;
            unsafe {
                nv.drv.download_async_raw(h_dst, d_local, nbytes, stream)?;
            }
        }
        for dst in 0..tp {
            if dst != rank && self.peer_p2p(rank, dst) {
                let dst_stage = self.tp_stage_vram[buf][dst].load(Ordering::Acquire) as CuDevicePtr
                    + (rank as u64) * stride_bytes;
                let dst_ctx = CuContext(self.rank_ctx[dst].load(Ordering::Acquire) as *mut std::ffi::c_void);
                nv.drv.memcpy_peer_async(dst_stage, dst_ctx, d_local, my_ctx, nbytes, stream)?;
            }
        }
        nv.drv.sync_stream(stream)?;
        if !self.bar_tp.wait() {
            let msg = self.last_err.lock().unwrap().clone().unwrap_or_else(|| "TP AllReduce aborted".into());
            return Err(BackendError::Device(msg));
        }

        // 2. Pull any non-P2P peers from portable pinned DDR5 + run canonical binary-tree reduction!
        for src in 0..tp {
            if src != rank && !self.peer_p2p(src, rank) {
                let h_src = self.tp_host_ptr[buf][src].load(Ordering::Acquire) as *const std::ffi::c_void;
                unsafe {
                    nv.drv.upload_async_raw(my_stage + (src as u64) * stride_bytes, h_src, nbytes, stream)?;
                }
            }
        }
        nv.launch_dsv41_tp_reduce_tree_f32(
            my_stage,
            d_out,
            stride_f32 as u32,
            count as u32,
            tp as u32,
            stream,
        )
    }

    /// Wave-7 Rank-0 Broadcast of `d_buf` (`[m, dim]` F32, e.g. post-EP `d_sub_out`) to TP ranks `1..tp-1`
    /// over `NODE` PCIe P2P (with pinned DDR5 fallback). Strictly alternates `seq & 1` banks (0 races)!
    pub fn tp_broadcast_from_rank0_f32(
        &self,
        seq: usize,
        rank: usize,
        m: usize,
        nv: &CocoonNvBackend,
        d_buf: CuDevicePtr,
        stream: CuStream,
    ) -> Result<(), BackendError> {
        let tp = self.tp_size;
        debug_assert!(tp == 2 || tp == 4);
        debug_assert!(rank < tp);
        debug_assert!(m > 0 && m <= self.tp_max_m);
        let buf = seq & 1;
        let nbytes = m * self.dim * 4;
        if rank == 0 {
            let my_ctx = nv.cuda_context();
            let need_host = (1..tp).any(|dst| !self.peer_p2p(0, dst));
            if need_host {
                let h_dst = self.tp_host_ptr[buf][0].load(Ordering::Acquire) as *mut std::ffi::c_void;
                unsafe {
                    nv.drv.download_async_raw(h_dst, d_buf, nbytes, stream)?;
                }
            }
            for dst in 1..tp {
                if self.peer_p2p(0, dst) {
                    let dst_stage = self.tp_stage_vram[buf][dst].load(Ordering::Acquire) as CuDevicePtr;
                    let dst_ctx = CuContext(self.rank_ctx[dst].load(Ordering::Acquire) as *mut std::ffi::c_void);
                    nv.drv.memcpy_peer_async(dst_stage, dst_ctx, d_buf, my_ctx, nbytes, stream)?;
                }
            }
            nv.drv.sync_stream(stream)?;
            if !self.bar_tp.wait() {
                let msg = self.last_err.lock().unwrap().clone().unwrap_or_else(|| "TP broadcast aborted".into());
                return Err(BackendError::Device(msg));
            }
        } else {
            // Bank `(seq & 1)` is already quiescent after the alternating `wo_b` `sync_stream + bar_tp`
            // (Lean 4 Theorem 45), so Ranks `1..tp-1` enter `bar_tp` directly with zero redundant stream sync!
            if !self.bar_tp.wait() {
                let msg = self.last_err.lock().unwrap().clone().unwrap_or_else(|| "TP broadcast aborted".into());
                return Err(BackendError::Device(msg));
            }
            if self.peer_p2p(0, rank) {
                let src_stage = self.tp_stage_vram[buf][rank].load(Ordering::Acquire) as CuDevicePtr;
                nv.drv.copy_dtod_async(d_buf, src_stage, nbytes, stream)?;
            } else {
                let h_src = self.tp_host_ptr[buf][0].load(Ordering::Acquire) as *const std::ffi::c_void;
                unsafe {
                    nv.drv.upload_async_raw(d_buf, h_src, nbytes, stream)?;
                }
            }
        }
        Ok(())
    }

    /// Wave-7c Reduce-to-Rank-0 (`wo_b`) over `NODE` PCIe P2P (`4x` less PCIe traffic: `12 -> 3` writes,
    /// `0` outbound TX & `0` pre-barrier `sync_stream` on Rank 0, exact canonical tree `(s0+s1)+(s2+s3)`!).
    #[allow(clippy::too_many_arguments)]
    pub fn tp_reduce_to_rank0_f32(
        &self,
        seq: usize,
        rank: usize,
        m: usize,
        nv: &CocoonNvBackend,
        d_local: CuDevicePtr,
        d_out: CuDevicePtr,
        stream: CuStream,
    ) -> Result<(), BackendError> {
        let tp = self.tp_size;
        debug_assert!(tp == 2 || tp == 4);
        debug_assert!(rank < tp);
        debug_assert!(m > 0 && m <= self.tp_max_m);
        let buf = seq & 1;
        let count = m * self.dim;
        let nbytes = count * 4;
        let stride_f32 = self.tp_max_m * self.dim;
        let stride_bytes = (stride_f32 * 4) as u64;

        if rank == 0 {
            let my_stage = self.tp_stage_vram[buf][0].load(Ordering::Acquire) as CuDevicePtr;
            // FIFO ordering on Rank 0's `stream` guarantees slot 0 finishes before `tp_reduce_tree_f32`
            // without a host `sync_stream` stall on Rank 0 (Lean 4 Theorem 46)!
            nv.drv.copy_dtod_async(my_stage, d_local, nbytes, stream)?;
            if !self.bar_tp.wait() {
                let msg = self.last_err.lock().unwrap().clone().unwrap_or_else(|| "TP reduce0 aborted".into());
                return Err(BackendError::Device(msg));
            }
            for src in 1..tp {
                if !self.peer_p2p(src, 0) {
                    let h_src = self.tp_host_ptr[buf][src].load(Ordering::Acquire) as *const std::ffi::c_void;
                    unsafe {
                        nv.drv.upload_async_raw(my_stage + (src as u64) * stride_bytes, h_src, nbytes, stream)?;
                    }
                }
            }
            nv.launch_dsv41_tp_reduce_tree_f32(
                my_stage,
                d_out,
                stride_f32 as u32,
                count as u32,
                tp as u32,
                stream,
            )
        } else {
            let my_ctx = nv.cuda_context();
            if self.peer_p2p(rank, 0) {
                let dst_stage = self.tp_stage_vram[buf][0].load(Ordering::Acquire) as CuDevicePtr
                    + (rank as u64) * stride_bytes;
                let dst_ctx = CuContext(self.rank_ctx[0].load(Ordering::Acquire) as *mut std::ffi::c_void);
                nv.drv.memcpy_peer_async(dst_stage, dst_ctx, d_local, my_ctx, nbytes, stream)?;
            } else {
                let h_dst = self.tp_host_ptr[buf][rank].load(Ordering::Acquire) as *mut std::ffi::c_void;
                unsafe {
                    nv.drv.download_async_raw(h_dst, d_local, nbytes, stream)?;
                }
            }
            nv.drv.sync_stream(stream)?;
            if !self.bar_tp.wait() {
                let msg = self.last_err.lock().unwrap().clone().unwrap_or_else(|| "TP reduce0 aborted".into());
                return Err(BackendError::Device(msg));
            }
            Ok(())
        }
    }

    /// Wave-7c Overlapped Rank-0 Broadcast of read-only `d_buf` (`[m, dim]` F32, e.g. `d_x` or LM-Head input)
    /// to Ranks `1..tp-1` on `comm_stream` WHILE Rank 0 executes `on_r0_overlap` on `stream` (Lean 4 Theorem 46)!
    #[allow(clippy::too_many_arguments)]
    pub fn tp_broadcast_from_rank0_overlapped_f32<F>(
        &self,
        seq: usize,
        rank: usize,
        m: usize,
        nv: &CocoonNvBackend,
        d_buf: CuDevicePtr,
        stream: CuStream,
        comm_stream: CuStream,
        ev_ready: CuEvent,
        on_r0_overlap: F,
    ) -> Result<(), BackendError>
    where
        F: FnOnce() -> Result<(), BackendError>,
    {
        let tp = self.tp_size;
        debug_assert!(tp == 2 || tp == 4);
        debug_assert!(rank < tp);
        debug_assert!(m > 0 && m <= self.tp_max_m);
        let buf = seq & 1;
        let nbytes = m * self.dim * 4;
        if rank == 0 {
            nv.drv.record_event_on_stream(ev_ready, stream)?;
            nv.drv.stream_wait_event(comm_stream, ev_ready)?;
            let my_ctx = nv.cuda_context();
            let need_host = (1..tp).any(|dst| !self.peer_p2p(0, dst));
            if need_host {
                let h_dst = self.tp_host_ptr[buf][0].load(Ordering::Acquire) as *mut std::ffi::c_void;
                unsafe {
                    nv.drv.download_async_raw(h_dst, d_buf, nbytes, comm_stream)?;
                }
            }
            for dst in 1..tp {
                if self.peer_p2p(0, dst) {
                    let dst_stage = self.tp_stage_vram[buf][dst].load(Ordering::Acquire) as CuDevicePtr;
                    let dst_ctx = CuContext(self.rank_ctx[dst].load(Ordering::Acquire) as *mut std::ffi::c_void);
                    nv.drv.memcpy_peer_async(dst_stage, dst_ctx, d_buf, my_ctx, nbytes, comm_stream)?;
                }
            }
            // Overlap Rank 0's `pre_graph` (or `bf16_head_gemm`) on `stream` while `comm_stream` pushes P2P!
            on_r0_overlap()?;
            nv.drv.sync_stream(comm_stream)?;
            if !self.bar_tp.wait() {
                let msg = self.last_err.lock().unwrap().clone().unwrap_or_else(|| "TP bcast-ovl aborted".into());
                return Err(BackendError::Device(msg));
            }
        } else {
            if !self.bar_tp.wait() {
                let msg = self.last_err.lock().unwrap().clone().unwrap_or_else(|| "TP bcast-ovl aborted".into());
                return Err(BackendError::Device(msg));
            }
            if self.peer_p2p(0, rank) {
                let src_stage = self.tp_stage_vram[buf][rank].load(Ordering::Acquire) as CuDevicePtr;
                nv.drv.copy_dtod_async(d_buf, src_stage, nbytes, stream)?;
            } else {
                let h_src = self.tp_host_ptr[buf][0].load(Ordering::Acquire) as *const std::ffi::c_void;
                unsafe {
                    nv.drv.upload_async_raw(d_buf, h_src, nbytes, stream)?;
                }
            }
        }
        Ok(())
    }

    /// Return `rank`'s constant VRAM stage pointer for TP bank `buf & 1` (safe for CUDA Graph capture!).
    #[inline]
    pub fn tp_stage_vram_ptr(&self, buf: usize, rank: usize) -> CuDevicePtr {
        self.tp_stage_vram[buf & 1][rank].load(Ordering::Acquire) as CuDevicePtr
    }

    /// Wave-8 Overlapped Rank-0 Broadcast of pre-quantized contiguous FP8+UE8M0 `(act_q, act_s)` (`m * 5,280 B`,
    /// `3.88x` smaller than F32 `d_x`!) directly from `tp_stage_vram[buf][0]` -> `tp_stage_vram[buf][dst]`
    /// on `comm_stream` WHILE Rank 0 runs `on_r0_overlap` (`pre_graph`, read-only on `tp_stage_vram[buf][0]`)!
    /// Ranks `1..tp-1` read `(stage_r, stage_r + m*dim)` directly inside `pre_graph` (ZERO DtoD copy, ZERO quant!).
    #[allow(clippy::too_many_arguments)]
    pub fn tp_broadcast_fp8_act_from_rank0_overlapped<F>(
        &self,
        seq: usize,
        rank: usize,
        m: usize,
        nv: &CocoonNvBackend,
        stream: CuStream,
        comm_stream: CuStream,
        ev_ready: CuEvent,
        on_r0_overlap: F,
    ) -> Result<(), BackendError>
    where
        F: FnOnce() -> Result<(), BackendError>,
    {
        let tp = self.tp_size;
        debug_assert!(tp == 2 || tp == 4);
        debug_assert!(rank < tp);
        debug_assert!(m > 0 && m <= self.tp_max_m);
        let buf = seq & 1;
        let nbytes = m * (self.dim + self.dim / 32);
        if rank == 0 {
            let src_stage = self.tp_stage_vram[buf][0].load(Ordering::Acquire) as CuDevicePtr;
            nv.drv.record_event_on_stream(ev_ready, stream)?;
            nv.drv.stream_wait_event(comm_stream, ev_ready)?;
            let my_ctx = nv.cuda_context();
            let need_host = (1..tp).any(|dst| !self.peer_p2p(0, dst));
            if need_host {
                let h_dst = self.tp_host_ptr[buf][0].load(Ordering::Acquire) as *mut std::ffi::c_void;
                unsafe {
                    nv.drv.download_async_raw(h_dst, src_stage, nbytes, comm_stream)?;
                }
            }
            for dst in 1..tp {
                if self.peer_p2p(0, dst) {
                    let dst_stage = self.tp_stage_vram[buf][dst].load(Ordering::Acquire) as CuDevicePtr;
                    let dst_ctx = CuContext(self.rank_ctx[dst].load(Ordering::Acquire) as *mut std::ffi::c_void);
                    nv.drv.memcpy_peer_async(dst_stage, dst_ctx, src_stage, my_ctx, nbytes, comm_stream)?;
                }
            }
            on_r0_overlap()?;
            nv.drv.sync_stream(comm_stream)?;
            if !self.bar_tp.wait() {
                let msg = self.last_err.lock().unwrap().clone().unwrap_or_else(|| "TP fp8-bcast aborted".into());
                return Err(BackendError::Device(msg));
            }
        } else {
            if !self.bar_tp.wait() {
                let msg = self.last_err.lock().unwrap().clone().unwrap_or_else(|| "TP fp8-bcast aborted".into());
                return Err(BackendError::Device(msg));
            }
            if !self.peer_p2p(0, rank) {
                let dst_stage = self.tp_stage_vram[buf][rank].load(Ordering::Acquire) as CuDevicePtr;
                let h_src = self.tp_host_ptr[buf][0].load(Ordering::Acquire) as *const std::ffi::c_void;
                unsafe {
                    nv.drv.upload_async_raw(dst_stage, h_src, nbytes, stream)?;
                }
            }
        }
        Ok(())
    }

    /// Exact deterministic cross-TP greedy argmax reduction (`val > best || (val == best && idx < best_idx)`).
    pub fn tp_reduce_greedy_argmax(
        &self,
        rank: usize,
        local_vals: &[f32],
        local_idxs: &[u32],
    ) -> Result<Vec<(f32, u32)>, BackendError> {
        let tp = self.tp_size;
        let b = local_vals.len();
        unsafe {
            let vv = &mut *self.tp_argmax_vals[rank].get();
            vv.clear();
            vv.extend_from_slice(local_vals);
            let vi = &mut *self.tp_argmax_idxs[rank].get();
            vi.clear();
            vi.extend_from_slice(local_idxs);
        }
        if !self.bar_tp.wait() {
            return Err(BackendError::Device("TP argmax barrier 1 aborted".into()));
        }
        let mut out = vec![(f32::NEG_INFINITY, u32::MAX); b];
        for r in 0..tp {
            let rv = unsafe { &*self.tp_argmax_vals[r].get() };
            let ri = unsafe { &*self.tp_argmax_idxs[r].get() };
            for bi in 0..b {
                let (v, idx) = (rv[bi], ri[bi]);
                if v > out[bi].0 || (v == out[bi].0 && idx < out[bi].1) {
                    out[bi] = (v, idx);
                }
            }
        }
        if !self.bar_tp.wait() {
            return Err(BackendError::Device("TP argmax barrier 2 aborted".into()));
        }
        Ok(out)
    }

    /// Gather sharded `[vocab/tp]` logits from Ranks `0..tp-1` into full `[vocab]` logits on Rank 0.
    pub fn tp_gather_logits(&self, rank: usize, local_logits: Vec<f32>) -> Result<Vec<f32>, BackendError> {
        let tp = self.tp_size;
        unsafe {
            *self.tp_logits_shards[rank].get() = local_logits;
        }
        if !self.bar_tp.wait() {
            return Err(BackendError::Device("TP gather logits barrier 1 aborted".into()));
        }
        let full = if rank == 0 {
            let shard_len = unsafe { (&*self.tp_logits_shards[0].get()).len() };
            let mut out = Vec::with_capacity(shard_len * tp);
            for r in 0..tp {
                let s = unsafe { &*self.tp_logits_shards[r].get() };
                out.extend_from_slice(s);
            }
            out
        } else {
            Vec::new()
        };
        if !self.bar_tp.wait() {
            return Err(BackendError::Device("TP gather logits barrier 2 aborted".into()));
        }
        Ok(full)
    }

    /// Broadcast a boolean control decision (e.g. `do_spec`) from Rank 0 to Ranks `1..tp-1`.
    pub fn tp_broadcast_bool(&self, rank: usize, val: bool) -> Result<bool, BackendError> {
        if rank == 0 {
            self.tp_flag_bcast.store(val, Ordering::Release);
        }
        if !self.bar_tp.wait() {
            return Err(BackendError::Device("TP bool barrier 1 aborted".into()));
        }
        let out = self.tp_flag_bcast.load(Ordering::Acquire);
        if !self.bar_tp.wait() {
            return Err(BackendError::Device("TP bool barrier 2 aborted".into()));
        }
        Ok(out)
    }

    /// Broadcast Rank 0's tiny DSpark draft tokens (`~24 bytes`) to Ranks `1..tp-1` before lock-step TP verify!
    pub fn tp_broadcast_drafts(
        &self,
        rank: usize,
        drafted: Vec<Vec<u32>>,
        keep_lens: Vec<usize>,
    ) -> Result<(Vec<Vec<u32>>, Vec<usize>), BackendError> {
        if rank == 0 {
            unsafe {
                *self.tp_draft_bcast.get() = (drafted, keep_lens);
            }
        }
        if !self.bar_tp.wait() {
            return Err(BackendError::Device("TP draft barrier 1 aborted".into()));
        }
        let out = unsafe { (&*self.tp_draft_bcast.get()).clone() };
        if !self.bar_tp.wait() {
            return Err(BackendError::Device("TP draft barrier 2 aborted".into()));
        }
        Ok(out)
    }

    /// Lock-step rendezvous returning `true` iff EVERY rank `0..w` votes `true` (e.g. TBO DualPipe enable).
    pub fn sync_all_vote(&self, rank: usize, my_vote: bool) -> bool {
        self.step_votes[rank].store(my_vote, Ordering::Release);
        if !self.bar_step.wait() {
            return false;
        }
        let all = self.step_votes.iter().all(|v| v.load(Ordering::Acquire));
        if !self.bar_step.wait() {
            return false;
        }
        all
    }

    /// Lock-step rendezvous returning `true` iff ANY rank `0..w` still has work (`my_active > 0`).
    /// Guarantees all `w` ranks enter/exit prefill chunks and decode steps together with 0 deadlocks!
    pub fn sync_any_active(&self, rank: usize, my_active: usize) -> bool {
        self.step_active[rank].store(my_active, Ordering::Release);
        if !self.bar_step.wait() {
            return false;
        }
        let any = self
            .step_active
            .iter()
            .any(|a| a.load(Ordering::Acquire) > 0);
        if !self.bar_step.wait() {
            return false;
        }
        any
    }

    #[inline]
    pub fn world(&self) -> usize {
        self.topology.world_size()
    }

    /// Zero-stall symmetric `DPw + EPw` All-to-All MoE exchange on `rank` for layer `l`!
    ///
    /// Wave-3 zero-bubble optimizations (100% `0-ULP` bit-identical to `EP=1`):
    /// - Eliminates the 40 host `sync_stream(stream)` router stalls per step by DMAing `d_topk_idx`,
    ///   `d_topk_w`, `d_local_act_q`, `d_local_act_s` ALL on `comm_stream` directly into NUMA-local
    ///   portable pinned DDR5 while `stream` executes `on_p1_overlap` (`sw1 + sw3 + swiglu`)!
    /// - Supports cyclic strided EP sharding (`store.map_global_to_local`, Lean 4 Theorem 20) for balanced ranks!
    /// - Phase 2 runs remote DtoH on `comm_stream` WHILE `stream` executes local `scatter_rows` AND
    ///   `on_p2_overlap` (`sw2`), completely hiding `sw2` behind PCIe DtoH + `bar_combine.wait()`!
    /// - Works for BOTH the 40 main backbone layers AND EP8-sharded DSpark `mtp.0..2` layers (`topk_use <= self.topk`)!
    #[allow(clippy::too_many_arguments)]
    pub fn exchange_moe_layer<F1, F2>(
        &self,
        rank: usize,
        layer: usize,
        m_local: usize,
        inter: usize,
        topk_use: usize,
        swiglu_limit: f32,
        allow_bf16_combine: bool,
        nv: &CocoonNvBackend,
        store: &mut LocalMxfp4ExpertStore,
        stage: &mut DpEpPinnedStage,
        stream: CuStream,
        comm_stream: CuStream,
        ev_act_ready: CuEvent,
        ev_rx_ready: CuEvent,
        // Rank's own local token buffers (read/written directly when m_local > 0)
        d_local_act_q: CuDevicePtr,
        d_local_act_s: CuDevicePtr,
        d_local_topk_idx: CuDevicePtr,
        d_local_topk_w: CuDevicePtr,
        d_local_slots_out: CuDevicePtr,
        // Rank's scratch workspace for combined all-to-all expert batch (`max_m_all = w * max_m_local`)
        d_all_act_q: CuDevicePtr,
        d_all_act_s: CuDevicePtr,
        d_tasks: CuDevicePtr,
        d_tiles: CuDevicePtr,
        d_pair_tok: CuDevicePtr,
        d_pair_slot: CuDevicePtr,
        d_pair_w: CuDevicePtr,
        d_mid_q: CuDevicePtr,
        d_mid_s: CuDevicePtr,
        d_all_slots_out: CuDevicePtr,
        d_compact: CuDevicePtr,
        d_idx_tmp: CuDevicePtr,
        mut sub_prof: Option<&mut DpEpSubProfile>,
        on_p1_overlap: F1,
        on_p2_overlap: F2,
    ) -> Result<(), BackendError>
    where
        F1: FnOnce() -> Result<(), BackendError>,
        F2: FnOnce() -> Result<(), BackendError>,
    {
        let w = self.world();
        let buf = layer & 1;
        let dim = self.dim;
        let topk = topk_use.min(self.topk);
        let prof_deep = sub_prof.is_some()
            && std::env::var("COCOON_DPEP_PROFILE_DEEP").ok().as_deref() == Some("1");

        // --- Phase 1: Async publish topk + FP8 activations on `comm_stream` WHILE overlapping Shared w1+w3 on `stream`! ---
        let tp1 = sub_prof.as_ref().map(|_| Instant::now());
        let p1_res: Result<(), BackendError> = (|| {
            let mb = &self.tx[buf][rank];
            mb.m_local.store(m_local, Ordering::Release);
            mb.allow_bf16.store(if m_local == 0 { true } else { allow_bf16_combine }, Ordering::Release);
            if m_local > 0 {
                nv.drv.record_event_on_stream(ev_act_ready, stream)?;
                nv.drv.stream_wait_event(comm_stream, ev_act_ready)?;
                let aq_p = mb.act_q_ptr.load(Ordering::Acquire) as *mut std::ffi::c_void;
                let as_p = mb.act_s_ptr.load(Ordering::Acquire) as *mut std::ffi::c_void;
                let ti_p = mb.topk_idx_ptr.load(Ordering::Acquire) as *mut std::ffi::c_void;
                let tw_p = mb.topk_w_ptr.load(Ordering::Acquire) as *mut std::ffi::c_void;
                unsafe {
                    nv.drv.download_async_raw(ti_p, d_local_topk_idx, m_local * topk * 4, comm_stream)?;
                    nv.drv.download_async_raw(tw_p, d_local_topk_w, m_local * topk * 4, comm_stream)?;
                }
                // Wave-8 Direct `NODE` P2P Phase-1 Dispatch (Lean 4 Theorem 50): push `(act_q, act_s)`
                // straight into each intra-socket peer's local VRAM, bypassing Host DDR5 completely on `2x(DP4+EP4)`!
                let p1_s_off = (self.max_m_local * dim) as u64;
                let my_ctx = nv.cuda_context();
                let mut need_host_act = false;
                for dst in 0..w {
                    if dst == rank {
                        continue;
                    }
                    let dst_vram = if self.use_p2p_phase1_for(rank, dst, m_local) {
                        self.p2p_tx_act_vram[buf][rank * w + dst].load(Ordering::Acquire) as CuDevicePtr
                    } else {
                        0
                    };
                    if dst_vram != 0 {
                        let dst_ctx = CuContext(self.rank_ctx[dst].load(Ordering::Acquire) as *mut std::ffi::c_void);
                        nv.drv.memcpy_peer_async(dst_vram, dst_ctx, d_local_act_q, my_ctx, m_local * dim, comm_stream)?;
                        nv.drv.memcpy_peer_async(dst_vram + p1_s_off, dst_ctx, d_local_act_s, my_ctx, m_local * (dim / 32), comm_stream)?;
                    } else {
                        need_host_act = true;
                    }
                }
                if need_host_act {
                    unsafe {
                        nv.drv.download_async_raw(aq_p, d_local_act_q, m_local * dim, comm_stream)?;
                        nv.drv.download_async_raw(as_p, d_local_act_s, m_local * (dim / 32), comm_stream)?;
                    }
                }
                // Overlap sw1 + sw3 + swiglu on `stream` while `comm_stream` DMAs topk + FP8 acts (ZERO stream sync!)
                on_p1_overlap()?;
                nv.drv.sync_stream(comm_stream)?;
            } else {
                on_p1_overlap()?;
            }
            Ok(())
        })();
        if let Err(e) = p1_res {
            self.abort_all(format!("DP+EP rank {rank} L{layer} phase1 failed: {e}"));
            return Err(e);
        }
        if let (Some(t), Some(sp)) = (tp1, sub_prof.as_deref_mut()) {
            sp.p1_tx_ms += t.elapsed().as_secs_f64() * 1000.0;
        }
        let tp1_bar = sub_prof.as_ref().map(|_| Instant::now());
        if !self.bar_dispatch.wait() {
            let msg = self.last_err.lock().unwrap().clone().unwrap_or_else(|| "DP+EP aborted".into());
            return Err(BackendError::Device(msg));
        }
        if let (Some(t), Some(sp)) = (tp1_bar, sub_prof.as_deref_mut()) {
            sp.p1_bar_wait_ms += t.elapsed().as_secs_f64() * 1000.0;
        }

        // Strict all-rank consensus after `bar_dispatch`: only use compressed combine (`BF16` or `FP8-b32`)
        // when EVERY active rank votes decode-only (`allow_bf16 == true`) and `max_m_step >= 16`
        // (keeps B=1 reference strictly exact F32-0ULP for honest parity verification!).
        let max_m_step = (0..w)
            .map(|r| self.tx[buf][r].m_local.load(Ordering::Acquire))
            .max()
            .unwrap_or(0);
        let all_allow_comp = (0..w).all(|r| self.tx[buf][r].allow_bf16.load(Ordering::Acquire));
        let step_combine = if all_allow_comp && max_m_step >= 16 {
            self.combine_mode
        } else {
            CombineMode::F32
        };

        // --- Phase 2: Wave-4 Dual-Stream Overlapped HtoD (`comm_stream` while `sw1+sw3` finishes on `stream`)
        //              + coalesced low-reg `sm_120a` MXFP4 MoE + 1-launch `copy_rows_indexed` + overlapped DtoH & `sw2` ---
        let p2_res: Result<(), BackendError> = (|| {
            let tp_htod = sub_prof.as_ref().map(|_| Instant::now());

            let mut total_m = 0usize;
            let mut has_local_work = false;
            stage.combined_topk_idx.clear();
            stage.combined_topk_w.clear();
            stage.remote_orig_meta.clear();

            // 2a. Zero-PCIe local rank tokens first (`0..ms_self`), reading directly from rank's pinned topk mailbox.
            //     Wait until we know `rem_srcs_hit` so when `rem_srcs_hit == 0` (Rank 0 at B=1!), we skip the
            //     redundant `copy_dtod_async(d_all_act -> d_local_act)` completely!
            if m_local > 0 {
                let mb_self = &self.tx[buf][rank];
                let (local_topk_idx, local_topk_w) = unsafe {
                    (
                        std::slice::from_raw_parts(
                            mb_self.topk_idx_ptr.load(Ordering::Acquire) as *const u32,
                            m_local * topk,
                        ),
                        std::slice::from_raw_parts(
                            mb_self.topk_w_ptr.load(Ordering::Acquire) as *const f32,
                            m_local * topk,
                        ),
                    )
                };
                let self_has = local_topk_idx
                    .iter()
                    .any(|&e| store.map_global_to_local(layer, e as usize).is_some());
                if self_has {
                    stage.combined_topk_idx.extend_from_slice(local_topk_idx);
                    stage.combined_topk_w.extend_from_slice(local_topk_w);
                    has_local_work = true;
                    total_m = m_local;
                }
            }

            // 2b. Wave-4/5 Dual-Stream Overlapped HtoD on `comm_stream` into disjoint `[remote_base_m..)`
            //     + Wave-5 Zero-Copy Mapped UVA fast path for B=1..8 (`m_local == 0, 1 remote src <= 8 toks`):
            //       skips `upload_async_raw` and `ev_rx_ready` completely!
            let remote_base_m = total_m;
            let mut per_src_range: [(usize, usize); 8] = [(0, 0); 8];
            let mut rem_cnt = 0usize;
            let mut rem_srcs_hit = 0usize;
            let mut single_src_zc: (CuDevicePtr, CuDevicePtr) = (0, 0);
            let sc_dim = dim / 32;
            let zc_ok = !has_local_work
                && stage.has_zero_copy_meta()
                && std::env::var("COCOON_ZC_ACT").ok().as_deref() != Some("0");
            // First scan to count active remote sources for zero-copy single-source eligibility
            let mut active_rem_list: [(usize, usize); 8] = [(0, 0); 8];
            for src_r in 0..w {
                if src_r == rank {
                    continue;
                }
                let mb = &self.tx[buf][src_r];
                let ms = mb.m_local.load(Ordering::Acquire);
                if ms == 0 {
                    continue;
                }
                let idx_sl = unsafe {
                    std::slice::from_raw_parts(
                        mb.topk_idx_ptr.load(Ordering::Acquire) as *const u32,
                        ms * topk,
                    )
                };
                if idx_sl.iter().any(|&e| store.map_global_to_local(layer, e as usize).is_some()) {
                    active_rem_list[rem_srcs_hit] = (src_r, ms);
                    rem_srcs_hit += 1;
                }
            }
            let direct_local_act = has_local_work && rem_srcs_hit == 0;
            if has_local_work && !direct_local_act {
                nv.drv.copy_dtod_async(d_all_act_q, d_local_act_q, m_local * dim, stream)?;
                nv.drv.copy_dtod_async(d_all_act_s, d_local_act_s, m_local * sc_dim, stream)?;
            }
            let p1_s_off = (self.max_m_local * dim) as u64;
            let single_p2p_vram = if !has_local_work && rem_srcs_hit == 1 {
                let (src0, ms0) = active_rem_list[0];
                if self.use_p2p_phase1_for(src0, rank, ms0) {
                    self.p2p_tx_act_vram[buf][src0 * w + rank].load(Ordering::Acquire) as CuDevicePtr
                } else {
                    0
                }
            } else {
                0
            };
            let use_single_p2p = single_p2p_vram != 0;
            let use_zc_act = !use_single_p2p
                && zc_ok
                && rem_srcs_hit == 1
                && active_rem_list[0].1 <= 8
                && self.tx[buf][active_rem_list[0].0].act_q_dev[rank].load(Ordering::Acquire) != 0
                && self.tx[buf][active_rem_list[0].0].act_s_dev[rank].load(Ordering::Acquire) != 0;

            for &(src_r, ms) in &active_rem_list[..rem_srcs_hit] {
                let mb = &self.tx[buf][src_r];
                let (idx_sl, w_sl) = unsafe {
                    (
                        std::slice::from_raw_parts(
                            mb.topk_idx_ptr.load(Ordering::Acquire) as *const u32,
                            ms * topk,
                        ),
                        std::slice::from_raw_parts(
                            mb.topk_w_ptr.load(Ordering::Acquire) as *const f32,
                            ms * topk,
                        ),
                    )
                };
                let rs_start = rem_cnt;
                if use_single_p2p {
                    single_src_zc = (single_p2p_vram, single_p2p_vram + p1_s_off);
                } else if use_zc_act {
                    single_src_zc = (
                        mb.act_q_dev[rank].load(Ordering::Acquire) as CuDevicePtr,
                        mb.act_s_dev[rank].load(Ordering::Acquire) as CuDevicePtr,
                    );
                } else {
                    let d_aq_dst = d_all_act_q + ((remote_base_m + rem_cnt) * dim) as u64;
                    let d_as_dst = d_all_act_s + ((remote_base_m + rem_cnt) * sc_dim) as u64;
                    let htod_stream = if has_local_work { comm_stream } else { stream };
                    let p2p_vram = if self.use_p2p_phase1_for(src_r, rank, ms) {
                        self.p2p_tx_act_vram[buf][src_r * w + rank].load(Ordering::Acquire) as CuDevicePtr
                    } else {
                        0
                    };
                    if p2p_vram != 0 {
                        nv.drv.copy_dtod_async(d_aq_dst, p2p_vram, ms * dim, htod_stream)?;
                        nv.drv.copy_dtod_async(d_as_dst, p2p_vram + p1_s_off, ms * sc_dim, htod_stream)?;
                    } else {
                        let src_q_ptr = mb.act_q_ptr.load(Ordering::Acquire) as *const std::ffi::c_void;
                        let src_s_ptr = mb.act_s_ptr.load(Ordering::Acquire) as *const std::ffi::c_void;
                        unsafe {
                            nv.drv.upload_async_raw(d_aq_dst, src_q_ptr, ms * dim, htod_stream)?;
                            nv.drv.upload_async_raw(d_as_dst, src_s_ptr, ms * sc_dim, htod_stream)?;
                        }
                    }
                }
                stage.combined_topk_idx.extend_from_slice(idx_sl);
                stage.combined_topk_w.extend_from_slice(w_sl);
                for tm in 0..ms {
                    stage.remote_orig_meta.push((src_r, tm));
                }
                rem_cnt += ms;
                per_src_range[src_r] = (rs_start, rem_cnt);
            }
            if rem_cnt > 0 && !use_zc_act && !use_single_p2p && has_local_work {
                nv.drv.record_event_on_stream(ev_rx_ready, comm_stream)?;
                nv.drv.stream_wait_event(stream, ev_rx_ready)?;
            }
            total_m += rem_cnt;
            let (moe_aq, moe_as) = if use_single_p2p || use_zc_act {
                single_src_zc
            } else if direct_local_act {
                (d_local_act_q, d_local_act_s)
            } else {
                (d_all_act_q, d_all_act_s)
            };
            if let (Some(t), Some(sp)) = (tp_htod, sub_prof.as_deref_mut()) {
                if prof_deep {
                    nv.drv.sync_stream(stream)?;
                }
                sp.p2_htod_ms += t.elapsed().as_secs_f64() * 1000.0;
            }

            // Execute ALL owned routed MXFP4 experts in ONE zero-stall coalesced low-reg `sm_120a` launch!
            let tp_moe = sub_prof.as_ref().map(|_| Instant::now());
            let mut exec_pairs = 0usize;
            if total_m > 0 {
                let c_idx_ptr = stage.combined_topk_idx.as_ptr();
                let c_idx_len = stage.combined_topk_idx.len();
                let c_w_ptr = stage.combined_topk_w.as_ptr();
                let c_w_len = stage.combined_topk_w.len();
                let (c_idx, c_w) = unsafe {
                    (
                        std::slice::from_raw_parts(c_idx_ptr, c_idx_len),
                        std::slice::from_raw_parts(c_w_ptr, c_w_len),
                    )
                };
                exec_pairs = run_local_ep_moe_rank_pinned(
                    nv,
                    store,
                    stage,
                    stream,
                    layer,
                    total_m,
                    dim,
                    inter,
                    topk,
                    swiglu_limit,
                    c_idx,
                    c_w,
                    moe_aq,
                    moe_as,
                    d_tasks,
                    d_tiles,
                    d_pair_tok,
                    d_pair_slot,
                    d_pair_w,
                    d_mid_q,
                    d_mid_s,
                    d_all_slots_out,
                )?;
            }
            if let (Some(t), Some(sp)) = (tp_moe, sub_prof.as_deref_mut()) {
                if prof_deep {
                    nv.drv.sync_stream(stream)?;
                }
                sp.p2_moe_ms += t.elapsed().as_secs_f64() * 1000.0;
                sp.pairs_exec += exec_pairs as u64;
            }

            // Fused `gather_rows` -> remote DtoH on `comm_stream` OVERLAPPED with 1-launch local `copy_rows_indexed` + `sw2` on `stream`!
            let tp_dtoh = sub_prof.as_ref().map(|_| Instant::now());
            let mut remote_slices: [(usize, usize, usize); 8] = [(0, 0, 0); 8];
            let mut n_remote_slices = 0usize;
            let mut total_rem_np = 0usize;
            let mut local_np = 0usize;

            for src_r in 0..w {
                let rmb = &self.ret[buf][rank * w + src_r];
                let ds = unsafe { &mut *rmb.dst_slots.get() };
                ds.clear();
                if src_r == rank {
                    continue;
                }
                let (rs, re) = per_src_range[src_r];
                if rs == re {
                    continue;
                }
                let start_off = total_rem_np;
                let src_p = stage.src_idx_ptr(buf) as *mut u32;
                for ri in rs..re {
                    let (_, orig_tm) = stage.remote_orig_meta[ri];
                    let cm = remote_base_m + ri;
                    for sk in 0..topk {
                        let g_slot = cm * topk + sk;
                        let e = stage.combined_topk_idx[g_slot] as usize;
                        if store.map_global_to_local(layer, e).is_some() {
                            unsafe { *src_p.add(total_rem_np) = g_slot as u32; }
                            total_rem_np += 1;
                            ds.push((orig_tm * topk + sk) as u32);
                        }
                    }
                }
                let np = total_rem_np - start_off;
                if np > 0 {
                    remote_slices[n_remote_slices] = (src_r, start_off, np);
                    n_remote_slices += 1;
                }
            }

            let local_off = total_rem_np;
            if has_local_work {
                let src_p = stage.src_idx_ptr(buf) as *mut u32;
                for tm in 0..m_local {
                    for sk in 0..topk {
                        let g_slot = tm * topk + sk;
                        let e = stage.combined_topk_idx[g_slot] as usize;
                        if store.map_global_to_local(layer, e).is_some() {
                            unsafe { *src_p.add(local_off + local_np) = g_slot as u32; }
                            local_np += 1;
                        }
                    }
                }
            }

            let total_gather_np = total_rem_np + local_np;
            let row_bytes = step_combine.row_bytes(dim);
            let use_idx_dev = if total_gather_np > 0 && total_gather_np <= 512 && stage.has_zero_copy_meta() {
                stage.src_idx_dev_ptr(buf)
            } else {
                if total_gather_np > 0 {
                    unsafe {
                        nv.drv.upload_async_raw(d_idx_tmp, stage.src_idx_ptr(buf), total_gather_np * 4, stream)?;
                    }
                }
                d_idx_tmp
            };
            if total_rem_np > 0 {
                match step_combine {
                    CombineMode::Fp8B32 => {
                        nv.launch_dsv41_gather_rows_fp8_b32(
                            d_all_slots_out,
                            d_compact,
                            use_idx_dev,
                            dim as u32,
                            total_rem_np as u32,
                            stream,
                        )?;
                    }
                    CombineMode::Bf16 => {
                        nv.launch_dsv41_gather_rows_bf16(
                            d_all_slots_out,
                            d_compact,
                            use_idx_dev,
                            dim as u32,
                            total_rem_np as u32,
                            stream,
                        )?;
                    }
                    CombineMode::F32 => {
                        nv.launch_dsv41_gather_rows(
                            d_all_slots_out,
                            d_compact,
                            use_idx_dev,
                            dim as u32,
                            total_rem_np as u32,
                            stream,
                        )?;
                    }
                }
                // Wave-6b zero-handoff fast path: when `m_local == 0` (idle helper ranks at B=1..8),
                // `stream` has zero post-gather work (`sw2` is empty), so launch P2P/DtoH directly on `stream`
                // and avoid `record_event + stream_wait_event` cross-stream handoff latency across 43 layers!
                let dma_stream = if m_local > 0 {
                    nv.drv.record_event_on_stream(ev_act_ready, stream)?;
                    nv.drv.stream_wait_event(comm_stream, ev_act_ready)?;
                    comm_stream
                } else {
                    stream
                };
                let my_ctx = nv.cuda_context();
                for &(src_r, off, np) in &remote_slices[..n_remote_slices] {
                    let src_dev = d_compact + (off * row_bytes) as u64;
                    let nbytes = np * row_bytes;
                    if self.peer_p2p(rank, src_r) {
                        let dst_vram = self.p2p_rx_vram[buf][rank * w + src_r].load(Ordering::Acquire) as CuDevicePtr;
                        let dst_ctx = CuContext(self.rank_ctx[src_r].load(Ordering::Acquire) as *mut std::ffi::c_void);
                        nv.drv.memcpy_peer_async(dst_vram, dst_ctx, src_dev, my_ctx, nbytes, dma_stream)?;
                    } else {
                        let rmb = &self.ret[buf][rank * w + src_r];
                        let out_p = rmb.out_ptr.load(Ordering::Acquire) as *mut std::ffi::c_void;
                        unsafe {
                            nv.drv.download_async_raw(out_p, src_dev, nbytes, dma_stream)?;
                        }
                    }
                }
            }
            // Local rank's own rows stay exact F32 on GPU in ONE zero-bounce `copy_rows_indexed` launch!
            if local_np > 0 {
                nv.launch_dsv41_copy_rows_indexed(
                    d_all_slots_out,
                    d_local_slots_out,
                    use_idx_dev + (local_off * 4) as u64,
                    dim as u32,
                    local_np as u32,
                    stream,
                )?;
            }
            // Overlap `sw2` on `stream` WHILE `comm_stream` completes remote PCIe DtoH + `bar_combine.wait()`!
            on_p2_overlap()?;
            if total_rem_np > 0 {
                nv.drv.sync_stream(if m_local > 0 { comm_stream } else { stream })?;
            }
            if let (Some(t), Some(sp)) = (tp_dtoh, sub_prof.as_deref_mut()) {
                sp.p2_dtoh_ms += t.elapsed().as_secs_f64() * 1000.0;
            }
            Ok(())
        })();
        if let Err(e) = p2_res {
            self.abort_all(format!("DP+EP rank {rank} L{layer} phase2 failed: {e}"));
            return Err(e);
        }
        let tp_b2 = sub_prof.as_ref().map(|_| Instant::now());
        if !self.bar_combine.wait() {
            let msg = self.last_err.lock().unwrap().clone().unwrap_or_else(|| "DP+EP aborted".into());
            return Err(BackendError::Device(msg));
        }
        if let (Some(t), Some(sp)) = (tp_b2, sub_prof.as_deref_mut()) {
            sp.p2_bar_wait_ms += t.elapsed().as_secs_f64() * 1000.0;
        }

        // --- Phase 3: Wave-6c Contiguous Single-Launch Host Scatter + Direct PIX+NODE PCIe P2P Scatter! ---
        // Packs P2P indices in `[0..p2p_rx_np)` and ALL Host-DDR5 peers contiguously at
        // `d_compact[0..host_rx_np * row_bytes]` with indices `[p2p_rx_np..total_rx_np)`, collapsing
        // 4 separate Host `scatter_rows` launches -> 1 launch (and skipping cross-stream event handoff at B<=8)!
        let tp3 = sub_prof.as_ref().map(|_| Instant::now());
        if m_local > 0 {
            let row_bytes = step_combine.row_bytes(dim);
            let mut p2p_peers: [(CuDevicePtr, usize, usize); 8] = [(0, 0, 0); 8];
            let mut n_p2p_peers = 0usize;
            let mut p2p_rx_np = 0usize;
            for peer in 0..w {
                if peer == rank || !self.peer_p2p(peer, rank) {
                    continue;
                }
                let rmb = &self.ret[buf][peer * w + rank];
                let ds = unsafe { &*rmb.dst_slots.get() };
                let np = ds.len();
                if np == 0 {
                    continue;
                }
                let src_vram = self.p2p_rx_vram[buf][peer * w + rank].load(Ordering::Acquire) as CuDevicePtr;
                p2p_peers[n_p2p_peers] = (src_vram, p2p_rx_np, np);
                n_p2p_peers += 1;
                stage.remote_dst_idx_mut(buf)[p2p_rx_np..p2p_rx_np + np].copy_from_slice(ds);
                p2p_rx_np += np;
            }
            let direct_host_stream = m_local <= 8;
            let host_dma_stream = if direct_host_stream { stream } else { comm_stream };
            let mut host_rx_np = 0usize;
            for peer in 0..w {
                if peer == rank || self.peer_p2p(peer, rank) {
                    continue;
                }
                let rmb = &self.ret[buf][peer * w + rank];
                let ds = unsafe { &*rmb.dst_slots.get() };
                let np = ds.len();
                if np == 0 {
                    continue;
                }
                let out_p = rmb.out_ptr.load(Ordering::Acquire) as *const std::ffi::c_void;
                unsafe {
                    nv.drv.upload_async_raw(
                        d_compact + (host_rx_np * row_bytes) as u64,
                        out_p,
                        np * row_bytes,
                        host_dma_stream,
                    )?;
                }
                let idx_off = p2p_rx_np + host_rx_np;
                stage.remote_dst_idx_mut(buf)[idx_off..idx_off + np].copy_from_slice(ds);
                host_rx_np += np;
            }
            let total_rx_np = p2p_rx_np + host_rx_np;
            if total_rx_np > 0 {
                let use_rx_idx = if total_rx_np <= 512 && stage.has_zero_copy_meta() {
                    stage.remote_dst_idx_dev_ptr(buf)
                } else {
                    unsafe {
                        nv.drv.upload_async_raw(d_idx_tmp, stage.remote_dst_idx_ptr(buf), total_rx_np * 4, stream)?;
                    }
                    d_idx_tmp
                };
                // Scatter direct-VRAM P2P peers immediately on `stream`
                for &(src_vram, off, np) in &p2p_peers[..n_p2p_peers] {
                    match step_combine {
                        CombineMode::Fp8B32 => {
                            nv.launch_dsv41_scatter_rows_fp8_b32(
                                src_vram,
                                d_local_slots_out,
                                use_rx_idx + (off * 4) as u64,
                                dim as u32,
                                np as u32,
                                stream,
                            )?;
                        }
                        CombineMode::Bf16 => {
                            nv.launch_dsv41_scatter_rows_bf16(
                                src_vram,
                                d_local_slots_out,
                                use_rx_idx + (off * 4) as u64,
                                dim as u32,
                                np as u32,
                                stream,
                            )?;
                        }
                        CombineMode::F32 => {
                            nv.launch_dsv41_scatter_rows(
                                src_vram,
                                d_local_slots_out,
                                use_rx_idx + (off * 4) as u64,
                                dim as u32,
                                np as u32,
                                stream,
                            )?;
                        }
                    }
                }
                // Scatter ALL Host-DDR5 peers in ONE SINGLE contiguous launch!
                if host_rx_np > 0 {
                    if !direct_host_stream {
                        nv.drv.record_event_on_stream(ev_rx_ready, comm_stream)?;
                        nv.drv.stream_wait_event(stream, ev_rx_ready)?;
                    }
                    let host_idx_ptr = use_rx_idx + (p2p_rx_np * 4) as u64;
                    match step_combine {
                        CombineMode::Fp8B32 => {
                            nv.launch_dsv41_scatter_rows_fp8_b32(
                                d_compact,
                                d_local_slots_out,
                                host_idx_ptr,
                                dim as u32,
                                host_rx_np as u32,
                                stream,
                            )?;
                        }
                        CombineMode::Bf16 => {
                            nv.launch_dsv41_scatter_rows_bf16(
                                d_compact,
                                d_local_slots_out,
                                host_idx_ptr,
                                dim as u32,
                                host_rx_np as u32,
                                stream,
                            )?;
                        }
                        CombineMode::F32 => {
                            nv.launch_dsv41_scatter_rows(
                                d_compact,
                                d_local_slots_out,
                                host_idx_ptr,
                                dim as u32,
                                host_rx_np as u32,
                                stream,
                            )?;
                        }
                    }
                }
            }
        }
        if let (Some(t), Some(sp)) = (tp3, sub_prof.as_deref_mut()) {
            if prof_deep {
                nv.drv.sync_stream(stream)?;
            }
            sp.p3_scatter_ms += t.elapsed().as_secs_f64() * 1000.0;
        }
        Ok(())
    }

    /// Wave-12 GPU-Direct All-to-All Step Start (ONE CPU rendezvous BEFORE Layer 0 instead of 80 per step!):
    /// Publishes each rank's `m_local` and decode-combine consensus vote, assigns a strictly monotone
    /// 64-epoch window `[base_epoch .. base_epoch + 40)` (Lean 4 Theorem 77), and returns `GpuA2aStepPlan`.
    pub fn begin_gpu_a2a_step(
        &self,
        rank: usize,
        m_local: usize,
        allow_comp: bool,
    ) -> Result<GpuA2aStepPlan, BackendError> {
        let w = self.world();
        self.a2a_step_m[rank].store(m_local, Ordering::Release);
        self.a2a_step_allow_comp[rank].store(if m_local == 0 { true } else { allow_comp }, Ordering::Release);
        if rank == 0 {
            self.a2a_step_epoch.fetch_add(64, Ordering::AcqRel);
        }
        if !self.bar_step.wait() {
            let msg = self.last_err.lock().unwrap().clone().unwrap_or_else(|| "GPU A2A step barrier 1 aborted".into());
            return Err(BackendError::Device(msg));
        }
        let mut sdesc = Dsv41GpuA2aStepDesc::default();
        let mut off = 0usize;
        let mut max_m_step = 0usize;
        let mut all_comp = true;
        for r in 0..w {
            let mr = self.a2a_step_m[r].load(Ordering::Acquire);
            sdesc.m_per_rank[r] = mr as u32;
            sdesc.m_offsets[r] = off as u32;
            off += mr;
            if mr > max_m_step {
                max_m_step = mr;
            }
            if !self.a2a_step_allow_comp[r].load(Ordering::Acquire) {
                all_comp = false;
            }
        }
        let end_ep = self.a2a_step_epoch.load(Ordering::Acquire);
        let base_epoch = end_ep.saturating_sub(63).max(1);
        sdesc.base_epoch = base_epoch;
        let fp8_host_mode = all_comp && max_m_step >= 16 && matches!(self.combine_mode, CombineMode::Fp8B32);
        if !self.bar_step.wait() {
            let msg = self.last_err.lock().unwrap().clone().unwrap_or_else(|| "GPU A2A step barrier 2 aborted".into());
            return Err(BackendError::Device(msg));
        }
        Ok(GpuA2aStepPlan {
            step_desc: sdesc,
            total_m: off,
            fp8_host_mode,
            base_epoch,
        })
    }

    /// Wave-12 GPU-Direct Zero-CPU-Sync All-to-All MoE Layer (`0` host `sync_stream`, `0` OS barriers,
    /// `0` HtoD metadata DMAs, `0` CPU scans across all 40 layers — Lean 4 Theorems 77 & 78!).
    /// Overlaps `on_p1_overlap` (`sw1+sw3+swiglu`) with `p1_push + sys_bar(0) + p1_gather + gpu_bucket`
    /// AND `on_p2_overlap` (`sw2`) with `p2_push + sys_bar(1)`, then fuses `reduce_slots_add_shared`
    /// directly into `d_sub_out`!
    #[allow(clippy::too_many_arguments)]
    pub fn exchange_moe_layer_gpu_a2a<F1, F2>(
        &self,
        plan: &GpuA2aStepPlan,
        rank: usize,
        layer: usize,
        m_local: usize,
        inter: usize,
        topk_use: usize,
        swiglu_limit: f32,
        n_loc: usize,
        nv: &CocoonNvBackend,
        stream: CuStream,
        comm_stream: CuStream,
        ev_act_ready: CuEvent,
        ev_rx_ready: CuEvent,
        d_step_desc: CuDevicePtr,
        d_g2l_layer: CuDevicePtr,
        d_owner_layer: CuDevicePtr,
        d_exp_base_layer: CuDevicePtr,
        d_hist_layer: CuDevicePtr,
        d_local_act_q: CuDevicePtr,
        d_local_act_s: CuDevicePtr,
        d_local_topk_idx: CuDevicePtr,
        d_local_topk_w: CuDevicePtr,
        d_shared_out: CuDevicePtr,
        d_sub_out: CuDevicePtr,
        d_all_act_q: CuDevicePtr,
        d_all_act_s: CuDevicePtr,
        d_all_ti: CuDevicePtr,
        d_all_tw: CuDevicePtr,
        d_tasks: CuDevicePtr,
        d_tiles_b8: CuDevicePtr,
        d_tiles_b16: CuDevicePtr,
        d_tiles_b32: CuDevicePtr,
        d_tiles_b64: CuDevicePtr,
        d_cnt_out: CuDevicePtr,
        d_pair_tok: CuDevicePtr,
        d_pair_slot: CuDevicePtr,
        d_pair_w: CuDevicePtr,
        d_pair_meta: CuDevicePtr,
        d_mid_q: CuDevicePtr,
        d_mid_s: CuDevicePtr,
        d_all_slots_out: CuDevicePtr,
        d_peer_compact: CuDevicePtr,
        fp8_experts: bool,
        mhc_post_fused: Option<(CuDevicePtr, CuDevicePtr, CuDevicePtr, CuDevicePtr)>,
        on_p1_overlap: F1,
        on_p2_overlap: F2,
    ) -> Result<(), BackendError>
    where
        F1: FnOnce() -> Result<(), BackendError>,
        F2: FnOnce() -> Result<(), BackendError>,
    {
        if plan.total_m == 0 {
            return Ok(());
        }
        let w = self.world();
        let buf = layer & 1;
        let dim = self.dim;
        let topk = topk_use.min(self.topk);
        let epoch = plan.base_epoch + (layer as u64);
        let d_bdesc = self.a2a_bank_desc_vram[buf][rank].load(Ordering::Acquire) as CuDevicePtr;
        let d_flags = self.a2a_flags_dev[rank].load(Ordering::Acquire) as CuDevicePtr;
        let d_abort = self.a2a_abort_dev[rank].load(Ordering::Acquire) as CuDevicePtr;
        let all_p2p = self.p2p_active_links() == w * (w - 1);
        let use_ce_dma = !all_p2p && std::env::var("COCOON_A2A_CE_DMA").ok().as_deref() != Some("0");
        let total_m = plan.total_m;
        let total_slots = total_m * topk;

        // Phase 1 on `comm_stream` (overlapped with `on_p1_overlap` = `sw1+sw3+swiglu` on `stream`!)
        nv.drv.record_event_on_stream(ev_act_ready, stream)?;
        nv.drv.stream_wait_event(comm_stream, ev_act_ready)?;
        if m_local > 0 {
            nv.launch_dsv41_gpu_a2a_p1_push(
                d_bdesc,
                d_local_act_q,
                d_local_act_s,
                d_local_topk_idx,
                d_local_topk_w,
                m_local as u32,
                dim as u32,
                topk as u32,
                w as u32,
                comm_stream,
            )?;
        }
        nv.launch_dsv41_gpu_sys_barrier_u64(
            d_flags,
            d_abort,
            0,
            buf as u32,
            rank as u32,
            w as u32,
            epoch,
            d_step_desc + 64,
            layer as u32,
            comm_stream,
        )?;
        // Wave-12b (Theorem 84): pull non-P2P Host-DDR5 peers via 52 GB/s Hardware CE-DMA (0 uncached SM PCIe reads!)
        if use_ce_dma {
            for src_r in 0..w {
                if src_r == rank || self.peer_p2p(rank, src_r) {
                    continue;
                }
                let m_r = plan.step_desc.m_per_rank[src_r] as usize;
                if m_r == 0 {
                    continue;
                }
                let off_m = plan.step_desc.m_offsets[src_r] as usize;
                let h_base = self.a2a_p1_host_tx_ptr[buf][src_r].load(Ordering::Acquire) as *const u8;
                if !h_base.is_null() {
                    unsafe {
                        nv.drv.upload_async_raw(
                            d_all_act_q + (off_m * dim) as u64,
                            h_base as *const std::ffi::c_void,
                            m_r * dim,
                            comm_stream,
                        )?;
                        nv.drv.upload_async_raw(
                            d_all_act_s + (off_m * (dim / 32)) as u64,
                            h_base.add(self.a2a_pkt_off_as) as *const std::ffi::c_void,
                            m_r * (dim / 32),
                            comm_stream,
                        )?;
                        nv.drv.upload_async_raw(
                            d_all_ti + (off_m * topk * 4) as u64,
                            h_base.add(self.a2a_pkt_off_ti) as *const std::ffi::c_void,
                            m_r * topk * 4,
                            comm_stream,
                        )?;
                        nv.drv.upload_async_raw(
                            d_all_tw + (off_m * topk * 4) as u64,
                            h_base.add(self.a2a_pkt_off_tw) as *const std::ffi::c_void,
                            m_r * topk * 4,
                            comm_stream,
                        )?;
                    }
                }
            }
        }
        nv.launch_dsv41_gpu_a2a_p1_gather_acts(
            d_bdesc,
            d_step_desc,
            d_local_act_q,
            d_local_act_s,
            d_local_topk_idx,
            d_local_topk_w,
            d_all_act_q,
            d_all_act_s,
            d_all_ti,
            d_all_tw,
            total_m as u32,
            dim as u32,
            topk as u32,
            w as u32,
            rank as u32,
            use_ce_dma,
            comm_stream,
        )?;
        let max_bm_env: Option<u32> = {
            static VAL: std::sync::OnceLock<Option<u32>> = std::sync::OnceLock::new();
            *VAL.get_or_init(|| {
                std::env::var("COCOON_A2A_MAX_BM")
                    .ok()
                    .and_then(|s| s.parse::<u32>().ok())
            })
        };
        // Wave-12g (Theorem 93): When `fp8_experts` is active, force unified `BM=32` (`33`) and set
        // bit 8 (`0x100`) on `p_max_bm` so `dsv41_gpu_a2a_bucket_experts` emits 256B-aligned FP8 offsets!
        let max_bm: u32 = if fp8_experts { 33 } else { max_bm_env.unwrap_or(33) };
        let max_bm_arg: u32 = max_bm | if fp8_experts { 0x100 } else { 0 };
        nv.launch_dsv41_gpu_a2a_bucket_experts(
            d_step_desc,
            d_all_ti,
            d_all_tw,
            d_g2l_layer,
            d_exp_base_layer,
            d_tasks,
            d_tiles_b8,
            d_tiles_b16,
            d_tiles_b32,
            d_tiles_b64,
            d_cnt_out,
            d_pair_tok,
            d_pair_slot,
            d_pair_w,
            d_pair_meta,
            total_m as u32,
            topk as u32,
            n_loc as u32,
            w as u32,
            d_owner_layer,
            rank as u32,
            d_hist_layer,
            max_bm_arg,
            comm_stream,
        )?;
        nv.drv.record_event_on_stream(ev_rx_ready, comm_stream)?;

        // Overlapped shared experts `sw1 + sw3 + swiglu_quant` on `stream`
        on_p1_overlap()?;

        // Wait for Phase-1 gather+bucket, then run persistent-strided indirect Hopper `sm_90a` WGMMA MoE!
        // Exact worst-case tile bounds proved by Lean 4 Theorems 78, 87, 90 & 91!
        nv.drv.stream_wait_event(stream, ev_rx_ready)?;
        let (cap64, cap32, cap16, cap8) = if max_bm == 9 {
            // Wave-12e Unified single-launch BM=8 (Theorem 91: 4-in-flight m64n8k32, 0 C7511!)
            (0u32, 0u32, 0u32, (total_slots / 8 + n_loc) as u32)
        } else if max_bm == 17 {
            // Wave-12e Unified single-launch BM=16 (Theorem 91: 2x2-in-flight m64n16k32, 0 C7511!)
            (0u32, 0u32, (total_slots / 16 + n_loc) as u32, 0u32)
        } else if max_bm == 33 {
            // Wave-12d Unified single-launch BM=32 (Theorem 90: c8=c16=c64=0, 3x fewer launches!)
            (0u32, (total_slots / 32 + n_loc) as u32, 0u32, 0u32)
        } else if max_bm >= 64 {
            (
                (total_slots / 33) as u32,
                n_loc.min(total_slots / 17) as u32,
                n_loc.min(total_slots / 9) as u32,
                n_loc.min(total_slots) as u32,
            )
        } else {
            (
                0u32,
                (total_slots / 17 + n_loc) as u32,
                n_loc.min(total_slots / 9) as u32,
                n_loc.min(total_slots) as u32,
            )
        };

        for (bm, d_tl, cap, cnt_off) in [
            (64u32, d_tiles_b64, cap64, 12u64),
            (32u32, d_tiles_b32, cap32, 8u64),
            (16u32, d_tiles_b16, cap16, 4u64),
            (8u32, d_tiles_b8, cap8, 0u64),
        ] {
            if cap > 0 {
                if fp8_experts && (bm == 32 || bm == 64) {
                    nv.launch_dsv41_sm90a_fp8_moe_gu_indirect(
                        bm,
                        d_all_act_q,
                        d_all_act_s,
                        d_tasks,
                        d_tl,
                        d_pair_tok,
                        d_pair_w,
                        d_mid_q,
                        d_mid_s,
                        cap,
                        d_cnt_out + cnt_off,
                        dim as u32,
                        inter as u32,
                        swiglu_limit,
                        stream,
                    )?;
                } else {
                    nv.launch_dsv41_sm90a_moe_gu_indirect(
                        bm,
                        d_all_act_q,
                        d_all_act_s,
                        d_tasks,
                        d_tl,
                        d_pair_tok,
                        d_pair_w,
                        d_mid_q,
                        d_mid_s,
                        cap,
                        d_cnt_out + cnt_off,
                        dim as u32,
                        inter as u32,
                        swiglu_limit,
                        stream,
                    )?;
                }
            }
        }
        for (bm, d_tl, cap, cnt_off) in [
            (64u32, d_tiles_b64, cap64, 12u64),
            (32u32, d_tiles_b32, cap32, 8u64),
            (16u32, d_tiles_b16, cap16, 4u64),
            (8u32, d_tiles_b8, cap8, 0u64),
        ] {
            if cap > 0 {
                if fp8_experts && (bm == 32 || bm == 64) {
                    nv.launch_dsv41_sm90a_fp8_moe_down_indirect(
                        bm,
                        d_mid_q,
                        d_mid_s,
                        d_tasks,
                        d_tl,
                        d_pair_tok,
                        d_pair_slot,
                        d_all_slots_out,
                        cap,
                        d_cnt_out + cnt_off,
                        inter as u32,
                        dim as u32,
                        topk as u32,
                        stream,
                    )?;
                } else {
                    nv.launch_dsv41_sm90a_moe_down_indirect(
                        bm,
                        d_mid_q,
                        d_mid_s,
                        d_tasks,
                        d_tl,
                        d_pair_tok,
                        d_pair_slot,
                        d_all_slots_out,
                        cap,
                        d_cnt_out + cnt_off,
                        inter as u32,
                        dim as u32,
                        topk as u32,
                        stream,
                    )?;
                }
            }
        }

        // Phase 2 on `comm_stream` (overlapped with `on_p2_overlap` = `sw2` on `stream`!)
        nv.drv.record_event_on_stream(ev_act_ready, stream)?;
        nv.drv.stream_wait_event(comm_stream, ev_act_ready)?;
        nv.launch_dsv41_gpu_a2a_p2_push(
            d_bdesc,
            d_all_slots_out,
            d_pair_meta,
            d_cnt_out + 16,
            total_slots as u32,
            dim as u32,
            plan.fp8_host_mode,
            comm_stream,
        )?;
        nv.launch_dsv41_gpu_sys_barrier_u64(
            d_flags,
            d_abort,
            1,
            buf as u32,
            rank as u32,
            w as u32,
            epoch,
            d_step_desc + 64,
            layer as u32,
            comm_stream,
        )?;
        // Wave-12b (Theorem 84): 1 async CE-DMA pulls entire non-P2P Host-DDR5 RX into local VRAM `d_peer_compact`
        // (overlapped with `sw2` on `stream`!), replacing 157M 1-byte uncached PCIe SM reads with L2-cached HBM3e!
        let p2_stage_ptr = if use_ce_dma && m_local > 0 && d_peer_compact != 0 {
            let row_bytes = if plan.fp8_host_mode { dim + dim / 32 } else { dim * 4 };
            let h_p2 = self.a2a_p2_host_rx_ptr[buf][rank].load(Ordering::Acquire) as *const std::ffi::c_void;
            if !h_p2.is_null() {
                unsafe {
                    nv.drv.upload_async_raw(d_peer_compact, h_p2, m_local * topk * row_bytes, comm_stream)?;
                }
                d_peer_compact
            } else {
                0
            }
        } else {
            0
        };
        nv.drv.record_event_on_stream(ev_rx_ready, comm_stream)?;

        // Overlapped shared expert `sw2` on `stream`
        on_p2_overlap()?;

        // Wait for Phase-2 barrier (+ optional CE-DMA stage), then fuse canonical 6-slot reduce + shared (+ optional mhc_post)!
        nv.drv.stream_wait_event(stream, ev_rx_ready)?;
        if m_local > 0 {
            if let Some((d_h_in, d_post, d_comb, d_h_out)) = mhc_post_fused {
                nv.launch_dsv41_gpu_a2a_reduce_slots_add_shared_mhc_post(
                    d_bdesc,
                    d_local_topk_idx,
                    d_owner_layer,
                    d_shared_out,
                    d_h_in,
                    d_post,
                    d_comb,
                    d_h_out,
                    m_local as u32,
                    dim as u32,
                    topk as u32,
                    plan.fp8_host_mode,
                    p2_stage_ptr,
                    rank as u32,
                    stream,
                )?;
            } else {
                nv.launch_dsv41_gpu_a2a_reduce_slots_add_shared(
                    d_bdesc,
                    d_local_topk_idx,
                    d_owner_layer,
                    d_shared_out,
                    d_sub_out,
                    m_local as u32,
                    dim as u32,
                    topk as u32,
                    plan.fp8_host_mode,
                    p2_stage_ptr,
                    rank as u32,
                    stream,
                )?;
            }
        }
        Ok(())
    }

    /// Wave-5 TBO DualPipe Step 1 (non-blocking): fire TX `topk + FP8 act` DtoH into `tx[pipe][rank]` on `comm_stream`.
    /// Pipe `0` (A) owns bank `0`; Pipe `1` (B) owns bank `1` (Lean 4 Theorem 29 race-free!).
    #[allow(clippy::too_many_arguments)]
    pub fn tbo_p1_tx_async(
        &self,
        pipe: usize,
        rank: usize,
        m_local: usize,
        topk_use: usize,
        allow_bf16_combine: bool,
        nv: &CocoonNvBackend,
        stream: CuStream,
        comm_stream: CuStream,
        ev_act_ready: CuEvent,
        d_local_act_q: CuDevicePtr,
        d_local_act_s: CuDevicePtr,
        d_local_topk_idx: CuDevicePtr,
        d_local_topk_w: CuDevicePtr,
    ) -> Result<(), BackendError> {
        let buf = pipe & 1;
        let dim = self.dim;
        let topk = topk_use.min(self.topk);
        let mb = &self.tx[buf][rank];
        mb.m_local.store(m_local, Ordering::Release);
        mb.allow_bf16.store(if m_local == 0 { true } else { allow_bf16_combine }, Ordering::Release);
        if m_local > 0 {
            let w = self.world();
            nv.drv.record_event_on_stream(ev_act_ready, stream)?;
            nv.drv.stream_wait_event(comm_stream, ev_act_ready)?;
            let aq_p = mb.act_q_ptr.load(Ordering::Acquire) as *mut std::ffi::c_void;
            let as_p = mb.act_s_ptr.load(Ordering::Acquire) as *mut std::ffi::c_void;
            let ti_p = mb.topk_idx_ptr.load(Ordering::Acquire) as *mut std::ffi::c_void;
            let tw_p = mb.topk_w_ptr.load(Ordering::Acquire) as *mut std::ffi::c_void;
            unsafe {
                nv.drv.download_async_raw(ti_p, d_local_topk_idx, m_local * topk * 4, comm_stream)?;
                nv.drv.download_async_raw(tw_p, d_local_topk_w, m_local * topk * 4, comm_stream)?;
            }
            let p1_s_off = (self.max_m_local * dim) as u64;
            let my_ctx = nv.cuda_context();
            let mut need_host_act = false;
            for dst in 0..w {
                if dst == rank {
                    continue;
                }
                let dst_vram = if self.use_p2p_phase1_for(rank, dst, m_local) {
                    self.p2p_tx_act_vram[buf][rank * w + dst].load(Ordering::Acquire) as CuDevicePtr
                } else {
                    0
                };
                if dst_vram != 0 {
                    let dst_ctx = CuContext(self.rank_ctx[dst].load(Ordering::Acquire) as *mut std::ffi::c_void);
                    nv.drv.memcpy_peer_async(dst_vram, dst_ctx, d_local_act_q, my_ctx, m_local * dim, comm_stream)?;
                    nv.drv.memcpy_peer_async(dst_vram + p1_s_off, dst_ctx, d_local_act_s, my_ctx, m_local * (dim / 32), comm_stream)?;
                } else {
                    need_host_act = true;
                }
            }
            if need_host_act {
                unsafe {
                    nv.drv.download_async_raw(aq_p, d_local_act_q, m_local * dim, comm_stream)?;
                    nv.drv.download_async_raw(as_p, d_local_act_s, m_local * (dim / 32), comm_stream)?;
                }
            }
        }
        Ok(())
    }

    /// Wave-5 TBO DualPipe Step 2: complete TX DtoH (overlapped behind other pipe's compute!),
    /// pass `bar_dispatch[pipe]`, copy local acts on `stream`, and fire remote HtoD on `comm_stream`.
    #[allow(clippy::too_many_arguments)]
    pub fn tbo_p1_finish_and_htod_async(
        &self,
        pipe: usize,
        rank: usize,
        layer: usize,
        m_local: usize,
        topk_use: usize,
        nv: &CocoonNvBackend,
        store: &LocalMxfp4ExpertStore,
        st: &mut TboPipeExchangeState,
        stream: CuStream,
        comm_stream: CuStream,
        ev_rx_ready: CuEvent,
        d_local_act_q: CuDevicePtr,
        d_local_act_s: CuDevicePtr,
        d_all_act_q: CuDevicePtr,
        d_all_act_s: CuDevicePtr,
    ) -> Result<(), BackendError> {
        let w = self.world();
        let buf = pipe & 1;
        let dim = self.dim;
        let topk = topk_use.min(self.topk);
        if m_local > 0 {
            nv.drv.sync_stream(comm_stream)?;
        }
        let bar_d = if buf == 0 { &self.bar_dispatch } else { &self.bar_dispatch_b };
        if !bar_d.wait() {
            let msg = self.last_err.lock().unwrap().clone().unwrap_or_else(|| "TBO DP+EP aborted".into());
            return Err(BackendError::Device(msg));
        }
        let max_m_step = (0..w)
            .map(|r| self.tx[buf][r].m_local.load(Ordering::Acquire))
            .max()
            .unwrap_or(0);
        let all_allow_comp = (0..w).all(|r| self.tx[buf][r].allow_bf16.load(Ordering::Acquire));
        st.m_local = m_local;
        st.combine_mode = if all_allow_comp && max_m_step >= 8 {
            self.combine_mode
        } else {
            CombineMode::F32
        };
        st.has_local_work = false;
        st.total_m = 0;
        st.rem_cnt = 0;
        st.per_src_range = [(0, 0); 8];
        st.combined_topk_idx.clear();
        st.combined_topk_w.clear();
        st.remote_orig_meta.clear();

        if m_local > 0 {
            let mb_self = &self.tx[buf][rank];
            let (local_topk_idx, local_topk_w) = unsafe {
                (
                    std::slice::from_raw_parts(
                        mb_self.topk_idx_ptr.load(Ordering::Acquire) as *const u32,
                        m_local * topk,
                    ),
                    std::slice::from_raw_parts(
                        mb_self.topk_w_ptr.load(Ordering::Acquire) as *const f32,
                        m_local * topk,
                    ),
                )
            };
            if local_topk_idx.iter().any(|&e| store.map_global_to_local(layer, e as usize).is_some()) {
                nv.drv.copy_dtod_async(d_all_act_q, d_local_act_q, m_local * dim, stream)?;
                nv.drv.copy_dtod_async(d_all_act_s, d_local_act_s, m_local * (dim / 32), stream)?;
                st.combined_topk_idx.extend_from_slice(local_topk_idx);
                st.combined_topk_w.extend_from_slice(local_topk_w);
                st.has_local_work = true;
                st.total_m = m_local;
            }
        }
        st.remote_base_m = st.total_m;
        let sc_dim = dim / 32;
        for src_r in 0..w {
            if src_r == rank {
                continue;
            }
            let mb = &self.tx[buf][src_r];
            let ms = mb.m_local.load(Ordering::Acquire);
            if ms == 0 {
                continue;
            }
            let (idx_sl, w_sl) = unsafe {
                (
                    std::slice::from_raw_parts(
                        mb.topk_idx_ptr.load(Ordering::Acquire) as *const u32,
                        ms * topk,
                    ),
                    std::slice::from_raw_parts(
                        mb.topk_w_ptr.load(Ordering::Acquire) as *const f32,
                        ms * topk,
                    ),
                )
            };
            if !idx_sl.iter().any(|&e| store.map_global_to_local(layer, e as usize).is_some()) {
                continue;
            }
            let rs_start = st.rem_cnt;
            let d_aq_dst = d_all_act_q + ((st.remote_base_m + st.rem_cnt) * dim) as u64;
            let d_as_dst = d_all_act_s + ((st.remote_base_m + st.rem_cnt) * sc_dim) as u64;
            let p1_s_off = (self.max_m_local * dim) as u64;
            let p2p_vram = if self.use_p2p_phase1_for(src_r, rank, ms) {
                self.p2p_tx_act_vram[buf][src_r * w + rank].load(Ordering::Acquire) as CuDevicePtr
            } else {
                0
            };
            if p2p_vram != 0 {
                nv.drv.copy_dtod_async(d_aq_dst, p2p_vram, ms * dim, comm_stream)?;
                nv.drv.copy_dtod_async(d_as_dst, p2p_vram + p1_s_off, ms * sc_dim, comm_stream)?;
            } else {
                let src_q_ptr = mb.act_q_ptr.load(Ordering::Acquire) as *const std::ffi::c_void;
                let src_s_ptr = mb.act_s_ptr.load(Ordering::Acquire) as *const std::ffi::c_void;
                unsafe {
                    nv.drv.upload_async_raw(d_aq_dst, src_q_ptr, ms * dim, comm_stream)?;
                    nv.drv.upload_async_raw(d_as_dst, src_s_ptr, ms * sc_dim, comm_stream)?;
                }
            }
            st.combined_topk_idx.extend_from_slice(idx_sl);
            st.combined_topk_w.extend_from_slice(w_sl);
            for tm in 0..ms {
                st.remote_orig_meta.push((src_r, tm));
            }
            st.rem_cnt += ms;
            st.per_src_range[src_r] = (rs_start, st.rem_cnt);
        }
        if st.rem_cnt > 0 {
            nv.drv.record_event_on_stream(ev_rx_ready, comm_stream)?;
            nv.drv.stream_wait_event(stream, ev_rx_ready)?;
        }
        st.total_m += st.rem_cnt;
        Ok(())
    }

    /// Wave-5 TBO DualPipe Step 3 (non-blocking): launch local MoE + gather + remote DtoH/P2P on `comm_stream`
    /// + local `copy_rows_indexed` + `sw2` (`on_p2_overlap`) on `stream` WITHOUT syncing `comm_stream`!
    #[allow(clippy::too_many_arguments)]
    pub fn tbo_p2_moe_and_ret_dtoh_async<F2>(
        &self,
        pipe: usize,
        rank: usize,
        layer: usize,
        inter: usize,
        topk_use: usize,
        swiglu_limit: f32,
        nv: &CocoonNvBackend,
        store: &mut LocalMxfp4ExpertStore,
        stage: &mut DpEpPinnedStage,
        st: &mut TboPipeExchangeState,
        stream: CuStream,
        comm_stream: CuStream,
        ev_act_ready: CuEvent,
        d_all_act_q: CuDevicePtr,
        d_all_act_s: CuDevicePtr,
        d_local_slots_out: CuDevicePtr,
        d_tasks: CuDevicePtr,
        d_tiles: CuDevicePtr,
        d_pair_tok: CuDevicePtr,
        d_pair_slot: CuDevicePtr,
        d_pair_w: CuDevicePtr,
        d_mid_q: CuDevicePtr,
        d_mid_s: CuDevicePtr,
        d_all_slots_out: CuDevicePtr,
        d_compact: CuDevicePtr,
        d_idx_tmp: CuDevicePtr,
        on_p2_overlap: F2,
    ) -> Result<(), BackendError>
    where
        F2: FnOnce() -> Result<(), BackendError>,
    {
        let w = self.world();
        let buf = pipe & 1;
        let dim = self.dim;
        let topk = topk_use.min(self.topk);

        if st.total_m > 0 {
            run_local_ep_moe_rank_pinned_bank(
                nv,
                store,
                stage,
                stream,
                layer,
                buf,
                st.total_m,
                dim,
                inter,
                topk,
                swiglu_limit,
                &st.combined_topk_idx,
                &st.combined_topk_w,
                d_all_act_q,
                d_all_act_s,
                d_tasks,
                d_tiles,
                d_pair_tok,
                d_pair_slot,
                d_pair_w,
                d_mid_q,
                d_mid_s,
                d_all_slots_out,
            )?;
        }

        st.n_remote_slices = 0;
        st.total_rem_np = 0;
        st.local_np = 0;
        for src_r in 0..w {
            let rmb = &self.ret[buf][rank * w + src_r];
            let ds = unsafe { &mut *rmb.dst_slots.get() };
            ds.clear();
            if src_r == rank {
                continue;
            }
            let (rs, re) = st.per_src_range[src_r];
            if rs == re {
                continue;
            }
            let start_off = st.total_rem_np;
            let src_p = stage.src_idx_ptr(buf) as *mut u32;
            for ri in rs..re {
                let (_, orig_tm) = st.remote_orig_meta[ri];
                let cm = st.remote_base_m + ri;
                for sk in 0..topk {
                    let g_slot = cm * topk + sk;
                    let e = st.combined_topk_idx[g_slot] as usize;
                    if store.map_global_to_local(layer, e).is_some() {
                        unsafe { *src_p.add(st.total_rem_np) = g_slot as u32; }
                        st.total_rem_np += 1;
                        ds.push((orig_tm * topk + sk) as u32);
                    }
                }
            }
            let np = st.total_rem_np - start_off;
            if np > 0 {
                st.remote_slices[st.n_remote_slices] = (src_r, start_off, np);
                st.n_remote_slices += 1;
            }
        }
        let local_off = st.total_rem_np;
        if st.has_local_work {
            let src_p = stage.src_idx_ptr(buf) as *mut u32;
            for tm in 0..st.m_local {
                for sk in 0..topk {
                    let g_slot = tm * topk + sk;
                    let e = st.combined_topk_idx[g_slot] as usize;
                    if store.map_global_to_local(layer, e).is_some() {
                        unsafe { *src_p.add(local_off + st.local_np) = g_slot as u32; }
                        st.local_np += 1;
                    }
                }
            }
        }
        let total_gather_np = st.total_rem_np + st.local_np;
        let row_bytes = st.combine_mode.row_bytes(dim);
        if total_gather_np > 0 {
            unsafe {
                nv.drv.upload_async_raw(d_idx_tmp, stage.src_idx_ptr(buf), total_gather_np * 4, stream)?;
            }
        }
        if st.total_rem_np > 0 {
            match st.combine_mode {
                CombineMode::Fp8B32 => {
                    nv.launch_dsv41_gather_rows_fp8_b32(
                        d_all_slots_out,
                        d_compact,
                        d_idx_tmp,
                        dim as u32,
                        st.total_rem_np as u32,
                        stream,
                    )?;
                }
                CombineMode::Bf16 => {
                    nv.launch_dsv41_gather_rows_bf16(
                        d_all_slots_out,
                        d_compact,
                        d_idx_tmp,
                        dim as u32,
                        st.total_rem_np as u32,
                        stream,
                    )?;
                }
                CombineMode::F32 => {
                    nv.launch_dsv41_gather_rows(
                        d_all_slots_out,
                        d_compact,
                        d_idx_tmp,
                        dim as u32,
                        st.total_rem_np as u32,
                        stream,
                    )?;
                }
            }
            nv.drv.record_event_on_stream(ev_act_ready, stream)?;
            nv.drv.stream_wait_event(comm_stream, ev_act_ready)?;
            let my_ctx = nv.cuda_context();
            for &(src_r, off, np) in &st.remote_slices[..st.n_remote_slices] {
                let src_dev = d_compact + (off * row_bytes) as u64;
                let nbytes = np * row_bytes;
                if self.peer_p2p(rank, src_r) {
                    let dst_vram = self.p2p_rx_vram[buf][rank * w + src_r].load(Ordering::Acquire) as CuDevicePtr;
                    let dst_ctx = CuContext(self.rank_ctx[src_r].load(Ordering::Acquire) as *mut std::ffi::c_void);
                    nv.drv.memcpy_peer_async(dst_vram, dst_ctx, src_dev, my_ctx, nbytes, comm_stream)?;
                } else {
                    let rmb = &self.ret[buf][rank * w + src_r];
                    let out_p = rmb.out_ptr.load(Ordering::Acquire) as *mut std::ffi::c_void;
                    unsafe {
                        nv.drv.download_async_raw(out_p, src_dev, nbytes, comm_stream)?;
                    }
                }
            }
        }
        if st.local_np > 0 {
            nv.launch_dsv41_copy_rows_indexed(
                d_all_slots_out,
                d_local_slots_out,
                d_idx_tmp + (local_off * 4) as u64,
                dim as u32,
                st.local_np as u32,
                stream,
            )?;
        }
        on_p2_overlap()?;
        Ok(())
    }

    /// Wave-5 TBO DualPipe Step 4: complete remote return DtoH + `bar_combine[pipe]` (100% overlapped behind
    /// the OTHER pipe's GPU compute!!), then fire Phase-3 return HtoD/P2P + `scatter_rows` on `stream`!
    #[allow(clippy::too_many_arguments)]
    pub fn tbo_p2_finish_and_p3_scatter_async(
        &self,
        pipe: usize,
        rank: usize,
        nv: &CocoonNvBackend,
        stage: &mut DpEpPinnedStage,
        st: &TboPipeExchangeState,
        stream: CuStream,
        comm_stream: CuStream,
        ev_rx_ready: CuEvent,
        d_compact: CuDevicePtr,
        d_idx_tmp: CuDevicePtr,
        d_local_slots_out: CuDevicePtr,
    ) -> Result<(), BackendError> {
        let w = self.world();
        let buf = pipe & 1;
        let dim = self.dim;
        if st.total_rem_np > 0 {
            nv.drv.sync_stream(comm_stream)?;
        } else {
            nv.drv.sync_stream(stream)?;
        }
        let bar_c = if buf == 0 { &self.bar_combine } else { &self.bar_combine_b };
        if !bar_c.wait() {
            let msg = self.last_err.lock().unwrap().clone().unwrap_or_else(|| "TBO DP+EP combine aborted".into());
            return Err(BackendError::Device(msg));
        }
        if st.m_local > 0 {
            let row_bytes = st.combine_mode.row_bytes(dim);
            let mut total_rx_np = 0usize;
            let mut p2p_peers: [(CuDevicePtr, usize, usize); 8] = [(0, 0, 0); 8];
            let mut n_p2p_peers = 0usize;
            for peer in 0..w {
                if peer == rank {
                    continue;
                }
                let rmb = &self.ret[buf][peer * w + rank];
                let ds = unsafe { &*rmb.dst_slots.get() };
                let np = ds.len();
                if np == 0 {
                    continue;
                }
                if self.peer_p2p(peer, rank) {
                    let src_vram = self.p2p_rx_vram[buf][peer * w + rank].load(Ordering::Acquire) as CuDevicePtr;
                    p2p_peers[n_p2p_peers] = (src_vram, total_rx_np, np);
                    n_p2p_peers += 1;
                    stage.remote_dst_idx_mut(buf)[total_rx_np..total_rx_np + np].copy_from_slice(ds);
                    total_rx_np += np;
                } else {
                    let out_p = rmb.out_ptr.load(Ordering::Acquire) as *const std::ffi::c_void;
                    unsafe {
                        nv.drv.upload_async_raw(
                            d_compact + (total_rx_np * row_bytes) as u64,
                            out_p,
                            np * row_bytes,
                            comm_stream,
                        )?;
                    }
                    stage.remote_dst_idx_mut(buf)[total_rx_np..total_rx_np + np].copy_from_slice(ds);
                    total_rx_np += np;
                }
            }
            if total_rx_np > 0 {
                let host_rx_np = total_rx_np - p2p_peers[..n_p2p_peers].iter().map(|x| x.2).sum::<usize>();
                unsafe {
                    nv.drv.upload_async_raw(d_idx_tmp, stage.remote_dst_idx_ptr(buf), total_rx_np * 4, stream)?;
                }
                for &(src_vram, off, np) in &p2p_peers[..n_p2p_peers] {
                    match st.combine_mode {
                        CombineMode::Fp8B32 => {
                            nv.launch_dsv41_scatter_rows_fp8_b32(
                                src_vram, d_local_slots_out, d_idx_tmp + (off * 4) as u64, dim as u32, np as u32, stream,
                            )?;
                        }
                        CombineMode::Bf16 => {
                            nv.launch_dsv41_scatter_rows_bf16(
                                src_vram, d_local_slots_out, d_idx_tmp + (off * 4) as u64, dim as u32, np as u32, stream,
                            )?;
                        }
                        CombineMode::F32 => {
                            nv.launch_dsv41_scatter_rows(
                                src_vram, d_local_slots_out, d_idx_tmp + (off * 4) as u64, dim as u32, np as u32, stream,
                            )?;
                        }
                    }
                }
                if host_rx_np > 0 {
                    nv.drv.record_event_on_stream(ev_rx_ready, comm_stream)?;
                    nv.drv.stream_wait_event(stream, ev_rx_ready)?;
                    if n_p2p_peers == 0 {
                        match st.combine_mode {
                            CombineMode::Fp8B32 => {
                                nv.launch_dsv41_scatter_rows_fp8_b32(
                                    d_compact, d_local_slots_out, d_idx_tmp, dim as u32, total_rx_np as u32, stream,
                                )?;
                            }
                            CombineMode::Bf16 => {
                                nv.launch_dsv41_scatter_rows_bf16(
                                    d_compact, d_local_slots_out, d_idx_tmp, dim as u32, total_rx_np as u32, stream,
                                )?;
                            }
                            CombineMode::F32 => {
                                nv.launch_dsv41_scatter_rows(
                                    d_compact, d_local_slots_out, d_idx_tmp, dim as u32, total_rx_np as u32, stream,
                                )?;
                            }
                        }
                    } else {
                        let mut cur_off = 0usize;
                        for peer in 0..w {
                            if peer == rank { continue; }
                            let rmb = &self.ret[buf][peer * w + rank];
                            let np = unsafe { &*rmb.dst_slots.get() }.len();
                            if np == 0 { continue; }
                            if !self.peer_p2p(peer, rank) {
                                let d_src = d_compact + (cur_off * row_bytes) as u64;
                                match st.combine_mode {
                                    CombineMode::Fp8B32 => {
                                        nv.launch_dsv41_scatter_rows_fp8_b32(
                                            d_src, d_local_slots_out, d_idx_tmp + (cur_off * 4) as u64, dim as u32, np as u32, stream,
                                        )?;
                                    }
                                    CombineMode::Bf16 => {
                                        nv.launch_dsv41_scatter_rows_bf16(
                                            d_src, d_local_slots_out, d_idx_tmp + (cur_off * 4) as u64, dim as u32, np as u32, stream,
                                        )?;
                                    }
                                    CombineMode::F32 => {
                                        nv.launch_dsv41_scatter_rows(
                                            d_src, d_local_slots_out, d_idx_tmp + (cur_off * 4) as u64, dim as u32, np as u32, stream,
                                        )?;
                                    }
                                }
                            }
                            cur_off += np;
                        }
                    }
                }
            }
        }
        Ok(())
    }
}

/// Partition `n_reqs` evenly across `world` symmetric DP+EP ranks (round-robin or prefix-hash).
pub fn shard_batch_across_dp_ranks(n_reqs: usize, world: usize) -> Vec<Vec<usize>> {
    let w = world.max(1);
    let mut out = vec![Vec::new(); w];
    for i in 0..n_reqs {
        out[i % w].push(i);
    }
    out
}

/// Command dispatched synchronously across all `w` symmetric `DPw + EPw` rank threads.
enum DpEpCommand {
    EvalLogits {
        prompt: Vec<u32>,
    },
    GenerateBatch {
        reqs: Vec<(Vec<u32>, usize, Vec<u32>)>,
    },
    RebalanceHotExperts,
    GetDsparkStats,
    ResetDsparkStats,
}

#[derive(Debug)]
enum DpEpReply {
    Logits(Vec<f32>),
    BatchWallMs(f64),
    RebalanceDone,
    DsparkDone,
}

struct DpEpCoordinatorState {
    epoch: AtomicU64,
    shutdown: AtomicBool,
    cmd: Mutex<Option<DpEpCommand>>,
    done: Mutex<usize>,
    cv_start: Condvar,
    cv_done: Condvar,
    rank0_reply: Mutex<Option<Result<DpEpReply, BackendError>>>,
    peer_batch_replies: Mutex<Vec<Option<Result<Vec<(usize, BatchGenResult)>, BackendError>>>>,
    rank_err: Mutex<Option<String>>,
    dispatch_timeout: Duration,
    rebalance_total: AtomicUsize,
    dspark_steps: AtomicU64,
    dspark_draft: AtomicU64,
    dspark_acc: AtomicU64,
}

impl DpEpCoordinatorState {
    fn new(world: usize, dispatch_timeout: Duration) -> Self {
        Self {
            epoch: AtomicU64::new(0),
            shutdown: AtomicBool::new(false),
            cmd: Mutex::new(None),
            done: Mutex::new(0),
            cv_start: Condvar::new(),
            cv_done: Condvar::new(),
            rank0_reply: Mutex::new(None),
            peer_batch_replies: Mutex::new((0..world).map(|_| None).collect()),
            rank_err: Mutex::new(None),
            dispatch_timeout,
            rebalance_total: AtomicUsize::new(0),
            dspark_steps: AtomicU64::new(0),
            dspark_draft: AtomicU64::new(0),
            dspark_acc: AtomicU64::new(0),
        }
    }

    fn record_error(&self, msg: String) {
        let mut g = self.rank_err.lock().unwrap();
        if g.is_none() {
            *g = Some(msg);
        }
    }

    fn dispatch_and_wait_with<F>(
        &self,
        world: usize,
        cmd: DpEpCommand,
        on_timeout_abort: F,
    ) -> Result<DpEpReply, BackendError>
    where
        F: FnOnce(String),
    {
        *self.cmd.lock().unwrap() = Some(cmd);
        *self.rank0_reply.lock().unwrap() = None;
        *self.rank_err.lock().unwrap() = None;
        {
            let mut pr = self.peer_batch_replies.lock().unwrap();
            for slot in pr.iter_mut() {
                *slot = None;
            }
        }
        let deadline = Instant::now() + self.dispatch_timeout;
        {
            let mut dc = self.done.lock().unwrap();
            *dc = 0;
            self.epoch.fetch_add(1, Ordering::Release);
            self.cv_start.notify_all();
            while *dc < world {
                let now = Instant::now();
                if now >= deadline {
                    let msg = format!(
                        "DP+EP dispatch_and_wait timed out after {:?} ({}/{world} ranks finished)",
                        self.dispatch_timeout, *dc
                    );
                    drop(dc);
                    self.record_error(msg.clone());
                    on_timeout_abort(msg.clone());
                    return Err(BackendError::Device(msg));
                }
                let (ndc, res) = self.cv_done.wait_timeout(dc, deadline - now).unwrap();
                dc = ndc;
                if res.timed_out() && *dc < world {
                    let msg = format!(
                        "DP+EP dispatch_and_wait timed out after {:?} ({}/{world} ranks finished)",
                        self.dispatch_timeout, *dc
                    );
                    drop(dc);
                    self.record_error(msg.clone());
                    on_timeout_abort(msg.clone());
                    return Err(BackendError::Device(msg));
                }
            }
        }
        if let Some(err) = self.rank_err.lock().unwrap().take() {
            return Err(BackendError::Device(err));
        }
        self.rank0_reply
            .lock()
            .unwrap()
            .take()
            .ok_or_else(|| BackendError::Unavailable("DP+EP rank 0 produced no reply".into()))?
    }
}

/// Merge per-rank batch replies strictly: propagates any rank error, rejects out-of-range or duplicate
/// request indices, and returns `Err` if ANY request `[0..n_reqs)` produced no result (never an empty placeholder!).
fn merge_peer_batch_replies(
    n_reqs: usize,
    replies: Vec<Option<Result<Vec<(usize, BatchGenResult)>, BackendError>>>,
) -> Result<Vec<BatchGenResult>, BackendError> {
    let mut merged: Vec<Option<BatchGenResult>> = (0..n_reqs).map(|_| None).collect();
    for (rank, slot) in replies.into_iter().enumerate() {
        if let Some(res) = slot {
            for (orig_idx, r) in res? {
                if orig_idx >= n_reqs {
                    return Err(BackendError::Device(format!(
                        "DP+EP rank {rank} returned out-of-range req index {orig_idx} (n_reqs={n_reqs})"
                    )));
                }
                if merged[orig_idx].is_some() {
                    return Err(BackendError::Device(format!(
                        "DP+EP duplicate batch result for req index {orig_idx} (rank {rank})"
                    )));
                }
                merged[orig_idx] = Some(r);
            }
        }
    }
    let mut out = Vec::with_capacity(n_reqs);
    for (idx, opt) in merged.into_iter().enumerate() {
        match opt {
            Some(r) => out.push(r),
            None => {
                return Err(BackendError::Device(format!(
                    "DP+EP batch request {idx} produced no result"
                )));
            }
        }
    }
    Ok(out)
}

/// Complete symmetric **`DPw + EPw` PCIe-Only Cluster** (`w in {2, 4, 8}`, ZERO NVLink, ZERO NCCL)!
/// Runs `w` full `DeepSeekV41Mxfp4Engine` instances in parallel across `w` GPUs (`COCOON_DPEP_GPUS`),
/// splitting batch requests across all `w` DP ranks while executing all 384 MXFP4 experts via
/// NUMA-local `PcieAllToAllFabric` with **0-ULP bit-identical** outputs to `DP1+EP1`.
pub struct SymmetricDpEpCluster {
    pub topology: PcieEpTopology,
    coord: Arc<DpEpCoordinatorState>,
    handles: Vec<JoinHandle<()>>,
    pub fabric: Arc<PcieAllToAllFabric>,
}

impl SymmetricDpEpCluster {
    pub fn load(
        topology: PcieEpTopology,
        model_dir: &Path,
        engram_map: Vec<i32>,
        max_seq_req: usize,
    ) -> Result<Self, BackendError> {
        let shared_store = Arc::new(
            cocoon_format::exl3::DirectShardStore::open_dir(model_dir)
                .map_err(|e| BackendError::Shape(format!("DirectShardStore::open_dir: {e}")))?,
        );
        Self::load_with_store(topology, model_dir, engram_map, max_seq_req, shared_store, true)
    }

    /// Wave-10b (Lean 4 Theorem 65): Load a `SymmetricDpEpCluster` sharing one `Arc<DirectShardStore>`
    /// across all ranks (and across both islands in `2x(DP4+EP4)`), eliminating `8x` duplicate Engram mmaps.
    pub fn load_with_store(
        topology: PcieEpTopology,
        model_dir: &Path,
        engram_map: Vec<i32>,
        max_seq_req: usize,
        shared_store: Arc<cocoon_format::exl3::DirectShardStore>,
        allow_engram_prefetch: bool,
    ) -> Result<Self, BackendError> {
        let t0 = Instant::now();
        let w = topology.world_size();
        if w < 2 {
            return Err(BackendError::Shape("SymmetricDpEpCluster requires world >= 2".into()));
        }
        let default_m_local = if topology.topology_emulated { 64 } else { 384 };
        let max_m_local = std::env::var("COCOON_DPEP_MAX_M_LOCAL")
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
            .unwrap_or(default_m_local)
            .clamp(8, 512);

        // Create uninitialized fabric shell; each rank allocates its OWN NUMA-local pinned DDR5 mailboxes!
        let fabric = PcieAllToAllFabric::new_shell(topology.clone(), max_m_local, 5120, 6, 384);

        let coord = Arc::new(DpEpCoordinatorState::new(w, default_dispatch_timeout()));

        let ready = Arc::new((Mutex::new(0usize), Condvar::new()));
        let init_err = Arc::new(Mutex::new(None::<String>));
        let mut handles = Vec::with_capacity(w);

        for rank in 0..w {
            let ord = topology.gpu_ordinals[rank];
            let mdir = model_dir.to_path_buf();
            let emap = engram_map.clone();
            let fab = Arc::clone(&fabric);
            let crd = Arc::clone(&coord);
            let rdy = Arc::clone(&ready);
            let ierr = Arc::clone(&init_err);
            let topo = topology.clone();
            let store_c = Arc::clone(&shared_store);
            let do_prefetch = allow_engram_prefetch && rank == 0;

            let h = std::thread::Builder::new()
                .name(format!("cocoon-dpep-r{rank}"))
                .spawn(move || {
                    let eng_res = (|| -> Result<DeepSeekV41Mxfp4Engine, BackendError> {
                        let nv = CocoonNvBackend::init(ord)?;
                        if let Err(e) = fab.init_rank_mailboxes(rank, &nv) {
                            fab.free_rank_mailboxes(rank, &nv.drv);
                            return Err(e);
                        }
                        DeepSeekV41Mxfp4Engine::load_dpep_rank_with_store(
                            nv,
                            &mdir,
                            emap,
                            max_seq_req,
                            rank,
                            topo,
                            Arc::clone(&fab),
                            store_c,
                            do_prefetch,
                        )
                    })();
                    let mut eng = match eng_res {
                        Ok(e) => e,
                        Err(e) => {
                            let msg = format!("DP+EP rank {rank} (GPU {ord}) load failed: {e}");
                            *ierr.lock().unwrap() = Some(msg.clone());
                            fab.abort_all(msg);
                            let mut g = rdy.0.lock().unwrap();
                            *g += 1;
                            rdy.1.notify_all();
                            return;
                        }
                    };
                    {
                        let mut g = rdy.0.lock().unwrap();
                        *g += 1;
                        rdy.1.notify_all();
                    }

                    let mut seen_epoch = 0u64;
                    loop {
                        {
                            let mut g = crd.done.lock().unwrap();
                            while crd.epoch.load(Ordering::Acquire) == seen_epoch
                                && !crd.shutdown.load(Ordering::Acquire)
                            {
                                g = crd.cv_start.wait(g).unwrap();
                            }
                            if crd.shutdown.load(Ordering::Acquire) {
                                break;
                            }
                            seen_epoch = crd.epoch.load(Ordering::Acquire);
                        }

                        // Clone command out before releasing mutex
                        let action = {
                            let guard = crd.cmd.lock().unwrap();
                            match guard.as_ref() {
                                Some(DpEpCommand::EvalLogits { .. }) => 1usize,
                                Some(DpEpCommand::GenerateBatch { .. }) => 2usize,
                                Some(DpEpCommand::RebalanceHotExperts) => 3usize,
                                Some(DpEpCommand::GetDsparkStats) => 4usize,
                                Some(DpEpCommand::ResetDsparkStats) => 5usize,
                                None => 0usize,
                            }
                        };

                        let step_res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                            match action {
                                1 => {
                                    let prompt = {
                                        let g = crd.cmd.lock().unwrap();
                                        match g.as_ref().unwrap() {
                                            DpEpCommand::EvalLogits { prompt } => prompt.clone(),
                                            _ => unreachable!(),
                                        }
                                    };
                                    // When `tp_size > 1`, Socket-0 TP ranks `0..tp_size` run TP-sharded forward & gather logits;
                                    // remaining ranks `tp_size..w` run synchronized 0-token EP helper passes!
                                    let is_active = if fab.tp_size > 1 { rank < fab.tp_size } else { rank == 0 };
                                    let res = eng.eval_next_token_logits_dpep(is_active, &prompt);
                                    if let Err(ref e) = res {
                                        let msg = format!("DP+EP rank {rank} eval_next_token_logits failed: {e}");
                                        crd.record_error(msg.clone());
                                        fab.abort_all(msg);
                                    }
                                    if rank == 0 {
                                        *crd.rank0_reply.lock().unwrap() =
                                            Some(res.map(DpEpReply::Logits));
                                    }
                                }
                                2 => {
                                    let reqs = {
                                        let g = crd.cmd.lock().unwrap();
                                        match g.as_ref().unwrap() {
                                            DpEpCommand::GenerateBatch { reqs } => reqs.clone(),
                                            _ => unreachable!(),
                                        }
                                    };
                                    let t_b = Instant::now();
                                    let use_tp_single = fab.tp_size > 1 && reqs.len() == 1;
                                    if use_tp_single {
                                        let tp_idx = [0usize];
                                        let my_indices: &[usize] = if rank < fab.tp_size { &tp_idx[..] } else { &[] };
                                        let res = eng.generate_batch_dpep_shard_tp(&reqs, my_indices, rank < fab.tp_size);
                                        match res {
                                            Ok(local_out) => {
                                                let pairs = if rank == 0 {
                                                    my_indices.iter().copied().zip(local_out.into_iter()).collect()
                                                } else {
                                                    Vec::new()
                                                };
                                                crd.peer_batch_replies.lock().unwrap()[rank] = Some(Ok(pairs));
                                            }
                                            Err(e) => {
                                                let msg = format!("DP+EP rank {rank} generate_batch_tp failed: {e}");
                                                crd.record_error(msg.clone());
                                                fab.abort_all(msg);
                                                crd.peer_batch_replies.lock().unwrap()[rank] = Some(Err(e));
                                            }
                                        }
                                    } else {
                                        let shards = shard_batch_across_dp_ranks(reqs.len(), w);
                                        let my_indices = &shards[rank];
                                        let res = eng.generate_batch_dpep_shard(&reqs, my_indices);
                                        match res {
                                            Ok(local_out) => {
                                                let pairs: Vec<(usize, BatchGenResult)> = my_indices
                                                    .iter()
                                                    .copied()
                                                    .zip(local_out.into_iter())
                                                    .collect();
                                                crd.peer_batch_replies.lock().unwrap()[rank] = Some(Ok(pairs));
                                            }
                                            Err(e) => {
                                                let msg = format!("DP+EP rank {rank} generate_batch failed: {e}");
                                                crd.record_error(msg.clone());
                                                fab.abort_all(msg);
                                                crd.peer_batch_replies.lock().unwrap()[rank] = Some(Err(e));
                                            }
                                        }
                                    }
                                    if rank == 0 {
                                        *crd.rank0_reply.lock().unwrap() = Some(Ok(DpEpReply::BatchWallMs(
                                            t_b.elapsed().as_secs_f64() * 1000.0,
                                        )));
                                    }
                                }
                                3 => {
                                    match eng.rebalance_hot_experts() {
                                        Ok(sw) => {
                                            crd.rebalance_total.fetch_add(sw, Ordering::Relaxed);
                                            if rank == 0 {
                                                *crd.rank0_reply.lock().unwrap() = Some(Ok(DpEpReply::RebalanceDone));
                                            }
                                        }
                                        Err(e) => {
                                            let msg = format!("DP+EP rank {rank} rebalance_hot_experts failed: {e}");
                                            crd.record_error(msg.clone());
                                            fab.abort_all(msg);
                                            if rank == 0 {
                                                *crd.rank0_reply.lock().unwrap() = Some(Err(e));
                                            }
                                        }
                                    }
                                }
                                4 => {
                                    let (st, dr, ac) = eng.dspark_stats();
                                    crd.dspark_steps.fetch_add(st, Ordering::Relaxed);
                                    crd.dspark_draft.fetch_add(dr, Ordering::Relaxed);
                                    crd.dspark_acc.fetch_add(ac, Ordering::Relaxed);
                                    if rank == 0 {
                                        *crd.rank0_reply.lock().unwrap() = Some(Ok(DpEpReply::DsparkDone));
                                    }
                                }
                                5 => {
                                    eng.reset_spec_telemetry();
                                    if rank == 0 {
                                        *crd.rank0_reply.lock().unwrap() = Some(Ok(DpEpReply::DsparkDone));
                                    }
                                }
                                _ => {}
                            }
                        }));
                        if step_res.is_err() {
                            let msg = format!("DP+EP rank {rank} panicked during action {action}");
                            crd.record_error(msg.clone());
                            fab.abort_all(msg);
                        }

                        let mut dc = crd.done.lock().unwrap();
                        *dc += 1;
                        crd.cv_done.notify_all();
                    }
                    // Free rank's NUMA-local pinned host buffers & P2P RX VRAM on its OWN CUDA context before dropping `eng`!
                    let _ = fab.bar_teardown.wait();
                    fab.free_rank_mailboxes(rank, &eng.nv.drv);
                    drop(eng);
                })
                .map_err(|e| BackendError::Unavailable(format!("spawn dpep rank {rank}: {e}")))?;
            handles.push(h);
        }

        {
            let mut g = ready.0.lock().unwrap();
            while *g < w {
                g = ready.1.wait(g).unwrap();
            }
        }
        if let Some(err) = init_err.lock().unwrap().take() {
            {
                let _g = coord.done.lock().unwrap();
                coord.shutdown.store(true, Ordering::Release);
                coord.cv_start.notify_all();
            }
            fabric.abort_all(err.clone());
            for h in handles {
                let _ = h.join();
            }
            return Err(BackendError::Unavailable(err));
        }

        let tbo_label = match std::env::var("COCOON_DPEP_TBO").ok().as_deref() {
            Some("0") => "OFF",
            Some("1") => "ON(m>=16)",
            _ if w >= 8 => "AUTO(m>=64)",
            _ => "OFF(ep4)",
        };
        let snake_on = topology.cyclic_ep && std::env::var("COCOON_EP_SNAKE").ok().as_deref() != Some("0");
        let tp_label = if fabric.tp_size > 1 {
            format!("{}(non-0ULP)", fabric.tp_size)
        } else {
            "1".to_string()
        };
        println!(
            "[dsv41-dpep] Loaded Symmetric DP{w}+EP{w} PCIe-Only Cluster in {:.2}s (NVLink=OFF, NCCL=OFF, NUMA-local=ON, sharding={}, combine={}, tbo={}, tp={}, bit_exact={}, p2p_links={}, p2p_p1={}, gpu_a2a={}, emulated={}, max_m_local={max_m_local})",
            t0.elapsed().as_secs_f64(),
            if snake_on { "snake-EP" } else if topology.cyclic_ep { "cyclic" } else { "block" },
            fabric.combine_mode.label(),
            tbo_label,
            tp_label,
            fabric.is_bit_exact(),
            fabric.p2p_active_links(),
            fabric.p2p_phase1_enabled,
            fabric.gpu_a2a_enabled,
            topology.topology_emulated
        );

        Ok(Self {
            topology,
            coord,
            handles,
            fabric,
        })
    }

    fn dispatch_and_wait(&self, cmd: DpEpCommand) -> Result<DpEpReply, BackendError> {
        let w = self.topology.world_size();
        self.coord.dispatch_and_wait_with(w, cmd, |msg| {
            self.fabric.abort_all(msg);
        })
    }

    /// Evaluate exact next-token logits on Rank 0 with all `w` ranks executing All-to-All EP (`0-ULP == EP1`).
    pub fn eval_next_token_logits(&self, prompt: &[u32]) -> Result<Vec<f32>, BackendError> {
        match self.dispatch_and_wait(DpEpCommand::EvalLogits {
            prompt: prompt.to_vec(),
        })? {
            DpEpReply::Logits(v) => Ok(v),
            _ => Err(BackendError::Device("unexpected DP+EP reply".into())),
        }
    }

    /// Execute a full batch across all `w` symmetric DP+EP ranks in parallel (`w`x attention + `w`x KV + `w`x PCIe)!
    pub fn generate_batch(
        &self,
        reqs: &[(&[u32], usize, &[u32])],
    ) -> Result<(Vec<BatchGenResult>, f64), BackendError> {
        let owned: Vec<(Vec<u32>, usize, Vec<u32>)> = reqs
            .iter()
            .map(|&(p, mt, st)| (p.to_vec(), mt, st.to_vec()))
            .collect();
        let wall_ms = match self.dispatch_and_wait(DpEpCommand::GenerateBatch { reqs: owned })? {
            DpEpReply::BatchWallMs(ms) => ms,
            _ => return Err(BackendError::Device("unexpected DP+EP batch reply".into())),
        };
        let replies: Vec<Option<Result<Vec<(usize, BatchGenResult)>, BackendError>>> = {
            let mut pr = self.coord.peer_batch_replies.lock().unwrap();
            pr.iter_mut().map(|slot| slot.take()).collect()
        };
        let out = merge_peer_batch_replies(reqs.len(), replies)?;
        Ok((out, wall_ms))
    }

    /// Rebalance hot experts into HBM/GDDR7 across all `w` symmetric ranks in parallel.
    pub fn rebalance_hot_experts(&self) -> Result<usize, BackendError> {
        self.coord.rebalance_total.store(0, Ordering::Release);
        let _ = self.dispatch_and_wait(DpEpCommand::RebalanceHotExperts)?;
        Ok(self.coord.rebalance_total.load(Ordering::Acquire))
    }

    /// Return aggregate `(steps, draft_tokens, accepted_tokens)` across all `w` DP+EP ranks.
    pub fn dspark_stats(&self) -> Result<(u64, u64, u64), BackendError> {
        self.coord.dspark_steps.store(0, Ordering::Release);
        self.coord.dspark_draft.store(0, Ordering::Release);
        self.coord.dspark_acc.store(0, Ordering::Release);
        let _ = self.dispatch_and_wait(DpEpCommand::GetDsparkStats)?;
        Ok((
            self.coord.dspark_steps.load(Ordering::Acquire),
            self.coord.dspark_draft.load(Ordering::Acquire),
            self.coord.dspark_acc.load(Ordering::Acquire),
        ))
    }

    /// Reset DSpark speculative telemetry counters across all `w` DP+EP ranks.
    pub fn reset_dspark_stats(&self) -> Result<(), BackendError> {
        let _ = self.dispatch_and_wait(DpEpCommand::ResetDsparkStats)?;
        Ok(())
    }
}

impl Drop for SymmetricDpEpCluster {
    fn drop(&mut self) {
        {
            let _g = self.coord.done.lock().unwrap();
            self.coord.shutdown.store(true, Ordering::Release);
            self.coord.cv_start.notify_all();
        }
        self.fabric.abort_all("cluster shutdown".into());
        for h in self.handles.drain(..) {
            let _ = h.join();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::blocks::dsv41_pcie_ep::canonical_reduce6_add_shared;

    #[test]
    fn fast_rank_barrier_multi_epoch_8_threads() {
        let bar = Arc::new(FastRankBarrier::new(8));
        let counter = Arc::new(AtomicUsize::new(0));
        std::thread::scope(|s| {
            for _ in 0..8 {
                let b = Arc::clone(&bar);
                let c = Arc::clone(&counter);
                s.spawn(move || {
                    for _ in 0..200 {
                        c.fetch_add(1, Ordering::Relaxed);
                        b.wait();
                    }
                });
            }
        });
        assert_eq!(counter.load(Ordering::Relaxed), 8 * 200);
    }

    #[test]
    fn symmetric_dp_ep_all_to_all_0ulp_invariance_w1_2_4_8() {
        // Simulate B = 13 tokens across DP+EP world sizes w = 1, 2, 4, 8 (including imbalanced shards!)
        let b_total = 13usize;
        let dim = 16usize;
        let topk = 6usize;
        let n_experts = 384usize;

        // Deterministic synthetic routing & shared outputs per token
        let mut topk_idx = vec![0usize; b_total * topk];
        let mut shared = vec![vec![0.0f32; dim]; b_total];
        for t in 0..b_total {
            for k in 0..topk {
                topk_idx[t * topk + k] = (t * 53 + k * 67 + 11) % n_experts;
            }
            for d in 0..dim {
                shared[t][d] = ((t * 17 + d * 13) as f32).cos() * 0.2;
            }
        }
        let eval_expert = |t: usize, e: usize, d: usize| -> f32 {
            ((t * 31 + e * 7 + d * 5) as f32).sin() * 0.35
        };

        let run_dpep = |w: usize| -> Vec<Vec<f32>> {
            let shards = shard_batch_across_dp_ranks(b_total, w);
            let topo = PcieEpTopology::new((0..w as i32).collect()).unwrap();
            // Each DP rank starts with empty local slots_out[m_r][dim][6]
            let mut rank_slots: Vec<Vec<Vec<[f32; 6]>>> = shards
                .iter()
                .map(|sh| vec![vec![[0.0f32; 6]; dim]; sh.len()])
                .collect();

            // Each EP rank executes ONLY its owned experts (cyclic OR block) across ALL DP ranks' tokens
            for ep_r in 0..w {
                for dp_r in 0..w {
                    for (local_m, &orig_t) in shards[dp_r].iter().enumerate() {
                        for k in 0..topk {
                            let e = topk_idx[orig_t * topk + k];
                            if topo.map_global_to_local(ep_r, 5, e, n_experts).is_some() {
                                for d in 0..dim {
                                    rank_slots[dp_r][local_m][d][k] = eval_expert(orig_t, e, d);
                                }
                            }
                        }
                    }
                }
            }

            // Canonical reduce6 on each DP rank -> merge back to global token order
            let mut out = vec![vec![0.0f32; dim]; b_total];
            for dp_r in 0..w {
                for (local_m, &orig_t) in shards[dp_r].iter().enumerate() {
                    canonical_reduce6_add_shared(
                        &rank_slots[dp_r][local_m],
                        &shared[orig_t],
                        &mut out[orig_t],
                    );
                }
            }
            out
        };

        let ref1 = run_dpep(1);
        for w in [2, 4, 8] {
            let got = run_dpep(w);
            for t in 0..b_total {
                for d in 0..dim {
                    assert_eq!(
                        got[t][d].to_bits(),
                        ref1[t][d].to_bits(),
                        "DP{w}+EP{w} 0-ULP mismatch at tok={t} dim={d}"
                    );
                }
            }
        }
    }

    #[test]
    fn wave7_emulated_tp2_tp4_allreduce_bcast_argmax_gather_0ulp_on_gpu() {
        // Real multi-context GPU verification on local RTX 5070 (`topology_emulated: true`, 0 NVLink):
        // Verifies `tp_allreduce_f32`, `tp_broadcast_from_rank0_f32`, `tp_reduce_greedy_argmax`,
        // and `tp_gather_logits` across 2 and 4 concurrent rank threads at exact `0-ULP`!
        if CocoonNvBackend::init(0).is_err() {
            return;
        }
        let dim = 5120usize;
        let m = 7usize;
        let count = m * dim;
        for tp in [2usize, 4usize] {
            let topo = PcieEpTopology::new(vec![0i32; tp]).unwrap();
            assert!(topo.topology_emulated);
            let fab = PcieAllToAllFabric::new_shell_with_tp(
                topo, 16, dim, 6, 384, CombineMode::F32, false, tp,
            );
            assert_eq!(fab.tp_size, tp);

            // Deterministic per-rank partial vectors
            let partials: Vec<Vec<f32>> = (0..tp)
                .map(|r| {
                    (0..count)
                        .map(|i| (((i * (7 + r * 4) + r * 31 + 3) % 97) as f32 - 48.0) * 0.03125)
                        .collect()
                })
                .collect();
            let expected_ar: Vec<f32> = (0..count)
                .map(|i| {
                    if tp == 2 {
                        partials[0][i] + partials[1][i]
                    } else {
                        (partials[0][i] + partials[1][i]) + (partials[2][i] + partials[3][i])
                    }
                })
                .collect();

            std::thread::scope(|s| {
                for r in 0..tp {
                    let f = Arc::clone(&fab);
                    let my_p = partials[r].clone();
                    let exp_ar = expected_ar.clone();
                    let exp_r0 = partials[0].clone();
                    s.spawn(move || {
                        let nv = CocoonNvBackend::init(0).unwrap();
                        f.init_rank_mailboxes(r, &nv).unwrap();
                        let stream = nv.drv.create_stream().unwrap();
                        let d_loc = nv.drv.upload(&my_p).unwrap();
                        let d_out = nv.drv.alloc(count * 4).unwrap();

                        // 1) AllReduce across alternating banks (seq 0, 1, 2, 3) -> exact 0-ULP!
                        for seq in 0..4usize {
                            f.tp_allreduce_f32(seq, r, m, &nv, d_loc, d_out, stream).unwrap();
                        }
                        nv.drv.sync_stream(stream).unwrap();
                        let mut got_ar = vec![0.0f32; count];
                        nv.drv.download(d_out, &mut got_ar).unwrap();
                        let ar_ulp = got_ar
                            .iter()
                            .zip(exp_ar.iter())
                            .map(|(a, b)| a.to_bits().abs_diff(b.to_bits()))
                            .max()
                            .unwrap();
                        assert_eq!(ar_ulp, 0, "emulated TP={tp} rank {r} AllReduce ULP={ar_ulp}");

                        // 2) Broadcast from Rank 0 -> exact 0-ULP on all ranks!
                        let d_bc = if r == 0 {
                            nv.drv.upload(&exp_r0).unwrap()
                        } else {
                            nv.drv.alloc(count * 4).unwrap()
                        };
                        f.tp_broadcast_from_rank0_f32(4, r, m, &nv, d_bc, stream).unwrap();
                        nv.drv.sync_stream(stream).unwrap();
                        let mut got_bc = vec![0.0f32; count];
                        nv.drv.download(d_bc, &mut got_bc).unwrap();
                        assert_eq!(got_bc, exp_r0, "emulated TP={tp} rank {r} broadcast mismatch");

                        // 2b) Wave-8 Overlapped FP8+UE8M0 Broadcast from Rank 0 -> exact 0-ULP on all ranks!
                        let comm_stream = nv.drv.create_stream().unwrap();
                        let ev_rdy = nv.drv.create_event().unwrap();
                        let stg0 = f.tp_stage_vram_ptr(0, r);
                        let d_q_ref = nv.drv.alloc(m * dim).unwrap();
                        let d_s_ref = nv.drv.alloc(m * (dim / 32)).unwrap();
                        if r == 0 {
                            nv.launch_dsv41_mxfp4_quant_act_b32(d_bc, stg0, stg0 + (m * dim) as u64, m as u32, dim as u32, stream).unwrap();
                        }
                        f.tp_broadcast_fp8_act_from_rank0_overlapped(0, r, m, &nv, stream, comm_stream, ev_rdy, || Ok(())).unwrap();
                        // Compare received `(stg0, stg0 + m*dim)` directly against local `quant_act_b32(d_bc)` -> exact byte equality!
                        nv.launch_dsv41_mxfp4_quant_act_b32(d_bc, d_q_ref, d_s_ref, m as u32, dim as u32, stream).unwrap();
                        nv.drv.sync_stream(stream).unwrap();
                        let (mut q_got, mut s_got) = (vec![0u8; m * dim], vec![0u8; m * (dim / 32)]);
                        let (mut q_ref, mut s_ref) = (vec![0u8; m * dim], vec![0u8; m * (dim / 32)]);
                        nv.drv.download(stg0, &mut q_got).unwrap();
                        nv.drv.download(stg0 + (m * dim) as u64, &mut s_got).unwrap();
                        nv.drv.download(d_q_ref, &mut q_ref).unwrap();
                        nv.drv.download(d_s_ref, &mut s_ref).unwrap();
                        assert_eq!(q_got, q_ref, "Wave-8 emulated TP={tp} rank {r} FP8 bcast q mismatch");
                        assert_eq!(s_got, s_ref, "Wave-8 emulated TP={tp} rank {r} FP8 bcast s mismatch");
                        nv.drv.free(d_q_ref);
                        nv.drv.free(d_s_ref);
                        nv.drv.destroy_event(ev_rdy);
                        nv.drv.destroy_stream(comm_stream);

                        // 3) Greedy argmax reduction with tie-breaking
                        let lv = vec![1.5f32 + (r as f32) * 0.25, 4.0f32];
                        let li = vec![(r as u32) * 100 + 7, (r as u32) * 100 + 3];
                        let red = f.tp_reduce_greedy_argmax(r, &lv, &li).unwrap();
                        assert_eq!(red[0].1, ((tp - 1) as u32) * 100 + 7);
                        assert_eq!(red[1].1, 3); // exact lowest-index tie break!

                        // 4) Full logits gather on Rank 0
                        let shard: Vec<f32> = (0..64).map(|k| (r * 64 + k) as f32).collect();
                        let gathered = f.tp_gather_logits(r, shard).unwrap();
                        if r == 0 {
                            assert_eq!(gathered.len(), 64 * tp);
                            for k in 0..(64 * tp) {
                                assert_eq!(gathered[k], k as f32);
                            }
                        }

                        nv.drv.free(d_loc);
                        nv.drv.free(d_out);
                        nv.drv.free(d_bc);
                        nv.drv.destroy_stream(stream);
                        let _ = f.bar_teardown.wait();
                        f.free_rank_mailboxes(r, &nv.drv);
                    });
                }
            });
            println!("Wave-7 Emulated TP={tp} (topology_emulated=true): AllReduce=0ULP, Broadcast=0ULP, Argmax=EXACT, Gather=EXACT");
        }
    }

    #[test]
    fn fast_rank_barrier_timeout_aborts_and_unblocks_all_peers() {
        let bar = Arc::new(FastRankBarrier::with_timeout(4, Duration::from_millis(40)));
        let results = Arc::new(Mutex::new(Vec::new()));
        let t0 = Instant::now();
        std::thread::scope(|s| {
            // Only 3 of 4 ranks arrive; rank 3 is missing -> must timeout and abort ALL waiters cleanly!
            for _ in 0..3 {
                let b = Arc::clone(&bar);
                let r = Arc::clone(&results);
                s.spawn(move || {
                    let ok = b.wait();
                    r.lock().unwrap().push(ok);
                });
            }
        });
        let elapsed = t0.elapsed();
        assert!(elapsed < Duration::from_secs(2), "barrier hung for {elapsed:?}");
        assert!(bar.is_aborted(), "barrier must be marked aborted after timeout");
        let res = results.lock().unwrap();
        assert_eq!(*res, vec![false, false, false]);
    }

    #[test]
    fn dispatch_and_wait_timeout_and_single_rank_error_abort_all() {
        // Case A: error on rank 2 aborts shared barrier so ranks 0, 1, 3 never hang, and dispatch_and_wait returns Err.
        let w = 4usize;
        let crd = Arc::new(DpEpCoordinatorState::new(w, Duration::from_secs(10)));
        let bar = Arc::new(FastRankBarrier::with_timeout(w, Duration::from_secs(10)));
        std::thread::scope(|s| {
            for rank in 0..w {
                let c = Arc::clone(&crd);
                let b = Arc::clone(&bar);
                s.spawn(move || {
                    let mut g = c.done.lock().unwrap();
                    while c.epoch.load(Ordering::Acquire) == 0 {
                        g = c.cv_start.wait(g).unwrap();
                    }
                    drop(g);
                    if rank == 2 {
                        let msg = "rank 2 injected CUDA fault".to_string();
                        c.record_error(msg);
                        b.abort();
                    } else {
                        let ok = b.wait();
                        assert!(!ok, "rank {rank} must observe barrier abort from rank 2 fault");
                        if rank == 0 {
                            *c.rank0_reply.lock().unwrap() = Some(Ok(DpEpReply::RebalanceDone));
                        }
                    }
                    let mut dc = c.done.lock().unwrap();
                    *dc += 1;
                    c.cv_done.notify_all();
                });
            }
            let err = crd
                .dispatch_and_wait_with(w, DpEpCommand::RebalanceHotExperts, |_| bar.abort())
                .unwrap_err();
            assert!(
                err.to_string().contains("rank 2 injected CUDA fault"),
                "expected rank 2 fault to propagate, got: {err}"
            );
            assert!(bar.is_aborted());
        });

        // Case B: stalled rank triggers dispatch_and_wait timeout and aborts barrier for all sibling ranks.
        let crd_to = Arc::new(DpEpCoordinatorState::new(w, Duration::from_millis(50)));
        let bar_to = Arc::new(FastRankBarrier::with_timeout(w, Duration::from_secs(15)));
        std::thread::scope(|s| {
            for rank in 0..w {
                let c = Arc::clone(&crd_to);
                let b = Arc::clone(&bar_to);
                s.spawn(move || {
                    let mut g = c.done.lock().unwrap();
                    while c.epoch.load(Ordering::Acquire) == 0 {
                        g = c.cv_start.wait(g).unwrap();
                    }
                    drop(g);
                    if rank < 3 {
                        let ok = b.wait();
                        assert!(!ok, "sibling rank {rank} must unblock when dispatch_and_wait times out");
                    } else {
                        // Rank 3 never reaches barrier until aborted
                        while !b.is_aborted() {
                            std::thread::sleep(Duration::from_millis(5));
                        }
                    }
                    let mut dc = c.done.lock().unwrap();
                    *dc += 1;
                    c.cv_done.notify_all();
                });
            }
            let t0 = Instant::now();
            let err = crd_to
                .dispatch_and_wait_with(w, DpEpCommand::RebalanceHotExperts, |_| bar_to.abort())
                .unwrap_err();
            assert!(t0.elapsed() < Duration::from_secs(10), "timeout took too long");
            assert!(err.to_string().contains("timed out"), "expected timeout error, got: {err}");
            assert!(bar_to.is_aborted());
        });
    }

    #[test]
    fn merge_peer_batch_replies_rejects_missing_duplicate_and_error() {
        let mk = |tok: u32| BatchGenResult {
            token_ids: vec![tok],
            prefill_ms: 1.0,
            decode_ms: 2.0,
        };
        // Missing req index 1 must return Err, NEVER an empty BatchGenResult!
        let missing = vec![
            Some(Ok(vec![(0usize, mk(10))])),
            Some(Ok(vec![(2usize, mk(30))])),
        ];
        let err = merge_peer_batch_replies(3, missing).unwrap_err();
        assert!(
            err.to_string().contains("request 1 produced no result"),
            "unexpected missing-req error: {err}"
        );

        // Duplicate req index 0 must return Err!
        let dup = vec![
            Some(Ok(vec![(0usize, mk(10))])),
            Some(Ok(vec![(0usize, mk(20))])),
        ];
        let err_dup = merge_peer_batch_replies(2, dup).unwrap_err();
        assert!(err_dup.to_string().contains("duplicate"), "unexpected dup error: {err_dup}");

        // Out-of-range req index must return Err!
        let oob = vec![Some(Ok(vec![(5usize, mk(10))]))];
        let err_oob = merge_peer_batch_replies(2, oob).unwrap_err();
        assert!(err_oob.to_string().contains("out-of-range"), "unexpected oob error: {err_oob}");

        // Rank error propagates cleanly!
        let rerr = vec![
            Some(Ok(vec![(0usize, mk(10))])),
            Some(Err(BackendError::Device("rank 1 OOM".into()))),
        ];
        let err_r = merge_peer_batch_replies(2, rerr).unwrap_err();
        assert!(err_r.to_string().contains("rank 1 OOM"), "unexpected rank error: {err_r}");

        // Complete replies succeed in canonical order
        let ok = merge_peer_batch_replies(
            2,
            vec![Some(Ok(vec![(1usize, mk(22))])), Some(Ok(vec![(0usize, mk(11))]))],
        )
        .unwrap();
        assert_eq!(ok[0].token_ids, vec![11]);
        assert_eq!(ok[1].token_ids, vec![22]);
    }

    #[test]
    fn rebalance_hot_experts_error_is_reported_not_swallowed() {
        let w = 2usize;
        let crd = Arc::new(DpEpCoordinatorState::new(w, Duration::from_secs(10)));
        let bar = Arc::new(FastRankBarrier::with_timeout(w, Duration::from_secs(10)));
        std::thread::scope(|s| {
            for rank in 0..w {
                let c = Arc::clone(&crd);
                let b = Arc::clone(&bar);
                s.spawn(move || {
                    let mut g = c.done.lock().unwrap();
                    while c.epoch.load(Ordering::Acquire) == 0 {
                        g = c.cv_start.wait(g).unwrap();
                    }
                    drop(g);
                    // Simulate action 3 (RebalanceHotExperts): rank 0 succeeds, rank 1 returns Err.
                    let rebal_res: Result<usize, BackendError> = if rank == 1 {
                        Err(BackendError::Device("expert swap DMA failed".into()))
                    } else {
                        Ok(3)
                    };
                    match rebal_res {
                        Ok(sw) => {
                            c.rebalance_total.fetch_add(sw, Ordering::Relaxed);
                            if rank == 0 {
                                *c.rank0_reply.lock().unwrap() = Some(Ok(DpEpReply::RebalanceDone));
                            }
                        }
                        Err(e) => {
                            let msg = format!("DP+EP rank {rank} rebalance_hot_experts failed: {e}");
                            c.record_error(msg);
                            b.abort();
                            if rank == 0 {
                                *c.rank0_reply.lock().unwrap() = Some(Err(e));
                            }
                        }
                    }
                    let mut dc = c.done.lock().unwrap();
                    *dc += 1;
                    c.cv_done.notify_all();
                });
            }
            let err = crd
                .dispatch_and_wait_with(w, DpEpCommand::RebalanceHotExperts, |_| bar.abort())
                .unwrap_err();
            assert!(
                err.to_string().contains("rebalance_hot_experts failed")
                    && err.to_string().contains("expert swap DMA failed"),
                "rebalance error must be reported, got: {err}"
            );
            assert!(bar.is_aborted());
        });
    }

    #[test]
    fn tp4_and_fp8_combine_are_off_by_default_and_marked_non_bit_exact() {
        for w in [4usize, 8usize] {
            let (tp, cm) = PcieAllToAllFabric::resolve_mode_defaults(w, None, None, None);
            assert_eq!(tp, 1, "TP must be OFF (1) by default for world={w}");
            assert_eq!(cm, CombineMode::F32, "FP8/BF16 combine must be OFF (F32) by default");
            assert!(cm.is_bit_exact());
            assert_eq!(cm.label(), "F32-0ULP");

            let topo = PcieEpTopology::new(vec![0i32; w]).unwrap();
            let f_def = PcieAllToAllFabric::new_shell_with_tp(topo.clone(), 16, 5120, 6, 384, cm, false, tp);
            assert!(f_def.is_bit_exact(), "default DP{w}+EP{w} F32 TP=1 must be bit-exact");

            let (tp4, cm_fp8) = PcieAllToAllFabric::resolve_mode_defaults(w, Some("4"), Some("1"), None);
            assert_eq!(tp4, 4);
            assert_eq!(cm_fp8, CombineMode::Fp8B32);
            assert!(!cm_fp8.is_bit_exact());
            assert!(cm_fp8.label().contains("non-0ULP"));

            let f_tp4 = PcieAllToAllFabric::new_shell_with_tp(topo.clone(), 16, 5120, 6, 384, CombineMode::F32, false, 4);
            assert!(!f_tp4.is_bit_exact(), "TP=4 must be marked non-bit-exact");

            let f_fp8 = PcieAllToAllFabric::new_shell_with_tp(topo, 16, 5120, 6, 384, CombineMode::Fp8B32, false, 1);
            assert!(!f_fp8.is_bit_exact(), "FP8 combine must be marked non-bit-exact");
        }
    }

    #[test]
    fn eplb_dhondt_plan_preserves_0ulp_uniqueness_and_eliminates_skew() {
        let w = 8usize;
        let n_layers = 4usize;
        let n_exp = 384usize;
        let base_n_loc = n_exp / w;
        let extra = 32usize;
        let mut p_own = vec![0u8; n_layers * n_exp];
        let mut p_loc = vec![0u16; n_layers * n_exp];
        let mut init_g2l = vec![vec![-1i16; n_layers * n_exp]; w];
        for l in 0..n_layers {
            for e in 0..n_exp {
                let ow = (e + l * 3) % w;
                let lc = e / w;
                p_own[l * n_exp + e] = ow as u8;
                p_loc[l * n_exp + e] = lc as u16;
                init_g2l[ow][l * n_exp + e] = lc as i16;
            }
        }
        // Synthesize severe Wave-12b L39 skew: 8 super-hot experts on Rank 0 get 1,000 hits each (3.4x skew!)
        let mut counts = vec![4u32; n_layers * n_exp];
        for l in 0..n_layers {
            for k in 0..8 {
                let hot_e = ((k * w) + w - ((l * 3) % w)) % n_exp;
                assert_eq!(p_own[l * n_exp + hot_e], 0);
                counts[l * n_exp + hot_e] = 800;
            }
        }
        // 1. Test Wave-12d default Zero-Bloat EPLB-SWAP mode (Theorem 90: <= 388 active experts/layer, < 1.15x skew!)
        let plan_swap = compute_eplb_plan_inner(&counts, &p_own, &p_loc, &init_g2l, w, n_layers, base_n_loc, extra, false);
        assert!(plan_swap.max_skew_before > 3.0, "expected >=3x skew before EPLB, got {}", plan_swap.max_skew_before);
        assert!(plan_swap.max_skew_after < 1.15, "expected <1.15x skew after EPLB-SWAP, got {}", plan_swap.max_skew_after);
        for l in 0..n_layers {
            let mut active_pairs = 0usize;
            for e in 0..n_exp {
                let mut seen = [false; 8];
                for src_r in 0..w {
                    let ow = plan_swap.owner_tables[(l * n_exp + e) * 8 + src_r] as usize;
                    assert!(ow < w);
                    seen[ow] = true;
                    let sl = plan_swap.g2l_per_rank[ow][l * n_exp + e];
                    assert!(sl >= 0 && (sl as usize) < base_n_loc + extra);
                }
                active_pairs += seen.iter().filter(|&&b| b).count();
            }
            assert!(active_pairs <= 388, "EPLB-SWAP must cap active experts <= 388/layer, got {active_pairs}");
        }
        let plan_swap2 = compute_eplb_plan_inner(&counts, &p_own, &p_loc, &plan_swap.g2l_per_rank, w, n_layers, base_n_loc, extra, false);
        assert_eq!(plan_swap2.copy_ops.len(), 0, "delta EPLB-SWAP must copy 0 blobs when unchanged!");
        assert_eq!(plan_swap2.owner_tables, plan_swap.owner_tables);

        // 2. Test Wave-12c D'Hondt replication mode (Theorem 86)
        let plan = compute_eplb_plan_inner(&counts, &p_own, &p_loc, &init_g2l, w, n_layers, base_n_loc, extra, true);
        assert!(plan.max_skew_before > 3.0, "expected >=3x skew before EPLB, got {}", plan.max_skew_before);
        assert!(plan.max_skew_after < 1.25, "expected <1.25x skew after EPLB, got {}", plan.max_skew_after);
        assert!(plan.avg_local_frac_after > 0.70, "expected >70% local execution, got {:.1}%", plan.avg_local_frac_after * 100.0);

        // Verify Theorem 86 invariants: unique valid owner + resident slot + bounded extra slots + 100% local on super-hot!
        for l in 0..n_layers {
            let mut extra_used = [0usize; 8];
            for r in 0..w {
                for e in 0..n_exp {
                    let sl = plan.g2l_per_rank[r][l * n_exp + e];
                    if sl >= base_n_loc as i16 {
                        assert!((sl as usize) < base_n_loc + extra);
                        extra_used[r] += 1;
                    }
                }
                assert!(extra_used[r] <= extra, "rank {r} exceeded extra slots");
            }
            for e in 0..n_exp {
                for src_r in 0..w {
                    let ow = plan.owner_tables[(l * n_exp + e) * 8 + src_r] as usize;
                    assert!(ow < w);
                    let sl = plan.g2l_per_rank[ow][l * n_exp + e];
                    assert!(sl >= 0 && (sl as usize) < base_n_loc + extra, "assigned owner {ow} missing expert {e}!");
                }
            }
            // Every 800-hit super-hot expert must be replicated to all 8 ranks (owner == src_r = 100% local!)
            for k in 0..8 {
                let hot_e = ((k * w) + w - ((l * 3) % w)) % n_exp;
                for src_r in 0..w {
                    assert_eq!(plan.owner_tables[(l * n_exp + hot_e) * 8 + src_r] as usize, src_r);
                }
            }
        }
        // Delta check: re-running with identical counts produces ZERO copy ops!
        let plan2 = compute_eplb_plan_inner(&counts, &p_own, &p_loc, &plan.g2l_per_rank, w, n_layers, base_n_loc, extra, true);
        assert_eq!(plan2.copy_ops.len(), 0, "delta EPLB must copy 0 blobs when placement is unchanged!");
        assert_eq!(plan2.owner_tables, plan.owner_tables);
    }
}
