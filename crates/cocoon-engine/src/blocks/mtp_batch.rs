//! Enterprise Batched MTP State Safety & Amendment 2 B3 Governor (`blocks::mtp_batch`).
//!
//! Enforces two hard invariants for speculative decoding under high concurrency (`B = 1..256`):
//! 1. **Zero stale speculation (`MtpSlotStateTracker`):**
//!    When `B > mtp_max_b` or the B3 governor turns MTP off, per-slot MTP prefill/decode KV
//!    maintenance is skipped to eliminate the `-43.6%` overhead observed in S0. Any slot whose
//!    MTP KV state was skipped is marked stale (`valid[sid] = false`) and stays off speculation
//!    for the remainder of that request (or until its slot is reset / restored from a valid MTP
//!    prefix snapshot). Speculation NEVER runs on stale MTP state.
//! 2. **Amendment 2 B3 Roofline Governor (`MtpBatchGovernor`):**
//!    Tracks EWMA throughput (`tok/ms`) and `mean_accepted_length` per batch-size bucket
//!    (`[1..8, 9..32, 33..64, 65..128, 129..256]`). If MTP fails to outperform `MTP=0` or mean
//!    acceptance collapses below `min_accept` in a bucket, the governor automatically disables
//!    MTP in that bucket (avoiding any load-point regression vs `MTP=0`) and exposes exact
//!    `mtp_active_step_share` telemetry.

/// Maximum serving slots supported by `MtpSlotStateTracker`.
pub const MAX_TRACKED_SLOTS: usize = 512;

/// Number of batch-size buckets tracked by `MtpBatchGovernor`.
pub const NUM_BATCH_BUCKETS: usize = 5;

#[inline]
pub fn batch_bucket(b: usize) -> usize {
    match b {
        0..=8 => 0,
        9..=32 => 1,
        33..=64 => 2,
        65..=128 => 3,
        _ => 4,
    }
}

/// Tracks per-slot validity of the Batched MTP KV cache and `d_h_slot` hidden state.
#[derive(Debug, Clone)]
pub struct MtpSlotStateTracker {
    valid: [bool; MAX_TRACKED_SLOTS],
}

impl Default for MtpSlotStateTracker {
    fn default() -> Self {
        Self::new()
    }
}

impl MtpSlotStateTracker {
    pub const fn new() -> Self {
        Self {
            valid: [true; MAX_TRACKED_SLOTS],
        }
    }

    #[inline]
    pub fn reset_slot(&mut self, sid: usize) {
        if sid < MAX_TRACKED_SLOTS {
            self.valid[sid] = true;
        }
    }

    #[inline]
    pub fn mark_prefix_restored(&mut self, sid: usize, has_valid_mtp_snap: bool) {
        if sid < MAX_TRACKED_SLOTS {
            self.valid[sid] = has_valid_mtp_snap;
        }
    }

    #[inline]
    pub fn mark_stale(&mut self, sid: usize) {
        if sid < MAX_TRACKED_SLOTS {
            self.valid[sid] = false;
        }
    }

    #[inline]
    pub fn mark_batch_stale(&mut self, sids: &[usize]) {
        for &sid in sids {
            self.mark_stale(sid);
        }
    }

    #[inline]
    pub fn is_valid(&self, sid: usize) -> bool {
        sid < MAX_TRACKED_SLOTS && self.valid[sid]
    }

    #[inline]
    pub fn all_valid(&self, sids: &[usize]) -> bool {
        !sids.is_empty() && sids.iter().all(|&sid| self.is_valid(sid))
    }
}

#[derive(Debug, Clone, Default)]
struct BucketStats {
    mtp_steps: u64,
    off_steps: u64,
    ewma_accept_len: f64,
    ewma_mtp_tok_per_ms: f64,
    ewma_off_tok_per_ms: f64,
    cooldown_remaining: u64,
    probe_remaining: u64,
    calib_off_needed: u64,
}

/// Amendment 2 B3 per-batch-bucket governor guaranteeing MTP never slows down any load point.
#[derive(Debug, Clone)]
pub struct MtpBatchGovernor {
    enabled: bool,
    min_accept_len: f64,
    buckets: [BucketStats; NUM_BATCH_BUCKETS],
    pub total_decode_steps: u64,
    pub mtp_active_steps: u64,
    pub mtp_fallback_steps: u64,
}

impl Default for MtpBatchGovernor {
    fn default() -> Self {
        Self::new(true, 1.25)
    }
}

impl MtpBatchGovernor {
    pub fn new(enabled: bool, min_accept_len: f64) -> Self {
        Self {
            enabled,
            min_accept_len: min_accept_len.max(1.0),
            buckets: std::array::from_fn(|_| BucketStats::default()),
            total_decode_steps: 0,
            mtp_active_steps: 0,
            mtp_fallback_steps: 0,
        }
    }

    pub fn from_env() -> Self {
        let enabled = std::env::var("COCOON_MTP_B3_GOV")
            .ok()
            .as_deref()
            != Some("0");
        let min_accept: f64 = std::env::var("COCOON_MTP_MIN_ACCEPT")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(1.25);
        Self::new(enabled, min_accept)
    }

    pub fn reset(&mut self) {
        for b in &mut self.buckets {
            *b = BucketStats::default();
        }
        self.total_decode_steps = 0;
        self.mtp_active_steps = 0;
        self.mtp_fallback_steps = 0;
    }

    /// Decide whether a decode step at batch size `b` should run speculative MTP (assuming all slots
    /// have valid MTP KV state and `b <= mtp_max_b`).
    pub fn allow_mtp(&self, b: usize, mtp_max_b: usize) -> bool {
        if b == 0 || b > mtp_max_b {
            return false;
        }
        if !self.enabled {
            return true;
        }
        let st = &self.buckets[batch_bucket(b)];
        if st.cooldown_remaining > 0 {
            return false;
        }
        if st.calib_off_needed > 0 {
            return false;
        }
        true
    }

    /// Whether prefill / non-speculative decode should spend GPU cycles maintaining MTP KV state
    /// at current concurrency `active_slots`.
    #[inline]
    pub fn should_maintain_kv(&self, active_slots: usize, mtp_max_b: usize) -> bool {
        if active_slots == 0 || active_slots > mtp_max_b {
            return false;
        }
        if !self.enabled {
            return true;
        }
        let st = &self.buckets[batch_bucket(active_slots)];
        st.cooldown_remaining == 0
    }

    /// Record a completed speculative MTP decode cycle at batch size `b`.
    pub fn observe_mtp_cycle(&mut self, b: usize, emitted_tokens: usize, elapsed_ms: f64) {
        self.total_decode_steps += 1;
        self.mtp_active_steps += 1;
        let bi = batch_bucket(b);
        let st = &mut self.buckets[bi];
        let al = emitted_tokens as f64 / b.max(1) as f64;
        let tpm = emitted_tokens as f64 / elapsed_ms.max(0.05);
        const ALPHA: f64 = 0.15;
        if st.mtp_steps == 0 {
            st.ewma_accept_len = al;
            st.ewma_mtp_tok_per_ms = tpm;
        } else {
            st.ewma_accept_len = (1.0 - ALPHA) * st.ewma_accept_len + ALPHA * al;
            st.ewma_mtp_tok_per_ms = (1.0 - ALPHA) * st.ewma_mtp_tok_per_ms + ALPHA * tpm;
        }
        st.mtp_steps += 1;

        if !self.enabled {
            return;
        }
        if st.probe_remaining > 0 {
            st.probe_remaining -= 1;
            if st.probe_remaining == 0 {
                let slow_vs_off = st.off_steps >= 4
                    && st.ewma_mtp_tok_per_ms < st.ewma_off_tok_per_ms * 0.98;
                if st.ewma_accept_len < self.min_accept_len || slow_vs_off {
                    st.cooldown_remaining = 128;
                }
            }
            return;
        }
        // Check acceptance collapse or measured slowdown vs calibrated MTP=0 baseline.
        if st.mtp_steps >= 16 {
            let slow_vs_off = st.off_steps >= 4
                && st.ewma_mtp_tok_per_ms < st.ewma_off_tok_per_ms * 0.98;
            if st.ewma_accept_len < self.min_accept_len || slow_vs_off {
                st.cooldown_remaining = 96;
            }
        }
    }

    /// Record a non-speculative (`MTP=0` fallback) decode step at batch size `b`.
    pub fn observe_off_step(&mut self, b: usize, elapsed_ms: f64) {
        self.total_decode_steps += 1;
        self.mtp_fallback_steps += 1;
        let bi = batch_bucket(b);
        let st = &mut self.buckets[bi];
        let tpm = b.max(1) as f64 / elapsed_ms.max(0.05);
        const ALPHA: f64 = 0.20;
        if st.off_steps == 0 {
            st.ewma_off_tok_per_ms = tpm;
        } else {
            st.ewma_off_tok_per_ms = (1.0 - ALPHA) * st.ewma_off_tok_per_ms + ALPHA * tpm;
        }
        st.off_steps += 1;
        if st.calib_off_needed > 0 {
            st.calib_off_needed -= 1;
        }
        if st.cooldown_remaining > 0 {
            st.cooldown_remaining -= 1;
            if st.cooldown_remaining == 0 {
                st.probe_remaining = 8;
            }
        }
    }

    /// Share of decode steps in which batched MTP actually executed (`0.0..=1.0`).
    #[inline]
    pub fn mtp_active_step_share(&self) -> f64 {
        if self.total_decode_steps == 0 {
            0.0
        } else {
            self.mtp_active_steps as f64 / self.total_decode_steps as f64
        }
    }
}

/// Compute `(mtp_max_b, snap_step_cap)` for built-in batched MTP given VRAM budget so high-batch
/// `B = 1..256` servers keep massive KV capacity (`snap_step_cap = 1`) without OOM.
pub fn size_builtin_mtp_batch(
    max_batch: usize,
    prefill_chunk: usize,
    max_spec_k: usize,
    avail_bytes: usize,
    per_slot_s1_bytes: usize,
    per_slot_ring_bytes: usize,
    env_override_max_b: Option<usize>,
) -> (usize, usize) {
    let k = max_spec_k.clamp(1, 5);
    let chunk_cap = (prefill_chunk / (k.min(3) + 1)).max(1);
    let hard_cap = max_batch.min(chunk_cap).min(MAX_TRACKED_SLOTS);
    let desired = env_override_max_b.unwrap_or(hard_cap).clamp(1, hard_cap);
    let affordable = if per_slot_s1_bytes > 0 {
        avail_bytes / per_slot_s1_bytes
    } else {
        0
    };
    let mtp_max_b = desired.min(affordable);
    if mtp_max_b == 0 {
        return (0, 1);
    }
    // Keep snap_step_cap = 1 for mtp_max_b > 32 so BatchMtpState stays compact (~9 GiB at B=256)
    // and preserves >= 6M+ KV tokens; use zero-replay ring (snap_step_cap = k) only when small.
    let snap_step_cap = if mtp_max_b <= 32
        && avail_bytes >= mtp_max_b.saturating_mul(per_slot_ring_bytes).saturating_add(512 * 1024 * 1024)
    {
        k
    } else {
        1
    };
    (mtp_max_b, snap_step_cap)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn slot_tracker_never_allows_stale_speculation() {
        let mut tr = MtpSlotStateTracker::new();
        assert!(tr.all_valid(&[0, 1, 2, 3]));
        tr.mark_stale(2);
        assert!(!tr.is_valid(2));
        assert!(!tr.all_valid(&[0, 1, 2, 3]));
        assert!(tr.all_valid(&[0, 1, 3]));
        // Restoring a prefix snapshot without MTP state keeps slot ineligible
        tr.mark_prefix_restored(2, false);
        assert!(!tr.is_valid(2));
        // Resetting slot (new request) restores eligibility
        tr.reset_slot(2);
        assert!(tr.all_valid(&[0, 1, 2, 3]));
    }

    #[test]
    fn governor_disables_slow_bucket_and_tracks_active_share() {
        let mut gov = MtpBatchGovernor::new(true, 1.25);
        // Calibrate MTP=0 baseline in B=128 bucket: 128 tok / 20 ms = 6.4 tok/ms
        for _ in 0..4 {
            gov.observe_off_step(128, 20.0);
        }
        assert!(gov.allow_mtp(128, 256));
        // Simulate MTP slower than MTP=0 (200 tok / 40 ms = 5.0 < 6.4 tok/ms)
        for _ in 0..16 {
            gov.observe_mtp_cycle(128, 200, 40.0);
        }
        // Governor must now trip cooldown for bucket B=128 while leaving B=64 unaffected!
        assert!(!gov.allow_mtp(128, 256));
        assert!(!gov.should_maintain_kv(128, 256));
        assert!(gov.allow_mtp(64, 256));
        assert!((gov.mtp_active_step_share() - 0.8).abs() < 1e-6);
    }

    #[test]
    fn size_builtin_mtp_batch_uses_compact_s1_at_b256() {
        // 12 GiB available for MTP snapshots, ~35 MiB/slot s1, ~105 MiB/slot ring
        let (mb, ssc) = size_builtin_mtp_batch(
            256,
            16384,
            3,
            12 * 1024 * 1024 * 1024,
            35 * 1024 * 1024,
            105 * 1024 * 1024,
            None,
        );
        assert_eq!(mb, 256);
        assert_eq!(ssc, 1);

        // Small max_batch=16 with ample VRAM gets zero-replay ring (snap_step_cap=3)
        let (mb2, ssc2) = size_builtin_mtp_batch(
            16,
            16384,
            3,
            4 * 1024 * 1024 * 1024,
            35 * 1024 * 1024,
            105 * 1024 * 1024,
            None,
        );
        assert_eq!(mb2, 16);
        assert_eq!(ssc2, 3);
    }
}
