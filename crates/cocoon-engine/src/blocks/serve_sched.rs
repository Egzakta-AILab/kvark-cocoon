//! Enterprise Serving KV-Pressure Scheduler & Exact Reclaimable Accounting (`blocks::serve_sched`).
//!
//! Pure-std, zero-external-crate scheduling primitives for `P0-0` (Correctness under KV pressure):
//! - `KvRefTracker`: O(1) exact separation of free, active-pinned (`slot_refs > 0`), and strictly
//!   reclaimable (`prefix_refs > 0 && total_refs == prefix_refs`) 64-token KV blocks.
//! - `OverloadPolicy`: queue-by-default admission (`0` HTTP `429`) with optional `reject_429` mode.
//! - `initial_decode_runway_blocks` / `admission_net_blocks`: exact KV block admission math
//!   accounting for shared active-pinned prefixes and per-request decode runway.
//! - `select_preemption_victim`: single-slot preemption (youngest / lowest-progress victim) so KV
//!   pressure NEVER aborts sibling slots or cuts a stream without a `usage` frame.

use std::env;

/// Canonical 64-token KV block granularity.
pub const SERVE_KV_BLOCK_SIZE: usize = 64;

/// Overload handling policy when incoming demand approaches or exceeds KV capacity.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OverloadPolicy {
    /// Default (KVARK SLO requires `0` HTTP `429`): accept and queue requests cleanly in the
    /// scheduler queue, admitting only when KV headroom permits and preempting single slots if
    /// live decode growth saturates the pool.
    Queue,
    /// Legacy S7 mode: return HTTP `429 Too Many Requests` with `Retry-After` above high-water.
    Reject429,
}

impl OverloadPolicy {
    pub fn from_env() -> Self {
        match env::var("COCOON_OVERLOAD_POLICY")
            .unwrap_or_default()
            .trim()
            .to_ascii_lowercase()
            .as_str()
        {
            "reject_429" | "reject" | "429" => Self::Reject429,
            _ => Self::Queue,
        }
    }

    pub fn max_queue_depth() -> usize {
        env::var("COCOON_MAX_QUEUE_DEPTH")
            .ok()
            .and_then(|s| s.parse().ok())
            .filter(|&v| v > 0)
            .unwrap_or(4096)
    }
}

/// O(1) reference-count tracker separating active-slot references from prefix-cache references.
///
/// Invariant for every physical block `pb`:
/// - `total_refs[pb] == slot_refs[pb] + prefix_refs[pb]`
/// - `is_reclaimable(pb) <=> prefix_refs[pb] > 0 && total_refs[pb] == prefix_refs[pb]`
///   (i.e. held ONLY by prefix-cache entries, ZERO active slots -> evicting prefix entries will
///   genuinely return this block to `free_blocks`!).
/// - `reclaimable_blocks` equals the exact count of physical blocks satisfying `is_reclaimable`.
#[derive(Debug, Clone)]
pub struct KvRefTracker {
    total_refs: Vec<u32>,
    prefix_refs: Vec<u32>,
    reclaimable_blocks: usize,
}

impl KvRefTracker {
    pub fn new(num_blocks: usize) -> Self {
        Self {
            total_refs: vec![0u32; num_blocks],
            prefix_refs: vec![0u32; num_blocks],
            reclaimable_blocks: 0,
        }
    }

    #[inline]
    pub fn is_reclaimable(&self, pb: u32) -> bool {
        let i = pb as usize;
        let pr = self.prefix_refs[i];
        pr > 0 && self.total_refs[i] == pr
    }

    #[inline]
    pub fn is_immediately_freeable(&self, pb: u32) -> bool {
        let i = pb as usize;
        self.prefix_refs[i] == 1 && self.total_refs[i] == 1
    }

    #[inline]
    pub fn is_active_pinned(&self, pb: u32) -> bool {
        let i = pb as usize;
        self.total_refs[i] > self.prefix_refs[i]
    }

    #[inline]
    pub fn reclaimable_blocks(&self) -> usize {
        self.reclaimable_blocks
    }

    #[inline]
    pub fn total_ref(&self, pb: u32) -> u32 {
        self.total_refs[pb as usize]
    }

    #[inline]
    pub fn prefix_ref(&self, pb: u32) -> u32 {
        self.prefix_refs[pb as usize]
    }

    /// Increment reference count for an active batch slot (`slot_refs += 1`).
    #[inline]
    pub fn inc_slot(&mut self, pb: u32) {
        let i = pb as usize;
        let was_rec = self.prefix_refs[i] > 0 && self.total_refs[i] == self.prefix_refs[i];
        self.total_refs[i] += 1;
        if was_rec {
            self.reclaimable_blocks -= 1;
        }
    }

    /// Decrement reference count for an active batch slot (`slot_refs -= 1`).
    /// Returns `true` iff `total_refs[pb]` reached `0` (caller must push `pb` to `free_blocks`).
    #[inline]
    pub fn dec_slot(&mut self, pb: u32) -> bool {
        let i = pb as usize;
        debug_assert!(self.total_refs[i] > self.prefix_refs[i]);
        let was_rec = self.prefix_refs[i] > 0 && self.total_refs[i] == self.prefix_refs[i];
        self.total_refs[i] = self.total_refs[i].saturating_sub(1);
        let now_rec = self.prefix_refs[i] > 0 && self.total_refs[i] == self.prefix_refs[i];
        if !was_rec && now_rec {
            self.reclaimable_blocks += 1;
        } else if was_rec && !now_rec {
            self.reclaimable_blocks -= 1;
        }
        self.total_refs[i] == 0
    }

    /// Increment reference count for a prefix-cache entry (`prefix_refs += 1`, `total_refs += 1`).
    #[inline]
    pub fn inc_prefix(&mut self, pb: u32) {
        let i = pb as usize;
        let was_rec = self.prefix_refs[i] > 0 && self.total_refs[i] == self.prefix_refs[i];
        self.total_refs[i] += 1;
        self.prefix_refs[i] += 1;
        let now_rec = self.prefix_refs[i] > 0 && self.total_refs[i] == self.prefix_refs[i];
        if !was_rec && now_rec {
            self.reclaimable_blocks += 1;
        }
    }

    /// Decrement reference count for an evicted prefix-cache entry (`prefix_refs -= 1`, `total_refs -= 1`).
    /// Returns `true` iff `total_refs[pb]` reached `0` (caller must push `pb` to `free_blocks`).
    #[inline]
    pub fn dec_prefix(&mut self, pb: u32) -> bool {
        let i = pb as usize;
        let was_rec = self.prefix_refs[i] > 0 && self.total_refs[i] == self.prefix_refs[i];
        self.total_refs[i] = self.total_refs[i].saturating_sub(1);
        self.prefix_refs[i] = self.prefix_refs[i].saturating_sub(1);
        let now_rec = self.prefix_refs[i] > 0 && self.total_refs[i] == self.prefix_refs[i];
        if was_rec && !now_rec {
            self.reclaimable_blocks -= 1;
        } else if !was_rec && now_rec {
            self.reclaimable_blocks += 1;
        }
        self.total_refs[i] == 0
    }

    /// Count how many blocks in `blocks` are currently active-pinned (`slot_refs >= 1`).
    pub fn count_active_pinned(&self, blocks: &[u32]) -> usize {
        blocks.iter().filter(|&&pb| self.is_active_pinned(pb)).count()
    }

    /// Choose the best LRU prefix entry to evict when freeing KV blocks:
    /// 1. Prefer the LRU entry that has at least one immediately freeable block (`total_refs == 1`).
    /// 2. Otherwise (nested idle prefixes with `prefix_refs >= 2, slot_refs == 0`), choose the LRU
    ///    entry that has at least one strictly reclaimable block (`total_refs == prefix_refs`).
    /// 3. Return `None` if EVERY prefix entry's blocks are 100% active-pinned (never destroy
    ///    active-pinned prefix cache entries when eviction would free `0` blocks).
    pub fn select_lru_evictable_prefix_idx<'a, F>(
        &self,
        len: usize,
        mut entry_info: F,
    ) -> Option<usize>
    where
        F: FnMut(usize) -> (u64, &'a [u32]),
    {
        if self.reclaimable_blocks == 0 || len == 0 {
            return None;
        }
        let mut best_imm: Option<(usize, u64)> = None;
        let mut best_rec: Option<(usize, u64)> = None;
        for idx in 0..len {
            let (last_used, blocks) = entry_info(idx);
            let mut has_imm = false;
            let mut has_rec = false;
            for &pb in blocks {
                if self.is_immediately_freeable(pb) {
                    has_imm = true;
                    has_rec = true;
                    break;
                }
                if self.is_reclaimable(pb) {
                    has_rec = true;
                }
            }
            if has_imm && best_imm.map(|(_, t)| last_used < t).unwrap_or(true) {
                best_imm = Some((idx, last_used));
            }
            if has_rec && best_rec.map(|(_, t)| last_used < t).unwrap_or(true) {
                best_rec = Some((idx, last_used));
            }
        }
        best_imm.or(best_rec).map(|(i, _)| i)
    }
}

/// Exact upper bound on initial decode-runway KV blocks to reserve when admitting a request.
///
/// - For short `max_new` (e.g. `16` or `128`), reserves the exact maximum blocks this request can
///   ever allocate during decode (`0..=3` blocks), preventing both over-reservation and mid-decode
///   preemptions on returning-wave bursts (`U[28K,36K] c=165..200`).
/// - For long `max_new` (e.g. `2048`), caps the initial reservation at `8` blocks (`512` tokens)
///   so chat concurrency isn't artificially throttled while single-slot preemption guards growth.
#[inline]
pub fn initial_decode_runway_blocks(prompt_len: usize, max_new: usize) -> usize {
    if max_new == 0 {
        return 0;
    }
    let prompt_blks = prompt_len.div_ceil(SERVE_KV_BLOCK_SIZE);
    let max_total_blks = prompt_len.saturating_add(max_new).div_ceil(SERVE_KV_BLOCK_SIZE);
    max_total_blks.saturating_sub(prompt_blks).min(8).max(1)
}

/// Net consumption from `(kv_free + kv_reclaimable)` when admitting a prompt.
///
/// Algebra:
/// - Uncached prompt blocks (`prompt_blks - matched_prefix_blks`) allocate fresh blocks.
/// - Matched prefix blocks NOT yet active-pinned (`matched_prefix_blks - already_pinned_blks`)
///   transition from `reclaimable` to `active-pinned`.
/// - Matched prefix blocks ALREADY active-pinned (`already_pinned_blks`) cost `0`!
/// - Sum: `(prompt_blks - already_pinned_blks) + initial_decode_runway_blocks(prompt_len, max_new)`.
#[inline]
pub fn admission_net_blocks(
    prompt_len: usize,
    max_new: usize,
    already_pinned_prefix_blocks: usize,
) -> usize {
    let prompt_blks = prompt_len.div_ceil(SERVE_KV_BLOCK_SIZE);
    let new_prompt_blks = prompt_blks.saturating_sub(already_pinned_prefix_blocks);
    new_prompt_blks.saturating_add(initial_decode_runway_blocks(prompt_len, max_new))
}

/// Additional near-term KV blocks to keep reserved for an already-active slot so newly admitted
/// requests never starve an active slot on its next prefill chunk or upcoming decode tokens.
#[inline]
pub fn active_slot_pending_reserve(
    prompt_len: usize,
    blocks_held: usize,
    gen_count: usize,
    max_new: usize,
) -> usize {
    let rem_new = max_new.saturating_sub(gen_count);
    let prompt_blks = prompt_len.div_ceil(SERVE_KV_BLOCK_SIZE);
    let unalloc_prompt = prompt_blks.saturating_sub(blocks_held);
    let cur_end = prompt_len.max(blocks_held.saturating_mul(SERVE_KV_BLOCK_SIZE));
    let target_end = cur_end.saturating_add(rem_new.min(SERVE_KV_BLOCK_SIZE * 2));
    let decode_margin = target_end
        .div_ceil(SERVE_KV_BLOCK_SIZE)
        .saturating_sub(prompt_blks.max(blocks_held));
    unalloc_prompt.saturating_add(decode_margin)
}

/// Exact number of new physical blocks required by a slot to cover positions `0..end_pos`.
#[inline]
pub fn blocks_needed_for_end_pos(cur_blocks_held: usize, end_pos: usize) -> usize {
    end_pos
        .div_ceil(SERVE_KV_BLOCK_SIZE)
        .saturating_sub(cur_blocks_held)
}

/// Per-slot snapshot used by `select_preemption_victim`.
#[derive(Debug, Clone, Copy)]
pub struct SlotKvInfo {
    pub sid: usize,
    pub blocks_held: usize,
    pub gen_count: usize,
    pub prefill_idx: usize,
    pub prompt_len: usize,
    pub admit_seq: u64,
}

/// Choose ONE single victim slot to preempt under KV pressure.
///
/// Policy:
/// - Never preempt when `slots.len() <= 1` (single remaining slot cannot yield to anyone).
/// - Must hold `blocks_held > 0` so preemption actually frees KV blocks.
/// - Prefer non-protected slots first; fall back to protected slots only if no non-protected slot
///   holds any blocks (prevents deadlock when every slot is in the current step).
/// - Among candidates: prefer **smallest `gen_count`** (0 = still prefilling -> zero client tokens
///   emitted, least wasted work), then **youngest** (`highest admit_seq`), then **largest
///   `blocks_held`**, then highest `sid` (deterministic tie-break).
pub fn select_preemption_victim(slots: &[SlotKvInfo], protected_sids: &[usize]) -> Option<usize> {
    if slots.len() <= 1 {
        return None;
    }
    let pick = |allow_protected: bool| -> Option<usize> {
        slots
            .iter()
            .filter(|s| s.blocks_held > 0 && (allow_protected || !protected_sids.contains(&s.sid)))
            .min_by(|a, b| {
                a.gen_count
                    .cmp(&b.gen_count)
                    .then_with(|| b.admit_seq.cmp(&a.admit_seq))
                    .then_with(|| b.blocks_held.cmp(&a.blocks_held))
                    .then_with(|| b.sid.cmp(&a.sid))
            })
            .map(|s| s.sid)
    };
    pick(false).or_else(|| pick(true))
}

/// Detect KV block pool exhaustion errors from `ensure_blocks_for_pos` / `PagedKvPool`.
#[inline]
pub fn is_kv_exhaustion_err(msg: &str) -> bool {
    msg.contains("KV cache pool exhausted") || msg.contains("out of physical blocks")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn kv_ref_tracker_exact_reclaimable_and_active_pinned() {
        let mut tr = KvRefTracker::new(10);
        assert_eq!(tr.reclaimable_blocks(), 0);

        // Slot 0 allocates blocks 0, 1, 2
        for pb in 0..3 {
            tr.inc_slot(pb);
        }
        assert_eq!(tr.reclaimable_blocks(), 0);
        assert!(tr.is_active_pinned(0));

        // Prefix entry 0 snapshots blocks 0, 1 (still pinned by slot 0 -> NOT reclaimable yet!)
        tr.inc_prefix(0);
        tr.inc_prefix(1);
        assert_eq!(tr.reclaimable_blocks(), 0);
        assert!(tr.is_active_pinned(0));
        assert!(!tr.is_reclaimable(0));

        // Slot 0 finishes -> frees block 2 (returns true), leaves 0, 1 strictly reclaimable!
        assert!(!tr.dec_slot(0));
        assert!(!tr.dec_slot(1));
        assert!(tr.dec_slot(2));
        assert_eq!(tr.reclaimable_blocks(), 2);
        assert!(tr.is_reclaimable(0));
        assert!(tr.is_immediately_freeable(0));
        assert!(!tr.is_active_pinned(0));

        // Nested prefix entry 1 ALSO references block 0 (`prefix_refs = 2, total_refs = 2`)
        // Reclaimable count must NOT double-count block 0!
        tr.inc_prefix(0);
        assert_eq!(tr.reclaimable_blocks(), 2);
        assert!(tr.is_reclaimable(0));
        assert!(!tr.is_immediately_freeable(0));

        // Slot 1 restores prefix entry 0 -> blocks 0 and 1 become active-pinned (`reclaimable = 0`)!
        tr.inc_slot(0);
        tr.inc_slot(1);
        assert_eq!(tr.reclaimable_blocks(), 0);
        assert_eq!(tr.count_active_pinned(&[0, 1]), 2);

        // Eviction selector MUST return None when all prefix entries are active-pinned!
        let entries: [(u64, &[u32]); 2] = [(1, &[0, 1]), (2, &[0])];
        assert_eq!(tr.select_lru_evictable_prefix_idx(2, |i| entries[i]), None);

        // Slot 1 finishes -> blocks 0 and 1 return to reclaimable (`reclaimable = 2`)
        assert!(!tr.dec_slot(0));
        assert!(!tr.dec_slot(1));
        assert_eq!(tr.reclaimable_blocks(), 2);

        // Selector picks entry 0 first because block 1 is immediately freeable (`total_refs == 1`)!
        assert_eq!(tr.select_lru_evictable_prefix_idx(2, |i| entries[i]), Some(0));

        // Evict entry 0: block 1 frees (`true`), block 0 drops to ref=1 (`false`, still reclaimable)
        assert!(!tr.dec_prefix(0));
        assert!(tr.dec_prefix(1));
        assert_eq!(tr.reclaimable_blocks(), 1);
        assert!(tr.is_immediately_freeable(0));

        // Evict entry 1: block 0 frees (`true`), reclaimable drops to 0
        assert!(tr.dec_prefix(0));
        assert_eq!(tr.reclaimable_blocks(), 0);
    }

    #[test]
    fn admission_math_unique_vs_shared_returning_waves() {
        // Unique returning 32K prompt (32768 tok = 512 blks), max_new = 128 (2 blks):
        // already_pinned = 0 -> consumes 512 + 2 = 514 blocks from (free + reclaimable)
        assert_eq!(initial_decode_runway_blocks(32_768, 128), 2);
        assert_eq!(admission_net_blocks(32_768, 128, 0), 514);

        // Shared 32K system prompt already active-pinned by user 1 (511 blks pinned), +100 tok tail:
        // prompt_blks = ceil(32868/64) = 514; net = (514 - 511) + 2 = 5 blocks!
        assert_eq!(admission_net_blocks(32_868, 128, 511), 5);

        // Long max_new=2048 caps initial decode runway at 8 blocks (512 tok)
        assert_eq!(initial_decode_runway_blocks(2000, 2048), 8);
        assert_eq!(admission_net_blocks(2000, 2048, 0), 32 + 8);
    }

    #[test]
    fn preemption_victim_prefers_youngest_lowest_progress_and_never_kills_sole_slot() {
        let sole = [SlotKvInfo {
            sid: 0,
            blocks_held: 512,
            gen_count: 10,
            prefill_idx: 32768,
            prompt_len: 32768,
            admit_seq: 1,
        }];
        assert_eq!(select_preemption_victim(&sole, &[]), None);

        let slots = [
            SlotKvInfo { sid: 0, blocks_held: 512, gen_count: 50, prefill_idx: 32768, prompt_len: 32768, admit_seq: 1 },
            SlotKvInfo { sid: 1, blocks_held: 512, gen_count: 5, prefill_idx: 32768, prompt_len: 32768, admit_seq: 2 },
            SlotKvInfo { sid: 2, blocks_held: 256, gen_count: 0, prefill_idx: 16384, prompt_len: 32768, admit_seq: 3 },
            SlotKvInfo { sid: 3, blocks_held: 0, gen_count: 0, prefill_idx: 0, prompt_len: 32768, admit_seq: 4 },
        ];
        // Skips sid 3 (0 blocks held), picks sid 2 (gen_count=0, youngest with blocks > 0)
        assert_eq!(select_preemption_victim(&slots, &[0, 1]), Some(2));
        // If sid 2 is protected, picks sid 1 (gen_count=5 < 50)
        assert_eq!(select_preemption_victim(&slots, &[2]), Some(1));
        // Even if all slots are protected, falls back to picking sid 2 rather than deadlocking
        assert_eq!(select_preemption_victim(&slots, &[0, 1, 2, 3]), Some(2));
    }
}
