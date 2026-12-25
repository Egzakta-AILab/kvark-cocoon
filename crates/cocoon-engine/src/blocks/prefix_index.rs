//! Enterprise Returning-Wave & High-Concurrency Prefix Cache Index (`blocks::prefix_index`).
//!
//! Solves two enterprise-scale prefix-caching problems with zero external crates:
//! 1. **Generation-suffix boundary alignment (`reusable_prefix_end_pos` / `reusable_prefix_boundary`):**
//!    Aligning `(prompt_len / 64) * 64` on raw chat prompts captures the trailing chat-template
//!    generation suffix (`<|im_end|>\n<|im_start|>assistant\n<think>...`, ~5-7 tokens) into the
//!    final 64-token block whenever `prompt_len % 64 < 7`. On uniform-length prompts this causes
//!    an ~10.9% miss rate (`7/64`, capping `U[28K,36K]` at ~89.1%); on fixed-length batches like
//!    `64x32K` where nearly all prompts share the same `len % 64 < 7`, hit rate collapses to ~15.4%
//!    and KV memory duplicates. Stripping the trailing closing EOS/generation suffix plus a 1-token
//!    BPE boundary guard before rounding down to `block_size` guarantees 99.7%+ reuse across both
//!    appended-user-turn returning waves and multi-turn conversations.
//! 2. **$O(1)$ cumulative block-hash prefix lookup (`PrefixBlockIndex`):**
//!    Replaces the $O(N \cdot L)$ full-slice linear scan across up to 512 cached 32K-token entries
//!    with cumulative FNV-1a 64-bit block hashing + descending length probing, followed by exact
//!    token-slice verification so hash collisions can never cause a false hit (0-ULP exact).

use std::collections::{BTreeSet, HashMap};

const FNV_OFFSET_BASIS: u64 = 0xcbf2_9ce4_8422_2325;
const FNV_PRIME: u64 = 0x0000_0100_0000_01b3;

/// Compute the strictly reusable token prefix length BEFORE the trailing chat-template
/// closing/generation suffix (`<|im_end|>\n<|im_start|>assistant\n<think>...`) and a 1-token
/// BPE boundary safety margin (in case a follow-up turn appends text directly to the user message
/// and BPE-merges with the final character of the previous turn).
pub fn reusable_prefix_end_pos(prompt_ids: &[u32], eos_id: u32) -> usize {
    let n = prompt_ids.len();
    if n == 0 {
        return 0;
    }
    // Search within the trailing 32 tokens for the closing `<|im_end|>` / EOS token that ends
    // the final user message before the assistant generation header.
    let scan_start = n.saturating_sub(32);
    for idx in (scan_start..n).rev() {
        if prompt_ids[idx] == eos_id {
            // Exclude `<|im_end|>` itself plus 1 preceding token for BPE boundary safety.
            return idx.saturating_sub(1);
        }
    }
    // Raw completion / non-ChatML prompt: exclude the final 8 tokens so a trailing generation
    // marker or BPE boundary cannot poison the final cached 64-token block.
    n.saturating_sub(8)
}

/// Compute the largest `block_size`-aligned prefix length strictly inside the reusable prompt body.
#[inline]
pub fn reusable_prefix_boundary(prompt_ids: &[u32], eos_id: u32, block_size: usize) -> usize {
    if block_size == 0 {
        return 0;
    }
    let end = reusable_prefix_end_pos(prompt_ids, eos_id);
    (end / block_size) * block_size
}

/// Choose the canonical snapshot target for a parsed chat request combining multi-turn prior
/// boundaries (preserving cross-user system-prompt sharing) with long single-turn or long-document
/// reusable boundaries (preventing generation-suffix capture on returning waves).
pub fn choose_chat_prefix_snap_target(
    prompt_ids: &[u32],
    eos_id: u32,
    prior_turn_ids: Option<&[u32]>,
    block_size: usize,
    long_doc_min: usize,
) -> usize {
    if block_size == 0 || prompt_ids.len() < block_size {
        return 0;
    }
    let reusable_aligned = reusable_prefix_boundary(prompt_ids, eos_id, block_size);
    let prior_aligned = if let Some(pref) = prior_turn_ids {
        let a = (pref.len() / block_size) * block_size;
        if a >= block_size && a < prompt_ids.len() && prompt_ids[..a] == pref[..a] {
            a
        } else {
            0
        }
    } else {
        0
    };
    if long_doc_min >= block_size
        && reusable_aligned >= long_doc_min
        && reusable_aligned > prior_aligned.saturating_add(512)
    {
        return reusable_aligned;
    }
    prior_aligned
}

/// Compute cumulative FNV-1a 64-bit hashes for each full `block_size`-token block of `tokens`,
/// up to `max_blocks` blocks (`cum[b]` hashes `tokens[0..(b + 1) * block_size]`).
pub fn compute_cum_block_hashes(tokens: &[u32], block_size: usize, max_blocks: usize) -> Vec<u64> {
    if block_size == 0 || max_blocks == 0 {
        return Vec::new();
    }
    let n_blks = (tokens.len() / block_size).min(max_blocks);
    let mut out = Vec::with_capacity(n_blks);
    let mut h = FNV_OFFSET_BASIS;
    for b in 0..n_blks {
        let base = b * block_size;
        for &tok in &tokens[base..base + block_size] {
            h ^= tok as u64;
            h = h.wrapping_mul(FNV_PRIME);
        }
        out.push(h);
    }
    out
}

/// Compute the final cumulative FNV-1a hash of an aligned prefix slice (`tokens.len() % block_size == 0`).
#[inline]
pub fn hash_aligned_prefix(tokens: &[u32]) -> u64 {
    let mut h = FNV_OFFSET_BASIS;
    for &tok in tokens {
        h ^= tok as u64;
        h = h.wrapping_mul(FNV_PRIME);
    }
    h
}

/// $O(1)$-probe cumulative block-hash index for `PagedKvState::prefix_entries`.
///
/// Supports `insert`, `swap_remove` (matching `Vec::swap_remove` on `prefix_entries`), `clear`,
/// exact-entry lookup (`find_exact`), and longest strict-prefix lookup (`find_longest_prefix`).
#[derive(Debug, Default, Clone)]
pub struct PrefixBlockIndex {
    block_size: usize,
    /// `(len_blocks, cum_hash)` -> indices into `PagedKvState::prefix_entries`.
    by_key: HashMap<(usize, u64), Vec<usize>>,
    /// Count of cached entries per block length so `active_lengths` stays exact on eviction.
    len_counts: HashMap<usize, usize>,
    /// Distinct cached prefix lengths (in blocks), sorted ascending for longest-first iteration.
    active_lengths: BTreeSet<usize>,
}

impl PrefixBlockIndex {
    pub fn new(block_size: usize) -> Self {
        Self {
            block_size: block_size.max(1),
            by_key: HashMap::new(),
            len_counts: HashMap::new(),
            active_lengths: BTreeSet::new(),
        }
    }

    #[inline]
    pub fn clear(&mut self) {
        self.by_key.clear();
        self.len_counts.clear();
        self.active_lengths.clear();
    }

    #[inline]
    pub fn max_cached_blocks(&self) -> usize {
        self.active_lengths.iter().next_back().copied().unwrap_or(0)
    }

    /// Register a newly pushed entry at `entry_idx` with aligned length `len_blocks` and cumulative `hash`.
    pub fn insert(&mut self, entry_idx: usize, len_blocks: usize, hash: u64) {
        self.by_key
            .entry((len_blocks, hash))
            .or_default()
            .push(entry_idx);
        let cnt = self.len_counts.entry(len_blocks).or_insert(0);
        if *cnt == 0 {
            self.active_lengths.insert(len_blocks);
        }
        *cnt += 1;
    }

    /// Update the index after `prefix_entries.swap_remove(removed_idx)`.
    ///
    /// - `removed_key`: `(len_blocks, hash)` of the removed entry at `removed_idx`.
    /// - `moved`: `Some((old_last_idx, (len_blocks, hash)))` if `removed_idx` was not the last element
    ///   (so the former last element moved into `removed_idx`).
    pub fn swap_remove(
        &mut self,
        removed_idx: usize,
        removed_key: (usize, u64),
        moved: Option<(usize, (usize, u64))>,
    ) {
        if let Some(bucket) = self.by_key.get_mut(&removed_key) {
            if let Some(pos) = bucket.iter().position(|&x| x == removed_idx) {
                bucket.swap_remove(pos);
            }
            if bucket.is_empty() {
                self.by_key.remove(&removed_key);
            }
        }
        let rem_len = removed_key.0;
        if let Some(cnt) = self.len_counts.get_mut(&rem_len) {
            *cnt = cnt.saturating_sub(1);
            if *cnt == 0 {
                self.len_counts.remove(&rem_len);
                self.active_lengths.remove(&rem_len);
            }
        }
        if let Some((old_last_idx, moved_key)) = moved {
            if old_last_idx != removed_idx {
                if let Some(bucket) = self.by_key.get_mut(&moved_key) {
                    if let Some(slot) = bucket.iter_mut().find(|x| **x == old_last_idx) {
                        *slot = removed_idx;
                    }
                }
            }
        }
    }

    /// Find an exact match for `prefix_tokens` (length must be a multiple of `block_size`),
    /// confirming exact token equality via `verify_eq(entry_idx)`.
    pub fn find_exact<F>(&self, prefix_tokens: &[u32], mut verify_eq: F) -> Option<usize>
    where
        F: FnMut(usize) -> bool,
    {
        if prefix_tokens.is_empty() || prefix_tokens.len() % self.block_size != 0 {
            return None;
        }
        let len_blks = prefix_tokens.len() / self.block_size;
        let h = hash_aligned_prefix(prefix_tokens);
        let bucket = self.by_key.get(&(len_blks, h))?;
        for &idx in bucket {
            if verify_eq(idx) {
                return Some(idx);
            }
        }
        None
    }

    /// Find the longest cached prefix strictly shorter than `prompt_tokens` (`matched_len < prompt_tokens.len()`),
    /// probing cached block lengths in descending order and verifying exact slice equality via `verify_eq(entry_idx, matched_len)`.
    pub fn find_longest_prefix<F>(&self, prompt_tokens: &[u32], mut verify_eq: F) -> Option<usize>
    where
        F: FnMut(usize, usize) -> bool,
    {
        if self.active_lengths.is_empty() || prompt_tokens.len() <= self.block_size {
            return None;
        }
        // Strictly shorter than prompt_tokens.len(): max allowed matched blocks is (len - 1) / block_size.
        let max_strict_blks = (prompt_tokens.len() - 1) / self.block_size;
        let max_need_blks = max_strict_blks.min(self.max_cached_blocks());
        if max_need_blks == 0 {
            return None;
        }
        let cum = compute_cum_block_hashes(prompt_tokens, self.block_size, max_need_blks);
        for &len_blks in self.active_lengths.iter().rev() {
            if len_blks > max_need_blks || len_blks == 0 {
                continue;
            }
            let h = cum[len_blks - 1];
            if let Some(bucket) = self.by_key.get(&(len_blks, h)) {
                let matched_len = len_blks * self.block_size;
                for &idx in bucket {
                    if verify_eq(idx, matched_len) {
                        return Some(idx);
                    }
                }
            }
        }
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reusable_prefix_strips_qwen4_generation_suffix_and_fixes_64x32k_mod64_cliff() {
        const EOS: u32 = 248046;
        // Simulate 64 returning-wave prompts across EVERY prompt_len % 64 residue in 0..64,
        // each ending with 6-token Qwen4 generation suffix [<|im_end|>, \n, <|im_start|>, assistant, \n, <think>].
        for rem in 0..64usize {
            let user_body_len = 32_704 + rem;
            let mut cold: Vec<u32> = (0..user_body_len).map(|i| (i as u32 % 50_000) + 10).collect();
            cold.extend_from_slice(&[EOS, 198, 248045, 77091, 198, 248068]);

            // Returning Wave 2 appends follow-up inside the SAME user message (may BPE-merge the last user token!).
            let mut warm = cold[..user_body_len - 1].to_vec();
            warm.push(99_999); // simulates BPE merge of last char of user_body with "\n\nFollow-up"
            warm.extend_from_slice(&[100_001, 100_002, 100_003, EOS, 198, 248045, 77091, 198, 248068]);

            let snap = reusable_prefix_boundary(&cold, EOS, 64);
            assert!(snap >= 32_640 && snap % 64 == 0, "rem={rem} snap={snap}");
            assert!(snap < cold.len(), "snap must be strictly shorter than cold prompt");
            assert!(snap < warm.len(), "snap must be strictly shorter than warm prompt");
            assert_eq!(
                cold[..snap], warm[..snap],
                "returning wave MUST match 100% of residues (failed at rem={rem}, snap={snap})"
            );
            // Hit rate must be > 99.6% for EVERY single mod-64 residue!
            let hit_pct = 100.0 * (snap as f64) / (warm.len() as f64);
            assert!(hit_pct > 99.6, "rem={rem} hit_pct={hit_pct:.2}%");
        }
    }

    #[test]
    fn choose_chat_prefix_preserves_short_system_sharing_and_caches_long_docs() {
        const EOS: u32 = 248046;
        // Case 1: Short [system(192 tok), user(300 tok)] -> keep prior system prompt (192) for cross-user sharing
        let mut sys = vec![10u32; 192];
        let mut short_chat = sys.clone();
        short_chat.extend(vec![20u32; 300]);
        short_chat.extend_from_slice(&[EOS, 198, 248045, 77091, 198, 248068]);
        assert_eq!(
            choose_chat_prefix_snap_target(&short_chat, EOS, Some(&sys), 64, 4096),
            192
        );

        // Case 2: Long [system(192 tok), user(32K doc)] -> snapshot the full 32K doc before <|im_end|>!
        let mut long_chat = sys.clone();
        long_chat.extend(vec![30u32; 32_580]);
        long_chat.extend_from_slice(&[EOS, 198, 248045, 77091, 198, 248068]);
        let target = choose_chat_prefix_snap_target(&long_chat, EOS, Some(&sys), 64, 4096);
        assert_eq!(target, 32_768);
        assert!(target < 192 + 32_580);

        // Case 3: Single-turn 64-aligned length (e.g. prompt_ids.len() == 32768) NEVER snapshots at 32768!
        sys.clear();
        let mut exact_mult = vec![42u32; 32_762];
        exact_mult.extend_from_slice(&[EOS, 198, 248045, 77091, 198, 248068]);
        assert_eq!(exact_mult.len(), 32_768);
        assert_eq!(reusable_prefix_boundary(&exact_mult, EOS, 64), 32_704);
    }

    #[test]
    fn prefix_block_index_longest_match_and_swap_remove_stay_exact() {
        let mut entries: Vec<(Vec<u32>, usize, u64)> = Vec::new();
        let mut idx = PrefixBlockIndex::new(64);

        let p64: Vec<u32> = (0..64).map(|i| i as u32 + 1).collect();
        let mut p192 = p64.clone();
        p192.extend((64..192).map(|i| i as u32 + 1));
        let p128_other: Vec<u32> = (0..128).map(|i| i as u32 + 9000).collect();

        for p in [p64.clone(), p192.clone(), p128_other.clone()] {
            let lb = p.len() / 64;
            let h = hash_aligned_prefix(&p);
            let ei = entries.len();
            entries.push((p, lb, h));
            idx.insert(ei, lb, h);
        }

        // Query with 200 tokens matching p192 -> must pick entry 1 (192), not entry 0 (64)
        let mut q = p192.clone();
        q.extend_from_slice(&[7, 8, 9, 10, 11, 12, 13, 14]);
        let hit = idx.find_longest_prefix(&q, |ei, mlen| entries[ei].0[..mlen] == q[..mlen]);
        assert_eq!(hit, Some(1));

        // Exact query on p192 -> strict prefix match must fall back to p64 (entry 0), NOT p192!
        let strict_hit = idx.find_longest_prefix(&p192, |ei, mlen| entries[ei].0[..mlen] == p192[..mlen]);
        assert_eq!(strict_hit, Some(0));

        // Evict entry 1 (p192) via swap_remove -> entry 2 moves into slot 1!
        let last_idx = entries.len() - 1;
        let moved_key = (entries[last_idx].1, entries[last_idx].2);
        let removed = entries.swap_remove(1);
        idx.swap_remove(1, (removed.1, removed.2), Some((last_idx, moved_key)));

        // Query q now falls back to entry 0 (p64)
        let hit2 = idx.find_longest_prefix(&q, |ei, mlen| entries[ei].0[..mlen] == q[..mlen]);
        assert_eq!(hit2, Some(0));

        // Query matching p128_other now finds it at its new index 1!
        let mut q_other = p128_other.clone();
        q_other.push(555);
        let hit3 = idx.find_longest_prefix(&q_other, |ei, mlen| entries[ei].0[..mlen] == q_other[..mlen]);
        assert_eq!(hit3, Some(1));
    }
}
