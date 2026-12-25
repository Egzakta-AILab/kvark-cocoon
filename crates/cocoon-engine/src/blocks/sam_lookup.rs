//! Zero-VRAM Online Suffix Automaton (`SamLookup`) Speculative Draft Overlay (`blocks::sam_lookup`).
//!
//! Clean-room Blumer/Ukkonen linear-time online Suffix Automaton over a stream's token history
//! (`[prompt_tokens .. generated_tokens]`). Zero external dependencies, zero VRAM, `< 5 us` per step.
//!
//! Safety & Determinism Contract (Amendment 2 B2):
//! - Proposes candidate continuation tokens ONLY; never touches target logits or sampling distributions.
//! - Every proposed token is verified by the target model's exact token-match verification pass
//!   (greedy or coupled-PRNG sampled), preserving 0-ULP bit-identity with speculation off (`0-DIFF`).
//! - When a genuine suffix match of length `>= min_match_len` exists in prior context (e.g., `file_edit`,
//!   `agentic_swe`, code refactoring, repeated identifiers/JSON keys), skips the ~1 ms GPU drafter pass
//!   entirely while keeping DFlash2's tap KV synchronized on every accepted token.

use std::collections::HashMap;

#[derive(Clone)]
struct SamState {
    len: u32,
    link: i32,
    /// 1-past-end position in `tokens` of the most recent occurrence of this equivalence class.
    last_pos: u32,
    /// 1-past-end position in `tokens` of the second-most-recent (strictly earlier) occurrence.
    prev_pos: u32,
    /// Outgoing transitions for non-root states (typically 1-2 edges in LLM token streams).
    edges: Vec<(u32, u32)>,
}

impl SamState {
    #[inline]
    fn new(len: u32, link: i32, pos: u32) -> Self {
        Self {
            len,
            link,
            last_pos: pos,
            prev_pos: 0,
            edges: Vec::new(),
        }
    }

    #[inline]
    fn get_edge(&self, tok: u32) -> Option<u32> {
        for &(k, v) in &self.edges {
            if k == tok {
                return Some(v);
            }
        }
        None
    }

    #[inline]
    fn set_edge(&mut self, tok: u32, target: u32) {
        for e in &mut self.edges {
            if e.0 == tok {
                e.1 = target;
                return;
            }
        }
        self.edges.push((tok, target));
    }

    #[inline]
    fn record_pos(&mut self, pos: u32) {
        if pos > self.last_pos {
            self.prev_pos = self.last_pos;
            self.last_pos = pos;
        }
    }
}

/// Per-stream online Suffix Automaton over token IDs.
pub struct StreamSam {
    states: Vec<SamState>,
    root_edges: HashMap<u32, u32>,
    tokens: Vec<u32>,
    last: usize,
    max_tokens: usize,
}

impl StreamSam {
    pub fn new(max_tokens: usize) -> Self {
        let mut s = Self {
            states: Vec::with_capacity(256),
            root_edges: HashMap::with_capacity(128),
            tokens: Vec::with_capacity(256),
            last: 0,
            max_tokens: max_tokens.max(1024),
        };
        s.states.push(SamState::new(0, -1, 0));
        s
    }

    pub fn reset(&mut self) {
        self.states.clear();
        self.root_edges.clear();
        self.tokens.clear();
        self.states.push(SamState::new(0, -1, 0));
        self.last = 0;
    }

    #[inline]
    fn get_next(&self, st: usize, tok: u32) -> Option<u32> {
        if st == 0 {
            self.root_edges.get(&tok).copied()
        } else {
            self.states[st].get_edge(tok)
        }
    }

    #[inline]
    fn set_next(&mut self, st: usize, tok: u32, dst: u32) {
        if st == 0 {
            self.root_edges.insert(tok, dst);
        } else {
            self.states[st].set_edge(tok, dst);
        }
    }

    /// Append a single committed token to the stream's SAM in O(1) amortized time.
    pub fn push(&mut self, tok: u32) {
        if self.tokens.len() >= self.max_tokens {
            // Keep bounded RAM on ultra-long streams: keep suffix window cleanly.
            let keep = self.max_tokens / 2;
            let tail: Vec<u32> = self.tokens[self.tokens.len() - keep..].to_vec();
            self.reset();
            for &t in &tail {
                self.push(t);
            }
        }
        self.tokens.push(tok);
        let end_pos = self.tokens.len() as u32;
        let cur = self.states.len();
        let new_len = self.states[self.last].len + 1;
        self.states.push(SamState::new(new_len, 0, end_pos));

        let mut p = self.last as i32;
        while p >= 0 && self.get_next(p as usize, tok).is_none() {
            self.set_next(p as usize, tok, cur as u32);
            p = self.states[p as usize].link;
        }
        if p == -1 {
            self.states[cur].link = 0;
        } else {
            let q = self.get_next(p as usize, tok).unwrap() as usize;
            if self.states[p as usize].len + 1 == self.states[q].len {
                self.states[cur].link = q as i32;
            } else {
                let clone = self.states.len();
                let mut cloned = self.states[q].clone();
                cloned.len = self.states[p as usize].len + 1;
                self.states.push(cloned);
                while p >= 0 && self.get_next(p as usize, tok) == Some(q as u32) {
                    self.set_next(p as usize, tok, clone as u32);
                    p = self.states[p as usize].link;
                }
                self.states[q].link = clone as i32;
                self.states[cur].link = clone as i32;
            }
        }
        self.last = cur;

        // Propagate `end_pos` up a bounded number of suffix links so ancestor states
        // track the most-recent and second-most-recent occurrences in O(1) worst-case time.
        let mut u = self.states[cur].link;
        let mut hops = 0u32;
        while u > 0 && hops < 24 {
            let st = &mut self.states[u as usize];
            st.record_pos(end_pos);
            u = st.link;
            hops += 1;
        }
    }

    pub fn push_slice(&mut self, toks: &[u32]) {
        for &t in toks {
            self.push(t);
        }
    }

    /// Query the longest prior suffix match ending at the current token (`tokens.last()`).
    /// Returns `Some((match_len, draft_tokens))` when `match_len >= min_match_len` and at least
    /// `min_avail` continuation tokens exist right after that earlier occurrence.
    /// `draft_tokens` has length `k` (padded with continuation or last token only if `avail < k`,
    /// never called unless `avail >= min_avail`).
    pub fn propose(&self, k: usize, min_match_len: usize, min_avail: usize) -> Option<(usize, Vec<u32>)> {
        let n = self.tokens.len();
        if n < min_match_len + 2 || k == 0 {
            return None;
        }
        let mut u = self.last as i32;
        while u > 0 {
            let st = &self.states[u as usize];
            if (st.len as usize) < min_match_len {
                break;
            }
            // Prefer `prev_pos` when `last_pos == n` (self-match at end); otherwise `last_pos`.
            let cand_pos = if (st.last_pos as usize) < n {
                st.last_pos as usize
            } else {
                st.prev_pos as usize
            };
            if cand_pos > 0 && cand_pos < n {
                let avail = n - cand_pos;
                // Require at least `min_avail` continuation tokens AND never pad more than 2 trailing
                // slots when `k` is large (prevents a 4-token suffix from hijacking a K=15 neural block).
                let eff_min_avail = min_avail.max(k.saturating_sub(2)).min(k);
                if avail >= eff_min_avail {
                    let take = avail.min(k);
                    let mut out = Vec::with_capacity(k);
                    out.extend_from_slice(&self.tokens[cand_pos..cand_pos + take]);
                    if out.len() < k {
                        let pad = *out.last().unwrap_or(&0);
                        out.resize(k, pad);
                    }
                    return Some((st.len as usize, out));
                }
            }
            u = st.link;
        }
        None
    }

    pub fn len(&self) -> usize {
        self.tokens.len()
    }

    pub fn is_empty(&self) -> bool {
        self.tokens.is_empty()
    }
}

/// Multi-slot manager for per-stream online Suffix Automata.
pub struct SamLookupPool {
    slots: Vec<StreamSam>,
    cooldown: Vec<u32>,
    enabled: bool,
    min_match_len: usize,
    min_avail: usize,
}

impl SamLookupPool {
    pub fn new(max_slots: usize, max_tokens: usize) -> Self {
        let enabled = !matches!(
            std::env::var("COCOON_SAM_DRAFT").ok().as_deref(),
            Some("0") | Some("false") | Some("FALSE")
        );
        // cycle3-r98: Default to deep matches (`min_match_len=8`, `min_avail=6`) so short 4-token
        // JSON/Markdown structural collisions never hijack DFlash2 neural drafting (+31% on Qwen3.8
        // structured: 351 -> 459 tok/s on RTX 5090; fixes 8 GB Laptop structured_tool regression).
        let min_match_len = std::env::var("COCOON_SAM_MIN_LEN")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .unwrap_or(8)
            .clamp(2, 32);
        let min_avail = std::env::var("COCOON_SAM_MIN_AVAIL")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .unwrap_or(6)
            .clamp(1, 15);
        let cap = max_tokens.min(163_840).max(4096);
        let slots = (0..max_slots).map(|_| StreamSam::new(cap)).collect();
        let cooldown = vec![0u32; max_slots];
        Self {
            slots,
            cooldown,
            enabled,
            min_match_len,
            min_avail,
        }
    }

    #[inline]
    pub fn is_enabled(&self) -> bool {
        self.enabled
    }

    pub fn reset_slot(&mut self, sid: usize) {
        if let Some(s) = self.slots.get_mut(sid) {
            s.reset();
        }
        if let Some(c) = self.cooldown.get_mut(sid) {
            *c = 0;
        }
    }

    /// Record the verified acceptance of a SAM-drafted step on `sid`: if SAM produced a short
    /// false match (`accepted < 4`), put that slot on a 16-cycle cooldown so DFlash2 runs
    /// uninterrupted; if it delivered a genuine long copy (`accepted >= 6`), clear cooldown.
    pub fn observe_outcome(&mut self, sid: usize, accepted: usize) {
        if let Some(c) = self.cooldown.get_mut(sid) {
            if accepted < 4 {
                *c = 16;
            } else if accepted >= 6 {
                *c = 0;
            }
        }
    }

    /// Decrement per-slot SAM cooldown after a non-SAM (DFlash2 / off) decode cycle.
    pub fn tick_cooldown(&mut self, sid: usize) {
        if let Some(c) = self.cooldown.get_mut(sid) {
            *c = c.saturating_sub(1);
        }
    }

    pub fn seed_prompt(&mut self, sid: usize, prompt_tokens: &[u32]) {
        if !self.enabled {
            return;
        }
        if let Some(c) = self.cooldown.get_mut(sid) {
            *c = 0;
        }
        if let Some(s) = self.slots.get_mut(sid) {
            s.reset();
            s.push_slice(prompt_tokens);
        }
    }

    pub fn push_token(&mut self, sid: usize, tok: u32) {
        if !self.enabled {
            return;
        }
        if let Some(s) = self.slots.get_mut(sid) {
            s.push(tok);
        }
    }

    pub fn push_tokens(&mut self, sid: usize, toks: &[u32]) {
        if !self.enabled {
            return;
        }
        if let Some(s) = self.slots.get_mut(sid) {
            s.push_slice(toks);
        }
    }

    /// Try to draft a full batch `[k][B]` purely from SAM (`< 5 us`, skips GPU drafter!).
    /// Returns `Some(draft_matrix)` ONLY if EVERY active slot in `sids` has a confident SAM match
    /// (guaranteeing we never degrade any slot in a mixed batch).
    pub fn try_propose_batch(&self, sids: &[usize], k: usize) -> Option<Vec<Vec<u32>>> {
        if !self.enabled || sids.is_empty() || k == 0 {
            return None;
        }
        let b = sids.len();
        let mut per_slot = Vec::with_capacity(b);
        for &sid in sids {
            if self.cooldown.get(sid).copied().unwrap_or(0) > 0 {
                return None;
            }
            let slot = self.slots.get(sid)?;
            let (_mlen, drafts) = slot.propose(k, self.min_match_len, self.min_avail.min(k))?;
            per_slot.push(drafts);
        }
        let mut matrix = vec![vec![0u32; b]; k];
        for bi in 0..b {
            for s in 0..k {
                matrix[s][bi] = per_slot[bi][s];
            }
        }
        Some(matrix)
    }

    /// Quorum variant of `try_propose_batch` for batched decode (`B = 1..=8`):
    /// - For `B <= 2`, requires 100% of active slots to match (identical to `try_propose_batch`).
    /// - For `B >= 3`, triggers when `>= 75%` of active slots match (`hits * 4 >= B * 3`); any
    ///   non-matching slot drafts `[last_tokens[bi]; k]` (verified 100% bit-exact, zero output change).
    pub fn try_propose_batch_quorum(
        &self,
        sids: &[usize],
        last_tokens: &[u32],
        k: usize,
    ) -> Option<Vec<Vec<u32>>> {
        if !self.enabled || sids.is_empty() || sids.len() != last_tokens.len() || k == 0 {
            return None;
        }
        let b = sids.len();
        if b <= 2 {
            return self.try_propose_batch(sids, k);
        }
        let mut per_slot: Vec<Option<Vec<u32>>> = Vec::with_capacity(b);
        let mut hits = 0usize;
        for &sid in sids {
            let prop = if self.cooldown.get(sid).copied().unwrap_or(0) > 0 {
                None
            } else {
                self.slots
                    .get(sid)
                    .and_then(|slot| slot.propose(k, self.min_match_len, self.min_avail.min(k)))
                    .map(|(_mlen, d)| d)
            };
            if prop.is_some() {
                hits += 1;
            }
            per_slot.push(prop);
        }
        if hits * 4 < b * 3 {
            return None;
        }
        let mut matrix = vec![vec![0u32; b]; k];
        for bi in 0..b {
            if let Some(ref d) = per_slot[bi] {
                for s in 0..k {
                    matrix[s][bi] = d[s];
                }
            } else {
                let fb = last_tokens[bi];
                for s in 0..k {
                    matrix[s][bi] = fb;
                }
            }
        }
        Some(matrix)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sam_lookup_finds_exact_code_continuation_and_ignores_short_noise() {
        let mut sam = StreamSam::new(4096);
        // Prompt contains a function definition
        let prompt: Vec<u32> = vec![10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 110, 120, 130];
        sam.push_slice(&prompt);
        // Model starts repeating a refactored prefix `[20, 30, 40, 50]`
        sam.push_slice(&[999, 998, 20, 30, 40, 50]);
        let (mlen, drafts) = sam.propose(7, 4, 4).expect("must match 4-token suffix");
        assert!(mlen >= 4);
        assert_eq!(drafts, vec![60, 70, 80, 90, 100, 110, 120]);

        // Unseen tokens produce no match
        sam.push_slice(&[701, 702, 703, 704]);
        assert!(sam.propose(7, 4, 4).is_none());
    }

    #[test]
    fn sam_lookup_prefers_most_recent_occurrence() {
        let mut sam = StreamSam::new(4096);
        // Earlier occurrence followed by [101, 102, 103, 104, 105]
        sam.push_slice(&[1, 2, 3, 4, 101, 102, 103, 104, 105]);
        // Newer occurrence followed by [201, 202, 203, 204, 205]
        sam.push_slice(&[55, 1, 2, 3, 4, 201, 202, 203, 204, 205]);
        // Now generate `[1, 2, 3, 4]` again
        sam.push_slice(&[77, 1, 2, 3, 4]);
        let (_mlen, drafts) = sam.propose(5, 4, 4).expect("must match");
        assert_eq!(drafts, vec![201, 202, 203, 204, 205]);
    }

    #[test]
    fn sam_quorum_triggers_at_75pct_for_b4_and_b8() {
        let mut pool = SamLookupPool::new(4, 4096);
        // 8-token repeated prefix `[10..=80]` followed by 6 continuation tokens `[90..=140]`
        let base: Vec<u32> = vec![
            10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 110, 120, 130, 140, 999,
            10, 20, 30, 40, 50, 60, 70, 80,
        ];
        for sid in 0..3 {
            pool.push_tokens(sid, &base);
        }
        pool.push_tokens(3, &[701, 702, 703, 704, 705]);
        let dm = pool
            .try_propose_batch_quorum(&[0, 1, 2, 3], &[80, 80, 80, 705], 3)
            .expect("3/4 = 75% quorum must trigger");
        assert_eq!(dm.len(), 3);
        assert_eq!(dm[0], vec![90, 90, 90, 705]);
        assert_eq!(dm[1], vec![100, 100, 100, 705]);
        assert_eq!(dm[2], vec![110, 110, 110, 705]);
        // Only 2/4 = 50% must not trigger
        pool.reset_slot(2);
        pool.push_tokens(2, &[801, 802, 803, 804]);
        assert!(pool.try_propose_batch_quorum(&[0, 1, 2, 3], &[80, 80, 804, 705], 3).is_none());
    }

    #[test]
    fn sam_cooldown_blocks_repeated_json_hijacks() {
        let mut pool = SamLookupPool::new(2, 4096);
        let base: Vec<u32> = vec![
            10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 110, 120, 130, 140, 150, 999,
            10, 20, 30, 40, 50, 60, 70, 80,
        ];
        pool.push_tokens(0, &base);
        assert!(pool.try_propose_batch(&[0], 7).is_some());
        // False match accepting only 1 token triggers 16-step cooldown
        pool.observe_outcome(0, 1);
        assert!(pool.try_propose_batch(&[0], 7).is_none());
        for _ in 0..15 {
            pool.tick_cooldown(0);
            assert!(pool.try_propose_batch(&[0], 7).is_none());
        }
        pool.tick_cooldown(0);
        assert!(pool.try_propose_batch(&[0], 7).is_some());
    }
}
