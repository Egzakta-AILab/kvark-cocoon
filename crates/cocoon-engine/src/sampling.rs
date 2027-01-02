//! Deterministic Batch-Invariant Sampling (`temperature`, `top_p`, `top_k`, `seed`)
//! and Exact OpenAI-Compatible `logprobs` / `top_logprobs`.
//!
//! Guarantees `0.0%` Rashomon drift across `B=1..=8`:
//! - Candidate ties are broken strictly by `(logit.total_cmp DESC, token_id ASC)`.
//! - Per-request `SplitMix64(seed, step_idx)` RNG depends ONLY on the request's own seed
//!   and decode step index, never on batch composition, slot ID, or arrival timing.
//! - Logprobs are ALWAYS exact natural log-probabilities at `T = 1.0` (`logit - log_sum_exp`)
//!   over the full vocabulary (`V = 248,320`), matching OpenAI and vLLM specifications.

/// Sampling & logprob request configuration for one sequence.
#[derive(Debug, Clone, Copy)]
pub struct SampleSpec {
    /// Sampling temperature (`<= 0.0` => exact deterministic greedy argmax).
    pub temperature: f32,
    /// Nucleus sampling cumulative probability mass (`(0.0, 1.0]`, `>= 1.0` disables).
    pub top_p: f32,
    /// Top-k cutoff (`0` disables).
    pub top_k: usize,
    /// Min-p threshold relative to the top token probability (`0.0` disables; `(0.0, 1.0]`).
    pub min_p: f32,
    /// OpenAI presence penalty subtracted once per previously emitted token (`0.0` disables).
    pub presence_penalty: f32,
    /// OpenAI frequency penalty subtracted per occurrence of previously emitted tokens (`0.0` disables).
    pub frequency_penalty: f32,
    /// Repetition penalty (`1.0` disables; `> 1.0` discourages repeats).
    pub repetition_penalty: f32,
    /// Per-request deterministic PRNG seed.
    pub seed: u64,
    /// Return selected token's exact logprob (`logprobs: true`).
    pub want_logprobs: bool,
    /// Number of top alternative token logprobs to return (`0..=20`, OpenAI `top_logprobs`).
    pub top_logprobs: usize,
    /// Optional registered [`LogitConstraintGuard`] handle (`0` = none) carrying `logit_bias`,
    /// per-sequence emitted token counts, and/or [`cocoon_grammar::JsonGrammarState`].
    pub logit_proc_id: u64,
}

impl Default for SampleSpec {
    fn default() -> Self {
        Self {
            temperature: 0.0,
            top_p: 1.0,
            top_k: 0,
            min_p: 0.0,
            presence_penalty: 0.0,
            frequency_penalty: 0.0,
            repetition_penalty: 1.0,
            seed: 42,
            want_logprobs: false,
            top_logprobs: 0,
            logit_proc_id: 0,
        }
    }
}

impl SampleSpec {
    /// True when per-sequence logit transforms (`logit_bias`, penalties, or `response_format`
    /// JSON/JSON-Schema grammar masking) require full-row logit processing.
    #[inline]
    pub fn has_logit_transforms(&self) -> bool {
        self.logit_proc_id != 0
            || self.presence_penalty != 0.0
            || self.frequency_penalty != 0.0
            || (self.repetition_penalty - 1.0).abs() > 1e-6
    }

    /// True when the GPU must run `q4_logits_lse_filter_f32` (sampling, logprobs, or logit transforms).
    /// When false (`temperature <= 0 && !want_logprobs && top_logprobs == 0 && !has_logit_transforms()`),
    /// engines stay on the zero-overhead pure-argmax fast path!
    #[inline]
    pub fn needs_lse(&self) -> bool {
        self.temperature > 0.0
            || self.want_logprobs
            || self.top_logprobs > 0
            || self.has_logit_transforms()
    }

    /// Logit margin below `max_logit` to keep in the GPU candidate filter kernel.
    #[inline]
    pub fn filter_delta(&self) -> f32 {
        if self.temperature <= 0.0 && self.top_logprobs == 0 {
            // Greedy with logprobs=true, top_logprobs=0 needs only max_logit + sum_exp_t1.
            return -1.0;
        }
        let t = if self.temperature > 0.0 {
            self.temperature
        } else {
            1.0
        };
        if self.temperature <= 0.0 || self.top_k > 0 {
            // Need only top max(top_k, top_logprobs) candidates; tight initial window avoids overflow.
            (4.0 * t).clamp(3.0, 6.0)
        } else {
            (9.0 * t).clamp(6.0, 14.0)
        }
    }
}

/// Output of one sampled decode step for one sequence.
#[derive(Debug, Clone)]
pub struct SampledToken {
    pub token_id: u32,
    /// Exact natural log-probability `log P(token_id)` at `T = 1.0` (when `want_logprobs`).
    pub logprob: Option<f32>,
    /// Up to `top_logprobs` `(token_id, logprob)` entries sorted descending by logprob.
    pub top_logprobs: Vec<(u32, f32)>,
}

/// Trajectory fidelity probe snapshot at one forced-decode position (Amendment 8 A3.3).
#[derive(Debug, Clone)]
pub struct TrajectoryProbePoint {
    pub step: usize,
    pub top1_id: u32,
    pub top20: Vec<(u32, f32)>,
    pub probe_logprobs: Vec<(u32, f32)>,
}

/// Controller Note (2026-12-14, Item 3): Per-prompt autoregressive generation result with
/// streaming SHA-256 over the full-vocabulary raw `f32` logits vector at every emitted position.
#[derive(Debug, Clone)]
pub struct GenLogitsShaResult {
    pub token_ids: Vec<u32>,
    pub positions_hashed: usize,
    pub logits_sha256: String,
    pub pos_logits_sha256: Vec<String>,
}

/// Compute SHA-256 digest of a raw IEEE-754 little-endian `f32` logits slice.
#[inline]
pub fn sha256_f32_logits(logits: &[f32]) -> [u8; 32] {
    #[cfg(target_endian = "little")]
    {
        let bytes = unsafe { std::slice::from_raw_parts(logits.as_ptr() as *const u8, logits.len() * 4) };
        cocoon_format::crypto::sha256(bytes)
    }
    #[cfg(not(target_endian = "little"))]
    {
        let mut h = cocoon_format::crypto::Sha256::new();
        for &v in logits {
            h.update(&v.to_le_bytes());
        }
        h.finalize()
    }
}

/// Compute exact full-vocab `f64` `log_softmax`, top-20 `(token_id, logprob)`, and exact
/// log-probabilities for requested `probe_ids` (e.g. `</think>`, `<|im_end|>`, `<|endoftext|>`).
pub fn summarize_logits_probe(
    logits: &[f32],
    step: usize,
    probe_ids: &[u32],
) -> TrajectoryProbePoint {
    let mut max_l = f32::NEG_INFINITY;
    let mut best_id = 0u32;
    for (i, &v) in logits.iter().enumerate() {
        if v.is_finite() && v > max_l {
            max_l = v;
            best_id = i as u32;
        }
    }
    let mx = max_l as f64;
    let mut sum_exp = 0.0f64;
    for &v in logits {
        if v.is_finite() {
            sum_exp += (v as f64 - mx).exp();
        }
    }
    let log_z = mx + sum_exp.max(1e-300).ln();

    // Maintain exact top-20 with deterministic (logit DESC, tid ASC) ordering
    let mut top: Vec<(f32, u32)> = Vec::with_capacity(21);
    for (i, &v) in logits.iter().enumerate() {
        if !v.is_finite() {
            continue;
        }
        let tid = i as u32;
        if top.len() < 20 || v > top[19].0 || (v == top[19].0 && tid < top[19].1) {
            let pos = top
                .binary_search_by(|a| v.total_cmp(&a.0).then(a.1.cmp(&tid)))
                .unwrap_or_else(|p| p);
            top.insert(pos, (v, tid));
            if top.len() > 20 {
                top.pop();
            }
        }
    }
    let top20: Vec<(u32, f32)> = top
        .iter()
        .map(|&(l, tid)| (tid, (l as f64 - log_z) as f32))
        .collect();
    let probe_logprobs: Vec<(u32, f32)> = probe_ids
        .iter()
        .map(|&pid| {
            let lp = logits
                .get(pid as usize)
                .copied()
                .filter(|v| v.is_finite())
                .map(|l| (l as f64 - log_z) as f32)
                .unwrap_or(f32::NEG_INFINITY);
            (pid, lp)
        })
        .collect();
    TrajectoryProbePoint {
        step,
        top1_id: top.first().map(|x| x.1).unwrap_or(best_id),
        top20,
        probe_logprobs,
    }
}

impl SampledToken {
    #[inline]
    pub fn greedy_only(token_id: u32) -> Self {
        Self {
            token_id,
            logprob: None,
            top_logprobs: Vec::new(),
        }
    }
}

#[inline]
pub fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}

/// Deterministic uniform sample in `[0.0, 1.0)` with full 53-bit IEEE-754 precision.
#[inline]
pub fn deterministic_u01(seed: u64, step_idx: u64) -> f64 {
    let step_mix = splitmix64(step_idx.wrapping_mul(0xD6E8_FEB8_6659_FD93).wrapping_add(1));
    let h = splitmix64(seed ^ step_mix);
    ((h >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
}

/// Derive a deterministic per-choice seed for OpenAI `n > 1` completions.
/// Choice `0` preserves `base_seed` verbatim so `n = 1` and choice `0` of `n > 1` are bit-identical.
#[inline]
pub fn derive_choice_seed(base_seed: u64, choice_idx: usize) -> u64 {
    if choice_idx == 0 {
        base_seed
    } else {
        let mix = (choice_idx as u64)
            .wrapping_mul(0x9E37_79B9_7F4A_7C15)
            .wrapping_add(0xBF58_476D_1CE4_E5B9);
        splitmix64(base_seed ^ mix)
    }
}

/// Per-sequence deterministic logit constraints (`logit_bias`, emitted token counts for penalties,
/// and optional `response_format` JSON / JSON-Schema DFA grammar).
#[derive(Debug, Clone, Default)]
pub struct SequenceLogitConstraints {
    pub logit_bias: Vec<(u32, f32)>,
    pub seen_counts: std::collections::HashMap<u32, u32>,
    pub grammar: Option<cocoon_grammar::JsonGrammarState>,
}

impl SequenceLogitConstraints {
    pub fn new(
        mut logit_bias: Vec<(u32, f32)>,
        prompt_tokens_for_rep: Option<&[u32]>,
        grammar: Option<cocoon_grammar::JsonGrammarState>,
    ) -> Self {
        logit_bias.sort_unstable_by_key(|&(tid, _)| tid);
        let mut seen_counts = std::collections::HashMap::new();
        if let Some(ptoks) = prompt_tokens_for_rep {
            for &t in ptoks {
                *seen_counts.entry(t).or_insert(0) += 1;
            }
        }
        Self {
            logit_bias,
            seen_counts,
            grammar,
        }
    }

    /// Record one emitted token into `seen_counts` and advance any active JSON grammar state.
    pub fn record_emitted(&mut self, token_id: u32) {
        *self.seen_counts.entry(token_id).or_insert(0) += 1;
        if let Some(ref mut g) = self.grammar {
            g.advance_token(token_id);
        }
    }
}

/// Apply per-sequence penalties, `logit_bias`, and JSON/JSON-Schema grammar mask in canonical
/// order (`repetition_penalty -> presence/frequency_penalty -> logit_bias -> grammar mask`).
/// 100% row-independent (`B=1 == B=N` exact `0-ULP` batch invariance).
pub fn apply_logit_constraints(
    logits: &mut [f32],
    spec: SampleSpec,
    c: &SequenceLogitConstraints,
) {
    let rp = spec.repetition_penalty;
    let has_rp = rp.is_finite() && rp > 0.0 && (rp - 1.0).abs() > 1e-6;
    let pp = spec.presence_penalty;
    let fp = spec.frequency_penalty;
    let has_pf = (pp.is_finite() && pp != 0.0) || (fp.is_finite() && fp != 0.0);
    if has_rp || has_pf {
        for (&tid, &cnt) in &c.seen_counts {
            if cnt == 0 {
                continue;
            }
            if let Some(slot) = logits.get_mut(tid as usize) {
                if slot.is_finite() {
                    if has_rp {
                        if *slot > 0.0 {
                            *slot /= rp;
                        } else {
                            *slot *= rp;
                        }
                    }
                    if has_pf {
                        *slot -= pp + fp * (cnt as f32);
                    }
                }
            }
        }
    }
    for &(tid, bias) in &c.logit_bias {
        if bias.is_finite() {
            if let Some(slot) = logits.get_mut(tid as usize) {
                if slot.is_finite() {
                    *slot += bias;
                }
            }
        }
    }
    if let Some(ref g) = c.grammar {
        g.apply_logit_mask(logits);
    }
}

static NEXT_LOGIT_PROC_ID: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);
static LOGIT_PROC_REGISTRY: std::sync::OnceLock<
    std::sync::Mutex<std::collections::HashMap<u64, SequenceLogitConstraints>>,
> = std::sync::OnceLock::new();

fn logit_proc_registry(
) -> &'static std::sync::Mutex<std::collections::HashMap<u64, SequenceLogitConstraints>> {
    LOGIT_PROC_REGISTRY.get_or_init(|| std::sync::Mutex::new(std::collections::HashMap::new()))
}

/// RAII handle owning one [`SequenceLogitConstraints`] slot in the global constraint registry.
/// Unregisters automatically on drop so disconnected or failed requests never leak memory.
#[derive(Debug)]
pub struct LogitConstraintGuard {
    id: u64,
}

impl LogitConstraintGuard {
    pub fn register(constraints: SequenceLogitConstraints) -> Self {
        let id = NEXT_LOGIT_PROC_ID.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let mut reg = logit_proc_registry().lock().unwrap_or_else(|e| e.into_inner());
        reg.insert(id, constraints);
        Self { id }
    }

    #[inline]
    pub fn id(&self) -> u64 {
        self.id
    }
}

impl Drop for LogitConstraintGuard {
    fn drop(&mut self) {
        if self.id != 0 {
            let mut reg = logit_proc_registry().lock().unwrap_or_else(|e| e.into_inner());
            reg.remove(&self.id);
        }
    }
}

fn apply_registered_constraints(id: u64, spec: SampleSpec, logits: &mut [f32]) {
    if id == 0 {
        return;
    }
    let reg = logit_proc_registry().lock().unwrap_or_else(|e| e.into_inner());
    if let Some(c) = reg.get(&id) {
        apply_logit_constraints(logits, spec, c);
    }
}

fn record_registered_emitted_token(id: u64, token_id: u32) {
    if id == 0 {
        return;
    }
    let mut reg = logit_proc_registry().lock().unwrap_or_else(|e| e.into_inner());
    if let Some(c) = reg.get_mut(&id) {
        c.record_emitted(token_id);
    }
}

/// Sample one token and compute exact `T=1.0` logprobs from pre-filtered GPU candidates +
/// exact full-vocab `max_logit`, `sum_exp_t1`, and `sum_exp_t`.
///
/// Returns `None` if candidates are insufficient (caller should fall back to `sample_from_full_logits`).
pub fn sample_from_candidates(
    max_logit: f32,
    sum_exp_t1: f64,
    sum_exp_t: f64,
    mut cands: Vec<(f32, u32)>,
    spec: SampleSpec,
    step_idx: u64,
) -> Option<SampledToken> {
    let want_top = if spec.want_logprobs {
        spec.top_logprobs.min(20)
    } else {
        0
    };
    let min_needed = want_top.max(1);
    if cands.len() < min_needed {
        return None;
    }

    // Strict deterministic sort: descending logit, ascending token ID tie-break.
    cands.sort_unstable_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));

    let log_z_t1 = (max_logit as f64) + sum_exp_t1.max(1e-30).ln();

    // Build OpenAI top_logprobs (exact T=1.0 log-probs over full vocabulary!)
    let top_lps: Vec<(u32, f32)> = if want_top > 0 {
        cands
            .iter()
            .take(want_top)
            .map(|&(l, tid)| (tid, (l as f64 - log_z_t1) as f32))
            .collect()
    } else {
        Vec::new()
    };

    // Greedy fast path (with optional exact logprobs)
    if spec.temperature <= 0.0 {
        let (best_l, best_tid) = cands[0];
        let lp = if spec.want_logprobs {
            Some((best_l as f64 - log_z_t1) as f32)
        } else {
            None
        };
        return Some(SampledToken {
            token_id: best_tid,
            logprob: lp,
            top_logprobs: top_lps,
        });
    }

    // Stochastic sampling: apply top_k -> temperature softmax -> top_p nucleus -> SplitMix64 draw
    let k_lim = if spec.top_k > 0 {
        spec.top_k.min(cands.len())
    } else {
        cands.len()
    };
    if spec.top_k > 0 && cands.len() < spec.top_k {
        // Need full row to guarantee exact top_k if fewer candidates passed threshold
        return None;
    }
    let slice = &cands[..k_lim];

    let inv_t = 1.0f64 / (spec.temperature as f64).max(1e-6);
    let mx = max_logit as f64;
    let mut weights: Vec<(f64, u32, f32)> = Vec::with_capacity(slice.len());
    let mut sum_w = 0.0f64;
    for &(l, tid) in slice {
        let w = ((l as f64 - mx) * inv_t).exp();
        sum_w += w;
        weights.push((w, tid, l));
    }

    // If top_p < 1.0 and candidate tail didn't even cover top_p of the full-vocab mass,
    // request full-row fallback so nucleus truncation is 100% exact.
    let denom_full = sum_exp_t.max(sum_w);
    if spec.top_k == 0 && spec.top_p < 1.0 && (sum_w / denom_full) < (spec.top_p as f64) {
        return None;
    }

    // Min-p filtering: keep tokens with p_i >= min_p * p_max (equiv. w_i >= min_p * w_max).
    let mut min_p_len = weights.len();
    if spec.min_p > 0.0 && spec.min_p <= 1.0 && !weights.is_empty() {
        let w_thresh = (spec.min_p as f64) * weights[0].0;
        // If the smallest retained candidate is still above w_thresh and top_k == 0,
        // the GPU filter window may have cut off valid min_p tokens -> fall back to full row.
        if spec.top_k == 0 && weights.last().is_some_and(|last| last.0 >= w_thresh) && sum_w < denom_full * 0.999999 {
            return None;
        }
        min_p_len = weights.iter().take_while(|&&(w, _, _)| w >= w_thresh).count().max(1);
    }
    let active_weights = &weights[..min_p_len];
    let active_sum_w: f64 = if min_p_len == weights.len() {
        sum_w
    } else {
        active_weights.iter().map(|&(w, _, _)| w).sum()
    };

    // Nucleus (top_p) truncation over sorted probabilities
    let mut keep_n = active_weights.len();
    let mut keep_sum = active_sum_w;
    if spec.top_p > 0.0 && spec.top_p < 1.0 {
        let base_denom = if spec.top_k > 0 || min_p_len < weights.len() {
            active_sum_w
        } else {
            denom_full
        };
        let target = (spec.top_p as f64) * base_denom;
        let mut cum = 0.0f64;
        keep_n = 0;
        for &(w, _, _) in active_weights {
            cum += w;
            keep_n += 1;
            if cum >= target {
                break;
            }
        }
        keep_n = keep_n.max(1);
        keep_sum = cum;
    }

    let u = deterministic_u01(spec.seed, step_idx) * keep_sum;
    let mut acc = 0.0f64;
    let mut chosen_tid = active_weights[0].1;
    let mut chosen_logit = active_weights[0].2;
    for &(w, tid, l) in &active_weights[..keep_n] {
        acc += w;
        chosen_tid = tid;
        chosen_logit = l;
        if acc >= u {
            break;
        }
    }

    let lp = if spec.want_logprobs {
        Some((chosen_logit as f64 - log_z_t1) as f32)
    } else {
        None
    };
    Some(SampledToken {
        token_id: chosen_tid,
        logprob: lp,
        top_logprobs: top_lps,
    })
}

/// Exact full-vocabulary fallback sampler when GPU candidate buffer overflows or is too narrow.
pub fn sample_from_full_logits(
    logits: &[f32],
    spec: SampleSpec,
    step_idx: u64,
) -> SampledToken {
    sample_from_full_logits_with_lse(logits, spec, step_idx, None)
}

/// Full-vocabulary fallback sampler that preserves a precomputed GPU `sum_exp_t1` when supplied,
/// keeping `logprob` bit-identical across `top_logprobs = 0`, candidate-filtered, and fallback paths.
pub fn sample_from_full_logits_with_lse(
    logits: &[f32],
    spec: SampleSpec,
    step_idx: u64,
    precomputed_sum_t1: Option<f64>,
) -> SampledToken {
    if logits.is_empty() {
        return SampledToken::greedy_only(0);
    }
    let mut max_logit = f32::NEG_INFINITY;
    let mut best_tid = 0u32;
    for (i, &v) in logits.iter().enumerate() {
        if v.is_finite() && v > max_logit {
            max_logit = v;
            best_tid = i as u32;
        }
    }
    let mx = max_logit as f64;
    let sum_t1 = match precomputed_sum_t1 {
        Some(s) if s.is_finite() && s > 0.0 => s,
        _ => {
            let mut s = 0.0f64;
            for &v in logits {
                if v.is_finite() {
                    s += (v as f64 - mx).exp();
                }
            }
            s
        }
    };
    let log_z_t1 = mx + sum_t1.max(1e-30).ln();

    let want_top = if spec.want_logprobs {
        spec.top_logprobs.min(20)
    } else {
        0
    };

    if spec.temperature <= 0.0 {
        let mut top_lps = Vec::new();
        if want_top > 0 {
            let mut pairs: Vec<(f32, u32)> = logits
                .iter()
                .enumerate()
                .filter(|(_, &v)| v.is_finite())
                .map(|(i, &v)| (v, i as u32))
                .collect();
            let k = want_top.min(pairs.len());
            if k > 0 {
                pairs.select_nth_unstable_by(k - 1, |a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
                let top = &mut pairs[..k];
                top.sort_unstable_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
                top_lps = top
                    .iter()
                    .map(|&(l, tid)| (tid, (l as f64 - log_z_t1) as f32))
                    .collect();
            }
        }
        let lp = if spec.want_logprobs {
            Some((max_logit as f64 - log_z_t1) as f32)
        } else {
            None
        };
        return SampledToken {
            token_id: best_tid,
            logprob: lp,
            top_logprobs: top_lps,
        };
    }

    let mut pairs: Vec<(f32, u32)> = logits
        .iter()
        .enumerate()
        .filter(|(_, &v)| v.is_finite())
        .map(|(i, &v)| (v, i as u32))
        .collect();
    let k_lim = if spec.top_k > 0 {
        spec.top_k.min(pairs.len())
    } else {
        pairs.len()
    };
    let need_prefix = if spec.top_k > 0 {
        k_lim.max(want_top).min(pairs.len())
    } else {
        pairs.len()
    };
    if need_prefix > 0 && need_prefix < pairs.len() {
        pairs.select_nth_unstable_by(need_prefix - 1, |a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
        pairs[..need_prefix].sort_unstable_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
    } else {
        pairs.sort_unstable_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
    }

    let top_lps: Vec<(u32, f32)> = if want_top > 0 {
        pairs
            .iter()
            .take(want_top)
            .map(|&(l, tid)| (tid, (l as f64 - log_z_t1) as f32))
            .collect()
    } else {
        Vec::new()
    };

    let slice = &pairs[..k_lim];
    let inv_t = 1.0f64 / (spec.temperature as f64).max(1e-6);
    let mut weights: Vec<(f64, u32, f32)> = Vec::with_capacity(slice.len());
    let mut sum_w = 0.0f64;
    for &(l, tid) in slice {
        let w = ((l as f64 - mx) * inv_t).exp();
        sum_w += w;
        weights.push((w, tid, l));
    }
    if weights.is_empty() {
        return SampledToken::greedy_only(best_tid);
    }

    // Min-p filtering: keep tokens with p_i >= min_p * p_max.
    let mut min_p_len = weights.len();
    if spec.min_p > 0.0 && spec.min_p <= 1.0 {
        let w_thresh = (spec.min_p as f64) * weights[0].0;
        min_p_len = weights.iter().take_while(|&&(w, _, _)| w >= w_thresh).count().max(1);
    }
    let active_weights = &weights[..min_p_len];
    let active_sum_w: f64 = if min_p_len == weights.len() {
        sum_w
    } else {
        active_weights.iter().map(|&(w, _, _)| w).sum()
    };

    let mut keep_n = active_weights.len();
    let mut keep_sum = active_sum_w;
    if spec.top_p > 0.0 && spec.top_p < 1.0 {
        let target = (spec.top_p as f64) * active_sum_w;
        let mut cum = 0.0f64;
        keep_n = 0;
        for &(w, _, _) in active_weights {
            cum += w;
            keep_n += 1;
            if cum >= target {
                break;
            }
        }
        keep_n = keep_n.max(1);
        keep_sum = cum;
    }

    let u = deterministic_u01(spec.seed, step_idx) * keep_sum;
    let mut acc = 0.0f64;
    let mut chosen_tid = active_weights[0].1;
    let mut chosen_logit = active_weights[0].2;
    for &(w, tid, l) in &active_weights[..keep_n] {
        acc += w;
        chosen_tid = tid;
        chosen_logit = l;
        if acc >= u {
            break;
        }
    }
    let lp = if spec.want_logprobs {
        Some((chosen_logit as f64 - log_z_t1) as f32)
    } else {
        None
    };
    SampledToken {
        token_id: chosen_tid,
        logprob: lp,
        top_logprobs: top_lps,
    }
}

use cocoon_core::BackendError;
use cocoon_nv::driver::{CuDevicePtr, CuStream, PinnedHostBuf};
use cocoon_nv::CocoonNvBackend;

/// Reusable GPU-side LogSumExp + top-candidate buffer set (`~262 KB` at `max_b = 8`).
/// Runs right AFTER `q4_argmax_part64` (including after CUDA Graph replay!) with ZERO
/// overhead when `specs` are all greedy without logprobs.
pub struct GpuLogitsSampler {
    d_inv_temps: CuDevicePtr,
    d_thresh: CuDevicePtr,
    d_lse_t1: CuDevicePtr,
    d_lse_t: CuDevicePtr,
    d_cand_vals: CuDevicePtr,
    d_cand_idxs: CuDevicePtr,
    d_cand_cnt: CuDevicePtr,
    h_am_pinned: PinnedHostBuf,
    h_lse_in_pinned: PinnedHostBuf,
    h_lse_hdr_pinned: PinnedHostBuf,
    h_lse_cands_pinned: PinnedHostBuf,
    max_b: usize,
}

impl GpuLogitsSampler {
    pub fn alloc(nv: &CocoonNvBackend, max_b: usize) -> Result<Self, BackendError> {
        let mb = max_b.max(1);
        Ok(Self {
            d_inv_temps: nv.drv.alloc(mb * 4)?,
            d_thresh: nv.drv.alloc(mb * 4)?,
            d_lse_t1: nv.drv.alloc(mb * 64 * 4)?,
            d_lse_t: nv.drv.alloc(mb * 64 * 4)?,
            d_cand_vals: nv.drv.alloc(mb * 64 * 64 * 4)?,
            d_cand_idxs: nv.drv.alloc(mb * 64 * 64 * 4)?,
            d_cand_cnt: nv.drv.alloc(mb * 64 * 4)?,
            h_am_pinned: nv.drv.alloc_pinned_host(mb * 64 * 8)?,
            h_lse_in_pinned: nv.drv.alloc_pinned_host(mb * 8)?,
            h_lse_hdr_pinned: nv.drv.alloc_pinned_host(mb * 64 * 4 * 5)?,
            h_lse_cands_pinned: nv.drv.alloc_pinned_host(mb * 64 * 64 * 8)?,
            max_b: mb,
        })
    }

    pub fn free(&self, nv: &CocoonNvBackend) {
        for p in [
            self.d_inv_temps,
            self.d_thresh,
            self.d_lse_t1,
            self.d_lse_t,
            self.d_cand_vals,
            self.d_cand_idxs,
            self.d_cand_cnt,
        ] {
            if p != 0 {
                nv.drv.free(p);
            }
        }
    }

    #[inline]
    pub fn max_b(&self) -> usize {
        self.max_b
    }

    /// Zero-alloc pinned async argmax readback for `b` rows (`1..=max_b`), breaking ties by
    /// ascending token ID.
    pub fn download_argmax(
        &mut self,
        nv: &CocoonNvBackend,
        stream: CuStream,
        d_am_vals: CuDevicePtr,
        d_am_idxs: CuDevicePtr,
        b: usize,
    ) -> Result<Vec<u32>, BackendError> {
        debug_assert!(b >= 1 && b <= self.max_b);
        let n_el = b * 64;
        let bytes = n_el * 4;
        let base = self.h_am_pinned.as_mut_ptr() as *mut u8;
        // SAFETY: h_am_pinned has capacity max_b * 64 * 8 >= 2 * bytes; synced before read.
        unsafe {
            nv.drv.download_async_raw(base as *mut std::ffi::c_void, d_am_vals, bytes, stream)?;
            nv.drv.download_async_raw(base.add(bytes) as *mut std::ffi::c_void, d_am_idxs, bytes, stream)?;
        }
        nv.drv.sync_stream(stream)?;
        let vals = unsafe { std::slice::from_raw_parts(base as *const f32, n_el) };
        let idxs = unsafe { std::slice::from_raw_parts(base.add(bytes) as *const u32, n_el) };
        let mut out = Vec::with_capacity(b);
        for row in 0..b {
            let mut best_v = f32::NEG_INFINITY;
            let mut best_i = 0u32;
            for p in 0..64 {
                let v = vals[row * 64 + p];
                let id = idxs[row * 64 + p];
                if v > best_v || (v == best_v && id < best_i) {
                    best_v = v;
                    best_i = id;
                }
            }
            out.push(best_i);
        }
        Ok(out)
    }

    /// Sample `specs.len()` rows directly from device `d_logits[B, vocab]` + `d_am_vals`/`d_am_idxs`.
    /// When no row requests stochastic sampling or logprobs, uses the pure argmax fast path (0 extra kernels).
    #[allow(clippy::too_many_arguments)]
    pub fn sample_batch(
        &mut self,
        nv: &CocoonNvBackend,
        stream: CuStream,
        d_logits: CuDevicePtr,
        d_am_vals: CuDevicePtr,
        d_am_idxs: CuDevicePtr,
        vocab: usize,
        specs: &[SampleSpec],
        step_idxs: &[u64],
    ) -> Result<Vec<SampledToken>, BackendError> {
        let b = specs.len();
        debug_assert!(b >= 1 && b <= self.max_b && step_idxs.len() == b);

        // Zero-overhead greedy fast path: 2 async pinned DtoH copies + ONE single sync_stream.
        if !specs.iter().any(|s| s.needs_lse()) {
            let ids = self.download_argmax(nv, stream, d_am_vals, d_am_idxs, b)?;
            return Ok(ids.into_iter().map(SampledToken::greedy_only).collect());
        }

        let in_ptr = self.h_lse_in_pinned.as_mut_ptr() as *mut f32;
        let mut need_any_cands = false;
        let mut cur_deltas = Vec::with_capacity(b);
        for (i, s) in specs.iter().enumerate() {
            let inv_t = if s.temperature > 0.0 {
                1.0f32 / s.temperature.max(1e-5)
            } else {
                1.0f32
            };
            let delta = s.filter_delta();
            if delta >= 0.0 {
                need_any_cands = true;
            }
            cur_deltas.push(delta);
            // SAFETY: h_lse_in_pinned holds 2 * max_b f32s; synced or consumed before reuse.
            unsafe {
                *in_ptr.add(i) = inv_t;
                *in_ptr.add(b + i) = delta;
            }
        }
        let in_bytes = b * 4;
        unsafe {
            nv.drv.upload_async_raw(self.d_inv_temps, in_ptr as *const std::ffi::c_void, in_bytes, stream)?;
            nv.drv.upload_async_raw(self.d_thresh, in_ptr.add(b) as *const std::ffi::c_void, in_bytes, stream)?;
        }
        nv.launch_q4_logits_lse_filter(
            d_logits,
            d_am_vals,
            self.d_inv_temps,
            self.d_thresh,
            self.d_lse_t1,
            self.d_lse_t,
            self.d_cand_vals,
            self.d_cand_idxs,
            self.d_cand_cnt,
            b as u32,
            vocab as u32,
            stream,
        )?;

        // Async pinned readback of headers (and candidates when any row requires them) in 1 sync.
        let hdr_n = b * 64;
        let hdr_bytes = hdr_n * 4;
        let hdr_base = self.h_lse_hdr_pinned.as_mut_ptr() as *mut u8;
        let cand_n = b * 64 * 64;
        let cand_bytes = cand_n * 4;
        let cand_base = self.h_lse_cands_pinned.as_mut_ptr() as *mut u8;
        // SAFETY: pinned buffers sized for max_b; synced before reading host slices.
        unsafe {
            nv.drv.download_async_raw(hdr_base as *mut std::ffi::c_void, d_am_vals, hdr_bytes, stream)?;
            nv.drv.download_async_raw(hdr_base.add(hdr_bytes) as *mut std::ffi::c_void, d_am_idxs, hdr_bytes, stream)?;
            nv.drv.download_async_raw(hdr_base.add(hdr_bytes * 2) as *mut std::ffi::c_void, self.d_lse_t1, hdr_bytes, stream)?;
            nv.drv.download_async_raw(hdr_base.add(hdr_bytes * 3) as *mut std::ffi::c_void, self.d_lse_t, hdr_bytes, stream)?;
            nv.drv.download_async_raw(hdr_base.add(hdr_bytes * 4) as *mut std::ffi::c_void, self.d_cand_cnt, hdr_bytes, stream)?;
            if need_any_cands {
                nv.drv.download_async_raw(cand_base as *mut std::ffi::c_void, self.d_cand_vals, cand_bytes, stream)?;
                nv.drv.download_async_raw(cand_base.add(cand_bytes) as *mut std::ffi::c_void, self.d_cand_idxs, cand_bytes, stream)?;
            }
        }
        nv.drv.sync_stream(stream)?;

        let mut out = Vec::with_capacity(b);
        let mut full_row_buf: Vec<f32> = Vec::new();
        for row in 0..b {
            let (max_v, best_tid, sum_t1, sum_t) = {
                let am_vals = unsafe { std::slice::from_raw_parts(hdr_base as *const f32, hdr_n) };
                let am_idxs = unsafe { std::slice::from_raw_parts(hdr_base.add(hdr_bytes) as *const u32, hdr_n) };
                let lse_t1 = unsafe { std::slice::from_raw_parts(hdr_base.add(hdr_bytes * 2) as *const f32, hdr_n) };
                let lse_t = unsafe { std::slice::from_raw_parts(hdr_base.add(hdr_bytes * 3) as *const f32, hdr_n) };
                let mut mv = f32::NEG_INFINITY;
                let mut bi = 0u32;
                let mut st1 = 0.0f64;
                let mut st = 0.0f64;
                for p in 0..64 {
                    let idx = row * 64 + p;
                    let v = am_vals[idx];
                    let id = am_idxs[idx];
                    if v > mv || (v == mv && id < bi) {
                        mv = v;
                        bi = id;
                    }
                    st1 += lse_t1[idx] as f64;
                    st += lse_t[idx] as f64;
                }
                (mv, bi, st1, st)
            };

            let spec = specs[row];
            // Constrained row (response_format JSON/JSON-Schema, logit_bias, or penalties):
            // download exact row logits, apply deterministic 0-ULP transforms in canonical order,
            // sample on full transformed distribution, and advance state (0-ULP B=1 == B=N).
            if spec.has_logit_transforms() {
                if full_row_buf.len() != vocab {
                    full_row_buf.resize(vocab, 0.0);
                }
                let row_ptr = d_logits + (row * vocab * 4) as u64;
                nv.drv.download(row_ptr, &mut full_row_buf)?;
                apply_registered_constraints(spec.logit_proc_id, spec, &mut full_row_buf);
                let tok = sample_from_full_logits_with_lse(&full_row_buf, spec, step_idxs[row], None);
                record_registered_emitted_token(spec.logit_proc_id, tok.token_id);
                out.push(tok);
                continue;
            }
            // Fast path: greedy with optional logprob and no top_logprobs needs zero candidates.
            if spec.temperature <= 0.0 && (!spec.want_logprobs || spec.top_logprobs == 0) && max_v.is_finite() {
                let lp = if spec.want_logprobs {
                    let log_z_t1 = (max_v as f64) + sum_t1.max(1e-30).ln();
                    Some((max_v as f64 - log_z_t1) as f32)
                } else {
                    None
                };
                out.push(SampledToken {
                    token_id: best_tid,
                    logprob: lp,
                    top_logprobs: Vec::new(),
                });
                continue;
            }

            let eval_row_cands = |hdr_p: *const u8, cand_p: *const u8, r: usize| -> (bool, Option<SampledToken>) {
                let cand_cnt = unsafe { std::slice::from_raw_parts(hdr_p.add(hdr_bytes * 4) as *const u32, hdr_n) };
                let cand_vals = unsafe { std::slice::from_raw_parts(cand_p as *const f32, cand_n) };
                let cand_idxs = unsafe { std::slice::from_raw_parts(cand_p.add(cand_bytes) as *const u32, cand_n) };
                let mut overflow = false;
                let mut tot_cands = 0usize;
                for p in 0..64 {
                    let cnt = cand_cnt[r * 64 + p] as usize;
                    if cnt > 64 {
                        overflow = true;
                        break;
                    }
                    tot_cands += cnt;
                }
                if overflow || !max_v.is_finite() {
                    return (overflow, None);
                }
                let mut cands = Vec::with_capacity(tot_cands);
                for p in 0..64 {
                    let cnt = cand_cnt[r * 64 + p] as usize;
                    let base = (r * 64 + p) * 64;
                    for j in 0..cnt {
                        cands.push((cand_vals[base + j], cand_idxs[base + j]));
                    }
                }
                (false, sample_from_candidates(max_v, sum_t1, sum_t, cands, spec, step_idxs[row]))
            };

            let (mut overflow, mut sampled) = eval_row_cands(hdr_base, cand_base, row);

            // Adaptive single-row GPU binary-search retry (~12 us vs ~2,500 us full-vocab CPU sort).
            // Provably bit-identical: every passing threshold yields the exact super-level set
            // { i : logit[i] >= max_v - delta } with unchanged sum_t1 and sum_t.
            if sampled.is_none() && max_v.is_finite() {
                let mut lo = 0.0f32;
                let mut hi = 40.0f32;
                let mut delta = cur_deltas[row].max(0.5);
                for _attempt in 0..4 {
                    if overflow {
                        hi = hi.min(delta);
                        delta = if lo > 0.0 { 0.5 * (lo + hi) } else { (delta * 0.45).max(0.25) };
                    } else {
                        lo = lo.max(delta);
                        delta = if hi < 40.0 { 0.5 * (lo + hi) } else { (delta * 2.0).min(36.0) };
                    }
                    let row_logits = d_logits + (row * vocab * 4) as u64;
                    let row_am = d_am_vals + (row * 64 * 4) as u64;
                    let row_inv_t = self.d_inv_temps + (row * 4) as u64;
                    let row_thresh = self.d_thresh + (row * 4) as u64;
                    let row_lse1 = self.d_lse_t1 + (row * 64 * 4) as u64;
                    let row_lset = self.d_lse_t + (row * 64 * 4) as u64;
                    let row_cv = self.d_cand_vals + (row * 64 * 64 * 4) as u64;
                    let row_ci = self.d_cand_idxs + (row * 64 * 64 * 4) as u64;
                    let row_cc = self.d_cand_cnt + (row * 64 * 4) as u64;
                    unsafe {
                        *in_ptr.add(b + row) = delta;
                        nv.drv.upload_async_raw(row_thresh, in_ptr.add(b + row) as *const std::ffi::c_void, 4, stream)?;
                    }
                    nv.launch_q4_logits_lse_filter(
                        row_logits,
                        row_am,
                        row_inv_t,
                        row_thresh,
                        row_lse1,
                        row_lset,
                        row_cv,
                        row_ci,
                        row_cc,
                        1,
                        vocab as u32,
                        stream,
                    )?;
                    let row_cc_host = unsafe { hdr_base.add(hdr_bytes * 4 + row * 64 * 4) };
                    let row_cv_host = unsafe { cand_base.add(row * 64 * 64 * 4) };
                    let row_ci_host = unsafe { cand_base.add(cand_bytes + row * 64 * 64 * 4) };
                    unsafe {
                        nv.drv.download_async_raw(row_cc_host as *mut std::ffi::c_void, row_cc, 64 * 4, stream)?;
                        nv.drv.download_async_raw(row_cv_host as *mut std::ffi::c_void, row_cv, 64 * 64 * 4, stream)?;
                        nv.drv.download_async_raw(row_ci_host as *mut std::ffi::c_void, row_ci, 64 * 64 * 4, stream)?;
                    }
                    nv.drv.sync_stream(stream)?;
                    let (ov2, s2) = eval_row_cands(hdr_base, cand_base, row);
                    overflow = ov2;
                    sampled = s2;
                    if sampled.is_some() {
                        break;
                    }
                }
            }

            if let Some(tok) = sampled {
                out.push(tok);
            } else {
                // Exact full-vocab fallback for extremely flat distributions
                if full_row_buf.len() != vocab {
                    full_row_buf.resize(vocab, 0.0);
                }
                let row_ptr = d_logits + (row * vocab * 4) as u64;
                nv.drv.download(row_ptr, &mut full_row_buf)?;
                let gpu_lse = if max_v.is_finite() && sum_t1.is_finite() && sum_t1 > 0.0 {
                    Some(sum_t1)
                } else {
                    None
                };
                out.push(sample_from_full_logits_with_lse(
                    &full_row_buf,
                    spec,
                    step_idxs[row],
                    gpu_lse,
                ));
            }
        }
        Ok(out)
    }

    /// Speculative-verification variant of `sample_batch` for time-major `[1 + k, b]` verify logits.
    ///
    /// 100% bit-identical to `sample_batch` on every accepted and first-mismatch token while
    /// skipping adaptive GPU retries and full-vocabulary CPU downloads/sorts on discarded rows
    /// strictly past a slot's first rejection, EOS, or remaining token budget.
    #[allow(clippy::too_many_arguments)]
    pub fn sample_batch_verify(
        &mut self,
        nv: &CocoonNvBackend,
        stream: CuStream,
        d_logits: CuDevicePtr,
        d_am_vals: CuDevicePtr,
        d_am_idxs: CuDevicePtr,
        vocab: usize,
        specs: &[SampleSpec],
        step_idxs: &[u64],
        b: usize,
        k: usize,
        draft_matrix: &[Vec<u32>],
        rem_budgets: &[usize],
        eos: u32,
        pad_eos: u32,
    ) -> Result<Vec<SampledToken>, BackendError> {
        let m = (1 + k) * b;
        debug_assert!(m >= 1 && m <= self.max_b && specs.len() == m && step_idxs.len() == m);

        if !specs.iter().any(|s| s.needs_lse()) {
            let ids = self.download_argmax(nv, stream, d_am_vals, d_am_idxs, m)?;
            return Ok(ids.into_iter().map(SampledToken::greedy_only).collect());
        }

        let in_ptr = self.h_lse_in_pinned.as_mut_ptr() as *mut f32;
        let mut need_any_cands = false;
        let mut cur_deltas = Vec::with_capacity(m);
        for (i, s) in specs.iter().enumerate() {
            let inv_t = if s.temperature > 0.0 {
                1.0f32 / s.temperature.max(1e-5)
            } else {
                1.0f32
            };
            let delta = s.filter_delta();
            if delta >= 0.0 {
                need_any_cands = true;
            }
            cur_deltas.push(delta);
            // SAFETY: h_lse_in_pinned holds 2 * max_b f32s; synced before reuse.
            unsafe {
                *in_ptr.add(i) = inv_t;
                *in_ptr.add(m + i) = delta;
            }
        }
        let in_bytes = m * 4;
        unsafe {
            nv.drv.upload_async_raw(self.d_inv_temps, in_ptr as *const std::ffi::c_void, in_bytes, stream)?;
            nv.drv.upload_async_raw(self.d_thresh, in_ptr.add(m) as *const std::ffi::c_void, in_bytes, stream)?;
        }
        nv.launch_q4_logits_lse_filter(
            d_logits,
            d_am_vals,
            self.d_inv_temps,
            self.d_thresh,
            self.d_lse_t1,
            self.d_lse_t,
            self.d_cand_vals,
            self.d_cand_idxs,
            self.d_cand_cnt,
            m as u32,
            vocab as u32,
            stream,
        )?;

        let hdr_n = m * 64;
        let hdr_bytes = hdr_n * 4;
        let hdr_base = self.h_lse_hdr_pinned.as_mut_ptr() as *mut u8;
        let cand_n = m * 64 * 64;
        let cand_bytes = cand_n * 4;
        let cand_base = self.h_lse_cands_pinned.as_mut_ptr() as *mut u8;
        unsafe {
            nv.drv.download_async_raw(hdr_base as *mut std::ffi::c_void, d_am_vals, hdr_bytes, stream)?;
            nv.drv.download_async_raw(hdr_base.add(hdr_bytes) as *mut std::ffi::c_void, d_am_idxs, hdr_bytes, stream)?;
            nv.drv.download_async_raw(hdr_base.add(hdr_bytes * 2) as *mut std::ffi::c_void, self.d_lse_t1, hdr_bytes, stream)?;
            nv.drv.download_async_raw(hdr_base.add(hdr_bytes * 3) as *mut std::ffi::c_void, self.d_lse_t, hdr_bytes, stream)?;
            nv.drv.download_async_raw(hdr_base.add(hdr_bytes * 4) as *mut std::ffi::c_void, self.d_cand_cnt, hdr_bytes, stream)?;
            if need_any_cands {
                nv.drv.download_async_raw(cand_base as *mut std::ffi::c_void, self.d_cand_vals, cand_bytes, stream)?;
                nv.drv.download_async_raw(cand_base.add(cand_bytes) as *mut std::ffi::c_void, self.d_cand_idxs, cand_bytes, stream)?;
            }
        }
        nv.drv.sync_stream(stream)?;

        let mut out = vec![SampledToken::greedy_only(0); m];
        let mut active = vec![true; b];
        let mut full_row_buf: Vec<f32> = Vec::new();

        for s in 0..=k {
            let mut any_active = false;
            for bi in 0..b {
                if !active[bi] {
                    continue;
                }
                any_active = true;
                let row = s * b + bi;
                let (max_v, best_tid, sum_t1, sum_t) = {
                    let am_vals = unsafe { std::slice::from_raw_parts(hdr_base as *const f32, hdr_n) };
                    let am_idxs = unsafe { std::slice::from_raw_parts(hdr_base.add(hdr_bytes) as *const u32, hdr_n) };
                    let lse_t1 = unsafe { std::slice::from_raw_parts(hdr_base.add(hdr_bytes * 2) as *const f32, hdr_n) };
                    let lse_t = unsafe { std::slice::from_raw_parts(hdr_base.add(hdr_bytes * 3) as *const f32, hdr_n) };
                    let mut mv = f32::NEG_INFINITY;
                    let mut best_i = 0u32;
                    let mut st1 = 0.0f64;
                    let mut st = 0.0f64;
                    for p in 0..64 {
                        let idx = row * 64 + p;
                        let v = am_vals[idx];
                        let id = am_idxs[idx];
                        if v > mv || (v == mv && id < best_i) {
                            mv = v;
                            best_i = id;
                        }
                        st1 += lse_t1[idx] as f64;
                        st += lse_t[idx] as f64;
                    }
                    (mv, best_i, st1, st)
                };

                let spec = specs[row];
                let tok = if spec.temperature <= 0.0
                    && (!spec.want_logprobs || spec.top_logprobs == 0)
                    && max_v.is_finite()
                {
                    let lp = if spec.want_logprobs {
                        let log_z_t1 = (max_v as f64) + sum_t1.max(1e-30).ln();
                        Some((max_v as f64 - log_z_t1) as f32)
                    } else {
                        None
                    };
                    SampledToken {
                        token_id: best_tid,
                        logprob: lp,
                        top_logprobs: Vec::new(),
                    }
                } else {
                    let eval_row_cands = |hdr_p: *const u8, cand_p: *const u8, r: usize| -> (bool, Option<SampledToken>) {
                        let cand_cnt = unsafe { std::slice::from_raw_parts(hdr_p.add(hdr_bytes * 4) as *const u32, hdr_n) };
                        let cand_vals = unsafe { std::slice::from_raw_parts(cand_p as *const f32, cand_n) };
                        let cand_idxs = unsafe { std::slice::from_raw_parts(cand_p.add(cand_bytes) as *const u32, cand_n) };
                        let mut overflow = false;
                        let mut tot_cands = 0usize;
                        for p in 0..64 {
                            let cnt = cand_cnt[r * 64 + p] as usize;
                            if cnt > 64 {
                                overflow = true;
                                break;
                            }
                            tot_cands += cnt;
                        }
                        if overflow || !max_v.is_finite() {
                            return (overflow, None);
                        }
                        let mut cands = Vec::with_capacity(tot_cands);
                        for p in 0..64 {
                            let cnt = cand_cnt[r * 64 + p] as usize;
                            let base = (r * 64 + p) * 64;
                            for j in 0..cnt {
                                cands.push((cand_vals[base + j], cand_idxs[base + j]));
                            }
                        }
                        (false, sample_from_candidates(max_v, sum_t1, sum_t, cands, spec, step_idxs[r]))
                    };

                    let (mut overflow, mut sampled) = eval_row_cands(hdr_base, cand_base, row);
                    if sampled.is_none() && max_v.is_finite() {
                        let mut lo = 0.0f32;
                        let mut hi = 40.0f32;
                        let mut delta = cur_deltas[row].max(0.5);
                        for _attempt in 0..4 {
                            if overflow {
                                hi = hi.min(delta);
                                delta = if lo > 0.0 { 0.5 * (lo + hi) } else { (delta * 0.45).max(0.25) };
                            } else {
                                lo = lo.max(delta);
                                delta = if hi < 40.0 { 0.5 * (lo + hi) } else { (delta * 2.0).min(36.0) };
                            }
                            let row_logits = d_logits + (row * vocab * 4) as u64;
                            let row_am = d_am_vals + (row * 64 * 4) as u64;
                            let row_inv_t = self.d_inv_temps + (row * 4) as u64;
                            let row_thresh = self.d_thresh + (row * 4) as u64;
                            let row_lse1 = self.d_lse_t1 + (row * 64 * 4) as u64;
                            let row_lset = self.d_lse_t + (row * 64 * 4) as u64;
                            let row_cv = self.d_cand_vals + (row * 64 * 64 * 4) as u64;
                            let row_ci = self.d_cand_idxs + (row * 64 * 64 * 4) as u64;
                            let row_cc = self.d_cand_cnt + (row * 64 * 4) as u64;
                            unsafe {
                                *in_ptr.add(m + row) = delta;
                                nv.drv.upload_async_raw(row_thresh, in_ptr.add(m + row) as *const std::ffi::c_void, 4, stream)?;
                            }
                            nv.launch_q4_logits_lse_filter(
                                row_logits,
                                row_am,
                                row_inv_t,
                                row_thresh,
                                row_lse1,
                                row_lset,
                                row_cv,
                                row_ci,
                                row_cc,
                                1,
                                vocab as u32,
                                stream,
                            )?;
                            let row_cc_host = unsafe { hdr_base.add(hdr_bytes * 4 + row * 64 * 4) };
                            let row_cv_host = unsafe { cand_base.add(row * 64 * 64 * 4) };
                            let row_ci_host = unsafe { cand_base.add(cand_bytes + row * 64 * 64 * 4) };
                            unsafe {
                                nv.drv.download_async_raw(row_cc_host as *mut std::ffi::c_void, row_cc, 64 * 4, stream)?;
                                nv.drv.download_async_raw(row_cv_host as *mut std::ffi::c_void, row_cv, 64 * 64 * 4, stream)?;
                                nv.drv.download_async_raw(row_ci_host as *mut std::ffi::c_void, row_ci, 64 * 64 * 4, stream)?;
                            }
                            nv.drv.sync_stream(stream)?;
                            let (ov2, s2) = eval_row_cands(hdr_base, cand_base, row);
                            overflow = ov2;
                            sampled = s2;
                            if sampled.is_some() {
                                break;
                            }
                        }
                    }

                    if let Some(tok) = sampled {
                        tok
                    } else {
                        if full_row_buf.len() != vocab {
                            full_row_buf.resize(vocab, 0.0);
                        }
                        let row_ptr = d_logits + (row * vocab * 4) as u64;
                        nv.drv.download(row_ptr, &mut full_row_buf)?;
                        let gpu_lse = if max_v.is_finite() && sum_t1.is_finite() && sum_t1 > 0.0 {
                            Some(sum_t1)
                        } else {
                            None
                        };
                        sample_from_full_logits_with_lse(
                            &full_row_buf,
                            spec,
                            step_idxs[row],
                            gpu_lse,
                        )
                    }
                };

                let tid = tok.token_id;
                out[row] = tok;
                if s < k {
                    let bud = rem_budgets.get(bi).copied().unwrap_or(1 + k).max(1);
                    if tid != draft_matrix[s][bi] || tid == eos || tid == pad_eos || (s + 1) >= bud {
                        active[bi] = false;
                    }
                }
            }
            if !any_active {
                break;
            }
        }
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sampling_determinism_and_exact_logprobs() {
        let mut logits = vec![-10.0f32; 1024];
        logits[7] = 5.0;
        logits[42] = 4.5;
        logits[99] = 4.0;
        logits[200] = 3.0;

        let spec = SampleSpec {
            temperature: 0.7,
            top_p: 0.9,
            top_k: 0,
            seed: 12345,
            want_logprobs: true,
            top_logprobs: 3,
            ..SampleSpec::default()
        };
        let a = sample_from_full_logits(&logits, spec, 0);
        let b = sample_from_full_logits(&logits, spec, 0);
        assert_eq!(a.token_id, b.token_id);
        assert_eq!(a.logprob, b.logprob);
        assert_eq!(a.top_logprobs, b.top_logprobs);
        assert_eq!(a.top_logprobs.len(), 3);
        assert_eq!(a.top_logprobs[0].0, 7);
        assert_eq!(a.top_logprobs[1].0, 42);
        assert_eq!(a.top_logprobs[2].0, 99);
        assert!(a.logprob.unwrap() < 0.0);

        // Verify candidate path matches full-logits path bit-for-bit!
        let mx = 5.0f64;
        let sum_t1: f64 = logits.iter().map(|&v| ((v as f64) - mx).exp()).sum();
        let sum_t: f64 = logits.iter().map(|&v| (((v as f64) - mx) / 0.7).exp()).sum();
        let cands: Vec<(f32, u32)> = logits
            .iter()
            .enumerate()
            .filter(|(_, &v)| v >= 5.0 - spec.filter_delta())
            .map(|(i, &v)| (v, i as u32))
            .collect();
        let c = sample_from_candidates(5.0, sum_t1, sum_t, cands, spec, 0).unwrap();
        assert_eq!(c.token_id, a.token_id);
        assert_eq!(c.logprob.unwrap().to_bits(), a.logprob.unwrap().to_bits());
        assert_eq!(c.top_logprobs, a.top_logprobs);

        // Verify adaptive threshold invariance for top_k=20 + top_p=0.95 + T=1.0
        let mut logits2 = vec![-12.0f32; 4096];
        for i in 0..40 {
            logits2[i * 37] = 10.0 - (i as f32) * 0.25;
        }
        let spec2 = SampleSpec {
            temperature: 1.0,
            top_p: 0.95,
            top_k: 20,
            seed: 42,
            want_logprobs: true,
            top_logprobs: 5,
            ..SampleSpec::default()
        };
        let full2 = sample_from_full_logits(&logits2, spec2, 7);
        let mx2 = 10.0f64;
        let st1_2: f64 = logits2.iter().map(|&v| ((v as f64) - mx2).exp()).sum();
        for delta in [5.5f32, 8.0, 14.0, 22.0] {
            let cs: Vec<(f32, u32)> = logits2
                .iter()
                .enumerate()
                .filter(|(_, &v)| v >= 10.0 - delta)
                .map(|(i, &v)| (v, i as u32))
                .collect();
            let got = sample_from_candidates(10.0, st1_2, st1_2, cs, spec2, 7).unwrap();
            assert_eq!(got.token_id, full2.token_id);
            assert_eq!(got.logprob.unwrap().to_bits(), full2.logprob.unwrap().to_bits());
            assert_eq!(got.top_logprobs, full2.top_logprobs);
        }
    }

    #[test]
    fn full_logits_fallback_preserves_gpu_lse() {
        let mut logits = vec![-20.0f32; 512];
        logits[11] = 18.0;
        logits[23] = 2.0;
        let gpu_sum_t1 = 1.00000123f64;
        let spec0 = SampleSpec {
            temperature: 0.0,
            top_p: 1.0,
            top_k: 0,
            seed: 42,
            want_logprobs: true,
            top_logprobs: 0,
            ..SampleSpec::default()
        };
        let spec5 = SampleSpec {
            top_logprobs: 5,
            ..spec0
        };
        let fast = sample_from_candidates(18.0, gpu_sum_t1, gpu_sum_t1, vec![(18.0, 11)], spec0, 0).unwrap();
        let fallback = sample_from_full_logits_with_lse(&logits, spec5, 0, Some(gpu_sum_t1));
        assert_eq!(fast.token_id, fallback.token_id);
        assert_eq!(fast.logprob.unwrap().to_bits(), fallback.logprob.unwrap().to_bits());
        assert_eq!(fallback.top_logprobs.len(), 5);
    }

    #[test]
    fn sample_batch_verify_matches_sample_batch_gpu() {
        let nv = match CocoonNvBackend::init(0) {
            Ok(nv) => nv,
            Err(e) => {
                if std::env::var("COCOON_REQUIRE_GPU").as_deref() == Ok("1") {
                    panic!("COCOON_REQUIRE_GPU=1 but GPU init failed: {e:?}");
                }
                eprintln!("[SKIP-NO-GPU] sample_batch_verify_matches_sample_batch_gpu: {e:?}");
                return;
            }
        };
        let stream = nv.drv.create_stream().unwrap();
        let b = 8usize;
        let k = 7usize;
        let m = (1 + k) * b;
        let vocab = 16_384usize;
        let mut h_logits = vec![-12.0f32; m * vocab];
        let mut specs = Vec::with_capacity(m);
        let mut step_idxs = Vec::with_capacity(m);
        for s in 0..=k {
            for bi in 0..b {
                let row = s * b + bi;
                // Mix peaked + flat rows so both fast-candidate and adaptive retry paths run.
                let base_tok = ((bi * 97 + s * 31) % (vocab - 64)) + 16;
                if (bi + s) % 3 == 0 {
                    for j in 0..96 {
                        h_logits[row * vocab + ((base_tok + j * 13) % vocab)] = 6.0 - (j as f32) * 0.04;
                    }
                } else {
                    h_logits[row * vocab + base_tok] = 9.0;
                    h_logits[row * vocab + base_tok + 1] = 8.4;
                    h_logits[row * vocab + base_tok + 2] = 7.9;
                }
                specs.push(SampleSpec {
                    temperature: if bi % 2 == 0 { 0.7 } else { 0.0 },
                    top_p: 0.9,
                    top_k: if bi % 4 == 0 { 40 } else { 0 },
                    seed: 1000 + bi as u64,
                    want_logprobs: bi % 3 == 0,
                    top_logprobs: if bi % 3 == 0 { 5 } else { 0 },
                    ..SampleSpec::default()
                });
                step_idxs.push((10 + s) as u64);
            }
        }
        let d_logits = nv.drv.upload(&h_logits).unwrap();
        let d_am_vals = nv.drv.alloc(m * 64 * 4).unwrap();
        let d_am_idxs = nv.drv.alloc(m * 64 * 4).unwrap();
        nv.launch_q4_argmax_part64(d_logits, d_am_vals, d_am_idxs, m as u32, vocab as u32, stream).unwrap();

        let mut sampler = GpuLogitsSampler::alloc(&nv, m).unwrap();
        let ref_out = sampler
            .sample_batch(&nv, stream, d_logits, d_am_vals, d_am_idxs, vocab, &specs, &step_idxs)
            .unwrap();

        // Construct draft_matrix so slot bi accepts exactly `bi % (k + 1)` drafts, then mismatches!
        let mut draft_matrix = vec![vec![0u32; b]; k];
        for s in 0..k {
            for bi in 0..b {
                let target_acc = bi % (k + 1);
                let ref_tok = ref_out[s * b + bi].token_id;
                draft_matrix[s][bi] = if s < target_acc { ref_tok } else { ref_tok ^ 1 };
            }
        }
        let rem_budgets = vec![1 + k; b];
        let ver_out = sampler
            .sample_batch_verify(
                &nv,
                stream,
                d_logits,
                d_am_vals,
                d_am_idxs,
                vocab,
                &specs,
                &step_idxs,
                b,
                k,
                &draft_matrix,
                &rem_budgets,
                999_998,
                999_999,
            )
            .unwrap();

        for bi in 0..b {
            let target_acc = bi % (k + 1);
            for s in 0..=target_acc {
                let row = s * b + bi;
                assert_eq!(ver_out[row].token_id, ref_out[row].token_id, "slot {bi} step {s} token mismatch");
                assert_eq!(
                    ver_out[row].logprob.map(f32::to_bits),
                    ref_out[row].logprob.map(f32::to_bits),
                    "slot {bi} step {s} logprob bits mismatch"
                );
                assert_eq!(ver_out[row].top_logprobs, ref_out[row].top_logprobs, "slot {bi} step {s} top_logprobs mismatch");
            }
        }
        let _ = nv.drv.free(d_logits);
        let _ = nv.drv.free(d_am_vals);
        let _ = nv.drv.free(d_am_idxs);
        let _ = nv.drv.destroy_stream(stream);
    }

    /// Amendment 8 A3.4: Sampler parity unit test against vLLM's exact
    /// `apply_top_k_top_p_pytorch` reference (`sort ascending -> top_k mask -> softmax ->
    /// ascending cumsum <= (1 - top_p) mask -> renormalize -> CDF draw`).
    #[test]
    fn a3_4_sampler_parity_vs_vllm_pytorch_reference() {
        fn vllm_ref_dist(logits: &[f32], temp: f32, top_k: usize, top_p: f32) -> Vec<(u32, f64)> {
            let mut pairs: Vec<(f64, u32)> = logits
                .iter()
                .enumerate()
                .map(|(i, &v)| ((v as f64) / (temp as f64), i as u32))
                .collect();
            // Sort descending (value DESC, token_id ASC) to match deterministic tie-break,
            // then mirror vLLM's ascending cumsum on the reverse view.
            pairs.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
            let k = if top_k > 0 { top_k.min(pairs.len()) } else { pairs.len() };
            let kept_k = &pairs[..k];
            let mx = kept_k[0].0;
            let exps: Vec<f64> = kept_k.iter().map(|&(l, _)| (l - mx).exp()).collect();
            let sum_k: f64 = exps.iter().sum();
            let probs_desc: Vec<f64> = exps.iter().map(|&e| e / sum_k).collect();

            // Mirror vLLM ascending cumsum: remove smallest tokens while ascending cumsum <= 1 - p,
            // always keeping at least the top-1 token (index 0 in descending order).
            let mut keep_n = kept_k.len();
            if top_p > 0.0 && top_p < 1.0 {
                let mut asc_cum = 0.0f64;
                let cutoff = 1.0f64 - (top_p as f64);
                let mut drop_tail = 0usize;
                for &p in probs_desc.iter().rev() {
                    asc_cum += p;
                    if asc_cum <= cutoff && drop_tail + 1 < kept_k.len() {
                        drop_tail += 1;
                    } else {
                        break;
                    }
                }
                keep_n = kept_k.len() - drop_tail;
            }
            let kept_sum: f64 = probs_desc[..keep_n].iter().sum();
            (0..keep_n)
                .map(|i| (kept_k[i].1, probs_desc[i] / kept_sum))
                .collect()
        }

        fn sample_from_ref(dist: &[(u32, f64)], u01: f64) -> u32 {
            let mut acc = 0.0f64;
            let mut chosen = dist[0].0;
            for &(tid, p) in dist {
                acc += p;
                chosen = tid;
                if acc >= u01 {
                    break;
                }
            }
            chosen
        }

        let configs = [
            (1.0f32, 0.95f32, 20usize), // Exact Qwen3.8 / Stack A6 Pair 1 settings
            (0.7f32, 0.90f32, 20usize),
            (1.0f32, 0.95f32, 0usize),
            (0.6f32, 0.95f32, 40usize),
            (1.0f32, 1.00f32, 20usize),
            (0.0f32, 0.95f32, 20usize), // Greedy
        ];

        let mut total_draws = 0usize;
        let mut mismatches = 0usize;
        for case in 0..32usize {
            let v = 256usize;
            let mut logits = vec![-15.0f32; v];
            let mut st = splitmix64(0xA34_0001 + case as u64);
            for i in 0..v {
                st = splitmix64(st);
                let r = ((st >> 11) as f64) * (1.0 / ((1u64 << 53) as f64));
                // Mix sharp, moderate, flat, and heavy-tail logit profiles
                logits[i] = match case % 4 {
                    0 => (r * 18.0 - 6.0) as f32,
                    1 => (r * 4.0) as f32,
                    2 => if i < 24 { 8.0 - (i as f32) * 0.12 } else { -8.0 + (r as f32) },
                    _ => if i < 6 { 5.0 - (i as f32) * 0.02 } else { -12.0 + (r * 3.0) as f32 },
                };
            }
            for &(temp, top_p, top_k) in &configs {
                let spec = SampleSpec {
                    temperature: temp,
                    top_p,
                    top_k,
                    seed: 700 + case as u64,
                    want_logprobs: true,
                    top_logprobs: 5,
                    ..SampleSpec::default()
                };
                if temp <= 0.0 {
                    let out = sample_from_full_logits(&logits, spec, 0);
                    let mut best = (f32::NEG_INFINITY, 0u32);
                    for (i, &l) in logits.iter().enumerate() {
                        if l > best.0 {
                            best = (l, i as u32);
                        }
                    }
                    assert_eq!(out.token_id, best.1, "greedy mismatch on case {case}");
                    continue;
                }
                let ref_dist = vllm_ref_dist(&logits, temp, top_k, top_p);
                // Check exact token parity over 64 deterministic draws on BOTH full-logits and candidate paths
                let mx = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let sum_t1: f64 = logits.iter().map(|&l| (l as f64 - mx as f64).exp()).sum();
                let sum_t: f64 = logits
                    .iter()
                    .map(|&l| ((l as f64 - mx as f64) / (temp as f64)).exp())
                    .sum();
                let all_cands: Vec<(f32, u32)> = logits
                    .iter()
                    .enumerate()
                    .map(|(i, &l)| (l, i as u32))
                    .collect();

                for step in 0..64u64 {
                    let u01 = deterministic_u01(spec.seed, step);
                    let ref_tok = sample_from_ref(&ref_dist, u01);
                    let full_tok = sample_from_full_logits(&logits, spec, step).token_id;
                    let cand_tok = sample_from_candidates(
                        mx,
                        sum_t1,
                        sum_t,
                        all_cands.clone(),
                        spec,
                        step,
                    )
                    .unwrap()
                    .token_id;
                    assert_eq!(full_tok, cand_tok, "full vs cand mismatch case={case} step={step}");
                    total_draws += 1;
                    if full_tok != ref_tok {
                        mismatches += 1;
                    }
                }
            }
        }
        assert_eq!(
            mismatches, 0,
            "Amendment 8 A3.4 sampler parity vs vLLM PyTorch reference: {mismatches}/{total_draws} mismatches"
        );
    }

    #[test]
    fn sprint2_min_p_penalties_logit_bias_choice_seeds_and_grammar_0ulp() {
        // 1. min_p filters low-probability tail tokens cleanly in both full & candidate paths
        let mut logits = vec![-20.0f32; 64];
        logits[1] = 10.0; // w = 1.0
        logits[2] = 9.3;  // exp(-0.7) = 0.4966 >= 0.25
        logits[3] = 7.0;  // exp(-3.0) = 0.0498 < 0.25 -> filtered by min_p=0.25!
        let spec_mp = SampleSpec {
            temperature: 1.0,
            top_p: 1.0,
            top_k: 0,
            min_p: 0.25,
            seed: 99,
            ..SampleSpec::default()
        };
        for step in 0..64u64 {
            let tok = sample_from_full_logits(&logits, spec_mp, step).token_id;
            assert!(tok == 1 || tok == 2, "min_p=0.25 allowed tail token {tok}");
        }

        // 2. Penalties + logit_bias transform logits deterministically (0-ULP order-independent)
        let mut l2 = vec![-5.0f32; 16];
        l2[4] = 4.0;
        l2[5] = 3.5;
        l2[6] = 1.0;
        let spec_pen = SampleSpec {
            presence_penalty: 0.5,
            frequency_penalty: 0.25,
            repetition_penalty: 2.0,
            ..SampleSpec::default()
        };
        let mut c = SequenceLogitConstraints::new(vec![(6, 5.0)], None, None);
        c.record_emitted(4);
        c.record_emitted(4); // count=2 -> 4.0/2.0 - (0.5 + 0.5) = 1.0
        apply_logit_constraints(&mut l2, spec_pen, &c);
        assert!((l2[4] - 1.0).abs() < 1e-6, "got {}", l2[4]);
        assert!((l2[5] - 3.5).abs() < 1e-6);
        assert!((l2[6] - 6.0).abs() < 1e-6);

        // 3. Choice seeds: choice 0 == base_seed, choice 1..4 distinct
        assert_eq!(derive_choice_seed(42, 0), 42);
        let s1 = derive_choice_seed(42, 1);
        let s2 = derive_choice_seed(42, 2);
        assert_ne!(s1, 42);
        assert_ne!(s1, s2);

        // 4. RAII LogitConstraintGuard registers & cleans up cleanly
        let guard = LogitConstraintGuard::register(c);
        let gid = guard.id();
        assert_ne!(gid, 0);
        let mut l3 = vec![0.0f32; 16];
        l3[4] = 4.0;
        apply_registered_constraints(gid, spec_pen, &mut l3);
        assert!((l3[4] - 1.0).abs() < 1e-6);
        drop(guard);
        let mut l4 = vec![0.0f32; 16];
        l4[4] = 4.0;
        apply_registered_constraints(gid, spec_pen, &mut l4);
        assert!((l4[4] - 4.0).abs() < 1e-6, "dropped guard must be unregistered");
    }
}
