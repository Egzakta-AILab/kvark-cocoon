//! Reusable Speculative Drafter Block Category (`blocks::draft`, Work Order #3 W1 & Amendment 2 S6).
//!
//! Defines:
//! 1. The `DrafterBlock` contract (Amendment 2 S6.2): takes an anchor token + target layer taps
//!    and returns a bounded proposal block (`len <= 8`), with **zero path into emitted target logits**.
//! 2. `MtpDraftFuseBlock`: reusable `RMSNorm(emb) || RMSNorm(hidden)` input fusion + chain step.
//! 3. `DFlash2Config` & exact CPU `f64` reference primitives for `DFlashGroupedConv` and
//!    `CandidateSelector` edge scoring + walk (prep for S1 block-library citizen; GPU engine
//!    wiring starts only after W0 closes per Amendment 2 Section E).
//! 4. `DRAFTER_CATALOG`: structured inventory of built-in MTP and public block drafters across
//!    every model on the Work Order #3 roadmap (Amendment 2 S6.1).

use crate::blocks::norms::BlockMicrobench;
use cocoon_core::BackendError;
use cocoon_nv::driver::{CuDevicePtr, CuStream};
use cocoon_nv::CocoonNvBackend;

/// Hard upper bound on draft block length (raised from 8 to 16 by explicit controller sign-off on
/// 2026-12-17 under Amendment 2 Section E for official `z-lab/Qwen3.8-27B-DFlash2`, whose published
/// `config.json` specifies `block_size=16`; `Qwen4-35B-A3B-Dflash2` keeps its native `block_size=8`).
pub const MAX_DRAFTER_BLOCK_LEN: usize = 16;

/// Hard upper bound on self-speculation adapter block length (Amendment 10 B4: chain-only up to 32).
pub const MAX_SELFSPEC_BLOCK_LEN: usize = 32;

/// Drafter architecture family.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DrafterKind {
    /// Built-in checkpoint serial Multi-Token Prediction (MTP) chain (e.g., Qwen4, Qwen3.8, DeepSeek-V4.1).
    BuiltinMtp,
    /// Public block-diffusion / parallel drafter (e.g., RadixArk DFlash2, block of 8 = anchor + 7).
    BlockDFlash2,
    /// Built-in DeepSeek DSpark 3-block speculative head.
    BuiltinDSpark,
    /// Runtime self-speculation LoRA adapter (e.g., SoloSpec, Amendment 10 B3).
    /// Runs under its own contract (draft commits nothing; adapter reaches draft rows only;
    /// coupled exact-match verification; deterministic draft noise); does not alter `DrafterBlock`.
    SelfSpecLoRA,
}

/// Immutable input to any `DrafterBlock`: anchor token + read-only target taps.
/// By type construction, a drafter receives no mutable handle to target logits or emitted token streams.
#[derive(Debug, Clone)]
pub struct DrafterInput<'a> {
    pub stream_id: usize,
    pub anchor_token: u32,
    pub anchor_pos: usize,
    /// Read-only target hidden taps (`[num_taps][hidden_size]`, e.g., HC-mixed `block_input` at `[19, 23, 27, 31, 35]`).
    pub target_taps: &'a [&'a [f32]],
    /// Requested number of draft proposals (`<= MAX_DRAFTER_BLOCK_LEN - 1` for block drafters).
    pub max_proposals: usize,
    /// Optional coupled sampling temperature (`0.0` = greedy).
    pub temperature: f32,
    /// Coupled PRNG seed (exact match verification rejects any divergence from target logits).
    pub seed: u64,
}

/// Output of a `DrafterBlock`: candidate token IDs only (never modifies emitted logits).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DrafterProposals {
    pub tokens: Vec<u32>,
}

/// VRAM budget breakdown for a drafter instance (Amendment 2 S5).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct DrafterVramBudget {
    pub weights_bytes: u64,
    pub window_kv_bytes: u64,
    pub tap_buffers_bytes: u64,
}

impl DrafterVramBudget {
    pub const fn total_bytes(&self) -> u64 {
        self.weights_bytes + self.window_kv_bytes + self.tap_buffers_bytes
    }
}

/// Formal W1 Block Category Contract for Speculative Drafters (Amendment 2 S6.2).
///
/// Invariant: Implementations propose candidate tokens from `(anchor_token, target_taps)` only
/// and have no path into target-model emitted logits or sampling probabilities.
pub trait DrafterBlock {
    fn kind(&self) -> DrafterKind;
    fn name(&self) -> &str;
    /// Maximum block size including anchor (`<= MAX_DRAFTER_BLOCK_LEN`).
    fn max_block_len(&self) -> usize;
    /// Target layer indices tapped to feed the drafter.
    fn tap_layer_ids(&self) -> &[usize];
    /// Propose up to `input.max_proposals` tokens (`<= max_block_len() - 1`).
    fn propose(&mut self, input: &DrafterInput<'_>) -> Result<DrafterProposals, BackendError>;
    /// Reset / release per-stream drafter state (KV window, rolling taps).
    fn reset_stream(&mut self, stream_id: usize);
    /// Report VRAM footprint (weights + sliding KV window + tap buffers).
    fn vram_budget(&self) -> DrafterVramBudget;
}

/// Structured catalog entry documenting known drafters per Work Order #3 model (Amendment 2 S6.1).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DrafterCatalogEntry {
    pub model: &'static str,
    pub drafter_name: &'static str,
    pub kind: DrafterKind,
    pub license: &'static str,
    pub block_len: usize,
    pub status: &'static str,
}

/// Inventory of built-in MTP and public block drafters across all Work Order #3 models (verified 2026-12-11).
pub const DRAFTER_CATALOG: &[DrafterCatalogEntry] = &[
    DrafterCatalogEntry {
        model: "Qwen4-35B-A3B",
        drafter_name: "builtin-mtp-layers.0",
        kind: DrafterKind::BuiltinMtp,
        license: "Apache-2.0 (model checkpoint)",
        block_len: 4,
        status: "Implemented in qwen4.rs (S0 measuring depth 1-3 + draft-chain parity)",
    },
    DrafterCatalogEntry {
        model: "Qwen4-35B-A3B",
        drafter_name: "RadixArk/Qwen4-35B-A3B-Dflash2",
        kind: DrafterKind::BlockDFlash2,
        license: "Apache-2.0 (verified HF rev 162f0a55)",
        block_len: 8,
        status: "Implemented in blocks::dflash2 (S1-S4: BF16/NVFP4, S2 exact verify, S3 governor, S4 ledger)",
    },
    DrafterCatalogEntry {
        model: "Qwen3.8-27B",
        drafter_name: "builtin-mtp",
        kind: DrafterKind::BuiltinMtp,
        license: "Apache-2.0 (model checkpoint)",
        block_len: 4,
        status: "MTP head supported in qwen38.rs",
    },
    DrafterCatalogEntry {
        model: "Qwen3.8-27B",
        drafter_name: "z-lab/Qwen3.8-27B-DFlash2",
        kind: DrafterKind::BlockDFlash2,
        license: "Apache-2.0 (HF rev pinned in weights manifest)",
        block_len: 16,
        status: "Implemented in blocks::dflash2 + qwen38.rs (native block_size=16 authorized by controller 2026-12-17)",
    },
    DrafterCatalogEntry {
        model: "Qwen3.8-27B",
        drafter_name: "nvidia/Qwen3.8-27B-SoloSpec",
        kind: DrafterKind::SelfSpecLoRA,
        license: "NVIDIA Open Model Agreement (non-redistributable; external weights only)",
        block_len: 32,
        status: "Two-pass rank-128 LoRA (92.3M) + LiteTree (8.3M); Amendment 10 SS-0 queued after Arena B",
    },
    DrafterCatalogEntry {
        model: "Inkling-2-Mini",
        drafter_name: "incoai/Inkling-2-Mini-DFlash2",
        kind: DrafterKind::BlockDFlash2,
        license: "Apache-2.0 (verified HF rev 4f9088ea)",
        block_len: 8,
        status: "Public DFlash2 drafter verified; block_library reuse queued for W2 Inkling-2-Mini",
    },
    DrafterCatalogEntry {
        model: "DeepSeek-V4.1-Flash",
        drafter_name: "builtin-dspark-3block",
        kind: DrafterKind::BuiltinDSpark,
        license: "Model checkpoint license",
        block_len: 8,
        status: "Implemented in dsv41.rs (fast mode); disabled in attested until S2 exactness proof",
    },
    DrafterCatalogEntry {
        model: "Qwen3.8-Flash-Next",
        drafter_name: "builtin-mtp",
        kind: DrafterKind::BuiltinMtp,
        license: "Apache-2.0 (model checkpoint)",
        block_len: 4,
        status: "Gap: engine onboarding pending; shares Qwen3.8/Qwen4 MTP block contract",
    },
    DrafterCatalogEntry {
        model: "GLM-5.3-Flash",
        drafter_name: "builtin-mtp",
        kind: DrafterKind::BuiltinMtp,
        license: "MIT / Apache-2.0 (model checkpoint)",
        block_len: 4,
        status: "Gap: weights & engine onboarding pending (Bench S2 / Arena C)",
    },
    DrafterCatalogEntry {
        model: "Gemma-4-31B-IT",
        drafter_name: "none-published",
        kind: DrafterKind::BuiltinMtp,
        license: "Gemma Terms of Use",
        block_len: 1,
        status: "Gap: Gemma-4-31B-IT ships no built-in MTP head; external EAGLE/DFlash2 unverified",
    },
    DrafterCatalogEntry {
        model: "Kimi-K3.1",
        drafter_name: "builtin-mtp (unverified local weights)",
        kind: DrafterKind::BuiltinMtp,
        license: "Modified MIT",
        block_len: 4,
        status: "Gap: planned at Runs tier; weights not yet staged",
    },
    DrafterCatalogEntry {
        model: "MiniMax-M3.1-Flash",
        drafter_name: "builtin-mtp (unverified local weights)",
        kind: DrafterKind::BuiltinMtp,
        license: "Model checkpoint license",
        block_len: 4,
        status: "Gap: planned at Runs tier; weights not yet staged",
    },
    DrafterCatalogEntry {
        model: "Hy4",
        drafter_name: "builtin-mtp (unverified local weights)",
        kind: DrafterKind::BuiltinMtp,
        license: "Model checkpoint license",
        block_len: 4,
        status: "Gap: planned at Runs tier; weights not yet staged",
    },
];

/// Declarative DFlash2 block-drafter configuration matching `RadixArk/Qwen4-35B-A3B-Dflash2`.
#[derive(Debug, Clone, PartialEq)]
pub struct DFlash2Config {
    pub num_layers: usize,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub vocab_size: usize,
    pub sliding_window: usize,
    pub block_size: usize,
    pub mask_token_id: u32,
    pub conv_kernel_size: usize,
    pub conv_group_size: usize,
    pub selector_rank: usize,
    pub selector_top_k: usize,
    pub target_layer_ids: Vec<usize>,
    pub rms_norm_eps: f32,
    pub rope_theta: f32,
    pub is_causal: bool,
}

impl DFlash2Config {
    /// Canonical configuration for `RadixArk/Qwen4-35B-A3B-Dflash2` (verified against `config.json`).
    pub fn qwen4_35b_a3b_default() -> Self {
        Self {
            num_layers: 5,
            hidden_size: 2048,
            intermediate_size: 6144,
            num_attention_heads: 16,
            num_key_value_heads: 2,
            head_dim: 128,
            vocab_size: 248_320,
            sliding_window: 2048,
            block_size: 8,
            mask_token_id: 248_077,
            conv_kernel_size: 2,
            conv_group_size: 16,
            selector_rank: 256,
            selector_top_k: 16,
            target_layer_ids: vec![19, 23, 27, 31, 35],
            rms_norm_eps: 1e-6,
            rope_theta: 10_000_000.0,
            is_causal: true,
        }
    }

    /// Exact CPU `f64` reference for intra-block causal grouped convolution (`DFlashGroupedConv`).
    ///
    /// - `x`: `[num_rows, hidden_size]`
    /// - `delta`: `[num_rows, taps, num_groups]` (flattened row-major)
    /// - `base`: `[taps, hidden_size]` (flattened row-major)
    pub fn grouped_conv_cpu_f64(
        &self,
        x: &[f32],
        delta: &[f32],
        base: &[f32],
        num_rows: usize,
    ) -> Vec<f64> {
        let h = self.hidden_size;
        let gs = self.conv_group_size;
        let ng = h / gs;
        let taps = self.conv_kernel_size;
        let bs = self.block_size;
        let mut out = vec![0.0f64; num_rows * h];
        for row in 0..num_rows {
            let pos_in_blk = row % bs;
            for c in 0..h {
                let g = c / gs;
                let c0 = base[c] as f64 + delta[row * taps * ng + g] as f64;
                let mut acc = c0 * (x[row * h + c] as f64);
                for tap in 1..taps {
                    if pos_in_blk >= tap {
                        let ct = base[tap * h + c] as f64
                            + delta[(row * taps + tap) * ng + g] as f64;
                        acc += ct * (x[(row - tap) * h + c] as f64);
                    }
                }
                out[row * h + c] = acc;
            }
        }
        out
    }

    /// Exact CPU `f64` reference for `CandidateSelector` bigram edge scoring + greedy walk.
    ///
    /// Returns `(edge_scores [steps, top_k, top_k], chosen_tokens [steps])`.
    #[allow(clippy::too_many_arguments)]
    pub fn selector_score_and_walk_cpu_f64(
        &self,
        pred_codebook: &[f32],
        succ_codebook: &[f32],
        candidate_ids: &[u32],
        unary_logits: &[f32],
        hidden_proj: &[f32],
        anchor_token: u32,
        steps: usize,
    ) -> (Vec<f64>, Vec<u32>) {
        let k = self.selector_top_k;
        let r = self.selector_rank;
        let vocab = self.vocab_size;
        let mut edges = vec![0.0f64; steps * k * k];
        for s in 0..steps {
            let hid = &hidden_proj[s * r..(s + 1) * r];
            for p in 0..k {
                let pred_id = if s == 0 {
                    (anchor_token as usize).min(vocab - 1)
                } else {
                    (candidate_ids[(s - 1) * k + p] as usize).min(vocab - 1)
                };
                let pred_row = &pred_codebook[pred_id * r..(pred_id + 1) * r];
                for c in 0..k {
                    let cand_id = (candidate_ids[s * k + c] as usize).min(vocab - 1);
                    let succ_row = &succ_codebook[cand_id * r..(cand_id + 1) * r];
                    let mut dot = 0.0f64;
                    for ri in 0..r {
                        dot += (pred_row[ri] as f64) * (hid[ri] as f64) * (succ_row[ri] as f64);
                    }
                    edges[(s * k + p) * k + c] = (unary_logits[s * k + c] as f64) + dot;
                }
            }
        }
        let mut chosen = Vec::with_capacity(steps);
        let mut prev_idx = 0usize;
        for s in 0..steps {
            let row = &edges[(s * k + prev_idx) * k..(s * k + prev_idx + 1) * k];
            let mut best_c = 0usize;
            let mut best_v = f64::NEG_INFINITY;
            for (c, &v) in row.iter().enumerate() {
                if v > best_v {
                    best_v = v;
                    best_c = c;
                }
            }
            chosen.push(candidate_ids[s * k + best_c]);
            prev_idx = best_c;
        }
        (edges, chosen)
    }
}

/// MTP input fusion block (`cat(RMSNorm(emb, w_e), RMSNorm(h, w_h))`).
#[derive(Debug, Clone, Copy)]
pub struct MtpDraftFuseBlock {
    pub hidden_size: u32,
    pub eps: f32,
}

impl MtpDraftFuseBlock {
    pub const fn new(hidden_size: u32, eps: f32) -> Self {
        Self { hidden_size, eps }
    }

    /// Execute fused MTP embedding+hidden norm-concat on GPU (`[m, 2 * hidden_size]`).
    #[allow(clippy::too_many_arguments)]
    pub fn forward_gpu(
        &self,
        nv: &CocoonNvBackend,
        d_emb: CuDevicePtr,
        d_h: CuDevicePtr,
        d_w_emb: CuDevicePtr,
        d_w_h: CuDevicePtr,
        d_out_2h: CuDevicePtr,
        m: u32,
        stream: CuStream,
    ) -> Result<(), BackendError> {
        let h = self.hidden_size;
        let stride_bytes = (2u64 * (h as u64)) * 4;
        let half_bytes = (h as u64) * 4;
        for row in 0..m {
            let row_off = (row as u64) * half_bytes;
            let dst_base = d_out_2h + (row as u64) * stride_bytes;
            nv.launch_g4_rmsnorm(d_emb + row_off, d_w_emb, dst_base, 1, h, self.eps, stream)?;
            nv.launch_g4_rmsnorm(d_h + row_off, d_w_h, dst_base + half_bytes, 1, h, self.eps, stream)?;
        }
        Ok(())
    }

    /// Execute on-device MTP chain step (argmax + BF16 embed gather + pos increment).
    #[allow(clippy::too_many_arguments)]
    pub fn chain_step_gpu(
        &self,
        nv: &CocoonNvBackend,
        d_am_vals: CuDevicePtr,
        d_am_idxs: CuDevicePtr,
        d_emb_bf16: CuDevicePtr,
        d_out_emb: CuDevicePtr,
        d_pos_u32: CuDevicePtr,
        d_draft_ids: CuDevicePtr,
        slot_idx: u32,
        vocab: u32,
        stream: CuStream,
    ) -> Result<(), BackendError> {
        nv.launch_q4_mtp_chain_step(
            d_am_vals,
            d_am_idxs,
            d_emb_bf16,
            d_out_emb,
            d_pos_u32,
            d_draft_ids,
            slot_idx,
            self.hidden_size,
            vocab,
            stream,
        )
    }

    /// Exact CPU `f64` reference matching `q4_mtp_norm_cat_f32` (`[m, 2*H]`).
    pub fn forward_cpu_f64(
        &self,
        emb: &[f32],
        h_in: &[f32],
        w_emb: &[f32],
        w_h: &[f32],
        m: usize,
    ) -> Vec<f64> {
        let h = self.hidden_size as usize;
        let eps = self.eps as f64;
        let mut out = vec![0.0f64; m * 2 * h];
        for r in 0..m {
            let mut se = 0.0f64;
            let mut sh = 0.0f64;
            for c in 0..h {
                let ve = emb[r * h + c] as f64;
                let vh = h_in[r * h + c] as f64;
                se += ve * ve;
                sh += vh * vh;
            }
            let ie = 1.0 / (se / (h as f64) + eps).sqrt();
            let ih = 1.0 / (sh / (h as f64) + eps).sqrt();
            for c in 0..h {
                out[r * 2 * h + c] = (emb[r * h + c] as f64) * ie * (w_emb[c] as f64);
                out[r * 2 * h + h + c] = (h_in[r * h + c] as f64) * ih * (w_h[c] as f64);
            }
        }
        out
    }

    /// Measure MTP norm-cat bandwidth on GPU.
    pub fn microbench_gpu(
        &self,
        nv: &CocoonNvBackend,
        d_emb: CuDevicePtr,
        d_h: CuDevicePtr,
        d_w_emb: CuDevicePtr,
        d_w_h: CuDevicePtr,
        d_out_2h: CuDevicePtr,
        m: u32,
        iters: u32,
        stream: CuStream,
    ) -> Result<BlockMicrobench, BackendError> {
        self.forward_gpu(nv, d_emb, d_h, d_w_emb, d_w_h, d_out_2h, m, stream)?;
        nv.drv.sync_stream(stream)?;
        let t0 = std::time::Instant::now();
        for _ in 0..iters {
            self.forward_gpu(nv, d_emb, d_h, d_w_emb, d_w_h, d_out_2h, m, stream)?;
        }
        nv.drv.sync_stream(stream)?;
        let elapsed_ns = (t0.elapsed().as_nanos() as u64) / (iters.max(1) as u64);
        let bytes = (4u64 * (m as u64) * (self.hidden_size as u64) + 2u64 * (self.hidden_size as u64)) * 4;
        let flops = 8u64 * (m as u64) * (self.hidden_size as u64);
        Ok(BlockMicrobench {
            block: "draft",
            op: "mtp_norm_cat",
            bytes_moved: bytes,
            flops,
            elapsed_ns,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cpu_f64_mtp_norm_cat_row_independence() {
        let blk = MtpDraftFuseBlock::new(64, 1e-6);
        let we: Vec<f32> = (0..64).map(|i| 0.7 + (i as f32) * 0.01).collect();
        let wh: Vec<f32> = (0..64).map(|i| 1.2 - (i as f32) * 0.005).collect();
        let e0: Vec<f32> = (0..64).map(|i| ((i * 11) % 23) as f32 * 0.1 - 1.1).collect();
        let h0: Vec<f32> = (0..64).map(|i| ((i * 7) % 19) as f32 * 0.1 - 0.8).collect();
        let ref1 = blk.forward_cpu_f64(&e0, &h0, &we, &wh, 1);

        let mut be = vec![0.0f32; 4 * 64];
        let mut bh = vec![0.0f32; 4 * 64];
        be[2 * 64..3 * 64].copy_from_slice(&e0);
        bh[2 * 64..3 * 64].copy_from_slice(&h0);
        let out = blk.forward_cpu_f64(&be, &bh, &we, &wh, 4);
        for c in 0..128 {
            assert_eq!(out[2 * 128 + c].to_bits(), ref1[c].to_bits());
        }
    }

    #[test]
    fn drafter_catalog_respects_block_len_cap_and_dflash2_cpu_refs() {
        for entry in DRAFTER_CATALOG {
            let cap = if entry.kind == DrafterKind::SelfSpecLoRA {
                MAX_SELFSPEC_BLOCK_LEN
            } else {
                MAX_DRAFTER_BLOCK_LEN
            };
            assert!(
                entry.block_len >= 1 && entry.block_len <= cap,
                "drafter {} exceeds max block len {}",
                entry.drafter_name,
                cap
            );
        }
        let mut cfg = DFlash2Config::qwen4_35b_a3b_default();
        assert_eq!(cfg.target_layer_ids, vec![19, 23, 27, 31, 35]);
        assert_eq!(cfg.block_size, 8);
        assert_eq!(cfg.mask_token_id, 248_077);

        // Verify grouped_conv block-boundary causality (row 8 starts a fresh block; must not read row 7!)
        cfg.hidden_size = 32;
        cfg.conv_group_size = 16;
        cfg.block_size = 4;
        let ng = cfg.hidden_size / cfg.conv_group_size;
        let base = vec![1.0f32; cfg.conv_kernel_size * cfg.hidden_size];
        let delta = vec![0.25f32; 8 * cfg.conv_kernel_size * ng];
        let mut x1 = vec![0.5f32; 8 * cfg.hidden_size];
        let mut x2 = x1.clone();
        // Perturb block 0 heavily; block 1 (rows 4..8) must remain 100% bit-identical!
        for v in &mut x2[0..4 * cfg.hidden_size] {
            *v = -99.0;
        }
        let y1 = cfg.grouped_conv_cpu_f64(&x1, &delta, &base, 8);
        let y2 = cfg.grouped_conv_cpu_f64(&x2, &delta, &base, 8);
        for i in (4 * cfg.hidden_size)..(8 * cfg.hidden_size) {
            assert_eq!(y1[i].to_bits(), y2[i].to_bits(), "cross-block leak at {i}");
        }
        x1[0] = 0.5;

        // Verify CandidateSelector walk selects exact highest-edge path across 3 steps
        cfg.vocab_size = 16;
        cfg.selector_rank = 4;
        cfg.selector_top_k = 2;
        let pred_cb = vec![1.0f32; cfg.vocab_size * cfg.selector_rank];
        let mut succ_cb = vec![0.0f32; cfg.vocab_size * cfg.selector_rank];
        // Boost token 7 at step 0, token 11 at step 1, token 3 at step 2
        for ri in 0..4 {
            succ_cb[7 * 4 + ri] = 2.0;
            succ_cb[11 * 4 + ri] = 3.0;
            succ_cb[3 * 4 + ri] = 4.0;
        }
        let cand_ids = vec![5u32, 7, 11, 2, 1, 3];
        let unary = vec![0.1f32, 0.1, 0.1, 0.1, 0.1, 0.1];
        let hid = vec![1.0f32; 3 * cfg.selector_rank];
        let (_edges, chosen) = cfg.selector_score_and_walk_cpu_f64(
            &pred_cb, &succ_cb, &cand_ids, &unary, &hid, 9, 3,
        );
        assert_eq!(chosen, vec![7, 11, 3]);
    }
}
