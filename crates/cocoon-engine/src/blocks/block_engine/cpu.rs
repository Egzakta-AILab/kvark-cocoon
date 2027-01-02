//! Exact CPU `f64` `ModelSpec` execution & `CpuPagedKvPool` for Factory F3 verification.
//!
//! Mirrors the exact layer graph, 64-token paged KV pool, GDN+Conv1D recurrent states,
//! continuous batching, and `PreemptedSlotRamState` byte-exact preemption save/restore of
//! GPU `BlockEngine` so every F3 block combination can be deterministically verified on CPU.

use super::config::{BlockExecutionPlan, BlockLayerRoute, BlockModelConfig, BlockMoeScoring};
use crate::blocks::norms::RmsNormKind;
use crate::blocks::paged_batch::{
    PreemptedFullLayerRam, PreemptedSlotRamState, KV_BLOCK_TOKENS,
};
use crate::model_spec::{LayerFfnKind, ModelSpec};
use cocoon_core::BackendError;
use std::collections::BTreeMap;
use std::fs;
use std::path::Path;

/// Exact CPU mirror of `PagedKvPool` (`KV_BLOCK_TOKENS = 64`), storing f32 K/V bytes per physical block.
pub struct CpuPagedKvPool {
    pub max_batch: usize,
    pub max_seq: usize,
    pub max_blocks_per_slot: usize,
    pub num_phys_blocks: usize,
    pub num_attn_layers: usize,
    pub k_stride: usize,
    pub v_stride: usize,
    pub layer_k_strides: Vec<usize>,
    pub layer_v_strides: Vec<usize>,
    /// `[layer][phys_block][KV_BLOCK_TOKENS * layer_k_strides[layer]]`
    k_blocks: Vec<Vec<Vec<f32>>>,
    /// `[layer][phys_block][KV_BLOCK_TOKENS * layer_v_strides[layer]]`
    v_blocks: Vec<Vec<Vec<f32>>>,
    /// Optional sparse GQA indexer key pools `[layer][phys_block][KV_BLOCK_TOKENS * idx_stride]`
    idx_stride: usize,
    idx_k_blocks: Vec<Vec<Vec<f32>>>,
    host_tables: Vec<Vec<u32>>,
    free_blocks: Vec<u32>,
}

impl CpuPagedKvPool {
    pub fn new(
        max_batch: usize,
        max_seq: usize,
        num_attn_layers: usize,
        nkv: usize,
        head_dim: usize,
        num_phys_blocks: usize,
    ) -> Self {
        let stride = nkv * head_dim;
        Self::new_with_strides(max_batch, max_seq, num_attn_layers, stride, stride, num_phys_blocks)
    }

    pub fn new_with_strides(
        max_batch: usize,
        max_seq: usize,
        num_attn_layers: usize,
        k_stride: usize,
        v_stride: usize,
        num_phys_blocks: usize,
    ) -> Self {
        let max_blocks_per_slot = max_seq.div_ceil(KV_BLOCK_TOKENS);
        let k_elems = KV_BLOCK_TOKENS * k_stride.max(1);
        let v_elems = KV_BLOCK_TOKENS * v_stride.max(1);
        let k_blocks = (0..num_attn_layers)
            .map(|_| vec![vec![0.0f32; k_elems]; num_phys_blocks])
            .collect();
        let v_blocks = (0..num_attn_layers)
            .map(|_| vec![vec![0.0f32; v_elems]; num_phys_blocks])
            .collect();
        let free_blocks = (0..num_phys_blocks as u32).rev().collect();
        let ks = k_stride.max(1);
        let vs = v_stride.max(1);
        Self {
            max_batch,
            max_seq,
            max_blocks_per_slot,
            num_phys_blocks,
            num_attn_layers,
            k_stride: ks,
            v_stride: vs,
            layer_k_strides: vec![ks; num_attn_layers],
            layer_v_strides: vec![vs; num_attn_layers],
            k_blocks,
            v_blocks,
            idx_stride: 0,
            idx_k_blocks: Vec::new(),
            host_tables: vec![Vec::new(); max_batch],
            free_blocks,
        }
    }

    pub fn enable_idx_k(&mut self, idx_stride: usize) {
        if idx_stride == 0 {
            return;
        }
        self.idx_stride = idx_stride;
        let elems = KV_BLOCK_TOKENS * idx_stride;
        self.idx_k_blocks = (0..self.num_attn_layers)
            .map(|_| vec![vec![0.0f32; elems]; self.num_phys_blocks])
            .collect();
    }

    fn write_idx_k(&mut self, attn_idx: usize, sid: usize, pos: usize, k: &[f32]) {
        if self.idx_stride == 0 || k.is_empty() {
            return;
        }
        let blk_idx = pos / KV_BLOCK_TOKENS;
        let off_tok = pos % KV_BLOCK_TOKENS;
        let pb = self.host_tables[sid][blk_idx] as usize;
        let base = off_tok * self.idx_stride;
        self.idx_k_blocks[attn_idx][pb][base..base + k.len()].copy_from_slice(k);
    }

    fn read_idx_k(&self, attn_idx: usize, sid: usize, pos: usize) -> &[f32] {
        let blk_idx = pos / KV_BLOCK_TOKENS;
        let off_tok = pos % KV_BLOCK_TOKENS;
        let pb = self.host_tables[sid][blk_idx] as usize;
        let base = off_tok * self.idx_stride;
        &self.idx_k_blocks[attn_idx][pb][base..base + self.idx_stride]
    }

    pub fn new_hetero(
        max_batch: usize,
        max_seq: usize,
        layer_specs: &[(usize, usize)],
        num_phys_blocks: usize,
    ) -> Self {
        let num_attn_layers = layer_specs.len();
        let max_blocks_per_slot = max_seq.div_ceil(KV_BLOCK_TOKENS);
        let strides: Vec<usize> = layer_specs.iter().map(|&(nkv, hd)| (nkv * hd).max(1)).collect();
        let k_blocks = strides
            .iter()
            .map(|&st| vec![vec![0.0f32; KV_BLOCK_TOKENS * st]; num_phys_blocks])
            .collect();
        let v_blocks = strides
            .iter()
            .map(|&st| vec![vec![0.0f32; KV_BLOCK_TOKENS * st]; num_phys_blocks])
            .collect();
        let max_st = strides.iter().copied().max().unwrap_or(1);
        let free_blocks = (0..num_phys_blocks as u32).rev().collect();
        Self {
            max_batch,
            max_seq,
            max_blocks_per_slot,
            num_phys_blocks,
            num_attn_layers,
            k_stride: max_st,
            v_stride: max_st,
            layer_k_strides: strides.clone(),
            layer_v_strides: strides,
            k_blocks,
            v_blocks,
            idx_stride: 0,
            idx_k_blocks: Vec::new(),
            host_tables: vec![Vec::new(); max_batch],
            free_blocks,
        }
    }

    pub fn stats(&self) -> (usize, usize) {
        (self.num_phys_blocks, self.free_blocks.len())
    }

    pub fn slot_blocks_held(&self, sid: usize) -> usize {
        self.host_tables.get(sid).map(|t| t.len()).unwrap_or(0)
    }

    pub fn ensure_tokens(&mut self, sid: usize, total_tokens: usize) -> Result<(), BackendError> {
        let need_blks = total_tokens.div_ceil(KV_BLOCK_TOKENS);
        if need_blks > self.max_blocks_per_slot {
            return Err(BackendError::Shape(format!(
                "CpuPagedKvPool slot {sid} needs {need_blks} blocks > max_blocks_per_slot {}",
                self.max_blocks_per_slot
            )));
        }
        let cur = self.host_tables[sid].len();
        if need_blks <= cur {
            return Ok(());
        }
        let add = need_blks - cur;
        if self.free_blocks.len() < add {
            return Err(BackendError::Device(format!(
                "CpuPagedKvPool out of physical blocks (need {add}, free {})",
                self.free_blocks.len()
            )));
        }
        for _ in 0..add {
            let blk = self.free_blocks.pop().unwrap();
            self.host_tables[sid].push(blk);
        }
        Ok(())
    }

    pub fn free_slot(&mut self, sid: usize) {
        if sid < self.host_tables.len() {
            while let Some(blk) = self.host_tables[sid].pop() {
                self.free_blocks.push(blk);
            }
        }
    }

    fn write_kv(&mut self, attn_idx: usize, sid: usize, pos: usize, k: &[f32], v: &[f32]) {
        let blk_idx = pos / KV_BLOCK_TOKENS;
        let off_tok = pos % KV_BLOCK_TOKENS;
        let pb = self.host_tables[sid][blk_idx] as usize;
        let ks = self.layer_k_strides[attn_idx];
        let k_base = off_tok * ks;
        self.k_blocks[attn_idx][pb][k_base..k_base + k.len()].copy_from_slice(k);
        if !v.is_empty() {
            let vs = self.layer_v_strides[attn_idx];
            let v_base = off_tok * vs;
            self.v_blocks[attn_idx][pb][v_base..v_base + v.len()].copy_from_slice(v);
        }
    }

    fn read_kv(&self, attn_idx: usize, sid: usize, pos: usize) -> (&[f32], &[f32]) {
        let blk_idx = pos / KV_BLOCK_TOKENS;
        let off_tok = pos % KV_BLOCK_TOKENS;
        let pb = self.host_tables[sid][blk_idx] as usize;
        let ks = self.layer_k_strides[attn_idx];
        let vs = self.layer_v_strides[attn_idx];
        let k_base = off_tok * ks;
        let v_base = off_tok * vs;
        (
            &self.k_blocks[attn_idx][pb][k_base..k_base + ks],
            &self.v_blocks[attn_idx][pb][v_base..v_base + vs],
        )
    }

    pub fn save_slot_to_ram(&self, sid: usize) -> Vec<PreemptedFullLayerRam> {
        let blks = self.host_tables.get(sid).map(|v| v.as_slice()).unwrap_or(&[]);
        if blks.is_empty() {
            return Vec::new();
        }
        let mut out = Vec::with_capacity(self.num_attn_layers);
        for l in 0..self.num_attn_layers {
            let mut kb = Vec::with_capacity(blks.len());
            let mut vb = Vec::with_capacity(blks.len());
            let mut ib = Vec::with_capacity(if self.idx_stride > 0 { blks.len() } else { 0 });
            for &pb in blks {
                kb.push(f32_slice_to_bytes(&self.k_blocks[l][pb as usize]));
                vb.push(f32_slice_to_bytes(&self.v_blocks[l][pb as usize]));
                if self.idx_stride > 0 {
                    ib.push(f32_slice_to_bytes(&self.idx_k_blocks[l][pb as usize]));
                }
            }
            out.push(PreemptedFullLayerRam {
                k_blocks: kb,
                v_blocks: vb,
                k_scale_blocks: Vec::new(),
                v_scale_blocks: Vec::new(),
                qsa_k_blocks: ib,
                qsa_raw_k_tail: Vec::new(),
            });
        }
        out
    }

    pub fn restore_slot_from_ram(
        &mut self,
        sid: usize,
        total_tokens: usize,
        layers: &[PreemptedFullLayerRam],
    ) -> Result<(), BackendError> {
        self.free_slot(sid);
        self.ensure_tokens(sid, total_tokens)?;
        let blks = self.host_tables[sid].clone();
        if layers.len() != self.num_attn_layers {
            return Err(BackendError::Shape(format!(
                "CpuPagedKvPool restore layer mismatch: {} vs {}",
                layers.len(),
                self.num_attn_layers
            )));
        }
        for (l, lram) in layers.iter().enumerate() {
            if lram.k_blocks.len() != blks.len() || lram.v_blocks.len() != blks.len() {
                return Err(BackendError::Shape("CpuPagedKvPool restore block count mismatch".into()));
            }
            for (bi, &pb) in blks.iter().enumerate() {
                bytes_to_f32_slice(&lram.k_blocks[bi], &mut self.k_blocks[l][pb as usize])?;
                bytes_to_f32_slice(&lram.v_blocks[bi], &mut self.v_blocks[l][pb as usize])?;
                if self.idx_stride > 0 && bi < lram.qsa_k_blocks.len() {
                    bytes_to_f32_slice(&lram.qsa_k_blocks[bi], &mut self.idx_k_blocks[l][pb as usize])?;
                }
            }
        }
        Ok(())
    }
}

fn f32_slice_to_bytes(src: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(src.len() * 4);
    for &v in src {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

fn bytes_to_f32_slice(src: &[u8], dst: &mut [f32]) -> Result<(), BackendError> {
    if src.len() != dst.len() * 4 {
        return Err(BackendError::Shape(format!(
            "byte length mismatch: {} vs {}",
            src.len(),
            dst.len() * 4
        )));
    }
    for (i, chunk) in src.chunks_exact(4).enumerate() {
        dst[i] = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
    }
    Ok(())
}

struct SplitMix64(u64);
impl SplitMix64 {
    fn next_f32(&mut self, scale: f32) -> f32 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^= z >> 31;
        let u = ((z >> 40) as f32) / ((1u32 << 24) as f32);
        (u * 2.0 - 1.0) * scale
    }
    fn vec(&mut self, n: usize, scale: f32) -> Vec<f32> {
        (0..n).map(|_| self.next_f32(scale)).collect()
    }
}

struct CpuAttnWeights {
    wq: Vec<f32>,
    wk: Option<Vec<f32>>,
    wv: Option<Vec<f32>>,
    wo: Vec<f32>,
    q_norm: Option<Vec<f32>>,
    k_norm: Option<Vec<f32>>,
    dsa: Option<CpuDsaIndexerWeights>,
}

struct CpuGdpWeights {
    w_qkv: Vec<f32>,
    w_z: Vec<f32>,
    w_a: Vec<f32>,
    w_b: Vec<f32>,
    conv_w: Vec<f32>,
    a_log: Vec<f32>,
    dt_bias: Vec<f32>,
    norm_w: Vec<f32>,
    wo: Vec<f32>,
}

struct CpuWideResWeights {
    mixer_read: Vec<f32>,
    mixer_retain: Vec<f32>,
    mixer_write: Vec<f32>,
    ffn_read: Vec<f32>,
    ffn_retain: Vec<f32>,
    ffn_write: Vec<f32>,
    shortcut_read: Option<Vec<f32>>,
    // Raw logits when `cfg.megatron_naming == true` (for exact Mistral 5 params.json serialization)
    mixer_read_logit: Vec<f32>,
    mixer_retain_logit: Vec<f32>,
    mixer_write_logit: Vec<f32>,
    ffn_read_logit: Vec<f32>,
    ffn_retain_logit: Vec<f32>,
    ffn_write_logit: Vec<f32>,
    shortcut_read_logit: Vec<f32>,
}

struct CpuPleLayerWeights {
    input_gate: Vec<f32>,
    projection: Vec<f32>,
    post_norm: Vec<f32>,
}

struct CpuParallelDenseWeights {
    dense: CpuDenseMlp,
    post_ffn_norm_1: Vec<f32>,
    pre_ffn_norm_2: Vec<f32>,
    post_ffn_norm_2: Vec<f32>,
}

struct CpuGdnWeights {
    w_qkv: Vec<f32>,
    w_z: Vec<f32>,
    w_a: Vec<f32>,
    w_b: Vec<f32>,
    conv_w: Vec<f32>,
    a_log: Vec<f32>,
    dt_bias: Vec<f32>,
    norm_w: Vec<f32>,
    wo: Vec<f32>,
}

struct CpuDsaIndexerWeights {
    q_input_norm_w: Option<Vec<f32>>,
    q_input_norm_b: Option<Vec<f32>>,
    wq_b: Vec<f32>,
    wk: Vec<f32>,
    k_norm_w: Vec<f32>,
    k_norm_b: Vec<f32>,
    weights_proj: Vec<f32>,
}

struct CpuMlaWeights {
    q_a_proj: Option<Vec<f32>>,
    q_a_norm: Option<Vec<f32>>,
    q_b_or_proj: Vec<f32>,
    kv_a_proj_with_mqa: Vec<f32>,
    kv_a_norm: Vec<f32>,
    kv_b_proj: Vec<f32>,
    wo: Vec<f32>,
    dsa: Option<CpuDsaIndexerWeights>,
}

struct CpuKdaWeights {
    wq: Vec<f32>,
    wk: Vec<f32>,
    wv: Vec<f32>,
    q_conv_w: Vec<f32>,
    k_conv_w: Vec<f32>,
    v_conv_w: Vec<f32>,
    f_a_proj: Vec<f32>,
    f_b_proj: Vec<f32>,
    b_proj: Vec<f32>,
    g_a_proj: Vec<f32>,
    g_b_proj: Vec<f32>,
    a_log: Vec<f32>,
    dt_bias: Vec<f32>,
    o_norm: Vec<f32>,
    wo: Vec<f32>,
}

struct CpuLightningWeights {
    w_qkv: Vec<f32>,
    w_output_gate: Vec<f32>,
    norm_w: Vec<f32>,
    wo: Vec<f32>,
}

enum CpuMixerWeights {
    None,
    Attn(CpuAttnWeights),
    Mla(CpuMlaWeights),
    Gdn(CpuGdnWeights),
    Gdp(CpuGdpWeights),
    Kda(CpuKdaWeights),
    Lightning(CpuLightningWeights),
    Mamba2(super::b6_mamba2::CpuMamba2Weights),
}

struct CpuDenseMlp {
    w_gate: Vec<f32>,
    w_up: Vec<f32>,
    w_down: Vec<f32>,
}

struct CpuMoeWeights {
    w_router: Vec<f32>,
    router_scale: Option<Vec<f32>>,
    per_expert_scale: Option<Vec<f32>>,
    router_bias: Option<Vec<f32>>,
    latent_down: Option<Vec<f32>>,
    latent_norm: Option<Vec<f32>>,
    latent_up: Option<Vec<f32>>,
    shortcut_norm: Option<Vec<f32>>,
    experts: Vec<CpuDenseMlp>,
    shared: Option<CpuDenseMlp>,
    parallel_dense: Option<CpuParallelDenseWeights>,
}

enum CpuFfnWeights {
    None,
    Dense(CpuDenseMlp),
    Moe(CpuMoeWeights),
}

struct CpuLayerWeights {
    attn_norm: Vec<f32>,
    post_attn_norm: Option<Vec<f32>>,
    mlp_norm: Vec<f32>,
    post_ffn_norm: Option<Vec<f32>>,
    mixer: CpuMixerWeights,
    ffn: CpuFfnWeights,
    ple: Option<CpuPleLayerWeights>,
    wide_res: Option<CpuWideResWeights>,
    layer_scalar: f32,
}

/// Deterministic CPU `ModelSpec` model supporting all F3/B1/B2/B3/B4 mixers, FFNs, and formats.
pub struct CpuBlockModel {
    pub cfg: BlockModelConfig,
    pub spec: ModelSpec,
    pub plan: BlockExecutionPlan,
    embed: Vec<f32>,
    ple_embed: Option<Vec<f32>>,
    ple_model_proj: Option<Vec<f32>>,
    ple_proj_norm: Option<Vec<f32>>,
    final_wide_read: Option<Vec<f32>>,
    final_wide_read_logit: Option<Vec<f32>>,
    final_norm: Vec<f32>,
    lm_head: Vec<f32>,
    layers: Vec<CpuLayerWeights>,
}

impl CpuBlockModel {
    pub fn synthetic_deterministic(cfg: BlockModelConfig, seed: u64) -> Self {
        let spec = cfg.to_model_spec();
        let plan = BlockExecutionPlan::from_spec(&spec, &cfg).expect("valid synthetic F3 spec");
        let mut rng = SplitMix64(seed);
        let h = cfg.hidden_size;
        let sc = 1.0 / (h as f32).sqrt();
        let embed = rng.vec(cfg.vocab_size * h, 0.25);
        let (ple_embed, ple_model_proj, ple_proj_norm) = if cfg.has_ple() {
            let dp = cfg.hidden_size_per_layer_input;
            let tot_ple = cfg.num_hidden_layers * dp;
            (
                Some(rng.vec(cfg.vocab_size_per_layer_input * tot_ple, 0.15)),
                Some(rng.vec(tot_ple * h, sc)),
                Some(vec![1.0f32; dp]),
            )
        } else {
            (None, None, None)
        };
        let final_norm = vec![1.0f32; h];
        let lm_head = if cfg.tie_word_embeddings {
            embed.clone()
        } else {
            rng.vec(cfg.vocab_size * h, sc)
        };
        let (final_wide_read, final_wide_read_logit) = if cfg.has_wide_residual() {
            let w = cfg.num_residuals;
            if cfg.megatron_naming {
                let logits: Vec<f32> = (0..w).map(|r| 0.5f32 - 0.35 * (r as f32)).collect();
                let eff: Vec<f32> = logits.iter().map(|&x| 1.0f32 / (1.0f32 + (-x).exp())).collect();
                (Some(eff), Some(logits))
            } else {
                (
                    Some((0..w).map(|r| if r == 0 { 0.7f32 } else { 0.3 / ((w - 1) as f32) }).collect()),
                    None,
                )
            }
        } else {
            (None, None)
        };
        let quant = cfg.quant;
        let meg_mxfp8 = cfg.megatron_naming && matches!(quant, crate::model_spec::QuantScheme::MxFp4 | crate::model_spec::QuantScheme::MxFp8);
        let round_mat = |vals: Vec<f32>, rows: usize, cols: usize| -> Vec<f32> {
            if meg_mxfp8 && cols.is_multiple_of(32) {
                let (q, sc) = quantize_mxfp8_matrix(&vals, rows, cols);
                return dequantize_mxfp8_matrix(&q, &sc, rows, cols);
            }
            match quant {
                crate::model_spec::QuantScheme::Fp8Block128 => {
                    let (q, sc) = quantize_fp8_b128_matrix(&vals, rows, cols);
                    dequantize_fp8_b128_matrix(&q, &sc, rows, cols)
                }
                crate::model_spec::QuantScheme::NvFp4Group16 if cols.is_multiple_of(16) => {
                    let (pk, sc, s2) = quantize_nvfp4_matrix(&vals, rows, cols);
                    dequantize_nvfp4_matrix(&pk, &sc, s2, rows, cols)
                }
                crate::model_spec::QuantScheme::MxFp4 if cols.is_multiple_of(32) => {
                    let (pk, sc) = quantize_mxfp4_matrix(&vals, rows, cols);
                    dequantize_mxfp4_matrix(&pk, &sc, rows, cols)
                }
                crate::model_spec::QuantScheme::MxFp8 if cols.is_multiple_of(32) => {
                    let (q, sc) = quantize_mxfp8_matrix(&vals, rows, cols);
                    dequantize_mxfp8_matrix(&q, &sc, rows, cols)
                }
                _ => vals,
            }
        };
        let round_per_tensor_fp8 = |vals: Vec<f32>, rows: usize, cols: usize| -> Vec<f32> {
            let (q, s) = quantize_per_tensor_fp8_matrix(&vals, rows, cols);
            dequantize_per_tensor_fp8_matrix(&q, s, rows, cols)
        };
        let round_expert_mxfp4 = |vals: Vec<f32>, rows: usize, cols: usize| -> Vec<f32> {
            if matches!(quant, crate::model_spec::QuantScheme::MxFp4) && cols.is_multiple_of(32) {
                let (pk, sc) = quantize_mxfp4_matrix(&vals, rows, cols);
                dequantize_mxfp4_matrix(&pk, &sc, rows, cols)
            } else {
                round_mat(vals, rows, cols)
            }
        };
        let lm_head = if cfg.nemotron_naming && !cfg.tie_word_embeddings && quant == crate::model_spec::QuantScheme::NvFp4Group16 && h.is_multiple_of(16) {
            round_mat(lm_head, cfg.vocab_size, h)
        } else {
            lm_head
        };
        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        for (l, node) in spec.layers.iter().enumerate() {
            let attn_norm = vec![1.0f32; h];
            let post_attn_norm = if cfg.sandwich_norms { Some(vec![1.0f32; h]) } else { None };
            let mlp_norm = vec![1.0f32; h];
            let post_ffn_norm = if cfg.sandwich_norms { Some(vec![1.0f32; h]) } else { None };
            let mixer = match plan.routes[l] {
                BlockLayerRoute::None => CpuMixerWeights::None,
                BlockLayerRoute::Attention {
                    is_full,
                    head_dim: l_hd,
                    nkv: l_nkv,
                    kv_shared,
                    has_sparse_idx,
                    ..
                } => {
                    let qd = cfg.num_attention_heads * l_hd;
                    let kvd = l_nkv * l_hd;
                    let sc_o = 1.0 / (qd as f32).sqrt();
                    let wk = if kv_shared {
                        None
                    } else {
                        Some(round_mat(rng.vec(kvd * h, sc), kvd, h))
                    };
                    let wv = if kv_shared || (is_full && cfg.attention_k_eq_v) {
                        None
                    } else {
                        Some(round_mat(rng.vec(kvd * h, sc), kvd, h))
                    };
                    let q_norm = if cfg.qk_norm_per_layer {
                        Some((0..qd).map(|i| 0.9 + 0.2 * (((i * 7) % 11) as f32 / 10.0)).collect())
                    } else if cfg.use_v_norm {
                        Some(vec![1.0f32; l_hd])
                    } else {
                        None
                    };
                    let k_norm = if kv_shared {
                        None
                    } else if cfg.qk_norm_per_layer {
                        Some((0..kvd).map(|i| 0.9 + 0.2 * (((i * 5) % 11) as f32 / 10.0)).collect())
                    } else if cfg.use_v_norm {
                        Some(vec![1.0f32; l_hd])
                    } else {
                        None
                    };
                    let dsa = if has_sparse_idx {
                        Some(CpuDsaIndexerWeights {
                            q_input_norm_w: if cfg.megatron_naming { Some(vec![1.0f32; h]) } else { None },
                            q_input_norm_b: if cfg.megatron_naming { Some(rng.vec(h, 0.05)) } else { None },
                            wq_b: round_mat(
                                rng.vec(cfg.index_n_heads * cfg.index_head_dim * h, sc),
                                cfg.index_n_heads * cfg.index_head_dim,
                                h,
                            ),
                            wk: if cfg.megatron_naming {
                                rng.vec(cfg.index_head_dim * h, sc)
                            } else {
                                round_mat(rng.vec(cfg.index_head_dim * h, sc), cfg.index_head_dim, h)
                            },
                            k_norm_w: vec![1.0f32; cfg.index_head_dim],
                            k_norm_b: rng.vec(cfg.index_head_dim, 0.05),
                            weights_proj: if cfg.megatron_naming {
                                rng.vec(cfg.index_n_heads * h, sc)
                            } else {
                                round_mat(rng.vec(cfg.index_n_heads * h, sc), cfg.index_n_heads, h)
                            },
                        })
                    } else {
                        None
                    };
                    CpuMixerWeights::Attn(CpuAttnWeights {
                        wq: round_mat(rng.vec(qd * h, sc), qd, h),
                        wk,
                        wv,
                        wo: round_mat(rng.vec(h * qd, sc_o), h, qd),
                        q_norm,
                        k_norm,
                        dsa,
                    })
                }
                BlockLayerRoute::LatentMla { has_dsa, .. } => {
                    let nq = cfg.num_attention_heads;
                    let r_kv = cfg.kv_lora_rank;
                    let d_nope = cfg.qk_nope_head_dim;
                    let d_rope = cfg.qk_rope_head_dim;
                    let d_v = cfg.v_head_dim;
                    let (q_a_proj, q_a_norm, q_b_or_proj) = if cfg.q_lora_rank > 0 {
                        let sc_q = 1.0 / (cfg.q_lora_rank as f32).sqrt();
                        (
                            Some(rng.vec(cfg.q_lora_rank * h, sc)),
                            Some(vec![1.0f32; cfg.q_lora_rank]),
                            rng.vec(nq * (d_nope + d_rope) * cfg.q_lora_rank, sc_q),
                        )
                    } else {
                        (None, None, rng.vec(nq * (d_nope + d_rope) * h, sc))
                    };
                    let sc_r = 1.0 / (r_kv as f32).sqrt();
                    let sc_v = 1.0 / ((nq * d_v) as f32).sqrt();
                    let dsa = if has_dsa {
                        let wq_in = if cfg.q_lora_rank > 0 { cfg.q_lora_rank } else { h };
                        let sc_wq = 1.0 / (wq_in as f32).sqrt();
                        Some(CpuDsaIndexerWeights {
                            q_input_norm_w: None,
                            q_input_norm_b: None,
                            wq_b: rng.vec(cfg.index_n_heads * cfg.index_head_dim * wq_in, sc_wq),
                            wk: rng.vec(cfg.index_head_dim * h, sc),
                            k_norm_w: vec![1.0f32; cfg.index_head_dim],
                            k_norm_b: rng.vec(cfg.index_head_dim, 0.05),
                            weights_proj: rng.vec(cfg.index_n_heads * h, sc),
                        })
                    } else {
                        None
                    };
                    CpuMixerWeights::Mla(CpuMlaWeights {
                        q_a_proj,
                        q_a_norm,
                        q_b_or_proj,
                        kv_a_proj_with_mqa: rng.vec((r_kv + d_rope) * h, sc),
                        kv_a_norm: vec![1.0f32; r_kv],
                        kv_b_proj: rng.vec(nq * (d_nope + d_v) * r_kv, sc_r),
                        wo: rng.vec(h * nq * d_v, sc_v),
                        dsa,
                    })
                }
                BlockLayerRoute::Linear { .. } => {
                    let qkv_d = cfg.gdn_qkv_dim();
                    let v_d = cfg.gdn_v_dim();
                    let nv = cfg.linear_num_value_heads;
                    let k_conv = cfg.linear_conv_kernel_dim;
                    CpuMixerWeights::Gdn(CpuGdnWeights {
                        w_qkv: rng.vec(qkv_d * h, sc),
                        w_z: rng.vec(v_d * h, sc),
                        w_a: rng.vec(nv * h, sc * 0.2),
                        w_b: rng.vec(nv * h, sc * 0.2),
                        conv_w: rng.vec(qkv_d * k_conv, 0.25),
                        a_log: rng.vec(nv, 0.5),
                        dt_bias: rng.vec(nv, 0.2),
                        norm_w: vec![1.0f32; cfg.linear_value_head_dim],
                        wo: rng.vec(h * v_d, sc),
                    })
                }
                BlockLayerRoute::GatedDeltaProduct { num_householder, .. } => {
                    let qkv_d = cfg.gdp_qkv_dim();
                    let v_d = cfg.gdn_v_dim();
                    let nv = cfg.linear_num_value_heads;
                    let k_conv = cfg.linear_conv_kernel_dim;
                    // Real Mistral 5 Megatron GDP projections stay BF16 (no qscale_weight) + per-head o_norm [nv*dv]
                    let gdp_mat = |vals: Vec<f32>, rows: usize, cols: usize| -> Vec<f32> {
                        if cfg.megatron_naming {
                            vals
                        } else {
                            round_mat(vals, rows, cols)
                        }
                    };
                    let norm_w_len = if cfg.gdp_mamba2_norm || cfg.megatron_naming {
                        v_d
                    } else {
                        cfg.linear_value_head_dim
                    };
                    CpuMixerWeights::Gdp(CpuGdpWeights {
                        w_qkv: gdp_mat(rng.vec(qkv_d * h, sc), qkv_d, h),
                        w_z: gdp_mat(rng.vec(v_d * h, sc), v_d, h),
                        w_a: gdp_mat(rng.vec(nv * h, sc * 0.2), nv, h),
                        w_b: gdp_mat(rng.vec(nv * num_householder * h, sc * 0.2), nv * num_householder, h),
                        conv_w: rng.vec(qkv_d * k_conv, 0.25),
                        a_log: rng.vec(nv, 0.5),
                        dt_bias: rng.vec(nv, 0.2),
                        norm_w: vec![1.0f32; norm_w_len],
                        wo: gdp_mat(rng.vec(h * v_d, sc), h, v_d),
                    })
                }
                BlockLayerRoute::KimiDeltaAttention { .. } => {
                    let nv = cfg.linear_num_value_heads;
                    let dk = cfg.linear_key_head_dim;
                    let dv = cfg.linear_value_head_dim;
                    let q_d = nv * dk;
                    let v_d = nv * dv;
                    let kc = cfg.linear_conv_kernel_dim;
                    let sc_dk = 1.0 / (dk as f32).sqrt();
                    let sc_dv = 1.0 / (dv as f32).sqrt();
                    let sc_v = 1.0 / (v_d as f32).sqrt();
                    CpuMixerWeights::Kda(CpuKdaWeights {
                        wq: round_mat(rng.vec(q_d * h, sc), q_d, h),
                        wk: round_mat(rng.vec(q_d * h, sc), q_d, h),
                        wv: round_mat(rng.vec(v_d * h, sc), v_d, h),
                        q_conv_w: rng.vec(q_d * kc, 0.25),
                        k_conv_w: rng.vec(q_d * kc, 0.25),
                        v_conv_w: rng.vec(v_d * kc, 0.25),
                        f_a_proj: round_mat(rng.vec(dk * h, sc), dk, h),
                        f_b_proj: round_mat(rng.vec(q_d * dk, sc_dk * 0.5), q_d, dk),
                        b_proj: round_mat(rng.vec(nv * h, sc * 0.3), nv, h),
                        g_a_proj: round_mat(rng.vec(dv * h, sc), dv, h),
                        g_b_proj: round_mat(rng.vec(v_d * dv, sc_dv * 0.5), v_d, dv),
                        a_log: rng.vec(nv, 0.4),
                        dt_bias: rng.vec(q_d, 0.2),
                        o_norm: vec![1.0f32; dv],
                        wo: round_mat(rng.vec(h * v_d, sc_v), h, v_d),
                    })
                }
                BlockLayerRoute::LightningAttention { .. } => {
                    let nv = cfg.linear_num_value_heads;
                    let d = cfg.linear_value_head_dim;
                    let v_d = nv * d;
                    let sc_v = 1.0 / (v_d as f32).sqrt();
                    CpuMixerWeights::Lightning(CpuLightningWeights {
                        w_qkv: round_mat(rng.vec(3 * v_d * h, sc), 3 * v_d, h),
                        w_output_gate: round_mat(rng.vec(v_d * h, sc), v_d, h),
                        norm_w: vec![1.0f32; v_d],
                        wo: round_mat(rng.vec(h * v_d, sc_v), h, v_d),
                    })
                }
                BlockLayerRoute::Mamba2 { .. } => {
                    let proj_sz = cfg.mamba2_proj_size();
                    let conv_dim = cfg.mamba2_conv_dim();
                    let d_inner = cfg.mamba2_d_inner();
                    let nh = cfg.mamba_num_heads;
                    let sc_o = 1.0 / (d_inner as f32).sqrt();
                    let mamba_mat = |vals: Vec<f32>, rows: usize, cols: usize| -> Vec<f32> {
                        if cfg.nemotron_naming && quant == crate::model_spec::QuantScheme::NvFp4Group16 {
                            // Real Nemotron-3.5-Lightning-NVFP4 keeps Mamba2 in_proj/out_proj in per-tensor FP8
                            round_per_tensor_fp8(vals, rows, cols)
                        } else {
                            round_mat(vals, rows, cols)
                        }
                    };
                    CpuMixerWeights::Mamba2(super::b6_mamba2::CpuMamba2Weights {
                        in_proj: mamba_mat(rng.vec(proj_sz * h, sc), proj_sz, h),
                        conv_w: rng.vec(conv_dim * 4, 0.25),
                        conv_b: if cfg.mamba_use_conv_bias {
                            Some(rng.vec(conv_dim, 0.05))
                        } else {
                            None
                        },
                        a_log: rng.vec(nh, 0.5),
                        dt_bias: rng.vec(nh, 0.2),
                        d_skip: (0..nh).map(|i| 0.5 + 0.05 * ((i % 7) as f32)).collect(),
                        norm_w: vec![1.0f32; d_inner],
                        out_proj: mamba_mat(rng.vec(h * d_inner, sc_o), h, d_inner),
                    })
                }
            };
            let ffn = match node.ffn {
                LayerFfnKind::None => CpuFfnWeights::None,
                LayerFfnKind::DenseSwiGlu { intermediate_size }
                | LayerFfnKind::DenseGeGlu { intermediate_size }
                | LayerFfnKind::DenseSiTuGlu { intermediate_size } => {
                    let inter = intermediate_size as usize;
                    let sc_i = 1.0 / (inter as f32).sqrt();
                    CpuFfnWeights::Dense(CpuDenseMlp {
                        w_gate: round_mat(rng.vec(inter * h, sc), inter, h),
                        w_up: round_mat(rng.vec(inter * h, sc), inter, h),
                        w_down: round_mat(rng.vec(h * inter, sc_i), h, inter),
                    })
                }
                LayerFfnKind::DenseClampedRelu2 { intermediate_size }
                | LayerFfnKind::DenseRelu2 { intermediate_size } => {
                    let inter = intermediate_size as usize;
                    let sc_i = 1.0 / (inter as f32).sqrt();
                    CpuFfnWeights::Dense(CpuDenseMlp {
                        w_gate: round_mat(rng.vec(inter * h, sc), inter, h),
                        w_up: Vec::new(),
                        w_down: round_mat(rng.vec(h * inter, sc_i), h, inter),
                    })
                }
                LayerFfnKind::RoutedMoe {
                    num_experts,
                    intermediate_size,
                    has_shared,
                    ..
                } => {
                    let ne = num_experts as usize;
                    let inter = intermediate_size as usize;
                    let is_latent = cfg.moe_latent_size > 0;
                    let exp_dim = if is_latent { cfg.moe_latent_size } else { h };
                    let is_relu2 = matches!(
                        cfg.ffn_activation,
                        super::config::BlockFfnActivation::ClampedRelu2 | super::config::BlockFfnActivation::Relu2
                    );
                    let sc_e = 1.0 / (exp_dim as f32).sqrt();
                    let sc_i = 1.0 / (inter as f32).sqrt();
                    let w_router = rng.vec(ne * h, sc);
                    let router_bias = if cfg.moe_scoring == BlockMoeScoring::Sigmoid {
                        Some(rng.vec(ne, 0.1))
                    } else {
                        None
                    };
                    let (latent_down, latent_norm, latent_up) = if is_latent {
                        (
                            Some(round_mat(rng.vec(exp_dim * h, sc), exp_dim, h)),
                            if cfg.nemotron_naming { None } else { Some(vec![1.0f32; exp_dim]) },
                            Some(round_mat(rng.vec(h * exp_dim, sc_e), h, exp_dim)),
                        )
                    } else {
                        (None, None, None)
                    };
                    let shortcut_norm = if cfg.megatron_naming && cfg.shortcut_moe_pos1 {
                        Some(vec![1.0f32; h])
                    } else {
                        None
                    };
                    let experts = (0..ne)
                        .map(|_| CpuDenseMlp {
                            w_gate: round_expert_mxfp4(rng.vec(inter * exp_dim, sc_e), inter, exp_dim),
                            w_up: if is_relu2 {
                                Vec::new()
                            } else {
                                round_expert_mxfp4(rng.vec(inter * exp_dim, sc_e), inter, exp_dim)
                            },
                            w_down: round_expert_mxfp4(rng.vec(exp_dim * inter, sc_i), exp_dim, inter),
                        })
                        .collect();
                    let shared = if has_shared {
                        let sh = cfg.shared_expert_intermediate_size.max(inter);
                        let sc_s = 1.0 / (sh as f32).sqrt();
                        Some(CpuDenseMlp {
                            w_gate: round_mat(rng.vec(sh * h, sc), sh, h),
                            w_up: if is_relu2 {
                                Vec::new()
                            } else {
                                round_mat(rng.vec(sh * h, sc), sh, h)
                            },
                            w_down: round_mat(rng.vec(h * sh, sc_s), h, sh),
                        })
                    } else {
                        None
                    };
                    let router_scale = if cfg.enable_moe_block {
                        Some(vec![1.0f32; h])
                    } else {
                        None
                    };
                    let per_expert_scale = if cfg.enable_moe_block {
                        Some((0..ne).map(|e| 0.85 + 0.05 * ((e % 5) as f32)).collect())
                    } else {
                        None
                    };
                    let parallel_dense = if cfg.enable_moe_block {
                        let d_inter = cfg.layer_dense_intermediate(l);
                        let sc_d = 1.0 / (d_inter as f32).sqrt();
                        Some(CpuParallelDenseWeights {
                            dense: CpuDenseMlp {
                                w_gate: rng.vec(d_inter * h, sc),
                                w_up: rng.vec(d_inter * h, sc),
                                w_down: rng.vec(h * d_inter, sc_d),
                            },
                            post_ffn_norm_1: vec![1.0f32; h],
                            pre_ffn_norm_2: vec![1.0f32; h],
                            post_ffn_norm_2: vec![1.0f32; h],
                        })
                    } else {
                        None
                    };
                    CpuFfnWeights::Moe(CpuMoeWeights {
                        w_router,
                        router_scale,
                        per_expert_scale,
                        router_bias,
                        latent_down,
                        latent_norm,
                        latent_up,
                        shortcut_norm,
                        experts,
                        shared,
                        parallel_dense,
                    })
                }
            };
            let ple = if cfg.has_ple() {
                let dp = cfg.hidden_size_per_layer_input;
                let sc_p = 1.0 / (dp as f32).sqrt();
                Some(CpuPleLayerWeights {
                    input_gate: rng.vec(dp * h, sc),
                    projection: rng.vec(h * dp, sc_p),
                    post_norm: vec![1.0f32; h],
                })
            } else {
                None
            };
            let wide_res = if cfg.has_wide_residual() {
                let w = cfg.num_residuals;
                if cfg.megatron_naming {
                    let mf = cfg.wide_residual_max_forget;
                    let sig = |x: f32| 1.0f32 / (1.0f32 + (-x).exp());
                    let mr_l: Vec<f32> = (0..w).map(|r| 0.4f32 - 0.3 * (r as f32) + 0.05 * (l as f32)).collect();
                    let mret_l: Vec<f32> = (0..w).map(|r| 0.6f32 - 0.2 * (r as f32)).collect();
                    let mw_l: Vec<f32> = (0..w).map(|r| -0.3f32 - 0.25 * (r as f32)).collect();
                    let fr_l: Vec<f32> = (0..w).map(|r| 0.2f32 + 0.15 * (r as f32)).collect();
                    let fret_l: Vec<f32> = (0..w).map(|r| 0.8f32 - 0.15 * (r as f32)).collect();
                    let fw_l: Vec<f32> = (0..w).map(|r| -0.4f32 - 0.2 * (r as f32)).collect();
                    let sc_l: Vec<f32> = (0..w).map(|r| -0.1f32 + 0.25 * (r as f32)).collect();
                    let sc_eff: Vec<f32> = sc_l.iter().map(|&x| sig(x)).collect();
                    Some(CpuWideResWeights {
                        mixer_read: mr_l.iter().map(|&x| sig(x)).collect(),
                        mixer_retain: mret_l.iter().map(|&x| 1.0f32 - mf * sig(-x)).collect(),
                        mixer_write: mw_l.iter().map(|&x| 2.0f32 * sig(x)).collect(),
                        ffn_read: fr_l.iter().map(|&x| sig(x)).collect(),
                        ffn_retain: fret_l.iter().map(|&x| 1.0f32 - mf * sig(-x)).collect(),
                        ffn_write: fw_l.iter().map(|&x| 2.0f32 * sig(x)).collect(),
                        shortcut_read: Some(sc_eff),
                        mixer_read_logit: mr_l,
                        mixer_retain_logit: mret_l,
                        mixer_write_logit: mw_l,
                        ffn_read_logit: fr_l,
                        ffn_retain_logit: fret_l,
                        ffn_write_logit: fw_l,
                        shortcut_read_logit: sc_l,
                    })
                } else {
                    Some(CpuWideResWeights {
                        mixer_read: (0..w).map(|r| if r == 0 { 0.8f32 } else { 0.2 / ((w - 1) as f32) }).collect(),
                        mixer_retain: (0..w).map(|r| 0.92f32 - 0.03 * (r as f32)).collect(),
                        mixer_write: (0..w).map(|r| 0.55f32 - 0.10 * (r as f32)).collect(),
                        ffn_read: (0..w).map(|r| if r == 0 { 0.6f32 } else { 0.4 / ((w - 1) as f32) }).collect(),
                        ffn_retain: (0..w).map(|r| 0.95f32 - 0.02 * (r as f32)).collect(),
                        ffn_write: (0..w).map(|r| 0.50f32 - 0.08 * (r as f32)).collect(),
                        shortcut_read: None,
                        mixer_read_logit: Vec::new(),
                        mixer_retain_logit: Vec::new(),
                        mixer_write_logit: Vec::new(),
                        ffn_read_logit: Vec::new(),
                        ffn_retain_logit: Vec::new(),
                        ffn_write_logit: Vec::new(),
                        shortcut_read_logit: Vec::new(),
                    })
                }
            } else {
                None
            };
            let layer_scalar = if cfg.has_layer_scalar {
                0.95f32 - 0.02 * ((l % 4) as f32)
            } else {
                1.0f32
            };
            layers.push(CpuLayerWeights {
                attn_norm,
                post_attn_norm,
                mlp_norm,
                post_ffn_norm,
                mixer,
                ffn,
                ple,
                wide_res,
                layer_scalar,
            });
        }
        Self {
            cfg,
            spec,
            plan,
            embed,
            ple_embed,
            ple_model_proj,
            ple_proj_norm,
            final_wide_read,
            final_wide_read_logit,
            final_norm,
            lm_head,
            layers,
        }
    }

    /// Serialize this synthetic `CpuBlockModel` to a real HF SafeTensors directory (`config.json` +
    /// `model.safetensors`, BF16 weights + F32 router biases) so GPU `BlockEngine::load` can execute
    /// the exact same weights and verify numerical parity against uncompressed `f64` CPU reference.
    pub fn write_safetensors_dir(&self, dir: &Path) -> Result<(), BackendError> {
        fs::create_dir_all(dir)
            .map_err(|e| BackendError::Device(format!("mkdir {}: {e}", dir.display())))?;
        let cfg = &self.cfg;
        let h = cfg.hidden_size;
        let scoring_str = match cfg.moe_scoring {
            BlockMoeScoring::Softmax => "softmax",
            BlockMoeScoring::Sigmoid => "sigmoid",
        };
        let act_str = match cfg.ffn_activation {
            super::config::BlockFfnActivation::SwiGlu => "silu",
            super::config::BlockFfnActivation::GeGlu => "gelu_pytorch_tanh",
            super::config::BlockFfnActivation::SiTuGlu => "situ",
            super::config::BlockFfnActivation::ClampedRelu2 => "clamped_relu2",
            super::config::BlockFfnActivation::Relu2 => "relu2",
        };
        let mut cfg_fields = vec![
            format!("\"model_type\": \"{}\"", cfg.model_type),
            format!("\"hidden_size\": {}", cfg.hidden_size),
            format!("\"num_hidden_layers\": {}", cfg.num_hidden_layers),
            format!("\"num_attention_heads\": {}", cfg.num_attention_heads),
            format!("\"num_key_value_heads\": {}", cfg.num_key_value_heads),
            format!("\"head_dim\": {}", cfg.head_dim),
            format!("\"intermediate_size\": {}", cfg.intermediate_size),
            format!("\"hidden_act\": \"{act_str}\""),
            format!("\"vocab_size\": {}", cfg.vocab_size),
            format!("\"rms_norm_eps\": {}", cfg.rms_norm_eps),
            format!("\"rope_theta\": {}", cfg.rope_theta),
            format!("\"tie_word_embeddings\": {}", cfg.tie_word_embeddings),
            "\"torch_dtype\": \"bfloat16\"".to_string(),
        ];
        if cfg.global_head_dim != cfg.head_dim {
            cfg_fields.push(format!("\"global_head_dim\": {}", cfg.global_head_dim));
        }
        if cfg.num_global_key_value_heads != cfg.num_key_value_heads {
            cfg_fields.push(format!("\"num_global_key_value_heads\": {}", cfg.num_global_key_value_heads));
        }
        if cfg.sliding_window > 0 {
            cfg_fields.push(format!("\"sliding_window\": {}", cfg.sliding_window));
        }
        if cfg.attention_k_eq_v {
            cfg_fields.push("\"attention_k_eq_v\": true".to_string());
        }
        if cfg.attn_logit_softcap > 0.0 {
            cfg_fields.push(format!("\"attn_logit_softcapping\": {}", cfg.attn_logit_softcap));
        }
        if cfg.final_logit_softcap > 0.0 {
            cfg_fields.push(format!("\"final_logit_softcapping\": {}", cfg.final_logit_softcap));
        }
        if cfg.num_kv_shared_layers > 0 {
            cfg_fields.push(format!("\"num_kv_shared_layers\": {}", cfg.num_kv_shared_layers));
        }
        if cfg.use_double_wide_mlp {
            cfg_fields.push("\"use_double_wide_mlp\": true".to_string());
        }
        if cfg.enable_moe_block {
            cfg_fields.push("\"enable_moe_block\": true".to_string());
        }
        if cfg.has_ple() {
            cfg_fields.push(format!("\"hidden_size_per_layer_input\": {}", cfg.hidden_size_per_layer_input));
            cfg_fields.push(format!("\"vocab_size_per_layer_input\": {}", cfg.vocab_size_per_layer_input));
        }
        if cfg.hybrid_layer_pattern.is_empty()
            && cfg.layer_mixers.iter().any(|m| {
                matches!(
                    m,
                    crate::model_spec::LayerMixerKind::SlidingGqa { .. }
                        | crate::model_spec::LayerMixerKind::SparseIndexedGqa { .. }
                        | crate::model_spec::LayerMixerKind::GatedDeltaProduct { .. }
                        | crate::model_spec::LayerMixerKind::GatedDeltaNet
                )
            })
        {
            let lts: Vec<&str> = cfg
                .layer_mixers
                .iter()
                .map(|m| match m {
                    crate::model_spec::LayerMixerKind::SlidingGqa { .. } => "\"sliding_attention\"",
                    crate::model_spec::LayerMixerKind::SparseIndexedGqa { .. } => "\"sparse_attention\"",
                    crate::model_spec::LayerMixerKind::GatedDeltaProduct { .. } => "\"gated_delta_product\"",
                    crate::model_spec::LayerMixerKind::GatedDeltaNet => "\"linear_attention\"",
                    _ => "\"full_attention\"",
                })
                .collect();
            cfg_fields.push(format!("\"layer_types\": [{}]", lts.join(", ")));
        }
        if cfg.has_dual_rope() {
            cfg_fields.push(format!(
                "\"rope_parameters\": {{\"sliding_attention\": {{\"rope_type\": \"{}\", \"rope_theta\": {}, \"partial_rotary_factor\": {}}}, \"full_attention\": {{\"rope_type\": \"{}\", \"rope_theta\": {}, \"partial_rotary_factor\": {}}}}}",
                cfg.rope_type,
                cfg.rope_theta,
                cfg.partial_rotary_factor,
                cfg.global_rope_type,
                cfg.global_rope_theta,
                cfg.global_partial_rotary_factor
            ));
        }
        if cfg.has_mla() {
            if cfg.q_lora_rank > 0 {
                cfg_fields.push(format!("\"q_lora_rank\": {}", cfg.q_lora_rank));
            } else {
                cfg_fields.push("\"q_lora_rank\": null".to_string());
            }
            cfg_fields.push(format!("\"kv_lora_rank\": {}", cfg.kv_lora_rank));
            cfg_fields.push(format!("\"qk_nope_head_dim\": {}", cfg.qk_nope_head_dim));
            cfg_fields.push(format!("\"qk_rope_head_dim\": {}", cfg.qk_rope_head_dim));
            cfg_fields.push(format!("\"v_head_dim\": {}", cfg.v_head_dim));
            cfg_fields.push(format!("\"rope_interleave\": {}", cfg.mla_rope_interleaved));
            if cfg.mla_use_nope {
                cfg_fields.push("\"mla_use_nope\": true".to_string());
            }
        }
        if cfg.has_kda() {
            let kda_layers: Vec<String> = cfg
                .layer_mixers
                .iter()
                .enumerate()
                .filter_map(|(i, m)| matches!(m, crate::model_spec::LayerMixerKind::KimiDeltaAttention).then(|| (i + 1).to_string()))
                .collect();
            let full_layers: Vec<String> = cfg
                .layer_mixers
                .iter()
                .enumerate()
                .filter_map(|(i, m)| (!matches!(m, crate::model_spec::LayerMixerKind::KimiDeltaAttention)).then(|| (i + 1).to_string()))
                .collect();
            let glb_part = if cfg.kda_gate_lower_bound < 0.0 {
                format!(", \"gate_lower_bound\": {}", cfg.kda_gate_lower_bound)
            } else {
                String::new()
            };
            cfg_fields.push(format!(
                "\"linear_attn_config\": {{\"num_heads\": {}, \"head_dim\": {}, \"short_conv_kernel_size\": {}, \"kda_layers\": [{}], \"full_attn_layers\": [{}]{glb_part}}}",
                cfg.linear_num_value_heads,
                cfg.linear_key_head_dim,
                cfg.linear_conv_kernel_dim,
                kda_layers.join(", "),
                full_layers.join(", ")
            ));
        }
        if cfg.has_lightning() || cfg.qk_norm_per_layer {
            let atl: Vec<&str> = cfg
                .layer_mixers
                .iter()
                .map(|m| if matches!(m, crate::model_spec::LayerMixerKind::LightningAttention) { "0" } else { "1" })
                .collect();
            cfg_fields.push(format!("\"attn_type_list\": [{}]", atl.join(", ")));
            if cfg.partial_rotary_factor < 0.9999 {
                let rdim = (((cfg.head_dim as f64) * cfg.partial_rotary_factor).round() as usize) & !1;
                cfg_fields.push(format!("\"rotary_dim\": {rdim}"));
            }
        }
        if cfg.postnorm {
            cfg_fields.push("\"postnorm\": true".to_string());
            cfg_fields.push(format!("\"layernorm_linear_attention_alpha\": {}", cfg.layernorm_linear_attention_alpha));
            cfg_fields.push(format!("\"layernorm_linear_attention_beta\": {}", cfg.layernorm_linear_attention_beta));
            cfg_fields.push(format!("\"layernorm_full_attention_alpha\": {}", cfg.layernorm_full_attention_alpha));
            cfg_fields.push(format!("\"layernorm_full_attention_beta\": {}", cfg.layernorm_full_attention_beta));
            cfg_fields.push(format!("\"layernorm_mlp_alpha\": {}", cfg.layernorm_mlp_alpha));
            cfg_fields.push(format!("\"layernorm_mlp_beta\": {}", cfg.layernorm_mlp_beta));
        }
        if cfg.qk_norm_per_layer {
            cfg_fields.push("\"use_qk_norm\": true".to_string());
            cfg_fields.push("\"qk_norm_type\": \"per_layer\"".to_string());
        }
        if cfg.has_dsa() || cfg.has_sparse_gqa() {
            cfg_fields.push(format!("\"index_n_heads\": {}", cfg.index_n_heads));
            cfg_fields.push(format!("\"index_head_dim\": {}", cfg.index_head_dim));
            cfg_fields.push(format!("\"index_topk\": {}", cfg.index_topk));
        }
        if !cfg.hybrid_layer_pattern.is_empty() {
            cfg_fields.push(format!("\"hybrid_layer_pattern\": \"{}\"", cfg.hybrid_layer_pattern));
        }
        if cfg.has_gdp() || cfg.num_householder > 0 {
            cfg_fields.push(format!("\"num_householder\": {}", cfg.gdp_num_householder().max(1)));
            cfg_fields.push(format!("\"linear_num_key_heads\": {}", cfg.linear_num_key_heads));
            cfg_fields.push(format!("\"linear_num_value_heads\": {}", cfg.linear_num_value_heads));
            cfg_fields.push(format!("\"linear_key_head_dim\": {}", cfg.linear_key_head_dim));
            cfg_fields.push(format!("\"linear_value_head_dim\": {}", cfg.linear_value_head_dim));
            cfg_fields.push(format!("\"linear_conv_kernel_dim\": {}", cfg.linear_conv_kernel_dim));
            cfg_fields.push(format!("\"gdp_allow_neg_eigval\": {}", cfg.gdp_allow_neg_eigval));
            cfg_fields.push(format!("\"gdp_use_sigmoid_gate\": {}", cfg.gdp_use_sigmoid_gate));
        }
        if cfg.has_wide_residual() {
            cfg_fields.push(format!("\"num_residuals\": {}", cfg.num_residuals));
        }
        if cfg.shortcut_moe_pos1 {
            cfg_fields.push("\"shortcut_moe_pos1\": true".to_string());
        }
        if cfg.quant == crate::model_spec::QuantScheme::Fp8Block128 {
            cfg_fields.push("\"quantization_config\": {\"quant_method\": \"fp8\", \"fmt\": \"float8_e4m3fn\", \"weight_block_size\": [128, 128]}".to_string());
        } else if cfg.quant == crate::model_spec::QuantScheme::MxFp4 {
            cfg_fields.push("\"quantization_config\": {\"quant_method\": \"mxfp4\"}".to_string());
        } else if cfg.quant == crate::model_spec::QuantScheme::MxFp8 {
            cfg_fields.push("\"quantization_config\": {\"quant_method\": \"mxfp8\"}".to_string());
        }
        if cfg.num_experts > 0 {
            cfg_fields.push(format!("\"n_routed_experts\": {}", cfg.num_experts));
            cfg_fields.push(format!("\"num_experts_per_tok\": {}", cfg.num_experts_per_tok));
            cfg_fields.push(format!("\"moe_intermediate_size\": {}", cfg.moe_intermediate_size));
            cfg_fields.push(format!("\"first_k_dense_replace\": {}", cfg.first_k_dense_replace));
            cfg_fields.push(format!("\"norm_topk_prob\": {}", cfg.norm_topk_prob));
            cfg_fields.push(format!("\"scoring_func\": \"{scoring_str}\""));
            cfg_fields.push(format!("\"n_group\": {}", cfg.moe_n_group));
            cfg_fields.push(format!("\"topk_group\": {}", cfg.moe_topk_group));
            cfg_fields.push(format!(
                "\"routed_scaling_factor\": {}",
                cfg.moe_routed_scaling_factor
            ));
            if cfg.shared_expert_intermediate_size > 0 {
                cfg_fields.push(format!(
                    "\"shared_expert_intermediate_size\": {}",
                    cfg.shared_expert_intermediate_size
                ));
            }
        }
        if !cfg.rope_type.eq_ignore_ascii_case("default") && !cfg.has_dual_rope() {
            cfg_fields.push(format!(
                "\"rope_scaling\": {{\"rope_type\": \"{}\", \"factor\": {}, \"original_max_position_embeddings\": {}, \"mscale\": {}, \"mscale_all_dim\": {}}}",
                cfg.rope_type,
                cfg.rope_scaling_factor,
                cfg.rope_original_max_position_embeddings,
                cfg.rope_mscale,
                cfg.rope_mscale_all_dim
            ));
        }
        let cfg_json = format!("{{\n  {}\n}}\n", cfg_fields.join(",\n  "));
        fs::write(dir.join("config.json"), cfg_json)
            .map_err(|e| BackendError::Device(format!("write config.json: {e}")))?;

        let mut tensors: BTreeMap<String, (&'static str, Vec<usize>, Vec<u8>)> = BTreeMap::new();
        let f32_to_bf16_bytes = |vals: &[f32]| -> Vec<u8> {
            let mut out = Vec::with_capacity(vals.len() * 2);
            for &v in vals {
                let bits = v.to_bits();
                let b16 = ((bits.wrapping_add(0x7FFF).wrapping_add((bits >> 16) & 1)) >> 16) as u16;
                out.extend_from_slice(&b16.to_le_bytes());
            }
            out
        };
        let add_bf16 = |map: &mut BTreeMap<String, (&'static str, Vec<usize>, Vec<u8>)>,
                        name: String,
                        shape: Vec<usize>,
                        vals: &[f32]| {
            map.insert(name, ("BF16", shape, f32_to_bf16_bytes(vals)));
        };
        let quant_scheme = cfg.quant;
        let add_linear = |map: &mut BTreeMap<String, (&'static str, Vec<usize>, Vec<u8>)>,
                          base: String,
                          rows: usize,
                          cols: usize,
                          vals: &[f32]| {
            match quant_scheme {
                crate::model_spec::QuantScheme::Fp8Block128 => {
                    let (q, sc) = quantize_fp8_b128_matrix(vals, rows, cols);
                    map.insert(format!("{base}.weight"), ("F8_E4M3", vec![rows, cols], q));
                    map.insert(
                        format!("{base}.weight_scale_inv"),
                        ("F32", vec![rows.div_ceil(128), cols.div_ceil(128)], f32_slice_to_bytes(&sc)),
                    );
                }
                crate::model_spec::QuantScheme::MxFp4 if cols.is_multiple_of(32) => {
                    let (pk, sc) = quantize_mxfp4_matrix(vals, rows, cols);
                    map.insert(format!("{base}.weight"), ("U8", vec![rows, cols / 2], pk));
                    map.insert(format!("{base}.weight_scale"), ("U8", vec![rows, cols / 32], sc));
                }
                crate::model_spec::QuantScheme::MxFp8 if cols.is_multiple_of(32) => {
                    let (q, sc) = quantize_mxfp8_matrix(vals, rows, cols);
                    map.insert(format!("{base}.weight"), ("F8_E4M3", vec![rows, cols], q));
                    map.insert(format!("{base}.weight_scale"), ("U8", vec![rows, cols / 32], sc));
                }
                _ => {
                    map.insert(format!("{base}.weight"), ("BF16", vec![rows, cols], f32_to_bf16_bytes(vals)));
                }
            }
        };

        add_bf16(&mut tensors, cfg.embed_tensor.clone(), vec![cfg.vocab_size, h], &self.embed);
        if let Some(ref fwr) = self.final_wide_read {
            let root_pfx = cfg
                .embed_tensor
                .strip_suffix(".embed_tokens.weight")
                .unwrap_or("model");
            tensors.insert(
                format!("{root_pfx}.final_wide_read"),
                ("F32", vec![cfg.num_residuals], f32_slice_to_bytes(fwr)),
            );
        }
        if cfg.has_ple() {
            let root_pfx = cfg
                .embed_tensor
                .strip_suffix(".embed_tokens.weight")
                .unwrap_or("model");
            let dp = cfg.hidden_size_per_layer_input;
            let tot_ple = cfg.num_hidden_layers * dp;
            if let Some(ref pe) = self.ple_embed {
                add_bf16(&mut tensors, format!("{root_pfx}.embed_tokens_per_layer.weight"), vec![cfg.vocab_size_per_layer_input, tot_ple], pe);
            }
            if let Some(ref mp) = self.ple_model_proj {
                add_bf16(&mut tensors, format!("{root_pfx}.per_layer_model_projection.weight"), vec![tot_ple, h], mp);
            }
            if let Some(ref pn) = self.ple_proj_norm {
                add_bf16(&mut tensors, format!("{root_pfx}.per_layer_projection_norm.weight"), vec![dp], pn);
            }
        }
        add_bf16(&mut tensors, cfg.final_norm_tensor.clone(), vec![h], &self.final_norm);
        if !cfg.tie_word_embeddings {
            add_bf16(&mut tensors, cfg.lm_head_tensor.clone(), vec![cfg.vocab_size, h], &self.lm_head);
        }

        for (l, lw) in self.layers.iter().enumerate() {
            let lp = cfg.layer_prefix_fmt.replace("{layer}", &l.to_string());
            add_bf16(&mut tensors, format!("{lp}.input_layernorm.weight"), vec![h], &lw.attn_norm);
            if cfg.sandwich_norms {
                if let Some(ref pa) = lw.post_attn_norm {
                    add_bf16(&mut tensors, format!("{lp}.post_attention_layernorm.weight"), vec![h], pa);
                }
                add_bf16(&mut tensors, format!("{lp}.pre_feedforward_layernorm.weight"), vec![h], &lw.mlp_norm);
                if let Some(ref pf) = lw.post_ffn_norm {
                    add_bf16(&mut tensors, format!("{lp}.post_feedforward_layernorm.weight"), vec![h], pf);
                }
            } else {
                add_bf16(&mut tensors, format!("{lp}.post_attention_layernorm.weight"), vec![h], &lw.mlp_norm);
            }
            if cfg.has_layer_scalar {
                tensors.insert(
                    format!("{lp}.layer_scalar"),
                    ("F32", vec![1], f32_slice_to_bytes(&[lw.layer_scalar])),
                );
            }
            if let Some(ref ple) = lw.ple {
                let dp = cfg.hidden_size_per_layer_input;
                add_bf16(&mut tensors, format!("{lp}.per_layer_input_gate.weight"), vec![dp, h], &ple.input_gate);
                add_bf16(&mut tensors, format!("{lp}.per_layer_projection.weight"), vec![h, dp], &ple.projection);
                add_bf16(&mut tensors, format!("{lp}.post_per_layer_input_norm.weight"), vec![h], &ple.post_norm);
            }
            if let Some(ref wr) = lw.wide_res {
                let w = cfg.num_residuals;
                tensors.insert(format!("{lp}.wide_res.mixer_read"), ("F32", vec![w], f32_slice_to_bytes(&wr.mixer_read)));
                tensors.insert(format!("{lp}.wide_res.mixer_retain"), ("F32", vec![w], f32_slice_to_bytes(&wr.mixer_retain)));
                tensors.insert(format!("{lp}.wide_res.mixer_write"), ("F32", vec![w], f32_slice_to_bytes(&wr.mixer_write)));
                tensors.insert(format!("{lp}.wide_res.ffn_read"), ("F32", vec![w], f32_slice_to_bytes(&wr.ffn_read)));
                tensors.insert(format!("{lp}.wide_res.ffn_retain"), ("F32", vec![w], f32_slice_to_bytes(&wr.ffn_retain)));
                tensors.insert(format!("{lp}.wide_res.ffn_write"), ("F32", vec![w], f32_slice_to_bytes(&wr.ffn_write)));
            }
            match (&lw.mixer, self.plan.routes[l]) {
                (CpuMixerWeights::None, BlockLayerRoute::None) => {}
                (CpuMixerWeights::Attn(aw), BlockLayerRoute::Attention { head_dim: l_hd, nkv: l_nkv, .. }) => {
                    let qd = cfg.num_attention_heads * l_hd;
                    let kvd = l_nkv * l_hd;
                    add_linear(&mut tensors, format!("{lp}.self_attn.q_proj"), qd, h, &aw.wq);
                    if let Some(ref wk) = aw.wk {
                        add_linear(&mut tensors, format!("{lp}.self_attn.k_proj"), kvd, h, wk);
                    }
                    if let Some(ref wv) = aw.wv {
                        add_linear(&mut tensors, format!("{lp}.self_attn.v_proj"), kvd, h, wv);
                    }
                    add_linear(&mut tensors, format!("{lp}.self_attn.o_proj"), h, qd, &aw.wo);
                    if let Some(ref qn) = aw.q_norm {
                        add_bf16(&mut tensors, format!("{lp}.self_attn.q_norm.weight"), vec![qn.len()], qn);
                    }
                    if let Some(ref kn) = aw.k_norm {
                        add_bf16(&mut tensors, format!("{lp}.self_attn.k_norm.weight"), vec![kn.len()], kn);
                    }
                    if let Some(ref dsa) = aw.dsa {
                        add_linear(&mut tensors, format!("{lp}.self_attn.indexer.wq_b"), cfg.index_n_heads * cfg.index_head_dim, h, &dsa.wq_b);
                        add_linear(&mut tensors, format!("{lp}.self_attn.indexer.wk"), cfg.index_head_dim, h, &dsa.wk);
                        add_bf16(&mut tensors, format!("{lp}.self_attn.indexer.k_norm.weight"), vec![cfg.index_head_dim], &dsa.k_norm_w);
                        add_bf16(&mut tensors, format!("{lp}.self_attn.indexer.k_norm.bias"), vec![cfg.index_head_dim], &dsa.k_norm_b);
                        add_linear(&mut tensors, format!("{lp}.self_attn.indexer.weights_proj"), cfg.index_n_heads, h, &dsa.weights_proj);
                    }
                }
                (CpuMixerWeights::Mla(mw), _) => {
                    let nq = cfg.num_attention_heads;
                    let r_kv = cfg.kv_lora_rank;
                    let d_nope = cfg.qk_nope_head_dim;
                    let d_rope = cfg.qk_rope_head_dim;
                    let d_v = cfg.v_head_dim;
                    if let Some(ref qa) = mw.q_a_proj {
                        add_bf16(&mut tensors, format!("{lp}.self_attn.q_a_proj.weight"), vec![cfg.q_lora_rank, h], qa);
                        if let Some(ref qan) = mw.q_a_norm {
                            add_bf16(&mut tensors, format!("{lp}.self_attn.q_a_layernorm.weight"), vec![cfg.q_lora_rank], qan);
                        }
                        add_bf16(
                            &mut tensors,
                            format!("{lp}.self_attn.q_b_proj.weight"),
                            vec![nq * (d_nope + d_rope), cfg.q_lora_rank],
                            &mw.q_b_or_proj,
                        );
                    } else {
                        add_bf16(
                            &mut tensors,
                            format!("{lp}.self_attn.q_proj.weight"),
                            vec![nq * (d_nope + d_rope), h],
                            &mw.q_b_or_proj,
                        );
                    }
                    add_bf16(
                        &mut tensors,
                        format!("{lp}.self_attn.kv_a_proj_with_mqa.weight"),
                        vec![r_kv + d_rope, h],
                        &mw.kv_a_proj_with_mqa,
                    );
                    add_bf16(&mut tensors, format!("{lp}.self_attn.kv_a_layernorm.weight"), vec![r_kv], &mw.kv_a_norm);
                    add_bf16(
                        &mut tensors,
                        format!("{lp}.self_attn.kv_b_proj.weight"),
                        vec![nq * (d_nope + d_v), r_kv],
                        &mw.kv_b_proj,
                    );
                    add_bf16(&mut tensors, format!("{lp}.self_attn.o_proj.weight"), vec![h, nq * d_v], &mw.wo);
                    if let Some(ref dsa) = mw.dsa {
                        let wq_in = if cfg.q_lora_rank > 0 { cfg.q_lora_rank } else { h };
                        add_bf16(
                            &mut tensors,
                            format!("{lp}.self_attn.indexer.wq_b.weight"),
                            vec![cfg.index_n_heads * cfg.index_head_dim, wq_in],
                            &dsa.wq_b,
                        );
                        add_bf16(
                            &mut tensors,
                            format!("{lp}.self_attn.indexer.wk.weight"),
                            vec![cfg.index_head_dim, h],
                            &dsa.wk,
                        );
                        add_bf16(
                            &mut tensors,
                            format!("{lp}.self_attn.indexer.k_norm.weight"),
                            vec![cfg.index_head_dim],
                            &dsa.k_norm_w,
                        );
                        add_bf16(
                            &mut tensors,
                            format!("{lp}.self_attn.indexer.k_norm.bias"),
                            vec![cfg.index_head_dim],
                            &dsa.k_norm_b,
                        );
                        add_bf16(
                            &mut tensors,
                            format!("{lp}.self_attn.indexer.weights_proj.weight"),
                            vec![cfg.index_n_heads, h],
                            &dsa.weights_proj,
                        );
                    }
                }
                (CpuMixerWeights::Gdp(gw), BlockLayerRoute::GatedDeltaProduct { num_householder, .. }) => {
                    let qkv_d = cfg.gdp_qkv_dim();
                    let v_d = cfg.gdn_v_dim();
                    let nv = cfg.linear_num_value_heads;
                    let k_conv = cfg.linear_conv_kernel_dim;
                    add_linear(&mut tensors, format!("{lp}.linear_attn.in_proj_qkv"), qkv_d, h, &gw.w_qkv);
                    add_linear(&mut tensors, format!("{lp}.linear_attn.in_proj_z"), v_d, h, &gw.w_z);
                    add_linear(&mut tensors, format!("{lp}.linear_attn.in_proj_a"), nv, h, &gw.w_a);
                    add_linear(&mut tensors, format!("{lp}.linear_attn.in_proj_b"), nv * num_householder, h, &gw.w_b);
                    add_bf16(&mut tensors, format!("{lp}.linear_attn.conv1d.weight"), vec![qkv_d, k_conv], &gw.conv_w);
                    add_bf16(&mut tensors, format!("{lp}.linear_attn.A_log"), vec![nv], &gw.a_log);
                    add_bf16(&mut tensors, format!("{lp}.linear_attn.dt_bias"), vec![nv], &gw.dt_bias);
                    add_bf16(&mut tensors, format!("{lp}.linear_attn.norm.weight"), vec![cfg.linear_value_head_dim], &gw.norm_w);
                    add_linear(&mut tensors, format!("{lp}.linear_attn.out_proj"), h, v_d, &gw.wo);
                }
                (CpuMixerWeights::Gdn(_), _) => {
                    return Err(BackendError::Shape("write_safetensors_dir GDN export not needed".into()));
                }
                (CpuMixerWeights::Kda(kw), BlockLayerRoute::KimiDeltaAttention { .. }) => {
                    let nv = cfg.linear_num_value_heads;
                    let dk = cfg.linear_key_head_dim;
                    let dv = cfg.linear_value_head_dim;
                    let q_d = nv * dk;
                    let v_d = nv * dv;
                    let kc = cfg.linear_conv_kernel_dim;
                    add_linear(&mut tensors, format!("{lp}.self_attn.q_proj"), q_d, h, &kw.wq);
                    add_linear(&mut tensors, format!("{lp}.self_attn.k_proj"), q_d, h, &kw.wk);
                    add_linear(&mut tensors, format!("{lp}.self_attn.v_proj"), v_d, h, &kw.wv);
                    add_bf16(&mut tensors, format!("{lp}.self_attn.q_conv1d.weight"), vec![q_d, kc], &kw.q_conv_w);
                    add_bf16(&mut tensors, format!("{lp}.self_attn.k_conv1d.weight"), vec![q_d, kc], &kw.k_conv_w);
                    add_bf16(&mut tensors, format!("{lp}.self_attn.v_conv1d.weight"), vec![v_d, kc], &kw.v_conv_w);
                    add_linear(&mut tensors, format!("{lp}.self_attn.f_a_proj"), dk, h, &kw.f_a_proj);
                    add_linear(&mut tensors, format!("{lp}.self_attn.f_b_proj"), q_d, dk, &kw.f_b_proj);
                    add_linear(&mut tensors, format!("{lp}.self_attn.b_proj"), nv, h, &kw.b_proj);
                    add_linear(&mut tensors, format!("{lp}.self_attn.g_a_proj"), dv, h, &kw.g_a_proj);
                    add_linear(&mut tensors, format!("{lp}.self_attn.g_b_proj"), v_d, dv, &kw.g_b_proj);
                    tensors.insert(format!("{lp}.self_attn.A_log"), ("F32", vec![1, 1, nv, 1], f32_slice_to_bytes(&kw.a_log)));
                    tensors.insert(format!("{lp}.self_attn.dt_bias"), ("F32", vec![q_d], f32_slice_to_bytes(&kw.dt_bias)));
                    add_bf16(&mut tensors, format!("{lp}.self_attn.o_norm.weight"), vec![dv], &kw.o_norm);
                    add_linear(&mut tensors, format!("{lp}.self_attn.o_proj"), h, v_d, &kw.wo);
                }
                (CpuMixerWeights::Lightning(lw_l), BlockLayerRoute::LightningAttention { .. }) => {
                    let v_d = cfg.linear_num_value_heads * cfg.linear_value_head_dim;
                    add_linear(&mut tensors, format!("{lp}.self_attn.qkv_proj"), 3 * v_d, h, &lw_l.w_qkv);
                    add_linear(&mut tensors, format!("{lp}.self_attn.output_gate"), v_d, h, &lw_l.w_output_gate);
                    add_bf16(&mut tensors, format!("{lp}.self_attn.norm.weight"), vec![v_d], &lw_l.norm_w);
                    add_linear(&mut tensors, format!("{lp}.self_attn.out_proj"), h, v_d, &lw_l.wo);
                }
                (CpuMixerWeights::Mamba2(_), BlockLayerRoute::Mamba2 { .. }) => {
                    return Err(BackendError::Shape(
                        "use write_nemotron_safetensors_dir for NemotronH Mamba-2 models".into(),
                    ));
                }
                _ => unreachable!("CpuBlockModel mixer/route mismatch"),
            }
            match &lw.ffn {
                CpuFfnWeights::None => {}
                CpuFfnWeights::Dense(mlp) => {
                    let inter = mlp.w_gate.len() / h;
                    add_linear(&mut tensors, format!("{lp}.mlp.gate_proj"), inter, h, &mlp.w_gate);
                    add_linear(&mut tensors, format!("{lp}.mlp.up_proj"), inter, h, &mlp.w_up);
                    add_linear(&mut tensors, format!("{lp}.mlp.down_proj"), h, inter, &mlp.w_down);
                }
                CpuFfnWeights::Moe(moe) => {
                    let ne = moe.experts.len();
                    if let Some(ref pd) = moe.parallel_dense {
                        let d_inter = pd.dense.w_gate.len() / h;
                        add_bf16(&mut tensors, format!("{lp}.mlp.gate_proj.weight"), vec![d_inter, h], &pd.dense.w_gate);
                        add_bf16(&mut tensors, format!("{lp}.mlp.up_proj.weight"), vec![d_inter, h], &pd.dense.w_up);
                        add_bf16(&mut tensors, format!("{lp}.mlp.down_proj.weight"), vec![h, d_inter], &pd.dense.w_down);
                        add_bf16(&mut tensors, format!("{lp}.post_feedforward_layernorm_1.weight"), vec![h], &pd.post_ffn_norm_1);
                        add_bf16(&mut tensors, format!("{lp}.pre_feedforward_layernorm_2.weight"), vec![h], &pd.pre_ffn_norm_2);
                        add_bf16(&mut tensors, format!("{lp}.post_feedforward_layernorm_2.weight"), vec![h], &pd.post_ffn_norm_2);
                        add_bf16(&mut tensors, format!("{lp}.router.proj.weight"), vec![ne, h], &moe.w_router);
                        if let Some(ref rs) = moe.router_scale {
                            add_bf16(&mut tensors, format!("{lp}.router.scale"), vec![h], rs);
                        }
                        if let Some(ref pes) = moe.per_expert_scale {
                            tensors.insert(
                                format!("{lp}.router.per_expert_scale"),
                                ("F32", vec![ne], f32_slice_to_bytes(pes)),
                            );
                        }
                        let m_inter = moe.experts[0].w_gate.len() / h;
                        let mut gu_fused = Vec::with_capacity(ne * 2 * m_inter * h);
                        let mut dn_fused = Vec::with_capacity(ne * h * m_inter);
                        for ex in &moe.experts {
                            gu_fused.extend_from_slice(&ex.w_gate);
                            gu_fused.extend_from_slice(&ex.w_up);
                            dn_fused.extend_from_slice(&ex.w_down);
                        }
                        add_bf16(&mut tensors, format!("{lp}.experts.gate_up_proj"), vec![ne, 2 * m_inter, h], &gu_fused);
                        add_bf16(&mut tensors, format!("{lp}.experts.down_proj"), vec![ne, h, m_inter], &dn_fused);
                    } else if cfg.has_kda() || cfg.has_lightning() || cfg.qk_norm_per_layer {
                        // Real HF Kimi-Linear / MiniMax-M1 / MiniMax-M2.5 `block_sparse_moe` layout (`w1=gate, w3=up, w2=down`)
                        add_bf16(&mut tensors, format!("{lp}.block_sparse_moe.gate.weight"), vec![ne, h], &moe.w_router);
                        if let Some(ref b) = moe.router_bias {
                            let b_name = if cfg.qk_norm_per_layer {
                                format!("{lp}.block_sparse_moe.e_score_correction_bias")
                            } else {
                                format!("{lp}.block_sparse_moe.gate.e_score_correction_bias")
                            };
                            tensors.insert(b_name, ("F32", vec![ne], f32_slice_to_bytes(b)));
                        }
                        for (e, ex) in moe.experts.iter().enumerate() {
                            let inter = ex.w_gate.len() / h;
                            add_linear(&mut tensors, format!("{lp}.block_sparse_moe.experts.{e}.w1"), inter, h, &ex.w_gate);
                            add_linear(&mut tensors, format!("{lp}.block_sparse_moe.experts.{e}.w3"), inter, h, &ex.w_up);
                            add_linear(&mut tensors, format!("{lp}.block_sparse_moe.experts.{e}.w2"), h, inter, &ex.w_down);
                        }
                        if let Some(ref sh) = moe.shared {
                            let sh_i = sh.w_gate.len() / h;
                            add_linear(&mut tensors, format!("{lp}.block_sparse_moe.shared_experts.gate_proj"), sh_i, h, &sh.w_gate);
                            add_linear(&mut tensors, format!("{lp}.block_sparse_moe.shared_experts.up_proj"), sh_i, h, &sh.w_up);
                            add_linear(&mut tensors, format!("{lp}.block_sparse_moe.shared_experts.down_proj"), h, sh_i, &sh.w_down);
                        }
                    } else {
                        add_bf16(&mut tensors, format!("{lp}.mlp.gate.weight"), vec![ne, h], &moe.w_router);
                        if let Some(ref b) = moe.router_bias {
                            tensors.insert(
                                format!("{lp}.mlp.gate.e_score_correction_bias"),
                                ("F32", vec![ne], f32_slice_to_bytes(b)),
                            );
                        }
                        for (e, ex) in moe.experts.iter().enumerate() {
                            let inter = ex.w_gate.len() / h;
                            add_linear(&mut tensors, format!("{lp}.mlp.experts.{e}.gate_proj"), inter, h, &ex.w_gate);
                            add_linear(&mut tensors, format!("{lp}.mlp.experts.{e}.up_proj"), inter, h, &ex.w_up);
                            add_linear(&mut tensors, format!("{lp}.mlp.experts.{e}.down_proj"), h, inter, &ex.w_down);
                        }
                        if let Some(ref sh) = moe.shared {
                            let sh_i = sh.w_gate.len() / h;
                            add_linear(&mut tensors, format!("{lp}.mlp.shared_experts.gate_proj"), sh_i, h, &sh.w_gate);
                            add_linear(&mut tensors, format!("{lp}.mlp.shared_experts.up_proj"), sh_i, h, &sh.w_up);
                            add_linear(&mut tensors, format!("{lp}.mlp.shared_experts.down_proj"), h, sh_i, &sh.w_down);
                        }
                    }
                }
            }
        }

        // Write valid SafeTensors binary
        let mut header_entries = Vec::with_capacity(tensors.len());
        let mut payload = Vec::new();
        for (name, (dtype, shape, bytes)) in &tensors {
            let start = payload.len();
            payload.extend_from_slice(bytes);
            let end = payload.len();
            let shape_s: Vec<String> = shape.iter().map(|d| d.to_string()).collect();
            header_entries.push(format!(
                "\"{name}\":{{\"dtype\":\"{dtype}\",\"shape\":[{}],\"data_offsets\":[{start},{end}]}}",
                shape_s.join(",")
            ));
        }
        let header_json = format!("{{{}}}", header_entries.join(","));
        let hdr_bytes = header_json.as_bytes();
        let mut file_bytes = Vec::with_capacity(8 + hdr_bytes.len() + payload.len());
        file_bytes.extend_from_slice(&(hdr_bytes.len() as u64).to_le_bytes());
        file_bytes.extend_from_slice(hdr_bytes);
        file_bytes.extend_from_slice(&payload);
        fs::write(dir.join("model.safetensors"), file_bytes)
            .map_err(|e| BackendError::Device(format!("write model.safetensors: {e}")))?;
        Ok(())
    }

    /// Serialize this synthetic `CpuBlockModel` in the EXACT real Mistral 5 ("NemoChonk") HF format:
    /// `params.json` (`layer_naming_convention="megatron"`, `hybrid_layer_pattern`, `ffn_type="squared_relu"`,
    /// `nope="nope"`, `dsa`, `gdp`, `residual.wide_residual`, `moe`, `converted.PackMxfp4RoutedExperts=true`)
    /// + `consolidated-00001-of-00001.safetensors` with exact Megatron sublayer tensor names,
    /// `BF16 + F32 qscale_weight` linear weights, `U8 + UE8M0` 2-matrix MXFP4 routed experts,
    /// and optional `vision_encoder.*` / `mtp_*` dummy tensors to prove text-only skipping.
    pub fn write_mistral5_params_dir(&self, dir: &Path) -> Result<(), BackendError> {
        fs::create_dir_all(dir)
            .map_err(|e| BackendError::Device(format!("mkdir {}: {e}", dir.display())))?;
        let cfg = &self.cfg;
        let h = cfg.hidden_size;
        let bias_space = if cfg.moe_router_bias_on_logits { "logit" } else { "score" };
        let decay_lb_json = if cfg.gdp_decay_lower_bound > -1.0e20 {
            format!("{}", cfg.gdp_decay_lower_bound)
        } else {
            "null".to_string()
        };
        let params_json = format!(
            "{{\n\
             \x20 \"dim\": {h},\n\
             \x20 \"n_layers\": {},\n\
             \x20 \"head_dim\": {},\n\
             \x20 \"hidden_dim\": {},\n\
             \x20 \"n_heads\": {},\n\
             \x20 \"n_kv_heads\": {},\n\
             \x20 \"norm_eps\": {},\n\
             \x20 \"vocab_size\": {},\n\
             \x20 \"max_position_embeddings\": 1048576,\n\
             \x20 \"rope_theta\": {},\n\
             \x20 \"ffn_type\": \"squared_relu\",\n\
             \x20 \"squared_relu_tanh_clamp_scale\": {},\n\
             \x20 \"nope\": \"nope\",\n\
             \x20 \"layer_naming_convention\": \"megatron\",\n\
             \x20 \"hybrid_layer_pattern\": \"{}\",\n\
             \x20 \"dsa\": {{\"topk\": {}, \"n_heads\": {}, \"head_dim\": {}, \"rope_head_dim\": 0, \"norm_eps\": {}}},\n\
             \x20 \"gdp\": {{\"n_qk_heads\": {}, \"n_v_heads\": {}, \"qk_head_dim\": {}, \"v_head_dim\": {}, \"conv_kernel_size\": {}, \"output_gate\": \"mamba2\", \"num_householder\": {}, \"decay\": {{\"lower_bound\": {decay_lb_json}}}}},\n\
             \x20 \"residual\": {{\"wide_residual\": {{\"num_residuals\": {}, \"retention\": {{\"max_forget\": {}}}}}}},\n\
             \x20 \"moe\": {{\"num_experts\": {}, \"top_k\": {}, \"routed_scale\": {}, \"expert_hidden_dim\": {}, \"num_shared_experts\": {}, \"expert_latent_dim\": {}, \"shortcut_moe_pos1\": {}, \"experts_fake_quant\": \"mxfp4\", \"renorm_strategy\": \"NORMALIZED_SIGMOID\", \"use_load_balancing_bias\": true, \"router_bias_space\": \"{bias_space}\"}},\n\
             \x20 \"quantization\": {{\"qformat_weight\": \"fp8_e4m3\", \"use_ue8m0_for_qscales\": true}},\n\
             \x20 \"converted\": {{\"PackMxfp4RoutedExperts\": true}}\n\
             }}\n",
            cfg.hybrid_layer_pattern.len(),
            cfg.head_dim,
            cfg.intermediate_size,
            cfg.num_attention_heads,
            cfg.num_key_value_heads,
            cfg.rms_norm_eps,
            cfg.vocab_size,
            cfg.rope_theta,
            cfg.ffn_clamp_scale,
            cfg.hybrid_layer_pattern,
            cfg.index_topk,
            cfg.index_n_heads,
            cfg.index_head_dim,
            cfg.indexer_norm_eps,
            cfg.linear_num_key_heads,
            cfg.linear_num_value_heads,
            cfg.linear_key_head_dim,
            cfg.linear_value_head_dim,
            cfg.linear_conv_kernel_dim,
            cfg.gdp_num_householder().max(1),
            cfg.num_residuals,
            cfg.wide_residual_max_forget,
            cfg.num_experts,
            cfg.num_experts_per_tok,
            cfg.moe_routed_scaling_factor,
            cfg.moe_intermediate_size,
            cfg.n_shared_experts.max(1),
            cfg.moe_latent_size,
            cfg.shortcut_moe_pos1,
        );
        fs::write(dir.join("params.json"), params_json)
            .map_err(|e| BackendError::Device(format!("write params.json: {e}")))?;

        let mut tensors: BTreeMap<String, (&'static str, Vec<usize>, Vec<u8>)> = BTreeMap::new();
        let f32_to_bf16_bytes = |vals: &[f32]| -> Vec<u8> {
            let mut out = Vec::with_capacity(vals.len() * 2);
            for &v in vals {
                let bits = v.to_bits();
                let b16 = ((bits.wrapping_add(0x7FFF).wrapping_add((bits >> 16) & 1)) >> 16) as u16;
                out.extend_from_slice(&b16.to_le_bytes());
            }
            out
        };
        let add_bf16 = |map: &mut BTreeMap<String, (&'static str, Vec<usize>, Vec<u8>)>,
                        name: String,
                        shape: Vec<usize>,
                        vals: &[f32]| {
            map.insert(name, ("BF16", shape, f32_to_bf16_bytes(vals)));
        };
        let add_bf16_qscale = |map: &mut BTreeMap<String, (&'static str, Vec<usize>, Vec<u8>)>,
                               base: String,
                               rows: usize,
                               cols: usize,
                               vals: &[f32]| {
            // Emit real HF Mistral 5 BF16 weight + F32 power-of-2 qscale_weight [rows, cols/32]
            let (q, sc_u8) = quantize_mxfp8_matrix(vals, rows, cols);
            let deq = dequantize_mxfp8_matrix(&q, &sc_u8, rows, cols);
            let sc_f32: Vec<f32> = sc_u8.iter().map(|&e| ue8m0_to_f32(e)).collect();
            map.insert(format!("{base}.weight"), ("BF16", vec![rows, cols], f32_to_bf16_bytes(&deq)));
            map.insert(format!("{base}.qscale_weight"), ("F32", vec![rows, cols / 32], f32_slice_to_bytes(&sc_f32)));
        };
        let add_mxfp4 = |map: &mut BTreeMap<String, (&'static str, Vec<usize>, Vec<u8>)>,
                         base: String,
                         rows: usize,
                         cols: usize,
                         vals: &[f32]| {
            let (pk, sc) = quantize_mxfp4_matrix(vals, rows, cols);
            map.insert(format!("{base}.weight"), ("U8", vec![rows, cols / 2], pk));
            map.insert(format!("{base}.weight_scale"), ("U8", vec![rows, cols / 32], sc));
        };

        add_bf16(&mut tensors, "tok_embeddings.weight".into(), vec![cfg.vocab_size, h], &self.embed);
        add_bf16(&mut tensors, "norm.weight".into(), vec![h], &self.final_norm);
        add_bf16(&mut tensors, "output.weight".into(), vec![cfg.vocab_size, h], &self.lm_head);
        if let Some(ref fl) = self.final_wide_read_logit {
            add_bf16(&mut tensors, "wide_residual_readout.read_logit".into(), vec![cfg.num_residuals], fl);
        }
        // Dummy optional vision & MTP weights (proves text-only serving ignores them safely)
        add_bf16(&mut tensors, "vision_encoder.ln_pre.weight".into(), vec![4], &[1.0; 4]);
        add_bf16(&mut tensors, "mtp_norm.weight".into(), vec![4], &[1.0; 4]);

        for (l, lw) in self.layers.iter().enumerate() {
            let s_attn = cfg.block_attn_sublayer[l];
            let lp_attn = format!("layers.{s_attn}");
            add_bf16(&mut tensors, format!("{lp_attn}.attention_norm.weight"), vec![h], &lw.attn_norm);
            if let Some(ref wr) = lw.wide_res {
                let w = cfg.num_residuals;
                add_bf16(&mut tensors, format!("{lp_attn}.attention_connection.reader.read_logit"), vec![w], &wr.mixer_read_logit);
                add_bf16(&mut tensors, format!("{lp_attn}.attention_connection.writer.discount.retention_logit"), vec![w], &wr.mixer_retain_logit);
                add_bf16(&mut tensors, format!("{lp_attn}.attention_connection.writer.write_logit"), vec![w], &wr.mixer_write_logit);
            }
            match (&lw.mixer, self.plan.routes[l]) {
                (CpuMixerWeights::Attn(aw), BlockLayerRoute::Attention { head_dim: l_hd, nkv: l_nkv, .. }) => {
                    let qd = cfg.num_attention_heads * l_hd;
                    let kvd = l_nkv * l_hd;
                    add_bf16_qscale(&mut tensors, format!("{lp_attn}.attention.wq"), qd, h, &aw.wq);
                    add_bf16_qscale(&mut tensors, format!("{lp_attn}.attention.wk"), kvd, h, aw.wk.as_ref().unwrap());
                    add_bf16_qscale(&mut tensors, format!("{lp_attn}.attention.wv"), kvd, h, aw.wv.as_ref().unwrap());
                    add_bf16_qscale(&mut tensors, format!("{lp_attn}.attention.wo"), h, qd, &aw.wo);
                    if let Some(ref dsa) = aw.dsa {
                        let ip = format!("{lp_attn}.attention.indexer");
                        if let Some(ref qw) = dsa.q_input_norm_w {
                            add_bf16(&mut tensors, format!("{ip}.q_input_norm.weight"), vec![h], qw);
                        }
                        if let Some(ref qb) = dsa.q_input_norm_b {
                            add_bf16(&mut tensors, format!("{ip}.q_input_norm.bias"), vec![h], qb);
                        }
                        add_bf16_qscale(&mut tensors, format!("{ip}.wq_b"), cfg.index_n_heads * cfg.index_head_dim, h, &dsa.wq_b);
                        add_bf16(&mut tensors, format!("{ip}.wk.weight"), vec![cfg.index_head_dim, h], &dsa.wk);
                        add_bf16(&mut tensors, format!("{ip}.k_norm.weight"), vec![cfg.index_head_dim], &dsa.k_norm_w);
                        add_bf16(&mut tensors, format!("{ip}.k_norm.bias"), vec![cfg.index_head_dim], &dsa.k_norm_b);
                        add_bf16(&mut tensors, format!("{ip}.weights_proj.weight"), vec![cfg.index_n_heads, h], &dsa.weights_proj);
                    }
                }
                (CpuMixerWeights::Gdp(gw), BlockLayerRoute::GatedDeltaProduct { num_householder, .. }) => {
                    let nv = cfg.linear_num_value_heads;
                    let dk = cfg.linear_key_head_dim;
                    let dv = cfg.linear_value_head_dim;
                    let qd = nv * dk;
                    let kd = nv * num_householder * dk;
                    let vd = nv * num_householder * dv;
                    let v_out = nv * dv;
                    let kc = cfg.linear_conv_kernel_dim;
                    add_bf16(&mut tensors, format!("{lp_attn}.attention.wq.weight"), vec![qd, h], &gw.w_qkv[..qd * h]);
                    add_bf16(&mut tensors, format!("{lp_attn}.attention.wk.weight"), vec![kd, h], &gw.w_qkv[qd * h..(qd + kd) * h]);
                    add_bf16(&mut tensors, format!("{lp_attn}.attention.wv.weight"), vec![vd, h], &gw.w_qkv[(qd + kd) * h..(qd + kd + vd) * h]);
                    add_bf16(&mut tensors, format!("{lp_attn}.attention.q_conv1d.weight"), vec![qd, kc], &gw.conv_w[..qd * kc]);
                    add_bf16(&mut tensors, format!("{lp_attn}.attention.k_conv1d.weight"), vec![kd, kc], &gw.conv_w[qd * kc..(qd + kd) * kc]);
                    add_bf16(&mut tensors, format!("{lp_attn}.attention.v_conv1d.weight"), vec![vd, kc], &gw.conv_w[(qd + kd) * kc..(qd + kd + vd) * kc]);
                    add_bf16(&mut tensors, format!("{lp_attn}.attention.wo_gate.weight"), vec![v_out, h], &gw.w_z);
                    add_bf16(&mut tensors, format!("{lp_attn}.attention.w_decay.weight"), vec![nv, h], &gw.w_a);
                    add_bf16(&mut tensors, format!("{lp_attn}.attention.w_beta.weight"), vec![nv * num_householder, h], &gw.w_b);
                    add_bf16(&mut tensors, format!("{lp_attn}.attention.decay.A_log"), vec![nv], &gw.a_log);
                    add_bf16(&mut tensors, format!("{lp_attn}.attention.decay.dt_bias"), vec![nv], &gw.dt_bias);
                    add_bf16(&mut tensors, format!("{lp_attn}.attention.o_norm.weight"), vec![v_out], &gw.norm_w);
                    add_bf16(&mut tensors, format!("{lp_attn}.attention.wo.weight"), vec![h, v_out], &gw.wo);
                }
                _ => {}
            }
            match &lw.ffn {
                CpuFfnWeights::None => {}
                CpuFfnWeights::Dense(mlp) => {
                    // Dense `-` sublayer lives on `layers.{s_ffn}.*` (exact HF NemoChonk layout)
                    let s_ffn = cfg.block_ffn_sublayer[l].unwrap_or(s_attn);
                    let lp_f = format!("layers.{s_ffn}");
                    let inter = mlp.w_gate.len() / h;
                    add_bf16(&mut tensors, format!("{lp_f}.ffn_norm.weight"), vec![h], &lw.mlp_norm);
                    if let Some(ref wr) = lw.wide_res {
                        let w = cfg.num_residuals;
                        add_bf16(&mut tensors, format!("{lp_f}.ffn_connection.reader.read_logit"), vec![w], &wr.ffn_read_logit);
                        add_bf16(&mut tensors, format!("{lp_f}.ffn_connection.writer.discount.retention_logit"), vec![w], &wr.ffn_retain_logit);
                        add_bf16(&mut tensors, format!("{lp_f}.ffn_connection.writer.write_logit"), vec![w], &wr.ffn_write_logit);
                    }
                    add_bf16_qscale(&mut tensors, format!("{lp_f}.ffn.ffn.w1"), inter, h, &mlp.w_gate);
                    add_bf16_qscale(&mut tensors, format!("{lp_f}.ffn.ffn.w2"), h, inter, &mlp.w_down);
                }
                CpuFfnWeights::Moe(moe) => {
                    // Shortcut Latent MoE lives on `layers.{s_attn}.*` (exact HF NemoChonk layout; `layers.{s_ffn}` empty!)
                    let lp_m = lp_attn;
                    let ne = moe.experts.len();
                    let exp_dim = if cfg.moe_latent_size > 0 { cfg.moe_latent_size } else { h };
                    add_bf16(&mut tensors, format!("{lp_m}.ffn_norm.weight"), vec![h], &lw.mlp_norm);
                    if let Some(ref wr) = lw.wide_res {
                        let w = cfg.num_residuals;
                        add_bf16(&mut tensors, format!("{lp_m}.ffn_connection.reader.read_logit"), vec![w], &wr.ffn_read_logit);
                        add_bf16(&mut tensors, format!("{lp_m}.ffn_connection.writer.discount.retention_logit"), vec![w], &wr.ffn_retain_logit);
                        add_bf16(&mut tensors, format!("{lp_m}.ffn_connection.writer.write_logit"), vec![w], &wr.ffn_write_logit);
                        add_bf16(&mut tensors, format!("{lp_m}.shortcut_moe_reader.read_logit"), vec![w], &wr.shortcut_read_logit);
                    }
                    if let Some(ref sn) = moe.shortcut_norm {
                        add_bf16(&mut tensors, format!("{lp_m}.shortcut_moe_pre_norm.weight"), vec![h], sn);
                    }
                    add_bf16(&mut tensors, format!("{lp_m}.gate.weight"), vec![ne, h], &moe.w_router);
                    if let Some(ref b) = moe.router_bias {
                        tensors.insert(format!("{lp_m}.router_biases"), ("F32", vec![ne], f32_slice_to_bytes(b)));
                    }
                    if let Some(ref ld) = moe.latent_down {
                        add_bf16(&mut tensors, format!("{lp_m}.routed_expert_down_proj.weight"), vec![exp_dim, h], ld);
                    }
                    if let Some(ref ln) = moe.latent_norm {
                        add_bf16(&mut tensors, format!("{lp_m}.routed_expert_norm.weight"), vec![exp_dim], ln);
                    }
                    if let Some(ref lu) = moe.latent_up {
                        add_bf16(&mut tensors, format!("{lp_m}.routed_expert_up_proj.weight"), vec![h, exp_dim], lu);
                    }
                    for (e, ex) in moe.experts.iter().enumerate() {
                        let inter = ex.w_gate.len() / exp_dim;
                        add_mxfp4(&mut tensors, format!("{lp_m}.experts.{e}.w1"), inter, exp_dim, &ex.w_gate);
                        add_mxfp4(&mut tensors, format!("{lp_m}.experts.{e}.w2"), exp_dim, inter, &ex.w_down);
                    }
                    if let Some(ref sh) = moe.shared {
                        let sh_i = sh.w_gate.len() / h;
                        add_bf16_qscale(&mut tensors, format!("{lp_m}.shared_experts.w1"), sh_i, h, &sh.w_gate);
                        add_bf16_qscale(&mut tensors, format!("{lp_m}.shared_experts.w2"), h, sh_i, &sh.w_down);
                    }
                }
            }
        }

        let mut header_entries = Vec::with_capacity(tensors.len());
        let mut payload = Vec::new();
        for (name, (dtype, shape, bytes)) in &tensors {
            let start = payload.len();
            payload.extend_from_slice(bytes);
            let end = payload.len();
            let shape_s: Vec<String> = shape.iter().map(|d| d.to_string()).collect();
            header_entries.push(format!(
                "\"{name}\":{{\"dtype\":\"{dtype}\",\"shape\":[{}],\"data_offsets\":[{start},{end}]}}",
                shape_s.join(",")
            ));
        }
        let header_json = format!("{{{}}}", header_entries.join(","));
        let hdr_bytes = header_json.as_bytes();
        let mut file_bytes = Vec::with_capacity(8 + hdr_bytes.len() + payload.len());
        file_bytes.extend_from_slice(&(hdr_bytes.len() as u64).to_le_bytes());
        file_bytes.extend_from_slice(hdr_bytes);
        file_bytes.extend_from_slice(&payload);
        fs::write(dir.join("consolidated-00001-of-00001.safetensors"), file_bytes)
            .map_err(|e| BackendError::Device(format!("write consolidated safetensors: {e}")))?;
        Ok(())
    }

    /// Serialize this synthetic `CpuBlockModel` in the EXACT real NVIDIA Nemotron 3 / 3.5 HF format
    /// (`model_type: "nemotron_h"`, `layers_block_type`, `backbone.embeddings.weight`,
    /// `backbone.layers.{l}.{norm,mixer.*}`, `backbone.norm_f.weight`, `lm_head.weight`,
    /// mixed BF16 + per-tensor FP8 + NVFP4 group=16, optional `fc1_latent_proj`/`fc2_latent_proj`,
    /// and dummy `mtp.*` tensors to prove text-only skipping).
    pub fn write_nemotron_safetensors_dir(
        &mut self,
        dir: &Path,
        fp8_mamba: bool,
        quantize_lm_head: bool,
    ) -> Result<(), BackendError> {
        fs::create_dir_all(dir)
            .map_err(|e| BackendError::Device(format!("mkdir {}: {e}", dir.display())))?;
        let cfg = &self.cfg;
        let h = cfg.hidden_size;
        let block_types: Vec<&str> = self
            .layers
            .iter()
            .enumerate()
            .map(|(l, lw)| match (&lw.mixer, &lw.ffn, self.plan.routes[l]) {
                (CpuMixerWeights::Mamba2(_), _, BlockLayerRoute::Mamba2 { .. }) => "\"mamba\"",
                (CpuMixerWeights::Attn(_), _, BlockLayerRoute::Attention { .. }) => "\"attention\"",
                (_, CpuFfnWeights::Moe(_), _) => "\"moe\"",
                _ => "\"mlp\"",
            })
            .collect();
        let quant_json = if cfg.quant == crate::model_spec::QuantScheme::NvFp4Group16 {
            ",\n  \"quantization_config\": {\"quant_algo\": \"NVFP4\", \"producer\": {\"name\": \"modelopt\"}}"
        } else {
            ""
        };
        let latent_json = if cfg.moe_latent_size > 0 {
            format!(",\n  \"moe_latent_size\": {}", cfg.moe_latent_size)
        } else {
            String::new()
        };
        let cfg_json = format!(
            "{{\n\
             \x20 \"model_type\": \"nemotron_h\",\n\
             \x20 \"hidden_size\": {h},\n\
             \x20 \"num_hidden_layers\": {},\n\
             \x20 \"num_attention_heads\": {},\n\
             \x20 \"num_key_value_heads\": {},\n\
             \x20 \"head_dim\": {},\n\
             \x20 \"intermediate_size\": {},\n\
             \x20 \"mlp_hidden_act\": \"relu2\",\n\
             \x20 \"vocab_size\": {},\n\
             \x20 \"layer_norm_epsilon\": {},\n\
             \x20 \"tie_word_embeddings\": {},\n\
             \x20 \"mamba_num_heads\": {},\n\
             \x20 \"mamba_head_dim\": {},\n\
             \x20 \"ssm_state_size\": {},\n\
             \x20 \"n_groups\": {},\n\
             \x20 \"conv_kernel\": {},\n\
             \x20 \"use_conv_bias\": {},\n\
             \x20 \"time_step_limit\": [{}, {}],\n\
             \x20 \"n_routed_experts\": {},\n\
             \x20 \"num_experts_per_tok\": {},\n\
             \x20 \"moe_intermediate_size\": {},\n\
             \x20 \"moe_shared_expert_intermediate_size\": {},\n\
             \x20 \"n_group\": {},\n\
             \x20 \"topk_group\": {},\n\
             \x20 \"norm_topk_prob\": {},\n\
             \x20 \"routed_scaling_factor\": {},\n\
             \x20 \"layers_block_type\": [{}]{latent_json}{quant_json}\n\
             }}\n",
            cfg.num_hidden_layers,
            cfg.num_attention_heads,
            cfg.num_key_value_heads,
            cfg.head_dim,
            cfg.intermediate_size,
            cfg.vocab_size,
            cfg.rms_norm_eps,
            cfg.tie_word_embeddings,
            cfg.mamba_num_heads,
            cfg.mamba_head_dim,
            cfg.ssm_state_size,
            cfg.mamba_n_groups,
            cfg.mamba_conv_kernel,
            cfg.mamba_use_conv_bias,
            cfg.mamba_dt_min,
            if cfg.mamba_dt_max.is_finite() { cfg.mamba_dt_max } else { 1.0e9 },
            cfg.num_experts,
            cfg.num_experts_per_tok,
            cfg.moe_intermediate_size,
            cfg.shared_expert_intermediate_size,
            cfg.moe_n_group,
            cfg.moe_topk_group,
            cfg.norm_topk_prob,
            cfg.moe_routed_scaling_factor,
            block_types.join(", "),
        );
        fs::write(dir.join("config.json"), cfg_json)
            .map_err(|e| BackendError::Device(format!("write config.json: {e}")))?;

        let mut tensors: BTreeMap<String, (&'static str, Vec<usize>, Vec<u8>)> = BTreeMap::new();
        let f32_to_bf16_bytes = |vals: &[f32]| -> Vec<u8> {
            let mut out = Vec::with_capacity(vals.len() * 2);
            for &v in vals {
                let bits = v.to_bits();
                let b16 = ((bits.wrapping_add(0x7FFF).wrapping_add((bits >> 16) & 1)) >> 16) as u16;
                out.extend_from_slice(&b16.to_le_bytes());
            }
            out
        };
        let add_bf16 = |map: &mut BTreeMap<String, (&'static str, Vec<usize>, Vec<u8>)>,
                        name: String,
                        shape: Vec<usize>,
                        vals: &[f32]| {
            map.insert(name, ("BF16", shape, f32_to_bf16_bytes(vals)));
        };
        let is_nvfp4 = cfg.quant == crate::model_spec::QuantScheme::NvFp4Group16;
        let add_nvfp4_or_bf16 = |map: &mut BTreeMap<String, (&'static str, Vec<usize>, Vec<u8>)>,
                                 base: String,
                                 rows: usize,
                                 cols: usize,
                                 vals: &mut Vec<f32>| {
            if is_nvfp4 && cols.is_multiple_of(16) {
                let (pk, sc, s2) = quantize_nvfp4_matrix(vals, rows, cols);
                *vals = dequantize_nvfp4_matrix(&pk, &sc, s2, rows, cols);
                map.insert(format!("{base}.weight"), ("U8", vec![rows, cols / 2], pk));
                map.insert(format!("{base}.weight_scale"), ("F8_E4M3", vec![rows, cols / 16], sc));
                map.insert(format!("{base}.weight_scale_2"), ("F32", vec![], s2.to_le_bytes().to_vec()));
            } else {
                map.insert(format!("{base}.weight"), ("BF16", vec![rows, cols], f32_to_bf16_bytes(vals)));
            }
        };
        let add_mamba_linear = |map: &mut BTreeMap<String, (&'static str, Vec<usize>, Vec<u8>)>,
                                base: String,
                                rows: usize,
                                cols: usize,
                                vals: &mut Vec<f32>| {
            if is_nvfp4 && fp8_mamba {
                let (q, sc) = quantize_per_tensor_fp8_matrix(vals, rows, cols);
                *vals = dequantize_per_tensor_fp8_matrix(&q, sc, rows, cols);
                map.insert(format!("{base}.weight"), ("F8_E4M3", vec![rows, cols], q));
                map.insert(format!("{base}.weight_scale"), ("F32", vec![], sc.to_le_bytes().to_vec()));
            } else {
                map.insert(format!("{base}.weight"), ("BF16", vec![rows, cols], f32_to_bf16_bytes(vals)));
            }
        };

        add_bf16(&mut tensors, "backbone.embeddings.weight".into(), vec![cfg.vocab_size, h], &self.embed);
        add_bf16(&mut tensors, "backbone.norm_f.weight".into(), vec![h], &self.final_norm);
        if !cfg.tie_word_embeddings {
            if quantize_lm_head {
                add_nvfp4_or_bf16(&mut tensors, "lm_head".into(), cfg.vocab_size, h, &mut self.lm_head);
            } else {
                add_bf16(&mut tensors, "lm_head.weight".into(), vec![cfg.vocab_size, h], &self.lm_head);
            }
        }
        // Dummy MTP tensor to verify text-only skipping
        add_bf16(&mut tensors, "mtp.layers.0.norm.weight".into(), vec![4], &[1.0; 4]);

        for (l, lw) in self.layers.iter_mut().enumerate() {
            let lp = format!("backbone.layers.{l}");
            match (&mut lw.mixer, &mut lw.ffn, self.plan.routes[l]) {
                (CpuMixerWeights::Mamba2(mw), _, BlockLayerRoute::Mamba2 { .. }) => {
                    let proj_sz = cfg.mamba2_proj_size();
                    let conv_dim = cfg.mamba2_conv_dim();
                    let d_inner = cfg.mamba2_d_inner();
                    let nh = cfg.mamba_num_heads;
                    add_bf16(&mut tensors, format!("{lp}.norm.weight"), vec![h], &lw.attn_norm);
                    add_mamba_linear(&mut tensors, format!("{lp}.mixer.in_proj"), proj_sz, h, &mut mw.in_proj);
                    tensors.insert(format!("{lp}.mixer.conv1d.weight"), ("F32", vec![conv_dim, 1, 4], f32_slice_to_bytes(&mw.conv_w)));
                    if let Some(ref cb) = mw.conv_b {
                        tensors.insert(format!("{lp}.mixer.conv1d.bias"), ("F32", vec![conv_dim], f32_slice_to_bytes(cb)));
                    }
                    tensors.insert(format!("{lp}.mixer.A_log"), ("F32", vec![nh], f32_slice_to_bytes(&mw.a_log)));
                    tensors.insert(format!("{lp}.mixer.dt_bias"), ("F32", vec![nh], f32_slice_to_bytes(&mw.dt_bias)));
                    tensors.insert(format!("{lp}.mixer.D"), ("F32", vec![nh], f32_slice_to_bytes(&mw.d_skip)));
                    tensors.insert(format!("{lp}.mixer.norm.weight"), ("F32", vec![d_inner], f32_slice_to_bytes(&mw.norm_w)));
                    add_mamba_linear(&mut tensors, format!("{lp}.mixer.out_proj"), h, d_inner, &mut mw.out_proj);
                }
                (CpuMixerWeights::Attn(aw), _, BlockLayerRoute::Attention { head_dim: l_hd, nkv: l_nkv, .. }) => {
                    let qd = cfg.num_attention_heads * l_hd;
                    let kvd = l_nkv * l_hd;
                    add_bf16(&mut tensors, format!("{lp}.norm.weight"), vec![h], &lw.attn_norm);
                    // Real Nemotron-3.5-Lightning/Ultra NVFP4 keeps attention Q/K/V/O in BF16 (ignored by modelopt)
                    add_bf16(&mut tensors, format!("{lp}.mixer.q_proj.weight"), vec![qd, h], &aw.wq);
                    add_bf16(&mut tensors, format!("{lp}.mixer.k_proj.weight"), vec![kvd, h], aw.wk.as_ref().unwrap());
                    add_bf16(&mut tensors, format!("{lp}.mixer.v_proj.weight"), vec![kvd, h], aw.wv.as_ref().unwrap());
                    add_bf16(&mut tensors, format!("{lp}.mixer.o_proj.weight"), vec![h, qd], &aw.wo);
                }
                (_, CpuFfnWeights::Dense(mlp), _) => {
                    let inter = mlp.w_gate.len() / h;
                    add_bf16(&mut tensors, format!("{lp}.norm.weight"), vec![h], &lw.mlp_norm);
                    add_bf16(&mut tensors, format!("{lp}.mixer.up_proj.weight"), vec![inter, h], &mlp.w_gate);
                    add_bf16(&mut tensors, format!("{lp}.mixer.down_proj.weight"), vec![h, inter], &mlp.w_down);
                }
                (_, CpuFfnWeights::Moe(moe), _) => {
                    let ne = moe.experts.len();
                    let exp_dim = if cfg.moe_latent_size > 0 { cfg.moe_latent_size } else { h };
                    add_bf16(&mut tensors, format!("{lp}.norm.weight"), vec![h], &lw.mlp_norm);
                    add_bf16(&mut tensors, format!("{lp}.mixer.gate.weight"), vec![ne, h], &moe.w_router);
                    if let Some(ref b) = moe.router_bias {
                        tensors.insert(format!("{lp}.mixer.gate.e_score_correction_bias"), ("F32", vec![ne], f32_slice_to_bytes(b)));
                    }
                    if let Some(ref ld) = moe.latent_down {
                        // Real Nemotron-3-Ultra-NVFP4 keeps fc1_latent_proj/fc2_latent_proj in BF16 (ignored by modelopt)
                        add_bf16(&mut tensors, format!("{lp}.mixer.fc1_latent_proj.weight"), vec![exp_dim, h], ld);
                    }
                    if let Some(ref lu) = moe.latent_up {
                        add_bf16(&mut tensors, format!("{lp}.mixer.fc2_latent_proj.weight"), vec![h, exp_dim], lu);
                    }
                    for (e, ex) in moe.experts.iter_mut().enumerate() {
                        let inter = ex.w_gate.len() / exp_dim;
                        add_nvfp4_or_bf16(&mut tensors, format!("{lp}.mixer.experts.{e}.up_proj"), inter, exp_dim, &mut ex.w_gate);
                        add_nvfp4_or_bf16(&mut tensors, format!("{lp}.mixer.experts.{e}.down_proj"), exp_dim, inter, &mut ex.w_down);
                    }
                    if let Some(ref mut sh) = moe.shared {
                        let sh_i = sh.w_gate.len() / h;
                        add_mamba_linear(&mut tensors, format!("{lp}.mixer.shared_experts.up_proj"), sh_i, h, &mut sh.w_gate);
                        add_mamba_linear(&mut tensors, format!("{lp}.mixer.shared_experts.down_proj"), h, sh_i, &mut sh.w_down);
                    }
                }
                _ => {}
            }
        }

        let mut header_entries = Vec::with_capacity(tensors.len());
        let mut payload = Vec::new();
        for (name, (dtype, shape, bytes)) in &tensors {
            let start = payload.len();
            payload.extend_from_slice(bytes);
            let end = payload.len();
            let shape_s: Vec<String> = shape.iter().map(|d| d.to_string()).collect();
            header_entries.push(format!(
                "\"{name}\":{{\"dtype\":\"{dtype}\",\"shape\":[{}],\"data_offsets\":[{start},{end}]}}",
                shape_s.join(",")
            ));
        }
        let header_json = format!("{{{}}}", header_entries.join(","));
        let hdr_bytes = header_json.as_bytes();
        let mut file_bytes = Vec::with_capacity(8 + hdr_bytes.len() + payload.len());
        file_bytes.extend_from_slice(&(hdr_bytes.len() as u64).to_le_bytes());
        file_bytes.extend_from_slice(hdr_bytes);
        file_bytes.extend_from_slice(&payload);
        fs::write(dir.join("model.safetensors"), file_bytes)
            .map_err(|e| BackendError::Device(format!("write model.safetensors: {e}")))?;
        Ok(())
    }
}

/// Multi-slot continuous-batching CPU session executing a `CpuBlockModel` with Paged KV & Preemption.
pub struct CpuBlockSession<'a> {
    model: &'a CpuBlockModel,
    max_batch: usize,
    slot_used: Vec<bool>,
    slot_pos: Vec<usize>,
    kv_pool: CpuPagedKvPool,
    /// `[slot][linear_idx][conv_elems]`
    conv_states: Vec<Vec<Vec<f32>>>,
    /// `[slot][linear_idx][gdn_elems]`
    gdn_states: Vec<Vec<Vec<f32>>>,
}

impl<'a> CpuBlockSession<'a> {
    pub fn new(
        model: &'a CpuBlockModel,
        max_batch: usize,
        max_seq: usize,
        num_phys_blocks: usize,
    ) -> Result<Self, BackendError> {
        let conv_elems = model.plan.conv_state_bytes_per_layer / 4;
        let gdn_elems = model.plan.gdn_state_bytes_per_layer / 4;
        let n_lin = model.plan.num_linear_layers;
        let mut kv_pool = if model.plan.num_mla_layers > 0 {
            let k_stride = model.cfg.mla_latent_dim();
            let v_stride = if model.plan.has_dsa {
                model.cfg.index_head_dim
            } else {
                1
            };
            CpuPagedKvPool::new_with_strides(
                max_batch,
                max_seq,
                model.plan.num_mla_layers,
                k_stride,
                v_stride,
                num_phys_blocks,
            )
        } else if model.plan.has_hetero_kv {
            CpuPagedKvPool::new_hetero(
                max_batch,
                max_seq,
                &model.plan.kv_pool_specs,
                num_phys_blocks,
            )
        } else {
            CpuPagedKvPool::new(
                max_batch,
                max_seq,
                model.plan.num_attn_layers,
                model.cfg.num_key_value_heads,
                model.cfg.head_dim,
                num_phys_blocks,
            )
        };
        if model.plan.has_sparse_gqa {
            kv_pool.enable_idx_k(model.cfg.index_head_dim);
        }
        Ok(Self {
            model,
            max_batch,
            slot_used: vec![false; max_batch],
            slot_pos: vec![0; max_batch],
            kv_pool,
            conv_states: vec![vec![vec![0.0f32; conv_elems]; n_lin]; max_batch],
            gdn_states: vec![vec![vec![0.0f32; gdn_elems]; n_lin]; max_batch],
        })
    }

    pub fn batch_alloc_slot(&mut self) -> Option<usize> {
        for (i, u) in self.slot_used.iter_mut().enumerate() {
            if !*u {
                *u = true;
                self.slot_pos[i] = 0;
                return Some(i);
            }
        }
        None
    }

    pub fn batch_free_slot(&mut self, sid: usize) {
        if sid < self.max_batch {
            self.slot_used[sid] = false;
            self.slot_pos[sid] = 0;
            self.kv_pool.free_slot(sid);
            for v in &mut self.conv_states[sid] {
                v.fill(0.0);
            }
            for v in &mut self.gdn_states[sid] {
                v.fill(0.0);
            }
        }
    }

    pub fn batch_slot_pos(&self, sid: usize) -> usize {
        self.slot_pos.get(sid).copied().unwrap_or(0)
    }

    pub fn batch_slot_blocks_held(&self, sid: usize) -> usize {
        self.kv_pool.slot_blocks_held(sid)
    }

    pub fn kv_pool_stats(&self) -> (usize, usize) {
        self.kv_pool.stats()
    }

    pub fn batch_save_slot_to_ram(
        &self,
        sid: usize,
    ) -> Result<Option<PreemptedSlotRamState>, BackendError> {
        if sid >= self.max_batch {
            return Err(BackendError::Shape(format!("invalid slot {sid}")));
        }
        let pos = self.slot_pos[sid];
        let linear_layers = (0..self.model.plan.num_linear_layers)
            .map(|li| {
                (
                    f32_slice_to_bytes(&self.conv_states[sid][li]),
                    f32_slice_to_bytes(&self.gdn_states[sid][li]),
                )
            })
            .collect();
        let full_layers = self.kv_pool.save_slot_to_ram(sid);
        Ok(Some(PreemptedSlotRamState {
            pos,
            has_decoded: pos > 0,
            ple_tok_hist: [0, 0],
            ple_conv_bytes: Vec::new(),
            linear_layers,
            full_layers,
            mtp_h_bytes: Vec::new(),
            mtp_kv_layer: None,
            gdn_parity: None,
        }))
    }

    pub fn batch_restore_slot_from_ram(
        &mut self,
        sid: usize,
        state: &PreemptedSlotRamState,
    ) -> Result<bool, BackendError> {
        if sid >= self.max_batch {
            return Err(BackendError::Shape(format!("invalid slot {sid}")));
        }
        if state.linear_layers.len() != self.model.plan.num_linear_layers {
            return Err(BackendError::Shape("linear_layers count mismatch on restore".into()));
        }
        if self.model.plan.num_attn_layers > 0 && state.pos > 0 {
            self.kv_pool
                .restore_slot_from_ram(sid, state.pos, &state.full_layers)?;
        }
        for (li, (cb, gb)) in state.linear_layers.iter().enumerate() {
            bytes_to_f32_slice(cb, &mut self.conv_states[sid][li])?;
            bytes_to_f32_slice(gb, &mut self.gdn_states[sid][li])?;
        }
        self.slot_pos[sid] = state.pos;
        Ok(true)
    }

    pub fn prefill_slot(&mut self, sid: usize, tokens: &[u32]) -> Result<Vec<f32>, BackendError> {
        if tokens.is_empty() {
            return Err(BackendError::Shape("empty prompt".into()));
        }
        let mut last_logits = Vec::new();
        for &tok in tokens {
            last_logits = self.step_one_slot(sid, tok)?;
        }
        Ok(last_logits)
    }

    /// Row-independent batched decode: every slot executes independently with identical reduction order.
    pub fn decode_batch(
        &mut self,
        sids: &[usize],
        tokens: &[u32],
    ) -> Result<Vec<Vec<f32>>, BackendError> {
        if sids.len() != tokens.len() {
            return Err(BackendError::Shape("sids/tokens length mismatch".into()));
        }
        let mut out = Vec::with_capacity(sids.len());
        for (&sid, &tok) in sids.iter().zip(tokens.iter()) {
            out.push(self.step_one_slot(sid, tok)?);
        }
        Ok(out)
    }

    pub fn argmax(logits: &[f32]) -> u32 {
        let mut best_i = 0usize;
        let mut best_v = f32::NEG_INFINITY;
        for (i, &v) in logits.iter().enumerate() {
            if v > best_v {
                best_v = v;
                best_i = i;
            }
        }
        best_i as u32
    }

    fn step_one_slot(&mut self, sid: usize, tok: u32) -> Result<Vec<f32>, BackendError> {
        let cfg = &self.model.cfg;
        let h = cfg.hidden_size;
        let pos = self.slot_pos[sid];
        if self.model.plan.num_attn_layers > 0 {
            self.kv_pool.ensure_tokens(sid, pos + 1)?;
        }
        let tid = (tok as usize).min(cfg.vocab_size - 1);
        let mut x: Vec<f32> = self.model.embed[tid * h..(tid + 1) * h]
            .iter()
            .map(|&v| v * cfg.embed_scale)
            .collect();
        let w_streams = cfg.num_residuals;
        let mut x_wide: Vec<f32> = if w_streams > 1 {
            let mut buf = vec![0.0f32; w_streams * h];
            if cfg.wide_residual_repeat_embed {
                for s in 0..w_streams {
                    buf[s * h..(s + 1) * h].copy_from_slice(&x);
                }
            } else {
                buf[..h].copy_from_slice(&x);
            }
            buf
        } else {
            Vec::new()
        };
        let wide_read = |wide: &[f32], weights: &[f32]| -> Vec<f32> {
            let mut out = vec![0.0f32; h];
            for c in 0..h {
                let mut acc = 0.0f64;
                for r in 0..w_streams {
                    acc += (weights[r] as f64) * (wide[r * h + c] as f64);
                }
                out[c] = acc as f32;
            }
            out
        };
        let wide_write = |wide: &mut [f32], delta: &[f32], retain: &[f32], write: &[f32]| {
            for c in 0..h {
                let d = delta[c] as f64;
                for r in 0..w_streams {
                    let cur = wide[r * h + c] as f64;
                    wide[r * h + c] = (cur * (retain[r] as f64) + d * (write[r] as f64)) as f32;
                }
            }
        };
        let ple_inputs: Option<Vec<Vec<f32>>> = if cfg.has_ple() {
            let dp = cfg.hidden_size_per_layer_input;
            let nl = cfg.num_hidden_layers;
            let tot = nl * dp;
            let ptid = if (tok as usize) < cfg.vocab_size_per_layer_input {
                tok as usize
            } else {
                0
            };
            let pe = self.model.ple_embed.as_ref().unwrap();
            let mp = self.model.ple_model_proj.as_ref().unwrap();
            let pn = self.model.ple_proj_norm.as_ref().unwrap();
            let proj_raw = matvec_f64(&x, mp, tot, h);
            let inv_sqrt_h = 1.0 / (h as f64).sqrt();
            let sqrt_dp = (dp as f64).sqrt();
            let inv_sqrt_2 = std::f64::consts::FRAC_1_SQRT_2;
            let mut per_l = Vec::with_capacity(nl);
            for l in 0..nl {
                let p_sc: Vec<f32> = proj_raw[l * dp..(l + 1) * dp]
                    .iter()
                    .map(|&v| ((v as f64) * inv_sqrt_h) as f32)
                    .collect();
                let p_norm = rmsnorm_f64(&p_sc, pn, cfg.rms_norm_eps, RmsNormKind::Standard);
                let tok_sl = &pe[ptid * tot + l * dp..ptid * tot + (l + 1) * dp];
                let blended: Vec<f32> = (0..dp)
                    .map(|j| (((p_norm[j] as f64) + (tok_sl[j] as f64) * sqrt_dp) * inv_sqrt_2) as f32)
                    .collect();
                per_l.push(blended);
            }
            Some(per_l)
        } else {
            None
        };

        for (l, layer) in self.model.layers.iter().enumerate() {
            let x_mixer_in = if let Some(ref wr) = layer.wide_res {
                wide_read(&x_wide, &wr.mixer_read)
            } else {
                x.clone()
            };
            let has_mixer = !matches!(layer.mixer, CpuMixerWeights::None);
            let has_ffn = !matches!(layer.ffn, CpuFfnWeights::None);
            let x_pre_shortcut = if cfg.shortcut_moe_pos1 && has_mixer && has_ffn {
                Some(if let Some(ref wr) = layer.wide_res {
                    let sc_w = wr.shortcut_read.as_deref().unwrap_or(&wr.ffn_read);
                    wide_read(&x_wide, sc_w)
                } else {
                    x.clone()
                })
            } else {
                None
            };
            if has_mixer {
            let xn = rmsnorm_f64(&x_mixer_in, &layer.attn_norm, cfg.rms_norm_eps, cfg.norm_kind);
            if cfg.postnorm && layer.wide_res.is_none() {
                x = xn.clone();
            }
            let attn_out = match (&layer.mixer, self.model.plan.routes[l]) {
                (CpuMixerWeights::None, _) => unreachable!(),
                (
                    CpuMixerWeights::Attn(aw),
                    BlockLayerRoute::Attention {
                        attn_idx,
                        window,
                        is_full,
                        head_dim: hd,
                        nkv,
                        kv_shared,
                        has_sparse_idx,
                    },
                ) => {
                    let nq = cfg.num_attention_heads;
                    let mut q = matvec_f64(&xn, &aw.wq, nq * hd, h);
                    if let Some(ref qn) = aw.q_norm {
                        if cfg.qk_norm_per_layer {
                            q = rmsnorm_f64(&q, qn, cfg.rms_norm_eps, cfg.norm_kind);
                        } else {
                            for qh in 0..nq {
                                let sl = rmsnorm_f64(&q[qh * hd..(qh + 1) * hd], qn, cfg.rms_norm_eps, cfg.norm_kind);
                                q[qh * hd..(qh + 1) * hd].copy_from_slice(&sl);
                            }
                        }
                    }
                    if !cfg.use_nope {
                        apply_rope_layer_cfg(&mut q, nq, hd, pos, is_full, cfg);
                    }
                    if !kv_shared {
                        let wk = aw.wk.as_ref().expect("non-shared layer must have wk");
                        let k_raw = matvec_f64(&xn, wk, nkv * hd, h);
                        let mut k = k_raw.clone();
                        if let Some(ref kn) = aw.k_norm {
                            if cfg.qk_norm_per_layer {
                                k = rmsnorm_f64(&k, kn, cfg.rms_norm_eps, cfg.norm_kind);
                            } else {
                                for kvh in 0..nkv {
                                    let sl = rmsnorm_f64(&k[kvh * hd..(kvh + 1) * hd], kn, cfg.rms_norm_eps, cfg.norm_kind);
                                    k[kvh * hd..(kvh + 1) * hd].copy_from_slice(&sl);
                                }
                            }
                        }
                        if !cfg.use_nope {
                            apply_rope_layer_cfg(&mut k, nkv, hd, pos, is_full, cfg);
                        }
                        let mut v = if let Some(ref wv) = aw.wv {
                            matvec_f64(&xn, wv, nkv * hd, h)
                        } else {
                            k_raw
                        };
                        if cfg.use_v_norm {
                            let ones = vec![1.0f32; hd];
                            for kvh in 0..nkv {
                                let sl = rmsnorm_f64(&v[kvh * hd..(kvh + 1) * hd], &ones, cfg.rms_norm_eps, RmsNormKind::Standard);
                                v[kvh * hd..(kvh + 1) * hd].copy_from_slice(&sl);
                            }
                        }
                        self.kv_pool.write_kv(attn_idx, sid, pos, &k, &v);
                    }

                    let attended_positions: Vec<usize> = if let (true, Some(ref dsa)) = (has_sparse_idx, &aw.dsa) {
                        let h_idx = cfg.index_n_heads;
                        let d_idx = cfg.index_head_dim;
                        let idx_eps = if cfg.use_nope { cfg.indexer_norm_eps } else { cfg.rms_norm_eps };
                        let k_raw_idx = matvec_f64(&xn, &dsa.wk, d_idx, h);
                        let mut k_normed_idx = layernorm_f64(&k_raw_idx, &dsa.k_norm_w, &dsa.k_norm_b, idx_eps);
                        if !cfg.use_nope {
                            let d_rope_idx = d_idx.min(hd);
                            let (inv_freq, cos_sin_scale) = cfg
                                .compute_rope_inv_freq_for_dim_ex(
                                    ((((hd as f64) * cfg.partial_rotary_factor) as usize) & !1).max(2).min(hd),
                                    hd,
                                    cfg.rope_theta,
                                    &cfg.rope_type,
                                )
                                .unwrap();
                            let half_r = (d_rope_idx / 2).min(inv_freq.len());
                            for i in 0..half_r {
                                let ang = (pos as f64) * inv_freq[i];
                                let c = ang.cos() * cos_sin_scale;
                                let s = ang.sin() * cos_sin_scale;
                                let x0 = k_normed_idx[i] as f64;
                                let x1 = k_normed_idx[half_r + i] as f64;
                                k_normed_idx[i] = (x0 * c - x1 * s) as f32;
                                k_normed_idx[half_r + i] = (x0 * s + x1 * c) as f32;
                            }
                        }
                        self.kv_pool.write_idx_k(attn_idx, sid, pos, &k_normed_idx);

                        if pos + 1 <= cfg.index_topk {
                            (0..=pos).collect()
                        } else {
                            let q_in_idx = if let (Some(ref qnw), Some(ref qnb)) = (&dsa.q_input_norm_w, &dsa.q_input_norm_b) {
                                layernorm_f64(&xn, qnw, qnb, idx_eps)
                            } else {
                                xn.clone()
                            };
                            let mut q_idx = matvec_f64(&q_in_idx, &dsa.wq_b, h_idx * d_idx, h);
                            if !cfg.use_nope {
                                let d_rope_idx = d_idx.min(hd);
                                let (inv_freq, cos_sin_scale) = cfg
                                    .compute_rope_inv_freq_for_dim_ex(
                                        ((((hd as f64) * cfg.partial_rotary_factor) as usize) & !1).max(2).min(hd),
                                        hd,
                                        cfg.rope_theta,
                                        &cfg.rope_type,
                                    )
                                    .unwrap();
                                let half_r = (d_rope_idx / 2).min(inv_freq.len());
                                for hi in 0..h_idx {
                                    let seg = &mut q_idx[hi * d_idx..hi * d_idx + d_rope_idx];
                                    for i in 0..half_r {
                                        let ang = (pos as f64) * inv_freq[i];
                                        let c = ang.cos() * cos_sin_scale;
                                        let s = ang.sin() * cos_sin_scale;
                                        let x0 = seg[i] as f64;
                                        let x1 = seg[half_r + i] as f64;
                                        seg[i] = (x0 * c - x1 * s) as f32;
                                        seg[half_r + i] = (x0 * s + x1 * c) as f32;
                                    }
                                }
                            }
                            let mut w_idx = matvec_f64(&xn, &dsa.weights_proj, h_idx, h);
                            if cfg.use_nope {
                                let ws = ((d_idx as f64).sqrt() * (h_idx as f64).sqrt()).recip();
                                for wv in &mut w_idx {
                                    *wv = ((*wv as f64) * ws) as f32;
                                }
                            }
                            let mut sc_list: Vec<(usize, f64)> = Vec::with_capacity(pos + 1);
                            for t in 0..=pos {
                                let kt = self.kv_pool.read_idx_k(attn_idx, sid, t);
                                let mut s = 0.0f64;
                                for hi in 0..h_idx {
                                    let qh = &q_idx[hi * d_idx..(hi + 1) * d_idx];
                                    let mut dot = 0.0f64;
                                    for d in 0..d_idx {
                                        dot += (qh[d] as f64) * (kt[d] as f64);
                                    }
                                    s += (w_idx[hi] as f64) * dot.max(0.0);
                                }
                                sc_list.push((t, s));
                            }
                            sc_list.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
                            sc_list.truncate(cfg.index_topk);
                            let mut idxs: Vec<usize> = sc_list.into_iter().map(|(t, _)| t).collect();
                            idxs.sort_unstable();
                            idxs
                        }
                    } else {
                        let start = if window == 0 {
                            0
                        } else {
                            (pos + 1).saturating_sub(window)
                        };
                        (start..=pos).collect()
                    };

                    let scale = if cfg.attn_scale_one {
                        1.0f64
                    } else {
                        (cfg.qk_scale_factor as f64) / (hd as f64).sqrt()
                    };
                    let group = nq / nkv;
                    let mut ctx = vec![0.0f32; nq * hd];
                    for qh in 0..nq {
                        let kvh = qh / group;
                        let q_sl = &q[qh * hd..(qh + 1) * hd];
                        let mut scores = Vec::with_capacity(attended_positions.len());
                        let mut max_s = f64::NEG_INFINITY;
                        for &p in &attended_positions {
                            let (kp, _) = self.kv_pool.read_kv(attn_idx, sid, p);
                            let k_sl = &kp[kvh * hd..(kvh + 1) * hd];
                            let mut dot = 0.0f64;
                            for d in 0..hd {
                                dot += (q_sl[d] as f64) * (k_sl[d] as f64);
                            }
                            let mut s = dot * scale;
                            if cfg.attn_logit_softcap > 0.0 {
                                let cap = cfg.attn_logit_softcap as f64;
                                s = cap * (s / cap).tanh();
                            }
                            if s > max_s {
                                max_s = s;
                            }
                            scores.push(s);
                        }
                        let mut sum_e = 0.0f64;
                        for s in &mut scores {
                            *s = (*s - max_s).exp();
                            sum_e += *s;
                        }
                        let inv_e = 1.0 / sum_e;
                        let mut acc = vec![0.0f64; hd];
                        for (idx, &p) in attended_positions.iter().enumerate() {
                            let w = scores[idx] * inv_e;
                            let (_, vp) = self.kv_pool.read_kv(attn_idx, sid, p);
                            let v_sl = &vp[kvh * hd..(kvh + 1) * hd];
                            for d in 0..hd {
                                acc[d] += w * (v_sl[d] as f64);
                            }
                        }
                        for d in 0..hd {
                            ctx[qh * hd + d] = acc[d] as f32;
                        }
                    }
                    matvec_f64(&ctx, &aw.wo, h, nq * hd)
                }
                (CpuMixerWeights::Mla(mw), BlockLayerRoute::LatentMla { attn_idx, .. }) => {
                    // Exact uncompressed f64 reference MLA (+ optional Decoupled DSA):
                    // proves GPU Absorbed MLA matches uncompressed K_nope = W_UK * c_kv, V = W_UV * c_kv!
                    let nq = cfg.num_attention_heads;
                    let r_kv = cfg.kv_lora_rank;
                    let d_nope = cfg.qk_nope_head_dim;
                    let d_rope = cfg.qk_rope_head_dim;
                    let d_v = cfg.v_head_dim;
                    let (inv_freq, cos_sin_scale) = cfg
                        .compute_rope_inv_freq_for_dim(d_rope, d_rope)
                        .expect("valid MLA RoPE");
                    let apply_rope_vec = |v: &mut [f32], p: usize| {
                        if cfg.mla_use_nope {
                            return;
                        }
                        let half = d_rope / 2;
                        for (i, &freq) in inv_freq.iter().enumerate() {
                            let ang = (p as f64) * freq;
                            let c = ang.cos() * cos_sin_scale;
                            let s = ang.sin() * cos_sin_scale;
                            let (i0, i1) = if cfg.mla_rope_interleaved {
                                (2 * i, 2 * i + 1)
                            } else {
                                (i, half + i)
                            };
                            let x0 = v[i0] as f64;
                            let x1 = v[i1] as f64;
                            v[i0] = (x0 * c - x1 * s) as f32;
                            v[i1] = (x0 * s + x1 * c) as f32;
                        }
                    };
                    let (qa_normed, q_full) = if let Some(ref qa_w) = mw.q_a_proj {
                        let qa = matvec_f64(&xn, qa_w, cfg.q_lora_rank, h);
                        let qan = if let Some(ref nw) = mw.q_a_norm {
                            rmsnorm_f64(&qa, nw, cfg.rms_norm_eps, cfg.norm_kind)
                        } else {
                            qa
                        };
                        let qb = matvec_f64(&qan, &mw.q_b_or_proj, nq * (d_nope + d_rope), cfg.q_lora_rank);
                        (qan, qb)
                    } else {
                        (xn.clone(), matvec_f64(&xn, &mw.q_b_or_proj, nq * (d_nope + d_rope), h))
                    };
                    let kv_a = matvec_f64(&xn, &mw.kv_a_proj_with_mqa, r_kv + d_rope, h);
                    let c_kv = rmsnorm_f64(&kv_a[..r_kv], &mw.kv_a_norm, cfg.rms_norm_eps, cfg.norm_kind);
                    let mut k_pe = kv_a[r_kv..r_kv + d_rope].to_vec();
                    apply_rope_vec(&mut k_pe, pos);
                    let mut lat_entry = Vec::with_capacity(r_kv + d_rope);
                    lat_entry.extend_from_slice(&c_kv);
                    lat_entry.extend_from_slice(&k_pe);

                    let dsa_k_entry = if let Some(ref dsa) = mw.dsa {
                        let k_raw = matvec_f64(&xn, &dsa.wk, cfg.index_head_dim, h);
                        let mut k_normed = layernorm_f64(&k_raw, &dsa.k_norm_w, &dsa.k_norm_b, cfg.rms_norm_eps);
                        apply_rope_vec(&mut k_normed[..d_rope], pos);
                        k_normed
                    } else {
                        Vec::new()
                    };
                    self.kv_pool.write_kv(attn_idx, sid, pos, &lat_entry, &dsa_k_entry);

                    // Determine attended positions: dense causal or Decoupled DSA Top-K
                    let attended_positions: Vec<usize> = if let Some(ref dsa) = mw.dsa {
                        if pos + 1 <= cfg.index_topk {
                            (0..=pos).collect()
                        } else {
                            let h_idx = cfg.index_n_heads;
                            let d_idx = cfg.index_head_dim;
                            let wq_in = if cfg.q_lora_rank > 0 { cfg.q_lora_rank } else { h };
                            let wq_src = if cfg.q_lora_rank > 0 { &qa_normed } else { &xn };
                            let mut q_idx = matvec_f64(wq_src, &dsa.wq_b, h_idx * d_idx, wq_in);
                            for hi in 0..h_idx {
                                apply_rope_vec(&mut q_idx[hi * d_idx..hi * d_idx + d_rope], pos);
                            }
                            let w_idx = matvec_f64(&xn, &dsa.weights_proj, h_idx, h);
                            let mut sc_list: Vec<(usize, f64)> = Vec::with_capacity(pos + 1);
                            for t in 0..=pos {
                                let (_, kt) = self.kv_pool.read_kv(attn_idx, sid, t);
                                let mut s = 0.0f64;
                                for hi in 0..h_idx {
                                    let qh = &q_idx[hi * d_idx..(hi + 1) * d_idx];
                                    let mut dot = 0.0f64;
                                    for d in 0..d_idx {
                                        dot += (qh[d] as f64) * (kt[d] as f64);
                                    }
                                    s += (w_idx[hi] as f64) * dot.max(0.0);
                                }
                                sc_list.push((t, s));
                            }
                            sc_list.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
                            sc_list.truncate(cfg.index_topk);
                            let mut idxs: Vec<usize> = sc_list.into_iter().map(|(t, _)| t).collect();
                            idxs.sort_unstable();
                            idxs
                        }
                    } else {
                        (0..=pos).collect()
                    };

                    let (_, _, sm_scale_f32) = cfg.compute_mla_rope_cos_sin_and_scale(pos + 1).unwrap();
                    let sm_scale = sm_scale_f32 as f64;
                    let mut ctx = vec![0.0f32; nq * d_v];
                    for qh in 0..nq {
                        let q_base = qh * (d_nope + d_rope);
                        let q_nope = &q_full[q_base..q_base + d_nope];
                        let mut q_pe = q_full[q_base + d_nope..q_base + d_nope + d_rope].to_vec();
                        apply_rope_vec(&mut q_pe, pos);

                        let head_row0 = qh * (d_nope + d_v);
                        let mut scores = Vec::with_capacity(attended_positions.len());
                        let mut max_s = f64::NEG_INFINITY;
                        for &t in &attended_positions {
                            let (lat_t, _) = self.kv_pool.read_kv(attn_idx, sid, t);
                            let c_kv_t = &lat_t[..r_kv];
                            let k_pe_t = &lat_t[r_kv..r_kv + d_rope];
                            // Uncompressed K_nope[d] = sum_r W_UK[h, d, r] * c_kv_t[r]
                            let mut dot = 0.0f64;
                            for d in 0..d_nope {
                                let row = &mw.kv_b_proj[(head_row0 + d) * r_kv..(head_row0 + d + 1) * r_kv];
                                let mut kd = 0.0f64;
                                for r in 0..r_kv {
                                    kd += (row[r] as f64) * (c_kv_t[r] as f64);
                                }
                                dot += (q_nope[d] as f64) * kd;
                            }
                            for d in 0..d_rope {
                                dot += (q_pe[d] as f64) * (k_pe_t[d] as f64);
                            }
                            let s = dot * sm_scale;
                            if s > max_s {
                                max_s = s;
                            }
                            scores.push(s);
                        }
                        let mut sum_e = 0.0f64;
                        for s in &mut scores {
                            *s = (*s - max_s).exp();
                            sum_e += *s;
                        }
                        let inv_e = 1.0 / sum_e;
                        let mut acc = vec![0.0f64; d_v];
                        for (idx, &t) in attended_positions.iter().enumerate() {
                            let w = scores[idx] * inv_e;
                            let (lat_t, _) = self.kv_pool.read_kv(attn_idx, sid, t);
                            let c_kv_t = &lat_t[..r_kv];
                            for v in 0..d_v {
                                let row = &mw.kv_b_proj[(head_row0 + d_nope + v) * r_kv..(head_row0 + d_nope + v + 1) * r_kv];
                                let mut vv = 0.0f64;
                                for r in 0..r_kv {
                                    vv += (row[r] as f64) * (c_kv_t[r] as f64);
                                }
                                acc[v] += w * vv;
                            }
                        }
                        for v in 0..d_v {
                            ctx[qh * d_v + v] = acc[v] as f32;
                        }
                    }
                    matvec_f64(&ctx, &mw.wo, h, nq * d_v)
                }
                (CpuMixerWeights::Gdn(gw), BlockLayerRoute::Linear { linear_idx }) => {
                    let qkv_raw = matvec_f64(&xn, &gw.w_qkv, cfg.gdn_qkv_dim(), h);
                    let z = matvec_f64(&xn, &gw.w_z, cfg.gdn_v_dim(), h);
                    let a_raw = matvec_f64(&xn, &gw.w_a, cfg.linear_num_value_heads, h);
                    let b_raw = matvec_f64(&xn, &gw.w_b, cfg.linear_num_value_heads, h);
                    // Short depthwise Conv1D + SiLU updating per-slot conv_states[sid][linear_idx]
                    let c = cfg.gdn_qkv_dim();
                    let k_conv = cfg.linear_conv_kernel_dim;
                    let hist_len = k_conv.saturating_sub(1).max(1);
                    let conv_st = &mut self.conv_states[sid][linear_idx];
                    let mut qkv = vec![0.0f32; c];
                    for ch in 0..c {
                        let mut acc = 0.0f64;
                        for tap in 0..hist_len {
                            acc += (conv_st[tap * c + ch] as f64) * (gw.conv_w[ch * k_conv + tap] as f64);
                        }
                        if k_conv > 1 {
                            acc += (qkv_raw[ch] as f64) * (gw.conv_w[ch * k_conv + (k_conv - 1)] as f64);
                        }
                        for tap in 0..hist_len.saturating_sub(1) {
                            conv_st[tap * c + ch] = conv_st[(tap + 1) * c + ch];
                        }
                        conv_st[(hist_len - 1) * c + ch] = qkv_raw[ch];
                        qkv[ch] = silu_f64(acc) as f32;
                    }
                    // GDN recurrent delta rule step updating gdn_states[sid][linear_idx]
                    let nk = cfg.linear_num_key_heads;
                    let nv = cfg.linear_num_value_heads;
                    let dk = cfg.linear_key_head_dim;
                    let dv = cfg.linear_value_head_dim;
                    let q_off = 0usize;
                    let k_off = nk * dk;
                    let v_off = 2 * nk * dk;
                    let gdn_st = &mut self.gdn_states[sid][linear_idx];
                    let mut out_v = vec![0.0f32; nv * dv];
                    for vh in 0..nv {
                        let kh = (vh * nk) / nv;
                        let q_sl = l2_norm_f64(&qkv[q_off + kh * dk..q_off + (kh + 1) * dk]);
                        let k_sl = l2_norm_f64(&qkv[k_off + kh * dk..k_off + (kh + 1) * dk]);
                        let v_sl = &qkv[v_off + vh * dv..v_off + (vh + 1) * dv];
                        let sp = ((a_raw[vh] as f64) + (gw.dt_bias[vh] as f64)).exp().ln_1p();
                        let decay = (-((gw.a_log[vh] as f64).exp()) * sp).exp();
                        let beta = 1.0 / (1.0 + (-(b_raw[vh] as f64)).exp());
                        let st_base = vh * dk * dv;
                        let mut pred = vec![0.0f64; dv];
                        for ki in 0..dk {
                            for vi in 0..dv {
                                let s = (gdn_st[st_base + ki * dv + vi] as f64) * decay;
                                gdn_st[st_base + ki * dv + vi] = s as f32;
                                pred[vi] += s * k_sl[ki];
                            }
                        }
                        let mut y = vec![0.0f64; dv];
                        for ki in 0..dk {
                            for vi in 0..dv {
                                let delta = beta * ((v_sl[vi] as f64) - pred[vi]);
                                let s_new = (gdn_st[st_base + ki * dv + vi] as f64) + k_sl[ki] * delta;
                                gdn_st[st_base + ki * dv + vi] = s_new as f32;
                                y[vi] += s_new * q_sl[ki];
                            }
                        }
                        // RMSNorm + SiLU gate z
                        let mut ss = 0.0f64;
                        for &yv in &y {
                            ss += yv * yv;
                        }
                        let inv = 1.0 / (ss / (dv as f64) + cfg.rms_norm_eps as f64).sqrt();
                        for vi in 0..dv {
                            let zv = z[vh * dv + vi] as f64;
                            out_v[vh * dv + vi] = (y[vi] * inv * (gw.norm_w[vi] as f64) * silu_f64(zv)) as f32;
                        }
                    }
                    matvec_f64(&out_v, &gw.wo, h, nv * dv)
                }
                (CpuMixerWeights::Gdp(gw), BlockLayerRoute::GatedDeltaProduct { linear_idx, num_householder }) => {
                    let c = cfg.gdp_qkv_dim();
                    let v_d = cfg.gdn_v_dim();
                    let nv = cfg.linear_num_value_heads;
                    let dk = cfg.linear_key_head_dim;
                    let dv = cfg.linear_value_head_dim;
                    let qkv_raw = matvec_f64(&xn, &gw.w_qkv, c, h);
                    let z = matvec_f64(&xn, &gw.w_z, v_d, h);
                    let a_raw = matvec_f64(&xn, &gw.w_a, nv, h);
                    let b_raw = matvec_f64(&xn, &gw.w_b, nv * num_householder, h);
                    let k_conv = cfg.linear_conv_kernel_dim;
                    let hist_len = k_conv.saturating_sub(1).max(1);
                    let conv_st = &mut self.conv_states[sid][linear_idx];
                    let mut qkv = vec![0.0f32; c];
                    for ch in 0..c {
                        let mut acc = 0.0f64;
                        for tap in 0..hist_len {
                            acc += (conv_st[tap * c + ch] as f64) * (gw.conv_w[ch * k_conv + tap] as f64);
                        }
                        if k_conv > 1 {
                            acc += (qkv_raw[ch] as f64) * (gw.conv_w[ch * k_conv + (k_conv - 1)] as f64);
                        }
                        for tap in 0..hist_len.saturating_sub(1) {
                            conv_st[tap * c + ch] = conv_st[(tap + 1) * c + ch];
                        }
                        conv_st[(hist_len - 1) * c + ch] = qkv_raw[ch];
                        qkv[ch] = silu_f64(acc) as f32;
                    }
                    let q_stride = nv * dk;
                    let v_base = q_stride + num_householder * q_stride;
                    let q_scale = 1.0 / (dk as f64).sqrt();
                    let gdn_st = &mut self.gdn_states[sid][linear_idx];
                    let mut out_v = vec![0.0f32; nv * dv];
                    let is_split = cfg.megatron_naming;
                    let mamba2_norm = cfg.gdp_mamba2_norm || cfg.megatron_naming;
                    for vh in 0..nv {
                        let x_sp = (a_raw[vh] as f64) + (gw.dt_bias[vh] as f64);
                        let sp = if x_sp > 20.0 { x_sp } else { x_sp.exp().ln_1p() };
                        let mut log_decay = -((gw.a_log[vh] as f64).exp()) * sp;
                        if log_decay < cfg.gdp_decay_lower_bound as f64 {
                            log_decay = cfg.gdp_decay_lower_bound as f64;
                        }
                        let decay = log_decay.exp();
                        let st_base = vh * dv * dk;
                        for j in 0..dv {
                            for i in 0..dk {
                                gdn_st[st_base + j * dk + i] = ((gdn_st[st_base + j * dk + i] as f64) * decay) as f32;
                            }
                        }
                        for hs in 0..num_householder {
                            let (k_off, v_off, b_val) = if is_split {
                                (
                                    q_stride + (vh * num_householder + hs) * dk,
                                    v_base + (vh * num_householder + hs) * dv,
                                    b_raw[vh * num_householder + hs] as f64,
                                )
                            } else {
                                (
                                    q_stride + hs * q_stride + vh * dk,
                                    v_base + hs * nv * dv + vh * dv,
                                    b_raw[hs * nv + vh] as f64,
                                )
                            };
                            let k_sl = l2_norm_f64(&qkv[k_off..k_off + dk]);
                            let mut beta = 1.0 / (1.0 + (-b_val).exp());
                            if cfg.gdp_allow_neg_eigval {
                                beta *= 2.0;
                            }
                            for j in 0..dv {
                                let mut old_v = 0.0f64;
                                for i in 0..dk {
                                    old_v += (gdn_st[st_base + j * dk + i] as f64) * k_sl[i];
                                }
                                let delta = beta * ((qkv[v_off + j] as f64) - old_v);
                                for i in 0..dk {
                                    gdn_st[st_base + j * dk + i] =
                                        ((gdn_st[st_base + j * dk + i] as f64) + k_sl[i] * delta) as f32;
                                }
                            }
                        }
                        let q_sl = l2_norm_f64(&qkv[vh * dk..(vh + 1) * dk]);
                        let mut y = vec![0.0f64; dv];
                        for j in 0..dv {
                            let mut dot = 0.0f64;
                            for i in 0..dk {
                                dot += (gdn_st[st_base + j * dk + i] as f64) * q_sl[i];
                            }
                            y[j] = dot * q_scale;
                        }
                        if mamba2_norm {
                            // Mamba2 RMSNormGated(norm_before_gate=False, activation=silu) with per-head o_norm [nv*dv]
                            let mut yg = vec![0.0f64; dv];
                            let mut ss = 0.0f64;
                            for j in 0..dv {
                                let v = y[j] * silu_f64(z[vh * dv + j] as f64);
                                yg[j] = v;
                                ss += v * v;
                            }
                            let inv = 1.0 / (ss / (dv as f64) + cfg.rms_norm_eps as f64).sqrt();
                            for j in 0..dv {
                                let nw = if gw.norm_w.len() == nv * dv { gw.norm_w[vh * dv + j] } else { gw.norm_w[j] };
                                out_v[vh * dv + j] = (yg[j] * inv * (nw as f64)) as f32;
                            }
                        } else {
                            let mut ss = 0.0f64;
                            for &yv in &y {
                                ss += yv * yv;
                            }
                            let inv = 1.0 / (ss / (dv as f64) + cfg.rms_norm_eps as f64).sqrt();
                            for j in 0..dv {
                                let zv = z[vh * dv + j] as f64;
                                let gate = if cfg.gdp_use_sigmoid_gate {
                                    1.0 / (1.0 + (-zv).exp())
                                } else {
                                    silu_f64(zv)
                                };
                                out_v[vh * dv + j] = (y[j] * inv * (gw.norm_w[j] as f64) * gate) as f32;
                            }
                        }
                    }
                    matvec_f64(&out_v, &gw.wo, h, nv * dv)
                }
                (CpuMixerWeights::Kda(kw), BlockLayerRoute::KimiDeltaAttention { linear_idx }) => {
                    let nv = cfg.linear_num_value_heads;
                    let dk = cfg.linear_key_head_dim;
                    let dv = cfg.linear_value_head_dim;
                    let q_d = nv * dk;
                    let v_d = nv * dv;
                    let q_raw = matvec_f64(&xn, &kw.wq, q_d, h);
                    let k_raw = matvec_f64(&xn, &kw.wk, q_d, h);
                    let v_raw = matvec_f64(&xn, &kw.wv, v_d, h);
                    let kc = cfg.linear_conv_kernel_dim;
                    let hist = kc.saturating_sub(1).max(1);
                    let conv_st = &mut self.conv_states[sid][linear_idx];
                    let step_conv = |raw: &[f32], cw: &[f32], st_slice: &mut [f32]| -> Vec<f32> {
                        let c = raw.len();
                        let mut out = vec![0.0f32; c];
                        for ch in 0..c {
                            let mut acc = 0.0f64;
                            for tap in 0..hist {
                                acc += (st_slice[tap * c + ch] as f64) * (cw[ch * kc + tap] as f64);
                            }
                            if kc > 1 {
                                acc += (raw[ch] as f64) * (cw[ch * kc + (kc - 1)] as f64);
                            }
                            for tap in 0..hist.saturating_sub(1) {
                                st_slice[tap * c + ch] = st_slice[(tap + 1) * c + ch];
                            }
                            st_slice[(hist - 1) * c + ch] = raw[ch];
                            out[ch] = silu_f64(acc) as f32;
                        }
                        out
                    };
                    let off_k = hist * q_d;
                    let off_v = hist * (2 * q_d);
                    let q_c = step_conv(&q_raw, &kw.q_conv_w, &mut conv_st[..off_k]);
                    let k_c = step_conv(&k_raw, &kw.k_conv_w, &mut conv_st[off_k..off_v]);
                    let v_c = step_conv(&v_raw, &kw.v_conv_w, &mut conv_st[off_v..off_v + hist * v_d]);

                    let fa = matvec_f64(&xn, &kw.f_a_proj, dk, h);
                    let g_raw = matvec_f64(&fa, &kw.f_b_proj, q_d, dk);
                    let b_raw = matvec_f64(&xn, &kw.b_proj, nv, h);
                    let ga = matvec_f64(&xn, &kw.g_a_proj, dv, h);
                    let z = matvec_f64(&ga, &kw.g_b_proj, v_d, dv);

                    let q_scale = 1.0 / (dk as f64).sqrt();
                    let gdn_st = &mut self.gdn_states[sid][linear_idx];
                    let mut out_v = vec![0.0f32; v_d];
                    for hh in 0..nv {
                        let mut q_sl = l2_norm_f64(&q_c[hh * dk..(hh + 1) * dk]);
                        for qv in &mut q_sl {
                            *qv *= q_scale;
                        }
                        let k_sl = l2_norm_f64(&k_c[hh * dk..(hh + 1) * dk]);
                        let v_sl = &v_c[hh * dv..(hh + 1) * dv];
                        let a_exp = (kw.a_log[hh] as f64).exp();
                        let beta = 1.0 / (1.0 + (-(b_raw[hh] as f64)).exp());
                        let mut dec = vec![0.0f64; dk];
                        for ki in 0..dk {
                            let x_g = (g_raw[hh * dk + ki] as f64) + (kw.dt_bias[hh * dk + ki] as f64);
                            let g_log = if cfg.kda_gate_lower_bound < 0.0 {
                                let sig = 1.0 / (1.0 + (-(a_exp * x_g)).exp());
                                (cfg.kda_gate_lower_bound as f64) * sig
                            } else {
                                let sp = if x_g > 20.0 { x_g } else { x_g.exp().ln_1p() };
                                -a_exp * sp
                            };
                            dec[ki] = g_log.exp();
                        }
                        let st_base = hh * dk * dv;
                        let mut y = vec![0.0f64; dv];
                        for vi in 0..dv {
                            let mut pred = 0.0f64;
                            for ki in 0..dk {
                                let s = (gdn_st[st_base + ki * dv + vi] as f64) * dec[ki];
                                gdn_st[st_base + ki * dv + vi] = s as f32;
                                pred += s * k_sl[ki];
                            }
                            let delta = beta * ((v_sl[vi] as f64) - pred);
                            let mut o_val = 0.0f64;
                            for ki in 0..dk {
                                let s_new = (gdn_st[st_base + ki * dv + vi] as f64) + k_sl[ki] * delta;
                                gdn_st[st_base + ki * dv + vi] = s_new as f32;
                                o_val += q_sl[ki] * s_new;
                            }
                            y[vi] = o_val;
                        }
                        let mut ss = 0.0f64;
                        for &yv in &y {
                            ss += yv * yv;
                        }
                        let inv = 1.0 / (ss / (dv as f64) + cfg.rms_norm_eps as f64).sqrt();
                        for vi in 0..dv {
                            let zv = z[hh * dv + vi] as f64;
                            let sig = 1.0 / (1.0 + (-zv).exp());
                            out_v[hh * dv + vi] = (y[vi] * inv * (kw.o_norm[vi] as f64) * sig) as f32;
                        }
                    }
                    matvec_f64(&out_v, &kw.wo, h, v_d)
                }
                (CpuMixerWeights::Lightning(lw_l), BlockLayerRoute::LightningAttention { linear_idx }) => {
                    let nv = cfg.linear_num_value_heads;
                    let d = cfg.linear_value_head_dim;
                    let v_d = nv * d;
                    let qkv_raw = matvec_f64(&xn, &lw_l.w_qkv, 3 * v_d, h);
                    let qkv: Vec<f64> = qkv_raw.iter().map(|&v| silu_f64(v as f64)).collect();
                    let ratios = cfg.minimax_alibi_ratios(l);
                    let gdn_st = &mut self.gdn_states[sid][linear_idx];
                    let mut o_flat = vec![0.0f32; v_d];
                    for hh in 0..nv {
                        let ratio = ratios[hh] as f64;
                        let q_off = (hh * 3) * d;
                        let k_off = (hh * 3 + 1) * d;
                        let v_off = (hh * 3 + 2) * d;
                        let st_base = hh * d * d;
                        for vi in 0..d {
                            let vv = qkv[v_off + vi];
                            let mut o_val = 0.0f64;
                            for ki in 0..d {
                                let s = (gdn_st[st_base + ki * d + vi] as f64) * ratio + qkv[k_off + ki] * vv;
                                gdn_st[st_base + ki * d + vi] = s as f32;
                                o_val += qkv[q_off + ki] * s;
                            }
                            o_flat[hh * d + vi] = o_val as f32;
                        }
                    }
                    let o_normed = rmsnorm_f64(&o_flat, &lw_l.norm_w, 1e-6, RmsNormKind::Standard);
                    let gate = matvec_f64(&xn, &lw_l.w_output_gate, v_d, h);
                    let o_gated: Vec<f32> = (0..v_d)
                        .map(|i| {
                            let sig = 1.0 / (1.0 + (-(gate[i] as f64)).exp());
                            ((o_normed[i] as f64) * sig) as f32
                        })
                        .collect();
                    matvec_f64(&o_gated, &lw_l.wo, h, v_d)
                }
                (CpuMixerWeights::Mamba2(mw), BlockLayerRoute::Mamba2 { linear_idx }) => {
                    super::b6_mamba2::cpu_mamba2_step(
                        mw,
                        &xn,
                        &mut self.conv_states[sid][linear_idx],
                        &mut self.gdn_states[sid][linear_idx],
                        h,
                        cfg.mamba_num_heads,
                        cfg.mamba_head_dim,
                        cfg.ssm_state_size,
                        cfg.mamba_n_groups,
                        cfg.mamba_dt_min,
                        cfg.mamba_dt_max,
                        cfg.rms_norm_eps,
                    )
                }
                _ => unreachable!("mixer/route mismatch"),
            };

            let attn_res = if let Some(ref pan) = layer.post_attn_norm {
                rmsnorm_f64(&attn_out, pan, cfg.post_norm_eps, cfg.norm_kind)
            } else {
                attn_out
            };
            if let Some(ref wr) = layer.wide_res {
                wide_write(&mut x_wide, &attn_res, &wr.mixer_retain, &wr.mixer_write);
            } else {
                let (alpha_a, beta_a) = match self.model.plan.routes[l] {
                    BlockLayerRoute::LightningAttention { .. } => (
                        cfg.layernorm_linear_attention_alpha,
                        cfg.layernorm_linear_attention_beta,
                    ),
                    _ => (
                        cfg.layernorm_full_attention_alpha,
                        cfg.layernorm_full_attention_beta,
                    ),
                };
                for i in 0..h {
                    x[i] = ((x[i] as f64) * (alpha_a as f64) + (attn_res[i] as f64) * (beta_a as f64)) as f32;
                }
            }
            }
            if has_ffn {
            let has_separate_shortcut = matches!(&layer.ffn, CpuFfnWeights::Moe(m) if m.shortcut_norm.is_some());
            let x_ffn_in = if !has_separate_shortcut {
                if let Some(pre_sc) = x_pre_shortcut.as_ref() {
                    pre_sc.clone()
                } else if let Some(ref wr) = layer.wide_res {
                    wide_read(&x_wide, &wr.ffn_read)
                } else {
                    x.clone()
                }
            } else if let Some(ref wr) = layer.wide_res {
                wide_read(&x_wide, &wr.ffn_read)
            } else {
                x.clone()
            };
            let mn = rmsnorm_f64(&x_ffn_in, &layer.mlp_norm, cfg.rms_norm_eps, cfg.norm_kind);
            if cfg.postnorm && layer.wide_res.is_none() {
                x = mn.clone();
            }
            let is_geglu = matches!(cfg.ffn_activation, super::config::BlockFfnActivation::GeGlu);
            let is_clamped_relu2 = matches!(cfg.ffn_activation, super::config::BlockFfnActivation::ClampedRelu2);
            let is_plain_relu2 = matches!(cfg.ffn_activation, super::config::BlockFfnActivation::Relu2);
            let ffn_out = match (&layer.ffn, self.model.spec.layers[l].ffn) {
                (CpuFfnWeights::None, _) => unreachable!(),
                (CpuFfnWeights::Dense(mlp), LayerFfnKind::DenseSwiGlu { intermediate_size }) => {
                    eval_dense_mlp(&mn, mlp, intermediate_size as usize, h, false)
                }
                (CpuFfnWeights::Dense(mlp), LayerFfnKind::DenseGeGlu { intermediate_size }) => {
                    eval_dense_mlp(&mn, mlp, intermediate_size as usize, h, true)
                }
                (CpuFfnWeights::Dense(mlp), LayerFfnKind::DenseSiTuGlu { intermediate_size }) => {
                    let inter = intermediate_size as usize;
                    let g = matvec_f64(&mlp.w_gate, &mn, inter, h);
                    let u = matvec_f64(&mlp.w_up, &mn, inter, h);
                    let b = cfg.situ_beta as f64;
                    let lb = cfg.situ_linear_beta as f64;
                    let mid: Vec<f32> = (0..inter)
                        .map(|i| {
                            let gv = g[i] as f64;
                            let uv = u[i] as f64;
                            let ga = b * (gv / b).tanh() * (1.0 / (1.0 + (-gv).exp()));
                            let ua = if lb > 0.0 { lb * (uv / lb).tanh() } else { uv };
                            (ga * ua) as f32
                        })
                        .collect();
                    matvec_f64(&mlp.w_down, &mid, h, inter)
                }
                (CpuFfnWeights::Dense(mlp), LayerFfnKind::DenseClampedRelu2 { intermediate_size }) => {
                    eval_clamped_relu2_mlp(&mn, mlp, intermediate_size as usize, h, h, cfg.ffn_clamp_scale as f64)
                }
                (CpuFfnWeights::Dense(mlp), LayerFfnKind::DenseRelu2 { intermediate_size }) => {
                    eval_relu2_mlp(&mn, mlp, intermediate_size as usize, h, h)
                }
                (
                    CpuFfnWeights::Moe(moe),
                    LayerFfnKind::RoutedMoe {
                        num_experts,
                        top_k,
                        intermediate_size,
                        ..
                    },
                ) => {
                    let ne = num_experts as usize;
                    let tk = top_k as usize;
                    let inter = intermediate_size as usize;
                    let (r_in, exp_in_full) = if let Some(ref pd) = moe.parallel_dense {
                        let ones = vec![1.0f32; h];
                        let rn = rmsnorm_f64(&x, &ones, cfg.rms_norm_eps, RmsNormKind::Standard);
                        let root_size = 1.0 / (h as f64).sqrt();
                        let r_scaled: Vec<f32> = (0..h)
                            .map(|j| {
                                let sc = moe.router_scale.as_ref().map(|v| v[j] as f64).unwrap_or(1.0);
                                ((rn[j] as f64) * root_size * sc) as f32
                            })
                            .collect();
                        let ei = rmsnorm_f64(&x, &pd.pre_ffn_norm_2, cfg.rms_norm_eps, cfg.norm_kind);
                        (r_scaled, ei)
                    } else if let (Some(ref sn), Some(ref pre_sc)) = (&moe.shortcut_norm, &x_pre_shortcut) {
                        let sc_n = rmsnorm_f64(pre_sc, sn, cfg.rms_norm_eps, cfg.norm_kind);
                        (sc_n.clone(), sc_n)
                    } else {
                        (mn.clone(), mn.clone())
                    };
                    let r_logits = matvec_f64(&r_in, &moe.w_router, ne, h);
                    let probs: Vec<(usize, f64)> = match cfg.moe_scoring {
                        BlockMoeScoring::Softmax => {
                            let max_r = r_logits.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
                            let mut p: Vec<(usize, f64)> = r_logits
                                .iter()
                                .enumerate()
                                .map(|(e, &v)| (e, ((v as f64) - max_r).exp()))
                                .collect();
                            let sum_p: f64 = p.iter().map(|x| x.1).sum();
                            for x in &mut p {
                                x.1 /= sum_p;
                            }
                            p.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
                            p.truncate(tk);
                            if cfg.norm_topk_prob {
                                let s: f64 = p.iter().map(|x| x.1).sum();
                                if s > 0.0 {
                                    for x in &mut p {
                                        x.1 /= s;
                                    }
                                }
                            }
                            if let Some(ref pes) = moe.per_expert_scale {
                                for x in &mut p {
                                    x.1 *= pes[x.0] as f64;
                                }
                            }
                            p
                        }
                        BlockMoeScoring::Sigmoid => {
                            let sig: Vec<f64> = r_logits
                                .iter()
                                .map(|&v| 1.0 / (1.0 + (-(v as f64)).exp()))
                                .collect();
                            let mut choice: Vec<f64> = if cfg.moe_router_bias_on_logits {
                                r_logits.iter().map(|&v| v as f64).collect()
                            } else {
                                sig.clone()
                            };
                            if let Some(ref bias) = moe.router_bias {
                                for e in 0..ne {
                                    choice[e] += bias[e] as f64;
                                }
                            }
                            let ng = cfg.moe_n_group.max(1);
                            let tkg = cfg.moe_topk_group.min(ng).max(1);
                            let mut allowed = vec![true; ne];
                            if ng > 1 && tkg < ng {
                                let epg = ne / ng;
                                let mut gscores: Vec<(usize, f64)> = (0..ng)
                                    .map(|g| {
                                        let mut vals: Vec<f64> = (0..epg).map(|i| choice[g * epg + i]).collect();
                                        vals.sort_by(|a, b| b.total_cmp(a));
                                        let gs = if epg >= 2 { vals[0] + vals[1] } else { vals[0] };
                                        (g, gs)
                                    })
                                    .collect();
                                gscores.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
                                allowed.fill(false);
                                for &(g, _) in gscores.iter().take(tkg) {
                                    for i in 0..epg {
                                        allowed[g * epg + i] = true;
                                    }
                                }
                            }
                            let mut cand: Vec<(usize, f64)> = (0..ne)
                                .filter(|&e| allowed[e])
                                .map(|e| (e, choice[e]))
                                .collect();
                            cand.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
                            cand.truncate(tk);
                            let mut p: Vec<(usize, f64)> = cand.into_iter().map(|(e, _)| (e, sig[e])).collect();
                            let denom = if cfg.norm_topk_prob {
                                p.iter().map(|x| x.1).sum::<f64>() + 1e-20
                            } else {
                                1.0
                            };
                            let rs = cfg.moe_routed_scaling_factor as f64;
                            for x in &mut p {
                                x.1 = (x.1 / denom) * rs;
                            }
                            p
                        }
                    };
                    let mut acc = if let (Some(ref ld), Some(ref lu)) = (&moe.latent_down, &moe.latent_up) {
                        let l_dim = cfg.moe_latent_size;
                        let lat_in = matvec_f64(&exp_in_full, ld, l_dim, h);
                        let mut lat_acc = vec![0.0f64; l_dim];
                        for (eid, wt) in probs {
                            let eo = if is_plain_relu2 {
                                eval_relu2_mlp(&lat_in, &moe.experts[eid], inter, l_dim, l_dim)
                            } else {
                                eval_clamped_relu2_mlp(
                                    &lat_in,
                                    &moe.experts[eid],
                                    inter,
                                    l_dim,
                                    l_dim,
                                    cfg.ffn_clamp_scale as f64,
                                )
                            };
                            for i in 0..l_dim {
                                lat_acc[i] += wt * (eo[i] as f64);
                            }
                        }
                        let lat_out_f32: Vec<f32> = lat_acc.into_iter().map(|v| v as f32).collect();
                        let lat_normed = if let Some(ref ln) = moe.latent_norm {
                            rmsnorm_f64(&lat_out_f32, ln, cfg.rms_norm_eps, cfg.norm_kind)
                        } else {
                            lat_out_f32
                        };
                        let up_out = matvec_f64(&lat_normed, lu, h, l_dim);
                        up_out.into_iter().map(|v| v as f64).collect::<Vec<f64>>()
                    } else {
                        let mut acc = vec![0.0f64; h];
                        for (eid, wt) in probs {
                            let eo = if is_plain_relu2 {
                                eval_relu2_mlp(&exp_in_full, &moe.experts[eid], inter, h, h)
                            } else if is_clamped_relu2 {
                                eval_clamped_relu2_mlp(
                                    &exp_in_full,
                                    &moe.experts[eid],
                                    inter,
                                    h,
                                    h,
                                    cfg.ffn_clamp_scale as f64,
                                )
                            } else {
                                eval_dense_mlp(&exp_in_full, &moe.experts[eid], inter, h, is_geglu)
                            };
                            for i in 0..h {
                                acc[i] += wt * (eo[i] as f64);
                            }
                        }
                        acc
                    };
                    if let Some(ref pd) = moe.parallel_dense {
                        let d_inter = pd.dense.w_gate.len() / h;
                        let d_out = eval_dense_mlp(&mn, &pd.dense, d_inter, h, is_geglu);
                        let d1 = rmsnorm_f64(&d_out, &pd.post_ffn_norm_1, cfg.post_norm_eps, cfg.norm_kind);
                        let m_raw: Vec<f32> = acc.into_iter().map(|v| v as f32).collect();
                        let d2 = rmsnorm_f64(&m_raw, &pd.post_ffn_norm_2, cfg.post_norm_eps, cfg.norm_kind);
                        (0..h).map(|i| d1[i] + d2[i]).collect()
                    } else {
                        if let Some(ref sh) = moe.shared {
                            let sh_inter = sh.w_gate.len() / h;
                            let so = if is_plain_relu2 {
                                eval_relu2_mlp(&mn, sh, sh_inter, h, h)
                            } else if is_clamped_relu2 {
                                eval_clamped_relu2_mlp(&mn, sh, sh_inter, h, h, cfg.ffn_clamp_scale as f64)
                            } else {
                                eval_dense_mlp(&mn, sh, sh_inter, h, is_geglu)
                            };
                            for i in 0..h {
                                acc[i] += so[i] as f64;
                            }
                        }
                        acc.into_iter().map(|v| v as f32).collect()
                    }
                }
                _ => unreachable!("ffn/spec mismatch"),
            };
            let ffn_res = if let Some(ref pfn) = layer.post_ffn_norm {
                rmsnorm_f64(&ffn_out, pfn, cfg.post_norm_eps, cfg.norm_kind)
            } else {
                ffn_out
            };
            if let Some(ref wr) = layer.wide_res {
                wide_write(&mut x_wide, &ffn_res, &wr.ffn_retain, &wr.ffn_write);
            } else {
                for i in 0..h {
                    x[i] = ((x[i] as f64) * (cfg.layernorm_mlp_alpha as f64)
                        + (ffn_res[i] as f64) * (cfg.layernorm_mlp_beta as f64)) as f32;
                }
            }
            }
            if let (Some(ref ple), Some(ref all_ple)) = (&layer.ple, &ple_inputs) {
                let dp = cfg.hidden_size_per_layer_input;
                let g = matvec_f64(&x, &ple.input_gate, dp, h);
                let mid: Vec<f32> = (0..dp)
                    .map(|j| (gelu_tanh_f64(g[j] as f64) * (all_ple[l][j] as f64)) as f32)
                    .collect();
                let proj = matvec_f64(&mid, &ple.projection, h, dp);
                let pn = rmsnorm_f64(&proj, &ple.post_norm, cfg.post_norm_eps, cfg.norm_kind);
                for i in 0..h {
                    x[i] += pn[i];
                }
            }
            if layer.layer_scalar != 1.0 {
                for v in &mut x {
                    *v *= layer.layer_scalar;
                }
            }
        }

        if let Some(ref fwr) = self.model.final_wide_read {
            x = wide_read(&x_wide, fwr);
        }
        let fn_x = rmsnorm_f64(&x, &self.model.final_norm, cfg.rms_norm_eps, cfg.norm_kind);
        let mut logits = matvec_f64(&fn_x, &self.model.lm_head, cfg.vocab_size, h);
        if cfg.final_logit_softcap > 0.0 {
            let cap = cfg.final_logit_softcap as f64;
            for v in &mut logits {
                *v = (cap * ((*v as f64) / cap).tanh()) as f32;
            }
        }
        self.slot_pos[sid] = pos + 1;
        Ok(logits)
    }
}

fn silu_f64(x: f64) -> f64 {
    x / (1.0 + (-x).exp())
}

fn gelu_tanh_f64(x: f64) -> f64 {
    let c = (2.0f64 / std::f64::consts::PI).sqrt();
    0.5 * x * (1.0 + (c * (x + 0.044715 * x * x * x)).tanh())
}

fn rmsnorm_f64(x: &[f32], w: &[f32], eps: f32, kind: RmsNormKind) -> Vec<f32> {
    let h = x.len();
    let mut ss = 0.0f64;
    for &v in x {
        ss += (v as f64) * (v as f64);
    }
    let inv = 1.0 / (ss / (h as f64) + eps as f64).sqrt();
    (0..h)
        .map(|i| {
            let scale = match kind {
                RmsNormKind::Standard => w[i] as f64,
                RmsNormKind::UnitOffset => 1.0 + w[i] as f64,
            };
            ((x[i] as f64) * inv * scale) as f32
        })
        .collect()
}

fn layernorm_f64(x: &[f32], w: &[f32], b: &[f32], eps: f32) -> Vec<f32> {
    let n = x.len();
    let mean = x.iter().map(|&v| v as f64).sum::<f64>() / (n as f64);
    let var = x
        .iter()
        .map(|&v| {
            let d = (v as f64) - mean;
            d * d
        })
        .sum::<f64>()
        / (n as f64);
    let inv = 1.0 / (var + eps as f64).sqrt();
    (0..n)
        .map(|i| ((((x[i] as f64) - mean) * inv) * (w[i] as f64) + (b[i] as f64)) as f32)
        .collect()
}

fn matvec_f64(x: &[f32], w: &[f32], out_dim: usize, in_dim: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; out_dim];
    for r in 0..out_dim {
        let row = &w[r * in_dim..(r + 1) * in_dim];
        let mut acc = 0.0f64;
        for k in 0..in_dim {
            acc += (x[k] as f64) * (row[k] as f64);
        }
        out[r] = acc as f32;
    }
    out
}

fn eval_dense_mlp(x: &[f32], mlp: &CpuDenseMlp, inter: usize, h: usize, is_geglu: bool) -> Vec<f32> {
    let g = matvec_f64(x, &mlp.w_gate, inter, h);
    let u = matvec_f64(x, &mlp.w_up, inter, h);
    let mut mid = vec![0.0f32; inter];
    for i in 0..inter {
        let act = if is_geglu {
            gelu_tanh_f64(g[i] as f64)
        } else {
            silu_f64(g[i] as f64)
        };
        mid[i] = (act * (u[i] as f64)) as f32;
    }
    matvec_f64(&mid, &mlp.w_down, h, inter)
}

fn eval_clamped_relu2_mlp(
    x: &[f32],
    mlp: &CpuDenseMlp,
    inter: usize,
    out_dim: usize,
    in_dim: usize,
    clamp_scale: f64,
) -> Vec<f32> {
    let h1 = matvec_f64(x, &mlp.w_gate, inter, in_dim);
    let mut mid = vec![0.0f32; inter];
    for i in 0..inter {
        let v = h1[i] as f64;
        if v > 0.0 {
            let c = clamp_scale * (v / clamp_scale).tanh();
            mid[i] = (c * c) as f32;
        }
    }
    matvec_f64(&mid, &mlp.w_down, out_dim, inter)
}

fn eval_relu2_mlp(
    x: &[f32],
    mlp: &CpuDenseMlp,
    inter: usize,
    out_dim: usize,
    in_dim: usize,
) -> Vec<f32> {
    let h1 = matvec_f64(x, &mlp.w_gate, inter, in_dim);
    let mut mid = vec![0.0f32; inter];
    for i in 0..inter {
        let v = h1[i] as f64;
        if v > 0.0 {
            mid[i] = (v * v) as f32;
        }
    }
    matvec_f64(&mid, &mlp.w_down, out_dim, inter)
}

fn l2_norm_f64(x: &[f32]) -> Vec<f64> {
    let mut ss = 0.0f64;
    for &v in x {
        ss += (v as f64) * (v as f64);
    }
    let inv = 1.0 / (ss + 1e-6).sqrt();
    x.iter().map(|&v| (v as f64) * inv).collect()
}

fn apply_rope_layer_cfg(
    buf: &mut [f32],
    n_heads: usize,
    hd: usize,
    pos: usize,
    is_full: bool,
    cfg: &BlockModelConfig,
) {
    let (pf, theta, rtype) = if is_full && cfg.has_dual_rope() {
        (
            cfg.global_partial_rotary_factor,
            cfg.global_rope_theta,
            cfg.global_rope_type.as_str(),
        )
    } else {
        (cfg.partial_rotary_factor, cfg.rope_theta, cfg.rope_type.as_str())
    };
    let rot_d = ((((hd as f64) * pf) as usize) & !1).max(2).min(hd);
    let (inv_freq, scale) = cfg
        .compute_rope_inv_freq_for_dim_ex(rot_d, hd, theta, rtype)
        .unwrap_or_else(|_| {
            let half = rot_d / 2;
            let freqs = (0..half)
                .map(|i| 1.0 / theta.powf((2 * i) as f64 / (rot_d as f64)))
                .collect();
            (freqs, 1.0)
        });
    let pair_stride = if rtype.eq_ignore_ascii_case("proportional") {
        hd / 2
    } else {
        rot_d / 2
    };
    for h in 0..n_heads {
        let base = h * hd;
        for (i, &freq) in inv_freq.iter().enumerate() {
            let ang = (pos as f64) * freq;
            let (s_raw, c_raw) = ang.sin_cos();
            let c = c_raw * scale;
            let s = s_raw * scale;
            let x0 = buf[base + i] as f64;
            let x1 = buf[base + pair_stride + i] as f64;
            buf[base + i] = (x0 * c - x1 * s) as f32;
            buf[base + pair_stride + i] = (x0 * s + x1 * c) as f32;
        }
    }
}

const E2M1_TABLE: [f32; 8] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];

#[inline]
pub fn ue8m0_to_f32(e: u8) -> f32 {
    if e == 255 {
        0.0
    } else if e == 0 {
        f32::from_bits(0x0040_0000)
    } else {
        f32::from_bits((e as u32) << 23)
    }
}

#[inline]
fn f32_to_ue8m0(max_abs: f32, max_fmt: f32) -> u8 {
    if !max_abs.is_finite() || max_abs <= 0.0 {
        return 127;
    }
    let ratio = (max_abs / max_fmt).max(2.0f32.powi(-127));
    let exp = ratio.log2().ceil() as i32;
    (exp + 127).clamp(0, 254) as u8
}

/// Quantize row-major `[rows, cols]` (`cols % 32 == 0`) to OCP MXFP4 (packed E2M1 + UE8M0).
pub fn quantize_mxfp4_matrix(vals: &[f32], rows: usize, cols: usize) -> (Vec<u8>, Vec<u8>) {
    assert_eq!(cols % 32, 0);
    let mut packed = vec![0u8; rows * (cols / 2)];
    let mut scales = vec![0u8; rows * (cols / 32)];
    for r in 0..rows {
        for b in 0..(cols / 32) {
            let off = r * cols + b * 32;
            let mut max_a = 0.0f32;
            for i in 0..32 {
                max_a = max_a.max(vals[off + i].abs());
            }
            let e = f32_to_ue8m0(max_a, 6.0);
            scales[r * (cols / 32) + b] = e;
            let sc = ue8m0_to_f32(e);
            let inv = if sc > 0.0 { 1.0 / sc } else { 0.0 };
            for i in 0..32 {
                let v = vals[off + i] * inv;
                let sign = if v < 0.0 { 8u8 } else { 0u8 };
                let av = v.abs();
                let mut best_i = 0u8;
                let mut best_err = f32::INFINITY;
                for (ni, &cand) in E2M1_TABLE.iter().enumerate() {
                    let err = (av - cand).abs();
                    if err < best_err {
                        best_err = err;
                        best_i = ni as u8;
                    }
                }
                let nib = sign | best_i;
                let p_idx = r * (cols / 2) + (b * 16) + (i / 2);
                if i % 2 == 0 {
                    packed[p_idx] |= nib;
                } else {
                    packed[p_idx] |= nib << 4;
                }
            }
        }
    }
    (packed, scales)
}

/// Dequantize OCP MXFP4 (packed E2M1 + UE8M0) back to F32 `[rows, cols]`.
pub fn dequantize_mxfp4_matrix(packed: &[u8], scales: &[u8], rows: usize, cols: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; rows * cols];
    for r in 0..rows {
        for c in 0..cols {
            let b = packed[r * (cols / 2) + (c / 2)];
            let nib = if c % 2 == 0 { b & 0xF } else { b >> 4 };
            let mag = E2M1_TABLE[(nib & 7) as usize];
            let v = if (nib & 8) != 0 { -mag } else { mag };
            let sc = ue8m0_to_f32(scales[r * (cols / 32) + (c / 32)]);
            out[r * cols + c] = v * sc;
        }
    }
    out
}

#[inline]
fn e4m3_byte_to_f32(byte: u8) -> f32 {
    let s = if (byte & 0x80) != 0 { -1.0f32 } else { 1.0f32 };
    let e = ((byte >> 3) & 0xF) as i32;
    let m = (byte & 0x7) as f32;
    if e == 0 {
        s * m * 2.0f32.powi(-9)
    } else if e == 15 && (byte & 0x7) == 7 {
        0.0
    } else {
        s * (1.0 + m / 8.0) * 2.0f32.powi(e - 7)
    }
}

#[inline]
fn f32_to_e4m3_byte(v: f32) -> u8 {
    let sign = if v < 0.0 { 0x80u8 } else { 0u8 };
    let av = v.abs().min(448.0);
    let mut best_b = 0u8;
    let mut best_err = f32::INFINITY;
    for b in 0u8..127u8 {
        let cand = e4m3_byte_to_f32(b);
        let err = (av - cand).abs();
        if err < best_err {
            best_err = err;
            best_b = b;
        }
    }
    sign | best_b
}

/// Quantize row-major `[rows, cols]` (`cols % 32 == 0`) to OCP MXFP8 (E4M3FN + UE8M0).
pub fn quantize_mxfp8_matrix(vals: &[f32], rows: usize, cols: usize) -> (Vec<u8>, Vec<u8>) {
    assert_eq!(cols % 32, 0);
    let mut q = vec![0u8; rows * cols];
    let mut scales = vec![0u8; rows * (cols / 32)];
    for r in 0..rows {
        for b in 0..(cols / 32) {
            let off = r * cols + b * 32;
            let mut max_a = 0.0f32;
            for i in 0..32 {
                max_a = max_a.max(vals[off + i].abs());
            }
            let e = f32_to_ue8m0(max_a, 448.0);
            scales[r * (cols / 32) + b] = e;
            let sc = ue8m0_to_f32(e);
            let inv = if sc > 0.0 { 1.0 / sc } else { 0.0 };
            for i in 0..32 {
                q[off + i] = f32_to_e4m3_byte(vals[off + i] * inv);
            }
        }
    }
    (q, scales)
}

/// Dequantize OCP MXFP8 (E4M3FN + UE8M0) back to F32 `[rows, cols]`.
pub fn dequantize_mxfp8_matrix(q: &[u8], scales: &[u8], rows: usize, cols: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; rows * cols];
    for r in 0..rows {
        for c in 0..cols {
            let v = e4m3_byte_to_f32(q[r * cols + c]);
            let sc = ue8m0_to_f32(scales[r * (cols / 32) + (c / 32)]);
            out[r * cols + c] = v * sc;
        }
    }
    out
}

/// Quantize row-major `[rows, cols]` to DeepSeek/MiniMax FP8 E4M3FN block-128 (`weight_scale_inv`).
pub fn quantize_fp8_b128_matrix(vals: &[f32], rows: usize, cols: usize) -> (Vec<u8>, Vec<f32>) {
    let sr = rows.div_ceil(128);
    let sc = cols.div_ceil(128);
    let mut q = vec![0u8; rows * cols];
    let mut scales = vec![1.0f32; sr * sc];
    for br in 0..sr {
        for bc in 0..sc {
            let r0 = br * 128;
            let r1 = (r0 + 128).min(rows);
            let c0 = bc * 128;
            let c1 = (c0 + 128).min(cols);
            let mut max_a = 0.0f32;
            for r in r0..r1 {
                for c in c0..c1 {
                    max_a = max_a.max(vals[r * cols + c].abs());
                }
            }
            let s = if max_a > 0.0 { max_a / 448.0 } else { 1.0 };
            scales[br * sc + bc] = s;
            let inv = 1.0 / s;
            for r in r0..r1 {
                for c in c0..c1 {
                    q[r * cols + c] = f32_to_e4m3_byte(vals[r * cols + c] * inv);
                }
            }
        }
    }
    (q, scales)
}

/// Dequantize FP8 E4M3FN block-128 (`weight_scale_inv`) back to F32 `[rows, cols]`.
pub fn dequantize_fp8_b128_matrix(q: &[u8], scales: &[f32], rows: usize, cols: usize) -> Vec<f32> {
    let sc = cols.div_ceil(128);
    let mut out = vec![0.0f32; rows * cols];
    for r in 0..rows {
        let br = r / 128;
        for c in 0..cols {
            let s = scales[br * sc + (c / 128)];
            out[r * cols + c] = e4m3_byte_to_f32(q[r * cols + c]) * s;
        }
    }
    out
}

/// Quantize row-major `[rows, cols]` (`cols % 16 == 0`) to NVIDIA NVFP4 (packed E2M1 + FP8 E4M3 group-16 + F32 scale2).
pub fn quantize_nvfp4_matrix(vals: &[f32], rows: usize, cols: usize) -> (Vec<u8>, Vec<u8>, f32) {
    assert_eq!(cols % 16, 0);
    let max_all = vals.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
    let scale2 = if max_all > 0.0 { (max_all / (6.0 * 240.0)).max(1e-6) } else { 1.0 };
    let mut packed = vec![0u8; rows * (cols / 2)];
    let mut scales = vec![0u8; rows * (cols / 16)];
    for r in 0..rows {
        for g in 0..(cols / 16) {
            let off = r * cols + g * 16;
            let mut max_g = 0.0f32;
            for i in 0..16 {
                max_g = max_g.max(vals[off + i].abs());
            }
            let s_e4m3_target = if max_g > 0.0 { (max_g / (6.0 * scale2)).clamp(1.0 / 512.0, 448.0) } else { 1.0 / 512.0 };
            let sb = f32_to_e4m3_byte(s_e4m3_target) & 0x7F;
            scales[r * (cols / 16) + g] = sb;
            let eff = e4m3_byte_to_f32(sb) * scale2;
            let inv = if eff > 0.0 { 1.0 / eff } else { 0.0 };
            for i in 0..16 {
                let v = vals[off + i] * inv;
                let sign = if v < 0.0 { 8u8 } else { 0u8 };
                let av = v.abs();
                let mut best_i = 0u8;
                let mut best_err = f32::INFINITY;
                for (ni, &cand) in E2M1_TABLE.iter().enumerate() {
                    let err = (av - cand).abs();
                    if err < best_err {
                        best_err = err;
                        best_i = ni as u8;
                    }
                }
                let nib = sign | best_i;
                let p_idx = r * (cols / 2) + g * 8 + (i / 2);
                if i % 2 == 0 {
                    packed[p_idx] |= nib;
                } else {
                    packed[p_idx] |= nib << 4;
                }
            }
        }
    }
    (packed, scales, scale2)
}

/// Dequantize NVIDIA NVFP4 (group=16, FP8 E4M3 scale + F32 scale2) back to F32 `[rows, cols]`.
pub fn dequantize_nvfp4_matrix(packed: &[u8], scales: &[u8], scale2: f32, rows: usize, cols: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; rows * cols];
    for r in 0..rows {
        for c in 0..cols {
            let b = packed[r * (cols / 2) + (c / 2)];
            let nib = if c % 2 == 0 { b & 0xF } else { b >> 4 };
            let mag = E2M1_TABLE[(nib & 7) as usize];
            let v = if (nib & 8) != 0 { -mag } else { mag };
            let sc = e4m3_byte_to_f32(scales[r * (cols / 16) + (c / 16)]) * scale2;
            out[r * cols + c] = v * sc;
        }
    }
    out
}

/// Quantize row-major `[rows, cols]` to per-tensor FP8 E4M3FN (`weight_scale` scalar F32).
pub fn quantize_per_tensor_fp8_matrix(vals: &[f32], rows: usize, cols: usize) -> (Vec<u8>, f32) {
    let max_a = vals.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
    let s = if max_a > 0.0 { max_a / 448.0 } else { 1.0 };
    let inv = 1.0 / s;
    let mut q = vec![0u8; rows * cols];
    for (i, &v) in vals.iter().enumerate() {
        q[i] = f32_to_e4m3_byte(v * inv);
    }
    (q, s)
}

/// Dequantize per-tensor FP8 E4M3FN back to F32 `[rows, cols]`.
pub fn dequantize_per_tensor_fp8_matrix(q: &[u8], scale: f32, rows: usize, cols: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; rows * cols];
    for (i, &b) in q.iter().enumerate() {
        out[i] = e4m3_byte_to_f32(b) * scale;
    }
    out
}
