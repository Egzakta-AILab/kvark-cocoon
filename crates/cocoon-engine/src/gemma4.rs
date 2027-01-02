//! **Cocoon Google Gemma 4 Native Pure-Rust + PTX 8.0 Engine (`gemma4.rs`)**
//!
//! Direct zero-conversion HuggingFace SafeTensors inference engine for `google/gemma-4-31B-it`
//! (`Gemma4ForConditionalGeneration` / `gemma4_text`):
//! - 60 layers: 50 Sliding Window Attention (`W=1024`, `32Q/16KV`, `head_dim=256`, full RoPE `theta=10k`)
//!   + 10 Full Global Attention (every 6th layer, `32Q/4KV`, `head_dim=512`, `attention_k_eq_v=true`,
//!   proportional RoPE `partial=0.25`, `theta=1M`)
//! - Exact direct RMSNorm (`x * rsqrt(mean(x^2) + eps) * w`, NOT `1 + w`), parameter-free `v_norm`,
//!   attention `scaling = 1.0`, per-layer residual `layer_scalar`, GeGLU (`gelu_pytorch_tanh`),
//!   scaled tied `embed_tokens` (`sqrt(H)`), and `final_logit_softcapping = 30.0`
//! - Boot-time parallel BF16 -> FP8-b128 (`~31 GiB` VRAM) or NVFP4-g16 (`~17.5 GiB` VRAM) or native BF16
//! - V7 Chunked Tensor Core Prefill (`M=32..128`) + 100% CUDA-Graphed `M=1` & Continuous Batching `B=1..=8`
//!   with zero-atomic fixed-order reductions (`0.0%` Rashomon drift!)
//! - Full stochastic sampling (`temperature`, `top_p`, `top_k`, `seed`) & exact `T=1.0` full-vocab top-k `logprobs`

use crate::olmoe::{GenParams, GenStats};
use crate::qwen4::{
    quantize_bf16_to_fp8_b128, quantize_bf16_to_nvfp4_g16, BatchGenResult, DenseMode, DenseWeight,
    ShardRepo,
};
use crate::sampling::{GpuLogitsSampler, SampleSpec, SampledToken};
use cocoon_core::{BackendError, CocoonBackend};
use cocoon_format::json::parse_json;
use cocoon_format::safetensors::SafeDtype;
use cocoon_nv::driver::{CuDevicePtr, CuGraphExec, CuStream};
use cocoon_nv::CocoonNvBackend;
use std::fs;
use std::path::Path;
use std::time::Instant;

const MAX_BATCH: usize = 8;
const GEMMA4_BATCH_KV_HEADROOM_BYTES: usize = 2 * 1024 * 1024 * 1024; // 2 GiB safety headroom

/// Pure VRAM-budget continuous-batch cap selector.
///
/// Proved in `proofs/gemma4_splitkv_portable_safety.lean` (`autoBatchCap_bounds` &
/// `autoBatchCap_fits_vram`):
/// - Always returns `eff` in `1..=wanted` (with `wanted = MAX_BATCH` when `req_cap == 0`).
/// - When `eff == 1`, `batch_prepare_with_cap` reuses `self.kv_single` directly (`+0.00 GiB`).
/// - When `eff > 1`, guarantees `eff * per_slot_kv_bytes + headroom_bytes <= free_vram_bytes`.
pub(crate) fn gemma4_auto_batch_cap(
    req_cap: usize,
    max_batch: usize,
    free_vram_bytes: usize,
    per_slot_kv_bytes: usize,
    headroom_bytes: usize,
) -> usize {
    let cap_hi = max_batch.max(1);
    let wanted = if req_cap == 0 {
        cap_hi
    } else {
        req_cap.clamp(1, cap_hi)
    };
    if wanted <= 1 || per_slot_kv_bytes == 0 {
        return wanted;
    }
    let avail = free_vram_bytes.saturating_sub(headroom_bytes);
    let fit = avail / per_slot_kv_bytes;
    wanted.min(fit).max(1)
}

#[derive(Debug, Clone)]
pub struct Gemma4Config {
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub num_global_key_value_heads: usize,
    pub head_dim: usize,
    pub global_head_dim: usize,
    pub sliding_window: usize,
    pub attention_k_eq_v: bool,
    pub vocab_size: usize,
    pub rms_norm_eps: f32,
    pub final_logit_softcapping: f32,
    pub tie_word_embeddings: bool,
    pub sliding_rope_theta: f64,
    pub full_rope_theta: f64,
    pub full_partial_rotary_factor: f64,
    pub eos_token_id: u32,
    pub pad_eos_token_id: u32,
    pub bos_token_id: u32,
    /// `true` = `full_attention`, `false` = `sliding_attention`.
    pub layer_is_full: Vec<bool>,
}

impl Gemma4Config {
    pub fn is_gemma4_dir(dir: &Path) -> bool {
        let p = dir.join("config.json");
        if !p.exists() {
            return false;
        }
        let Ok(txt) = fs::read_to_string(p) else {
            return false;
        };
        let is_g4 = txt.contains("\"gemma4\"")
            || txt.contains("\"gemma4_text\"")
            || txt.contains("Gemma4ForConditionalGeneration")
            || txt.contains("Gemma4ForCausalLM");
        if !is_g4 {
            return false;
        }
        // Dense Gemma-4 (e.g. Gemma-4-31B-IT) runs on flagship Gemma4Engine.
        // Gemma-4 MoE (26B-A4B), PLE (E2B/E4B), and KV-shared variants route to BlockEngine B3 (L1).
        if let Ok(root) = parse_json(&txt) {
            let tc = root.get("text_config").unwrap_or(&root);
            let moe = tc.get("enable_moe_block").and_then(|v| v.as_bool()).unwrap_or(false);
            let ple = tc.get("hidden_size_per_layer_input").and_then(|v| v.as_u64()).unwrap_or(0) > 0;
            let kvs = tc.get("num_kv_shared_layers").and_then(|v| v.as_u64()).unwrap_or(0) > 0;
            if moe || ple || kvs {
                return false;
            }
        }
        true
    }

    pub fn from_dir(dir: &Path) -> Result<Self, BackendError> {
        let cfg_txt = fs::read_to_string(dir.join("config.json"))
            .map_err(|e| BackendError::Device(format!("read config.json: {e}")))?;
        let root = parse_json(&cfg_txt)
            .map_err(|e| BackendError::Shape(format!("parse config.json: {e}")))?;
        let tc = root.get("text_config").unwrap_or(&root);

        let get_u = |k: &str, def: usize| -> usize {
            tc.get(k)
                .and_then(|v| v.as_u64())
                .or_else(|| root.get(k).and_then(|v| v.as_u64()))
                .map(|x| x as usize)
                .unwrap_or(def)
        };
        let get_f = |k: &str, def: f64| -> f64 {
            tc.get(k)
                .and_then(|v| v.as_f64())
                .or_else(|| root.get(k).and_then(|v| v.as_f64()))
                .unwrap_or(def)
        };
        let get_b = |k: &str, def: bool| -> bool {
            tc.get(k)
                .and_then(|v| v.as_bool())
                .or_else(|| root.get(k).and_then(|v| v.as_bool()))
                .unwrap_or(def)
        };

        let hidden_size = get_u("hidden_size", 5376);
        let intermediate_size = get_u("intermediate_size", 21504);
        let num_hidden_layers = get_u("num_hidden_layers", 60);
        let num_attention_heads = get_u("num_attention_heads", 32);
        let num_key_value_heads = get_u("num_key_value_heads", 16);
        let num_global_key_value_heads =
            get_u("num_global_key_value_heads", num_key_value_heads);
        let head_dim = get_u("head_dim", 256);
        let global_head_dim = get_u("global_head_dim", head_dim);
        let sliding_window = get_u("sliding_window", 1024);
        let attention_k_eq_v = get_b("attention_k_eq_v", true);
        let vocab_size = get_u("vocab_size", 262144);
        let rms_norm_eps = get_f("rms_norm_eps", 1e-6) as f32;
        let final_logit_softcapping = get_f("final_logit_softcapping", 30.0) as f32;
        let tie_word_embeddings = get_b("tie_word_embeddings", true);

        let rope_params = tc.get("rope_parameters");
        let sliding_rope_theta = rope_params
            .and_then(|r| r.get("sliding_attention"))
            .and_then(|s| s.get("rope_theta"))
            .and_then(|v| v.as_f64())
            .unwrap_or(10_000.0);
        let full_rope_theta = rope_params
            .and_then(|r| r.get("full_attention"))
            .and_then(|s| s.get("rope_theta"))
            .and_then(|v| v.as_f64())
            .unwrap_or(1_000_000.0);
        let full_partial_rotary_factor = rope_params
            .and_then(|r| r.get("full_attention"))
            .and_then(|s| s.get("partial_rotary_factor"))
            .and_then(|v| v.as_f64())
            .unwrap_or(0.25);

        let bos_token_id = get_u("bos_token_id", 2) as u32;
        let mut eos_token_id = 106u32; // <turn|>
        let mut pad_eos_token_id = 1u32; // <eos>
        if let Some(ev) = root.get("eos_token_id").or_else(|| tc.get("eos_token_id")) {
            if let Some(arr) = ev.as_arr() {
                if let Some(first) = arr.first().and_then(|v| v.as_u64()) {
                    pad_eos_token_id = first as u32;
                }
                if let Some(second) = arr.get(1).and_then(|v| v.as_u64()) {
                    eos_token_id = second as u32;
                }
            } else if let Some(v) = ev.as_u64() {
                pad_eos_token_id = v as u32;
            }
        }

        let mut layer_is_full = Vec::with_capacity(num_hidden_layers);
        if let Some(arr) = tc.get("layer_types").and_then(|v| v.as_arr()) {
            for v in arr {
                layer_is_full.push(v.as_str() == Some("full_attention"));
            }
        }
        if layer_is_full.len() != num_hidden_layers {
            layer_is_full.clear();
            for l in 0..num_hidden_layers {
                layer_is_full.push((l + 1) % 6 == 0);
            }
        }

        Ok(Self {
            hidden_size,
            intermediate_size,
            num_hidden_layers,
            num_attention_heads,
            num_key_value_heads,
            num_global_key_value_heads,
            head_dim,
            global_head_dim,
            sliding_window,
            attention_k_eq_v,
            vocab_size,
            rms_norm_eps,
            final_logit_softcapping,
            tie_word_embeddings,
            sliding_rope_theta,
            full_rope_theta,
            full_partial_rotary_factor,
            eos_token_id,
            pad_eos_token_id,
            bos_token_id,
            layer_is_full,
        })
    }

    #[inline]
    pub fn layer_head_dim(&self, is_full: bool) -> usize {
        if is_full {
            self.global_head_dim
        } else {
            self.head_dim
        }
    }

    #[inline]
    pub fn layer_nkv(&self, is_full: bool) -> usize {
        if is_full {
            self.num_global_key_value_heads
        } else {
            self.num_key_value_heads
        }
    }

    #[inline]
    pub fn sliding_rot_half(&self) -> usize {
        self.head_dim / 2
    }

    #[inline]
    pub fn full_rot_half(&self) -> usize {
        ((self.global_head_dim as f64) * self.full_partial_rotary_factor / 2.0).round() as usize
    }

    #[inline]
    pub fn max_q_dim(&self) -> usize {
        self.num_attention_heads * self.head_dim.max(self.global_head_dim)
    }

    #[inline]
    pub fn max_kv_dim(&self) -> usize {
        (self.num_key_value_heads * self.head_dim)
            .max(self.num_global_key_value_heads * self.global_head_dim)
    }

    #[inline]
    pub fn embed_scale_f32(&self) -> f32 {
        // Matches HuggingFace Gemma4TextScaledWordEmbedding (bf16 buffer of sqrt(hidden_size))
        let s = (self.hidden_size as f32).sqrt();
        let bits = s.to_bits();
        let lsb = (bits >> 16) & 1;
        let bf16 = bits.wrapping_add(0x7FFF).wrapping_add(lsb) & 0xFFFF_0000;
        f32::from_bits(bf16)
    }
}

struct Gemma4LayerWeights {
    is_full: bool,
    input_layernorm: CuDevicePtr,
    q_proj: DenseWeight,
    k_proj: DenseWeight,
    v_proj: Option<DenseWeight>,
    o_proj: DenseWeight,
    q_norm: CuDevicePtr,
    k_norm: CuDevicePtr,
    post_attention_layernorm: CuDevicePtr,
    pre_feedforward_layernorm: CuDevicePtr,
    gate_proj: DenseWeight,
    up_proj: DenseWeight,
    down_proj: DenseWeight,
    post_feedforward_layernorm: CuDevicePtr,
    layer_scalar: f32,
}

#[derive(Clone, Copy)]
struct Gemma4LayerKv {
    d_k: CuDevicePtr,
    d_v: CuDevicePtr,
    kv_slot_stride: u64,
}

fn raw_to_bf16_bytes(dt: SafeDtype, raw: Vec<u8>) -> Result<Vec<u8>, BackendError> {
    match dt {
        SafeDtype::BF16 => Ok(raw),
        SafeDtype::F32 => {
            let mut out = Vec::with_capacity(raw.len() / 2);
            for c in raw.chunks_exact(4) {
                let bits = u32::from_le_bytes([c[0], c[1], c[2], c[3]]);
                let b16 = ((bits.wrapping_add(0x7FFF + ((bits >> 16) & 1))) >> 16) as u16;
                out.extend_from_slice(&b16.to_le_bytes());
            }
            Ok(out)
        }
        other => Err(BackendError::Shape(format!(
            "expected BF16/F32 norm tensor, got {other:?}"
        ))),
    }
}

pub struct Gemma4Engine {
    pub nv: CocoonNvBackend,
    pub cfg: Gemma4Config,
    pub spec: crate::model_spec::ModelSpec,
    pub(crate) dense_mode: DenseMode,
    pub vram_allocated_bytes: usize,
    pub prefill_chunk: usize,
    stream: CuStream,
    max_seq: usize,
    cur_pos: usize,
    cached_tokens: Vec<u32>,
    embed_tokens_bf16: Vec<u16>,
    d_embed_bf16: CuDevicePtr,
    d_toks_u32: CuDevicePtr,
    embed_scale: f32,
    layers: Vec<Gemma4LayerWeights>,
    final_norm: CuDevicePtr,
    lm_head: DenseWeight,
    // RoPE tables
    d_cos_sliding: CuDevicePtr,
    d_sin_sliding: CuDevicePtr,
    d_cos_full: CuDevicePtr,
    d_sin_full: CuDevicePtr,
    // Single-sequence KV cache
    kv_single: Vec<Gemma4LayerKv>,
    // Shared scratch buffers (sized for `prefill_chunk`)
    d_h: CuDevicePtr,
    d_xn: CuDevicePtr,
    d_bf16_x: CuDevicePtr,
    d_splitkv_scratch: CuDevicePtr,
    splitkv_scratch_cap_f32: usize,
    d_q_in: CuDevicePtr,
    d_k_in: CuDevicePtr,
    d_v_in: CuDevicePtr,
    d_q_out: CuDevicePtr,
    d_attn_out: CuDevicePtr,
    d_blk_out: CuDevicePtr,
    d_mlp_gate: CuDevicePtr,
    d_mlp_up: CuDevicePtr,
    d_mlp_mid: CuDevicePtr,
    d_logits: CuDevicePtr,
    d_am_vals: CuDevicePtr,
    d_am_idxs: CuDevicePtr,
    d_pos: CuDevicePtr,
    // Graphs & Sampling
    use_graphs: bool,
    decode_graph: Option<CuGraphExec>,
    sampler: GpuLogitsSampler,
    // Continuous batching pool (`B = 1..=MAX_BATCH`, lazily allocated on `batch_prepare_with_cap`)
    batch_cap: usize,
    batch_slot_pos: Vec<usize>,
    kv_batch: Vec<Gemma4LayerKv>,
    d_batch_meta: CuDevicePtr,
    batch_graphs: [Option<CuGraphExec>; 9],
    batch_prefill_graphs: [Option<CuGraphExec>; 9],
    owned_ptrs: Vec<CuDevicePtr>,
}

impl Drop for Gemma4Engine {
    fn drop(&mut self) {
        if let Some(g) = self.decode_graph.take() {
            self.nv.drv.destroy_graph_exec(g);
        }
        for g in self.batch_graphs.iter_mut().chain(self.batch_prefill_graphs.iter_mut()) {
            if let Some(exec) = g.take() {
                self.nv.drv.destroy_graph_exec(exec);
            }
        }
        self.sampler.free(&self.nv);
        for &p in &self.owned_ptrs {
            if p != 0 {
                self.nv.drv.free(p);
            }
        }
        self.nv.drv.destroy_stream(self.stream);
    }
}

impl Gemma4Engine {
    pub fn load(
        nv: CocoonNvBackend,
        model_dir: &Path,
        max_seq: usize,
    ) -> Result<Self, BackendError> {
        let t0 = Instant::now();
        let cfg = Gemma4Config::from_dir(model_dir)?;
        let repo = ShardRepo::open(model_dir)?;
        let stream = nv.drv.create_stream()?;

        let total_vram_gib = nv.capabilities().total_memory_bytes as f64 / (1024.0 * 1024.0 * 1024.0);
        let dense_mode = match std::env::var("COCOON_GEMMA4_DENSE")
            .or_else(|_| std::env::var("COCOON_DENSE"))
            .ok()
            .as_deref()
            .map(|s| s.to_ascii_lowercase())
            .as_deref()
        {
            Some("bf16") => DenseMode::Bf16,
            Some("nvfp4") | Some("fp4") => DenseMode::NvFp4,
            Some("fp8") => DenseMode::Fp8,
            _ => {
                if total_vram_gib >= 80.0 {
                    DenseMode::Bf16
                } else if total_vram_gib >= 40.0 {
                    DenseMode::Fp8
                } else {
                    DenseMode::NvFp4
                }
            }
        };

        let pfx = if repo.map.contains_key("model.language_model.embed_tokens.weight") {
            "model.language_model."
        } else {
            "model."
        };
        let n_full = cfg.layer_is_full.iter().filter(|&&x| x).count();
        let n_slid = cfg.num_hidden_layers - n_full;
        eprintln!(
            "[cocoon-gemma4] Loading Gemma-4-31B ({} layers: {} sliding W={} 32Q/{}KV d={} + {} full 32Q/{}KV d={} k_eq_v={}) mode={:?} max_seq={}...",
            cfg.num_hidden_layers,
            n_slid,
            cfg.sliding_window,
            cfg.num_key_value_heads,
            cfg.head_dim,
            n_full,
            cfg.num_global_key_value_heads,
            cfg.global_head_dim,
            cfg.attention_k_eq_v,
            dense_mode,
            max_seq,
        );

        let mut owned_ptrs: Vec<CuDevicePtr> = Vec::with_capacity(1024);
        let mut vram_bytes = 0usize;

        let upload_bytes = |bytes: &[u8],
                            ptrs: &mut Vec<CuDevicePtr>,
                            vb: &mut usize|
         -> Result<CuDevicePtr, BackendError> {
            let p = nv.drv.upload(bytes)?;
            ptrs.push(p);
            *vb += bytes.len();
            Ok(p)
        };
        let upload_f32 = |data: &[f32],
                          ptrs: &mut Vec<CuDevicePtr>,
                          vb: &mut usize|
         -> Result<CuDevicePtr, BackendError> {
            let p = nv.drv.upload(data)?;
            ptrs.push(p);
            *vb += data.len() * 4;
            Ok(p)
        };
        let alloc_bytes = |bytes: usize,
                           ptrs: &mut Vec<CuDevicePtr>,
                           vb: &mut usize|
         -> Result<CuDevicePtr, BackendError> {
            let p = nv.drv.alloc(bytes)?;
            nv.drv.memset_zero_async(p, bytes, stream)?;
            ptrs.push(p);
            *vb += bytes;
            Ok(p)
        };

        let load_norm_bf16 = |name: &str,
                              ptrs: &mut Vec<CuDevicePtr>,
                              vb: &mut usize|
         -> Result<CuDevicePtr, BackendError> {
            let (dt, _, raw) = repo.read_bytes(name)?;
            let bf16 = raw_to_bf16_bytes(dt, raw)?;
            upload_bytes(&bf16, ptrs, vb)
        };

        let load_dense = |base_name: &str,
                          n: usize,
                          k: usize,
                          ptrs: &mut Vec<CuDevicePtr>,
                          vb: &mut usize|
         -> Result<DenseWeight, BackendError> {
            let (dt, shape, raw) = repo.read_bytes(base_name)?;
            if shape.len() != 2 || shape[0] != n || shape[1] != k {
                return Err(BackendError::Shape(format!(
                    "tensor {base_name} shape {shape:?} != [{n}, {k}]"
                )));
            }
            let bf16 = raw_to_bf16_bytes(dt, raw)?;
            match dense_mode {
                DenseMode::Bf16 | DenseMode::Gguf => {
                    let d_w = upload_bytes(&bf16, ptrs, vb)?;
                    Ok(DenseWeight::Bf16(d_w))
                }
                DenseMode::Fp8 => {
                    let (w_fp8, s_f32) = quantize_bf16_to_fp8_b128(&bf16, n, k);
                    let d_w = upload_bytes(&w_fp8, ptrs, vb)?;
                    let d_s = upload_f32(&s_f32, ptrs, vb)?;
                    Ok(DenseWeight::Fp8 { d_w, d_s })
                }
                DenseMode::NvFp4 => {
                    let (w_fp4, s_fp8, scale2) = quantize_bf16_to_nvfp4_g16(&bf16, n, k);
                    let d_w = upload_bytes(&w_fp4, ptrs, vb)?;
                    let d_s = upload_bytes(&s_fp8, ptrs, vb)?;
                    Ok(DenseWeight::NvFp4 { d_w, d_s, scale2 })
                }
            }
        };

        // 1. Embeddings + Tied/Untied LM head
        let emb_name = format!("{pfx}embed_tokens.weight");
        let (emb_dt, emb_shape, emb_raw) = repo.read_bytes(&emb_name)?;
        if emb_shape.len() != 2 || emb_shape[0] != cfg.vocab_size || emb_shape[1] != cfg.hidden_size {
            return Err(BackendError::Shape(format!(
                "{emb_name} shape {emb_shape:?} != [{}, {}]",
                cfg.vocab_size, cfg.hidden_size
            )));
        }
        let emb_bf16_bytes = raw_to_bf16_bytes(emb_dt, emb_raw)?;
        let embed_tokens_bf16: Vec<u16> = emb_bf16_bytes
            .chunks_exact(2)
            .map(|c| u16::from_le_bytes([c[0], c[1]]))
            .collect();

        let lm_head = if !cfg.tie_word_embeddings && repo.map.contains_key("lm_head.weight") {
            load_dense(
                "lm_head.weight",
                cfg.vocab_size,
                cfg.hidden_size,
                &mut owned_ptrs,
                &mut vram_bytes,
            )?
        } else {
            match dense_mode {
                DenseMode::Bf16 | DenseMode::Gguf => {
                    let d_w = upload_bytes(&emb_bf16_bytes, &mut owned_ptrs, &mut vram_bytes)?;
                    DenseWeight::Bf16(d_w)
                }
                DenseMode::Fp8 => {
                    let (w_fp8, s_f32) =
                        quantize_bf16_to_fp8_b128(&emb_bf16_bytes, cfg.vocab_size, cfg.hidden_size);
                    let d_w = upload_bytes(&w_fp8, &mut owned_ptrs, &mut vram_bytes)?;
                    let d_s = upload_f32(&s_f32, &mut owned_ptrs, &mut vram_bytes)?;
                    DenseWeight::Fp8 { d_w, d_s }
                }
                DenseMode::NvFp4 => {
                    let (w_fp4, s_fp8, scale2) = quantize_bf16_to_nvfp4_g16(
                        &emb_bf16_bytes,
                        cfg.vocab_size,
                        cfg.hidden_size,
                    );
                    let d_w = upload_bytes(&w_fp4, &mut owned_ptrs, &mut vram_bytes)?;
                    let d_s = upload_bytes(&s_fp8, &mut owned_ptrs, &mut vram_bytes)?;
                    DenseWeight::NvFp4 { d_w, d_s, scale2 }
                }
            }
        };
        drop(emb_bf16_bytes);

        let final_norm = load_norm_bf16(&format!("{pfx}norm.weight"), &mut owned_ptrs, &mut vram_bytes)?;

        // 2. Layers
        let h = cfg.hidden_size;
        let inter = cfg.intermediate_size;
        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        let mut kv_single = Vec::with_capacity(cfg.num_hidden_layers);

        for l in 0..cfg.num_hidden_layers {
            let is_full = cfg.layer_is_full[l];
            let hd = cfg.layer_head_dim(is_full);
            let nkv = cfg.layer_nkv(is_full);
            let q_dim = cfg.num_attention_heads * hd;
            let kv_dim = nkv * hd;
            let lp = format!("{pfx}layers.{l}");

            let input_layernorm = load_norm_bf16(
                &format!("{lp}.input_layernorm.weight"),
                &mut owned_ptrs,
                &mut vram_bytes,
            )?;
            let q_proj = load_dense(
                &format!("{lp}.self_attn.q_proj.weight"),
                q_dim,
                h,
                &mut owned_ptrs,
                &mut vram_bytes,
            )?;
            let k_proj = load_dense(
                &format!("{lp}.self_attn.k_proj.weight"),
                kv_dim,
                h,
                &mut owned_ptrs,
                &mut vram_bytes,
            )?;
            let v_name = format!("{lp}.self_attn.v_proj.weight");
            let v_proj = if is_full && cfg.attention_k_eq_v && !repo.map.contains_key(&v_name) {
                None
            } else if repo.map.contains_key(&v_name) {
                Some(load_dense(
                    &v_name,
                    kv_dim,
                    h,
                    &mut owned_ptrs,
                    &mut vram_bytes,
                )?)
            } else {
                None
            };
            let o_proj = load_dense(
                &format!("{lp}.self_attn.o_proj.weight"),
                h,
                q_dim,
                &mut owned_ptrs,
                &mut vram_bytes,
            )?;
            let q_norm = load_norm_bf16(
                &format!("{lp}.self_attn.q_norm.weight"),
                &mut owned_ptrs,
                &mut vram_bytes,
            )?;
            let k_norm = load_norm_bf16(
                &format!("{lp}.self_attn.k_norm.weight"),
                &mut owned_ptrs,
                &mut vram_bytes,
            )?;
            let post_attention_layernorm = load_norm_bf16(
                &format!("{lp}.post_attention_layernorm.weight"),
                &mut owned_ptrs,
                &mut vram_bytes,
            )?;
            let pre_feedforward_layernorm = load_norm_bf16(
                &format!("{lp}.pre_feedforward_layernorm.weight"),
                &mut owned_ptrs,
                &mut vram_bytes,
            )?;
            let gate_proj = load_dense(
                &format!("{lp}.mlp.gate_proj.weight"),
                inter,
                h,
                &mut owned_ptrs,
                &mut vram_bytes,
            )?;
            let up_proj = load_dense(
                &format!("{lp}.mlp.up_proj.weight"),
                inter,
                h,
                &mut owned_ptrs,
                &mut vram_bytes,
            )?;
            let down_proj = load_dense(
                &format!("{lp}.mlp.down_proj.weight"),
                h,
                inter,
                &mut owned_ptrs,
                &mut vram_bytes,
            )?;
            let post_feedforward_layernorm = load_norm_bf16(
                &format!("{lp}.post_feedforward_layernorm.weight"),
                &mut owned_ptrs,
                &mut vram_bytes,
            )?;
            let scalar_name = format!("{lp}.layer_scalar");
            let layer_scalar = if repo.map.contains_key(&scalar_name) {
                repo.read_f32_scalar(&scalar_name)?
            } else {
                1.0
            };

            layers.push(Gemma4LayerWeights {
                is_full,
                input_layernorm,
                q_proj,
                k_proj,
                v_proj,
                o_proj,
                q_norm,
                k_norm,
                post_attention_layernorm,
                pre_feedforward_layernorm,
                gate_proj,
                up_proj,
                down_proj,
                post_feedforward_layernorm,
                layer_scalar,
            });

            let kv_bytes = max_seq * kv_dim * 2;
            let d_k = alloc_bytes(kv_bytes, &mut owned_ptrs, &mut vram_bytes)?;
            let d_v = alloc_bytes(kv_bytes, &mut owned_ptrs, &mut vram_bytes)?;
            kv_single.push(Gemma4LayerKv {
                d_k,
                d_v,
                kv_slot_stride: kv_bytes as u64,
            });

            if (l + 1) % 15 == 0 || l + 1 == cfg.num_hidden_layers {
                eprintln!(
                    "[cocoon-gemma4]   loaded {}/{} layers ({:.2} GiB VRAM, {:.1}s)",
                    l + 1,
                    cfg.num_hidden_layers,
                    vram_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
                    t0.elapsed().as_secs_f64()
                );
            }
        }

        // 3. RoPE cos/sin tables (Sliding: full rotary on head_dim; Full: proportional rotary on global_head_dim!)
        let build_rope = |rot_half: usize, full_dim: usize, theta: f64| -> (Vec<f32>, Vec<f32>) {
            let mut cos = vec![0.0f32; max_seq * rot_half];
            let mut sin = vec![0.0f32; max_seq * rot_half];
            for p in 0..max_seq {
                for j in 0..rot_half {
                    let freq = (p as f64) / theta.powf((2 * j) as f64 / full_dim as f64);
                    cos[p * rot_half + j] = freq.cos() as f32;
                    sin[p * rot_half + j] = freq.sin() as f32;
                }
            }
            (cos, sin)
        };
        let (cs_s, sn_s) = build_rope(cfg.sliding_rot_half(), cfg.head_dim, cfg.sliding_rope_theta);
        let (cs_f, sn_f) = build_rope(cfg.full_rot_half(), cfg.global_head_dim, cfg.full_rope_theta);
        let d_cos_sliding = upload_f32(&cs_s, &mut owned_ptrs, &mut vram_bytes)?;
        let d_sin_sliding = upload_f32(&sn_s, &mut owned_ptrs, &mut vram_bytes)?;
        let d_cos_full = upload_f32(&cs_f, &mut owned_ptrs, &mut vram_bytes)?;
        let d_sin_full = upload_f32(&sn_f, &mut owned_ptrs, &mut vram_bytes)?;

        let d_embed_bf16 = if cfg.tie_word_embeddings {
            if let DenseWeight::Bf16(d_w) = lm_head {
                d_w
            } else {
                0
            }
        } else {
            0
        };

        // 4. Scratch buffers (sized for V7 chunked TC prefill; default 2048 on >=80 GiB GPUs)
        let default_pc = if nv.capabilities().total_memory_bytes >= 80u64 * 1024 * 1024 * 1024 {
            2048usize
        } else {
            512usize
        };
        let prefill_chunk = std::env::var("COCOON_PREFILL_CHUNK")
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
            .unwrap_or(default_pc)
            .clamp(8, 2048);
        let d_toks_u32 = alloc_bytes(prefill_chunk * 4, &mut owned_ptrs, &mut vram_bytes)?;
        let max_q = cfg.max_q_dim();
        let max_kv = cfg.max_kv_dim();
        let d_h = alloc_bytes(prefill_chunk * h * 4, &mut owned_ptrs, &mut vram_bytes)?;
        let d_xn = alloc_bytes(prefill_chunk * h * 4, &mut owned_ptrs, &mut vram_bytes)?;
        let d_bf16_x = if dense_mode == DenseMode::Bf16
            && nv.use_hopper_wgmma
            && nv.fn_q4_f32_to_bf16_vec.is_some()
        {
            alloc_bytes(
                prefill_chunk * h.max(inter).max(max_q) * 2,
                &mut owned_ptrs,
                &mut vram_bytes,
            )?
        } else {
            0
        };
        // Portable sm_80+ Split-KV scratch for non-Hopper GPUs (8.03 MiB, proved in
        // proofs/gemma4_splitkv_portable_safety.lean for M <= 8, nq <= 32, hd <= 512, S = 16).
        let (d_splitkv_scratch, splitkv_scratch_cap_f32) =
            if !nv.use_hopper_wgmma && nv.fn_g4_gqa_attn_dec_splitkv_sm80.is_some() {
                let cap_f32 = 2_105_344usize;
                (alloc_bytes(cap_f32 * 4, &mut owned_ptrs, &mut vram_bytes)?, cap_f32)
            } else {
                (0, 0)
            };
        let d_q_in = alloc_bytes(prefill_chunk * max_q * 4, &mut owned_ptrs, &mut vram_bytes)?;
        let d_k_in = alloc_bytes(prefill_chunk * max_kv * 4, &mut owned_ptrs, &mut vram_bytes)?;
        let d_v_in = alloc_bytes(prefill_chunk * max_kv * 4, &mut owned_ptrs, &mut vram_bytes)?;
        let d_q_out = alloc_bytes(prefill_chunk * max_q * 4, &mut owned_ptrs, &mut vram_bytes)?;
        let d_attn_out = alloc_bytes(prefill_chunk * max_q * 4, &mut owned_ptrs, &mut vram_bytes)?;
        let d_blk_out = alloc_bytes(prefill_chunk * h * 4, &mut owned_ptrs, &mut vram_bytes)?;
        let d_mlp_gate = alloc_bytes(prefill_chunk * inter * 4, &mut owned_ptrs, &mut vram_bytes)?;
        let d_mlp_up = alloc_bytes(prefill_chunk * inter * 4, &mut owned_ptrs, &mut vram_bytes)?;
        let d_mlp_mid = alloc_bytes(prefill_chunk * inter * 4, &mut owned_ptrs, &mut vram_bytes)?;
        let d_logits = alloc_bytes(MAX_BATCH * cfg.vocab_size * 4, &mut owned_ptrs, &mut vram_bytes)?;
        let d_am_vals = alloc_bytes(MAX_BATCH * 64 * 4, &mut owned_ptrs, &mut vram_bytes)?;
        let d_am_idxs = alloc_bytes(MAX_BATCH * 64 * 4, &mut owned_ptrs, &mut vram_bytes)?;
        let d_pos = alloc_bytes(4, &mut owned_ptrs, &mut vram_bytes)?;

        let sampler = GpuLogitsSampler::alloc(&nv, MAX_BATCH)?;
        let use_graphs = std::env::var("COCOON_NO_GRAPH").ok().as_deref() != Some("1");
        let embed_scale = cfg.embed_scale_f32();

        nv.drv.sync_stream(stream)?;
        eprintln!(
            "[cocoon-gemma4] READY in {:.2}s | VRAM={:.2} GiB | embed_scale={} | prefill_chunk={} | CUDA Graphs={}",
            t0.elapsed().as_secs_f64(),
            vram_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
            embed_scale,
            prefill_chunk,
            use_graphs,
        );

        let spec = crate::model_spec::ModelSpec::from_gemma4(&cfg);

        Ok(Self {
            nv,
            cfg,
            spec,
            dense_mode,
            vram_allocated_bytes: vram_bytes,
            prefill_chunk,
            stream,
            max_seq,
            cur_pos: 0,
            cached_tokens: Vec::new(),
            embed_tokens_bf16,
            d_embed_bf16,
            d_toks_u32,
            embed_scale,
            layers,
            final_norm,
            lm_head,
            d_cos_sliding,
            d_sin_sliding,
            d_cos_full,
            d_sin_full,
            kv_single,
            d_h,
            d_xn,
            d_bf16_x,
            d_splitkv_scratch,
            splitkv_scratch_cap_f32,
            d_q_in,
            d_k_in,
            d_v_in,
            d_q_out,
            d_attn_out,
            d_blk_out,
            d_mlp_gate,
            d_mlp_up,
            d_mlp_mid,
            d_logits,
            d_am_vals,
            d_am_idxs,
            d_pos,
            use_graphs,
            decode_graph: None,
            sampler,
            batch_cap: 0,
            batch_slot_pos: Vec::new(),
            kv_batch: Vec::new(),
            d_batch_meta: 0,
            batch_graphs: [None; 9],
            batch_prefill_graphs: [None; 9],
            owned_ptrs,
        })
    }

    pub fn max_seq(&self) -> usize {
        self.max_seq
    }

    pub fn dense_mode_name(&self) -> &'static str {
        match self.dense_mode {
            DenseMode::Bf16 => "bf16",
            DenseMode::Fp8 => "fp8-b128",
            DenseMode::NvFp4 => "nvfp4-g16",
            DenseMode::Gguf => "gguf",
        }
    }

    pub fn reset_state(&mut self) -> Result<(), BackendError> {
        self.cur_pos = 0;
        self.cached_tokens.clear();
        Ok(())
    }

    #[inline]
    fn prep_x_bf16(&self, d_x: CuDevicePtr, m: u32, k: u32) -> Result<(), BackendError> {
        if self.d_bf16_x != 0 {
            self.nv
                .launch_q4_f32_to_bf16_vec(d_x, self.d_bf16_x, m.saturating_mul(k), self.stream)?;
        }
        Ok(())
    }

    #[inline]
    fn launch_dense_prepped(
        &self,
        d_x: CuDevicePtr,
        w: DenseWeight,
        d_out: CuDevicePtr,
        m: u32,
        n: u32,
        k: u32,
    ) -> Result<(), BackendError> {
        if self.d_bf16_x != 0 {
            if let DenseWeight::Bf16(d_w) = w {
                if self
                    .nv
                    .launch_g4_bf16_gemm_xbf16(self.d_bf16_x, d_w, d_out, m, n, k, self.stream)?
                {
                    return Ok(());
                }
            }
        }
        self.launch_dense(d_x, w, d_out, m, n, k)
    }

    #[inline]
    fn launch_dense(
        &self,
        d_x: CuDevicePtr,
        w: DenseWeight,
        d_out: CuDevicePtr,
        m: u32,
        n: u32,
        k: u32,
    ) -> Result<(), BackendError> {
        match w {
            DenseWeight::Bf16(d_w) => {
                self.nv.launch_q4_bf16_gemm_m8(d_x, d_w, d_out, m, n, k, self.stream)
            }
            DenseWeight::Fp8 { d_w, d_s } => {
                self.nv.launch_q4_fp8_gemm_m8(d_x, d_w, d_s, d_out, m, n, k, self.stream)
            }
            DenseWeight::NvFp4 { d_w, d_s, scale2 } => {
                self.nv
                    .launch_q4_nvfp4_gemm_m8(d_x, d_w, d_s, scale2, d_out, m, n, k, self.stream)
            }
            DenseWeight::Gguf { d_w, ty } => {
                self.nv
                    .launch_q4_gguf_gemm(d_x, d_w, ty, d_out, 0, m, n, k, false, self.stream)
            }
        }
    }

    fn upload_embeddings(&self, tokens: &[u32]) -> Result<(), BackendError> {
        let m = tokens.len();
        let h = self.cfg.hidden_size;
        let sc = self.embed_scale;
        if self.d_embed_bf16 != 0 && self.nv.fn_g4_embed_gather_bf16_f32.is_some() {
            self.nv.drv.upload_into_stream(self.d_toks_u32, tokens, self.stream)?;
            if self.nv.launch_g4_embed_gather_bf16(
                self.d_embed_bf16,
                self.d_toks_u32,
                self.d_h,
                m as u32,
                h as u32,
                self.cfg.vocab_size as u32,
                sc,
                self.stream,
            )? {
                return Ok(());
            }
        }
        let mut h_emb = vec![0.0f32; m * h];
        for (ti, &tok) in tokens.iter().enumerate() {
            let base = (tok as usize).min(self.cfg.vocab_size - 1) * h;
            let dst = &mut h_emb[ti * h..(ti + 1) * h];
            for j in 0..h {
                let v = f32::from_bits((self.embed_tokens_bf16[base + j] as u32) << 16);
                dst[j] = v * sc;
            }
        }
        self.nv.drv.upload_into_stream(self.d_h, &h_emb, self.stream)
    }

    fn run_forward_body(
        &self,
        m: usize,
        kv_list: &[Gemma4LayerKv],
        kv_slot_offset: usize,
        d_meta: CuDevicePtr,
        is_batched: bool,
        compute_logits: bool,
        last_only_logits: bool,
    ) -> Result<(), BackendError> {
        let m_u32 = m as u32;
        let h = self.cfg.hidden_size as u32;
        let inter = self.cfg.intermediate_size as u32;
        let nq = self.cfg.num_attention_heads as u32;
        let eps = self.cfg.rms_norm_eps;
        let slid_win = self.cfg.sliding_window as u32;
        let slid_rot = self.cfg.sliding_rot_half() as u32;
        let full_rot = self.cfg.full_rot_half() as u32;

        let use_fused_hopper = self.d_bf16_x != 0
            && self.dense_mode == DenseMode::Bf16
            && self.nv.fn_g4_res_norm_next_norm_bf16.is_some();
        let n_layers = self.layers.len();
        let mut pre_norm_ready = false;
        let mut final_norm_ready = false;

        for (l, layer) in self.layers.iter().enumerate() {
            let hd = self.cfg.layer_head_dim(layer.is_full) as u32;
            let nkv = self.cfg.layer_nkv(layer.is_full) as u32;
            let q_dim = nq * hd;
            let kv_dim = nkv * hd;
            let (d_cos, d_sin, rot_h, window) = if layer.is_full {
                (self.d_cos_full, self.d_sin_full, full_rot, 0u32)
            } else {
                (self.d_cos_sliding, self.d_sin_sliding, slid_rot, slid_win)
            };
            let kv = &kv_list[l];
            let slot_byte_off = (kv_slot_offset as u64) * kv.kv_slot_stride;
            let d_kc = kv.d_k + slot_byte_off;
            let d_vc = kv.d_v + slot_byte_off;

            // 1. Pre-attention RMSNorm (skipped when fused into prior layer's post-FFN norm)
            if !pre_norm_ready {
                self.spec.norm.forward_gpu(&self.nv, self.d_h, layer.input_layernorm, self.d_xn, m_u32, self.stream)?;
                self.prep_x_bf16(self.d_xn, m_u32, h)?;
            }
            pre_norm_ready = false;

            // 2. Q / K / optional V projections (1-launch fused multi-GEMM on Hopper BF16)
            let mut fused_qkv = false;
            if self.d_bf16_x != 0 {
                if let (DenseWeight::Bf16(wq), DenseWeight::Bf16(wk)) = (layer.q_proj, layer.k_proj)
                {
                    if let Some(DenseWeight::Bf16(wv)) = layer.v_proj {
                        fused_qkv = self.nv.launch_g4_bf16_multi_xbf16(
                            self.d_bf16_x,
                            wq,
                            self.d_q_in,
                            q_dim,
                            wk,
                            self.d_k_in,
                            kv_dim,
                            wv,
                            self.d_v_in,
                            kv_dim,
                            m_u32,
                            h,
                            self.stream,
                        )?;
                    } else if layer.v_proj.is_none() {
                        fused_qkv = self.nv.launch_g4_bf16_multi_xbf16(
                            self.d_bf16_x,
                            wq,
                            self.d_q_in,
                            q_dim,
                            wk,
                            self.d_k_in,
                            kv_dim,
                            0,
                            0,
                            0,
                            m_u32,
                            h,
                            self.stream,
                        )?;
                    }
                }
            }
            if !fused_qkv {
                self.launch_dense_prepped(self.d_xn, layer.q_proj, self.d_q_in, m_u32, q_dim, h)?;
                self.launch_dense_prepped(self.d_xn, layer.k_proj, self.d_k_in, m_u32, kv_dim, h)?;
                if let Some(vp) = layer.v_proj {
                    self.launch_dense_prepped(self.d_xn, vp, self.d_v_in, m_u32, kv_dim, h)?;
                }
            }
            let d_v_src = if layer.v_proj.is_some() {
                self.d_v_in
            } else {
                // attention_k_eq_v = true -> V uses raw K projection BEFORE k_norm & RoPE!
                self.d_k_in
            };

            // 3. Q-norm + K-norm + Proportional Split-Half RoPE + Parameter-free V-norm + BF16 KV store
            self.nv.launch_g4_qkv_prep(
                self.d_q_in,
                self.d_k_in,
                d_v_src,
                layer.q_norm,
                layer.k_norm,
                d_cos,
                d_sin,
                self.d_q_out,
                d_kc,
                d_vc,
                d_meta,
                m_u32,
                nq,
                nkv,
                hd,
                rot_h,
                eps,
                kv.kv_slot_stride,
                is_batched,
                self.stream,
            )?;

            // 4. Zero-atomic fixed-order GQA Attention:
            //    - Prefill d=256 (M>=32): Hopper WGMMA FlashAttention-3 (+ fused BF16 mirror)
            //    - Decode (M<=8, d=256|512): Hopper S=16 Split-KV (+ fused BF16 mirror), OR
            //      portable sm_80+ S=16 Split-KV on Blackwell/Ada/Ampere (d_splitkv_scratch != 0).
            let mut attn_done = false;
            let mut attn_bf16_ready = false;
            if !is_batched && m >= 32 && hd == 256 && self.d_bf16_x != 0 {
                if self.nv.launch_g4_wgmma_flash_prefill_d256(
                    self.d_q_out,
                    d_kc,
                    d_vc,
                    self.d_attn_out,
                    self.d_bf16_x,
                    d_meta,
                    m_u32,
                    nq,
                    nkv,
                    window,
                    self.stream,
                )? {
                    attn_done = true;
                    attn_bf16_ready = true;
                }
            }
            if !attn_done && m <= 8 && (hd == 256 || hd == 512) && self.d_bf16_x != 0 {
                if self.nv.launch_g4_gqa_attn_dec_splitkv(
                    self.d_q_out,
                    d_kc,
                    d_vc,
                    self.d_attn_out,
                    self.d_bf16_x,
                    d_meta,
                    m_u32,
                    nq,
                    nkv,
                    hd,
                    window,
                    kv.kv_slot_stride,
                    is_batched,
                    self.stream,
                )? {
                    attn_done = true;
                    attn_bf16_ready = true;
                }
            }
            if !attn_done && m <= 8 && (hd == 256 || hd == 512) && self.d_splitkv_scratch != 0 {
                if self.nv.launch_g4_gqa_attn_dec_splitkv_portable(
                    self.d_q_out,
                    d_kc,
                    d_vc,
                    self.d_attn_out,
                    self.d_bf16_x,
                    d_meta,
                    self.d_splitkv_scratch,
                    self.splitkv_scratch_cap_f32,
                    m_u32,
                    nq,
                    nkv,
                    hd,
                    window,
                    kv.kv_slot_stride,
                    is_batched,
                    self.stream,
                )? {
                    attn_done = true;
                    attn_bf16_ready = self.d_bf16_x != 0;
                }
            }
            if !attn_done {
                self.nv.launch_g4_gqa_attn(
                    self.d_q_out,
                    d_kc,
                    d_vc,
                    self.d_attn_out,
                    d_meta,
                    m_u32,
                    nq,
                    nkv,
                    hd,
                    window,
                    kv.kv_slot_stride,
                    is_batched,
                    self.stream,
                )?;
            }
            if !attn_bf16_ready {
                self.prep_x_bf16(self.d_attn_out, m_u32, q_dim)?;
            }

            // 5. O-proj + Post-attention RMSNorm + Residual Add + Pre-FFN RMSNorm (-> BF16)
            let mut ffn_norm_ready = false;
            if use_fused_hopper {
                if let DenseWeight::Bf16(d_wo) = layer.o_proj {
                    if let Some(sk) = self.nv.launch_g4_bf16_gemm_xbf16_sk_only(
                        self.d_bf16_x,
                        d_wo,
                        self.d_blk_out,
                        m_u32,
                        h,
                        q_dim,
                        self.stream,
                    )? {
                        let d_x_in = if sk > 1 { self.nv.d_wgmma_sk } else { self.d_blk_out };
                        ffn_norm_ready = self.nv.launch_g4_res_norm_next_norm_bf16(
                            self.d_h,
                            d_x_in,
                            layer.post_attention_layernorm,
                            layer.pre_feedforward_layernorm,
                            self.d_bf16_x,
                            0,
                            m_u32,
                            h,
                            sk,
                            eps,
                            1.0,
                            self.stream,
                        )?;
                    }
                }
            }
            if !ffn_norm_ready {
                self.launch_dense_prepped(self.d_attn_out, layer.o_proj, self.d_blk_out, m_u32, h, q_dim)?;
                if use_fused_hopper {
                    ffn_norm_ready = self.nv.launch_g4_res_norm_next_norm_bf16(
                        self.d_h,
                        self.d_blk_out,
                        layer.post_attention_layernorm,
                        layer.pre_feedforward_layernorm,
                        self.d_bf16_x,
                        0,
                        m_u32,
                        h,
                        1,
                        eps,
                        1.0,
                        self.stream,
                    )?;
                }
            }
            if !ffn_norm_ready {
                self.nv.launch_g4_rmsnorm_res_add_scale(
                    self.d_h,
                    self.d_blk_out,
                    layer.post_attention_layernorm,
                    m_u32,
                    h,
                    eps,
                    1.0,
                    self.stream,
                )?;
                self.spec.norm.forward_gpu(
                    &self.nv,
                    self.d_h,
                    layer.pre_feedforward_layernorm,
                    self.d_xn,
                    m_u32,
                    self.stream,
                )?;
                self.prep_x_bf16(self.d_xn, m_u32, h)?;
            }

            // 6. GeGLU MLP + Down-proj + Post-FFN RMSNorm + Residual Add + layer_scalar + Next Input Norm
            let mut fused_gu = false;
            let mut gu_sk = 1u32;
            let mut p_gate_in = self.d_mlp_gate;
            let mut p_up_in = self.d_mlp_up;
            if self.d_bf16_x != 0 {
                if let (DenseWeight::Bf16(wg), DenseWeight::Bf16(wu)) =
                    (layer.gate_proj, layer.up_proj)
                {
                    if use_fused_hopper {
                        if let Some((sk_gu, pg, pu)) = self.nv.launch_g4_bf16_multi2_sk_only(
                            self.d_bf16_x,
                            wg,
                            self.d_mlp_gate,
                            wu,
                            self.d_mlp_up,
                            inter,
                            m_u32,
                            h,
                            self.stream,
                        )? {
                            fused_gu = true;
                            gu_sk = sk_gu;
                            p_gate_in = pg;
                            p_up_in = pu;
                        }
                    }
                    if !fused_gu {
                        fused_gu = self.nv.launch_g4_bf16_multi_xbf16(
                            self.d_bf16_x,
                            wg,
                            self.d_mlp_gate,
                            inter,
                            wu,
                            self.d_mlp_up,
                            inter,
                            0,
                            0,
                            0,
                            m_u32,
                            h,
                            self.stream,
                        )?;
                    }
                }
            }
            if !fused_gu {
                self.launch_dense_prepped(self.d_xn, layer.gate_proj, self.d_mlp_gate, m_u32, inter, h)?;
                self.launch_dense_prepped(self.d_xn, layer.up_proj, self.d_mlp_up, m_u32, inter, h)?;
            }
            let mut geglu_bf16 = false;
            if use_fused_hopper {
                geglu_bf16 = self.nv.launch_g4_geglu_to_bf16(
                    p_gate_in,
                    p_up_in,
                    self.d_bf16_x,
                    m_u32 * inter,
                    gu_sk,
                    self.stream,
                )?;
            }
            if !geglu_bf16 {
                self.nv
                    .launch_g4_geglu(self.d_mlp_gate, self.d_mlp_up, self.d_mlp_mid, m_u32 * inter, self.stream)?;
                self.prep_x_bf16(self.d_mlp_mid, m_u32, inter)?;
            }
            let mut ffn_post_fused = false;
            if use_fused_hopper {
                let (w_next, sets_next_layer, sets_final) = if l + 1 < n_layers {
                    (self.layers[l + 1].input_layernorm, true, false)
                } else if compute_logits && (!last_only_logits || m == 1) {
                    (self.final_norm, false, true)
                } else {
                    (0u64, false, false)
                };
                if let DenseWeight::Bf16(d_wd) = layer.down_proj {
                    if let Some(sk) = self.nv.launch_g4_bf16_gemm_xbf16_sk_only(
                        self.d_bf16_x,
                        d_wd,
                        self.d_blk_out,
                        m_u32,
                        h,
                        inter,
                        self.stream,
                    )? {
                        let d_x_in = if sk > 1 { self.nv.d_wgmma_sk } else { self.d_blk_out };
                        if self.nv.launch_g4_res_norm_next_norm_bf16(
                            self.d_h,
                            d_x_in,
                            layer.post_feedforward_layernorm,
                            w_next,
                            self.d_bf16_x,
                            0,
                            m_u32,
                            h,
                            sk,
                            eps,
                            layer.layer_scalar,
                            self.stream,
                        )? {
                            ffn_post_fused = true;
                            pre_norm_ready = sets_next_layer;
                            final_norm_ready = sets_final;
                        }
                    }
                }
                if !ffn_post_fused {
                    self.launch_dense_prepped(self.d_mlp_mid, layer.down_proj, self.d_blk_out, m_u32, h, inter)?;
                    if self.nv.launch_g4_res_norm_next_norm_bf16(
                        self.d_h,
                        self.d_blk_out,
                        layer.post_feedforward_layernorm,
                        w_next,
                        self.d_bf16_x,
                        0,
                        m_u32,
                        h,
                        1,
                        eps,
                        layer.layer_scalar,
                        self.stream,
                    )? {
                        ffn_post_fused = true;
                        pre_norm_ready = sets_next_layer;
                        final_norm_ready = sets_final;
                    }
                }
            } else {
                self.launch_dense_prepped(self.d_mlp_mid, layer.down_proj, self.d_blk_out, m_u32, h, inter)?;
            }
            if !ffn_post_fused {
                self.nv.launch_g4_rmsnorm_res_add_scale(
                    self.d_h,
                    self.d_blk_out,
                    layer.post_feedforward_layernorm,
                    m_u32,
                    h,
                    eps,
                    layer.layer_scalar,
                    self.stream,
                )?;
            }
        }

        if compute_logits {
            let (rows, src_h) = if last_only_logits {
                (1u32, self.d_h + ((m - 1) * self.cfg.hidden_size * 4) as u64)
            } else {
                (m_u32, self.d_h)
            };
            if !final_norm_ready {
                self.spec
                    .norm
                    .forward_gpu(&self.nv, src_h, self.final_norm, self.d_xn, rows, self.stream)?;
                self.prep_x_bf16(self.d_xn, rows, h)?;
            }
            self.launch_dense_prepped(
                self.d_xn,
                self.lm_head,
                self.d_logits,
                rows,
                self.cfg.vocab_size as u32,
                h,
            )?;
            if self.cfg.final_logit_softcapping > 0.0 {
                self.nv.launch_g4_softcap(
                    self.d_logits,
                    self.cfg.final_logit_softcapping,
                    rows * self.cfg.vocab_size as u32,
                    self.stream,
                )?;
            }
            self.nv.launch_q4_argmax_part64(
                self.d_logits,
                self.d_am_vals,
                self.d_am_idxs,
                rows,
                self.cfg.vocab_size as u32,
                self.stream,
            )?;
        }
        Ok(())
    }

    fn download_argmax(&self, rows: usize) -> Result<Vec<u32>, BackendError> {
        let mut vals = vec![0.0f32; rows * 64];
        let mut idxs = vec![0u32; rows * 64];
        self.nv.drv.sync_stream(self.stream)?;
        self.nv.drv.download(self.d_am_vals, &mut vals)?;
        self.nv.drv.download(self.d_am_idxs, &mut idxs)?;
        let mut out = Vec::with_capacity(rows);
        for r in 0..rows {
            let mut best_v = f32::NEG_INFINITY;
            let mut best_i = 0u32;
            for p in 0..64 {
                let v = vals[r * 64 + p];
                let i = idxs[r * 64 + p];
                if v > best_v || (v == best_v && i < best_i) {
                    best_v = v;
                    best_i = i;
                }
            }
            out.push(best_i);
        }
        Ok(out)
    }

    fn forward_single_chunk(
        &mut self,
        tokens: &[u32],
        compute_logits: bool,
        is_prefill: bool,
    ) -> Result<Option<u32>, BackendError> {
        let m = tokens.len();
        self.nv.set_exec_phase(if is_prefill {
            cocoon_nv::ExecPhase::Prefill
        } else {
            cocoon_nv::ExecPhase::Decode
        });
        self.upload_embeddings(tokens)?;
        let pos_u32 = self.cur_pos as u32;
        self.nv.drv.upload_into_stream(self.d_pos, &[pos_u32], self.stream)?;

        if !is_prefill && m == 1 && compute_logits && self.use_graphs {
            if self.decode_graph.is_none() {
                self.nv.drv.sync_stream(self.stream)?;
                self.nv.drv.begin_capture(self.stream)?;
                let cap = self.run_forward_body(1, &self.kv_single, 0, self.d_pos, false, true, true);
                let g = self.nv.drv.end_capture(self.stream)?;
                cap?;
                let exec = self.nv.drv.instantiate_graph(g)?;
                self.nv.drv.destroy_graph(g);
                self.decode_graph = Some(exec);
            }
            self.nv.drv.launch_graph(self.decode_graph.unwrap(), self.stream)?;
        } else {
            self.run_forward_body(
                m,
                &self.kv_single,
                0,
                self.d_pos,
                false,
                compute_logits,
                true,
            )?;
        }
        self.cur_pos += m;
        if compute_logits {
            Ok(Some(self.download_argmax(1)?[0]))
        } else {
            Ok(None)
        }
    }

    pub fn generate<F>(
        &mut self,
        prompt_tokens: &[u32],
        params: &GenParams,
        mut on_token: F,
    ) -> Result<GenStats, BackendError>
    where
        F: FnMut(u32) -> bool,
    {
        self.generate_sampled(prompt_tokens, params, |st| on_token(st.token_id))
    }

    /// Independent reference-fidelity evaluation: resets KV position, runs exact chunked prefill
    /// on `prompt_tokens`, and returns the full-vocabulary `f32` next-token logits vector.
    pub fn eval_next_token_logits(&mut self, prompt_tokens: &[u32]) -> Result<Vec<f32>, BackendError> {
        if prompt_tokens.is_empty() {
            return Err(BackendError::Shape("empty prompt".into()));
        }
        if prompt_tokens.len() + 4 >= self.max_seq {
            return Err(BackendError::Shape(format!(
                "prompt ({}) exceeds max_seq ({})",
                prompt_tokens.len(),
                self.max_seq
            )));
        }
        self.cur_pos = 0;
        self.cached_tokens.clear();
        let mut off = 0usize;
        while off < prompt_tokens.len() {
            let take = self.prefill_chunk.min(prompt_tokens.len() - off);
            let is_last = off + take == prompt_tokens.len();
            let _ = self.forward_single_chunk(&prompt_tokens[off..off + take], is_last, true)?;
            off += take;
        }
        self.nv.drv.sync_stream(self.stream)?;
        let mut logits = vec![0.0f32; self.cfg.vocab_size];
        self.nv.drv.download(self.d_logits, &mut logits)?;
        Ok(logits)
    }

    pub fn generate_sampled<F>(
        &mut self,
        prompt_tokens: &[u32],
        params: &GenParams,
        mut on_token: F,
    ) -> Result<GenStats, BackendError>
    where
        F: FnMut(SampledToken) -> bool,
    {
        let spec = params.sample_spec();
        if prompt_tokens.is_empty() {
            return Err(BackendError::Shape("empty prompt".into()));
        }
        if prompt_tokens.len() + params.max_new_tokens + 4 >= self.max_seq {
            return Err(BackendError::Shape(format!(
                "prompt ({}) + max_new ({}) exceeds max_seq ({})",
                prompt_tokens.len(),
                params.max_new_tokens,
                self.max_seq
            )));
        }

        // Exact Prefix Cache reuse (Gemma-4 is pure KV cache -> any shared prefix is 100% reusable!)
        let mut common = 0usize;
        let max_common = self.cached_tokens.len().min(prompt_tokens.len().saturating_sub(1));
        while common < max_common && self.cached_tokens[common] == prompt_tokens[common] {
            common += 1;
        }
        self.cur_pos = common;
        self.cached_tokens.truncate(common);

        let t_pre = Instant::now();
        let to_prefill = &prompt_tokens[common..];
        let mut off = 0usize;
        let mut first_greedy = 0u32;
        while off < to_prefill.len() {
            let take = self.prefill_chunk.min(to_prefill.len() - off);
            let is_last = off + take == to_prefill.len();
            if let Some(tok) = self.forward_single_chunk(&to_prefill[off..off + take], is_last, true)? {
                first_greedy = tok;
            }
            off += take;
        }
        self.cached_tokens.extend_from_slice(to_prefill);

        let mut cur_sampled = if spec.needs_lse() {
            self.sampler
                .sample_batch(
                    &self.nv,
                    self.stream,
                    self.d_logits,
                    self.d_am_vals,
                    self.d_am_idxs,
                    self.cfg.vocab_size,
                    &[spec],
                    &[0],
                )?
                .pop()
                .unwrap()
        } else {
            SampledToken::greedy_only(first_greedy)
        };
        let prefill_ms = t_pre.elapsed().as_secs_f64() * 1000.0;

        let t_dec = Instant::now();
        let mut generated = 0usize;
        let mut cur_tok = cur_sampled.token_id;
        for step in 0..params.max_new_tokens {
            if cur_tok == self.cfg.eos_token_id
                || cur_tok == self.cfg.pad_eos_token_id
                || params.stop_token_ids.contains(&cur_tok)
            {
                break;
            }
            generated += 1;
            if !on_token(cur_sampled.clone()) {
                break;
            }
            if generated >= params.max_new_tokens {
                break;
            }
            let next_greedy = self.forward_single_chunk(&[cur_tok], true, false)?.unwrap();
            self.cached_tokens.push(cur_tok);
            cur_sampled = if spec.needs_lse() {
                self.sampler
                    .sample_batch(
                        &self.nv,
                        self.stream,
                        self.d_logits,
                        self.d_am_vals,
                        self.d_am_idxs,
                        self.cfg.vocab_size,
                        &[spec],
                        &[(step + 1) as u64],
                    )?
                    .pop()
                    .unwrap()
            } else {
                SampledToken::greedy_only(next_greedy)
            };
            cur_tok = cur_sampled.token_id;
        }
        let decode_ms = t_dec.elapsed().as_secs_f64() * 1000.0;
        let prefill_tok_s = if prefill_ms > 0.0 {
            (to_prefill.len() as f64) / (prefill_ms / 1000.0)
        } else {
            0.0
        };
        let decode_tok_s = if decode_ms > 0.0 {
            (generated as f64) / (decode_ms / 1000.0)
        } else {
            0.0
        };

        Ok(GenStats {
            prompt_tokens: prompt_tokens.len(),
            prefix_cached_tokens: common,
            generated_tokens: generated,
            prefill_ms,
            decode_ms,
            prefill_tok_s,
            decode_tok_s,
            pcie_mib_total: 0.0,
            vram_hot_hits: 0,
            vram_cold_misses: 0,
            ram_hits: 0,
            nvme_misses: 0,
            spec_accepted: 0,
            spec_drafted: 0,
            ..GenStats::default()
        })
    }

    // ─── Continuous Batch-Invariant Multi-Request Engine (`B = 1..=8`, 0.0% Drift!) ────────

    pub fn max_batch(&self) -> usize {
        if self.batch_cap > 0 { self.batch_cap } else { MAX_BATCH }
    }

    pub fn batch_prepare(&mut self) -> Result<(), BackendError> {
        self.batch_prepare_with_cap(MAX_BATCH).map(|_| ())
    }

    pub fn batch_prepare_with_cap(&mut self, req_max_batch: usize) -> Result<usize, BackendError> {
        if !self.kv_batch.is_empty() {
            return Ok(self.batch_cap.max(1));
        }
        let wanted = if req_max_batch == 0 {
            MAX_BATCH
        } else {
            req_max_batch.clamp(1, MAX_BATCH)
        };
        let per_slot_kv_bytes: usize = self
            .layers
            .iter()
            .map(|layer| {
                let hd = self.cfg.layer_head_dim(layer.is_full);
                let nkv = self.cfg.layer_nkv(layer.is_full);
                self.max_seq
                    .saturating_mul(nkv)
                    .saturating_mul(hd)
                    .saturating_mul(4) // K + V BF16 (2 bytes each)
            })
            .fold(0usize, usize::saturating_add);
        let eff_batch = if let Ok((free_bytes, _total_bytes)) = self.nv.drv.mem_get_info() {
            let auto_cap = gemma4_auto_batch_cap(
                req_max_batch,
                MAX_BATCH,
                free_bytes,
                per_slot_kv_bytes,
                GEMMA4_BATCH_KV_HEADROOM_BYTES,
            );
            if auto_cap < wanted {
                eprintln!(
                    "[cocoon-gemma4] Auto-clamped batch cap {wanted} -> {auto_cap} to fit {:.2} GiB free VRAM ({:.2} GiB/slot KV, 2.00 GiB headroom)",
                    free_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
                    per_slot_kv_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
                );
            }
            auto_cap
        } else {
            wanted
        };
        let mut added = 0usize;
        if eff_batch == 1 {
            // Reuse the single-sequence KV buffers directly (`+0.00 GiB` extra VRAM) so long-context
            // single-slot serving (e.g. max_seq=67584 on 141 GiB H200) never allocates a duplicate pool.
            self.kv_batch = self.kv_single.clone();
        } else {
            for layer in &self.layers {
                let hd = self.cfg.layer_head_dim(layer.is_full);
                let nkv = self.cfg.layer_nkv(layer.is_full);
                let slot_bytes = self.max_seq * nkv * hd * 2;
                let total_bytes = eff_batch * slot_bytes;
                let d_k = self.nv.drv.alloc(total_bytes)?;
                let d_v = self.nv.drv.alloc(total_bytes)?;
                self.nv.drv.memset_zero_async(d_k, total_bytes, self.stream)?;
                self.nv.drv.memset_zero_async(d_v, total_bytes, self.stream)?;
                self.owned_ptrs.push(d_k);
                self.owned_ptrs.push(d_v);
                added += total_bytes * 2;
                self.kv_batch.push(Gemma4LayerKv {
                    d_k,
                    d_v,
                    kv_slot_stride: slot_bytes as u64,
                });
            }
        }
        let d_meta = self.nv.drv.alloc(64)?;
        self.nv.drv.memset_zero_async(d_meta, 64, self.stream)?;
        self.owned_ptrs.push(d_meta);
        added += 64;
        self.d_batch_meta = d_meta;
        self.batch_cap = eff_batch;
        self.batch_slot_pos = vec![0; eff_batch];
        self.vram_allocated_bytes += added;
        self.nv.drv.sync_stream(self.stream)?;
        eprintln!(
            "[cocoon-gemma4] Batch pool ready (B=1..={eff_batch}, max_seq={}): +{:.2} GiB VRAM (total {:.2} GiB)",
            self.max_seq,
            added as f64 / (1024.0 * 1024.0 * 1024.0),
            self.vram_allocated_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
        );
        Ok(eff_batch)
    }

    pub fn batch_reset_slot(&mut self, sid: usize) -> Result<(), BackendError> {
        if sid < self.batch_slot_pos.len() {
            self.batch_slot_pos[sid] = 0;
        }
        Ok(())
    }

    pub fn batch_prefill_chunk(
        &mut self,
        sid: usize,
        tokens: &[u32],
        compute_logits: bool,
    ) -> Result<Option<u32>, BackendError> {
        let m = tokens.len();
        debug_assert!((1..=self.prefill_chunk).contains(&m));
        self.nv.set_exec_phase(cocoon_nv::ExecPhase::Prefill);
        self.upload_embeddings(tokens)?;
        let pos_u32 = self.batch_slot_pos[sid] as u32;
        self.nv.drv.upload_into_stream(self.d_pos, &[pos_u32], self.stream)?;

        // Run directly into slot `sid` of `kv_batch` using the identical single-sequence kernel path!
        self.run_forward_body(
            m,
            &self.kv_batch,
            sid,
            self.d_pos,
            false,
            compute_logits,
            true,
        )?;
        self.batch_slot_pos[sid] += m;
        if compute_logits {
            Ok(Some(self.download_argmax(1)?[0]))
        } else {
            Ok(None)
        }
    }

    pub fn batch_prefill_chunk_sampled(
        &mut self,
        sid: usize,
        tokens: &[u32],
        compute_logits: bool,
        spec: SampleSpec,
        step_idx: u64,
    ) -> Result<Option<SampledToken>, BackendError> {
        let greedy = self.batch_prefill_chunk(sid, tokens, compute_logits)?;
        if !compute_logits {
            return Ok(None);
        }
        if !spec.needs_lse() {
            return Ok(greedy.map(SampledToken::greedy_only));
        }
        let mut sampled = self.sampler.sample_batch(
            &self.nv,
            self.stream,
            self.d_logits,
            self.d_am_vals,
            self.d_am_idxs,
            self.cfg.vocab_size,
            &[spec],
            &[step_idx],
        )?;
        Ok(sampled.pop())
    }

    fn batch_step_launch(
        &mut self,
        sids: &[usize],
        tokens: &[u32],
        compute_logits: bool,
    ) -> Result<(), BackendError> {
        let b = sids.len();
        debug_assert!((1..=MAX_BATCH).contains(&b));
        self.nv.set_exec_phase(cocoon_nv::ExecPhase::Decode);
        self.upload_embeddings(tokens)?;
        let mut meta = [0u32; 16];
        for (bi, &sid) in sids.iter().enumerate() {
            meta[bi] = sid as u32;
            meta[8 + bi] = self.batch_slot_pos[sid] as u32;
        }
        self.nv.drv.upload_into_stream(self.d_batch_meta, &meta, self.stream)?;

        if self.use_graphs {
            let slot_g = if compute_logits {
                &mut self.batch_graphs[b]
            } else {
                &mut self.batch_prefill_graphs[b]
            };
            if slot_g.is_none() {
                self.nv.drv.sync_stream(self.stream)?;
                self.nv.drv.begin_capture(self.stream)?;
                let cap = self.run_forward_body(
                    b,
                    &self.kv_batch,
                    0,
                    self.d_batch_meta,
                    true,
                    compute_logits,
                    false,
                );
                let g = self.nv.drv.end_capture(self.stream)?;
                cap?;
                let exec = self.nv.drv.instantiate_graph(g)?;
                self.nv.drv.destroy_graph(g);
                if compute_logits {
                    self.batch_graphs[b] = Some(exec);
                } else {
                    self.batch_prefill_graphs[b] = Some(exec);
                }
            }
            let exec = if compute_logits {
                self.batch_graphs[b].unwrap()
            } else {
                self.batch_prefill_graphs[b].unwrap()
            };
            self.nv.drv.launch_graph(exec, self.stream)?;
        } else {
            self.run_forward_body(
                b,
                &self.kv_batch,
                0,
                self.d_batch_meta,
                true,
                compute_logits,
                false,
            )?;
        }

        for &sid in sids {
            self.batch_slot_pos[sid] += 1;
        }
        Ok(())
    }

    pub fn batch_step(
        &mut self,
        sids: &[usize],
        tokens: &[u32],
        compute_logits: bool,
    ) -> Result<Vec<u32>, BackendError> {
        self.batch_step_launch(sids, tokens, compute_logits)?;
        if compute_logits {
            self.download_argmax(sids.len())
        } else {
            Ok(Vec::new())
        }
    }

    pub fn batch_step_sampled(
        &mut self,
        sids: &[usize],
        tokens: &[u32],
        specs: &[SampleSpec],
        step_idxs: &[u64],
    ) -> Result<Vec<SampledToken>, BackendError> {
        self.batch_step_launch(sids, tokens, true)?;
        if !specs.iter().any(|s| s.needs_lse()) {
            let greedy = self.download_argmax(sids.len())?;
            return Ok(greedy.into_iter().map(SampledToken::greedy_only).collect());
        }
        self.sampler.sample_batch(
            &self.nv,
            self.stream,
            self.d_logits,
            self.d_am_vals,
            self.d_am_idxs,
            self.cfg.vocab_size,
            specs,
            step_idxs,
        )
    }

    pub fn generate_batch(
        &mut self,
        reqs: &[(&[u32], usize, &[u32])],
    ) -> Result<(Vec<BatchGenResult>, f64), BackendError> {
        let n_req = reqs.len();
        if n_req == 0 || n_req > MAX_BATCH {
            return Err(BackendError::Shape(format!(
                "batch size {n_req} must be in 1..={MAX_BATCH}"
            )));
        }
        let eff_cap = self.batch_prepare_with_cap(n_req)?;
        if n_req > eff_cap {
            return Err(BackendError::Shape(format!(
                "batch size {n_req} exceeds VRAM-safe batch cap {eff_cap} (max_seq={})",
                self.max_seq
            )));
        }
        for sid in 0..n_req {
            if reqs[sid].0.is_empty() {
                return Err(BackendError::Shape("empty prompt in batch".into()));
            }
            if reqs[sid].0.len() + reqs[sid].1 + 4 >= self.max_seq {
                return Err(BackendError::Shape(
                    "batch prompt + max_new exceeds max_seq".into(),
                ));
            }
            self.batch_reset_slot(sid)?;
        }
        self.nv.drv.sync_stream(self.stream)?;

        let t_wall = Instant::now();
        let mut results: Vec<BatchGenResult> = (0..n_req)
            .map(|i| BatchGenResult {
                token_ids: Vec::with_capacity(reqs[i].1),
                prefill_ms: 0.0,
                decode_ms: 0.0,
            })
            .collect();
        let mut cur_toks = vec![0u32; n_req];
        let mut done = vec![false; n_req];
        let eos = self.cfg.eos_token_id;
        let pad_eos = self.cfg.pad_eos_token_id;

        let pc = self.prefill_chunk;
        for sid in 0..n_req {
            let prompt = reqs[sid].0;
            let mut off = 0usize;
            let mut first_pred = 0u32;
            while off < prompt.len() {
                let take = pc.min(prompt.len() - off);
                let is_last = off + take == prompt.len();
                if let Some(tok) =
                    self.batch_prefill_chunk(sid, &prompt[off..off + take], is_last)?
                {
                    first_pred = tok;
                }
                off += take;
            }
            results[sid].prefill_ms = t_wall.elapsed().as_secs_f64() * 1000.0;
            if reqs[sid].1 == 0
                || first_pred == eos
                || first_pred == pad_eos
                || reqs[sid].2.contains(&first_pred)
            {
                done[sid] = true;
            } else {
                results[sid].token_ids.push(first_pred);
                cur_toks[sid] = first_pred;
                if results[sid].token_ids.len() >= reqs[sid].1 {
                    done[sid] = true;
                }
            }
        }

        let mut sids = Vec::with_capacity(n_req);
        let mut step_toks = Vec::with_capacity(n_req);
        let t_dec = Instant::now();
        loop {
            sids.clear();
            step_toks.clear();
            for sid in 0..n_req {
                if !done[sid] {
                    sids.push(sid);
                    step_toks.push(cur_toks[sid]);
                }
            }
            if sids.is_empty() {
                break;
            }
            let preds = self.batch_step(&sids, &step_toks, true)?;
            let dec_now = t_dec.elapsed().as_secs_f64() * 1000.0;
            for (bi, &sid) in sids.iter().enumerate() {
                let t = preds[bi];
                if t == eos || t == pad_eos || reqs[sid].2.contains(&t) {
                    done[sid] = true;
                    results[sid].decode_ms = dec_now;
                } else {
                    results[sid].token_ids.push(t);
                    cur_toks[sid] = t;
                    if results[sid].token_ids.len() >= reqs[sid].1 {
                        done[sid] = true;
                        results[sid].decode_ms = dec_now;
                    }
                }
            }
        }
        let dec_end = t_dec.elapsed().as_secs_f64() * 1000.0;
        for r in &mut results {
            if r.decode_ms == 0.0 {
                r.decode_ms = dec_end;
            }
        }
        Ok((results, t_wall.elapsed().as_secs_f64() * 1000.0))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gemma4_auto_batch_cap_fits_pro6000_h200_and_tight_vram() {
        // Gemma-4-31B-IT at max_seq=8192: 50 sliding (16 KV * 256 hd * 4 B) + 10 full (4 KV * 512 hd * 4 B)
        let per_slot_kv = 50 * (8192 * 16 * 256 * 4) + 10 * (8192 * 4 * 512 * 4);
        assert_eq!(per_slot_kv, 7_381_975_040);

        // 96 GiB RTX PRO 6000 WS (~29 GiB free after 65.13 GiB BF16 weights + kv_single)
        let pro6000_free = 29 * 1024 * 1024 * 1024;
        let cap_pro = gemma4_auto_batch_cap(
            8,
            MAX_BATCH,
            pro6000_free,
            per_slot_kv,
            GEMMA4_BATCH_KV_HEADROOM_BYTES,
        );
        assert_eq!(cap_pro, 3);
        assert!(cap_pro * per_slot_kv + GEMMA4_BATCH_KV_HEADROOM_BYTES <= pro6000_free);

        // 141 GiB H200 (~75 GiB free) preserves full B=8 (and req_cap=0 defaults to MAX_BATCH)
        let h200_free = 75 * 1024 * 1024 * 1024;
        assert_eq!(
            gemma4_auto_batch_cap(0, MAX_BATCH, h200_free, per_slot_kv, GEMMA4_BATCH_KV_HEADROOM_BYTES),
            8
        );

        // Tight VRAM (~10 GiB free) falls back cleanly to B=1 (reusing kv_single at +0.00 GiB)
        let tight_free = 10 * 1024 * 1024 * 1024;
        assert_eq!(
            gemma4_auto_batch_cap(8, MAX_BATCH, tight_free, per_slot_kv, GEMMA4_BATCH_KV_HEADROOM_BYTES),
            1
        );

        // Explicit B=1 always succeeds regardless of free VRAM
        assert_eq!(
            gemma4_auto_batch_cap(1, MAX_BATCH, 0, per_slot_kv, GEMMA4_BATCH_KV_HEADROOM_BYTES),
            1
        );
    }
}
