//! Generic HF `config.json` -> `ModelSpec` parser and fail-closed `BlockExecutionPlan` validator.

use crate::blocks::paged_batch::KV_BLOCK_TOKENS;
use crate::blocks::qwen4_exp::Qwen4ExpConfig;
use crate::blocks::{
    LmHeadBlock, MoeBlock, RmsNormBlock, RmsNormKind, RouterActivation, ShortConvBlock,
    TokenEmbeddingBlock,
};
use crate::model_spec::{
    LayerFfnKind, LayerMixerKind, LayerNodeSpec, LoopSchedule, ModelSpec, QuantScheme,
    TemplateFamily, TensorNameMap,
};
use cocoon_core::BackendError;
use cocoon_format::json::{parse_json, JsonValue};
use std::fs;
use std::path::Path;

/// Activation family supported by generic F3 `BlockEngine` dense FFNs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BlockFfnActivation {
    SwiGlu,
    GeGlu,
    SiTuGlu,
    ClampedRelu2,
    Relu2,
}

/// MoE router scoring function supported by `BlockEngine` (`B1` Softmax + `B2` Grouped Sigmoid+Bias).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BlockMoeScoring {
    Softmax,
    Sigmoid,
}

/// Generic configuration parsed from any standard L1 HuggingFace `config.json`.
#[derive(Debug, Clone)]
pub struct BlockModelConfig {
    pub model_type: String,
    pub display_name: String,
    pub quant: QuantScheme,
    pub hidden_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub num_global_key_value_heads: usize,
    pub head_dim: usize,
    pub global_head_dim: usize,
    pub attention_k_eq_v: bool,
    pub use_v_norm: bool,
    pub attn_scale_one: bool,
    pub attn_logit_softcap: f32,
    pub num_kv_shared_layers: usize,
    pub use_double_wide_mlp: bool,
    pub enable_moe_block: bool,
    pub hidden_size_per_layer_input: usize,
    pub vocab_size_per_layer_input: usize,
    pub has_layer_scalar: bool,
    pub q_lora_rank: usize,
    pub kv_lora_rank: usize,
    pub qk_nope_head_dim: usize,
    pub qk_rope_head_dim: usize,
    pub v_head_dim: usize,
    pub mla_rope_interleaved: bool,
    pub mla_use_nope: bool,
    pub mla_use_output_gate: bool,
    pub index_n_heads: usize,
    pub index_head_dim: usize,
    pub index_topk: usize,
    pub index_rope_dim: usize,
    pub index_k_norm_layernorm: bool,
    pub intermediate_size: usize,
    pub ffn_activation: BlockFfnActivation,
    pub ffn_clamp_scale: f32,
    pub situ_beta: f32,
    pub situ_linear_beta: f32,
    pub attn_res_block_size: usize,
    pub kda_use_full_rank_gate: bool,
    pub latent_moe_use_norm: bool,
    pub sliding_window: usize,
    pub linear_num_key_heads: usize,
    pub linear_num_value_heads: usize,
    pub linear_key_head_dim: usize,
    pub linear_value_head_dim: usize,
    pub linear_conv_kernel_dim: usize,
    pub mamba_num_heads: usize,
    pub mamba_head_dim: usize,
    pub ssm_state_size: usize,
    pub mamba_n_groups: usize,
    pub mamba_conv_kernel: usize,
    pub mamba_use_conv_bias: bool,
    pub mamba_dt_min: f32,
    pub mamba_dt_max: f32,
    pub nemotron_naming: bool,
    pub ergo_naming: bool,
    pub is_glm_loop: bool,
    pub loop_prelude_layers: usize,
    pub loop_layers: usize,
    pub loop_cycles: usize,
    pub loop_coda_layers: usize,
    pub loop_swa_window: usize,
    pub indexer_is_full: Vec<bool>,
    pub mrope_section_sum: usize,
    pub global_attention_scale: f32,
    pub moe_is_two_matrix_relu2: bool,
    pub num_householder: usize,
    pub gdp_allow_neg_eigval: bool,
    pub gdp_use_sigmoid_gate: bool,
    pub gdp_decay_lower_bound: f32,
    pub gdp_mamba2_norm: bool,
    pub kda_gate_lower_bound: f32,
    pub postnorm: bool,
    pub layernorm_linear_attention_alpha: f32,
    pub layernorm_linear_attention_beta: f32,
    pub layernorm_full_attention_alpha: f32,
    pub layernorm_full_attention_beta: f32,
    pub layernorm_mlp_alpha: f32,
    pub layernorm_mlp_beta: f32,
    pub qk_norm_per_layer: bool,
    pub num_residuals: usize,
    pub wide_residual_max_forget: f32,
    pub wide_residual_repeat_embed: bool,
    pub shortcut_moe_pos1: bool,
    pub hybrid_layer_pattern: String,
    pub use_nope: bool,
    pub indexer_norm_eps: f32,
    pub megatron_naming: bool,
    pub block_attn_sublayer: Vec<usize>,
    pub block_ffn_sublayer: Vec<Option<usize>>,
    pub layer_ffns: Vec<LayerFfnKind>,
    pub first_k_dense_replace: usize,
    pub num_experts: usize,
    pub num_experts_per_tok: usize,
    pub moe_intermediate_size: usize,
    pub moe_latent_size: usize,
    pub n_shared_experts: usize,
    pub shared_expert_intermediate_size: usize,
    pub norm_topk_prob: bool,
    pub moe_scoring: BlockMoeScoring,
    pub moe_n_group: usize,
    pub moe_topk_group: usize,
    pub moe_routed_scaling_factor: f32,
    pub moe_router_bias_on_logits: bool,
    pub vocab_size: usize,
    pub padded_vocab_size: usize,
    pub rms_norm_eps: f32,
    pub post_norm_eps: f32,
    pub rope_theta: f64,
    pub global_rope_theta: f64,
    pub layer_rope_theta: Vec<f64>,
    pub partial_rotary_factor: f64,
    pub global_partial_rotary_factor: f64,
    pub rope_type: String,
    pub global_rope_type: String,
    pub rope_scaling_factor: f64,
    pub rope_original_max_position_embeddings: usize,
    pub rope_beta_fast: f64,
    pub rope_beta_slow: f64,
    pub rope_mscale: f64,
    pub rope_mscale_all_dim: f64,
    pub rope_attention_factor: Option<f64>,
    pub rope_low_freq_factor: f64,
    pub rope_high_freq_factor: f64,
    pub has_mrope_section: bool,
    pub norm_kind: RmsNormKind,
    pub final_norm_kind: RmsNormKind,
    pub embed_norm: bool,
    pub sandwich_norms: bool,
    pub qk_norm_weightless: bool,
    pub qk_scale_factor: f32,
    pub embed_scale: f32,
    pub output_multiplier: f32,
    pub final_logit_softcap: f32,
    pub tie_word_embeddings: bool,
    pub eos_token_id: u32,
    pub pad_eos_token_id: u32,
    pub extra_eos_token_id: Option<u32>,
    pub layer_mixers: Vec<LayerMixerKind>,
    pub layer_prefix_fmt: String,
    pub embed_tensor: String,
    pub final_norm_tensor: String,
    pub lm_head_tensor: String,
}

impl BlockModelConfig {
    /// Fail-closed check whether `dir` is an L1 `BlockEngine`-compatible model directory
    /// (supports standard HF `config.json` AND Mistral native `params.json`).
    pub fn is_block_spec_dir(dir: &Path) -> bool {
        let Ok(cfg) = Self::from_dir(dir) else {
            return false;
        };
        let spec = cfg.to_model_spec();
        BlockExecutionPlan::from_spec(&spec, &cfg).is_ok()
            && super::gpu::BlockEngine::validate_gpu_support(&cfg, &spec).is_ok()
    }

    /// True when this config is a text-only GLM-5.4 Loop Transformer whose `mrope_section`
    /// collapses to 1D token positions `(p, p, p)` with `2 * sum(mrope_section) == qk_rope_head_dim`
    /// (verified against upstream `GlmLoopTextMRoPE` and `proofs/block_engine_b6c_loop_glm54_safety.lean`).
    #[inline]
    pub fn is_text_only_glm_mrope(&self) -> bool {
        self.is_glm_loop
            && self.has_mla()
            && self.mrope_section_sum > 0
            && self.mrope_section_sum * 2 == self.qk_rope_head_dim
            && !self.rope_type.trim().eq_ignore_ascii_case("mrope")
    }

    /// Total effective layer slots executed per forward pass (`P + K * L + C` for GLM-5.4 Loop,
    /// `num_hidden_layers` otherwise).
    #[inline]
    pub fn effective_layers(&self) -> usize {
        if self.is_glm_loop && self.loop_cycles >= 2 && self.loop_layers > 0 {
            self.loop_prelude_layers
                + self.loop_cycles * self.loop_layers
                + self.loop_coda_layers
        } else {
            self.num_hidden_layers
        }
    }

    /// Fail-closed validation that this config uses a RoPE scaling mode implemented by GPU `BlockEngine`.
    /// Supported: `default`, `linear`, `yarn`, `llama3`, `proportional` (plus text-only GLM-5.4 Loop
    /// 1D-equivalent `mrope_section` where `2 * sum(mrope_section) == qk_rope_head_dim`).
    /// Fails closed on multimodal `mrope` (`mrope_section`), unknown `rope_type`, or invalid factor `<= 0`.
    pub fn validate_gpu_rope(&self) -> Result<(), BackendError> {
        let rt = self.rope_type.trim().to_ascii_lowercase();
        if (self.has_mrope_section && !self.is_text_only_glm_mrope()) || rt == "mrope" {
            return Err(BackendError::Shape(
                "BlockEngine GPU does not support multimodal 3D mRoPE (rope_type='mrope' / mrope_section present); failing closed"
                    .into(),
            ));
        }
        if !matches!(
            rt.as_str(),
            "" | "default" | "linear" | "yarn" | "llama3" | "proportional"
        ) {
            return Err(BackendError::Shape(format!(
                "BlockEngine GPU does not support unknown RoPE scaling rope_type='{rt}' (supported: default, linear, yarn, llama3, proportional); failing closed"
            )));
        }
        if !self.rope_scaling_factor.is_finite() || self.rope_scaling_factor <= 0.0 {
            return Err(BackendError::Shape(format!(
                "BlockEngine GPU requires positive finite rope_scaling factor, got {}",
                self.rope_scaling_factor
            )));
        }
        if !self.rope_theta.is_finite() || self.rope_theta <= 0.0 {
            return Err(BackendError::Shape(format!(
                "BlockEngine GPU requires positive finite rope_theta, got {}",
                self.rope_theta
            )));
        }
        if rt == "default" && (self.rope_scaling_factor - 1.0).abs() > 1e-6 {
            return Err(BackendError::Shape(format!(
                "BlockEngine GPU default RoPE requires factor=1.0, got {} (set rope_type='linear'|'yarn'|'llama3'|'proportional' explicitly)",
                self.rope_scaling_factor
            )));
        }
        Ok(())
    }

    /// Compute exact `(inv_freq[half_rot], attention_scale)` matching HuggingFace `transformers`
    /// RoPE implementations for `default`, `linear`, `yarn`, `llama3`, and `proportional`.
    pub fn compute_rope_inv_freq_and_scale(&self) -> Result<(Vec<f64>, f64), BackendError> {
        let rot_d = ((((self.head_dim as f64) * self.partial_rotary_factor) as usize) & !1).max(2);
        self.compute_rope_inv_freq_for_dim_ex(rot_d, self.head_dim, self.rope_theta, &self.rope_type)
    }

    /// Compute RoPE `(cos, sin, half_rot)` for a layer (`is_full`: global vs local/sliding RoPE).
    pub fn compute_layer_rope_tables(
        &self,
        is_full: bool,
        max_seq: usize,
    ) -> Result<(Vec<f32>, Vec<f32>, usize), BackendError> {
        let (hd, pf, theta, rtype) = if is_full {
            (
                self.global_head_dim,
                self.global_partial_rotary_factor,
                self.global_rope_theta,
                self.global_rope_type.as_str(),
            )
        } else {
            (
                self.head_dim,
                self.partial_rotary_factor,
                self.rope_theta,
                self.rope_type.as_str(),
            )
        };
        let rot_d = ((((hd as f64) * pf) as usize) & !1).max(2).min(hd);
        let (inv_freq, scale) = self.compute_rope_inv_freq_for_dim_ex(rot_d, hd, theta, rtype)?;
        let half_rot = inv_freq.len().max(1);
        let mut h_cos = vec![0.0f32; max_seq * half_rot];
        let mut h_sin = vec![0.0f32; max_seq * half_rot];
        for p in 0..max_seq {
            for (i, &freq) in inv_freq.iter().enumerate() {
                let ang = (p as f64) * freq;
                h_cos[p * half_rot + i] = (ang.cos() * scale) as f32;
                h_sin[p * half_rot + i] = (ang.sin() * scale) as f32;
            }
        }
        Ok((h_cos, h_sin, half_rot))
    }

    /// Compute exact `(inv_freq[half_rot], cos_sin_scale)` for an explicit rotary dimension `rot_d`
    /// (used by both GQA `rot_d = head_dim * partial_rotary_factor` and MLA `rot_d = qk_rope_head_dim`).
    pub fn compute_rope_inv_freq_for_dim(
        &self,
        rot_d: usize,
        full_dim: usize,
    ) -> Result<(Vec<f64>, f64), BackendError> {
        self.compute_rope_inv_freq_for_dim_ex(rot_d, full_dim, self.rope_theta, &self.rope_type)
    }

    pub fn compute_rope_inv_freq_for_dim_ex(
        &self,
        rot_d: usize,
        full_dim: usize,
        theta: f64,
        rope_type_str: &str,
    ) -> Result<(Vec<f64>, f64), BackendError> {
        self.validate_gpu_rope()?;
        let rot_d = (rot_d & !1).max(2);
        let half_rot = rot_d / 2;
        let factor = self.rope_scaling_factor;
        let rt = rope_type_str.trim().to_ascii_lowercase();
        let mut inv_freq = Vec::with_capacity(half_rot);

        match rt.as_str() {
            "" | "default" => {
                for i in 0..half_rot {
                    inv_freq.push(1.0 / theta.powf((2 * i) as f64 / (rot_d as f64)));
                }
                Ok((inv_freq, 1.0))
            }
            "linear" => {
                for i in 0..half_rot {
                    let base = 1.0 / theta.powf((2 * i) as f64 / (rot_d as f64));
                    inv_freq.push(base / factor);
                }
                Ok((inv_freq, 1.0))
            }
            "proportional" => {
                let denom = (full_dim.max(rot_d)) as f64;
                for i in 0..half_rot {
                    let base = 1.0 / theta.powf((2 * i) as f64 / denom);
                    inv_freq.push(base / factor);
                }
                Ok((inv_freq, 1.0))
            }
            "llama3" => {
                let orig_ctx = self.rope_original_max_position_embeddings.max(1) as f64;
                let low_f = self.rope_low_freq_factor.max(1e-6);
                let high_f = self.rope_high_freq_factor.max(low_f + 1e-6);
                let low_wl = orig_ctx / low_f;
                let high_wl = orig_ctx / high_f;
                let two_pi = 2.0 * std::f64::consts::PI;
                for i in 0..half_rot {
                    let base = 1.0 / theta.powf((2 * i) as f64 / (rot_d as f64));
                    let wavelen = two_pi / base;
                    let freq = if wavelen < high_wl {
                        base
                    } else if wavelen > low_wl {
                        base / factor
                    } else {
                        let smooth = (orig_ctx / wavelen - low_f) / (high_f - low_f);
                        (1.0 - smooth) * (base / factor) + smooth * base
                    };
                    inv_freq.push(freq);
                }
                Ok((inv_freq, 1.0))
            }
            "yarn" => {
                let orig_ctx = self.rope_original_max_position_embeddings.max(1) as f64;
                let dim_f = rot_d as f64;
                let find_corr_dim = |num_rot: f64| -> f64 {
                    (dim_f * (orig_ctx / (num_rot * 2.0 * std::f64::consts::PI)).ln())
                        / (2.0 * theta.ln())
                };
                let low = find_corr_dim(self.rope_beta_fast).floor().max(0.0);
                let high = find_corr_dim(self.rope_beta_slow)
                    .ceil()
                    .min((half_rot.saturating_sub(1)) as f64);
                let span = if (high - low).abs() < 1e-6 { 1e-3 } else { high - low };
                for i in 0..half_rot {
                    let base = 1.0 / theta.powf((2 * i) as f64 / dim_f);
                    let linear = ((i as f64) - low) / span;
                    let ramp = linear.clamp(0.0, 1.0);
                    let interp = base / factor;
                    let extrap = base;
                    inv_freq.push(interp * ramp + extrap * (1.0 - ramp));
                }
                let get_mscale = |s: f64, mscale: f64| -> f64 {
                    if s <= 1.0 {
                        1.0
                    } else {
                        0.1 * mscale * s.ln() + 1.0
                    }
                };
                let attn_scale = if let Some(af) = self.rope_attention_factor {
                    af
                } else if self.rope_mscale_all_dim > 0.0 {
                    get_mscale(factor, self.rope_mscale)
                        / get_mscale(factor, self.rope_mscale_all_dim)
                } else {
                    get_mscale(factor, self.rope_mscale)
                };
                Ok((inv_freq, attn_scale))
            }
            _ => unreachable!("validated by validate_gpu_rope"),
        }
    }

    /// Compute exact MLA RoPE `(cos, sin)` tables over `qk_rope_head_dim` AND exact YaRN-adjusted
    /// `softmax_scale = (1 / sqrt(d_nope + d_rope)) * yarn_get_mscale(factor, mscale_all_dim)^2`.
    pub fn compute_mla_rope_cos_sin_and_scale(
        &self,
        max_seq: usize,
    ) -> Result<(Vec<f32>, Vec<f32>, f32), BackendError> {
        let d_rope = self.qk_rope_head_dim;
        if d_rope == 0 || !d_rope.is_multiple_of(2) {
            return Err(BackendError::Shape(format!(
                "BlockEngine MLA requires even qk_rope_head_dim > 0, got {d_rope}"
            )));
        }
        let (inv_freq, cos_sin_scale) = self.compute_rope_inv_freq_for_dim(d_rope, d_rope)?;
        let half_rot = inv_freq.len();
        let mut h_cos = vec![0.0f32; max_seq * half_rot];
        let mut h_sin = vec![0.0f32; max_seq * half_rot];
        for p in 0..max_seq {
            for (i, &freq) in inv_freq.iter().enumerate() {
                let ang = (p as f64) * freq;
                h_cos[p * half_rot + i] = (ang.cos() * cos_sin_scale) as f32;
                h_sin[p * half_rot + i] = (ang.sin() * cos_sin_scale) as f32;
            }
        }
        let q_head_dim = (self.qk_nope_head_dim + self.qk_rope_head_dim).max(1) as f64;
        let mut softmax_scale = (self.qk_scale_factor as f64) / q_head_dim.sqrt();
        if self.rope_type.eq_ignore_ascii_case("yarn")
            && self.rope_scaling_factor > 1.0
            && self.rope_mscale_all_dim > 0.0
        {
            let m = 0.1 * self.rope_mscale_all_dim * self.rope_scaling_factor.ln() + 1.0;
            softmax_scale *= m * m;
        }
        Ok((h_cos, h_sin, softmax_scale as f32))
    }
    pub fn from_dir(dir: &Path) -> Result<Self, BackendError> {
        let cfg_path = dir.join("config.json");
        if cfg_path.is_file() {
            let txt = fs::read_to_string(&cfg_path)
                .map_err(|e| BackendError::Device(format!("BlockEngine read config.json: {e}")))?;
            let root = parse_json(&txt)
                .map_err(|e| BackendError::Shape(format!("BlockEngine parse config.json: {e}")))?;
            let quant = detect_quant_from_dir(dir, &root);
            return Self::from_json_str(&txt, quant);
        }
        let params_path = dir.join("params.json");
        if params_path.is_file() {
            let txt = fs::read_to_string(&params_path)
                .map_err(|e| BackendError::Device(format!("BlockEngine read params.json: {e}")))?;
            let root = parse_json(&txt)
                .map_err(|e| BackendError::Shape(format!("BlockEngine parse params.json: {e}")))?;
            let quant = detect_quant_from_dir(dir, &root);
            return Self::from_params_json_str(&txt, quant);
        }
        Err(BackendError::Device(format!(
            "BlockEngine missing config.json or params.json in {}",
            dir.display()
        )))
    }

    /// Parse Mistral native `params.json` (e.g., Mistral 5 `"NemoChonk"` `NemoChonk-Nano-95B-A7B` /
    /// `NemoChonk-Flash-422B-A24B` alongside `tekken.json` and `consolidated-*.safetensors`)
    /// directly into `BlockModelConfig` without requiring HF `config.json` conversion.
    pub fn from_params_json_str(params_txt: &str, quant: QuantScheme) -> Result<Self, BackendError> {
        let root = parse_json(params_txt)
            .map_err(|e| BackendError::Shape(format!("BlockEngine parse params.json: {e}")))?;
        let get_u = |obj: &JsonValue, keys: &[&str]| -> Option<usize> {
            for k in keys {
                if let Some(v) = obj.get(k).and_then(|x| x.as_u64()) {
                    return Some(v as usize);
                }
            }
            None
        };
        let get_f = |obj: &JsonValue, keys: &[&str]| -> Option<f64> {
            for k in keys {
                if let Some(v) = obj.get(k).and_then(|x| x.as_f64()) {
                    return Some(v);
                }
            }
            None
        };
        let hidden_size = get_u(&root, &["dim", "hidden_size"])
            .filter(|&x| x > 0)
            .ok_or_else(|| BackendError::Shape("params.json missing required 'dim'".into()))?;
        let hybrid_pattern = root
            .get("hybrid_layer_pattern")
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .trim()
            .to_string();
        let num_hidden_layers = get_u(&root, &["n_layers", "num_hidden_layers"])
            .or_else(|| if hybrid_pattern.is_empty() { None } else { Some(hybrid_pattern.len()) })
            .filter(|&x| x > 0)
            .ok_or_else(|| BackendError::Shape("params.json missing required 'n_layers'".into()))?;
        let num_attention_heads = get_u(&root, &["n_heads", "num_attention_heads"])
            .filter(|&x| x > 0)
            .ok_or_else(|| BackendError::Shape("params.json missing required 'n_heads'".into()))?;
        let num_key_value_heads = get_u(&root, &["n_kv_heads", "num_key_value_heads"])
            .unwrap_or(num_attention_heads)
            .max(1);
        let head_dim = get_u(&root, &["head_dim"])
            .unwrap_or_else(|| (hidden_size / num_attention_heads).max(1));
        let vocab_size = get_u(&root, &["vocab_size"])
            .filter(|&x| x > 0)
            .ok_or_else(|| BackendError::Shape("params.json missing required 'vocab_size'".into()))?;
        let intermediate_size = get_u(&root, &["hidden_dim", "intermediate_size"])
            .unwrap_or(hidden_size * 4);
        let rms_norm_eps = get_f(&root, &["norm_eps", "rms_norm_eps"]).unwrap_or(1e-5);
        let rope_theta = get_f(&root, &["rope_theta"]).unwrap_or(10_000.0);
        let max_pos = get_u(&root, &["max_seq_len", "max_position_embeddings"]).unwrap_or(8192);
        let sliding_window = get_u(&root, &["sliding_window"]).unwrap_or(0);
        let wide_res_obj = root
            .get("residual")
            .and_then(|r| r.get("wide_residual"))
            .or_else(|| root.get("wide_residual"));
        let num_residuals = wide_res_obj
            .and_then(|w| get_u(w, &["num_residuals"]))
            .or_else(|| get_u(&root, &["num_residuals", "wide_residual_streams"]))
            .unwrap_or(1);
        let wide_res_max_forget = wide_res_obj
            .and_then(|w| w.get("retention"))
            .and_then(|ret| get_f(ret, &["max_forget"]))
            .or_else(|| get_f(&root, &["wide_residual_max_forget"]))
            .unwrap_or(0.1);
        let layer_naming = root
            .get("layer_naming_convention")
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .trim()
            .to_ascii_lowercase();
        let megatron_naming = layer_naming == "megatron";
        let moe = root.get("moe");
        let shortcut_moe_pos1 = moe
            .and_then(|m| m.get("shortcut_moe_pos1").and_then(|v| v.as_bool()))
            .or_else(|| root.get("shortcut_moe_pos1").and_then(|v| v.as_bool()))
            .unwrap_or(false);
        let model_type = root
            .get("model_type")
            .and_then(|v| v.as_str())
            .unwrap_or(if megatron_naming || !hybrid_pattern.is_empty() || num_residuals > 1 {
                "nemochonk"
            } else {
                "mistral"
            });
        let num_experts = moe
            .and_then(|m| get_u(m, &["num_experts", "n_routed_experts"]))
            .or_else(|| get_u(&root, &["num_experts", "n_routed_experts"]))
            .unwrap_or(0);
        let top_k = moe
            .and_then(|m| get_u(m, &["num_experts_per_tok", "top_k"]))
            .or_else(|| get_u(&root, &["num_experts_per_tok", "top_k"]))
            .unwrap_or(if num_experts > 0 { 2 } else { 0 });
        let moe_inter = moe
            .and_then(|m| get_u(m, &["moe_intermediate_size", "expert_hidden_dim", "hidden_dim"]))
            .or_else(|| get_u(&root, &["moe_intermediate_size", "expert_hidden_dim"]))
            .unwrap_or(intermediate_size);
        let moe_latent_size = moe
            .and_then(|m| get_u(m, &["expert_latent_dim", "moe_latent_size"]))
            .or_else(|| get_u(&root, &["moe_latent_size"]))
            .unwrap_or(0);
        let shared_inter = moe
            .and_then(|m| get_u(m, &["shared_expert_intermediate_size", "shared_hidden_dim"]))
            .or_else(|| get_u(&root, &["shared_expert_intermediate_size"]))
            .unwrap_or(0);
        let n_shared = moe
            .and_then(|m| get_u(m, &["n_shared_experts", "num_shared_experts"]))
            .or_else(|| get_u(&root, &["n_shared_experts"]))
            .unwrap_or(0);
        let routed_scale = moe
            .and_then(|m| get_f(m, &["routed_scale", "routed_scaling_factor"]))
            .or_else(|| get_f(&root, &["routed_scaling_factor"]))
            .unwrap_or(1.0);
        let moe_n_group = moe
            .and_then(|m| get_u(m, &["num_expert_groups", "n_group"]))
            .unwrap_or(1);
        let moe_topk_group = moe
            .and_then(|m| get_u(m, &["num_expert_groups_per_tok", "topk_group"]))
            .unwrap_or(moe_n_group);
        let bias_space = moe
            .and_then(|m| m.get("router_bias_space").and_then(|v| v.as_str()))
            .unwrap_or("score");
        let bias_on_logits = bias_space.eq_ignore_ascii_case("logit");
        let gdp = root.get("delta_product").or_else(|| root.get("gdp"));
        let num_householder = gdp
            .and_then(|g| get_u(g, &["num_householder"]))
            .or_else(|| get_u(&root, &["num_householder"]))
            .unwrap_or(if hybrid_pattern.contains('M') { 3 } else { 0 });
        let gdp_heads = gdp
            .and_then(|g| get_u(g, &["n_v_heads", "n_qk_heads", "n_heads", "num_heads", "linear_num_value_heads"]))
            .or_else(|| get_u(&root, &["linear_num_value_heads", "gdp_n_heads"]))
            .unwrap_or(num_attention_heads);
        let gdp_dk = gdp
            .and_then(|g| get_u(g, &["qk_head_dim", "key_head_dim", "linear_key_head_dim"]))
            .or_else(|| get_u(&root, &["linear_key_head_dim", "gdp_qk_head_dim"]))
            .unwrap_or(head_dim.min(128));
        let gdp_dv = gdp
            .and_then(|g| get_u(g, &["v_head_dim", "value_head_dim", "linear_value_head_dim"]))
            .or_else(|| get_u(&root, &["linear_value_head_dim", "gdp_v_head_dim"]))
            .unwrap_or(gdp_dk);
        let gdp_conv_k = gdp
            .and_then(|g| get_u(g, &["conv_kernel_size", "d_conv"]))
            .or_else(|| get_u(&root, &["linear_conv_kernel_dim"]))
            .unwrap_or(4);
        let gdp_mamba2 = gdp
            .and_then(|g| g.get("output_gate").and_then(|v| v.as_str()))
            .map(|s| s.eq_ignore_ascii_case("mamba2"))
            .unwrap_or(false);
        let gdp_decay_lb = gdp
            .and_then(|g| g.get("decay"))
            .and_then(|dec| get_f(dec, &["lower_bound"]))
            .or_else(|| gdp.and_then(|g| get_f(g, &["decay_lower_bound"])))
            .unwrap_or(-1.0e30);
        let gdp_neg = gdp
            .and_then(|g| g.get("allow_neg_eigval").and_then(|v| v.as_bool()))
            .or_else(|| root.get("gdp_allow_neg_eigval").and_then(|v| v.as_bool()))
            .unwrap_or(!megatron_naming);
        let sa = root
            .get("dsa")
            .or_else(|| root.get("sparse_attention"))
            .or_else(|| root.get("indexer"));
        let idx_h = sa
            .and_then(|s| get_u(s, &["index_n_heads", "indexer_n_heads", "n_heads"]))
            .or_else(|| get_u(&root, &["index_n_heads", "indexer_n_heads"]))
            .unwrap_or(0);
        let idx_d = sa
            .and_then(|s| get_u(s, &["index_head_dim", "indexer_head_dim", "head_dim"]))
            .or_else(|| get_u(&root, &["index_head_dim", "indexer_head_dim"]))
            .unwrap_or(0);
        let idx_k = sa
            .and_then(|s| get_u(s, &["index_topk", "top_k", "topk"]))
            .or_else(|| get_u(&root, &["index_topk"]))
            .unwrap_or(0);
        let idx_norm_eps = sa
            .and_then(|s| get_f(s, &["norm_eps", "indexer_norm_eps"]))
            .unwrap_or(1e-6);
        let use_nope = root
            .get("nope")
            .and_then(|v| v.as_str())
            .map(|s| s.eq_ignore_ascii_case("nope"))
            .unwrap_or(false);
        let tie_emb = root
            .get("tied_embeddings")
            .or_else(|| root.get("tie_word_embeddings"))
            .and_then(|v| v.as_bool())
            .unwrap_or(false);
        let ffn_type_raw = root.get("ffn_type").and_then(|v| v.as_str());
        let act = match ffn_type_raw {
            Some(s) if s.eq_ignore_ascii_case("squared_relu") => "clamped_relu2",
            _ => root.get("hidden_act").and_then(|v| v.as_str()).unwrap_or("silu"),
        };
        let clamp_scale = get_f(&root, &["squared_relu_tanh_clamp_scale", "activation_tanh_clamp_scale"])
            .unwrap_or(if act == "clamped_relu2" { 16.0 } else { 0.0 });
        let renorm_str = moe
            .and_then(|m| m.get("renorm_strategy").and_then(|v| v.as_str()));
        let scoring = match renorm_str {
            Some(s) if s.eq_ignore_ascii_case("NORMALIZED_SIGMOID") => "sigmoid",
            _ => moe
                .and_then(|m| m.get("scoring_func").and_then(|v| v.as_str()))
                .or_else(|| root.get("scoring_func").and_then(|v| v.as_str()))
                .unwrap_or("softmax"),
        };

        let mut fields = vec![
            format!("\"model_type\": \"{model_type}\""),
            format!("\"hidden_size\": {hidden_size}"),
            format!("\"num_hidden_layers\": {num_hidden_layers}"),
            format!("\"num_attention_heads\": {num_attention_heads}"),
            format!("\"num_key_value_heads\": {num_key_value_heads}"),
            format!("\"head_dim\": {head_dim}"),
            format!("\"intermediate_size\": {intermediate_size}"),
            format!("\"vocab_size\": {vocab_size}"),
            format!("\"rms_norm_eps\": {rms_norm_eps}"),
            format!("\"rope_theta\": {rope_theta}"),
            format!("\"max_position_embeddings\": {max_pos}"),
            format!("\"hidden_act\": \"{act}\""),
            format!("\"activation_tanh_clamp_scale\": {clamp_scale}"),
            format!("\"tie_word_embeddings\": {tie_emb}"),
            format!("\"num_residuals\": {num_residuals}"),
            format!("\"wide_residual_max_forget\": {wide_res_max_forget}"),
            format!("\"wide_residual_repeat_embed\": {megatron_naming}"),
            format!("\"megatron_naming\": {megatron_naming}"),
            format!("\"use_nope\": {use_nope}"),
            format!("\"indexer_norm_eps\": {idx_norm_eps}"),
            format!("\"shortcut_moe_pos1\": {shortcut_moe_pos1}"),
            format!("\"linear_num_key_heads\": {gdp_heads}"),
            format!("\"linear_num_value_heads\": {gdp_heads}"),
            format!("\"linear_key_head_dim\": {gdp_dk}"),
            format!("\"linear_value_head_dim\": {gdp_dv}"),
            format!("\"linear_conv_kernel_dim\": {gdp_conv_k}"),
            format!("\"gdp_allow_neg_eigval\": {gdp_neg}"),
            format!("\"gdp_mamba2_norm\": {gdp_mamba2}"),
            format!("\"gdp_decay_lower_bound\": {gdp_decay_lb}"),
        ];
        if !hybrid_pattern.is_empty() {
            fields.push(format!("\"hybrid_layer_pattern\": \"{hybrid_pattern}\""));
        } else if let Some(lt_arr) = root.get("layer_types").and_then(|v| v.as_arr()) {
            let items: Vec<String> = lt_arr
                .iter()
                .filter_map(|x| x.as_str().map(|s| format!("\"{s}\"")))
                .collect();
            if !items.is_empty() {
                fields.push(format!("\"layer_types\": [{}]", items.join(", ")));
            }
        }
        if num_householder > 0 {
            fields.push(format!("\"num_householder\": {num_householder}"));
        }
        if sliding_window > 0 {
            fields.push(format!("\"sliding_window\": {sliding_window}"));
        }
        if num_experts > 0 {
            fields.push(format!("\"num_experts\": {num_experts}"));
            fields.push(format!("\"num_experts_per_tok\": {top_k}"));
            fields.push(format!("\"moe_intermediate_size\": {moe_inter}"));
            fields.push(format!("\"moe_latent_size\": {moe_latent_size}"));
            fields.push(format!("\"scoring_func\": \"{scoring}\""));
            fields.push(format!("\"routed_scaling_factor\": {routed_scale}"));
            fields.push(format!("\"n_group\": {moe_n_group}"));
            fields.push(format!("\"topk_group\": {moe_topk_group}"));
            fields.push(format!("\"moe_router_bias_on_logits\": {bias_on_logits}"));
            if shared_inter > 0 {
                fields.push(format!("\"shared_expert_intermediate_size\": {shared_inter}"));
            } else if n_shared > 0 {
                fields.push(format!("\"n_shared_experts\": {n_shared}"));
            }
        }
        if idx_h > 0 || idx_d > 0 || idx_k > 0 {
            fields.push(format!("\"index_n_heads\": {idx_h}"));
            fields.push(format!("\"index_head_dim\": {idx_d}"));
            fields.push(format!("\"index_topk\": {idx_k}"));
        }
        let synth_json = format!("{{\n  {}\n}}\n", fields.join(",\n  "));
        Self::from_json_str(&synth_json, quant)
    }

    pub fn from_json_str(cfg_txt: &str, quant: QuantScheme) -> Result<Self, BackendError> {
        if !matches!(
            quant,
            QuantScheme::Bf16
                | QuantScheme::Fp8Block128
                | QuantScheme::NvFp4Group16
                | QuantScheme::MxFp4
                | QuantScheme::MxFp8
        ) {
            return Err(BackendError::Shape(format!(
                "BlockEngine unsupported quant scheme: {quant:?}"
            )));
        }
        let root = parse_json(cfg_txt)
            .map_err(|e| BackendError::Shape(format!("BlockEngine parse config.json: {e}")))?;
        let is_llm_config_wrap = root.get("text_config").is_none() && root.get("llm_config").is_some();
        let tc = root
            .get("text_config")
            .or_else(|| root.get("llm_config"))
            .unwrap_or(&root);

        let req_u = |k: &str| -> Result<usize, BackendError> {
            tc.get(k)
                .and_then(|v| v.as_u64())
                .map(|x| x as usize)
                .filter(|&x| x > 0)
                .ok_or_else(|| BackendError::Shape(format!("BlockEngine missing required dim '{k}'")))
        };
        let opt_u = |k: &str, def: usize| -> usize {
            tc.get(k)
                .and_then(|v| v.as_u64())
                .map(|x| x as usize)
                .unwrap_or(def)
        };
        let opt_f = |k: &str, def: f64| -> f64 {
            tc.get(k).and_then(|v| v.as_f64()).unwrap_or(def)
        };

        let hidden_size = req_u("hidden_size")?;
        let num_hidden_layers = match tc.get("num_hidden_layers").and_then(|v| v.as_u64()) {
            Some(n) if n > 0 => n as usize,
            _ => {
                if let Some(arr) = tc.get("layers_block_type").and_then(|v| v.as_arr()) {
                    if !arr.is_empty() {
                        arr.len()
                    } else {
                        return Err(BackendError::Shape(
                            "BlockEngine config.json missing positive 'num_hidden_layers'".into(),
                        ));
                    }
                } else {
                    return Err(BackendError::Shape(
                        "BlockEngine config.json missing positive 'num_hidden_layers'".into(),
                    ));
                }
            }
        };
        let num_attention_heads = req_u("num_attention_heads")?;
        let vocab_size = req_u("vocab_size")?;
        let num_key_value_heads = opt_u("num_key_value_heads", num_attention_heads).max(1);
        if num_attention_heads % num_key_value_heads != 0 {
            return Err(BackendError::Shape(format!(
                "BlockEngine num_attention_heads ({num_attention_heads}) not divisible by num_key_value_heads ({num_key_value_heads})"
            )));
        }
        let head_dim = opt_u("head_dim", hidden_size / num_attention_heads).max(1);
        let num_global_key_value_heads = opt_u("num_global_key_value_heads", num_key_value_heads).max(1);
        if num_attention_heads % num_global_key_value_heads != 0 {
            return Err(BackendError::Shape(format!(
                "BlockEngine num_attention_heads ({num_attention_heads}) not divisible by num_global_key_value_heads ({num_global_key_value_heads})"
            )));
        }

        let model_type = tc
            .get("model_type")
            .or_else(|| root.get("model_type"))
            .and_then(|v| v.as_str())
            .unwrap_or("generic_block")
            .to_string();

        // Fail-closed on DeepSeek-V4.1 Engram / CSA-2 bespoke features (served by DeepSeekV41 engine).
        let mt_lc = model_type.to_ascii_lowercase();
        let is_gemma4 = mt_lc == "gemma4" || mt_lc == "gemma4_text";
        let is_nemotron_h = mt_lc == "nemotron_h" || mt_lc == "nemotron_h_omni";
        let is_ergo = mt_lc == "ergo";
        let loop_prelude_layers = opt_u("loop_prelude_layers", 0);
        let loop_layers = opt_u("loop_layers", 0);
        let loop_cycles = opt_u("loop_cycles", 1);
        let loop_coda_layers = opt_u("loop_coda_layers", 0);
        let loop_swa_window = opt_u("loop_swa_window", 0);
        let is_glm_loop = mt_lc == "glm_loop" || mt_lc == "glm_loop_text" || loop_cycles >= 2;
        let indexer_is_full: Vec<bool> = if let Some(arr) = tc.get("indexer_types").and_then(|v| v.as_arr()) {
            let mut out = Vec::with_capacity(arr.len());
            for (idx, item) in arr.iter().enumerate() {
                match item.as_str().map(|s| s.trim().to_ascii_lowercase()).as_deref() {
                    Some("full") => out.push(true),
                    Some("shared") => out.push(false),
                    other => {
                        return Err(BackendError::Shape(format!(
                            "BlockEngine unsupported indexer_types[{idx}]={other:?} (supported: full, shared)"
                        )));
                    }
                }
            }
            out
        } else {
            Vec::new()
        };
        let ergo_naming = is_ergo;
        let global_attention_scale = opt_f("global_attention_scale", 1.0).max(0.0).sqrt() as f32;
        let attention_k_eq_v = tc
            .get("attention_k_eq_v")
            .and_then(|v| v.as_bool())
            .unwrap_or(false);
        let use_v_norm = tc
            .get("use_v_norm")
            .and_then(|v| v.as_bool())
            .unwrap_or(is_gemma4);
        let attn_scale_one = tc
            .get("attn_scale_one")
            .and_then(|v| v.as_bool())
            .unwrap_or(is_gemma4);
        let attn_logit_softcap = opt_f("attn_logit_softcapping", 0.0) as f32;
        let num_kv_shared_layers = opt_u("num_kv_shared_layers", 0);
        let use_double_wide_mlp = tc
            .get("use_double_wide_mlp")
            .and_then(|v| v.as_bool())
            .unwrap_or(false);
        let enable_moe_block = tc
            .get("enable_moe_block")
            .and_then(|v| v.as_bool())
            .unwrap_or(false);
        let hidden_size_per_layer_input = opt_u("hidden_size_per_layer_input", 0);
        let vocab_size_per_layer_input = opt_u("vocab_size_per_layer_input", vocab_size).max(1);
        let has_layer_scalar = tc
            .get("has_layer_scalar")
            .and_then(|v| v.as_bool())
            .unwrap_or(is_gemma4);
        if mt_lc.contains("deepseek_v4") || mt_lc.contains("deepseekv4") || mt_lc.contains("dsv4") {
            return Err(BackendError::Shape(format!(
                "BlockEngine defers DeepSeek-V4.1 Engram/CSA-2 family '{model_type}' to DeepSeekV41 engine; failing closed"
            )));
        }
        for unsupported_key in ["engram_layer_ids", "dspark_block_size", "compress_ratios"] {
            if tc.get(unsupported_key).is_some() {
                return Err(BackendError::Shape(format!(
                    "BlockEngine does not implement bespoke V4.1 feature '{unsupported_key}'; failing closed"
                )));
            }
        }

        // Fail closed on unimplemented MiniMax-M3 block-sparse attention
        if tc
            .get("sparse_attention_config")
            .and_then(|s| s.get("use_sparse_attention"))
            .and_then(|v| v.as_bool())
            .unwrap_or(false)
        {
            return Err(BackendError::Shape(
                "BlockEngine does not yet implement MiniMax block-sparse attention (sparse_attention_config); failing closed".into(),
            ));
        }
        let attn_res_block_size = opt_u("attn_res_block_size", 0);
        if attn_res_block_size > 0 && num_hidden_layers.div_ceil(attn_res_block_size) > 31 {
            return Err(BackendError::Shape(format!(
                "BlockEngine AttnRes supports at most 31 blocks, got ceil({num_hidden_layers}/{attn_res_block_size})={}",
                num_hidden_layers.div_ceil(attn_res_block_size)
            )));
        }
        let mla_use_output_gate = tc
            .get("mla_use_output_gate")
            .and_then(|v| v.as_bool())
            .unwrap_or(false);
        let lin_cfg = tc.get("linear_attn_config");
        let kda_use_full_rank_gate = lin_cfg
            .and_then(|c| c.get("use_full_rank_gate"))
            .and_then(|v| v.as_bool())
            .unwrap_or(false);
        let latent_moe_use_norm = tc
            .get("latent_moe_use_norm")
            .and_then(|v| v.as_bool())
            .unwrap_or(false);

        // B2 Standard Latent MLA + Decoupled DSA dimensions
        let q_lora_rank = opt_u("q_lora_rank", 0);
        let kv_lora_rank = opt_u("kv_lora_rank", 0);
        let qk_nope_head_dim = opt_u("qk_nope_head_dim", 0);
        let qk_rope_head_dim = opt_u("qk_rope_head_dim", 0);
        let v_head_dim = opt_u("v_head_dim", 0);
        let mla_use_nope = tc
            .get("mla_use_nope")
            .and_then(|v| v.as_bool())
            .unwrap_or(false);
        let expects_mla = kv_lora_rank > 0
            || q_lora_rank > 0
            || qk_nope_head_dim > 0
            || qk_rope_head_dim > 0
            || matches!(
                mt_lc.as_str(),
                "deepseek_v2"
                    | "deepseek_v3"
                    | "kimi_k2"
                    | "kimi_k3"
                    | "glm_moe_dsa"
                    | "glm4_moe_dsa"
                    | "glm_loop"
                    | "glm_loop_text"
            );
        if expects_mla
            && (kv_lora_rank == 0 || qk_nope_head_dim == 0 || qk_rope_head_dim == 0 || v_head_dim == 0)
        {
            return Err(BackendError::Shape(format!(
                "BlockEngine MLA requires kv_lora_rank, qk_nope_head_dim, qk_rope_head_dim, and v_head_dim > 0 \
                 (got r_kv={kv_lora_rank}, d_nope={qk_nope_head_dim}, d_rope={qk_rope_head_dim}, d_v={v_head_dim})"
            )));
        }
        let head_dim = if kv_lora_rank > 0 {
            opt_u("head_dim", qk_nope_head_dim + qk_rope_head_dim).max(1)
        } else {
            head_dim
        };
        let global_head_dim = opt_u("global_head_dim", head_dim).max(1);
        let dsa_cfg = tc.get("dsa_config");
        let index_n_heads = tc
            .get("index_n_heads")
            .or_else(|| tc.get("indexer_n_heads"))
            .or_else(|| dsa_cfg.and_then(|d| d.get("index_num_heads").or_else(|| d.get("index_n_heads"))))
            .and_then(|v| v.as_u64())
            .map(|x| x as usize)
            .unwrap_or(0);
        let index_head_dim = tc
            .get("index_head_dim")
            .or_else(|| tc.get("indexer_head_dim"))
            .or_else(|| dsa_cfg.and_then(|d| d.get("index_head_dim")))
            .and_then(|v| v.as_u64())
            .map(|x| x as usize)
            .unwrap_or(0);
        let index_topk = tc
            .get("index_topk")
            .or_else(|| dsa_cfg.and_then(|d| d.get("index_topk")))
            .and_then(|v| v.as_u64())
            .map(|x| x as usize)
            .unwrap_or(0);
        let index_rope_dim = dsa_cfg
            .and_then(|d| d.get("index_rope_dim"))
            .and_then(|v| v.as_u64())
            .map(|x| x as usize)
            .unwrap_or(if mla_use_nope { 0 } else { qk_rope_head_dim });
        let index_k_norm_layernorm = dsa_cfg
            .and_then(|d| d.get("index_k_norm_type"))
            .and_then(|v| v.as_str())
            .map(|s| s.eq_ignore_ascii_case("layernorm"))
            .unwrap_or(false);
        let has_any_dsa = index_n_heads > 0 || index_head_dim > 0 || index_topk > 0;
        if has_any_dsa && (index_n_heads == 0 || index_head_dim == 0 || index_topk == 0) {
            return Err(BackendError::Shape(format!(
                "BlockEngine Sparse Indexer (DSA / Sparse GQA) requires index_n_heads, index_head_dim, and index_topk > 0 \
                 (got r_kv={kv_lora_rank}, H_I={index_n_heads}, d_idx={index_head_dim}, K={index_topk})"
            )));
        }
        let moe_scoring = match tc
            .get("scoring_func")
            .or_else(|| tc.get("moe_router_activation_func"))
            .or_else(|| tc.get("moe_routing_method"))
            .and_then(|v| v.as_str())
        {
            None => {
                if is_nemotron_h || is_ergo {
                    BlockMoeScoring::Sigmoid
                } else {
                    BlockMoeScoring::Softmax
                }
            }
            Some(s) if s.eq_ignore_ascii_case("softmax") => BlockMoeScoring::Softmax,
            Some(s) if s.eq_ignore_ascii_case("sigmoid") || s.eq_ignore_ascii_case("sigmoid_topk") => {
                BlockMoeScoring::Sigmoid
            }
            Some(other) => {
                return Err(BackendError::Shape(format!(
                    "BlockEngine GPU MoE router supports softmax or sigmoid, got scoring_func='{other}'; failing closed"
                )));
            }
        };
        let first_k_dense_replace = tc
            .get("first_k_dense_replace")
            .or_else(|| tc.get("num_dense_blocks"))
            .and_then(|v| v.as_u64())
            .map(|x| x as usize)
            .unwrap_or(0);
        let moe_n_group = tc
            .get("n_group")
            .or_else(|| tc.get("num_expert_group"))
            .and_then(|v| v.as_u64())
            .map(|x| x as usize)
            .unwrap_or(1)
            .max(1);
        let moe_topk_group = opt_u("topk_group", moe_n_group).max(1);
        let moe_routed_scaling_factor = tc
            .get("routed_scaling_factor")
            .or_else(|| tc.get("moe_routed_scaling_factor"))
            .and_then(|v| v.as_f64())
            .unwrap_or(1.0) as f32;
        if !moe_routed_scaling_factor.is_finite() || moe_routed_scaling_factor <= 0.0 {
            return Err(BackendError::Shape(format!(
                "BlockEngine requires positive finite routed_scaling_factor, got {moe_routed_scaling_factor}"
            )));
        }
        let display_name = root
            .get("architectures")
            .and_then(|v| v.as_arr())
            .and_then(|a| a.first())
            .and_then(|v| v.as_str())
            .map(str::to_string)
            .unwrap_or_else(|| format!("BlockModel({model_type})"));

        // Activation parsing (fail-closed on unknown activations!)
        let act_raw = tc
            .get("mlp_hidden_act")
            .or_else(|| tc.get("hidden_act"))
            .or_else(|| tc.get("hidden_activation"))
            .and_then(|v| v.as_str())
            .unwrap_or(if is_ergo { "relu2" } else { "silu" })
            .to_ascii_lowercase();
        let ffn_activation = match act_raw.as_str() {
            "silu" | "swiglu" => BlockFfnActivation::SwiGlu,
            "gelu" | "gelu_pytorch_tanh" | "gelu_new" | "geglu" => BlockFfnActivation::GeGlu,
            "situ" => BlockFfnActivation::SiTuGlu,
            "clamped_relu2" | "squared_relu" => BlockFfnActivation::ClampedRelu2,
            "relu2" => {
                if tc.get("activation_tanh_clamp_scale").is_some() {
                    BlockFfnActivation::ClampedRelu2
                } else {
                    BlockFfnActivation::Relu2
                }
            }
            other => {
                return Err(BackendError::Shape(format!(
                    "BlockEngine unsupported hidden_act '{other}' (supported: silu/swiglu, gelu/geglu, situ, relu2, clamped_relu2/squared_relu)"
                )));
            }
        };
        let moe_is_two_matrix_relu2 = is_nemotron_h || is_ergo || matches!(ffn_activation, BlockFfnActivation::Relu2);
        let ffn_clamp_scale = opt_f(
            "activation_tanh_clamp_scale",
            if matches!(ffn_activation, BlockFfnActivation::ClampedRelu2) { 16.0 } else { 0.0 },
        ) as f32;
        let situ_beta = opt_f("activation_situ_beta", 4.0) as f32;
        let situ_linear_beta = opt_f("activation_situ_linear_beta", 25.0) as f32;
        if matches!(ffn_activation, BlockFfnActivation::SiTuGlu) && (!situ_beta.is_finite() || situ_beta <= 0.0) {
            return Err(BackendError::Shape(format!(
                "BlockEngine SiTU-GLU requires positive finite activation_situ_beta, got {situ_beta}"
            )));
        }

        let sliding_window = tc
            .get("sliding_window")
            .or_else(|| tc.get("local_attention_window"))
            .and_then(|v| v.as_u64())
            .map(|x| x as usize)
            .unwrap_or(0);
        let num_experts = tc
            .get("num_experts")
            .or_else(|| tc.get("num_local_experts"))
            .or_else(|| tc.get("n_routed_experts"))
            .and_then(|v| v.as_u64())
            .map(|x| x as usize)
            .unwrap_or(0);
        let num_experts_per_tok = tc
            .get("num_experts_per_tok")
            .or_else(|| tc.get("num_experts_per_token"))
            .or_else(|| tc.get("top_k_experts"))
            .and_then(|v| v.as_u64())
            .map(|x| x as usize)
            .unwrap_or(if num_experts > 0 { 2 } else { 0 });
        let raw_intermediate_size = opt_u("intermediate_size", hidden_size * 4);
        let intermediate_size = if is_ergo {
            opt_u("first_dense_intermediate_size", raw_intermediate_size)
        } else {
            raw_intermediate_size
        };
        let moe_intermediate_size = opt_u("moe_intermediate_size", raw_intermediate_size);
        let moe_latent_size = tc
            .get("moe_latent_size")
            .or_else(|| tc.get("routed_expert_hidden_size"))
            .and_then(|v| v.as_u64())
            .map(|x| x as usize)
            .unwrap_or(0);
        let moe_router_bias_on_logits = tc
            .get("moe_router_bias_on_logits")
            .and_then(|v| v.as_bool())
            .unwrap_or(false);
        let n_shared_experts = tc
            .get("n_shared_experts")
            .or_else(|| tc.get("num_shared_experts"))
            .and_then(|v| v.as_u64())
            .map(|x| x as usize)
            .unwrap_or(0);
        let raw_shared_inter = tc
            .get("shared_expert_intermediate_size")
            .or_else(|| tc.get("moe_shared_expert_intermediate_size"))
            .or_else(|| tc.get("shared_intermediate_size"))
            .and_then(|v| v.as_u64())
            .map(|x| x as usize)
            .unwrap_or(0);
        let shared_expert_intermediate_size = if raw_shared_inter > 0 {
            raw_shared_inter
        } else if n_shared_experts > 0 {
            n_shared_experts * moe_intermediate_size
        } else {
            0
        };
        let norm_topk_prob = tc
            .get("norm_topk_prob")
            .or_else(|| tc.get("moe_renormalize"))
            .and_then(|v| v.as_bool())
            .unwrap_or(true);

        let kda_cfg_heads = lin_cfg
            .and_then(|c| c.get("num_heads"))
            .and_then(|v| v.as_u64())
            .map(|x| x as usize);
        let kda_cfg_hd = lin_cfg
            .and_then(|c| c.get("head_dim"))
            .and_then(|v| v.as_u64())
            .map(|x| x as usize);
        let kda_cfg_conv = lin_cfg
            .and_then(|c| c.get("short_conv_kernel_size"))
            .and_then(|v| v.as_u64())
            .map(|x| x as usize);
        let kda_gate_lower_bound = lin_cfg
            .and_then(|c| c.get("gate_lower_bound"))
            .or_else(|| tc.get("kda_gate_lower_bound"))
            .and_then(|v| v.as_f64())
            .unwrap_or(0.0) as f32;
        let has_attn_type_list_linear = tc
            .get("attn_type_list")
            .and_then(|v| v.as_arr())
            .map(|a| a.iter().any(|x| x.as_u64() == Some(0)))
            .unwrap_or(false);
        let linear_num_key_heads = kda_cfg_heads.unwrap_or_else(|| {
            if has_attn_type_list_linear {
                num_attention_heads
            } else {
                opt_u("linear_num_key_heads", num_key_value_heads)
            }
        });
        let linear_num_value_heads = kda_cfg_heads.unwrap_or_else(|| {
            if has_attn_type_list_linear {
                num_attention_heads
            } else {
                opt_u("linear_num_value_heads", num_attention_heads)
            }
        });
        let linear_key_head_dim = kda_cfg_hd.unwrap_or_else(|| {
            if has_attn_type_list_linear {
                head_dim
            } else {
                opt_u("linear_key_head_dim", head_dim)
            }
        });
        let linear_value_head_dim = kda_cfg_hd.unwrap_or_else(|| {
            if has_attn_type_list_linear {
                head_dim
            } else {
                opt_u("linear_value_head_dim", head_dim)
            }
        });
        let linear_conv_kernel_dim = kda_cfg_conv.unwrap_or_else(|| {
            if has_attn_type_list_linear {
                1
            } else {
                opt_u("linear_conv_kernel_dim", 4)
            }
        });
        let postnorm = tc
            .get("postnorm")
            .and_then(|v| v.as_bool())
            .unwrap_or(false);
        let layernorm_linear_attention_alpha = opt_f("layernorm_linear_attention_alpha", 1.0) as f32;
        let layernorm_linear_attention_beta = opt_f("layernorm_linear_attention_beta", 1.0) as f32;
        let layernorm_full_attention_alpha = opt_f("layernorm_full_attention_alpha", 1.0) as f32;
        let layernorm_full_attention_beta = opt_f("layernorm_full_attention_beta", 1.0) as f32;
        let layernorm_mlp_alpha = opt_f("layernorm_mlp_alpha", 1.0) as f32;
        let layernorm_mlp_beta = opt_f("layernorm_mlp_beta", 1.0) as f32;
        let qk_norm_per_layer = tc
            .get("qk_norm_type")
            .and_then(|v| v.as_str())
            .map(|s| s.eq_ignore_ascii_case("per_layer"))
            .unwrap_or(false);
        let num_householder = opt_u("num_householder", 0);
        let gdp_allow_neg_eigval = tc
            .get("gdp_allow_neg_eigval")
            .and_then(|v| v.as_bool())
            .unwrap_or(true);
        let gdp_use_sigmoid_gate = tc
            .get("gdp_use_sigmoid_gate")
            .and_then(|v| v.as_bool())
            .unwrap_or(false);
        let gdp_decay_lower_bound = opt_f("gdp_decay_lower_bound", -1.0e30) as f32;
        let gdp_mamba2_norm = tc
            .get("gdp_mamba2_norm")
            .and_then(|v| v.as_bool())
            .unwrap_or(false);
        let num_residuals = opt_u("num_residuals", 1).max(1);
        let wide_residual_max_forget = opt_f("wide_residual_max_forget", 0.1) as f32;
        let wide_residual_repeat_embed = tc
            .get("wide_residual_repeat_embed")
            .and_then(|v| v.as_bool())
            .unwrap_or(false);
        let shortcut_moe_pos1 = tc
            .get("shortcut_moe_pos1")
            .and_then(|v| v.as_bool())
            .unwrap_or(false);
        let use_nope = tc
            .get("use_nope")
            .and_then(|v| v.as_bool())
            .unwrap_or(is_nemotron_h);
        let mamba_num_heads = opt_u("mamba_num_heads", 0);
        let mamba_head_dim = opt_u("mamba_head_dim", 64);
        let ssm_state_size = opt_u("ssm_state_size", 128);
        let mamba_n_groups = opt_u("n_groups", 8).max(1);
        let mamba_conv_kernel = opt_u("conv_kernel", 4);
        let mamba_use_conv_bias = tc
            .get("use_conv_bias")
            .and_then(|v| v.as_bool())
            .unwrap_or(true);
        let (mamba_dt_min, mamba_dt_max) = if let Some(arr) = tc.get("time_step_limit").and_then(|v| v.as_arr()) {
            let lo = arr.first().and_then(|v| v.as_f64()).unwrap_or(0.0) as f32;
            let hi = arr.get(1).and_then(|v| v.as_f64()).unwrap_or(f64::INFINITY) as f32;
            (lo, hi)
        } else {
            (0.0f32, f32::INFINITY)
        };
        let nemotron_naming = is_nemotron_h
            || tc.get("layers_block_type").is_some()
            || tc.get("hybrid_override_pattern").is_some();
        let indexer_norm_eps = opt_f("indexer_norm_eps", 1e-6) as f32;
        let megatron_naming = tc
            .get("megatron_naming")
            .and_then(|v| v.as_bool())
            .unwrap_or(false);
        let hybrid_layer_pattern = tc
            .get("hybrid_layer_pattern")
            .or_else(|| tc.get("hybrid_override_pattern"))
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .trim()
            .to_string();

        let mla_mixer = || LayerMixerKind::LatentMla {
            kv_lora_rank: kv_lora_rank as u32,
            qk_nope_head_dim: qk_nope_head_dim as u32,
            qk_rope_head_dim: qk_rope_head_dim as u32,
            v_head_dim: v_head_dim as u32,
            index_topk: index_topk as u32,
        };
        let default_dense_ffn = |l_idx: usize| -> LayerFfnKind {
            let inter_l = if use_double_wide_mlp
                && num_kv_shared_layers > 0
                && l_idx >= num_hidden_layers.saturating_sub(num_kv_shared_layers)
            {
                intermediate_size * 2
            } else {
                intermediate_size
            };
            match ffn_activation {
                BlockFfnActivation::SwiGlu => LayerFfnKind::DenseSwiGlu { intermediate_size: inter_l as u32 },
                BlockFfnActivation::GeGlu => LayerFfnKind::DenseGeGlu { intermediate_size: inter_l as u32 },
                BlockFfnActivation::SiTuGlu => LayerFfnKind::DenseSiTuGlu { intermediate_size: inter_l as u32 },
                BlockFfnActivation::ClampedRelu2 => LayerFfnKind::DenseClampedRelu2 { intermediate_size: inter_l as u32 },
                BlockFfnActivation::Relu2 => LayerFfnKind::DenseRelu2 { intermediate_size: inter_l as u32 },
            }
        };
        let default_moe_ffn = || -> Result<LayerFfnKind, BackendError> {
            if num_experts == 0 {
                return Err(BackendError::Shape(
                    "BlockEngine hybrid_layer_pattern 'E' requires num_experts > 0".into(),
                ));
            }
            Ok(LayerFfnKind::RoutedMoe {
                num_experts: num_experts as u32,
                top_k: num_experts_per_tok as u32,
                intermediate_size: moe_intermediate_size as u32,
                has_shared: shared_expert_intermediate_size > 0,
            })
        };

        // Per-layer mixer & FFN schedule (supports Megatron/NemoChonk `hybrid_layer_pattern` OR HF `layer_types`, fail-closed!)
        let mut layer_mixers = Vec::with_capacity(num_hidden_layers);
        let mut layer_ffns = Vec::with_capacity(num_hidden_layers);
        let mut block_attn_sublayer: Vec<usize> = Vec::new();
        let mut block_ffn_sublayer: Vec<Option<usize>> = Vec::new();
        let mut effective_num_layers = num_hidden_layers;
        if !hybrid_layer_pattern.is_empty() {
            let chars: Vec<char> = hybrid_layer_pattern.chars().collect();
            if chars.len() != num_hidden_layers {
                return Err(BackendError::Shape(format!(
                    "BlockEngine hybrid_layer_pattern length ({}) != num_hidden_layers ({num_hidden_layers})",
                    chars.len()
                )));
            }
            let h_steps = if num_householder > 0 { num_householder } else { 3 };
            if megatron_naming {
                // Real Mistral 5 (`parse_hybrid_layer_pattern` in vLLM PR #75326):
                // Each mixer ('M' or '*') opens a decoder block; an immediately following
                // FFN ('-' or 'E') attaches to that same block so `shortcut_moe_pos1` can
                // read residual streams BEFORE the mixer and write AFTER the mixer.
                for (sub_idx, ch) in chars.into_iter().enumerate() {
                    match ch {
                        'M' => {
                            layer_mixers.push(LayerMixerKind::GatedDeltaProduct { num_householder: h_steps as u32 });
                            layer_ffns.push(LayerFfnKind::None);
                            block_attn_sublayer.push(sub_idx);
                            block_ffn_sublayer.push(None);
                        }
                        '*' => {
                            if kv_lora_rank > 0 {
                                layer_mixers.push(mla_mixer());
                            } else if index_topk > 0 {
                                layer_mixers.push(LayerMixerKind::SparseIndexedGqa { index_topk: index_topk as u32 });
                            } else {
                                layer_mixers.push(LayerMixerKind::DenseGqa);
                            }
                            layer_ffns.push(LayerFfnKind::None);
                            block_attn_sublayer.push(sub_idx);
                            block_ffn_sublayer.push(None);
                        }
                        'E' => {
                            let last_ffn = layer_ffns.last_mut().ok_or_else(|| {
                                BackendError::Shape("hybrid_layer_pattern 'E' must follow a mixer".into())
                            })?;
                            if !matches!(*last_ffn, LayerFfnKind::None) {
                                return Err(BackendError::Shape(
                                    "hybrid_layer_pattern consecutive FFNs not supported in Megatron block mode".into(),
                                ));
                            }
                            *last_ffn = default_moe_ffn()?;
                            *block_ffn_sublayer.last_mut().unwrap() = Some(sub_idx);
                        }
                        '-' => {
                            let b_idx = layer_ffns.len().saturating_sub(1);
                            let last_ffn = layer_ffns.last_mut().ok_or_else(|| {
                                BackendError::Shape("hybrid_layer_pattern '-' must follow a mixer".into())
                            })?;
                            if !matches!(*last_ffn, LayerFfnKind::None) {
                                return Err(BackendError::Shape(
                                    "hybrid_layer_pattern consecutive FFNs not supported in Megatron block mode".into(),
                                ));
                            }
                            *last_ffn = default_dense_ffn(b_idx);
                            *block_ffn_sublayer.last_mut().unwrap() = Some(sub_idx);
                        }
                        other => {
                            return Err(BackendError::Shape(format!(
                                "BlockEngine unsupported hybrid_layer_pattern symbol '{other}' (supported: M, *, E, -)"
                            )));
                        }
                    }
                }
                effective_num_layers = layer_mixers.len();
            } else {
                for (l, ch) in chars.into_iter().enumerate() {
                    block_attn_sublayer.push(l);
                    block_ffn_sublayer.push(Some(l));
                    match ch {
                        'M' => {
                            if nemotron_naming && mamba_num_heads > 0 {
                                layer_mixers.push(LayerMixerKind::Mamba2 {
                                    num_heads: mamba_num_heads as u32,
                                    head_dim: mamba_head_dim as u32,
                                    ssm_state_size: ssm_state_size as u32,
                                    n_groups: mamba_n_groups as u32,
                                    conv_kernel: mamba_conv_kernel as u32,
                                });
                            } else {
                                layer_mixers.push(LayerMixerKind::GatedDeltaProduct { num_householder: h_steps as u32 });
                            }
                            layer_ffns.push(LayerFfnKind::None);
                        }
                        '*' => {
                            if kv_lora_rank > 0 {
                                layer_mixers.push(mla_mixer());
                            } else if index_topk > 0 {
                                layer_mixers.push(LayerMixerKind::SparseIndexedGqa { index_topk: index_topk as u32 });
                            } else {
                                layer_mixers.push(LayerMixerKind::DenseGqa);
                            }
                            layer_ffns.push(LayerFfnKind::None);
                        }
                        'E' => {
                            layer_mixers.push(LayerMixerKind::None);
                            layer_ffns.push(default_moe_ffn()?);
                        }
                        '-' => {
                            layer_mixers.push(LayerMixerKind::None);
                            layer_ffns.push(default_dense_ffn(l));
                        }
                        other => {
                            return Err(BackendError::Shape(format!(
                                "BlockEngine unsupported hybrid_layer_pattern symbol '{other}' (supported: M, *, E, -)"
                            )));
                        }
                    }
                }
            }
        } else if let Some(lc) = lin_cfg {
            // Kimi-Linear (`linear_attn_config` with 1-indexed `kda_layers` & `full_attn_layers`)
            let kda_set: Vec<usize> = lc
                .get("kda_layers")
                .and_then(|v| v.as_arr())
                .map(|a| a.iter().filter_map(|x| x.as_u64().map(|n| n as usize)).collect())
                .unwrap_or_default();
            let full_set: Vec<usize> = lc
                .get("full_attn_layers")
                .and_then(|v| v.as_arr())
                .map(|a| a.iter().filter_map(|x| x.as_u64().map(|n| n as usize)).collect())
                .unwrap_or_default();
            for l in 0..num_hidden_layers {
                let l1 = l + 1;
                let mixer = if kda_set.contains(&l1) {
                    LayerMixerKind::KimiDeltaAttention
                } else if full_set.is_empty() || full_set.contains(&l1) {
                    if kv_lora_rank > 0 {
                        mla_mixer()
                    } else {
                        LayerMixerKind::DenseGqa
                    }
                } else {
                    return Err(BackendError::Shape(format!(
                        "BlockEngine linear_attn_config layer {l1} missing from both kda_layers and full_attn_layers"
                    )));
                };
                layer_mixers.push(mixer);
                block_attn_sublayer.push(l);
                block_ffn_sublayer.push(Some(l));
                let ffn = if num_experts > 0 && l >= first_k_dense_replace {
                    default_moe_ffn()?
                } else {
                    default_dense_ffn(l)
                };
                layer_ffns.push(ffn);
            }
        } else if let Some(atl) = tc.get("attn_type_list").and_then(|v| v.as_arr()) {
            // MiniMax-M1 / MiniMax-Text-01 / MiniMax-M2 (`attn_type_list`: 0 = Lightning, 1 = Full GQA)
            if atl.len() != num_hidden_layers {
                return Err(BackendError::Shape(format!(
                    "BlockEngine attn_type_list length ({}) != num_hidden_layers ({num_hidden_layers})",
                    atl.len()
                )));
            }
            for (l, item) in atl.iter().enumerate() {
                let mixer = match item.as_u64() {
                    Some(0) => LayerMixerKind::LightningAttention,
                    Some(1) => {
                        if kv_lora_rank > 0 {
                            mla_mixer()
                        } else {
                            LayerMixerKind::DenseGqa
                        }
                    }
                    other => {
                        return Err(BackendError::Shape(format!(
                            "BlockEngine unsupported attn_type_list[{l}]={other:?} (supported: 0=lightning, 1=full_attn)"
                        )));
                    }
                };
                layer_mixers.push(mixer);
                block_attn_sublayer.push(l);
                block_ffn_sublayer.push(Some(l));
                let ffn = if num_experts > 0 && l >= first_k_dense_replace {
                    default_moe_ffn()?
                } else {
                    default_dense_ffn(l)
                };
                layer_ffns.push(ffn);
            }
        } else if let Some(lbt) = tc.get("layers_block_type").and_then(|v| v.as_arr()) {
            // B6a NVIDIA Nemotron 3 / 3.5 (`layers_block_type`: "mamba" | "attention" | "moe" | "mlp")
            if lbt.len() != num_hidden_layers {
                return Err(BackendError::Shape(format!(
                    "BlockEngine layers_block_type length ({}) != num_hidden_layers ({num_hidden_layers})",
                    lbt.len()
                )));
            }
            for (l, item) in lbt.iter().enumerate() {
                block_attn_sublayer.push(l);
                block_ffn_sublayer.push(Some(l));
                let s = item.as_str().unwrap_or("").trim().to_ascii_lowercase();
                match s.as_str() {
                    "mamba" | "mamba2" => {
                        if mamba_num_heads == 0 || mamba_head_dim == 0 || ssm_state_size == 0 {
                            return Err(BackendError::Shape(format!(
                                "BlockEngine Mamba2 requires mamba_num_heads/mamba_head_dim/ssm_state_size > 0 \
                                 (got H={mamba_num_heads}, D={mamba_head_dim}, N={ssm_state_size})"
                            )));
                        }
                        layer_mixers.push(LayerMixerKind::Mamba2 {
                            num_heads: mamba_num_heads as u32,
                            head_dim: mamba_head_dim as u32,
                            ssm_state_size: ssm_state_size as u32,
                            n_groups: mamba_n_groups as u32,
                            conv_kernel: mamba_conv_kernel as u32,
                        });
                        layer_ffns.push(LayerFfnKind::None);
                    }
                    "attention" => {
                        if sliding_window > 0 {
                            layer_mixers.push(LayerMixerKind::SlidingGqa { window: sliding_window as u32 });
                        } else {
                            layer_mixers.push(LayerMixerKind::DenseGqa);
                        }
                        layer_ffns.push(LayerFfnKind::None);
                    }
                    "moe" => {
                        layer_mixers.push(LayerMixerKind::None);
                        layer_ffns.push(default_moe_ffn()?);
                    }
                    "mlp" => {
                        layer_mixers.push(LayerMixerKind::None);
                        layer_ffns.push(default_dense_ffn(l));
                    }
                    other => {
                        return Err(BackendError::Shape(format!(
                            "BlockEngine unsupported layers_block_type[{l}]='{other}' (supported: mamba, attention, moe, mlp)"
                        )));
                    }
                }
            }
        } else {
            if let Some(arr) = tc.get("layer_types").and_then(|v| v.as_arr()) {
                for item in arr.iter().take(num_hidden_layers) {
                    let s = item.as_str().unwrap_or("").to_ascii_lowercase();
                    let mixer = match s.as_str() {
                        "full_attention" | "global_attention" if kv_lora_rank > 0 => mla_mixer(),
                        "mla" | "latent_mla" | "mla_dsa" | "indexed_attention" => {
                            if kv_lora_rank == 0 {
                                return Err(BackendError::Shape(
                                    "BlockEngine layer_types MLA/indexed_attention requires kv_lora_rank > 0".into(),
                                ));
                            }
                            mla_mixer()
                        }
                        "sparse_attention" | "sparse_indexed_gqa" | "sparse_gqa" => {
                            if index_topk == 0 {
                                return Err(BackendError::Shape(
                                    "BlockEngine sparse_attention requires index_topk > 0".into(),
                                ));
                            }
                            LayerMixerKind::SparseIndexedGqa { index_topk: index_topk as u32 }
                        }
                        "full_attention" | "global_attention" | "dense_gqa" => {
                            if kv_lora_rank == 0 && index_topk > 0 {
                                LayerMixerKind::SparseIndexedGqa { index_topk: index_topk as u32 }
                            } else {
                                LayerMixerKind::DenseGqa
                            }
                        }
                        "sliding_attention" | "sliding_gqa" => {
                            if sliding_window == 0 {
                                return Err(BackendError::Shape(
                                    "BlockEngine sliding_attention requires sliding_window > 0".into(),
                                ));
                            }
                            LayerMixerKind::SlidingGqa { window: sliding_window as u32 }
                        }
                        "gated_delta_product" | "delta_product" | "gdp" => {
                            let h_steps = if num_householder > 0 { num_householder } else { 3 };
                            LayerMixerKind::GatedDeltaProduct { num_householder: h_steps as u32 }
                        }
                        "kda" | "kimi_delta_attention" => LayerMixerKind::KimiDeltaAttention,
                        "lightning" | "lightning_attention" => LayerMixerKind::LightningAttention,
                        "mamba" | "mamba2" => LayerMixerKind::Mamba2 {
                            num_heads: mamba_num_heads as u32,
                            head_dim: mamba_head_dim as u32,
                            ssm_state_size: ssm_state_size as u32,
                            n_groups: mamba_n_groups as u32,
                            conv_kernel: mamba_conv_kernel as u32,
                        },
                        "linear_attention" | "gated_deltanet" | "gdn" => {
                            if num_householder > 0 {
                                LayerMixerKind::GatedDeltaProduct { num_householder: num_householder as u32 }
                            } else {
                                LayerMixerKind::GatedDeltaNet
                            }
                        }
                        other => {
                            return Err(BackendError::Shape(format!(
                                "BlockEngine unsupported layer_types mixer '{other}'"
                            )));
                        }
                    };
                    layer_mixers.push(mixer);
                }
            } else if is_ergo && tc.get("layer_types").is_none() {
                let g_every = opt_u("global_attention_every_n_layers", 4).max(1);
                for l in 0..num_hidden_layers {
                    if (l + 1).is_multiple_of(g_every) || sliding_window == 0 {
                        layer_mixers.push(LayerMixerKind::DenseGqa);
                    } else {
                        layer_mixers.push(LayerMixerKind::SlidingGqa {
                            window: sliding_window as u32,
                        });
                    }
                }
            }
            while layer_mixers.len() < num_hidden_layers {
                if kv_lora_rank > 0 {
                    layer_mixers.push(mla_mixer());
                } else if index_topk > 0 {
                    layer_mixers.push(LayerMixerKind::SparseIndexedGqa { index_topk: index_topk as u32 });
                } else if sliding_window > 0 && tc.get("layer_types").is_none() {
                    layer_mixers.push(LayerMixerKind::SlidingGqa { window: sliding_window as u32 });
                } else {
                    layer_mixers.push(LayerMixerKind::DenseGqa);
                }
            }
            let mlp_layer_types = tc.get("mlp_layer_types").and_then(|v| v.as_arr());
            for l in 0..num_hidden_layers {
                block_attn_sublayer.push(l);
                block_ffn_sublayer.push(Some(l));
                let ffn = if let Some(mlt) = mlp_layer_types.and_then(|a| a.get(l)).and_then(|x| x.as_str()) {
                    match mlt.trim().to_ascii_lowercase().as_str() {
                        "dense" => default_dense_ffn(l),
                        "sparse" | "moe" => default_moe_ffn()?,
                        other => {
                            return Err(BackendError::Shape(format!(
                                "BlockEngine unsupported mlp_layer_types[{l}]='{other}' (supported: dense, sparse)"
                            )));
                        }
                    }
                } else if num_experts > 0 && l >= first_k_dense_replace {
                    default_moe_ffn()?
                } else {
                    default_dense_ffn(l)
                };
                layer_ffns.push(ffn);
            }
        }
        let num_hidden_layers = effective_num_layers;

        let rms_norm_eps = tc
            .get("rms_norm_eps")
            .or_else(|| tc.get("layer_norm_epsilon"))
            .or_else(|| tc.get("norm_eps"))
            .and_then(|v| v.as_f64())
            .unwrap_or(1e-6) as f32;
        let post_norm_eps = opt_f("post_norm_eps", rms_norm_eps as f64) as f32;
        let rp = tc.get("rope_parameters").or_else(|| tc.get("rope_scaling"));
        let rp_sliding = rp.and_then(|r| r.get("sliding_attention"));
        let rp_full = rp.and_then(|r| r.get("full_attention"));
        let rope_theta = rp_sliding
            .and_then(|s| s.get("rope_theta"))
            .or_else(|| rp.and_then(|r| r.get("rope_theta")))
            .and_then(|v| v.as_f64())
            .unwrap_or_else(|| opt_f("rope_local_base_freq", opt_f("rope_theta", 10_000.0)));
        let global_rope_theta = rp_full
            .and_then(|s| s.get("rope_theta"))
            .and_then(|v| v.as_f64())
            .unwrap_or_else(|| {
                if is_gemma4 && rp_full.is_none() {
                    opt_f("rope_theta", 1_000_000.0)
                } else {
                    rope_theta
                }
            });
        let layer_rope_theta: Vec<f64> = tc
            .get("layer_rope_theta")
            .and_then(|v| v.as_arr())
            .map(|arr| {
                arr.iter()
                    .take(num_hidden_layers)
                    .map(|x| x.as_f64().unwrap_or(rope_theta))
                    .collect()
            })
            .unwrap_or_default();
        let rotary_dim_cfg = opt_u("rotary_dim", 0);
        let default_prf = if rotary_dim_cfg > 0 && rotary_dim_cfg <= head_dim {
            (rotary_dim_cfg as f64) / (head_dim as f64)
        } else {
            1.0
        };
        let partial_rotary_factor = rp_sliding
            .and_then(|s| s.get("partial_rotary_factor"))
            .or_else(|| rp.and_then(|r| r.get("partial_rotary_factor")))
            .and_then(|v| v.as_f64())
            .unwrap_or_else(|| opt_f("partial_rotary_factor", default_prf));
        let global_partial_rotary_factor = rp_full
            .and_then(|s| s.get("partial_rotary_factor"))
            .and_then(|v| v.as_f64())
            .unwrap_or(partial_rotary_factor);
        let rope_type = rp_sliding
            .and_then(|s| s.get("rope_type").or_else(|| s.get("type")))
            .or_else(|| rp.and_then(|r| r.get("rope_type").or_else(|| r.get("type"))))
            .and_then(|v| v.as_str())
            .map(|s| s.trim().to_ascii_lowercase())
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| "default".to_string());
        let global_rope_type = rp_full
            .and_then(|s| s.get("rope_type").or_else(|| s.get("type")))
            .and_then(|v| v.as_str())
            .map(|s| s.trim().to_ascii_lowercase())
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| {
                if is_gemma4 && global_partial_rotary_factor < 1.0 {
                    "proportional".to_string()
                } else {
                    rope_type.clone()
                }
            });
        let rope_scaling_factor = rp
            .and_then(|r| r.get("factor"))
            .and_then(|v| v.as_f64())
            .unwrap_or(1.0);
        let max_pos_emb = opt_u("max_position_embeddings", 8192).max(1);
        let rope_original_max_position_embeddings = rp
            .and_then(|r| r.get("original_max_position_embeddings"))
            .and_then(|v| v.as_u64())
            .map(|x| x as usize)
            .filter(|&x| x > 0)
            .unwrap_or(max_pos_emb);
        let rope_beta_fast = rp
            .and_then(|r| r.get("beta_fast"))
            .and_then(|v| v.as_f64())
            .unwrap_or(32.0);
        let rope_beta_slow = rp
            .and_then(|r| r.get("beta_slow"))
            .and_then(|v| v.as_f64())
            .unwrap_or(1.0);
        let rope_mscale = rp
            .and_then(|r| r.get("mscale"))
            .and_then(|v| v.as_f64())
            .unwrap_or(1.0);
        let rope_mscale_all_dim = rp
            .and_then(|r| r.get("mscale_all_dim"))
            .and_then(|v| v.as_f64())
            .unwrap_or(0.0);
        let rope_attention_factor = rp
            .and_then(|r| r.get("attention_factor"))
            .and_then(|v| v.as_f64());
        let rope_low_freq_factor = rp
            .and_then(|r| r.get("low_freq_factor"))
            .and_then(|v| v.as_f64())
            .unwrap_or(1.0);
        let rope_high_freq_factor = rp
            .and_then(|r| r.get("high_freq_factor"))
            .and_then(|v| v.as_f64())
            .unwrap_or(4.0);
        let mrope_section_sum: usize = rp
            .and_then(|r| r.get("mrope_section"))
            .or_else(|| tc.get("mrope_section"))
            .and_then(|v| v.as_arr())
            .map(|a| a.iter().filter_map(|x| x.as_u64().map(|n| n as usize)).sum())
            .unwrap_or(0);
        let has_mrope_section = rp
            .map(|r| {
                r.get("mrope_section").is_some()
                    || r.get("mrope_interleaved")
                        .and_then(|v| v.as_bool())
                        .unwrap_or(false)
            })
            .unwrap_or(false)
            || tc.get("mrope_section").is_some();
        let mla_rope_interleaved = tc
            .get("rope_interleave")
            .or_else(|| rp.and_then(|r| r.get("rope_interleave")))
            .and_then(|v| v.as_bool())
            .unwrap_or(kv_lora_rank > 0);

        let is_muse_glimmer = model_type.eq_ignore_ascii_case("muse_glimmer_text")
            || model_type.eq_ignore_ascii_case("muse_glimmer");
        let norm_kind = {
            let explicit_norm = tc
                .get("rms_norm_kind")
                .or_else(|| tc.get("norm_kind"))
                .and_then(|v| v.as_str())
                .map(|s| s.trim().to_ascii_lowercase());
            let mt_lc = model_type.to_ascii_lowercase();
            if is_muse_glimmer
                || matches!(explicit_norm.as_deref(), Some("unit_offset") | Some("gemma") | Some("unit_offset_rmsnorm"))
                || (mt_lc.contains("gemma") && !is_gemma4)
            {
                RmsNormKind::UnitOffset
            } else {
                RmsNormKind::Standard
            }
        };
        let final_norm_kind = RmsNormKind::Standard;
        let embed_norm = is_muse_glimmer;
        let sandwich_norms = is_muse_glimmer || is_gemma4 || enable_moe_block || tc.get("post_norm_eps").is_some();
        let qk_norm_weightless = is_muse_glimmer;
        let qk_scale_factor = opt_f("qk_scale_factor", 1.0) as f32;
        let embed_scale = if is_gemma4 {
            let s = (hidden_size as f32).sqrt();
            let bits = s.to_bits();
            let bf16 = ((bits.wrapping_add(0x7FFF).wrapping_add((bits >> 16) & 1)) >> 16) as u16;
            f32::from_bits((bf16 as u32) << 16)
        } else {
            1.0
        };
        let output_multiplier = opt_f("output_multiplier", 1.0) as f32;
        let padded_vocab_size = if vocab_size > 1024 && vocab_size % 128 != 0 {
            vocab_size.next_multiple_of(128)
        } else {
            vocab_size
        };
        let extra_eos_token_id = if is_muse_glimmer { Some(200008u32) } else { None };

        let eos_token_id = tc
            .get("eos_token_id")
            .and_then(|v| {
                v.as_u64()
                    .or_else(|| v.as_arr().and_then(|a| a.first()).and_then(|x| x.as_u64()))
            })
            .unwrap_or(2) as u32;
        let pad_eos_token_id = tc
            .get("pad_token_id")
            .and_then(|v| v.as_u64())
            .map(|x| x as u32)
            .unwrap_or(eos_token_id);
        let tie_word_embeddings = tc
            .get("tie_word_embeddings")
            .or_else(|| root.get("tie_word_embeddings"))
            .and_then(|v| v.as_bool())
            .unwrap_or(is_gemma4);
        let final_logit_softcap = opt_f("final_logit_softcapping", 0.0) as f32;

        let is_multimodal_wrap = root.get("text_config").is_some();
        let root_mt_lc = root
            .get("model_type")
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .to_ascii_lowercase();
        let is_kimi_vlm_wrap = is_multimodal_wrap && root_mt_lc.starts_with("kimi");
        let prefix = if is_kimi_vlm_wrap {
            "language_model.model"
        } else if is_multimodal_wrap {
            "model.language_model"
        } else {
            "model"
        };

        Ok(Self {
            model_type,
            display_name,
            quant,
            hidden_size,
            num_hidden_layers,
            num_attention_heads,
            num_key_value_heads,
            num_global_key_value_heads,
            head_dim,
            global_head_dim,
            attention_k_eq_v,
            use_v_norm,
            attn_scale_one,
            attn_logit_softcap,
            num_kv_shared_layers,
            use_double_wide_mlp,
            enable_moe_block,
            hidden_size_per_layer_input,
            vocab_size_per_layer_input,
            has_layer_scalar,
            q_lora_rank,
            kv_lora_rank,
            qk_nope_head_dim,
            qk_rope_head_dim,
            v_head_dim,
            mla_rope_interleaved,
            mla_use_nope,
            mla_use_output_gate,
            index_n_heads,
            index_head_dim,
            index_topk,
            index_rope_dim,
            index_k_norm_layernorm,
            intermediate_size,
            ffn_activation,
            ffn_clamp_scale,
            situ_beta,
            situ_linear_beta,
            attn_res_block_size,
            kda_use_full_rank_gate,
            latent_moe_use_norm,
            sliding_window,
            linear_num_key_heads,
            linear_num_value_heads,
            linear_key_head_dim,
            linear_value_head_dim,
            linear_conv_kernel_dim,
            mamba_num_heads,
            mamba_head_dim,
            ssm_state_size,
            mamba_n_groups,
            mamba_conv_kernel,
            mamba_use_conv_bias,
            mamba_dt_min,
            mamba_dt_max,
            nemotron_naming,
            ergo_naming,
            is_glm_loop,
            loop_prelude_layers,
            loop_layers,
            loop_cycles,
            loop_coda_layers,
            loop_swa_window,
            indexer_is_full,
            mrope_section_sum,
            global_attention_scale,
            moe_is_two_matrix_relu2,
            num_householder,
            gdp_allow_neg_eigval,
            gdp_use_sigmoid_gate,
            gdp_decay_lower_bound,
            gdp_mamba2_norm,
            kda_gate_lower_bound,
            postnorm,
            layernorm_linear_attention_alpha,
            layernorm_linear_attention_beta,
            layernorm_full_attention_alpha,
            layernorm_full_attention_beta,
            layernorm_mlp_alpha,
            layernorm_mlp_beta,
            qk_norm_per_layer,
            num_residuals,
            wide_residual_max_forget,
            wide_residual_repeat_embed,
            shortcut_moe_pos1,
            hybrid_layer_pattern,
            use_nope,
            indexer_norm_eps,
            megatron_naming,
            block_attn_sublayer,
            block_ffn_sublayer,
            layer_ffns,
            first_k_dense_replace,
            num_experts,
            num_experts_per_tok,
            moe_intermediate_size,
            moe_latent_size,
            n_shared_experts,
            shared_expert_intermediate_size,
            norm_topk_prob,
            moe_scoring,
            moe_n_group,
            moe_topk_group,
            moe_routed_scaling_factor,
            moe_router_bias_on_logits,
            vocab_size,
            padded_vocab_size,
            rms_norm_eps,
            post_norm_eps,
            rope_theta,
            global_rope_theta,
            layer_rope_theta,
            partial_rotary_factor,
            global_partial_rotary_factor,
            rope_type,
            global_rope_type,
            rope_scaling_factor,
            rope_original_max_position_embeddings,
            rope_beta_fast,
            rope_beta_slow,
            rope_mscale,
            rope_mscale_all_dim,
            rope_attention_factor,
            rope_low_freq_factor,
            rope_high_freq_factor,
            has_mrope_section,
            norm_kind,
            final_norm_kind,
            embed_norm,
            sandwich_norms,
            qk_norm_weightless,
            qk_scale_factor,
            embed_scale,
            output_multiplier,
            final_logit_softcap,
            tie_word_embeddings,
            eos_token_id,
            pad_eos_token_id,
            extra_eos_token_id,
            layer_mixers,
            layer_prefix_fmt: if megatron_naming || ergo_naming {
                "layers.{layer}".to_string()
            } else if nemotron_naming {
                if is_llm_config_wrap {
                    "language_model.backbone.layers.{layer}".to_string()
                } else {
                    "backbone.layers.{layer}".to_string()
                }
            } else {
                format!("{prefix}.layers.{{layer}}")
            },
            embed_tensor: if megatron_naming || ergo_naming {
                "tok_embeddings.weight".to_string()
            } else if nemotron_naming {
                if is_llm_config_wrap {
                    "language_model.backbone.embeddings.weight".to_string()
                } else {
                    "backbone.embeddings.weight".to_string()
                }
            } else {
                format!("{prefix}.embed_tokens.weight")
            },
            final_norm_tensor: if megatron_naming || ergo_naming {
                "norm.weight".to_string()
            } else if nemotron_naming {
                if is_llm_config_wrap {
                    "language_model.backbone.norm_f.weight".to_string()
                } else {
                    "backbone.norm_f.weight".to_string()
                }
            } else {
                format!("{prefix}.norm.weight")
            },
            lm_head_tensor: if megatron_naming || ergo_naming {
                if tie_word_embeddings {
                    "tok_embeddings.weight".to_string()
                } else {
                    "output.weight".to_string()
                }
            } else if nemotron_naming {
                if is_llm_config_wrap {
                    "language_model.lm_head.weight".to_string()
                } else {
                    "lm_head.weight".to_string()
                }
            } else if is_kimi_vlm_wrap {
                if tie_word_embeddings {
                    format!("{prefix}.embed_tokens.weight")
                } else {
                    "language_model.lm_head.weight".to_string()
                }
            } else if tie_word_embeddings {
                format!("{prefix}.embed_tokens.weight")
            } else {
                "lm_head.weight".to_string()
            },
        })
    }

    /// Construct a `BlockModelConfig` mirroring a `Qwen4ExpConfig` (`Qwen3.8-Flash-Next`).
    pub fn from_qwen4_exp(cfg: &Qwen4ExpConfig) -> Self {
        let qsa_blk = cfg.indexer_compress_ratio.max(1) as u32;
        let qsa_topk = cfg.indexer_budget.div_ceil(cfg.indexer_compress_ratio.max(1)) as u32;
        let layer_mixers = (0..cfg.num_hidden_layers)
            .map(|l| {
                if cfg.layer_types.get(l).copied().unwrap_or(true) {
                    LayerMixerKind::GatedDeltaNet
                } else {
                    LayerMixerKind::SparseIndexedQsa {
                        block_size: qsa_blk,
                        top_k_blocks: qsa_topk,
                    }
                }
            })
            .collect();
        Self {
            model_type: "qwen4_exp".to_string(),
            display_name: "Qwen3.8-Flash-Next".to_string(),
            quant: QuantScheme::NvFp4Group16,
            hidden_size: cfg.hidden_size,
            num_hidden_layers: cfg.num_hidden_layers,
            num_attention_heads: cfg.num_attention_heads,
            num_key_value_heads: cfg.num_key_value_heads,
            num_global_key_value_heads: cfg.num_key_value_heads,
            head_dim: cfg.head_dim,
            global_head_dim: cfg.head_dim,
            attention_k_eq_v: false,
            use_v_norm: false,
            attn_scale_one: false,
            attn_logit_softcap: 0.0,
            num_kv_shared_layers: 0,
            use_double_wide_mlp: false,
            enable_moe_block: false,
            hidden_size_per_layer_input: 0,
            vocab_size_per_layer_input: cfg.vocab_size,
            has_layer_scalar: false,
            q_lora_rank: 0,
            kv_lora_rank: 0,
            qk_nope_head_dim: 0,
            qk_rope_head_dim: 0,
            v_head_dim: 0,
            mla_rope_interleaved: false,
            mla_use_nope: false,
            mla_use_output_gate: false,
            index_n_heads: 0,
            index_head_dim: 0,
            index_topk: 0,
            index_rope_dim: 0,
            index_k_norm_layernorm: false,
            intermediate_size: cfg.moe_intermediate_size,
            ffn_activation: BlockFfnActivation::SwiGlu,
            ffn_clamp_scale: 0.0,
            situ_beta: 4.0,
            situ_linear_beta: 25.0,
            attn_res_block_size: 0,
            kda_use_full_rank_gate: false,
            latent_moe_use_norm: false,
            sliding_window: 0,
            linear_num_key_heads: cfg.linear_num_key_heads,
            linear_num_value_heads: cfg.linear_num_value_heads,
            linear_key_head_dim: cfg.linear_key_head_dim,
            linear_value_head_dim: cfg.linear_value_head_dim,
            linear_conv_kernel_dim: cfg.linear_conv_kernel_dim,
            mamba_num_heads: 0,
            mamba_head_dim: 64,
            ssm_state_size: 128,
            mamba_n_groups: 8,
            mamba_conv_kernel: 4,
            mamba_use_conv_bias: true,
            mamba_dt_min: 0.0,
            mamba_dt_max: f32::INFINITY,
            nemotron_naming: false,
            ergo_naming: false,
            is_glm_loop: false,
            loop_prelude_layers: 0,
            loop_layers: 0,
            loop_cycles: 1,
            loop_coda_layers: 0,
            loop_swa_window: 0,
            indexer_is_full: Vec::new(),
            mrope_section_sum: 0,
            global_attention_scale: 1.0,
            moe_is_two_matrix_relu2: false,
            num_householder: 0,
            gdp_allow_neg_eigval: true,
            gdp_use_sigmoid_gate: false,
            gdp_decay_lower_bound: -1.0e30,
            gdp_mamba2_norm: false,
            kda_gate_lower_bound: 0.0,
            postnorm: false,
            layernorm_linear_attention_alpha: 1.0,
            layernorm_linear_attention_beta: 1.0,
            layernorm_full_attention_alpha: 1.0,
            layernorm_full_attention_beta: 1.0,
            layernorm_mlp_alpha: 1.0,
            layernorm_mlp_beta: 1.0,
            qk_norm_per_layer: false,
            num_residuals: 1,
            wide_residual_max_forget: 0.1,
            wide_residual_repeat_embed: false,
            shortcut_moe_pos1: false,
            hybrid_layer_pattern: String::new(),
            use_nope: false,
            indexer_norm_eps: 1e-6,
            megatron_naming: false,
            block_attn_sublayer: (0..cfg.num_hidden_layers).collect(),
            block_ffn_sublayer: (0..cfg.num_hidden_layers).map(Some).collect(),
            layer_ffns: vec![
                LayerFfnKind::RoutedMoe {
                    num_experts: cfg.num_experts as u32,
                    top_k: cfg.num_experts_per_tok as u32,
                    intermediate_size: cfg.moe_intermediate_size as u32,
                    has_shared: cfg.shared_expert_intermediate_size > 0,
                };
                cfg.num_hidden_layers
            ],
            first_k_dense_replace: 0,
            num_experts: cfg.num_experts,
            num_experts_per_tok: cfg.num_experts_per_tok,
            moe_intermediate_size: cfg.moe_intermediate_size,
            moe_latent_size: 0,
            n_shared_experts: 0,
            shared_expert_intermediate_size: cfg.shared_expert_intermediate_size,
            norm_topk_prob: cfg.norm_topk_prob,
            moe_scoring: BlockMoeScoring::Softmax,
            moe_n_group: 1,
            moe_topk_group: 1,
            moe_routed_scaling_factor: 1.0,
            moe_router_bias_on_logits: false,
            vocab_size: cfg.vocab_size,
            padded_vocab_size: cfg.vocab_size,
            rms_norm_eps: cfg.rms_norm_eps,
            post_norm_eps: cfg.rms_norm_eps,
            rope_theta: cfg.rope_theta,
            global_rope_theta: cfg.rope_theta,
            layer_rope_theta: Vec::new(),
            partial_rotary_factor: cfg.partial_rotary_factor,
            global_partial_rotary_factor: cfg.partial_rotary_factor,
            rope_type: "default".to_string(),
            global_rope_type: "default".to_string(),
            rope_scaling_factor: 1.0,
            rope_original_max_position_embeddings: 8192,
            rope_beta_fast: 32.0,
            rope_beta_slow: 1.0,
            rope_mscale: 1.0,
            rope_mscale_all_dim: 0.0,
            rope_attention_factor: None,
            rope_low_freq_factor: 1.0,
            rope_high_freq_factor: 4.0,
            has_mrope_section: false,
            norm_kind: RmsNormKind::UnitOffset,
            final_norm_kind: RmsNormKind::UnitOffset,
            embed_norm: false,
            sandwich_norms: false,
            qk_norm_weightless: false,
            qk_scale_factor: 1.0,
            embed_scale: 1.0,
            output_multiplier: 1.0,
            final_logit_softcap: 0.0,
            tie_word_embeddings: false,
            eos_token_id: cfg.eos_token_id,
            pad_eos_token_id: cfg.pad_eos_token_id,
            extra_eos_token_id: None,
            layer_mixers,
            layer_prefix_fmt: "model.language_model.layers.{layer}".to_string(),
            embed_tensor: "model.language_model.embed_tokens.weight".to_string(),
            final_norm_tensor: "model.language_model.hyper_connection_mixer.hc_norm.weight".to_string(),
            lm_head_tensor: "lm_head.weight".to_string(),
        }
    }

    #[inline]
    pub fn has_gdp(&self) -> bool {
        self.layer_mixers
            .iter()
            .any(|m| matches!(m, LayerMixerKind::GatedDeltaProduct { .. }))
    }

    #[inline]
    pub fn has_kda(&self) -> bool {
        self.layer_mixers
            .iter()
            .any(|m| matches!(m, LayerMixerKind::KimiDeltaAttention))
    }

    #[inline]
    pub fn attn_res_num_blocks(&self) -> usize {
        if self.attn_res_block_size > 0 {
            self.num_hidden_layers.div_ceil(self.attn_res_block_size)
        } else {
            0
        }
    }

    #[inline]
    pub fn has_lightning(&self) -> bool {
        self.layer_mixers
            .iter()
            .any(|m| matches!(m, LayerMixerKind::LightningAttention))
    }

    #[inline]
    pub fn has_mamba2(&self) -> bool {
        self.layer_mixers
            .iter()
            .any(|m| matches!(m, LayerMixerKind::Mamba2 { .. }))
    }

    #[inline]
    pub fn mamba2_d_inner(&self) -> usize {
        self.mamba_num_heads * self.mamba_head_dim
    }

    #[inline]
    pub fn mamba2_conv_dim(&self) -> usize {
        self.mamba2_d_inner() + 2 * self.mamba_n_groups * self.ssm_state_size
    }

    #[inline]
    pub fn mamba2_proj_size(&self) -> usize {
        self.mamba2_d_inner() + self.mamba2_conv_dim() + self.mamba_num_heads
    }

    /// Exact MiniMax-M1 ALiBi per-head decay ratios `exp(-slope_rate[layer_idx, h])`.
    /// Matches `MiniMaxM1Model._build_slope_tensor` + `slope * (1 - l/(L-1) + 1e-5)`.
    pub fn minimax_alibi_ratios(&self, layer_idx: usize) -> Vec<f32> {
        fn slopes_pow2(n: usize) -> Vec<f64> {
            let log2_n = (n as f64).log2();
            let start = 2.0f64.powf(-(2.0f64.powf(-(log2_n - 3.0))));
            (0..n).map(|i| start * start.powi(i as i32)).collect()
        }
        fn get_slopes(n: usize) -> Vec<f64> {
            if n == 0 {
                return Vec::new();
            }
            if n.is_power_of_two() {
                slopes_pow2(n)
            } else {
                let p = 1usize << (usize::BITS - 1 - n.leading_zeros());
                let mut out = slopes_pow2(p);
                let extra = get_slopes(2 * p);
                out.extend(extra.into_iter().step_by(2).take(n - p));
                out
            }
        }
        let n_h = self.linear_num_value_heads.max(self.num_attention_heads);
        let depth_scale = if self.num_hidden_layers > 1 {
            1.0 - (layer_idx as f64) / ((self.num_hidden_layers - 1) as f64) + 1e-5
        } else {
            1.0 + 1e-5
        };
        get_slopes(n_h)
            .into_iter()
            .map(|s| (-(s * depth_scale)).exp() as f32)
            .collect()
    }

    #[inline]
    pub fn gdp_num_householder(&self) -> usize {
        self.layer_mixers
            .iter()
            .find_map(|m| match *m {
                LayerMixerKind::GatedDeltaProduct { num_householder } => Some(num_householder as usize),
                _ => None,
            })
            .unwrap_or(self.num_householder)
    }

    #[inline]
    pub fn gdp_qkv_dim(&self) -> usize {
        let h_steps = self.gdp_num_householder().max(1);
        self.linear_num_value_heads
            * (self.linear_key_head_dim
                + h_steps * self.linear_key_head_dim
                + h_steps * self.linear_value_head_dim)
    }

    #[inline]
    pub fn linear_qkv_dim(&self) -> usize {
        if self.has_mamba2() {
            self.mamba2_conv_dim()
        } else if self.has_gdp() {
            self.gdp_qkv_dim()
        } else if self.has_lightning() {
            3 * self.linear_num_value_heads * self.linear_value_head_dim
        } else {
            self.gdn_qkv_dim()
        }
    }

    #[inline]
    pub fn has_sparse_gqa(&self) -> bool {
        !self.has_mla()
            && self
                .layer_mixers
                .iter()
                .any(|m| matches!(m, LayerMixerKind::SparseIndexedGqa { .. }))
    }

    #[inline]
    pub fn has_wide_residual(&self) -> bool {
        self.num_residuals > 1
    }

    #[inline]
    pub fn gdn_qkv_dim(&self) -> usize {
        self.linear_num_key_heads * self.linear_key_head_dim * 2
            + self.linear_num_value_heads * self.linear_value_head_dim
    }

    #[inline]
    pub fn gdn_v_dim(&self) -> usize {
        self.linear_num_value_heads * self.linear_value_head_dim
    }

    #[inline]
    pub fn has_mla(&self) -> bool {
        self.kv_lora_rank > 0
    }

    #[inline]
    pub fn has_dsa(&self) -> bool {
        self.kv_lora_rank > 0
            && self.index_n_heads > 0
            && self.index_head_dim > 0
            && self.index_topk > 0
    }

    #[inline]
    pub fn mla_latent_dim(&self) -> usize {
        self.kv_lora_rank + self.qk_rope_head_dim
    }

    #[inline]
    pub fn has_ple(&self) -> bool {
        self.hidden_size_per_layer_input > 0
    }

    #[inline]
    pub fn max_head_dim(&self) -> usize {
        self.head_dim.max(self.global_head_dim)
    }

    #[inline]
    pub fn max_q_dim(&self) -> usize {
        self.num_attention_heads * self.max_head_dim()
    }

    #[inline]
    pub fn max_kv_dim(&self) -> usize {
        (self.num_key_value_heads * self.head_dim)
            .max(self.num_global_key_value_heads * self.global_head_dim)
    }

    #[inline]
    pub fn first_kv_shared_layer(&self) -> usize {
        self.num_hidden_layers.saturating_sub(self.num_kv_shared_layers)
    }

    #[inline]
    pub fn layer_dense_intermediate(&self, l: usize) -> usize {
        if self.use_double_wide_mlp && self.num_kv_shared_layers > 0 && l >= self.first_kv_shared_layer() {
            self.intermediate_size * 2
        } else {
            self.intermediate_size
        }
    }

    #[inline]
    pub fn has_dual_rope(&self) -> bool {
        !self.has_mla()
            && (self.global_head_dim != self.head_dim
                || (self.global_rope_theta - self.rope_theta).abs() > 1e-6
                || (self.global_partial_rotary_factor - self.partial_rotary_factor).abs() > 1e-6
                || !self.global_rope_type.eq_ignore_ascii_case(&self.rope_type))
    }

    #[inline]
    pub fn uses_b3_gqa(&self) -> bool {
        !self.has_mla()
            && (self.max_head_dim() > 256
                || self.global_head_dim != self.head_dim
                || self.num_global_key_value_heads != self.num_key_value_heads
                || self.use_v_norm
                || self.attention_k_eq_v
                || self.attn_scale_one
                || self.attn_logit_softcap > 0.0
                || self.num_kv_shared_layers > 0
                || self.has_dual_rope()
                || self.has_sparse_gqa()
                || self.use_nope)
    }

    /// Build a declarative `ModelSpec` purely from this config (0 per-model family code).
    pub fn to_model_spec(&self) -> ModelSpec {
        let mut layers = Vec::with_capacity(self.num_hidden_layers);
        for l in 0..self.num_hidden_layers {
            let ffn = self.layer_ffns.get(l).copied().unwrap_or_else(|| {
                if self.num_experts > 0 && l >= self.first_k_dense_replace {
                    LayerFfnKind::RoutedMoe {
                        num_experts: self.num_experts as u32,
                        top_k: self.num_experts_per_tok as u32,
                        intermediate_size: self.moe_intermediate_size as u32,
                        has_shared: self.shared_expert_intermediate_size > 0,
                    }
                } else {
                    match self.ffn_activation {
                        BlockFfnActivation::SwiGlu => LayerFfnKind::DenseSwiGlu {
                            intermediate_size: self.layer_dense_intermediate(l) as u32,
                        },
                        BlockFfnActivation::GeGlu => LayerFfnKind::DenseGeGlu {
                            intermediate_size: self.layer_dense_intermediate(l) as u32,
                        },
                        BlockFfnActivation::SiTuGlu => LayerFfnKind::DenseSiTuGlu {
                            intermediate_size: self.layer_dense_intermediate(l) as u32,
                        },
                        BlockFfnActivation::ClampedRelu2 => LayerFfnKind::DenseClampedRelu2 {
                            intermediate_size: self.layer_dense_intermediate(l) as u32,
                        },
                        BlockFfnActivation::Relu2 => LayerFfnKind::DenseRelu2 {
                            intermediate_size: self.layer_dense_intermediate(l) as u32,
                        },
                    }
                }
            });
            layers.push(LayerNodeSpec {
                physical_layer: l,
                mixer: self.layer_mixers[l],
                ffn,
                is_block_boundary: false,
            });
        }
        let has_linear = self.layer_mixers.iter().any(|m| {
            matches!(
                m,
                LayerMixerKind::GatedDeltaNet
                    | LayerMixerKind::GatedDeltaProduct { .. }
                    | LayerMixerKind::KimiDeltaAttention
                    | LayerMixerKind::Mamba2 { .. }
            )
        });
        let template = if self.model_type == "muse_glimmer_text" {
            TemplateFamily::MuseGlimmer
        } else if self.model_type.eq_ignore_ascii_case("nemochonk")
            || self.model_type.eq_ignore_ascii_case("mistral")
        {
            TemplateFamily::Mistral
        } else {
            TemplateFamily::Qwen4
        };
        ModelSpec {
            arch_id: "block_spec",
            display_name: "BlockEngine",
            template,
            quant: self.quant,
            hidden_size: self.hidden_size as u32,
            vocab_size: self.vocab_size as u32,
            rms_norm_eps: self.rms_norm_eps,
            embedding: TokenEmbeddingBlock::new(self.vocab_size, self.hidden_size, self.embed_scale),
            norm: RmsNormBlock::new(self.hidden_size as u32, self.rms_norm_eps, self.norm_kind),
            lm_head: LmHeadBlock::new(
                self.vocab_size as u32,
                self.hidden_size as u32,
                self.final_logit_softcap,
            ),
            schedule: if self.is_glm_loop && self.loop_cycles >= 2 && self.loop_layers > 0 {
                LoopSchedule::shared_stack(
                    self.loop_prelude_layers,
                    self.loop_prelude_layers + self.loop_layers,
                    self.loop_cycles,
                )
            } else {
                LoopSchedule::sequential(self.num_hidden_layers)
            },
            layers,
            tensors: TensorNameMap {
                embed_tokens: self.embed_tensor.clone(),
                final_norm: self.final_norm_tensor.clone(),
                lm_head: self.lm_head_tensor.clone(),
                layer_prefix_fmt: self.layer_prefix_fmt.clone(),
                attn_norm: if self.megatron_naming || self.ergo_naming {
                    "attention_norm.weight".to_string()
                } else if self.nemotron_naming {
                    "norm.weight".to_string()
                } else {
                    "input_layernorm.weight".to_string()
                },
                mlp_norm: if self.megatron_naming || self.ergo_naming {
                    "ffn_norm.weight".to_string()
                } else if self.nemotron_naming {
                    "norm.weight".to_string()
                } else {
                    "post_attention_layernorm.weight".to_string()
                },
                router_weight: if self.num_experts > 0 {
                    if self.ergo_naming {
                        "feed_forward.gate_kernel".to_string()
                    } else if self.megatron_naming {
                        "gate.weight".to_string()
                    } else if self.nemotron_naming {
                        "mixer.gate.weight".to_string()
                    } else {
                        "mlp.gate.weight".to_string()
                    }
                } else {
                    String::new()
                },
                router_bias: if self.ergo_naming && self.num_experts > 0 {
                    Some("feed_forward.router_bias".to_string())
                } else if self.megatron_naming && self.num_experts > 0 {
                    Some("router_biases".to_string())
                } else if self.nemotron_naming && self.num_experts > 0 {
                    Some("mixer.gate.e_score_correction_bias".to_string())
                } else {
                    None
                },
            },
            short_conv: if has_linear {
                Some(ShortConvBlock::new(
                    self.linear_qkv_dim() as u32,
                    self.linear_conv_kernel_dim as u32,
                ))
            } else {
                None
            },
            moe: if self.num_experts > 0 {
                let ract = match self.moe_scoring {
                    BlockMoeScoring::Softmax => RouterActivation::Softmax {
                        norm_topk_prob: self.norm_topk_prob,
                    },
                    BlockMoeScoring::Sigmoid => RouterActivation::SigmoidBias {
                        route_scale_bits: self.moe_routed_scaling_factor.to_bits(),
                    },
                };
                Some(MoeBlock::new(
                    self.hidden_size as u32,
                    self.moe_intermediate_size as u32,
                    self.num_experts as u32,
                    self.num_experts_per_tok as u32,
                    ract,
                    0.0,
                    0.0,
                ))
            } else {
                None
            },
            drafter: None,
        }
    }
}

/// Partition index assigned to each layer node (matches Lean 4 `layer_partition_exact`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BlockLayerRoute {
    None,
    Attention {
        attn_idx: usize,
        window: usize,
        is_full: bool,
        head_dim: usize,
        nkv: usize,
        kv_shared: bool,
        has_sparse_idx: bool,
    },
    LatentMla { attn_idx: usize, has_dsa: bool },
    Linear { linear_idx: usize },
    GatedDeltaProduct { linear_idx: usize, num_householder: usize },
    KimiDeltaAttention { linear_idx: usize },
    LightningAttention { linear_idx: usize },
    Mamba2 { linear_idx: usize },
}

/// Validated execution plan derived purely from `(ModelSpec, BlockModelConfig)`.
#[derive(Debug, Clone)]
pub struct BlockExecutionPlan {
    pub quant: QuantScheme,
    pub num_layers: usize,
    /// Number of physical KV-owning attention/MLA pools (excludes trailing KV-shared layers!).
    pub num_attn_layers: usize,
    pub num_mla_layers: usize,
    pub has_dsa: bool,
    pub has_sparse_gqa: bool,
    pub num_linear_layers: usize,
    pub num_gdp_layers: usize,
    pub num_kda_layers: usize,
    pub num_lightning_layers: usize,
    pub num_mamba2_layers: usize,
    pub routes: Vec<BlockLayerRoute>,
    /// Per-physical-KV-pool `(nkv, head_dim)` shapes for heterogeneous GQA pools (`B3`).
    pub kv_pool_specs: Vec<(usize, usize)>,
    pub has_hetero_kv: bool,
    pub kv_block_bytes_per_layer: usize,
    pub conv_state_bytes_per_layer: usize,
    pub gdn_state_bytes_per_layer: usize,
}

impl BlockExecutionPlan {
    pub fn from_spec(spec: &ModelSpec, cfg: &BlockModelConfig) -> Result<Self, BackendError> {
        if !matches!(
            spec.quant,
            QuantScheme::Bf16
                | QuantScheme::Fp8Block128
                | QuantScheme::NvFp4Group16
                | QuantScheme::MxFp4
                | QuantScheme::MxFp8
        ) {
            return Err(BackendError::Shape(format!(
                "BlockExecutionPlan unsupported quant {:?}",
                spec.quant
            )));
        }
        if spec.layers.is_empty() {
            return Err(BackendError::Shape("BlockExecutionPlan requires >= 1 layer".into()));
        }
        if cfg.num_kv_shared_layers >= spec.layers.len() {
            return Err(BackendError::Shape(format!(
                "BlockExecutionPlan num_kv_shared_layers ({}) must be < num_layers ({})",
                cfg.num_kv_shared_layers,
                spec.layers.len()
            )));
        }
        let first_shared = spec.layers.len() - cfg.num_kv_shared_layers;
        let mut routes = Vec::with_capacity(spec.layers.len());
        let mut kv_pool_specs: Vec<(usize, usize)> = Vec::new();
        let mut num_attn_layers = 0usize;
        let mut num_mla_layers = 0usize;
        let mut num_linear_layers = 0usize;
        let mut num_gdp_layers = 0usize;
        let mut num_kda_layers = 0usize;
        let mut num_lightning_layers = 0usize;
        let mut num_mamba2_layers = 0usize;
        let mut any_dsa = false;
        let mut any_sparse_gqa = false;
        let mut last_local_kv: Option<usize> = None;
        let mut last_global_kv: Option<usize> = None;
        for (l, node) in spec.layers.iter().enumerate() {
            let is_shared_l = l >= first_shared;
            match node.mixer {
                LayerMixerKind::None => {
                    routes.push(BlockLayerRoute::None);
                }
                LayerMixerKind::DenseGqa => {
                    let hd = cfg.global_head_dim;
                    let nkv = cfg.num_global_key_value_heads;
                    let attn_idx = if is_shared_l {
                        last_global_kv.ok_or_else(|| {
                            BackendError::Shape(format!(
                                "BlockExecutionPlan KV-shared global layer {l} has no preceding non-shared global donor"
                            ))
                        })?
                    } else {
                        let idx = num_attn_layers;
                        kv_pool_specs.push((nkv, hd));
                        num_attn_layers += 1;
                        last_global_kv = Some(idx);
                        idx
                    };
                    routes.push(BlockLayerRoute::Attention {
                        attn_idx,
                        window: 0,
                        is_full: true,
                        head_dim: hd,
                        nkv,
                        kv_shared: is_shared_l,
                        has_sparse_idx: false,
                    });
                }
                LayerMixerKind::SlidingGqa { window } => {
                    if window == 0 {
                        return Err(BackendError::Shape(
                            "BlockExecutionPlan SlidingGqa requires window > 0".into(),
                        ));
                    }
                    let hd = cfg.head_dim;
                    let nkv = cfg.num_key_value_heads;
                    let attn_idx = if is_shared_l {
                        last_local_kv.ok_or_else(|| {
                            BackendError::Shape(format!(
                                "BlockExecutionPlan KV-shared sliding layer {l} has no preceding non-shared sliding donor"
                            ))
                        })?
                    } else {
                        let idx = num_attn_layers;
                        kv_pool_specs.push((nkv, hd));
                        num_attn_layers += 1;
                        last_local_kv = Some(idx);
                        idx
                    };
                    routes.push(BlockLayerRoute::Attention {
                        attn_idx,
                        window: window as usize,
                        is_full: false,
                        head_dim: hd,
                        nkv,
                        kv_shared: is_shared_l,
                        has_sparse_idx: false,
                    });
                }
                LayerMixerKind::SparseIndexedGqa { index_topk } => {
                    if index_topk == 0 || cfg.index_n_heads == 0 || cfg.index_head_dim == 0 {
                        return Err(BackendError::Shape(
                            "BlockExecutionPlan SparseIndexedGqa requires index_topk, index_n_heads, index_head_dim > 0".into(),
                        ));
                    }
                    let hd = cfg.global_head_dim;
                    let nkv = cfg.num_global_key_value_heads;
                    let idx = num_attn_layers;
                    kv_pool_specs.push((nkv, hd));
                    routes.push(BlockLayerRoute::Attention {
                        attn_idx: idx,
                        window: 0,
                        is_full: true,
                        head_dim: hd,
                        nkv,
                        kv_shared: false,
                        has_sparse_idx: true,
                    });
                    num_attn_layers += 1;
                    any_sparse_gqa = true;
                }
                LayerMixerKind::SparseIndexedQsa { .. } => {
                    let idx = num_attn_layers;
                    kv_pool_specs.push((cfg.num_key_value_heads, cfg.head_dim));
                    routes.push(BlockLayerRoute::Attention {
                        attn_idx: idx,
                        window: 0,
                        is_full: true,
                        head_dim: cfg.head_dim,
                        nkv: cfg.num_key_value_heads,
                        kv_shared: false,
                        has_sparse_idx: false,
                    });
                    num_attn_layers += 1;
                }
                LayerMixerKind::LatentMla {
                    kv_lora_rank,
                    qk_nope_head_dim,
                    qk_rope_head_dim,
                    v_head_dim,
                    index_topk,
                } => {
                    if kv_lora_rank == 0 || qk_nope_head_dim == 0 || qk_rope_head_dim == 0 || v_head_dim == 0 {
                        return Err(BackendError::Shape(
                            "BlockExecutionPlan LatentMla requires positive r_kv, d_nope, d_rope, d_v".into(),
                        ));
                    }
                    let has_dsa = index_topk > 0
                        && cfg.has_dsa()
                        && (!cfg.is_glm_loop || cfg.indexer_is_full.get(l).copied().unwrap_or(true));
                    any_dsa |= has_dsa;
                    routes.push(BlockLayerRoute::LatentMla {
                        attn_idx: num_mla_layers,
                        has_dsa,
                    });
                    num_mla_layers += 1;
                }
                LayerMixerKind::GatedDeltaNet => {
                    routes.push(BlockLayerRoute::Linear {
                        linear_idx: num_linear_layers,
                    });
                    num_linear_layers += 1;
                }
                LayerMixerKind::GatedDeltaProduct { num_householder } => {
                    if num_householder == 0 || num_householder > 4 {
                        return Err(BackendError::Shape(format!(
                            "BlockExecutionPlan GatedDeltaProduct requires 1 <= num_householder <= 4, got {num_householder}"
                        )));
                    }
                    routes.push(BlockLayerRoute::GatedDeltaProduct {
                        linear_idx: num_linear_layers,
                        num_householder: num_householder as usize,
                    });
                    num_linear_layers += 1;
                    num_gdp_layers += 1;
                }
                LayerMixerKind::KimiDeltaAttention => {
                    routes.push(BlockLayerRoute::KimiDeltaAttention {
                        linear_idx: num_linear_layers,
                    });
                    num_linear_layers += 1;
                    num_kda_layers += 1;
                }
                LayerMixerKind::LightningAttention => {
                    routes.push(BlockLayerRoute::LightningAttention {
                        linear_idx: num_linear_layers,
                    });
                    num_linear_layers += 1;
                    num_lightning_layers += 1;
                }
                LayerMixerKind::Mamba2 { num_heads, head_dim, ssm_state_size, n_groups, conv_kernel } => {
                    if num_heads == 0
                        || head_dim == 0
                        || ssm_state_size == 0
                        || ssm_state_size > 128
                        || n_groups == 0
                        || !num_heads.is_multiple_of(n_groups)
                        || conv_kernel != 4
                    {
                        return Err(BackendError::Shape(format!(
                            "BlockExecutionPlan Mamba2 out of Lean-4 bounds: H={num_heads} D={head_dim} N={ssm_state_size} G={n_groups} K={conv_kernel}"
                        )));
                    }
                    routes.push(BlockLayerRoute::Mamba2 {
                        linear_idx: num_linear_layers,
                    });
                    num_linear_layers += 1;
                    num_mamba2_layers += 1;
                }
                other => {
                    return Err(BackendError::Shape(format!(
                        "BlockExecutionPlan unsupported mixer {other:?}"
                    )));
                }
            }
            match node.ffn {
                LayerFfnKind::None => {}
                LayerFfnKind::DenseSwiGlu { intermediate_size }
                | LayerFfnKind::DenseGeGlu { intermediate_size }
                | LayerFfnKind::DenseSiTuGlu { intermediate_size }
                | LayerFfnKind::DenseClampedRelu2 { intermediate_size }
                | LayerFfnKind::DenseRelu2 { intermediate_size } => {
                    if intermediate_size == 0 {
                        return Err(BackendError::Shape("BlockExecutionPlan zero FFN intermediate_size".into()));
                    }
                }
                LayerFfnKind::RoutedMoe {
                    num_experts,
                    top_k,
                    intermediate_size,
                    ..
                } => {
                    if num_experts == 0 || top_k == 0 || top_k > num_experts || intermediate_size == 0 {
                        return Err(BackendError::Shape(format!(
                            "BlockExecutionPlan invalid MoE dims: E={num_experts} K={top_k} I={intermediate_size}"
                        )));
                    }
                }
            }
        }
        if num_attn_layers > 0 && num_mla_layers > 0 {
            return Err(BackendError::Shape(
                "BlockExecutionPlan cannot mix GQA and LatentMla in one PagedKvPool; failing closed".into(),
            ));
        }
        if cfg.is_glm_loop {
            let p = cfg.loop_prelude_layers;
            let l_cnt = cfg.loop_layers;
            let k = cfg.loop_cycles;
            let c = cfg.loop_coda_layers;
            if l_cnt == 0 || k < 2 || p + l_cnt + c != spec.layers.len() {
                return Err(BackendError::Shape(format!(
                    "BlockExecutionPlan GLM-Loop requires L>0, K>=2, P+L+C==num_hidden_layers \
                     (got P={p}, L={l_cnt}, K={k}, C={c}, phys={})",
                    spec.layers.len()
                )));
            }
            if num_mla_layers != spec.layers.len() || num_attn_layers > 0 || num_linear_layers > 0 {
                return Err(BackendError::Shape(
                    "BlockExecutionPlan GLM-Loop requires pure LatentMla physical layers; failing closed".into(),
                ));
            }
            if cfg.loop_swa_window == 0 {
                return Err(BackendError::Shape(
                    "BlockExecutionPlan GLM-Loop requires loop_swa_window > 0; failing closed".into(),
                ));
            }
            if !cfg.indexer_is_full.is_empty() {
                if cfg.indexer_is_full.len() != spec.layers.len() {
                    return Err(BackendError::Shape(format!(
                        "BlockExecutionPlan GLM-Loop indexer_types len ({}) != num_hidden_layers ({})",
                        cfg.indexer_is_full.len(),
                        spec.layers.len()
                    )));
                }
                if !cfg.indexer_is_full[0] {
                    return Err(BackendError::Shape(
                        "BlockExecutionPlan GLM-Loop requires indexer_types[0] == 'full'; failing closed".into(),
                    ));
                }
            }
            num_mla_layers = cfg.effective_layers();
            any_dsa = cfg.has_dsa();
        }
        let total_kv_layers = num_attn_layers + num_mla_layers;
        let has_hetero_kv = kv_pool_specs
            .first()
            .map(|first| kv_pool_specs.iter().any(|s| s != first))
            .unwrap_or(false)
            || cfg.num_kv_shared_layers > 0;
        let kv_block_bytes_per_layer = if num_mla_layers > 0 {
            KV_BLOCK_TOKENS * cfg.mla_latent_dim() * 2
        } else {
            kv_pool_specs
                .iter()
                .map(|&(nkv, hd)| KV_BLOCK_TOKENS * nkv * hd * 2)
                .max()
                .unwrap_or(KV_BLOCK_TOKENS * cfg.num_key_value_heads * cfg.head_dim * 2)
        };
        let conv_state_bytes_per_layer = if num_mamba2_layers > 0 {
            cfg.mamba_conv_kernel.saturating_sub(1).max(1) * cfg.mamba2_conv_dim() * 4
        } else if num_linear_layers > num_lightning_layers {
            cfg.linear_conv_kernel_dim.saturating_sub(1).max(1) * cfg.linear_qkv_dim() * 4
        } else {
            0
        };
        let gdn_state_bytes_per_layer = if num_mamba2_layers > 0 {
            cfg.mamba_num_heads * cfg.mamba_head_dim * cfg.ssm_state_size * 4
        } else {
            cfg.linear_num_value_heads * cfg.linear_key_head_dim * cfg.linear_value_head_dim * 4
        };
        Ok(Self {
            quant: spec.quant,
            num_layers: spec.layers.len(),
            num_attn_layers: total_kv_layers,
            num_mla_layers,
            has_dsa: any_dsa,
            has_sparse_gqa: any_sparse_gqa,
            num_linear_layers,
            num_gdp_layers,
            num_kda_layers,
            num_lightning_layers,
            num_mamba2_layers,
            routes,
            kv_pool_specs,
            has_hetero_kv,
            kv_block_bytes_per_layer,
            conv_state_bytes_per_layer,
            gdn_state_bytes_per_layer,
        })
    }
}

pub fn detect_quant_from_json(root: &JsonValue) -> QuantScheme {
    let tc = root
        .get("text_config")
        .or_else(|| root.get("llm_config"))
        .unwrap_or(root);
    // Mistral 5 ("NemoChonk"): packed MXFP4 routed experts take precedence even when
    // `quantization` simultaneously specifies BF16+UE8M0 MXFP8 linear projections.
    if root
        .get("converted")
        .and_then(|c| c.get("PackMxfp4RoutedExperts"))
        .and_then(|v| v.as_bool())
        .unwrap_or(false)
        || root
            .get("moe")
            .and_then(|m| m.get("experts_fake_quant"))
            .and_then(|v| v.as_str())
            .map(|s| s.eq_ignore_ascii_case("mxfp4"))
            .unwrap_or(false)
    {
        return QuantScheme::MxFp4;
    }
    let qcfg = tc
        .get("quantization_config")
        .or_else(|| root.get("quantization_config"))
        .or_else(|| root.get("quantization"));
    if let Some(q) = qcfg {
        if q.get("use_ue8m0_for_qscales").and_then(|v| v.as_bool()).unwrap_or(false) {
            return QuantScheme::MxFp8;
        }
        let fmt_lc = q
            .get("format")
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .to_ascii_lowercase();
        if fmt_lc.contains("mxfp4") {
            return QuantScheme::MxFp4;
        }
        if fmt_lc.contains("mxfp8") {
            return QuantScheme::MxFp8;
        }
        if let Some(groups) = q.get("config_groups").and_then(|v| v.as_obj()) {
            for (_, g) in groups {
                let gf = g.get("format").and_then(|v| v.as_str()).unwrap_or("").to_ascii_lowercase();
                if gf.contains("mxfp4") {
                    return QuantScheme::MxFp4;
                }
                if gf.contains("mxfp8") {
                    return QuantScheme::MxFp8;
                }
            }
        }
        let qm = q
            .get("quant_method")
            .or_else(|| q.get("quant_algo"))
            .or_else(|| q.get("format"))
            .or_else(|| q.get("qformat_weight"))
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .to_ascii_lowercase();
        if qm.contains("mxfp4") || qm.contains("fp4_e2m1") {
            return QuantScheme::MxFp4;
        }
        if qm.contains("mxfp8") {
            return QuantScheme::MxFp8;
        }
        if qm.contains("nvfp4") || qm.contains("fp4") {
            return QuantScheme::NvFp4Group16;
        }
        if qm.contains("modelopt") || qm.contains("mixed_precision") {
            if let Some(groups) = q.get("config_groups").and_then(|v| v.as_obj()) {
                for (_, g) in groups {
                    if g.get("weights").and_then(|w| w.get("num_bits")).and_then(|v| v.as_u64()) == Some(4) {
                        return QuantScheme::NvFp4Group16;
                    }
                }
            }
            return QuantScheme::Fp8Block128;
        }
        if qm.contains("fp8") {
            return QuantScheme::Fp8Block128;
        }
    }
    QuantScheme::Bf16
}

pub fn detect_quant_from_dir(dir: &Path, root: &JsonValue) -> QuantScheme {
    let by_cfg = detect_quant_from_json(root);
    if by_cfg != QuantScheme::Bf16 {
        return by_cfg;
    }
    for idx_name in ["model.safetensors.index.json", "consolidated.safetensors.index.json"] {
        if let Ok(idx_txt) = fs::read_to_string(dir.join(idx_name)) {
            if idx_txt.contains(".weight_scale_2") {
                return QuantScheme::NvFp4Group16;
            }
            if idx_txt.contains(".weight_scale_inv") {
                return QuantScheme::Fp8Block128;
            }
            if idx_txt.contains(".qscale_weight") || idx_txt.contains(".weight_scale") {
                return QuantScheme::MxFp4;
            }
        }
    }
    QuantScheme::Bf16
}
